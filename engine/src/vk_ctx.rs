use ash::{ext, khr, vk, Device, Entry, Instance};
use std::ffi::{CStr, CString};
use crate::types::bindless_texture_capacity;

/// The device extensions Luna's hardware ray tracing (BLAS / TLAS + inline ray queries) needs. A GPU without all
/// three still runs Luna: device, queues, buffers, textures and the raster viewport (raster.rs); only the
/// `rendered` path tracer is unavailable (`VkContext::supports_rt == false`).
pub const RT_DEVICE_EXTENSIONS: [&CStr; 3] = [
    khr::ray_query::NAME,
    khr::acceleration_structure::NAME,
    khr::deferred_host_operations::NAME,
];

/// Whether a device exposing exactly the extensions `has` answers for can run Luna's hardware RT path.
pub fn rt_extensions_present(has: impl Fn(&CStr) -> bool) -> bool {
    RT_DEVICE_EXTENSIONS.iter().all(|n| has(*n))
}

/// `ROSTRUM_RT_FORCE_NO_RT=1` makes an RT-capable GPU behave as one without (QA of the non-RT path on any machine).
pub fn rt_forced_off() -> bool {
    std::env::var("ROSTRUM_RT_FORCE_NO_RT").map_or(false, |v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// The longest Luna waits for the GPU at any one point (a fence, the queue going idle). Windows' own GPU timeout
/// (TDR) resets a GPU that runs one piece of work for 2 s, but a queue that waits on something that never comes is
/// never reset: without a limit the caller (the live view's drawing thread) would wait for ever. 10 s leaves room
/// for slow but working submissions (a 200k-vertex sculpt step, a first BLAS build on a 4 GB card).
pub const GPU_WAIT_TIMEOUT_SECS: u64 = 10;
/// The longest a final render waits at one point: nobody's window hangs on it, and a card shared with another program
/// that is over its memory moves gigabytes between two pieces of work (2026-12-23: a final with a look beside it passed
/// 10 s on a device the driver never called lost, and threw 7 minutes of samples away). Cycles waits without a limit.
pub const FINAL_WAIT_TIMEOUT_SECS: u64 = 120;

/// Bytes of the card this process may hold in all, beside what other programs hold there (`rt_set_card_room`); 0 = not
/// told. Windows' budget (VK_EXT_memory_budget) is this process's alone: it stays the same however full others make the
/// card.
static CARD_ROOM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn set_card_room(bytes: u64) {
    CARD_ROOM.store(bytes, std::sync::atomic::Ordering::Release);
}

/// What this process may still allocate: the budget, or its room on the card when that is less, minus what it holds.
pub fn headroom(budget: u64, usage: u64, card_room: u64) -> u64 {
    let most = if card_room > 0 { budget.min(card_room) } else { budget };
    most.saturating_sub(usage)
}

/// Why the last context of this process was lost: the call, its exact result and the card's memory then (`mark_lost`).
static LOST_WHY: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

pub fn lost_why() -> String {
    LOST_WHY.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The error every call returns once a context is lost (a wait timed out, or the driver said VK_ERROR_DEVICE_LOST).
pub const GPU_LOST_ERROR: &str = "the graphics card stopped answering (Luna's GPU device is lost)";

/// The contexts of this process that are lost and not let go yet (`any_device_lost`): the host lets go of their engine
/// and makes a new one.
static LOST_CONTEXTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `ROSTRUM_RT_SHARE_TRACE=1`: one stderr line per step of the shared picture's handover, here each async submit with
/// its semaphore operations (the host prints the picture's serial right after the frame that signals).
pub fn share_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ROSTRUM_RT_SHARE_TRACE").map_or(false, |v| v.trim() == "1"))
}

/// The exported images' only subresource: colour, mip 0, layer 0 (the presentation images).
fn exported_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// Async submits so far (every context), numbered in the share trace.
static ASYNC_SUBMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a Luna context of this process is lost (a GPU wait timed out or the device was lost). False again once every
/// lost one was dropped: a context made after that is a new device.
pub fn any_device_lost() -> bool {
    LOST_CONTEXTS.load(std::sync::atomic::Ordering::Acquire) > 0
}

/// `file:line` of a call site, the file without its folders (no machine paths in the log).
pub fn site_of(loc: &std::panic::Location<'_>) -> String {
    let file = loc.file().rsplit(&['/', '\\'][..]).next().unwrap_or("?");
    format!("{file}:{}", loc.line())
}

/// What a bounded wait's result means: Ok, lost (timed out or device lost: the context is done for), or another
/// error (out of memory) that leaves the context usable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitOutcome {
    Done,
    TimedOut,
    DeviceLost,
    Other(vk::Result),
}

pub fn wait_outcome(r: Result<(), vk::Result>) -> WaitOutcome {
    match r {
        Ok(()) => WaitOutcome::Done,
        Err(vk::Result::TIMEOUT) => WaitOutcome::TimedOut,
        Err(vk::Result::ERROR_DEVICE_LOST) => WaitOutcome::DeviceLost,
        Err(e) => WaitOutcome::Other(e),
    }
}

/// Ranking of a candidate GPU: discrete first, then hardware RT, a graphics queue (the raster viewport), NVIDIA,
/// Win32 interop (zero-copy GL presentation). A GPU with RT beats one without at the same class.
pub fn device_score(discrete: bool, rt: bool, graphics: bool, nvidia: bool, win32_interop: bool) -> i32 {
    let mut score = 0;
    if discrete {
        score += 1000;
    }
    if rt {
        score += 400;
    }
    if graphics {
        score += 200;
    }
    if nvidia {
        score += 100;
    }
    if win32_interop {
        score += 50;
    }
    score
}

/// LUNA-NEXT rank 9: a CPU Vulkan device's score sits below every GPU's (an integrated GPU with graphics scores 200,
/// lavapipe as much): it is the primary only on a machine with no GPU at all.
pub fn cpu_device_score(score: i32, cpu: bool) -> i32 {
    if cpu {
        score - 10_000
    } else {
        score
    }
}

/// The GPU `pick_device` chose and what it can do.
pub struct PickedDevice {
    pub physical_device: vk::PhysicalDevice,
    /// Position in `vkEnumeratePhysicalDevices` order (what an index in `ROSTRUM_RT_DEVICES` names).
    pub index: u32,
    pub queue_family: u32,
    pub device_name: String,
    pub device_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
    /// `VkPhysicalDeviceIDProperties::deviceLUID` when `deviceLUIDValid` (Windows WDDM adapters); None elsewhere.
    pub device_luid: Option<[u8; 8]>,
    pub supports_win32_interop: bool,
    /// `VK_KHR_external_memory_fd` (POSIX `OPAQUE_FD` export: OIDN zero-copy on Linux render farms).
    pub supports_fd_interop: bool,
    pub supports_memory_budget: bool,
    pub supports_rt: bool,
    pub supports_graphics: bool,
    pub discrete: bool,
    /// LUNA-NEXT rank 9: a Vulkan implementation on the CPU (Mesa lavapipe, SwiftShader): an XPU `cpu` worker on the
    /// soft RT kernels, never the primary while a GPU exists (cpu_device_score).
    pub cpu: bool,
    /// `device_score` of this GPU (higher = preferred as the primary device).
    pub score: i32,
}

/// One Vulkan 1.3 GPU with a compute queue, as `VkContext::enumerate_devices` lists it (M5-A multi-GPU / XPU).
#[derive(Clone, Debug, PartialEq)]
pub struct DeviceCandidate {
    /// Position in `vkEnumeratePhysicalDevices` order: pass it to `VkContext::new_for_device`.
    pub index: u32,
    pub name: String,
    pub device_uuid: [u8; 16],
    pub device_luid: Option<[u8; 8]>,
    /// Hardware ray tracing (Luna's `rendered` path); `ROSTRUM_RT_FORCE_NO_RT=1` reports false.
    pub supports_rt: bool,
    pub discrete: bool,
    /// LUNA-NEXT rank 9: a Vulkan implementation on the CPU (lavapipe, SwiftShader): the XPU `cpu` device.
    pub cpu: bool,
    /// Bytes of DEVICE_LOCAL heaps (a speed / capacity hint only).
    pub vram_bytes: u64,
    /// `device_score`; the highest is the device `VkContext::new` picks.
    pub score: i32,
}

/// `ROSTRUM_RT_DEVICES` order of preference among `candidates`: the index of the one `VkContext::new` would pick
/// (highest score, the first one on a tie, exactly as `pick_device`). None when the list is empty.
pub fn primary_candidate(candidates: &[DeviceCandidate]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, c) in candidates.iter().enumerate() {
        if best.map_or(true, |b| c.score > candidates[b].score) {
            best = Some(i);
        }
    }
    best
}

pub struct VkContext {
    pub _entry: Entry,
    pub instance: Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    /// A queue that computes beside `queue`, and its family (None: the card has no such family, or no ray tracing): long
    /// builds of ray tracing structures go there (accel.rs `BuildAside`), so the pictures don't queue behind them.
    pub build_queue: Option<(vk::Queue, u32)>,
    pub cmd_pool: vk::CommandPool,
    /// Loaded only meaningfully when `supports_rt`: without the extension enabled its entry points are absent and
    /// must never be called (accel.rs is only reached from the RT path, which checks `supports_rt`).
    pub accel_struct: khr::acceleration_structure::Device,
    pub ext_mem_win32: Option<khr::external_memory_win32::Device>,
    pub ext_sem_win32: Option<khr::external_semaphore_win32::Device>,
    /// `VK_KHR_external_memory_fd` (Linux / BSD): exports device memory as an `OPAQUE_FD` (OIDN zero-copy).
    pub ext_mem_fd: Option<khr::external_memory_fd::Device>,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    /// Position of this GPU in `vkEnumeratePhysicalDevices` order (`ROSTRUM_RT_DEVICES` indices).
    pub device_index: u32,
    pub device_name: String,
    pub device_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
    /// Windows adapter LUID (`deviceLUIDValid`), the second key OIDN matches its CUDA / HIP / SYCL device by.
    pub device_luid: Option<[u8; 8]>,
    pub supports_win32_interop: bool,
    /// `VK_KHR_external_memory_fd` enabled (`ext_mem_fd` is Some).
    pub supports_fd_interop: bool,
    /// `sparseBinding` + `sparseResidencyImage2D` enabled at device creation and the queue family binds sparse
    /// memory (`textures::SparseFeatures::enabled` may offer Vulkan sparse residency).
    pub supports_sparse_residency: bool,
    /// LUNA-NEXT rank 5: `VK_NV_ray_tracing_linear_swept_spheres` enabled with `linearSweptSpheres` (hardware hair
    /// BLASes, curves.rs CurvePath::Lss).
    pub supports_lss: bool,
    /// The GPU has it and it is wanted, enabled here or not (as `gpu_traces`).
    pub gpu_lss: bool,
    pub supports_memory_budget: bool,
    /// VK_KHR_ray_query + VK_KHR_acceleration_structure + VK_KHR_deferred_host_operations enabled (hardware RT).
    pub supports_rt: bool,
    /// The GPU has them, enabled here or not. The 3D window draws Solid and Material on a device without them (they hold
    /// 145 MB by themselves: MEMORY.md) and Rendered on another with them; what is laid out, and which kernels are made
    /// ahead, is on both what the GPU can do.
    pub gpu_traces: bool,
    /// The queue family also does graphics (the raster viewport; every desktop GPU's first family does).
    pub supports_graphics: bool,
    pub total_vram_bytes: u64,
    /// The streamed textures' pool is allocated (textures.rs).
    pub texture_pool_held: std::sync::atomic::AtomicBool,
    /// `textureCompressionBC` is supported and enabled at device creation (BC1..BC7 / BC6H sampled formats).
    pub supports_bc: bool,
    /// `depthClamp` is supported and enabled at device creation (the sky's finer shadow maps, raster_sky.rs).
    pub supports_depth_clamp: bool,
    /// `samplerAnisotropy` is supported and enabled at device creation; `max_sampler_anisotropy` is the device's
    /// `limits.maxSamplerAnisotropy` (1.0 when the feature is off: create samplers with anisotropy disabled).
    pub supports_sampler_anisotropy: bool,
    pub max_sampler_anisotropy: f32,
    /// `VK_EXT_shader_atomic_float` with `shaderBufferFloat32AtomicAdd` is advertised and enabled: the wavefront
    /// accumulation kernels bind their `_af` variants (native OpAtomicFAddEXT on storage buffers). Without it the
    /// plain variants add floats with a compare-exchange loop (common.slang `wfAtomicAddF`).
    pub supports_atomic_float_add: bool,
    /// LUNA-NEXT rank 3: `VK_EXT_ray_tracing_invocation_reorder` (Shader Execution Reordering, the cross-vendor
    /// extension the wavefront's SER shade kernels are built for: wavefront.slang `rgWfShade`) is advertised with its
    /// `rayTracingInvocationReorder` feature and `VK_KHR_ray_tracing_pipeline` with `rayTracingPipeline` (SER
    /// reorders RT-pipeline invocations; inline ray queries in compute cannot use it).
    pub supports_hw_ser: bool,
    /// Only the older `VK_NV_ray_tracing_invocation_reorder` is advertised (a driver before the EXT): reported in the
    /// GPU log line; the wavefront keeps its software sorts there.
    pub ser_nv_only: bool,
    /// `ROSTRUM_RT_HW_SER` resolved against the device (resolve_hw_ser): true = the EXT extension, its feature and
    /// `rayTracingPipeline` are enabled and the wavefront's shade queues run as SER raygen launches (renderer.rs
    /// `SerShadePipeline`); false = the compute shade kernels with the software Morton + material sorts.
    pub hw_ser: bool,
    /// What `hw_ser` is on this GPU where ray tracing is enabled (as `gpu_traces`).
    pub gpu_ser: bool,
    /// `VK_KHR_ray_tracing_pipeline` entry points (Some only when `hw_ser`).
    pub rt_pipeline: Option<khr::ray_tracing_pipeline::Device>,
    /// LUNA-NEXT rank 14: VK_EXT_opacity_micromap enabled with `micromap` (alpha cut-out BLASes, omm.rs); its entry
    /// points (Some exactly then).
    pub supports_omm: bool,
    pub omm: Option<ash::ext::opacity_micromap::Device>,
    /// The ray-tracing pipeline's shader group handle size and alignments (shader binding tables), 0 without `hw_ser`.
    pub rt_handle_size: u32,
    pub rt_handle_align: u32,
    pub rt_base_align: u32,
    /// Streaming multiprocessors / compute units (VK_NV_shader_sm_builtins `shaderSMCount`, or
    /// VK_AMD_shader_core_properties engines x arrays x CUs); 0 = unknown (vram_budget skips its SM cap).
    pub sm_count: u32,
    /// `limits.maxStorageBufferRange` in bytes: the largest storage buffer one descriptor may cover (the wavefront
    /// path pool is capped so each of its buffers fits).
    pub max_storage_buffer_range: u64,
    /// `limits.maxImageDimension2D`: the longest side of a picture this device takes (textures.rs `fitted`).
    pub max_image_side: u32,
    /// Slots of the path tracer's bindless texture array (binding 9, update-after-bind): `types::
    /// bindless_texture_capacity` of the device's `maxDescriptorSetUpdateAfterBind{SampledImages,Samplers}` and
    /// `maxPerStageDescriptorUpdateAfterBind{SampledImages,Samplers}`.
    pub max_bindless_textures: u32,
    /// The same for the raster viewport's array (no update-after-bind): the plain `maxDescriptorSet*` /
    /// `maxPerStageDescriptor*` sampler and sampled-image limits, never above `max_bindless_textures`.
    pub max_raster_textures: u32,
    /// Nanoseconds per timestamp tick (`limits.timestampPeriod`).
    pub timestamp_period_ns: f32,
    /// Meaningful bits of a timestamp on the chosen queue family (`timestampValidBits`; 0 = no timestamps).
    pub timestamp_valid_bits: u32,
    /// The frames nobody waits for, two of them, used in turn: Luna Raster records one while the last is still drawn
    /// (`submit_frame`).
    frames: [FrameSlot; 2],
    /// The one the next frame goes in.
    frame_next: std::sync::atomic::AtomicUsize,
    /// How many image views have gone: one made since may have the handle of one a descriptor set still names.
    pub views_gone: std::sync::atomic::AtomicU64,
    /// Driver pipeline cache used for every compute pipeline (null = none). Filled from / saved to
    /// disk by `pipeline_cache::PersistentPipelineCache`; destroyed with the device.
    pub pipeline_cache: vk::PipelineCache,
    /// Guards `get_pipeline_cache_data` on `pipeline_cache` (the kernel workers have caches of their own: kernel_bank.rs).
    pub pipeline_cache_lock: std::sync::Arc<std::sync::Mutex<()>>,
    pub gipa: *const std::ffi::c_void,
    pub gdpa: *const std::ffi::c_void,
    /// Texture uploads submitted without waiting (`submit_upload_deferred`): their command buffer, fence and staging
    /// memory, freed once the fence signals (`reclaim_uploads`). Same queue as every later submit, so the copies are
    /// ordered before any frame that samples them (the uploads end in ALL_COMMANDS barriers).
    pub pending_uploads: std::sync::Mutex<Vec<PendingUpload>>,
    /// Large memory nothing uses any more, on its way back to the driver (`give_back`).
    pub let_go: crate::let_go::LetGo,
    /// Command buffers done with, for the next submissions (`take_cmd`).
    spare_cmds: std::sync::Mutex<Vec<(vk::CommandBuffer, vk::Fence)>>,
    /// Deferred uploads submitted so far.
    uploads: std::sync::atomic::AtomicU64,
    /// The newest of them that writes what the scene is drawn or traced from (`submit_ahead`), while no later submission
    /// is known to have run (0: none): what `wait_in_flight` waits for beside the last frame.
    ahead: std::sync::atomic::AtomicU64,
    /// Submissions waited for so far (`submit_one_shot`): none in a step of a drag (the tests count them).
    one_shots: std::sync::atomic::AtomicU64,
    /// The GPU stopped answering here: a wait passed `GPU_WAIT_TIMEOUT_SECS`, or the driver said device lost. Every
    /// later submit or wait returns `GPU_LOST_ERROR` at once (`check_alive`); nothing is waited for again.
    pub lost: std::sync::atomic::AtomicBool,
    /// The longest a wait takes here now, in seconds (`set_wait_limit`): GPU_WAIT_TIMEOUT_SECS, or a final render's.
    pub wait_limit_secs: std::sync::atomic::AtomicU64,
    /// The fence of a render's batch left running on the card (`CmdRing::leave_running`), null: none. Whoever waits for the
    /// last async frame waits for it too.
    aside: std::sync::Mutex<vk::Fence>,
    /// How long the last wait for an async frame that was still running took, in ms (0: it was done already).
    async_waited_ms: std::sync::atomic::AtomicU32,
    /// All of those waits so far, in µs.
    async_waited_us: std::sync::atomic::AtomicU64,
    /// The images whose memory another Vulkan device imports (GpuImage with a Win32 handle: the shared presentation
    /// images), each with whether it is handed out to `VK_QUEUE_FAMILY_EXTERNAL` now. The rule for memory two devices
    /// share: between this context's submissions they are always handed out (GENERAL layout), so the importer may
    /// acquire them at any time; every command buffer recorded here takes them back first and hands them out again
    /// last (`take_back_exported` / `hand_out_exported`), whatever pass it records.
    exported_images: std::sync::Mutex<Vec<(vk::Image, bool)>>,
    /// Signalled by the view's own device when its copy of the last shared picture has run, and not waited on yet: the
    /// next submission here waits on it, on the card (`after_the_view`).
    view_copy: std::sync::Mutex<Option<vk::Semaphore>>,
}

/// A frame's command buffer and its end.
struct FrameSlot {
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// `fence` belongs to a submission that was queued and not yet waited for.
    pending: std::sync::atomic::AtomicBool,
}

/// A deferred upload in flight: freed when `fence` signals.
pub struct PendingUpload {
    pub fence: vk::Fence,
    pub cmd: vk::CommandBuffer,
    pub staging_buffer: vk::Buffer,
    pub staging_memory: vk::DeviceMemory,
    pub staging_mapped: bool,
    pub bytes: u64,
    /// Its number, counted up from 1 (`last_upload`).
    pub serial: u64,
}

/// At most this many deferred uploads (or this many staging bytes) are in flight; past it the oldest is waited for.
pub const MAX_PENDING_UPLOADS: usize = 64;
pub const MAX_PENDING_UPLOAD_BYTES: u64 = 512 * 1024 * 1024;

/// Which of `pending` (oldest first, `(signalled, bytes)`) must be waited for so that, with `extra_bytes` more
/// coming, at most `MAX_PENDING_UPLOADS - 1` stay and their bytes fit in `MAX_PENDING_UPLOAD_BYTES`: the count of
/// oldest entries to wait for (signalled ones are free anyway).
pub fn uploads_to_drain(pending: &[(bool, u64)], extra_bytes: u64) -> usize {
    let mut n = 0usize;
    let mut live: Vec<u64> = Vec::new();
    for &(done, b) in pending {
        if !done {
            live.push(b);
        }
    }
    let mut total: u64 = live.iter().sum::<u64>() + extra_bytes;
    let mut count = live.len();
    let mut i = 0usize;
    while i < live.len() && (count + 1 > MAX_PENDING_UPLOADS || total > MAX_PENDING_UPLOAD_BYTES) {
        total -= live[i];
        count -= 1;
        i += 1;
        n = i;
    }
    n
}

/// A Vulkan 1.3 GPU was found in this process (`VkContext::is_vulkan_available`).
static CARD_FOUND: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl VkContext {
    /// Any Vulkan 1.3 GPU Luna can run on (the raster viewport), with or without hardware RT. Found once, it is found
    /// for the process (a context made counts too): Hydra asks four times while it makes one engine, on the 3D
    /// window's drawing thread, and each probe started every installed driver again (600 ms of a window's start on a
    /// busy laptop). None found is asked again.
    pub fn is_vulkan_available() -> bool {
        use std::sync::atomic::Ordering;
        if CARD_FOUND.load(Ordering::Acquire) {
            return true;
        }
        let found = Self::probe();
        if found {
            CARD_FOUND.store(true, Ordering::Release);
        }
        found
    }

    fn probe() -> bool {
        let Ok(entry) = (unsafe { Entry::load() }) else {
            return false;
        };
        let app_info = vk::ApplicationInfo::default()
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let inst_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
        let Ok(instance) = (unsafe { entry.create_instance(&inst_ci, None) }) else {
            return false;
        };
        let ok = unsafe { Self::pick_device(&instance) }.is_ok();
        unsafe { instance.destroy_instance(None) };
        ok
    }

    /// Every Vulkan 1.3 GPU with a compute queue, in `vkEnumeratePhysicalDevices` order (M5-A: the devices
    /// `ROSTRUM_RT_DEVICES` may name). Uses a short-lived instance; no logical device is created.
    pub fn enumerate_devices() -> Result<Vec<DeviceCandidate>, String> {
        let entry = unsafe { Entry::load() }.map_err(|e| format!("Failed to load the Vulkan loader: {e}"))?;
        let app_info = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let inst_ci = vk::InstanceCreateInfo::default().application_info(&app_info);
        let instance = unsafe { entry.create_instance(&inst_ci, None) }
            .map_err(|e| format!("vkCreateInstance failed: {e}"))?;
        let out = unsafe { Self::list_devices(&instance) }.map(|list| {
            list.into_iter()
                .map(|d| {
                    let mem = unsafe { instance.get_physical_device_memory_properties(d.physical_device) };
                    let vram_bytes = (0..mem.memory_heap_count as usize)
                        .filter(|&i| mem.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                        .fold(0u64, |a, i| a.saturating_add(mem.memory_heaps[i].size));
                    DeviceCandidate {
                        index: d.index,
                        name: d.device_name,
                        device_uuid: d.device_uuid,
                        device_luid: d.device_luid,
                        supports_rt: d.supports_rt,
                        discrete: d.discrete,
                        cpu: d.cpu,
                        vram_bytes,
                        score: d.score,
                    }
                })
                .collect::<Vec<_>>()
        });
        unsafe { instance.destroy_instance(None) };
        out
    }

    /// The best GPU (`device_score`): Luna's single-device context, with hardware ray tracing where `trace` and the GPU
    /// has it.
    pub fn new(trace: bool) -> Result<Self, String> {
        let made = Self::create(None, trace)?;
        CARD_FOUND.store(true, std::sync::atomic::Ordering::Release);
        Ok(made)
    }

    /// The GPU at `index` in `vkEnumeratePhysicalDevices` order (`DeviceCandidate::index`): one context per device
    /// of a multi-GPU / XPU render (each context owns its own instance, device and queue).
    pub fn new_for_device(index: u32) -> Result<Self, String> {
        Self::create(Some(index), true)
    }

    fn create(device_index: Option<u32>, trace: bool) -> Result<Self, String> {
        let entry = unsafe { Entry::load() }.map_err(|e| format!("Failed to load vulkan-1.dll: {e}"))?;

        let app_name = CString::new("RostrumFastRT").unwrap();
        let engine_name = CString::new("RostrumRT").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .engine_name(&engine_name)
            .api_version(vk::make_api_version(0, 1, 3, 0));

        let mut inst_ext_storage: Vec<CString> = Vec::new();
        let mut inst_exts: Vec<*const i8> = vec![
            khr::external_memory_capabilities::NAME.as_ptr(),
            khr::external_semaphore_capabilities::NAME.as_ptr(),
            khr::get_physical_device_properties2::NAME.as_ptr(),
        ];
        // Query and append NVIDIA NGX DLSS-RR required Vulkan instance extensions (when supported)
        let avail_inst_exts = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
        for name in trace.then(crate::dlss_rr::required_instance_extensions).unwrap_or_default() {
            if let Ok(cs) = CString::new(name) {
                let supported = avail_inst_exts
                    .iter()
                    .any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == cs.as_c_str());
                let already = inst_exts
                    .iter()
                    .any(|&p| unsafe { CStr::from_ptr(p) } == cs.as_c_str());
                if supported && !already {
                    inst_ext_storage.push(cs);
                    inst_exts.push(inst_ext_storage.last().unwrap().as_ptr());
                }
            }
        }

        let inst_ci = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&inst_exts);

        let instance = unsafe { entry.create_instance(&inst_ci, None) }
            .map_err(|e| format!("vkCreateInstance failed: {e}"))?;

        let picked = match device_index {
            None => unsafe { Self::pick_device(&instance) },
            Some(i) => unsafe { Self::pick_device_at(&instance, i) },
        }
        .map_err(|e| {
            unsafe { instance.destroy_instance(None) };
            e
        })?;
        let PickedDevice {
            physical_device,
            index: picked_index,
            queue_family,
            device_name,
            device_uuid,
            driver_uuid,
            device_luid,
            supports_win32_interop,
            supports_fd_interop,
            supports_memory_budget,
            supports_rt: gpu_traces,
            supports_graphics,
            discrete: _,
            cpu: _,
            score: _,
        } = picked;
        let supports_rt = gpu_traces && trace;
        if !gpu_traces {
            eprintln!(
                "[rostrum-rt] {device_name}: no hardware ray tracing{}; Luna traces on its soft RT kernels (soft_rt.slang)",
                if rt_forced_off() { " (ROSTRUM_RT_FORCE_NO_RT)" } else { "" }
            );
        }

        // spirv_1_4 / shader_float_controls are core in Vulkan 1.2+; listed for drivers that still want them named.
        let mut dev_exts: Vec<*const i8> = vec![khr::spirv_1_4::NAME.as_ptr(), khr::shader_float_controls::NAME.as_ptr()];
        if supports_rt {
            for n in RT_DEVICE_EXTENSIONS {
                dev_exts.push(n.as_ptr());
            }
        }
        if supports_win32_interop {
            dev_exts.push(khr::external_memory::NAME.as_ptr());
            dev_exts.push(khr::external_memory_win32::NAME.as_ptr());
            dev_exts.push(khr::external_semaphore::NAME.as_ptr());
            dev_exts.push(khr::external_semaphore_win32::NAME.as_ptr());
        }
        // POSIX zero-copy OIDN (`OPAQUE_FD`): never on Windows, where OPAQUE_WIN32 above is the native handle.
        if supports_fd_interop {
            if !supports_win32_interop {
                dev_exts.push(khr::external_memory::NAME.as_ptr());
            }
            dev_exts.push(khr::external_memory_fd::NAME.as_ptr());
        }
        if supports_memory_budget {
            dev_exts.push(ext::memory_budget::NAME.as_ptr());
        }
        // Query and append NVIDIA NGX DLSS-RR required Vulkan device extensions (when supported)
        let mut dev_ext_storage: Vec<CString> = Vec::new();
        let avail_dev_exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }.unwrap_or_default();
        let for_dlss = || crate::dlss_rr::required_device_extensions(instance.handle(), physical_device);
        for name in trace.then(for_dlss).unwrap_or_default() {
            if let Ok(cs) = CString::new(name) {
                let supported = avail_dev_exts
                    .iter()
                    .any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == cs.as_c_str());
                let already = dev_exts
                    .iter()
                    .any(|&p| unsafe { CStr::from_ptr(p) } == cs.as_c_str());
                if supported && !already {
                    dev_ext_storage.push(cs);
                    dev_exts.push(dev_ext_storage.last().unwrap().as_ptr());
                }
            }
        }

        // Check optional Vulkan 1.2 features needed by NGX TensorCore shaders
        let mut avail_12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut avail_f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut avail_12);
        unsafe { instance.get_physical_device_features2(physical_device, &mut avail_f2) };
        let avail_int64 = avail_f2.features.shader_int64 != 0;
        // Optional core features for textures (M1-B mip pyramids / anisotropic sampling / BC7 + BC6H uploads):
        // enabled exactly when the device has them, reported on VkContext so texture code never asks twice.
        let supports_sampler_anisotropy = avail_f2.features.sampler_anisotropy != 0;
        let supports_bc = avail_f2.features.texture_compression_bc != 0;
        let supports_depth_clamp = avail_f2.features.depth_clamp != 0;
        let avail_sparse_binding = avail_f2.features.sparse_binding != 0;
        let avail_sparse_image2d = avail_f2.features.sparse_residency_image2_d != 0;
        let dev_props = unsafe { instance.get_physical_device_properties(physical_device) };
        let max_storage_buffer_range = dev_props.limits.max_storage_buffer_range as u64;
        // Bindless texture table sizes from the device's own descriptor limits (core in Vulkan 1.2).
        let (max_bindless_textures, max_raster_textures) = {
            let mut di = vk::PhysicalDeviceDescriptorIndexingProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut di);
            unsafe { instance.get_physical_device_properties2(physical_device, &mut p2) };
            let uab = bindless_texture_capacity(&[
                di.max_descriptor_set_update_after_bind_sampled_images,
                di.max_descriptor_set_update_after_bind_samplers,
                di.max_per_stage_descriptor_update_after_bind_sampled_images,
                di.max_per_stage_descriptor_update_after_bind_samplers,
            ]);
            let l = &dev_props.limits;
            let plain = bindless_texture_capacity(&[
                l.max_descriptor_set_sampled_images,
                l.max_descriptor_set_samplers,
                l.max_per_stage_descriptor_sampled_images,
                l.max_per_stage_descriptor_samplers,
            ]);
            (uab, plain.min(uab))
        };
        let max_sampler_anisotropy = if supports_sampler_anisotropy {
            dev_props.limits.max_sampler_anisotropy.max(1.0)
        } else {
            1.0
        };
        let has_dev_ext = |name: &CStr| {
            avail_dev_exts
                .iter()
                .any(|e| unsafe { CStr::from_ptr(e.extension_name.as_ptr()) } == name)
        };
        // Luna v3 M2: native FP32 atomic add on storage buffers (the wavefront's per-pixel exit / shadow sums).
        let mut avail_af = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
        if has_dev_ext(ext::shader_atomic_float::NAME) {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut avail_af);
            unsafe { instance.get_physical_device_features2(physical_device, &mut f2) };
        }
        let supports_atomic_float_add = avail_af.shader_buffer_float32_atomic_add != 0;
        if supports_atomic_float_add {
            dev_exts.push(ext::shader_atomic_float::NAME.as_ptr());
        }
        // LUNA-NEXT rank 3: hardware Shader Execution Reordering. The EXT extension (the one the SER kernels are built
        // for) with its feature and the ray-tracing pipeline feature; the NV one alone is only reported.
        let pipeline_advertised = gpu_traces && has_dev_ext(khr::ray_tracing_pipeline::NAME);
        let (supports_hw_ser, ser_nv_only) = {
            let mut ser = SerFeaturesExt::default();
            let mut pipe = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
            let ext_advertised = pipeline_advertised && has_dev_ext(SER_EXT_NAME);
            if ext_advertised {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut pipe);
                ser.p_next = f2.p_next;
                f2.p_next = (&mut ser as *mut SerFeaturesExt).cast();
                unsafe { instance.get_physical_device_features2(physical_device, &mut f2) };
            }
            let ext_ok = ext_advertised && ser.ray_tracing_invocation_reorder != 0 && pipe.ray_tracing_pipeline != 0;
            let nv = pipeline_advertised && has_dev_ext(ash::nv::ray_tracing_invocation_reorder::NAME);
            (ext_ok, !ext_ok && nv)
        };
        let gpu_ser = resolve_hw_ser(
            HwSerPolicy::from_env(std::env::var("ROSTRUM_RT_HW_SER").ok().as_deref()),
            supports_hw_ser,
            HW_SER_KERNEL_BUILT,
        );
        let hw_ser = gpu_ser && supports_rt;
        if hw_ser {
            if !dev_exts.iter().any(|&p| unsafe { CStr::from_ptr(p) } == khr::ray_tracing_pipeline::NAME) {
                dev_exts.push(khr::ray_tracing_pipeline::NAME.as_ptr());
            }
            dev_exts.push(SER_EXT_NAME.as_ptr());
        }
        let (rt_handle_size, rt_handle_align, rt_base_align) = if hw_ser {
            let mut rtp = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut rtp);
            unsafe { instance.get_physical_device_properties2(physical_device, &mut p2) };
            (rtp.shader_group_handle_size, rtp.shader_group_handle_alignment.max(1), rtp.shader_group_base_alignment.max(1))
        } else {
            (0, 0, 0)
        };
        // SM / CU count for the VRAM budget's path-pool cap (properties of a supported extension may be queried
        // without enabling it).
        let sm_count = {
            let mut sm_nv = vk::PhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
            let mut core_amd = vk::PhysicalDeviceShaderCorePropertiesAMD::default();
            let has_nv = has_dev_ext(ash::nv::shader_sm_builtins::NAME);
            let has_amd = has_dev_ext(ash::amd::shader_core_properties::NAME);
            let mut p2 = vk::PhysicalDeviceProperties2::default();
            if has_nv {
                p2 = p2.push_next(&mut sm_nv);
            }
            if has_amd {
                p2 = p2.push_next(&mut core_amd);
            }
            if has_nv || has_amd {
                unsafe { instance.get_physical_device_properties2(physical_device, &mut p2) };
            }
            if has_nv && sm_nv.shader_sm_count > 0 {
                sm_nv.shader_sm_count
            } else if has_amd {
                core_amd
                    .shader_engine_count
                    .saturating_mul(core_amd.shader_arrays_per_engine_count)
                    .saturating_mul(core_amd.compute_units_per_shader_array)
            } else {
                0
            }
        };
        let timestamp_period_ns = dev_props.limits.timestamp_period;
        let queue_family_props = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        let timestamp_valid_bits = queue_family_props
            .get(queue_family as usize)
            .map_or(0, |q| q.timestamp_valid_bits);
        // Luna v3 M5-B §2: Vulkan sparse residency for the streamed texture pool (textures::SparseTexturePool).
        // Enabled exactly when the device has both features and the chosen queue family binds sparse memory
        // (vkQueueBindSparse runs on ctx.queue); otherwise the pool uses its software mip-tail atlas.
        let supports_sparse_residency = sparse_residency_usable(
            avail_sparse_binding,
            avail_sparse_image2d,
            queue_family_props
                .get(queue_family as usize)
                .is_some_and(|q| q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)),
        );
        // LUNA-NEXT rank 5: hardware linear swept spheres for hair (ash 0.38 predates the extension: curves.rs raw
        // structs). `ROSTRUM_RT_CURVES=analytic|tubes` keeps it off the device.
        let gpu_lss = {
            let advertised = gpu_traces && has_dev_ext(crate::curves::LSS_EXT_NAME);
            let mut lss = crate::curves::LssFeaturesNv::default();
            if advertised {
                let mut f2 = vk::PhysicalDeviceFeatures2::default();
                f2.p_next = (&mut lss as *mut crate::curves::LssFeaturesNv).cast();
                unsafe { instance.get_physical_device_features2(physical_device, &mut f2) };
            }
            let wanted = !matches!(
                crate::curves::curve_path_from_env(std::env::var("ROSTRUM_RT_CURVES").ok().as_deref()),
                Some(crate::curves::CurvePath::Analytic) | Some(crate::curves::CurvePath::Tubes)
            );
            advertised && lss.linear_swept_spheres != 0 && wanted
        };
        let supports_lss = gpu_lss && supports_rt;
        if supports_lss {
            dev_exts.push(crate::curves::LSS_EXT_NAME.as_ptr());
        }
        // LUNA-NEXT rank 14: opacity micromaps for alpha cut-outs (ROSTRUM_RT_OMM=0 keeps them off the device)
        let supports_omm = {
            let advertised = supports_rt && has_dev_ext(ash::ext::opacity_micromap::NAME);
            let mut omm = vk::PhysicalDeviceOpacityMicromapFeaturesEXT::default();
            if advertised {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut omm);
                unsafe { instance.get_physical_device_features2(physical_device, &mut f2) };
            }
            let wanted = crate::omm::omm_mode_from_env(std::env::var("ROSTRUM_RT_OMM").ok().as_deref()).is_some();
            advertised && omm.micromap != 0 && wanted
        };
        if supports_omm {
            dev_exts.push(ash::ext::opacity_micromap::NAME.as_ptr());
        }

        let mut feat_as = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
            .acceleration_structure(true);
        let mut feat_rq = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
        let mut feat_12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .descriptor_indexing(true)
            .descriptor_binding_partially_bound(true)
            .descriptor_binding_sampled_image_update_after_bind(true)
            .runtime_descriptor_array(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .scalar_block_layout(true)
            .shader_float16(avail_12.shader_float16 != 0)
            .timeline_semaphore(avail_12.timeline_semaphore != 0);
        // shader_demote_to_helper_invocation (required in 1.3): SPIR-V 1.6 `discard` in raster.slang's fragment shader
        // compiles to OpDemoteToHelperInvocation.
        let mut feat_13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .maintenance4(true)
            .shader_demote_to_helper_invocation(true);

        // Ray-tracing features only on an RT device (chaining them without their extensions is invalid). The raster
        // viewport's fill-mode-non-solid is not used (wireframe is barycentric).
        let mut feat2 = vk::PhysicalDeviceFeatures2::default()
            .features(
                vk::PhysicalDeviceFeatures::default()
                    .shader_int64(avail_int64)
                    .sampler_anisotropy(supports_sampler_anisotropy)
                    .texture_compression_bc(supports_bc)
                    .depth_clamp(supports_depth_clamp)
                    .sparse_binding(supports_sparse_residency)
                    .sparse_residency_image2_d(supports_sparse_residency),
            )
            .push_next(&mut feat_12)
            .push_next(&mut feat_13);
        if supports_rt {
            feat2 = feat2.push_next(&mut feat_as).push_next(&mut feat_rq);
        }
        let mut feat_af = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default().shader_buffer_float32_atomic_add(true);
        if supports_atomic_float_add {
            feat2 = feat2.push_next(&mut feat_af);
        }
        let mut feat_pipe = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default().ray_tracing_pipeline(true);
        let mut feat_ser = SerFeaturesExt { ray_tracing_invocation_reorder: vk::TRUE, ..Default::default() };
        if hw_ser {
            feat2 = feat2.push_next(&mut feat_pipe);
            feat_ser.p_next = feat2.p_next;
            feat2.p_next = (&mut feat_ser as *mut SerFeaturesExt).cast();
        }
        let mut feat_omm = vk::PhysicalDeviceOpacityMicromapFeaturesEXT::default().micromap(true);
        if supports_omm {
            feat2 = feat2.push_next(&mut feat_omm);
        }
        let mut feat_lss = crate::curves::LssFeaturesNv { linear_swept_spheres: vk::TRUE, ..Default::default() };
        if supports_lss {
            feat_lss.p_next = feat2.p_next;
            feat2.p_next = (&mut feat_lss as *mut crate::curves::LssFeaturesNv).cast();
        }

        let priorities = [1.0f32];
        let build_family = queue_family_props
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .map(|f| f as u32)
            .filter(|&f| supports_rt && f != queue_family);
        let queue_ci: Vec<vk::DeviceQueueCreateInfo> = std::iter::once(queue_family)
            .chain(build_family)
            .map(|f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&priorities))
            .collect();

        let dev_ci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue_ci)
            .enabled_extension_names(&dev_exts)
            .push_next(&mut feat2);

        let device = unsafe { instance.create_device(physical_device, &dev_ci, None) }.map_err(|e| {
            unsafe { instance.destroy_instance(None) };
            format!("vkCreateDevice failed on {device_name}: {e}")
        })?;
        let device = crate::vk_count::counted(device);

        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        let build_queue = build_family.map(|f| (unsafe { device.get_device_queue(f, 0) }, f));
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let cmd_pool = unsafe { device.create_command_pool(&pool_ci, None) }
            .map_err(|e| format!("vkCreateCommandPool failed: {e}"))?;
        let frame_cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(2),
            )
        }
        .map_err(|e| format!("allocate the frames' command buffers: {e}"))?;
        let frame_slot = |i: usize| -> Result<FrameSlot, String> {
            let ci = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let fence = unsafe { device.create_fence(&ci, None) }.map_err(|e| format!("create a frame's fence: {e}"))?;
            Ok(FrameSlot { cmd: frame_cmds[i], fence, pending: std::sync::atomic::AtomicBool::new(false) })
        };
        let frames = [frame_slot(0)?, frame_slot(1)?];

        let accel_struct = khr::acceleration_structure::Device::new(&instance, &device);
        let rt_pipeline = hw_ser.then(|| khr::ray_tracing_pipeline::Device::new(&instance, &device));
        let omm = supports_omm.then(|| ash::ext::opacity_micromap::Device::new(&instance, &device));
        let ext_mem_win32 = if supports_win32_interop {
            Some(khr::external_memory_win32::Device::new(&instance, &device))
        } else {
            None
        };
        let ext_sem_win32 = if supports_win32_interop {
            Some(khr::external_semaphore_win32::Device::new(&instance, &device))
        } else {
            None
        };
        let ext_mem_fd = if supports_fd_interop {
            Some(khr::external_memory_fd::Device::new(&instance, &device))
        } else {
            None
        };
        let mem_props = unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let mut total_vram_bytes = 0u64;
        for i in 0..mem_props.memory_heap_count as usize {
            let heap = mem_props.memory_heaps[i];
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                total_vram_bytes = total_vram_bytes.saturating_add(heap.size);
            }
        }

        let gipa = entry.static_fn().get_instance_proc_addr as *const std::ffi::c_void;
        let gdpa = instance.fp_v1_0().get_device_proc_addr as *const std::ffi::c_void;
        let let_go = {
            let device = device.clone();
            crate::let_go::LetGo::new(move |memory| unsafe { device.free_memory(memory, None) })
        };
        let ctx = Self {
            _entry: entry,
            instance,
            physical_device,
            device,
            queue,
            queue_family,
            build_queue,
            cmd_pool,
            accel_struct,
            ext_mem_win32,
            ext_sem_win32,
            ext_mem_fd,
            mem_props,
            device_index: picked_index,
            device_name,
            device_uuid,
            driver_uuid,
            device_luid,
            supports_win32_interop,
            supports_fd_interop,
            supports_sparse_residency,
            supports_lss,
            gpu_lss,
            supports_memory_budget,
            supports_rt,
            gpu_traces,
            supports_graphics,
            total_vram_bytes,
            texture_pool_held: std::sync::atomic::AtomicBool::new(false),
            supports_bc,
            supports_depth_clamp,
            supports_sampler_anisotropy,
            max_sampler_anisotropy,
            supports_atomic_float_add,
            supports_hw_ser,
            ser_nv_only,
            hw_ser,
            gpu_ser,
            rt_pipeline,
            supports_omm,
            omm,
            rt_handle_size,
            rt_handle_align,
            rt_base_align,
            sm_count,
            max_storage_buffer_range,
            max_image_side: dev_props.limits.max_image_dimension2_d,
            max_bindless_textures,
            max_raster_textures,
            timestamp_period_ns,
            timestamp_valid_bits,
            frames,
            frame_next: std::sync::atomic::AtomicUsize::new(0),
            views_gone: std::sync::atomic::AtomicU64::new(0),
            aside: std::sync::Mutex::new(vk::Fence::null()),
            pipeline_cache: vk::PipelineCache::null(),
            pipeline_cache_lock: std::sync::Arc::new(std::sync::Mutex::new(())),
            gipa,
            gdpa,
            pending_uploads: std::sync::Mutex::new(Vec::new()),
            let_go,
            spare_cmds: std::sync::Mutex::new(Vec::new()),
            uploads: std::sync::atomic::AtomicU64::new(0),
            lost: std::sync::atomic::AtomicBool::new(false),
            wait_limit_secs: std::sync::atomic::AtomicU64::new(GPU_WAIT_TIMEOUT_SECS),
            ahead: std::sync::atomic::AtomicU64::new(0),
            one_shots: std::sync::atomic::AtomicU64::new(0),
            async_waited_ms: std::sync::atomic::AtomicU32::new(0),
            async_waited_us: std::sync::atomic::AtomicU64::new(0),
            exported_images: std::sync::Mutex::new(Vec::new()),
            view_copy: std::sync::Mutex::new(None),
        };
        let (tot_b, usage_b, budget_b) = ctx.query_vram_budget();
        eprintln!(
            "[rostrum-rt] GPU #{}: {} | VRAM total={} MB budget={} MB free={} MB (ext_memory_budget={}) rt={} graphics={} bc={} aniso={} atomic_f32_add={} hw_ser={}/{}{} sm={} sparse={} fd_interop={}",
            ctx.device_index,
            ctx.device_name,
            tot_b / (1024 * 1024),
            budget_b / (1024 * 1024),
            budget_b.saturating_sub(usage_b) / (1024 * 1024),
            ctx.supports_memory_budget,
            ctx.supports_rt,
            ctx.supports_graphics,
            ctx.supports_bc,
            ctx.max_sampler_anisotropy,
            ctx.supports_atomic_float_add,
            ctx.supports_hw_ser,
            ctx.hw_ser,
            if ctx.ser_nv_only { " (NV only: software sort)" } else { "" },
            ctx.sm_count,
            ctx.supports_sparse_residency,
            ctx.supports_fd_interop
        );
        Ok(ctx)
    }

    /// The best Vulkan 1.3 GPU (device_score), with what it supports. Hardware RT is preferred, no longer required.
    unsafe fn pick_device(instance: &Instance) -> Result<PickedDevice, String> {
        let mut best: Option<PickedDevice> = None;
        for d in Self::list_devices(instance)? {
            if best.as_ref().map_or(true, |b| d.score > b.score) {
                best = Some(d);
            }
        }
        best.ok_or_else(|| "No Vulkan 1.3 GPU with a compute queue found".to_string())
    }

    /// The Vulkan 1.3 GPU at `index` in `vkEnumeratePhysicalDevices` order.
    unsafe fn pick_device_at(instance: &Instance, index: u32) -> Result<PickedDevice, String> {
        Self::list_devices(instance)?
            .into_iter()
            .find(|d| d.index == index)
            .ok_or_else(|| format!("Vulkan device #{index} is not a Vulkan 1.3 GPU with a compute queue (or does not exist)"))
    }

    /// Every Vulkan 1.3 GPU with a compute queue, scored, in enumeration order.
    unsafe fn list_devices(instance: &Instance) -> Result<Vec<PickedDevice>, String> {
        let devices = instance
            .enumerate_physical_devices()
            .map_err(|e| format!("vkEnumeratePhysicalDevices failed: {e}"))?;
        let force_no_rt = rt_forced_off();
        let mut out = Vec::new();

        for (index, pd) in devices.into_iter().enumerate() {
            let exts = match instance.enumerate_device_extension_properties(pd) {
                Ok(v) => v,
                Err(_) => continue,
            };
            let has_ext = |name: &CStr| {
                exts.iter()
                    .any(|e| CStr::from_ptr(e.extension_name.as_ptr()) == name)
            };
            let rt = !force_no_rt && rt_extensions_present(has_ext);
            let win32_interop = has_ext(khr::external_memory_win32::NAME)
                && has_ext(khr::external_semaphore_win32::NAME);
            let fd_interop = fd_interop_wanted(cfg!(windows), has_ext(khr::external_memory_fd::NAME));
            let memory_budget = has_ext(ext::memory_budget::NAME);

            let mut id_props = vk::PhysicalDeviceIDProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id_props);
            instance.get_physical_device_properties2(pd, &mut props2);
            let props = props2.properties;
            // Vulkan 1.3: synchronization2 / maintenance4 (mem.rs barriers) are core there and enabled at creation.
            if props.api_version < vk::make_api_version(0, 1, 3, 0) {
                continue;
            }

            let qprops = instance.get_physical_device_queue_family_properties(pd);
            let all = vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE | vk::QueueFlags::TRANSFER;
            let gfx = qprops.iter().position(|q| q.queue_flags.contains(all));
            let compute = qprops.iter().position(|q| {
                q.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && q.queue_flags.contains(vk::QueueFlags::TRANSFER)
            });
            let (qfam, graphics) = match (gfx, compute) {
                (Some(q), _) => (q, true),
                (None, Some(q)) => (q, false),
                (None, None) => continue,
            };

            let name = CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
            let cpu = props.device_type == vk::PhysicalDeviceType::CPU;
            let score = cpu_device_score(
                device_score(discrete, rt, graphics, props.vendor_id == 0x10DE, win32_interop),
                cpu,
            );
            let device_luid = luid_if_valid(id_props.device_luid_valid != 0, id_props.device_luid);
            out.push(PickedDevice {
                physical_device: pd,
                index: index as u32,
                queue_family: qfam as u32,
                device_name: name,
                device_uuid: id_props.device_uuid,
                driver_uuid: id_props.driver_uuid,
                device_luid,
                supports_win32_interop: win32_interop,
                supports_fd_interop: fd_interop,
                supports_memory_budget: memory_budget,
                supports_rt: rt,
                supports_graphics: graphics,
                discrete,
                cpu,
                score,
            });
        }
        Ok(out)
    }

    /// Queries live OS/driver GPU device-local VRAM `(total, usage, budget)` in bytes.
    pub fn query_vram_budget(&self) -> (u64, u64, u64) {
        if self.supports_memory_budget {
            let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
            unsafe {
                self.instance
                    .get_physical_device_memory_properties2(self.physical_device, &mut props2);
            }
            let mp = props2.memory_properties;
            let mut total = 0u64;
            let mut usage = 0u64;
            let mut budget = 0u64;
            for i in 0..mp.memory_heap_count as usize {
                let heap = mp.memory_heaps[i];
                if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    total = total.saturating_add(heap.size);
                    usage = usage.saturating_add(budget_props.heap_usage[i]);
                    budget = budget.saturating_add(budget_props.heap_budget[i]);
                }
            }
            if total > 0 && budget > 0 {
                // what is on its way back is free to who asks: `allocate` waits for it where it is needed
                return (total, usage.saturating_sub(self.let_go.owed()), budget);
            }
        }
        (self.total_vram_bytes, 0, (self.total_vram_bytes * 80) / 100)
    }

    /// vkAllocateMemory. What was let go and is still on its way back is waited for where this needs its room: the card
    /// refused, or it would have to move memory out to fit both.
    pub fn allocate(&self, ci: &vk::MemoryAllocateInfo<'_>) -> Result<vk::DeviceMemory, vk::Result> {
        let owed = self.let_go.owed();
        if owed > 0 {
            let (_, usage, budget) = self.query_vram_budget();
            if usage.saturating_add(owed).saturating_add(ci.allocation_size) > budget {
                self.let_go.settle();
            }
        }
        match unsafe { self.device.allocate_memory(ci, None) } {
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY) if self.let_go.settle() => unsafe { self.device.allocate_memory(ci, None) },
            r => r,
        }
    }

    /// vkFreeMemory of `size` bytes that nothing is bound to and nothing has mapped any more; a large piece's on a thread
    /// of its own.
    pub fn give_back(&self, memory: vk::DeviceMemory, size: u64) {
        if memory != vk::DeviceMemory::null() && !self.let_go.take(memory, size) {
            unsafe { self.device.free_memory(memory, None) };
        }
    }

    pub fn vram_free_headroom(&self) -> u64 {
        let (_, usage, budget) = self.query_vram_budget();
        headroom(budget, usage, CARD_ROOM.load(std::sync::atomic::Ordering::Acquire))
    }

    /// LUNA-NEXT rank 4 (out-of-core geometry): bytes the driver's memory budget still allows in the heaps that are
    /// not device-local (the system RAM the GPU maps); 0 when unknown (no VK_EXT_memory_budget).
    pub fn host_heap_free(&self) -> u64 {
        if !self.supports_memory_budget {
            return 0;
        }
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props2 = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        unsafe {
            self.instance.get_physical_device_memory_properties2(self.physical_device, &mut props2);
        }
        let mp = props2.memory_properties;
        (0..mp.memory_heap_count as usize)
            .filter(|&i| !mp.memory_heaps[i].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|i| budget_props.heap_budget[i].saturating_sub(budget_props.heap_usage[i]))
            .sum()
    }

    /// A memory type of `type_bits` with every flag of `want` and none of `avoid` (system RAM the GPU reads: want
    /// HOST_VISIBLE, avoid DEVICE_LOCAL, so a resizable-BAR type, which is VRAM, is never taken for it).
    pub fn find_memory_type_without(
        &self,
        type_bits: u32,
        want: vk::MemoryPropertyFlags,
        avoid: vk::MemoryPropertyFlags,
    ) -> Result<u32, String> {
        (0..self.mem_props.memory_type_count)
            .find(|&i| {
                let f = self.mem_props.memory_types[i as usize].property_flags;
                (type_bits & (1 << i)) != 0 && f.contains(want) && !f.intersects(avoid)
            })
            .ok_or_else(|| format!("No Vulkan memory type with {want:?} and without {avoid:?} (bits={type_bits:#x})"))
    }

    /// What a render needs of the card besides the scene, of what is free now (vram_budget.rs render_floor_bytes).
    pub fn render_floor(&self) -> u64 {
        let held = self.texture_pool_held.load(std::sync::atomic::Ordering::Relaxed);
        crate::vram_budget::render_floor_bytes(self.total_vram_bytes, held)
    }

    pub fn vram_safety_reserve(&self) -> u64 {
        (self.total_vram_bytes / 8).clamp(384 * 1024 * 1024, 1024 * 1024 * 1024)
    }

    pub fn find_memory_type(&self, type_bits: u32, flags: vk::MemoryPropertyFlags) -> Result<u32, String> {
        for i in 0..self.mem_props.memory_type_count {
            if (type_bits & (1 << i)) != 0
                && self.mem_props.memory_types[i as usize]
                    .property_flags
                    .contains(flags)
            {
                return Ok(i);
            }
        }
        Err(format!("No suitable Vulkan memory type (bits={type_bits:#x}, flags={flags:?})"))
    }

    /// The GPU stopped answering here (`lost`): every submit and wait returns `GPU_LOST_ERROR` from then on.
    pub fn is_lost(&self) -> bool {
        self.lost.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Err(`GPU_LOST_ERROR`) once the context is lost: the first thing every submit and wait does.
    pub fn check_alive(&self) -> Result<(), String> {
        if self.is_lost() {
            Err(GPU_LOST_ERROR.to_string())
        } else {
            Ok(())
        }
    }

    /// The longest each later wait may take (a final's FINAL_WAIT_TIMEOUT_SECS, the live view's GPU_WAIT_TIMEOUT_SECS).
    pub fn set_wait_limit(&self, secs: u64) {
        self.wait_limit_secs.store(secs, std::sync::atomic::Ordering::Release);
    }

    /// The card's memory in words, for an error: what this process holds, its budget, its room beside other programs.
    pub fn memory_words(&self) -> String {
        let (total, usage, budget) = self.query_vram_budget();
        let room = match CARD_ROOM.load(std::sync::atomic::Ordering::Acquire) {
            0 => String::new(),
            b => format!(", {} MB of the card was free for it beside other programs", b >> 20),
        };
        format!("Luna held {} MB, its budget {} MB of the card's {} MB{room}", usage >> 20, budget >> 20, total >> 20)
    }

    /// Marks the context lost (and the process: `any_device_lost`); `why` is printed the first time only, with the
    /// card's memory, and kept for the refusal (`lost_why`).
    pub fn mark_lost(&self, why: &str) {
        if !self.lost.swap(true, std::sync::atomic::Ordering::AcqRel) {
            LOST_CONTEXTS.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
            let why = format!("{why}; {}", self.memory_words());
            *LOST_WHY.lock().unwrap_or_else(|e| e.into_inner()) = why.clone();
            eprintln!("[rostrum-rt] {why}; this device's work stops here (every later call fails at once)");
        }
    }

    /// The bounded form of `vkWaitForFences(all)`: at most the wait limit (`set_wait_limit`), a line in the log each
    /// GPU_WAIT_TIMEOUT_SECS it is not done. A timeout or a lost device marks the context lost (printed once: "GPU wait
    /// timed out after N s (VK_TIMEOUT) at <site>") and returns Err; a lost context returns Err at once without waiting.
    pub fn wait_fences_at(&self, fences: &[vk::Fence], site: &str) -> Result<(), String> {
        self.check_alive()?;
        if fences.is_empty() {
            return Ok(());
        }
        let limit = self.wait_limit_secs.load(std::sync::atomic::Ordering::Acquire).max(GPU_WAIT_TIMEOUT_SECS);
        let mut waited = 0u64;
        let r = loop {
            let slice = (limit - waited).min(GPU_WAIT_TIMEOUT_SECS);
            let r = unsafe { self.device.wait_for_fences(fences, true, slice * 1_000_000_000) };
            waited += slice;
            if r != Err(vk::Result::TIMEOUT) || waited >= limit {
                break r;
            }
            eprintln!("[rostrum-rt] the GPU is still at work after {waited} s at {site}, waiting up to {limit} s; {}", self.memory_words());
        };
        match wait_outcome(r) {
            WaitOutcome::Done => Ok(()),
            WaitOutcome::TimedOut => {
                self.mark_lost(&format!("GPU wait timed out after {limit} s (VK_TIMEOUT) at {site}"));
                Err(GPU_LOST_ERROR.to_string())
            }
            WaitOutcome::DeviceLost => {
                self.mark_lost(&format!("GPU device lost (VK_ERROR_DEVICE_LOST) at {site}"));
                Err(GPU_LOST_ERROR.to_string())
            }
            WaitOutcome::Other(e) => Err(format!("wait for the GPU at {site}: {e}")),
        }
    }

    /// `wait_fences_at` with the caller's `file:line` as the site.
    #[track_caller]
    pub fn wait_fences(&self, fences: &[vk::Fence]) -> Result<(), String> {
        let site = site_of(std::panic::Location::caller());
        self.wait_fences_at(fences, &site)
    }

    /// Records `f` into `cmd` (of `build_queue`'s family) and gives it to that queue, `fence` its end. Nothing it touches is
    /// a shared image, so it takes none back.
    pub fn submit_build(&self, cmd: vk::CommandBuffer, fence: vk::Fence, f: impl FnOnce(vk::CommandBuffer)) -> Result<(), String> {
        self.check_alive()?;
        let (queue, _) = self.build_queue.ok_or("no queue to build on")?;
        let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let cmds = [cmd];
        unsafe {
            self.device.reset_fences(&[fence]).map_err(|e| format!("a build's fence: {e}"))?;
            self.device.begin_command_buffer(cmd, &begin).map_err(|e| format!("a build's command buffer: {e}"))?;
            f(cmd);
            self.device.end_command_buffer(cmd).map_err(|e| format!("a build's command buffer: {e}"))?;
            match self.device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence) {
                Err(vk::Result::ERROR_DEVICE_LOST) => {
                    self.mark_lost("GPU device lost (VK_ERROR_DEVICE_LOST) at a build aside");
                    Err(GPU_LOST_ERROR.to_string())
                }
                r => r.map_err(|e| format!("queue_submit(a build aside): {e}")),
            }
        }
    }

    /// The families that read or write a buffer of `usage`, where they are more than `queue`'s own: what the structures are
    /// built from, and they themselves. (A buffer both may use at any time costs nothing on a desktop card.)
    pub fn families_of(&self, usage: vk::BufferUsageFlags) -> Option<[u32; 2]> {
        let both = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        self.build_queue.filter(|_| usage.intersects(both)).map(|(_, f)| [self.queue_family, f])
    }

    /// The bounded form of `vkDeviceWaitIdle`: everything submitted to this context's `queue` (every submit and sparse
    /// bind but the builds aside, which their owner waits for) has finished. An empty submission with a fence on the
    /// queue signals once all work submitted before it has completed; that fence is waited for with the limit.
    #[track_caller]
    pub fn wait_idle(&self) -> Result<(), String> {
        let site = site_of(std::panic::Location::caller());
        self.wait_idle_at(&site)
    }

    pub fn wait_idle_at(&self, site: &str) -> Result<(), String> {
        self.check_alive()?;
        unsafe {
            let fence = self
                .device
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(|e| format!("wait idle at {site}: create_fence: {e}"))?;
            if let Err(e) = self.device.queue_submit(self.queue, &[], fence) {
                self.device.destroy_fence(fence, None);
                if e == vk::Result::ERROR_DEVICE_LOST {
                    self.mark_lost(&format!("GPU device lost (VK_ERROR_DEVICE_LOST) at {site}"));
                    return Err(GPU_LOST_ERROR.to_string());
                }
                return Err(format!("wait idle at {site}: queue_submit: {e}"));
            }
            let r = self.wait_fences_at(&[fence], site);
            // a fence still pending on a queue that stopped answering is never destroyed (it may still be signalled)
            if r.is_ok() || !self.is_lost() {
                self.device.destroy_fence(fence, None);
            }
            r
        }
    }

    /// The view's copy of the shared picture is on its queue, `signalled` its last act: whatever is submitted here next
    /// takes the shared images back only after it. (That copy waits for the picture's own frame, submitted here before:
    /// the two queues take turns, and the processor waits for neither.)
    pub fn after_the_view(&self, signalled: vk::Semaphore) {
        *self.view_copy.lock().unwrap_or_else(|e| e.into_inner()) = Some(signalled);
    }


    /// The semaphore a next submission is to wait on, forgotten (before it is destroyed).
    pub fn forget_the_view(&self) -> Option<vk::Semaphore> {
        self.view_copy.lock().unwrap_or_else(|e| e.into_inner()).take()
    }

    /// A queue submit; VK_ERROR_DEVICE_LOST marks the context lost. Every command buffer of this context goes through
    /// here, and takes the shared images back first: so the view's copy of them is waited for here, once.
    unsafe fn queue_submit_checked(
        &self,
        submits: &[vk::SubmitInfo],
        fence: vk::Fence,
        what: &str,
    ) -> Result<(), String> {
        let mut view = self.view_copy.lock().unwrap_or_else(|e| e.into_inner());
        let wait: Vec<vk::Semaphore> = view.iter().copied().collect();
        let stage = [vk::PipelineStageFlags::ALL_COMMANDS];
        // (a batch of its own, before the others: a semaphore wait holds back everything later in submission order)
        let first = vk::SubmitInfo::default().wait_semaphores(&wait).wait_dst_stage_mask(&stage[..wait.len()]);
        let all: Vec<vk::SubmitInfo> = wait.iter().map(|_| first).chain(submits.iter().copied()).collect();
        match self.device.queue_submit(self.queue, &all, fence) {
            Ok(()) => {
                if view.take().is_some() && share_trace() {
                    eprintln!("[rostrum-rt-share] luna submit at {what}: after the view's copy, on the card");
                }
                Ok(())
            }
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                self.mark_lost(&format!("GPU device lost (VK_ERROR_DEVICE_LOST) at {what}"));
                Err(GPU_LOST_ERROR.to_string())
            }
            Err(e) => Err(format!("queue_submit({what}): {e}")),
        }
    }

    /// Registers (`exported` true, at creation) or forgets (false, at destruction) an image another device imports. A
    /// new one is owned by this queue family, in UNDEFINED layout, until the next command buffer recorded here (the
    /// targets' first transition to GENERAL) hands it out at its end; from then on it is handed out between
    /// submissions.
    pub fn note_exported_image(&self, image: vk::Image, exported: bool) {
        let mut v = self.exported_images.lock().unwrap_or_else(|e| e.into_inner());
        v.retain(|(i, _)| *i != image);
        if exported {
            v.push((image, false));
        }
    }

    /// Recorded first in every command buffer of this context: the exported images taken back from
    /// `VK_QUEUE_FAMILY_EXTERNAL` in GENERAL (the layout they were handed out in, and the one the importer hands them
    /// back in). The count of images taken back.
    unsafe fn take_back_exported(&self, cmd: vk::CommandBuffer) -> usize {
        let v = self.exported_images.lock().unwrap_or_else(|e| e.into_inner());
        let barriers: Vec<vk::ImageMemoryBarrier2> = v
            .iter()
            .filter(|(_, out)| *out)
            .map(|&(image, _)| {
                vk::ImageMemoryBarrier2::default()
                    // an acquire's source access is ignored (the release on the other side made the writes available)
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::NONE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(self.queue_family)
                    .image(image)
                    .subresource_range(exported_range())
            })
            .collect();
        if !barriers.is_empty() {
            let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
            self.device.cmd_pipeline_barrier2(cmd, &dep);
        }
        barriers.len()
    }

    /// Recorded last in every command buffer of this context: every exported image handed out to
    /// `VK_QUEUE_FAMILY_EXTERNAL` in GENERAL, its writes made available. The count of images handed out.
    unsafe fn hand_out_exported(&self, cmd: vk::CommandBuffer) -> usize {
        let mut v = self.exported_images.lock().unwrap_or_else(|e| e.into_inner());
        let barriers: Vec<vk::ImageMemoryBarrier2> = v
            .iter()
            .map(|&(image, _)| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    // a release's destination scope is ignored (the acquire on the other side carries it)
                    .dst_stage_mask(vk::PipelineStageFlags2::NONE)
                    .dst_access_mask(vk::AccessFlags2::NONE)
                    .old_layout(vk::ImageLayout::GENERAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_queue_family_index(self.queue_family)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .image(image)
                    .subresource_range(exported_range())
            })
            .collect();
        if !barriers.is_empty() {
            let dep = vk::DependencyInfo::default().image_memory_barriers(&barriers);
            self.device.cmd_pipeline_barrier2(cmd, &dep);
        }
        for e in v.iter_mut() {
            e.1 = true;
        }
        barriers.len()
    }

    /// The share trace's line for a buffer a frame binds, destroyed and made again: whether the new one got the old
    /// one's handle value (a descriptor compared by handle would then have pointed at freed memory).
    pub fn trace_replaced_buffer(&self, what: &str, old: vk::Buffer, new: vk::Buffer) {
        if share_trace() {
            use ash::vk::Handle;
            eprintln!(
                "[rostrum-rt-share] replaced {what} buffer: old {:#x}, new {:#x} (same handle value: {})",
                old.as_raw(),
                new.as_raw(),
                if old == new && old != vk::Buffer::null() { "YES" } else { "no" }
            );
        }
    }

    /// The share trace's line for a command buffer that took back / handed out exported images.
    fn trace_ownership(&self, what: &str, back: usize, out: usize) {
        if share_trace() && (back > 0 || out > 0) {
            eprintln!(
                "[rostrum-rt-share] luna {what}: {back} shared image(s) taken back from EXTERNAL (GENERAL) first, \
                 {out} handed out to EXTERNAL (GENERAL) last"
            );
        }
    }

    /// What a buffer, image or descriptor about to be freed, rebound or rewritten may still be in use by: every
    /// async frame, a still view's batch left running (`CmdRing::leave_running`), and what was queued ahead of the next
    /// frame (`submit_ahead`: a refit, a row of vertices). Every other submission is waited for before its call returns
    /// (`submit_one_shot`, sparse binds, the wavefront `CmdRing` at any other render's end), and a deferred texture upload writes only its own new image
    /// (`GpuTexture::destroy` waits for those). So unlike `wait_idle` this never waits behind queued texture uploads:
    /// a resize, an edit or a streaming tick costs at most the frame in flight. `wait_idle` stays for teardown.
    #[track_caller]
    pub fn wait_in_flight(&self) -> Result<(), String> {
        let site = site_of(std::panic::Location::caller());
        self.wait_async_at(&site)?;
        self.wait_ahead_at(&site)
    }

    /// The newest `submit_ahead` done, and with it every submission before it (a fence covers all that is earlier in the
    /// queue's order).
    fn wait_ahead_at(&self, site: &str) -> Result<(), String> {
        use std::sync::atomic::Ordering::{AcqRel, Acquire};
        let newest = self.ahead.load(Acquire);
        if newest == 0 {
            return Ok(());
        }
        {
            let pending = self.pending_uploads.lock().unwrap_or_else(|p| p.into_inner());
            // (none: freed as done)
            if let Some(p) = pending.iter().find(|p| p.serial == newest) {
                self.wait_fences_at(&[p.fence], &format!("{site} (queued ahead of the frame)"))?;
            }
        }
        self.ahead.swap(0, AcqRel);
        Ok(())
    }

    /// Every async frame done: what a frame about to be recorded shares with them (its uniforms, its targets, its
    /// command buffer) is free. What was queued ahead of the frame is not waited for (`wait_in_flight`). Only a submission
    /// that was queued is waited for (`FrameSlot::pending`): a fence reset
    /// whose submit then failed never signals, and waiting on it would only run into the time limit.
    #[track_caller]
    pub fn wait_async(&self) -> Result<(), String> {
        let site = site_of(std::panic::Location::caller());
        self.wait_async_at(&site)
    }

    /// See `async_waited_ms`.
    pub fn last_async_wait_ms(&self) -> u32 {
        self.async_waited_ms.load(std::sync::atomic::Ordering::Acquire)
    }

    /// See `async_waited_us`.
    pub fn async_waits_us(&self) -> u64 {
        self.async_waited_us.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Whether the last async frame, or a batch left running, is still at work: `wait_async` would wait now. (False on a
    /// card that no longer answers: the wait says so.)
    pub fn frame_running(&self) -> bool {
        let runs = |fence: vk::Fence| unsafe { self.device.get_fence_status(fence) } == Ok(false);
        let aside = *self.aside.lock().unwrap_or_else(|p| p.into_inner());
        (aside != vk::Fence::null() && runs(aside))
            || self.frames.iter().any(|f| f.pending.load(std::sync::atomic::Ordering::Acquire) && runs(f.fence))
    }

    fn wait_async_at(&self, site: &str) -> Result<(), String> {
        self.check_alive()?;
        {
            let mut aside = self.aside.lock().unwrap_or_else(|p| p.into_inner());
            if *aside != vk::Fence::null() {
                self.wait_fences_at(&[*aside], &format!("{site} (a render's batch)"))?;
                *aside = vk::Fence::null();
            }
        }
        self.wait_frames_at(&[0, 1], site)
    }

    /// The frames in `slots` done.
    fn wait_frames_at(&self, slots: &[usize], site: &str) -> Result<(), String> {
        let there: Vec<&FrameSlot> =
            slots.iter().map(|&s| &self.frames[s]).filter(|f| f.pending.load(std::sync::atomic::Ordering::Acquire)).collect();
        if there.is_empty() {
            return Ok(());
        }
        let from = std::time::Instant::now();
        let fences: Vec<vk::Fence> = there.iter().map(|f| f.fence).collect();
        self.wait_fences_at(&fences, &format!("{site} (an async frame)"))?;
        let waited = from.elapsed();
        self.async_waited_ms.store(waited.as_millis() as u32, std::sync::atomic::Ordering::Release);
        self.async_waited_us.fetch_add(waited.as_micros() as u64, std::sync::atomic::Ordering::AcqRel);
        // (which step of a slow picture stood for the card: the steps' own times don't tell)
        if waited.as_millis() >= 30 && crate::renderer::perf_info_on() {
            eprintln!("perf-info 3d rt.wait {:.1} ms at={site}", waited.as_secs_f64() * 1000.0);
        }
        there.iter().for_each(|f| f.pending.store(false, std::sync::atomic::Ordering::Release));
        Ok(())
    }

    /// A view a descriptor set may name goes.
    pub fn drop_view(&self, view: vk::ImageView) {
        unsafe { self.device.destroy_image_view(view, None) };
        self.views_gone.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }

    /// The frame before the last one submitted done: what it used is the next one's to write. Asked right after a
    /// `submit_frame`, so at most one frame is on the card when the host next reads the pointer: its answer comes no later
    /// than with one frame at a time, and the card has work while the next is made ready.
    #[track_caller]
    pub fn wait_frame_before(&self) -> Result<(), String> {
        let site = site_of(std::panic::Location::caller());
        self.check_alive()?;
        self.wait_frames_at(&[self.frame_next.load(std::sync::atomic::Ordering::Acquire)], &site)
    }

    /// A frame submitted once every earlier one is done.
    #[track_caller]
    pub fn submit_async<F: FnOnce(vk::CommandBuffer)>(
        &self,
        wait_sem: Option<vk::Semaphore>,
        signal_sem: Option<vk::Semaphore>,
        f: F,
    ) -> Result<(), String> {
        let site = site_of(std::panic::Location::caller());
        self.wait_async_at(&site)?;
        self.send_frame(wait_sem, signal_sem, f, &site)
    }

    /// A frame queued behind the last one, which may still be drawn: `f` begins with a barrier against all it did, and
    /// writes nothing it reads from the processor (raster.rs `RasterState::turn`).
    #[track_caller]
    pub fn submit_frame<F: FnOnce(vk::CommandBuffer)>(&self, signal_sem: Option<vk::Semaphore>, f: F) -> Result<(), String> {
        let site = site_of(std::panic::Location::caller());
        self.wait_frame_before()?;
        self.send_frame(None, signal_sem, f, &site)
    }

    /// Into the next slot, which is free.
    fn send_frame<F: FnOnce(vk::CommandBuffer)>(
        &self,
        wait_sem: Option<vk::Semaphore>,
        signal_sem: Option<vk::Semaphore>,
        f: F,
        site: &str,
    ) -> Result<(), String> {
        let at = self.frame_next.load(std::sync::atomic::Ordering::Acquire);
        let FrameSlot { cmd, fence, pending } = &self.frames[at];
        let (cmd, fence) = (*cmd, *fence);
        unsafe {
            self.device
                .reset_fences(&[fence])
                .map_err(|e| format!("reset a frame's fence: {e}"))?;
            self.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("reset a frame's command buffer: {e}"))?;

            let begin_ci = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(cmd, &begin_ci)
                .map_err(|e| format!("begin a frame's command buffer: {e}"))?;

            let back = self.take_back_exported(cmd);
            f(cmd);
            let out = self.hand_out_exported(cmd);

            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end a frame's command buffer: {e}"))?;

            let cmds = [cmd];
            let wait_sems: Vec<vk::Semaphore> = wait_sem.into_iter().collect();
            let wait_stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_sems.len()];
            let sig_sems: Vec<vk::Semaphore> = signal_sem.into_iter().collect();
            let mut submit = vk::SubmitInfo::default().command_buffers(&cmds);
            if !wait_sems.is_empty() {
                submit = submit
                    .wait_semaphores(&wait_sems)
                    .wait_dst_stage_mask(&wait_stages);
            }
            if !sig_sems.is_empty() {
                submit = submit.signal_semaphores(&sig_sems);
            }
            self.queue_submit_checked(&[submit], fence, &format!("{site} (async)"))?;
            pending.store(true, std::sync::atomic::Ordering::Release);
            self.frame_next.store(1 - at, std::sync::atomic::Ordering::Release);
            // (its fence covers what was queued ahead of it)
            self.ahead.store(0, std::sync::atomic::Ordering::Release);
            if share_trace() {
                let n = ASYNC_SUBMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                eprintln!(
                    "[rostrum-rt-share] luna submit {n} at {site}: waits a semaphore {}, signals a semaphore {}; \
                     ownership: {back} shared image(s) taken back from EXTERNAL first, {out} handed out last \
                     (GENERAL)",
                    if wait_sem.is_some() { "yes" } else { "no" },
                    if signal_sem.is_some() { "yes" } else { "no" }
                );
            }
        }
        Ok(())
    }

    /// The number of the newest deferred upload (0: none yet), and of the oldest not known to be done (`reclaim_uploads`
    /// looks): what an upload reads can go once every one up to it is done.
    pub fn last_upload(&self) -> u64 {
        self.uploads.load(std::sync::atomic::Ordering::Acquire)
    }

    /// How many submissions were waited for so far.
    pub fn waited_for(&self) -> u64 {
        self.one_shots.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Whether something is queued ahead of a frame that has not come yet.
    pub fn queued_ahead(&self) -> bool {
        self.ahead.load(std::sync::atomic::Ordering::Acquire) != 0
    }

    pub fn oldest_upload(&self) -> Option<u64> {
        let pending = match self.pending_uploads.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        pending.iter().map(|p| p.serial).min()
    }

    /// Frees deferred uploads whose fence has signalled; with `wait_all`, waits for every one first.
    pub fn reclaim_uploads(&self, wait_all: bool) {
        let mut pending = match self.pending_uploads.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if pending.is_empty() {
            return;
        }
        // a wait that fails (time limit, device lost) frees only what has signalled: an upload still on a queue that
        // stopped answering keeps its staging memory (freed under a running copy, it would fault the GPU)
        let waited = wait_all && {
            let fences: Vec<vk::Fence> = pending.iter().map(|p| p.fence).collect();
            match self.wait_fences(&fences) {
                Ok(()) => true,
                Err(e) => {
                    eprintln!("[rostrum-rt] reclaim uploads: {e}");
                    false
                }
            }
        };
        unsafe {
            let mut keep = Vec::with_capacity(pending.len());
            for p in pending.drain(..) {
                if waited || self.device.get_fence_status(p.fence).unwrap_or(false) {
                    self.free_pending_upload(&p);
                } else {
                    keep.push(p);
                }
            }
            *pending = keep;
        }
    }

    /// A command buffer to record once, and its fence, unsignalled: one that is done with, else a new one: a picture makes
    /// tens of submissions, and the driver has nothing to allocate for them.
    unsafe fn take_cmd(&self) -> Result<(vk::CommandBuffer, vk::Fence), String> {
        let spare = self.spare_cmds.lock().unwrap_or_else(|p| p.into_inner()).pop();
        if let Some((cmd, fence)) = spare {
            return match self.device.reset_fences(&[fence]) {
                Ok(()) => Ok((cmd, fence)),
                Err(e) => {
                    self.device.destroy_fence(fence, None);
                    self.device.free_command_buffers(self.cmd_pool, &[cmd]);
                    Err(format!("reset_fences: {e}"))
                }
            };
        }
        let alloc_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = self.device.allocate_command_buffers(&alloc_ci).map_err(|e| format!("allocate_command_buffers: {e}"))?[0];
        match self.device.create_fence(&vk::FenceCreateInfo::default(), None) {
            Ok(fence) => Ok((cmd, fence)),
            Err(e) => {
                self.device.free_command_buffers(self.cmd_pool, &[cmd]);
                Err(format!("create_fence: {e}"))
            }
        }
    }

    /// `take_cmd`'s back, not on the queue (done, or never submitted): the next `begin` resets it.
    unsafe fn give_cmd(&self, cmd: vk::CommandBuffer, fence: vk::Fence) {
        let mut spare = self.spare_cmds.lock().unwrap_or_else(|p| p.into_inner());
        if spare.len() < SPARE_CMDS {
            spare.push((cmd, fence));
        } else {
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.cmd_pool, &[cmd]);
        }
    }

    unsafe fn free_pending_upload(&self, p: &PendingUpload) {
        self.give_cmd(p.cmd, p.fence);
        if p.staging_mapped {
            self.device.unmap_memory(p.staging_memory);
        }
        self.device.destroy_buffer(p.staging_buffer, None);
        self.device.free_memory(p.staging_memory, None);
    }

    /// `submit_upload_deferred` of work the next frame reads the scene from (acceleration structures brought to a pose, rows
    /// of vertices or instances): it runs after every submission so far and before the frame, and nobody waits. `f`
    /// begins with a barrier against all that ran before and ends with one for all that comes. `staging`: what it copies
    /// from, freed once it is done; None: it copies nothing. What it writes is freed after `wait_in_flight`.
    pub fn submit_ahead<F: FnOnce(vk::CommandBuffer)>(&self, staging: Option<crate::mem::GpuBuffer>, f: F) -> Result<(), String> {
        let (buffer, memory, mapped, bytes) =
            staging.as_ref().map_or((vk::Buffer::null(), vk::DeviceMemory::null(), false, 0), |s| (s.buffer, s.memory, !s.mapped.is_null(), s.size));
        match self.submit_upload_deferred(buffer, memory, mapped, bytes, f) {
            Ok(()) => {
                std::mem::forget(staging); // the context's now
                self.ahead.store(self.last_upload(), std::sync::atomic::Ordering::Release);
                Ok(())
            }
            Err(e) => {
                if let Some(s) = staging {
                    s.destroy(self);
                }
                Err(e)
            }
        }
    }

    /// A texture upload recorded by `f` and submitted WITHOUT waiting for it: the staging buffer (`staging_buffer` /
    /// `staging_memory`, `staging_mapped` = still host-mapped, `bytes` its size) is owned by the context from here
    /// on and freed once the copy is done. Later submits on the queue run after it, so a frame never samples a
    /// half-written image; `reclaim_uploads(true)` waits for all of them (GpuTexture::destroy calls it). On an
    /// error nothing is pending and the caller still owns (and must free) the staging buffer.
    pub fn submit_upload_deferred<F: FnOnce(vk::CommandBuffer)>(
        &self,
        staging_buffer: vk::Buffer,
        staging_memory: vk::DeviceMemory,
        staging_mapped: bool,
        bytes: u64,
        f: F,
    ) -> Result<(), String> {
        self.check_alive()?;
        // keep the in-flight set bounded: wait for the oldest uploads past the limits
        {
            let mut pending = match self.pending_uploads.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let state: Vec<(bool, u64)> = pending
                .iter()
                .map(|p| (unsafe { self.device.get_fence_status(p.fence) }.unwrap_or(true), p.bytes))
                .collect();
            let drain = uploads_to_drain(&state, bytes);
            let mut keep = Vec::with_capacity(pending.len());
            let mut waited = 0usize;
            let mut failed: Option<String> = None;
            for (p, (done, _)) in pending.drain(..).zip(state) {
                let must_wait = !done && waited < drain && failed.is_none();
                let mut freed_ok = done;
                if must_wait {
                    waited += 1;
                    match self.wait_fences(&[p.fence]) {
                        Ok(()) => freed_ok = true,
                        Err(e) => failed = Some(e),
                    }
                }
                if freed_ok {
                    unsafe { self.free_pending_upload(&p) };
                } else {
                    keep.push(p);
                }
            }
            *pending = keep;
            if let Some(e) = failed {
                return Err(e);
            }
        }
        unsafe {
            let (cmd, fence) = self.take_cmd()?;
            let begin_ci = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            if let Err(e) = self.device.begin_command_buffer(cmd, &begin_ci) {
                self.give_cmd(cmd, fence);
                return Err(format!("begin_command_buffer: {e}"));
            }
            let back = self.take_back_exported(cmd);
            f(cmd);
            let out = self.hand_out_exported(cmd);
            self.trace_ownership("deferred upload", back, out);
            if let Err(e) = self.device.end_command_buffer(cmd) {
                self.give_cmd(cmd, fence);
                return Err(format!("end_command_buffer: {e}"));
            }
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            if let Err(e) = self.queue_submit_checked(&submit, fence, "deferred upload") {
                self.give_cmd(cmd, fence);
                return Err(e);
            }
            let mut pending = match self.pending_uploads.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            let serial = self.uploads.fetch_add(1, std::sync::atomic::Ordering::AcqRel) + 1;
            pending.push(PendingUpload { fence, cmd, staging_buffer, staging_memory, staging_mapped, bytes, serial });
        }
        Ok(())
    }

    /// Records `f`, submits it and waits for it (at most `GPU_WAIT_TIMEOUT_SECS`; the caller's `file:line` names
    /// the site when it times out).
    #[track_caller]
    pub fn submit_one_shot<F: FnOnce(vk::CommandBuffer)>(&self, f: F) -> Result<(), String> {
        let site = site_of(std::panic::Location::caller());
        self.wait_async_at(&site)?;
        self.reclaim_uploads(false);
        unsafe {
            let (cmd, fence) = self.take_cmd()?;

            let begin_ci = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(cmd, &begin_ci)
                .map_err(|e| format!("begin_command_buffer: {e}"))?;

            let back = self.take_back_exported(cmd);
            f(cmd);
            let out = self.hand_out_exported(cmd);
            self.trace_ownership(&format!("one-shot at {site}"), back, out);

            self.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("end_command_buffer: {e}"))?;

            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            if let Err(e) = self.queue_submit_checked(&submit, fence, &format!("{site} (one-shot)")) {
                self.give_cmd(cmd, fence);
                return Err(e);
            }
            self.one_shots.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // a command buffer still on a queue that stopped answering is never freed (nor its fence destroyed)
            self.wait_fences_at(&[fence], &format!("{site} (one-shot)"))?;
            self.ahead.store(0, std::sync::atomic::Ordering::Release);

            self.give_cmd(cmd, fence);
        }
        Ok(())
    }

    /// A command buffer another thread recorded, from a pool of its own, submitted and waited for.
    pub fn submit_recorded(&self, cmd: vk::CommandBuffer, what: &str) -> Result<(), String> {
        let cmds = [cmd];
        let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
        unsafe {
            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| format!("create_fence: {e}"))?;
            let sent = self.queue_submit_checked(&submit, fence, what);
            // (on a queue that stopped answering it stays, as the command buffer does)
            if sent.is_ok() {
                self.wait_fences_at(&[fence], what)?;
            }
            self.device.destroy_fence(fence, None);
            sent
        }
    }

    pub fn create_exportable_semaphore(&self) -> Result<(vk::Semaphore, isize), String> {
        let ext = self
            .ext_sem_win32
            .as_ref()
            .ok_or_else(|| "VK_KHR_external_semaphore_win32 unavailable".to_string())?;
        unsafe {
            let mut export_ci = vk::ExportSemaphoreCreateInfo::default()
                .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32);
            let sem_ci = vk::SemaphoreCreateInfo::default().push_next(&mut export_ci);
            let sem = self
                .device
                .create_semaphore(&sem_ci, None)
                .map_err(|e| format!("create_semaphore: {e}"))?;
            let get_info = vk::SemaphoreGetWin32HandleInfoKHR::default()
                .semaphore(sem)
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32);
            let handle = ext
                .get_semaphore_win32_handle(&get_info)
                .map_err(|e| format!("get_semaphore_win32_handle: {e}"))?;
            Ok((sem, handle as isize))
        }
    }
}

// =====================================================================================================================
// GPU per-stage timestamps (`ROSTRUM_RT_TIMESTAMPS=1`)
// =====================================================================================================================

/// `ROSTRUM_RT_TIMESTAMPS=1` (or `true`) turns on the per-stage GPU timing summary. Unset: no query pool exists and
/// no timestamp is written (zero overhead).
pub fn timestamps_requested() -> bool {
    timestamps_flag(std::env::var("ROSTRUM_RT_TIMESTAMPS").ok().as_deref())
}

pub fn timestamps_flag(v: Option<&str>) -> bool {
    v.map_or(false, |v| v == "1" || v.eq_ignore_ascii_case("true"))
}

/// The timed stages of a Luna frame, in report order. GPU stages are measured with `vkCmdWriteTimestamp2`
/// (ALL_COMMANDS, so each range covers the stage's dispatches and nothing queued before it); `OidnRun` is the OIDN
/// filter itself (CUDA / CPU, not on this queue), measured with the host clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TsStage {
    Gen = 0,
    Sort,
    IsectB0,
    IsectInd,
    ShadeSimple,
    ShadeSvm,
    ShadowB0,
    ShadowInd,
    Accum,
    OidnPack,
    OidnRun,
    OidnUnpack,
    Readback,
}

pub const TS_STAGE_COUNT: usize = 13;
pub const TS_STAGE_NAMES: [&str; TS_STAGE_COUNT] = [
    "gen",
    "sort",
    "isect_b0",
    "isect_ind",
    "shade_simple",
    "shade_svm",
    "shadow_b0",
    "shadow_ind",
    "accum",
    "oidn_pack",
    "oidn_run",
    "oidn_unpack",
    "readback",
];

/// Ticks between two timestamps -> nanoseconds. `valid_bits` < 64 wraps the counter: the difference is taken modulo
/// 2^valid_bits (Vulkan: the upper bits of a timestamp are undefined).
pub fn ts_ticks_to_ns(start: u64, end: u64, valid_bits: u32, period_ns: f32) -> f64 {
    let mask = if valid_bits >= 64 { u64::MAX } else { (1u64 << valid_bits.max(1)) - 1 };
    let ticks = end.wrapping_sub(start) & mask;
    ticks as f64 * period_ns as f64
}

/// One line per stage with time and share of the total, stages that never ran left out. `totals_ns` in nanoseconds.
pub fn format_ts_summary(label: &str, totals_ns: &[f64; TS_STAGE_COUNT], counts: &[u32; TS_STAGE_COUNT], dropped: u32) -> String {
    let total: f64 = totals_ns.iter().sum();
    let mut s = format!("[rostrum-rt-ts] {label}: total {:.3} ms (GPU stages + OIDN run)", total * 1e-6);
    for i in 0..TS_STAGE_COUNT {
        if counts[i] == 0 {
            continue;
        }
        let pct = if total > 0.0 { 100.0 * totals_ns[i] / total } else { 0.0 };
        s.push_str(&format!(
            "\n[rostrum-rt-ts]   {:<12} {:>10.3} ms {:>6.1}%  ({} ranges)",
            TS_STAGE_NAMES[i],
            totals_ns[i] * 1e-6,
            pct,
            counts[i]
        ));
    }
    if dropped > 0 {
        s.push_str(&format!("\n[rostrum-rt-ts]   ({dropped} ranges not timed: query pool full)"));
    }
    s
}

/// Query slots per command-buffer region (pairs = half). One render batch records at most
/// (2 + 3 * bounces + shadow slots) ranges per sample; ranges past the region's end are counted as dropped.
const TS_REGION_QUERIES: u32 = 4096;
/// Regions = command buffers that may be in flight at once (CmdRing slots).
const TS_REGIONS: u32 = CMD_RING_SLOTS as u32;

struct TsRegion {
    next: u32,
    stages: Vec<TsStage>,
}

/// Per-stage GPU timing over a frame. `region` selects the part of the pool a command buffer writes (its CmdRing
/// slot), so two batches in flight never share queries. Flow per command buffer: `reset_region` (records the
/// pool reset), `begin` / `end` around each stage, then `collect` once that command buffer has completed.
pub struct GpuTimestamps {
    pool: vk::QueryPool,
    regions: Vec<TsRegion>,
    period_ns: f32,
    valid_bits: u32,
    pub totals_ns: [f64; TS_STAGE_COUNT],
    pub counts: [u32; TS_STAGE_COUNT],
    pub dropped: u32,
}

impl GpuTimestamps {
    /// None when the queue family cannot write timestamps (`timestampValidBits == 0`) or the pool cannot be made.
    pub fn new(ctx: &VkContext) -> Option<Self> {
        if ctx.timestamp_valid_bits == 0 || ctx.timestamp_period_ns <= 0.0 {
            eprintln!("[rostrum-rt-ts] ROSTRUM_RT_TIMESTAMPS: this queue family has no timestamps; timing off");
            return None;
        }
        let ci = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(TS_REGION_QUERIES * TS_REGIONS);
        let pool = unsafe { ctx.device.create_query_pool(&ci, None) }.ok()?;
        Some(Self {
            pool,
            regions: (0..TS_REGIONS).map(|_| TsRegion { next: 0, stages: Vec::new() }).collect(),
            period_ns: ctx.timestamp_period_ns,
            valid_bits: ctx.timestamp_valid_bits,
            totals_ns: [0.0; TS_STAGE_COUNT],
            counts: [0; TS_STAGE_COUNT],
            dropped: 0,
        })
    }

    /// Records the reset of `region`'s queries at the start of a command buffer (before any `begin`).
    pub unsafe fn reset_region(&mut self, ctx: &VkContext, cmd: vk::CommandBuffer, region: usize) {
        let r = region % self.regions.len();
        ctx.device
            .cmd_reset_query_pool(cmd, self.pool, r as u32 * TS_REGION_QUERIES, TS_REGION_QUERIES);
        self.regions[r].next = 0;
        self.regions[r].stages.clear();
    }

    /// Writes a range's start timestamp; None (and the range is dropped) when the region is full.
    pub unsafe fn begin(&mut self, ctx: &VkContext, cmd: vk::CommandBuffer, region: usize) -> Option<u32> {
        let r = region % self.regions.len();
        let reg = &mut self.regions[r];
        if reg.next + 2 > TS_REGION_QUERIES {
            self.dropped += 1;
            return None;
        }
        let q = r as u32 * TS_REGION_QUERIES + reg.next;
        ctx.device
            .cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, q);
        reg.next += 2;
        Some(q)
    }

    /// Writes the end timestamp of the range `begin` opened (no-op for a dropped range).
    pub unsafe fn end(&mut self, ctx: &VkContext, cmd: vk::CommandBuffer, region: usize, start: Option<u32>, stage: TsStage) {
        let Some(q) = start else { return };
        let r = region % self.regions.len();
        ctx.device
            .cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, q + 1);
        self.regions[r].stages.push(stage);
    }

    /// Adds the region's ranges to the totals. Call only after the command buffer that wrote them completed.
    pub fn collect(&mut self, ctx: &VkContext, region: usize) {
        let r = region % self.regions.len();
        let n = self.regions[r].next;
        if n == 0 {
            return;
        }
        let mut data = vec![0u64; n as usize];
        let res = unsafe {
            ctx.device.get_query_pool_results(
                self.pool,
                r as u32 * TS_REGION_QUERIES,
                &mut data,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
        if res.is_ok() {
            for (k, stage) in self.regions[r].stages.iter().enumerate() {
                let ns = ts_ticks_to_ns(data[2 * k], data[2 * k + 1], self.valid_bits, self.period_ns);
                self.totals_ns[*stage as usize] += ns;
                self.counts[*stage as usize] += 1;
            }
        }
        self.regions[r].next = 0;
        self.regions[r].stages.clear();
    }

    /// A stage timed on the host (OIDN's own filter run).
    pub fn add_host(&mut self, stage: TsStage, elapsed: std::time::Duration) {
        self.totals_ns[stage as usize] += elapsed.as_secs_f64() * 1e9;
        self.counts[stage as usize] += 1;
    }

    /// Prints the per-stage summary to stderr and starts a new frame's totals.
    pub fn report(&mut self, label: &str) {
        if self.counts.iter().all(|&c| c == 0) {
            return;
        }
        eprintln!("{}", format_ts_summary(label, &self.totals_ns, &self.counts, self.dropped));
        self.totals_ns = [0.0; TS_STAGE_COUNT];
        self.counts = [0; TS_STAGE_COUNT];
        self.dropped = 0;
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe { ctx.device.destroy_query_pool(self.pool, None) };
    }
}

// =====================================================================================================================
// Persistent 2-slot command-buffer ring (wavefront sample batches)
// =====================================================================================================================

pub const CMD_RING_SLOTS: usize = 2;

/// Command buffers kept for the next submissions (`take_cmd`): one at a time but for uploads nobody waits for.
const SPARE_CMDS: usize = 8;

/// Two reusable primary command buffers, each with its own fence. Recording batch k waits only for batch k-2 (the
/// one that last used the slot), so the host records the next batch while the GPU runs the current one; nothing is
/// allocated, destroyed or drained per batch (`submit_one_shot` waits every call). Work in different submissions is ordered by the queue; each recorded batch must begin with its own
/// barrier against earlier submissions (pipeline barriers cover all commands earlier in submission order).
pub struct CmdRing {
    cmds: [vk::CommandBuffer; CMD_RING_SLOTS],
    fences: [vk::Fence; CMD_RING_SLOTS],
    /// Slot the next `submit` records into.
    next: usize,
    /// Slots submitted and not yet waited for.
    in_flight: [bool; CMD_RING_SLOTS],
    /// Two marks a slot, its batch's start and end (`timed`); null: not timed.
    times: vk::QueryPool,
}

impl CmdRing {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let cmds_v = unsafe {
            ctx.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(ctx.cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(CMD_RING_SLOTS as u32),
            )
        }
        .map_err(|e| format!("CmdRing allocate_command_buffers: {e}"))?;
        let mut fences = [vk::Fence::null(); CMD_RING_SLOTS];
        for f in fences.iter_mut() {
            *f = unsafe {
                ctx.device
                    .create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)
            }
            .map_err(|e| format!("CmdRing create_fence: {e}"))?;
        }
        Ok(Self {
            cmds: [cmds_v[0], cmds_v[1]],
            fences,
            next: 0,
            in_flight: [false; CMD_RING_SLOTS],
            times: vk::QueryPool::null(),
        })
    }

    /// A ring whose batches the card times (`took_ms`), where it can.
    pub fn timed(ctx: &VkContext) -> Result<Self, String> {
        let mut ring = Self::new(ctx)?;
        if ctx.timestamp_valid_bits > 0 && ctx.timestamp_period_ns > 0.0 {
            let ci = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2 * CMD_RING_SLOTS as u32);
            ring.times = unsafe { ctx.device.create_query_pool(&ci, None) }.unwrap_or_default();
        }
        Ok(ring)
    }

    /// How long the card was at `slot`'s last batch, which is done (`wait_slot`), in ms. None: not timed.
    pub fn took_ms(&self, ctx: &VkContext, slot: usize) -> Option<f64> {
        if self.times == vk::QueryPool::null() {
            return None;
        }
        let mut at = [0u64; 2];
        unsafe { ctx.device.get_query_pool_results(self.times, 2 * slot as u32, &mut at, vk::QueryResultFlags::TYPE_64) }.ok()?;
        Some(ts_ticks_to_ns(at[0], at[1], ctx.timestamp_valid_bits, ctx.timestamp_period_ns) * 1e-6)
    }

    /// The last batch goes on running and nobody waits for it here: the context does, before anything that shares with it
    /// (`VkContext::wait_async`, `wait_in_flight`, every submission that waits).
    pub fn leave_running(&self, ctx: &VkContext) {
        let last = (self.next + CMD_RING_SLOTS - 1) % CMD_RING_SLOTS;
        if self.in_flight[last] {
            *ctx.aside.lock().unwrap_or_else(|p| p.into_inner()) = self.fences[last];
        }
    }

    /// The slot the next `submit` will record into (a timestamp region, say).
    pub fn next_slot(&self) -> usize {
        self.next
    }

    /// Waits until `slot`'s last submission completed.
    pub fn wait_slot(&mut self, ctx: &VkContext, slot: usize) -> Result<(), String> {
        if self.in_flight[slot] {
            ctx.wait_fences(&[self.fences[slot]]).map_err(|e| format!("CmdRing wait: {e}"))?;
            self.in_flight[slot] = false;
        }
        Ok(())
    }

    /// Records `f` into the next slot (after that slot's previous batch finished) and submits it without waiting.
    /// Returns the slot used.
    pub fn submit<F: FnOnce(vk::CommandBuffer)>(&mut self, ctx: &VkContext, f: F) -> Result<usize, String> {
        ctx.check_alive()?;
        let slot = self.next;
        self.wait_slot(ctx, slot)?;
        let cmd = self.cmds[slot];
        unsafe {
            ctx.device
                .reset_fences(&[self.fences[slot]])
                .map_err(|e| format!("CmdRing reset_fences: {e}"))?;
            ctx.device
                .reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("CmdRing reset_command_buffer: {e}"))?;
            ctx.device
                .begin_command_buffer(
                    cmd,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )
                .map_err(|e| format!("CmdRing begin: {e}"))?;
            let mark = |at: u32| {
                if self.times != vk::QueryPool::null() {
                    ctx.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.times, 2 * slot as u32 + at);
                }
            };
            if self.times != vk::QueryPool::null() {
                ctx.device.cmd_reset_query_pool(cmd, self.times, 2 * slot as u32, 2);
            }
            mark(0);
            let back = ctx.take_back_exported(cmd);
            f(cmd);
            let out = ctx.hand_out_exported(cmd);
            mark(1);
            ctx.trace_ownership("CmdRing submit", back, out);
            ctx.device
                .end_command_buffer(cmd)
                .map_err(|e| format!("CmdRing end: {e}"))?;
            let cmds = [cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            ctx.queue_submit_checked(&submit, self.fences[slot], "CmdRing")?;
        }
        self.in_flight[slot] = true;
        self.next = (slot + 1) % CMD_RING_SLOTS;
        Ok(slot)
    }

    /// Waits for every batch in flight (render end, cancel, before freeing anything the batches use).
    pub fn wait_all(&mut self, ctx: &VkContext) -> Result<(), String> {
        for slot in 0..CMD_RING_SLOTS {
            self.wait_slot(ctx, slot)?;
        }
        Ok(())
    }

    pub fn destroy(self, ctx: &VkContext) {
        // only the slots submitted and not yet waited for (a fence reset for a submit that failed never signals); a
        // context that stopped answering keeps them (freed under running work, they would fault the GPU)
        let pending: Vec<vk::Fence> =
            (0..CMD_RING_SLOTS).filter(|&s| self.in_flight[s]).map(|s| self.fences[s]).collect();
        if ctx.is_lost() || ctx.wait_fences(&pending).is_err() {
            return;
        }
        let mut aside = ctx.aside.lock().unwrap_or_else(|p| p.into_inner());
        if self.fences.contains(&*aside) {
            *aside = vk::Fence::null();
        }
        unsafe {
            ctx.device.destroy_query_pool(self.times, None);
            for f in self.fences {
                ctx.device.destroy_fence(f, None);
            }
            ctx.device.free_command_buffers(ctx.cmd_pool, &self.cmds);
        }
    }
}

impl Drop for VkContext {
    fn drop(&mut self) {
        // a context that stopped answering is left as it is: destroying a device with work still on its queue may
        // block in the driver for ever (the window, making its picture again or closing, would hang)
        if self.is_lost() || self.wait_idle().is_err() {
            if self.is_lost() {
                LOST_CONTEXTS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            }
            eprintln!("[rostrum-rt] the GPU device was lost: its Vulkan objects are left to the driver");
            return;
        }
        self.reclaim_uploads(true);
        self.let_go.finish();
        unsafe {
            for f in &self.frames {
                self.device.destroy_fence(f.fence, None);
            }
            if self.pipeline_cache != vk::PipelineCache::null() {
                self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            }
            for (_, fence) in self.spare_cmds.lock().unwrap_or_else(|p| p.into_inner()).drain(..) {
                self.device.destroy_fence(fence, None);
            }
            self.device.destroy_command_pool(self.cmd_pool, None);
            crate::vk_count::closed(self.device.handle());
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Vulkan sparse residency is usable only when the device has `sparseBinding` AND `sparseResidencyImage2D` AND
/// the context's queue family carries `VK_QUEUE_SPARSE_BINDING_BIT` (vkQueueBindSparse runs on that queue).
pub fn sparse_residency_usable(sparse_binding: bool, sparse_residency_image2d: bool, queue_sparse_binding: bool) -> bool {
    sparse_binding && sparse_residency_image2d && queue_sparse_binding
}

/// `VK_KHR_external_memory_fd` is enabled on POSIX systems that advertise it; Windows uses `OPAQUE_WIN32` only.
pub fn fd_interop_wanted(is_windows: bool, advertised: bool) -> bool {
    !is_windows && advertised
}

/// The adapter LUID when the driver marks it valid and it is not all zero (OIDN matches devices by it).
pub fn luid_if_valid(valid: bool, luid: [u8; 8]) -> Option<[u8; 8]> {
    if valid && luid.iter().any(|&b| b != 0) {
        Some(luid)
    } else {
        None
    }
}

/// Luna v3 M4: `ROSTRUM_RT_HW_SER` = auto (default) | on | off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HwSerPolicy {
    /// hardware SER when the device has it and a kernel uses it, else the software Morton sort
    Auto,
    /// ask for hardware SER (a device without it falls back to the software sort, with a log line)
    On,
    /// never hardware SER
    Off,
}

impl HwSerPolicy {
    /// Unset / empty / unknown values are Auto; "on" / "1" / "true" and "off" / "0" / "false" (any case).
    pub fn from_env(v: Option<&str>) -> Self {
        match v.map(|s| s.trim().to_ascii_lowercase()) {
            Some(s) if s == "on" || s == "1" || s == "true" => HwSerPolicy::On,
            Some(s) if s == "off" || s == "0" || s == "false" => HwSerPolicy::Off,
            _ => HwSerPolicy::Auto,
        }
    }
}

/// Whether the wavefront ships SER kernels: raygen variants of its shade kernels (wavefront.slang `rgWfShade`,
/// built with WF_SER=1) that reorder their invocations by the hit's material before shading.
pub const HW_SER_KERNEL_BUILT: bool = true;

/// `VK_EXT_ray_tracing_invocation_reorder` (ash 0.38 predates it: its name and feature struct are written here).
pub const SER_EXT_NAME: &CStr = c"VK_EXT_ray_tracing_invocation_reorder";

/// `VkPhysicalDeviceRayTracingInvocationReorderFeaturesEXT`
/// (`VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_EXT` = 1000581000).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SerFeaturesExt {
    pub s_type: vk::StructureType,
    pub p_next: *mut std::ffi::c_void,
    pub ray_tracing_invocation_reorder: vk::Bool32,
}

pub const SER_FEATURES_EXT_STYPE: vk::StructureType = vk::StructureType::from_raw(1_000_581_000);

impl Default for SerFeaturesExt {
    fn default() -> Self {
        SerFeaturesExt { s_type: SER_FEATURES_EXT_STYPE, p_next: std::ptr::null_mut(), ray_tracing_invocation_reorder: vk::FALSE }
    }
}

/// Hardware SER is used when the policy allows it, the device supports it and a kernel exists to use it; every
/// other case keeps the software Morton ray sort.
pub fn resolve_hw_ser(policy: HwSerPolicy, device_supports: bool, kernel_built: bool) -> bool {
    match policy {
        HwSerPolicy::Off => false,
        HwSerPolicy::Auto | HwSerPolicy::On => device_supports && kernel_built,
    }
}
