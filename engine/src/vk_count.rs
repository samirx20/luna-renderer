//! How many Vulkan objects are alive and how many were ever made, and the bytes of memory they stand on: said with the
//! other memory lines (`perf-info 3d mem at=… in=vulkan`, MEMORY.md). A kind whose living number goes on rising from one
//! line to the next is made at each picture and never let go; one whose made number does is made and thrown away.
//!
//! Counted under every call of the engine's, whoever makes it: the device's own function table is the driver's with
//! these laid over it (`counted`), so nothing that is made can be left out. What a library makes with the driver's
//! functions (NGX, OIDN) isn't in it, nor acceleration structures, whose buffers are.

use ash::vk;
use ash::vk::Handle;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};

#[derive(Clone, Copy)]
enum Kind {
    Memory,
    Buffer,
    Image,
    View,
    Framebuffer,
    Sampler,
    Fence,
    Semaphore,
    QueryPool,
    DescriptorPool,
    CommandPool,
    CommandBuffer,
    Pipeline,
    ShaderModule,
}

const NAMES: [&str; 14] = [
    "memory",
    "buffers",
    "images",
    "views",
    "framebuffers",
    "samplers",
    "fences",
    "semaphores",
    "query-pools",
    "descriptor-pools",
    "command-pools",
    "command-buffers",
    "pipelines",
    "shader-modules",
];

static MADE: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];
static GONE: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];

/// The driver's own functions of each living device.
static REAL: RwLock<Vec<(vk::Device, ash::DeviceFnV1_0)>> = RwLock::new(Vec::new());
/// The size of each living piece of memory, by device and handle.
static PIECES: Mutex<Option<HashMap<(u64, u64), u64>>> = Mutex::new(None);

fn made(kind: Kind, n: u64) {
    MADE[kind as usize].fetch_add(n, Ordering::Relaxed);
}

fn gone(kind: Kind, n: u64) {
    GONE[kind as usize].fetch_add(n, Ordering::Relaxed);
}

/// Every device is made through `counted`, which puts it here before the first call.
fn real<R>(device: vk::Device, f: impl FnOnce(&ash::DeviceFnV1_0) -> R) -> R {
    // `f` only reads a function out: a driver's call may last, and is made with nothing held
    let all = REAL.read().unwrap_or_else(|e| e.into_inner());
    let own = all.iter().find(|d| d.0 == device).map(|d| &d.1);
    f(own.expect("a Vulkan device this engine did not make"))
}

fn pieces<R>(f: impl FnOnce(&mut HashMap<(u64, u64), u64>) -> R) -> R {
    f(PIECES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new))
}

/// The usual pair: one made from a create info, one destroyed.
macro_rules! pair {
    ($kind:ident, $create:ident, $destroy:ident, $info:ident, $object:ident) => {
        unsafe extern "system" fn $create(
            device: vk::Device,
            info: *const vk::$info<'_>,
            with: *const vk::AllocationCallbacks<'_>,
            out: *mut vk::$object,
        ) -> vk::Result {
            let f = real(device, |r| r.$create);
            let result = f(device, info, with, out);
            if result == vk::Result::SUCCESS {
                made(Kind::$kind, 1);
            }
            result
        }

        unsafe extern "system" fn $destroy(device: vk::Device, object: vk::$object, with: *const vk::AllocationCallbacks<'_>) {
            let f = real(device, |r| r.$destroy);
            f(device, object, with);
            if !object.is_null() {
                gone(Kind::$kind, 1);
            }
        }
    };
}

pair!(Buffer, create_buffer, destroy_buffer, BufferCreateInfo, Buffer);
pair!(Image, create_image, destroy_image, ImageCreateInfo, Image);
pair!(View, create_image_view, destroy_image_view, ImageViewCreateInfo, ImageView);
pair!(Framebuffer, create_framebuffer, destroy_framebuffer, FramebufferCreateInfo, Framebuffer);
pair!(Sampler, create_sampler, destroy_sampler, SamplerCreateInfo, Sampler);
pair!(Fence, create_fence, destroy_fence, FenceCreateInfo, Fence);
pair!(Semaphore, create_semaphore, destroy_semaphore, SemaphoreCreateInfo, Semaphore);
pair!(QueryPool, create_query_pool, destroy_query_pool, QueryPoolCreateInfo, QueryPool);
pair!(DescriptorPool, create_descriptor_pool, destroy_descriptor_pool, DescriptorPoolCreateInfo, DescriptorPool);
pair!(CommandPool, create_command_pool, destroy_command_pool, CommandPoolCreateInfo, CommandPool);
pair!(ShaderModule, create_shader_module, destroy_shader_module, ShaderModuleCreateInfo, ShaderModule);

unsafe extern "system" fn allocate_memory(
    device: vk::Device,
    info: *const vk::MemoryAllocateInfo<'_>,
    with: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::DeviceMemory,
) -> vk::Result {
    let f = real(device, |r| r.allocate_memory);
    let result = f(device, info, with, out);
    if result == vk::Result::SUCCESS {
        made(Kind::Memory, 1);
        pieces(|p| p.insert((device.as_raw(), (*out).as_raw()), (*info).allocation_size));
    }
    result
}

unsafe extern "system" fn free_memory(device: vk::Device, memory: vk::DeviceMemory, with: *const vk::AllocationCallbacks<'_>) {
    if !memory.is_null() {
        // before the driver has it back: it may give the same handle to another thread at once
        pieces(|p| p.remove(&(device.as_raw(), memory.as_raw())));
        gone(Kind::Memory, 1);
    }
    let f = real(device, |r| r.free_memory);
    f(device, memory, with);
}

unsafe extern "system" fn create_compute_pipelines(
    device: vk::Device,
    cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::ComputePipelineCreateInfo<'_>,
    with: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Pipeline,
) -> vk::Result {
    let f = real(device, |r| r.create_compute_pipelines);
    let result = f(device, cache, count, infos, with, out);
    pipelines_made(count, out);
    result
}

unsafe extern "system" fn create_graphics_pipelines(
    device: vk::Device,
    cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    with: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Pipeline,
) -> vk::Result {
    let f = real(device, |r| r.create_graphics_pipelines);
    let result = f(device, cache, count, infos, with, out);
    pipelines_made(count, out);
    result
}

/// Those of `count` that were made: the others are written as null.
unsafe fn pipelines_made(count: u32, out: *const vk::Pipeline) {
    made(Kind::Pipeline, (0..count as usize).filter(|&i| !(*out.add(i)).is_null()).count() as u64);
}

unsafe extern "system" fn destroy_pipeline(device: vk::Device, pipeline: vk::Pipeline, with: *const vk::AllocationCallbacks<'_>) {
    let f = real(device, |r| r.destroy_pipeline);
    f(device, pipeline, with);
    if !pipeline.is_null() {
        gone(Kind::Pipeline, 1);
    }
}

unsafe extern "system" fn allocate_command_buffers(
    device: vk::Device,
    info: *const vk::CommandBufferAllocateInfo<'_>,
    out: *mut vk::CommandBuffer,
) -> vk::Result {
    let f = real(device, |r| r.allocate_command_buffers);
    let result = f(device, info, out);
    if result == vk::Result::SUCCESS {
        made(Kind::CommandBuffer, u64::from((*info).command_buffer_count));
    }
    result
}

/// (One freed with its pool goes on counting: the pools here live as long as what uses them.)
unsafe extern "system" fn free_command_buffers(device: vk::Device, pool: vk::CommandPool, count: u32, buffers: *const vk::CommandBuffer) {
    let f = real(device, |r| r.free_command_buffers);
    f(device, pool, count, buffers);
    gone(Kind::CommandBuffer, u64::from(count));
}

/// `device`, new and not used yet, with its objects counted from here on.
pub fn counted(device: ash::Device) -> ash::Device {
    let own = device.fp_v1_0().clone();
    let over = ash::DeviceFnV1_0 {
        allocate_memory,
        free_memory,
        create_buffer,
        destroy_buffer,
        create_image,
        destroy_image,
        create_image_view,
        destroy_image_view,
        create_framebuffer,
        destroy_framebuffer,
        create_sampler,
        destroy_sampler,
        create_fence,
        destroy_fence,
        create_semaphore,
        destroy_semaphore,
        create_query_pool,
        destroy_query_pool,
        create_descriptor_pool,
        destroy_descriptor_pool,
        create_command_pool,
        destroy_command_pool,
        create_shader_module,
        destroy_shader_module,
        create_compute_pipelines,
        create_graphics_pipelines,
        destroy_pipeline,
        allocate_command_buffers,
        free_command_buffers,
        ..own.clone()
    };
    let handle = device.handle();
    let mut all = REAL.write().unwrap_or_else(|e| e.into_inner());
    all.retain(|d| d.0 != handle); // one that was lost and left to the driver
    all.push((handle, own));
    drop(all);
    let (v1, v2, v3) = (device.fp_v1_1().clone(), device.fp_v1_2().clone(), device.fp_v1_3().clone());
    ash::Device::from_parts_1_3(handle, over, v1, v2, v3)
}

/// `device` is about to be destroyed: nothing of it is made or let go any more.
pub fn closed(device: vk::Device) {
    REAL.write().unwrap_or_else(|e| e.into_inner()).retain(|d| d.0 != device);
    pieces(|p| p.retain(|k, _| k.0 != device.as_raw()));
}

/// `memory=<alive>/<made> <kind>=… bytes=<MB> largest=<MB>x<how many>,…`: every kind there is one of.
pub fn said() -> String {
    let count = |c: &[AtomicU64; NAMES.len()], i: usize| c[i].load(Ordering::Relaxed);
    let mut parts: Vec<String> = Vec::new();
    for (i, name) in NAMES.iter().enumerate() {
        // `gone` first: what goes between the two reads would count as fewer than none
        let gone = count(&GONE, i);
        let made = count(&MADE, i);
        if made > 0 {
            parts.push(format!("{name}={}/{made}", made.saturating_sub(gone)));
        }
    }
    let sizes: Vec<u64> = pieces(|p| p.values().copied().collect());
    parts.push(format!("bytes={}", sizes.iter().sum::<u64>() >> 20));
    parts.push(format!("largest={}", largest(&sizes)));
    parts.join(" ")
}

/// The four sizes (whole MB) that hold the most, as `<MB>x<how many>`.
fn largest(sizes: &[u64]) -> String {
    let mut by: HashMap<u64, u64> = HashMap::new();
    for s in sizes.iter().map(|s| s >> 20).filter(|&s| s > 0) {
        *by.entry(s).or_default() += 1;
    }
    let mut by: Vec<(u64, u64)> = by.into_iter().collect();
    by.sort_unstable_by_key(|&(mb, n)| std::cmp::Reverse((mb * n, mb)));
    let four: Vec<String> = by.iter().take(4).map(|(mb, n)| format!("{mb}x{n}")).collect();
    if four.is_empty() { "-".into() } else { four.join(",") }
}
