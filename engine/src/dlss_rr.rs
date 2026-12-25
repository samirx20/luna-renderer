//! Native Vulkan NVIDIA DLSS 4.5 Ray Reconstruction wrapper for Luna.
//!
//! The live Rendered view's denoiser and upscaler on an RTX card (`rostrum:rt:viewport_dlss`); final renders take OIDN.
//! `ROSTRUM_RT_DLSS_RR=0` leaves it out (measuring, or a driver that fails in it).

use ash::vk;
use glam::Mat4;
use std::ffi::c_void;
#[cfg(have_dlss_rr)]
use std::ffi::CStr;
#[cfg(have_dlss_rr)]
use std::os::raw::c_char;
use std::os::raw::c_int;

use crate::mem::GpuImage;
use crate::vk_ctx::VkContext;

/// Whether this Luna was built with NVIDIA's SDK (build.rs says why when not); without it Luna's status says
/// "Ray Reconstruction: not in this build".
pub const BUILT: bool = cfg!(have_dlss_rr);

#[cfg_attr(not(have_dlss_rr), allow(dead_code))] // only the DLSS SDK build uses it
const SPV_DLSS_PACK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dlss_pack.spv"));
/// csDlssPresent (dlss_present.slang): the live viewport's DLSS output into the presentation images (alpha 1) and,
/// while traced smaller, the traced depth brought to the full size (nearest), for the GL compositor and readback.
#[allow(dead_code)]
const SPV_DLSS_PRESENT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dlss_present.spv"));

/// The NGX quality modes in use (NGX's own numbers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DlssRrMode {
    Quality = 2,
    Dlaa = 5,
}

/// NGX's default preset (F on DLSS 4.5's second Ray Reconstruction model).
#[cfg(have_dlss_rr)]
const PRESET: c_int = 0;

/// Halton radical inverse in [0, 1)
pub fn halton(mut index: u32, base: u32) -> f32 {
    let mut f = 1.0f32;
    let mut r = 0.0f32;
    let fb = base as f32;
    while index > 0 {
        f /= fb;
        r += f * (index % base) as f32;
        index /= base;
    }
    r
}

/// 64-phase Halton(2, 3) sub-pixel jitter in [-0.5, +0.5]
pub fn halton_jitter(frame_index: u32) -> [f32; 2] {
    let phase = (frame_index % 64) + 1;
    [halton(phase, 2) - 0.5, halton(phase, 3) - 0.5]
}

// ---- Live viewport AI denoise (DLSS-RR in render_interactive_ex) --------------------------------------------------

/// The live viewport's AI denoise (`rostrum:rt:viewport_dlss`, rt_set_viewport_dlss). The window's words are
/// Auto · Quality · Native · Off ("native" is DLAA).
/// - `Auto`: traces at DLSS Quality's input size while the camera or the scene moves, at the full size (DLAA) once
///   still for AUTO_NATIVE_AFTER_STILL frames; one temporal history throughout (dynamic resolution).
/// - `Quality`: always at Quality's input size. `Dlaa`: always at the full size. `Off`: SVGF + OIDN as before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ViewportDlssMode {
    Auto = 0,
    Quality = 1,
    Dlaa = 2,
    Off = 3,
}

impl ViewportDlssMode {
    /// `"auto" | "quality" | "dlaa" | "native" | "off"` (any case, spaces trimmed); None for anything else.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "quality" => Some(Self::Quality),
            "dlaa" | "native" => Some(Self::Dlaa),
            "off" => Some(Self::Off),
            _ => None,
        }
    }

    /// rt_set_viewport_dlss's integers (the enum's values); anything else is Auto (the default).
    pub fn from_i32(v: i32) -> Self {
        match v {
            1 => Self::Quality,
            2 => Self::Dlaa,
            3 => Self::Off,
            _ => Self::Auto,
        }
    }
}

/// `ROSTRUM_RT_DLSS_RR=0` (or false / off / no) keeps the live viewport on SVGF + OIDN. Unset or anything else: the
/// viewport uses DLSS-RR where it can.
pub fn viewport_disabled_by_env() -> bool {
    match std::env::var("ROSTRUM_RT_DLSS_RR") {
        Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"),
        Err(_) => false,
    }
}

/// Which input size this viewport frame is traced at.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewportTier {
    /// DLSS Quality's input size (about 2/3 of each side), upscaled to the full size.
    Quality,
    /// The full size (DLAA).
    Native,
}

/// Auto steps up to the full size after this many still frames in a row (moving -> Quality at once).
pub const AUTO_NATIVE_AFTER_STILL: u32 = 4;
/// After this many still frames (with idle refine on and OIDN working) the viewport hands over to progressive path
/// tracing + OIDN for the final render's exact look; DLSS-RR's last picture stays up until OIDN's first is ready.
pub const HANDOFF_TO_PATHTRACE_STILL: u32 = 32;

/// Auto's Quality <-> Native state machine (one per engine). A still view starts at Native, so opening a scene or
/// switching to Rendered never shows a lower-resolution picture first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ViewportDlssPolicy {
    /// still frames in a row (0 = this frame moves)
    pub still: u32,
    pub tier: ViewportTier,
}

impl Default for ViewportDlssPolicy {
    fn default() -> Self {
        Self { still: AUTO_NATIVE_AFTER_STILL, tier: ViewportTier::Native }
    }
}

impl ViewportDlssPolicy {
    /// One viewport frame: `moving` = the camera moved or something in the scene moves this frame. Returns the
    /// tier to trace at.
    pub fn step(&mut self, mode: ViewportDlssMode, moving: bool) -> ViewportTier {
        if moving {
            self.still = 0;
        } else {
            self.still = self.still.saturating_add(1);
        }
        self.tier = match mode {
            ViewportDlssMode::Quality => ViewportTier::Quality,
            ViewportDlssMode::Dlaa | ViewportDlssMode::Off => ViewportTier::Native,
            ViewportDlssMode::Auto => {
                if moving {
                    ViewportTier::Quality
                } else if self.still >= AUTO_NATIVE_AFTER_STILL {
                    ViewportTier::Native
                } else {
                    self.tier
                }
            }
        };
        self.tier
    }
}

/// Camera cut thresholds (is_camera_cut). A smooth orbit turns a few degrees a frame and a dolly speeds up
/// gradually; a cut (another camera, a frame-selected jump, Numpad views) turns or jumps at once.
pub const CUT_MAX_TURN_DOT: f32 = 0.7; // forward turned more than ~45 degrees in one frame
pub const CUT_MIN_JUMP: f32 = 10.0; // scene units: below this an eye step is never a cut
pub const CUT_SPEED_FACTOR: f32 = 6.0; // ... and above it, only when 6x the previous frame's step
pub const CUT_FOV_RATIO: f32 = 1.5; // the vertical field of view changed by 1.5x or more in one frame

/// Whether the camera jumped (DLSS history must reset) rather than moved smoothly. `eye_step` = this frame's eye
/// travel, `prev_eye_step` = the frame before's, `fwd_dot` = dot of the two forward directions, `fov_ratio` = this
/// frame's projection y-scale over the last's (1 = unchanged), `ortho_changed` = perspective <-> orthographic.
pub fn is_camera_cut(eye_step: f32, prev_eye_step: f32, fwd_dot: f32, fov_ratio: f32, ortho_changed: bool) -> bool {
    if ortho_changed || !(fwd_dot >= CUT_MAX_TURN_DOT) {
        return true;
    }
    if eye_step.is_finite() && eye_step > CUT_MIN_JUMP.max(prev_eye_step.max(0.0) * CUT_SPEED_FACTOR) {
        return true;
    }
    let r = if fov_ratio.is_finite() && fov_ratio > 0.0 { fov_ratio } else { 1.0 };
    r >= CUT_FOV_RATIO || r <= 1.0 / CUT_FOV_RATIO
}

/// What can reset the viewport's DLSS-RR history this frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViewportResetInputs {
    /// the first DLSS frame since the viewport (re)entered DLSS-RR
    pub first_frame: bool,
    /// the viewport's output size changed
    pub resized: bool,
    /// the camera cut (is_camera_cut)
    pub camera_cut: bool,
    /// meshes were added or removed or a mesh's triangle count changed (not: a transform drag, a sculpt stroke)
    pub topology_changed: bool,
    /// the NGX feature was made again this frame (fixed-resolution fallback switching Quality <-> Native)
    pub feature_recreated: bool,
}

/// DLSS-RR's `reset`: true ONLY on the first frame, a resize, a camera cut, a topology rebuild or a remade feature;
/// never for a smooth orbit / dolly, an object drag (its motion vectors carry it) or a light / material edit.
pub fn viewport_dlss_reset(i: &ViewportResetInputs) -> bool {
    i.first_frame || i.resized || i.camera_cut || i.topology_changed || i.feature_recreated
}

#[cfg_attr(not(have_dlss_rr), allow(dead_code))] // only the DLSS SDK build uses it
#[repr(C)]
#[derive(Clone, Copy)]
struct DlssRrImageDesc {
    image: vk::Image,
    view: vk::ImageView,
    format: vk::Format,
    width: u32,
    height: u32,
}

#[cfg_attr(not(have_dlss_rr), allow(dead_code))] // only the DLSS SDK build uses it
#[repr(C)]
struct DlssRrEvalDesc {
    color: DlssRrImageDesc,
    output: DlssRrImageDesc,
    depth: DlssRrImageDesc,
    motion_vectors: DlssRrImageDesc,
    diffuse_albedo: DlssRrImageDesc,
    specular_albedo: DlssRrImageDesc,
    normals_roughness: DlssRrImageDesc,
    specular_hit_distance: DlssRrImageDesc,
    responsivity_mask: DlssRrImageDesc,
    jitter_offset_x: f32,
    jitter_offset_y: f32,
    mv_scale_x: f32,
    mv_scale_y: f32,
    frame_time_delta_ms: f32,
    reset: c_int,
    has_matrices: c_int,
    world_to_view_row_major: [f32; 16],
    view_to_clip_row_major: [f32; 16],
    /// The traced part of the inputs (NGX InRenderSubrectDimensions, from the top left); 0 = the feature's input size.
    /// The live viewport traces a smaller part of full-size images while moving (dynamic resolution).
    render_w: u32,
    render_h: u32,
}

#[cfg(have_dlss_rr)]
extern "C" {
    fn dlss_rr_get_instance_extensions(out_names: *mut *const c_char, max_names: u32) -> u32;
    fn dlss_rr_get_device_extensions(
        instance: vk::Instance,
        pd: vk::PhysicalDevice,
        out_names: *mut *const c_char,
        max_names: u32,
    ) -> u32;
    fn dlss_rr_create(
        instance: vk::Instance,
        pd: vk::PhysicalDevice,
        device: vk::Device,
        gipa: *const c_void,
        gdpa: *const c_void,
        extra_dll_dir: *const u16,
    ) -> *mut c_void;
    fn dlss_rr_destroy(ctx: *mut c_void);
    fn dlss_rr_let_go(ctx: *mut c_void);
    fn dlss_rr_there(ctx: *mut c_void) -> c_int;
    fn dlss_rr_get_optimal_size(
        ctx: *mut c_void,
        out_w: u32,
        out_h: u32,
        perf_quality: c_int,
        opt_in_w: *mut u32,
        opt_in_h: *mut u32,
    ) -> c_int;
    fn dlss_rr_configure(
        ctx: *mut c_void,
        cmd: vk::CommandBuffer,
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
        perf_quality: c_int,
        preset: c_int,
    ) -> c_int;
    fn dlss_rr_evaluate(ctx: *mut c_void, cmd: vk::CommandBuffer, desc: *const DlssRrEvalDesc) -> c_int;
}

pub fn required_instance_extensions() -> Vec<String> {
    #[cfg(have_dlss_rr)]
    {
        let mut ptrs = [std::ptr::null::<c_char>(); 32];
        let n = unsafe { dlss_rr_get_instance_extensions(ptrs.as_mut_ptr(), 32) };
        let mut out = Vec::with_capacity(n as usize);
        for &p in &ptrs[..(n as usize).min(32)] {
            if !p.is_null() {
                if let Ok(s) = unsafe { CStr::from_ptr(p) }.to_str() {
                    out.push(s.to_string());
                }
            }
        }
        out
    }
    #[cfg(not(have_dlss_rr))]
    {
        Vec::new()
    }
}

pub fn required_device_extensions(instance: vk::Instance, pd: vk::PhysicalDevice) -> Vec<String> {
    #[cfg(have_dlss_rr)]
    {
        let mut ptrs = [std::ptr::null::<c_char>(); 64];
        let n = unsafe { dlss_rr_get_device_extensions(instance, pd, ptrs.as_mut_ptr(), 64) };
        let mut out = Vec::with_capacity(n as usize);
        for &p in &ptrs[..(n as usize).min(64)] {
            if !p.is_null() {
                if let Ok(s) = unsafe { CStr::from_ptr(p) }.to_str() {
                    out.push(s.to_string());
                }
            }
        }
        out
    }
    #[cfg(not(have_dlss_rr))]
    {
        let _ = (instance, pd);
        Vec::new()
    }
}

#[cfg_attr(not(have_dlss_rr), allow(dead_code))] // only the DLSS SDK build uses it
struct DlssTargets {
    in_w: u32,
    in_h: u32,
    out_w: u32,
    out_h: u32,
    color_in: GpuImage,
    diff_alb: GpuImage,
    motion: GpuImage,
    spec_hit: GpuImage,
    responsivity: GpuImage,
    output: GpuImage,
}

#[cfg_attr(not(have_dlss_rr), allow(dead_code))] // only the DLSS SDK build uses it
impl DlssTargets {
    fn new(ctx: &VkContext, in_w: u32, in_h: u32, out_w: u32, out_h: u32) -> Result<Self, String> {
        let storage_sampled = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;

        let color_in = GpuImage::new_2d(ctx, in_w, in_h, vk::Format::R16G16B16A16_SFLOAT, storage_sampled, false)?;
        let diff_alb = GpuImage::new_2d(ctx, in_w, in_h, vk::Format::R16G16B16A16_SFLOAT, storage_sampled, false)?;
        let motion = GpuImage::new_2d(ctx, in_w, in_h, vk::Format::R16G16_SFLOAT, storage_sampled, false)?;
        let spec_hit = GpuImage::new_2d(ctx, in_w, in_h, vk::Format::R16_SFLOAT, storage_sampled, false)?;
        let responsivity = GpuImage::new_2d(ctx, in_w, in_h, vk::Format::R16_SFLOAT, storage_sampled, false)?;
        let output = GpuImage::new_2d(ctx, out_w, out_h, vk::Format::R16G16B16A16_SFLOAT, storage_sampled, false)?;

        ctx.submit_one_shot(|cmd| {
            for img in [color_in.image, diff_alb.image, motion.image, spec_hit.image, responsivity.image, output.image] {
                GpuImage::transition(ctx, cmd, img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            }
        })?;

        Ok(Self {
            in_w,
            in_h,
            out_w,
            out_h,
            color_in,
            diff_alb,
            motion,
            spec_hit,
            responsivity,
            output,
        })
    }

    fn destroy(self, ctx: &VkContext) {
        self.color_in.destroy(ctx);
        self.diff_alb.destroy(ctx);
        self.motion.destroy(ctx);
        self.spec_hit.destroy(ctx);
        self.responsivity.destroy(ctx);
        self.output.destroy(ctx);
    }
}

#[cfg_attr(not(have_dlss_rr), allow(dead_code))] // only the DLSS SDK build uses it
pub struct DlssRrState {
    raw: *mut c_void,
    targets: Option<DlssTargets>,
    pack_dsl: vk::DescriptorSetLayout,
    pack_pool: vk::DescriptorPool,
    pack_ds: vk::DescriptorSet,
    pack_layout: vk::PipelineLayout,
    pack_pipe: vk::Pipeline,
    /// the live viewport's present pass (made on its first viewport frame)
    present: Option<PresentPass>,
    /// the network being loaded beside the pictures (`network_there`)
    loading: Option<Loading>,
    /// it can't be: the network is loaded in the frame that needs it
    load_failed: bool,
    /// what NGX said of an output size: (width, height, mode, its input size)
    sizes: Option<(u32, u32, DlssRrMode, (u32, u32))>,
}

/// NGX's feature being made on a thread of its own: what it records goes on the queue once it is done. NGX is asked for
/// nothing else meanwhile (`loaded` first).
#[cfg_attr(not(have_dlss_rr), allow(dead_code))]
struct Loading {
    thread: std::thread::JoinHandle<bool>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}

unsafe impl Send for DlssRrState {}

/// Everything evaluate_viewport needs for one live viewport frame.
pub struct ViewportFrame<'a> {
    /// the NGX feature's input size (the full size when dynamic resolution is on, else the traced size)
    pub cfg_in: (u32, u32),
    /// the part of the inputs traced this frame, from the top left (<= cfg_in)
    pub render: (u32, u32),
    /// the viewport's size (the presentation images')
    pub out: (u32, u32),
    pub mode: DlssRrMode,
    pub src_color: &'a GpuImage,
    pub src_diff_alb: &'a GpuImage,
    pub src_gbuf_motion: &'a GpuImage,
    pub src_depth: &'a GpuImage,
    pub src_spec_alb: &'a GpuImage,
    pub src_norm_rough: &'a GpuImage,
    /// the presentation colour (RGBA32F, out size; Win32-exported for GL) the DLSS output is written into
    pub dst_color: &'a GpuImage,
    /// the presentation depth (R32F, out size) = src_depth; brought to the full size when render < out
    pub dst_depth: &'a GpuImage,
    pub jitter: [f32; 2],
    pub reset: bool,
    pub view_mat: Mat4,
    pub proj_vk: Mat4,
    /// milliseconds since the last viewport frame (NGX's frame time delta)
    pub frame_ms: f32,
    /// host buffers to copy the finished colour and depth into (the non-GL readback path); None with GL interop
    pub readback: Option<(vk::Buffer, vk::Buffer)>,
    /// submitted on the async queue slot signalling this semaphore (GL interop's sem_ready), else one-shot
    pub signal: Option<vk::Semaphore>,
    pub use_async: bool,
    /// recorded before all of it
    pub under: &'a dyn Fn(vk::CommandBuffer),
    /// recorded over the finished picture and its depth (GENERAL), before the readback: the selection's outline
    pub over: &'a dyn Fn(vk::CommandBuffer),
}

#[allow(dead_code)] // (built without the DLSS SDK only its destroy runs)
struct PresentPass {
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    ds: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    /// the traced depth copied out (render < out), read nearest into the presentation depth
    depth_tmp: Option<GpuImage>,
}

impl PresentPass {
    #[allow(dead_code)]
    fn new(ctx: &VkContext) -> Result<Self, String> {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..4u32)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl = unsafe {
            ctx.device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
        }
        .map_err(|e| format!("dlss present dsl: {e}"))?;
        let pool_sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(4)];
        let pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("dlss present pool: {e}"))?;
        let ds = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[dsl]),
            )
        }
        .map_err(|e| format!("dlss present ds: {e}"))?[0];
        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(32)];
        let layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]).push_constant_ranges(&push_range),
                None,
            )
        }
        .map_err(|e| format!("dlss present layout: {e}"))?;
        let words: Vec<u32> = SPV_DLSS_PRESENT
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let sm = unsafe { ctx.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
            .map_err(|e| format!("dlss present shader: {e}"))?;
        let entry = std::ffi::CString::new("csDlssPresent").unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(sm)
            .name(&entry);
        let pipe = unsafe {
            ctx.device.create_compute_pipelines(
                ctx.pipeline_cache,
                &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
                None,
            )
        }
        .map_err(|(_, e)| format!("dlss present pipe: {e}"))?[0];
        unsafe { ctx.device.destroy_shader_module(sm, None) };
        Ok(Self { dsl, pool, ds, layout, pipe, depth_tmp: None })
    }

    #[allow(dead_code)]
    fn ensure_depth_tmp(&mut self, ctx: &VkContext, w: u32, h: u32) -> Result<(), String> {
        if self.depth_tmp.as_ref().map_or(false, |d| d.width == w && d.height == h) {
            return Ok(());
        }
        let _ = ctx.wait_in_flight();
        if let Some(old) = self.depth_tmp.take() {
            old.destroy(ctx);
        }
        let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
        let im = GpuImage::new_2d(ctx, w, h, vk::Format::R32_SFLOAT, usage, false)?;
        ctx.submit_one_shot(|cmd| {
            GpuImage::transition(ctx, cmd, im.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        })?;
        self.depth_tmp = Some(im);
        Ok(())
    }

    /// Frees the depth copy (Native frames don't need it; the 4 GB budget).
    fn free_depth_tmp(&mut self, ctx: &VkContext) {
        if let Some(old) = self.depth_tmp.take() {
            let _ = ctx.wait_in_flight();
            old.destroy(ctx);
        }
    }

    fn destroy(mut self, ctx: &VkContext) {
        if let Some(d) = self.depth_tmp.take() {
            d.destroy(ctx);
        }
        unsafe {
            ctx.device.destroy_pipeline(self.pipe, None);
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_pool(self.pool, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
        }
    }
}

impl DlssRrState {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        #[cfg(not(have_dlss_rr))]
        {
            let _ = ctx;
            return Err("Ray Reconstruction: not in this build".into());
        }
        #[cfg(have_dlss_rr)]
        {
            let extra_dir: Vec<u16> = std::env::var("USERPROFILE")
                .map(|h| format!("{h}\\.rostrum\\tools\\dlss-sdk\\lib\\Windows_x86_64\\rel"))
                .unwrap_or_default()
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();

            let raw = unsafe {
                dlss_rr_create(
                    ctx.instance.handle(),
                    ctx.physical_device,
                    ctx.device.handle(),
                    ctx.gipa,
                    ctx.gdpa,
                    if extra_dir.len() > 1 { extra_dir.as_ptr() } else { std::ptr::null() },
                )
            };
            if raw.is_null() {
                return Err("dlss_rr_create failed".into());
            }

            // Build tiny 9-binding compute pipeline for csDlssPack (incl. Preset F responsivity mask)
            let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..9u32)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let dsl = unsafe {
                ctx.device
                    .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
            }
            .map_err(|e| format!("dlss pack dsl: {e}"))?;

            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(9)];
            let pool = unsafe {
                ctx.device.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_sizes),
                    None,
                )
            }
            .map_err(|e| format!("dlss pack pool: {e}"))?;

            let ds = unsafe {
                ctx.device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&[dsl]),
                )
            }
            .map_err(|e| format!("dlss pack ds: {e}"))?[0];

            let push_range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(8)];
            let layout = unsafe {
                ctx.device.create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&[dsl])
                        .push_constant_ranges(&push_range),
                    None,
                )
            }
            .map_err(|e| format!("dlss pack layout: {e}"))?;

            let words: Vec<u32> = SPV_DLSS_PACK
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let sm = unsafe {
                ctx.device
                    .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
            }
            .map_err(|e| format!("dlss pack shader: {e}"))?;
            let entry = std::ffi::CString::new("csDlssPack").unwrap();
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(sm)
                .name(&entry);
            let pipe = unsafe {
                ctx.device.create_compute_pipelines(
                    ctx.pipeline_cache,
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                )
            }
            .map_err(|(_, e)| format!("dlss pack pipe: {e}"))?[0];
            unsafe { ctx.device.destroy_shader_module(sm, None) };

            Ok(Self {
                raw,
                targets: None,
                pack_dsl: dsl,
                pack_pool: pool,
                pack_ds: ds,
                pack_layout: layout,
                pack_pipe: pipe,
                present: None,
                loading: None,
                load_failed: false,
                sizes: None,
            })
        }
    }

    /// Whether the network is on the card. Where there is none yet (the first picture, or Rendered left and come back to) it
    /// is loaded on a thread of its own, some hundred milliseconds in which the window goes on, and this is asked again;
    /// `wait`: until it is there. One made for another size is made again in the frame, as a view resized always was.
    pub fn network_there(&mut self, ctx: &VkContext, cfg_in: (u32, u32), out: (u32, u32), mode: DlssRrMode, wait: bool) -> bool {
        #[cfg(not(have_dlss_rr))]
        {
            let _ = (ctx, cfg_in, out, mode, wait);
            true
        }
        #[cfg(have_dlss_rr)]
        {
            if self.loading.as_ref().is_some_and(|l| !wait && !l.thread.is_finished()) {
                return false;
            }
            self.loaded(ctx);
            if wait || self.load_failed || unsafe { dlss_rr_there(self.raw) } != 0 {
                return true; // (evaluate_viewport's configure makes what is missing, or says why it can't)
            }
            match self.load(ctx, cfg_in, out, mode) {
                Ok(l) => {
                    self.loading = Some(l);
                    false
                }
                Err(e) => {
                    eprintln!("[rostrum-rt] DLSS-RR: {e}; loaded in the frame");
                    self.load_failed = true;
                    true
                }
            }
        }
    }

    #[cfg(have_dlss_rr)]
    fn load(&self, ctx: &VkContext, cfg_in: (u32, u32), out: (u32, u32), mode: DlssRrMode) -> Result<Loading, String> {
        let ci = vk::CommandPoolCreateInfo::default().queue_family_index(ctx.queue_family);
        let pool = unsafe { ctx.device.create_command_pool(&ci, None) }.map_err(|e| format!("command pool: {e}"))?;
        let ai = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
        let made = unsafe { ctx.device.allocate_command_buffers(&ai) }.map_err(|e| format!("command buffer: {e}")).and_then(|c| {
            let cmd = c[0];
            // (a pointer goes to another thread as its number)
            let (device, raw) = (ctx.device.clone(), self.raw as usize);
            let make = move || unsafe {
                let bi = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
                if device.begin_command_buffer(cmd, &bi).is_err() {
                    return false;
                }
                let ok = dlss_rr_configure(raw as *mut c_void, cmd, cfg_in.0, cfg_in.1, out.0, out.1, mode as c_int, PRESET);
                // what it copied is read by the frames after it
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                    .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
                device.end_command_buffer(cmd).is_ok() && ok != 0
            };
            let thread = std::thread::Builder::new().name("rostrum-dlss-load".into()).spawn(make).map_err(|e| format!("thread: {e}"))?;
            Ok(Loading { thread, pool, cmd })
        });
        made.map_err(|e| {
            unsafe { ctx.device.destroy_command_pool(pool, None) };
            e
        })
    }

    /// The network being loaded, waited for and on the card; nothing where none is. NGX may be asked again after it.
    #[cfg(have_dlss_rr)]
    fn loaded(&mut self, ctx: &VkContext) {
        let Some(l) = self.loading.take() else { return };
        let made = l.thread.join().unwrap_or(false);
        let sent = if made { ctx.submit_recorded(l.cmd, "DLSS-RR's network") } else { Err("its network wasn't made".into()) };
        if let Err(e) = sent {
            eprintln!("[rostrum-rt] DLSS-RR: {e}; loaded in the frame");
            self.load_failed = true;
            // (a feature whose weights never reached the card is none)
            unsafe { dlss_rr_let_go(self.raw) };
        }
        // (a device that is lost keeps what was on its queue)
        if !ctx.is_lost() {
            unsafe { ctx.device.destroy_command_pool(l.pool, None) };
        }
    }

    pub fn optimal_input_size(&mut self, ctx: &VkContext, out_w: u32, out_h: u32, mode: DlssRrMode) -> (u32, u32) {
        if let Some((_, _, _, size)) = self.sizes.filter(|s| (s.0, s.1, s.2) == (out_w, out_h, mode)) {
            return size;
        }
        let size = self.ask_input_size(ctx, out_w, out_h, mode);
        self.sizes = Some((out_w, out_h, mode, size));
        size
    }

    fn ask_input_size(&mut self, ctx: &VkContext, out_w: u32, out_h: u32, mode: DlssRrMode) -> (u32, u32) {
        #[cfg(have_dlss_rr)]
        {
            self.loaded(ctx);
            let mut iw = out_w;
            let mut ih = out_h;
            let ok = unsafe {
                dlss_rr_get_optimal_size(self.raw, out_w, out_h, mode as c_int, &mut iw, &mut ih)
            };
            if ok != 0 && iw > 0 && ih > 0 {
                return (iw, ih);
            }
        }
        let _ = (ctx, mode);
        (out_w, out_h)
    }

    /// Frees the DLSS input / output images and the viewport's depth copy (the live viewport left DLSS-RR: SVGF owns
    /// it again, or Off). The NGX feature and the small pipelines stay; the next DLSS frame makes the images again.
    pub fn release_targets(&mut self, ctx: &VkContext) {
        if let Some(t) = self.targets.take() {
            let _ = ctx.wait_in_flight();
            t.destroy(ctx);
        }
        if let Some(p) = self.present.as_mut() {
            p.free_depth_tmp(ctx);
        }
    }

    /// Frees NGX's feature, the network with its history. NGX itself stays, so the next DLSS picture only loads the network
    /// again (`dlss_rr_configure`) and starts its history over.
    pub fn let_feature_go(&mut self, ctx: &VkContext) {
        #[cfg(have_dlss_rr)]
        {
            self.loaded(ctx);
            let _ = ctx.wait_in_flight();
            unsafe { dlss_rr_let_go(self.raw) };
        }
        #[cfg(not(have_dlss_rr))]
        let _ = ctx;
    }

    /// One live viewport frame: packs the traced inputs (the `render` part of them), evaluates DLSS 4.5 Ray
    /// Reconstruction into its full-size output and writes that into the presentation colour (`dst_color`, alpha 1),
    /// bringing the traced depth to the full size when it was traced smaller; then the readback copies, if asked.
    /// One submission: on the async slot signalling `signal` (GL interop's sem_ready) or one-shot. No SVGF, no CPU
    /// copy of the picture.
    /// Ok(true): presented. Ok(false): submitted (the semaphore signalled) but NGX's configure / evaluate refused,
    /// nothing presented. Err: nothing submitted (or the submission failed).
    pub fn evaluate_viewport(&mut self, ctx: &VkContext, f: &ViewportFrame) -> Result<bool, String> {
        #[cfg(not(have_dlss_rr))]
        {
            let _ = (ctx, f);
            return Err("DLSS-RR not compiled".into());
        }
        #[cfg(have_dlss_rr)]
        {
            self.loaded(ctx);
            let (cfg_w, cfg_h) = f.cfg_in;
            let (rw, rh) = (f.render.0.min(cfg_w).max(1), f.render.1.min(cfg_h).max(1));
            let (out_w, out_h) = f.out;
            let need_realloc = self.targets.as_ref().map_or(true, |t| {
                t.in_w != cfg_w || t.in_h != cfg_h || t.out_w != out_w || t.out_h != out_h
            });
            if need_realloc {
                let _ = ctx.wait_in_flight();
                if let Some(old) = self.targets.take() {
                    old.destroy(ctx);
                }
                self.targets = Some(DlssTargets::new(ctx, cfg_w, cfg_h, out_w, out_h)?);
            }
            if self.present.is_none() {
                self.present = Some(PresentPass::new(ctx)?);
            }
            let upscale_depth = rw != out_w || rh != out_h;
            {
                let pp = self.present.as_mut().unwrap();
                if upscale_depth {
                    pp.ensure_depth_tmp(ctx, out_w, out_h)?;
                } else {
                    pp.free_depth_tmp(ctx);
                }
            }

            let t = self.targets.as_ref().unwrap();
            // pack bindings: written every frame, never skipped on equal handle values (a view made again can reuse a freed one's
            // value); the last async frame, which may still use the sets, is waited first (its own fence)
            ctx.wait_async()?;
            {
                let infos = [
                    vk::DescriptorImageInfo::default().image_view(f.src_color.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(f.src_diff_alb.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(f.src_gbuf_motion.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(t.color_in.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(t.diff_alb.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(t.motion.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(t.spec_hit.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(f.src_norm_rough.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(t.responsivity.view).image_layout(vk::ImageLayout::GENERAL),
                ];
                let writes: Vec<vk::WriteDescriptorSet> = (0..9u32)
                    .map(|b| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(self.pack_ds)
                            .dst_binding(b)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(std::slice::from_ref(&infos[b as usize]))
                    })
                    .collect();
                unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
            }
            // present bindings: DLSS output, presentation colour, depth source, presentation depth
            let pp = self.present.as_mut().unwrap();
            let depth_src = pp.depth_tmp.as_ref().unwrap_or(f.dst_depth);
            {
                let infos = [
                    vk::DescriptorImageInfo::default().image_view(t.output.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(f.dst_color.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(depth_src.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(f.dst_depth.view).image_layout(vk::ImageLayout::GENERAL),
                ];
                let writes: Vec<vk::WriteDescriptorSet> = (0..4u32)
                    .map(|b| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(pp.ds)
                            .dst_binding(b)
                            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                            .image_info(std::slice::from_ref(&infos[b as usize]))
                    })
                    .collect();
                unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
            }
            if crate::vk_ctx::share_trace() {
                eprintln!(
                    "[rostrum-rt-share] DLSS pack + present descriptors rewritten for this frame: colour {:#x}, \
                     output {:#x}, depth {:#x}",
                    ash::vk::Handle::as_raw(f.src_color.view),
                    ash::vk::Handle::as_raw(t.output.view),
                    ash::vk::Handle::as_raw(depth_src.view)
                );
            }

            // the real size of each image NGX reads (the traced part is InRenderSubrectDimensions)
            let desc_of = |im: &GpuImage| DlssRrImageDesc {
                image: im.image,
                view: im.view,
                format: im.format,
                width: im.width,
                height: im.height,
            };
            let eval_desc = DlssRrEvalDesc {
                color: desc_of(&t.color_in),
                output: desc_of(&t.output),
                depth: desc_of(f.src_depth),
                motion_vectors: desc_of(&t.motion),
                diffuse_albedo: desc_of(&t.diff_alb),
                specular_albedo: desc_of(f.src_spec_alb),
                normals_roughness: desc_of(f.src_norm_rough),
                specular_hit_distance: desc_of(&t.spec_hit),
                responsivity_mask: desc_of(&t.responsivity),
                jitter_offset_x: -f.jitter[0],
                jitter_offset_y: -f.jitter[1],
                mv_scale_x: 1.0,
                mv_scale_y: 1.0,
                frame_time_delta_ms: if f.frame_ms.is_finite() && f.frame_ms > 0.0 { f.frame_ms.min(250.0) } else { 16.667 },
                reset: if f.reset { 1 } else { 0 },
                has_matrices: 1,
                world_to_view_row_major: f.view_mat.to_cols_array(),
                view_to_clip_row_major: f.proj_vk.to_cols_array(),
                render_w: rw,
                render_h: rh,
            };

            let mut cfg_ok = 0i32;
            let mut eval_ok = 0i32;
            let raw_ptr = self.raw;
            let (pack_pipe, pack_layout, pack_ds) = (self.pack_pipe, self.pack_layout, self.pack_ds);
            let (pres_pipe, pres_layout, pres_ds) = (pp.pipe, pp.layout, pp.ds);
            let depth_tmp_img = pp.depth_tmp.as_ref().map(|d| d.image);
            let cfg_mode = f.mode;

            let record = |cmd: vk::CommandBuffer| unsafe {
                let full_barrier = || {
                    let mb = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
                    ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
                };
                // the trace's writes (earlier submissions) are visible: one-shot submissions wait idle; still, be exact
                full_barrier();
                (f.under)(cmd);

                // 1. Pack the traced part: HDR colour + guides + responsivity
                let push: [u32; 2] = [rw, rh];
                ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pack_pipe);
                ctx.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pack_layout, 0, &[pack_ds], &[]);
                ctx.device.cmd_push_constants(cmd, pack_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                ctx.device.cmd_dispatch(cmd, (rw + 7) / 8, (rh + 7) / 8, 1);

                // 2. NGX's read-only inputs to SHADER_READ_ONLY_OPTIMAL
                let ro_imgs = [
                    t.color_in.image,
                    t.diff_alb.image,
                    t.motion.image,
                    t.spec_hit.image,
                    t.responsivity.image,
                    f.src_depth.image,
                    f.src_spec_alb.image,
                    f.src_norm_rough.image,
                ];
                for img in ro_imgs {
                    GpuImage::transition(ctx, cmd, img, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                }

                // 3. Configure (no-op unless the size / mode changed) and evaluate DLSS 4.5 RR
                cfg_ok = dlss_rr_configure(raw_ptr, cmd, cfg_w, cfg_h, out_w, out_h, cfg_mode as c_int, PRESET);
                if cfg_ok != 0 {
                    eval_ok = dlss_rr_evaluate(raw_ptr, cmd, &eval_desc);
                }

                // 4. Back to GENERAL
                for img in ro_imgs {
                    GpuImage::transition(ctx, cmd, img, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);
                }
                if cfg_ok == 0 || eval_ok == 0 {
                    return; // the caller falls back to SVGF; nothing half-written goes on screen from here
                }
                full_barrier();

                // 5. The traced depth (top-left render part) copied aside, read nearest into the full-size depth
                if let (true, Some(tmp)) = (upscale_depth, depth_tmp_img) {
                    GpuImage::transition(ctx, cmd, f.dst_depth.image, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                    GpuImage::transition(ctx, cmd, tmp, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
                    let sub = vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    };
                    let region = [vk::ImageCopy::default()
                        .src_subresource(sub)
                        .dst_subresource(sub)
                        .extent(vk::Extent3D { width: rw, height: rh, depth: 1 })];
                    ctx.device.cmd_copy_image(
                        cmd,
                        f.dst_depth.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        tmp,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &region,
                    );
                    GpuImage::transition(ctx, cmd, tmp, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
                    GpuImage::transition(ctx, cmd, f.dst_depth.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
                }

                // 6. Present: DLSS output -> presentation colour (alpha 1), depth to the full size when traced smaller
                let ppush: [u32; 8] = [out_w, out_h, rw, rh, if upscale_depth { 1 } else { 0 }, 0, 0, 0];
                ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pres_pipe);
                ctx.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pres_layout, 0, &[pres_ds], &[]);
                ctx.device.cmd_push_constants(cmd, pres_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&ppush));
                ctx.device.cmd_dispatch(cmd, (out_w + 7) / 8, (out_h + 7) / 8, 1);
                full_barrier();

                (f.over)(cmd);

                // 7. The non-GL path's readback (copy_mapped_readback reads these after the frame)
                if let Some((rb_color, rb_depth)) = f.readback {
                    let region = [vk::BufferImageCopy::default()
                        .image_subresource(vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: 0,
                            base_array_layer: 0,
                            layer_count: 1,
                        })
                        .image_extent(vk::Extent3D { width: out_w, height: out_h, depth: 1 })];
                    for (img, buf) in [(f.dst_color.image, rb_color), (f.dst_depth.image, rb_depth)] {
                        GpuImage::transition(ctx, cmd, img, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                        ctx.device.cmd_copy_image_to_buffer(cmd, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &region);
                        GpuImage::transition(ctx, cmd, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
                    }
                }
            };

            if f.use_async {
                ctx.submit_async(None, f.signal, record)?;
            } else {
                ctx.submit_one_shot(record)?;
            }
            // (dlss_rr_bridge.cpp printed NGX's own result code)
            Ok(cfg_ok != 0 && eval_ok != 0)
        }
    }

    pub fn destroy(&mut self, ctx: &VkContext) {
        #[cfg(have_dlss_rr)]
        self.loaded(ctx);
        unsafe { let _ = ctx.wait_idle(); }
        if let Some(t) = self.targets.take() {
            t.destroy(ctx);
        }
        if let Some(p) = self.present.take() {
            p.destroy(ctx);
        }
        #[cfg(have_dlss_rr)]
        if !self.raw.is_null() {
            unsafe { dlss_rr_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
        unsafe {
            ctx.device.destroy_pipeline(self.pack_pipe, None);
            ctx.device.destroy_pipeline_layout(self.pack_layout, None);
            ctx.device.destroy_descriptor_pool(self.pack_pool, None);
            ctx.device.destroy_descriptor_set_layout(self.pack_dsl, None);
        }
    }
}
