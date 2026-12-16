//! Native Vulkan NVIDIA DLSS 4.5 Ray Reconstruction wrapper for Luna.
//!
//! Controlled via environment variables:
//! - `ROSTRUM_RT_DLSS_RR=1`         : enable DLSS 4.5 RR denoiser/upscaler
//! - `ROSTRUM_RT_DLSS_MODE=...`     : `quality` (default), `balanced`, `performance`, `dlaa`
//! - `ROSTRUM_RT_DLSS_PRESET=...`   : `default` (RR2 Preset F), `d`, `e`, `f`
//! - `ROSTRUM_RT_DLSS_WARMUP=N`     : pre-roll subframes on cut/frame-0 (default 6)
//! - `ROSTRUM_RT_DLSS_JITTER_SIGN`  : `-1.0` (default) or `1.0`
//! - `ROSTRUM_RT_DLSS_MV_SIGN`      : `1.0` (default) or `-1.0`
//! - `ROSTRUM_RT_DLSS_SPEC_HIT=0|1` : pass bounce-1 specular hit distance + matrices (default 1)

use ash::vk;
use glam::Mat4;
use std::ffi::c_void;
#[cfg(have_dlss_rr)]
use std::ffi::CStr;
#[cfg(have_dlss_rr)]
use std::os::raw::c_char;
use std::os::raw::c_int;

use crate::mem::{GpuBuffer, GpuImage};
use crate::vk_ctx::VkContext;

#[cfg_attr(not(have_dlss_rr), allow(dead_code))] // only the DLSS SDK build uses it
const SPV_DLSS_PACK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dlss_pack.spv"));
/// csDlssPresent (dlss_present.slang): the live viewport's DLSS output into the presentation images (alpha 1) and,
/// while traced smaller, the traced depth brought to the full size (nearest), for the GL compositor and readback.
#[allow(dead_code)]
const SPV_DLSS_PRESENT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/dlss_present.spv"));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DlssRrMode {
    Performance = 0,
    Balanced = 1,
    Quality = 2,
    UltraPerformance = 3,
    Dlaa = 5,
}

impl DlssRrMode {
    pub fn from_env() -> Self {
        match std::env::var("ROSTRUM_RT_DLSS_MODE")
            .unwrap_or_else(|_| "dlaa".to_string())
            .to_ascii_lowercase()
            .as_str()
        {
            "perf" | "performance" => Self::Performance,
            "balanced" | "bal" => Self::Balanced,
            "quality" | "qual" => Self::Quality,
            "ultra_performance" | "ultraperf" => Self::UltraPerformance,
            _ => Self::Dlaa,
        }
    }
}

pub fn preset_from_env() -> i32 {
    match std::env::var("ROSTRUM_RT_DLSS_PRESET")
        .unwrap_or_else(|_| "default".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "d" => 4,
        "e" => 5,
        "f" => 6,
        _ => 0, // Default (RR2 Preset F on DLSS 4.5)
    }
}

pub fn is_enabled() -> bool {
    match std::env::var("ROSTRUM_RT_DLSS_RR") {
        Ok(v) => matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "on"),
        Err(_) => false,
    }
}

pub fn warmup_frames_from_env() -> u32 {
    std::env::var("ROSTRUM_RT_DLSS_WARMUP")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(6)
}

pub fn jitter_sign_from_env() -> f32 {
    std::env::var("ROSTRUM_RT_DLSS_JITTER_SIGN")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(-1.0)
}

pub fn mv_sign_from_env() -> f32 {
    std::env::var("ROSTRUM_RT_DLSS_MV_SIGN")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(1.0)
}

pub fn use_spec_hit_from_env() -> bool {
    std::env::var("ROSTRUM_RT_DLSS_SPEC_HIT")
        .map(|v| v != "0" && v != "false")
        .unwrap_or(true)
}

pub fn color_gain_from_env() -> f32 {
    std::env::var("ROSTRUM_RT_DLSS_GAIN")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|&g| g.is_finite() && g > 1e-4)
        .unwrap_or(1.0)
}

pub fn resp_strength_from_env() -> f32 {
    std::env::var("ROSTRUM_RT_DLSS_RESP")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|&r| r.is_finite())
        .map(|r| r.clamp(0.0, 1.0))
        .unwrap_or(0.75)
}

pub fn film_grain_from_env() -> f32 {
    std::env::var("ROSTRUM_RT_FILM_GRAIN")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|&g| g.is_finite())
        .map(|g| g.clamp(0.0, 4.0))
        .unwrap_or(1.0)
}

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
/// viewport uses DLSS-RR where it can (final renders still need `ROSTRUM_RT_DLSS_RR=1`, is_enabled).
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

impl Default for DlssRrImageDesc {
    fn default() -> Self {
        Self {
            image: vk::Image::null(),
            view: vk::ImageView::null(),
            format: vk::Format::UNDEFINED,
            width: 0,
            height: 0,
        }
    }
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
    readback_out: GpuBuffer,
}

#[cfg_attr(not(have_dlss_rr), allow(dead_code))] // only the DLSS SDK build uses it
impl DlssTargets {
    fn new(ctx: &VkContext, in_w: u32, in_h: u32, out_w: u32, out_h: u32) -> Result<Self, String> {
        let storage_sampled = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        let out_usage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::SAMPLED
            | vk::ImageUsageFlags::TRANSFER_SRC;

        let color_in = GpuImage::new_2d(ctx, in_w, in_h, vk::Format::R16G16B16A16_SFLOAT, storage_sampled, false)?;
        let diff_alb = GpuImage::new_2d(ctx, in_w, in_h, vk::Format::R16G16B16A16_SFLOAT, storage_sampled, false)?;
        let motion = GpuImage::new_2d(ctx, in_w, in_h, vk::Format::R16G16_SFLOAT, storage_sampled, false)?;
        let spec_hit = GpuImage::new_2d(ctx, in_w, in_h, vk::Format::R16_SFLOAT, storage_sampled, false)?;
        let responsivity = GpuImage::new_2d(ctx, in_w, in_h, vk::Format::R16_SFLOAT, storage_sampled, false)?;
        let output = GpuImage::new_2d(ctx, out_w, out_h, vk::Format::R16G16B16A16_SFLOAT, out_usage, false)?;

        ctx.submit_one_shot(|cmd| {
            for img in [color_in.image, diff_alb.image, motion.image, spec_hit.image, responsivity.image, output.image] {
                GpuImage::transition(ctx, cmd, img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            }
        })?;

        let rb_bytes = (out_w as u64) * (out_h as u64) * 8; // RGBA16F = 8 bytes/px
        let cached = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let fallback = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let readback_out = GpuBuffer::new(ctx, rb_bytes, vk::BufferUsageFlags::TRANSFER_DST, cached, false)
            .or_else(|_| GpuBuffer::new(ctx, rb_bytes, vk::BufferUsageFlags::TRANSFER_DST, fallback, false))?;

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
            readback_out,
        })
    }

    fn destroy(self, ctx: &VkContext) {
        self.color_in.destroy(ctx);
        self.diff_alb.destroy(ctx);
        self.motion.destroy(ctx);
        self.spec_hit.destroy(ctx);
        self.responsivity.destroy(ctx);
        self.output.destroy(ctx);
        self.readback_out.destroy(ctx);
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
    pack_bound_views: [u64; 4],
    /// the live viewport's present pass (made on its first viewport frame)
    present: Option<PresentPass>,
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
    pub preset: i32,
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
}

#[allow(dead_code)] // (built without the DLSS SDK only its destroy runs)
struct PresentPass {
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    ds: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    bound_views: [u64; 4],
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
        Ok(Self { dsl, pool, ds, layout, pipe, bound_views: [0; 4], depth_tmp: None })
    }

    #[allow(dead_code)]
    fn ensure_depth_tmp(&mut self, ctx: &VkContext, w: u32, h: u32) -> Result<(), String> {
        if self.depth_tmp.as_ref().map_or(false, |d| d.width == w && d.height == h) {
            return Ok(());
        }
        unsafe { let _ = ctx.device.device_wait_idle(); }
        if let Some(old) = self.depth_tmp.take() {
            old.destroy(ctx);
        }
        let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
        let im = GpuImage::new_2d(ctx, w, h, vk::Format::R32_SFLOAT, usage, false)?;
        ctx.submit_one_shot(|cmd| {
            GpuImage::transition(ctx, cmd, im.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        })?;
        self.depth_tmp = Some(im);
        self.bound_views = [0; 4];
        Ok(())
    }

    /// Frees the depth copy (Native frames don't need it; the 4 GB budget).
    fn free_depth_tmp(&mut self, ctx: &VkContext) {
        if let Some(old) = self.depth_tmp.take() {
            unsafe { let _ = ctx.device.device_wait_idle(); }
            old.destroy(ctx);
            self.bound_views = [0; 4];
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
            return Err("DLSS-RR compiled out (SDK not found at build time)".into());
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
                .size(24)];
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
                pack_bound_views: [0; 4],
                present: None,
            })
        }
    }

    pub fn optimal_input_size(&self, out_w: u32, out_h: u32, mode: DlssRrMode) -> (u32, u32) {
        #[cfg(have_dlss_rr)]
        {
            let mut iw = out_w;
            let mut ih = out_h;
            let ok = unsafe {
                dlss_rr_get_optimal_size(self.raw, out_w, out_h, mode as c_int, &mut iw, &mut ih)
            };
            if ok != 0 && iw > 0 && ih > 0 {
                return (iw, ih);
            }
        }
        let _ = mode;
        (out_w, out_h)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_and_readback(
        &mut self,
        ctx: &VkContext,
        in_w: u32,
        in_h: u32,
        out_w: u32,
        out_h: u32,
        mode: DlssRrMode,
        preset: i32,
        src_color: &GpuImage,
        src_diff_alb: &GpuImage,
        src_gbuf_motion: &GpuImage,
        src_depth: &GpuImage,
        src_spec_alb: &GpuImage,
        src_norm_rough: &GpuImage,
        jitter: [f32; 2],
        reset: bool,
        view_mat: Mat4,
        proj_vk: Mat4,
        do_readback: bool,
        cinema_post: Option<&mut crate::cinema_post::CinemaPostState>,
        frame_idx: u32,
    ) -> Result<Option<Vec<f32>>, String> {
        #[cfg(not(have_dlss_rr))]
        {
            let _ = (
                ctx, in_w, in_h, out_w, out_h, mode, preset, src_color, src_diff_alb,
                src_gbuf_motion, src_depth, src_spec_alb, src_norm_rough, jitter, reset,
                view_mat, proj_vk, do_readback, cinema_post, frame_idx,
            );
            return Err("DLSS-RR not compiled".into());
        }
        #[cfg(have_dlss_rr)]
        {
            let need_realloc = self.targets.as_ref().map_or(true, |t| {
                t.in_w != in_w || t.in_h != in_h || t.out_w != out_w || t.out_h != out_h
            });
            if need_realloc {
                unsafe { let _ = ctx.device.device_wait_idle(); }
                if let Some(old) = self.targets.take() {
                    old.destroy(ctx);
                }
                self.targets = Some(DlssTargets::new(ctx, in_w, in_h, out_w, out_h)?);
                self.pack_bound_views = [0; 4];
            }

            let t = self.targets.as_ref().unwrap();
            let cur_views = [
                ash::vk::Handle::as_raw(src_color.view),
                ash::vk::Handle::as_raw(src_diff_alb.view),
                ash::vk::Handle::as_raw(src_gbuf_motion.view),
                ash::vk::Handle::as_raw(src_norm_rough.view),
            ];
            if self.pack_bound_views != cur_views {
                let infos = [
                    vk::DescriptorImageInfo::default().image_view(src_color.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(src_diff_alb.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(src_gbuf_motion.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(t.color_in.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(t.diff_alb.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(t.motion.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(t.spec_hit.view).image_layout(vk::ImageLayout::GENERAL),
                    vk::DescriptorImageInfo::default().image_view(src_norm_rough.view).image_layout(vk::ImageLayout::GENERAL),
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
                self.pack_bound_views = cur_views;
            }

            let mv_sign = mv_sign_from_env();
            let j_sign = jitter_sign_from_env();
            let use_spec_hit = use_spec_hit_from_env();
            let color_gain = color_gain_from_env();
            let resp_strength = resp_strength_from_env();

            let make_desc = |im: &GpuImage, w: u32, h: u32| DlssRrImageDesc {
                image: im.image,
                view: im.view,
                format: im.format,
                width: w,
                height: h,
            };

            let eval_desc = DlssRrEvalDesc {
                color: make_desc(&t.color_in, in_w, in_h),
                output: make_desc(&t.output, out_w, out_h),
                depth: make_desc(src_depth, in_w, in_h),
                motion_vectors: make_desc(&t.motion, in_w, in_h),
                diffuse_albedo: make_desc(&t.diff_alb, in_w, in_h),
                specular_albedo: make_desc(src_spec_alb, in_w, in_h),
                normals_roughness: make_desc(src_norm_rough, in_w, in_h),
                specular_hit_distance: if use_spec_hit {
                    make_desc(&t.spec_hit, in_w, in_h)
                } else {
                    DlssRrImageDesc::default()
                },
                responsivity_mask: if resp_strength > 0.0 {
                    make_desc(&t.responsivity, in_w, in_h)
                } else {
                    DlssRrImageDesc::default()
                },
                jitter_offset_x: jitter[0] * j_sign,
                jitter_offset_y: jitter[1] * j_sign,
                mv_scale_x: 1.0,
                mv_scale_y: 1.0,
                frame_time_delta_ms: 41.667, // 24 fps cinema cadence
                reset: if reset { 1 } else { 0 },
                has_matrices: if use_spec_hit { 1 } else { 0 },
                // Column-major Mat4 in memory == transpose == row-major left-multiply matrix!
                world_to_view_row_major: view_mat.to_cols_array(),
                view_to_clip_row_major: proj_vk.to_cols_array(),
                render_w: 0,
                render_h: 0,
            };

            let mut cfg_ok = 0i32;
            let mut eval_ok = 0i32;
            let raw_ptr = self.raw;
            let pack_pipe = self.pack_pipe;
            let pack_layout = self.pack_layout;
            let pack_ds = self.pack_ds;

            ctx.submit_one_shot(|cmd| unsafe {
                // 1. Pack HDR color + diffuse albedo + MV + specular hit distance + Preset F responsivity mask
                let push: [u32; 6] = [in_w, in_h, mv_sign.to_bits(), color_gain.to_bits(), resp_strength.to_bits(), 0];
                ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pack_pipe);
                ctx.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pack_layout, 0, &[pack_ds], &[]);
                ctx.device.cmd_push_constants(cmd, pack_layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                ctx.device.cmd_dispatch(cmd, (in_w + 7) / 8, (in_h + 7) / 8, 1);

                // 2. Barrier + transition ReadWrite=false inputs to SHADER_READ_ONLY_OPTIMAL
                let ro_imgs = [
                    t.color_in.image,
                    t.diff_alb.image,
                    t.motion.image,
                    t.spec_hit.image,
                    t.responsivity.image,
                    src_depth.image,
                    src_spec_alb.image,
                    src_norm_rough.image,
                ];
                for img in ro_imgs {
                    GpuImage::transition(ctx, cmd, img, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                }

                // 3. Configure & Evaluate DLSS 4.5 Ray Reconstruction on the command buffer
                cfg_ok = dlss_rr_configure(raw_ptr, cmd, in_w, in_h, out_w, out_h, mode as c_int, preset);
                if cfg_ok != 0 {
                    eval_ok = dlss_rr_evaluate(raw_ptr, cmd, &eval_desc);
                }

                // 4. Transition inputs back to GENERAL for next frame
                for img in ro_imgs {
                    GpuImage::transition(ctx, cmd, img, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);
                }
            })?;

            if cfg_ok == 0 {
                return Err("dlss_rr_configure failed".into());
            }
            if eval_ok == 0 {
                return Err("dlss_rr_evaluate failed".into());
            }

            if !do_readback {
                return Ok(None);
            }

            // 5. GPU Linear-HDR Cinema Optical Finishing (Bloom + Kodak Halation + Lens Vignette + Sensor Grain)
            if let Some(cp) = cinema_post {
                cp.apply(ctx, &t.output, out_w, out_h, frame_idx)?;
            }

            // 6. Copy finished RGBA16F output to cached host readback buffer
            ctx.submit_one_shot(|cmd| unsafe {
                GpuImage::transition(ctx, cmd, t.output.image, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: out_w, height: out_h, depth: 1 })];
                ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    t.output.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    t.readback_out.buffer,
                    &region,
                );
                GpuImage::transition(ctx, cmd, t.output.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
            })?;

            let inv_gain = 1.0f32 / color_gain;
            let count = (out_w as usize) * (out_h as usize) * 4;
            let h16 = unsafe { std::slice::from_raw_parts(t.readback_out.mapped as *const half::f16, count) };
            let mut out = vec![0.0f32; count];
            for (dst, &src) in out.iter_mut().zip(h16.iter()) {
                let v = src.to_f32() * inv_gain;
                *dst = if v.is_finite() { v.max(0.0) } else { 0.0 };
            }
            for i in 0..((out_w as usize) * (out_h as usize)) {
                out[i * 4 + 3] = 1.0;
            }
            Ok(Some(out))
        }
    }

    /// Frees the DLSS input / output images and the viewport's depth copy (the live viewport left DLSS-RR: SVGF owns
    /// it again, or Off). The NGX feature and the small pipelines stay; the next DLSS frame makes the images again.
    pub fn release_targets(&mut self, ctx: &VkContext) {
        if let Some(t) = self.targets.take() {
            unsafe { let _ = ctx.device.device_wait_idle(); }
            t.destroy(ctx);
            self.pack_bound_views = [0; 4];
        }
        if let Some(p) = self.present.as_mut() {
            p.free_depth_tmp(ctx);
            p.bound_views = [0; 4];
        }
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
            let (cfg_w, cfg_h) = f.cfg_in;
            let (rw, rh) = (f.render.0.min(cfg_w).max(1), f.render.1.min(cfg_h).max(1));
            let (out_w, out_h) = f.out;
            let need_realloc = self.targets.as_ref().map_or(true, |t| {
                t.in_w != cfg_w || t.in_h != cfg_h || t.out_w != out_w || t.out_h != out_h
            });
            if need_realloc {
                unsafe { let _ = ctx.device.device_wait_idle(); }
                if let Some(old) = self.targets.take() {
                    old.destroy(ctx);
                }
                self.targets = Some(DlssTargets::new(ctx, cfg_w, cfg_h, out_w, out_h)?);
                self.pack_bound_views = [0; 4];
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
            // pack bindings (as evaluate_and_readback's)
            let cur_views = [
                ash::vk::Handle::as_raw(f.src_color.view),
                ash::vk::Handle::as_raw(f.src_diff_alb.view),
                ash::vk::Handle::as_raw(f.src_gbuf_motion.view),
                ash::vk::Handle::as_raw(f.src_norm_rough.view),
            ];
            if self.pack_bound_views != cur_views {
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
                self.pack_bound_views = cur_views;
            }
            // present bindings: DLSS output, presentation colour, depth source, presentation depth
            let pp = self.present.as_mut().unwrap();
            let depth_src = pp.depth_tmp.as_ref().unwrap_or(f.dst_depth);
            let present_views = [
                ash::vk::Handle::as_raw(t.output.view),
                ash::vk::Handle::as_raw(f.dst_color.view),
                ash::vk::Handle::as_raw(depth_src.view),
                ash::vk::Handle::as_raw(f.dst_depth.view),
            ];
            if pp.bound_views != present_views {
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
                pp.bound_views = present_views;
            }

            let mv_sign = mv_sign_from_env();
            let j_sign = jitter_sign_from_env();
            let use_spec_hit = use_spec_hit_from_env();
            let resp_strength = resp_strength_from_env();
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
                specular_hit_distance: if use_spec_hit { desc_of(&t.spec_hit) } else { DlssRrImageDesc::default() },
                responsivity_mask: if resp_strength > 0.0 { desc_of(&t.responsivity) } else { DlssRrImageDesc::default() },
                jitter_offset_x: f.jitter[0] * j_sign,
                jitter_offset_y: f.jitter[1] * j_sign,
                mv_scale_x: 1.0,
                mv_scale_y: 1.0,
                frame_time_delta_ms: if f.frame_ms.is_finite() && f.frame_ms > 0.0 { f.frame_ms.min(250.0) } else { 16.667 },
                reset: if f.reset { 1 } else { 0 },
                has_matrices: if use_spec_hit { 1 } else { 0 },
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
            let (cfg_mode, preset) = (f.mode, f.preset);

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

                // 1. Pack the traced part: HDR colour (gain 1: the viewport shows it as is) + guides + responsivity
                let push: [u32; 6] = [rw, rh, mv_sign.to_bits(), 1.0f32.to_bits(), resp_strength.to_bits(), 0];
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
                cfg_ok = dlss_rr_configure(raw_ptr, cmd, cfg_w, cfg_h, out_w, out_h, cfg_mode as c_int, preset);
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
        unsafe { let _ = ctx.device.device_wait_idle(); }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewport_mode_parses_the_settings_words() {
        assert_eq!(ViewportDlssMode::parse("auto"), Some(ViewportDlssMode::Auto));
        assert_eq!(ViewportDlssMode::parse("quality"), Some(ViewportDlssMode::Quality));
        assert_eq!(ViewportDlssMode::parse("dlaa"), Some(ViewportDlssMode::Dlaa));
        assert_eq!(ViewportDlssMode::parse("native"), Some(ViewportDlssMode::Dlaa));
        assert_eq!(ViewportDlssMode::parse("off"), Some(ViewportDlssMode::Off));
        assert_eq!(ViewportDlssMode::parse("  Auto "), Some(ViewportDlssMode::Auto));
        assert_eq!(ViewportDlssMode::parse("OFF"), Some(ViewportDlssMode::Off));
        assert_eq!(ViewportDlssMode::parse(""), None);
        assert_eq!(ViewportDlssMode::parse("balanced"), None);
        assert_eq!(ViewportDlssMode::parse("preset_f"), None);
    }

    #[test]
    fn viewport_mode_integers_round_trip_and_default_to_auto() {
        for m in [ViewportDlssMode::Auto, ViewportDlssMode::Quality, ViewportDlssMode::Dlaa, ViewportDlssMode::Off] {
            assert_eq!(ViewportDlssMode::from_i32(m as i32), m);
        }
        assert_eq!(ViewportDlssMode::from_i32(-1), ViewportDlssMode::Auto);
        assert_eq!(ViewportDlssMode::from_i32(42), ViewportDlssMode::Auto);
    }

    #[test]
    fn ffi_text_to_mode() {
        let t = |s: &str| {
            let c = std::ffi::CString::new(s).unwrap();
            unsafe { crate::rt_viewport_dlss_from_str(c.as_ptr()) }
        };
        assert_eq!(t("auto"), 0);
        assert_eq!(t("quality"), 1);
        assert_eq!(t("dlaa"), 2);
        assert_eq!(t("native"), 2);
        assert_eq!(t("off"), 3);
        assert_eq!(t("nope"), -1);
        assert_eq!(unsafe { crate::rt_viewport_dlss_from_str(std::ptr::null()) }, -1);
    }

    #[test]
    fn auto_starts_native_on_a_still_view() {
        let mut p = ViewportDlssPolicy::default();
        assert_eq!(p.step(ViewportDlssMode::Auto, false), ViewportTier::Native);
    }

    #[test]
    fn auto_drops_to_quality_while_moving_and_returns_to_native_after_four_still_frames() {
        let mut p = ViewportDlssPolicy::default();
        assert_eq!(p.step(ViewportDlssMode::Auto, true), ViewportTier::Quality);
        assert_eq!(p.step(ViewportDlssMode::Auto, true), ViewportTier::Quality);
        // still: Quality for frames 1..3, Native from the 4th
        for i in 1..AUTO_NATIVE_AFTER_STILL {
            assert_eq!(p.step(ViewportDlssMode::Auto, false), ViewportTier::Quality, "still frame {i}");
        }
        assert_eq!(p.step(ViewportDlssMode::Auto, false), ViewportTier::Native);
        assert_eq!(p.step(ViewportDlssMode::Auto, false), ViewportTier::Native);
        // a move drops it at once; a short pause doesn't climb back
        assert_eq!(p.step(ViewportDlssMode::Auto, true), ViewportTier::Quality);
        assert_eq!(p.step(ViewportDlssMode::Auto, false), ViewportTier::Quality);
        assert_eq!(p.step(ViewportDlssMode::Auto, true), ViewportTier::Quality);
        assert_eq!(p.still, 0);
    }

    #[test]
    fn fixed_modes_ignore_motion() {
        let mut p = ViewportDlssPolicy::default();
        for moving in [true, false, true, false, false, false, false, false] {
            assert_eq!(p.step(ViewportDlssMode::Quality, moving), ViewportTier::Quality);
        }
        for moving in [true, false, true] {
            assert_eq!(p.step(ViewportDlssMode::Dlaa, moving), ViewportTier::Native);
        }
    }

    #[test]
    fn reset_only_on_its_triggers() {
        let none = ViewportResetInputs::default();
        assert!(!viewport_dlss_reset(&none), "a smooth orbit / dolly / drag frame keeps the history");
        let triggers: [fn(&mut ViewportResetInputs); 5] = [
            |i: &mut ViewportResetInputs| i.first_frame = true,
            |i: &mut ViewportResetInputs| i.resized = true,
            |i: &mut ViewportResetInputs| i.camera_cut = true,
            |i: &mut ViewportResetInputs| i.topology_changed = true,
            |i: &mut ViewportResetInputs| i.feature_recreated = true,
        ];
        for set in triggers {
            let mut i = ViewportResetInputs::default();
            set(&mut i);
            assert!(viewport_dlss_reset(&i), "{i:?}");
        }
    }

    #[test]
    fn smooth_orbit_and_dolly_are_not_cuts() {
        // orbit: ~3 degrees a frame (dot 0.9986), eye moves 0.3 units
        assert!(!is_camera_cut(0.3, 0.3, 0.9986, 1.0, false));
        // a fast but smooth orbit: 20 degrees a frame
        assert!(!is_camera_cut(2.0, 2.0, 0.94, 1.0, false));
        // a dolly accelerating in a big scene: 40 units after 30 (< 6x)
        assert!(!is_camera_cut(40.0, 30.0, 1.0, 1.0, false));
        // a small first step from rest is never a cut (below CUT_MIN_JUMP)
        assert!(!is_camera_cut(5.0, 0.0, 1.0, 1.0, false));
        // a gentle zoom through the field of view
        assert!(!is_camera_cut(0.0, 0.0, 1.0, 1.05, false));
    }

    #[test]
    fn cuts_are_cuts() {
        // turned more than ~45 degrees in a frame (another camera, Numpad views)
        assert!(is_camera_cut(0.0, 0.0, 0.5, 1.0, false));
        // jumped from rest across the scene
        assert!(is_camera_cut(50.0, 0.0, 1.0, 1.0, false));
        // jumped far beyond the last frame's speed
        assert!(is_camera_cut(100.0, 2.0, 1.0, 1.0, false));
        // perspective <-> orthographic
        assert!(is_camera_cut(0.0, 0.0, 1.0, 1.0, true));
        // another lens at once
        assert!(is_camera_cut(0.0, 0.0, 1.0, 2.0, false));
        assert!(is_camera_cut(0.0, 0.0, 1.0, 0.4, false));
        // a broken camera (NaN direction) resets rather than smears
        assert!(is_camera_cut(0.0, 0.0, f32::NAN, 1.0, false));
    }
}
