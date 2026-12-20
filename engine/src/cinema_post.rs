//! GPU Linear-HDR Cinema Optical Finishing Pass (runs BEFORE AgX tonemapping):
//!   - 5-mip Jimenez energy-preserving optical HDR bloom (threshold > 1.0, Karis anti-firefly)
//!   - Tight Kodak 5219 emulsion red-orange halation around bright flames/bulbs/glints
//!   - Subtle physical cos^4 optical lens vignetting
//!   - Calibrated linear-HDR Poisson-Gaussian camera sensor micro-grain
//!
//! Runs identically on both OIDN 2 (`RGBA32F`) and DLSS 4.5 RR DLAA (`RGBA16F`) targets in ~3-4 ms at 1080p.

use ash::vk;

use crate::mem::GpuImage;
use crate::vk_ctx::VkContext;

pub const SPV_POST_PREFILTER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/post_prefilter.spv"));
pub const SPV_POST_DOWN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/post_down.spv"));
pub const SPV_POST_UP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/post_up.spv"));
pub const SPV_POST_COMPOSITE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/post_composite.spv"));

fn clamp_finite(v: f32, default: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() { v.clamp(lo, hi) } else { default }
}

/// Per-shot film finishing parameters driven by the shot's own post fields / `compNodes`
/// (`rostrum:rt:bloom`, `bloom_threshold`, `halation`, `vignette`, `film_grain`).
/// Neutral by default so a shot with no post effects leaves the rendered image untouched.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CinemaPostParams {
    pub bloom: f32,
    pub bloom_threshold: f32,
    pub halation: f32,
    pub vignette: f32,
    pub grain: f32,
}

impl Default for CinemaPostParams {
    fn default() -> Self {
        Self {
            bloom: 0.0,
            bloom_threshold: 5.5,
            halation: 0.0,
            vignette: 0.0,
            grain: 0.0,
        }
    }
}

impl CinemaPostParams {
    pub fn sanitized(self) -> Self {
        Self {
            bloom: clamp_finite(self.bloom, 0.0, 0.0, 4.0),
            bloom_threshold: clamp_finite(self.bloom_threshold, 5.5, 0.01, 20.0),
            halation: clamp_finite(self.halation, 0.0, 0.0, 4.0),
            vignette: clamp_finite(self.vignette, 0.0, 0.0, 1.0),
            grain: clamp_finite(self.grain, 0.0, 0.0, 4.0),
        }
    }

    pub fn is_noop(&self) -> bool {
        self.bloom <= 1e-4 && self.halation <= 1e-4 && self.vignette <= 1e-4 && self.grain <= 1e-4
    }
}

struct PostPyramid {
    width: u32,
    height: u32,
    down: [GpuImage; 5], // W/2, W/4, W/8, W/16, W/32
    up: [GpuImage; 4],   // W/2, W/4, W/8, W/16
    dims: [(u32, u32); 5],
}

impl PostPyramid {
    fn new(ctx: &VkContext, width: u32, height: u32) -> Result<Self, String> {
        let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED;
        let mut dims = [(1u32, 1u32); 5];
        let mut cw = (width / 2).max(1);
        let mut ch = (height / 2).max(1);
        for d in &mut dims {
            *d = (cw, ch);
            cw = (cw / 2).max(1);
            ch = (ch / 2).max(1);
        }
        let d0 = GpuImage::new_2d(ctx, dims[0].0, dims[0].1, vk::Format::R16G16B16A16_SFLOAT, usage, false)?;
        let d1 = GpuImage::new_2d(ctx, dims[1].0, dims[1].1, vk::Format::R16G16B16A16_SFLOAT, usage, false)?;
        let d2 = GpuImage::new_2d(ctx, dims[2].0, dims[2].1, vk::Format::R16G16B16A16_SFLOAT, usage, false)?;
        let d3 = GpuImage::new_2d(ctx, dims[3].0, dims[3].1, vk::Format::R16G16B16A16_SFLOAT, usage, false)?;
        let d4 = GpuImage::new_2d(ctx, dims[4].0, dims[4].1, vk::Format::R16G16B16A16_SFLOAT, usage, false)?;

        let u0 = GpuImage::new_2d(ctx, dims[0].0, dims[0].1, vk::Format::R16G16B16A16_SFLOAT, usage, false)?;
        let u1 = GpuImage::new_2d(ctx, dims[1].0, dims[1].1, vk::Format::R16G16B16A16_SFLOAT, usage, false)?;
        let u2 = GpuImage::new_2d(ctx, dims[2].0, dims[2].1, vk::Format::R16G16B16A16_SFLOAT, usage, false)?;
        let u3 = GpuImage::new_2d(ctx, dims[3].0, dims[3].1, vk::Format::R16G16B16A16_SFLOAT, usage, false)?;

        ctx.submit_one_shot(|cmd| {
            for img in [d0.image, d1.image, d2.image, d3.image, d4.image, u0.image, u1.image, u2.image, u3.image] {
                GpuImage::transition(ctx, cmd, img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            }
        })?;

        Ok(Self {
            width,
            height,
            down: [d0, d1, d2, d3, d4],
            up: [u0, u1, u2, u3],
            dims,
        })
    }

    fn destroy(self, ctx: &VkContext) {
        for im in self.down {
            im.destroy(ctx);
        }
        for im in self.up {
            im.destroy(ctx);
        }
    }
}

fn build_pipe(ctx: &VkContext, layout: vk::PipelineLayout, spv: &[u8], entry: &str) -> Result<vk::Pipeline, String> {
    let words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let sm = unsafe {
        ctx.device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
    }
    .map_err(|e| format!("cinema_post shader {entry}: {e}"))?;
    let cname = std::ffi::CString::new(entry).unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(sm)
        .name(&cname);
    let pipe = unsafe {
        ctx.device.create_compute_pipelines(
            ctx.pipeline_cache,
            &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
            None,
        )
    }
    .map_err(|(_, e)| format!("cinema_post pipe {entry}: {e}"))?[0];
    unsafe { ctx.device.destroy_shader_module(sm, None) };
    Ok(pipe)
}

pub struct CinemaPostState {
    sampler: vk::Sampler,
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    // 10 sets: [0]=prefilter, [1..5]=down1..4, [5..9]=up3..0, [9]=composite
    sets: [vk::DescriptorSet; 10],
    layout: vk::PipelineLayout,
    p_prefilter: vk::Pipeline,
    p_down: vk::Pipeline,
    p_up: vk::Pipeline,
    p_composite: vk::Pipeline,
    pyramid: Option<PostPyramid>,
    // the camera's exposure gain (core: 1.2 x 2^EV, 1.0 with physical exposure off): raw scene-linear = exposed
    // linear x gain, so the bloom's HDR levels are set in exposed units and multiplied by it (as core's clamps are)
    exposure_gain: f32,
    params: CinemaPostParams,
}

impl CinemaPostState {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let sampler = unsafe {
            ctx.device.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                    .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                    .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
                None,
            )
        }
        .map_err(|e| format!("cinema_post sampler: {e}"))?;

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
        ];
        let dsl = unsafe {
            ctx.device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
        }
        .map_err(|e| format!("cinema_post dsl: {e}"))?;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(20),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(10),
        ];
        let pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(10)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("cinema_post pool: {e}"))?;

        let layouts = [dsl; 10];
        let vec_sets = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&layouts),
            )
        }
        .map_err(|e| format!("cinema_post ds: {e}"))?;
        let mut sets = [vk::DescriptorSet::null(); 10];
        sets.copy_from_slice(&vec_sets);

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(32)];
        let layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[dsl])
                    .push_constant_ranges(&push_range),
                None,
            )
        }
        .map_err(|e| format!("cinema_post layout: {e}"))?;

        let p_prefilter = build_pipe(ctx, layout, SPV_POST_PREFILTER, "csBloomPrefilter")?;
        let p_down = build_pipe(ctx, layout, SPV_POST_DOWN, "csBloomDown")?;
        let p_up = build_pipe(ctx, layout, SPV_POST_UP, "csBloomUp")?;
        let p_composite = build_pipe(ctx, layout, SPV_POST_COMPOSITE, "csCinemaComposite")?;

        Ok(Self {
            sampler,
            dsl,
            pool,
            sets,
            layout,
            p_prefilter,
            p_down,
            p_up,
            p_composite,
            pyramid: None,
            exposure_gain: 1.0,
            params: CinemaPostParams::default(),
        })
    }

    /// The camera's exposure gain (`rostrum:rt:ev_gain`); non-positive or non-finite = 1.0 (exposure off).
    pub fn set_exposure_gain(&mut self, gain: f32) {
        self.exposure_gain = if gain.is_finite() && gain > 0.0 { gain } else { 1.0 };
    }

    /// Per-shot film post parameters from the shot's own fields / `compNodes`.
    pub fn set_params(&mut self, params: CinemaPostParams) {
        self.params = params.sanitized();
    }

    pub fn params(&self) -> CinemaPostParams {
        self.params
    }

    fn update_set(
        &self,
        ctx: &VkContext,
        ds: vk::DescriptorSet,
        src_a: vk::ImageView,
        src_b: vk::ImageView,
        dst: vk::ImageView,
    ) {
        let ia = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(src_a)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let ib = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(src_b)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let id = [vk::DescriptorImageInfo::default()
            .image_view(dst)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ia),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&ib),
            vk::WriteDescriptorSet::default()
                .dst_set(ds)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&id),
        ];
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
    }

    /// Applies HDR Optical Bloom + Halation + Lens Vignette + Sensor Micro-Grain in-place on `full_img` (GENERAL layout).
    pub fn apply(
        &mut self,
        ctx: &VkContext,
        full_img: &GpuImage,
        width: u32,
        height: u32,
        frame_idx: u32,
    ) -> Result<(), String> {
        let params = self.params;
        if params.is_noop() || width < 8 || height < 8 {
            return Ok(());
        }

        let need_bloom = params.bloom > 1e-4 || params.halation > 1e-4;
        let need_alloc = self
            .pyramid
            .as_ref()
            .map_or(true, |p| p.width != width || p.height != height);
        if need_alloc {
            let _ = ctx.wait_in_flight();
            if let Some(old) = self.pyramid.take() {
                old.destroy(ctx);
            }
            self.pyramid = Some(PostPyramid::new(ctx, width, height)?);
        }

        // The sets are written for every pass, never skipped on equal handle values: a view destroyed and made again
        // can come back with the same value, and a set skipped then points at the freed one. A set may not be written
        // while a submitted command buffer still uses it, so the last async frame is waited first (its own fence).
        ctx.wait_async()?;
        {
            let pyr = self.pyramid.as_ref().unwrap();
            // [0]: prefilter full -> down[0]
            self.update_set(ctx, self.sets[0], full_img.view, full_img.view, pyr.down[0].view);
            // [1..=4]: down[i-1] -> down[i]
            for i in 1..5usize {
                self.update_set(ctx, self.sets[i], pyr.down[i - 1].view, pyr.down[i - 1].view, pyr.down[i].view);
            }
            // [5]: up3 = down[4] upsampled + down[3] -> up[3]
            self.update_set(ctx, self.sets[5], pyr.down[4].view, pyr.down[3].view, pyr.up[3].view);
            // [6]: up2 = up[3] upsampled + down[2] -> up[2]
            self.update_set(ctx, self.sets[6], pyr.up[3].view, pyr.down[2].view, pyr.up[2].view);
            // [7]: up1 = up[2] upsampled + down[1] -> up[1]
            self.update_set(ctx, self.sets[7], pyr.up[2].view, pyr.down[1].view, pyr.up[1].view);
            // [8]: up0 = up[1] upsampled + down[0] -> up[0]
            self.update_set(ctx, self.sets[8], pyr.up[1].view, pyr.down[0].view, pyr.up[0].view);
            // [9]: composite (wide=up[0], tight_halation=down[1], dst=full_img)
            self.update_set(ctx, self.sets[9], pyr.up[0].view, pyr.down[1].view, full_img.view);
        }
        if crate::vk_ctx::share_trace() {
            eprintln!(
                "[rostrum-rt-share] cinema post descriptors rewritten for this pass: full view {:#x}",
                ash::vk::Handle::as_raw(full_img.view)
            );
        }

        let pyr = self.pyramid.as_ref().unwrap();
        ctx.submit_one_shot(|cmd| unsafe {
            let dispatch_stage = |cmd: vk::CommandBuffer, pipe: vk::Pipeline, ds: vk::DescriptorSet, push: [u32; 8], w: u32, h: u32| {
                ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                ctx.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[ds], &[]);
                ctx.device.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                ctx.device.cmd_dispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1);
            };

            if need_bloom {
                // 1. Prefilter full -> down[0]
                GpuImage::transition(ctx, cmd, full_img.image, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                let (w0, h0) = pyr.dims[0];
                // Wave 20: the engine's image is raw scene-linear and core exposes it afterwards (divides by the
                // gain), so the threshold, knee and anti-firefly clamp are exposed-linear levels times the gain:
                // threshold 5.5 means 5.5 on the exposed picture at any camera EV (gain 1.0 = exposure off, as
                // before). An absolute 5.5 bloomed a bright scene shot at negative EV everywhere and never bloomed
                // an EV -10 scene (raw ~1e-5). The Karis weight takes the exposed luma (p3 = 1 / gain).
                let g = self.exposure_gain;
                let p_pre: [u32; 8] = [
                    w0,
                    h0,
                    (params.bloom_threshold * g).to_bits(), // HDR threshold (exposed linear 5.5 by default)
                    (0.8f32 * g).to_bits(),                 // soft knee
                    (40.0f32 * g).to_bits(),                // anti-firefly luminance clamp
                    (1.0f32 / g).to_bits(),                 // Karis weight: luma x 1 / gain = exposed luma
                    0,
                    0,
                ];
                dispatch_stage(cmd, self.p_prefilter, self.sets[0], p_pre, w0, h0);
                GpuImage::transition(ctx, cmd, full_img.image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);

                // 2. Downsample chain down[0] -> down[1] -> down[2] -> down[3] -> down[4]
                for i in 1..5usize {
                    GpuImage::transition(ctx, cmd, pyr.down[i - 1].image, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                    let (wi, hi) = pyr.dims[i];
                    let pd: [u32; 8] = [wi, hi, 0, 0, 0, 0, 0, 0];
                    dispatch_stage(cmd, self.p_down, self.sets[i], pd, wi, hi);
                }
                GpuImage::transition(ctx, cmd, pyr.down[4].image, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);

                // 3. Upsample chain: up[3] -> up[2] -> up[1] -> up[0]
                let up_steps: [(usize, usize, f32); 4] = [
                    (5, 3, 0.85),
                    (6, 2, 0.80),
                    (7, 1, 0.75),
                    (8, 0, 0.70),
                ];
                for &(set_i, dst_lvl, blend) in &up_steps {
                    let (wu, hu) = pyr.dims[dst_lvl];
                    let pu: [u32; 8] = [wu, hu, blend.to_bits(), 0, 0, 0, 0, 0];
                    dispatch_stage(cmd, self.p_up, self.sets[set_i], pu, wu, hu);
                    GpuImage::transition(ctx, cmd, pyr.up[dst_lvl].image, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                }
            } else {
                // Ensure sampled inputs are in SHADER_READ_ONLY_OPTIMAL for descriptor validity
                GpuImage::transition(ctx, cmd, pyr.up[0].image, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                GpuImage::transition(ctx, cmd, pyr.down[1].image, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            }

            // 4. Composite bloom + halation + lens vignette + calibrated sensor micro-grain in-place on full_img
            let p_comp: [u32; 8] = [
                width,
                height,
                params.bloom.to_bits(),
                params.halation.to_bits(),
                params.vignette.to_bits(),
                params.grain.to_bits(),
                frame_idx,
                0,
            ];
            dispatch_stage(cmd, self.p_composite, self.sets[9], p_comp, width, height);

            // Transition pyramid images back to GENERAL for next frame
            if need_bloom {
                for i in 0..5usize {
                    GpuImage::transition(ctx, cmd, pyr.down[i].image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);
                }
                for i in 0..4usize {
                    GpuImage::transition(ctx, cmd, pyr.up[i].image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);
                }
            } else {
                GpuImage::transition(ctx, cmd, pyr.up[0].image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);
                GpuImage::transition(ctx, cmd, pyr.down[1].image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);
            }
        })?;

        Ok(())
    }

    pub fn free_pyramid(&mut self, ctx: &VkContext) {
        if let Some(p) = self.pyramid.take() {
            let _ = ctx.wait_in_flight();
            p.destroy(ctx);
        }
    }

    pub fn destroy(&mut self, ctx: &VkContext) {
        self.free_pyramid(ctx);
        unsafe {
            ctx.device.destroy_pipeline(self.p_prefilter, None);
            ctx.device.destroy_pipeline(self.p_down, None);
            ctx.device.destroy_pipeline(self.p_up, None);
            ctx.device.destroy_pipeline(self.p_composite, None);
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_pool(self.pool, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
            ctx.device.destroy_sampler(self.sampler, None);
        }
    }
}
