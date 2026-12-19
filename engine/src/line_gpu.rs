//! The Line Style's viewport pass (shaders/line_style.slang): the same edge method as line_style.rs, run on the GPU
//! over Luna Raster's own targets (colour, depth-out, pick) after its render pass: no second geometry pass, one small
//! R32F scratch (each edge pixel's dab half-width) at the frame's size. Made the first time a frame draws lines;
//! nothing of it exists, binds or runs while the Line Style is off.
//!
//! Two compute dispatches (8 x 8 groups): csLineEdges, then csLineComposite (a gather of the dabs within the widest
//! dab's reach). The images are in GENERAL while it runs; the caller puts them there and back (raster.rs record).
//!
//! The live Rendered view (path traced) draws the same pass through `LinePtGpu`: csLinePack (line_pack.slang) first
//! writes the pick texel line_style.slang reads from the path tracer's own passes (AOV 8 + the normal guide on still
//! frames, the G-buffer's instance + normal on moving ones), then the two dispatches above run over its colour and
//! window depth.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use crate::line_style::LineStyle;
use crate::mem::{GpuBuffer, GpuImage};
use crate::vk_ctx::VkContext;

pub const SPV_LINE_EDGES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/line_edges_cs.spv"));
pub const SPV_LINE_COMPOSITE: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/line_composite_cs.spv"));
pub const SPV_LINE_PACK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/line_pack_cs.spv"));

/// line_pack.slang LINE_PACK_WAVEFRONT: still frames (AOV 8 + the mean normal guide).
pub const PACK_WAVEFRONT: u32 = 0;
/// line_pack.slang LINE_PACK_GBUFFER: the interactive G-buffer (gGbufPosObj.w = the instance's index).
pub const PACK_GBUFFER: u32 = 1;

/// line_style.slang LINE_KIND_* (LinePush.flags.x).
pub const KIND_SILHOUETTES: u32 = 1;
pub const KIND_CREASES: u32 = 2;
pub const KIND_MATERIAL_BORDERS: u32 = 4;
pub const KIND_OBJECT_BORDERS: u32 = 8;
/// LinePush.flags.y: the depth image holds window depth [0, 1] (background >= 1; Luna Raster's depth-out).
pub const DEPTH_WINDOW: u32 = 0;
/// LinePush.flags.y: the depth image holds linear depth (background infinite or <= 0).
pub const DEPTH_LINEAR: u32 = 1;
/// The scratch: each edge pixel's dab half-width (0 = no edge).
pub const EDGE_FORMAT: vk::Format = vk::Format::R32_SFLOAT;
const GROUP: u32 = 8;

/// line_style.slang LinePush (push constants, 128 bytes: the guaranteed minimum).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LinePush {
    pub inv_proj: [[f32; 4]; 4],
    pub color: [f32; 4],
    pub params: [f32; 4],
    pub params2: [f32; 4],
    pub flags: [u32; 4],
}

pub fn kinds(style: &LineStyle) -> u32 {
    (if style.silhouettes {
        KIND_SILHOUETTES
    } else {
        0
    }) | (if style.creases { KIND_CREASES } else { 0 })
        | (if style.material_borders {
            KIND_MATERIAL_BORDERS
        } else {
            0
        })
        | (if style.object_borders {
            KIND_OBJECT_BORDERS
        } else {
            0
        })
}

impl LinePush {
    /// `inv_proj`: NDC (x, y, Vulkan z) to view space (the camera looking down -Z), read for `DEPTH_WINDOW`.
    pub fn new(
        style: &LineStyle,
        inv_proj: Mat4,
        depth_mode: u32,
        width: u32,
        height: u32,
    ) -> Self {
        Self {
            inv_proj: inv_proj.to_cols_array_2d(),
            color: [
                style.color[0],
                style.color[1],
                style.color[2],
                style.opacity.clamp(0.0, 1.0),
            ],
            params: [
                style.thickness_px,
                style.cos_crease(),
                style.depth_threshold,
                style.depth_taper,
            ],
            params2: [style.taper_distance, style.reach_px() as f32, 0.0, 0.0],
            flags: [kinds(style), depth_mode, width, height],
        }
    }
}

fn build_pipe(
    ctx: &VkContext,
    layout: vk::PipelineLayout,
    spv: &[u8],
    entry: &str,
) -> Result<vk::Pipeline, String> {
    let words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let sm = unsafe {
        ctx.device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
    }
    .map_err(|e| format!("line pass shader {entry}: {e}"))?;
    let cname = std::ffi::CString::new(entry).unwrap();
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(sm)
        .name(&cname);
    let pipe = unsafe {
        ctx.device.create_compute_pipelines(
            ctx.pipeline_cache,
            &[vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)],
            None,
        )
    };
    unsafe { ctx.device.destroy_shader_module(sm, None) };
    pipe.map(|p| p[0])
        .map_err(|(_, e)| format!("line pass pipeline {entry}: {e}"))
}

pub struct LineGpu {
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    p_edges: vk::Pipeline,
    p_composite: vk::Pipeline,
    edge: Option<GpuImage>,
    /// The colour / depth / pick views the set names now.
    bound: Option<[vk::ImageView; 3]>,
}

impl LineGpu {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let binding = |b: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [binding(0), binding(1), binding(2), binding(3)];
        let dsl = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| format!("line pass dsl: {e}"))?;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(4)];
        let pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| format!("line pass pool: {e}"))?;
        let set = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[dsl]),
            )
        }
        .map_err(|e| format!("line pass set: {e}"))?[0];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<LinePush>() as u32)];
        let layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[dsl])
                    .push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| format!("line pass layout: {e}"))?;
        let p_edges = build_pipe(ctx, layout, SPV_LINE_EDGES, "csLineEdges")?;
        let p_composite = build_pipe(ctx, layout, SPV_LINE_COMPOSITE, "csLineComposite")?;
        Ok(Self {
            dsl,
            pool,
            set,
            layout,
            p_edges,
            p_composite,
            edge: None,
            bound: None,
        })
    }

    /// Points the pass at `color` (RGBA32F), `depth` (R32F) and `pick` (RGBA32UI), storage images of `w` x `h`, and
    /// makes the scratch at that size. Rewrites the set only when they change; the caller has no frame using it in
    /// flight then (raster.rs: after the renderer's wait_async).
    pub fn bind(
        &mut self,
        ctx: &VkContext,
        color: vk::ImageView,
        depth: vk::ImageView,
        pick: vk::ImageView,
        w: u32,
        h: u32,
    ) -> Result<(), String> {
        let resized = self
            .edge
            .as_ref()
            .map_or(true, |e| e.width != w || e.height != h);
        if resized {
            if let Some(old) = self.edge.take() {
                old.destroy(ctx);
            }
            let edge =
                GpuImage::new_2d(ctx, w, h, EDGE_FORMAT, vk::ImageUsageFlags::STORAGE, false)?;
            ctx.submit_one_shot(|cmd| {
                GpuImage::transition(
                    ctx,
                    cmd,
                    edge.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                );
            })?;
            self.edge = Some(edge);
            self.bound = None;
        }
        let views = [color, depth, pick];
        if self.bound == Some(views) {
            return Ok(());
        }
        let edge_view = self.edge.as_ref().unwrap().view;
        let infos: Vec<[vk::DescriptorImageInfo; 1]> = [color, depth, pick, edge_view]
            .iter()
            .map(|&v| {
                [vk::DescriptorImageInfo::default()
                    .image_view(v)
                    .image_layout(vk::ImageLayout::GENERAL)]
            })
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(b, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(b as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(info)
            })
            .collect();
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        self.bound = Some(views);
        Ok(())
    }

    /// Bound to a set of images (bind succeeded).
    pub fn ready(&self) -> bool {
        self.bound.is_some()
    }

    /// Records the two dispatches. The bound images are in GENERAL, their earlier writes made visible to compute
    /// shaders by the caller, which also makes this pass's colour writes visible to what reads it next.
    pub fn record(&self, ctx: &VkContext, cmd: vk::CommandBuffer, push: &LinePush) {
        if self.bound.is_none() {
            return;
        }
        let dev = &ctx.device;
        let (gx, gy) = (push.flags[2].div_ceil(GROUP), push.flags[3].div_ceil(GROUP));
        unsafe {
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(push),
            );
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_edges);
            dev.cmd_dispatch(cmd, gx, gy, 1);
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_composite);
            dev.cmd_dispatch(cmd, gx, gy, 1);
        }
    }

    pub fn destroy(mut self, ctx: &VkContext) {
        if let Some(e) = self.edge.take() {
            e.destroy(ctx);
        }
        unsafe {
            ctx.device.destroy_pipeline(self.p_edges, None);
            ctx.device.destroy_pipeline(self.p_composite, None);
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_pool(self.pool, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
        }
    }
}

/// line_pack.slang LinePackPush.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct LinePackPush {
    /// x = mode (PACK_*), y = AOV 8's base in uints (slot * width * height * 4), z = width, w = height.
    pub a: [u32; 4],
    /// x = a GpuInstance's size in uints.
    pub b: [u32; 4],
}

impl LinePackPush {
    pub fn new(mode: u32, aov_slot: u32, width: u32, height: u32) -> Self {
        let base = if aov_slot == u32::MAX {
            0
        } else {
            aov_slot.wrapping_mul(width * height * 4)
        };
        Self {
            a: [mode, base, width, height],
            b: [
                (std::mem::size_of::<crate::types::GpuInstance>() / 4) as u32,
                0,
                0,
                0,
            ],
        }
    }
}

/// What the Rendered view's line pass reads and draws on: the path tracer's colour (RGBA32F, drawn on), window
/// depth (R32F), normal guide and G-buffer position / instance (RGBA32F), AOV buffer (AOV 8) and instance buffer
/// (`None`: a 16-byte stand-in, for the mode that doesn't read it).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinePtInputs {
    pub color: vk::ImageView,
    pub depth: vk::ImageView,
    pub normal: vk::ImageView,
    pub pos_obj: vk::ImageView,
    pub aov: Option<vk::Buffer>,
    pub instances: Option<vk::Buffer>,
    pub width: u32,
    pub height: u32,
}

/// The Line Style over the live Rendered view: csLinePack into its own pick scratch, then LineGpu's two dispatches.
/// Also keeps a copy of the clean colour (`record_save` / `record_restore`): a progressive frame continues from the
/// colour it left, so the lines drawn on it are taken off before the next frame traces.
pub struct LinePtGpu {
    line: LineGpu,
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    p_pack: vk::Pipeline,
    pick: Option<GpuImage>,
    clean: Option<GpuImage>,
    stand_in: GpuBuffer,
    bound: Option<LinePtInputs>,
}

impl LinePtGpu {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let line = LineGpu::new(ctx)?;
        let binding = |b: u32, ty: vk::DescriptorType| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let (img, buf) = (
            vk::DescriptorType::STORAGE_IMAGE,
            vk::DescriptorType::STORAGE_BUFFER,
        );
        let bindings = [
            binding(0, img),
            binding(1, img),
            binding(2, img),
            binding(3, buf),
            binding(4, buf),
        ];
        let dsl = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| format!("line pack dsl: {e}"))?;
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(img)
                .descriptor_count(3),
            vk::DescriptorPoolSize::default()
                .ty(buf)
                .descriptor_count(2),
        ];
        let pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| format!("line pack pool: {e}"))?;
        let set = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[dsl]),
            )
        }
        .map_err(|e| format!("line pack set: {e}"))?[0];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(std::mem::size_of::<LinePackPush>() as u32)];
        let layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[dsl])
                    .push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| format!("line pack layout: {e}"))?;
        let p_pack = build_pipe(ctx, layout, SPV_LINE_PACK, "csLinePack")?;
        let stand_in = GpuBuffer::new(
            ctx,
            16,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;
        Ok(Self {
            line,
            dsl,
            pool,
            set,
            layout,
            p_pack,
            pick: None,
            clean: None,
            stand_in,
            bound: None,
        })
    }

    /// Points the pass at `inp`, making its pick scratch and clean-colour copy at that size. Rewrites the sets only
    /// when something changed; the caller has no frame using them in flight (after the renderer's wait_async).
    pub fn bind(&mut self, ctx: &VkContext, inp: &LinePtInputs) -> Result<(), String> {
        let (w, h) = (inp.width, inp.height);
        let resized = self
            .pick
            .as_ref()
            .map_or(true, |p| p.width != w || p.height != h);
        if resized {
            for old in [self.pick.take(), self.clean.take()].into_iter().flatten() {
                old.destroy(ctx);
            }
            self.bound = None;
            let pick = GpuImage::new_2d(
                ctx,
                w,
                h,
                vk::Format::R32G32B32A32_UINT,
                vk::ImageUsageFlags::STORAGE,
                false,
            )?;
            let clean = GpuImage::new_2d(
                ctx,
                w,
                h,
                vk::Format::R32G32B32A32_SFLOAT,
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
                false,
            )?;
            ctx.submit_one_shot(|cmd| {
                for img in [pick.image, clean.image] {
                    GpuImage::transition(
                        ctx,
                        cmd,
                        img,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                    );
                }
            })?;
            self.pick = Some(pick);
            self.clean = Some(clean);
        }
        if self.bound.as_ref() == Some(inp) && self.line.ready() {
            return Ok(());
        }
        let pick_view = self.pick.as_ref().unwrap().view;
        let image_infos: Vec<[vk::DescriptorImageInfo; 1]> = [pick_view, inp.normal, inp.pos_obj]
            .iter()
            .map(|&v| {
                [vk::DescriptorImageInfo::default()
                    .image_view(v)
                    .image_layout(vk::ImageLayout::GENERAL)]
            })
            .collect();
        let buffer_infos: Vec<[vk::DescriptorBufferInfo; 1]> = [inp.aov, inp.instances]
            .iter()
            .map(|b| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(b.unwrap_or(self.stand_in.buffer))
                    .offset(0)
                    .range(vk::WHOLE_SIZE)]
            })
            .collect();
        let mut writes: Vec<vk::WriteDescriptorSet> = image_infos
            .iter()
            .enumerate()
            .map(|(b, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(b as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(info)
            })
            .collect();
        writes.extend(buffer_infos.iter().enumerate().map(|(b, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(3 + b as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(info)
        }));
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        self.line.bind(ctx, inp.color, inp.depth, pick_view, w, h)?;
        self.bound = Some(*inp);
        Ok(())
    }

    pub fn ready(&self) -> bool {
        self.bound.is_some() && self.line.ready()
    }

    /// The size of the clean-colour copy (the frame it was bound to).
    pub fn size(&self) -> Option<(u32, u32)> {
        self.clean.as_ref().map(|c| (c.width, c.height))
    }

    /// Records the pack, then the line pass. Every bound image is in GENERAL; the tracer's writes before this are
    /// made visible here, and the colour this draws is made visible to the transfers / shaders after it.
    pub fn record(
        &self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        pack: &LinePackPush,
        push: &LinePush,
    ) {
        if !self.ready() {
            return;
        }
        let dev = &ctx.device;
        let (gx, gy) = (pack.a[2].div_ceil(GROUP), pack.a[3].div_ceil(GROUP));
        unsafe {
            all_to_compute(ctx, cmd);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[self.set],
                &[],
            );
            dev.cmd_push_constants(
                cmd,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytemuck::bytes_of(pack),
            );
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_pack);
            dev.cmd_dispatch(cmd, gx, gy, 1);
            all_to_compute(ctx, cmd);
        }
        self.line.record(ctx, cmd, push);
        unsafe { all_to_compute(ctx, cmd) };
    }

    /// Copies `color` (the bound colour image, GENERAL) into the clean copy, before the lines go on it.
    pub fn record_save(&self, ctx: &VkContext, cmd: vk::CommandBuffer, color: vk::Image) {
        if let Some(clean) = self.clean.as_ref() {
            unsafe { self.copy(ctx, cmd, color, clean.image, clean.width, clean.height) };
        }
    }

    /// Puts the clean copy back into `color` (GENERAL): the picture as the tracer left it, without its lines.
    pub fn record_restore(&self, ctx: &VkContext, cmd: vk::CommandBuffer, color: vk::Image) {
        if let Some(clean) = self.clean.as_ref() {
            unsafe { self.copy(ctx, cmd, clean.image, color, clean.width, clean.height) };
        }
    }

    unsafe fn copy(
        &self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        src: vk::Image,
        dst: vk::Image,
        w: u32,
        h: u32,
    ) {
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let region = [vk::ImageCopy::default()
            .src_subresource(layers)
            .dst_subresource(layers)
            .extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })];
        all_to_compute(ctx, cmd);
        ctx.device.cmd_copy_image(
            cmd,
            src,
            vk::ImageLayout::GENERAL,
            dst,
            vk::ImageLayout::GENERAL,
            &region,
        );
        all_to_compute(ctx, cmd);
    }

    pub fn destroy(self, ctx: &VkContext) {
        let Self {
            line,
            dsl,
            pool,
            layout,
            p_pack,
            pick,
            clean,
            stand_in,
            ..
        } = self;
        line.destroy(ctx);
        for img in [pick, clean].into_iter().flatten() {
            img.destroy(ctx);
        }
        stand_in.destroy(ctx);
        unsafe {
            ctx.device.destroy_pipeline(p_pack, None);
            ctx.device.destroy_pipeline_layout(layout, None);
            ctx.device.destroy_descriptor_pool(pool, None);
            ctx.device.destroy_descriptor_set_layout(dsl, None);
        }
    }
}

/// Everything written before (shaders, copies) is visible to everything after: the pass sits between the tracer's
/// dispatches and the copies out, a handful of barriers a frame, only while lines draw.
unsafe fn all_to_compute(ctx: &VkContext, cmd: vk::CommandBuffer) {
    let mb = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    ctx.device
        .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::line_style::{fixture, masks_match_within_1px, pack_decal_normal};

    #[test]
    fn push_constants_are_128_bytes() {
        assert_eq!(std::mem::size_of::<LinePush>(), 128);
        let p = LinePush::new(&fixture::style(), Mat4::IDENTITY, DEPTH_LINEAR, 16, 10);
        assert_eq!(p.flags, [15, DEPTH_LINEAR, 16, 10]);
        assert_eq!(p.params[0], 1.0);
        assert_eq!(p.params2[1], 0.0, "a 1 px line gathers its own pixel only");
    }

    /// The Slang copy draws the shared scene (line_style_scene.txt) on the GPU and gives its mask within 1 px.
    /// Skipped (passes, with a note) on a machine with no Vulkan device.
    #[test]
    fn the_gpu_pass_draws_the_shared_scene() {
        let ctx = match VkContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("no Vulkan device ({e}): the GPU line pass test is skipped");
                return;
            }
        };
        let s = fixture::scene();
        let (w, h) = (s.width as u32, s.height as u32);
        let n = s.width * s.height;
        let none = crate::raster::PICK_NONE;
        let pick: Vec<u32> = (0..n)
            .flat_map(|i| {
                let o = s.object_ids[i];
                if o == 0 {
                    [none; 4]
                } else {
                    // line_pick.slang: z = material + 1 (the fixture's ids are already 0 = none), w = 16:16
                    [o - 1, 0, s.material_ids[i], pack_decal_normal(s.normals[i])]
                }
            })
            .collect();
        let color = vec![0.0f32; n * 4];
        let storage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC;
        let img_c =
            GpuImage::new_2d(&ctx, w, h, vk::Format::R32G32B32A32_SFLOAT, storage, false).unwrap();
        let img_d = GpuImage::new_2d(&ctx, w, h, vk::Format::R32_SFLOAT, storage, false).unwrap();
        let img_p =
            GpuImage::new_2d(&ctx, w, h, vk::Format::R32G32B32A32_UINT, storage, false).unwrap();
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
        let up = |bytes: &[u8]| {
            let b = GpuBuffer::new(&ctx, bytes.len() as u64, usage, host, false).unwrap();
            b.write_mapped(bytes);
            b
        };
        let (b_c, b_d, b_p) = (
            up(bytemuck::cast_slice(&color)),
            up(bytemuck::cast_slice(&s.depth)),
            up(bytemuck::cast_slice(&pick)),
        );
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })];

        let mut pass = LineGpu::new(&ctx).unwrap();
        pass.bind(&ctx, img_c.view, img_d.view, img_p.view, w, h)
            .unwrap();
        let push = LinePush::new(&fixture::style(), Mat4::IDENTITY, DEPTH_LINEAR, w, h);
        ctx.submit_one_shot(|cmd| unsafe {
            for (img, buf) in [(&img_c, &b_c), (&img_d, &b_d), (&img_p, &b_p)] {
                GpuImage::transition(
                    &ctx,
                    cmd,
                    img.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    buf.buffer,
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &region,
                );
                GpuImage::transition(
                    &ctx,
                    cmd,
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                );
            }
            pass.record(&ctx, cmd, &push);
            GpuImage::transition(
                &ctx,
                cmd,
                img_c.image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            );
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                img_c.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                b_c.buffer,
                &region,
            );
        })
        .unwrap();
        let mut out = vec![0.0f32; n * 4];
        unsafe { std::ptr::copy_nonoverlapping(b_c.mapped as *const f32, out.as_mut_ptr(), n * 4) };
        let got: Vec<bool> = (0..n).map(|i| out[i * 4 + 3] > 0.5).collect();
        let rows: Vec<String> = (0..s.height)
            .map(|y| {
                (0..s.width)
                    .map(|x| if got[y * s.width + x] { '#' } else { '.' })
                    .collect()
            })
            .collect();
        pass.destroy(&ctx);
        for b in [b_c, b_d, b_p] {
            b.destroy(&ctx);
        }
        for i in [img_c, img_d, img_p] {
            i.destroy(&ctx);
        }
        assert!(
            masks_match_within_1px(&got, &s.mask, s.width, s.height),
            "the GPU pass drew:\n{}",
            rows.join("\n")
        );
    }

    fn region(w: u32, h: u32) -> [vk::BufferImageCopy; 1] {
        [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            })]
    }

    fn mask_rows(got: &[bool], w: usize, h: usize) -> String {
        (0..h)
            .map(|y| {
                (0..w)
                    .map(|x| if got[y * w + x] { '#' } else { '.' })
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The shared scene's window depth through `proj` (background 1), as the path tracer writes gOutDepth.
    fn window_depth(s: &fixture::Scene, proj: Mat4) -> Vec<f32> {
        s.depth
            .iter()
            .map(|&z| {
                if z.is_finite() && z > 0.0 {
                    let c = proj * glam::Vec4::new(0.0, 0.0, -z, 1.0);
                    c.z / c.w
                } else {
                    1.0
                }
            })
            .collect()
    }

    /// Runs LinePtGpu (pack + lines) over the shared scene fed as the path tracer's passes in `mode`, then puts the
    /// clean colour back; returns (the mask drawn, whether the restore gave the clean colour back exactly).
    fn draw_live(ctx: &VkContext, mode: u32) -> (Vec<bool>, bool) {
        let s = fixture::scene();
        let (w, h) = (s.width as u32, s.height as u32);
        let n = s.width * s.height;
        let none = u32::MAX;
        let proj = Mat4::perspective_rh(1.0, w as f32 / h as f32, 0.1, 100.0);
        let depth = window_depth(&s, proj);
        let color: Vec<f32> = (0..n * 4).map(|i| (i % 7) as f32 * 0.125).collect();
        let normal: Vec<f32> = s
            .normals
            .iter()
            .flat_map(|v| [v[0], v[1], v[2], 0.0])
            .collect();
        // the G-buffer: one instance per (object, material) pair; AOV 8 in slot 1 of 2 (its base is read)
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        let mut pos_obj = vec![0.0f32; n * 4];
        let mut aov = vec![0u32; n * 4 * 2];
        for i in 0..n {
            let (o, m) = (s.object_ids[i], s.material_ids[i]);
            let inst = if o == 0 {
                none
            } else {
                let k = pairs.iter().position(|&p| p == (o, m)).unwrap_or_else(|| {
                    pairs.push((o, m));
                    pairs.len() - 1
                });
                k as u32
            };
            pos_obj[i * 4 + 3] = f32::from_bits(inst);
            let a = (n + i) * 4;
            aov[a] = if o == 0 { none } else { o - 1 };
            aov[a + 1] = if m == 0 { none } else { m - 1 };
            let t: f32 = if o == 0 { 1e10 } else { s.depth[i] };
            aov[a + 2] = t.to_bits();
        }
        let instances: Vec<crate::types::GpuInstance> = pairs
            .iter()
            .map(|&(o, m)| crate::types::GpuInstance {
                object_id: o - 1,
                material_index: m - 1,
                ..Default::default()
            })
            .collect();

        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let usage = vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::STORAGE_BUFFER;
        let up = |bytes: &[u8]| {
            let b = GpuBuffer::new(ctx, bytes.len().max(16) as u64, usage, host, false).unwrap();
            b.write_mapped(bytes);
            b
        };
        let storage = vk::ImageUsageFlags::STORAGE
            | vk::ImageUsageFlags::TRANSFER_DST
            | vk::ImageUsageFlags::TRANSFER_SRC;
        let rgba = vk::Format::R32G32B32A32_SFLOAT;
        let mk = |f: vk::Format| GpuImage::new_2d(ctx, w, h, f, storage, false).unwrap();
        let (img_c, img_d, img_n, img_p) =
            (mk(rgba), mk(vk::Format::R32_SFLOAT), mk(rgba), mk(rgba));
        let (b_c, b_d, b_n, b_p) = (
            up(bytemuck::cast_slice(&color)),
            up(bytemuck::cast_slice(&depth)),
            up(bytemuck::cast_slice(&normal)),
            up(bytemuck::cast_slice(&pos_obj)),
        );
        let (b_aov, b_inst) = (
            up(bytemuck::cast_slice(&aov)),
            up(bytemuck::cast_slice(&instances)),
        );
        let b_out = up(bytemuck::cast_slice(&color));
        let b_back = up(bytemuck::cast_slice(&color));
        let reg = region(w, h);

        let mut pass = LinePtGpu::new(ctx).unwrap();
        pass.bind(
            ctx,
            &LinePtInputs {
                color: img_c.view,
                depth: img_d.view,
                normal: img_n.view,
                pos_obj: img_p.view,
                aov: Some(b_aov.buffer),
                instances: Some(b_inst.buffer),
                width: w,
                height: h,
            },
        )
        .unwrap();
        let pack = LinePackPush::new(mode, 1, w, h);
        let push = LinePush::new(&fixture::style(), proj.inverse(), DEPTH_WINDOW, w, h);
        ctx.submit_one_shot(|cmd| unsafe {
            for (img, buf) in [
                (&img_c, &b_c),
                (&img_d, &b_d),
                (&img_n, &b_n),
                (&img_p, &b_p),
            ] {
                GpuImage::transition(
                    ctx,
                    cmd,
                    img.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                );
                ctx.device.cmd_copy_buffer_to_image(
                    cmd,
                    buf.buffer,
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &reg,
                );
                GpuImage::transition(
                    ctx,
                    cmd,
                    img.image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                );
            }
            pass.record_save(ctx, cmd, img_c.image);
            pass.record(ctx, cmd, &pack, &push);
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                img_c.image,
                vk::ImageLayout::GENERAL,
                b_out.buffer,
                &reg,
            );
            pass.record_restore(ctx, cmd, img_c.image);
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                img_c.image,
                vk::ImageLayout::GENERAL,
                b_back.buffer,
                &reg,
            );
        })
        .unwrap();
        let read = |b: &GpuBuffer| {
            let mut v = vec![0.0f32; n * 4];
            unsafe { std::ptr::copy_nonoverlapping(b.mapped as *const f32, v.as_mut_ptr(), n * 4) };
            v
        };
        let (out, back) = (read(&b_out), read(&b_back));
        // black lines at opacity 1 over a non-black picture: a drawn pixel is the line colour, fully covered
        let got: Vec<bool> = (0..n)
            .map(|i| out[i * 4..i * 4 + 3].iter().all(|&c| c == 0.0) && out[i * 4 + 3] > 0.99)
            .collect();
        let restored = back
            .iter()
            .zip(&color)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        pass.destroy(ctx);
        for b in [b_c, b_d, b_n, b_p, b_aov, b_inst, b_out, b_back] {
            b.destroy(ctx);
        }
        for i in [img_c, img_d, img_n, img_p] {
            i.destroy(ctx);
        }
        (got, restored)
    }

    /// The live Rendered view, still frames: AOV 8 + the normal guide packed and drawn give the shared mask within
    /// 1 px, and the clean colour comes back byte for byte (the next progressive frame continues from it).
    #[test]
    fn the_live_path_trace_still_frame_draws_the_shared_scene() {
        let Ok(ctx) = VkContext::new() else {
            eprintln!("no Vulkan device: the live path trace line test is skipped");
            return;
        };
        let s = fixture::scene();
        let (got, restored) = draw_live(&ctx, PACK_WAVEFRONT);
        assert!(
            masks_match_within_1px(&got, &s.mask, s.width, s.height),
            "AOV 8 drew:\n{}",
            mask_rows(&got, s.width, s.height)
        );
        assert!(restored, "the clean colour comes back exactly");
    }

    /// The live Rendered view, moving frames: the G-buffer's instance (object id + material from the instance
    /// buffer) and normal give the same mask.
    #[test]
    fn the_live_path_trace_moving_frame_draws_the_shared_scene() {
        let Ok(ctx) = VkContext::new() else {
            eprintln!("no Vulkan device: the live path trace line test is skipped");
            return;
        };
        let s = fixture::scene();
        let (got, _) = draw_live(&ctx, PACK_GBUFFER);
        assert!(
            masks_match_within_1px(&got, &s.mask, s.width, s.height),
            "the G-buffer drew:\n{}",
            mask_rows(&got, s.width, s.height)
        );
    }

    #[test]
    fn the_pack_push_names_aov_8_and_the_instance_stride() {
        assert_eq!(std::mem::size_of::<LinePackPush>(), 32);
        let p = LinePackPush::new(PACK_WAVEFRONT, 3, 16, 10);
        assert_eq!(p.a, [PACK_WAVEFRONT, 3 * 16 * 10 * 4, 16, 10]);
        assert_eq!(
            p.b[0] as usize * 4,
            std::mem::size_of::<crate::types::GpuInstance>()
        );
        assert_eq!(LinePackPush::new(PACK_GBUFFER, u32::MAX, 16, 10).a[1], 0);
    }
}
