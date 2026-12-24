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

pub(crate) fn build_pipe(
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
    /// makes the scratch where there is none as large (a gesture's smaller picture works in the whole one's: made again at
    /// its start and its end, each waited for the card). Rewrites the set only when they change; the caller has no frame using it in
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
            .map_or(true, |e| e.width < w || e.height < h);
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
/// (The progressive accumulation under the lines is kept and put back by the renderer: keep_accumulation.)
pub struct LinePtGpu {
    line: LineGpu,
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    p_pack: vk::Pipeline,
    pick: Option<GpuImage>,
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
            stand_in,
            bound: None,
        })
    }

    /// Points the pass at `inp`, making its pick scratch at that size. Rewrites the sets only
    /// when something changed; the caller has no frame using them in flight (after the renderer's wait_async).
    pub fn bind(&mut self, ctx: &VkContext, inp: &LinePtInputs) -> Result<(), String> {
        let (w, h) = (inp.width, inp.height);
        let resized = self
            .pick
            .as_ref()
            .map_or(true, |p| p.width < w || p.height < h);
        if resized {
            if let Some(old) = self.pick.take() {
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
            ctx.submit_one_shot(|cmd| {
                GpuImage::transition(
                    ctx,
                    cmd,
                    pick.image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                );
            })?;
            self.pick = Some(pick);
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

    pub fn destroy(self, ctx: &VkContext) {
        let Self {
            line,
            dsl,
            pool,
            layout,
            p_pack,
            pick,
            stand_in,
            ..
        } = self;
        line.destroy(ctx);
        if let Some(img) = pick {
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
