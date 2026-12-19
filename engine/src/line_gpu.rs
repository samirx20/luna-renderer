//! The Line Style's viewport pass (shaders/line_style.slang): the same edge method as line_style.rs, run on the GPU
//! over Luna Raster's own targets (colour, depth-out, pick) after its render pass: no second geometry pass, one small
//! R32F scratch (each edge pixel's dab half-width) at the frame's size. Made the first time a frame draws lines;
//! nothing of it exists, binds or runs while the Line Style is off.
//!
//! Two compute dispatches (8 x 8 groups): csLineEdges, then csLineComposite (a gather of the dabs within the widest
//! dab's reach). The images are in GENERAL while it runs; the caller puts them there and back (raster.rs record).

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::Mat4;

use crate::line_style::LineStyle;
use crate::mem::GpuImage;
use crate::vk_ctx::VkContext;

pub const SPV_LINE_EDGES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/line_edges_cs.spv"));
pub const SPV_LINE_COMPOSITE: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/line_composite_cs.spv"));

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::line_style::{fixture, masks_match_within_1px, pack_line_w};
    use crate::mem::GpuBuffer;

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
                    let m = s.material_ids[i];
                    [
                        o - 1,
                        0,
                        0,
                        pack_line_w(Some(s.normals[i]), m.checked_sub(1)),
                    ]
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
}
