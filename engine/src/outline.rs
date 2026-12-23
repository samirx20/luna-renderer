//! The selection's and the hover's mask, drawn within the frame's own command buffer (shaders/outline.slang).
//!
//! The window draws the ring round what is picked and the thinner line round what the pointer is over from a mask of two
//! bytes a pixel: which flagged item is there, and whether the picture shows it (core/view/shaders/native_post.frag; it
//! has to be drawn after the display transform, in display colours). That mask was made on the processor from two id
//! pictures read back whole, the second of them the scene drawn again with everything else left out: 32 bytes a pixel over
//! the bus, two waits for the card and a loop over every pixel at each step of the camera. Now the flagged items alone are
//! drawn once more, at the frame's end, against the ids and the depth it left on the card, straight into an image the
//! window's device shares. Nothing waits and nothing is read back; what it costs goes with what is picked.
//!
//! The rules are the old mask's (`tests::old_mask`): an item's area is its own silhouette, as if nothing stood before it;
//! bit 2 says where it shows; items of one shape are items of their own; an item of many meshes has one hash.

use ash::vk;
use std::collections::HashMap;

use crate::mem::{GpuBuffer, GpuImage};
use crate::pipeline_cache::KernelFiles;
use crate::raster::{
    create_depth_image, draws_front, DrawKind, HiddenPlace, RasterDraw, StrandLod, DEPTH_FORMAT,
    FRONT_DEPTH, PICK_ID_MASK,
};
use crate::raster_pipes::{create_graphics_pipe, BlendMode, DepthMode, PipeDesc, Stage};
use crate::two_sizes::{Turn, TwoSizes};
use crate::types::GpuMaterial;
use crate::vk_ctx::VkContext;

const VS: Stage = Stage {
    spv: include_bytes!(concat!(env!("OUT_DIR"), "/outline_vs.spv")),
    entry: "vsOutline",
};
const RIBBON_VS: Stage = Stage {
    spv: include_bytes!(concat!(env!("OUT_DIR"), "/outline_ribbon_vs.spv")),
    entry: "vsOutlineRibbon",
};
const FS: Stage = Stage {
    spv: include_bytes!(concat!(env!("OUT_DIR"), "/outline_fs.spv")),
    entry: "fsOutline",
};

/// For the driver cache's key (pipeline_cache.rs shader_set_hash).
pub const SPVS: [&[u8]; 3] = [VS.spv, RIBBON_VS.spv, FS.spv];

/// The mask's first byte.
pub const SELECTED: u32 = 1;
pub const HOVERED: u32 = 2;
pub const SHOWS: u32 = 4;

/// outline.slang MARK_*.
const MARK_CUT: u32 = 4;
const MARK_PLACES: u32 = 8;
const MARK_TRACED: u32 = 16;
const MARK_HASH_SHIFT: u32 = 8;

const MASK_FORMAT: vk::Format = vk::Format::R8G8_UNORM;
/// core/view/viewport_item.cpp VkBridge imports it with these very uses.
const MASK_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw(),
);

/// A flagged item as the host names it (rt_set_outline): object `object` whole (`of` 0), or of a mesh several items share
/// every instance i with i % `of` == `place`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OutlineMark {
    pub object: u32,
    pub place: u32,
    pub of: u32,
    /// SELECTED | HOVERED
    pub flags: u32,
    /// The hash of the item the object is a piece of (one outline round them all), 0 = its own. Not read for a place.
    pub hash: u32,
}

/// An object id's hash byte: Knuth's multiplicative hash's top byte, 0 lifted to 1 (0 means "no item").
pub fn mask_hash(id: u32) -> u32 {
    (id.wrapping_mul(2_654_435_761) >> 24).max(1)
}

/// `marks` as `marked_draws` reads them: ids without tags, in order, nothing that flags nothing.
pub fn sorted_marks(marks: &[OutlineMark]) -> Vec<OutlineMark> {
    let mut m: Vec<OutlineMark> = marks
        .iter()
        .filter(|m| m.flags & (SELECTED | HOVERED) != 0 && (m.of == 0 || m.place < m.of))
        .map(|m| OutlineMark {
            object: m.object & PICK_ID_MASK,
            ..*m
        })
        .collect();
    m.sort_unstable();
    m.dedup();
    m
}

/// One draw of the mask: `draw`'s instances, all flagged alike.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarkedDraw {
    pub draw: RasterDraw,
    /// outline.slang RasterPush.mark
    pub mark: u32,
}

/// What of `draws` the mask draws, in their order: the flagged objects, and of the shared meshes the flagged instances in
/// runs. `marks`: `sorted_marks`'. `front` as `draws_front`'s. `cut`: a material that may leave pixels out (`may_cut`).
/// It goes over the flagged places, never over a mesh's other instances.
pub fn marked_draws(
    draws: &[RasterDraw],
    marks: &[OutlineMark],
    front: (&[u32], &[HiddenPlace]),
    cut: impl Fn(u32) -> bool,
) -> Vec<MarkedDraw> {
    let mut out = Vec::new();
    for d in draws {
        if d.kind == DrawKind::ShadowOnly || d.vertex_count == 0 || d.instance_count == 0 {
            continue;
        }
        let id = d.object_id & PICK_ID_MASK;
        let at = marks.partition_point(|m| m.object < id);
        let mine = &marks[at..at + marks[at..].partition_point(|m| m.object == id)];
        let Some(first) = mine.first() else { continue };
        let cut = if cut(d.material) { MARK_CUT } else { 0 };
        let mut push = |draw: RasterDraw, mark: u32| {
            out.extend(
                draws_front(&[draw], front.0, front.1)
                    .into_iter()
                    .map(|draw| MarkedDraw {
                        draw,
                        mark: mark | cut,
                    }),
            );
        };
        if first.of == 0 {
            let hash = if first.hash == 0 {
                mask_hash(id)
            } else {
                first.hash & 0xFF
            };
            push(*d, first.flags | hash << MARK_HASH_SHIFT);
            continue;
        }
        let mut each: Vec<(u32, u32)> = mine
            .iter()
            .flat_map(|m| {
                (m.place..d.instance_count)
                    .step_by(m.of.max(1) as usize)
                    .map(|i| (i, m.flags))
            })
            .collect();
        each.sort_unstable();
        for run in each.chunk_by(|a, b| b.0 == a.0 + 1 && b.1 == a.1) {
            let draw = RasterDraw {
                from: d.from + run[0].0,
                instance_count: run.len() as u32,
                ..*d
            };
            push(draw, run[0].1 | MARK_PLACES);
        }
    }
    out
}

/// Whether a surface of this material can be missing from a Material or Rendered picture where its triangles are, in ways
/// the outline's shader doesn't work out itself (an opacity its node graph makes, or none at all).
pub fn may_cut(m: &GpuMaterial) -> bool {
    m.sheen_params[2] > 0.0 || m.base_color_alpha[3] <= 0.0
}

/// What a mask was drawn from: the same again, and the one there stays (a refining still, a light or a colour changed).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutlineKey {
    pub size: (u32, u32),
    pub view: [f32; 16],
    pub proj: [f32; 16],
    /// RtRenderer::pick_scene_key, how the frame is drawn, and the marks
    pub scene: u64,
}

/// A frame's outline, before the frame is recorded.
pub struct OutlineAsk {
    pub key: OutlineKey,
    pub draws: Vec<MarkedDraw>,
    /// How this view draws its strands (RasterFrame::strands).
    pub strands: HashMap<u32, (StrandLod, u32)>,
    /// The frame's sub-pixel offset, in pixels (raster.rs live_jitter).
    pub jitter: [f32; 2],
    /// X-ray: every edge drawn, whatever is before it.
    pub xray: bool,
    /// The window's device takes this engine's pictures from the card (RtRenderer::export_win32).
    pub export: bool,
    /// This one goes to the window by its memory's handle; else it is copied for the processor.
    pub shared: bool,
}

/// The frame the mask is drawn against: Luna Raster's depth and ids (made readable first, raster.rs record_outline), or
/// the path tracer's depth, which stays in GENERAL.
#[derive(Clone, Copy)]
pub enum Shown<'a> {
    Raster {
        depth: &'a GpuImage,
        pick: &'a GpuImage,
    },
    Traced {
        depth: &'a GpuImage,
    },
}

/// Where a picture's mask is (RtRenderer::outline_out): width x height x 2 bytes, rows as Luna's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutlineOut {
    /// The handle of its memory, a dedicated allocation of so many bytes, and an image as MASK_FORMAT / MASK_USAGE say.
    Shared { handle: isize, bytes: u64 },
    /// On the processor, until the next live picture.
    Host(*const u8),
}

struct Target {
    mask: GpuImage,
    depth: (vk::Image, vk::DeviceMemory, vk::ImageView),
    framebuffer: vk::Framebuffer,
}

/// What the frame being recorded does.
struct Job {
    key: OutlineKey,
    draws: Vec<MarkedDraw>,
    strands: HashMap<u32, (StrandLod, u32)>,
    steady: [f32; 2],
    xray: bool,
    traced: Option<vk::Image>,
    /// Drawn again; else the mask there stands and is only copied.
    redraw: bool,
    copy: bool,
}

/// raster.slang RasterPush under LUNA_OUTLINE.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Push {
    first_instance: u32,
    marks: u32,
    strand: u32,
    every: u32,
    steady: [f32; 2],
    mark: u32,
    pad: u32,
}

pub struct Outline {
    device: ash::Device,
    files: KernelFiles,
    render_pass: vk::RenderPass,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    /// [meshes, strands], depth-tested then X-ray
    pipes: [vk::Pipeline; 4],
    target: Option<Target>,
    /// The view's other size's (two_sizes.rs).
    sizes: TwoSizes<Target>,
    /// The mask on the processor (a view that can't share the card's memory).
    host: Option<GpuBuffer>,
    /// What the mask holds, None: nothing a frame may show.
    drawn: Option<OutlineKey>,
    /// `host` holds that mask too.
    copied: bool,
    job: Option<Job>,
    said: bool,
    /// How many masks were drawn: a frame whose mask stands draws none (the picture test counts them).
    #[cfg(test)]
    pub(crate) times: u32,
}

fn barrier(
    from: (vk::PipelineStageFlags2, vk::AccessFlags2),
    to: (vk::PipelineStageFlags2, vk::AccessFlags2),
) -> vk::MemoryBarrier2<'static> {
    vk::MemoryBarrier2::default()
        .src_stage_mask(from.0)
        .src_access_mask(from.1)
        .dst_stage_mask(to.0)
        .dst_access_mask(to.1)
}

impl Outline {
    /// `scene`: Luna Raster's own descriptor set layout, bound as set 0. No pipeline is made before one is drawn with.
    pub fn new(
        ctx: &VkContext,
        scene: vk::DescriptorSetLayout,
        files: KernelFiles,
    ) -> Result<Self, String> {
        let mut o = Outline {
            device: ctx.device.clone(),
            files,
            render_pass: vk::RenderPass::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            layout: vk::PipelineLayout::null(),
            pipes: [vk::Pipeline::null(); 4],
            target: None,
            sizes: TwoSizes::default(),
            host: None,
            drawn: None,
            copied: false,
            job: None,
            said: false,
            #[cfg(test)]
            times: 0,
        };
        match o.make(scene) {
            Ok(()) => Ok(o),
            Err(e) => {
                o.destroy(ctx);
                Err(format!("outline: {e}"))
            }
        }
    }

    fn make(&mut self, scene: vk::DescriptorSetLayout) -> Result<(), vk::Result> {
        let d = &self.device;
        let attachments = [
            vk::AttachmentDescription::default()
                .format(MASK_FORMAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                // (shared with the window's device: between frames it is handed over in GENERAL, vk_ctx.rs)
                .initial_layout(vk::ImageLayout::GENERAL)
                .final_layout(vk::ImageLayout::GENERAL),
            vk::AttachmentDescription::default()
                .format(DEPTH_FORMAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::DONT_CARE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
        ];
        let color = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let depth = vk::AttachmentReference {
            attachment: 1,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color)
            .depth_stencil_attachment(&depth)];
        let tests = vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
        let dependencies = [
            // the last mask read out, and the last one's depth, before this one is written
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(vk::PipelineStageFlags::ALL_COMMANDS)
                .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT | tests)
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(vk::PipelineStageFlags::ALL_COMMANDS)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE),
        ];
        let binding = |b: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        };
        let bindings = [binding(0), binding(1)];
        // (a path-traced frame has no ids: its marks say so, and the shader never looks at that binding)
        let flags = [
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::PARTIALLY_BOUND,
        ];
        let mut flags =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::SAMPLED_IMAGE,
            descriptor_count: 2,
        }];
        let push = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: std::mem::size_of::<Push>() as u32,
        }];
        unsafe {
            let ci = vk::RenderPassCreateInfo::default()
                .attachments(&attachments)
                .subpasses(&subpass)
                .dependencies(&dependencies);
            self.render_pass = d.create_render_pass(&ci, None)?;
            let ci = vk::DescriptorSetLayoutCreateInfo::default()
                .bindings(&bindings)
                .push_next(&mut flags);
            self.set_layout = d.create_descriptor_set_layout(&ci, None)?;
            self.pool = d.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(1)
                    .pool_sizes(&sizes),
                None,
            )?;
            let one = [self.set_layout];
            self.set = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&one),
            )?[0];
            let both = [scene, self.set_layout];
            let ci = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&both)
                .push_constant_ranges(&push);
            self.layout = d.create_pipeline_layout(&ci, None)?;
        }
        Ok(())
    }

    /// The pipeline that draws meshes or strands, made (or read back from disk) the first time.
    fn pipe(&mut self, strands: bool, xray: bool) -> Result<(), String> {
        let i = strands as usize + 2 * xray as usize;
        if self.pipes[i] != vk::Pipeline::null() {
            return Ok(());
        }
        let key = [
            "outline_mesh",
            "outline_strands",
            "outline_mesh_xray",
            "outline_strands_xray",
        ][i];
        let desc = PipeDesc {
            vs: if strands { RIBBON_VS } else { VS },
            fs: FS,
            subpass: 0,
            color_attachments: 1,
            depth: if xray {
                DepthMode::Off
            } else {
                DepthMode::TestWrite
            },
            blend: BlendMode::Off,
        };
        self.pipes[i] = self.files.with_cache(&self.device, key, |cache| {
            create_graphics_pipe(
                &self.device,
                cache,
                self.layout,
                self.render_pass,
                &desc,
                key,
            )
        })?;
        Ok(())
    }

    /// The one every first pick draws with, made with the view (RtRenderer::prepare_raster) and not at the click.
    pub fn ahead(&mut self) -> Result<(), String> {
        self.pipe(false, false)
    }

    fn sized(&mut self, ctx: &VkContext, w: u32, h: u32, export: bool) -> Result<(), String> {
        let gone = match self
            .sizes
            .turn(&mut self.target, (w, h), |t| (t.mask.width, t.mask.height))
        {
            Turn::Same | Turn::Back => return Ok(()), // (the caller draws it again)
            Turn::Make(gone) => gone,
        };
        gone.into_iter().for_each(|t| self.let_go(ctx, t));
        let mask = GpuImage::new_2d(ctx, w, h, MASK_FORMAT, MASK_USAGE, export)?;
        let depth = match unsafe { create_depth_image(ctx, w, h) } {
            Ok(d) => d,
            Err(e) => {
                mask.destroy(ctx);
                return Err(e);
            }
        };
        let views = [mask.view, depth.2];
        let ci = vk::FramebufferCreateInfo::default()
            .render_pass(self.render_pass)
            .attachments(&views)
            .width(w)
            .height(h)
            .layers(1);
        let framebuffer = unsafe { self.device.create_framebuffer(&ci, None) };
        let bad = framebuffer
            .as_ref()
            .err()
            .map(|e| format!("create_framebuffer: {e}"));
        let image = mask.image;
        self.target = Some(Target {
            mask,
            depth,
            framebuffer: framebuffer.unwrap_or_default(),
        });
        // a shared image is handed out in GENERAL at the end of every submission from its first on
        let made = match bad {
            Some(e) => Err(e),
            None => ctx.submit_one_shot(|cmd| {
                GpuImage::transition(
                    ctx,
                    cmd,
                    image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::GENERAL,
                );
            }),
        };
        if made.is_err() {
            self.free(ctx);
        }
        made
    }

    fn let_go(&self, ctx: &VkContext, t: Target) {
        unsafe {
            self.device.destroy_framebuffer(t.framebuffer, None);
            self.device.destroy_image_view(t.depth.2, None);
            self.device.destroy_image(t.depth.0, None);
            self.device.free_memory(t.depth.1, None);
        }
        t.mask.destroy(ctx);
    }

    /// The view's own size (None: no second size is kept); no frame in flight.
    pub fn set_view_size(&mut self, ctx: &VkContext, full: Option<(u32, u32)>) {
        if let Some(t) = self.sizes.set_full(full) {
            self.let_go(ctx, t);
        }
    }

    pub fn drop_size_by(&mut self, ctx: &VkContext) {
        if let Some(t) = self.sizes.take_by() {
            self.let_go(ctx, t);
        }
    }

    /// Bytes of the other size's mask and its depth (D32).
    pub fn held_by(&self) -> u64 {
        self.sizes
            .by()
            .map_or(0, |t| t.mask.alloc_size + t.mask.width as u64 * t.mask.height as u64 * 4)
    }

    /// The pictures go (another size, or nobody looks at the view); no frame in flight.
    pub fn free(&mut self, ctx: &VkContext) {
        self.drawn = None;
        self.copied = false;
        self.job = None;
        for t in [self.target.take(), self.sizes.take_by()].into_iter().flatten() {
            self.let_go(ctx, t);
        }
        if let Some(b) = self.host.take() {
            b.destroy(ctx);
        }
    }

    /// Before the raster state's own layouts go; no frame in flight. (A null handle is nothing to destroy.)
    pub fn destroy(&mut self, ctx: &VkContext) {
        self.free(ctx);
        unsafe {
            for p in &mut self.pipes {
                self.device.destroy_pipeline(std::mem::take(p), None);
            }
            self.device
                .destroy_pipeline_layout(std::mem::take(&mut self.layout), None);
            self.device
                .destroy_descriptor_pool(std::mem::take(&mut self.pool), None);
            self.device
                .destroy_descriptor_set_layout(std::mem::take(&mut self.set_layout), None);
            self.device
                .destroy_render_pass(std::mem::take(&mut self.render_pass), None);
        }
    }

    /// Whether the mask there is the one `key` asks for: nothing is drawn then.
    pub fn stands(&self, key: &OutlineKey) -> bool {
        self.drawn.as_ref() == Some(key)
    }

    /// Makes ready what `record` draws in the frame about to be recorded: no frame in flight (the last one read the set).
    /// A frame that goes on to the card, or fails, says so to `finish`. A card that can't draw the mask draws none (said
    /// once), never a failed picture.
    pub fn prepare(&mut self, ctx: &VkContext, ask: OutlineAsk, shown: Shown) {
        self.job = None;
        if let Err(e) = self.try_prepare(ctx, ask, shown) {
            if !std::mem::replace(&mut self.said, true) {
                eprintln!("[rostrum-rt] the selection's outline is left out: {e}");
            }
        }
    }

    fn try_prepare(
        &mut self,
        ctx: &VkContext,
        ask: OutlineAsk,
        shown: Shown,
    ) -> Result<(), String> {
        let (w, h) = ask.key.size;
        let redraw = !self.stands(&ask.key);
        if redraw {
            self.sized(ctx, w, h, ask.export)?;
            self.drawn = None;
            self.copied = false;
            for strands in [false, true] {
                if ask
                    .draws
                    .iter()
                    .any(|d| (d.draw.kind == DrawKind::Ribbon) == strands)
                {
                    self.pipe(strands, ask.xray)?;
                }
            }
            let info = |image: &GpuImage, layout: vk::ImageLayout| {
                [vk::DescriptorImageInfo::default()
                    .image_view(image.view)
                    .image_layout(layout)]
            };
            let read = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            let (depth, pick) = match shown {
                Shown::Raster { depth, pick } => (info(depth, read), Some(info(pick, read))),
                Shown::Traced { depth } => (info(depth, vk::ImageLayout::GENERAL), None),
            };
            let write = |binding: u32| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            };
            let mut writes = vec![write(0).image_info(&depth)];
            if let Some(p) = pick.as_ref() {
                writes.push(write(1).image_info(p));
            }
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
        }
        let copy = !ask.shared && !self.copied;
        let size = w as u64 * h as u64 * 2;
        if copy && self.host.as_ref().map_or(true, |b| b.size < size) {
            if let Some(b) = self.host.take() {
                b.destroy(ctx);
            }
            let plain =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let to = vk::BufferUsageFlags::TRANSFER_DST;
            self.host = Some(
                GpuBuffer::new(
                    ctx,
                    size,
                    to,
                    plain | vk::MemoryPropertyFlags::HOST_CACHED,
                    false,
                )
                .or_else(|_| GpuBuffer::new(ctx, size, to, plain, false))?,
            );
        }
        self.job = Some(Job {
            key: ask.key,
            draws: if redraw { ask.draws } else { Vec::new() },
            strands: ask.strands,
            steady: [
                -2.0 * ask.jitter[0] / w.max(1) as f32,
                -2.0 * ask.jitter[1] / h.max(1) as f32,
            ],
            xray: ask.xray,
            traced: match shown {
                Shown::Traced { depth } => Some(depth.image),
                Shown::Raster { .. } => None,
            },
            redraw,
            copy,
        });
        Ok(())
    }

    /// Whether `record` has anything to do in the frame `prepare` was for.
    pub fn due(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.redraw || j.copy)
    }

    /// Whether the frame being recorded draws the mask (its ids and depth are then to be readable).
    pub fn draws(&self) -> bool {
        self.job.as_ref().is_some_and(|j| j.redraw)
    }

    /// Last in the frame. `scene`: Luna Raster's descriptor set, its uniforms this frame's.
    pub fn record(&self, ctx: &VkContext, cmd: vk::CommandBuffer, scene: vk::DescriptorSet) {
        let (Some(job), Some(t)) = (self.job.as_ref(), self.target.as_ref()) else {
            return;
        };
        if job.redraw {
            unsafe { self.record_draws(ctx, cmd, scene, job, t) };
        }
        let Some(host) = self.host.as_ref().filter(|_| job.copy) else {
            return;
        };
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let region = [vk::BufferImageCopy::default()
            .image_subresource(layers)
            .image_extent(vk::Extent3D {
                width: t.mask.width,
                height: t.mask.height,
                depth: 1,
            })];
        let read = [barrier(
            (
                vk::PipelineStageFlags2::ALL_TRANSFER,
                vk::AccessFlags2::TRANSFER_WRITE,
            ),
            (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ),
        )];
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                t.mask.image,
                vk::ImageLayout::GENERAL,
                host.buffer,
                &region,
            );
            ctx.device
                .cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&read));
        }
    }

    unsafe fn record_draws(
        &self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        scene: vk::DescriptorSet,
        job: &Job,
        t: &Target,
    ) {
        let d = &ctx.device;
        if job.traced.is_some() {
            // the path tracer's depth, written by a kernel (or a copy) earlier in this frame or the last submission
            let read = [barrier(
                (
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    vk::AccessFlags2::MEMORY_WRITE,
                ),
                (
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_SAMPLED_READ,
                ),
            )];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&read));
        }
        let (w, h) = (t.mask.width, t.mask.height);
        let area = vk::Rect2D {
            offset: vk::Offset2D::default(),
            extent: vk::Extent2D {
                width: w,
                height: h,
            },
        };
        let clears = [
            vk::ClearValue {
                color: vk::ClearColorValue { float32: [0.0; 4] },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];
        let begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(t.framebuffer)
            .render_area(area)
            .clear_values(&clears);
        let whole = vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: w as f32,
            height: h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let before = vk::Viewport {
            max_depth: FRONT_DEPTH,
            ..whole
        };
        d.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
        d.cmd_set_scissor(cmd, 0, &[area]);
        d.cmd_bind_descriptor_sets(
            cmd,
            vk::PipelineBindPoint::GRAPHICS,
            self.layout,
            0,
            &[scene, self.set],
            &[],
        );
        // meshes, then strands, as the frame draws them (X-ray: the last drawn is what is seen)
        for strands in [false, true] {
            let mut bound = false;
            for m in job
                .draws
                .iter()
                .filter(|m| (m.draw.kind == DrawKind::Ribbon) == strands)
            {
                if !bound {
                    let pipe = self.pipes[strands as usize + 2 * job.xray as usize];
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                    bound = true;
                }
                let r = &m.draw;
                let (lod, steps) = if strands {
                    job.strands.get(&r.object_id).copied().unwrap_or_default()
                } else {
                    Default::default()
                };
                let count = if lod.per == 0 {
                    r.vertex_count
                } else {
                    lod.vertices(r.segments, steps)
                };
                let [strand, every] = if strands { lod.push() } else { [0, 1] };
                let push = Push {
                    first_instance: r.first_instance,
                    marks: u32::from(r.front) << 1,
                    strand,
                    every,
                    steady: job.steady,
                    mark: m.mark | if job.traced.is_some() { MARK_TRACED } else { 0 },
                    pad: 0,
                };
                d.cmd_push_constants(
                    cmd,
                    self.layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&push),
                );
                d.cmd_set_viewport(cmd, 0, &[if r.front { before } else { whole }]);
                d.cmd_draw(cmd, count, r.instance_count, 0, r.from);
            }
        }
        d.cmd_end_render_pass(cmd);
    }

    /// The frame `prepare` was for went to the card (or did not): whether a mask of it stands.
    pub fn finish(&mut self, submitted: bool) -> bool {
        let Some(job) = self.job.take() else {
            return false;
        };
        if submitted {
            #[cfg(test)]
            {
                self.times += u32::from(job.redraw);
            }
            self.drawn = Some(job.key);
            self.copied |= job.copy;
        } else if job.redraw {
            self.drawn = None;
        }
        submitted
    }

    /// The mask's memory as the window's device imports it: (handle, bytes).
    pub fn shared(&self) -> Option<(isize, u64)> {
        let m = &self.target.as_ref()?.mask;
        (m.win32_handle != 0).then_some((m.win32_handle, m.alloc_size))
    }

    /// The mask on the processor, rows as Luna's.
    pub fn on_host(&self) -> Option<&[u8]> {
        let (b, m) = (
            self.host.as_ref().filter(|_| self.copied)?,
            &self.target.as_ref()?.mask,
        );
        Some(unsafe {
            std::slice::from_raw_parts(
                b.mapped as *const u8,
                m.width as usize * m.height as usize * 2,
            )
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::raster::{ViewMode, FLAG_XRAY, PICK_NONE};
    use crate::renderer::{MeshCpu, RtRenderer};
    use crate::types::{GpuLight, GpuVertex, LIGHT_RECT, VERTEX_COLOR_NONE};
    use glam::{Mat4, Vec3};

    /// The mask as it was made on the processor until now: `alone`, a pick picture of the flagged items only (4 u32 a
    /// pixel: id, instance, ..), and `shown`, one of everything. None: no flagged item shows anywhere, no outline.
    fn old_mask(alone: &[u32], shown: &[u32], marks: &[OutlineMark]) -> Option<Vec<u8>> {
        let mut out = vec![0u8; alone.len() / 2];
        let mut any = false;
        for ((a, s), o) in alone.chunks(4).zip(shown.chunks(4)).zip(out.chunks_mut(2)) {
            let id = a[0] & PICK_ID_MASK;
            let of_id = |m: &&OutlineMark| m.object == id && (m.of == 0 || a[1] % m.of == m.place);
            let Some(m) = marks.iter().find(of_id).filter(|_| a[0] != PICK_NONE) else {
                continue;
            };
            let seen =
                s[0] != PICK_NONE && (s[0] & PICK_ID_MASK) == id && (m.of == 0 || s[1] == a[1]);
            o[0] = (m.flags | if seen { SHOWS } else { 0 }) as u8;
            o[1] = match (m.of, m.hash) {
                (0, 0) => mask_hash(id),
                (0, h) => h,
                _ => mask_hash(id.wrapping_add((a[1] + 1).wrapping_mul(0x9E37_79B1))),
            } as u8;
            any |= seen;
        }
        any.then_some(out)
    }

    fn whole(object: u32, flags: u32, hash: u32) -> OutlineMark {
        OutlineMark {
            object,
            place: 0,
            of: 0,
            flags,
            hash,
        }
    }

    fn place(object: u32, place: u32, of: u32, flags: u32) -> OutlineMark {
        OutlineMark {
            object,
            place,
            of,
            flags,
            hash: 0,
        }
    }

    /// A pick picture of (id, instance) pixels.
    fn ids(px: &[(u32, u32)]) -> Vec<u32> {
        px.iter().flat_map(|&(id, at)| [id, at, 0, 0]).collect()
    }

    fn draw(object_id: u32, instance_count: u32) -> RasterDraw {
        RasterDraw {
            object_id,
            first_instance: 10,
            from: 0,
            instance_count,
            vertex_count: 6,
            segments: 0,
            material: 0,
            front: false,
            kind: DrawKind::Mesh,
        }
    }

    #[test]
    fn the_old_mask_is_what_the_host_made() {
        let h = |id| mask_hash(id) as u8;
        let marks = [whole(7, SELECTED, 0), whole(9, HOVERED, 0)];
        let px = ids(&[(PICK_NONE, 0), (7, 0), (0x4000_0000 | 9, 0), (3, 0)]);
        assert_eq!(
            old_mask(&px, &px, &marks),
            Some(vec![0, 0, 5, h(7), 6, h(9), 0, 0])
        );
        assert_eq!(old_mask(&px, &px, &[]), None);
        assert_eq!(old_mask(&px, &px, &[whole(8, SELECTED, 0)]), None);
        // something stands before it at one pixel, then at every one
        let (alone, shown) = (ids(&[(7, 0), (7, 0)]), ids(&[(7, 0), (3, 0)]));
        assert_eq!(
            old_mask(&alone, &shown, &marks),
            Some(vec![5, h(7), 1, h(7)])
        );
        assert_eq!(old_mask(&alone, &ids(&[(3, 0), (3, 0)]), &marks), None);
        // items of one shape, then the pieces of one item
        let twins = ids(&[(7, 0), (7, 1)]);
        let one = old_mask(&twins, &twins, &[place(7, 1, 2, SELECTED)]).unwrap();
        assert_eq!((one[0], one[2]), (0, 5));
        let pieces = ids(&[(7, 0), (8, 0), (9, 0)]);
        let marks = [whole(7, 1, 77), whole(8, 1, 77), whole(9, 1, 0)];
        assert_eq!(
            old_mask(&pieces, &pieces, &marks),
            Some(vec![5, 77, 5, 77, 5, h(9)])
        );
    }

    #[test]
    fn hashes_are_never_nothing() {
        assert_eq!(mask_hash(0), 1);
        assert!((0..100_000).all(|id| (1..=255).contains(&mask_hash(id))));
    }

    #[test]
    fn marks_are_in_order_and_flag_something() {
        let given = [
            whole(9 | 0x4000_0000, HOVERED, 0),
            whole(7, SELECTED, 0),
            whole(5, 0, 0),
            place(3, 2, 2, SELECTED),
            whole(7, SELECTED, 0),
        ];
        assert_eq!(
            sorted_marks(&given),
            [whole(7, SELECTED, 0), whole(9, HOVERED, 0)]
        );
    }

    #[test]
    fn only_what_is_flagged_is_drawn() {
        // 300 items and one picked: one draw
        let scene: Vec<RasterDraw> = (1..=300).map(|id| draw(id, 1)).collect();
        let got = marked_draws(
            &scene,
            &sorted_marks(&[whole(42, SELECTED, 0)]),
            (&[], &[]),
            |_| false,
        );
        assert_eq!(
            got,
            [MarkedDraw {
                draw: draw(42, 1),
                mark: SELECTED | mask_hash(42) << 8
            }]
        );

        let unseen = RasterDraw {
            kind: DrawKind::ShadowOnly,
            ..draw(42, 1)
        };
        assert!(
            marked_draws(&[unseen], &[whole(42, SELECTED, 0)], (&[], &[]), |_| false).is_empty()
        );
        assert!(marked_draws(&scene, &[], (&[], &[]), |_| false).is_empty());

        // an item's pieces keep its hash, and a cut-out says so
        let got = marked_draws(&scene, &[whole(7, HOVERED, 77)], (&[], &[]), |_| true);
        assert_eq!(got[0].mark, HOVERED | MARK_CUT | 77 << 8);
        // In front comes with the draw
        let got = marked_draws(&scene, &[whole(7, HOVERED, 0)], (&[7], &[]), |_| false);
        assert!(got.len() == 1 && got[0].draw.front);
    }

    #[test]
    fn items_of_one_shape_are_drawn_in_runs() {
        let runs =
            |marks: &[OutlineMark], n: u32, front: &[HiddenPlace]| -> Vec<(u32, u32, u32, bool)> {
                marked_draws(&[draw(7, n)], &sorted_marks(marks), (&[], front), |_| false)
                    .iter()
                    .map(|m| {
                        assert_eq!(m.mark & MARK_PLACES, MARK_PLACES);
                        (m.draw.from, m.draw.instance_count, m.mark & 3, m.draw.front)
                    })
                    .collect()
            };
        // neighbours flagged alike are one draw, another flag another
        let marks = [place(7, 1, 5, 1), place(7, 2, 5, 1), place(7, 3, 5, 2)];
        assert_eq!(runs(&marks, 5, &[]), [(1, 2, 1, false), (3, 1, 2, false)]);
        // a mesh whose items each have two instances (i % 3)
        assert_eq!(
            runs(&[place(7, 1, 3, 1)], 6, &[]),
            [(1, 1, 1, false), (4, 1, 1, false)]
        );
        let front = [HiddenPlace {
            object: 7,
            place: 2,
            of: 5,
        }];
        assert_eq!(
            runs(&marks[..2], 5, &front),
            [(1, 1, 1, false), (2, 1, 1, true)]
        );
    }

    const W: u32 = 96;
    const H: u32 = 64;

    /// A square facing the camera, `half` wide each way, its middle at each of `at`.
    pub(crate) fn square(object_id: u32, half: f32, at: &[Vec3]) -> MeshCpu {
        let v = |x: f32, y: f32| {
            GpuVertex::new(
                [x * half, y * half, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [x, y],
                VERTEX_COLOR_NONE,
            )
        };
        let transforms: Vec<Mat4> = at.iter().map(|&p| Mat4::from_translation(p)).collect();
        MeshCpu {
            vertices: vec![v(-1.0, -1.0), v(1.0, -1.0), v(1.0, 1.0), v(-1.0, 1.0)].into(),
            indices: vec![0, 1, 2, 0, 2, 3].into(),
            card: 0,
            material_id: 1,
            object_id,
            display_color: [1.0; 3],
            opaque: true,
            ray_mask: 0x03,
            prev_transforms: transforms.clone(),
            transforms,
            mask_shade: Vec::new(),
        }
    }

    fn picked(r: &mut RtRenderer) -> Vec<u32> {
        let px = (W * H) as usize;
        let mut ids = vec![0u32; px * 4];
        r.pick_region(0, 0, W, H, &mut ids, &mut vec![0.0; px])
            .unwrap();
        ids
    }

    /// The card's mask is the one two id pictures gave, in every way the view draws; a frame that changes nothing
    /// draws none, a camera move one. Skipped without a graphics card.
    #[test]
    fn the_card_draws_the_mask_the_host_made() {
        let mut r = match RtRenderer::new(false) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("no Vulkan device ({e}): the outline's picture test is skipped");
                return;
            }
        };
        r.set_materials(vec![
            GpuMaterial::default(),
            GpuMaterial {
                base_color_alpha: [0.7, 0.6, 0.5, 1.0],
                rough_metal_ior_spec: [0.6, 0.0, 1.5, 0.5],
                ..Default::default()
            },
        ]);
        r.set_lights(vec![GpuLight {
            pos_type: [0.0, 1.5, 3.0, f32::from_bits(LIGHT_RECT)],
            dir_intensity: [0.0, 0.0, -1.0, 10.0],
            color_area: [1.0, 1.0, 1.0, 0.25],
            tangent_width: [1.0, 0.0, 0.0, 0.5],
            bitangent_height: [0.0, 1.0, 0.0, 0.5],
            extra: [0.0, 0.0, 1.0, 0.0],
            ..GpuLight::default()
        }]);
        let p = Vec3::new;
        // 7 picked, 3 over its corner; 9 hovered, partly behind 7; 11 three items of one shape, one picked and one
        // hovered, one before the other; 12 and 13 pieces of one picked item, side by side
        r.set_mesh(1, square(7, 0.6, &[p(-0.9, 0.3, 0.0)]));
        r.set_mesh(2, square(3, 0.3, &[p(-1.4, 0.8, 0.4)]));
        r.set_mesh(3, square(9, 0.5, &[p(-0.2, 0.1, -0.5)]));
        r.set_mesh(
            4,
            square(
                11,
                0.35,
                &[p(0.9, 0.7, 0.0), p(1.2, 0.5, 0.3), p(1.5, 0.9, 0.5)],
            ),
        );
        r.set_mesh(5, square(12, 0.25, &[p(0.7, -0.7, 0.0)]));
        r.set_mesh(6, square(13, 0.25, &[p(1.2, -0.7, 0.0)]));
        let marks = [
            whole(7, SELECTED, 0),
            whole(9, HOVERED, 0),
            place(11, 0, 3, SELECTED),
            place(11, 1, 3, HOVERED),
            whole(12, SELECTED, 77),
            whole(13, SELECTED, 77),
        ];
        let others = [HiddenPlace {
            object: 11,
            place: 2,
            of: 3,
        }];
        r.set_outline(&marks);

        let proj = Mat4::perspective_rh_gl(45.0f32.to_radians(), W as f32 / H as f32, 0.05, 50.0);
        let looks = [
            (ViewMode::Solid, 0),
            (ViewMode::Material, 0),
            (ViewMode::Wireframe, 0),
            (ViewMode::Wireframe, FLAG_XRAY),
            (ViewMode::Rendered, 0),
        ];
        let flags = r.raster_opts.flags;
        for (mode, more) in looks {
            r.set_view_mode(mode);
            r.raster_opts.flags = flags | more;
            for (k, eye) in [p(0.0, 0.2, 3.5), p(0.8, -0.1, 3.2)]
                .into_iter()
                .enumerate()
            {
                let what = format!("{mode:?} {more} camera {k}");
                let view = Mat4::look_at_rh(eye, p(0.1, 0.1, 0.0), Vec3::Y);
                let picture = |r: &mut RtRenderer| {
                    r.render_interactive(W, H, view, proj, false, false, false)
                };
                if let Err(e) = picture(&mut r) {
                    assert!(mode == ViewMode::Rendered, "{what}: {e}");
                    eprintln!("no ray tracing ({e}): the outline over Rendered is skipped");
                    return;
                }
                let Some(OutlineOut::Host(at)) = r.outline_out() else {
                    panic!("{what}: no mask on the processor")
                };
                let new = unsafe { std::slice::from_raw_parts(at, (W * H * 2) as usize) }.to_vec();

                assert!(r.pick_prepare(W, H, view, proj).unwrap());
                let shown = picked(&mut r);
                assert!(r
                    .pick_prepare_hiding(W, H, view, proj, &[3], &others)
                    .unwrap());
                let alone = picked(&mut r);
                let old = old_mask(&alone, &shown, &marks).expect("something flagged shows");
                let off = |i: &usize| new[i * 2..i * 2 + 2] != old[i * 2..i * 2 + 2];
                let wrong: Vec<usize> = (0..(W * H) as usize).filter(off).collect();
                if mode == ViewMode::Rendered {
                    // (its depth is a ray's within the pixel, not the pixel's middle: where one item stands before
                    // another the seam may lie a pixel off; the items' own areas and hashes may not)
                    for &i in &wrong {
                        assert_eq!(
                            (new[i * 2] & 3, new[i * 2 + 1]),
                            (old[i * 2] & 3, old[i * 2 + 1]),
                            "{what}: pixel {i}"
                        );
                        let (x, y) = (i as u32 % W, i as u32 / W);
                        let id = |x: u32, y: u32| {
                            (
                                shown[((y * W + x) * 4) as usize],
                                shown[((y * W + x) * 4 + 1) as usize],
                            )
                        };
                        let seam = (y.saturating_sub(2)..(y + 3).min(H)).any(|b| {
                            (x.saturating_sub(2)..(x + 3).min(W)).any(|a| id(a, b) != id(x, y))
                        });
                        assert!(
                            seam,
                            "{what}: pixel {x}, {y} is hidden in one mask only, and by no edge"
                        );
                    }
                } else {
                    assert!(
                        wrong.is_empty(),
                        "{what}: {} pixels differ, the first {:?}",
                        wrong.len(),
                        wrong.first()
                    );
                }

                // the same picture again (the second settles what the picks above changed): the mask stands
                picture(&mut r).unwrap();
                let before = r.outlines_drawn();
                picture(&mut r).unwrap();
                assert_eq!(
                    r.outlines_drawn(),
                    before,
                    "{what}: drawn again for nothing"
                );
                assert!(
                    r.outline_out().is_some(),
                    "{what}: the mask that stands goes with the picture"
                );
            }
        }
        // nothing picked, no mask
        r.set_view_mode(ViewMode::Solid);
        r.set_outline(&[]);
        let view = Mat4::look_at_rh(p(0.0, 0.2, 3.5), Vec3::ZERO, Vec3::Y);
        r.render_interactive(W, H, view, proj, false, false, false)
            .unwrap();
        assert!(r.outline_out().is_none());
    }
}
