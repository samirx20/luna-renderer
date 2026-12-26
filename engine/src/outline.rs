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
use crate::pipeline_cache::{code_hash, KernelFiles};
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

/// The pipelines' files in the driver cache folder: `[strands + 2 * xray]`.
const NAMES: [&str; 4] = ["outline_mesh", "outline_strands", "outline_mesh_xray", "outline_strands_xray"];

/// The hash of what pipeline `key` is compiled from.
pub fn code(key: &str) -> Option<u64> {
    let i = NAMES.iter().position(|n| *n == key)?;
    let vs = if i % 2 == 1 { RIBBON_VS } else { VS };
    Some(code_hash(crate::raster_pipes::LAID_OUT, &[vs.spv, FS.spv]))
}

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

/// The hash byte of everything drawn as strands: hair and fur have the outer line, never a seam. Between a coat and the
/// skin under it, or its two layers, items meet at nearly every pixel: a furry character picked whole was filled with blue.
pub const STRANDS_HASH: u32 = 255;

/// An object id's hash byte: Knuth's multiplicative hash's top byte, 0 lifted to 1 (0 means "no item"), 255 the strands'.
pub fn mask_hash(id: u32) -> u32 {
    (id.wrapping_mul(2_654_435_761) >> 24).clamp(1, STRANDS_HASH - 1)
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
            let hash = if d.kind == DrawKind::Ribbon {
                STRANDS_HASH
            } else if first.hash == 0 {
                mask_hash(id)
            } else {
                (first.hash & 0xFF).clamp(1, STRANDS_HASH - 1)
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
    /// Two, used in turn: the frame before may still read the one it drew the mask with.
    sets: [vk::DescriptorSet; 2],
    turn: usize,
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
            sets: [vk::DescriptorSet::null(); 2],
            turn: 0,
            layout: vk::PipelineLayout::null(),
            pipes: [vk::Pipeline::null(); 4],
            target: None,
            sizes: TwoSizes::default(),
            host: None,
            drawn: None,
            copied: false,
            job: None,
            said: false,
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
            descriptor_count: 4,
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
                    .max_sets(2)
                    .pool_sizes(&sizes),
                None,
            )?;
            let two = [self.set_layout; 2];
            let sets = d.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.pool)
                    .set_layouts(&two),
            )?;
            self.sets = [sets[0], sets[1]];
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
        let key = NAMES[i];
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

    /// Those a first click on a mesh and on hair draw with, made with the view (RtRenderer::prepare_raster) and not at the
    /// click (the hair's took 183 ms there).
    pub fn ahead(&mut self) -> Result<(), String> {
        self.pipe(false, false)?;
        self.pipe(true, false)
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
        // A shared image is handed out in GENERAL at the end of every submission from its first on: so this is the very next
        // one, queued ahead of the frame that draws the mask, and nobody waits for it.
        let made = match bad {
            Some(e) => Err(e),
            None => ctx.submit_ahead(None, |cmd| {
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
        let _ = ctx.wait_in_flight();
        unsafe {
            self.device.destroy_framebuffer(t.framebuffer, None);
            self.device.destroy_image_view(t.depth.2, None);
            self.device.destroy_image(t.depth.0, None);
            self.device.free_memory(t.depth.1, None);
        }
        t.mask.destroy(ctx);
    }

    /// The view's own size (None: no second size is kept).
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
            let _ = ctx.wait_in_flight();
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

    /// Makes ready what `record` draws in the frame about to be recorded; one frame before it may still be drawn.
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
                    .dst_set(self.sets[self.turn])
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
                ctx.wait_in_flight()?;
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
            &[scene, self.sets[self.turn]],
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
            self.turn ^= usize::from(job.redraw);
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
