//! Hair on skin that moves: the strands are sent once, at rest, and a pose sends what the skin does (`Ride`: a turn and a
//! place for each skin point the roots stand between, 48 bytes each). The card lays the strands on it, in gCvSegments
//! itself (shaders/strand_ride.slang), and makes the boxes any strands' BLAS is built from. A coat of two million segments
//! took 157 MB a picture; its skin's 30,000 points take 1.4. On a mesh this card bends itself (deform_gpu.rs) not even
//! those are sent: groom_frames.rs works the turns out from its points, in the command buffer that bent them, once for all
//! the coats that lie on it: they share one table of its places (`Table`).
//!
//! The strands at rest are kept by the card too, their rows copied out of gCvSegments before the first pose: the processor has them
//! no more by then (strand_rows.rs `Groom`), and they are put back when the ride ends.
//!
//! Standard: Blender 5's curves and Unreal's Groom deform the strands on the card from their guides or the skin's root
//! triangles; the rest strands stay there.
//!
//! What the strands ride on is on the card alone too: read once on its way there. Tubes, for a GPU without ray tracing or
//! strands that glow, are made of `posed`, the same said for the processor, from what the card gives back (`lists`); while
//! the view moves, a glowing coat's are laid over it by the card (`record_tubes`).

use std::collections::{HashMap, HashSet};
use std::ffi::CString;

use ash::vk;

use crate::curves::GpuCurveSegment;
use crate::deform_gpu::barrier;
use crate::groom_frames::{GroomFrames, OnSkin, RideSkin};
use crate::mem::GpuBuffer;
use crate::strand_rows::{Facts, Row};
use crate::vk_ctx::VkContext;

/// Where the strands' roots stand on the skin, the same for every pose, as the host sends it.
#[derive(Clone, Copy, Debug)]
pub struct RideLists<'a> {
    /// Each strand's three skin points and their weights.
    pub of: &'a [[u32; 3]],
    pub by: &'a [[f32; 3]],
    /// Each skin point at rest.
    pub rest: &'a [[f32; 3]],
}

impl RideLists<'_> {
    /// Whether every strand's skin points are there.
    pub fn sound(&self) -> bool {
        let n = self.rest.len();
        n > 0 && self.of.len() == self.by.len() && self.of.iter().flatten().all(|&u| (u as usize) < n)
    }
}

/// `RideLists` read back from the card (`StrandRider::lists`), with what the turns are worked out from on a rig.
pub struct RideBack {
    of: Vec<[u32; 3]>,
    by: Vec<[f32; 3]>,
    rest: Vec<[f32; 3]>,
    pub skin: Option<RideSkin>,
}

impl RideBack {
    pub fn lists(&self) -> RideLists<'_> {
        RideLists { of: &self.of, by: &self.by, rest: &self.rest }
    }
}

/// What names a `RideLists`: the host's number for it (the same number, the same lists), its strands and skin points.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RideBind {
    pub key: u64,
    pub strands: u32,
    pub places: u32,
}

/// The rig (deform_gpu.rs) strands lie on, and the host's number for the table of its places (groom_frames.rs RideSkin).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OnRig {
    pub rig: u64,
    pub skin: u64,
}

/// One pose: each skin point's turn from rest (its rows) and its place, as [row, coordinate] x 3.
#[derive(Debug)]
pub struct Ride {
    pub bind: RideBind,
    pub turns: Vec<[f32; 12]>,
    /// The rig whose points say the turns, every time it is posed; `turns` is empty then.
    pub on: Option<OnRig>,
    /// The strands' box in this pose, in their own space (min, max).
    pub bounds: [f32; 6],
}

impl Ride {
    /// Whether each of its skin points is told where it is.
    pub fn sound(&self) -> bool {
        self.bind.places > 0 && self.turns.len() == if self.on.is_some() { 0 } else { self.bind.places as usize }
    }

    pub fn rig(&self) -> Option<u64> {
        self.on.map(|o| o.rig)
    }

    /// What a pose sends to the card.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(&self.turns[..])
    }

    /// The table the strands of `mesh` read.
    fn table(&self, mesh: u64) -> TableOf {
        self.on.map_or(TableOf::Mesh(mesh, self.bind.key), TableOf::Rig)
    }
}

/// Whose turns a table holds: those of a rig's places, for every coat on it, or those the host sends for one mesh's strands
/// (with the number of what they ride on).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum TableOf {
    Rig(OnRig),
    Mesh(u64, u64),
}

type V3 = glam::Vec3;

/// A strand's move: its turn's rows, about `from`, to `to`.
pub fn strand_turn(on: &RideLists, turns: &[[f32; 12]], strand: usize) -> ([V3; 3], V3, V3) {
    let (mut row0, mut row1, mut from, mut to) = (V3::ZERO, V3::ZERO, V3::ZERO, V3::ZERO);
    for c in 0..3 {
        let (u, w) = (on.of[strand][c] as usize, on.by[strand][c]);
        let t = &turns[u];
        row0 += w * V3::new(t[0], t[1], t[2]);
        row1 += w * V3::new(t[4], t[5], t[6]);
        to += w * V3::new(t[3], t[7], t[11]);
        from += w * V3::from_array(on.rest[u]);
    }
    let unit = |v: V3, other: V3| if v.length() > 1e-20 { v / v.length() } else { other };
    let row0 = unit(row0, V3::X);
    let row1 = unit(row1 - row1.dot(row0) * row0, V3::Y);
    ([row0, row1, row0.cross(row1)], from, to)
}

/// The strands `rest`, standing `on` skin that has turned by `turns`.
pub fn posed(rest: &[GpuCurveSegment], on: &RideLists, turns: &[[f32; 12]]) -> Vec<GpuCurveSegment> {
    let mut held = (usize::MAX, ([V3::X, V3::Y, V3::Z], V3::ZERO, V3::ZERO));
    rest.iter()
        .map(|s| {
            let strand = (s.basis_strand >> 2) as usize;
            if held.0 != strand {
                held = (strand, strand_turn(on, turns, strand));
            }
            let (rows, from, to) = held.1;
            let mut now = *s;
            for p in &mut now.p {
                let v = V3::new(p[0], p[1], p[2]) - from;
                (p[0], p[1], p[2]) = (to.x + rows[0].dot(v), to.y + rows[1].dot(v), to.z + rows[2].dot(v));
            }
            now
        })
        .collect()
}

const KERNELS: [(&str, &[u8]); 4] = [
    ("csStrandRide", include_bytes!(concat!(env!("OUT_DIR"), "/strand_ride.spv")) as &[u8]),
    ("csStrandBoxes", include_bytes!(concat!(env!("OUT_DIR"), "/strand_boxes.spv")) as &[u8]),
    ("csStrandRest", include_bytes!(concat!(env!("OUT_DIR"), "/strand_rest.spv")) as &[u8]),
    ("csStrandTubes", include_bytes!(concat!(env!("OUT_DIR"), "/strand_tubes.spv")) as &[u8]),
];
const RIDE: usize = 0;
const BOXES: usize = 1;
const REST: usize = 2;
const TUBES: usize = 3;
const BINDINGS: u32 = 8;
const GROUP: u32 = 256;
/// Strands, segments or rows one dispatch covers: the groups every device takes (maxComputeWorkGroupCount is at least 65535).
const RUN: u32 = 65535 * GROUP;
/// csStrandRest's `more`: the rows are put back, not kept.
const PUT_BACK: u32 = 1;

/// Where a groom lies in gCvSegments (strand_rows.rs): its first row, its segments, what a pose goes through one by one
/// (`Facts::lays`) and the rows it writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct At {
    pub base: u32,
    pub segs: u32,
    pub lays: u32,
    pub rows: u32,
}

impl At {
    pub fn new(base: u32, f: &Facts) -> Self {
        At { base, segs: f.segs, lays: f.lays, rows: f.laid.1 }
    }

    /// For its boxes alone, `boxes` of them.
    pub fn boxes(base: u32, boxes: u32) -> Self {
        At { base, segs: boxes, lays: 0, rows: 0 }
    }
}

/// gCvSegments in a groom's set: written a word at a time, and read by the row.
fn named(segments: vk::Buffer) -> [(u32, vk::Buffer); 2] {
    [(0, segments), (7, segments)]
}

/// The dispatches over `count` strands, segments or rows: the first of each, and its groups.
fn runs(count: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..count).step_by(RUN as usize).map(move |first| (first, (count - first).min(RUN).div_ceil(GROUP)))
}

/// A buffer the kernels read, and `lists` reads back.
fn listed(ctx: &VkContext, bytes: &[u8]) -> Result<GpuBuffer, String> {
    GpuBuffer::new_device_from_bytes(ctx, bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC, false)
}

/// Where a mesh's strands stand, on the card.
struct Bound {
    bind: RideBind,
    strands: GpuBuffer,
    on: TableOf,
}

/// The places of a skin strands stand between, on the card: where each is at rest, and its turn now.
struct Table {
    count: u32,
    places: GpuBuffer,
    /// The pose, 12 floats a skin point (gTurn): copied from what the host sent (`lay`), or written by csGroomFrames where
    /// `skin` is there. Both behind the pictures that read the last one.
    turns: GpuBuffer,
    skin: Option<OnSkin>,
    /// The rig's points `skin`'s set names; None: to be named again.
    named: Option<vk::Buffer>,
}

impl Table {
    fn new(ctx: &VkContext, frames: &GroomFrames, rest: &[[f32; 3]], skin: Option<&RideSkin>) -> Result<Self, String> {
        let places = listed(ctx, bytemuck::cast_slice(rest))?;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let turns = match GpuBuffer::new(ctx, rest.len() as u64 * 48, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false) {
            Ok(t) => t,
            Err(e) => {
                places.destroy(ctx);
                return Err(e);
            }
        };
        let mut me = Table { count: rest.len() as u32, places, turns, skin: None, named: None };
        match skin.map(|s| frames.send(ctx, s)).transpose() {
            Ok(skin) => {
                me.skin = skin;
                Ok(me)
            }
            Err(e) => {
                me.destroy(ctx);
                Err(e)
            }
        }
    }

    fn bytes(&self) -> u64 {
        self.places.size + self.turns.size + self.skin.as_ref().map_or(0, OnSkin::bytes)
    }

    fn destroy(self, ctx: &VkContext) {
        self.places.destroy(ctx);
        self.turns.destroy(ctx);
        if let Some(s) = self.skin {
            s.destroy(ctx);
        }
    }
}

/// A groom on the card: its strands at rest.
struct OnCard {
    /// The strands these are the rest of (scene_geometry.rs `Stamp::curves`).
    stamp: u64,
    /// Those of its points (`Facts::laid`), as they were sent.
    rows: u32,
    rest: GpuBuffer,
    /// The segments and the rig's points its sets name (`ready`; no points: the host sends its turns); None: to be named
    /// again.
    named: Option<(vk::Buffer, Option<vk::Buffer>)>,
    /// What its BLAS is refitted from, once it has been (`ready_boxes`).
    boxes: Option<GpuBuffer>,
    /// The segments and the scene's vertices its set names for its tubes (`ready_tubes`); None: to be named again.
    tubes: Option<(vk::Buffer, vk::Buffer)>,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

impl OnCard {
    fn bytes(&self) -> u64 {
        self.rest.size + self.boxes.as_ref().map_or(0, |b| b.size)
    }

    fn destroy(self, ctx: &VkContext) {
        self.rest.destroy(ctx);
        if let Some(b) = self.boxes {
            b.destroy(ctx);
        }
        unsafe { ctx.device.destroy_descriptor_pool(self.pool, None) };
    }
}

pub struct StrandRider {
    dsl: vk::DescriptorSetLayout,
    /// csStrandBoxes' own set: a groom needs no rest to have boxes
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipes: [vk::Pipeline; KERNELS.len()],
    /// (Some, once made)
    frames: Option<GroomFrames>,
    held: HashMap<u64, OnCard>,
    /// By mesh, whether its strands lie on the card yet or not
    bounds: HashMap<u64, Bound>,
    tables: HashMap<TableOf, Table>,
    /// Host memory the poses are sent in, each with the last submission that may read it: used again once it is done.
    sent: Vec<(u64, GpuBuffer)>,
    /// Pictures since the host last sent a pose.
    quiet: u32,
}

/// What poses are sent in goes after this many pictures without one.
const SPARE: u32 = 120;
/// It is in whole pieces this large.
const PIECE: u64 = 64 << 10;

/// A set of `BINDINGS` storage buffers at most, and the pool it is alone in.
pub(crate) fn one_set(ctx: &VkContext, dsl: vk::DescriptorSetLayout) -> Result<(vk::DescriptorPool, vk::DescriptorSet), String> {
    let said = |e: vk::Result| format!("strand ride: {e}");
    let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(BINDINGS)];
    let layouts = [dsl];
    unsafe {
        let pool = ctx
            .device
            .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None)
            .map_err(said)?;
        let ask = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts);
        match ctx.device.allocate_descriptor_sets(&ask) {
            Ok(s) => Ok((pool, s[0])),
            Err(e) => {
                ctx.device.destroy_descriptor_pool(pool, None);
                Err(said(e))
            }
        }
    }
}

pub(crate) fn bind(ctx: &VkContext, set: vk::DescriptorSet, bufs: &[(u32, vk::Buffer)]) {
    let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
        bufs.iter().map(|b| [vk::DescriptorBufferInfo::default().buffer(b.1).range(vk::WHOLE_SIZE)]).collect();
    let writes: Vec<vk::WriteDescriptorSet> = bufs
        .iter()
        .zip(&infos)
        .map(|(b, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(b.0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(info)
        })
        .collect();
    unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
}

pub(crate) fn pipeline(ctx: &VkContext, layout: vk::PipelineLayout, entry: &str, spv: &[u8]) -> Result<vk::Pipeline, String> {
    let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let module = unsafe { ctx.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
        .map_err(|e| format!("{entry}: {e}"))?;
    let name = CString::new(entry).map_err(|e| e.to_string())?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(&name);
    let made = unsafe {
        ctx.device.create_compute_pipelines(ctx.pipeline_cache, &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
    };
    unsafe { ctx.device.destroy_shader_module(module, None) };
    made.map(|p| p[0]).map_err(|(_, e)| format!("{entry}: {e}"))
}

/// A BLAS's boxes, 24 bytes a segment.
fn boxes_buffer(ctx: &VkContext, size: u64) -> Result<GpuBuffer, String> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    GpuBuffer::new(ctx, size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, true)
}

impl StrandRider {
    /// Bytes the coats' rests and poses take on the card.
    pub fn held_bytes(&self) -> u64 {
        self.held.values().map(OnCard::bytes).sum::<u64>()
            + self.bounds.values().map(|b| b.strands.size).sum::<u64>()
            + self.tables.values().map(Table::bytes).sum::<u64>()
            + self.sent.iter().map(|s| s.1.size).sum::<u64>()
    }

    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..BINDINGS)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let d = &ctx.device;
        let mut me = StrandRider {
            dsl: vk::DescriptorSetLayout::null(),
            pool: vk::DescriptorPool::null(),
            set: vk::DescriptorSet::null(),
            layout: vk::PipelineLayout::null(),
            pipes: [vk::Pipeline::null(); KERNELS.len()],
            frames: None,
            held: Default::default(),
            bounds: Default::default(),
            tables: Default::default(),
            sent: Vec::new(),
            quiet: 0,
        };
        let made = (|| -> Result<(), String> {
            let said = |e: vk::Result| format!("strand ride: {e}");
            unsafe {
                me.dsl = d
                    .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                    .map_err(said)?;
                (me.pool, me.set) = one_set(ctx, me.dsl)?;
                let layouts = [me.dsl];
                let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(16)];
                me.layout = d
                    .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&push), None)
                    .map_err(said)?;
            }
            for (pipe, (entry, spv)) in me.pipes.iter_mut().zip(KERNELS) {
                *pipe = pipeline(ctx, me.layout, entry, spv)?;
            }
            me.frames = Some(GroomFrames::new(ctx)?);
            Ok(())
        })();
        match made {
            Ok(()) => Ok(me),
            Err(e) => {
                me.destroy(ctx);
                Err(e)
            }
        }
    }

    /// (A null handle is nothing to destroy.)
    pub fn destroy(mut self, ctx: &VkContext) {
        self.held.drain().for_each(|(_, h)| h.destroy(ctx));
        self.bounds.drain().for_each(|(_, b)| b.strands.destroy(ctx));
        self.tables.drain().for_each(|(_, t)| t.destroy(ctx));
        self.sent.drain(..).for_each(|(_, b)| b.destroy(ctx));
        if let Some(f) = self.frames.take() {
            f.destroy(ctx);
        }
        unsafe {
            for p in self.pipes {
                ctx.device.destroy_pipeline(p, None);
            }
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_pool(self.pool, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
        }
    }

    /// The grooms `keep` says no to are gone, or lie as they were sent; those `rides` says no to ride nothing. The caller has
    /// waited for whatever reads them.
    pub fn retain(&mut self, ctx: &VkContext, keep: impl Fn(u64) -> bool, rides: impl Fn(u64) -> bool) {
        let gone: Vec<u64> = self.held.keys().copied().filter(|&id| !keep(id)).collect();
        gone.iter().filter_map(|id| self.held.remove(id)).for_each(|h| h.destroy(ctx));
        let off: Vec<u64> = self.bounds.keys().copied().filter(|&id| !rides(id)).collect();
        off.iter().filter_map(|id| self.bounds.remove(id)).for_each(|b| b.strands.destroy(ctx));
        self.drop_tables(ctx);
    }

    /// The tables no strands read go.
    fn drop_tables(&mut self, ctx: &VkContext) {
        let read: HashSet<TableOf> = self.bounds.values().map(|b| b.on).collect();
        let idle: Vec<TableOf> = self.tables.keys().copied().filter(|t| !read.contains(t)).collect();
        idle.iter().filter_map(|t| self.tables.remove(t)).for_each(|t| t.destroy(ctx));
    }

    /// Whether the table of a rig's places is here: the host need not send it for another coat.
    pub fn holds_skin(&self, on: OnRig, places: u32) -> bool {
        self.tables.get(&TableOf::Rig(on)).is_some_and(|t| t.count == places)
    }

    /// Whether what the strands of `id` ride on in `r` is here: a pose alone need be sent.
    pub fn holds(&self, id: u64, r: &Ride) -> bool {
        let on = r.table(id);
        self.bounds.get(&id).is_some_and(|b| b.bind == r.bind && b.on == on) && self.tables.get(&on).is_some_and(|t| t.count == r.bind.places)
    }

    /// What the strands of `id` ride on in `r` is `lists`, brought to the card now: nobody holds them here after. `skin`: what
    /// the turns are worked out from, on a rig whose table is not here. `idle`: until no command buffer that names a
    /// groom's buffers runs. Err: they ride on what they did.
    pub fn take(
        &mut self,
        ctx: &VkContext,
        id: u64,
        r: &Ride,
        lists: &RideLists,
        skin: Option<&RideSkin>,
        idle: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let bind = r.bind;
        let said = lists.of.len() == bind.strands as usize && lists.rest.len() == bind.places as usize && lists.sound();
        if !said || skin.is_some_and(|s| s.places() != lists.rest.len()) {
            return Err("strand ride: strands on skin that is not there".into());
        }
        let on = r.table(id);
        let new = match self.tables.get(&on) {
            Some(t) if t.count == bind.places => None,
            _ if r.on.is_some() && skin.is_none() => return Err("strand ride: no skin under it".into()),
            _ => Some(Table::new(ctx, self.frames.as_ref().ok_or("strand ride: no kernel")?, lists.rest, skin)?),
        };
        let rows: Vec<[u32; 6]> =
            lists.of.iter().zip(lists.by).map(|(u, w)| [u[0], u[1], u[2], w[0].to_bits(), w[1].to_bits(), w[2].to_bits()]).collect();
        let strands = match listed(ctx, bytemuck::cast_slice(&rows)) {
            Ok(s) => s,
            Err(e) => {
                if let Some(t) = new {
                    t.destroy(ctx);
                }
                return Err(e);
            }
        };
        let other = self.bounds.contains_key(&id) || (new.is_some() && self.tables.contains_key(&on));
        if let Err(e) = if other { idle() } else { Ok(()) } {
            strands.destroy(ctx);
            if let Some(t) = new {
                t.destroy(ctx);
            }
            return Err(e);
        }
        if let Some(was) = self.bounds.insert(id, Bound { bind, strands, on }) {
            was.strands.destroy(ctx);
        }
        if let Some(was) = new.and_then(|t| self.tables.insert(on, t)) {
            was.destroy(ctx);
            self.unname(None);
        }
        self.unname(Some(id));
        // (only what this mesh rode on before can have become of no use, and that was waited for)
        if other {
            self.drop_tables(ctx);
        }
        Ok(())
    }

    /// What the strands of `id` ride on, for the processor.
    pub fn lists(&self, ctx: &VkContext, id: u64) -> Result<RideBack, String> {
        let b = self.bounds.get(&id).ok_or("strand ride: nothing to ride on")?;
        let t = self.tables.get(&b.on).ok_or("strand ride: nothing to ride on")?;
        let rows: Vec<[u32; 6]> = b.strands.read(ctx, 0, b.bind.strands as usize)?;
        Ok(RideBack {
            of: rows.iter().map(|r| [r[0], r[1], r[2]]).collect(),
            by: rows.iter().map(|r| [r[3], r[4], r[5]].map(f32::from_bits)).collect(),
            rest: t.places.read(ctx, 0, t.count as usize)?,
            skin: t.skin.as_ref().map(|s| s.read(ctx)).transpose()?,
        })
    }

    /// Kernel `k` over `count` of the groom whose first row is `base`, and the barrier that lets anything read or write what it wrote.
    fn dispatch(&self, ctx: &VkContext, cmd: vk::CommandBuffer, k: usize, set: vk::DescriptorSet, base: u32, count: u32, more: u32) {
        let d = &ctx.device;
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipes[k]);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            for (first, groups) in runs(count) {
                let push = [base, count, first, more];
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                d.cmd_dispatch(cmd, groups, 1, 1);
            }
            let after = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            d.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&after));
        }
    }

    /// Whether the rest of these strands of `id` is kept here.
    pub fn keeps(&self, id: u64, stamp: u64) -> bool {
        self.held.get(&id).is_some_and(|h| h.stamp == stamp)
    }

    /// Keeps the strands of `id` as they lie in `segments` now, which must be at rest, unless these are kept already.
    /// On a full card they are kept in system memory the card reads.
    fn keep(&mut self, ctx: &VkContext, segments: vk::Buffer, at: At, id: u64, stamp: u64) -> Result<(), String> {
        if self.keeps(id, stamp) {
            return Ok(());
        }
        if let Some(old) = self.held.remove(&id) {
            old.destroy(ctx);
        }
        let bytes = at.rows as u64 * std::mem::size_of::<Row>() as u64;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
        let rest = if ctx.vram_free_headroom() > bytes {
            GpuBuffer::new(ctx, bytes, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)
                .or_else(|_| GpuBuffer::new_host(ctx, bytes, usage, false))?
        } else {
            GpuBuffer::new_host(ctx, bytes, usage, false)?
        };
        let (pool, set) = match one_set(ctx, self.dsl) {
            Ok(s) => s,
            Err(e) => {
                rest.destroy(ctx);
                return Err(e);
            }
        };
        let h = OnCard { stamp, rows: at.rows, rest, named: None, boxes: None, tubes: None, pool, set };
        bind(ctx, set, &named(segments));
        bind(ctx, set, &[(1, h.rest.buffer)]);
        match ctx.submit_one_shot(|cmd| self.dispatch(ctx, cmd, REST, set, at.base, at.rows, 0)) {
            Ok(()) => {
                self.held.insert(id, h);
                Ok(())
            }
            Err(e) => {
                h.destroy(ctx);
                Err(e)
            }
        }
    }

    /// The strands' rest brought to the card, and it and what they ride on named in the groom's set. The table they read.
    fn bring(&mut self, ctx: &VkContext, segments: vk::Buffer, at: At, id: u64, stamp: u64, r: &Ride) -> Result<TableOf, String> {
        if !self.holds(id, r) {
            return Err("strand ride: nothing to ride on".into());
        }
        self.keep(ctx, segments, at, id, stamp)?;
        let on = r.table(id);
        let (b, t) = (&self.bounds[&id], &self.tables[&on]);
        let h = self.held.get_mut(&id).ok_or("strand ride: nothing held")?;
        h.named = None;
        bind(ctx, h.set, &named(segments));
        bind(ctx, h.set, &[(1, h.rest.buffer), (2, b.strands.buffer), (3, t.places.buffer), (4, t.turns.buffer)]);
        Ok(on)
    }

    /// All it takes to lay the strands of `id` (of stamp `stamp`, at `at` in `segments`) as `r` says, but the pose: their
    /// rest, the first time, and the names. What they ride on is there (`take`). `points`: the rig's, for strands on one
    /// (`record`); None: the host sends the turns (`lay`). A pose changes nothing of it, so nothing is waited for but the
    /// first time (`idle`: until no command buffer that names the groom's buffers runs). Err: they lie where they lay.
    #[allow(clippy::too_many_arguments)]
    pub fn ready(
        &mut self,
        ctx: &VkContext,
        segments: vk::Buffer,
        at: At,
        id: u64,
        stamp: u64,
        r: &Ride,
        points: Option<vk::Buffer>,
        idle: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let on = r.table(id);
        let names = Some((segments, points));
        let table = self.tables.get(&on).is_some_and(|t| points.is_none() || t.named == points);
        if table && self.holds(id, r) && self.held.get(&id).is_some_and(|h| h.stamp == stamp && h.named == names) {
            return Ok(());
        }
        idle()?;
        self.bring(ctx, segments, at, id, stamp, r)?;
        let t = self.tables.get_mut(&on).ok_or("strand ride: nothing to ride on")?;
        if let Some(p) = points.filter(|_| t.named != points) {
            t.skin.as_ref().ok_or("strand ride: no skin under it")?.name(ctx, p, t.turns.buffer);
            t.named = points;
        }
        let h = self.held.get_mut(&id).ok_or("strand ride: nothing held")?;
        h.named = names;
        Ok(())
    }

    /// Mapped memory of `bytes` nothing queued reads: that of a pose before, or new.
    fn room(&mut self, ctx: &VkContext, bytes: u64) -> Result<GpuBuffer, String> {
        ctx.reclaim_uploads(false);
        let oldest = ctx.oldest_upload().unwrap_or(u64::MAX);
        if let Some(i) = self.sent.iter().position(|(by, b)| *by < oldest && b.size >= bytes) {
            return Ok(self.sent.swap_remove(i).1);
        }
        // (one too small makes way for it)
        if let Some(i) = self.sent.iter().position(|(by, _)| *by < oldest) {
            self.sent.swap_remove(i).1.destroy(ctx);
        }
        let plain = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let b = GpuBuffer::new(ctx, bytes.max(1).next_multiple_of(PIECE), vk::BufferUsageFlags::TRANSFER_SRC, plain, false)?;
        if b.mapped.is_null() {
            b.destroy(ctx);
            return Err("strand ride: memory that isn't mapped".into());
        }
        Ok(b)
    }

    /// Once a picture: with no pose sent for long, what they were sent in goes.
    pub fn tidy(&mut self, ctx: &VkContext) {
        self.quiet = self.quiet.saturating_add(1);
        if self.quiet <= SPARE || self.sent.is_empty() {
            return;
        }
        ctx.reclaim_uploads(false);
        let oldest = ctx.oldest_upload().unwrap_or(u64::MAX);
        let (read, still): (Vec<_>, Vec<_>) = self.sent.drain(..).partition(|s| s.0 < oldest);
        self.sent = still;
        read.into_iter().for_each(|(_, b)| b.destroy(ctx));
    }

    /// The strands of each of `coats` laid as the turns the host sent say, after `ready`: queued ahead of the frame, behind
    /// the ones that read where they lay, and waited for by nobody.
    pub fn lay(&mut self, ctx: &VkContext, coats: &[(u64, At, &Ride)]) -> Result<(), String> {
        self.quiet = 0;
        let from = self.room(ctx, coats.iter().map(|c| c.2.bytes() as u64).sum())?;
        let mut copies: Vec<(vk::Buffer, vk::BufferCopy)> = Vec::with_capacity(coats.len());
        let mut end = 0usize;
        for (id, _, r) in coats {
            let bytes: &[u8] = bytemuck::cast_slice(&r.turns);
            let Some(t) = self.tables.get(&r.table(*id)).filter(|t| !bytes.is_empty() && bytes.len() as u64 <= t.turns.size) else { continue };
            from.write_mapped_at(end, bytes);
            copies.push((t.turns.buffer, vk::BufferCopy { src_offset: end as u64, dst_offset: 0, size: bytes.len() as u64 }));
            end += bytes.len();
        }
        let at: Vec<(u64, At)> = coats.iter().map(|c| (c.0, c.1)).collect();
        let queued = ctx.submit_ahead(None, |cmd| {
            barrier(ctx, cmd);
            for (to, part) in &copies {
                unsafe { ctx.device.cmd_copy_buffer(cmd, from.buffer, *to, &[*part]) };
            }
            barrier(ctx, cmd);
            self.record(ctx, cmd, &at);
        });
        // (after a failure nothing was queued that reads it: free again all the same, once what is queued is done)
        self.sent.push((ctx.last_upload(), from));
        queued
    }

    /// The groom's sets, and its table's, are named again before it is laid (None: every groom's): a buffer they name went.
    pub fn unname(&mut self, id: Option<u64>) {
        self.held.iter_mut().filter(|(k, _)| id.map_or(true, |id| id == **k)).for_each(|(_, h)| (h.named, h.tubes) = (None, None));
        let of = id.map(|id| self.bounds.get(&id).map(|b| b.on));
        self.tables.iter_mut().filter(|(k, _)| of.map_or(true, |of| of == Some(**k))).for_each(|(_, t)| t.named = None);
    }

    /// Lays the strands of each of `coats` in `cmd`, after `ready`, as `gTurn` says; those on a rig as its points say: the turns of a skin are worked out once, however many coats lie on it.
    pub fn record(&self, ctx: &VkContext, cmd: vk::CommandBuffer, coats: &[(u64, At)]) {
        let of: Vec<(vk::DescriptorSet, At, TableOf)> =
            coats.iter().filter_map(|&(id, at)| Some((self.held.get(&id)?.set, at, self.bounds.get(&id)?.on))).collect();
        let mut turned = HashSet::new();
        for (.., on) in &of {
            if !turned.insert(*on) {
                continue;
            }
            if let (Some(f), Some(skin)) = (&self.frames, self.tables.get(on).and_then(|t| t.skin.as_ref())) {
                f.record(ctx, cmd, skin);
            }
        }
        for (set, at, _) in of {
            self.dispatch(ctx, cmd, RIDE, set, at.base, at.lays, 0);
        }
    }

    /// The groom's own buffer of boxes (`record_boxes`), kept from one refit of its BLAS to the next: its address.
    /// `idle` as `ready`'s.
    pub fn ready_boxes(&mut self, ctx: &VkContext, at: At, id: u64, idle: impl FnOnce() -> Result<(), String>) -> Result<vk::DeviceAddress, String> {
        let h = self.held.get_mut(&id).ok_or("strand ride: nothing held")?;
        let size = at.segs as u64 * 24;
        if let Some(b) = h.boxes.as_ref().filter(|b| b.size >= size) {
            return Ok(b.device_address);
        }
        idle()?;
        if let Some(old) = h.boxes.take() {
            old.destroy(ctx);
        }
        let b = boxes_buffer(ctx, size)?;
        bind(ctx, h.set, &[(5, b.buffer)]);
        let address = b.device_address;
        h.boxes = Some(b);
        Ok(address)
    }

    /// The boxes of the strands of `id` as they were last laid, in `cmd`, after `ready_boxes`.
    pub fn record_boxes(&self, ctx: &VkContext, cmd: vk::CommandBuffer, at: At, id: u64) {
        if let Some(h) = self.held.get(&id).filter(|h| h.boxes.is_some()) {
            self.dispatch(ctx, cmd, BOXES, h.set, at.base, at.segs, 0);
        }
    }

    /// All `record_tubes` needs for the strands of `id`, posed in `segments`, whose tubes lie in `vertices`. `idle` as
    /// `ready`'s.
    pub fn ready_tubes(
        &mut self,
        ctx: &VkContext,
        segments: vk::Buffer,
        vertices: vk::Buffer,
        id: u64,
        idle: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let h = self.held.get_mut(&id).ok_or("strand ride: nothing held")?;
        if h.tubes != Some((segments, vertices)) {
            idle()?;
            bind(ctx, h.set, &named(segments));
            bind(ctx, h.set, &[(6, vertices)]);
            h.tubes = Some((segments, vertices));
        }
        Ok(())
    }

    /// The tubes of each of `coats` (its mesh, where it lies, its tubes' first vertex) brought to where its strands were last
    /// laid, in `cmd`, after `ready_tubes`: after the frames that read them where they were.
    pub fn record_tubes(&self, ctx: &VkContext, cmd: vk::CommandBuffer, coats: &[(u64, At, u32)]) {
        let before = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
        unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&before)) };
        for &(id, at, first) in coats {
            if let Some(h) = self.held.get(&id) {
                self.dispatch(ctx, cmd, TUBES, h.set, at.base, at.segs, first);
            }
        }
    }

    /// Puts the strands of `id` back in `segments` as they were sent, waited for.
    pub fn put_back(&self, ctx: &VkContext, segments: vk::Buffer, at: At, id: u64) -> Result<(), String> {
        let h = self.held.get(&id).filter(|h| h.rows == at.rows).ok_or("strand ride: no rest kept")?;
        bind(ctx, h.set, &named(segments));
        bind(ctx, h.set, &[(1, h.rest.buffer)]);
        ctx.submit_one_shot(|cmd| self.dispatch(ctx, cmd, REST, h.set, at.base, at.rows, PUT_BACK))
    }

    /// The rows of the points of `id` at rest, for the processor.
    pub fn rest_rows(&self, ctx: &VkContext, id: u64) -> Result<Vec<Row>, String> {
        let h = self.held.get(&id).ok_or("strand ride: no rest kept")?;
        h.rest.read(ctx, 0, h.rows as usize)
    }

    /// The BLAS build input of a groom's segments as they lie in `segments` now (curves.rs build_input's, on the card).
    pub fn boxes(&self, ctx: &VkContext, segments: vk::Buffer, at: At) -> Result<GpuBuffer, String> {
        let out = boxes_buffer(ctx, at.segs as u64 * 24)?;
        bind(ctx, self.set, &named(segments));
        bind(ctx, self.set, &[(5, out.buffer)]);
        match ctx.submit_one_shot(|cmd| self.dispatch(ctx, cmd, BOXES, self.set, at.base, at.segs, 0)) {
            Ok(()) => Ok(out),
            Err(e) => {
                out.destroy(ctx);
                Err(e)
            }
        }
    }
}
