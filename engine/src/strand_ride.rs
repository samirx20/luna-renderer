//! Hair on skin that moves: the strands are sent once, at rest, and a pose sends what the skin does (`Ride`: a turn and a
//! place for each skin point the roots stand between, 48 bytes each). The card lays the strands on it, in gCvSegments
//! itself (shaders/strand_ride.slang), and makes the boxes any strands' BLAS is built from. A coat of two million segments
//! took 157 MB a picture; its skin's 30,000 points take 1.4. On a mesh this card bends itself (deform_gpu.rs) not even
//! those are sent: groom_frames.rs works the turns out from its points, in the command buffer that bent them, once for all
//! the coats that lie on it: they share one table of its places (`Table`).
//!
//! The strands at rest are kept by the card too, copied out of gCvSegments before the first pose: the processor has them
//! no more by then (strand_rows.rs `Groom`), and they are put back when the ride ends.
//!
//! Standard: Blender 5's curves and Unreal's Groom deform the strands on the card from their guides or the skin's root
//! triangles; the rest strands stay there.
//!
//! What the strands ride on is on the card alone too: read once on its way there. Tubes, for a GPU without ray tracing or
//! strands that glow, are made of `posed`, the same said for the processor, from what the card gives back (`lists`).

use std::collections::{HashMap, HashSet};
use std::ffi::CString;

use ash::vk;

use crate::curves::GpuCurveSegment;
use crate::groom_frames::{GroomFrames, OnSkin, RideSkin};
use crate::mem::GpuBuffer;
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

const KERNELS: [(&str, &[u8]); 3] = [
    ("csStrandRide", include_bytes!(concat!(env!("OUT_DIR"), "/strand_ride.spv")) as &[u8]),
    ("csStrandBoxes", include_bytes!(concat!(env!("OUT_DIR"), "/strand_boxes.spv")) as &[u8]),
    ("csStrandRest", include_bytes!(concat!(env!("OUT_DIR"), "/strand_rest.spv")) as &[u8]),
];
const RIDE: usize = 0;
const BOXES: usize = 1;
const REST: usize = 2;
const BINDINGS: u32 = 6;
const GROUP: u32 = 256;
/// Segments or points one dispatch covers: the groups every device takes (maxComputeWorkGroupCount is at least 65535).
const RUN: u32 = 65535 * GROUP;
/// csStrandRest's `count`: the points are put back, not kept.
const PUT_BACK: u32 = 1 << 31;

/// Where a groom lies in gCvSegments (strand_rows.rs): its first row, its segments, its control points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct At {
    pub base: u32,
    pub segs: u32,
    pub points: u32,
}

/// The dispatches over `count` segments or points: the first of each, and its groups.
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
    /// The pose, 12 floats a skin point (gTurn): written straight, the caller having waited for whatever read it, or by
    /// csGroomFrames where `skin` is there.
    turns: GpuBuffer,
    skin: Option<OnSkin>,
    /// The rig's points `skin`'s set names; None: to be named again.
    named: Option<vk::Buffer>,
}

impl Table {
    fn new(ctx: &VkContext, frames: &GroomFrames, rest: &[[f32; 3]], skin: Option<&RideSkin>) -> Result<Self, String> {
        let places = listed(ctx, bytemuck::cast_slice(rest))?;
        let kind = match skin {
            Some(_) => vk::MemoryPropertyFlags::DEVICE_LOCAL,
            None => vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        };
        let turns = match GpuBuffer::new(ctx, rest.len() as u64 * 48, vk::BufferUsageFlags::STORAGE_BUFFER, kind, false) {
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
    points: u32,
    rest: GpuBuffer,
    /// The segments and the rig's points its sets name (`ready_on`); None: to be named again.
    named: Option<(vk::Buffer, vk::Buffer)>,
    /// What its BLAS is refitted from, once it has been (`ready_boxes`).
    boxes: Option<GpuBuffer>,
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
    pipes: [vk::Pipeline; 3],
    /// (Some, once made)
    frames: Option<GroomFrames>,
    held: HashMap<u64, OnCard>,
    /// By mesh, whether its strands lie on the card yet or not
    bounds: HashMap<u64, Bound>,
    tables: HashMap<TableOf, Table>,
}

/// A set of six storage buffers at most, and the pool it is alone in.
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
            pipes: [vk::Pipeline::null(); 3],
            frames: None,
            held: Default::default(),
            bounds: Default::default(),
            tables: Default::default(),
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

    /// Kernel `k` over `count` of the groom at `at`, and the barrier that lets anything read or write what it wrote.
    fn dispatch(&self, ctx: &VkContext, cmd: vk::CommandBuffer, k: usize, set: vk::DescriptorSet, at: At, count: u32, last: u32) {
        let d = &ctx.device;
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipes[k]);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            for (first, groups) in runs(count) {
                let push = [at.base, at.segs, first, last];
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
        let bytes = at.points as u64 * 12;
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
        let h = OnCard { stamp, points: at.points, rest, named: None, boxes: None, pool, set };
        bind(ctx, set, &[(0, segments), (1, h.rest.buffer)]);
        match ctx.submit_one_shot(|cmd| self.dispatch(ctx, cmd, REST, set, at, at.points, at.points)) {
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

    /// All `record` needs to lay the strands of `id` (of stamp `stamp`, at `at` in `segments`) in the pose `r`, brought to
    /// the card: their rest, the first time; the pose. What they ride on is there (`take`). The caller has waited for
    /// whatever reads `segments` or an earlier pose. Err: they lie where they lay.
    pub fn ready(&mut self, ctx: &VkContext, segments: vk::Buffer, at: At, id: u64, stamp: u64, r: &Ride) -> Result<(), String> {
        let on = self.bring(ctx, segments, at, id, stamp, r)?;
        let t = self.tables.get(&on).ok_or("strand ride: nothing to ride on")?;
        t.turns.write_mapped(bytemuck::cast_slice(&r.turns));
        Ok(())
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
        bind(ctx, h.set, &[(0, segments), (1, h.rest.buffer), (2, b.strands.buffer), (3, t.places.buffer), (4, t.turns.buffer)]);
        Ok(on)
    }

    /// `ready` for strands on a rig whose points lie in `points`: a pose brings nothing, so nothing is waited for but the
    /// first time (`idle`: until no command buffer that names the groom's buffers runs).
    #[allow(clippy::too_many_arguments)]
    pub fn ready_on(
        &mut self,
        ctx: &VkContext,
        segments: vk::Buffer,
        at: At,
        id: u64,
        stamp: u64,
        r: &Ride,
        points: vk::Buffer,
        idle: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let on = r.table(id);
        let table = self.tables.get(&on).is_some_and(|t| t.named == Some(points));
        if table && self.holds(id, r) && self.held.get(&id).is_some_and(|h| h.stamp == stamp && h.named == Some((segments, points))) {
            return Ok(());
        }
        idle()?;
        self.bring(ctx, segments, at, id, stamp, r)?;
        let t = self.tables.get_mut(&on).ok_or("strand ride: nothing to ride on")?;
        if t.named != Some(points) {
            t.skin.as_ref().ok_or("strand ride: no skin under it")?.name(ctx, points, t.turns.buffer);
            t.named = Some(points);
        }
        let h = self.held.get_mut(&id).ok_or("strand ride: nothing held")?;
        h.named = Some((segments, points));
        Ok(())
    }

    /// The groom's sets, and its table's, are named again before it is laid (None: every groom's): a buffer they name went.
    pub fn unname(&mut self, id: Option<u64>) {
        self.held.iter_mut().filter(|(k, _)| id.map_or(true, |id| id == **k)).for_each(|(_, h)| h.named = None);
        let of = id.map(|id| self.bounds.get(&id).map(|b| b.on));
        self.tables.iter_mut().filter(|(k, _)| of.map_or(true, |of| of == Some(**k))).for_each(|(_, t)| t.named = None);
    }

    /// Lays the strands of each of `coats` as `gTurn` says, in `cmd`, after `ready`; after `ready_on`, as the rig's points
    /// say: the turns of a skin are worked out once, however many coats lie on it.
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
            self.dispatch(ctx, cmd, RIDE, set, at, at.segs, 0);
        }
    }

    /// The groom's own buffer of boxes (`record_boxes`), kept from one refit of its BLAS to the next: its address.
    /// `idle` as `ready_on`'s.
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
            self.dispatch(ctx, cmd, BOXES, h.set, at, at.segs, 0);
        }
    }

    /// Puts the strands of `id` back in `segments` as they were sent, waited for.
    pub fn put_back(&self, ctx: &VkContext, segments: vk::Buffer, at: At, id: u64) -> Result<(), String> {
        let h = self.held.get(&id).filter(|h| h.points == at.points).ok_or("strand ride: no rest kept")?;
        bind(ctx, h.set, &[(0, segments), (1, h.rest.buffer)]);
        ctx.submit_one_shot(|cmd| self.dispatch(ctx, cmd, REST, h.set, at, at.points, at.points | PUT_BACK))
    }

    /// The control points of `id` at rest, for the processor.
    pub fn rest_points(&self, ctx: &VkContext, id: u64) -> Result<Vec<[f32; 3]>, String> {
        let h = self.held.get(&id).ok_or("strand ride: no rest kept")?;
        h.rest.read(ctx, 0, h.points as usize)
    }

    /// The BLAS build input of a groom's segments as they lie in `segments` now (curves.rs build_input's, on the card).
    pub fn boxes(&self, ctx: &VkContext, segments: vk::Buffer, at: At) -> Result<GpuBuffer, String> {
        let out = boxes_buffer(ctx, at.segs as u64 * 24)?;
        bind(ctx, self.set, &[(0, segments), (5, out.buffer)]);
        match ctx.submit_one_shot(|cmd| self.dispatch(ctx, cmd, BOXES, self.set, at, at.segs, 0)) {
            Ok(()) => Ok(out),
            Err(e) => {
                out.destroy(ctx);
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curves::BASIS_BSPLINE;
    use glam::{Mat3, Quat, Vec3};

    /// `strands` strands of `n` control points each, as curve_segments.h ExtractCurveSegments lays them.
    fn coat(strands: u32, n: usize) -> Vec<GpuCurveSegment> {
        let mut out = vec![];
        for s in 0..strands {
            let p = |j: usize| [s as f32 * 0.01 + (j * j) as f32 * 0.001, j as f32 * 0.02, (s % 7) as f32 * 0.03, 0.001 / (1 + j) as f32];
            for at in 0..n - 3 {
                let p = [p(at), p(at + 1), p(at + 2), p(at + 3)];
                out.push(GpuCurveSegment { p, basis_strand: BASIS_BSPLINE | s << 2, flags: 4, color0: s, color1: 9 });
            }
        }
        out
    }

    fn turn(m: Mat3, to: Vec3) -> [f32; 12] {
        let r = [m.row(0), m.row(1), m.row(2)];
        [r[0].x, r[0].y, r[0].z, to.x, r[1].x, r[1].y, r[1].z, to.y, r[2].x, r[2].y, r[2].z, to.z]
    }

    /// `c`, every strand of it on the one skin triangle, which goes through `m` and `to`.
    fn on_skin(c: &[GpuCurveSegment], strands: usize, m: Mat3, to: Vec3) -> Vec<GpuCurveSegment> {
        let rest = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
        let turns: Vec<[f32; 12]> = rest.iter().map(|&p| turn(m, m * Vec3::from_array(p) + to)).collect();
        let (of, by) = (vec![[0, 1, 2]; strands], vec![[0.5, 0.3, 0.2]; strands]);
        let lists = RideLists { of: &of, by: &by, rest: &rest };
        assert!(lists.sound());
        posed(c, &lists, &turns)
    }

    #[test]
    fn a_coat_past_one_dispatch_is_covered_once() {
        for n in [0, 1, 256, 257, RUN - 1, RUN, RUN + 1, 3 * RUN + 5] {
            let mut next = 0;
            for (first, groups) in runs(n) {
                assert!(first == next && groups > 0 && groups <= 65535);
                next = (first + groups * GROUP).min(n);
            }
            assert_eq!(next, n);
        }
    }

    /// strand_ride.slang csStrandRide's own rule: each point is written by one segment, whichever strands are left out.
    #[test]
    fn each_control_point_is_laid_once() {
        let mut c = coat(20, 9);
        c.remove(2);
        c.remove(50);
        let r = crate::strand_rows::pack(&c);
        let mut laid = vec![0; r.facts.points as usize];
        for i in 0..c.len() {
            let (seg, end) = (r.rows[i], r.rows[i][0] + 4);
            let mut from = seg[0];
            if i > 0 && r.rows[i - 1][1] == seg[1] {
                from = from.max(r.rows[i - 1][0] + 4);
            }
            (from..end).for_each(|k| laid[(k - r.facts.segs) as usize] += 1);
        }
        assert!(laid.iter().all(|&n| n == 1));
    }

    #[test]
    fn a_skin_that_goes_as_one_takes_the_strands_with_it() {
        let c = coat(20, 8);
        let (m, to) = (Mat3::from_quat(Quat::from_rotation_y(0.7) * Quat::from_rotation_x(-0.4)), Vec3::new(1.0, -2.0, 0.5));
        for (was, now) in c.iter().zip(on_skin(&c, 20, m, to)) {
            for (a, b) in was.p.iter().zip(&now.p) {
                let want = m * Vec3::new(a[0], a[1], a[2]) + to;
                assert!((want - Vec3::new(b[0], b[1], b[2])).length() < 1e-5);
                assert_eq!(a[3], b[3], "a strand keeps its width");
            }
            assert_eq!((was.basis_strand, was.flags, was.color0, was.color1), (now.basis_strand, now.flags, now.color0, now.color1));
        }
        // at rest: where they were
        let still = on_skin(&c, 20, Mat3::IDENTITY, Vec3::ZERO);
        assert!(c.iter().zip(&still).all(|(a, b)| a.p.iter().flatten().zip(b.p.iter().flatten()).all(|(x, y)| (x - y).abs() < 1e-6)));
    }

    #[test]
    fn a_pose_sends_the_skin_alone() {
        // the coat of the finish line: 285,000 strands of 7 segments on 30,000 points of skin
        let (strands, segs, places) = (285_000usize, 285_000usize * 7, 30_000usize);
        let bind = RideBind { key: 1, strands: strands as u32, places: places as u32 };
        let r = Ride { bind, turns: vec![[0.0; 12]; places], on: None, bounds: [0.0; 6] };
        assert_eq!(r.bytes(), 1_440_000);
        assert_eq!(segs * std::mem::size_of::<GpuCurveSegment>(), 159_600_000, "what each pose sent before");
    }

    #[test]
    fn a_ride_that_names_skin_it_has_not_got_is_not_sound() {
        let (by, rest) = ([[1.0, 0.0, 0.0]], [[0.0; 3]; 3]);
        assert!(!RideLists { of: &[[0, 1, 3]], by: &by, rest: &rest }.sound());
        assert!(!RideLists { of: &[[0, 1, 2]], by: &[], rest: &rest }.sound());
        assert!(RideLists { of: &[[0, 1, 2]], by: &by, rest: &rest }.sound());
        let ride = |n: usize, on: Option<OnRig>| Ride { bind: RideBind { key: 1, strands: 1, places: 3 }, turns: vec![[0.0; 12]; n], on, bounds: [0.0; 6] };
        assert!(!ride(2, None).sound() && ride(3, None).sound());
        let on = Some(OnRig { rig: 1, skin: 7 });
        assert!(ride(0, on).sound() && !ride(3, on).sound(), "on a rig its points say the turns");
    }

    #[test]
    fn the_coats_on_one_skin_read_one_table() {
        let ride = |key: u64, on: Option<OnRig>| Ride { bind: RideBind { key, strands: 1, places: 3 }, turns: vec![], on, bounds: [0.0; 6] };
        let body = Some(OnRig { rig: 1, skin: 7 });
        assert_eq!(ride(1, body).table(10), ride(2, body).table(11), "two coats of a body");
        assert_ne!(ride(1, body).table(10), ride(1, Some(OnRig { rig: 2, skin: 7 })).table(10), "a twin in another pose has turns of its own");
        assert_ne!(ride(1, None).table(10), ride(1, None).table(11), "turns the host sends are each mesh's");
    }
}
