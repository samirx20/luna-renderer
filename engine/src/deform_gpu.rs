//! Skinned meshes bent on Luna's own card, straight into its vertex buffer. A rig (rest points, weights, correctives,
//! Delta Mush's neighbours, the jiggle's springs) is sent once; a pose sends its bones, 64 bytes each. The kernels are
//! the core's (core/shaders/deform: correctives, linear and dual-quaternion skinning, Delta Mush, jiggle, normals), in
//! the layout they keep for Luna; shaders/rig_pack.slang writes the drawn vertices, tangents too.
//!
//! Nothing waits: a pose is recorded into a command buffer of its own (CmdRing), queued ahead of the frame that draws
//! it on the same queue, and what it sends rides inside that command buffer (vkCmdUpdateBuffer), so no frame in flight
//! reads memory a later pose writes. Thirty thousand points went to a second Vulkan device, back to the processor, into
//! USD, through Hydra, their tangents worked out there, and up again, each picture.
//!
//! Standard: Unreal's GPU skin cache and Maya's GPU override write the skinned vertices once a frame on the card, for
//! the raster passes and the ray tracing refit alike.

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::sync::Arc;

use ash::vk;

use crate::mem::GpuBuffer;
use crate::types::GpuVertex;
use crate::vk_ctx::{CmdRing, VkContext};

/// deform_common.slang's bindings in Luna's layout (DB_*).
pub const SLOTS: usize = 25;
pub(crate) const REST: usize = 0;
const NORMAL: usize = 1;
const PALETTE: usize = 4;
const SHAPE_W: usize = 7;
const POS: usize = 8;
const NRM: usize = 9;
const SMOOTH_A: usize = 10;
const SMOOTH_B: usize = 11;
/// Delta Mush's detail, what its smoothing takes off the rest: its own kernels write it as the rig is bound, so the pose
/// at rest is the rest exactly.
const DETAIL: usize = 14;
const JX: usize = 20;
const JV: usize = 21;
const CAPSULES: usize = 22;

/// RigDesc::flags, and deform_common.slang's.
pub const RIG_SHAPES: u32 = 1;
pub const RIG_NORMALS: u32 = 2;
const JIGGLE_START: u32 = 8;
/// The normals are worked out from the faces again (Delta Mush or jiggle moved the points): RigDesc::flags only.
pub const RIG_FACE_NORMALS: u32 = 16;
pub const RIG_JIGGLE: u32 = 32;

/// RigStep::flags: the springs start at rest on this step; they are first put back to where they were before the last
/// step (the same frame posed again).
pub const STEP_START: u32 = 1;
pub const STEP_AGAIN: u32 = 2;

/// A rig as the core packs it (core skin.h DeformRig), every list in one block of 4-byte words.
#[derive(Debug, Default)]
pub struct RigDesc {
    /// The host's number for it: the same number, the same rig.
    pub key: u64,
    pub points: u32,
    pub influences: u32,
    pub joints: u32,
    pub shapes: u32,
    pub capsules: u32,
    pub flags: u32,
    pub mush_iterations: u32,
    pub substeps: u32,
    pub mush_step: f32,
    pub mush_amount: f32,
    /// a jiggle substep, seconds
    pub h: f32,
    pub gravity: [f32; 3],
    pub words: Vec<u32>,
    /// where each binding's list lies in `words`: its first word and how many
    pub lists: [(u32, u32); SLOTS],
}

/// How many words binding `b` of a rig must bring; None: any number (a list the next one says the length of).
fn wants(r: &RigDesc, b: usize) -> Option<u32> {
    let (n, k) = (r.points, r.influences);
    let on = |yes: bool, len: u32| Some(if yes { len } else { 0 });
    let mush = r.mush_iterations > 0;
    match b {
        REST => Some(n * 4),
        NORMAL => on(r.flags & RIG_NORMALS != 0, n * 4),
        2 | 3 => Some(n * k),
        5 => on(r.flags & RIG_SHAPES != 0, n + 1),
        12 => on(mush, n + 1),
        19 => on(r.flags & RIG_JIGGLE != 0, n * 4),
        _ => None,
    }
}

impl RigDesc {
    /// What a card holds of it here once its buffers have the lists.
    fn without_words(&self) -> Self {
        RigDesc {
            key: self.key,
            points: self.points,
            influences: self.influences,
            joints: self.joints,
            shapes: self.shapes,
            capsules: self.capsules,
            flags: self.flags,
            mush_iterations: self.mush_iterations,
            substeps: self.substeps,
            mush_step: self.mush_step,
            mush_amount: self.mush_amount,
            h: self.h,
            gravity: self.gravity,
            words: Vec::new(),
            lists: self.lists,
        }
    }

    pub fn list(&self, b: usize) -> &[u32] {
        let (at, len) = self.lists[b];
        &self.words[at as usize..(at + len) as usize]
    }

    /// Whether every list lies in the block, is as long as the kernels read it, and names only what is there: a kernel
    /// reads what it is told to.
    pub fn sound(&self) -> bool {
        let (n, k) = (self.points as u64, self.influences as u64);
        if n == 0 || k == 0 || self.joints == 0 || n * k > u32::MAX as u64 / 4 || self.mush_iterations > 1000 || self.substeps > 1000 {
            return false;
        }
        let inside = self.lists.iter().all(|&(at, len)| at as u64 + len as u64 <= self.words.len() as u64);
        if !inside || (0..SLOTS).any(|b| wants(self, b).is_some_and(|w| w != self.lists[b].1)) {
            return false;
        }
        let below = |b: usize, most: u32| self.list(b).iter().all(|&x| x < most);
        // a list by vertex: starts that rise to the length of what they start in
        let starts = |b: usize, len: u32| {
            let s = self.list(b);
            s.len() == n as usize + 1 && s.windows(2).all(|w| w[0] <= w[1]) && s[n as usize] <= len
        };
        let tris = self.lists[16].1 / 3;
        below(2, self.joints)
            && (self.flags & RIG_SHAPES == 0
                || (self.lists[6].1 % 4 == 0 && starts(5, self.lists[6].1 / 4) && self.list(6).iter().step_by(4).all(|&s| s < self.shapes)))
            && (self.mush_iterations == 0 || (starts(12, self.lists[13].1) && below(13, self.points)))
            && below(16, self.points)
            && (self.flags & RIG_FACE_NORMALS == 0 || (starts(17, self.lists[18].1) && below(18, tris)))
    }
}

/// The points before the bones where they are not the rest's (face shapes mixed by the host), as the rest is laid out.
#[derive(Debug)]
pub struct RigBase {
    /// the host's number for it
    pub key: u64,
    pub points: Vec<[f32; 4]>,
    /// (empty: the rest's)
    pub normals: Vec<[f32; 4]>,
}

/// One frame of a rig.
#[derive(Clone, Debug, Default)]
pub struct RigStep {
    pub flags: u32,
    /// DeformJoint a joint: the rows of its move, its turn
    pub palette: Vec<[f32; 16]>,
    pub shapes: Vec<f32>,
    /// moved head and radius, moved tail
    pub capsules: Vec<[f32; 8]>,
}

/// Where a rig goes: the frames to step through (one, but for springs), the last of them drawn.
#[derive(Debug, Default)]
pub struct RigPose {
    pub steps: Vec<RigStep>,
    pub base: Option<Arc<RigBase>>,
    /// round the points in this pose (min, max), in the mesh's own space
    pub bounds: [f32; 6],
}

impl RigPose {
    pub fn fits(&self, r: &RigDesc) -> bool {
        let n = r.points as usize;
        !self.steps.is_empty()
            && self.steps.iter().all(|s| {
                s.palette.len() == r.joints as usize && s.shapes.len() == r.shapes as usize && s.capsules.len() <= r.capsules as usize
            })
            && self.base.as_ref().map_or(true, |b| b.points.len() == n && (b.normals.is_empty() || b.normals.len() == n))
    }

    /// What it sends to the card (a base only when it is another).
    pub fn bytes(&self) -> usize {
        self.steps.iter().map(|s| s.palette.len() * 64 + s.shapes.len() * 4 + s.capsules.len() * 32).sum()
    }
}

/// The most frames of springs one pose steps through: a rig nobody draws (hidden while the shot plays) gathers them, and
/// a spring has long settled after ten seconds.
const STEPS_MOST: usize = 240;

fn springs_kept(p: Arc<RigPose>) -> Arc<RigPose> {
    if p.steps.len() <= STEPS_MOST {
        return p;
    }
    let mut steps = p.steps[p.steps.len() - STEPS_MOST..].to_vec();
    steps[0].flags = STEP_START;
    Arc::new(RigPose { steps, base: p.base.clone(), bounds: p.bounds })
}

/// The triangles round each drawn vertex, for its tangent: where each vertex's start, and the next and last corner of
/// each, in the triangle's own order.
pub fn rounds(vertices: usize, indices: &[u32]) -> (Vec<u32>, Vec<[u32; 2]>) {
    let mut at = vec![0u32; vertices + 1];
    let tris = || indices.chunks_exact(3).filter(|t| t.iter().all(|&v| (v as usize) < vertices));
    for &v in tris().flatten() {
        at[v as usize + 1] += 1;
    }
    for v in 0..vertices {
        at[v + 1] += at[v];
    }
    let mut next = at.clone();
    let mut round = vec![[0u32; 2]; at[vertices] as usize];
    for t in tris() {
        for c in 0..3 {
            let slot = &mut next[t[c] as usize];
            round[*slot as usize] = [t[(c + 1) % 3], t[(c + 2) % 3]];
            *slot += 1;
        }
    }
    (at, round)
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    n: u32,
    k: u32,
    flags: u32,
    vertex_count: u32,
    mush_step: f32,
    mush_amount: f32,
    mode: u32,
    capsules: u32,
    h: f32,
    gravity: [f32; 3],
}
const _: () = assert!(std::mem::size_of::<Params>() == 48);

const PACK_NORMALS: u32 = 1;
const PACK_FLIPPED: u32 = 2;
const PACK_BINDINGS: usize = 6;
/// Threads a group, of every kernel here.
pub(crate) const GROUP: u32 = 64;
/// vkCmdUpdateBuffer takes this many bytes at most.
const INLINE: usize = 65536;

#[derive(Clone, Copy)]
enum Kernel {
    Skin,
    MushCopy,
    MushSmooth,
    MushApply,
    Jiggle,
    Normals,
}

const KERNELS: [(&str, &[u8]); 6] = [
    ("skinMain", include_bytes!(concat!(env!("OUT_DIR"), "/rig_skin.spv")) as &[u8]),
    ("mushCopy", include_bytes!(concat!(env!("OUT_DIR"), "/rig_mush_copy.spv")) as &[u8]),
    ("mushSmooth", include_bytes!(concat!(env!("OUT_DIR"), "/rig_mush_smooth.spv")) as &[u8]),
    ("mushApply", include_bytes!(concat!(env!("OUT_DIR"), "/rig_mush_apply.spv")) as &[u8]),
    ("jiggleMain", include_bytes!(concat!(env!("OUT_DIR"), "/rig_jiggle.spv")) as &[u8]),
    ("normalsMain", include_bytes!(concat!(env!("OUT_DIR"), "/rig_normals.spv")) as &[u8]),
];
const PACK: (&str, &[u8]) = ("csRigPack", include_bytes!(concat!(env!("OUT_DIR"), "/rig_pack.spv")) as &[u8]);

/// A rig on the card.
struct Card {
    /// All but its lists' words, which the card alone holds from here on: 71 MB for a character of 330,000 corners.
    desc: Arc<RigDesc>,
    bufs: Vec<GpuBuffer>,
    /// The rest's own points and normals, once a base has taken their place in REST and NORMAL (`stack`).
    own: Option<[GpuBuffer; 2]>,
    /// the springs as they were before the last step (JX, JV)
    before: Option<[GpuBuffer; 2]>,
    pool: vk::DescriptorPool,
    /// the buffers at their bindings, and with Delta Mush's two changed over
    sets: [vk::DescriptorSet; 2],
    /// Delta Mush's rest is worked out (its first batch does it)
    bound: bool,
    /// the base REST and NORMAL hold (None: the rest)
    base: Option<Arc<RigBase>>,
    pose: Option<Arc<RigPose>>,
    /// `pose` has not been stepped through yet
    due: bool,
    /// a step has been taken: `before` and the springs hold something
    stepped: bool,
}

/// A mesh drawn from a rig's points.
struct Worn {
    rig: u64,
    /// Which points its vertices are, by the host's number.
    key: u64,
    vertices: u32,
    flipped: bool,
    bufs: [GpuBuffer; 3],
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    /// `set` names the vertex buffer as it is now
    named: bool,
    /// its vertices don't hold the rig's points yet
    due: bool,
}

pub struct Rigs {
    dsl: [vk::DescriptorSetLayout; 2],
    layout: [vk::PipelineLayout; 2],
    pipes: Vec<vk::Pipeline>,
    pack: vk::Pipeline,
    ring: Option<CmdRing>,
    cards: HashMap<u64, Card>,
    worn: HashMap<u64, Worn>,
}

pub(crate) fn pipeline(ctx: &VkContext, layout: vk::PipelineLayout, (entry, spv): (&str, &[u8])) -> Result<vk::Pipeline, String> {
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

pub(crate) fn sets(ctx: &VkContext, dsl: vk::DescriptorSetLayout, bindings: usize, count: usize) -> Result<(vk::DescriptorPool, Vec<vk::DescriptorSet>), String> {
    let said = |e: vk::Result| format!("skinning: {e}");
    let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count((bindings * count) as u32)];
    let layouts = vec![dsl; count];
    unsafe {
        let pool = ctx
            .device
            .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(count as u32).pool_sizes(&sizes), None)
            .map_err(said)?;
        match ctx.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)) {
            Ok(s) => Ok((pool, s)),
            Err(e) => {
                ctx.device.destroy_descriptor_pool(pool, None);
                Err(said(e))
            }
        }
    }
}

pub(crate) fn name_buffers(ctx: &VkContext, set: vk::DescriptorSet, bufs: &[vk::Buffer]) {
    let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
        bufs.iter().map(|&b| [vk::DescriptorBufferInfo::default().buffer(b).range(vk::WHOLE_SIZE)]).collect();
    let writes: Vec<vk::WriteDescriptorSet> = infos
        .iter()
        .enumerate()
        .map(|(b, info)| {
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(b as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(info)
        })
        .collect();
    unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
}

/// All that was written before is there for all that comes after.
pub(crate) fn barrier(ctx: &VkContext, cmd: vk::CommandBuffer) {
    let all = [vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all)) };
}

pub(crate) fn send(ctx: &VkContext, cmd: vk::CommandBuffer, to: &GpuBuffer, bytes: &[u8]) {
    for (i, part) in bytes.chunks(INLINE).enumerate() {
        unsafe { ctx.device.cmd_update_buffer(cmd, to.buffer, (i * INLINE) as u64, part) };
    }
}

fn copy(ctx: &VkContext, cmd: vk::CommandBuffer, from: &GpuBuffer, to: &GpuBuffer) {
    let all = [vk::BufferCopy { src_offset: 0, dst_offset: 0, size: from.size.min(to.size) }];
    unsafe { ctx.device.cmd_copy_buffer(cmd, from.buffer, to.buffer, &all) };
}

impl Card {
    fn new(ctx: &VkContext, dsl: vk::DescriptorSetLayout, desc: Arc<RigDesc>) -> Result<Self, String> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let empty = |bytes: u64| GpuBuffer::new(ctx, bytes.max(16), usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false);
        let n = desc.points as u64 * 16;
        let (mush, springs) = (desc.mush_iterations > 0, desc.flags & RIG_JIGGLE != 0);
        let mut bufs: Vec<GpuBuffer> = Vec::with_capacity(SLOTS);
        let made = (|| -> Result<Option<[GpuBuffer; 2]>, String> {
            for b in 0..SLOTS {
                bufs.push(match b {
                    PALETTE => empty(desc.joints as u64 * 64),
                    SHAPE_W => empty(desc.shapes as u64 * 4),
                    POS | NRM => empty(n),
                    SMOOTH_A | SMOOTH_B | DETAIL => empty(if mush { n } else { 0 }),
                    JX | JV => empty(if springs { n } else { 0 }),
                    CAPSULES => empty(desc.capsules as u64 * 32),
                    b => GpuBuffer::new_device_from_bytes(ctx, bytemuck::cast_slice(desc.list(b)), usage, false),
                }?);
            }
            if !springs {
                return Ok(None);
            }
            let x = empty(n)?;
            match empty(n) {
                Ok(v) => Ok(Some([x, v])),
                Err(e) => {
                    x.destroy(ctx);
                    Err(e)
                }
            }
        })();
        let sets = match &made {
            Ok(_) => sets(ctx, dsl, SLOTS, 2),
            Err(e) => Err(e.clone()),
        };
        match (made, sets) {
            (Ok(before), Ok((pool, set))) => {
                let mut names: Vec<vk::Buffer> = bufs.iter().map(|b| b.buffer).collect();
                name_buffers(ctx, set[0], &names);
                names.swap(SMOOTH_A, SMOOTH_B);
                name_buffers(ctx, set[1], &names);
                let desc = Arc::new(desc.without_words());
                Ok(Card { desc, bufs, own: None, before, pool, sets: [set[0], set[1]], bound: false, base: None, pose: None, due: false, stepped: false })
            }
            (made, sets) => {
                bufs.into_iter().chain(made.ok().flatten().into_iter().flatten()).for_each(|b| b.destroy(ctx));
                match sets {
                    Ok((pool, _)) => {
                        unsafe { ctx.device.destroy_descriptor_pool(pool, None) };
                        Err("skinning: a buffer is missing".into())
                    }
                    Err(e) => Err(e),
                }
            }
        }
    }

    fn destroy(self, ctx: &VkContext) {
        self.bufs.into_iter().chain(self.before.into_iter().flatten()).chain(self.own.into_iter().flatten()).for_each(|b| b.destroy(ctx));
        unsafe { ctx.device.destroy_descriptor_pool(self.pool, None) };
    }

    fn bytes(&self) -> u64 {
        self.bufs.iter().chain(self.before.iter().flatten()).chain(self.own.iter().flatten()).map(|b| b.size).sum()
    }

    /// Room for the rest's own points and normals, before the first pose with a base of its own.
    fn keep_own(&mut self, ctx: &VkContext) -> Result<(), String> {
        if self.own.is_some() || !self.pose.as_ref().is_some_and(|p| p.base.is_some()) {
            return Ok(());
        }
        let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let room = |slot: usize| GpuBuffer::new(ctx, self.bufs[slot].size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false);
        let points = room(REST)?;
        match room(NORMAL) {
            Ok(normals) => self.own = Some([points, normals]),
            Err(e) => {
                points.destroy(ctx);
                return Err(e);
            }
        }
        Ok(())
    }

    fn params(&self) -> Params {
        let d = &*self.desc;
        Params {
            n: d.points,
            k: d.influences,
            flags: d.flags & (RIG_SHAPES | RIG_NORMALS),
            vertex_count: 0,
            mush_step: d.mush_step,
            mush_amount: d.mush_amount,
            mode: 0,
            capsules: 0,
            h: d.h,
            gravity: d.gravity,
        }
    }
}

impl Worn {
    fn destroy(self, ctx: &VkContext) {
        self.bufs.into_iter().for_each(|b| b.destroy(ctx));
        unsafe { ctx.device.destroy_descriptor_pool(self.pool, None) };
    }
}

impl Rigs {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let mut me = Rigs {
            dsl: [vk::DescriptorSetLayout::null(); 2],
            layout: [vk::PipelineLayout::null(); 2],
            pipes: Vec::new(),
            pack: vk::Pipeline::null(),
            ring: None,
            cards: HashMap::new(),
            worn: HashMap::new(),
        };
        let made = (|| -> Result<(), String> {
            let said = |e: vk::Result| format!("skinning: {e}");
            for (i, (bindings, push)) in [(SLOTS, 48u32), (PACK_BINDINGS, 16)].into_iter().enumerate() {
                let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..bindings as u32)
                    .map(|b| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(b)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .descriptor_count(1)
                            .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    })
                    .collect();
                unsafe {
                    me.dsl[i] = ctx
                        .device
                        .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                        .map_err(said)?;
                    let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(push)];
                    let of = [me.dsl[i]];
                    me.layout[i] = ctx
                        .device
                        .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&of).push_constant_ranges(&push), None)
                        .map_err(said)?;
                }
            }
            for k in KERNELS {
                me.pipes.push(pipeline(ctx, me.layout[0], k)?);
            }
            me.pack = pipeline(ctx, me.layout[1], PACK)?;
            me.ring = Some(CmdRing::new(ctx)?);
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
        if let Some(r) = self.ring.take() {
            r.destroy(ctx);
        }
        self.cards.drain().for_each(|(_, c)| c.destroy(ctx));
        self.worn.drain().for_each(|(_, w)| w.destroy(ctx));
        unsafe {
            for p in self.pipes.drain(..).chain([self.pack]) {
                ctx.device.destroy_pipeline(p, None);
            }
            for i in 0..2 {
                ctx.device.destroy_pipeline_layout(self.layout[i], None);
                ctx.device.destroy_descriptor_set_layout(self.dsl[i], None);
            }
        }
    }

    /// Bytes the rigs take on the card.
    pub fn held_bytes(&self) -> u64 {
        self.cards.values().map(Card::bytes).sum::<u64>()
            + self.worn.values().flat_map(|w| &w.bufs).map(|b| b.size).sum::<u64>()
    }

    /// Nothing queued here still runs: before a buffer it uses is freed or named again.
    pub fn wait(&mut self, ctx: &VkContext) -> Result<(), String> {
        self.ring.as_mut().map_or(Ok(()), |r| r.wait_all(ctx))
    }

    pub fn desc(&self, rig: u64) -> Option<&Arc<RigDesc>> {
        self.cards.get(&rig).map(|c| &c.desc)
    }

    /// The rig `rig` is `desc`. The same key again keeps what is there. Err: it doesn't fit the card; there is none then.
    pub fn set(&mut self, ctx: &VkContext, rig: u64, desc: Arc<RigDesc>) -> Result<(), String> {
        if self.desc(rig).is_some_and(|d| d.key == desc.key) {
            return Ok(());
        }
        self.drop_rig(ctx, rig)?;
        let card = Card::new(ctx, self.dsl[0], desc)?;
        self.cards.insert(rig, card);
        Ok(())
    }

    /// The rig goes, and with it the meshes that wear it: which those were.
    pub fn drop_rig(&mut self, ctx: &VkContext, rig: u64) -> Result<Vec<u64>, String> {
        let meshes: Vec<u64> = self.worn.iter().filter(|(_, w)| w.rig == rig).map(|(&m, _)| m).collect();
        if !self.cards.contains_key(&rig) && meshes.is_empty() {
            return Ok(meshes);
        }
        self.free(ctx)?;
        for m in &meshes {
            if let Some(w) = self.worn.remove(m) {
                w.destroy(ctx);
            }
        }
        if let Some(c) = self.cards.remove(&rig) {
            c.destroy(ctx);
        }
        Ok(meshes)
    }

    /// No command buffer that runs names what is about to be freed.
    fn free(&mut self, ctx: &VkContext) -> Result<(), String> {
        ctx.wait_in_flight()?;
        self.wait(ctx)
    }

    /// The mesh `mesh` is drawn from `rig`'s points: `point` says which each vertex is, `indices` its triangles.
    pub fn wear(&mut self, ctx: &VkContext, mesh: u64, rig: u64, key: u64, point: &[u32], flipped: bool, indices: &[u32]) -> Result<(), String> {
        let n = self.desc(rig).ok_or("skinning: no such rig")?.points;
        if point.is_empty() || point.iter().any(|&p| p >= n) {
            return Err("skinning: a vertex of no point of the rig".into());
        }
        if self.worn.get(&mesh).is_some_and(|w| w.rig == rig && w.key == key) {
            return Ok(());
        }
        self.take_off(ctx, mesh)?;
        let (at, round) = rounds(point.len(), indices);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let mut bufs = Vec::with_capacity(3);
        for bytes in [bytemuck::cast_slice(point), bytemuck::cast_slice(&at), bytemuck::cast_slice::<[u32; 2], u8>(&round)] {
            match GpuBuffer::new_device_from_bytes(ctx, bytes, usage, false) {
                Ok(b) => bufs.push(b),
                Err(e) => {
                    bufs.into_iter().for_each(|b: GpuBuffer| b.destroy(ctx));
                    return Err(e);
                }
            }
        }
        let (pool, set) = match sets(ctx, self.dsl[1], PACK_BINDINGS, 1) {
            Ok(s) => s,
            Err(e) => {
                bufs.into_iter().for_each(|b| b.destroy(ctx));
                return Err(e);
            }
        };
        let bufs = match <[GpuBuffer; 3]>::try_from(bufs) {
            Ok(b) => b,
            Err(_) => return Err("skinning: a buffer is missing".into()),
        };
        self.worn.insert(mesh, Worn { rig, key, vertices: point.len() as u32, flipped, bufs, pool, set: set[0], named: false, due: true });
        Ok(())
    }

    /// The mesh is drawn as it was sent. False: it was.
    pub fn take_off(&mut self, ctx: &VkContext, mesh: u64) -> Result<bool, String> {
        if !self.worn.contains_key(&mesh) {
            return Ok(false);
        }
        self.free(ctx)?;
        if let Some(w) = self.worn.remove(&mesh) {
            w.destroy(ctx);
        }
        Ok(true)
    }

    /// The base of the rig's last pose, when it is `key`.
    pub fn base(&self, rig: u64, key: u64) -> Option<Arc<RigBase>> {
        self.cards.get(&rig)?.pose.as_ref()?.base.clone().filter(|b| b.key == key)
    }

    pub fn wears(&self, mesh: u64) -> bool {
        self.worn.contains_key(&mesh)
    }

    pub fn worn(&self) -> impl Iterator<Item = u64> + '_ {
        self.worn.keys().copied()
    }

    /// The rig's next pose, laid by the next frame. Which meshes it moves; None: no such rig, or a pose of another.
    pub fn pose(&mut self, rig: u64, pose: Arc<RigPose>) -> Option<Vec<u64>> {
        let c = self.cards.get_mut(&rig)?;
        if !pose.fits(&c.desc) {
            return None;
        }
        // a pose no frame has drawn is passed over, but its springs' steps are not: they come first
        let pose = match c.pose.take().filter(|_| c.due && c.desc.flags & RIG_JIGGLE != 0) {
            Some(was) if pose.steps[0].flags & (STEP_START | STEP_AGAIN) == 0 => Arc::new(RigPose {
                steps: was.steps.iter().chain(&pose.steps).cloned().collect(),
                base: pose.base.clone(),
                bounds: pose.bounds,
            }),
            // (the frame that is posed again was never stepped: what it goes back to stands)
            Some(was) if pose.steps[0].flags & STEP_AGAIN != 0 => {
                let (head, last) = was.steps.split_at(was.steps.len() - 1);
                let mut steps: Vec<RigStep> = head.iter().chain(&pose.steps).cloned().collect();
                let first = head.len();
                steps[first].flags = last[0].flags;
                Arc::new(RigPose { steps, base: pose.base.clone(), bounds: pose.bounds })
            }
            _ => pose,
        };
        c.pose = Some(springs_kept(pose));
        c.due = true;
        let mut moved = Vec::new();
        for (&m, w) in self.worn.iter_mut().filter(|(_, w)| w.rig == rig) {
            w.due = true;
            moved.push(m);
        }
        Some(moved)
    }

    /// The box of the pose a mesh is drawn in.
    pub fn bounds(&self, mesh: u64) -> Option<[f32; 6]> {
        self.worn.get(&mesh).and_then(|w| self.cards.get(&w.rig)).and_then(|c| c.pose.as_ref()).map(|p| p.bounds)
    }

    /// The vertex buffer was made again, or written with the meshes as they were sent: every mesh is laid in it anew.
    pub fn buffer_changed(&mut self) {
        for w in self.worn.values_mut() {
            (w.named, w.due) = (false, true);
        }
    }

    /// The meshes whose vertices don't hold their pose yet.
    pub fn due(&self) -> HashSet<u64> {
        let posed = |w: &Worn| self.cards.get(&w.rig).is_some_and(|c| c.pose.is_some());
        self.worn.iter().filter(|(_, w)| w.due && posed(w)).map(|(&m, _)| m).collect()
    }

    /// Where a rig's points lie once `lay` has run (x, y, z, 0 each). None: no such rig, or no pose for it yet.
    pub fn points(&self, rig: u64) -> Option<vk::Buffer> {
        self.cards.get(&rig).filter(|c| c.pose.is_some()).map(|c| c.bufs[POS].buffer)
    }

    /// The box round the points of a rig's last pose.
    pub fn pose_bounds(&self, rig: u64) -> Option<[f32; 6]> {
        self.cards.get(&rig)?.pose.as_ref().map(|p| p.bounds)
    }

    /// Queues what is due: each posed rig's stack once, then each of `meshes` ((mesh, its first vertex) in `vertices`)
    /// packed, then `also`, which reads the points of the rigs `under` (posed ones, drawn or not); `anyway`: `also` runs
    /// with no rig due too. Ahead of every later submission, waiting for none. The meshes laid.
    pub fn lay(
        &mut self,
        ctx: &VkContext,
        vertices: vk::Buffer,
        meshes: &[(u64, u32)],
        under: &HashSet<u64>,
        anyway: bool,
        also: impl FnOnce(vk::CommandBuffer),
    ) -> Result<Vec<u64>, String> {
        let mut ring = self.ring.take().ok_or("skinning: no command buffers")?;
        let done = self.lay_in(ctx, &mut ring, vertices, meshes, under, anyway, also);
        self.ring = Some(ring);
        done
    }

    #[allow(clippy::too_many_arguments)]
    fn lay_in(
        &mut self,
        ctx: &VkContext,
        ring: &mut CmdRing,
        vertices: vk::Buffer,
        meshes: &[(u64, u32)],
        under: &HashSet<u64>,
        anyway: bool,
        also: impl FnOnce(vk::CommandBuffer),
    ) -> Result<Vec<u64>, String> {
        let mut packs: Vec<(u64, u32)> = Vec::new();
        for &(m, first) in meshes {
            let Some(w) = self.worn.get(&m).filter(|w| w.due) else { continue };
            if self.cards.get(&w.rig).is_some_and(|c| c.pose.is_some()) {
                packs.push((m, first));
            }
        }
        let mut rigs: HashSet<u64> = under.iter().copied().filter(|&r| self.points(r).is_some()).collect();
        rigs.extend(packs.iter().map(|(m, _)| self.worn[m].rig));
        if rigs.is_empty() && !anyway {
            return Ok(Vec::new());
        }
        if packs.iter().any(|(m, _)| !self.worn[m].named) {
            ring.wait_all(ctx)?;
            for (m, _) in &packs {
                let w = &self.worn[m];
                let b = &self.cards[&w.rig].bufs;
                name_buffers(ctx, w.set, &[b[POS].buffer, b[NRM].buffer, w.bufs[0].buffer, w.bufs[1].buffer, w.bufs[2].buffer, vertices]);
            }
        }
        for r in &rigs {
            if let Some(c) = self.cards.get_mut(r).filter(|c| c.due) {
                c.keep_own(ctx)?;
            }
        }
        ring.submit(ctx, |cmd| {
            barrier(ctx, cmd);
            for r in &rigs {
                let c = &self.cards[r];
                if c.due {
                    self.stack(ctx, cmd, c);
                }
            }
            for (m, first) in &packs {
                let w = &self.worn[m];
                let normals = self.cards[&w.rig].desc.flags & RIG_NORMALS != 0;
                let flags = if normals { PACK_NORMALS } else { 0 } | if w.flipped { PACK_FLIPPED } else { 0 };
                let push = [*first, w.vertices, flags, 0];
                unsafe {
                    let d = &ctx.device;
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pack);
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout[1], 0, &[w.set], &[]);
                    d.cmd_push_constants(cmd, self.layout[1], vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                    d.cmd_dispatch(cmd, w.vertices.div_ceil(GROUP), 1, 1);
                }
            }
            also(cmd);
            barrier(ctx, cmd);
        })?;
        for r in rigs {
            if let Some(c) = self.cards.get_mut(&r).filter(|c| c.due) {
                c.base = c.pose.as_ref().and_then(|p| p.base.clone());
                (c.due, c.bound, c.stepped) = (false, true, true);
            }
        }
        for (m, _) in &packs {
            if let Some(w) = self.worn.get_mut(m) {
                (w.named, w.due) = (true, false);
            }
        }
        Ok(packs.into_iter().map(|p| p.0).collect())
    }

    fn run(&self, ctx: &VkContext, cmd: vk::CommandBuffer, k: Kernel, set: vk::DescriptorSet, p: &Params) {
        unsafe {
            let d = &ctx.device;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipes[k as usize]);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout[0], 0, &[set], &[]);
            d.cmd_push_constants(cmd, self.layout[0], vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(p));
            d.cmd_dispatch(cmd, p.n.div_ceil(GROUP), 1, 1);
        }
        barrier(ctx, cmd);
    }

    /// Delta Mush: copied, smoothed from one buffer into the other and back, put on from the last one written. `mode` 1:
    /// from the rest, into what each frame puts back.
    fn mush(&self, ctx: &VkContext, cmd: vk::CommandBuffer, c: &Card, mode: u32) {
        let p = Params { mode, ..c.params() };
        self.run(ctx, cmd, Kernel::MushCopy, c.sets[0], &p);
        let n = c.desc.mush_iterations as usize;
        for i in 0..n {
            self.run(ctx, cmd, Kernel::MushSmooth, c.sets[i % 2], &p);
        }
        self.run(ctx, cmd, Kernel::MushApply, c.sets[n % 2], &p);
    }

    /// The rig's pose, step by step, into POS and NRM: core skin_gpu.cpp frame, in its order.
    fn stack(&self, ctx: &VkContext, cmd: vk::CommandBuffer, c: &Card) {
        let Some(pose) = &c.pose else { return };
        let (d, b) = (&*c.desc, &c.bufs);
        let mush = d.mush_iterations > 0;
        if mush && !c.bound {
            self.mush(ctx, cmd, c, 1);
        }
        // the points before the bones, only when they are others than the card holds
        let same = match (&c.base, &pose.base) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if let Some([points, normals]) = c.own.as_ref().filter(|_| !same) {
            // (with no base yet they hold the rest: kept before the first is written over it)
            if c.base.is_none() {
                copy(ctx, cmd, &b[REST], points);
                copy(ctx, cmd, &b[NORMAL], normals);
                barrier(ctx, cmd);
            }
            match &pose.base {
                Some(x) => send(ctx, cmd, &b[REST], bytemuck::cast_slice(&x.points)),
                None => copy(ctx, cmd, points, &b[REST]),
            }
            match &pose.base {
                Some(x) if !x.normals.is_empty() => send(ctx, cmd, &b[NORMAL], bytemuck::cast_slice(&x.normals)),
                _ => copy(ctx, cmd, normals, &b[NORMAL]),
            }
        }
        for (at, s) in pose.steps.iter().enumerate() {
            send(ctx, cmd, &b[PALETTE], bytemuck::cast_slice(&s.palette));
            send(ctx, cmd, &b[SHAPE_W], bytemuck::cast_slice(&s.shapes));
            send(ctx, cmd, &b[CAPSULES], bytemuck::cast_slice(&s.capsules));
            let mut start = s.flags & STEP_START != 0;
            if let Some(was) = &c.before {
                let held = c.stepped || at > 0;
                start |= !held;
                if !start {
                    let again = s.flags & STEP_AGAIN != 0;
                    for (now, was) in [&b[JX], &b[JV]].into_iter().zip(was) {
                        if again {
                            copy(ctx, cmd, was, now);
                        } else {
                            copy(ctx, cmd, now, was);
                        }
                    }
                }
            }
            barrier(ctx, cmd);
            let p = c.params();
            // (the frames before the last are there for the springs alone; those are at the end of the stack)
            self.run(ctx, cmd, Kernel::Skin, c.sets[0], &p);
            if mush {
                self.mush(ctx, cmd, c, 0);
            }
            if c.before.is_some() {
                let mut q = Params { mode: d.substeps.max(1), capsules: s.capsules.len() as u32, ..p };
                if start {
                    q.flags |= JIGGLE_START;
                }
                self.run(ctx, cmd, Kernel::Jiggle, c.sets[0], &q);
            }
            if at + 1 == pose.steps.len() && d.flags & RIG_FACE_NORMALS != 0 {
                self.run(ctx, cmd, Kernel::Normals, c.sets[0], &p);
            }
        }
    }

    /// The rig's last pose is on the card for `points_now`, drawn or not: before the frame that lays it.
    pub fn pose_now(&mut self, ctx: &VkContext, rig: u64) -> Result<(), String> {
        self.lay(ctx, vk::Buffer::null(), &[], &HashSet::from([rig]), false, |_| {}).map(|_| ())
    }

    /// The rig's points and normals as they lie on the card (x, y, z, 0 each): the last pose that was laid.
    pub fn points_now(&self, ctx: &VkContext, rig: u64) -> Result<(Vec<[f32; 4]>, Vec<[f32; 4]>), String> {
        let c = self.cards.get(&rig).filter(|c| c.stepped).ok_or("skinning: no pose laid")?;
        let n = c.desc.points as u64 * 16;
        let from = [(c.bufs[POS].buffer, 0, n), (c.bufs[NRM].buffer, 0, n)];
        let bytes = read_back(ctx, &from)?;
        let all: Vec<[f32; 4]> = bytes.chunks_exact(16).map(bytemuck::pod_read_unaligned).collect();
        let (p, q) = all.split_at(n as usize / 16);
        Ok((p.to_vec(), q.to_vec()))
    }
}

/// Runs of buffers (buffer, first byte, length) as they are now, one after another. Waited for, after all that is queued.
pub fn read_back(ctx: &VkContext, from: &[(vk::Buffer, u64, u64)]) -> Result<Vec<u8>, String> {
    let size: u64 = from.iter().map(|f| f.2).sum();
    let host = GpuBuffer::new(
        ctx,
        size,
        vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        false,
    )?;
    let done = ctx.submit_one_shot(|cmd| {
        barrier(ctx, cmd);
        let mut at = 0;
        for &(b, src_offset, size) in from {
            unsafe { ctx.device.cmd_copy_buffer(cmd, b, host.buffer, &[vk::BufferCopy { src_offset, dst_offset: at, size }]) };
            at += size;
        }
        barrier(ctx, cmd);
    });
    let out = done.and_then(|()| {
        if host.mapped.is_null() {
            return Err("read back: not mapped".to_string());
        }
        Ok(unsafe { std::slice::from_raw_parts(host.mapped, size as usize) }.to_vec())
    });
    host.destroy(ctx);
    out
}

/// Vertices from `first` as the card has them.
pub fn read_vertices(ctx: &VkContext, vertices: vk::Buffer, first: u32, count: u32) -> Result<Vec<GpuVertex>, String> {
    let unit = std::mem::size_of::<GpuVertex>() as u64;
    let bytes = read_back(ctx, &[(vertices, first as u64 * unit, count as u64 * unit)])?;
    Ok(bytes.chunks_exact(unit as usize).map(bytemuck::pod_read_unaligned).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    fn step(flags: u32, tag: f32) -> RigStep {
        RigStep { flags, palette: vec![[tag; 16]], shapes: vec![], capsules: vec![] }
    }

    fn block(lists: &[(usize, Vec<u32>)]) -> RigDesc {
        let mut d = RigDesc { points: 3, influences: 1, joints: 2, ..Default::default() };
        for (b, l) in lists {
            d.lists[*b] = (d.words.len() as u32, l.len() as u32);
            d.words.extend(l);
        }
        d
    }

    #[test]
    fn a_rig_that_names_what_it_has_not_got_is_not_sound() {
        let rest = (REST, vec![0; 12]);
        let w = (3, vec![1.0f32.to_bits(); 3]);
        assert!(block(&[rest.clone(), (2, vec![0, 1, 1]), w.clone()]).sound());
        assert!(!block(&[rest.clone(), (2, vec![0, 1, 2]), w.clone()]).sound(), "a third bone");
        assert!(!block(&[rest.clone(), (2, vec![0, 1]), w.clone()]).sound(), "a point without bones");
        let mut short = block(&[rest.clone(), (2, vec![0, 1, 1]), w.clone()]);
        short.lists[REST].0 = 12;
        assert!(!short.sound(), "a list past the block's end");
        let mut mush = block(&[rest.clone(), (2, vec![0, 1, 1]), w.clone(), (12, vec![0, 1, 2, 2]), (13, vec![1, 0])]);
        mush.mush_iterations = 4;
        assert!(mush.sound());
        let at = mush.lists[13].0 as usize;
        mush.words[at] = 3;
        assert!(!mush.sound(), "a neighbour that is no point");
    }

    #[test]
    fn a_rig_on_the_card_keeps_its_counts_here_and_not_its_lists() {
        let d = block(&[(REST, vec![0; 12]), (2, vec![0, 1, 1]), (3, vec![0; 3])]);
        let kept = d.without_words();
        assert!(kept.words.is_empty() && kept.lists == d.lists);
        assert_eq!((kept.key, kept.points, kept.influences, kept.joints, kept.flags), (d.key, d.points, d.influences, d.joints, d.flags));
        // a pose is still held against it
        let pose = |joints: usize| RigPose { steps: vec![RigStep { palette: vec![[0.0; 16]; joints], ..Default::default() }], ..Default::default() };
        assert!(pose(2).fits(&kept) && !pose(3).fits(&kept));
    }

    #[test]
    fn a_pose_sends_its_bones_alone() {
        // the character of the finish line: 30,000 points, 200 joints
        let p = RigPose { steps: vec![RigStep { palette: vec![[0.0; 16]; 200], ..Default::default() }], ..Default::default() };
        assert_eq!(p.bytes(), 12_800);
        assert_eq!(30_000 * std::mem::size_of::<GpuVertex>(), 960_000, "its vertices, which went up each picture");
    }

    #[test]
    fn the_steps_kept_begin_at_rest() {
        let long = Arc::new(RigPose { steps: (0..STEPS_MOST + 5).map(|i| step(0, i as f32)).collect(), ..Default::default() });
        let kept = springs_kept(long);
        assert_eq!((kept.steps.len(), kept.steps[0].flags, kept.steps[0].palette[0][0]), (STEPS_MOST, STEP_START, 5.0));
        let short = Arc::new(RigPose { steps: vec![step(0, 1.0)], ..Default::default() });
        assert!(Arc::ptr_eq(&short, &springs_kept(short.clone())));
    }

    #[test]
    fn every_triangle_is_found_from_each_of_its_corners() {
        let tris = [0u32, 1, 2, 2, 1, 3, 0, 9, 1];
        let (at, round) = rounds(4, &tris);
        assert_eq!(at, [0, 1, 3, 5, 6], "a triangle with a vertex that isn't there is left out");
        assert_eq!(&round[at[1] as usize..at[2] as usize], [[2, 0], [3, 2]]);
        // round a corner the triangle keeps its side: the normals agree
        let p = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::ONE];
        for t in tris[..6].chunks(3) {
            let n = (p[t[1] as usize] - p[t[0] as usize]).cross(p[t[2] as usize] - p[t[0] as usize]);
            for &v in t {
                let own = &round[at[v as usize] as usize..at[v as usize + 1] as usize];
                assert!(own.iter().any(|o| (p[o[0] as usize] - p[v as usize]).cross(p[o[1] as usize] - p[v as usize]).dot(n) > 0.0));
            }
        }
    }
}
