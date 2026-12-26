//! A clay's stroke on the card. The host (core/src/clay_card.h) sends what the stroke does as a list: buffers made and
//! let go, bytes written, the sculpt kernels run (core/shaders/sculpt/brick_*.comp) over the clay's bricks. The list goes
//! into one command buffer the queue runs ahead of the frame, and its end lays the bricks' meshes in the clay's own range
//! of gVertices and gIndices (brick_draw.comp), so the frame draws them as the one mesh the clay is. What the
//! host asks to have back it is given when it is done (`clay_answers`), and nothing here waits; whether a brick didn't fit comes a frame or two later (`refused`), and the host then shows the
//! stroke its own way.
//!
//! And the clay's free part while it is dragged (`carry`, surface_move.comp): the card keeps the vertices that may move as
//! they are at rest and how far each goes, and a move of the drag sends one map.
//!
//! Standard: Blender sculpts on the processor and sends the changed nodes. Ours are volume brushes, whose bricks are the
//! same work each, so they run on the card that draws them; the clay stays one mesh for everything else.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};

use ash::vk;

use crate::clay_answers::{self, Page};
use crate::mem::GpuBuffer;
use crate::pipeline_cache::{code_hash, KernelFiles};
use crate::vk_ctx::VkContext;

/// One line of the host's list (rostrum_rt_ffi.h RtClayOp).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClayOp {
    pub kind: u32,
    /// The buffer made, let go or written.
    pub id: u32,
    /// A kernel's buffers, in the order of its bindings; 0: none there.
    pub bind: [u32; BINDINGS],
    /// A kernel's workgroups.
    pub groups: u32,
    /// Where in the buffer the bytes go.
    pub at: u64,
    /// The size of a buffer made; the bytes written; a kernel's push constants.
    pub bytes: u64,
    /// Where those bytes begin in the list's data.
    pub data: u64,
}
const _: () = assert!(std::mem::size_of::<ClayOp>() == 72);

pub const MAKE: u32 = 0;
pub const FREE: u32 = 1;
pub const WRITE: u32 = 2;
/// Parts of buffer `id`, as the lines before leave them, for the host: `data` and `bytes` name the list of them, two u32
/// each (where in the buffer, how many bytes), and `groups` is the ticket it is asked for by (clay_answers.rs).
pub const READ: u32 = 3;
/// The first kernel; `KERNELS[kind - RUN]`.
pub const RUN: u32 = 4;

/// The bricks drawn, and the clay's range they are drawn in (RtClayDraw).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClayDraw {
    /// The buffers of the bricks' meshes and of the slots drawn (a u32 each), and how many; 0 bricks: the stroke is over.
    pub mesh: u32,
    pub list: u32,
    pub bricks: u32,
    /// The range, in the clay's own vertices and triangles.
    pub v_first: u32,
    pub v_room: u32,
    pub t_first: u32,
    pub t_room: u32,
    /// Round what is drawn.
    pub lo: [f32; 3],
    pub hi: [f32; 3],
}
const _: () = assert!(std::mem::size_of::<ClayDraw>() == 52);

/// Where a clay's free part is dragged to (RtClayMove).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClayMove {
    /// The drag's own number; 0: it is over, and the clay's vertices come as they are.
    pub key: u64,
    /// The clay's vertices that may move.
    pub first: u32,
    pub count: u32,
    /// Three rows: a turn or scale, and what is added.
    pub by: [[f32; 4]; 3],
    /// Round what is drawn.
    pub lo: [f32; 3],
    pub hi: [f32; 3],
}
const _: () = assert!(std::mem::size_of::<ClayMove>() == 88);

const BINDINGS: usize = 9;
const PIPES: usize = 9;
pub const KERNELS: [&[u8]; PIPES] = [
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_brick_dab.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_brick_commit.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_brick_extract.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_brick_level.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_brick_plane.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_plane_sum.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_brick_rise.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_brick_draw.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_surface_move.spv")),
];
/// Their files' names in the driver cache folder.
const NAMES: [&str; PIPES] = [
    "clay_brick_dab",
    "clay_brick_commit",
    "clay_brick_extract",
    "clay_brick_level",
    "clay_brick_plane",
    "clay_plane_sum",
    "clay_brick_rise",
    "clay_brick_draw",
    "clay_surface_move",
];
/// The hash of what kernel `key` is compiled from.
pub fn code(key: &str) -> Option<u64> {
    let i = NAMES.iter().position(|n| *n == key)?;
    Some(code_hash(crate::raster_pipes::LAID_OUT, &[KERNELS[i]]))
}

const DRAW: usize = 7;
const MOVE: usize = 8;
const PUSH_BYTES: u32 = 80;
/// What every device takes in a dispatch (maxComputeWorkGroupCount is at least 65535).
pub const MOST_GROUPS: u32 = 65535;
/// Indices a workgroup of brick_draw's second pass sees to.
const CLEARED: u32 = 64 * 16;
/// Vertices a workgroup of surface_move sees to.
const MOVED: u32 = 64 * 4;
/// Clays drawn from the card at once.
const MOST_CLAYS: usize = 16;
/// A clay's row in the counts: vertices, triangles, run over, 0.
const ROW: u64 = 16;
/// A device of this process has its kernels (`rt_clay_kernels`): a stroke begun before is the processor's.
static MADE: AtomicBool = AtomicBool::new(false);

/// Whether the kernels are made, for any thread.
pub fn made() -> bool {
    MADE.load(Ordering::Acquire)
}

const VERTEX: u64 = std::mem::size_of::<crate::types::GpuVertex>() as u64;
/// Bytes a list may bring in one frame, and one clay's buffers may take.
const MOST_DATA: u64 = 256 << 20;
/// Buffers let go are kept this long for the next stroke's, which are as big.
const KEPT_S: f32 = 10.0;
/// The least a buffer of the processor's is made for.
const LEAST_SPARE: u64 = 1 << 20;
/// ... and a pool of descriptor sets.
const LEAST_SETS: u64 = 16;

/// The parts of its buffer a READ line asks for: (first byte, bytes). Its list lies inside `data`.
fn parts_of<'a>(op: &ClayOp, data: &'a [u8]) -> impl Iterator<Item = (u64, u64)> + 'a {
    let word = |b: &[u8]| u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    data[op.data as usize..(op.data + op.bytes) as usize].chunks_exact(8).map(move |p| (word(&p[..4]), word(&p[4..])))
}

/// These lines never run: whoever waits for what they read back is told.
pub fn lose(ops: &[ClayOp]) {
    if ops.iter().any(|o| o.kind == READ) {
        clay_answers::lost(ops.iter().filter(|o| o.kind == READ).map(|o| o.groups));
    }
}

/// Whether every line of a list can be run: its bytes there, its buffers known (`held`, or made in the list) and long
/// enough, its groups within the device's.
pub fn sound(ops: &[ClayOp], data: &[u8], held: &HashMap<u32, u64>, most: u64) -> bool {
    let mut sizes = held.clone();
    let inside = |op: &ClayOp| op.data.checked_add(op.bytes).is_some_and(|end| end <= data.len() as u64);
    ops.iter().all(|op| match op.kind {
        MAKE => op.id != 0 && op.bytes > 0 && op.bytes <= most && sizes.insert(op.id, op.bytes).is_none(),
        FREE => true,
        WRITE => {
            op.bytes > 0
                && op.bytes % 4 == 0
                && op.at % 4 == 0
                && inside(op)
                && sizes.get(&op.id).is_some_and(|&n| op.at.checked_add(op.bytes).is_some_and(|end| end <= n))
        }
        READ => {
            op.groups > 0
                && op.bytes > 0
                && op.bytes % 8 == 0
                && inside(op)
                && sizes.get(&op.id).is_some_and(|&n| parts_of(op, data).all(|(at, len)| len > 0 && len % 4 == 0 && at % 4 == 0 && at + len <= n))
                && parts_of(op, data).map(|p| p.1).sum::<u64>() <= MOST_DATA
        }
        k if ((RUN as usize)..(RUN as usize + DRAW)).contains(&(k as usize)) => {
            op.groups > 0
                && op.groups <= MOST_GROUPS
                && op.bytes > 0
                && op.bytes % 4 == 0
                && op.bytes <= PUSH_BYTES as u64
                && inside(op)
                && op.bind.iter().all(|b| *b == 0 || sizes.contains_key(b))
        }
        _ => false,
    })
}

/// Which lines of a list wait for the ones before them. Kernels of one kind in a row don't: a dab's runs of bricks
/// are apart, and so are its symmetric copies laid together, and none reads what another writes. Bytes written wait for a
/// kernel, and for bytes into the same buffer that may lie where they go (a buffer written from its beginning on, part after part, has none).
pub fn waits(ops: &[ClayOp]) -> Vec<bool> {
    let mut last: Option<u32> = None;
    let mut wrote: HashMap<u32, u64> = HashMap::new(); // how far, by buffer
    ops.iter()
        .map(|op| {
            if op.kind == MAKE || op.kind == FREE {
                return false;
            }
            let wait = match last {
                None => false,
                Some(k) => k != op.kind || (k == WRITE && wrote.get(&op.id).is_some_and(|end| op.at < *end)),
            };
            if wait {
                wrote.clear();
            }
            if op.kind == WRITE {
                wrote.insert(op.id, op.at + op.bytes);
            }
            last = Some(op.kind);
            wait
        })
        .collect()
}

/// The triangles `first..first + room` of a mesh's indices, made ones that aren't there.
fn emptied(indices: &mut [u32], (first, room): (u32, u32)) {
    let (from, to) = (first as usize * 3, (first as usize + room as usize) * 3);
    if let Some(t) = indices.get_mut(from..to) {
        t.fill(0);
    }
}

/// One clay's stroke.
struct Card {
    row: usize,
    bufs: HashMap<u32, GpuBuffer>,
    ops: Vec<ClayOp>,
    data: Vec<u8>,
    draw: ClayDraw,
    /// The clay's triangles its bricks were last laid over (first, room).
    laid: Option<(u32, u32)>,
    /// To be drawn again: its bricks changed, or its range was written over.
    due: bool,
    refused: bool,
    /// Why it couldn't be shown whole, already in the log.
    told: std::cell::Cell<bool>,
}

impl Card {
    /// Its buffers' sizes: those of the lines not run yet count as there.
    fn held(&self) -> HashMap<u32, u64> {
        let mut held: HashMap<u32, u64> = self.bufs.iter().map(|(k, b)| (*k, b.size)).collect();
        held.extend(self.ops.iter().filter(|o| o.kind == MAKE).map(|o| (o.id, o.bytes)));
        held
    }

    fn queue(&mut self, ops: &[ClayOp], data: &[u8]) {
        let from = self.data.len() as u64;
        self.data.extend_from_slice(data);
        self.ops.extend(ops.iter().map(|o| ClayOp { data: o.data + from, ..*o }));
    }

    /// Nothing more of the stroke runs here, and whoever waits for it is told.
    fn refuse(&mut self) {
        self.refused = true;
        lose(&self.ops);
        self.ops.clear();
        self.data.clear();
        self.draw = ClayDraw::default();
    }
}

/// Where a clay's bricks are drawn: gVertices, gIndices, and the clay's first of each there.
type Meshes = (vk::Buffer, vk::Buffer, (u32, u32));

/// One clay's free part, dragged.
struct Carried {
    key: u64,
    first: u32,
    count: u32,
    /// Those vertices at rest, and how far each goes.
    rest: GpuBuffer,
    weight: GpuBuffer,
    /// `weight`'s, till the first move is laid: `rest` is copied then, from where the clay lies.
    begun: Vec<u32>,
    /// The triangles on them (first, count).
    tris: Vec<(u32, u32)>,
    by: [[f32; 4]; 3],
    due: bool,
    /// The last move could not be laid.
    lost: bool,
}

/// What the card said of a clay's bricks (brick_draw.comp's counts): the vertices and triangles they have, 1 = one ran
/// over its slot, 2 = they ran over the clay's range.
const SLOT_OVER: u32 = 1;

/// What a command buffer still reads.
enum Old {
    Buffer(GpuBuffer),
    Bytes(GpuBuffer),
    Sets(Sets),
}

/// A pool of descriptors, and how many sets it has room for.
type Sets = (vk::DescriptorPool, u32);

/// What each list needs once and the next one again: asked for anew they are most of a small list's time (60 a second).
#[derive(Default)]
struct Spare {
    /// The processor's, that a list's bytes go over in.
    bytes: Vec<(std::time::Instant, GpuBuffer)>,
    /// The processor's, that what a list reads back comes in.
    pages: Vec<(std::time::Instant, GpuBuffer)>,
    sets: Vec<(std::time::Instant, Sets)>,
}

/// The smallest of them with room for `need` taken out; none is made for less than `least`. One many times larger stays: in
/// use for every small list it would never be let go.
fn fitting<T>(spare: &mut Vec<(std::time::Instant, T)>, need: u64, least: u64, room: impl Fn(&T) -> u64) -> Option<T> {
    let most = need.max(least).next_power_of_two().saturating_mul(4);
    let at = (0..spare.len()).filter(|i| (need..=most).contains(&room(&spare[*i].1))).min_by_key(|i| room(&spare[*i].1))?;
    Some(spare.swap_remove(at).1)
}

/// Those not used for a while.
fn stale<T>(spare: &mut Vec<(std::time::Instant, T)>, after: f32) -> Vec<T> {
    let (stay, go): (Vec<_>, Vec<_>) = std::mem::take(spare).into_iter().partition(|s| s.0.elapsed().as_secs_f32() < after);
    *spare = stay;
    go.into_iter().map(|s| s.1).collect()
}

impl Spare {
    fn bytes(&mut self, ctx: &VkContext, need: u64) -> Result<GpuBuffer, String> {
        if let Some(b) = fitting(&mut self.bytes, need, LEAST_SPARE, |b| b.size) {
            return Ok(b);
        }
        let plain = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        GpuBuffer::new(ctx, need.max(LEAST_SPARE).next_power_of_two(), vk::BufferUsageFlags::TRANSFER_SRC, plain, false)
    }

    fn page(&mut self, ctx: &VkContext, need: u64) -> Result<GpuBuffer, String> {
        fitting(&mut self.pages, need, LEAST_SPARE, |b| b.size).map_or_else(|| readable(ctx, need.max(LEAST_SPARE).next_power_of_two()), Ok)
    }

    fn sets(&mut self, ctx: &VkContext, need: u32) -> Result<Sets, String> {
        if let Some(s) = fitting(&mut self.sets, u64::from(need), LEAST_SETS, |s| u64::from(s.1)) {
            return Ok(s);
        }
        let n = need.max(LEAST_SETS as u32).next_power_of_two();
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(n * BINDINGS as u32)];
        unsafe { ctx.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(n).pool_sizes(&sizes), None) }
            .map(|p| (p, n))
            .map_err(|e| format!("clay's buffers bound: {e}"))
    }

    /// The card is done with it.
    fn back(&mut self, ctx: &VkContext, sets: Sets) {
        match unsafe { ctx.device.reset_descriptor_pool(sets.0, vk::DescriptorPoolResetFlags::empty()) } {
            Ok(()) => self.sets.push((std::time::Instant::now(), sets)),
            Err(_) => unsafe { ctx.device.destroy_descriptor_pool(sets.0, None) },
        }
    }

    fn empty(&self) -> bool {
        self.bytes.is_empty() && self.pages.is_empty() && self.sets.is_empty()
    }

    /// What wasn't used for `after` seconds is let go.
    fn trim(&mut self, ctx: &VkContext, after: f32) {
        for b in stale(&mut self.bytes, after).into_iter().chain(stale(&mut self.pages, after)) {
            b.destroy(ctx);
        }
        for (pool, _) in stale(&mut self.sets, after) {
            unsafe { ctx.device.destroy_descriptor_pool(pool, None) };
        }
    }
}

pub struct ClayCards {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    /// Null until `ready`.
    pipes: [vk::Pipeline; PIPES],
    /// They are being made on a thread of their own.
    making: Option<std::thread::JoinHandle<Result<[vk::Pipeline; PIPES], String>>>,
    /// That thread has nothing left to make.
    done: std::sync::Arc<AtomicBool>,
    /// For a binding with no buffer.
    none: GpuBuffer,
    /// A row a clay on the card, and the same where the processor reads it.
    counts: GpuBuffer,
    said: GpuBuffer,
    clays: HashMap<u64, Card>,
    carried: HashMap<u64, Carried>,
    old: Vec<(u64, Old)>,
    kept: Vec<(std::time::Instant, GpuBuffer)>,
    spare: Spare,
    /// No stroke is expected (`rest`): what one lets go of is kept for none.
    resting: bool,
    /// What the lists read back, until it was asked for: also past the stroke's end.
    pages: Vec<(GpuBuffer, std::sync::Arc<Page>)>,
}

fn storage(ctx: &VkContext, size: u64) -> Result<GpuBuffer, String> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
    GpuBuffer::new(ctx, size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)
}

/// Memory of the processor's, quick to read, that the card copies into.
fn readable(ctx: &VkContext, size: u64) -> Result<GpuBuffer, String> {
    let plain = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let make = |props| GpuBuffer::new(ctx, size, vk::BufferUsageFlags::TRANSFER_DST, props, false);
    make(plain | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|_| make(plain))
}

fn pipeline(device: &ash::Device, cache: vk::PipelineCache, layout: vk::PipelineLayout, spv: &[u8]) -> Result<vk::Pipeline, String> {
    let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
        .map_err(|e| format!("clay kernel: {e}"))?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let made = unsafe {
        device.create_compute_pipelines(cache, &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
    };
    unsafe { device.destroy_shader_module(module, None) };
    made.map(|p| p[0]).map_err(|(_, e)| format!("clay kernel: {e}"))
}

/// All of them, each read back from its own file or compiled into it. None is left behind when one fails.
fn pipelines(device: &ash::Device, layout: vk::PipelineLayout, files: &KernelFiles) -> Result<[vk::Pipeline; PIPES], String> {
    let mut pipes = [vk::Pipeline::null(); PIPES];
    for (k, (name, spv)) in NAMES.iter().zip(KERNELS).enumerate() {
        match files.with_cache(device, name, |cache| pipeline(device, cache, layout, spv)) {
            Ok(p) => pipes[k] = p,
            Err(e) => {
                pipes.iter().for_each(|p| unsafe { device.destroy_pipeline(*p, None) });
                return Err(e);
            }
        }
    }
    Ok(pipes)
}

/// All that ran before is seen by all that comes after.
fn barrier(ctx: &VkContext, cmd: vk::CommandBuffer) {
    let all = vk::PipelineStageFlags2::ALL_COMMANDS;
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(all)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(all)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
    unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

/// What was copied is there for the processor, before anything after it.
fn seen_by_host(ctx: &VkContext, cmd: vk::CommandBuffer) {
    let copy = vk::PipelineStageFlags2::TRANSFER;
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(copy)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST | copy)
        .dst_access_mask(vk::AccessFlags2::HOST_READ | vk::AccessFlags2::TRANSFER_WRITE)];
    unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
}

impl ClayCards {
    /// Its kernels are made aside, and nothing runs on it until they are `done`.
    pub fn new(ctx: &VkContext, files: KernelFiles) -> Result<Self, String> {
        let none = storage(ctx, 16)?;
        let rows = MOST_CLAYS as u64 * ROW;
        let counts = match storage(ctx, rows) {
            Ok(b) => b,
            Err(e) => {
                none.destroy(ctx);
                return Err(e);
            }
        };
        let said = GpuBuffer::new(
            ctx,
            rows,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        );
        let said = match said {
            Ok(b) => b,
            Err(e) => {
                none.destroy(ctx);
                counts.destroy(ctx);
                return Err(e);
            }
        };
        said.write_mapped(&vec![0u8; rows as usize]);
        let mut me = ClayCards {
            dsl: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipes: [vk::Pipeline::null(); PIPES],
            making: None,
            done: Default::default(),
            none,
            counts,
            said,
            clays: HashMap::new(),
            carried: HashMap::new(),
            old: Vec::new(),
            kept: Vec::new(),
            spare: Spare::default(),
            resting: false,
            pages: Vec::new(),
        };
        let made = (|| -> Result<(), String> {
            let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..BINDINGS as u32)
                .map(|b| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(b)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect();
            let said = |e: vk::Result| format!("clay on the card: {e}");
            unsafe {
                me.dsl = ctx
                    .device
                    .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                    .map_err(said)?;
                let layouts = [me.dsl];
                let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(PUSH_BYTES)];
                me.layout = ctx
                    .device
                    .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&push), None)
                    .map_err(said)?;
            }
            let (device, layout, done) = (ctx.device.clone(), me.layout, me.done.clone());
            let aside = std::thread::Builder::new().name("rostrum-rt-clay".into());
            me.making = Some(aside.spawn(move || {
                let from = std::time::Instant::now();
                let made = pipelines(&device, layout, &files);
                if crate::renderer::perf_info_on() {
                    eprintln!("perf-info 3d rt.clay_kernels {:.1} ms aside", from.elapsed().as_secs_f64() * 1000.0);
                }
                done.store(true, Ordering::Release);
                match &made {
                    Ok(_) => MADE.store(true, Ordering::Release),
                    Err(e) => eprintln!("[rostrum-rt] {e}; clay strokes are the processor's"),
                }
                made
            }).map_err(|e| format!("clay kernels' thread: {e}"))?);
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

    /// Whether `ready` has nothing to wait for.
    pub fn done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// Its kernels are there when this returns.
    pub fn ready(&mut self) -> Result<(), String> {
        if let Some(t) = self.making.take() {
            self.pipes = t.join().unwrap_or_else(|_| Err("clay kernels: compiling panicked".into()))?;
        }
        Ok(())
    }

    /// The device is idle. (A null handle is nothing to destroy.)
    pub fn destroy(mut self, ctx: &VkContext) {
        let _ = self.ready(); // (what is being made still needs the layout)
        for (_, c) in self.clays.drain() {
            lose(&c.ops);
            for (_, b) in c.bufs {
                b.destroy(ctx);
            }
        }
        for (_, c) in self.carried.drain() {
            c.rest.destroy(ctx);
            c.weight.destroy(ctx);
        }
        for (_, o) in self.old.drain(..) {
            Self::drop_old(ctx, o);
        }
        for (_, b) in self.kept.drain(..) {
            b.destroy(ctx);
        }
        for (b, page) in self.pages.drain(..) {
            clay_answers::settle(&page);
            b.destroy(ctx);
        }
        self.spare.trim(ctx, 0.0);
        for b in [self.none, self.counts, self.said] {
            b.destroy(ctx);
        }
        unsafe {
            for p in self.pipes {
                ctx.device.destroy_pipeline(p, None);
            }
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
        }
    }

    fn drop_old(ctx: &VkContext, o: Old) {
        match o {
            Old::Buffer(b) | Old::Bytes(b) => b.destroy(ctx),
            Old::Sets((p, _)) => unsafe { ctx.device.destroy_descriptor_pool(p, None) },
        }
    }

    pub fn held_bytes(&self) -> u64 {
        let live: u64 = self.clays.values().flat_map(|c| c.bufs.values()).map(|b| b.size).sum();
        let old: u64 = self.old.iter().map(|o| if let Old::Buffer(b) = &o.1 { b.size } else { 0 }).sum();
        let carried: u64 = self.carried.values().map(|c| c.rest.size + c.weight.size).sum();
        live + carried + old + self.kept.iter().map(|k| k.1.size).sum::<u64>()
    }

    /// The clay `id`'s next lines, and what is drawn after them. False: they can't be run, and nothing of it is drawn
    /// from here on.
    pub fn take(&mut self, ctx: &VkContext, id: u64, ops: &[ClayOp], data: &[u8], draw: &ClayDraw) -> bool {
        if draw.bricks == 0 {
            lose(ops);
            self.stroke_over(ctx, id); // the range is the processor's again: its triangles come as a patch
            return true;
        }
        self.resting = false;
        if !self.clays.contains_key(&id) {
            let Some(row) = (0..MOST_CLAYS).find(|r| self.clays.values().all(|c| c.row != *r)) else {
                lose(ops);
                return false;
            };
            self.begin(id, row);
        }
        let Some(c) = self.clays.get_mut(&id) else { return false };
        let mut held = c.held();
        let fits = c.data.len() + data.len() <= MOST_DATA as usize && sound(ops, data, &held, ctx.max_storage_buffer_range);
        held.extend(ops.iter().filter(|o| o.kind == MAKE).map(|o| (o.id, o.bytes)));
        let shown = draw.bricks <= MOST_GROUPS
            && draw.t_room.div_ceil(CLEARED / 3) < MOST_GROUPS
            && held.contains_key(&draw.mesh)
            && held.get(&draw.list).is_some_and(|&n| n >= draw.bricks as u64 * 4);
        if !fits || !shown {
            eprintln!(
                "[rostrum-rt] a clay's stroke isn't the card's: {}",
                if fits { format!("{} bricks in a range of {} vertices, {} triangles", draw.bricks, draw.v_room, draw.t_room) } else { "its list can't be run".into() }
            );
            lose(ops);
            c.refuse();
            return false;
        }
        c.queue(ops, data);
        c.due |= c.draw != *draw || !ops.is_empty();
        if (c.draw.t_first, c.draw.t_room) != (draw.t_first, draw.t_room) {
            c.laid = None; // the host's triangles come over the range they were in
        }
        c.draw = *draw;
        true
    }

    fn begin(&mut self, id: u64, row: usize) {
        let card = Card { row, bufs: HashMap::new(), ops: Vec::new(), data: Vec::new(), draw: ClayDraw::default(), laid: None, due: false, refused: false, told: std::cell::Cell::new(false) };
        self.clays.insert(id, card);
        self.hush(row);
    }

    /// The clay's next lines run now, with those that waited for a picture: someone waits for what they read back, and no
    /// picture may come. What is drawn after them is told as ever (`take`). False: they can't be run.
    pub fn run_now(&mut self, ctx: &VkContext, id: u64, ops: &[ClayOp], data: &[u8]) -> bool {
        self.sweep(ctx);
        if !self.clays.contains_key(&id) {
            let Some(row) = (0..MOST_CLAYS).find(|r| self.clays.values().all(|c| c.row != *r)) else {
                lose(ops);
                return false;
            };
            self.begin(id, row);
        }
        let Some(c) = self.clays.get_mut(&id) else { return false };
        if c.refused || c.data.len() + data.len() > MOST_DATA as usize || !sound(ops, data, &c.held(), ctx.max_storage_buffer_range) {
            lose(ops);
            c.refuse();
            return false;
        }
        c.queue(ops, data);
        let (ops, data) = (std::mem::take(&mut c.ops), std::mem::take(&mut c.data));
        c.due |= c.draw.bricks > 0;
        match self.run_list(ctx, id, &ops, &data, None) {
            Ok(_) => true,
            Err(e) => {
                eprintln!("[rostrum-rt] a clay's stroke read back from the card: {e}");
                lose(&ops);
                if let Some(c) = self.clays.get_mut(&id) {
                    c.refuse();
                }
                false
            }
        }
    }

    /// What the card said of an earlier stroke in this row is forgotten.
    fn hush(&self, row: usize) {
        unsafe { std::ptr::write_bytes(self.said.mapped.add(row * ROW as usize), 0, ROW as usize) };
    }

    /// Whether a clay's stroke couldn't be shown whole: a brick ran over its slot, no memory. And the vertices and
    /// triangles its bricks have, by the last picture the card finished: the host keeps the clay's range ahead of them.
    pub fn refused(&self, id: u64) -> (bool, [u32; 2]) {
        let Some(c) = self.clays.get(&id) else { return (false, [0; 2]) };
        let mut said = [0u32; 4];
        unsafe {
            let from = self.said.mapped.add(c.row * ROW as usize) as *const u32;
            for (i, w) in said.iter_mut().enumerate() {
                *w = std::ptr::read_volatile(from.add(i));
            }
        }
        if c.draw.bricks == 0 {
            return (c.refused, [0; 2]);
        }
        let [v, t, over, _] = said;
        if over != 0 && !c.told.replace(true) {
            eprintln!(
                "[rostrum-rt] a clay's stroke: {}: {} bricks of {v} vertices, {t} triangles in a range of {}, {}",
                if over & SLOT_OVER != 0 { "a brick has more than its slot takes, so it isn't the card's from here on" } else { "its range is too small and grows" },
                c.draw.bricks,
                c.draw.v_room,
                c.draw.t_room
            );
        }
        (c.refused || over & SLOT_OVER != 0, [v, t])
    }

    /// The clay is gone from the scene.
    pub fn forget(&mut self, ctx: &VkContext, id: u64) {
        self.stroke_over(ctx, id);
        self.put_down(ctx, id);
    }

    /// The clay's free part drawn where `m` has it, from the next frame on. `weight`: how far each of its vertices goes
    /// (65535: all the way), and `tris` the triangles on them; both read when the drag is a new one, which finds the clay
    /// lying at rest. False: the card can't, and the host sends the vertices moved.
    pub fn carry(&mut self, ctx: &VkContext, id: u64, m: &ClayMove, weight: &[u16], tris: &[(u32, u32)]) -> bool {
        if !self.carried.get(&id).is_some_and(|c| c.key == m.key) {
            self.put_down(ctx, id);
            let bytes = u64::from(m.count) * VERTEX;
            if weight.len() != m.count as usize || m.count == 0 || m.count.div_ceil(MOVED) > MOST_GROUPS || bytes > ctx.max_storage_buffer_range {
                return false;
            }
            let begun: Vec<u32> = weight.chunks(2).map(|w| u32::from(w[0]) | w.get(1).map_or(0, |b| u32::from(*b) << 16)).collect();
            let made = self.make(ctx, bytes).and_then(|rest| match self.make(ctx, begun.len() as u64 * 4) {
                Ok(weight) => Ok((rest, weight)),
                Err(e) => {
                    self.kept.push((std::time::Instant::now(), rest));
                    Err(e)
                }
            });
            let (rest, weight) = match made {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("[rostrum-rt] a clay's free part is moved by the host: {e}");
                    return false;
                }
            };
            let c = Carried { key: m.key, first: m.first, count: m.count, rest, weight, begun, tris: tris.to_vec(), by: m.by, due: true, lost: false };
            self.carried.insert(id, c);
            self.resting = false;
            return true;
        }
        let Some(c) = self.carried.get_mut(&id) else { return false };
        if c.lost {
            self.put_down(ctx, id);
            return false;
        }
        c.by = m.by;
        c.due = true;
        true
    }

    /// The clay's drag is over.
    pub fn put_down(&mut self, ctx: &VkContext, id: u64) {
        if let Some(c) = self.carried.remove(&id) {
            let last = ctx.last_upload();
            self.old.extend([c.rest, c.weight].map(|b| (last, Old::Buffer(b))));
        }
    }

    /// The clay lies where its drag has it, not as the host sent it.
    pub fn carries(&self, id: u64) -> bool {
        self.carried.contains_key(&id)
    }

    /// The clay's triangles that moved with its last picture (first, count).
    pub fn written(&self, id: u64) -> Vec<(u32, u32)> {
        self.laid(id).into_iter().chain(self.carried.get(&id).into_iter().flat_map(|c| c.tris.iter().copied())).collect()
    }

    /// The clay's stroke is over.
    fn stroke_over(&mut self, ctx: &VkContext, id: u64) {
        if let Some(c) = self.clays.remove(&id) {
            lose(&c.ops);
            let last = ctx.last_upload();
            self.old.extend(c.bufs.into_values().map(|b| (last, Old::Buffer(b))));
        }
    }

    /// The buffers of vertices and indices were laid out or written anew: every clay is drawn again.
    pub fn drawn_over(&mut self) {
        for c in self.clays.values_mut() {
            c.due |= c.draw.bricks > 0;
        }
        for c in self.carried.values_mut() {
            c.due = true;
        }
    }

    /// The clays whose bricks are drawn, and those dragged.
    pub fn drawn(&self) -> Vec<u64> {
        let strokes = self.clays.iter().filter(|(_, c)| c.draw.bricks > 0 && !c.refused).map(|(id, _)| *id);
        strokes.chain(self.carried.keys().copied()).collect()
    }

    /// Bricks a clay's place holds are none of its own triangles: `indices`, read from there, have none in the range, as
    /// the host has them.
    pub fn without_bricks(&self, id: u64, indices: &mut [u32]) {
        if let Some(laid) = self.laid(id) {
            emptied(indices, laid);
        }
    }

    /// The clay's triangles its bricks lie over (first, room).
    pub fn laid(&self, id: u64) -> Option<(u32, u32)> {
        self.clays.get(&id).and_then(|c| c.laid)
    }

    pub fn due(&self) -> bool {
        self.clays.values().any(|c| c.due || !c.ops.is_empty()) || self.carried.values().any(|c| c.due)
    }

    /// Asked at every frame, with a stroke or without: what the last ones left goes when its time is over.
    pub fn tidy(&mut self, ctx: &VkContext) {
        if !(self.old.is_empty() && self.kept.is_empty() && self.pages.is_empty() && self.spare.empty()) {
            self.sweep(ctx);
        }
    }

    /// What is no longer read is let go.
    fn sweep(&mut self, ctx: &VkContext) {
        if !self.old.is_empty() {
            ctx.reclaim_uploads(false);
            let still = ctx.oldest_upload().unwrap_or(u64::MAX);
            for (at, o) in std::mem::take(&mut self.old) {
                if at >= still {
                    self.old.push((at, o));
                    continue;
                }
                match o {
                    Old::Buffer(b) if b.size >= 1 << 20 => self.kept.push((std::time::Instant::now(), b)),
                    Old::Bytes(b) => self.spare.bytes.push((std::time::Instant::now(), b)),
                    Old::Sets(s) => self.spare.back(ctx, s),
                    o => Self::drop_old(ctx, o),
                }
            }
        }
        let (go, stay): (Vec<_>, Vec<_>) = std::mem::take(&mut self.pages).into_iter().partition(|p| clay_answers::done_with(&p.1));
        self.pages = stay;
        self.spare.pages.extend(go.into_iter().map(|(b, _)| (std::time::Instant::now(), b)));
        let after = if self.resting { 0.0 } else { KEPT_S };
        for b in stale(&mut self.kept, after) {
            b.destroy(ctx);
        }
        self.spare.trim(ctx, after);
    }

    /// Every buffer kept for the next stroke is let go, and until that one begins those still read as soon as they aren't:
    /// nobody sculpts, or (`now`) the card's memory is wanted for something else, and the lists already sent are waited for.
    /// Whether something is left that they read: the next frame lets go of it (`tidy`).
    pub fn rest(&mut self, ctx: &VkContext, now: bool) -> bool {
        self.resting = true;
        if now && !self.old.is_empty() {
            ctx.reclaim_uploads(true);
        }
        self.sweep(ctx);
        !(self.old.is_empty() && self.pages.is_empty())
    }

    fn make(&mut self, ctx: &VkContext, size: u64) -> Result<GpuBuffer, String> {
        if let Some(i) = self.kept.iter().position(|k| k.1.size == size.max(16)) {
            return Ok(self.kept.swap_remove(i).1);
        }
        if size > ctx.vram_free_headroom() {
            for (_, b) in self.kept.drain(..) {
                b.destroy(ctx);
            }
        }
        if size > ctx.vram_free_headroom() && !self.old.is_empty() {
            // what was given back stands there till the lists that read it have run: waited for, a few ms, before the stroke
            // is lost for want of it
            ctx.reclaim_uploads(true);
            self.sweep(ctx);
            for (_, b) in self.kept.drain(..) {
                b.destroy(ctx);
            }
        }
        if size > ctx.vram_free_headroom() {
            return Err(format!("no room on the card for {size} bytes"));
        }
        storage(ctx, size)
    }

    /// What the strokes did since the last frame, and their bricks into `vertices` and `indices` where `place` says
    /// their mesh lies (its first vertex and index); the clays dragged, where they are now. The meshes drawn anew.
    pub fn run(
        &mut self,
        ctx: &VkContext,
        vertices: vk::Buffer,
        indices: vk::Buffer,
        place: impl Fn(u64) -> Option<(u32, u32)>,
    ) -> Vec<u64> {
        self.sweep(ctx);
        let mut drawn = Vec::new();
        let ids: Vec<u64> = self.clays.iter().filter(|(_, c)| c.due || !c.ops.is_empty()).map(|(id, _)| *id).collect();
        for id in ids {
            let Some(at) = place(id) else { continue }; // drawn by nothing yet: once it is
            match self.run_one(ctx, id, vertices, indices, at) {
                Ok(true) => drawn.push(id),
                Ok(false) => {}
                Err(e) => {
                    eprintln!("[rostrum-rt] a clay's stroke on the card: {e}");
                    if let Some(c) = self.clays.get_mut(&id) {
                        c.refused = true;
                        c.due = false;
                    }
                }
            }
        }
        let moved: Vec<u64> = self.carried.iter().filter(|(_, c)| c.due).map(|(id, _)| *id).collect();
        for id in moved {
            let Some((v, _)) = place(id) else { continue };
            let laid = self.lay_carried(ctx, id, vertices, v);
            let Some(c) = self.carried.get_mut(&id) else { continue };
            c.due = false;
            match laid {
                Ok(()) => {
                    c.begun = Vec::new();
                    drawn.push(id);
                }
                Err(e) => {
                    eprintln!("[rostrum-rt] a clay's free part on the card: {e}");
                    c.lost = true;
                }
            }
        }
        drawn
    }

    /// A clay's free part where its drag has it, into `vertices`, where the clay's first is `v`.
    fn lay_carried(&mut self, ctx: &VkContext, id: u64, vertices: vk::Buffer, v: u32) -> Result<(), String> {
        let Some(c) = self.carried.get(&id) else { return Ok(()) };
        let mut row = [self.none.buffer; BINDINGS];
        (row[0], row[1], row[2]) = (c.rest.buffer, c.weight.buffer, vertices);
        let words: &[u8] = bytemuck::cast_slice(&c.begun);
        let staging = if words.is_empty() {
            None
        } else {
            let plain = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let s = GpuBuffer::new(ctx, words.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, plain, false)?;
            s.write_mapped(words);
            Some(s)
        };
        let (pool, sets) = match Self::bind(&mut self.spare, self.dsl, ctx, &[row]) {
            Ok(b) => b,
            Err(e) => {
                staging.into_iter().for_each(|s| s.destroy(ctx));
                return Err(e);
            }
        };
        let (d, at) = (&ctx.device, v + c.first);
        let mut push = [0u32; 14];
        for (to, from) in push.iter_mut().zip(c.by.iter().flatten()) {
            *to = from.to_bits();
        }
        (push[12], push[13]) = (at, c.count);
        let fresh = staging.as_ref().map(|s| s.buffer);
        let queued = ctx.submit_ahead(staging, |cmd| unsafe {
            barrier(ctx, cmd); // the frames before are done with what is written, and what was sent lies there
            if let Some(from) = fresh {
                d.cmd_copy_buffer(cmd, from, c.weight.buffer, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: words.len() as u64 }]);
                let rest = vk::BufferCopy { src_offset: u64::from(at) * VERTEX, dst_offset: 0, size: u64::from(c.count) * VERTEX };
                d.cmd_copy_buffer(cmd, vertices, c.rest.buffer, &[rest]);
                barrier(ctx, cmd);
            }
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipes[MOVE]);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &sets, &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
            d.cmd_dispatch(cmd, c.count.div_ceil(MOVED), 1, 1);
            barrier(ctx, cmd);
        });
        match queued {
            Ok(()) => {
                self.old.push((ctx.last_upload(), Old::Sets(pool)));
                Ok(())
            }
            Err(e) => {
                Self::drop_old(ctx, Old::Sets(pool));
                Err(e)
            }
        }
    }

    fn run_one(&mut self, ctx: &VkContext, id: u64, vertices: vk::Buffer, indices: vk::Buffer, at: (u32, u32)) -> Result<bool, String> {
        let Some(c) = self.clays.get_mut(&id) else { return Ok(false) };
        let (ops, data) = (std::mem::take(&mut c.ops), std::mem::take(&mut c.data));
        c.due = false;
        let ran = if c.refused { Err(None) } else { self.run_list(ctx, id, &ops, &data, Some((vertices, indices, at))).map_err(Some) };
        match ran {
            Ok(draws) => Ok(draws),
            Err(why) => {
                lose(&ops);
                why.map_or(Ok(false), Err)
            }
        }
    }

    /// The list run, and the bricks drawn into `to` (None: no picture is made).
    fn run_list(&mut self, ctx: &VkContext, id: u64, ops: &[ClayOp], data: &[u8], to: Option<Meshes>) -> Result<bool, String> {
        let Some(c) = self.clays.get(&id) else { return Ok(false) };
        let (draw, row) = (c.draw, c.row);
        // (`run_now` may have let go of the list last drawn: the next `take` names the new one)
        let there = |b: u32| c.bufs.contains_key(&b) || ops.iter().any(|o| o.kind == MAKE && o.id == b);
        let to = to.filter(|_| draw.bricks > 0 && there(draw.mesh) && there(draw.list));
        let draws = to.is_some();
        let runs = ops.iter().any(|o| o.kind >= WRITE);
        // what the list gives back before it does anything is no line's of its own: gone before the new ones are made
        let last = ctx.last_upload();
        if let Some(c) = self.clays.get_mut(&id) {
            for o in ops.iter().take_while(|o| o.kind == FREE) {
                self.old.extend(c.bufs.remove(&o.id).map(|b| (last, Old::Buffer(b))));
            }
        }
        for o in ops.iter().filter(|o| o.kind == MAKE) {
            let b = self.make(ctx, o.bytes)?;
            if let Some(c) = self.clays.get_mut(&id) {
                c.bufs.insert(o.id, b);
            }
        }
        if runs || draws {
            self.submit(ctx, id, ops, data, &draw, row, to)?;
        }
        let last = ctx.last_upload();
        if let Some(c) = self.clays.get_mut(&id) {
            if draws {
                c.laid = Some((draw.t_first, draw.t_room));
            }
            for o in ops.iter().filter(|o| o.kind == FREE) {
                self.old.extend(c.bufs.remove(&o.id).map(|b| (last, Old::Buffer(b))));
            }
        }
        Ok(draws)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit(
        &mut self,
        ctx: &VkContext,
        id: u64,
        ops: &[ClayOp],
        data: &[u8],
        draw: &ClayDraw,
        row: usize,
        to: Option<Meshes>,
    ) -> Result<(), String> {
        let Some(c) = self.clays.get(&id) else { return Ok(()) };
        let buffer = |b: u32| if b == 0 { Some(self.none.buffer) } else { c.bufs.get(&b).map(|b| b.buffer) };
        // one set for each different row of buffers
        let mut binds: Vec<[vk::Buffer; BINDINGS]> = Vec::new();
        let mut set_of: Vec<usize> = vec![0; ops.len()];
        let mut at_bind = |row: [vk::Buffer; BINDINGS]| {
            binds.iter().position(|b| *b == row).unwrap_or_else(|| {
                binds.push(row);
                binds.len() - 1
            })
        };
        for (i, o) in ops.iter().enumerate().filter(|(_, o)| o.kind >= RUN) {
            let mut row = [self.none.buffer; BINDINGS];
            for (to, b) in row.iter_mut().zip(o.bind) {
                *to = buffer(b).ok_or("a kernel's buffer isn't there")?;
            }
            set_of[i] = at_bind(row);
        }
        let mut draw_set = 0;
        if let Some(to) = to {
            let mut row = [self.none.buffer; BINDINGS];
            row[0] = buffer(draw.mesh).ok_or("the bricks' meshes aren't there")?;
            row[1] = buffer(draw.list).ok_or("the bricks' list isn't there")?;
            (row[2], row[3], row[4]) = (to.0, to.1, self.counts.buffer);
            draw_set = at_bind(row);
        }
        let mut writes: Vec<Option<vk::Buffer>> = vec![None; ops.len()];
        for (i, o) in ops.iter().enumerate().filter(|(_, o)| o.kind == WRITE) {
            writes[i] = Some(buffer(o.id).ok_or("a buffer written isn't there")?);
        }
        let wait = waits(ops);
        // what is read back lies packed, in the lines' order and their lists', and a word behind it says it is there
        let mut parts: Vec<(u32, u64, u64)> = Vec::new();
        let mut asked = 0u64;
        let mut reads: Vec<Option<(vk::Buffer, Vec<vk::BufferCopy>)>> = vec![None; ops.len()];
        for (i, o) in ops.iter().enumerate().filter(|(_, o)| o.kind == READ) {
            let from = asked;
            let copies = parts_of(o, data).map(|(at, len)| {
                asked += len;
                vk::BufferCopy { src_offset: at, dst_offset: asked - len, size: len }
            });
            reads[i] = Some((buffer(o.id).ok_or("a buffer read back isn't there")?, copies.collect()));
            parts.push((o.groups, from, asked - from));
        }
        let answer = if asked > 0 { Some(self.spare.page(ctx, asked + 4)?) } else { None };
        let page = answer.as_ref().map(|b| Page::new(b, asked));
        let into = answer.as_ref().map_or(vk::Buffer::null(), |b| b.buffer);
        let got = Self::bind(&mut self.spare, self.dsl, ctx, &binds).and_then(|bound| match self.spare.bytes(ctx, data.len() as u64) {
            Ok(s) => Ok((bound, s)),
            Err(e) => {
                Self::drop_old(ctx, Old::Sets(bound.0));
                Err(e)
            }
        });
        let ((pool, sets), staging) = match got {
            Ok(g) => g,
            Err(e) => {
                answer.into_iter().for_each(|b| b.destroy(ctx));
                return Err(e);
            }
        };
        staging.write_mapped(data);
        let d = &ctx.device;
        let run = |cmd: vk::CommandBuffer, kernel: usize, set: usize, push: &[u8], groups: u32| unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipes[kernel]);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[sets[set]], &[]);
            d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            d.cmd_dispatch(cmd, groups, 1, 1);
        };
        let counts_at = row as u64 * ROW;
        // (the bytes' buffer stays here: the context has none to free, and counts them all the same)
        let queued = ctx.submit_upload_deferred(vk::Buffer::null(), vk::DeviceMemory::null(), false, data.len() as u64, |cmd| unsafe {
            barrier(ctx, cmd); // the frames before are done with what is written
            for (i, o) in ops.iter().enumerate() {
                if wait[i] {
                    barrier(ctx, cmd);
                }
                if let Some(b) = writes[i] {
                    d.cmd_copy_buffer(cmd, staging.buffer, b, &[vk::BufferCopy { src_offset: o.data, dst_offset: o.at, size: o.bytes }]);
                } else if let Some((b, copies)) = &reads[i] {
                    d.cmd_copy_buffer(cmd, *b, into, copies);
                } else if o.kind >= RUN {
                    let push = &data[o.data as usize..(o.data + o.bytes) as usize];
                    run(cmd, (o.kind - RUN) as usize, set_of[i], push, o.groups);
                }
            }
            if let Some(to) = to {
                d.cmd_fill_buffer(cmd, self.counts.buffer, counts_at, ROW, 0);
                barrier(ctx, cmd);
                let push = |phase: u32| -> [u32; 8] {
                    let (v, i) = to.2;
                    [draw.bricks, phase, v + draw.v_first, draw.v_first, draw.v_room, i + draw.t_first * 3, draw.t_room, row as u32 * 4]
                };
                run(cmd, DRAW, draw_set, bytemuck::bytes_of(&push(0)), draw.bricks);
                barrier(ctx, cmd);
                run(cmd, DRAW, draw_set, bytemuck::bytes_of(&push(1)), (draw.t_room * 3).div_ceil(CLEARED).max(1));
                barrier(ctx, cmd);
                d.cmd_copy_buffer(cmd, self.counts.buffer, self.said.buffer, &[vk::BufferCopy { src_offset: counts_at, dst_offset: counts_at, size: ROW }]);
            }
            barrier(ctx, cmd);
            if into != vk::Buffer::null() {
                seen_by_host(ctx, cmd);
                d.cmd_fill_buffer(cmd, into, asked, 4, clay_answers::WRITTEN);
                seen_by_host(ctx, cmd);
            }
        });
        match queued {
            Ok(()) => {
                self.old.extend([(ctx.last_upload(), Old::Bytes(staging)), (ctx.last_upload(), Old::Sets(pool))]);
                if let (Some(b), Some(page)) = (answer, page) {
                    clay_answers::sent(&page, &parts);
                    self.pages.push((b, page));
                }
                Ok(())
            }
            Err(e) => {
                staging.destroy(ctx);
                answer.into_iter().for_each(|b| b.destroy(ctx));
                Self::drop_old(ctx, Old::Sets(pool));
                Err(e)
            }
        }
    }

    /// A set for each row of buffers.
    fn bind(spare: &mut Spare, dsl: vk::DescriptorSetLayout, ctx: &VkContext, binds: &[[vk::Buffer; BINDINGS]]) -> Result<(Sets, Vec<vk::DescriptorSet>), String> {
        let pool = spare.sets(ctx, binds.len() as u32)?;
        if binds.is_empty() {
            return Ok((pool, Vec::new()));
        }
        let layouts = vec![dsl; binds.len()];
        let ask = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool.0).set_layouts(&layouts);
        let sets = match unsafe { ctx.device.allocate_descriptor_sets(&ask) } {
            Ok(s) => s,
            Err(e) => {
                Self::drop_old(ctx, Old::Sets(pool));
                return Err(format!("clay's buffers bound: {e}"));
            }
        };
        for (set, row) in sets.iter().zip(binds) {
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> =
                row.iter().map(|b| [vk::DescriptorBufferInfo::default().buffer(*b).range(vk::WHOLE_SIZE)]).collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(*set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        }
        Ok((pool, sets))
    }
}
