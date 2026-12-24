//! A clay's stroke on the card. The host (core/src/clay_card.h) sends what the stroke does as a list: buffers made and
//! let go, bytes written, the sculpt kernels run (core/shaders/sculpt/brick_*.comp) over the clay's bricks. The list goes
//! into one command buffer the queue runs ahead of the frame, and its end lays the bricks' meshes in the clay's own range
//! of gVertices and gIndices (brick_draw.comp), so the frame draws them as the one mesh the clay is. Nothing is read back
//! and nothing waits; whether a brick didn't fit comes a frame or two later (`refused`), and the host then shows the
//! stroke its own way.
//!
//! Standard: Blender sculpts on the processor and sends the changed nodes. Ours are volume brushes, whose bricks are the
//! same work each, so they run on the card that draws them; the clay stays one mesh for everything else.

use std::collections::{HashMap, HashSet};

use ash::vk;

use crate::mem::GpuBuffer;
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
/// The first kernel; `KERNELS[kind - RUN]`.
pub const RUN: u32 = 3;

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

const BINDINGS: usize = 9;
const KERNELS: [&[u8]; 4] = [
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_brick_dab.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_brick_commit.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_brick_extract.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/clay_brick_draw.spv")),
];
const DRAW: usize = 3;
const PUSH_BYTES: u32 = 80;
/// What every device takes in a dispatch (maxComputeWorkGroupCount is at least 65535).
pub const MOST_GROUPS: u32 = 65535;
/// Indices a workgroup of brick_draw's second pass sees to.
const CLEARED: u32 = 64 * 16;
/// Clays drawn from the card at once.
const MOST_CLAYS: usize = 16;
/// A clay's row in the counts: vertices, triangles, run over, 0.
const ROW: u64 = 16;
/// Bytes a list may bring in one frame, and one clay's buffers may take.
const MOST_DATA: u64 = 256 << 20;
/// Buffers let go are kept this long for the next stroke's, which are as big.
const KEPT_S: f32 = 10.0;

/// Whether every line of a list can be run: its bytes there, its buffers known (`held`, or made in the list) and long
/// enough, its groups within the device's.
pub fn sound(ops: &[ClayOp], data: usize, held: &HashMap<u32, u64>, most: u64) -> bool {
    let mut sizes = held.clone();
    let inside = |op: &ClayOp| op.data.checked_add(op.bytes).is_some_and(|end| end <= data as u64);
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

/// Which lines of a list wait for the ones before them. Kernels of one kind in a row don't: a dab's runs of bricks are
/// apart, and it writes where it doesn't read. Bytes written wait for a kernel, and for bytes into the same buffer.
pub fn waits(ops: &[ClayOp]) -> Vec<bool> {
    let mut last: Option<u32> = None;
    let mut wrote: HashSet<u32> = HashSet::new();
    ops.iter()
        .map(|op| {
            if op.kind == MAKE || op.kind == FREE {
                return false;
            }
            let wait = match last {
                None => false,
                Some(k) => k != op.kind || (k == WRITE && wrote.contains(&op.id)),
            };
            if wait {
                wrote.clear();
            }
            if op.kind == WRITE {
                wrote.insert(op.id);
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

/// What the card said of a clay's bricks (brick_draw.comp's counts): the vertices and triangles they have, 1 = one ran
/// over its slot, 2 = they ran over the clay's range.
const SLOT_OVER: u32 = 1;

/// What a command buffer still reads.
enum Old {
    Buffer(GpuBuffer),
    Sets(vk::DescriptorPool),
}

pub struct ClayCards {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipes: [vk::Pipeline; 4],
    /// For a binding with no buffer.
    none: GpuBuffer,
    /// A row a clay on the card, and the same where the processor reads it.
    counts: GpuBuffer,
    said: GpuBuffer,
    clays: HashMap<u64, Card>,
    old: Vec<(u64, Old)>,
    kept: Vec<(std::time::Instant, GpuBuffer)>,
}

fn storage(ctx: &VkContext, size: u64) -> Result<GpuBuffer, String> {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
    GpuBuffer::new(ctx, size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)
}

fn pipeline(ctx: &VkContext, layout: vk::PipelineLayout, spv: &[u8]) -> Result<vk::Pipeline, String> {
    let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let module = unsafe { ctx.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
        .map_err(|e| format!("clay kernel: {e}"))?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    let made = unsafe {
        ctx.device.create_compute_pipelines(ctx.pipeline_cache, &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
    };
    unsafe { ctx.device.destroy_shader_module(module, None) };
    made.map(|p| p[0]).map_err(|(_, e)| format!("clay kernel: {e}"))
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

impl ClayCards {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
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
            pipes: [vk::Pipeline::null(); 4],
            none,
            counts,
            said,
            clays: HashMap::new(),
            old: Vec::new(),
            kept: Vec::new(),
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
            for (pipe, spv) in me.pipes.iter_mut().zip(KERNELS) {
                *pipe = pipeline(ctx, me.layout, spv)?;
            }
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

    /// The device is idle. (A null handle is nothing to destroy.)
    pub fn destroy(mut self, ctx: &VkContext) {
        for (_, c) in self.clays.drain() {
            for (_, b) in c.bufs {
                b.destroy(ctx);
            }
        }
        for (_, o) in self.old.drain(..) {
            Self::drop_old(ctx, o);
        }
        for (_, b) in self.kept.drain(..) {
            b.destroy(ctx);
        }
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
            Old::Buffer(b) => b.destroy(ctx),
            Old::Sets(p) => unsafe { ctx.device.destroy_descriptor_pool(p, None) },
        }
    }

    pub fn held_bytes(&self) -> u64 {
        let live: u64 = self.clays.values().flat_map(|c| c.bufs.values()).map(|b| b.size).sum();
        let old: u64 = self.old.iter().map(|o| if let Old::Buffer(b) = &o.1 { b.size } else { 0 }).sum();
        live + old + self.kept.iter().map(|k| k.1.size).sum::<u64>()
    }

    /// The clay `id`'s next lines, and what is drawn after them. False: they can't be run, and nothing of it is drawn
    /// from here on.
    pub fn take(&mut self, ctx: &VkContext, id: u64, ops: &[ClayOp], data: &[u8], draw: &ClayDraw) -> bool {
        if draw.bricks == 0 {
            self.forget(ctx, id); // the range is the processor's again: its triangles come as a patch
            return true;
        }
        if !self.clays.contains_key(&id) {
            let Some(row) = (0..MOST_CLAYS).find(|r| self.clays.values().all(|c| c.row != *r)) else { return false };
            let card = Card { row, bufs: HashMap::new(), ops: Vec::new(), data: Vec::new(), draw: ClayDraw::default(), laid: None, due: false, refused: false, told: std::cell::Cell::new(false) };
            self.clays.insert(id, card);
            self.hush(row);
        }
        let Some(c) = self.clays.get_mut(&id) else { return false };
        // buffers and lines not run yet both count as there
        let mut held: HashMap<u32, u64> = c.bufs.iter().map(|(k, b)| (*k, b.size)).collect();
        held.extend(c.ops.iter().filter(|o| o.kind == MAKE).map(|o| (o.id, o.bytes)));
        let fits = c.data.len() + data.len() <= MOST_DATA as usize && sound(ops, data.len(), &held, ctx.max_storage_buffer_range);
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
            c.refused = true;
            c.ops.clear();
            c.data.clear();
            c.draw = ClayDraw::default();
            return false;
        }
        let from = c.data.len() as u64;
        c.data.extend_from_slice(data);
        c.ops.extend(ops.iter().map(|o| ClayOp { data: o.data + from, ..*o }));
        c.due |= c.draw != *draw || !ops.is_empty();
        if (c.draw.t_first, c.draw.t_room) != (draw.t_first, draw.t_room) {
            c.laid = None; // the host's triangles come over the range they were in
        }
        c.draw = *draw;
        true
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

    /// The clay's stroke is over, or the clay is gone from the scene.
    pub fn forget(&mut self, ctx: &VkContext, id: u64) {
        if let Some(c) = self.clays.remove(&id) {
            let last = ctx.last_upload();
            self.old.extend(c.bufs.into_values().map(|b| (last, Old::Buffer(b))));
        }
    }

    /// The buffers of vertices and indices were laid out or written anew: every clay is drawn again.
    pub fn drawn_over(&mut self) {
        for c in self.clays.values_mut() {
            c.due |= c.draw.bricks > 0;
        }
    }

    /// The clays whose bricks are drawn.
    pub fn drawn(&self) -> Vec<u64> {
        self.clays.iter().filter(|(_, c)| c.draw.bricks > 0 && !c.refused).map(|(id, _)| *id).collect()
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
        self.clays.values().any(|c| c.due || !c.ops.is_empty())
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
                    o => Self::drop_old(ctx, o),
                }
            }
        }
        let (stay, go): (Vec<_>, Vec<_>) = std::mem::take(&mut self.kept).into_iter().partition(|k| k.0.elapsed().as_secs_f32() < KEPT_S);
        self.kept = stay;
        for (_, b) in go {
            b.destroy(ctx);
        }
    }

    /// Every buffer kept for the next stroke is let go: the card is wanted for something else.
    pub fn rest(&mut self, ctx: &VkContext) {
        self.sweep(ctx);
        for (_, b) in self.kept.drain(..) {
            b.destroy(ctx);
        }
    }

    fn make(&mut self, ctx: &VkContext, size: u64) -> Result<GpuBuffer, String> {
        if let Some(i) = self.kept.iter().position(|k| k.1.size == size.max(16)) {
            return Ok(self.kept.swap_remove(i).1);
        }
        if size > ctx.vram_free_headroom() {
            return Err(format!("no room on the card for {size} bytes"));
        }
        storage(ctx, size)
    }

    /// What the strokes did since the last frame, and their bricks into `vertices` and `indices` where `place` says
    /// their mesh lies (its first vertex and index). The meshes drawn anew.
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
        drawn
    }

    fn run_one(&mut self, ctx: &VkContext, id: u64, vertices: vk::Buffer, indices: vk::Buffer, at: (u32, u32)) -> Result<bool, String> {
        let Some(c) = self.clays.get_mut(&id) else { return Ok(false) };
        let (ops, data, draw, row, refused) = (std::mem::take(&mut c.ops), std::mem::take(&mut c.data), c.draw, c.row, c.refused);
        c.due = false;
        let draws = draw.bricks > 0 && !refused;
        let runs = !refused && ops.iter().any(|o| o.kind >= WRITE);
        for o in ops.iter().filter(|o| o.kind == MAKE && !refused) {
            let b = self.make(ctx, o.bytes)?;
            if let Some(c) = self.clays.get_mut(&id) {
                c.bufs.insert(o.id, b);
            }
        }
        if runs || draws {
            self.submit(ctx, id, &ops, &data, &draw, row, (vertices, indices, at), draws)?;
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
        to: (vk::Buffer, vk::Buffer, (u32, u32)),
        draws: bool,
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
        if draws {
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
        let (pool, sets) = if binds.is_empty() { (vk::DescriptorPool::null(), Vec::new()) } else { self.sets(ctx, &binds)? };
        let wait = waits(ops);
        let staging = GpuBuffer::new(
            ctx,
            data.len() as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        );
        let staging = match staging {
            Ok(s) => s,
            Err(e) => {
                unsafe { ctx.device.destroy_descriptor_pool(pool, None) };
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
        let queued = ctx.submit_upload_deferred(staging.buffer, staging.memory, true, data.len() as u64, |cmd| unsafe {
            barrier(ctx, cmd); // the frames before are done with what is written
            for (i, o) in ops.iter().enumerate() {
                if wait[i] {
                    barrier(ctx, cmd);
                }
                if let Some(b) = writes[i] {
                    d.cmd_copy_buffer(cmd, staging.buffer, b, &[vk::BufferCopy { src_offset: o.data, dst_offset: o.at, size: o.bytes }]);
                } else if o.kind >= RUN {
                    let push = &data[o.data as usize..(o.data + o.bytes) as usize];
                    run(cmd, (o.kind - RUN) as usize, set_of[i], push, o.groups);
                }
            }
            if draws {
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
        });
        match queued {
            Ok(()) => {
                std::mem::forget(staging); // the context's now
                self.old.push((ctx.last_upload(), Old::Sets(pool)));
                Ok(())
            }
            Err(e) => {
                staging.destroy(ctx);
                unsafe { d.destroy_descriptor_pool(pool, None) };
                Err(e)
            }
        }
    }

    fn sets(&self, ctx: &VkContext, binds: &[[vk::Buffer; BINDINGS]]) -> Result<(vk::DescriptorPool, Vec<vk::DescriptorSet>), String> {
        let n = binds.len() as u32;
        let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(n * BINDINGS as u32)];
        let said = |e: vk::Result| format!("clay's buffers bound: {e}");
        let pool = unsafe { ctx.device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(n).pool_sizes(&sizes), None) }
            .map_err(said)?;
        let layouts = vec![self.dsl; binds.len()];
        let ask = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts);
        let sets = match unsafe { ctx.device.allocate_descriptor_sets(&ask) } {
            Ok(s) => s,
            Err(e) => {
                unsafe { ctx.device.destroy_descriptor_pool(pool, None) };
                return Err(said(e));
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

#[cfg(test)]
mod tests {
    use super::*;

    fn op(kind: u32, id: u32, bytes: u64) -> ClayOp {
        ClayOp { kind, id, bytes, groups: u32::from(kind >= RUN), ..Default::default() }
    }

    #[test]
    fn a_list_runs_only_when_every_line_can() {
        let held = HashMap::from([(1, 64u64)]);
        let ok = |ops: &[ClayOp]| sound(ops, 80, &held, 1 << 20);
        assert!(ok(&[op(MAKE, 2, 32), op(WRITE, 2, 32), op(RUN, 0, 80), op(FREE, 2, 0)]));
        assert!(!ok(&[op(MAKE, 1, 32)]), "an id is given once");
        assert!(!ok(&[op(MAKE, 2, 1 << 21)]), "past the device's largest");
        assert!(!ok(&[op(WRITE, 3, 16)]), "no such buffer");
        assert!(!ok(&[ClayOp { at: 56, ..op(WRITE, 1, 16) }]), "past the buffer's end");
        assert!(!ok(&[ClayOp { data: 72, ..op(WRITE, 1, 16) }]), "past the data's end");
        assert!(!ok(&[ClayOp { data: u64::MAX, ..op(WRITE, 1, 16) }]));
        assert!(!ok(&[op(WRITE, 1, 6)]), "words");
        assert!(!ok(&[ClayOp { groups: MOST_GROUPS + 1, ..op(RUN, 0, 16) }]));
        assert!(!ok(&[ClayOp { bind: [9, 0, 0, 0, 0, 0, 0, 0, 0], ..op(RUN, 0, 16) }]));
        assert!(!ok(&[op(RUN + DRAW as u32, 0, 16)]), "brick_draw is the engine's own to run");
    }

    #[test]
    fn bricks_read_back_are_no_triangles_of_the_clay() {
        let mut i: Vec<u32> = (1..13).collect();
        emptied(&mut i, (1, 2));
        assert_eq!(i, [1, 2, 3, 0, 0, 0, 0, 0, 0, 10, 11, 12]);
        emptied(&mut i, (3, 2));
        assert_eq!(i[9..], [10, 11, 12], "a range past the mesh is none of it");
    }

    #[test]
    fn a_line_waits_for_what_it_reads_or_writes_over() {
        let (dab, commit) = (RUN, RUN + 1);
        let ops = [
            op(MAKE, 2, 16),
            op(WRITE, 1, 16),
            op(WRITE, 2, 16),
            op(WRITE, 1, 16),
            op(dab, 0, 80),
            op(dab, 0, 80),
            op(commit, 0, 8),
            op(dab, 0, 80),
            op(FREE, 1, 0),
            op(WRITE, 2, 16),
        ];
        assert_eq!(waits(&ops), [false, false, false, true, true, false, true, true, false, true]);
    }
}
