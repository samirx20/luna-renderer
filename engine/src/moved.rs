//! Points of a mesh the host moves, written where the mesh lies on Luna's card: a sculpt stroke's rows, the next frame of an
//! animated mesh. The host sends each vertex's place and normal, 16 bytes; UVs, colours and triangles are the card's own,
//! and where all of the mesh moved its tangents are worked out there (shaders/moved.slang). So neither the host nor the
//! engine keeps the mesh's arrays for the sake of the next step.
//!
//! Standard: Blender keeps the sculpted mesh in memory and sends the changed nodes' whole vertices.

use ash::vk;
use glam::Vec3;

use crate::deform_gpu::{barrier, name_buffers, pipeline, sets, GROUP};
use crate::grab::{any_perpendicular, tangent_share};
use crate::mem::GpuBuffer;
use crate::types::{oct_decode_snorm16, oct_encode_snorm16, GpuVertex};
use crate::vk_ctx::VkContext;

const BINDINGS: usize = 4;
const PUSH: u32 = 24;
/// Workgroups every card takes in one dispatch.
const MOST_GROUPS: u32 = 65535;
/// What is kept from one move to the next goes after this many pictures without one.
const SPARE: u32 = 120;
/// What is sent lies in a buffer of whole pieces this large, so that the next move of about as many vertices fits too.
const PIECE: u64 = 64 << 10;

/// What of a mesh moved, as the host packs it.
#[derive(Clone, Copy, Debug)]
pub struct Moved<'a> {
    /// The vertices, each once; empty: every one, in order.
    pub at: &'a [u32],
    /// x, y, z, the packed normal, and with `uvs` u and v, a vertex.
    pub words: &'a [u32],
    pub uvs: bool,
}

impl Moved<'_> {
    pub fn stride(&self) -> usize {
        if self.uvs { 6 } else { 4 }
    }

    pub fn whole(&self) -> bool {
        self.at.is_empty()
    }

    /// Whether it says all of what it names, and names only what a mesh of `vertices` has.
    pub fn fits(&self, vertices: usize) -> bool {
        let n = if self.whole() { vertices } else { self.at.len() };
        n > 0 && self.words.len() == n * self.stride() && self.at.iter().all(|&v| (v as usize) < vertices)
    }

    fn rows(&self) -> impl Iterator<Item = (usize, &[u32])> + '_ {
        let at = self.at;
        self.words.chunks_exact(self.stride()).enumerate().map(move |(i, w)| (at.get(i).map_or(i, |&v| v as usize), w))
    }

    /// Round the places sent: min, max.
    pub fn bounds(&self) -> [f32; 6] {
        let mut b = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
        for (_, w) in self.rows() {
            for k in 0..3 {
                let x = f32::from_bits(w[k]);
                b[k] = b[k].min(x);
                b[3 + k] = b[3 + k].max(x);
            }
        }
        b
    }

    /// The kernels' work on the processor, for a mesh whose triangles are read here.
    pub fn put(&self, vertices: &mut [GpuVertex], indices: &[u32]) {
        for (v, w) in self.rows() {
            let to = &mut vertices[v];
            to.pos = [w[0], w[1], w[2]].map(f32::from_bits);
            to.normal_oct = w[3];
            if self.uvs {
                to.uv0 = [f32::from_bits(w[4]), f32::from_bits(w[5])];
            }
        }
        if self.whole() {
            tangents(vertices, indices);
        }
    }
}

/// Every vertex's tangent from the triangles round it (hydra/mesh_weld.h TriangleTangents, SetFrame).
fn tangents(vertices: &mut [GpuVertex], indices: &[u32]) {
    let mut sums = vec![Vec3::ZERO; vertices.len()];
    let normal = |v: &GpuVertex| Vec3::from(oct_decode_snorm16(v.normal_oct));
    let count = vertices.len();
    for t in indices.chunks_exact(3).filter(|t| t.iter().all(|&v| (v as usize) < count)) {
        let c = [0, 1, 2].map(|k| &vertices[t[k] as usize]);
        for k in 0..3 {
            let (v, a, b) = (c[k], c[(k + 1) % 3], c[(k + 2) % 3]);
            let step = |o: &GpuVertex| [o.uv0[0] - v.uv0[0], o.uv0[1] - v.uv0[1]];
            let edge = |o: &GpuVertex| Vec3::from(o.pos) - Vec3::from(v.pos);
            sums[t[k] as usize] += tangent_share(normal(v), edge(a), edge(b), step(a), step(b));
        }
    }
    for (v, sum) in vertices.iter_mut().zip(sums) {
        let n = normal(&*v);
        let sum = sum - n * n.dot(sum);
        let t = if sum.length() > 1e-12 { sum / sum.length() } else { any_perpendicular(n) };
        v.tangent_oct_sign = (oct_encode_snorm16(t.to_array()) & !1) | (v.tangent_oct_sign & 1);
    }
}

/// Where a mesh lies: the buffers, its first vertex and index, how many it has.
#[derive(Clone, Copy, Debug)]
pub struct Lies {
    pub vertices: vk::Buffer,
    pub indices: vk::Buffer,
    pub v_off: u32,
    pub i_off: u32,
    pub v_cnt: u32,
    pub tri_cnt: u32,
}

const KERNELS: [(&str, &[u8]); 3] = [
    ("csMoved", include_bytes!(concat!(env!("OUT_DIR"), "/moved.spv")) as &[u8]),
    ("csMovedShares", include_bytes!(concat!(env!("OUT_DIR"), "/moved_shares.spv")) as &[u8]),
    ("csMovedTangents", include_bytes!(concat!(env!("OUT_DIR"), "/moved_tangents.spv")) as &[u8]),
];

/// Where one move is sent: host memory the kernels read it from, and the set that names it. Used again once the card has
/// read it (a frame of a cloth that plays had 9 MB of new memory and a new pool each).
struct Sent {
    /// the last submission that may read it
    by: u64,
    buf: GpuBuffer,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
}

pub struct Movers {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipes: Vec<vk::Pipeline>,
    /// The tangents' sums, of the largest mesh that moved whole: one mesh after another uses it.
    sums: Option<GpuBuffer>,
    sent: Vec<Sent>,
    /// Pictures since the last move.
    idle: u32,
    /// Sums let go, each with the last submission that may use it (`tidy`).
    gone: Vec<(u64, GpuBuffer)>,
}

impl Movers {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let mut me = Movers {
            dsl: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipes: Vec::new(),
            sums: None,
            sent: Vec::new(),
            idle: 0,
            gone: Vec::new(),
        };
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..BINDINGS as u32)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let made = (|| -> Result<(), String> {
            let said = |e: vk::Result| format!("moving points on the card: {e}");
            unsafe {
                me.dsl = ctx
                    .device
                    .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                    .map_err(said)?;
                let of = [me.dsl];
                let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(PUSH)];
                me.layout = ctx
                    .device
                    .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&of).push_constant_ranges(&push), None)
                    .map_err(said)?;
            }
            for k in KERNELS {
                me.pipes.push(pipeline(ctx, me.layout, k)?);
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

    fn free(ctx: &VkContext, s: Sent) {
        unsafe { ctx.device.destroy_descriptor_pool(s.pool, None) };
        s.buf.destroy(ctx);
    }

    /// Mapped memory of `bytes` nothing queued reads, with its set: one of before, or new.
    fn room(&mut self, ctx: &VkContext, bytes: u64) -> Result<Sent, String> {
        ctx.reclaim_uploads(false);
        let oldest = ctx.oldest_upload().unwrap_or(u64::MAX);
        let read = |s: &Sent| s.by < oldest;
        let fits = (0..self.sent.len()).filter(|&i| read(&self.sent[i]) && self.sent[i].buf.size >= bytes).min_by_key(|&i| self.sent[i].buf.size);
        if let Some(i) = fits {
            return Ok(self.sent.swap_remove(i));
        }
        // (one too small makes way for it)
        if let Some(i) = self.sent.iter().position(read) {
            Self::free(ctx, self.sent.swap_remove(i));
        }
        let plain = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let buf = GpuBuffer::new(ctx, bytes.next_multiple_of(PIECE), vk::BufferUsageFlags::STORAGE_BUFFER, plain, false)?;
        if buf.mapped.is_null() {
            buf.destroy(ctx);
            return Err("moving points on the card: memory that isn't mapped".into());
        }
        match sets(ctx, self.dsl, BINDINGS, 1) {
            Ok((pool, set)) => Ok(Sent { by: 0, buf, pool, set: set[0] }),
            Err(e) => {
                buf.destroy(ctx);
                Err(e)
            }
        }
    }

    /// Nothing queued may still run. (A null handle is nothing to destroy.)
    pub fn destroy(mut self, ctx: &VkContext) {
        self.sent.drain(..).for_each(|s| Self::free(ctx, s));
        self.gone.drain(..).map(|g| g.1).chain(self.sums.take()).for_each(|b| b.destroy(ctx));
        unsafe {
            for p in self.pipes.drain(..) {
                ctx.device.destroy_pipeline(p, None);
            }
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
        }
    }

    /// Once a picture: what was let go and nothing queued reads any more is freed, all of it when no mesh moves.
    pub fn tidy(&mut self, ctx: &VkContext) {
        self.idle = self.idle.saturating_add(1);
        let over = self.idle > SPARE;
        if over {
            self.gone.extend(self.sums.take().map(|b| (ctx.last_upload(), b)));
        }
        if self.gone.is_empty() && !(over && !self.sent.is_empty()) {
            return;
        }
        ctx.reclaim_uploads(false);
        let oldest = ctx.oldest_upload().unwrap_or(u64::MAX);
        let (done, still): (Vec<_>, Vec<_>) = self.gone.drain(..).partition(|g| g.0 < oldest);
        self.gone = still;
        done.into_iter().for_each(|g| g.1.destroy(ctx));
        if over {
            let (read, still): (Vec<_>, Vec<_>) = self.sent.drain(..).partition(|s| s.by < oldest);
            self.sent = still;
            read.into_iter().for_each(|s| Self::free(ctx, s));
        }
    }

    pub fn held_bytes(&self) -> u64 {
        self.sums.iter().chain(self.gone.iter().map(|g| &g.1)).chain(self.sent.iter().map(|s| &s.buf)).map(|b| b.size).sum()
    }

    /// `m` into the mesh where it lies, queued ahead of the next frame; nothing waits. Err: nothing of it was written.
    pub fn lay(&mut self, ctx: &VkContext, at: &Lies, m: &Moved) -> Result<(), String> {
        let need = at.v_cnt as u64 * 12;
        self.idle = 0;
        if m.whole() {
            if self.sums.as_ref().map_or(true, |b| b.size < need) {
                let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
                let new = GpuBuffer::new(ctx, need, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)?;
                if let Some(old) = self.sums.replace(new) {
                    self.gone.push((ctx.last_upload(), old));
                }
            }
        }
        let bytes = std::mem::size_of_val(m.at) + std::mem::size_of_val(m.words);
        // (the kernel reads it where it lies, once a vertex)
        let mut sent = self.room(ctx, bytes as u64)?;
        unsafe {
            let to = sent.buf.mapped as *mut u32;
            std::ptr::copy_nonoverlapping(m.at.as_ptr(), to, m.at.len());
            std::ptr::copy_nonoverlapping(m.words.as_ptr(), to.add(m.at.len()), m.words.len());
        }
        let (set, words) = (sent.set, sent.buf.buffer);
        let sums = self.sums.as_ref().map(|b| b.buffer);
        name_buffers(ctx, set, &[words, at.vertices, at.indices, sums.unwrap_or(words)]);
        let run = |cmd: vk::CommandBuffer, kernel: usize, count: u32| unsafe {
            let d = &ctx.device;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipes[kernel]);
            let each = MOST_GROUPS * GROUP;
            for first in (0..count).step_by(each as usize) {
                let push = [first, count, at.v_off, at.i_off, m.at.len() as u32, m.stride() as u32];
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
                d.cmd_dispatch(cmd, (count - first).min(each).div_ceil(GROUP), 1, 1);
            }
            barrier(ctx, cmd);
        };
        let queued = ctx.submit_ahead(None, |cmd| {
            unsafe { ctx.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]) };
            barrier(ctx, cmd);
            if let Some(sums) = sums.filter(|_| m.whole()) {
                unsafe { ctx.device.cmd_fill_buffer(cmd, sums, 0, need, 0) };
            }
            run(cmd, 0, (m.words.len() / m.stride()) as u32);
            if m.whole() {
                run(cmd, 1, at.tri_cnt);
                run(cmd, 2, at.v_cnt);
            }
        });
        // (after a failure nothing was queued that reads it: free again all the same, once what is queued is done)
        sent.by = ctx.last_upload();
        self.sent.push(sent);
        queued
    }
}
