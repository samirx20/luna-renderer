//! Points, edges and faces of a mesh dragged (edit mode's G, R and S), moved where the mesh lies on Luna's card. The
//! press sends the picked points, their weights and the faces round them once; a move sends one matrix a side, 64 bytes,
//! and shaders/grab.slang writes the vertices it touches: places, normals, tangents. Letting go sends nothing the card
//! has: the document's own points come (rt_move_mesh_verts), `Grabs::strays` says which of them lie elsewhere than the
//! kernels left them, and only those are written.
//!
//! The passes run in the command buffer the skinned meshes are bent in (renderer/rigs.rs lay_rigs), ahead of the frame.
//!
//! Standard: Blender's edit mesh uploads the moved vertices again each step; Maya's and Unreal's modelling tools move
//! them on the processor too. Here the drag is a deformer like a skinned mesh's.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use ash::vk;
use glam::Vec3;

use crate::deform_gpu::{barrier, name_buffers, pipeline, send, sets, GROUP};
use crate::mem::GpuBuffer;
use crate::types::{oct_decode_snorm16, oct_encode_snorm16, tangent_decode, GpuVertex};
use crate::vk_ctx::VkContext;

const SMOOTH: u32 = 1;
const FLIPPED: u32 = 2;
const UVS: u32 = 4;
const COS_30: f32 = 0.8660254;
const BINDINGS: usize = 6;
/// f32s of a side in gSide: three rows and a pivot.
const SIDE: usize = 16;

/// One side's map of a move: what it adds to a point `d` from its pivot, row by row (three of the matrix less the
/// identity, one of the move).
pub type By = [f32; 12];

/// The touched part of a mesh as the core packs it (core grab.h CardGrab), every list in one block of 4-byte words, one
/// after another: the points at the press (3 floats), each one's first hold (points + 1), the holds (a side, a weight), each
/// face's first corner (faces + 1), the corners' points, each point's first face (points + 1), the faces round the points,
/// the rows that move (the mesh's corner, its point, its own face), the sides' pivots (3 floats) and, with `uvs`, each row's UV at
/// the press and what it changes by a unit of the drag's amount, which the last side's move says along x (4 floats).
#[derive(Clone, Debug, Default)]
pub struct Patch {
    /// The host's number for it: the same number, the same patch.
    pub key: u64,
    /// the mesh's corners: how many points the host's mesh has
    pub corners: u32,
    pub points: u32,
    pub holds: u32,
    pub faces: u32,
    pub face_corners: u32,
    pub ring: u32,
    pub rows: u32,
    pub sides: u32,
    pub smooth: bool,
    pub uvs: bool,
    pub words: Vec<u32>,
}

/// Where each list of a patch starts.
struct At {
    hold_at: usize,
    hold: usize,
    face_at: usize,
    corner: usize,
    ring_at: usize,
    ring: usize,
    rows: usize,
    pivots: usize,
    uvs: usize,
    end: usize,
}

impl Patch {
    fn at(&self) -> At {
        let [n, h, f, c, r, w, s] = [self.points, self.holds, self.faces, self.face_corners, self.ring, self.rows, self.sides].map(|x| x as usize);
        let hold_at = n * 3;
        let hold = hold_at + n + 1;
        let face_at = hold + h * 2;
        let corner = face_at + f + 1;
        let ring_at = corner + c;
        let ring = ring_at + n + 1;
        let rows = ring + r;
        let pivots = rows + w * 3;
        let uvs = pivots + s * 3;
        At { hold_at, hold, face_at, corner, ring_at, ring, rows, pivots, uvs, end: uvs + if self.uvs { w * 4 } else { 0 } }
    }

    /// Whether the block is as long as its counts say and names only what is in it: a kernel reads what it is told to.
    pub fn sound(&self) -> bool {
        // (counts a block of 4-byte words could hold: the sums below stay far from overflowing)
        let most = [self.points, self.holds, self.faces, self.face_corners, self.ring, self.rows, self.sides];
        if self.points == 0 || self.sides == 0 || most.iter().any(|&x| x > 1 << 28) {
            return false;
        }
        let a = self.at();
        if a.end != self.words.len() {
            return false;
        }
        let w = &self.words;
        let starts = |from: usize, count: u32, len: u32| {
            let s = &w[from..from + count as usize + 1];
            s[0] == 0 && s.windows(2).all(|p| p[0] <= p[1]) && s[count as usize] == len
        };
        starts(a.hold_at, self.points, self.holds)
            && starts(a.face_at, self.faces, self.face_corners)
            && starts(a.ring_at, self.points, self.ring)
            && w[a.hold..a.face_at].chunks_exact(2).all(|h| h[0] < self.sides)
            && w[a.corner..a.ring_at].iter().all(|&p| p < self.points)
            && w[a.ring..a.rows].iter().all(|&f| f < self.faces)
            && w[a.rows..a.pivots].chunks_exact(3).all(|r| r[0] < self.corners && r[1] < self.points && r[2] < self.faces)
    }

    fn vec(&self, at: usize) -> Vec3 {
        Vec3::new(f32::from_bits(self.words[at]), f32::from_bits(self.words[at + 1]), f32::from_bits(self.words[at + 2]))
    }

    /// Row `i`'s UV where the drag is `by`. None: it stays.
    fn uv(&self, i: usize, by: &[By]) -> Option<[f32; 2]> {
        let at = self.at().uvs + i * 4;
        let f = |k: usize| f32::from_bits(self.words[at + k]);
        let far = by.last().filter(|_| self.uvs)?[3];
        Some([f(0) + f(2) * far, f(1) + f(3) * far])
    }

    /// gSide of a move.
    fn side_words(&self, by: &[By]) -> Vec<[f32; SIDE]> {
        let pivots = self.at().pivots;
        by.iter()
            .enumerate()
            .map(|(s, m)| {
                let mut out = [0.0; SIDE];
                out[..12].copy_from_slice(m);
                out[12..15].copy_from_slice(&self.vec(pivots + s * 3).to_array());
                out
            })
            .collect()
    }

    /// csGrabPoints and csGrabFaces on the processor: each point's place and each face's normal.
    fn moved(&self, by: &[By]) -> (Vec<Vec3>, Vec<Vec3>) {
        let (a, w) = (self.at(), &self.words);
        let places: Vec<Vec3> = (0..self.points as usize)
            .map(|q| {
                let p = self.vec(q * 3);
                (w[a.hold_at + q] as usize..w[a.hold_at + q + 1] as usize).fold(p, |now, h| {
                    let s = w[a.hold + h * 2] as usize;
                    let (m, d) = (&by[s], p - self.vec(a.pivots + s * 3));
                    let row = |r: usize| Vec3::new(m[r * 4], m[r * 4 + 1], m[r * 4 + 2]).dot(d) + m[r * 4 + 3];
                    now + f32::from_bits(w[a.hold + h * 2 + 1]) * Vec3::new(row(0), row(1), row(2))
                })
            })
            .collect();
        let normals = (0..self.faces as usize)
            .map(|f| {
                let c = &w[a.corner + w[a.face_at + f] as usize..a.corner + w[a.face_at + f + 1] as usize];
                let o = c.first().map_or(Vec3::ZERO, |&p| places[p as usize]);
                (0..c.len())
                    .map(|i| {
                        let (p, q) = (places[c[i] as usize] - o, places[c[(i + 1) % c.len()] as usize] - o);
                        Vec3::new((p.y - q.y) * (p.z + q.z), (p.z - q.z) * (p.x + q.x), (p.x - q.x) * (p.y + q.y))
                    })
                    .sum()
            })
            .collect();
        (places, normals)
    }

    fn corner_normal(&self, faces: &[Vec3], q: usize, f: usize) -> Vec3 {
        let unit = |n: Vec3| if n.length() > 1e-20 { n / n.length() } else { Vec3::Y };
        let own = unit(faces[f]);
        if !self.smooth {
            return own;
        }
        let (a, w) = (self.at(), &self.words);
        let ring = &w[a.ring + w[a.ring_at + q] as usize..a.ring + w[a.ring_at + q + 1] as usize];
        let sum: Vec3 = ring.iter().map(|&g| faces[g as usize]).filter(|&n| unit(n).dot(own) >= COS_30).sum();
        if sum.length() > 1e-20 { sum / sum.length() } else { own }
    }
}

/// The drawn vertices of a mesh a patch moves, and the triangles round each: mesh-local numbers.
#[derive(Debug, Default)]
pub struct Drawn {
    /// (vertex, its point of the patch, its own face)
    verts: Vec<[u32; 3]>,
    /// the patch's row each of them is of
    rows: Vec<u32>,
    round_at: Vec<u32>,
    round: Vec<[u32; 2]>,
}

impl Drawn {
    /// `corner`: the host's corner each vertex stands for.
    pub fn of(p: &Patch, corner: &[u32], indices: &[u32]) -> Drawn {
        let a = p.at();
        let rows = &p.words[a.rows..a.pivots];
        // each corner's row (u32::MAX: it stays)
        let mut row = vec![u32::MAX; p.corners as usize];
        for (i, r) in rows.chunks_exact(3).enumerate() {
            row[r[0] as usize] = i as u32;
        }
        let of = |c: u32| row.get(c as usize).copied().filter(|&i| i != u32::MAX);
        let (verts, rows): (Vec<[u32; 3]>, Vec<u32>) = corner
            .iter()
            .enumerate()
            .filter_map(|(v, &c)| of(c).map(|r| ([v as u32, rows[r as usize * 3 + 1], rows[r as usize * 3 + 2]], r)))
            .unzip();
        // each moved vertex's number in the list (u32::MAX: it stays)
        let mut slot = vec![u32::MAX; corner.len()];
        for (i, v) in verts.iter().enumerate() {
            slot[v[0] as usize] = i as u32;
        }
        let tris = || indices.chunks_exact(3).filter(|t| t.iter().all(|&v| (v as usize) < corner.len()));
        let mut round_at = vec![0u32; verts.len() + 1];
        for &v in tris().flatten() {
            let s = slot[v as usize];
            if s != u32::MAX {
                round_at[s as usize + 1] += 1;
            }
        }
        for i in 0..verts.len() {
            round_at[i + 1] += round_at[i];
        }
        let mut next = round_at.clone();
        let mut round = vec![[0u32; 2]; round_at[verts.len()] as usize];
        for t in tris() {
            for c in 0..3 {
                let s = slot[t[c] as usize];
                if s != u32::MAX {
                    let to = &mut next[s as usize];
                    round[*to as usize] = [t[(c + 1) % 3], t[(c + 2) % 3]];
                    *to += 1;
                }
            }
        }
        Drawn { verts, rows, round_at, round }
    }

    pub fn is_empty(&self) -> bool {
        self.verts.is_empty()
    }
}

pub(crate) fn any_perpendicular(n: Vec3) -> Vec3 {
    let s = if n.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    Vec3::new(1.0 + s * n.x * n.x * a, s * b, -s * n.x)
}

/// vert_pack.slang tangentShare.
pub(crate) fn tangent_share(n: Vec3, e1: Vec3, e2: Vec3, d1: [f32; 2], d2: [f32; 2]) -> Vec3 {
    let det = d1[0] * d2[1] - d2[0] * d1[1];
    let mut t = if det.abs() > 1e-20 && det.is_finite() { (e1 * d2[1] - e2 * d1[1]) / det } else { Vec3::ZERO };
    let ok = t.is_finite() && t.length() > 1e-20;
    if !ok {
        let g = e1.cross(e2);
        t = any_perpendicular(if g.length() > 1e-30 { g / g.length() } else { n });
    }
    t = t.normalize();
    let mut p = t - n * n.dot(t);
    if p.length() > 1e-12 {
        p /= p.length();
    }
    let (la, lb) = (e1.length(), e2.length());
    let angle = if la > 1e-30 && lb > 1e-30 { (e1.dot(e2) / (la * lb)).clamp(-1.0, 1.0).acos() } else { 0.0 };
    p * (angle * if ok { 1.0 } else { 1e-6 } + 1e-12)
}

/// The mesh's vertices after a move, as shaders/grab.slang leaves them: `sent` as the host sent them, the moved ones
/// written over.
pub fn laid(p: &Patch, d: &Drawn, flipped: bool, by: &[By], sent: &[GpuVertex]) -> Vec<GpuVertex> {
    let (places, faces) = p.moved(by);
    let normal = |r: &[u32; 3]| {
        let n = p.corner_normal(&faces, r[1] as usize, r[2] as usize);
        if flipped { -n } else { n }
    };
    let mut out = sent.to_vec();
    for (r, &row) in d.verts.iter().zip(&d.rows) {
        let v = &mut out[r[0] as usize];
        v.pos = places[r[1] as usize].to_array();
        v.normal_oct = oct_encode_snorm16(normal(r).to_array());
        if let Some(uv) = p.uv(row as usize, by) {
            v.uv0 = uv;
        }
    }
    for (i, r) in d.verts.iter().enumerate() {
        let v = out[r[0] as usize];
        let (at, n) = (Vec3::from(v.pos), normal(r));
        let step = |o: &GpuVertex| [o.uv0[0] - v.uv0[0], o.uv0[1] - v.uv0[1]];
        let sum: Vec3 = d.round[d.round_at[i] as usize..d.round_at[i + 1] as usize]
            .iter()
            .map(|t| {
                let (a, b) = (&out[t[0] as usize], &out[t[1] as usize]);
                tangent_share(n, Vec3::from(a.pos) - at, Vec3::from(b.pos) - at, step(a), step(b))
            })
            .sum();
        let sum = sum - n * n.dot(sum);
        let t = if sum.length() > 1e-12 { sum / sum.length() } else { any_perpendicular(n) };
        out[r[0] as usize].tangent_oct_sign = (oct_encode_snorm16(t.to_array()) & !1) | (v.tangent_oct_sign & 1);
    }
    out
}

/// Whether two vertices draw the same picture: places within `reach`, normals and tangents within a third of a degree.
fn alike(a: &GpuVertex, b: &GpuVertex, reach: f32) -> bool {
    let turn = |x: [f32; 3], y: [f32; 3]| Vec3::from(x).dot(Vec3::from(y)) > 0.99998;
    let tangent = |v: &GpuVertex| {
        let t = tangent_decode(v.tangent_oct_sign);
        [t[0], t[1], t[2]]
    };
    (0..3).all(|k| (a.pos[k] - b.pos[k]).abs() <= reach)
        && (0..2).all(|k| (a.uv0[k] - b.uv0[k]).abs() <= 1e-6 * a.uv0[k].abs().max(1.0))
        && a.color_rgba8 == b.color_rgba8
        && (a.normal_oct == b.normal_oct || turn(oct_decode_snorm16(a.normal_oct), oct_decode_snorm16(b.normal_oct)))
        && (a.tangent_oct_sign == b.tangent_oct_sign || ((a.tangent_oct_sign ^ b.tangent_oct_sign) & 1 == 0 && turn(tangent(a), tangent(b))))
}

/// The runs (first, count) of `now` that lie elsewhere than `card`'s.
pub fn strays(card: &[GpuVertex], now: &[GpuVertex]) -> Vec<(u32, u32)> {
    // what the kernel's arithmetic may round otherwise than the processor's: a few of the last digits of the farthest place
    let far = now.iter().flat_map(|v| v.pos).fold(0.0f32, |m, x| m.max(x.abs()));
    let reach = far * 1e-6;
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for (i, (a, b)) in card.iter().zip(now).enumerate() {
        if alike(a, b, reach) {
            continue;
        }
        match runs.last_mut() {
            Some(r) if r.0 + r.1 == i as u32 => r.1 += 1,
            _ => runs.push((i as u32, 1)),
        }
    }
    runs
}

/// A mesh being dragged, on the card.
struct Held {
    patch: Arc<Patch>,
    drawn: Drawn,
    flipped: bool,
    bufs: [GpuBuffer; 5],
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    push: [u32; 14],
    by: Vec<By>,
    bounds: [f32; 6],
    /// `set` names the vertex buffer as it is now
    named: bool,
    /// the vertices don't hold the last move yet
    due: bool,
}

impl Held {
    fn destroy(self, ctx: &VkContext) {
        self.bufs.into_iter().for_each(|b| b.destroy(ctx));
        unsafe { ctx.device.destroy_descriptor_pool(self.pool, None) };
    }
}

const PASSES: [(&str, &[u8]); 4] = [
    ("csGrabPoints", include_bytes!(concat!(env!("OUT_DIR"), "/grab_points.spv")) as &[u8]),
    ("csGrabFaces", include_bytes!(concat!(env!("OUT_DIR"), "/grab_faces.spv")) as &[u8]),
    ("csGrabPlaces", include_bytes!(concat!(env!("OUT_DIR"), "/grab_places.spv")) as &[u8]),
    ("csGrabTangents", include_bytes!(concat!(env!("OUT_DIR"), "/grab_tangents.spv")) as &[u8]),
];

pub struct Grabs {
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipes: Vec<vk::Pipeline>,
    held: HashMap<u64, Held>,
    /// Let go while a command buffer may still read them: freed at the next wait (`tidy`).
    gone: Vec<Held>,
}

impl Grabs {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let mut me = Grabs {
            dsl: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipes: Vec::new(),
            held: HashMap::new(),
            gone: Vec::new(),
        };
        let said = |e: vk::Result| format!("a drag on the card: {e}");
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
            unsafe {
                me.dsl = ctx
                    .device
                    .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                    .map_err(said)?;
                let of = [me.dsl];
                let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(56)];
                me.layout = ctx
                    .device
                    .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&of).push_constant_ranges(&push), None)
                    .map_err(said)?;
            }
            for p in PASSES {
                me.pipes.push(pipeline(ctx, me.layout, p)?);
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

    /// (A null handle is nothing to destroy.)
    pub fn destroy(mut self, ctx: &VkContext) {
        self.held.drain().for_each(|(_, h)| h.destroy(ctx));
        self.tidy(ctx);
        unsafe {
            for p in self.pipes.drain(..) {
                ctx.device.destroy_pipeline(p, None);
            }
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
        }
    }

    /// Frees what was let go. Nothing queued may still run.
    pub fn tidy(&mut self, ctx: &VkContext) {
        self.gone.drain(..).for_each(|h| h.destroy(ctx));
    }

    pub fn untidy(&self) -> bool {
        !self.gone.is_empty()
    }

    pub fn held_bytes(&self) -> u64 {
        self.held.values().chain(&self.gone).flat_map(|h| &h.bufs).map(|b| b.size).sum()
    }

    pub fn holds(&self, mesh: u64) -> bool {
        self.held.contains_key(&mesh)
    }

    pub fn key(&self, mesh: u64) -> Option<u64> {
        self.held.get(&mesh).map(|h| h.patch.key)
    }

    /// `mesh` is dragged by `patch` from now on, at the press until its first move.
    pub fn set(&mut self, ctx: &VkContext, mesh: u64, patch: Arc<Patch>, drawn: Drawn, flipped: bool) -> Result<(), String> {
        let a = patch.at();
        let (n, w) = (patch.points as usize, &patch.words);
        let press: Vec<[f32; 4]> = (0..n)
            .map(|q| {
                let p = patch.vec(q * 3);
                [p.x, p.y, p.z, 0.0]
            })
            .collect();
        // gList: the patch's lists up to its rows, then the drawn vertices' own
        let base = a.hold_at;
        let mut list: Vec<u32> = w[base..a.rows].to_vec();
        let vert = list.len();
        list.extend(drawn.verts.iter().flatten());
        let round_at = list.len();
        list.extend(&drawn.round_at);
        let round = list.len();
        list.extend(drawn.round.iter().flatten());
        let uv = list.len();
        if patch.uvs {
            list.extend(drawn.rows.iter().flat_map(|&r| &w[a.uvs + r as usize * 4..][..4]));
        }
        let flags = if patch.smooth { SMOOTH } else { 0 } | if flipped { FLIPPED } else { 0 } | if patch.uvs { UVS } else { 0 };
        let push = [
            0,
            0,
            flags,
            0,
            (a.hold - base) as u32,
            (a.face_at - base) as u32,
            (a.corner - base) as u32,
            (a.ring_at - base) as u32,
            (a.ring - base) as u32,
            vert as u32,
            round_at as u32,
            round as u32,
            uv as u32,
            patch.sides - 1,
        ];
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let empty = |bytes: usize, more: vk::BufferUsageFlags| {
            GpuBuffer::new(ctx, bytes.max(16) as u64, usage | more, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)
        };
        let mut bufs: Vec<GpuBuffer> = Vec::with_capacity(5);
        let made = (|| -> Result<(vk::DescriptorPool, vk::DescriptorSet), String> {
            bufs.push(GpuBuffer::new_device_from_bytes(ctx, bytemuck::cast_slice(&press), usage, false)?);
            bufs.push(empty(patch.sides as usize * SIDE * 4, vk::BufferUsageFlags::TRANSFER_DST)?);
            bufs.push(GpuBuffer::new_device_from_bytes(ctx, bytemuck::cast_slice(&list), usage, false)?);
            bufs.push(empty(n * 16, vk::BufferUsageFlags::empty())?);
            bufs.push(empty(patch.faces as usize * 16, vk::BufferUsageFlags::empty())?);
            sets(ctx, self.dsl, BINDINGS, 1).map(|(pool, set)| (pool, set[0]))
        })();
        let drop_all = |bufs: Vec<GpuBuffer>| bufs.into_iter().for_each(|b| b.destroy(ctx));
        let (pool, set) = match made {
            Ok(x) => x,
            Err(e) => {
                drop_all(bufs);
                return Err(e);
            }
        };
        let bufs = match <[GpuBuffer; 5]>::try_from(bufs) {
            Ok(b) => b,
            Err(b) => {
                drop_all(b);
                unsafe { ctx.device.destroy_descriptor_pool(pool, None) };
                return Err("a drag on the card: a buffer is missing".into());
            }
        };
        self.let_go(mesh);
        let by = vec![[0.0; 12]; patch.sides as usize];
        self.held.insert(mesh, Held { patch, drawn, flipped, bufs, pool, set, push, by, bounds: [0.0; 6], named: false, due: false });
        Ok(())
    }

    /// The mesh's next move, laid by the next frame. False: it is not dragged, or by as many sides.
    pub fn step(&mut self, mesh: u64, by: &[By], bounds: [f32; 6]) -> bool {
        let Some(h) = self.held.get_mut(&mesh).filter(|h| h.by.len() == by.len()) else { return false };
        h.by.copy_from_slice(by);
        (h.bounds, h.due) = (bounds, true);
        true
    }

    /// The box of the move a mesh is drawn in.
    pub fn bounds(&self, mesh: u64) -> Option<[f32; 6]> {
        self.held.get(&mesh).map(|h| h.bounds)
    }

    /// The drag of `mesh` ends; its vertices stay as they lie. False: there was none.
    pub fn let_go(&mut self, mesh: u64) -> bool {
        let h = self.held.remove(&mesh);
        let was = h.is_some();
        self.gone.extend(h);
        was
    }

    /// Which runs of the mesh's new vertices `now` the card has not got (`sent`: the host's copy at the press). None: it
    /// can't be said: no drag, one with a move no frame has laid, or another number of vertices.
    pub fn strays(&self, mesh: u64, sent: &[GpuVertex], now: &[GpuVertex]) -> Option<Vec<(u32, u32)>> {
        let h = self.held.get(&mesh).filter(|h| !h.due && h.named && sent.len() == now.len())?;
        Some(strays(&laid(&h.patch, &h.drawn, h.flipped, &h.by, sent), now))
    }

    /// The vertex buffer was made again, or written with the meshes as they were sent.
    pub fn buffer_changed(&mut self) {
        for h in self.held.values_mut() {
            (h.named, h.due) = (false, true);
        }
    }

    pub fn due(&self) -> HashSet<u64> {
        self.held.iter().filter(|(_, h)| h.due).map(|(&m, _)| m).collect()
    }

    /// Whether one of `meshes` must be named to the vertex buffer first (`name`: when no lay runs).
    pub fn unnamed(&self, meshes: &[(u64, u32)]) -> bool {
        meshes.iter().any(|(m, _)| self.held.get(m).is_some_and(|h| !h.named))
    }

    pub fn name(&mut self, ctx: &VkContext, meshes: &[(u64, u32)], vertices: vk::Buffer) {
        for (m, _) in meshes {
            if let Some(h) = self.held.get_mut(m).filter(|h| !h.named) {
                let b = &h.bufs;
                name_buffers(ctx, h.set, &[b[0].buffer, b[1].buffer, b[2].buffer, b[3].buffer, b[4].buffer, vertices]);
                h.named = true;
            }
        }
    }

    /// The passes of each of `meshes` ((mesh, its first vertex)), one after another; what they write is there for what is
    /// recorded after the caller's barrier.
    pub fn record(&self, ctx: &VkContext, cmd: vk::CommandBuffer, meshes: &[(u64, u32)]) {
        let these: Vec<(&Held, u32)> = meshes.iter().filter_map(|&(m, first)| Some((self.held.get(&m)?, first))).collect();
        if these.is_empty() {
            return;
        }
        for (h, _) in &these {
            send(ctx, cmd, &h.bufs[1], bytemuck::cast_slice(&h.patch.side_words(&h.by)));
        }
        for pass in 0..PASSES.len() {
            barrier(ctx, cmd);
            unsafe { ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipes[pass]) };
            for (h, first) in &these {
                let mut push = h.push;
                push[0] = [h.patch.points, h.patch.faces, h.drawn.verts.len() as u32, h.drawn.verts.len() as u32][pass];
                push[1] = *first;
                unsafe {
                    let d = &ctx.device;
                    d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[h.set], &[]);
                    d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::cast_slice(&push));
                    d.cmd_dispatch(cmd, push[0].div_ceil(GROUP), 1, 1);
                }
            }
        }
    }

    /// `meshes` hold their last move.
    pub fn done(&mut self, meshes: &[(u64, u32)]) {
        for (m, _) in meshes {
            if let Some(h) = self.held.get_mut(m) {
                h.due = false;
            }
        }
    }
}
