//! Luna's software ray traversal: a compressed 8-wide BVH (CWBVH, Ylitie, Karras & Laine, "Efficient Incoherent Ray
//! Traversal on GPUs Through Compressed Wide BVHs", HPG 2017) for GPUs without hardware ray tracing.
//!
//! On a GPU without `VK_KHR_ray_query` (`VkContext::supports_rt == false`) the path tracer's kernels are compiled a
//! second time with `LUNA_SOFT_RT=1` (build.rs, `soft_*.spv`): `shaders/soft_rt.slang` then stands in for `RayQuery`
//! with the same calls (TraceRayInline / Proceed / candidates / commit / committed hit) over the buffer this module
//! builds, bound where the acceleration structure is (set 0, binding 0). The shading code is the RT path's own, so
//! the picture is the same, within the noise of the two traversals' float rounding. A GPU with hardware RT never
//! builds or binds any of this.
//!
//! One buffer of 16-byte words (`[u32; 4]`, `U4`), every index absolute in U4 units:
//! - word 0, the header: `[tlas root node, instance count, 0, 0]`; the root is [`NONE`] for an empty scene.
//! - the TLAS nodes, then its instance records ([`INST_U4`] words each, in the TLAS leaves' order);
//! - every BLAS block: its nodes, then its triangles ([`TRI_U4`] words each).
//!
//! A node is the paper's 80 bytes ([`NODE_U4`] words): `p` (float3) and the three exponent bytes plus `imask`; the
//! child node base and the leaf item base; eight `meta` bytes; then the quantized child boxes `qlo` / `qhi` per
//! axis, eight bytes each. A child's box is `p + q * 2^e`, rounded so that it always holds its subtree. `meta`:
//! 0 = empty slot; an inner child `0b001_xxxxx` with `24 + slot` in the low bits (its `imask` bit set); a leaf the
//! unary item count in the top three bits (`001`, `011`, `111`) and the first item's offset from the node's item
//! base in the low five. Inner children are stored one after another in slot order. Slots are given by the child's
//! side of the node centre (slot bit k = the high side of axis k), so a ray visits them near-first by walking the
//! hit bits in `slot ^ octant` order, the octant's bit k set where the ray's direction k is negative.
//!
//! A triangle: `[v0.xyz, v1.x] [v1.yz, v2.xy] [v2.z, primitive index, 0, 0]` in the mesh's own space.
//! An instance: `[blas root, instance index, custom index | mask << 24, flags]`, world-to-object rows 0..2, then
//! object-to-world rows 0..2 (row-major 3x4). `flags` = the Vulkan instance flags byte (`FORCE_OPAQUE` 0x4,
//! `FORCE_NO_OPAQUE` 0x8) | the geometry's own opaque bit ([`INST_GEOMETRY_OPAQUE`]).
//!
//! [`trace`] is the shader's traversal step for step on the CPU: the tests hold it to brute force, and it is the
//! reference the shader follows.

use glam::{Mat4, Vec3, Vec4};

/// No node: the root of an empty scene.
pub const NONE: u32 = u32::MAX;
/// U4 words per node (80 bytes).
pub const NODE_U4: u32 = 5;
/// U4 words per triangle.
pub const TRI_U4: u32 = 3;
/// U4 words per instance record.
pub const INST_U4: u32 = 7;
/// Triangles per BLAS leaf (the paper's three: the unary count fits the meta byte's top bits).
pub const BLAS_MAX_LEAF: usize = 3;
/// Instances per TLAS leaf: instance boxes overlap, so one each.
pub const TLAS_MAX_LEAF: usize = 1;
/// Bit 8 of an instance record's flags: the BLAS geometry is opaque (`blas_geometry_flags(true)`).
pub const INST_GEOMETRY_OPAQUE: u32 = 0x100;
/// Vulkan's `VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR` / `FORCE_NO_OPAQUE_BIT_KHR` (the low flags byte).
pub const INST_FORCE_OPAQUE: u32 = 0x4;
pub const INST_FORCE_NO_OPAQUE: u32 = 0x8;

/// HLSL ray flags the traversal honours (the same values as `RAY_FLAG_*`).
pub const RAY_FLAG_FORCE_OPAQUE: u32 = 0x01;
pub const RAY_FLAG_FORCE_NON_OPAQUE: u32 = 0x02;
pub const RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x04;
pub const RAY_FLAG_CULL_OPAQUE: u32 = 0x40;
pub const RAY_FLAG_CULL_NON_OPAQUE: u32 = 0x80;

/// The traversal stack's depth in the shader (soft_rt.slang `SOFT_RT_STACK`): one entry per level a node group
/// waits at, plus an instance group and a return mark per BLAS entered. [`build_blas`] / [`build_scene`] keep the
/// trees shallow enough ([`max_depth`] is tested against it).
pub const STACK_SIZE: usize = 32;

const BINS: usize = 16;
/// Slab test slack on the far distance (the shader's `SOFT_RT_SLACK`): the quantized boxes are conservative, the
/// division is not exact.
pub const SLAB_SLACK: f32 = 1.000_000_4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub lo: [f32; 3],
    pub hi: [f32; 3],
}

impl Aabb {
    pub const EMPTY: Aabb = Aabb {
        lo: [f32::INFINITY; 3],
        hi: [f32::NEG_INFINITY; 3],
    };

    pub fn grow_point(&mut self, p: [f32; 3]) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(p[k]);
            self.hi[k] = self.hi[k].max(p[k]);
        }
    }

    pub fn grow(&mut self, b: &Aabb) {
        for k in 0..3 {
            self.lo[k] = self.lo[k].min(b.lo[k]);
            self.hi[k] = self.hi[k].max(b.hi[k]);
        }
    }

    pub fn is_valid(&self) -> bool {
        (0..3).all(|k| self.lo[k].is_finite() && self.hi[k].is_finite() && self.lo[k] <= self.hi[k])
    }

    /// Half the surface area (what SAH compares); 0 for an empty box.
    pub fn half_area(&self) -> f32 {
        if !self.is_valid() {
            return 0.0;
        }
        let d = [
            self.hi[0] - self.lo[0],
            self.hi[1] - self.lo[1],
            self.hi[2] - self.lo[2],
        ];
        d[0] * d[1] + d[1] * d[2] + d[2] * d[0]
    }

    pub fn centre(&self) -> [f32; 3] {
        [
            0.5 * (self.lo[0] + self.hi[0]),
            0.5 * (self.lo[1] + self.hi[1]),
            0.5 * (self.lo[2] + self.hi[2]),
        ]
    }

    pub fn contains(&self, b: &Aabb) -> bool {
        (0..3).all(|k| self.lo[k] <= b.lo[k] && b.hi[k] <= self.hi[k])
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Binary SAH tree, then the 8-wide collapse

#[derive(Clone, Copy, Debug)]
struct Bvh2Node {
    bounds: Aabb,
    /// Inner: the two children. Leaf: `count > 0`, items `order[first .. first + count]`.
    left: u32,
    right: u32,
    first: u32,
    count: u32,
}

impl Bvh2Node {
    fn is_leaf(&self) -> bool {
        self.count > 0
    }
}

/// A binned-SAH binary tree over `boxes` (each item's box), leaves of at most `max_leaf` items. Returns the nodes
/// (root first) and the items in leaf order.
fn build_bvh2(boxes: &[Aabb], max_leaf: usize) -> (Vec<Bvh2Node>, Vec<u32>) {
    let n = boxes.len();
    let mut order: Vec<u32> = (0..n as u32).collect();
    let centres: Vec<[f32; 3]> = boxes.iter().map(Aabb::centre).collect();
    let mut nodes: Vec<Bvh2Node> = Vec::with_capacity(2 * n / max_leaf.max(1) + 1);
    nodes.push(Bvh2Node {
        bounds: Aabb::EMPTY,
        left: 0,
        right: 0,
        first: 0,
        count: n as u32,
    });
    let mut work: Vec<(usize, usize, usize)> = vec![(0, 0, n)];
    while let Some((ni, first, count)) = work.pop() {
        let mut bounds = Aabb::EMPTY;
        let mut cb = Aabb::EMPTY;
        for &i in &order[first..first + count] {
            bounds.grow(&boxes[i as usize]);
            cb.grow_point(centres[i as usize]);
        }
        nodes[ni].bounds = bounds;
        if count <= max_leaf {
            nodes[ni].first = first as u32;
            nodes[ni].count = count as u32;
            continue;
        }
        let mid = sah_split(&mut order[first..first + count], boxes, &centres, &cb);
        let (l, r) = (nodes.len(), nodes.len() + 1);
        nodes.push(Bvh2Node {
            bounds: Aabb::EMPTY,
            left: 0,
            right: 0,
            first: 0,
            count: 0,
        });
        nodes.push(Bvh2Node {
            bounds: Aabb::EMPTY,
            left: 0,
            right: 0,
            first: 0,
            count: 0,
        });
        nodes[ni].left = l as u32;
        nodes[ni].right = r as u32;
        nodes[ni].count = 0;
        work.push((r, first + mid, count - mid));
        work.push((l, first, mid));
    }
    (nodes, order)
}

/// Partitions `items` by the cheapest binned SAH plane over the centre bounds `cb`; returns the left count (never
/// 0 or all: a split SAH can't make, all centres at one point for instance, halves the range).
fn sah_split(items: &mut [u32], boxes: &[Aabb], centres: &[[f32; 3]], cb: &Aabb) -> usize {
    let count = items.len();
    let mut best: Option<(f32, usize, usize, f32, f32)> = None; // cost, axis, split bin, lo, scale
    for axis in 0..3 {
        let ext = cb.hi[axis] - cb.lo[axis];
        if !(ext > 0.0) || !ext.is_finite() {
            continue;
        }
        let scale = BINS as f32 / ext;
        let bin_of = |c: f32| (((c - cb.lo[axis]) * scale) as usize).min(BINS - 1);
        let mut bb = [Aabb::EMPTY; BINS];
        let mut bn = [0usize; BINS];
        for &i in items.iter() {
            let b = bin_of(centres[i as usize][axis]);
            bb[b].grow(&boxes[i as usize]);
            bn[b] += 1;
        }
        // right sweep: area and count of bins b.. for each split at b
        let mut right_area = [0.0f32; BINS];
        let mut right_n = [0usize; BINS];
        let mut acc = Aabb::EMPTY;
        let mut accn = 0;
        for b in (1..BINS).rev() {
            acc.grow(&bb[b]);
            accn += bn[b];
            right_area[b] = acc.half_area();
            right_n[b] = accn;
        }
        let mut left = Aabb::EMPTY;
        let mut leftn = 0;
        for b in 1..BINS {
            left.grow(&bb[b - 1]);
            leftn += bn[b - 1];
            if leftn == 0 || right_n[b] == 0 {
                continue;
            }
            let cost = left.half_area() * leftn as f32 + right_area[b] * right_n[b] as f32;
            if best.map_or(true, |x| cost < x.0) {
                best = Some((cost, axis, b, cb.lo[axis], scale));
            }
        }
    }
    if let Some((_, axis, split, lo, scale)) = best {
        let mut i = 0;
        let mut j = count;
        while i < j {
            let c = centres[items[i] as usize][axis];
            if ((((c - lo) * scale) as usize).min(BINS - 1)) < split {
                i += 1;
            } else {
                j -= 1;
                items.swap(i, j);
            }
        }
        if i > 0 && i < count {
            return i;
        }
    }
    count / 2
}

/// The up-to-8 binary nodes a wide node over binary node `n` takes as children: its two, then the largest inner one
/// opened while there is room. A binary leaf at the root is a wide node's only (leaf) child.
fn wide_children(b2: &[Bvh2Node], n: u32) -> Vec<u32> {
    let node = &b2[n as usize];
    if node.is_leaf() {
        return vec![n];
    }
    let mut kids = vec![node.left, node.right];
    while kids.len() < 8 {
        let open = kids
            .iter()
            .enumerate()
            .filter(|(_, &k)| !b2[k as usize].is_leaf())
            .max_by(|a, b| {
                b2[*a.1 as usize]
                    .bounds
                    .half_area()
                    .total_cmp(&b2[*b.1 as usize].bounds.half_area())
            })
            .map(|(i, _)| i);
        let Some(i) = open else { break };
        let k = kids[i] as usize;
        kids[i] = b2[k].left;
        kids.push(b2[k].right);
    }
    kids
}

/// Slot for each child: slot bit k = the child's centre on the high side of axis k of the node centre, given
/// greedily by how far each child sits toward each slot's corner (the paper's octant order).
fn assign_slots(b2: &[Bvh2Node], parent: &Aabb, kids: &[u32]) -> [Option<u32>; 8] {
    let pc = parent.centre();
    let mut cost = [[0.0f32; 8]; 8];
    for (i, &k) in kids.iter().enumerate() {
        let c = b2[k as usize].bounds.centre();
        for (s, row) in cost[i].iter_mut().enumerate().take(8) {
            let mut d = 0.0;
            for axis in 0..3 {
                let dir = if (s >> axis) & 1 == 1 { 1.0 } else { -1.0 };
                d += (c[axis] - pc[axis]) * dir;
            }
            *row = -d;
        }
    }
    let mut slots: [Option<u32>; 8] = [None; 8];
    let mut used_kid = [false; 8];
    for _ in 0..kids.len() {
        let mut best: Option<(f32, usize, usize)> = None;
        for i in 0..kids.len() {
            if used_kid[i] {
                continue;
            }
            for s in 0..8 {
                if slots[s].is_some() {
                    continue;
                }
                if best.map_or(true, |b| cost[i][s] < b.0) {
                    best = Some((cost[i][s], i, s));
                }
            }
        }
        let (_, i, s) = best.expect("a free slot for every child");
        used_kid[i] = true;
        slots[s] = Some(kids[i]);
    }
    slots
}

/// One wide node before its indices become absolute.
#[derive(Clone, Copy, Debug, Default)]
struct WideNode {
    p: [f32; 3],
    e: [u8; 3],
    imask: u8,
    /// First inner child, in wide-node units.
    child: u32,
    /// First leaf item, in item units.
    item: u32,
    meta: [u8; 8],
    qlo: [[u8; 8]; 3],
    qhi: [[u8; 8]; 3],
}

fn pow2_from_biased(e: u8) -> f32 {
    f32::from_bits((e as u32) << 23)
}

/// The exponent byte and quantized bounds of one axis: the smallest power of two that keeps every child box
/// inside `p + q * 2^e` with `q` in 0..=255, the decoded box always holding the real one.
fn quantize_axis(p: f32, ext: f32, los: &[f32], his: &[f32]) -> (u8, Vec<u8>, Vec<u8>) {
    let mut e: i32 = if ext > 0.0 && ext.is_finite() {
        ((ext / 255.0).log2().ceil() as i32).clamp(-126, 127)
    } else {
        -126
    };
    loop {
        let eb = (e + 127) as u8;
        let s = pow2_from_biased(eb);
        let mut ok = true;
        let mut ql = Vec::with_capacity(los.len());
        let mut qh = Vec::with_capacity(los.len());
        for (&lo, &hi) in los.iter().zip(his) {
            let mut a = ((lo - p) / s).floor().clamp(0.0, 255.0) as u32;
            while a > 0 && p + a as f32 * s > lo {
                a -= 1;
            }
            let mut b = ((hi - p) / s).ceil().clamp(0.0, 255.0) as u32;
            while b < 255 && p + (b as f32) * s < hi {
                b += 1;
            }
            if p + a as f32 * s > lo || p + (b as f32) * s < hi {
                ok = false;
                break;
            }
            ql.push(a as u8);
            qh.push(b as u8);
        }
        if ok || e >= 127 {
            return (eb, ql, qh);
        }
        e += 1;
    }
}

/// The 8-wide tree over `boxes`: nodes (root first) and the items in leaf order.
fn build_wide(boxes: &[Aabb], max_leaf: usize) -> (Vec<WideNode>, Vec<u32>) {
    if boxes.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let (b2, order) = build_bvh2(boxes, max_leaf);
    let mut nodes: Vec<WideNode> = vec![WideNode::default()];
    let mut items: Vec<u32> = Vec::with_capacity(order.len());
    let mut work: Vec<(usize, u32)> = vec![(0, 0)];
    while let Some((wi, b)) = work.pop() {
        let kids = wide_children(&b2, b);
        let bounds = b2[b as usize].bounds;
        let slots = assign_slots(&b2, &bounds, &kids);
        let mut node = WideNode {
            p: bounds.lo,
            child: nodes.len() as u32,
            item: items.len() as u32,
            ..WideNode::default()
        };
        let mut los: [Vec<f32>; 3] = Default::default();
        let mut his: [Vec<f32>; 3] = Default::default();
        let mut filled: Vec<usize> = Vec::new();
        for (s, slot) in slots.iter().enumerate() {
            let Some(k) = *slot else { continue };
            let kn = &b2[k as usize];
            if kn.is_leaf() {
                let off = items.len() as u32 - node.item;
                debug_assert!(off < 24 && kn.count as usize <= 3);
                items.extend_from_slice(&order[kn.first as usize..(kn.first + kn.count) as usize]);
                let unary = ((1u32 << kn.count) - 1) as u8;
                node.meta[s] = (unary << 5) | off as u8;
            } else {
                node.imask |= 1 << s;
                node.meta[s] = 0x20 | (24 + s as u8);
                work.push((nodes.len(), k));
                nodes.push(WideNode::default());
            }
            for axis in 0..3 {
                los[axis].push(kn.bounds.lo[axis]);
                his[axis].push(kn.bounds.hi[axis]);
            }
            filled.push(s);
        }
        for axis in 0..3 {
            let (eb, ql, qh) = quantize_axis(
                bounds.lo[axis],
                bounds.hi[axis] - bounds.lo[axis],
                &los[axis],
                &his[axis],
            );
            node.e[axis] = eb;
            for (j, &s) in filled.iter().enumerate() {
                node.qlo[axis][s] = ql[j];
                node.qhi[axis][s] = qh[j];
            }
        }
        nodes[wi] = node;
    }
    (nodes, items)
}

fn pack4(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

/// A node's five words, its child and item bases made absolute.
fn encode_node(n: &WideNode, node_base: u32, item_base: u32, item_stride: u32) -> [[u32; 4]; 5] {
    let ei = (n.e[0] as u32) | ((n.e[1] as u32) << 8) | ((n.e[2] as u32) << 16) | ((n.imask as u32) << 24);
    [
        [n.p[0].to_bits(), n.p[1].to_bits(), n.p[2].to_bits(), ei],
        [
            node_base + NODE_U4 * n.child,
            item_base + item_stride * n.item,
            pack4(&n.meta[0..4]),
            pack4(&n.meta[4..8]),
        ],
        [
            pack4(&n.qlo[0][0..4]),
            pack4(&n.qlo[0][4..8]),
            pack4(&n.qlo[1][0..4]),
            pack4(&n.qlo[1][4..8]),
        ],
        [
            pack4(&n.qlo[2][0..4]),
            pack4(&n.qlo[2][4..8]),
            pack4(&n.qhi[0][0..4]),
            pack4(&n.qhi[0][4..8]),
        ],
        [
            pack4(&n.qhi[1][0..4]),
            pack4(&n.qhi[1][4..8]),
            pack4(&n.qhi[2][0..4]),
            pack4(&n.qhi[2][4..8]),
        ],
    ]
}

// ---------------------------------------------------------------------------------------------------------------
// BLAS and scene

/// One mesh's tree and triangles, indices relative to the block's start (made absolute by [`build_scene`]).
#[derive(Clone, Debug, Default)]
pub struct BlasBlock {
    /// Nodes (root first), then triangles.
    pub words: Vec<[u32; 4]>,
    pub node_count: u32,
    /// The mesh's box in its own space; invalid when it has no triangle.
    pub bounds: Aabb,
}

impl Default for Aabb {
    fn default() -> Self {
        Aabb::EMPTY
    }
}

impl BlasBlock {
    pub fn is_empty(&self) -> bool {
        self.node_count == 0
    }
}

/// The BLAS of one mesh: `positions` its vertices, `indices` three per triangle (local to `positions`). The
/// primitive index is the triangle's place in `indices`, as the hardware BLAS numbers it. Triangles with an index out
/// of range or a non-finite corner are left out (nothing can hit them).
pub fn build_blas(positions: &[[f32; 3]], indices: &[u32]) -> BlasBlock {
    let mut prims: Vec<u32> = Vec::with_capacity(indices.len() / 3);
    let mut boxes: Vec<Aabb> = Vec::with_capacity(indices.len() / 3);
    for (t, tri) in indices.chunks_exact(3).enumerate() {
        let mut b = Aabb::EMPTY;
        let mut ok = true;
        for &i in tri {
            match positions.get(i as usize) {
                Some(p) if p.iter().all(|c| c.is_finite()) => b.grow_point(*p),
                _ => ok = false,
            }
        }
        if ok {
            prims.push(t as u32);
            boxes.push(b);
        }
    }
    let (nodes, items) = build_wide(&boxes, BLAS_MAX_LEAF);
    if nodes.is_empty() {
        return BlasBlock::default();
    }
    let node_count = nodes.len() as u32;
    let tri_base = NODE_U4 * node_count;
    let mut words: Vec<[u32; 4]> = Vec::with_capacity((tri_base + TRI_U4 * items.len() as u32) as usize);
    for n in &nodes {
        words.extend_from_slice(&encode_node(n, 0, tri_base, TRI_U4));
    }
    let mut bounds = Aabb::EMPTY;
    for &it in &items {
        let t = prims[it as usize];
        let i = &indices[3 * t as usize..3 * t as usize + 3];
        let (a, b, c) = (
            positions[i[0] as usize],
            positions[i[1] as usize],
            positions[i[2] as usize],
        );
        bounds.grow(&boxes[it as usize]);
        words.push([a[0].to_bits(), a[1].to_bits(), a[2].to_bits(), b[0].to_bits()]);
        words.push([b[1].to_bits(), b[2].to_bits(), c[0].to_bits(), c[1].to_bits()]);
        words.push([c[2].to_bits(), t, 0, 0]);
    }
    BlasBlock {
        words,
        node_count,
        bounds,
    }
}

/// One TLAS instance (what the hardware path's `AccelerationStructureInstanceKHR` says).
#[derive(Clone, Copy, Debug)]
pub struct SoftInstance {
    /// Index into the `blases` given to [`build_scene`].
    pub blas: u32,
    /// Row-major 3x4 object-to-world.
    pub object_to_world: [[f32; 4]; 3],
    /// `InstanceIndex()`: the place in the TLAS instance list.
    pub instance_index: u32,
    /// `InstanceID()`: the custom index (low 24 bits).
    pub custom_index: u32,
    pub mask: u8,
    /// The Vulkan instance flags byte (`FORCE_OPAQUE` / `FORCE_NO_OPAQUE`).
    pub flags: u8,
    /// The BLAS geometry is opaque.
    pub geometry_opaque: bool,
}

fn rows_to_mat4(r: &[[f32; 4]; 3]) -> Mat4 {
    Mat4::from_cols(
        Vec4::new(r[0][0], r[1][0], r[2][0], 0.0),
        Vec4::new(r[0][1], r[1][1], r[2][1], 0.0),
        Vec4::new(r[0][2], r[1][2], r[2][2], 0.0),
        Vec4::new(r[0][3], r[1][3], r[2][3], 1.0),
    )
}

fn mat4_to_rows(m: &Mat4) -> [[f32; 4]; 3] {
    let t = m.transpose();
    [t.x_axis.to_array(), t.y_axis.to_array(), t.z_axis.to_array()]
}

fn world_box(local: &Aabb, m: &Mat4) -> Aabb {
    let mut b = Aabb::EMPTY;
    for c in 0..8 {
        let p = Vec3::new(
            if c & 1 == 0 { local.lo[0] } else { local.hi[0] },
            if c & 2 == 0 { local.lo[1] } else { local.hi[1] },
            if c & 4 == 0 { local.lo[2] } else { local.hi[2] },
        );
        b.grow_point(m.transform_point3(p).to_array());
    }
    b
}

/// The whole buffer: header, TLAS over `instances`, instance records, then every non-empty BLAS block. Instances
/// with mask 0, an empty BLAS, a singular or non-finite transform are left out (nothing can hit them).
pub fn build_scene(blases: &[&BlasBlock], instances: &[SoftInstance]) -> Vec<[u32; 4]> {
    let mut live: Vec<(SoftInstance, Mat4, Mat4)> = Vec::new();
    let mut boxes: Vec<Aabb> = Vec::new();
    for inst in instances {
        let Some(blas) = blases.get(inst.blas as usize) else {
            continue;
        };
        if inst.mask == 0 || blas.is_empty() {
            continue;
        }
        let o2w = rows_to_mat4(&inst.object_to_world);
        let det = o2w.determinant();
        if !det.is_finite() || det == 0.0 {
            continue;
        }
        let wb = world_box(&blas.bounds, &o2w);
        if !wb.is_valid() {
            continue;
        }
        live.push((*inst, o2w, o2w.inverse()));
        boxes.push(wb);
    }
    let (tlas, order) = build_wide(&boxes, TLAS_MAX_LEAF);
    let tlas_nodes = tlas.len() as u32;
    let inst_base = 1 + NODE_U4 * tlas_nodes;
    // each BLAS block's start
    let mut used = vec![false; blases.len()];
    live.iter().for_each(|l| used[l.0.blas as usize] = true);
    let mut blas_at: Vec<u32> = vec![NONE; blases.len()];
    let mut at = inst_base + INST_U4 * order.len() as u32;
    for (i, b) in blases.iter().enumerate() {
        if !b.is_empty() && used[i] {
            blas_at[i] = at;
            at += b.words.len() as u32;
        }
    }
    let mut words: Vec<[u32; 4]> = Vec::with_capacity(at as usize);
    let root = if tlas.is_empty() { NONE } else { 1 };
    words.push([root, order.len() as u32, 0, 0]);
    for n in &tlas {
        words.extend_from_slice(&encode_node(n, 1, inst_base, INST_U4));
    }
    for &it in &order {
        let (inst, o2w, w2o) = &live[it as usize];
        let flags = (inst.flags as u32) | if inst.geometry_opaque { INST_GEOMETRY_OPAQUE } else { 0 };
        words.push([
            blas_at[inst.blas as usize],
            inst.instance_index,
            (inst.custom_index & 0x00FF_FFFF) | ((inst.mask as u32) << 24),
            flags,
        ]);
        for r in mat4_to_rows(w2o) {
            words.push(r.map(f32::to_bits));
        }
        for r in mat4_to_rows(o2w) {
            words.push(r.map(f32::to_bits));
        }
    }
    for (i, b) in blases.iter().enumerate() {
        let base = blas_at[i];
        if base == NONE {
            continue;
        }
        let start = words.len();
        words.extend_from_slice(&b.words);
        for n in 0..b.node_count as usize {
            let w = &mut words[start + n * NODE_U4 as usize + 1];
            w[0] += base;
            w[1] += base;
        }
    }
    words
}

/// The deepest root-to-leaf path in node levels (TLAS plus the deepest BLAS under it): the shader's stack holds
/// one node group per level and two entries per BLAS entered.
pub fn max_depth(scene: &[[u32; 4]]) -> u32 {
    fn depth(scene: &[[u32; 4]], node: u32, tlas: bool) -> u32 {
        let n = node as usize;
        let imask = scene[n][3] >> 24;
        let base = scene[n + 1];
        let meta = [base[2], base[3]];
        let mut d = 0;
        let mut rank = 0;
        for s in 0..8 {
            let m = (meta[s / 4] >> (8 * (s % 4))) & 0xFF;
            if m == 0 {
                continue;
            }
            if imask & (1 << s) != 0 {
                d = d.max(depth(scene, base[0] + NODE_U4 * rank, tlas));
                rank += 1;
            } else if tlas {
                let off = m & 0x1F;
                let rec = base[1] + INST_U4 * off;
                d = d.max(depth(scene, scene[rec as usize][0], false));
            }
        }
        d + 1
    }
    let root = scene.first().map_or(NONE, |h| h[0]);
    if root == NONE {
        0
    } else {
        depth(scene, root, true)
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The traversal (soft_rt.slang's SoftRayQuery, step for step)

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: [f32; 3],
    pub dir: [f32; 3],
    pub tmin: f32,
    pub tmax: f32,
}

/// A triangle the ray met: what `Candidate*()` / `Committed*()` say.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub t: f32,
    pub instance_index: u32,
    pub custom_index: u32,
    pub primitive_index: u32,
    pub bary: [f32; 2],
}

/// What the caller does with a non-opaque candidate (the body of the `while (q.Proceed())` loop).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnyHit {
    Ignore,
    Commit,
    CommitAndAbort,
}

const KIND_NODE: u32 = 0;
const KIND_TRI: u32 = 1;
const KIND_INST: u32 = 2;
const KIND_RETURN: u32 = 3;

fn f(w: u32) -> f32 {
    f32::from_bits(w)
}

fn safe_inv(d: f32) -> f32 {
    let d = if d.abs() < 1e-20 { 1e-20f32.copysign(d) } else { d };
    1.0 / d
}

/// Möller–Trumbore: `t` and the barycentrics of v1 / v2 (the hardware's), or None.
fn tri_hit(o: [f32; 3], d: [f32; 3], v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> Option<(f32, f32, f32)> {
    let e1 = Vec3::from(v1) - Vec3::from(v0);
    let e2 = Vec3::from(v2) - Vec3::from(v0);
    let dv = Vec3::from(d);
    let p = dv.cross(e2);
    let det = e1.dot(p);
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    let s = Vec3::from(o) - Vec3::from(v0);
    let u = s.dot(p) * inv;
    if !(u >= 0.0 && u <= 1.0) {
        return None;
    }
    let q = s.cross(e1);
    let v = dv.dot(q) * inv;
    if !(v >= 0.0 && u + v <= 1.0) {
        return None;
    }
    Some((e2.dot(q) * inv, u, v))
}

struct Level {
    o: [f32; 3],
    d: [f32; 3],
    inv: [f32; 3],
    oct: u32,
}

impl Level {
    fn new(o: [f32; 3], d: [f32; 3]) -> Self {
        let oct = (d[0] < 0.0) as u32 | (((d[1] < 0.0) as u32) << 1) | (((d[2] < 0.0) as u32) << 2);
        Level {
            o,
            d,
            inv: [safe_inv(d[0]), safe_inv(d[1]), safe_inv(d[2])],
            oct,
        }
    }
}

/// Visits node `n`: its hit inner children as one ordered group (pushed), its hit leaves' items as the returned
/// item mask over the node's item base.
fn visit(scene: &[[u32; 4]], n: u32, lv: &Level, tmin: f32, tmax: f32, stack: &mut Vec<[u32; 2]>) -> (u32, u32) {
    let w0 = scene[n as usize];
    let w1 = scene[n as usize + 1];
    let p = [f(w0[0]), f(w0[1]), f(w0[2])];
    let s = [
        pow2_from_biased((w0[3] & 0xFF) as u8),
        pow2_from_biased(((w0[3] >> 8) & 0xFF) as u8),
        pow2_from_biased(((w0[3] >> 16) & 0xFF) as u8),
    ];
    let imask = w0[3] >> 24;
    let q = [scene[n as usize + 2], scene[n as usize + 3], scene[n as usize + 4]];
    // qlo x, y, z then qhi x, y, z: 8 bytes each across the three words
    let byte = |which: usize, slot: usize| -> f32 {
        let word_index = which * 2 + slot / 4;
        let w = q[word_index / 4][word_index % 4];
        ((w >> (8 * (slot % 4))) & 0xFF) as f32
    };
    let mut inner = 0u32;
    let mut items = 0u32;
    for slot in 0..8 {
        let m = ([w1[2], w1[3]][slot / 4] >> (8 * (slot % 4))) & 0xFF;
        if m == 0 {
            continue;
        }
        let mut tn = tmin;
        let mut tf = tmax;
        for a in 0..3 {
            let lo = p[a] + byte(a, slot) * s[a];
            let hi = p[a] + byte(3 + a, slot) * s[a];
            let t0 = (lo - lv.o[a]) * lv.inv[a];
            let t1 = (hi - lv.o[a]) * lv.inv[a];
            tn = tn.max(t0.min(t1));
            tf = tf.min(t0.max(t1));
        }
        if !(tn <= tf * SLAB_SLACK) {
            continue;
        }
        if imask & (1 << slot) != 0 {
            inner |= 1 << (slot as u32 ^ lv.oct);
        } else {
            let count = (m >> 5).count_ones();
            items |= ((1u32 << count) - 1) << (m & 0x1F);
        }
    }
    if inner != 0 {
        stack.push([n, inner | (KIND_NODE << 24)]);
    }
    (w1[1], items)
}

/// Traces `ray` through `scene` as the shader does: opaque hits commit on the way, non-opaque ones go to `any`.
/// Returns the committed hit.
pub fn trace(scene: &[[u32; 4]], ray: &Ray, flags: u32, mask: u8, mut any: impl FnMut(&Hit) -> AnyHit) -> Option<Hit> {
    let root = scene.first().map_or(NONE, |h| h[0]);
    if root == NONE {
        return None;
    }
    let world = Level::new(ray.origin, ray.dir);
    let mut lv = Level::new(ray.origin, ray.dir);
    let mut stack: Vec<[u32; 2]> = Vec::with_capacity(STACK_SIZE);
    let mut inst: u32 = NONE;
    let mut committed: Option<Hit> = None;
    let mut tmax = ray.tmax;
    let (gbase, gmask) = visit(scene, root, &lv, ray.tmin, tmax, &mut stack);
    let mut group = [gbase, gmask | (KIND_INST << 24)];
    loop {
        let kind = group[1] >> 24;
        let bits = group[1] & 0x00FF_FFFF;
        if bits != 0 && kind == KIND_TRI {
            let b = bits.trailing_zeros();
            group[1] &= !(1 << b);
            let at = (group[0] + TRI_U4 * b) as usize;
            let (a, bb, c) = (scene[at], scene[at + 1], scene[at + 2]);
            let v0 = [f(a[0]), f(a[1]), f(a[2])];
            let v1 = [f(a[3]), f(bb[0]), f(bb[1])];
            let v2 = [f(bb[2]), f(bb[3]), f(c[0])];
            let Some((t, u, v)) = tri_hit(lv.o, lv.d, v0, v1, v2) else {
                continue;
            };
            if !(t >= ray.tmin && t < tmax) {
                continue;
            }
            let rec = scene[inst as usize];
            let iflags = rec[3];
            let opaque = if flags & RAY_FLAG_FORCE_OPAQUE != 0 {
                true
            } else if flags & RAY_FLAG_FORCE_NON_OPAQUE != 0 {
                false
            } else if iflags & INST_FORCE_OPAQUE != 0 {
                true
            } else if iflags & INST_FORCE_NO_OPAQUE != 0 {
                false
            } else {
                iflags & INST_GEOMETRY_OPAQUE != 0
            };
            if (opaque && flags & RAY_FLAG_CULL_OPAQUE != 0) || (!opaque && flags & RAY_FLAG_CULL_NON_OPAQUE != 0) {
                continue;
            }
            let hit = Hit {
                t,
                instance_index: rec[1],
                custom_index: rec[2] & 0x00FF_FFFF,
                primitive_index: c[1],
                bary: [u, v],
            };
            let verdict = if opaque { AnyHit::Commit } else { any(&hit) };
            if verdict != AnyHit::Ignore {
                committed = Some(hit);
                tmax = t;
                if verdict == AnyHit::CommitAndAbort || flags & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH != 0 {
                    return committed;
                }
            }
            continue;
        }
        if bits != 0 && kind == KIND_INST {
            let b = bits.trailing_zeros();
            group[1] &= !(1 << b);
            let at = group[0] + INST_U4 * b;
            let rec = scene[at as usize];
            if (rec[2] >> 24) & mask as u32 == 0 {
                continue;
            }
            if group[1] & 0x00FF_FFFF != 0 {
                stack.push(group);
            }
            stack.push([0, KIND_RETURN << 24]);
            let r = |k: usize| {
                let w = scene[at as usize + 1 + k];
                [f(w[0]), f(w[1]), f(w[2]), f(w[3])]
            };
            let (r0, r1, r2) = (r(0), r(1), r(2));
            let o = world.o;
            let d = world.d;
            let oo = [
                r0[0] * o[0] + r0[1] * o[1] + r0[2] * o[2] + r0[3],
                r1[0] * o[0] + r1[1] * o[1] + r1[2] * o[2] + r1[3],
                r2[0] * o[0] + r2[1] * o[1] + r2[2] * o[2] + r2[3],
            ];
            let od = [
                r0[0] * d[0] + r0[1] * d[1] + r0[2] * d[2],
                r1[0] * d[0] + r1[1] * d[1] + r1[2] * d[2],
                r2[0] * d[0] + r2[1] * d[1] + r2[2] * d[2],
            ];
            lv = Level::new(oo, od);
            inst = at;
            let (gb, gm) = visit(scene, rec[0], &lv, ray.tmin, tmax, &mut stack);
            group = [gb, gm | (KIND_TRI << 24)];
            continue;
        }
        if bits != 0 && kind == KIND_NODE {
            let pos = bits.trailing_zeros();
            group[1] &= !(1 << pos);
            let n = group[0];
            if group[1] & 0x00FF_FFFF != 0 {
                stack.push(group);
            }
            let slot = pos ^ lv.oct;
            let w0 = scene[n as usize];
            let w1 = scene[n as usize + 1];
            let imask = w0[3] >> 24;
            let rank = (imask & ((1u32 << slot) - 1)).count_ones();
            let child = w1[0] + NODE_U4 * rank;
            let in_tlas = inst == NONE;
            let (gb, gm) = visit(scene, child, &lv, ray.tmin, tmax, &mut stack);
            group = [gb, gm | (if in_tlas { KIND_INST } else { KIND_TRI } << 24)];
            continue;
        }
        let Some(top) = stack.pop() else { return committed };
        if top[1] >> 24 == KIND_RETURN {
            lv = Level::new(world.o, world.d);
            inst = NONE;
            group = [0, KIND_INST << 24];
        } else {
            group = top;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }
        fn range(&mut self, a: f32, b: f32) -> f32 {
            a + (b - a) * self.next()
        }
    }

    fn soup(rng: &mut Rng, n: usize, spread: f32, size: f32) -> (Vec<[f32; 3]>, Vec<u32>) {
        let mut p = Vec::new();
        let mut idx = Vec::new();
        for t in 0..n {
            let c = [
                rng.range(-spread, spread),
                rng.range(-spread, spread),
                rng.range(-spread, spread),
            ];
            for _ in 0..3 {
                p.push([
                    c[0] + rng.range(-size, size),
                    c[1] + rng.range(-size, size),
                    c[2] + rng.range(-size, size),
                ]);
            }
            idx.extend_from_slice(&[3 * t as u32, 3 * t as u32 + 1, 3 * t as u32 + 2]);
        }
        (p, idx)
    }

    fn identity_rows() -> [[f32; 4]; 3] {
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    }

    fn one_mesh_scene(p: &[[f32; 3]], idx: &[u32], opaque: bool) -> Vec<[u32; 4]> {
        let blas = build_blas(p, idx);
        build_scene(
            &[&blas],
            &[SoftInstance {
                blas: 0,
                object_to_world: identity_rows(),
                instance_index: 0,
                custom_index: 0,
                mask: 0xFF,
                flags: if opaque {
                    INST_FORCE_OPAQUE as u8
                } else {
                    INST_FORCE_NO_OPAQUE as u8
                },
                geometry_opaque: opaque,
            }],
        )
    }

    /// Closest hit over every (instance, triangle), in world space.
    fn brute(tris: &[(u32, u32, [[f32; 3]; 3], u8)], ray: &Ray, mask: u8) -> Option<(f32, u32, u32)> {
        let mut best: Option<(f32, u32, u32)> = None;
        for &(inst, prim, v, m) in tris {
            if m & mask == 0 {
                continue;
            }
            if let Some((t, _, _)) = tri_hit(ray.origin, ray.dir, v[0], v[1], v[2]) {
                if t >= ray.tmin && t < best.map_or(ray.tmax, |b| b.0) {
                    best = Some((t, inst, prim));
                }
            }
        }
        best
    }

    fn random_ray(rng: &mut Rng, spread: f32) -> Ray {
        let o = [
            rng.range(-spread, spread),
            rng.range(-spread, spread),
            rng.range(-spread, spread),
        ];
        let d = Vec3::new(rng.range(-1.0, 1.0), rng.range(-1.0, 1.0), rng.range(-1.0, 1.0)).normalize_or(Vec3::X);
        Ray {
            origin: o,
            dir: d.to_array(),
            tmin: 1e-4,
            tmax: 1e20,
        }
    }

    #[test]
    fn node_is_eighty_bytes_and_meta_encodes_counts() {
        assert_eq!(NODE_U4 as usize * 16, 80);
        let (p, idx) = soup(&mut Rng(7), 40, 10.0, 0.5);
        let b = build_blas(&p, &idx);
        assert!(b.node_count >= 1);
        assert_eq!(b.words.len() as u32, NODE_U4 * b.node_count + TRI_U4 * 40);
        // every leaf meta's unary count is 1, 2 or 3 items, offsets inside 0..24, inner metas 24 + slot
        for n in 0..b.node_count as usize {
            let w0 = b.words[n * 5];
            let w1 = b.words[n * 5 + 1];
            let imask = w0[3] >> 24;
            for s in 0..8 {
                let m = ([w1[2], w1[3]][s / 4] >> (8 * (s % 4))) & 0xFF;
                if imask & (1 << s) != 0 {
                    assert_eq!(m, 0x20 | (24 + s as u32));
                } else if m != 0 {
                    assert!(matches!(m >> 5, 0b001 | 0b011 | 0b111), "meta {m:#x}");
                    assert!((m & 0x1F) + (m >> 5).count_ones() <= 24);
                }
            }
        }
    }

    /// Every triangle sits in exactly one leaf, and each decoded child box holds everything under it.
    #[test]
    fn builder_keeps_every_triangle_once_inside_conservative_boxes() {
        let mut rng = Rng(0x1234_5678);
        let (p, idx) = soup(&mut rng, 3000, 50.0, 1.0);
        let b = build_blas(&p, &idx);
        let scene = &b.words;
        let mut seen = vec![0u32; 3000];
        fn walk(scene: &[[u32; 4]], n: u32, seen: &mut [u32]) -> Aabb {
            let w0 = scene[n as usize];
            let w1 = scene[n as usize + 1];
            let pnt = [f(w0[0]), f(w0[1]), f(w0[2])];
            let s = [
                pow2_from_biased((w0[3] & 0xFF) as u8),
                pow2_from_biased(((w0[3] >> 8) & 0xFF) as u8),
                pow2_from_biased(((w0[3] >> 16) & 0xFF) as u8),
            ];
            let q = [scene[n as usize + 2], scene[n as usize + 3], scene[n as usize + 4]];
            let byte = |which: usize, slot: usize| -> f32 {
                let wi = which * 2 + slot / 4;
                ((q[wi / 4][wi % 4] >> (8 * (slot % 4))) & 0xFF) as f32
            };
            let imask = w0[3] >> 24;
            let mut all = Aabb::EMPTY;
            let mut rank = 0;
            for slot in 0..8 {
                let m = ([w1[2], w1[3]][slot / 4] >> (8 * (slot % 4))) & 0xFF;
                if m == 0 {
                    continue;
                }
                let qb = Aabb {
                    lo: [0, 1, 2].map(|a| pnt[a] + byte(a, slot) * s[a]),
                    hi: [0, 1, 2].map(|a| pnt[a] + byte(3 + a, slot) * s[a]),
                };
                let real = if imask & (1 << slot) != 0 {
                    let r = walk(scene, w1[0] + NODE_U4 * rank, seen);
                    rank += 1;
                    r
                } else {
                    let mut r = Aabb::EMPTY;
                    for k in 0..(m >> 5).count_ones() {
                        let at = (w1[1] + TRI_U4 * ((m & 0x1F) + k)) as usize;
                        let (a, bb, c) = (scene[at], scene[at + 1], scene[at + 2]);
                        r.grow_point([f(a[0]), f(a[1]), f(a[2])]);
                        r.grow_point([f(a[3]), f(bb[0]), f(bb[1])]);
                        r.grow_point([f(bb[2]), f(bb[3]), f(c[0])]);
                        seen[c[1] as usize] += 1;
                    }
                    r
                };
                assert!(qb.contains(&real), "quantized {qb:?} must hold {real:?}");
                all.grow(&real);
            }
            all
        }
        walk(scene, 0, &mut seen);
        assert!(seen.iter().all(|&c| c == 1), "each triangle in exactly one leaf");
    }

    #[test]
    fn closest_hit_matches_brute_force() {
        let mut rng = Rng(42);
        let (p, idx) = soup(&mut rng, 800, 20.0, 2.0);
        let scene = one_mesh_scene(&p, &idx, true);
        assert!(max_depth(&scene) as usize * 2 + 2 <= STACK_SIZE);
        let tris: Vec<(u32, u32, [[f32; 3]; 3], u8)> = idx
            .chunks_exact(3)
            .enumerate()
            .map(|(t, i)| {
                (
                    0,
                    t as u32,
                    [p[i[0] as usize], p[i[1] as usize], p[i[2] as usize]],
                    0xFF,
                )
            })
            .collect();
        let mut hits = 0;
        for _ in 0..2000 {
            let ray = random_ray(&mut rng, 25.0);
            let got = trace(&scene, &ray, 0, 0xFF, |_| AnyHit::Commit);
            let want = brute(&tris, &ray, 0xFF);
            match (got, want) {
                (None, None) => {}
                (Some(g), Some(w)) => {
                    hits += 1;
                    assert!((g.t - w.0).abs() <= 1e-4 * w.0.max(1.0), "t {} vs {}", g.t, w.0);
                    if g.primitive_index != w.2 {
                        assert!(
                            (g.t - w.0).abs() <= 1e-5 * w.0.max(1.0),
                            "a different triangle at another distance"
                        );
                    }
                }
                (g, w) => panic!("traversal {g:?} vs brute force {w:?}"),
            }
        }
        assert!(hits > 200, "the test rays meet the soup ({hits})");
    }

    #[test]
    fn instances_transforms_and_masks_match_brute_force() {
        let mut rng = Rng(99);
        let meshes: Vec<(Vec<[f32; 3]>, Vec<u32>)> = (0..3).map(|_| soup(&mut rng, 200, 3.0, 0.6)).collect();
        let blases: Vec<BlasBlock> = meshes.iter().map(|(p, i)| build_blas(p, i)).collect();
        let mut instances = Vec::new();
        let mut world_tris = Vec::new();
        for k in 0..12u32 {
            let m = Mat4::from_scale_rotation_translation(
                Vec3::new(rng.range(0.5, 2.0), rng.range(0.5, 2.0), rng.range(0.5, 2.0)),
                glam::Quat::from_euler(
                    glam::EulerRot::XYZ,
                    rng.range(0.0, 6.28),
                    rng.range(0.0, 6.28),
                    rng.range(0.0, 6.28),
                ),
                Vec3::new(rng.range(-15.0, 15.0), rng.range(-15.0, 15.0), rng.range(-15.0, 15.0)),
            );
            let mask = if k % 3 == 0 { 0x02 } else { 0x03 };
            let blas = k % 3;
            instances.push(SoftInstance {
                blas,
                object_to_world: mat4_to_rows(&m),
                instance_index: k,
                custom_index: 100 + k,
                mask,
                flags: INST_FORCE_OPAQUE as u8,
                geometry_opaque: true,
            });
            let (p, idx) = &meshes[blas as usize];
            for (t, i) in idx.chunks_exact(3).enumerate() {
                let v = [0, 1, 2].map(|c| m.transform_point3(Vec3::from(p[i[c] as usize])).to_array());
                world_tris.push((k, t as u32, v, mask));
            }
        }
        let scene = build_scene(&blases.iter().collect::<Vec<_>>(), &instances);
        assert_eq!(scene[0][1], 12);
        for ray_mask in [0x01u8, 0x02, 0xFF] {
            let mut hits = 0;
            let mut edge_misses = 0;
            for _ in 0..1500 {
                let ray = random_ray(&mut rng, 20.0);
                let got = trace(&scene, &ray, 0, ray_mask, |_| AnyHit::Commit);
                let want = brute(&world_tris, &ray, ray_mask);
                match (got, want) {
                    (None, None) => {}
                    (Some(g), Some(w)) => {
                        hits += 1;
                        assert!((g.t - w.0).abs() <= 1e-3 * w.0.max(1.0), "t {} vs {}", g.t, w.0);
                        if (g.instance_index, g.primitive_index) != (w.1, w.2) {
                            assert!((g.t - w.0).abs() <= 1e-4 * w.0.max(1.0));
                        } else {
                            assert_eq!(g.custom_index, 100 + g.instance_index);
                        }
                    }
                    // a ray grazing an edge may fall either side in object vs world space: rare, never systematic
                    _ => edge_misses += 1,
                }
            }
            assert!(hits > 50, "mask {ray_mask:#x}: the rays meet the instances ({hits})");
            assert!(
                edge_misses <= 2,
                "mask {ray_mask:#x}: {edge_misses} hit / miss disagreements"
            );
        }
    }

    #[test]
    fn candidates_follow_ray_flags() {
        let mut rng = Rng(5);
        let (p, idx) = soup(&mut rng, 300, 5.0, 1.5);
        let scene = one_mesh_scene(&p, &idx, false);
        let tris: Vec<(u32, u32, [[f32; 3]; 3], u8)> = idx
            .chunks_exact(3)
            .enumerate()
            .map(|(t, i)| {
                (
                    0,
                    t as u32,
                    [p[i[0] as usize], p[i[1] as usize], p[i[2] as usize]],
                    0xFF,
                )
            })
            .collect();
        let mut tested = 0;
        for _ in 0..500 {
            let ray = random_ray(&mut rng, 8.0);
            let Some(w) = brute(&tris, &ray, 0xFF) else { continue };
            tested += 1;
            // a non-opaque instance: every triangle is a candidate; ignoring all leaves no hit
            let mut seen = 0;
            assert!(trace(&scene, &ray, 0, 0xFF, |_| {
                seen += 1;
                AnyHit::Ignore
            })
            .is_none());
            assert!(seen >= 1);
            // committing every candidate ends at the closest
            let g = trace(&scene, &ray, 0, 0xFF, |_| AnyHit::Commit).expect("closest");
            assert!((g.t - w.0).abs() <= 1e-4 * w.0.max(1.0));
            // FORCE_OPAQUE: no candidate at all, the same closest hit
            let mut asked = false;
            let o = trace(&scene, &ray, RAY_FLAG_FORCE_OPAQUE, 0xFF, |_| {
                asked = true;
                AnyHit::Ignore
            })
            .expect("closest");
            assert!(!asked);
            assert_eq!(o.primitive_index, g.primitive_index);
            // accept-first: one commit ends the search; abort likewise
            let mut n = 0;
            assert!(
                trace(&scene, &ray, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFF, |_| {
                    n += 1;
                    AnyHit::Commit
                })
                .is_some()
            );
            assert_eq!(n, 1);
            let mut n = 0;
            trace(&scene, &ray, 0, 0xFF, |_| {
                n += 1;
                AnyHit::CommitAndAbort
            });
            assert_eq!(n, 1);
            // CULL_NON_OPAQUE: nothing left to hit
            assert!(trace(&scene, &ray, RAY_FLAG_CULL_NON_OPAQUE, 0xFF, |_| AnyHit::Commit).is_none());
        }
        assert!(tested > 50);
    }

    #[test]
    fn degenerate_inputs_build_and_trace() {
        // empty scene
        let empty = build_scene(&[], &[]);
        assert_eq!(empty[0][0], NONE);
        let ray = Ray {
            origin: [0.0; 3],
            dir: [0.0, 0.0, 1.0],
            tmin: 0.0,
            tmax: 1e20,
        };
        assert!(trace(&empty, &ray, 0, 0xFF, |_| AnyHit::Commit).is_none());
        // one triangle: the root is a node holding one leaf
        let p = vec![[-1.0, -1.0, 5.0], [1.0, -1.0, 5.0], [0.0, 1.0, 5.0]];
        let s = one_mesh_scene(&p, &[0, 1, 2], true);
        let h = trace(&s, &ray, 0, 0xFF, |_| AnyHit::Commit).expect("hit");
        assert!((h.t - 5.0).abs() < 1e-5);
        assert!((h.bary[0] - 0.25).abs() < 1e-5 && (h.bary[1] - 0.5).abs() < 1e-5);
        // 200 copies of one triangle (one centre): the builder halves instead of looping, the hit is found
        let idx: Vec<u32> = (0..200).flat_map(|_| [0u32, 1, 2]).collect();
        let s = one_mesh_scene(&p, &idx, true);
        assert!(trace(&s, &ray, 0, 0xFF, |_| AnyHit::Commit).is_some());
        // a flat mesh (zero extent on one axis) and a NaN triangle left out
        let mut p2 = p.clone();
        p2.push([f32::NAN, 0.0, 0.0]);
        let s = one_mesh_scene(&p2, &[0, 1, 2, 0, 1, 3], true);
        let h = trace(&s, &ray, 0, 0xFF, |_| AnyHit::Commit).expect("hit");
        assert_eq!(h.primitive_index, 0);
        // an axis-parallel ray (zero direction components)
        let side = Ray {
            origin: [0.0, -0.2, 0.0],
            dir: [0.0, 0.0, 1.0],
            tmin: 0.0,
            tmax: 1e20,
        };
        assert!(trace(&s, &side, 0, 0xFF, |_| AnyHit::Commit).is_some());
    }

    #[test]
    fn deep_scenes_fit_the_shader_stack() {
        let mut rng = Rng(3);
        let (p, idx) = soup(&mut rng, 60_000, 100.0, 0.3);
        let scene = one_mesh_scene(&p, &idx, true);
        assert!(
            max_depth(&scene) as usize + 2 <= STACK_SIZE,
            "depth {}",
            max_depth(&scene)
        );
    }
}
