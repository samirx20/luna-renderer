//! The light tree (Conty and Kulla, "Importance Sampling of Many Lights with Adaptive Tree Splitting", 2018): a binary tree
//! over the lights that stand somewhere, each node with their box, energy and cone, which lights.slang walks to pick one.
//! The lights lie in the tree's own order, so that every node's are one run of them.
//!
//! Built when a light comes or goes. While the same ones are there, one that moves or changes has the tree fitted to it:
//! every light keeps its place and the nodes above are made anew from the leaves up, as Embree and OptiX refit a BVH. A
//! tree fitted that far from what it was built for that it picks badly (`WORN`) is built again.

use glam::Vec3;

use crate::types::{GpuLight, LIGHT_DISK, LIGHT_EMISSIVE_MESH, LIGHT_RECT, LIGHT_SPOT, LIGHT_TRIANGLE};

/// How much more a fitted tree may cost (`cost`) than the one built before it is built again.
const WORN: f32 = 1.5;
/// `Node::child1` of a leaf.
const LEAF: u32 = 0xFFFF_FFFF;

#[derive(Clone, Copy)]
struct Item {
    /// which of the lights given
    from: u32,
    bmin: Vec3,
    bmax: Vec3,
    centroid: Vec3,
    energy: f32,
    axis: Vec3,
    theta_o: f32,
    theta_e: f32,
}

/// `child0`: its first child, a leaf's light. `split`: the first light of its second child, a leaf's own. (Both lights by
/// their place among the local ones.)
#[derive(Clone, Copy)]
struct Node {
    bmin: Vec3,
    bmax: Vec3,
    energy: f32,
    axis: Vec3,
    theta_o: f32,
    theta_e: f32,
    child0: u32,
    child1: u32,
    split: u32,
}

pub struct LightTree {
    /// the lights it stands on, as given: each one's kind, and the instance of one that is a glowing mesh
    of: Vec<(u32, u32)>,
    /// which of them lies at each place
    order: Vec<u32>,
    /// a node before its children: the first is the root
    nodes: Vec<Node>,
    /// its cost when it was built
    built: f32,
}

impl LightTree {
    /// The tree over `locals`, which are put in its order: `held` fitted to them when it stands on the same ones.
    pub fn lay(held: Option<LightTree>, locals: &mut [GpuLight]) -> LightTree {
        let of: Vec<(u32, u32)> = locals
            .iter()
            .map(|l| {
                let kind = l.pos_type[3].to_bits();
                (kind, if kind == LIGHT_EMISSIVE_MESH { l.extra[0].to_bits() } else { 0 })
            })
            .collect();
        let items: Vec<Item> = locals.iter().enumerate().map(|(i, l)| item(i as u32, l)).collect();
        let fitted = held.filter(|t| t.of == of).and_then(|mut t| {
            t.fit(&items);
            (t.cost() <= WORN * t.built).then_some(t)
        });
        let tree = fitted.unwrap_or_else(|| {
            let mut laid = items.clone();
            let mut nodes = Vec::with_capacity(laid.len() * 2);
            let end = laid.len();
            build(&mut laid, 0, end, &mut nodes);
            let mut t = LightTree { of, order: laid.iter().map(|i| i.from).collect(), nodes, built: 0.0 };
            t.fit(&items);
            t.built = t.cost();
            t
        });
        let given = locals.to_vec();
        for (to, &from) in locals.iter_mut().zip(&tree.order) {
            *to = given[from as usize];
        }
        tree
    }

    /// Every node made of `items` (in the order given), the leaves first.
    fn fit(&mut self, items: &[Item]) {
        for i in (0..self.nodes.len()).rev() {
            let n = self.nodes[i];
            let of = if n.child1 == LEAF {
                let it = items[self.order[n.child0 as usize] as usize];
                Node { bmin: it.bmin, bmax: it.bmax, energy: it.energy, axis: it.axis, theta_o: it.theta_o, theta_e: it.theta_e, ..n }
            } else {
                let (l, r) = (self.nodes[n.child0 as usize], self.nodes[n.child1 as usize]);
                let (axis, theta_o, theta_e) = cone_union(l.axis, l.theta_o, l.theta_e, r.axis, r.theta_o, r.theta_e);
                Node { bmin: l.bmin.min(r.bmin), bmax: l.bmax.max(r.bmax), energy: l.energy + r.energy, axis, theta_o, theta_e, ..n }
            };
            self.nodes[i] = of;
        }
    }

    /// What its splits are chosen by, summed: each node's surface by its energy, as shares of the root's. The scene made
    /// larger or brighter costs the same.
    fn cost(&self) -> f32 {
        let of = |n: &Node| (bbox_area(n.bmin, n.bmax) + 1e-4) * n.energy;
        self.nodes.first().map_or(0.0, |root| self.nodes.iter().map(of).sum::<f32>() / of(root))
    }

    /// It as the card reads it, its lights' places counted from `first_local`: 8 words (magic 2, the root, how many nodes,
    /// the first local light and how many, then the glowing instances' table and the analytic lights' list, which the
    /// caller lays after it), and 16 a node.
    pub fn words(&self, first_local: usize) -> Vec<u32> {
        let first = first_local as u32;
        let mut words = Vec::with_capacity(8 + self.nodes.len() * 16);
        words.extend([2, 0, self.nodes.len() as u32, first, self.order.len() as u32, 0, 0, 1]);
        for n in &self.nodes {
            words.extend([n.bmin.x, n.bmin.y, n.bmin.z, n.energy, n.bmax.x, n.bmax.y, n.bmax.z].map(f32::to_bits));
            words.push(if n.child1 == LEAF { first + n.child0 } else { n.child0 });
            words.extend([n.axis.x, n.axis.y, n.axis.z, n.theta_o.cos(), n.theta_e.cos()].map(f32::to_bits));
            words.push(n.child1);
            words.push(first + n.split);
            // sin(theta_o): wfLightTreeImportance bounds the cone angle with cos / sin identities, no trig
            words.push(n.theta_o.sin().max(0.0).to_bits());
        }
        words
    }
}

/// Where a light is, how much it gives, and which way.
fn item(from: u32, l: &GpuLight) -> Item {
    let pi = std::f32::consts::PI;
    let p = Vec3::new(l.pos_type[0], l.pos_type[1], l.pos_type[2]);
    let lt = l.pos_type[3].to_bits();
    let (bmin, bmax) = if lt == LIGHT_RECT {
        let t = Vec3::new(l.tangent_width[0], l.tangent_width[1], l.tangent_width[2]) * (0.5 * l.tangent_width[3].abs());
        let b = Vec3::new(l.bitangent_height[0], l.bitangent_height[1], l.bitangent_height[2]) * (0.5 * l.bitangent_height[3].abs());
        let ext = t.abs() + b.abs();
        (p - ext, p + ext)
    } else if lt == LIGHT_EMISSIVE_MESH {
        (
            Vec3::new(l.tangent_width[0], l.tangent_width[1], l.tangent_width[2]),
            Vec3::new(l.bitangent_height[0], l.bitangent_height[1], l.bitangent_height[2]),
        )
    } else if lt == LIGHT_TRIANGLE {
        let p1 = p + Vec3::new(l.tangent_width[0], l.tangent_width[1], l.tangent_width[2]);
        let p2 = p + Vec3::new(l.bitangent_height[0], l.bitangent_height[1], l.bitangent_height[2]);
        (p.min(p1).min(p2), p.max(p1).max(p2))
    } else {
        let r = l.tangent_width[3].abs().max(1e-3);
        (p - Vec3::splat(r), p + Vec3::splat(r))
    };
    let lum = (0.2126 * l.color_area[0] + 0.7152 * l.color_area[1] + 0.0722 * l.color_area[2]).max(0.0);
    let intensity = l.dir_intensity[3].abs();
    let lflags = (l.extra[2] + 0.5) as u32;
    let area_factor = if (lflags & 1) != 0 { 1.0 } else { l.color_area[3].max(1e-4) };
    let energy = (lum * intensity * area_factor).max(1e-4);

    let dir_v = Vec3::new(l.dir_intensity[0], l.dir_intensity[1], l.dir_intensity[2]);
    let dir_n = if dir_v.length_squared() > 1e-6 { dir_v.normalize() } else { Vec3::Y };
    let (axis, theta_o, theta_e) = match lt {
        LIGHT_RECT => {
            let spread_cos = l.extra[1];
            let te = if spread_cos > 0.001 { spread_cos.clamp(-1.0, 1.0).acos() } else { pi * 0.5 };
            (dir_n, 0.0, te)
        }
        LIGHT_DISK => (dir_n, 0.0, pi * 0.5),
        LIGHT_SPOT => {
            let cos_outer = l.bitangent_height[3].clamp(-1.0, 1.0);
            (dir_n, 0.0, cos_outer.acos())
        }
        _ => (Vec3::Y, pi, pi), // LIGHT_SPHERE omnidirectional
    };

    Item { from, bmin, bmax, centroid: 0.5 * (bmin + bmax), energy, axis, theta_o, theta_e }
}

fn cone_union(
    mut a_ax: Vec3, mut a_to: f32, a_te: f32,
    mut b_ax: Vec3, mut b_to: f32, b_te: f32,
) -> (Vec3, f32, f32) {
    let pi = std::f32::consts::PI;
    let te = a_te.max(b_te);
    if a_to >= pi - 1e-4 || b_to >= pi - 1e-4 {
        return (Vec3::Y, pi, pi.max(te));
    }
    if b_to > a_to {
        std::mem::swap(&mut a_ax, &mut b_ax);
        std::mem::swap(&mut a_to, &mut b_to);
    }
    let cos_d = a_ax.dot(b_ax).clamp(-1.0, 1.0);
    let theta_d = cos_d.acos();
    if (theta_d + b_to).min(pi) <= a_to {
        return (a_ax, a_to, te);
    }
    let theta_o = 0.5 * (a_to + theta_d + b_to);
    if theta_o >= pi - 1e-4 {
        return (Vec3::Y, pi, te);
    }
    let theta_r = theta_o - a_to;
    let sin_d = theta_d.sin();
    let ax = if sin_d < 1e-4 {
        a_ax
    } else {
        ((a_ax * (theta_d - theta_r).sin() + b_ax * theta_r.sin()) / sin_d)
            .normalize_or_zero()
    };
    let ax = if ax.length_squared() > 1e-6 { ax } else { a_ax };
    (ax, theta_o, te)
}

fn bbox_area(bmin: Vec3, bmax: Vec3) -> f32 {
    let e = (bmax - bmin).max(Vec3::ZERO);
    2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
}

/// `items[start..end]` put in the order of the tree over them, its nodes (what they join alone: `fit` makes the rest) after
/// those there are. The first one's place.
fn build(items: &mut [Item], start: usize, end: usize, nodes: &mut Vec<Node>) -> u32 {
    let at = nodes.len();
    let first = start as u32;
    nodes.push(Node { bmin: Vec3::ZERO, bmax: Vec3::ZERO, energy: 0.0, axis: Vec3::Y, theta_o: 0.0, theta_e: 0.0, child0: first, child1: LEAF, split: first });
    if end - start == 1 {
        return at as u32;
    }

    // 8-bin flux-weighted SAH split across X, Y, Z
    let mut best_cost = f32::INFINITY;
    let mut best_axis = 0usize;
    let mut best_split = 0.0f32;
    let mut found_split = false;

    for ax in 0..3usize {
        let mut cmin = f32::INFINITY;
        let mut cmax = f32::NEG_INFINITY;
        for it in &items[start..end] {
            let c = it.centroid[ax];
            if c < cmin { cmin = c; }
            if c > cmax { cmax = c; }
        }
        let span = cmax - cmin;
        if span < 1e-5 { continue; }
        let inv_span = 8.0 / span;

        let mut bin_min = [Vec3::splat(f32::INFINITY); 8];
        let mut bin_max = [Vec3::splat(f32::NEG_INFINITY); 8];
        let mut bin_e = [0.0f32; 8];
        let mut bin_cnt = [0u32; 8];

        for it in &items[start..end] {
            let b = (((it.centroid[ax] - cmin) * inv_span) as usize).min(7);
            bin_min[b] = bin_min[b].min(it.bmin);
            bin_max[b] = bin_max[b].max(it.bmax);
            bin_e[b] += it.energy;
            bin_cnt[b] += 1;
        }

        let mut l_min = [Vec3::splat(f32::INFINITY); 7];
        let mut l_max = [Vec3::splat(f32::NEG_INFINITY); 7];
        let mut l_e = [0.0f32; 7];
        let mut l_cnt = [0u32; 7];
        let mut acc_min = Vec3::splat(f32::INFINITY);
        let mut acc_max = Vec3::splat(f32::NEG_INFINITY);
        let mut acc_e = 0.0f32;
        let mut acc_cnt = 0u32;
        for p in 0..7 {
            if bin_cnt[p] > 0 {
                acc_min = acc_min.min(bin_min[p]);
                acc_max = acc_max.max(bin_max[p]);
                acc_e += bin_e[p];
                acc_cnt += bin_cnt[p];
            }
            l_min[p] = acc_min;
            l_max[p] = acc_max;
            l_e[p] = acc_e;
            l_cnt[p] = acc_cnt;
        }

        let mut r_min = Vec3::splat(f32::INFINITY);
        let mut r_max = Vec3::splat(f32::NEG_INFINITY);
        let mut r_e = 0.0f32;
        let mut r_cnt = 0u32;
        for p in (0..7).rev() {
            if bin_cnt[p + 1] > 0 {
                r_min = r_min.min(bin_min[p + 1]);
                r_max = r_max.max(bin_max[p + 1]);
                r_e += bin_e[p + 1];
                r_cnt += bin_cnt[p + 1];
            }
            if l_cnt[p] > 0 && r_cnt > 0 {
                let cost = (bbox_area(l_min[p], l_max[p]) + 1e-4) * l_e[p]
                    + (bbox_area(r_min, r_max) + 1e-4) * r_e;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = ax;
                    best_split = cmin + (p + 1) as f32 * (span / 8.0);
                    found_split = true;
                }
            }
        }
    }

    let mut mid = if found_split {
        let mut i = start;
        let mut j = end;
        while i < j {
            if items[i].centroid[best_axis] < best_split {
                i += 1;
            } else {
                j -= 1;
                items.swap(i, j);
            }
        }
        i
    } else {
        (start + end) / 2
    };
    if mid <= start || mid >= end {
        mid = (start + end) / 2;
    }

    let child0 = build(items, start, mid, nodes);
    let child1 = build(items, mid, end, nodes);
    nodes[at] = Node { child0, child1, split: mid as u32, ..nodes[at] };
    at as u32
}
