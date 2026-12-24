//! A clay's surface patched where it lies (rt_patch_mesh). A clay is one mesh of fixed size with spare room in it (the
//! host's pool, hydra/clay_pool.h): a dab moves some of its vertices and turns some of its triangles, so what a frame
//! has to send is those runs, into gVertices, gIndices and the raster's clay mask, in copies the queue runs ahead of the
//! frame. The mesh keeps its place, its instances and its draw; nothing of the scene is uploaded and nothing waits.
//!
//! Standard: Blender's sculpt mode sends only the dirty nodes' vertex buffers; ours keeps them in one buffer.
//!
//! The card has the only copy of a clay: a run waits here with its data until it is laid, and what lies between two runs
//! is not sent.
//!
//! No Vulkan here: renderer.rs `patch_mesh` / `lay_clay_patches` call it, and the tests hold a run of patches against
//! a fresh upload without a card.

use std::collections::{BTreeMap, HashMap};

use crate::renderer::MeshCpu;
use crate::scene_geometry::MeshRange;
use crate::types::GpuVertex;

/// New elements for runs (first, count) of an array, back to back.
#[derive(Clone, Copy, Debug)]
pub struct Runs<'a, T> {
    pub at: &'a [(u32, u32)],
    pub data: &'a [T],
}

impl<T: Copy> Runs<'_, T> {
    fn fits(&self, len: usize) -> bool {
        let mut total = 0u64;
        for &(first, count) in self.at {
            if count == 0 || first as u64 + count as u64 > len as u64 {
                return false;
            }
            total += count as u64;
        }
        total == self.data.len() as u64
    }

    fn put(&self, to: &mut [T]) {
        let mut k = 0usize;
        for &(first, count) in self.at {
            let (f, c) = (first as usize, count as usize);
            to[f..f + c].copy_from_slice(&self.data[k..k + c]);
            k += c;
        }
    }
}

/// What a clay's dab changed: vertices, triangles' corners, and the mask shade of those same vertices (empty: the
/// mesh has none, or keeps what it has).
#[derive(Clone, Copy, Debug)]
pub struct MeshPatch<'a> {
    pub vertices: Runs<'a, GpuVertex>,
    pub indices: Runs<'a, u32>,
    pub shade: &'a [f32],
}

impl MeshPatch<'_> {
    /// Whether `m` can take it: every run inside the mesh, every corner a vertex of it, a shade only where it has one.
    pub fn fits(&self, m: &MeshCpu) -> bool {
        let n = m.vertices.len();
        let shade = self.shade.is_empty() || (self.shade.len() == self.vertices.data.len() && m.mask_shade.len() == n);
        shade
            && !(self.vertices.at.is_empty() && self.indices.at.is_empty())
            && self.vertices.fits(n)
            && self.indices.fits(m.indices.len())
            && self.indices.data.iter().all(|&i| (i as usize) < n)
    }

    /// Into what is here of the mesh (`fits` holds): its shades always, its triangles when it has a copy of them.
    pub fn put(&self, m: &mut MeshCpu) {
        if let (Some(v), Some(i)) = (m.vertices.all_mut(), m.indices.all_mut()) {
            self.vertices.put(v);
            self.indices.put(i);
        }
        if !self.shade.is_empty() {
            Runs { at: self.vertices.at, data: self.shade }.put(&mut m.mask_shade);
        }
    }
}

/// New elements of an array by where they start, no two over each other.
#[derive(Debug)]
struct Laid<T>(BTreeMap<u32, Vec<T>>);

impl<T> Default for Laid<T> {
    fn default() -> Self {
        Self(BTreeMap::new())
    }
}

impl<T: Copy> Laid<T> {
    /// `data` from `first` on, over what was there.
    fn lay(&mut self, first: u32, data: &[T]) {
        let end = first + data.len() as u32;
        let mut past: Option<Vec<T>> = None;
        if let Some((&s, run)) = self.0.range_mut(..first).next_back() {
            if s + run.len() as u32 > first {
                let cut = run.split_off((first - s) as usize);
                past = cut.get(data.len()..).filter(|p| !p.is_empty()).map(|p| p.to_vec());
            }
        }
        let within: Vec<u32> = self.0.range(first..end).map(|(&s, _)| s).collect();
        for s in within {
            let run = self.0.remove(&s).unwrap_or_default();
            if let Some(p) = run.get((end - s) as usize..).filter(|p| !p.is_empty()) {
                past = Some(p.to_vec());
            }
        }
        if let Some(p) = past {
            self.0.insert(end, p);
        }
        self.0.insert(first, data.to_vec());
    }

    fn lay_all(&mut self, runs: &Runs<T>) {
        let mut k = 0usize;
        for &(first, count) in runs.at {
            self.lay(first, &runs.data[k..k + count as usize]);
            k += count as usize;
        }
    }

    fn put(&self, to: &mut [T]) {
        for (&first, run) in &self.0 {
            if let Some(t) = to.get_mut(first as usize..first as usize + run.len()) {
                t.copy_from_slice(run);
            }
        }
    }

    fn end(&self) -> usize {
        self.0.last_key_value().map_or(0, |(&s, r)| s as usize + r.len())
    }
}

#[derive(Debug, Default)]
struct Patched {
    vertices: Laid<GpuVertex>,
    indices: Laid<u32>,
    shade: bool,
    /// vertices came without the triangles on them: any may have moved
    loose: bool,
}

/// The runs the card has not seen, per mesh, with their data.
#[derive(Debug, Default)]
pub struct PatchQueue(BTreeMap<u64, Patched>);

/// One buffer's copies: byte offset, bytes.
pub type Copies<'a> = Vec<(u64, &'a [u8])>;

/// What `PatchQueue::copies` says to write.
#[derive(Debug, Default)]
pub struct PatchCopies<'a> {
    pub vertices: Copies<'a>,
    pub indices: Copies<'a>,
    /// per masked range (its index in the scene's ranges): its shades, at their offsets in the mask buffer
    pub shade: Vec<(usize, Copies<'a>)>,
    /// the ranges patched, and which of their triangles turned (first, count; None: only vertices moved)
    pub ranges: Vec<(usize, Option<crate::clay_tree::Runs>)>,
}

impl PatchCopies<'_> {
    pub fn bytes(&self) -> usize {
        self.vertices.iter().chain(&self.indices).chain(self.shade.iter().flat_map(|s| &s.1)).map(|c| c.1.len()).sum()
    }
}

impl PatchQueue {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn has(&self, id: u64) -> bool {
        self.0.contains_key(&id)
    }

    pub fn ids(&self) -> Vec<u64> {
        self.0.keys().copied().collect()
    }

    pub fn forget(&mut self, id: u64) {
        self.0.remove(&id);
    }

    pub fn add(&mut self, id: u64, p: &MeshPatch) {
        let to = self.0.entry(id).or_default();
        to.vertices.lay_all(&p.vertices);
        to.indices.lay_all(&p.indices);
        to.shade |= !p.shade.is_empty();
        to.loose |= p.indices.at.is_empty();
    }

    /// A mesh's waiting runs into its triangles as the card has them.
    pub fn put(&self, id: u64, vertices: &mut [GpuVertex], indices: &mut [u32]) {
        if let Some(p) = self.0.get(&id) {
            p.vertices.put(vertices);
            p.indices.put(indices);
        }
    }

    /// The copies that bring the buffers to the meshes as they are. None: a mesh doesn't lie there as it stands (then
    /// the scene is uploaded).
    pub fn copies<'a>(&'a self, ranges: &[MeshRange], meshes: &'a HashMap<u64, MeshCpu>) -> Option<PatchCopies<'a>> {
        let at: HashMap<u64, usize> = ranges.iter().enumerate().map(|(i, r)| (r.mesh_id, i)).collect();
        let mut out = PatchCopies::default();
        for (id, p) in &self.0 {
            // (a mesh drawn by nothing has no range: its copy goes up when it is drawn)
            let (Some(&ri), Some(m)) = (at.get(id), meshes.get(id)) else { continue };
            let r = &ranges[ri];
            let (nv, ni) = (m.vertices.len(), m.indices.len());
            if r.v_cnt as usize != nv || r.tri_cnt as usize * 3 != ni || p.vertices.end() > nv || p.indices.end() > ni {
                return None;
            }
            let unit = std::mem::size_of::<GpuVertex>() as u64;
            let mut shade: Copies<'a> = Vec::new();
            for (&first, run) in &p.vertices.0 {
                out.vertices.push(((r.v_off + first) as u64 * unit, bytemuck::cast_slice(run)));
                if p.shade && m.mask_shade.len() == nv {
                    let of = &m.mask_shade[first as usize..first as usize + run.len()];
                    shade.push(((r.v_off + first) as u64 * 4, bytemuck::cast_slice(of)));
                }
            }
            if !shade.is_empty() {
                out.shade.push((ri, shade));
            }
            for (&first, run) in &p.indices.0 {
                out.indices.push(((r.i_off + first) as u64 * 4, bytemuck::cast_slice(run)));
            }
            let turned = || match p.loose {
                true => vec![(0, r.tri_cnt)],
                false => p.indices.0.iter().map(|(&at, run)| (at / 3, (at + run.len() as u32).div_ceil(3) - at / 3)).collect(),
            };
            out.ranges.push((ri, (!p.indices.0.is_empty()).then(turned)));
        }
        out.ranges.sort_unstable();
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curves::CurveCaps;
    use crate::scene_geometry::{Scene, SceneGeometry, Stamps, Stream};
    use std::collections::HashSet;
    use glam::Mat4;

    struct Dice(u64);
    impl Dice {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as usize % n
        }
    }

    fn vertex(d: &mut Dice) -> GpuVertex {
        GpuVertex::at([d.below(1000) as f32, d.below(1000) as f32, d.below(1000) as f32])
    }

    fn mesh(d: &mut Dice, verts: usize, tris: usize) -> MeshCpu {
        MeshCpu {
            vertices: (0..verts).map(|_| vertex(d)).collect::<Vec<_>>().into(),
            indices: (0..tris * 3).map(|_| d.below(verts) as u32).collect::<Vec<_>>().into(),
            card: 0,
            material_id: 0,
            object_id: 1,
            display_color: [1.0; 3],
            opaque: true,
            ray_mask: 255,
            transforms: vec![Mat4::IDENTITY],
            prev_transforms: vec![Mat4::IDENTITY],
            mask_shade: vec![1.0; verts],
        }
    }

    /// Some runs of an array of `len`, apart from each other, and how many elements they have.
    fn runs(d: &mut Dice, len: usize) -> (Vec<(u32, u32)>, usize) {
        let (mut out, mut at, mut n) = (vec![], d.below(len), 0);
        while at < len && out.len() < 6 {
            let c = 1 + d.below((len - at).min(40));
            out.push((at as u32, c as u32));
            n += c;
            at += c + 1 + d.below(200);
        }
        (out, n)
    }

    fn write(buf: &mut [u8], copies: &[(u64, &[u8])]) {
        for (at, b) in copies {
            buf[*at as usize..*at as usize + b.len()].copy_from_slice(b);
        }
    }

    #[test]
    fn a_run_of_patches_is_a_fresh_upload() {
        let mut d = Dice(7);
        let mut meshes: HashMap<u64, MeshCpu> = (1..4).map(|id| (id, mesh(&mut d, 900, 1500))).collect();
        let mut stamps = Stamps::default();
        for id in 1..4 {
            stamps.mesh_moved(id);
        }
        let written = (1..4).collect();
        let (uv1, curves, prim_color) = (HashMap::new(), HashMap::new(), HashSet::new());
        let mut geometry = SceneGeometry::default();
        let ranges = {
            let scene = Scene {
                meshes: &meshes,
                uv1: &uv1,
                curves: &curves,
                prim_color: &prim_color,
                stamps: &stamps,
                written: &written,
                caps: CurveCaps { ray_tracing: false, lss: false },
                forced: None,
            };
            let mut change = geometry.sync(&scene);
            for s in [Stream::Vertices, Stream::Indices] {
                geometry.lay_out(s, 8000, false, &mut change);
            }
            geometry.ranges(&scene, &change).0
        };
        let fresh = |meshes: &HashMap<u64, MeshCpu>| {
            let (mut v, mut i, mut s) = (vec![0u8; 8000 * 32], vec![0u8; 8000 * 4 * 3], vec![0u8; 8000 * 4]);
            for r in &ranges {
                let m = &meshes[&r.mesh_id];
                write(&mut v, &[(r.v_off as u64 * 32, bytemuck::cast_slice(m.vertices.all().unwrap()))]);
                write(&mut i, &[(r.i_off as u64 * 4, bytemuck::cast_slice(m.indices.all().unwrap()))]);
                write(&mut s, &[(r.v_off as u64 * 4, bytemuck::cast_slice(&m.mask_shade))]);
            }
            (v, i, s)
        };
        let mut held = fresh(&meshes);
        // the renderer's meshes: their triangles are in the buffers alone
        let mut away = meshes.clone();
        away.values_mut().for_each(|m| m.let_go(1));
        for _ in 0..200 {
            let mut queue = PatchQueue::default();
            let mut changed = 0;
            for _ in 0..1 + d.below(4) {
                let id = 1 + d.below(3) as u64;
                let (vr, vn) = runs(&mut d, 900);
                let (ir, inn) = runs(&mut d, 4500);
                let verts: Vec<GpuVertex> = (0..vn).map(|_| vertex(&mut d)).collect();
                let idx: Vec<u32> = (0..inn).map(|_| d.below(900) as u32).collect();
                let shade: Vec<f32> = (0..vn).map(|_| d.below(100) as f32 / 100.0).collect();
                let p = MeshPatch {
                    vertices: Runs { at: &vr, data: &verts },
                    indices: Runs { at: &ir, data: &idx },
                    shade: &shade,
                };
                let m = meshes.get_mut(&id).unwrap();
                assert!(p.fits(m));
                p.put(m);
                let a = away.get_mut(&id).unwrap();
                assert!(p.fits(a));
                p.put(a);
                assert!(a.away() && a.mask_shade == m.mask_shade);
                queue.add(id, &p);
                changed += vn * 36 + inn * 4;
            }
            // one that is brought back before its runs are laid
            let id = queue.ids()[0];
            let r = ranges.iter().find(|r| r.mesh_id == id).unwrap();
            let (v, i) = (r.v_off as usize * 32, r.i_off as usize * 4);
            let mut verts: Vec<GpuVertex> = held.0[v..v + 900 * 32].chunks_exact(32).map(bytemuck::pod_read_unaligned).collect();
            let mut idx: Vec<u32> = held.1[i..i + 4500 * 4].chunks_exact(4).map(bytemuck::pod_read_unaligned).collect();
            queue.put(id, &mut verts, &mut idx);
            assert!(bytemuck::cast_slice::<_, u8>(&verts) == bytemuck::cast_slice::<_, u8>(meshes[&id].vertices.all().unwrap()));
            assert!(idx == meshes[&id].indices.all().unwrap());

            let copies = queue.copies(&ranges, &away).unwrap();
            assert!(copies.bytes() <= changed, "only the runs go, each element once");
            for (ri, runs) in &copies.ranges {
                let i_off = ranges[*ri].i_off;
                let inside = |k: u32| runs.as_ref().is_some_and(|l| l.iter().any(|r| (r.0..r.0 + r.1).contains(&k)));
                let of_it = copies.indices.iter().map(|c| ((c.0 / 4) as u32, (c.1.len() / 4) as u32)).filter(|c| (i_off..i_off + 4500).contains(&c.0));
                assert!(of_it.flat_map(|c| c.0..c.0 + c.1).all(|i| inside((i - i_off) / 3)), "every triangle written is told");
            }
            write(&mut held.0, &copies.vertices);
            write(&mut held.1, &copies.indices);
            copies.shade.iter().for_each(|s| write(&mut held.2, &s.1));
            drop(copies);
            assert!(held == fresh(&meshes));
        }
    }

    #[test]
    fn a_later_run_lies_over_an_earlier_one() {
        let mut d = Dice(11);
        for _ in 0..500 {
            let (mut laid, mut truth) = (Laid::default(), vec![0u32; 60]);
            for k in 1..12u32 {
                let first = d.below(60);
                let data = vec![k; 1 + d.below(60 - first)];
                truth[first..first + data.len()].copy_from_slice(&data);
                laid.lay(first as u32, &data);
            }
            let mut out = vec![0u32; 60];
            laid.put(&mut out);
            assert_eq!(out, truth);
            let runs: Vec<(usize, usize)> = laid.0.iter().map(|(&s, r)| (s as usize, s as usize + r.len())).collect();
            assert!(runs.iter().all(|r| r.0 < r.1) && runs.windows(2).all(|w| w[0].1 <= w[1].0), "{runs:?}");
            assert_eq!(laid.end(), runs.last().unwrap().1);
        }
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        let mut d = Dice(3);
        let mut m = mesh(&mut d, 10, 4);
        let v = [GpuVertex::at([0.0; 3]); 4];
        let patch = |vr: &[(u32, u32)], vn: usize, ir: &[(u32, u32)], idx: &[u32], shade: &[f32], m: &MeshCpu| {
            MeshPatch { vertices: Runs { at: vr, data: &v[..vn] }, indices: Runs { at: ir, data: idx }, shade }.fits(m)
        };
        assert!(patch(&[(6, 4)], 4, &[(9, 3)], &[0, 9, 1], &[1.0; 4], &m));
        assert!(patch(&[], 0, &[(0, 1)], &[3], &[], &m));
        assert!(!patch(&[], 0, &[], &[], &[], &m), "nothing");
        assert!(!patch(&[(7, 4)], 4, &[], &[], &[], &m), "past the vertices");
        assert!(!patch(&[(0, 3)], 4, &[], &[], &[], &m), "counts that don't add up");
        assert!(!patch(&[(0, 0)], 0, &[], &[], &[], &m), "an empty run");
        assert!(!patch(&[], 0, &[(0, 1)], &[10], &[], &m), "a corner that is no vertex");
        assert!(!patch(&[(0, 4)], 4, &[], &[], &[1.0; 3], &m), "another count of shades");
        m.mask_shade.clear();
        assert!(!patch(&[(0, 4)], 4, &[], &[], &[1.0; 4], &m), "a mesh with no mask");
    }
}
