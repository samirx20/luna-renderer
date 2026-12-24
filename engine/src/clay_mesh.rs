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
    pub fn is_empty(&self) -> bool {
        self.vertices.at.is_empty() && self.indices.at.is_empty()
    }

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
