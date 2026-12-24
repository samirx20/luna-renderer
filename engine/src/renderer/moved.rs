//! Points the host moves, into the mesh where it lies (crate::moved does the work on the card).

use super::RtRenderer;
use crate::moved::{Lies, Moved, Movers};
use crate::types::GpuVertex;

impl RtRenderer {
    /// New places and normals for vertices of a mesh already set; where all of them move, tangents to match. All else of it
    /// stays, and neither the scene nor another mesh's BLAS is touched. False: nothing changed, and the host sends the whole
    /// mesh. One being dragged on the card (grab.rs) is let go by it.
    pub fn move_mesh_verts(&mut self, id: u64, m: &Moved) -> bool {
        // (strands: a BLAS of segments, not these triangles)
        if self.mesh_curves.contains_key(&id) || !self.meshes.get(&id).is_some_and(|x| m.fits(x.vertices.len())) {
            return false;
        }
        // (bent, and the card alone has it: as it was sent it is with the host)
        if self.wears(id) && self.meshes.get(&id).is_some_and(|x| x.away()) {
            return false;
        }
        // runs that wait to be written come first
        if self.clay_patches.has(id) && !self.scene_dirty {
            self.lay_clay_patches();
        }
        self.moved_where_it_lies(id, m) || self.moved_here(id, m)
    }

    /// On the card. False: it doesn't lie there alone as it is now, or the processor reads its triangles.
    fn moved_where_it_lies(&mut self, id: u64, m: &Moved) -> bool {
        if self.read_here(id) || self.moved_on_card(id) || self.lights_by(id) || self.deforms(id) || self.clay_patches.has(id) {
            return false;
        }
        let Some(stamp) = self.lies_alone(id).filter(|&s| s == self.stamps.of(id).mesh) else { return false };
        let range = self.scene_ranges.iter().find(|r| r.mesh_id == id).copied();
        let (Some(r), Some(v), Some(i)) = (range, self.vertex_buf.as_ref(), self.index_buf.as_ref()) else { return false };
        let at = Lies { vertices: v.buffer, indices: i.buffer, v_off: r.v_off, i_off: r.i_off, v_cnt: r.v_cnt, tri_cnt: r.tri_cnt };
        if self.movers.is_none() && !self.movers_failed {
            match Movers::new(&self.ctx) {
                Ok(x) => self.movers = Some(x),
                Err(e) => {
                    eprintln!("[rostrum-rt] {e}; moved meshes are written by the processor");
                    self.movers_failed = true;
                }
            }
        }
        self.hold_bounds(id);
        let Some(movers) = self.movers.as_mut() else { return false };
        if let Err(e) = movers.lay(&self.ctx, &at, m) {
            eprintln!("[rostrum-rt] {e}; written by the processor");
            return false;
        }
        if let Some(x) = self.meshes.get_mut(&id).filter(|x| !x.away()) {
            x.let_go(stamp);
        }
        let b = m.bounds();
        if let Some(e) = self.mesh_local_aabb.get_mut(&id) {
            if m.whole() {
                e.1 = b;
            }
            for k in 0..3 {
                e.1[k] = e.1[k].min(b[k]);
                e.1[3 + k] = e.1[3 + k].max(b[3 + k]);
            }
        }
        // another shape lies there now: no mesh sent as it was may share the place, no BLAS of before is it
        self.dynamic_meshes.insert(id);
        self.stamps.mesh_moved(id);
        for ri in 0..self.scene_ranges.len() {
            if self.scene_ranges[ri].mesh_id == id {
                self.lies_as_it_is(ri);
            }
        }
        if !self.accel_pending && self.tlas.is_some() {
            self.blas_refit_pending.insert(id);
        }
        self.verts_moved = true;
        self.hash_cache_dirty = true;
        self.rt_derived_stale |= self.has_emissive_meshes;
        self.shadow_casters_serial = self.shadow_casters_serial.wrapping_add(1);
        self.still_frames = 0;
        if !self.lock_accum {
            self.accum_index = 0;
        }
        true
    }

    /// In the copy of it here, brought back when there is none, and sent from it.
    fn moved_here(&mut self, id: u64, m: &Moved) -> bool {
        if !self.mesh_here(id) {
            return false;
        }
        let Ok(indices) = self.indices_now(id) else { return false };
        let Some(mut all) = self.meshes.get(&id).and_then(|x| x.vertices.all()).map(|v| v.to_vec()) else { return false };
        m.put(&mut all, &indices);
        if m.whole() {
            return self.update_mesh_verts(id, &[(0, all.len() as u32)], &all);
        }
        let mut at: Vec<u32> = m.at.to_vec();
        at.sort_unstable();
        let mut runs: Vec<(u32, u32)> = Vec::new();
        for v in at {
            match runs.last_mut() {
                Some(r) if r.0 + r.1 == v => r.1 += 1,
                _ => runs.push((v, 1)),
            }
        }
        let some: Vec<GpuVertex> = runs.iter().flat_map(|&(f, c)| &all[f as usize..(f + c) as usize]).copied().collect();
        self.update_mesh_verts(id, &runs, &some)
    }
}
