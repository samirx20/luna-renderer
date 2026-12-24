//! Skinned meshes in the scene: which mesh wears which rig, and its pose laid into the vertex buffer before anything
//! draws or builds from it (deform_gpu.rs does the work on the card).

use std::collections::HashSet;
use std::sync::Arc;

use super::{perf_info_on, RtRenderer, Stream};
use crate::deform_gpu::{read_vertices, RigDesc, RigPose, Rigs};
use crate::grab::{By, Drawn, Grabs, Patch};
use crate::scene_geometry::lies;
use crate::slide::{Place, Slides, Ways, SECOND_UVS};
use crate::strand_ride::At;
use crate::types::GpuVertex;

impl RtRenderer {
    fn rigs(&mut self) -> Option<&mut Rigs> {
        if self.rigs.is_none() && !self.rigs_failed {
            match Rigs::new(&self.ctx) {
                Ok(r) => self.rigs = Some(r),
                Err(e) => {
                    eprintln!("[rostrum-rt] {e}; skinned meshes are bent by the host");
                    self.rigs_failed = true;
                }
            }
        }
        self.rigs.as_mut()
    }

    /// The kernels that bend a skinned mesh and lay the hair on it, made as the window starts: made with the first of each,
    /// they were a part of a character's first picture.
    pub(super) fn bending_ahead(&mut self) {
        let t = std::time::Instant::now();
        self.rigs();
        self.ensure_rider();
        if perf_info_on() {
            eprintln!("perf-info 3d rt.bending kernels made ahead {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        }
    }

    /// The host's number of the rig held as `rig` (None: none).
    pub fn rig_key(&self, rig: u64) -> Option<u64> {
        self.rigs.as_ref().and_then(|r| r.desc(rig)).map(|d| d.key)
    }

    pub fn rig_desc(&self, rig: u64) -> Option<Arc<RigDesc>> {
        self.rigs.as_ref().and_then(|r| r.desc(rig)).cloned()
    }

    pub fn rig_base(&self, rig: u64, key: u64) -> Option<Arc<crate::deform_gpu::RigBase>> {
        self.rigs.as_ref().and_then(|r| r.base(rig, key))
    }

    /// Holds a rig on the card. False: this card can't (the host bends the mesh and sends its points).
    pub fn set_rig(&mut self, rig: u64, desc: Arc<RigDesc>) -> bool {
        if self.rig_key(rig) == Some(desc.key) {
            return true;
        }
        self.drop_rig(rig);
        let t = std::time::Instant::now();
        if self.rigs().is_none() {
            return false;
        }
        let (kernels, points) = (t.elapsed(), desc.points);
        let Some(rigs) = self.rigs.as_mut() else { return false };
        match rigs.set(&self.ctx, rig, desc) {
            Ok(()) => {
                if perf_info_on() {
                    let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
                    eprintln!("perf-info 3d rt.rig {rig} of {points} points on the card {:.0} ms (its kernels {:.0})", ms(t.elapsed()), ms(kernels));
                }
                true
            }
            Err(e) => {
                eprintln!("[rostrum-rt] {e}; this mesh is bent by the host");
                false
            }
        }
    }

    /// The strands that ride on `rig`.
    fn coats_on(&self, rig: u64) -> Vec<u64> {
        self.mesh_rides.iter().filter(|(_, r)| r.rig() == Some(rig)).map(|(&id, _)| id).collect()
    }

    pub fn drop_rig(&mut self, rig: u64) {
        for id in self.coats_on(rig) {
            self.set_mesh_ride(id, None, None);
        }
        let Some(rigs) = self.rigs.as_mut() else { return };
        match rigs.drop_rig(&self.ctx, rig) {
            Ok(meshes) => meshes.into_iter().for_each(|m| self.as_sent(m)),
            Err(e) => eprintln!("[rostrum-rt] {e}"),
        }
    }

    pub(super) fn wears(&self, mesh: u64) -> bool {
        self.rigs.as_ref().is_some_and(|r| r.wears(mesh))
    }

    /// A rig or a drag moves its vertices where they lie: they are not what a copy of it here says.
    pub(super) fn moved_on_card(&self, mesh: u64) -> bool {
        self.wears(mesh) || self.dragged(mesh) || self.clay_cards.as_ref().is_some_and(|c| c.carries(mesh))
    }

    /// The engine drags its points.
    pub(super) fn dragged(&self, mesh: u64) -> bool {
        self.grabs.as_ref().is_some_and(|g| g.holds(mesh))
    }

    /// Its rig came off. A mesh whose copy is here is drawn from it, as it was sent; one the card alone has stays as it was
    /// last bent until the host sends it again.
    fn as_sent(&mut self, mesh: u64) {
        if self.meshes.get(&mesh).is_some_and(|m| !m.away()) {
            self.stamps.mesh_moved(mesh);
            self.mesh_local_aabb.remove(&mesh);
            self.scene_dirty = true;
        }
    }

    /// A mesh about to be replaced or taken out wears no rig (the host puts it on the new one).
    /// Nor does a drag move it. True: it wore one or was dragged, so where it lies it is another shape than the host sent.
    pub(super) fn undress(&mut self, mesh: u64) -> bool {
        self.glow_of.remove(&mesh);
        if let Some(s) = self.slides.as_mut() {
            s.forget(mesh);
        }
        let carried = self.clay_cards.as_mut().filter(|c| c.carries(mesh)).map(|c| c.put_down(&self.ctx, mesh)).is_some();
        let dragged = self.grabs.as_mut().is_some_and(|g| g.let_go(mesh)) || carried;
        match self.rigs.as_mut().map(|r| r.take_off(&self.ctx, mesh)) {
            Some(Ok(wore)) => wore || dragged,
            Some(Err(e)) => {
                eprintln!("[rostrum-rt] {e}");
                true
            }
            None => dragged,
        }
    }

    /// `mesh` is drawn from the points of `rig` from now on: `point` is each vertex's, `key` the host's number for it.
    /// `rig` None: its own again (`as_sent`). False: no such mesh or rig, or it has other vertices.
    pub fn set_mesh_rig(&mut self, mesh: u64, rig: Option<u64>, key: u64, point: &[u32], flipped: bool) -> bool {
        let Some(m) = self.meshes.get(&mesh) else { return false };
        let Some(rigs) = self.rigs.as_mut() else { return rig.is_none() };
        let Some(rig) = rig else {
            match rigs.take_off(&self.ctx, mesh) {
                Ok(true) => self.as_sent(mesh),
                Ok(false) => {}
                Err(e) => eprintln!("[rostrum-rt] {e}"),
            }
            return true;
        };
        if point.len() != m.vertices.len() || self.mesh_curves.contains_key(&mesh) || self.deforms(mesh) {
            return false;
        }
        // (a clay's runs that wait go into its copy)
        if self.clay_patches.has(mesh) && !self.mesh_here(mesh) {
            return false;
        }
        self.clay_patches.forget(mesh);
        self.clays.remove(&mesh);
        // one that lies where only it does is bent there: its triangles alone are looked at here, its vertices by nobody
        let stays = self.meshes.get(&mesh).is_some_and(|m| m.away()) && self.lies_alone(mesh).is_some();
        let indices = match self.indices_now(mesh) {
            Ok(i) => i,
            Err(e) => {
                eprintln!("[rostrum-rt] the triangles of {mesh} are not to be read back: {e}");
                return false;
            }
        };
        let bent = self.wears(mesh);
        let Some(rigs) = self.rigs.as_mut() else { return false };
        if let Err(e) = rigs.wear(&self.ctx, mesh, rig, key, point, flipped, &indices) {
            eprintln!("[rostrum-rt] {e}");
            return false;
        }
        // its vertices are its own from now on, and its BLAS is one that is refitted
        self.dynamic_meshes.insert(mesh);
        self.stamps.mesh_moved(mesh);
        if stays {
            self.bent_where_they_lie(Some(mesh));
        }
        self.scene_dirty |= !(stays && bent);
        self.pose_told(mesh);
        true
    }

    /// A mesh's triangles, from here or off the card.
    pub(super) fn indices_now(&self, mesh: u64) -> Result<Vec<u32>, String> {
        let m = self.meshes.get(&mesh).ok_or("no such mesh")?;
        if let Some(i) = m.indices.all() {
            return Ok(i.to_vec());
        }
        let at = lies(&self.geometry.rooms[Stream::Indices as usize], mesh, m.card, m.indices.len()).ok_or("they lie nowhere")?;
        self.index_buf.as_ref().ok_or("no triangles' buffer")?.read(&self.ctx, at as u64 * Stream::Indices.unit(), m.indices.len())
    }

    /// The meshes on a rig that the card alone has (or `one` of them) are laid over where they lie: an upload that comes
    /// before their next pose has nothing to write for them, and nothing to read back.
    pub(super) fn bent_where_they_lie(&mut self, one: Option<u64>) {
        for ri in 0..self.scene_ranges.len() {
            let id = self.scene_ranges[ri].mesh_id;
            if one.is_some_and(|o| o != id) || !self.wears(id) || !self.meshes.get(&id).is_some_and(|m| m.away()) {
                continue;
            }
            if self.lies_alone(id).is_some_and(|s| s != self.stamps.of(id).mesh) {
                self.lies_as_it_is(ri);
            }
        }
    }

    /// The boxes and pictures that go by the mesh learn of its pose.
    fn pose_told(&mut self, mesh: u64) {
        let count = self.meshes.get(&mesh).map_or(0, |m| m.vertices.len());
        if let Some(b) = self.rigs.as_ref().and_then(|r| r.bounds(mesh)).or_else(|| self.grabs.as_ref().and_then(|g| g.bounds(mesh))) {
            self.mesh_local_aabb.insert(mesh, (count, b));
        }
        if !self.lock_accum {
            self.accum_index = 0;
        }
    }

    /// The rig's pose, laid with the next frame: nothing else is sent. False: no such rig, or a pose of another.
    pub fn set_rig_pose(&mut self, rig: u64, pose: Arc<RigPose>) -> bool {
        let Some(moved) = self.rigs.as_mut().and_then(|r| r.pose(rig, pose)) else { return false };
        for m in moved {
            // (a BLAS made in another pose is not this one's)
            self.stamps.mesh_moved(m);
            self.pose_told(m);
        }
        // the hair on it goes with it, drawn or not
        for id in self.coats_on(rig) {
            self.ride_told(id);
        }
        true
    }

    /// The strands that are due on a rig, all they need brought to the card: (mesh, where it lies in gCvSegments, rig).
    fn coats_due(&mut self) -> Vec<(u64, At, u64)> {
        let due: Vec<(u64, u64)> = self.rides_due.iter().filter_map(|id| Some((*id, self.mesh_rides.get(id)?.rig()?))).collect();
        if due.is_empty() {
            return Vec::new();
        }
        self.ensure_rider();
        let (Some(rider), Some(rigs), Some(segments)) = (self.strand_rider.as_mut(), self.rigs.as_mut(), self.curve_buf.as_ref()) else {
            return Vec::new();
        };
        let ctx = &self.ctx;
        let mut out = Vec::with_capacity(due.len());
        for (id, rig) in due {
            let (Some(g), Some((base, _, true)), Some(points)) = (self.mesh_curves.get(&id), self.geometry.strand_rows(id), rigs.points(rig)) else {
                continue;
            };
            // (rows still on their way: the upload that brings them asks again)
            if g.sent.is_some() {
                continue;
            }
            let at = At { base, segs: g.facts.segs, points: g.facts.points };
            let stamp = self.stamps.of(id).curves;
            // kept by nobody and not at rest: nothing may be taken for their rest
            let ready = if self.card_posed.contains(&id) && !rider.keeps(id, stamp) {
                Err("it has lost its rest".to_string())
            } else {
                rider.ready_on(ctx, segments.buffer, at, id, stamp, &self.mesh_rides[&id], points, || {
                    ctx.wait_in_flight()?;
                    rigs.wait(ctx)
                })
            };
            match ready {
                Ok(()) => out.push((id, at, rig)),
                Err(e) => {
                    eprintln!("[rostrum-rt] hair {id} stays where it lay: {e}");
                    self.rides_due.remove(&id);
                }
            }
        }
        out
    }

    pub(super) fn rigs_due(&self) -> bool {
        self.rigs.as_ref().is_some_and(|r| !r.due().is_empty()) || self.grabs.as_ref().is_some_and(|g| !g.due().is_empty())
            || self.slides.as_ref().is_some_and(|s| !s.due().is_empty())
            || self.verts_moved
    }

    /// The host's number of what of `mesh` slides (None: nothing).
    pub fn slide_key(&self, mesh: u64) -> Option<u64> {
        self.slides.as_ref().and_then(|s| s.key(mesh))
    }

    /// What `mesh` wears goes with a drag by `ways` from now on (slide.rs); `corner`: the host's corner each of its vertices
    /// stands for. None: the drag is over, and it goes back to where the host sent it. False: the host slides it.
    pub fn set_mesh_slide(&mut self, mesh: u64, ways: Option<Arc<Ways>>, corner: &[u32]) -> bool {
        let Some(ways) = ways else {
            if self.slides.as_mut().is_some_and(|s| s.end(mesh)) {
                self.slide_told();
            }
            return true;
        };
        if self.meshes.get(&mesh).map(|m| m.vertices.len()) != Some(corner.len()) {
            return false;
        }
        let goes = ways.goes(corner);
        let second = ways.names.contains(&SECOND_UVS) && self.uv1_sets.contains_key(&mesh);
        let others = ways.names.iter().any(|&n| self.primvar_of(mesh, n).is_some());
        if goes.is_empty() || !(second || others) {
            if let Some(s) = self.slides.as_mut() {
                s.forget(mesh);
            }
            return true;
        }
        // (the rigs' command buffers are the slide's too)
        if self.rigs().is_none() {
            return false;
        }
        if self.slides.is_none() {
            match Slides::new(&self.ctx) {
                Ok(s) => self.slides = Some(s),
                Err(e) => {
                    eprintln!("[rostrum-rt] {e}; the host slides them");
                    return false;
                }
            }
        }
        if self.slides.as_ref().is_some_and(|s| s.untidy()) {
            let _ = self.ctx.wait_in_flight();
            self.rigs_settle();
        }
        // its values have a place of their own from now on: others may share the one they lie in
        if let Err(e) = self.values_alone(mesh, second, others) {
            eprintln!("[rostrum-rt] {e}; the host slides them");
            return false;
        }
        match self.slides.as_mut().map(|s| s.set(&self.ctx, mesh, ways, &goes)) {
            Some(Err(e)) => {
                eprintln!("[rostrum-rt] {e}; the host slides them");
                false
            }
            made => made.is_some(),
        }
    }

    fn values_alone(&mut self, mesh: u64, second: bool, others: bool) -> Result<(), String> {
        if second {
            if self.uv1_sets.get(&mesh).is_some_and(|u| u.away()) {
                let all = self.uv1_on_card(mesh, &self.geometry.rooms)?;
                if let Some(u) = self.uv1_sets.get_mut(&mesh) {
                    u.come_back(all);
                }
            }
            self.stamps.uv1_moves(mesh);
            self.scene_dirty = true;
        }
        if others {
            let Some((stamp, len, away)) = self.mesh_primvars.get(&mesh).map(|p| (p.stamp, p.data.len(), p.data.away())) else { return Ok(()) };
            let back = if away {
                let at = self.attr_room.off(stamp).ok_or("a mesh's primvars lie nowhere")?;
                Some(self.attr_data_buf.as_ref().ok_or("primvars without their buffer")?.read(&self.ctx, at as u64 * 16, len)?)
            } else {
                None
            };
            let own = self.stamps.fresh();
            if let Some(p) = self.mesh_primvars.get_mut(&mesh) {
                if let Some(all) = back {
                    p.data.come_back(all);
                }
                p.stamp = own;
            }
            self.attr_bufs_dirty = true;
        }
        Ok(())
    }

    /// The mesh's own value called `name`, one a vertex: its first row among the mesh's.
    fn primvar_of(&self, mesh: u64, name: u64) -> Option<u32> {
        let count = self.meshes.get(&mesh)?.vertices.len();
        let d = self.mesh_primvars.get(&mesh)?.descs.iter().find(|d| d.hash_lo as u64 | (d.hash_hi as u64) << 32 == name)?;
        (d.domain == crate::types::PRIMVAR_VERTEX && d.data_count as usize == count).then_some(d.data_offset)
    }

    fn slide_place(&self, mesh: u64, name: u64) -> Option<Place> {
        if name == SECOND_UVS {
            let u = self.uv1_sets.get(&mesh)?;
            let room = &self.geometry.rooms[Stream::Uv1 as usize];
            let first = room.off(mesh).filter(|_| room.holds(mesh, self.stamps.of(mesh).uv1, u.len()))?;
            return Some(Place { uv1: true, first });
        }
        let offset = self.primvar_of(mesh, name)?;
        Some(Place { uv1: false, first: self.attr_room.off(self.mesh_primvars.get(&mesh)?.stamp)? + offset })
    }

    fn slide_told(&mut self) {
        self.still_frames = 0;
        if !self.lock_accum {
            self.accum_index = 0;
        }
    }

    /// How far the drag is that what `mesh` wears goes with, laid with the next frame. False: nothing of it slides.
    pub fn set_slide_step(&mut self, mesh: u64, far: f32) -> bool {
        let goes = self.slides.as_mut().is_some_and(|s| s.step(mesh, far));
        if goes {
            self.slide_told();
        }
        goes
    }

    /// The host's number of the drag `mesh` is in (None: none).
    pub fn grab_key(&self, mesh: u64) -> Option<u64> {
        self.grabs.as_ref().and_then(|g| g.key(mesh))
    }

    /// `mesh` is dragged by `patch` from now on (grab.rs); `corner` is the host's corner each of its vertices stands for.
    /// None: the drag is over, and what it moved goes back to where the host sent it. Some(true): held. Some(false): none
    /// of its vertices moves, so none is. None: this card can't, or the mesh is not one it can move.
    pub fn set_mesh_grab(&mut self, mesh: u64, patch: Option<Arc<Patch>>, corner: &[u32], flipped: bool) -> Option<bool> {
        let Some(patch) = patch else {
            if self.grabs.as_mut().is_some_and(|g| g.let_go(mesh)) {
                self.as_sent(mesh);
            }
            return Some(false);
        };
        let m = self.meshes.get(&mesh)?;
        let bent = self.wears(mesh);
        if bent || corner.len() != m.vertices.len() || self.mesh_curves.contains_key(&mesh) || self.deforms(mesh) {
            return None;
        }
        // its vertices are here as they were sent for as long as it is dragged: what the let-go's are compared with
        if !self.mesh_here(mesh) {
            return None;
        }
        let drawn = Drawn::of(&patch, corner, self.meshes.get(&mesh)?.indices.all()?);
        if drawn.is_empty() {
            // (what an earlier patch of the same drag moved goes back)
            if self.grabs.as_mut().is_some_and(|g| g.let_go(mesh)) {
                self.as_sent(mesh);
            }
            return Some(false);
        }
        // (the rigs' command buffers are the drag's too)
        self.rigs()?;
        if self.grabs.is_none() {
            match Grabs::new(&self.ctx) {
                Ok(g) => self.grabs = Some(g),
                Err(e) => {
                    eprintln!("[rostrum-rt] {e}; the host moves the points");
                    return None;
                }
            }
        }
        if self.grabs.as_ref().is_some_and(|g| g.untidy()) {
            let _ = self.ctx.wait_in_flight();
            self.rigs_settle();
        }
        if let Err(e) = self.grabs.as_mut()?.set(&self.ctx, mesh, patch, drawn, flipped) {
            eprintln!("[rostrum-rt] {e}; the host moves the points");
            return None;
        }
        // its vertices are its own from now on, and its BLAS is one that is refitted
        self.dynamic_meshes.insert(mesh);
        self.clay_patches.forget(mesh);
        self.clays.remove(&mesh);
        self.scene_dirty |= self.stamps.shared(mesh);
        Some(true)
    }

    /// A move of the drag `mesh` is in, laid with the next frame: nothing else is sent. False: no such drag.
    pub fn set_grab_step(&mut self, mesh: u64, by: &[By], bounds: [f32; 6]) -> bool {
        if !self.grabs.as_mut().is_some_and(|g| g.step(mesh, by, bounds)) {
            return false;
        }
        self.stamps.mesh_moved(mesh);
        self.pose_told(mesh);
        true
    }

    /// The document's own vertices of a mesh being dragged: the drag is over. Which runs of them the card has not got; None:
    /// all of `runs` are to be written (no drag, or a card that does not hold its last move).
    pub(super) fn drag_let_go(&mut self, mesh: u64, runs: &[(u32, u32)], verts: &[GpuVertex]) -> Option<Vec<(u32, u32)>> {
        let sent = self.meshes.get(&mesh)?.vertices.all()?;
        let g = self.grabs.as_mut()?;
        let whole = matches!(runs, [(0, n)] if *n as usize == sent.len());
        let strays = if whole && !self.scene_dirty { g.strays(mesh, sent, verts) } else { None };
        let was = g.let_go(mesh);
        // (rows of it alone: what the drag moved beside them is written from the host's copy too)
        if was && !whole {
            self.scene_dirty = true;
        }
        strays
    }

    /// No pose is being laid any more: before the vertex buffer is written or freed. The frames in flight are done.
    pub(super) fn rigs_settle(&mut self) {
        if let Some(Err(e)) = self.rigs.as_mut().map(|r| r.wait(&self.ctx)) {
            eprintln!("[rostrum-rt] {e}");
        }
        // (every caller has waited for the frames in flight)
        if let Some(g) = self.grabs.as_mut() {
            g.tidy(&self.ctx);
        }
        if let Some(s) = self.slides.as_mut() {
            s.tidy(&self.ctx);
        }
    }

    /// Lays the poses and the drags that are due into the vertex buffer, and the hair into gCvSegments, in one command
    /// buffer: queued ahead of the frame, waited for by nobody. After any upload of the scene, before anything draws or builds
    /// from it.
    pub(super) fn lay_rigs(&mut self) -> Result<(), String> {
        if let Some(m) = self.movers.as_mut() {
            m.tidy(&self.ctx);
        }
        self.verts_moved = false;
        if self.rigs.is_none() {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let coats = self.coats_due();
        let sliding = self.slides.as_ref().map_or_else(HashSet::new, |s| s.due());
        if self.attr_bufs_dirty && !sliding.is_empty() {
            self.rebuild_attr_buffers()?;
        }
        // (none: hair alone is drawn, on a mesh that is hidden)
        let vertices = self.vertex_buf.as_ref().map(|b| b.buffer);
        // (one that lies nowhere yet is laid once it does: `Slides::buffer_changed`)
        let slid: Vec<(u64, Vec<Option<Place>>)> = sliding
            .into_iter()
            .filter(|_| vertices.is_some())
            .filter_map(|m| {
                let ways = self.slides.as_ref()?.ways(m)?;
                Some((m, ways.names.iter().map(|&n| self.slide_place(m, n)).collect()))
            })
            .collect();
        let Some(rigs) = self.rigs.as_mut() else { return Ok(()) };
        let due = if vertices.is_some() { rigs.due() } else { HashSet::new() };
        let pulled = self.grabs.as_ref().filter(|_| vertices.is_some()).map_or_else(HashSet::new, |g| g.due());
        if due.is_empty() && coats.is_empty() && pulled.is_empty() && slid.is_empty() {
            return Ok(());
        }
        let drags: Vec<(u64, u32)> = self.scene_ranges.iter().filter(|r| pulled.contains(&r.mesh_id)).map(|r| (r.mesh_id, r.v_off)).collect();
        if let (Some(g), Some(v)) = (self.grabs.as_mut().filter(|g| g.unnamed(&drags)), vertices) {
            rigs.wait(&self.ctx)?;
            g.name(&self.ctx, &drags, v);
        }
        if let (Some(s), Some(v)) = (self.slides.as_mut().filter(|s| s.unnamed(&slid)), vertices) {
            rigs.wait(&self.ctx)?;
            let or = |b: &Option<crate::mem::GpuBuffer>| b.as_ref().map_or(v, |b| b.buffer);
            s.name(&self.ctx, &slid, or(&self.attr_data_buf), or(&self.uv1_buf));
        }
        let meshes: Vec<(u64, u32)> = self.scene_ranges.iter().filter(|r| due.contains(&r.mesh_id)).map(|r| (r.mesh_id, r.v_off)).collect();
        let under: HashSet<u64> = coats.iter().map(|c| c.2).collect();
        let (ctx, rider, grabs, slides) = (&self.ctx, self.strand_rider.as_ref(), self.grabs.as_ref(), self.slides.as_ref());
        let anyway = !drags.is_empty() || !slid.is_empty();
        let mut laid = rigs.lay(ctx, vertices.unwrap_or_default(), &meshes, &under, anyway, |cmd| {
            if let Some(g) = grabs {
                g.record(ctx, cmd, &drags);
            }
            if let Some(s) = slides {
                s.record(ctx, cmd, &slid);
            }
            if let Some(rider) = rider {
                let laid: Vec<(u64, At)> = coats.iter().map(|&(id, at, _)| (id, at)).collect();
                rider.record(ctx, cmd, &laid);
            }
        })?;
        if let Some(g) = self.grabs.as_mut() {
            g.done(&drags);
        }
        if let Some(s) = self.slides.as_mut().filter(|_| !slid.is_empty()) {
            s.done(&slid);
            self.hash_cache_dirty = true;
        }
        laid.extend(drags.iter().map(|d| d.0));
        for (id, ..) in &coats {
            self.rides_due.remove(id);
            self.card_posed.insert(*id);
            self.strands_laid(*id);
        }
        if laid.is_empty() && coats.is_empty() {
            return Ok(());
        }
        // the buffer holds these meshes in their pose: the next upload has nothing to write for them
        for ri in 0..self.scene_ranges.len() {
            if laid.contains(&self.scene_ranges[ri].mesh_id) {
                self.lies_as_it_is(ri);
            }
        }
        let blas_live = !self.accel_pending
            && self.tlas.is_some()
            && self.blas_at.len() == self.scene_ranges.len()
            && self.mesh_blas_info.len() == self.scene_ranges.len();
        if blas_live {
            self.blas_refit_pending.extend(laid.iter().copied());
        }
        self.bring_rigs_back(&laid)?;
        self.hash_cache_dirty = true;
        if self.has_emissive_meshes {
            self.rt_derived_stale = true;
        }
        self.still_frames = 0;
        if perf_info_on() {
            eprintln!("perf-info 3d rt.rig {:.1} ms meshes={} coats={}", t0.elapsed().as_secs_f64() * 1000.0, laid.len(), coats.len());
        }
        Ok(())
    }

    /// Where the processor reads a mesh's vertices for the path tracer (a card without ray tracing builds its boxes
    /// here), they are read back in their pose. (The light tree asks for a glowing mesh's itself: `triangles_drawn`.)
    fn bring_rigs_back(&mut self, laid: &[u64]) -> Result<(), String> {
        let Some(vertices) = self.vertex_buf.as_ref().map(|b| b.buffer).filter(|_| !self.ctx.gpu_traces) else { return Ok(()) };
        for ri in 0..self.scene_ranges.len() {
            let r = self.scene_ranges[ri];
            if !laid.contains(&r.mesh_id) {
                continue;
            }
            if self.meshes.get(&r.mesh_id).is_some_and(|m| m.away()) {
                self.mesh_here(r.mesh_id);
                continue;
            }
            let now = read_vertices(&self.ctx, vertices, r.v_off, r.v_cnt)?;
            if let Some(m) = self.meshes.get_mut(&r.mesh_id).filter(|m| m.vertices.len() == now.len()) {
                m.vertices = now.into();
            }
        }
        Ok(())
    }

    /// Three vertices of a mesh as they are drawn now.
    pub(super) fn corners_now(&self, mesh: u64, corners: [u32; 3]) -> Option<[[f32; 3]; 3]> {
        let bent = self.moved_on_card(mesh);
        let here = self.meshes.get(&mesh)?.vertices.all();
        if let Some(v) = here.filter(|_| !bent) {
            return Some([v.get(corners[0] as usize)?.pos, v.get(corners[1] as usize)?.pos, v.get(corners[2] as usize)?.pos]);
        }
        let r = self.scene_ranges.iter().find(|r| r.mesh_id == mesh)?;
        let vertices = self.vertex_buf.as_ref()?.buffer;
        let mut out = [[0.0f32; 3]; 3];
        for (o, c) in out.iter_mut().zip(corners) {
            if c >= r.v_cnt {
                return None;
            }
            *o = read_vertices(&self.ctx, vertices, r.v_off + c, 1).ok()?.first()?.pos;
        }
        Some(out)
    }

    /// The vertex buffer brought to the scene and its poses, nothing else.
    pub(super) fn rebuild_raster_geometry(&mut self) -> Result<(), String> {
        self.flush_clay_patches();
        if self.scene_dirty {
            self.upload_scene_geometry()?;
            self.rt_derived_stale = true;
        }
        self.run_clay_cards();
        self.lay_rigs()?;
        self.lay_rides()
    }
}
