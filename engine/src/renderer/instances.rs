//! gInstances and the TLAS brought to the scene by what changed: one item dragged among a hundred thousand writes its own
//! instances, and nothing of the others is made, compared or read.

use super::*;

/// Whose instances changed since somebody last took them in.
#[derive(Default)]
pub(super) struct Due {
    /// Any may have.
    all: bool,
    of: HashSet<u64>,
}

impl Due {
    pub(super) fn whole() -> Self {
        Self { all: true, of: HashSet::new() }
    }

    pub(super) fn all(&mut self) {
        self.all = true;
        self.of.clear();
    }

    pub(super) fn mesh(&mut self, id: u64) {
        if !self.all {
            self.of.insert(id);
        }
    }

    pub(super) fn join(&mut self, other: &Due) {
        if other.all {
            self.all();
        } else if !self.all {
            self.of.extend(&other.of);
        }
    }

    pub(super) fn any(&self) -> bool {
        self.all || !self.of.is_empty()
    }

    /// The meshes, None: any of the scene's.
    pub(super) fn meshes(&self) -> Option<&HashSet<u64>> {
        (!self.all).then_some(&self.of)
    }

    pub(super) fn clear(&mut self) {
        self.all = false;
        self.of.clear();
    }
}

impl RtRenderer {
    pub(super) fn instance_scene(&self) -> InstanceScene<'_> {
        InstanceScene {
            ranges: &self.scene_ranges,
            placeholder: self.has_placeholder_mesh,
            meshes: &self.meshes,
            materials: &self.materials,
            links: &self.mesh_links,
            tints: &self.mesh_tints,
            items: &self.item_meshes,
            solid: &self.solid_colored,
            slots: self.geometry.slot_count(self.has_placeholder_mesh),
        }
    }

    /// Brings gInstances to what changed of it (`instances_due`, `colors_due`), queued ahead of the next frame.
    pub(super) fn write_instances(&mut self) -> Result<(), String> {
        if !self.write_some_instances()? {
            let (gpu_instances, _, draws) = self.build_instance_lists(None);
            self.put_instances(&gpu_instances, true)?;
            self.raster_draws = draws;
        }
        self.instances_due.clear();
        self.colors_due.clear();
        Ok(())
    }

    /// The instances of the meshes that are due, where they lie. The draws stay: they hold nothing of a place, a link or a
    /// colour. False, nothing written: any mesh may be another, or what the buffer holds is not known.
    fn write_some_instances(&mut self) -> Result<bool, String> {
        let slots = self.geometry.slot_count(self.has_placeholder_mesh) as usize;
        let Some(due) = self.instances_due.meshes() else { return Ok(false) };
        let Some(buf) = self.instance_buf.as_ref().filter(|_| self.instance_held.len() == slots) else { return Ok(false) };
        let scene = self.instance_scene();
        let mut now: Vec<(usize, Vec<GpuInstance>)> = Vec::new();
        for r in self.scene_ranges.iter().filter(|r| due.contains(&r.mesh_id) || self.colors_due.contains(&r.mesh_id)) {
            let mut of = Vec::with_capacity(r.inst_cnt as usize);
            range_instances(&scene, r, None, &mut |_, gpu, _| of.push(gpu));
            now.push((r.inst_off as usize, of));
        }
        let unit = std::mem::size_of::<GpuInstance>();
        let mut runs: Vec<(u64, &[u8])> = Vec::new();
        for (first, of) in &now {
            for (at, n) in changed_runs(&self.instance_held[*first..*first + of.len()], of) {
                runs.push((((first + at) * unit) as u64, bytemuck::cast_slice(&of[at..at + n])));
            }
        }
        if perf_info_on() {
            let written: usize = runs.iter().map(|r| r.1.len()).sum();
            eprintln!("perf-info 3d rt.instances 0.0 ms bytes={written} instances={slots} meshes={}", now.len());
        }
        if !runs.is_empty() && buf.write_runs_queued(&self.ctx, &runs).is_err() {
            let _ = self.ctx.wait_in_flight();
            let runs: Vec<_> = runs.into_iter().map(|(at, r)| (at, Cow::Borrowed(r))).collect();
            if let Err(e) = buf.write_runs(&self.ctx, &runs) {
                self.instance_held.clear(); // unknown
                return Err(e);
            }
        }
        for (first, of) in now {
            self.instance_held[first..first + of.len()].copy_from_slice(&of);
        }
        Ok(true)
    }

    /// The TLAS brought in place to `tlas_due`, and to BLASes that were refitted. Err: it can't be, and is built again.
    pub(super) fn refit_tlas(&mut self) -> Result<(), String> {
        let Some(mut tlas) = self.tlas.take() else { return Ok(()) };
        let t0 = std::time::Instant::now();
        let some = self.tlas_due.meshes().filter(|_| tlas.known());
        let done = if let Some(due) = some {
            let scene = self.instance_scene();
            let mut now: Vec<(u32, Vec<vk::AccelerationStructureInstanceKHR>)> = Vec::new();
            // the parts of the clays lie after the scene's own (with_parts)
            let mut parts = Vec::new();
            for (r, info) in self.scene_ranges.iter().zip(&self.mesh_blas_info) {
                let tree = self.clay_trees.get(&r.mesh_id);
                if tree.is_none() && !due.contains(&r.mesh_id) {
                    continue;
                }
                let blas = Some((info.9, self.instance_flags(r.opaque, info.9)));
                let mut of = Vec::with_capacity(r.inst_cnt as usize);
                range_instances(&scene, r, blas, &mut |_, _, traced| of.extend(traced));
                if let Some(t) = tree {
                    t.spread(&of, &mut parts);
                }
                now.push((r.inst_off, of));
            }
            let count = scene.slots + parts.len() as u32;
            if !parts.is_empty() {
                now.push((scene.slots, parts));
            }
            tlas.refit_at(&self.ctx, &now, count)
        } else {
            let addrs: Vec<vk::DeviceAddress> = self.mesh_blas_info.iter().map(|b| b.9).collect();
            let (_, traced, _) = self.build_instance_lists(Some(&addrs));
            tlas.refit(&self.ctx, &traced)
        };
        if perf_info_on() && done.is_ok() {
            eprintln!("perf-info 3d rt.tlas {:.1} ms mode=refit instances={}", t0.elapsed().as_secs_f64() * 1000.0, tlas.capacity);
        }
        self.tlas = Some(tlas);
        done?;
        self.tlas_due.clear();
        self.tlas_dirty = false;
        Ok(())
    }

    /// Whether anything moved since the last rendered frame.
    pub(super) fn any_mesh_moving(&self) -> bool {
        self.stirred.iter().any(|id| self.meshes.get(id).is_some_and(mesh_has_motion))
    }

    /// End of a rendered frame: the transforms it drew become the next frame's previous transforms. gInstances still holds
    /// prev != current of what moved: the next frame writes it again (unless the host moves it before), or else an object
    /// that stopped keeps its last motion vector forever, and SVGF / ReSTIR reproject history from the wrong pixels every
    /// frame (the smear across a moved object's faces).
    pub(super) fn end_frame_motion(&mut self) {
        for id in std::mem::take(&mut self.stirred) {
            let Some(m) = self.meshes.get_mut(&id) else { continue };
            let moved = mesh_has_motion(m);
            if moved || m.prev_transforms.len() != m.transforms.len() {
                m.prev_transforms.clone_from(&m.transforms);
            }
            if moved {
                self.instances_due.mesh(id);
            }
        }
    }
}
