//! The ray tracing structures of large meshes, built beside the pictures.
//!
//! A mesh of three million triangles took the card 370 ms to build a tree of (0.7.6), and the window's thread stood for
//! it, at the first Rendered picture of a scene and after each edit of such a mesh. Here the build goes to a queue of its
//! own (`BuildAside`), the frame says it has no picture yet as it does for a kernel still being compiled, and the host
//! shows Material meanwhile. What comes of it is laid by with the trees no mesh has now (`kept_blases`), where the next
//! `build_accel` finds it.

use super::*;
use crate::accel::{BlasFrom, BlasSpec, BuildAside};

/// Fewer triangles than this to build are built in the frame that needs them (some 45 ms of the card's at most): Material
/// flashing up for a picture or two would be worse.
pub(super) const ASIDE_FROM: u64 = 400_000;

/// A build beside the pictures, and what each of its trees is of.
pub(super) struct TreesAside {
    build: BuildAside,
    keys: Vec<BlasMade>,
}

impl TreesAside {
    pub(super) fn destroy(self, ctx: &VkContext) {
        self.build.destroy(ctx);
    }
}

impl RtRenderer {
    /// Whether the frame can build what its scene still misses now. False: the large trees are being built aside, and it is
    /// asked for again. A render, or an agent's look, waits for all of it.
    pub(super) fn structures_there(&mut self) -> bool {
        if !(self.no_wait && self.wf_interactive) {
            self.trees_aside(true);
            return true;
        }
        self.trees_aside(false);
        if self.blas_job.is_some() {
            return false;
        }
        let (Some(v), Some(i)) = (self.vertex_buf.as_ref(), self.index_buf.as_ref()) else { return true };
        let from = BlasFrom { vertices: v.device_address, indices: i.device_address };
        let omm_mode = self.omm_mode();
        let keys: Vec<BlasMade> = self.scene_ranges.iter().map(|r| (r.blas_key(), self.omm_want(r, omm_mode))).collect();
        let had: HashSet<&BlasMade> = self.blas_at.iter().zip(&self.blas_keys).filter(|(&at, _)| !self.blases[at].is_none()).map(|(_, k)| k).collect();
        let sculpted = self.sculpted_on_card();
        let missing: Vec<usize> = blases_of(&keys)
            .0
            .into_iter()
            .filter(|&ri| !had.contains(&keys[ri]) && !self.kept_blases.contains_key(&keys[ri]))
            .filter(|&ri| keys[ri].1.is_none() && self.built_with_others(&self.scene_ranges[ri], &sculpted))
            .collect();
        let tris: u64 = missing.iter().map(|&ri| self.scene_ranges[ri].tri_cnt as u64).sum();
        if tris < self.blas_aside_from {
            return true;
        }
        let specs: Vec<BlasSpec> = missing.iter().map(|&ri| self.scene_ranges[ri].blas_spec()).collect();
        // (what wrote the triangles was queued ahead of the frames, on the other queue)
        let made = self.ctx.wait_in_flight().and_then(|()| {
            self.ctx.reclaim_uploads(true);
            BuildAside::start(&self.ctx, from, specs)
        });
        match made {
            Ok(Some(build)) => {
                self.blas_job = Some(TreesAside { build, keys: missing.iter().map(|&ri| keys[ri]).collect() });
                false
            }
            Ok(None) => {
                self.blas_aside_from = u64::MAX;
                true
            }
            // (no room for it, most likely: the build in the frame gives back what it can and tries again)
            Err(e) => {
                eprintln!("[rostrum-rt] trees aside: {e}; built in the frame");
                self.blas_aside_from = u64::MAX;
                true
            }
        }
    }

    /// The trees being built aside, laid by once they are there. `wait`: they are waited for, for the triangles they are
    /// built from are about to change or go.
    pub(super) fn trees_aside(&mut self, wait: bool) {
        let Some(mut job) = self.blas_job.take() else { return };
        let done = if wait { job.build.finish(&self.ctx).map(|()| true) } else { job.build.poll(&self.ctx) };
        match done {
            Ok(false) => self.blas_job = Some(job),
            Ok(true) => {
                if perf_info_on() {
                    let ms = job.build.started().elapsed().as_secs_f64() * 1000.0;
                    eprintln!("perf-info 3d rt.blas aside {ms:.1} ms built={} waited={}", job.keys.len(), wait as u8);
                }
                for (key, tree) in job.keys.into_iter().zip(job.build.take(&self.ctx)) {
                    if let Some(old) = self.kept_blases.insert(key, tree) {
                        old.destroy(&self.ctx);
                    }
                }
            }
            Err(e) => {
                eprintln!("[rostrum-rt] trees aside: {e}; built in the frame");
                self.blas_aside_from = u64::MAX;
                job.build.destroy(&self.ctx);
            }
        }
    }

    /// The meshes the card itself draws a stroke on, or drags.
    pub(super) fn sculpted_on_card(&self) -> Vec<u64> {
        self.clay_cards.as_ref().map_or(Vec::new(), |c| c.drawn())
    }

    /// A range whose tree goes in parts: the card draws a stroke on it, so the next dab is a picture away.
    pub(super) fn parted(&self, r: &MeshRange, sculpted: &[u64]) -> bool {
        self.wf_interactive && self.goes_in_parts(r) && !self.stamps.shared(r.mesh_id) && sculpted.contains(&r.mesh_id)
    }

    /// A range whose tree is built with the others' and compacted: no strands, nothing that bends.
    fn built_with_others(&self, r: &MeshRange, sculpted: &[u64]) -> bool {
        r.curve.is_none() && !self.parted(r, sculpted) && !self.blas_is_dynamic(r)
    }
}
