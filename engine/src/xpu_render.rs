//! Luna v3 M5-A: multi-device (XPU) final frames, wiring `xpu.rs` (scheduler + merger) into the renderer.
//!
//! Standard: Cycles / Arnold / RenderMan XPU split one frame over every selected device and merge before the
//! denoiser; Cycles hands each device work units from one queue and denoises the combined result once. We do the
//! same: every selected GPU is a full [`RtRenderer`] on its own Vulkan device (peers of the primary, which owns the
//! viewport and GL presentation), lib.rs mirrors every scene call to them, and a final frame is cut into
//! whole-frame sample slices `[s0..s1)` ([`ChunkLayout::GuidedSlices`]: big slices first, small ones at the end, so
//! no device finishes alone). A device renders slice `[s0..s1)` with its wavefront starting at QMC index `s0`
//! (`RtRenderer::xpu_sample_base`), so the devices draw disjoint points of the one sample sequence and the merged
//! frame is the one-device image of `[0..spp)`. OIDN runs once, on the merged frame, on the primary device.
//!
//! Device selection (`ROSTRUM_RT_DEVICES`, parsed by `xpu::DeviceSelection`):
//! - unset / `primary`: the primary GPU alone (no peers, today's behaviour);
//! - `all`: every hardware-RT GPU;
//! - a list (`0,1`, UUIDs, `cpu`): exactly those. The primary GPU always renders too (it owns the viewport and the
//!   scene's first copy); a list without it gets a log line saying so.
//! - `cpu`: Luna has no CPU renderer. `cpu` in a list is skipped (logged); a list of only `cpu`, or a machine with
//!   no hardware-RT GPU, renders on the primary GPU alone (which needs hardware ray tracing).
//!
//! AOV passes and deep samples (rank 16) are merged as the beauty is: every device reads back its slice's passes
//! (means of its samples) and deep lists, xpu.rs [`XpuAovMerger`] / [`XpuDeepMerger`] weigh them by sample count
//! into the one-device result, and the primary holds the merged passes (read_aov / read_deep_samples hand them out;
//! light groups and diffuse / glossy are denoised once, on the merged passes).
//!
//! Limits (logged, the frame then renders on the primary alone): DLSS-RR frames, frames that continue an
//! accumulation (`reset_accum == 0`).

use std::sync::{Arc, Mutex};

use glam::Mat4;

use crate::renderer::RtRenderer;
use crate::vk_ctx::{DeviceCandidate, VkContext};
use crate::xpu::{
    ChunkLayout, DeviceSelection, PartialFrame, WorkChunk, XpuAovMerger, XpuDeepMerger, XpuDeviceInfo, XpuDeviceKind,
    XpuError, XpuFrameDesc, XpuScheduler, XpuWorker, DEEP_RECORD,
};

/// Smallest sample slice handed to a device (`ROSTRUM_RT_XPU_MIN_SLICE`, default 4): each slice is one whole-frame
/// wavefront pass, so tiny slices pay its fixed cost too often.
pub const ENV_XPU_MIN_SLICE: &str = "ROSTRUM_RT_XPU_MIN_SLICE";
pub const XPU_MIN_SLICE_DEFAULT: u32 = 4;

/// What `ROSTRUM_RT_DEVICES` resolves to on this machine.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct XpuPlan {
    /// Vulkan enumeration indices of the GPUs that render next to the primary (never the primary itself).
    pub peer_gpus: Vec<u32>,
    /// `cpu` was named.
    pub cpu_requested: bool,
    /// No GPU was resolved for final frames: `cpu` is the only device asked for, or no GPU has hardware ray tracing
    /// (Luna has no CPU renderer: the primary renders alone).
    pub cpu_only: bool,
    /// Log lines explaining what was resolved differently from what was asked.
    pub notes: Vec<String>,
}

impl XpuPlan {
    pub fn is_multi_device(&self) -> bool {
        !self.peer_gpus.is_empty()
    }
}

/// Resolves `selection` against the enumerated GPUs. `primary_index` = the primary renderer's device
/// (`VkContext::device_index`). GPUs without hardware RT never render path-traced frames and are not offered.
/// `all` means every RT GPU (not the CPU: see the module notes).
pub fn plan_devices(
    selection: &DeviceSelection,
    candidates: &[DeviceCandidate],
    primary_index: u32,
) -> Result<XpuPlan, XpuError> {
    let mut plan = XpuPlan::default();
    let rt_gpus: Vec<&DeviceCandidate> = candidates.iter().filter(|c| c.supports_rt).collect();
    if rt_gpus.is_empty() {
        plan.cpu_only = true;
        plan.cpu_requested = matches!(selection, DeviceSelection::List(l) if l.contains(&crate::xpu::DeviceSelector::Cpu));
        plan.notes.push("no GPU with hardware ray tracing: Luna has no CPU renderer".into());
        return Ok(plan);
    }
    let mut infos: Vec<XpuDeviceInfo> = rt_gpus
        .iter()
        .map(|c| {
            let mut i = XpuDeviceInfo::gpu(c.index, c.name.clone(), c.device_uuid);
            i.speed_hint = if c.discrete { 1.0 } else { 0.25 };
            i
        })
        .collect();
    if !matches!(selection, DeviceSelection::All) {
        infos.push(XpuDeviceInfo::cpu("CPU"));
    }
    let chosen = selection.select(&infos)?;
    plan.cpu_requested = chosen.iter().any(|d| d.kind == XpuDeviceKind::CpuEmbree);
    let gpus: Vec<u32> = chosen.iter().filter(|d| d.kind == XpuDeviceKind::VulkanGpu).map(|d| d.index).collect();
    if gpus.is_empty() {
        plan.cpu_only = plan.cpu_requested;
        return Ok(plan);
    }
    if !gpus.contains(&primary_index) && rt_gpus.iter().any(|c| c.index == primary_index) {
        plan.notes.push(format!("GPU #{primary_index} (primary, owns the viewport) renders too"));
    }
    if plan.cpu_requested {
        plan.notes.push(
            "cpu skipped: Luna has no CPU renderer".into(),
        );
    }
    plan.peer_gpus = gpus.into_iter().filter(|&i| i != primary_index).collect();
    Ok(plan)
}

/// Reads `ROSTRUM_RT_DEVICES` and makes the peer renderers. Called once after the primary renderer exists. A peer
/// that fails to start is logged and left out; a bad variable is logged and ignored (single device).
pub fn attach_devices(r: &mut RtRenderer) {
    let selection = match DeviceSelection::from_env() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[rostrum-rt] {}: {e}; rendering on the primary GPU", crate::xpu::ENV_DEVICES);
            return;
        }
    };
    if selection == DeviceSelection::Primary && r.ctx.supports_rt {
        return;
    }
    let candidates = match VkContext::enumerate_devices() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[rostrum-rt] XPU: cannot list Vulkan devices ({e}); rendering on the primary GPU");
            return;
        }
    };
    let plan = match plan_devices(&selection, &candidates, r.ctx.device_index) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("[rostrum-rt] {}: {e}; rendering on the primary GPU", crate::xpu::ENV_DEVICES);
            return;
        }
    };
    for n in &plan.notes {
        eprintln!("[rostrum-rt] XPU: {n}");
    }
    if plan.cpu_only {
        eprintln!("[rostrum-rt] XPU: no GPU selected and Luna has no CPU renderer; rendering on the primary GPU");
    }
    for idx in plan.peer_gpus {
        match RtRenderer::new_for_device(idx) {
            Ok(p) if p.ctx.supports_rt => {
                eprintln!("[rostrum-rt] XPU: GPU #{idx} {} joins final frames", p.ctx.device_name);
                r.xpu_peers.push(p);
            }
            Ok(p) => eprintln!("[rostrum-rt] XPU: GPU #{idx} {} has no hardware RT; left out", p.ctx.device_name),
            Err(e) => eprintln!("[rostrum-rt] XPU: GPU #{idx} failed to start ({e}); left out"),
        }
    }
}

/// Why a frame cannot be split over the devices (None = it can). AOV and deep-sample frames split (rank 16).
pub fn xpu_frame_blocker(dlss: bool, reset_accum: bool) -> Option<&'static str> {
    if dlss {
        Some("DLSS-RR frames render on one device")
    } else if !reset_accum {
        Some("a continued accumulation renders on one device")
    } else {
        None
    }
}

/// The slice layout for `workers` devices and `spp` samples (`ROSTRUM_RT_XPU_MIN_SLICE` overrides the minimum).
pub fn slice_layout(workers: u32, spp: u32, min_slice_env: Option<&str>) -> ChunkLayout {
    let min_slice = min_slice_env
        .and_then(|v| v.trim().parse::<u32>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(XPU_MIN_SLICE_DEFAULT)
        .min(spp.max(1));
    ChunkLayout::GuidedSlices { workers: workers.max(1), min_slice }
}

/// Shared side channels of one XPU frame: alpha (coverage) sums, the depth of the first slice, the AOV passes and
/// the deep samples.
struct FrameExtras {
    /// Sum over slices of alpha x samples, per pixel.
    alpha_sum: Vec<f64>,
    /// (s0 of the slice it came from, its depth): the slice holding sample 0 wins, as for primMatDepthSc.
    depth: Option<(u32, Vec<f32>)>,
    /// The AOV ids every device renders (the same on each: lib.rs mirrors the mask) and their merge.
    aov_ids: Vec<u32>,
    aovs: Option<XpuAovMerger>,
    deep: Option<XpuDeepMerger>,
    /// Slices whose passes or deep samples could not be read: the merged passes would be short of their samples.
    side_errors: Vec<String>,
}

/// The AOV ids a renderer fills on a final frame: the enabled slots 0..21 and, with the built-in bit (22), the
/// diffuse / glossy / albedo / normal passes 100..103.
fn rendered_aov_ids(r: &RtRenderer) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..r.aov_slots.len() as u32).filter(|&i| r.aov_slots[i as usize] != u32::MAX).collect();
    if (r.aov_mask & (1u32 << 22)) != 0 {
        ids.extend(100..=103);
    }
    ids
}

/// One GPU renderer as an XPU worker: renders a whole-frame sample slice and hands back its sums.
struct GpuSliceWorker {
    info: XpuDeviceInfo,
    renderer: *mut RtRenderer,
    view: Mat4,
    proj: Mat4,
    max_bounces: u32,
    extras: Arc<Mutex<FrameExtras>>,
}

// Each worker owns a distinct renderer on its own VkDevice / queue (the primary is taken apart from its peers before
// the run), and the scheduler hands a worker to exactly one thread; nothing else touches it until the run ends.
unsafe impl Send for GpuSliceWorker {}

impl XpuWorker for GpuSliceWorker {
    fn info(&self) -> &XpuDeviceInfo {
        &self.info
    }

    fn render_chunk(&mut self, frame: &XpuFrameDesc, chunk: &WorkChunk) -> Result<PartialFrame, String> {
        if chunk.x0 != 0 || chunk.y0 != 0 || chunk.x1 != frame.width || chunk.y1 != frame.height {
            return Err(format!("GPU workers render whole-frame sample slices; chunk {} is a tile", chunk.id));
        }
        let r = unsafe { &mut *self.renderer };
        let n = chunk.sample_count();
        r.xpu_sample_base = chunk.s0;
        let res = r.render_pathtrace(frame.width, frame.height, self.view, self.proj, n, self.max_bounces, false, true);
        r.xpu_sample_base = 0;
        res?;
        let (col, dep) = r.readback_color_and_depth(false)?;
        let px = frame.pixel_count();
        if col.len() < px * 4 {
            return Err(format!("readback of {} floats for a {}x{} frame", col.len(), frame.width, frame.height));
        }
        let nf = n as f32;
        let mut p = PartialFrame::new(*chunk);
        for (i, s) in p.rgb_sum.iter_mut().enumerate() {
            *s = [col[i * 4] * nf, col[i * 4 + 1] * nf, col[i * 4 + 2] * nf];
        }
        // this slice's passes and deep lists, read before the lock (each device reads its own)
        let aov_ids = self.extras.lock().unwrap_or_else(|e| e.into_inner()).aov_ids.clone();
        let mut passes: Vec<(u32, Vec<f32>)> = Vec::with_capacity(aov_ids.len());
        let mut side_err: Option<String> = None;
        for &id in &aov_ids {
            let mut buf = vec![0.0f32; px * 4];
            match r.read_aov(id, &mut buf, 4) {
                Ok(()) => passes.push((id, buf)),
                Err(e) => side_err = Some(format!("AOV {id}: {e}")),
            }
        }
        let deep = if r.deep_samples_on() {
            let mut buf = vec![0u8; px * DEEP_RECORD];
            match r.read_deep_samples(&mut buf) {
                Ok((w, h)) if w == frame.width && h == frame.height => Some(buf),
                Ok((w, h)) => {
                    side_err = Some(format!("deep samples {w}x{h} for a {}x{} frame", frame.width, frame.height));
                    None
                }
                Err(e) => {
                    side_err = Some(format!("deep samples: {e}"));
                    None
                }
            }
        } else {
            None
        };
        let mut ex = self.extras.lock().unwrap_or_else(|e| e.into_inner());
        for i in 0..px {
            ex.alpha_sum[i] += col[i * 4 + 3] as f64 * n as f64;
        }
        if dep.len() >= px && ex.depth.as_ref().map_or(true, |(s0, _)| chunk.s0 < *s0) {
            ex.depth = Some((chunk.s0, dep));
        }
        if let Some(m) = ex.aovs.as_mut() {
            m.add_slice(chunk.s0, n, &passes);
        }
        if let (Some(m), Some(d)) = (ex.deep.as_mut(), deep.as_ref()) {
            m.add_slice(n, d);
        }
        if let Some(e) = side_err {
            ex.side_errors.push(format!("{} slice {}: {e}", self.info.name, chunk.id));
        }
        Ok(p)
    }
}

/// Renders one final frame over the primary and its peers and denoises the merged frame once (when `denoise`).
/// Returns (RGBA, depth) like `readback_color_and_depth`.
pub fn render_frame_xpu(
    r: &mut RtRenderer,
    width: u32,
    height: u32,
    view: Mat4,
    proj: Mat4,
    spp: u32,
    max_bounces: u32,
    denoise: bool,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let frame = XpuFrameDesc::new(width, height, spp.max(1));
    let px = frame.pixel_count();
    let mut peers = std::mem::take(&mut r.xpu_peers);
    let result = (|| {
        let workers_n = 1 + peers.len() as u32;
        let layout = slice_layout(workers_n, frame.spp, std::env::var(ENV_XPU_MIN_SLICE).ok().as_deref());
        let sched = XpuScheduler::new(frame, layout).map_err(|e| e.to_string())?;
        let aov_ids = rendered_aov_ids(r);
        let extras = Arc::new(Mutex::new(FrameExtras {
            alpha_sum: vec![0.0; px],
            depth: None,
            aovs: (!aov_ids.is_empty()).then(|| XpuAovMerger::new(px, frame.spp, &aov_ids)),
            deep: r.deep_samples_on().then(|| XpuDeepMerger::new(px, frame.spp)),
            aov_ids,
            side_errors: Vec::new(),
        }));
        let mut workers: Vec<Box<dyn XpuWorker>> = Vec::with_capacity(workers_n as usize);
        let mk = |rr: &mut RtRenderer| -> Box<dyn XpuWorker> {
            let mut info = XpuDeviceInfo::gpu(rr.ctx.device_index, rr.ctx.device_name.clone(), rr.ctx.device_uuid);
            info.speed_hint = 1.0;
            Box::new(GpuSliceWorker {
                info,
                renderer: rr as *mut RtRenderer,
                view,
                proj,
                max_bounces,
                extras: extras.clone(),
            })
        };
        workers.push(mk(&mut *r));
        for p in peers.iter_mut() {
            workers.push(mk(p));
        }
        let stats = sched.run(&mut workers).map_err(|e| e.to_string())?;
        drop(workers);
        for w in &stats.workers {
            eprintln!(
                "[rostrum-rt] XPU: {} rendered {} slices ({} pixel-samples) in {:.1} ms{}",
                w.device.name,
                w.chunks,
                w.work,
                w.busy.as_secs_f64() * 1e3,
                w.error.as_ref().map(|e| format!(", stopped: {e}")).unwrap_or_default()
            );
        }
        let merged = sched.resolve();
        let ex = extras.lock().unwrap_or_else(|e| e.into_inner());
        let inv = 1.0 / frame.spp as f64;
        let mut color = vec![0.0f32; px * 4];
        for (i, m) in merged.iter().enumerate() {
            color[i * 4] = m[0];
            color[i * 4 + 1] = m[1];
            color[i * 4 + 2] = m[2];
            color[i * 4 + 3] = (ex.alpha_sum[i] * inv) as f32;
        }
        let depth = ex.depth.as_ref().map(|d| d.1.clone()).unwrap_or_else(|| vec![f32::INFINITY; px]);
        for e in &ex.side_errors {
            eprintln!("[rostrum-rt] XPU: {e}");
        }
        let aovs = ex.aovs.as_ref().map(|m| m.resolve());
        let deep = ex.deep.as_ref().map(|m| m.resolve());
        Ok::<_, String>((color, depth, aovs, deep))
    })();
    r.xpu_peers = peers;
    let (mut color, depth, aovs, deep) = result?;
    // the primary's own passes and deep records are its last slice's: the merged frame's replace them
    let has_aovs = aovs.is_some();
    if let Some(passes) = aovs {
        r.set_xpu_merged_aovs(px, passes);
    }
    r.xpu_deep_merged = deep.map(|d| (width, height, d));
    if denoise {
        if let Err(e) = r.denoise_merged_rgba(width, height, &mut color) {
            eprintln!("[rostrum-rt] XPU: merged-frame denoise skipped ({e})");
        }
        if let Err(e) = r.denoise_xpu_merged_aovs(width, height) {
            eprintln!("[rostrum-rt] XPU: light-group / AOV denoise skipped ({e})");
        }
        // the sequence's temporal blend, on the merged frame with the merged motion / depth passes
        if has_aovs {
            if let Err(e) = r.temporal_denoise_final(width, height, &mut color) {
                eprintln!("[rostrum-rt] XPU: temporal denoise skipped ({e})");
            }
        }
    }
    Ok((color, depth))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xpu::DeviceSelector;

    fn gpu(index: u32, rt: bool) -> DeviceCandidate {
        DeviceCandidate {
            index,
            name: format!("gpu{index}"),
            device_uuid: [index as u8 + 1; 16],
            device_luid: None,
            supports_rt: rt,
            discrete: true,
            vram_bytes: 8 << 30,
            score: 1000,
        }
    }

    #[test]
    fn primary_selection_adds_no_peers() {
        let p = plan_devices(&DeviceSelection::Primary, &[gpu(0, true), gpu(1, true)], 0).unwrap();
        assert!(p.peer_gpus.is_empty() && !p.cpu_only && !p.cpu_requested);
    }

    #[test]
    fn all_selects_every_rt_gpu_but_the_primary_as_peers() {
        let p = plan_devices(&DeviceSelection::All, &[gpu(0, true), gpu(1, false), gpu(2, true)], 2).unwrap();
        assert_eq!(p.peer_gpus, vec![0]);
        assert!(!p.cpu_requested);
    }

    #[test]
    fn list_with_cpu_skips_the_cpu_in_gpu_frames() {
        let sel = DeviceSelection::List(vec![DeviceSelector::Index(0), DeviceSelector::Index(1), DeviceSelector::Cpu]);
        let p = plan_devices(&sel, &[gpu(0, true), gpu(1, true)], 0).unwrap();
        assert_eq!(p.peer_gpus, vec![1]);
        assert!(p.cpu_requested && !p.cpu_only);
        assert!(p.notes.iter().any(|n| n.contains("cpu skipped")));
    }

    #[test]
    fn cpu_alone_or_no_rt_gpu_is_cpu_only() {
        let sel = DeviceSelection::List(vec![DeviceSelector::Cpu]);
        assert!(plan_devices(&sel, &[gpu(0, true)], 0).unwrap().cpu_only);
        assert!(plan_devices(&DeviceSelection::Primary, &[gpu(0, false)], 0).unwrap().cpu_only);
        assert!(plan_devices(&DeviceSelection::All, &[], 0).unwrap().cpu_only);
    }

    #[test]
    fn list_without_the_primary_notes_it_still_renders() {
        let sel = DeviceSelection::List(vec![DeviceSelector::Index(1)]);
        let p = plan_devices(&sel, &[gpu(0, true), gpu(1, true)], 0).unwrap();
        assert_eq!(p.peer_gpus, vec![1]);
        assert!(p.notes.iter().any(|n| n.contains("primary")));
    }

    #[test]
    fn unknown_index_is_an_error() {
        let sel = DeviceSelection::List(vec![DeviceSelector::Index(7)]);
        assert!(plan_devices(&sel, &[gpu(0, true)], 0).is_err());
    }

    #[test]
    fn frame_blockers() {
        assert!(xpu_frame_blocker(false, true).is_none());
        assert!(xpu_frame_blocker(true, true).is_some());
        assert!(xpu_frame_blocker(false, false).is_some());
    }

    #[test]
    fn slice_layout_minimum_and_env_override() {
        assert_eq!(slice_layout(2, 64, None), ChunkLayout::GuidedSlices { workers: 2, min_slice: 4 });
        assert_eq!(slice_layout(3, 64, Some("8")), ChunkLayout::GuidedSlices { workers: 3, min_slice: 8 });
        assert_eq!(slice_layout(2, 2, None), ChunkLayout::GuidedSlices { workers: 2, min_slice: 2 });
        assert_eq!(slice_layout(2, 64, Some("zero")), ChunkLayout::GuidedSlices { workers: 2, min_slice: 4 });
    }
}
