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
//! - `all`: every GPU that can trace: hardware RT, or the soft RT kernels (LUNA-NEXT rank 9: a GPU without RT cores
//!   walks the CWBVH in compute, soft_rt.slang) — not the CPU;
//! - a list (`0,1`, UUIDs, `cpu`): exactly those. The primary GPU always renders too (it owns the viewport and the
//!   scene's first copy); a list without it gets a log line saying so.
//! - `cpu` (LUNA-NEXT rank 9 (b)): the machine's Vulkan CPU implementation (Mesa lavapipe, SwiftShader: installed
//!   apart, not linked), which runs the same soft RT kernels as a full peer renderer, so the CPU's samples merge
//!   like any device's. Without one, `cpu` is skipped (logged: what to install); a list of only `cpu` then renders on
//!   the primary alone.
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
    /// Nothing but the primary renders: `cpu` was the only device asked for and the machine has no Vulkan CPU device,
    /// or no device was listed at all.
    pub cpu_only: bool,
    /// Log lines explaining what was resolved differently from what was asked.
    pub notes: Vec<String>,
}

impl XpuPlan {
    pub fn is_multi_device(&self) -> bool {
        !self.peer_gpus.is_empty()
    }
}

/// LUNA-NEXT rank 9: the throughput hint of a device (the guided slices balance by themselves; this only orders the
/// first slices): hardware RT discrete 1, integrated 0.25; soft RT discrete 0.15, integrated 0.05; a CPU 0.02.
pub fn device_speed_hint(rt: bool, discrete: bool, cpu: bool) -> f32 {
    match (cpu, rt, discrete) {
        (true, _, _) => 0.02,
        (false, true, true) => 1.0,
        (false, true, false) => 0.25,
        (false, false, true) => 0.15,
        (false, false, false) => 0.05,
    }
}

/// Resolves `selection` against the enumerated devices. `primary_index` = the primary renderer's device
/// (`VkContext::device_index`). Every GPU can trace (hardware RT or the soft RT kernels); `all` means every GPU, not
/// the CPU; `cpu` names the Vulkan CPU device when there is one (see the module notes).
pub fn plan_devices(
    selection: &DeviceSelection,
    candidates: &[DeviceCandidate],
    primary_index: u32,
) -> Result<XpuPlan, XpuError> {
    let mut plan = XpuPlan::default();
    let cpu_asked = matches!(selection, DeviceSelection::List(l) if l.contains(&crate::xpu::DeviceSelector::Cpu));
    plan.cpu_requested = cpu_asked;
    let mut infos: Vec<XpuDeviceInfo> = candidates
        .iter()
        .filter(|c| !c.cpu)
        .map(|c| {
            let mut i = XpuDeviceInfo::gpu(c.index, c.name.clone(), c.device_uuid);
            i.speed_hint = device_speed_hint(c.supports_rt, c.discrete, false);
            i
        })
        .collect();
    let cpu_dev = candidates.iter().find(|c| c.cpu);
    let mut selection = selection.clone();
    if cpu_asked {
        match cpu_dev {
            Some(c) => {
                let mut i = XpuDeviceInfo::cpu(c.name.clone());
                i.index = c.index;
                i.uuid = c.device_uuid;
                i.speed_hint = device_speed_hint(c.supports_rt, c.discrete, true);
                infos.push(i);
            }
            None => {
                plan.notes.push(
                    "cpu skipped: no Vulkan CPU device on this machine (Mesa lavapipe or SwiftShader renders on the CPU)"
                        .into(),
                );
                if let DeviceSelection::List(l) = &mut selection {
                    l.retain(|s| *s != crate::xpu::DeviceSelector::Cpu);
                }
            }
        }
    }
    if matches!(&selection, DeviceSelection::List(l) if l.is_empty()) || infos.is_empty() {
        plan.cpu_only = true;
        return Ok(plan);
    }
    let chosen = selection.select(&infos)?;
    // both kinds are Vulkan devices: the CPU's index is its enumeration index too
    let devices: Vec<u32> = chosen.iter().map(|d| d.index).collect();
    if !devices.contains(&primary_index) && candidates.iter().any(|c| c.index == primary_index) {
        plan.notes.push(format!("GPU #{primary_index} (primary, owns the viewport) renders too"));
    }
    plan.peer_gpus = devices.into_iter().filter(|&i| i != primary_index).collect();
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
    if selection == DeviceSelection::Primary {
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
        eprintln!("[rostrum-rt] XPU: no other device to render on; rendering on the primary GPU");
    }
    for idx in plan.peer_gpus {
        match RtRenderer::new_for_device(idx) {
            Ok(p) if p.can_trace() => {
                eprintln!(
                    "[rostrum-rt] XPU: device #{idx} {} joins final frames ({} ray tracing)",
                    p.ctx.device_name,
                    p.trace_path()
                );
                r.xpu_peers.push(p);
            }
            Ok(p) => eprintln!("[rostrum-rt] XPU: device #{idx} {} cannot trace; left out", p.ctx.device_name),
            Err(e) => eprintln!("[rostrum-rt] XPU: device #{idx} failed to start ({e}); left out"),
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
        let (col, dep) = r.readback_color_and_depth_unlined(false)?;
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
    // the Line Style on the merged frame, from the merged AOV 8 (sample 0's slice); off: untouched
    r.apply_line_style_flat(width as usize, height as usize, &mut color, &depth);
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
            cpu: false,
            vram_bytes: 8 << 30,
            score: 1000,
        }
    }

    fn lavapipe(index: u32) -> DeviceCandidate {
        DeviceCandidate { name: "llvmpipe".into(), discrete: false, cpu: true, score: -9800, ..gpu(index, false) }
    }

    #[test]
    fn primary_selection_adds_no_peers() {
        let p = plan_devices(&DeviceSelection::Primary, &[gpu(0, true), gpu(1, true)], 0).unwrap();
        assert!(p.peer_gpus.is_empty() && !p.cpu_only && !p.cpu_requested);
    }

    // LUNA-NEXT rank 9: GPUs without RT cores trace on the soft kernels, so they render XPU frames too
    #[test]
    fn all_selects_every_gpu_but_the_primary_as_peers() {
        let p = plan_devices(&DeviceSelection::All, &[gpu(0, true), gpu(1, false), gpu(2, true)], 2).unwrap();
        assert_eq!(p.peer_gpus, vec![0, 1]);
        assert!(!p.cpu_requested && !p.cpu_only);
        // `all` never takes the CPU device
        let p = plan_devices(&DeviceSelection::All, &[gpu(0, true), lavapipe(1)], 0).unwrap();
        assert!(p.peer_gpus.is_empty());
    }

    #[test]
    fn list_with_cpu_and_no_cpu_device_skips_it() {
        let sel = DeviceSelection::List(vec![DeviceSelector::Index(0), DeviceSelector::Index(1), DeviceSelector::Cpu]);
        let p = plan_devices(&sel, &[gpu(0, true), gpu(1, true)], 0).unwrap();
        assert_eq!(p.peer_gpus, vec![1]);
        assert!(p.cpu_requested && !p.cpu_only);
        assert!(p.notes.iter().any(|n| n.contains("cpu skipped") && n.contains("lavapipe")));
    }

    #[test]
    fn cpu_names_the_vulkan_cpu_device() {
        // rank 9 (b): lavapipe / SwiftShader is a peer on the soft kernels
        let sel = DeviceSelection::List(vec![DeviceSelector::Index(0), DeviceSelector::Cpu]);
        let p = plan_devices(&sel, &[gpu(0, true), lavapipe(1)], 0).unwrap();
        assert_eq!(p.peer_gpus, vec![1]);
        assert!(p.cpu_requested && !p.cpu_only && !p.notes.iter().any(|n| n.contains("skipped")));
        // `cpu` alone: the primary renders too (noted), the CPU device is its peer
        let p =
            plan_devices(&DeviceSelection::List(vec![DeviceSelector::Cpu]), &[gpu(0, false), lavapipe(1)], 0).unwrap();
        assert_eq!(p.peer_gpus, vec![1]);
        assert!(p.notes.iter().any(|n| n.contains("primary")));
        // a GPU index never names the CPU device
        assert!(plan_devices(&DeviceSelection::List(vec![DeviceSelector::Index(1)]), &[gpu(0, true), lavapipe(1)], 0)
            .is_err());
    }

    #[test]
    fn cpu_alone_without_a_cpu_device_is_cpu_only() {
        let sel = DeviceSelection::List(vec![DeviceSelector::Cpu]);
        assert!(plan_devices(&sel, &[gpu(0, true)], 0).unwrap().cpu_only);
        assert!(plan_devices(&DeviceSelection::All, &[], 0).unwrap().cpu_only);
        // a soft-RT primary alone: no peers, not an error
        let p = plan_devices(&DeviceSelection::Primary, &[gpu(0, false)], 0).unwrap();
        assert!(p.peer_gpus.is_empty());
    }

    #[test]
    fn speed_hints_order_the_devices() {
        let h = device_speed_hint;
        assert!(h(true, true, false) > h(true, false, false));
        assert!(h(true, false, false) > h(false, true, false));
        assert!(h(false, true, false) > h(false, false, false));
        assert!(h(false, false, false) > h(false, false, true));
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
