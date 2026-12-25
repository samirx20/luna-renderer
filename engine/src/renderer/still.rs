//! The window's still Rendered view, made better while the window goes on answering.
//!
//! The window draws its view on the thread that draws everything else of it, so a picture that takes 140 ms holds every
//! panel for 140 ms, and a still view asks for picture after picture until it is clean. Here an ask sends the card one
//! batch of the path tracer's, a part of a frame long (`WF_LIVE_BATCH_TARGET_MS`), and doesn't stand for it: an ask that
//! finds the card still at it is answered at once, the next one goes on from there (`WfRun`). The denoiser works on a
//! thread of its own, and a picture is drawn only when there is a better one to show, or the window has to have one. Every
//! other ask draws nothing (`RtRenderer::refining`): the window keeps the picture it has.
//!
//! What is shown: the live view's last picture until the first clean one (`IDLE_DN_START` samples), then a cleaner one each
//! time the samples have doubled, to `still_spp`. With no live picture before (its kernels still compile) or no denoiser,
//! the mean itself as it grows.

use super::*;
use std::time::Instant;

/// Samples a pixel of a still view, where the host says no other number (set_still): then it is done.
pub(super) const STILL_SPP: u32 = 128;

/// The denoiser at work: it is on its thread, and comes back with it.
pub(super) struct OidnRun {
    thread: std::thread::JoinHandle<(OidnDenoiser, Result<bool, String>, f64)>,
    /// the still view it works for
    of: u64,
    has_spec: bool,
    plane_floats: u32,
}

/// How far the still view is.
#[derive(Default)]
pub(super) struct Still {
    /// one more for each still view: a denoised picture of the one before is not this one's
    id: u64,
    pub(super) begun: bool,
    /// a piece of it is done: there is a mean to show
    there: bool,
    /// samples in its last denoised picture (0: none yet)
    clean: u32,
    said: Said,
}

/// What a view's `perf-info 3d rt.still` lines say.
#[derive(Default)]
struct Said {
    since: Option<Instant>,
    asks: u32,
    longest_ms: f64,
    trace_ms: f64,
    denoise_ms: f64,
}

enum Denoise {
    /// it works on this view's picture now
    Aside,
    /// not ready yet (still being opened, or at an older view's): the samples go on
    Later,
    /// it can't work aside here (no shared memory, or too little of it)
    Here,
}

/// Where the next clean picture is due, with `have` samples.
fn next_clean(have: u32, of: u32) -> u32 {
    let mut at = IDLE_DN_START;
    while at <= have && at < of {
        at *= 2;
    }
    at.min(of)
}

/// From `IDLE_DN_START` on, each time the samples have doubled, and at the end.
fn clean_due(have: u32, clean: u32, of: u32) -> bool {
    (have >= IDLE_DN_START || have >= of) && (clean == 0 || have >= clean.saturating_mul(2) || (have >= of && clean < have))
}

/// Samples of the next piece: up to the next clean picture, four at a time before the first one and sixteen after it.
fn next_piece(have: u32, of: u32) -> u32 {
    let most = if have < IDLE_DN_START { 4 } else { 16 };
    (next_clean(have, of).max(have + 1) - have).min(most)
}

impl RtRenderer {
    /// The view isn't still any more, or shows something else.
    pub(super) fn leave_still(&mut self) {
        self.wf_paused = None;
        self.still = Still { id: self.still.id.wrapping_add(1), ..Default::default() };
    }

    /// Another picture takes what a stopped render was working in: the still view starts over.
    pub(super) fn drop_paused(&mut self) {
        if self.wf_paused.is_some() {
            self.leave_still();
        }
    }

    /// What a still view is traced to: samples a pixel, scatters of a path in all, and whether its noise is cleaned up.
    /// Another answer starts it over.
    pub fn set_still(&mut self, samples: u32, bounces: u32, clean: bool) {
        let asked = (samples.max(1), bounces.max(1), clean);
        if asked != (self.still_spp, self.still_bounces, self.still_clean) {
            (self.still_spp, self.still_bounces, self.still_clean) = asked;
            self.leave_still();
        }
    }

    /// The still view shows its mean as it is.
    pub(super) fn still_raw(&self) -> bool {
        self.idle_dn_off || !self.still_clean
    }

    /// How far a still view is: (samples, of how many), None while it isn't one. All of them only once the last clean
    /// picture was drawn.
    pub fn still_progress(&self) -> Option<(u32, u32)> {
        let of = self.still_spp;
        let done = self.accum_index >= of && self.wf_paused.is_none() && self.still_shown();
        self.still.begun.then(|| (if done { of } else { self.accum_index.min(of - 1) }, of))
    }

    fn still_shown(&self) -> bool {
        self.still_raw() || !clean_due(self.accum_index, self.still.clean, self.still_spp)
    }

    /// One ask of the still view. `live_before`: the live view's pictures came before it.
    pub(super) fn still_picture(&mut self, w: u32, h: u32, view: Mat4, proj: Mat4, live_before: bool) -> Result<(), String> {
        let from = Instant::now();
        self.still.said.since.get_or_insert(from);
        self.still.said.asks += 1;
        if self.picture_shown && self.ctx.frame_running() {
            self.refining = true;
            return Ok(());
        }
        // (kernels it lacked are still being made: nothing is begun again meanwhile)
        if !self.still_waits.iter().all(|k| self.kernel_answered(k)) {
            self.kernels_pending = true;
            return Err(KERNELS_PENDING.into());
        }
        self.still_waits.clear();
        self.waits_for.clear();
        let better = match self.still_step(w, h, view, proj, live_before) {
            Ok(better) => better,
            Err(e) => {
                if self.kernels_pending {
                    self.still_waits = std::mem::take(&mut self.waits_for);
                }
                return Err(e);
            }
        };
        // (no picture of this view yet: the window keeps the one from before it)
        let has_one = self.idle_dn_samples > 0 || self.still.there;
        if better || (!self.picture_shown && has_one) {
            self.show_still(w, h, view, proj)?;
        } else {
            self.refining = true;
        }
        let ms = from.elapsed().as_secs_f64() * 1000.0;
        self.still.said.longest_ms = self.still.said.longest_ms.max(ms);
        if better && (self.still.clean == self.accum_index || self.still_raw()) {
            self.say_still();
        }
        Ok(())
    }

    /// The view's next bit of work; true when there is a better picture to show after it.
    fn still_step(&mut self, w: u32, h: u32, view: Mat4, proj: Mat4, live_before: bool) -> Result<bool, String> {
        if let Some(run) = self.oidn_run.as_ref().filter(|r| r.of == self.still.id) {
            return if run.thread.is_finished() { self.take_clean(w, h) } else { Ok(false) };
        }
        if !self.still.begun {
            self.idle_dn_samples = 0;
            // the picture before this one stays up until the first clean one: the live view's, or the first light's
            let light = self.first_light;
            let there = light.denoised > 0 || ((live_before || light.samples > 0) && self.path_kernels_there());
            if there && (light.denoised > 0 || self.hold_presented_picture(w, h).is_ok()) {
                self.idle_dn_samples = 1;
            }
        } else if self.wf_paused.is_none() {
            if !self.still_raw() && clean_due(self.accum_index, self.still.clean, self.still_spp) {
                match self.denoise_aside(w, h)? {
                    Denoise::Aside => return Ok(false),
                    Denoise::Here => {
                        let t = Instant::now();
                        match self.idle_denoise_capture(w, h) {
                            Ok(()) => self.still.clean = self.accum_index,
                            Err(e) => self.no_denoiser(&e),
                        }
                        self.still.said.denoise_ms += t.elapsed().as_secs_f64() * 1000.0;
                        return Ok(true);
                    }
                    Denoise::Later => {}
                }
            }
            if self.accum_index >= self.still_spp {
                return Ok(false);
            }
        }
        let t = Instant::now();
        let traced = self.trace_piece(w, h, view, proj);
        self.idle_guide_frame = false;
        self.wf_aside = false;
        self.still.said.trace_ms += t.elapsed().as_secs_f64() * 1000.0;
        traced?;
        self.still.begun = true;
        if self.wf_paused.is_some() {
            return Ok(false);
        }
        self.end_frame_motion();
        self.still.there = true;
        if self.still_raw() {
            self.idle_dn_samples = 0;
        }
        Ok(self.idle_dn_samples == 0)
    }

    /// The piece in hand gone on with, or the next one begun.
    fn trace_piece(&mut self, w: u32, h: u32, view: Mat4, proj: Mat4) -> Result<(), String> {
        if let Some(job) = self.wf_paused.take() {
            self.ctx.wait_async()?;
            self.line_pt_drawn = false;
            self.restore_accumulation()?;
            // (the camera's buffer is every picture's)
            self.cam_buf.write_mapped(bytemuck::bytes_of(&job.cam));
            return self.run_wavefront(job, true);
        }
        let first = !self.still.begun;
        let have = if first { 0 } else { self.accum_index };
        // the still view's samples train path guiding (and use it after the first fit); a moving view's never do
        self.idle_guide_frame = true;
        self.wf_aside = true;
        self.render_pathtrace_impl(w, h, view, proj, next_piece(have, self.still_spp), self.still_bounces, false, first, false)
    }

    /// The picture packed for the denoiser, and it set to work on a thread of its own.
    fn denoise_aside(&mut self, w: u32, h: u32) -> Result<Denoise, String> {
        if self.oidn_shared_disabled || !(self.ctx.supports_win32_interop || self.ctx.supports_fd_interop) {
            return Ok(Denoise::Here);
        }
        if self.oidn_run.as_ref().is_some_and(|r| !r.thread.is_finished()) {
            return Ok(Denoise::Later);
        }
        self.settle_oidn();
        if self.oidn.is_none() {
            self.prewarm_oidn();
            if self.oidn_prewarm.as_ref().is_some_and(|t| !t.is_finished()) {
                return Ok(Denoise::Later);
            }
            let opened = if self.oidn_tried { Err("it could not be opened".to_string()) } else { self.take_oidn_init() };
            self.oidn_tried = true;
            match opened {
                Ok(d) => {
                    eprintln!("[rostrum-rt] OIDN 2 initialized ({})", d.device_kind);
                    self.oidn = Some(d);
                }
                Err(e) => {
                    self.no_denoiser(&e);
                    return Ok(Denoise::Later);
                }
            }
        }
        let px = (w as usize) * (h as usize);
        let plane_bytes = (px * 12).div_ceil(256) * 256;
        let held = self.oidn_shared_buf.as_ref().map_or(0, |b| b.size);
        let need = plane_bytes as u64 * 7 + self.ctx.vram_safety_reserve() + (512 << 20);
        let mut room = self.ctx.vram_free_headroom() + held >= need;
        if !room && self.kept_size().is_some() {
            self.give_up_sizes();
            room = self.ctx.vram_free_headroom() + held >= need;
        }
        if !room || !self.oidn.as_ref().is_some_and(|d| d.supports_external_mem()) {
            return Ok(Denoise::Here);
        }
        let pending = self.kernels_pending;
        if self.ensure_extra_pipes(&["oidn_pack", "oidn_unpack"]).is_err() {
            self.kernels_pending = pending; // (the picture itself waits for none)
            return Ok(Denoise::Later);
        }
        let Ok((handle, total_bytes)) = self.ensure_oidn_shared_buf(px) else { return Ok(Denoise::Here) };
        let most_mb = self.oidn_max_mem_mb();
        self.ctx.wait_async()?;
        self.restore_accumulation()?;
        let pipe = self.extra_pipe("oidn_pack")?;
        let plane_floats = (plane_bytes / 4) as u32;
        let has_spec = self.oidn_pack(pipe, [w, h, plane_floats, 0, 0, 0, 0, 0])?;
        let Some(mut oidn) = self.oidn.take() else { return Ok(Denoise::Here) };
        let thread = std::thread::Builder::new().name("rostrum-oidn".into()).spawn(move || {
            let t = Instant::now();
            let done = oidn.denoise_aov_split_external(w as usize, h as usize, handle, total_bytes, plane_bytes, has_spec, false, most_mb);
            (oidn, done, t.elapsed().as_secs_f64() * 1000.0)
        });
        match thread {
            Ok(thread) => {
                self.oidn_run = Some(OidnRun { thread, of: self.still.id, has_spec, plane_floats });
                Ok(Denoise::Aside)
            }
            Err(e) => {
                self.no_denoiser(&e.to_string());
                Ok(Denoise::Later)
            }
        }
    }

    /// The denoiser back from its thread (waited for), and what it said.
    pub(super) fn settle_oidn(&mut self) -> Option<Result<bool, String>> {
        let run = self.oidn_run.take()?;
        let Ok((oidn, done, ms)) = run.thread.join() else {
            return Some(Err("the denoiser's thread panicked".into())); // (it is gone: `oidn_tried` stays)
        };
        self.oidn = Some(oidn);
        self.still.said.denoise_ms += ms;
        self.last_timings.denoise_ms += ms;
        Some(done)
    }

    /// This view's denoised picture: laid into the frame, and held as the one it shows until the next. False: it failed,
    /// and the next one is made here.
    fn take_clean(&mut self, w: u32, h: u32) -> Result<bool, String> {
        let Some((has_spec, plane_floats)) = self.oidn_run.as_ref().map(|r| (r.has_spec, r.plane_floats)) else { return Ok(false) };
        match self.settle_oidn() {
            Some(Ok(true)) => {}
            other => {
                eprintln!("[rostrum-rt] the denoiser can't work aside ({other:?}); it works in the frame from now on");
                self.oidn_shared_disabled = true;
                return Ok(false);
            }
        }
        let pipe = self.extra_pipe("oidn_unpack")?;
        self.ctx.wait_async()?;
        self.restore_accumulation()?;
        self.keep_accumulation()?;
        self.oidn_unpack(pipe, has_spec, [w, h, plane_floats, 0, 0, 0, 0, (w & 0xFFFF) | ((h & 0xFFFF) << 16)])?;
        self.ensure_cinema_post();
        if let (Some(cp), Some(t)) = (self.cinema_post.as_mut(), self.targets.as_ref()) {
            cp.apply(&self.ctx, &t.out_color, w, h, self.frame_index)?;
        }
        self.hold_presented_picture(w, h)?;
        self.still.clean = self.accum_index;
        self.idle_dn_samples = self.accum_index.max(1);
        if !self.vp_dlss_active {
            self.trim_held_still();
        }
        Ok(true)
    }

    fn no_denoiser(&mut self, why: &str) {
        eprintln!("[rostrum-rt] viewport denoise off: {why}");
        self.idle_dn_off = true;
        self.idle_dn_samples = 0;
    }

    /// The view's best picture given to the window, with its lines and its outline: the held one, or else the mean.
    fn show_still(&mut self, w: u32, h: u32, view: Mat4, proj: Mat4) -> Result<(), String> {
        self.ctx.wait_async()?;
        if self.idle_dn_samples > 0 {
            self.show_held_picture(w, h)?;
        } else {
            self.restore_accumulation()?;
        }
        // (a live picture held has its lines already)
        self.line_pt_drawn = false;
        if self.line_style.draws() && !self.line_pt_failed && self.idle_dn_samples != 1 {
            if let Some((pack, push)) = self.line_pt_prepare(w, h, crate::line_gpu::PACK_WAVEFRONT) {
                self.keep_accumulation()?;
                let l = self.line_pt.as_ref().ok_or("no line pass")?;
                self.ctx.submit_one_shot(|cmd| l.record(&self.ctx, cmd, &pack, &push))?;
                self.line_pt_drawn = true;
            }
        }
        self.prepare_outline_traced(w, h, view, proj, true, true);
        let ready = self.ready_sem_for_signal()?;
        self.ctx.submit_async(None, ready, |cmd| self.record_outline_traced(cmd))?;
        self.sem_ready_out = ready.is_some();
        self.finish_outline_traced(true, true);
        Ok(())
    }

    fn say_still(&self) {
        let s = &self.still.said;
        if let Some(since) = s.since.filter(|_| perf_info_on()) {
            eprintln!(
                "perf-info 3d rt.still {:.0} ms samples={} of={} asks={} longest={:.1} trace={:.0} denoise={:.0}",
                since.elapsed().as_secs_f64() * 1000.0,
                self.accum_index,
                self.still_spp,
                s.asks,
                s.longest_ms,
                s.trace_ms,
                s.denoise_ms
            );
        }
    }
}
