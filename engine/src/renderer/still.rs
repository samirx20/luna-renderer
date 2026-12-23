//! The window's still Rendered view, made better while the window goes on answering.
//!
//! The window draws its view on the thread that draws everything else of it, so a picture that takes 140 ms holds every
//! panel for 140 ms, and a still view asks for picture after picture until it is clean. Here each ask gets a share of a
//! frame (`SLICE`): the path tracer's batches go on from where the last ask left them (`WfRun`), the denoiser works on a
//! thread of its own, and a picture is drawn only when there is a better one to show, or the window has to have one. Every
//! other ask is answered at once with nothing drawn (`RtRenderer::refining`): the window keeps the picture it has.
//!
//! What is shown: the live view's last picture until the first clean one (`IDLE_DN_START` samples), then a cleaner one each
//! time the samples have doubled, to `STILL_SPP`. With no live picture before (its kernels still compile) or no denoiser,
//! the mean itself as it grows.

use super::*;
use std::time::{Duration, Instant};

/// Samples a pixel of a still view: then it is done.
pub(super) const STILL_SPP: u32 = 128;
/// An ask's share of the card. One batch more is in flight when it is over (`WF_LIVE_BATCH_TARGET_MS`), and the window's own
/// drawing comes after: 16.7 ms in all.
const SLICE: Duration = Duration::from_millis(9);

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
    begun: bool,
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
fn next_clean(have: u32) -> u32 {
    let mut at = IDLE_DN_START;
    while at <= have && at < STILL_SPP {
        at *= 2;
    }
    at.min(STILL_SPP)
}

/// From `IDLE_DN_START` on, each time the samples have doubled, and at the end.
fn clean_due(have: u32, clean: u32) -> bool {
    have >= IDLE_DN_START && (clean == 0 || have >= clean.saturating_mul(2) || (have >= STILL_SPP && clean < have))
}

/// Samples of the next piece: up to the next clean picture, four at a time before the first one and sixteen after it.
/// `whole`: a piece can't stop part way (motion blur's slices of time), so it is small.
fn next_piece(have: u32, whole: bool) -> u32 {
    let most = if whole {
        2
    } else if have < IDLE_DN_START {
        4
    } else {
        16
    };
    (next_clean(have).max(have + 1) - have).min(most)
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

    /// How far a still view is: (samples, of how many), None while it isn't one. All of them only once the last clean
    /// picture was drawn.
    pub fn still_progress(&self) -> Option<(u32, u32)> {
        let done = self.accum_index >= STILL_SPP && self.wf_paused.is_none() && self.still_shown();
        self.still.begun.then(|| (if done { STILL_SPP } else { self.accum_index.min(STILL_SPP - 1) }, STILL_SPP))
    }

    fn still_shown(&self) -> bool {
        self.idle_dn_off || !clean_due(self.accum_index, self.still.clean)
    }

    /// One ask of the still view. `live_before`: the live view's pictures came before it.
    pub(super) fn still_picture(&mut self, w: u32, h: u32, view: Mat4, proj: Mat4, live_before: bool) -> Result<(), String> {
        let from = Instant::now();
        self.still.said.since.get_or_insert(from);
        self.still.said.asks += 1;
        let better = self.still_step(w, h, view, proj, live_before, from + SLICE)?;
        // (no picture of this view yet: the window keeps the one from before it)
        let has_one = self.idle_dn_samples > 0 || self.still.there;
        if better || (!self.picture_shown && has_one) {
            self.show_still(w, h, view, proj)?;
        } else {
            self.refining = true;
        }
        let ms = from.elapsed().as_secs_f64() * 1000.0;
        self.still.said.longest_ms = self.still.said.longest_ms.max(ms);
        if better && (self.still.clean == self.accum_index || self.idle_dn_off) {
            self.say_still();
        }
        Ok(())
    }

    /// The view's next bit of work, until `until`; true when there is a better picture to show after it.
    fn still_step(&mut self, w: u32, h: u32, view: Mat4, proj: Mat4, live_before: bool, until: Instant) -> Result<bool, String> {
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
            if !self.idle_dn_off && clean_due(self.accum_index, self.still.clean) {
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
            if self.accum_index >= STILL_SPP {
                return Ok(false);
            }
        }
        let t = Instant::now();
        let traced = self.trace_piece(w, h, view, proj, until);
        self.idle_guide_frame = false;
        self.wf_until = None;
        self.still.said.trace_ms += t.elapsed().as_secs_f64() * 1000.0;
        traced?;
        self.still.begun = true;
        if self.wf_paused.is_some() {
            return Ok(false);
        }
        self.end_frame_motion();
        self.still.there = true;
        if self.idle_dn_off {
            self.idle_dn_samples = 0;
        }
        Ok(self.idle_dn_samples == 0)
    }

    /// The piece in hand gone on with, or the next one begun.
    fn trace_piece(&mut self, w: u32, h: u32, view: Mat4, proj: Mat4, until: Instant) -> Result<(), String> {
        if let Some(job) = self.wf_paused.take() {
            self.ctx.wait_async()?;
            self.line_pt_drawn = false;
            self.restore_accumulation()?;
            // (the camera's buffer is every picture's)
            self.cam_buf.write_mapped(bytemuck::bytes_of(&job.cam));
            return self.run_wavefront(job, Some(until));
        }
        let first = !self.still.begun;
        let have = if first { 0 } else { self.accum_index };
        // the still view's samples train path guiding (and use it after the first fit); a moving view's never do
        self.idle_guide_frame = true;
        self.wf_until = Some(until);
        self.render_pathtrace_impl(w, h, view, proj, next_piece(have, self.motion_slices > 1), 4, false, first, false)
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
        self.finish_outline(true, true);
        Ok(())
    }

    fn say_still(&self) {
        let s = &self.still.said;
        if let Some(since) = s.since.filter(|_| perf_info_on()) {
            eprintln!(
                "perf-info 3d rt.still {:.0} ms samples={} of={STILL_SPP} asks={} longest={:.1} trace={:.0} denoise={:.0}",
                since.elapsed().as_secs_f64() * 1000.0,
                self.accum_index,
                s.asks,
                s.longest_ms,
                s.trace_ms,
                s.denoise_ms
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every clean picture comes at a doubling, and the last at the end.
    #[test]
    fn the_pieces_meet_every_clean_picture() {
        for whole in [false, true] {
            let (mut have, mut clean, mut at) = (0, 0, vec![]);
            while have < STILL_SPP {
                let n = next_piece(have, whole);
                assert!((1..=16).contains(&n) && (!whole || n <= 2), "{n} samples at {have}");
                have += n;
                if clean_due(have, clean) {
                    clean = have;
                    at.push(have);
                }
            }
            assert_eq!(at, [16, 32, 64, 128]);
        }
        // the denoiser came late: from there on it is on the way again
        assert_eq!(next_piece(20, false), 12);
        assert!(clean_due(20, 0) && !clean_due(31, 16) && clean_due(STILL_SPP, 76));
    }

    const W: u32 = 64;
    const H: u32 = 48;

    fn cam() -> (Mat4, Mat4) {
        (
            Mat4::look_at_rh(Vec3::new(0.0, 3.0, 5.0), Vec3::ZERO, Vec3::Y),
            Mat4::perspective_rh_gl(45.0f32.to_radians(), W as f32 / H as f32, 0.05, 50.0),
        )
    }

    fn device(shared: bool) -> Option<RtRenderer> {
        match RtRenderer::new(shared) {
            Ok(mut r) if r.ctx.supports_rt => {
                live_test::scene(&mut r);
                r.set_view_mode(ViewMode::Rendered);
                r.set_viewport_dlss_mode(crate::dlss_rr::ViewportDlssMode::Off);
                Some(r)
            }
            _ => {
                eprintln!("no ray tracing: skipped");
                None
            }
        }
    }

    /// A render stopped after every batch, with another picture shown in between, is the one that never stopped.
    #[test]
    fn a_render_in_pieces_is_the_whole_one() {
        let (view, proj) = cam();
        let trace = |stops: bool| -> Option<(Vec<f32>, u32)> {
            let mut r = device(false)?;
            let mut paused = 0;
            for first in [true, false] {
                r.wf_until = stops.then(Instant::now);
                r.wf_interactive = true;
                r.render_pathtrace_impl(W, H, view, proj, 16, 4, false, first, false).unwrap();
                while let Some(job) = r.wf_paused.take() {
                    paused += 1;
                    // (the picture shown meanwhile is another one)
                    r.hold_presented_picture(W, H).unwrap();
                    r.show_held_picture(W, H).unwrap();
                    r.restore_accumulation().unwrap();
                    r.run_wavefront(job, Some(Instant::now())).unwrap();
                }
            }
            assert_eq!(r.accum_index, 32);
            Some((r.readback_color_and_depth_unlined(false).unwrap().0, paused))
        };
        let Some((whole, none)) = trace(false) else { return };
        let (pieces, some) = trace(true).unwrap();
        assert!(none == 0 && some > 4, "stopped {some} times");
        assert!(whole.iter().any(|c| *c > 0.01), "the scene is lit");
        let worst = whole.iter().zip(&pieces).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst <= 1e-3, "off by up to {worst}");
    }

    /// The window's still view: most asks draw nothing, the last picture is the clean one, then nothing is left to do; a
    /// view that has to be drawn again is, and one that changed starts over.
    #[test]
    fn a_still_view_is_drawn_when_it_is_better() {
        let Some(mut r) = device(true) else { return };
        if r.sem_ready.is_none() {
            return eprintln!("no shared pictures on this card: skipped");
        }
        let (view, proj) = cam();
        // (every kernel made first, by a view that waits for them)
        r.render_interactive(W, H, view, proj, true, true, true).unwrap();
        r.render_pathtrace_impl(W, H, view, proj, 1, 4, false, true, false).unwrap();
        r.idle_refine_enabled = true;
        r.no_wait = true;
        r.picture_shown = false;
        let ask = |r: &mut RtRenderer| {
            r.render_interactive_ex(W, H, view, proj, true, true, false, true).unwrap();
            assert_eq!(r.sem_ready_out, !r.refining, "a picture is signalled, and nothing else is");
            r.picture_shown = true;
            std::thread::sleep(Duration::from_millis(1));
            !r.refining
        };
        let (mut drawn, mut quiet) = (0, 0);
        for _ in 0..20_000 {
            if r.still_progress().is_some_and(|(at, of)| at == of) {
                break;
            }
            // (as the window: a picture nobody took is dropped before the next ask)
            r.drop_shared_picture().unwrap();
            if ask(&mut r) {
                drawn += u32::from(r.still.begun);
            } else {
                quiet += 1;
            }
        }
        assert_eq!(r.still_progress(), Some((STILL_SPP, STILL_SPP)));
        assert!(drawn >= 4 && quiet > drawn, "{drawn} pictures, {quiet} asks without one");
        r.drop_shared_picture().unwrap();
        assert!(!ask(&mut r), "it is done");
        r.picture_shown = false;
        assert!(ask(&mut r), "the window has none: it is drawn again");
        r.drop_shared_picture().unwrap();
        r.set_lights(vec![live_test::lamp(1.0)]);
        assert!(ask(&mut r) && r.still_progress().is_none(), "another scene: live first");
    }
}
