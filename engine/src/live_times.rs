//! Where a moving Rendered picture's time goes, by pass, said once a gesture (`perf-info 3d rt.live`, ROSTRUM_PERF=1).
//!
//! The card writes the time after each pass. The numbers are read when the next picture has waited for this one anyway, so
//! nothing waits for them; and the passes stand behind one another's barriers already, so the marks put nothing in an order
//! it wasn't in. Without ROSTRUM_PERF none of it is made.

use ash::vk;
use std::sync::{Mutex, MutexGuard};

use crate::vk_ctx::{ts_ticks_to_ns, VkContext};

/// What a live picture is made of, in the order it is drawn (`render_interactive_frame`; `Upscale`: DLSS's way).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// what each pixel sees, and how it moved
    Surfaces,
    /// the lights' own light, resampled
    FirstLight,
    /// the light from other surfaces: its rays and their shading
    Bounces,
    /// that light resampled over the pixels and the pictures before
    Reuse,
    Denoise,
    /// put together, its edges smoothed over the pictures before
    Resolve,
    Upscale,
    /// lines and the selection's outline
    Over,
}

const NAMES: [&str; 8] = [
    "surfaces",
    "first-light",
    "bounces",
    "reuse",
    "denoise",
    "resolve",
    "upscale",
    "over",
];
/// The start's mark, and more passes than a picture has.
const MARKS: u32 = 16;

/// A gesture's pictures, added up.
#[derive(Clone, Debug, Default, PartialEq)]
struct Gesture {
    size: (u32, u32),
    /// pictures the card's times were read of
    read: u32,
    /// by pass; None: not one of its pictures had it
    passes: [Option<f64>; NAMES.len()],
    longest: f64,
    /// pictures the window's thread was timed at
    asked: u32,
    /// all its time in them; its waits for the picture before, in them and in taking it; and a trace it stood for (DLSS's way)
    window: f64,
    waits: f64,
    traced: f64,
}

impl Gesture {
    fn add(&mut self, took: &[(Pass, f64)]) {
        self.read += 1;
        self.longest = self.longest.max(took.iter().map(|t| t.1).sum());
        for (pass, ms) in took {
            *self.passes[*pass as usize].get_or_insert(0.0) += ms;
        }
    }

    /// Means of a picture, in ms; None: nothing moved.
    fn line(&self) -> Option<String> {
        if self.read == 0 {
            return None;
        }
        let of = |sum: f64, n: u32| sum / f64::from(n.max(1));
        let card: f64 = self.passes.iter().flatten().sum();
        let mut s = format!(
            "perf-info 3d rt.live {:.1} ms pictures={} longest={:.1} at={}x{}",
            of(card, self.read),
            self.read,
            self.longest,
            self.size.0,
            self.size.1
        );
        for (name, ms) in NAMES.iter().zip(&self.passes) {
            if let Some(ms) = ms {
                s.push_str(&format!(" {name}={:.2}", of(*ms, self.read)));
            }
        }
        s.push_str(&format!(" window={:.1} waits={:.1}", of(self.window, self.asked), of(self.waits, self.asked)));
        if self.traced > 0.0 {
            s.push_str(&format!(" traced={:.1}", of(self.traced, self.asked)));
        }
        Some(s)
    }
}

/// A picture on its way to the card.
struct Sent {
    moving: bool,
    size: (u32, u32),
}

pub struct LiveTimes {
    pool: vk::QueryPool,
    period_ns: f32,
    valid_bits: u32,
    /// the passes marked in the picture being recorded (behind a lock: it is recorded through a shared borrow)
    marked: Mutex<Vec<Pass>>,
    sent: Option<Sent>,
    /// a moving picture was sent in the frame at hand
    moved: bool,
    /// `VkContext::async_waits_us` at the end of the last frame
    waited_us: u64,
    gesture: Gesture,
}

impl LiveTimes {
    /// None: this card's queue has no timestamps.
    pub fn new(ctx: &VkContext) -> Option<Self> {
        if ctx.timestamp_valid_bits == 0 || ctx.timestamp_period_ns <= 0.0 {
            return None;
        }
        let ci = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(MARKS);
        let pool = unsafe { ctx.device.create_query_pool(&ci, None) }.ok()?;
        Some(Self {
            pool,
            period_ns: ctx.timestamp_period_ns,
            valid_bits: ctx.timestamp_valid_bits,
            marked: Mutex::new(Vec::new()),
            sent: None,
            moved: false,
            waited_us: 0,
            gesture: Gesture::default(),
        })
    }

    fn marked(&self) -> MutexGuard<'_, Vec<Pass>> {
        self.marked.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Before the picture's first pass, once everything sent to the card earlier is done there.
    pub fn start(&self, ctx: &VkContext, cmd: vk::CommandBuffer) {
        self.marked().clear();
        unsafe {
            ctx.device.cmd_reset_query_pool(cmd, self.pool, 0, MARKS);
            ctx.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, 0);
        }
    }

    /// `pass` is done here.
    pub fn after(&self, ctx: &VkContext, cmd: vk::CommandBuffer, pass: Pass) {
        let mut marked = self.marked();
        let q = marked.len() as u32 + 1;
        if q < MARKS {
            marked.push(pass);
            unsafe { ctx.device.cmd_write_timestamp2(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, q) };
        }
    }

    /// The picture recorded went to the card. `moving`: a gesture's (a playback's too), not one of a view held still.
    pub fn sent(&mut self, moving: bool, size: (u32, u32)) {
        self.sent = Some(Sent { moving, size });
        self.moved = moving;
    }

    /// The last picture's times, once it is done on the card (the caller has waited for it).
    pub fn read(&mut self, ctx: &VkContext) {
        let Some(sent) = self.sent.take().filter(|s| s.moving) else { return };
        let marked = std::mem::take(&mut *self.marked());
        let mut at = vec![0u64; marked.len() + 1];
        // (not there after all: this picture goes uncounted, and nothing waits)
        if unsafe { ctx.device.get_query_pool_results(self.pool, 0, &mut at, vk::QueryResultFlags::TYPE_64) }.is_err() {
            return;
        }
        let took: Vec<(Pass, f64)> = marked
            .iter()
            .zip(at.windows(2))
            .map(|(pass, t)| (*pass, ts_ticks_to_ns(t[0], t[1], self.valid_bits, self.period_ns) * 1e-6))
            .collect();
        self.gesture.size = sent.size;
        self.gesture.add(&took);
    }

    /// The window's thread was `window` ms in the frame that ends now, and has waited `waited_us` for pictures since the start
    /// (`VkContext::async_waits_us`).
    pub fn frame(&mut self, window: f64, waited_us: u64) {
        let waits = waited_us - std::mem::replace(&mut self.waited_us, waited_us);
        if std::mem::take(&mut self.moved) {
            self.gesture.asked += 1;
            self.gesture.window += window;
            self.gesture.waits += waits as f64 / 1000.0;
        }
    }

    /// Of a moving frame: a trace the window's thread stood for.
    pub fn traced(&mut self, ms: f64) {
        self.gesture.traced += ms;
    }

    /// The view stands still: the line of the gesture before, None when there was none.
    pub fn still(&mut self) -> Option<String> {
        std::mem::take(&mut self.gesture).line()
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe { ctx.device.destroy_query_pool(self.pool, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gesture_is_said_once_by_pass() {
        let mut g = Gesture { size: (1322, 846), ..Default::default() };
        assert_eq!(g.line(), None, "nothing moved: nothing said");
        g.add(&[(Pass::Surfaces, 1.0), (Pass::FirstLight, 4.0), (Pass::Bounces, 10.0)]);
        g.add(&[(Pass::Surfaces, 2.0), (Pass::FirstLight, 4.0), (Pass::Bounces, 20.0)]);
        (g.asked, g.window, g.waits) = (2, 9.0, 5.0);
        assert_eq!(
            g.line().unwrap(),
            "perf-info 3d rt.live 20.5 ms pictures=2 longest=26.0 at=1322x846 surfaces=1.50 first-light=4.00 bounces=15.00 window=4.5 waits=2.5"
        );
        g.traced = 30.0;
        assert!(g.line().unwrap().ends_with(" traced=15.0"));
    }

    #[test]
    fn each_pass_has_its_name() {
        assert_eq!(NAMES[Pass::Over as usize], "over");
        assert_eq!((NAMES[Pass::Reuse as usize], NAMES[Pass::Upscale as usize]), ("reuse", "upscale"));
        assert!((NAMES.len() as u32) < MARKS);
    }
}
