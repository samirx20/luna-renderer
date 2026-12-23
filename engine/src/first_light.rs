//! The first Rendered pictures of a machine whose driver has not compiled Luna's kernels yet.
//!
//! The kernels a still Rendered picture needs are tens of thousands of instructions, and a driver compiles about a
//! thousand a second: half a minute with nothing of Rendered to show. `first_light.slang` is a path tracer of its own,
//! small enough to be there in a moment (one bounce, the lamps, the sky, plain Principled surfaces with their pictures).
//! It is made before every other kernel, and a still view gathers its samples, denoised as the path tracer's are, until
//! the real ones are compiled: they start their own mean, and its last picture stays up until theirs is clean.
//!
//! Here: which kernel, and how the samples add up. Drawing it is renderer.rs `render_first_light`.

/// Made ahead before every other kernel, the one of a scene without analytic strands first.
pub const KERNELS: [&str; 2] = ["first_light", "first_light_strands"];

pub const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/first_light.spv"));
pub const SPV_STRANDS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/first_light_strands.spv"));

/// The kernel for a scene, with analytic hair or fur in it or not.
pub fn kernel(strands: bool) -> &'static str {
    KERNELS[usize::from(strands)]
}

/// first_light.slang `FirstLightPush`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Push {
    pub spp: u32,
    pub done: u32,
    pub pad: [u32; 2],
}

/// Samples a pixel in one picture.
const SPP: u32 = 4;

/// What the still view's first pictures hold so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FirstLight {
    /// samples in the mean
    pub samples: u32,
    /// of which the shown denoised picture had (0: none denoised)
    pub denoised: u32,
    size: (u32, u32),
    /// the frame in hand was drawn by it
    pub drew: bool,
}

impl FirstLight {
    /// The next picture's samples, and whether the mean goes on. It starts over at another size, or when the scene changed:
    /// everything that changes it zeroes `accum_index`, which is otherwise where this one left it.
    pub fn next(&mut self, accum_index: u32, size: (u32, u32)) -> Push {
        if self.size != size || self.samples != accum_index {
            *self = Self { size, ..Self::default() };
        }
        Push { spp: SPP, done: self.samples, pad: [0; 2] }
    }

    /// Whether the mean is denoised with `after` samples in it: from `start` on, then each time they have doubled.
    pub fn denoise_due(&self, after: u32, start: u32) -> bool {
        after >= start && (self.denoised == 0 || after >= self.denoised.saturating_mul(2))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_add_up_until_the_scene_the_size_or_the_view_changes() {
        let mut f = FirstLight::default();
        let mut accum = 0;
        for want in [0, SPP, 2 * SPP] {
            let p = f.next(accum, (640, 360));
            assert_eq!((p.spp, p.done), (SPP, want));
            f.samples = p.done + p.spp;
            accum = f.samples;
        }
        assert_eq!(f.next(0, (640, 360)).done, 0, "an edit zeroed the accumulation");
        f.samples = 40;
        f.denoised = 32;
        assert_eq!(f.next(40, (800, 360)).done, 0, "a resize: the images are new");
        assert_eq!(f.denoised, 0, "and the clean picture was of the old size");
    }

    #[test]
    fn denoised_at_the_start_count_and_at_each_doubling() {
        let mut f = FirstLight::default();
        let mut at = vec![];
        for after in (SPP..=140).step_by(SPP as usize) {
            if f.denoise_due(after, 16) {
                f.denoised = after;
                at.push(after);
            }
        }
        assert_eq!(at, [16, 32, 64, 128]);
    }

    /// (instructions in its functions, OpRayQueryInitializeKHR among them)
    fn size_of(spv: &[u8]) -> (usize, usize) {
        let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let (mut at, mut inside, mut ops, mut traces) = (5, false, 0, 0);
        while at < words.len() {
            let (op, len) = (words[at] & 0xFFFF, (words[at] >> 16) as usize);
            inside |= op == 54; // OpFunction
            ops += usize::from(inside);
            traces += usize::from(op == 4473);
            at += len.max(1);
        }
        (ops, traces)
    }

    /// The one thing it is for: a driver compiles it in a moment. A second call of the trace, or of a large function, is a
    /// second copy of it; this says so before a person waits for it.
    #[test]
    fn kernels_of_the_first_picture_stay_small() {
        for (name, spv) in [("first_light", SPV), ("first_light_strands", SPV_STRANDS)] {
            let (ops, traces) = size_of(spv);
            println!("{name}: {ops} instructions");
            assert_eq!(traces, 1, "{name}: one trace for every ray");
            assert!(ops <= 4000, "{name}: {ops} instructions, about {} s of a driver's time", ops / 1000);
        }
    }

    #[test]
    fn they_are_made_before_every_other_kernel() {
        let ahead: Vec<&str> = crate::trace_kernels::ahead().take(KERNELS.len()).collect();
        assert_eq!(ahead, KERNELS);
        assert_eq!((kernel(false), kernel(true)), (KERNELS[0], KERNELS[1]));
    }
}
