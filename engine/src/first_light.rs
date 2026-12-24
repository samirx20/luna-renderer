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
