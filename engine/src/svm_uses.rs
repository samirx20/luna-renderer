//! What the scene's node programs hold that most never do (shaders/svm_more.slang). The shaders are built without it, and
//! a scene that has it is drawn by those built with it.

use crate::types::SvmNode;

const MATH: u32 = 12;
const VECTOR_MATH: u32 = 13;
const SET_BSDF: u32 = 25;
const BEVEL: u32 = 28;
/// SET_BSDF's slots of the Ray Portal BSDF; past them the Principled's inputs few graphs feed.
const PORTAL: std::ops::RangeInclusive<u32> = 21..=23;
/// The first step of svm_more.slang, and the first of its large ones: Magic, Radial Tiling, Gabor, Wireframe, Raycast.
const MORE: u32 = 30;
const RARE: u32 = 34;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SvmUses {
    /// Anything of svm_more.slang, its maths too (SVM_MORE): Material's whole shader.
    pub more: bool,
    /// A large step (SVM_RARE): the path tracer's `gbuffer_rare`, and its full shade kernel.
    pub rare: bool,
    pub bevel: bool,
}

impl SvmUses {
    pub fn of(nodes: &[SvmNode]) -> Self {
        let mut uses = Self::default();
        for n in nodes {
            let (step, sub) = (n.op[0], n.op[1] >> 16);
            let set = step == SET_BSDF && sub >= *PORTAL.start();
            uses.more |= set || step >= MORE || (step == MATH && sub > 23) || (step == VECTOR_MATH && sub > 20);
            uses.rare |= (set && sub <= *PORTAL.end()) || step >= RARE;
            uses.bevel |= step == BEVEL;
        }
        uses
    }
}
