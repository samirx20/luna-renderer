//! What the shaders draw a light's points by and that stays as it is while the light moves: a glowing mesh's shares of
//! its light, a light picture's importance table. They lie in a buffer of their own (lights.slang gLightTables), laid anew
//! only when they are of other shapes or pictures. The light tree, small and made anew at every move, is not among them.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::glow::Stretch;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Table {
    /// a mesh's triangles (their stamp), stretched so, and the picture they glow by (its bindless index, TEX_NONE: evenly)
    /// (glow.rs)
    Glow(u64, Stretch, u32),
    /// a light texture (its bindless index), on a disk rather than a rectangle (dome_alias.rs build_light_alias)
    Picture(u32, bool),
}

/// Every table of `wanted`, one after another, and where each begins. 0 is none: the first word is nobody's.
pub fn lay<'a>(
    wanted: &BTreeSet<Table>,
    mut of: impl FnMut(&Table) -> Option<Cow<'a, [u32]>>,
) -> (BTreeMap<Table, u32>, Vec<u32>) {
    let mut words = vec![0u32];
    let at = wanted
        .iter()
        .map(|t| {
            let table = of(t).filter(|w| !w.is_empty());
            let at = table.as_ref().map_or(0, |_| words.len() as u32);
            words.extend_from_slice(table.as_deref().unwrap_or(&[]));
            (*t, at)
        })
        .collect();
    (at, words)
}
