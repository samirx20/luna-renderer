//! What the shaders draw a light's points by and that stays as it is while the light moves: a glowing mesh's shares of
//! its area, a light picture's importance table. They lie in a buffer of their own (lights.slang gLightTables), laid anew
//! only when they are of other shapes or pictures. The light tree, small and made anew at every move, is not among them.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::glow::Stretch;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Table {
    /// a mesh's triangles (their stamp), stretched so (glow.rs)
    Glow(u64, Stretch),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_table_lies_whole_where_it_is_said_to() {
        let (a, b, c) = (Table::Glow(7, [0; 9]), Table::Glow(7, [1; 9]), Table::Picture(7, true));
        let words = |t: &Table| -> Option<Cow<'static, [u32]>> {
            match t {
                Table::Glow(_, s) => Some(Cow::Owned(vec![5 + s[0]; 3])),
                Table::Picture(..) => Some(Cow::Owned(vec![9, 8])),
            }
        };
        let (at, all) = lay(&[c, a, b, a].into(), words);
        assert_eq!((at.len(), all.len()), (3, 1 + 3 + 3 + 2));
        for t in [a, b, c] {
            let want = words(&t).unwrap();
            assert!(at[&t] > 0);
            assert_eq!(&all[at[&t] as usize..][..want.len()], &want[..], "{t:?}");
        }
        // one that can't be made is none, and takes nothing from the others
        let (at, all) = lay(&[a, c].into(), |t| words(t).filter(|_| *t != a));
        assert_eq!((at[&a], &all[at[&c] as usize..]), (0, &[9, 8][..]));
    }
}
