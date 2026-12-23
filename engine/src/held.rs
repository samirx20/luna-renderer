//! An array a mesh has: here, or on the card alone once it lies there (scene_geometry.rs). Its length stays known, so
//! who only counts never brings it back; who reads it says what to do when it is away.
//!
//! Standard: a game engine's static mesh has no processor copy after its upload; Unreal keeps one only where a mesh asks.

/// `len` elements, here or away.
#[derive(Clone, Debug)]
pub struct Held<T> {
    here: Vec<T>,
    len: usize,
}

impl<T> Default for Held<T> {
    fn default() -> Self {
        Self { here: Vec::new(), len: 0 }
    }
}

impl<T> From<Vec<T>> for Held<T> {
    fn from(here: Vec<T>) -> Self {
        Self { len: here.len(), here }
    }
}

impl<T> Held<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn away(&self) -> bool {
        self.here.len() != self.len
    }

    /// Bytes of it here.
    pub fn bytes(&self) -> usize {
        self.here.capacity() * std::mem::size_of::<T>()
    }

    /// None: away.
    pub fn all(&self) -> Option<&[T]> {
        (!self.away()).then_some(&self.here[..])
    }

    pub fn all_mut(&mut self) -> Option<&mut [T]> {
        if self.away() { None } else { Some(&mut self.here[..]) }
    }

    pub fn let_go(&mut self) {
        self.here = Vec::new();
    }

    /// False, nothing changed: not as many as it has.
    pub fn come_back(&mut self, all: Vec<T>) -> bool {
        let fits = all.len() == self.len;
        if fits {
            self.here = all;
        }
        fits
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_array_let_go_is_as_long_and_comes_back_whole_or_not_at_all() {
        let mut a = Held::from(vec![1u32, 2, 3]);
        assert_eq!((a.len(), a.away(), a.all()), (3, false, Some(&[1, 2, 3][..])));
        a.let_go();
        assert_eq!((a.len(), a.is_empty(), a.away()), (3, false, true));
        assert!(a.all().is_none() && a.all_mut().is_none());
        assert!(!a.come_back(vec![1, 2]) && a.away());
        assert!(a.come_back(vec![4, 5, 6]));
        assert_eq!(a.all(), Some(&[4, 5, 6][..]));
        let mut none = Held::<u32>::default();
        none.let_go();
        assert!(!none.away() && none.is_empty(), "nothing is never away");
    }
}
