//! What a view draws into, at two sizes: the one it is shown at, and the smaller one a gesture draws while the hand moves
//! ("Lower resolution while moving"). Made again at each change of size, the first move and the let-go each paid for every
//! image of the view; now the one not drawn into is kept by and turned back to. Only sizes of one view are kept: once the
//! view itself has another size (its window was resized) nothing of the old one stays.

pub type Size = (u32, u32);

pub struct TwoSizes<T> {
    by: Option<T>,
    /// The view's own size, as the host says it; None: nobody said, or there is no room, and nothing is kept.
    full: Option<Size>,
    /// The view's size when what is drawn into now was made (or last asked for).
    of: Option<Size>,
}

/// What `TwoSizes::turn` did for the size asked for.
pub enum Turn<T> {
    /// It is the one drawn into.
    Same,
    /// It was kept, and is drawn into again: its pictures are from before.
    Back,
    /// It is to be made (nothing is drawn into now), after these are let go.
    Make(Vec<T>),
}

impl<T> Default for TwoSizes<T> {
    fn default() -> Self {
        Self { by: None, full: None, of: None }
    }
}

impl<T> TwoSizes<T> {
    pub fn by(&self) -> Option<&T> {
        self.by.as_ref()
    }

    pub fn full(&self) -> Option<Size> {
        self.full
    }

    /// The view has this size from now on. What is returned is to be let go.
    #[must_use]
    pub fn set_full(&mut self, full: Option<Size>) -> Option<T> {
        if self.full == full {
            return None;
        }
        self.full = full;
        self.by.take()
    }

    #[must_use]
    pub fn take_by(&mut self) -> Option<T> {
        self.by.take()
    }

    pub fn turn(&mut self, now: &mut Option<T>, ask: Size, size: impl Fn(&T) -> Size) -> Turn<T> {
        let of = std::mem::replace(&mut self.of, self.full);
        if now.as_ref().is_some_and(|n| size(n) == ask) {
            return Turn::Same;
        }
        if self.by.as_ref().is_some_and(|b| size(b) == ask) {
            std::mem::swap(now, &mut self.by);
            return Turn::Back;
        }
        let (old, by) = (now.take(), self.by.take());
        let stays = |t: &T| {
            let Some(full) = self.full else { return false };
            let ((w, h), (aw, ah)) = (size(t), ask);
            let within = w <= full.0 && h <= full.1 && aw <= full.0 && ah <= full.1;
            within && ((ask == full) != (size(t) == full))
        };
        let mut gone = Vec::new();
        for (t, this_views) in [(old, of == self.full), (by, true)] {
            let Some(t) = t else { continue };
            if self.by.is_none() && this_views && stays(&t) {
                self.by = Some(t);
            } else {
                gone.push(t);
            }
        }
        Turn::Make(gone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: Size = (1000, 800);
    const SMALL: Size = (600, 480);
    const LESS: Size = (500, 400);

    /// (its size, which one made it is)
    type Set = (Size, u32);

    #[derive(Default)]
    struct View {
        now: Option<Set>,
        two: TwoSizes<Set>,
        made: u32,
        gone: Vec<Size>,
    }

    impl View {
        fn draw(&mut self, ask: Size) {
            if let Turn::Make(gone) = self.two.turn(&mut self.now, ask, |s| s.0) {
                self.gone.extend(gone.iter().map(|g| g.0));
                self.made += 1;
                self.now = Some((ask, self.made));
            }
            assert_eq!(self.now.unwrap().0, ask);
        }

        fn resize(&mut self, full: Size) {
            self.gone.extend(self.two.set_full(Some(full)).map(|g| g.0));
        }
    }

    #[test]
    fn a_gesture_makes_nothing_after_the_first() {
        let mut v = View::default();
        v.resize(FULL);
        v.draw(FULL);
        v.draw(SMALL);
        assert_eq!(v.made, 2);
        for _ in 0..5 {
            v.draw(FULL);
            v.draw(FULL);
            v.draw(SMALL);
        }
        assert_eq!((v.made, v.gone.len()), (2, 0));
    }

    #[test]
    fn another_step_replaces_the_small_one_alone() {
        let mut v = View::default();
        v.resize(FULL);
        for ask in [FULL, SMALL, LESS, FULL, SMALL] {
            v.draw(ask);
        }
        assert_eq!(v.gone, [SMALL, LESS], "never the whole one");
        assert_eq!(v.two.by().map(|b| *b), Some((FULL, 1)));
    }

    #[test]
    fn a_view_of_another_size_keeps_nothing_of_the_old_one() {
        let mut v = View::default();
        for full in [FULL, (900, 800), (1100, 900)] {
            v.resize(full);
            v.draw(full);
            assert!(v.two.by().is_none(), "{full:?}");
        }
        v.draw(SMALL);
        v.resize(FULL);
        assert!(v.two.by().is_none() && v.gone.contains(&(1100, 900)));
        v.draw(FULL);
        assert!(v.two.by().is_none(), "the small one was another view's");
    }

    #[test]
    fn nothing_is_kept_where_nobody_said_the_views_size() {
        let mut v = View::default();
        for ask in [FULL, SMALL, FULL] {
            v.draw(ask);
        }
        assert_eq!((v.made, v.gone.len()), (3, 2));
        v.resize(FULL);
        v.draw(FULL);
        v.draw(SMALL);
        assert!(v.two.by().is_some());
        assert!(v.two.set_full(None).is_some(), "given up when there is no room");
        v.draw(FULL);
        assert!(v.two.by().is_none());
    }
}
