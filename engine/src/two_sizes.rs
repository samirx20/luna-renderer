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

    pub fn by_mut(&mut self) -> Option<&mut T> {
        self.by.as_mut()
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
