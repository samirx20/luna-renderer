//! An array a mesh has: here, or on the card alone once it lies there (scene_geometry.rs). Its length stays known, so
//! who only counts never brings it back; who reads it says what to do when it is away.
//!
//! Standard: a game engine's static mesh has no processor copy after its upload; Unreal keeps one only where a mesh asks.

/// Arrays another module made and gave away: `back` is called with `token` once nobody here reads them any more.
pub struct Given {
    token: *mut std::ffi::c_void,
    back: unsafe extern "C" fn(*mut std::ffi::c_void),
}

// SAFETY: the giver keeps no hand on the arrays and takes the token back from any thread.
unsafe impl Send for Given {}
unsafe impl Sync for Given {}

impl Given {
    /// # Safety
    /// `back(token)` may be called once, from any thread, and what was given with it stays as it is till then.
    pub unsafe fn new(token: *mut std::ffi::c_void, back: unsafe extern "C" fn(*mut std::ffi::c_void)) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self { token, back })
    }
}

impl Drop for Given {
    fn drop(&mut self) {
        unsafe { (self.back)(self.token) };
    }
}

enum Here<T> {
    Own(Vec<T>),
    Given { at: *const T, len: usize, _of: std::sync::Arc<Given> },
}

// SAFETY: a given array is read alone, and lives as long as its `Given`.
unsafe impl<T: Send + Sync> Send for Here<T> {}
unsafe impl<T: Send + Sync> Sync for Here<T> {}

impl<T> Here<T> {
    fn all(&self) -> &[T] {
        match self {
            Self::Own(v) => v,
            Self::Given { at, len, .. } => unsafe { std::slice::from_raw_parts(*at, *len) },
        }
    }
}

/// `len` elements, here or away; `blank`: away, all zeros and not on the card yet.
pub struct Held<T> {
    here: Here<T>,
    len: usize,
    blank: bool,
}

impl<T: Copy> Clone for Held<T> {
    fn clone(&self) -> Self {
        Self { here: Here::Own(self.here.all().to_vec()), len: self.len, blank: self.blank }
    }
}

impl<T> std::fmt::Debug for Held<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Held({} of {})", self.here.all().len(), self.len)
    }
}

impl<T> Default for Held<T> {
    fn default() -> Self {
        Self { here: Here::Own(Vec::new()), len: 0, blank: false }
    }
}

impl<T> From<Vec<T>> for Held<T> {
    fn from(here: Vec<T>) -> Self {
        Self { len: here.len(), here: Here::Own(here), blank: false }
    }
}

impl<T: Copy> Held<T> {
    /// # Safety
    /// `at` holds `len` elements for as long as `of` lives.
    pub unsafe fn given(at: *const T, len: usize, of: &std::sync::Arc<Given>) -> Self {
        if len == 0 {
            return Self::default();
        }
        Self { here: Here::Given { at, len, _of: of.clone() }, len, blank: false }
    }

    /// `len` zeros nobody wrote anywhere: the card clears its place for them.
    pub fn zeros(len: usize) -> Self {
        Self { here: Here::Own(Vec::new()), len, blank: len > 0 }
    }

    pub fn blank(&self) -> bool {
        self.blank
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn away(&self) -> bool {
        self.here.all().len() != self.len
    }

    /// Bytes of it here.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(self.here.all())
    }

    /// None: away.
    pub fn all(&self) -> Option<&[T]> {
        (!self.away()).then(|| self.here.all())
    }

    pub fn all_mut(&mut self) -> Option<&mut [T]> {
        if self.away() {
            return None;
        }
        if let Here::Given { .. } = self.here {
            self.here = Here::Own(self.here.all().to_vec()); // (to write in it, a copy of its own)
        }
        match &mut self.here {
            Here::Own(v) => Some(&mut v[..]),
            Here::Given { .. } => None,
        }
    }

    pub fn let_go(&mut self) {
        self.here = Here::Own(Vec::new());
        self.blank = false;
    }

    /// False, nothing changed: not as many as it has.
    pub fn come_back(&mut self, all: Vec<T>) -> bool {
        let fits = all.len() == self.len;
        if fits {
            self.here = Here::Own(all);
            self.blank = false;
        }
        fits
    }
}
