//! Something dear to make and large to hold, kept for a while after its last use and then let go.
//!
//! The denoiser (its CUDA context, network and scratch: some 700 MB on the card and as much in the process) was made by
//! the first still Rendered picture and held until the window closed, whatever was shown after. Dropped each time the view
//! leaves Rendered it would be made anew at each return, half a second a time. So it is put by: a view that comes back
//! soon finds it, and one that doesn't has the memory back, whether or not another picture is drawn meanwhile.

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

type Slot<T> = Arc<(Mutex<Option<T>>, Condvar)>;

fn lock<T>(slot: &Slot<T>) -> MutexGuard<'_, Option<T>> {
    slot.0.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct PutBy<T: Send + 'static>(Slot<T>);

impl<T: Send + 'static> PutBy<T> {
    /// Kept for `keep`, then dropped on a thread of its own; `gone` is called after that. (No thread to be had: dropped now.)
    pub fn new(thing: T, keep: Duration, gone: impl FnOnce() + Send + 'static) -> Self {
        let slot: Slot<T> = Arc::new((Mutex::new(Some(thing)), Condvar::new()));
        let theirs = Arc::clone(&slot);
        let wait = move || {
            let until = Instant::now() + keep;
            let mut thing = lock(&theirs);
            while thing.is_some() {
                let left = until.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    break;
                }
                thing = theirs.1.wait_timeout(thing, left).unwrap_or_else(|e| e.into_inner()).0;
            }
            let old = thing.take();
            drop(thing);
            if old.is_some() {
                drop(old);
                gone();
            }
        };
        if std::thread::Builder::new().name("rostrum-rt-put-by".into()).spawn(wait).is_err() {
            lock(&slot).take();
        }
        Self(slot)
    }

    /// Back again, unless its time was up.
    pub fn take(self) -> Option<T> {
        let thing = lock(&self.0).take();
        self.0 .1.notify_all();
        thing
    }

    pub fn there(&self) -> bool {
        lock(&self.0).is_some()
    }
}
