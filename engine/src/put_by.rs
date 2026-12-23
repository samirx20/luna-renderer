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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::{channel, Sender};

    struct Large(Sender<&'static str>);
    impl Drop for Large {
        fn drop(&mut self) {
            let _ = self.0.send("dropped");
        }
    }

    #[test]
    fn it_goes_when_its_time_is_up_with_nobody_asking() {
        let (say, said) = channel();
        let gone = say.clone();
        let by = PutBy::new(Large(say), Duration::from_millis(20), move || drop(gone.send("gone")));
        assert_eq!((said.recv(), said.recv()), (Ok("dropped"), Ok("gone")), "its memory is back when that is said");
        assert!(!by.there());
        assert!(by.take().is_none(), "made anew then");
    }

    #[test]
    fn taken_back_in_time_it_is_the_same_one_and_stays() {
        let (say, said) = channel();
        let gone = say.clone();
        let by = PutBy::new(Large(say), Duration::from_secs(3600), move || drop(gone.send("gone")));
        assert!(by.there());
        let back = by.take().expect("still there");
        // (its thread ends without dropping it: both senders but `back`'s are gone when that is so)
        drop(back);
        assert_eq!(said.recv(), Ok("dropped"));
        assert!(said.recv().is_err(), "dropped once, by its owner, and never said to be gone");
    }
}
