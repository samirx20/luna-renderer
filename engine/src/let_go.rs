//! Large card memory given back to the driver on a thread of its own.
//!
//! Leaving Rendered gives back some 600 MB in twenty pieces, and the driver takes milliseconds over each: 75 to 155 ms on
//! the window's thread (perf log 0.7.6). Nothing needs the memory at that moment. What is on its way out counts as free
//! already (`LetGo::owed`), and an allocation the card refuses waits for it and asks once more (`VkContext::allocate`).

use ash::vk;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

/// Smaller pieces are given back at once: handing them over costs as much.
const LARGE: u64 = 4 << 20;

#[derive(Default)]
struct Owed {
    queue: VecDeque<(vk::DeviceMemory, u64)>,
    /// Queued, and the one being given back.
    bytes: u64,
    closing: bool,
}

type Shared = Arc<(Mutex<Owed>, Condvar)>;

fn lock(s: &Shared) -> MutexGuard<'_, Owed> {
    s.0.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct LetGo {
    shared: Shared,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl LetGo {
    /// `free` gives one piece back (vkFreeMemory: the memory alone is to be left alone meanwhile, not the device).
    pub fn new(free: impl Fn(vk::DeviceMemory) + Send + 'static) -> Self {
        let shared: Shared = Shared::default();
        let theirs = Arc::clone(&shared);
        let work = move || {
            let mut owed = lock(&theirs);
            loop {
                if let Some((memory, size)) = owed.queue.pop_front() {
                    drop(owed);
                    free(memory);
                    owed = lock(&theirs);
                    owed.bytes -= size;
                    theirs.1.notify_all();
                } else if owed.closing {
                    return;
                } else {
                    owed = theirs.1.wait(owed).unwrap_or_else(|e| e.into_inner());
                }
            }
        };
        let thread = std::thread::Builder::new().name("rostrum-rt-let-go".into()).spawn(work).ok();
        Self { shared, thread }
    }

    /// Takes a piece nothing uses any more; false: it is the caller's to give back (small, or there is no thread).
    pub fn take(&self, memory: vk::DeviceMemory, size: u64) -> bool {
        if size < LARGE || self.thread.is_none() {
            return false;
        }
        let mut owed = lock(&self.shared);
        owed.queue.push_back((memory, size));
        owed.bytes += size;
        drop(owed);
        self.shared.1.notify_all();
        true
    }

    /// Bytes on their way back.
    pub fn owed(&self) -> u64 {
        lock(&self.shared).bytes
    }

    /// Waits until all of it is back; whether there was any.
    pub fn settle(&self) -> bool {
        let mut owed = lock(&self.shared);
        let any = owed.bytes > 0;
        while owed.bytes > 0 {
            owed = self.shared.1.wait(owed).unwrap_or_else(|e| e.into_inner());
        }
        any
    }

    /// All of it back and the thread done: before the device goes.
    pub fn finish(&mut self) {
        lock(&self.shared).closing = true;
        self.shared.1.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
