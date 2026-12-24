//! Luna's compute kernels, each compiled once, off the thread that draws.
//!
//! A kernel the driver hasn't compiled yet takes it seconds (the path tracer's shade kernels tens of seconds on a busy
//! laptop), and the first Rendered of a new build needs about thirty: compiled inside the frame, on the window's drawing
//! thread, they held the whole window for minutes. Here workers compile them. A frame asks for the ones it needs
//! (`ask`): they go before the ones made ahead (`ahead`), one already being made is waited for and never started again,
//! and the frame either waits (a render, an agent's look) or is told they aren't ready (the window's view, which keeps its
//! last picture and asks again).
//!
//! What compiles, and keeps the memory it took, is a program of its own (kernel_helper.rs): a worker here waits for it and
//! reads the kernel back.
//!
//! Nothing here knows Vulkan: what makes a kernel is a `Maker` (renderer.rs `KernelMaker`), so the order and the waiting
//! are tested without a card.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Makes one kernel (compiled, or read back from the disk cache) and keeps what it compiled on disk.
pub trait Maker: Send + Sync + 'static {
    type Made: Send + 'static;
    fn make(&self, key: &str) -> Result<Self::Made, String>;
    /// Compiled before and kept on disk: `make` reads it back in milliseconds.
    fn on_disk(&self, key: &str) -> bool;
    /// Made ahead with nobody asking: what it compiled is on disk, the kernel itself is let go.
    fn discard(&self, made: Self::Made);
    /// Puts one nobody asked for on disk. The kernel itself where it was compiled in this process.
    fn make_ahead(&self, key: &str) -> Result<Option<Self::Made>, String> {
        self.make(key).map(Some)
    }
    /// These are wanted ahead, in this order (each still comes to `make_ahead`).
    fn later(&self, _keys: &[String]) {}
    /// A frame stands waiting for what is being made, or no longer.
    fn hurry(&self, _on: bool) {}
    /// Nothing is left to make.
    fn rest(&self) {}
    /// The bank stops: nobody waits for what is in hand.
    fn stop(&self) {}
}

/// How long a frame waits for its kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    /// Until every one is made.
    ForAll,
    /// Only for ones read back from disk, and no longer than `READ_BACK`; one still to compile isn't waited for at all.
    Never,
    /// Not at all: they are asked for, and taken by a later ask that finds them made.
    Look,
}

/// The longest a frame that doesn't wait stays for kernels already on disk (each reads back in a few ms).
const READ_BACK: Duration = Duration::from_millis(400);
/// Workers of a bank with little to make. All but the last make what is asked for and, between, the ones ahead; the last
/// only what is asked for, so a frame never waits behind long ones made ahead. They run below normal priority but while a
/// frame waits for them (`Wait::ForAll`): a new build's shade kernels hold a core for minutes each, and the drag or the
/// play beside them is the person's.
const WORKERS: usize = 2;
/// The most of a large one: each may hold some hundred megabytes of the driver's.
const MOST_WORKERS: usize = 6;

/// Workers for the path tracer's kernels on this machine: half its threads.
pub fn workers_here() -> usize {
    workers_for(std::thread::available_parallelism().map_or(1, |n| n.get()))
}

fn workers_for(threads: usize) -> usize {
    (threads / 2).clamp(WORKERS, MOST_WORKERS)
}

struct State<M> {
    asked: VecDeque<String>,
    ahead: VecDeque<String>,
    making: HashSet<String>,
    /// being made ahead when a frame asked for it: kept, not discarded
    keep: HashSet<String>,
    made: HashMap<String, Result<M, String>>,
    /// a frame stands still until what it asked for is made
    waited_for: bool,
    stop: bool,
}

struct Shared<K: Maker> {
    state: Mutex<State<K::Made>>,
    /// something to make, or stop
    work: Condvar,
    /// a kernel asked for was made
    done: Condvar,
    maker: K,
}

fn caught<T>(key: &str, make: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(make)).unwrap_or_else(|_| Err(format!("compiling '{key}' panicked")))
}

impl<K: Maker> Shared<K> {
    fn lock(&self) -> MutexGuard<'_, State<K::Made>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn make(&self, key: &str) -> Result<K::Made, String> {
        caught(key, || self.maker.make(key))
    }

    fn work(&self, takes_ahead: bool) {
        let mut st = self.lock();
        loop {
            if st.stop {
                return;
            }
            let (key, wanted) = if let Some(k) = st.asked.pop_front() {
                (k, true)
            } else if takes_ahead && !st.ahead.is_empty() {
                (st.ahead.pop_front().unwrap_or_default(), false)
            } else {
                if st.making.is_empty() && st.ahead.is_empty() {
                    self.maker.rest();
                }
                st = self.work.wait(st).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            st.making.insert(key.clone());
            pace::this_thread(wanted && st.waited_for); // (under the lock: `ask` speeds up what it finds in `making`)
            drop(st);
            // (one made ahead that is on disk already has nothing to do)
            let made = if wanted {
                Some(self.make(&key))
            } else if self.maker.on_disk(&key) {
                None
            } else {
                caught(&key, || self.maker.make_ahead(&key)).transpose()
            };
            st = self.lock();
            st.making.remove(&key);
            let kept = st.keep.remove(&key);
            match made {
                Some(m) if wanted || kept => {
                    st.made.insert(key, m);
                    self.done.notify_all();
                }
                Some(Ok(m)) => {
                    drop(st);
                    self.maker.discard(m);
                    st = self.lock();
                }
                Some(Err(e)) if !st.stop => eprintln!("[rostrum-rt] kernel '{key}' made ahead: {e}"),
                Some(Err(_)) => {}
                // asked for while its file was looked up, or made aside: read back now
                None if kept => {
                    st.asked.push_front(key);
                    self.work.notify_all();
                }
                None => {}
            }
        }
    }
}

/// A worker's priority: normal for what a frame waits for, below it for the rest.
#[cfg(windows)]
mod pace {
    use std::os::windows::io::AsRawHandle;

    type Handle = *mut std::ffi::c_void;
    const BELOW_NORMAL: i32 = -1;
    const NORMAL: i32 = 0;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> Handle;
        fn SetThreadPriority(thread: Handle, priority: i32) -> i32;
    }

    pub fn this_thread(waited_for: bool) {
        // SAFETY: this thread's own pseudo handle
        unsafe { SetThreadPriority(GetCurrentThread(), if waited_for { NORMAL } else { BELOW_NORMAL }) };
    }

    /// A frame waits for what `worker` is making.
    pub fn up(worker: &std::thread::JoinHandle<()>) {
        // SAFETY: the handle is open for as long as `worker` is
        unsafe { SetThreadPriority(worker.as_raw_handle(), NORMAL) };
    }
}
#[cfg(not(windows))]
mod pace {
    pub fn this_thread(_waited_for: bool) {}
    pub fn up(_worker: &std::thread::JoinHandle<()>) {}
}

pub struct KernelBank<K: Maker> {
    shared: Arc<Shared<K>>,
    workers: Vec<std::thread::JoinHandle<()>>,
    /// how many there are to be
    most: usize,
}

impl<K: Maker> KernelBank<K> {
    /// No worker runs until something is asked for or made ahead.
    pub fn new(maker: K) -> Self {
        Self::with_workers(maker, WORKERS)
    }

    /// As `new`, with `most` workers (two at least).
    pub fn with_workers(maker: K, most: usize) -> Self {
        let state = State {
            asked: VecDeque::new(),
            ahead: VecDeque::new(),
            making: HashSet::new(),
            keep: HashSet::new(),
            made: HashMap::new(),
            waited_for: false,
            stop: false,
        };
        let shared = Arc::new(Shared { state: Mutex::new(state), work: Condvar::new(), done: Condvar::new(), maker });
        Self { shared, workers: vec![], most: most.max(WORKERS) }
    }

    fn start(&mut self) {
        while self.workers.len() < self.most {
            // (the first is never the last: a thread refused leaves one that makes both)
            let (shared, ahead) = (Arc::clone(&self.shared), self.workers.len() + 1 < self.most);
            match std::thread::Builder::new().name("rostrum-rt-kernels".into()).spawn(move || shared.work(ahead)) {
                Ok(h) => self.workers.push(h),
                Err(e) => {
                    eprintln!("[rostrum-rt] kernel worker: {e}");
                    return;
                }
            }
        }
    }

    /// Compiles a kernel onto the disk on the thread that calls it: the helper's work (kernel_helper.rs).
    pub fn compiler(&self) -> impl Fn(&str) -> Result<(), String> + Send + Sync + 'static {
        let shared = Arc::clone(&self.shared);
        move |key| {
            if !shared.maker.on_disk(key) {
                shared.make(key).map(|made| shared.maker.discard(made))?;
            }
            Ok(())
        }
    }

    /// Whether `key` is compiled already: read back when asked for, not made.
    pub fn on_disk(&self, key: &str) -> bool {
        self.shared.maker.on_disk(key)
    }

    /// Makes `keys` when nothing is asked for, in this order, so a later frame finds them on disk.
    pub fn ahead(&mut self, keys: impl IntoIterator<Item = String>) {
        self.start();
        let mut new = vec![];
        let mut st = self.shared.lock();
        for k in keys {
            if !st.ahead.contains(&k) && !st.asked.contains(&k) && !st.making.contains(&k) && !st.made.contains_key(&k) {
                new.push(k.clone());
                st.ahead.push_back(k);
            }
        }
        self.shared.maker.later(&new); // (before a worker can find nothing left and let the helper go)
        self.shared.work.notify_all();
    }

    /// The kernels `keys`, each asked for once and handed over once, or None: not all made yet (`Wait::Never`); they go
    /// on being made and the next ask takes them. Err: the first that failed (asked for again, it is tried again).
    pub fn ask(&mut self, keys: &[String], wait: Wait) -> Result<Option<Vec<(String, K::Made)>>, String> {
        self.start();
        let mut each = HashSet::new();
        let keys: Vec<&String> = keys.iter().filter(|k| each.insert(k.as_str())).collect();
        if self.workers.is_empty() {
            // no thread to be had: made here, as a frame that waits
            return keys.into_iter().map(|k| Ok((k.clone(), self.shared.make(k)?))).collect::<Result<Vec<_>, String>>().map(Some);
        }
        let until = match wait {
            Wait::ForAll => None,
            Wait::Never if keys.iter().all(|k| self.shared.maker.on_disk(k)) => Some(Instant::now() + READ_BACK),
            Wait::Never | Wait::Look => Some(Instant::now()),
        };
        let mut st = self.shared.lock();
        st.waited_for = wait == Wait::ForAll;
        for &k in &keys {
            if st.made.contains_key(k) || st.asked.contains(k) {
                continue;
            }
            if st.making.contains(k) {
                st.keep.insert(k.clone());
                continue;
            }
            st.ahead.retain(|a| a != k);
            st.asked.push_back(k.clone());
        }
        if st.waited_for && keys.iter().any(|k| st.making.contains(*k)) {
            self.workers.iter().for_each(pace::up); // (whichever has one of them in hand)
        }
        self.shared.work.notify_all();
        if st.waited_for {
            self.shared.maker.hurry(true);
        }
        while !keys.iter().all(|k| st.made.contains_key(*k)) {
            let Some(until) = until else {
                st = self.shared.done.wait(st).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            let left = until.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(None);
            }
            st = self.shared.done.wait_timeout(st, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        if std::mem::take(&mut st.waited_for) {
            self.shared.maker.hurry(false);
        }
        if let Some(k) = keys.iter().find(|k| matches!(st.made.get(**k), Some(Err(_)))) {
            if let Some(Err(e)) = st.made.remove(*k) {
                return Err(e);
            }
        }
        Ok(Some(keys.iter().filter_map(|k| Some(((*k).clone(), st.made.remove(*k)?.ok()?))).collect()))
    }

    /// Stops the workers (the kernel in hand is finished first, and so on disk) and lets go of what nobody took.
    /// Before the device goes.
    pub fn stop(&mut self) {
        {
            let mut st = self.shared.lock();
            st.stop = true;
            st.asked.clear();
            st.ahead.clear();
        }
        self.shared.maker.stop();
        self.shared.work.notify_all();
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
        let left: Vec<K::Made> = self.shared.lock().made.drain().filter_map(|(_, m)| m.ok()).collect();
        left.into_iter().for_each(|m| self.shared.maker.discard(m));
    }
}

impl<K: Maker> Drop for KernelBank<K> {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A maker that counts, and holds every kernel named "slow…" until it is let go.
    #[derive(Clone, Default)]
    struct Fake(Arc<Inner>);
    #[derive(Default)]
    struct Inner {
        made: Mutex<Vec<String>>,
        disk: Mutex<HashSet<String>>,
        discarded: Mutex<Vec<String>>,
        /// made ahead aside, as the helper does: on disk, not here
        aside: std::sync::atomic::AtomicBool,
        rests: std::sync::atomic::AtomicU32,
        hurried: Mutex<Vec<bool>>,
        open: Mutex<bool>,
        opened: Condvar,
    }
    impl Fake {
        fn let_go(&self) {
            *self.0.open.lock().unwrap() = true;
            self.0.opened.notify_all();
        }
        fn times(&self, key: &str) -> usize {
            self.0.made.lock().unwrap().iter().filter(|k| *k == key).count()
        }
        fn started(&self, key: &str) {
            while self.times(key) == 0 {
                std::thread::yield_now();
            }
        }
    }
    impl Maker for Fake {
        type Made = String;
        fn make(&self, key: &str) -> Result<String, String> {
            self.0.made.lock().unwrap().push(key.into());
            if key.starts_with("slow") {
                let mut open = self.0.open.lock().unwrap();
                while !*open {
                    open = self.0.opened.wait(open).unwrap();
                }
            }
            if key.starts_with("bad") {
                return Err(format!("{key} failed"));
            }
            self.0.disk.lock().unwrap().insert(key.into());
            Ok(key.to_uppercase())
        }
        fn on_disk(&self, key: &str) -> bool {
            self.0.disk.lock().unwrap().contains(key)
        }
        fn discard(&self, made: String) {
            self.0.discarded.lock().unwrap().push(made);
        }
        fn make_ahead(&self, key: &str) -> Result<Option<String>, String> {
            let made = self.make(key)?;
            Ok((!self.0.aside.load(std::sync::atomic::Ordering::Relaxed)).then_some(made))
        }
        fn hurry(&self, on: bool) {
            self.0.hurried.lock().unwrap().push(on);
        }
        fn rest(&self) {
            self.0.rests.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn keys(ks: &[&str]) -> Vec<String> {
        ks.iter().map(|k| k.to_string()).collect()
    }

    #[test]
    fn a_view_is_told_at_once_and_takes_them_when_they_are_made() {
        let fake = Fake::default();
        let mut bank = KernelBank::new(fake.clone());
        let want = keys(&["slow_shade", "refill"]);
        assert_eq!(bank.ask(&want, Wait::Never), Ok(None), "one still to compile: not waited for");
        fake.started("slow_shade");
        assert_eq!(bank.ask(&want, Wait::Never), Ok(None), "asked again meanwhile");
        fake.let_go();
        let got = bank.ask(&want, Wait::ForAll).unwrap().unwrap();
        assert_eq!(got, [("slow_shade".to_string(), "SLOW_SHADE".to_string()), ("refill".into(), "REFILL".into())]);
        assert_eq!((fake.times("slow_shade"), fake.times("refill")), (1, 1), "each compiled once");
    }

    #[test]
    fn a_frame_waits_for_the_one_being_made_ahead_and_never_starts_it_again() {
        let fake = Fake::default();
        let mut bank = KernelBank::new(fake.clone());
        bank.ahead(keys(&["slow_shade"]));
        fake.started("slow_shade");
        assert_eq!(bank.ask(&keys(&["slow_shade"]), Wait::Never), Ok(None));
        fake.let_go();
        assert_eq!(bank.ask(&keys(&["slow_shade"]), Wait::ForAll).unwrap().unwrap().len(), 1);
        assert_eq!(fake.times("slow_shade"), 1);
    }

    #[test]
    fn one_made_aside_is_read_back_by_the_frame_that_asked_meanwhile() {
        let fake = Fake::default();
        fake.0.aside.store(true, std::sync::atomic::Ordering::Relaxed);
        let mut bank = KernelBank::new(fake.clone());
        bank.ahead(keys(&["slow_shade", "refill"]));
        fake.started("slow_shade");
        assert_eq!(bank.ask(&keys(&["slow_shade"]), Wait::Never), Ok(None));
        fake.let_go();
        assert_eq!(bank.ask(&keys(&["slow_shade"]), Wait::ForAll).unwrap().unwrap().len(), 1);
        assert_eq!(*fake.0.hurried.lock().unwrap(), [true, false], "the compiler is hurried only while a frame stands");
        while fake.0.rests.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            std::thread::yield_now(); // (and told when nothing is left, so that it can end)
        }
        assert!(fake.0.discarded.lock().unwrap().is_empty(), "nothing of one made ahead was ever here");
        let compile = bank.compiler();
        assert_eq!((compile("refill"), compile("new"), compile("bad")), (Ok(()), Ok(()), Err("bad failed".into())));
        assert_eq!((fake.times("refill"), fake.times("new")), (1, 1));
    }

    #[test]
    fn what_a_frame_asks_for_is_not_held_up_by_one_made_ahead() {
        let fake = Fake::default();
        let mut bank = KernelBank::new(fake.clone());
        bank.ahead(keys(&["slow_far", "later"]));
        fake.started("slow_far");
        assert_eq!(bank.ask(&keys(&["now"]), Wait::ForAll).unwrap().unwrap().len(), 1, "the other worker makes it");
        assert_eq!(fake.times("later"), 0, "the last worker makes nothing ahead");
        fake.let_go();
    }

    #[test]
    fn half_the_threads_compile_and_one_is_kept_for_a_frame() {
        assert_eq!([1, 4, 8, 12, 32].map(workers_for), [2, 2, 4, 6, 6]);
        let fake = Fake::default();
        let mut bank = KernelBank::with_workers(fake.clone(), 4);
        bank.ahead(keys(&["slow_a", "slow_b", "slow_c", "slow_d"]));
        for k in ["slow_a", "slow_b", "slow_c"] {
            fake.started(k); // (none of them ends before `let_go`: three at a time)
        }
        assert_eq!(bank.ask(&keys(&["now"]), Wait::ForAll).unwrap().unwrap().len(), 1, "the fourth makes it");
        assert_eq!(fake.times("slow_d"), 0, "and nothing made ahead");
        fake.let_go();
    }

    #[test]
    fn one_on_disk_is_waited_for_a_moment_by_a_view_and_skipped_ahead() {
        let fake = Fake::default();
        fake.0.disk.lock().unwrap().insert("kept".into());
        let mut bank = KernelBank::new(fake.clone());
        bank.ahead(keys(&["kept", "new"]));
        fake.started("new");
        assert_eq!(fake.times("kept"), 0, "made ahead only while it isn't on disk");
        // (a loaded machine may take longer than the moment it waits: then the next ask has it)
        while bank.ask(&keys(&["kept"]), Wait::Never).unwrap().is_none() {}
        assert_eq!(fake.times("kept"), 1);
    }

    #[test]
    fn a_look_waits_for_nothing_and_finds_them_made_later() {
        let fake = Fake::default();
        fake.0.disk.lock().unwrap().insert("slow_kept".into());
        let mut bank = KernelBank::new(fake.clone());
        let want = keys(&["slow_kept"]);
        // (it is on disk, and still held: a look that waited for it would wait 400 ms here)
        let from = Instant::now();
        assert_eq!(bank.ask(&want, Wait::Look), Ok(None));
        assert!(from.elapsed() < READ_BACK, "not even for one on disk");
        fake.started("slow_kept");
        fake.let_go();
        while bank.ask(&want, Wait::Look).unwrap().is_none() {
            std::thread::yield_now();
        }
        assert_eq!(fake.times("slow_kept"), 1, "read back once, however often it was looked for");
    }

    #[test]
    fn a_failed_one_is_said_and_tried_again_when_asked_again() {
        let fake = Fake::default();
        let mut bank = KernelBank::new(fake.clone());
        for _ in 0..2 {
            assert_eq!(bank.ask(&keys(&["bad", "good"]), Wait::ForAll), Err("bad failed".into()));
        }
        assert_eq!((fake.times("bad"), fake.times("good")), (2, 1));
    }

    #[test]
    fn stopping_finishes_the_one_in_hand_and_drops_what_nobody_took() {
        let fake = Fake::default();
        let mut bank = KernelBank::new(fake.clone());
        bank.ahead(keys(&["slow_a", "b"]));
        fake.started("slow_a");
        let go = fake.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            go.let_go();
        });
        bank.stop();
        t.join().unwrap();
        assert!(fake.on_disk("slow_a"), "its work is on disk for the next start");
        assert_eq!(*fake.0.discarded.lock().unwrap(), ["SLOW_A"]);
        assert_eq!(fake.times("b"), 0, "the rest wait for the next start");
    }
}
