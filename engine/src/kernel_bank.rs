//! Luna's compute kernels, each compiled once, off the thread that draws.
//!
//! A kernel the driver hasn't compiled yet takes it seconds (the path tracer's shade kernels tens of seconds on a busy
//! laptop), and the first Rendered of a new build needs about thirty: compiled inside the frame, on the window's drawing
//! thread, they held the whole window for minutes. Here workers compile them. A frame asks for the ones it needs
//! (`ask`): they go before the ones made ahead (`ahead`), one already being made is waited for and never started again,
//! and the frame either waits (a render, an agent's look) or is told they aren't ready (the window's view, which keeps its
//! last picture and asks again). Who waits is told what is being compiled and for how long, some times a second, and may
//! stop waiting (`Told`): what it asked for is compiled all the same.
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
    /// A picture asked for these: they are finished though it, or this program, ends first.
    fn wanted(&self, _keys: &[String]) {}
    /// A frame stands waiting for what is being made, or no longer.
    fn hurry(&self, _on: bool) {}
    /// Nothing is left to make.
    fn rest(&self) {}
    /// The bank stops: nobody waits for what is in hand.
    fn stop(&self) {}
}

/// What a waiting frame stands behind (`Told`).
#[derive(Clone, Copy, Debug)]
pub struct Compiling<'a> {
    /// the one in hand the longest among those asked for
    pub kernel: &'a str,
    /// how long it has been
    pub seconds: f32,
    /// how long this frame has stood here
    pub waited: f32,
    /// how many of those asked for are still to be made, it among them
    pub left: usize,
}

/// Told while a frame waits, every `TELL`. True: it waits no longer.
pub type Told<'a> = &'a mut dyn FnMut(&Compiling) -> bool;

/// Nobody listens.
pub fn untold(_: &Compiling) -> bool {
    false
}

/// What `ask` says when `Told` ended the wait.
pub const STOPPED: &str = "stopped by the host";

/// Often enough for a stop to end the wait at once (engine.py STOP_GRACE_S).
const TELL: Duration = Duration::from_millis(250);

/// How long a frame waits for its kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    /// Until every one is made.
    ForAll,
    /// Only for ones read back from disk, and no longer than `READ_BACK`, a part of a frame; one still to compile isn't
    /// waited for at all.
    Never,
    /// Not at all: they are asked for, and taken by a later ask that finds them made.
    Look,
}

/// The longest a frame that doesn't wait stays for kernels already on disk (each reads back in a few ms). At 400 ms a still
/// Rendered view stood that long at every ask, for a minute, while the workers were at the long ones (0.7.6).
const READ_BACK: Duration = Duration::from_millis(8);
/// Workers of a bank with little to make. All but the last make what is asked for and, between, the ones ahead; the last
/// only what is asked for, so a frame never waits behind long ones made ahead. They run below normal priority but while a
/// frame waits for them (`Wait::ForAll`): a new build's shade kernels hold a core for minutes each, and the drag or the
/// play beside them is the person's. One more only reads back what is on disk: a kernel asked for a minute ago and still
/// compiling never holds up one that takes milliseconds.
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

/// What a worker takes, and all that comes before it here.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Takes {
    There,
    Asked,
    Ahead,
}

struct State<M> {
    /// asked for, and on disk: before everything
    there: VecDeque<String>,
    asked: VecDeque<String>,
    ahead: VecDeque<String>,
    /// since when
    making: HashMap<String, Instant>,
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

    fn work(&self, takes: Takes) {
        let mut st = self.lock();
        loop {
            if st.stop {
                return;
            }
            let there = st.there.pop_front();
            let quick = there.is_some();
            let (key, wanted) = if let Some(k) = there {
                (k, true)
            } else if takes >= Takes::Asked && !st.asked.is_empty() {
                (st.asked.pop_front().unwrap_or_default(), true)
            } else if takes == Takes::Ahead && !st.ahead.is_empty() {
                (st.ahead.pop_front().unwrap_or_default(), false)
            } else {
                if st.making.is_empty() && st.asked.is_empty() && st.ahead.is_empty() {
                    self.maker.rest();
                }
                st = self.work.wait(st).unwrap_or_else(|e| e.into_inner());
                continue;
            };
            st.making.insert(key.clone(), Instant::now());
            pace::this_thread(quick || (wanted && st.waited_for)); // (under the lock: `ask` speeds up what it finds in `making`)
            drop(st);
            let began = std::time::Instant::now();
            // (one made ahead that is on disk already has nothing to do)
            let made = if wanted {
                Some(self.make(&key))
            } else if self.maker.on_disk(&key) {
                None
            } else {
                caught(&key, || self.maker.make_ahead(&key)).transpose()
            };
            let ms = began.elapsed().as_secs_f64() * 1000.0;
            if ms >= 20.0 {
                let why = if quick { "read back" } else if wanted { "asked for" } else { "ahead" };
                eprintln!("perf-info 3d rt.kernel {key} {ms:.0} ms ({why})");
            }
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
                    st.there.push_front(key);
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
            there: VecDeque::new(),
            asked: VecDeque::new(),
            ahead: VecDeque::new(),
            making: HashMap::new(),
            keep: HashSet::new(),
            made: HashMap::new(),
            waited_for: false,
            stop: false,
        };
        let shared = Arc::new(Shared { state: Mutex::new(state), work: Condvar::new(), done: Condvar::new(), maker });
        Self { shared, workers: vec![], most: most.max(WORKERS) }
    }

    fn start(&mut self) {
        while self.workers.len() <= self.most {
            // (the first is never the last: a thread refused leaves one that makes all)
            let takes = match self.workers.len() + 1 {
                n if n < self.most => Takes::Ahead,
                n if n == self.most => Takes::Asked,
                _ => Takes::There,
            };
            let shared = Arc::clone(&self.shared);
            match std::thread::Builder::new().name("rostrum-rt-kernels".into()).spawn(move || shared.work(takes)) {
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
            if !st.ahead.contains(&k) && !st.there.contains(&k) && !st.asked.contains(&k) && !st.making.contains_key(&k) && !st.made.contains_key(&k) {
                new.push(k.clone());
                st.ahead.push_back(k);
            }
        }
        self.shared.maker.later(&new); // (before a worker can find nothing left and let the helper go)
        self.shared.work.notify_all();
    }

    /// As `ahead`, for what a view waits for without standing still: each stays in hand once it is made, so the look that
    /// finds it on disk has it at once and needn't have it read back first.
    pub fn ahead_in_hand(&mut self, keys: Vec<String>) {
        {
            let mut st = self.shared.lock();
            for k in &keys {
                if !st.there.contains(k) && !st.asked.contains(k) && !st.made.contains_key(k) {
                    st.keep.insert(k.clone());
                }
            }
        }
        self.ahead(keys);
    }

    /// Whether nothing asked for among `keys` is still to be made: each is made, or failed, and another ask may have taken
    /// that answer already (one that failed is handed over once: who waited for it here would wait for good). Nothing is
    /// asked for here.
    pub fn answered(&self, keys: &[String]) -> bool {
        let st = self.shared.lock();
        !keys.iter().any(|k| st.there.contains(k) || st.asked.contains(k) || st.making.contains_key(k))
    }

    /// Has `keys` made, before anything made ahead, and waits for none: a frame that asks for some of them after others
    /// finds all on their way.
    pub fn want(&mut self, keys: &[String]) {
        self.start();
        let there: Vec<bool> = keys.iter().map(|k| self.shared.maker.on_disk(k)).collect();
        self.enqueue(&mut self.shared.lock(), &keys.iter().collect::<Vec<_>>(), &there);
    }

    fn enqueue(&self, st: &mut State<K::Made>, keys: &[&String], there: &[bool]) {
        let mut new = vec![];
        for (&k, &there) in keys.iter().zip(there) {
            if st.made.contains_key(k) || st.there.contains(k) || (st.asked.contains(k) && !there) {
                continue;
            }
            if st.making.contains_key(k) {
                st.keep.insert(k.clone());
            } else {
                st.ahead.retain(|a| a != k);
                if there {
                    st.asked.retain(|a| a != k); // (compiled since by someone else)
                    st.there.push_back(k.clone());
                    continue;
                }
                st.asked.push_back(k.clone());
            }
            new.push(k.clone());
        }
        if !new.is_empty() {
            self.shared.maker.wanted(&new);
        }
        self.shared.work.notify_all();
    }

    /// The kernels `keys`, each asked for once and handed over once, or None: not all made yet (`Wait::Never`); they go
    /// on being made and the next ask takes them. Err: the first that failed (asked for again, it is tried again), or
    /// STOPPED: `told` ended the wait, and they go on being made too.
    pub fn ask(&mut self, keys: &[String], wait: Wait, told: Told) -> Result<Option<Vec<(String, K::Made)>>, String> {
        self.start();
        let mut each = HashSet::new();
        let keys: Vec<&String> = keys.iter().filter(|k| each.insert(k.as_str())).collect();
        if self.workers.is_empty() {
            // no thread to be had: made here, as a frame that waits
            return keys.into_iter().map(|k| Ok((k.clone(), self.shared.make(k)?))).collect::<Result<Vec<_>, String>>().map(Some);
        }
        let there: Vec<bool> = keys.iter().map(|k| self.shared.maker.on_disk(k)).collect();
        let until = match wait {
            Wait::ForAll => None,
            Wait::Never if there.iter().all(|t| *t) => Some(Instant::now() + READ_BACK),
            Wait::Never | Wait::Look => Some(Instant::now()),
        };
        let mut st = self.shared.lock();
        st.waited_for = wait == Wait::ForAll;
        self.enqueue(&mut st, &keys, &there);
        if st.waited_for && keys.iter().any(|k| st.making.contains_key(*k)) {
            self.workers.iter().for_each(pace::up); // (whichever has one of them in hand)
        }
        if st.waited_for {
            self.shared.maker.hurry(true);
        }
        let began = Instant::now();
        while !keys.iter().all(|k| st.made.contains_key(*k)) {
            let Some(until) = until else {
                let (now, over) = self.shared.done.wait_timeout(st, TELL).unwrap_or_else(|e| e.into_inner());
                st = now;
                if !over.timed_out() {
                    continue;
                }
                let first = keys.iter().filter_map(|k| Some((st.making.get(*k)?.elapsed(), k.as_str()))).max();
                let (since, kernel) = first.unwrap_or((Duration::ZERO, keys[0].as_str()));
                let left = keys.iter().filter(|k| !st.made.contains_key(**k)).count();
                drop(st); // (the workers go on while the host is told)
                let ends = told(&Compiling { kernel, seconds: since.as_secs_f32(), waited: began.elapsed().as_secs_f32(), left });
                st = self.shared.lock();
                if ends {
                    st.waited_for = false;
                    self.shared.maker.hurry(false);
                    return Err(STOPPED.into());
                }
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
            st.there.clear();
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
