//! Kernels compiled in a program of their own.
//!
//! The graphics driver's compiler works in the process that asks for a pipeline, and keeps what it took there: the
//! kernels made ahead left the window some 1.5 GB larger until it was closed (2026-12-23, a scene of four spheres). So a
//! small program beside the engine compiles them (bin/luna_kernels.rs, as Unreal's ShaderCompileWorker and Chrome's GPU
//! process do), each into its file of the disk cache (pipeline_cache.rs); the program that draws reads the file back, in
//! milliseconds, and the compiler's memory goes when the helper ends: as soon as nothing is left to compile.
//!
//! They speak in lines. To the helper: `make <kernel>`, `later <kernel>` (one of those wanted ahead), `hurry 1` / `hurry 0`
//! (a frame stands waiting: normal priority, else below it). From it: `ready`, `made <ms> <MB it holds> <kernel>`,
//! `bad <kernel> <why>`, `off <why>` (it can't work here).
//!
//! Its input closing is the window's end, asked for or not. It then finishes what it has in hand and what is left of the
//! `later` ones, each on disk as it is done, and ends: a window closed after a minute left the largest kernels undone, and
//! every start began them again. One helper at a time makes kernels ahead on a computer (`os::claim`): another window
//! leaves them to it, and starts one of its own only for a kernel its picture needs now; two never make the same one.
//! An update stops it with the app's other programs that have no window (rostrum-app.iss CloseFrom).
//!
//! No picture depends on it. Without the program, or when two of them in a row end before a kernel is done (killed, or the
//! driver's compiler crashed), that kernel is compiled in this process as it always was.

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;

/// Helpers started for one kernel before it is compiled here.
const TRIES: u32 = 2;

/// Kernels compiled at once after the window went: few, whatever else the computer is doing now has the rest of it.
const ON_ITS_OWN: usize = 2;

/// What the helper says.
#[derive(Debug, PartialEq)]
pub enum Said {
    Ready,
    Made { ms: u64, holds_mb: u64, kernel: String },
    Bad { kernel: String, why: String },
    Off(String),
}

impl Said {
    /// None: a line of someone else's (a layer or a driver that prints).
    pub fn read(line: &str) -> Option<Said> {
        let (word, rest) = line.trim_end().split_once(' ').unwrap_or((line.trim_end(), ""));
        Some(match word {
            "ready" => Said::Ready,
            "made" => {
                let mut w = rest.splitn(3, ' ');
                let (ms, holds_mb) = (w.next()?.parse().ok()?, w.next()?.parse().ok()?);
                Said::Made { ms, holds_mb, kernel: w.next()?.to_string() }
            }
            "bad" => {
                let (kernel, why) = rest.split_once(' ').unwrap_or((rest, "no reason given"));
                Said::Bad { kernel: kernel.to_string(), why: why.to_string() }
            }
            "off" => Said::Off(rest.to_string()),
            _ => return None,
        })
    }

    pub fn line(&self) -> String {
        let flat = |s: &str| s.replace(['\n', '\r'], " ");
        match self {
            Said::Ready => "ready".into(),
            Said::Made { ms, holds_mb, kernel } => format!("made {ms} {holds_mb} {kernel}"),
            Said::Bad { kernel, why } => format!("bad {kernel} {}", flat(why)),
            Said::Off(why) => format!("off {}", flat(why)),
        }
    }
}

/// A helper that runs.
struct Running {
    /// closed (dropped), it ends
    to: ChildStdin,
    ready: bool,
    since: Instant,
    made: u32,
    most_mb: u64,
}

#[derive(Default)]
struct Link {
    running: Option<Running>,
    /// one more each start; a helper's end is told by its number
    number: u64,
    /// answers nobody took yet
    said: HashMap<String, Result<(), String>>,
    /// wanted ahead and not made yet: what a helper goes on with when this process ends
    later: Vec<String>,
    in_hand: usize,
    hurry: bool,
    /// helpers in a row that ended before they were ready
    unready: u32,
    /// never started again in this process
    off: bool,
    stopped: bool,
}

impl Link {
    fn tell(&mut self, line: &str) -> bool {
        self.running.as_mut().is_some_and(|r| writeln!(r.to, "{line}").and_then(|()| r.to.flush()).is_ok())
    }
}

struct Inner {
    /// what to start, without its pipes; None: there is no such program here
    command: Option<Box<dyn Fn() -> Command + Send + Sync>>,
    /// what the helper that makes kernels ahead is known by on this computer
    ahead: String,
    link: Mutex<Link>,
    news: Condvar,
}

impl Inner {
    fn lock(&self) -> MutexGuard<'_, Link> {
        self.link.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn heard(&self, number: u64, said: Said) {
        let mut l = self.lock();
        if l.number != number {
            return;
        }
        match said {
            Said::Ready => {
                l.unready = 0;
                if let Some(r) = l.running.as_mut() {
                    r.ready = true;
                }
            }
            Said::Made { ms, holds_mb, kernel } => {
                if ms > 1000 {
                    eprintln!("[rostrum-rt] kernel '{kernel}' compiled aside in {:.1} s (the helper holds {holds_mb} MB)", ms as f64 / 1000.0);
                }
                if let Some(r) = l.running.as_mut() {
                    r.made += 1;
                    r.most_mb = r.most_mb.max(holds_mb);
                }
                l.later.retain(|k| *k != kernel);
                l.said.insert(kernel, Ok(()));
            }
            Said::Bad { kernel, why } => {
                l.later.retain(|k| *k != kernel);
                l.said.insert(kernel, Err(why));
            }
            Said::Off(why) => {
                eprintln!("[rostrum-rt] kernel helper: {why}: kernels are compiled in this process");
                l.off = true;
            }
        }
        self.news.notify_all();
    }

    fn ended(&self, number: u64) {
        let mut l = self.lock();
        if l.number != number {
            return;
        }
        if let Some(r) = l.running.take() {
            if !r.ready {
                l.unready += 1;
                l.off |= l.unready >= TRIES;
            }
        }
        self.news.notify_all();
    }
}

/// The helper of one renderer: started by the first kernel that needs it, ended when nothing is left to compile.
#[derive(Clone)]
pub struct Helper(Arc<Inner>);

impl std::fmt::Debug for Helper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Helper")
    }
}

impl Helper {
    /// For the card with the unique id `card`, whose cache files begin with `cache_key`. Its place in
    /// `vkEnumeratePhysicalDevices` won't do: on a laptop with two the driver puts the fast one first only for a program that
    /// asks for it as the window does, and the helper was sent to the other one (0.7.5).
    pub fn new(card: [u8; 16], cache_key: &str) -> Self {
        let off = std::env::var("ROSTRUM_RT_KERNEL_HELPER").is_ok_and(|v| v.trim() == "0");
        let program = if off || serving() { None } else { program_beside_the_engine() };
        let args = [card_word(&card), cache_key.to_string()];
        Self::of(&ahead_name(cache_key), program.map(|p| -> Box<dyn Fn() -> Command + Send + Sync> {
            Box::new(move || {
                let mut c = Command::new(&p);
                c.args(&args);
                c
            })
        }))
    }

    fn of(ahead: &str, command: Option<Box<dyn Fn() -> Command + Send + Sync>>) -> Self {
        Self(Arc::new(Inner { command, ahead: ahead.to_string(), link: Mutex::default(), news: Condvar::new() }))
    }

    fn start(&self, l: &mut Link) -> bool {
        let Some(command) = self.0.command.as_ref().filter(|_| !l.off) else { return false };
        let mut c = command();
        c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const BELOW_NORMAL: u32 = 0x4000;
            const NO_WINDOW: u32 = 0x0800_0000;
            c.creation_flags(BELOW_NORMAL | NO_WINDOW);
        }
        let mut child = match c.spawn() {
            Ok(child) => child,
            Err(e) => {
                eprintln!("[rostrum-rt] kernel helper: {e}: kernels are compiled in this process");
                l.off = true;
                return false;
            }
        };
        let (Some(to), Some(from)) = (child.stdin.take(), child.stdout.take()) else { return false };
        l.number += 1;
        l.said.clear();
        l.running = Some(Running { to, ready: false, since: Instant::now(), made: 0, most_mb: 0 });
        let (number, inner) = (l.number, Arc::clone(&self.0));
        let listen = move || {
            let mut child: Child = child;
            for line in BufReader::new(from).lines() {
                match line {
                    Ok(line) => {
                        if let Some(said) = Said::read(&line) {
                            inner.heard(number, said);
                        }
                    }
                    Err(_) => break,
                }
            }
            inner.ended(number);
            let _ = child.wait();
        };
        if std::thread::Builder::new().name("rostrum-rt-kernel-helper".into()).spawn(listen).is_err() {
            l.running = None; // (its input closed: it ends)
            l.off = true;
            return false;
        }
        if l.hurry {
            l.tell("hurry 1");
        }
        for k in l.later.clone() {
            l.tell(&format!("later {k}"));
        }
        true
    }

    /// `kernels` are wanted ahead: made one after another as the bank asks (`make`), and by the helper on its own if this
    /// process ends before.
    pub fn later(&self, kernels: impl IntoIterator<Item = String>) {
        if self.0.command.is_none() {
            return;
        }
        let mut l = self.0.lock();
        for k in kernels {
            if !l.later.contains(&k) {
                l.tell(&format!("later {k}"));
                l.later.push(k);
            }
        }
    }

    /// Another process's helper is making the kernels ahead: they are left to it.
    pub fn left_to_another(&self) -> bool {
        self.0.command.is_some() && self.0.lock().running.is_none() && os::claimed(&self.0.ahead)
    }

    /// Has `kernel` compiled onto the disk, and waits for it. False: it wasn't, and is to be compiled here. (Each kernel is
    /// asked for by one worker at a time: kernel_bank.rs.) Err: the renderer is going (`stop`).
    pub fn make(&self, kernel: &str) -> Result<bool, String> {
        if self.0.command.is_none() {
            return Ok(false);
        }
        let mut l = self.0.lock();
        l.in_hand += 1;
        let mut done = false;
        for _ in 0..TRIES {
            if l.running.is_none() && !self.start(&mut l) {
                break;
            }
            let number = l.number;
            l.said.remove(kernel);
            l.tell(&format!("make {kernel}")); // (one that ended meanwhile: `ended` says so)
            while l.running.is_some() && l.number == number && !l.off && !l.said.contains_key(kernel) {
                l = self.0.news.wait(l).unwrap_or_else(|e| e.into_inner());
            }
            match l.said.remove(kernel) {
                Some(Ok(())) => {
                    done = true;
                    break;
                }
                Some(Err(why)) => {
                    eprintln!("[rostrum-rt] kernel '{kernel}' aside: {why}");
                    break;
                }
                None if l.off => break,
                None => {} // it ended before it was done
            }
        }
        l.in_hand -= 1;
        if !l.stopped {
            l.later.retain(|k| k != kernel); // (made, or compiled here now)
        }
        if l.stopped { Err(format!("'{kernel}': the renderer is going")) } else { Ok(done) }
    }

    /// The renderer goes: whoever waits is let go, none is started again, and the helper goes on alone (see above).
    pub fn stop(&self) {
        let mut l = self.0.lock();
        (l.stopped, l.off, l.running) = (true, true, None);
        self.0.news.notify_all();
    }

    /// A frame stands waiting for what is being compiled, or no longer.
    pub fn hurry(&self, on: bool) {
        let mut l = self.0.lock();
        if l.hurry != on {
            l.hurry = on;
            l.tell(if on { "hurry 1" } else { "hurry 0" });
        }
    }

    /// Nothing is left to compile: the helper ends, and the compiler's memory with it. (Not while another bank waits for it,
    /// or wants more of it. `there`: on disk, whoever made it.)
    pub fn rest(&self, there: impl Fn(&str) -> bool) {
        let mut l = self.0.lock();
        l.later.retain(|k| !there(k));
        if l.in_hand > 0 || (l.running.is_some() && !l.later.is_empty()) {
            return;
        }
        l.later.clear();
        if let Some(r) = l.running.take() {
            l.number += 1; // what it still says is nobody's
            eprintln!(
                "perf-info 3d mem kernels aside: {} in {:.1} s, the helper held {} MB and is let go",
                r.made,
                r.since.elapsed().as_secs_f64(),
                r.most_mb
            );
        }
    }
}

/// luna_kernels beside the DLL this code is in; None where it isn't (a test, rt_bench).
fn program_beside_the_engine() -> Option<PathBuf> {
    let p = os::this_module()?.parent()?.join(format!("luna_kernels{}", std::env::consts::EXE_SUFFIX));
    p.is_file().then_some(p)
}

/// A card's unique id as the helper is told it.
fn card_word(id: &[u8; 16]) -> String {
    id.iter().map(|b| format!("{b:02x}")).collect()
}

static SERVING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// This process is the helper: it compiles here and starts none.
fn serving() -> bool {
    SERVING.load(std::sync::atomic::Ordering::Acquire)
}

fn ahead_name(cache_key: &str) -> String {
    format!("Local\\rostrum-luna-kernels-{cache_key}")
}

/// What the helper has to do: in hand, and wanted ahead.
#[derive(Default)]
struct Work {
    later: VecDeque<String>,
    hand: Vec<String>,
}

impl Work {
    fn later(&mut self, kernel: &str) {
        if !self.later.iter().any(|k| k == kernel) && !self.hand.iter().any(|k| k == kernel) {
            self.later.push_back(kernel.to_string());
        }
    }

    fn begin(&mut self, kernel: &str) {
        self.later.retain(|k| k != kernel);
        self.hand.push(kernel.to_string());
    }

    fn done(&mut self, kernel: &str) {
        if let Some(at) = self.hand.iter().position(|k| k == kernel) {
            self.hand.swap_remove(at);
        }
    }

    /// With nobody left to ask: the next one to make, None while enough are in hand.
    fn next(&mut self) -> Option<String> {
        if self.hand.len() >= ON_ITS_OWN {
            return None;
        }
        let k = self.later.pop_front()?;
        self.hand.push(k.clone());
        Some(k)
    }
}

/// The helper's whole work (lib.rs `rt_kernel_helper`): a renderer of its own on `card`, each kernel asked for compiled on
/// a thread of its own (the asking bank's workers are what bounds them). Returns only when it can't work.
pub fn serve(card: &str, cache_key: &str) -> i32 {
    SERVING.store(true, std::sync::atomic::Ordering::Release);
    let say = |s: Said| {
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "{}", s.line()).and_then(|()| out.flush());
    };
    let here = crate::vk_ctx::VkContext::enumerate_devices().and_then(|all| {
        let at = all.iter().find(|d| card_word(&d.device_uuid) == card).map(|d| d.index);
        at.ok_or_else(|| format!("no graphics card {card} here"))
    });
    let compile = match here.and_then(|at| crate::renderer::RtRenderer::compiler(at, cache_key)) {
        Ok(c) => Arc::new(c),
        Err(e) => {
            say(Said::Off(e));
            return 1;
        }
    };
    let ahead = ahead_name(cache_key);
    let work = Arc::new((Mutex::new(Work::default()), Condvar::new()));
    let start = |kernel: String| {
        let (compile, work) = (Arc::clone(&compile), Arc::clone(&work));
        let one = format!("{ahead}-{kernel}");
        std::thread::spawn(move || {
            let t = Instant::now();
            // (another window's helper has it in hand: waited for, and then it is on disk)
            let made = os::alone(&one, || std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| compile(&kernel))));
            let made = made.unwrap_or_else(|_| Err("compiling it panicked".into()));
            let (ms, holds_mb) = (t.elapsed().as_millis() as u64, os::private_bytes() >> 20);
            work.0.lock().unwrap_or_else(|e| e.into_inner()).done(&kernel);
            work.1.notify_all();
            say(match made {
                Ok(()) => Said::Made { ms, holds_mb, kernel },
                Err(why) => Said::Bad { kernel, why },
            });
        });
    };
    say(Said::Ready);
    let mut claim = None;
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let lock = || work.0.lock().unwrap_or_else(|e| e.into_inner());
        match line.split_once(' ') {
            Some(("make", kernel)) => {
                lock().begin(kernel);
                start(kernel.to_string());
            }
            Some(("later", kernel)) => {
                if *claim.get_or_insert_with(|| os::claim(&ahead)) {
                    lock().later(kernel);
                }
            }
            Some(("hurry", on)) => os::hurry(on == "1"),
            _ => {}
        }
    }
    // the window went: the rest, on its own
    os::hurry(false);
    let mut w = work.0.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        while let Some(k) = w.next() {
            start(k);
        }
        if w.hand.is_empty() {
            os::end_now()
        }
        w = work.1.wait(w).unwrap_or_else(|e| e.into_inner());
    }
}

#[cfg(windows)]
pub mod os {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStringExt;
    use std::path::PathBuf;

    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        faults: u32,
        /// peak working, working, peak paged, paged, peak non-paged, non-paged, pagefile, peak pagefile, private
        bytes: [usize; 9],
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn CreateMutexW(security: *const c_void, owned: i32, name: *const u16) -> *mut c_void;
        fn OpenMutexW(access: u32, inherit: i32, name: *const u16) -> *mut c_void;
        fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
        fn ReleaseMutex(mutex: *mut c_void) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn GetLastError() -> u32;
        fn SetPriorityClass(process: *mut c_void, class: u32) -> i32;
        fn TerminateProcess(process: *mut c_void, code: u32) -> i32;
        fn GetModuleHandleExW(flags: u32, address: *const c_void, module: *mut *mut c_void) -> i32;
        fn GetModuleFileNameW(module: *mut c_void, name: *mut u16, len: u32) -> u32;
        fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut Counters, size: u32) -> i32;
    }

    fn wide(name: &str) -> Vec<u16> {
        name.encode_utf16().chain([0]).collect()
    }

    /// `name` is this process's until it ends. False: another has it.
    pub fn claim(name: &str) -> bool {
        const ALREADY_EXISTS: u32 = 183;
        // SAFETY: a name that ends in 0; the handle is kept open on purpose (or closed here)
        unsafe {
            let m = CreateMutexW(std::ptr::null(), 0, wide(name).as_ptr());
            if GetLastError() == ALREADY_EXISTS && !m.is_null() {
                CloseHandle(m);
                return false;
            }
        }
        true
    }

    /// Whether a process has `name` (`claim`).
    pub fn claimed(name: &str) -> bool {
        const SYNCHRONIZE: u32 = 0x0010_0000;
        // SAFETY: a name that ends in 0; the handle is closed
        unsafe {
            let m = OpenMutexW(SYNCHRONIZE, 0, wide(name).as_ptr());
            !m.is_null() && CloseHandle(m) != 0
        }
    }

    /// `f`, while no other process does its own under `name`.
    pub fn alone<T>(name: &str, f: impl FnOnce() -> T) -> T {
        const FOR_EVER: u32 = u32::MAX;
        // SAFETY: a name that ends in 0; taken and given back on this thread (one whose holder ended counts as taken)
        let m = unsafe { CreateMutexW(std::ptr::null(), 0, wide(name).as_ptr()) };
        if m.is_null() {
            return f();
        }
        unsafe { WaitForSingleObject(m, FOR_EVER) };
        let done = f();
        unsafe {
            ReleaseMutex(m);
            CloseHandle(m);
        }
        done
    }

    /// The file this code was loaded from.
    pub fn this_module() -> Option<PathBuf> {
        const FROM_ADDRESS: u32 = 4;
        const UNCHANGED_COUNT: u32 = 2;
        let mut module = std::ptr::null_mut();
        let mut name = vec![0u16; 32768];
        // SAFETY: an address in this module; the buffer's own length
        let n = unsafe {
            if GetModuleHandleExW(FROM_ADDRESS | UNCHANGED_COUNT, this_module as *const c_void, &mut module) == 0 {
                return None;
            }
            GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) as usize
        };
        (n > 0 && n < name.len()).then(|| PathBuf::from(std::ffi::OsString::from_wide(&name[..n])))
    }

    /// Memory that is this process's alone (what its log calls `private`); 0 where Windows doesn't say.
    pub fn private_bytes() -> u64 {
        let size = std::mem::size_of::<Counters>() as u32;
        let mut c = Counters { size, ..Default::default() };
        // SAFETY: PROCESS_MEMORY_COUNTERS_EX as Windows lays it out, and its size
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, size) };
        if ok != 0 { c.bytes[8] as u64 } else { 0 }
    }

    pub fn hurry(on: bool) {
        const NORMAL: u32 = 0x20;
        const BELOW_NORMAL: u32 = 0x4000;
        // SAFETY: this process's own handle
        unsafe { SetPriorityClass(GetCurrentProcess(), if on { NORMAL } else { BELOW_NORMAL }) };
    }

    /// Ends without taking the driver apart: its compiler may be at work on other threads.
    pub fn end_now() -> ! {
        // SAFETY: this process's own handle
        unsafe { TerminateProcess(GetCurrentProcess(), 0) };
        std::process::abort()
    }
}
#[cfg(not(windows))]
pub mod os {
    /// Not looked for yet elsewhere: kernels are compiled in the drawing process.
    pub fn this_module() -> Option<std::path::PathBuf> {
        None
    }
    pub fn private_bytes() -> u64 {
        0
    }
    pub fn hurry(_on: bool) {}
    pub fn claim(_name: &str) -> bool {
        true
    }
    pub fn claimed(_name: &str) -> bool {
        false
    }
    pub fn alone<T>(_name: &str, f: impl FnOnce() -> T) -> T {
        f()
    }
    pub fn end_now() -> ! {
        std::process::exit(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_helper_says_reads_back() {
        for s in [
            Said::Ready,
            Said::Made { ms: 12_600, holds_mb: 912, kernel: "wf_shade_core".into() },
            Said::Bad { kernel: "gbuffer".into(), why: "out of memory".into() },
            Said::Off("no such card".into()),
        ] {
            assert_eq!(Said::read(&s.line()), Some(s));
        }
        assert_eq!(Said::Off("a\nb".into()).line(), "off a b", "one line each");
        assert_eq!(Said::read("some layer: loaded"), None);
        assert_eq!(Said::read("made soon 5 gbuffer"), None);
    }

    #[test]
    fn without_the_program_every_kernel_is_compiled_here() {
        let h = Helper::of("", None);
        assert_eq!(h.make("gbuffer"), Ok(false));
        h.hurry(true);
        h.rest(|_| false);
        let gone = Helper::of("", Some(Box::new(|| Command::new("no such program of Rostrum's"))));
        assert_eq!(gone.make("gbuffer"), Ok(false));
        assert!(gone.0.lock().off, "and it isn't looked for again");
    }

    /// Runs `script` as the helper and counts its starts.
    #[cfg(windows)]
    fn scripted(script: &'static str) -> (Helper, Arc<std::sync::atomic::AtomicU32>) {
        let starts = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let n = Arc::clone(&starts);
        let helper = Helper::of(&format!("Local\\rostrum-test-{:p}", script), Some(Box::new(move || {
            n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut c = Command::new("powershell");
            c.args(["-NoProfile", "-NonInteractive", "-Command", script]);
            c
        })));
        (helper, starts)
    }

    #[cfg(windows)]
    #[test]
    fn a_kernel_is_made_by_the_helper_which_ends_when_nothing_is_left() {
        let (h, starts) = scripted(
            "[Console]::Out.WriteLine('ready'); while ($l = [Console]::In.ReadLine()) { if ($l -like 'make *') { [Console]::Out.WriteLine('made 5 100 ' + $l.Substring(5)) } }",
        );
        assert_eq!((h.make("one"), h.make("two")), (Ok(true), Ok(true)));
        assert_eq!(starts.load(std::sync::atomic::Ordering::Relaxed), 1, "one helper for both");
        h.0.lock().in_hand = 1;
        h.rest(|_| false);
        assert!(h.0.lock().running.is_some(), "another bank still waits for it");
        h.0.lock().in_hand = 0;
        h.later(["four".to_string()]);
        h.rest(|_| false);
        assert!(h.0.lock().running.is_some(), "or has more for it");
        h.rest(|k| k == "four");
        assert!(h.0.lock().running.is_none());
        assert_eq!(h.make("three"), Ok(true), "and a later kernel starts another");
        assert_eq!(starts.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    /// The window closed after a minute: the kernels it wanted ahead are made all the same, each once, two at a time.
    #[test]
    fn what_was_wanted_ahead_is_finished_after_the_window_went() {
        let mut w = Work::default();
        ["a", "b", "c", "d", "b"].iter().for_each(|k| w.later(k));
        w.begin("b"); // (asked for by a frame, still in hand)
        w.later("b");
        assert_eq!((w.next().as_deref(), w.next()), (Some("a"), None), "no more than two at once");
        w.done("b");
        assert_eq!((w.next().as_deref(), w.next()), (Some("c"), None));
        w.done("a");
        w.done("c");
        assert_eq!((w.next().as_deref(), w.next()), (Some("d"), None));
        w.done("d");
        assert!(w.hand.is_empty() && w.later.is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn a_helper_is_told_what_is_wanted_ahead_and_what_is_made_is_told_no_more() {
        // (answers with all it was told so far, as the kernel's name)
        let (h, _) = scripted(
            "[Console]::Out.WriteLine('ready'); $n = 0; while ($l = [Console]::In.ReadLine()) { if ($l -like 'later *') { $n++ } else { [Console]::Out.WriteLine('made ' + $n + ' 1 ' + $l.Substring(5)) } }",
        );
        h.later(["one".to_string(), "two".into(), "one".into()]);
        assert_eq!(h.make("one"), Ok(true));
        assert_eq!(h.0.lock().later, ["two"], "made: not gone on with");
    }

    /// Two windows open: one helper makes the kernels ahead, and its end leaves the name free.
    #[cfg(windows)]
    #[test]
    fn a_second_window_leaves_the_kernels_ahead_to_the_first_ones_helper() {
        let (h, _) = scripted("exit 1");
        assert!(!h.left_to_another());
        assert!(os::claim(&h.0.ahead) && !os::claim(&h.0.ahead));
        assert!(h.left_to_another());
        assert!(!Helper::of(&h.0.ahead, None).left_to_another(), "one that has no helper makes them itself");
        assert_eq!(os::alone("Local\\rostrum-test-alone", || 7), 7);
    }

    #[cfg(windows)]
    #[test]
    fn a_renderer_that_goes_waits_for_no_compile() {
        let (h, _) = scripted("[Console]::Out.WriteLine('ready'); while ([Console]::In.ReadLine()) {}");
        let asks = h.clone();
        let t = std::thread::spawn(move || asks.make("never done"));
        while h.0.lock().in_hand == 0 {
            std::thread::yield_now();
        }
        h.stop();
        assert!(t.join().unwrap().is_err(), "nor compiles it here");
        assert!(h.make("later").is_err());
    }

    /// Killed, or its compiler crashed: tried in one more, then compiled here. Nobody waits for ever.
    #[cfg(windows)]
    #[test]
    fn a_helper_that_ends_in_the_middle_is_started_once_more_and_no_more() {
        let (h, starts) = scripted("[Console]::Out.WriteLine('ready'); $null = [Console]::In.ReadLine()");
        assert_eq!(h.make("crashes"), Ok(false));
        assert_eq!(starts.load(std::sync::atomic::Ordering::Relaxed), TRIES);
        assert!(!h.0.lock().off, "the next kernel may still go well");
        let (h, starts) = scripted("exit 1");
        assert_eq!((h.make("a"), h.make("b")), (Ok(false), Ok(false)));
        assert_eq!(starts.load(std::sync::atomic::Ordering::Relaxed), TRIES, "one that never gets ready is left for good");
    }
}
