//! LUNA-NEXT rank 4: where a streamed texture's encoded levels wait for the sparse pool between uploads.
//!
//! The pool frees an evicted level's pages; when the GPU asks for it again its bytes must come from somewhere.
//! Holding every level of every streamed texture in RAM does not scale (300 8K UDIMs in BC7 are about 25 GB of
//! levels on a 16 GB laptop), so a [`LevelStore`] keeps levels in RAM up to a budget and writes the rest to one
//! spill file of its own, read back on demand: a whole level for a level upload ([`StoredLevels::level`]) or only
//! the block rows a tile spans for a tile upload ([`StoredLevels::packed_rect`]). Nothing is dropped or reduced:
//! every byte read back is the byte written. When the file can't be made (no temp folder, disk full) the levels
//! stay in RAM, as before.
//!
//! What goes to the file is written by a thread of its own, so neither a texture's coming nor a lower budget holds a
//! picture; a level is read from RAM until its place in the file is written.
//!
//! The budget is what the host says ([`LevelStore::set_most`]; 2048 MB until then), or `ROSTRUM_RT_STREAM_RAM_MB`, which
//! wins (0 = every streamed level goes to the file); the file lives in `ROSTRUM_RT_LEVEL_SPILL_DIR` (default `<temp>/rostrum-rt-levels`). Space is given back as textures go:
//! the file is emptied when nothing in it is live and removed when the store and its last texture are gone. On
//! Windows the file is opened without delete sharing, so a new store clears leftovers of a crashed process (the
//! files it can delete) and never touches a running one's.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::JoinHandle;

use crate::sparse_tex::{pack_rect, TexFormat};

const SPILL_PREFIX: &str = "luna-levels-";
const SPILL_EXT: &str = "bin";
/// Bytes that may wait in RAM for the writer; past them whoever brings more writes it itself.
const MOST_LEAVING: u64 = 256 << 20;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

struct SpillFile {
    path: PathBuf,
    file: File,
    /// Bytes written so far (the next level goes here).
    end: u64,
}

/// A level on its way to the file.
type Job = (Weak<Levels>, usize);

struct Inner {
    dir: Option<PathBuf>,
    /// The budget, and whether the environment set it.
    most: AtomicU64,
    fixed: bool,
    ram_used: AtomicU64,
    /// Of `ram_used`: on its way to the file.
    leaving: AtomicU64,
    /// Spilled bytes of live textures; at 0 the file is emptied. (Written with `spill` locked.)
    spilled_live: AtomicU64,
    spill: Mutex<Option<SpillFile>>,
    /// The spill file could not be made once: don't try again for every texture.
    spill_failed: std::sync::atomic::AtomicBool,
    /// Every texture's levels, for a lower budget.
    all: Mutex<Vec<Weak<Levels>>>,
    writer: Mutex<Option<(Sender<Job>, JoinHandle<()>)>>,
}

impl Drop for Inner {
    fn drop(&mut self) {
        if let Ok(slot) = self.spill.get_mut() {
            if let Some(s) = slot.take() {
                let path = s.path.clone();
                drop(s.file);
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

/// One renderer's store of streamed levels (see the module notes). Cheap to keep; makes its file on first spill.
pub struct LevelStore {
    inner: Arc<Inner>,
}

/// Where one level is: in RAM (`leaving`: the writer has it to write) or a span of the spill file.
enum Slot {
    Ram { bytes: Arc<Vec<u8>>, leaving: bool },
    File { offset: u64, len: usize },
}

struct Levels {
    inner: Arc<Inner>,
    /// Those at or past it stay in RAM.
    keep_from: usize,
    slots: Mutex<Vec<Slot>>,
}

/// A streamed texture's levels as the store keeps them. Dropping it gives its RAM budget and file space back.
pub struct StoredLevels(Arc<Levels>);

/// Bytes of a level: a part of what is held in RAM, or read from the file.
pub struct LevelBytes {
    bytes: Arc<Vec<u8>>,
    at: std::ops::Range<usize>,
}

impl std::ops::Deref for LevelBytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes[self.at.clone()]
    }
}

impl AsRef<[u8]> for LevelBytes {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl LevelStore {
    /// A store with `dir` for its spill file (None = RAM only) and `ram_budget` bytes of levels kept in RAM.
    pub fn new(dir: Option<PathBuf>, ram_budget: u64) -> Self {
        Self::with(dir, ram_budget, false)
    }

    fn with(dir: Option<PathBuf>, most: u64, fixed: bool) -> Self {
        Self {
            inner: Arc::new(Inner {
                dir,
                most: AtomicU64::new(most),
                fixed,
                leaving: AtomicU64::new(0),
                all: Mutex::new(Vec::new()),
                writer: Mutex::new(None),
                ram_used: AtomicU64::new(0),
                spilled_live: AtomicU64::new(0),
                spill: Mutex::new(None),
                spill_failed: std::sync::atomic::AtomicBool::new(false),
            }),
        }
    }

    /// The store from the environment (see the module notes).
    pub fn from_env() -> Self {
        let mb = std::env::var("ROSTRUM_RT_STREAM_RAM_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        let dir = match std::env::var_os("ROSTRUM_RT_LEVEL_SPILL_DIR") {
            Some(v) if !v.is_empty() => Some(PathBuf::from(v)),
            _ => Some(std::env::temp_dir().join("rostrum-rt-levels")),
        };
        Self::with(dir, mb.unwrap_or(2048).saturating_mul(1024 * 1024), mb.is_some())
    }

    /// Bytes of levels held in RAM now.
    pub fn ram_used(&self) -> u64 {
        self.inner.ram_used.load(Ordering::Relaxed)
    }

    /// Bytes of live levels in the spill file now.
    pub fn spilled(&self) -> u64 {
        self.inner.spilled_live.load(Ordering::Relaxed)
    }

    /// The most bytes of levels kept in RAM from now on; those past it go to the file, the longest there first. (One that
    /// is in the file stays there under a higher budget.)
    pub fn set_most(&self, bytes: u64) {
        if self.inner.fixed || self.inner.most.swap(bytes, Ordering::Relaxed) <= bytes {
            return;
        }
        let all: Vec<Arc<Levels>> = lock(&self.inner.all).iter().filter_map(Weak::upgrade).collect();
        for l in &all {
            l.leave();
        }
    }

    /// Takes a texture's levels: those at or past `keep_from` (its pinned mip tail: small, uploaded once) and every
    /// level that fits the RAM budget stay in RAM; the others go to the spill file, largest first being level 0.
    pub fn put(&self, levels: Vec<Vec<u8>>, keep_from: usize) -> StoredLevels {
        let bytes: usize = levels.iter().map(Vec::len).sum();
        self.inner.ram_used.fetch_add(bytes as u64, Ordering::Relaxed);
        let slots = levels.into_iter().map(|b| Slot::Ram { bytes: Arc::new(b), leaving: false }).collect();
        let at = Arc::new(Levels { inner: self.inner.clone(), keep_from, slots: Mutex::new(slots) });
        {
            let mut all = lock(&self.inner.all);
            all.retain(|l| l.strong_count() > 0);
            all.push(Arc::downgrade(&at));
        }
        at.leave();
        StoredLevels(at)
    }

}

impl Inner {
    /// Appends `bytes` to the spill file (made on first use): its offset, or None (no file).
    fn spill(&self, bytes: &[u8]) -> Option<u64> {
        if self.spill_failed.load(Ordering::Relaxed) {
            return None;
        }
        let mut guard = lock(&self.spill);
        if guard.is_none() {
            match open_spill(self.dir.as_ref()?) {
                Ok(s) => *guard = Some(s),
                Err(e) => {
                    eprintln!("[rostrum-rt] streamed levels stay in RAM: no spill file ({e})");
                    self.spill_failed.store(true, Ordering::Relaxed);
                    return None;
                }
            }
        }
        let s = guard.as_mut()?;
        let at = s.end;
        let wrote = (&s.file).seek(SeekFrom::Start(at)).and_then(|_| (&s.file).write_all(bytes));
        match wrote {
            Ok(()) => {
                s.end += bytes.len() as u64;
                self.spilled_live.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                Some(at)
            }
            Err(e) => {
                // a full disk: this level and the next stay in RAM; what is written stays readable
                eprintln!("[rostrum-rt] streamed level spill failed ({e}); kept in RAM");
                self.spill_failed.store(true, Ordering::Relaxed);
                None
            }
        }
    }

    /// Whether what is to stay in RAM is past the budget.
    fn over(&self) -> bool {
        let staying = self.ram_used.load(Ordering::Relaxed).saturating_sub(self.leaving.load(Ordering::Relaxed));
        staying > self.most.load(Ordering::Relaxed)
    }
}

impl Levels {
    /// The largest levels sent to the file while the store is past its budget.
    fn leave(self: &Arc<Self>) {
        if self.inner.dir.is_none() || self.inner.spill_failed.load(Ordering::Relaxed) {
            return;
        }
        let mut go = vec![];
        for (l, slot) in lock(&self.slots).iter_mut().enumerate().take(self.keep_from) {
            if !self.inner.over() {
                break;
            }
            if let Slot::Ram { bytes, leaving } = slot {
                if !*leaving && !bytes.is_empty() {
                    *leaving = true;
                    self.inner.leaving.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                    go.push(l);
                }
            }
        }
        for l in go {
            if self.inner.leaving.load(Ordering::Relaxed) > MOST_LEAVING || !self.send(l) {
                self.write(l);
            }
        }
    }

    /// Level `l` given to the writer; false: there is none.
    fn send(self: &Arc<Self>, l: usize) -> bool {
        let mut writer = lock(&self.inner.writer);
        if writer.is_none() {
            let (send, jobs) = std::sync::mpsc::channel::<Job>();
            let work = move || {
                for (at, l) in jobs {
                    if let Some(at) = at.upgrade() {
                        at.write(l);
                    }
                }
            };
            *writer = std::thread::Builder::new().name("rostrum-rt-levels".into()).spawn(work).ok().map(|t| (send, t));
        }
        writer.as_ref().is_some_and(|w| w.0.send((Arc::downgrade(self), l)).is_ok())
    }

    /// Level `l`, on its way, into the file; it stays in RAM where that fails.
    fn write(&self, l: usize) {
        let bytes = match lock(&self.slots).get(l) {
            Some(Slot::Ram { bytes, leaving: true }) => bytes.clone(),
            _ => return,
        };
        let at = self.inner.spill(&bytes);
        let len = bytes.len();
        if let Some(slot) = lock(&self.slots).get_mut(l) {
            *slot = match at {
                Some(offset) => Slot::File { offset, len },
                None => Slot::Ram { bytes, leaving: false },
            };
        }
        if at.is_some() {
            self.inner.ram_used.fetch_sub(len as u64, Ordering::Relaxed);
        }
        self.inner.leaving.fetch_sub(len as u64, Ordering::Relaxed);
    }
}

/// Makes this process's spill file in `dir` (clearing other processes' leftovers it may delete first).
fn open_spill(dir: &PathBuf) -> std::io::Result<SpillFile> {
    std::fs::create_dir_all(dir)?;
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with(SPILL_PREFIX) && name.ends_with(SPILL_EXT) {
                // a running store's file is open without delete sharing (Windows): this fails and it stays
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let path = dir.join(format!("{SPILL_PREFIX}{}-{seq}.{SPILL_EXT}", std::process::id()));
    let mut opts = std::fs::OpenOptions::new();
    opts.read(true).write(true).create_new(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_SHARE_READ only: no other process deletes or writes it while it is open
        opts.share_mode(0x0000_0001);
    }
    let file = opts.open(&path)?;
    Ok(SpillFile { path, file, end: 0 })
}

impl StoredLevels {
    /// How many levels.
    pub fn len(&self) -> usize {
        lock(&self.0.slots).len()
    }

    pub fn is_empty(&self) -> bool {
        lock(&self.0.slots).is_empty()
    }

    /// Whether level `l` is in the spill file (not RAM).
    pub fn spilled(&self, l: usize) -> bool {
        matches!(lock(&self.0.slots).get(l), Some(Slot::File { .. }))
    }

    /// Level `l`'s bytes. None = no such level or a failed read.
    pub fn level(&self, l: usize) -> Option<LevelBytes> {
        self.level_range(l, 0, usize::MAX)
    }

    /// Bytes `from..from + len` of level `l` (clamped to the level). None = no such level or a failed read.
    pub fn level_range(&self, l: usize, from: usize, len: usize) -> Option<LevelBytes> {
        let (offset, total) = match lock(&self.0.slots).get(l)? {
            Slot::Ram { bytes, .. } => {
                let end = from.saturating_add(len).min(bytes.len());
                return Some(LevelBytes { bytes: bytes.clone(), at: from.min(end)..end });
            }
            Slot::File { offset, len } => (*offset, *len),
        };
        let end = from.saturating_add(len).min(total);
        let from = from.min(end);
        let bytes = self.read(offset + from as u64, end - from)?;
        Some(LevelBytes { at: 0..bytes.len(), bytes: Arc::new(bytes) })
    }

    /// The tile `rect` (x, y, w, h in texels) of level `l` (`lw` x `lh` in `format`) packed block row by block row,
    /// as `sparse_tex::pack_rect` packs it out of the whole level; a spilled level reads only the rows it spans.
    pub fn packed_rect(
        &self,
        format: TexFormat,
        l: usize,
        lw: u32,
        lh: u32,
        rect: (u32, u32, u32, u32),
    ) -> Option<Vec<u8>> {
        let (from, len, sub_h, sub_rect) = rect_rows(format, lw, lh, rect)?;
        let rows = self.level_range(l, from, len)?;
        pack_rect(format, lw, sub_h, &rows, sub_rect)
    }

    fn read(&self, offset: u64, len: usize) -> Option<Vec<u8>> {
        let guard = lock(&self.0.inner.spill);
        let s = guard.as_ref()?;
        let mut out = vec![0u8; len];
        (&s.file).seek(SeekFrom::Start(offset)).ok()?;
        (&s.file).read_exact(&mut out).ok()?;
        Some(out)
    }
}

impl Drop for Levels {
    fn drop(&mut self) {
        let (mut ram, mut leaving, mut file) = (0u64, 0u64, 0u64);
        for s in self.slots.get_mut().unwrap_or_else(PoisonError::into_inner) {
            match s {
                Slot::Ram { bytes, leaving: goes } => {
                    ram += bytes.len() as u64;
                    leaving += if *goes { bytes.len() as u64 } else { 0 };
                }
                Slot::File { len, .. } => file += *len as u64,
            }
        }
        self.inner.ram_used.fetch_sub(ram, Ordering::Relaxed);
        self.inner.leaving.fetch_sub(leaving, Ordering::Relaxed);
        if file > 0 {
            let mut spill = lock(&self.inner.spill);
            if self.inner.spilled_live.fetch_sub(file, Ordering::Relaxed) == file {
                // nothing in the file is live any more: give the disk space back
                if let Some(s) = spill.as_mut() {
                    if s.file.set_len(0).is_ok() {
                        s.end = 0;
                    }
                }
                self.inner.spill_failed.store(false, Ordering::Relaxed);
            }
        }
    }
}

/// The block rows of a `lw` x `lh` level in `format` that the texel rectangle `rect` spans: (byte offset, byte
/// length, the rows' height in texels, `rect` within those rows). None = an empty rectangle or one past the level.
pub fn rect_rows(
    format: TexFormat,
    lw: u32,
    lh: u32,
    rect: (u32, u32, u32, u32),
) -> Option<(usize, usize, u32, (u32, u32, u32, u32))> {
    let (bw, bh) = format.block_extent();
    let pitch = lw.div_ceil(bw) as usize * format.block_bytes() as usize;
    let (x, y, w, h) = rect;
    if w == 0 || h == 0 || x.checked_add(w)? > lw || y.checked_add(h)? > lh {
        return None;
    }
    let (by, nby) = (y / bh, (y % bh + h).div_ceil(bh));
    Some((by as usize * pitch, nby as usize * pitch, nby * bh, (x, y - by * bh, w, h)))
}
