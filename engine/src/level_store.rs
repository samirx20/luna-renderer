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
//! The budget is `ROSTRUM_RT_STREAM_RAM_MB` (default 2048 MB; 0 = every streamed level goes to the file); the file
//! lives in `ROSTRUM_RT_LEVEL_SPILL_DIR` (default `<temp>/rostrum-rt-levels`). Space is given back as textures go:
//! the file is emptied when nothing in it is live and removed when the store and its last texture are gone. On
//! Windows the file is opened without delete sharing, so a new store clears leftovers of a crashed process (the
//! files it can delete) and never touches a running one's.

use std::borrow::Cow;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::sparse_tex::{pack_rect, TexFormat};

const SPILL_PREFIX: &str = "luna-levels-";
const SPILL_EXT: &str = "bin";

struct SpillFile {
    path: PathBuf,
    file: File,
    /// Bytes written so far (the next level goes here).
    end: u64,
}

struct Inner {
    dir: Option<PathBuf>,
    ram_budget: u64,
    ram_used: AtomicU64,
    /// Spilled bytes of live textures; at 0 the file is emptied.
    spilled_live: AtomicU64,
    spill: Mutex<Option<SpillFile>>,
    /// The spill file could not be made once: don't try again for every texture.
    spill_failed: std::sync::atomic::AtomicBool,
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

/// Where one level is: in RAM or a span of the spill file.
enum Slot {
    Ram(Vec<u8>),
    File { offset: u64, len: usize },
}

/// A streamed texture's levels as the store keeps them. Dropping it gives its RAM budget and file space back.
pub struct StoredLevels {
    inner: Arc<Inner>,
    slots: Vec<Slot>,
}

impl LevelStore {
    /// A store with `dir` for its spill file (None = RAM only) and `ram_budget` bytes of levels kept in RAM.
    pub fn new(dir: Option<PathBuf>, ram_budget: u64) -> Self {
        Self {
            inner: Arc::new(Inner {
                dir,
                ram_budget,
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
        Self::new(dir, mb.unwrap_or(2048).saturating_mul(1024 * 1024))
    }

    /// Bytes of levels held in RAM now.
    pub fn ram_used(&self) -> u64 {
        self.inner.ram_used.load(Ordering::Relaxed)
    }

    /// Bytes of live levels in the spill file now.
    pub fn spilled(&self) -> u64 {
        self.inner.spilled_live.load(Ordering::Relaxed)
    }

    /// Takes a texture's levels: those at or past `keep_from` (its pinned mip tail: small, uploaded once) and every
    /// level that fits the RAM budget stay in RAM; the others go to the spill file, largest first being level 0.
    pub fn put(&self, levels: Vec<Vec<u8>>, keep_from: usize) -> StoredLevels {
        let inner = &self.inner;
        let mut slots = Vec::with_capacity(levels.len());
        for (l, bytes) in levels.into_iter().enumerate() {
            let len = bytes.len() as u64;
            let fits = inner.ram_used.load(Ordering::Relaxed).saturating_add(len) <= inner.ram_budget;
            if l >= keep_from || fits || bytes.is_empty() {
                inner.ram_used.fetch_add(len, Ordering::Relaxed);
                slots.push(Slot::Ram(bytes));
                continue;
            }
            match self.spill(&bytes) {
                Some(offset) => {
                    inner.spilled_live.fetch_add(len, Ordering::Relaxed);
                    slots.push(Slot::File { offset, len: bytes.len() });
                }
                None => {
                    inner.ram_used.fetch_add(len, Ordering::Relaxed);
                    slots.push(Slot::Ram(bytes));
                }
            }
        }
        StoredLevels { inner: self.inner.clone(), slots }
    }

    /// Appends `bytes` to the spill file (made on first use): its offset, or None (no file).
    fn spill(&self, bytes: &[u8]) -> Option<u64> {
        let inner = &self.inner;
        if inner.spill_failed.load(Ordering::Relaxed) {
            return None;
        }
        let mut guard = inner.spill.lock().ok()?;
        if guard.is_none() {
            match open_spill(inner.dir.as_ref()?) {
                Ok(s) => *guard = Some(s),
                Err(e) => {
                    eprintln!("[rostrum-rt] streamed levels stay in RAM: no spill file ({e})");
                    inner.spill_failed.store(true, Ordering::Relaxed);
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
                Some(at)
            }
            Err(e) => {
                // a full disk: this level and the next stay in RAM; what is written stays readable
                eprintln!("[rostrum-rt] streamed level spill failed ({e}); kept in RAM");
                inner.spill_failed.store(true, Ordering::Relaxed);
                None
            }
        }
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
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Whether level `l` is in the spill file (not RAM).
    pub fn spilled(&self, l: usize) -> bool {
        matches!(self.slots.get(l), Some(Slot::File { .. }))
    }

    /// Level `l`'s bytes: borrowed from RAM or read from the spill file. None = no such level or a failed read.
    pub fn level(&self, l: usize) -> Option<Cow<'_, [u8]>> {
        match self.slots.get(l)? {
            Slot::Ram(b) => Some(Cow::Borrowed(b.as_slice())),
            Slot::File { offset, len } => self.read(*offset, *len).map(Cow::Owned),
        }
    }

    /// Bytes `from..from + len` of level `l` (clamped to the level). None = no such level or a failed read.
    pub fn level_range(&self, l: usize, from: usize, len: usize) -> Option<Cow<'_, [u8]>> {
        match self.slots.get(l)? {
            Slot::Ram(b) => {
                let end = from.checked_add(len)?.min(b.len());
                Some(Cow::Borrowed(b.get(from.min(end)..end)?))
            }
            Slot::File { offset, len: total } => {
                let end = from.checked_add(len)?.min(*total);
                let from = from.min(end);
                self.read(offset + from as u64, end - from).map(Cow::Owned)
            }
        }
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
        let guard = self.inner.spill.lock().ok()?;
        let s = guard.as_ref()?;
        let mut out = vec![0u8; len];
        (&s.file).seek(SeekFrom::Start(offset)).ok()?;
        (&s.file).read_exact(&mut out).ok()?;
        Some(out)
    }
}

impl Drop for StoredLevels {
    fn drop(&mut self) {
        let mut ram = 0u64;
        let mut file = 0u64;
        for s in &self.slots {
            match s {
                Slot::Ram(b) => ram += b.len() as u64,
                Slot::File { len, .. } => file += *len as u64,
            }
        }
        self.inner.ram_used.fetch_sub(ram.min(self.inner.ram_used.load(Ordering::Relaxed)), Ordering::Relaxed);
        if file > 0 {
            let before = self.inner.spilled_live.fetch_sub(file, Ordering::Relaxed);
            if before <= file {
                // nothing in the file is live any more: give the disk space back
                self.inner.spilled_live.store(0, Ordering::Relaxed);
                if let Ok(mut g) = self.inner.spill.lock() {
                    if let Some(s) = g.as_mut() {
                        if s.file.set_len(0).is_ok() {
                            s.end = 0;
                        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("rostrum-rt-level-store-test-{tag}-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&d);
        d
    }

    fn chain(sides: &[usize], seed: u8) -> Vec<Vec<u8>> {
        sides
            .iter()
            .enumerate()
            .map(|(l, &n)| {
                (0..n).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed).wrapping_add(l as u8)).collect()
            })
            .collect()
    }

    #[test]
    fn over_budget_levels_spill_and_read_back_exactly() {
        let store = LevelStore::new(Some(tmp_dir("spill")), 1000);
        let levels = chain(&[4096, 1024, 256, 64, 16], 7);
        let want = levels.clone();
        let st = store.put(levels, 3);
        // 4096 and 1024 don't fit 1000 bytes; 256 does; the tail (3, 4) stays in RAM
        assert!(st.spilled(0) && st.spilled(1) && !st.spilled(2) && !st.spilled(3) && !st.spilled(4));
        assert_eq!(store.ram_used(), 256 + 64 + 16);
        assert_eq!(store.spilled(), 4096 + 1024);
        for (l, w) in want.iter().enumerate() {
            assert_eq!(st.level(l).unwrap().as_ref(), w.as_slice(), "level {l}");
        }
        assert_eq!(st.level_range(0, 100, 50).unwrap().as_ref(), &want[0][100..150]);
        assert_eq!(st.level_range(1, 1000, 500).unwrap().as_ref(), &want[1][1000..]);
        assert!(st.level(5).is_none());
        drop(st);
        assert_eq!((store.ram_used(), store.spilled()), (0, 0));
    }

    #[test]
    fn a_big_budget_keeps_everything_in_ram_and_no_dir_never_spills() {
        let store = LevelStore::new(Some(tmp_dir("ram")), u64::MAX);
        let st = store.put(chain(&[4096, 1024], 1), 1);
        assert!(!st.spilled(0) && !st.spilled(1));
        let none = LevelStore::new(None, 0);
        let want = chain(&[4096, 1024], 2);
        let st2 = none.put(want.clone(), 1);
        assert!(!st2.spilled(0));
        assert_eq!(st2.level(0).unwrap().as_ref(), want[0].as_slice());
        assert_eq!(none.ram_used(), 4096 + 1024);
    }

    #[test]
    fn many_textures_share_one_file_and_it_empties_when_they_go() {
        let dir = tmp_dir("share");
        let store = LevelStore::new(Some(dir.clone()), 0);
        let a_want = chain(&[2048, 512, 4], 3);
        let b_want = chain(&[8192, 2048, 4], 9);
        let a = store.put(a_want.clone(), 2);
        let b = store.put(b_want.clone(), 2);
        assert_eq!(store.spilled(), 2048 + 512 + 8192 + 2048);
        for l in 0..3 {
            assert_eq!(a.level(l).unwrap().as_ref(), a_want[l].as_slice());
            assert_eq!(b.level(l).unwrap().as_ref(), b_want[l].as_slice());
        }
        drop(a);
        assert_eq!(b.level(0).unwrap().as_ref(), b_want[0].as_slice());
        drop(b);
        assert_eq!(store.spilled(), 0);
        // emptied: the next texture starts the file over and still reads back right
        let c_want = chain(&[1024, 4], 5);
        let c = store.put(c_want.clone(), 1);
        assert_eq!(c.level(0).unwrap().as_ref(), c_want[0].as_slice());
        let path = store.inner.spill.lock().unwrap().as_ref().unwrap().path.clone();
        assert_eq!(std::fs::metadata(&path).unwrap().len(), 1024);
        drop(c);
        drop(store);
        assert!(!path.exists(), "the spill file goes with its store");
    }

    #[test]
    fn tile_rows_pack_the_same_bytes_as_the_whole_level() {
        // a 64 x 40 BC7 level (16 x 10 blocks of 16 bytes) and an RGBA8 one
        for (format, lw, lh) in [(TexFormat::Bc7, 64u32, 40u32), (TexFormat::Rgba8, 48, 30)] {
            let (bw, bh) = format.block_extent();
            let bytes = (lw.div_ceil(bw) * lh.div_ceil(bh) * format.block_bytes()) as usize;
            let level: Vec<u8> = (0..bytes).map(|i| (i * 7 % 251) as u8).collect();
            let store = LevelStore::new(Some(tmp_dir("tiles")), 0);
            let st = store.put(vec![level.clone(), vec![0u8; 16]], 1);
            assert!(st.spilled(0));
            for rect in [(0, 0, 16, 16), (16, 8, 32, 16), (lw - 16, lh - 8, 16, 8), (0, 0, lw, lh), (4, 12, 8, 4)] {
                let whole = pack_rect(format, lw, lh, &level, rect).unwrap();
                assert_eq!(st.packed_rect(format, 0, lw, lh, rect).unwrap(), whole, "{format:?} {rect:?}");
                let (from, len, _, _) = rect_rows(format, lw, lh, rect).unwrap();
                assert!(len < bytes || rect.3 == lh, "{rect:?} reads only its rows");
                assert!(from + len <= bytes);
            }
            assert!(rect_rows(format, lw, lh, (0, 0, lw + 4, 4)).is_none());
            assert!(rect_rows(format, lw, lh, (0, 0, 0, 4)).is_none());
        }
    }
}
