//! On-disk cache of finished texture mip chains (BC7 / BC6H blocks, or CPU-filtered RGBA8 / RGBA16F levels), so a
//! scene opened again skips mip filtering and block compression for every picture it has seen before.
//!
//! Where: `%USERPROFILE%\.rostrum\cache\3d\luna-textures\` (beside `luna-pipelines`, pipeline_cache.rs), or the
//! folder `ROSTRUM_RT_TEX_CACHE` names; `ROSTRUM_RT_TEX_CACHE=0` / `off` turns it off.
//! Size: at most `ROSTRUM_RT_TEX_CACHE_MB` megabytes (default 2048); past it the least recently used files go
//! (a hit refreshes a file's time) until the folder is under 90 % of the cap.
//! Key (file name): a 128-bit hash of the source pixel bytes + width, height, output Vulkan format, texture kind
//! (sRGB / normal map) and `ENCODER_VERSION`. Changed pixels, another kind or a new encoder look for another file,
//! so a stale entry is never read. The file repeats the key in its header and ends with a hash of its payload; a
//! file that doesn't match (truncated, corrupt, another version) is a miss.
//!
//! Stamp key (fast path, no pixels): the host (hydra renderPass.cpp) knows a picture by its file before decoding it.
//! [`TexStamp::key`] hashes the canonical absolute path, file size, last write time (the host's file-clock ticks,
//! only compared), the host decoder version, the upload flags and whether BC compression is allowed; a small
//! `<stamp key>.alias` file beside the chains names the [`TexKey`] that picture produced last time. A warm load is
//! then alias -> TexKey -> [`TexCache::load`]: no decode, no 64 MB pixel hash. A missing, corrupt or stale alias (other
//! encoder version, its chain evicted) is a miss and the host decodes as before.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Bump whenever the mip filter or a block encoder changes what it writes: every cached file becomes a miss.
/// v2: BC7 mode 6 keeps all-opaque (all-transparent) block alpha bit-exact 255 (0); v1 could decode 254.
/// v3: stores opacity-micromap coverage (`omm::Coverage`) with the mip chain for non-normal textures.
pub const ENCODER_VERSION: u32 = 3;
const MAGIC: &[u8; 4] = b"RTXC";
const FILE_VERSION: u32 = 2;
const EXT: &str = "rtx";
/// Files bigger than this are never read (no texture's mip chain comes near).
const MAX_FILE_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// What a cached file is looked up by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TexKey {
    pub content: u128,
    pub width: u32,
    pub height: u32,
    /// The output format's raw `vk::Format` value.
    pub format: i32,
    /// Texture kind bits: 1 = sRGB colour, 2 = normal map.
    pub kind: u32,
}

impl TexKey {
    pub fn new(pixels: &[u8], width: u32, height: u32, format: i32, kind: u32) -> Self {
        Self { content: content_hash128(pixels), width, height, format, kind }
    }

    /// The file name: every field of the key plus the encoder version, in hex.
    pub fn file_name(&self) -> String {
        format!(
            "{:032x}-{}x{}-{:x}-{:x}-v{}.{EXT}",
            self.content, self.width, self.height, self.format as u32, self.kind, ENCODER_VERSION
        )
    }
}

const ALIAS_MAGIC: &[u8; 4] = b"RTXA";
const ALIAS_VERSION: u32 = 1;
const ALIAS_EXT: &str = "alias";
/// magic + alias version + encoder version + stamp (16) + content (16) + width + height + format + kind + checksum (8)
const ALIAS_BYTES: usize = 4 + 4 + 4 + 16 + 16 + 4 + 4 + 4 + 4 + 8;

/// A picture file as the host knows it before decoding: what a stamp key is built from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TexStamp {
    /// Canonical absolute path (UTF-8). Separators are unified and, on Windows, ASCII case folded by [`Self::key`].
    pub path: String,
    /// File size in bytes.
    pub size: u64,
    /// Last write time in the host's file-clock ticks (opaque: only compared for equality).
    pub mtime: i64,
    /// The host's decoder version (how file bytes become the pixels it uploads): a new decoder misses every alias.
    pub host_version: u32,
    /// The upload flags as the host passes them (RT_TEX_SRGB / RT_TEX_NORMAL_MAP).
    pub flags: u32,
}

impl TexStamp {
    /// The 128-bit stamp key: every field plus `bc_allowed` (compression on and the device has BC) and
    /// `ENCODER_VERSION`, so the BC and non-BC chains of one file keep separate aliases.
    pub fn key(&self, bc_allowed: bool) -> u128 {
        let mut path = self.path.replace('\\', "/");
        if cfg!(windows) {
            path.make_ascii_lowercase();
        }
        let mut b = Vec::with_capacity(path.len() + 48);
        b.extend_from_slice(b"RTXS");
        b.extend_from_slice(&ENCODER_VERSION.to_le_bytes());
        b.extend_from_slice(&(path.len() as u64).to_le_bytes());
        b.extend_from_slice(path.as_bytes());
        b.extend_from_slice(&self.size.to_le_bytes());
        b.extend_from_slice(&self.mtime.to_le_bytes());
        b.extend_from_slice(&self.host_version.to_le_bytes());
        b.extend_from_slice(&self.flags.to_le_bytes());
        b.push(bc_allowed as u8);
        content_hash128(&b)
    }
}

fn alias_checksum(bytes: &[u8]) -> u64 {
    let (a, b) = chunk_hash(bytes);
    mix64(a ^ b.rotate_left(23) ^ 0xA11A_5A11_A5A1_1A5A)
}

/// The bytes of the alias file mapping `stamp` to `key`.
pub fn encode_alias(stamp: u128, key: &TexKey) -> Vec<u8> {
    let mut out = Vec::with_capacity(ALIAS_BYTES);
    out.extend_from_slice(ALIAS_MAGIC);
    out.extend_from_slice(&ALIAS_VERSION.to_le_bytes());
    out.extend_from_slice(&ENCODER_VERSION.to_le_bytes());
    out.extend_from_slice(&stamp.to_le_bytes());
    out.extend_from_slice(&key.content.to_le_bytes());
    out.extend_from_slice(&key.width.to_le_bytes());
    out.extend_from_slice(&key.height.to_le_bytes());
    out.extend_from_slice(&key.format.to_le_bytes());
    out.extend_from_slice(&key.kind.to_le_bytes());
    let sum = alias_checksum(&out);
    out.extend_from_slice(&sum.to_le_bytes());
    out
}

/// Reads an alias file back: the TexKey it names, or None unless the length, magic, versions, the repeated stamp
/// and the checksum all match.
pub fn decode_alias(stamp: u128, bytes: &[u8]) -> Option<TexKey> {
    if bytes.len() != ALIAS_BYTES {
        return None;
    }
    let body = &bytes[..ALIAS_BYTES - 8];
    let stored = u64::from_le_bytes(bytes[ALIAS_BYTES - 8..].try_into().ok()?);
    if stored != alias_checksum(body) {
        return None;
    }
    let mut r = Reader { bytes: body, at: 0 };
    if r.take(4)? != ALIAS_MAGIC || r.u32()? != ALIAS_VERSION || r.u32()? != ENCODER_VERSION {
        return None;
    }
    if u128::from_le_bytes(r.take(16)?.try_into().ok()?) != stamp {
        return None;
    }
    let content = u128::from_le_bytes(r.take(16)?.try_into().ok()?);
    let width = r.u32()?;
    let height = r.u32()?;
    let format = r.u32()? as i32;
    let kind = r.u32()?;
    if width == 0 || height == 0 {
        return None;
    }
    Some(TexKey { content, width, height, format, kind })
}

/// The alias file name of a stamp key.
pub fn alias_file_name(stamp: u128) -> String {
    format!("{stamp:032x}.{ALIAS_EXT}")
}

/// A finished mip chain: level 0 first, each tightly packed (texels or 4x4 blocks), plus optional encoded opacity
/// coverage (`omm::Coverage::encode`) for alpha-cut micromaps on warm cache loads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedLevels {
    pub levels: Vec<Vec<u8>>,
    pub coverage: Option<Vec<u8>>,
}

const SEED_A: u64 = 0x9E37_79B9_7F4A_7C15;
const SEED_B: u64 = 0xC2B2_AE3D_27D4_EB4F;
const CHUNK: usize = 1 << 20;

fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Two independent 64-bit lanes over one chunk, read as little-endian u64 words (the tail zero-padded, its length
/// mixed in).
fn chunk_hash(bytes: &[u8]) -> (u64, u64) {
    let mut a = SEED_A ^ bytes.len() as u64;
    let mut b = SEED_B.wrapping_add(bytes.len() as u64);
    let mut words = bytes.chunks_exact(8);
    for w in &mut words {
        let v = u64::from_le_bytes([w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]]);
        a = (a ^ v).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
        b = b.wrapping_add(v).wrapping_mul(SEED_A).rotate_left(31) ^ (b >> 17);
    }
    let rem = words.remainder();
    if !rem.is_empty() {
        let mut t = [0u8; 8];
        t[..rem.len()].copy_from_slice(rem);
        let v = u64::from_le_bytes(t);
        a = (a ^ v).wrapping_mul(0x0000_0100_0000_01B3).rotate_left(29);
        b = b.wrapping_add(v).wrapping_mul(SEED_A).rotate_left(31) ^ (b >> 17);
    }
    (mix64(a), mix64(b))
}

/// A 128-bit hash of `bytes`: fixed 1 MiB chunks hashed on up to 8 threads, then folded in order with the total
/// length (so the result doesn't depend on the thread count).
pub fn content_hash128(bytes: &[u8]) -> u128 {
    let chunks: Vec<&[u8]> = bytes.chunks(CHUNK).collect();
    let mut parts = vec![(0u64, 0u64); chunks.len()];
    let threads = worker_threads().min(chunks.len().max(1));
    if threads <= 1 {
        for (p, c) in parts.iter_mut().zip(&chunks) {
            *p = chunk_hash(c);
        }
    } else {
        let per = chunks.len().div_ceil(threads);
        std::thread::scope(|s| {
            for (out, inp) in parts.chunks_mut(per).zip(chunks.chunks(per)) {
                s.spawn(move || {
                    for (p, c) in out.iter_mut().zip(inp) {
                        *p = chunk_hash(c);
                    }
                });
            }
        });
    }
    let mut a = mix64(SEED_A ^ bytes.len() as u64);
    let mut b = mix64(SEED_B ^ (bytes.len() as u64).rotate_left(32));
    for (i, (pa, pb)) in parts.iter().enumerate() {
        a = mix64(a ^ pa.wrapping_add(i as u64));
        b = mix64(b.wrapping_add(*pb) ^ (i as u64).rotate_left(17));
    }
    ((a as u128) << 64) | b as u128
}

/// CPU threads for texture work: `available_parallelism`, at most 8 (leaves the rest of a laptop responsive).
pub fn worker_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(1, 8)
}

fn payload_hash(levels: &[Vec<u8>], coverage: Option<&[u8]>) -> u64 {
    let mut h = SEED_B;
    for l in levels {
        let (a, b) = chunk_hash(l);
        h = mix64(h ^ a ^ b.rotate_left(13) ^ l.len() as u64);
    }
    if let Some(cov) = coverage {
        let (a, b) = chunk_hash(cov);
        h = mix64(h ^ a.rotate_left(7) ^ b ^ cov.len() as u64);
    }
    h
}

/// The size in bytes of the cache file for `c` (what [`write_file`] writes).
pub fn encoded_len(c: &CachedLevels) -> u64 {
    let total: u64 = c.levels.iter().map(|l| l.len() as u64).sum();
    let cov = c.coverage.as_ref().map_or(0, |b| b.len() as u64);
    // magic, file + encoder versions, content (16), width, height, format, kind, level count, a length per level,
    // coverage length (4), the levels, coverage bytes, the payload hash
    4 + 4 + 4 + 16 + 4 + 4 + 4 + 4 + 4 + 8 * c.levels.len() as u64 + 4 + total + cov + 8
}

/// Writes the cache file for `key` holding `c` to `out` piece by piece (no copy of the levels).
pub fn write_file<W: Write>(key: &TexKey, c: &CachedLevels, out: &mut W) -> std::io::Result<()> {
    out.write_all(MAGIC)?;
    out.write_all(&FILE_VERSION.to_le_bytes())?;
    out.write_all(&ENCODER_VERSION.to_le_bytes())?;
    out.write_all(&key.content.to_le_bytes())?;
    out.write_all(&key.width.to_le_bytes())?;
    out.write_all(&key.height.to_le_bytes())?;
    out.write_all(&key.format.to_le_bytes())?;
    out.write_all(&key.kind.to_le_bytes())?;
    out.write_all(&(c.levels.len() as u32).to_le_bytes())?;
    for l in &c.levels {
        out.write_all(&(l.len() as u64).to_le_bytes())?;
    }
    let cov = c.coverage.as_deref().unwrap_or(&[]);
    out.write_all(&(cov.len() as u32).to_le_bytes())?;
    for l in &c.levels {
        out.write_all(l)?;
    }
    if !cov.is_empty() {
        out.write_all(cov)?;
    }
    out.write_all(&payload_hash(&c.levels, c.coverage.as_deref()).to_le_bytes())
}

/// The bytes of a cache file for `key` holding `c`.
pub fn encode_file(key: &TexKey, c: &CachedLevels) -> Vec<u8> {
    let mut out = Vec::with_capacity(encoded_len(c) as usize);
    let _ = write_file(key, c, &mut out); // writing to a Vec never fails
    out
}

/// Reads a cache file's bytes back: None unless magic, versions, the whole key and the payload hash all match.
pub fn decode_file(key: &TexKey, bytes: &[u8]) -> Option<CachedLevels> {
    let mut r = Reader { bytes, at: 0 };
    if r.take(4)? != MAGIC {
        return None;
    }
    if r.u32()? != FILE_VERSION || r.u32()? != ENCODER_VERSION {
        return None;
    }
    let content = u128::from_le_bytes(r.take(16)?.try_into().ok()?);
    let width = r.u32()?;
    let height = r.u32()?;
    let format = r.u32()? as i32;
    let kind = r.u32()?;
    if (TexKey { content, width, height, format, kind }) != *key {
        return None;
    }
    let count = r.u32()? as usize;
    if count == 0 || count > 32 {
        return None;
    }
    let mut lens = Vec::with_capacity(count);
    for _ in 0..count {
        lens.push(usize::try_from(r.u64()?).ok()?);
    }
    let cov_len = r.u32()? as usize;
    let mut levels = Vec::with_capacity(count);
    for n in lens {
        levels.push(r.take(n)?.to_vec());
    }
    let coverage = if cov_len > 0 { Some(r.take(cov_len)?.to_vec()) } else { None };
    let stored = r.u64()?;
    if r.at != bytes.len() || stored != payload_hash(&levels, coverage.as_deref()) {
        return None;
    }
    Some(CachedLevels { levels, coverage })
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.bytes.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

/// One cache folder with its size cap. `dir == None` = off (every load misses, stores do nothing).
pub struct TexCache {
    pub dir: Option<PathBuf>,
    pub cap_bytes: u64,
}

impl TexCache {
    pub fn at(dir: Option<PathBuf>, cap_bytes: u64) -> Self {
        Self { dir, cap_bytes }
    }

    /// The process-wide cache from the environment (see the module notes).
    pub fn global() -> &'static TexCache {
        static CACHE: OnceLock<TexCache> = OnceLock::new();
        CACHE.get_or_init(|| {
            let dir = match std::env::var_os("ROSTRUM_RT_TEX_CACHE") {
                Some(v) => {
                    let s = v.to_string_lossy().trim().to_ascii_lowercase();
                    if matches!(s.as_str(), "0" | "off" | "false" | "no") {
                        None
                    } else if s.is_empty() || matches!(s.as_str(), "1" | "on" | "true" | "yes") {
                        default_dir()
                    } else {
                        Some(PathBuf::from(v))
                    }
                }
                None => default_dir(),
            };
            let mb = std::env::var("ROSTRUM_RT_TEX_CACHE_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
            TexCache::at(dir, mb.unwrap_or(2048).max(16) * 1024 * 1024)
        })
    }

    pub fn enabled(&self) -> bool {
        self.dir.is_some()
    }

    fn path_of(&self, key: &TexKey) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(key.file_name()))
    }

    /// The cached chain for `key`, or None (off, no file, or a file that doesn't check out). A hit refreshes the
    /// file's time so the size cap drops it last.
    pub fn load(&self, key: &TexKey) -> Option<CachedLevels> {
        let p = self.path_of(key)?;
        let meta = std::fs::metadata(&p).ok()?;
        if meta.len() > MAX_FILE_BYTES {
            return None;
        }
        let bytes = std::fs::read(&p).ok()?;
        let got = decode_file(key, &bytes);
        if got.is_some() {
            if let Ok(f) = std::fs::File::options().write(true).open(&p) {
                let _ = f.set_modified(std::time::SystemTime::now());
            }
        }
        got
    }

    /// Writes `c` under `key` (a temporary file renamed into place, so a reader never sees half a file), then
    /// trims the folder to the size cap.
    pub fn store(&self, key: &TexKey, c: &CachedLevels) -> Result<(), String> {
        let Some(dir) = self.dir.as_ref() else { return Ok(()) };
        let Some(path) = self.path_of(key) else { return Ok(()) };
        std::fs::create_dir_all(dir).map_err(|e| format!("tex cache {}: {e}", dir.display()))?;
        if encoded_len(c) > self.cap_bytes.min(MAX_FILE_BYTES) {
            return Ok(());
        }
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = dir.join(format!("{}.{}-{seq}.tmp", key.file_name(), std::process::id()));
        let write = || -> std::io::Result<()> {
            // streamed: a dome entry is ~200 MB at 4K, never copied whole into one buffer first
            let mut f = std::io::BufWriter::with_capacity(1 << 20, std::fs::File::create(&tmp)?);
            write_file(key, c, &mut f)?;
            let f = f.into_inner().map_err(|e| e.into_error())?;
            f.sync_all().ok();
            drop(f);
            std::fs::rename(&tmp, &path)
        };
        if let Err(e) = write() {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("tex cache {}: {e}", path.display()));
        }
        trim_to_cap(dir, self.cap_bytes);
        Ok(())
    }

    /// `store` on a background thread (the render doesn't wait for the disk). Errors are logged once per call.
    pub fn store_in_background(&'static self, key: TexKey, c: CachedLevels) {
        self.store_with_alias_in_background(key, Some(c), None);
    }

    /// On a background thread: `store` of `c` under `key` (when given), then the alias `stamp` -> `key` (when given;
    /// written after the chain, so an alias never names a chain still being written). Errors are logged.
    pub fn store_with_alias_in_background(&'static self, key: TexKey, c: Option<CachedLevels>, stamp: Option<u128>) {
        if !self.enabled() || (c.is_none() && stamp.is_none()) {
            return;
        }
        let spawned = std::thread::Builder::new().name("rt-tex-cache".into()).spawn(move || {
            if let Some(c) = c {
                if let Err(e) = self.store(&key, &c) {
                    eprintln!("[rostrum-rt] {e}");
                    return;
                }
            }
            if let Some(s) = stamp {
                if let Err(e) = self.store_alias(s, &key) {
                    eprintln!("[rostrum-rt] {e}");
                }
            }
        });
        if let Err(e) = spawned {
            eprintln!("[rostrum-rt] tex cache: no writer thread: {e}");
        }
    }

    fn alias_path(&self, stamp: u128) -> Option<PathBuf> {
        self.dir.as_ref().map(|d| d.join(alias_file_name(stamp)))
    }

    /// Writes the alias `stamp` -> `key` (temporary file renamed into place). Off: does nothing.
    pub fn store_alias(&self, stamp: u128, key: &TexKey) -> Result<(), String> {
        let Some(dir) = self.dir.as_ref() else { return Ok(()) };
        let Some(path) = self.alias_path(stamp) else { return Ok(()) };
        std::fs::create_dir_all(dir).map_err(|e| format!("tex cache {}: {e}", dir.display()))?;
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = dir.join(format!("{}.{}-{seq}.tmp", alias_file_name(stamp), std::process::id()));
        let bytes = encode_alias(stamp, key);
        let write = || -> std::io::Result<()> {
            std::fs::write(&tmp, &bytes)?;
            std::fs::rename(&tmp, &path)
        };
        if let Err(e) = write() {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!("tex cache {}: {e}", path.display()));
        }
        Ok(())
    }

    /// The TexKey the alias of `stamp` names, without reading its chain: None when off, no alias, or a corrupt /
    /// stale alias (which is removed).
    pub fn alias_key(&self, stamp: u128) -> Option<TexKey> {
        let p = self.alias_path(stamp)?;
        let meta = std::fs::metadata(&p).ok()?;
        if meta.len() != ALIAS_BYTES as u64 {
            let _ = std::fs::remove_file(&p);
            return None;
        }
        let bytes = std::fs::read(&p).ok()?;
        let key = decode_alias(stamp, &bytes);
        if key.is_none() {
            let _ = std::fs::remove_file(&p);
        }
        key
    }

    /// Whether `stamp` has an alias whose chain file is present (no chain read: a cheap probe; the chain may still
    /// fail its checks at load). The TexKey when so.
    pub fn probe_stamp(&self, stamp: u128) -> Option<TexKey> {
        let key = self.alias_key(stamp)?;
        let chain = self.path_of(&key)?;
        std::fs::metadata(&chain).ok().filter(|m| m.is_file())?;
        Some(key)
    }

    /// Fast path: the alias of `stamp` -> its TexKey -> [`Self::load`]. None (a miss) when off, no alias, a corrupt
    /// alias, or a chain that is gone or doesn't check out; such an alias is removed. A hit refreshes the alias's time
    /// too, so the size cap keeps it as long as its chain.
    pub fn load_by_stamp(&self, stamp: u128) -> Option<(TexKey, CachedLevels)> {
        let key = self.alias_key(stamp)?;
        let alias = self.alias_path(stamp)?;
        match self.load(&key) {
            Some(c) => {
                if let Ok(f) = std::fs::File::options().write(true).open(&alias) {
                    let _ = f.set_modified(std::time::SystemTime::now());
                }
                Some((key, c))
            }
            None => {
                let _ = std::fs::remove_file(&alias);
                None
            }
        }
    }
}

fn default_dir() -> Option<PathBuf> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    Some(PathBuf::from(home).join(".rostrum").join("cache").join("3d").join("luna-textures"))
}

/// Which files to drop so the folder fits: `files` = (name, bytes, age key: larger = more recent), oldest first
/// until the total is at most 90 % of `cap` (nothing when already under `cap`).
pub fn eviction_plan(files: &[(String, u64, u128)], cap: u64) -> Vec<String> {
    let total: u64 = files.iter().map(|f| f.1).sum();
    if total <= cap {
        return Vec::new();
    }
    let target = cap / 10 * 9;
    let mut order: Vec<&(String, u64, u128)> = files.iter().collect();
    order.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
    let mut left = total;
    let mut out = Vec::new();
    for f in order {
        if left <= target {
            break;
        }
        left -= f.1;
        out.push(f.0.clone());
    }
    out
}

/// Drops the least recently used chains (and aliases: they count toward the cap like any file and age the same way;
/// an alias whose chain went is a miss, removed at its next lookup) until the folder fits.
fn trim_to_cap(dir: &Path, cap: u64) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut files = Vec::new();
    let (chain_ext, alias_ext) = (format!(".{EXT}"), format!(".{ALIAS_EXT}"));
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.ends_with(&chain_ext) && !name.ends_with(&alias_ext) {
            continue;
        }
        let Ok(m) = e.metadata() else { continue };
        let age = m
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        files.push((name, m.len(), age));
    }
    for name in eviction_plan(&files, cap) {
        let _ = std::fs::remove_file(dir.join(name));
    }
}

// --- Luna rank 16: one host chain per multi-device upload ---
//
// lib.rs each_device sends one texture upload to every XPU device in turn, on this thread, with the very same host
// pixels. Without sharing, each device would filter (and BC-encode, or read from disk and decode) the same mip chain
// again: N devices = N times the CPU work and N disk reads. Inside a [`FanoutScope`] the first device's finished
// chain is kept, keyed by the source buffer and the output it was built for, and the other devices take a copy.
// The scope lives for one each_device call only: the host buffer cannot change inside it, so its address and
// length name its pixels; nothing is kept afterwards.

/// The chain a fan-out upload built: the source buffer (address, length) and the output it was built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanoutKey {
    pub src_addr: usize,
    pub src_len: usize,
    pub width: u32,
    pub height: u32,
    pub format: i32,
    pub kind: u32,
}

thread_local! {
    /// (open scopes, chains built inside them).
    static FANOUT: std::cell::RefCell<(u32, Vec<(FanoutKey, Vec<Vec<u8>>)>)> =
        const { std::cell::RefCell::new((0, Vec::new())) };
}

/// While alive (and made `active`), mip chains built on this thread are shared by key ([`fanout_get`] /
/// [`fanout_put`]). Scopes nest; the chains go when the outermost one ends.
pub struct FanoutScope {
    active: bool,
}

impl FanoutScope {
    pub fn new(active: bool) -> Self {
        if active {
            FANOUT.with(|f| f.borrow_mut().0 += 1);
        }
        Self { active }
    }
}

impl Drop for FanoutScope {
    fn drop(&mut self) {
        if self.active {
            FANOUT.with(|f| {
                let mut f = f.borrow_mut();
                f.0 = f.0.saturating_sub(1);
                if f.0 == 0 {
                    f.1 = Vec::new();
                }
            });
        }
    }
}

/// The chain an earlier device built for `key` in the open scope (None outside a scope, or not built yet).
pub fn fanout_get(key: &FanoutKey) -> Option<Vec<Vec<u8>>> {
    FANOUT.with(|f| {
        let f = f.borrow();
        if f.0 == 0 {
            return None;
        }
        f.1.iter().find(|(k, _)| k == key).map(|(_, levels)| levels.clone())
    })
}

/// Keeps `levels` for the other devices of the open scope (nothing outside a scope).
pub fn fanout_put(key: FanoutKey, levels: &[Vec<u8>]) {
    FANOUT.with(|f| {
        let mut f = f.borrow_mut();
        if f.0 > 0 && !f.1.iter().any(|(k, _)| *k == key) {
            f.1.push((key, levels.to_vec()));
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fanout_shares_only_inside_a_scope() {
        let key = FanoutKey { src_addr: 0x1000, src_len: 64, width: 4, height: 4, format: 37, kind: 1 };
        fanout_put(key, &[vec![1u8; 64]]);
        assert_eq!(fanout_get(&key), None);
        {
            let _outer = FanoutScope::new(true);
            {
                let _inner = FanoutScope::new(true);
                fanout_put(key, &[vec![2u8; 64]]);
                fanout_put(key, &[vec![3u8; 64]]);
            }
            let _off = FanoutScope::new(false);
            assert_eq!(fanout_get(&key), Some(vec![vec![2u8; 64]]));
            assert_eq!(fanout_get(&FanoutKey { kind: 2, ..key }), None);
        }
        assert_eq!(fanout_get(&key), None);
    }

    fn scratch(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("rostrum-rt-tex-cache-test-{tag}-{}", std::process::id()))
    }

    fn sample() -> CachedLevels {
        CachedLevels { levels: vec![(0..64u8).collect(), vec![7u8; 16], vec![1u8; 16]], coverage: Some(vec![3u8; 12]) }
    }

    #[test]
    fn hash_is_stable_and_sees_every_byte() {
        let mut px = vec![0u8; 3 * CHUNK + 13];
        for (i, b) in px.iter_mut().enumerate() {
            *b = (i * 31 % 251) as u8;
        }
        let h = content_hash128(&px);
        assert_eq!(h, content_hash128(&px));
        let mut changed = px.clone();
        *changed.last_mut().unwrap() ^= 1;
        assert_ne!(h, content_hash128(&changed));
        changed = px.clone();
        changed[CHUNK + 5] ^= 0x80;
        assert_ne!(h, content_hash128(&changed));
        // a trailing zero is not the same picture
        changed = px.clone();
        changed.push(0);
        assert_ne!(h, content_hash128(&changed));
        assert_ne!(content_hash128(&[]), content_hash128(&[0]));
    }

    #[test]
    fn file_round_trips_and_rejects_mismatches() {
        let key = TexKey::new(b"pixels", 64, 64, 146, 1);
        let c = sample();
        let bytes = encode_file(&key, &c);
        assert_eq!(bytes.len() as u64, encoded_len(&c));
        assert_eq!(decode_file(&key, &bytes), Some(c.clone()));
        // another key, a truncated or a flipped file: misses
        let other = TexKey { kind: 2, ..key };
        assert_eq!(decode_file(&other, &bytes), None);
        assert_eq!(decode_file(&key, &bytes[..bytes.len() - 1]), None);
        let mut bad = bytes.clone();
        let mid = bad.len() - 20;
        bad[mid] ^= 0xFF;
        assert_eq!(decode_file(&key, &bad), None);
        let mut longer = bytes.clone();
        longer.push(0);
        assert_eq!(decode_file(&key, &longer), None);
    }

    #[test]
    fn store_load_round_trip_and_changed_content_misses() {
        let dir = scratch("rt");
        let cache = TexCache::at(Some(dir.clone()), 64 * 1024 * 1024);
        let px = vec![42u8; 256 * 256 * 4];
        let key = TexKey::new(&px, 256, 256, 146, 1);
        assert_eq!(cache.load(&key), None);
        cache.store(&key, &sample()).unwrap();
        assert_eq!(cache.load(&key), Some(sample()));
        // one texel changed: another key, a miss
        let mut px2 = px.clone();
        px2[1000] = 43;
        let key2 = TexKey::new(&px2, 256, 256, 146, 1);
        assert_ne!(key, key2);
        assert_eq!(cache.load(&key2), None);
        // same pixels, other kind / format: a miss too
        assert_eq!(cache.load(&TexKey { kind: 0, ..key }), None);
        assert_eq!(cache.load(&TexKey { format: 145, ..key }), None);
        // off: never hits, never writes
        let off = TexCache::at(None, 1 << 20);
        assert_eq!(off.load(&key), None);
        off.store(&key, &sample()).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn stamp() -> TexStamp {
        TexStamp {
            path: "C:/scenes/wood/albedo.png".to_string(),
            size: 4_194_304,
            mtime: 133_790_000_000_000_000,
            host_version: 1,
            flags: 1,
        }
    }

    #[test]
    fn stamp_key_sees_every_field() {
        let s = stamp();
        let k = s.key(true);
        assert_eq!(k, stamp().key(true));
        assert_ne!(k, s.key(false), "BC allowed or not: separate aliases");
        assert_ne!(k, TexStamp { mtime: s.mtime + 1, ..s.clone() }.key(true), "touched file: another stamp");
        assert_ne!(k, TexStamp { size: s.size + 1, ..s.clone() }.key(true), "resized file: another stamp");
        assert_ne!(k, TexStamp { flags: 0, ..s.clone() }.key(true));
        assert_ne!(k, TexStamp { host_version: 2, ..s.clone() }.key(true));
        assert_ne!(k, TexStamp { path: "C:/scenes/wood/albedo2.png".into(), ..s.clone() }.key(true));
        // separators never make another stamp
        assert_eq!(k, TexStamp { path: "C:\\scenes\\wood\\albedo.png".into(), ..s.clone() }.key(true));
        if cfg!(windows) {
            assert_eq!(k, TexStamp { path: "c:/Scenes/WOOD/albedo.PNG".into(), ..s.clone() }.key(true));
        }
    }

    #[test]
    fn alias_bytes_round_trip_and_reject_mismatches() {
        let key = TexKey::new(b"pixels", 512, 256, 146, 1);
        let st = stamp().key(true);
        let bytes = encode_alias(st, &key);
        assert_eq!(bytes.len(), ALIAS_BYTES);
        assert_eq!(decode_alias(st, &bytes), Some(key));
        // another stamp (a renamed alias file), truncated, longer or flipped bytes: misses
        assert_eq!(decode_alias(st ^ 1, &bytes), None);
        assert_eq!(decode_alias(st, &bytes[..bytes.len() - 1]), None);
        let mut longer = bytes.clone();
        longer.push(0);
        assert_eq!(decode_alias(st, &longer), None);
        for i in [0usize, 9, 30, 50, ALIAS_BYTES - 1] {
            let mut bad = bytes.clone();
            bad[i] ^= 0x10;
            assert_eq!(decode_alias(st, &bad), None, "byte {i} flipped");
        }
    }

    #[test]
    fn alias_store_load_round_trip() {
        let dir = scratch("alias");
        let cache = TexCache::at(Some(dir.clone()), 64 * 1024 * 1024);
        let key = TexKey::new(&vec![9u8; 256 * 256 * 4], 256, 256, 146, 1);
        let st = stamp().key(true);
        assert_eq!(cache.load_by_stamp(st), None, "cold: a miss");
        cache.store(&key, &sample()).unwrap();
        assert_eq!(cache.load_by_stamp(st), None, "chain but no alias: a miss");
        cache.store_alias(st, &key).unwrap();
        assert_eq!(cache.probe_stamp(st), Some(key));
        assert_eq!(cache.load_by_stamp(st), Some((key, sample())));
        // the touched file's stamp has no alias
        let touched = TexStamp { mtime: stamp().mtime + 10, ..stamp() }.key(true);
        assert_eq!(cache.load_by_stamp(touched), None);
        assert_eq!(cache.probe_stamp(touched), None);
        // off: never hits, never writes
        let off = TexCache::at(None, 1 << 20);
        off.store_alias(st, &key).unwrap();
        assert_eq!(off.load_by_stamp(st), None);
        assert_eq!(off.probe_stamp(st), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_or_dangling_alias_is_a_miss_and_goes() {
        let dir = scratch("alias-bad");
        let cache = TexCache::at(Some(dir.clone()), 64 * 1024 * 1024);
        let key = TexKey::new(&vec![5u8; 256 * 256 * 4], 256, 256, 146, 1);
        let st = stamp().key(false);
        cache.store(&key, &sample()).unwrap();
        cache.store_alias(st, &key).unwrap();
        let alias = dir.join(alias_file_name(st));
        // a flipped byte: a miss, and the alias is removed
        let mut bytes = std::fs::read(&alias).unwrap();
        bytes[40] ^= 0xFF;
        std::fs::write(&alias, &bytes).unwrap();
        assert_eq!(cache.load_by_stamp(st), None);
        assert!(!alias.exists(), "a corrupt alias is removed");
        // a short alias: a miss
        std::fs::write(&alias, b"RTXA").unwrap();
        assert_eq!(cache.load_by_stamp(st), None);
        // an alias naming a chain that was evicted: a miss (probe too), and the alias goes at the lookup
        let gone = TexKey { content: key.content ^ 7, ..key };
        cache.store_alias(st, &gone).unwrap();
        assert_eq!(cache.probe_stamp(st), None);
        assert_eq!(cache.load_by_stamp(st), None);
        assert!(!alias.exists(), "a dangling alias is removed");
        // the chain itself is untouched by alias trouble
        assert_eq!(cache.load(&key), Some(sample()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn eviction_drops_oldest_down_to_ninety_percent() {
        let files = vec![("new".to_string(), 40, 30), ("old".to_string(), 40, 10), ("mid".to_string(), 40, 20)];
        assert!(eviction_plan(&files, 120).is_empty());
        assert_eq!(eviction_plan(&files, 100), vec!["old".to_string()]);
        assert_eq!(eviction_plan(&files, 60), vec!["old".to_string(), "mid".to_string()]);
    }
}
