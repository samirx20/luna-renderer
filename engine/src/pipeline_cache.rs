//! Persistent `VkPipelineCache` on disk, so Luna's compute pipelines (24 of them) are created from the
//! driver's cached binaries on every start after the first, instead of being compiled from SPIR-V.
//!
//! Where: `%USERPROFILE%\.rostrum\cache\3d\luna-pipelines\` (the 3D app's cache folder, same root as
//! `apps/3d/core/src/studio.cpp: cache_dir()`).
//! Key (file name): GPU vendor id, device id, driver version and the driver's pipelineCacheUUID, then a hash of what is
//! compiled: a kernel's own SPIR-V and what it is laid out by for a kernel's file (`KernelFiles`), every embedded shader for
//! the one file of all the small pipelines. A different GPU, driver or shader looks for a different file, so a stale cache is
//! never even opened, and an update that leaves a kernel as it was leaves its file (they shared one hash of all the shaders:
//! each update compiled every kernel again, minutes of it). Files no build has used for `UNUSED_KEPT` are deleted when a new
//! one is written. The Vulkan cache header is also checked before the data is handed to the driver.
//! `ROSTRUM_RT_NO_PIPELINE_CACHE=1` turns it off.

use ash::vk;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use crate::kernel_helper::{os, Helper};
use crate::vk_ctx::VkContext;

const HEADER_BYTES: usize = 32; // VkPipelineCacheHeaderVersionOne
const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// How long a kernel's file outlives the last build that used it: two builds on one computer (an installed one and a newer)
/// keep each other's.
const UNUSED_KEPT: Duration = Duration::from_secs(3 * 24 * 3600);

/// The hash of what a kernel of this name is compiled from (`code_hash`); None: there is no such kernel.
pub type CodeOf = Box<dyn Fn(&str) -> Option<u64> + Send + Sync>;

/// The kernels' file names: the card and driver, the kernel, its code.
#[derive(Clone)]
struct Names {
    card: String,
    code: Arc<(CodeOf, Mutex<HashMap<String, Option<String>>>)>,
}

impl Names {
    /// Without its ending.
    fn of(&self, kernel: &str) -> Option<String> {
        let mut known = self.code.1.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(name) = known.get(kernel) {
            return name.clone();
        }
        let name = (self.code.0)(kernel).map(|code| format!("{}-k-{kernel}-{code:016x}", self.card));
        known.insert(kernel.to_string(), name.clone());
        name
    }
}

/// The kernels on disk, one file each, so a kernel compiled once is never compiled again on this GPU and driver until its
/// own code changes, wherever the window or the program that compiled it was stopped (kernel_bank.rs's workers).
#[derive(Clone)]
pub struct KernelFiles {
    dir: Option<PathBuf>,
    names: Names,
    /// compiles them in a program of its own (kernel_helper.rs)
    helper: Option<Helper>,
}

impl KernelFiles {
    fn path(&self, kernel: &str) -> Option<PathBuf> {
        Some(self.dir.as_ref()?.join(self.names.of(kernel)? + ".bin"))
    }

    /// Whether anything is kept on disk at all (`ROSTRUM_RT_NO_PIPELINE_CACHE`: nothing).
    pub fn keeps(&self) -> bool {
        self.dir.is_some()
    }

    pub fn has(&self, kernel: &str) -> bool {
        self.path(kernel).is_some_and(|p| p.exists())
    }

    /// `kernel` is on disk now: it was, or the helper compiled it there. False: it is to be compiled in this process.
    pub fn aside(&self, kernel: &str) -> Result<bool, String> {
        match &self.helper {
            _ if self.has(kernel) => Ok(true),
            Some(h) if self.keeps() => Ok(h.make(kernel)? && self.has(kernel)),
            _ => Ok(false),
        }
    }

    /// As `aside`, for one nobody waits for: true too when another window's helper is at it.
    pub fn aside_ahead(&self, kernel: &str) -> Result<bool, String> {
        if self.keeps() && self.helper.as_ref().is_some_and(|h| h.left_to_another()) {
            return Ok(true);
        }
        self.aside(kernel)
    }

    /// The bank wants `kernels` ahead: the helper finishes them even if this program ends first.
    pub fn later(&self, kernels: &[String]) {
        if let Some(h) = self.helper.as_ref().filter(|_| self.keeps()) {
            h.later(kernels.iter().filter(|k| !self.has(k)).cloned());
        }
    }

    /// A picture asked for `kernels`: finished even if it, or this program, ends first.
    pub fn wanted(&self, kernels: &[String]) {
        if let Some(h) = self.helper.as_ref().filter(|_| self.keeps()) {
            h.wanted(kernels.iter().filter(|k| !self.has(k)).cloned());
        }
    }

    pub fn helper(&self) -> Option<&Helper> {
        self.helper.as_ref()
    }

    /// Calls `make` with a driver cache holding what the disk has of `kernel`, and writes the cache back when `make`
    /// compiled something new into it. (The file's name carries the GPU, the driver and the code; a file the driver can't
    /// read counts as none.) One not on disk is compiled by one program at a time: another that wants it waits, and reads it.
    pub fn with_cache<T>(&self, device: &ash::Device, kernel: &str, make: impl FnOnce(vk::PipelineCache) -> Result<T, String>) -> Result<T, String> {
        match self.names.of(kernel) {
            Some(name) if self.keeps() && !self.has(kernel) => {
                os::alone(&format!("Local\\rostrum-luna-{name}"), || self.through(device, kernel, make))
            }
            _ => self.through(device, kernel, make),
        }
    }

    fn through<T>(&self, device: &ash::Device, kernel: &str, make: impl FnOnce(vk::PipelineCache) -> Result<T, String>) -> Result<T, String> {
        let path = self.path(kernel);
        path.iter().for_each(|p| used(p));
        let had = path.as_ref().and_then(|p| std::fs::read(p).ok()).filter(|b| b.len() > HEADER_BYTES).unwrap_or_default();
        let empty = vk::PipelineCacheCreateInfo::default();
        let cache = unsafe { device.create_pipeline_cache(&empty.initial_data(&had), None) }
            .or_else(|_| unsafe { device.create_pipeline_cache(&empty, None) })
            .unwrap_or(vk::PipelineCache::null());
        let made = make(cache);
        if cache != vk::PipelineCache::null() {
            if let (Ok(_), Some(p)) = (&made, path.as_ref()) {
                match unsafe { device.get_pipeline_cache_data(cache) } {
                    Ok(now) if now.len() > HEADER_BYTES && now != had => {
                        if now.len() > had.len() && !had.is_empty() {
                            eprintln!("[rostrum-rt] kernel '{kernel}' was on disk and compiled again: made otherwise under the same name?");
                        }
                        write_atomic(p, &now);
                    }
                    _ => {}
                }
            }
            unsafe { device.destroy_pipeline_cache(cache, None) };
        }
        made
    }
}

pub struct PersistentPipelineCache {
    pub path: Option<PathBuf>,
    pub dir: Option<PathBuf>,
    pub key_prefix: String,
    pub shader_hash: u64,
    /// Size of the data the cache started with (0 = new); saved again only when the driver's data changed.
    loaded_len: usize,
    names: Names,
    /// The one program that compiles this renderer's kernels.
    helper: Helper,
}

fn fnv1a64(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= *b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
}

/// The hash of a kernel's code: its SPIR-V, each stage's, and `laid`, what else its pipeline is made by.
pub fn code_hash(laid: u64, spvs: &[&[u8]]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    fnv1a64(&mut h, &laid.to_le_bytes());
    for s in spvs {
        fnv1a64(&mut h, &(s.len() as u64).to_le_bytes());
        fnv1a64(&mut h, s);
    }
    h
}

/// Hash of the shader set (every embedded SPIR-V blob) + engine version: part of the cache file's key.
pub fn shader_set_hash(spvs: &[&[u8]]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    fnv1a64(&mut h, env!("CARGO_PKG_VERSION").as_bytes());
    for s in spvs {
        fnv1a64(&mut h, &(s.len() as u64).to_le_bytes());
        fnv1a64(&mut h, s);
    }
    h
}

fn cache_dir() -> Option<PathBuf> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    Some(PathBuf::from(home).join(".rostrum").join("cache").join("3d").join("luna-pipelines"))
}

/// The file at `path` is in use by this build (its date is what `save` goes by), said at most once a day.
fn used(path: &Path) {
    let old = |t: SystemTime| t.elapsed().is_ok_and(|d| d > Duration::from_secs(24 * 3600));
    if std::fs::metadata(path).and_then(|m| m.modified()).is_ok_and(old) {
        let _ = std::fs::File::options().write(true).open(path).and_then(|f| f.set_modified(SystemTime::now()));
    }
}

fn write_atomic(path: &Path, data: &[u8]) -> bool {
    let Some(dir) = path.parent() else { return false };
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    if std::fs::write(&tmp, data).is_err() || std::fs::rename(&tmp, path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        return false;
    }
    true
}

impl PersistentPipelineCache {
    /// Create `ctx.pipeline_cache` (every pipeline but the path tracer's kernels), seeded from its file for this exact
    /// GPU/driver/shader set. Never fails: any problem just means an empty in-memory cache. `code`: the kernels'.
    pub fn open(ctx: &mut VkContext, shader_hash: u64, code: CodeOf) -> Self {
        let disabled = std::env::var_os("ROSTRUM_RT_NO_PIPELINE_CACHE").map_or(false, |v| v != "0");
        let props = unsafe { ctx.instance.get_physical_device_properties(ctx.physical_device) };
        let uuid_hex: String = props.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
        let card = format!("{:04x}-{:04x}-{:08x}-{uuid_hex}", props.vendor_id, props.device_id, props.driver_version);
        let key_prefix = format!("{card}-{shader_hash:016x}");
        let dir = if disabled { None } else { cache_dir() };
        let path = dir.as_ref().map(|d| d.join(format!("{key_prefix}.bin")));

        let read_valid = |p: &Path| -> Vec<u8> {
            let Ok(meta) = std::fs::metadata(p) else { return Vec::new() };
            if meta.len() > MAX_FILE_BYTES {
                return Vec::new();
            }
            let Ok(bytes) = std::fs::read(p) else { return Vec::new() };
            if Self::header_matches(&bytes, &props) {
                bytes
            } else {
                eprintln!("[rostrum-rt] pipeline cache: {} does not match this GPU/driver, ignored", p.display());
                Vec::new()
            }
        };

        let initial = path.as_ref().map_or_else(Vec::new, |p| read_valid(p));
        let mut ci = vk::PipelineCacheCreateInfo::default();
        if !initial.is_empty() {
            ci = ci.initial_data(&initial);
        }
        let cache = unsafe { ctx.device.create_pipeline_cache(&ci, None) }
            .or_else(|_| unsafe { ctx.device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) });
        let loaded_len = match cache {
            Ok(c) => {
                ctx.pipeline_cache = c;
                initial.len()
            }
            Err(e) => {
                eprintln!("[rostrum-rt] pipeline cache unavailable: {e}");
                0
            }
        };

        if initial.len() > 0 {
            eprintln!("[rostrum-rt] pipeline cache: loaded {} KB", initial.len() / 1024);
        }
        let helper = Helper::new(ctx.device_uuid, &key_prefix);
        path.iter().for_each(|p| used(p));
        let names = Names { card, code: Arc::new((code, Mutex::default())) };
        Self { path, dir, key_prefix, shader_hash, loaded_len, names, helper }
    }

    /// The kernels' own files, beside this one.
    pub fn kernel_files(&self) -> KernelFiles {
        KernelFiles { dir: self.dir.clone(), names: self.names.clone(), helper: Some(self.helper.clone()) }
    }

    fn header_matches(bytes: &[u8], props: &vk::PhysicalDeviceProperties) -> bool {
        if bytes.len() < HEADER_BYTES {
            return false;
        }
        let rd = |o: usize| u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
        let header_len = rd(0) as usize;
        let version = rd(4);
        header_len >= HEADER_BYTES
            && header_len <= bytes.len()
            && version == vk::PipelineCacheHeaderVersion::ONE.as_raw() as u32
            && rd(8) == props.vendor_id
            && rd(12) == props.device_id
            && bytes[16..32] == props.pipeline_cache_uuid[..]
    }

    /// Write the driver's cache data to disk (atomically: temp file + rename) when it changed since load.
    /// Files in the same folder that no build has used for `UNUSED_KEPT` are removed.
    pub fn save(&mut self, ctx: &VkContext) {
        let Some(path) = self.path.as_ref() else { return };
        if ctx.pipeline_cache == vk::PipelineCache::null() {
            return;
        }
        let data = {
            let _g = ctx.pipeline_cache_lock.lock().unwrap_or_else(|e| e.into_inner());
            match unsafe { ctx.device.get_pipeline_cache_data(ctx.pipeline_cache) } {
                Ok(d) => d,
                Err(e) => {
                    eprintln!("[rostrum-rt] pipeline cache: read failed: {e}");
                    return;
                }
            }
        };
        if data.len() <= HEADER_BYTES || data.len() == self.loaded_len {
            return;
        }
        let Some(dir) = path.parent() else { return };
        if !write_atomic(path, &data) {
            return;
        }
        self.loaded_len = data.len();
        // (this build's kernels stay however long ago a picture last needed them)
        let ours = |p: &Path| -> bool {
            let stem = p.file_stem().and_then(|n| n.to_str()).unwrap_or("");
            let kernel = stem.strip_prefix(&self.names.card).and_then(|n| n.strip_prefix("-k-")).and_then(|n| n.rsplit_once('-'));
            p == path || kernel.is_some_and(|(k, _)| self.names.of(k).as_deref() == Some(stem))
        };
        let unused = |p: &Path| {
            let since = std::fs::metadata(p).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
            since.is_some_and(|d| d > UNUSED_KEPT)
        };
        for p in std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()) {
            let a_cache = p.extension().and_then(|x| x.to_str()).is_some_and(|x| x == "bin" || x.starts_with("tmp"));
            if a_cache && unused(&p) && !ours(&p) {
                let _ = std::fs::remove_file(p);
            }
        }
    }
}
