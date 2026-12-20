//! Persistent `VkPipelineCache` on disk, so Luna's compute pipelines (24 of them) are created from the
//! driver's cached binaries on every start after the first, instead of being compiled from SPIR-V.
//!
//! Where: `%USERPROFILE%\.rostrum\cache\3d\luna-pipelines\` (the 3D app's cache folder, same root as
//! `apps/3d/core/src/studio.cpp: cache_dir()`).
//! Key (file name): GPU vendor id, device id, driver version, the driver's pipelineCacheUUID, and a hash of
//! every embedded SPIR-V shader + the engine's crate version. A different GPU, driver or shader build looks
//! for a different file, so a stale cache is never even opened; files with other keys are deleted when a
//! new one is written. The Vulkan cache header is also checked before the data is handed to the driver.
//! `ROSTRUM_RT_NO_PIPELINE_CACHE=1` turns it off.

use ash::vk;
use std::path::{Path, PathBuf};

use crate::vk_ctx::VkContext;

const HEADER_BYTES: usize = 32; // VkPipelineCacheHeaderVersionOne
const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// Pipeline families cached separately on disk so background prewarm compiles and saves one family at a time
/// without ever blocking a look or invalidating already-warm families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShaderFamily {
    Raster,
    CorePath,
    ExtBsdf,
    SssHair,
    AovMedia,
}

impl ShaderFamily {
    pub const ALL: [ShaderFamily; 5] = [
        ShaderFamily::Raster,
        ShaderFamily::CorePath,
        ShaderFamily::ExtBsdf,
        ShaderFamily::SssHair,
        ShaderFamily::AovMedia,
    ];

    pub const COMPUTE_FAMILIES: [ShaderFamily; 4] = [
        ShaderFamily::CorePath,
        ShaderFamily::ExtBsdf,
        ShaderFamily::SssHair,
        ShaderFamily::AovMedia,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            ShaderFamily::Raster => "raster",
            ShaderFamily::CorePath => "core_path",
            ShaderFamily::ExtBsdf => "ext_bsdf",
            ShaderFamily::SssHair => "sss_hair",
            ShaderFamily::AovMedia => "aov_media",
        }
    }
}

/// Deterministic filename for a per-family pipeline cache file under `dir`.
pub fn family_cache_path(dir: &Path, key_prefix: &str, family: ShaderFamily) -> PathBuf {
    dir.join(format!("{key_prefix}-{}.bin", family.as_str()))
}

pub struct PersistentPipelineCache {
    pub path: Option<PathBuf>,
    pub dir: Option<PathBuf>,
    pub key_prefix: String,
    pub shader_hash: u64,
    /// Size of the data the cache started with (0 = new); saved again only when the driver's data changed.
    loaded_len: usize,
}

fn fnv1a64(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= *b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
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
    /// Create `ctx.pipeline_cache`, seeded from the monolithic disk cache AND any per-family caches for this
    /// exact GPU/driver/shader set. Never fails: any problem just means an empty in-memory cache.
    pub fn open(ctx: &mut VkContext, shader_hash: u64) -> Self {
        let disabled = std::env::var_os("ROSTRUM_RT_NO_PIPELINE_CACHE").map_or(false, |v| v != "0");
        let props = unsafe { ctx.instance.get_physical_device_properties(ctx.physical_device) };
        let uuid_hex: String = props.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
        let key_prefix = format!(
            "{:04x}-{:04x}-{:08x}-{}-{:016x}",
            props.vendor_id, props.device_id, props.driver_version, uuid_hex, shader_hash
        );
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
        let mut loaded_len = match cache {
            Ok(c) => {
                ctx.pipeline_cache = c;
                initial.len()
            }
            Err(e) => {
                eprintln!("[rostrum-rt] pipeline cache unavailable: {e}");
                0
            }
        };

        // Merge any per-family caches compiled earlier (by background prewarm) into ctx.pipeline_cache.
        if ctx.pipeline_cache != vk::PipelineCache::null() {
            if let Some(d) = dir.as_ref() {
                let mut merged_kb = 0usize;
                for fam in ShaderFamily::ALL {
                    let fp = family_cache_path(d, &key_prefix, fam);
                    let bytes = read_valid(&fp);
                    if bytes.is_empty() {
                        continue;
                    }
                    let fci = vk::PipelineCacheCreateInfo::default().initial_data(&bytes);
                    if let Ok(fc) = unsafe { ctx.device.create_pipeline_cache(&fci, None) } {
                        let _g = ctx.pipeline_cache_lock.lock().unwrap_or_else(|e| e.into_inner());
                        let _ = unsafe { ctx.device.merge_pipeline_caches(ctx.pipeline_cache, &[fc]) };
                        unsafe { ctx.device.destroy_pipeline_cache(fc, None) };
                        merged_kb += bytes.len() / 1024;
                        loaded_len += bytes.len();
                    }
                }
                if merged_kb > 0 {
                    eprintln!("[rostrum-rt] pipeline cache: merged {merged_kb} KB of per-family caches");
                }
            }
        }
        if initial.len() > 0 {
            eprintln!("[rostrum-rt] pipeline cache: loaded {} KB", initial.len() / 1024);
        }
        Self { path, dir, key_prefix, shader_hash, loaded_len }
    }

    pub fn family_cached(&self, family: ShaderFamily) -> bool {
        let Some(d) = self.dir.as_ref() else { return true };
        family_cache_path(d, &self.key_prefix, family).exists()
    }

    /// Saves a private per-family `VkPipelineCache` atomically to disk (never pruning sibling family files).
    pub fn save_family_raw(device: &ash::Device, dir: &Path, key_prefix: &str, family: ShaderFamily, cache: vk::PipelineCache) -> bool {
        if cache == vk::PipelineCache::null() {
            return false;
        }
        let Ok(data) = (unsafe { device.get_pipeline_cache_data(cache) }) else {
            return false;
        };
        if data.len() <= HEADER_BYTES {
            return false;
        }
        let path = family_cache_path(dir, key_prefix, family);
        write_atomic(&path, &data)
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
    /// Older files for another GPU/driver/shader key in the same folder are removed (preserving current family files).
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
        // Only files for another GPU/driver/shader build are pruned (keep current monolithic + per-family caches).
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name.starts_with(&self.key_prefix) {
                    continue;
                }
                if p != *path && p.extension().map_or(false, |x| x == "bin" || x == "tmp") {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn family_cache_paths_are_distinct_and_share_prefix() {
        let dir = Path::new("/cache/luna-pipelines");
        let prefix = "10de-2504-00000001-deadbeef-0123456789abcdef";
        let mut names = std::collections::HashSet::new();
        for fam in ShaderFamily::ALL {
            let p = family_cache_path(dir, prefix, fam);
            let s = p.file_name().unwrap().to_str().unwrap().to_string();
            assert!(s.starts_with(prefix));
            assert!(s.ends_with(".bin"));
            assert!(names.insert(s));
        }
        assert_eq!(names.len(), ShaderFamily::ALL.len());
    }

    #[test]
    fn write_atomic_round_trips_bytes() {
        let dir = std::env::temp_dir().join(format!("rostrum-pc-test-{}", std::process::id()));
        let p = family_cache_path(&dir, "pref", ShaderFamily::CorePath);
        assert!(write_atomic(&p, b"pipeline-cache-payload"));
        assert_eq!(std::fs::read(&p).unwrap(), b"pipeline-cache-payload");
        // Note: per team rules we do not delete temp dir artifacts during checks.
    }
}
