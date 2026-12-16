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
use std::path::PathBuf;

use crate::vk_ctx::VkContext;

const HEADER_BYTES: usize = 32; // VkPipelineCacheHeaderVersionOne
const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;

pub struct PersistentPipelineCache {
    pub path: Option<PathBuf>,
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

impl PersistentPipelineCache {
    /// Create `ctx.pipeline_cache`, seeded from disk when a file for this exact GPU/driver/shader set exists.
    /// Never fails: any problem just means an empty in-memory cache (pipelines compile as before).
    pub fn open(ctx: &mut VkContext, shader_hash: u64) -> Self {
        let disabled = std::env::var_os("ROSTRUM_RT_NO_PIPELINE_CACHE").map_or(false, |v| v != "0");
        let props = unsafe { ctx.instance.get_physical_device_properties(ctx.physical_device) };
        let uuid_hex: String = props.pipeline_cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
        let path = if disabled {
            None
        } else {
            cache_dir().map(|d| {
                d.join(format!(
                    "{:04x}-{:04x}-{:08x}-{}-{:016x}.bin",
                    props.vendor_id, props.device_id, props.driver_version, uuid_hex, shader_hash
                ))
            })
        };

        let mut initial: Vec<u8> = Vec::new();
        if let Some(p) = path.as_ref() {
            if let Ok(meta) = std::fs::metadata(p) {
                if meta.len() <= MAX_FILE_BYTES {
                    if let Ok(bytes) = std::fs::read(p) {
                        if Self::header_matches(&bytes, &props) {
                            initial = bytes;
                        } else {
                            eprintln!("[rostrum-rt] pipeline cache: {} does not match this GPU/driver, ignored", p.display());
                        }
                    }
                }
            }
        }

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
        if loaded_len > 0 {
            eprintln!("[rostrum-rt] pipeline cache: loaded {} KB", loaded_len / 1024);
        }
        Self { path, loaded_len }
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
    /// Older files for another GPU/driver/shader key in the same folder are removed.
    pub fn save(&mut self, ctx: &VkContext) {
        let Some(path) = self.path.as_ref() else { return };
        if ctx.pipeline_cache == vk::PipelineCache::null() {
            return;
        }
        let data = match unsafe { ctx.device.get_pipeline_cache_data(ctx.pipeline_cache) } {
            Ok(d) => d,
            Err(e) => {
                eprintln!("[rostrum-rt] pipeline cache: read failed: {e}");
                return;
            }
        };
        if data.len() <= HEADER_BYTES || data.len() == self.loaded_len {
            return;
        }
        let Some(dir) = path.parent() else { return };
        if std::fs::create_dir_all(dir).is_err() {
            return;
        }
        let tmp = path.with_extension("tmp");
        if std::fs::write(&tmp, &data).is_err() || std::fs::rename(&tmp, path).is_err() {
            let _ = std::fs::remove_file(&tmp);
            return;
        }
        self.loaded_len = data.len();
        // Only this folder's own cache files (other keys = another driver / shader build) are pruned.
        if let Ok(rd) = std::fs::read_dir(dir) {
            for e in rd.flatten() {
                let p = e.path();
                if p != *path && p.extension().map_or(false, |x| x == "bin" || x == "tmp") {
                    let _ = std::fs::remove_file(p);
                }
            }
        }
    }
}
