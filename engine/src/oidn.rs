//! Dynamic loader for Rostrum's bundled Intel Open Image Denoise 2.x
//! (`OpenImageDenoise.dll` / `libOpenImageDenoise.so.2` / `libOpenImageDenoise.2.dylib`).
//!
//! Device selection (Luna v3 M5-A §2): OIDN 2 physical devices are probed and the one that IS the
//! active Vulkan GPU (same UUID, else same LUID) wins, in vendor order CUDA (NVIDIA) -> HIP (AMD) ->
//! SYCL (Intel Arc) -> Metal (Apple). With no match, the best GPU by the same order is used; CPU is
//! the last fallback. `ROSTRUM_RT_OIDN_DEVICE=cpu|cuda|hip|sycl|metal` forces one backend.
//!
//! Zero-copy (M5-A §2): Vulkan-exported memory is imported as an OIDN shared buffer through
//! [`ExternalMemHandle`]: `OPAQUE_WIN32` on Windows (`oidnNewSharedBufferFromWin32Handle`) and
//! `OPAQUE_FD` on Linux/BSD (`oidnNewSharedBufferFromFD`), gated by the device's own
//! `externalMemoryTypes`.
//!
//! Shared-guide AOV denoising (M4 §4): [`OidnDenoiser::prefilter_guides`] runs the OIDN 2 `RT`
//! filter on albedo and normal alone (the documented "prefilter auxiliary images" recipe), then
//! [`OidnDenoiser::denoise_aov_batch`] denoises every active light group (`lg0..lg7`, `lgRest`) and
//! the `diffuse` / `glossy` passes with `cleanAux = true` against those same prefiltered guides, so
//! the denoised passes still sum to the denoised beauty and relight without noise mismatch.
//! Standard: OIDN's own docs + Cycles/Karma per-pass denoising do exactly this; we do the same.
//!
//! Units: images are linear f32, interleaved, row-major, `width * height` pixels, 3 (RGB) or 4
//! (RGBA, alpha untouched) floats per pixel. `max_mem_mb` is OIDN's `maxMemoryMB` filter scratch in
//! MiB, at least [`OIDN_MAX_MEM_MB_MIN`] (128, the floor of `vram_budget::OidnPlan::max_mem_mb`); no fixed
//! ceiling: the VRAM plan's figure is what OIDN gets.

use libloading::{Library, Symbol};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::PathBuf;

type OidnDevice = *mut c_void;
type OidnBuffer = *mut c_void;
type OidnFilter = *mut c_void;

const OIDN_DEVICE_TYPE_DEFAULT: c_int = 0;
const OIDN_DEVICE_TYPE_CPU: c_int = 1;
const OIDN_DEVICE_TYPE_SYCL: c_int = 2;
const OIDN_DEVICE_TYPE_CUDA: c_int = 3;
const OIDN_DEVICE_TYPE_HIP: c_int = 4;
const OIDN_DEVICE_TYPE_METAL: c_int = 5;
const OIDN_FORMAT_FLOAT3: c_int = 3;
const OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD: c_int = 1 << 0;
const OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32: c_int = 1 << 2;
const OIDN_QUALITY_BALANCED: c_int = 5;
const OIDN_QUALITY_HIGH: c_int = 6;

/// Smallest `maxMemoryMB` Rostrum hands OIDN (MiB). Matches `vram_budget::OIDN_MAX_MEM_MB_FLOOR`.
pub const OIDN_MAX_MEM_MB_MIN: i32 = crate::vram_budget::OIDN_MAX_MEM_MB_FLOOR as i32;
/// `maxMemoryMB` of the host-staged filters when the caller gives none (OIDN's own default is larger;
/// 512 MiB keeps the 4 GB laptop GPUs safe and is what the host path always used).
pub const OIDN_HOST_DEFAULT_MEM_MB: i32 = 512;

/// Raise a requested OIDN `maxMemoryMB` to at least 128 MiB. No ceiling: the VRAM plan sized it.
pub fn clamp_max_mem_mb(mb: i32) -> i32 {
    mb.max(OIDN_MAX_MEM_MB_MIN)
}

/// `maxMemoryMB` for a VRAM plan: `None` when the plan has OIDN off, else the plan's value clamped.
pub fn plan_max_mem_mb(plan: &crate::vram_budget::OidnPlan) -> Option<i32> {
    if plan.mode == crate::vram_budget::OidnMode::Off {
        return None;
    }
    Some(clamp_max_mem_mb(plan.max_mem_mb.min(i32::MAX as u32) as i32))
}

// ---------------------------------------------------------------------------------------------
// Backends and device selection (pure, testable without a GPU)
// ---------------------------------------------------------------------------------------------

/// OIDN device backend (`OIDNDeviceType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OidnBackend {
    /// `OIDN_DEVICE_TYPE_DEFAULT`: OIDN picked; only seen when the device's `type` can't be read.
    Default,
    Cpu,
    Sycl,
    Cuda,
    Hip,
    Metal,
}

/// GPU backends in the order they are preferred: NVIDIA, AMD, Intel, Apple.
pub const OIDN_GPU_PRIORITY: [OidnBackend; 4] =
    [OidnBackend::Cuda, OidnBackend::Hip, OidnBackend::Sycl, OidnBackend::Metal];

impl OidnBackend {
    pub fn from_device_type(t: c_int) -> Option<Self> {
        match t {
            OIDN_DEVICE_TYPE_DEFAULT => Some(Self::Default),
            OIDN_DEVICE_TYPE_CPU => Some(Self::Cpu),
            OIDN_DEVICE_TYPE_SYCL => Some(Self::Sycl),
            OIDN_DEVICE_TYPE_CUDA => Some(Self::Cuda),
            OIDN_DEVICE_TYPE_HIP => Some(Self::Hip),
            OIDN_DEVICE_TYPE_METAL => Some(Self::Metal),
            _ => None,
        }
    }

    pub fn device_type(self) -> c_int {
        match self {
            Self::Default => OIDN_DEVICE_TYPE_DEFAULT,
            Self::Cpu => OIDN_DEVICE_TYPE_CPU,
            Self::Sycl => OIDN_DEVICE_TYPE_SYCL,
            Self::Cuda => OIDN_DEVICE_TYPE_CUDA,
            Self::Hip => OIDN_DEVICE_TYPE_HIP,
            Self::Metal => OIDN_DEVICE_TYPE_METAL,
        }
    }

    /// Short backend name: "CUDA", "HIP", "SYCL", "Metal", "CPU", "Default".
    pub fn name(self) -> &'static str {
        match self {
            Self::Default => "Default",
            Self::Cpu => "CPU",
            Self::Sycl => "SYCL",
            Self::Cuda => "CUDA",
            Self::Hip => "HIP",
            Self::Metal => "Metal",
        }
    }

    /// The `device_kind` string the renderer logs and matches on ("OIDN-CUDA" etc.).
    pub fn kind_label(self) -> &'static str {
        match self {
            Self::Default => "OIDN-DEFAULT",
            Self::Cpu => "OIDN-CPU",
            Self::Sycl => "OIDN-SYCL",
            Self::Cuda => "OIDN-CUDA",
            Self::Hip => "OIDN-HIP",
            Self::Metal => "OIDN-METAL",
        }
    }

    pub fn is_gpu(self) -> bool {
        matches!(self, Self::Cuda | Self::Hip | Self::Sycl | Self::Metal)
    }

    /// Rank in [`OIDN_GPU_PRIORITY`] (0 = best); CPU and Default rank after every GPU.
    pub fn priority(self) -> usize {
        OIDN_GPU_PRIORITY.iter().position(|b| *b == self).unwrap_or(OIDN_GPU_PRIORITY.len())
    }

    /// External memory types a backend can import when the device can't be asked
    /// (`oidnGetDeviceInt(.., "externalMemoryTypes")` missing): CUDA/HIP/SYCL take the platform's
    /// opaque handle; Metal and CPU take none.
    pub fn assumed_external_mem_types(self) -> c_int {
        match self {
            Self::Cuda | Self::Hip | Self::Sycl => platform_external_mem_flag(),
            _ => 0,
        }
    }
}

/// Parse `ROSTRUM_RT_OIDN_DEVICE`: "cpu", "cuda", "hip", "sycl", "metal" (any case). Anything else
/// (empty, "auto", "gpu") means no override.
pub fn parse_backend_override(s: &str) -> Option<OidnBackend> {
    match s.trim().to_ascii_lowercase().as_str() {
        "cpu" => Some(OidnBackend::Cpu),
        "cuda" | "nvidia" => Some(OidnBackend::Cuda),
        "hip" | "amd" => Some(OidnBackend::Hip),
        "sycl" | "intel" => Some(OidnBackend::Sycl),
        "metal" | "apple" => Some(OidnBackend::Metal),
        _ => None,
    }
}

/// One OIDN 2 physical device as reported by `oidnGetPhysicalDevice*`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalDeviceInfo {
    /// Physical device id for `oidnNewDeviceByID`.
    pub id: i32,
    pub backend: OidnBackend,
    pub name: String,
    /// 16-byte device UUID (same value as Vulkan `VkPhysicalDeviceIDProperties::deviceUUID`).
    pub uuid: Option<[u8; 16]>,
    /// 8-byte Windows LUID (same value as Vulkan `deviceLUID` when `deviceLUIDValid`).
    pub luid: Option<[u8; 8]>,
}

impl PhysicalDeviceInfo {
    /// True when this device is the given Vulkan GPU: UUID equal, or (no UUID match possible) LUID equal.
    pub fn matches_vulkan(&self, vk_uuid: Option<&[u8; 16]>, vk_luid: Option<&[u8; 8]>) -> bool {
        if let (Some(a), Some(b)) = (self.uuid.as_ref(), vk_uuid) {
            if a == b {
                return true;
            }
        }
        if let (Some(a), Some(b)) = (self.luid.as_ref(), vk_luid) {
            // An all-zero LUID is "not valid" in Vulkan; never match on it.
            if a == b && a.iter().any(|x| *x != 0) {
                return true;
            }
        }
        false
    }
}

/// Pick the OIDN physical device to open. Returns an index into `devs`, or `None` when none fits
/// (the caller then falls back to `oidnNewDevice(type)` in priority order).
///
/// Order:
/// 1. `forced` backend, if given: only devices of that backend are considered (still Vulkan match first).
/// 2. A GPU that IS the Vulkan device (UUID, else LUID), best backend by [`OIDN_GPU_PRIORITY`]; this is
///    the only case where zero-copy sharing can work.
/// 3. Any GPU, best backend first, then lowest id (OIDN lists its fastest device first).
/// 4. The CPU device.
pub fn select_physical_device(
    devs: &[PhysicalDeviceInfo],
    vk_uuid: Option<&[u8; 16]>,
    vk_luid: Option<&[u8; 8]>,
    forced: Option<OidnBackend>,
) -> Option<usize> {
    fn best_by(
        devs: &[PhysicalDeviceInfo],
        forced: Option<OidnBackend>,
        pred: impl Fn(&PhysicalDeviceInfo) -> bool,
    ) -> Option<usize> {
        devs.iter()
            .enumerate()
            .filter(|(_, d)| forced.map_or(true, |f| d.backend == f) && pred(d))
            .min_by_key(|(_, d)| (d.backend.priority(), d.id))
            .map(|(i, _)| i)
    }
    if let Some(i) = best_by(devs, forced, |d| d.backend.is_gpu() && d.matches_vulkan(vk_uuid, vk_luid)) {
        return Some(i);
    }
    if let Some(i) = best_by(devs, forced, |d| d.backend.is_gpu()) {
        return Some(i);
    }
    best_by(devs, forced, |d| d.backend == OidnBackend::Cpu)
}

/// Backends to try with plain `oidnNewDevice(type)` when the physical-device API is missing or the
/// chosen device failed to commit: the forced one, or every GPU in priority order; CPU always last.
pub fn fallback_backend_order(forced: Option<OidnBackend>) -> Vec<OidnBackend> {
    let mut v = Vec::with_capacity(OIDN_GPU_PRIORITY.len() + 1);
    match forced {
        Some(f) if f != OidnBackend::Cpu => v.push(f),
        Some(_) => {}
        None => v.extend_from_slice(&OIDN_GPU_PRIORITY),
    }
    v.push(OidnBackend::Cpu);
    v
}

// ---------------------------------------------------------------------------------------------
// External memory handles (pure, testable without a GPU)
// ---------------------------------------------------------------------------------------------

/// The opaque external-memory flag this platform's Vulkan exports: `OPAQUE_WIN32` on Windows,
/// `OPAQUE_FD` elsewhere (`VK_KHR_external_memory_win32` / `VK_KHR_external_memory_fd`).
pub fn platform_external_mem_flag() -> c_int {
    if cfg!(windows) {
        OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32
    } else {
        OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD
    }
}

/// A Vulkan-exported memory handle to import as an OIDN shared buffer.
///
/// - `Win32(h)`: an NT handle from `vkGetMemoryWin32HandleKHR` (`OPAQUE_WIN32`). OIDN does not take
///   ownership; the renderer keeps and closes it.
/// - `Fd(fd)`: a POSIX fd from `vkGetMemoryFdKHR` (`OPAQUE_FD`). On a successful import the GPU
///   driver takes ownership of the fd (CUDA/HIP semantics): export a fresh fd per import and do not
///   close it afterwards. Call [`OidnDenoiser::release_shared_buf`] whenever the Vulkan buffer is
///   reallocated (fd numbers are reused by the OS, so the number alone can't detect that).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalMemHandle {
    Win32(isize),
    Fd(i32),
}

impl ExternalMemHandle {
    /// The `OIDNExternalMemoryTypeFlag` this handle is imported as.
    pub fn oidn_flag(self) -> c_int {
        match self {
            Self::Win32(_) => OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32,
            Self::Fd(_) => OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD,
        }
    }

    /// Non-null Win32 handle (0 and INVALID_HANDLE_VALUE = -1 are rejected), or fd >= 0.
    pub fn is_valid(self) -> bool {
        match self {
            Self::Win32(h) => h != 0 && h != -1,
            Self::Fd(fd) => fd >= 0,
        }
    }

    /// True when this handle kind can exist on the running platform.
    pub fn is_native_to_platform(self) -> bool {
        self.oidn_flag() == platform_external_mem_flag()
    }
}

/// True when a device whose `externalMemoryTypes` mask is `device_types` can import `handle`.
pub fn external_mem_supported(device_types: c_int, handle: ExternalMemHandle) -> bool {
    handle.is_valid() && (device_types & handle.oidn_flag()) != 0
}

// ---------------------------------------------------------------------------------------------
// Buffer layout helpers (pure)
// ---------------------------------------------------------------------------------------------

/// Floats per pixel of an interleaved image of `len` floats over `n` pixels: exactly 3 or 4.
pub fn image_channels(len: usize, n: usize, what: &str) -> Result<usize, String> {
    if n == 0 {
        return Err(format!("OIDN {what}: image is empty (0 pixels)"));
    }
    if len == n * 3 {
        Ok(3)
    } else if len == n * 4 {
        Ok(4)
    } else {
        Err(format!(
            "OIDN {what}: {len} floats does not match {n} pixels x 3 (RGB) = {} or x 4 (RGBA) = {}",
            n * 3,
            n * 4
        ))
    }
}

/// Validate a shared-guide AOV batch: both guides and every pass must be `width*height` x 3 or x 4
/// floats. Returns (albedo channels, normal channels, channels per pass).
pub fn validate_aov_batch(
    width: usize,
    height: usize,
    albedo_len: usize,
    normal_len: usize,
    pass_lens: &[usize],
) -> Result<(usize, usize, Vec<usize>), String> {
    let n = width.checked_mul(height).ok_or_else(|| "OIDN AOV batch: width x height overflows".to_string())?;
    let ac = image_channels(albedo_len, n, "prefiltered albedo")?;
    let nc = image_channels(normal_len, n, "prefiltered normal")?;
    let mut pcs = Vec::with_capacity(pass_lens.len());
    for (i, len) in pass_lens.iter().enumerate() {
        pcs.push(image_channels(*len, n, &format!("AOV pass {i}"))?);
    }
    Ok((ac, nc, pcs))
}

/// A pass is active when any RGB value is non-zero (unused light groups stay all zero and are skipped).
pub fn pass_is_active(buf: &[f32], channels: usize) -> bool {
    buf.chunks_exact(channels).any(|p| p[0] != 0.0 || p[1] != 0.0 || p[2] != 0.0)
}

fn pack_rgb3_from(src: &[f32], channels: usize, n: usize, dst: &mut [f32]) {
    for i in 0..n {
        dst[i * 3] = src[i * channels];
        dst[i * 3 + 1] = src[i * channels + 1];
        dst[i * 3 + 2] = src[i * channels + 2];
    }
}

fn unpack_rgb3_into(src3: &[f32], n: usize, dst: &mut [f32], channels: usize, clamp_negative: bool) {
    for i in 0..n {
        for c in 0..3 {
            let v = src3[i * 3 + c];
            dst[i * channels + c] = if clamp_negative { v.max(0.0) } else { v };
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Library loading
// ---------------------------------------------------------------------------------------------

/// File names of the OIDN 2 library on this platform, most specific first.
pub fn oidn_library_names() -> &'static [&'static str] {
    const WINDOWS: &[&str] = &["OpenImageDenoise.dll"];
    const MACOS: &[&str] = &["libOpenImageDenoise.2.dylib", "libOpenImageDenoise.dylib"];
    const LINUX: &[&str] = &["libOpenImageDenoise.so.2", "libOpenImageDenoise.so"];
    if cfg!(windows) {
        WINDOWS
    } else if cfg!(target_os = "macos") {
        MACOS
    } else {
        LINUX
    }
}

/// Folder inside a Rostrum 3D libs tree that holds the OIDN library (`runtime/bin` on Windows,
/// `runtime/lib` elsewhere).
fn oidn_runtime_subdir() -> &'static str {
    if cfg!(windows) {
        "runtime/bin"
    } else {
        "runtime/lib"
    }
}

fn load_oidn_library() -> Result<Library, String> {
    for name in oidn_library_names() {
        if let Ok(lib) = unsafe { Library::new(*name) } {
            return Ok(lib);
        }
    }
    let mut dirs = Vec::new();
    if let Ok(libs) = std::env::var("ROSTRUM3D_LIBS") {
        dirs.push(PathBuf::from(libs).join(oidn_runtime_subdir()));
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        dirs.push(PathBuf::from(home).join(".rostrum/libs/3d/current").join(oidn_runtime_subdir()));
    }
    for dir in &dirs {
        for name in oidn_library_names() {
            let cand = dir.join(name);
            if !cand.is_file() {
                continue;
            }
            if cfg!(windows) {
                // Sibling device DLLs (OpenImageDenoise_device_cuda.dll etc.) must be discoverable.
                let path = std::env::var_os("PATH").unwrap_or_default();
                let mut paths = vec![dir.clone()];
                paths.extend(std::env::split_paths(&path));
                if let Ok(joined) = std::env::join_paths(paths) {
                    std::env::set_var("PATH", joined);
                }
            }
            // On Linux/macOS OIDN finds its device modules next to its own library; no env change needed.
            if let Ok(lib) = unsafe { Library::new(&cand) } {
                return Ok(lib);
            }
        }
    }
    Err(format!(
        "{} not found on the library path or ~/.rostrum/libs/3d/current/{}",
        oidn_library_names()[0],
        oidn_runtime_subdir()
    ))
}

type FnNewDevice = unsafe extern "C" fn(c_int) -> OidnDevice;
type FnNewDeviceById = unsafe extern "C" fn(c_int) -> OidnDevice;
type FnCommitDevice = unsafe extern "C" fn(OidnDevice);
type FnGetNumPhysical = unsafe extern "C" fn() -> c_int;
type FnGetPhysicalInt = unsafe extern "C" fn(c_int, *const c_char) -> c_int;
type FnGetPhysicalBool = unsafe extern "C" fn(c_int, *const c_char) -> bool;
type FnGetPhysicalString = unsafe extern "C" fn(c_int, *const c_char) -> *const c_char;
type FnGetPhysicalData = unsafe extern "C" fn(c_int, *const c_char, *mut usize) -> *const c_void;
type FnGetDeviceInt = unsafe extern "C" fn(OidnDevice, *const c_char) -> c_int;
type FnGetDeviceError = unsafe extern "C" fn(OidnDevice, *mut *const c_char) -> c_int;
type FnNewSharedWin32 = unsafe extern "C" fn(OidnDevice, c_int, *mut c_void, *const c_void, usize) -> OidnBuffer;
type FnNewSharedFd = unsafe extern "C" fn(OidnDevice, c_int, c_int, usize) -> OidnBuffer;

/// Read every OIDN 2 physical device (empty when the library predates the physical-device API).
unsafe fn enumerate_physical_devices(lib: &Library) -> Vec<PhysicalDeviceInfo> {
    let Ok(num) = lib.get::<FnGetNumPhysical>(b"oidnGetNumPhysicalDevices\0").map(|s| *s) else {
        return Vec::new();
    };
    let Ok(get_int) = lib.get::<FnGetPhysicalInt>(b"oidnGetPhysicalDeviceInt\0").map(|s| *s) else {
        return Vec::new();
    };
    let get_bool = lib.get::<FnGetPhysicalBool>(b"oidnGetPhysicalDeviceBool\0").ok().map(|s| *s);
    let get_str = lib.get::<FnGetPhysicalString>(b"oidnGetPhysicalDeviceString\0").ok().map(|s| *s);
    let get_data = lib.get::<FnGetPhysicalData>(b"oidnGetPhysicalDeviceData\0").ok().map(|s| *s);
    let c_type = CString::new("type").unwrap();
    let c_name = CString::new("name").unwrap();
    let c_uuid_ok = CString::new("uuidSupported").unwrap();
    let c_uuid = CString::new("uuid").unwrap();
    let c_luid_ok = CString::new("luidSupported").unwrap();
    let c_luid = CString::new("luid").unwrap();

    let read_data = |id: c_int, ok: &CString, key: &CString, want: usize| -> Option<Vec<u8>> {
        let (Some(gb), Some(gd)) = (get_bool, get_data) else { return None };
        if !gb(id, ok.as_ptr()) {
            return None;
        }
        let mut size = 0usize;
        let p = gd(id, key.as_ptr(), &mut size);
        if p.is_null() || size < want {
            return None;
        }
        Some(std::slice::from_raw_parts(p as *const u8, want).to_vec())
    };

    let count = num().max(0);
    let mut out = Vec::with_capacity(count as usize);
    for id in 0..count {
        let Some(backend) = OidnBackend::from_device_type(get_int(id, c_type.as_ptr())) else { continue };
        let name = get_str
            .map(|gs| gs(id, c_name.as_ptr()))
            .filter(|p| !p.is_null())
            .map(|p| CStr::from_ptr(p).to_string_lossy().into_owned())
            .unwrap_or_default();
        let uuid = read_data(id, &c_uuid_ok, &c_uuid, 16).map(|v| {
            let mut a = [0u8; 16];
            a.copy_from_slice(&v);
            a
        });
        let luid = read_data(id, &c_luid_ok, &c_luid, 8).map(|v| {
            let mut a = [0u8; 8];
            a.copy_from_slice(&v);
            a
        });
        out.push(PhysicalDeviceInfo { id, backend, name, uuid, luid });
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Denoiser
// ---------------------------------------------------------------------------------------------

pub struct OidnDenoiser {
    _lib: Library,
    device: OidnDevice,
    filter: OidnFilter,
    spec_filter: OidnFilter,
    pub device_kind: String,
    backend: OidnBackend,
    /// `externalMemoryTypes` of the committed device (OIDN flag mask).
    ext_mem_types: c_int,
    /// Name of the OIDN physical device in use (empty when opened by type).
    pub device_name: String,
    fn_release_device: unsafe extern "C" fn(OidnDevice),
    fn_new_filter: unsafe extern "C" fn(OidnDevice, *const c_char) -> OidnFilter,
    fn_release_filter: unsafe extern "C" fn(OidnFilter),
    fn_new_buffer: unsafe extern "C" fn(OidnDevice, usize) -> OidnBuffer,
    fn_new_shared_win32: Option<FnNewSharedWin32>,
    fn_new_shared_fd: Option<FnNewSharedFd>,
    fn_release_buffer: unsafe extern "C" fn(OidnBuffer),
    fn_write_buffer: unsafe extern "C" fn(OidnBuffer, usize, usize, *const c_void),
    fn_read_buffer: unsafe extern "C" fn(OidnBuffer, usize, usize, *mut c_void),
    fn_set_filter_image: unsafe extern "C" fn(OidnFilter, *const c_char, OidnBuffer, c_int, usize, usize, usize, usize, usize),
    fn_set_filter_bool: unsafe extern "C" fn(OidnFilter, *const c_char, bool),
    fn_set_filter_int: Option<unsafe extern "C" fn(OidnFilter, *const c_char, c_int)>,
    fn_commit_filter: unsafe extern "C" fn(OidnFilter),
    fn_execute_filter: unsafe extern "C" fn(OidnFilter),
    fn_sync_device: Option<unsafe extern "C" fn(OidnDevice)>,
    fn_get_device_error: FnGetDeviceError,
    color_buf: OidnBuffer,
    albedo_buf: OidnBuffer,
    normal_buf: OidnBuffer,
    out_buf: OidnBuffer,
    buf_w: usize,
    buf_h: usize,
    scratch3: Vec<f32>,
    diff_out3: Vec<f32>,
    spec_out3: Vec<f32>,
    // Shared-guide AOV path (M4 §4): its own filters so the legacy host filters keep their settings.
    aov_filter: OidnFilter,
    pf_albedo_filter: OidnFilter,
    pf_normal_filter: OidnFilter,
    /// `color_buf` the AOV filters were bound to (rebind when `ensure_buffers` reallocates).
    aov_bound_buf: OidnBuffer,
    aov_bound_w: usize,
    aov_bound_h: usize,
    aov_mem_mb: Option<i32>,
    shared_buf: OidnBuffer,
    shared_handle: Option<ExternalMemHandle>,
    shared_total_bytes: usize,
    shared_w: usize,
    shared_h: usize,
    shared_plane_bytes: usize,
    shared_fast_quality: Option<bool>,
    shared_max_mem_mb: Option<i32>,
    shared_prefilter_aux: Option<bool>,
    shared_spec_committed: bool,
    shared_filter: OidnFilter,
    shared_spec_filter: OidnFilter,
    shared_albedo_filter: OidnFilter,
    shared_normal_filter: OidnFilter,
}

unsafe impl Send for OidnDenoiser {}

impl OidnDenoiser {
    /// Open the best OIDN device without knowing the Vulkan GPU (best GPU by vendor order, else CPU).
    pub fn new() -> Result<Self, String> {
        Self::new_for_vulkan_device(None, None)
    }

    /// Open the OIDN device that is the active Vulkan GPU (`VkPhysicalDeviceIDProperties::deviceUUID`,
    /// and `deviceLUID` when `deviceLUIDValid`), so zero-copy sharing works; see [`select_physical_device`].
    pub fn new_for_vulkan_device(vk_uuid: Option<[u8; 16]>, vk_luid: Option<[u8; 8]>) -> Result<Self, String> {
        let lib = load_oidn_library()?;
        let forced = std::env::var("ROSTRUM_RT_OIDN_DEVICE").ok().and_then(|s| parse_backend_override(&s));
        unsafe {
            let new_device: Symbol<FnNewDevice> =
                lib.get(b"oidnNewDevice\0").map_err(|e| format!("oidnNewDevice: {e}"))?;
            let new_device: FnNewDevice = *new_device;
            let new_device_by_id: Option<FnNewDeviceById> =
                lib.get::<FnNewDeviceById>(b"oidnNewDeviceByID\0").ok().map(|s| *s);
            let commit_device: FnCommitDevice =
                *lib.get(b"oidnCommitDevice\0").map_err(|e| format!("oidnCommitDevice: {e}"))?;
            let fn_get_device_int: Option<FnGetDeviceInt> =
                lib.get::<FnGetDeviceInt>(b"oidnGetDeviceInt\0").ok().map(|s| *s);
            let fn_new_filter: unsafe extern "C" fn(OidnDevice, *const c_char) -> OidnFilter =
                *lib.get(b"oidnNewFilter\0").map_err(|e| format!("oidnNewFilter: {e}"))?;
            let fn_release_device: unsafe extern "C" fn(OidnDevice) =
                *lib.get(b"oidnReleaseDevice\0").map_err(|e| format!("oidnReleaseDevice: {e}"))?;
            let fn_release_filter: unsafe extern "C" fn(OidnFilter) =
                *lib.get(b"oidnReleaseFilter\0").map_err(|e| format!("oidnReleaseFilter: {e}"))?;
            let fn_new_buffer: unsafe extern "C" fn(OidnDevice, usize) -> OidnBuffer =
                *lib.get(b"oidnNewBuffer\0").map_err(|e| format!("oidnNewBuffer: {e}"))?;
            let fn_new_shared_win32: Option<FnNewSharedWin32> =
                lib.get::<FnNewSharedWin32>(b"oidnNewSharedBufferFromWin32Handle\0").ok().map(|s| *s);
            #[cfg(unix)]
            let fn_new_shared_fd: Option<FnNewSharedFd> =
                lib.get::<FnNewSharedFd>(b"oidnNewSharedBufferFromFD\0").ok().map(|s| *s);
            #[cfg(not(unix))]
            let fn_new_shared_fd: Option<FnNewSharedFd> = None;
            let fn_release_buffer: unsafe extern "C" fn(OidnBuffer) =
                *lib.get(b"oidnReleaseBuffer\0").map_err(|e| format!("oidnReleaseBuffer: {e}"))?;
            let fn_write_buffer: unsafe extern "C" fn(OidnBuffer, usize, usize, *const c_void) =
                *lib.get(b"oidnWriteBuffer\0").map_err(|e| format!("oidnWriteBuffer: {e}"))?;
            let fn_read_buffer: unsafe extern "C" fn(OidnBuffer, usize, usize, *mut c_void) =
                *lib.get(b"oidnReadBuffer\0").map_err(|e| format!("oidnReadBuffer: {e}"))?;
            let fn_set_filter_image: unsafe extern "C" fn(OidnFilter, *const c_char, OidnBuffer, c_int, usize, usize, usize, usize, usize) =
                *lib.get(b"oidnSetFilterImage\0").map_err(|e| format!("oidnSetFilterImage: {e}"))?;
            let fn_set_filter_bool: unsafe extern "C" fn(OidnFilter, *const c_char, bool) =
                *lib.get(b"oidnSetFilterBool\0").map_err(|e| format!("oidnSetFilterBool: {e}"))?;
            let fn_set_filter_int = lib
                .get::<unsafe extern "C" fn(OidnFilter, *const c_char, c_int)>(b"oidnSetFilterInt\0")
                .ok()
                .map(|s| *s);
            let fn_commit_filter: unsafe extern "C" fn(OidnFilter) =
                *lib.get(b"oidnCommitFilter\0").map_err(|e| format!("oidnCommitFilter: {e}"))?;
            let fn_execute_filter: unsafe extern "C" fn(OidnFilter) =
                *lib.get(b"oidnExecuteFilter\0").map_err(|e| format!("oidnExecuteFilter: {e}"))?;
            let fn_sync_device = lib
                .get::<unsafe extern "C" fn(OidnDevice)>(b"oidnSyncDevice\0")
                .ok()
                .map(|s| *s);
            let fn_get_device_error: FnGetDeviceError =
                *lib.get(b"oidnGetDeviceError\0").map_err(|e| format!("oidnGetDeviceError: {e}"))?;

            // Commit a freshly created device; release it and return None if OIDN reports an error.
            let commit_ok = |dev: OidnDevice| -> Option<OidnDevice> {
                if dev.is_null() {
                    return None;
                }
                commit_device(dev);
                let mut err_msg: *const c_char = std::ptr::null();
                if fn_get_device_error(dev, &mut err_msg) != 0 {
                    fn_release_device(dev);
                    return None;
                }
                Some(dev)
            };

            // 1. OIDN 2 physical devices: the Vulkan GPU first, vendor order, CPU last.
            let mut opened: Option<(OidnDevice, OidnBackend, String)> = None;
            let phys = enumerate_physical_devices(&lib);
            if let Some(by_id) = new_device_by_id {
                if let Some(i) = select_physical_device(&phys, vk_uuid.as_ref(), vk_luid.as_ref(), forced) {
                    let d = &phys[i];
                    if let Some(dev) = commit_ok(by_id(d.id)) {
                        opened = Some((dev, d.backend, d.name.clone()));
                    }
                }
            }
            // 2. By type, same order (old libraries, or the chosen device failed to commit).
            if opened.is_none() {
                for b in fallback_backend_order(forced) {
                    if let Some(dev) = commit_ok(new_device(b.device_type())) {
                        opened = Some((dev, b, String::new()));
                        break;
                    }
                }
            }
            let Some((device, mut backend, device_name)) = opened else {
                return Err("OIDN failed to create any device (GPU and CPU)".into());
            };

            // The device's real type and the external memory it can import.
            let c_type = CString::new("type").unwrap();
            let c_ext = CString::new("externalMemoryTypes").unwrap();
            let mut ext_mem_types = backend.assumed_external_mem_types();
            if let Some(get_int) = fn_get_device_int {
                if let Some(b) = OidnBackend::from_device_type(get_int(device, c_type.as_ptr())) {
                    if b != OidnBackend::Default {
                        backend = b;
                    }
                }
                ext_mem_types = get_int(device, c_ext.as_ptr());
                let mut err_msg: *const c_char = std::ptr::null();
                if fn_get_device_error(device, &mut err_msg) != 0 {
                    // Parameter unknown to this OIDN build: fall back to the backend's known support.
                    ext_mem_types = backend.assumed_external_mem_types();
                }
            }

            let rt_name = CString::new("RT").unwrap();
            let hdr_name = CString::new("hdr").unwrap();
            let clean_aux = CString::new("cleanAux").unwrap();

            let shared_filter = fn_new_filter(device, rt_name.as_ptr());
            let shared_spec_filter = fn_new_filter(device, rt_name.as_ptr());
            let shared_albedo_filter = fn_new_filter(device, rt_name.as_ptr());
            let shared_normal_filter = fn_new_filter(device, rt_name.as_ptr());
            if !shared_filter.is_null() {
                fn_set_filter_bool(shared_filter, hdr_name.as_ptr(), true);
                fn_set_filter_bool(shared_filter, clean_aux.as_ptr(), false);
            }
            if !shared_spec_filter.is_null() {
                fn_set_filter_bool(shared_spec_filter, hdr_name.as_ptr(), true);
                fn_set_filter_bool(shared_spec_filter, clean_aux.as_ptr(), false);
            }

            Ok(Self {
                _lib: lib,
                device,
                filter: std::ptr::null_mut(),
                spec_filter: std::ptr::null_mut(),
                device_kind: backend.kind_label().to_string(),
                backend,
                ext_mem_types,
                device_name,
                fn_release_device,
                fn_new_filter,
                fn_release_filter,
                fn_new_buffer,
                fn_new_shared_win32,
                fn_new_shared_fd,
                fn_release_buffer,
                fn_write_buffer,
                fn_read_buffer,
                fn_set_filter_image,
                fn_set_filter_bool,
                fn_set_filter_int,
                fn_commit_filter,
                fn_execute_filter,
                fn_sync_device,
                fn_get_device_error,
                color_buf: std::ptr::null_mut(),
                albedo_buf: std::ptr::null_mut(),
                normal_buf: std::ptr::null_mut(),
                out_buf: std::ptr::null_mut(),
                buf_w: 0,
                buf_h: 0,
                scratch3: Vec::new(),
                diff_out3: Vec::new(),
                spec_out3: Vec::new(),
                aov_filter: std::ptr::null_mut(),
                pf_albedo_filter: std::ptr::null_mut(),
                pf_normal_filter: std::ptr::null_mut(),
                aov_bound_buf: std::ptr::null_mut(),
                aov_bound_w: 0,
                aov_bound_h: 0,
                aov_mem_mb: None,
                shared_buf: std::ptr::null_mut(),
                shared_handle: None,
                shared_total_bytes: 0,
                shared_w: 0,
                shared_h: 0,
                shared_plane_bytes: 0,
                shared_fast_quality: None,
                shared_max_mem_mb: None,
                shared_prefilter_aux: None,
                shared_spec_committed: false,
                shared_filter,
                shared_spec_filter,
                shared_albedo_filter,
                shared_normal_filter,
            })
        }
    }

    /// Backend of the open device: "CUDA", "HIP", "SYCL", "Metal", "CPU" (or "Default").
    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    pub fn backend(&self) -> OidnBackend {
        self.backend
    }

    /// True when the device can import this platform's Vulkan-exported memory (`OPAQUE_WIN32` on
    /// Windows, `OPAQUE_FD` elsewhere) and the matching import entry point is present: zero-copy works.
    pub fn supports_external_mem(&self) -> bool {
        let flag = platform_external_mem_flag();
        self.backend.is_gpu() && (self.ext_mem_types & flag) != 0 && self.has_import_fn(flag)
    }

    /// `externalMemoryTypes` mask of the open device (OIDN flag bits).
    pub fn external_mem_types(&self) -> c_int {
        self.ext_mem_types
    }

    fn has_import_fn(&self, flag: c_int) -> bool {
        if flag == OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32 {
            self.fn_new_shared_win32.is_some()
        } else if flag == OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD {
            self.fn_new_shared_fd.is_some()
        } else {
            false
        }
    }

    /// Import `handle` as an OIDN shared buffer of `bytes`. Null when the platform, device or
    /// library can't (caller falls back to the staged path).
    unsafe fn import_shared(&self, handle: ExternalMemHandle, bytes: usize) -> OidnBuffer {
        if !self.backend.is_gpu() || !external_mem_supported(self.ext_mem_types, handle) {
            return std::ptr::null_mut();
        }
        match handle {
            ExternalMemHandle::Win32(h) => match self.fn_new_shared_win32 {
                Some(f) => f(self.device, handle.oidn_flag(), h as *mut c_void, std::ptr::null(), bytes),
                None => std::ptr::null_mut(),
            },
            ExternalMemHandle::Fd(fd) => match self.fn_new_shared_fd {
                Some(f) => f(self.device, handle.oidn_flag(), fd, bytes),
                None => std::ptr::null_mut(),
            },
        }
    }

    pub fn release_shared_buf(&mut self) {
        unsafe {
            if !self.shared_buf.is_null() {
                (self.fn_release_buffer)(self.shared_buf);
                self.shared_buf = std::ptr::null_mut();
            }
        }
        self.shared_handle = None;
        self.shared_total_bytes = 0;
        self.shared_w = 0;
        self.shared_h = 0;
        self.shared_plane_bytes = 0;
        self.shared_prefilter_aux = None;
        self.shared_spec_committed = false;
    }

    fn set_filter_mem(&self, f: OidnFilter, mb: i32) {
        if let Some(set_int) = self.fn_set_filter_int {
            let c_mem = CString::new("maxMemoryMB").unwrap();
            unsafe { set_int(f, c_mem.as_ptr(), clamp_max_mem_mb(mb)) };
        }
    }

    fn ensure_host_filters(&mut self) -> Result<(), String> {
        if !self.filter.is_null() && !self.spec_filter.is_null() {
            return Ok(());
        }
        unsafe {
            let rt_name = CString::new("RT").unwrap();
            let hdr_name = CString::new("hdr").unwrap();
            let clean_aux = CString::new("cleanAux").unwrap();
            if self.filter.is_null() {
                let f = (self.fn_new_filter)(self.device, rt_name.as_ptr());
                if f.is_null() {
                    return Err("oidnNewFilter(\"RT\") failed".into());
                }
                (self.fn_set_filter_bool)(f, hdr_name.as_ptr(), true);
                (self.fn_set_filter_bool)(f, clean_aux.as_ptr(), true);
                self.set_filter_mem(f, OIDN_HOST_DEFAULT_MEM_MB);
                self.filter = f;
            }
            if self.spec_filter.is_null() {
                let sf = (self.fn_new_filter)(self.device, rt_name.as_ptr());
                if sf.is_null() {
                    return Err("oidnNewFilter(\"RT\") spec failed".into());
                }
                (self.fn_set_filter_bool)(sf, hdr_name.as_ptr(), true);
                (self.fn_set_filter_bool)(sf, clean_aux.as_ptr(), true);
                self.set_filter_mem(sf, OIDN_HOST_DEFAULT_MEM_MB);
                self.spec_filter = sf;
            }
        }
        Ok(())
    }

    fn ensure_buffers(&mut self, w: usize, h: usize) -> Result<(), String> {
        self.ensure_host_filters()?;
        if self.buf_w == w && self.buf_h == h && !self.color_buf.is_null() {
            return Ok(());
        }
        unsafe {
            if !self.color_buf.is_null() { (self.fn_release_buffer)(self.color_buf); }
            if !self.albedo_buf.is_null() { (self.fn_release_buffer)(self.albedo_buf); }
            if !self.normal_buf.is_null() { (self.fn_release_buffer)(self.normal_buf); }
            if !self.out_buf.is_null() { (self.fn_release_buffer)(self.out_buf); }

            let bytes = w * h * 3 * std::mem::size_of::<f32>();
            self.color_buf = (self.fn_new_buffer)(self.device, bytes);
            self.albedo_buf = (self.fn_new_buffer)(self.device, bytes);
            self.normal_buf = (self.fn_new_buffer)(self.device, bytes);
            self.out_buf = (self.fn_new_buffer)(self.device, bytes);
            if self.color_buf.is_null() || self.albedo_buf.is_null() || self.normal_buf.is_null() || self.out_buf.is_null() {
                self.buf_w = 0;
                self.buf_h = 0;
                self.check_device_error()?;
                return Err(format!("OIDN could not allocate {w}x{h} buffers"));
            }

            let c_color = CString::new("color").unwrap();
            let c_albedo = CString::new("albedo").unwrap();
            let c_normal = CString::new("normal").unwrap();
            let c_output = CString::new("output").unwrap();
            (self.fn_set_filter_image)(self.filter, c_color.as_ptr(), self.color_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_set_filter_image)(self.filter, c_albedo.as_ptr(), self.albedo_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_set_filter_image)(self.filter, c_normal.as_ptr(), self.normal_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_set_filter_image)(self.filter, c_output.as_ptr(), self.out_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_commit_filter)(self.filter);

            (self.fn_set_filter_image)(self.spec_filter, c_color.as_ptr(), self.color_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_set_filter_image)(self.spec_filter, c_albedo.as_ptr(), self.albedo_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_set_filter_image)(self.spec_filter, c_normal.as_ptr(), self.normal_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_set_filter_image)(self.spec_filter, c_output.as_ptr(), self.out_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_commit_filter)(self.spec_filter);
            self.buf_w = w;
            self.buf_h = h;
        }
        Ok(())
    }

    /// Create (once) and bind the shared-guide filters to the host buffers of `w x h`:
    /// - `pf_albedo_filter`: RT, albedo -> output, hdr=false (guide prefilter);
    /// - `pf_normal_filter`: RT, normal -> output, hdr=false (guide prefilter);
    /// - `aov_filter`: RT, color + albedo + normal -> output, hdr=true, cleanAux=true.
    fn ensure_aov_filters(&mut self, w: usize, h: usize, max_mem_mb: Option<i32>) -> Result<(), String> {
        self.ensure_buffers(w, h)?;
        let mem = max_mem_mb.map(clamp_max_mem_mb);
        let rt_name = CString::new("RT").unwrap();
        let hdr_name = CString::new("hdr").unwrap();
        let clean_aux = CString::new("cleanAux").unwrap();
        let mut created = false;
        unsafe {
            for (slot, hdr, clean) in [(0usize, false, false), (1, false, false), (2, true, true)] {
                let cur = match slot {
                    0 => self.pf_albedo_filter,
                    1 => self.pf_normal_filter,
                    _ => self.aov_filter,
                };
                if !cur.is_null() {
                    continue;
                }
                let f = (self.fn_new_filter)(self.device, rt_name.as_ptr());
                if f.is_null() {
                    self.check_device_error()?;
                    return Err("oidnNewFilter(\"RT\") for shared-guide AOV denoising failed".into());
                }
                (self.fn_set_filter_bool)(f, hdr_name.as_ptr(), hdr);
                if slot == 2 {
                    (self.fn_set_filter_bool)(f, clean_aux.as_ptr(), clean);
                }
                match slot {
                    0 => self.pf_albedo_filter = f,
                    1 => self.pf_normal_filter = f,
                    _ => self.aov_filter = f,
                }
                created = true;
            }
        }
        let rebind = created
            || self.aov_bound_buf != self.color_buf
            || self.aov_bound_w != w
            || self.aov_bound_h != h
            || self.aov_mem_mb != mem;
        if !rebind {
            return Ok(());
        }
        let mem_mb = mem.unwrap_or(OIDN_HOST_DEFAULT_MEM_MB);
        self.set_filter_mem(self.pf_albedo_filter, mem_mb);
        self.set_filter_mem(self.pf_normal_filter, mem_mb);
        self.set_filter_mem(self.aov_filter, mem_mb);
        let c_color = CString::new("color").unwrap();
        let c_albedo = CString::new("albedo").unwrap();
        let c_normal = CString::new("normal").unwrap();
        let c_output = CString::new("output").unwrap();
        unsafe {
            (self.fn_set_filter_image)(self.pf_albedo_filter, c_albedo.as_ptr(), self.albedo_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_set_filter_image)(self.pf_albedo_filter, c_output.as_ptr(), self.out_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_commit_filter)(self.pf_albedo_filter);

            (self.fn_set_filter_image)(self.pf_normal_filter, c_normal.as_ptr(), self.normal_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_set_filter_image)(self.pf_normal_filter, c_output.as_ptr(), self.out_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_commit_filter)(self.pf_normal_filter);

            (self.fn_set_filter_image)(self.aov_filter, c_color.as_ptr(), self.color_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_set_filter_image)(self.aov_filter, c_albedo.as_ptr(), self.albedo_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_set_filter_image)(self.aov_filter, c_normal.as_ptr(), self.normal_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_set_filter_image)(self.aov_filter, c_output.as_ptr(), self.out_buf, OIDN_FORMAT_FLOAT3, w, h, 0, 0, 0);
            (self.fn_commit_filter)(self.aov_filter);
        }
        self.check_device_error()?;
        self.aov_bound_buf = self.color_buf;
        self.aov_bound_w = w;
        self.aov_bound_h = h;
        self.aov_mem_mb = mem;
        Ok(())
    }

    fn pack_rgb3(rgba: &[f32], n: usize, dst: &mut [f32]) {
        pack_rgb3_from(rgba, 4, n, dst);
    }

    fn check_device_error(&self) -> Result<(), String> {
        unsafe {
            let mut err_msg: *const c_char = std::ptr::null();
            let err = (self.fn_get_device_error)(self.device, &mut err_msg);
            if err != 0 {
                let s = if !err_msg.is_null() {
                    CStr::from_ptr(err_msg).to_string_lossy().into_owned()
                } else {
                    format!("error code {err}")
                };
                return Err(format!("OIDN execute failed: {s}"));
            }
        }
        Ok(())
    }

    /// Denoise linear RGBA32F color in place using linear RGBA32F albedo and world-space normal buffers.
    pub fn denoise_rgba32f(
        &mut self,
        w: usize,
        h: usize,
        color_rgba: &mut [f32],
        albedo_rgba: &[f32],
        normal_rgba: &[f32],
    ) -> Result<(), String> {
        let n = w * h;
        if color_rgba.len() < n * 4 || albedo_rgba.len() < n * 4 || normal_rgba.len() < n * 4 {
            return Err("OIDN buffer size mismatch".into());
        }
        self.ensure_buffers(w, h)?;
        let mut c3 = vec![0.0f32; n * 3];
        let mut a3 = vec![0.0f32; n * 3];
        let mut n3 = vec![0.0f32; n * 3];
        Self::pack_rgb3(color_rgba, n, &mut c3);
        Self::pack_rgb3(albedo_rgba, n, &mut a3);
        Self::pack_rgb3(normal_rgba, n, &mut n3);

        let bytes = n * 3 * std::mem::size_of::<f32>();
        unsafe {
            (self.fn_write_buffer)(self.color_buf, 0, bytes, c3.as_ptr() as *const c_void);
            (self.fn_write_buffer)(self.albedo_buf, 0, bytes, a3.as_ptr() as *const c_void);
            (self.fn_write_buffer)(self.normal_buf, 0, bytes, n3.as_ptr() as *const c_void);
            (self.fn_execute_filter)(self.filter);
            self.check_device_error()?;
            (self.fn_read_buffer)(self.out_buf, 0, bytes, c3.as_mut_ptr() as *mut c_void);
        }
        for i in 0..n {
            color_rgba[i * 4] = c3[i * 3].max(0.0);
            color_rgba[i * 4 + 1] = c3[i * 3 + 1].max(0.0);
            color_rgba[i * 4 + 2] = c3[i * 3 + 2].max(0.0);
        }
        Ok(())
    }

    /// AOV-split HDR OIDN 2 denoising:
    /// - Diffuse denoised with color + albedo + normal
    /// - Specular/coat/transmission denoised with color + normal ONLY (no albedo smear)
    /// - Primary emission + backdrop added untouched for crisp edges and sky gradients
    pub fn denoise_aov_split(
        &mut self,
        w: usize,
        h: usize,
        out_rgba: &mut [f32],
        diff_rgba: &[f32],
        spec_rgba: &[f32],
        emit_rgba: &[f32],
        albedo_rgba: &[f32],
        normal_rgba: &[f32],
    ) -> Result<(), String> {
        let n = w * h;
        if out_rgba.len() < n * 4
            || diff_rgba.len() < n * 4
            || spec_rgba.len() < n * 4
            || emit_rgba.len() < n * 4
            || albedo_rgba.len() < n * 4
            || normal_rgba.len() < n * 4
        {
            return Err("OIDN AOV buffer size mismatch".into());
        }
        self.ensure_buffers(w, h)?;
        let need3 = n * 3;
        if self.scratch3.len() != need3 {
            self.scratch3.resize(need3, 0.0);
        }
        if self.diff_out3.len() != need3 {
            self.diff_out3.resize(need3, 0.0);
        }
        if self.spec_out3.len() != need3 {
            self.spec_out3.resize(need3, 0.0);
        }
        let has_spec = spec_rgba
            .chunks_exact(4)
            .any(|p| p[0] > 1e-4 || p[1] > 1e-4 || p[2] > 1e-4);
        let bytes = need3 * std::mem::size_of::<f32>();

        unsafe {
            // Upload shared normal & albedo once
            Self::pack_rgb3(albedo_rgba, n, &mut self.scratch3);
            (self.fn_write_buffer)(self.albedo_buf, 0, bytes, self.scratch3.as_ptr() as *const c_void);
            Self::pack_rgb3(normal_rgba, n, &mut self.scratch3);
            (self.fn_write_buffer)(self.normal_buf, 0, bytes, self.scratch3.as_ptr() as *const c_void);

            // 1. Diffuse AOV (with albedo + normal)
            Self::pack_rgb3(diff_rgba, n, &mut self.scratch3);
            (self.fn_write_buffer)(self.color_buf, 0, bytes, self.scratch3.as_ptr() as *const c_void);
            (self.fn_execute_filter)(self.filter);
            self.check_device_error()?;
            (self.fn_read_buffer)(self.out_buf, 0, bytes, self.diff_out3.as_mut_ptr() as *mut c_void);

            // 2. Specular/Transmission AOV (only when scene has specular energy)
            if has_spec {
                self.scratch3.fill(1.0);
                (self.fn_write_buffer)(self.albedo_buf, 0, bytes, self.scratch3.as_ptr() as *const c_void);
                Self::pack_rgb3(spec_rgba, n, &mut self.scratch3);
                (self.fn_write_buffer)(self.color_buf, 0, bytes, self.scratch3.as_ptr() as *const c_void);
                (self.fn_execute_filter)(self.spec_filter);
                self.check_device_error()?;
                (self.fn_read_buffer)(self.out_buf, 0, bytes, self.spec_out3.as_mut_ptr() as *mut c_void);
            }
        }

        if has_spec {
            for i in 0..n {
                out_rgba[i * 4] = (self.diff_out3[i * 3].max(0.0) + self.spec_out3[i * 3].max(0.0) + emit_rgba[i * 4].max(0.0)).max(0.0);
                out_rgba[i * 4 + 1] = (self.diff_out3[i * 3 + 1].max(0.0) + self.spec_out3[i * 3 + 1].max(0.0) + emit_rgba[i * 4 + 1].max(0.0)).max(0.0);
                out_rgba[i * 4 + 2] = (self.diff_out3[i * 3 + 2].max(0.0) + self.spec_out3[i * 3 + 2].max(0.0) + emit_rgba[i * 4 + 2].max(0.0)).max(0.0);
            }
        } else {
            for i in 0..n {
                out_rgba[i * 4] = (self.diff_out3[i * 3].max(0.0) + emit_rgba[i * 4].max(0.0)).max(0.0);
                out_rgba[i * 4 + 1] = (self.diff_out3[i * 3 + 1].max(0.0) + emit_rgba[i * 4 + 1].max(0.0)).max(0.0);
                out_rgba[i * 4 + 2] = (self.diff_out3[i * 3 + 2].max(0.0) + emit_rgba[i * 4 + 2].max(0.0)).max(0.0);
            }
        }
        Ok(())
    }

    /// OIDN 2 guide prefilter (M4 §4), in place: runs the `RT` filter on `albedo` alone and on
    /// `normal` alone (`hdr = false` for both), so the guides are noise-free and every later
    /// [`Self::denoise_aov_batch`] call can use `cleanAux = true`.
    ///
    /// `albedo` and `normal` are `width * height` pixels of 3 (RGB) or 4 (RGBA) floats each (they
    /// may differ); albedo is linear reflectance, normal is world- or view-space, either unit or not.
    /// Alpha is left untouched; prefiltered albedo is clamped to >= 0, normals are not clamped.
    pub fn prefilter_guides(
        &mut self,
        width: usize,
        height: usize,
        albedo: &mut [f32],
        normal: &mut [f32],
    ) -> Result<(), String> {
        let (ac, nc, _) = validate_aov_batch(width, height, albedo.len(), normal.len(), &[])?;
        let n = width * height;
        self.ensure_aov_filters(width, height, self.aov_mem_mb)?;
        let need3 = n * 3;
        self.scratch3.resize(need3, 0.0);
        let bytes = need3 * std::mem::size_of::<f32>();
        unsafe {
            pack_rgb3_from(albedo, ac, n, &mut self.scratch3);
            (self.fn_write_buffer)(self.albedo_buf, 0, bytes, self.scratch3.as_ptr() as *const c_void);
            (self.fn_execute_filter)(self.pf_albedo_filter);
            self.check_device_error()?;
            (self.fn_read_buffer)(self.out_buf, 0, bytes, self.scratch3.as_mut_ptr() as *mut c_void);
            unpack_rgb3_into(&self.scratch3, n, albedo, ac, true);

            pack_rgb3_from(normal, nc, n, &mut self.scratch3);
            (self.fn_write_buffer)(self.normal_buf, 0, bytes, self.scratch3.as_ptr() as *const c_void);
            (self.fn_execute_filter)(self.pf_normal_filter);
            self.check_device_error()?;
            (self.fn_read_buffer)(self.out_buf, 0, bytes, self.scratch3.as_mut_ptr() as *mut c_void);
            unpack_rgb3_into(&self.scratch3, n, normal, nc, false);
        }
        Ok(())
    }

    /// Shared-guide AOV / light-group denoising (M4 §4): denoises every pass in `passes` in place
    /// (`lg0..lg7`, `lgRest`, `diffuse`, `glossy`, any order) with the `RT` filter, `hdr = true`,
    /// `cleanAux = true`, against the SAME `prefiltered_albedo` / `prefiltered_normal` (output of
    /// [`Self::prefilter_guides`]). The guides are uploaded once per call.
    ///
    /// - Every buffer is `width * height` pixels of 3 or 4 floats; any other length is rejected
    ///   before any work, with the offending buffer named.
    /// - A pass whose RGB is all zero (inactive light group) is skipped and stays zero.
    /// - Output RGB is clamped to >= 0; alpha is untouched.
    /// - `max_mem_mb`: OIDN `maxMemoryMB` for these filters, at least 128 (no ceiling); `None` keeps the
    ///   last value (512 MiB at first use).
    pub fn denoise_aov_batch(
        &mut self,
        width: usize,
        height: usize,
        prefiltered_albedo: &[f32],
        prefiltered_normal: &[f32],
        passes: &mut [&mut [f32]],
        max_mem_mb: Option<i32>,
    ) -> Result<(), String> {
        let pass_lens: Vec<usize> = passes.iter().map(|p| p.len()).collect();
        let (ac, nc, pcs) =
            validate_aov_batch(width, height, prefiltered_albedo.len(), prefiltered_normal.len(), &pass_lens)?;
        let active: Vec<bool> = passes.iter().zip(&pcs).map(|(p, c)| pass_is_active(p, *c)).collect();
        if !active.iter().any(|a| *a) {
            return Ok(());
        }
        let n = width * height;
        let mem = max_mem_mb.map(clamp_max_mem_mb).or(self.aov_mem_mb);
        self.ensure_aov_filters(width, height, mem)?;
        let need3 = n * 3;
        self.scratch3.resize(need3, 0.0);
        let bytes = need3 * std::mem::size_of::<f32>();
        unsafe {
            pack_rgb3_from(prefiltered_albedo, ac, n, &mut self.scratch3);
            (self.fn_write_buffer)(self.albedo_buf, 0, bytes, self.scratch3.as_ptr() as *const c_void);
            pack_rgb3_from(prefiltered_normal, nc, n, &mut self.scratch3);
            (self.fn_write_buffer)(self.normal_buf, 0, bytes, self.scratch3.as_ptr() as *const c_void);
            for (i, pass) in passes.iter_mut().enumerate() {
                if !active[i] {
                    continue;
                }
                let ch = pcs[i];
                pack_rgb3_from(pass, ch, n, &mut self.scratch3);
                (self.fn_write_buffer)(self.color_buf, 0, bytes, self.scratch3.as_ptr() as *const c_void);
                (self.fn_execute_filter)(self.aov_filter);
                self.check_device_error().map_err(|e| format!("AOV pass {i}: {e}"))?;
                (self.fn_read_buffer)(self.out_buf, 0, bytes, self.scratch3.as_mut_ptr() as *mut c_void);
                unpack_rgb3_into(&self.scratch3, n, pass, ch, true);
            }
        }
        Ok(())
    }

    /// Zero-copy Vulkan->GPU AOV-split denoise inside VRAM via an `OPAQUE_WIN32` shared buffer.
    /// Kept for the current renderer call site; same as [`Self::denoise_aov_split_external`] with
    /// `ExternalMemHandle::Win32(win32_handle)`. `max_mem_mb` is raised to at least 128 (no ceiling).
    pub fn denoise_aov_split_shared(
        &mut self,
        w: usize,
        h: usize,
        win32_handle: isize,
        total_bytes: usize,
        plane_bytes: usize,
        has_spec: bool,
        fast_quality: bool,
        max_mem_mb: i32,
    ) -> Result<bool, String> {
        self.denoise_aov_split_external(
            w,
            h,
            ExternalMemHandle::Win32(win32_handle),
            total_bytes,
            plane_bytes,
            has_spec,
            fast_quality,
            max_mem_mb,
        )
    }

    /// Zero-copy Vulkan->GPU AOV-split denoise inside VRAM, any vendor/platform: imports `handle`
    /// (`OPAQUE_WIN32` or `OPAQUE_FD`) as one shared buffer of `total_bytes`.
    /// Plane layout in the shared buffer (each `plane_bytes`, packed RGB f32, row stride `w * 12`):
    ///   0: diff_in, 1: spec_in, 2: albedo, 3: normal, 4: unit_one, 5: diff_out, 6: spec_out
    /// Returns `Ok(false)` (nothing run, use the staged path) when the device can't import the handle.
    pub fn denoise_aov_split_external(
        &mut self,
        w: usize,
        h: usize,
        handle: ExternalMemHandle,
        total_bytes: usize,
        plane_bytes: usize,
        has_spec: bool,
        fast_quality: bool,
        max_mem_mb: i32,
    ) -> Result<bool, String> {
        if !self.backend.is_gpu()
            || !external_mem_supported(self.ext_mem_types, handle)
            || !self.has_import_fn(handle.oidn_flag())
            || self.shared_filter.is_null()
            || self.shared_spec_filter.is_null()
        {
            return Ok(false);
        }
        let max_mem_mb = clamp_max_mem_mb(max_mem_mb);
        unsafe {
            // Default to raw noisy-aux mode (cleanAux=false): OIDN 2's noisy-aux weights preserve
            // crisp micro-bump & surface texture (avoiding "plastic" normal smoothing) and save ~350 ms/frame.
            // Opt into explicit aux prefiltering via ROSTRUM_RT_OIDN_PREFILTER=1 if desired.
            let prefilter_enabled = std::env::var("ROSTRUM_RT_OIDN_PREFILTER")
                .map(|v| matches!(v.as_str(), "1" | "true" | "TRUE" | "yes" | "on"))
                .unwrap_or(false);
            let do_prefilter = prefilter_enabled
                && !has_spec
                && !self.shared_albedo_filter.is_null()
                && !self.shared_normal_filter.is_null();

            let need_reimport = self.shared_buf.is_null()
                || self.shared_handle != Some(handle)
                || self.shared_total_bytes != total_bytes;
            let need_recommit = need_reimport
                || self.shared_w != w
                || self.shared_h != h
                || self.shared_plane_bytes != plane_bytes
                || self.shared_fast_quality != Some(fast_quality)
                || self.shared_max_mem_mb != Some(max_mem_mb)
                || self.shared_prefilter_aux != Some(do_prefilter);

            if need_reimport {
                if !self.shared_buf.is_null() {
                    (self.fn_release_buffer)(self.shared_buf);
                    self.shared_buf = std::ptr::null_mut();
                }
                let buf = self.import_shared(handle, total_bytes);
                if buf.is_null() || self.check_device_error().is_err() {
                    if !buf.is_null() {
                        (self.fn_release_buffer)(buf);
                    }
                    self.shared_buf = std::ptr::null_mut();
                    self.shared_handle = None;
                    self.shared_total_bytes = 0;
                    return Ok(false);
                }
                self.shared_buf = buf;
                self.shared_handle = Some(handle);
                self.shared_total_bytes = total_bytes;
            }

            let c_color = CString::new("color").unwrap();
            let c_albedo = CString::new("albedo").unwrap();
            let c_normal = CString::new("normal").unwrap();
            let c_output = CString::new("output").unwrap();
            let row_stride = w * 12;

            if need_recommit {
                if let Some(set_int) = self.fn_set_filter_int {
                    let c_qual = CString::new("quality").unwrap();
                    let c_mem = CString::new("maxMemoryMB").unwrap();
                    let q = if fast_quality { OIDN_QUALITY_BALANCED } else { OIDN_QUALITY_HIGH };
                    set_int(self.shared_filter, c_qual.as_ptr(), q);
                    set_int(self.shared_spec_filter, c_qual.as_ptr(), q);
                    set_int(self.shared_filter, c_mem.as_ptr(), max_mem_mb);
                    set_int(self.shared_spec_filter, c_mem.as_ptr(), max_mem_mb);
                    if do_prefilter {
                        set_int(self.shared_albedo_filter, c_qual.as_ptr(), q);
                        set_int(self.shared_normal_filter, c_qual.as_ptr(), q);
                        set_int(self.shared_albedo_filter, c_mem.as_ptr(), max_mem_mb);
                        set_int(self.shared_normal_filter, c_mem.as_ptr(), max_mem_mb);
                    }
                }

                if do_prefilter {
                    (self.fn_set_filter_image)(self.shared_albedo_filter, c_albedo.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, 2 * plane_bytes, 12, row_stride);
                    (self.fn_set_filter_image)(self.shared_albedo_filter, c_output.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, 1 * plane_bytes, 12, row_stride);
                    (self.fn_commit_filter)(self.shared_albedo_filter);

                    (self.fn_set_filter_image)(self.shared_normal_filter, c_normal.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, 3 * plane_bytes, 12, row_stride);
                    (self.fn_set_filter_image)(self.shared_normal_filter, c_output.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, 4 * plane_bytes, 12, row_stride);
                    (self.fn_commit_filter)(self.shared_normal_filter);
                }

                let c_clean = CString::new("cleanAux").unwrap();
                (self.fn_set_filter_bool)(self.shared_filter, c_clean.as_ptr(), do_prefilter);
                let alb_plane = if do_prefilter { 1 } else { 2 };
                let nrm_plane = if do_prefilter { 4 } else { 3 };
                (self.fn_set_filter_image)(self.shared_filter, c_color.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, 0 * plane_bytes, 12, row_stride);
                (self.fn_set_filter_image)(self.shared_filter, c_albedo.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, alb_plane * plane_bytes, 12, row_stride);
                (self.fn_set_filter_image)(self.shared_filter, c_normal.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, nrm_plane * plane_bytes, 12, row_stride);
                (self.fn_set_filter_image)(self.shared_filter, c_output.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, 5 * plane_bytes, 12, row_stride);
                (self.fn_commit_filter)(self.shared_filter);

                if self.check_device_error().is_err() {
                    return Ok(false);
                }
                self.shared_w = w;
                self.shared_h = h;
                self.shared_plane_bytes = plane_bytes;
                self.shared_fast_quality = Some(fast_quality);
                self.shared_max_mem_mb = Some(max_mem_mb);
                self.shared_prefilter_aux = Some(do_prefilter);
                self.shared_spec_committed = false;
            }

            if do_prefilter {
                (self.fn_execute_filter)(self.shared_albedo_filter);
                self.check_device_error()?;
                (self.fn_execute_filter)(self.shared_normal_filter);
                self.check_device_error()?;
            }
            (self.fn_execute_filter)(self.shared_filter);
            self.check_device_error()?;
            if has_spec {
                if !self.shared_spec_committed {
                    (self.fn_set_filter_image)(self.shared_spec_filter, c_color.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, 1 * plane_bytes, 12, row_stride);
                    (self.fn_set_filter_image)(self.shared_spec_filter, c_albedo.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, 4 * plane_bytes, 12, row_stride);
                    (self.fn_set_filter_image)(self.shared_spec_filter, c_normal.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, 3 * plane_bytes, 12, row_stride);
                    (self.fn_set_filter_image)(self.shared_spec_filter, c_output.as_ptr(), self.shared_buf, OIDN_FORMAT_FLOAT3, w, h, 6 * plane_bytes, 12, row_stride);
                    (self.fn_commit_filter)(self.shared_spec_filter);
                    if self.check_device_error().is_err() {
                        return Ok(false);
                    }
                    self.shared_spec_committed = true;
                }
                (self.fn_execute_filter)(self.shared_spec_filter);
                self.check_device_error()?;
            }
            if let Some(sync_dev) = self.fn_sync_device {
                sync_dev(self.device);
            }
        }
        Ok(true)
    }
}

impl Drop for OidnDenoiser {
    fn drop(&mut self) {
        unsafe {
            if !self.shared_buf.is_null() { (self.fn_release_buffer)(self.shared_buf); }
            if !self.shared_filter.is_null() { (self.fn_release_filter)(self.shared_filter); }
            if !self.shared_spec_filter.is_null() { (self.fn_release_filter)(self.shared_spec_filter); }
            if !self.shared_albedo_filter.is_null() { (self.fn_release_filter)(self.shared_albedo_filter); }
            if !self.shared_normal_filter.is_null() { (self.fn_release_filter)(self.shared_normal_filter); }
            if !self.aov_filter.is_null() { (self.fn_release_filter)(self.aov_filter); }
            if !self.pf_albedo_filter.is_null() { (self.fn_release_filter)(self.pf_albedo_filter); }
            if !self.pf_normal_filter.is_null() { (self.fn_release_filter)(self.pf_normal_filter); }
            if !self.color_buf.is_null() { (self.fn_release_buffer)(self.color_buf); }
            if !self.albedo_buf.is_null() { (self.fn_release_buffer)(self.albedo_buf); }
            if !self.normal_buf.is_null() { (self.fn_release_buffer)(self.normal_buf); }
            if !self.out_buf.is_null() { (self.fn_release_buffer)(self.out_buf); }
            if !self.filter.is_null() { (self.fn_release_filter)(self.filter); }
            if !self.spec_filter.is_null() { (self.fn_release_filter)(self.spec_filter); }
            if !self.device.is_null() { (self.fn_release_device)(self.device); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(id: i32, backend: OidnBackend, uuid: Option<[u8; 16]>, luid: Option<[u8; 8]>) -> PhysicalDeviceInfo {
        PhysicalDeviceInfo { id, backend, name: format!("dev{id}"), uuid, luid }
    }

    const U_A: [u8; 16] = [1; 16];
    const U_B: [u8; 16] = [2; 16];
    const L_A: [u8; 8] = [7; 8];

    #[test]
    fn backend_type_round_trip_and_names() {
        for b in [OidnBackend::Default, OidnBackend::Cpu, OidnBackend::Sycl, OidnBackend::Cuda, OidnBackend::Hip, OidnBackend::Metal] {
            assert_eq!(OidnBackend::from_device_type(b.device_type()), Some(b));
        }
        assert_eq!(OidnBackend::from_device_type(99), None);
        assert_eq!(OidnBackend::Cuda.device_type(), 3);
        assert_eq!(OidnBackend::Hip.device_type(), 4);
        assert_eq!(OidnBackend::Sycl.device_type(), 2);
        assert_eq!(OidnBackend::Metal.device_type(), 5);
        assert_eq!(OidnBackend::Cuda.kind_label(), "OIDN-CUDA");
        assert_eq!(OidnBackend::Cpu.kind_label(), "OIDN-CPU");
        assert_eq!(OidnBackend::Hip.name(), "HIP");
        assert!(!OidnBackend::Cpu.is_gpu());
        assert!(OidnBackend::Metal.is_gpu());
    }

    #[test]
    fn priority_order_is_cuda_hip_sycl_metal_then_cpu() {
        let p: Vec<usize> = [OidnBackend::Cuda, OidnBackend::Hip, OidnBackend::Sycl, OidnBackend::Metal, OidnBackend::Cpu]
            .iter()
            .map(|b| b.priority())
            .collect();
        assert_eq!(p, vec![0, 1, 2, 3, 4]);
        assert_eq!(
            fallback_backend_order(None),
            vec![OidnBackend::Cuda, OidnBackend::Hip, OidnBackend::Sycl, OidnBackend::Metal, OidnBackend::Cpu]
        );
        assert_eq!(fallback_backend_order(Some(OidnBackend::Hip)), vec![OidnBackend::Hip, OidnBackend::Cpu]);
        assert_eq!(fallback_backend_order(Some(OidnBackend::Cpu)), vec![OidnBackend::Cpu]);
    }

    #[test]
    fn selection_prefers_vulkan_uuid_match_over_vendor_order() {
        // CUDA GPU is a different card; the Vulkan GPU is the Intel Arc (SYCL).
        let devs = vec![
            dev(0, OidnBackend::Cuda, Some(U_B), None),
            dev(1, OidnBackend::Sycl, Some(U_A), None),
            dev(2, OidnBackend::Cpu, None, None),
        ];
        assert_eq!(select_physical_device(&devs, Some(&U_A), None, None), Some(1));
        // Without a Vulkan id: vendor order wins.
        assert_eq!(select_physical_device(&devs, None, None, None), Some(0));
    }

    #[test]
    fn selection_matches_luid_when_uuid_missing_and_ignores_zero_luid() {
        let devs = vec![dev(0, OidnBackend::Cuda, None, None), dev(1, OidnBackend::Hip, None, Some(L_A))];
        assert_eq!(select_physical_device(&devs, None, Some(&L_A), None), Some(1));
        let zero = [0u8; 8];
        let devs0 = vec![dev(0, OidnBackend::Cuda, None, None), dev(1, OidnBackend::Hip, None, Some(zero))];
        assert_eq!(select_physical_device(&devs0, None, Some(&zero), None), Some(0));
    }

    #[test]
    fn selection_same_gpu_two_backends_takes_better_backend() {
        // An NVIDIA card visible through both CUDA and SYCL: CUDA wins.
        let devs = vec![dev(0, OidnBackend::Sycl, Some(U_A), None), dev(1, OidnBackend::Cuda, Some(U_A), None)];
        assert_eq!(select_physical_device(&devs, Some(&U_A), None, None), Some(1));
    }

    #[test]
    fn selection_vendor_order_and_cpu_fallback() {
        let devs = vec![
            dev(0, OidnBackend::Cpu, None, None),
            dev(1, OidnBackend::Metal, None, None),
            dev(2, OidnBackend::Hip, None, None),
            dev(3, OidnBackend::Sycl, None, None),
        ];
        assert_eq!(select_physical_device(&devs, Some(&U_A), None, None), Some(2));
        let cpu_only = vec![dev(0, OidnBackend::Cpu, None, None)];
        assert_eq!(select_physical_device(&cpu_only, Some(&U_A), None, None), Some(0));
        assert_eq!(select_physical_device(&[], None, None, None), None);
    }

    #[test]
    fn selection_respects_forced_backend() {
        let devs = vec![dev(0, OidnBackend::Cuda, Some(U_A), None), dev(1, OidnBackend::Cpu, None, None)];
        assert_eq!(select_physical_device(&devs, Some(&U_A), None, Some(OidnBackend::Cpu)), Some(1));
        assert_eq!(select_physical_device(&devs, None, None, Some(OidnBackend::Hip)), None);
        assert_eq!(parse_backend_override(" CUDA "), Some(OidnBackend::Cuda));
        assert_eq!(parse_backend_override("amd"), Some(OidnBackend::Hip));
        assert_eq!(parse_backend_override("cpu"), Some(OidnBackend::Cpu));
        assert_eq!(parse_backend_override("auto"), None);
        assert_eq!(parse_backend_override(""), None);
    }

    #[test]
    fn external_handle_type_mapping() {
        assert_eq!(ExternalMemHandle::Win32(0x1234).oidn_flag(), OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32);
        assert_eq!(ExternalMemHandle::Fd(5).oidn_flag(), OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD);
        assert_eq!(OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD, 1);
        assert_eq!(OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32, 4);
        assert!(!ExternalMemHandle::Win32(0).is_valid());
        assert!(!ExternalMemHandle::Win32(-1).is_valid());
        assert!(ExternalMemHandle::Fd(0).is_valid());
        assert!(!ExternalMemHandle::Fd(-1).is_valid());
        let both = OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD | OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32;
        assert!(external_mem_supported(both, ExternalMemHandle::Fd(3)));
        assert!(external_mem_supported(both, ExternalMemHandle::Win32(8)));
        assert!(!external_mem_supported(OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD, ExternalMemHandle::Win32(8)));
        assert!(!external_mem_supported(OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32, ExternalMemHandle::Fd(3)));
        assert!(!external_mem_supported(both, ExternalMemHandle::Fd(-1)));
        #[cfg(windows)]
        {
            assert_eq!(platform_external_mem_flag(), OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_WIN32);
            assert!(ExternalMemHandle::Win32(8).is_native_to_platform());
        }
        #[cfg(not(windows))]
        {
            assert_eq!(platform_external_mem_flag(), OIDN_EXTERNAL_MEMORY_TYPE_FLAG_OPAQUE_FD);
            assert!(ExternalMemHandle::Fd(3).is_native_to_platform());
        }
        assert_eq!(OidnBackend::Metal.assumed_external_mem_types(), 0);
        assert_eq!(OidnBackend::Cpu.assumed_external_mem_types(), 0);
        assert_eq!(OidnBackend::Hip.assumed_external_mem_types(), platform_external_mem_flag());
    }

    #[test]
    fn max_mem_has_a_floor_and_no_ceiling() {
        assert_eq!(OIDN_MAX_MEM_MB_MIN, 128);
        assert_eq!(clamp_max_mem_mb(4096), 4096);
        assert_eq!(clamp_max_mem_mb(6000), 6000); // no 2048 cap
        assert_eq!(clamp_max_mem_mb(20000), 20000); // no 8192 cap
        assert_eq!(clamp_max_mem_mb(i32::MAX), i32::MAX);
        assert_eq!(clamp_max_mem_mb(0), 128);
        assert_eq!(clamp_max_mem_mb(-5), 128);
        for mb in [i32::MIN, -1, 0, 127, 128, 2048, 8193, i32::MAX] {
            assert!(clamp_max_mem_mb(mb) >= 128, "{mb}");
        }
    }

    #[test]
    fn plan_max_mem_follows_vram_budget_plan() {
        use crate::vram_budget::{OidnMode, OidnPlan};
        let mut p = OidnPlan { mode: OidnMode::Off, tile_w: 0, tile_h: 0, overlap: 0, tiles_x: 0, tiles_y: 0, bytes: 0, max_mem_mb: 0 };
        assert_eq!(plan_max_mem_mb(&p), None);
        p.mode = OidnMode::SingleTileZeroCopy;
        p.max_mem_mb = 6144;
        assert_eq!(plan_max_mem_mb(&p), Some(6144));
        p.max_mem_mb = u32::MAX;
        assert_eq!(plan_max_mem_mb(&p), Some(i32::MAX));
    }

    #[test]
    fn image_channels_accepts_only_rgb_or_rgba() {
        assert_eq!(image_channels(12, 4, "x"), Ok(3));
        assert_eq!(image_channels(16, 4, "x"), Ok(4));
        assert!(image_channels(15, 4, "x").is_err());
        assert!(image_channels(20, 4, "x").is_err());
        assert!(image_channels(0, 0, "x").is_err());
    }

    #[test]
    fn aov_batch_validation_rejects_mismatched_lengths() {
        let (w, h) = (4usize, 2usize);
        let n = w * h;
        // Good: RGBA guides, mixed RGB/RGBA passes.
        let r = validate_aov_batch(w, h, n * 4, n * 3, &[n * 4, n * 3, n * 4]).unwrap();
        assert_eq!(r, (4, 3, vec![4, 3, 4]));
        // No passes is valid (prefilter_guides uses this).
        assert!(validate_aov_batch(w, h, n * 3, n * 3, &[]).is_ok());
        // Bad albedo.
        let e = validate_aov_batch(w, h, n * 4 - 1, n * 4, &[n * 4]).unwrap_err();
        assert!(e.contains("albedo"), "{e}");
        // Bad normal.
        let e = validate_aov_batch(w, h, n * 4, n * 2, &[n * 4]).unwrap_err();
        assert!(e.contains("normal"), "{e}");
        // Bad third pass is named by index.
        let e = validate_aov_batch(w, h, n * 4, n * 4, &[n * 4, n * 4, n * 4 + 4]).unwrap_err();
        assert!(e.contains("pass 2"), "{e}");
        // Wrong frame size (guides for a different resolution).
        assert!(validate_aov_batch(8, 8, n * 4, n * 4, &[n * 4]).is_err());
        // Empty frame and overflow.
        assert!(validate_aov_batch(0, 8, 0, 0, &[]).is_err());
        assert!(validate_aov_batch(usize::MAX, 2, 0, 0, &[]).is_err());
    }

    #[test]
    fn pass_activity_and_pack_unpack() {
        assert!(!pass_is_active(&[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], 4)); // alpha only
        assert!(pass_is_active(&[0.0, 0.0, 0.0, 0.0, 0.5, 0.0], 3));
        let rgba = [1.0, 2.0, 3.0, 9.0, 4.0, 5.0, 6.0, 9.0];
        let mut p3 = [0.0f32; 6];
        pack_rgb3_from(&rgba, 4, 2, &mut p3);
        assert_eq!(p3, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut back = [0.0f32, 0.0, 0.0, 7.0, 0.0, 0.0, 0.0, 8.0];
        unpack_rgb3_into(&[-1.0, 2.0, 3.0, 4.0, -5.0, 6.0], 2, &mut back, 4, true);
        assert_eq!(back, [0.0, 2.0, 3.0, 7.0, 4.0, 0.0, 6.0, 8.0]);
        let mut nrm = [0.0f32; 6];
        unpack_rgb3_into(&[-1.0, 0.0, 0.0, 0.0, -1.0, 0.0], 2, &mut nrm, 3, false);
        assert_eq!(nrm, [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0]);
    }

    #[test]
    fn library_names_per_platform() {
        let names = oidn_library_names();
        assert!(!names.is_empty());
        #[cfg(windows)]
        assert_eq!(names[0], "OpenImageDenoise.dll");
        #[cfg(all(unix, not(target_os = "macos")))]
        assert_eq!(names[0], "libOpenImageDenoise.so.2");
    }
}
