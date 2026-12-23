//! Luna v3 XPU — Tier X1 dynamic work-stealing scheduler and frame merger (M5-A §1).
//!
//! One frame is cut into [`WorkChunk`]s: a pixel rectangle `[x0..x1) × [y0..y1)` times a
//! sample range `[s0..s1)`. Sample `s` of pixel `(x, y)` always uses the same QMC point
//! ([`qmc_sample_2d`]), whichever device renders it, so chunks merge with zero bias and zero
//! seams: the merged frame is the same image a single device would have produced.
//!
//! Devices (Vulkan GPUs, the Vulkan CPU device on the soft RT kernels) implement [`XpuWorker`] and pull chunks from a
//! shared lock-free queue (`AtomicUsize` cursor) at their own pace, so a fast GPU simply takes
//! more chunks than a slow one and nobody waits for a straggler's fixed share.
//!
//! Merging: every chunk hands back the **sum** (not the mean) of the linear ACEScg radiance of
//! the samples it took, plus how many samples each pixel took (adaptive sampling may stop
//! early). The master accumulator stores those sums in 64-bit fixed point (2^-20 steps) with
//! atomic adds. Integer addition is associative, so the merged frame is bit-identical whatever
//! order chunks arrive in and however many devices rendered them. OIDN then runs once on the
//! resolved frame (see `oidn.rs`), never per device.
//!
//! Device selection: `ROSTRUM_RT_DEVICES` = `all` | `primary` (default when unset or empty) |
//! a comma-separated list of Vulkan enumeration indices (`0,2`), device UUIDs
//! (`a1b2c3d4-...`, 32 hex digits, dashes / braces / an nvidia-smi `GPU-` prefix allowed) and
//! the word `cpu` (the Vulkan CPU device: lavapipe, SwiftShader). See [`DeviceSelection`].

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Environment variable naming which devices render (see [`DeviceSelection::parse`]).
pub const ENV_DEVICES: &str = "ROSTRUM_RT_DEVICES";

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum XpuError {
    /// Width, height or samples per pixel is 0.
    EmptyFrame,
    /// A chunk layout parameter is 0 or the plan is malformed.
    BadLayout(String),
    /// A `ROSTRUM_RT_DEVICES` entry could not be parsed.
    BadDeviceSpec(String),
    /// A `ROSTRUM_RT_DEVICES` entry names no enumerated device.
    UnknownDevice(String),
    /// No device to render on.
    NoDevices,
    /// `run` was called with no workers.
    NoWorkers,
    /// A partial frame names a chunk this scheduler did not plan (id or bounds differ).
    ForeignChunk(u32),
    /// A chunk was merged twice.
    DuplicateChunk(u32),
    /// A partial frame's buffers do not match its chunk's pixel count.
    PartialSize { chunk: u32, expected: usize, got: usize },
    /// The run ended with chunks never merged (every worker failed or was cancelled).
    Incomplete { missing: Vec<u32> },
}

impl fmt::Display for XpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            XpuError::EmptyFrame => write!(f, "frame has zero width, height or samples"),
            XpuError::BadLayout(s) => write!(f, "bad chunk layout: {s}"),
            XpuError::BadDeviceSpec(s) => write!(
                f,
                "{ENV_DEVICES}: cannot read '{s}' (use all, primary, cpu, indices or UUIDs, comma-separated)"
            ),
            XpuError::UnknownDevice(s) => write!(f, "{ENV_DEVICES}: no device matches '{s}'"),
            XpuError::NoDevices => write!(f, "no render device available"),
            XpuError::NoWorkers => write!(f, "no XPU workers given"),
            XpuError::ForeignChunk(id) => write!(f, "chunk {id} does not belong to this frame plan"),
            XpuError::DuplicateChunk(id) => write!(f, "chunk {id} merged twice"),
            XpuError::PartialSize { chunk, expected, got } => {
                write!(f, "chunk {chunk}: partial frame has {got} pixels, expected {expected}")
            }
            XpuError::Incomplete { missing } => {
                write!(f, "render incomplete: {} chunk(s) never merged", missing.len())
            }
        }
    }
}

impl std::error::Error for XpuError {}

// ---------------------------------------------------------------------------------------------
// Devices and ROSTRUM_RT_DEVICES
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum XpuDeviceKind {
    /// A Vulkan 1.3 GPU (hardware ray queries, or the soft RT kernels: LUNA-NEXT rank 9).
    VulkanGpu,
    /// The CPU worker: the machine's Vulkan CPU implementation (lavapipe, SwiftShader) on the soft RT kernels
    /// (xpu_render plan_devices; the name is the historical one).
    CpuEmbree,
}

#[derive(Clone, Debug, PartialEq)]
pub struct XpuDeviceInfo {
    /// Position in `vkEnumeratePhysicalDevices` order (what an index in `ROSTRUM_RT_DEVICES` refers to); for
    /// `CpuEmbree` the Vulkan CPU device's (0 when made by [`XpuDeviceInfo::cpu`] alone).
    pub index: u32,
    pub kind: XpuDeviceKind,
    pub name: String,
    /// `VkPhysicalDeviceIDProperties::deviceUUID`; all zero for the CPU.
    pub uuid: [u8; 16],
    /// Rough relative throughput (1.0 = reference GPU). Only a hint for logs and planning:
    /// the queue balances load by itself.
    pub speed_hint: f32,
}

impl XpuDeviceInfo {
    pub fn gpu(index: u32, name: impl Into<String>, uuid: [u8; 16]) -> Self {
        Self { index, kind: XpuDeviceKind::VulkanGpu, name: name.into(), uuid, speed_hint: 1.0 }
    }

    pub fn cpu(name: impl Into<String>) -> Self {
        Self { index: 0, kind: XpuDeviceKind::CpuEmbree, name: name.into(), uuid: [0; 16], speed_hint: 0.1 }
    }

    /// UUID as lowercase `8-4-4-4-12` text.
    pub fn uuid_string(&self) -> String {
        uuid_to_string(&self.uuid)
    }
}

pub fn uuid_to_string(u: &[u8; 16]) -> String {
    let mut s = String::with_capacity(36);
    for (i, b) in u.iter().enumerate() {
        if matches!(i, 4 | 6 | 8 | 10) {
            s.push('-');
        }
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Parses 32 hex digits; dashes, braces and a leading `GPU-` (nvidia-smi) are ignored.
pub fn parse_uuid(text: &str) -> Option<[u8; 16]> {
    let t = text.trim();
    let t = match t.get(..4) {
        Some(head) if head.eq_ignore_ascii_case("gpu-") => &t[4..],
        _ => t,
    };
    let hex: Vec<u8> = t.bytes().filter(|c| !matches!(c, b'-' | b'{' | b'}')).collect();
    if hex.len() != 32 {
        return None;
    }
    let nib = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut out = [0u8; 16];
    for i in 0..16 {
        out[i] = (nib(hex[2 * i])? << 4) | nib(hex[2 * i + 1])?;
    }
    Some(out)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceSelector {
    /// Vulkan enumeration index of a GPU.
    Index(u32),
    /// Device UUID of a GPU.
    Uuid([u8; 16]),
    /// The CPU (Embree) worker.
    Cpu,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeviceSelection {
    /// Every device handed to [`DeviceSelection::select`].
    All,
    /// The first GPU (today's single-device behaviour); the CPU only when no GPU exists.
    Primary,
    /// Exactly these devices, in this order (duplicates dropped).
    List(Vec<DeviceSelector>),
}

impl Default for DeviceSelection {
    fn default() -> Self {
        DeviceSelection::Primary
    }
}

impl DeviceSelection {
    /// `all` | `primary` | `default` | empty → Primary | comma list of indices / UUIDs / `cpu`.
    /// Case-insensitive; spaces around entries are ignored; empty entries (`0,,1`) are skipped.
    pub fn parse(text: &str) -> Result<Self, XpuError> {
        let t = text.trim();
        if t.is_empty() {
            return Ok(DeviceSelection::Primary);
        }
        match t.to_ascii_lowercase().as_str() {
            "all" => return Ok(DeviceSelection::All),
            "primary" | "default" => return Ok(DeviceSelection::Primary),
            _ => {}
        }
        let mut list = Vec::new();
        for part in t.split(',') {
            let p = part.trim();
            if p.is_empty() {
                continue;
            }
            let sel = if p.bytes().all(|c| c.is_ascii_digit()) {
                DeviceSelector::Index(p.parse::<u32>().map_err(|_| XpuError::BadDeviceSpec(p.to_string()))?)
            } else if p.eq_ignore_ascii_case("cpu") {
                DeviceSelector::Cpu
            } else if let Some(u) = parse_uuid(p) {
                DeviceSelector::Uuid(u)
            } else {
                return Err(XpuError::BadDeviceSpec(p.to_string()));
            };
            if !list.contains(&sel) {
                list.push(sel);
            }
        }
        if list.is_empty() {
            return Err(XpuError::BadDeviceSpec(t.to_string()));
        }
        Ok(DeviceSelection::List(list))
    }

    /// Reads `ROSTRUM_RT_DEVICES`; unset → Primary.
    pub fn from_env() -> Result<Self, XpuError> {
        match std::env::var(ENV_DEVICES) {
            Ok(v) => Self::parse(&v),
            Err(_) => Ok(DeviceSelection::Primary),
        }
    }

    /// Picks from `devices` (all enumerated hardware-RT GPUs plus, optionally, the CPU).
    pub fn select(&self, devices: &[XpuDeviceInfo]) -> Result<Vec<XpuDeviceInfo>, XpuError> {
        if devices.is_empty() {
            return Err(XpuError::NoDevices);
        }
        match self {
            DeviceSelection::All => Ok(devices.to_vec()),
            DeviceSelection::Primary => {
                let d = devices
                    .iter()
                    .find(|d| d.kind == XpuDeviceKind::VulkanGpu)
                    .unwrap_or(&devices[0]);
                Ok(vec![d.clone()])
            }
            DeviceSelection::List(list) => {
                let mut out: Vec<XpuDeviceInfo> = Vec::new();
                for sel in list {
                    let found = match sel {
                        DeviceSelector::Index(i) => devices
                            .iter()
                            .find(|d| d.kind == XpuDeviceKind::VulkanGpu && d.index == *i),
                        DeviceSelector::Uuid(u) => devices
                            .iter()
                            .find(|d| d.kind == XpuDeviceKind::VulkanGpu && d.uuid == *u),
                        DeviceSelector::Cpu => devices.iter().find(|d| d.kind == XpuDeviceKind::CpuEmbree),
                    };
                    let Some(d) = found else {
                        let what = match sel {
                            DeviceSelector::Index(i) => i.to_string(),
                            DeviceSelector::Uuid(u) => uuid_to_string(u),
                            DeviceSelector::Cpu => "cpu".to_string(),
                        };
                        return Err(XpuError::UnknownDevice(what));
                    };
                    if !out.iter().any(|o| o.kind == d.kind && o.index == d.index && o.uuid == d.uuid) {
                        out.push(d.clone());
                    }
                }
                Ok(out)
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Deterministic QMC sample points (shared by every device)
// ---------------------------------------------------------------------------------------------

#[inline]
pub fn lowbias32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

/// Per-pixel scramble key: depends only on pixel and frame seed, never on the device.
#[inline]
pub fn pixel_hash(x: u32, y: u32, seed: u32) -> u32 {
    lowbias32(x ^ lowbias32(y ^ lowbias32(seed)))
}

const ONE_MINUS_EPS: f32 = 0.999_999_94;

/// Sample `sample` of pixel `(x, y)`: R2 low-discrepancy sequence with a per-pixel
/// Cranley–Patterson rotation. Pure function of its inputs (computed in f64 so large sample
/// indices stay exact), so a chunk `[s0..s1)` renders the same points on every device.
/// Returns values in `[0, 1)`.
pub fn qmc_sample_2d(x: u32, y: u32, sample: u32, seed: u32) -> [f32; 2] {
    const A1: f64 = 0.754_877_666_246_692_7; // 1 / plastic number
    const A2: f64 = 0.569_840_290_998_053_2; // 1 / plastic number^2
    let h = pixel_hash(x, y, seed);
    let r0 = (h & 0xffff) as f64 / 65536.0;
    let r1 = (h >> 16) as f64 / 65536.0;
    let n = sample as f64;
    let u = (r0 + n * A1).fract() as f32;
    let v = (r1 + n * A2).fract() as f32;
    [u.min(ONE_MINUS_EPS), v.min(ONE_MINUS_EPS)]
}

// ---------------------------------------------------------------------------------------------
// Frame plan
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct XpuFrameDesc {
    pub width: u32,
    pub height: u32,
    /// Target samples per pixel; sample indices run `0..spp`.
    pub spp: u32,
    /// Frame seed for [`qmc_sample_2d`].
    pub seed: u32,
}

impl XpuFrameDesc {
    pub fn new(width: u32, height: u32, spp: u32) -> Self {
        Self { width, height, spp, seed: 0 }
    }

    pub fn pixel_count(&self) -> usize {
        self.width as usize * self.height as usize
    }
}

/// One unit of work: pixels `[x0..x1) × [y0..y1)` (frame coordinates, y down) times samples
/// `[s0..s1)` of each of those pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkChunk {
    /// Position in the plan (0-based, dense).
    pub id: u32,
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
    pub s0: u32,
    pub s1: u32,
}

impl WorkChunk {
    pub fn width(&self) -> u32 {
        self.x1 - self.x0
    }
    pub fn height(&self) -> u32 {
        self.y1 - self.y0
    }
    pub fn pixel_count(&self) -> usize {
        self.width() as usize * self.height() as usize
    }
    pub fn sample_count(&self) -> u32 {
        self.s1 - self.s0
    }
    /// Pixel-samples in this chunk (the unit of progress).
    pub fn work(&self) -> u64 {
        self.pixel_count() as u64 * self.sample_count() as u64
    }
    pub fn contains(&self, x: u32, y: u32) -> bool {
        x >= self.x0 && x < self.x1 && y >= self.y0 && y < self.y1
    }
    /// Row-major index of frame pixel `(x, y)` inside this chunk's rectangle.
    pub fn local_index(&self, x: u32, y: u32) -> usize {
        debug_assert!(self.contains(x, y));
        (y - self.y0) as usize * self.width() as usize + (x - self.x0) as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkLayout {
    /// Pixel tiles, each carrying every sample `[0..spp)`.
    Tiles { tile_w: u32, tile_h: u32 },
    /// Whole-frame sample slices `[s0..s0+slice)`: best for multi-GPU (no tile edges at all,
    /// each slice is a progressive preview of the whole frame).
    SampleSlices { slice: u32 },
    /// Tiles × slices, slice-major (all tiles of slice 0 first) so the frame fills evenly.
    TiledSlices { tile_w: u32, tile_h: u32, slice: u32 },
    /// Whole-frame slices that shrink toward the end (guided scheduling): each slice is
    /// `max(min_slice, ceil(remaining / (2 × workers)))`, so the last chunks are small and no
    /// device is left finishing one big chunk while the others idle.
    GuidedSlices { workers: u32, min_slice: u32 },
}

/// Deterministic chunk plan: same inputs → same chunks, same order, same ids.
/// The chunks cover every (pixel, sample) of the frame exactly once.
pub fn plan_chunks(frame: &XpuFrameDesc, layout: ChunkLayout) -> Result<Vec<WorkChunk>, XpuError> {
    if frame.width == 0 || frame.height == 0 || frame.spp == 0 {
        return Err(XpuError::EmptyFrame);
    }
    let (w, h, spp) = (frame.width, frame.height, frame.spp);
    let mut slices: Vec<(u32, u32)> = Vec::new();
    let (tw, th) = match layout {
        ChunkLayout::Tiles { tile_w, tile_h } => {
            slices.push((0, spp));
            (tile_w, tile_h)
        }
        ChunkLayout::SampleSlices { slice } | ChunkLayout::TiledSlices { slice, .. } => {
            if slice == 0 {
                return Err(XpuError::BadLayout("slice must be > 0".into()));
            }
            let mut s = 0;
            while s < spp {
                let e = s.saturating_add(slice).min(spp);
                slices.push((s, e));
                s = e;
            }
            match layout {
                ChunkLayout::TiledSlices { tile_w, tile_h, .. } => (tile_w, tile_h),
                _ => (w, h),
            }
        }
        ChunkLayout::GuidedSlices { workers, min_slice } => {
            if workers == 0 || min_slice == 0 {
                return Err(XpuError::BadLayout("workers and min_slice must be > 0".into()));
            }
            let div = 2 * workers as u64;
            let mut s = 0u32;
            while s < spp {
                let remaining = (spp - s) as u64;
                let n = ((remaining + div - 1) / div).max(min_slice as u64).min(remaining) as u32;
                slices.push((s, s + n));
                s += n;
            }
            (w, h)
        }
    };
    if tw == 0 || th == 0 {
        return Err(XpuError::BadLayout("tile size must be > 0".into()));
    }
    let tiles_x = (w + tw - 1) / tw;
    let tiles_y = (h + th - 1) / th;
    let total = slices.len() as u64 * tiles_x as u64 * tiles_y as u64;
    if total > u32::MAX as u64 {
        return Err(XpuError::BadLayout(format!("{total} chunks is too many")));
    }
    let mut out = Vec::with_capacity(total as usize);
    for &(s0, s1) in &slices {
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let x0 = tx * tw;
                let y0 = ty * th;
                out.push(WorkChunk {
                    id: out.len() as u32,
                    x0,
                    y0,
                    x1: (x0 + tw).min(w),
                    y1: (y0 + th).min(h),
                    s0,
                    s1,
                });
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Partial frames and the master accumulator
// ---------------------------------------------------------------------------------------------

/// What a worker returns for one chunk.
#[derive(Clone, Debug, PartialEq)]
pub struct PartialFrame {
    pub chunk: WorkChunk,
    /// Row-major over the chunk rectangle: the SUM of linear ACEScg radiance of every sample
    /// the pixel took in `[s0..s1)` (not the mean).
    pub rgb_sum: Vec<[f32; 3]>,
    /// Samples each pixel actually took (adaptive sampling may stop early). `None` = every
    /// pixel took `chunk.sample_count()`.
    pub samples: Option<Vec<u32>>,
}

impl PartialFrame {
    /// Zeroed partial for `chunk` with the uniform sample count.
    pub fn new(chunk: WorkChunk) -> Self {
        Self { chunk, rgb_sum: vec![[0.0; 3]; chunk.pixel_count()], samples: None }
    }

    /// Adds one sample's radiance to frame pixel `(x, y)` (must be inside the chunk).
    pub fn accumulate(&mut self, x: u32, y: u32, rgb: [f32; 3]) {
        let i = self.chunk.local_index(x, y);
        let p = &mut self.rgb_sum[i];
        p[0] += rgb[0];
        p[1] += rgb[1];
        p[2] += rgb[2];
    }
}

/// Fixed-point step of the accumulator: 2^-20 radiance units.
pub const FIXED_SHIFT: u32 = 20;
const FIXED_SCALE: f64 = (1u64 << FIXED_SHIFT) as f64;
/// Per-chunk sums are clamped to ±this before conversion (keeps i64 far from overflow:
/// 1e9 × 2^20 ≈ 1e15, leaving room for ~9000 such chunks per pixel).
const MAX_CHUNK_VALUE: f64 = 1.0e9;

#[inline]
fn to_fixed(v: f32) -> Option<i64> {
    if !v.is_finite() {
        return None;
    }
    Some(((v as f64).clamp(-MAX_CHUNK_VALUE, MAX_CHUNK_VALUE) * FIXED_SCALE).round() as i64)
}

/// Thread-safe master accumulator: per-pixel fixed-point radiance sums + sample counts.
/// Merge order never changes the result (integer adds are associative).
pub struct XpuAccumulator {
    width: u32,
    height: u32,
    rgb: Vec<AtomicI64>,
    samples: Vec<AtomicU32>,
    non_finite: AtomicU64,
}

impl XpuAccumulator {
    pub fn new(width: u32, height: u32) -> Self {
        let n = width as usize * height as usize;
        Self {
            width,
            height,
            rgb: (0..n * 3).map(|_| AtomicI64::new(0)).collect(),
            samples: (0..n).map(|_| AtomicU32::new(0)).collect(),
            non_finite: AtomicU64::new(0),
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }

    fn validate(&self, p: &PartialFrame) -> Result<(), XpuError> {
        let c = &p.chunk;
        if c.x1 > self.width || c.y1 > self.height || c.x0 >= c.x1 || c.y0 >= c.y1 || c.s0 >= c.s1 {
            return Err(XpuError::ForeignChunk(c.id));
        }
        let expected = c.pixel_count();
        if p.rgb_sum.len() != expected {
            return Err(XpuError::PartialSize { chunk: c.id, expected, got: p.rgb_sum.len() });
        }
        if let Some(s) = &p.samples {
            if s.len() != expected {
                return Err(XpuError::PartialSize { chunk: c.id, expected, got: s.len() });
            }
        }
        Ok(())
    }

    /// Adds a partial frame. Safe to call from many threads at once.
    pub fn add(&self, p: &PartialFrame) -> Result<(), XpuError> {
        self.validate(p)?;
        self.add_unchecked(p);
        Ok(())
    }

    fn add_unchecked(&self, p: &PartialFrame) {
        let c = &p.chunk;
        let cw = c.width() as usize;
        let uniform = c.sample_count();
        let mut bad = 0u64;
        for ly in 0..c.height() as usize {
            let row = (c.y0 as usize + ly) * self.width as usize + c.x0 as usize;
            for lx in 0..cw {
                let li = ly * cw + lx;
                let pi = row + lx;
                let n = p.samples.as_ref().map_or(uniform, |s| s[li]);
                if n == 0 {
                    continue;
                }
                let v = p.rgb_sum[li];
                let (Some(r), Some(g), Some(b)) = (to_fixed(v[0]), to_fixed(v[1]), to_fixed(v[2])) else {
                    // A NaN/Inf pixel sum drops this chunk's contribution for the pixel
                    // (its samples are not counted either, so the mean stays unbiased).
                    bad += 1;
                    continue;
                };
                self.rgb[pi * 3].fetch_add(r, Ordering::Relaxed);
                self.rgb[pi * 3 + 1].fetch_add(g, Ordering::Relaxed);
                self.rgb[pi * 3 + 2].fetch_add(b, Ordering::Relaxed);
                self.samples[pi].fetch_add(n, Ordering::Relaxed);
            }
        }
        if bad > 0 {
            self.non_finite.fetch_add(bad, Ordering::Relaxed);
        }
    }

    /// Pixel sums dropped for being NaN/Inf.
    pub fn non_finite_count(&self) -> u64 {
        self.non_finite.load(Ordering::Relaxed)
    }

    /// Raw fixed-point sums (3 per pixel, row-major). Bit-exact merge comparisons use this.
    pub fn fixed_sums(&self) -> Vec<i64> {
        self.rgb.iter().map(|a| a.load(Ordering::Acquire)).collect()
    }

    /// Samples merged per pixel (row-major) — the adaptive sample count map.
    pub fn sample_counts(&self) -> Vec<u32> {
        self.samples.iter().map(|a| a.load(Ordering::Acquire)).collect()
    }

    pub fn total_samples(&self) -> u64 {
        self.samples.iter().map(|a| a.load(Ordering::Acquire) as u64).sum()
    }

    /// Mean linear ACEScg radiance of pixel `(x, y)` (0 if it has no samples yet).
    pub fn pixel_mean(&self, x: u32, y: u32) -> [f32; 3] {
        let pi = y as usize * self.width as usize + x as usize;
        let n = self.samples[pi].load(Ordering::Acquire);
        if n == 0 {
            return [0.0; 3];
        }
        let k = 1.0 / (FIXED_SCALE * n as f64);
        [
            (self.rgb[pi * 3].load(Ordering::Acquire) as f64 * k) as f32,
            (self.rgb[pi * 3 + 1].load(Ordering::Acquire) as f64 * k) as f32,
            (self.rgb[pi * 3 + 2].load(Ordering::Acquire) as f64 * k) as f32,
        ]
    }

    /// Mean linear ACEScg RGBA, row-major, y down; alpha 1 where a pixel has samples, else 0.
    /// This is the one frame OIDN denoises.
    pub fn resolve_rgba(&self) -> Vec<[f32; 4]> {
        let mut out = Vec::with_capacity(self.samples.len());
        for y in 0..self.height {
            for x in 0..self.width {
                let pi = y as usize * self.width as usize + x as usize;
                let m = self.pixel_mean(x, y);
                let a = if self.samples[pi].load(Ordering::Acquire) > 0 { 1.0 } else { 0.0 };
                out.push([m[0], m[1], m[2], a]);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Workers and the scheduler
// ---------------------------------------------------------------------------------------------

/// A render device. `render_chunk` must be a pure function of `(frame, chunk)` and the scene:
/// use [`qmc_sample_2d`] for sample `s` of pixel `(x, y)` so every device draws the same points.
pub trait XpuWorker: Send {
    fn info(&self) -> &XpuDeviceInfo;
    fn render_chunk(&mut self, frame: &XpuFrameDesc, chunk: &WorkChunk) -> Result<PartialFrame, String>;
}

#[derive(Clone, Debug, PartialEq)]
pub struct XpuWorkerStats {
    pub device: XpuDeviceInfo,
    /// Chunks this device rendered and merged.
    pub chunks: u32,
    /// Pixel-samples merged from this device.
    pub work: u64,
    /// Time spent inside `render_chunk`.
    pub busy: Duration,
    /// Why the device stopped early (it then took no more chunks), if it did.
    pub error: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct XpuRunStats {
    pub workers: Vec<XpuWorkerStats>,
    pub wall: Duration,
}

/// Lock-free chunk queue + master accumulator for one frame.
pub struct XpuScheduler {
    frame: XpuFrameDesc,
    chunks: Vec<WorkChunk>,
    /// Next never-claimed chunk (fetch_add cursor).
    next: AtomicUsize,
    /// Chunks handed back by a failed device; slow path only.
    retry: Mutex<Vec<usize>>,
    merged: Vec<AtomicBool>,
    merged_count: AtomicUsize,
    merged_work: AtomicU64,
    total_work: u64,
    /// Workers inside `run` currently holding (or about to claim) a chunk.
    in_flight: AtomicUsize,
    cancelled: AtomicBool,
    accum: XpuAccumulator,
}

/// Releases a claim in `run`: requeues the chunk unless it was merged (also on panic).
struct ClaimGuard<'a> {
    sched: &'a XpuScheduler,
    idx: usize,
}

impl Drop for ClaimGuard<'_> {
    fn drop(&mut self) {
        if !self.sched.merged[self.idx].load(Ordering::Acquire) {
            self.sched.retry.lock().unwrap_or_else(|e| e.into_inner()).push(self.idx);
        }
        self.sched.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

impl XpuScheduler {
    pub fn new(frame: XpuFrameDesc, layout: ChunkLayout) -> Result<Self, XpuError> {
        let chunks = plan_chunks(&frame, layout)?;
        Self::from_chunks(frame, chunks)
    }

    /// Uses a caller-made plan. Ids must equal positions and every chunk must lie in the frame.
    /// (Coverage is the caller's job; [`plan_chunks`] guarantees it.)
    pub fn from_chunks(frame: XpuFrameDesc, chunks: Vec<WorkChunk>) -> Result<Self, XpuError> {
        if frame.width == 0 || frame.height == 0 || frame.spp == 0 {
            return Err(XpuError::EmptyFrame);
        }
        if chunks.is_empty() {
            return Err(XpuError::BadLayout("no chunks".into()));
        }
        for (i, c) in chunks.iter().enumerate() {
            if c.id as usize != i {
                return Err(XpuError::BadLayout(format!("chunk at position {i} has id {}", c.id)));
            }
            if c.x0 >= c.x1 || c.y0 >= c.y1 || c.s0 >= c.s1 || c.x1 > frame.width || c.y1 > frame.height || c.s1 > frame.spp {
                return Err(XpuError::BadLayout(format!("chunk {i} is empty or outside the frame")));
            }
        }
        let total_work = chunks.iter().map(|c| c.work()).sum();
        Ok(Self {
            frame,
            merged: (0..chunks.len()).map(|_| AtomicBool::new(false)).collect(),
            chunks,
            next: AtomicUsize::new(0),
            retry: Mutex::new(Vec::new()),
            merged_count: AtomicUsize::new(0),
            merged_work: AtomicU64::new(0),
            total_work,
            in_flight: AtomicUsize::new(0),
            cancelled: AtomicBool::new(false),
            accum: XpuAccumulator::new(frame.width, frame.height),
        })
    }

    pub fn frame(&self) -> &XpuFrameDesc {
        &self.frame
    }
    pub fn chunks(&self) -> &[WorkChunk] {
        &self.chunks
    }
    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }
    pub fn accumulator(&self) -> &XpuAccumulator {
        &self.accum
    }

    fn claim_index(&self) -> Option<usize> {
        if self.cancelled.load(Ordering::Acquire) {
            return None;
        }
        // Fast path: one atomic add. Once past the end, the cursor only grows (harmless).
        let i = self.next.fetch_add(1, Ordering::AcqRel);
        if i < self.chunks.len() {
            return Some(i);
        }
        // Slow path: chunks a failed device gave back.
        let mut r = self.retry.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(i) = r.pop() {
            if !self.merged[i].load(Ordering::Acquire) {
                return Some(i);
            }
        }
        None
    }

    /// Takes the next chunk to render, or `None` when nothing is left (or after `cancel`).
    /// For drivers outside [`XpuScheduler::run`]: follow with `merge_chunk` or `requeue`.
    pub fn claim(&self) -> Option<WorkChunk> {
        self.claim_index().map(|i| self.chunks[i])
    }

    /// Gives a claimed chunk back (its device failed) so another device renders it.
    pub fn requeue(&self, chunk: &WorkChunk) {
        let i = chunk.id as usize;
        if i < self.chunks.len() && self.chunks[i] == *chunk && !self.merged[i].load(Ordering::Acquire) {
            self.retry.lock().unwrap_or_else(|e| e.into_inner()).push(i);
        }
    }

    /// Merges a finished chunk into the master accumulator. Thread-safe and lock-free.
    /// Rejects chunks this plan doesn't contain, wrong-sized buffers, and second merges.
    pub fn merge_chunk(&self, partial: &PartialFrame) -> Result<(), XpuError> {
        let id = partial.chunk.id;
        let i = id as usize;
        if i >= self.chunks.len() || self.chunks[i] != partial.chunk {
            return Err(XpuError::ForeignChunk(id));
        }
        self.accum.validate(partial)?;
        if self.merged[i].swap(true, Ordering::AcqRel) {
            return Err(XpuError::DuplicateChunk(id));
        }
        self.accum.add_unchecked(partial);
        self.merged_work.fetch_add(self.chunks[i].work(), Ordering::AcqRel);
        self.merged_count.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }

    pub fn merged_count(&self) -> usize {
        self.merged_count.load(Ordering::Acquire)
    }

    pub fn is_complete(&self) -> bool {
        self.merged_count() == self.chunks.len()
    }

    /// Merged fraction of all pixel-samples, 0..=1.
    pub fn progress(&self) -> f32 {
        (self.merged_work.load(Ordering::Acquire) as f64 / self.total_work.max(1) as f64) as f32
    }

    /// Ids of chunks not merged yet.
    pub fn missing_chunks(&self) -> Vec<u32> {
        self.merged
            .iter()
            .enumerate()
            .filter(|(_, m)| !m.load(Ordering::Acquire))
            .map(|(i, _)| i as u32)
            .collect()
    }

    /// Stops handing out chunks; workers finish the chunk they hold and return.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Mean linear ACEScg RGBA of everything merged so far (see [`XpuAccumulator::resolve_rgba`]).
    pub fn resolve(&self) -> Vec<[f32; 4]> {
        self.accum.resolve_rgba()
    }

    /// Renders the whole plan: one thread per worker, each pulling chunks at its own pace.
    /// A worker whose `render_chunk` errs (or panics, or returns a bad partial) gives its chunk
    /// back and stops; the others pick it up. Returns `Incomplete` if chunks are left unmerged.
    pub fn run(&self, workers: &mut [Box<dyn XpuWorker>]) -> Result<XpuRunStats, XpuError> {
        if workers.is_empty() {
            return Err(XpuError::NoWorkers);
        }
        let t0 = Instant::now();
        let stats: Vec<XpuWorkerStats> = std::thread::scope(|s| {
            let handles: Vec<_> = workers
                .iter_mut()
                .map(|w| {
                    let info = w.info().clone();
                    let h = s.spawn(move || self.worker_loop(w.as_mut()));
                    (info, h)
                })
                .collect();
            handles
                .into_iter()
                .map(|(info, h)| {
                    h.join().unwrap_or_else(|_| XpuWorkerStats {
                        device: info,
                        chunks: 0,
                        work: 0,
                        busy: Duration::ZERO,
                        error: Some("worker panicked".into()),
                    })
                })
                .collect()
        });
        let run = XpuRunStats { workers: stats, wall: t0.elapsed() };
        if self.is_complete() {
            Ok(run)
        } else {
            Err(XpuError::Incomplete { missing: self.missing_chunks() })
        }
    }

    fn worker_loop(&self, w: &mut dyn XpuWorker) -> XpuWorkerStats {
        let mut st = XpuWorkerStats {
            device: w.info().clone(),
            chunks: 0,
            work: 0,
            busy: Duration::ZERO,
            error: None,
        };
        loop {
            // Count ourselves in-flight BEFORE claiming, so an idle peer never sees
            // "nobody busy, retry empty" while we are between claim and requeue.
            self.in_flight.fetch_add(1, Ordering::AcqRel);
            if let Some(idx) = self.claim_index() {
                let guard = ClaimGuard { sched: self, idx };
                let chunk = self.chunks[idx];
                let t = Instant::now();
                let result = w.render_chunk(&self.frame, &chunk);
                st.busy += t.elapsed();
                let outcome = match result {
                    Ok(p) if p.chunk != chunk => Err(format!(
                        "returned chunk {} for chunk {}",
                        p.chunk.id, chunk.id
                    )),
                    Ok(p) => self.merge_chunk(&p).map_err(|e| e.to_string()),
                    Err(e) => Err(e),
                };
                drop(guard); // requeues on failure, then leaves in-flight
                match outcome {
                    Ok(()) => {
                        st.chunks += 1;
                        st.work += chunk.work();
                    }
                    Err(e) => {
                        st.error = Some(e);
                        return st;
                    }
                }
                continue;
            }
            let others = self.in_flight.fetch_sub(1, Ordering::AcqRel) - 1;
            if self.is_complete() || self.is_cancelled() {
                return st;
            }
            if others == 0 && self.retry.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
                // Nobody holds a chunk that could come back and nothing is queued: done
                // (if chunks are still missing, `run` reports Incomplete).
                return st;
            }
            // A peer may still fail and give its chunk back: wait briefly and look again.
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// LUNA-NEXT rank 16: AOV passes and deep samples merged across devices
// ---------------------------------------------------------------------------------------------
//
// A device that renders the slice [s0..s0 + n) hands back each AOV pass as the means of its n samples (renderer.rs
// read_aov; wavefront.slang wfResolveAovs) and its deep pixels as finished lists (read_deep_samples). The merged frame
// is the one-device frame of [0..spp):
//   - every numeric pass (colours, light groups, position, uv, AO, motion, the built-in diffuse / glossy / albedo /
//     normal) is the sample-weighted mean of the slices' means (sum n_d x mean_d / spp): a mean of means weighted by
//     their sample counts is the mean of all the samples;
//   - primMatDepthSc (8): x / y / z are sample 0's ids and depth, so the slice holding sample 0 (the lowest s0) gives
//     them; w (the shadow-catcher value, a mean) is weighted as the rest;
//   - cryptomatte (10..12): each slice's ranks (id, coverage mean) are pooled per pixel: one id's coverage is the
//     weighted sum of its slices' coverages, and the ranks keep the one-device order of first claim (slice by slice
//     in sample order, rank by rank inside a slice), at most two ranks per enabled slot;
//   - deep pixels: each slice's samples go back to raw accumulators (coverage and colour x n_d), samples of the slices
//     within deepEpsilon of one depth pool into one accumulator (the claim wfDeepClaim makes on one device), and the
//     merged accumulators / spp go through the same K = 8 insert as the GPU resolve (pixel_filter.slang
//     deepInsertSample, ported below), so the merged list obeys the same rules: sorted, never more than 8 samples,
//     nothing dropped.

/// wavefront.slang WF_AOV_PDS: sample 0's shown id (scene_geometry.rs number_ids), material index, hit distance; w = the shadow-catcher mean.
pub const AOV_PRIM_DEPTH_SC: u32 = 8;
/// wavefront.slang WF_AOV_CRYPTO0: the first of the three cryptomatte slots (two ranks each).
pub const AOV_CRYPTO0: u32 = 10;
pub const AOV_CRYPTO_SLOTS: u32 = 3;

/// How one AOV pass merges across slices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AovMerge {
    /// Every component is a mean over the pixel's samples.
    Mean,
    /// x / y / z come from the slice holding sample 0; w is a mean.
    FirstSample,
    /// Cryptomatte ranks (id bits, coverage mean, id bits, coverage mean).
    Crypto,
}

pub fn aov_merge_kind(aov_id: u32) -> AovMerge {
    if aov_id == AOV_PRIM_DEPTH_SC {
        AovMerge::FirstSample
    } else if (AOV_CRYPTO0..AOV_CRYPTO0 + AOV_CRYPTO_SLOTS).contains(&aov_id) {
        AovMerge::Crypto
    } else {
        AovMerge::Mean
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CryptoRank {
    /// (s0 of the slice, rank inside it): the order of first claim.
    first: (u32, u32),
    /// id + 1 (wavefront.slang: 0 = an empty rank).
    id: u32,
    /// Sum over slices of coverage mean x n.
    cov: f64,
}

/// The AOV passes of one multi-device frame, merged as the slices come in.
pub struct XpuAovMerger {
    px: usize,
    spp: u32,
    /// Mean passes: (aov id, px x 4 sums of mean x n).
    mean: Vec<(u32, Vec<f64>)>,
    /// primMatDepthSc: (lowest s0 seen, its x / y / z per pixel, w sums).
    first: Option<(u32, Vec<[f32; 3]>, Vec<f64>)>,
    /// Ranks available: 2 per consecutive enabled cryptomatte slot from AOV_CRYPTO0 (the shader stops at the first
    /// disabled one).
    crypto_ranks: u32,
    crypto: Vec<Vec<CryptoRank>>,
}

impl XpuAovMerger {
    /// `ids`: the AOV ids the devices render (the same on each: lib.rs mirrors the AOV mask).
    pub fn new(px: usize, spp: u32, ids: &[u32]) -> Self {
        let mut crypto_ranks = 0u32;
        while crypto_ranks / 2 < AOV_CRYPTO_SLOTS && ids.contains(&(AOV_CRYPTO0 + crypto_ranks / 2)) {
            crypto_ranks += 2;
        }
        let mean = ids
            .iter()
            .filter(|&&id| aov_merge_kind(id) == AovMerge::Mean)
            .map(|&id| (id, vec![0.0f64; px * 4]))
            .collect();
        let first = ids.contains(&AOV_PRIM_DEPTH_SC).then(|| (u32::MAX, vec![[0.0f32; 3]; px], vec![0.0f64; px]));
        let crypto = if crypto_ranks > 0 { vec![Vec::new(); px] } else { Vec::new() };
        Self { px, spp: spp.max(1), mean, first, crypto_ranks, crypto }
    }

    /// One slice's passes: (aov id, px x 4 means of its `n` samples). Ids the merger was not made for, and passes of
    /// the wrong size, are ignored.
    pub fn add_slice(&mut self, s0: u32, n: u32, passes: &[(u32, Vec<f32>)]) {
        let px = self.px;
        let nf = n as f64;
        let pass = |id: u32| passes.iter().find(|p| p.0 == id && p.1.len() >= px * 4).map(|p| &p.1[..px * 4]);
        for (id, sums) in self.mean.iter_mut() {
            if let Some(src) = pass(*id) {
                for (s, v) in sums.iter_mut().zip(src) {
                    if v.is_finite() {
                        *s += *v as f64 * nf;
                    }
                }
            }
        }
        if let (Some((best, xyz, w)), Some(src)) = (self.first.as_mut(), pass(AOV_PRIM_DEPTH_SC)) {
            let take = s0 < *best;
            if take {
                *best = s0;
            }
            for i in 0..px {
                if take {
                    xyz[i] = [src[i * 4], src[i * 4 + 1], src[i * 4 + 2]];
                }
                if src[i * 4 + 3].is_finite() {
                    w[i] += src[i * 4 + 3] as f64 * nf;
                }
            }
        }
        for r in 0..self.crypto_ranks {
            let Some(src) = pass(AOV_CRYPTO0 + r / 2) else { continue };
            let c = ((r & 1) * 2) as usize;
            for (i, ranks) in self.crypto.iter_mut().enumerate() {
                let id = src[i * 4 + c].to_bits();
                let cov = src[i * 4 + c + 1];
                if id == 0 || !cov.is_finite() {
                    continue;
                }
                match ranks.iter_mut().find(|e| e.id == id) {
                    Some(e) => {
                        e.cov += cov as f64 * nf;
                        e.first = e.first.min((s0, r));
                    }
                    None => ranks.push(CryptoRank { first: (s0, r), id, cov: cov as f64 * nf }),
                }
            }
        }
    }

    /// The merged passes (aov id, px x 4), as one device's read_aov would give them.
    pub fn resolve(&self) -> Vec<(u32, Vec<f32>)> {
        let px = self.px;
        let inv = 1.0 / self.spp as f64;
        let mut out: Vec<(u32, Vec<f32>)> =
            self.mean.iter().map(|(id, s)| (*id, s.iter().map(|v| (v * inv) as f32).collect())).collect();
        if let Some((_, xyz, w)) = self.first.as_ref() {
            let mut v = vec![0.0f32; px * 4];
            for i in 0..px {
                v[i * 4..i * 4 + 3].copy_from_slice(&xyz[i]);
                v[i * 4 + 3] = (w[i] * inv) as f32;
            }
            out.push((AOV_PRIM_DEPTH_SC, v));
        }
        if self.crypto_ranks > 0 {
            let slots = (self.crypto_ranks / 2) as usize;
            let mut v = vec![vec![0.0f32; px * 4]; slots];
            for (i, ranks) in self.crypto.iter().enumerate() {
                let mut sorted = ranks.clone();
                sorted.sort_by_key(|e| e.first);
                for (r, e) in sorted.iter().take(self.crypto_ranks as usize).enumerate() {
                    let (slot, c) = (r / 2, (r & 1) * 2);
                    v[slot][i * 4 + c] = f32::from_bits(e.id);
                    v[slot][i * 4 + c + 1] = (e.cov * inv) as f32;
                }
            }
            for (k, pass) in v.into_iter().enumerate() {
                out.push((AOV_CRYPTO0 + k as u32, pass));
            }
        }
        out
    }
}

/// pixel_filter.slang DEEP_MAX_SAMPLES and one DeepPixelList record (renderer.rs DEEP_RECORD_BYTES).
pub const DEEP_MAX: usize = 8;
pub const DEEP_RECORD: usize = 16 + DEEP_MAX * 32;

/// pixel_filter.slang DeepSample: depth range, coverage, colour premultiplied by it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeepSample {
    pub z_front: f32,
    pub z_back: f32,
    pub alpha: f32,
    pub rgb: [f32; 3],
}

/// pixel_filter.slang deepEpsilon.
pub fn deep_epsilon(z: f32) -> f32 {
    1e-4 * z.abs().max(1.0)
}

/// pixel_filter.slang deepOver: front over back (premultiplied), the depth range spanning both.
pub fn deep_over(f: DeepSample, b: DeepSample) -> DeepSample {
    let t = 1.0 - f.alpha;
    DeepSample {
        z_front: f.z_front.min(b.z_front),
        z_back: f.z_back.max(b.z_back).max(f.z_front.min(b.z_front)),
        alpha: (f.alpha + t * b.alpha).clamp(0.0, 1.0),
        rgb: [f.rgb[0] + t * b.rgb[0], f.rgb[1] + t * b.rgb[1], f.rgb[2] + t * b.rgb[2]],
    }
}

/// pixel_filter.slang deepInsertSample, line for line: the list stays sorted by z_front, holds at most DEEP_MAX
/// samples and drops nothing (a sample within deepEpsilon merges into the nearest; a full list merges its closest
/// adjacent pair, the new sample counted).
pub fn deep_insert(list: &mut Vec<DeepSample>, s: DeepSample) {
    let DeepSample { z_front, mut z_back, alpha, rgb } = s;
    if !z_front.is_finite() {
        return;
    }
    if !z_back.is_finite() {
        z_back = z_front;
    }
    if alpha.is_nan() || rgb.iter().any(|c| !c.is_finite()) {
        return;
    }
    let alpha = alpha.clamp(0.0, 1.0);
    if alpha <= 0.0 && rgb == [0.0; 3] {
        return;
    }
    let ns = DeepSample { z_front, z_back: z_back.max(z_front), alpha, rgb };
    list.truncate(DEEP_MAX);
    let eps = deep_epsilon(z_front);
    let mut near: Option<(usize, f32)> = None;
    for (i, e) in list.iter().enumerate() {
        let dz = (e.z_front - z_front).abs();
        if dz <= eps && near.map_or(true, |(_, d)| dz < d) {
            near = Some((i, dz));
        }
    }
    if let Some((i, _)) = near {
        let cur = list[i];
        list[i] = if z_front < cur.z_front { deep_over(ns, cur) } else { deep_over(cur, ns) };
        return;
    }
    let pos = list.iter().position(|e| e.z_front > z_front).unwrap_or(list.len());
    if list.len() < DEEP_MAX {
        list.insert(pos, ns);
        return;
    }
    // full: the virtual list existing[..pos], new, existing[pos..] (9 samples); merge its closest adjacent pair
    let zv = |k: usize| {
        if k < pos {
            list[k].z_front
        } else if k == pos {
            z_front
        } else {
            list[k - 1].z_front
        }
    };
    let mut best_k = 0usize;
    let mut best_gap = f32::MAX;
    for k in 0..DEEP_MAX {
        let gap = zv(k + 1) - zv(k);
        if gap < best_gap {
            best_gap = gap;
            best_k = k;
        }
    }
    if pos > 0 && best_k == pos - 1 {
        list[pos - 1] = deep_over(list[pos - 1], ns);
    } else if best_k == pos {
        list[pos] = deep_over(ns, list[pos]);
    } else if best_k < pos {
        let j = best_k;
        list[j] = deep_over(list[j], list[j + 1]);
        for i in j + 1..pos - 1 {
            list[i] = list[i + 1];
        }
        list[pos - 1] = ns;
    } else {
        let j = best_k - 1;
        list[j + 1] = deep_over(list[j], list[j + 1]);
        let mut i = j;
        while i > pos {
            list[i] = list[i - 1];
            i -= 1;
        }
        list[pos] = ns;
    }
}

fn f32_at(b: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// One DeepPixelList record (DEEP_RECORD bytes, std430) -> its samples.
pub fn deep_decode(rec: &[u8]) -> Vec<DeepSample> {
    let count = (u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]) as usize).min(DEEP_MAX);
    (0..count)
        .map(|k| {
            let o = 16 + k * 32;
            DeepSample {
                z_front: f32_at(rec, o),
                z_back: f32_at(rec, o + 4),
                alpha: f32_at(rec, o + 8),
                rgb: [f32_at(rec, o + 16), f32_at(rec, o + 20), f32_at(rec, o + 24)],
            }
        })
        .collect()
}

/// Samples -> one DeepPixelList record (unused samples and pads zero).
pub fn deep_encode(list: &[DeepSample], rec: &mut [u8]) {
    rec[..DEEP_RECORD].fill(0);
    let n = list.len().min(DEEP_MAX);
    rec[0..4].copy_from_slice(&(n as u32).to_le_bytes());
    for (k, s) in list.iter().take(n).enumerate() {
        let o = 16 + k * 32;
        for (j, v) in [s.z_front, s.z_back, s.alpha, 0.0, s.rgb[0], s.rgb[1], s.rgb[2], 0.0].iter().enumerate() {
            rec[o + j * 4..o + j * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
}

/// The deep pixels of one multi-device frame, merged as the slices come in.
pub struct XpuDeepMerger {
    px: usize,
    spp: u32,
    /// Per pixel: raw accumulators (alpha and rgb are sums of coverage / colour x samples), one per depth.
    raw: Vec<Vec<DeepSample>>,
}

impl XpuDeepMerger {
    pub fn new(px: usize, spp: u32) -> Self {
        Self { px, spp: spp.max(1), raw: vec![Vec::new(); px] }
    }

    /// One slice's deep records (px x DEEP_RECORD bytes, the lists of its `n` samples). A short buffer is ignored.
    pub fn add_slice(&mut self, n: u32, records: &[u8]) {
        if records.len() < self.px * DEEP_RECORD {
            return;
        }
        let nf = n as f32;
        for (i, acc) in self.raw.iter_mut().enumerate() {
            for s in deep_decode(&records[i * DEEP_RECORD..(i + 1) * DEEP_RECORD]) {
                if !s.z_front.is_finite() {
                    continue;
                }
                let eps = deep_epsilon(s.z_front);
                let near = acc
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| (e.z_front - s.z_front).abs() <= eps)
                    .min_by(|a, b| (a.1.z_front - s.z_front).abs().total_cmp(&(b.1.z_front - s.z_front).abs()))
                    .map(|(k, _)| k);
                let add = DeepSample { alpha: s.alpha * nf, rgb: s.rgb.map(|c| c * nf), ..s };
                match near {
                    Some(k) => {
                        let e = &mut acc[k];
                        e.z_front = e.z_front.min(add.z_front);
                        e.z_back = e.z_back.max(add.z_back);
                        e.alpha += add.alpha;
                        for c in 0..3 {
                            e.rgb[c] += add.rgb[c];
                        }
                    }
                    None => acc.push(add),
                }
            }
        }
    }

    /// The merged records (px x DEEP_RECORD bytes), as one device's read_deep_samples would give them.
    pub fn resolve(&self) -> Vec<u8> {
        let inv = 1.0 / self.spp as f32;
        let mut out = vec![0u8; self.px * DEEP_RECORD];
        for (i, acc) in self.raw.iter().enumerate() {
            let mut sorted = acc.clone();
            sorted.sort_by(|a, b| a.z_front.total_cmp(&b.z_front));
            let mut list = Vec::with_capacity(DEEP_MAX);
            for s in sorted {
                deep_insert(&mut list, DeepSample { alpha: s.alpha * inv, rgb: s.rgb.map(|c| c * inv), ..s });
            }
            deep_encode(&list, &mut out[i * DEEP_RECORD..(i + 1) * DEEP_RECORD]);
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::sync::Arc;

    /// Deterministic stand-in shading: depends on pixel and QMC point only.
    fn fake_radiance(x: u32, y: u32, s: u32, seed: u32) -> [f32; 3] {
        let [u, v] = qmc_sample_2d(x, y, s, seed);
        [
            0.25 + u * 0.75 + x as f32 * 0.003,
            (v * 7.0).sin().abs() * 2.0,
            u * v * 4.0 + y as f32 * 0.01,
        ]
    }

    fn render_fake(frame: &XpuFrameDesc, chunk: &WorkChunk) -> PartialFrame {
        let mut p = PartialFrame::new(*chunk);
        for y in chunk.y0..chunk.y1 {
            for x in chunk.x0..chunk.x1 {
                for s in chunk.s0..chunk.s1 {
                    p.accumulate(x, y, fake_radiance(x, y, s, frame.seed));
                }
            }
        }
        p
    }

    struct FakeWorker {
        info: XpuDeviceInfo,
        delay: Duration,
        fail_after: Option<u32>,
        done: u32,
        log: Option<Arc<Mutex<Vec<u32>>>>,
    }

    impl FakeWorker {
        fn new(index: u32, delay_ms: u64) -> Self {
            Self {
                info: XpuDeviceInfo::gpu(index, format!("fake-gpu-{index}"), [index as u8; 16]),
                delay: Duration::from_millis(delay_ms),
                fail_after: None,
                done: 0,
                log: None,
            }
        }
    }

    impl XpuWorker for FakeWorker {
        fn info(&self) -> &XpuDeviceInfo {
            &self.info
        }
        fn render_chunk(&mut self, frame: &XpuFrameDesc, chunk: &WorkChunk) -> Result<PartialFrame, String> {
            if let Some(n) = self.fail_after {
                if self.done >= n {
                    return Err("device lost".into());
                }
            }
            // Spin (not sleep): sleep granularity on Windows could equalise the two speeds.
            let t = Instant::now();
            while t.elapsed() < self.delay {
                std::hint::spin_loop();
            }
            self.done += 1;
            if let Some(l) = &self.log {
                l.lock().unwrap().push(chunk.id);
            }
            Ok(render_fake(frame, chunk))
        }
    }

    fn frame() -> XpuFrameDesc {
        XpuFrameDesc { width: 37, height: 23, spp: 16, seed: 7 }
    }

    fn single_device_sums(frame: XpuFrameDesc, layout: ChunkLayout) -> (Vec<i64>, Vec<u32>) {
        let sched = XpuScheduler::new(frame, layout).unwrap();
        let mut w: Vec<Box<dyn XpuWorker>> = vec![Box::new(FakeWorker::new(0, 0))];
        sched.run(&mut w).unwrap();
        (sched.accumulator().fixed_sums(), sched.accumulator().sample_counts())
    }

    fn check_coverage(frame: &XpuFrameDesc, chunks: &[WorkChunk]) {
        let mut hits = vec![0u32; frame.pixel_count() * frame.spp as usize];
        for c in chunks {
            for y in c.y0..c.y1 {
                for x in c.x0..c.x1 {
                    for s in c.s0..c.s1 {
                        hits[(y as usize * frame.width as usize + x as usize) * frame.spp as usize + s as usize] += 1;
                    }
                }
            }
        }
        assert!(hits.iter().all(|&h| h == 1), "every (pixel, sample) exactly once");
    }

    #[test]
    fn plans_are_deterministic_and_cover_exactly_once() {
        let f = frame();
        for layout in [
            ChunkLayout::Tiles { tile_w: 8, tile_h: 8 },
            ChunkLayout::Tiles { tile_w: 64, tile_h: 64 },
            ChunkLayout::SampleSlices { slice: 3 },
            ChunkLayout::TiledSlices { tile_w: 16, tile_h: 5, slice: 4 },
            ChunkLayout::GuidedSlices { workers: 3, min_slice: 1 },
        ] {
            let a = plan_chunks(&f, layout).unwrap();
            let b = plan_chunks(&f, layout).unwrap();
            assert_eq!(a, b);
            for (i, c) in a.iter().enumerate() {
                assert_eq!(c.id as usize, i);
            }
            check_coverage(&f, &a);
        }
    }

    #[test]
    fn guided_slices_shrink() {
        let f = XpuFrameDesc::new(4, 4, 256);
        let c = plan_chunks(&f, ChunkLayout::GuidedSlices { workers: 2, min_slice: 4 }).unwrap();
        assert_eq!(c[0].sample_count(), 64); // ceil(256 / 4)
        for pair in c.windows(2) {
            assert!(pair[1].sample_count() <= pair[0].sample_count());
            assert_eq!(pair[1].s0, pair[0].s1);
        }
        assert_eq!(c.last().unwrap().s1, 256);
        assert!(c.last().unwrap().sample_count() <= 4);
    }

    #[test]
    fn bad_plans_rejected() {
        assert_eq!(plan_chunks(&XpuFrameDesc::new(0, 4, 4), ChunkLayout::SampleSlices { slice: 1 }), Err(XpuError::EmptyFrame));
        assert!(matches!(plan_chunks(&frame(), ChunkLayout::SampleSlices { slice: 0 }), Err(XpuError::BadLayout(_))));
        assert!(matches!(plan_chunks(&frame(), ChunkLayout::Tiles { tile_w: 0, tile_h: 4 }), Err(XpuError::BadLayout(_))));
        assert!(matches!(plan_chunks(&frame(), ChunkLayout::GuidedSlices { workers: 0, min_slice: 1 }), Err(XpuError::BadLayout(_))));
    }

    #[test]
    fn concurrent_claims_never_duplicate_or_drop() {
        let f = XpuFrameDesc::new(64, 64, 8);
        let sched = XpuScheduler::new(f, ChunkLayout::TiledSlices { tile_w: 4, tile_h: 4, slice: 2 }).unwrap();
        let n = sched.chunk_count();
        let got: Vec<Vec<u32>> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..16)
                .map(|_| {
                    s.spawn(|| {
                        let mut mine = Vec::new();
                        while let Some(c) = sched.claim() {
                            mine.push(c.id);
                        }
                        mine
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut all: Vec<u32> = got.into_iter().flatten().collect();
        assert_eq!(all.len(), n);
        all.sort_unstable();
        assert_eq!(all, (0..n as u32).collect::<Vec<_>>());
    }

    #[test]
    fn multi_device_merge_is_bit_identical_to_single_device() {
        let f = frame();
        for layout in [
            ChunkLayout::Tiles { tile_w: 8, tile_h: 8 },
            ChunkLayout::SampleSlices { slice: 2 },
            ChunkLayout::TiledSlices { tile_w: 16, tile_h: 8, slice: 4 },
            ChunkLayout::GuidedSlices { workers: 4, min_slice: 1 },
        ] {
            let (ref_sums, ref_counts) = single_device_sums(f, layout);
            for _round in 0..4 {
                let sched = XpuScheduler::new(f, layout).unwrap();
                let log = Arc::new(Mutex::new(Vec::new()));
                let mut ws: Vec<Box<dyn XpuWorker>> = (0..6)
                    .map(|i| {
                        let mut w = FakeWorker::new(i, 0);
                        w.log = Some(log.clone());
                        Box::new(w) as Box<dyn XpuWorker>
                    })
                    .collect();
                let stats = sched.run(&mut ws).unwrap();
                assert!(sched.is_complete());
                assert_eq!(sched.progress(), 1.0);
                let ids = log.lock().unwrap().clone();
                assert_eq!(ids.len(), sched.chunk_count(), "no chunk rendered twice");
                assert_eq!(ids.iter().copied().collect::<HashSet<_>>().len(), sched.chunk_count());
                assert_eq!(stats.workers.iter().map(|w| w.chunks as usize).sum::<usize>(), sched.chunk_count());
                assert_eq!(sched.accumulator().fixed_sums(), ref_sums, "bit-exact parity ({layout:?})");
                assert_eq!(sched.accumulator().sample_counts(), ref_counts);
            }
        }
    }

    #[test]
    fn layouts_agree_and_match_plain_float_accumulation() {
        let f = frame();
        let a = XpuScheduler::new(f, ChunkLayout::Tiles { tile_w: 5, tile_h: 7 }).unwrap();
        let b = XpuScheduler::new(f, ChunkLayout::SampleSlices { slice: 1 }).unwrap();
        for s in [&a, &b] {
            let mut w: Vec<Box<dyn XpuWorker>> = vec![Box::new(FakeWorker::new(0, 0)), Box::new(FakeWorker::new(1, 0))];
            s.run(&mut w).unwrap();
        }
        let (ra, rb) = (a.resolve(), b.resolve());
        for y in 0..f.height {
            for x in 0..f.width {
                // Reference: straight f64 mean over every sample on one device.
                let mut m = [0f64; 3];
                for s in 0..f.spp {
                    let v = fake_radiance(x, y, s, f.seed);
                    for c in 0..3 {
                        m[c] += v[c] as f64;
                    }
                }
                let i = (y * f.width + x) as usize;
                for c in 0..3 {
                    let want = (m[c] / f.spp as f64) as f32;
                    assert!((ra[i][c] - want).abs() < 1e-5, "tiles px {x},{y}");
                    assert!((rb[i][c] - want).abs() < 1e-5, "slices px {x},{y}");
                }
                assert_eq!(ra[i][3], 1.0);
            }
        }
    }

    #[test]
    fn heterogeneous_devices_scale_with_speed() {
        let f = XpuFrameDesc::new(8, 8, 96);
        let sched = XpuScheduler::new(f, ChunkLayout::SampleSlices { slice: 1 }).unwrap();
        let mut ws: Vec<Box<dyn XpuWorker>> = vec![Box::new(FakeWorker::new(0, 1)), Box::new(FakeWorker::new(1, 8))];
        let stats = sched.run(&mut ws).unwrap();
        let fast = stats.workers[0].chunks;
        let slow = stats.workers[1].chunks;
        assert_eq!(fast + slow, 96);
        assert!(slow >= 1, "slow device still contributes");
        assert!(fast > slow * 2, "fast device takes most chunks: fast {fast}, slow {slow}");
        let (ref_sums, _) = single_device_sums(f, ChunkLayout::SampleSlices { slice: 1 });
        assert_eq!(sched.accumulator().fixed_sums(), ref_sums);
    }

    #[test]
    fn failed_device_hands_back_its_chunk() {
        let f = frame();
        let layout = ChunkLayout::Tiles { tile_w: 8, tile_h: 8 };
        let sched = XpuScheduler::new(f, layout).unwrap();
        let mut bad = FakeWorker::new(1, 1);
        bad.fail_after = Some(1);
        let mut ws: Vec<Box<dyn XpuWorker>> = vec![Box::new(FakeWorker::new(0, 2)), Box::new(bad)];
        let stats = sched.run(&mut ws).unwrap();
        assert!(stats.workers[1].error.is_some());
        assert!(stats.workers[1].chunks <= 1);
        let (ref_sums, _) = single_device_sums(f, layout);
        assert_eq!(sched.accumulator().fixed_sums(), ref_sums);
    }

    #[test]
    fn all_devices_failing_reports_incomplete() {
        let sched = XpuScheduler::new(frame(), ChunkLayout::SampleSlices { slice: 4 }).unwrap();
        let mut a = FakeWorker::new(0, 0);
        a.fail_after = Some(1);
        let mut b = FakeWorker::new(1, 0);
        b.fail_after = Some(0);
        let mut ws: Vec<Box<dyn XpuWorker>> = vec![Box::new(a), Box::new(b)];
        match sched.run(&mut ws) {
            Err(XpuError::Incomplete { missing }) => {
                assert!(!missing.is_empty());
                assert_eq!(missing.len() + sched.merged_count(), sched.chunk_count());
            }
            other => panic!("expected Incomplete, got {other:?}"),
        }
        assert!(sched.run(&mut []).is_err());
    }

    #[test]
    fn duplicate_and_foreign_chunks_rejected() {
        let f = frame();
        let sched = XpuScheduler::new(f, ChunkLayout::SampleSlices { slice: 8 }).unwrap();
        let c = sched.claim().unwrap();
        let p = render_fake(&f, &c);
        sched.merge_chunk(&p).unwrap();
        assert_eq!(sched.merge_chunk(&p), Err(XpuError::DuplicateChunk(c.id)));

        let mut foreign = sched.chunks()[1];
        foreign.s1 = 9;
        assert_eq!(sched.merge_chunk(&PartialFrame::new(foreign)), Err(XpuError::ForeignChunk(1)));

        let mut short = PartialFrame::new(sched.chunks()[1]);
        short.rgb_sum.pop();
        assert!(matches!(sched.merge_chunk(&short), Err(XpuError::PartialSize { .. })));
        // The rejected merge did not consume the chunk.
        sched.merge_chunk(&render_fake(&f, &sched.chunks()[1])).unwrap();
        assert!(sched.is_complete());
    }

    #[test]
    fn adaptive_sample_counts_and_nan_guard() {
        let f = XpuFrameDesc::new(2, 1, 4);
        let sched = XpuScheduler::new(f, ChunkLayout::SampleSlices { slice: 4 }).unwrap();
        let c = sched.chunks()[0];
        let mut p = PartialFrame::new(c);
        // Pixel 0 stopped after 2 samples (sum 3.0 → mean 1.5); pixel 1 produced a NaN.
        p.rgb_sum = vec![[3.0, 3.0, 3.0], [f32::NAN, 0.0, 0.0]];
        p.samples = Some(vec![2, 4]);
        sched.merge_chunk(&p).unwrap();
        assert_eq!(sched.accumulator().sample_counts(), vec![2, 0]);
        assert_eq!(sched.accumulator().pixel_mean(0, 0), [1.5, 1.5, 1.5]);
        assert_eq!(sched.accumulator().non_finite_count(), 1);
        assert_eq!(sched.resolve()[1], [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn cancel_stops_handing_out_chunks() {
        let sched = XpuScheduler::new(frame(), ChunkLayout::SampleSlices { slice: 1 }).unwrap();
        assert!(sched.claim().is_some());
        sched.cancel();
        assert!(sched.claim().is_none());
    }

    #[test]
    fn qmc_points_are_deterministic_and_in_range() {
        for s in [0u32, 1, 2, 1000, u32::MAX] {
            let a = qmc_sample_2d(3, 9, s, 42);
            assert_eq!(a, qmc_sample_2d(3, 9, s, 42));
            assert!(a[0] >= 0.0 && a[0] < 1.0 && a[1] >= 0.0 && a[1] < 1.0);
        }
        assert_ne!(qmc_sample_2d(3, 9, 0, 42), qmc_sample_2d(4, 9, 0, 42));
    }

    fn devices() -> Vec<XpuDeviceInfo> {
        let mut u1 = [0u8; 16];
        u1[0] = 0xab;
        u1[15] = 0x01;
        vec![
            XpuDeviceInfo::gpu(0, "RTX 4090", [0x11; 16]),
            XpuDeviceInfo::gpu(1, "RTX 3060", u1),
            XpuDeviceInfo::cpu("CPU"),
        ]
    }

    #[test]
    fn device_spec_parsing() {
        assert_eq!(DeviceSelection::parse("").unwrap(), DeviceSelection::Primary);
        assert_eq!(DeviceSelection::parse("  ALL ").unwrap(), DeviceSelection::All);
        assert_eq!(DeviceSelection::parse("primary").unwrap(), DeviceSelection::Primary);
        assert_eq!(
            DeviceSelection::parse("1, 0,,1,cpu").unwrap(),
            DeviceSelection::List(vec![DeviceSelector::Index(1), DeviceSelector::Index(0), DeviceSelector::Cpu])
        );
        let u = "ab000000-0000-0000-0000-000000000001";
        assert_eq!(
            DeviceSelection::parse(u).unwrap(),
            DeviceSelection::List(vec![DeviceSelector::Uuid(devices()[1].uuid)])
        );
        assert_eq!(
            DeviceSelection::parse(&format!("GPU-AB{}1", "0".repeat(29))).unwrap(),
            DeviceSelection::parse(&format!("{{{u}}}")).unwrap()
        );
        assert!(matches!(DeviceSelection::parse("gpu0"), Err(XpuError::BadDeviceSpec(_))));
        assert!(matches!(DeviceSelection::parse(","), Err(XpuError::BadDeviceSpec(_))));
        assert!(matches!(DeviceSelection::parse("99999999999"), Err(XpuError::BadDeviceSpec(_))));
        assert_eq!(devices()[1].uuid_string(), u);
    }

    #[test]
    fn device_selection_picks() {
        let d = devices();
        assert_eq!(DeviceSelection::All.select(&d).unwrap().len(), 3);
        assert_eq!(DeviceSelection::Primary.select(&d).unwrap()[0].name, "RTX 4090");
        assert_eq!(DeviceSelection::Primary.select(&d[2..]).unwrap()[0].kind, XpuDeviceKind::CpuEmbree);
        let l = DeviceSelection::parse("1,ab000000-0000-0000-0000-000000000001,cpu").unwrap().select(&d).unwrap();
        assert_eq!(l.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(), vec!["RTX 3060", "CPU"]);
        assert_eq!(DeviceSelection::parse("2").unwrap().select(&d), Err(XpuError::UnknownDevice("2".into())));
        assert_eq!(DeviceSelection::All.select(&[]), Err(XpuError::NoDevices));
    }

    #[test]
    fn aov_merge_weights_by_samples() {
        // 2 px; slice A = samples [0..3), slice B = [3..4)
        let ids = [4, AOV_PRIM_DEPTH_SC, AOV_CRYPTO0, AOV_CRYPTO0 + 1, 100];
        let mut m = XpuAovMerger::new(2, 4, &ids);
        let id = |n: u32| f32::from_bits(n);
        let a = vec![
            (4, vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            (AOV_PRIM_DEPTH_SC, vec![id(7), id(1), 5.0, 1.0, id(8), id(2), 6.0, 0.0]),
            (AOV_CRYPTO0, vec![id(11), 0.75, 0.0, 0.0, id(12), 1.0, 0.0, 0.0]),
            (AOV_CRYPTO0 + 1, vec![0.0; 8]),
            (100, vec![2.0; 8]),
        ];
        let b = vec![
            (4, vec![5.0, 5.0, 5.0, 1.0, 4.0, 4.0, 4.0, 4.0]),
            (AOV_PRIM_DEPTH_SC, vec![id(9), id(9), 9.0, 0.0, id(9), id(9), 9.0, 1.0]),
            (AOV_CRYPTO0, vec![id(13), 1.0, 0.0, 0.0, id(12), 1.0, 0.0, 0.0]),
            (AOV_CRYPTO0 + 1, vec![0.0; 8]),
            (100, vec![6.0; 8]),
        ];
        // the later slice arrives first: the merge must not depend on arrival order
        m.add_slice(3, 1, &b);
        m.add_slice(0, 3, &a);
        let out = m.resolve();
        let get = |k: u32| &out.iter().find(|p| p.0 == k).unwrap().1;
        assert_eq!(get(4), &vec![2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
        assert_eq!(get(100), &vec![3.0; 8]);
        let pds = get(AOV_PRIM_DEPTH_SC);
        assert_eq!((pds[0].to_bits(), pds[1].to_bits(), pds[2], pds[3]), (7, 1, 5.0, 0.75));
        assert_eq!((pds[4].to_bits(), pds[6], pds[7]), (8, 6.0, 0.25));
        let c0 = get(AOV_CRYPTO0);
        // px 0: id 11 (claimed first, 0.75 x 3 / 4) then id 13 (1 x 1 / 4); px 1: id 12 alone, full
        assert_eq!((c0[0].to_bits(), c0[1], c0[2].to_bits(), c0[3]), (11, 0.5625, 13, 0.25));
        assert_eq!((c0[4].to_bits(), c0[5], c0[6].to_bits(), c0[7]), (12, 1.0, 0, 0.0));
        assert_eq!(get(AOV_CRYPTO0 + 1), &vec![0.0; 8]);
    }

    #[test]
    fn crypto_ranks_stop_at_first_disabled_slot() {
        let m = XpuAovMerger::new(1, 1, &[AOV_CRYPTO0, AOV_CRYPTO0 + 2]);
        assert_eq!(m.crypto_ranks, 2);
        assert_eq!(XpuAovMerger::new(1, 1, &[AOV_CRYPTO0 + 1]).crypto_ranks, 0);
        assert_eq!(aov_merge_kind(9), AovMerge::Mean);
        assert_eq!(aov_merge_kind(12), AovMerge::Crypto);
        assert_eq!(aov_merge_kind(13), AovMerge::Mean);
    }

    fn ds(z: f32, a: f32, c: f32) -> DeepSample {
        DeepSample { z_front: z, z_back: z, alpha: a, rgb: [c; 3] }
    }

    fn flatten(list: &[DeepSample]) -> (f32, f32) {
        list.iter().fold((0.0, 0.0), |(c, a), s| (c + (1.0 - a) * s.rgb[0], a + (1.0 - a) * s.alpha))
    }

    #[test]
    fn deep_insert_never_drops_and_stays_sorted() {
        let mut l = Vec::new();
        for k in 0..12 {
            deep_insert(&mut l, ds(10.0 - k as f32 * 0.7, 0.1, 0.05));
        }
        assert_eq!(l.len(), DEEP_MAX);
        assert!(l.windows(2).all(|w| w[0].z_front <= w[1].z_front));
        // 12 samples of alpha 0.1 flatten to 1 - 0.9^12 whatever the merges
        assert!((flatten(&l).1 - (1.0 - 0.9f32.powi(12))).abs() < 1e-5);
        // within epsilon: merged, not added
        let n = l.len();
        let z = l[0].z_front + 1e-5;
        deep_insert(&mut l, ds(z, 0.0, 0.0));
        assert_eq!(l.len(), n);
    }

    #[test]
    fn deep_merge_matches_one_device() {
        // px 0: device A (3 samples) saw a surface at z 2 with full coverage; device B (1 sample) saw it at z 2 too
        // and a second surface at z 5. One device of 4 samples would hold z 2 at coverage 1 and z 5 at 1/4.
        let mut ra = vec![0u8; DEEP_RECORD];
        deep_encode(&[ds(2.0, 1.0, 0.5)], &mut ra);
        let mut rb = vec![0u8; DEEP_RECORD];
        deep_encode(&[ds(2.0 + 1e-5, 1.0, 0.5), ds(5.0, 1.0, 1.0)], &mut rb);
        let mut m = XpuDeepMerger::new(1, 4);
        m.add_slice(3, &ra);
        m.add_slice(1, &rb);
        m.add_slice(1, &[0u8; 4]); // short: ignored
        let l = deep_decode(&m.resolve());
        assert_eq!(l.len(), 2);
        assert!((l[0].z_front - 2.0).abs() < 1e-6 && (l[0].z_back - (2.0 + 1e-5)).abs() < 1e-6);
        assert!((l[0].alpha - 1.0).abs() < 1e-6 && (l[0].rgb[0] - 0.5).abs() < 1e-6);
        assert!((l[1].alpha - 0.25).abs() < 1e-6 && (l[1].rgb[2] - 0.25).abs() < 1e-6);
        let mut back = vec![0u8; DEEP_RECORD];
        deep_encode(&l, &mut back);
        assert_eq!(deep_decode(&back), l);
    }
}
