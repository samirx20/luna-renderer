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
//! Merging: every chunk hands back the **sum** (not the mean) of the linear Rec.709 radiance of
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
    /// Row-major over the chunk rectangle: the SUM of linear Rec.709 radiance of every sample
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

    /// Mean linear Rec.709 radiance of pixel `(x, y)` (0 if it has no samples yet).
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

    /// Mean linear Rec.709 RGBA, row-major, y down; alpha 1 where a pixel has samples, else 0.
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

    /// Mean linear Rec.709 RGBA of everything merged so far (see [`XpuAccumulator::resolve_rgba`]).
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
/// wavefront.slang WF_AOV_LG_REST: the light in none of the asked light groups; and how many such fixed passes there are.
pub const AOV_LG_REST: u32 = 13;
pub const AOV_COUNT: u32 = 14;
/// The first of the passes counted by what was asked for: each light group, then each material pass (AOV output blocks).
pub const AOV_EXTRA: u32 = 200;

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
