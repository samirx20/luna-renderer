//! Luna v3 M2 — Hardware-Independent VRAM Budget Law (4 GB -> 400 GB, never overflow).
//!
//! One pure function, [`plan`], turns the live VRAM figures of one GPU and the frame to render into a
//! [`VramPlan`]: how many wavefront paths the streaming path pool holds, how OIDN is tiled, how many path
//! guiding hash cells exist and how big the sparse virtual texture pool is. Nothing here touches Vulkan;
//! the caller feeds it `VkContext::vram_free_headroom()`, `VkContext::vram_safety_reserve()` and the SM
//! count, then allocates exactly what the plan says.
//!
//! # Units and words
//! * Every size is in **bytes** (`u64`); `MIB` = 2^20, `GIB` = 2^30.
//! * `free_headroom` = VRAM the driver budget still allows this process to allocate *now*
//!   (`VK_EXT_memory_budget` budget - usage), measured after the scene's geometry / BVH / dense textures
//!   are resident and **before** any of the four render-time budgets below are allocated.
//! * `reusable` (`M_reusable`) = bytes this renderer already holds from an earlier frame that the new plan
//!   may take over (the previous path pool, OIDN buffers, texture pool, guide table). They count as free.
//! * `safety_reserve` = bytes always left free for the OS compositor, the driver and other apps. Defaults to
//!   [`default_safety_reserve`], the same rule as `VkContext::vram_safety_reserve()` (total / 8 clamped to
//!   384 MiB .. 1 GiB).
//! * `available` = `free_headroom + reusable - safety_reserve` (saturating at 0). **Everything the plan
//!   allocates fits in `available`** ([`VramPlan::fits`]) except when the GPU is so full that even the
//!   minimum ring of [`PATH_GRANULE`] paths does not fit ([`VramPlan::starved`] and `fits() == false`).
//! * `total_pixels * total_spp` = the frame's whole work: `width * height * spp` path samples.
//!
//! # The law (roadmap 00, brief 03 §1)
//! ```text
//! M_pool = max(M_min, 0.65 * (vram_free_headroom + M_reusable - vram_safety_reserve - M_oidn_tile))
//! P      = M_pool / B_path, rounded down to a multiple of 65 536,
//!          clamped to [min(262 144, work), min(work, busy_paths(sm_count), max_buffer_paths)]
//! ```
//! with `M_min = min(262 144, cap) * B_path`. The texture pool and the guide table are carved out of the same
//! headroom *before* the law (they are subtracted next to `M_oidn_tile`), so the four budgets together never
//! exceed `available`. The remaining 35 % is slack for transient allocations (sort keys, staging, AOVs).
//!
//! Order of carving (each step only sees what the earlier ones left):
//! 1. `M_min` (the 262 144-path floor) is set aside first so the pool can always reach its floor.
//! 2. Sparse texture pool: tier target ([`texture_pool_target`]) clamped to half of what is left.
//! 3. Path guiding hash table: tier target cells ([`guide_cells_target`]), halved (power of two, never below
//!    [`GUIDE_MIN_CELLS`]) until it uses at most 1/16 of what is left; dropped to 0 (guiding off) otherwise.
//! 4. OIDN: one zero-copy tile on >= 12 GB GPUs when the full frame needs at most half of what is left; one
//!    staged tile when the frame fits in a quarter (no fixed ceiling: the VRAM decides); otherwise square tiles with
//!    [`OIDN_TILE_OVERLAP_PX`] overlap sized to that quarter (never below [`OIDN_MIN_TILE_EDGE`]).
//! 5. The path pool law on what remains.
//!
//! # Exceptions to the written law (on purpose)
//! * If `M_min` itself does not fit, the law's `max(M_min, ..)` would overflow VRAM. The plan then takes the
//!   largest multiple of [`PATH_GRANULE`] that fits (at least one granule) and sets `starved`.
//! * `P` is not rounded when it equals the frame's whole work (`width * height * spp`): a 4K frame at 1 spp
//!   is exactly 8 294 400 paths, and rounding down would leave a 37 K-path tail for a second refill round.

/// 2^20 bytes.
pub const MIB: u64 = 1 << 20;
/// 2^30 bytes.
pub const GIB: u64 = 1 << 30;

/// Pool sizes are multiples of this many paths (one `csWfRefill` dispatch granule).
pub const PATH_GRANULE: u64 = 65_536;
/// Pool floor in paths (brief 03 §1: `min(262_144, total_px * total_spp)`).
pub const MIN_POOL_PATHS: u64 = 262_144;
/// Most paths in flight a SM: 16 for each of the 2,048 threads it runs, but [`FEWEST_BUSY`] on any card and never more than
/// [`MOST_BUSY`]. More keep it no busier, a path that ends being begun anew at the next step, and each takes 280 bytes of
/// the card, which the process answers for as if it were its own (MEMORY.md): four million were 1.1 GB for a picture of
/// 800 x 587. Standard: Cycles' queue holds 16 states a thread, a million at least.
pub const PATHS_PER_SM: u64 = 32_768;
pub const FEWEST_BUSY: u64 = 1 << 20;
pub const MOST_BUSY: u64 = 1 << 22;
/// The paths that keep a card of `sm_count` SMs busy.
pub fn busy_paths(sm_count: u32) -> u64 {
    (sm_count as u64 * PATHS_PER_SM).clamp(FEWEST_BUSY, MOST_BUSY)
}
/// The most paths a pool can hold when each of its buffers must fit one storage-buffer descriptor of
/// `max_storage_buffer_range` bytes (`VkContext::max_storage_buffer_range`) and the pool's largest buffer takes
/// `largest_buffer_bytes_per_path` bytes a path. 0 when either is unknown (0): no buffer cap. This replaces the old
/// fixed 64 000 000-path ceiling: the device's own addressing limit is the only one.
pub fn max_buffer_paths(max_storage_buffer_range: u64, largest_buffer_bytes_per_path: u64) -> u64 {
    if max_storage_buffer_range == 0 || largest_buffer_bytes_per_path == 0 {
        return 0;
    }
    max_storage_buffer_range / largest_buffer_bytes_per_path
}
/// Share of the remaining headroom given to the path pool: 0.65 = 13 / 20 (integer math, no float drift).
pub const POOL_FRACTION_NUM: u64 = 13;
/// Denominator of [`POOL_FRACTION_NUM`].
pub const POOL_FRACTION_DEN: u64 = 20;
/// `B_path` default: path state + hit record + queue slots + fused shadow queue, bytes per active path.
/// Roadmap figures (1 M paths ~ 180 MB, 12 M ~ 2.2 GB, 64 M ~ 12 GB) all imply ~176-190 B.
pub const DEFAULT_BYTES_PER_PATH: u64 = 176;

/// Bytes per path guiding hash cell (guide.slang: 16 B header + 32 B per lobe incl. accumulators, 3 lobes
/// default -> 128 B; see its header comment). Rank 10: the hashed octree's finer cells are slots of the same table
/// (renderer.rs guide_max_depth sets how deep it may go for the table this plan gives), so it costs no extra bytes.
pub const GUIDE_CELL_BYTES: u64 = 128;
/// Smallest guide table worth building; below this guiding is switched off (`guide_cells == 0`).
pub const GUIDE_MIN_CELLS: u64 = 65_536;

/// OIDN device-side image planes per pixel: color, albedo, normal, output, each RGBA f32 = 4 x 16 B.
pub const OIDN_IO_BYTES_PER_PX: u64 = 64;
/// OIDN 2 UNet scratch per pixel of the tile being filtered (conservative estimate of the RT filter's
/// intermediate tensors at fp16, measured at ~1.3 GB for a 4K single tile).
pub const OIDN_SCRATCH_BYTES_PER_PX: u64 = 160;
/// Total OIDN bytes per pixel of a tile.
pub const OIDN_BYTES_PER_PX: u64 = OIDN_IO_BYTES_PER_PX + OIDN_SCRATCH_BYTES_PER_PX;
/// Overlap in pixels added on every side of an OIDN tile (UNet receptive field; seams vanish).
pub const OIDN_TILE_OVERLAP_PX: u32 = 32;
/// Tile cores are multiples of this many pixels.
pub const OIDN_TILE_ALIGN_PX: u32 = 16;
/// Smallest OIDN tile core edge in pixels.
pub const OIDN_MIN_TILE_EDGE: u32 = 256;
/// OIDN `maxMemoryMB` floor (the renderer's old smallest step).
pub const OIDN_MAX_MEM_MB_FLOOR: u64 = 128;
/// Nominal size from which OIDN runs as one zero-copy tile (when the frame fits).
pub const OIDN_ZERO_COPY_MIN_GIB: u64 = 12;

/// Sparse texture pool sizes are multiples of one 64 KiB sparse page (see `sparse_tex.rs`).
pub const TEXTURE_PAGE_BYTES: u64 = 65_536;

/// The rule `VkContext::vram_safety_reserve()` uses: total / 8, clamped to 384 MiB .. 1 GiB.
pub fn default_safety_reserve(total_vram: u64) -> u64 {
    (total_vram / 8).clamp(384 * MIB, GIB)
}

/// Marketing size in whole GiB: drivers report a "4 GB" card as 4 095 MiB or 3.9 GiB, a "24 GB" one as
/// 23.99 GiB. Rounds to the nearest GiB.
pub fn nominal_gib(total_vram: u64) -> u64 {
    (total_vram + GIB / 2) / GIB
}

/// GPU class by nominal VRAM. Sets the texture pool and guide table targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GpuTier {
    /// < 6 GB (RTX 3050 4 GB, GTX 1650).
    Entry,
    /// 6 .. < 12 GB (RTX 3060 8 GB, 4060).
    Mainstream,
    /// 12 .. < 24 GB (RTX 4070 12 GB, 4080 16 GB).
    High,
    /// 24 .. < 48 GB (RTX 3090 / 4090 / 5090).
    Enthusiast,
    /// >= 48 GB (RTX 6000 Ada 48 GB, A100 / H100 80 GB, B200 192 GB, 400 GB class).
    Datacenter,
}

impl GpuTier {
    pub fn from_total_vram(total_vram: u64) -> Self {
        match nominal_gib(total_vram) {
            0..=5 => GpuTier::Entry,
            6..=11 => GpuTier::Mainstream,
            12..=23 => GpuTier::High,
            24..=47 => GpuTier::Enthusiast,
            _ => GpuTier::Datacenter,
        }
    }
}

/// Sparse virtual texture pool target before clamping: 512 MiB on 4 GB, 1 GiB on 8 GB, 4 GiB on 12-16 GB,
/// `max(8 GiB, total / 8)` on >= 24 GB (8 GiB on a 4090, 10 GiB on 80 GB, 50 GiB on 400 GB).
pub fn texture_pool_target(total_vram: u64) -> u64 {
    match GpuTier::from_total_vram(total_vram) {
        GpuTier::Entry => 512 * MIB,
        GpuTier::Mainstream => GIB,
        GpuTier::High => 4 * GIB,
        GpuTier::Enthusiast | GpuTier::Datacenter => (8 * GIB).max(total_vram / 8),
    }
}

/// The least a streamed texture pool is made with.
pub const TEXTURE_POOL_MIN: u64 = 128 * MIB;

/// The pool's bytes when it is made (it keeps them for the session): the tier's target, or half of what `free_headroom`
/// leaves past the reserve and the path pool's floor where that is less, so the scene's geometry has room beside it.
pub fn texture_pool_for(total_vram: u64, free_headroom: u64) -> u64 {
    let spare = free_headroom.saturating_sub(default_safety_reserve(total_vram) + MIN_POOL_PATHS * DEFAULT_BYTES_PER_PATH);
    let t = (spare / 2).clamp(TEXTURE_POOL_MIN, texture_pool_target(total_vram));
    t - t % TEXTURE_PAGE_BYTES
}

/// Path guiding hash table target in cells (power of two): 256 K on 4 GB, 512 K on 8 GB, 1 M on 12-16 GB,
/// 2 M on >= 24 GB.
pub fn guide_cells_target(total_vram: u64) -> u64 {
    match GpuTier::from_total_vram(total_vram) {
        GpuTier::Entry => 262_144,
        GpuTier::Mainstream => 524_288,
        GpuTier::High => 1_048_576,
        GpuTier::Enthusiast | GpuTier::Datacenter => 2_097_152,
    }
}

// ---- Out-of-core geometry (LUNA-NEXT rank 4) ----
//
// A scene's vertex / UV / index arena is read by shading (a hit's normal, UVs, colour) and by BLAS builds; the BLAS
// itself holds its own copy of the positions. On a card too small for arena + BLAS + the render's floors, the arena
// lives in system RAM the GPU reads over PCIe (a host-visible, not device-local memory type: Redshift's and Arnold
// GPU's out-of-core geometry): each hit's few attribute reads cross the bus, and the VRAM it frees goes to the BLAS,
// the texture pool and the path pool. A scene that fits stays on the card (no slower).

/// BLAS bytes a triangle, compacted (NVIDIA / AMD drivers: ~40-60 B): the estimate the placement reserves.
pub const BLAS_BYTES_PER_TRI: u64 = 64;
/// Arenas smaller than this always stay on the card (nothing worth the bus).
pub const GEO_HOST_MIN_ARENA: u64 = 64 * MIB;

/// Where the geometry arena lives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeoPlace {
    /// Device-local VRAM (as before).
    Device,
    /// Host-visible system RAM the GPU reads in place.
    Host,
}

/// What [`geometry_place`] needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeoInputs {
    /// What the render needs besides (`VkContext::render_floor`).
    pub floor: u64,
    /// VRAM the driver budget still allows now, before the arena (`VkContext::vram_free_headroom`).
    pub free_headroom: u64,
    /// Bytes of the vertex, UV, index and strand segment arena.
    pub arena_bytes: u64,
    /// Triangles (and strand segments, a box each) the BLASes will hold.
    pub triangles: u64,
    /// System RAM the GPU can still map (`VkContext::host_heap_free`; 0 = unknown: the arena stays on the card).
    pub host_free: u64,
}

/// VRAM a render needs besides the scene: the safety reserve, the path pool's floor and the tier's texture pool.
/// `pool_held`: that pool is made already, so what is free is without it.
pub fn render_floor_bytes(total_vram: u64, pool_held: bool) -> u64 {
    let pool = if pool_held { 0 } else { texture_pool_target(total_vram) };
    default_safety_reserve(total_vram) + MIN_POOL_PATHS * DEFAULT_BYTES_PER_PATH + pool
}

/// Where the arena goes: on the card while arena + estimated BLAS + [`render_floor_bytes`] fit the free headroom,
/// else in system RAM when it has the arena and half again to spare, else on the card anyway (the build then says
/// it is out of memory, as before).
pub fn geometry_place(inp: &GeoInputs) -> GeoPlace {
    if inp.arena_bytes < GEO_HOST_MIN_ARENA {
        return GeoPlace::Device;
    }
    let need = inp.arena_bytes + inp.triangles * BLAS_BYTES_PER_TRI + inp.floor;
    if need <= inp.free_headroom {
        return GeoPlace::Device;
    }
    if inp.host_free >= inp.arena_bytes + inp.arena_bytes / 2 {
        GeoPlace::Host
    } else {
        GeoPlace::Device
    }
}

/// What [`plan`] needs. Build with [`BudgetInputs::new`] and change the public fields as needed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetInputs {
    /// Physical VRAM of the device, bytes (`VkContext::total_vram_bytes`).
    pub total_vram: u64,
    /// `VkContext::vram_free_headroom()`, bytes, measured before the render-time budgets exist.
    pub free_headroom: u64,
    /// `M_reusable`: bytes of earlier render-time allocations the new plan may take over.
    pub reusable: u64,
    /// `None` = [`default_safety_reserve`] of `total_vram`.
    pub safety_reserve: Option<u64>,
    /// Streaming multiprocessors / compute units. 0 = unknown (the SM cap is skipped).
    pub sm_count: u32,
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Samples per pixel of the whole frame.
    pub spp: u32,
    /// `B_path`, bytes per active path. Default [`DEFAULT_BYTES_PER_PATH`].
    pub bytes_per_path: u64,
    /// [`max_buffer_paths`] of the device: the most paths its storage buffers can address. 0 = unknown (no cap
    /// but the frame's work and the SM count).
    pub max_buffer_paths: u64,
    /// OIDN runs on this frame.
    pub denoise: bool,
    /// Path guiding runs on this frame (auto-on at >= 32 spp in the renderer; the caller decides).
    pub path_guiding: bool,
    /// The scene streams textures through the sparse pool.
    pub sparse_textures: bool,
}

impl BudgetInputs {
    /// Denoise, guiding and sparse textures on; no reusable bytes; default reserve and `B_path`.
    pub fn new(total_vram: u64, free_headroom: u64, sm_count: u32, width: u32, height: u32, spp: u32) -> Self {
        BudgetInputs {
            total_vram,
            free_headroom,
            reusable: 0,
            safety_reserve: None,
            sm_count,
            width,
            height,
            spp,
            bytes_per_path: DEFAULT_BYTES_PER_PATH,
            max_buffer_paths: 0,
            denoise: true,
            path_guiding: true,
            sparse_textures: true,
        }
    }
}

/// Why [`plan`] refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BudgetError {
    /// Width, height or spp is 0.
    EmptyFrame,
    /// `bytes_per_path` is 0.
    ZeroBytesPerPath,
}

impl std::fmt::Display for BudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BudgetError::EmptyFrame => write!(f, "frame width, height and spp must all be > 0"),
            BudgetError::ZeroBytesPerPath => write!(f, "bytes_per_path must be > 0"),
        }
    }
}

impl std::error::Error for BudgetError {}

/// How OIDN runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OidnMode {
    /// Denoising off for this frame.
    Off,
    /// One tile over the whole frame, sharing the renderer's Vulkan buffers (Win32 shared memory).
    SingleTileZeroCopy,
    /// One tile over the whole frame, staged through OIDN's own buffers.
    SingleTileStaged,
    /// `tiles_x * tiles_y` tiles, each `tile_w x tile_h` plus overlap.
    Tiled,
}

/// OIDN part of the plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OidnPlan {
    pub mode: OidnMode,
    /// Tile core width in pixels (the frame width for single-tile modes, 0 when off).
    pub tile_w: u32,
    /// Tile core height in pixels.
    pub tile_h: u32,
    /// Pixels added on every side of a tile core (0 for single-tile modes).
    pub overlap: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    /// Peak VRAM of one tile in flight: (core + overlap, clipped to the frame) pixels x [`OIDN_BYTES_PER_PX`].
    pub bytes: u64,
    /// Value for OIDN's `maxMemoryMB` (its scratch for one tile), clamped to 128 .. 8192.
    pub max_mem_mb: u32,
}

impl OidnPlan {
    fn off() -> Self {
        OidnPlan { mode: OidnMode::Off, tile_w: 0, tile_h: 0, overlap: 0, tiles_x: 0, tiles_y: 0, bytes: 0, max_mem_mb: 0 }
    }
}

/// The result of [`plan`]: four render-time budgets that together fit in `available`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VramPlan {
    pub tier: GpuTier,
    /// Safety reserve used, bytes.
    pub safety_reserve: u64,
    /// `free_headroom + reusable - safety_reserve`, bytes (saturating).
    pub available: u64,
    /// Sparse virtual texture pool, bytes (a multiple of [`TEXTURE_PAGE_BYTES`]; 0 when not streaming).
    pub texture_pool_bytes: u64,
    /// Path guiding hash table cells (power of two, or 0 = guiding off for lack of room / not requested).
    pub guide_cells: u64,
    /// `guide_cells * GUIDE_CELL_BYTES`.
    pub guide_bytes: u64,
    pub oidn: OidnPlan,
    /// `M_min` in bytes: the pool floor (`min(262 144, path_cap) * B_path`).
    pub pool_min_bytes: u64,
    /// `M_pool` in bytes as the law defines it (may exceed what fits when `starved`).
    pub pool_law_bytes: u64,
    /// `min(work, busy_paths(sm_count), max_buffer_paths)`: most paths the pool may hold.
    pub path_cap: u64,
    /// `P`: active path slots in the streaming pool.
    pub active_paths: u64,
    /// `active_paths * B_path`, bytes actually allocated for the pool.
    pub path_pool_bytes: u64,
    /// The pool floor did not fit: `active_paths` was cut below it to fit (see module docs).
    pub starved: bool,
}

impl VramPlan {
    /// Bytes the plan allocates: texture pool + guide table + one OIDN tile + path pool.
    pub fn total_bytes(&self) -> u64 {
        self.texture_pool_bytes + self.guide_bytes + self.oidn.bytes + self.path_pool_bytes
    }

    /// Everything the plan allocates fits in `available` (headroom + reusable - reserve).
    pub fn fits(&self) -> bool {
        self.total_bytes() <= self.available
    }
}

fn mul_frac(x: u64, num: u64, den: u64) -> u64 {
    ((x as u128 * num as u128) / den as u128) as u64
}

fn ceil_div(a: u64, b: u64) -> u64 {
    a.div_ceil(b)
}

fn isqrt(n: u64) -> u64 {
    let mut r = (n as f64).sqrt() as u64;
    while r > 0 && r.saturating_mul(r) > n {
        r -= 1;
    }
    while (r + 1).saturating_mul(r + 1) <= n {
        r += 1;
    }
    r
}

/// OIDN plan for a `width x height` frame given `room` bytes left after the pool floor, texture pool and
/// guide table.
pub fn plan_oidn(total_vram: u64, width: u32, height: u32, room: u64) -> OidnPlan {
    let px = width as u64 * height as u64;
    let full = px * OIDN_BYTES_PER_PX;
    let mem_mb = |tile_px: u64| -> u32 {
        ceil_div(tile_px * OIDN_SCRATCH_BYTES_PER_PX, MIB).clamp(OIDN_MAX_MEM_MB_FLOOR, u32::MAX as u64) as u32
    };
    let single = |mode: OidnMode| OidnPlan {
        mode,
        tile_w: width,
        tile_h: height,
        overlap: 0,
        tiles_x: 1,
        tiles_y: 1,
        bytes: full,
        max_mem_mb: mem_mb(px),
    };
    if nominal_gib(total_vram) >= OIDN_ZERO_COPY_MIN_GIB && full <= room / 2 {
        return single(OidnMode::SingleTileZeroCopy);
    }
    let tile_budget = room / 4;
    if full <= tile_budget {
        return single(OidnMode::SingleTileStaged);
    }
    let ov = OIDN_TILE_OVERLAP_PX as u64;
    let edge_with_overlap = isqrt(tile_budget / OIDN_BYTES_PER_PX);
    let mut core = edge_with_overlap.saturating_sub(2 * ov);
    core -= core % OIDN_TILE_ALIGN_PX as u64;
    let core = core.max(OIDN_MIN_TILE_EDGE as u64);
    let tile_w = core.min(width as u64);
    let tile_h = core.min(height as u64);
    let tiles_x = ceil_div(width as u64, tile_w);
    let tiles_y = ceil_div(height as u64, tile_h);
    if tiles_x * tiles_y == 1 {
        // The minimum edge already covers the frame.
        return single(OidnMode::SingleTileStaged);
    }
    let in_w = (tile_w + 2 * ov).min(width as u64);
    let in_h = (tile_h + 2 * ov).min(height as u64);
    let tile_px = in_w * in_h;
    OidnPlan {
        mode: OidnMode::Tiled,
        tile_w: tile_w as u32,
        tile_h: tile_h as u32,
        overlap: OIDN_TILE_OVERLAP_PX,
        tiles_x: tiles_x as u32,
        tiles_y: tiles_y as u32,
        bytes: tile_px * OIDN_BYTES_PER_PX,
        max_mem_mb: mem_mb(tile_px),
    }
}

/// Apply the VRAM budget law. See the module docs for the exact order and rules.
pub fn plan(inp: &BudgetInputs) -> Result<VramPlan, BudgetError> {
    if inp.width == 0 || inp.height == 0 || inp.spp == 0 {
        return Err(BudgetError::EmptyFrame);
    }
    if inp.bytes_per_path == 0 {
        return Err(BudgetError::ZeroBytesPerPath);
    }
    let b = inp.bytes_per_path;
    let tier = GpuTier::from_total_vram(inp.total_vram);
    let reserve = inp.safety_reserve.unwrap_or_else(|| default_safety_reserve(inp.total_vram));
    let available = inp.free_headroom.saturating_add(inp.reusable).saturating_sub(reserve);

    // Caps on P.
    let work = inp.width as u64 * inp.height as u64 * inp.spp as u64;
    let mut path_cap = work;
    if inp.max_buffer_paths > 0 {
        path_cap = path_cap.min(inp.max_buffer_paths);
    }
    if inp.sm_count > 0 {
        path_cap = path_cap.min(busy_paths(inp.sm_count));
    }
    let floor_paths = MIN_POOL_PATHS.min(path_cap);
    let pool_min_bytes = floor_paths * b;

    // 1. Set the pool floor aside.
    let spare = available.saturating_sub(pool_min_bytes);

    // 2. Sparse texture pool.
    let texture_pool_bytes = if inp.sparse_textures {
        let t = texture_pool_target(inp.total_vram).min(spare / 2);
        t - t % TEXTURE_PAGE_BYTES
    } else {
        0
    };
    let left = spare - texture_pool_bytes;

    // 3. Guide table.
    let guide_cells = if inp.path_guiding {
        let allow = left / 16;
        let mut cells = guide_cells_target(inp.total_vram);
        while cells * GUIDE_CELL_BYTES > allow && cells > GUIDE_MIN_CELLS {
            cells /= 2;
        }
        if cells * GUIDE_CELL_BYTES > allow {
            0
        } else {
            cells
        }
    } else {
        0
    };
    let guide_bytes = guide_cells * GUIDE_CELL_BYTES;
    let left = left - guide_bytes;

    // 4. OIDN.
    let oidn = if inp.denoise { plan_oidn(inp.total_vram, inp.width, inp.height, left) } else { OidnPlan::off() };

    // 5. The law.
    let base = available.saturating_sub(texture_pool_bytes + guide_bytes + oidn.bytes);
    let pool_law_bytes = pool_min_bytes.max(mul_frac(base, POOL_FRACTION_NUM, POOL_FRACTION_DEN));

    let (active_paths, starved) = if pool_min_bytes > base {
        // Floor does not fit: largest whole granule count that does (at least one granule).
        let fit = (base / b) / PATH_GRANULE * PATH_GRANULE;
        (fit.max(PATH_GRANULE).min(path_cap), true)
    } else {
        let mut p = (pool_law_bytes / b).clamp(floor_paths, path_cap);
        if p != work {
            p -= p % PATH_GRANULE;
            // floor_paths is a granule multiple unless it equals the whole work (then p == work above).
            p = p.max(floor_paths);
        }
        (p, false)
    };

    Ok(VramPlan {
        tier,
        safety_reserve: reserve,
        available,
        texture_pool_bytes,
        guide_cells,
        guide_bytes,
        oidn,
        pool_min_bytes,
        pool_law_bytes,
        path_cap,
        active_paths,
        path_pool_bytes: active_paths * b,
        starved,
    })
}
