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
//!          clamped to [min(262 144, work), min(work, sm_count * 262 144, max_buffer_paths)]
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
/// Most paths one SM keeps in flight before sorting stops being L2-friendly.
pub const PATHS_PER_SM: u64 = 262_144;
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
    pub total_vram: u64,
    /// VRAM the driver budget still allows now, before the arena (`VkContext::vram_free_headroom`).
    pub free_headroom: u64,
    /// Bytes of the vertex, UV, index and strand segment arena.
    pub arena_bytes: u64,
    /// Triangles (and strand segments, a box each) the BLASes will hold.
    pub triangles: u64,
    /// System RAM the GPU can still map (`VkContext::host_heap_free`; 0 = unknown: the arena stays on the card).
    pub host_free: u64,
    /// `ROSTRUM_RT_GEO_HOST=1|0` forces one place.
    pub forced: Option<GeoPlace>,
}

/// VRAM a render needs besides the scene: the safety reserve, the path pool's floor and the tier's texture pool.
pub fn render_floor_bytes(total_vram: u64) -> u64 {
    default_safety_reserve(total_vram) + MIN_POOL_PATHS * DEFAULT_BYTES_PER_PATH + texture_pool_target(total_vram)
}

/// Where the arena goes: on the card while arena + estimated BLAS + [`render_floor_bytes`] fit the free headroom,
/// else in system RAM when it has the arena and half again to spare, else on the card anyway (the build then says
/// it is out of memory, as before).
pub fn geometry_place(inp: &GeoInputs) -> GeoPlace {
    if let Some(f) = inp.forced {
        return f;
    }
    if inp.arena_bytes < GEO_HOST_MIN_ARENA {
        return GeoPlace::Device;
    }
    let need = inp.arena_bytes + inp.triangles * BLAS_BYTES_PER_TRI + render_floor_bytes(inp.total_vram);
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

    pub fn tile_count(&self) -> u32 {
        self.tiles_x * self.tiles_y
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
    /// `min(work, sm_count * 262 144, 64 000 000)`: most paths the pool may hold.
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
        path_cap = path_cap.min(inp.sm_count as u64 * PATHS_PER_SM);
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

#[cfg(test)]
mod tests {
    use super::*;

    // Reported sizes as drivers give them (a little under the marketing number).
    const VRAM_4G: u64 = 4095 * MIB;
    const VRAM_8G: u64 = 8188 * MIB;
    const VRAM_12G: u64 = 12_282 * MIB;
    const VRAM_16G: u64 = 16_376 * MIB;
    const VRAM_24G: u64 = 24_564 * MIB;
    const VRAM_48G: u64 = 49_140 * MIB;
    const VRAM_80G: u64 = 81_559 * MIB;
    const VRAM_192G: u64 = 192 * GIB;
    const VRAM_400G: u64 = 400 * GIB;

    fn check_invariants(inp: &BudgetInputs, p: &VramPlan) {
        let work = inp.width as u64 * inp.height as u64 * inp.spp as u64;
        // every cap
        assert!(p.active_paths <= work, "P {} > work {}", p.active_paths, work);
        assert!(p.active_paths <= p.path_cap);
        if inp.max_buffer_paths > 0 {
            assert!(p.active_paths <= inp.max_buffer_paths);
        }
        if inp.sm_count > 0 {
            assert!(p.active_paths <= inp.sm_count as u64 * PATHS_PER_SM);
        }
        assert!(p.active_paths > 0);
        if p.active_paths != work {
            assert_eq!(p.active_paths % PATH_GRANULE, 0, "P {} not a granule multiple", p.active_paths);
        }
        assert_eq!(p.path_pool_bytes, p.active_paths * inp.bytes_per_path);
        if !p.starved {
            assert!(p.active_paths >= MIN_POOL_PATHS.min(p.path_cap));
            assert!(p.path_pool_bytes <= p.pool_law_bytes);
            assert!(p.fits(), "plan overflows: {} > {} ({p:?})", p.total_bytes(), p.available);
        }
        assert_eq!(p.texture_pool_bytes % TEXTURE_PAGE_BYTES, 0);
        assert!(p.texture_pool_bytes <= texture_pool_target(inp.total_vram));
        assert!(p.guide_cells == 0 || p.guide_cells.is_power_of_two());
        assert!(p.guide_cells <= guide_cells_target(inp.total_vram));
        assert!(p.oidn.mode == OidnMode::Off || p.oidn.max_mem_mb as u64 >= OIDN_MAX_MEM_MB_FLOOR);
        if p.oidn.mode == OidnMode::Tiled {
            assert!(p.oidn.tile_count() > 1);
            assert!(p.oidn.tiles_x as u64 * p.oidn.tile_w as u64 >= inp.width as u64);
            assert!(p.oidn.tiles_y as u64 * p.oidn.tile_h as u64 >= inp.height as u64);
            assert_eq!(p.oidn.tile_w % OIDN_TILE_ALIGN_PX, 0);
        }
    }

    fn plan_ok(inp: &BudgetInputs) -> VramPlan {
        let p = plan(inp).expect("plan");
        check_invariants(inp, &p);
        p
    }

    #[test]
    fn reserve_matches_vk_ctx_rule() {
        assert_eq!(default_safety_reserve(VRAM_4G), VRAM_4G / 8); // 511.875 MiB
        assert_eq!(default_safety_reserve(2 * GIB), 384 * MIB);
        assert_eq!(default_safety_reserve(VRAM_24G), GIB);
        assert_eq!(default_safety_reserve(VRAM_400G), GIB);
    }

    #[test]
    fn tiers_from_reported_sizes() {
        assert_eq!(GpuTier::from_total_vram(VRAM_4G), GpuTier::Entry);
        assert_eq!(GpuTier::from_total_vram(VRAM_8G), GpuTier::Mainstream);
        assert_eq!(GpuTier::from_total_vram(VRAM_12G), GpuTier::High);
        assert_eq!(GpuTier::from_total_vram(VRAM_16G), GpuTier::High);
        assert_eq!(GpuTier::from_total_vram(VRAM_24G), GpuTier::Enthusiast);
        assert_eq!(GpuTier::from_total_vram(VRAM_48G), GpuTier::Datacenter);
        assert_eq!(GpuTier::from_total_vram(VRAM_400G), GpuTier::Datacenter);
        assert_eq!(texture_pool_target(VRAM_4G), 512 * MIB);
        assert_eq!(texture_pool_target(VRAM_24G), 8 * GIB);
        assert_eq!(texture_pool_target(VRAM_400G), 50 * GIB);
        assert_eq!(guide_cells_target(VRAM_4G), 262_144);
        assert_eq!(guide_cells_target(VRAM_24G), 2_097_152);
        assert_eq!(guide_cells_target(VRAM_80G), 2_097_152);
    }

    #[test]
    fn empty_frame_and_zero_path_bytes_rejected() {
        assert_eq!(plan(&BudgetInputs::new(VRAM_4G, GIB, 16, 0, 1080, 64)), Err(BudgetError::EmptyFrame));
        assert_eq!(plan(&BudgetInputs::new(VRAM_4G, GIB, 16, 1920, 1080, 0)), Err(BudgetError::EmptyFrame));
        let mut i = BudgetInputs::new(VRAM_4G, GIB, 16, 1920, 1080, 64);
        i.bytes_per_path = 0;
        assert_eq!(plan(&i), Err(BudgetError::ZeroBytesPerPath));
    }

    /// RTX 3050 Laptop 4 GB (16 SMs), heavy scene already resident: 1200 MiB free headroom.
    #[test]
    fn rtx3050_4gb_1080p_heavy_scene() {
        let inp = BudgetInputs::new(VRAM_4G, 1200 * MIB, 16, 1920, 1080, 256);
        let p = plan_ok(&inp);
        assert_eq!(p.tier, GpuTier::Entry);
        assert!(!p.starved);
        assert!(p.fits());
        // roadmap: 512 K - 1 M paths (~100-180 MB) on 4 GB
        assert!((524_288..=1_048_576).contains(&p.active_paths), "P = {}", p.active_paths);
        assert!(p.path_pool_bytes <= 180 * MIB);
        assert!(p.texture_pool_bytes > 256 * MIB && p.texture_pool_bytes <= 512 * MIB);
        assert!(p.guide_cells >= GUIDE_MIN_CELLS);
        assert_eq!(p.oidn.mode, OidnMode::Tiled, "1080p OIDN is tiled under 4 GB pressure");
    }

    /// Same GPU, light scene (~1.9 GiB free): full 512 MiB texture pool and 256 K guide cells.
    #[test]
    fn rtx3050_4gb_1080p_light_scene_full_targets() {
        let inp = BudgetInputs::new(VRAM_4G, 1946 * MIB, 16, 1920, 1080, 256);
        let p = plan_ok(&inp);
        assert!(!p.starved);
        assert!(p.fits());
        assert_eq!(p.texture_pool_bytes, 512 * MIB);
        assert_eq!(p.guide_cells, 262_144);
        assert!(p.active_paths <= 16 * PATHS_PER_SM);
        assert_ne!(p.oidn.mode, OidnMode::SingleTileZeroCopy, "no zero-copy OIDN below 12 GB");
    }

    #[test]
    fn rtx3050_4gb_4k_tiles_oidn_and_fits() {
        let inp = BudgetInputs::new(VRAM_4G, 1200 * MIB, 16, 3840, 2160, 256);
        let p = plan_ok(&inp);
        assert!(!p.starved);
        assert!(p.fits());
        assert!((524_288..=1_048_576).contains(&p.active_paths), "P = {}", p.active_paths);
        assert_eq!(p.oidn.mode, OidnMode::Tiled);
        assert!(p.oidn.tile_count() >= 2);
        // one 4K tile at once would be 3840*2160*224 B = 1.73 GiB: the tile must be far smaller
        assert!(p.oidn.bytes < 3840 * 2160 * OIDN_BYTES_PER_PX / 2);
        assert!(p.active_paths >= MIN_POOL_PATHS);
    }

    #[test]
    fn rtx3050_4gb_nearly_full_still_fits() {
        // Only 700 MiB free: 188 MiB above the reserve. Budgets shrink, nothing overflows.
        let inp = BudgetInputs::new(VRAM_4G, 700 * MIB, 16, 3840, 2160, 1024);
        let p = plan_ok(&inp);
        assert!(!p.starved);
        assert!(p.fits());
        assert!(p.active_paths >= MIN_POOL_PATHS && p.active_paths <= 2 * MIN_POOL_PATHS);
        assert!(p.texture_pool_bytes < 512 * MIB);
        assert_eq!(p.oidn.mode, OidnMode::Tiled);
    }

    #[test]
    fn starved_gpu_never_takes_the_floor_blindly() {
        // 40 MiB above the reserve: the 262 144-path floor (44 MiB) cannot fit.
        let inp = BudgetInputs::new(VRAM_4G, 512 * MIB + 40 * MIB, 16, 1920, 1080, 64);
        let p = plan(&inp).unwrap();
        assert!(p.starved);
        assert!(p.active_paths >= PATH_GRANULE);
        assert!(p.active_paths < MIN_POOL_PATHS);
        assert_eq!(p.active_paths % PATH_GRANULE, 0);
        assert_eq!(p.pool_law_bytes, p.pool_min_bytes);
        // whatever the pool got fits beside the other budgets once they are smaller than it
        assert!(p.path_pool_bytes <= p.available);
    }

    #[test]
    fn rtx4070_12gb_zero_copy_oidn_and_mid_pool() {
        // 46 SMs, 8.5 GiB free after the scene.
        let inp = BudgetInputs::new(VRAM_12G, 8704 * MIB, 46, 3840, 2160, 256);
        let p = plan_ok(&inp);
        assert_eq!(p.tier, GpuTier::High);
        assert_eq!(p.oidn.mode, OidnMode::SingleTileZeroCopy);
        assert_eq!(p.oidn.tile_count(), 1);
        assert_eq!(p.guide_cells, 1_048_576);
        assert!(p.texture_pool_bytes > 3 * GIB && p.texture_pool_bytes <= 4 * GIB);
        // roadmap: 4 M - 12 M paths on 12-24 GB
        assert!((4_000_000..=12_058_624).contains(&p.active_paths), "P = {}", p.active_paths);
    }

    #[test]
    fn rtx4090_24gb_full_budgets_and_sm_cap() {
        // 128 SMs, ~19 GiB free after a 4 GiB scene.
        let inp = BudgetInputs::new(VRAM_24G, 19 * GIB, 128, 3840, 2160, 1024);
        let p = plan_ok(&inp);
        assert_eq!(p.tier, GpuTier::Enthusiast);
        assert_eq!(p.oidn.mode, OidnMode::SingleTileZeroCopy);
        assert_eq!(p.guide_cells, 2_097_152);
        assert_eq!(p.texture_pool_bytes, 8 * GIB);
        assert!(p.active_paths >= 4_000_000);
        assert!(p.active_paths <= 128 * PATHS_PER_SM);
        assert!(p.path_pool_bytes <= 6 * GIB);
    }

    #[test]
    fn rtx4090_one_spp_pool_is_exactly_the_frame() {
        let inp = BudgetInputs::new(VRAM_24G, 19 * GIB, 128, 3840, 2160, 1);
        let p = plan_ok(&inp);
        assert_eq!(p.path_cap, 8_294_400);
        assert_eq!(p.active_paths, 8_294_400, "whole frame in flight, not rounded down");
    }

    #[test]
    fn tiny_frame_pool_never_exceeds_work() {
        let inp = BudgetInputs::new(VRAM_24G, 19 * GIB, 128, 64, 64, 4);
        let p = plan_ok(&inp);
        assert_eq!(p.active_paths, 16_384);
        assert_eq!(p.path_pool_bytes, 16_384 * DEFAULT_BYTES_PER_PATH);
    }

    #[test]
    fn datacenter_48_to_400gb_respects_every_cap() {
        // (total, free, SMs)
        let gpus = [
            (VRAM_48G, 40 * GIB, 142u32), // RTX 6000 Ada
            (VRAM_80G, 72 * GIB, 132),    // H100
            (VRAM_192G, 180 * GIB, 148),  // B200
            (VRAM_400G, 380 * GIB, 264),  // 400 GB class
        ];
        for &(total, free, sms) in &gpus {
            let inp = BudgetInputs::new(total, free, sms, 7680, 4320, 4096);
            let p = plan_ok(&inp);
            assert_eq!(p.tier, GpuTier::Datacenter);
            assert!(p.active_paths >= 16_000_000, "{total}: P = {}", p.active_paths);
            assert!(p.active_paths <= sms as u64 * PATHS_PER_SM);
            assert!(p.path_pool_bytes <= 12 * GIB, "roadmap: 3-12 GB pool");
            assert_eq!(p.oidn.mode, OidnMode::SingleTileZeroCopy);
            assert!(p.texture_pool_bytes >= 8 * GIB);
        }
        // 400 GB with 264 SMs: no fixed ceiling, the SM cap (69.2 M, a granule multiple) is P.
        let p = plan_ok(&BudgetInputs::new(VRAM_400G, 380 * GIB, 264, 7680, 4320, 4096));
        assert_eq!(p.path_cap, 264 * PATHS_PER_SM);
        assert_eq!(p.active_paths, 69_206_016);
        // the device's buffers bound it next: 4 GiB descriptors, 96 B of state a path -> 44.7 M -> granule below
        let mut i = BudgetInputs::new(VRAM_400G, 380 * GIB, 264, 7680, 4320, 4096);
        i.max_buffer_paths = max_buffer_paths(4 * GIB, 96);
        let p = plan_ok(&i);
        assert_eq!(p.path_cap, 44_739_242);
        assert_eq!(p.active_paths, 44_695_552);
    }

    #[test]
    fn oidn_max_mem_scales_past_old_2048_ceiling() {
        let p = plan_ok(&BudgetInputs::new(VRAM_80G, 72 * GIB, 132, 7680, 4320, 64));
        // 8K single tile scratch = 33.2 Mpx * 160 B = 5 063 MiB
        assert!(p.oidn.max_mem_mb > 2048);
        assert_eq!(p.oidn.max_mem_mb, 5063);
    }

    #[test]
    fn reusable_bytes_count_as_free() {
        let a = plan_ok(&BudgetInputs::new(VRAM_8G, 2 * GIB, 24, 1920, 1080, 256));
        let mut i = BudgetInputs::new(VRAM_8G, 2 * GIB, 24, 1920, 1080, 256);
        i.reusable = GIB;
        let b = plan_ok(&i);
        assert_eq!(b.available, a.available + GIB);
        assert!(b.active_paths >= a.active_paths);
    }

    #[test]
    fn options_off_free_their_budgets() {
        let mut i = BudgetInputs::new(VRAM_4G, 1946 * MIB, 16, 1920, 1080, 16);
        i.denoise = false;
        i.path_guiding = false;
        i.sparse_textures = false;
        let p = plan_ok(&i);
        assert_eq!(p.oidn.mode, OidnMode::Off);
        assert_eq!(p.oidn.bytes, 0);
        assert_eq!(p.guide_cells, 0);
        assert_eq!(p.texture_pool_bytes, 0);
        assert_eq!(p.total_bytes(), p.path_pool_bytes);
    }

    #[test]
    fn law_is_exact_when_not_capped() {
        // SM count unknown and a huge frame: only the law sets P.
        let inp = BudgetInputs::new(VRAM_12G, 6 * GIB, 0, 3840, 2160, 4096);
        let p = plan_ok(&inp);
        let base = p.available - p.texture_pool_bytes - p.guide_bytes - p.oidn.bytes;
        let law = (base as u128 * 13 / 20) as u64;
        assert_eq!(p.pool_law_bytes, law.max(p.pool_min_bytes));
        let expect = (law / DEFAULT_BYTES_PER_PATH) / PATH_GRANULE * PATH_GRANULE;
        assert_eq!(p.active_paths, expect.max(MIN_POOL_PATHS));
    }

    /// Sweep: every size from 4 GB to 400 GB, many headroom levels, resolutions and spp. Whenever at least
    /// 160 MiB is available above the reserve, nothing ever overflows and every cap holds.
    #[test]
    fn never_overflows_sweep() {
        let gpus: [(u64, u32); 9] = [
            (VRAM_4G, 16),
            (VRAM_8G, 24),
            (VRAM_12G, 46),
            (VRAM_16G, 76),
            (VRAM_24G, 128),
            (VRAM_48G, 142),
            (VRAM_80G, 132),
            (VRAM_192G, 148),
            (VRAM_400G, 264),
        ];
        let frames: [(u32, u32); 5] = [(640, 360), (1920, 1080), (2560, 1440), (3840, 2160), (7680, 4320)];
        let spps = [1u32, 16, 64, 1024];
        for &(total, sms) in &gpus {
            let reserve = default_safety_reserve(total);
            for step in 0..=24u64 {
                let free = reserve + 160 * MIB + (total - reserve) * step / 24;
                let free = free.min(total);
                for &(w, h) in &frames {
                    for &spp in &spps {
                        for &flags in &[0u8, 7] {
                            let mut inp = BudgetInputs::new(total, free, sms, w, h, spp);
                            inp.denoise = flags & 1 != 0;
                            inp.path_guiding = flags & 2 != 0;
                            inp.sparse_textures = flags & 4 != 0;
                            let p = plan_ok(&inp);
                            assert!(!p.starved, "{total} {free} {w}x{h}@{spp}: starved");
                            assert!(p.fits(), "{total} {free} {w}x{h}@{spp}: {p:?}");
                        }
                    }
                }
            }
        }
    }

    // ---- out-of-core geometry (LUNA-NEXT rank 4) ----

    fn geo(total: u64, free: u64, arena: u64, tris: u64, host: u64) -> GeoInputs {
        GeoInputs { total_vram: total, free_headroom: free, arena_bytes: arena, triangles: tris, host_free: host, forced: None }
    }

    #[test]
    fn a_scene_that_fits_keeps_its_geometry_on_the_card() {
        // 4 GB card, 3.2 GB free, a 200 MB arena of 2 M triangles
        assert_eq!(geometry_place(&geo(4 * GIB, 3 * GIB + 200 * MIB, 200 * MIB, 2_000_000, 16 * GIB)), GeoPlace::Device);
        // a small arena never moves, however full the card
        assert_eq!(geometry_place(&geo(4 * GIB, 0, 32 * MIB, 300_000, 16 * GIB)), GeoPlace::Device);
    }

    #[test]
    fn a_scene_bigger_than_a_4gb_card_puts_its_arena_in_system_ram() {
        // 30 M triangles: a 1.5 GB arena and ~1.9 GB of BLAS; with the floors that is past 3.2 GB free
        let inp = geo(4 * GIB, 3 * GIB + 200 * MIB, 1536 * MIB, 30_000_000, 12 * GIB);
        assert_eq!(geometry_place(&inp), GeoPlace::Host);
        // what it frees covers the BLAS and the floors
        let left = inp.free_headroom - inp.triangles * BLAS_BYTES_PER_TRI;
        assert!(left >= render_floor_bytes(4 * GIB), "{left}");
        // no RAM to spare, or RAM unknown: on the card as before
        assert_eq!(geometry_place(&GeoInputs { host_free: 2 * GIB, ..inp }), GeoPlace::Device);
        assert_eq!(geometry_place(&GeoInputs { host_free: 0, ..inp }), GeoPlace::Device);
        // the switch wins both ways
        assert_eq!(geometry_place(&GeoInputs { forced: Some(GeoPlace::Device), ..inp }), GeoPlace::Device);
        let small = geo(24 * GIB, 20 * GIB, 100 * MIB, 1_000_000, 12 * GIB);
        assert_eq!(geometry_place(&GeoInputs { forced: Some(GeoPlace::Host), ..small }), GeoPlace::Host);
    }

    #[test]
    fn a_big_card_keeps_a_big_scene_on_the_card() {
        assert_eq!(geometry_place(&geo(24 * GIB, 20 * GIB, 1536 * MIB, 30_000_000, 12 * GIB)), GeoPlace::Device);
    }
}

