//! Luna v3 M5-B §2 — Sparse virtual texture streaming: a fixed-budget LRU residency manager for mip levels.
//!
//! Hundreds of 8K UDIM tiles do not fit on a 4 GB GPU (one 8K BC7 mip chain is 85 MiB). This manager keeps
//! every texture's **mip tail** (the small coarse levels) resident and pinned, and streams finer levels in
//! and out of a fixed pool of 64 KiB pages according to what the GPU asked for last frame. The pool size
//! comes from `vram_budget::plan` (`texture_pool_bytes`: 512 MiB on 4 GB GPUs, 8+ GiB on >= 24 GB).
//!
//! # Words
//! * **Page**: [`PAGE_BYTES`] = 64 KiB of the pool. Page `i` lives at byte offset `i * PAGE_BYTES` of the
//!   pool's `VkDeviceMemory`, bound into Vulkan sparse-residency images with `vkQueueBindSparse` (a GPU without
//!   `sparseResidencyImage2D` streams nothing: its textures stay whole).
//! * **Tile**: the texel rectangle one page holds: the standard 2D sparse block shape for the format (64 KiB:
//!   256x256 texels for BC7 / BC6H / R8, 128x128 for RGBA8, 64x64 for RGBA32F; see
//!   [`TexFormat::sparse_tile_extent`]).
//! * **Level** `l`: mip level, 0 = full resolution, extent `max(1, w >> l) x max(1, h >> l)`.
//! * **Mip tail**: every level from `first_tail` on, where `first_tail` is the first level narrower or
//!   shorter than one tile. All tail levels share [`TextureLayout::tail_pages`] pages, allocated at
//!   [`SparseTextureManager::register`] and **pinned** until [`SparseTextureManager::unregister`]: every texture
//!   can always be sampled at some level.
//! * **Streamed level**: a level `l < first_tail`, made resident all at once (all its tiles) or not at all.
//! * **Finest resident level** `r`: resident levels of a texture are always the contiguous range `r ..` (tail
//!   included). Shaders clamp their LOD to `r` ([`SparseTextureManager::residency_table`]).
//! * **Feedback**: per texture, the finest (smallest) mip level any ray-cone lookup requested last frame
//!   (`min_requested_mip`; GPU side: `InterlockedMin` into a `u32` per texture slot cleared to
//!   [`FEEDBACK_NONE`]).
//!
//! # Policy (per [`SparseTextureManager::update`] call = one frame)
//! 1. Every requested texture stamps levels `min_requested_mip ..` with the frame number (its "last used").
//! 2. Missing levels are promoted **coarse to fine across all textures** (all level-5 requests, then all
//!    level-4, ...), so every visible texture gets a sharp-enough level before any gets its 8K top level.
//! 3. To make room, the least-recently-used **finest** resident level of any texture is evicted (ties: the
//!    finer, bigger level first, then the lower slot). A level stamped this frame is never evicted, so two
//!    visible textures never thrash each other; a texture that cannot fit is reported in
//!    [`FrameUpdate::deferred`] and keeps sampling its coarser resident level.
//! 4. Optional upload throttle: at most [`SparseTexConfig::max_upload_bytes_per_frame`] new bytes per frame
//!    (the first level of a frame always goes, so a level bigger than the limit still streams).
//!
//! # Zero overcommit
//! Pages are handed out from one free list of `pool_bytes / PAGE_BYTES` pages; a level is bound only when
//! its pages exist. Registration fails with [`SparseTexError::PoolFull`] (and changes nothing) when the new
//! mip tail cannot fit even after evicting every streamed level. [`SparseTextureManager::check_invariants`]
//! verifies the whole accounting.
//!
//! # Applying a [`FrameUpdate`] (renderer side)
//! Unbind every `evictions` entry first, then upload / bind every `binds` entry: freed pages may be reused by
//! a bind of the same frame. A bind's pages map to the level's tiles in row-major order (tile `(tx, ty)` =
//! `pages[ty * tiles_x + tx]`, see [`TextureLayout::tiles`]).

use std::collections::{BTreeMap, BTreeSet};

/// Bytes per pool page (the Vulkan standard sparse block size).
pub const PAGE_BYTES: u64 = 65_536;
/// Largest texture edge in texels.
pub const MAX_TEXTURE_DIM: u32 = 65_536;
/// GPU feedback value meaning "not requested this frame".
pub const FEEDBACK_NONE: u32 = u32::MAX;

/// Texel formats the pool streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TexFormat {
    Bc1,
    Bc4,
    Bc5,
    Bc6h,
    Bc7,
    R8,
    Rg8,
    R16f,
    Rgba8,
    R32f,
    Rgba16f,
    Rgba32f,
}

impl TexFormat {
    /// Texel extent of one compression block (4x4 for BC, 1x1 otherwise).
    pub fn block_extent(self) -> (u32, u32) {
        match self {
            TexFormat::Bc1 | TexFormat::Bc4 | TexFormat::Bc5 | TexFormat::Bc6h | TexFormat::Bc7 => (4, 4),
            _ => (1, 1),
        }
    }

    /// Bytes per block (per texel for uncompressed formats).
    pub fn block_bytes(self) -> u32 {
        match self {
            TexFormat::R8 => 1,
            TexFormat::Rg8 | TexFormat::R16f => 2,
            TexFormat::Rgba8 | TexFormat::R32f => 4,
            TexFormat::Bc1 | TexFormat::Bc4 | TexFormat::Rgba16f => 8,
            TexFormat::Bc5 | TexFormat::Bc6h | TexFormat::Bc7 | TexFormat::Rgba32f => 16,
        }
    }

    /// Vulkan standard 2D sparse image block shape in texels (64 KiB per block).
    pub fn sparse_tile_extent(self) -> (u32, u32) {
        let (bw, bh) = self.block_extent();
        let (sw, sh) = match self.block_bytes() {
            1 => (256, 256),
            2 => (256, 128),
            4 => (128, 128),
            8 => (128, 64),
            _ => (64, 64),
        };
        (sw * bw, sh * bh)
    }

    /// Bytes of a `w x h` texel level (partial blocks round up).
    pub fn level_bytes(self, w: u32, h: u32) -> u64 {
        let (bw, bh) = self.block_extent();
        w.div_ceil(bw) as u64 * h.div_ceil(bh) as u64 * self.block_bytes() as u64
    }
}

/// A texture to stream (one UDIM tile = one texture).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureDesc {
    pub width: u32,
    pub height: u32,
    pub format: TexFormat,
}

/// Page layout of one texture.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextureLayout {
    pub desc: TextureDesc,
    /// Texels per page, x.
    pub tile_w: u32,
    /// Texels per page, y.
    pub tile_h: u32,
    /// Full mip chain length down to 1x1.
    pub mip_levels: u8,
    /// First level of the mip tail (== number of streamed levels).
    pub first_tail: u8,
    /// Pages of each streamed level `0 .. first_tail`.
    pub level_pages: Vec<u32>,
    /// Pages of the packed mip tail (>= 1), pinned.
    pub tail_pages: u32,
}

impl TextureLayout {
    pub fn new(desc: TextureDesc) -> Result<Self, SparseTexError> {
        if desc.width == 0 || desc.height == 0 {
            return Err(SparseTexError::EmptyTexture);
        }
        if desc.width > MAX_TEXTURE_DIM || desc.height > MAX_TEXTURE_DIM {
            return Err(SparseTexError::TooLarge { width: desc.width, height: desc.height });
        }
        let (tile_w, tile_h) = desc.format.sparse_tile_extent();
        let mip_levels = (32 - desc.width.max(desc.height).leading_zeros()) as u8;
        let extent = |l: u8| ((desc.width >> l).max(1), (desc.height >> l).max(1));
        let mut first_tail = mip_levels;
        for l in 0..mip_levels {
            let (w, h) = extent(l);
            if w < tile_w || h < tile_h {
                first_tail = l;
                break;
            }
        }
        let level_pages = (0..first_tail)
            .map(|l| {
                let (w, h) = extent(l);
                w.div_ceil(tile_w) * h.div_ceil(tile_h)
            })
            .collect();
        let tail_bytes: u64 = (first_tail..mip_levels)
            .map(|l| {
                let (w, h) = extent(l);
                desc.format.level_bytes(w, h)
            })
            .sum();
        let tail_pages = (tail_bytes.div_ceil(PAGE_BYTES) as u32).max(1);
        Ok(TextureLayout { desc, tile_w, tile_h, mip_levels, first_tail, level_pages, tail_pages })
    }

    /// Texel extent of level `l`.
    pub fn level_extent(&self, l: u8) -> (u32, u32) {
        ((self.desc.width >> l).max(1), (self.desc.height >> l).max(1))
    }

    /// `(tiles_x, tiles_y)` of streamed level `l` (`level_pages[l] == tiles_x * tiles_y`).
    pub fn tiles(&self, l: u8) -> (u32, u32) {
        let (w, h) = self.level_extent(l);
        (w.div_ceil(self.tile_w), h.div_ceil(self.tile_h))
    }

    /// Pages of all streamed levels together (the texture fully resident, tail excluded).
    pub fn streamed_pages(&self) -> u64 {
        self.level_pages.iter().map(|&p| p as u64).sum()
    }
}

/// Stable handle: slot index (the GPU feedback buffer index) + generation (stale handles are rejected).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextureId {
    pub slot: u32,
    pub generation: u32,
}

/// Per-texture feedback for one frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TexFeedback {
    pub texture: TextureId,
    /// Finest mip level any lookup asked for (0 = full resolution).
    pub min_requested_mip: u8,
}

/// A level made resident: upload its texels into `pages` (row-major tiles), then bind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelBind {
    pub texture: TextureId,
    pub level: u8,
    pub pages: Vec<u32>,
}

/// A level evicted: unbind `pages` (they are already back in the free list).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LevelEvict {
    pub texture: TextureId,
    pub level: u8,
    pub pages: Vec<u32>,
}

/// What one [`SparseTextureManager::update`] changed. Apply `evictions` before `binds`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameUpdate {
    pub frame: u64,
    pub binds: Vec<LevelBind>,
    pub evictions: Vec<LevelEvict>,
    /// Requested textures still coarser than requested (no room or upload limit); they retry next frame.
    pub deferred: Vec<TextureId>,
    /// `sum(binds pages) * PAGE_BYTES` (tiles included).
    pub uploaded_bytes: u64,
    /// Tiles of tiled textures made resident ([`SparseTextureManager::update_tiled`]): upload, then bind.
    pub tile_binds: Vec<TileBind>,
    /// Tiles evicted (their pages already free): unbind them before the binds.
    pub tile_evictions: Vec<TileEvict>,
}

/// One tile of a tiled texture made resident: tile `tile` (row-major, `ty * tiles_x + tx` of level `level`) in page
/// `page`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileBind {
    pub texture: TextureId,
    pub level: u8,
    pub tile: u32,
    pub page: u32,
}

/// One tile evicted from page `page` (back in the free list).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileEvict {
    pub texture: TextureId,
    pub level: u8,
    pub tile: u32,
    pub page: u32,
}

/// Result of [`SparseTextureManager::register`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Registration {
    pub id: TextureId,
    /// Pinned pages of the mip tail: upload the tail into them.
    pub tail_pages: Vec<u32>,
    /// Streamed levels evicted to make room (unbind them).
    pub evictions: Vec<LevelEvict>,
    /// Tiles evicted to make room (unbind them).
    pub tile_evictions: Vec<TileEvict>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SparseTexError {
    /// Width or height is 0.
    EmptyTexture,
    /// An edge is above [`MAX_TEXTURE_DIM`].
    TooLarge { width: u32, height: u32 },
    /// The mip tail does not fit even after evicting every streamed level.
    PoolFull { needed_pages: u64, available_pages: u64 },
    /// Handle never registered, unregistered, or from an older generation of its slot.
    UnknownTexture(TextureId),
}

impl std::fmt::Display for SparseTexError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SparseTexError::EmptyTexture => write!(f, "texture width and height must be > 0"),
            SparseTexError::TooLarge { width, height } => {
                write!(f, "texture {width}x{height} exceeds {MAX_TEXTURE_DIM} texels per edge")
            }
            SparseTexError::PoolFull { needed_pages, available_pages } => write!(
                f,
                "texture pool full: mip tail needs {needed_pages} pages, only {available_pages} can be freed"
            ),
            SparseTexError::UnknownTexture(id) => write!(f, "unknown texture slot {} gen {}", id.slot, id.generation),
        }
    }
}

impl std::error::Error for SparseTexError {}

/// Manager settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseTexConfig {
    /// Pool size in bytes (`vram_budget::VramPlan::texture_pool_bytes`); rounded down to whole pages.
    pub pool_bytes: u64,
    /// Upload limit per frame in bytes; 0 = unlimited.
    pub max_upload_bytes_per_frame: u64,
}

impl SparseTexConfig {
    pub fn new(pool_bytes: u64) -> Self {
        SparseTexConfig { pool_bytes, max_upload_bytes_per_frame: 0 }
    }
}

/// LRU order key of a texture's finest streamed level: (last used frame, level, slot).
type LruKey = (u64, u8, u32);

struct TexState {
    layout: TextureLayout,
    /// Pages per streamed level; empty when not resident.
    level_pages: Vec<Vec<u32>>,
    tail: Vec<u32>,
    /// Finest resident level (== first_tail when only the tail is resident).
    finest: u8,
    /// Last frame each streamed level was requested (0 = never).
    last_used: Vec<u64>,
    lru_key: Option<LruKey>,
    /// Per-tile residency (`register_tiled`): its fine levels are resident tile by tile, never as whole levels.
    tiles: Option<TileSet>,
}

/// A tiled texture's resident tiles: (level, tile) -> (page, last frame requested).
struct TileSet {
    grid: (u32, u32),
    resident: BTreeMap<(u8, u32), (u32, u64)>,
}

/// LRU order of resident tiles: (last used frame, level, slot, tile): oldest first, the finer of two first.
type TileKey = (u64, u8, u32, u32);

struct Slot {
    generation: u32,
    tex: Option<TexState>,
}

/// The residency manager. See the module docs.
pub struct SparseTextureManager {
    cfg: SparseTexConfig,
    total_pages: u32,
    /// Free pages; popped from the end (lowest index first after `new`).
    free_pages: Vec<u32>,
    slots: Vec<Slot>,
    free_slots: Vec<u32>,
    lru: BTreeSet<LruKey>,
    frame: u64,
    pinned_pages: u64,
    tile_lru: BTreeSet<TileKey>,
}

impl SparseTextureManager {
    pub fn new(cfg: SparseTexConfig) -> Self {
        let total_pages = (cfg.pool_bytes / PAGE_BYTES).min(u32::MAX as u64) as u32;
        SparseTextureManager {
            cfg,
            total_pages,
            free_pages: (0..total_pages).rev().collect(),
            slots: Vec::new(),
            free_slots: Vec::new(),
            lru: BTreeSet::new(),
            frame: 0,
            pinned_pages: 0,
            tile_lru: BTreeSet::new(),
        }
    }

    pub fn config(&self) -> &SparseTexConfig {
        &self.cfg
    }

    /// Frames processed so far (the last [`FrameUpdate::frame`]).
    pub fn frame(&self) -> u64 {
        self.frame
    }

    pub fn total_pages(&self) -> u32 {
        self.total_pages
    }

    pub fn free_page_count(&self) -> u32 {
        self.free_pages.len() as u32
    }

    pub fn used_pages(&self) -> u32 {
        self.total_pages - self.free_pages.len() as u32
    }

    /// Pool size in bytes (whole pages).
    pub fn budget_bytes(&self) -> u64 {
        self.total_pages as u64 * PAGE_BYTES
    }

    pub fn used_bytes(&self) -> u64 {
        self.used_pages() as u64 * PAGE_BYTES
    }

    /// Bytes held by pinned mip tails.
    pub fn pinned_bytes(&self) -> u64 {
        self.pinned_pages * PAGE_BYTES
    }

    /// Number of slots (size of the GPU feedback buffer and of [`Self::residency_table`]).
    pub fn slot_count(&self) -> u32 {
        self.slots.len() as u32
    }

    /// Live textures.
    pub fn texture_count(&self) -> usize {
        self.slots.iter().filter(|s| s.tex.is_some()).count()
    }

    fn state(&self, id: TextureId) -> Result<&TexState, SparseTexError> {
        match self.slots.get(id.slot as usize) {
            Some(Slot { generation, tex: Some(st) }) if *generation == id.generation => Ok(st),
            _ => Err(SparseTexError::UnknownTexture(id)),
        }
    }

    pub fn is_live(&self, id: TextureId) -> bool {
        self.state(id).is_ok()
    }

    fn id_of(&self, slot: u32) -> TextureId {
        TextureId { slot, generation: self.slots[slot as usize].generation }
    }

    pub fn layout(&self, id: TextureId) -> Result<&TextureLayout, SparseTexError> {
        self.state(id).map(|s| &s.layout)
    }

    /// Finest resident mip level (`first_tail` when only the pinned tail is resident).
    pub fn finest_resident_mip(&self, id: TextureId) -> Result<u8, SparseTexError> {
        self.state(id).map(|s| s.finest)
    }

    /// Level `level` can be sampled (resident streamed level or part of the tail).
    pub fn is_resident(&self, id: TextureId, level: u8) -> Result<bool, SparseTexError> {
        self.state(id).map(|s| level >= s.finest && level < s.layout.mip_levels)
    }

    /// Pages of a resident level (tail levels share the tail pages); `None` when not resident.
    pub fn level_pages(&self, id: TextureId, level: u8) -> Result<Option<&[u32]>, SparseTexError> {
        let s = self.state(id)?;
        Ok(if level >= s.layout.mip_levels || level < s.finest {
            None
        } else if level >= s.layout.first_tail {
            Some(&s.tail[..])
        } else {
            Some(&s.level_pages[level as usize][..])
        })
    }

    /// Per slot, the finest resident mip level (the shader's min-LOD clamp); [`FEEDBACK_NONE`] for empty slots.
    pub fn residency_table(&self) -> Vec<u32> {
        self.slots
            .iter()
            .map(|s| s.tex.as_ref().map_or(FEEDBACK_NONE, |t| t.finest as u32))
            .collect()
    }

    fn alloc(&mut self, n: usize) -> Option<Vec<u32>> {
        if self.free_pages.len() < n {
            return None;
        }
        let at = self.free_pages.len() - n;
        let mut v = self.free_pages.split_off(at);
        v.reverse();
        Some(v)
    }

    fn release(&mut self, pages: &[u32]) {
        self.free_pages.extend(pages.iter().rev());
    }

    fn refresh_lru(&mut self, slot: u32) {
        let st = self.slots[slot as usize].tex.as_mut().expect("live slot");
        if let Some(k) = st.lru_key.take() {
            self.lru.remove(&k);
        }
        if st.finest < st.layout.first_tail {
            let k = (st.last_used[st.finest as usize], st.finest, slot);
            st.lru_key = Some(k);
            self.lru.insert(k);
        }
    }

    fn evict_finest(&mut self, slot: u32) -> LevelEvict {
        let texture = self.id_of(slot);
        let st = self.slots[slot as usize].tex.as_mut().expect("live slot");
        let level = st.finest;
        let pages = std::mem::take(&mut st.level_pages[level as usize]);
        st.finest = level + 1;
        self.release(&pages);
        self.refresh_lru(slot);
        LevelEvict { texture, level, pages }
    }

    /// Evict the LRU candidate if it was last used before frame `before`.
    fn evict_lru(&mut self, before: u64) -> Option<LevelEvict> {
        let &(last, _, slot) = self.lru.iter().next()?;
        if last >= before {
            return None;
        }
        Some(self.evict_finest(slot))
    }

    /// Add a texture: allocates and pins its mip tail (evicting LRU streamed levels if needed).
    pub fn register(&mut self, desc: TextureDesc) -> Result<Registration, SparseTexError> {
        let layout = TextureLayout::new(desc)?;
        let need = layout.tail_pages as usize;
        let evictable = self.used_pages() as u64 - self.pinned_pages;
        let can_free = self.free_pages.len() as u64 + evictable;
        if can_free < need as u64 {
            return Err(SparseTexError::PoolFull { needed_pages: need as u64, available_pages: can_free });
        }
        let mut evictions = Vec::new();
        let mut tile_evictions = Vec::new();
        while self.free_pages.len() < need {
            match self.evict_lru(u64::MAX) {
                Some(e) => evictions.push(e),
                None => match self.evict_tile_lru(u64::MAX) {
                    Some(t) => tile_evictions.push(t),
                    None => break,
                },
            }
        }
        let tail = match self.alloc(need) {
            Some(t) => t,
            // Unreachable while the accounting holds; never overcommit if it does not.
            None => {
                return Err(SparseTexError::PoolFull {
                    needed_pages: need as u64,
                    available_pages: self.free_pages.len() as u64,
                })
            }
        };
        self.pinned_pages += need as u64;
        let ft = layout.first_tail as usize;
        let st = TexState {
            finest: layout.first_tail,
            level_pages: vec![Vec::new(); ft],
            last_used: vec![0; ft],
            tail: tail.clone(),
            lru_key: None,
            tiles: None,
            layout,
        };
        let slot = match self.free_slots.pop() {
            Some(s) => {
                self.slots[s as usize].tex = Some(st);
                s
            }
            None => {
                self.slots.push(Slot { generation: 0, tex: Some(st) });
                (self.slots.len() - 1) as u32
            }
        };
        Ok(Registration { id: self.id_of(slot), tail_pages: tail, evictions, tile_evictions })
    }

    /// Remove a texture; returns every page it held (all back in the free list; unbind them).
    pub fn unregister(&mut self, id: TextureId) -> Result<Vec<u32>, SparseTexError> {
        self.state(id)?;
        let slot = &mut self.slots[id.slot as usize];
        let st = slot.tex.take().expect("checked live");
        slot.generation = slot.generation.wrapping_add(1);
        if let Some(k) = st.lru_key {
            self.lru.remove(&k);
        }
        let mut freed: Vec<u32> = vec![];
        if let Some(ts) = &st.tiles {
            for (&(l, t), &(page, last)) in &ts.resident {
                self.tile_lru.remove(&(last, l, id.slot, t));
                freed.push(page);
            }
        }
        freed.extend(st.level_pages.into_iter().flatten());
        freed.extend_from_slice(&st.tail);
        self.pinned_pages -= st.tail.len() as u64;
        self.release(&freed);
        self.free_slots.push(id.slot);
        Ok(freed)
    }

    /// One frame from a feedback list. Unknown / stale handles are ignored; duplicates take the finest mip.
    pub fn update(&mut self, feedback: &[TexFeedback]) -> FrameUpdate {
        let mut req: BTreeMap<u32, u8> = BTreeMap::new();
        for fb in feedback {
            if self.is_live(fb.texture) {
                let e = req.entry(fb.texture.slot).or_insert(u8::MAX);
                *e = (*e).min(fb.min_requested_mip);
            }
        }
        self.run_frame(req)
    }

    /// One frame from the raw GPU feedback buffer: `buf[slot]` = finest requested mip, or [`FEEDBACK_NONE`].
    pub fn update_from_gpu_buffer(&mut self, buf: &[u32]) -> FrameUpdate {
        let mut req: BTreeMap<u32, u8> = BTreeMap::new();
        for (slot, &v) in buf.iter().enumerate().take(self.slots.len()) {
            if v != FEEDBACK_NONE && self.slots[slot].tex.is_some() {
                req.insert(slot as u32, v.min(u8::MAX as u32) as u8);
            }
        }
        self.run_frame(req)
    }

    fn run_frame(&mut self, req: BTreeMap<u32, u8>) -> FrameUpdate {
        self.frame += 1;
        let f = self.frame;
        let mut upd = FrameUpdate { frame: f, ..FrameUpdate::default() };

        // 1. stamp requested levels, collect missing ones
        let mut targets: Vec<(u32, u8)> = Vec::with_capacity(req.len());
        let mut pending: Vec<(u8, u32)> = Vec::new();
        for (&slot, &mip) in &req {
            let st = self.slots[slot as usize].tex.as_mut().expect("live slot");
            // a tiled texture is asked per cell (update_tiled), never by whole levels
            if st.tiles.is_some() {
                continue;
            }
            let target = mip.min(st.layout.first_tail);
            for l in target..st.layout.first_tail {
                st.last_used[l as usize] = f;
            }
            for l in target..st.finest {
                pending.push((l, slot));
            }
            targets.push((slot, target));
            self.refresh_lru(slot);
        }

        // pages that may be evicted this frame: resident streamed levels not stamped this frame
        let mut evictable_old: u64 = 0;
        for s in &self.slots {
            if let Some(st) = &s.tex {
                for l in st.finest..st.layout.first_tail {
                    if st.last_used[l as usize] < f {
                        evictable_old += st.level_pages[l as usize].len() as u64;
                    }
                }
            }
        }

        // 2. promote coarse to fine across textures
        pending.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let limit = self.cfg.max_upload_bytes_per_frame;
        let mut blocked: BTreeSet<u32> = BTreeSet::new();
        for (level, slot) in pending {
            if blocked.contains(&slot) {
                continue;
            }
            let (finest, need) = {
                let st = self.slots[slot as usize].tex.as_ref().expect("live slot");
                (st.finest, st.layout.level_pages[level as usize] as usize)
            };
            if finest != level + 1 {
                blocked.insert(slot);
                continue;
            }
            let bytes = need as u64 * PAGE_BYTES;
            if limit > 0 && upd.uploaded_bytes > 0 && upd.uploaded_bytes + bytes > limit {
                blocked.insert(slot);
                continue;
            }
            if (self.free_pages.len() as u64) + evictable_old < need as u64 {
                blocked.insert(slot);
                continue;
            }
            while self.free_pages.len() < need {
                match self.evict_lru(f) {
                    Some(e) => {
                        evictable_old -= e.pages.len() as u64;
                        upd.evictions.push(e);
                    }
                    None => break,
                }
            }
            let pages = match self.alloc(need) {
                Some(p) => p,
                None => {
                    blocked.insert(slot);
                    continue;
                }
            };
            let st = self.slots[slot as usize].tex.as_mut().expect("live slot");
            st.level_pages[level as usize] = pages.clone();
            st.finest = level;
            self.refresh_lru(slot);
            upd.uploaded_bytes += bytes;
            upd.binds.push(LevelBind { texture: self.id_of(slot), level, pages });
        }

        // 3. report what is still too coarse
        for (slot, target) in targets {
            if self.slots[slot as usize].tex.as_ref().expect("live slot").finest > target {
                upd.deferred.push(self.id_of(slot));
            }
        }
        upd
    }

    // ---- per-tile residency (LUNA-NEXT rank 4) ----

    /// Adds a texture whose fine levels are made resident tile by tile ([`Self::update_tiled`]): its mip tail is
    /// pinned as [`Self::register`] pins it; the GPU asks per cell of its request grid ([`cell_grid`]).
    pub fn register_tiled(&mut self, desc: TextureDesc) -> Result<Registration, SparseTexError> {
        let reg = self.register(desc)?;
        let st = self.slots[reg.id.slot as usize].tex.as_mut().expect("just registered");
        if st.layout.first_tail > 0 {
            st.tiles = Some(TileSet { grid: cell_grid(&st.layout), resident: BTreeMap::new() });
        }
        Ok(reg)
    }

    /// The request grid (cells across, down) of a tiled texture; None for one streamed by whole levels.
    pub fn tile_grid(&self, id: TextureId) -> Result<Option<(u32, u32)>, SparseTexError> {
        self.state(id).map(|s| s.tiles.as_ref().map(|t| t.grid))
    }

    /// Tile `tile` of level `level` is resident (a tail level always is).
    pub fn is_tile_resident(&self, id: TextureId, level: u8, tile: u32) -> Result<bool, SparseTexError> {
        let s = self.state(id)?;
        Ok(level >= s.layout.first_tail || s.tiles.as_ref().is_some_and(|t| t.resident.contains_key(&(level, tile))))
    }

    /// Per cell of a tiled texture's grid (row-major), the finest level a lookup there may sample: every level from
    /// it to the tail has each tile under the cell and its neighbours resident ([`cell_tiles`]); `first_tail` when
    /// only the tail is. Empty for a texture streamed by whole levels.
    pub fn cell_residency(&self, id: TextureId) -> Result<Vec<u32>, SparseTexError> {
        let s = self.state(id)?;
        let Some(ts) = &s.tiles else { return Ok(vec![]) };
        let (gx, gy) = ts.grid;
        let ft = s.layout.first_tail;
        let mut out = Vec::with_capacity((gx * gy) as usize);
        for cy in 0..gy {
            for cx in 0..gx {
                let mut finest = ft;
                for l in (0..ft).rev() {
                    if cell_tiles(&s.layout, ts.grid, cx, cy, l).iter().all(|t| ts.resident.contains_key(&(l, *t))) {
                        finest = l;
                    } else {
                        break;
                    }
                }
                out.push(finest as u32);
            }
        }
        Ok(out)
    }

    /// One frame: `whole[slot]` the finest mip asked of each texture streamed by whole levels (as
    /// [`Self::update_from_gpu_buffer`]), `cells` the finest mip asked per cell of tiled textures (row-major,
    /// [`FEEDBACK_NONE`] = none). A tiled texture's asked tiles (each level from the asked one to the tail, under the
    /// cell and its neighbours) are stamped; missing ones made resident coarse to fine across textures, the least
    /// recently used tile not asked this frame evicted for room (the finer first), then whole levels not asked this
    /// frame. The upload limit counts tiles too.
    pub fn update_tiled(&mut self, whole: &[u32], cells: &[(TextureId, Vec<u32>)]) -> FrameUpdate {
        let mut upd = self.update_from_gpu_buffer(whole);
        let f = self.frame;
        let mut want: BTreeSet<(u8, u32, u32)> = BTreeSet::new();
        for (id, asked) in cells {
            let Ok(st) = self.state(*id) else { continue };
            let Some(ts) = &st.tiles else { continue };
            let (gx, gy) = ts.grid;
            for (i, &v) in asked.iter().enumerate().take((gx * gy) as usize) {
                if v == FEEDBACK_NONE {
                    continue;
                }
                let w = v.min(st.layout.first_tail as u32) as u8;
                let (cx, cy) = (i as u32 % gx, i as u32 / gx);
                for l in w..st.layout.first_tail {
                    for t in cell_tiles(&st.layout, ts.grid, cx, cy, l) {
                        want.insert((l, id.slot, t));
                    }
                }
            }
        }
        // stamp the asked tiles that are resident
        let mut missing: Vec<(u8, u32, u32)> = vec![];
        for &(l, slot, t) in &want {
            let ts = self.slots[slot as usize].tex.as_mut().and_then(|s| s.tiles.as_mut()).expect("tiled slot");
            match ts.resident.get_mut(&(l, t)) {
                Some(e) => {
                    self.tile_lru.remove(&(e.1, l, slot, t));
                    e.1 = f;
                    self.tile_lru.insert((f, l, slot, t));
                }
                None => missing.push((l, slot, t)),
            }
        }
        // coarse to fine across textures
        missing.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        let limit = self.cfg.max_upload_bytes_per_frame;
        let mut short: BTreeSet<u32> = BTreeSet::new();
        for (l, slot, t) in missing {
            if limit > 0 && upd.uploaded_bytes > 0 && upd.uploaded_bytes + PAGE_BYTES > limit {
                short.insert(slot);
                continue;
            }
            if self.free_pages.is_empty() {
                if let Some(e) = self.evict_tile_lru(f) {
                    upd.tile_evictions.push(e);
                } else if let Some(e) = self.evict_lru(f) {
                    upd.evictions.push(e);
                }
            }
            let Some(page) = self.alloc(1).map(|p| p[0]) else {
                short.insert(slot);
                continue;
            };
            let ts = self.slots[slot as usize].tex.as_mut().and_then(|s| s.tiles.as_mut()).expect("tiled slot");
            ts.resident.insert((l, t), (page, f));
            self.tile_lru.insert((f, l, slot, t));
            upd.uploaded_bytes += PAGE_BYTES;
            upd.tile_binds.push(TileBind { texture: self.id_of(slot), level: l, tile: t, page });
        }
        for slot in short {
            let id = self.id_of(slot);
            if !upd.deferred.contains(&id) {
                upd.deferred.push(id);
            }
        }
        upd
    }

    /// Evicts the least recently used tile if it was last used before frame `before`.
    fn evict_tile_lru(&mut self, before: u64) -> Option<TileEvict> {
        let &(last, level, slot, tile) = self.tile_lru.iter().next()?;
        if last >= before {
            return None;
        }
        self.tile_lru.remove(&(last, level, slot, tile));
        let ts = self.slots[slot as usize].tex.as_mut().and_then(|s| s.tiles.as_mut()).expect("tiled slot");
        let (page, _) = ts.resident.remove(&(level, tile)).expect("resident tile");
        self.release(&[page]);
        Some(TileEvict { texture: self.id_of(slot), level, tile, page })
    }

    /// Verify the whole page accounting. `Ok(())` or the first broken rule.
    pub fn check_invariants(&self) -> Result<(), String> {
        let n = self.total_pages as usize;
        let mut owner = vec![false; n];
        let mut claim = |p: u32, what: &str| -> Result<(), String> {
            let i = p as usize;
            if i >= n {
                return Err(format!("{what}: page {p} out of pool ({n} pages)"));
            }
            if owner[i] {
                return Err(format!("{what}: page {p} held twice"));
            }
            owner[i] = true;
            Ok(())
        };
        for &p in &self.free_pages {
            claim(p, "free list")?;
        }
        let mut pinned = 0u64;
        let mut lru_count = 0usize;
        let mut tile_count = 0usize;
        for (slot, s) in self.slots.iter().enumerate() {
            let Some(st) = &s.tex else { continue };
            if let Some(ts) = &st.tiles {
                if st.finest != st.layout.first_tail {
                    return Err(format!("slot {slot}: a tiled texture holds whole level {}", st.finest));
                }
                for (&(l, t), &(page, last)) in &ts.resident {
                    claim(page, "tile")?;
                    if l >= st.layout.first_tail {
                        return Err(format!("slot {slot}: tile of tail level {l}"));
                    }
                    let (tx, ty) = st.layout.tiles(l);
                    if t >= tx * ty {
                        return Err(format!("slot {slot} level {l}: tile {t} past {tx}x{ty}"));
                    }
                    if !self.tile_lru.contains(&(last, l, slot as u32, t)) {
                        return Err(format!("slot {slot} level {l} tile {t}: LRU key missing"));
                    }
                    tile_count += 1;
                }
            }
            let ft = st.layout.first_tail;
            if st.finest > ft {
                return Err(format!("slot {slot}: finest {} past tail {ft}", st.finest));
            }
            if st.tail.len() != st.layout.tail_pages as usize {
                return Err(format!("slot {slot}: tail has {} pages, layout {}", st.tail.len(), st.layout.tail_pages));
            }
            for &p in &st.tail {
                claim(p, "tail")?;
            }
            pinned += st.tail.len() as u64;
            for l in 0..ft {
                let have = st.level_pages[l as usize].len();
                let want = if l >= st.finest { st.layout.level_pages[l as usize] as usize } else { 0 };
                if have != want {
                    return Err(format!("slot {slot} level {l}: {have} pages, expected {want} (finest {})", st.finest));
                }
                for &p in &st.level_pages[l as usize] {
                    claim(p, "level")?;
                }
                if l > 0 && l > st.finest && st.last_used[l as usize] < st.last_used[l as usize - 1] {
                    return Err(format!("slot {slot}: level {l} used before finer level {}", l - 1));
                }
            }
            let want_key = (st.finest < ft).then(|| (st.last_used[st.finest as usize], st.finest, slot as u32));
            if st.lru_key != want_key {
                return Err(format!("slot {slot}: LRU key {:?}, expected {want_key:?}", st.lru_key));
            }
            if let Some(k) = want_key {
                if !self.lru.contains(&k) {
                    return Err(format!("slot {slot}: LRU key missing from set"));
                }
                lru_count += 1;
            }
        }
        if let Some(i) = owner.iter().position(|o| !o) {
            return Err(format!("page {i} leaked (neither free nor held)"));
        }
        if pinned != self.pinned_pages {
            return Err(format!("pinned count {} != tails {pinned}", self.pinned_pages));
        }
        if lru_count != self.lru.len() {
            return Err(format!("LRU set has {} keys, {lru_count} live candidates", self.lru.len()));
        }
        if tile_count != self.tile_lru.len() {
            return Err(format!("tile LRU has {} keys, {tile_count} resident tiles", self.tile_lru.len()));
        }
        if self.used_pages() as u64 * PAGE_BYTES > self.cfg.pool_bytes {
            return Err("overcommit: used bytes exceed the pool".into());
        }
        Ok(())
    }
}

/// Most request cells a tiled texture has per side (the GPU's feedback and residency map per texture).
pub const MAX_CELLS_PER_SIDE: u32 = 64;

/// A tiled texture's request grid: its level-0 tiles across and down, at most [`MAX_CELLS_PER_SIDE`] each (a cell
/// then covers several level-0 tiles); 1 x 1 when every level is in the tail.
pub fn cell_grid(layout: &TextureLayout) -> (u32, u32) {
    if layout.first_tail == 0 {
        return (1, 1);
    }
    let (tx, ty) = layout.tiles(0);
    (tx.clamp(1, MAX_CELLS_PER_SIDE), ty.clamp(1, MAX_CELLS_PER_SIDE))
}

/// The tiles (row-major indices) of streamed level `l` under cell `(cx, cy)` of `grid` and its eight neighbours,
/// wrapping at the edges: a bilinear footprint across a cell's edge, a repeating lookup's wrap and a clamped one's
/// edge texels all stay inside resident tiles.
pub fn cell_tiles(layout: &TextureLayout, grid: (u32, u32), cx: u32, cy: u32, l: u8) -> Vec<u32> {
    let (tx, ty) = layout.tiles(l);
    let span = |c: u32, g: u32, t: u32| -> BTreeSet<u32> {
        let mut out = BTreeSet::new();
        for k in [(c + g - 1) % g, c % g, (c + 1) % g] {
            let t0 = (k as u64 * t as u64 / g as u64) as u32;
            let t1 = (((k as u64 + 1) * t as u64).div_ceil(g as u64) as u32).clamp(t0 + 1, t.max(1));
            out.extend(t0.min(t.saturating_sub(1))..t1);
        }
        out
    };
    let xs = span(cx, grid.0.max(1), tx);
    let ys = span(cy, grid.1.max(1), ty);
    ys.iter().flat_map(|y| xs.iter().map(move |x| y * tx + x)).collect()
}

/// Texel rectangle `(x, y, w, h)` of tile `tile` of level `l` (edge tiles clipped to the level).
pub fn tile_rect(layout: &TextureLayout, l: u8, tile: u32) -> (u32, u32, u32, u32) {
    let (tx, _) = layout.tiles(l);
    let (lw, lh) = layout.level_extent(l);
    let (x, y) = ((tile % tx) * layout.tile_w, (tile / tx) * layout.tile_h);
    (x, y, layout.tile_w.min(lw - x), layout.tile_h.min(lh - y))
}

/// The bytes of texel rectangle `(x, y, w, h)` of a `lw x lh` level packed tightly (block rows for BC formats),
/// out of the whole level `level` (as [`TexFormat::level_bytes`] packs it). None when the level is short.
pub fn pack_rect(format: TexFormat, lw: u32, lh: u32, level: &[u8], rect: (u32, u32, u32, u32)) -> Option<Vec<u8>> {
    let (bw, bh) = format.block_extent();
    let bb = format.block_bytes() as usize;
    let (x, y, w, h) = rect;
    let pitch = lw.div_ceil(bw) as usize * bb;
    if level.len() < pitch * lh.div_ceil(bh) as usize {
        return None;
    }
    let (bx, by, nbx, nby) = ((x / bw) as usize, (y / bh) as usize, w.div_ceil(bw) as usize, h.div_ceil(bh) as usize);
    let mut out = Vec::with_capacity(nbx * nby * bb);
    for row in by..by + nby {
        let at = row * pitch + bx * bb;
        out.extend_from_slice(level.get(at..at + nbx * bb)?);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn mgr(pool_bytes: u64) -> SparseTextureManager {
        SparseTextureManager::new(SparseTexConfig::new(pool_bytes))
    }

    fn udim8k() -> TextureDesc {
        TextureDesc { width: 8192, height: 8192, format: TexFormat::Bc7 }
    }

    fn rgba1k() -> TextureDesc {
        TextureDesc { width: 1024, height: 1024, format: TexFormat::Rgba8 }
    }

    fn fb(id: TextureId, mip: u8) -> TexFeedback {
        TexFeedback { texture: id, min_requested_mip: mip }
    }

    fn ok(m: &SparseTextureManager) {
        if let Err(e) = m.check_invariants() {
            panic!("invariant broken: {e}");
        }
        assert!(m.used_bytes() <= m.budget_bytes());
    }

    #[test]
    fn sparse_tile_shapes_are_64k() {
        for f in [
            TexFormat::Bc1,
            TexFormat::Bc4,
            TexFormat::Bc5,
            TexFormat::Bc6h,
            TexFormat::Bc7,
            TexFormat::R8,
            TexFormat::Rg8,
            TexFormat::R16f,
            TexFormat::Rgba8,
            TexFormat::R32f,
            TexFormat::Rgba16f,
            TexFormat::Rgba32f,
        ] {
            let (w, h) = f.sparse_tile_extent();
            assert_eq!(f.level_bytes(w, h), PAGE_BYTES, "{f:?}");
        }
        assert_eq!(TexFormat::Bc7.sparse_tile_extent(), (256, 256));
        assert_eq!(TexFormat::Bc1.sparse_tile_extent(), (512, 256));
        assert_eq!(TexFormat::Rgba8.sparse_tile_extent(), (128, 128));
        assert_eq!(TexFormat::Rgba32f.sparse_tile_extent(), (64, 64));
    }

    #[test]
    fn layout_8k_bc7_udim() {
        let l = TextureLayout::new(udim8k()).unwrap();
        assert_eq!(l.mip_levels, 14);
        assert_eq!((l.tile_w, l.tile_h), (256, 256));
        assert_eq!(l.first_tail, 6); // 128 x 128 is the first level under one tile
        assert_eq!(l.level_pages, vec![1024, 256, 64, 16, 4, 1]);
        assert_eq!(l.tiles(0), (32, 32));
        assert_eq!(l.tail_pages, 1); // 21 872 B of tail
        assert_eq!(l.streamed_pages(), 1365); // 85.3 MiB fully resident
    }

    #[test]
    fn layout_edge_cases() {
        // a strip narrower than one tile is all tail
        let strip = TextureLayout::new(TextureDesc { width: 8192, height: 128, format: TexFormat::Bc7 }).unwrap();
        assert_eq!(strip.first_tail, 0);
        assert!(strip.level_pages.is_empty());
        assert!(strip.tail_pages > 16); // level 0 alone is 1 MiB; exact count in strip_tail_bytes_round_up_to_pages
        // non-power-of-two edge tiles round up
        let npot = TextureLayout::new(TextureDesc { width: 1000, height: 600, format: TexFormat::Rgba8 }).unwrap();
        assert_eq!(npot.level_pages[0], 8 * 5);
        assert_eq!(npot.level_extent(1), (500, 300));
        assert_eq!(npot.level_pages[1], 4 * 3);
        assert_eq!(
            TextureLayout::new(TextureDesc { width: 0, height: 4, format: TexFormat::R8 }),
            Err(SparseTexError::EmptyTexture)
        );
        assert!(matches!(
            TextureLayout::new(TextureDesc { width: 70_000, height: 4, format: TexFormat::R8 }),
            Err(SparseTexError::TooLarge { .. })
        ));
    }

    #[test]
    fn strip_tail_bytes_round_up_to_pages() {
        let strip = TextureLayout::new(TextureDesc { width: 8192, height: 128, format: TexFormat::Bc7 }).unwrap();
        let bytes: u64 = (0..strip.mip_levels)
            .map(|l| {
                let (w, h) = strip.level_extent(l);
                TexFormat::Bc7.level_bytes(w, h)
            })
            .sum();
        assert_eq!(strip.tail_pages as u64, bytes.div_ceil(PAGE_BYTES));
    }

    #[test]
    fn register_pins_tail_and_rejects_overcommit() {
        let mut m = mgr(4 * PAGE_BYTES);
        let ids: Vec<_> = (0..4).map(|_| m.register(udim8k()).unwrap().id).collect();
        assert_eq!(m.used_pages(), 4);
        assert_eq!(m.pinned_bytes(), 4 * PAGE_BYTES);
        let err = m.register(udim8k()).unwrap_err();
        assert_eq!(err, SparseTexError::PoolFull { needed_pages: 1, available_pages: 0 });
        assert_eq!(m.used_pages(), 4);
        assert_eq!(m.texture_count(), 4);
        ok(&m);
        // tails stay resident: every texture samples its tail
        for id in ids {
            assert_eq!(m.finest_resident_mip(id).unwrap(), 6);
            assert!(m.is_resident(id, 6).unwrap());
            assert!(!m.is_resident(id, 5).unwrap());
            assert_eq!(m.level_pages(id, 13).unwrap().unwrap().len(), 1);
        }
    }

    #[test]
    fn feedback_promotes_contiguously_coarse_first() {
        let mut m = mgr(128 * MIB);
        let id = m.register(udim8k()).unwrap().id;
        let u = m.update(&[fb(id, 2)]);
        let levels: Vec<u8> = u.binds.iter().map(|b| b.level).collect();
        assert_eq!(levels, vec![5, 4, 3, 2]);
        assert_eq!(u.uploaded_bytes, (1 + 4 + 16 + 64) * PAGE_BYTES);
        assert!(u.evictions.is_empty());
        assert!(u.deferred.is_empty());
        assert_eq!(m.finest_resident_mip(id).unwrap(), 2);
        assert!(!m.is_resident(id, 1).unwrap());
        assert!(m.level_pages(id, 1).unwrap().is_none());
        assert_eq!(m.level_pages(id, 2).unwrap().unwrap().len(), 64);
        ok(&m);

        let u = m.update(&[fb(id, 0)]);
        let levels: Vec<u8> = u.binds.iter().map(|b| b.level).collect();
        assert_eq!(levels, vec![1, 0]);
        assert_eq!(m.finest_resident_mip(id).unwrap(), 0);
        assert_eq!(m.used_pages(), 1 + 1365);
        ok(&m);

        // already resident: nothing to do
        let u = m.update(&[fb(id, 1)]);
        assert!(u.binds.is_empty() && u.evictions.is_empty() && u.deferred.is_empty());
        assert_eq!(m.residency_table(), vec![0]);
    }

    #[test]
    fn lru_evicts_least_recent_texture_first() {
        // pool: 3 tails + two fully streamed 1K RGBA8 textures (85 pages each)
        let l = TextureLayout::new(rgba1k()).unwrap();
        assert_eq!(l.level_pages, vec![64, 16, 4, 1]);
        assert_eq!(l.tail_pages, 1);
        let mut m = mgr((3 + 2 * 85) * PAGE_BYTES);
        let a = m.register(rgba1k()).unwrap().id;
        let b = m.register(rgba1k()).unwrap().id;
        let c = m.register(rgba1k()).unwrap().id;
        m.update(&[fb(a, 0)]);
        m.update(&[fb(b, 0)]);
        assert_eq!(m.free_page_count(), 0);
        let u = m.update(&[fb(c, 0)]);
        assert!(u.deferred.is_empty());
        assert!(u.evictions.iter().all(|e| e.texture == a), "only A (least recent) is evicted");
        let ev: Vec<u8> = u.evictions.iter().map(|e| e.level).collect();
        assert_eq!(ev, vec![0, 1, 2, 3], "finest level first, contiguity kept");
        assert_eq!(m.finest_resident_mip(a).unwrap(), 4);
        assert_eq!(m.finest_resident_mip(b).unwrap(), 0);
        assert_eq!(m.finest_resident_mip(c).unwrap(), 0);
        ok(&m);
        // B is now the oldest: requesting A again evicts B, not C
        let u = m.update(&[fb(a, 0)]);
        assert!(u.evictions.iter().all(|e| e.texture == b));
        assert_eq!(m.finest_resident_mip(c).unwrap(), 0);
        assert_eq!(m.finest_resident_mip(a).unwrap(), 0);
        ok(&m);
    }

    #[test]
    fn textures_requested_together_never_thrash() {
        // room for both coarse chains and only one level 0
        let mut m = mgr((2 + 85 + 21) * PAGE_BYTES);
        let a = m.register(rgba1k()).unwrap().id;
        let b = m.register(rgba1k()).unwrap().id;
        for _ in 0..3 {
            let u = m.update(&[fb(a, 0), fb(b, 0)]);
            assert!(u.evictions.is_empty(), "a level stamped this frame is never evicted");
            assert_eq!(u.deferred, vec![b]);
            assert_eq!(m.finest_resident_mip(a).unwrap(), 0);
            assert_eq!(m.finest_resident_mip(b).unwrap(), 1);
            ok(&m);
        }
    }

    #[test]
    fn over_resident_levels_are_evicted_before_visible_ones() {
        let mut m = mgr((2 + 85 + 21) * PAGE_BYTES);
        let a = m.register(rgba1k()).unwrap().id;
        let b = m.register(rgba1k()).unwrap().id;
        m.update(&[fb(a, 0)]);
        // A moves away from the camera (needs mip 2 only); B comes close (mip 0)
        let u = m.update(&[fb(a, 2), fb(b, 0)]);
        assert!(u.deferred.is_empty());
        assert!(!u.evictions.is_empty());
        assert!(u.evictions.iter().all(|e| e.texture == a && e.level < 2), "only A's no-longer-needed levels go");
        // only level 0 had to go (64 pages); A still holds level 1 and everything it asked for
        assert_eq!(m.finest_resident_mip(a).unwrap(), 1);
        assert_eq!(m.finest_resident_mip(b).unwrap(), 0);
        ok(&m);
    }

    #[test]
    fn hundreds_of_8k_udims_under_4gb_budget() {
        // 512 MiB pool (vram_budget on a 4 GB GPU), 400 8K BC7 UDIMs = 33 GiB of full mip chains.
        let mut m = mgr(512 * MIB);
        let ids: Vec<_> = (0..400).map(|_| m.register(udim8k()).unwrap().id).collect();
        assert_eq!(m.pinned_bytes(), 400 * PAGE_BYTES);
        ok(&m);

        // Close-up: 10 UDIMs want level 0 (10 x 85 MiB > 487 MiB free).
        let fbk: Vec<_> = ids[..10].iter().map(|&id| fb(id, 0)).collect();
        let u = m.update(&fbk);
        ok(&m);
        assert!(u.evictions.is_empty());
        for &id in &ids[..10] {
            assert!(m.finest_resident_mip(id).unwrap() <= 1, "every visible UDIM gets at least level 1 first");
        }
        let full = ids[..10].iter().filter(|&&id| m.finest_resident_mip(id).unwrap() == 0).count();
        // free after coarse levels: 8192 - 400 - 10 * 341 = 4382 pages -> 4 level-0 binds of 1024
        assert_eq!(full, 4);
        assert_eq!(u.deferred.len(), 6);

        // Camera pans: the next 10 UDIMs replace them; old ones are evicted LRU.
        let fbk: Vec<_> = ids[10..20].iter().map(|&id| fb(id, 0)).collect();
        let u = m.update(&fbk);
        ok(&m);
        assert!(!u.evictions.is_empty());
        assert!(u.evictions.iter().all(|e| ids[..10].contains(&e.texture)));
        assert_eq!(ids[10..20].iter().filter(|&&id| m.finest_resident_mip(id).unwrap() == 0).count(), 4);

        // Wide shot: all 400 visible at mip 4 (512 x 512 = 2 x 2 tiles, + level 5 -> 5 pages each = 2000 pages).
        let fbk: Vec<_> = ids.iter().map(|&id| fb(id, 4)).collect();
        let u = m.update(&fbk);
        ok(&m);
        assert!(u.deferred.is_empty());
        for &id in &ids {
            assert!(m.finest_resident_mip(id).unwrap() <= 4);
        }
    }

    #[test]
    fn gpu_feedback_buffer_and_stale_handles() {
        let mut m = mgr(64 * MIB);
        let a = m.register(rgba1k()).unwrap().id;
        let b = m.register(rgba1k()).unwrap().id;
        let u = m.update_from_gpu_buffer(&[FEEDBACK_NONE, 2, 7, 0]); // slot 2, 3 unknown
        assert_eq!(u.binds.len(), 2);
        assert_eq!(m.finest_resident_mip(a).unwrap(), 4);
        assert_eq!(m.finest_resident_mip(b).unwrap(), 2);

        let freed = m.unregister(a).unwrap();
        assert_eq!(freed.len(), 1);
        assert_eq!(m.unregister(a), Err(SparseTexError::UnknownTexture(a)));
        let c = m.register(rgba1k()).unwrap().id;
        assert_eq!(c.slot, a.slot);
        assert_ne!(c.generation, a.generation);
        assert!(!m.is_live(a));
        // a stale handle in the feedback is ignored
        let u = m.update(&[fb(a, 0)]);
        assert!(u.binds.is_empty());
        assert_eq!(m.finest_resident_mip(c).unwrap(), 4);
        ok(&m);

        let freed = m.unregister(b).unwrap();
        assert_eq!(freed.len(), 1 + 4 + 1);
        assert_eq!(m.residency_table(), vec![4, FEEDBACK_NONE]);
        ok(&m);
    }

    #[test]
    fn registration_evicts_streamed_levels_not_tails() {
        let mut m = mgr((2 + 85) * PAGE_BYTES);
        let a = m.register(rgba1k()).unwrap().id;
        m.update(&[fb(a, 0)]);
        assert_eq!(m.free_page_count(), 1);
        let _b = m.register(rgba1k()).unwrap();
        let r = m.register(rgba1k()).unwrap();
        assert_eq!(r.evictions.len(), 1);
        assert_eq!(r.evictions[0].texture, a);
        assert_eq!(r.evictions[0].level, 0);
        assert_eq!(m.finest_resident_mip(a).unwrap(), 1);
        ok(&m);
    }

    #[test]
    fn upload_throttle_spreads_levels_over_frames() {
        let mut cfg = SparseTexConfig::new(128 * MIB);
        cfg.max_upload_bytes_per_frame = 16 * PAGE_BYTES;
        let mut m = SparseTextureManager::new(cfg);
        let id = m.register(udim8k()).unwrap().id;
        let mut frames = 0;
        while m.finest_resident_mip(id).unwrap() > 0 {
            let u = m.update(&[fb(id, 0)]);
            frames += 1;
            let biggest = u.binds.iter().map(|b| b.pages.len() as u64 * PAGE_BYTES).max().unwrap_or(0);
            assert!(u.uploaded_bytes <= (16 * PAGE_BYTES).max(biggest));
            assert!(!u.binds.is_empty(), "progress every frame");
            ok(&m);
            assert!(frames < 10);
        }
        // levels 5+4 (5 pages) | 3 (16) | 2 (64) | 1 (256) | 0 (1024)
        assert_eq!(frames, 5);
    }

    /// Deterministic random stress: textures of many formats come and go, random feedback each frame, several
    /// pool sizes. The page accounting is checked after every step: never overcommitted, never leaked.
    #[test]
    fn zero_overcommit_stress() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut rnd = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let formats = [TexFormat::Bc7, TexFormat::Bc1, TexFormat::Bc6h, TexFormat::Rgba8, TexFormat::Rgba16f, TexFormat::R8];
        let sizes = [256u32, 512, 1000, 2048, 4096, 8192];
        for pool in [2 * MIB, 64 * MIB, 512 * MIB] {
            let mut cfg = SparseTexConfig::new(pool);
            cfg.max_upload_bytes_per_frame = if pool == 64 * MIB { 8 * MIB } else { 0 };
            let mut m = SparseTextureManager::new(cfg);
            let mut live: Vec<TextureId> = Vec::new();
            for _ in 0..300 {
                // churn
                if rnd(4) == 0 || live.len() < 4 {
                    let d = TextureDesc {
                        width: sizes[rnd(6) as usize],
                        height: sizes[rnd(6) as usize],
                        format: formats[rnd(6) as usize],
                    };
                    match m.register(d) {
                        Ok(r) => live.push(r.id),
                        Err(SparseTexError::PoolFull { .. }) => {}
                        Err(e) => panic!("{e}"),
                    }
                }
                if !live.is_empty() && rnd(10) == 0 {
                    let i = rnd(live.len() as u64) as usize;
                    m.unregister(live.swap_remove(i)).unwrap();
                }
                ok(&m);
                // feedback for a random subset
                let mut fbk = Vec::new();
                for &id in &live {
                    if rnd(3) == 0 {
                        fbk.push(fb(id, rnd(8) as u8));
                    }
                }
                let before_free = m.free_page_count() as i64;
                let u = m.update(&fbk);
                ok(&m);
                let bound: i64 = u.binds.iter().map(|b| b.pages.len() as i64).sum();
                let freed: i64 = u.evictions.iter().map(|e| e.pages.len() as i64).sum();
                assert_eq!(m.free_page_count() as i64, before_free - bound + freed);
                for e in &u.evictions {
                    // nothing requested this frame at or above its request is evicted
                    if let Some(f) = fbk.iter().find(|f| f.texture == e.texture) {
                        assert!(e.level < f.min_requested_mip);
                    }
                }
            }
        }
    }

    // ---- per-tile residency (LUNA-NEXT rank 4) ----

    fn cells_asking(grid: (u32, u32), at: &[(u32, u32, u32)]) -> Vec<u32> {
        let mut v = vec![FEEDBACK_NONE; (grid.0 * grid.1) as usize];
        for &(cx, cy, mip) in at {
            v[(cy * grid.0 + cx) as usize] = mip;
        }
        v
    }

    #[test]
    fn a_cell_asked_at_level_0_streams_only_its_tiles_coarse_first() {
        let mut m = mgr(512 * MIB);
        let id = m.register_tiled(udim8k()).unwrap().id;
        let grid = m.tile_grid(id).unwrap().expect("tiled");
        assert_eq!(grid, (32, 32));
        let l = m.layout(id).unwrap().clone();
        assert_eq!(l.first_tail, 6);
        let u = m.update_tiled(&[], &[(id, cells_asking(grid, &[(10, 10, 0)]))]);
        ok(&m);
        assert!(u.binds.is_empty(), "no whole level");
        // coarse to fine
        assert!(u.tile_binds.windows(2).all(|w| w[0].level >= w[1].level));
        // level 0: the 3x3 cells round (10, 10), one tile each
        assert_eq!(u.tile_binds.iter().filter(|b| b.level == 0).count(), 9);
        let streamed: u64 = u.tile_binds.len() as u64 * PAGE_BYTES;
        assert!(streamed < l.streamed_pages() * PAGE_BYTES / 20, "{streamed} bytes of a whole chain's {}", l.streamed_pages() * PAGE_BYTES);
        let res = m.cell_residency(id).unwrap();
        assert_eq!(res[(10 * 32 + 10) as usize], 0);
        assert!(res[0] >= 5, "a far cell keeps a coarse level: {}", res[0]);
        // a neighbour cell isn't level 0 (its own neighbours aren't)
        assert!(res[(10 * 32 + 11) as usize] > 0);
        // asked again: nothing new
        let again = m.update_tiled(&[], &[(id, cells_asking(grid, &[(10, 10, 0)]))]);
        assert!(again.tile_binds.is_empty() && again.tile_evictions.is_empty());
        ok(&m);
    }

    #[test]
    fn hundreds_of_8k_udims_seen_in_a_few_cells_fit_a_4gb_card_pool() {
        let mut m = mgr(512 * MIB);
        let ids: Vec<TextureId> = (0..300).map(|_| m.register_tiled(udim8k()).unwrap().id).collect();
        let cells: Vec<(TextureId, Vec<u32>)> =
            ids.iter().enumerate().map(|(i, &id)| (id, cells_asking((32, 32), &[((i * 7 % 30) as u32 + 1, 3, 0)]))).collect();
        let u = m.update_tiled(&[], &cells);
        ok(&m);
        assert!(u.deferred.is_empty(), "{} textures short", u.deferred.len());
        for (i, &id) in ids.iter().enumerate() {
            let res = m.cell_residency(id).unwrap();
            assert_eq!(res[(3 * 32 + (i * 7 % 30) as u32 + 1) as usize], 0, "texture {i}");
        }
        assert!(m.used_bytes() <= m.budget_bytes());
    }

    #[test]
    fn tiles_not_asked_this_frame_go_first_and_finer_first() {
        let tail = TextureLayout::new(udim8k()).unwrap().tail_pages as u64;
        // room for two textures' tails and one cell's tiles
        let one_cell = {
            let mut m = mgr(512 * MIB);
            let id = m.register_tiled(udim8k()).unwrap().id;
            m.update_tiled(&[], &[(id, cells_asking((32, 32), &[(5, 5, 0)]))]).tile_binds.len() as u64
        };
        let mut m = mgr((2 * tail + one_cell + 2) * PAGE_BYTES);
        let a = m.register_tiled(udim8k()).unwrap().id;
        let b = m.register_tiled(udim8k()).unwrap().id;
        m.update_tiled(&[], &[(a, cells_asking((32, 32), &[(5, 5, 0)]))]);
        ok(&m);
        let u = m.update_tiled(&[], &[(b, cells_asking((32, 32), &[(20, 20, 0)]))]);
        ok(&m);
        assert!(!u.tile_evictions.is_empty());
        assert!(u.tile_evictions.iter().all(|e| e.texture == a), "only the texture not asked");
        // the finer of a's tiles went first
        assert!(u.tile_evictions.windows(2).all(|w| w[0].level <= w[1].level));
        assert_eq!(m.cell_residency(b).unwrap()[20 * 32 + 20], 0);
        // both asked in one frame with no room for both: neither's asked tiles are evicted for the other
        let u = m.update_tiled(&[], &[(a, cells_asking((32, 32), &[(5, 5, 0)])), (b, cells_asking((32, 32), &[(20, 20, 0)]))]);
        ok(&m);
        assert!(u.tile_evictions.is_empty());
        assert!(u.deferred.contains(&a));
    }

    #[test]
    fn tiled_and_whole_textures_share_the_pool_without_overcommit() {
        let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
        let mut rnd = move |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let sizes = [1024u32, 2048, 4096, 8192];
        for pool in [4 * MIB, 64 * MIB] {
            let mut m = mgr(pool);
            let mut live: Vec<(TextureId, bool)> = vec![];
            for _ in 0..200 {
                if rnd(3) == 0 || live.len() < 3 {
                    let d = TextureDesc { width: sizes[rnd(4) as usize], height: sizes[rnd(4) as usize], format: TexFormat::Bc7 };
                    let tiled = rnd(2) == 0;
                    match if tiled { m.register_tiled(d) } else { m.register(d) } {
                        Ok(r) => live.push((r.id, tiled)),
                        Err(SparseTexError::PoolFull { .. }) => {}
                        Err(e) => panic!("{e}"),
                    }
                }
                if !live.is_empty() && rnd(8) == 0 {
                    let i = rnd(live.len() as u64) as usize;
                    m.unregister(live.swap_remove(i).0).unwrap();
                }
                ok(&m);
                let mut whole = vec![FEEDBACK_NONE; m.slot_count() as usize];
                let mut cells = vec![];
                for &(id, tiled) in &live {
                    if rnd(2) == 0 {
                        continue;
                    }
                    if tiled {
                        if let Some(g) = m.tile_grid(id).unwrap() {
                            let at: Vec<(u32, u32, u32)> =
                                (0..3).map(|_| (rnd(g.0 as u64) as u32, rnd(g.1 as u64) as u32, rnd(6) as u32)).collect();
                            cells.push((id, cells_asking(g, &at)));
                        }
                    } else {
                        whole[id.slot as usize] = rnd(6) as u32;
                    }
                }
                let before = m.free_page_count() as i64;
                let u = m.update_tiled(&whole, &cells);
                ok(&m);
                let bound = u.binds.iter().map(|b| b.pages.len() as i64).sum::<i64>() + u.tile_binds.len() as i64;
                let freed = u.evictions.iter().map(|e| e.pages.len() as i64).sum::<i64>() + u.tile_evictions.len() as i64;
                assert_eq!(m.free_page_count() as i64, before - bound + freed);
                // a tile asked this frame is never evicted in it
                for e in &u.tile_evictions {
                    assert!(!u.tile_binds.iter().any(|b| b.texture == e.texture && b.level == e.level && b.tile == e.tile));
                }
            }
        }
    }

    #[test]
    fn cell_tiles_wrap_and_cover_coarse_levels() {
        let l = TextureLayout::new(udim8k()).unwrap();
        let g = cell_grid(&l);
        // level 0: 3x3 tiles round the cell, wrapping at the corner
        let t = cell_tiles(&l, g, 0, 0, 0);
        assert_eq!(t.len(), 9);
        assert!(t.contains(&(31 * 32 + 31)) && t.contains(&0) && t.contains(&(32 + 1)));
        // level 5: one tile covers everything
        assert_eq!(cell_tiles(&l, g, 17, 3, 5), vec![0]);
        // level 4 (2x2 tiles): a cell on the middle line needs both columns
        assert_eq!(cell_tiles(&l, g, 16, 8, 4), vec![0, 1]);
    }

    #[test]
    fn a_tile_is_packed_out_of_its_level() {
        // a 512x512 BC7 level: 128x128 blocks, block (bx, by) holds bytes (bx, by, ..)
        let (lw, lh) = (512u32, 512u32);
        let mut level = vec![0u8; TexFormat::Bc7.level_bytes(lw, lh) as usize];
        for by in 0..128usize {
            for bx in 0..128usize {
                level[(by * 128 + bx) * 16] = bx as u8;
                level[(by * 128 + bx) * 16 + 1] = by as u8;
            }
        }
        let l = TextureLayout::new(TextureDesc { width: lw, height: lh, format: TexFormat::Bc7 }).unwrap();
        let rect = tile_rect(&l, 0, 3);
        assert_eq!(rect, (256, 256, 256, 256));
        let got = pack_rect(TexFormat::Bc7, lw, lh, &level, rect).unwrap();
        assert_eq!(got.len(), 64 * 64 * 16);
        assert_eq!((got[0], got[1]), (64, 64));
        assert_eq!((got[63 * 16], got[63 * 16 + 1]), (127, 64));
        assert_eq!((got[(64 * 63) * 16], got[(64 * 63) * 16 + 1]), (64, 127));
        assert!(pack_rect(TexFormat::Bc7, lw, lh, &level[..100], rect).is_none());
    }
}
