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
//! * **Cell**: the GPU asks per cell of a texture's request grid ([`cell_grid`]), at most 64 a side.
//! * **Feedback**: per cell, the finest (smallest) mip level any ray-cone lookup requested last frame
//!   (GPU side: `InterlockedMin` into a `u32` cleared to [`FEEDBACK_NONE`]).
//!
//! # Policy (per [`SparseTextureManager::update`] call = one frame)
//! 1. The tiles under every asked cell and its neighbours, from the level asked for to the tail, are stamped with the
//!    frame number (their "last used").
//! 2. Missing tiles are made resident **coarse to fine across all textures** (all level-5 tiles, then all level-4, ...),
//!    so every visible texture gets sharp enough before any gets its 8K top level.
//! 3. To make room, the least recently used tile of any texture is evicted (ties: the finer first). A tile stamped this
//!    frame is never evicted, so two visible textures never thrash each other; a texture that cannot fit is reported in
//!    [`FrameUpdate::deferred`] and keeps sampling its coarser resident tiles.
//!
//! # Zero overcommit
//! Pages are handed out from one free list of `pool_bytes / PAGE_BYTES` pages; a tile is bound only when its page
//! exists. Registration fails with [`SparseTexError::PoolFull`] (and changes nothing) when the new mip tail cannot fit
//! even after evicting every tile.
//!
//! # Applying a [`FrameUpdate`] (renderer side)
//! Unbind every `evictions` entry first, then bind and upload every `binds` entry: freed pages may be reused by a bind
//! of the same frame.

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
    /// One 16-bit number (a height).
    R16,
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
            TexFormat::Rg8 | TexFormat::R16f | TexFormat::R16 => 2,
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
        let tail_bytes: u64 = (first_tail..mip_levels)
            .map(|l| {
                let (w, h) = extent(l);
                desc.format.level_bytes(w, h)
            })
            .sum();
        let tail_pages = (tail_bytes.div_ceil(PAGE_BYTES) as u32).max(1);
        Ok(TextureLayout { desc, tile_w, tile_h, mip_levels, first_tail, tail_pages })
    }

    /// Texel extent of level `l`.
    pub fn level_extent(&self, l: u8) -> (u32, u32) {
        ((self.desc.width >> l).max(1), (self.desc.height >> l).max(1))
    }

    /// `(tiles_x, tiles_y)` of streamed level `l`.
    pub fn tiles(&self, l: u8) -> (u32, u32) {
        let (w, h) = self.level_extent(l);
        (w.div_ceil(self.tile_w), h.div_ceil(self.tile_h))
    }
}

/// Stable handle: slot index + generation (stale handles are rejected).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TextureId {
    pub slot: u32,
    pub generation: u32,
}

/// One tile made resident: tile `tile` (row-major, `ty * tiles_x + tx` of level `level`) in page `page`.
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

/// What one [`SparseTextureManager::update`] changed. Apply `evictions` before `binds`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameUpdate {
    pub binds: Vec<TileBind>,
    pub evictions: Vec<TileEvict>,
    /// Asked textures still coarser than asked (no room); they retry next frame.
    pub deferred: BTreeSet<TextureId>,
}

/// Result of [`SparseTextureManager::register`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Registration {
    pub id: TextureId,
    /// Pinned pages of the mip tail: upload the tail into them.
    pub tail_pages: Vec<u32>,
    /// Tiles evicted to make room (unbind them).
    pub evictions: Vec<TileEvict>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SparseTexError {
    /// Width or height is 0.
    EmptyTexture,
    /// An edge is above [`MAX_TEXTURE_DIM`].
    TooLarge { width: u32, height: u32 },
    /// The mip tail does not fit even after evicting every tile.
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

struct TexState {
    layout: TextureLayout,
    tail: Vec<u32>,
    /// Its request cells across and down.
    grid: (u32, u32),
    /// Resident tiles: (level, tile) -> (page, last frame asked).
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
    total_pages: u32,
    /// Free pages; popped from the end (lowest index first after `new`).
    free_pages: Vec<u32>,
    slots: Vec<Slot>,
    free_slots: Vec<u32>,
    lru: BTreeSet<TileKey>,
    frame: u64,
}

impl SparseTextureManager {
    /// `pool_bytes` rounded down to whole pages.
    pub fn new(pool_bytes: u64) -> Self {
        let total_pages = (pool_bytes / PAGE_BYTES).min(u32::MAX as u64) as u32;
        SparseTextureManager {
            total_pages,
            free_pages: (0..total_pages).rev().collect(),
            slots: Vec::new(),
            free_slots: Vec::new(),
            lru: BTreeSet::new(),
            frame: 0,
        }
    }

    pub fn total_pages(&self) -> u32 {
        self.total_pages
    }

    /// Pool size in bytes (whole pages).
    pub fn budget_bytes(&self) -> u64 {
        self.total_pages as u64 * PAGE_BYTES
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

    /// The request grid (cells across, down) of a texture.
    pub fn grid(&self, id: TextureId) -> Result<(u32, u32), SparseTexError> {
        self.state(id).map(|s| s.grid)
    }

    /// Adds a texture: allocates and pins its mip tail (evicting the least recently used tiles for room).
    pub fn register(&mut self, desc: TextureDesc) -> Result<Registration, SparseTexError> {
        let layout = TextureLayout::new(desc)?;
        let need = layout.tail_pages as usize;
        // (every resident tile holds one page)
        let can_free = self.free_pages.len() + self.lru.len();
        if can_free < need {
            return Err(SparseTexError::PoolFull { needed_pages: need as u64, available_pages: can_free as u64 });
        }
        let mut evictions = Vec::new();
        while self.free_pages.len() < need {
            let Some(e) = self.evict_lru(u64::MAX) else { break };
            evictions.push(e);
        }
        let mut tail = self.free_pages.split_off(self.free_pages.len() - need);
        tail.reverse();
        let st = TexState { grid: cell_grid(&layout), tail: tail.clone(), resident: BTreeMap::new(), layout };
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
        Ok(Registration { id: self.id_of(slot), tail_pages: tail, evictions })
    }

    /// Removes a texture; every page it held is back in the free list (its image goes with its binds).
    pub fn unregister(&mut self, id: TextureId) -> Result<(), SparseTexError> {
        self.state(id)?;
        let slot = &mut self.slots[id.slot as usize];
        let st = slot.tex.take().expect("checked live");
        slot.generation = slot.generation.wrapping_add(1);
        for (&(l, t), &(page, last)) in &st.resident {
            self.lru.remove(&(last, l, id.slot, t));
            self.free_pages.push(page);
        }
        self.free_pages.extend(st.tail);
        self.free_slots.push(id.slot);
        Ok(())
    }

    /// Tile `tile` of level `level` is resident (a tail level always is).
    pub fn is_tile_resident(&self, id: TextureId, level: u8, tile: u32) -> Result<bool, SparseTexError> {
        self.state(id).map(|s| level >= s.layout.first_tail || s.resident.contains_key(&(level, tile)))
    }

    /// Per cell of a texture's grid (row-major), the finest level a lookup there may sample: every level from it to the
    /// tail has each tile under the cell and its neighbours resident ([`cell_tiles`]); `first_tail` when only the tail is.
    pub fn cell_residency(&self, id: TextureId) -> Result<Vec<u32>, SparseTexError> {
        let s = self.state(id)?;
        let (gx, gy) = s.grid;
        let ft = s.layout.first_tail;
        let mut out = Vec::with_capacity((gx * gy) as usize);
        for cy in 0..gy {
            for cx in 0..gx {
                let there = |l: &u8| cell_tiles(&s.layout, s.grid, cx, cy, *l).iter().all(|t| s.resident.contains_key(&(*l, *t)));
                out.push((0..ft).rev().take_while(there).last().unwrap_or(ft) as u32);
            }
        }
        Ok(out)
    }

    /// One frame: `cells` the finest mip asked per cell of each texture (row-major, [`FEEDBACK_NONE`] = none). Unknown
    /// handles are passed over. See the module docs' policy.
    pub fn update(&mut self, cells: &[(TextureId, Vec<u32>)]) -> FrameUpdate {
        self.frame += 1;
        let f = self.frame;
        let mut upd = FrameUpdate::default();
        let mut want: BTreeSet<(u8, u32, u32)> = BTreeSet::new();
        for (id, asked) in cells {
            let Ok(st) = self.state(*id) else { continue };
            let (gx, gy) = st.grid;
            for (i, &v) in asked.iter().enumerate().take((gx * gy) as usize) {
                if v == FEEDBACK_NONE {
                    continue;
                }
                let w = v.min(st.layout.first_tail as u32) as u8;
                let (cx, cy) = (i as u32 % gx, i as u32 / gx);
                for l in w..st.layout.first_tail {
                    for t in cell_tiles(&st.layout, st.grid, cx, cy, l) {
                        want.insert((l, id.slot, t));
                    }
                }
            }
        }
        // stamp the asked tiles that are resident
        let mut missing: Vec<(u8, u32, u32)> = vec![];
        for &(l, slot, t) in &want {
            let st = self.slots[slot as usize].tex.as_mut().expect("live slot");
            match st.resident.get_mut(&(l, t)) {
                Some(e) => {
                    self.lru.remove(&(e.1, l, slot, t));
                    e.1 = f;
                    self.lru.insert((f, l, slot, t));
                }
                None => missing.push((l, slot, t)),
            }
        }
        // coarse to fine across textures
        missing.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        for (l, slot, t) in missing {
            if self.free_pages.is_empty() {
                upd.evictions.extend(self.evict_lru(f));
            }
            let texture = self.id_of(slot);
            let Some(page) = self.free_pages.pop() else {
                upd.deferred.insert(texture);
                continue;
            };
            let st = self.slots[slot as usize].tex.as_mut().expect("live slot");
            st.resident.insert((l, t), (page, f));
            self.lru.insert((f, l, slot, t));
            upd.binds.push(TileBind { texture, level: l, tile: t, page });
        }
        upd
    }

    /// Evicts the least recently used tile if it was last used before frame `before`.
    fn evict_lru(&mut self, before: u64) -> Option<TileEvict> {
        let &(last, level, slot, tile) = self.lru.iter().next()?;
        if last >= before {
            return None;
        }
        self.lru.remove(&(last, level, slot, tile));
        let st = self.slots[slot as usize].tex.as_mut().expect("live slot");
        let (page, _) = st.resident.remove(&(level, tile)).expect("resident tile");
        self.free_pages.push(page);
        Some(TileEvict { texture: self.id_of(slot), level, tile, page })
    }
}

/// Most request cells a texture has per side (the GPU's feedback and residency map per texture).
pub const MAX_CELLS_PER_SIDE: u32 = 64;

/// A texture's request grid: its level-0 tiles across and down, at most [`MAX_CELLS_PER_SIDE`] each (a cell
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
