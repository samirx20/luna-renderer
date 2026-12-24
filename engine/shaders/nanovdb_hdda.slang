// Luna v3 M5-B §5: sparse NanoVDB FloatGrid reader + hierarchical DDA (HDDA) majorant stepping for Woodcock delta
// tracking and ratio-tracking transmittance (`rostrum:rt:nanovdb_hdda`).
//
// Self-contained module: includes nothing, every name is nvdb- / nanovdb- prefixed, so it can sit next to
// common.slang (which keeps the dense 16-volume path, common.slang:1139-1260, until M5-B integration swaps it).
//
// The grid is the UNMODIFIED NanoVDB byte stream (nanovdb::GridHandle buffer, one or more grids concatenated, each
// 32-byte aligned) uploaded as one SSBO and read as StructuredBuffer<uint>; a grid is addressed by its byte offset.
// Layout = NanoVDB 32.x (PNanoVDB.h constants, FloatGrid / GridType::Float):
//   GridData   672 B : magic @0 ("NanoVDB0"/"NanoVDB1"), version @16, flags @20, map @296 (matF @0, invMatF @36,
//                      vecF @72), gridType @636
//   TreeData    64 B @672 : int64 nodeOffset[4] (leaf, lower, upper, root; relative to the tree), nodeCount[3], ...
//   RootData    64 B : bbox min @0 / max @12 (int3), tableSize @24, background @28, min @32, max @36; then tableSize
//                      tiles of 32 B: key u64 @0, child i64 @8 (relative to the root, 0 = tile), state @16, value @20
//   Upper (32^3, 4096 voxels)  : value mask @32, child mask @4128, min @8224, max @8228, table @8256 (8 B entries)
//   Lower (16^3, 128 voxels)   : value mask @32, child mask @544,  min @1056, max @1060, table @1088 (8 B entries)
//   Leaf  (8^3)                : value mask @16, min @80, max @84, values @96 (512 floats)
//   Child offsets in upper / lower tables are int64 relative to the node holding them.
// Byte addresses are 32-bit: one SSBO up to 4 GB (child offsets use their low word; NanoVDB writes them positive
// and < the buffer size).
//
// HDDA (Museth 2014 / NanoVDB HDDA, majorant variant): from the current t the ray finds the coarsest tree region
// around it whose majorant is known -- a root miss / root tile (4096^3), an upper tile (128^3), a lower tile or a
// leaf (8^3) -- takes that region's majorant (tile value, or the node's max stat), and steps to the region's exit.
// Empty space (background 0) is skipped in one step per region; inside a leaf the majorant is the leaf's max.
// For TRILINEAR sampling a region [lo, lo+dim) reads voxels [lo, lo+dim] (one layer of the +x/+y/+z neighbours),
// so its majorant is the max over the region and its 7 positive neighbours at the same level -- a rigorous bound,
// so delta tracking stays unbiased. For NEAREST sampling the regions are shifted by half a voxel and need no
// neighbours. Grids without min/max stats (GridFlags::HasMinMax clear) fall back to the caller's global majorant.
//
// Public API:
//   nanovdbGridValid / nanovdbAccessorInit
//   nanovdbGetValue (index ijk) / nanovdbSampleNearest / nanovdbSampleTrilinear (index-space or world-space)
//   nanovdbHddaStep          one HDDA region: [t0, t1) + majorant
//   nanovdbDeltaTrack        Woodcock delta tracking: first real collision distance (or miss)
//   nanovdbRatioTrackTransmittance   unbiased ratio-tracking transmittance between tMin and tMax
// Kernel csNvdbTransmittance (validation / host-side baking) traces a ray buffer through one grid.

#ifndef LUNA_NANOVDB_HDDA_SLANG
#define LUNA_NANOVDB_HDDA_SLANG

#ifndef NVDB_ENABLE_KERNELS
#define NVDB_ENABLE_KERNELS 1
#endif
#ifndef NVDB_MAX_SPANS
#define NVDB_MAX_SPANS 1024 // HDDA regions per ray (safety cap)
#endif
#ifndef NVDB_MAX_EVENTS
#define NVDB_MAX_EVENTS 4096 // tentative collisions per ray (safety cap)
#endif

// Descriptor slots: set 0 bindings 0..47 common/wavefront, 48..53 guide, 56..66 temporal_denoise, 72..76 curves;
// NanoVDB takes 80..84.
#ifndef NVDB_SET
#define NVDB_SET 0
#endif
#ifndef NVDB_BIND_BUFFER
#define NVDB_BIND_BUFFER 80
#endif
#ifndef NVDB_BIND_PARAMS
#define NVDB_BIND_PARAMS 81
#endif
#ifndef NVDB_BIND_RAYS
#define NVDB_BIND_RAYS 82
#endif
#ifndef NVDB_BIND_OUT
#define NVDB_BIND_OUT 83
#endif

[[vk::binding(NVDB_BIND_BUFFER, NVDB_SET)]] StructuredBuffer<uint> gNvdbBuf;

// ---------------------------------------------------------------------------------------------------------------
// Layout constants (PNanoVDB.h, FloatGrid)
// ---------------------------------------------------------------------------------------------------------------
static const uint NVDB_MAGIC_LO = 0x6f6e614eu;   // "Nano"
static const uint NVDB_MAGIC_HI_0 = 0x30424456u; // "VDB0"
static const uint NVDB_MAGIC_HI_1 = 0x31424456u; // "VDB1"
static const uint NVDB_GRID_OFF_VERSION = 16u;
static const uint NVDB_GRID_OFF_FLAGS = 20u;
static const uint NVDB_GRID_OFF_GRID_SIZE = 32u; // u64: the grid's bytes
static const uint NVDB_GRID_OFF_MAP = 296u;
static const uint NVDB_GRID_OFF_GRID_TYPE = 636u;
static const uint NVDB_GRID_SIZE = 672u;
static const uint NVDB_GRID_TYPE_FLOAT = 1u;
static const uint NVDB_GRID_FLAG_HAS_MINMAX = 4u; // 1 << 2

static const uint NVDB_MAP_OFF_MATF = 0u;
static const uint NVDB_MAP_OFF_INVMATF = 36u;
static const uint NVDB_MAP_OFF_VECF = 72u;

static const uint NVDB_TREE_OFF_LEAF = 0u;  // nodeOffset[0]: the first leaf, the others after it
static const uint NVDB_TREE_OFF_ROOT = 24u; // nodeOffset[3]

static const uint NVDB_ROOT_OFF_BBOX_MIN = 0u;
static const uint NVDB_ROOT_OFF_BBOX_MAX = 12u;
static const uint NVDB_ROOT_OFF_TABLE_SIZE = 24u;
static const uint NVDB_ROOT_OFF_BACKGROUND = 28u;
static const uint NVDB_ROOT_OFF_MAX = 36u;
static const uint NVDB_ROOT_SIZE = 64u;
static const uint NVDB_ROOT_TILE_OFF_KEY = 0u;
static const uint NVDB_ROOT_TILE_OFF_CHILD = 8u;
static const uint NVDB_ROOT_TILE_OFF_STATE = 16u;
static const uint NVDB_ROOT_TILE_OFF_VALUE = 20u;
static const uint NVDB_ROOT_TILE_SIZE = 32u;

static const uint NVDB_UPPER_OFF_CHILD_MASK = 4128u;
static const uint NVDB_UPPER_OFF_MAX = 8228u;
static const uint NVDB_UPPER_OFF_TABLE = 8256u;

static const uint NVDB_LOWER_OFF_CHILD_MASK = 544u;
static const uint NVDB_LOWER_OFF_MAX = 1060u;
static const uint NVDB_LOWER_OFF_TABLE = 1088u;

static const uint NVDB_LEAF_OFF_MAX = 84u;
static const uint NVDB_LEAF_OFF_TABLE = 96u;
static const uint NVDB_LEAF_SIZE = 2144u;

static const uint NVDB_DIM_ROOT_TILE = 4096u;
static const uint NVDB_DIM_UPPER_TILE = 128u;
static const uint NVDB_DIM_LEAF = 8u;

static const float NVDB_INF = 1e30;

// ---------------------------------------------------------------------------------------------------------------
// Raw reads
// ---------------------------------------------------------------------------------------------------------------
uint nvdbReadU32(uint addr) { return gNvdbBuf[addr >> 2u]; }
int nvdbReadI32(uint addr) { return asint(gNvdbBuf[addr >> 2u]); }
float nvdbReadF32(uint addr) { return asfloat(gNvdbBuf[addr >> 2u]); }
int3 nvdbReadCoord(uint addr) { return int3(nvdbReadI32(addr), nvdbReadI32(addr + 4u), nvdbReadI32(addr + 8u)); }
// int64 node offset -> 32-bit relative byte offset (two's complement wraps correctly for addition)
uint nvdbReadOffset(uint addr) { return nvdbReadU32(addr); }

bool nvdbMaskBit(uint maskAddr, uint n) { return ((nvdbReadU32(maskAddr + 4u * (n >> 5u)) >> (n & 31u)) & 1u) != 0u; }

// ---------------------------------------------------------------------------------------------------------------
// Grid header
// ---------------------------------------------------------------------------------------------------------------
bool nanovdbGridValid(uint grid) {
    if (nvdbReadU32(grid) != NVDB_MAGIC_LO) return false;
    uint hi = nvdbReadU32(grid + 4u);
    if (hi != NVDB_MAGIC_HI_0 && hi != NVDB_MAGIC_HI_1) return false;
    uint major = nvdbReadU32(grid + NVDB_GRID_OFF_VERSION) >> 21u;
    if (major < 32u) return false;
    return nvdbReadU32(grid + NVDB_GRID_OFF_GRID_TYPE) == NVDB_GRID_TYPE_FLOAT;
}

uint nvdbRootAddr(uint grid) {
    uint tree = grid + NVDB_GRID_SIZE;
    return tree + nvdbReadOffset(tree + NVDB_TREE_OFF_ROOT);
}

// world -> index (row-major float map, NanoVDB pnanovdb_map_apply_inverse[_jacobi])
float3 nanovdbWorldToIndex(uint grid, float3 w) {
    uint m = grid + NVDB_GRID_OFF_MAP;
    float3 d = w - float3(nvdbReadF32(m + NVDB_MAP_OFF_VECF), nvdbReadF32(m + NVDB_MAP_OFF_VECF + 4u),
                          nvdbReadF32(m + NVDB_MAP_OFF_VECF + 8u));
    uint im = m + NVDB_MAP_OFF_INVMATF;
    return float3(nvdbReadF32(im) * d.x + nvdbReadF32(im + 4u) * d.y + nvdbReadF32(im + 8u) * d.z,
                  nvdbReadF32(im + 12u) * d.x + nvdbReadF32(im + 16u) * d.y + nvdbReadF32(im + 20u) * d.z,
                  nvdbReadF32(im + 24u) * d.x + nvdbReadF32(im + 28u) * d.y + nvdbReadF32(im + 32u) * d.z);
}
float3 nanovdbWorldToIndexDir(uint grid, float3 d) {
    uint im = grid + NVDB_GRID_OFF_MAP + NVDB_MAP_OFF_INVMATF;
    return float3(nvdbReadF32(im) * d.x + nvdbReadF32(im + 4u) * d.y + nvdbReadF32(im + 8u) * d.z,
                  nvdbReadF32(im + 12u) * d.x + nvdbReadF32(im + 16u) * d.y + nvdbReadF32(im + 20u) * d.z,
                  nvdbReadF32(im + 24u) * d.x + nvdbReadF32(im + 28u) * d.y + nvdbReadF32(im + 32u) * d.z);
}
float3 nanovdbIndexToWorld(uint grid, float3 i) {
    uint m = grid + NVDB_GRID_OFF_MAP;
    uint fm = m + NVDB_MAP_OFF_MATF;
    float3 v = float3(nvdbReadF32(m + NVDB_MAP_OFF_VECF), nvdbReadF32(m + NVDB_MAP_OFF_VECF + 4u),
                      nvdbReadF32(m + NVDB_MAP_OFF_VECF + 8u));
    return v + float3(nvdbReadF32(fm) * i.x + nvdbReadF32(fm + 4u) * i.y + nvdbReadF32(fm + 8u) * i.z,
                      nvdbReadF32(fm + 12u) * i.x + nvdbReadF32(fm + 16u) * i.y + nvdbReadF32(fm + 20u) * i.z,
                      nvdbReadF32(fm + 24u) * i.x + nvdbReadF32(fm + 28u) * i.y + nvdbReadF32(fm + 32u) * i.z);
}

// ---------------------------------------------------------------------------------------------------------------
// Read accessor (caches the last leaf / lower / upper node, like nanovdb::ReadAccessor)
// ---------------------------------------------------------------------------------------------------------------
struct NvdbAccessor {
    uint grid;
    uint root;
    uint tileCount;
    float background;
    bool hasStats;
    float globalMajorant; // used where a node max stat would be, when the grid has no stats
    int3 leafKey;
    uint leafAddr;
    int3 lowerKey;
    uint lowerAddr;
    int3 upperKey;
    uint upperAddr;
};

static const int NVDB_NO_KEY = 0x7fffffff;

NvdbAccessor nanovdbAccessorInit(uint grid, float globalMajorant) {
    NvdbAccessor a;
    a.grid = grid;
    a.root = nvdbRootAddr(grid);
    a.tileCount = nvdbReadU32(a.root + NVDB_ROOT_OFF_TABLE_SIZE);
    a.background = nvdbReadF32(a.root + NVDB_ROOT_OFF_BACKGROUND);
    a.hasStats = (nvdbReadU32(grid + NVDB_GRID_OFF_FLAGS) & NVDB_GRID_FLAG_HAS_MINMAX) != 0u;
    a.globalMajorant = globalMajorant;
    a.leafKey = int3(NVDB_NO_KEY, NVDB_NO_KEY, NVDB_NO_KEY);
    a.lowerKey = a.leafKey;
    a.upperKey = a.leafKey;
    a.leafAddr = 0u;
    a.lowerAddr = 0u;
    a.upperAddr = 0u;
    return a;
}

// Root key (single 64-bit key): (k >> 12) | (j >> 12) << 21 | (i >> 12) << 42, as two words.
uint2 nvdbRootKey(int3 ijk) {
    uint iu = uint(ijk.x) >> 12u;
    uint ju = uint(ijk.y) >> 12u;
    uint ku = uint(ijk.z) >> 12u;
    return uint2(ku | (ju << 21u), (iu << 10u) | (ju >> 11u));
}

// Linear root-table search (as PNanoVDB). Returns the tile address or 0.
uint nvdbRootFindTile(NvdbAccessor a, int3 ijk) {
    uint2 key = nvdbRootKey(ijk);
    uint tile = a.root + NVDB_ROOT_SIZE;
    for (uint i = 0u; i < a.tileCount; ++i) {
        if (nvdbReadU32(tile + NVDB_ROOT_TILE_OFF_KEY) == key.x && nvdbReadU32(tile + NVDB_ROOT_TILE_OFF_KEY + 4u) == key.y) {
            return tile;
        }
        tile += NVDB_ROOT_TILE_SIZE;
    }
    return 0u;
}

uint nvdbUpperIndex(int3 ijk) {
    return ((uint(ijk.x & 4095) >> 7u) << 10u) | ((uint(ijk.y & 4095) >> 7u) << 5u) | (uint(ijk.z & 4095) >> 7u);
}
uint nvdbLowerIndex(int3 ijk) {
    return ((uint(ijk.x & 127) >> 3u) << 8u) | ((uint(ijk.y & 127) >> 3u) << 4u) | (uint(ijk.z & 127) >> 3u);
}
uint nvdbLeafIndex(int3 ijk) { return (uint(ijk.x & 7) << 6u) | (uint(ijk.y & 7) << 3u) | uint(ijk.z & 7); }

// Region located around a voxel.
struct NvdbLoc {
    uint dim;    // size of the region in voxels: 4096 (root miss / root tile), 128 (upper tile), 8 (lower tile / leaf)
    bool isLeaf; // addr is a leaf node
    uint addr;   // leaf address when isLeaf
    float value; // tile / background value when !isLeaf
};

// Descend to the deepest node containing ijk, filling the accessor caches.
NvdbLoc nvdbLocate(inout NvdbAccessor a, int3 ijk) {
    NvdbLoc loc;
    loc.isLeaf = false;
    loc.addr = 0u;
    loc.value = a.background;
    int3 kLeaf = ijk & int3(~7, ~7, ~7);
    if (all(kLeaf == a.leafKey)) {
        loc.dim = NVDB_DIM_LEAF;
        loc.isLeaf = true;
        loc.addr = a.leafAddr;
        return loc;
    }
    int3 kLower = ijk & int3(~127, ~127, ~127);
    int3 kUpper = ijk & int3(~4095, ~4095, ~4095);
    uint lower = 0u;
    if (all(kLower == a.lowerKey)) {
        lower = a.lowerAddr;
    } else {
        uint upper = 0u;
        if (all(kUpper == a.upperKey)) {
            upper = a.upperAddr;
        } else {
            uint tile = nvdbRootFindTile(a, ijk);
            if (tile == 0u) {
                loc.dim = NVDB_DIM_ROOT_TILE;
                loc.value = a.background;
                return loc;
            }
            uint child = nvdbReadOffset(tile + NVDB_ROOT_TILE_OFF_CHILD);
            uint childHi = nvdbReadU32(tile + NVDB_ROOT_TILE_OFF_CHILD + 4u);
            if (child == 0u && childHi == 0u) {
                loc.dim = NVDB_DIM_ROOT_TILE;
                loc.value = nvdbReadF32(tile + NVDB_ROOT_TILE_OFF_VALUE);
                return loc;
            }
            upper = a.root + child;
            a.upperKey = kUpper;
            a.upperAddr = upper;
        }
        uint n = nvdbUpperIndex(ijk);
        uint entry = upper + NVDB_UPPER_OFF_TABLE + 8u * n;
        if (!nvdbMaskBit(upper + NVDB_UPPER_OFF_CHILD_MASK, n)) {
            loc.dim = NVDB_DIM_UPPER_TILE;
            loc.value = nvdbReadF32(entry);
            return loc;
        }
        lower = upper + nvdbReadOffset(entry);
        a.lowerKey = kLower;
        a.lowerAddr = lower;
    }
    uint m = nvdbLowerIndex(ijk);
    uint lentry = lower + NVDB_LOWER_OFF_TABLE + 8u * m;
    if (!nvdbMaskBit(lower + NVDB_LOWER_OFF_CHILD_MASK, m)) {
        loc.dim = NVDB_DIM_LEAF;
        loc.value = nvdbReadF32(lentry);
        return loc;
    }
    uint leaf = lower + nvdbReadOffset(lentry);
    a.leafKey = kLeaf;
    a.leafAddr = leaf;
    loc.dim = NVDB_DIM_LEAF;
    loc.isLeaf = true;
    loc.addr = leaf;
    return loc;
}

// Voxel value at integer index coordinate ijk.
float nanovdbGetValue(inout NvdbAccessor a, int3 ijk) {
    NvdbLoc loc = nvdbLocate(a, ijk);
    if (loc.isLeaf) return nvdbReadF32(loc.addr + NVDB_LEAF_OFF_TABLE + 4u * nvdbLeafIndex(ijk));
    return loc.value;
}

// Upper bound of every voxel value in the aligned region of size `dim` (8, 128 or 4096) containing ijk.
// Tiles are exact; nodes use their max stat (or the global majorant without stats); background counts too.
float nvdbRegionMax(inout NvdbAccessor a, int3 ijk, uint dim) {
    uint tile = nvdbRootFindTile(a, ijk);
    if (tile == 0u) return a.background;
    uint child = nvdbReadOffset(tile + NVDB_ROOT_TILE_OFF_CHILD);
    uint childHi = nvdbReadU32(tile + NVDB_ROOT_TILE_OFF_CHILD + 4u);
    if (child == 0u && childHi == 0u) return nvdbReadF32(tile + NVDB_ROOT_TILE_OFF_VALUE);
    uint upper = a.root + child;
    if (dim >= NVDB_DIM_ROOT_TILE) {
        return a.hasStats ? max(nvdbReadF32(upper + NVDB_UPPER_OFF_MAX), a.background) : a.globalMajorant;
    }
    uint n = nvdbUpperIndex(ijk);
    uint entry = upper + NVDB_UPPER_OFF_TABLE + 8u * n;
    if (!nvdbMaskBit(upper + NVDB_UPPER_OFF_CHILD_MASK, n)) return nvdbReadF32(entry);
    uint lower = upper + nvdbReadOffset(entry);
    if (dim >= NVDB_DIM_UPPER_TILE) {
        return a.hasStats ? max(nvdbReadF32(lower + NVDB_LOWER_OFF_MAX), a.background) : a.globalMajorant;
    }
    uint m = nvdbLowerIndex(ijk);
    uint lentry = lower + NVDB_LOWER_OFF_TABLE + 8u * m;
    if (!nvdbMaskBit(lower + NVDB_LOWER_OFF_CHILD_MASK, m)) return nvdbReadF32(lentry);
    uint leaf = lower + nvdbReadOffset(lentry);
    return a.hasStats ? max(nvdbReadF32(leaf + NVDB_LEAF_OFF_MAX), a.background) : a.globalMajorant;
}

// ---------------------------------------------------------------------------------------------------------------
// Sampling (values live at integer index coordinates, as nanovdb::SampleFromVoxels)
// ---------------------------------------------------------------------------------------------------------------
float nanovdbSampleNearest(inout NvdbAccessor a, float3 indexPos) {
    return nanovdbGetValue(a, int3(floor(indexPos + 0.5)));
}

float nanovdbSampleTrilinear(inout NvdbAccessor a, float3 indexPos) {
    float3 f = floor(indexPos);
    int3 i0 = int3(f);
    float3 w = indexPos - f;
    float c000 = nanovdbGetValue(a, i0);
    float c001 = nanovdbGetValue(a, i0 + int3(0, 0, 1));
    float c010 = nanovdbGetValue(a, i0 + int3(0, 1, 0));
    float c011 = nanovdbGetValue(a, i0 + int3(0, 1, 1));
    float c100 = nanovdbGetValue(a, i0 + int3(1, 0, 0));
    float c101 = nanovdbGetValue(a, i0 + int3(1, 0, 1));
    float c110 = nanovdbGetValue(a, i0 + int3(1, 1, 0));
    float c111 = nanovdbGetValue(a, i0 + int3(1, 1, 1));
    float c00 = lerp(c000, c001, w.z);
    float c01 = lerp(c010, c011, w.z);
    float c10 = lerp(c100, c101, w.z);
    float c11 = lerp(c110, c111, w.z);
    return lerp(lerp(c00, c01, w.y), lerp(c10, c11, w.y), w.x);
}

float nanovdbSampleWorld(inout NvdbAccessor a, float3 worldPos, bool trilinear) {
    float3 ip = nanovdbWorldToIndex(a.grid, worldPos);
    return trilinear ? nanovdbSampleTrilinear(a, ip) : nanovdbSampleNearest(a, ip);
}

// ---------------------------------------------------------------------------------------------------------------
// HDDA
// ---------------------------------------------------------------------------------------------------------------
struct NvdbRay {
    float3 o;    // index-space origin
    float3 d;    // index-space direction (NOT normalised: t is the caller's world-space parameter)
    float3 invD;
    float eps;   // t nudge equal to ~1e-4 voxel
};

NvdbRay nanovdbMakeRay(uint grid, float3 worldO, float3 worldD) {
    NvdbRay r;
    r.o = nanovdbWorldToIndex(grid, worldO);
    r.d = nanovdbWorldToIndexDir(grid, worldD);
    r.invD = float3(abs(r.d.x) > 1e-30 ? 1.0 / r.d.x : NVDB_INF,
                    abs(r.d.y) > 1e-30 ? 1.0 / r.d.y : NVDB_INF,
                    abs(r.d.z) > 1e-30 ? 1.0 / r.d.z : NVDB_INF);
    r.eps = 1e-4 / max(length(r.d), 1e-30);
    return r;
}

struct NvdbSpan {
    float t0;
    float t1;
    float majorant; // un-scaled grid units (multiply by the density scale)
    uint dim;
};

// Clip [tMin, tMax] to the root's active index bbox (inflated by one voxel for the filter footprint).
bool nanovdbClipRay(NvdbAccessor a, NvdbRay r, inout float tMin, inout float tMax) {
    float3 lo = float3(nvdbReadCoord(a.root + NVDB_ROOT_OFF_BBOX_MIN)) - 1.0;
    float3 hi = float3(nvdbReadCoord(a.root + NVDB_ROOT_OFF_BBOX_MAX)) + 2.0;
    if (any(lo > hi)) return false; // empty grid
    float3 t0 = (lo - r.o) * r.invD;
    float3 t1 = (hi - r.o) * r.invD;
    float3 tn = min(t0, t1);
    float3 tf = max(t0, t1);
    // axis-parallel rays: inside the slab -> unbounded, outside -> no hit
    [unroll]
    for (int k = 0; k < 3; ++k) {
        if (abs(r.d[k]) <= 1e-30) {
            bool inside = r.o[k] >= lo[k] && r.o[k] <= hi[k];
            tn[k] = inside ? -NVDB_INF : NVDB_INF;
            tf[k] = inside ? NVDB_INF : -NVDB_INF;
        }
    }
    tMin = max(tMin, max(tn.x, max(tn.y, tn.z)));
    tMax = min(tMax, min(tf.x, min(tf.y, tf.z)));
    return tMin < tMax;
}

// One HDDA step from t: the region around the ray at t (+ eps), its exit t1 (<= tEnd) and its majorant.
NvdbSpan nanovdbHddaStep(inout NvdbAccessor a, NvdbRay r, float t, float tEnd, bool trilinear) {
    NvdbSpan sp;
    sp.t0 = t;
    // nearest sampling reads voxel floor(p + 0.5): shift the lattice by half a voxel so regions own their samples
    float shift = trilinear ? 0.0 : 0.5;
    float3 p = r.o + r.d * (t + r.eps) + shift;
    int3 ijk = int3(floor(p));
    NvdbLoc loc = nvdbLocate(a, ijk);
    uint dim = loc.dim;
    int idim = int(dim);
    int3 lo = ijk & int3(-idim, -idim, -idim);
    float3 blo = float3(lo) - shift;
    float3 bhi = blo + float(dim);
    // exit through the far slab of each axis
    float3 tx = (float3(r.d.x >= 0.0 ? bhi.x : blo.x, r.d.y >= 0.0 ? bhi.y : blo.y, r.d.z >= 0.0 ? bhi.z : blo.z) - r.o) * r.invD;
    tx = float3(abs(r.d.x) > 1e-30 ? tx.x : NVDB_INF, abs(r.d.y) > 1e-30 ? tx.y : NVDB_INF, abs(r.d.z) > 1e-30 ? tx.z : NVDB_INF);
    float tExit = min(tx.x, min(tx.y, tx.z));
    sp.t1 = min(max(tExit, t + r.eps), tEnd);
    sp.dim = dim;

    float maj;
    if (!trilinear) {
        maj = loc.isLeaf ? nvdbRegionMax(a, ijk, dim) : loc.value;
    } else {
        // the region reads voxels [lo, lo + dim]: max over itself and its 7 positive neighbours at the same level
        maj = loc.isLeaf ? nvdbRegionMax(a, lo, dim) : loc.value;
        [unroll]
        for (int k = 1; k < 8; ++k) {
            int3 off = int3((k & 1) != 0 ? idim : 0, (k & 2) != 0 ? idim : 0, (k & 4) != 0 ? idim : 0);
            maj = max(maj, nvdbRegionMax(a, lo + off, dim));
        }
    }
    sp.majorant = max(maj, 0.0);
    return sp;
}

// ---------------------------------------------------------------------------------------------------------------
// Delta / ratio tracking (caller supplies the RNG state; densityScale turns grid values into extinction / world unit)
// ---------------------------------------------------------------------------------------------------------------
uint nvdbPcg(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (w >> 22u) ^ w;
}
float nvdbRand(inout uint state) { return float(nvdbPcg(state) >> 8u) * (1.0 / 16777216.0); }

struct NvdbTrackResult {
    bool collided;  // real collision found (delta tracking)
    float t;        // collision distance (delta) or tMax
    float transmittance; // ratio tracking estimate
    uint spans;     // HDDA regions visited
    uint events;    // tentative collisions evaluated (density lookups)
    bool capped;    // a safety cap was hit (result biased; raise NVDB_MAX_*)
};

// Woodcock delta tracking with per-region majorants: within a region tentative collisions are drawn at rate
// majorant; a candidate past the region's end restarts at that end with the next region's majorant (memoryless,
// so the estimator stays unbiased). Accepts with probability density / majorant.
NvdbTrackResult nanovdbDeltaTrack(inout NvdbAccessor a, float3 worldO, float3 worldD, float tMin, float tMax,
                                  float densityScale, bool trilinear, inout uint rng) {
    NvdbTrackResult res;
    res.collided = false;
    res.t = tMax;
    res.transmittance = 1.0;
    res.spans = 0u;
    res.events = 0u;
    res.capped = false;
    if (!(densityScale > 0.0)) return res;
    NvdbRay r = nanovdbMakeRay(a.grid, worldO, worldD);
    float t = tMin;
    float tEnd = tMax;
    if (!nanovdbClipRay(a, r, t, tEnd)) return res;
    while (t < tEnd) {
        if (res.spans >= NVDB_MAX_SPANS || res.events >= NVDB_MAX_EVENTS) {
            res.capped = true;
            break;
        }
        NvdbSpan sp = nanovdbHddaStep(a, r, t, tEnd, trilinear);
        res.spans++;
        float maj = sp.majorant * densityScale;
        if (maj > 0.0) {
            float tt = t;
            for (;;) {
                tt -= log(max(1.0 - nvdbRand(rng), 1e-30)) / maj;
                if (tt >= sp.t1) break;
                res.events++;
                float3 ip = r.o + r.d * tt;
                float dens = (trilinear ? nanovdbSampleTrilinear(a, ip) : nanovdbSampleNearest(a, ip)) * densityScale;
                if (nvdbRand(rng) * maj < dens) {
                    res.collided = true;
                    res.t = tt;
                    res.transmittance = 0.0;
                    return res;
                }
                if (res.events >= NVDB_MAX_EVENTS) {
                    res.capped = true;
                    break;
                }
            }
        }
        t = sp.t1;
    }
    return res;
}

// Ratio tracking (Novak et al. 2014) with per-region majorants: T *= 1 - density / majorant at each tentative
// collision. Russian roulette below 0.1 keeps it unbiased while bounding the work.
NvdbTrackResult nanovdbRatioTrackTransmittance(inout NvdbAccessor a, float3 worldO, float3 worldD, float tMin,
                                               float tMax, float densityScale, bool trilinear, inout uint rng) {
    NvdbTrackResult res;
    res.collided = false;
    res.t = tMax;
    res.transmittance = 1.0;
    res.spans = 0u;
    res.events = 0u;
    res.capped = false;
    if (!(densityScale > 0.0)) return res;
    NvdbRay r = nanovdbMakeRay(a.grid, worldO, worldD);
    float t = tMin;
    float tEnd = tMax;
    if (!nanovdbClipRay(a, r, t, tEnd)) return res;
    float tr = 1.0;
    while (t < tEnd && tr > 0.0) {
        if (res.spans >= NVDB_MAX_SPANS || res.events >= NVDB_MAX_EVENTS) {
            res.capped = true;
            break;
        }
        NvdbSpan sp = nanovdbHddaStep(a, r, t, tEnd, trilinear);
        res.spans++;
        float maj = sp.majorant * densityScale;
        if (maj > 0.0) {
            float tt = t;
            for (;;) {
                tt -= log(max(1.0 - nvdbRand(rng), 1e-30)) / maj;
                if (tt >= sp.t1) break;
                res.events++;
                float3 ip = r.o + r.d * tt;
                float dens = (trilinear ? nanovdbSampleTrilinear(a, ip) : nanovdbSampleNearest(a, ip)) * densityScale;
                tr *= max(1.0 - dens / maj, 0.0);
                if (tr < 0.1) {
                    if (nvdbRand(rng) >= tr * 10.0) {
                        tr = 0.0;
                        break;
                    }
                    tr = 0.1;
                }
                if (res.events >= NVDB_MAX_EVENTS) {
                    res.capped = true;
                    break;
                }
            }
        }
        t = sp.t1;
    }
    res.transmittance = tr;
    return res;
}

// ---------------------------------------------------------------------------------------------------------------
// Kernel: per-ray transmittance + first collision through one grid (validation, transmittance baking)
// ---------------------------------------------------------------------------------------------------------------
#if NVDB_ENABLE_KERNELS

struct NvdbParams {
    uint rayCount;
    uint gridByteOffset;
    float densityScale;
    float globalMajorant;
    uint seed;
    uint trilinear;   // 0 nearest, 1 trilinear
    uint spp;         // ratio-tracking estimates averaged per ray
    uint pad;
};

struct NvdbRayIn {
    float4 originTMin;
    float4 dirTMax;
};

[[vk::binding(NVDB_BIND_PARAMS, NVDB_SET)]] ConstantBuffer<NvdbParams> gNvdbParams;
[[vk::binding(NVDB_BIND_RAYS, NVDB_SET)]] StructuredBuffer<NvdbRayIn> gNvdbRays;
// x transmittance (ratio tracking mean), y first-collision t (delta tracking, -1 = none),
// z mean HDDA spans per estimate, w flags (bit0 invalid grid, bit1 safety cap hit)
[[vk::binding(NVDB_BIND_OUT, NVDB_SET)]] RWStructuredBuffer<float4> gNvdbOut;

[shader("compute")]
[numthreads(64, 1, 1)]
void csNvdbTransmittance(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gNvdbParams.rayCount) return;
    uint grid = gNvdbParams.gridByteOffset;
    if (!nanovdbGridValid(grid)) {
        gNvdbOut[i] = float4(1.0, -1.0, 0.0, 1.0);
        return;
    }
    NvdbRayIn ray = gNvdbRays[i];
    NvdbAccessor acc = nanovdbAccessorInit(grid, gNvdbParams.globalMajorant);
    bool tri = gNvdbParams.trilinear != 0u;
    uint rng = i * 0x9E3779B9u + gNvdbParams.seed * 0x85EBCA6Bu + 1u;
    uint spp = max(gNvdbParams.spp, 1u);
    float trSum = 0.0;
    float spans = 0.0;
    bool capped = false;
    for (uint s = 0u; s < spp; ++s) {
        NvdbTrackResult rt = nanovdbRatioTrackTransmittance(acc, ray.originTMin.xyz, ray.dirTMax.xyz, ray.originTMin.w,
                                                            ray.dirTMax.w, gNvdbParams.densityScale, tri, rng);
        trSum += rt.transmittance;
        spans += float(rt.spans);
        capped = capped || rt.capped;
    }
    NvdbTrackResult dt = nanovdbDeltaTrack(acc, ray.originTMin.xyz, ray.dirTMax.xyz, ray.originTMin.w, ray.dirTMax.w,
                                           gNvdbParams.densityScale, tri, rng);
    capped = capped || dt.capped;
    gNvdbOut[i] = float4(trSum / float(spp), dt.collided ? dt.t : -1.0, spans / float(spp), capped ? 2.0 : 0.0);
}

#endif // NVDB_ENABLE_KERNELS

#endif // LUNA_NANOVDB_HDDA_SLANG
