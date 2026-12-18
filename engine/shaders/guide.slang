// Luna v3 M4 §3: unbiased GPU spatial-hash vMF path guiding.
//
// Self-contained module: it includes nothing and every helper is `guide`-prefixed, so it compiles on its own (entry
// points csWfGuideRecord / csWfGuideFit) and can later be #included after common.slang by wavefront.slang (define
// GUIDE_NO_ENTRY_POINTS there) for the sampling side (guideLookup / sampleVmfGuide / pdfVmfGuide). Wiring (build.rs
// targets, renderer buffers, csWfShade's one-sample MIS) is M4's integration step; nothing here is bound yet.
//
// Data structure (animation-safe: zero popping in camera moves)
//   A world-space 3D grid of cubic cells quantised against a FIXED scene AABB (the union of the shot's bounds, set
//   once by the host; never sized by camera distance, so cell boundaries never move from frame to frame), plus the
//   dominant axis of the geometric normal (6 bins, so the two sides of a thin wall never share a cell). The cell key
//   is hashed into an open-addressed table (power-of-two slot count, GUIDE_PROBES linear probes, 32-bit checksum).
//   Each slot holds a GUIDE_MAX_LOBES (2..4, default 3) von Mises-Fisher mixture over the full sphere of incident
//   directions, as seen from the cell centre:
//     GuideCell   (model, read when sampling)   16 B header + 8 B / lobe   (mu oct16, kappa f16, weight f16)
//     GuideStats  (running EM statistics)        8 B header + 8 B / lobe   (f16 S_k, f16 R_k.xyz)
//     accumulator (this fit interval, atomics)   8 B header + 16 B / lobe  (fixed point, signed two's complement)
//   = 32 B / lobe + 32 B: 96 B (2 lobes), 128 B (3, default), 160 B (4) per cell.
//   VRAM at the default 3 lobes: 256 K slots = 32 MB (4 GB GPUs), 512 K = 64 MB, 1 M = 128 MB, 2 M = 256 MB (>= 24 GB).
//
// Training (online / stepwise EM)
//   csWfShade (or the path's end, once the radiance arriving along each indirect segment is known) appends
//   GuideTrainSample {hitPos, distance to the next vertex, incident direction, incident radiance luma, the pdf the
//   direction was sampled with}. csWfGuideRecord (one thread per sample) finds / claims the cell, re-projects the
//   direction to the cell centre (parallax compensation: the point it came from is hitPos + dir * distance), and does
//   the E-step against the cell's current mixture: responsibilities gamma_k, accumulated atomically as gamma_k * w and
//   gamma_k * w * dir with w = luma / pdf (the target is proportional to incident radiance). csWfGuideFit (one thread
//   per slot, every 4..8 samples per pixel) does the M-step: it blends the interval's normalised statistics into the
//   running ones with step eta = W_new / (decay * W_old + W_new), then sets weights (Dirichlet prior), axes
//   mu_k = normalize(R_k) and concentrations from the MAP-regularised mean resultant length (Banerjee's
//   kappa = r (3 - r^2) / (1 - r^2), r pulled toward GUIDE_PRIOR_RBAR, kappa clamped to [GUIDE_KAPPA_MIN, kappaMax]);
//   a lobe whose share falls under GUIDE_LOBE_RESPAWN is re-seeded, so lobes never collapse.
//
// Unbiased sampling (one-sample MIS)
//   For non-delta lobes with roughness >= GUIDE_MIN_ROUGHNESS, pick the guide with probability beta = 0.5 * confidence
//   (confidence = smoothstep(0, N0, effective sample count)), else the BSDF; whichever was picked, the sample's pdf is
//   the exact mixture  p_mix = (1 - beta) * p_bsdf + beta * p_guide  (guideMixPdf). beta depends only on the cell and
//   the material (never on the sampled direction) and (1 - beta) >= 0.5 keeps the BSDF's full support, so the
//   estimator converges to exactly the brute-force image; the guide only lowers variance.

// Rank 10: hierarchy, product and volumes
//   Hashed octree: a cell's key also carries its level (0 = the grid above, level L = cells 2^L times finer). A fit
//   marks a cell split once its effective sample count passes a parallax-aware threshold (GuideParams.misc.z = the
//   deepest level, 0 = the flat hash; misc.w = the claimed-slot cap that stops splitting): N0 x GUIDE_SPLIT_NEAR when
//   the cell's size is a large share of the distance to its radiance sources (cellSize / dist > GUIDE_PARALLAX_TAU:
//   parallax re-projection is least accurate there, Ruppert et al. 2020), else N0 x GUIDE_SPLIT_FAR. Training samples
//   then land in the deepest claimed child; lookups descend while a child is fitted with >= half the confidence count,
//   so a fresh child never replaces its parent's model before it has learned its own. The claimed-slot count is
//   gGuideSampleCount[1] (the host clears only word 0 per interval).
//   Product guiding (guideProductCosine): for diffuse-dominated lobes the mixture is multiplied by a vMF fit of the
//   clamped cosine around the shading normal (kappa 2.18853), each product again a vMF (closed form), weights
//   renormalised; sampling and pdf use that same product mixture, so the one-sample MIS stays exact.
//   Volumes: normal bin GUIDE_BIN_VOLUME (6) is the medium's own cell (training samples carry GUIDE_VOLUME_CODE as
//   their normal, which guideOctEncode never produces); a volume scatter picks the guide with probability
//   guideVolumeBeta (<= 0.5, less for strongly anisotropic phase functions) and weighs phase / mixture pdf.
//   Volume product (guideLookupVolume -> guideProductPhase): the medium's mixture is multiplied by a vMF fit of the
//   Henyey-Greenstein lobe (axis = the ray's direction, flipped for g < 0; kappa from the mean cosine |g|), the same
//   closed-form product as the cosine's. The phase function itself keeps its 1 - beta share of the samples, and the
//   scatter, its path weight and the volume NEE's MIS all read the one product mixture, so the estimate is unbiased.

#ifndef LUNA_GUIDE_SLANG
#define LUNA_GUIDE_SLANG

#ifndef GUIDE_MAX_LOBES
#define GUIDE_MAX_LOBES 3            // 2..4
#endif
#ifndef GUIDE_PROBES
#define GUIDE_PROBES 8
#endif
// Descriptor slots: set 0 bindings 0..41 are common.slang's; the guide takes 48.. so an #include there cannot clash.
#ifndef GUIDE_SET
#define GUIDE_SET 0
#endif
#ifndef GUIDE_BIND_PARAMS
#define GUIDE_BIND_PARAMS 48
#endif
#ifndef GUIDE_BIND_CELLS
#define GUIDE_BIND_CELLS 49
#endif
#ifndef GUIDE_BIND_STATS
#define GUIDE_BIND_STATS 50
#endif
#ifndef GUIDE_BIND_ACCUM
#define GUIDE_BIND_ACCUM 51
#endif
#ifndef GUIDE_BIND_SAMPLES
#define GUIDE_BIND_SAMPLES 52
#endif
#ifndef GUIDE_BIND_SAMPLE_COUNT
#define GUIDE_BIND_SAMPLE_COUNT 53
#endif

static const float GUIDE_PI = 3.14159265358979;
static const float GUIDE_INV_4PI = 0.0795774715459477;
static const float GUIDE_MIN_ROUGHNESS = 0.08;     // below: near-specular, the BSDF alone samples it better
static const float GUIDE_KAPPA_MIN = 0.5;
static const float GUIDE_KAPPA_INIT = 1.5;         // a fresh cell's lobes: broad, so early E-steps spread
static const float GUIDE_PRIOR_RBAR = 0.5;         // MAP prior on the mean resultant length (kappa ~ 1.9)
static const float GUIDE_PRIOR_WEIGHT = 0.2;       // its pseudo-weight, in units of normalised sample weight
static const float GUIDE_DIRICHLET = 0.05;         // weight prior per lobe (share units)
static const float GUIDE_LOBE_RESPAWN = 0.002;     // a lobe whose share falls below this is re-seeded
static const float GUIDE_FIXED_SCALE = 256.0;      // accumulator fixed point
static const uint  GUIDE_MAX_RECORDS = 65536u;     // per cell per fit interval: 65536 * 16 * 256 < 2^31, no overflow
static const float GUIDE_FAR = 60000.0;            // "at infinity" (dome / miss): no parallax

// Rank 10
static const uint  GUIDE_BIN_VOLUME = 6u;          // normal bin of a volume (medium) cell; 7 = none
static const uint  GUIDE_VOLUME_CODE = 0u;         // GuideTrainSample.data.y of a volume sample (no oct16 code is 0)
static const uint  GUIDE_META_FITTED = 8u;
static const uint  GUIDE_META_SPLIT = 16u;         // children (level + 1) take this cell's training samples
static const uint  GUIDE_META_LEVEL_SHIFT = 5u;    // bits 5..6: octree level
static const uint  GUIDE_MAX_DEPTH = 3u;
static const float GUIDE_SPLIT_NEAR = 4.0;         // split at N0 x this when parallax matters (sources close)
static const float GUIDE_SPLIT_FAR = 16.0;         // else at N0 x this
static const float GUIDE_PARALLAX_TAU = 0.25;      // cellSize / source distance above which parallax matters
static const float GUIDE_CHILD_CONF = 0.5;         // a child replaces its parent once nEff >= N0 x this
static const float GUIDE_COSINE_KAPPA = 2.18853;   // vMF fit of the clamped cosine lobe (Herholz et al. 2016)

static const uint GUIDE_FLAG_ENABLED = 1u;         // table.w bits
static const uint GUIDE_FLAG_SAMPLE = 2u;          // sampling allowed (off while the first interval trains)
static const uint GUIDE_FLAG_TRAIN = 4u;           // recording allowed

static const uint GUIDE_ACCUM_STRIDE = 2u + 4u * GUIDE_MAX_LOBES;   // [0] count, [1] w * invDist, then 4 / lobe

struct GuideParams {
    float4 aabbMin;   // xyz: the fixed scene AABB (whole shot), w: 1 / (minimum parallax distance) (0: default)
    float4 aabbMax;   // xyz: max, w: luma normalisation (1 / a typical incident luma; 0 -> 1)
    uint4  table;     // x: slot count (power of two), y: cells along the AABB's longest axis, z: fit index, w: flags
    float4 fit;       // x: EMA decay of old statistics per fit (0.5..0.95), y: kappa max, z: N0 (effective samples
                      //    for full confidence), w: max normalised weight of one sample (<= 16)
    uint4  misc;      // x: training sample capacity, y: frame index, z: deepest octree level (0..3, 0 = flat hash),
                      //    w: claimed-slot cap past which no cell splits
};

struct GuideCell {
    uint  checksum;   // 0: empty slot
    uint  meta;       // bits 0..2: normal bin (0..5, 6 = volume), bit 3: fitted, bit 4: split, bits 5..6: octree level,
                      // bits 8..31: last fit index
    float nEff;       // decayed effective training sample count (0 until the first fit)
    uint  distPack;   // lo f16: mean (harmonic) distance to the radiance sources, hi f16: reserved
    uint2 lobe[GUIDE_MAX_LOBES];   // x: oct16 mu (2 x unorm16), y: f16 kappa | f16 weight << 16
};

struct GuideStats {
    float wTotal;     // running total (decayed) of normalised sample weight
    uint  invDist;    // f16 running mean of w * invDist / invMax (lo), reserved (hi)
    uint2 lobe[GUIDE_MAX_LOBES];   // x: f16 S_k | f16 R_k.x << 16, y: f16 R_k.y | f16 R_k.z << 16
};

// One training sample (32 B): written by the integrator, consumed by csWfGuideRecord.
struct GuideTrainSample {
    float4 posDist;   // xyz: shading point, w: distance to the next vertex (>= GUIDE_FAR: dome / miss)
    uint4  data;      // x: oct16 incident dir (toward the light), y: oct16 geometric normal (GUIDE_VOLUME_CODE: a
                      // volume vertex), z: asuint(luma), w: asuint(pdf)
};

[[vk::binding(GUIDE_BIND_PARAMS, GUIDE_SET)]] ConstantBuffer<GuideParams> gGuide;
[[vk::binding(GUIDE_BIND_CELLS, GUIDE_SET)]] RWStructuredBuffer<GuideCell> gGuideCells;
[[vk::binding(GUIDE_BIND_STATS, GUIDE_SET)]] RWStructuredBuffer<GuideStats> gGuideStats;
[[vk::binding(GUIDE_BIND_ACCUM, GUIDE_SET)]] RWStructuredBuffer<uint> gGuideAccum;
[[vk::binding(GUIDE_BIND_SAMPLES, GUIDE_SET)]] RWStructuredBuffer<GuideTrainSample> gGuideSamples;
[[vk::binding(GUIDE_BIND_SAMPLE_COUNT, GUIDE_SET)]] RWStructuredBuffer<uint> gGuideSampleCount;

// ------------------------------------------------------------------------------------------------- packing helpers

uint guidePackHalf2(float2 v) {
    float2 c = clamp(v, float2(-65000.0), float2(65000.0));
    return (f32tof16(c.x) & 0xFFFFu) | ((f32tof16(c.y) & 0xFFFFu) << 16u);
}

float2 guideUnpackHalf2(uint p) {
    return float2(f16tof32(p & 0xFFFFu), f16tof32(p >> 16u));
}

float2 guideOctWrap(float2 v) {
    return (1.0 - abs(v.yx)) * float2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
}

// unit vector -> oct16 (two unorm16 in one uint)
uint guideOctEncode(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-20);
    float2 e = n.z >= 0.0 ? n.xy : guideOctWrap(n.xy);
    uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * 65535.0));
    return max(q.x | (q.y << 16u), 1u);   // never 0: GUIDE_VOLUME_CODE
}

float3 guideOctDecode(uint p) {
    float2 e = float2(float(p & 0xFFFFu), float(p >> 16u)) * (2.0 / 65535.0) - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.xy += float2(n.x >= 0.0 ? -t : t, n.y >= 0.0 ? -t : t);
    return normalize(n);
}

// Duff et al. 2017 orthonormal basis around n
void guideBasis(float3 n, out float3 t, out float3 b) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

int guideFixed(float v) {
    return int(round(v * GUIDE_FIXED_SCALE));
}

float guideUnfixed(uint v) {
    return float(asint(v)) / GUIDE_FIXED_SCALE;
}

// ----------------------------------------------------------------------------------------------------- the grid

float3 guideExtent() {
    return max(gGuide.aabbMax.xyz - gGuide.aabbMin.xyz, float3(1e-4));
}

float guideCellSize() {
    float3 e = guideExtent();
    return max(max(e.x, e.y), e.z) / float(max(gGuide.table.y, 1u));
}

// Rank 10: octree level L cells are 2^L times finer than level 0's
float guideCellSizeL(uint level) {
    return guideCellSize() / float(1u << level);
}

uint3 guideCellCoordL(float3 p, uint level) {
    float cs0 = guideCellSize();
    uint3 dims = uint3(max(ceil(guideExtent() / cs0), float3(1.0))) << level;
    int3 c = int3(floor((p - gGuide.aabbMin.xyz) / guideCellSizeL(level)));
    return uint3(clamp(c, int3(0), int3(dims) - 1));
}

float3 guideCellCentreL(uint3 c, uint level) {
    return gGuide.aabbMin.xyz + (float3(c) + 0.5) * guideCellSizeL(level);
}

uint3 guideCellCoord(float3 p) {
    return guideCellCoordL(p, 0u);
}

float3 guideCellCentre(uint3 c) {
    return guideCellCentreL(c, 0u);
}

uint guideMaxDepth() {
    return min(gGuide.misc.z, GUIDE_MAX_DEPTH);
}

uint guideCellLevel(uint meta) {
    return (meta >> GUIDE_META_LEVEL_SHIFT) & 3u;
}

// dominant axis of the normal with its sign: 0..5 (+x -x +y -y +z -z)
uint guideNormalBin(float3 n) {
    float3 a = abs(n);
    if (a.x >= a.y && a.x >= a.z) return n.x >= 0.0 ? 0u : 1u;
    if (a.y >= a.z) return n.y >= 0.0 ? 2u : 3u;
    return n.z >= 0.0 ? 4u : 5u;
}

float3 guideBinAxis(uint bin) {
    float s = (bin & 1u) == 0u ? 1.0 : -1.0;
    uint ax = bin >> 1u;
    return ax == 0u ? float3(s, 0.0, 0.0) : (ax == 1u ? float3(0.0, s, 0.0) : float3(0.0, 0.0, s));
}

uint guideMix32(uint h) {   // murmur3 finaliser
    h ^= h >> 16u; h *= 0x85ebca6bu;
    h ^= h >> 13u; h *= 0xc2b2ae35u;
    h ^= h >> 16u;
    return h;
}

uint guideHashKey(uint3 c, uint bin, uint seed) {
    uint h = guideMix32(c.x * 0x9E3779B1u + seed);
    h = guideMix32(h ^ (c.y * 0x85EBCA77u));
    h = guideMix32(h ^ (c.z * 0xC2B2AE3Du));
    return guideMix32(h ^ (bin * 0x27D4EB2Fu));
}

// binLevel: normal bin | octree level << 3 (level 0 keys hash exactly as the flat grid's)
uint guideSlotBase(uint3 c, uint binLevel) {
    return guideHashKey(c, binLevel, 0x1234567u) & (gGuide.table.x - 1u);
}

uint guideChecksum(uint3 c, uint binLevel) {
    return guideHashKey(c, binLevel, 0x89ABCDEu) | 1u;   // never 0 (0 = empty)
}

// read-only lookup: the slot, or 0xFFFFFFFF
uint guideFindSlot(uint3 c, uint bin, uint level = 0u) {
    uint base = guideSlotBase(c, bin | (level << 3u));
    uint chk = guideChecksum(c, bin | (level << 3u));
    uint mask = gGuide.table.x - 1u;
    [unroll]
    for (uint i = 0u; i < GUIDE_PROBES; ++i) {
        uint s = (base + i) & mask;
        uint have = gGuideCells[s].checksum;
        if (have == chk) return s;
        if (have == 0u) return 0xFFFFFFFFu;
    }
    return 0xFFFFFFFFu;
}

// find or claim: the slot, or 0xFFFFFFFF when the probe run is full of other cells
uint guideClaimSlot(uint3 c, uint bin, uint level = 0u) {
    uint base = guideSlotBase(c, bin | (level << 3u));
    uint chk = guideChecksum(c, bin | (level << 3u));
    uint mask = gGuide.table.x - 1u;
    for (uint i = 0u; i < GUIDE_PROBES; ++i) {
        uint s = (base + i) & mask;
        uint prev;
        InterlockedCompareExchange(gGuideCells[s].checksum, 0u, chk, prev);
        if (prev == 0u) {
            // only the claiming thread writes it; nEff stays 0 until the first fit
            gGuideCells[s].meta = bin | (level << GUIDE_META_LEVEL_SHIFT);
            InterlockedAdd(gGuideSampleCount[1], 1u);   // Rank 10: claimed slots (the split cap)
            return s;
        }
        if (prev == chk) return s;
    }
    return 0xFFFFFFFFu;
}

// -------------------------------------------------------------------------------------------------------- vMF math

// vMF density on the sphere: kappa / (4 pi sinh kappa) e^(kappa cos) = kappa / (2 pi (1 - e^-2kappa)) e^(kappa (cos - 1))
float guideVmfPdf(float kappa, float cosT) {
    if (kappa < 1e-4) return GUIDE_INV_4PI;
    float denom = kappa < 1e-3 ? 2.0 * kappa * (1.0 - kappa) : 1.0 - exp(-2.0 * kappa);
    return kappa / (2.0 * GUIDE_PI * denom) * exp(kappa * (min(cosT, 1.0) - 1.0));
}

// exact inverse-CDF sample of a vMF around mu (Jakob 2012); u in [0,1)^2
float3 guideVmfSample(float3 mu, float kappa, float2 u) {
    float w;
    if (kappa < 1e-4) {
        w = 1.0 - 2.0 * u.x;                                   // uniform sphere, matching guideVmfPdf
    } else {
        float e = exp(-2.0 * kappa);
        w = 1.0 + log(max(u.x + (1.0 - u.x) * e, 1e-30)) / kappa;
    }
    w = clamp(w, -1.0, 1.0);
    float s = sqrt(max(0.0, 1.0 - w * w));
    float phi = 2.0 * GUIDE_PI * u.y;
    float3 t, b;
    guideBasis(mu, t, b);
    return normalize(w * mu + s * (cos(phi) * t + sin(phi) * b));
}

// Banerjee et al. 2005: kappa from the mean resultant length r of a 3D vMF
float guideKappaFromRbar(float r) {
    r = clamp(r, 0.0, 0.9995);
    return r * (3.0 - r * r) / (1.0 - r * r);
}

// a fresh cell's lobes: one along the normal bin's axis, the rest 60 degrees off it, spread in azimuth
float3 guideInitAxis(uint bin, uint k) {
    float3 n = guideBinAxis(bin);
    if (k == 0u) return n;
    float3 t, b;
    guideBasis(n, t, b);
    float phi = 2.0 * GUIDE_PI * float(k - 1u) / float(max(GUIDE_MAX_LOBES - 1, 1));
    return normalize(0.5 * n + 0.8660254 * (cos(phi) * t + sin(phi) * b));
}

struct GuideMixture {
    float3 mu[GUIDE_MAX_LOBES];
    float  kappa[GUIDE_MAX_LOBES];
    float  weight[GUIDE_MAX_LOBES];
};

GuideMixture guideInitMixture(uint bin) {
    GuideMixture m;
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        m.mu[k] = guideInitAxis(bin, k);
        m.kappa[k] = GUIDE_KAPPA_INIT;
        m.weight[k] = 1.0 / float(GUIDE_MAX_LOBES);
    }
    return m;
}

GuideMixture guideLoadMixture(GuideCell cell) {
    if ((cell.meta & 8u) == 0u) return guideInitMixture(cell.meta & 7u);
    GuideMixture m;
    float sum = 0.0;
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        float2 kw = guideUnpackHalf2(cell.lobe[k].y);
        m.mu[k] = guideOctDecode(cell.lobe[k].x);
        m.kappa[k] = max(kw.x, 0.0);
        m.weight[k] = max(kw.y, 0.0);
        sum += m.weight[k];
    }
    float inv = sum > 0.0 ? 1.0 / sum : 0.0;
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        m.weight[k] = sum > 0.0 ? m.weight[k] * inv : 1.0 / float(GUIDE_MAX_LOBES);
    }
    return m;
}

float guideMixtureEval(GuideMixture m, float3 dir) {
    float p = 0.0;
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        p += m.weight[k] * guideVmfPdf(m.kappa[k], dot(m.mu[k], dir));
    }
    return p;
}

// ------------------------------------------------------------------------------------------- sampling (csWfShade)

struct GuideQuery {
    GuideMixture mix;   // axes already re-projected to the shading point (parallax)
    float beta;         // probability of sampling the guide (0: off; <= 0.5)
    bool  valid;
};

float guideConfidence(float nEff) {
    float n0 = max(gGuide.fit.z, 1.0);
    return smoothstep(0.0, n0, nEff);
}

// The guide at a point for normal bin `bin` (0..5 surfaces, GUIDE_BIN_VOLUME media). Rank 10: from the level-0 cell
// down the octree while the child is fitted and confident enough (GUIDE_CHILD_CONF).
GuideQuery guideLookupBin(float3 pos, uint bin) {
    GuideQuery q;
    q.mix = guideInitMixture(0u);
    q.beta = 0.0;
    q.valid = false;
    uint fl = gGuide.table.w;
    if ((fl & (GUIDE_FLAG_ENABLED | GUIDE_FLAG_SAMPLE)) != (GUIDE_FLAG_ENABLED | GUIDE_FLAG_SAMPLE)) return q;
    uint3 c = guideCellCoord(pos);
    uint s = guideFindSlot(c, bin);
    if (s == 0xFFFFFFFFu) return q;
    GuideCell cell = gGuideCells[s];
    uint level = 0u;
    uint maxD = guideMaxDepth();
    float childMin = GUIDE_CHILD_CONF * max(gGuide.fit.z, 1.0);
    for (uint l = 1u; l <= maxD; ++l) {
        if ((cell.meta & GUIDE_META_SPLIT) == 0u) break;
        uint3 cc = guideCellCoordL(pos, l);
        uint sc = guideFindSlot(cc, bin, l);
        if (sc == 0xFFFFFFFFu) break;
        GuideCell child = gGuideCells[sc];
        // an unfitted child that splits never happens (splits follow fits), so stopping here loses nothing
        if ((child.meta & GUIDE_META_FITTED) == 0u || child.nEff < childMin) break;
        cell = child;
        c = cc;
        level = l;
    }
    if ((cell.meta & 8u) == 0u || cell.nEff <= 0.0) return q;
    q.mix = guideLoadMixture(cell);
    // parallax: each axis points at sources ~dist away from the cell centre; aim them from the actual point
    float dist = guideUnpackHalf2(cell.distPack).x;
    if (dist > 0.0 && dist < GUIDE_FAR) {
        float3 centre = guideCellCentreL(c, level);
        [unroll]
        for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
            float3 to = centre + q.mix.mu[k] * dist - pos;
            float l = length(to);
            if (l > 1e-5) q.mix.mu[k] = to / l;
        }
    }
    q.beta = 0.5 * guideConfidence(cell.nEff);
    q.valid = q.beta > 0.0;
    return q;
}

// The guide at a shading point; geoN: the geometric normal (picks the side of the surface).
GuideQuery guideLookup(float3 pos, float3 geoN) {
    return guideLookupBin(pos, guideNormalBin(geoN));
}

// Rank 10: vMF normalisation kappa / (4 pi sinh kappa) without the e^kappa (pairs with e^(kappa (cos - 1)))
float guideVmfNorm(float kappa) {
    if (kappa < 1e-4) return GUIDE_INV_4PI;
    float denom = kappa < 1e-3 ? 2.0 * kappa * (1.0 - kappa) : 1.0 - exp(-2.0 * kappa);
    return kappa / (2.0 * GUIDE_PI * denom);
}

// The closed-form product of the mixture with one vMF (axis, kappa2) (guideProductCosine's maths, any lobe).
void guideProductVmf(inout GuideQuery q, float3 axis, float kappa2) {
    if (!q.valid) return;
    GuideMixture m = q.mix;
    float cc = guideVmfNorm(kappa2);
    float sum = 0.0;
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        float3 v = q.mix.kappa[k] * q.mix.mu[k] + kappa2 * axis;
        float k3 = length(v);
        m.mu[k] = k3 > 1e-5 ? v / k3 : axis;
        m.kappa[k] = k3;
        float scale = guideVmfNorm(q.mix.kappa[k]) * cc / guideVmfNorm(k3)
                      * exp(min(k3 - q.mix.kappa[k] - kappa2, 0.0));
        m.weight[k] = q.mix.weight[k] * scale;
        sum += m.weight[k];
    }
    if (!(sum > 1e-30) || isinf(sum)) return;
    float inv = 1.0 / sum;
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) m.weight[k] *= inv;
    q.mix = m;
}

// Rank 10 product guiding: the mixture times a vMF fit of the clamped cosine around n. Each product of two vMFs is a
// vMF (mu' = normalize(k1 mu1 + k2 mu2), k' = |k1 mu1 + k2 mu2|) scaled by c(k1) c(k2) / c(k') e^(k' - k1 - k2)
// (<= 1: no overflow); the weights are renormalised. A degenerate product keeps the mixture as it was. Whatever the
// fit's accuracy, sampleVmfGuide / pdfVmfGuide both use this mixture, so the pdf stays exact.
void guideProductCosine(inout GuideQuery q, float3 n) {
    guideProductVmf(q, n, GUIDE_COSINE_KAPPA);
}

// Smallest |g| whose phase lobe is multiplied in: below it HG is (nearly) isotropic, a vMF of kappa ~ 3|g| ~ 0, and
// the product would leave the mixture as it is.
static const float GUIDE_PHASE_MIN_G = 0.02;

// LUNA-NEXT follow-up (c): product with the phase function. A vMF fit of the Henyey-Greenstein lobe of a scatter
// travelling along rayDir: axis rayDir (forward, g > 0) or -rayDir (g < 0), kappa from HG's mean cosine |g| (the
// vMF whose mean resultant length is |g|: guideKappaFromRbar, Banerjee et al. 2005). Whatever the fit's accuracy, the
// sample and its pdf both come from this product mixture (pdfVmfGuide), so the one-sample MIS stays exact.
void guideProductPhase(inout GuideQuery q, float3 rayDir, float g) {
    if (!q.valid || abs(g) < GUIDE_PHASE_MIN_G) return;
    float3 axis = (g > 0.0) ? rayDir : -rayDir;
    guideProductVmf(q, axis, guideKappaFromRbar(abs(g)));
}

// The medium's guide cell (GUIDE_BIN_VOLUME) at a volume scatter along rayDir with HG g, as the product of the
// learned incident light and the phase lobe (guideProductPhase). Every consumer of one scatter (its direction,
// path weight and the volume NEE's MIS) must read this same query.
GuideQuery guideLookupVolume(float3 pos, float3 rayDir, float g) {
    GuideQuery q = guideLookupBin(pos, GUIDE_BIN_VOLUME);
    guideProductPhase(q, rayDir, g);
    return q;
}

// Rank 10: beta for a volume scatter with Henyey-Greenstein g: the cell's beta, less as the phase function narrows
// (a strongly forward medium is sampled best by its own phase function). Never depends on the sampled direction.
float guideVolumeBeta(GuideQuery q, float g) {
    if (!q.valid) return 0.0;
    return q.beta * saturate(1.0 - abs(g));
}

// beta for this BSDF lobe: 0 for delta / near-specular lobes (the BSDF alone)
float guideBeta(GuideQuery q, float roughness, bool isDelta) {
    if (!q.valid || isDelta || roughness < GUIDE_MIN_ROUGHNESS) return 0.0;
    return q.beta;
}

// a direction from the guide mixture; u in [0,1)^3 (x picks the lobe, yz the direction)
float3 sampleVmfGuide(GuideQuery q, float3 u) {
    uint pick = GUIDE_MAX_LOBES - 1u;
    float acc = 0.0;
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        acc += q.mix.weight[k];
        if (u.x < acc && pick == GUIDE_MAX_LOBES - 1u && k < GUIDE_MAX_LOBES - 1u) pick = k;
    }
    float3 mu = q.mix.mu[0];
    float kappa = q.mix.kappa[0];
    [unroll]
    for (uint k = 1u; k < GUIDE_MAX_LOBES; ++k) {
        if (k == pick) { mu = q.mix.mu[k]; kappa = q.mix.kappa[k]; }
    }
    return guideVmfSample(mu, kappa, u.yz);
}

// the exact solid-angle pdf of sampleVmfGuide for any direction (all lobes, not just the picked one)
float pdfVmfGuide(GuideQuery q, float3 dir) {
    return guideMixtureEval(q.mix, dir);
}

// one-sample MIS: true -> sample the guide; u is remapped to [0,1) for the chosen technique
bool guidePickGuide(float beta, inout float u) {
    if (u < beta) {
        u = u / beta;
        return true;
    }
    u = (u - beta) / max(1.0 - beta, 1e-6);
    return false;
}

// the pdf of the direction under the one-sample mixture, whichever technique produced it
float guideMixPdf(float pBsdf, float pGuide, float beta) {
    return (1.0 - beta) * pBsdf + beta * pGuide;
}

// --------------------------------------------------------------------------------------------- training (record)

GuideTrainSample guidePackTrainSample(float3 pos, float3 geoN, float3 dirIn, float dist, float luma, float pdf) {
    GuideTrainSample s;
    s.posDist = float4(pos, dist);
    s.data = uint4(guideOctEncode(dirIn), guideOctEncode(geoN), asuint(luma), asuint(pdf));
    return s;
}

// Rank 10: a sample at a vertex of normal bin `bin` (0..5: its axis stands for the normal; GUIDE_BIN_VOLUME: a medium)
GuideTrainSample guidePackTrainSampleBin(float3 pos, uint bin, float3 dirIn, float dist, float luma, float pdf) {
    GuideTrainSample s;
    s.posDist = float4(pos, dist);
    uint nCode = bin >= GUIDE_BIN_VOLUME ? GUIDE_VOLUME_CODE : guideOctEncode(guideBinAxis(bin));
    s.data = uint4(guideOctEncode(dirIn), nCode, asuint(luma), asuint(pdf));
    return s;
}

// Rank 10: the cell a training sample lands in: the level-0 cell, then down the octree while the cell is split
// (children claimed as samples reach them). A child the table has no room for leaves the sample in its parent.
uint guideRecordLeaf(float3 pos, uint bin, out uint3 c, out uint level) {
    level = 0u;
    c = guideCellCoord(pos);
    uint s = guideClaimSlot(c, bin);
    if (s == 0xFFFFFFFFu) return s;
    uint maxD = guideMaxDepth();
    for (uint l = 1u; l <= maxD; ++l) {
        if ((gGuideCells[s].meta & GUIDE_META_SPLIT) == 0u) break;
        uint3 cc = guideCellCoordL(pos, l);
        uint sc = guideClaimSlot(cc, bin, l);
        if (sc == 0xFFFFFFFFu) break;
        s = sc;
        c = cc;
        level = l;
    }
    return s;
}

// Free-list allocator over gGuideSampleCount:
//   [0] monotonic bump high-water mark (csWfGuideRecord reads [0..min([0], cap)) and drops luma <= 0)
//   [1] pop-only free list head (1-based idx + 1; links in gGuideSamples[idx].data.w; safe in any stage)
//   [2] csWfShadow push free list head (zeroed luma, pushed in WF_STAGE == 4, popped in stages != 4 or promoted to [1])
uint guidePopFreeSlot(uint countIdx) {
    uint head = 0u;
    InterlockedOr(gGuideSampleCount[countIdx], 0u, head);
    for (uint guard = 0u; guard < 1024u; ++guard) {
        if (head == 0u) return 0xFFFFFFFFu;
        uint idx = head - 1u;
        if (idx >= gGuide.misc.x) return 0xFFFFFFFFu;
        uint next = gGuideSamples[idx].data.w;
        uint prev = 0u;
        InterlockedCompareExchange(gGuideSampleCount[countIdx], head, next, prev);
        if (prev == head) return idx;
        head = prev;
    }
    return 0xFFFFFFFFu;
}

void guidePushFreeSlot(uint countIdx, uint idx) {
    if (idx >= gGuide.misc.x) return;
    gGuideSamples[idx].data.z = 0u;
    uint head = 0u;
    InterlockedOr(gGuideSampleCount[countIdx], 0u, head);
    for (uint guard = 0u; guard < 1024u; ++guard) {
        gGuideSamples[idx].data.w = head;
        uint prev = 0u;
        InterlockedCompareExchange(gGuideSampleCount[countIdx], head, idx + 1u, prev);
        if (prev == head) return;
        head = prev;
    }
}

uint guideAllocSampleSlot(bool allowShadowHead) {
    uint idx = guidePopFreeSlot(1u);
    if (idx != 0xFFFFFFFFu) return idx;
    if (allowShadowHead) {
        idx = guidePopFreeSlot(2u);
        if (idx != 0xFFFFFFFFu) return idx;
    }
    InterlockedAdd(gGuideSampleCount[0], 1u, idx);
    return (idx < gGuide.misc.x) ? idx : 0xFFFFFFFFu;
}

// append from the integrator (false: the buffer is full this interval)
bool guideAppendTrainSample(GuideTrainSample s) {
    if ((gGuide.table.w & (GUIDE_FLAG_ENABLED | GUIDE_FLAG_TRAIN)) != (GUIDE_FLAG_ENABLED | GUIDE_FLAG_TRAIN)) return false;
    // csWfShadow concurrently pushes to [2], so during stage 4 only pop the barrier-separated list [1].
#if defined(WF_STAGE) && (WF_STAGE == 4)
    uint i = guideAllocSampleSlot(false);
#else
    uint i = guideAllocSampleSlot(true);
#endif
    if (i == 0xFFFFFFFFu) return false;
    gGuideSamples[i] = s;
    return true;
}

float guideInvDistMax() {
    float v = gGuide.aabbMin.w;
    return v > 0.0 ? v : 4.0 / max(guideCellSize(), 1e-4);
}

void guideRecord(GuideTrainSample smp) {
    float luma = asfloat(smp.data.z);
    float pdf = asfloat(smp.data.w);
    if (!(luma > 0.0) || !(pdf > 0.0) || isinf(luma) || isnan(luma)) return;
    float norm = gGuide.aabbMax.w > 0.0 ? gGuide.aabbMax.w : 1.0;
    float wMax = gGuide.fit.w > 0.0 ? min(gGuide.fit.w, 16.0) : 16.0;
    float w = min(luma / pdf * norm, wMax);
    if (w * GUIDE_FIXED_SCALE < 0.5) return;                    // under the fixed point's resolution

    float3 pos = smp.posDist.xyz;
    float dist = smp.posDist.w;
    float3 dir = guideOctDecode(smp.data.x);
    uint bin = smp.data.y == GUIDE_VOLUME_CODE ? GUIDE_BIN_VOLUME : guideNormalBin(guideOctDecode(smp.data.y));
    uint3 c;
    uint level;
    uint s = guideRecordLeaf(pos, bin, c, level);
    if (s == 0xFFFFFFFFu) return;

    uint base = s * GUIDE_ACCUM_STRIDE;
    uint n;
    InterlockedAdd(gGuideAccum[base], 1u, n);
    if (n >= GUIDE_MAX_RECORDS) return;                         // enough for this interval (and no overflow)

    // parallax: the direction as seen from the cell centre, toward where the radiance came from
    float invDist = 0.0;
    if (dist > 0.0 && dist < GUIDE_FAR) {
        float3 to = pos + dir * dist - guideCellCentreL(c, level);
        float l = length(to);
        if (l > 1e-5) dir = to / l;
        invDist = 1.0 / dist;
    }
    float invMax = guideInvDistMax();
    InterlockedAdd(gGuideAccum[base + 1u], uint(guideFixed(w * min(invDist, invMax) / invMax)));

    // E-step against the cell's current mixture (or the fresh-cell seeds before the first fit)
    GuideCell cell = gGuideCells[s];
    cell.meta = ((cell.meta & 8u) != 0u) ? cell.meta : bin;      // before the first fit: this sample's own bin
    GuideMixture m = guideLoadMixture(cell);
    float gam[GUIDE_MAX_LOBES];
    float sum = 0.0;
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        gam[k] = m.weight[k] * guideVmfPdf(m.kappa[k], dot(m.mu[k], dir));
        sum += gam[k];
    }
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        float g = sum > 1e-30 ? gam[k] / sum : m.weight[k];      // every lobe negligible: share by weight
        float gw = g * w;
        if (gw * GUIDE_FIXED_SCALE < 0.5) continue;
        uint o = base + 2u + 4u * k;
        InterlockedAdd(gGuideAccum[o + 0u], uint(guideFixed(gw)));
        InterlockedAdd(gGuideAccum[o + 1u], uint(guideFixed(gw * dir.x)));
        InterlockedAdd(gGuideAccum[o + 2u], uint(guideFixed(gw * dir.y)));
        InterlockedAdd(gGuideAccum[o + 3u], uint(guideFixed(gw * dir.z)));
    }
}

// ------------------------------------------------------------------------------------------------ training (fit)

// Rank 10 (renderer.rs guide_split_wanted mirrors it): split once the effective sample count passes N0 x
// GUIDE_SPLIT_NEAR where the cell is large against the distance to its sources (parallax re-projection is least
// accurate there), else N0 x GUIDE_SPLIT_FAR.
bool guideSplitWanted(float nEff, float cellSize, float dist) {
    float n0 = max(gGuide.fit.z, 1.0);
    bool near = dist < GUIDE_FAR && cellSize > GUIDE_PARALLAX_TAU * dist;
    return nEff >= n0 * (near ? GUIDE_SPLIT_NEAR : GUIDE_SPLIT_FAR);
}

void guideFitSlot(uint s) {
    GuideCell cell = gGuideCells[s];
    if (cell.checksum == 0u) return;
    uint base = s * GUIDE_ACCUM_STRIDE;
    uint n = min(gGuideAccum[base], GUIDE_MAX_RECORDS);
    if (n == 0u) return;

    // this interval's statistics, then the accumulator cleared for the next one
    float wk[GUIDE_MAX_LOBES];
    float3 rk[GUIDE_MAX_LOBES];
    float wb = 0.0;
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        uint o = base + 2u + 4u * k;
        wk[k] = max(guideUnfixed(gGuideAccum[o]), 0.0);
        rk[k] = float3(guideUnfixed(gGuideAccum[o + 1u]), guideUnfixed(gGuideAccum[o + 2u]),
                       guideUnfixed(gGuideAccum[o + 3u]));
        wb += wk[k];
    }
    float invAcc = max(guideUnfixed(gGuideAccum[base + 1u]), 0.0);
    for (uint i = 0u; i < GUIDE_ACCUM_STRIDE; ++i) gGuideAccum[base + i] = 0u;
    if (wb <= 0.0) return;

    bool fitted = (cell.meta & 8u) != 0u;
    uint bin = cell.meta & 7u;
    GuideStats st = gGuideStats[s];
    float decay = clamp(gGuide.fit.x, 0.0, 0.999);
    float wOld = fitted ? decay * st.wTotal : 0.0;
    float eta = wb / (wOld + wb);
    float wTot = wOld + wb;

    // old normalised statistics (S_k share, R_k mean vector), or the seeds' when never fitted
    GuideMixture seed = guideInitMixture(bin);
    float invMax = guideInvDistMax();
    float oldInv = fitted ? guideUnpackHalf2(st.invDist).x : 0.0;
    float newInv = (1.0 - eta) * oldInv + eta * saturate(invAcc / wb);
    float kappaMax = gGuide.fit.y > GUIDE_KAPPA_MIN ? gGuide.fit.y : 64.0;

    GuideStats outSt;
    outSt.wTotal = wTot;
    outSt.invDist = guidePackHalf2(float2(newInv, 0.0));
    GuideCell outC = cell;
    float sumW = 0.0;
    float pi[GUIDE_MAX_LOBES];
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        float sOld;
        float3 rOld;
        if (fitted) {
            float2 a = guideUnpackHalf2(st.lobe[k].x);
            float2 b = guideUnpackHalf2(st.lobe[k].y);
            sOld = a.x;
            rOld = float3(a.y, b.x, b.y);
        } else {
            sOld = seed.weight[k];
            rOld = seed.mu[k] * (sOld * GUIDE_PRIOR_RBAR);
        }
        float sNew = (1.0 - eta) * sOld + eta * (wk[k] / wb);
        float3 rNew = (1.0 - eta) * rOld + eta * (rk[k] / wb);
        float3 mu;
        float kappa;
        if (sNew < GUIDE_LOBE_RESPAWN) {
            // a starved lobe: re-seed it broad on its seed axis so it can catch radiance again (never collapses)
            sNew = GUIDE_LOBE_RESPAWN;
            mu = seed.mu[k];
            rNew = mu * (sNew * GUIDE_PRIOR_RBAR);
            kappa = GUIDE_KAPPA_INIT;
        } else {
            float rl = length(rNew);
            mu = rl > 1e-6 ? rNew / rl : seed.mu[k];
            // MAP: the mean resultant length pulled toward the prior, by its pseudo-weight against this lobe's weight
            float lobeW = sNew * wTot;
            float rbar = saturate(rl / sNew);
            float rReg = (rbar * lobeW + GUIDE_PRIOR_RBAR * GUIDE_PRIOR_WEIGHT) / (lobeW + GUIDE_PRIOR_WEIGHT);
            kappa = clamp(guideKappaFromRbar(rReg), GUIDE_KAPPA_MIN, kappaMax);
        }
        outSt.lobe[k] = uint2(guidePackHalf2(float2(sNew, rNew.x)), guidePackHalf2(float2(rNew.y, rNew.z)));
        pi[k] = sNew + GUIDE_DIRICHLET;
        sumW += pi[k];
        outC.lobe[k] = uint2(guideOctEncode(mu), guidePackHalf2(float2(kappa, 0.0)));
    }
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        float kappa = guideUnpackHalf2(outC.lobe[k].y).x;
        outC.lobe[k].y = guidePackHalf2(float2(kappa, pi[k] / sumW));
    }
    float dist = newInv > 1e-6 ? min(1.0 / (newInv * invMax), GUIDE_FAR) : GUIDE_FAR;
    outC.distPack = guidePackHalf2(float2(dist, 0.0));
    outC.nEff = (fitted ? decay * cell.nEff : 0.0) + float(n);
    // Rank 10: parallax-aware split (guideSplitWanted); the level and an earlier split stay
    uint level = guideCellLevel(cell.meta);
    uint split = cell.meta & GUIDE_META_SPLIT;
    if (split == 0u && level < guideMaxDepth() && gGuideSampleCount[1] + 8u <= gGuide.misc.w
        && guideSplitWanted(outC.nEff, guideCellSizeL(level), dist)) {
        split = GUIDE_META_SPLIT;
    }
    outC.meta = bin | 8u | split | (level << GUIDE_META_LEVEL_SHIFT) | ((gGuide.table.z & 0xFFFFFFu) << 8u);
    outC.checksum = cell.checksum;
    gGuideStats[s] = outSt;
    gGuideCells[s] = outC;
}

#ifndef GUIDE_NO_ENTRY_POINTS

// one thread per training sample appended this interval
[shader("compute")]
[numthreads(64, 1, 1)]
void csWfGuideRecord(uint3 tid : SV_DispatchThreadID) {
    if ((gGuide.table.w & (GUIDE_FLAG_ENABLED | GUIDE_FLAG_TRAIN)) != (GUIDE_FLAG_ENABLED | GUIDE_FLAG_TRAIN)) return;
    uint count = min(gGuideSampleCount[0], gGuide.misc.x);
    if (tid.x >= count) return;
    guideRecord(gGuideSamples[tid.x]);
}

// one thread per table slot, every 4..8 samples per pixel; then the host zeroes gGuideSampleCount
[shader("compute")]
[numthreads(64, 1, 1)]
void csWfGuideFit(uint3 tid : SV_DispatchThreadID) {
    if ((gGuide.table.w & GUIDE_FLAG_ENABLED) == 0u) return;
    if (tid.x >= gGuide.table.x) return;
    guideFitSlot(tid.x);
}

#endif  // GUIDE_NO_ENTRY_POINTS

#endif  // LUNA_GUIDE_SLANG
