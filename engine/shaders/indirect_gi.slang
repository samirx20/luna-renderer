// Pass 3: Indirect GI + Glossy Reflections + World-Space Spatial Hash Radiance Cache + 1-Bounce ReSTIR GI
// Gives fast, stable, infinite-bounce indoor GI with zero ML runtime dependencies (~8 MB VRAM hash table).
#include "common.slang"
#define RT_ENABLE_DECALS 1
#include "decals.slang"
#include "bsdf.slang"
#include "lights.slang"
#include "gbuf_material.slang"

// --- World-Space Spatial Hash Radiance Cache ---
uint hash32(uint x) {
    x ^= x >> 16u;
    x *= 0x7FEB352Du;
    x ^= x >> 15u;
    x *= 0x846CA68Bu;
    x ^= x >> 16u;
    return x;
}

void hashCacheKey(float3 pos, float3 normal, float cellSize, out uint slot, out uint checksum) {
    int3 qPos = int3(floor(pos / max(cellSize, 0.02)));
    int3 qNorm = int3(floor(normal * 3.5 + 4.0));
    uint h1 = hash32(uint(qPos.x) * 73856093u ^ uint(qPos.y) * 19349663u ^ uint(qPos.z) * 83492791u);
    uint h2 = hash32(uint(qNorm.x) * 1640531513u ^ uint(qNorm.y) * 2654435789u ^ uint(qNorm.z) * 3266489917u);
    uint combined = hash32(h1 ^ (h2 * 0x9E3779B9u));
    slot = combined & HASH_TABLE_MASK;
    checksum = max(hash32(h1 + h2 * 31u + 17u), 1u);
}

// A cell's resolved mean keeps at most HASH_HISTORY_MAX samples (an exponential window: old light fades out).
static const uint HASH_HISTORY_MAX = 64u;
// At most this many samples a frame land in one cell, so its fixed-point sums never overflow:
// HASH_FRAME_SAMPLES * HASH_SAMPLE_CEIL * HASH_RAD_SCALE < 2^32.
static const uint HASH_FRAME_SAMPLES = 256u;
static const float HASH_SAMPLE_CEIL = 16000.0;
// Firefly-safe weight (no fixed energy clamp): one sample may be at most HASH_FIREFLY_RATIO x the cell's resolved
// mean (never below HASH_FIREFLY_FLOOR). A spike is cut; real bright light raises the mean by up to 16x a frame,
// so a sunlit interior reaches its true level in a few frames instead of being held at a fixed ceiling.
static const float HASH_FIREFLY_RATIO = 16.0;
static const float HASH_FIREFLY_FLOOR = 1.0;
// A cell with no sample for this many resolves is freed (its slot goes back to the table).
static const uint HASH_STALE_FRAMES = 1024u;

float3 hashCellMean(HashCacheCell c, out uint n) {
    n = c.resBN >> 16u;
    return float3(f16tof32(c.resRG & 0xFFFFu), f16tof32(c.resRG >> 16u), f16tof32(c.resBN & 0xFFFFu));
}

void hashCacheInsert(float3 pos, float3 normal, float cellSize, float3 radiance, uint frameIdx) {
    uint baseSlot, checksum;
    hashCacheKey(pos, normal, cellSize, baseSlot, checksum);
    float3 r = max(radiance, float3(0.0));
    float cm = max(r.r, max(r.g, r.b));
    if (!(cm < 1e30)) return;  // NaN / inf

    // 4-slot linear probing; the slot is claimed with one compare-exchange, everything else is atomic adds.
    for (uint i = 0u; i < 4u; ++i) {
        uint s = (baseSlot + i) & HASH_TABLE_MASK;
        uint prev = 0u;
        InterlockedCompareExchange(gHashCache[s].checksum, 0u, checksum, prev);
        if (prev == 0u || prev == checksum) {
            // resolved state is written only by csHashCacheResolve (another dispatch): a plain read is stable here
            uint n;
            float3 mean = hashCellMean(gHashCache[s], n);
            float lim = (n > 0u) ? max(HASH_FIREFLY_RATIO * max(mean.r, max(mean.g, mean.b)), HASH_FIREFLY_FLOOR)
                                 : HASH_SAMPLE_CEIL;
            lim = min(lim, HASH_SAMPLE_CEIL);
            if (cm > lim) r *= lim / cm;  // hue kept
            uint oldN = 0u;
            InterlockedAdd(gHashCache[s].accN, 1u, oldN);
            if (oldN >= HASH_FRAME_SAMPLES) {
                InterlockedAdd(gHashCache[s].accN, 0u - 1u);  // the cell has its fill for this frame
                return;
            }
            InterlockedAdd(gHashCache[s].accR, uint(r.r * HASH_RAD_SCALE));
            InterlockedAdd(gHashCache[s].accG, uint(r.g * HASH_RAD_SCALE));
            InterlockedAdd(gHashCache[s].accB, uint(r.b * HASH_RAD_SCALE));
            return;
        }
    }
}

// The resolved mean of the cell at (pos, normal, cellSize) and its sample count (0 = none)
uint hashCacheQueryRaw(float3 pos, float3 normal, float cellSize, out float3 outRad) {
    uint baseSlot, checksum;
    hashCacheKey(pos, normal, cellSize, baseSlot, checksum);
    for (uint i = 0u; i < 4u; ++i) {
        uint s = (baseSlot + i) & HASH_TABLE_MASK;
        HashCacheCell c = gHashCache[s];
        if (c.checksum == checksum) {
            uint n;
            outRad = hashCellMean(c, n);
            if (n > 0u) return n;
        }
    }
    outRad = float3(0.0);
    return 0u;
}

// Once a frame, after the GI pass's inserts: fold each cell's frame sums into its resolved mean (a running mean over
// at most HASH_HISTORY_MAX samples), clear the sums, and free cells unused for HASH_STALE_FRAMES.
[shader("compute")]
[numthreads(64, 1, 1)]
void csHashCacheResolve(uint3 tid : SV_DispatchThreadID) {
    uint s = tid.x;
    if (s >= HASH_TABLE_SIZE) return;
    HashCacheCell c = gHashCache[s];
    if (c.checksum == 0u) return;
    uint n;
    float3 mean = hashCellMean(c, n);
    if (c.accN > 0u) {
        float3 sum = float3(float(c.accR), float(c.accG), float(c.accB)) * (1.0 / HASH_RAD_SCALE);
        mean = (mean * float(n) + sum) / float(n + c.accN);
        n = min(n + c.accN, HASH_HISTORY_MAX);
        c.age = 0u;
    } else if (++c.age > HASH_STALE_FRAMES) {
        gHashCache[s] = (HashCacheCell)0;
        return;
    }
    mean = min(mean, float3(65000.0));
    c.resRG = f32tof16(mean.r) | (f32tof16(mean.g) << 16u);
    c.resBN = f32tof16(mean.b) | (n << 16u);
    c.accR = 0u;
    c.accG = 0u;
    c.accB = 0u;
    c.accN = 0u;
    gHashCache[s] = c;
}

// A cell with at least this many samples answers on its own; a sparser one gives way to the coarser level
static const uint HASH_CONFIDENT = 8u;

// Multi-level lookup (SHARC style): the fine cell (jittered: no voxel seams in reflections), then the fine cell
// at pos, then the 2.5x coarser level; the first that holds HASH_CONFIDENT samples answers, else the level with the
// most samples (a sparse fine cell is noisier than a well-filled coarse one).
uint hashCacheQueryN(float3 pos, float3 normal, float cellSize, inout uint rng, out float3 outRad) {
    float3 T, B;
    buildOnb(normal, T, B);
    float2 j = (rand02(rng) - 0.5) * cellSize * 0.75;
    float3 pJit = pos + T * j.x + B * j.y;
    float3 best = float3(0.0);
    uint bestN = 0u;
    float3 r;
    uint n = hashCacheQueryRaw(pJit, normal, cellSize, r);
    if (n >= HASH_CONFIDENT) { outRad = r; return n; }
    if (n > bestN) { best = r; bestN = n; }
    n = hashCacheQueryRaw(pos, normal, cellSize, r);
    if (n >= HASH_CONFIDENT) { outRad = r; return n; }
    if (n > bestN) { best = r; bestN = n; }
    n = hashCacheQueryRaw(pos, normal, cellSize * 2.5, r);
    if (n >= HASH_CONFIDENT) { outRad = r; return n; }
    if (n > bestN) { best = r; bestN = n; }
    outRad = best;
    return bestN;
}

bool hashCacheQuery(float3 pos, float3 normal, float cellSize, inout uint rng, out float3 outRad) {
    return hashCacheQueryN(pos, normal, cellSize, rng, outRad) > 0u;
}

// Evaluate direct light at secondary hit point (4-candidate RIS + 1 shadow ray -> kills 50-light reflection fireflies!)
float3 evalSecondaryDirect(HitSurface hit, EvalMaterial mat, float3 wo, inout uint rng) {
    float3 rad = mat.emission;
    uint numLights = gCam.sceneParams.x;
    bool hasDome = gCam.domeColorIntensity.w > 0.0;
    if (numLights == 0u && !hasDome) return rad;

    float3 shadowOrig = offsetRay(hit.pos, hit.geomNormal);
    bool pickDome = hasDome && (numLights == 0u || rand01(rng) < 0.25);
    float pPick = (hasDome && numLights > 0u) ? (pickDome ? 0.25 : 0.75) : 1.0;

    if (pickDome) {
        float3 dDir, dRad;
        float dPdf;
        sampleDome(rand02(rng), dDir, dRad, dPdf);
        float NoL = dot(mat.normal, dDir);
        if (NoL > 1e-5 && dot(hit.geomNormal, dDir) > 0.0 && any(dRad > 0.0)) {
            if (traceVisibility(shadowOrig, dDir, 1e-4, 1e20)) {
                BsdfEval ev = evalBsdf(mat, wo, dDir);
                rad += (ev.diffuse + ev.specular) * dRad / max(dPdf * pPick, 1e-6);
            }
        }
    } else {
        uint nScan = min(numLights, 16u);
        uint bestLi = 0u;
        float bestW = 0.0;
        float wSum = 0.0;
        bool hasW = false;
        for (uint c = 0u; c < nScan; ++c) {
            uint li = (numLights <= 16u) ? c : min(uint(rand01(rng) * float(numLights)), numLights - 1u);
            GpuLight gl = gLights[li];
            if (!lightReachesInstance(gl, hit.instanceIdx)) continue;  // light linking, as the path tracer
            uint lt = asuint(gl.posType.w);
            float3 dirApprox;
            float invD2 = 1.0;
            if (lt == LIGHT_DISTANT) {
                dirApprox = normalize(-gl.dirIntensity.xyz);
            } else {
                float3 toL = gl.posType.xyz - hit.pos;
                float d2 = max(dot(toL, toL), 0.15);
                invD2 = 1.0 / d2;
                dirApprox = toL * sqrt(invD2);
                if (dot(hit.geomNormal, dirApprox) <= -0.15) continue;
            }
            uint lflags = uint(gl.extra.z + 0.5);
            float area = max(gl.colorArea.w, 1e-4);
            // A distant light's intensity is already the irradiance it gives (sampleAnalyticLight: radiance
            // intensity / omega over its solid angle omega), with no area and no falloff; a local light's is its
            // radiance, times its area unless normalized: both score as the irradiance they give here.
            float scale = (lt == LIGHT_DISTANT || (lflags & 1u) != 0u) ? 1.0 : area;
            float pwr = max(luma(gl.colorArea.rgb) * gl.dirIntensity.w * scale, 1e-4);
            float w = pwr * max(dot(mat.normal, dirApprox), 0.06) * invD2;
            if (w > 0.0) {
                wSum += w;
                if (rand01(rng) * wSum < w) {
                    bestLi = li;
                    bestW = w;
                    hasW = true;
                }
            }
        }
        if (hasW && bestW > 0.0 && wSum > 0.0) {
            LightSample bestLs;
            if (sampleAnalyticLight(bestLi, hit.pos, rand02(rng), bestLs)) {
                float bestNoL = dot(mat.normal, bestLs.dir);
                if (bestNoL > 1e-5 && dot(hit.geomNormal, bestLs.dir) > 0.0) {
                    float tMax = bestLs.isDistant ? 1e20 : max(bestLs.dist - 2e-3, 1e-4);
                    if (!bestLs.castShadow
                        || traceVisibilityEx(shadowOrig, bestLs.dir, 1e-4, tMax, -1.0, lightShadowLinkTag(bestLi)) == 0u) {
                        BsdfEval bestEv = evalBsdf(mat, wo, bestLs.dir);
                        float pSelect = (bestW / wSum) * (float(nScan) / float(numLights)) * pPick;
                        rad += (bestEv.diffuse + bestEv.specular) * bestLs.radiance / max(bestLs.pdf * pSelect, 1e-7);
                    }
                }
            }
        }
    }
    return clamp(rad, float3(0.0), float3(60.0));
}

// ReSTIR PT path suffix (Lin et al. 2022, reconnection shift at x2): the radiance leaving x2 toward the visible
// point, as a path of up to GI_SUFFIX_BOUNCES more bounces from x2 (BSDF-sampled, NEE at every vertex), ended by the
// radiance cache wherever it already knows the answer. A cache miss continues the path instead of returning black
// (the old one probe gave 0 there and a Lambert-only estimate where it hit), and every vertex's Lo is put back into
// the cache, so the cache fills from real paths.
static const uint GI_SUFFIX_BOUNCES = 3u;
static const uint GI_SUFFIX_CACHE_MIN = 4u;
// GiReservoir.pad bit: the sample's x2 may be reconnected to from another visible point (see csIndirectGi)
static const uint GI_RECONNECTABLE = 1u;
static const float GI_RECONNECT_ROUGHNESS = 0.25;

float3 giSuffixRadiance(HitSurface h2, EvalMaterial m2, float3 wo2, float3 direct2, float camDist, uint frameIdx,
                        inout uint rng, bool insert = true) {
    float3 vPos[GI_SUFFIX_BOUNCES + 1u];
    float3 vNorm[GI_SUFFIX_BOUNCES + 1u];
    float vCell[GI_SUFFIX_BOUNCES + 1u];
    float3 vDirect[GI_SUFFIX_BOUNCES + 1u];
    float3 vWeight[GI_SUFFIX_BOUNCES + 1u];
    uint n = 1u;
    float3 tail = float3(0.0);

    HitSurface h = h2;
    EvalMaterial m = m2;
    float3 wo = wo2;
    float pathT = camDist + h2.t;
    vDirect[0] = direct2;
    vWeight[0] = float3(0.0);
    float3 th = float3(1.0);
    for (uint k = 0u; k < GI_SUFFIX_BOUNCES; ++k) {
        if (m.transmission >= 0.95) break;
        BsdfSample bs = sampleBsdf(m, wo, true, rng);
        if (bs.pdf <= 1e-6 || bs.isTransmission || bs.isDiffuseTrans || all(bs.weight <= 0.0)) break;
        float3 w = bs.weight;
        if (k > 0u) {
            // Russian roulette past the first bounce (throughput-based, unbiased)
            float q = clamp(max(th.r * w.r, max(th.g * w.g, th.b * w.b)) / max(max(th.r, max(th.g, th.b)), 1e-6), 0.05, 0.95);
            if (rand01(rng) >= q) break;
            w /= q;
        }
        HitSurface hn;
        // a miss is lit by the sky only: NEE at this vertex already sampled it (adding it here would count it twice)
        if (!traceClosest(offsetRay(h.pos, h.geomNormal), bs.wi, 1e-4, 1e20, hn, RAY_DIFFUSE)) break;
        vWeight[n - 1u] = w;
        th *= w;
        pathT += hn.t;
        float cell = max(0.08, 0.035 * pathT);
        float3 cached = float3(0.0);
        // the cache ends the path where it holds a few samples already; a near-empty cell would hand its noise on
        if (hashCacheQueryN(hn.pos, hn.shadeNormal, cell, rng, cached) >= GI_SUFFIX_CACHE_MIN) {
            tail = cached;
            break;
        }
        pathIsDiffuse(n + 1u);
        EvalMaterial mn = evaluateMaterial(hn, false);
        vPos[n] = hn.pos;
        vNorm[n] = mn.normal;
        vCell[n] = cell;
        vDirect[n] = evalSecondaryDirect(hn, mn, -bs.wi, rng);
        vWeight[n] = float3(0.0);
        n++;
        h = hn;
        m = mn;
        wo = -bs.wi;
    }

    // Back to front: Lo(x_k) = direct_k + weight_k * Lo(x_k+1); x3.. go into the cache (x2: the caller)
    float3 L = tail;
    for (int k = int(n) - 1; k >= 0; --k) {
        L = vDirect[k] + vWeight[k] * L;
        if (k > 0 && insert) {
            hashCacheInsert(vPos[k], vNorm[k], vCell[k], L, frameIdx);
            hashCacheInsert(vPos[k], vNorm[k], vCell[k] * 2.5, L, frameIdx);
        }
    }
    return L;
}

// ReSTIR PT random replay shift (Lin et al. 2022) for a sample whose x2 is not a reconnection vertex (glossy, metal,
// glass): the sample keeps its path's 31-bit random seed (GiReservoir.pad bits 1..31), and its path is replayed
// from another visible point with the same random numbers. The first direction is a cosine sample in the visible
// point's own frame from the same (u1, u2): the same local direction, so its solid-angle Jacobian is 1, and the rest
// of the path (NEE, suffix) is the same estimator on the same numbers (primary sample space, Jacobian 1).
static const float GI_REPLAY_EPS = 1e-3;

bool giReconnectable(GiReservoir r) {
    return (r.pad & GI_RECONNECTABLE) != 0u;
}

uint giSeed(GiReservoir r) {
    return r.pad >> 1u;
}

// gGiRes holds two frames (ping-pong halves). In half `cur` csIndirectGi leaves this frame's samples, which the temporal
// pass replaces, each pixel its own, by their reuse with the other half (the previous frame's); the spatial pass reads
// half `cur`.
uint giCurBase(uint W, uint H) {
    return ((gCam.orthoParams.x >= 0.5) ? 1u : 0u) * (W * H);
}

uint giPackNormal(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    float2 o = (n.z >= 0.0) ? n.xy : ((1.0 - abs(n.yx)) * select(n.xy >= 0.0, float2(1.0), float2(-1.0)));
    int2 s = int2(round(clamp(o, float2(-1.0), float2(1.0)) * 32767.0));
    return (uint(s.x) & 0xFFFFu) | ((uint(s.y) & 0xFFFFu) << 16u);
}

void giStore(uint at, GiReservoir r) {
    float3 L = clamp(r.sampleRadiance, float3(0.0), float3(65000.0));
    GiStored s;
    s.visiblePos = r.visiblePos;
    s.visibleNormal = giPackNormal(r.visibleNormal);
    s.samplePos = r.samplePos;
    s.sampleNormal = giPackNormal(r.sampleNormal);
    s.W = r.W;
    s.radianceRG = (f32tof16(L.r) & 0xFFFFu) | ((f32tof16(L.g) & 0xFFFFu) << 16u);
    s.radianceBM = (f32tof16(L.b) & 0xFFFFu) | (min(r.M, 0xFFFFu) << 16u);
    s.pad = r.pad;
    gGiRes[at] = s;
}

GiReservoir giLoad(uint at) {
    GiStored s = gGiRes[at];
    GiReservoir r;
    r.visiblePos = s.visiblePos;
    r.weightSum = 0.0;
    r.visibleNormal = unpackVertexNormal(s.visibleNormal);
    r.W = s.W;
    r.samplePos = s.samplePos;
    r.M = s.radianceBM >> 16u;
    r.sampleNormal = unpackVertexNormal(s.sampleNormal);
    r.targetPdf = 0.0;
    r.sampleRadiance = float3(f16tof32(s.radianceRG & 0xFFFFu), f16tof32(s.radianceRG >> 16u), f16tof32(s.radianceBM & 0xFFFFu));
    r.pad = s.pad;
    return r;
}

uint giPathRng(uint seed) {
    return max(hash32(seed ^ 0x9E3779B9u), 1u);
}

float giCamDist(float3 v) {
    return max(length(v - gCam.camPosNear.xyz), 0.05);
}

// The first bounce of the path with this seed, from visible point (v, n)
bool giReplayX2(uint seed, float3 v, float3 n, out HitSurface h2, out float3 wi, out uint prng) {
    prng = giPathRng(seed);
    float3 T, B;
    buildOnb(n, T, B);
    float3 l = sampleCosineHemisphere(rand02(prng));
    wi = normalize(T * l.x + B * l.y + n * l.z);
    return traceClosest(offsetRay(v, n), wi, 1e-4, 1e20, h2, RAY_DIFFUSE);
}

// Replay-domain target (solid angle at the visible point): the radiance cache's luma at x2 (+ eps, so the target is
// > 0 wherever the path can carry light) times cosV. Deterministic within a frame (no jitter), one function for
// every replayed sample; the exact radiance is computed only for the sample that is kept (giReplayRadiance).
float giReplayTargetAt(float3 v, float3 n, float3 x2, float3 n2) {
    float3 d = x2 - v;
    float t = length(d);
    if (t < 1e-4) return 0.0;
    float cosV = dot(n, d / t);
    if (cosV <= 0.0) return 0.0;
    float cell = max(0.08, 0.035 * (giCamDist(v) + t));
    float3 r;
    if (hashCacheQueryRaw(x2, n2, cell, r) == 0u) hashCacheQueryRaw(x2, n2, cell * 2.5, r);
    return (max(luma(r), 0.0) + GI_REPLAY_EPS) * cosV;
}

// The target of the path with this seed replayed at (v, n); x2 / n2 its new first bounce
float giReplayTarget(uint seed, float3 v, float3 n, out float3 x2, out float3 n2) {
    HitSurface h;
    float3 wi;
    uint prng;
    x2 = v;
    n2 = n;
    if (!giReplayX2(seed, v, n, h, wi, prng)) return 0.0;
    x2 = h.pos;
    n2 = h.shadeNormal;
    return giReplayTargetAt(v, n, x2, n2);
}

// The replayed path's radiance at x2 toward (v, n): the same estimator csIndirectGi ran, on the same numbers
bool giReplayRadiance(uint seed, float3 v, float3 n, out float3 L) {
    HitSurface h2;
    float3 wi;
    uint prng;
    L = float3(0.0);
    if (!giReplayX2(seed, v, n, h2, wi, prng)) return false;
    pathIsDiffuse(1u);
    EvalMaterial m2 = evaluateMaterial(h2, false);
    float3 direct2 = evalSecondaryDirect(h2, m2, -wi, prng);
    L = clamp(giSuffixRadiance(h2, m2, -wi, direct2, giCamDist(v), 0u, prng, false), float3(0.0), float3(200.0));
    return true;
}

// --- Stage 3A: Trace 1-bounce Diffuse GI (+ Hash Cache) + Glossy/Transmission Specular ---
[shader("compute")]
[numthreads(8, 8, 1)]
void csIndirectGi(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint idx = px.y * W + px.x;

    GiReservoir giRes;
    giRes.visiblePos = float3(0.0);
    giRes.weightSum = 0.0;
    giRes.visibleNormal = float3(0, 1, 0);
    giRes.W = 0.0;
    giRes.samplePos = float3(0.0);
    giRes.M = 0u;
    giRes.sampleNormal = float3(0, 1, 0);
    giRes.targetPdf = 0.0;
    giRes.sampleRadiance = float3(0.0);
    giRes.pad = 0u;

    if (gOutDepth[px] >= 0.9999) {
        giStore(giCurBase(W, H) + idx, giRes);
        return;
    }

    uint frameIdx = gCam.frameParams.z;
    uint rng = initRng(px, frameIdx, 0x91827364u);

    float3 pos, wo;
    float linDepth;
    EvalMaterial mat = gbufMaterial(px, pos, wo, linDepth);
    float3 N = mat.normal;
    float roughness = mat.roughness;
    float metallic = mat.metallic;
    float transmission = mat.transmission;
    float camDist = max(linDepth, 0.05);

    float3 rayOrig = offsetRay(pos, N);

    // 1) Diffuse Indirect GI ray (for non-pure-metal, non-pure-glass surfaces)
    if (metallic < 0.99 && transmission < 0.95) {
        float3 T, B;
        buildOnb(N, T, B);
        // the path runs on its own random stream from a stored seed, so another pixel can replay it (giReplayX2)
        uint pathSeed = hash32(rng ^ (idx * 0x27D4EB2Fu)) >> 1u;
        uint prng = giPathRng(pathSeed);
        float3 wiLocal = sampleCosineHemisphere(rand02(prng));
        float3 wi = normalize(T * wiLocal.x + B * wiLocal.y + N * wiLocal.z);

        HitSurface h2;
        float3 sampleRad = float3(0.0);
        float3 samplePos = pos + wi * 100.0;
        float3 sampleNorm = -wi;
        bool reconnect = false;

        if (traceClosest(rayOrig, wi, 1e-4, 1e20, h2, RAY_DIFFUSE)) {
            pathIsDiffuse(1u);
            EvalMaterial m2 = evaluateMaterial(h2, false);
            float3 direct2 = evalSecondaryDirect(h2, m2, -wi, prng);

            sampleRad = giSuffixRadiance(h2, m2, -wi, direct2, camDist, frameIdx, prng);
            // x2 is a reconnection vertex (its Lo may be reused from another visible point) only where Lo barely
            // depends on direction (rough, not a mirror) and x2 is not too close (the shift's Jacobian stays tame)
            reconnect = m2.roughness >= GI_RECONNECT_ROUGHNESS && m2.metallic < 0.5 && m2.transmission < 0.5
                && h2.t > 0.02 * camDist;
            // Insert true outgoing radiance L_o(h2) into fine + coarse hash cache levels
            float cell2 = max(0.08, 0.035 * (camDist + h2.t));
            hashCacheInsert(h2.pos, m2.normal, cell2, sampleRad, frameIdx);
            hashCacheInsert(h2.pos, m2.normal, cell2 * 2.5, sampleRad, frameIdx);
            samplePos = h2.pos;
            sampleNorm = h2.shadeNormal;  // as the replayed sample (giReplayTarget) keys the cache
        } else {
            // 1st-bounce ray missed scene -> went directly to sky/analytic light, which is ALREADY
            // evaluated by Pass 2 (ReSTIR DI). Adding it here would double-count direct lighting!
            sampleRad = float3(0.0);
        }

        // Exact cosine-weighted hemisphere RIS:
        // Target function p_hat(wi) = luma(L_i) * NoL; source PDF = NoL / PI -> w = p_hat / srcPdf = luma(L_i) * PI.
        // Final shading divides by PI and multiplies by NoL: L_i * W * (NoL / PI) = L_i (unbiased!).
        float NoL = max(dot(N, wi), 1e-5);
        float pHat = max(luma(sampleRad) * NoL, 0.0);
        giRes.visiblePos = pos;
        giRes.visibleNormal = N;
        giRes.samplePos = samplePos;
        giRes.sampleNormal = sampleNorm;
        giRes.sampleRadiance = clamp(sampleRad, float3(0.0), float3(200.0));
        giRes.targetPdf = pHat;
        giRes.weightSum = luma(sampleRad) * PI;
        giRes.W = (pHat > 1e-8) ? (PI / NoL) : 0.0;
        giRes.M = 1u;
        giRes.pad = (reconnect ? GI_RECONNECTABLE : 0u) | (pathSeed << 1u);
    }
    giStore(giCurBase(W, H) + idx, giRes);

    // 2) Glossy Specular / Metallic / Glass Transmission ray
    bool needSpecRay = (metallic > 0.05) || (roughness < 0.65) || (mat.coatWeight > 0.05) || (transmission > 0.05);
    if (needSpecRay) {
        float3 T, B;
        buildOnb(N, T, B);
        float3 woLocal = float3(dot(wo, T), dot(wo, B), max(dot(N, wo), 1e-5));
        float3 specIndirect = float3(0.0);

        if (transmission > 0.05) {
            // Exact multi-bounce refractive glass trace (as the path tracer)
            float3 ro = pos;
            float3 rd = -wo;
            float3 th = float3(1.0);
            bool front = true;
            EvalMaterial curMat = mat;
            float3 curN = N;
            for (uint gb = 0u; gb < 6u; ++gb) {
                BsdfSample bs = sampleBsdf(curMat, -rd, front, rng);
                if (bs.pdf <= 1e-6 || all(bs.weight <= 0.0)) break;
                th *= bs.weight;
                ro = offsetRay(ro, (bs.isTransmission || bs.isDiffuseTrans) ? -curN : curN);
                rd = bs.wi;

                HitSurface hg;
                bool hitG = traceClosest(ro, rd, 1e-4, 1e20, hg,
                                         (bs.isTransmission || bs.isDiffuseTrans) ? RAY_TRANSMISSION : RAY_GLOSSY);
                float tMax = hitG ? hg.t : 1e20;
                float3 lRad;
                float lPdf;
                if (intersectAnalyticLights(ro, rd, tMax, lRad, lPdf)) {
                    specIndirect += th * lRad;
                    break;
                }
                if (!hitG) {
                    specIndirect += th * evalDome(rd);
                    break;
                }
                pathIsGlossy(gb + 1u, bs.isTransmission || bs.isDiffuseTrans);
                EvalMaterial mg = evaluateMaterial(hg, false);
                if (mg.transmission > 0.05 && gb < 5u) {
                    ro = hg.pos;
                    curMat = mg;
                    curN = hg.geomNormal;
                    front = hg.frontFace;
                    continue;
                }
                float cell = max(0.08, 0.035 * (camDist + hg.t));
                float3 cached = float3(0.0);
                // Hash cache already holds true total outgoing radiance L_o(hg) = direct + multi-bounce!
                float3 dLit = hashCacheQuery(hg.pos, mg.normal, cell, rng, cached)
                    ? cached
                    : evalSecondaryDirect(hg, mg, -rd, rng);
                specIndirect += th * dLit;
                break;
            }
        } else {
            // 3-bounce GGX VNDF glossy reflection ray (handles sharp metal/coat direct+indirect cleanly)
            bool pass3HandlesDirect = (roughness < 0.25 && metallic > 0.1) || (mat.coatWeight > 0.1 && mat.coatRoughness < 0.2);
            float3 ro = offsetRay(pos, N);
            float3 rwo = wo;
            float3 rN = N;
            EvalMaterial curM = mat;
            float3 th = float3(1.0);
            for (uint sb = 0u; sb < 3u; ++sb) {
                float3 rT, rB;
                buildOnb(rN, rT, rB);
                float3 rwoLocal = float3(dot(rwo, rT), dot(rwo, rB), max(dot(rN, rwo), 1e-5));
                float NoV = max(dot(rN, rwo), 1e-5);
                // On primary bounce, choose clearcoat lobe vs base glossy lobe by Fresnel-weighted probability
                bool useCoat = false;
                float pCoat = 0.0;
                float coatR0 = (curM.coatIor - 1.0) / (curM.coatIor + 1.0);
                float f0c = coatR0 * coatR0;
                if (sb == 0u && curM.coatWeight > 1e-3) {
                    float fc = fresnelSchlick(NoV, float3(f0c)).x * curM.coatWeight;
                    float3 F0b = lerp(dielectricF0(curM), curM.baseColor, curM.metallic);
                    float fb = luma(fresnelSchlick(NoV, F0b));
                    pCoat = clamp(fc / max(fc + fb, 1e-4), 0.05, 0.95);
                    useCoat = (rand01(rng) < pCoat);
                }
                float alphaUse = useCoat ? curM.coatAlpha : curM.alpha;
                float roughUse = useCoat ? curM.coatRoughness : curM.roughness;
                float3 hLocal = sampleGgxVndf(rwoLocal, alphaUse, rand02(rng));
                float3 H = normalize(rT * hLocal.x + rB * hLocal.y + rN * hLocal.z);
                float3 wi = reflect(-rwo, H);
                float NoL = dot(rN, wi);
                if (NoL <= 1e-5) break;

                float VoH = max(dot(rwo, H), 1e-5);
                float G2 = ggxG2(NoV, NoL, alphaUse);
                float G1 = ggxG1(NoV, alphaUse);
                if (useCoat) {
                    float fc = fresnelSchlick(VoH, float3(f0c)).x * curM.coatWeight;
                    th *= (fc * curM.coatTint * (G2 / max(G1, 1e-6))) / max(pCoat, 1e-4);
                } else {
                    float3 F0 = lerp(dielectricF0(curM), curM.baseColor, curM.metallic);
                    float3 F = fresnelSchlick(VoH, F0);
                    float E = ggxDirectionalAlbedo(NoV, roughUse);
                    float3 msComp = 1.0 + F0 * ((1.0 - E) / max(E, 0.05));
                    float coatAtten = (sb == 0u && curM.coatWeight > 1e-3)
                        ? (1.0 - fresnelSchlick(NoV, float3(f0c)).x * curM.coatWeight) / max(1.0 - pCoat, 1e-4)
                        : 1.0;
                    th *= F * msComp * (G2 / max(G1, 1e-6)) * coatAtten;
                }

                HitSurface hs;
                bool hitS = traceClosest(ro, wi, 2e-3, 1e20, hs, RAY_GLOSSY);
                float tMax = hitS ? hs.t : 1e20;
                float3 lRad;
                float lPdf;
                if ((sb > 0u || pass3HandlesDirect) && intersectAnalyticLights(ro, wi, tMax, lRad, lPdf)) {
                    specIndirect += th * lRad;
                    break;
                }
                if (!hitS) {
                    if (sb > 0u || pass3HandlesDirect) {
                        specIndirect += th * evalDome(wi);
                    }
                    break;
                }
                pathIsGlossy(sb + 1u, false);
                EvalMaterial ms = evaluateMaterial(hs, false);
                if (sb < 2u && (ms.metallic > 0.5 || ms.transmission > 0.5)) {
                    ro = offsetRay(hs.pos, hs.geomNormal);
                    rwo = -wi;
                    rN = ms.normal;
                    curM = ms;
                    continue;
                }
                float cell = max(0.08, 0.035 * (camDist + hs.t));
                float3 cached = float3(0.0);
                float3 incoming = hashCacheQuery(hs.pos, ms.normal, cell, rng, cached)
                    ? cached
                    : evalSecondaryDirect(hs, ms, -wi, rng);
                specIndirect += th * incoming;
                break;
            }
        }

        float sm = max(specIndirect.r, max(specIndirect.g, specIndirect.b));
        float specMax = lerp(24.0, 8.0, roughness);
        if (sm > specMax) specIndirect *= specMax / sm;
        float4 curSpec = gSpecularRaw[px];
        gSpecularRaw[px] = float4(curSpec.rgb + max(specIndirect, float3(0.0)), 1.0);
    }
}

// --- Stage 3B/3C: ReSTIR GI reuse ---
// A GI sample is a point on a surface (samplePos / sampleNormal / its outgoing radiance). Reservoirs are combined in
// area measure on that point, so a sample borrowed from another shading point is scored with THIS point's
// geometry (cosines and distance: the solid-angle Jacobian), and every input gets a balance-heuristic MIS weight
// against the other inputs' own targets (each reservoir keeps its shading point: visiblePos / visibleNormal).
// The initial reservoir's W (solid angle at its point) is W_A = W * d^2 / cosS in area measure.

// Area-measure target of sample (s, ns, L) at shading point (v, n): luma(L) * cosV * cosS / d^2.
float giTargetA(float3 v, float3 n, float3 sPos, float3 sNorm, float3 L) {
    float3 toS = sPos - v;
    float d2 = dot(toS, toS);
    if (d2 < 1e-6) return 0.0;
    float3 dir = toS * rsqrt(d2);
    float cosV = dot(n, dir);
    if (cosV <= 0.01) return 0.0;
    float cosS = max(abs(dot(sNorm, dir)), 1e-3);
    return max(luma(L), 0.0) * cosV * cosS / d2;
}

// d^2 / cosS from v to sample (s, ns): converts a solid-angle W at v into area measure (and back by dividing).
float giSolidToArea(float3 v, float3 sPos, float3 sNorm) {
    float3 toS = sPos - v;
    float d2 = max(dot(toS, toS), 1e-6);
    float cosS = max(abs(dot(sNorm, toS * rsqrt(d2))), 1e-3);
    return d2 / cosS;
}

float giTargetOf(GiReservoir r, float3 v, float3 n) {
    return giTargetA(v, n, r.samplePos, r.sampleNormal, r.sampleRadiance);
}

bool giStream(inout GiReservoir acc, GiReservoir r, float pHat, float w, inout uint rng) {
    acc.weightSum += w;
    if (w > 0.0 && rand01(rng) * acc.weightSum < w) {
        acc.samplePos = r.samplePos;
        acc.sampleNormal = r.sampleNormal;
        acc.sampleRadiance = r.sampleRadiance;
        acc.pad = r.pad;
        acc.targetPdf = pHat;
        return true;
    }
    return false;
}

// The solid-angle W at (pos, N) of a combined reservoir; W * NoS caps at 4 (a fresh cosine sample has pi).
float giFinishW(GiReservoir r, float3 pos, float3 N) {
    if (r.targetPdf <= 0.0) return 0.0;
    float wA = r.weightSum / r.targetPdf;
    float3 toS = r.samplePos - pos;
    float d = max(length(toS), 1e-3);
    float NoS = max(dot(N, toS / d), 1e-3);
    return min(wA / giSolidToArea(pos, r.samplePos, r.sampleNormal), 4.0 / NoS);
}

struct GiPixel {
    float3 pos;
    float3 N;
    float linDepth;
    float metallic;
    float transmission;
};

GiPixel giPixel(uint2 px) {
    GiPixel g;
    g.pos = gGbufPosObj[px].xyz;
    g.N = normalize(gOutNormal[px].xyz);
    g.linDepth = gGbufMotion[px].z;
    g.metallic = gOutAlbedo[px].a;
    g.transmission = gAccum[px].a;
    return g;
}

// Stage 3B: temporal reuse, gGiRes[cur] (this frame's sample) + previous frame's temporal result -> gGiRes[cur]
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirGiTemporal(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint idx = px.y * W + px.x;
    if (gOutDepth[px] >= 0.9999) return;

    uint frameIdx = gCam.frameParams.z;
    uint rng = initRng(px, frameIdx, 0x31415926u);
    GiPixel g = giPixel(px);
    uint curBase = giCurBase(W, H);
    uint prevBase = (W * H) - curBase;

    // (this frame's sample stays as it is)
    if (g.metallic >= 0.99 || g.transmission >= 0.95 || frameIdx == 0u) return;
    GiReservoir curr = giLoad(curBase + idx);

    GiReservoir prev = curr;
    prev.M = 0u;
    float2 motion = gGbufMotion[px].xy;
    float2 prevUv = (float2(px) + 0.5) / float2(W, H) + motion;
    int2 prevPx = int2(floor(prevUv * float2(W, H)));
    if (prevPx.x >= 0 && prevPx.y >= 0 && prevPx.x < int(W) && prevPx.y < int(H)) {
        float4 prevND = lastSurface(uint2(prevPx));
        if (prevND.w > 0.0 && abs(g.linDepth - prevND.w) / max(g.linDepth, 1e-3) < 0.08 && dot(g.N, prevND.xyz) > 0.85) {
            GiReservoir p = giLoad(prevBase + uint(prevPx.y) * W + uint(prevPx.x));
            // The reservoir's shading point must be this one: on a moved / rotated object the reprojected
            // reservoir sits at the surface's OLD world position, and its sample (world space) is stale.
            float3 dVis = p.visiblePos - g.pos;
            bool samePoint = abs(dot(dVis, g.N)) < 0.02 * max(g.linDepth, 0.05)
                && length(dVis) < 0.05 * max(g.linDepth, 0.05);
            if (samePoint) {
                prev = p;
                // Short history while anything moves: a moving object's bounce light / occlusion changes on
                // static surfaces too, and 16 frames of it would trail behind it.
                prev.M = min(p.M, sceneInMotion() ? 4u : 16u);
            }
        }
    }

    float Mc = float(curr.M);
    float Mp = float(prev.M);
    GiReservoir combined = curr;
    combined.weightSum = 0.0;
    combined.targetPdf = 0.0;
    bool reused = false;
    if (curr.M > 0u && curr.W > 0.0) {
        float pc = giTargetOf(curr, g.pos, g.N);
        float pp = (prev.M > 0u) ? giTargetOf(curr, prev.visiblePos, prev.visibleNormal) : 0.0;
        float d = Mc * pc + Mp * pp;
        float m = d > 0.0 ? Mc * pc / d : 0.0;
        giStream(combined, curr, pc, m * pc * curr.W * giSolidToArea(curr.visiblePos, curr.samplePos, curr.sampleNormal), rng);
    }
    if (prev.M > 0u && prev.W > 0.0) {
        float pc = giTargetOf(prev, g.pos, g.N);
        float pp = giTargetOf(prev, prev.visiblePos, prev.visibleNormal);
        float d = Mc * pc + Mp * pp;
        float m = d > 0.0 ? Mp * pp / d : 0.0;
        reused = giStream(combined, prev, pc,
                          m * pc * prev.W * giSolidToArea(prev.visiblePos, prev.samplePos, prev.sampleNormal), rng);
    }
    combined.M = curr.M + prev.M;
    combined.visiblePos = g.pos;
    combined.visibleNormal = g.N;
    combined.W = giFinishW(combined, g.pos, g.N);

    // Last frame's sample was visible from this same point; it can only have become hidden if something moved.
    if (reused && combined.W > 0.0 && sceneInMotion()) {
        float3 toS = combined.samplePos - g.pos;
        float dS = length(toS);
        if (dS > 1e-3 && !traceVisibility(offsetRay(g.pos, g.N), toS / dS, 1e-4, max(dS * 0.98 - 2e-3, 1e-4))) {
            combined.W = 0.0;
        }
    }
    giStore(curBase + idx, combined);
}

// Stage 3C: spatial reuse of this frame's temporal results (gGiRes[cur]) with pairwise MIS, then shading:
// adds demodulated indirect irradiance L_i * W * (NoS / PI) to gDiffuseRaw. Writes no reservoir (the next frame's
// temporal pass reuses temporal results only, so spatial reuse does not feed back into history).
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirGiSpatial(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint idx = px.y * W + px.x;
    if (gOutDepth[px] >= 0.9999) return;
    GiPixel g = giPixel(px);
    if (g.metallic >= 0.99 || g.transmission >= 0.95) return;

    uint rng = initRng(px, gCam.frameParams.z, 0x27182818u);
    uint curBase = giCurBase(W, H);
    GiReservoir center = giLoad(curBase + idx);
    bool centerValid = center.M > 0u && center.W > 0.0;

    // Neighbours whose shading point lies on our surface (plane distance and world distance both small vs. depth)
    static const uint GI_TAPS = 3u;
    uint nbIdx[GI_TAPS];
    uint k = 0u;
    float T = float(center.M);
    for (uint s = 0u; s < GI_TAPS; ++s) {
        float2 u = rand02(rng);
        float ang = TWO_PI * u.x;
        float rad = 18.0 * sqrt(u.y);
        int2 nPx = int2(px) + int2(round(cos(ang) * rad), round(sin(ang) * rad));
        if (nPx.x < 0 || nPx.y < 0 || nPx.x >= int(W) || nPx.y >= int(H) || all(nPx == int2(px))) continue;
        float nDepth = gGbufMotion[uint2(nPx)].z;
        float3 nNorm = normalize(gOutNormal[uint2(nPx)].xyz);
        if (abs(g.linDepth - nDepth) / max(g.linDepth, 1e-3) > 0.08 || dot(g.N, nNorm) < 0.88) continue;
        uint ni = curBase + uint(nPx.y) * W + uint(nPx.x);
        GiReservoir nb = giLoad(ni);
        if (nb.M == 0u) continue;
        float3 dv = nb.visiblePos - g.pos;
        if (abs(dot(dv, g.N)) > 0.02 * max(g.linDepth, 0.05) || length(dv) > 0.25 * max(g.linDepth, 0.05)) continue;
        nbIdx[k] = ni;
        T += float(min(nb.M, 16u));
        k++;
    }

    // Pairwise MIS with confidence weights, as ReSTIR DI's spatial pass (restir_di.slang): a = M_c / k, b = M_i,
    // each pair's share (a + b) / T. A sample is shifted by reconnection at x2 where x2 allows it (targets in area
    // measure at each reservoir's own shading point), else by random replay (solid-angle targets, Jacobian 1); a
    // replay traces one ray, so only the first neighbour pair replays (for the others the shift fails both ways).
    GiReservoir combined = center;
    combined.weightSum = 0.0;
    combined.targetPdf = 0.0;
    bool fromNeighbor = false;
    bool replayed = false;
    float pcXc = 0.0;
    float wcBase = 0.0;
    if (centerValid) {
        bool rc = giReconnectable(center);
        pcXc = rc ? giTargetOf(center, g.pos, g.N) : giReplayTargetAt(g.pos, g.N, center.samplePos, center.sampleNormal);
        wcBase = rc ? center.W * giSolidToArea(center.visiblePos, center.samplePos, center.sampleNormal) : center.W;
    }
    float mc = (k == 0u) ? 1.0 : 0.0;
    float a = float(center.M) / float(max(k, 1u));
    for (uint i = 0u; i < k; ++i) {
        GiReservoir nb = giLoad(nbIdx[i]);
        bool replayPair = (i == 0u);
        float b = float(min(nb.M, 16u));
        float share = (a + b) / max(T, 1.0);
        if (centerValid) {
            float piXc = 0.0;
            if (giReconnectable(center)) {
                piXc = giTargetOf(center, nb.visiblePos, nb.visibleNormal);
            } else if (replayPair) {
                float3 x2, n2;
                piXc = giReplayTarget(giSeed(center), nb.visiblePos, nb.visibleNormal, x2, n2);
            }
            float d = a * pcXc + b * piXc;
            mc += d > 0.0 ? share * a * pcXc / d : 0.0;
        }
        if (nb.W > 0.0) {
            GiReservoir cand = nb;
            float pcYi = 0.0, piYi, wBase;
            if (giReconnectable(nb)) {
                pcYi = giTargetOf(nb, g.pos, g.N);
                piYi = giTargetOf(nb, nb.visiblePos, nb.visibleNormal);
                wBase = nb.W * giSolidToArea(nb.visiblePos, nb.samplePos, nb.sampleNormal);
            } else {
                piYi = giReplayTargetAt(nb.visiblePos, nb.visibleNormal, nb.samplePos, nb.sampleNormal);
                wBase = nb.W;
                if (replayPair) pcYi = giReplayTarget(giSeed(nb), g.pos, g.N, cand.samplePos, cand.sampleNormal);
            }
            float d = a * pcYi + b * piYi;
            float mi = d > 0.0 ? share * b * piYi / d : 0.0;
            if (giStream(combined, cand, pcYi, mi * pcYi * wBase, rng)) {
                fromNeighbor = giReconnectable(nb);
                replayed = !giReconnectable(nb);
            }
        }
    }
    if (centerValid) {
        if (giStream(combined, center, pcXc, mc * pcXc * wcBase, rng)) {
            fromNeighbor = false;
            replayed = false;
        }
    }
    float Wfinal = 0.0;
    if (giReconnectable(combined)) {
        Wfinal = giFinishW(combined, g.pos, g.N);
    } else if (combined.targetPdf > 0.0) {
        // solid-angle measure already; the same cap as giFinishW (W * NoS <= 4)
        float3 toX = combined.samplePos - g.pos;
        float NoX = max(dot(g.N, toX / max(length(toX), 1e-3)), 1e-3);
        Wfinal = min(combined.weightSum / combined.targetPdf, 4.0 / NoX);
    }
    // a replayed sample keeps its target's approximation only for the weights: its radiance is the replayed path's
    if (replayed && Wfinal > 0.0) {
        float3 L;
        if (giReplayRadiance(giSeed(combined), g.pos, g.N, L)) {
            combined.sampleRadiance = L;
        } else {
            Wfinal = 0.0;
        }
    }

    // Visibility: a sample taken from a neighbour must be visible from THIS point, else it lights through walls
    // and creases (bright off-surface bleed). One shadow ray.
    float3 toS = combined.samplePos - g.pos;
    float dS = length(toS);
    if (fromNeighbor && Wfinal > 0.0 && dS > 1e-3) {
        if (!traceVisibility(offsetRay(g.pos, g.N), toS / dS, 1e-4, max(dS * 0.98 - 2e-3, 1e-4))) Wfinal = 0.0;
    }

    if (Wfinal > 0.0) {
        float NoS = (dS > 1e-5) ? max(dot(g.N, toS / dS), 0.0) : 0.0;
        if (NoS > 1e-4) {
            float3 wo = normalize(gCam.camPosNear.xyz - g.pos);
            float NoV = max(dot(g.N, wo), 1e-5);
            float roughness = clamp(gOutNormal[px].w, 0.005, 1.0);
            float rSpec = dielectricSpecReflectance(NoV, roughness, 0.04);
            float kD = (1.0 - g.metallic) * (1.0 - g.transmission) * (1.0 - rSpec);
            float3 indirect = kD * combined.sampleRadiance * Wfinal * (NoS * INV_PI);
            float im = max(indirect.r, max(indirect.g, indirect.b));
            if (im > 200.0) indirect *= 200.0 / im;
            float4 cur = gDiffuseRaw[px];
            gDiffuseRaw[px] = float4(cur.rgb + indirect, 1.0);
        }
    }
}
