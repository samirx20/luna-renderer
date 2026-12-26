// Luna v3 M5-B §5: hard caustics, part 2.
//   A. Multi-interface nested-glass + specular-chain MNEE (up to CV_MAX_CHAIN = 4 specular vertices).
//   B. A lightweight GPU caustic photon map (fixed-VRAM spatial hash) for reflective caustics (gold rings, water
//      ripples, light off mirrors) and caustics seen through mirrors.
//
// It includes common.slang (#pragma once) for the scene TLAS, instances, materials, lights and the MNEE vertex helpers
// (MneeVertex, mneeReconstructVertex, mneeProjectToInstance, mneeFresnelDielectric, mneeDispersiveIor,
// mneeSpectralWeight). The path tracer's shadow stage solves chains (evalSpecularChains), its shade stage gathers photons
// (evalCausticPhotonGather); every other name here is cv- / Cv- prefixed.
//
// ---------------------------------------------------------------------------------------------------------------
// Units and conventions (all world space, metres, linear Rec.709 radiometry as in the rest of Luna)
//   - Light records: common.slang GpuLight / lights.slang conventions. rect/disk/sphere/spot radiance =
//     colour * (normalizeFlag ? intensity / area : intensity); distant: irradiance = colour * intensity.
//     Triangle and emissive-mesh lights are not photon emitters and not MNEE targets here (returns nothing).
//   - Every specular vertex normal n is oriented toward the INCIDENT side (toward x_{i-1}, i.e. toward the shading
//     point x0 for MNEE). etaI = IOR on the incident side, etaO = IOR on the far side (etaO == etaI on reflection).
//   - "Specular" = roughness < LUNA_SPEC_ROUGH_MAX (common.slang, 0.08). Smooth dielectric: transmissionWeight >= 0.85,
//     metallic <= 0.5. Smooth mirror: metallic > 0.5.
//   - Nested dielectrics: a 4-deep IOR stack (Schmidt & Budge 2002 without priorities). Entering a front face pushes
//     the material IOR; leaving pops that instance. An interface whose two sides have the same IOR (liquid filling a
//     glass with coincident walls) is not a vertex. Both A and B start with the shading point / light in air
//     (IOR 1); radiance scaling (etaO/etaI)^2 cancels over a chain that starts and ends in the same medium, so it is
//     not applied.
// ---------------------------------------------------------------------------------------------------------------
//
// A. evalSpecularChains(x0, dirToLight, tMax, glassRng, ...), without SMS: the factor that replaces the shadow ray's 0/1
//    visibility for a light sample whose straight shadow ray was "blocked by smooth glass" (visCode 2). Steps:
//      1. Seed: walk the straight shadow ray, collect every specular interface (nested IOR stack); a non-specular
//         blocker or more than 4 vertices -> 0 (a real shadow / out of budget).
//      2. Newton solve of the generalized half-vector constraints (Hanika et al. 2015, Zeltner et al. 2020):
//         refraction  C_i = tangential(etaI * wi + etaO * wo) / |.| = 0,
//         reflection  C_i = tangential(wi + wo) / |.| = 0,
//         with wi = normalize(x_{i-1} - x_i), wo = normalize(x_{i+1} - x_i), the tangent frame (T_i, B_i) and the
//         Weingarten normal derivatives of the interpolated vertex normals. The 2N x 2N Jacobian is block
//         tridiagonal (C_i depends on x_{i-1}, x_i, x_{i+1}) and is solved with the block Thomas algorithm
//         (2x2 blocks), then each vertex is re-projected onto its own instance (mneeProjectToInstance).
//      3. Validation: per-vertex side tests (refraction crosses the surface, reflection stays), no TIR, every
//         segment unoccluded (x0 -> v0 and v_last -> light: traceVisibility; interior segments: no hit at all).
//      4. Weight = prod(Fresnel T or R) * prod(tint of each entered dielectric) * hero-wavelength spectral weight
//         * focus, where focus = 1 / |det(d x_L / d w0)| normalised by the straight ray (dimensionless):
//         point/area light: (|x_L - x0|^2) / |d x_L/d u x d x_L/d v|, distant: 1 / |d w_out/d u x d w_out/d v|,
//         measured by shooting the converged chain analytically (second-order local surfaces, 0 extra rays).
//    CvMneeResult also returns the chain's segments in air (their fog).
//
// B. Caustic photon map, two dispatches per frame (one dispatch writes only its own buffers):
//      csCausticPhotonClear   (64 threads/group, dispatch ceil(max(tableSize, 4) / 64))  heads = empty, counters = 0
//      csCausticPhotonTrace   (64 threads/group, dispatch ceil(photonCount / 64))  emit, follow specular chains,
//                             deposit at the first non-specular surface after >= 1 specular event (L S+ D paths)
//    The path tracer calls evalCausticPhotonGather() at the first non-specular camera vertex (after any mirror / glass
//    prefix: that is how a caustic seen in a mirror is shown).
//    Hash: cell = floor(p / cellSize), slot = hash(cell) & tableMask, one singly linked list per slot (atomic head
//    exchange). Capacity comes from the card (renderer.rs caustic_photon_capacity: photonCapacity entries of 32 bytes
//    + as many heads of 4 bytes, 1/128 of VRAM as a power of two: 512k photons = 18 MB on 4 GB, 16M on 80 GB, 64M on
//    400 GB); photons past it are dropped and counted.
//    Density estimate: E(x) = sum_photons Phi_p * K(d), K = Epanechnikov disc kernel 2 / (pi r^2) * (1 - d^2/r^2),
//    with a thin-disc test (|dot(d, n)| <= 0.25 r) and normal / side rejection, so photons never leak across a
//    corner. Outgoing radiance = albedo / pi * E. cvProgressiveRadius() gives the SPPM radius schedule
//    (Hachisuka & Jensen 2009); cellSize must be >= 2 * radius (it is clamped up), so a gather visits <= 8 cells.
//    MNEE / photon partition (CV_FLAG_MNEE_PARTITION): photons whose specular chain is refraction-only through caustic
//    glass (cvIsCausticGlassInst: the glass A walks) and <= 4 vertices are NOT stored, because A renders them; so the
//    sum A + B counts every caustic path once. Smooth glass below 0.95 transmission stays B's. Without the
//    flag, B stores every L S+ D photon and the host must disable A for caustics.
//

#ifndef LUNA_CAUSTICS_VCM_SLANG
#define LUNA_CAUSTICS_VCM_SLANG

#include "common.slang"

// ------------------------------------------------------------------ bindings
// set 0 bindings 0..41 are common.slang's, 48..53 guide.slang's, 56..66 temporal_denoise.slang's; caustics take 72..
#ifndef CV_SET
#define CV_SET 0
#endif
#ifndef CV_BIND_PARAMS
#define CV_BIND_PARAMS 72
#endif
#ifndef CV_BIND_PHOTONS
#define CV_BIND_PHOTONS 73
#endif
#ifndef CV_BIND_HEADS
#define CV_BIND_HEADS 74
#endif
#ifndef CV_BIND_COUNTERS
#define CV_BIND_COUNTERS 75
#endif
#ifndef CV_BIND_LIGHT_CDF
#define CV_BIND_LIGHT_CDF 76
#endif

static const uint CV_MAX_CHAIN = 4u;            // specular vertices per MNEE chain
static const uint CV_IOR_STACK = 4u;            // nested dielectric depth
static const uint CV_EMPTY = 0xFFFFFFFFu;       // empty hash slot / end of list

static const uint CV_VTX_REFRACT = 0u;
static const uint CV_VTX_REFLECT = 1u;

// cvParams.flags
static const uint CV_FLAG_MNEE_PARTITION = 1u;  // photons skip refraction-only chains of <= 4 vertices (A covers them)
static const uint CV_FLAG_LIGHT_CDF = 2u;       // pick photon lights by gCvLightCdf (else uniformly)
static const uint CV_FLAG_DISPERSION = 8u;      // photons carry one hero wavelength through dispersive glass
// LUNA-NEXT rank 8: SMS (A2) runs in the shadow stage: photons skip the chains it sums (instead of the MNEE partition):
// <= 4 specular vertices, every one a refraction through caustic glass or a smooth shadow-casting mirror, no
// reflection off glass, no thin wall (the photon lights are exactly the lights SMS walks mirrors for)
static const uint CV_FLAG_SMS = 16u;

static const uint CV_SMS_MAX_CASTERS = 32u;     // CvParams.smsCasters entries
static const uint CV_SMS_MAX_TRIALS = 64u;      // fresh seeds until a solution comes back, at most
static const uint CV_SMS_DISPERSIVE = 1u;       // CvParams.sms.w: some caustic glass disperses (a hero wavelength)

// Counters (gCvCounters): [0] photons stored, [1] photons dropped (over budget), [2] photons emitted, [3] reserved,
// [4..6] Wave 24: world-space min of every STORED photon's position (x, y, z), [7..9] its max, each as an
// order-preserving uint (cvOrderedU: float order == uint order), so atomic min / max build the box. The clear pass
// starts min at 0xFFFFFFFF and max at 0: an empty map is a box no point is inside (every gather rejects at once).
// renderer.rs CAUSTIC_COUNTERS_BYTES = CV_CTR_COUNT * 4.
static const uint CV_CTR_STORED = 0u;
static const uint CV_CTR_DROPPED = 1u;
static const uint CV_CTR_EMITTED = 2u;
static const uint CV_CTR_BOX_MIN = 4u;
static const uint CV_CTR_BOX_MAX = 7u;
static const uint CV_CTR_COUNT = 10u;

// A float as a uint whose unsigned order is the float's order (negatives flipped whole, positives get the sign bit).
uint cvOrderedU(float f) {
    uint u = asuint(f);
    return ((u & 0x80000000u) != 0u) ? ~u : (u | 0x80000000u);
}

struct CvParams {
    float4 sceneCenterRadius;   // xyz = world bounds centre, w = bounding-sphere radius (distant-light photon disc)
    float4 gather;              // x = gather radius r (m), y = cell size (m, clamped to >= 2r), z = normal cos min
                                // (default 0.8), w = unused (0; the smooth bound is common.slang LUNA_SPEC_ROUGH_MAX)
    float4 mnee;                // x = max focus (default 24), y = result clamp (default 32), z = Newton tolerance
                                // (default 5e-4), w = accept tolerance after the last iteration (default 4e-3)
    uint4 counts;               // x = photonCount (emitted this frame), y = photonCapacity, z = tableMask
                                // (tableSize - 1, tableSize a power of two), w = numLights in gCvLightCdf
    uint4 control;              // x = flags (CV_FLAG_*), y = frameIndex, z = maxPhotonDepth (default 8),
                                // w = maxGatherVisits (default 512)
    // LUNA-NEXT rank 8, specular manifold sampling (A2 below; renderer.rs write_sms_casters):
    uint4 sms;                  // x = caster spheres in smsCasters (0 = SMS off: the shadow stage runs chain MNEE),
                                // yz unused,
                                // w = flags (CV_SMS_DISPERSIVE) | mirror spheres << 8 (stored after the glass ones)
    float4 smsCasters[32];      // world bounding spheres (centre, radius) covering every caustic-glass instance, then
                                // every smooth mirror instance
};

// 32 bytes. dir = unit direction the photon travelled (from the light toward the surface), octahedral 2 x 16 bit.
struct CvPhoton {
    float3 pos;
    uint dirOct;
    uint powerRG;               // half2 flux r, g
    uint powerB;                // low 16 = half flux b, high 16 = specular vertex count | reflection flag << 15
    uint nrmOct;                // receiving surface normal (front side, toward the incoming photon), octahedral
    uint next;                  // next photon in the same hash slot, CV_EMPTY = end
};

[[vk::binding(CV_BIND_PARAMS, CV_SET)]] ConstantBuffer<CvParams> gCvParams;
[[vk::binding(CV_BIND_PHOTONS, CV_SET)]] RWStructuredBuffer<CvPhoton> gCvPhotons;
[[vk::binding(CV_BIND_HEADS, CV_SET)]] RWStructuredBuffer<uint> gCvHeads;
[[vk::binding(CV_BIND_COUNTERS, CV_SET)]] RWStructuredBuffer<uint> gCvCounters;
// numLights + 1 floats, non-decreasing, cdf[0] = 0, cdf[numLights] = 1 (light power: luma(colour) * intensity *
// area-or-pi-r^2 as the host computes it); only read with CV_FLAG_LIGHT_CDF.
[[vk::binding(CV_BIND_LIGHT_CDF, CV_SET)]] StructuredBuffer<float> gCvLightCdf;

// ------------------------------------------------------------------ small helpers

// Luna (g): the smooth bound every caustic estimator shares (it was gather.w here and a fixed 0.08 in the caustic-glass
// tests, the shadow hand-off and sms.rs: a gather.w below 0.08 left glass the shadow rays hand to SMS unwalked)
float cvSpecRoughMax() {
    return LUNA_SPEC_ROUGH_MAX;
}

bool cvIsSmoothDielectric(GpuMaterial mat) {
    return mat.coatParams.w >= 0.85 && mat.roughMetalIorSpec.x < cvSpecRoughMax() && mat.roughMetalIorSpec.y <= 0.5;
}

bool cvIsThinWalled(GpuMaterial mat) {
    return (mat.texIds1.z & 0x40u) != 0u;
}

bool cvIsSmoothMirror(GpuMaterial mat) {
    return mat.roughMetalIorSpec.y > 0.5 && mat.roughMetalIorSpec.x < cvSpecRoughMax();
}

// Smooth solid caustic glass on a shadow-casting instance: exactly wavefront.slang wfIsMneeCausticGlass (the
// path tracer culls the paths through it that SMS and MNEE add; the two must agree) and the glass whose shadow rays
// hand off to MNEE (common.slang shadowCandidateTransmit smoothCaustic, hitKind 2). Every caustic estimator's glass
// test is this one: the seed walk SMS and MNEE share (cvSeedWalk) and the photon trace's partition
// (csCausticPhotonTrace offSms / offMnee). Smooth glass below 0.95 transmission (cvIsSmoothDielectric, >= 0.85) lets
// shadow rays through straight, so neither SMS nor MNEE sums its chains: its caustics are the photon map's.
bool cvIsCausticGlassInst(uint instIdx) {
    GpuInstance inst = gInstances[instIdx];
    if (inst.normalRow0.w <= 0.5) return false;
    GpuMaterial gm = gMaterials[inst.materialIndex];
    return (saturate(gm.coatParams.w) >= 0.95) && ((gm.texIds1.z & 0x40u) == 0u)
        && (gm.roughMetalIorSpec.x < cvSpecRoughMax()) && (gm.roughMetalIorSpec.y <= 0.5)
        && (gm.baseColorAlpha.a >= 0.999) && (gm.texIds1.y == TEX_NONE);
}

// A smooth mirror on a shadow-casting instance (the mirrors SMS reflects off; the photon trace's CV_FLAG_SMS skip
// tests the same).
bool cvIsSmsMirrorInst(uint instIdx) {
    GpuInstance inst = gInstances[instIdx];
    return inst.normalRow0.w > 0.5 && cvIsSmoothMirror(gMaterials[inst.materialIndex]);
}

// Material IOR at the hero wavelength (wlNm <= 0: no dispersion).
float cvMaterialIor(GpuMaterial mat, float wlNm) {
    float baseIor = max(mat.roughMetalIorSpec.z, 1.02);
    float dispScale = float((mat.texIds1.w >> 8u) & 0xFFu) * (1.0 / 255.0);
    float dispAbbe = float((mat.texIds1.w >> 16u) & 0xFFFu) * 0.05;
    if (wlNm <= 0.0 || dispScale <= 0.005) return baseIor;
    return mneeDispersiveIor(baseIor, dispScale, dispAbbe, wlNm);
}

bool cvMaterialDisperses(GpuMaterial mat) {
    return float((mat.texIds1.w >> 8u) & 0xFFu) * (1.0 / 255.0) > 0.005;
}

// Conductor / coated mirror reflectance: linear Rec.709 base colour, F82 edge tint (specTint), and clearcoat.
float3 cvMirrorReflectance(uint instIdx, GpuMaterial mat, float cosI) {
    bool furnace = (gCam.sceneParams.z & 1u) != 0u;
    float3 base = furnace ? float3(1.0) : lightTint(gInstances[instIdx], mat);
    float3 specTint = furnace ? float3(1.0) : saturate(max(mat.specTintSssG.rgb, float3(0.0)));
    float metallic = saturate(mat.roughMetalIorSpec.y);
    float specLevel = max(mat.roughMetalIorSpec.w, 0.0);
    float ior = max(mat.roughMetalIorSpec.z, 1.01);
    float f = (ior - 1.0) / (ior + 1.0);
    float3 f0Diel = float3(clamp(f * f * specLevel * 2.0, 0.0, 1.0));
    float specScale = saturate(specLevel * 2.0);
    float3 baseF = lerp(fresnelSchlick(cosI, f0Diel * specTint) * specScale, fresnelF82Tint(cosI, base, specTint), metallic);
    float coatWeight = clamp(mat.coatParams.x, 0.0, 1.0);
    if (coatWeight <= 1e-4) return baseF;
    float coatIor = max(mat.coatParams.z, 1.01);
    float3 coatTint = furnace ? float3(1.0) : clamp(mat.coatTintSubsurf.rgb, float3(0.0), float3(1.0));
    float Fc = coatWeight * mneeFresnelDielectric(cosI, 1.0, coatIor);
    float neta = 1.0 / coatIor;
    float cosP = sqrt(max(1.0 - neta * neta * max(1.0 - cosI * cosI, 0.0), 1e-4));
    float pathLen = clamp(1.0 / max(cosP, 0.12), 1.0, 4.0);
    float3 ct = pow(max(coatTint, float3(1e-3)), float3(pathLen));
    float Ti = 1.0 - mneeFresnelDielectric(cosI, 1.0, coatIor);
    float FrExit = mneeFresnelDielectric(cosP, coatIor, 1.0);
    float FtExit = 1.0 - FrExit;
    float3 underAlb = clamp(lerp(base, float3(0.95), metallic), float3(0.0), float3(0.98));
    float3 darken = FtExit / max(float3(1.0) - ct * FrExit * underAlb, float3(0.05));
    float3 coatSeries = Ti * ct * lerp(float3(1.0), darken, saturate(mat.coatExtra.x));
    float3 coatSpec = (mat.coatParams.y < cvSpecRoughMax()) ? float3(Fc) : float3(0.0);
    return coatSpec + lerp(float3(1.0), coatSeries, coatWeight) * baseF;
}

float3 cvGeomNormal(uint instIdx, uint primIdx) {
    GpuInstance inst = gInstances[instIdx];
    if (instIsCurves(inst)) return float3(0.0, 0.0, 1.0);  // a strand has no triangle to read
    uint i0 = gIndices[inst.indexOffset + primIdx * 3u + 0u];
    uint i1 = gIndices[inst.indexOffset + primIdx * 3u + 1u];
    uint i2 = gIndices[inst.indexOffset + primIdx * 3u + 2u];
    float3 p0 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, gVertices[inst.vertexOffset + i0].pos);
    float3 p1 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, gVertices[inst.vertexOffset + i1].pos);
    float3 p2 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, gVertices[inst.vertexOffset + i2].pos);
    float3 c = cross(p1 - p0, p2 - p0);
    float l = length(c);
    return (l > 1e-12) ? (c / l) : float3(0.0, 0.0, 1.0);
}

// Octahedral unit-vector encoding, 2 x 16-bit unorm (Cigolle et al. 2014).
uint cvOctEncode(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-12);
    float2 e = n.xy;
    if (n.z < 0.0) {
        float2 s = float2((e.x >= 0.0) ? 1.0 : -1.0, (e.y >= 0.0) ? 1.0 : -1.0);
        e = (float2(1.0) - abs(e.yx)) * s;
    }
    uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * 65535.0));
    return q.x | (q.y << 16u);
}

float3 cvOctDecode(uint p) {
    float2 e = float2(float(p & 0xFFFFu), float(p >> 16u)) * (2.0 / 65535.0) - 1.0;
    float3 n = float3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    return normalize(n);
}

// ------------------------------------------------------------------ nested dielectric IOR stack

struct CvIorStack {
    uint inst[4];
    float ior[4];
    uint mat[4];
    uint count;
};

CvIorStack cvIorStackEmpty() {
    CvIorStack s;
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        s.inst[k] = CV_EMPTY;
        s.ior[k] = 1.0;
        s.mat[k] = CV_EMPTY;
    }
    s.count = 0u;
    return s;
}

float cvIorTop(CvIorStack s) {
    return (s.count > 0u) ? s.ior[s.count - 1u] : 1.0;
}

uint cvIorTopMat(CvIorStack s) {
    return (s.count > 0u) ? s.mat[s.count - 1u] : CV_EMPTY;
}

// Enter instIdx with IOR ior: returns false when the stack is full (path dropped, not mis-refracted).
bool cvIorPush(inout CvIorStack s, uint instIdx, float ior, uint matIdx = CV_EMPTY) {
    if (s.count >= CV_IOR_STACK) return false;
    s.inst[s.count] = instIdx;
    s.ior[s.count] = ior;
    s.mat[s.count] = matIdx;
    s.count += 1u;
    return true;
}

// Leave instIdx: removes its entry (wherever it is, so overlapping volumes stay consistent). Returns its IOR in
// iorOut (or fallbackIor when it was never entered: a ray that started inside it).
void cvIorPop(inout CvIorStack s, uint instIdx, float fallbackIor, out float iorOut) {
    iorOut = fallbackIor;
    int found = -1;
    for (int k = int(s.count) - 1; k >= 0; --k) {
        if (s.inst[k] == instIdx) {
            found = k;
            break;
        }
    }
    if (found < 0) return;
    iorOut = s.ior[found];
    for (uint k = uint(found); k + 1u < s.count; ++k) {
        s.inst[k] = s.inst[k + 1u];
        s.ior[k] = s.ior[k + 1u];
        s.mat[k] = s.mat[k + 1u];
    }
    s.count -= 1u;
    s.inst[s.count] = CV_EMPTY;
    s.ior[s.count] = 1.0;
    s.mat[s.count] = CV_EMPTY;
}

// ===================================================================================== A. specular-chain MNEE

struct CvChainVertex {
    MneeVertex g;      // pos, n (toward the incident side), T, B, dNdu, dNdv
    uint inst;
    uint kind;         // CV_VTX_REFRACT / CV_VTX_REFLECT
    float etaI;        // IOR on the incident side
    float etaO;        // IOR on the far side (== etaI for reflection)
    uint matIdx;
    uint entering;     // 1 = this refraction enters the material (its tint applies to the next segment)
};

struct CvChain {
    CvChainVertex v[4];
    uint count;
};

struct CvMneeResult {
    float3 weight;          // the visibility factor (what a light sample's radiance is multiplied by)
    float3 dirToFirst;      // unit direction x0 -> first specular vertex
    bool valid;
    float3 lastPos;         // Wave 8: the chain's last specular vertex (the light segment starts here: its fog)
    float firstDist;        // Wave 8: |x0 -> first specular vertex| (the receiver segment: its fog)
};

CvMneeResult cvMneeResultNone() {
    CvMneeResult r;
    r.weight = float3(0.0);
    r.dirToFirst = float3(0.0, 0.0, 1.0);
    r.valid = false;
    r.lastPos = float3(0.0);
    r.firstDist = 0.0;
    return r;
}

float3 cvChainPrevPos(CvChain ch, uint i, float3 x0) {
    return (i == 0u) ? x0 : ch.v[i - 1u].g.pos;
}

// Generalized half-vector constraint at a vertex with the given (possibly perturbed) position and normal.
// nextIsDir: xNext is a unit direction toward the light (distant light) instead of a point.
float2 cvConstraint(
    float3 p, float3 n, float3 T, float3 B, uint kind, float etaI, float etaO,
    float3 xPrev, float3 xNext, bool nextIsDir
) {
    float3 wi = normalize(xPrev - p);
    float3 wo = nextIsDir ? xNext : normalize(xNext - p);
    float3 h = (kind == CV_VTX_REFLECT) ? (wi + wo) : (etaI * wi + etaO * wo);
    h /= max(length(h), 1e-8);
    float3 tp = T - n * dot(T, n);
    tp /= max(length(tp), 1e-8);
    float3 bp = cross(n, tp);
    return float2(dot(h, tp), dot(h, bp));
}

// Constraint i with vertex positions / normals taken from the chain, optionally one vertex j perturbed.
float2 cvConstraintI(
    CvChain ch, uint i, float3 x0, float3 xL, bool isDistant, float3 dL,
    uint pj, float3 pjPos, float3 pjNrm
) {
    float3 p = (pj == i) ? pjPos : ch.v[i].g.pos;
    float3 n = (pj == i) ? pjNrm : ch.v[i].g.n;
    float3 xPrev = (i == 0u) ? x0 : ((pj == i - 1u) ? pjPos : ch.v[i - 1u].g.pos);
    bool last = (i + 1u == ch.count);
    bool nextIsDir = last && isDistant;
    float3 xNext = last ? (isDistant ? dL : xL) : ((pj == i + 1u) ? pjPos : ch.v[i + 1u].g.pos);
    return cvConstraint(p, n, ch.v[i].g.T, ch.v[i].g.B, ch.v[i].kind, ch.v[i].etaI, ch.v[i].etaO, xPrev, xNext, nextIsDir);
}

// Block-tridiagonal Newton step: J dx = -c with J_i = [A_i | B_i | C_i] on (x_{i-1}, x_i, x_{i+1}).
// Returns false when a pivot block is singular.
bool cvNewtonStep(CvChain ch, float3 x0, float3 xL, bool isDistant, float3 dL, float2 c[4], out float2 dx[4]) {
    const float eps = 1e-4;
    const float invEps = 1.0 / eps;
    float2x2 Am[4], Bm[4], Cm[4];
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        dx[k] = float2(0.0);
        Am[k] = float2x2(0, 0, 0, 0);
        Bm[k] = float2x2(1, 0, 0, 1);
        Cm[k] = float2x2(0, 0, 0, 0);
    }
    uint N = ch.count;
    // Finite-difference columns: perturb vertex j along T_j (u) and B_j (v); constraints j-1, j, j+1 change.
    for (uint j = 0u; j < N; ++j) {
        MneeVertex g = ch.v[j].g;
        float3 pu = g.pos + g.T * eps;
        float3 nu = normalize(g.n + g.dNdu * eps);
        float3 pv = g.pos + g.B * eps;
        float3 nv = normalize(g.n + g.dNdv * eps);
        uint i0 = (j > 0u) ? (j - 1u) : 0u;
        uint i1 = min(j + 1u, N - 1u);
        for (uint i = i0; i <= i1; ++i) {
            float2 du = (cvConstraintI(ch, i, x0, xL, isDistant, dL, j, pu, nu) - c[i]) * invEps;
            float2 dv = (cvConstraintI(ch, i, x0, xL, isDistant, dL, j, pv, nv) - c[i]) * invEps;
            float2x2 blk = float2x2(du.x, dv.x, du.y, dv.y);
            if (i == j) {
                Bm[i] = blk + float2x2(1e-5, 0, 0, 1e-5);
            } else if (j + 1u == i) {
                Am[i] = blk;     // dC_i / dx_{i-1}
            } else {
                Cm[i] = blk;     // dC_i / dx_{i+1}
            }
        }
    }
    // Block Thomas forward sweep.
    float2x2 Cp[4];
    float2 dp[4];
    float2x2 inv;
    if (!mneeInvert2x2(Bm[0], inv)) return false;
    Cp[0] = mul(inv, Cm[0]);
    dp[0] = mul(inv, -c[0]);
    for (uint i = 1u; i < N; ++i) {
        float2x2 M = Bm[i] - mul(Am[i], Cp[i - 1u]);
        if (!mneeInvert2x2(M, inv)) return false;
        Cp[i] = mul(inv, Cm[i]);
        dp[i] = mul(inv, -c[i] - mul(Am[i], dp[i - 1u]));
    }
    // Back substitution.
    dx[N - 1u] = dp[N - 1u];
    for (int i = int(N) - 2; i >= 0; --i) {
        dx[i] = dp[i] - mul(Cp[i], dx[i + 1]);
    }
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        if (!all(isfinite(dx[k]))) return false;
    }
    return true;
}

float cvChainError(CvChain ch, float3 x0, float3 xL, bool isDistant, float3 dL, out float2 c[4]) {
    float err = 0.0;
    [unroll]
    for (uint k = 0u; k < 4u; ++k) c[k] = float2(0.0);
    for (uint i = 0u; i < ch.count; ++i) {
        c[i] = cvConstraintI(ch, i, x0, xL, isDistant, dL, CV_EMPTY, float3(0.0), float3(0.0));
        err += length(c[i]);
    }
    return err;
}

// Walks a seed path x0 -> dir through caustic glass (nested IOR stack) and builds its specular chain. `bend`:
//   false (MNEE's): straight on to tMax, whatever the glass does to the ray. Anything but caustic glass on the way (a
//     mirror too: those chains are B's) blocks it. Exactly the chains the photon partition skips and the path tracer culls
//     (WF_MNEE_CULL): a pane under 0.95 transmission on the line is the photon map's;
//   true (SMS's): as light goes, refracted at every interface (and with allowMirror reflected off smooth mirrors), until it
//     leaves the glass; total internal reflection ends it (a reflection off glass: not this chain kind).
// wlNm > 0: the dispersive IORs at that hero wavelength; a straight walk whose first glass disperses picks it from
// glassRng (one for the whole chain).
// False: no vertex, more than CV_MAX_CHAIN, a full IOR stack, or an end inside glass (the chain must end in air).
bool cvSeedWalk(float3 x0, float3 dir, float tMax, bool bend, bool allowMirror, float glassRng, inout float wlNm, out CvChain ch) {
    ch = (CvChain)0;
    ch.count = 0u;
    CvIorStack stack = cvIorStackEmpty();
    float3 origin = x0;
    float3 d = dir;
    float remaining = tMax;
    [loop]
    for (uint hop = 0u; hop < 2u * CV_MAX_CHAIN + 2u; ++hop) {
        RayDesc ray;
        ray.Origin = origin;
        ray.Direction = d;
        ray.TMin = bend ? 1e-4 : 1e-5;
        ray.TMax = remaining;
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(gScene, RAY_FLAG_FORCE_OPAQUE, 0x02, ray);
        float2 cvUhq = float2(0.0, 0.5);
        // LUNA-NEXT rank 5: curve segments (procedural AABBs) are candidates even on a FORCE_OPAQUE query
        while (q.Proceed()) {
            CV_PROCEDURAL(q, ray.TMax, cvUhq)
        }
        if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) break;
        uint instIdx = q.CommittedInstanceID();
        uint primIdx = COMMITTED_PRIM(q);
        bool mirror = allowMirror && cvIsSmsMirrorInst(instIdx);
        if (!mirror && !cvIsCausticGlassInst(instIdx)) {
            if (!bend) return false;
            break;
        }
        uint matIdx = gInstances[instIdx].materialIndex;
        GpuMaterial mat = gMaterials[matIdx];
        if (hop == 0u && !bend && wlNm <= 0.0 && cvMaterialDisperses(mat)) {
            uint s = asuint(glassRng) ^ pcgHash(instIdx * 0x9E3779B9u + 0x51a7u);
            wlNm = 425.0 + rand01(s) * 235.0;
        }
        float t = q.CommittedRayT();
        float3 hp = origin + d * t;
        float etaI = cvIorTop(stack);
        float etaO = etaI;
        bool entering = false;
        if (!mirror) {
            entering = dot(cvGeomNormal(instIdx, primIdx), d) < 0.0;
            float matIor = cvMaterialIor(mat, wlNm);
            if (entering) {
                if (!cvIorPush(stack, instIdx, matIor)) return false;
                etaO = matIor;
            } else {
                cvIorPop(stack, instIdx, matIor, etaI);
                etaO = cvIorTop(stack);
            }
        }
        if (mirror || abs(etaI - etaO) > 1e-4) {
            if (ch.count >= CV_MAX_CHAIN) return false;
            CvChainVertex cv;
            cv.g = mneeReconstructVertex(instIdx, primIdx, q.CommittedTriangleBarycentrics(), hp, -d);
            cv.inst = instIdx;
            cv.kind = mirror ? CV_VTX_REFLECT : CV_VTX_REFRACT;
            cv.etaI = etaI;
            cv.etaO = etaO;
            cv.matIdx = matIdx;
            cv.entering = entering ? 1u : 0u;
            ch.v[ch.count] = cv;
            ch.count += 1u;
            if (mirror) {
                d = normalize(reflect(d, cv.g.n));
            } else if (bend) {
                float3 wr = refract(d, cv.g.n, etaI / etaO);
                if (dot(wr, wr) < 1e-4) return false;
                d = normalize(wr);
            }
        }
        origin = hp + d * 1e-5;
        remaining -= t + 1e-5;
        if (remaining <= 1e-4) break;
    }
    return ch.count > 0u && stack.count == 0u;
}

// Shoots the converged chain from x0 along w using each vertex's local second-order surface (plane + Weingarten
// normal), refracting / reflecting at each. Outputs the leaving direction and its hit on the light plane.
bool cvShootChain(
    CvChain ch, float3 x0, float3 w, bool isDistant, float3 xL, float3 lightPlaneN,
    out float3 outDir, out float3 outLightPt
) {
    outDir = float3(0.0);
    outLightPt = float3(0.0);
    float3 p = x0;
    for (uint i = 0u; i < ch.count; ++i) {
        MneeVertex g = ch.v[i].g;
        float denom = dot(w, g.n);
        if (abs(denom) < 1e-5) return false;
        float t = dot(g.pos - p, g.n) / denom;
        if (t <= 1e-5) return false;
        p = p + w * t;
        float3 dp = p - g.pos;
        float3 n = normalize(g.n + g.dNdu * dot(dp, g.T) + g.dNdv * dot(dp, g.B));
        if (ch.v[i].kind == CV_VTX_REFLECT) {
            w = reflect(w, n);
        } else {
            float3 wr = refract(w, n, ch.v[i].etaI / ch.v[i].etaO);
            if (dot(wr, wr) < 1e-4) return false;
            w = wr;
        }
        w = normalize(w);
    }
    outDir = w;
    if (!isDistant) {
        float dl = dot(w, lightPlaneN);
        if (abs(dl) < 1e-5) return false;
        float tL = dot(xL - p, lightPlaneN) / dl;
        if (tL <= 1e-5) return false;
        outLightPt = p + w * tL;
    }
    return true;
}

// Any opaque-forced hit on (a, b) -> blocked. Interior chain segments must be empty.
bool cvSegmentClear(float3 a, float3 b) {
    float3 d = b - a;
    float len = length(d);
    if (len <= 4e-3) return true;
    d /= len;
    RayDesc ray;
    ray.Origin = a + d * 2e-3;
    ray.Direction = d;
    ray.TMin = 1e-4;
    ray.TMax = len - 4e-3;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(gScene, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE, 0x02, ray);
    float2 cvUhq = float2(0.0, 0.5);
    // LUNA-NEXT rank 5: curve segments (procedural AABBs) are candidates even on a FORCE_OPAQUE query
    while (q.Proceed()) {
        CV_PROCEDURAL(q, ray.TMax, cvUhq)
    }
    return q.CommittedStatus() == COMMITTED_NOTHING;
}

// Newton-solves a seeded chain (any mix of refraction / reflection vertices, 1..4) onto the specular manifold between
// x0 and the light. False = it did not converge (within the accept tolerance). dL = unit direction toward the light
// (distant) / the straight seed direction. SMS's trials after its first solution stop here: no visibility rays.
bool cvChainConverge(inout CvChain ch, float3 x0, float3 xL, bool isDistant, float3 dL) {
    if (ch.count == 0u || ch.count > CV_MAX_CHAIN) return false;

    float tol = (gCvParams.mnee.z > 0.0) ? gCvParams.mnee.z : 5e-4;
    float acceptTol = (gCvParams.mnee.w > 0.0) ? gCvParams.mnee.w : 4e-3;

    // Step limit and projection radius from the chain's extent.
    float extent = 0.05;
    for (uint i = 1u; i < ch.count; ++i) extent = max(extent, length(ch.v[i].g.pos - ch.v[i - 1u].g.pos));
    if (ch.count == 1u) extent = max(extent, 0.1 * length(ch.v[0].g.pos - x0));
    float projR = clamp(extent * 0.40, 0.02, 0.5);
    float maxStep = extent * 0.30;

    float2 c[4];
    bool converged = false;
    [loop]
    for (uint iter = 0u; iter < 8u; ++iter) {
        float err = cvChainError(ch, x0, xL, isDistant, dL, c);
        if (err < tol * float(ch.count)) {
            converged = true;
            break;
        }
        float2 dx[4];
        if (!cvNewtonStep(ch, x0, xL, isDistant, dL, c, dx)) break;
        float stepLen = 0.0;
        for (uint i = 0u; i < ch.count; ++i) stepLen = max(stepLen, length(dx[i]));
        float beta = (stepLen > maxStep) ? (maxStep / stepLen) : 1.0;

        CvChain next = ch;
        bool projected = false;
        [loop]
        for (uint ls = 0u; ls < 3u; ++ls) {
            bool ok = true;
            for (uint i = 0u; i < ch.count; ++i) {
                MneeVertex g = ch.v[i].g;
                float3 pred = g.pos + g.T * (dx[i].x * beta) + g.B * (dx[i].y * beta);
                MneeVertex nv;
                if (!mneeProjectToInstance(ch.v[i].inst, pred, g.n, projR, nv)) {
                    ok = false;
                    break;
                }
                next.v[i].g = nv;
            }
            if (ok) {
                projected = true;
                break;
            }
            beta *= 0.4;
        }
        if (!projected) break;
        ch = next;
    }
    if (!converged) {
        if (cvChainError(ch, x0, xL, isDistant, dL, c) > acceptTol * float(ch.count)) return false;
    }
    return true;
}

// Validates a converged chain (sides, TIR, every segment clear) and computes its weight: Fresnel and tint times the
// generalized geometry term relative to the straight ray (1 / det). clampFocus: MNEE's clamps (CvParams.mnee x, y and
// the det floor); without them (SMS) none.
CvMneeResult cvChainWeigh(CvChain ch, float3 x0, float3 xL, bool isDistant, float3 dL, float3 spectralW, bool clampFocus) {
    CvMneeResult res = cvMneeResultNone();
    if (ch.count == 0u || ch.count > CV_MAX_CHAIN) return res;
    float maxFocus = (gCvParams.mnee.x > 0.0) ? gCvParams.mnee.x : 24.0;
    float clampMax = (gCvParams.mnee.y > 0.0) ? gCvParams.mnee.y : 32.0;

    // Validate sides, TIR, accumulate Fresnel / tint / Beer-Lambert absorption.
    float3 throughput = spectralW;
    CvIorStack med = cvIorStackEmpty();
    for (uint i = 0u; i < ch.count; ++i) {
        CvChainVertex v = ch.v[i];
        float3 xPrev = cvChainPrevPos(ch, i, x0);
        bool last = (i + 1u == ch.count);
        float3 wi = normalize(xPrev - v.g.pos);
        float3 wo = last ? (isDistant ? dL : normalize(xL - v.g.pos)) : normalize(ch.v[i + 1u].g.pos - v.g.pos);
        float cosI = dot(wi, v.g.n);
        float cosO = dot(wo, v.g.n);
        GpuMaterial mat = gMaterials[v.matIdx];
        if (cosI <= 0.02) return res;
        if (v.kind == CV_VTX_REFLECT) {
            if (cosO <= 0.02) return res;
            if (cvIsSmoothDielectric(mat)) {
                float F = mneeFresnelDielectric(cosI, v.etaI, max(cvMaterialIor(mat, -1.0), 1.0001));
                throughput *= F;
            } else {
                throughput *= cvMirrorReflectance(v.inst, mat, cosI);
            }
        } else {
            if (cosO >= -0.02) return res;
            float r = v.etaI / v.etaO;
            if (r * r * max(0.0, 1.0 - cosI * cosI) >= 1.0) return res;   // TIR
            float F = mneeFresnelDielectric(cosI, v.etaI, v.etaO);
            throughput *= (1.0 - F);
            if (v.entering != 0u) {
                cvIorPush(med, v.inst, v.etaO, v.matIdx);
                if (!any(glassSigmaA(mat) > 0.0)) throughput *= glassSurfaceTint(gInstances[v.inst], mat);
            } else {
                float unusedEta;
                cvIorPop(med, v.inst, v.etaI, unusedEta);
            }
        }
        if (i + 1u < ch.count) {
            uint activeMat = cvIorTopMat(med);
            if (activeMat != CV_EMPTY) {
                float3 segSigma = glassSigmaA(gMaterials[activeMat]);
                if (any(segSigma > 0.0)) {
                    throughput *= exp(-segSigma * length(ch.v[i + 1u].g.pos - v.g.pos));
                }
            }
        }
    }

    // Visibility: x0 -> v0, interior segments, v_last -> light.
    float3 w0 = ch.v[0].g.pos - x0;
    float d0 = length(w0);
    if (d0 <= 1e-4) return res;
    w0 /= d0;
    for (uint i = 0u; i + 1u < ch.count; ++i) {
        if (!cvSegmentClear(ch.v[i].g.pos, ch.v[i + 1u].g.pos)) return res;
    }
    CvChainVertex vl = ch.v[ch.count - 1u];
    float3 wOut = isDistant ? dL : normalize(xL - vl.g.pos);
    float dOut = isDistant ? 1e20 : max(length(xL - vl.g.pos) - 2e-3, 1e-4);
    float3 outOff = (vl.kind == CV_VTX_REFLECT) ? vl.g.n : -vl.g.n;     // the light is on the far side for refraction
    [loop]
    for (uint e = 0u; e < 2u; ++e) {
        bool first = e == 0u;
        if (!traceVisibility(first ? x0 : (vl.g.pos + outOff * 2e-3), first ? w0 : wOut, 1e-4, first ? max(d0 - 2e-3, 1e-4) : dOut, -1.0))
            return res;
    }

    // Jacobian of the chain: x0 solid angle -> light plane area (or leaving solid angle for distant lights): shot along w0
    // and beside it on both sides
    float3 ub, vb;
    buildOnb(w0, ub, vb);
    const float fEps = 1e-4;
    float3 dS[3], pS[3];
    [loop]
    for (uint k = 0u; k < 3u; ++k) {
        float3 w = (k == 0u) ? w0 : normalize(w0 + (k == 1u ? ub : vb) * fEps);
        float3 dK, pK;
        if (!cvShootChain(ch, x0, w, isDistant, xL, -wOut, dK, pK)) return res;
        dS[k] = dK;
        pS[k] = pK;
    }
    float det;
    if (isDistant) {
        det = length(cross((dS[1] - dS[0]) / fEps, (dS[2] - dS[0]) / fEps));
    } else {
        float dTot = max(length(xL - x0), 0.05);
        det = length(cross((pS[1] - pS[0]) / fEps, (pS[2] - pS[0]) / fEps)) / (dTot * dTot);
    }
    if (!isfinite(det)) return res;
    float focus = clampFocus ? clamp(1.0 / max(det, 0.04), 0.0, maxFocus) : (1.0 / max(det, 1e-8));

    float3 result = throughput * focus;
    float mx = max(result.r, max(result.g, result.b));
    float cap = clampFocus ? clampMax : 0.0;   // SMS caps after its trial count (evalSpecularChains)
    if (cap > 0.0 && mx > cap) result *= cap / mx;
    result = select(isfinite(result) & (result > 0.0), result, float3(0.0));

    res.weight = result;
    res.dirToFirst = w0;
    res.valid = any(result > 0.0);
    res.lastPos = vl.g.pos;
    res.firstDist = d0;
    return res;
}

// Where the seeds of MNEE's second and third tries go. Wave 8 (ATELIER #5): a curved two-interface lens (a glass ball, a
// magnifier) images the light INVERTED. Behind its focus the real path crosses the lens on the far side of its axis, so
// Newton from the straight seed has to cross the caustic (where the focus Jacobian is singular) and fails: the whole lit
// disc behind a sunlit ball lens came out as a dead black shadow with no focal spot. These aim through the paraxial entry
// height: centre of curvature C from the straight seed's two vertices (v_i = C + R o_i, o_i the outward normals, least
// squares), axis through C toward the light, focal length f = n R / (2 (n - 1)) from C (ball lens EFL), and a receiver at
// axial distance D behind C and lateral offset o is reached by the ray entering at height h = -o f / (D - f).
bool cvLensSeedDir(CvChain seed, float3 x0, float3 xL, bool isDistant, float3 dL, float reach, out float3 dir) {
    dir = dL;
    if (seed.count != 2u || seed.v[0].inst != seed.v[1].inst || seed.v[0].entering == 0u) return false;
    float3 o0 = seed.v[0].g.n;              // faces x0: outward on the entry surface
    float3 o1 = -seed.v[1].g.n;             // faces the interior on the exit surface: outward is its negation
    float3 dO = o1 - o0;
    float dO2 = dot(dO, dO);
    float R = (dO2 > 1e-4) ? (dot(seed.v[1].g.pos - seed.v[0].g.pos, dO) / dO2) : -1.0;
    if (!(R > 1e-4) || !isfinite(R)) return false;
    float3 C = 0.5 * ((seed.v[0].g.pos - o0 * R) + (seed.v[1].g.pos - o1 * R));
    float3 ax = isDistant ? dL : normalize(xL - C);
    float3 rel = x0 - C;
    float3 lat = rel - ax * dot(rel, ax);
    float D = -dot(rel, ax);                 // receiver behind the lens: D > 0
    float n = max(seed.v[0].etaO / max(seed.v[0].etaI, 1e-3), 1.0001);
    float f = n * R / (2.0 * (n - 1.0));
    float denom = D - f;
    float s = (abs(denom) > 1e-3 * R) ? (f / denom) : (sign(denom + 1e-9) * 1e3);
    float3 h = -lat * s;
    float hl = length(h);
    if (hl > 0.92 * R) h *= (0.92 * R) / hl;
    float3 aim = C + h * reach - x0;
    float aimLen = length(aim);
    if (aimLen <= 1e-4) return false;
    dir = aim / aimLen;
    return true;
}

// ===================================================================================== A2. specular manifold sampling
// LUNA-NEXT rank 8: Zeltner, Georgiev & Jakob 2020, "Specular Manifold Sampling for Rendering High-Frequency Caustics
// and Glints", unbiased form. MNEE (A) solves the one chain seeded on the straight shadow ray, so it finds only the
// solution next to that line and nothing when the line misses the glass, while the path tracer culls EVERY receiver
// -> caustic glass -> light path (wavefront.slang WF_MNEE_CULL): the caustics off the straight line (a lens's light
// thrown outside its shadow, the second image of a thick lens, a cylinder's cusp) were lost. SMS sums all of them:
//   1. Seed: pick one of CvParams.smsCasters (by the solid angle it fills from x0), a direction in the cone x0 sees it under (uniform in solid
//      angle, the whole sphere from inside), and trace the specular path along it through caustic glass (the same
//      glass WF_MNEE_CULL walks: cvIsCausticGlassInst), refracting at each interface, until it leaves the glass.
//   2. Newton-solve that chain onto the manifold ending at the light sample (cvChainConverge, the solver A uses).
//   3. A valid solution x_k found with probability p_k is weighed f(x_k) (cvChainWeigh without MNEE's clamps) times an
//      unbiased estimate of 1 / p_k: the number K of fresh seeds (steps 1-2) until x_k comes back (geometric, E[K] =
//      1 / p_k). E[f(x_k) K] summed over what the seed can find = the sum over every solution.
// Bias: only K's cap (CV_SMS_MAX_TRIALS) when a solution's p_k < 1 / cap.
// Mirrors: for the point-like lights (the photon map's: wavefront.slang WF_SM_PHOTON_LIGHT) seeds also aim at the
// mirror spheres and reflect off smooth shadow-casting mirrors, so curved-mirror caustics (a ring's cardioid, light off
// a bent sheet) are solved exactly instead of density-estimated, and the photon map skips those chains (CV_FLAG_SMS).
// Other lights keep mirror chains with the path tracer, which reaches them by BSDF sampling.
// Seeds trace physically (bent at each interface) rather than straight: their chains start on the manifold's own
// family, so Newton converges from more of them (a larger p_k: fewer trials).

bool cvSmsOn() {
    return gCvParams.sms.x > 0u;
}

// A direction from x into the cone toward sphere s (centre, radius), uniform in solid angle; any direction when x is
// inside it.
float3 cvSmsConeDir(float3 x, float4 sph, float2 u) {
    float3 d = sph.xyz - x;
    float dist = length(d);
    float3 ax = float3(0.0, 0.0, 1.0);
    float cosMax = -1.0;
    if (dist > sph.w * 1.0001 && dist > 1e-6) {
        ax = d / dist;
        float sinM = sph.w / dist;
        cosMax = sqrt(max(0.0, 1.0 - sinM * sinM));
    }
    float cosT = lerp(1.0, cosMax, u.x);
    float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    float phi = 6.28318530718 * u.y;
    float3 t, b;
    buildOnb(ax, t, b);
    return normalize(t * (cos(phi) * sinT) + b * (sin(phi) * sinT) + ax * cosT);
}

// The solid angle (over 2 pi) sphere s subtends from x: 1 - cos of its cone's half angle, 2 from inside it.
float cvSmsConeWeight(float3 x, float4 sph) {
    float dist = length(sph.xyz - x);
    if (dist <= sph.w * 1.0001) return 2.0;
    float sinM = sph.w / dist;
    return max(1.0 - sqrt(max(0.0, 1.0 - sinM * sinM)), 1e-7);
}

// The caster a seed aims at: one of the first nc spheres with probability proportional to the solid angle it fills
// from x0 (sum = their total). The near, large casters, where a receiver's caustic solutions mostly are, get most
// seeds; the choice depends on x0 only, so every trial of one light sample draws from the same distribution (the
// estimate stays unbiased).
uint cvSmsPickCaster(float3 x0, uint nc, float sum, float u) {
    float target = u * sum;
    float acc = 0.0;
    for (uint j = 0u; j < nc; ++j) {
        acc += cvSmsConeWeight(x0, gCvParams.smsCasters[j]);
        if (target < acc) return j;
    }
    return nc - 1u;
}

// Two converged chains are the same solution: the same interfaces of the same instances at the same places (within
// a hair of the Newton tolerance, relative to the receiver's distance).
bool cvSmsSameSolution(CvChain a, CvChain b, float3 x0) {
    if (a.count != b.count) return false;
    float tol = max(1e-5, 1e-3 * length(a.v[0].g.pos - x0));
    for (uint i = 0u; i < a.count; ++i) {
        if (a.v[i].inst != b.v[i].inst) return false;
        if (length(a.v[i].g.pos - b.v[i].g.pos) > tol) return false;
    }
    return true;
}

// The chains between x0 and one light sample (dL its direction, tMax its distance): the factor on its radiance, 0 = none.
//   sms: SMS's estimate (A2), covering every receiver -> caustic glass (<= CV_MAX_CHAIN interfaces) -> light path, through
//     the straight line or not, and with allowMirror (a point-like light) the chains with smooth mirror reflections too;
//   else MNEE's (A): the chain on the straight line, or that of a lens that turns the light over (cvLensSeedDir).
// res: the solution's segments for the shadow stage's fog.
// Both are one loop of "seed, solve, weigh": each part (its rays, and in the kernels that run materials for a shadow ray
// their whole program) is laid into the kernel once.
float3 evalSpecularChains(float3 x0, float3 dL, float tMax, float glassRng, bool sms, bool allowMirror, out CvMneeResult res) {
    res = cvMneeResultNone();
    bool isDistant = (tMax > 1e10);
    float3 xL = isDistant ? (x0 + dL * 1e6) : (x0 + dL * tMax);
    // one hero wavelength for the sample (dispersive glass refracts by it; every seed and trial uses the same one)
    float wlNm = -1.0;
    uint rng = pcgHash(asuint(glassRng) ^ 0x5BD1E995u);
    uint nc = 0u;
    float coneSum = 0.0;
    if (sms) {
        uint total = min(gCvParams.sms.x, CV_SMS_MAX_CASTERS);
        uint mirrors = min((gCvParams.sms.w >> 8u) & 0xFFu, total);
        // without mirrors the seeds aim at the glass spheres only (the mirror ones follow them)
        nc = allowMirror ? total : (total - mirrors);
        if (nc == 0u) return float3(0.0);
        for (uint j = 0u; j < nc; ++j) coneSum += cvSmsConeWeight(x0, gCvParams.smsCasters[j]);
        if ((gCvParams.sms.w & CV_SMS_DISPERSIVE) != 0u) wlNm = 425.0 + rand01(rng) * 235.0;
    }
    CvChain kept = (CvChain)0;    // SMS: the solution (the first seed's); MNEE: the straight seed
    uint n = 0u;
    uint most = sms ? CV_SMS_MAX_TRIALS : 3u;
    [loop]
    for (; n < most; ++n) {
        // the seed
        float3 dir = dL;
        float reach = sms ? 1e20 : tMax;
        if (sms) {
            uint j = cvSmsPickCaster(x0, nc, coneSum, rand01(rng));
            float2 u = float2(rand01(rng), rand01(rng));
            dir = cvSmsConeDir(x0, gCvParams.smsCasters[j], u);
        } else if (n > 0u) {
            if (!cvLensSeedDir(kept, x0, xL, isDistant, dL, n == 1u ? 1.0 : 0.6, dir)) return float3(0.0);
            reach = isDistant ? 1e20 : max(length(xL - x0) - 1e-3, 1e-4);
        }
        CvChain ch;
        bool ok = cvSeedWalk(x0, dir, reach, sms, sms && allowMirror, glassRng, wlNm, ch);
        if (!sms) {
            if (n == 0u) {
                if (!ok) return float3(0.0);
                kept = ch;
            } else {
                ok = ok && ch.count == 2u && ch.v[0].inst == kept.v[0].inst && ch.v[1].inst == kept.v[1].inst;
            }
        }
        // solved onto the light
        ok = ok && cvChainConverge(ch, x0, xL, isDistant, dL);
        if (sms && n > 0u) {
            // a fresh seed, until the solution comes back (the one that does counts): n of them, E[n] = 1 / p_k
            if (ok && cvSmsSameSolution(kept, ch, x0)) break;
            continue;
        }
        // and weighed. The spectral weight only where the chain disperses (elsewhere the integrand is flat over the wavelength)
        if (ok) {
            bool disperses = !sms;
            for (uint i = 0u; i < ch.count; ++i) disperses = disperses || cvMaterialDisperses(gMaterials[ch.v[i].matIdx]);
            float3 spectralW = (disperses && wlNm > 0.0) ? mneeSpectralWeight(wlNm) : float3(1.0);
            res = cvChainWeigh(ch, x0, xL, isDistant, dL, spectralW, !sms);
        }
        if (!sms) {
            if (res.valid) return res.weight;
            continue;
        }
        if (!res.valid) return float3(0.0);
        kept = ch;
    }
    if (!sms) return float3(0.0);
    float3 w = res.weight * float(n);
    w = select(isfinite(w) & (w > 0.0), w, float3(0.0));
    res.weight = w;
    res.valid = any(w > 0.0);
    return w;
}

// ===================================================================================== B. caustic photon map

float cvGatherRadius() {
    return max(gCvParams.gather.x, 1e-5);
}

float cvCellSize() {
    return max(gCvParams.gather.y, 2.0 * cvGatherRadius());
}

int3 cvCellOf(float3 p, float cs) {
    return int3(floor(p / cs));
}

uint csCausticPhotonHash(int3 c) {
    uint h = pcgHash(uint(c.x) * 73856093u);
    h = pcgHash(h ^ (uint(c.y) * 19349663u));
    h = pcgHash(h ^ (uint(c.z) * 83492791u));
    return h & gCvParams.counts.z;
}

// SPPM radius after `iteration` completed passes (Hachisuka & Jensen 2009 with a constant photon count per pass):
// r_k^2 = r_0^2 * prod_{i=0..k-1} (i + alpha) / (i + 1), alpha in (0, 1) (0.7 typical). The product is exact up to
// 256 passes and continued with its asymptote (~ k^(alpha - 1)) beyond.
float cvProgressiveRadius(float r0, uint iteration, float alpha) {
    float a = clamp(alpha, 0.05, 1.0);
    uint m = min(iteration, 256u);
    float r2 = r0 * r0;
    for (uint i = 0u; i < m; ++i) r2 *= (float(i) + a) / (float(i) + 1.0);
    if (iteration > m) r2 *= pow(float(iteration) / float(m), a - 1.0);
    return sqrt(r2);
}

void cvDeposit(float3 pos, float3 dir, float3 nrm, float3 power, uint specCount, bool hadReflect) {
    uint idx;
    InterlockedAdd(gCvCounters[CV_CTR_STORED], 1u, idx);
    if (idx >= gCvParams.counts.y) {
        InterlockedAdd(gCvCounters[CV_CTR_DROPPED], 1u);
        return;
    }
    float3 pw = clamp(power, float3(0.0), float3(65000.0));
    CvPhoton ph;
    ph.pos = pos;
    ph.dirOct = cvOctEncode(dir);
    ph.powerRG = (f32tof16(pw.r) & 0xFFFFu) | ((f32tof16(pw.g) & 0xFFFFu) << 16u);
    ph.powerB = (f32tof16(pw.b) & 0xFFFFu) | ((min(specCount, 0x7FFFu) | (hadReflect ? 0x8000u : 0u)) << 16u);
    ph.nrmOct = cvOctEncode(nrm);
    uint slot = csCausticPhotonHash(cvCellOf(pos, cvCellSize()));
    uint prev;
    InterlockedExchange(gCvHeads[slot], idx, prev);
    ph.next = prev;
    gCvPhotons[idx] = ph;
    // Wave 24: grow the stored photons' box (one atomic per axis per wave: the wave's own min / max first)
    uint3 omin = uint3(cvOrderedU(pos.x), cvOrderedU(pos.y), cvOrderedU(pos.z));
    uint3 wmin = uint3(WaveActiveMin(omin.x), WaveActiveMin(omin.y), WaveActiveMin(omin.z));
    uint3 wmax = uint3(WaveActiveMax(omin.x), WaveActiveMax(omin.y), WaveActiveMax(omin.z));
    if (WaveIsFirstLane()) {
        InterlockedMin(gCvCounters[CV_CTR_BOX_MIN + 0u], wmin.x);
        InterlockedMin(gCvCounters[CV_CTR_BOX_MIN + 1u], wmin.y);
        InterlockedMin(gCvCounters[CV_CTR_BOX_MIN + 2u], wmin.z);
        InterlockedMax(gCvCounters[CV_CTR_BOX_MAX + 0u], wmax.x);
        InterlockedMax(gCvCounters[CV_CTR_BOX_MAX + 1u], wmax.y);
        InterlockedMax(gCvCounters[CV_CTR_BOX_MAX + 2u], wmax.z);
    }
}

// Uniform point on a unit disk (concentric, Shirley & Chiu).
float2 cvConcentricDisk(float2 u) {
    float2 o = u * 2.0 - 1.0;
    if (o.x == 0.0 && o.y == 0.0) return float2(0.0);
    float r, th;
    if (abs(o.x) > abs(o.y)) {
        r = o.x;
        th = (PI * 0.25) * (o.y / o.x);
    } else {
        r = o.y;
        th = (PI * 0.5) - (PI * 0.25) * (o.x / o.y);
    }
    return r * float2(cos(th), sin(th));
}

float3 cvCosineHemisphere(float3 n, float2 u) {
    float2 d = cvConcentricDisk(u);
    float z = sqrt(max(0.0, 1.0 - dot(d, d)));
    float3 t, b;
    buildOnb(n, t, b);
    return normalize(t * d.x + b * d.y + n * z);
}

float3 cvUniformCone(float3 axis, float cosMax, float2 u) {
    float cosT = 1.0 - u.x * (1.0 - cosMax);
    float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    float phi = TWO_PI * u.y;
    float3 t, b;
    buildOnb(axis, t, b);
    return normalize(t * (sinT * cos(phi)) + b * (sinT * sin(phi)) + axis * cosT);
}

// Emits one photon from light l. power = Le * cos / (pdfA * pdfW), NOT yet divided by photon count / light pick pdf.
bool cvEmitPhoton(GpuLight l, inout uint rng, out float3 origin, out float3 dir, out float3 power) {
    origin = float3(0.0);
    dir = float3(0.0, 0.0, 1.0);
    power = float3(0.0);
    uint ltype = asuint(l.posType.w);
    float3 Lcol = l.colorArea.rgb;
    float intensity = l.dirIntensity.w;
    bool normalizeArea = (uint(l.extra.z + 0.5) & 1u) != 0u;
    float2 u0 = rand02(rng);
    float2 u1 = rand02(rng);

    if (ltype == LIGHT_RECT || ltype == LIGHT_DISK) {
        float3 ex = l.tangentWidth.xyz;
        float3 ey = l.bitangentHeight.xyz;
        float area;
        if (ltype == LIGHT_RECT) {
            float W = l.tangentWidth.w, H = l.bitangentHeight.w;
            area = max(W * H, 1e-8);
            origin = l.posType.xyz + ex * ((u0.x - 0.5) * W) + ey * ((u0.y - 0.5) * H);
        } else {
            float R = max(l.tangentWidth.w, 1e-4);
            area = PI * R * R;
            float2 d = cvConcentricDisk(u0) * R;
            origin = l.posType.xyz + ex * d.x + ey * d.y;
        }
        float3 lN = normalize(l.dirIntensity.xyz);
        dir = cvCosineHemisphere(lN, u1);
        float rad = normalizeArea ? (intensity / area) : intensity;
        power = Lcol * (rad * PI * area);     // L cos / ((1/A) (cos/pi))
        origin += lN * 1e-4;
        return true;
    }
    if (ltype == LIGHT_SPHERE || ltype == LIGHT_SPOT) {
        float R = max(l.tangentWidth.w, 1e-4);
        float rad = normalizeArea ? (intensity / max(4.0 * PI * R * R, 1e-8)) : intensity;
        float projArea = PI * R * R;           // a sphere of radiance L has intensity L * pi R^2 in every direction
        if (ltype == LIGHT_SPOT) {
            float3 lDir = normalize(l.dirIntensity.xyz);
            float cosOuter = clamp(l.bitangentHeight.w, -1.0, 0.9999);
            float cosInner = l.extra.x;
            dir = cvUniformCone(lDir, cosOuter, u1);
            float spot = smoothstep(cosOuter, max(cosInner, cosOuter + 1e-4), dot(dir, lDir));
            float pdfW = 1.0 / (TWO_PI * (1.0 - cosOuter));
            power = Lcol * (rad * projArea * spot / pdfW);
        } else {
            float z = 1.0 - 2.0 * u1.x;
            float r = sqrt(max(0.0, 1.0 - z * z));
            float phi = TWO_PI * u1.y;
            dir = float3(r * cos(phi), r * sin(phi), z);
            power = Lcol * (rad * projArea * 4.0 * PI);
        }
        origin = l.posType.xyz + dir * (R + 1e-4);
        return true;
    }
    if (ltype == LIGHT_DISTANT) {
        float3 d = normalize(l.dirIntensity.xyz);
        float halfAngle = max(l.extra.w * 0.5, 0.0);
        dir = (halfAngle > 1e-4) ? cvUniformCone(d, cos(halfAngle), u1) : d;
        float3 c = gCvParams.sceneCenterRadius.xyz;
        float R = max(gCvParams.sceneCenterRadius.w, 1e-3);
        float3 t, b;
        buildOnb(d, t, b);
        float2 p = cvConcentricDisk(u0) * R;
        origin = c - d * (R * 1.01) + t * p.x + b * p.y;
        power = Lcol * (intensity * PI * R * R);   // irradiance * disc area
        return true;
    }
    return false;   // triangle / emissive-mesh lights are not photon emitters
}

// The clear and trace dispatches are 2D when they need more than 65,535 groups of 64 (renderer.rs
// caustic_dispatch: x = at most 65,535 groups, y = rows of them), so a photon map of any size is one dispatch.
static const uint CV_DISPATCH_ROW = 65535u * 64u;

[shader("compute")]
[numthreads(64, 1, 1)]
void csCausticPhotonClear(uint3 tid: SV_DispatchThreadID) {
    uint i = tid.x + tid.y * CV_DISPATCH_ROW;
    uint tableSize = gCvParams.counts.z + 1u;
    if (i < tableSize) gCvHeads[i] = CV_EMPTY;
    if (i < CV_CTR_COUNT) gCvCounters[i] = (i >= CV_CTR_BOX_MIN && i < CV_CTR_BOX_MAX) ? 0xFFFFFFFFu : 0u;
}

// One thread = one photon path. Deposits on the first non-specular surface after >= 1 specular event.
[shader("compute")]
[numthreads(64, 1, 1)]
void csCausticPhotonTrace(uint3 tid: SV_DispatchThreadID) {
    uint photonIdx = tid.x + tid.y * CV_DISPATCH_ROW;
    uint photonCount = gCvParams.counts.x;
    if (photonIdx >= photonCount) return;
    uint numLights = gCam.sceneParams.x;
    if (numLights == 0u) return;
    uint flags = gCvParams.control.x;
    uint rng = pcgHash(photonIdx * 0x9E3779B9u + pcgHash(gCvParams.control.y * 0x85EBCA6Bu + 0xC0FFEEu));

    // Light pick.
    uint li;
    float pickPdf;
    float u = rand01(rng);
    uint cdfN = gCvParams.counts.w;
    if ((flags & CV_FLAG_LIGHT_CDF) != 0u && cdfN == numLights && gCvLightCdf[cdfN] > 0.0) {
        uint lo = 0u, hi = cdfN;
        [loop]
        while (lo + 1u < hi) {
            uint mid = (lo + hi) >> 1u;
            if (gCvLightCdf[mid] <= u) lo = mid; else hi = mid;
        }
        li = lo;
        pickPdf = max(gCvLightCdf[li + 1u] - gCvLightCdf[li], 1e-12);
    } else {
        li = min(uint(u * float(numLights)), numLights - 1u);
        pickPdf = 1.0 / float(numLights);
    }
    float3 origin, dir, power;
    if (!cvEmitPhoton(gLights[li], rng, origin, dir, power)) return;
    InterlockedAdd(gCvCounters[CV_CTR_EMITTED], 1u);
    power /= (pickPdf * float(photonCount));

    // Hero wavelength for dispersive glass (one per photon).
    float wlNm = -1.0;
    if ((flags & CV_FLAG_DISPERSION) != 0u) {
        wlNm = 425.0 + rand01(rng) * 235.0;
        power *= mneeSpectralWeight(wlNm);
    }

    CvIorStack stack = cvIorStackEmpty();
    uint specCount = 0u;
    bool hadReflect = false;
    // Wave 8 (ATELIER #4): photons lose what the world fog / grid volumes take on every segment in air, exactly as
    // the shadow rays do (csWfShadow: evalMediaTransmittanceRatio, 200 m); a distant light's first segment is
    // measured back from its first hit toward the light (the shadow ray's own segment), not from the emission disc
    bool firstSeg = true;
    bool media = (gCam.fogParams0.w > 1e-6) || (gCam.fogParams1.z > 0.5);
    bool distantLight = (asuint(gLights[li].posType.w) == LIGHT_DISTANT);
    bool hadThin = false;     // thin-walled transmission: A never seeds through thin walls, so B keeps those
    // LUNA-NEXT rank 8 (CV_FLAG_SMS): a reflection off glass, or a specular vertex SMS does not walk (glass that is
    // not caustic glass, a mirror that casts no shadow): such chains stay the photon map's
    bool offSms = false;
    // (CV_FLAG_MNEE_PARTITION) the chain met smooth glass MNEE's walk (cvSeedWalk) does not take: glass that
    // is not caustic glass (below 0.95 transmission, or on an instance that casts no shadow). Shadow rays pass such
    // glass straight, so MNEE never sums these chains and the photon map keeps them (0.85..0.95 glass's caustics)
    bool offMnee = false;
    uint maxDepth = (gCvParams.control.z > 0u) ? gCvParams.control.z : 8u;
    [loop]
    for (uint depth = 0u; depth < maxDepth; ++depth) {
        HitSurface hit;
        if (!traceClosest(origin, dir, 1e-4, 1e20, hit, RAY_LIGHT)) return;
        float segLen = length(hit.pos - origin);
        uint medMat = cvIorTopMat(stack);
        if (medMat != CV_EMPTY) {
            float3 segSigma = glassSigmaA(gMaterials[medMat]);
            if (any(segSigma > 0.0)) {
                power *= exp(-segSigma * segLen);
                if (!(max(power.r, max(power.g, power.b)) > 0.0)) return;
            }
        } else if (media) {
            float segTr = (firstSeg && distantLight)
                ? evalMediaTransmittanceRatio(hit.pos, -dir, 200.0, rng)
                : evalMediaTransmittanceRatio(origin, dir, min(segLen, 200.0), rng);
            power *= segTr;
            if (!(max(power.r, max(power.g, power.b)) > 0.0)) return;
        }
        firstSeg = false;
        GpuMaterial mat = gMaterials[hit.materialIdx];
        float3 n = hit.shadeNormal;           // faces the incoming photon
        float cosI = saturate(dot(-dir, n));

        if (!hit.isHair && cvIsSmoothDielectric(mat)) {
            // Tested on every smooth-glass hit, index-matched or not: both walks (cvSeedWalk)
            // stop at any glass that is not caustic glass, even where the IORs match.
            if (!cvIsCausticGlassInst(hit.instanceIdx)) {
                offSms = true;
                offMnee = true;
            }
            float matIor = cvMaterialIor(mat, wlNm);
            float etaI, etaO;
            CvIorStack after = stack;
            bool thin = cvIsThinWalled(mat);
            if (thin) {
                etaI = 1.0;
                etaO = matIor;
            } else if (hit.frontFace) {
                etaI = cvIorTop(stack);
                if (!cvIorPush(after, hit.instanceIdx, matIor, hit.materialIdx)) return;
                etaO = matIor;
            } else {
                cvIorPop(after, hit.instanceIdx, matIor, etaI);
                etaO = cvIorTop(after);
            }
            if (abs(etaI - etaO) <= 1e-4) {      // index-matched interface: pass straight through
                stack = after;
                origin = hit.pos + dir * 1e-5;
                continue;
            }
            float F = mneeFresnelDielectric(cosI, etaI, etaO);
            float3 wr = refract(dir, n, etaI / etaO);
            bool tir = dot(wr, wr) < 1e-4;
            if (tir || rand01(rng) < F) {
                dir = normalize(reflect(dir, n));
                origin = offsetRay(hit.pos, hit.geomNormal);
                hadReflect = true;
                offSms = true;
            } else {
                if (thin) {
                    // thin wall: no bending, tinted transmission (enter + leave in one event). Wave 8 (ATELIER #3):
                    // a straight pass through a thin wall is NOT a specular event: the shadow rays already carry
                    // that light (shadowCandidateTransmit's two-face Fresnel transmittance), so a photon that only
                    // went straight through panes is direct light (NEE's job) and is not deposited. Counting it
                    // here as well stored the whole sunlit floor behind a window a second time (2.67 x the sun).
                    power *= glassSurfaceTint(gInstances[hit.instanceIdx], mat);
                    hadThin = true;
                    origin = offsetRay(hit.pos, -hit.geomNormal);
                    continue;
                }
                dir = normalize(wr);
                if (hit.frontFace && !any(glassSigmaA(mat) > 0.0)) power *= glassSurfaceTint(gInstances[hit.instanceIdx], mat);
                stack = after;
                origin = offsetRay(hit.pos, -hit.geomNormal);
            }
            specCount += 1u;
            continue;
        }
        if (!hit.isHair && cvIsSmoothMirror(mat)) {
            if (!cvIsSmsMirrorInst(hit.instanceIdx)) offSms = true;
            power *= cvMirrorReflectance(hit.instanceIdx, mat, cosI);
            dir = normalize(reflect(dir, n));
            origin = offsetRay(hit.pos, hit.geomNormal);
            specCount += 1u;
            hadReflect = true;
            if (max(power.r, max(power.g, power.b)) <= 0.0) return;
            continue;
        }
        // Non-specular surface.
        if (specCount == 0u) return;                       // direct light: NEE's job
        if ((flags & CV_FLAG_MNEE_PARTITION) != 0u && !hadReflect && !hadThin && !offMnee && specCount <= CV_MAX_CHAIN) return;  // A's job
        if ((flags & CV_FLAG_SMS) != 0u && !offSms && !hadThin && specCount <= CV_MAX_CHAIN) return;  // A2's job
        if (stack.count != 0u) return;                     // receivers inside a medium are not supported
        cvDeposit(hit.pos, dir, n, power, specCount, hadReflect);
        return;
    }
}

// Wave 15: photons a gather needs before its estimate counts in full. A density estimate from one or two photons is
// not a caustic, it is a stray photon (a glossy bounce far from any focus) painted as a bright disc of the gather
// radius: k-nearest-neighbour photon mapping's minimum count (Jensen 2001), as a ramp so the fringe of a real caustic
// fades instead of cutting off: 1 photon -> 0, 2 -> 1/3, 3 -> 2/3, >= CV_MIN_GATHER_PHOTONS -> the whole estimate.
static const float CV_MIN_GATHER_PHOTONS = 4.0;

// Caustic irradiance at (pos, n): sum Phi * Epanechnikov kernel, photons arriving at the front side only.
RT_APART
float3 evalCausticPhotonIrradiance(float3 pos, float3 n) {
    float r = cvGatherRadius();
    // Wave 24: a point farther than r from the stored photons' box can find none: skip the 8 cells' hash walk
    // (most camera hits of a caustic scene are far from every caustic). Exact: compared in the ordered-uint space.
    uint3 bmin = uint3(gCvCounters[CV_CTR_BOX_MIN + 0u], gCvCounters[CV_CTR_BOX_MIN + 1u], gCvCounters[CV_CTR_BOX_MIN + 2u]);
    uint3 bmax = uint3(gCvCounters[CV_CTR_BOX_MAX + 0u], gCvCounters[CV_CTR_BOX_MAX + 1u], gCvCounters[CV_CTR_BOX_MAX + 2u]);
    float3 pHi = pos + float3(r);
    float3 pLo = pos - float3(r);
    if (cvOrderedU(pHi.x) < bmin.x || cvOrderedU(pHi.y) < bmin.y || cvOrderedU(pHi.z) < bmin.z
        || cvOrderedU(pLo.x) > bmax.x || cvOrderedU(pLo.y) > bmax.y || cvOrderedU(pLo.z) > bmax.z) {
        return float3(0.0);
    }
    float r2 = r * r;
    float cs = cvCellSize();
    float cosMin = (gCvParams.gather.z > 0.0) ? gCvParams.gather.z : 0.8;
    uint maxVisits = (gCvParams.control.w > 0u) ? gCvParams.control.w : 512u;
    uint capacity = gCvParams.counts.y;
    int3 lo = cvCellOf(pos - float3(r), cs);
    int3 hi = min(cvCellOf(pos + float3(r), cs), lo + int3(1));
    uint visited[8] = { CV_EMPTY, CV_EMPTY, CV_EMPTY, CV_EMPTY, CV_EMPTY, CV_EMPTY, CV_EMPTY, CV_EMPTY };
    uint nVisited = 0u;
    uint visits = 0u;
    float3 sum = float3(0.0);
    float found = 0.0;
    for (int z = lo.z; z <= hi.z; ++z) {
        for (int y = lo.y; y <= hi.y; ++y) {
            for (int x = lo.x; x <= hi.x; ++x) {
                uint slot = csCausticPhotonHash(int3(x, y, z));
                bool seen = false;
                for (uint k = 0u; k < nVisited; ++k) {
                    if (visited[k] == slot) seen = true;
                }
                if (seen) continue;
                visited[nVisited] = slot;
                nVisited += 1u;
                uint idx = gCvHeads[slot];
                [loop]
                while (idx != CV_EMPTY && idx < capacity && visits < maxVisits) {
                    CvPhoton ph = gCvPhotons[idx];
                    idx = ph.next;
                    visits += 1u;
                    float3 d = ph.pos - pos;
                    float dd = dot(d, d);
                    if (dd >= r2) continue;
                    if (abs(dot(d, n)) > 0.25 * r) continue;          // thin disc
                    if (dot(cvOctDecode(ph.nrmOct), n) < cosMin) continue;
                    if (dot(cvOctDecode(ph.dirOct), n) >= 0.0) continue; // must arrive from the front side
                    float3 pw = float3(
                        f16tof32(ph.powerRG & 0xFFFFu),
                        f16tof32(ph.powerRG >> 16u),
                        f16tof32(ph.powerB & 0xFFFFu));
                    sum += pw * (1.0 - dd / r2);
                    found += 1.0;
                }
            }
        }
    }
    float density = saturate((found - 1.0) / (CV_MIN_GATHER_PHOTONS - 1.0));
    return sum * (density * 2.0 / (PI * r2));
}

// Caustic outgoing radiance of a diffuse (Lambert) receiver with the given albedo.
float3 evalCausticPhotonGather(float3 pos, float3 n, float3 diffuseAlbedo) {
    return diffuseAlbedo * INV_PI * evalCausticPhotonIrradiance(pos, n);
}

#endif  // LUNA_CAUSTICS_VCM_SLANG
