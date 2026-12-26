// GPU Shader VM (SVM) evaluator for Cycles / MaterialX node graphs & UDIMs
#pragma once
#include "common.slang"

static const uint SVM_CONST4            = 0u;
static const uint SVM_TEX_COORD         = 1u;
static const uint SVM_MAPPING           = 2u;
static const uint SVM_IMAGE_TEX         = 3u;
static const uint SVM_NOISE_TEX         = 4u;
static const uint SVM_VORONOI_TEX       = 5u;
static const uint SVM_BRICK_TEX         = 6u;
static const uint SVM_WAVE_TEX          = 7u;
static const uint SVM_GRADIENT_TEX      = 8u;
static const uint SVM_CHECKER_TEX       = 9u;
static const uint SVM_WHITE_NOISE       = 10u;
static const uint SVM_RGB_RAMP          = 11u;
static const uint SVM_MATH              = 12u;
static const uint SVM_VECTOR_MATH       = 13u;
static const uint SVM_MAP_RANGE         = 14u;
static const uint SVM_MIX_COLOR         = 15u;
static const uint SVM_HSV               = 16u;
static const uint SVM_COLOR_UNARY       = 17u;
static const uint SVM_SEP_COMB          = 18u;
static const uint SVM_OBJECT_INFO       = 19u;
static const uint SVM_GEOMETRY          = 20u;
static const uint SVM_FRESNEL_LAYER     = 21u;
static const uint SVM_AMBIENT_OCCLUSION = 22u;
static const uint SVM_BLACKBODY         = 23u;
static const uint SVM_NORMAL_MAP        = 24u;
static const uint SVM_SET_BSDF          = 25u;
static const uint SVM_MIX_CLOSURE       = 26u;
static const uint SVM_BUMP_HEIGHT       = 27u;
static const uint SVM_BEVEL             = 28u;
static const uint SVM_ATTRIBUTE         = 29u;
// (30 to 38: svm_more.slang)
static const uint SVM_WRITE_PASS        = 39u;
static const uint SVM_LAYER             = 40u;

#ifndef RT_ENABLE_BEVEL
#define RT_ENABLE_BEVEL 1
#endif

#ifndef SVM_REG_COUNT
#define SVM_REG_COUNT 48u
#endif

float3 svmHash33(float3 p) {
    float3 q = float3(
        dot(p, float3(127.1, 311.7, 74.7)),
        dot(p, float3(269.5, 183.3, 246.1)),
        dot(p, float3(113.5, 271.9, 124.6))
    );
    return frac(sin(q) * 43758.5453123);
}

float svmHash31(float3 p) {
    p = frac(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return frac((p.x + p.y) * p.z);
}

// Bit-exact Cycles 3D Perlin fBM (Jenkins lookup3 hash + Perlin gradient noise, matching rostrum_cycles_noise.glsl)
uint svmRot(uint x, uint k) {
    return (x << k) | (x >> (32u - k));
}

uint svmLookup3Final(uint a, uint b, uint c) {
    c ^= b; c -= svmRot(b, 14u);
    a ^= c; a -= svmRot(c, 11u);
    b ^= a; b -= svmRot(a, 25u);
    c ^= b; c -= svmRot(b, 16u);
    a ^= c; a -= svmRot(c, 4u);
    b ^= a; b -= svmRot(a, 14u);
    c ^= b; c -= svmRot(b, 24u);
    return c;
}

uint svmCyclesHash2(uint kx, uint ky) {
    uint s = 0xdeadbeefu + (2u << 2u) + 13u;
    return svmLookup3Final(s + kx, s + ky, s);
}

uint svmCyclesHash3(uint kx, uint ky, uint kz) {
    uint s = 0xdeadbeefu + (3u << 2u) + 13u;
    return svmLookup3Final(s + kx, s + ky, s + kz);
}

float svmCyclesFade(float t) {
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

float svmCyclesGrad3(uint hash, float x, float y, float z) {
    uint h = hash & 15u;
    float u = (h < 8u) ? x : y;
    float vt = (h == 12u || h == 14u) ? x : z;
    float v = (h < 4u) ? y : vt;
    return (((h & 1u) != 0u) ? -u : u) + (((h & 2u) != 0u) ? -v : v);
}

float svmCyclesPerlin3(float3 p) {
    float3 f = floor(p);
    int3 I = int3(f);
    float3 r = p - f;
    uint X = uint(I.x), Y = uint(I.y), Z = uint(I.z);
    float u = svmCyclesFade(r.x), v = svmCyclesFade(r.y), w = svmCyclesFade(r.z);
    float v0 = svmCyclesGrad3(svmCyclesHash3(X,      Y,      Z     ), r.x,       r.y,       r.z);
    float v1 = svmCyclesGrad3(svmCyclesHash3(X + 1u, Y,      Z     ), r.x - 1.0, r.y,       r.z);
    float v2 = svmCyclesGrad3(svmCyclesHash3(X,      Y + 1u, Z     ), r.x,       r.y - 1.0, r.z);
    float v3 = svmCyclesGrad3(svmCyclesHash3(X + 1u, Y + 1u, Z     ), r.x - 1.0, r.y - 1.0, r.z);
    float v4 = svmCyclesGrad3(svmCyclesHash3(X,      Y,      Z + 1u), r.x,       r.y,       r.z - 1.0);
    float v5 = svmCyclesGrad3(svmCyclesHash3(X + 1u, Y,      Z + 1u), r.x - 1.0, r.y,       r.z - 1.0);
    float v6 = svmCyclesGrad3(svmCyclesHash3(X,      Y + 1u, Z + 1u), r.x,       r.y - 1.0, r.z - 1.0);
    float v7 = svmCyclesGrad3(svmCyclesHash3(X + 1u, Y + 1u, Z + 1u), r.x - 1.0, r.y - 1.0, r.z - 1.0);
    float x1 = 1.0 - u, y1 = 1.0 - v, z1 = 1.0 - w;
    return z1 * (y1 * (v0 * x1 + v1 * u) + v * (v2 * x1 + v3 * u)) +
           w  * (y1 * (v4 * x1 + v5 * u) + v * (v6 * x1 + v7 * u));
}

float svmCyclesSNoise3(float3 p) {
    float3 fix = select(abs(p) >= float3(1000000.0), float3(0.5), float3(0.0));
    p = p - 100000.0 * trunc(p / 100000.0) + fix;
    return 0.9820 * svmCyclesPerlin3(p);
}

float3 svmCyclesOffset3(float seed) {
    uint s = asuint(seed);
    static const float k = 1.0 / 4294967296.0;
    return float3(
        100.0 + float(svmCyclesHash2(s, asuint(0.0))) * k * 100.0,
        100.0 + float(svmCyclesHash2(s, asuint(1.0))) * k * 100.0,
        100.0 + float(svmCyclesHash2(s, asuint(2.0))) * k * 100.0
    );
}

float svmNoise3(float3 p) {
    return saturate(0.5 * svmCyclesSNoise3(p) + 0.5);
}

// Cycles noise_fbm (kernel/svm/fractal_noise.h): `lacunarity` (Cycles 4, default 2) and `normalize` (default on).
// Luna v3 M2 §4: footprint = the ray cone's width in this noise's coordinate units (0 = off). Each octave is weighted
// by rayConeOctaveWeight(footprint, its frequency): octaves finer than the footprint fade to the noise's mean (0)
// instead of aliasing (no sparkle on camera moves), their amplitude still counts in the normalisation so the
// pattern's mean and range stay put, and the loop stops once an octave's weight reaches 0.
float svmFbmRawEx(float3 p, float detail, float roughness, float lacunarity, bool doNormalize, bool lowLod, float footprint = 0.0) {
    float det = lowLod ? clamp(detail, 0.0, 2.0) : clamp(detail, 0.0, 15.0);
    float rgh = max(roughness, 0.0);
    float fscale = 1.0, amp = 1.0, maxamp = 0.0, sum = 0.0;
    int n = int(floor(det));
    bool faded = false;
    for (int i = 0; i <= n; ++i) {
        float ow = faded ? 0.0 : rayConeOctaveWeight(footprint, fscale);
        if (ow > 0.0) {
            sum += svmCyclesSNoise3(fscale * p) * amp * ow;
        } else {
            faded = true;
        }
        maxamp += amp;
        amp *= rgh;
        fscale *= lacunarity;
    }
    float rmd = det - floor(det);
    if (rmd > 1e-5) {
        float owR = faded ? 0.0 : rayConeOctaveWeight(footprint, fscale);
        float sum2 = sum + ((owR > 0.0) ? svmCyclesSNoise3(fscale * p) * amp * owR : 0.0);
        return doNormalize ? lerp(0.5 * sum / max(maxamp, 1e-6) + 0.5, 0.5 * sum2 / max(maxamp + amp, 1e-6) + 0.5, rmd)
                         : lerp(sum, sum2, rmd);
    }
    return doNormalize ? (0.5 * sum / max(maxamp, 1e-6) + 0.5) : sum;
}

float svmFbmRaw(float3 p, float detail, float roughness, bool lowLod = false) {
    return svmFbmRawEx(p, detail, roughness, 2.0, true, lowLod);
}

float svmFbm(float3 p, float detail, float roughness, float distortion, bool lowLod = false) {
    if (!lowLod && abs(distortion) > 1e-5) {
        p += float3(
            svmCyclesSNoise3(p + svmCyclesOffset3(0.0)),
            svmCyclesSNoise3(p + svmCyclesOffset3(1.0)),
            svmCyclesSNoise3(p + svmCyclesOffset3(2.0))
        ) * distortion;
    }
    return svmFbmRaw(p, detail, roughness, lowLod);
}

// Cycles Voronoi hash (util/hash.h hash_pcg3d_i + hash_int3_to_float3, as core's rostrum_cycles_voronoi.glsl): SIGNED
// int arithmetic, so `>> 16` is an arithmetic shift. The old uint3 port shifted logically and put about half the
// cells' feature points somewhere other than Cycles / Storm put them.
float3 svmCyclesVoronoiHash3(int3 v) {
    v = v * 1664525 + 1013904223;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> 16);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return float3(v & int3(0x7FFFFFFF)) * (1.0 / 2147483647.0);
}

// Cycles voronoi_distance: metric 0 = Euclidean, 1 = Manhattan, 2 = Chebychev, 3 = Minkowski (exponent).
float svmVoronoiDistance(float3 a, float3 b, uint metric, float exponent) {
    float3 d = abs(a - b);
    if (metric == 1u) return d.x + d.y + d.z;
    if (metric == 2u) return max(d.x, max(d.y, d.z));
    if (metric == 3u) {
        float e = max(exponent, 1e-4);
        return pow(pow(d.x, e) + pow(d.y, e) + pow(d.z, e), 1.0 / e);
    }
    return length(a - b);
}

// Cycles' Voronoi Texture, 3D, one octave (kernel/svm/voronoi.h): voronoi_f1, voronoi_smooth_f1, voronoi_f2,
// voronoi_distance_to_edge. `feature` low 4 bits: 0 = F1, 1 = Smooth F1, 2 = Distance to Edge, 3 = F2,
// 4 = N-Sphere Radius (drawn as F1). Smoothness and randomness are the node's raw inputs; the node clamps them
// (smoothness / 2 into [0, 0.5], randomness into [0, 1]) as svm_node_tex_voronoi does.
void svmVoronoi3(float3 p, float scale, float smoothness, float randomness, uint feature, uint metric, float exponent,
                 out float outDist, out float3 outCol, out float3 outPos) {
    float3 coord = p * scale;
    float3 cellf = floor(coord);
    float3 local = coord - cellf;
    int3 cell = int3(cellf);
    float rnd = clamp(randomness, 0.0, 1.0);
    uint kind = feature & 15u;
    outCol = float3(0.0);
    outPos = float3(0.0);

    if (kind == 1u) {
        float sm = clamp(smoothness * 0.5, 0.0, 0.5);
        float smc = max(sm, 1.175494e-38);
        float smoothD = 0.0;
        float3 smoothC = float3(0.0);
        float3 smoothP = float3(0.0);
        float h = -1.0;
        for (int k = -2; k <= 2; ++k) {
            for (int j = -2; j <= 2; ++j) {
                for (int i = -2; i <= 2; ++i) {
                    int3 o = int3(i, j, k);
                    float3 hc = svmCyclesVoronoiHash3(cell + o);
                    float3 pt = float3(o) + hc * rnd;
                    float d = svmVoronoiDistance(pt, local, metric, exponent);
                    h = (h == -1.0) ? 1.0 : smoothstep(0.0, 1.0, 0.5 + 0.5 * (smoothD - d) / smc);
                    float corr = sm * h * (1.0 - h);
                    smoothD = lerp(smoothD, d, h) - corr;
                    corr /= 1.0 + 3.0 * sm;
                    smoothC = lerp(smoothC, hc, h) - corr;
                    smoothP = lerp(smoothP, pt, h) - corr;
                }
            }
        }
        outDist = smoothD;
        outCol = smoothC;
        outPos = (scale != 0.0) ? (smoothP + cellf) / scale : (smoothP + cellf);
        return;
    }

    if (kind == 2u) {
        float3 toClosest = float3(0.0);
        float minD = 3.402823e38;
        for (int k = -1; k <= 1; ++k) {
            for (int j = -1; j <= 1; ++j) {
                for (int i = -1; i <= 1; ++i) {
                    int3 o = int3(i, j, k);
                    float3 toPt = float3(o) + svmCyclesVoronoiHash3(cell + o) * rnd - local;
                    float d = dot(toPt, toPt);
                    if (d < minD) {
                        minD = d;
                        toClosest = toPt;
                    }
                }
            }
        }
        minD = 3.402823e38;
        for (int k = -1; k <= 1; ++k) {
            for (int j = -1; j <= 1; ++j) {
                for (int i = -1; i <= 1; ++i) {
                    int3 o = int3(i, j, k);
                    float3 toPt = float3(o) + svmCyclesVoronoiHash3(cell + o) * rnd - local;
                    float3 perp = toPt - toClosest;
                    if (dot(perp, perp) > 0.0001) {
                        float de = dot((toClosest + toPt) * 0.5, normalize(perp));
                        minD = min(minD, de);
                    }
                }
            }
        }
        outDist = minD;
        return;
    }

    float d1 = 3.402823e38;
    float d2 = 3.402823e38;
    int3 off1 = int3(0);
    int3 off2 = int3(0);
    float3 pos1 = float3(0.0);
    float3 pos2 = float3(0.0);
    for (int k = -1; k <= 1; ++k) {
        for (int j = -1; j <= 1; ++j) {
            for (int i = -1; i <= 1; ++i) {
                int3 o = int3(i, j, k);
                float3 pt = float3(o) + svmCyclesVoronoiHash3(cell + o) * rnd;
                float d = svmVoronoiDistance(pt, local, metric, exponent);
                if (d < d1) {
                    d2 = d1;
                    off2 = off1;
                    pos2 = pos1;
                    d1 = d;
                    off1 = o;
                    pos1 = pt;
                } else if (d < d2) {
                    d2 = d;
                    off2 = o;
                    pos2 = pt;
                }
            }
        }
    }
    bool second = (kind == 3u);
    outDist = second ? d2 : d1;
    outCol = svmCyclesVoronoiHash3(cell + (second ? off2 : off1));
    // Cycles' Position output is in the node's input space: (cell + point) / scale
    float3 tp = (second ? pos2 : pos1) + cellf;
    outPos = (scale != 0.0) ? tp / scale : tp;
}

float3 svmRgbToHsv(float3 c) {
    float cmax = max(c.r, max(c.g, c.b));
    float cmin = min(c.r, min(c.g, c.b));
    float d = cmax - cmin;
    float h = 0.0;
    if (d > 1e-6) {
        if (cmax == c.r) h = fmod((c.g - c.b) / d + 6.0, 6.0);
        else if (cmax == c.g) h = (c.b - c.r) / d + 2.0;
        else h = (c.r - c.g) / d + 4.0;
        h /= 6.0;
    }
    float s = (cmax > 1e-6) ? (d / cmax) : 0.0;
    return float3(h, s, cmax);
}

float3 svmHsvToRgb(float3 hsv) {
    float h = frac(hsv.x) * 6.0;
    float s = clamp(hsv.y, 0.0, 2.0);
    float v = max(hsv.z, 0.0);
    float i = floor(h);
    float f = h - i;
    float p = v * (1.0 - s);
    float q = v * (1.0 - s * f);
    float t = v * (1.0 - s * (1.0 - f));
    int ii = int(i) % 6;
    if (ii == 0) return float3(v, t, p);
    if (ii == 1) return float3(q, v, p);
    if (ii == 2) return float3(p, v, t);
    if (ii == 3) return float3(p, q, v);
    if (ii == 4) return float3(t, p, v);
    return float3(v, p, q);
}

// Cycles svm_node_blackbody: Rec.709 blackbody colour normalised to luminance 1, clamped >= 0, into the working
// space (Wave 16: was Tanner Helland's sRGB fit ^2.2, un-normalised, so 1500 K read ~3x too dim and off-hue).
float3 svmBlackbody(float kelvin) {
    return blackbodyChromaRec709(kelvin);
}

float3 svmRotateEuler(float3 v, float3 euler) {
    float sx = sin(euler.x), cx = cos(euler.x);
    float sy = sin(euler.y), cy = cos(euler.y);
    float sz = sin(euler.z), cz = cos(euler.z);
    v = float3(v.x, v.y * cx - v.z * sx, v.y * sx + v.z * cx);
    v = float3(v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy);
    return float3(v.x * cz - v.y * sz, v.x * sz + v.y * cz, v.z);
}

#include "svm_more.slang"

// The share of light a smooth dielectric sends back, `eta` the index beyond the surface over the one before it.
float svmFresnel(float cosI, float eta) {
    float g = eta * eta - 1.0 + cosI * cosI;
    if (g <= 0.0) return 1.0;  // all of it
    g = sqrt(g);
    float a = (g - cosI) / (g + cosI);
    float b = (cosI * (g + cosI) - 1.0) / (cosI * (g - cosI) + 1.0);
    return 0.5 * a * a * (1.0 + b * b);
}

float svmWave(float3 p, uint mode, float scale, float distortion, float detail, float detailScale, float detailRoughness, float phase) {
    uint waveType = mode & 3u;
    uint axis = (mode >> 2u) & 3u;
    uint profile = (mode >> 4u) & 3u;
    // Match Blender Cycles node_tex_wave.h exactly
    float3 q = (p * scale + 1e-6) * 0.999999;
    float n = 0.0;
    if (waveType == 0u) {
        if (axis == 0u) n = q.x * 20.0;
        else if (axis == 1u) n = q.y * 20.0;
        else if (axis == 2u) n = q.z * 20.0;
        else n = (q.x + q.y + q.z) * 10.0;
    } else {
        float3 d = (axis == 0u) ? float3(0.0, q.y, q.z) : (axis == 1u) ? float3(q.x, 0.0, q.z) : (axis == 2u) ? float3(q.x, q.y, 0.0) : q;
        n = length(d) * 20.0;
    }
    n += phase;
    if (abs(distortion) > 1e-5) {
        // ray-cone octave fade (gRcFootprint world width -> wave detail-noise units)
        n += distortion * (svmFbmRawEx(q * detailScale, detail, detailRoughness, 2.0, true, false, gRcFootprint * abs(scale * detailScale)) * 2.0 - 1.0);
    }
    if (profile == 1u) return frac(n / TWO_PI);
    if (profile == 2u) return abs(2.0 * frac(n / TWO_PI) - 1.0);
    return 0.5 + 0.5 * sin(n - PI * 0.5);
}

// ---- a groom's strand data (core stage_items.cpp strand_info), worked out where it is read ----
// A groom that carries `rostrumStrandSeed` has no arrays of it: its strands say how long, how thick and where they are, its
// seed gives each strand its random number. Names as FNV-1a-64, low word first.
static const uint2 STRAND_SEED = uint2(0x8847A726u, 0xCDF682F7u);
static const uint2 STRAND_ALONG = uint2(0xEA1BA250u, 0x3CCA96F3u);
static const uint2 STRAND_RANDOM = uint2(0xE8B75724u, 0xBF6FF11Eu);
static const uint2 STRAND_ROOT = uint2(0x5F88053Fu, 0x22DF5FA3u);
static const uint2 STRAND_LENGTH = uint2(0x469B882Bu, 0x48D5AE03u);
static const uint2 STRAND_WIDTH = uint2(0xA5487F15u, 0xE3B87997u);
static const uint STRAND_MOST = 64u;  // the points of the longest strand without arrays (stage_items.cpp kFewPoints)

// h * 1099511628211 (FNV's prime, 2^40 + 435), 64 bits as (low, high)
uint2 strandFnv(uint2 h) {
    uint a = (h.x & 0xFFFFu) * 435u;
    uint b = (h.x >> 16u) * 435u + (a >> 16u);
    return uint2((b << 16u) | (a & 0xFFFFu), h.y * 435u + (b >> 16u) + (h.x << 8u));
}

// Segment i's length from control point to control point, between its two ends.
float strandChord(uint base, uint i) {
    GpuCurveSegment s = cvLoad(gCvSegments, base, i);
    uint basis = cvSegBasis(s);
    if (basis == CV_BASIS_LINEAR) return distance(s.p[0].xyz, s.p[1].xyz);
    if (basis != CV_BASIS_BEZIER) return distance(s.p[1].xyz, s.p[2].xyz);
    return distance(s.p[0].xyz, s.p[1].xyz) + distance(s.p[1].xyz, s.p[2].xyz) + distance(s.p[2].xyz, s.p[3].xyz);
}

bool strandAttribute(HitSurface hit, uint hashLo, uint hashHi, out float4 val, out uint comps) {
    val = float4(0.0, 0.0, 0.0, 1.0);
    comps = 0u;
    if (!hit.isHair) return false;
    uint2 name = uint2(hashLo, hashHi);
    bool random = all(name == STRAND_RANDOM), root = all(name == STRAND_ROOT), width = all(name == STRAND_WIDTH);
    bool along = all(name == STRAND_ALONG), len = all(name == STRAND_LENGTH);
    if (!(random || root || width || along || len)) return false;
    float4 seed;
    uint four;
    if (!sampleMeshAttribute(hit, STRAND_SEED.x, STRAND_SEED.y, seed, four)) return false;
    comps = root ? 3u : 1u;
    float v = 0.0;
    if (random) {
        uint4 s = uint4(seed + 0.5);  // 16 bits each, the lowest first
        uint2 h = uint2(s.x | (s.y << 16u), s.z | (s.w << 16u));
        for (uint b = 0u; b < 8u; ++b) {
            h.x ^= b < 4u ? (hit.strand >> (8u * b)) & 0xFFu : 0u;
            h = strandFnv(h);
        }
        h.x ^= h.y >> 1u;
        v = float(h.y) * (1.0 / 4294967296.0) + float(h.x >> 11u) * (1.0 / 9007199254740992.0);
    } else {
        uint base = instCurveBase(gInstances[hit.instanceIdx]);
        if (width) {
            GpuCurveSegment s = cvLoad(gCvSegments, base, hit.strandSeg);
            uint basis = cvSegBasis(s);
            bool window = basis == CV_BASIS_BSPLINE || basis == CV_BASIS_CATMULL_ROM;
            float2 ends = window ? float2(s.p[1].w, s.p[2].w) : float2(s.p[0].w, s.p[3].w);
            v = 2.0 * lerp(ends.x, ends.y, saturate(hit.strandU));
        } else {
            uint first = hit.strandSeg;
            for (uint k = 0u; k < STRAND_MOST && first > 0u; ++k) {
                if ((cvLoadBasisStrand(gCvSegments, base, first - 1u) >> 2u) != hit.strand) break;
                --first;
            }
            if (root) {
                GpuCurveSegment s = cvLoad(gCvSegments, base, first);
                uint basis = cvSegBasis(s);
                bool window = basis == CV_BASIS_BSPLINE || basis == CV_BASIS_CATMULL_ROM;
                val = float4(window ? s.p[1].xyz : s.p[0].xyz, 1.0);
                return true;
            }
            uint end = min(cvSegments(gCvSegments, base), first + STRAND_MOST);
            float before = 0.0, whole = 0.0;
            for (uint i = first; i < end; ++i) {
                if ((cvLoadBasisStrand(gCvSegments, base, i) >> 2u) != hit.strand) break;
                float c = strandChord(base, i);
                before += i < hit.strandSeg ? c : (i == hit.strandSeg ? c * saturate(hit.strandU) : 0.0);
                whole += c;
            }
            v = len ? whole : (whole > 0.0 ? before / whole : 0.0);
        }
    }
    val = float4(v, v, v, 1.0);
    return true;
}

float4 svmSampleImage(float2 uv, uint subOp, uint dataOff, HitSurface hit) {
    uint texId = dataOff;
    float2 sampUv = uv;
    if ((subOp & 1u) != 0u) {
        // UDIM tile table at gSvmData[dataOff] (common.slang udimTableLookup: engine/src/udim.rs's layout)
        texId = udimTableLookup(dataOff, uv, sampUv);
    }
    if (texId == TEX_NONE) return float4(0.8, 0.0, 0.8, 1.0);
    // Luna v3 M2 / rank 11: the hit's ray-cone footprint (sampleHitTex: anisotropic SampleGrad; mip 0 without a
    // cone). The gradients follow the mesh UV map; a mapping node that rescales the UVs would scale them by its
    // scale, which this keeps (a sharper or blurrier footprint, never aliasing worse than mip 0 did).
    return sampleHitTex(hit, texId, sampUv);
}

// Luna v3 M3 §3 Step A (fused bump tap 0): when gSvmExportReg names a register (< SVM_REG_COUNT), svmRunGraph leaves
// that register's .x in gSvmExportVal when its program ends (the surface program: the bump height at the unshifted
// point, renderPass / material.cpp fusedBumpHeightReg). 0xFFFFFFFF = off.
static uint gSvmExportReg = 0xFFFFFFFFu;
static float gSvmExportVal = 0.0;
// OpenPBR geometry_coat_tangent (SET_BSDF slot 20, material.cpp kSlots "coat_tangent"): the coat's tangent the
// surface program computed (world space), (0, 0, 0) = none authored (the coat follows the surface tangent). Reset by
// evaluateMaterial before the surface program runs.
static float3 gSvmCoatTangent = float3(0.0, 0.0, 0.0);
// Blender's AOV Output (SVM_WRITE_PASS): the pixel whose passes this hit writes (none: 0xFFFFFFFF) and its sample's sign
static uint gSvmPassPx = 0xFFFFFFFFu;
static float gSvmPassSign = 1.0;
// A surface of several (Mix / Add Shader: SVM_LAYER names each one's material and how much of the surface it is). One is
// drawn by its share with the random number gSvmLayerU, or the gSvmLayerWant-th is told (0xFFFFFFFF: draw). Where all of
// them are evaluated (SVM_LAYER_LIST), one run writes the first SVM_LAYERS_KEPT down (0xFFFFFFFE).
#if !defined(WF_STAGE) || (defined(WF_SHADOW_CUT) && WF_SHADOW_CUT)
#define SVM_LAYER_LIST 1
static const uint SVM_LAYERS_KEPT = 8u;
static uint gSvmLayerMats[8];
static float gSvmLayerShares[8];
#else
#define SVM_LAYER_LIST 0
#endif
static uint gSvmLayerWant = 0xFFFFFFFFu;
static uint gSvmLayerAt = 0u;
static float gSvmLayerU = 0.0;
static float gSvmLayerSum = 0.0;
static uint gSvmLayerMat = 0xFFFFFFFFu;
#if SVM_MORE
// The Principled's inputs few graphs feed (SET_BSDF slots 24 to 27), w or y 1 where one does: Specular Tint, Anisotropic
// Rotation (turns), Thin Film Thickness (nm) and Coat Normal (world space). Reset with the coat's tangent.
static float4 gSvmSpecTint = float4(0.0, 0.0, 0.0, 0.0);
static float2 gSvmAnisoTurn = float2(0.0, 0.0);
static float2 gSvmThinFilm = float2(0.0, 0.0);
static float2 gSvmHairRadial = float2(0.0, 0.0);   // a fibre's roughness about its axis
static float4 gSvmCoatNormal = float4(0.0, 0.0, 0.0, 0.0);
#endif
#if SVM_RARE
// Blender's Ray Portal BSDF (SET_BSDF slots 21 to 23): where a ray that meets the surface goes on from and which way (world
// space; w 0 = as it came), and its colour with its share of the surface in w. Reset with the coat's tangent.
static float4 gSvmPortalPos = float4(0.0, 0.0, 0.0, 0.0);
static float4 gSvmPortalDir = float4(0.0, 0.0, 0.0, 0.0);
static float4 gSvmPortal = float4(0.0, 0.0, 0.0, 0.0);

// The ray that goes on through the portal: from beside the surface where the place is the point hit (as Cycles, 1e-9 m2).
void svmPortalRay(HitSurface hit, float3 rayDir, out float3 origin, out float3 dir) {
    dir = gSvmPortalDir.w > 0.0 ? gSvmPortalDir.xyz : rayDir;
    float3 to = gSvmPortalPos.xyz - hit.pos;
    origin = (gSvmPortalPos.w > 0.0 && dot(to, to) > 1e-9)
        ? gSvmPortalPos.xyz : offsetRay(hit.pos, dot(dir, hit.geomNormal) >= 0.0 ? hit.geomNormal : -hit.geomNormal);
}
#endif

// Runs a program of SVM bytecode at a hit. The shadow kernels that run materials (WF_SHADOW_CUT, Luna Raster's
// LUNA_SHADOW_CUT) keep it one function that is called: it is most of such a kernel, and was in it dozens of times over.
#if (defined(WF_SHADOW_CUT) && WF_SHADOW_CUT) || (defined(LUNA_SHADOW_CUT) && LUNA_SHADOW_CUT)
[noinline]
#endif
float4 svmRunGraph(
    HitSurface hit,
    float3 worldRayDir,
    uint startIdx,
    uint count,
    bool interactive,
    inout float3 baseColor,
    inout float roughness,
    inout float metallic,
    inout float ior,
    inout float specLevel,
    inout float3 emitColor,
    inout float emitStrength,
    inout float coatWeight,
    inout float coatRough,
    inout float coatIor,
    inout float3 coatTint,
    inout float transmission,
    inout float sheenWeight,
    inout float sheenRough,
    inout float3 sheenTint,
    inout float opacity,
    inout float alphaThresh,
    inout float3 normal,
    inout float subsurfWeight,
    inout float3 subsurfColor,
    inout float aniso,
    bool applyBsdfWrites,
    bool lowLod = false,
    uint sampleSalt = 0u
) {
    float4 reg[SVM_REG_COUNT];
    [unroll]
    for (uint r = 0u; r < SVM_REG_COUNT; ++r) reg[r] = float4(0.0);

    float4 lastOut = float4(0.0);
    uint endIdx = startIdx + count;
    for (uint pc = startIdx; pc < endIdx; ++pc) {
        SvmNode ins = gSvmNodes[pc];
        uint opcode = ins.op.x;
        uint dst0 = ins.op.y & 0xFFu;
        uint dst1 = (ins.op.y >> 8u) & 0xFFu;
        uint r0 = (ins.op.z) & 0xFFu;
        uint r1 = (ins.op.z >> 8u) & 0xFFu;
        uint r2 = (ins.op.z >> 16u) & 0xFFu;
        uint r3 = (ins.op.z >> 24u) & 0xFFu;
        uint subOp = ins.op.y >> 16u;
        uint dataOff = ins.op.w;

        float4 res0 = float4(0.0);
        float4 res1 = float4(0.0);

        switch (opcode) {
            case SVM_CONST4: {
                res0 = ins.p0;
                break;
            }
            case SVM_TEX_COORD: {
                if (subOp == 0u) res0 = float4(hit.uv, 0.0, 1.0);
                else if (subOp == 1u) res0 = float4(hit.localPos, 1.0);
                else if (subOp == 2u) res0 = float4(hit.localPos * 0.5 + 0.5, 1.0);
                else if (subOp == 3u) res0 = float4(svmNormalToObject(gInstances[hit.instanceIdx], hit.shadeNormal), 0.0);
                else if (subOp == 4u) res0 = float4(hit.pos, 1.0);
                else if (subOp == 5u) res0 = float4(-worldRayDir, 0.0);
                else if (subOp == 7u) res0 = float4(hit.uv1, 0.0, 1.0);
                else res0 = float4(hit.tangent, 0.0);
                break;
            }
            case SVM_MAPPING: {
                float3 v = (r0 < SVM_REG_COUNT) ? reg[r0].xyz : ins.p0.xyz;
                float4 d0 = gSvmData[dataOff];
                float4 d1 = gSvmData[dataOff + 1u];
                float4 d2 = gSvmData[dataOff + 2u];
                if (r1 < SVM_REG_COUNT) d0.xyz = reg[r1].xyz;  // move, turn, scale wired to something that varies
                if (r2 < SVM_REG_COUNT) d1.xyz = reg[r2].xyz;
                if (r3 < SVM_REG_COUNT) d2.xyz = reg[r3].xyz;
                uint vtype = uint(round(d0.w));
                if (vtype == 1u) {
                    // Texture inverse mapping: invScale * rotateInv(v - loc)
                    v = svmSafeDiv3(svmRotateEulerBack(v - d0.xyz, d1.xyz), d2.xyz);
                } else if (vtype == 2u) {
                    v = svmRotateEuler(v * d2.xyz, d1.xyz);
                } else if (vtype == 3u) {
                    v = svmSafeNormalize(svmRotateEuler(svmSafeDiv3(v, d2.xyz), d1.xyz));
                } else {
                    v = svmRotateEuler(v * d2.xyz, d1.xyz) + d0.xyz;
                }
                res0 = float4(v, 1.0);
                break;
            }
            case SVM_IMAGE_TEX: {
                float2 uv = (r0 < SVM_REG_COUNT) ? reg[r0].xy : hit.uv;
                float4 c = svmSampleImage(uv, subOp, dataOff, hit);
                res0 = float4(c.rgb, 1.0);
                res1 = float4(c.a, c.a, c.a, c.a);
                break;
            }
            case SVM_NOISE_TEX: {
                float3 p = (r0 < SVM_REG_COUNT) ? reg[r0].xyz : hit.pos;
                float scale = (r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p0.x;
                float det = (r2 < SVM_REG_COUNT) ? reg[r2].x : ins.p0.y;
                float rgh = (r3 < SVM_REG_COUNT) ? reg[r3].x : ins.p0.z;
                float dist = ins.p0.w;
                // p1: x = lacunarity, y = normalize, z = 1 when the compiler wrote them (older programs: 2, on)
                bool authored = ins.p1.z > 0.5;
                float lac = authored ? ins.p1.x : 2.0;
                bool nrm = authored ? (ins.p1.y > 0.5) : true;
                if (subOp == 1u) {  // a distortion or lacunarity that varies: r1 = scale, detail, roughness; r2 = those two
                    float3 first = reg[r1].xyz;
                    float2 then = reg[r2].xy;
                    scale = first.x; det = first.y; rgh = first.z;
                    dist = then.x; lac = then.y;
                }
                float3 sp = p * scale;
                if (!lowLod && abs(dist) > 1e-5) {
                    sp += float3(
                        svmCyclesSNoise3(sp + svmCyclesOffset3(0.0)),
                        svmCyclesSNoise3(sp + svmCyclesOffset3(1.0)),
                        svmCyclesSNoise3(sp + svmCyclesOffset3(2.0))
                    ) * dist;
                }
                // ray-cone footprint in noise units (the cone's world width x the node's scale)
                float nFoot = gRcFootprint * abs(scale);
                float fac = svmFbmRawEx(sp, det, rgh, lac, nrm, lowLod, nFoot);
                res0 = float4(fac, fac, fac, 1.0);
                if (dst1 < SVM_REG_COUNT) {
                    float3 col = float3(
                        fac,
                        svmFbmRawEx(sp + svmCyclesOffset3(3.0), det, rgh, lac, nrm, lowLod, nFoot),
                        svmFbmRawEx(sp + svmCyclesOffset3(4.0), det, rgh, lac, nrm, lowLod, nFoot)
                    );
                    res1 = float4(col, 1.0);
                } else {
                    res1 = res0;
                }
                break;
            }
            case SVM_VORONOI_TEX: {
                float3 p = (r0 < SVM_REG_COUNT) ? reg[r0].xyz : hit.pos;
                float scale = (r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p0.x;
                float sm = (r2 < SVM_REG_COUNT) ? reg[r2].x : ins.p0.y;
                float rnd = (r3 < SVM_REG_COUNT) ? reg[r3].x : ins.p0.z;
                float d;
                float3 vc;
                float3 vp;
                // p0.w = metric (0 Euclidean, 1 Manhattan, 2 Chebychev, 3 Minkowski), p1.x = Minkowski exponent
                svmVoronoi3(p, scale, sm, rnd, subOp, uint(round(ins.p0.w)), ins.p1.x, d, vc, vp);
                res0 = float4(d, d, d, 1.0);
                res1 = ((subOp & 16u) != 0u) ? float4(vp, 1.0) : float4(vc, 1.0);
                break;
            }
            case SVM_BRICK_TEX: {
                float2 uv;
                if (r0 < SVM_REG_COUNT) {
                    uv = reg[r0].xy;
                } else {
                    float3 aN = abs(hit.geomNormal);
                    if (aN.y > aN.x && aN.y > aN.z) uv = hit.pos.xz;
                    else if (aN.x > aN.z) uv = hit.pos.zy;
                    else uv = hit.pos.xy;
                }
                float3 c1 = (r1 < SVM_REG_COUNT) ? reg[r1].rgb : ins.p0.rgb;
                float3 c2 = (r2 < SVM_REG_COUNT) ? reg[r2].rgb : ins.p1.rgb;
                float4 d0 = gSvmData[dataOff];
                float4 d1 = gSvmData[dataOff + 1u];
                float4 d2 = gSvmData[dataOff + 2u];
                float2 perMetre = gSvmData[dataOff + 3u].xy;  // how far x and y move over a metre of wall (0: not known)
                float3 mortarCol = d0.rgb;
                float sc = max(d1.x, 0.05);
                float mSize = max(d1.y, 0.0);
                float brickW = max(d1.z, 0.05);
                float rowH = max(d1.w, 0.05);
                float offset = d2.x;
                float bias = clamp(d2.y, -1.0, 1.0);
                if (r3 < SVM_REG_COUNT) {  // a scale or mortar size that varies
                    sc = max(reg[r3].x, 0.05);
                    mSize = max(reg[r3].y, 0.0);
                }
                float2 q = uv * sc;
                float row = floor(q.y / rowH);
                float xShift = (fmod(abs(row), max(d2.w, 2.0)) >= 1.0) ? (offset * brickW) : 0.0;
                float colIdx = floor((q.x + xShift) / brickW);
                float fy = frac(q.y / rowH);
                float fx = frac((q.x + xShift) / brickW);
                float my = mSize / rowH;
                float mx = mSize / brickW;
                bool isMortar = (fx < mx || fx > 1.0 - mx || fy < my || fy > 1.0 - my);
                float h = clamp(svmHash31(float3(colIdx, row, 17.3)) + bias * 0.5, 0.0, 1.0);
                float mFac = isMortar ? 1.0 : 0.0;
                // The mortar's share of the pixel (the ray cone's width), not a hard line hit or missed; courses and
                // bricks fade to the wall's mean before they are finer than the cone (rayConeOctaveWeight, as the noise's
                // octaves). It acts where few samples or a wide cone read the wall: a first pass, a wall seen after a rough
                // bounce. A final's camera cone is 1 / sqrt(samples) of a pixel (tex_cone_pixel_scale): its samples average.
                float2 foot = gRcFootprint * sc * perMetre;
                if (foot.x > 0.0 && foot.y > 0.0) {
                    float wy = rayConeOctaveWeight(foot.y, 1.0 / rowH);
                    float wx = rayConeOctaveWeight(foot.x, 1.0 / brickW);
                    if (offset != 0.0) wx = min(wx, wy);  // rows moved along: no upright line runs through them
                    float openX = lerp(max(1.0 - 2.0 * mx, 0.0), rayConeOpenShare(fx * brickW, brickW, mSize, foot.x), wx);
                    float openY = lerp(max(1.0 - 2.0 * my, 0.0), rayConeOpenShare(fy * rowH, rowH, mSize, foot.y), wy);
                    mFac = 1.0 - openX * openY;
                    h = lerp(saturate(0.5 + bias * 0.5), h, min(wx, wy));
                }
                float3 bc = lerp(lerp(c1, c2, h), mortarCol, mFac);
                res0 = float4(bc, 1.0);
                res1 = float4(mFac, mFac, mFac, 1.0);
                break;
            }
            case SVM_WAVE_TEX: {
                float3 p = (r0 < SVM_REG_COUNT) ? reg[r0].xyz : hit.pos;
                float scale = (r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p0.x;
                float dist = (r2 < SVM_REG_COUNT) ? reg[r2].x : ins.p0.y;
                float det = ins.p0.z;
                float ph = (r3 < SVM_REG_COUNT) ? reg[r3].x : ins.p0.w;
                float detScale = ins.p1.x;
                float detRough = ins.p1.y;
                if ((subOp & 64u) != 0u) {  // a detail that varies: r1 = scale, distortion, phase; r2 = the detail's three
                    float3 first = reg[r1].xyz, then = reg[r2].xyz;
                    scale = first.x; dist = first.y; ph = first.z;
                    det = then.x; detScale = then.y; detRough = then.z;
                }
                if (lowLod) det = min(det, 1.0);
                float w = svmWave(p, subOp & 63u, scale, dist, det, detScale, detRough, ph);
                res0 = float4(w, w, w, 1.0);
                break;
            }
            case SVM_GRADIENT_TEX: {
                float3 p = (r0 < SVM_REG_COUNT) ? reg[r0].xyz : hit.pos;
                float f = 0.0;
                if (subOp == 0u) f = saturate(p.x);
                else if (subOp == 1u) { float r = saturate(p.x); f = r * r; }
                else if (subOp == 2u) { float r = saturate(p.x); f = r * r * (3.0 - 2.0 * r); }
                else if (subOp == 3u) f = saturate(0.5 * (p.x + p.y));
                else if (subOp == 4u) f = saturate(1.0 - length(p));
                else if (subOp == 5u) { float r = saturate(1.0 - length(p)); f = r * r; }
                else f = atan2(p.y, p.x) / TWO_PI + 0.5;
                res0 = float4(f, f, f, 1.0);
                break;
            }
            case SVM_CHECKER_TEX: {
                float3 p = (r0 < SVM_REG_COUNT) ? reg[r0].xyz : hit.pos;
                float3 c1 = (r1 < SVM_REG_COUNT) ? reg[r1].rgb : ins.p0.rgb;
                float3 c2 = (r2 < SVM_REG_COUNT) ? reg[r2].rgb : ins.p1.rgb;
                float sc = (r3 < SVM_REG_COUNT) ? reg[r3].x : ins.p0.w;
                int3 cell = int3(floor(p * sc + 1e-4));
                int odd = (cell.x + cell.y + cell.z) & 1;
                float3 col = (odd == 0) ? c1 : c2;
                float fac = (odd == 0) ? 1.0 : 0.0;
                res0 = float4(col, 1.0);
                res1 = float4(fac, fac, fac, 1.0);
                break;
            }
            case SVM_WHITE_NOISE: {
                float3 p = (r0 < SVM_REG_COUNT) ? reg[r0].xyz : hit.pos;
                float v = svmHash31(p);
                float3 col = svmHash33(p);
                res0 = float4(v, v, v, 1.0);
                res1 = float4(col, 1.0);
                break;
            }
            case SVM_RGB_RAMP: {
                float t = saturate((r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p0.x);
                float4 hdr = gSvmData[dataOff];
                uint stopCnt = max(uint(round(hdr.x)), 1u);
                bool isConst = hdr.y > 0.5;
                bool isLut = hdr.z > 0.5;
                float3 col = gSvmData[dataOff + 1u].rgb;
                float alphaOut = 1.0;
                if (isLut && stopCnt > 1u) {
                    // O(1) direct 256-entry Cycles LUT lookup (exact sharp stops for marble veins & procedural masks)
                    float fIdx = t * float(stopCnt - 1u);
                    uint i0 = min(uint(floor(fIdx)), stopCnt - 1u);
                    uint i1 = min(i0 + 1u, stopCnt - 1u);
                    float fr = fIdx - float(i0);
                    float3 c0 = gSvmData[dataOff + 1u + i0].rgb;
                    float3 c1 = gSvmData[dataOff + 1u + i1].rgb;
                    col = isConst ? c0 : lerp(c0, c1, fr);
                } else {
                    float4 firstStop = gSvmData[dataOff + 1u];
                    if (t > firstStop.w && stopCnt > 1u) {
                        float4 prev = firstStop;
                        bool found = false;
                        for (uint s = 1u; s < stopCnt && s < 32u; ++s) {
                            float4 cur = gSvmData[dataOff + 1u + s];
                            if (t <= cur.w) {
                                float u = saturate((t - prev.w) / max(cur.w - prev.w, 1e-6));
                                col = isConst ? prev.rgb : lerp(prev.rgb, cur.rgb, u);
                                found = true;
                                break;
                            }
                            prev = cur;
                        }
                        if (!found) col = prev.rgb;
                    }
                }
                res0 = float4(col, alphaOut);
                break;
            }
            case SVM_MATH: {
                float a = (r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p0.x;
                float b = (r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p0.y;
                float c = (r2 < SVM_REG_COUNT) ? reg[r2].x : ins.p0.z;
                float outV = 0.0;
                if (subOp == 0u) outV = a + b;
                else if (subOp == 1u) outV = a - b;
                else if (subOp == 2u) outV = a * b;
                else if (subOp == 3u) outV = (abs(b) > 1e-7) ? (a / b) : 0.0;
                else if (subOp == 4u) outV = a * b + c;
                else if (subOp == 5u) outV = svmPow(a, b);
                else if (subOp == 6u) outV = (a > 1e-7 && b > 1e-7 && abs(b - 1.0) > 1e-5) ? (log(a) / log(b)) : 0.0;
                else if (subOp == 7u) outV = sqrt(max(a, 0.0));
                else if (subOp == 8u) outV = abs(a);
                else if (subOp == 9u) outV = min(a, b);
                else if (subOp == 10u) outV = max(a, b);
                else if (subOp == 11u) outV = (a < b) ? 1.0 : 0.0;
                else if (subOp == 12u) outV = (a > b) ? 1.0 : 0.0;
                else if (subOp == 13u) outV = (a > 0.0) ? 1.0 : ((a < 0.0) ? -1.0 : 0.0);
                else if (subOp == 14u) outV = floor(a + 0.5);
                else if (subOp == 15u) outV = floor(a);
                else if (subOp == 16u) outV = ceil(a);
                else if (subOp == 17u) outV = frac(a);
                else if (subOp == 18u) outV = (abs(b) > 1e-7) ? (a - b * floor(a / b)) : 0.0;
                else if (subOp == 19u) outV = sin(a);
                else if (subOp == 20u) outV = cos(a);
                else if (subOp == 21u) outV = tan(a);
                else if (subOp == 22u) outV = svmSmoothMin(a, b, c);
                else if (subOp == 23u) outV = exp(clamp(a, -40.0, 40.0));
#if SVM_MORE
                else outV = svmMathMore(subOp, a, b, c);
#else
                else outV = a;
#endif
                if (ins.p0.w > 0.5) outV = saturate(outV);
                res0 = float4(outV, outV, outV, 1.0);
                break;
            }
            case SVM_VECTOR_MATH: {
                float3 a = (r0 < SVM_REG_COUNT) ? reg[r0].xyz : ins.p0.xyz;
                float3 b = (r1 < SVM_REG_COUNT) ? reg[r1].xyz : ins.p1.xyz;
                float s = (r2 < SVM_REG_COUNT) ? reg[r2].x : ins.p0.w;
                float3 ov = float3(0.0);
                float os = 0.0;
                if (subOp == 0u) ov = a + b;
                else if (subOp == 1u) ov = a - b;
                else if (subOp == 2u) ov = a * b;
                else if (subOp == 3u) ov = float3(b.x != 0.0 ? a.x / b.x : 0.0, b.y != 0.0 ? a.y / b.y : 0.0, b.z != 0.0 ? a.z / b.z : 0.0);
                else if (subOp == 4u) ov = cross(a, b);
                else if (subOp == 5u) os = dot(a, b);
                else if (subOp == 6u) os = length(a - b);
                else if (subOp == 7u) os = length(a);
                else if (subOp == 8u) ov = a * s;
                else if (subOp == 9u) { float l = length(a); ov = (l > 1e-6) ? (a / l) : float3(0.0); }
                else if (subOp == 10u) ov = abs(a);
                else if (subOp == 11u) ov = min(a, b);
                else if (subOp == 12u) ov = max(a, b);
                else if (subOp == 13u) ov = floor(a);
                else if (subOp == 14u) ov = frac(a);
                else if (subOp == 15u) ov = reflect(a, normalize(b));
                else if (subOp == 16u) ov = sin(a);
                else if (subOp == 17u) ov = cos(a);
                else if (subOp == 18u) ov = tan(a);
                else if (subOp == 19u) ov = ceil(a);
                else if (subOp == 20u) ov = float3(b.x != 0.0 ? a.x - b.x * floor(a.x / b.x) : 0.0, b.y != 0.0 ? a.y - b.y * floor(a.y / b.y) : 0.0,
                                                   b.z != 0.0 ? a.z - b.z * floor(a.z / b.z) : 0.0);
#if SVM_MORE
                else ov = svmVectorMathMore(subOp, a, b, (r3 < SVM_REG_COUNT) ? reg[r3].xyz : gSvmData[dataOff].xyz, s);
#else
                else ov = a;
#endif
                if (subOp >= 5u && subOp <= 7u) ov = float3(os, os, os);
                res0 = float4(ov, 1.0);
                res1 = float4(os, os, os, 1.0);
                break;
            }
            case SVM_MAP_RANGE: {
                float v = (r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p0.x;
                float fMin = (r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p0.y;
                float fMax = (r2 < SVM_REG_COUNT) ? reg[r2].x : ins.p0.z;
                float tMin = (r3 < SVM_REG_COUNT) ? reg[r3].x : ins.p0.w;
                float tMax = ins.p1.x;
                float denom = fMax - fMin;
                float u = (abs(denom) > 1e-7) ? ((v - fMin) / denom) : ((v >= fMax) ? 1.0 : 0.0);
                // Always clamp for smoothstep/smootherstep (supports inverted edge0 > edge1 cleanly!)
                if (ins.p1.z > 0.5 || subOp >= 2u) u = saturate(u);
                if (subOp == 2u) u = u * u * (3.0 - 2.0 * u);
                else if (subOp == 3u) u = u * u * u * (u * (u * 6.0 - 15.0) + 10.0);
                float o = lerp(tMin, tMax, u);
                res0 = float4(o, o, o, 1.0);
                break;
            }
            case SVM_MIX_COLOR: {
                float3 fac = float3(saturate((r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p1.x));
                float3 a = (r1 < SVM_REG_COUNT) ? reg[r1].rgb : ins.p0.rgb;
                float3 b = (r2 < SVM_REG_COUNT) ? reg[r2].rgb : float3(ins.p0.w, ins.p1.y, ins.p1.z);
                float3 blended = b;
                if (subOp == 0u) blended = b;
                else if (subOp == 1u) blended = min(a, b);
                else if (subOp == 2u) blended = a * b;
                else if (subOp == 3u) blended = max(float3(1.0) - (float3(1.0) - a) / max(b, float3(1e-4)), float3(0.0));
                else if (subOp == 4u) blended = max(a, b);
                else if (subOp == 5u) blended = float3(1.0) - (float3(1.0) - a) * (float3(1.0) - b);
                else if (subOp == 6u) blended = a + b;
                else if (subOp == 7u) {
                    blended = float3(
                        a.r < 0.5 ? (2.0 * a.r * b.r) : (1.0 - 2.0 * (1.0 - a.r) * (1.0 - b.r)),
                        a.g < 0.5 ? (2.0 * a.g * b.g) : (1.0 - 2.0 * (1.0 - a.g) * (1.0 - b.g)),
                        a.b < 0.5 ? (2.0 * a.b * b.b) : (1.0 - 2.0 * (1.0 - a.b) * (1.0 - b.b))
                    );
                } else if (subOp == 8u) {
                    float3 scr = float3(1.0) - (float3(1.0) - a) * (float3(1.0) - b);
                    blended = (float3(1.0) - a) * a * b + a * scr;
                } else if (subOp == 9u) blended = a - b;
                else if (subOp == 10u) blended = float3(b.r != 0.0 ? a.r / b.r : a.r, b.g != 0.0 ? a.g / b.g : a.g, b.b != 0.0 ? a.b / b.b : a.b);
                else if (subOp == 11u) blended = abs(a - b);
                else if (r0 < SVM_REG_COUNT) fac = saturate(reg[r0].xyz);  // 12: each axis by its own share
                float3 o = lerp(a, blended, fac);
                if (ins.p1.w > 0.5) o = clamp(o, float3(0.0), float3(1.0));
                res0 = float4(o, 1.0);
                break;
            }
            case SVM_HSV: {
                float3 c = (r0 < SVM_REG_COUNT) ? reg[r0].rgb : ins.p0.rgb;
                float h = (r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p1.x;
                float s = (r2 < SVM_REG_COUNT) ? reg[r2].x : ins.p1.y;
                float v = (r3 < SVM_REG_COUNT) ? reg[r3].x : ins.p1.z;
                float fac = saturate(ins.p1.w);
                float3 hsv = svmRgbToHsv(max(c, float3(0.0)));
                hsv.x = frac(hsv.x + h - 0.5);
                hsv.y = saturate(hsv.y * s);
                hsv.z = max(hsv.z * v, 0.0);
                float3 rgb = lerp(c, svmHsvToRgb(hsv), fac);
                res0 = float4(rgb, 1.0);
                break;
            }
            case SVM_COLOR_UNARY: {
                float3 c = (r0 < SVM_REG_COUNT) ? reg[r0].rgb : ins.p0.rgb;
                if (subOp == 0u) {
                    float br = (r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p1.x;
                    float co = (r2 < SVM_REG_COUNT) ? reg[r2].x : ins.p1.y;
                    c = max(c + br + (c - 0.5) * co, float3(0.0));
                } else if (subOp == 1u) {
                    float g = max((r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p1.x, 1e-4);
                    c = pow(max(c, float3(0.0)), float3(g));
                } else if (subOp == 2u) {
                    float f = saturate((r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p1.x);
                    c = lerp(c, float3(1.0) - c, f);
                } else {
                    float bw = luma(c); // node graphs work on linear Rec.709 input colours
                    c = float3(bw, bw, bw);
                }
                res0 = float4(c, 1.0);
                break;
            }
            case SVM_SEP_COMB: {
                if (subOp == 0u) {
                    float4 v = (r0 < SVM_REG_COUNT) ? reg[r0] : ins.p0;
                    uint comp = dataOff & 3u;
                    float s = (comp == 0u) ? v.x : (comp == 1u) ? v.y : (comp == 2u) ? v.z : v.w;
                    res0 = float4(s, s, s, 1.0);
                } else {
                    float x = (r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p0.x;
                    float y = (r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p0.y;
                    float z = (r2 < SVM_REG_COUNT) ? reg[r2].x : ins.p0.z;
                    res0 = float4(x, y, z, 1.0);
                }
                break;
            }
            case SVM_OBJECT_INFO: {
                GpuInstance inst = gInstances[hit.instanceIdx];
                if (subOp == 1u) {
                    res0 = float4(inst.modelRow0.w, inst.modelRow1.w, inst.modelRow2.w, 1.0);
                } else if (subOp == 2u) {
                    float4 given = copyTint(inst);  // the copy's own, else the item's
                    res0 = float4(given.a > 0.0 ? given.rgb : hit.displayColor, 1.0);
                } else if (subOp == 7u) {
                    // Attribute › Fac of a colour primvar (displayColor / rostrumColor): Cycles' average
                    float f = (hit.displayColor.r + hit.displayColor.g + hit.displayColor.b) * (1.0 / 3.0);
                    res0 = float4(f, f, f, 1.0);
                } else if (subOp == 3u) {
                    // the share of the copy's own colour, 0 where it has none
                    res0 = float4(copyTint(inst).a);
                } else if (subOp == 4u) {
                    float v = float(hit.objectId);
                    res0 = float4(v, v, v, 1.0);
                } else if (subOp == 5u) {
                    float v = float(hit.materialIdx);
                    res0 = float4(v, v, v, 1.0);
                } else {
                    float rnd = frac(sin(float(hit.objectId + hit.instanceIdx) * 12.9898 + 78.233) * 43758.5453);
                    res0 = float4(rnd, rnd, rnd, 1.0);
                }
                break;
            }
            case SVM_ATTRIBUTE: {
                uint hashLo = dataOff;
                uint hashHi = asuint(ins.p0.x);
                float4 val = ins.p1;
                uint comps = 4u;
                bool found = sampleMeshAttribute(hit, hashLo, hashHi, val, comps);
                if (!found) found = strandAttribute(hit, hashLo, hashHi, val, comps);
                if (!found && ins.p0.y > 0.5) {
                    val = float4(hit.displayColor, hit.vertexColor.a);
                    comps = 3u;
                    found = true;
                }
                if (subOp == 1u) {
                    float f = (comps == 1u) ? val.x : (val.r + val.g + val.b) * (1.0 / 3.0);
                    res0 = float4(f, f, f, 1.0);
                } else if (subOp == 2u) {
                    float a = found ? val.w : ins.p1.w;
                    res0 = float4(a, a, a, 1.0);
                } else {
                    res0 = float4((comps == 1u) ? val.xxx : val.rgb, 1.0);
                }
                break;
            }
            case SVM_GEOMETRY: {
                if (subOp == 0u) res0 = float4(hit.pos, 1.0);
                else if (subOp == 1u) res0 = float4(hit.shadeNormal, 0.0);
                else if (subOp == 2u) res0 = float4(hit.tangent, 0.0);
                else if (subOp == 3u) res0 = float4(hit.geomNormal, 0.0);
                else if (subOp == 4u) res0 = float4(-worldRayDir, 0.0);
                else {
                    float bf = hit.frontFace ? 0.0 : 1.0;
                    res0 = float4(bf, bf, bf, 1.0);
                }
                break;
            }
            case SVM_FRESNEL_LAYER: {
                // Cycles' two nodes: the exact Fresnel of a dielectric, from inside where the face is seen from behind
                float p = (r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p0.x;
                float3 N = (r1 < SVM_REG_COUNT) ? normalize(reg[r1].xyz) : hit.shadeNormal;
                float cosV = saturate(abs(dot(N, worldRayDir)));
                float eta = max((subOp == 0u) ? p : (1.0 - p), 1e-5);
                bool inverted = (subOp == 0u) != hit.frontFace;   // the layer weight's is the other way up
                float fr = svmFresnel(cosV, inverted ? (1.0 / eta) : eta);
                res0 = float4(fr, fr, fr, 1.0);
                res1 = res0;
                if (subOp != 0u) {
                    float b = clamp(p, 0.0, 1.0 - 1e-5);
                    float facing = 1.0 - pow(max(cosV, 1e-6), (b < 0.5) ? (2.0 * b) : (0.5 / (1.0 - b)));
                    res1 = float4(facing, facing, facing, 1.0);
                }
                break;
            }
            case SVM_AMBIENT_OCCLUSION: {
                float dist = max((r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p0.x, 1e-3);
                float3 c = (r1 < SVM_REG_COUNT) ? reg[r1].rgb : ins.p1.rgb;
                float ao = 1.0;
#if !WF_SHADOW_CUT  // (a shadow ray sends no others)
                if (!interactive) {
                    float3 T, B;
                    buildOnb(hit.shadeNormal, T, B);
                    float3 orig = offsetRay(hit.pos, hit.geomNormal);
                    uint seed = pcgHash(uint(abs(hit.pos.x) * 1024.0) ^ pcgHash(uint(abs(hit.pos.y) * 1024.0) + gCam.frameParams.z * 31u + hit.primIdx) ^ pcgHash(sampleSalt + 0x9E3779B9u));
                    float u1 = rand01(seed);
                    float u2 = rand01(seed);
                    float rr = sqrt(u1);
                    float th = TWO_PI * u2;
                    float3 ldir = float3(rr * cos(th), rr * sin(th), sqrt(max(0.0, 1.0 - u1)));
                    float3 d = normalize(T * ldir.x + B * ldir.y + hit.shadeNormal * ldir.z);
                    ao = traceVisibility(orig, d, 1e-3, dist) ? 1.0 : 0.0;
                }
#endif
                res0 = float4(ao, ao, ao, 1.0);
                res1 = float4(c * ao, 1.0);
                break;
            }
            case SVM_BLACKBODY: {
                float param = (r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p0.x;
                if (subOp == 1u) {
                    // Spectral wavelength (380..780 nm) -> linear RGB
                    float w = param;
                    float3 c = float3(0.0);
                    if (w >= 380.0 && w < 440.0) c = float3(-(w - 440.0) / 60.0, 0.0, 1.0);
                    else if (w < 490.0) c = float3(0.0, (w - 440.0) / 50.0, 1.0);
                    else if (w < 510.0) c = float3(0.0, 1.0, -(w - 510.0) / 20.0);
                    else if (w < 580.0) c = float3((w - 510.0) / 70.0, 1.0, 0.0);
                    else if (w < 645.0) c = float3(1.0, -(w - 645.0) / 65.0, 0.0);
                    else if (w <= 780.0) c = float3(1.0, 0.0, 0.0);
                    float factor = 1.0;
                    if (w < 420.0) factor = 0.3 + 0.7 * (w - 380.0) / 40.0;
                    else if (w > 700.0) factor = 0.3 + 0.7 * (780.0 - w) / 80.0;
                    res0 = float4(pow(saturate(c * factor), float3(2.2)), 1.0);
                } else {
                    res0 = float4(svmBlackbody(param), 1.0);
                }
                break;
            }
            case SVM_NORMAL_MAP: {
                float3 nm = (r0 < SVM_REG_COUNT) ? reg[r0].xyz : float3(0.5, 0.5, 1.0);
                float str = (r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p0.x;
                float3 outN = normalFromMap(hit, hit.shadeNormal, nm * 2.0 - 1.0, str);
                if (dot(outN, hit.geomNormal) < 0.0) outN = hit.geomNormal;
                res0 = float4(outN, 1.0);
                break;
            }
            case SVM_SET_BSDF: {
                if (applyBsdfWrites) {
                    float4 val = (r0 < SVM_REG_COUNT) ? reg[r0] : ins.p0;
                    if (subOp == 0u) baseColor = clamp(val.rgb, float3(0.0), float3(1.0));
                    else if (subOp == 1u) roughness = clamp(val.x, 0.005, 1.0);
                    else if (subOp == 2u) metallic = clamp(val.x, 0.0, 1.0);
                    else if (subOp == 3u) ior = max(val.x, 1.01);
                    else if (subOp == 4u) specLevel = max(val.x, 0.0);
                    else if (subOp == 5u) emitColor = max(val.rgb, float3(0.0));
                    else if (subOp == 6u) emitStrength = max(val.x, 0.0);
                    else if (subOp == 7u) coatWeight = clamp(val.x, 0.0, 1.0);
                    else if (subOp == 8u) coatRough = clamp(val.x, 0.005, 1.0);
                    else if (subOp == 9u) coatIor = max(val.x, 1.01);
                    else if (subOp == 10u) coatTint = clamp(val.rgb, float3(0.0), float3(1.0));
                    else if (subOp == 11u) transmission = clamp(val.x, 0.0, 1.0);
                    else if (subOp == 12u) sheenWeight = clamp(val.x, 0.0, 1.0);
                    else if (subOp == 13u) sheenRough = clamp(val.x, 0.05, 1.0);
                    else if (subOp == 14u) sheenTint = clamp(val.rgb, float3(0.0), float3(1.0));
                    else if (subOp == 15u) opacity = clamp(val.x, 0.0, 1.0);
                    else if (subOp == 16u) {
                        float l = length(val.xyz);
                        if (l > 1e-4) normal = (dot(val.xyz, hit.geomNormal) >= 0.0) ? (val.xyz / l) : hit.geomNormal;
                    } else if (subOp == 17u) subsurfWeight = clamp(val.x, 0.0, 1.0);
                    else if (subOp == 18u) subsurfColor = clamp(val.rgb, float3(0.0), float3(1.0));
                    else if (subOp == 19u) aniso = clamp(val.x, -1.0, 1.0);
                    else if (subOp == 20u) gSvmCoatTangent = val.xyz;
#if SVM_MORE
                    else if (subOp == 24u) gSvmSpecTint = float4(max(val.rgb, float3(0.0)), 1.0);
                    else if (subOp == 25u) gSvmAnisoTurn = float2(val.x, 1.0);
                    else if (subOp == 26u) gSvmThinFilm = float2(max(val.x, 0.0), 1.0);
                    else if (subOp == 27u) {
                        float l = length(val.xyz);
                        gSvmCoatNormal = l > 1e-4 ? float4(val.xyz / l, 1.0) : float4(0.0);
                    }
                    else if (subOp == 28u) gSvmHairRadial = float2(val.x, 1.0);
#endif
#if SVM_RARE
                    else if (subOp == 21u) gSvmPortalPos = float4(val.xyz, 1.0);
                    else if (subOp == 22u) {
                        float l = length(val.xyz);
                        gSvmPortalDir = l > 0.0 ? float4(val.xyz / l, 1.0) : float4(0.0);
                    } else if (subOp == 23u) {
                        // the mix's factor (p1.x where nothing is wired), from the other side where the portal is shader A
                        float share = saturate((r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p1.x);
                        if (ins.p1.y > 0.5) share = 1.0 - share;
                        gSvmPortal = float4(max(val.rgb, float3(0.0)), share);
#ifdef LUNA_RASTER
                        opacity *= 1.0 - share;  // no ray to send on: see-through, as Blender's Material view has it
#endif
                    }
#endif
                }
                res0 = (r0 < SVM_REG_COUNT) ? reg[r0] : ins.p0;
                break;
            }
            case SVM_MIX_CLOSURE: {
                float fac = saturate((r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p0.x);
                if (applyBsdfWrites) {
                    if (subOp == 0u) {
                        // Mix/Add with Transparent BSDF
                        opacity *= (1.0 - fac);
                    } else if (subOp == 3u) {
                        // the surface mixed over a Transparent BSDF
                        opacity *= fac;
                    } else if (subOp == 2u) {
                        // an Emission added to the surface
                        float3 ec = (r1 < SVM_REG_COUNT) ? reg[r1].rgb : gSvmData[dataOff].rgb;
                        float es = (r2 < SVM_REG_COUNT) ? reg[r2].x : gSvmData[dataOff].w;
                        emitColor = emitColor * emitStrength + ec * es * fac;
                        emitStrength = 1.0;
                    }
                }
                res0 = float4(fac, fac, fac, 1.0);
                break;
            }
            case SVM_WRITE_PASS: {
#if defined(WF_ENABLE_AOVS) && WF_ENABLE_AOVS && (WF_STAGE == 3)
                if (applyBsdfWrites && gSvmPassPx != 0xFFFFFFFFu && ins.op.w < gCam.aovSlots4.w) {
                    // what shows of the surface: the rays that go through it write what is behind
                    float seen = (alphaThresh > 0.0) ? step(alphaThresh, opacity) : saturate(opacity);
                    float3 v = (r0 < SVM_REG_COUNT) ? reg[r0].rgb : ins.p0.rgb;
                    wfAovAddColorAt(gCam.aovSlots4.z + ins.op.w, gSvmPassPx, v * (seen * gSvmPassSign));
                }
#endif
                break;
            }
            case SVM_LAYER: {
                float w = max((r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p0.x, 0.0);
#if SVM_LAYER_LIST
                if (gSvmLayerWant == 0xFFFFFFFEu) {
                    if (gSvmLayerAt < SVM_LAYERS_KEPT) {
                        gSvmLayerMats[gSvmLayerAt] = ins.op.w;
                        gSvmLayerShares[gSvmLayerAt] = w;
                    }
                } else
#endif
                if (gSvmLayerWant != 0xFFFFFFFFu) {
                    if (gSvmLayerAt == gSvmLayerWant) {
                        gSvmLayerSum = w;
                        gSvmLayerMat = ins.op.w;
                    }
                } else if (w > 0.0) {
                    gSvmLayerSum += w;
                    float p = w / gSvmLayerSum;
                    bool take = gSvmLayerU < p;
                    gSvmLayerU = take ? (gSvmLayerU / p) : ((gSvmLayerU - p) / max(1.0 - p, 1e-6));
                    if (take) gSvmLayerMat = ins.op.w;
                }
                ++gSvmLayerAt;
                break;
            }
            case SVM_BUMP_HEIGHT: {
                float hVal = (r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p0.x;
                res0 = float4(hVal, (r1 < SVM_REG_COUNT) ? reg[r1].x : ins.p0.y, (r2 < SVM_REG_COUNT) ? reg[r2].x : ins.p0.z, 1.0);
                break;
            }
            case SVM_BEVEL: {
                float radius = max((r0 < SVM_REG_COUNT) ? reg[r0].x : ins.p0.x, 0.0);
                float3 baseN = (r1 < SVM_REG_COUNT && length(reg[r1].xyz) > 1e-4) ? normalize(reg[r1].xyz) : hit.shadeNormal;
#if defined(LUNA_RASTER) || !RT_ENABLE_BEVEL
                res0 = float4(baseN, 0.0);
#else
                if (radius <= 1e-5) {
                    res0 = float4(baseN, 0.0);
                } else {
                    uint nSamp = interactive ? min(max(subOp, 1u), 2u) : clamp(subOp, 2u, 8u);
                    float3 gN = hit.geomNormal;
                    float3 gT, gB;
                    buildOnb(gN, gT, gB);
                    uint seed = pcgHash(asuint(hit.pos.x) ^ pcgHash(asuint(hit.pos.y) ^ pcgHash(asuint(hit.pos.z) + hit.primIdx * 17u)))
                              ^ pcgHash(sampleSalt + gCam.frameParams.z * 0x9E3779B9u + 0x517CC1B7u);
                    float3 sumN = float3(0.0);
                    float sumW = 0.0;
                    float invR = 1.0 / radius;
                    float invN = 1.0 / float(nSamp);

                    [loop]
                    for (uint si = 0u; si < nSamp; ++si) {
                        // Stratified axis + concentric-ish disk probing across {+N, +T, -T, +B, -B}
                        float uAxis = (float(si) + rand01(seed)) * invN;
                        float3 axisA, axisU, axisV;
                        if (uAxis < (1.0 / 3.0)) {
                            axisA = gN; axisU = gT; axisV = gB;
                        } else if (uAxis < (2.0 / 3.0)) {
                            float sgn = (rand01(seed) < 0.5) ? 1.0 : -1.0;
                            axisA = gT * sgn; axisU = gB; axisV = gN;
                        } else {
                            float sgn = (rand01(seed) < 0.5) ? 1.0 : -1.0;
                            axisA = gB * sgn; axisU = gN; axisV = gT;
                        }
                        // Sample disk radius biased toward center (quadratic CDF matches cubic filter)
                        float u1 = rand01(seed);
                        float u2 = rand01(seed);
                        float rFrac = sqrt(u1);
                        float r = radius * rFrac;
                        float phi = TWO_PI * u2;
                        float3 diskOff = axisU * (r * cos(phi)) + axisV * (r * sin(phi));
                        float halfChord = sqrt(max(radius * radius - r * r, 0.0));
                        if (halfChord <= 1e-6) continue;

                        RayDesc probe;
                        probe.Origin = hit.pos + diskOff + axisA * (halfChord + 1e-4);
                        probe.Direction = -axisA;
                        probe.TMin = 0.0;
                        probe.TMax = 2.0 * halfChord + 2e-4;

                        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
                        q.TraceRayInline(gScene, RAY_FLAG_FORCE_OPAQUE, RAY_ALL, probe);
                        float2 cvUhq = float2(0.0, 0.5);
                        // LUNA-NEXT rank 5: curve segments (procedural AABBs) are candidates even on a FORCE_OPAQUE query
                        while (q.Proceed()) {
                            CV_PROCEDURAL(q, probe.TMax, cvUhq)
                        }
                        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT && q.CommittedInstanceID() == hit.instanceIdx) {
                            float3 qPos = probe.Origin + probe.Direction * q.CommittedRayT();
                            float d = length(qPos - hit.pos);
                            if (d < radius) {
                                // Reconstruct probed triangle's world shading normal (front-facing to outward)
                                GpuInstance inst = gInstances[hit.instanceIdx];
                                uint primIdx = COMMITTED_PRIM(q);
                                float2 bary = q.CommittedTriangleBarycentrics();
                                float b0 = 1.0 - bary.x - bary.y;
                                uint i0 = gIndices[inst.indexOffset + primIdx * 3u + 0u];
                                uint i1 = gIndices[inst.indexOffset + primIdx * 3u + 1u];
                                uint i2 = gIndices[inst.indexOffset + primIdx * 3u + 2u];
                                GpuVertex v0 = gVertices[inst.vertexOffset + i0];
                                GpuVertex v1 = gVertices[inst.vertexOffset + i1];
                                GpuVertex v2 = gVertices[inst.vertexOffset + i2];
                                float3 nLoc = unpackVertexNormal(v0.normalOct) * b0
                                    + unpackVertexNormal(v1.normalOct) * bary.x
                                    + unpackVertexNormal(v2.normalOct) * bary.y;
                                float3 qN = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, nLoc);
                                float qLen = length(qN);
                                if (qLen > 1e-6) {
                                    qN /= qLen;
                                    // Match original hit frontFace orientation
                                    if (!hit.frontFace) qN = -qN;
                                    float cosA = dot(qN, axisA);
                                    // Reject opposite/back walls of thin geometry
                                    if (cosA > 0.05) {
                                        float u = d * invR;
                                        float kW = (1.0 - u * u);
                                        kW *= kW;
                                        // Exact 3-axis area-unbiased MIS weight across {+N (1/3), +-T (1/6 each), +-B (1/6 each)}
                                        float pdfAxis = (1.0 / 3.0) * max(dot(qN, gN), 0.0)
                                                      + (1.0 / 6.0) * abs(dot(qN, gT))
                                                      + (1.0 / 6.0) * abs(dot(qN, gB));
                                        float w = kW / max(pdfAxis, 0.08);
                                        sumN += qN * w;
                                        sumW += w;
                                    }
                                }
                            }
                        }
                    }

                    if (sumW > 1e-5 && length(sumN) > 1e-5) {
                        float3 outN = normalize(sumN);
                        // Keep bevel normal on the same hemisphere as base normal / geometry normal to avoid black grazing
                        if (dot(outN, gN) < 0.05) {
                            outN = normalize(lerp(gN, outN, 0.5));
                        }
                        res0 = float4(outN, 0.0);
                    } else {
                        res0 = float4(baseN, 0.0);
                    }
                }
#endif
                break;
            }
            default: {
#if SVM_MORE
                uint wired = (r0 < SVM_REG_COUNT ? 1u : 0u) | (r1 < SVM_REG_COUNT ? 2u : 0u)
                           | (r2 < SVM_REG_COUNT ? 4u : 0u) | (r3 < SVM_REG_COUNT ? 8u : 0u);
                res0 = svmMore(ins, hit, worldRayDir, wired, reg[min(r0, SVM_REG_COUNT - 1u)], reg[min(r1, SVM_REG_COUNT - 1u)],
                               reg[min(r2, SVM_REG_COUNT - 1u)], reg[min(r3, SVM_REG_COUNT - 1u)], res1);
#else
                res0 = float4(0.0, 0.0, 0.0, 1.0);
#endif
                break;
            }
        }

        if (dst0 < SVM_REG_COUNT) reg[dst0] = res0;
        if (dst1 < SVM_REG_COUNT) reg[dst1] = res1;
        lastOut = res0;
    }
    if (gSvmExportReg < SVM_REG_COUNT) gSvmExportVal = reg[gSvmExportReg].x;
    return lastOut;
}

// =====================================================================
// Luna v3 M3 §3 Step B: analytic (forward-mode dual-number) bump
// =====================================================================
// One run of the bump program carrying, next to every register's value, its directional derivatives along the
// shading frame's T and B, with the same meaning as the finite-difference taps: moving the point by T * e moves
// pos / localPos by T * e and uv by (e, 0) (B: by B * e and (0, e)), uv1 by its own rate; normals, the view and object data stay put.
// Derivatives of values that are not position-dependent (constants, scales, details) are 0. Returns false on the
// first node it cannot differentiate (voronoi, brick, checker, gradient, white noise, distorted noise, stepped map
// range, most colour ops ...): the caller then runs the 3-tap finite difference instead (the host's
// MAT2_BUMP_ANALYTIC flag means the program holds only differentiable opcodes, so this is rare).

// Cycles Perlin gradient selector (svmCyclesGrad3) as the coefficient vector g: grad3(h, x, y, z) = dot(g, (x, y, z)).
float3 svmCyclesGradVec(uint hash) {
    uint h = hash & 15u;
    float su = ((h & 1u) != 0u) ? -1.0 : 1.0;
    float sv = ((h & 2u) != 0u) ? -1.0 : 1.0;
    float3 g = float3(0.0);
    if (h < 8u) g.x += su; else g.y += su;
    if (h < 4u) g.y += sv;
    else if (h == 12u || h == 14u) g.x += sv;
    else g.z += sv;
    return g;
}

// svmCyclesPerlin3 and its gradient (d/dp).
float svmCyclesPerlin3Grad(float3 p, out float3 grad) {
    float3 f = floor(p);
    int3 I = int3(f);
    float3 r = p - f;
    uint X = uint(I.x), Y = uint(I.y), Z = uint(I.z);
    float3 fu = float3(svmCyclesFade(r.x), svmCyclesFade(r.y), svmCyclesFade(r.z));
    float3 du = 30.0 * r * r * (r - 1.0) * (r - 1.0);
    float3 g0 = svmCyclesGradVec(svmCyclesHash3(X,      Y,      Z     ));
    float3 g1 = svmCyclesGradVec(svmCyclesHash3(X + 1u, Y,      Z     ));
    float3 g2 = svmCyclesGradVec(svmCyclesHash3(X,      Y + 1u, Z     ));
    float3 g3 = svmCyclesGradVec(svmCyclesHash3(X + 1u, Y + 1u, Z     ));
    float3 g4 = svmCyclesGradVec(svmCyclesHash3(X,      Y,      Z + 1u));
    float3 g5 = svmCyclesGradVec(svmCyclesHash3(X + 1u, Y,      Z + 1u));
    float3 g6 = svmCyclesGradVec(svmCyclesHash3(X,      Y + 1u, Z + 1u));
    float3 g7 = svmCyclesGradVec(svmCyclesHash3(X + 1u, Y + 1u, Z + 1u));
    float v0 = dot(g0, r);
    float v1 = dot(g1, r - float3(1.0, 0.0, 0.0));
    float v2 = dot(g2, r - float3(0.0, 1.0, 0.0));
    float v3 = dot(g3, r - float3(1.0, 1.0, 0.0));
    float v4 = dot(g4, r - float3(0.0, 0.0, 1.0));
    float v5 = dot(g5, r - float3(1.0, 0.0, 1.0));
    float v6 = dot(g6, r - float3(0.0, 1.0, 1.0));
    float v7 = dot(g7, r - float3(1.0, 1.0, 1.0));
    float k1 = v1 - v0, k2 = v2 - v0, k3 = v4 - v0;
    float k4 = v0 - v1 - v2 + v3, k5 = v0 - v2 - v4 + v6, k6 = v0 - v1 - v4 + v5;
    float k7 = -v0 + v1 + v2 - v3 + v4 - v5 - v6 + v7;
    float3 G1 = g1 - g0, G2 = g2 - g0, G3 = g4 - g0;
    float3 G4 = g0 - g1 - g2 + g3, G5 = g0 - g2 - g4 + g6, G6 = g0 - g1 - g4 + g5;
    float3 G7 = -g0 + g1 + g2 - g3 + g4 - g5 - g6 + g7;
    float u = fu.x, v = fu.y, w = fu.z;
    grad = g0 + G1 * u + G2 * v + G3 * w + G4 * (u * v) + G5 * (v * w) + G6 * (w * u) + G7 * (u * v * w)
        + du * float3(k1 + k4 * v + k6 * w + k7 * v * w,
                      k2 + k4 * u + k5 * w + k7 * u * w,
                      k3 + k5 * v + k6 * u + k7 * u * v);
    return v0 + k1 * u + k2 * v + k3 * w + k4 * u * v + k5 * v * w + k6 * w * u + k7 * u * v * w;
}

float svmCyclesSNoise3Grad(float3 p, out float3 grad) {
    float3 fix = select(abs(p) >= float3(1000000.0), float3(0.5), float3(0.0));
    p = p - 100000.0 * trunc(p / 100000.0) + fix;
    float n = svmCyclesPerlin3Grad(p, grad);
    grad *= 0.9820;
    return 0.9820 * n;
}

// svmFbmRawEx and its gradient (same octave weights, the same ray-cone fade).
float svmFbmRawExGrad(float3 p, float detail, float roughness, float lacunarity, bool doNormalize, float footprint, out float3 grad) {
    float det = clamp(detail, 0.0, 15.0);
    float rgh = max(roughness, 0.0);
    float fscale = 1.0, amp = 1.0, maxamp = 0.0, sum = 0.0;
    float3 gsum = float3(0.0);
    int n = int(floor(det));
    bool faded = false;
    for (int i = 0; i <= n; ++i) {
        float ow = faded ? 0.0 : rayConeOctaveWeight(footprint, fscale);
        if (ow > 0.0) {
            float3 g;
            sum += svmCyclesSNoise3Grad(fscale * p, g) * amp * ow;
            gsum += g * (fscale * amp * ow);
        } else {
            faded = true;
        }
        maxamp += amp;
        amp *= rgh;
        fscale *= lacunarity;
    }
    float rmd = det - floor(det);
    if (rmd > 1e-5) {
        float owR = faded ? 0.0 : rayConeOctaveWeight(footprint, fscale);
        float sum2 = sum;
        float3 gsum2 = gsum;
        if (owR > 0.0) {
            float3 g;
            sum2 += svmCyclesSNoise3Grad(fscale * p, g) * amp * owR;
            gsum2 += g * (fscale * amp * owR);
        }
        if (doNormalize) {
            float a1 = 0.5 / max(maxamp, 1e-6), a2 = 0.5 / max(maxamp + amp, 1e-6);
            grad = lerp(gsum * a1, gsum2 * a2, rmd);
            return lerp(sum * a1 + 0.5, sum2 * a2 + 0.5, rmd);
        }
        grad = lerp(gsum, gsum2, rmd);
        return lerp(sum, sum2, rmd);
    }
    if (doNormalize) {
        float a1 = 0.5 / max(maxamp, 1e-6);
        grad = gsum * a1;
        return sum * a1 + 0.5;
    }
    grad = gsum;
    return sum;
}

// svmWave and its gradient d/dp.
float svmWaveGrad(float3 p, uint mode, float scale, float distortion, float detail, float detailScale, float detailRoughness, float phase, out float3 grad) {
    uint waveType = mode & 3u;
    uint axis = (mode >> 2u) & 3u;
    uint profile = (mode >> 4u) & 3u;
    float3 q = (p * scale + 1e-6) * 0.999999;
    float dq = scale * 0.999999;  // dq / dp
    float n = 0.0;
    float3 gn = float3(0.0);
    if (waveType == 0u) {
        if (axis == 0u) { n = q.x * 20.0; gn = float3(20.0, 0.0, 0.0); }
        else if (axis == 1u) { n = q.y * 20.0; gn = float3(0.0, 20.0, 0.0); }
        else if (axis == 2u) { n = q.z * 20.0; gn = float3(0.0, 0.0, 20.0); }
        else { n = (q.x + q.y + q.z) * 10.0; gn = float3(10.0); }
    } else {
        float3 d = (axis == 0u) ? float3(0.0, q.y, q.z) : (axis == 1u) ? float3(q.x, 0.0, q.z) : (axis == 2u) ? float3(q.x, q.y, 0.0) : q;
        float l = length(d);
        n = l * 20.0;
        gn = (l > 1e-8) ? (d / l) * 20.0 : float3(0.0);
    }
    gn *= dq;
    n += phase;
    if (abs(distortion) > 1e-5) {
        float3 gf;
        float f = svmFbmRawExGrad(q * detailScale, detail, detailRoughness, 2.0, true, gRcFootprint * abs(scale * detailScale), gf);
        n += distortion * (f * 2.0 - 1.0);
        gn += gf * (distortion * 2.0 * detailScale * dq);
    }
    if (profile == 1u) {
        grad = gn / TWO_PI;
        return frac(n / TWO_PI);
    }
    if (profile == 2u) {
        float t = 2.0 * frac(n / TWO_PI) - 1.0;
        grad = gn * ((t >= 0.0 ? 1.0 : -1.0) * 2.0 / TWO_PI);
        return abs(t);
    }
    grad = gn * (0.5 * cos(n - PI * 0.5));
    return 0.5 + 0.5 * sin(n - PI * 0.5);
}

#if RT_ENABLE_BUMP
RT_APART
bool svmRunBumpDual(HitSurface hit, uint startIdx, uint count, float3 T, float3 B,
                    out float h, out float dhdT, out float dhdB, out float strength, out float distance) {
    h = 0.0; dhdT = 0.0; dhdB = 0.0; strength = 0.0; distance = 0.02;
    float4 rv[SVM_REG_COUNT];
    float4 rt[SVM_REG_COUNT];
    float4 rb[SVM_REG_COUNT];
    [unroll]
    for (uint r = 0u; r < SVM_REG_COUNT; ++r) {
        rv[r] = float4(0.0);
        rt[r] = float4(0.0);
        rb[r] = float4(0.0);
    }
    bool haveOut = false;
    uint endIdx = startIdx + count;
    for (uint pc = startIdx; pc < endIdx; ++pc) {
        SvmNode ins = gSvmNodes[pc];
        uint opcode = ins.op.x;
        uint dst0 = ins.op.y & 0xFFu;
        uint dst1 = (ins.op.y >> 8u) & 0xFFu;
        uint r0 = (ins.op.z) & 0xFFu;
        uint r1 = (ins.op.z >> 8u) & 0xFFu;
        uint r2 = (ins.op.z >> 16u) & 0xFFu;
        uint r3 = (ins.op.z >> 24u) & 0xFFu;
        uint subOp = ins.op.y >> 16u;
        uint dataOff = ins.op.w;
        bool in0 = r0 < SVM_REG_COUNT, in1 = r1 < SVM_REG_COUNT, in2 = r2 < SVM_REG_COUNT, in3 = r3 < SVM_REG_COUNT;

        float4 v0 = float4(0.0), t0 = float4(0.0), b0 = float4(0.0);  // result 0: value, d/dT, d/dB
        float4 v1 = float4(0.0), t1 = float4(0.0), b1 = float4(0.0);  // result 1
        bool hasOut1 = false;

        switch (opcode) {
            case SVM_CONST4: {
                v0 = ins.p0;
                break;
            }
            case SVM_TEX_COORD: {
                if (subOp == 0u) { v0 = float4(hit.uv, 0.0, 1.0); t0 = float4(gSvmBumpUvT, 0.0, 0.0); b0 = float4(gSvmBumpUvB, 0.0, 0.0); }
                else if (subOp == 1u || subOp == 2u) {
                    // a metre along T or B in the item's own space: it may be turned and scaled
                    GpuInstance inst = gInstances[hit.instanceIdx];
                    float k = subOp == 1u ? 1.0 : 0.5;
                    v0 = float4(hit.localPos * k + (1.0 - k), 1.0);
                    t0 = float4(instWorldToObjectDir(inst, T) * k, 0.0);
                    b0 = float4(instWorldToObjectDir(inst, B) * k, 0.0);
                }
                else if (subOp == 3u) v0 = float4(svmNormalToObject(gInstances[hit.instanceIdx], hit.shadeNormal), 0.0);
                else if (subOp == 4u) { v0 = float4(hit.pos, 1.0); t0 = float4(T, 0.0); b0 = float4(B, 0.0); }
                else if (subOp == 5u) v0 = float4(hit.incoming, 0.0);
                else if (subOp == 7u) return false;  // (the second UV set's rate over the surface is not known here)
                else v0 = float4(hit.tangent, 0.0);
                break;
            }
            case SVM_MAPPING: {
                if (r1 < SVM_REG_COUNT || r2 < SVM_REG_COUNT || r3 < SVM_REG_COUNT) return false;  // wired: finite differences
                float3 v = in0 ? rv[r0].xyz : ins.p0.xyz;
                float3 dt = in0 ? rt[r0].xyz : float3(0.0);
                float3 db = in0 ? rb[r0].xyz : float3(0.0);
                float4 d0 = gSvmData[dataOff];
                float4 d1 = gSvmData[dataOff + 1u];
                float4 d2 = gSvmData[dataOff + 2u];
                uint vtype = uint(round(d0.w));
                if (vtype == 1u) {
                    float3 is = svmSafeDiv3(float3(1.0), d2.xyz);
                    v = svmRotateEulerBack(v - d0.xyz, d1.xyz) * is;
                    dt = svmRotateEulerBack(dt, d1.xyz) * is;
                    db = svmRotateEulerBack(db, d1.xyz) * is;
                } else if (vtype == 2u) {
                    v = svmRotateEuler(v * d2.xyz, d1.xyz);
                    dt = svmRotateEuler(dt * d2.xyz, d1.xyz);
                    db = svmRotateEuler(db * d2.xyz, d1.xyz);
                } else if (vtype == 3u) {
                    return false;  // normal mapping (normalize): finite differences
                } else {
                    v = svmRotateEuler(v * d2.xyz, d1.xyz) + d0.xyz;
                    dt = svmRotateEuler(dt * d2.xyz, d1.xyz);
                    db = svmRotateEuler(db * d2.xyz, d1.xyz);
                }
                v0 = float4(v, 1.0); t0 = float4(dt, 0.0); b0 = float4(db, 0.0);
                break;
            }
            case SVM_IMAGE_TEX: {
                // the texture alone by a one-texel-of-the-mip difference along the uv's own derivatives
                float2 uv = in0 ? rv[r0].xy : hit.uv;
                float2 duvT = in0 ? rt[r0].xy : float2(1.0, 0.0);
                float2 duvB = in0 ? rb[r0].xy : float2(0.0, 1.0);
                float4 c = svmSampleImage(uv, subOp, dataOff, hit);
                float e = (1.0 / 1024.0) * exp2(max(hit.texLodBase, 0.0));
                float4 cT = (any(duvT != 0.0)) ? (svmSampleImage(uv + duvT * e, subOp, dataOff, hit) - c) / e : float4(0.0);
                float4 cB = (any(duvB != 0.0)) ? (svmSampleImage(uv + duvB * e, subOp, dataOff, hit) - c) / e : float4(0.0);
                v0 = float4(c.rgb, 1.0); t0 = float4(cT.rgb, 0.0); b0 = float4(cB.rgb, 0.0);
                v1 = c.aaaa; t1 = cT.aaaa; b1 = cB.aaaa;
                hasOut1 = true;
                break;
            }
            case SVM_NOISE_TEX: {
                if (abs(ins.p0.w) > 1e-5 || subOp == 1u) return false;  // distortion: finite differences
                if ((in1 && (rt[r1].x != 0.0 || rb[r1].x != 0.0)) || (in2 && (rt[r2].x != 0.0 || rb[r2].x != 0.0))
                    || (in3 && (rt[r3].x != 0.0 || rb[r3].x != 0.0))) return false;  // a scale, detail or roughness that varies
                float3 p = in0 ? rv[r0].xyz : hit.pos;
                float3 dpT = in0 ? rt[r0].xyz : T;
                float3 dpB = in0 ? rb[r0].xyz : B;
                float scale = in1 ? rv[r1].x : ins.p0.x;
                float det = in2 ? rv[r2].x : ins.p0.y;
                float rgh = in3 ? rv[r3].x : ins.p0.z;
                bool authored = ins.p1.z > 0.5;
                float lac = authored ? ins.p1.x : 2.0;
                bool nrm = authored ? (ins.p1.y > 0.5) : true;
                float nFoot = gRcFootprint * abs(scale);
                float3 sp = p * scale;
                float3 g;
                float fac = svmFbmRawExGrad(sp, det, rgh, lac, nrm, nFoot, g);
                float ft = dot(g, dpT * scale), fb = dot(g, dpB * scale);
                v0 = float4(fac, fac, fac, 1.0); t0 = float4(ft, ft, ft, 0.0); b0 = float4(fb, fb, fb, 0.0);
                if (dst1 < SVM_REG_COUNT) {
                    float3 gG, gB2;
                    float cg = svmFbmRawExGrad(sp + svmCyclesOffset3(3.0), det, rgh, lac, nrm, nFoot, gG);
                    float cb = svmFbmRawExGrad(sp + svmCyclesOffset3(4.0), det, rgh, lac, nrm, nFoot, gB2);
                    v1 = float4(fac, cg, cb, 1.0);
                    t1 = float4(ft, dot(gG, dpT * scale), dot(gB2, dpT * scale), 0.0);
                    b1 = float4(fb, dot(gG, dpB * scale), dot(gB2, dpB * scale), 0.0);
                } else {
                    v1 = v0; t1 = t0; b1 = b0;
                }
                hasOut1 = true;
                break;
            }
            case SVM_WAVE_TEX: {
                if ((subOp & 64u) != 0u || (in1 && (rt[r1].x != 0.0 || rb[r1].x != 0.0)) || (in2 && (rt[r2].x != 0.0 || rb[r2].x != 0.0)))
                    return false;  // a scale, distortion or detail that varies: finite differences
                float3 p = in0 ? rv[r0].xyz : hit.pos;
                float3 dpT = in0 ? rt[r0].xyz : T;
                float3 dpB = in0 ? rb[r0].xyz : B;
                float scale = in1 ? rv[r1].x : ins.p0.x;
                float dist = in2 ? rv[r2].x : ins.p0.y;
                float ph = in3 ? rv[r3].x : ins.p0.w;
                float dPhT = in3 ? rt[r3].x : 0.0, dPhB = in3 ? rb[r3].x : 0.0;
                float detScale = ins.p1.x;
                float detRough = ins.p1.y;
                float3 g;
                float w = svmWaveGrad(p, subOp, scale, dist, ins.p0.z, detScale, detRough, ph, g);
                if (in3 && (dPhT != 0.0 || dPhB != 0.0)) return false;  // a position-dependent phase: finite differences
                float wt = dot(g, dpT), wb = dot(g, dpB);
                v0 = float4(w, w, w, 1.0); t0 = float4(wt, wt, wt, 0.0); b0 = float4(wb, wb, wb, 0.0);
                break;
            }
            case SVM_RGB_RAMP: {
                float tr = (in0 ? rv[r0].x : ins.p0.x);
                float tdT = in0 ? rt[r0].x : 0.0, tdB = in0 ? rb[r0].x : 0.0;
                if (tr <= 0.0 || tr >= 1.0) { tdT = 0.0; tdB = 0.0; }
                float t = saturate(tr);
                float4 hdr = gSvmData[dataOff];
                uint stopCnt = max(uint(round(hdr.x)), 1u);
                bool isConst = hdr.y > 0.5;
                bool isLut = hdr.z > 0.5;
                float3 col = gSvmData[dataOff + 1u].rgb;
                float3 dcol = float3(0.0);  // d col / dt
                if (isLut && stopCnt > 1u) {
                    float fIdx = t * float(stopCnt - 1u);
                    uint i0 = min(uint(floor(fIdx)), stopCnt - 1u);
                    uint i1 = min(i0 + 1u, stopCnt - 1u);
                    float fr = fIdx - float(i0);
                    float3 c0 = gSvmData[dataOff + 1u + i0].rgb;
                    float3 c1 = gSvmData[dataOff + 1u + i1].rgb;
                    col = isConst ? c0 : lerp(c0, c1, fr);
                    dcol = isConst ? float3(0.0) : (c1 - c0) * float(stopCnt - 1u);
                } else {
                    float4 firstStop = gSvmData[dataOff + 1u];
                    if (t > firstStop.w && stopCnt > 1u) {
                        float4 prev = firstStop;
                        bool found = false;
                        for (uint s = 1u; s < stopCnt && s < 32u; ++s) {
                            float4 cur = gSvmData[dataOff + 1u + s];
                            if (t <= cur.w) {
                                float span = max(cur.w - prev.w, 1e-6);
                                float u = saturate((t - prev.w) / span);
                                col = isConst ? prev.rgb : lerp(prev.rgb, cur.rgb, u);
                                dcol = isConst ? float3(0.0) : (cur.rgb - prev.rgb) / span;
                                found = true;
                                break;
                            }
                            prev = cur;
                        }
                        if (!found) col = prev.rgb;
                    }
                }
                v0 = float4(col, 1.0); t0 = float4(dcol * tdT, 0.0); b0 = float4(dcol * tdB, 0.0);
                break;
            }
            case SVM_MATH: {
                float a = in0 ? rv[r0].x : ins.p0.x;
                float b = in1 ? rv[r1].x : ins.p0.y;
                float c = in2 ? rv[r2].x : ins.p0.z;
                float2 da = in0 ? float2(rt[r0].x, rb[r0].x) : float2(0.0);
                float2 db = in1 ? float2(rt[r1].x, rb[r1].x) : float2(0.0);
                float2 dc = in2 ? float2(rt[r2].x, rb[r2].x) : float2(0.0);
                float o = 0.0;
                float2 d = float2(0.0);
                if (subOp == 0u) { o = a + b; d = da + db; }
                else if (subOp == 1u) { o = a - b; d = da - db; }
                else if (subOp == 2u) { o = a * b; d = da * b + a * db; }
                else if (subOp == 3u) {
                    if (abs(b) > 1e-7) { o = a / b; d = (da * b - a * db) / (b * b); }
                }
                else if (subOp == 4u) { o = a * b + c; d = da * b + a * db + dc; }
                else if (subOp == 5u) {
                    if (a > 0.0) {
                        o = pow(a, b);
                        d = b * pow(a, b - 1.0) * da + o * log(a) * db;
                    } else {
                        return false;  // a whole power of a number below 0: finite differences
                    }
                }
                else if (subOp == 7u) { o = sqrt(max(a, 0.0)); d = (a > 1e-8) ? da * (0.5 / o) : float2(0.0); }
                else if (subOp == 8u) { o = abs(a); d = (a >= 0.0) ? da : -da; }
                else if (subOp == 9u) { o = min(a, b); d = (a <= b) ? da : db; }
                else if (subOp == 10u) { o = max(a, b); d = (a >= b) ? da : db; }
                else if (subOp == 19u) { o = sin(a); d = cos(a) * da; }
                else if (subOp == 20u) { o = cos(a); d = -sin(a) * da; }
                else if (subOp == 23u) { o = exp(clamp(a, -40.0, 40.0)); d = (abs(a) < 40.0) ? o * da : float2(0.0); }
                else return false;
                if (ins.p0.w > 0.5) {
                    if (o <= 0.0 || o >= 1.0) d = float2(0.0);
                    o = saturate(o);
                }
                v0 = float4(o, o, o, 1.0); t0 = float4(d.x, d.x, d.x, 0.0); b0 = float4(d.y, d.y, d.y, 0.0);
                break;
            }
            case SVM_VECTOR_MATH: {
                float3 a = in0 ? rv[r0].xyz : ins.p0.xyz;
                float3 b = in1 ? rv[r1].xyz : ins.p1.xyz;
                float sc = in2 ? rv[r2].x : ins.p0.w;
                float3 aT = in0 ? rt[r0].xyz : float3(0.0), aB = in0 ? rb[r0].xyz : float3(0.0);
                float3 bT = in1 ? rt[r1].xyz : float3(0.0), bB = in1 ? rb[r1].xyz : float3(0.0);
                float sT = in2 ? rt[r2].x : 0.0, sB = in2 ? rb[r2].x : 0.0;
                float3 ov = float3(0.0), oT = float3(0.0), oB = float3(0.0);
                if (subOp == 0u) { ov = a + b; oT = aT + bT; oB = aB + bB; }
                else if (subOp == 1u) { ov = a - b; oT = aT - bT; oB = aB - bB; }
                else if (subOp == 2u) { ov = a * b; oT = aT * b + a * bT; oB = aB * b + a * bB; }
                else if (subOp == 5u) { float o = dot(a, b); ov = float3(o); oT = float3(dot(aT, b) + dot(a, bT)); oB = float3(dot(aB, b) + dot(a, bB)); }
                else if (subOp == 7u) {
                    float l = length(a);
                    ov = float3(l);
                    oT = float3((l > 1e-8) ? dot(a, aT) / l : 0.0);
                    oB = float3((l > 1e-8) ? dot(a, aB) / l : 0.0);
                }
                else if (subOp == 8u) { ov = a * sc; oT = aT * sc + a * sT; oB = aB * sc + a * sB; }
                else return false;
                v0 = float4(ov, 1.0); t0 = float4(oT, 0.0); b0 = float4(oB, 0.0);
                v1 = float4(ov.x, ov.x, ov.x, 1.0); t1 = float4(oT.xxx, 0.0); b1 = float4(oB.xxx, 0.0);
                hasOut1 = true;
                break;
            }
            case SVM_MAP_RANGE: {
                if (subOp == 1u) return false;  // stepped
                float v = in0 ? rv[r0].x : ins.p0.x;
                float vT = in0 ? rt[r0].x : 0.0, vB = in0 ? rb[r0].x : 0.0;
                float fMin = in1 ? rv[r1].x : ins.p0.y;
                float fMax = in2 ? rv[r2].x : ins.p0.z;
                float tMin = in3 ? rv[r3].x : ins.p0.w;
                float tMax = ins.p1.x;
                if ((in1 && (rt[r1].x != 0.0 || rb[r1].x != 0.0)) || (in2 && (rt[r2].x != 0.0 || rb[r2].x != 0.0))
                    || (in3 && (rt[r3].x != 0.0 || rb[r3].x != 0.0))) {
                    return false;  // position-dependent ranges: finite differences
                }
                float denom = fMax - fMin;
                float u = (abs(denom) > 1e-7) ? ((v - fMin) / denom) : ((v >= fMax) ? 1.0 : 0.0);
                float du = (abs(denom) > 1e-7) ? (1.0 / denom) : 0.0;
                if (ins.p1.z > 0.5 || subOp >= 2u) {
                    if (u <= 0.0 || u >= 1.0) du = 0.0;
                    u = saturate(u);
                }
                if (subOp == 2u) { du *= 6.0 * u * (1.0 - u); u = u * u * (3.0 - 2.0 * u); }
                else if (subOp == 3u) { du *= 30.0 * u * u * (u - 1.0) * (u - 1.0); u = u * u * u * (u * (u * 6.0 - 15.0) + 10.0); }
                float o = lerp(tMin, tMax, u);
                float k = (tMax - tMin) * du;
                v0 = float4(o, o, o, 1.0); t0 = float4(k * vT, k * vT, k * vT, 0.0); b0 = float4(k * vB, k * vB, k * vB, 0.0);
                break;
            }
            case SVM_MIX_COLOR: {
                if (!(subOp == 0u || subOp == 2u || subOp == 6u || subOp == 9u)) return false;
                float facR = in0 ? rv[r0].x : ins.p1.x;
                float fT = in0 ? rt[r0].x : 0.0, fB = in0 ? rb[r0].x : 0.0;
                if (facR <= 0.0 || facR >= 1.0) { fT = 0.0; fB = 0.0; }
                float fac = saturate(facR);
                float3 a = in1 ? rv[r1].rgb : ins.p0.rgb;
                float3 b = in2 ? rv[r2].rgb : float3(ins.p0.w, ins.p1.y, ins.p1.z);
                float3 aT = in1 ? rt[r1].rgb : float3(0.0), aB = in1 ? rb[r1].rgb : float3(0.0);
                float3 bT = in2 ? rt[r2].rgb : float3(0.0), bB = in2 ? rb[r2].rgb : float3(0.0);
                float3 bl = b, blT = bT, blB = bB;
                if (subOp == 2u) { bl = a * b; blT = aT * b + a * bT; blB = aB * b + a * bB; }
                else if (subOp == 6u) { bl = a + b; blT = aT + bT; blB = aB + bB; }
                else if (subOp == 9u) { bl = a - b; blT = aT - bT; blB = aB - bB; }
                float3 o = lerp(a, bl, fac);
                float3 oT = aT + fT * (bl - a) + fac * (blT - aT);
                float3 oB = aB + fB * (bl - a) + fac * (blB - aB);
                if (ins.p1.w > 0.5) {
                    float3 inside = select((o > 0.0) & (o < 1.0), float3(1.0), float3(0.0));
                    oT *= inside;
                    oB *= inside;
                    o = saturate(o);
                }
                v0 = float4(o, 1.0); t0 = float4(oT, 0.0); b0 = float4(oB, 0.0);
                break;
            }
            case SVM_SEP_COMB: {
                if (subOp == 0u) {
                    float4 v = in0 ? rv[r0] : ins.p0;
                    float4 vt = in0 ? rt[r0] : float4(0.0);
                    float4 vb = in0 ? rb[r0] : float4(0.0);
                    uint comp = dataOff & 3u;
                    float sv = v[comp], st = vt[comp], sb = vb[comp];
                    v0 = float4(sv, sv, sv, 1.0); t0 = float4(st, st, st, 0.0); b0 = float4(sb, sb, sb, 0.0);
                } else {
                    v0 = float4(in0 ? rv[r0].x : ins.p0.x, in1 ? rv[r1].x : ins.p0.y, in2 ? rv[r2].x : ins.p0.z, 1.0);
                    t0 = float4(in0 ? rt[r0].x : 0.0, in1 ? rt[r1].x : 0.0, in2 ? rt[r2].x : 0.0, 0.0);
                    b0 = float4(in0 ? rb[r0].x : 0.0, in1 ? rb[r1].x : 0.0, in2 ? rb[r2].x : 0.0, 0.0);
                }
                break;
            }
            case SVM_BUMP_HEIGHT: {
                h = in0 ? rv[r0].x : ins.p0.x;
                dhdT = in0 ? rt[r0].x : 0.0;
                dhdB = in0 ? rb[r0].x : 0.0;
                strength = in1 ? rv[r1].x : ins.p0.y;
                distance = in2 ? rv[r2].x : ins.p0.z;
                haveOut = true;
                v0 = float4(h, strength, distance, 1.0);
                break;
            }
            default:
                return false;
        }
        if (dst0 < SVM_REG_COUNT) { rv[dst0] = v0; rt[dst0] = t0; rb[dst0] = b0; }
        if (dst1 < SVM_REG_COUNT) { rv[dst1] = v1; rt[dst1] = t1; rb[dst1] = b1; }
    }
    return haveOut;
}
#endif  // RT_ENABLE_BUMP
