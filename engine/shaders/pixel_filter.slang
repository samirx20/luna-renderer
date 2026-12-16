// Luna v3 M4 §4: importance-warped pixel filters + the deep-sample (deep EXR) per-pixel list hook.
//
// Self-contained include (no bindings, no includes); every internal name is pf / PF_ prefixed so it sits next to
// common.slang. Wiring (generateCameraRay's filter warp, the `rostrum:rt:deep_samples` buffer) is M4's integration.
//
// --- Pixel filters ----------------------------------------------------------------------------------------------
// Standard: pbrt-v4 film filtering by importance sampling ("filter importance sampling", Ernst et al. 2006): each
// camera sample's image-plane offset is drawn from the filter itself and the sample carries weight f(x) / p(x),
// normalized here to unit mean, so the film needs no splatting into neighbours and stays a plain per-pixel weighted
// average (accumulate weight * L and weight; resolve sum(wL) / sum(w)). Filters are separable products of one 1D
// filter per axis (pbrt's Gaussian / Mitchell / Triangle, Cycles' Blackman-Harris do the same); the 2D weight is the
// product of the two 1D weights.
//
// Offsets are in PIXELS from the pixel centre (add 0.5 + offset to the pixel index for the film position).
// filterWidth is in pixels; each filter's support:
//   BOX              [-0.5, 0.5] * width                   exact, weight 1
//   TENT             [-0.5, 0.5] * width                   exact inverse CDF, weight 1
//   GAUSSIAN         radius r = 0.5 * width, alpha = 2 / px^2: f(x) = exp(-2 x^2) - exp(-2 r^2) (pbrt's form, falls
//                    to 0 at the edge). x is drawn exactly from the truncated Gaussian exp(-2 x^2) on [-r, r]
//                    (erf / erf^-1); weight = f / p, unit mean, always > 0.
//   BLACKMAN_HARRIS  radius r = 0.5 * width (Cycles' convention; Cycles' default width 1.5):
//                    f(x) = 0.35875 - 0.48829 cos(2 pi t) + 0.14128 cos(4 pi t) - 0.01168 cos(6 pi t),
//                    t = x / width + 0.5. Drawn EXACTLY from f (tabulated CDF bracket + 3 safeguarded Newton steps on
//                    the analytic CDF: |CDF error| < 1e-6), so the exact importance weight f / p is the constant 1.
//   MITCHELL         Mitchell-Netravali B = C = 1/3 on [-1, 1] * width (the cubic's natural support [-2, 2] scaled
//                    to radius = width; pbrt-v4's default radius 2 = width 2). The filter has negative lobes
//                    (1.142857 < |x_natural| < 2), so x is drawn exactly from |f| (same tabulated + Newton inversion
//                    on its piecewise-quartic CDF) and the weight is the SIGNED importance weight
//                    sign(f(x)) * integral|f| / integral f = +-1.0699708 per axis (unit mean: E[w] = 1). 2D weights
//                    are therefore +-1.1448. Negative weights are correct and necessary (they are the sharpening);
//                    the film must accumulate them signed and resolve by sum(wL) / sum(w), never clamp w at 0.
// filterWidth <= 0 (or NaN) means point sampling at the centre: offset 0, weight 1. An unknown type is a box.
//
// --- Deep samples -----------------------------------------------------------------------------------------------
// Standard: OpenEXR deep data ("Interpreting OpenEXR Deep Pixels", Hillman): per pixel a front-to-back list of
// samples (Z, ZBack, A, premultiplied RGB); a pixel's flat colour is the front-to-back "over" of its samples. The
// list here holds up to DEEP_MAX_SAMPLES and never drops a sample: coincident samples merge, and a full list merges
// its two closest neighbours (over). The flattened alpha is always exactly 1 - prod(1 - a_i) of everything inserted;
// the flattened colour is exact while no merge happened, and after merges it differs only by the order of samples
// inside a merged depth range (over is not commutative) - the loss every K-limited deep list (EXR tidying) accepts.
#pragma once

static const uint PIXEL_FILTER_BOX = 0u;
static const uint PIXEL_FILTER_TENT = 1u;
static const uint PIXEL_FILTER_GAUSSIAN = 2u;
static const uint PIXEL_FILTER_BLACKMAN_HARRIS = 3u;
static const uint PIXEL_FILTER_MITCHELL = 4u;

static const float PF_PI = 3.14159265358979323846;
static const float PF_ONE_MINUS_EPS = 0.99999994;     // largest float below 1
static const float PF_GAUSS_ALPHA = 2.0;              // 1 / px^2
static const float PF_GAUSS_SQRT_ALPHA = 1.41421356237309504880;

// Blackman-Harris coefficients
static const float PF_BH_A0 = 0.35875;
static const float PF_BH_A1 = 0.48829;
static const float PF_BH_A2 = 0.14128;
static const float PF_BH_A3 = 0.01168;

// Mitchell-Netravali B = C = 1/3, natural units |x| in [0, 2]:
//   [0, 1]: k = 8/9 - 2 x^2 + 7/6 x^3          (> 0)
//   [1, 2]: k = 16/9 - 10/3 x + 2 x^2 - 7/18 x^3 = -(7/18) (x - 2)^2 (x - 8/7)  (> 0 below 8/7, < 0 above)
static const float PF_MITCHELL_ROOT = 1.14285714285714285714;     // 8/7
static const float PF_MITCHELL_HALF_ABS = 0.53498542274052478;    // integral_0^2 |k|  (integral_0^2 k = 0.5)
static const float PF_MITCHELL_ABS_WEIGHT = 1.06997084548104956;  // integral|k| / integral k over [-2, 2]

// Half-filter CDFs (normalized to 1 over s in [0, 1], s = |x| / radius) at s = k / 32, k = 0..32. Generated in
// float64 from the analytic CDFs below; they only bracket the root (the Newton steps use the analytic CDF), so their
// rounding never biases a sample.
static const uint PF_CDF_CELLS = 32u;
static const float PF_BH_CDF[33] = {
    0.0, 8.694615127e-02, 1.729270729e-01, 2.570069693e-01, 3.383075398e-01, 4.160333782e-01, 4.894935772e-01,
    5.581186315e-01, 6.214720049e-01, 6.792560317e-01, 7.313121391e-01, 7.776156772e-01, 8.182659219e-01,
    8.534720391e-01, 8.835359660e-01, 9.088332641e-01, 9.297930253e-01, 9.468778720e-01, 9.605649889e-01,
    9.713289747e-01, 9.796271141e-01, 9.858874657e-01, 9.904999557e-01, 9.938104735e-01, 9.961178008e-01,
    9.976730733e-01, 9.986813937e-01, 9.993051667e-01, 9.996687320e-01, 9.998639049e-01, 9.999560959e-01,
    9.999907592e-01, 1.0
};
static const float PF_MITCHELL_CDF[33] = {
    0.0, 1.035490749e-01, 2.053892140e-01, 3.039944967e-01, 3.980386557e-01, 4.863950768e-01, 5.681367990e-01,
    6.425365144e-01, 7.090665683e-01, 7.673989590e-01, 8.174053380e-01, 8.591570102e-01, 8.929249333e-01,
    9.191797183e-01, 9.385916294e-01, 9.520305838e-01, 9.605661520e-01, 9.653550546e-01, 9.672149187e-01,
    9.677984034e-01, 9.698808966e-01, 9.731098109e-01, 9.770240426e-01, 9.812290389e-01, 9.853967984e-01,
    9.892658704e-01, 9.926413554e-01, 9.953949051e-01, 9.974647219e-01, 9.988555596e-01, 9.996387229e-01,
    9.999520674e-01, 1.0
};

struct PixelFilterSample {
    float2 offset;  // pixels from the pixel centre
    float weight;   // unit-mean importance weight (signed for Mitchell)
};

// ---------------------------------------------------------------------------------------------------------------
// 1D pieces
// ---------------------------------------------------------------------------------------------------------------

float pfSafeU(float u) {
    return (isnan(u) || isinf(u)) ? 0.5 : clamp(u, 0.0, PF_ONE_MINUS_EPS);
}

// Tent on [-r, r] (pdf (r - |x|) / r^2): exact inverse CDF.
float pfSampleTent(float u, float r) {
    return (u < 0.5) ? r * (sqrt(2.0 * u) - 1.0) : r * (1.0 - sqrt(2.0 - 2.0 * u));
}

// erf, Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7).
float pfErf(float x) {
    float ax = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * ax);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
        * exp(-ax * ax);
    return (x < 0.0) ? -y : y;
}

// erf^-1 on (-1, 1), M. Giles, "Approximating the erfinv function" (GPU Computing Gems), single precision.
float pfErfInv(float x) {
    x = clamp(x, -PF_ONE_MINUS_EPS, PF_ONE_MINUS_EPS);
    float w = -log((1.0 - x) * (1.0 + x));
    float p;
    if (w < 5.0) {
        w = w - 2.5;
        p = 2.81022636e-08;
        p = 3.43273939e-07 + p * w;
        p = -3.5233877e-06 + p * w;
        p = -4.39150654e-06 + p * w;
        p = 0.00021858087 + p * w;
        p = -0.00125372503 + p * w;
        p = -0.00417768164 + p * w;
        p = 0.246640727 + p * w;
        p = 1.50140941 + p * w;
    } else {
        w = sqrt(w) - 3.0;
        p = -0.000200214257;
        p = 0.000100950558 + p * w;
        p = 0.00134934322 + p * w;
        p = -0.00367342844 + p * w;
        p = 0.00573950773 + p * w;
        p = -0.0076224613 + p * w;
        p = 0.00943887047 + p * w;
        p = 1.00167406 + p * w;
        p = 2.83297682 + p * w;
    }
    return p * x;
}

// pbrt-style Gaussian on [-r, r]: x ~ truncated exp(-alpha x^2) exactly; weight = f / p at unit mean.
float pfSampleGaussian(float u, float r, out float weight) {
    weight = 1.0;
    float ar2 = PF_GAUSS_ALPHA * r * r;
    float e = pfErf(r * PF_GAUSS_SQRT_ALPHA);
    float x = pfErfInv((2.0 * u - 1.0) * e) / PF_GAUSS_SQRT_ALPHA;
    x = clamp(x, -r, r);
    if (ar2 < 1e-4) return x;  // sub-0.01 px filter: f ~ g, weight 1 (avoids F's cancellation)
    float c = exp(-ar2);                                  // g(r), the subtracted edge value
    float G = sqrt(PF_PI / PF_GAUSS_ALPHA) * e;           // integral of g over [-r, r]
    float F = G - 2.0 * r * c;                            // integral of f = g - c
    float g = exp(-PF_GAUSS_ALPHA * x * x);
    weight = (F > 1e-12 && g > 1e-30) ? max(g - c, 0.0) / g * (G / F) : 1.0;
    return x;
}

// Blackman-Harris half filter in s = |x| / r: t = 0.5 + 0.5 s.
float pfBhPdf(float s) {
    float a = 2.0 * PF_PI * (0.5 + 0.5 * s);
    return PF_BH_A0 - PF_BH_A1 * cos(a) + PF_BH_A2 * cos(2.0 * a) - PF_BH_A3 * cos(3.0 * a);
}
// integral_0^s pdf(s') ds' (= 2 (C(0.5 + 0.5 s) - C(0.5)), C the window's antiderivative in t; C's sines vanish at
// t = 0.5 so the constant drops); total over [0, 1] = A0.
float pfBhCdf(float s) {
    float a = 2.0 * PF_PI * (0.5 + 0.5 * s);
    float c = PF_BH_A0 * (0.5 + 0.5 * s) - PF_BH_A1 * sin(a) / (2.0 * PF_PI) + PF_BH_A2 * sin(2.0 * a) / (4.0 * PF_PI)
        - PF_BH_A3 * sin(3.0 * a) / (6.0 * PF_PI);
    return 2.0 * (c - 0.5 * PF_BH_A0);
}

// Mitchell |k| in natural units x in [0, 2], and integral_0^x |k|.
float pfMitchellSigned(float x) {
    if (x < 1.0) return 8.0 / 9.0 + x * x * (-2.0 + x * (7.0 / 6.0));
    if (x < 2.0) return 16.0 / 9.0 + x * (-10.0 / 3.0 + x * (2.0 + x * (-7.0 / 18.0)));
    return 0.0;
}
float pfMitchellOuterInt(float x) {  // antiderivative of the [1, 2] polynomial
    return x * (16.0 / 9.0 + x * (-5.0 / 3.0 + x * (2.0 / 3.0 + x * (-7.0 / 72.0))));
}
float pfMitchellAbsCdf(float x) {
    float m1 = 8.0 / 9.0 - 2.0 / 3.0 + 7.0 / 24.0;  // integral over [0, 1]
    if (x <= 1.0) return x * (8.0 / 9.0 + x * x * (-2.0 / 3.0 + x * (7.0 / 24.0)));
    float at1 = pfMitchellOuterInt(1.0);
    float atR = pfMitchellOuterInt(PF_MITCHELL_ROOT);
    if (x <= PF_MITCHELL_ROOT) return m1 + pfMitchellOuterInt(x) - at1;
    return m1 + (atR - at1) - (pfMitchellOuterInt(min(x, 2.0)) - atR);
}

// Normalized half-filter CDF / pdf over s in [0, 1] for the tabulated filters (which: BH or MITCHELL).
float pfHalfCdf(uint which, float s) {
    if (which == PIXEL_FILTER_BLACKMAN_HARRIS) return pfBhCdf(s) / PF_BH_A0;
    return pfMitchellAbsCdf(2.0 * s) / PF_MITCHELL_HALF_ABS;
}
float pfHalfPdf(uint which, float s) {
    if (which == PIXEL_FILTER_BLACKMAN_HARRIS) return pfBhPdf(s) / PF_BH_A0;
    return 2.0 * abs(pfMitchellSigned(2.0 * s)) / PF_MITCHELL_HALF_ABS;
}
float pfCdfKnot(uint which, uint k) {
    return (which == PIXEL_FILTER_BLACKMAN_HARRIS) ? PF_BH_CDF[k] : PF_MITCHELL_CDF[k];
}

// Invert the half-filter CDF: s in [0, 1] with halfCdf(s) = u. Binary search of the 33-knot table brackets the root
// in a 1/32 cell (exact bracket: the CDF is monotone), linear interpolation starts Newton, and every step that would
// leave the bracket bisects instead. 3 steps: |CDF error| < 3e-6 for Mitchell, < 1e-9 for BH (float64 check);
// float32 evaluation limits both to ~1e-7.
float pfInvertHalfCdf(uint which, float u) {
    uint lo = 0u;
    uint hi = PF_CDF_CELLS;
    [unroll]
    for (uint i = 0u; i < 5u; i++) {  // log2(32)
        uint mid = (lo + hi) >> 1u;
        if (pfCdfKnot(which, mid) <= u) lo = mid; else hi = mid;
    }
    float c0 = pfCdfKnot(which, lo);
    float c1 = pfCdfKnot(which, lo + 1u);
    float sLo = float(lo) / float(PF_CDF_CELLS);
    float sHi = float(lo + 1u) / float(PF_CDF_CELLS);
    float s = sLo + (sHi - sLo) * ((c1 > c0) ? saturate((u - c0) / (c1 - c0)) : 0.5);
    [unroll]
    for (uint it = 0u; it < 3u; it++) {
        float g = pfHalfCdf(which, s) - u;
        if (g > 0.0) sHi = s; else sLo = s;
        float d = pfHalfPdf(which, s);
        float sn = (d > 1e-12) ? s - g / d : 0.5 * (sLo + sHi);
        if (!(sn >= sLo && sn <= sHi)) sn = 0.5 * (sLo + sHi);  // also catches NaN
        s = sn;
    }
    return saturate(s);
}

// Symmetric tabulated filter: u's half picks the side, the rest of u the radius fraction.
float pfSampleSymmetric(uint which, float u, float r) {
    float side = (u < 0.5) ? -1.0 : 1.0;
    float v = min(abs(2.0 * u - 1.0), 1.0);
    return side * r * pfInvertHalfCdf(which, v);
}

// One axis. Returns the offset in pixels and writes this axis' weight.
float pfSample1D(uint filterType, float width, float u, out float weight) {
    weight = 1.0;
    float r = 0.5 * width;
    if (filterType == PIXEL_FILTER_TENT) return pfSampleTent(u, r);
    if (filterType == PIXEL_FILTER_GAUSSIAN) return pfSampleGaussian(u, r, weight);
    if (filterType == PIXEL_FILTER_BLACKMAN_HARRIS) return pfSampleSymmetric(PIXEL_FILTER_BLACKMAN_HARRIS, u, r);
    if (filterType == PIXEL_FILTER_MITCHELL) {
        float x = pfSampleSymmetric(PIXEL_FILTER_MITCHELL, u, width);  // radius = width (support [-1, 1] * width)
        float xn = 2.0 * abs(x) / width;                                // natural units [0, 2]
        weight = (xn > PF_MITCHELL_ROOT) ? -PF_MITCHELL_ABS_WEIGHT : PF_MITCHELL_ABS_WEIGHT;
        return x;
    }
    return (u - 0.5) * width;  // box (and unknown types)
}

// filterType: PIXEL_FILTER_*; filterWidth: pixels (see the header for each filter's support); u: two uniform
// [0, 1) numbers (one per axis; QMC dimensions 0/1 of the camera sample). Returns the image-plane offset from the
// pixel centre in pixels and the separable unit-mean weight.
PixelFilterSample samplePixelFilter(uint filterType, float filterWidth, float2 u) {
    PixelFilterSample o;
    o.offset = float2(0.0, 0.0);
    o.weight = 1.0;
    if (!(filterWidth > 0.0) || isinf(filterWidth)) return o;
    float wx;
    float wy;
    o.offset.x = pfSample1D(filterType, filterWidth, pfSafeU(u.x), wx);
    o.offset.y = pfSample1D(filterType, filterWidth, pfSafeU(u.y), wy);
    o.weight = wx * wy;
    return o;
}

// ---------------------------------------------------------------------------------------------------------------
// Deep samples (`rostrum:rt:deep_samples`), front-to-back per pixel
// ---------------------------------------------------------------------------------------------------------------

static const uint DEEP_MAX_SAMPLES = 8u;

// std430: 32 bytes. zFront / zBack: camera-space distance along the view axis (the deep EXR Z / ZBack channels,
// world units, zBack >= zFront; equal for a hard surface). alpha: coverage [0, 1]. premulRgb: colour premultiplied
// by alpha (linear scene-referred).
struct DeepSample {
    float zFront;     // offset  0
    float zBack;      // offset  4
    float alpha;      // offset  8
    float _pad;       // offset 12
    float3 premulRgb; // offset 16 (16-aligned)
    float _pad2;      // offset 28
};

// std430: 16 + 8 * 32 = 272 bytes. samples[0 .. count - 1] are valid, sorted by zFront ascending.
struct DeepPixelList {
    uint count;
    uint _p0;
    uint _p1;
    uint _p2;
    DeepSample samples[DEEP_MAX_SAMPLES];
};

DeepSample deepMakeSample(float zFront, float zBack, float alpha, float3 premulRgb) {
    DeepSample s;
    s.zFront = zFront;
    s.zBack = max(zBack, zFront);
    s.alpha = alpha;
    s._pad = 0.0;
    s.premulRgb = premulRgb;
    s._pad2 = 0.0;
    return s;
}

// front over back (premultiplied): A = Af + (1 - Af) Ab, C = Cf + (1 - Af) Cb; the depth range spans both.
DeepSample deepOver(DeepSample front, DeepSample back) {
    float t = 1.0 - front.alpha;
    return deepMakeSample(min(front.zFront, back.zFront), max(front.zBack, back.zBack),
                          saturate(front.alpha + t * back.alpha), front.premulRgb + t * back.premulRgb);
}

// Merge-depth tolerance at a depth (relative 1e-4, absolute 1e-4 below 1 unit).
float deepEpsilon(float z) {
    return 1e-4 * max(1.0, abs(z));
}

// Insert one sample, keeping the list sorted front-to-back by zFront.
//   1. A sample within deepEpsilon(zFront) of an existing one merges into the nearest such sample (over, the
//      nearer zFront in front) - the same surface hit by several camera samples stays one deep sample.
//   2. Otherwise it is inserted in order.
//   3. With the list full, the two adjacent samples (the new one included) with the smallest zFront gap merge
//      (front over back) and the new one takes the freed place: nothing is ever dropped (flattened alpha stays exact,
//      colour exact up to ordering inside merged depth ranges, see the header).
// Inputs: NaN / Inf depths are ignored; alpha is clamped to [0, 1]; a sample with alpha 0 and no colour adds nothing
// and is ignored (alpha 0 with colour is kept: an additive / emissive sample).
void deepInsertSample(inout DeepPixelList list, float zFront, float zBack, float alpha, float3 premulRgb) {
    if (isnan(zFront) || isinf(zFront)) return;
    if (isnan(zBack) || isinf(zBack)) zBack = zFront;
    if (isnan(alpha)) return;
    if (any(isnan(premulRgb)) || any(isinf(premulRgb))) return;
    alpha = saturate(alpha);
    if (alpha <= 0.0 && all(premulRgb == float3(0.0, 0.0, 0.0))) return;
    DeepSample ns = deepMakeSample(zFront, zBack, alpha, premulRgb);
    uint count = min(list.count, DEEP_MAX_SAMPLES);

    // 1. nearest existing sample within epsilon
    float eps = deepEpsilon(zFront);
    uint nearIdx = DEEP_MAX_SAMPLES;
    float nearDz = 3.402823e38;
    for (uint i = 0u; i < count; i++) {
        float dz = abs(list.samples[i].zFront - zFront);
        if (dz <= eps && dz < nearDz) { nearIdx = i; nearDz = dz; }
    }
    if (nearIdx < DEEP_MAX_SAMPLES) {
        DeepSample cur = list.samples[nearIdx];
        list.samples[nearIdx] = (zFront < cur.zFront) ? deepOver(ns, cur) : deepOver(cur, ns);
        list.count = count;
        return;
    }

    // insertion position: first sample behind the new one (ties stay after existing samples)
    uint pos = count;
    for (uint i = 0u; i < count; i++) {
        if (list.samples[i].zFront > zFront) { pos = i; break; }
    }

    // 2. room left: shift the tail back one place
    if (count < DEEP_MAX_SAMPLES) {
        for (uint i = count; i > pos; i--) list.samples[i] = list.samples[i - 1u];
        list.samples[pos] = ns;
        list.count = count + 1u;
        return;
    }

    // 3. full: the virtual list is existing[0 .. pos-1], new, existing[pos .. 7] (9 samples). Find the adjacent pair
    // (k, k + 1) of that list with the smallest zFront gap.
    uint bestK = 0u;
    float bestGap = 3.402823e38;
    for (uint k = 0u; k < DEEP_MAX_SAMPLES; k++) {
        float za = (k < pos) ? list.samples[k].zFront : ((k == pos) ? zFront : list.samples[k - 1u].zFront);
        uint k1 = k + 1u;
        float zb = (k1 < pos) ? list.samples[k1].zFront : ((k1 == pos) ? zFront : list.samples[k1 - 1u].zFront);
        float gap = zb - za;
        if (gap < bestGap) { bestGap = gap; bestK = k; }
    }
    if (pos > 0u && bestK == pos - 1u) {
        // existing[pos - 1] over new
        list.samples[pos - 1u] = deepOver(list.samples[pos - 1u], ns);
    } else if (bestK == pos) {
        // new over existing[pos]
        list.samples[pos] = deepOver(ns, list.samples[pos]);
    } else if (bestK < pos) {
        // existing[j], existing[j + 1] merge (j + 1 < pos): close the gap up to pos - 1, new goes to pos - 1
        uint j = bestK;
        list.samples[j] = deepOver(list.samples[j], list.samples[j + 1u]);
        for (uint i = j + 1u; i + 1u < pos; i++) list.samples[i] = list.samples[i + 1u];
        list.samples[pos - 1u] = ns;
    } else {
        // virtual (bestK, bestK + 1) = existing[j], existing[j + 1] with j = bestK - 1 >= pos: merged lands at j + 1,
        // existing[pos .. j - 1] move back one, new goes to pos
        uint j = bestK - 1u;
        DeepSample merged = deepOver(list.samples[j], list.samples[j + 1u]);
        list.samples[j + 1u] = merged;
        for (uint i = j; i > pos; i--) list.samples[i] = list.samples[i - 1u];
        list.samples[pos] = ns;
    }
    list.count = DEEP_MAX_SAMPLES;
}

// Flatten (front-to-back over) - the value a deep-to-flat EXR conversion produces; rgb premultiplied, a = alpha.
float4 deepFlatten(DeepPixelList list) {
    float3 c = float3(0.0, 0.0, 0.0);
    float a = 0.0;
    uint count = min(list.count, DEEP_MAX_SAMPLES);
    for (uint i = 0u; i < count; i++) {
        float t = 1.0 - a;
        c += t * list.samples[i].premulRgb;
        a += t * list.samples[i].alpha;
    }
    return float4(c, saturate(a));
}

void deepClear(inout DeepPixelList list) {
    list.count = 0u;
    list._p0 = 0u;
    list._p1 = 0u;
    list._p2 = 0u;
}
