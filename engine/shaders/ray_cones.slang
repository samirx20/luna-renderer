// Luna v3 M2 §4: ray-cone texture LOD tracking (zero animation shimmer).
//
// Standard: Akenine-Möller et al., "Texture Level of Detail Strategies for Real-Time Ray Tracing" (Ray Tracing Gems I,
// ch. 20) and "Improved Shader and Texture Level of Detail Using Ray Cones" (JCGT 2021 / Ray Tracing Gems II, ch. 7),
// the method Falcor and UE5's path tracer use. A ray carries a cone (width W at its origin, spread angle gamma); at a
// hit W' = W + gamma * t, and the texture LOD is
//     lambda = Delta + log2|W'| - log2|n . d|,   Delta = 0.5 * log2(t_a / p_a)
// with t_a the texel-space and p_a the world-space triangle area. Anisotropic filtering uses the cone's footprint
// ellipse on the triangle plane mapped to UV (two gradient vectors for SampleGrad, so the 8x anisotropic sampler of
// M1-B filters sloped surfaces instead of blurring them with one isotropic LOD).
//
// Self-contained: includes nothing, every helper and constant is rc / RC_ prefixed so it can be included next to
// common.slang (which owns PI, packHalf2, ...). Integer-only half packing so the raster profile (LUNA_RASTER, no
// Float16 capability) can unpack it too.
//
// Units and conventions (all callers must follow):
//   - width: full cone diameter in world units (metres) at the current ray origin. Signed: a converging beam (thin
//     lens in front of its focus plane, concave mirrors) has negative width; every consumer uses |width|.
//   - spreadAngle: full cone angle in radians (not the half angle); width grows by spreadAngle per unit distance
//     (small-angle form, as in RTG). Signed like width; clamped to [-RC_MAX_SPREAD, RC_MAX_SPREAD].
//   - rayDir / geomNormal: world space, unit length (geomNormal is the triangle's geometric normal, either side).
//   - LOD: mip level, 0 = full resolution; returned clamped to [0, mipCount - 1], never NaN / Inf.
//   - UV gradients: in normalized UV units (what SampleGrad expects), the full footprint per axis, matching the
//     isotropic LOD (one pixel step of a raster ddx/ddy).
#pragma once

static const float RC_PI = 3.14159265358979323846;
static const float RC_HALF_PI = 1.57079632679489661923;
// Largest spread a cone may carry: a quarter turn. Wider footprints already select the last mip of any texture seen
// from a metre away; a bigger angle only feeds Infs into log2.
static const float RC_MAX_SPREAD = 1.57079632679489661923;
// Largest |width| kept (half precision max finite is 65504): a 60 km footprint is past every mip chain.
static const float RC_MAX_WIDTH = 60000.0;
// Grazing clamp for |n . d| (RTG II: the 1/cos term explodes at grazing angles; 0.05 ~= 87 degrees).
static const float RC_MIN_COS = 0.05;
// Spread of a cone leaving a diffuse bounce (a quarter turn: the GGX limit at roughness 1, see bsdfConeSpread).
static const float RC_DIFFUSE_SPREAD = 1.57079632679489661923;

struct RayCone {
    float width;        // full diameter (world units) at the ray origin, signed (see header)
    float spreadAngle;  // full cone angle (radians), signed
};

// ---------------------------------------------------------------------------------------------------------------
// NaN / Inf guards (a single bad hit must never poison the cone for the rest of the path)
// ---------------------------------------------------------------------------------------------------------------

float rcFinite(float x, float fallback) {
    return (isnan(x) || isinf(x)) ? fallback : x;
}

RayCone rcSanitize(RayCone c) {
    RayCone o;
    o.width = clamp(rcFinite(c.width, 0.0), -RC_MAX_WIDTH, RC_MAX_WIDTH);
    o.spreadAngle = clamp(rcFinite(c.spreadAngle, 0.0), -RC_MAX_SPREAD, RC_MAX_SPREAD);
    return o;
}

// ---------------------------------------------------------------------------------------------------------------
// Half packing (32 bits: lo = width, hi = spreadAngle). Integer-only IEEE binary16 conversion, round-to-nearest-even,
// out-of-range values saturate to +-65504 (never Inf), NaN packs as 0. Bit-exact against IEEE for every finite input.
// Precision: 11 significant bits (0.05 % relative); widths / spreads below 6e-8 flush through subnormals to 0, which
// only means "the finest mip" - the safe answer.
// ---------------------------------------------------------------------------------------------------------------

uint rcFloatToHalfBits(float f) {
    uint x = asuint(f);
    uint s = (x >> 16u) & 0x8000u;
    uint e = (x >> 23u) & 0xFFu;
    uint m = x & 0x7FFFFFu;
    if (e == 0xFFu) return (m != 0u) ? 0u : (s | 0x7BFFu);  // NaN -> 0, Inf -> max finite
    int he = int(e) - 112;                                  // rebias 127 -> 15
    if (he >= 31) return s | 0x7BFFu;
    if (he <= 0) {
        if (he < -10) return s;                             // below half's smallest subnormal: signed zero
        m |= 0x800000u;
        uint sh = uint(14 - he);                            // 14..24
        uint hm = m >> sh;
        uint rem = m & ((1u << sh) - 1u);
        uint halfway = 1u << (sh - 1u);
        if (rem > halfway || (rem == halfway && (hm & 1u) != 0u)) hm += 1u;
        return s | hm;                                      // a carry into bit 10 is the correct smallest normal
    }
    uint hm = m >> 13u;
    uint rem = m & 0x1FFFu;
    uint h = s | (uint(he) << 10u) | hm;
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u) != 0u)) h += 1u;  // carry may roll into the exponent: correct
    if ((h & 0x7FFFu) >= 0x7C00u) h = s | 0x7BFFu;          // rounded up to Inf: saturate
    return h;
}

float rcHalfBitsToFloat(uint h) {
    uint s = (h & 0x8000u) << 16u;
    uint e = (h >> 10u) & 0x1Fu;
    uint m = h & 0x3FFu;
    if (e == 0u) {
        float v = float(m) * 5.9604644775390625e-8;          // m * 2^-24
        return (s != 0u) ? -v : v;
    }
    if (e == 31u) return asfloat(s | 0x7F800000u | (m << 13u));
    return asfloat(s | ((e + 112u) << 23u) | (m << 13u));
}

uint packRayCone(RayCone c) {
    RayCone s = rcSanitize(c);
    return (rcFloatToHalfBits(s.width) & 0xFFFFu) | ((rcFloatToHalfBits(s.spreadAngle) & 0xFFFFu) << 16u);
}

RayCone unpackRayCone(uint packed) {
    RayCone c;
    c.width = rcHalfBitsToFloat(packed & 0xFFFFu);
    c.spreadAngle = rcHalfBitsToFloat(packed >> 16u);
    return rcSanitize(c);
}

// ---------------------------------------------------------------------------------------------------------------
// Primary cones
// ---------------------------------------------------------------------------------------------------------------

// Perspective camera. verticalFovRad: full vertical field of view; imageHeight: pixels.
// Pinhole (apertureRadius <= 0): width 0 at the eye, spread = the angle one pixel subtends at the image centre,
// atan(2 tan(fovY / 2) / H) (RTG I eq. 30).
// Thin lens (apertureRadius > 0, focusDist > 0, world units): the pixel's beam through the whole aperture. It starts
// as wide as the aperture (2a), converges to the pixel's in-focus footprint on the focus plane and diverges after it:
//     W(t) = -2a + (gamma + 2a / f) t
// which is exact on and beyond the focus plane (pixel footprint + defocus circle 2a (t - f) / f) and, taken as |W|,
// exact at the lens. In front of the focus plane |W| under-estimates the defocus circle (a sharper mip, never a
// blurrier one); the lens samples' Monte-Carlo integration supplies that blur, so in-focus texture stays sharp.
RayCone initCameraRayCone(float verticalFovRad, uint imageHeight, float apertureRadius, float focusDist) {
    float h = max(float(imageHeight), 1.0);
    float fov = clamp(rcFinite(verticalFovRad, 1.0), 1e-6, RC_PI - 1e-4);
    RayCone c;
    c.width = 0.0;
    c.spreadAngle = atan(2.0 * tan(fov * 0.5) / h);
    float a = rcFinite(apertureRadius, 0.0);
    float f = rcFinite(focusDist, 0.0);
    if (a > 0.0 && f > 1e-6) {
        c.width = -2.0 * a;
        c.spreadAngle += 2.0 * a / f;
    }
    return rcSanitize(c);
}

// Orthographic camera (no spread): orthoHeight = world-space height of the view, imageHeight in pixels.
RayCone initOrthoRayCone(float orthoHeight, uint imageHeight) {
    RayCone c;
    c.width = abs(rcFinite(orthoHeight, 0.0)) / max(float(imageHeight), 1.0);
    c.spreadAngle = 0.0;
    return rcSanitize(c);
}

// ---------------------------------------------------------------------------------------------------------------
// Propagation
// ---------------------------------------------------------------------------------------------------------------

// Move the cone hitT along the ray, then widen (or, signed, narrow) its spread by the surface's contribution at the
// hit: surfaceSpreadAngle = curvatureSpreadAngle(...) + bsdfConeSpread(...) for the bounce leaving the hit.
// The returned cone's width is the footprint AT the hit (the origin of the next segment).
RayCone propagateRayCone(RayCone cone, float hitT, float surfaceSpreadAngle) {
    RayCone c;
    float t = max(rcFinite(hitT, 0.0), 0.0);
    c.width = cone.width + cone.spreadAngle * t;
    c.spreadAngle = cone.spreadAngle + rcFinite(surfaceSpreadAngle, 0.0);
    return rcSanitize(c);
}

// Footprint at a hit without changing direction (for the LOD of the hit itself, before the bounce's spread is known).
float rayConeWidthAt(RayCone cone, float hitT) {
    float w = cone.width + cone.spreadAngle * max(rcFinite(hitT, 0.0), 0.0);
    return clamp(rcFinite(w, 0.0), -RC_MAX_WIDTH, RC_MAX_WIDTH);
}

// Extra spread from the BSDF lobe of the bounce (RTG II's roughness heuristic, alpha = roughness^2).
//   roughness: perceptual roughness [0, 1] (NaN treated as 1); isSpecular: 1 = the sample came from a specular /
//   glossy (or transmission) lobe, 0 = a diffuse lobe; fractional values blend (e.g. a lobe-selection probability).
// Glossy: the GGX microfacet slope spread is ~alpha, the reflected direction turns twice the normal, so the lobe's
// full angle is ~2 atan(alpha): 0 for a mirror, a quarter turn at roughness 1. Diffuse: RC_DIFFUSE_SPREAD (a cosine
// lobe; any texture seen after it is filtered hard, which is what removes secondary-bounce texture noise).
// Always in [0, RC_MAX_SPREAD].
float bsdfConeSpread(float roughness, float isSpecular) {
    float r = saturate(rcFinite(roughness, 1.0));
    float alpha = r * r;
    float glossy = 2.0 * atan(alpha);
    float k = saturate(rcFinite(isSpecular, 0.0));
    return clamp(lerp(RC_DIFFUSE_SPREAD, glossy, k), 0.0, RC_MAX_SPREAD);
}

// Signed mean curvature of a triangle from its vertex normals (RTG II ch. 7.4): per edge
// k_ij = dot(n_i - n_j, p_i - p_j) / |p_i - p_j|^2, averaged over the three edges. Positive = convex (normals fan
// out, cones widen after reflection), negative = concave, 0 = flat or a degenerate edge. World space; 1/world units.
// Normals need not be unit length (they are normalized here).
float triCurvatureEstimate(float3 p0, float3 p1, float3 p2, float3 n0, float3 n1, float3 n2) {
    float3 m0 = n0 * rsqrt(max(dot(n0, n0), 1e-20));
    float3 m1 = n1 * rsqrt(max(dot(n1, n1), 1e-20));
    float3 m2 = n2 * rsqrt(max(dot(n2, n2), 1e-20));
    float3 e01 = p0 - p1;
    float3 e12 = p1 - p2;
    float3 e20 = p2 - p0;
    float l01 = dot(e01, e01);
    float l12 = dot(e12, e12);
    float l20 = dot(e20, e20);
    float k = 0.0;
    float n = 0.0;
    if (l01 > 1e-20) { k += dot(m0 - m1, e01) / l01; n += 1.0; }
    if (l12 > 1e-20) { k += dot(m1 - m2, e12) / l12; n += 1.0; }
    if (l20 > 1e-20) { k += dot(m2 - m0, e20) / l20; n += 1.0; }
    return (n > 0.0) ? rcFinite(k / n, 0.0) : 0.0;
}

// Spread added by surface curvature across the footprint: the normal turns by ~curvature * |width| over the
// footprint. lobeScale: 2 for reflection (the reflected ray turns twice the normal), (1 - etaI / etaT) for refraction,
// 0 to ignore curvature. Signed (concave mirrors focus), clamped to [-RC_MAX_SPREAD, RC_MAX_SPREAD].
float curvatureSpreadAngle(float curvature, float coneWidthAtHit, float lobeScale) {
    float s = lobeScale * rcFinite(curvature, 0.0) * abs(rcFinite(coneWidthAtHit, 0.0));
    return clamp(rcFinite(s, 0.0), -RC_MAX_SPREAD, RC_MAX_SPREAD);
}

// ---------------------------------------------------------------------------------------------------------------
// Texture LOD
// ---------------------------------------------------------------------------------------------------------------

// Delta's geometry term: 0.5 * log2(uvArea / worldArea) of one triangle (texture size applied later, so one value
// serves every texture on the triangle). Positions in the same space as the hit (world), uv in normalized UV units.
// Degenerate triangles: worldArea is floored at 1e-12 and uvArea at 1e-20, so the result is always finite (a
// zero-UV-area triangle gives a very negative value -> LOD 0, the safe answer).
float computeTriUvAreaRatio(float3 p0, float3 p1, float3 p2, float2 uv0, float2 uv1, float2 uv2) {
    // both areas are |cross| / 2; the halves cancel in the ratio
    float worldArea = length(cross(p1 - p0, p2 - p0));
    float2 a = uv1 - uv0;
    float2 b = uv2 - uv0;
    float uvArea = abs(a.x * b.y - a.y * b.x);
    float r = 0.5 * log2(max(rcFinite(uvArea, 0.0), 1e-20) / max(rcFinite(worldArea, 0.0), 1e-12));
    return rcFinite(r, 0.0);
}

// Isotropic mip LOD (RTG I eq. 34):
//   lambda = triUvAreaLog2 + 0.5 * log2(texWidth * texHeight) + log2|W| - log2(max(|n . d|, RC_MIN_COS)) + lodBias
// cone: the cone whose width is the footprint AT the hit (propagateRayCone's result, or use rayConeWidthAt).
// texWidth / texHeight: mip-0 size in texels; mipCount: levels in the chain (>= 1); lodBias: added in mip levels.
// Returns [0, max(mipCount - 1, 0)], never NaN / Inf.
float computeRayConeLod(RayCone cone, float3 rayDir, float3 geomNormal, float triUvAreaLog2, float texWidth,
                        float texHeight, float mipCount, float lodBias) {
    float maxLod = max(rcFinite(mipCount, 1.0) - 1.0, 0.0);
    float w = abs(rcFinite(cone.width, 0.0));
    if (w <= 0.0) return 0.0;
    float cosT = abs(dot(rayDir, geomNormal));
    cosT = max(rcFinite(cosT, 1.0), RC_MIN_COS);
    float texels = max(rcFinite(texWidth, 1.0), 1.0) * max(rcFinite(texHeight, 1.0), 1.0);
    float lod = rcFinite(triUvAreaLog2, 0.0) + 0.5 * log2(texels) + log2(max(w, 1e-30)) - log2(cosT)
        + rcFinite(lodBias, 0.0);
    return clamp(rcFinite(lod, 0.0), 0.0, maxLod);
}

// The triangle's UV map as world-space gradients (LUNA-NEXT rank 11): for any vector v in the triangle's plane the UV
// changes by (dot(dUdP, v), dot(dVdP, v)). With barycentrics b1(v) = n.(v x e2) / A2 = v.(e2 x n) / A2 and
// b2(v) = n.(e1 x v) / A2 = v.(n x e1) / A2 (A2 = |e1 x e2|, n its unit normal):
//   dUdP = g1 du.x + g2 dv.x,  dVdP = g1 du.y + g2 dv.y,  g1 = (e2 x n) / A2,  g2 = (n x e1) / A2.
// e1 = p1 - p0, e2 = p2 - p0 (world); false (all zero) for a degenerate triangle.
bool rayConeUvJacobian(float3 e1, float3 e2, float2 uv0, float2 uv1, float2 uv2, out float3 n, out float3 dUdP,
                       out float3 dVdP) {
    n = float3(0.0, 0.0, 1.0);
    dUdP = float3(0.0, 0.0, 0.0);
    dVdP = float3(0.0, 0.0, 0.0);
    float3 nx = cross(e1, e2);
    float area2 = length(nx);                   // twice the triangle area
    if (!(area2 > 1e-20)) return false;
    n = nx / area2;
    float inv = 1.0 / area2;
    float3 g1 = cross(e2, n) * inv;
    float3 g2 = cross(n, e1) * inv;
    float2 du = uv1 - uv0;
    float2 dv = uv2 - uv0;
    dUdP = g1 * du.x + g2 * dv.x;
    dVdP = g1 * du.y + g2 * dv.y;
    return true;
}

// rayConeUvGradients from the UV map's gradients (rayConeUvJacobian) and the plane's unit normal n (either side):
// width = the cone's |width| at the hit (world). The footprint ellipse's major axis is the ray's projection on the
// plane stretched by 1 / |n . d| (grazing clamped like the LOD), the minor axis across it; each goes through the UV
// map. dUVdx = major, dUVdy = minor; zero width / map gives zero gradients (= mip 0).
void rayConeUvGradientsJ(float width, float3 rayDir, float3 n, float3 dUdP, float3 dVdP, float lodBias,
                         out float2 dUVdx, out float2 dUVdy) {
    dUVdx = float2(0.0, 0.0);
    dUVdy = float2(0.0, 0.0);
    float w = abs(rcFinite(width, 0.0));
    if (w <= 0.0) return;
    w *= exp2(clamp(rcFinite(lodBias, 0.0), -16.0, 16.0));

    // major axis: the ray's projection on the plane, stretched by 1/|n . d| (grazing clamped like the LOD)
    float cosT = max(abs(rcFinite(dot(rayDir, n), 1.0)), RC_MIN_COS);
    float3 a1 = rayDir - dot(rayDir, n) * n;
    float l1 = dot(a1, a1);
    if (l1 < 1e-12) {
        // head-on: any in-plane direction (the footprint is a circle)
        a1 = (abs(n.x) > 0.9) ? cross(n, float3(0.0, 1.0, 0.0)) : cross(n, float3(1.0, 0.0, 0.0));
        l1 = dot(a1, a1);
    }
    a1 *= rsqrt(l1);
    float3 a2 = cross(n, a1);                   // in plane, perpendicular to the ray: not stretched
    a1 *= w / cosT;
    a2 *= w;

    float2 gx = float2(dot(dUdP, a1), dot(dVdP, a1));
    float2 gy = float2(dot(dUdP, a2), dot(dVdP, a2));
    // keep the sampler's own maths finite (half-precision gradient paths on some GPUs saturate at 65504)
    dUVdx = clamp(float2(rcFinite(gx.x, 0.0), rcFinite(gx.y, 0.0)), float2(-65504.0), float2(65504.0));
    dUVdy = clamp(float2(rcFinite(gy.x, 0.0), rcFinite(gy.y, 0.0)), float2(-65504.0), float2(65504.0));
}

// Anisotropic UV gradients for SampleGrad (RTG II ch. 7.2.2, Falcor's computeAnisotropicEllipseAxes): the cone's
// footprint on the triangle plane is an ellipse whose minor axis (across the ray) is |W| and whose major axis (along
// the ray's projection on the plane) is |W| / |n . d|; both axes go through the triangle's barycentric map to UV.
//   cone: footprint AT the hit; rayDir: world, unit; p0..p2: the hit triangle's world positions; uv0..uv2: its UVs;
//   lodBias: mip levels (scales both gradients by 2^lodBias, as a LOD bias would).
// Outputs: dUVdx = the along-ray (major) axis in UV, dUVdy = the across-ray (minor) axis in UV. Their LOD for an
// isotropic footprint equals computeRayConeLod's; on sloped surfaces the 8x anisotropic sampler filters along the
// major axis at the minor axis's mip. Degenerate triangles / zero width give zero gradients (= mip 0).
void rayConeUvGradients(RayCone cone, float3 rayDir, float3 p0, float3 p1, float3 p2, float2 uv0, float2 uv1,
                        float2 uv2, float lodBias, out float2 dUVdx, out float2 dUVdy) {
    float3 n, dUdP, dVdP;
    if (!rayConeUvJacobian(p1 - p0, p2 - p0, uv0, uv1, uv2, n, dUdP, dVdP)) {
        dUVdx = float2(0.0, 0.0);
        dUVdy = float2(0.0, 0.0);
        return;
    }
    rayConeUvGradientsJ(cone.width, rayDir, n, dUdP, dVdP, lodBias, dUVdx, dUVdy);
}

// ---------------------------------------------------------------------------------------------------------------
// Procedural noise anti-aliasing (svm fBm): fade an octave out before it aliases.
// ---------------------------------------------------------------------------------------------------------------

// footprint: |W| expressed in the noise's coordinate units (world footprint * the texture-coordinate scale the
// node applies); octaveFrequency: that octave's frequency in cycles per coordinate unit.
// Returns the octave's weight: 1 while the footprint covers under a quarter period, 0 from half a period (Nyquist)
// on, smoothstep between - so octaves fade in and out smoothly as the camera moves, with no sparkle and no popping.
float rayConeOctaveWeight(float footprint, float octaveFrequency) {
    float x = abs(rcFinite(footprint, 0.0)) * abs(rcFinite(octaveFrequency, 0.0));
    return 1.0 - smoothstep(0.25, 0.5, x);
}

// Lines that repeat (a brick wall's mortar) under a pixel: how much of the `width` centred on `x` is open, where every
// `period` has a line `band` wide at each of its two ends. The exact box filter (the pulse train's integral, differenced),
// so a line thinner than the pixel keeps its true share. x: within its period (0..period), for precision.
float rayConeOpenShare(float x, float period, float band, float width) {
    float open = max(period - 2.0 * band, 0.0);
    float2 t = float2(x - 0.5 * width, x + 0.5 * width);
    float2 k = floor(t / period);
    float2 f = k * open + clamp(t - k * period - band, 0.0, open);
    return saturate((f.y - f.x) / max(width, 1e-9));
}
