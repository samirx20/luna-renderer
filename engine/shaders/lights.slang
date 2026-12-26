// Physical UsdLux light evaluation & importance sampling (matching Cycles H19 light accounting)
// + Equirectangular HDRI alias-table importance sampling + Power Heuristic MIS
#pragma once
#include "common.slang"

float powerHeuristic(float pdfA, float pdfB) {
    float a2 = pdfA * pdfA;
    float b2 = pdfB * pdfB;
    return a2 / max(a2 + b2, 1e-12);
}

// The light's group among the ones the render writes, counted from 1 (0 = none of them: the rest)
uint lightGroupOf(uint lightIdx) {
    return uint(gLights[lightIdx].extra.z + 0.5) >> 2u;
}

// Direction -> equirectangular UV (+Y up, matching physical_sky.cpp / Cycles USD dome orientation)
// physical_sky.cpp encodes ph = u * 2*PI - PI/2 -> u = frac(atan2(z, x) / 2*PI + 0.25)
float2 dirToDomeUv(float3 d) {
    float rot = gCam.domeParams.x;
    float c = cos(rot), s = sin(rot);
    float3 dr = float3(c * d.x + s * d.z, d.y, -s * d.x + c * d.z);
    float phi = atan2(dr.z, dr.x); // [-PI, PI]
    float u = frac(phi / TWO_PI + 0.25);
    float v = acos(clamp(dr.y, -1.0, 1.0)) * INV_PI; // 0 = +Y zenith, 1 = -Y nadir
    return float2(u, v);
}

float3 domeUvToDir(float2 uv) {
    float phi = (uv.x - 0.25) * TWO_PI;
    float theta = uv.y * PI;
    float sinT = sin(theta);
    float3 dr = float3(sinT * cos(phi), cos(theta), sinT * sin(phi));
    float rot = -gCam.domeParams.x;
    float c = cos(rot), s = sin(rot);
    return normalize(float3(c * dr.x + s * dr.z, dr.y, -s * dr.x + c * dr.z));
}

// Dome radiance at an equirect UV (exact UsdLux intensity: 1.0 = HDR values directly).
float3 evalDomeUv(float2 uv) {
    bool furnace = (gCam.sceneParams.z & 1u) != 0u;
    if (furnace) return float3(1.0, 1.0, 1.0);
    float intensity = gCam.domeColorIntensity.w;
    if (intensity <= 0.0) return float3(0.0);
    float3 col = gCam.domeColorIntensity.rgb * intensity;
    bool hasTex = (gCam.sceneParams.z & 2u) != 0u;
    if (hasTex) {
        // The shared sampler REPEATs v too: clamp so the zenith / nadir rows never blend with the opposite pole
        // (dome_alias.rs weights a pixel by its own rows' neighbours only; a wrapped read is radiance it never saw)
        float texH = gCam.domeParams.w;
        if (texH > 0.0) uv.y = clamp(uv.y, 0.5 / texH, 1.0 - 0.5 / texH);
        col *= gDomeTex.SampleLevel(uv, 0.0).rgb;
    }
    return max(col, float3(0.0));
}

float3 evalDome(float3 dir) {
    bool furnace = (gCam.sceneParams.z & 1u) != 0u;
    if (furnace) return float3(1.0, 1.0, 1.0);
    bool hasTex = (gCam.sceneParams.z & 2u) != 0u;
    return evalDomeUv(hasTex ? dirToDomeUv(dir) : float2(0.0, 0.0));
}

// HDRI importance table (binding 7, built by the engine's dome_alias.rs), W x H = dome texture size, all u32:
//   [0, H)                  marginal alias table over rows: (prob q16) | (alias row << 16), prob = q / 65535
//   [H + y*W, H + (y+1)*W)  row y's conditional alias table over columns, same packing
//   [H + H*W + y*W + x]     asfloat: pmf(pixel) * W * H / (2 pi^2), the pixel's uv-density over 2 pi^2, so the
//                           solid-angle pdf of a direction in it is that / sin(theta)
// Sampling is O(1) (one alias pick per axis, Vose 1991 / PBRT-v4 AliasTable), domePdf is one read.
uint domeAliasPick(uint offset, uint n, float u, out float uRemap) {
    float un = u * float(n);
    uint i = min(uint(un), n - 1u);
    float f = min(un - float(i), 0.99999994);
    uint e = gDomeAlias[offset + i];
    float q = float(e & 0xFFFFu) * (1.0 / 65535.0);
    if (f < q) {
        uRemap = min(f / max(q, 1e-7), 0.99999994);
        return i;
    }
    uRemap = min((f - q) / max(1.0 - q, 1e-7), 0.99999994);
    return e >> 16u;
}

float domePixelDensity(uint W, uint H, uint x, uint y) {
    return asfloat(gDomeAlias[H + H * W + y * W + x]);
}

// PDF of sampling direction `dir` from the dome HDRI table (solid angle measure)
float domePdf(float3 dir) {
    bool hasTex = (gCam.sceneParams.z & 2u) != 0u;
    if (!hasTex || gCam.domeColorIntensity.w <= 0.0) {
        return 1.0 / (4.0 * PI);
    }
    uint W = uint(gCam.domeParams.z);
    uint H = uint(gCam.domeParams.w);
    if (W == 0u || H == 0u) return 1.0 / (4.0 * PI);

    float2 uv = dirToDomeUv(dir);
    uint x = min(uint(uv.x * float(W)), W - 1u);
    uint y = min(uint(uv.y * float(H)), H - 1u);
    // The dome rotates about +Y, so sin(theta) is the direction's own.
    float sinT = max(sqrt(max(1.0 - dir.y * dir.y, 0.0)), 1e-5);
    return domePixelDensity(W, H, x, y) / sinT;
}

// Sample a direction from the dome HDRI (alias tables), radiance read straight at the sampled UV
void sampleDome(float2 u, out float3 dir, out float3 radiance, out float pdf) {
    bool hasTex = (gCam.sceneParams.z & 2u) != 0u;
    uint W = uint(gCam.domeParams.z);
    uint H = uint(gCam.domeParams.w);
    if (!hasTex || W == 0u || H == 0u) {
        // Uniform sphere sampling
        float z = 1.0 - 2.0 * u.x;
        float r = sqrt(max(0.0, 1.0 - z * z));
        float phi = TWO_PI * u.y;
        dir = float3(r * cos(phi), z, r * sin(phi));
        radiance = evalDome(dir);
        pdf = 1.0 / (4.0 * PI);
        return;
    }

    float dy, dx;
    uint y = domeAliasPick(0u, H, u.y, dy);
    uint x = domeAliasPick(H + y * W, W, u.x, dx);
    float2 uv = float2((float(x) + dx) / float(W), (float(y) + dy) / float(H));
    dir = domeUvToDir(uv);
    radiance = evalDomeUv(uv);
    float sinT = max(sqrt(max(1.0 - dir.y * dir.y, 0.0)), 1e-5);
    pdf = max(domePixelDensity(W, H, x, y) / sinT, 1e-8);
}

// =====================================================================
// Luna v3 M3 production lighting: light linking, textured area lights / gobos, IES profiles, light portals
// =====================================================================

// How bright a sun's disc is at `f2`, the square of the distance from its centre (1 = the rim), over its mean: darker
// toward the rim by its u (iesParams.w), 1 - u (1 - sqrt(1 - f^2)), as the physical sky draws it.
float sunLimb(GpuLight l, float f2) {
    float u = l.iesParams.w;
    return (1.0 - u * (1.0 - sqrt(saturate(1.0 - f2)))) / (1.0 - u * (1.0 / 3.0));
}

// Light linking (Cycles light sets): a linked light (link.xy != 0) lights an instance only when the instance's
// lightMask shares a bit with it; an unlinked light lights everything. An instance no linked light names has no bit; bit 63
// is a linked light's that names nothing: no instance has it.
bool lightReachesInstance(GpuLight l, uint instIdx) {
    uint2 lm = l.link.xy;
    if ((lm.x | lm.y) == 0u) return true;
    uint4 im = gInstances[instIdx].linkMasks;
    return ((im.x & lm.x) | (im.y & lm.y)) != 0u;
}

// The same of a volume by its receiver set (GpuVolume.heat.z); one no linked light names (0) is lit by the unlinked alone.
bool lightReachesVolume(GpuLight l, uint set) {
    uint2 lm = l.link.xy;
    if ((lm.x | lm.y) == 0u) return true;
    return set != 0u && (((set < 32u ? lm.x : lm.y) >> (set & 31u)) & 1u) != 0u;
}

// The same of the world's fog, which has no name: lit by the unlinked lights and by those that only leave some things out
// (bit 0: core light_extras.cpp kTheRest).
bool lightReachesFog(GpuLight l) {
    return (l.link.x | l.link.y) == 0u || (l.link.x & 1u) != 0u;
}

// Shadow linking: the value a shadow ray toward light `lightIdx` carries (WfShadowRay.radAB.w, traceVisibilityEx):
// lightIdx + 1 when the light is shadow-linked, else 0 (every occluder blocks).
uint lightShadowLinkTag(uint lightIdx) {
    uint2 sm = gLights[lightIdx].link.zw;
    return ((sm.x | sm.y) != 0u) ? (lightIdx + 1u) : 0u;
}

// GPU binary light tree (Conty & Kulla 2018; gLightGrid words, gLightGrid[0] == 2 when built, [1] = root,
// [2] = local light count in it): the importance of node nodeIdx's lights seen from P, and a pick of one light
// (its global index) under startNode with its selection probability. Shared by the path tracer's NEE
// (wavefront.slang) and the viewport's ReSTIR DI candidates (restir_di.slang).
bool lightTreeBuilt() {
    return gLightGrid[0] == 2u && gLightGrid[2] > 0u;
}

float lightTreeImportance(float3 P, uint nodeIdx) {
    uint b = 8u + nodeIdx * 16u;
    float3 bmin = float3(asfloat(gLightGrid[b + 0u]), asfloat(gLightGrid[b + 1u]), asfloat(gLightGrid[b + 2u]));
    float energy = asfloat(gLightGrid[b + 3u]);
    float3 bmax = float3(asfloat(gLightGrid[b + 4u]), asfloat(gLightGrid[b + 5u]), asfloat(gLightGrid[b + 6u]));
    if (energy <= 0.0) return 1e-10;

    float3 center = 0.5 * (bmin + bmax);
    float3 halfExt = 0.5 * (bmax - bmin);
    float r2 = dot(halfExt, halfExt);
    float3 closest = clamp(P, bmin, bmax);
    float dClose2 = dot(P - closest, P - closest);
    float dCenter2 = dot(P - center, P - center);
    float d2 = max(dClose2, max(0.25 * r2, 0.04));

    float3 axis = float3(asfloat(gLightGrid[b + 8u]), asfloat(gLightGrid[b + 9u]), asfloat(gLightGrid[b + 10u]));
    float cosThetaO = asfloat(gLightGrid[b + 11u]);
    float cosThetaE = asfloat(gLightGrid[b + 12u]);

    float coneFactor = 1.0;
    if (cosThetaO > -0.999 || cosThetaE > -0.999) {
        // theta' = max(0, theta - theta_o - theta_u) without acos / asin / cos (Cycles light_tree.h): with
        // a = theta_o + theta_u, cos / sin of a and of theta - a come from the angle-sum identities.
        float sinThetaO = asfloat(gLightGrid[b + 15u]);
        float dLen = sqrt(max(dCenter2, 1e-8));
        float3 dirFromLight = (P - center) / dLen;
        float cosTheta = clamp(dot(axis, dirFromLight), -1.0, 1.0);
        float sinTheta = sqrt(max(1.0 - cosTheta * cosTheta, 0.0));
        float sinThetaU = min(sqrt(r2) / max(dLen, 1e-4), 1.0);
        float cosThetaU = sqrt(max(1.0 - sinThetaU * sinThetaU, 0.0));
        float cosA = cosThetaO * cosThetaU - sinThetaO * sinThetaU;
        float sinA = sinThetaO * cosThetaU + cosThetaO * sinThetaU;
        float cosPrime;
        if (sinA < 0.0 || cosTheta >= cosA) {
            cosPrime = 1.0; // a >= pi, or theta <= a: theta' = 0
        } else {
            cosPrime = cosTheta * cosA + sinTheta * sinA; // cos(theta - a), theta - a in (0, pi]
        }
        coneFactor = (cosPrime <= cosThetaE) ? 0.01 : max(cosPrime, 0.01);
    }
    return max(energy * coneFactor / d2, 1e-10);
}

bool lightTreePick(
    float3 pos,
    uint startNode,
    float uTree,
    out uint outLi,
    out float outPSelect
) {
    uint node = startNode;
    float pdf = 1.0;
    float u = clamp(uTree, 0.0, 0.99999994);
    for (uint depth = 0u; depth < 32u; ++depth) {
        uint b = 8u + node * 16u;
        uint child0 = gLightGrid[b + 7u];
        uint child1 = gLightGrid[b + 13u];
        if (child1 == 0xFFFFFFFFu) {
            outLi = child0;
            outPSelect = max(pdf, 1e-10);
            return true;
        }
        float wL = lightTreeImportance(pos, child0);
        float wR = lightTreeImportance(pos, child1);
        float pL = wL / max(wL + wR, 1e-12);
        if (u < pL) {
            u = clamp(u / max(pL, 1e-10), 0.0, 0.99999994);
            pdf *= pL;
            node = child0;
        } else {
            u = clamp((u - pL) / max(1.0 - pL, 1e-10), 0.0, 0.99999994);
            pdf *= (1.0 - pL);
            node = child1;
        }
    }
    outLi = 0u;
    outPSelect = 0.0;
    return false;
}

// One alias pick in a light-texture importance table (gLightTables words, dome_alias.rs build_light_alias).
uint lightAliasPick(uint offset, uint n, float u, out float uRemap) {
    float un = u * float(n);
    uint i = min(uint(un), n - 1u);
    float f = min(un - float(i), 0.99999994);
    uint e = gLightTables[offset + i];
    float q = float(e & 0xFFFFu) * (1.0 / 65535.0);
    if (f < q) {
        uRemap = min(f / max(q, 1e-7), 0.99999994);
        return i;
    }
    uRemap = min((f - q) / max(1.0 - q, 1e-7), 0.99999994);
    return e >> 16u;
}

// Samples a point of a textured light's unit UV square in proportion to the texture's luminance: uv and its area
// density over the unit square (1 = uniform). Table at gLightTables[off]: W, H, row table, column tables, densities.
float2 lightTexPick(uint off, float2 u, out float dens) {
    uint W = max(gLightTables[off], 1u);
    uint H = max(gLightTables[off + 1u], 1u);
    float dy, dx;
    uint y = lightAliasPick(off + 2u, H, u.y, dy);
    uint x = lightAliasPick(off + 2u + H + y * W, W, u.x, dx);
    dens = asfloat(gLightTables[off + 2u + H + H * W + y * W + x]);
    return float2((float(x) + dx) / float(W), (float(y) + dy) / float(H));
}

// The area density (over the unit square) the table samples uv with.
float lightTexDensity(uint off, float2 uv) {
    uint W = max(gLightTables[off], 1u);
    uint H = max(gLightTables[off + 1u], 1u);
    uint x = min(uint(saturate(uv.x) * float(W)), W - 1u);
    uint y = min(uint(saturate(uv.y) * float(H)), H - 1u);
    return asfloat(gLightTables[off + 2u + H + H * W + y * W + x]);
}

// The light texture's linear RGB at uv (1 without a texture).
float3 lightTexRgb(GpuLight l, float2 uv) {
    uint tex = l.texIes.x;
    if (tex == TEX_NONE) return float3(1.0);
    return max(sampleSparseTex(tex, uv, 0.0).rgb, float3(0.0));
}

// A spot's gobo: the texture projected over the cone. emitDir = unit direction from the light to the lit point;
// the cone's edge is the image's inscribed circle (u along the light's +X, v along +Y). 1 without a gobo.
float3 spotGoboRgb(GpuLight l, float3 emitDir) {
    if (l.texIes.x == TEX_NONE || (l.texIes.w & 1u) == 0u) return float3(1.0);
    float3 axis = normalize(l.dirIntensity.xyz);
    float lz = dot(emitDir, axis);
    if (lz <= 1e-4) return float3(0.0);
    float cosOuter = clamp(l.bitangentHeight.w, -0.999, 0.9999);
    float tanOuter = sqrt(max(1.0 - cosOuter * cosOuter, 1e-8)) / max(cosOuter, 1e-4);
    float2 p = float2(dot(emitDir, l.tangentWidth.xyz), dot(emitDir, l.bitangentHeight.xyz)) / (lz * tanOuter);
    float2 uv = 0.5 + 0.5 * p;
    if (any(uv < 0.0) || any(uv > 1.0)) return float3(0.0);
    return lightTexRgb(l, uv);
}

// IES photometric profile (hydra light.cpp RtIesProfile: 181 rows theta 0..180 deg from the light's -Z, 72 columns
// phi 0..355 deg from +X towards +Y, peak 1) x the light's IES multiplier; 1 without a profile. emitDir = unit
// direction from the light to the lit point. shaping:ies:angleScale s scales theta: theta_ies = theta * (1 + s)
// (s > 0 narrows the beam, s < 0 widens it).
float iesFactor(GpuLight l, float3 emitDir) {
    uint tex = l.texIes.z;
    if (tex == TEX_NONE) return 1.0;
    float3 axis = normalize(l.dirIntensity.xyz);
    float thetaDeg = acos(clamp(dot(emitDir, axis), -1.0, 1.0)) * (180.0 / PI);
    thetaDeg *= max(1.0 + l.iesParams.y, 0.01);
    if (thetaDeg > 180.0) return 0.0;
    float phi = atan2(dot(emitDir, l.bitangentHeight.xyz), dot(emitDir, l.tangentWidth.xyz));
    float phiDeg = ((phi < 0.0) ? (phi + TWO_PI) : phi) * (180.0 / PI);
    float2 uv = float2((phiDeg / 5.0 + 0.5) / 72.0, (thetaDeg + 0.5) / 181.0);
    return max(sampleSparseTex(tex, uv, 0.0).r, 0.0) * max(l.iesParams.x, 0.0);
}

struct LightSample {
    float3 dir;        // unit direction from shading point toward light
    float dist;        // distance to light (1e20 for distant/dome)
    float3 radiance;   // emitted radiance Le arriving along dir
    float pdf;         // solid-angle PDF
    bool isDelta;
    bool isDome;
    bool isDistant;
    bool castShadow;
    float3 lightPos;
    // the light surface's normal at lightPos (local lights; zero for distant / dome) and whether it emits both ways:
    // ReSTIR DI keeps its samples in area measure with them (restir_di.slang evalDiTarget)
    float3 lightNormal;
    bool twoSided;
};

// Urena et al. (EGSR 2013) Spherical Rectangle Solid-Angle Helper
float rectSolidAngle(float3 P, float3 center, float3 ex, float3 ey, float W, float H) {
    float3 s = center - ex * (0.5 * W) - ey * (0.5 * H);
    float3 ez = normalize(cross(ex, ey));
    float3 d = s - P;
    float z0 = dot(d, ez);
    if (z0 > 0.0) { ez = -ez; z0 = -z0; }
    if (abs(z0) < 1e-4) return 0.0;
    float x0 = dot(d, ex);
    float y0 = dot(d, ey);
    float x1 = x0 + W;
    float y1 = y0 + H;
    float3 v00 = float3(x0, y0, z0);
    float3 v10 = float3(x1, y0, z0);
    float3 v11 = float3(x1, y1, z0);
    float3 v01 = float3(x0, y1, z0);
    float3 n0 = normalize(cross(v00, v10));
    float3 n1 = normalize(cross(v10, v11));
    float3 n2 = normalize(cross(v11, v01));
    float3 n3 = normalize(cross(v01, v00));
    float g0 = acos(clamp(-dot(n0, n1), -1.0, 1.0));
    float g1 = acos(clamp(-dot(n1, n2), -1.0, 1.0));
    float g2 = acos(clamp(-dot(n2, n3), -1.0, 1.0));
    float g3 = acos(clamp(-dot(n3, n0), -1.0, 1.0));
    return max(g0 + g1 + g2 + g3 - TWO_PI, 0.0);
}

bool sampleRectSolidAngle(float3 P, float3 center, float3 ex, float3 ey, float W, float H, float2 u, out float3 sampleP, out float solidAngle) {
    float3 s = center - ex * (0.5 * W) - ey * (0.5 * H);
    float3 ez = normalize(cross(ex, ey));
    float3 d = s - P;
    float z0 = dot(d, ez);
    if (z0 > 0.0) { ez = -ez; z0 = -z0; }
    if (abs(z0) < 1e-4) { sampleP = center; solidAngle = 0.0; return false; }
    float x0 = dot(d, ex);
    float y0 = dot(d, ey);
    float x1 = x0 + W;
    float y1 = y0 + H;
    float3 v00 = float3(x0, y0, z0);
    float3 v10 = float3(x1, y0, z0);
    float3 v11 = float3(x1, y1, z0);
    float3 v01 = float3(x0, y1, z0);
    float3 n0 = normalize(cross(v00, v10));
    float3 n1 = normalize(cross(v10, v11));
    float3 n2 = normalize(cross(v11, v01));
    float3 n3 = normalize(cross(v01, v00));
    float g0 = acos(clamp(-dot(n0, n1), -1.0, 1.0));
    float g1 = acos(clamp(-dot(n1, n2), -1.0, 1.0));
    float g2 = acos(clamp(-dot(n2, n3), -1.0, 1.0));
    float g3 = acos(clamp(-dot(n3, n0), -1.0, 1.0));
    solidAngle = g0 + g1 + g2 + g3 - TWO_PI;
    if (!(solidAngle > 1e-5)) { sampleP = center; solidAngle = 0.0; return false; }

    float b0 = n0.z;
    float b1 = n2.z;
    float k = TWO_PI - g2 - g3;
    float au = u.x * solidAngle + k;
    float sinAu = sin(au);
    if (abs(sinAu) < 1e-6) sinAu = (sinAu >= 0.0) ? 1e-6 : -1e-6;
    float fu = (cos(au) * b0 - b1) / sinAu;
    float cu = clamp((fu > 0.0 ? 1.0 : -1.0) / sqrt(max(fu * fu + b0 * b0, 1e-8)), -1.0, 1.0);
    float xu = clamp(-(cu * z0) / max(sqrt(max(1.0 - cu * cu, 0.0)), 1e-7), x0, x1);
    float d2 = sqrt(xu * xu + z0 * z0);
    float h0 = y0 / sqrt(max(d2 * d2 + y0 * y0, 1e-8));
    float h1 = y1 / sqrt(max(d2 * d2 + y1 * y1, 1e-8));
    float hv = h0 + u.y * (h1 - h0);
    float hv2 = hv * hv;
    float yv = (hv2 < 0.999999) ? (hv * d2 / sqrt(max(1.0 - hv2, 1e-7))) : y1;
    yv = clamp(yv, y0, y1);
    sampleP = P + ex * xu + ey * yv + ez * z0;
    return all(isfinite(sampleP));
}

// ---- Light portals (Bitterli-style window guiding; spherical-rectangle sampling, Urena et al. 2013) ----
// Table (renderer.rs, GpuPortal) at gLightGrid[gCam.aovSlots5.z], gCam.aovSlots5.w entries of 12 words: centre xyz,
// ex xyz, ey xyz (unit), width, height, pad. A portal faces its -Z (ex x ey points outside); a point is inside the
// room when it lies behind that plane. The portal technique picks one of the portals the point sees uniformly and
// samples it by solid angle; mixed one-sample with the dome's own table (PORTAL_MIX to the portals).
static const float PORTAL_MIX = 0.75;

struct PortalRect {
    float3 c;
    float3 ex;
    float3 ey;
    float W;
    float H;
};

PortalRect loadPortal(uint i) {
    uint o = gCam.aovSlots5.z + i * 12u;
    PortalRect r;
    r.c = float3(asfloat(gLightGrid[o + 0u]), asfloat(gLightGrid[o + 1u]), asfloat(gLightGrid[o + 2u]));
    r.ex = float3(asfloat(gLightGrid[o + 3u]), asfloat(gLightGrid[o + 4u]), asfloat(gLightGrid[o + 5u]));
    r.ey = float3(asfloat(gLightGrid[o + 6u]), asfloat(gLightGrid[o + 7u]), asfloat(gLightGrid[o + 8u]));
    r.W = asfloat(gLightGrid[o + 9u]);
    r.H = asfloat(gLightGrid[o + 10u]);
    return r;
}

uint portalCount() {
    // every portal the table holds (renderer.rs writes them all; no count cap)
    return (gCam.aovSlots5.z != 0u) ? gCam.aovSlots5.w : 0u;
}

// The portal's solid angle seen from P, 0 when P is not inside (behind the portal's plane) or it is too small.
float portalSolidAngle(PortalRect r, float3 P) {
    float3 n = cross(r.ex, r.ey);
    if (dot(P - r.c, n) >= -1e-4) return 0.0;
    float sa = rectSolidAngle(P, r.c, r.ex, r.ey, r.W, r.H);
    return (sa > 1e-5) ? sa : 0.0;
}

// The portal technique's solid-angle pdf of dir from P (0 when no portal is seen or dir passes through none).
float portalPdf(float3 P, float3 dir, out uint nSeen) {
    nSeen = 0u;
    float sum = 0.0;
    uint n = portalCount();
    for (uint i = 0u; i < n; ++i) {
        PortalRect r = loadPortal(i);
        float sa = portalSolidAngle(r, P);
        if (sa <= 0.0) continue;
        nSeen += 1u;
        float3 nz = cross(r.ex, r.ey);
        float dn = dot(dir, nz);
        if (dn <= 1e-6) continue;
        float t = dot(r.c - P, nz) / dn;
        if (t <= 0.0) continue;
        float3 q = P + dir * t - r.c;
        if (abs(dot(q, r.ex)) <= 0.5 * r.W && abs(dot(q, r.ey)) <= 0.5 * r.H) sum += 1.0 / sa;
    }
    return (nSeen > 0u) ? (sum / float(nSeen)) : 0.0;
}

// The dome's NEE pdf at P with portals mixed in (the plain domePdf when P sees no portal).
float domePortalMixPdf(float3 P, float3 dir) {
    if (portalCount() == 0u) return domePdf(dir);
    uint nSeen;
    float pp = portalPdf(P, dir, nSeen);
    if (nSeen == 0u) return domePdf(dir);
    return PORTAL_MIX * pp + (1.0 - PORTAL_MIX) * domePdf(dir);
}

// Dome NEE sample at P through the portals (one-sample mixture with the dome's own table); pdf = the mixture's.
void sampleDomePortalMix(float3 P, float2 u, out float3 dir, out float3 radiance, out float pdf) {
    uint n = portalCount();
    if (n == 0u) {
        sampleDome(u, dir, radiance, pdf);
        return;
    }
    uint nSeen = 0u;
    for (uint i = 0u; i < n; ++i) {
        if (portalSolidAngle(loadPortal(i), P) > 0.0) nSeen += 1u;
    }
    if (nSeen == 0u) {
        sampleDome(u, dir, radiance, pdf);
        return;
    }
    if (u.x < PORTAL_MIX) {
        // portal technique: the k-th seen portal, uniformly
        float ux = u.x / PORTAL_MIX * float(nSeen);
        uint k = min(uint(ux), nSeen - 1u);
        float2 uu = float2(min(ux - float(k), 0.99999994), u.y);
        uint seen = 0u;
        dir = float3(0.0, 1.0, 0.0);
        for (uint i = 0u; i < n; ++i) {
            PortalRect r = loadPortal(i);
            if (portalSolidAngle(r, P) <= 0.0) continue;
            if (seen == k) {
                float3 sp;
                float sa;
                if (!sampleRectSolidAngle(P, r.c, r.ex, r.ey, r.W, r.H, uu, sp, sa)) {
                    radiance = float3(0.0);
                    pdf = 1.0;
                    return;
                }
                dir = normalize(sp - P);
                break;
            }
            seen += 1u;
        }
        radiance = evalDome(dir);
    } else {
        float3 dRad;
        float dPdf;
        sampleDome(float2((u.x - PORTAL_MIX) / (1.0 - PORTAL_MIX), u.y), dir, dRad, dPdf);
        radiance = dRad;
    }
    uint ns;
    pdf = max(PORTAL_MIX * portalPdf(P, dir, ns) + (1.0 - PORTAL_MIX) * domePdf(dir), 1e-8);
}


// Physical honeycomb/eggcrate grid falloff (exact tangent occlusion matching Cycles area_light_spread_attenuation):
// max(0, 1 - tan(theta) / tan(half_spread)), 1.0 when spreadCos <= 0.001 (180 deg diffuse).
float evalAreaSpread(float cosL, float spreadCos) {
    if (spreadCos <= 0.001) return 1.0;
    if (cosL <= spreadCos) return 0.0;
    float tanHalf = sqrt(max(0.0, 1.0 - spreadCos * spreadCos)) / max(spreadCos, 1e-4);
    float tanTheta = sqrt(max(0.0, 1.0 - cosL * cosL)) / max(cosL, 1e-4);
    return saturate(1.0 - tanTheta / max(tanHalf, 1e-4));
}

// The cells a glowing triangle is cut into (glow.rs `cell`), n along each side: a point (its weights of the second and third
// corner) to its cell, and a cell with a point in it (b, the same weights in the cell) to the triangle's. Row i runs beside
// the side from the first corner to the third; the cells in it point one way and the other by turns.
static const uint GLOW_BY_PICTURE = 0x100u;  // glow.rs GlowShape::table[0]
uint glowCell(float2 b, uint n) {
    float2 at = saturate(b) * float(n);
    uint i = min(uint(at.x), n - 1u);
    uint j = min(uint(at.y), n - 1u - i);
    bool turned = (at.x - float(i)) + (at.y - float(j)) > 1.0 && i + j + 1u < n;
    return 2u * n * i - i * i + 2u * j + (turned ? 1u : 0u);
}
float2 glowCellPoint(uint cell, uint n, float2 b) {
    // after i rows (n - i)^2 cells are left
    uint i = min(uint(max(float(n) - sqrt(float(n * n - cell)), 0.0)), n - 1u);
    if (cell < 2u * n * i - i * i) i -= 1u;
    else if (i + 1u < n && cell >= 2u * n * (i + 1u) - (i + 1u) * (i + 1u)) i += 1u;
    uint k = cell - (2u * n * i - i * i);
    float2 at = float2(float(i), float(k >> 1u));
    return ((k & 1u) != 0u ? at + 1.0 - b : at + b) / float(n);
}

// How much denser than evenly over the whole mesh emissiveMeshSamplePointUv draws points round this one (1 without a
// picture): a light sample's pdf and a ray's that meets the mesh there (MIS) take the same.
float emissiveMeshDensity(GpuLight l, uint tri, float2 bary) {
    uint table = asuint(l.tangentWidth.w);
    uint head = gLightTables[table];
    if ((head & GLOW_BY_PICTURE) == 0u) return 1.0;
    uint n = 1u << (head & 0xFFu);
    uint cells = asuint(l.bitangentHeight.w) * n * n;
    return max(asfloat(gLightTables[table + 1u + cells + tri * n * n + glowCell(bary, n)]), 1e-6);
}

// A point on an emissive mesh light (GpuLight LIGHT_EMISSIVE_MESH): the triangle, or the cell of one that glows by a
// picture, from the mesh's table of shares (glow.rs; u.x, remapped), then a uniform point on it (u.y). lNorm = the
// triangle's geometric normal, uv = the point's interpolated primary UV (uv0), matId = the instance's material (its
// emission texture, texIds1.x), dens = emissiveMeshDensity there.
bool emissiveMeshSamplePointUv(GpuLight l, float2 u, out float3 sampleP, out float3 lNorm, out float2 uv, out uint matId,
                               out float dens) {
    sampleP = float3(0.0);
    lNorm = float3(0.0, 1.0, 0.0);
    uv = float2(0.0);
    matId = 0u;
    dens = 1.0;
    uint table = asuint(l.tangentWidth.w);
    uint triCnt = asuint(l.bitangentHeight.w);
    uint instIdx = asuint(l.extra.x);
    if (triCnt == 0u) return false;
    uint head = gLightTables[table];
    uint side = 1u << (head & 0xFFu);
    uint cells = triCnt * side * side;
    uint cdfOff = table + 1u;

    // binary search in the shares of the mesh's light
    uint lo = 0u;
    uint hi = cells - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (asfloat(gLightTables[cdfOff + mid]) < u.x) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    float c0 = (lo > 0u) ? asfloat(gLightTables[cdfOff + lo - 1u]) : 0.0;
    float c1 = asfloat(gLightTables[cdfOff + lo]);
    if ((head & GLOW_BY_PICTURE) != 0u) dens = max(asfloat(gLightTables[cdfOff + cells + lo]), 1e-6);
    uint tri = lo / (side * side);
    // Exact conditional remap preserves full 2D Sobol QMC stratification on the selected triangle!
    float u0 = clamp((u.x - c0) / max(c1 - c0, 1e-8), 0.0, 0.99999994);
    float u1 = u.y;

    GpuInstance inst = gInstances[instIdx];
    matId = inst.materialIndex;
    uint i0 = gIndices[inst.indexOffset + tri * 3u + 0u];
    uint i1 = gIndices[inst.indexOffset + tri * 3u + 1u];
    uint i2 = gIndices[inst.indexOffset + tri * 3u + 2u];
    float3 p0 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, gVertices[inst.vertexOffset + i0].pos);
    float3 p1 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, gVertices[inst.vertexOffset + i1].pos);
    float3 p2 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, gVertices[inst.vertexOffset + i2].pos);
    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float3 cr = cross(e1, e2);
    float crLen = length(cr);
    if (crLen <= 1e-8) return false;
    lNorm = cr / crLen;

    float su0 = sqrt(clamp(u0, 0.0, 1.0));
    float2 b = float2(1.0 - su0, u1 * su0);
    if (side > 1u) b = glowCellPoint(lo % (side * side), side, b);
    float b1 = b.x;
    float b2 = b.y;
    sampleP = p0 + e1 * b1 + e2 * b2;
    uv = gVertices[inst.vertexOffset + i0].uv0 * (1.0 - b1 - b2)
       + gVertices[inst.vertexOffset + i1].uv0 * b1
       + gVertices[inst.vertexOffset + i2].uv0 * b2;
    return true;
}

bool emissiveMeshSamplePoint(GpuLight l, float2 u, out float3 sampleP, out float3 lNorm) {
    float2 uv;
    uint matId;
    float dens;
    return emissiveMeshSamplePointUv(l, u, sampleP, lNorm, uv, matId, dens);
}

// An emissive mesh light's radiance at a sampled point: the material's emission colour times its emission texture
// (bsdf.slang evalMaterial), as much of it as its opacity texture leaves there, so the light sample matches what a BSDF ray
// that hits the same point adds (exact MIS, no double count). Untextured: the stored colour (GpuLight.colorArea.rgb).
float3 emissiveMeshRadiance(GpuLight l, float2 uv, uint matId) {
    GpuMaterial mat = gMaterials[matId];
    float there = l.dirIntensity.w;
    if (mat.texIds1.y != TEX_NONE) {
        float2 ouv;
        uint otex = matSlotTex(mat.texIds1.y, mat.udimTables.x, uv, ouv);
        float4 tex = sampleSparseTex(otex, ouv, 0.0);
        float alpha = saturate(mat.baseColorAlpha.a * ((mat.texIds1.z & 2u) != 0u ? tex.r : tex.a));
        float thresh = mat.sheenParams.z;
        there *= thresh > 0.0 ? (alpha >= thresh ? 1.0 : 0.0) : alpha;
    }
    if (mat.texIds1.x != TEX_NONE) {
        return max(sampleSparseTex(mat.texIds1.x, uv, 0.0).rgb * mat.emissionStrength.rgb, float3(0.0)) * there;
    }
    return l.colorArea.rgb * there;
}

// Sample a specific analytic or emissive-triangle light index at world point `P`
bool sampleAnalyticLight(uint lightIdx, float3 P, float2 u, out LightSample ls) {
    ls = (LightSample)0;
    GpuLight l = gLights[lightIdx];
    uint ltype = asuint(l.posType.w);
    float3 Lcol = l.colorArea.rgb;
    float intensity = l.dirIntensity.w;
    uint lflags = uint(l.extra.z + 0.5);
    bool normalizeArea = (lflags & 1u) != 0u;
    ls.castShadow = (lflags & 2u) == 0u;

    if (ltype == LIGHT_DISTANT) {
        // Distant / Sun light: shines along l.dirIntensity.xyz, so toward-light is -dir
        float3 toSun = normalize(-l.dirIntensity.xyz);
        float halfAngle = max(l.extra.w * 0.5, 0.0);
        if (halfAngle > 1e-4) {
            float cosMax = cos(halfAngle);
            float cosTheta = 1.0 - u.x * (1.0 - cosMax);
            float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
            float phi = TWO_PI * u.y;
            float3 t, b;
            buildOnb(toSun, t, b);
            ls.dir = normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + toSun * cosTheta);
            float omega = TWO_PI * (1.0 - cosMax);
            // UsdLux DistantLight: intensity = irradiance on facing surface -> radiance = intensity / omega
            // (u.x is the share of the disc's area within this direction's ring: the square of its distance from the centre)
            ls.radiance = Lcol * (intensity / max(omega, 1e-8) * sunLimb(l, u.x));
            ls.pdf = 1.0 / max(omega, 1e-8);
            ls.isDelta = false;
        } else {
            ls.dir = toSun;
            ls.radiance = Lcol * intensity;
            ls.pdf = 1.0;
            ls.isDelta = true;
        }
        ls.dist = 1e20;
        ls.isDistant = true;
        ls.lightPos = ls.dir;
        return true;
    }

    if (ltype == LIGHT_RECT) {
        float W = l.tangentWidth.w;
        float H = l.bitangentHeight.w;
        float area = max(W * H, 1e-8);
        float3 ex = l.tangentWidth.xyz;
        float3 ey = l.bitangentHeight.xyz;
        float3 sampleP;
        float solidAngle = 0.0;
        bool usedSolidAngle = false;
        float texDens = 1.0;
        uint texTab = l.texIes.y;
        float2 luv;
        if (texTab != 0u) {
            // M3 textured panel: the texture's own luminance picks the point (area density texDens / area)
            luv = lightTexPick(texTab, u, texDens);
            sampleP = l.posType.xyz + ex * ((luv.x - 0.5) * W) + ey * ((luv.y - 0.5) * H);
        } else {
            usedSolidAngle = sampleRectSolidAngle(P, l.posType.xyz, ex, ey, W, H, u, sampleP, solidAngle);
            if (!usedSolidAngle) {
                sampleP = l.posType.xyz + ex * ((u.x - 0.5) * W) + ey * ((u.y - 0.5) * H);
            }
            float3 lp = sampleP - l.posType.xyz;
            luv = float2(dot(lp, ex) / max(W, 1e-8) + 0.5, dot(lp, ey) / max(H, 1e-8) + 0.5);
        }
        float3 toL = sampleP - P;
        float dist2 = dot(toL, toL);
        float dist = sqrt(max(dist2, 1e-8));
        float3 dir = toL / dist;
        float3 lNorm = normalize(l.dirIntensity.xyz); // emits along +lNorm (-Z of USD light)
        float cosL = dot(lNorm, -dir);
        if (cosL <= 1e-5) return false;

        // Physical honeycomb grid spread falloff
        float spreadFactor = evalAreaSpread(cosL, l.extra.y);
        if (spreadFactor <= 0.0) return false;

        float rad = normalizeArea ? (intensity / area) : intensity;
        float3 texRgb = lightTexRgb(l, luv);
        ls.dir = dir;
        ls.dist = dist;
        ls.radiance = (l.colorArea.rgb * texRgb) * (rad * spreadFactor * iesFactor(l, -dir));
        ls.pdf = usedSolidAngle ? (1.0 / max(solidAngle, 1e-8)) : (dist2 * max(texDens, 1e-8) / max(area * cosL, 1e-8));
        ls.lightPos = sampleP;
        ls.lightNormal = lNorm;
        return true;
    }

    if (ltype == LIGHT_EMISSIVE_MESH) {
        float totalArea = max(l.colorArea.w, 1e-8);
        float3 sampleP, lNorm;
        float2 emUv;
        uint emMat;
        float dens;
        if (!emissiveMeshSamplePointUv(l, u, sampleP, lNorm, emUv, emMat, dens)) return false;
        float3 toL = sampleP - P;
        float dist2 = dot(toL, toL);
        float dist = sqrt(max(dist2, 1e-8));
        float3 dir = toL / dist;
        float cosL = abs(dot(lNorm, -dir));
        if (cosL <= 1e-5) return false;

        // Exact solid-angle PDF: P(tri) = triArea/totalArea cancels with 1/triArea; by a picture, times its density there
        ls.dir = dir;
        ls.dist = dist;
        ls.radiance = emissiveMeshRadiance(l, emUv, emMat);
        ls.pdf = dist2 * dens / max(totalArea * cosL, 1e-8);
        ls.castShadow = true;
        ls.lightPos = sampleP;
        ls.lightNormal = lNorm;
        ls.twoSided = true;
        return true;
    }

    if (ltype == LIGHT_TRIANGLE) {
        float area = max(l.colorArea.w, 1e-8);
        float su0 = sqrt(clamp(u.x, 0.0, 1.0));
        float b1 = 1.0 - su0;
        float b2 = u.y * su0;
        float3 sampleP = l.posType.xyz + l.tangentWidth.xyz * b1 + l.bitangentHeight.xyz * b2;
        float3 toL = sampleP - P;
        float dist2 = dot(toL, toL);
        float dist = sqrt(max(dist2, 1e-8));
        float3 dir = toL / dist;
        float3 lNorm = normalize(l.dirIntensity.xyz);
        float cosL = abs(dot(lNorm, -dir)); // two-sided emissive mesh triangles (matches csWfShade)
        if (cosL <= 1e-5) return false;

        ls.dir = dir;
        ls.dist = dist;
        ls.radiance = Lcol * intensity;
        ls.pdf = dist2 / max(area * cosL, 1e-8);
        ls.castShadow = true;
        ls.lightPos = sampleP;
        ls.lightNormal = lNorm;
        ls.twoSided = true;
        return true;
    }

    if (ltype == LIGHT_DISK) {
        float R = l.tangentWidth.w;
        float area = max(PI * R * R, 1e-8);
        float3 sampleP;
        float areaPdfScale = 1.0;  // the sampled point's area density x area (1 = uniform over the disk)
        float2 luv;
        uint texTab = l.texIes.y;
        if (texTab != 0u) {
            // M3 textured disk: the table covers the disk's UV square (corners outside it never sampled)
            float texDens;
            luv = lightTexPick(texTab, u, texDens);
            float2 q = (luv - 0.5) * (2.0 * R);
            if (dot(q, q) > R * R) return false;
            sampleP = l.posType.xyz + l.tangentWidth.xyz * q.x + l.bitangentHeight.xyz * q.y;
            areaPdfScale = texDens * area / max(4.0 * R * R, 1e-8);
        } else {
            float r = R * sqrt(u.x);
            float phi = TWO_PI * u.y;
            sampleP = l.posType.xyz + l.tangentWidth.xyz * (r * cos(phi)) + l.bitangentHeight.xyz * (r * sin(phi));
            float3 lp = sampleP - l.posType.xyz;
            luv = float2(dot(lp, l.tangentWidth.xyz), dot(lp, l.bitangentHeight.xyz)) / max(2.0 * R, 1e-8) + 0.5;
        }
        float3 toL = sampleP - P;
        float dist2 = dot(toL, toL);
        float dist = sqrt(max(dist2, 1e-8));
        float3 dir = toL / dist;
        float3 lNorm = normalize(l.dirIntensity.xyz);
        float cosL = dot(lNorm, -dir);
        if (cosL <= 1e-5) return false;

        float spreadFactor = evalAreaSpread(cosL, l.extra.y);
        if (spreadFactor <= 0.0) return false;
        float rad = normalizeArea ? (intensity / area) : intensity;
        ls.dir = dir;
        ls.dist = dist;
        ls.radiance = (l.colorArea.rgb * lightTexRgb(l, luv)) * (rad * spreadFactor * iesFactor(l, -dir));
        ls.pdf = dist2 * max(areaPdfScale, 1e-8) / max(area * cosL, 1e-8);
        ls.lightPos = sampleP;
        ls.lightNormal = lNorm;
        return true;
    }

    if (ltype == LIGHT_SPHERE || ltype == LIGHT_SPOT) {
        float R = max(l.tangentWidth.w, 1e-4);
        float3 center = l.posType.xyz;
        float3 toC = center - P;
        float distC2 = dot(toC, toC);
        float distC = sqrt(max(distC2, 1e-8));
        float surfaceArea = 4.0 * PI * R * R;
        float rad = normalizeArea ? (intensity / max(surfaceArea, 1e-8)) : intensity;

        if (distC > R * 1.01) {
            // Precision-safe solid-angle cone sampling (matches Cycles sin_sqr_to_one_minus_cos for small r/d)
            float sinMax2 = min((R * R) / distC2, 0.999999);
            float cosMax = sqrt(max(0.0, 1.0 - sinMax2));
            float oneMinusCosMax = sinMax2 / max(1.0 + cosMax, 1e-6);
            float cosTheta = 1.0 - u.x * oneMinusCosMax;
            float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
            float phi = TWO_PI * u.y;
            float3 axis = toC / distC;
            float3 t, b;
            buildOnb(axis, t, b);
            float3 dir = normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + axis * cosTheta);
            // Ray-sphere distance
            float bDot = dot(toC, dir);
            float disc = max(0.0, bDot * bDot - distC2 + R * R);
            float dist = max(bDot - sqrt(disc), 1e-4);
            float omega = TWO_PI * oneMinusCosMax;

            float spotFactor = 1.0;
            if (ltype == LIGHT_SPOT) {
                float3 lDir = normalize(l.dirIntensity.xyz);
                float cosAngle = dot(lDir, -dir);
                float cosOuter = l.bitangentHeight.w;
                float cosInner = l.extra.x;
                if (cosAngle <= cosOuter) return false;
                spotFactor = smoothstep(cosOuter, max(cosInner, cosOuter + 1e-4), cosAngle);
            }
            float3 shaping = float3(spotFactor * iesFactor(l, -dir));
            if (ltype == LIGHT_SPOT) shaping *= spotGoboRgb(l, -dir);
            ls.dir = dir;
            ls.dist = dist;
            ls.radiance = (l.colorArea.rgb * shaping) * rad;
            ls.pdf = 1.0 / max(omega, 1e-8);
            ls.lightPos = P + dir * dist;
            ls.lightNormal = normalize(ls.lightPos - center);
            return true;
        } else {
            // Inside sphere radius
            return false;
        }
    }

    return false;
}

// GpuLight.texIes.w (types.rs LIGHTF_*): bit 0 = gobo; bits 1..2 = the light's shape is not seen by a ray kind.
// Luna's camera rays never hit a panel or a bulb (a panel's card is a mesh only they see, light_filter.cpp); for a sun
// LIGHTF_HIDE_CAMERA says whether its disc is drawn in the sky (seenSuns). LIGHTF_HIDE_GLOSSY drops the light from BSDF-sampled rays that left a glossy / mirror-like lobe
// (wavefront `lastWasSpecular`: roughness < 0.25 reflections and refractions), so a panel the camera doesn't see is
// not a flat card in a puddle or chrome either. The light still lights every surface through NEE (its MIS share of
// a glossy highlight included); only the visible card in sharp reflections goes. Diffuse-bounce hits stay (MIS).
static const uint LIGHTF_HIDE_CAMERA = 2u;
static const uint LIGHTF_HIDE_GLOSSY = 4u;

// As intersectAnalyticLightsIdx, skipping every light whose texIes.w has a bit of `hideFlags` (LIGHTF_HIDE_*): a
// skipped light is transparent to the ray (a visible light behind it is still found). Only what lies between tMin and tMax.
bool intersectAnalyticLightsVis(float3 origin, float3 dir, float tMin, float tMax, uint hideFlags, out float3 radiance,
                                out float lightPdf, out uint hitLightIdx) {
    radiance = float3(0.0);
    lightPdf = 0.0;
    hitLightIdx = 0u;
    uint numLights = gCam.sceneParams.x;
    if (numLights == 0u) return false;

    float bestT = tMax;
    tMin = max(tMin, 1e-4);
    bool hitAny = false;
    bool useList = (gLightGrid[0] == 2u) && (gLightGrid[7] != 0u);
    uint listOff = useList ? gLightGrid[7] : 0u;
    uint iterCount = useList ? gLightGrid[listOff] : numLights;
    for (uint k = 0u; k < iterCount; ++k) {
        uint i = useList ? gLightGrid[listOff + 1u + k] : k;
        GpuLight l = gLights[i];
        uint ltype = asuint(l.posType.w);
        if (ltype == LIGHT_TRIANGLE || ltype == LIGHT_EMISSIVE_MESH || ltype == LIGHT_DISTANT) continue;
        if ((l.texIes.w & hideFlags) != 0u) continue;
        uint lflags = uint(l.extra.z + 0.5);
        bool normalizeArea = (lflags & 1u) != 0u;
        float intensity = l.dirIntensity.w;
        float3 Lcol = l.colorArea.rgb;

        if (ltype == LIGHT_RECT) {
            float3 lNorm = normalize(l.dirIntensity.xyz);
            float denom = dot(dir, lNorm);
            if (denom >= -1e-5) continue; // back side
            float t = dot(l.posType.xyz - origin, lNorm) / denom;
            if (t <= tMin || t >= bestT) continue;
            float3 p = origin + dir * t - l.posType.xyz;
            float W = l.tangentWidth.w;
            float H = l.bitangentHeight.w;
            float u = dot(p, l.tangentWidth.xyz);
            float v = dot(p, l.bitangentHeight.xyz);
            if (abs(u) <= 0.5 * W && abs(v) <= 0.5 * H) {
                float area = max(W * H, 1e-8);
                float cosL = -denom;
                float spreadFactor = evalAreaSpread(cosL, l.extra.y);
                if (spreadFactor <= 0.0) continue;
                bestT = t;
                hitAny = true;
                hitLightIdx = i;
                float rad = normalizeArea ? (intensity / area) : intensity;
                float2 luv = float2(u / max(W, 1e-8) + 0.5, v / max(H, 1e-8) + 0.5);
                radiance = (l.colorArea.rgb * lightTexRgb(l, luv)) * (rad * spreadFactor * iesFactor(l, dir));
                if (l.texIes.y != 0u) {
                    lightPdf = (t * t) * max(lightTexDensity(l.texIes.y, luv), 1e-8) / max(area * cosL, 1e-8);
                } else {
                    float sa = rectSolidAngle(origin, l.posType.xyz, l.tangentWidth.xyz, l.bitangentHeight.xyz, W, H);
                    lightPdf = (sa > 1e-5) ? (1.0 / sa) : ((t * t) / max(area * cosL, 1e-8));
                }
            }
        } else if (ltype == LIGHT_DISK) {
            float3 lNorm = normalize(l.dirIntensity.xyz);
            float denom = dot(dir, lNorm);
            if (denom >= -1e-5) continue;
            float t = dot(l.posType.xyz - origin, lNorm) / denom;
            if (t <= tMin || t >= bestT) continue;
            float3 p = origin + dir * t - l.posType.xyz;
            float R = l.tangentWidth.w;
            if (dot(p, p) <= R * R) {
                float cosL = -denom;
                float spreadFactor = evalAreaSpread(cosL, l.extra.y);
                if (spreadFactor <= 0.0) continue;
                float area = max(PI * R * R, 1e-8);
                bestT = t;
                hitAny = true;
                hitLightIdx = i;
                float rad = normalizeArea ? (intensity / area) : intensity;
                float2 luv = float2(dot(p, l.tangentWidth.xyz), dot(p, l.bitangentHeight.xyz)) / max(2.0 * R, 1e-8) + 0.5;
                radiance = (l.colorArea.rgb * lightTexRgb(l, luv)) * (rad * spreadFactor * iesFactor(l, dir));
                float areaPdfScale = (l.texIes.y != 0u)
                    ? (lightTexDensity(l.texIes.y, luv) * area / max(4.0 * R * R, 1e-8))
                    : 1.0;
                lightPdf = (t * t) * max(areaPdfScale, 1e-8) / max(area * cosL, 1e-8);
            }
        } else if (ltype == LIGHT_SPHERE || ltype == LIGHT_SPOT) {
            float R = max(l.tangentWidth.w, 1e-4);
            float3 oc = origin - l.posType.xyz;
            float b = dot(oc, dir);
            float c = dot(oc, oc) - R * R;
            float disc = b * b - c;
            if (disc < 0.0) continue;
            float t = -b - sqrt(disc);
            if (t <= tMin || t >= bestT) continue;
            float distC2 = dot(oc, oc);
            float sinMax2 = min((R * R) / max(distC2, 1e-8), 0.999999);
            float cosMax = sqrt(max(0.0, 1.0 - sinMax2));
            float oneMinusCosMax = sinMax2 / max(1.0 + cosMax, 1e-6);
            float omega = TWO_PI * oneMinusCosMax;
            float spotFactor = 1.0;
            if (ltype == LIGHT_SPOT) {
                float3 lDir = normalize(l.dirIntensity.xyz);
                float cosAngle = dot(lDir, -dir);
                float cosOuter = l.bitangentHeight.w;
                float cosInner = l.extra.x;
                if (cosAngle <= cosOuter) continue;
                spotFactor = smoothstep(cosOuter, max(cosInner, cosOuter + 1e-4), cosAngle);
            }
            bestT = t;
            hitAny = true;
            hitLightIdx = i;
            float surfaceArea = 4.0 * PI * R * R;
            float rad = normalizeArea ? (intensity / max(surfaceArea, 1e-8)) : intensity;
            float3 shaping = float3(spotFactor * iesFactor(l, dir));
            if (ltype == LIGHT_SPOT) shaping *= spotGoboRgb(l, dir);
            radiance = (l.colorArea.rgb * shaping) * rad;
            lightPdf = 1.0 / max(omega, 1e-8);
        }
    }
    return hitAny;
}

// Wave 14: a BSDF ray that leaves the scene sees a distant light's disc (Cycles integrate_sun_lights /
// sun_light_eval_from_intersection). Distant light `lightIdx` (sampleAnalyticLight's LIGHT_DISTANT branch, same
// numbers): the ray's direction `dir` lies inside the disc of full angle l.extra.w (radians) around -dirIntensity.xyz.
// radiance = colour x intensity / omega (UsdLux: intensity = irradiance on a facing surface), solidAnglePdf = 1 / omega
// = the pdf sampleAnalyticLight gives that direction (before the caller's light-selection probability). A delta sun
// (angle ~0) is never hit (NEE alone, MIS 1); `hideFlags` as intersectAnalyticLightsVis (LIGHTF_HIDE_GLOSSY).
// Before this, Luna's BSDF rays never found the sun: NEE's power-heuristic share at a glossy vertex was lost, and
// sunlight a BSDF ray reaches through glass that casts no shadow (visibleShadow=False panes) was missing where Cycles
// counts it (on top of the shadow ray that passes the pane): the warm half of a sun + sky room read 0.55-0.75x Cycles.
bool evalDistantLightHit(uint lightIdx, float3 dir, uint hideFlags, out float3 radiance, out float solidAnglePdf) {
    radiance = float3(0.0);
    solidAnglePdf = 0.0;
    GpuLight l = gLights[lightIdx];
    if (asuint(l.posType.w) != LIGHT_DISTANT) return false;
    if ((l.texIes.w & hideFlags) != 0u) return false;
    float halfAngle = max(l.extra.w * 0.5, 0.0);
    if (halfAngle <= 1e-4) return false;
    float cosMax = cos(halfAngle);
    float3 toSun = normalize(-l.dirIntensity.xyz);
    if (dot(dir, toSun) < cosMax) return false;
    float omega = max(TWO_PI * (1.0 - cosMax), 1e-8);
    float3 off = dir - toSun;  // (the cosine has too few digits for so small a disc)
    float edge = 2.0 * sin(0.5 * halfAngle);
    radiance = l.colorArea.rgb * (l.dirIntensity.w / omega * sunLimb(l, saturate(dot(off, off) / (edge * edge))));
    solidAnglePdf = 1.0 / omega;
    return any(radiance > 0.0);
}

// The discs of the suns the camera sees along `dir` (the physical sky's: its picture has none), to go over evalDome.
// The suns are the first lights of all (renderer.rs).
float3 seenSuns(float3 dir) {
    float3 sum = float3(0.0);
    for (uint i = 0u; i < gCam.sceneParams.x; ++i) {
        if (asuint(gLights[i].posType.w) != LIGHT_DISTANT) break;
        float3 rad;
        float pdf;
        if (evalDistantLightHit(i, dir, LIGHTF_HIDE_CAMERA, rad, pdf)) sum += rad;
    }
    return sum;
}

// What the camera sees along `dir` where nothing stands: the dome with its suns, or the backdrop shown in their place
float3 seenSky(float3 dir) {
    uint tex = gCam.aovSlots3.z;
    if (tex == TEX_NONE || (gCam.sceneParams.z & 1u) != 0u) return evalDome(dir) + seenSuns(dir);
    float2 uv = dirToDomeUv(dir);
    // (its first row is the bottom one, and the sampler repeats up and down too: no pole blends with the other)
    uint w, h;
    gTextures[NonUniformResourceIndex(tex)].GetDimensions(w, h);
    float v = clamp(1.0 - uv.y, 0.5 / float(max(h, 1u)), 1.0 - 0.5 / float(max(h, 1u)));
    return max(gTextures[NonUniformResourceIndex(tex)].SampleLevel(float2(uv.x, v), 0.0).rgb * asfloat(gCam.aovSlots3.w), float3(0.0));
}

// Intersect a ray against analytic area lights (for MIS when BSDF ray hits a light)
bool intersectAnalyticLightsIdx(float3 origin, float3 dir, float tMax, out float3 radiance, out float lightPdf, out uint hitLightIdx) {
    return intersectAnalyticLightsVis(origin, dir, 0.0, tMax, 0u, radiance, lightPdf, hitLightIdx);
}

bool intersectAnalyticLights(float3 origin, float3 dir, float tMax, out float3 radiance, out float lightPdf) {
    uint dummyIdx;
    return intersectAnalyticLightsIdx(origin, dir, tMax, radiance, lightPdf, dummyIdx);
}
