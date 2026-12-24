// Cycles-matched Principled BSDF (OpenPBR / Blender 4.x Principled v2)
// Features:
//  - GGX VNDF sampling (Heitz 2018) with alpha = roughness^2
//  - Multi-scattering energy compensation (Turquin 2019) -> passes White Furnace Test = 1.000
//  - Metallic / Dielectric Fresnel (IOR + Specular IOR Level)
//  - Clearcoat secondary GGX lobe with coat tint attenuation
//  - Dielectric GGX Transmission / Glass (reflection + refraction + TIR)
//  - Sheen grazing lobe (Charlie-like)
//  - Normal / Bump map evaluation & texture sampling
#pragma once
#include "common.slang"

#ifndef RT_ENABLE_SVM
#define RT_ENABLE_SVM 1
#endif
#ifndef RT_ENABLE_BUMP
#define RT_ENABLE_BUMP 1
#endif
#ifndef RT_ENABLE_EXT_BSDF
#define RT_ENABLE_EXT_BSDF 1
#endif

#ifndef RT_ENABLE_HAIR
#define RT_ENABLE_HAIR 1
#endif
// Luna v3 M3 scene-driven specialization: RT_BSDF_CORE = 1 builds the lean core BSDF (EON diffuse, isotropic GGX,
// metallic, clearcoat, opacity, normal / bump maps) without thin film, transmission / nested dielectrics,
// dispersion, sheen and 3D procedural patterns (renderer.rs picks wf_shade_core / wf_shade_svm_core8 only when no
// material uses them). BSDF_THIN_FILM / BSDF_TRANSMISSION / BSDF_SHEEN are compile-time false there.
#ifndef RT_BSDF_CORE
#define RT_BSDF_CORE 0
#endif
#if RT_BSDF_CORE
#define BSDF_THIN_FILM(m) false
#define BSDF_TRANSMISSION(m) false
#define BSDF_SHEEN(m) false
#define BSDF_TRANSLUCENT(m) false
#else
#define BSDF_THIN_FILM(m) ((m).thinFilmThickness > 1.0)
#define BSDF_TRANSMISSION(m) ((m).transmission > 1e-4)
#define BSDF_SHEEN(m) ((m).sheenWeight > 1e-4)
// Blender's Translucent BSDF: a share of the diffuse lobe scattered to the far side (types.rs material_needs_ext_bsdf)
#define BSDF_TRANSLUCENT(m) ((m).translucency > 1e-4)
#endif

#if RT_ENABLE_SVM
#include "svm.slang"
#endif

// --- Fast 3D Procedural Noise / Wave / Brick helpers (Cycles MaterialX block parity) ---
float procHash3(float3 p) {
    p = frac(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return frac((p.x + p.y) * p.z);
}

float procNoise3(float3 p) {
    float3 i = floor(p);
    float3 f = frac(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = procHash3(i + float3(0, 0, 0));
    float n100 = procHash3(i + float3(1, 0, 0));
    float n010 = procHash3(i + float3(0, 1, 0));
    float n110 = procHash3(i + float3(1, 1, 0));
    float n001 = procHash3(i + float3(0, 0, 1));
    float n101 = procHash3(i + float3(1, 0, 1));
    float n011 = procHash3(i + float3(0, 1, 1));
    float n111 = procHash3(i + float3(1, 1, 1));
    float nx00 = lerp(n000, n100, f.x);
    float nx10 = lerp(n010, n110, f.x);
    float nx01 = lerp(n001, n101, f.x);
    float nx11 = lerp(n011, n111, f.x);
    float nxy0 = lerp(nx00, nx10, f.y);
    float nxy1 = lerp(nx01, nx11, f.y);
    return lerp(nxy0, nxy1, f.z);
}

float procFbm3(float3 p) {
    float v = 0.0;
    float a = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += a * procNoise3(p);
        p = p * 2.03 + float3(13.7, 7.1, 19.3);
        a *= 0.5;
    }
    return v;
}

float procWaterHeight(float3 p, float scale, float distortion, float phase) {
    float3 q = p * max(scale, 0.05);
    float d1 = procFbm3(q * 0.9) * max(distortion, 1.0) * 0.28;
    float w1 = sin((q.x * TWO_PI * 0.75) + d1 + phase) * 0.5 + 0.5;
    float w2 = sin((q.z * TWO_PI * 1.45) + d1 * 0.75 - phase * 1.4) * 0.5 + 0.5;
    float w3 = sin(((q.x + q.z) * TWO_PI * 2.1) + d1 * 0.5 + phase * 1.9) * 0.5 + 0.5;
    return w1 * 0.50 + w2 * 0.35 + w3 * 0.15;
}

float3 procBrick3D(float3 p, float3 N, float3 colA, float3 colB, float3 mortar, float scale, float mortarSize) {
    // Triplanar projection aligned with dominant wall face so curved bridge arches & walls get crisp bricks
    float3 aN = abs(N);
    float2 uv;
    if (aN.y > aN.x && aN.y > aN.z) uv = p.xz;
    else if (aN.x > aN.z) uv = p.zy;
    else uv = p.xy;
    uv *= scale;
    float rowH = 0.25;
    float brickW = 0.50;
    float row = floor(uv.y / rowH);
    float xOff = (fmod(abs(row), 2.0) >= 1.0) ? (0.5 * brickW) : 0.0;
    float col = floor((uv.x + xOff) / brickW);
    float fy = frac(uv.y / rowH);
    float fx = frac((uv.x + xOff) / brickW);
    float my = mortarSize / rowH;
    float mx = mortarSize / brickW;
    if (fx < mx || fx > 1.0 - mx || fy < my || fy > 1.0 - my) {
        return mortar;
    }
    float h = procHash3(float3(col, row, 17.3));
    return lerp(colA, colB, h);
}

struct EvalMaterial {
    float3 baseColor;
    float roughness;
    float alpha;          // GGX alpha = roughness^2
    float metallic;
    float ior;
    float specularLevel;
    // Wave 12: the diffuse lobe's own roughness (Cycles Principled diffuse_roughness / OpenPBR base_diffuse_roughness,
    // GpuMaterial.coatBump.w), [0, 1]; 0 (the default) = exact Lambert, > 0 = energy-preserving Oren-Nayar (EON).
    // Independent of the specular roughness, as in both references.
    float diffuseRoughness;
    float3 emission;
    float coatWeight;
    float coatRoughness;
    float coatAlpha;
    float coatIor;
    float3 coatTint;
    // OpenPBR 1.1 (GpuMaterial.coatExtra): coat_darkening delta in [0, 1] (1 = the coat's internal reflection darkens
    // and saturates the base fully, Cycles' and every Principled material's look; 0 = none), and
    // coat_roughness_anisotropy in [0, 1] (0 = isotropic, as every Cycles coat)
    float coatDarkening;
    float coatAnisotropy;
    float3 coatTangent;       // the anisotropic coat's tangent: OpenPBR geometry_coat_tangent, else the surface tangent
    float transmission;
    float sheenWeight;
    float sheenRoughness;
    float3 sheenTint;
    float opacity;
    float alphaThreshold;
    float3 normal;
    float3 geomNormal;
    float3 tangent;
    float anisotropy;
    float anisoRotation;
    float subsurfWeight;
    float sssSuppress;    // [0,1] diffuse suppression on surface branch when wavefront SSS handles subsurface diffuse
    float3 subsurfRadius;
    float subsurfScale;
    float hairRadialRoughness;
    float hairShiftRad;
    bool isHair;
    bool isThinWalled;
    float thinFilmThickness;  // nm (0 = disabled)
    float thinFilmIor;
    float dispersionScale;    // [0, 1]
    float dispersionAbbe;     // Abbe number Vd
    // Luna v3 M3 look-dev
    float3 specTint;          // dielectric: specular (Fresnel) tint, energy conserving; conductor: F82 edge tint (1 = none)
    float3 coatNormal;        // the clearcoat's own normal (= normal unless coat_normal is authored)
    float sssG;               // Henyey-Greenstein g of the subsurface random walk [-0.9, 0.9]
    float3 sigmaA;            // Beer-Lambert absorption per scene unit inside a solid dielectric (0 = surface tint only)
    bool fullDetail;          // rostrum:rt:full_indirect_detail (material flag or the scene setting)
    // Blender's Translucent BSDF (GpuMaterial.coatExtra.zw): the share of the diffuse lobe that goes through to the far
    // side as a Lambert lobe on the back hemisphere (Cycles bsdf_translucent: f = colour / pi there), and its colour
    float translucency;
    float3 translucentColor;
};

// GpuMaterial.coatExtra.w: the translucent colour packed in a float's bits (renderPass.cpp: 0x3F | r8 | g8 | b8)
float3 unpackTranslucentColor(float packed) {
    uint b = asuint(packed);
    return float3(float((b >> 16) & 0xFFu), float((b >> 8) & 0xFFu), float(b & 0xFFu)) * (1.0 / 255.0);
}

// ---- Cycles bump (svm_node_set_bump), Wave 13 ----
// Cycles bends the normal by the height's WORLD-space surface gradient: with the surface derivatives Rx = cross(dPdy, N),
// Ry = cross(N, dPdx), det = dot(dPdx, Rx) it forms N' = normalize(|det| N - distance sign(det) (dh_x Rx + dh_y Ry)),
// i.e. N' = normalize(N - distance grad_P h), then normalize(strength N' + (1 - strength) N). Luna takes the
// triangle's dP/du, dP/dv for dPdx, dPdy (any two independent directions give the same gradient), so a height
// texture's slope is dh/du over the metres one UV unit covers: the same bump in both renderers however the texture
// tiles. (Watchmaker's Greenhouse #9: Luna stepped 1/1024 UV and scaled by strength x 2, or, in the SVM program,
// stepped bEps in UV while dividing by bEps metres along an arbitrary tangent: 2-3x flatter than Cycles on the
// velvet and oak.)
struct BumpFrame {
    float3 Rx;      // cross(dPdv, N)
    float3 Ry;      // cross(N, dPdu)
    float invDet;   // 1 / dot(dPdu, Rx)
    bool ok;        // the triangle's UVs span an area
};

BumpFrame hitBumpFrame(HitSurface hit, float3 N) {
    BumpFrame f;
    f.Rx = float3(0.0);
    f.Ry = float3(0.0);
    f.invDet = 0.0;
    f.ok = false;
    if (hit.isHair) return f;  // a strand has no triangle to read, nor a UV map across it
    GpuInstance inst = gInstances[hit.instanceIdx];
    uint i0 = gIndices[inst.indexOffset + hit.primIdx * 3u + 0u];
    uint i1 = gIndices[inst.indexOffset + hit.primIdx * 3u + 1u];
    uint i2 = gIndices[inst.indexOffset + hit.primIdx * 3u + 2u];
    GpuVertex v0 = gVertices[inst.vertexOffset + i0];
    GpuVertex v1 = gVertices[inst.vertexOffset + i1];
    GpuVertex v2 = gVertices[inst.vertexOffset + i2];
    float3 e1 = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, v1.pos - v0.pos);
    float3 e2 = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, v2.pos - v0.pos);
    float2 d1 = v1.uv0 - v0.uv0;
    float2 d2 = v2.uv0 - v0.uv0;
    float uvDet = d1.x * d2.y - d1.y * d2.x;
    if (!(abs(uvDet) > 1e-14)) return f;
    float3 dPdu = (e1 * d2.y - e2 * d1.y) / uvDet;
    float3 dPdv = (e2 * d1.x - e1 * d2.x) / uvDet;
    f.Rx = cross(dPdv, N);
    f.Ry = cross(N, dPdu);
    float det = dot(dPdu, f.Rx);
    if (!(abs(det) > 1e-20) || !isfinite(det)) return f;
    f.invDet = 1.0 / det;
    f.ok = true;
    return f;
}

// World-space surface gradient (1 / m) of a height whose UV-space slopes are dhdu, dhdv.
float3 bumpGradientUv(BumpFrame f, float dhdu, float dhdv) {
    return (f.Rx * dhdu + f.Ry * dhdv) * f.invDet;
}

// UV change per metre along world direction d in the surface plane (inverse of dP/du, dP/dv).
float2 bumpUvRate(BumpFrame f, float3 d) {
    return float2(dot(d, f.Rx), dot(d, f.Ry)) * f.invDet;
}

// Cycles svm_node_set_bump's output normal for world gradient grad, strength and distance (metres).
float3 cyclesBumpNormal(float3 N, float3 grad, float strength, float dist) {
    float3 Np = N - grad * dist;
    float l = length(Np);
    if (!(l > 1e-8)) return N;
    Np /= l;
    float s = max(strength, 0.0);
    float3 o = s * Np + (1.0 - s) * N;
    float lo = length(o);
    return (lo > 1e-8) ? (o / lo) : N;
}

EvalMaterial evaluateMaterial(HitSurface hit, bool evalBump = true, uint sampleSalt = 0u) {
    EvalMaterial m = (EvalMaterial)0;
    bool furnace = (gCam.sceneParams.z & 1u) != 0u;
    GpuMaterial gm = gMaterials[hit.materialIdx];
    // Luna v3 M2 ray cones: every texture below samples its footprint (sampleHitTex: anisotropic SampleGrad from the
    // cone, hitTexLod's mip for the height bumps' finite differences; mip 0 when the caller carries no cone) and SVM noise fades octaves finer than the footprint (gRcFootprint).
    gRcFootprint = hit.coneWidth;

    float3 base = gm.baseColorAlpha.rgb;
    float alpha = gm.baseColorAlpha.a;
    if (gm.texIds0.x != TEX_NONE) {
        float2 buv;
        uint btex = matSlotTex(gm.texIds0.x, gm.udimTables.w, hit.uv, buv);
        float4 t = sampleHitTex(hit, btex, buv);
        base *= t.rgb;
        if (gm.texIds1.y == TEX_NONE) alpha *= t.a;
    }
    if (hit.materialIdx == 0u) {
        base = hit.displayColor;
    } else if (instHasPrimColor(gInstances[hit.instanceIdx]) && gm.texIds0.x == TEX_NONE && (gm.texIds2.z & 16u) == 0u) {
        base = hit.vertexColor.rgb;
    }

    // 3D Procedural Albedo Patterns (brick, wave+ramp wood/stripes, noise weathered plaster)
#if !RT_BSDF_CORE
    uint procMode = gm.texIds1.w & 0xFFu;
    if (procMode == 1u && gm.texIds0.x == TEX_NONE) {
        base = procBrick3D(hit.pos, hit.geomNormal, base, gm.procColorB.rgb, gm.procColorC.rgb,
                           max(gm.procColorB.w, 0.1), max(gm.procColorC.w, 0.005));
    } else if (procMode == 2u && gm.texIds0.x == TEX_NONE) {
        float sc = max(gm.procColorB.w, 0.05);
        float dist = gm.procColorC.w;
        float dir = gm.procParams.x;
        float coord = (dir < 0.5) ? hit.pos.x : (dir < 1.5) ? hit.pos.y : (dir < 2.5) ? hit.pos.z : (hit.pos.x + hit.pos.y + hit.pos.z);
        float n = coord * sc * TWO_PI;
        if (dist > 0.01) n += procFbm3(hit.pos * sc * 1.35) * dist * 1.4;
        float f = 0.5 + 0.5 * sin(n);
        bool isConst = gm.procParams.y > 0.5;
        base = isConst ? ((f < 0.5) ? base : gm.procColorB.rgb) : lerp(base, gm.procColorB.rgb, f);
    } else if (procMode == 3u && gm.texIds0.x == TEX_NONE) {
        float sc = max(gm.procColorB.w, 0.1);
        float f = saturate((procFbm3(hit.pos * sc) - 0.25) * 1.8) * saturate(gm.procBump2.w);
        base = lerp(base, gm.procColorB.rgb, f);
    }
#endif

    float rough = gm.roughMetalIorSpec.x;
    if (gm.texIds0.y != TEX_NONE) {
        rough = sampleHitTex(hit, gm.texIds0.y, hit.uv).r;
    }
    float metal = gm.roughMetalIorSpec.y;
    if (gm.texIds0.z != TEX_NONE) {
        metal = sampleHitTex(hit, gm.texIds0.z, hit.uv).r;
    }

    if (gm.texIds1.y != TEX_NONE) {
        float2 ouv;
        uint otex = matSlotTex(gm.texIds1.y, gm.udimTables.x, hit.uv, ouv);
        float4 ot = sampleHitTex(hit, otex, ouv);
        bool fromGrey = (gm.texIds1.z & 2u) != 0u;
        alpha *= fromGrey ? ot.r : ot.a;
    }

    float3 N = hit.shadeNormal;
    float ior = gm.roughMetalIorSpec.z;
    float specLevel = gm.roughMetalIorSpec.w;
    float3 emitColor = gm.emissionStrength.rgb;
    float emitStrength = gm.emissionStrength.w;
    if (gm.texIds1.x != TEX_NONE) {
        emitColor = sampleHitTex(hit, gm.texIds1.x, hit.uv).rgb;
    }
    float coatWeight = gm.coatParams.x;
    float coatRough = gm.coatParams.y;
    float coatIor = gm.coatParams.z;
    float3 coatTint = gm.coatTintSubsurf.rgb;
    float trans = gm.coatParams.w;
    float sheenWeight = gm.sheenParams.x;
    float sheenRough = gm.sheenParams.y;
    float3 sheenTint = gm.sheenTintAniso.rgb;
    float alphaThresh = gm.sheenParams.z;
    float subsurfWeight = gm.coatTintSubsurf.w;
    float3 subsurfRadius = gm.subsurfColorRadius.rgb;
    float subsurfScale = max(gm.sssAnisoHair.x, 1e-4);
    float aniso = gm.sheenTintAniso.w;
    float anisoRot = gm.sssAnisoHair.y;
    float hairRadRgh = max(gm.sssAnisoHair.z, 0.05);
    float hairShift = gm.sssAnisoHair.w;
    // Chiang hair only where the material is a hair fibre (Cycles' Principled Hair: material.cpp m.isHair, texIds1.z
    // bit 3), as Cycles shades a curve with whatever surface it is bound to: a Principled material on a groom is that
    // BSDF on the strand's round surface, not a hair fibre (Watchmaker's Greenhouse #2: a Principled #b5865a brush drew
    // golden in Cycles and light grey in Luna, which forced Chiang on every curve hit). Curves with no material keep
    // the fibre look.
    bool isHair = ((gm.texIds1.z & 8u) != 0u) || (hit.isHair && hit.materialIdx == 0u);
    bool interactive = (gCam.sceneParams.z & 4u) != 0u;

#if RT_ENABLE_SVM
    bool runSurf = (gm.svmSpan.y > 0u);
#if RT_ENABLE_BUMP
    bool runSvmBump = evalBump && (gm.svmSpan.w > 0u) && (!interactive || length(hit.pos - gCam.camPosNear.xyz) <= 35.0);
#else
    bool runSvmBump = false;
#endif
    // M3 §3 fast bump. Step B: a program of differentiable nodes (host flag MAT2_BUMP_ANALYTIC) runs ONCE carrying
    // analytic derivatives (svmRunBumpDual); else Step A: when the surface program already computes the bump height
    // (texIds2.w = its register + 1) tap 0 reads it instead of running the bump program again; else 3 taps.
    bool tryDual = runSvmBump && ((gm.texIds2.z & 8u) != 0u);
    bool fusedTap0 = runSvmBump && runSurf && !tryDual && (gm.texIds2.w != 0u);
    gSvmExportReg = fusedTap0 ? (gm.texIds2.w - 1u) : 0xFFFFFFFFu;
    gSvmCoatTangent = float3(0.0, 0.0, 0.0);
#if SVM_MORE
    gSvmSpecTint = float4(0.0);
    gSvmAnisoTurn = float2(0.0);
    gSvmThinFilm = float2(0.0);
    gSvmCoatNormal = float4(0.0);
#endif
#if SVM_RARE
    gSvmPortalPos = float4(0.0);
    gSvmPortalDir = float4(0.0);
    gSvmPortal = float4(0.0);
#endif
    uint tapStart = fusedTap0 ? 1u : 0u;
    uint totalSvmPasses = (runSurf ? 1u : 0u) + (runSvmBump ? (3u - tapStart) : 0u);
    if (totalSvmPasses > 0u) {
        float3 bT = float3(1, 0, 0), bB = float3(0, 1, 0);
        // Ray-distance adaptive differential step (prevents high-frequency bump aliasing & close-up blur)
        float bEps = clamp(hit.t * 0.0008, 0.0015, 0.012);
        float bH0 = 0.0, bHt = 0.0, bHb = 0.0, bStr = 0.0, bDist = 0.02;
        if (fusedTap0) {
            // the bump program's last node is its SVM_BUMP_HEIGHT with constant strength / distance (host-checked)
            SvmNode bn = gSvmNodes[gm.svmSpan.z + gm.svmSpan.w - 1u];
            bStr = clamp(bn.p0.y, 0.0, 8.0);
            bDist = max(bn.p0.z, 1e-4);
        }
        bool haveBasis = false;
        float2 bUvT = float2(0.0), bUvB = float2(0.0);  // UV per metre along bT / bB (Cycles' consistent differentials)
        uint firstBumpPass = runSurf ? 1u : 0u;
        for (uint sp = 0u; sp < totalSvmPasses; ++sp) {
            bool isSurfPass = runSurf && (sp == 0u);
            HitSurface hPass = hit;
            uint pStart = isSurfPass ? gm.svmSpan.x : gm.svmSpan.z;
            uint pCount = isSurfPass ? gm.svmSpan.y : gm.svmSpan.w;
            uint bumpTap = sp - firstBumpPass + tapStart;
            if (!isSurfPass) {
                if (!haveBasis) {
                    buildOnb(N, bT, bB);
                    BumpFrame bf = hitBumpFrame(hit, N);
                    if (bf.ok) {
                        bUvT = bumpUvRate(bf, bT);
                        bUvB = bumpUvRate(bf, bB);
                    }
                    haveBasis = true;
                }
                if (fusedTap0 && sp == firstBumpPass) {
                    bH0 = gSvmExportVal;
                    if (bStr < 1e-5) break;
                }
#if RT_ENABLE_BUMP
                if (tryDual && bumpTap == 0u) {
                    float dH, dHdT, dHdB, dStr, dDst;
                    gSvmBumpUvT = bUvT;
                    gSvmBumpUvB = bUvB;
                    if (svmRunBumpDual(hit, gm.svmSpan.z, gm.svmSpan.w, bT, bB, dH, dHdT, dHdB, dStr, dDst)) {
                        float s0 = clamp(dStr, 0.0, 8.0);
                        if (s0 >= 1e-5) {
                            N = cyclesBumpNormal(N, bT * dHdT + bB * dHdB, s0, max(dDst, 1e-4));
                            if (dot(N, hit.geomNormal) < 0.0) N = hit.geomNormal;
                        }
                        break;
                    }
                    tryDual = false;  // a node it cannot differentiate: the 3-tap finite difference below
                }
#endif
                // the tap moves the point bEps metres along bT / bB, and its UV by the same step (the UV a metre
                // covers there), so image and position-driven heights both give dh per metre
                if (bumpTap == 1u) {
                    hPass.pos += bT * bEps;
                    hPass.localPos += instWorldToObjectDir(gInstances[hit.instanceIdx], bT) * bEps;
                    hPass.uv += bUvT * bEps;
                } else if (bumpTap == 2u) {
                    hPass.pos += bB * bEps;
                    hPass.localPos += instWorldToObjectDir(gInstances[hit.instanceIdx], bB) * bEps;
                    hPass.uv += bUvB * bEps;
                }
            }
            float4 svOut = svmRunGraph(
                hPass, -hit.incoming, pStart, pCount, interactive,
                base, rough, metal, ior, specLevel, emitColor, emitStrength,
                coatWeight, coatRough, coatIor, coatTint, trans,
                sheenWeight, sheenRough, sheenTint, alpha, alphaThresh, N,
                subsurfWeight, subsurfRadius, aniso, isSurfPass, isSurfPass && !evalBump, sampleSalt
            );
            if (!isSurfPass) {
                if (bumpTap == 0u) {
                    bH0 = svOut.x;
                    bStr = clamp(svOut.y, 0.0, 8.0);
                    bDist = max(svOut.z, 1e-4);
                    if (bStr < 1e-5) break;
                } else if (bumpTap == 1u) {
                    bHt = svOut.x;
                } else {
                    bHb = svOut.x;
                    float dT = (bHt - bH0) / bEps;
                    float dB = (bHb - bH0) / bEps;
                    N = cyclesBumpNormal(N, bT * dT + bB * dB, bStr, bDist);
                    if (dot(N, hit.geomNormal) < 0.0) N = hit.geomNormal;
                }
            }
        }
    }
#endif
#if RT_ENABLE_BUMP
    if (evalBump && gm.svmSpan.w == 0u) {
        if (gm.texIds0.w != TEX_NONE && gm.sheenParams.w > 1e-4) {
            bool isNormalMap = (gm.texIds1.z & 4u) != 0u;
            float3 T = hit.tangent;
            float3 B = normalize(cross(N, T));
            float bumpLod = hitTexLod(hit, gm.texIds0.w);
            if (isNormalMap) {
                float3 nm = sampleHitTex(hit, gm.texIds0.w, hit.uv).xyz * 2.0 - 1.0;
                nm.xy *= gm.sheenParams.w;
                N = normalize(T * nm.x + B * nm.y + N * max(nm.z, 1e-3));
            } else {
                // Height bump map via finite differences (Cycles Bump: strength sheenParams.w, distance sigmaA.w)
                // the difference step grows with the mip (one texel of the sampled level, never below 1/1024 UV)
                float h0 = sampleSparseTex(gm.texIds0.w, hit.uv, bumpLod).r;
                float eps = (1.0 / 1024.0) * exp2(bumpLod);
                float hu = sampleSparseTex(gm.texIds0.w, hit.uv + float2(eps, 0.0), bumpLod).r;
                float hv = sampleSparseTex(gm.texIds0.w, hit.uv + float2(0.0, eps), bumpLod).r;
                BumpFrame bf = hitBumpFrame(hit, N);
                float bDistT = (gm.sigmaA.w > 0.0) ? gm.sigmaA.w : 0.1;
                if (bf.ok) {
                    N = cyclesBumpNormal(N, bumpGradientUv(bf, (hu - h0) / eps, (hv - h0) / eps), gm.sheenParams.w, bDistT);
                } else {
                    float s = gm.sheenParams.w * 2.0;  // no UV area to measure: the former UV-space slope
                    N = normalize(N - T * ((hu - h0) * s) - B * ((hv - h0) * s));
                }
            }
            if (dot(N, hit.geomNormal) < 0.0) N = hit.geomNormal;
        }
#if !RT_BSDF_CORE
        else if (gm.procParams.z > 0.5 && gm.procBump2.x > 1e-4) {
            // 3D Procedural Bump (rippling canal water waves & Venetian plaster/stone FBM noise)
            float3 T, B;
            buildOnb(N, T, B);
            float eps = 0.025;
            float bScale = max(gm.procParams.w, 0.05);
            float bStr = gm.procBump2.x;
            float h0, ht, hb;
            if (gm.procParams.z < 1.5) {
                float bDist = gm.procBump2.y;
                float bPhase = gm.procBump2.z;
                eps = 0.06;
                h0 = procWaterHeight(hit.pos, bScale, bDist, bPhase);
                ht = procWaterHeight(hit.pos + T * eps, bScale, bDist, bPhase);
                hb = procWaterHeight(hit.pos + B * eps, bScale, bDist, bPhase);
                bStr *= 0.28;
            } else {
                h0 = procFbm3(hit.pos * bScale);
                ht = procFbm3((hit.pos + T * eps) * bScale);
                hb = procFbm3((hit.pos + B * eps) * bScale);
                bStr *= 0.45;
            }
            float dT = (ht - h0) / eps;
            float dB = (hb - h0) / eps;
            N = normalize(N - (T * dT + B * dB) * (bStr * 0.06));
            if (dot(N, hit.geomNormal) < 0.0) N = hit.geomNormal;
        }
#endif  // !RT_BSDF_CORE
    }
#endif

    // ---- Luna v3 M3 look-dev: specular tint, independent coat normal, SSS g, absorption, full indirect detail ----
    float3 specTint = gm.specTintSssG.rgb;
    if (gm.texIds2.x != TEX_NONE) {
        float2 tuv;
        uint ttex = matSlotTex(gm.texIds2.x, gm.udimTables.y, hit.uv, tuv);  // a UDIM tint: its own tile
        specTint *= sampleHitTex(hit, ttex, tuv).rgb;
    }
    // Every shading normal (smooth, texture normal map, texture height bump, procedural bump, SVM bump / normal map)
    // passes Cycles' reflection guard here, the one place all of them meet: its mirror bounce never leaves behind Ng.
    N = ensureValidReflection(hit.geomNormal, hit.incoming, N);
    // The coat lies on the smooth surface, not on the base's bumps: Cycles' Principled BSDF takes an unlinked Coat
    // Normal as sd->N (the interpolated shading normal), glTF KHR_materials_clearcoat without clearcoatNormalTexture
    // the geometry normal, OpenPBR geometry_coat_normal the same. Only an authored coat normal (below) bends it.
    // Wave 17 (Rain Alley #3): the coat took the base's bumped N, so a mirror-smooth wet coat (coat 1, roughness
    // 0.05) over cobble normal maps broke into per-cobble glints (0.32x Cycles' smooth wet sheen).
    float3 coatN = ensureValidReflection(hit.geomNormal, hit.incoming, hit.shadeNormal);
#if RT_ENABLE_BUMP
    uint coatKind = (gm.texIds2.z >> 1u) & 3u;
    if (evalBump && coatKind != 0u && gm.texIds2.y != TEX_NONE && coatWeight > 1e-4) {
        // Cycles / OpenPBR coat_normal replaces the base's (bumped) normal for the coat lobe only
        float3 Ns = hit.shadeNormal;
        float3 Tc = hit.tangent - Ns * dot(Ns, hit.tangent);
        Tc = (dot(Tc, Tc) > 1e-8) ? normalize(Tc) : float3(1.0, 0.0, 0.0);
        float3 Bc = cross(Ns, Tc);
        // a UDIM coat normal / height: the tile the hit's UV falls in, sampled at the UV inside it (the height's
        // finite differences step inside that tile)
        float2 cuv;
        uint ctex = matSlotTex(gm.texIds2.y, gm.udimTables.z, hit.uv, cuv);
        float cLod = hitTexLod(hit, ctex);
        float cStr = max(gm.coatBump.x, 0.0);
        if (coatKind == 1u) {
            float3 nm = sampleHitTex(hit, ctex, cuv).xyz * 2.0 - 1.0;
            float3 nMap = normalize(Tc * nm.x + Bc * nm.y + Ns * max(nm.z, 1e-3));
            coatN = normalize(lerp(Ns, nMap, saturate(cStr)));
        } else {
            float h0 = sampleSparseTex(ctex, cuv, cLod).r;
            float eps = (1.0 / 1024.0) * exp2(cLod);
            float hu = sampleSparseTex(ctex, cuv + float2(eps, 0.0), cLod).r;
            float hv = sampleSparseTex(ctex, cuv + float2(0.0, eps), cLod).r;
            // Cycles Bump on the coat normal: world gradient of the height, coat strength / distance / invert
            BumpFrame cf = hitBumpFrame(hit, Ns);
            float cDist = max(gm.coatBump.y, 0.0) * ((gm.coatBump.z > 0.5) ? -1.0 : 1.0);
            if (cf.ok) {
                coatN = cyclesBumpNormal(Ns, bumpGradientUv(cf, (hu - h0) / eps, (hv - h0) / eps), cStr, cDist);
            } else {
                float sc = cStr * max(gm.coatBump.y, 0.0) * 20.0 * ((gm.coatBump.z > 0.5) ? -1.0 : 1.0);
                coatN = normalize(Ns - Tc * ((hu - h0) * sc) - Bc * ((hv - h0) * sc));
            }
        }
        if (dot(coatN, hit.geomNormal) < 0.0) coatN = hit.geomNormal;
        coatN = ensureValidReflection(hit.geomNormal, hit.incoming, coatN);
    }
#endif

#if RT_ENABLE_SVM && SVM_MORE
    if (gSvmSpecTint.w > 0.0) specTint = gSvmSpecTint.rgb;
    if (gSvmAnisoTurn.y > 0.0) anisoRot = gSvmAnisoTurn.x;
    if (gSvmCoatNormal.w > 0.0 && coatWeight > 1e-4) {
        float3 cn = dot(gSvmCoatNormal.xyz, hit.geomNormal) >= 0.0 ? gSvmCoatNormal.xyz : hit.geomNormal;
        coatN = ensureValidReflection(hit.geomNormal, hit.incoming, cn);
    }
#endif

    float3 emit = emitColor * emitStrength;
#if defined(RT_ENABLE_PT_DECALS) && RT_ENABLE_PT_DECALS
    // Projected decals over the base colour (decal_pt.slang; the path tracer only), before lighting, as Cycles mixes
    // them into its Principled base colour. The furnace below still sees white.
    base = ptDecalsOver(hit, base);
#endif
    if (furnace) {
        base = float3(1.0, 1.0, 1.0);
        emit = float3(0.0, 0.0, 0.0);
    }
    // Colours (constants, textures, node graphs) are linear Rec.709, as the transport is.
    specTint = max(specTint, float3(0.0));

    m.baseColor = clamp(base, float3(0.0), float3(1.0));
    m.roughness = clamp(rough, 0.005, 1.0);
    m.alpha = max(m.roughness * m.roughness, 1e-4);
    m.metallic = clamp(metal, 0.0, 1.0);
    m.ior = max(ior, 1.01);
    m.specularLevel = max(specLevel, 0.0);
    m.diffuseRoughness = furnace ? 0.0 : saturate(gm.coatBump.w);
    m.emission = max(emit, float3(0.0));
    m.coatWeight = clamp(coatWeight, 0.0, 1.0);
    m.coatRoughness = clamp(coatRough, 0.005, 1.0);
    m.coatAlpha = max(m.coatRoughness * m.coatRoughness, 1e-4);
    m.coatIor = max(coatIor, 1.01);
    m.coatTint = clamp(coatTint, float3(0.0), float3(1.0));
    m.coatDarkening = saturate(gm.coatExtra.x);
    m.coatAnisotropy = saturate(gm.coatExtra.y);
    m.translucency = saturate(gm.coatExtra.z);
    m.translucentColor = m.translucency > 0.0 ? unpackTranslucentColor(gm.coatExtra.w) : float3(0.0);
    m.transmission = clamp(trans, 0.0, 1.0);
    m.sheenWeight = clamp(sheenWeight, 0.0, 1.0);
    m.sheenRoughness = clamp(sheenRough, 0.05, 1.0);
    m.sheenTint = clamp(sheenTint, float3(0.0), float3(1.0));
    m.opacity = clamp(alpha, 0.0, 1.0);
    m.alphaThreshold = alphaThresh;
    m.normal = N;
    m.geomNormal = hit.geomNormal;
#if RT_ENABLE_EXT_BSDF
    uint radialAxis = (gm.texIds1.z >> 4u) & 3u;
    if (radialAxis != 0u) {
        float3 ax = (radialAxis == 1u) ? float3(1.0, 0.0, 0.0) : (radialAxis == 2u) ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, 1.0);
        float3 radLocal = cross(ax, hit.localPos);
        GpuInstance inst = gInstances[hit.instanceIdx];
        float3 radWorld = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, radLocal);
        float3 radProj = radWorld - N * dot(radWorld, N);
        if (dot(radProj, radProj) > 1e-6) {
            m.tangent = normalize(radProj);
        } else {
            m.tangent = hit.tangent;
        }
    } else {
        m.tangent = hit.tangent;
    }
#else
    m.tangent = hit.tangent;
#endif
    m.anisotropy = clamp(aniso, 0.0, 0.99);
    m.anisoRotation = anisoRot;
    // OpenPBR geometry_coat_tangent (the surface program's slot 20) when authored, else the surface's tangent
    m.coatTangent = m.tangent;
#if RT_ENABLE_SVM
    if (dot(gSvmCoatTangent, gSvmCoatTangent) > 1e-8) m.coatTangent = normalize(gSvmCoatTangent);
#endif
    m.subsurfWeight = furnace ? 0.0 : clamp(subsurfWeight, 0.0, 1.0);
    m.subsurfRadius = max(subsurfRadius, float3(0.01));
    m.subsurfScale = subsurfScale;
    m.hairRadialRoughness = hairRadRgh;
    m.hairShiftRad = hairShift;
    m.isHair = isHair && !furnace;
    m.isThinWalled = (gm.texIds1.z & 0x40u) != 0u;
    m.thinFilmThickness = furnace ? 0.0 : max(gm.subsurfColorRadius.w, 0.0);
#if RT_ENABLE_SVM && SVM_MORE
    if (gSvmThinFilm.y > 0.0 && !furnace) m.thinFilmThickness = gSvmThinFilm.x;
#endif
    uint tfIorRaw = (gm.texIds1.z >> 16u) & 0xFFFFu;
    m.thinFilmIor = (tfIorRaw > 0u) ? (float(tfIorRaw) * 1e-4) : 1.33;
    uint dispScaleRaw = (gm.texIds1.w >> 8u) & 0xFFu;
    uint dispAbbeRaw = (gm.texIds1.w >> 16u) & 0xFFFu;
    m.dispersionScale = furnace ? 0.0 : (float(dispScaleRaw) * (1.0 / 255.0));
    m.dispersionAbbe = (dispAbbeRaw > 0u) ? max(float(dispAbbeRaw) * 0.05, 1.0) : 20.0;
    m.specTint = furnace ? float3(1.0) : specTint;
    m.coatNormal = coatN;
    m.sssG = clamp(gm.specTintSssG.w, -0.9, 0.9);
    m.sigmaA = (m.isThinWalled || furnace) ? float3(0.0) : max(gm.sigmaA.rgb, float3(0.0));
    m.fullDetail = ((gm.texIds2.z & 1u) != 0u) || ((gCam.sceneParams.z & 32u) != 0u);
    return m;
}

// --- Anisotropic GGX & Chiang/Marschner Hair Helpers ---
#if RT_ENABLE_EXT_BSDF

void anisoFrame(float3 N, float3 tangentHint, float rotTurns, out float3 T, out float3 B) {
    float3 t0 = tangentHint - N * dot(N, tangentHint);
    if (dot(t0, t0) > 1e-6) {
        T = normalize(t0);
        B = cross(N, T);
    } else {
        buildOnb(N, T, B);
    }
    if (abs(rotTurns) > 1e-5) {
        float ang = rotTurns * TWO_PI;
        float ca = cos(ang), sa = sin(ang);
        float3 tRot = T * ca + B * sa;
        B = cross(N, tRot);
        T = tRot;
    }
}

// OpenPBR 1.1 roughness anisotropy (the coat's: coat_roughness / coat_roughness_anisotropy):
//   alpha_t = r^2 sqrt(2 / (1 + (1 - a)^2)),  alpha_b = (1 - a) alpha_t   (alpha_t^2 + alpha_b^2 = 2 r^4)
// a = 0 gives alpha_t = alpha_b = r^2, the isotropic lobe.
void openPbrAnisoAlphas(float r, float a, out float at, out float ab) {
    float s = 1.0 - saturate(a);
    at = max(r * r * sqrt(2.0 / (1.0 + s * s)), 1e-4);
    ab = max(s * at, 1e-4);
}

void anisoAlphas(float alpha, float aniso, out float ax, out float ay) {
    float aspect = sqrt(max(1.0 - 0.9 * clamp(aniso, 0.0, 0.99), 0.05));
    ax = max(alpha / aspect, 1e-4);
    ay = max(alpha * aspect, 1e-4);
}

float ggxDAniso(float3 hLocal, float ax, float ay) {
    float d = (hLocal.x * hLocal.x) / (ax * ax) + (hLocal.y * hLocal.y) / (ay * ay) + hLocal.z * hLocal.z;
    return 1.0 / max(PI * ax * ay * d * d, 1e-12);
}

float ggxG1Aniso(float3 vLocal, float ax, float ay) {
    float vz = max(vLocal.z, 1e-5);
    float len2 = (ax * vLocal.x) * (ax * vLocal.x) + (ay * vLocal.y) * (ay * vLocal.y);
    return 2.0 * vz / max(vz + sqrt(len2 + vz * vz), 1e-7);
}

float ggxG2Aniso(float3 vLocal, float3 lLocal, float ax, float ay) {
    float vz = max(vLocal.z, 1e-5);
    float lz = max(lLocal.z, 1e-5);
    float lv = lz * sqrt((ax * vLocal.x) * (ax * vLocal.x) + (ay * vLocal.y) * (ay * vLocal.y) + vz * vz);
    float ll = vz * sqrt((ax * lLocal.x) * (ax * lLocal.x) + (ay * lLocal.y) * (ay * lLocal.y) + lz * lz);
    return 2.0 * vz * lz / max(lv + ll, 1e-7);
}

float3 sampleGgxVndfAniso(float3 Ve, float ax, float ay, float2 u) {
    float3 Vh = normalize(float3(ax * Ve.x, ay * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    float3 T1 = lensq > 1e-7 ? float3(-Vh.y, Vh.x, 0.0) * rsqrt(lensq) : float3(1.0, 0.0, 0.0);
    float3 T2 = cross(Vh, T1);
    float r = sqrt(u.x);
    float phi = TWO_PI * u.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;
    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return normalize(float3(ax * Nh.x, ay * Nh.y, max(0.0, Nh.z)));
}

#if RT_ENABLE_HAIR
// Luna v3 M5-B §4: exact Chiang et al. 2016 hair BSDF (curves.slang) -- R / TT / TRT + residual lobes, longitudinal
// M_p and azimuthal N_p sampled by their exact inverse CDFs, no weight clamp. Only the BSDF part of curves.slang is
// pulled in here (no curve kernels, no curve segment buffer).
#ifndef CV_ENABLE_KERNELS
#define CV_ENABLE_KERNELS 0
#endif
#ifndef CV_ENABLE_TRACE
#define CV_ENABLE_TRACE 0
#endif
#include "curves.slang"

// The cosine every caller multiplies a hair BSDF value by (NEE: f * hairCosFactor * Li / pdf). evalHairBsdf divides
// Chiang's throughput f*|cos| by this same factor, so the product is exactly Chiang's sum_p M_p A_p N_p whatever the
// shading normal of the strand geometry is. The 0.15 floor keeps strand silhouettes (normal ~ perpendicular to the
// light) from dividing by ~0; it cancels exactly, so it biases nothing.
float hairCosFactor(EvalMaterial m, float3 wi) {
    return max(abs(dot(m.normal, wi)), 0.15);
}

// Chiang 2016 parameters at a hair shading point. Units / spaces: wo, wi world directions; the fiber frame is built
// from m.tangent (curve direction) and wo (curves.slang hairFrame). sigma_a from the base colour by Chiang's
// reflectance inversion (eq. 9, the azimuthal roughness betaN); eta = max(IOR, 1.55) (as the previous hair lobe);
// h = the shading normal's signed offset across the fiber in [-1, 1]; betaM = roughness (longitudinal), betaN =
// hair radial roughness, alpha = cuticle tilt in radians (rostrum hair shift; Chiang's default is 2 degrees).
HairChiangParams hairChiangParamsOf(EvalMaterial m, HairFrame f) {
    float betaN = clamp(m.hairRadialRoughness, 0.05, 1.0);
    float3 sigmaA = hairSigmaAFromReflectance(clamp(m.baseColor, float3(1e-4), float3(1.0)), betaN);
    float eta = max(m.ior, 1.55);
    float h = hairOffsetH(f, m.normal);
    float betaM = clamp(m.roughness, 0.04, 1.0);
    return hairChiangSetup(sigmaA, eta, h, betaM, betaN, m.hairShiftRad);
}

BsdfEval evalHairBsdf(EvalMaterial m, float3 wo, float3 wi) {
    BsdfEval res;
    res.diffuse = float3(0.0);
    res.specular = float3(0.0);
    res.pdf = 0.0;
    HairFrame f = hairFrame(m.tangent, wo);
    HairChiangParams hp = hairChiangParamsOf(m, f);
    HairChiangEval e = evalHairChiang(hp, hairToLocal(f, wo), hairToLocal(f, wi));
    if (!(e.pdf > 0.0) || isinf(e.pdf)) return res;
    // value such that value * hairCosFactor(m, wi) == fCos (Chiang's throughput); all lobes are glossy
    res.specular = e.fCos / hairCosFactor(m, wi);
    res.pdf = e.pdf;
    return res;
}

BsdfSample sampleHairBsdf(EvalMaterial m, float3 wo, inout uint rng) {
    BsdfSample s;
    s.isDiffuseTrans = false;
    s.wi = float3(0, 1, 0);
    s.weight = float3(0.0);
    s.pdf = 0.0;
    s.isSpecular = false;
    s.isTransmission = false;
    s.diffFrac = float3(0.0);
    s.noDgBudget = false;

    HairFrame f = hairFrame(m.tangent, wo);
    HairChiangParams hp = hairChiangParamsOf(m, f);
    float4 u = float4(rand01(rng), rand01(rng), rand01(rng), rand01(rng));
    HairChiangSample cs = sampleHairChiang(hp, hairToLocal(f, wo), u);
    if (!cs.valid) return s;
    s.wi = normalize(hairToWorld(f, cs.wi));
    s.weight = cs.weight;      // exact f*|cos| / pdf, no clamp
    s.pdf = cs.pdf;
    // Chiang 2016 R / TT / TRT are glossy lobes: the bounce counts against glossyBounces and the ray is a glossy ray
    // (Cycles' principled hair), not a diffuse one that starves at diffuseBounces
    s.isSpecular = true;
    // Wave 17 (optics portrait, white brush tips 0.54x Cycles, dark band 0.93x): TT is a transmission bounce, so it
    // spends no glossy budget (Cycles: transmission_bounce). Counting it against glossyBounces cut a white strand's
    // light off after a few fibres of a dense knot, where TT carries most of it; dark hair absorbs TT and never noticed.
    s.noDgBudget = (cs.lobe == 1);
    // isTransmission stays false even for TT: the lobes have finite pdfs (MIS applies) and a fiber is no medium
    // (no IOR stack push); the integrators offset a hair's next ray to the side wi leaves on.
    return s;
}
#endif // RT_ENABLE_HAIR
#endif

// --- Microfacet GGX Helpers ---

// fresnelSchlick / fresnelF82Tint live in common.slang so caustics_vcm.slang shares them too.

float fresnelDielectric(float cosThetaI, float etaI, float etaT) {
    cosThetaI = clamp(cosThetaI, -1.0, 1.0);
    if (cosThetaI < 0.0) {
        float tmp = etaI; etaI = etaT; etaT = tmp;
        cosThetaI = -cosThetaI;
    }
    float sinThetaI = sqrt(max(0.0, 1.0 - cosThetaI * cosThetaI));
    float sinThetaT = (etaI / etaT) * sinThetaI;
    if (sinThetaT >= 1.0) return 1.0;
    float cosThetaT = sqrt(max(0.0, 1.0 - sinThetaT * sinThetaT));
    float rParl = ((etaT * cosThetaI) - (etaI * cosThetaT)) / ((etaT * cosThetaI) + (etaI * cosThetaT));
    float rPerp = ((etaI * cosThetaI) - (etaT * cosThetaT)) / ((etaI * cosThetaI) + (etaT * cosThetaT));
    return 0.5 * (rParl * rParl + rPerp * rPerp);
}

float ggxD(float NoH, float alpha) {
    float a2 = alpha * alpha;
    float d = (NoH * NoH) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-12);
}

float ggxG1(float NoV, float alpha) {
    float a2 = alpha * alpha;
    return 2.0 * NoV / max(NoV + sqrt(a2 + (1.0 - a2) * NoV * NoV), 1e-7);
}

float ggxG2(float NoV, float NoL, float alpha) {
    float a2 = alpha * alpha;
    float lv = NoL * sqrt(a2 + (1.0 - a2) * NoV * NoV);
    float ll = NoV * sqrt(a2 + (1.0 - a2) * NoL * NoL);
    return 2.0 * NoV * NoL / max(lv + ll, 1e-7);
}

// GGX directional albedo table (height-correlated Smith G2, the ggxD/ggxG2 above), generated by
// engine/tools/gen_ggx_albedo_lut.py. Rows: roughness r = i/15 (alpha = r^2). Columns: NoV = (j/31)^2.
//   A = Int (1 - (1 - VoH)^5) f_ss(F=1) NoL dwi,   B = Int (1 - VoH)^5 f_ss(F=1) NoL dwi
// so the Schlick single-scatter albedo for F0 is F0 * A + B, and the white albedo E = A + B.
// Bilinear lookup error <= 0.015 (worst near-mirror at grazing); no clamping to 0 at grazing.
static const uint GGX_ALB_NR = 16u;
static const uint GGX_ALB_NM = 32u;
// Wave 24: the path tracer's kernels read the two tables from gGgxAlb (binding 54, 512 float2 = (A, B), uploaded once
// by renderer.rs, which parses them from the arrays below: one source). As dynamically indexed static const arrays
// they were 4 KB of constant data in every wf_shade_* kernel. The raster viewport (its own layout) keeps the arrays.
#if !defined(LUNA_RASTER)
#define GGX_ALB_FROM_BUFFER 1
[[vk::binding(54, 0)]] StructuredBuffer<float2> gGgxAlb;
#else
#define GGX_ALB_FROM_BUFFER 0
#endif
#if !GGX_ALB_FROM_BUFFER
static const float GGX_ALB_A[512] = {
    0.00050, 0.00519, 0.02064, 0.04596, 0.08052, 0.12348, 0.17379, 0.23024, 0.29149, 0.35613, 0.42270, 0.48975, 0.55589, 0.61980, 0.68034, 0.73651, 0.78751, 0.83280, 0.87204, 0.90513, 0.93221, 0.95361, 0.96987, 0.98164, 0.98968, 0.99478, 0.99771, 0.99918, 0.99979, 0.99997, 1.00000, 1.00000,
    0.08800, 0.07892, 0.06424, 0.06929, 0.09424, 0.13234, 0.17979, 0.23441, 0.29442, 0.35833, 0.42427, 0.49085, 0.55664, 0.62030, 0.68066, 0.73669, 0.78761, 0.83283, 0.87203, 0.90510, 0.93216, 0.95357, 0.96983, 0.98161, 0.98965, 0.99476, 0.99769, 0.99917, 0.99978, 0.99997, 1.00000, 1.00000,
    0.23715, 0.23215, 0.21779, 0.20188, 0.19482, 0.20378, 0.22964, 0.26946, 0.31941, 0.37612, 0.43694, 0.49970, 0.56257, 0.62413, 0.68278, 0.73756, 0.78770, 0.83273, 0.87165, 0.90451, 0.93150, 0.95291, 0.96924, 0.98111, 0.98927, 0.99448, 0.99751, 0.99906, 0.99972, 0.99994, 0.99999, 1.00000,
    0.38789, 0.38511, 0.37646, 0.36419, 0.35187, 0.34427, 0.34600, 0.35985, 0.38625, 0.42373, 0.46978, 0.52155, 0.57638, 0.63195, 0.68637, 0.73813, 0.78603, 0.82934, 0.86732, 0.89998, 0.92700, 0.94858, 0.96524, 0.97762, 0.98645, 0.99273, 0.99652, 0.99846, 0.99937, 0.99975, 0.99990, 0.99997,
    0.52069, 0.51902, 0.51367, 0.50552, 0.49588, 0.48669, 0.48043, 0.47967, 0.48689, 0.50323, 0.52837, 0.56132, 0.60038, 0.64349, 0.68852, 0.73352, 0.77682, 0.81711, 0.85347, 0.88531, 0.91232, 0.93448, 0.95212, 0.96551, 0.97519, 0.98206, 0.98665, 0.98928, 0.99069, 0.99141, 0.99179, 0.99204,
    0.62968, 0.62850, 0.62469, 0.61867, 0.61102, 0.60329, 0.59698, 0.59268, 0.59186, 0.59583, 0.60553, 0.62133, 0.64301, 0.66981, 0.70052, 0.73373, 0.76802, 0.80188, 0.83406, 0.86356, 0.88971, 0.91214, 0.93075, 0.94563, 0.95716, 0.96576, 0.97194, 0.97619, 0.97932, 0.98130, 0.98253, 0.98335,
    0.71530, 0.71426, 0.71088, 0.70542, 0.69903, 0.69285, 0.68639, 0.68039, 0.67654, 0.67490, 0.67622, 0.68115, 0.69047, 0.70389, 0.72109, 0.74148, 0.76425, 0.78847, 0.81311, 0.83722, 0.85999, 0.88077, 0.89913, 0.91486, 0.92793, 0.93851, 0.94685, 0.95337, 0.95838, 0.96231, 0.96535, 0.96822,
    0.78067, 0.77955, 0.77588, 0.76987, 0.76437, 0.75773, 0.75088, 0.74439, 0.73849, 0.73384, 0.73064, 0.72973, 0.73107, 0.73513, 0.74206, 0.75164, 0.76361, 0.77755, 0.79297, 0.80938, 0.82606, 0.84243, 0.85799, 0.87235, 0.88526, 0.89661, 0.90641, 0.91475, 0.92178, 0.92776, 0.93289, 0.93723,
    0.82967, 0.82831, 0.82385, 0.81762, 0.81107, 0.80343, 0.79563, 0.78789, 0.78032, 0.77328, 0.76724, 0.76227, 0.75865, 0.75678, 0.75659, 0.75841, 0.76204, 0.76748, 0.77460, 0.78307, 0.79256, 0.80274, 0.81331, 0.82393, 0.83432, 0.84426, 0.85357, 0.86218, 0.87006, 0.87727, 0.88385, 0.88977,
    0.86599, 0.86429, 0.85866, 0.85174, 0.84340, 0.83462, 0.82519, 0.81559, 0.80606, 0.79679, 0.78801, 0.77988, 0.77262, 0.76636, 0.76125, 0.75739, 0.75492, 0.75379, 0.75404, 0.75559, 0.75835, 0.76215, 0.76687, 0.77234, 0.77834, 0.78472, 0.79132, 0.79802, 0.80476, 0.81144, 0.81802, 0.82447,
    0.89278, 0.89063, 0.88352, 0.87555, 0.86556, 0.85466, 0.84317, 0.83135, 0.81943, 0.80763, 0.79610, 0.78497, 0.77445, 0.76458, 0.75548, 0.74728, 0.74003, 0.73379, 0.72861, 0.72449, 0.72146, 0.71945, 0.71845, 0.71839, 0.71922, 0.72083, 0.72314, 0.72611, 0.72964, 0.73365, 0.73810, 0.74295,
    0.91250, 0.90983, 0.90142, 0.89165, 0.87971, 0.86651, 0.85258, 0.83815, 0.82357, 0.80892, 0.79443, 0.78024, 0.76648, 0.75322, 0.74055, 0.72856, 0.71730, 0.70682, 0.69717, 0.68838, 0.68047, 0.67347, 0.66737, 0.66216, 0.65785, 0.65443, 0.65184, 0.65010, 0.64915, 0.64895, 0.64948, 0.65071,
    0.92705, 0.92377, 0.91414, 0.90201, 0.88792, 0.87233, 0.85562, 0.83831, 0.82072, 0.80304, 0.78540, 0.76800, 0.75094, 0.73431, 0.71820, 0.70269, 0.68780, 0.67357, 0.66007, 0.64728, 0.63526, 0.62401, 0.61354, 0.60386, 0.59500, 0.58693, 0.57966, 0.57319, 0.56751, 0.56261, 0.55849, 0.55513,
    0.93782, 0.93388, 0.92285, 0.90865, 0.89200, 0.87353, 0.85392, 0.83355, 0.81272, 0.79181, 0.77088, 0.75013, 0.72974, 0.70976, 0.69029, 0.67139, 0.65312, 0.63548, 0.61853, 0.60227, 0.58672, 0.57189, 0.55778, 0.54440, 0.53174, 0.51979, 0.50858, 0.49807, 0.48827, 0.47916, 0.47075, 0.46303,
    0.94585, 0.94118, 0.92861, 0.91213, 0.89269, 0.87136, 0.84868, 0.82505, 0.80093, 0.77661, 0.75233, 0.72823, 0.70448, 0.68120, 0.65847, 0.63635, 0.61490, 0.59416, 0.57414, 0.55486, 0.53632, 0.51853, 0.50147, 0.48515, 0.46956, 0.45467, 0.44048, 0.42696, 0.41411, 0.40191, 0.39034, 0.37938,
    0.95187, 0.94640, 0.93215, 0.91320, 0.89114, 0.86672, 0.84080, 0.81384, 0.78632, 0.75858, 0.73090, 0.70347, 0.67644, 0.64997, 0.62414, 0.59903, 0.57470, 0.55117, 0.52848, 0.50664, 0.48565, 0.46551, 0.44619, 0.42771, 0.41002, 0.39312, 0.37698, 0.36158, 0.34688, 0.33288, 0.31953, 0.30683,
};
static const float GGX_ALB_B[512] = {
    0.99950, 0.99481, 0.97936, 0.95404, 0.91948, 0.87652, 0.82621, 0.76976, 0.70851, 0.64387, 0.57730, 0.51025, 0.44411, 0.38020, 0.31966, 0.26349, 0.21249, 0.16720, 0.12796, 0.09487, 0.06779, 0.04639, 0.03013, 0.01836, 0.01032, 0.00522, 0.00229, 0.00082, 0.00021, 0.00003, 0.00000, 0.00000,
    0.90749, 0.87635, 0.82889, 0.84807, 0.86624, 0.85026, 0.81192, 0.76131, 0.70319, 0.64087, 0.57526, 0.50883, 0.44314, 0.37954, 0.31923, 0.26322, 0.21233, 0.16712, 0.12793, 0.09487, 0.06781, 0.04641, 0.03015, 0.01838, 0.01034, 0.00524, 0.00230, 0.00082, 0.00021, 0.00003, 0.00000, 0.00000,
    0.76173, 0.75602, 0.73745, 0.71430, 0.69824, 0.69273, 0.68764, 0.67168, 0.64102, 0.59769, 0.54564, 0.48849, 0.42914, 0.37017, 0.31295, 0.25916, 0.20994, 0.16611, 0.12762, 0.09495, 0.06810, 0.04678, 0.03052, 0.01870, 0.01058, 0.00541, 0.00240, 0.00088, 0.00023, 0.00004, 0.00000, 0.00000,
    0.61161, 0.60963, 0.60229, 0.59077, 0.57627, 0.56101, 0.54658, 0.53235, 0.51555, 0.49309, 0.46329, 0.42634, 0.38376, 0.33778, 0.29062, 0.24429, 0.20036, 0.16015, 0.12432, 0.09356, 0.06786, 0.04714, 0.03116, 0.01940, 0.01123, 0.00597, 0.00281, 0.00111, 0.00035, 0.00008, 0.00001, 0.00000,
    0.47901, 0.47791, 0.47393, 0.46686, 0.45733, 0.44555, 0.43198, 0.41709, 0.40094, 0.38309, 0.36265, 0.33887, 0.31143, 0.28063, 0.24736, 0.21290, 0.17862, 0.14581, 0.11557, 0.08869, 0.06564, 0.04661, 0.03157, 0.02019, 0.01204, 0.00661, 0.00327, 0.00139, 0.00048, 0.00012, 0.00002, 0.00000,
    0.37011, 0.36929, 0.36646, 0.36132, 0.35422, 0.34524, 0.33459, 0.32234, 0.30868, 0.29367, 0.27727, 0.25935, 0.23978, 0.21851, 0.19572, 0.17182, 0.14742, 0.12331, 0.10026, 0.07901, 0.06013, 0.04399, 0.03076, 0.02041, 0.01272, 0.00735, 0.00387, 0.00180, 0.00073, 0.00024, 0.00006, 0.00001,
    0.28452, 0.28384, 0.28154, 0.27752, 0.27163, 0.26458, 0.25605, 0.24622, 0.23524, 0.22315, 0.21002, 0.19598, 0.18109, 0.16541, 0.14904, 0.13215, 0.11501, 0.09796, 0.08141, 0.06578, 0.05149, 0.03887, 0.02816, 0.01944, 0.01269, 0.00774, 0.00435, 0.00221, 0.00098, 0.00037, 0.00010, 0.00002,
    0.21915, 0.21856, 0.21658, 0.21317, 0.20844, 0.20243, 0.19542, 0.18747, 0.17865, 0.16896, 0.15854, 0.14754, 0.13601, 0.12410, 0.11190, 0.09955, 0.08719, 0.07500, 0.06319, 0.05198, 0.04160, 0.03224, 0.02409, 0.01725, 0.01174, 0.00753, 0.00449, 0.00244, 0.00118, 0.00048, 0.00015, 0.00002,
    0.17013, 0.16960, 0.16782, 0.16489, 0.16092, 0.15574, 0.14988, 0.14328, 0.13610, 0.12827, 0.11995, 0.11124, 0.10224, 0.09305, 0.08377, 0.07452, 0.06538, 0.05648, 0.04793, 0.03985, 0.03235, 0.02556, 0.01956, 0.01441, 0.01016, 0.00679, 0.00425, 0.00245, 0.00126, 0.00056, 0.00019, 0.00003,
    0.13377, 0.13328, 0.13163, 0.12905, 0.12560, 0.12123, 0.11603, 0.11053, 0.10457, 0.09813, 0.09139, 0.08440, 0.07728, 0.07009, 0.06292, 0.05585, 0.04896, 0.04233, 0.03602, 0.03011, 0.02465, 0.01970, 0.01532, 0.01153, 0.00834, 0.00575, 0.00374, 0.00226, 0.00123, 0.00058, 0.00021, 0.00004,
    0.10695, 0.10647, 0.10488, 0.10257, 0.09948, 0.09567, 0.09117, 0.08629, 0.08135, 0.07594, 0.07037, 0.06467, 0.05894, 0.05323, 0.04759, 0.04210, 0.03681, 0.03178, 0.02704, 0.02264, 0.01861, 0.01497, 0.01175, 0.00896, 0.00660, 0.00466, 0.00312, 0.00196, 0.00112, 0.00056, 0.00022, 0.00005,
    0.08717, 0.08669, 0.08514, 0.08298, 0.08016, 0.07675, 0.07280, 0.06838, 0.06415, 0.05959, 0.05489, 0.05016, 0.04547, 0.04084, 0.03634, 0.03200, 0.02787, 0.02398, 0.02036, 0.01703, 0.01401, 0.01130, 0.00892, 0.00686, 0.00511, 0.00366, 0.00251, 0.00161, 0.00095, 0.00050, 0.00021, 0.00005,
    0.07255, 0.07207, 0.07053, 0.06845, 0.06579, 0.06266, 0.05912, 0.05523, 0.05131, 0.04746, 0.04339, 0.03944, 0.03551, 0.03169, 0.02803, 0.02456, 0.02128, 0.01823, 0.01543, 0.01286, 0.01057, 0.00853, 0.00674, 0.00520, 0.00390, 0.00283, 0.00196, 0.00129, 0.00078, 0.00042, 0.00018, 0.00005,
    0.06170, 0.06119, 0.05966, 0.05759, 0.05504, 0.05209, 0.04884, 0.04533, 0.04171, 0.03831, 0.03485, 0.03138, 0.02809, 0.02490, 0.02187, 0.01904, 0.01640, 0.01397, 0.01176, 0.00977, 0.00800, 0.00644, 0.00509, 0.00393, 0.00296, 0.00216, 0.00151, 0.00101, 0.00062, 0.00035, 0.00016, 0.00004,
    0.05359, 0.05305, 0.05149, 0.04940, 0.04690, 0.04408, 0.04102, 0.03781, 0.03452, 0.03135, 0.02834, 0.02534, 0.02248, 0.01978, 0.01726, 0.01491, 0.01275, 0.01080, 0.00904, 0.00747, 0.00609, 0.00489, 0.00385, 0.00298, 0.00224, 0.00164, 0.00116, 0.00078, 0.00049, 0.00028, 0.00013, 0.00004,
    0.04748, 0.04689, 0.04528, 0.04316, 0.04067, 0.03792, 0.03500, 0.03200, 0.02898, 0.02604, 0.02332, 0.02071, 0.01820, 0.01589, 0.01374, 0.01179, 0.01001, 0.00842, 0.00700, 0.00575, 0.00467, 0.00373, 0.00293, 0.00226, 0.00170, 0.00124, 0.00088, 0.00059, 0.00038, 0.00022, 0.00011, 0.00003,
};

#endif // !GGX_ALB_FROM_BUFFER

float2 ggxAlbAt(uint i) {
#if GGX_ALB_FROM_BUFFER
    return gGgxAlb[i];
#else
    return float2(GGX_ALB_A[i], GGX_ALB_B[i]);
#endif
}

// Split-sum (A, B): single-scatter GGX albedo = F0 * A + B, white albedo E = A + B.
float2 ggxSplitSum(float NoV, float roughness) {
    float x = sqrt(saturate(NoV)) * float(GGX_ALB_NM - 1u);
    float y = saturate(roughness) * float(GGX_ALB_NR - 1u);
    uint x0 = min(uint(x), GGX_ALB_NM - 2u);
    uint y0 = min(uint(y), GGX_ALB_NR - 2u);
    float fx = saturate(x - float(x0));
    float fy = saturate(y - float(y0));
    uint i00 = y0 * GGX_ALB_NM + x0;
    uint i10 = i00 + GGX_ALB_NM;
    float2 t00 = ggxAlbAt(i00);
    float2 t01 = ggxAlbAt(i00 + 1u);
    float2 t10 = ggxAlbAt(i10);
    float2 t11 = ggxAlbAt(i10 + 1u);
    return saturate(lerp(lerp(t00, t01, fx), lerp(t10, t11, fx), fy));
}

// White (F = 1) single-scatter directional albedo E(NoV, roughness) of height-correlated GGX.
float ggxDirectionalAlbedo(float NoV, float roughness) {
    float2 ab = ggxSplitSum(NoV, roughness);
    return clamp(ab.x + ab.y, 0.05, 1.0);
}

// Hemispherical-average Schlick Fresnel: F_avg = F0 + (1 - F0) / 21.
float3 fresnelSchlickAvg(float3 F0) { return F0 + (float3(1.0) - F0) * (1.0 / 21.0); }

// Turquin 2019 multi-scatter energy compensation coupled to F_avg: 1 + F_avg (1 - E) / E.
float3 ggxMultiScatterComp(float E, float3 Favg) {
    return float3(1.0) + Favg * ((1.0 - E) / max(E, 0.05));
}

// Total directional reflectance of the dielectric GGX specular lobe (single scatter x multi-scatter
// compensation), the exact albedo of the lobe evalBsdfV draws: specScale * Schlick(VoH, f0) * f_ss * msComp.
// specScale = saturate(specularLevel * 2) gates the whole lobe, so specularLevel 0 reflects nothing at
// any angle (Schlick(VoH, 0) alone still reaches 1 at grazing).
float dielectricSpecReflectance(float NoV, float roughness, float f0, float specScale) {
    float2 ab = ggxSplitSum(NoV, roughness);
    float E = clamp(ab.x + ab.y, 0.05, 1.0);
    float single = specScale * (f0 * ab.x + ab.y);
    float Favg = specScale * (f0 + (1.0 - f0) * (1.0 / 21.0));
    float ms = 1.0 + Favg * ((1.0 - E) / E);
    return clamp(single * ms, 0.0, 0.99);
}

float dielectricSpecReflectance(float NoV, float roughness, float f0) {
    return dielectricSpecReflectance(NoV, roughness, f0, 1.0);
}

// Heitz 2018 GGX VNDF sampling in tangent space (+Z = normal)
float3 sampleGgxVndf(float3 Ve, float alpha, float2 u) {
    float3 Vh = normalize(float3(alpha * Ve.x, alpha * Ve.y, Ve.z));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    float3 T1 = lensq > 1e-7 ? float3(-Vh.y, Vh.x, 0.0) * rsqrt(lensq) : float3(1.0, 0.0, 0.0);
    float3 T2 = cross(Vh, T1);
    float r = sqrt(u.x);
    float phi = TWO_PI * u.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;
    float3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return normalize(float3(alpha * Nh.x, alpha * Nh.y, max(0.0, Nh.z)));
}

float3 sampleCosineHemisphere(float2 u) {
    float r = sqrt(u.x);
    float phi = TWO_PI * u.y;
    return float3(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u.x)));
}

struct BsdfEval {
    float3 diffuse;  // f_diffuse * NoL (or unweighted f; we return f without NoL!)
    float3 specular;
    float pdf;
};

struct BsdfSample {
    float3 wi;       // sampled world direction
    float3 weight;   // f * |NoL| / pdf
    float pdf;
    bool isSpecular;
    bool isTransmission;
    float3 diffFrac;
    // the bounce consumes no diffuse / glossy budget: Cycles path_state_next counts a LABEL_TRANSMIT bounce (Chiang
    // hair's TT, LABEL_TRANSMIT | LABEL_GLOSSY) against max_transmission_bounce, not max_glossy_bounce. Luna's
    // transmission has no budget of its own (maxBounces ends it), as isTransmission samples.
    bool noDgBudget;
    // a Translucent BSDF bounce: diffuse light through to the far side (no medium entered, never delta-like: the
    // integrators treat it as a diffuse bounce leaving from the back of the surface)
    bool isDiffuseTrans = false;
};

float3 dielectricF0(EvalMaterial m) {
    float f = (m.ior - 1.0) / (m.ior + 1.0);
    float f0 = clamp(f * f * m.specularLevel * 2.0, 0.0, 1.0);
    return float3(f0, f0, f0);
}

// Dielectric specular lobe weight: specularLevel 0.5 = 1 (the IOR's Fresnel), 0 = no specular at ALL angles.
// dielectricF0 already scales F0, but Schlick(VoH, 0) still reaches 1 at grazing, so the whole lobe is gated.
float dielectricSpecScale(EvalMaterial m) {
    return saturate(m.specularLevel * 2.0);
}

// Wave 16: per-channel white normalisation of the Fourier sensitivity. The Gaussian fit is normalised so a constant
// spectrum (zero OPD) is XYZ (1, 1, 1), the equal-energy white; XYZ -> Rec.709 maps that to (1.205, 0.948, 0.909),
// so every interference term came out red-heavy (a bright metal under a 300-420 nm film: R up to +10 % per bounce
// against a spectral reference; luminance within 2 %). Cycles' per-channel
// RGB sensitivity table (iridescence_lookup_sensitivity_channel) integrates each channel's matching function to 1, so
// a flat spectrum is (1, 1, 1): dividing by xyzToRec709(1, 1, 1) is the same thing (the transform is linear).
float3 thinFilmWhiteNorm() {
    return 1.0 / xyzToRec709(float3(1.0));
}

// Belcour & Barla (SIGGRAPH 2017) / Cycles 4.2 Spectral Airy Thin-Film Iridescence
// Analytic CIE 1931 XYZ Fourier sensitivity integration (zero banding, energy-conserving [0, 1])
float3 thinFilmEvalSensitivity(float opdNm, float shift) {
    float phase = TWO_PI * opdNm * 1e-9;
    float3 val = float3(5.4856e-13, 4.4201e-13, 5.2481e-13);
    float3 pos = float3(1.6810e+06, 1.7953e+06, 2.2084e+06);
    float3 var = float3(4.3278e+09, 9.3046e+09, 6.6121e+09);
    float3 xyz = val * sqrt(TWO_PI * var) * cos(pos * phase + shift) * exp(-(phase * phase) * var);
    xyz.x += 9.7470e-14 * sqrt(TWO_PI * 4.5282e+09) * cos(2.2399e+06 * phase + shift) * exp(-(phase * phase) * 4.5282e+09);
    xyz /= 1.0685e-7;
    return xyzToRec709(xyz) * thinFilmWhiteNorm();
}

// The same Fourier sensitivity split into its cos and sin parts at shift 0 (linear RGB): the channel c's term at
// shift phi is rgbC.c cos(phi) - rgbS.c sin(phi) (cos(x + phi) = cos x cos phi - sin x sin phi; the XYZ -> RGB matrix
// is linear). A conductor's reflection phase differs per channel, so it cannot be one shared shift.
void thinFilmSensitivityCS(float opdNm, out float3 rgbC, out float3 rgbS) {
    float phase = TWO_PI * opdNm * 1e-9;
    float3 val = float3(5.4856e-13, 4.4201e-13, 5.2481e-13);
    float3 pos = float3(1.6810e+06, 1.7953e+06, 2.2084e+06);
    float3 var = float3(4.3278e+09, 9.3046e+09, 6.6121e+09);
    float3 g = val * sqrt(TWO_PI * var) * exp(-(phase * phase) * var);
    float3 xc = g * cos(pos * phase);
    float3 xs = g * sin(pos * phase);
    float gx = 9.7470e-14 * sqrt(TWO_PI * 4.5282e+09) * exp(-(phase * phase) * 4.5282e+09);
    xc.x += gx * cos(2.2399e+06 * phase);
    xs.x += gx * sin(2.2399e+06 * phase);
    float3 wn = thinFilmWhiteNorm();
    rgbC = xyzToRec709(xc / 1.0685e-7) * wn;
    rgbS = xyzToRec709(xs / 1.0685e-7) * wn;
}

// Cycles fresnel_conductor_polarized (bsdf_util.h, its F82 branch) at the film -> metal interface, per channel:
// cosi inside the film, etaF = the film's IOR, the metal's n + ik and its F82 reflectance g. Reflectance: the F82
// model with F0 recomputed against the film (n / etaF, k / etaF), s = p. Phase: the exact complex Fresnel
// coefficient's argument for each polarization (arg r_s, arg r_p, n + ik convention: the Airy sum's cos(m(delta+phi))).
void thinFilmConductorPolarized(float cosi, float etaF, float3 n, float3 k, float3 g, out float3 R, out float3 phiS,
                                out float3 phiP) {
    float3 n2 = n * n, k2 = k * k;
    float3 t1 = n2 - k2 - float3(etaF * etaF * (1.0 - cosi * cosi));
    float3 t2 = sqrt(t1 * t1 + (2.0 * n * k) * (2.0 * n * k));
    float3 uSq = max(0.5 * (t2 + t1), float3(0.0));
    float3 vSq = max(0.5 * (t2 - t1), float3(0.0));
    float3 u = sqrt(uSq), v = sqrt(vSq);
    float3 nr = n / etaF;
    float3 kSq = k2 / (etaF * etaF);
    float3 F0 = ((nr - 1.0) * (nr - 1.0) + kSq) / ((nr + 1.0) * (nr + 1.0) + kSq);
    // fresnel_f82_B(F0, g) and fresnel_f82(cosi, F0, B)
    float f = 6.0 / 7.0;
    float f5 = (f * f) * (f * f) * f;
    float3 B = (7.0 / (f5 * f)) * (lerp(F0, float3(1.0), f5) - g);
    float sc = saturate(1.0 - cosi);
    float s5 = (sc * sc) * (sc * sc) * sc;
    R = saturate(lerp(F0, float3(1.0), s5) - B * (cosi * s5 * sc));
    float a = etaF * cosi;
    float3 reS = float3(a * a) - uSq - vSq;
    float3 imS = -2.0 * a * v;
    float3 reP = ((n2 + k2) * cosi) * ((n2 + k2) * cosi) - float3(etaF * etaF) * (uSq + vSq);
    float3 imP = 2.0 * a * (2.0 * n * k * u - (n2 - k2) * v);
    phiS = float3(atan2(imS.x, reS.x), atan2(imS.y, reS.y), atan2(imS.z, reS.z));
    phiP = float3(atan2(imP.x, reP.x), atan2(imP.y, reP.y), atan2(imP.z, reP.z));
}

// Cycles iridescence_airy_summation_channel for a conductor (per-channel R23 and phase), orders m = 1..3.
float3 thinFilmAiryConductor(float R12, float3 R23, float opd, float3 phi) {
    float T121 = 1.0 - R12;
    float3 R123 = R12 * R23;
    float3 r123 = sqrt(max(R123, float3(0.0)));
    float3 Rs = (T121 * T121) * R23 / max(float3(1.0) - R123, float3(1e-5));
    float3 R = float3(R12) + Rs;
    float3 Cm = Rs - float3(T121);
    [unroll]
    for (int m = 1; m < 4; ++m) {
        Cm *= r123;
        float3 sc, ss;
        thinFilmSensitivityCS(float(m) * opd, sc, ss);
        float3 mp = float(m) * phi;
        R += Cm * 2.0 * (sc * cos(mp) - ss * sin(mp));
    }
    return R;
}

void thinFilmDielectricAmp(float cosI, float etaI, float etaT, out float rS, out float rP, out float pS, out float pP) {
    float eta = etaI / max(etaT, 1e-4);
    float sinT2 = eta * eta * max(0.0, 1.0 - cosI * cosI);
    if (sinT2 >= 1.0) {
        rS = 1.0; rP = 1.0; pS = PI; pP = PI;
        return;
    }
    float cosT = sqrt(max(0.0, 1.0 - sinT2));
    float rs = (etaI * cosI - etaT * cosT) / max(etaI * cosI + etaT * cosT, 1e-6);
    float rp = (etaT * cosI - etaI * cosT) / max(etaT * cosI + etaI * cosT, 1e-6);
    rS = abs(rs);
    rP = abs(rp);
    pS = (rs < 0.0) ? PI : 0.0;
    pP = (rp < 0.0) ? PI : 0.0;
}

float3 evalThinFilmIridescence(float cos1, float thicknessNm, float eta2, float eta3, float3 baseColor, float metallic, float eta1 = 1.0) {
    float sin2Sq = (eta1 * eta1 / max(eta2 * eta2, 1e-4)) * max(0.0, 1.0 - cos1 * cos1);
    if (sin2Sq >= 1.0) return float3(1.0);
    float cos2 = sqrt(max(0.0, 1.0 - sin2Sq));
    float opd = 2.0 * eta2 * thicknessNm * cos2;

    float r12s, r12p, p12s, p12p;
    thinFilmDielectricAmp(cos1, eta1, eta2, r12s, r12p, p12s, p12p);
    float p21s = PI - p12s;
    float p21p = PI - p12p;

    float r23s, r23p, p23s, p23p;
    thinFilmDielectricAmp(cos2, eta2, eta3, r23s, r23p, p23s, p23p);

    // Exact polarized Airy interference for dielectric substrate (s & p averaged)
    float3 dielI = float3(0.0);
    {
        float R12 = r12s * r12s, R23 = r23s * r23s, T121 = 1.0 - R12;
        float phi = p21s + p23s, R123 = R12 * R23, r123 = sqrt(max(R123, 0.0));
        float Rs = (T121 * T121 * R23) / max(1.0 - R123, 1e-5);
        float3 I = float3(R12 + Rs);
        float Cm = (Rs - T121) * r123;
        I += Cm * (2.0 * thinFilmEvalSensitivity(opd, phi));
        Cm *= r123;
        I += Cm * (2.0 * thinFilmEvalSensitivity(2.0 * opd, 2.0 * phi));
        Cm *= r123;
        I += Cm * (2.0 * thinFilmEvalSensitivity(3.0 * opd, 3.0 * phi));
        dielI += I;
    }
    {
        float R12 = r12p * r12p, R23 = r23p * r23p, T121 = 1.0 - R12;
        float phi = p21p + p23p, R123 = R12 * R23, r123 = sqrt(max(R123, 0.0));
        float Rs = (T121 * T121 * R23) / max(1.0 - R123, 1e-5);
        float3 I = float3(R12 + Rs);
        float Cm = (Rs - T121) * r123;
        I += Cm * (2.0 * thinFilmEvalSensitivity(opd, phi));
        Cm *= r123;
        I += Cm * (2.0 * thinFilmEvalSensitivity(2.0 * opd, 2.0 * phi));
        Cm *= r123;
        I += Cm * (2.0 * thinFilmEvalSensitivity(3.0 * opd, 3.0 * phi));
        dielI += I;
    }
    dielI = saturate(0.5 * dielI); // Cycles fresnel_iridescence_channel: saturatef(0.5 * (R_s + R_p))
    if (metallic <= 1e-4) return dielI;

    // Conductor substrate (anodized / blued metals): Cycles' F82-tint metal with a film (bsdf_microfacet.h
    // microfacet_fresnel, F82_TINT + thin film). The metal's n + ik per channel from F0 = baseColor and its F82
    // reflectance g (white specular tint: Schlick at cos = 1/7), Gulbrandsen's "Artist Friendly Metallic Fresnel";
    // then the film -> metal interface by thinFilmConductorPolarized and the Airy sum per polarization.
    // Watchmaker's Greenhouse #8: Luna took the metal side as Schlick(baseColor) against AIR and a fixed pi phase.
    // A dark blued steel (F0 0.01-0.14) is n ~1.1-1.5 under a 2.2 film: its reflection there is nearly in phase
    // (~0, not pi) and ~0.08 strong, so every fringe flipped to its complement (teal where Cycles is yellow-green).
    float3 r = min(saturate(baseColor), float3(0.999));
    float fq = 6.0 / 7.0;
    float3 g = r + (float3(1.0) - r) * ((fq * fq) * (fq * fq) * fq);
    float3 sr = sqrt(r);
    float3 nC = lerp((1.0 + sr) / max(1.0 - sr, float3(1e-4)), (1.0 - r) / (1.0 + r), g);
    float3 kC = sqrt(max((r * (nC + 1.0) * (nC + 1.0) - (nC - 1.0) * (nC - 1.0)) / max(float3(1.0) - r, float3(1e-4)),
                         float3(0.0)));
    float3 R23c, phi23s, phi23p;
    thinFilmConductorPolarized(cos2, eta2, nC, kC, g, R23c, phi23s, phi23p);
    float3 metalS = thinFilmAiryConductor(r12s * r12s, R23c, opd, float3(p21s) + phi23s);
    float3 metalP = thinFilmAiryConductor(r12p * r12p, R23c, opd, float3(p21p) + phi23p);
    float3 metalI = saturate(0.5 * (metalS + metalP));
    return lerp(dielI, metalI, metallic);
}

// --- Hero-Wavelength Spectral Dispersion & Nested Dielectrics (Schmidt & Budge 2002) ---

float heroCodeToWlNm(uint code) {
    return 425.0 + (float(clamp(code, 1u, 63u) - 1u) * (235.0 / 62.0));
}

// Wyman-Sloan-Shirley (2013) CIE 1931 -> linear Rec.709 spectral sensitivity weight.
// Sampled over high-sensitivity visible band [425, 660] nm (zero wasted dim tail rays -> 2.5x lower chromatic noise)
// and normalized over 63 uniform bins so mean(weight) == float3(1, 1, 1) exactly!
float3 spectralRgbWeight(float wl) {
    float t1 = (wl - 442.0) * ((wl < 442.0) ? 0.0624 : 0.0374);
    float t2 = (wl - 599.8) * ((wl < 599.8) ? 0.0264 : 0.0323);
    float t3 = (wl - 501.1) * ((wl < 501.1) ? 0.0490 : 0.0382);
    float x = 0.362 * exp(-0.5 * t1 * t1) + 1.056 * exp(-0.5 * t2 * t2) - 0.065 * exp(-0.5 * t3 * t3);
    float u1 = (wl - 568.8) * ((wl < 568.8) ? 0.0213 : 0.0247);
    float u2 = (wl - 530.9) * ((wl < 530.9) ? 0.0613 : 0.0322);
    float y = 0.821 * exp(-0.5 * u1 * u1) + 0.286 * exp(-0.5 * u2 * u2);
    float v1 = (wl - 437.0) * ((wl < 437.0) ? 0.0845 : 0.0278);
    float v2 = (wl - 459.0) * ((wl < 459.0) ? 0.0385 : 0.0725);
    float z = 1.217 * exp(-0.5 * v1 * v1) + 0.681 * exp(-0.5 * v2 * v2);
    return max(xyzToRec709(float3(x, y, z)), float3(0.0)) * SPECTRAL_WEIGHT_NORM;
}

// Cauchy spectral IOR matching Cycles 4.3+ Principled BSDF (d=587.56nm, F=486.13nm, C=656.27nm)
float dispersiveIor(float iorD, float dispScale, float abbe, float wlNm) {
    if (dispScale <= 1e-4) return iorD;
    float wlUm = wlNm * 1e-3;
    float B = ((iorD - 1.0) * dispScale) / max(abbe * 1.909643, 1e-4);
    return max(1.01, iorD + B * (1.0 / (wlUm * wlUm) - 2.896649));
}

// 5-bit quantized IOR code: 0 = air (1.00), 1..31 = 1.05..2.55 in 0.05 steps
uint encodeNestedIor(float ior) {
    if (ior <= 1.025) return 0u;
    return clamp(uint(round((ior - 1.0) * 20.0)), 1u, 31u);
}

float decodeNestedIor(uint code) {
    return (code == 0u) ? 1.0 : (1.0 + float(code) * 0.05);
}

// Nested Dielectrics 2-level inner-wins stack:
// Handles BOTH nested cavities inside solid glass (e.g. liquid/bubble core in glass paperweight: 1.0->1.52->1.34->1.52->1.0)
// AND overlapping liquid inside a hollow glass container (glass outer -> liquid front refracts 1.52->1.34,
// false inner glass exit skips cleanly via bgCode match -> zero false air-gap dark rings!).
void resolveNestedInterface(
    bool frontFace,
    float matIor,
    uint activeCode,
    uint bgCode,
    out bool skipInterface,
    out float etaI,
    out float etaT,
    out uint nextActive,
    out uint nextBg
) {
    uint matCode = encodeNestedIor(matIor);
    skipInterface = false;
    if (frontFace) {
        if (activeCode == 0u) {
            etaI = 1.0;
            etaT = matIor;
            nextActive = matCode;
            nextBg = 0u;
        } else if (matCode != activeCode) {
            // Entering a distinct medium while inside activeCode: exact interface active -> mat!
            etaI = decodeNestedIor(activeCode);
            etaT = matIor;
            nextActive = matCode;
            nextBg = activeCode;
        } else {
            // Same-IOR re-entry (e.g. overlapping identical glass pieces): pass through cleanly
            skipInterface = true;
            etaI = matIor;
            etaT = matIor;
            nextActive = activeCode;
            nextBg = bgCode;
        }
    } else {
        if (matCode == activeCode) {
            // Exiting the current active medium into bgCode (air if bgCode == 0, else enclosing medium!)
            etaI = matIor;
            etaT = decodeNestedIor(bgCode);
            nextActive = bgCode;
            nextBg = 0u;
        } else if (matCode == bgCode && activeCode != 0u) {
            // Exiting the outer overlapped medium while already inside the inner medium: skip false exit!
            skipInterface = true;
            etaI = decodeNestedIor(activeCode);
            etaT = etaI;
            nextActive = activeCode;
            nextBg = 0u;
        } else {
            etaI = matIor;
            etaT = 1.0;
            nextActive = 0u;
            nextBg = 0u;
        }
    }
}

// Compute lobe sampling probabilities for a given view angle
void computeLobeWeights(EvalMaterial m, float NoV, out float pDiff, out float pSpec, out float pCoat, out float pTrans) {
    float specScale = dielectricSpecScale(m);
    float3 F = BSDF_THIN_FILM(m)
        ? evalThinFilmIridescence(NoV, m.thinFilmThickness, m.thinFilmIor, m.ior, m.baseColor, m.metallic)
        : lerp(fresnelSchlick(NoV, dielectricF0(m)) * specScale, fresnelSchlick(NoV, m.baseColor), m.metallic);
    // No spec samples wasted on a dielectric whose specular lobe is off (specularLevel 0)
    float fLum = clamp(luma(F), 0.05 * max(specScale, m.metallic), 0.98);

    float wCoat = m.coatWeight * fresnelDielectric(NoV, 1.0, m.coatIor);
    float rem = 1.0 - wCoat;
#if RT_BSDF_CORE
    float wTrans = 0.0;
    float wOpaque = rem;
#else
    float wTrans = rem * (1.0 - m.metallic) * m.transmission;
    float wOpaque = rem * (1.0 - (1.0 - m.metallic) * m.transmission);
#endif

    float wSpec = wOpaque * lerp(fLum, 1.0, m.metallic);
    float wDiff = wOpaque * (1.0 - m.metallic) * (1.0 - fLum) * (1.0 - m.sssSuppress);

    float sum = max(wDiff + wSpec + wCoat + wTrans, 1e-6);
    pDiff = wDiff / sum;
    pSpec = wSpec / sum;
    pCoat = wCoat / sum;
    pTrans = wTrans / sum;
}

// Energy-Preserving Oren-Nayar Rough Diffuse (EON, Portsmouth et al. 2024 / OpenPBR / Cycles 4.3)
float eonDirectionalAlbedo(float mu, float r) {
    static const float G1 = 0.0571085289;
    static const float G2 = 0.491881867;
    static const float G3 = -0.332181442;
    static const float G4 = 0.0714429953;
    float mu2 = mu * mu;
    float g = G1 * mu + G2 * mu2 + G3 * (mu2 * mu) + G4 * (mu2 * mu2);
    float AF = 1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * r);
    return clamp(AF * (1.0 + r * g), 0.0, 1.0);
}

// rough = the diffuse roughness sigma in [0, 1] (OpenPBR base_diffuse_roughness / Cycles diffuse_roughness), used as
// EON's r directly as both references do; 0 = exact Lambert rho / pi.
float3 evalEonDiffuse(float3 rho, float rough, float NoV, float NoL, float VoL) {
    float r = saturate(rough);
    if (r <= 1e-4) return rho * INV_PI;
    float AF = 1.0 / (1.0 + (0.5 - 2.0 / (3.0 * PI)) * r);
    float s = VoL - NoV * NoL;
    float stinv = (s > 0.0) ? (s / max(max(NoV, NoL), 1e-5)) : s;
    float3 f_ss = (rho * INV_PI) * AF * max(1.0 + r * stinv, 0.0);
    float E_o = eonDirectionalAlbedo(NoV, r);
    float E_i = eonDirectionalAlbedo(NoL, r);
    // Exact cosine-weighted hemisphere average of eonDirectionalAlbedo: 2*(G1/3 + G2/4 + G3/5 + G4/6)
    float E_avg = clamp(AF * (1.0 + 0.1749694589 * r), 0.0, 0.9999);
    float3 rho_ms = (rho * rho) * E_avg / max(float3(1.0) - rho * (1.0 - E_avg), float3(1e-4));
    float3 f_ms = rho_ms * INV_PI * max(1.0 - E_o, 0.0) * max(1.0 - E_i, 0.0) / max(1.0 - E_avg, 1e-4);
    return f_ss + f_ms;
}

// EON importance sampling by Clipped Linearly Transformed Cosines plus a uniform lobe (one-sample MIS): Portsmouth,
// Kutz & Hill, "EON: A Practical Energy-Preserving Rough Diffuse BRDF", JCGT 14(1) 2025, Listings 2-4 (the fitted
// LTC coefficients and uniform-lobe probability are the paper's). Cosine sampling missed EON's back-scattering peak at
// high roughness (the paper's Fig. 13-14: several times the variance at r = 1); at r -> 0 this is the cosine lobe.
// All directions are local (z = the shading normal); wo is the outgoing (view) direction, r the diffuse roughness.
void eonLtcCoeffs(float mu, float r, out float a, out float b, out float c, out float d) {
    a = 1.0 + r * (0.303392 + (-0.518982 + 0.111709 * mu) * mu + (-0.276266 + 0.335918 * mu) * r);
    b = r * (-1.16407 + 1.15859 * mu + (0.150815 - 0.150105 * mu) * r) / (mu * mu * mu - 1.43545);
    c = 1.0 + r * (0.20013 + (-0.506373 + 0.261777 * mu) * mu);
    d = r * (0.540852 + (-1.01625 + 0.475392 * mu) * mu) / (-1.0743 + (0.0725628 + mu) * mu);
}

// the LTC frame: x along wo's azimuth (any for wo on the normal), z the normal
void eonLtcBasis(float3 wo, out float3 X, out float3 Y) {
    float l2 = dot(wo.xy, wo.xy);
    X = (l2 > 0.0) ? float3(wo.x, wo.y, 0.0) * rsqrt(l2) : float3(1.0, 0.0, 0.0);
    Y = float3(-X.y, X.x, 0.0);
}

float eonUniformProb(float mu, float r) {
    return pow(r, 0.1) * (0.162925 + (-0.372058 + (0.538233 - 0.290822 * mu) * mu) * mu);
}

float eonCltcPdf(float3 wo, float3 wi, float r) {
    float3 X, Y;
    eonLtcBasis(wo, X, Y);
    float3 w = float3(dot(wi, X), dot(wi, Y), wi.z);
    float a, b, c, d;
    eonLtcCoeffs(wo.z, r, a, b, c, d);
    float detM = c * (a - b * d);
    float3 wh = float3(c * (w.x - b * w.z), (a - b * d) * w.y, -c * (d * w.x - a * w.z));
    float l2 = dot(wh, wh);
    float s = 0.5 * (1.0 + 1.0 / sqrt(d * d + 1.0));
    return (l2 > 0.0) ? detM * detM / (l2 * l2) * max(wh.z, 0.0) / (PI * s) : 0.0;
}

// The pdf sampleEon draws wi with (solid angle).
float pdfEon(float3 wo, float3 wi, float r) {
    if (wi.z <= 0.0) return 0.0;
    if (r <= 1e-4) return wi.z * INV_PI;
    float pu = eonUniformProb(wo.z, r);
    return pu * (0.5 * INV_PI) + (1.0 - pu) * eonCltcPdf(wo, wi, r);
}

// A direction for EON's diffuse lobe from u in [0, 1)^2 (its pdf: pdfEon).
float3 sampleEon(float3 wo, float r, float2 u) {
    if (r <= 1e-4) return sampleCosineHemisphere(u);
    float pu = eonUniformProb(wo.z, r);
    if (u.x < pu) {
        float z = u.x / pu;                         // uniform over the hemisphere
        float st = sqrt(max(1.0 - z * z, 0.0)), ph = TWO_PI * u.y;
        return float3(st * cos(ph), st * sin(ph), z);
    }
    float u1 = (u.x - pu) / max(1.0 - pu, 1e-6);
    float a, b, c, d;
    eonLtcCoeffs(wo.z, r, a, b, c, d);
    float R = sqrt(u1), ph = TWO_PI * u.y;
    float x = R * cos(ph), y = R * sin(ph);
    float s = 0.5 * (1.0 + 1.0 / sqrt(d * d + 1.0));
    x = -lerp(sqrt(max(1.0 - y * y, 0.0)), x, s);  // the clipped lobe: only the part M keeps above the horizon
    float3 wh = float3(x, y, sqrt(max(1.0 - (x * x + y * y), 0.0)));
    float3 w = normalize(float3(a * wh.x + b * wh.z, c * wh.y, d * wh.x + wh.z));
    float3 X, Y;
    eonLtcBasis(wo, X, Y);
    return normalize(X * w.x + Y * w.y + float3(0.0, 0.0, w.z));
}

// DreamWorks MoonRay Shadow Terminator Smoothing (BsdfSlice.cc:65-77,
// Conty Estevez, Lecocq, Stein - Ray Tracing Gems 2019)
float moonrayShadowTerminatorFix(float3 Ng, float3 N, float3 wi) {
    if (dot(Ng, Ng) < 0.5) return 1.0;
    float cosD = min(abs(dot(Ng, N)), 1.0);
    if (cosD > 0.9995) return 1.0;
    float cosD2 = max(cosD * cosD, 1e-4);
    float tan2D = (1.0 - cosD2) / cosD2;
    float alpha2 = clamp(0.125 * tan2D, 0.0, 1.0);
    float cosI = max(abs(dot(Ng, wi)), 1e-5);
    float tan2I = (1.0 - cosI * cosI) / max(cosI * cosI, 1e-8);
    return 2.0 / (1.0 + sqrt(1.0 + alpha2 * tan2I));
}

// DreamWorks MoonRay Kulla '17 / Kelemen '01 Rough Glass / Transmission Energy Compensation
// Analytic polynomial fits against MoonRay TransmissionAlbedo.h (33x33x33 tables, RMSE <= 0.018 enter / 0.035 exit)
float moonrayTransOneMinusEavg(float eta, float r, bool isExit) {
    float f0 = (eta - 1.0) / max(eta + 1.0, 1e-4);
    f0 *= f0;
    float r2 = r * r;
    float r3 = r2 * r;
    float v = isExit
        ? (-0.01369 * r + 0.23640 * r2 + 0.08020 * r3 + 0.64990 * r * f0 - 1.78393 * r2 * f0 + 3.49575 * r3 * f0 - 8.76626 * r2 * f0 * f0)
        : ( 0.13833 * r - 0.29280 * r2 + 0.24003 * r3 - 0.05800 * r * f0 + 0.20046 * r2 * f0 + 0.06083 * r3 * f0 + 0.10709 * r2 * f0 * f0);
    return clamp(v, 0.0, 0.70);
}

float moonrayTransEnergyLoss(float eta, float cosTheta, float r, bool isExit) {
    if (r < 0.05) return 0.0;
    float f0 = (eta - 1.0) / max(eta + 1.0, 1e-4);
    f0 *= f0;
    float invE = 1.0 / max(eta, 1.01);
    float u = clamp(1.0 - cosTheta, 0.0, 1.0);
    float r2 = r * r;
    float r3 = r2 * r;
    float v = isExit
        ? (-1.29303 * r2 + 1.02708 * r3 - 2.05192 * r2 * u - 0.57408 * r2 * u * u - 0.93200 * r3 * u
           + 3.58789 * r2 * invE - 2.97843 * r2 * invE * invE + 4.46137 * r2 * invE * u - 0.61727 * r3 * invE
           + 0.20082 * r * u * u + 0.56505 * r2 * f0 + 5.66898 * r2 * f0 * u)
        : ( 1.27131 * r2 - 0.24814 * r3 - 1.42035 * r2 * u - 0.49525 * r2 * u * u + 0.66148 * r3 * u
           - 2.30269 * r2 * invE + 0.93939 * r2 * invE * invE + 1.35854 * r2 * invE * u + 0.27065 * r3 * invE
           + 0.46963 * r * u * u - 1.46504 * r2 * f0 + 1.51046 * r2 * f0 * u);
    return clamp(v, 0.0, 0.68);
}

// Kulla '17 reciprocal reflection-vs-transmission ratio (MoonRay TransmissionCookTorranceEnergyCompensation.cc:117-140)
float moonrayTransCompReflectProb(float etaI, float etaT, float r) {
    float eta = (etaI < etaT) ? (etaT / etaI) : (etaI / etaT);
    float invEta = 1.0 / max(eta, 1.01);
    float favg = clamp((eta - 1.0) / (4.08567 + 1.00071 * eta), 0.0, 0.99);
    float favgInv = clamp(0.997118 + 0.1014 * invEta - 0.965241 * invEta * invEta - 0.130607 * invEta * invEta * invEta, 0.0, 0.99);
    float dEnter = max(moonrayTransOneMinusEavg(eta, r, false), 1e-4);
    float dExit  = max(moonrayTransOneMinusEavg(eta, r, true), 1e-4);
    float y = (dExit / dEnter) * (eta * eta);
    float t = y * (1.0 - favgInv) / max(1.0 - favg, 1e-4);
    float factor = max(0.0, t / (1.0 + t));
    float ratioT = (etaI < etaT) ? ((1.0 - favg) * factor) : ((1.0 - favgInv) * (1.0 - factor));
    return clamp(1.0 - ratioT, 0.0, 1.0);
}

// Everything of the Principled BSDF that depends on the material and the view direction only (not on wi): lobe
// selection weights (with their Fresnel / thin-film evaluation), F0, the multi-scatter terms, the clearcoat's
// view-side terms and the tangent frame. A shading point evaluates the BSDF for several light samples and then
// samples it; prepareBsdfView runs once for all of them (evalBsdfV / evalTransmissionBsdfV / sampleBsdfV).
// The arithmetic is the same as computing these inside every call, in the same order.
// Cycles' thin glass (bsdf_microfacet.h bsdf_thin_glass_fresnel / _transmission_roughness; OpenPBR thin-walled):
// the sheet's two interfaces summed with their internal reflections at the MACRO normal. r = the front interface's
// Fresnel at cos(theta_i) = NoV (thin film: its iridescent reflectance), t = 1 - r, the back interface the same; the
// base colour is the transmittance at normal incidence and Beer-Lambert stretches it along the refracted path:
// c = baseColor^(1 / cos(theta_t)). Then T' = c t^2 / (1 - (r c)^2), R' = r + T' r c (white glass: T' = (1 - r) /
// (1 + r), R' = 2 r / (1 + r), T' + R' = 1). Watchmaker's Greenhouse #3: Luna sent (1 - F(VoH)) through per microfacet
// with the reflection's own alpha and tinted by baseColor once.
void thinGlassFresnel(EvalMaterial m, float NoV, out float3 R, out float3 Tr) {
    float eta = max(m.ior, 1.01);
    float cosI = clamp(NoV, 0.0, 1.0);
    float3 r = BSDF_THIN_FILM(m)
        ? clamp(evalThinFilmIridescence(cosI, m.thinFilmThickness, m.thinFilmIor, m.ior, m.baseColor, 0.0), float3(0.0), float3(0.999))
        : float3(fresnelDielectric(cosI, 1.0, eta));
    float cosT = sqrt(max(1.0 - (1.0 - cosI * cosI) / (eta * eta), 1e-4));
    float3 c = pow(clamp(m.baseColor, float3(1e-4), float3(1.0)), float3(1.0 / cosT));
    float3 t = float3(1.0) - r;
    float3 rc = r * c;
    Tr = c * t * t / max(float3(1.0) - rc * rc, float3(1e-4));
    R = r + Tr * rc;
}

// Cycles bsdf_thin_glass_transmission_roughness (Kulla & Conty 2017, p. 40, 3.4 not the slides' 3.7): the transmitted
// lobe of a thin sheet is the reflection lobe mirrored through the sheet with this alpha (0.71 alpha at ior 1.5), not
// the reflection's own alpha. alpha = roughness^2 (Cycles passes sqr(roughness)).
float thinGlassTransAlpha(float alpha, float ior) {
    float eta = max(ior, 1.01);
    float e5 = eta - 0.5;
    return max(saturate(alpha * sqrt(3.4 * (eta - 1.0) * e5 * e5 / (eta * eta * eta))), 1e-4);
}

struct BsdfViewData {
    bool valid;        // NoV > 1e-5
    float NoV;
    float pDiff;
    float pSpec;
    float pCoat;
    float pTrans;
    float wCoat;       // coatWeight * Fresnel(NoV, coat)
    float fTransV;     // Fresnel(NoV, 1, ior): transmission's share of the specular pdf (thin-walled: luma(R'))
    // thin-walled glass (thinGlassFresnel at NoV): the sheet's reflectance R' and transmittance T', and the factor
    // that lifts the dielectric specular lobe's single-interface reflectance to R' over the transmissive share
    float3 thinR;
    float3 thinT;
    float thinReflScale;
    float3 F0_diel;
    float3 F0;
    float E;           // GGX directional albedo at NoV
    float3 msComp;
    float rSpec;       // dielectric specular albedo coupling of the diffuse lobe
    // clearcoat (coatWeight > 1e-4)
    float Ec;
    float msC;
    float Ti;
    float cosWoP;
    float FrExit;
    float3 underAlb;
    float3 Nc;         // M3: the coat's normal (m.coatNormal)
    float NoVc;        // dot(Nc, wo)
    // the coat's anisotropic frame and alphas (cax > 0 only for an anisotropic coat: OpenPBR coat_roughness_anisotropy)
    float3 Tc;
    float3 Bc;
    float cax;
    float cay;
    // tangent frame (anisotropic frame when anisotropy > 1e-3, else ONB) and anisotropic roughness
    float3 T;
    float3 B;
    float ax;
    float ay;
};

BsdfViewData prepareBsdfView(EvalMaterial m, float3 wo) {
    BsdfViewData v = (BsdfViewData)0;
    float3 N = m.normal;
    v.NoV = dot(N, wo);
    v.valid = v.NoV > 1e-5;
    if (!v.valid) return v;
    float NoV = v.NoV;
    v.Nc = m.coatNormal;
    v.NoVc = clamp(dot(v.Nc, wo), 1e-4, 1.0);
    computeLobeWeights(m, NoV, v.pDiff, v.pSpec, v.pCoat, v.pTrans);
    v.wCoat = m.coatWeight * fresnelDielectric(v.NoVc, 1.0, m.coatIor);
    v.fTransV = fresnelDielectric(NoV, 1.0, m.ior);
    v.thinReflScale = 1.0;
    if (m.isThinWalled && BSDF_TRANSMISSION(m)) {
        thinGlassFresnel(m, NoV, v.thinR, v.thinT);
        float rL = clamp(luma(v.thinR), 0.0, 0.999);
        // Cycles: reflection = tw R' + (1 - tw) r (the thin glass closure under the specular layer's 1 - tw)
        float tw = (1.0 - m.metallic) * m.transmission;
        v.thinReflScale = 1.0 + tw * (rL / max(v.fTransV, 1e-4) - 1.0);
        v.fTransV = rL;
    }
    if (m.coatWeight > 1e-4) {
        v.Ec = ggxDirectionalAlbedo(v.NoVc, m.coatRoughness);
        v.msC = ggxMultiScatterComp(v.Ec, fresnelSchlickAvg(float3(fresnelDielectric(1.0, 1.0, m.coatIor)))).r;
        float neta = 1.0 / max(m.coatIor, 1.01);
        v.cosWoP = sqrt(max(1.0 - neta * neta * max(1.0 - v.NoVc * v.NoVc, 0.0), 1e-4));
        v.Ti = 1.0 - fresnelDielectric(v.NoVc, 1.0, m.coatIor);
        v.FrExit = fresnelDielectric(v.cosWoP, m.coatIor, 1.0);
        v.underAlb = clamp(lerp(m.baseColor, float3(0.95), m.metallic), float3(0.0), float3(0.98));
#if RT_ENABLE_EXT_BSDF
        if (m.coatAnisotropy > 1e-3) {
            // OpenPBR: the coat's tangent is geometry_coat_tangent (m.coatTangent: the surface tangent unless authored),
            // on the coat normal
            anisoFrame(v.Nc, m.coatTangent, 0.0, v.Tc, v.Bc);
            openPbrAnisoAlphas(m.coatRoughness, m.coatAnisotropy, v.cax, v.cay);
        }
#endif
    }
    v.F0_diel = dielectricF0(m);
    // M3 dielectric specular tint (energy conserving: the diffuse keeps the untinted coupling rSpec below)
    v.F0 = lerp(v.F0_diel * saturate(m.specTint), m.baseColor, m.metallic);
    v.E = ggxDirectionalAlbedo(NoV, m.roughness);
    // Turquin multi-scatter coupled to F_avg (F0 + (1 - F0)/21) of the lobe evalBsdfV draws (gated dielectric part)
    float specScale = dielectricSpecScale(m);
    float3 Favg = lerp(fresnelSchlickAvg(v.F0_diel * saturate(m.specTint)) * specScale, fresnelSchlickAvg(m.baseColor), m.metallic);
    v.msComp = ggxMultiScatterComp(v.E, Favg);
    v.rSpec = BSDF_THIN_FILM(m)
        ? clamp(luma(evalThinFilmIridescence(NoV, m.thinFilmThickness, m.thinFilmIor, m.ior, m.baseColor, 0.0)), 0.0, 0.99)
        : dielectricSpecReflectance(NoV, m.roughness, v.F0_diel.r, specScale);
#if RT_ENABLE_EXT_BSDF
    if (m.anisotropy > 1e-3) {
        anisoFrame(N, m.tangent, m.anisoRotation, v.T, v.B);
        anisoAlphas(m.alpha, m.anisotropy, v.ax, v.ay);
    } else {
        buildOnb(N, v.T, v.B);
    }
#else
    buildOnb(N, v.T, v.B);
#endif
    return v;
}

// Evaluate Principled BSDF (or Chiang/Marschner Hair BSDF) with the view data of (m, wo)
BsdfEval evalBsdfV(EvalMaterial m, BsdfViewData v, float3 wo, float3 wi) {
#if RT_ENABLE_EXT_BSDF && RT_ENABLE_HAIR
    if (m.isHair) return evalHairBsdf(m, wo, wi);
#endif

    BsdfEval res;
    res.diffuse = float3(0.0);
    res.specular = float3(0.0);
    res.pdf = 0.0;

    float3 N = m.normal;
    float NoV = v.NoV;
    float NoL = dot(N, wi);
    if (!v.valid || NoL <= 1e-5) return res;

    float3 H = normalize(wo + wi);
    float NoH = max(dot(N, H), 0.0);
    float VoH = max(dot(wo, H), 0.0);

    float pDiff = v.pDiff, pSpec = v.pSpec, pCoat = v.pCoat, pTrans = v.pTrans;

    // Clearcoat layer (DreamWorks MoonRay BsdfUnderClearcoat: refracted Beer-Lambert absorption
    // + infinite internal multi-bounce geometric series Ti * ct * Ft / (1 - ct * Fr * albedo))
    float3 coatUnderAtten = float3(1.0);
    float pdfCoat = 0.0;
    if (m.coatWeight > 1e-4) {
        // M3: the coat lobe on its own normal (v.Nc = N unless coat_normal is authored)
        float NoHc = max(dot(v.Nc, H), 0.0);
        float NoVc = v.NoVc;
        float NoLc = dot(v.Nc, wi);
        float Fc = m.coatWeight * fresnelDielectric(VoH, 1.0, m.coatIor);
        float Dc, Gc, G1c;
#if RT_ENABLE_EXT_BSDF
        if (v.cax > 0.0) {
            float3 hC = float3(dot(H, v.Tc), dot(H, v.Bc), NoHc);
            float3 vC = float3(dot(wo, v.Tc), dot(wo, v.Bc), NoVc);
            float3 lC = float3(dot(wi, v.Tc), dot(wi, v.Bc), NoLc);
            Dc = ggxDAniso(hC, v.cax, v.cay);
            Gc = (NoLc > 1e-5) ? ggxG2Aniso(vC, lC, v.cax, v.cay) : 0.0;
            G1c = ggxG1Aniso(vC, v.cax, v.cay);
        } else
#endif
        {
            Dc = ggxD(NoHc, m.coatAlpha);
            Gc = (NoLc > 1e-5) ? ggxG2(NoVc, NoLc, m.coatAlpha) : 0.0;
            G1c = ggxG1(NoVc, m.coatAlpha);
        }
        res.specular += float3(Fc * Dc * Gc * v.msC / max(4.0 * NoVc * max(NoLc, 1e-5), 1e-6));

        float neta = 1.0 / max(m.coatIor, 1.01);
        float NoLcC = clamp(NoLc, 0.0, 1.0);
        float cosWoP = v.cosWoP;
        float cosWiP = sqrt(max(1.0 - neta * neta * max(1.0 - NoLcC * NoLcC, 0.0), 1e-4));
        // Snell-refracted optical path length through tinted clearcoat (deepens saturation at grazing angles)
        float pathLen = clamp(0.5 * (1.0 / max(cosWoP, 0.12) + 1.0 / max(cosWiP, 0.12)), 1.0, 4.0);
        float3 ct = pow(max(m.coatTint, float3(1e-3)), float3(pathLen));
        float Ti = v.Ti;
        float FrExit = v.FrExit;
        float FtExit = 1.0 - FrExit;
        float3 underAlb = v.underAlb;
        // Exact MoonRay infinite internal bounce series: (Ti * ct * Ft) / (1 - ct * Fr * underAlb). Its darkening part,
        // Ft / (1 - ct Fr underAlb), is OpenPBR 1.1's interfaced-Lambertian Delta = (1 - K) / (1 - E_b K) with the
        // internal reflection K taken at the exit direction (Fr) and E_b = underAlb; OpenPBR's coat_darkening delta
        // blends it as the spec's lerp(1, Delta, C delta) (C = coat weight, below). delta = 1 (the default, and every
        // Cycles material) is the series unchanged; delta = 0 keeps the coat's Fresnel entry and colour only.
        float3 darken = FtExit / max(float3(1.0) - ct * FrExit * underAlb, float3(0.05));
        float3 coatSeries = Ti * ct * lerp(float3(1.0), darken, m.coatDarkening);
        coatUnderAtten = lerp(float3(1.0), coatSeries, m.coatWeight);
        pdfCoat = (G1c * Dc) / max(4.0 * NoVc, 1e-6);
    }

    // Main specular GGX (anisotropic when m.anisotropy > 1e-3, isotropic fast path otherwise) with multi-scatter compensation
    float3 F0 = v.F0;
    // M3: dielectric part tinted by specTint, conductor part F82-tinted (both = Schlick(F0) when untinted)
    float3 F = BSDF_THIN_FILM(m)
        ? evalThinFilmIridescence(VoH, m.thinFilmThickness, m.thinFilmIor, m.ior, m.baseColor, m.metallic)
        : lerp(fresnelSchlick(VoH, v.F0_diel * saturate(m.specTint)) * dielectricSpecScale(m), fresnelF82Tint(VoH, m.baseColor, m.specTint), m.metallic);
    float D, G, G1_v;
#if RT_ENABLE_EXT_BSDF
    if (m.anisotropy > 1e-3) {
        float3 T = v.T, B = v.B;
        float ax = v.ax, ay = v.ay;
        float3 hLocal = float3(dot(H, T), dot(H, B), NoH);
        float3 vLocal = float3(dot(wo, T), dot(wo, B), NoV);
        float3 lLocal = float3(dot(wi, T), dot(wi, B), NoL);
        D = ggxDAniso(hLocal, ax, ay);
        G = ggxG2Aniso(vLocal, lLocal, ax, ay);
        G1_v = ggxG1Aniso(vLocal, ax, ay);
    } else
#endif
    {
        D = ggxD(NoH, m.alpha);
        G = ggxG2(NoV, NoL, m.alpha);
        G1_v = ggxG1(NoV, m.alpha);
    }
    float3 msComp = v.msComp;

    float3 specLobe = (F * D * G * msComp) / max(4.0 * NoV * NoL, 1e-6);
    if (m.isThinWalled) specLobe *= v.thinReflScale;  // a thin sheet reflects R' (both interfaces), Cycles thin glass
    res.specular += coatUnderAtten * specLobe;

    // Diffuse lobe: OpenPBR EON rough diffuse + exact dielectric specular albedo coupling -> White Furnace = 1.000
    float rSpec = v.rSpec;
    float kD = (1.0 - m.metallic) * (1.0 - m.transmission) * (1.0 - rSpec) * (1.0 - m.sssSuppress);
    if (BSDF_TRANSLUCENT(m)) kD *= 1.0 - m.translucency;  // that share goes through to the far side (evalTransmissionBsdfV)
    // Wave 12: the diffuse lobe's own roughness, not the specular one (Cycles / OpenPBR: diffuse_roughness, default 0 =
    // Lambert). Feeding m.roughness made every rough dielectric (roughness 0.9 walls) an Oren-Nayar surface, 12-15 %
    // darker than Cycles' Lambert.
    float3 diffBrdf = evalEonDiffuse(m.baseColor, m.diffuseRoughness, NoV, NoL, dot(wo, wi));
    res.diffuse = coatUnderAtten * kD * diffBrdf;

    // DreamWorks MoonRay FabricVelvetBsdfLobe (BsdfFabricVelvet.cc:68-86, MOONSHINE-921):
    // Grazing microfiber sheen with extra cosThetaWi shadow-terminator softening for silky wool, linen & cloth
    if (BSDF_SHEEN(m) && m.metallic < 0.99) {
        float sr = clamp(m.sheenRoughness, 0.05, 1.0);
        float invR = 1.0 / sr;
        float sin2H = max(0.0, 1.0 - NoH * NoH);
        float Dsheen = (2.0 + invR) * pow(sin2H, 0.5 * invR) / TWO_PI;
        float Gsheen = 1.0 / max(4.0 * (NoL + NoV - NoL * NoV), 1e-4);
        // Directional albedo approximation for grazing microfiber attenuation of underlying base layer
        float eSheen = saturate(0.18 + 0.62 * pow(1.0 - max(NoV, NoL), 2.5) * (1.0 - 0.35 * sr));
        float sheenAtten = 1.0 - m.sheenWeight * eSheen;
        res.diffuse *= sheenAtten;
        res.specular *= sheenAtten;
        // MoonRay MOONSHINE-921 terminator softening factor (smooths grazing rim into soft velvet falloff)
        float velvetTerm = lerp(1.0, NoL, 0.45);
        res.diffuse += coatUnderAtten * (1.0 - m.metallic) * m.sheenWeight * m.sheenTint * Dsheen * Gsheen * velvetTerm * 0.42;
    }

    // DreamWorks MoonRay Shadow Terminator Smoothing (diffuse shadow bands only; never darken grazing mirror specular!)
    // It answers a traced shadow ray's self-hit on a coarse mesh. Luna Raster traces none (its shadow maps are biased
    // against self-shadowing instead, raster_shadow.slang), and there the factor, nearly constant over each facet (its Ng) and exactly 1 at each facet's middle, cut the
    // light in facet-sized steps with a round blob in each (round 26: a sphere's terminator in a quick look).
#if !defined(LUNA_RASTER)
    if ((gCam.sceneParams.z & 1u) == 0u) {
        float Gs = moonrayShadowTerminatorFix(m.geomNormal, N, wi);
        res.diffuse *= Gs;
    }
#endif

    // the diffuse lobe's pdf as sampleBsdfV draws it: EON's CLTC + uniform mix (cosine at roughness 0)
    float pdfDiff = (m.diffuseRoughness > 1e-4)
        ? pdfEon(float3(dot(wo, v.T), dot(wo, v.B), NoV), float3(dot(wi, v.T), dot(wi, v.B), NoL), m.diffuseRoughness)
        : NoL * INV_PI;
    float pdfSpec = (G1_v * D) / max(4.0 * NoV, 1e-6);
    float pDiffRefl = BSDF_TRANSLUCENT(m) ? pDiff * (1.0 - m.translucency) : pDiff;  // sampleBsdfV's diffuse split
    res.pdf = pDiffRefl * pdfDiff + (pSpec + pTrans * v.fTransV) * pdfSpec + pCoat * pdfCoat;
    return res;
}

// Blender's Translucent BSDF on the far side (wi below the shading normal): colour / pi times its share of the diffuse
// lobe, cosine-sampled from the diffuse lobe's pick (sampleBsdfV); 0 elsewhere.
BsdfEval evalTranslucentV(EvalMaterial m, BsdfViewData v, float3 wi) {
    BsdfEval res;
    res.diffuse = float3(0.0);
    res.specular = float3(0.0);
    res.pdf = 0.0;
    float NoLt = -dot(m.normal, wi);
    if (!BSDF_TRANSLUCENT(m) || !v.valid || NoLt <= 1e-5) return res;
    float kT = (1.0 - m.metallic) * (1.0 - m.transmission) * (1.0 - m.sssSuppress) * m.translucency;
    res.diffuse = m.translucentColor * (kT * INV_PI);
    res.pdf = v.pDiff * m.translucency * NoLt * INV_PI;
    return res;
}

BsdfEval evalBsdf(EvalMaterial m, float3 wo, float3 wi) {
#if RT_ENABLE_EXT_BSDF && RT_ENABLE_HAIR
    if (m.isHair) return evalHairBsdf(m, wo, wi);
#endif
    return evalBsdfV(m, prepareBsdfView(m, wo), wo, wi);
}

// Walter et al. (2007) Microfacet GGX Transmission BSDF evaluation + PDF for opposite-hemisphere NEE & MIS
// Enables unbiased caustic convergence through rough frosted glass and filter_glossy-regularized windows/bottles.
BsdfEval evalGlassTransmissionV(EvalMaterial m, BsdfViewData v, float3 wo, float3 wi, bool frontFace) {
    BsdfEval res;
    res.diffuse = float3(0.0);
    res.specular = float3(0.0);
    res.pdf = 0.0;
    float3 N = m.normal;
    float NoV = v.NoV;
    float NoL_t = -dot(N, wi);
    if (!v.valid || NoL_t <= 1e-5) return res;

    float pTrans = v.pTrans;
    float wCoat = v.wCoat;
    float wTrans = (1.0 - wCoat) * (1.0 - m.metallic) * m.transmission;
    if (pTrans <= 1e-5 || wTrans <= 1e-5) return res;

    if (m.isThinWalled) {
        // Cycles bsdf_thin_glass_transmission_eval: GGX reflection of the mirrored direction at thinGlassTransAlpha,
        // weighted by the sheet's transmittance T' (macro Fresnel, no per-microfacet 1 - F)
        float3 wiRefl = normalize(wi - 2.0 * dot(wi, N) * N);
        float3 H = normalize(wo + wiRefl);
        float NoH = max(dot(N, H), 0.0);
        float aT = thinGlassTransAlpha(m.alpha, m.ior);
        float D = ggxD(NoH, aT);
        float G2 = ggxG2(NoV, NoL_t, aT);
        float G1 = ggxG1(NoV, aT);
        float pT = 1.0 - v.fTransV;
        // Wave 18: uncapped, as the sampled weight below (sampleBsdfV) is: see the solid lobe's note
        res.specular = v.thinT * (wTrans * ((D * G2) / max(4.0 * NoV * NoL_t, 1e-6)));
        res.pdf = pTrans * pT * (G1 * D) / max(4.0 * NoV, 1e-6);
        return res;
    }

    float etaI = frontFace ? 1.0 : m.ior;
    float etaT = frontFace ? m.ior : 1.0;
    float3 Ht = -(etaI * wo + etaT * wi);
    float hLen = length(Ht);
    if (hLen < 1e-5) return res;
    Ht /= hLen;
    if (dot(N, Ht) < 0.0) Ht = -Ht;
    float NoH = dot(N, Ht);
    float VoH = dot(wo, Ht);
    float LoH = dot(wi, Ht);
    if (NoH <= 1e-5 || VoH <= 1e-5 || LoH >= -1e-5) return res;

    float F = fresnelDielectric(VoH, etaI, etaT);
    float D = ggxD(NoH, m.alpha);
    float G2 = ggxG2(NoV, NoL_t, m.alpha);
    float G1 = ggxG1(NoV, m.alpha);
    float denom = etaI * VoH + etaT * LoH;
    float denom2 = max(denom * denom, 1e-6);
    float dwh_dwi = (etaT * etaT * abs(LoH)) / denom2;
    float pMs = moonrayTransEnergyLoss(max(m.ior, 1.05), NoV, m.roughness, !frontFace);
    float3 tint = any(m.sigmaA > 0.0) ? float3(1.0) : sqrt(max(m.baseColor, float3(1e-4)));  // M3: absorbing = Beer-Lambert
    float fVal = (abs(VoH) * abs(LoH) / max(NoV * NoL_t, 1e-5)) * (etaT * etaT * (1.0 - F) * D * G2) / denom2;
    // Wave 18 (pool caustics FAULT-LOG #3): no cap on the BTDF. A light reached through smooth water / glass that
    // filter_glossy widened to roughness 0.25 (alpha 0.0625) peaks at f ~ 700 (a ray leaving water near the normal:
    // D ~ 81 over (etaI VoH + etaT LoH)^2 ~ 0.11), and the old min(f, 50) cut 30-60 % of the lobe's integral, but
    // only on this NEE side: sampleBsdfV's refraction weight ((1 - F) G2 / G1) never was capped, so the MIS pair
    // disagreed and the sun (NEE takes nearly all of its MIS weight) reached the floor under water at ~0.5x Cycles.
    // Fireflies are the shot's light clamps' job (clampLightSum), as in Cycles.
    res.specular = tint * (wTrans * fVal);
    res.pdf = pTrans * (1.0 - pMs) * (1.0 - F) * (G1 * VoH * D / max(NoV, 1e-5)) * dwh_dwi;
    return res;
}

// The far side's BSDF (opposite-hemisphere NEE and MIS): the Translucent BSDF's lobe, plus rough glass transmission
BsdfEval evalTransmissionBsdfV(EvalMaterial m, BsdfViewData v, float3 wo, float3 wi, bool frontFace) {
    BsdfEval res = evalTranslucentV(m, v, wi);
    if (m.transmission <= 1e-4 || m.roughness < 0.08) return res;
    BsdfEval glass = evalGlassTransmissionV(m, v, wo, wi, frontFace);
    glass.diffuse += res.diffuse;
    glass.pdf += res.pdf;
    return glass;
}

BsdfEval evalTransmissionBsdf(EvalMaterial m, float3 wo, float3 wi, bool frontFace) {
    if ((m.transmission <= 1e-4 || m.roughness < 0.08) && !BSDF_TRANSLUCENT(m)) {
        BsdfEval res;
        res.diffuse = float3(0.0);
        res.specular = float3(0.0);
        res.pdf = 0.0;
        return res;
    }
    return evalTransmissionBsdfV(m, prepareBsdfView(m, wo), wo, wi, frontFace);
}

// Sample Principled BSDF (supports diffuse, metallic, dielectric spec, anisotropic GGX, clearcoat, glass, hair)
BsdfSample sampleBsdfV(EvalMaterial m, BsdfViewData v, float3 wo, bool frontFace, inout uint rng, float uSelQmc = -1.0, float2 uDirQmc = float2(-1.0, -1.0), float etaI_override = 0.0, float etaT_override = 0.0) {
#if RT_ENABLE_EXT_BSDF && RT_ENABLE_HAIR
    if (m.isHair) return sampleHairBsdf(m, wo, rng);
#endif

    BsdfSample s;
    s.isDiffuseTrans = false;
    s.wi = float3(0, 1, 0);
    s.weight = float3(0.0);
    s.pdf = 0.0;
    s.isSpecular = false;
    s.isTransmission = false;
    s.diffFrac = float3(0.0);
    s.noDgBudget = false;

    float3 N = m.normal;
    float NoV = v.NoV;
    if (!v.valid) return s;

    float3 T = v.T, B = v.B;
#if RT_ENABLE_EXT_BSDF
    bool useAniso = (m.anisotropy > 1e-3);
#endif
    float3 woLocal = float3(dot(wo, T), dot(wo, B), NoV);

    float pDiff = v.pDiff, pSpec = v.pSpec, pCoat = v.pCoat, pTrans = v.pTrans;

    float uSelect = (uSelQmc >= 0.0) ? uSelQmc : rand01(rng);
    float2 u = (uDirQmc.x >= 0.0) ? uDirQmc : rand02(rng);

    // 1. Transmission / Glass lobe (solid dielectric + thin-walled sheet + thin-film soap-bubble iridescence)
    if (uSelect < pTrans && BSDF_TRANSMISSION(m)) {
        // Wave 12 variance: the glass events (multi-scatter pick, Fresnel reflect / refract) take the rest of the
        // lobe-selection number, remapped to [0, 1) (Cycles reuses its lobe-pick random the same way) instead of fresh
        // white noise: with the caller's Owen-scrambled Sobol dimension the reflect / refract split is stratified
        // across a pixel's samples, the main source of the salt-and-pepper noise inside smooth glass.
        float uEvt = (uSelQmc >= 0.0) ? min(uSelect / max(pTrans, 1e-6), 0.99999994) : rand01(rng);
        if (m.isThinWalled) {
            // Cycles thin glass (bsdf_thin_glass_setup): reflect with the sheet's reflectance R' on the GGX lobe of
            // the material's alpha, else transmit with T' on the GGX lobe of thinGlassTransAlpha mirrored through
            // the sheet (no Snell bending; the base colour by Beer-Lambert along the refracted path). The pick uses
            // the macro (NoV) Fresnel, as Cycles weights its two closures.
            float pR = clamp(v.fTransV, 0.0, 0.999);
            if (uEvt < pR) {
                float3 hLocal = sampleGgxVndf(woLocal, m.alpha, u);
                float3 H = normalize(T * hLocal.x + B * hLocal.y + N * hLocal.z);
                float3 wi = reflect(-wo, H);
                float NoL = dot(N, wi);
                if (NoL <= 1e-5) return s;
                float G2 = ggxG2(NoV, NoL, m.alpha);
                float G1 = ggxG1(NoV, m.alpha);
                s.wi = wi;
                s.weight = (v.thinR / max(pR, 1e-4)) * min(G2 / max(G1, 1e-6), 2.5);
                s.pdf = max(pTrans * pR * (G1 * ggxD(max(dot(N, H), 0.0), m.alpha)) / max(4.0 * NoV, 1e-6), 1e-6);
                s.isSpecular = m.roughness < 0.25;
                s.isTransmission = false;
                return s;
            } else {
                // Mirror microfacet reflection across macro-normal N -> exact -wo for smooth sheet, GGX blur for frosted sheet!
                float aT = thinGlassTransAlpha(m.alpha, m.ior);
                float3 hLocal = sampleGgxVndf(woLocal, aT, u);
                float3 H = normalize(T * hLocal.x + B * hLocal.y + N * hLocal.z);
                float3 rVec = reflect(-wo, H);
                float3 wi = normalize(rVec - 2.0 * dot(rVec, N) * N);
                float NoL = -dot(N, wi);
                // Wave 14: a microfacet that mirrors the ray back onto the viewer's side is no transmission: the
                // sample ends (Cycles bsdf_microfacet_ggx_sample returns LABEL_NONE). It used to be sent straight
                // through (wi = -wo) at the full T' weight: light the sheet's lobe never scatters there, added on top.
                // A smooth sheet (aT ~1e-4) never gets here.
                if (NoL <= 1e-5) return s;
                float G2 = ggxG2(NoV, NoL, aT);
                float G1 = ggxG1(NoV, aT);
                float pT = 1.0 - pR;
                s.wi = wi;
                s.weight = (v.thinT / max(pT, 1e-4)) * min(G2 / max(G1, 1e-6), 2.5);
                s.pdf = (m.roughness >= 0.08)
                    ? max(pTrans * pT * (G1 * ggxD(max(dot(N, H), 0.0), aT)) / max(4.0 * NoV, 1e-6), 1e-6)
                    : 1.0;
                s.isSpecular = m.roughness < 0.25;
                s.isTransmission = true;
                return s;
            }
        }

        float etaI = (etaI_override > 0.0) ? etaI_override : (frontFace ? 1.0 : m.ior);
        float etaT = (etaT_override > 0.0) ? etaT_override : (frontFace ? m.ior : 1.0);
        float eta = etaI / etaT;
        // Exact Cycles 4.x Principled v2 solid dielectric transmission tint: sqrt(baseColor) per interface
        // so entering + exiting a solid applies baseColor^1 exactly (matching Cycles to 4 decimal places!).
        // M3: an absorbing solid (sigmaA > 0) tints by Beer-Lambert along the path inside instead (wavefront.slang)
        float3 tint = any(m.sigmaA > 0.0) ? float3(1.0) : sqrt(max(m.baseColor, float3(1e-4)));

        // MoonRay Kulla '17 / Kelemen '01 multi-scatter compensation for rough frosted glass / ice / jade
        float pMs = moonrayTransEnergyLoss(max(m.ior, 1.05), NoV, m.roughness, !frontFace);
        bool msPick = false;
        if (pMs > 0.005) {
            // one uniform, two nested choices: [0, pMs) = the multi-scatter lobe, the rest the single-scatter one
            msPick = (uEvt < pMs);
            uEvt = msPick ? min(uEvt / pMs, 0.99999994) : min((uEvt - pMs) / max(1.0 - pMs, 1e-6), 0.99999994);
        }
        if (msPick) {
            float pReflMs = moonrayTransCompReflectProb(etaI, etaT, m.roughness);
            float3 wiLocal = sampleCosineHemisphere(u);
            if (uEvt < pReflMs) {
                float3 wi = normalize(T * wiLocal.x + B * wiLocal.y + N * wiLocal.z);
                s.wi = wi;
                s.weight = frontFace ? float3(1.0) : tint;
                s.pdf = max(pTrans * pMs * pReflMs * (wiLocal.z * INV_PI), 1e-6);
                s.isSpecular = false;
                s.isTransmission = false;
                return s;
            } else {
                float3 wi = normalize(T * wiLocal.x + B * wiLocal.y - N * wiLocal.z);
                s.wi = wi;
                s.weight = tint;
                s.pdf = 1.0;
                s.isSpecular = false;
                s.isTransmission = true;
                return s;
            }
        }
        float ssInvProb = 1.0 / max(1.0 - pMs, 0.25);

        float3 hLocal = sampleGgxVndf(woLocal, m.alpha, u);
        float3 H = normalize(T * hLocal.x + B * hLocal.y + N * hLocal.z);
        float VoH = max(dot(wo, H), 1e-5);
        float3 F_rgb = (frontFace && BSDF_THIN_FILM(m))
            ? evalThinFilmIridescence(VoH, m.thinFilmThickness, m.thinFilmIor, m.ior, m.baseColor, 0.0)
            : float3(fresnelDielectric(VoH, etaI, etaT));
        float F = clamp(luma(F_rgb), 0.0, 1.0);

        float uRefl = uEvt;
        if (uRefl < F) {
            // Dielectric reflection
            float3 wi = reflect(-wo, H);
            float NoL = dot(N, wi);
            if (NoL <= 1e-5) return s;
            float G2 = ggxG2(NoV, NoL, m.alpha);
            float G1 = ggxG1(NoV, m.alpha);
            s.wi = wi;
            s.weight = (F_rgb / max(F, 1e-4)) * min((G2 / max(G1, 1e-6)) * ssInvProb, 2.5);
            s.pdf = max(pTrans * (1.0 - pMs) * F * (G1 * ggxD(max(dot(N, H), 0.0), m.alpha)) / max(4.0 * NoV, 1e-6), 1e-6);
            s.isSpecular = m.roughness < 0.25;
            s.isTransmission = false;
            return s;
        } else {
            // Dielectric refraction (Snell's law)
            float3 wi = refract(-wo, H, eta);
            float NoL = -dot(N, wi);
            if (length(wi) < 0.5 || NoL <= 1e-5) return s;
            wi = normalize(wi);
            float G2 = ggxG2(NoV, NoL, m.alpha);
            float G1 = ggxG1(NoV, m.alpha);
            s.wi = wi;
            s.weight = tint * ((float3(1.0) - F_rgb) / max(1.0 - F, 1e-4)) * min((G2 / max(G1, 1e-6)) * ssInvProb, 2.5);
            if (m.roughness >= 0.08) {
                float LoH = dot(wi, H);
                float denom = etaI * VoH + etaT * LoH;
                float dwh_dwi = (etaT * etaT * abs(LoH)) / max(denom * denom, 1e-6);
                s.pdf = max(pTrans * (1.0 - pMs) * (1.0 - F) * (G1 * VoH * ggxD(max(dot(N, H), 0.0), m.alpha) / max(NoV, 1e-5)) * dwh_dwi, 1e-6);
            } else {
                s.pdf = 1.0; // delta-like for smooth glass MIS handling
            }
            s.isSpecular = m.roughness < 0.25;
            s.isTransmission = true;
            return s;
        }
    }

    // 2. Clearcoat lobe
    if (uSelect < pTrans + pCoat && m.coatWeight > 1e-4) {
        // M3: sampled in the coat normal's frame (the frame of N when coat_normal is not authored)
        float3 Tc = T, Bc = B, Nc = N;
        float3 woC = woLocal;
        if (any(v.Nc != N)) {
            Nc = v.Nc;
            buildOnb(Nc, Tc, Bc);
            woC = float3(dot(wo, Tc), dot(wo, Bc), v.NoVc);
        }
        float3 hLocal;
#if RT_ENABLE_EXT_BSDF
        if (v.cax > 0.0) {
            // the anisotropic coat in its own tangent frame (OpenPBR coat_roughness_anisotropy)
            Nc = v.Nc;
            Tc = v.Tc;
            Bc = v.Bc;
            woC = float3(dot(wo, Tc), dot(wo, Bc), v.NoVc);
            hLocal = sampleGgxVndfAniso(woC, v.cax, v.cay, u);
        } else
#endif
        {
            hLocal = sampleGgxVndf(woC, m.coatAlpha, u);
        }
        float3 H = normalize(Tc * hLocal.x + Bc * hLocal.y + Nc * hLocal.z);
        float3 wi = reflect(-wo, H);
        // Below the geometric surface: reject (pdf 0). Bending wi up to the horizon without its pdf biased
        // grazing samples toward distant lit walls.
        if (dot(wi, m.geomNormal) <= 0.0) return s;
        float NoL = dot(N, wi);
        if (NoL <= 1e-5) return s;
        BsdfEval ev = evalBsdfV(m, v, wo, wi);
        if (ev.pdf <= 1e-6) return s;
        s.wi = wi;
        s.weight = (ev.diffuse + ev.specular) * NoL / ev.pdf;
        s.pdf = ev.pdf;
        s.isSpecular = m.coatRoughness < 0.25;
        s.diffFrac = ev.diffuse / max(ev.diffuse + ev.specular, float3(1e-7));
        return s;
    }

    // 3. Main Specular GGX lobe (anisotropic or isotropic VNDF)
    if (uSelect < pTrans + pCoat + pSpec) {
        float3 hLocal;
#if RT_ENABLE_EXT_BSDF
        if (useAniso) {
            hLocal = sampleGgxVndfAniso(woLocal, v.ax, v.ay, u);
        } else {
            hLocal = sampleGgxVndf(woLocal, m.alpha, u);
        }
#else
        hLocal = sampleGgxVndf(woLocal, m.alpha, u);
#endif
        float3 H = normalize(T * hLocal.x + B * hLocal.y + N * hLocal.z);
        float3 wi = reflect(-wo, H);
        // Below the geometric surface: reject (pdf 0). Bending wi up to the horizon without its pdf biased
        // grazing samples toward distant lit walls.
        if (dot(wi, m.geomNormal) <= 0.0) return s;
        float NoL = dot(N, wi);
        if (NoL <= 1e-5) return s;
        BsdfEval ev = evalBsdfV(m, v, wo, wi);
        if (ev.pdf <= 1e-6) return s;
        s.wi = wi;
        s.weight = (ev.diffuse + ev.specular) * NoL / ev.pdf;
        s.pdf = ev.pdf;
        s.isSpecular = (m.roughness < 0.25) || (m.metallic > 0.5 && m.roughness < 0.55);
        s.diffFrac = ev.diffuse / max(ev.diffuse + ev.specular, float3(1e-7));
        return s;
    }

    // 4b. Translucent BSDF: its share of the diffuse pick, cosine-sampled on the far side (Cycles bsdf_translucent_sample).
    // The rest of the lobe-selection number picks it, remapped as the glass events do, so the direction keeps u.
    if (BSDF_TRANSLUCENT(m)) {
        float accDiff = pTrans + pCoat + pSpec;
        float uDiff = saturate((uSelect - accDiff) / max(pDiff, 1e-6));
        if (uDiff < m.translucency) {
            float3 wl = sampleCosineHemisphere(u);
            float3 wiT = normalize(T * wl.x + B * wl.y - N * wl.z);
            // leaves through the geometric back side (a translucent sample above Ng is no transmission: none)
            if (dot(wiT, m.geomNormal) >= 0.0 || wl.z <= 1e-5) return s;
            BsdfEval et = evalTranslucentV(m, v, wiT);
            if (et.pdf <= 1e-6) return s;
            s.wi = wiT;
            s.weight = et.diffuse * wl.z / et.pdf;
            s.pdf = et.pdf;
            s.isSpecular = false;
            s.isTransmission = false;
            s.isDiffuseTrans = true;
            s.diffFrac = float3(1.0);
            return s;
        }
    }

    // 4. Diffuse lobe: EON's CLTC + uniform sampling (sampleEon; the cosine lobe at diffuse roughness 0)
    float3 wiLocal = sampleEon(woLocal, m.diffuseRoughness, u);
    float3 wi = normalize(T * wiLocal.x + B * wiLocal.y + N * wiLocal.z);
    // Below the geometric surface: reject (pdf 0), as the specular and coat lobes do. A bumped N's cosine
    // hemisphere dips under Ng; those samples would leave through a single-sided wall into the sky behind it.
    if (dot(wi, m.geomNormal) <= 0.0) return s;
    float NoL = dot(N, wi);
    if (NoL <= 1e-5) return s;
    BsdfEval ev = evalBsdfV(m, v, wo, wi);
    if (ev.pdf <= 1e-6) return s;
    s.wi = wi;
    s.weight = (ev.diffuse + ev.specular) * NoL / ev.pdf;
    s.pdf = ev.pdf;
    s.isSpecular = false;
    s.diffFrac = ev.diffuse / max(ev.diffuse + ev.specular, float3(1e-7));
    return s;
}

BsdfSample sampleBsdf(EvalMaterial m, float3 wo, bool frontFace, inout uint rng, float uSelQmc = -1.0, float2 uDirQmc = float2(-1.0, -1.0), float etaI_override = 0.0, float etaT_override = 0.0) {
#if RT_ENABLE_EXT_BSDF && RT_ENABLE_HAIR
    if (m.isHair) return sampleHairBsdf(m, wo, rng);
#endif
    return sampleBsdfV(m, prepareBsdfView(m, wo), wo, frontFace, rng, uSelQmc, uDirQmc, etaI_override, etaT_override);
}
