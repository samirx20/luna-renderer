// Pass 2: ReSTIR Direct Illumination (Initial RIS + Temporal Reuse + Spatial Reuse)
// Produces demodulated direct diffuse & specular lighting with 1-2 shadow rays/pixel at 30-60 fps.
#include "common.slang"
#include "bsdf.slang"
#include "lights.slang"

static const uint RES_DOME = 0xFFFFFFFFu;
static const uint RES_INVALID = 0xFFFFFFFEu;

DiReservoir emptyDiRes() {
    DiReservoir r;
    r.lightIdx = RES_INVALID;
    r.weightSum = 0.0;
    r.W = 0.0;
    r.M = 0u;
    r.samplePos = float3(0.0);
    r.targetPdf = 0.0;
    r.radiance = float3(0.0);
    r.flags = 0u;
    return r;
}

bool updateDiRes(inout DiReservoir r, uint lightIdx, float3 samplePos, float3 radiance, uint flags,
                 float targetPdf, float weight, inout uint rng) {
    r.weightSum += weight;
    r.M += 1u;
    if (r.weightSum > 0.0 && rand01(rng) * r.weightSum < weight) {
        r.lightIdx = lightIdx;
        r.samplePos = samplePos;
        r.radiance = radiance;
        r.flags = flags;
        r.targetPdf = targetPdf;
        return true;
    }
    return false;
}

// Reconstruct lightweight EvalMaterial from G-Buffer + material table
EvalMaterial gbufMaterial(uint2 px, out float3 pos, out float3 wo, out float linearDepth) {
    float4 posObj = gGbufPosObj[px];
    float4 albMet = gOutAlbedo[px];
    float4 normRough = gOutNormal[px];
    float4 mot = gGbufMotion[px];
    float4 emTrans = gAccum[px];

    pos = posObj.xyz;
    linearDepth = mot.z;
    wo = normalize(gCam.camPosNear.xyz - pos);

    uint matIdx = uint(max(mot.w, 0.0));
    GpuMaterial gm = gMaterials[matIdx];

    EvalMaterial m = (EvalMaterial)0;
    m.baseColor = albMet.rgb;
    m.metallic = albMet.a;
    m.normal = normalize(normRough.xyz);
    m.roughness = clamp(normRough.w, 0.005, 1.0);
    m.alpha = max(m.roughness * m.roughness, 1e-4);
    m.ior = max(gm.roughMetalIorSpec.z, 1.01);
    m.specularLevel = max(gm.roughMetalIorSpec.w, 0.0);
    m.emission = emTrans.rgb;
    m.coatWeight = clamp(gm.coatParams.x, 0.0, 1.0);
    m.coatRoughness = clamp(gm.coatParams.y, 0.005, 1.0);
    m.coatAlpha = max(m.coatRoughness * m.coatRoughness, 1e-4);
    m.coatIor = max(gm.coatParams.z, 1.01);
    m.coatTint = clamp(gm.coatTintSubsurf.rgb, float3(0.0), float3(1.0));
    m.transmission = clamp(emTrans.a, 0.0, 1.0);
    m.sheenWeight = clamp(gm.sheenParams.x, 0.0, 1.0);
    m.sheenRoughness = clamp(gm.sheenParams.y, 0.05, 1.0);
    m.sheenTint = clamp(gm.sheenTintAniso.rgb, float3(0.0), float3(1.0));
    m.opacity = 1.0;
    m.alphaThreshold = 0.0;
    m.tangent = float3(1.0, 0.0, 0.0);
    m.anisotropy = clamp(gm.sheenTintAniso.w, 0.0, 0.99);
    m.anisoRotation = gm.sssAnisoHair.y;
    m.specTint = clamp(gm.specTintSssG.rgb, float3(0.0), float3(4.0));  // M3 (spec tint texture not read here)
    m.coatNormal = m.normal;
    m.sssG = clamp(gm.specTintSssG.w, -0.9, 0.9);
    m.subsurfWeight = 0.0;
    m.subsurfRadius = float3(0.01);
    m.subsurfScale = 0.05;
    m.hairRadialRoughness = 0.3;
    m.hairShiftRad = 0.034906585;
    m.isHair = false;
    return m;
}

// Evaluate target PDF p_hat for a reservoir sample at shading point (pos, mat, wo)
float evalDiTarget(DiReservoir s, float3 pos, EvalMaterial mat, float3 wo, out float3 dir, out float dist) {
    dir = float3(0, 1, 0);
    dist = 1e20;
    if (s.lightIdx == RES_INVALID) return 0.0;

    bool isDome = (s.flags & 1u) != 0u;
    bool isDistant = (s.flags & 2u) != 0u;
    float geom = 1.0;
    if (isDome || isDistant) {
        dir = normalize(s.samplePos);
        dist = 1e20;
    } else {
        float3 toL = s.samplePos - pos;
        float d2 = dot(toL, toL);
        dist = sqrt(max(d2, 1e-6));
        dir = toL / dist;
        // Include inverse-square falloff for local lights? Note: sample weight already carried area/d^2 via source PDF,
        // so p_hat is in solid-angle measure at the current point (Jacobian handled on reuse).
        geom = 1.0;
    }

    float NoL = dot(mat.normal, dir);
    if (NoL <= 1e-5) return 0.0;

    BsdfEval ev = evalBsdf(mat, wo, dir);
    float3 contrib = (ev.diffuse + ev.specular) * s.radiance * NoL * geom;
    return max(luma(contrib), 0.0);
}

// --- Stage 2A: Initial RIS candidate sampling + visibility shadow ray ---
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirDiInitial(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint idx = px.y * W + px.x;

    if (gOutDepth[px] >= 0.9999) {
        gDiResA[idx] = emptyDiRes();
        return;
    }

    uint frameIdx = gCam.frameParams.z;
    uint rng = initRng(px, frameIdx, 0x2468ACE1u);
    float3 pos, wo;
    float linDepth;
    EvalMaterial mat = gbufMaterial(px, pos, wo, linDepth);

    DiReservoir res = emptyDiRes();
    uint numLights = gCam.sceneParams.x;
    bool hasDome = gCam.domeColorIntensity.w > 0.0;

    if (numLights == 0u && !hasDome) {
        gDiResA[idx] = res;
        return;
    }

    uint nCand = (numLights == 0u) ? 4u : clamp(numLights + 4u, 8u, 16u);
    uint firstLocal = 0u;
    while (firstLocal < numLights && asuint(gLights[firstLocal].posType.w) == LIGHT_DISTANT) {
        firstLocal++;
    }
    uint numLocal = numLights - firstLocal;
    float wDome = hasDome ? 0.30 : 0.0;
    float wDist = (firstLocal > 0u) ? 0.25 : 0.0;
    float wLocal = (numLocal > 0u) ? 0.45 : 0.0;
    float wSum = max(wDome + wDist + wLocal, 1e-6);
    float pDome = wDome / wSum;
    float pDist = wDist / wSum;
    float pLocal = wLocal / wSum;

    for (uint c = 0u; c < nCand; ++c) {
        float uPick = rand01(rng);
        if (uPick < pDome) {
            float3 dDir, dRad;
            float dPdf;
            sampleDome(rand02(rng), dDir, dRad, dPdf);
            float NoL = dot(mat.normal, dDir);
            if (NoL > 1e-5 && any(dRad > 0.0)) {
                BsdfEval ev = evalBsdf(mat, wo, dDir);
                float pHat = luma((ev.diffuse + ev.specular) * dRad * NoL);
                float srcPdf = max(dPdf * pDome, 1e-8);
                updateDiRes(res, RES_DOME, dDir, dRad, 1u, pHat, pHat / srcPdf, rng);
            } else {
                res.M += 1u;
            }
        } else if (uPick < pDome + pDist) {
            uint li = min(uint(rand01(rng) * float(firstLocal)), firstLocal - 1u);
            LightSample ls;
            if (sampleAnalyticLight(li, pos, rand02(rng), ls)) {
                float NoL = dot(mat.normal, ls.dir);
                if (NoL > 1e-5 && any(ls.radiance > 0.0)) {
                    BsdfEval ev = evalBsdf(mat, wo, ls.dir);
                    float pHat = luma((ev.diffuse + ev.specular) * ls.radiance * NoL);
                    float srcPdf = max(ls.pdf * (pDist / float(firstLocal)), 1e-8);
                    uint flags = 2u | (ls.castShadow ? 0u : 4u);
                    updateDiRes(res, li, ls.lightPos, ls.radiance, flags, pHat, pHat / srcPdf, rng);
                } else {
                    res.M += 1u;
                }
            } else {
                res.M += 1u;
            }
        } else {
            uint li = firstLocal + min(uint(rand01(rng) * float(numLocal)), numLocal - 1u);
            GpuLight gl = gLights[li];
            uint lt = asuint(gl.posType.w);
            float maxR = (lt == LIGHT_RECT) ? 0.6 * (gl.tangentWidth.w + gl.bitangentHeight.w) : gl.tangentWidth.w;
            if (dot(mat.normal, gl.posType.xyz - pos) <= (-maxR - 1e-4)) {
                res.M += 1u;
                continue;
            }
            LightSample ls;
            if (sampleAnalyticLight(li, pos, rand02(rng), ls)) {
                float NoL = dot(mat.normal, ls.dir);
                if (NoL > 1e-5 && any(ls.radiance > 0.0)) {
                    BsdfEval ev = evalBsdf(mat, wo, ls.dir);
                    float pHat = luma((ev.diffuse + ev.specular) * ls.radiance * NoL);
                    float srcPdf = max(ls.pdf * (pLocal / float(numLocal)), 1e-8);
                    uint flags = (ls.isDistant ? 2u : 0u) | (ls.castShadow ? 0u : 4u);
                    updateDiRes(res, li, ls.lightPos, ls.radiance, flags, pHat, pHat / srcPdf, rng);
                } else {
                    res.M += 1u;
                }
            } else {
                res.M += 1u;
            }
        }
    }

    if (res.targetPdf > 1e-8 && res.M > 0u) {
        res.W = res.weightSum / (float(res.M) * res.targetPdf);
        // Trace 1 visibility shadow ray for the selected candidate (skip if light has shadows disabled)
        if ((res.flags & 4u) == 0u) {
            float3 dir;
            float dist;
            evalDiTarget(res, pos, mat, wo, dir, dist);
            float3 orig = offsetRay(pos, mat.normal);
            float tMax = (dist > 1e10) ? 1e20 : max(dist - 2e-3, 1e-4);
            if (!traceVisibility(orig, dir, 1e-4, tMax)) {
                res.W = 0.0;
                res.weightSum = 0.0;
            }
        }
    } else {
        res.W = 0.0;
    }

    gDiResA[idx] = res;
}

// --- Stage 2B: Temporal Reservoir Reuse (gDiResA + prev gDiResB -> gDiResB) ---
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirDiTemporal(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint idx = px.y * W + px.x;
    DiReservoir curr = gDiResA[idx];

    if (gOutDepth[px] >= 0.9999 || gCam.frameParams.z == 0u) {
        gDiResB[idx] = curr;
        return;
    }

    uint rng = initRng(px, gCam.frameParams.z, 0x55AA55AAu);
    float3 pos, wo;
    float linDepth;
    EvalMaterial mat = gbufMaterial(px, pos, wo, linDepth);

    float2 motion = gGbufMotion[px].xy;
    float2 prevUv = (float2(px) + 0.5) / float2(W, H) + motion;
    int2 prevPx = int2(floor(prevUv * float2(W, H)));

    DiReservoir combined = emptyDiRes();
    // Add current sample
    if (curr.lightIdx != RES_INVALID && curr.W > 0.0) {
        float w = curr.targetPdf * curr.W * float(curr.M);
        combined.lightIdx = curr.lightIdx;
        combined.samplePos = curr.samplePos;
        combined.radiance = curr.radiance;
        combined.flags = curr.flags;
        combined.targetPdf = curr.targetPdf;
        combined.weightSum = w;
        combined.M = curr.M;
    } else {
        combined.M = curr.M;
    }

    // Reproject temporal neighbor
    if (prevPx.x >= 0 && prevPx.y >= 0 && prevPx.x < int(W) && prevPx.y < int(H)) {
        float4 prevND = gGbufPrevNormDepth[uint2(prevPx)];
        float prevDepth = prevND.w;
        float3 prevNorm = prevND.xyz;
        bool valid = (prevDepth > 0.0)
            && (abs(linDepth - prevDepth) / max(linDepth, 1e-3) < 0.08)
            && (dot(mat.normal, prevNorm) > 0.85);

        if (valid) {
            uint prevIdx = uint(prevPx.y) * W + uint(prevPx.x);
            DiReservoir prev = gDiResB[prevIdx];
            // Short history while anything moves (a moving object's shadow): 4 frames instead of 20.
            uint clampedM = min(prev.M, sceneInMotion() ? 4u : 20u);
            if (prev.lightIdx != RES_INVALID && prev.W > 0.0 && clampedM > 0u) {
                float3 dir;
                float dist;
                float pHat = evalDiTarget(prev, pos, mat, wo, dir, dist);
                float w = pHat * prev.W * float(clampedM);
                uint oldM = combined.M;
                updateDiRes(combined, prev.lightIdx, prev.samplePos, prev.radiance, prev.flags, pHat, w, rng);
                combined.M = oldM + clampedM;
            }
        }
    }

    if (combined.targetPdf > 1e-8 && combined.M > 0u) {
        combined.W = min(combined.weightSum / (float(combined.M) * combined.targetPdf), 50.0);
    } else {
        combined.W = 0.0;
    }

    gDiResB[idx] = combined;
}

// --- Stage 2C: Spatial Reuse + Demodulated Direct Diffuse / Specular Output ---
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirDiSpatial(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint idx = px.y * W + px.x;

    if (gOutDepth[px] >= 0.9999) return;

    uint rng = initRng(px, gCam.frameParams.z, 0xCAFEBABEu);
    float3 pos, wo;
    float linDepth;
    EvalMaterial mat = gbufMaterial(px, pos, wo, linDepth);

    DiReservoir center = gDiResB[idx];
    DiReservoir combined = emptyDiRes();
    bool fromNeighbor = false;

    if (center.lightIdx != RES_INVALID && center.W > 0.0) {
        combined.lightIdx = center.lightIdx;
        combined.samplePos = center.samplePos;
        combined.radiance = center.radiance;
        combined.flags = center.flags;
        combined.targetPdf = center.targetPdf;
        combined.weightSum = center.targetPdf * center.W * float(center.M);
        combined.M = center.M;
    } else {
        combined.M = center.M;
    }

    static const uint SPATIAL_TAPS = 4u;
    static const float RADIUS = 14.0;
    for (uint s = 0u; s < SPATIAL_TAPS; ++s) {
        float2 u = rand02(rng);
        float ang = TWO_PI * u.x;
        float rad = RADIUS * sqrt(u.y);
        int2 nPx = int2(px) + int2(round(cos(ang) * rad), round(sin(ang) * rad));
        if (nPx.x < 0 || nPx.y < 0 || nPx.x >= int(W) || nPx.y >= int(H)) continue;

        float nDepth = gGbufMotion[uint2(nPx)].z;
        float3 nNorm = normalize(gOutNormal[uint2(nPx)].xyz);
        if (abs(linDepth - nDepth) / max(linDepth, 1e-3) > 0.06 || dot(mat.normal, nNorm) < 0.90) continue;

        DiReservoir nb = gDiResB[uint(nPx.y) * W + uint(nPx.x)];
        uint clampedM = min(nb.M, 20u);
        if (nb.lightIdx != RES_INVALID && nb.W > 0.0 && clampedM > 0u) {
            float3 dir;
            float dist;
            float pHat = evalDiTarget(nb, pos, mat, wo, dir, dist);
            float w = pHat * nb.W * float(clampedM);
            uint oldM = combined.M;
            if (updateDiRes(combined, nb.lightIdx, nb.samplePos, nb.radiance, nb.flags, pHat, w, rng)) {
                fromNeighbor = true;
            }
            combined.M = oldM + clampedM;
        }
    }

    float3 diffIrrad = float3(0.0);
    float3 specRad = float3(0.0);

    if (combined.targetPdf > 1e-8 && combined.M > 0u) {
        float Wfinal = min(combined.weightSum / (float(combined.M) * combined.targetPdf), 50.0);
        float3 dir;
        float dist;
        evalDiTarget(combined, pos, mat, wo, dir, dist);

        bool vis = true;
        if (fromNeighbor && (combined.flags & 4u) == 0u) {
            float3 orig = offsetRay(pos, mat.normal);
            float tMax = (dist > 1e10) ? 1e20 : max(dist - 2e-3, 1e-4);
            vis = traceVisibility(orig, dir, 1e-4, tMax);
        }

        if (vis) {
            float NoL = max(dot(mat.normal, dir), 0.0);
            BsdfEval ev = evalBsdf(mat, wo, dir);
            // Demodulate diffuse by baseColor so SVGF preserves albedo texture sharpness!
            float3 safeAlb = max(mat.baseColor, float3(0.02));
            diffIrrad = (ev.diffuse / safeAlb) * combined.radiance * NoL * Wfinal;
            // Smooth mirrors, glossy clearcoat & transmissive glass get direct light from the sharp BSDF specular ray in Pass 3 (avoid double-counting)
            bool pass3HandlesDirectSpec = (mat.transmission > 0.05) || (mat.roughness < 0.25 && mat.metallic > 0.1) || (mat.coatWeight > 0.1 && mat.coatRoughness < 0.2);
            specRad = pass3HandlesDirectSpec ? float3(0.0) : (ev.specular * combined.radiance * NoL * Wfinal);
        }
    }

    // Clamp extreme fireflies while preserving high-dynamic-range physical nit/lumen scenes
    float dm = max(diffIrrad.r, max(diffIrrad.g, diffIrrad.b));
    if (dm > 200.0) diffIrrad *= 200.0 / dm;
    float sm = max(specRad.r, max(specRad.g, specRad.b));
    if (sm > 400.0) specRad *= 400.0 / sm;

    gDiffuseRaw[px] = float4(max(diffIrrad, float3(0.0)), 1.0);
    gSpecularRaw[px] = float4(max(specRad, float3(0.0)), 1.0);
}
