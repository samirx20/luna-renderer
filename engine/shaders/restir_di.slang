// Pass 2: ReSTIR Direct Illumination (Initial RIS + Temporal Reuse + Spatial Reuse)
// Produces demodulated direct diffuse & specular lighting with 1-2 shadow rays/pixel at 30-60 fps.
#include "common.slang"
#include "bsdf.slang"
#include "lights.slang"
#include "gbuf_material.slang"

static const uint RES_DOME = 0xFFFFFFFFu;
static const uint RES_INVALID = 0xFFFFFFFEu;

// DiReservoir.flags: bit0 dome, bit1 distant, bit2 no shadow, bit3 two-sided light, bit4 has a light normal;
// bits 8..31 the light's normal at samplePos (octahedral, 12 + 12 bits). A local light's sample is kept in area
// measure (a point on the light), so reusing it at another pixel scores it with that pixel's own cosL / d^2.
static const uint DI_TWO_SIDED = 8u;
static const uint DI_HAS_NORMAL = 16u;

// The flags a local light sample is kept with (its normal and sidedness).
uint diLocalFlags(LightSample ls) {
    uint f = (ls.isDistant ? 2u : 0u) | (ls.castShadow ? 0u : 4u);
    if (!ls.isDistant && dot(ls.lightNormal, ls.lightNormal) > 0.5) {
        f |= DI_HAS_NORMAL | (ls.twoSided ? DI_TWO_SIDED : 0u) | (octPack12(ls.lightNormal) << 8u);
    }
    return f;
}

// cosL / d^2 of a local light sample seen from pos (1 for dome / distant samples, which are directions).
float diGeom(DiReservoir s, float3 pos, out float3 dir, out float dist) {
    if ((s.flags & 3u) != 0u) {
        dir = normalize(s.samplePos);
        dist = 1e20;
        return 1.0;
    }
    float3 toL = s.samplePos - pos;
    float d2 = max(dot(toL, toL), 1e-6);
    dist = sqrt(d2);
    dir = toL / dist;
    if ((s.flags & DI_HAS_NORMAL) == 0u) return 1.0;
    float c = dot(octUnpack12(s.flags >> 8u), -dir);
    float cosL = ((s.flags & DI_TWO_SIDED) != 0u) ? abs(c) : max(c, 0.0);
    return cosL / d2;
}

// gDiRes holds two frames (ping-pong halves), as gGiRes does. In half `cur` csRestirDiInitial leaves this frame's samples,
// which the temporal pass replaces, each pixel its own, by their reuse with the other half (the previous frame's, which
// nothing writes); the spatial pass reads half `cur`.
uint diCurBase(uint W, uint H) {
    return ((gCam.orthoParams.x >= 0.5) ? 1u : 0u) * (W * H);
}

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

// Target p_hat of a reservoir sample at shading point (pos, mat, wo): luma(f * Le * NoL * G), G = cosL / d^2 for a
// local light (area measure), 1 for dome / distant. geom returns G, so shading is f * Le * NoL * G * W.
// Light linking (as the path tracer): a linked light lights only the instances in its set; the dome lights all
bool diReaches(DiReservoir s, uint inst) {
    return s.lightIdx == RES_DOME || lightReachesInstance(gLights[s.lightIdx], inst);
}

// Shadow linking: a shadow ray toward a shadow-linked light is blocked only by that light's blocker set
bool diVisible(DiReservoir s, float3 orig, float3 dir, float tMax) {
    uint tag = (s.lightIdx == RES_DOME) ? 0u : lightShadowLinkTag(s.lightIdx);
    return traceVisibilityEx(orig, dir, 1e-4, tMax, -1.0, tag) == 0u;
}

float evalDiTarget(DiReservoir s, float3 pos, EvalMaterial mat, float3 wo, uint inst, out float3 dir, out float dist, out float geom) {
    dir = float3(0, 1, 0);
    dist = 1e20;
    geom = 0.0;
    if (s.lightIdx == RES_INVALID || !diReaches(s, inst)) return 0.0;
    geom = diGeom(s, pos, dir, dist);
    float NoL = dot(mat.normal, dir);
    if (NoL <= 1e-5 || geom <= 0.0) return 0.0;
    BsdfEval ev = evalBsdf(mat, wo, dir);
    return max(luma((ev.diffuse + ev.specular) * s.radiance * NoL * geom), 0.0);
}

float evalDiTarget(DiReservoir s, float3 pos, EvalMaterial mat, float3 wo, uint inst) {
    float3 dir;
    float dist, geom;
    return evalDiTarget(s, pos, mat, wo, inst, dir, dist, geom);
}

// W caps at 50 in solid-angle terms (W * G), as before the area measure.
float diCapW(float W, float geom) {
    return min(W, 50.0 / max(geom, 1e-8));
}

// --- Stage 2A: Initial RIS candidate sampling + visibility shadow ray ---
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirDiInitial(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint idx = diCurBase(W, H) + px.y * W + px.x;

    if (gOutDepth[px] >= 0.9999) {
        gDiRes[idx] = emptyDiRes();
        return;
    }

    uint frameIdx = gCam.frameParams.z;
    uint rng = initRng(px, frameIdx, 0x2468ACE1u);
    float3 pos, wo;
    float linDepth;
    EvalMaterial mat = gbufMaterial(px, pos, wo, linDepth);
    uint inst = gbufInstance(px);

    DiReservoir res = emptyDiRes();
    uint numLights = gCam.sceneParams.x;
    bool hasDome = gCam.domeColorIntensity.w > 0.0;

    if (numLights == 0u && !hasDome) {
        gDiRes[idx] = res;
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
            if (!lightReachesInstance(gLights[li], inst)) {
                res.M += 1u;
                continue;
            }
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
            // Light-tree candidates (as the path tracer's NEE): a light is picked by its importance seen from here
            // (energy, distance, orientation cone), so a scene of many lights gives each pixel its relevant ones.
            uint li = firstLocal;
            float pSel = 1.0 / float(numLocal);
            if (lightTreeBuilt()) {
                if (!lightTreePick(pos, gLightGrid[1], rand01(rng), li, pSel) || pSel <= 0.0) {
                    res.M += 1u;
                    continue;
                }
            } else {
                li = firstLocal + min(uint(rand01(rng) * float(numLocal)), numLocal - 1u);
            }
            GpuLight gl = gLights[li];
            if (!lightReachesInstance(gl, inst)) {
                res.M += 1u;
                continue;
            }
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
                    float srcPdf = ls.pdf * pLocal * pSel;
                    uint flags = diLocalFlags(ls);
                    // area measure: both the target and the source pdf take G = cosL / d^2 (the RIS weight is unchanged)
                    DiReservoir t = emptyDiRes();
                    t.lightIdx = li;
                    t.samplePos = ls.lightPos;
                    t.flags = flags;
                    float3 gd;
                    float gdist;
                    float g = diGeom(t, pos, gd, gdist);
                    pHat *= g;
                    srcPdf = max(srcPdf * g, 1e-20);
                    updateDiRes(res, li, ls.lightPos, ls.radiance, flags, pHat, pHat / srcPdf, rng);
                } else {
                    res.M += 1u;
                }
            } else {
                res.M += 1u;
            }
        }
    }

    if (res.targetPdf > 1e-20 && res.M > 0u) {
        res.W = res.weightSum / (float(res.M) * res.targetPdf);
        // Trace 1 visibility shadow ray for the selected candidate (skip if light has shadows disabled)
        if ((res.flags & 4u) == 0u) {
            float3 dir;
            float dist;
            diGeom(res, pos, dir, dist);
            float3 orig = offsetRay(pos, mat.normal);
            float tMax = (dist > 1e10) ? 1e20 : max(dist - 2e-3, 1e-4);
            if (!diVisible(res, orig, dir, tMax)) {
                res.W = 0.0;
                res.weightSum = 0.0;
            }
        }
    } else {
        res.W = 0.0;
    }

    gDiRes[idx] = res;
}

// --- Stage 2B: Temporal Reservoir Reuse (this frame's half with the previous one's, in place) ---
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirDiTemporal(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint curBase = diCurBase(W, H);
    uint prevBase = (W * H) - curBase;
    uint idx = curBase + px.y * W + px.x;

    // (this frame's sample stays as it is)
    if (gOutDepth[px] >= 0.9999 || gCam.frameParams.z == 0u) return;
    DiReservoir curr = gDiRes[idx];

    uint rng = initRng(px, gCam.frameParams.z, 0x55AA55AAu);
    float3 pos, wo;
    float linDepth;
    EvalMaterial mat = gbufMaterial(px, pos, wo, linDepth);
    uint inst = gbufInstance(px);

    float2 motion = gGbufMotion[px].xy;
    float2 prevUv = (float2(px) + 0.5) / float2(W, H) + motion;
    int2 prevPx = int2(floor(prevUv * float2(W, H)));

    // Generalized RIS with balance-heuristic MIS weights (Lin et al. 2022): each input's weight is
    // m_i * p_c(y_i) * W_i and the result's W = sum / p_c(selected); no 1/M normalisation.
    // m_prev(y) = M_p p_p(y) / (M_p p_p(y) + M_c p_c(y)), with p_p(y_prev) the target the previous pixel stored;
    // the current sample's m_c = M_c / (M_c + M_p) (the previous frame's surface is not kept, so p_p(y_c) ~ p_c(y_c)).
    DiReservoir prev = emptyDiRes();
    uint clampedM = 0u;
    if (prevPx.x >= 0 && prevPx.y >= 0 && prevPx.x < int(W) && prevPx.y < int(H)) {
        float4 prevND = lastSurface(uint2(prevPx));
        float prevDepth = prevND.w;
        float3 prevNorm = prevND.xyz;
        bool valid = (prevDepth > 0.0)
            && (abs(linDepth - prevDepth) / max(linDepth, 1e-3) < 0.08)
            && (dot(mat.normal, prevNorm) > 0.85);
        if (valid) {
            prev = gDiRes[prevBase + uint(prevPx.y) * W + uint(prevPx.x)];
            // Short history while anything moves (a moving object's shadow): 4 frames instead of 20.
            clampedM = min(prev.M, sceneInMotion() ? 4u : 20u);
        }
    }

    float Mc = float(curr.M);
    float Mp = float(clampedM);
    DiReservoir combined = emptyDiRes();
    if (curr.lightIdx != RES_INVALID && curr.W > 0.0) {
        float mc = Mc / max(Mc + Mp, 1.0);
        updateDiRes(combined, curr.lightIdx, curr.samplePos, curr.radiance, curr.flags, curr.targetPdf,
                    mc * curr.targetPdf * curr.W, rng);
    }
    if (clampedM > 0u && prev.lightIdx != RES_INVALID && prev.W > 0.0) {
        float pHat = evalDiTarget(prev, pos, mat, wo, inst);
        float denom = Mp * prev.targetPdf + Mc * pHat;
        float mp = denom > 0.0 ? Mp * prev.targetPdf / denom : 0.0;
        updateDiRes(combined, prev.lightIdx, prev.samplePos, prev.radiance, prev.flags, pHat, mp * pHat * prev.W, rng);
    }
    combined.M = curr.M + clampedM;

    if (combined.targetPdf > 1e-20) {
        float3 dir;
        float dist;
        combined.W = diCapW(combined.weightSum / combined.targetPdf, diGeom(combined, pos, dir, dist));
    } else {
        combined.W = 0.0;
    }

    gDiRes[idx] = combined;
}

// --- Stage 2C: Spatial Reuse + Demodulated Direct Diffuse / Specular Output ---
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirDiSpatial(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint curBase = diCurBase(W, H);

    if (gOutDepth[px] >= 0.9999) return;

    uint rng = initRng(px, gCam.frameParams.z, 0xCAFEBABEu);
    float3 pos, wo;
    float linDepth;
    EvalMaterial mat = gbufMaterial(px, pos, wo, linDepth);
    uint inst = gbufInstance(px);

    DiReservoir center = gDiRes[curBase + px.y * W + px.x];
    bool centerValid = center.lightIdx != RES_INVALID && center.W > 0.0;

    // Neighbours that pass the geometry test
    static const uint SPATIAL_TAPS = 4u;
    static const float RADIUS = 14.0;
    uint2 nbPx[SPATIAL_TAPS];
    uint k = 0u;
    float T = float(center.M);
    for (uint s = 0u; s < SPATIAL_TAPS; ++s) {
        float2 u = rand02(rng);
        float ang = TWO_PI * u.x;
        float rad = RADIUS * sqrt(u.y);
        int2 nPx = int2(px) + int2(round(cos(ang) * rad), round(sin(ang) * rad));
        if (nPx.x < 0 || nPx.y < 0 || nPx.x >= int(W) || nPx.y >= int(H) || all(nPx == int2(px))) continue;

        float nDepth = gGbufMotion[uint2(nPx)].z;
        float3 nNorm = normalize(gOutNormal[uint2(nPx)].xyz);
        if (abs(linDepth - nDepth) / max(linDepth, 1e-3) > 0.06 || dot(mat.normal, nNorm) < 0.90) continue;
        uint nM = min(gDiRes[curBase + uint(nPx.y) * W + uint(nPx.x)].M, 20u);
        if (nM == 0u) continue;
        nbPx[k] = uint2(nPx);
        T += float(nM);
        k++;
    }

    // Pairwise MIS (Bitterli 2022, with confidence weights): the canonical (this pixel's) sample and each
    // neighbour i form a pair with weights a = M_c / k and b = M_i, and the pair's share is (a + b) / T:
    //   m_i(y_i) = (a+b)/T * b p_i(y_i) / (a p_c(y_i) + b p_i(y_i))
    //   m_c(x_c) = sum_i (a+b)/T * a p_c(x_c) / (a p_c(x_c) + b p_i(x_c))   (1 with no neighbour)
    // p_i is neighbour i's own target (its surface, its material), so the weights sum to 1 for every sample.
    DiReservoir combined = emptyDiRes();
    bool fromNeighbor = false;
    float pcXc = centerValid ? center.targetPdf : 0.0;
    float mc = (k == 0u) ? 1.0 : 0.0;
    float a = float(center.M) / float(max(k, 1u));
    for (uint i = 0u; i < k; ++i) {
        DiReservoir nb = gDiRes[curBase + nbPx[i].y * W + nbPx[i].x];
        float b = float(min(nb.M, 20u));
        float share = (a + b) / max(T, 1.0);
        float3 nPos, nWo;
        float nDepth;
        EvalMaterial nMat = gbufMaterial(nbPx[i], nPos, nWo, nDepth);
        if (centerValid) {
            float piXc = evalDiTarget(center, nPos, nMat, nWo, gbufInstance(nbPx[i]));
            float d = a * pcXc + b * piXc;
            mc += d > 0.0 ? share * a * pcXc / d : 0.0;
        }
        if (nb.lightIdx != RES_INVALID && nb.W > 0.0) {
            float pcYi = evalDiTarget(nb, pos, mat, wo, inst);
            float piYi = nb.targetPdf;
            float d = a * pcYi + b * piYi;
            float mi = d > 0.0 ? share * b * piYi / d : 0.0;
            if (updateDiRes(combined, nb.lightIdx, nb.samplePos, nb.radiance, nb.flags, pcYi, mi * pcYi * nb.W, rng)) {
                fromNeighbor = true;
            }
        }
    }
    if (centerValid) {
        // the canonical sample streams last; it keeps the reservoir unless a neighbour wins the draw
        if (updateDiRes(combined, center.lightIdx, center.samplePos, center.radiance, center.flags, pcXc,
                        mc * pcXc * center.W, rng)) {
            fromNeighbor = false;
        }
    }

    float3 diffIrrad = float3(0.0);
    float3 specRad = float3(0.0);

    if (combined.targetPdf > 1e-20) {
        float3 dir;
        float dist;
        float geom = diGeom(combined, pos, dir, dist);
        float Wfinal = diCapW(combined.weightSum / combined.targetPdf, geom) * geom;

        bool vis = true;
        if (fromNeighbor && (combined.flags & 4u) == 0u) {
            float3 orig = offsetRay(pos, mat.normal);
            float tMax = (dist > 1e10) ? 1e20 : max(dist - 2e-3, 1e-4);
            vis = diVisible(combined, orig, dir, tMax);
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
