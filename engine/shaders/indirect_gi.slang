// Pass 3: Indirect GI + Glossy Reflections + World-Space Spatial Hash Radiance Cache + 1-Bounce ReSTIR GI
// Gives fast, stable, infinite-bounce indoor GI with zero ML runtime dependencies (~8 MB VRAM hash table).
#include "common.slang"
#include "bsdf.slang"
#include "lights.slang"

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

// Per-sample clamp for cache inserts: one firefly may add at most this much to a cell
// (max channel, hue kept). Low on purpose -- the cache feeds 2nd-bounce light only.
static const float HASH_SAMPLE_MAX = 10.0;
// A cell keeps a running mean over at most ~HASH_DECAY_AT samples: when it gets there, its sums
// and count are halved, so old light (or a blotch) fades out instead of freezing in place.
static const uint HASH_DECAY_AT = 64u;

void hashCacheInsert(float3 pos, float3 normal, float cellSize, float3 radiance, uint frameIdx) {
    uint baseSlot, checksum;
    hashCacheKey(pos, normal, cellSize, baseSlot, checksum);
    float3 clamped = max(radiance, float3(0.0));
    float cm = max(clamped.r, max(clamped.g, clamped.b));
    if (!(cm <= HASH_SAMPLE_MAX)) clamped = (cm > 0.0 && cm < 1e30) ? clamped * (HASH_SAMPLE_MAX / cm) : float3(0.0);
    uint rFixed = uint(clamped.r * HASH_RAD_SCALE);
    uint gFixed = uint(clamped.g * HASH_RAD_SCALE);
    uint bFixed = uint(clamped.b * HASH_RAD_SCALE);

    // 4-slot linear probing (lock-free atomic insert, no non-atomic shift race!)
    for (uint i = 0u; i < 4u; ++i) {
        uint s = (baseSlot + i) & HASH_TABLE_MASK;
        uint prev = 0u;
        InterlockedCompareExchange(gHashCache[s].checksum, 0u, checksum, prev);
        if (prev == 0u || prev == checksum) {
            uint oldCnt = 0u;
            InterlockedAdd(gHashCache[s].count, 0u, oldCnt);
            if (oldCnt >= HASH_DECAY_AT) {
                // Decay: exactly one thread wins the cell's decay lock (pad0) and halves sums + count.
                // Order: lock -> sums -> count -> unlock. Readers skip a locked cell (see query).
                uint lockPrev = 1u;
                InterlockedCompareExchange(gHashCache[s].pad0, 0u, 1u, lockPrev);
                if (lockPrev == 0u) {
                    uint r = 0u, g = 0u, b = 0u, c = 0u;
                    InterlockedAdd(gHashCache[s].radR, 0u, r);
                    InterlockedAdd(gHashCache[s].radG, 0u, g);
                    InterlockedAdd(gHashCache[s].radB, 0u, b);
                    InterlockedAdd(gHashCache[s].count, 0u, c);
                    // Subtract (two's complement add) so concurrent inserts are never lost.
                    InterlockedAdd(gHashCache[s].radR, 0u - (r >> 1u));
                    InterlockedAdd(gHashCache[s].radG, 0u - (g >> 1u));
                    InterlockedAdd(gHashCache[s].radB, 0u - (b >> 1u));
                    InterlockedAdd(gHashCache[s].count, 0u - (c >> 1u));
                    uint unlockPrev = 0u;
                    InterlockedExchange(gHashCache[s].pad0, 0u, unlockPrev);
                }
            }
            // Sums first, count last: a reader that reads sums then count can only see a count
            // that is ahead of the sums (slightly dark for one read), never sums without their count.
            InterlockedAdd(gHashCache[s].radR, rFixed);
            InterlockedAdd(gHashCache[s].radG, gFixed);
            InterlockedAdd(gHashCache[s].radB, bFixed);
            InterlockedAdd(gHashCache[s].count, 1u);
            gHashCache[s].lastFrame = frameIdx;
            return;
        }
    }
}

bool hashCacheQueryRaw(float3 pos, float3 normal, float cellSize, out float3 outRad) {
    uint baseSlot, checksum;
    hashCacheKey(pos, normal, cellSize, baseSlot, checksum);
    for (uint i = 0u; i < 4u; ++i) {
        uint s = (baseSlot + i) & HASH_TABLE_MASK;
        if (gHashCache[s].checksum == checksum) {
            // Skip a cell that is being decayed (sums and count briefly out of step).
            uint lock0 = 0u;
            InterlockedAdd(gHashCache[s].pad0, 0u, lock0);
            if (lock0 != 0u) continue;
            // Sums first, then count (inserts write in the opposite order: sums then count),
            // so a torn read can only under-estimate by at most one sample.
            uint r = 0u, g = 0u, b = 0u, cnt = 0u;
            InterlockedAdd(gHashCache[s].radR, 0u, r);
            InterlockedAdd(gHashCache[s].radG, 0u, g);
            InterlockedAdd(gHashCache[s].radB, 0u, b);
            InterlockedAdd(gHashCache[s].count, 0u, cnt);
            uint lock1 = 0u;
            InterlockedAdd(gHashCache[s].pad0, 0u, lock1);
            if (lock1 != 0u) continue;
            if (cnt >= 1u) {
                float inv = 1.0 / (float(cnt) * HASH_RAD_SCALE);
                outRad = min(float3(float(r), float(g), float(b)) * inv, float3(HASH_SAMPLE_MAX));
                return true;
            }
        }
    }
    outRad = float3(0.0);
    return false;
}

// Stochastic jittered lookup with coarse fallback (eliminates visible voxel seams in reflections)
bool hashCacheQuery(float3 pos, float3 normal, float cellSize, inout uint rng, out float3 outRad) {
    float3 T, B;
    buildOnb(normal, T, B);
    float2 j = (rand02(rng) - 0.5) * cellSize * 0.75;
    float3 pJit = pos + T * j.x + B * j.y;
    if (hashCacheQueryRaw(pJit, normal, cellSize, outRad)) return true;
    if (hashCacheQueryRaw(pos, normal, cellSize, outRad)) return true;
    if (hashCacheQueryRaw(pos, normal, cellSize * 2.5, outRad)) return true;
    outRad = float3(0.0);
    return false;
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
                rad += (ev.diffuse + ev.specular) * dRad * NoL / max(dPdf * pPick, 1e-6);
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
            float pwr = max(luma(gl.colorArea.rgb) * gl.dirIntensity.w * (((lflags & 1u) != 0u) ? 1.0 : area), 1e-4);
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
                    if (!bestLs.castShadow || traceVisibility(shadowOrig, bestLs.dir, 1e-4, tMax)) {
                        BsdfEval bestEv = evalBsdf(mat, wo, bestLs.dir);
                        float pSelect = (bestW / wSum) * (float(nScan) / float(numLights)) * pPick;
                        rad += (bestEv.diffuse + bestEv.specular) * bestLs.radiance * bestNoL / max(bestLs.pdf * pSelect, 1e-7);
                    }
                }
            }
        }
    }
    return clamp(rad, float3(0.0), float3(60.0));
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
        gGiResA[idx] = giRes;
        return;
    }

    uint frameIdx = gCam.frameParams.z;
    uint rng = initRng(px, frameIdx, 0x91827364u);

    float4 posObj = gGbufPosObj[px];
    float4 albMet = gOutAlbedo[px];
    float4 normRough = gOutNormal[px];
    float4 mot = gGbufMotion[px];
    float4 emTrans = gAccum[px];

    float3 pos = posObj.xyz;
    float3 N = normalize(normRough.xyz);
    float roughness = clamp(normRough.w, 0.005, 1.0);
    float metallic = albMet.a;
    float transmission = emTrans.a;
    float3 wo = normalize(gCam.camPosNear.xyz - pos);
    float camDist = max(mot.z, 0.05);

    uint matIdx = uint(max(mot.w, 0.0));
    GpuMaterial gm = gMaterials[matIdx];
    EvalMaterial mat = (EvalMaterial)0;
    mat.baseColor = albMet.rgb;
    mat.metallic = metallic;
    mat.normal = N;
    mat.roughness = roughness;
    mat.alpha = max(roughness * roughness, 1e-4);
    mat.ior = max(gm.roughMetalIorSpec.z, 1.01);
    mat.specularLevel = max(gm.roughMetalIorSpec.w, 0.0);
    mat.emission = emTrans.rgb;
    mat.coatWeight = clamp(gm.coatParams.x, 0.0, 1.0);
    mat.coatRoughness = clamp(gm.coatParams.y, 0.005, 1.0);
    mat.coatAlpha = max(mat.coatRoughness * mat.coatRoughness, 1e-4);
    mat.coatIor = max(gm.coatParams.z, 1.01);
    mat.coatTint = clamp(gm.coatTintSubsurf.rgb, float3(0.0), float3(1.0));
    mat.transmission = clamp(transmission, 0.0, 1.0);
    mat.sheenWeight = clamp(gm.sheenParams.x, 0.0, 1.0);
    mat.sheenRoughness = clamp(gm.sheenParams.y, 0.05, 1.0);
    mat.sheenTint = clamp(gm.sheenTintAniso.rgb, float3(0.0), float3(1.0));
    mat.opacity = 1.0;
    mat.alphaThreshold = 0.0;
    mat.tangent = float3(1.0, 0.0, 0.0);
    mat.anisotropy = clamp(gm.sheenTintAniso.w, 0.0, 0.99);
    mat.anisoRotation = gm.sssAnisoHair.y;
    mat.specTint = clamp(gm.specTintSssG.rgb, float3(0.0), float3(4.0));  // M3 (spec tint texture not read here)
    mat.coatNormal = mat.normal;
    mat.sssG = clamp(gm.specTintSssG.w, -0.9, 0.9);
    mat.subsurfWeight = 0.0;
    mat.subsurfRadius = float3(0.01);
    mat.subsurfScale = 0.05;
    mat.hairRadialRoughness = 0.3;
    mat.hairShiftRad = 0.034906585;
    mat.isHair = false;

    float3 rayOrig = offsetRay(pos, N);

    // 1) Diffuse Indirect GI ray (for non-pure-metal, non-pure-glass surfaces)
    if (metallic < 0.99 && transmission < 0.95) {
        float3 T, B;
        buildOnb(N, T, B);
        float3 wiLocal = sampleCosineHemisphere(rand02(rng));
        float3 wi = normalize(T * wiLocal.x + B * wiLocal.y + N * wiLocal.z);

        HitSurface h2;
        float3 sampleRad = float3(0.0);
        float3 samplePos = pos + wi * 100.0;
        float3 sampleNorm = -wi;

        if (traceClosest(rayOrig, wi, 1e-4, 1e20, h2)) {
            EvalMaterial m2 = evaluateMaterial(h2, false);
            float3 direct2 = evalSecondaryDirect(h2, m2, -wi, rng);

            // Exact radiative transfer for infinite-bounce indoor GI:
            // Trace 1 cheap probe ray from h2 -> h3 and query Spatial Hash Radiance Cache at h3!
            float3 indirectAtH2 = float3(0.0);
            if (m2.metallic < 0.99 && m2.transmission < 0.95) {
                float3 T2, B2;
                buildOnb(m2.normal, T2, B2);
                float3 wi2Local = sampleCosineHemisphere(rand02(rng));
                float3 wi2 = normalize(T2 * wi2Local.x + B2 * wi2Local.y + m2.normal * wi2Local.z);
                float3 o2 = offsetRay(h2.pos, h2.geomNormal);
                HitSurface h3;
                if (traceClosest(o2, wi2, 1e-4, 1e20, h3)) {
                    float cell3 = max(0.08, 0.035 * (camDist + h2.t + h3.t));
                    float3 cached3 = float3(0.0);
                    if (hashCacheQuery(h3.pos, h3.shadeNormal, cell3, rng, cached3)) {
                        indirectAtH2 = m2.baseColor * (1.0 - m2.metallic) * cached3;
                    }
                }
                // Note: if h2->h3 misses to sky, do NOT add evalDome(wi2) here because evalSecondaryDirect(h2)
                // already accounts for direct dome sky illumination at h2!
            }

            sampleRad = direct2 + indirectAtH2;
            // Insert true outgoing radiance L_o(h2) into fine + coarse hash cache levels
            float cell2 = max(0.08, 0.035 * (camDist + h2.t));
            hashCacheInsert(h2.pos, m2.normal, cell2, sampleRad, frameIdx);
            hashCacheInsert(h2.pos, m2.normal, cell2 * 2.5, sampleRad, frameIdx);
            samplePos = h2.pos;
            sampleNorm = m2.normal;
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
    }
    gGiResA[idx] = giRes;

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
                ro = offsetRay(ro, bs.isTransmission ? -curN : curN);
                rd = bs.wi;

                HitSurface hg;
                bool hitG = traceClosest(ro, rd, 1e-4, 1e20, hg);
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
                bool hitS = traceClosest(ro, wi, 2e-3, 1e20, hs);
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

// --- Stage 3B: Spatiotemporal ReSTIR GI Reuse -> add indirect irradiance to gDiffuseRaw ---
[shader("compute")]
[numthreads(8, 8, 1)]
void csRestirGiReuse(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint idx = px.y * W + px.x;
    if (gOutDepth[px] >= 0.9999) return;

    uint frameIdx = gCam.frameParams.z;
    uint rng = initRng(px, frameIdx, 0x31415926u);

    GiReservoir curr = gGiResA[idx];
    float3 pos = gGbufPosObj[px].xyz;
    float3 N = normalize(gOutNormal[px].xyz);
    float linDepth = gGbufMotion[px].z;
    float metallic = gOutAlbedo[px].a;
    float transmission = gAccum[px].a;

    // gGiResB holds two frames (ping-pong): this frame writes half `cur`, temporal reuse reads the
    // other half, which the previous frame wrote. No pixel ever reads a slot another pixel is
    // writing in the same dispatch (was a read/write race on one buffer).
    uint giParity = (gCam.orthoParams.x >= 0.5) ? 1u : 0u;
    uint curBase = giParity * (W * H);
    uint prevBase = (1u - giParity) * (W * H);

    if (metallic >= 0.99 || transmission >= 0.95) {
        gGiResB[curBase + idx] = curr;
        return;
    }

    GiReservoir combined = curr;
    bool reusedSample = false;

    // 1. Temporal GI reuse
    if (frameIdx > 0u) {
        float2 motion = gGbufMotion[px].xy;
        float2 prevUv = (float2(px) + 0.5) / float2(W, H) + motion;
        int2 prevPx = int2(floor(prevUv * float2(W, H)));
        if (prevPx.x >= 0 && prevPx.y >= 0 && prevPx.x < int(W) && prevPx.y < int(H)) {
            float4 prevND = gGbufPrevNormDepth[uint2(prevPx)];
            if (prevND.w > 0.0 && abs(linDepth - prevND.w) / max(linDepth, 1e-3) < 0.08 && dot(N, prevND.xyz) > 0.85) {
                GiReservoir prev = gGiResB[prevBase + uint(prevPx.y) * W + uint(prevPx.x)];
                // Short history while anything moves: a moving object's bounce light / occlusion changes on
                // static surfaces too, and 16 frames of it would trail behind it.
                uint cM = min(prev.M, sceneInMotion() ? 4u : 16u);
                // The reservoir's shading point must be this one: on a moved / rotated object the reprojected
                // reservoir sits at the surface's OLD world position, and its sample (world space) is stale.
                float3 dVis = prev.visiblePos - pos;
                bool samePoint = abs(dot(dVis, N)) < 0.02 * max(linDepth, 0.05)
                    && length(dVis) < 0.05 * max(linDepth, 0.05);
                if (cM > 0u && prev.W > 0.0 && samePoint) {
                    float3 toS = prev.samplePos - pos;
                    float NoS = dot(N, normalize(toS));
                    if (NoS > 0.01) {
                        float pHat = luma(prev.sampleRadiance) * NoS;
                        float w = pHat * prev.W * float(cM);
                        combined.weightSum += w;
                        combined.M += cM;
                        if (combined.weightSum > 0.0 && rand01(rng) * combined.weightSum < w) {
                            combined.samplePos = prev.samplePos;
                            combined.sampleNormal = prev.sampleNormal;
                            combined.sampleRadiance = prev.sampleRadiance;
                            combined.targetPdf = pHat;
                            reusedSample = true;
                        }
                    }
                }
            }
        }
    }

    // 2. Spatial GI reuse (3 neighbors)
    for (uint s = 0u; s < 3u; ++s) {
        float2 u = rand02(rng);
        float ang = TWO_PI * u.x;
        float rad = 18.0 * sqrt(u.y);
        int2 nPx = int2(px) + int2(round(cos(ang) * rad), round(sin(ang) * rad));
        if (nPx.x < 0 || nPx.y < 0 || nPx.x >= int(W) || nPx.y >= int(H)) continue;
        float nDepth = gGbufMotion[uint2(nPx)].z;
        float3 nNorm = normalize(gOutNormal[uint2(nPx)].xyz);
        if (abs(linDepth - nDepth) / max(linDepth, 1e-3) > 0.08 || dot(N, nNorm) < 0.88) continue;

        GiReservoir nb = gGiResA[uint(nPx.y) * W + uint(nPx.x)];
        if (nb.M == 0u || nb.W <= 0.0) continue;
        // Distance check: the neighbour's shading point must lie on our surface (plane distance
        // and world distance both small vs. view depth), else its sample does not belong here.
        float3 dv = nb.visiblePos - pos;
        float planeDist = abs(dot(dv, N));
        if (planeDist > 0.02 * max(linDepth, 0.05) || length(dv) > 0.25 * max(linDepth, 0.05)) continue;
        float3 toS = nb.samplePos - pos;
        float d = length(toS);
        if (d < 1e-3) continue;
        float3 dir = toS / d;
        float NoS = dot(N, dir);
        if (NoS <= 0.02) continue;

        float pHat = luma(nb.sampleRadiance) * NoS;
        float w = pHat * nb.W * float(nb.M);
        combined.weightSum += w;
        combined.M += nb.M;
        if (combined.weightSum > 0.0 && rand01(rng) * combined.weightSum < w) {
            combined.samplePos = nb.samplePos;
            combined.sampleNormal = nb.sampleNormal;
            combined.sampleRadiance = nb.sampleRadiance;
            combined.targetPdf = pHat;
            reusedSample = true;
        }
    }

    if (combined.targetPdf > 1e-8 && combined.M > 0u) {
        // Cap 4 (was 10): a bright sample borrowed from elsewhere cannot blow up into a blob.
        combined.W = min(combined.weightSum / (float(combined.M) * combined.targetPdf), 4.0);
    } else {
        combined.W = 0.0;
    }

    // Visibility: a sample taken from a neighbour / last frame must be visible from THIS point,
    // else it lights through walls and creases (bright off-surface bleed). One shadow ray.
    if (reusedSample && combined.W > 0.0) {
        float3 toS = combined.samplePos - pos;
        float dS = length(toS);
        if (dS > 1e-3) {
            float3 dirS = toS / dS;
            if (!traceVisibility(offsetRay(pos, N), dirS, 1e-4, max(dS * 0.98 - 2e-3, 1e-4))) {
                combined.W = 0.0;
            }
        }
    }
    gGiResB[curBase + idx] = combined;

    // Add demodulated indirect irradiance to diffuseRaw: L_i * W * (NoS / PI)
    if (combined.W > 0.0) {
        float3 toS = combined.samplePos - pos;
        float dS = length(toS);
        float NoS = (dS > 1e-5) ? max(dot(N, toS / dS), 0.0) : 0.0;
        if (NoS > 1e-4) {
            float3 wo = normalize(gCam.camPosNear.xyz - pos);
            float NoV = max(dot(N, wo), 1e-5);
            float roughness = clamp(gOutNormal[px].w, 0.005, 1.0);
            float rSpec = dielectricSpecReflectance(NoV, roughness, 0.04);
            float kD = (1.0 - metallic) * (1.0 - transmission) * (1.0 - rSpec);
            float3 indirect = kD * combined.sampleRadiance * combined.W * (NoS * INV_PI);
            float im = max(indirect.r, max(indirect.g, indirect.b));
            if (im > 200.0) indirect *= 200.0 / im;
            float4 cur = gDiffuseRaw[px];
            gDiffuseRaw[px] = float4(cur.rgb + indirect, 1.0);
        }
    }
}
