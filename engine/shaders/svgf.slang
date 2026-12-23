// Pass 4: Demodulated Diffuse & Specular SVGF (Spatiotemporal Variance-Guided Filtering)
// Stage 4A: Temporal reprojection + disocclusion rejection + luminance moments & variance
// Stage 4B: Multi-pass À-Trous edge-stopping wavelet filter (normals + depth + variance-guided luma)
#include "common.slang"

struct SvgfPush {
    uint stepSize;
    uint pingPong;   // 0: ScratchA -> ScratchB, 1: ScratchB -> ScratchA
    uint isSpecular; // 0: diffuse, 1: specular
    uint passIdx;
};
[[vk::push_constant]] ConstantBuffer<SvgfPush> gPush;

// The history: gDiffuseHist (rgb, a = the brightness's mean), gSpecularHist (rgb, a = the frames it holds) and
// gGbufPrevNormDepth (keepSurface). A pixel reads it wherever its surface was, so the temporal pass writes none of it: what a
// pixel is to keep waits in gGbufExtra, which the lighting passes are done with and the next G-buffer writes whole, and the
// first À-Trous pass, each pixel its own, puts it in the history.
[[vk::binding(69, 0)]] [[vk::image_format("rgba32ui")]] RWTexture2D<uint4> gGbufExtra;

uint halves(float a, float b) {
    return f32tof16(min(a, 65000.0)) | (f32tof16(min(b, 65000.0)) << 16u);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csSvgfTemporal(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    float depth = gOutDepth[px];
    float4 diffNow = gDiffuseRaw[px];
    float4 specNow = gSpecularRaw[px];

    if (depth >= 0.9999) {
        gSvgfScratchA[px] = diffNow;
        return;
    }

    float3 N = normalize(gOutNormal[px].xyz);
    float roughness = gOutNormal[px].w;
    float4 mot = gGbufMotion[px];
    float linDepth = mot.z;
    uint frameIdx = gCam.frameParams.z;
    float3 worldPos = gGbufPosObj[px].xyz;

    // This surface's own motion (dragged / rotated object), beyond the camera's. Its history is only trusted
    // where the reprojection is near exact, and is kept short: lighting slides over a moving face.
    bool objMoving = objectMotionPixels(worldPos, mot.xy, W, H) > 0.25;
    bool sceneMoving = sceneInMotion();

    // 3x3 neighbourhood of the raw 1-spp signal (surface pixels only): firefly clamp + history clamp box.
    float3 dSum = float3(0.0), sSum = float3(0.0);
    float3 dSum2 = float3(0.0);
    float3 sMin = specNow.rgb, sMax = specNow.rgb;
    float dNbLum = 0.0, sNbLum = 0.0, lSum = 0.0, lSum2 = 0.0;
    float nCount = 0.0, nbCount = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(int2(px) + int2(dx, dy), int2(0), int2(int(W) - 1, int(H) - 1));
            if (gOutDepth[uint2(q)] >= 0.9999) continue;
            float3 dv = gDiffuseRaw[uint2(q)].rgb;
            float3 sv = gSpecularRaw[uint2(q)].rgb;
            dSum += dv;
            dSum2 += dv * dv;
            sSum += sv;
            sMin = min(sMin, sv);
            sMax = max(sMax, sv);
            float dl = luma(dv);
            lSum += dl;
            lSum2 += dl * dl;
            nCount += 1.0;
            if (dx != 0 || dy != 0) {
                dNbLum += dl;
                sNbLum += luma(sv);
                nbCount += 1.0;
            }
        }
    }
    float invN = 1.0 / max(nCount, 1.0);
    float invNb = 1.0 / max(nbCount, 1.0);
    // Spikes over 4x (diffuse) / 2.5x (specular) their neighbours' mean are 1-spp fireflies, in BOTH branches:
    // a disoccluded (history-rejected) pixel must not hand a raw spike to the À-Trous filter either.
    float3 diffClean = clampFireflyLuma(diffNow.rgb, dNbLum * invNb, 4.0, 0.5);
    float3 specClean = clampFireflyLuma(specNow.rgb, sNbLum * invNb, 2.5, 1.0);
    float lum = luma(diffClean);

    float2 prevUv = (float2(px) + 0.5) / float2(W, H) + mot.xy;
    int2 prevPx = int2(floor(prevUv * float2(W, H)));

    bool valid = false;
    float prevSpread = 0.0;
    if (frameIdx > 0u && prevPx.x >= 0 && prevPx.y >= 0 && prevPx.x < int(W) && prevPx.y < int(H)) {
        float4 prevND = lastSurface(uint2(prevPx), prevSpread);
        if (prevND.w > 0.0) {
            float depthDiff = abs(linDepth - prevND.w) / max(linDepth, 1e-3);
            float normDot = dot(N, prevND.xyz);
            // A moving surface's reprojection must be near exact (its normal turns as it rotates).
            valid = objMoving ? ((depthDiff < 0.03) && (normDot > 0.97)) : ((depthDiff < 0.06) && (normDot > 0.88));
        }
    }

    float4 outDiff;
    float4 outSpec;
    float4 outMoments;

    if (valid) {
        float4 prevDiff = gDiffuseHist[uint2(prevPx)];
        float4 prevSpec = gSpecularHist[uint2(prevPx)];
        float prevMean = prevDiff.a;

        bool isStill = (abs(mot.x) < 1e-5 && abs(mot.y) < 1e-5) && !objMoving;
        // Short history while anything moves: a moving object's face (5 frames), and static surfaces receiving
        // its moving shadow / bounce light (10 frames); a still scene keeps the long 32-frame history.
        float histCap = objMoving ? 5.0 : (sceneMoving ? 10.0 : 32.0);
        float histLen = min(prevSpec.a + 1.0, histCap);
        float alpha = max(1.0 / histLen, 0.06);
        float alphaSpec = isStill && !sceneMoving
            ? max(1.0 / histLen, 0.04)
            : max(1.0 / min(histLen, 16.0), lerp(0.18, 0.10, roughness));

        // History clamp while moving: old radiance outside this frame's neighbourhood (mean +- 2.5 sigma for the
        // noisy diffuse, min / max box for specular) is stale (highlights dragged across a face) and is cut.
        float3 prevDiffUse = prevDiff.rgb;
        float3 prevSpecUse = prevSpec.rgb;
        if (!isStill || sceneMoving) {
            float3 dMean = dSum * invN;
            float3 dSigma = sqrt(max(dSum2 * invN - dMean * dMean, float3(0.0)));
            prevDiffUse = clamp(prevDiff.rgb, max(dMean - dSigma * 2.5, float3(0.0)), dMean + dSigma * 2.5 + 0.02);
            prevSpecUse = clamp(prevSpec.rgb, sMin * 0.85, sMax * 1.15);
        }

        outDiff = float4(lerp(prevDiffUse, diffClean, alpha), 1.0);
        outSpec = float4(lerp(prevSpecUse, min(specClean, max(sSum * invN * 2.5, float3(1.0))), alphaSpec), 1.0);

        float m1 = lerp(prevMean, lum, alpha);
        float m2 = lerp(prevMean * prevMean + prevSpread * prevSpread, lum * lum, alpha);
        float var = max(0.0, m2 - m1 * m1);
        outMoments = float4(m1, m2, histLen, var);
    } else {
        // No history: variance from the 3x3 neighbourhood (SVGF's spatial estimate) instead of a flat 1.0,
        // so the À-Trous edge stop stays meaningful and does not smear the whole region.
        float m1 = lSum * invN;
        float m2 = lSum2 * invN;
        outDiff = float4(diffClean, 1.0);
        outSpec = float4(specClean, 1.0);
        outMoments = float4(lum, lum * lum, 1.0, max(m2 - m1 * m1, 0.0) + 0.05);
    }

    gSvgfScratchA[px] = float4(outDiff.rgb, outMoments.w);
    // (outMoments: mean, mean square, frames held, variance for the filter)
    float spread = sqrt(max(outMoments.y - outMoments.x * outMoments.x, 0.0));
    gGbufExtra[px] = uint4(halves(outSpec.r, outSpec.g), halves(outSpec.b, outMoments.z), asuint(outMoments.x), asuint(spread));
}

// What the temporal pass left at this pixel, into the history (diffuse = the first À-Trous pass's, for faster convergence).
void keepHistory(uint2 px, float3 diffuse) {
    uint4 k = gGbufExtra[px];
    gDiffuseHist[px] = float4(diffuse, asfloat(k.z));
    gSpecularHist[px] = float4(f16tof32(k.x & 0xFFFFu), f16tof32(k.x >> 16u), f16tof32(k.y & 0xFFFFu), f16tof32(k.y >> 16u));
    keepSurface(px, normalize(gOutNormal[px].xyz), gGbufMotion[px].z, asfloat(k.w));
}

// Specular's spatial filter (§ 4 item 3: it had the temporal EMA only, so rough / glossy reflections stayed noisy
// without DLSS). Two À-Trous passes over images free at this point of the frame: pass 0 gSpecularHist ->
// gSpecularRaw (step 1, its 3x3 luma variance into .a), pass 1 gSpecularRaw -> gSvgfScratchA (step 2; the diffuse
// passes are done with A, composite reads diffuse from B). The temporal history itself is never overwritten. Edge
// stops: normal, depth, roughness and the variance-scaled luma; the blur fades out below roughness 0.05 (a mirror
// stays sharp, as before) and in full above 0.25.
void svgfSpecularAtrous(uint2 px, uint W, uint H) {
    uint pass = gPush.passIdx;
    float4 c = (pass == 0u) ? gSpecularHist[px] : gSpecularRaw[px];
    float depth = gOutDepth[px];
    float rough = gOutNormal[px].w;
    float blur = saturate((rough - 0.05) / 0.2);
    if (depth >= 0.9999 || blur <= 0.0 || luma(c.rgb) < 1e-5) {
        if (pass == 0u) gSpecularRaw[px] = float4(c.rgb, 0.0);
        else gSvgfScratchA[px] = float4(c.rgb, 0.0);
        return;
    }
    float3 cNorm = normalize(gOutNormal[px].xyz);
    float cDepth = gGbufMotion[px].z;
    float cLum = luma(c.rgb);
    uint step = (pass == 0u) ? 1u : 2u;

    float var = c.a;
    if (pass == 0u) {
        float s1 = 0.0, s2 = 0.0, n = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                int2 q = clamp(int2(px) + int2(dx, dy), int2(0), int2(int(W) - 1, int(H) - 1));
                float l = luma(gSpecularHist[uint2(q)].rgb);
                s1 += l;
                s2 += l * l;
                n += 1.0;
            }
        }
        var = max(s2 / n - (s1 / n) * (s1 / n), 0.0);
    }
    float phiL = 4.0 * sqrt(max(var, 1e-6)) + 1e-3;
    float phiZ = max(0.03 * cDepth, 1e-3);

    static const float kK[3] = { 1.0, 2.0 / 3.0, 1.0 / 6.0 };
    float3 sumCol = c.rgb;
    float sumW = 1.0;
    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 q = int2(px) + int2(dx, dy) * int(step);
            if (q.x < 0 || q.y < 0 || q.x >= int(W) || q.y >= int(H)) continue;
            if (gOutDepth[uint2(q)] >= 0.9999) continue;
            float3 qCol = (pass == 0u) ? gSpecularHist[uint2(q)].rgb : gSpecularRaw[uint2(q)].rgb;
            float4 qNR = gOutNormal[uint2(q)];
            // reflections turn with the normal faster than irradiance does: a tighter normal stop than diffuse's 64
            float wN = pow(max(0.0, dot(cNorm, normalize(qNR.xyz))), 128.0);
            float wZ = exp(-abs(cDepth - gGbufMotion[uint2(q)].z) / (phiZ * float(step)));
            float wR = exp(-abs(rough - qNR.w) * 20.0);
            float wL = exp(-abs(cLum - luma(qCol)) / phiL);
            float w = kK[abs(dx)] * kK[abs(dy)] * wN * wZ * wR * wL;
            sumCol += qCol * w;
            sumW += w;
        }
    }
    float3 outCol = lerp(c.rgb, sumCol / max(sumW, 1e-6), blur);
    if (pass == 0u) gSpecularRaw[px] = float4(outCol, var);
    else gSvgfScratchA[px] = float4(outCol, var);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csSvgfAtrous(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;
    if (gPush.isSpecular != 0u) {
        svgfSpecularAtrous(tid.xy, W, H);
        return;
    }

    uint2 px = tid.xy;
    float depth = gOutDepth[px];
    uint pp = gPush.pingPong;

    float4 centerVal = (pp == 0u) ? gSvgfScratchA[px] : gSvgfScratchB[px];
    if (depth >= 0.9999) {
        if (pp == 0u) gSvgfScratchB[px] = centerVal;
        else gSvgfScratchA[px] = centerVal;
        if (gPush.passIdx == 0u) {
            gSpecularHist[px] = gSpecularRaw[px];  // (the specular filter's variance reads it beside an edge)
            gGbufPrevNormDepth[px] = float4(0.0, 0.0, 0.0, 0.0);
        }
        return;
    }

    float3 cCol = centerVal.rgb;
    float cVar = max(centerVal.a, 1e-5);
    float cLum = luma(cCol);
    float3 cNorm = normalize(gOutNormal[px].xyz);
    float cDepth = gGbufMotion[px].z;
    uint step = max(gPush.stepSize, 1u);

    // 3x3 Gaussian-filtered variance estimate for stability
    float varBlur = cVar * 0.25;
    float varW = 0.25;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 q = clamp(int2(px) + int2(dx, dy), int2(0), int2(int(W) - 1, int(H) - 1));
            float w = (dx == 0 || dy == 0) ? 0.125 : 0.0625;
            float4 v = (pp == 0u) ? gSvgfScratchA[uint2(q)] : gSvgfScratchB[uint2(q)];
            varBlur += max(v.a, 0.0) * w;
            varW += w;
        }
    }
    float stdDev = sqrt(max(varBlur / varW, 1e-6));

    static const float kKernel[3] = { 1.0, 2.0 / 3.0, 1.0 / 6.0 };
    float3 sumCol = cCol;
    float sumVar = cVar;
    float sumW = 1.0;

    float phiL = 4.0 * stdDev + 1e-3;
    float phiZ = max(0.03 * cDepth, 1e-3);

    for (int dy = -2; dy <= 2; ++dy) {
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 q = int2(px) + int2(dx, dy) * int(step);
            if (q.x < 0 || q.y < 0 || q.x >= int(W) || q.y >= int(H)) continue;
            if (gOutDepth[uint2(q)] >= 0.9999) continue;

            float4 qVal = (pp == 0u) ? gSvgfScratchA[uint2(q)] : gSvgfScratchB[uint2(q)];
            float3 qNorm = normalize(gOutNormal[uint2(q)].xyz);
            float qDepth = gGbufMotion[uint2(q)].z;

            float wN = pow(max(0.0, dot(cNorm, qNorm)), 64.0);
            float wZ = exp(-abs(cDepth - qDepth) / (phiZ * float(step)));
            float wL = exp(-abs(cLum - luma(qVal.rgb)) / phiL);
            float kw = kKernel[abs(dx)] * kKernel[abs(dy)];
            float w = kw * wN * wZ * wL;

            sumCol += qVal.rgb * w;
            sumVar += qVal.a * w * w;
            sumW += w;
        }
    }

    float3 outCol = sumCol / max(sumW, 1e-6);
    float outVar = sumVar / max(sumW * sumW, 1e-6);
    float4 result = float4(outCol, outVar);

    if (pp == 0u) {
        gSvgfScratchB[px] = result;
    } else {
        gSvgfScratchA[px] = result;
    }
    if (gPush.passIdx == 0u) keepHistory(px, outCol);
}
