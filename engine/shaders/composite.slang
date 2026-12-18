// Pass 5: Re-modulate denoised Diffuse + Specular + Emission -> Linear Rec.709 RGBA32F output, then the viewport's
// temporal anti-aliasing resolve (the G-buffer's primary rays are jittered on a Halton (2, 3) sequence, gbuffer.slang)
#include "common.slang"

struct CompPush {
    uint useScratchB; // 0 = read gSvgfScratchA, 1 = read gSvgfScratchB, 2 = raw gDiffuseRaw (SVGF off)
    uint useSpecHist; // 2 = the specular À-Trous result (gSvgfScratchA), 1 = gSpecularHist, 0 = raw gSpecularRaw
    uint taa;         // bit 0: resolve on; bit 1: read history B (write A), else read A (write B); bit 2: history valid
    uint pad1;
};
[[vk::push_constant]] ConstantBuffer<CompPush> gComp;

// The resolve's two history images, ping-ponged by frame (renderer.rs VP_TAA_BIND_A / _B): this frame reads the one
// the last frame wrote, so no thread reads a pixel another thread of this dispatch is writing.
[[vk::binding(67, 0)]] RWTexture2D<float4> gTaaHistA;
[[vk::binding(68, 0)]] RWTexture2D<float4> gTaaHistB;

float3 compositeAt(uint2 px) {
    float3 albedo = gOutAlbedo[px].rgb;
    float3 emission = gAccum[px].rgb;
    float3 diffIrrad = (gComp.useScratchB == 2u) ? gDiffuseRaw[px].rgb
                     : (gComp.useScratchB == 1u) ? gSvgfScratchB[px].rgb
                                                 : gSvgfScratchA[px].rgb;
    float3 specRad = (gComp.useSpecHist == 2u) ? gSvgfScratchA[px].rgb
                   : (gComp.useSpecHist == 1u) ? gSpecularHist[px].rgb
                                               : gSpecularRaw[px].rgb;
    float3 safeAlb = max(albedo, float3(0.02));
    float3 c = max(diffIrrad * safeAlb + specRad + emission, float3(0.0));
    return all(isfinite(c)) ? c : float3(0.0);
}

float4 colorAt(uint2 px) {
    return gOutDepth[px] >= 0.9999 ? gDiffuseRaw[px] : float4(compositeAt(px), 1.0);
}

float4 taaHistory(int2 p, bool readB) {
    return readB ? gTaaHistB[uint2(p)] : gTaaHistA[uint2(p)];
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csComposite(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    float4 cur = colorAt(px);
    if ((gComp.taa & 1u) == 0u) {
        gOutColor[px] = cur;
        return;
    }
    bool readB = (gComp.taa & 2u) != 0u;
    float4 outC = cur;
    if ((gComp.taa & 4u) != 0u) {
        // where this pixel's surface was last frame (the sky has no motion: it stays put)
        float2 mot = gOutDepth[px] >= 0.9999 ? float2(0.0) : gGbufMotion[px].xy;
        float2 prevUv = (float2(px) + 0.5) / float2(W, H) + mot;
        int2 prevPx = int2(floor(prevUv * float2(W, H)));
        if (all(prevPx >= int2(0)) && prevPx.x < int(W) && prevPx.y < int(H)) {
            // Karis' neighbourhood clamp (UE4 TAA): history outside this frame's 3x3 colour box is stale
            // (disocclusion, a moving shadow) and is cut to it, so ghosts can't stay
            float4 lo = cur, hi = cur;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    int2 q = clamp(int2(px) + int2(dx, dy), int2(0), int2(int(W) - 1, int(H) - 1));
                    float4 v = colorAt(uint2(q));
                    lo = min(lo, v);
                    hi = max(hi, v);
                }
            }
            float4 hist = clamp(taaHistory(prevPx, readB), lo, hi);
            // 1/8 of the new jittered sample a frame (~16 frames of subpixel coverage); more while things move
            float alpha = length(mot * float2(W, H)) > 0.5 ? 0.25 : 0.125;
            outC = lerp(hist, cur, alpha);
        }
    }
    if (!all(isfinite(outC))) outC = cur;
    if (readB) gTaaHistA[px] = outC;
    else gTaaHistB[px] = outC;
    gOutColor[px] = outC;
}
