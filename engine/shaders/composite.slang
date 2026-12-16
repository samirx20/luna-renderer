// Pass 5: Re-modulate denoised Diffuse + Specular + Emission -> Linear Rec.709 RGBA32F output
#include "common.slang"

struct CompPush {
    uint useScratchB; // 0 = read gSvgfScratchA, 1 = read gSvgfScratchB, 2 = raw gDiffuseRaw (SVGF off)
    uint useSpecHist; // 1 = read gSpecularHist, 0 = raw gSpecularRaw
    uint pad0;
    uint pad1;
};
[[vk::push_constant]] ConstantBuffer<CompPush> gComp;

[shader("compute")]
[numthreads(8, 8, 1)]
void csComposite(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    float depth = gOutDepth[px];
    if (depth >= 0.9999) {
        float4 sky = gDiffuseRaw[px];
        gOutColor[px] = sky;
        return;
    }

    float3 albedo = gOutAlbedo[px].rgb;
    float3 emission = gAccum[px].rgb;
    float3 diffIrrad = (gComp.useScratchB == 2u) ? gDiffuseRaw[px].rgb
                     : (gComp.useScratchB == 1u) ? gSvgfScratchB[px].rgb
                                                 : gSvgfScratchA[px].rgb;
    float3 specRad = (gComp.useSpecHist != 0u) ? gSpecularHist[px].rgb : gSpecularRaw[px].rgb;

    float3 safeAlb = max(albedo, float3(0.02));
    float3 finalLinear = max(diffIrrad * safeAlb + specRad + emission, float3(0.0));
    if (!all(isfinite(finalLinear))) finalLinear = float3(0.0);

    gOutColor[px] = float4(finalLinear, 1.0);
}
