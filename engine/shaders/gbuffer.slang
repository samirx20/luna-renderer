// Pass 1: Primary Visibility & G-Buffer + Motion Vectors
#include "common.slang"
#include "bsdf.slang"
#include "lights.slang"

[shader("compute")]
[numthreads(8, 8, 1)]
void csGBuffer(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint frameIdx = gCam.frameParams.z;
    uint rng = initRng(px, frameIdx, 0x13579BDFu);

    // Subtle subpixel jitter for temporal AA / SVGF
    float2 jitter = float2(0.5, 0.5);
    float3 origin, dir;
    generateCameraRay(px, jitter, rng, origin, dir);

    HitSurface hit;
    bool gotHit = traceClosest(origin, dir, 1e-4, cameraClipTMax(dir), hit);  // Phase 1A: camera clip range

    if (!gotHit) {
        bool domeVis = gCam.domeParams.y > 0.5;
        float3 sky = domeVis ? evalDome(dir) : float3(0.0);
        gOutDepth[px] = 1.0;
        gOutAlbedo[px] = float4(0.0, 0.0, 0.0, 0.0);
        gOutNormal[px] = float4(0.0, 0.0, 0.0, 0.0);
        gGbufPosObj[px] = float4(0.0, 0.0, 0.0, asfloat(0xFFFFFFFFu));
        gGbufMotion[px] = float4(0.0, 0.0, 1e6, asfloat(0xFFFFFFFFu));
        gDiffuseRaw[px] = float4(sky, domeVis ? 1.0 : 0.0);
        gSpecularRaw[px] = float4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    EvalMaterial mat = evaluateMaterial(hit);
    float depth = computeWindowDepth(hit.pos);

    // Screen-space motion vector: prevUV - currUV
    float4 currClip = mul(gCam.viewProj, float4(hit.pos, 1.0));
    float4 prevClip = mul(gCam.prevViewProj, float4(hit.prevPos, 1.0));
    float2 currUv = (currClip.xy / max(abs(currClip.w), 1e-6)) * 0.5 + 0.5;
    float2 prevUv = (prevClip.xy / max(abs(prevClip.w), 1e-6)) * 0.5 + 0.5;
    float2 motion = prevUv - currUv;

    gOutDepth[px] = depth;
    gOutAlbedo[px] = float4(mat.baseColor, mat.metallic);
    gOutNormal[px] = float4(mat.normal, mat.roughness);
    gGbufPosObj[px] = float4(hit.pos, asfloat(hit.objectId));
    // Store motion.xy, linear hit.t, and packed materialIdx + instanceIdx
    gGbufMotion[px] = float4(motion.x, motion.y, hit.t, float(hit.materialIdx));
    // Pack emission temporarily into gAccum for composite pass (in interactive mode gAccum is free!)
    gAccum[px] = float4(mat.emission, mat.transmission);
}
