// Pass 1: Primary Visibility & G-Buffer + Motion Vectors
#include "common.slang"
#include "bsdf.slang"
#include "lights.slang"
#include "gbuf_material.slang"

// The radical inverse of i in `base` (Halton's sequence): low-discrepancy points in [0, 1)
float haltonRadical(uint i, uint base) {
    float f = 1.0, r = 0.0;
    while (i > 0u) {
        f /= float(base);
        r += f * float(i % base);
        i /= base;
    }
    return r;
}

float2 haltonJitter(uint i) {
    return float2(haltonRadical(i, 2u), haltonRadical(i, 3u));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csGBuffer(uint3 tid : SV_DispatchThreadID) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    if (tid.x >= W || tid.y >= H) return;

    uint2 px = tid.xy;
    uint frameIdx = gCam.frameParams.z;
    uint rng = initRng(px, frameIdx, 0x13579BDFu);

    // Subpixel jitter for the viewport's temporal AA (composite.slang resolves it): Halton (2, 3) over 16 frames,
    // starting over with the history (frameIdx 0, the pixel centre, after a reset)
    float2 jitter = frameIdx == 0u ? float2(0.5, 0.5) : haltonJitter((frameIdx - 1u) % 16u + 1u);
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
        gGbufExtra[px] = uint4(0u, 0u, 0u, 0u);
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
    // .w: the instance (gbuf_material.slang gbufInstance: its material, and light linking in ReSTIR DI)
    gGbufPosObj[px] = float4(hit.pos, asfloat(hit.instanceIdx));
    // Store motion.xy, linear hit.t, and packed materialIdx + instanceIdx
    gGbufMotion[px] = float4(motion.x, motion.y, hit.t, float(hit.materialIdx));
    // the rest of the material the viewport's lighting passes shade with (gbuf_material.slang)
    gGbufExtra[px] = gbufPackExtra(mat);
    // Pack emission temporarily into gAccum for composite pass (in interactive mode gAccum is free!)
    gAccum[px] = float4(mat.emission, mat.transmission);
}
