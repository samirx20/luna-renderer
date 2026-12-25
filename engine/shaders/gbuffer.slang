// Pass 1: Primary Visibility & G-Buffer + Motion Vectors
#include "common.slang"
#define RT_ENABLE_DECALS 1
#include "decals.slang"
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
    float tNear;
    float tFar = cameraClip(origin, dir, tNear);  // Phase 1A: camera clip range
    bool gotHit = tFar > tNear && traceClosest(origin, dir, max(tNear, 1e-4), tFar, hit);

    // A film (bsdf.slang MAT_FILM) tints what is behind it and adds its light; Blender's Ray Portal BSDF shows what its
    // other end sees, tinted (wavefront.slang wfShadeOne). The pixel's depth and motion are those of what a film covers,
    // and a portal's own.
    float3 through = float3(1.0);
    float3 glow = float3(0.0);
    HitSurface front = hit;
    bool portal = false;
    EvalMaterial mat;
    [loop]
    for (uint ends = 0u; gotHit; ++ends) {
        mat = evaluateMaterial(hit);
        if (ends >= 8u) break;
        float3 from = origin, way = dir;
        if (mat.film) {
            glow += through * mat.emission;
            through *= mat.baseColor;
            from = offsetRay(hit.pos, -hit.geomNormal);
        } else {
#if RT_ENABLE_SVM && SVM_RARE
            if (gSvmPortal.w <= 0.0 || rand01(rng) >= gSvmPortal.w) break;
            through *= gSvmPortal.rgb;
            svmPortalRay(hit, dir, from, way);
            portal = true;
#else
            break;
#endif
        }
        origin = from;
        dir = way;
        gotHit = traceClosest(origin, dir, 0.0, 1e30, hit);
        if (gotHit && !portal) front = hit;
    }

    if (!gotHit) {
        bool domeVis = gCam.domeParams.y > 0.5;
        float3 sky = max((domeVis ? seenSky(dir) * through : float3(0.0)) + glow, float3(0.0));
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

    mat.baseColor *= through;
    mat.emission = mat.emission * through + glow;
    float depth = computeWindowDepth(front.pos);

    // Screen-space motion vector: prevUV - currUV
    float4 currClip = mul(gCam.viewProj, float4(front.pos, 1.0));
    float4 prevClip = mul(gCam.prevViewProj, float4(front.prevPos, 1.0));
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
