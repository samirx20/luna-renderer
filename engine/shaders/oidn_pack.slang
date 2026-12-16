// Zero-Copy Vulkan <-> CUDA OIDN 2 plane packer / unpacker
#include "common.slang"

struct OidnPackPush {
    uint tileW;
    uint tileH;
    uint planeFloats;
    uint hasSpecFlag;
    uint tileX;
    uint tileY;
    uint innerMinXY;
    uint innerMaxXY;
};
[[vk::push_constant]] ConstantBuffer<OidnPackPush> gPush;

[shader("compute")]
[numthreads(8, 8, 1)]
void csOidnPack(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gPush.tileW || tid.y >= gPush.tileH) return;
    uint2 px = uint2(gPush.tileX + tid.x, gPush.tileY + tid.y);
    uint idx = tid.y * gPush.tileW + tid.x;
    uint o = idx * 3u;
    uint p = gPush.planeFloats;

    // Single-pass beauty OIDN:
    // - When DoF is active (aperture > 0), denoise full gOutColor (incl. out-of-focus bokeh emissives)
    //   so shallow-DoF bokeh circles are silky-smooth (matching Cycles OIDN).
    // - When pinhole (aperture == 0), strip sharp primary emission/sky before OIDN and add back untouched.
    bool dofActive = (gCam.camUpAspect.w > 1e-5) && (gCam.camForwardFocus.w > 1e-3);
    float3 beauty = dofActive
        ? max(gOutColor[px].rgb, float3(0.0))
        : max(gAccum[px].rgb + gGbufPosObj[px].rgb, float3(0.0));
    float3 alb = max(gOutAlbedo[px].rgb, float3(0.0));
    float3 norm = gOutNormal[px].rgb;

    gOidnShared[0u * p + o + 0u] = beauty.x;
    gOidnShared[0u * p + o + 1u] = beauty.y;
    gOidnShared[0u * p + o + 2u] = beauty.z;

    gOidnShared[2u * p + o + 0u] = alb.x;
    gOidnShared[2u * p + o + 1u] = alb.y;
    gOidnShared[2u * p + o + 2u] = alb.z;

    gOidnShared[3u * p + o + 0u] = norm.x;
    gOidnShared[3u * p + o + 1u] = norm.y;
    gOidnShared[3u * p + o + 2u] = norm.z;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csOidnUnpack(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gPush.tileW || tid.y >= gPush.tileH) return;
    uint ix0 = gPush.innerMinXY & 0xFFFFu;
    uint iy0 = gPush.innerMinXY >> 16u;
    uint ix1 = gPush.innerMaxXY & 0xFFFFu;
    uint iy1 = gPush.innerMaxXY >> 16u;
    if (tid.x < ix0 || tid.x >= ix1 || tid.y < iy0 || tid.y >= iy1) return;

    uint2 px = uint2(gPush.tileX + tid.x, gPush.tileY + tid.y);
    uint idx = tid.y * gPush.tileW + tid.x;
    uint o = idx * 3u;
    uint p = gPush.planeFloats;

    float3 dOut = max(float3(
        gOidnShared[5u * p + o + 0u],
        gOidnShared[5u * p + o + 1u],
        gOidnShared[5u * p + o + 2u]
    ), float3(0.0));

    float3 sOut = float3(0.0);
    // bit 0 only: bits 1.. carry the film-grain strength (renderer.rs), so `!= 0` read the glossy plane (stale from
    // an earlier frame) into frames that had no glossy pass
    if ((gPush.hasSpecFlag & 1u) != 0u) {
        sOut = max(float3(
            gOidnShared[6u * p + o + 0u],
            gOidnShared[6u * p + o + 1u],
            gOidnShared[6u * p + o + 2u]
        ), float3(0.0));
    }

    float4 origCol = gOutColor[px];
    bool dofActive = (gCam.camUpAspect.w > 1e-5) && (gCam.camForwardFocus.w > 1e-3);
    float3 emit = dofActive ? float3(0.0) : max(origCol.rgb - gAccum[px].rgb - gGbufPosObj[px].rgb, float3(0.0));
    float3 col = max(dOut + sOut + emit, float3(0.0));
    gOutColor[px] = float4(col, origCol.a);
}
