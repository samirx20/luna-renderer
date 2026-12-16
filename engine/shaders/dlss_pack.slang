// Pack Luna wavefront HDR color & G-buffer guides into native FP16/RG16F/R16F DLSS 4.5 RR input textures
struct DlssPackPush {
    uint width;
    uint height;
    float mvSign;
    float colorGain;
    float respStrength;
    uint _pad0;
};
[[vk::push_constant]] ConstantBuffer<DlssPackPush> gPush;

[[vk::binding(0, 0)]] RWTexture2D<float4> gSrcColor;        // gOutColor (RGBA32F)
[[vk::binding(1, 0)]] RWTexture2D<float4> gSrcDiffAlb;      // gOutAlbedo (RGBA32F)
[[vk::binding(2, 0)]] RWTexture2D<float4> gSrcGbufMotion;   // gGbufMotion (RGBA16F: xy=mv, z=linDepth, w=specHitDist)
[[vk::binding(3, 0)]] RWTexture2D<float4> gDstColor;        // RGBA16F
[[vk::binding(4, 0)]] RWTexture2D<float4> gDstDiffAlb;      // RGBA16F
[[vk::binding(5, 0)]] RWTexture2D<float2> gDstMotion;       // RG16F
[[vk::binding(6, 0)]] RWTexture2D<float>  gDstSpecHitDist;  // R16F
[[vk::binding(7, 0)]] RWTexture2D<float4> gSrcNormRough;    // gSpecularHist (RGBA16F: xyz=worldNormal, w=roughness)
[[vk::binding(8, 0)]] RWTexture2D<float>  gDstResponsivity; // R16F in [-1, 1] (Preset F responsivity mask)

float3 sanitizeHalf3(float3 v) {
    float3 s = select(isfinite(v) & (v > 0.0), v, float3(0.0));
    return min(s, float3(65000.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csDlssPack(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gPush.width || tid.y >= gPush.height) return;
    uint2 px = tid.xy;

    float4 col = gSrcColor[px];
    float3 c3 = sanitizeHalf3(col.rgb * gPush.colorGain);
    float a = isfinite(col.a) ? saturate(col.a) : 1.0;
    gDstColor[px] = float4(c3, a);

    float3 alb = sanitizeHalf3(gSrcDiffAlb[px].rgb);
    gDstDiffAlb[px] = float4(min(alb, float3(1.0)), 1.0);

    float4 gm = gSrcGbufMotion[px];
    float2 mv = select(isfinite(gm.xy), gm.xy * gPush.mvSign, float2(0.0));
    mv = clamp(mv, float2(-65000.0), float2(65000.0));
    gDstMotion[px] = mv;

    float sh = isfinite(gm.w) ? clamp(gm.w, 0.0, 65504.0) : 65504.0;
    gDstSpecHitDist[px] = sh;

    // Positive responsivity on smooth/glossy surfaces (e.g. animated water ripples, chrome, glass)
    // prevents temporal reflection smearing in Preset F while keeping matte shadows rock-solid (0.0).
    // Mirror-glossy surfaces (rough < 0.08) get a crisp boost (~0.94) so moving water reflections stay glassy.
    float4 nr = gSrcNormRough[px];
    float nLen = dot(nr.xyz, nr.xyz);
    float resp = 0.0;
    if (nLen > 1e-4 && gPush.respStrength > 0.0) {
        float rough = saturate(abs(nr.w));
        float mirrorBoost = lerp(1.25, 1.0, smoothstep(0.02, 0.10, rough));
        resp = clamp(gPush.respStrength * mirrorBoost * (1.0 - smoothstep(0.02, 0.25, rough)), -1.0, 0.96);
    }
    gDstResponsivity[px] = resp;
}
