// Live viewport DLSS 4.5 RR present (dlss_rr.rs evaluate_viewport): the DLSS output (RGBA16F, the viewport's size)
// into the presentation colour the GL compositor / readback takes (RGBA32F, alpha 1: the viewport is opaque, as
// the SVGF composite), and, while the frame was traced smaller (Auto / Quality: the top-left renderW x renderH of
// the full-size images), the traced depth brought to the full size, nearest (window depth must never blend two
// surfaces' depths).
struct DlssPresentPush {
    uint outW;
    uint outH;
    uint renderW;
    uint renderH;
    uint upscaleDepth;   // 1: gDstDepth[px] = gSrcDepth[the traced pixel under px]; 0: depth already full size
    uint _pad0;
    uint _pad1;
    uint _pad2;
};
[[vk::push_constant]] ConstantBuffer<DlssPresentPush> gPush;

[[vk::binding(0, 0)]] RWTexture2D<float4> gDlssOut;   // DLSS-RR output (RGBA16F, out size)
[[vk::binding(1, 0)]] RWTexture2D<float4> gDstColor;  // presentation colour (RGBA32F, out size)
[[vk::binding(2, 0)]] RWTexture2D<float>  gSrcDepth;  // the traced depth's copy (R32F, out size; valid in renderW x renderH)
[[vk::binding(3, 0)]] RWTexture2D<float>  gDstDepth;  // presentation depth (R32F, out size)

[shader("compute")]
[numthreads(8, 8, 1)]
void csDlssPresent(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gPush.outW || tid.y >= gPush.outH) return;
    uint2 px = tid.xy;

    float3 c = gDlssOut[px].rgb;
    c = select(isfinite(c) & (c > 0.0), c, float3(0.0));
    gDstColor[px] = float4(c, 1.0);

    if (gPush.upscaleDepth != 0u) {
        float2 scale = float2(gPush.renderW, gPush.renderH) / float2(max(gPush.outW, 1u), max(gPush.outH, 1u));
        uint2 src = uint2((float2(px) + 0.5) * scale);
        src = min(src, uint2(max(gPush.renderW, 1u) - 1u, max(gPush.renderH, 1u) - 1u));
        gDstDepth[px] = gSrcDepth[src];
    }
}
