// Luna Raster's smooth edges in the live view (raster.rs AccumGpu): the window's picture of a still camera is drawn a
// sub-pixel apart each time it is asked again (Blender's viewport samples), and folded here into a running mean kept
// in gAccum; the mean is written back into the frame's colour, which the copy out then hands to the window as it is.
//
// RasterAccumPush.a: x = width, y = height, z = k (this frame is the (k + 1)-th of the still camera: 0 starts the mean
// over), w = mode (ACCUM_FOLD: fold this frame in; ACCUM_HOLD: the mean is complete, the frame is replaced by it and
// nothing is added, so asking again never biases it toward one offset). The mean is tonemap-weighted (Karis, as
// raster.rs accumulate / resolve): gAccum holds compress(colour), each channel below 1, so a side lit far past white
// doesn't swamp an edge pixel's mean; alpha is averaged as it is.

static const uint ACCUM_FOLD = 0u;
static const uint ACCUM_HOLD = 1u;

struct RasterAccumPush {
    uint4 a;
};
[[vk::push_constant]] ConstantBuffer<RasterAccumPush> gAccumPush;

[[vk::binding(0, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> gAccumColor;
[[vk::binding(1, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> gAccum;

float4 compress(float4 c) {
    float k = 1.0 / (1.0 + max(max(max(c.r, c.g), c.b), 0.0));
    return float4(c.rgb * k, c.a);
}

float4 expand(float4 t) {
    float k = 1.0 / (1.0 - clamp(max(max(t.r, t.g), t.b), 0.0, 0.999999));
    return float4(t.rgb * k, t.a);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csRasterAccum(uint3 tid : SV_DispatchThreadID) {
    uint W = gAccumPush.a.x;
    uint H = gAccumPush.a.y;
    if (tid.x >= W || tid.y >= H) return;
    uint2 px = tid.xy;
    uint k = gAccumPush.a.z;
    float4 mean;
    if (gAccumPush.a.w == ACCUM_HOLD) {
        mean = gAccum[px];
    } else {
        float4 c = compress(gAccumColor[px]);
        mean = (k == 0u) ? c : gAccum[px] + (c - gAccum[px]) / float(k + 1u);
        gAccum[px] = mean;
    }
    gAccumColor[px] = expand(mean);
}
