// The Line Style in the live Rendered view (line_gpu.rs LinePtGpu): the path tracer's own per-pixel passes packed into
// the pick texel line_style.slang reads (line_pick.slang: x = object id, z = material + 1, w = normal 16:16), so the
// one line pass draws the Rendered view as it draws Luna Raster's. Depth is the path tracer's gOutDepth (window
// depth, as Raster's), read by the line pass itself.
//
// Two sources, by the frame that made the picture (LinePackPush.mode):
//   LINE_PACK_WAVEFRONT (still frames: progressive refine, Luna finals' kernels): AOV 8 (WF_AOV_PDS: sample 0's
//     shown id (common.slang shownId) and material, 0xFFFFFFFF where it met nothing), the mean normal guide
//     gOutNormal;
//   LINE_PACK_GBUFFER (moving frames: the interactive G-buffer, gbuffer.slang): gGbufPosObj.w = the instance's index
//     (0xFFFFFFFF bits = nothing), its object id and material read from gInstances, the normal from gOutNormal.

#include "line_pick.slang"

static const uint LINE_PACK_WAVEFRONT = 0u;
static const uint LINE_PACK_GBUFFER = 1u;

struct LinePackPush {
    uint4 a;  // x = mode, y = AOV 8's base (uints: slot * width * height * 4), z = width, w = height
    uint4 b;  // x = a GpuInstance's size in uints (objectId at +3, materialIndex at +2), yzw unused
};
[[vk::push_constant]] ConstantBuffer<LinePackPush> gPack;

[[vk::binding(0, 0)]] [[vk::image_format("rgba32ui")]] RWTexture2D<uint4> gPackPick;
[[vk::binding(1, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> gPackNormal;
[[vk::binding(2, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> gPackPosObj;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gPackAov;
[[vk::binding(4, 0)]] StructuredBuffer<uint> gPackInstances;

static const uint LINE_PACK_NONE = 0xFFFFFFFFu;

[shader("compute")]
[numthreads(8, 8, 1)]
void csLinePack(uint3 tid : SV_DispatchThreadID) {
    uint W = gPack.a.z;
    uint H = gPack.a.w;
    if (tid.x >= W || tid.y >= H) return;
    uint2 px = tid.xy;
    uint obj = LINE_PACK_NONE;
    uint mat = 0u;
    if (gPack.a.x == LINE_PACK_GBUFFER) {
        uint inst = asuint(gPackPosObj[px].w);
        if (inst != LINE_PACK_NONE) {
            uint base = inst * gPack.b.x;
            obj = gPackInstances[base + 3u];
            mat = gPackInstances[base + 2u] + 1u;
        }
    } else {
        uint b = gPack.a.y + (px.y * W + px.x) * 4u;
        uint shown = gPackAov[b];
        if (shown != LINE_PACK_NONE) {
            bool object = (shown & 0x80000000u) != 0u;  // SHOWN_OBJECT, else a slot of gInstances
            obj = (object ? shown : gPackInstances[shown * gPack.b.x + 3u]) & 0x1FFFFFFFu;  // OBJ_ID_MASK
        }
        uint m = gPackAov[b + 1u];
        mat = (obj == LINE_PACK_NONE || m == LINE_PACK_NONE) ? 0u : m + 1u;
    }
    float3 n = gPackNormal[px].xyz;
    uint w = (obj != LINE_PACK_NONE && dot(n, n) > 1e-4) ? packDecalNormal(normalize(n)) : 0u;
    gPackPick[px] = uint4(obj, 0u, obj == LINE_PACK_NONE ? 0u : mat, w);
}
