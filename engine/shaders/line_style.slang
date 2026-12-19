// Line Style post pass (line_gpu.rs): the viewport's comic / anime outlines, drawn over Luna Raster's own targets
// (colour, depth-out, pick) after its render pass, once a frame, only while the shot's Line Style is on.
//
// The SAME method as line_style.rs (Luna finals) and apps/3d/core/src/line_style_pass.h (Cycles finals); its rule and
// constants are written out in line_style.rs's header, and line_gpu.rs's test draws line_style_scene.txt through this
// shader and holds it to that mask. Two dispatches:
//   csLineEdges:     each pixel against its 4 neighbours (silhouette on the nearer side, object border, material
//                    border, crease); an edge pixel writes its dab's half-width (px, tapered by depth) to gLineEdge,
//                    every other pixel 0;
//   csLineComposite: each pixel gathers the dabs within reach (the widest dab's), keeps the strongest cover
//                    opacity * clamp(r + 0.5 - distance, 0, 1), and lays the line colour over gLineColor with it.
// The scatter (line_style.rs stamp) and this gather give the same alpha: the max over the same dabs.

#include "line_pick.slang"

struct LinePush {
    float4x4 invProj;  // NDC (x, y, Vulkan z) -> view space (camera looking down -Z); for flags.y == 0
    float4 color;      // rgb = line colour (linear), a = opacity
    float4 params;     // x = thickness px (the line's width), y = cos(crease angle), z = depth threshold, w = depth taper
    float4 params2;    // x = taper distance, y = reach px (line_style.rs reach_px), zw unused
    uint4 flags;       // x = kinds (LINE_KIND_*), y = depth: 0 window [0, 1] (bg >= 1), 1 linear; z = width, w = height
};
[[vk::push_constant]] ConstantBuffer<LinePush> gLP;

[[vk::binding(0, 0)]] [[vk::image_format("rgba32f")]] RWTexture2D<float4> gLineColor;
[[vk::binding(1, 0)]] [[vk::image_format("r32f")]] RWTexture2D<float> gLineDepth;
[[vk::binding(2, 0)]] [[vk::image_format("rgba32ui")]] RWTexture2D<uint4> gLinePick;
[[vk::binding(3, 0)]] [[vk::image_format("r32f")]] RWTexture2D<float> gLineEdge;

static const uint LINE_KIND_SILHOUETTES = 1u;
static const uint LINE_KIND_CREASES = 2u;
static const uint LINE_KIND_MATERIAL_BORDERS = 4u;
static const uint LINE_KIND_OBJECT_BORDERS = 8u;

// line_style.rs constants
static const float LINE_DEPTH_EPS = 1e-4;
static const float LINE_MIN_NORMAL_LEN_SQ = 1e-4;
static const float LINE_RADIUS_FLOOR_PX = 0.25;

// raster.rs PICK_NONE / PICK_ID_MASK
static const uint LINE_PICK_NONE = 0xFFFFFFFFu;
static const uint LINE_PICK_ID_MASK = 0x1FFFFFFFu;

static const int2 LINE_OFFS[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };

struct LinePx {
    float z;     // depth (linear; +inf = background)
    bool fg;
    uint obj;    // object + 1 (0 = none)
    uint mat;    // material + 1 (0 = none)
    float3 n;    // (0, 0, 0) = none
};

LinePx linePixel(int2 p) {
    LinePx o;
    float d = gLineDepth[p];
    if (gLP.flags.y == 1u) {
        o.z = d;
    } else if (d >= 1.0) {
        o.z = asfloat(0x7F800000u);  // +inf: background
    } else {
        float2 ndc = (float2(p) + 0.5) / float2(gLP.flags.zw) * 2.0 - 1.0;
        float4 v = mul(gLP.invProj, float4(ndc, d, 1.0));
        o.z = -v.z / v.w;
    }
    o.fg = isfinite(o.z) && o.z > 0.0;
    uint4 pk = gLinePick[p];
    o.obj = 0u;
    o.mat = 0u;
    o.n = float3(0.0);
    if (pk.x != LINE_PICK_NONE) {
        o.obj = (pk.x & LINE_PICK_ID_MASK) + 1u;
        o.mat = unpackLineMaterial(pk.w);
        float3 n;
        if (unpackLineNormal(pk.w, n)) o.n = n;
    }
    return o;
}

bool lineEdgeBetween(LinePx a, LinePx b) {
    uint kinds = gLP.flags.x;
    if ((kinds & LINE_KIND_SILHOUETTES) != 0u && a.fg &&
        (!b.fg || (a.z < b.z && (b.z - a.z) / max(b.z, LINE_DEPTH_EPS) > gLP.params.z))) return true;
    if ((kinds & LINE_KIND_OBJECT_BORDERS) != 0u && a.obj != 0u && a.obj != b.obj) return true;
    if ((kinds & LINE_KIND_MATERIAL_BORDERS) != 0u && a.mat != 0u && b.mat != 0u && a.mat != b.mat) return true;
    if ((kinds & LINE_KIND_CREASES) != 0u && a.fg && b.fg && dot(a.n, a.n) > LINE_MIN_NORMAL_LEN_SQ &&
        dot(b.n, b.n) > LINE_MIN_NORMAL_LEN_SQ && dot(a.n, b.n) < gLP.params.y) return true;
    return false;
}

// line_style.rs radius_px
float lineRadius(LinePx a) {
    float r = 0.5 * max(gLP.params.x, 0.0);
    float taper = gLP.params.w;
    if (taper <= 0.0 || !a.fg) return r;
    float t = r / (1.0 + saturate(taper) * (a.z / max(gLP.params2.x, 1e-3)));
    return max(t, min(r, LINE_RADIUS_FLOOR_PX));
}

bool lineInside(int2 p) {
    return p.x >= 0 && p.y >= 0 && p.x < int(gLP.flags.z) && p.y < int(gLP.flags.w);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csLineEdges(uint3 tid : SV_DispatchThreadID) {
    int2 p = int2(tid.xy);
    if (!lineInside(p)) return;
    LinePx a = linePixel(p);
    bool hit = false;
    [unroll]
    for (uint k = 0u; k < 4u; ++k) {
        int2 q = p + LINE_OFFS[k];
        if (!hit && lineInside(q) && lineEdgeBetween(a, linePixel(q))) hit = true;
    }
    gLineEdge[p] = hit ? lineRadius(a) : 0.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csLineComposite(uint3 tid : SV_DispatchThreadID) {
    int2 p = int2(tid.xy);
    if (!lineInside(p)) return;
    int reach = int(gLP.params2.y);
    float opacity = saturate(gLP.color.a);
    float best = 0.0;
    for (int dy = -reach; dy <= reach; ++dy) {
        for (int dx = -reach; dx <= reach; ++dx) {
            int2 q = p + int2(dx, dy);
            if (!lineInside(q)) continue;
            float r = gLineEdge[q];
            if (r <= 0.0) continue;
            float d = sqrt(float(dx * dx + dy * dy));
            best = max(best, opacity * saturate(r + 0.5 - d));
        }
    }
    if (best <= 0.0) return;
    float4 c = gLineColor[p];
    float inv = 1.0 - best;
    gLineColor[p] = float4(gLP.color.rgb * best + c.rgb * inv, best + c.a * inv);
}
