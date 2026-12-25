// Luna Raster: the viewport's solid / wireframe / material / pick pass (raster.rs), a Vulkan graphics pass over the
// scene buffers Luna already uploaded for its path tracer (gInstances, gVertices, gIndices, gMaterials, gTextures,
// gSvmNodes, gLights, the dome). Needs no ray tracing: it runs on any Vulkan 1.3 GPU, and while the viewport is not
// `rendered` the path tracer's BLAS / TLAS are not built at all (renderer.rs sync_raster_scene).
//
// common.slang's LUNA_RASTER profile: the path tracer's own structs, bindings (same numbers) and helpers, without the
// ray-query acceleration structure. So `material` mode runs Luna's exact material code - bsdf.slang evaluateMaterial
// (textures, the SVM bytecode interpreter svmRunGraph, SVM bump, normal maps) and evalBsdf (the Principled BSDF) - in
// one fragment shader compiled once at startup: no per-material pipeline, ever.
//
// Conventions shared with the path tracer, so the host presents either the same way:
//   - row 0 of every target is NDC y = -1 (GL's bottom row), exactly as generateCameraRay's pixel -> NDC;
//   - depth is viewProj's Vulkan [0, 1] z (computeWindowDepth) = GL window depth with glDepthRange(0, 1), bg 1.0;
//   - color is premultiplied RGBA (GL composites ONE, ONE_MINUS_SRC_ALPHA), background (0, 0, 0, 0).
// Pick target (R32G32B32A32_UINT): x = GpuInstance.objectId (Luna's mesh id + hair / shadow-catcher / holdout tags),
// y = instance within the mesh, z = triangle within the mesh, w = the surface's smooth shading normal, octahedral
// 16:16 (packDecalNormal; 0 = none: wireframe, hair, holdouts), read by the deferred decals only (the host's
// pick readback, raster.rs map_pick_elements, overwrites w with the triangle); background x = 0xFFFFFFFF. While the
// Line Style's pass runs (gRU.line.x = 1; line_gpu.rs, line_style.slang): z holds the material + 1 instead of the
// triangle (such a frame is never read back as a pick) (line_pick.slang).
//
// Render pass (raster.rs): subpass 0 draws the surfaces (meshes, hair ribbons) into colour, depth-out,
// pick and D32; subpass 1 reads depth-out, pick and colour back as input attachments for the deferred layers: the
// dome behind (material mode), depth decals, VDB volume proxies.
//
// Reflect target (R32G32_UINT; material mode, 0 = nothing mirrors there): x = the normal the surface mirrors about, as
// pick w; y = how much of each colour it mirrors, 8 bits each, and its roughness in the top 8 (packReflect). Read by
// fsReflect after the pass: what a smooth surface mirrors is the scene in the picture, and the dome only where nothing
// stands in the way.

#define LUNA_RASTER 1
#ifndef LUNA_OUTLINE
#define LUNA_OUTLINE 0  // 1: outline.slang, which draws the flagged items by the vertex code below
#endif
// Luna M5 Slice B: the raster pipeline has its own descriptor layout (no 52 / 53) and samples ordinary textures
#define RT_SPARSE_TEX 0
// Luna M5 Slice C: no NanoVDB buffer in the raster layout (its VDB proxies read dense grids only)
#define RT_ENABLE_NANOVDB 0
// 1: the shadow maps' pass over materials whose holes their own programs make (raster_shadow.slang vsShadowCut, fsShadowCut)
#ifndef LUNA_SHADOW_CUT
#define LUNA_SHADOW_CUT 0
#endif
#include "common.slang"
// The decals' roughness and normal pictures go into the surface; their colour is laid by fsDecal, which Solid shows too
#if !LUNA_SHADOW_CUT
#define RT_ENABLE_DECALS 1
#endif
#define DECALS_BIND 44
#define DECALS_COUNT gRU.counts.y
#define DECALS_COLOR 0
#include "decals.slang"
#include "bsdf.slang"
#if LUNA_SHADOW_CUT
#include "cut.slang"
#endif
#include "lights.slang"
#include "line_pick.slang"

// raster.rs RasterUniforms (std140: float4x4 / float4 / uint4 only)
struct RasterUniforms {
    float4x4 viewProj;     // Vulkan [0, 1] depth (renderer.rs remap of the GL projection)
    float4x4 viewMat;      // world -> view (camera looks down -Z)
    float4x4 invViewProj;  // NDC (x, y, Vulkan z) -> world
    float4 eyeOrtho;       // xyz = eye (world), w = 1 for an orthographic camera
    uint4 params;          // x = shading (0 solid, 1 wireframe, 2 material), y = flags (FLAG_*), z = width, w = height
    float4 tuning;         // x = X-ray opacity, y = wire width (px), z = cavity strength, w = rim strength
    float4 wireColor;      // rgb = wire colour, a = wire opacity over solid
    float4 clayColor;      // rgb = single clay colour (flag SINGLE_COLOR), a unused
    uint4 counts;          // x = analytic lights, y = decals, z = volumes, w = ENV_* bits
    float4 look;           // x = IBL strength, y = projection's y scale (P[1][1]), z = hair width scale, w = volume grid opacity
    uint4 line;            // x = 1: the Line Style's pass runs on this frame (pick z = material + 1); y = frame index
                           // (the shadow filter's rotation), z: bit 0 = the lights' shadow maps are drawn
                           // (raster_shadow.slang), bit 1 and from bit 8 the sky's (raster_sky.slang),
                           // w = Solid's MatCap picture, its texture id + 1 (0 = the studio light)
    float4 clip[6];        // the clipping region (the view's Alt+B), world planes: dot(xyz, P) + w >= 0 is drawn; one
                           // not used is (0, 0, 0, 1), which keeps everything
};

static const uint SHADE_SOLID = 0u;
static const uint SHADE_WIRE = 1u;
static const uint SHADE_MATERIAL = 2u;

static const uint FLAG_XRAY = 1u;          // wireframe: every edge, hidden ones too
static const uint FLAG_CAVITY = 2u;        // screen-space curvature: ridges lighter, valleys darker
static const uint FLAG_WIRE_OVERLAY = 4u;  // solid and material: edges drawn over the shading
static const uint FLAG_HAS_MASK = 8u;      // gMaskShade holds per-vertex clay mask shade (1 = none)
static const uint FLAG_TEXTURED = 16u;     // solid: base colour texture
static const uint INST_FLAG_SOLID_COLOR = 16u; // renderer.rs INSTANCE_FLAG_SOLID_COLOR, beside common.slang's
static const uint FLAG_SINGLE_COLOR = 32u; // solid: one clay colour instead of the materials' base colours
// (64 = raster.rs FLAG_REFLECT: no shader reads it)
static const uint FLAG_FLAT = 256u;        // solid: every surface its own colour, unshaded (Blender's Solid > Lighting > Flat)
static const uint FLAG_PICK = 512u;        // a pick's frame (renderer.rs): read for its ids, so nothing see-through is left out of it
static const uint FLAG_FLIPPED = 128u;     // solid and material: a face seen from its back is red (Blender's Face Orientation)

static const uint ENV_PREFILTERED = 1u;    // gEnvPre holds the prefiltered dome (csPrefilterEnv ran for this dome)
static const uint ENV_SHOW_DOME = 2u;      // material mode: the dome drawn behind (the dome light's camera visibility)

// Prefiltered dome atlas (csPrefilterEnv): ENV_LEVELS bands of ENV_W x ENV_H, equirect as gDomeTex (dirToDomeUv).
// Bands 0..4 = GGX roughness 0.2, 0.4, 0.6, 0.8, 1.0 (roughness 0 reads gDomeTex itself); band 5 = cosine irradiance / PI;
// band 6 = the dome itself, each texel the mean of what it covers (made first; bands 1..5 are summed from it).
static const uint ENV_W = 128u;
static const uint ENV_H = 64u;
static const uint ENV_LEVELS = 7u;
static const uint ENV_DIFFUSE_BAND = 5u;
static const uint ENV_MEAN_BAND = 6u;

// GpuInstance.normalRow1.w bit flags (renderer.rs INSTANCE_FLAG_*; the path tracer ignores the w components)

[[vk::binding(42, 0)]] StructuredBuffer<float> gMaskShade;   // primvars:rostrumMaskShade, gVertices order
[[vk::binding(43, 0)]] ConstantBuffer<RasterUniforms> gRU;
[[vk::binding(45, 0)]] Sampler2D gEnvPre;
[[vk::binding(46, 0)]] [[vk::image_format("rgba16f")]] RWTexture2D<float4> gEnvPreOut;
[[vk::binding(47, 0)]] [[vk::input_attachment_index(0)]] SubpassInput<float> gInDepth;
[[vk::binding(48, 0)]] [[vk::input_attachment_index(1)]] SubpassInput<uint4> gInPick;
[[vk::binding(49, 0)]] [[vk::input_attachment_index(2)]] SubpassInput<float4> gInColor;
[[vk::binding(56, 0)]] Texture2D<uint2> gSampledReflect;  // fsReflect: the reflect target,
[[vk::binding(57, 0)]] Texture2D<float4> gSampledColor;   // and the finished colour, copied (it writes the colour);
                                                          // fsMaterial's glass: the picture behind it (GLASS_BIT)
[[vk::binding(58, 0)]] Texture2D<float> gSampledDepth;
[[vk::binding(59, 0)]] Texture2D<uint4> gSampledPick;
[[vk::binding(CV_BIND_SEGMENTS, 0)]] StructuredBuffer<uint4> gCvSegments;  // the strands vsRibbon draws

struct RasterPush {
    uint firstInstance;  // this draw's first gInstances index (draw's own firstInstance is 0); deferred: item index
    uint shadowLayer;    // vsShadow: the shadow map layer drawn; vsRaster and vsDecal: 1 = the glass over the finished picture;
                         // vsRaster and vsRibbon: 2 = In front (FRONT_BIT)
    uint shadowLight;    // vsShadow: its light (gLights index; 0xFFFFFFFF = the sky); vsRibbon: segments a strand | << 16 how many of them make
                         // one straight piece (raster.rs StrandLod), 0 = every segment drawn
    uint every;          // vsShadowRibbon: one of so many segments is drawn, that much wider; vsRaster: one of so many
                         // instances (raster.rs instance_step), 0 = every one; vsRibbon: one of so many strands
#if LUNA_OUTLINE
    float2 steady;       // added to NDC x, y: takes a smooth-edges frame's sub-pixel offset off, so the outline stands still
    uint mark;           // outline.rs MARK_*
    uint pad;
#endif
};
[[vk::push_constant]] ConstantBuffer<RasterPush> gPush;

static const uint PRIM_RIBBON = 1u;

// VsOut.localInst's top bit (and so pick y's, until raster.rs read_region takes it off): drawn over the finished picture
// of everything else, which gSampledColor holds (raster.rs record: what lets light through comes last).
static const uint GLASS_BIT = 0x80000000u;
// VsOut.localInst's next bit (and so pick y's, taken off with the other): an item shown In front (Blender's). It is drawn
// into the nearest FRONT_DEPTH of the depth buffer (raster.rs's viewport for its draw), so it stands before everything
// else and still hides itself rightly; the depth written out is its own place's.
static const uint FRONT_BIT = 0x40000000u;
static const float FRONT_DEPTH = 0.01;     // raster.rs FRONT_DEPTH

struct VsOut {
    float4 pos : SV_Position;
    float3 worldPos : TEXCOORD0;
    float3 worldNormal : TEXCOORD1;
    float2 uv : TEXCOORD2;
    float3 bary : TEXCOORD3;
    float mask : TEXCOORD4;
    nointerpolation uint instIdx : TEXCOORD5;
    nointerpolation uint localInst : TEXCOORD6;
    nointerpolation uint triIdx : TEXCOORD7;
    float3 localPos : TEXCOORD8;
    float3 worldTangent : TEXCOORD9;
    nointerpolation uint prim : TEXCOORD10;
    float4 vcolor : TEXCOORD11;  // vertex displayColor (linear RGB, A = displayOpacity), white when unauthored
    float2 uv1 : TEXCOORD12;     // the secondary UV set (st1), = uv when the mesh has none
#if LUNA_OUTLINE
    nointerpolation uint mark : TEXCOORD13;
#endif
};

// OBJ_TAG_HOLDOUT and OBJ_ID_MASK come from common.slang.

// localInst's marks for this draw (gPush.shadowLayer: 1 glass, 2 In front).
uint drawMarks() {
    return ((gPush.shadowLayer & 1u) != 0u ? GLASS_BIT : 0u) | ((gPush.shadowLayer & 2u) != 0u ? FRONT_BIT : 0u);
}

// The surface's window depth where it stands.
float surfaceDepth(VsOut i) {
    return (i.localInst & FRONT_BIT) != 0u ? saturate(i.pos.z / FRONT_DEPTH) : i.pos.z;
}

struct FsOut {
    float4 color : SV_Target0;
    float depth : SV_Target1;
    uint4 pick : SV_Target2;
    uint2 reflect : SV_Target3;
};

float3 xformPoint(float4 r0, float4 r1, float4 r2, float3 p) {
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}

float3 xformDir(float4 r0, float4 r1, float4 r2, float3 v) {
    return float3(dot(r0.xyz, v), dot(r1.xyz, v), dot(r2.xyz, v));
}

// packDecalNormal / unpackDecalNormal: line_pick.slang.

uint instanceFlags(GpuInstance inst) {
    return uint(inst.normalRow1.w + 0.5);
}

// Non-indexed draw (firstVertex = firstInstance = 0, so the raw Vulkan indices need no draw-parameters feature)
// of triangleCount * 3 vertices: vertex k is corner k % 3 of triangle k / 3, pulled through
// gIndices exactly as the path tracer's reconstructHit does (so triIdx == the RT primitive index).
VsOut meshVertex(uint vid, uint drawn) {
    // thinned: one of each `step`, not always the same, so copies laid in rows are never left out by the row
    uint iid = gPush.every > 1u ? drawn * gPush.every + ((drawn * 2654435769u) >> 16u) % gPush.every : drawn;
    uint instIdx = gPush.firstInstance + iid;
    GpuInstance inst = gInstances[instIdx];
    uint vi = gIndices[inst.indexOffset + vid];
    GpuVertex v = gVertices[inst.vertexOffset + vi];

    float3 wp = xformPoint(inst.modelRow0, inst.modelRow1, inst.modelRow2, v.pos);
    float3 wn = xformDir(inst.normalRow0, inst.normalRow1, inst.normalRow2, unpackVertexNormal(v.normalOct));

    VsOut o;
    o.pos = mul(gRU.viewProj, float4(wp, 1.0));
    o.worldPos = wp;
    o.worldNormal = wn;
    o.uv = v.uv0;
    o.vcolor = unpackVertexColor(v.colorRgba8);
    o.uv1 = vertexUv1(inst, vi, v.uv0);
    uint corner = vid % 3u;
    o.bary = float3(corner == 0u ? 1.0 : 0.0, corner == 1u ? 1.0 : 0.0, corner == 2u ? 1.0 : 0.0);
    o.mask = ((gRU.params.y & FLAG_HAS_MASK) != 0u) ? gMaskShade[inst.vertexOffset + vi] : 1.0;
    o.instIdx = instIdx;
    o.localInst = iid | drawMarks();
    o.triIdx = vid / 3u;
    o.localPos = v.pos;
    o.worldTangent = xformDir(inst.modelRow0, inst.modelRow1, inst.modelRow2, unpackVertexTangent(v.tangentOctSign).xyz);
    o.prim = 0u;
#if LUNA_OUTLINE
    o.mark = gPush.mark;
#endif
    return o;
}

[shader("vertex")]
VsOut vsRaster(uint vid : SV_VulkanVertexID, uint drawn : SV_VulkanInstanceID) {
    return meshVertex(vid, drawn);
}

// The eye's direction from a world point (towards the eye), perspective or orthographic.
float3 towardEye(float3 wp) {
    if (gRU.eyeOrtho.w > 0.5) {
        // the camera's backward axis: the view matrix's third row
        return normalize(float3(gRU.viewMat[2][0], gRU.viewMat[2][1], gRU.viewMat[2][2]));
    }
    return normalize(gRU.eyeOrtho.xyz - wp);
}

// One world-space pixel at view distance `dist` (perspective) or anywhere (orthographic: dist ignored).
float worldPixel(float dist) {
    float yy = max(abs(gRU.look.y), 1e-6);
    float h = max(float(gRU.params.w), 1.0);
    return (gRU.eyeOrtho.w > 0.5 ? 1.0 : max(dist, 1e-4)) * 2.0 / (h * yy);
}

// BasisCurves hair / fur as camera-facing ribbons, read from the segments the path tracer traces (gCvSegments, from
// the instance's instCurveBase): no triangles are made for them. A Bezier span is drawn as 3 straight pieces, any other
// segment as one (curves.rs ribbon_steps). Draw: segments * pieces * 6 vertices (2 triangles a piece); pick element =
// 6 x the segment. A live view that shows them small draws several segments as one piece, and where many lie over each
// pixel one strand of several (raster.rs strand_lod).
VsOut ribbonVertex(uint vid, uint iid) {
    uint instIdx = gPush.firstInstance + iid;
    GpuInstance inst = gInstances[instIdx];
    uint segBase = instCurveBase(inst);
    uint steps = ((cvLoadBasisStrand(gCvSegments, segBase, 0u) & 3u) == CV_BASIS_BEZIER) ? 3u : 1u;
    uint piece = vid / 6u;
    uint seg = piece / steps;
    uint segEnd = seg;
    uint per = gPush.shadowLight & 0xFFFFu;
    uint skip = gPush.shadowLight >> 16u;
    uint every = max(gPush.every, 1u);
    if (per != 0u && (skip > 1u || every > 1u)) {
        if (skip > 1u) steps = 1u;
        uint pieces = skip > 1u ? (per + skip - 1u) / skip : per * steps;
        uint run = piece / pieces;
        // not always the same of `every`, so strands laid in rows are never left out by the row
        uint first = (run * every + (every > 1u ? ((run * 2654435769u) >> 16u) % every : 0u)) * per;
        piece = piece % pieces;
        seg = first + (piece / steps) * max(skip, 1u);
        segEnd = min(seg + max(skip, 1u), first + per) - 1u;
    }
    uint c = vid % 6u;
    // quad corners (end, side): (0,-) (1,-) (0,+) | (0,+) (1,-) (1,+)
    uint endSel = (c == 1u || c == 4u || c == 5u) ? 1u : 0u;
    float side = (c == 2u || c == 3u || c == 5u) ? 1.0 : -1.0;

    GpuCurveSegment sgm = cvLoad(gCvSegments, segBase, seg);
    float4 p0 = sgm.p[0], p1 = sgm.p[1], p2 = sgm.p[2], p3 = sgm.p[3];
    cvToBezier(cvSegBasis(sgm), p0, p1, p2, p3);
    float u0 = float(piece % steps) / float(steps);
    float u1 = float(piece % steps + 1u) / float(steps);
    float4 e0 = cvBezier(p0, p1, p2, p3, u0);
    float4 e1 = cvBezier(p0, p1, p2, p3, u1);
    uint flagsEnd = sgm.flags, colorEnd = sgm.color1;
    if (segEnd != seg) {
        // the last of the segments this piece stands for ends it (u0 = 0, u1 = 1)
        GpuCurveSegment z = cvLoad(gCvSegments, segBase, segEnd);
        p0 = z.p[0]; p1 = z.p[1]; p2 = z.p[2]; p3 = z.p[3];
        cvToBezier(cvSegBasis(z), p0, p1, p2, p3);
        e1 = p3;
        flagsEnd = z.flags;
        colorEnd = z.color1;
    }
    float3 l0 = e0.xyz;
    float3 l1 = e1.xyz;
    float3 w0 = xformPoint(inst.modelRow0, inst.modelRow1, inst.modelRow2, l0);
    float3 w1 = xformPoint(inst.modelRow0, inst.modelRow1, inst.modelRow2, l1);
    // the radius under the instance's scale, measured across the strand
    float3 ld = l1 - l0;
    float ldl = length(ld);
    float3 across, across2;
    buildOnb(ldl > 1e-12 ? ld / ldl : float3(0.0, 1.0, 0.0), across, across2);
    float scale = length(xformDir(inst.modelRow0, inst.modelRow1, inst.modelRow2, across));
    float r0 = max(e0.w, 0.0) * scale;
    float r1 = max(e1.w, 0.0) * scale;
    // the strand parameter at the segment's ends (common.slang cvStrandRange)
    float2 range = float2(float((sgm.flags >> 2u) & 0x7FFFu), float((flagsEnd >> 17u) & 0x7FFFu)) * (1.0 / 32767.0);
    float uEnd = endSel == 0u ? u0 : u1;

    float3 wc = endSel == 0u ? w0 : w1;
    float rad = (endSel == 0u ? r0 : r1) * max(gRU.look.z, 0.0);
    float3 d = w1 - w0;
    float dl = length(d);
    d = dl > 1e-8 ? d / dl : float3(0.0, 1.0, 0.0);
    float3 V = towardEye(wc);
    float3 s = cross(d, V);
    float sl = length(s);
    if (sl < 1e-5) {
        float3 t, b;
        buildOnb(d, t, b);
        s = t;
    } else {
        s /= sl;
    }
    // at least half a pixel either side, so a thin strand never breaks into dots
    float dist = dot(gRU.eyeOrtho.xyz - wc, gRU.eyeOrtho.xyz - wc);
    float drawn = max(rad, 0.5 * worldPixel(sqrt(dist)));
    float share = saturate(rad / max(drawn, 1e-12));  // of what is drawn, how much the strand covers
    rad = drawn;
    float3 wp = wc + s * (side * rad);

    VsOut o;
    o.pos = mul(gRU.viewProj, float4(wp, 1.0));
    o.worldPos = wp;
    o.worldNormal = s * side;  // interpolates to s * across; fsRaster rounds it into a cylinder's normal
    o.uv = strandRootUv(instIdx, cvSegStrand(sgm), float2(0.5, lerp(range.x, range.y, uEnd)));
    o.vcolor = lerp(unpackVertexColor(sgm.color0), unpackVertexColor(colorEnd), uEnd);
    o.uv1 = o.uv;
    o.bary = float3(1.0 - uEnd, uEnd, 0.0);  // (.y = the segment's parameter, as a curve hit's bary.x)
    o.mask = share;
    o.instIdx = instIdx;
    o.localInst = iid | drawMarks();
    o.triIdx = seg * 6u;
    o.localPos = endSel == 0u ? l0 : l1;
    o.worldTangent = d;
    o.prim = PRIM_RIBBON;
#if LUNA_OUTLINE
    o.mark = gPush.mark;
#endif
    return o;
}

[shader("vertex")]
VsOut vsRibbon(uint vid : SV_VulkanVertexID, uint iid : SV_VulkanInstanceID) {
    return ribbonVertex(vid, iid);
}

// The shading normal: a ribbon's rounded across its width, else the interpolated vertex normal (flat if none).
float3 surfaceNormalWorld(VsOut i, float3 Vw) {
    float3 Nw = i.worldNormal;
    if (i.prim == PRIM_RIBBON) {
        float a2 = saturate(dot(Nw, Nw));
        float3 Vp = Vw - i.worldTangent * dot(Vw, i.worldTangent);
        float vl = length(Vp);
        Vp = vl > 1e-6 ? Vp / vl : Vw;
        return normalize(Nw + Vp * sqrt(1.0 - a2));
    }
    float nl = length(Nw);
    if (nl > 1e-6) return Nw / nl;
    return normalize(cross(ddx(i.worldPos), ddy(i.worldPos)));
}

// Studio 3-point light in view space (key upper left, subtle fill right, rim behind) over a calibrated linear
// hemisphere ambient so default clay/solid meshes show clear 3-value form contrast without washing out after sRGB/AgX.
float3 studioShade(float3 base, float rough, float3 Nv, float3 Vv, float rimStrength) {
    float3 key = normalize(float3(-0.55, 0.65, 0.52));
    float3 fill = normalize(float3(0.75, -0.10, 0.45));
    float3 rim = normalize(float3(0.15, 0.65, -0.75));
    float dk = saturate(dot(Nv, key));
    float df = saturate(dot(Nv, fill));
    float dr = saturate(dot(Nv, rim));
    float hemi = lerp(0.05, 0.16, Nv.y * 0.5 + 0.5);
    float3 H = normalize(key + Vv);
    float r = saturate(rough);
    float spec = pow(saturate(dot(Nv, H)), lerp(96.0, 12.0, r)) * lerp(0.18, 0.03, r);
    float fres = pow(1.0 - saturate(dot(Nv, Vv)), 4.0) * rimStrength;
    return base * (hemi + 0.52 * dk + 0.10 * df + 0.14 * dr) + spec + fres * 0.15;
}

// Solid's light on a surface of this colour: the studio, a MatCap, or none (Flat).
// The MatCap is a picture of a lit ball: the point of it that faces as the surface does, seen from the eye. The normal
// is read in the axes square to this pixel's own eye direction, not the view's: through a wide lens a ball at the
// picture's side shows the whole ball of the MatCap too. It tints the colour, as Blender's does.
float3 solidShade(float3 base, float rough, float3 Nv, float3 Vv) {
    if ((gRU.params.y & FLAG_FLAT) != 0u) return base;
    if (gRU.line.w == 0u) return studioShade(base, rough, Nv, Vv, gRU.tuning.w);
    float k = 1.0 / (1.0 + max(Vv.z, -0.999));
    float xy = -Vv.x * Vv.y * k;
    float2 p = float2(dot(float3(1.0 - Vv.x * Vv.x * k, xy, -Vv.x), Nv), dot(float3(xy, 1.0 - Vv.y * Vv.y * k, -Vv.y), Nv));
    // just inside the ball's edge, where the picture may already be mixed with what is round the ball. Luna loads
    // pictures bottom row first, so up on the ball is a greater v
    return base * gTextures[NonUniformResourceIndex(gRU.line.w - 1u)].SampleLevel(p * 0.496 + 0.5, 0.0).rgb;
}

// Barycentric edge factor (1 on an edge, 0 inside), width in pixels; a ribbon is all edge in wireframe, none in solid.
float edgeFactor(VsOut i, bool wireMode) {
    if (i.prim == PRIM_RIBBON) return wireMode ? 1.0 : 0.0;
    float3 bw = max(fwidth(i.bary), float3(1e-6));
    float3 a3 = smoothstep(float3(0.0), bw * max(gRU.tuning.y, 0.5), i.bary);
    return 1.0 - min(a3.x, min(a3.y, a3.z));
}

// Alpha-cut leaves etc. as the path tracer's traceClosest cuts them: a UDIM opacity by the tile the UV falls in
// (common.slang matSlotTex reads the material's tile table from gSvmData, binding 31, which the raster layout binds
// for its SVM material mode), not tile 1001 everywhere.
bool alphaCut(GpuMaterial mat, float2 uv) {
    float thresh = mat.sheenParams.z;
    if (thresh > 0.0 && mat.texIds1.y != TEX_NONE) {
        float2 ouv;
        uint otex = matSlotTex(mat.texIds1.y, mat.udimTables.x, uv, ouv);
        // the derivatives of the continuous UV: a tile's local UV jumps at its seam, which would pick a far mip there
        float4 ot = gTextures[NonUniformResourceIndex(otex)].SampleGrad(ouv, ddx(uv), ddy(uv));
        float alpha = mat.baseColorAlpha.a * (((mat.texIds1.z & 2u) != 0u) ? ot.r : ot.a);
        return alpha < thresh;
    }
    return false;
}

float ign(float2 p) {
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

// `ign`, moved on with each frame: a still's frames average what is dithered by it into its share.
float turnedIgn(float2 p) {
    return frac(ign(p) + float(gRU.line.y) * 0.75487767);
}

// Is the point cut away by the clipping region? Such a pixel is not drawn at all (no depth, no pick id), so what is
// behind it shows and is what a click picks, as Blender's.
bool clippedAway(float3 P) {
    [unroll]
    for (uint k = 0u; k < 6u; ++k) {
        if (dot(gRU.clip[k].xyz, P) + gRU.clip[k].w < 0.0) return true;
    }
    return false;
}

// How much of a clear surface Solid draws over what stands behind it: seen straight on, and at its rim.
static const float CLEAR_FILM = 0.12;
static const float CLEAR_RIM = 0.7;

// The see-through strands Solid always draws: a few drips are all there, a downpour is thinned.
static const uint SOLID_STRANDS = 64u;

// Is this pixel of a see-through strand or particle left out of Solid? Strands (rain, spray) go whole, by the strand: the
// fainter and the thinner on screen, the fewer are drawn, so rain reads as rain and the scene behind it stays in sight.
// Which ones never changes with the frame, so a pick finds the ones that show. Particles (mist, smoke) have a dither.
bool solidLeavesOut(VsOut i, GpuInstance inst, GpuMaterial mat) {
    if (mat.baseColorAlpha.a >= 0.999) return false;
    if (i.prim == PRIM_RIBBON) {
        uint strand = cvLoadBasisStrand(gCvSegments, instCurveBase(inst), i.triIdx / 6u) >> 2u;
        if (strand < SOLID_STRANDS) return false;
        return mat.baseColorAlpha.a * i.mask <= float((strand * 2654435769u) >> 16u) * (1.0 / 65536.0);
    }
    return i.vcolor.a < 0.999 && (gRU.params.y & FLAG_PICK) == 0u && i.vcolor.a <= turnedIgn(i.pos.xy);
}

// The Line Style's pass reads this frame's pick (line_pick.slang): z = material + 1, w = the normal in Solid too.
bool lineOn() {
    return gRU.line.x != 0u;
}

[shader("fragment")]
FsOut fsRaster(VsOut i) {
    if (clippedAway(i.worldPos)) discard;
    uint flags = gRU.params.y;
    bool wireMode = gRU.params.x == SHADE_WIRE;
    bool xray = wireMode && (flags & FLAG_XRAY) != 0u;

    GpuInstance inst = gInstances[i.instIdx];
    GpuMaterial mat = gMaterials[inst.materialIndex];

    float edge = edgeFactor(i, wireMode);
    if (xray && edge < 0.02) discard;

    // (not in X-ray: that shows every edge)
    if (!xray && alphaCut(mat, i.uv)) discard;
    if (!wireMode && solidLeavesOut(i, inst, mat)) discard;

    FsOut o;
    o.reflect = uint2(0u);
    o.depth = surfaceDepth(i);
    o.pick = uint4(inst.objectId, i.localInst, i.triIdx, 0u);

    if (wireMode) {
        float3 wc = gRU.wireColor.rgb;
        if (xray) {
            float a = edge * saturate(gRU.tuning.x);
            o.color = float4(wc * a, a);
        } else {
            o.color = float4(wc * edge, edge);  // faces stay clear (premultiplied) but hide the edges behind them
        }
        return o;
    }

    // View-space shading
    float3 Pv = mul(gRU.viewMat, float4(i.worldPos, 1.0)).xyz;
    float3 Vw = towardEye(i.worldPos);
    float3 Nw = surfaceNormalWorld(i, Vw);
    float3 Nv = normalize(mul(gRU.viewMat, float4(Nw, 0.0)).xyz);
    bool ortho = gRU.eyeOrtho.w > 0.5;
    float3 Vv = ortho ? float3(0.0, 0.0, 1.0) : normalize(-Pv);
    float side = dot(Nv, Vv) < 0.0 ? -1.0 : 1.0;
    Nv *= side;  // double-sided: back faces lit as seen

    float3 base;
    if ((flags & FLAG_SINGLE_COLOR) != 0u) {
        base = gRU.clayColor.rgb;
    } else {
        // the material's colour times the vertex displayColor (white unless the mesh authors one per vertex), as
        // Storm's solid view showed per-vertex displayColor
        // (Solid › Colour: one the view gives the mesh is instead of it; without a material, the mesh's own, as Rendered)
        bool given = (uint(inst.normalRow1.w + 0.5) & INST_FLAG_SOLID_COLOR) != 0u;
        bool own = given || inst.materialIndex == 0u;
        base = (own ? inst.displayColor.rgb : mat.baseColorAlpha.rgb) * i.vcolor.rgb;
        if (!own && (flags & FLAG_TEXTURED) != 0u && mat.texIds0.x != TEX_NONE) {
            float2 buv;
            uint btex = matSlotTex(mat.texIds0.x, mat.udimTables.w, i.uv, buv);
            // the derivatives of the continuous UV: a tile's local UV jumps at its seam, which would pick a far mip there
            base *= gTextures[NonUniformResourceIndex(btex)].SampleGrad(buv, ddx(i.uv), ddy(i.uv)).rgb;
        }
        if (!given && (own || (mat.texIds2.z & MAT2_COPY_TINT) != 0u)) {
            float4 tint = copyTint(inst);  // the colour this copy is given
            base = lerp(base, tint.rgb, tint.a);
        }
    }
    float3 lit = solidShade(base, mat.roughMetalIorSpec.x, Nv, Vv);

    if (i.prim != PRIM_RIBBON) lit *= saturate(i.mask);  // clay sculpt mask (1 - darken * mask), primvars:rostrumMaskShade
    if ((flags & FLAG_FLIPPED) != 0u && seenFromBack(i, inst, Vw)) lit = flippedRed(lit);

    if ((flags & FLAG_WIRE_OVERLAY) != 0u) {
        lit = lerp(lit, gRU.wireColor.rgb, edge * saturate(gRU.wireColor.a));
    }
    o.pick.w = packDecalNormal(Nw * side);  // toward the eye, as Material's: the decals' angle fade and the Line Style's creases
    if (lineOn()) o.pick.z = inst.materialIndex + 1u;
    float alpha = 1.0;
    if ((i.localInst & GLASS_BIT) != 0u) {
        // a clear material (a cornea, a lamp's glass, a bottle) shows what stands behind it, straight through: a film
        // of its own shaded colour, thicker toward the rim so its shape still reads. Opaque, it hid the thing inside.
        float turned = 1.0 - saturate(dot(Nv, Vv));
        float film = lerp(CLEAR_FILM, CLEAR_RIM, turned * turned);
        float4 behind = gSampledColor.Load(int3(int2(i.pos.xy), 0));
        lit = lerp(behind.rgb, lit, film);
        alpha = lerp(behind.a, 1.0, film);
    }
    o.color = float4(max(lit, float3(0.0)), alpha);
    return o;
}

// ---------------------------------------------------------------------------------------------------------------
// Material mode: Luna's own material (evaluateMaterial: textures + SVM graph + bump) and BSDF (evalBsdf), lit by the
// analytic lights (sampleAnalyticLight's representative sample, unshadowed) and the dome through split-sum IBL.
// ---------------------------------------------------------------------------------------------------------------

// Prefiltered dome radiance around world direction `dir` at GGX `roughness` (0 = the dome itself).
float3 envSpecular(float3 dir, float roughness) {
    if ((gRU.counts.w & ENV_PREFILTERED) == 0u) return evalDome(dir);
    float2 uv = dirToDomeUv(dir);
    float vBand = clamp(uv.y, 0.5 / float(ENV_H), 1.0 - 0.5 / float(ENV_H));
    float f = saturate(roughness) * 5.0;  // 0 .. 5: 0 = gDomeTex, 1..5 = bands 0..4
    float3 sharp = evalDome(dir);
    if (f <= 1.0) {
        float3 b0 = gEnvPre.SampleLevel(float2(uv.x, vBand / float(ENV_LEVELS)), 0.0).rgb;
        return lerp(sharp, b0, f);
    }
    float lf = min(f - 1.0, 3.999);
    uint lo = uint(floor(lf));
    float t = lf - float(lo);
    float3 a = gEnvPre.SampleLevel(float2(uv.x, (float(lo) + vBand) / float(ENV_LEVELS)), 0.0).rgb;
    float3 b = gEnvPre.SampleLevel(float2(uv.x, (float(lo + 1u) + vBand) / float(ENV_LEVELS)), 0.0).rgb;
    return lerp(a, b, t);
}

// Cosine-convolved dome irradiance / PI around `n` (the radiance a white Lambertian surface reflects).
float3 envDiffuse(float3 n) {
    if ((gRU.counts.w & ENV_PREFILTERED) == 0u) return evalDome(n) * 0.85;
    float2 uv = dirToDomeUv(n);
    float vBand = clamp(uv.y, 0.5 / float(ENV_H), 1.0 - 0.5 / float(ENV_H));
    return gEnvPre.SampleLevel(float2(uv.x, (float(ENV_DIFFUSE_BAND) + vBand) / float(ENV_LEVELS)), 0.0).rgb;
}

// Interleaved gradient noise (screen-stable dither for stochastic opacity).
// A surface rougher than this mirrors only the dome: a reflection that blurred is the dome's, near enough.
static const float REFLECT_ROUGH = 0.5;

// What fsReflect reads of a surface: how much it mirrors (0..1 a colour) and its roughness; 0 for next to nothing.
uint packReflect(float3 share, float roughness) {
    uint3 q = uint3(round(saturate(share) * 255.0));
    if (roughness >= REFLECT_ROUGH || all(q == uint3(0u))) return 0u;
    return q.x | (q.y << 8u) | (q.z << 16u) | (uint(round(saturate(roughness) * 255.0)) << 24u);
}

#include "raster_shadow.slang"
#include "raster_sky.slang"

// Whether the eye sees the back of this triangle: its corners' own order, carried by the normal rows alone, so a mirrored
// item (a negative scale) still shows its fronts. Strands have no back.
bool seenFromBack(VsOut i, GpuInstance inst, float3 Vw) {
    if (i.prim == PRIM_RIBBON) return false;
    uint at = inst.indexOffset + i.triIdx * 3u;
    float3 a = gVertices[inst.vertexOffset + gIndices[at]].pos;
    float3 b = gVertices[inst.vertexOffset + gIndices[at + 1u]].pos;
    float3 c = gVertices[inst.vertexOffset + gIndices[at + 2u]].pos;
    float3 n = xformDir(inst.normalRow0, inst.normalRow1, inst.normalRow2, cross(b - a, c - a));
    return dot(n, Vw) < 0.0;
}

// The flipped faces' red over a shaded colour, its light and dark kept (linear Rec.709).
float3 flippedRed(float3 lit) {
    float y = saturate(dot(lit, float3(0.2126, 0.7152, 0.0722)));
    return lerp(lit, float3(0.80, 0.03, 0.03) * (0.35 + 0.65 * sqrt(y)), 0.8);
}

// The raster fragment as the path tracer's HitSurface (reconstructHit's conventions: incoming = towards the eye,
// geomNormal / shadeNormal on the eye's side, frontFace = the triangle faces the eye).
HitSurface rasterHit(VsOut i, GpuInstance inst, float3 Vw, bool isFront) {
    HitSurface h = (HitSurface)0;
    float3 gn = normalize(cross(ddx(i.worldPos), ddy(i.worldPos)));
    if (i.prim == PRIM_RIBBON || any(isnan(gn))) gn = surfaceNormalWorld(i, Vw);
    if (dot(gn, Vw) < 0.0) gn = -gn;
    float3 sn = surfaceNormalWorld(i, Vw);
    if (dot(sn, gn) < 0.0) sn = -sn;
    h.pos = i.worldPos;
    h.prevPos = i.worldPos;
    h.localPos = i.localPos;
    h.incoming = Vw;
    h.geomNormal = gn;
    h.shadeNormal = sn;
    float3 T = i.worldTangent - sn * dot(i.worldTangent, sn);
    float tl = length(T);
    if (tl > 1e-5) {
        h.tangent = T / tl;
    } else {
        float3 b;
        buildOnb(sn, h.tangent, b);
    }
    h.uv = i.uv;
    h.uv1 = i.uv1;
    h.bary = (i.prim == PRIM_RIBBON) ? float2(i.bary.y, 0.0) : i.bary.yz;
    h.vertexColor = i.vcolor;
    h.t = length(gRU.eyeOrtho.xyz - i.worldPos);
    h.instanceIdx = i.instIdx;
    h.primIdx = (i.prim == PRIM_RIBBON) ? (i.triIdx / 6u) : i.triIdx;
    h.strandSeg = h.primIdx;
    h.strand = (i.prim == PRIM_RIBBON) ? cvLoadBasisStrand(gCvSegments, instCurveBase(inst), h.primIdx) >> 2u : 0u;
    h.strandU = h.bary.x;
    h.materialIdx = inst.materialIndex;
    h.objectId = inst.objectId & OBJ_ID_MASK;
    h.isHair = (inst.objectId & 0x80000000u) != 0u;
    h.isShadowCatcher = (inst.objectId & 0x40000000u) != 0u;
    h.isHoldout = (inst.objectId & OBJ_TAG_HOLDOUT) != 0u;
    h.frontFace = isFront;
    // the mesh's constant colour times its vertex colour (one of the two is white)
    h.displayColor = inst.displayColor.rgb * i.vcolor.rgb;
    return h;
}

// How far the bent ray goes on inside a clear thing before it leaves: this share of the picture's height, as large as the
// view shows it there (the pass knows no thickness). Seen straight on nothing moves; toward a rim it bends more and more.
static const float GLASS_DEEP = 0.25;

// The picture behind a clear surface along the bent ray `T`, blurred by its roughness as fsReflect blurs a mirror: one
// ray a frame, which the live view's and a still's mean make the blur. Premultiplied, a = 0 where nothing was drawn.
float4 pictureThrough(float3 P, float3 T, float roughness, float dist, float2 fragXY) {
    float2 jitter = frac(float2(ign(fragXY), ign(fragXY + float2(23.0, 47.0)))
                         + float(gRU.line.y) * float2(0.75487767, 0.56984029));
    float turn = jitter.y * 2.0 * PI;
    float3 side, up;
    buildOnb(T, side, up);
    float3 ray = normalize(T + (side * cos(turn) + up * sin(turn)) * (roughness * roughness * sqrt(jitter.x)));
    int2 dims = int2(int(gRU.params.z), int(gRU.params.w));
    float4 cp = mul(gRU.viewProj, float4(P + ray * (GLASS_DEEP * float(dims.y) * worldPixel(dist)), 1.0));
    int2 at = int2(fragXY);
    if (cp.w > 1e-6) at = int2((cp.xy / cp.w * 0.5 + 0.5) * float2(dims));
    return gSampledColor.Load(int3(clamp(at, int2(0, 0), dims - int2(1, 1)), 0));
}

[shader("fragment")]
FsOut fsMaterial(VsOut i, bool isFront : SV_IsFrontFace) {
    if (clippedAway(i.worldPos)) discard;
    GpuInstance inst = gInstances[i.instIdx];
    if (alphaCut(gMaterials[inst.materialIndex], i.uv)) discard;

    // A holdout (rostrumMatte = 1) cuts a transparent hole: colour 0, alpha 0, but its depth and pick stay, so it
    // still hides what is behind it (as the path tracer's camera rays end on it).
    if ((inst.objectId & OBJ_TAG_HOLDOUT) != 0u) {
        FsOut ho;
        ho.depth = surfaceDepth(i);
        ho.pick = uint4(inst.objectId, i.localInst, lineOn() ? inst.materialIndex + 1u : i.triIdx, 0u);
        ho.color = float4(0.0);
        ho.reflect = uint2(0u);
        return ho;
    }

    float3 Vw = towardEye(i.worldPos);
    HitSurface hit = rasterHit(i, inst, Vw, isFront);
    EvalMaterial m = evaluateMaterial(hit, true);

    // Cut-outs and partial opacity: a threshold cuts; below 1, a dither that a still's frames average into
    // that much of the surface. A strand thinner than the pixel it is drawn as counts for its share of it: distant rain
    // drawn a whole pixel wide stood as white dots.
    if (m.alphaThreshold > 0.0) {
        if (m.opacity < m.alphaThreshold) discard;
    } else if (m.opacity < 0.999 && (gRU.params.y & FLAG_PICK) == 0u) {
        if (m.opacity * (i.prim == PRIM_RIBBON ? i.mask : 1.0) <= turnedIgn(i.pos.xy)) discard;
    }

    // A film (bsdf.slang MAT_FILM) is what stands behind it, tinted, and its own light, below zero where it takes light away.
    if (m.film) {
        float4 behind = float4(0.0);
        if ((i.localInst & GLASS_BIT) != 0u) behind = gSampledColor.Load(int3(int2(i.pos.xy), 0));
        FsOut fo;
        fo.depth = surfaceDepth(i);
        fo.pick = uint4(inst.objectId, i.localInst, lineOn() ? inst.materialIndex + 1u : i.triIdx, 0u);
        float3 sum = behind.rgb * m.baseColor + m.emission;
        fo.color = float4(max(sum, float3(0.0)),
                          1.0 - saturate(dot(m.baseColor, float3(0.2126, 0.7152, 0.0722))) * (1.0 - saturate(behind.a)));
        fo.reflect = uint2(0u);
        return fo;
    }

    float3 N = m.normal;
    float NoV = saturate(dot(N, Vw));

    float3 Lo = m.emission * layersOver(m, Vw);

    // Direct: every analytic light, shadowed by its shadow map where it has one (raster_shadow.slang: PCSS, the light's
    // size sets the softness, as in Luna Path). An area light (rect, strip, disk, sphere, a sun with an angle) is
    // sampled where Luna Path samples it: 4 points of its own sampler's square, one in each quarter, moved per pixel and
    // per frame (the live view's and a still's mean turn them into the light's whole). Each quarter's point mirrors its
    // neighbour's, so what rises evenly across the light comes out right in every pixel of every frame; and the step a
    // frame is taken within the quarter: over the whole square 0.7549 was half a quarter again and again (0.255, 0.010,
    // 0.265 ...), so a still's 8 frames saw a narrow light at two places and kept the noise, a hatch 2 pixels wide on
    // whatever a rect light grazed (2026-12-24). One fixed point (its
    // centre) drew the edge where a one-sided strip stops lighting a wall as a curve, where Path's is straight (round
    // 28, the rim light past the box). A delta light takes its one sample.
    uint nl = min(gRU.counts.x, 256u);
    float2 lightJit = 0.5 * frac(float2(ign(i.pos.xy), ign(i.pos.xy + float2(23.0, 47.0)))
                                 + float(gRU.line.y) * float2(0.75487767, 0.56984029));
    for (uint li = 0u; li < nl; ++li) {
        if (asuint(gLights[li].posType.w) == LIGHT_EMISSIVE_MESH) continue;
        if (!lightReachesInstance(gLights[li], i.instIdx)) continue;  // (light linking, as Luna Path has it)
        float3 sum = float3(0.0);
        float taken = 4.0;
        float vis = -1.0;
        for (uint k = 0u; k < 4u; ++k) {
            float2 u = min(float2((k & 1u) != 0u ? 1.0 - lightJit.x : lightJit.x, (k & 2u) != 0u ? 1.0 - lightJit.y : lightJit.y),
                           float2(0.999999));
            LightSample ls;
            if (!sampleAnalyticLight(li, hit.pos, u, ls)) continue;
            if (ls.isDelta) taken = 1.0;
            // (a fibre scatters all round; a smooth coat still catches light its base's bumps turn from)
            bool reached = m.isHair || m.coatWeight > 1e-4 || dot(N, ls.dir) > 0.0;
            if (reached) {
                if (vis < 0.0) vis = ls.castShadow && shadowsOn()
                                     ? shadowVisibility(li, hit.pos, hit.geomNormal, hit.shadeNormal, ls.dir, i.pos.xy) : 1.0;
                if (vis <= 0.0) break;
                BsdfEval e = evalBsdf(m, Vw, ls.dir);
                float w = ls.isDelta ? 1.0 : 1.0 / max(ls.pdf, 1e-8);
                sum += (e.diffuse + e.specular) * ls.radiance * w;
            }
            if (ls.isDelta) break;
        }
        if (vis > 0.0) Lo += sum * (vis / taken);
    }

    // What it mirrors, for fsReflect: its coat's where that is the smoother, else its own.
    float3 F0d = dielectricF0(m);
    float3 F0 = lerp(F0d, m.baseColor, m.metallic);
    float2 ab = ggxSplitSum(NoV, m.roughness);
    float3 mirrors = F0 * ab.x + ab.y;
    float mirrorRough = m.roughness;

    float iblK = max(gRU.look.x, 0.0);

    // What a clear material lets through: all that its Fresnel doesn't mirror, in its colour. The picture behind it, and
    // the dome along the bent ray where nothing stands there; with no dome the backdrop itself (its alpha), never black.
    float alpha = 1.0;
    if (m.transmission > 0.0 && i.prim != PRIM_RIBBON) {
        float3 T = m.isThinWalled ? -Vw : refract(-Vw, N, 1.0 / max(m.ior, 1.0001));
        if (dot(T, T) < 1e-6) T = -Vw;
        float4 behind = float4(0.0);
        if ((i.localInst & GLASS_BIT) != 0u) behind = pictureThrough(hit.pos, T, m.roughness, hit.t, i.pos.xy);
        if (iblK > 0.0 && gCam.domeColorIntensity.w > 0.0)
            behind += float4(envSpecular(T, m.roughness) * iblK, 1.0) * (1.0 - saturate(behind.a));
        float mirrored = saturate(dot(mirrors, float3(0.2126, 0.7152, 0.0722)));
        float3 through = saturate(m.baseColor) * (m.transmission * (1.0 - m.metallic) * (1.0 - mirrored));
        Lo += behind.rgb * through;
        alpha = 1.0 - saturate(dot(through, float3(0.2126, 0.7152, 0.0722))) * (1.0 - saturate(behind.a));
    }

    // Dome: split-sum (prefiltered radiance x the GGX environment BRDF) and cosine irradiance.
    if (iblK > 0.0 && gCam.domeColorIntensity.w > 0.0) {
        float3 R = reflect(-Vw, N);
        SkyOpen sky = skyOpen(hit.pos, hit.geomNormal, N, R, m.roughness, i.pos.xy);
        float3 matteOpen = skyBounced(sky.diffuse, m.baseColor);
        float3 spec = envSpecular(R, m.roughness) * (F0 * ab.x + ab.y) * skyGloss(sky.gloss, m.roughness);
        float specAlbedo = dot(F0 * ab.x + ab.y, float3(0.2126, 0.7152, 0.0722));
        float dielectric = (1.0 - m.metallic) * (1.0 - m.transmission);
        float3 diff = envDiffuse(N) * matteOpen * m.baseColor * dielectric * (1.0 - saturate(specAlbedo * (1.0 - m.metallic)));
        float3 coat = float3(0.0);
        if (m.coatWeight > 0.0) {
            float2 cab = ggxSplitSum(NoV, m.coatRoughness);
            float cf = (m.coatIor - 1.0) / (m.coatIor + 1.0);
            cf *= cf;
            float coatShare = m.coatWeight * (cf * cab.x + cab.y);
            coat = envSpecular(R, m.coatRoughness) * (coatShare * skyGloss(sky.gloss, m.coatRoughness));
            if (m.coatRoughness < mirrorRough) {
                mirrors = float3(coatShare);
                mirrorRough = m.coatRoughness;
            }
            float tintK = m.coatWeight;
            spec *= lerp(float3(1.0), m.coatTint, tintK);
            diff *= lerp(float3(1.0), m.coatTint, tintK);
        }
        // the sheen keeps its share, what lies under it gets the rest (bsdf.slang sheenAlbedo)
        float sheen = m.sheenWeight * (m.sheenWeight > 0.0 ? sheenAlbedo(NoV, m.sheenRoughness) : 0.0);
        Lo += ((spec + diff + coat) * (1.0 - sheen) + envDiffuse(N) * matteOpen * m.sheenTint * sheen) * iblK;
    }

    FsOut o;
    o.reflect = uint2(0u);
    o.depth = surfaceDepth(i);
    // w: the smooth shading normal (facing the eye, as Cycles' Geometry Normal) for the deferred decals' angle fade
    bool hairInst = (inst.objectId & 0x80000000u) != 0u;
    uint pickW = hairInst ? 0u : packDecalNormal(hit.shadeNormal);
    o.pick = uint4(inst.objectId, i.localInst, lineOn() ? inst.materialIndex + 1u : i.triIdx, pickW);
    uint share = hairInst ? 0u : packReflect(mirrors, mirrorRough);
    if ((gRU.params.y & FLAG_FLIPPED) != 0u && seenFromBack(i, inst, Vw)) {
        Lo = flippedRed(Lo);
        alpha = 1.0;
        share = 0u;  // nothing mirrored over the red
    }
    if ((gRU.params.y & FLAG_WIRE_OVERLAY) != 0u) {  // the edges on top, as Solid's
        float edge = edgeFactor(i, false) * saturate(gRU.wireColor.a);
        Lo = lerp(Lo, gRU.wireColor.rgb, edge);
        alpha = lerp(alpha, 1.0, edge);
        if (edge > 0.5) share = 0u;
    }
    if (share != 0u) o.reflect = uint2(packDecalNormal(N), share);
    o.color = float4(max(Lo, float3(0.0)), alpha);
    return o;
}

// ---------------------------------------------------------------------------------------------------------------
// Prefiltered dome (compute, once per dome change): GGX-weighted bands + cosine irradiance into gEnvPreOut. Two
// dispatches (raster.rs record_prefilter): the mean band's rows, then the rest, which read it.
// ---------------------------------------------------------------------------------------------------------------

float2 hammersley(uint i, uint n) {
    return float2((float(i) + 0.5) / float(n), float(reversebits(i)) * 2.3283064365386963e-10);
}

// The dome's mean over atlas cell `cell`: bilinear reads two texels apart, so every texel of a 2:1 dome counts once.
float3 domeCellMean(uint2 cell) {
    float perCell = gCam.domeParams.w / float(ENV_H);
    uint taps = uint(clamp(perCell * 0.5, 1.0, 64.0));
    float3 sum = float3(0.0);
    for (uint y = 0u; y < taps; ++y)
        for (uint x = 0u; x < taps; ++x)
            sum += evalDomeUv((float2(cell) + (float2(float(x), float(y)) + 0.5) / float(taps)) / float2(float(ENV_W), float(ENV_H)));
    return sum / float(taps * taps);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csPrefilterEnv(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= ENV_W || tid.y >= ENV_H * ENV_LEVELS) return;
    uint band = tid.y / ENV_H;
    uint row = tid.y % ENV_H;
    float2 uv = float2((float(tid.x) + 0.5) / float(ENV_W), (float(row) + 0.5) / float(ENV_H));
    float3 N = domeUvToDir(uv);
    float3 T, B;
    buildOnb(N, T, B);
    float3 sum = float3(0.0);
    float wsum = 0.0;
    float rough = 0.2 * float(band + 1u);
    float a = rough * rough;
    if (band == ENV_MEAN_BAND) {
        sum = domeCellMean(uint2(tid.x, row));
        wsum = 1.0;
    } else if (band > 0u) {
        // Every wide lobe over ONE fixed set of world directions (the mean band's cells, each weighted by the lobe x its
        // solid angle, sin(theta)): every texel sums the same directions, so its value changes with N only through the
        // smooth lobe. 192 samples laid in each texel's own frame caught a studio sky's small bright softboxes in some
        // texels and missed them in the next, and the 128 x 64 map came out blotchy: the cosine band first (trials r3
        // 2026-12-17), then the GGX bands, white patches on a matte floor in Material (2026-12-23: 37 to 67 % off the
        // true mean, now about 2). Once per dome change: 8192 reads a texel.
        for (uint gy = 0u; gy < ENV_H; ++gy) {
            float v = (float(gy) + 0.5) / float(ENV_H);
            float cell = sin(v * PI);
            for (uint gx = 0u; gx < ENV_W; ++gx) {
                float c = dot(N, domeUvToDir(float2((float(gx) + 0.5) / float(ENV_W), v)));
                if (c > 0.0) {
                    float w = c * cell;
                    if (band != ENV_DIFFUSE_BAND) {  // GGX D at the half vector (V = N): NoH^2 = (1 + NoL) / 2
                        float d = 0.5 * (1.0 + c) * (a * a - 1.0) + 1.0;
                        w /= d * d;
                    }
                    sum += gEnvPreOut[uint2(gx, ENV_MEAN_BAND * ENV_H + gy)].rgb * w;
                    wsum += w;
                }
            }
        }
    } else {
        // the narrow lobe (a few cells wide): sampled in the dome itself, finely enough to find its small lights
        const uint SAMPLES = 1024u;
        for (uint s = 0u; s < SAMPLES; ++s) {
            float2 u = hammersley(s, SAMPLES);
            float cosT = sqrt((1.0 - u.x) / (1.0 + (a * a - 1.0) * u.x));
            float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
            float phi = TWO_PI * u.y;
            float3 H = T * (sinT * cos(phi)) + B * (sinT * sin(phi)) + N * cosT;
            float3 L = 2.0 * dot(N, H) * H - N;  // V = N (the split-sum's isotropic assumption)
            float NoL = dot(N, L);
            if (NoL > 0.0) {
                sum += evalDome(normalize(L)) * NoL;
                wsum += NoL;
            }
        }
    }
    gEnvPreOut[tid.xy] = float4(min(sum / max(wsum, 1e-6), float3(65000.0)), 1.0);  // (RGBA16F's top: a sun is never infinite)
}

// ---------------------------------------------------------------------------------------------------------------
// Subpass 1: deferred layers over the surfaces, reading depth-out / pick / colour back as input attachments.
// ---------------------------------------------------------------------------------------------------------------

struct DeferredOut {
    float4 pos : SV_Position;
    nointerpolation uint item : TEXCOORD0;
};

// Pixel -> NDC (row 0 = NDC y -1, as every Luna target) -> world, at Vulkan depth z.
float3 pixelToWorld(float2 fragXY, float z) {
    float2 ndc = float2(fragXY.x / float(gRU.params.z), fragXY.y / float(gRU.params.w)) * 2.0 - 1.0;
    float4 w = mul(gRU.invViewProj, float4(ndc, z, 1.0));
    return w.xyz / w.w;
}

// The eye ray through a pixel: origin (on the near plane for orthographic) and direction.
void pixelRay(float2 fragXY, out float3 ro, out float3 rd) {
    float3 pn = pixelToWorld(fragXY, 0.0);
    float3 pf = pixelToWorld(fragXY, 1.0);
    rd = normalize(pf - pn);
    ro = gRU.eyeOrtho.w > 0.5 ? pn : gRU.eyeOrtho.xyz;
}

// Screen rectangle (2 triangles) around a world box's 8 corners; full screen when any corner is behind the eye.
float4 boxRectCorner(float3 bmin, float3 bmax, uint c) {
    float2 lo = float2(1e30);
    float2 hi = float2(-1e30);
    bool behind = false;
    [unroll]
    for (uint k = 0u; k < 8u; ++k) {
        float3 p = float3((k & 1u) != 0u ? bmax.x : bmin.x, (k & 2u) != 0u ? bmax.y : bmin.y, (k & 4u) != 0u ? bmax.z : bmin.z);
        float4 cp = mul(gRU.viewProj, float4(p, 1.0));
        if (cp.w <= 1e-5) {
            behind = true;
        } else {
            float2 n = cp.xy / cp.w;
            lo = min(lo, n);
            hi = max(hi, n);
        }
    }
    if (behind) {
        lo = float2(-1.0);
        hi = float2(1.0);
    }
    lo = clamp(lo, float2(-1.0), float2(1.0));
    hi = clamp(hi, float2(-1.0), float2(1.0));
    float2 q = float2((c == 1u || c == 4u || c == 5u) ? hi.x : lo.x, (c == 2u || c == 3u || c == 5u) ? hi.y : lo.y);
    return float4(q, 0.0, 1.0);
}

// Full-screen triangle (3 vertices).
[shader("vertex")]
DeferredOut vsFullscreen(uint vid : SV_VulkanVertexID) {
    float2 p = float2(float((vid << 1u) & 2u), float(vid & 2u));
    DeferredOut o;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.item = 0u;
    return o;
}

// Material mode: the dome behind everything (where nothing was drawn), as the path tracer's camera rays see it.
[shader("fragment")]
float4 fsBackground(DeferredOut i) : SV_Target0 {
    float d = gInDepth.SubpassLoad();
    if (d < 1.0) discard;
    float3 ro, rd;
    pixelRay(i.pos.xy, ro, rd);
    return float4(seenSky(rd), 1.0);
}

// A decal's box corners in world (inverse of its world -> box rows).
void decalWorldBounds(GpuDecal dc, out float3 bmin, out float3 bmax) {
    float3x3 A = float3x3(dc.toBox0.xyz, dc.toBox1.xyz, dc.toBox2.xyz);
    float3 t = float3(dc.toBox0.w, dc.toBox1.w, dc.toBox2.w);
    float3x3 Ai = inverse3x3(A);
    bmin = float3(1e30);
    bmax = float3(-1e30);
    [unroll]
    for (uint k = 0u; k < 8u; ++k) {
        float3 b = float3((k & 1u) != 0u ? 0.5 : -0.5, (k & 2u) != 0u ? 0.5 : -0.5, (k & 4u) != 0u ? 0.5 : -0.5);
        float3 w = mul(Ai, b - t);
        bmin = min(bmin, w);
        bmax = max(bmax, w);
    }
}

float3x3 inverse3x3(float3x3 m) {
    float3 a = m[0];
    float3 b = m[1];
    float3 c = m[2];
    float3 r0 = cross(b, c);
    float3 r1 = cross(c, a);
    float3 r2 = cross(a, b);
    float det = dot(a, r0);
    float inv = abs(det) > 1e-20 ? 1.0 / det : 0.0;
    // rows of the inverse's transpose are r0, r1, r2: inverse = transpose([r0; r1; r2]) / det
    return transpose(float3x3(r0, r1, r2)) * inv;
}

// One decal per instance (6 vertices: its box's screen rectangle).
[shader("vertex")]
DeferredOut vsDecal(uint vid : SV_VulkanVertexID, uint iid : SV_VulkanInstanceID) {
    uint di = gPush.firstInstance + iid;
    float3 bmin, bmax;
    decalWorldBounds(gDecals[di], bmin, bmax);
    DeferredOut o;
    o.pos = boxRectCorner(bmin, bmax, vid % 6u);
    o.item = di | ((gPush.shadowLayer & 1u) != 0u ? GLASS_BIT : 0u);
    return o;
}

// A deferred decal, against Luna's depth: the pixel's point taken into the decal's
// box; inside, its picture laid over the lit colour as lit as the surface reads, faded by the surface's angle to the
// decal's facing ((cos - cosA) k, clamped), times opacity and the picture's alpha. Targets: only those objects.
// Surfaces only: never hair / curves, so a decal's own guide cage
// (its box edges and arrow, drawn as curves in the view) never takes its picture. The fade reads the surface's smooth
// shading normal from the pick target's w (fsMaterial): a normal rebuilt from depth
// derivatives is one flat normal a triangle (the fade band cut a curved surface into triangle-shaped steps) and is
// undefined in a quad whose neighbours were discarded (speckle along silhouettes and target edges).
[shader("fragment")]
float4 fsDecal(DeferredOut i) : SV_Target0 {
    float d = gInDepth.SubpassLoad();
    if (d >= 1.0) discard;
    GpuDecal dc = gDecals[i.item & ~GLASS_BIT];
    uint tex = dc.meta.x;
    if (tex == TEX_NONE) discard;
    uint4 pk = gInPick.SubpassLoad();
    if ((pk.x & 0x80000000u) != 0u) discard;  // hair / curves (the decal's own cage among them): not a surface
    // the glass's turn: every other surface has its picture already
    if ((i.item & GLASS_BIT) != 0u && (pk.y & GLASS_BIT) == 0u) discard;
    uint nt = min(dc.meta.y, 4u);
    if (nt > 0u) {
        uint obj = pk.x & OBJ_ID_MASK;
        bool hitT = false;
        [unroll]
        for (uint k = 0u; k < 4u; ++k) {
            if (k < nt && dc.targets[k] == obj) hitT = true;
        }
        if (!hitT) discard;
    }
    float3 P = pixelToWorld(i.pos.xy, d);
    float3 b = float3(dot(dc.toBox0.xyz, P) + dc.toBox0.w, dot(dc.toBox1.xyz, P) + dc.toBox1.w, dot(dc.toBox2.xyz, P) + dc.toBox2.w);
    if (any(abs(b) > float3(0.5))) discard;
    float3 n;
    bool hasN = unpackDecalNormal(pk.w, n);
    if (!hasN) n = dc.facingCosA.xyz;  // no normal written there: taken as facing it (no fade)
    float fadeK = dc.params.y;
    float fade = fadeK == 0.0 ? 1.0 : saturate((dot(n, dc.facingCosA.xyz) - dc.facingCosA.w) * fadeK);
    // Luna loads pictures flipped (USD's v = 0 at the bottom row): the box's top (+y) is v = 1.
    float4 pic = gTextures[NonUniformResourceIndex(tex)].SampleLevel(float2(b.x + 0.5, b.y + 0.5), 0.0);
    float a = saturate(pic.a * saturate(dc.params.x) * fade);
    float4 c = gInColor.SubpassLoad();
    // Multiply (decalBlend): the lit colour x lerp(1, picture, cover), as the base colour is multiplied
    // (light is linear in the base colour, so multiplying the lit colour is the same picture)
    if (dc.params.z > 0.5) return float4(c.rgb * lerp(float3(1.0), pic.rgb, a), c.a);
    if (gRU.params.x == SHADE_SOLID) {  // the picture's own colour under Solid's light, whatever colour lies under it
        float3 Nv = normalize(mul(gRU.viewMat, float4(n, 0.0)).xyz);
        float3 Vv = normalize(mul(gRU.viewMat, float4(towardEye(P), 0.0)).xyz);
        return float4(lerp(c.rgb, solidShade(pic.rgb, 0.6, Nv, Vv), a), c.a);
    }
    // as lit as the surface reads; under the sky or the studio alone, the light that falls there, so a label on black
    // paint isn't black
    float shade = clamp(dot(c.rgb, float3(0.2126, 0.7152, 0.0722)) * 2.0, 0.0, 8.0);
    if (gRU.counts.x == 0u && gCam.domeColorIntensity.w > 0.0)
        shade = dot(envDiffuse(n) * skyBounced(skyOpen(P, n, n, n, 1.0, i.pos.xy).diffuse, pic.rgb), float3(0.2126, 0.7152, 0.0722))
                * max(gRU.look.x, 0.0);
    return float4(lerp(c.rgb, pic.rgb * shade, a), c.a);
}

// One VDB volume per instance (6 vertices: its bounds' screen rectangle).
[shader("vertex")]
DeferredOut vsVolume(uint vid : SV_VulkanVertexID, uint iid : SV_VulkanInstanceID) {
    uint vi = gPush.firstInstance + iid;
    GpuVolume v = gVolumes[vi];
    DeferredOut o;
    o.pos = boxRectCorner(v.bboxMinDens.xyz, v.bboxMaxMaxExt.xyz, vid % 6u);
    o.item = vi;
    return o;
}

// The VDB proxy: a short fixed-step march through the grid (density, flame) up to the surface in front, lit by the
// dome's irradiance (or a grey sky) plus emission; and the bounds' edges as a faint grid so an empty or thin volume
// can still be found. Premultiplied, blended over the surfaces. Rendered mode traces the full heterogeneous volume.
[shader("fragment")]
float4 fsVolume(DeferredOut i) : SV_Target0 {
    GpuVolume v = gVolumes[i.item];
    float3 ro, rd;
    pixelRay(i.pos.xy, ro, rd);
    float3 bmin = v.bboxMinDens.xyz;
    float3 bmax = v.bboxMaxMaxExt.xyz;
    float3 invDir = 1.0 / select(abs(rd) > 1e-6, rd, float3(1e-6));
    float t0, t1;
    if (!intersectAabb(ro, invDir, bmin, bmax, t0, t1)) discard;
    float d = gInDepth.SubpassLoad();
    if (d < 1.0) {
        float3 P = pixelToWorld(i.pos.xy, d);
        t1 = min(t1, dot(P - ro, rd));
    }
    // only the stretch of the ray inside the clipping region
    [unroll]
    for (uint ck = 0u; ck < 6u; ++ck) {
        float along = dot(gRU.clip[ck].xyz, rd);
        float at = dot(gRU.clip[ck].xyz, ro) + gRU.clip[ck].w;
        if (along > 1e-9) t0 = max(t0, -at / along);
        else if (along < -1e-9) t1 = min(t1, -at / along);
        else if (at < 0.0) discard;
    }
    if (t1 <= t0) discard;

    const uint STEPS = 48u;
    float dt = (t1 - t0) / float(STEPS);
    float jitter = ign(i.pos.xy);
    float densScale = max(v.bboxMinDens.w, 0.0);
    float3 ambient = (gCam.domeColorIntensity.w > 0.0) ? envDiffuse(float3(0.0, 1.0, 0.0)) : float3(0.8);
    // (its middle's sky for all of it along the ray)
    if (gCam.domeColorIntensity.w > 0.0) ambient *= skyOpenAir(ro + rd * (0.5 * (t0 + t1)), i.pos.xy);
    float3 scatter = v.colorAniso.rgb * ambient;
    // a blackbody (a negative strength): sigma T^4 in one colour, the whole fire's (volume_grids.h Loaded::hue)
    bool fire = v.emitColorStr.w < 0.0;
    float3 emit = v.emitColorStr.rgb * (fire ? -v.emitColorStr.w * 1.8049358e-2 : v.emitColorStr.w);
    float T = 1.0;
    float3 L = float3(0.0);
    for (uint s = 0u; s < STEPS && T > 0.01; ++s) {
        float3 p = ro + rd * (t0 + (float(s) + jitter) * dt);
        float2 g = fire ? sampleVolumeFire(v, p, true) : sampleVolumeGrid(v, p);
        float sigma = g.x * densScale;
        if (sigma <= 0.0 && g.y <= 0.0) continue;
        float a = 1.0 - exp(-sigma * dt);
        L += T * (scatter * a + emit * g.y * dt);
        T *= 1.0 - a;
    }

    // the bounds' edges where the ray enters: near two faces at once
    float gridA = 0.0;
    float gOp = saturate(gRU.look.w);
    if (gOp > 0.0) {
        float3 pe = ro + rd * t0;
        float3 ext = max(bmax - bmin, float3(1e-5));
        float3 f = (pe - bmin) / ext;
        float3 dd = min(f, 1.0 - f) * ext;
        float px = 1.5 * worldPixel(t0);
        float3 near = step(dd, float3(px));
        if (near.x + near.y + near.z >= 2.0) gridA = gOp;
    }
    float alpha = saturate(1.0 - T);
    float3 col = L + gRU.wireColor.rgb * gridA * (1.0 - alpha);
    alpha = saturate(alpha + gridA * (1.0 - alpha));
    return float4(col, alpha);
}

// ---------------------------------------------------------------------------------------------------------------
// Post-subpass Material-mode GTAO + screen-space contact shadows (fsGtao).
// Reads the finished depth-out and pick attachments as sampled images (Texture2D::Load, no sampler needed so
// R32_SFLOAT / RGBA32UI work on every Vulkan 1.3 GPU) and multiplies color.rgb (BlendMode::Multiply, alpha kept).
// ---------------------------------------------------------------------------------------------------------------

float3 loadViewPos(int2 px, float d) {
    float3 wp = pixelToWorld(float2(px) + 0.5, d);
    return mul(gRU.viewMat, float4(wp, 1.0)).xyz;
}

// ---- Reflections in the picture (fsReflect), before the occlusion pass: a smooth surface (still water, a wet floor, a
// mirror) shows what stands in the way of the dome it mirrored. Without it a lake seen from its shore was as white as
// the sky at the horizon, for a mirrored ray that ends on a mountain took the dome behind the mountain. The mirrored ray
// is followed over the finished depth in the picture's own space (a straight line there, its depth too); where it goes
// behind a surface, that pixel's colour takes the dome's place. What the picture doesn't hold (past its border, behind a
// nearer thing, a side turned away) stays the dome's, as Eevee's screen tracing falls back to its probe.

// Is the ray behind what the picture shows, at `s` of its way from `a` to `b` (picture 0..1, depth)?
bool behindPicture(float3 a, float3 b, float s, int2 dims, out int2 at, out float seen, out float ray) {
    float3 p = lerp(a, b, s);
    at = clamp(int2(p.xy * float2(dims)), int2(0, 0), dims - int2(1, 1));
    seen = gSampledDepth.Load(int3(at, 0));
    ray = p.z;
    return seen < 1.0 && ray > seen;
}

[shader("fragment")]
float4 fsReflect(DeferredOut i) : SV_Target0 {
    int2 dims = int2(int(gRU.params.z), int(gRU.params.w));
    int2 px = clamp(int2(i.pos.xy), int2(0, 0), dims - int2(1, 1));
    uint2 target = gSampledReflect.Load(int3(px, 0));
    float3 N;
    if (target.y == 0u || !unpackDecalNormal(target.x, N)) return float4(0.0);
    float d = gSampledDepth.Load(int3(px, 0));
    if (d >= 1.0) return float4(0.0);
    float3 share = float3(float(target.y & 0xFFu), float((target.y >> 8u) & 0xFFu), float((target.y >> 16u) & 0xFFu)) / 255.0;
    float rough = float(target.y >> 24u) / 255.0;

    float3 P = pixelToWorld(float2(px) + 0.5, d);
    float3 V = towardEye(P);
    float3 R = reflect(-V, N);
    // a mirrored ray turned back at the eye meets sides the picture doesn't show
    float keep = (1.0 - smoothstep(0.3, REFLECT_ROUGH, rough)) * (1.0 - smoothstep(0.25, 0.75, dot(R, V)));
    if (keep <= 0.0) return float4(0.0);
    float3 dome = max(gRU.look.x, 0.0) > 0.0 && gCam.domeColorIntensity.w > 0.0 ? envSpecular(R, rough) * gRU.look.x : float3(0.0);

    // a rough surface's rays spread: one a frame, the live view's and a still's mean make them the blur
    float2 jitter = frac(float2(ign(float2(px)), ign(float2(px) + float2(23.0, 47.0)))
                         + float(gRU.line.y) * float2(0.75487767, 0.56984029));
    float spread = rough * rough;
    float turn = jitter.y * 2.0 * PI;
    float3 side = normalize(cross(abs(R.y) < 0.9 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0), R));
    float3 ray = normalize(R + (side * cos(turn) + cross(R, side) * sin(turn)) * spread * sqrt(jitter.x));

    // the ray's two ends in the picture: where it leaves the surface, and where it goes on without end (or, coming
    // toward the eye's plane or in a view without perspective, where it stops)
    bool ortho = gRU.eyeOrtho.w > 0.5;
    float viewDist = ortho ? 1.0 : length(gRU.eyeOrtho.xyz - P);
    float4 from = mul(gRU.viewProj, float4(P + N * worldPixel(viewDist), 1.0));
    float4 way = mul(gRU.viewProj, float4(ray, 0.0));
    float4 end;
    if (ortho) {
        end = from + way * (4.0 / max(max(abs(way.x), abs(way.y)), 1e-6));
    } else if (way.w > 1e-4) {
        end = way;
    } else {
        end = from + way * (0.95 * from.w / max(-way.w, 1e-4));
    }
    if (from.w <= 1e-6 || end.w <= 1e-6) return float4(0.0);
    float3 a = float3(from.xy / from.w * 0.5 + 0.5, from.z / from.w);
    float3 b = float3(end.xy / end.w * 0.5 + 0.5, end.z / end.w);
    // no farther than the picture's border
    float2 step2 = b.xy - a.xy;
    float reach = 1.0;
    for (int k = 0; k < 2; ++k) {
        if (abs(step2[k]) > 1e-7) reach = min(reach, ((step2[k] > 0.0 ? 1.0 : 0.0) - a[k]) / step2[k]);
    }
    float pixels = length(step2 * float2(dims)) * reach;
    if (!(pixels > 1.0)) return float4(0.0);

    // short steps near the surface, longer farther on; found behind, the place between the last two by halves
    const int STEPS = 48;
    int2 at;
    float seen, own;
    float before = 0.0;
    bool front = false;
    for (int k = 0; k < STEPS; ++k) {
        float t = k == STEPS - 1 ? 1.0 : (float(k) + 0.25 + 0.75 * jitter.x) / float(STEPS);  // the last at the very end: far hills
        float s = reach * max(t * sqrt(t), float(k + 1) / pixels);
        if (s > reach) break;
        if (!behindPicture(a, b, s, dims, at, seen, own)) {
            front = true;
            before = s;
            continue;
        }
        if (!front) continue;
        float lo = before, hi = s;
        for (int h = 0; h < 8; ++h) {
            float mid = 0.5 * (lo + hi);
            if (behindPicture(a, b, mid, dims, at, seen, own)) hi = mid; else lo = mid;
        }
        behindPicture(a, b, hi, dims, at, seen, own);
        // it went through the surface there, or only behind a nearer thing's edge
        float seenAt = -loadViewPos(at, seen).z, ownAt = -loadViewPos(at, own).z;
        if (own < 1.0 && ownAt - seenAt < 0.03 * (ortho ? 10.0 : abs(ownAt)) + 0.02) {
            float2 uv = (float2(at) + 0.5) / float2(dims);
            float2 inside = smoothstep(float2(0.0), float2(0.06), min(uv, 1.0 - uv));
            float3 hit = gSampledColor.Load(int3(at, 0)).rgb;
            // (the dome as fsMaterial put it in: less where the sky is hidden; never more than is there)
            dome *= skyGloss(skyOpen(P, N, N, R, rough, i.pos.xy).gloss, rough);
            float3 more = share * (hit - dome) * (keep * inside.x * inside.y);
            return float4(max(more, -max(gSampledColor.Load(int3(px, 0)).rgb, float3(0.0))), 0.0);
        }
        front = false;
    }
    return float4(0.0);
}

// ---- Solid's Cavity (fsCavity): ridges lighter, valleys darker, from how the finished picture's normals turn from pixel
// to pixel. (Standard: Blender's Workbench reads its curvature from the normal picture the same way.) A triangle's own
// derivatives, read before, are carried past its edges: one much thinner than a pixel took a turn no surface has, and
// drew a full-dark dot; rows of them stood on smooth clay. Multiplies the colour (a ridge adds no light: over a thin tube
// that drew near-black paint as mid grey).

// The view normal and the distance of a neighbour on the same surface; false: another thing's, a farther fold's, none.
bool cavityNeighbour(int2 at, int2 dims, uint4 own, float ownZ, float reach, out float3 n) {
    n = float3(0.0);
    if (at.x < 0 || at.y < 0 || at.x >= dims.x || at.y >= dims.y) return false;
    uint4 pk = gSampledPick.Load(int3(at, 0));
    float3 nw;
    if (pk.x != own.x || pk.y != own.y || !unpackDecalNormal(pk.w, nw)) return false;
    if (abs(loadViewPos(at, gSampledDepth.Load(int3(at, 0))).z - ownZ) > reach) return false;
    n = mul(gRU.viewMat, float4(nw, 0.0)).xyz;
    return true;
}

[shader("fragment")]
float4 fsCavity(DeferredOut i) : SV_Target0 {
    int2 dims = int2(int(gRU.params.z), int(gRU.params.w));
    int2 px = clamp(int2(i.pos.xy), int2(0, 0), dims - int2(1, 1));
    float d = gSampledDepth.Load(int3(px, 0));
    uint4 pk = gSampledPick.Load(int3(px, 0));
    float3 Nw;
    if (d >= 1.0 || (pk.x & (OBJ_TAG_HOLDOUT | 0x80000000u)) != 0u || !unpackDecalNormal(pk.w, Nw)) return float4(1.0);
    float3 Pv = loadViewPos(px, d);
    float3 Nv = normalize(mul(gRU.viewMat, float4(Nw, 0.0)).xyz);
    float3 Vv = gRU.eyeOrtho.w > 0.5 ? float3(0.0, 0.0, 1.0) : normalize(-Pv);
    // faded out toward a silhouette: the turn there is the outline's, and drew a line round everything
    float seen = smoothstep(0.25, 0.6, dot(Nv, Vv));
    if (seen <= 0.0) return float4(1.0);
    float reach = 8.0 * worldPixel(length(Pv));  // (seen as steeply as 0.25, a surface goes 4 pixels away in one)
    float up = loadViewPos(px + int2(0, 1), d).y > Pv.y ? 1.0 : -1.0;  // which way the next row lies in the view
    float turn = 0.0;  // over a pixel along x and along y: 1 / the radius on a ball, in pixels, on each
    for (int a = 0; a < 2; ++a) {
        int2 step1 = a == 0 ? int2(1, 0) : int2(0, 1);
        float way = a == 0 ? 1.0 : up;
        float sum = 0.0, count = 0.0;
        for (int side = -1; side <= 1; side += 2) {
            float3 n;
            if (!cavityNeighbour(px + step1 * side, dims, pk, Pv.z, reach, n)) continue;
            sum += (n[a] - Nv[a]) * float(side) * way;
            count += 1.0;
        }
        if (count > 0.0) turn += sum / count;
    }
    float k = 0.5 * turn * 8.0 * gRU.tuning.z * seen;
    float shade = 1.0 - saturate(-k) * 0.6 + saturate(k) * 0.35;
    return float4(shade, shade, shade, 1.0);
}

float gtaoSliceIntegral(float h1, float h2, float n) {
    float cosN = cos(n);
    float sinN = sin(n);
    float a = -cos(2.0 * h1 - n) + cosN + 2.0 * h1 * sinN;
    float b = -cos(2.0 * h2 - n) + cosN + 2.0 * h2 * sinN;
    float norm = max(cosN + n * sinN, 1e-4);
    return saturate((0.25 * (a + b)) / norm);
}

[shader("fragment")]
float4 fsGtao(DeferredOut i) : SV_Target0 {
    float strength = saturate(gRU.tuning.z);
    if (strength <= 0.0) return float4(1.0);

    int2 dims = int2(int(gRU.params.z), int(gRU.params.w));
    if (dims.x <= 0 || dims.y <= 0) return float4(1.0);
    int2 px = clamp(int2(i.pos.xy), int2(0, 0), dims - int2(1, 1));

    float d = gSampledDepth.Load(int3(px, 0));
    if (d >= 1.0) return float4(1.0);
    uint4 pk = gSampledPick.Load(int3(px, 0));
    // Skip holdouts and hair ribbons (hair writes pick.w = 0 and would self-occlude darkly at sub-pixel width).
    if ((pk.x & (OBJ_TAG_HOLDOUT | 0x80000000u)) != 0u) return float4(1.0);

    float3 P = pixelToWorld(float2(px) + 0.5, d);
    float3 Pv = mul(gRU.viewMat, float4(P, 1.0)).xyz;
    bool ortho = gRU.eyeOrtho.w > 0.5;
    float3 Vv = ortho ? float3(0.0, 0.0, 1.0) : normalize(-Pv);

    float3 Nw = float3(0.0);
    float3 Nv;
    bool hasN = unpackDecalNormal(pk.w, Nw);
    if (hasN) {
        Nv = normalize(mul(gRU.viewMat, float4(Nw, 0.0)).xyz);
    } else {
        // Depth-derived fallback picking the closer neighbor on each axis to avoid silhouette bleeding.
        int2 pxR = min(px + int2(1, 0), dims - int2(1, 1));
        int2 pxL = max(px - int2(1, 0), int2(0, 0));
        int2 pxU = min(px + int2(0, 1), dims - int2(1, 1));
        int2 pxD = max(px - int2(0, 1), int2(0, 0));
        float3 dR = loadViewPos(pxR, gSampledDepth.Load(int3(pxR, 0))) - Pv;
        float3 dL = Pv - loadViewPos(pxL, gSampledDepth.Load(int3(pxL, 0)));
        float3 dU = loadViewPos(pxU, gSampledDepth.Load(int3(pxU, 0))) - Pv;
        float3 dD = Pv - loadViewPos(pxD, gSampledDepth.Load(int3(pxD, 0)));
        float3 dx = abs(dR.z) < abs(dL.z) ? dR : dL;
        float3 dy = abs(dU.z) < abs(dD.z) ? dU : dD;
        float3 c = cross(dx, dy);
        float cl = length(c);
        if (cl <= 1e-8) return float4(1.0);
        Nv = c / cl;
    }
    if (dot(Nv, Vv) < 0.0) {
        Nv = -Nv;
        Nw = -Nw;
    }

    float viewDist = ortho ? 2.0 : max(-Pv.z, 0.05);
    float worldRadius = clamp(viewDist * 0.12, 0.12, 2.0);
    // the sky's own shadow already darkens all that its maps can show: only the finer nooks are left to this pass
    float contactRadius = worldRadius;
    worldRadius = skyShadeReach(P, worldRadius);
    float invR2 = 1.0 / max(worldRadius * worldRadius, 1e-6);
    float pxSize = max(worldPixel(viewDist), 1e-5);
    float pxRadius = clamp(worldRadius / pxSize, 4.0, 48.0);

    // Horizon-based GTAO across 6 rotated slices x 4 steps each way.
    const uint DIRS = 6u;
    const uint STEPS = 4u;
    // The noise turns with the frame, as the shadow filter's and the area lights' do: the live view's and a still's mean
    // make it the smooth shade it stands for. The same noise in every frame was still there in the mean: a woven
    // pattern in the shade beside a chair's leg, stripes along a thin rail.
    float rot = frac(ign(float2(px)) + float(gRU.line.y) * 0.75487767) * PI;
    float jitter = frac(ign(float2(px) + float2(17.0, 31.0)) + float(gRU.line.y) * 0.56984029);
    float aoSum = 0.0;
    float wSum = 0.0;

    for (uint di = 0u; di < DIRS; ++di) {
        float phi = rot + (PI * float(di)) / float(DIRS);
        float2 omega = float2(cos(phi), sin(phi));
        // Slice basis in view space (screen X/Y match view X/Y because row 0 is NDC y = -1).
        float3 dirV = float3(omega.x, omega.y, 0.0);
        float3 orthoDirV = dirV - Vv * dot(dirV, Vv);
        float3 axisV = cross(dirV, Vv);
        float axisLen = length(axisV);
        if (axisLen <= 1e-5) continue;
        axisV /= axisLen;
        float3 projN = Nv - axisV * dot(Nv, axisV);
        float projNLen = length(projN);
        if (projNLen <= 1e-5) continue;
        float3 orthoN = projN / projNLen;
        float cosN = clamp(dot(orthoN, Vv), -1.0, 1.0);
        float sgn = dot(orthoN, orthoDirV) < 0.0 ? -1.0 : 1.0;
        float nAng = sgn * acos(cosN);

        // Initialize horizons at the surface tangent so grazing pixels stay unoccluded.
        float hLo = nAng - 0.5 * PI;
        float hHi = nAng + 0.5 * PI;
        float maxCosP = -1.0;
        float maxCosN = -1.0;
        bool foundP = false;
        bool foundN = false;

        for (uint si = 1u; si <= STEPS; ++si) {
            float t = (float(si) - 0.5 + 0.5 * jitter) / float(STEPS);
            float stepPx = max(1.0, t * t * pxRadius);
            int2 off = int2(round(omega * stepPx));
            if (off.x == 0 && off.y == 0) continue;

            // +dir
            int2 spP = px + off;
            if (spP.x >= 0 && spP.y >= 0 && spP.x < dims.x && spP.y < dims.y) {
                float sd = gSampledDepth.Load(int3(spP, 0));
                if (sd < 1.0) {
                    float3 delta = loadViewPos(spP, sd) - Pv;
                    float dist2 = dot(delta, delta);
                    if (dist2 > 1e-8 && dist2 < worldRadius * worldRadius * 2.25) {
                        float falloff = saturate(1.0 - dist2 * invR2 * 0.65);
                        float hc = dot(delta, Vv) * rsqrt(dist2);
                        hc = lerp(-1.0, hc, falloff);
                        if (!foundP || hc > maxCosP) {
                            maxCosP = hc;
                            foundP = true;
                        }
                    }
                }
            }

            // -dir
            int2 spN = px - off;
            if (spN.x >= 0 && spN.y >= 0 && spN.x < dims.x && spN.y < dims.y) {
                float sd = gSampledDepth.Load(int3(spN, 0));
                if (sd < 1.0) {
                    float3 delta = loadViewPos(spN, sd) - Pv;
                    float dist2 = dot(delta, delta);
                    if (dist2 > 1e-8 && dist2 < worldRadius * worldRadius * 2.25) {
                        float falloff = saturate(1.0 - dist2 * invR2 * 0.65);
                        float hc = dot(delta, Vv) * rsqrt(dist2);
                        hc = lerp(-1.0, hc, falloff);
                        if (!foundN || hc > maxCosN) {
                            maxCosN = hc;
                            foundN = true;
                        }
                    }
                }
            }
        }

        float angP = foundP ? acos(clamp(maxCosP, -1.0, 1.0)) : hHi;
        float angN = foundN ? -acos(clamp(maxCosN, -1.0, 1.0)) : hLo;
        angP = clamp(angP, max(0.0, hLo), hHi);
        angN = clamp(angN, hLo, min(0.0, hHi));

        aoSum += projNLen * gtaoSliceIntegral(angP, angN, nAng);
        wSum += projNLen;
    }

    float ao = wSum > 1e-4 ? saturate(aoSum / wSum) : 1.0;
    ao = max(lerp(1.0, pow(max(ao, 0.0), 1.25), strength), 0.15);

    // Short-range screen-space contact shadow toward the brightest shadow-casting analytic light that has no shadow map
    // (past the maps' cap, a triangle, the maps not drawn). A light with a map has its whole shadow already, from its
    // whole size: this one, taken from the light's middle and as thick as the pass guesses a thing to be, laid a second
    // one beside it, wider than the rail that threw it. It dims the picture by that light's share of the light here.
    float contact = 1.0;
    uint nl = min(gRU.counts.x, 64u);
    float bestScore = 0.0;
    float3 bestDir = float3(0.0);
    float bestDist = 0.0;
    float allScore = 0.0;
    for (uint li = 0u; li < nl; ++li) {
        if (asuint(gLights[li].posType.w) == LIGHT_EMISSIVE_MESH) continue;
        LightSample ls;
        if (!sampleAnalyticLight(li, P, float2(0.5, 0.5), ls)) continue;
        float3 lv = mul(gRU.viewMat, float4(ls.dir, 0.0)).xyz;
        float NoL = dot(Nv, lv);
        if (NoL <= 0.0) continue;
        float w = ls.isDelta ? 1.0 : 1.0 / max(ls.pdf, 1e-8);
        float score = dot(ls.radiance, float3(0.2126, 0.7152, 0.0722)) * w * NoL;
        allScore += score;
        if (!ls.castShadow) continue;
        if (shadowsOn() && gShadowLights[li].head.x != SHADOW_KIND_NONE && gShadowLights[li].head.z != 0u) continue;
        if (score > bestScore) {
            bestScore = score;
            bestDir = ls.dir;
            bestDist = ls.dist;
        }
    }

    if (bestScore > 0.0) {
        float csLen = min(contactRadius * 0.65, bestDist * 0.9);
        float bias = max(contactRadius * 0.025, pxSize * 1.5);
        float thickness = max(contactRadius * 0.25, pxSize * 3.0);
        const uint CS_STEPS = 8u;
        float shadow = 1.0;
        for (uint ci = 1u; ci <= CS_STEPS; ++ci) {
            float t = (float(ci) - 1.0 + jitter) / float(CS_STEPS);  // anywhere in its step: half of it left teeth along the edge
            float3 rayW = P + bestDir * (bias + t * csLen);
            float4 cp = mul(gRU.viewProj, float4(rayW, 1.0));
            if (cp.w <= 1e-5) break;
            float2 uv = (cp.xy / cp.w) * 0.5 + 0.5;
            if (uv.x < 0.0 || uv.y < 0.0 || uv.x >= 1.0 || uv.y >= 1.0) break;
            int2 spx = clamp(int2(uv * float2(dims)), int2(0, 0), dims - int2(1, 1));
            float sd = gSampledDepth.Load(int3(spx, 0));
            if (sd >= 1.0) continue;
            float sz = loadViewPos(spx, sd).z;
            float rz = mul(gRU.viewMat, float4(rayW, 1.0)).z;
            float diff = sz - rz;
            if (diff > bias && diff < thickness) {
                float fade = 1.0 - t * t;
                shadow = min(shadow, lerp(1.0, 0.25, fade));
                if (shadow <= 0.3) break;
            }
        }
        contact = lerp(1.0, shadow, 0.65 * strength * bestScore / max(allScore, 1e-8));
    }

    float k = saturate(ao * contact);
    return float4(k, k, k, 1.0);
}
