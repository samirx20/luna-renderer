// Projected decals over the surface at a hit (bsdf.slang evaluateOneMaterial, under RT_ENABLE_DECALS), in order: the
// hit point taken into the decal's box (world -> -0.5..0.5, projecting along its -Z); inside, its pictures are read at
// (bx + 0.5, by + 0.5). Its cover = the first picture's alpha x opacity x angle fade, the fade clamp((N . facing -
// cos a) k) on the smooth shading normal (the hit's shadeNormal: on the ray's side, before bump; one rebuilt per
// triangle would cut the fade band into triangles), k = 0 = no fade. Laid before lighting, so the decal is lit,
// shadowed and bounced as the surface it lands on:
//   colour     Mix = lerp(base, picture, cover), Multiply = base x lerp(1, picture, cover)
//   roughness  lerp(rough, picture, cover)
//   normal     lerp(N, the texel along the box's right, up and facing, cover)
// Surfaces only: never hair / curves, so a decal's own guide cage never takes its picture. Targets: only those objects
// (Luna mesh ids); one with more than four stands once for every four.
//
// Host side: rt_set_raster_decals (raster.rs make_decal). The path tracer and the moving Rendered view read them at
// renderer.rs PT_DECALS_BIND, their count in gCam.clipParams.z; raster.slang says its own binding and count, and lays the
// colour in a pass of its own (fsDecal, DECALS_COLOR 0 here), which Solid shows too.

#ifndef DECALS_SLANG
#define DECALS_SLANG

// raster.rs GpuRasterDecal (std430, 112 bytes)
struct GpuDecal {
    float4 toBox0;      // world -> the unit box (-0.5..0.5, projecting along its -Z), rows
    float4 toBox1;
    float4 toBox2;
    float4 facingCosA;  // xyz = the box's +Z in world (normalized), w = cos of the fade angle
    float4 params;      // x = opacity, y = fade k (0 = no angle fade), z = blend (0 = mix, 1 = multiply)
    uint4 meta;         // x = colour picture, y = target count (0 = every surface), z = roughness picture, w = normal
                        // picture (texture ids, TEX_NONE = none)
    uint4 targets;      // up to 4 target object ids (Luna mesh ids, tags removed)
};

#ifndef DECALS_BIND
#define DECALS_BIND 56
#define DECALS_COUNT uint(max(gCam.clipParams.z, 0.0))
#define DECALS_COLOR 1
#endif
[[vk::binding(DECALS_BIND, 0)]] StructuredBuffer<GpuDecal> gDecals;

// Base colour (linear Rec.709), roughness and shading normal with every decal over them, in order. `bend` false: the
// normal stays (a bounce that reads no bumps).
void decalsOver(HitSurface hit, bool bend, inout float3 base, inout float rough, inout float3 N) {
    uint count = DECALS_COUNT;
    if (count == 0u || hit.isHair) return;
    // never past the buffer bound now, whatever count a camera written before the decals changed carries
    uint len, stride;
    gDecals.GetDimensions(len, stride);
    count = min(count, len);
    float3 P = hit.pos;
    float3 n = hit.shadeNormal;
    for (uint di = 0u; di < count; ++di) {
        GpuDecal dc = gDecals[di];
        if (dc.meta.x == TEX_NONE && dc.meta.z == TEX_NONE && dc.meta.w == TEX_NONE) continue;
#if !DECALS_COLOR
        if (dc.meta.z == TEX_NONE && dc.meta.w == TEX_NONE) continue;
#endif
        float3 b = float3(dot(dc.toBox0.xyz, P) + dc.toBox0.w, dot(dc.toBox1.xyz, P) + dc.toBox1.w,
                          dot(dc.toBox2.xyz, P) + dc.toBox2.w);
        if (any(abs(b) > float3(0.5))) continue;
        uint nt = min(dc.meta.y, 4u);
        if (nt > 0u) {
            bool hitT = false;
            [unroll]
            for (uint k = 0u; k < 4u; ++k) {
                if (k < nt && dc.targets[k] == hit.objectId) hitT = true;
            }
            if (!hitT) continue;
        }
        float fadeK = dc.params.y;
        float fade = fadeK == 0.0 ? 1.0 : saturate((dot(n, dc.facingCosA.xyz) - dc.facingCosA.w) * fadeK);
        if (fade <= 0.0) continue;
        // Luna loads pictures flipped (USD's v = 0 at the bottom row): the box's top (+y) is v = 1. Mip 0, as fsDecal:
        // the hit's ray cone measures the mesh's own UVs, not the decal's projection.
        float2 at = float2(b.x + 0.5, b.y + 0.5);
        float cover = saturate(dc.params.x) * fade;
        if (dc.meta.x != TEX_NONE) {
            float4 pic = sampleSparseTex(dc.meta.x, at, 0.0);
            cover = saturate(pic.a * cover);
#if DECALS_COLOR
            if (dc.params.z > 0.5) {
                base = base * lerp(float3(1.0), pic.rgb, cover);
            } else {
                base = lerp(base, pic.rgb, cover);
            }
#endif
        }
        if (dc.meta.z != TEX_NONE) {
            float3 grey = sampleSparseTex(dc.meta.z, at, 0.0).rgb;
            rough = lerp(rough, dot(grey, float3(0.2126, 0.7152, 0.0722)), cover);
        }
        if (bend && dc.meta.w != TEX_NONE) {
            float3 t = sampleSparseTex(dc.meta.w, at, 0.0).xyz * 2.0 - 1.0;
            float3 w = normalize(dc.toBox0.xyz) * t.x + normalize(dc.toBox1.xyz) * t.y + dc.facingCosA.xyz * t.z;
            float3 laid = lerp(N, w, cover);
            if (dot(laid, laid) > 1e-8) N = normalize(laid);
            if (dot(N, hit.geomNormal) < 0.0) N = hit.geomNormal;
        }
    }
}

#endif
