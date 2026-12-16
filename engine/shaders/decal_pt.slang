// Projected decals in the path tracer (wavefront.slang only; it defines RT_ENABLE_PT_DECALS before bsdf.slang, whose
// evaluateMaterial lays them over the base colour). The same decals, in the same order, as Luna Raster's deferred
// fsDecal (raster.slang) and as Cycles' graphs (core decal_stage.cpp layer / sample): the hit point taken into the
// decal's box (world -> -0.5..0.5, projecting along its -Z); inside, its picture read at (bx + 0.5, by + 0.5), its
// cover = picture alpha x opacity x angle fade, the fade clamp((N . facing - cos a) k) on the smooth shading normal
// (Cycles' Geometry Normal, the hit's shadeNormal: on the ray's side, before bump), k = 0 = no fade. Laid over the base
// colour before lighting: Mix = lerp(base, picture, cover), Multiply = base x lerp(1, picture, cover), so the decal is
// lit, shadowed and bounced as the surface it lands on. Surfaces only (decal_stage.cpp layer_all): never hair /
// curves, so a decal's own guide cage never takes its picture. Targets: only those objects (Luna mesh ids).
//
// Host side (renderer.rs): the decals rt_set_raster_decals sent (raster.rs make_decal), in their own buffer at
// PT_DECALS_BIND; their count in gCam.clipParams.z (0 = none: one compare a hit, nothing read).

#ifndef DECAL_PT_SLANG
#define DECAL_PT_SLANG

// raster.rs GpuRasterDecal (std430, 112 bytes; raster.slang declares the same struct for fsDecal)
struct GpuPtDecal {
    float4 toBox0;      // world -> the unit box (-0.5..0.5, projecting along its -Z), rows
    float4 toBox1;
    float4 toBox2;
    float4 facingCosA;  // xyz = the box's +Z in world (normalized), w = cos of the fade angle
    float4 params;      // x = opacity, y = fade k (0 = no angle fade), z = blend (0 = mix, 1 = multiply)
    uint4 meta;         // x = texture id (TEX_NONE: not drawn), y = target count (0 = every surface)
    uint4 targets;      // up to 4 target object ids (Luna mesh ids, tags removed)
};

// renderer.rs PT_DECALS_BIND
[[vk::binding(56, 0)]] StructuredBuffer<GpuPtDecal> gPtDecals;

uint ptDecalCount() {
    return uint(max(gCam.clipParams.z, 0.0));
}

// The base colour (linear Rec.709, before the working-space conversion) with every decal over it, in order.
float3 ptDecalsOver(HitSurface hit, float3 base) {
    uint count = ptDecalCount();
    if (count == 0u || hit.isHair) return base;
    // never past the buffer bound now, whatever count a camera written before the decals changed carries
    uint len, stride;
    gPtDecals.GetDimensions(len, stride);
    count = min(count, len);
    float3 P = hit.pos;
    float3 n = hit.shadeNormal;
    for (uint di = 0u; di < count; ++di) {
        GpuPtDecal dc = gPtDecals[di];
        uint tex = dc.meta.x;
        if (tex == TEX_NONE) continue;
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
        float4 pic = sampleSparseTex(tex, float2(b.x + 0.5, b.y + 0.5), 0.0);
        float a = saturate(pic.a * saturate(dc.params.x) * fade);
        if (dc.params.z > 0.5) {
            base = base * lerp(float3(1.0), pic.rgb, a);
        } else {
            base = lerp(base, pic.rgb, a);
        }
    }
    return base;
}

#endif
