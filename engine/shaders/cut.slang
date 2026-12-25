// What light goes through a surface whose own node program says it (MAT_CUT: a pattern, a mask that mixes a Transparent
// BSDF in, a coloured film): run by the path tracer's shadow rays (wavefront.slang, WF_SHADOW_CUT) and by Luna Raster's
// shadow maps (raster_shadow.slang fsShadowCut). After bsdf.slang.

// How much light goes through one surface at `h` (common.slang shadowCandidateTransmitParts, of its evaluated material)
float3 cutThrough(HitSurface h, EvalMaterial m, float3 dir, float glassRng, bool whole, inout uint hitKind) {
    if (m.film) return saturate(m.baseColor);
    float alpha = saturate(m.opacity);
    float trans = saturate(m.transmission);
    if (trans <= 0.01) return float3(1.0 - alpha);
    bool causticsOff = (gCam.aovFlags.x & 128u) != 0u;
    if (whole && trans >= 0.95 && !m.isThinWalled && m.roughness < LUNA_SPEC_ROUGH_MAX && !causticsOff && alpha >= 0.999
        && glassRng >= -1.5) {
        if (glassRng < 0.0) return float3(1.0);
        hitKind = 2u;
        return float3(0.0);
    }
    float f = saturate(mneeFresnelDielectric(abs(dot(h.geomNormal, dir)), 1.0, max(m.ior, 1.01)));
    float3 tint = saturate(m.baseColor);
    float3 covered = m.isThinWalled ? (trans * (1.0 - f) / (1.0 + f)) * tint : sqrt(trans * tint) * (1.0 - f);
    return (1.0 - alpha) + alpha * covered;
}

// (a material's whole program: one function of the kernel, called by each of its ray loops)
[noinline]
float3 cutTransmit(uint instIdx, uint primIdx, float2 bary, float3 dir, float glassRng, inout uint hitKind) {
    HitSurface hit = reconstructHit(instIdx, primIdx, bary, 0.0, dir);
    GpuMaterial gm = gMaterials[hit.materialIdx];
    gPathKind = 2u;
    // one surface, or each of those it is mixed of by its share
    uint layers = materialLayers(gm);
    float3 through = float3(0.0);
    [loop]
    for (uint i = 0u; i < max(layers, 1u); ++i) {
        HitSurface h = hit;
        float share = 1.0;
        if (layers > 0u) {
            share = layerOf(hit, gm, i, 0u, h.materialIdx);
            if (share <= 1e-3) continue;
        }
        through += share * cutThrough(h, evaluateOneMaterial(h, false, 0u), dir, glassRng, layers == 0u, hitKind);
    }
    if (layers > 0u) through = saturate(through);
    return max(through.r, max(through.g, through.b)) <= 1e-4 ? float3(0.0) : through;
}
