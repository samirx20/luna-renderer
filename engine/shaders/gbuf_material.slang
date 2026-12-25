// The live viewport's material at a G-buffer pixel (gbuffer.slang writes it; restir_di.slang and indirect_gi.slang
// read it). The G-buffer's float images hold base colour, metallic, shading normal, roughness, emission and
// transmission; gGbufExtra holds the rest of what evaluateMaterial gives per pixel (textured or per-hit values):
//   x: tangent (octahedral 12 + 12 bits) | subsurface weight (8 bits)
//   y: coat normal (octahedral 12 + 12)  | anisotropy (8 bits)
//   z: specular tint / 4 (10 + 10 + 10)  | bit 30 hair fibre | bit 31 thin walled
//   w: geometric normal (octahedral 12 + 12) | diffuse roughness (8 bits)
// Once the lighting passes are done the denoiser uses gGbufExtra for its own (svgf.slang).
// Per-material constants (SSS radius / scale / g, hair, thin film, dispersion) come from gMaterials as in
// evaluateMaterial, so the viewport shades the same BSDF the final path tracer does.

[[vk::binding(69, 0)]] [[vk::image_format("rgba32ui")]] RWTexture2D<uint4> gGbufExtra;

// Unit vector -> 24 bits (octahedral, 12 + 12)
uint octPack12(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-8);
    float2 e = n.xy;
    if (n.z < 0.0) {
        e = float2((1.0 - abs(n.y)) * (n.x >= 0.0 ? 1.0 : -1.0), (1.0 - abs(n.x)) * (n.y >= 0.0 ? 1.0 : -1.0));
    }
    uint2 q = uint2(round(saturate(e * 0.5 + 0.5) * 4095.0));
    return q.x | (q.y << 12u);
}

float3 octUnpack12(uint bits) {
    float2 e = float2(float(bits & 4095u), float((bits >> 12u) & 4095u)) / 4095.0 * 2.0 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x += (n.x >= 0.0) ? -t : t;
    n.y += (n.y >= 0.0) ? -t : t;
    return normalize(n);
}

uint unorm8(float v) {
    return uint(round(saturate(v) * 255.0));
}

uint4 gbufPackExtra(EvalMaterial m) {
    float3 st = saturate(m.specTint * 0.25);
    uint3 q = uint3(round(st * 1023.0));
    return uint4(
        octPack12(m.tangent) | (unorm8(m.subsurfWeight) << 24u),
        octPack12(m.coatNormal) | (unorm8(m.anisotropy) << 24u),
        q.x | (q.y << 10u) | (q.z << 20u) | (m.isHair ? (1u << 30u) : 0u) | (m.isThinWalled ? (1u << 31u) : 0u),
        octPack12(m.geomNormal) | (unorm8(m.diffuseRoughness) << 24u));
}

// The instance seen at G-buffer pixel px (gGbufPosObj.w, its bits)
uint gbufInstance(uint2 px) {
    return asuint(gGbufPosObj[px].w);
}

// The EvalMaterial at G-buffer pixel px (its position, view direction and linear depth too)
EvalMaterial gbufMaterial(uint2 px, out float3 pos, out float3 wo, out float linearDepth) {
    float4 posObj = gGbufPosObj[px];
    float4 albMet = gOutAlbedo[px];
    float4 normRough = gOutNormal[px];
    float4 mot = gGbufMotion[px];
    float4 emTrans = gAccum[px];
    uint4 ex = gGbufExtra[px];

    pos = posObj.xyz;
    linearDepth = mot.z;
    wo = normalize(gCam.camPosNear.xyz - pos);

    // the instance's material (exact: gGbufMotion.w is a half float, which holds integers only up to 2048)
    uint inst = gbufInstance(px);
    uint matIdx = (inst == 0xFFFFFFFFu) ? 0u : gInstances[inst].materialIndex;  // sky: none
    GpuMaterial gm = gMaterials[matIdx];
    bool furnace = (gCam.sceneParams.z & 1u) != 0u;

    EvalMaterial m = (EvalMaterial)0;
    m.baseColor = albMet.rgb;
    m.metallic = albMet.a;
    m.normal = normalize(normRough.xyz);
    m.geomNormal = octUnpack12(ex.w);
    m.roughness = clamp(normRough.w, 0.005, 1.0);
    m.alpha = max(m.roughness * m.roughness, 1e-4);
    m.diffuseRoughness = float(ex.w >> 24u) / 255.0;
    m.ior = max(gm.roughMetalIorSpec.z, 1.01);
    m.specularLevel = max(gm.roughMetalIorSpec.w, 0.0);
    m.emission = emTrans.rgb;
    m.coatWeight = clamp(gm.coatParams.x, 0.0, 1.0);
    m.coatRoughness = clamp(gm.coatParams.y, 0.005, 1.0);
    m.coatAlpha = max(m.coatRoughness * m.coatRoughness, 1e-4);
    m.coatIor = max(gm.coatParams.z, 1.01);
    m.coatTint = clamp(gm.coatTintSubsurf.rgb, float3(0.0), float3(1.0));
    m.coatDarkening = saturate(gm.coatExtra.x);
    m.coatAnisotropy = saturate(gm.coatExtra.y);
    m.translucency = saturate(gm.coatExtra.z);
    m.translucentColor = m.translucency > 0.0 ? unpackTranslucentColor(gm.coatExtra.w) : float3(0.0);
    m.coatNormal = octUnpack12(ex.y);
    m.transmission = clamp(emTrans.a, 0.0, 1.0);
    m.sheenWeight = clamp(gm.sheenParams.x, 0.0, 1.0);
    m.sheenRoughness = clamp(gm.sheenParams.y, 0.05, 1.0);
    m.sheenTint = clamp(gm.sheenTintAniso.rgb, float3(0.0), float3(1.0));
    m.opacity = 1.0;
    m.alphaThreshold = 0.0;
    m.tangent = octUnpack12(ex.x);
    m.anisotropy = float(ex.y >> 24u) / 255.0;
    m.anisoRotation = gm.sssAnisoHair.y;
    m.coatTangent = m.tangent;
    m.specTint = float3(float(ex.z & 1023u), float((ex.z >> 10u) & 1023u), float((ex.z >> 20u) & 1023u)) * (4.0 / 1023.0);
    m.sssG = clamp(gm.specTintSssG.w, -0.9, 0.9);
    m.subsurfWeight = float(ex.x >> 24u) / 255.0;
    m.subsurfRadius = max(gm.subsurfColorRadius.rgb, float3(0.01));
    m.subsurfScale = max(gm.sssAnisoHair.x, 1e-4);
    m.hairRadialRoughness = max(gm.sssAnisoHair.z, 0.05);
#if RT_ENABLE_HAIR
    m.hairLobes = gm.procColorB;
    m.hairAspect = gm.procColorC.x;
    m.hairCoat = gm.procColorC.y;
#endif
    m.hairShiftRad = gm.sssAnisoHair.w;
    m.isHair = (ex.z & (1u << 30u)) != 0u;
    m.isThinWalled = (ex.z & (1u << 31u)) != 0u;
    m.thinFilmThickness = furnace ? 0.0 : max(gm.subsurfColorRadius.w, 0.0);
    uint tfIorRaw = (gm.texIds1.z >> 16u) & 0xFFFFu;
    m.thinFilmIor = (tfIorRaw > 0u) ? (float(tfIorRaw) * 1e-4) : 1.33;
    uint dispScaleRaw = (gm.texIds1.w >> 8u) & 0xFFu;
    uint dispAbbeRaw = (gm.texIds1.w >> 16u) & 0xFFFu;
    m.dispersionScale = furnace ? 0.0 : (float(dispScaleRaw) * (1.0 / 255.0));
    m.dispersionAbbe = (dispAbbeRaw > 0u) ? max(float(dispAbbeRaw) * 0.05, 1.0) : 20.0;
    m.sigmaA = (m.isThinWalled || furnace) ? float3(0.0) : max(gm.sigmaA.rgb, float3(0.0));
    m.fullDetail = ((gm.texIds2.z & 1u) != 0u) || ((gCam.sceneParams.z & 32u) != 0u);
    return m;
}
