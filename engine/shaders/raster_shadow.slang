// Luna Raster's shadow maps (raster_shadow.rs): included by raster.slang after its helpers (gPush, gRU, xformPoint,
// alphaCut, ign).
//
// vsShadow / fsShadow draw one layer of the D32 array (a sun cascade, a spot's map, or a cube face of a local light)
// with the rasterizer's slope-scaled depth bias; shadowVisibility reads them back in fsMaterial's light loop:
//   - the layer: a sun's cascade by the camera's view depth (each cascade's last tenth dithered into the next, so the
//     frames' mean blends the seam), a cube face by the major axis of the light-to-point offset;
//   - normal offset (the receiver moved off its surface by about a texel, more at grazing light), along the smooth
//     shading normal: a coarse sphere's facets near the terminator face away from the light while their shading
//     still lights them, and the facet's own normal pushed them into the sphere (stepped arcs, round 28);
//   - PCSS (Fernando 2005): a 16-tap blocker search over a region sized by the light (sun: its angle; local lights:
//     the emitter's diameter), each found blocker kept only inside its own cone towards the light (one farther out
//     hides none of the light from this point: the ball's far side darkened the ground in front of its contact),
//     the penumbra from the kept blockers' mean distance, then PCF over a Poisson disk rotated by
//     interleaved gradient noise and the frame (the live view's and a still's mean turn the taps into a smooth
//     penumbra);
//   - receiver-plane depth: each tap compares the depth of the receiver's own plane under that tap where that plane
//     comes nearer the light than the receiver, else the receiver's own: a wide filter on a slope never shadows its own
//     surface, a curved one's (below its tangent plane) never shadows its lit side, and nothing beyond the receiver
//     counts at a grazing tap (the plane's far side runs off deep there).

// raster_shadow.rs GpuShadowLight (std430, 112 bytes), one per analytic light, gLights order.
struct GpuShadowLight {
    uint4 head;      // x = kind (SHADOW_KIND_*), y = first layer, z = layers, w = cube face -> layer offset, 4 bits a face
    float4 posSize;  // xyz = the light's position, w = size: sun 2 tan(half-angle), local lights the emitter's diameter
    float4 params;   // x = map side (texels), y = 1 / side
    float4 splits;   // sun: the cascades' far view depths (the camera's view space)
    float4 axisA;    // cube: the frame its faces are cut along (+F = the emitter's normal for one-sided lights)
    float4 axisB;
    float4 axisF;
};

// raster_shadow.rs GpuShadowLayer (std430, 160 bytes): one map's matrices, rows.
struct GpuShadowLayer {
    float4 vp0;      // world -> clip (Vulkan [0, 1] depth)
    float4 vp1;
    float4 vp2;
    float4 vp3;
    float4 view0;    // world -> the light's view (looking down -Z)
    float4 view1;
    float4 view2;
    float4 proj;     // x = 1 orthographic, y = near, z = far, w = orthographic half-extent r | perspective 1 / tan(fov / 2)
    float4 texel;    // x = a texel's world size (orthographic) or its size per metre of distance (perspective); a sky's
                     // map (raster_sky.slang): y = 1 once it is drawn, z = its side (texels), w = 1 / side
    float4 sky;      // a sky's map: rgb = the light its direction stands for, w = the tangent of its half-angle
};

static const uint SHADOW_KIND_NONE = 0u;
static const uint SHADOW_KIND_SUN = 1u;
static const uint SHADOW_KIND_SPOT = 2u;
static const uint SHADOW_KIND_CUBE = 3u;

[[vk::binding(60, 0)]] Texture2DArray<float> gShadowMap;
[[vk::binding(61, 0)]] SamplerComparisonState gShadowCmp;
[[vk::binding(62, 0)]] StructuredBuffer<GpuShadowLight> gShadowLights;
[[vk::binding(63, 0)]] StructuredBuffer<GpuShadowLayer> gShadowLayers;

// Poisson disk, 16 taps in the unit disc (NVIDIA's PCSS sample).
static const float2 kShadowPoisson[16] = {
    float2(-0.94201624, -0.39906216), float2(0.94558609, -0.76890725),
    float2(-0.09418410, -0.92938870), float2(0.34495938, 0.29387760),
    float2(-0.91588581, 0.45771432), float2(-0.81544232, -0.87912464),
    float2(-0.38277543, 0.27676845), float2(0.97484398, 0.75648379),
    float2(0.44323325, -0.97511554), float2(0.53742981, -0.47373420),
    float2(-0.26496911, -0.41893023), float2(0.79197514, 0.19090188),
    float2(-0.24188840, 0.99706507), float2(-0.81409955, 0.91437590),
    float2(0.19984126, 0.78641367), float2(0.14383161, -0.14100790)
};

struct ShadowVsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint material : TEXCOORD1;
};

// What casts follows Luna Path's shadow rays: the instance's shadow visibility (rostrumRayVisibility, the TLAS mask
// bit 2 = normalRow0.w) and the light's shadow linking (shadowLinkBlocks).
bool shadowCasts(GpuInstance inst) {
    if (inst.normalRow0.w <= 0.5) return false;
    if (gPush.shadowLight == 0xFFFFFFFFu) return true;  // the sky (raster_sky.rs SKY_LIGHT)
    uint2 sm = gLights[gPush.shadowLight].link.zw;
    if ((sm.x | sm.y) == 0u) return true;
    return ((inst.linkMasks.z & sm.x) | (inst.linkMasks.w & sm.y)) != 0u;
}

// One layer's casters: gPush.firstInstance as vsRaster's, gPush.shadowLayer = the layer, gPush.shadowLight = its
// light.
[shader("vertex")]
ShadowVsOut vsShadow(uint vid : SV_VulkanVertexID, uint iid : SV_VulkanInstanceID) {
    GpuInstance inst = gInstances[gPush.firstInstance + iid];
    ShadowVsOut o;
    o.material = inst.materialIndex;
    o.uv = float2(0.0, 0.0);
    if (!shadowCasts(inst)) {
        o.pos = float4(0.0, 0.0, -2.0, 1.0); // all three at one point: nothing is drawn
        return o;
    }
    uint vi = gIndices[inst.indexOffset + vid];
    GpuVertex v = gVertices[inst.vertexOffset + vi];
    float4 wp = float4(xformPoint(inst.modelRow0, inst.modelRow1, inst.modelRow2, v.pos), 1.0);
    GpuShadowLayer L = gShadowLayers[gPush.shadowLayer];
    o.pos = float4(dot(L.vp0, wp), dot(L.vp1, wp), dot(L.vp2, wp), dot(L.vp3, wp));
    o.uv = v.uv0;
    return o;
}

// A groom's strands into one layer (as Luna Path's shadow rays meet them): each a ribbon turned to the light, its own
// width however thin, so of a texel a coat covers half the shadow's taps see it half the time. gPush.every: only
// one of so many segments is drawn, that much wider, the same cover for less (Cook et al. 2007, stochastic
// simplification; raster_shadow.rs strand_step).
[shader("vertex")]
ShadowVsOut vsShadowRibbon(uint vid : SV_VulkanVertexID, uint iid : SV_VulkanInstanceID) {
    GpuInstance inst = gInstances[gPush.firstInstance + iid];
    ShadowVsOut o;
    o.material = inst.materialIndex;
    o.uv = float2(0.0, 0.0);
    o.pos = float4(0.0, 0.0, -2.0, 1.0);
    if (!shadowCasts(inst)) return o;
    uint widen = max(gPush.every, 1u);
    // one of each `widen` segments, not always the same: strands of 7 segments, every 7th drawn, would be all roots
    uint run = vid / 6u;
    GpuCurveSegment s = cvLoad(gCvSegments, instCurveBase(inst), run * widen + ((run * 2654435769u) >> 16u) % widen);
    float4 p0 = s.p[0], p1 = s.p[1], p2 = s.p[2], p3 = s.p[3];
    cvToBezier(cvSegBasis(s), p0, p1, p2, p3);
    float3 a = xformPoint(inst.modelRow0, inst.modelRow1, inst.modelRow2, p0.xyz);
    float3 b = xformPoint(inst.modelRow0, inst.modelRow1, inst.modelRow2, p3.xyz);
    uint c = vid % 6u;
    bool end = c == 1u || c == 4u || c == 5u;
    float side = (c == 2u || c == 3u || c == 5u) ? 1.0 : -1.0;
    float3 at = end ? b : a;
    GpuShadowLayer L = gShadowLayers[gPush.shadowLayer];
    // towards the light: the view's own axis (a sun's), or the light's place
    float3 toLight = L.view2.xyz;
    if (L.proj.x < 0.5) toLight = gLights[gPush.shadowLight].posType.xyz - at;
    float3 across = cross(b - a, toLight);
    float al = length(across);
    if (!(al > 1e-20)) return o;
    // the radius under the instance's scale, measured across the strand (as vsRibbon)
    float3 u, v;
    buildOnb(normalize(p3.xyz - p0.xyz), u, v);
    float scale = length(xformDir(inst.modelRow0, inst.modelRow1, inst.modelRow2, u));
    float r = max(end ? p3.w : p0.w, 0.0) * scale * float(widen);
    float4 wp = float4(at + across * (side * r / al), 1.0);
    o.pos = float4(dot(L.vp0, wp), dot(L.vp1, wp), dot(L.vp2, wp), dot(L.vp3, wp));
    return o;
}

// Depth only; cut-outs cut the shadow as they cut the surface (traceClosest's alpha test). A see-through thing (rain, a
// veil) covers its share of the texels: the filter's taps take them for a fainter shadow.
[shader("fragment")]
void fsShadow(ShadowVsOut i) {
    GpuMaterial mat = gMaterials[i.material];
    if (alphaCut(mat, i.uv)) discard;
    float a = mat.baseColorAlpha.a;
    if (mat.sheenParams.z <= 0.0 && a < 0.999 && a <= ign(i.pos.xy)) discard;
}

#if LUNA_SHADOW_CUT
// The meshes whose material's own program says what light goes through it (MAT_CUT), by that program, as Luna Path's
// shadow rays run it: a hole is a hole in the shadow too, and what lets some light through covers its share of the texels.
struct ShadowCutVsOut {
    float4 pos : SV_Position;
    float2 bary : TEXCOORD0;      // the second and third corner's weights (reconstructHit)
    float3 toLight : TEXCOORD1;
    nointerpolation uint2 at : TEXCOORD2;  // the place in gInstances, the triangle
};

[shader("vertex")]
ShadowCutVsOut vsShadowCut(uint vid : SV_VulkanVertexID, uint iid : SV_VulkanInstanceID) {
    uint instIdx = gPush.firstInstance + iid;
    GpuInstance inst = gInstances[instIdx];
    ShadowCutVsOut o;
    uint corner = vid % 3u;
    o.bary = float2(corner == 1u ? 1.0 : 0.0, corner == 2u ? 1.0 : 0.0);
    o.toLight = float3(0.0, 1.0, 0.0);
    o.at = uint2(instIdx, vid / 3u);
    if (!shadowCasts(inst)) {
        o.pos = float4(0.0, 0.0, -2.0, 1.0);
        return o;
    }
    GpuVertex v = gVertices[inst.vertexOffset + gIndices[inst.indexOffset + vid]];
    float4 wp = float4(xformPoint(inst.modelRow0, inst.modelRow1, inst.modelRow2, v.pos), 1.0);
    GpuShadowLayer L = gShadowLayers[gPush.shadowLayer];
    o.pos = float4(dot(L.vp0, wp), dot(L.vp1, wp), dot(L.vp2, wp), dot(L.vp3, wp));
    // (vsShadowRibbon: a sun's and the sky's own axis, or the lamp's place)
    o.toLight = L.view2.xyz;
    if (L.proj.x < 0.5) o.toLight = gLights[gPush.shadowLight].posType.xyz - wp.xyz;
    return o;
}

[shader("fragment")]
void fsShadowCut(ShadowCutVsOut i) {
    uint hitKind = 1u;
    float3 through = cutTransmit(i.at.x, i.at.y, i.bary, normalize(i.toLight), 0.0, hitKind);
    if (dot(through, float3(1.0 / 3.0)) > ign(i.pos.xy)) discard;
}
#endif

// Raw [0, 1] map depth from distance s along the light's view, and back (raster_shadow.rs raw_depth / linear_depth).
float shadowRawDepth(GpuShadowLayer L, float s) {
    float n = L.proj.y;
    float f = L.proj.z;
    if (L.proj.x > 0.5) return (s - n) / (f - n);
    return f * (s - n) / (max(s, 1e-6) * (f - n));
}

float shadowLinearDepth(GpuShadowLayer L, float d) {
    float n = L.proj.y;
    float f = L.proj.z;
    if (L.proj.x > 0.5) return n + d * (f - n);
    return f * n / max(f - d * (f - n), 1e-6);
}

// The receiver's distance along the light's view under a tap `dndc` (NDC) from its own position: the nearer of its
// own distance and the plane through `vp` (light view space) with normal `vn` (towards the light) under that tap.
// Under the plane's near side a blocker must be above the receiver's tangent plane (a convex surface lies below it, so
// it never shadows its own lit side, however grazing); on the far side the receiver's own depth (the plane runs off
// deep there and would count the ground behind it).
float shadowReceiverDistance(GpuShadowLayer L, float3 vp, float3 vn, float2 ndc, float2 dndc) {
    float s0 = -vp.z;
    if (L.proj.x > 0.5) {
        float2 dxy = dndc * L.proj.w;
        float lift = vn.x * dxy.x + vn.y * dxy.y;
        if (lift >= 0.0) return s0;
        return s0 + lift / max(vn.z, 1e-3);
    }
    float3 ray = float3((ndc + dndc) / L.proj.w, -1.0);   // the tap's line: ray * s at axis depth s
    float above = dot(vn, ray * s0 - vp);
    if (above >= 0.0) return s0;                          // at the receiver's depth it is still on the lit side
    float den = dot(vn, ray);
    if (abs(den) < 1e-6) return 0.0;
    return clamp(dot(vn, vp) / den, 0.0, s0);
}

// One map's visibility of the light from world point P (the shading point), PCSS + PCF.
float shadowLayerVisibility(GpuShadowLight sl, uint layer, float3 P, float3 Nl, float3 Ldir, float2 px) {
    GpuShadowLayer L = gShadowLayers[layer];
    bool ortho = L.proj.x > 0.5;
    float side = sl.params.x;
    float texelUv = sl.params.y;
    float lightSize = sl.posSize.w;

    // normal offset: off the surface by about a texel at the receiver, more as the light grazes it
    float cosT = saturate(dot(Nl, Ldir));
    float sinT = sqrt(saturate(1.0 - cosT * cosT));
    float sGuess = -(dot(L.view2.xyz, P) + L.view2.w);
    float texelWorld = ortho ? L.texel.x : L.texel.x * max(sGuess, 1e-4);
    float4 wp = float4(P + Nl * (texelWorld * (1.0 + 2.0 * sinT)), 1.0);

    float4 clip = float4(dot(L.vp0, wp), dot(L.vp1, wp), dot(L.vp2, wp), dot(L.vp3, wp));
    if (clip.w <= 1e-6) return 1.0;
    float3 ndc = clip.xyz / clip.w;
    if (any(abs(ndc.xy) > 1.0)) return 1.0;
    float3 vp = float3(dot(L.view0, wp), dot(L.view1, wp), dot(L.view2, wp));
    float3 vnRaw = float3(dot(L.view0.xyz, Nl), dot(L.view1.xyz, Nl), dot(L.view2.xyz, Nl));
    float3 vn = vnRaw / max(length(vnRaw), 1e-8);
    float sR = max(-vp.z, 1e-5);
    float2 uv = ndc.xy * 0.5 + 0.5;
    float layerF = float(layer);
    // uv per metre across the map at the receiver
    float uvPerM = ortho ? 0.5 / L.proj.w : 0.5 * L.proj.w / sR;
    float eps = ortho ? L.texel.x : L.texel.x * sR;

    float rot = 6.2831853 * frac(ign(px) + float(gRU.line.y) * 0.61803399);
    float2 cs = float2(cos(rot), sin(rot));
    float2 lo = float2(0.5 * texelUv, 0.5 * texelUv);
    float2 hi = float2(1.0 - 0.5 * texelUv, 1.0 - 0.5 * texelUv);

    float filterUv = 1.5 * texelUv;
    if (lightSize > 0.0) {
        // --- blocker search: where could something between this point and the light lie on the map? ---
        float searchUv;
        if (ortho) {
            searchUv = 0.5 * lightSize * min(max(sR - L.proj.y, 0.0), 100.0) * uvPerM;
        } else {
            float n = L.proj.y;
            searchUv = lightSize * L.proj.w * max(sR - n, 0.0) / (4.0 * n * sR);
        }
        searchUv = clamp(searchUv, 2.0 * texelUv, 0.05);
        float sum = 0.0;
        float cnt = 0.0;
        for (uint k = 0u; k < 17u; ++k) {
            // tap 0 under the point itself, then the rotated disc
            float2 o = k == 0u ? float2(0.0, 0.0) : kShadowPoisson[k - 1u];
            float2 d = float2(o.x * cs.x - o.y * cs.y, o.x * cs.y + o.y * cs.x) * searchUv;
            float2 tuv = clamp(uv + d, lo, hi);
            float raw = gShadowMap.Load(int4(int2(tuv * side), int(layer), 0));
            float sB = shadowLinearDepth(L, raw);
            float sRecv = shadowReceiverDistance(L, vp, vn, ndc.xy, (tuv - uv) * 2.0);
            if (raw < 1.0 && sB < sRecv - eps) {
                // its own cone: the light seen from here through a blocker that far covers this much of the map
                float reach = ortho ? (sR - sB) * lightSize * 0.5 * uvPerM
                                    : (sR - sB) * lightSize * L.proj.w / (4.0 * max(sB, 1e-4) * sR);
                if (length(tuv - uv) <= reach + 1.5 * texelUv) {
                    sum += sB;
                    cnt += 1.0;
                }
            }
        }
        if (cnt < 0.5) return 1.0;
        float sB = sum / cnt;
        // --- the penumbra's half-width on the map (similar triangles: light, blocker, receiver) ---
        float pen = ortho ? (sR - sB) * lightSize * 0.5 * uvPerM
                          : (sR - sB) * lightSize * L.proj.w / (4.0 * max(sB, 1e-4) * sR);
        filterUv = clamp(pen, 1.5 * texelUv, 0.05);
    }

    // --- PCF over the rotated disc, each tap against the receiver's own plane ---
    float vis = 0.0;
    for (uint k = 0u; k < 16u; ++k) {
        float2 o = kShadowPoisson[k];
        float2 d = float2(o.x * cs.x - o.y * cs.y, o.x * cs.y + o.y * cs.x) * filterUv;
        float2 tuv = clamp(uv + d, lo, hi);
        float sRecv = shadowReceiverDistance(L, vp, vn, ndc.xy, (tuv - uv) * 2.0);
        float ref = shadowRawDepth(L, sRecv - 0.5 * eps);
        vis += gShadowMap.SampleCmpLevelZero(gShadowCmp, float3(tuv, layerF), ref);
    }
    return vis * (1.0 / 16.0);
}

// How much of analytic light `li` reaches world point P (1 = all; lights without a map: 1). Ng / Ns: the surface's
// geometric and smooth shading normals (either side), Ldir: towards the light, px: the pixel (the taps' rotation).
float shadowVisibility(uint li, float3 P, float3 Ng, float3 Ns, float3 Ldir, float2 px) {
    GpuShadowLight sl = gShadowLights[li];
    // the side facing the light, by the smooth normal where it is lit (the curved surface the facets stand for)
    float3 Nl = dot(Ns, Ldir) > 0.0 ? Ns : (dot(Ng, Ldir) < 0.0 ? -Ng : Ng);
    uint kind = sl.head.x;
    if (kind == SHADOW_KIND_NONE || sl.head.z == 0u) return 1.0;
    if (kind == SHADOW_KIND_SUN) {
        float zv = -mul(gRU.viewMat, float4(P, 1.0)).z;
        if (zv > sl.splits.w) return 1.0;
        uint c = 0u;
        if (zv > sl.splits.x) c = 1u;
        if (zv > sl.splits.y) c = 2u;
        if (zv > sl.splits.z) c = 3u;
        if (c < 3u) {
            // the last tenth of a cascade dithered into the next: the frames' mean blends the seam
            float prev = c == 0u ? 0.0 : sl.splits[c - 1u];
            float band = 0.1 * (sl.splits[c] - prev);
            float t = (zv - (sl.splits[c] - band)) / max(band, 1e-6);
            if (t > frac(ign(px + float2(17.0, 31.0)) + float(gRU.line.y) * 0.75487767)) c += 1u;
        }
        return shadowLayerVisibility(sl, sl.head.y + c, P, Nl, Ldir, px);
    }
    if (kind == SHADOW_KIND_SPOT) return shadowLayerVisibility(sl, sl.head.y, P, Nl, Ldir, px);
    // cube: the face of the offset's major axis (+A -A +B -B +F -F)
    float3 d = P - sl.posSize.xyz;
    float3 a = float3(dot(d, sl.axisA.xyz), dot(d, sl.axisB.xyz), dot(d, sl.axisF.xyz));
    float3 aa = abs(a);
    uint face;
    if (aa.x >= aa.y && aa.x >= aa.z) {
        face = a.x >= 0.0 ? 0u : 1u;
    } else if (aa.y >= aa.z) {
        face = a.y >= 0.0 ? 2u : 3u;
    } else {
        face = a.z >= 0.0 ? 4u : 5u;
    }
    uint slot = (sl.head.w >> (4u * face)) & 0xFu;
    if (slot == 0xFu) return 1.0;
    return shadowLayerVisibility(sl, sl.head.y + slot, P, Nl, Ldir, px);
}

// The frame draws shadows (Material with the maps prepared, the scene's cast-shadows on: raster.rs line.z).
bool shadowsOn() {
    return (gRU.line.z & 1u) != 0u;
}
