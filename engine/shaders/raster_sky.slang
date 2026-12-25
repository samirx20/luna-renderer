// The sky's soft shadow in Luna Raster's Material (raster_sky.rs): included by raster.slang after raster_shadow.slang.
//
// gSkyMap holds depth maps of the scene seen from SKY_DIRS directions of the sky, chosen by its brightness, still in the
// world. Each says whether its part of the sky is open from a point, softly: as wide as its share of the sky is. The
// dome's light is then the prefiltered one (envDiffuse, envSpecular) times the open share, a colour at a time: the light
// of the open directions over that of all of them. So where nothing stands in the way the dome's light stays exactly
// what it was, however few the directions.
// A large scene has finer maps too, around where the camera looks: the finest that holds the point is read.
// (Bavoil / NVIDIA's and EEVEE's soft shadows are these maps for one light; many over a sky: Wright et al.'s and
// Klehm et al. 2014's prefiltered visibility.)

static const uint SKY_DIRS = 16u;      // raster_sky.rs
static const uint SKY_FIRST_LAYER = 16u;  // raster_shadow.rs SHADOW_LAYERS_MAX: the sky's part of gShadowLayers
static const uint SKY_TURNS = 2u;      // gRU.line.z: the taps turn with the pixel and the frame (a mean takes them in)

// The light that comes back from what hides the sky, beyond what skyBounced reckons: a closed place is dim, not black.
static const float SKY_LEFT = 0.03;

[[vk::binding(64, 0)]] Texture2DArray<float> gSkyMap;
[[vk::binding(65, 0)]] SamplerComparisonState gSkyCmp;

// The sets of maps drawn for this frame (0: no sky, or no shadows: the dome lights everything, as it is).
uint skyLevels() {
    return gRU.line.z >> 8u;
}

struct SkyOpen {
    float3 diffuse;  // of the light a matte surface takes in, the open share
    float gloss;     // of what a glossy one mirrors
};

SkyOpen skyAllOpen() {
    SkyOpen o;
    o.diffuse = float3(1.0);
    o.gloss = 1.0;
    return o;
}

// The finest drawn map of direction `slot` that holds P: its layer in gSkyMap. False: none drawn yet (`map` = the whole
// scene's, for its direction).
bool skyMapAt(uint slot, float3 P, out uint map) {
    uint level = skyLevels();
    while (level > 0u) {
        level -= 1u;
        map = level * SKY_DIRS + slot;
        GpuShadowLayer L = gShadowLayers[SKY_FIRST_LAYER + map];
        if (L.texel.y < 0.5) continue;
        float4 wp = float4(P, 1.0);
        if (level == 0u) return true;
        // (the finer map's rim is left to the filter; its depth is its own surroundings')
        float z = dot(L.vp2, wp);
        if (max(abs(dot(L.vp0, wp)), abs(dot(L.vp1, wp))) < 0.92 && z > 0.0 && z < 1.0) return true;
    }
    map = slot;
    return false;
}

// How much of its part of the sky map `map` leaves open at P. Nl: the surface's normal on the side of the sky's direction
// (0 = no surface: in the air).
float skyMapOpen(uint map, uint slot, float3 P, float3 Nl, float2 px) {
    GpuShadowLayer L = gShadowLayers[SKY_FIRST_LAYER + map];
    float texelUv = L.texel.w;
    float side = L.texel.z;
    float cosT = saturate(dot(Nl, L.view2.xyz));
    float sinT = sqrt(saturate(1.0 - cosT * cosT));
    float4 wp = float4(P + Nl * (L.texel.x * (0.5 + 1.5 * sinT)), 1.0);
    float2 ndc = float2(dot(L.vp0, wp), dot(L.vp1, wp));
    float3 vp = float3(dot(L.view0, wp), dot(L.view1, wp), dot(L.view2, wp));
    float3 vn = float3(dot(L.view0.xyz, Nl), dot(L.view1.xyz, Nl), dot(L.view2.xyz, Nl));
    float sR = -vp.z;
    float2 uv = ndc * 0.5 + 0.5;
    float uvPerM = 0.5 / L.proj.w;
    // (16 bits of depth over the map's range: two of their steps)
    float eps = 0.5 * L.texel.x + (L.proj.z - L.proj.y) * (2.0 / 65535.0);

    // A mean's pictures each turn the taps; else every direction has its own turn, the same in every pixel and frame, so
    // a moving view's shadows stand still.
    bool turns = (gRU.line.z & SKY_TURNS) != 0u;
    float rot = float(slot) * 2.3999632;
    if (turns) rot += TWO_PI * frac(ign(px) + float(gRU.line.y) * 0.61803399);
    float2 cs = float2(cos(rot), sin(rot));
    float2 lo = float2(0.5 * texelUv, 0.5 * texelUv);
    float2 hi = float2(1.0, 1.0) - lo;
    float cone = L.sky.w * uvPerM;  // the direction's width on the map, a metre from the surface
    float widest = 0.08;

    // what stands in the way, and how far off: under the point, then around it
    uint looks = turns ? 4u : 1u;
    float around = clamp(cone * max(sR - L.proj.y, 0.0), 1.5 * texelUv, widest);
    float sum = 0.0;
    float cnt = 0.0;
    for (uint k = 0u; k < looks; ++k) {
        float2 o = k == 0u ? float2(0.0, 0.0) : kShadowPoisson[(slot * 5u + k) & 15u];
        float2 d = float2(o.x * cs.x - o.y * cs.y, o.x * cs.y + o.y * cs.x) * around;
        float2 at = clamp(uv + d, lo, hi);
        float raw = gSkyMap.Load(int4(int2(at * side), int(map), 0));
        if (raw >= 1.0) continue;
        float sB = L.proj.y + raw * (L.proj.z - L.proj.y);
        if (sB >= shadowReceiverDistance(L, vp, vn, ndc, (at - uv) * 2.0) - eps) continue;
        if (length(at - uv) <= cone * (sR - sB) + 1.5 * texelUv) {
            sum += sB;
            cnt += 1.0;
        }
    }
    if (cnt < 0.5) return 1.0;
    float wide = clamp(cone * (sR - sum / cnt), 0.75 * texelUv, widest);

    uint taps = turns ? 4u : 2u;
    float open = 0.0;
    for (uint k = 0u; k < taps; ++k) {
        // each on its own ring, round the disc in even steps
        float turn = TWO_PI * float(k) / float(taps);
        float r = sqrt((float(k) + 0.5) / float(taps));
        float2 o = float2(cos(turn), sin(turn)) * r;
        float2 at = clamp(uv + float2(o.x * cs.x - o.y * cs.y, o.x * cs.y + o.y * cs.x) * wide, lo, hi);
        float sRecv = shadowReceiverDistance(L, vp, vn, ndc, (at - uv) * 2.0) - eps;
        open += gSkyMap.SampleCmpLevelZero(gSkyCmp, float3(at, float(map)), shadowRawDepth(L, sRecv));
    }
    return open / float(taps);
}

// The open share of the sky at a surface: P, its geometric normal Ng and shading normal N (towards the eye), the way it
// mirrors R, its roughness, the pixel.
SkyOpen skyOpen(float3 P, float3 Ng, float3 N, float3 R, float roughness, float2 px) {
    if (skyLevels() == 0u) return skyAllOpen();
    float3 whole = float3(0.0);
    float3 open = float3(0.0);
    float allGloss = 0.0;
    float openGloss = 0.0;
    // the lobe csPrefilterEnv weighs the dome by, no narrower than the few directions can tell apart
    float a = max(roughness * roughness, 0.5);
    for (uint slot = 0u; slot < SKY_DIRS; ++slot) {
        uint map;
        bool drawn = skyMapAt(slot, P, map);
        GpuShadowLayer L = gShadowLayers[SKY_FIRST_LAYER + map];
        float3 way = L.view2.xyz;
        float matte = max(dot(N, way), 0.0);
        float c = dot(R, way);
        float gloss = 0.0;
        if (c > 0.0) {
            float d = 0.5 * (1.0 + c) * (a * a - 1.0) + 1.0;
            gloss = c / (d * d) * dot(L.sky.rgb, float3(0.2126, 0.7152, 0.0722));
        }
        if (matte <= 0.0 && gloss <= 0.0) continue;
        float3 light = L.sky.rgb * matte;
        // (one not drawn yet counts as open: the first pictures darken as the maps come, they never flash)
        float v = 1.0;
        if (drawn) {
            float3 Nl = dot(N, way) > 0.0 ? N : (dot(Ng, way) < 0.0 ? -Ng : Ng);
            v = skyMapOpen(map, slot, P, Nl, px);
        }
        whole += light;
        open += light * v;
        allGloss += gloss;
        openGloss += gloss * v;
    }
    SkyOpen o;
    o.diffuse = select(whole > float3(1e-9), open / max(whole, float3(1e-9)), float3(1.0));
    o.gloss = allGloss > 1e-9 ? openGloss / allGloss : 1.0;
    return o;
}

// The open share at a point in the air, from all round (a volume's own light).
float3 skyOpenAir(float3 P, float2 px) {
    if (skyLevels() == 0u) return float3(1.0);
    float3 whole = float3(0.0);
    float3 open = float3(0.0);
    for (uint slot = 0u; slot < SKY_DIRS; ++slot) {
        uint map;
        bool drawn = skyMapAt(slot, P, map);
        float3 light = gShadowLayers[SKY_FIRST_LAYER + map].sky.rgb;
        whole += light;
        open += light * (drawn ? skyMapOpen(map, slot, P, float3(0.0), px) : 1.0);
    }
    return select(whole > float3(1e-9), open / max(whole, float3(1e-9)), float3(1.0));
}

// The dome's light at a surface of colour `albedo` whose sky is `open`: what hides the sky is lit by it too and gives some
// of it back, more the brighter it is (taken as bright as the surface itself). Jimenez et al. 2016, Practical Realtime
// Strategies for Accurate Indirect Occlusion: the fit to many bounces.
float3 skyBounced(float3 open, float3 albedo) {
    float3 c = saturate(albedo);
    float3 k0 = 2.0404 * c - 0.3324;
    float3 k1 = -4.7951 * c + 0.6417;
    float3 k2 = 2.7552 * c + 0.6903;
    float3 lit = saturate(max(open, ((open * k0 + k1) * open + k2) * open));
    return lit + (1.0 - lit) * SKY_LEFT * c;
}

// What of its mirrored dome a glossy surface keeps. A smooth one mirrors one place, which the few directions can't tell:
// it loses the dome only where almost none of the sky around that place is open (a floor indoors), and what the picture
// shows there is put in by fsReflect.
float skyGloss(float open, float roughness) {
    float sharp = smoothstep(0.0, 0.35, open);
    return skyBounced(float3(lerp(sharp, open, smoothstep(0.3, REFLECT_ROUGH, roughness))), float3(0.5)).x;
}

// How far the shade the screen reckons (fsGtao) still reaches where the sky's real shadow is known: the nooks finer than
// the map's texels at P. Elsewhere `asked`.
float skyShadeReach(float3 P, float asked) {
    if (skyLevels() == 0u) return asked;
    uint map;
    if (!skyMapAt(0u, P, map)) return asked;
    return min(asked, 3.0 * gShadowLayers[SKY_FIRST_LAYER + map].texel.x);
}
