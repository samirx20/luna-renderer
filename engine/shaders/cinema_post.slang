// Physical Linear-HDR Cinema Optical Finishing Pass (runs BEFORE AgX tonemapping):
//  - Stage 0 (csBloomPrefilter): Soft-knee HDR highlight extract (> 1.0) with Karis anti-firefly weighting
//  - Stage 1 (csBloomDown):      Jimenez 13-tap energy-preserving downsample
//  - Stage 2 (csBloomUp):        9-tap tent filter upsample + additive blend across 5-mip pyramid
//  - Stage 3 (csCinemaComposite): Optical Bloom + Kodak 5219 Emulsion Halation + cos^4 Lens Vignette + Poisson-Gaussian Sensor Grain

struct PostPush {
    uint dstW;
    uint dstH;
    float p0;      // prefilter: threshold | up: blendWeight | composite: bloomStrength
    float p1;      // prefilter: knee      | up: 0           | composite: halationStrength
    float p2;      // prefilter: clampMax  | up: 0           | composite: vignetteStrength
    float p3;      // prefilter: 1 / exposure gain (Karis weight on exposed luma) | composite: grainStrength
    uint frameIdx; // composite: frame counter for living 24fps film grain
    uint flags;    // reserved
};
[[vk::push_constant]] ConstantBuffer<PostPush> gPush;

[[vk::binding(0, 0)]] Sampler2D<float4> gSrcA;      // primary sampled input (full color / prev mip / bloom wide)
[[vk::binding(1, 0)]] Sampler2D<float4> gSrcB;      // secondary sampled input (upsample lower mip / tight halation mip)
[[vk::binding(2, 0)]] RWTexture2D<float4> gDst;     // output target (in-place full target for composite, or mip target)

uint postPcg(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float postRand(inout uint st) {
    st = postPcg(st);
    return float(st) * (1.0 / 4294967296.0);
}

float postLuma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 sanitizeHdr(float3 c, float clampMax) {
    float3 s = select(isfinite(c) & (c > 0.0), c, float3(0.0));
    float mx = max(s.r, max(s.g, s.b));
    if (mx > clampMax) s *= clampMax / mx;
    return s;
}

float3 softKneeHighlight(float3 c, float threshold, float knee) {
    float br = max(c.r, max(c.g, c.b));
    if (br <= 1e-5) return float3(0.0);
    float rq = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    rq = (rq * rq) / max(4.0 * knee, 1e-5);
    float contrib = max(rq, br - threshold) / max(br, 1e-5);
    return c * contrib;
}

#if POST_STAGE == 0
// Soft-knee HDR highlight extraction + Karis-weighted 4-tap downsample (full -> mip0)
[shader("compute")]
[numthreads(8, 8, 1)]
void csBloomPrefilter(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gPush.dstW || tid.y >= gPush.dstH) return;
    float2 invDst = 1.0 / float2(gPush.dstW, gPush.dstH);
    float2 uv = (float2(tid.xy) + 0.5) * invDst;
    float2 off = 0.25 * invDst;

    float3 c0 = sanitizeHdr(gSrcA.SampleLevel(uv + float2(-off.x, -off.y), 0.0).rgb, gPush.p2);
    float3 c1 = sanitizeHdr(gSrcA.SampleLevel(uv + float2( off.x, -off.y), 0.0).rgb, gPush.p2);
    float3 c2 = sanitizeHdr(gSrcA.SampleLevel(uv + float2(-off.x,  off.y), 0.0).rgb, gPush.p2);
    float3 c3 = sanitizeHdr(gSrcA.SampleLevel(uv + float2( off.x,  off.y), 0.0).rgb, gPush.p2);

    c0 = softKneeHighlight(c0, gPush.p0, gPush.p1);
    c1 = softKneeHighlight(c1, gPush.p0, gPush.p1);
    c2 = softKneeHighlight(c2, gPush.p0, gPush.p1);
    c3 = softKneeHighlight(c3, gPush.p0, gPush.p1);

    // Karis weighting prevents sub-pixel specular fireflies from pulsing across frames. Wave 20: on the exposed
    // luma (p3 = 1 / the camera's exposure gain; the weights are normalised, so only their ratios matter)
    float invGain = (gPush.p3 > 0.0) ? gPush.p3 : 1.0;
    float w0 = 1.0 / (1.0 + postLuma(c0) * invGain);
    float w1 = 1.0 / (1.0 + postLuma(c1) * invGain);
    float w2 = 1.0 / (1.0 + postLuma(c2) * invGain);
    float w3 = 1.0 / (1.0 + postLuma(c3) * invGain);
    float3 avg = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / max(w0 + w1 + w2 + w3, 1e-5);
    gDst[tid.xy] = float4(avg, 1.0);
}
#endif

#if POST_STAGE == 1
// Jimenez (2014) 13-tap energy-preserving downsample (mip[i-1] -> mip[i])
[shader("compute")]
[numthreads(8, 8, 1)]
void csBloomDown(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gPush.dstW || tid.y >= gPush.dstH) return;
    float2 invDst = 1.0 / float2(gPush.dstW, gPush.dstH);
    float2 uv = (float2(tid.xy) + 0.5) * invDst;
    float2 texel = 0.5 * invDst; // 1 source texel

    float3 a = gSrcA.SampleLevel(uv + float2(-2.0, -2.0) * texel, 0.0).rgb;
    float3 b = gSrcA.SampleLevel(uv + float2( 0.0, -2.0) * texel, 0.0).rgb;
    float3 c = gSrcA.SampleLevel(uv + float2( 2.0, -2.0) * texel, 0.0).rgb;
    float3 d = gSrcA.SampleLevel(uv + float2(-2.0,  0.0) * texel, 0.0).rgb;
    float3 e = gSrcA.SampleLevel(uv, 0.0).rgb;
    float3 f = gSrcA.SampleLevel(uv + float2( 2.0,  0.0) * texel, 0.0).rgb;
    float3 g = gSrcA.SampleLevel(uv + float2(-2.0,  2.0) * texel, 0.0).rgb;
    float3 h = gSrcA.SampleLevel(uv + float2( 0.0,  2.0) * texel, 0.0).rgb;
    float3 i = gSrcA.SampleLevel(uv + float2( 2.0,  2.0) * texel, 0.0).rgb;

    float3 j = gSrcA.SampleLevel(uv + float2(-1.0, -1.0) * texel, 0.0).rgb;
    float3 k = gSrcA.SampleLevel(uv + float2( 1.0, -1.0) * texel, 0.0).rgb;
    float3 l = gSrcA.SampleLevel(uv + float2(-1.0,  1.0) * texel, 0.0).rgb;
    float3 m = gSrcA.SampleLevel(uv + float2( 1.0,  1.0) * texel, 0.0).rgb;

    float3 sum = e * 0.125
        + (a + c + g + i) * 0.03125
        + (b + d + f + h) * 0.0625
        + (j + k + l + m) * 0.125;
    gDst[tid.xy] = float4(max(sum, float3(0.0)), 1.0);
}
#endif

#if POST_STAGE == 2
// 9-tap tent filter upsample (gSrcA = smaller mip, gSrcB = current-level mip -> gDst)
[shader("compute")]
[numthreads(8, 8, 1)]
void csBloomUp(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gPush.dstW || tid.y >= gPush.dstH) return;
    float2 invDst = 1.0 / float2(gPush.dstW, gPush.dstH);
    float2 uv = (float2(tid.xy) + 0.5) * invDst;
    float2 r = 1.5 * invDst;

    float3 up = gSrcA.SampleLevel(uv + float2(-r.x, -r.y), 0.0).rgb * (1.0 / 16.0)
              + gSrcA.SampleLevel(uv + float2( 0.0, -r.y), 0.0).rgb * (2.0 / 16.0)
              + gSrcA.SampleLevel(uv + float2( r.x, -r.y), 0.0).rgb * (1.0 / 16.0)
              + gSrcA.SampleLevel(uv + float2(-r.x,  0.0), 0.0).rgb * (2.0 / 16.0)
              + gSrcA.SampleLevel(uv,                      0.0).rgb * (4.0 / 16.0)
              + gSrcA.SampleLevel(uv + float2( r.x,  0.0), 0.0).rgb * (2.0 / 16.0)
              + gSrcA.SampleLevel(uv + float2(-r.x,  r.y), 0.0).rgb * (1.0 / 16.0)
              + gSrcA.SampleLevel(uv + float2( 0.0,  r.y), 0.0).rgb * (2.0 / 16.0)
              + gSrcA.SampleLevel(uv + float2( r.x,  r.y), 0.0).rgb * (1.0 / 16.0);

    float3 base = gSrcB.SampleLevel(uv, 0.0).rgb;
    gDst[tid.xy] = float4(max(base + up * gPush.p0, float3(0.0)), 1.0);
}
#endif

#if POST_STAGE == 3
// Final Cinema Optical Composite in Linear HDR (BEFORE AgX):
//   gSrcA = wide 5-mip optical bloom, gSrcB = tight mip1 halation halo, gDst = full-res linear HDR beauty (in-place)
[shader("compute")]
[numthreads(8, 8, 1)]
void csCinemaComposite(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gPush.dstW || tid.y >= gPush.dstH) return;
    uint2 px = tid.xy;
    float2 uv = (float2(px) + 0.5) / float2(gPush.dstW, gPush.dstH);

    float4 orig = gDst[px];
    float3 col = select(isfinite(orig.rgb) & (orig.rgb > 0.0), orig.rgb, float3(0.0));

    // 1. Physical HDR Optical Lens Bloom + Kodak 5219 Emulsion Red-Orange Halation
    if (gPush.p0 > 1e-4 || gPush.p1 > 1e-4) {
        float3 bloomWide = max(gSrcA.SampleLevel(uv, 0.0).rgb, float3(0.0));
        float3 bloomTight = max(gSrcB.SampleLevel(uv, 0.0).rgb, float3(0.0));
        // Emulsion halation scatters long red/orange wavelengths back through the film base
        static const float3 kHalationTint = float3(1.0, 0.36, 0.12);
        col += bloomWide * (gPush.p0 * 0.016) + bloomTight * kHalationTint * (gPush.p1 * 0.024);
    }

    // 2. Subtle Physical cos^4 Optical Lens Vignetting (50mm cinema prime falloff)
    if (gPush.p2 > 1e-4) {
        float aspect = float(gPush.dstW) / max(float(gPush.dstH), 1.0);
        float2 d = (uv - 0.5) * float2(aspect / 1.777778, 1.0);
        float cos2 = 1.0 / (1.0 + dot(d, d) * 0.65);
        float vig = lerp(1.0, cos2 * cos2, clamp(gPush.p2, 0.0, 1.0));
        col *= vig;
    }

    // 3. Calibrated Physical Poisson-Gaussian Camera Sensor Micro-Grain (eliminates "plastic" gradients & 8-bit banding)
    if (gPush.p3 > 1e-4) {
        uint st = postPcg(px.x + postPcg(px.y + postPcg(gPush.frameIdx * 73u + 0x517cc1b7u)));
        float u0 = postRand(st);
        float u1 = postRand(st);
        float gMono = (u0 + u1 - 1.0); // smooth triangular PDF in [-1, 1]
        float3 gChroma = float3(postRand(st) - 0.5, postRand(st) - 0.5, postRand(st) - 0.5);
        float3 gVec = float3(gMono) * 0.85 + gChroma * 0.25;
        // Wave 19 (polyhaven_ajar_door, EV -10): the grain is relative to the pixel's own signal, so it is the same
        // on the exposed picture whatever the camera's exposure. The engine works in raw scene-linear units and the
        // exposure is applied after it (core), so an absolute term was multiplied up with the picture: its old floor
        // (0.00055 x strength, ~1.4e-4) was 14x a raw ~1e-5 room, which EV +9.7 turned into white speckle over the
        // denoised frame. 0.0217 x lum matches the old curve at mid grey (0.18); black stays black.
        float lum = postLuma(col);
        float sigma = gPush.p3 * 0.0217 * max(lum, 0.0);
        col = max(col + gVec * sigma, float3(0.0));
    }

    gDst[px] = float4(col, orig.a);
}
#endif
