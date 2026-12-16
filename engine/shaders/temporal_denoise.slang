// Luna v3 M4 §4: motion-reprojected temporal sequence denoising (`rostrum:rt:temporal_denoise`).
//
// Self-contained compute module (includes nothing; every name is td-prefixed except gGbufMotion, which is Luna's own
// motion buffer and is bound under the same name and layout). It runs once per frame of a sequence AFTER the frame's
// spatial denoise (OIDN 2 / per-frame result), and removes the frame-to-frame boiling a per-frame denoiser leaves at
// 16..64 spp. Wiring (build.rs targets, renderer images, the history ping-pong) is M4's integration step.
//
// Per pixel (csTemporalDenoise):
//   1. Reprojection with Luna's exact motion: gGbufMotion.xy = prevUv - currUv (camera + the instance's own previous
//      transform, gbuffer.slang / wavefront.slang), so prevPixel = (px + 0.5) / size + motion.xy, in pixels - 0.5.
//   2. Disocclusion rejection per bilinear tap of the history: the previous frame's object ID must match, its depth
//      must agree within a relative tolerance widened by the local depth slope times the motion, and its normal must
//      agree (dot >= cos tolerance). Rejected taps drop out and the rest are renormalised; with too little valid
//      weight left (or off screen / first frame / reset) the history restarts from this frame.
//   3. 3x3 variance clipping: the history is clipped (toward the mean, not per-channel clamped) into the current
//      frame's 3x3 neighbourhood box mean +- gamma * sigma in YCoCg, so lighting that changed never ghosts; a history
//      clipped hard is shortened so it re-converges quickly.
//   4. Exponential accumulation with alpha = max(1 / historyLength, alphaMin), optionally in a luma-weighted (Karis)
//      space so a firefly cannot dominate the blend; the history length is carried in .w.
// csTemporalGuidesStore copies this frame's depth / normal / object ID into the previous-frame guides (a separate
// dispatch after csTemporalDenoise; skip it when the host ping-pongs those images instead).

#ifndef LUNA_TEMPORAL_DENOISE_SLANG
#define LUNA_TEMPORAL_DENOISE_SLANG

#ifndef TD_SET
#define TD_SET 0
#endif
// set 0 bindings 0..41 are common.slang's (and 48..53 guide.slang's); the temporal pass takes 56.. by default
#ifndef TD_BIND_PARAMS
#define TD_BIND_PARAMS 56
#endif
#ifndef TD_BIND_COLOR
#define TD_BIND_COLOR 57
#endif
#ifndef TD_BIND_MOTION
#define TD_BIND_MOTION 58
#endif
#ifndef TD_BIND_DEPTH
#define TD_BIND_DEPTH 59
#endif
#ifndef TD_BIND_NORMAL
#define TD_BIND_NORMAL 60
#endif
#ifndef TD_BIND_OBJECT_ID
#define TD_BIND_OBJECT_ID 61
#endif
#ifndef TD_BIND_HIST_COLOR
#define TD_BIND_HIST_COLOR 62
#endif
#ifndef TD_BIND_PREV_DEPTH
#define TD_BIND_PREV_DEPTH 63
#endif
#ifndef TD_BIND_PREV_NORMAL
#define TD_BIND_PREV_NORMAL 64
#endif
#ifndef TD_BIND_PREV_OBJECT_ID
#define TD_BIND_PREV_OBJECT_ID 65
#endif
#ifndef TD_BIND_OUT
#define TD_BIND_OUT 66
#endif

static const uint TD_FLAG_RESET = 1u;        // no valid history (first frame, cut, settings change)
static const uint TD_FLAG_OBJECT_ID = 2u;    // object IDs are bound and compared
static const uint TD_FLAG_KARIS = 4u;        // blend in luma-weighted space (firefly-robust)
static const uint TD_FLAG_NORMAL = 8u;       // normals are bound and compared
static const float TD_FAR = 1e5;             // depth at or beyond: background (dome / miss; Luna writes 1e6)
static const uint TD_NO_ID = 0xFFFFFFFFu;

struct TdParams {
    uint4  size;    // x: width, y: height, z: frame index, w: flags (TD_FLAG_*)
    float4 reject;  // x: relative depth tolerance (0.05..0.1), y: normal cos tolerance (0.9), z: min valid tap
                    //    weight (0.05), w: depth-slope allowance (pixels of motion that may change depth, 1..2)
    float4 blend;   // x: alpha min (0.05..0.2), y: max history length (8..32), z: clip gamma (1..1.5),
                    //    w: clip-distance at which the history is shortened (in sigmas, 1..2)
};

[[vk::binding(TD_BIND_PARAMS, TD_SET)]] ConstantBuffer<TdParams> gTd;
[[vk::binding(TD_BIND_COLOR, TD_SET)]] RWTexture2D<float4> gTdColor;            // this frame (per-frame denoised)
#ifndef TD_HAVE_GBUF_MOTION   // define it when #included after common.slang: its own gGbufMotion (binding 16) is used
[[vk::binding(TD_BIND_MOTION, TD_SET)]] RWTexture2D<float4> gGbufMotion;        // xy prevUv - currUv, z hit t, w mat
#endif
[[vk::binding(TD_BIND_DEPTH, TD_SET)]] RWTexture2D<float> gTdDepth;             // linear depth / hit distance
[[vk::binding(TD_BIND_NORMAL, TD_SET)]] RWTexture2D<float4> gTdNormal;          // xyz world normal
[[vk::binding(TD_BIND_OBJECT_ID, TD_SET)]] RWTexture2D<uint> gTdObjectId;       // instance / object ID
[[vk::binding(TD_BIND_HIST_COLOR, TD_SET)]] RWTexture2D<float4> gTdHistColor;   // last frame's output: rgb, w length
[[vk::binding(TD_BIND_PREV_DEPTH, TD_SET)]] RWTexture2D<float> gTdPrevDepth;
[[vk::binding(TD_BIND_PREV_NORMAL, TD_SET)]] RWTexture2D<float4> gTdPrevNormal;
[[vk::binding(TD_BIND_PREV_OBJECT_ID, TD_SET)]] RWTexture2D<uint> gTdPrevObjectId;
[[vk::binding(TD_BIND_OUT, TD_SET)]] RWTexture2D<float4> gTdOut;                // rgb, w history length (next hist)

float tdLuma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

float3 tdToYCoCg(float3 c) {
    return float3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

float3 tdFromYCoCg(float3 y) {
    return float3(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z);
}

bool tdFinite(float3 c) {
    return !(any(isnan(c)) || any(isinf(c)));
}

// Karis: weight 1 / (1 + luma) so one bright sample cannot dominate an average
float3 tdKarisIn(float3 c) {
    return c / (1.0 + max(tdLuma(c), 0.0));
}

float3 tdKarisOut(float3 c) {
    return c / max(1.0 - tdLuma(c), 1e-4);
}

// clip p toward the box centre so it lies inside [lo, hi] (Playdead / Karis TAA clip); t = 0 inside, else how far out
float3 tdClipToBox(float3 p, float3 lo, float3 hi, out float outside) {
    float3 c = 0.5 * (hi + lo);
    float3 e = max(0.5 * (hi - lo), float3(1e-6));
    float3 v = p - c;
    float3 a = abs(v / e);
    float m = max(a.x, max(a.y, a.z));
    outside = max(m - 1.0, 0.0);
    return m > 1.0 ? c + v / m : p;
}

bool tdIsBackground(float d) {
    return !(d < TD_FAR);
}

// one previous-frame tap: does it show the same surface as this pixel?
bool tdTapValid(int2 q, float dCur, float3 nCur, uint idCur, float depthTol) {
    uint W = gTd.size.x;
    uint H = gTd.size.y;
    if (q.x < 0 || q.y < 0 || q.x >= int(W) || q.y >= int(H)) return false;
    uint2 p = uint2(q);
    float dPrev = gTdPrevDepth[p];
    bool bgCur = tdIsBackground(dCur);
    bool bgPrev = tdIsBackground(dPrev);
    if (bgCur || bgPrev) return bgCur && bgPrev;                 // background matches background only
    uint fl = gTd.size.w;
    if ((fl & TD_FLAG_OBJECT_ID) != 0u && gTdPrevObjectId[p] != idCur) return false;
    if (abs(dPrev - dCur) > depthTol) return false;
    if ((fl & TD_FLAG_NORMAL) != 0u) {
        float3 nPrev = gTdPrevNormal[p].xyz;
        float l = length(nPrev);
        if (l < 1e-4 || dot(nCur, nPrev / l) < gTd.reject.y) return false;
    }
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csTemporalDenoise(uint3 tid : SV_DispatchThreadID) {
    uint W = gTd.size.x;
    uint H = gTd.size.y;
    if (tid.x >= W || tid.y >= H) return;
    uint2 px = tid.xy;
    uint fl = gTd.size.w;
    bool karis = (fl & TD_FLAG_KARIS) != 0u;

    // ---- 3x3 neighbourhood of this frame: mean / sigma in YCoCg (in Karis space when asked)
    float3 m1 = float3(0.0);
    float3 m2 = float3(0.0);
    float n = 0.0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int2 q = clamp(int2(px) + int2(dx, dy), int2(0), int2(int(W) - 1, int(H) - 1));
            float3 c = gTdColor[uint2(q)].rgb;
            if (!tdFinite(c)) continue;
            c = max(c, float3(0.0));
            float3 y = tdToYCoCg(karis ? tdKarisIn(c) : c);
            m1 += y;
            m2 += y * y;
            n += 1.0;
        }
    }
    float4 cur4 = gTdColor[px];
    float3 cur = cur4.rgb;
    float3 mean = n > 0.0 ? m1 / n : float3(0.0);
    float3 sigma = n > 0.0 ? sqrt(max(m2 / n - mean * mean, float3(0.0))) : float3(0.0);
    if (!tdFinite(cur)) {
        float3 fb = n > 0.0 ? tdFromYCoCg(mean) : float3(0.0);
        cur = karis ? tdKarisOut(fb) : fb;                       // a NaN / inf pixel: its neighbours' mean
    }
    cur = max(cur, float3(0.0));

    float dCur = gTdDepth[px];
    float3 nCur = float3(0.0, 0.0, 1.0);
    if ((fl & TD_FLAG_NORMAL) != 0u) {
        float3 nn = gTdNormal[px].xyz;
        float l = length(nn);
        nCur = l > 1e-4 ? nn / l : nCur;
    }
    uint idCur = (fl & TD_FLAG_OBJECT_ID) != 0u ? gTdObjectId[px] : TD_NO_ID;

    // ---- reprojection with Luna's exact motion (prevUv - currUv)
    float2 motion = gGbufMotion[px].xy;
    float2 prevUv = (float2(px) + 0.5) / float2(W, H) + motion;
    float2 prevPix = prevUv * float2(W, H) - 0.5;
    float motionPx = length(motion * float2(W, H));

    // depth tolerance: relative, widened by this pixel's depth slope times how far it moved
    float slope = 0.0;
    if (!tdIsBackground(dCur)) {
        int2 xr = int2(min(px.x + 1u, W - 1u), px.y);
        int2 xl = int2(px.x > 0u ? px.x - 1u : 0u, px.y);
        int2 yd = int2(px.x, min(px.y + 1u, H - 1u));
        int2 yu = int2(px.x, px.y > 0u ? px.y - 1u : 0u);
        float gx = 0.5 * abs(gTdDepth[uint2(xr)] - gTdDepth[uint2(xl)]);
        float gy = 0.5 * abs(gTdDepth[uint2(yd)] - gTdDepth[uint2(yu)]);
        slope = min(max(gx, gy), gTd.reject.x * dCur * 4.0);    // a silhouette's jump does not open the gate
    }
    float depthTol = gTd.reject.x * max(dCur, 1e-4) + slope * (1.0 + gTd.reject.w * motionPx);

    float3 hist = float3(0.0);
    float histLen = 0.0;
    float wSum = 0.0;
    bool reset = (fl & TD_FLAG_RESET) != 0u;
    if (!reset) {
        int2 p0 = int2(floor(prevPix));
        float2 f = prevPix - float2(p0);
        float bw[4] = { (1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y };
        int2 off[4] = { int2(0, 0), int2(1, 0), int2(0, 1), int2(1, 1) };
        [unroll]
        for (uint i = 0u; i < 4u; ++i) {
            int2 q = p0 + off[i];
            if (bw[i] <= 0.0 || !tdTapValid(q, dCur, nCur, idCur, depthTol)) continue;
            float4 h = gTdHistColor[uint2(q)];
            if (!tdFinite(h.rgb)) continue;
            hist += bw[i] * max(h.rgb, float3(0.0));
            histLen += bw[i] * h.w;
            wSum += bw[i];
        }
    }

    float3 outC;
    float outLen;
    if (reset || wSum < max(gTd.reject.z, 1e-3)) {
        // disoccluded / off screen / first frame: start the history from this frame
        outC = cur;
        outLen = 1.0;
    } else {
        hist /= wSum;
        histLen /= wSum;
        // ---- 3x3 variance clip of the history into this frame's neighbourhood box
        float gamma = gTd.blend.z > 0.0 ? gTd.blend.z : 1.25;
        float3 yHist = tdToYCoCg(karis ? tdKarisIn(hist) : hist);
        float outside;
        float3 yClip = tdClipToBox(yHist, mean - gamma * sigma, mean + gamma * sigma, outside);
        float3 histClip = tdFromYCoCg(yClip);
        histClip = karis ? tdKarisOut(histClip) : histClip;
        histClip = max(histClip, float3(0.0));

        float maxLen = max(gTd.blend.y, 1.0);
        float len = min(histLen + 1.0, maxLen);
        float shorten = gTd.blend.w > 0.0 ? gTd.blend.w : 1.5;
        if (outside * gamma > shorten) len = min(len, max(2.0, 0.25 * maxLen));   // lighting changed: re-converge
        float alpha = max(1.0 / len, saturate(gTd.blend.x));

        if (karis) {
            float3 a = tdKarisIn(histClip);
            float3 b = tdKarisIn(cur);
            outC = tdKarisOut(lerp(a, b, alpha));
        } else {
            outC = lerp(histClip, cur, alpha);
        }
        outLen = len;
    }
    gTdOut[px] = float4(max(outC, float3(0.0)), outLen);
}

// this frame's guides become the previous frame's (after csTemporalDenoise, as its own dispatch)
[shader("compute")]
[numthreads(8, 8, 1)]
void csTemporalGuidesStore(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gTd.size.x || tid.y >= gTd.size.y) return;
    uint2 px = tid.xy;
    uint fl = gTd.size.w;
    gTdPrevDepth[px] = gTdDepth[px];
    if ((fl & TD_FLAG_NORMAL) != 0u) gTdPrevNormal[px] = gTdNormal[px];
    if ((fl & TD_FLAG_OBJECT_ID) != 0u) gTdPrevObjectId[px] = gTdObjectId[px];
}

#endif  // LUNA_TEMPORAL_DENOISE_SLANG
