// GPU Wavefront Path Tracer — Luna v3 M2 streaming path pool
//
// The pool holds P path SLOTS (P from vram_budget::plan, independent of the image size: ~3.6 - 4 M on a 4 GB GPU,
// ~20 M on 16 GB, ~30 M on 24 GB and up, where one storage buffer's 4 GB maxStorageBufferRange caps the shadow queue). A render is a sequence of ROUNDS of at most 8 samples per still-active pixel;
// each round is a sequence of wavefront STEPS until its work is done:
//   csWfRefill    every slot freed in the previous step takes the next (active pixel, sample) work item from a global
//                 atomic cursor and starts its camera ray (bounce 0) — paths of every depth share each step, so the
//                 queues stay full through deep bounces and late adaptive samples
//   csWfIntersect RT-core closest hit, light / dome hits, fog; hits are routed to the simple or SVM shade queue
//   csWfShade     material, NEE shadow-ray enqueue, BSDF bounce (+ ray-cone propagation)
//   csWfShadow    ONE fused shadow queue (+ a separate MNEE queue only when caustic glass exists): unoccluded light is
//                 added straight into the pixel's sums with FP32 atomics, no serialized slots, no barriers between them
//   csWfExit      paths that ended this step add their own radiance to the pixel's sums; their slots are freed
// csWfResolve runs once per round (and once before the first): sums -> means (gAccum / gGbufPosObj / gOutColor /
// guides), the MoonRay / Cycles even-odd adaptive test, and the compaction of the active-pixel work list.
// No 1x1x1 dispatches: every stage's LAST workgroup (wfLastGroup) writes the next stage's indirect arguments.
// Determinism: work item i is (activeList[i % A], round sample i / A); a path's Owen-scrambled Sobol index is its
// pixel's sample index (qmcSample = sampleIdx, px = the full-frame pixel), whichever slot and step trace it.
// Hyper-specialized kernels (0/1/2/4/5 exclude bsdf.slang/svm.slang, 3 excludes RayQuery when it can).
// reconstructHit skips the previous-frame position; the DLSS-RR motion vector asks for it (reconstructPrevPos).
#define WF_NEED_MOTION 0
#include "common.slang"
#include "ray_cones.slang"
// M4 path guiding (guide.slang): its parameter block (binding 43) also carries the scene AABB the Morton ray sort
// quantises against; bindings 43..48 (the module's defaults collide with gUv1 at 50). build.rs passes the same
// numbers to the standalone csWfGuideRecord / csWfGuideFit kernels.
#define GUIDE_BIND_PARAMS 43
#define GUIDE_BIND_CELLS 44
#define GUIDE_BIND_STATS 45
#define GUIDE_BIND_ACCUM 46
#define GUIDE_BIND_SAMPLES 47
#define GUIDE_BIND_SAMPLE_COUNT 48
#define GUIDE_NO_ENTRY_POINTS
#include "guide.slang"

#ifndef WF_STAGE
#define WF_STAGE 0
#endif
// LUNA-NEXT rank 3: 1 = the shade stage's raygen entry with hardware SER (rgWfShade), built only by build.rs's
// `_ser` kernels; 0 = the compute kernels.
#ifndef WF_SER
#define WF_SER 0
#endif
#ifndef WF_ENABLE_MEDIA
#define WF_ENABLE_MEDIA 1
#endif
#ifndef WF_ENABLE_MNEE
#define WF_ENABLE_MNEE 1
#endif
// M5-B §5: the shadow stage's MNEE is caustics_vcm.slang's multi-interface nested-glass chain solver (its CvParams
// at binding 72 = CV_BIND_PARAMS, renderer.rs CAUSTIC_BIND_PARAMS). Only the shadow kernels include it.
// Luna M5 Slice D: the shade stage gathers the caustic photon map (evalCausticPhotonGather, bindings 72..76) at a
// camera path's first rough surface. WF_ENABLE_CAUSTIC_PHOTONS=0 builds a shade kernel without it.
#ifndef WF_ENABLE_CAUSTIC_PHOTONS
#define WF_ENABLE_CAUSTIC_PHOTONS 1
#endif
#if (WF_ENABLE_MNEE && defined(WF_STAGE) && (WF_STAGE == 4)) || (WF_ENABLE_CAUSTIC_PHOTONS && defined(WF_STAGE) && (WF_STAGE == 3))
#define CV_BIND_PARAMS 72
#include "caustics_vcm.slang"
#endif
#ifndef WF_ENABLE_SSS
#define WF_ENABLE_SSS 1
#endif
// M4: `_aov` kernels write the render's AOVs (gAovSum, binding 49); the host binds them only when an AOV is asked
// for, so a render without AOVs runs the same code as before (zero overhead).
#ifndef WF_ENABLE_AOVS
#define WF_ENABLE_AOVS 0
#endif
// M4: shadow kernels that also attenuate by the 3D grid volumes (ratio tracking); bound when the scene has volumes.
#ifndef WF_SHADOW_MEDIA
#define WF_SHADOW_MEDIA 0
#endif

#if (WF_STAGE == 2) || (WF_STAGE == 3)
#include "lights.slang"
#endif

#if (WF_STAGE == 3)
// Projected decals over every surface hit (evaluateMaterial lays them only under RT_ENABLE_DECALS)
#define RT_ENABLE_DECALS 1
#include "decals.slang"
#include "bsdf.slang"
#endif

// The shadow kernels of a scene with materials whose see-through comes from their node programs (MAT_CUT: a pattern, a
// mask that mixes a Transparent BSDF in, a coloured film): a ray that meets one runs its program there
#if (WF_STAGE == 4) && WF_SHADOW_CUT
#include "bsdf.slang"
#include "cut.slang"
#endif

// Luna Rank 12: the `_spectral` intersect / shade kernels (WF_SPECTRAL = 1, renderer.rs picks them for a final render
// with `rostrum:rt:spectral`) carry four wavelengths per path (spectral.slang): WfTp, the throughput and every
// colour factor along the path, is float4 there and float3 here. The wfSp* helpers below turn the RGB inputs into
// the path's spectrum and a spectral contribution back into linear RGB; in the RGB kernels each one is the identity,
// so those kernels compile to what they were.
#ifndef WF_SPECTRAL
#define WF_SPECTRAL 0
#endif
#if WF_SPECTRAL
#if (WF_STAGE == 3)
#define SPECTRAL_WITH_BSDF 1
#endif
#include "spectral.slang"
typedef float4 WfTp;
#else
typedef float3 WfTp;
#endif
// sceneParams.z bit 6 (renderer.rs build_camera_uniforms): this render runs the spectral kernels, so the path
// state's guideEmit.y holds the normal guide in its low 16 bits and the 4th wavelength's throughput in its high 16
// (the shared refill and exit kernels read it at run time)
static const uint WF_SCENE_SPECTRAL = 64u;
// a see-through film is see-through behind sharp glass too (Cycles' Transparent Glass; aovFlags.x bit 1 is set with it)
static const uint WF_SCENE_FILM_GLASS = 128u;

// Luna (e): a spectral render's shadow rays keep their light at the path's four wavelengths in a side record of their
// own (an SoA buffer beside gWfShadows, indexed by the same queue slot; renderer.rs allocates it only when a spectral
// final runs, so an RGB shadow ray stays 48 bytes): x = half2(L.xy), y = half2(L.zw), z = asuint(the hero's sample u,
// spectral.slang specBeginU), w = 0. The spectral shadow kernel multiplies L by the glass it crosses at each wavelength
// (traceVisibilitySpectral4) before the film turns it into RGB; radAB keeps the RGB contribution for everything else.
// WF_SHADOW_SPEC_BIND = renderer.rs WF_SHADOW_SPEC_BIND.
#if WF_SPECTRAL
[[vk::binding(71, 0)]] RWStructuredBuffer<uint4> gWfShadowSpec;
#endif

// a linear Rec.709 reflectance / multiplier (material, volume albedo, tint) at the path's wavelengths
WfTp wfSpR(float3 c) {
#if WF_SPECTRAL
    return specReflect(c);
#else
    return c;
#endif
}

// a linear Rec.709 illuminant (the dome, emission, a light without a colour temperature)
WfTp wfSpE(float3 c) {
#if WF_SPECTRAL
    return specIlluminant(c);
#else
    return c;
#endif
}

// an analytic light's radiance: Planck's law where the light gives a colour temperature (GpuLight.iesParams.z)
WfTp wfSpLight(uint li, float3 rad) {
#if WF_SPECTRAL
    float kelvin = gLights[li].iesParams.z;
    return (kelvin > 0.0) ? specBlackbody(rad, kelvin) : specIlluminant(rad);
#else
    return rad;
#endif
}

// Luna (e): the uniform scale clampLightSum (and the RGB sanitising) gave a contribution, applied to its form at the
// path's wavelengths (rgb = wfSpRgb(v) before, clamped = after)
WfTp wfSpClampLike(WfTp v, float3 rgb, float3 clamped) {
    float m = max(rgb.r, max(rgb.g, rgb.b));
    return (m > 0.0) ? v * (max(clamped.r, max(clamped.g, clamped.b)) / m) : v * 0.0;
}

// a contribution at the path's wavelengths -> linear RGB (the film's estimate)
float3 wfSpRgb(WfTp v) {
#if WF_SPECTRAL
    return specToRgb(v);
#else
    return v;
#endif
}

float wfSpMax(WfTp v) {
#if WF_SPECTRAL
    return max(max(v.x, v.y), max(v.z, v.w));
#else
    return max(v.r, max(v.g, v.b));
#endif
}

// Beer-Lambert over length t with absorption sigma (linear Rec.709 colour)
WfTp wfSpTransmit(float3 sigma, float t) {
#if WF_SPECTRAL
    return exp(-specReflect(sigma) * t);
#else
    return exp(-sigma * t);
#endif
}

#if (WF_STAGE == 3)
// An evaluated BSDF (diffuse + specular lobes) at the path's wavelengths; cosV = dot(N, wo)
WfTp wfSpBsdf(EvalMaterial mat, BsdfEval ev, float cosV) {
#if WF_SPECTRAL
    return specReflect(ev.diffuse) + specSpecularLobe(mat, ev.specular, cosV);
#else
    return ev.diffuse + ev.specular;
#endif
}

// A sampled bounce's weight (f |cos| / pdf, its diffuse fraction diffFrac) at the path's wavelengths
WfTp wfSpWeight(EvalMaterial mat, float3 weight, float3 diffFrac, float cosV) {
#if WF_SPECTRAL
    return specReflect(weight * diffFrac) + specSpecularLobe(mat, weight * (1.0 - diffFrac), cosV);
#else
    return weight;
#endif
}
#endif

// Push constants (32 bytes, renderer.rs record_wavefront_batches). p2 bits shared by every stage:
//   bit0 = rayQ parity (the queue intersect reads; shade writes the other), bits4..6 = bounce-0 light-tree split,
//   bit8 = exit-queue parity (refill reads exitQ[bit8]; intersect / shade / exit use exitQ[bit8] as the queue this
//   step's ended paths go to — the host passes 1 - refill's parity there), bit9 = the SVM shade kernel is dispatched,
//   bit10 = bounce-0 analytic shadow rays go to the separate MNEE queue, bit11 = the extended shade queue is split
//   off (WF_P2_EXT_SPLIT), bit12 = deep surface vertices take one NEE pick among the lights and the dome
//   (WF_P2_NEE_ONE), bit13 = SVM hits that need hair get their own queue (WF_P2_SVM_SPLIT).
struct WfPush {
    uint p0;          // refill / resolve / intersect / exit: the render's total spp (intersect: 0 = interactive);
                      // shade: 1 = the split-off queue (simple kernels: extended, WF_P2_EXT_SPLIT; SVM kernels: hair,
                      // WF_P2_SVM_SPLIT), 0 = the kernel's own queue
    uint p1;          // intersect / shade: number of distant lights (firstLocal); shadow: 1 = MNEE queue; resolve: mode bits
    uint p2;          // flags (above); resolve: doneSpp | nextSpp << 16
    uint poolSize;    // P: path slots (queue stride)
    uint width;       // render width in pixels (full-frame pixel index = y * width + x)
    uint height;      // render height in pixels
    uint shadowCapU;  // fused shadow queue capacity (entries)
    uint shadowCapM;  // MNEE shadow queue capacity (entries, stored after the fused queue; 0 = none)
};
[[vk::push_constant]] ConstantBuffer<WfPush> gPush;

static const uint WF_P2_MNEE_Q = 1024u;

// WfShadowRay.dirRngPxMeta.w (shadow meta) bits:
static const uint WF_SM_BOUNCE0 = 1u;        // the ray left the path's first vertex (bounce 0)
static const uint WF_SM_ODD = 2u;            // odd sample index (the adaptive test's even / odd luminance sums)
static const uint WF_SM_B0_TRANS = 4u;       // M4: the path's first surface sampled transmission ("transmission" AOV)
static const uint WF_SM_SC_PROBE = 8u;       // M4: the sample's shadow-catcher probe (blocked: catcher AOV 1 -> 0.25)
static const uint WF_SM_VOLUME = 16u;        // M4: NEE from a volume scatter vertex ("volume" AOV)
static const uint WF_SM_NBIN_SHIFT = 5u;     // M4: bits 5..7 = guiding normal bin of the vertex (7 = no training)
static const uint WF_SM_FILTER_NEG = 256u;   // M4: the sample's pixel-filter weight is negative
static const uint WF_SM_DEEP_SHIFT = 9u;     // M4: bits 9..12 = the sample's deep slot (15 = none)
// Wave 6 guiding propagation: dirRngPxMeta.y is not the glass rng but the index of a pending training sample at the
// PREVIOUS guided vertex (gGuideSamples, luma stored negated = not yet visible); csWfShadow makes it positive (x the
// shadow ray's visibility) when the ray is unoccluded, so that vertex learns the light its bounce reached indirectly
static const uint WF_SM_GUIDE_PROP = 0x2000u;
// LUNA-NEXT rank 8: an MNEE-queue ray toward a point-like light (distant, or a spot / sphere of radius <= 1 mm: the
// photon map's lights, renderer.rs photon_light_cdf): its SMS walks smooth mirrors too (caustics_vcm.slang A2)
static const uint WF_SM_PHOTON_LIGHT = 0x4000u;
// Dome shadow ray from a first rough surface seen inside / behind smooth solid glass (bounce >= 1, !seenRough):
// csWfShadow passes glassRng = -2.0 so smooth glass attenuates by Fresnel instead of blocking 100% black.
static const uint WF_SM_NESTED_DOME = 0x8000u;
// bits 16..31: M4 guiding training weight (f16: luma of the light's radiance / its sampling pdf)
static const uint WF_SR_LINK_MASK = 0xFFFFFu;  // radAB.w bits 0..19: shadow-link tag; bits 20..31: light group (0 = none)
static const uint WF_P2_SVM_ON = 512u;
// Wave 23: plain hits shade in the lean core kernel even when other materials of the scene need the extended BSDF.
// Intersect sends a hit whose material needs it (instance route bit3: transmission, thin film, sheen, anisotropy,
// dispersion, procedural albedo / bump, hair, subsurface; or a hair instance) to the extended queue, which fills the
// simpleQ region from its top (gWfQueues[3P - 1 - i]); the core hits fill it from the bottom. A step's core +
// extended hits are at most its rays (<= P), so the two never meet. The host dispatches the extended kernel
// (wf_shade_ext / wf_shade_simple) over it with p0 = 1.
static const uint WF_P2_EXT_SPLIT = 2048u;
// Wave 23 (polyhaven_optics_portrait: shadow_ind 24 % of the GPU): a surface vertex at bounce >= WF_NEE_ONE_BOUNCE
// in a scene with both analytic lights and a dome casts ONE NEE shadow ray, not two (an analytic pick + the dome):
// the dome with probability WF_NEE_ONE_P_DOME, else the analytic pick (sun / light tree as before), its pdf times
// that choice's probability. Cycles and pbrt-v4 take one light sample per vertex the same way (the background is one
// of the lights). The vertex marks its BSDF ray (wfNeeOne, set beside its pdf), and every BSDF-hit MIS weight of a
// light that NEE could pick (dome, analytic light, sun disc, emissive mesh) multiplies the light pdf by the same
// probability, so the MIS pair still sums to 1: unbiased, only deep-bounce direct light gets a little noisier.
static const uint WF_P2_NEE_ONE = 4096u;
// Wave 24: Russian roulette starts at bounce 2 for diffuse / glossy (non-delta) bounces and at bounce 4 for
// transmission and near-mirror (roughness < 0.08) bounces; the survival probability stays Cycles' min(sqrt(max tp), 1)
// (floored at 0.05), so it is unbiased (a survivor carries 1 / p) and a bright path is almost never cut.
// Wave 24 (csWfExit only): nobody reads this render's OIDN albedo / normal guides (renderer.rs wf_skip_guides: a
// final frame read back now without denoise and without the albedo / normal AOV), so the exit skips their 6 FP32
// atomics per path. The resolve's guide images are then 0.
static const uint WF_P2_NO_GUIDES = 32768u;
// Wave 24 (csWfShadow / csWfExit): adaptive sampling is off for this render (no noise threshold), so nothing reads the
// even / odd luminance sums (csWfResolve's adaptive test only): their atomic per shadow ray and per path is skipped.
static const uint WF_P2_NO_LUM = 65536u;
// Wave 25 (csWfShadow / csWfExit / the volume NEE of a light that casts no shadow): nothing reads this render's
// diffuse / specular split (renderer.rs: the same final frame read back at once without denoise or the albedo /
// normal / diffuse / specular AOV as WF_P2_NO_GUIDES, and no adaptive test: WF_P2_NO_LUM, whose diffShare reads it).
// The specular part then goes into the diffuse sum: 3 FP32 atomics per path exit and per unoccluded shadow ray
// instead of 6 (accum was 15.4 % of the GPU on optics_portrait). The beauty is the same sum; the resolve's gamut
// compression then acts on diffuse + specular together (identical while both are inside Rec.709).
static const uint WF_P2_ONE_SUM = 131072u;
// LUNA-NEXT rank 3 (hardware Shader Execution Reordering): the queue's shade kernel runs as a ray-tracing raygen
// launch (rgWfShade, VK_EXT_ray_tracing_invocation_reorder) instead of a compute dispatch: its indirect args are the
// queue's thread count (vkCmdTraceRaysIndirectKHR's width), not its workgroups. One bit per queue (renderer.rs sets
// a queue's bit only when its kernel has a SER variant): simple, extended, SVM, hair SVM.
static const uint WF_P2_SER_SIMPLE = 262144u;
static const uint WF_P2_SER_EXT = 524288u;
static const uint WF_P2_SER_SVM = 1048576u;
static const uint WF_P2_SER_HAIR = 2097152u;

// A sample's diffuse and specular light into the pixel's sums (one sum under WF_P2_ONE_SUM)
void wfAddDiffSpec(uint sb, float3 d, float3 s) {
    if ((gPush.p2 & WF_P2_ONE_SUM) != 0u) {
        wfAtomicAddF3(sb + WF_SUM_DIFF, d + s);
    } else {
        wfAtomicAddF3(sb + WF_SUM_DIFF, d);
        wfAtomicAddF3(sb + WF_SUM_SPEC, s);
    }
}
// Wave 23: in a hair scene every SVM / SSS hit took wf_shade_svm (hair + bevel + 48 SVM registers) because a groom's
// per-point colour runs in SVM. Now the SVM hits that need hair (a hair instance or hair material) fill the svmQ
// region from its top (gWfQueues[4P - 1 - i]), shaded by wf_shade_svm with p0 = 1, and the rest (the SSS walk, other
// graphs) take the scene's lean SVM kernel (wf_shade_svm_sss8 ...). Never with bevel (that kernel is the full one).
static const uint WF_P2_SVM_SPLIT = 8192u;
static const uint WF_NEE_ONE_BOUNCE = 2u;
static const float WF_NEE_ONE_P_DOME = 0.5;

// gWfCounters (uint, WFC_COUNT = 9408 entries = 37632 bytes; filled with 0 by the host at render start):
static const uint WFC_RAYQ0 = 0u;          // 0, 1: rayQ[0], rayQ[1] counts
static const uint WFC_SIMPLE = 2u;         // simple shade queue count
static const uint WFC_SVM = 3u;            // SVM shade queue count
static const uint WFC_SHADOW = 4u;         // fused shadow queue count
static const uint WFC_SHADOW_M = 5u;       // MNEE shadow queue count
static const uint WFC_EXITQ0 = 6u;         // 6, 7: exitQ[0], exitQ[1] counts (ended paths; refill's free slots)
static const uint WFC_ARGS_REFILL = 8u;    // 8..10 indirect dispatch args (x, 1, 1)
static const uint WFC_ARGS_ISECT = 11u;    // 11..13
static const uint WFC_ARGS_SIMPLE = 14u;   // 14..16
static const uint WFC_DONE_REFILL = 17u;   // finished-workgroup counters of the last-group epilogues
static const uint WFC_DONE_ISECT = 18u;
// 19 = OIDN pack's "has specular" flag (oidn_pack.slang, between renders)
static const uint WFC_ARGS_SVM = 20u;      // 20..22
static const uint WFC_ARGS_SHADOW = 23u;   // 23..25
static const uint WFC_ARGS_SHADOW_M = 26u; // 26..28
static const uint WFC_DONE_SHADE = 29u;    // shared by the simple and SVM shade kernels
static const uint WFC_DONE_RESOLVE = 30u;
static const uint WFC_SHADE_GROUPS = 31u;  // simple + SVM + extended shade workgroups of this step
static const uint WFC_EXT = 32u;           // Wave 23: extended shade queue count (WF_P2_EXT_SPLIT)
static const uint WFC_ARGS_EXT = 33u;      // 33..35
static const uint WFC_SVM_HAIR = 36u;      // Wave 23: hair SVM shade queue count (WF_P2_SVM_SPLIT)
static const uint WFC_ARGS_SVM_HAIR = 37u; // 37..39
// 40..95: free (the M2 64-bin direction sort's, replaced by the M4 Morton sort at WFC_SORT_HIST; 32..39 Wave 23)
static const uint WFC_ARGS_EXIT = 160u;    // 160..162
static const uint WFC_CURSOR = 163u;       // work items taken this round
static const uint WFC_WORK_TOTAL = 164u;   // work items of this round (active pixels x round spp)
static const uint WFC_ACTIVE_COUNT = 165u; // active pixels this round (gWfQueues[6P ..])
static const uint WFC_LIST_APPEND = 166u;  // resolve's append cursor into the next round's active list
static const uint WFC_FREE_IDENT = 167u;   // 1 = exitQ[0] is "every slot" (round start), no list stored
static const uint WFC_MSORT_ON = 172u;     // M3 material sort: bitmask of queues (0=simple,1=ext,2=svm,3=svmHair) sorted into rayQ[ia]
static const uint WFC_MSORT_HIST = 192u;   // 192..703: 512-bin histogram across eligible queues (hashed past binsPerQ)
static const uint WFC_MSORT_OFF = 704u;    // 704..1215: the bins' exclusive prefix offsets
static const uint WF_MSORT_MIN_HITS = 32768u;
static const uint WFC_SORT_SKIP = 173u;    // M4 ray sort: 1 = this step's queue was copied unsorted (< 128 K rays)
static const uint WFC_SORT_HIST = 1216u;   // 1216..5311: M4 4096-bin Morton ray-sort histogram
static const uint WFC_SORT_OFF = 5312u;    // 5312..9407: its exclusive prefix offsets (scatter cursors)
static const uint WFC_COUNT = 9408u;       // gWfCounters entries (renderer.rs WF_COUNTERS_BYTES = 4 * this)
static const uint WFC_STATUS = 168u;       // 168..171, copied to the host after each batch: pending (paths live or
                                           // work left), work total, cursor, active pixels

// gWfQueues (uint), P = poolSize: [0, P) rayQ0, [P, 2P) rayQ1, [2P, 3P) simpleQ, [3P, 4P) svmQ, [4P, 5P) exitQ0,
// [5P, 6P) exitQ1, [6P, 6P + width * height) the active-pixel work list (full-frame pixel indices, Morton 8x8 order).
// gWfRay / gWfAcc (the path state's two halves, Wave 24) / gWfHits are indexed by slot; gWfShadows: [0, shadowCapU) fused queue, then the MNEE queue.

static const float2 WF_R2_ALPHA = float2(0.7548776662466927, 0.5698402909980532);

uint2 wfPxOf(uint fullPx) {
    uint w = max(gPush.width, 1u);
    return uint2(fullPx % w, fullPx / w);
}

float3 wfSanitize(float3 v) {
    return select(isfinite(v) & (v > 0.0), v, float3(0.0));
}

// Warp-level atomic queue compaction: 1 global atomic per 32-thread warp instead of 32. `counterIdx` must be the same
// for every lane that calls it together (the first lane's counter takes the whole warp's count); lanes that append to
// one of two queues call wfAtomicAlloc2.
uint wfAtomicAlloc(uint counterIdx) {
    uint laneOff = WavePrefixCountBits(true);
    uint waveTot = WaveActiveCountBits(true);
    uint baseSlot = 0u;
    if (WaveIsFirstLane()) {
        InterlockedAdd(gWfCounters[counterIdx], waveTot, baseSlot);
    }
    return WaveReadLaneFirst(baseSlot) + laneOff;
}

// The same for lanes that each append to one of two queues: `toB` picks counterB, else counterA. Each queue is counted
// on its own. (wfAtomicAlloc(toB ? b : a) gave a mixed warp places in the first lane's queue only: rays written over
// others' or never traced, and places no one wrote, whose ray of an earlier step was traced again; level bands of
// +-1..5 % on a matt backdrop that no number of samples removed, 2026-12-23.)
uint wfAtomicAlloc2(uint counterA, uint counterB, bool toB) {
    uint offA = WavePrefixCountBits(!toB);
    uint offB = WavePrefixCountBits(toB);
    uint totA = WaveActiveCountBits(!toB);
    uint totB = WaveActiveCountBits(toB);
    uint baseA = 0u;
    uint baseB = 0u;
    if (WaveIsFirstLane()) {
        if (totA > 0u) InterlockedAdd(gWfCounters[counterA], totA, baseA);
        if (totB > 0u) InterlockedAdd(gWfCounters[counterB], totB, baseB);
    }
    baseA = WaveReadLaneFirst(baseA);
    baseB = WaveReadLaneFirst(baseB);
    return toB ? (baseB + offB) : (baseA + offA);
}

uint wfReadCounter(uint idx) {
    uint v = 0u;
    InterlockedAdd(gWfCounters[idx], 0u, v);
    return v;
}

void wfSetCounter(uint idx, uint v) {
    uint old = 0u;
    InterlockedExchange(gWfCounters[idx], v, old);
}

void wfWriteArgs(uint idx, uint groupsX) {
    wfSetCounter(idx + 0u, groupsX);
    wfSetCounter(idx + 1u, 1u);
    wfSetCounter(idx + 2u, 1u);
}

// Last-workgroup epilogue (CUDA's threadfence-reduction pattern) instead of a 1x1x1 csWfPrepDispatch drain: every
// thread of the group calls it in uniform control flow after its work; each group's thread 0 counts the group done
// (after a group barrier and a device memory barrier, so the group's queue appends are visible), and exactly one
// thread — thread 0 of the last group to finish — gets `true`, resets the done counter and writes the next stage's
// indirect arguments (reading every counter with atomics).
// `wfLastUnits`: the group counts `units` done instead of 1 (the shade epilogue counts threads: a compute shade group
// is 64 of them, a SER raygen invocation one, so compute and raygen shade launches share one epilogue).
#if !WF_SER
groupshared uint gsWfIsLast;
bool wfLastGroup(uint localIdx, uint doneIdx, uint totalGroups) {
    return wfLastUnits(localIdx, doneIdx, totalGroups, 1u);
}
bool wfLastUnits(uint localIdx, uint doneIdx, uint totalUnits, uint units) {
    DeviceMemoryBarrier();
    GroupMemoryBarrierWithGroupSync();
    if (localIdx == 0u) {
        uint prev = 0u;
        InterlockedAdd(gWfCounters[doneIdx], units, prev);
        gsWfIsLast = (prev + units >= max(totalUnits, 1u)) ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    bool last = (localIdx == 0u) && (gsWfIsLast != 0u);
    if (last) {
        DeviceMemoryBarrier();
        wfSetCounter(doneIdx, 0u);
    }
    return last;
}
#endif

uint wfPackOct(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    float2 o = (n.z >= 0.0) ? n.xy : ((1.0 - abs(n.yx)) * select(n.xy >= 0.0, float2(1.0), float2(-1.0)));
    uint x = uint(clamp(o.x * 0.5 + 0.5, 0.0, 1.0) * 65535.0 + 0.5);
    uint y = uint(clamp(o.y * 0.5 + 0.5, 0.0, 1.0) * 65535.0 + 0.5);
    return (x & 0xFFFFu) | ((y & 0xFFFFu) << 16u);
}

float3 wfUnpackOct(uint p) {
    float2 o = float2(float(p & 0xFFFFu), float(p >> 16u)) * (2.0 / 65535.0) - 1.0;
    float3 n = float3(o.x, o.y, 1.0 - abs(o.x) - abs(o.y));
    if (n.z < 0.0) {
        float2 s = select(n.xy >= 0.0, float2(1.0), float2(-1.0));
        n.xy = (1.0 - abs(n.yx)) * s;
    }
    return normalize(n);
}

// Rank 12 spectral kernels: an octahedral normal in 8 + 8 bits (the OIDN normal guide, guideEmit.y's low half)
uint wfPackOct16(float3 n) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    float2 o = (n.z >= 0.0) ? n.xy : ((1.0 - abs(n.yx)) * select(n.xy >= 0.0, float2(1.0), float2(-1.0)));
    uint x = uint(clamp(o.x * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5);
    uint y = uint(clamp(o.y * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5);
    return (x & 0xFFu) | ((y & 0xFFu) << 8u);
}

float3 wfUnpackOct16(uint p) {
    float2 o = float2(float(p & 0xFFu), float((p >> 8u) & 0xFFu)) * (2.0 / 255.0) - 1.0;
    float3 n = float3(o.x, o.y, 1.0 - abs(o.x) - abs(o.y));
    if (n.z < 0.0) {
        float2 s = select(n.xy >= 0.0, float2(1.0), float2(-1.0));
        n.xy = (1.0 - abs(n.yx)) * s;
    }
    return normalize(n);
}

uint wfPackBary(float2 b) {
    uint x = uint(clamp(b.x, 0.0, 1.0) * 65535.0 + 0.5);
    uint y = uint(clamp(b.y, 0.0, 1.0) * 65535.0 + 0.5);
    return (x & 0xFFFFu) | ((y & 0xFFFFu) << 16u);
}

float2 wfUnpackBary(uint p) {
    return float2(float(p & 0xFFFFu), float(p >> 16u)) * (1.0 / 65535.0);
}

// A hit's barycentrics worked out again from its ray. The hit record keeps them in 16 bits each, a lattice of 1/65535 of
// the triangle: nothing on a mesh, but 3 mm on a floor of one 200 m square, where every shadow ray left from the nearest
// lattice point and a contact shadow's edge came out as a row of teeth (a mouse, a kettle: its foot 1 mm over the
// start scene's ground), and textures stepped with it. The record only says which triangle it was, and roughly where:
// a ray that meets it elsewhere (its triangle has moved since) keeps what was recorded.
float2 wfRefineBary(uint instIdx, uint primIdx, float2 bary, float3 origin, float3 dir, float t) {
    GpuInstance inst = gInstances[instIdx];
    if (instIsCurves(inst)) return bary;
    float3 v0 = gVertices[inst.vertexOffset + gIndices[inst.indexOffset + primIdx * 3u + 0u]].pos;
    float3 e1 = gVertices[inst.vertexOffset + gIndices[inst.indexOffset + primIdx * 3u + 1u]].pos - v0;
    float3 e2 = gVertices[inst.vertexOffset + gIndices[inst.indexOffset + primIdx * 3u + 2u]].pos - v0;
    float3 n = cross(e1, e2);
    float nn = dot(n, n);
    if (!(nn > 0.0)) return bary;
    float3 p = instWorldToObjectPoint(inst, origin + dir * t) - v0;
    float2 b = float2(dot(cross(p, e2), n), dot(cross(e1, p), n)) / nn;
    return all(abs(b - bary) < 3.0 / 65535.0) ? b : bary;
}

uint wfPackFrac10(float3 f) {
    uint r = uint(clamp(f.r, 0.0, 1.0) * 1023.0 + 0.5);
    uint g = uint(clamp(f.g, 0.0, 1.0) * 1023.0 + 0.5);
    uint b = uint(clamp(f.b, 0.0, 1.0) * 1023.0 + 0.5);
    return (r & 0x3FFu) | ((g & 0x3FFu) << 10u) | ((b & 0x3FFu) << 20u);
}

float3 wfUnpackFrac10(uint p) {
    return float3(float(p & 0x3FFu), float((p >> 10u) & 0x3FFu), float((p >> 20u) & 0x3FFu)) * (1.0 / 1023.0);
}

// specFrac.w (Wave 6): bits 0..26 = the first real surface's BSDF diffuse fraction (9 bits per channel), bits 27..29
// = the path's volume scatter count (wfVolBounces, saturating at 7); bit 30 stays 0 (never a NaN / Inf pattern: the
// exponent's top bit is never set); bit 31 (the sign, harmless) = WF_MNEE_CULL below
static const uint WF_VOLB_SHIFT = 27u;
static const uint WF_VOLB_MASK = 7u << 27u;
// Wave 22 world-fog multiple scattering: a ray continuing from a free-flight scatter in the world fog carries this
// (negative = a volume vertex) as its lastBsdfPdf. Its segment's direct light was the fog NEE's (wfEvalEquiangularFog,
// no MIS), so the ray gathers indirect light only: a light / sun / dome / light-tree emitter it reaches adds nothing.
// Real phase pdfs are >= ~1.7e-3 (HG, |g| <= 0.92) or >= 1e-8 (grid volumes), never this small.
static const float WF_FOG_IND_PDF = 1e-30;
bool wfIsFogIndPdf(float absPdf) {
    return absPdf < 1e-20;
}
// Rank 10: a fog scatter's mark is its real sampling pdf times WF_FOG_PDF_SCALE (phase / guide mixture pdfs lie in
// ~[8e-4, 30], so the mark stays in [8e-29, 3e-24]: a normal float, still a WF_FOG_IND_PDF-class mark); the next vertex
// reads the pdf back for the fog vertex's guiding training (wfGuideProp)
static const float WF_FOG_PDF_SCALE = 1e-25;
// Wave 12 MNEE / path-tracer partition (Cycles PATH_MNEE_CULL_LIGHT_CONNECTION, made exact): set when the path's
// bounce-0 vertex sent its analytic NEE through the MNEE queue (wfMneeReceiverActive) and sampled a rough
// reflection, and kept while every later vertex is a REFRACTION through smooth solid caustic glass (the glass MNEE's
// chain solver walks, <= 4 interfaces). While set, the light connections MNEE already made at bounce 0 are culled
// from the BSDF path: an analytic light (or emissive-mesh light) hit after >= 1 such interface, and the transmission
// NEE at such a glass vertex. Without it the floor -> glass -> glass -> light caustic was counted twice (MNEE + the
// filter_glossy chain's own light hit / transmission NEE pair).
static const uint WF_MNEE_CULL = 0x80000000u;
static const uint WF_MNEE_MAX_IFACES = 4u;   // caustics_vcm.slang cvMneeSeedStraight's chain budget

uint wfPackFrac9(float3 f) {
    uint r = uint(clamp(f.r, 0.0, 1.0) * 511.0 + 0.5);
    uint g = uint(clamp(f.g, 0.0, 1.0) * 511.0 + 0.5);
    uint b = uint(clamp(f.b, 0.0, 1.0) * 511.0 + 0.5);
    return (r & 0x1FFu) | ((g & 0x1FFu) << 9u) | ((b & 0x1FFu) << 18u);
}

float3 wfB0Frac(WfPathState st) {
    uint p = asuint(st.specFrac.w);
    return float3(float(p & 0x1FFu), float((p >> 9u) & 0x1FFu), float((p >> 18u) & 0x1FFu)) * (1.0 / 511.0);
}

void wfSetB0Frac(inout WfPathState st, float3 f) {
    st.specFrac.w = asfloat(wfPackFrac9(f) | (asuint(st.specFrac.w) & (WF_VOLB_MASK | WF_MNEE_CULL)));
}

bool wfMneeCull(WfPathState st) {
    return (asuint(st.specFrac.w) & WF_MNEE_CULL) != 0u;
}

void wfSetMneeCull(inout WfPathState st, bool on) {
    uint p = asuint(st.specFrac.w) & ~WF_MNEE_CULL;
    st.specFrac.w = asfloat(on ? (p | WF_MNEE_CULL) : p);
}

// Wave 20 Cycles filter_glossy blur (integrator/surface_shader.h surface_shader_prepare_closures, filter_glossy 1,
// Blender's own): every BSDF closure's alpha is raised to blur = 0.5 sqrt(1 - min_ray_pdf), where
// min_ray_pdf is the smallest BSDF / phase pdf of the path's non-singular bounces so far (singular ones, pdf 1.0
// here, add nothing). After a diffuse bounce (pdf <= 1/pi) that is alpha >= 0.41. The path carries
// round(blur * 30) (0..15, monotonic: max over its bounces) in the low 4 mantissa bits of dirPdfTpFlags.y
// (lastBsdfPdf: a relative change <= 2^-19 to its MIS weight; the sign bit, the volume mark, is untouched).
static const uint WF_BLUR_BITS = 0xFu;

float wfCyclesBlurAlpha(float pdf) {
    float p = abs(pdf);
    return (p < 1.0) ? 0.5 * sqrt(1.0 - p) : 0.0;
}

float wfPathBlurAlpha(WfPathState st) {
    return float(st.dirPdfTpFlags.y & WF_BLUR_BITS) * (0.5 / 15.0);
}

// lastBsdfPdf for the next ray, carrying the path's blur raised by this bounce's (unguided) pdf
uint wfPackPdfBlur(float pdfOut, float blurPrev, float bouncePdf) {
    float b = max(blurPrev, wfCyclesBlurAlpha(bouncePdf));
    uint code = min(uint(b * 30.0 + 0.5), 15u);
    return (asuint(pdfOut) & ~WF_BLUR_BITS) | code;
}

// What kind of ray the current one is, by the lobe it left the last vertex on (dirPdfTpFlags.z's two sign bits: the
// throughput's halves there are never negative). It says which things the ray sees (an item's ray visibility).
static const uint WF_KIND_DIFFUSE = 0u;
static const uint WF_KIND_GLOSSY = 0x8000u;
static const uint WF_KIND_TRANSMISSION = 0x80000000u;
static const uint WF_KIND_VOLUME = 0x80008000u;

void wfSetKind(inout WfPathState st, uint kind) {
    st.dirPdfTpFlags.z = (st.dirPdfTpFlags.z & ~WF_KIND_VOLUME) | kind;
}

// The TLAS mask of the current ray: the camera's until it is scattered (see-through layers it passes scatter nothing),
// then its kind's.
uint wfRayMask(WfPathState st, uint step, uint flags) {
    if (wfCyclesBounce(step, flags) == 0u) return RAY_CAMERA;
    uint kind = st.dirPdfTpFlags.z & WF_KIND_VOLUME;
    return (kind == WF_KIND_DIFFUSE) ? RAY_DIFFUSE : (kind == WF_KIND_GLOSSY) ? RAY_GLOSSY
        : (kind == WF_KIND_TRANSMISSION) ? RAY_TRANSMISSION : RAY_VOLUME;
}

uint wfVolBounces(WfPathState st) {
    return (asuint(st.specFrac.w) >> WF_VOLB_SHIFT) & 7u;
}

void wfSetVolBounces(inout WfPathState st, uint n) {
    st.specFrac.w = asfloat((asuint(st.specFrac.w) & ~WF_VOLB_MASK) | (min(n, 7u) << WF_VOLB_SHIFT));
}

// The shot's bounce limits (sceneParams.y, renderer.rs pack_bounce_limits): how often a path may scatter in all and by
// kind, as Cycles counts them. See-through layers are no scatter: they have a limit of their own.
uint wfMaxBounces() { return gCam.sceneParams.y & 63u; }
uint wfMaxDiffuse() { return (gCam.sceneParams.y >> 6u) & 31u; }
uint wfMaxGlossy() { return (gCam.sceneParams.y >> 11u) & 31u; }
uint wfMaxTransmission() { return (gCam.sceneParams.y >> 16u) & 31u; }
uint wfMaxSeeThrough() { return (gCam.sceneParams.y >> 21u) & 31u; }

// Volume scatter vertices past it still take NEE but the path ends there; 8 = no limit (the counter stops at 7;
// wfMaxBounces still ends the path)
uint wfMaxVolumeBounces() { return (gCam.sceneParams.y >> 26u) & 15u; }

// How often the path has scattered so far by kind: the low 5 mantissa bits of the three emission floats (the cold half;
// a change of the emission by at most 2^-18). They stop at 31, which as a limit is none.
static const uint WF_COUNT_BITS = 31u;
uint wfDiffuseCount(WfPathState st) { return st.slotPx.w & WF_COUNT_BITS; }
uint wfGlossyCount(WfPathState st) { return st.guideEmit.z & WF_COUNT_BITS; }
uint wfTransmissionCount(WfPathState st) { return st.guideEmit.w & WF_COUNT_BITS; }

// path flag bit 9: the scatter this ray left on was one past its kind's limit. The ray still finds the light the last
// vertex's MIS left to it, and the path ends on the surface it meets (Cycles PATH_RAY_TERMINATE_ON_NEXT_SURFACE).
static const uint WF_LAST_RAY = 0x200u;
// The ray goes on through the see-through surface it met (its hit record is still in gWfHits): from the same origin, along
// the same line, to the next surface after it. The origin is not pushed past the surface: another one in the very same
// place (a drawing laid on a pane that is faded out) would be jumped over. All that measures from the vertex the ray left,
// its cone, the distance of a light it hits, holds as if nothing had been in between; what it went through on the way
// (fog, smoke, a scattering solid) counts from the surface passed.
static const uint WF_SAME_LINE = 0x400u;

// Whether a surface comes after the one passed: farther along the line, or as far and later in the scene. One order for
// all, so those in one place are met one after the other, each once. (A line meets a triangle once.)
bool wfAfter(uint inst, uint prim, float t, WfHitRecord past) {
    if (t != past.t) return t > past.t && (inst != past.instIdx || prim != past.primIdx);
    return inst > past.instIdx || (inst == past.instIdx && prim > past.primIdx);
}

// diffTpB.w (Wave 18): bits 0..15 = the throughput's blue as a half (as red and green in dirPdfTpFlags.z), bits
// 16..30 = the absorbing solid dielectric the path is travelling inside: its material index + 1, 0 = none (air, a
// clear solid, or untracked); bit 31 (Wave 23) = the vertex the current ray left took one NEE pick (wfNeeOne). Every segment the path travels inside it loses exp(-sigmaA * length) (Beer-Lambert),
// whatever surface the segment ends on: the pool floor under water, a submerged prop, the water's own top from
// below. Set when the path refracts into such a solid, cleared when it refracts out of it.
static const uint WF_MEDIUM_NONE = 0u;

// Rank 12 spectral kernels: the 4th wavelength's throughput is the half in guideEmit.y's high 16 bits (the cold
// half: csWfIntersect's spectral build loads it before reading the throughput)
WfTp wfGetTp(WfPathState st) {
    float2 rg = unpackHalf2(st.dirPdfTpFlags.z & ~WF_KIND_VOLUME);
#if WF_SPECTRAL
    return float4(rg.x, rg.y, unpackHalf2(asuint(st.diffTpB.w) & 0xFFFFu).x, unpackHalf2(st.guideEmit.y >> 16u).x);
#else
    return float3(rg.x, rg.y, unpackHalf2(asuint(st.diffTpB.w) & 0xFFFFu).x);
#endif
}

void wfSetTp(inout WfPathState st, WfTp tp) {
    st.dirPdfTpFlags.z = (st.dirPdfTpFlags.z & WF_KIND_VOLUME) | packHalf2(max(tp.rg, float2(0.0)));
    st.diffTpB.w = asfloat((asuint(st.diffTpB.w) & 0xFFFF0000u) | (packHalf2(float2(tp.b, 0.0)) & 0xFFFFu));
#if WF_SPECTRAL
    st.guideEmit.y = (st.guideEmit.y & 0xFFFFu) | ((packHalf2(float2(tp.w, 0.0)) & 0xFFFFu) << 16u);
#endif
}

static const uint WF_MEDIUM_MAX = 0x7FFFu;
static const uint WF_NEE_ONE_FLAG = 0x80000000u;

uint wfGetMedium(WfPathState st) {
    return (asuint(st.diffTpB.w) >> 16u) & WF_MEDIUM_MAX;
}

void wfSetMedium(inout WfPathState st, uint medium) {
    st.diffTpB.w = asfloat((asuint(st.diffTpB.w) & (0xFFFFu | WF_NEE_ONE_FLAG)) | ((medium & WF_MEDIUM_MAX) << 16u));
}

// Wave 23 WF_P2_NEE_ONE: the surface vertex the current ray left took one NEE pick (light or dome). Only a ray that
// left a surface reads it (a volume vertex's NEE is wfVolumeNee's own).
bool wfNeeOne(WfPathState st) {
    return (asuint(st.diffTpB.w) & WF_NEE_ONE_FLAG) != 0u;
}

void wfSetNeeOne(inout WfPathState st, bool on) {
    st.diffTpB.w = asfloat((asuint(st.diffTpB.w) & ~WF_NEE_ONE_FLAG) | (on ? WF_NEE_ONE_FLAG : 0u));
}

// The probability the BSDF-hit MIS of a light multiplies its NEE pdf by: 1, or the one-pick share of its kind
float wfNeeOneSel(WfPathState st, bool lastWasVolume, bool isDome) {
    if (lastWasVolume || !wfNeeOne(st)) return 1.0;
    return isDome ? WF_NEE_ONE_P_DOME : (1.0 - WF_NEE_ONE_P_DOME);
}

#if (WF_STAGE == 2) || (WF_STAGE == 3)
// Light linking of a light the current ray finds: what the ray left must be lit by it. The slot's hit record is still that
// surface's; a scatter in a volume has put its receiver set there.
bool wfLeftLitBy(uint li, uint slot, bool lastWasVolume) {
    uint left = gWfHits[slot].instIdx;
    return lastWasVolume ? lightReachesVolume(gLights[li], left) : lightReachesInstance(gLights[li], left);
}
#endif

uint4 wfPackRadAB(float3 a, float3 b) {
    return uint4(packHalf2(a.rg), packHalf2(float2(a.b, b.r)), packHalf2(b.gb), 0u);
}

void wfUnpackRadAB(uint4 p, out float3 a, out float3 b) {
    float2 h0 = unpackHalf2(p.x);
    float2 h1 = unpackHalf2(p.y);
    float2 h2 = unpackHalf2(p.z);
    a = float3(h0.x, h0.y, h1.x);
    b = float3(h1.y, h2.x, h2.y);
}

// --- Path slot fields (common.slang WfPathState) ---
// slotPx.y (M4 layout): bits 0..16 = the pixel's sample index (up to 131071 samples per pixel), bit 17 = the film is
// see-through behind glass (WF_SCENE_FILM_GLASS) and every surface so far was sharp glass passed through, bit 18 = the
// pixel filter's weight is negative (Mitchell's lobes; applied at accumulation), bits 19..21 = the guiding normal bin
// (0..5, guide.slang guideNormalBin) of the vertex the current ray left, 7 = none, bits 22..25 = deep-sample slot
// (its top bit = claimed), bits 26..31 = step (0..63: scatters and see-through layers).
static const uint WF_SPX_SAMPLE_MASK = 0x1FFFFu;
static const uint WF_SPX_FILM_GLASS = 0x20000u;
static const uint WF_SPX_FILTER_NEG = 0x40000u;
static const uint WF_SPX_NBIN_SHIFT = 19u;
static const uint WF_SPX_NBIN_NONE = 7u;
static const uint WF_SPX_DEEP_SHIFT = 22u;
static const uint WF_SPX_DEEP_NONE = 15u;     // M4 deep samples: the path has no deep slot (yet)
static const uint WF_SPX_STEP_SHIFT = 26u;
static const uint WF_MAX_STEP = 63u;

uint wfSlotSample(WfPathState st) {
    return st.slotPx.y & WF_SPX_SAMPLE_MASK;
}

uint wfSlotStep(WfPathState st) {
    return st.slotPx.y >> WF_SPX_STEP_SHIFT;
}

// Wave 25: Cycles' path bounce for the light clamp (film_clamp_light): the scatters before this segment. A step is
// a Luna segment; a stochastic opacity pass is one too, but Cycles counts it as a transparent bounce (no bounce), so
// the path's opacity passes (flags bits 4..8, kept along the path) come off. A thin-walled pane's transmission IS a
// Cycles bounce (a BSDF scatter): what is lit behind it is clamped as indirect light, as in Cycles. Before Wave 25 the
// thin-sheet chain bit (0x4000) kept everything behind a camera-facing pane on the direct clamp: a lantern's inner
// brass 5 cm from its bulb went unclamped where Cycles clamps it (motion_bokeh lantern).
uint wfCyclesBounce(uint step, uint flags) {
    uint op = (flags >> 4u) & 0x1Fu;
    return (step > op) ? (step - op) : 0u;
}

// -1 when this sample's pixel-filter weight is negative (Mitchell), else 1
float wfFilterSign(WfPathState st) {
    return ((st.slotPx.y & WF_SPX_FILTER_NEG) != 0u) ? -1.0 : 1.0;
}

// M4 deep samples: the slot of the pixel's deep record the path's first surface claimed (WF_SPX_DEEP_NONE: none)
uint wfDeepSlotOf(WfPathState st) {
    return (st.slotPx.y >> WF_SPX_DEEP_SHIFT) & 15u;
}
void wfSetDeepSlot(inout WfPathState st, uint k) {
    st.slotPx.y = (st.slotPx.y & ~(15u << WF_SPX_DEEP_SHIFT)) | ((k & 15u) << WF_SPX_DEEP_SHIFT);
}
uint wfMetaDeep(WfPathState st) {
    return wfDeepSlotOf(st) << WF_SM_DEEP_SHIFT;
}

uint wfSlotNormalBin(WfPathState st) {
    return (st.slotPx.y >> WF_SPX_NBIN_SHIFT) & 7u;
}

void wfSetSlotNormalBin(inout WfPathState st, uint bin) {
    st.slotPx.y = (st.slotPx.y & ~(7u << WF_SPX_NBIN_SHIFT)) | ((bin & 7u) << WF_SPX_NBIN_SHIFT);
}

// M4 path guiding training: the ray this path just traced left a guided-eligible vertex (normal bin in slotPx.y)
// and reached light Le (dome, analytic light, emissive surface) with the pdf it was sampled with; recorded as a
// guide.slang training sample at that vertex (its position is the ray origin). dist: to the light (GUIDE_FAR: none).
// Rank 10: bin GUIDE_BIN_VOLUME = a grid-volume scatter vertex (pdf: its phase / guide mixture pdf); a fog scatter's
// continuation (pdf a WF_FOG_IND_PDF mark) gathers no light it reaches directly, so it never trains here.
void wfGuideTrainHit(WfPathState st, float3 dir, float dist, float3 Le, float pdf) {
    uint bin = (st.slotPx.y >> WF_SPX_NBIN_SHIFT) & 7u;
    if (bin > GUIDE_BIN_VOLUME || !(pdf > 0.0) || isinf(pdf) || wfIsFogIndPdf(pdf)) return;
    float l = luma(max(Le, float3(0.0)));
    if (!(l > 0.0) || isinf(l)) return;
    guideAppendTrainSample(guidePackTrainSampleBin(st.originRng.xyz, bin, dir, min(dist, GUIDE_FAR), l, pdf));
}

// Rank 10 volume guiding: a scatter direction from the phase function (HG, g) or the medium's guide cell by one-sample
// MIS (beta: guideVolumeBeta); vq is guideLookupVolume's product of the cell with the phase lobe (follow-up (c)). pMix: the exact mixture pdf (the HG pdf alone when beta = 0); the path weight is
// phase / pMix (1 when beta = 0, as before). Draws one extra number only when beta > 0.
float3 wfVolumeScatterDir(float3 rayDir, float g, GuideQuery vq, float vBeta, inout uint vRng, out float phPdf, out float pMix) {
    float3 nextDir;
    bool guided = false;
    if (vBeta > 0.0) {
        float uSel = rand01(vRng);
        if (guidePickGuide(vBeta, uSel)) {
            nextDir = sampleVmfGuide(vq, float3(uSel, rand02(vRng)));
            guided = true;
        }
    }
    if (!guided) nextDir = sampleHG(rayDir, g, rand02(vRng));
    phPdf = max(hgPhase(dot(rayDir, nextDir), g), 1e-8);
    pMix = (vBeta > 0.0) ? max(guideMixPdf(phPdf, pdfVmfGuide(vq, nextDir), vBeta), 1e-8) : phPdf;
    return nextDir;
}

bool wfGuideTraining() {
    return (gGuide.table.w & (GUIDE_FLAG_ENABLED | GUIDE_FLAG_TRAIN)) == (GUIDE_FLAG_ENABLED | GUIDE_FLAG_TRAIN);
}

// path flag bit 30 of guideEmit.x: the path's first real surface sampled a transmission lobe (the "transmission" AOV)
static const uint WF_GE_B0_TRANS = 0x40000000u;
bool wfB0Trans(WfPathState st) {
    return (st.guideEmit.x & WF_GE_B0_TRANS) != 0u;
}

// Owen-scrambled Sobol index of a path (as before M2: DLSS-RR frames offset by the frame index).
// M5-A XPU: a device rendering samples [s0..s1) of a multi-device frame starts its QMC indices at s0
// (aovFlags.x bits 8..31, renderer.rs xpu_sample_base; 0 on a single device), so every device draws other points of
// the SAME sequence and the merged frame equals a one-device render of [0..spp).
uint wfXpuSampleBase() {
    return gCam.aovFlags.x >> 8u;
}

uint wfQmcSample(uint sampleIdx) {
    bool dlssRr = (gCam.aovFlags.x & 16u) != 0u;
    return dlssRr ? (gCam.frameParams.z * max(gCam.sceneParams.w, 1u) + sampleIdx) : (wfXpuSampleBase() + sampleIdx);
}

// An indirect contribution, split now into diffuse / specular with the first real surface's BSDF diffuse fraction
// (before M2 the split happened at accumulation; the fraction is known by the time any indirect light arrives).
void wfAddInd(inout WfPathState st, float3 c) {
    float3 frac = wfB0Frac(st);
    st.diffTpB.xyz += c * frac;
    st.specFrac.xyz += c * (1.0 - frac);
}

// First-surface emission / visible dome (the "emit" sum: added to the beauty, never denoised).
float3 wfGetEmit(WfPathState st) {
    return float3(asfloat(st.slotPx.w & ~WF_COUNT_BITS), asfloat(st.guideEmit.z & ~WF_COUNT_BITS),
                  asfloat(st.guideEmit.w & ~WF_COUNT_BITS));
}

void wfSetEmit(inout WfPathState st, float3 e) {
    st.slotPx.w = (asuint(e.r) & ~WF_COUNT_BITS) | (st.slotPx.w & WF_COUNT_BITS);
    st.guideEmit.z = (asuint(e.g) & ~WF_COUNT_BITS) | (st.guideEmit.z & WF_COUNT_BITS);
    st.guideEmit.w = (asuint(e.b) & ~WF_COUNT_BITS) | (st.guideEmit.w & WF_COUNT_BITS);
}

// OIDN albedo / normal guide of this sample (the last write wins, as the per-pixel guide images did before M2).
void wfSetGuide(inout WfPathState st, float3 albedo, float3 normal) {
    st.guideEmit.x = (st.guideEmit.x & WF_GE_B0_TRANS) | wfPackFrac10(saturate(albedo)) | 0x80000000u;
#if WF_SPECTRAL
    // Rank 12: the high half holds the 4th wavelength's throughput; the normal guide takes 8 + 8 bits
    st.guideEmit.y = (st.guideEmit.y & 0xFFFF0000u) | wfPackOct16(normal);
#else
    st.guideEmit.y = wfPackOct(normal);
#endif
}

// The path ends: its slot goes to this step's exit queue (csWfExit adds its radiance to the pixel, csWfRefill of
// the next step reuses the slot).
void wfExitPath(uint slot, inout WfPathState st) {
    st.dirPdfTpFlags.w &= ~1u;
    wfStoreState(slot, st);
    uint e = (gPush.p2 >> 8u) & 1u;
    uint q = wfAtomicAlloc(WFC_EXITQ0 + e);
    gWfQueues[(4u + e) * gPush.poolSize + q] = slot;
}

// The path goes on to its next step (rayQ[1 - parity]); a path that scattered as often as it may ends instead.
void wfContinuePath(uint slot, inout WfPathState st) {
    uint step = wfSlotStep(st) + 1u;
    if (step > WF_MAX_STEP || wfCyclesBounce(step, st.dirPdfTpFlags.w) > wfMaxBounces()) {
        wfExitPath(slot, st);
        return;
    }
    st.slotPx.y = (st.slotPx.y & ~(WF_MAX_STEP << WF_SPX_STEP_SHIFT)) | (step << WF_SPX_STEP_SHIFT);
    wfStoreState(slot, st);
    uint outQ = 1u - (gPush.p2 & 1u);
    uint q = wfAtomicAlloc(WFC_RAYQ0 + outQ);
    gWfQueues[outQ * gPush.poolSize + q] = slot;
}

// The beauty's luminance for the adaptive test: Rec.601 luma of the linear Rec.709 output (as before M2).
float wfOutLum(float3 c) {
    return 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
}

uint wfMortonCompact1(uint x) {
    x &= 0x55555555u;
    x = (x | (x >> 1u)) & 0x33333333u;
    x = (x | (x >> 2u)) & 0x0F0F0F0Fu;
    return x;
}

uint wfDirBin64(uint dirOct) {
    return ((dirOct >> 13u) & 7u) | (((dirOct >> 29u) & 7u) << 3u);
}

// =====================================================================
// M4 AOVs on the wavefront
// gAovBuf (binding 34, float4) is viewed here as scalars (binding 49, the same VkBuffer): AOV id `a` (renderer.rs
// set_aov_mask bit ids, hydra RT_AOV_*) lives in slot gCam slot(a); its pixel p, component c is element
// (slot * W * H + p) * 4 + c. During a render every slot holds per-pixel SUMS over the pixel's samples (atomic adds
// from intersect / shade / shadow / exit); csWfResolve's last checkpoint (nextSpp == 0) turns them into the means
// the host reads (colour passes in linear Rec.709 like the beauty, w = 1), and a continued render turns them back.
//   colour sums (trans, emit, bg, vol, diffDirect, light of no group, then every light group's and every material
//     pass's own slot: gCam.aovSlots4): xyz
//   pos / uv: xyz of the pixel's first real surface (uv: z = 0); ao: x = 0 / 1 per sample (no surface = 1)
//   primMatDepthSc: x = asfloat(objectId), y = asfloat(materialIdx), z = hit distance of sample 0's first real
//     surface (no surface: 0xFFFFFFFF, 0xFFFFFFFF, 1e10), w = shadow catcher sum (1 per sample, 0.25 when the
//     sample's first bounce-0 shadow ray on a catcher is blocked)
//   motion: (vel.x, vel.y, -vel.x, -vel.y) pixels, current -> previous frame
//   crypto0..2: six ranks (id + 1 as uint bits, coverage sum): rank r at slot crypto(r / 2), xy (r even) or zw (odd)
// =====================================================================
static const uint WF_AOV_TRANS = 0u;
static const uint WF_AOV_EMIT = 1u;
static const uint WF_AOV_BG = 2u;
static const uint WF_AOV_VOL = 3u;
static const uint WF_AOV_DIFF_DIRECT = 4u;
static const uint WF_AOV_POS = 5u;
static const uint WF_AOV_UV = 6u;
static const uint WF_AOV_AO = 7u;
static const uint WF_AOV_PDS = 8u;
static const uint WF_AOV_MOTION = 9u;
static const uint WF_AOV_CRYPTO0 = 10u;
static const uint WF_AOV_LG_REST = 13u;
static const uint WF_AOV_COUNT = 14u;
static const uint WF_AOV_NONE = 0xFFFFFFFFu;
// the light group carried with a contribution: 0 = none (lights and glowing surfaces outside the render's groups, volumes)
static const uint WF_LG_REST = 0u;

// The AOV's slot in gAovBuf (WF_AOV_NONE: not asked for). Layout of the camera's slot words: common.slang aovSlots*.
uint wfAovSlot(uint id) {
    if (id < 4u) return gCam.aovSlots0[id];
    if (id < 8u) return gCam.aovSlots1[id - 4u];
    if (id < 12u) return gCam.aovSlots2[id - 8u];
    if (id < 14u) return gCam.aovSlots3[id - 12u];
    return WF_AOV_NONE;
}

#if WF_ENABLE_AOVS || (WF_STAGE == 1)
#if WF_ATOMIC_FLOAT
[[vk::binding(49, 0)]] RWStructuredBuffer<float> gAovSum;
void wfAovAtomicAdd(uint idx, float v) {
    InterlockedAdd(gAovSum[idx], v);
}
float wfAovLoad(uint idx) {
    return gAovSum[idx];
}
void wfAovStore(uint idx, float v) {
    gAovSum[idx] = v;
}
#else
[[vk::binding(49, 0)]] RWStructuredBuffer<uint> gAovSum;
void wfAovAtomicAdd(uint idx, float v) {
    uint cur = gAovSum[idx];
    for (uint guard = 0u; guard < 1024u; ++guard) {
        uint prev;
        InterlockedCompareExchange(gAovSum[idx], cur, asuint(asfloat(cur) + v), prev);
        if (prev == cur) break;
        cur = prev;
    }
}
float wfAovLoad(uint idx) {
    return asfloat(gAovSum[idx]);
}
void wfAovStore(uint idx, float v) {
    gAovSum[idx] = asuint(v);
}
#endif

uint wfAovBase(uint slot, uint fullPx) {
    return (slot * gPush.width * gPush.height + fullPx) * 4u;
}

// Adds a colour. Callers pass the contribution times the sample's pixel-filter sign (negative only
// for Mitchell's negative lobes); non-finite parts are dropped.
void wfAovAddColorAt(uint s, uint fullPx, float3 v) {
    if (s == WF_AOV_NONE) return;
    v = select(isfinite(v), v, float3(0.0));
    uint b = wfAovBase(s, fullPx);
    if (v.x != 0.0) wfAovAtomicAdd(b + 0u, v.x);
    if (v.y != 0.0) wfAovAtomicAdd(b + 1u, v.y);
    if (v.z != 0.0) wfAovAtomicAdd(b + 2u, v.z);
}

void wfAovAddColor(uint id, uint fullPx, float3 v) {
    wfAovAddColorAt(wfAovSlot(id), fullPx, v);
}

// Adds a signed value (positions, uv, motion); non-finite values are dropped.
void wfAovAddRaw(uint id, uint fullPx, float4 v, uint nComp) {
    uint s = wfAovSlot(id);
    if (s == WF_AOV_NONE || !all(isfinite(v))) return;
    uint b = wfAovBase(s, fullPx);
    for (uint c = 0u; c < nComp; ++c) {
        if (v[c] != 0.0) wfAovAtomicAdd(b + c, v[c]);
    }
}

// A light group's contribution (WF_LG_REST = no group's), plus the transmission AOV when the path's first real surface sampled a
// transmission lobe.
void wfAovAddLight(uint lgIdx, bool b0Trans, uint fullPx, float3 v) {
    if (lgIdx != WF_LG_REST && lgIdx <= gCam.aovSlots4.y) wfAovAddColorAt(gCam.aovSlots4.x + lgIdx - 1u, fullPx, v);
    else wfAovAddColor(WF_AOV_LG_REST, fullPx, v);
    if (b0Trans) wfAovAddColor(WF_AOV_TRANS, fullPx, v);
}
#endif

#if WF_ENABLE_AOVS || (WF_STAGE == 1)
// ---- M4 deep samples (`rostrum:rt:deep_samples`: camera aovFlags.x bit 6, the `_aov` kernels) -------------------
// gDeepBuf holds one 68-word (272 B) record per pixel. While a render runs, word 4 + 8 k .. of slot k (0..7) are raw
// per-surface accumulators: [0] asuint(zFront) (0 = empty; camera-space depth along the view axis, metres),
// [1] asuint(zBack) (atomic max), [2] coverage (the samples' signed filter-weighted alpha), [3..5] colour sum
// (everything the sample's path and its shadow rays add), [6..7] 0. The render's last checkpoint
// turns the record into pixel_filter.slang's DeepPixelList: count, 3 zero words, then up to DEEP_MAX_SAMPLES
// DeepSample front to back (alpha = coverage / n, premulRgb = colour / n, n = the pixel's samples). Paths that miss
// every surface add no deep sample (their absence is the deep pixel's transparency).
static const uint WF_DEEP_WORDS = 68u;
[[vk::binding(51, 0)]] RWStructuredBuffer<uint> gDeepBuf;

bool wfDeepOn() {
    return (gCam.aovFlags.x & 64u) != 0u;
}

uint wfDeepSlotWord(uint fullPx, uint k) {
    return fullPx * WF_DEEP_WORDS + 4u + k * 8u;
}

void wfDeepAddF(uint idx, float v) {
    if (v == 0.0 || !isfinite(v)) return;
    uint cur = gDeepBuf[idx];
    for (uint guard = 0u; guard < 1024u; ++guard) {
        uint prev;
        InterlockedCompareExchange(gDeepBuf[idx], cur, asuint(asfloat(cur) + v), prev);
        if (prev == cur) break;
        cur = prev;
    }
}

void wfDeepAddColor(uint fullPx, uint k, float3 c) {
    if (!wfDeepOn() || k >= DEEP_MAX_SAMPLES) return;
    uint a = wfDeepSlotWord(fullPx, k);
    wfDeepAddF(a + 3u, c.x);
    wfDeepAddF(a + 4u, c.y);
    wfDeepAddF(a + 5u, c.z);
}

// The slot of the pixel's record for a first surface at depth z: an existing one within deepEpsilon(z), else a
// free one (claimed by compare-exchange), else (all 8 taken) the nearest, whose depth range grows to cover z.
uint wfDeepClaim(uint fullPx, float z) {
    z = max(z, 1e-6);
    uint key = asuint(z);
    float eps = deepEpsilon(z);
    uint best = 0u;
    float bestDz = 3.402823e38;
    for (uint k = 0u; k < DEEP_MAX_SAMPLES; ++k) {
        uint a = wfDeepSlotWord(fullPx, k);
        uint cur = gDeepBuf[a];
        if (cur == 0u) {
            uint prev;
            InterlockedCompareExchange(gDeepBuf[a], 0u, key, prev);
            if (prev == 0u) {
                InterlockedMax(gDeepBuf[a + 1u], key);
                return k;
            }
            cur = prev;
        }
        float dz = abs(asfloat(cur) - z);
        if (dz <= eps) {
            InterlockedMax(gDeepBuf[a + 1u], key);
            return k;
        }
        if (dz < bestDz) {
            bestDz = dz;
            best = k;
        }
    }
    uint a = wfDeepSlotWord(fullPx, best);
    uint prevMin;
    InterlockedMin(gDeepBuf[a], key, prevMin);
    InterlockedMax(gDeepBuf[a + 1u], key);
    return best;
}

// mode 0 = render start (empty record), 1 = continue a progressive render (the finished list of n samples back
// into accumulators), 2 = the render's last checkpoint (accumulators of n samples -> DeepPixelList).
void wfDeepResolve(uint fullPx, uint mode, float n) {
    uint base = fullPx * WF_DEEP_WORDS;
    if (mode == 0u) {
        for (uint i = 0u; i < WF_DEEP_WORDS; ++i) gDeepBuf[base + i] = 0u;
        return;
    }
    if (mode == 1u) {
        uint cnt = min(gDeepBuf[base], DEEP_MAX_SAMPLES);
        for (uint k = 0u; k < DEEP_MAX_SAMPLES; ++k) {
            uint a = wfDeepSlotWord(fullPx, k);
            if (k >= cnt) {
                for (uint i = 0u; i < 8u; ++i) gDeepBuf[a + i] = 0u;
                continue;
            }
            // final [zF, zB, alpha, 0, r, g, b, 0] -> raw [zF, zB, coverage, r, g, b, 0, 0]
            float al = asfloat(gDeepBuf[a + 2u]);
            float3 col = float3(asfloat(gDeepBuf[a + 4u]), asfloat(gDeepBuf[a + 5u]), asfloat(gDeepBuf[a + 6u]));
            gDeepBuf[a + 2u] = asuint(al * n);
            gDeepBuf[a + 3u] = asuint(col.x * n);
            gDeepBuf[a + 4u] = asuint(col.y * n);
            gDeepBuf[a + 5u] = asuint(col.z * n);
            gDeepBuf[a + 6u] = 0u;
            gDeepBuf[a + 7u] = 0u;
        }
        gDeepBuf[base] = 0u;
        return;
    }
    float inv = 1.0 / max(n, 1.0);
    DeepPixelList list;
    list.count = 0u;
    list._p0 = 0u;
    list._p1 = 0u;
    list._p2 = 0u;
    for (uint k = 0u; k < DEEP_MAX_SAMPLES; ++k) {
        uint a = wfDeepSlotWord(fullPx, k);
        uint zk = gDeepBuf[a];
        if (zk == 0u) continue;
        float3 col = float3(asfloat(gDeepBuf[a + 3u]), asfloat(gDeepBuf[a + 4u]), asfloat(gDeepBuf[a + 5u])) * inv;
        deepInsertSample(list, asfloat(zk), asfloat(max(gDeepBuf[a + 1u], zk)), asfloat(gDeepBuf[a + 2u]) * inv, col);
    }
    uint cnt = min(list.count, DEEP_MAX_SAMPLES);
    gDeepBuf[base] = cnt;
    gDeepBuf[base + 1u] = 0u;
    gDeepBuf[base + 2u] = 0u;
    gDeepBuf[base + 3u] = 0u;
    for (uint k = 0u; k < DEEP_MAX_SAMPLES; ++k) {
        uint a = wfDeepSlotWord(fullPx, k);
        if (k >= cnt) {
            for (uint i = 0u; i < 8u; ++i) gDeepBuf[a + i] = 0u;
            continue;
        }
        DeepSample d = list.samples[k];
        gDeepBuf[a + 0u] = asuint(d.zFront);
        gDeepBuf[a + 1u] = asuint(d.zBack);
        gDeepBuf[a + 2u] = asuint(d.alpha);
        gDeepBuf[a + 3u] = 0u;
        gDeepBuf[a + 4u] = asuint(d.premulRgb.x);
        gDeepBuf[a + 5u] = asuint(d.premulRgb.y);
        gDeepBuf[a + 6u] = asuint(d.premulRgb.z);
        gDeepBuf[a + 7u] = 0u;
    }
}
#endif

// =====================================================================
// STAGE 0: Persistent Pool Refill (camera rays for freed slots, from the global work cursor)
// =====================================================================
#if (WF_STAGE == 0) || (WF_STAGE == 5)
// The camera sample's pixel jitter in [0, 1)^2 (refill; csWfExit re-derives the pixel-filter weight from it)
float2 wfCameraJitter(uint2 px, uint qmcSample, uint totalSpp, bool dlssRr) {
    if (dlssRr) return float2(0.5, 0.5) + float2(asfloat(gCam.aovFlags.z), asfloat(gCam.aovFlags.w));
    // Owen-scrambled Sobol (0, 2)-sequence pixel AA jitter (Burley 2020)
    return (qmcSample == 0u && totalSpp <= 2u)
        ? float2(0.5, 0.5)
        : sobolBurley2D(qmcSample, qmcDimSeed(px, 0u, 0x243f6a88u));
}

// |pixel-filter weight| of a path's camera sample, exactly as generateCameraRayFiltered computed it at refill (the
// throughput started at it); totalSpp: the render's spp (gPush.p0 of refill and exit)
float wfPixelFilterAbsWeight(WfPathState st, uint totalSpp) {
    bool interactive = (gCam.sceneParams.z & 4u) != 0u;
    bool dlssRr = (gCam.aovFlags.x & 16u) != 0u;
    float fwid = gCam.lensParams.w;
    if (interactive || dlssRr || !(fwid > 0.01)) return 1.0;
    uint2 px = wfPxOf(st.slotPx.x);
    float2 jitter = wfCameraJitter(px, wfQmcSample(wfSlotSample(st)), max(totalSpp, 1u), dlssRr);
    if (!(abs(jitter.x - 0.5) + abs(jitter.y - 0.5) > 1e-4)) return 1.0;
    float w = abs(samplePixelFilter(uint(round(gCam.fogParams1.w)), fwid, jitter).weight);
    return (w < 65504.0) ? w : 1.0;
}

#endif

#if WF_STAGE == 0
// The camera ray's cone at the eye (ray_cones.slang): pinhole / thin lens from the vertical FOV and the render
// height; orthographic from the view height; panoramic cameras from the angle one pixel row covers.
// Wave 15: the pixel part of the footprint is scaled by gCam.camRightFov.w = max(1 / sqrt(spp), 1 / 8) (pbrt-v4's
// camera ray-differential scale). Every sample is jittered over the pixel filter, so the samples themselves
// integrate the pixel; a whole-pixel mip per sample was a second filter on top of the pixel filter (textures ~1-2
// mips softer than Cycles, which samples full-resolution texels). A thin lens adds no width either (Wave 25, below).
RayCone wfPrimaryCone() {
    uint h = max(gPush.height, 1u);
    float p11 = abs(gCam.projMat[1][1]);
    float panoType = gCam.panoParams.x;
    // old hosts wrote the far clip (1000) here: clamp keeps that at the whole pixel
    float pxScale = clamp(rcFinite(gCam.camRightFov.w, 1.0), 0.125, 1.0);
    if (panoType >= -0.5) {
        RayCone c;
        c.width = 0.0;
        // equirect: pi over the height; fisheyes: their field of view over the height; a mirror ball: all of it, twice pi
        // at its middle; a cylinder: its height of 2 radii
        float angle = (panoType < 0.5) ? PI : (panoType > 5.5) ? 2.0 : (panoType > 2.5) ? 4.0 : max(gCam.panoParams.y, 1e-4);
        c.spreadAngle = pxScale * angle / float(h);
        return rcSanitize(c);
    }
    if ((gCam.sceneParams.z & 8u) != 0u) {
        return initOrthoRayCone(pxScale * 2.0 / max(p11, 1e-8), h);
    }
    float fovY = 2.0 * atan(1.0 / max(p11, 1e-8));
    // Wave 25: a thin lens adds nothing. Each sample is one thin ray from one lens point (common.slang
    // generateCameraRay), and the samples integrate the aperture as they integrate the pixel filter. Before Wave 25
    // the cone started as wide as the aperture (width -2a, spread + 2a / f): a defocused surface took mips from its
    // whole circle of confusion (a 50 mm f/4 lens, a table 0.5 m away with the focus at 1 m: a ~6 mm footprint against
    // a ~0.03 mm pixel cone, 4+ mips down on a 4K wood map), so its roughness and normal maps were averaged BEFORE
    // shading: a varnished wood's key-light streak 0.58-0.60x Cycles, flatter (fur_creature FAULT-LOG #6, the
    // motion_bokeh table's lost grain, #5). pbrt-v4's thin-lens ray differentials leave the aperture out the same way.
    RayCone c = initCameraRayCone(fovY, h, 0.0, 0.0);
    c.spreadAngle *= pxScale;
    return rcSanitize(c);
}

void wfRefillOne(uint i) {
    uint exitIn = (gPush.p2 >> 8u) & 1u;
    uint nFree = gWfCounters[WFC_EXITQ0 + exitIn];
    if (i >= nFree) return;
    uint work = gWfCounters[WFC_WORK_TOTAL];
    uint item = wfAtomicAlloc(WFC_CURSOR);
    if (item >= work) return;

    uint P = gPush.poolSize;
    uint slot = (gWfCounters[WFC_FREE_IDENT] != 0u) ? i : gWfQueues[(4u + exitIn) * P + i];
    uint activeCount = max(gWfCounters[WFC_ACTIVE_COUNT], 1u);
    uint k = item / activeCount;
    uint fullPx = gWfQueues[6u * P + (item - k * activeCount)];
    uint2 px = wfPxOf(fullPx);

    // the pixel's sample index: samples it had when this round began + this item's sample within the round
    uint sampleIdx = uint(max(gSvgfMoments[px].z, 0.0)) + k;
    uint totalSpp = max(gPush.p0, 1u);
    bool dlssRr = (gCam.aovFlags.x & 16u) != 0u;
    uint qmcSample = dlssRr ? (gCam.frameParams.z * totalSpp + sampleIdx) : (wfXpuSampleBase() + sampleIdx);
    uint rng = initRng(px, qmcSample, 0x9E3779B9u);

    float2 jitter = wfCameraJitter(px, qmcSample, totalSpp, dlssRr);

    float2 lensU = sobolBurley2D(qmcSample, qmcDimSeed(px, 1u, 0x9e3779b9u));
    float3 origin, dir;
    // M4: the pixel filter's importance weight starts the throughput; a negative one (Mitchell lobes) sets the
    // sample's filter-sign bit and every sum it adds is subtracted
    float fw = generateCameraRayFiltered(px, jitter, rng, origin, dir, lensU);
    float aw = (abs(fw) < 65504.0) ? abs(fw) : 1.0;

    WfPathState st;
    st.originRng = float4(origin, asfloat(rng));
    // bit0=active(1), bit1=lastWasSpec(2), bit2=hitPrimary(0), bit3=gotFirst(0)
    st.dirPdfTpFlags = uint4(wfPackOct(dir), 0u, packHalf2(float2(aw, aw)), 3u);
    st.diffTpB = float4(0.0, 0.0, 0.0, asfloat(packHalf2(float2(aw, 0.0)) & 0xFFFFu));  // blue = aw, no medium
    st.specFrac = float4(0.0, 0.0, 0.0, asfloat(wfPackFrac9(float3(1.0, 1.0, 1.0))));  // volume bounces 0
    st.slotPx = uint4(fullPx, (sampleIdx & WF_SPX_SAMPLE_MASK) | (WF_SPX_NBIN_NONE << WF_SPX_NBIN_SHIFT)
                                  | (WF_SPX_DEEP_NONE << WF_SPX_DEEP_SHIFT) | ((fw < 0.0) ? WF_SPX_FILTER_NEG : 0u)
                                  | (((gCam.sceneParams.z & WF_SCENE_FILM_GLASS) != 0u) ? WF_SPX_FILM_GLASS : 0u),
                      packRayCone(wfPrimaryCone()), 0u);
    st.guideEmit = uint4(0u, 0u, 0u, 0u);
    // Rank 12: a spectral render's 4th wavelength starts at the same filter weight (guideEmit.y's high half)
    if ((gCam.sceneParams.z & WF_SCENE_SPECTRAL) != 0u) st.guideEmit.y = packHalf2(float2(0.0, aw)) & 0xFFFF0000u;
    wfStoreState(slot, st);

    uint inQ = gPush.p2 & 1u;
    uint q = wfAtomicAlloc(WFC_RAYQ0 + inQ);
    gWfQueues[inQ * P + q] = slot;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csWfRefill(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    wfRefillOne(tid.x);
    if (wfLastGroup(gtid.x, WFC_DONE_REFILL, gWfCounters[WFC_ARGS_REFILL])) {
        // every listed free slot was refilled (or is not needed: the cursor ran out)
        wfSetCounter(WFC_EXITQ0 + ((gPush.p2 >> 8u) & 1u), 0u);
        wfSetCounter(WFC_FREE_IDENT, 0u);
        // the previous step's shadow queues are done (reset here, before intersect: M4 volume scatter vertices
        // append shadow rays in intersect)
        wfSetCounter(WFC_SHADOW, 0u);
        wfSetCounter(WFC_SHADOW_M, 0u);
        uint rq = wfReadCounter(WFC_RAYQ0 + (gPush.p2 & 1u));
        // at least one group so the intersect epilogue always runs
        wfWriteArgs(WFC_ARGS_ISECT, max((rq + 63u) >> 6u, 1u));
    }
}
#endif

// =====================================================================
// STAGE 1: Round Resolve — sums -> means, Cycles-matched adaptive sampling, active-pixel compaction
//   p1: bit0 = checkpoint (else render start), bit1 = reset (render start only), bit2 = no early out (locked accum,
//       or noise threshold 0: every pixel takes every sample), bits 3..15 = min samples before the first test
//       (0 = automatic, Cycles' rule), bits 16..31 = noise threshold as f16 (0 = the default 0.01)
//   p2: doneSpp (samples per active pixel of the round that just ended) | nextSpp << 16 (0 = no next round)
// =====================================================================
#if WF_STAGE == 1
groupshared float gsAdaptErr[64];

float3 wfLoadSum3(uint idx) {
    return float3(wfLoadSum(idx), wfLoadSum(idx + 1u), wfLoadSum(idx + 2u));
}

void wfStoreSum3(uint idx, float3 v) {
    wfStoreSum(idx, v.x);
    wfStoreSum(idx + 1u, v.y);
    wfStoreSum(idx + 2u, v.z);
}

bool wfAovIsColor(uint id) {
    return (id <= WF_AOV_DIFF_DIRECT) || (id == WF_AOV_LG_REST);
}

// M4 AOV sums <-> means (see "M4 AOVs on the wavefront"). mode 0 = render start (empty sums), 1 = continue a
// progressive render (means of n samples -> sums), 2 = the render's last checkpoint (sums of n samples -> means).
void wfResolveAovs(uint fullPx, uint mode, float n) {
    float inv = 1.0 / max(n, 1.0);
    // the light groups' slots, then the material passes' (their values as they are, no light)
    uint own = gCam.aovSlots4.y + gCam.aovSlots4.w;
    for (uint k = 0u; k < own; ++k) {
        bool light = k < gCam.aovSlots4.y;
        uint b = wfAovBase(light ? (gCam.aovSlots4.x + k) : (gCam.aovSlots4.z + k - gCam.aovSlots4.y), fullPx);
        float3 v = (mode == 0u) ? float3(0.0) : float3(wfAovLoad(b + 0u), wfAovLoad(b + 1u), wfAovLoad(b + 2u)) * ((mode == 1u) ? n : inv);
        if (light && mode == 2u) v = rec709GamutCompress(v);
        v = select(isfinite(v), v, float3(0.0));
        wfAovStore(b + 0u, v.x);
        wfAovStore(b + 1u, v.y);
        wfAovStore(b + 2u, v.z);
        wfAovStore(b + 3u, (mode == 2u) ? 1.0 : 0.0);
    }
    for (uint id = 0u; id < WF_AOV_COUNT; ++id) {
        uint s = wfAovSlot(id);
        if (s == WF_AOV_NONE) continue;
        uint b = wfAovBase(s, fullPx);
        if (mode == 0u) {
            bool pds = (id == WF_AOV_PDS);
            wfAovStore(b + 0u, pds ? asfloat(0xFFFFFFFFu) : 0.0);
            wfAovStore(b + 1u, pds ? asfloat(0xFFFFFFFFu) : 0.0);
            wfAovStore(b + 2u, pds ? 1e10 : 0.0);
            wfAovStore(b + 3u, 0.0);
            continue;
        }
        float4 v = float4(wfAovLoad(b + 0u), wfAovLoad(b + 1u), wfAovLoad(b + 2u), wfAovLoad(b + 3u));
        float scale = (mode == 1u) ? n : inv;
        if (id == WF_AOV_PDS) {
            v.w *= scale;                       // ids and depth are not sums
        } else if (id >= WF_AOV_CRYPTO0 && id < WF_AOV_LG_REST) {
            v.y *= scale;                       // coverage; the ids stay
            v.w *= scale;
        } else if (id == WF_AOV_MOTION) {
            v *= scale;
        } else if (id == WF_AOV_AO) {
            v.x = (mode == 1u) ? (v.x * n) : (v.x * inv);
            v = (mode == 1u) ? float4(v.x, 0.0, 0.0, 0.0) : float4(v.xxx, 1.0);
        } else if (wfAovIsColor(id)) {
            // the beauty's output boundary: gamut-compressed as the beauty
            v.xyz = (mode == 1u) ? (v.xyz * n) : rec709GamutCompress(v.xyz * inv);
            v.w = (mode == 1u) ? 0.0 : 1.0;
        } else {
            v.xyz *= scale;                     // position, uv
            v.w = (mode == 1u) ? 0.0 : 1.0;
        }
        // ids are uint bits (NaN patterns are valid there): only the numeric passes are checked
        bool idBits = (id == WF_AOV_PDS) || (id >= WF_AOV_CRYPTO0 && id < WF_AOV_LG_REST);
        if (!idBits && !all(isfinite(v))) v = float4(0.0, 0.0, 0.0, (mode == 1u) ? 0.0 : 1.0);
        wfAovStore(b + 0u, v.x);
        wfAovStore(b + 1u, v.y);
        wfAovStore(b + 2u, v.z);
        wfAovStore(b + 3u, v.w);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csWfResolve(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    // Morton 8x8 order inside the group: consecutive 16 threads are one 4x4 quad, and the active list comes out
    // Z-ordered (coherent primary rays)
    uint li = gtid.x;
    uint2 px = gid.xy * 8u + uint2(wfMortonCompact1(li), wfMortonCompact1(li >> 1u));
    uint W = gPush.width;
    uint H = gPush.height;
    bool inBounds = (px.x < W) && (px.y < H);
    uint fullPx = px.y * W + px.x;
    uint sb = fullPx * WF_SUM_STRIDE;
    bool checkpoint = (gPush.p1 & 1u) != 0u;
    bool reset = (gPush.p1 & 2u) != 0u;
    bool noEarlyOut = (gPush.p1 & 4u) != 0u;
    uint doneSpp = gPush.p2 & 0xFFFFu;
    uint nextSpp = gPush.p2 >> 16u;
    bool dlssRr = (gCam.aovFlags.x & 16u) != 0u;
    bool transparentBg = (gCam.aovFlags.x & 2u) != 0u;
    bool aovOn = (gCam.aovFlags.x & 8u) != 0u;
    bool deepOn = wfDeepOn();

    float4 stats = (inBounds && !(reset && !checkpoint)) ? gSvgfMoments[px] : float4(0.0, 0.0, 0.0, 0.0);
    bool wasActive = inBounds && (stats.w <= 0.5);
    float pxErr = 0.0;
    float diffShare = 1.0;
    float statCount = stats.z;

    if (!checkpoint) {
        if (inBounds) {
            if (reset) {
                for (uint k = 0u; k < WF_SUM_STRIDE; ++k) {
                    wfStoreSum(sb + k, 0.0);
                }
                gSvgfMoments[px] = float4(0.0, 0.0, 0.0, 0.0);
                gOutDepth[px] = 1.0;
                if (aovOn) wfResolveAovs(fullPx, 0u, 0.0);
                if (deepOn) wfDeepResolve(fullPx, 0u, 0.0);
                if (dlssRr) {
                    gDiffuseHist[px] = float4(0.0);
                    gSpecularHist[px] = float4(0.0);
                    gSvgfScratchA[px] = float4(0.0);
                    gGbufMotion[px] = float4(0.0, 0.0, 1e6, 65504.0);
                }
            } else {
                // Continue a progressive render: rebuild the sums from the means it left (n samples)
                float n = max(stats.z, 0.0);
                float nE = floor((n + 1.0) * 0.5);
                float nO = floor(n * 0.5);
                float4 dA = gAccum[px];
                float4 sA = gGbufPosObj[px];
                float4 cA = gOutColor[px];
                float3 diff = dA.rgb;
                float3 spec = sA.rgb;
                float3 emit = max(cA.rgb - dA.rgb - sA.rgb, float3(0.0));
                wfStoreSum3(sb + WF_SUM_DIFF, diff * n);
                wfStoreSum3(sb + WF_SUM_SPEC, spec * n);
                wfStoreSum3(sb + WF_SUM_EMIT, emit * n);
                wfStoreSum(sb + WF_SUM_ALPHA, cA.a * n);
                wfStoreSum(sb + WF_SUM_LUM_E, stats.x * nE);
                wfStoreSum(sb + WF_SUM_LUM_O, stats.y * nO);
                wfStoreSum3(sb + WF_SUM_ALB, gOutAlbedo[px].rgb * n);
                wfStoreSum3(sb + WF_SUM_NRM, gOutNormal[px].xyz * n);
                if (aovOn) wfResolveAovs(fullPx, 1u, n);
                if (deepOn) wfDeepResolve(fullPx, 1u, n);
            }
        }
    } else if (wasActive) {
        statCount = stats.z + float(doneSpp);
        float n = max(statCount, 1.0);
        float inv = 1.0 / n;
        float nE = max(floor((statCount + 1.0) * 0.5), 1.0);
        float nO = max(floor(statCount * 0.5), 1.0);
        float3 diffW = wfLoadSum3(sb + WF_SUM_DIFF) * inv;
        float3 specW = wfLoadSum3(sb + WF_SUM_SPEC) * inv;
        float3 emitW = wfLoadSum3(sb + WF_SUM_EMIT) * inv;
        float alpha = saturate(wfLoadSum(sb + WF_SUM_ALPHA) * inv);
        // The transport's output boundary: light outside Rec.709 is desaturated toward its own luminance
        // (rec709GamutCompress: Y kept, saturated neon / emitters roll off into luminous cores) instead of clipped per channel. Each part is compressed alone so they still sum.
        float3 diff = rec709GamutCompress(diffW);
        float3 spec = rec709GamutCompress(specW);
        float3 emit = rec709GamutCompress(emitW);
        // Every add to the sums is gated (wfSumAddOk), so they stay finite; should one still not be, only that part
        // is dropped (never the whole pixel)
        diff = select(isfinite(diff), diff, float3(0.0));
        spec = select(isfinite(spec), spec, float3(0.0));
        emit = select(isfinite(emit), emit, float3(0.0));
        alpha = isfinite(alpha) ? alpha : 0.0;
        // what a film takes away (a Subtract surface) comes off the light behind it, never below black
        if (any(emitW < 0.0)) {
            float3 keep = saturate(1.0 + min(emitW, float3(0.0)) / max(diff + spec, float3(1e-8)));
            keep = select(isfinite(keep), keep, float3(1.0));
            diff *= keep;
            spec *= keep;
            emit = select(emitW < 0.0, float3(0.0), max(emitW, float3(0.0)));
        }
        float3 color = diff + spec + emit;
        gAccum[px] = float4(diff, alpha);
        gGbufPosObj[px] = float4(spec, alpha);
        gOutColor[px] = float4(color, alpha);
        if (dlssRr) {
            // DLSS-RR's guides are the first sample's (shade writes gDiffuseHist / gSpecularHist on sample 0)
            gOutAlbedo[px] = float4(saturate(gDiffuseHist[px].rgb), 1.0);
            float3 dn = gSpecularHist[px].rgb;
            float dl = length(dn);
            gOutNormal[px] = float4((dl > 1e-5) ? (dn / dl) : float3(0.0), 1.0);
        } else {
            gOutAlbedo[px] = float4(saturate(wfLoadSum3(sb + WF_SUM_ALB) * inv), 1.0);
            float3 mn = wfLoadSum3(sb + WF_SUM_NRM) * inv;
            float ml = length(mn);
            gOutNormal[px] = float4((ml > 1e-5) ? (mn / ml) : mn, 1.0);
        }

        // MoonRay even / odd split means; Cycles-matched half-split SEM: |total - even| = 0.5 * |even - odd|
        float evenMean = wfLoadSum(sb + WF_SUM_LUM_E) / nE;
        float oddMean = wfLoadSum(sb + WF_SUM_LUM_O) / nO;
        stats.x = evenMean;
        stats.y = oddMean;
        // Shadow floor 0.0025 (std 0.05) retires converged dark walls cleanly while preserving crisp OIDN detail
        float lumAvg = max(0.5 * (evenMean + oddMean), 0.0);
        float lumDiff = 0.5 * abs(evenMean - oddMean);
        pxErr = (statCount >= 2.0) ? (lumDiff / (sqrt(lumAvg + 0.0025) * (1.0 + 0.4 * lumAvg))) : 1.0;
        if (!isfinite(pxErr)) pxErr = 1.0;
        float diffL = max(luma(select(isfinite(diffW), diffW, float3(0.0))), 0.0);
        float specL = max(luma(select(isfinite(specW), specW, float3(0.0))), 0.0);
        float lumDS = diffL + specL;
        diffShare = (lumDS > 1e-6) ? (diffL / lumDS) : 1.0;
    }

    // Unconditional threadgroup barrier for 4x4 region coherence (prevents salt-and-pepper false early-out)
    gsAdaptErr[li] = (checkpoint && wasActive) ? pxErr : 0.0;
    GroupMemoryBarrierWithGroupSync();

    bool conv = false;
    if (checkpoint && wasActive) {
        uint totalSpp = max(gPush.p0, 1u);
        bool furnace = (gCam.sceneParams.z & 1u) != 0u;
        // Wave 8 (ATELIER #1): the shot's noise threshold (Cycles' adaptive_threshold, default 0.01) and min samples.
        // The old fixed floor of 16 / 24 samples let a quad of dim, GI-only pixels whose first samples were all (or
        // nearly all) zero pass the even / odd test (zero error) and stop black at 16 spp whatever the render's spp;
        // the denoiser then grew them into brown blotches, and a 1024 spp render showed MORE of them (its other pixels
        // got cleaner, these did not). Now, as Cycles: min samples = adaptive_min_samples, or automatic
        // ceil(16 / threshold^0.3) (64 at 0.01), and never under a quarter of the render's spp (max(16, spp / 4)).
        float noiseThr = f16tof32(gPush.p1 >> 16u);
        if (!(noiseThr > 0.0)) noiseThr = 0.01;
        uint minUser = (gPush.p1 >> 3u) & 0x1FFFu;
        float autoMin = ceil(16.0 / pow(max(noiseThr, 1e-4), 0.3));
        float minSpp = (minUser > 0u) ? float(minUser) : max(autoMin, max(16.0, floor(float(totalSpp) * 0.25)));
        minSpp = min(minSpp, float(totalSpp));
        // a pixel whose samples so far are all black: the even / odd test cannot tell "converged black" from "no
        // light found yet" (dim indirect light, a small bright source) -> it waits for twice the min samples
        bool allZero = !(abs(stats.x) + abs(stats.y) > 0.0);
        if (allZero) minSpp = min(minSpp * 2.0, float(totalSpp));
        // Evaluate convergence at 8-sample checkpoints for QMC stratification stability
        if (!dlssRr && !furnace && !noEarlyOut && totalSpp > 16u && statCount >= minSpp && ((uint(statCount) & 7u) == 0u)) {
            uint q0 = li & ~15u;
            float quadSum = 0.0;
            float quadMax = 0.0;
            for (uint k = 0u; k < 16u; ++k) {
                quadSum += gsAdaptErr[q0 + k];
                quadMax = max(quadMax, gsAdaptErr[q0 + k]);
            }
            float quadAvg = quadSum * (1.0 / 16.0);
            // 1.2 / 1.5 x the shot's threshold (0.012 / 0.015 at the default 0.01, as before)
            float thresh = noiseThr * ((diffShare < 0.5) ? 1.2 : 1.5);
            // the quad stops together only when no pixel of it is far off (one noisy pixel keeps its quad going)
            conv = (pxErr < thresh) && (quadAvg < thresh * 1.15) && (quadMax < thresh * 4.0);
        }
        gSvgfMoments[px] = float4(stats.x, stats.y, statCount, conv ? 1.0 : 0.0);
    }
    // M4: the render's last checkpoint turns every pixel's AOV sums (converged pixels' too) into means
    if (deepOn && checkpoint && nextSpp == 0u && inBounds) {
        wfDeepResolve(fullPx, 2u, statCount);
    }
    if (aovOn && checkpoint && nextSpp == 0u && inBounds) {
        wfResolveAovs(fullPx, 2u, statCount);
    }

    // The next round's work list: every pixel not converged
    bool activeNext = wasActive && !conv;
    if (activeNext && nextSpp > 0u) {
        uint q = wfAtomicAlloc(WFC_LIST_APPEND);
        gWfQueues[6u * gPush.poolSize + q] = fullPx;
    }

    uint groups = ((W + 7u) >> 3u) * ((H + 7u) >> 3u);
    if (wfLastGroup(li, WFC_DONE_RESOLVE, groups)) {
        uint act = 0u;
        InterlockedExchange(gWfCounters[WFC_LIST_APPEND], 0u, act);
        uint work = act * nextSpp;
        uint P = max(gPush.poolSize, 1u);
        wfSetCounter(WFC_ACTIVE_COUNT, act);
        wfSetCounter(WFC_WORK_TOTAL, work);
        wfSetCounter(WFC_CURSOR, 0u);
        wfSetCounter(WFC_RAYQ0 + 0u, 0u);
        wfSetCounter(WFC_RAYQ0 + 1u, 0u);
        wfSetCounter(WFC_SIMPLE, 0u);
        wfSetCounter(WFC_SVM, 0u);
        wfSetCounter(WFC_EXT, 0u);
        wfSetCounter(WFC_SVM_HAIR, 0u);
        wfSetCounter(WFC_SHADOW, 0u);
        wfSetCounter(WFC_SHADOW_M, 0u);
        // round start: every slot is free (exitQ[0] = identity), refill takes min(P, work) of them
        wfSetCounter(WFC_EXITQ0 + 0u, P);
        wfSetCounter(WFC_EXITQ0 + 1u, 0u);
        wfSetCounter(WFC_FREE_IDENT, 1u);
        wfWriteArgs(WFC_ARGS_REFILL, max((min(P, work) + 63u) >> 6u, 1u));
        wfSetCounter(WFC_STATUS + 0u, (work > 0u) ? 1u : 0u);
        wfSetCounter(WFC_STATUS + 1u, work);
        wfSetCounter(WFC_STATUS + 2u, 0u);
        wfSetCounter(WFC_STATUS + 3u, act);
    }
}
#endif

// =====================================================================
// GPU BINARY LIGHT TREE BVH (Conty & Kulla 2018) — shared by Stage 2 (MIS) & Stage 3 (NEE)
// =====================================================================
#if (WF_STAGE == 2) || (WF_STAGE == 3)
float wfSunPickProb(uint firstLocal, uint numLocal) {
    if (firstLocal == 0u) return 0.0;
    if (numLocal == 0u) return 1.0;
    return 0.35;
}

// The suns (distant lights 0 .. firstLocal - 1) are picked by the light they send: a faint fill sun beside the real one takes
// few of the rays instead of half of them.
float wfSunPower(uint di) {
    GpuLight l = gLights[di];
    return max(luma(max(l.colorArea.rgb, float3(0.0))) * abs(l.dirIntensity.w), 1e-6);
}

float wfSunPowerSum(uint firstLocal) {
    float sum = 0.0;
    [loop]
    for (uint i = 0u; i < firstLocal; ++i) sum += wfSunPower(i);
    return sum;
}

uint wfPickSun(uint firstLocal, float u, out float p) {
    p = 1.0;
    if (firstLocal <= 1u) return 0u;
    float sum = wfSunPowerSum(firstLocal);
    float left = u * sum;
    uint di = 0u;
    float w = wfSunPower(0u);
    [loop]
    while (left >= w && di + 1u < firstLocal) {
        left -= w;
        di += 1u;
        w = wfSunPower(di);
    }
    p = w / sum;
    return di;
}

uint wfBounce0MaxSplit(uint firstLocal) {
    uint enc = (gPush.p2 >> 4u) & 7u;
    if (enc > 0u) return enc;
    return (firstLocal > 0u) ? 3u : 4u;
}

float wfLightTreeImportance(float3 P, uint nodeIdx) {
    return lightTreeImportance(P, nodeIdx);
}

float wfLightTreeSplitScore(float3 P, uint nodeIdx) {
    uint b = 8u + nodeIdx * 16u;
    uint child1 = gLightGrid[b + 13u];
    if (child1 == 0xFFFFFFFFu) return -1.0; // leaf cannot split
    float3 bmin = float3(asfloat(gLightGrid[b + 0u]), asfloat(gLightGrid[b + 1u]), asfloat(gLightGrid[b + 2u]));
    float3 bmax = float3(asfloat(gLightGrid[b + 4u]), asfloat(gLightGrid[b + 5u]), asfloat(gLightGrid[b + 6u]));
    float3 halfExt = 0.5 * (bmax - bmin);
    float radius = sqrt(dot(halfExt, halfExt));
    float3 closest = clamp(P, bmin, bmax);
    float dClose = sqrt(dot(P - closest, P - closest));
    float imp = wfLightTreeImportance(P, nodeIdx);
    // Split bright subtrees that subtend a wide angle around P (Conty & Kulla 2018)
    return imp * (radius / max(dClose, 0.1) + 0.05);
}

void wfBuildSplitStack(float3 P, uint maxSplit, out uint stack[4], out uint count) {
    stack[0] = gLightGrid[1];
    stack[1] = 0xFFFFFFFFu;
    stack[2] = 0xFFFFFFFFu;
    stack[3] = 0xFFFFFFFFu;
    count = 1u;
    uint lim = min(maxSplit, 4u);
    while (count < lim) {
        uint bestIdx = 0xFFFFFFFFu;
        float bestScore = 0.0;
        for (uint i = 0u; i < count; ++i) {
            float sc = wfLightTreeSplitScore(P, stack[i]);
            if (sc > bestScore) {
                bestScore = sc;
                bestIdx = i;
            }
        }
        if (bestIdx == 0xFFFFFFFFu) break;
        uint b = 8u + stack[bestIdx] * 16u;
        uint c0 = gLightGrid[b + 7u];
        uint c1 = gLightGrid[b + 13u];
        stack[bestIdx] = c0;
        stack[count] = c1;
        count += 1u;
    }
}

float wfLightTreePdf(float3 P, uint lightIdx, uint numLocal, bool useSplit, uint maxSplit) {
    if (numLocal == 0u) return 0.0;
    if (gLightGrid[0] != 2u || gLightGrid[2] == 0u) {
        return 1.0 / float(numLocal);
    }
    uint stack[4];
    uint stackCnt = 0u;
    if (useSplit && maxSplit > 1u && numLocal > 1u) {
        wfBuildSplitStack(P, maxSplit, stack, stackCnt);
    }
    uint node = gLightGrid[1];
    float pdf = 1.0;
    for (uint depth = 0u; depth < 32u; ++depth) {
        if (stackCnt > 0u) {
            if (node == stack[0] || node == stack[1] || node == stack[2] || node == stack[3]) {
                pdf = 1.0;
            }
        }
        uint b = 8u + node * 16u;
        uint child0 = gLightGrid[b + 7u];
        uint child1 = gLightGrid[b + 13u];
        if (child1 == 0xFFFFFFFFu) {
            return max(pdf, 1e-10);
        }
        uint splitIdx = gLightGrid[b + 14u];
        float wL = wfLightTreeImportance(P, child0);
        float wR = wfLightTreeImportance(P, child1);
        float pL = wL / max(wL + wR, 1e-12);
        if (lightIdx < splitIdx) {
            pdf *= pL;
            node = child0;
        } else {
            pdf *= (1.0 - pL);
            node = child1;
        }
    }
    return max(pdf, 1e-10);
}

uint wfLookupEmissiveLight(uint instIdx, uint primIdx) {
    if (gLightGrid[0] != 2u || gLightGrid[5] == 0u) return 0xFFFFFFFFu;
    uint tblOff = gLightGrid[5];
    uint tblLen = gLightGrid[6];
    if (instIdx >= tblLen) return 0xFFFFFFFFu;
    return gLightGrid[tblOff + instIdx];
}

bool wfPickFromSubtree(
    float3 pos,
    uint startNode,
    float uTree,
    out uint outLi,
    out float outPSelect
) {
    return lightTreePick(pos, startNode, uTree, outLi, outPSelect);
}
#endif

// =====================================================================
// STAGE 2: Pure RT-Core Ray Intersection + Equiangular Fog + Hit Compaction
// =====================================================================
#if WF_STAGE == 2
#if WF_ENABLE_MEDIA
float wfFogExtAt(float3 p) {
    float d = gCam.fogParams0.w;
    float h = gCam.fogParams1.x;
    return (h <= 1e-4) ? d : (d * exp(-max(p.y, 0.0) / h));
}

// Is p (relative to a cone's apex) inside the forward nappe of the cone (axis v, cos half-angle cosO)?
bool wfInCone(float3 p, float3 v, float cosO) {
    return dot(p, v) >= cosO * length(p);
}

// The part of [0, segT] along co + t rd (co = ray origin relative to the cone's apex) inside the forward nappe of the
// cone (axis v, cos half-angle cosO > 0, a convex set: one interval). Empty = y <= x.
float2 wfConeClip(float3 co, float3 rd, float3 v, float cosO, float segT) {
    float c2 = cosO * cosO;
    float dv = dot(rd, v);
    float cv = dot(co, v);
    float a = dv * dv - c2 * dot(rd, rd);
    float b = 2.0 * (dv * cv - c2 * dot(rd, co));
    float c = cv * cv - c2 * dot(co, co);
    float r0 = segT;
    float r1 = segT;
    if (abs(a) < 1e-8) {
        if (abs(b) > 1e-8) {
            r0 = clamp(-c / b, 0.0, segT);
            r1 = r0;
        }
    } else {
        float disc = b * b - 4.0 * a * c;
        if (disc >= 0.0) {
            float sq = sqrt(disc);
            float q0 = (-b - sq) / (2.0 * a);
            float q1 = (-b + sq) / (2.0 * a);
            r0 = clamp(min(q0, q1), 0.0, segT);
            r1 = clamp(max(q0, q1), 0.0, segT);
        }
    }
    // Pieces [0, r0], [r0, r1], [r1, segT]: keep the span of those whose midpoint is inside the cone
    float lo = segT;
    float hi = 0.0;
    float e0[3] = { 0.0, r0, r1 };
    float e1[3] = { r0, r1, segT };
    for (uint k = 0u; k < 3u; ++k) {
        if (e1[k] - e0[k] <= 1e-5) continue;
        if (wfInCone(co + rd * (0.5 * (e0[k] + e1[k])), v, cosO)) {
            lo = min(lo, e0[k]);
            hi = max(hi, e1[k]);
        }
    }
    return float2(lo, hi);
}

// The parts of the camera segment [0, segT] (ro + t rd) the local light gl can light at all (i0, i1; empty = y <= x):
// rect / disk = the front half-space of their emitting side, spot = its cone (apex moved back by R / sin(outer) so the
// cone holds the whole emitting sphere), sphere = the segment minus its interior. Triangles and emissive meshes are
// two-sided: the whole segment.
void wfFogLightClip(GpuLight gl, float3 ro, float3 rd, float segT, out float2 i0, out float2 i1) {
    i0 = float2(0.0, segT);
    i1 = float2(0.0, 0.0);
    uint lt = asuint(gl.posType.w);
    float3 c = gl.posType.xyz;
    if (lt == LIGHT_RECT || lt == LIGHT_DISK) {
        float3 n = normalize(gl.dirIntensity.xyz);
        float s0 = dot(ro - c, n);
        float ds = dot(rd, n);
        if (abs(ds) < 1e-8) {
            if (s0 <= 0.0) i0 = float2(0.0, 0.0);
        } else if (ds > 0.0) {
            i0.x = clamp(-s0 / ds, 0.0, segT);
        } else {
            i0.y = clamp(-s0 / ds, 0.0, segT);
        }
    } else if (lt == LIGHT_SPOT) {
        float cosO = gl.bitangentHeight.w;
        if (cosO > 0.05) {
            float3 v = normalize(gl.dirIntensity.xyz);
            float R = max(gl.tangentWidth.w, 1e-4);
            float sinO = sqrt(max(1.0 - cosO * cosO, 1e-6));
            i0 = wfConeClip(ro - (c - v * (R / sinO)), rd, v, cosO, segT);
        }
    } else if (lt == LIGHT_SPHERE) {
        // sampleAnalyticLight lights nothing within 1.01 R of the centre
        float R = max(gl.tangentWidth.w, 1e-4) * 1.01;
        float3 oc = ro - c;
        float b = dot(oc, rd);
        float disc = b * b - (dot(oc, oc) - R * R);
        if (disc > 0.0) {
            float sq = sqrt(disc);
            i0 = float2(0.0, clamp(-b - sq, 0.0, segT));
            i1 = float2(clamp(-b + sq, 0.0, segT), segT);
        }
    }
}

// Point a light's equiangular sampling centres on: the light's position (triangle: its centroid). An emissive mesh
// (neon tube, sign) is one point drawn on its surface (u), not its pivot.
float3 wfFogLightPoint(GpuLight gl, float2 u) {
    float3 lp = gl.posType.xyz;
    uint lt = asuint(gl.posType.w);
    if (lt == LIGHT_TRIANGLE) {
        lp += (gl.tangentWidth.xyz + gl.bitangentHeight.xyz) * (1.0 / 3.0);
    } else if (lt == LIGHT_EMISSIVE_MESH) {
        float3 mp, mn;
        if (emissiveMeshSamplePoint(gl, u, mp, mn)) lp = mp;
    }
    return lp;
}

// Kulla-Fajardo equiangular set-up about lPos over the intervals i0, i1: th = (thA0, thB0, thA1, thB1),
// returns the total angle (the integral of 1 / (D^2 + (t - delta)^2) dt over both intervals, x D).
float wfEquiangularSetup(float3 lPos, float3 ro, float3 rd, float2 i0, float2 i1, out float delta, out float D, out float4 th) {
    delta = dot(lPos - ro, rd);
    D = max(length(lPos - (ro + rd * delta)), 0.02);
    th = float4(0.0);
    if (i0.y > i0.x + 1e-4) th.xy = float2(atan((i0.x - delta) / D), atan((i0.y - delta) / D));
    if (i1.y > i1.x + 1e-4) th.zw = float2(atan((i1.x - delta) / D), atan((i1.y - delta) / D));
    return max(th.y - th.x, 0.0) + max(th.w - th.z, 0.0);
}

// One equiangular distance over the intervals of wfEquiangularSetup (dTh = its return); pdf over t.
float wfEquiangularSample(float u, float delta, float D, float4 th, float dTh, float2 i0, float2 i1, float segT, out float pdf) {
    float d0 = max(th.y - th.x, 0.0);
    float a = clamp(u, 0.0, 0.99999994) * dTh;
    float t = (a < d0)
        ? clamp(delta + D * tan(th.x + a), i0.x, i0.y)
        : clamp(delta + D * tan(th.z + (a - d0)), i1.x, i1.y);
    t = clamp(t, 1e-3, max(segT - 1e-3, 1e-3));
    pdf = D / max(dTh * (D * D + (t - delta) * (t - delta)), 1e-8);
    return t;
}

// Fog light-selection weight of a local light for the camera segment: its power (UsdLux normalize: intensity is the
// total, else intensity x area) x the Kulla-Fajardo integral (thB - thA) / D over the parts of the segment it lights.
float wfFogLightWeight(GpuLight gl, float3 ro, float3 rd, float segT) {
    if (!lightReachesFog(gl)) return 0.0;  // (a light of some items lights no fog, as in Cycles)
    uint lflags = uint(gl.extra.z + 0.5);
    float intensity = max(gl.dirIntensity.w, 0.0);
    float pwr = luma(gl.colorArea.rgb) *
                ((lflags & 1u) != 0u ? intensity : intensity * max(gl.colorArea.w, 1e-4));
    if (pwr <= 0.0) return 0.0;
    float2 i0, i1;
    wfFogLightClip(gl, ro, rd, segT, i0, i1);
    float delta, D;
    float4 th;
    float dTh = wfEquiangularSetup(wfFogLightPoint(gl, float2(0.5)), ro, rd, i0, i1, delta, D, th);
    return pwr * dTh / D;
}

// A light-tree node's fog importance for the camera segment: its largest over 4 points spread along [0, tLen]. A leaf
// is also scaled by the share of the segment its light can light at all (wfFogLightClip: a rect / disk seen from
// behind, a spot whose cone misses the ray = 0, never picked; partly = that share, floor 0.1), so fog samples go to
// the lights that light this ray. Both the pick and its probability use it, so the estimate stays exact.
float wfFogNodeImportanceSeg(float3 ro, float3 rd, float tLen, float segT, uint node) {
    float w = 0.0;
    for (uint k = 0u; k < 4u; ++k) {
        float3 p = ro + rd * ((float(k) + 0.5) * 0.25 * tLen);
        w = max(w, wfLightTreeImportance(p, node));
    }
    uint b = 8u + node * 16u;
    if (w > 0.0 && gLightGrid[b + 13u] == 0xFFFFFFFFu) {
        float2 i0, i1;
        wfFogLightClip(gLights[gLightGrid[b + 7u]], ro, rd, segT, i0, i1);
        float lit = max(i0.y - i0.x, 0.0) + max(i1.y - i1.x, 0.0);
        if (lit <= 1e-4) return 0.0;
        w *= max(lit / max(segT, 1e-4), 0.1);
    }
    return w;
}

// The fog's split stack (up to 4 disjoint subtrees, each sampled once): wfBuildSplitStack's Conty-Kulla split score,
// taken as the largest over 4 points along the segment instead of at its midpoint (a lamp near the camera or near
// the far end of a long beam no longer shares one pick with the whole scene).
void wfBuildSplitStackSeg(float3 ro, float3 rd, float tLen, uint maxSplit, out uint stack[4], out uint count) {
    stack[0] = gLightGrid[1];
    stack[1] = 0xFFFFFFFFu;
    stack[2] = 0xFFFFFFFFu;
    stack[3] = 0xFFFFFFFFu;
    count = 1u;
    uint lim = min(maxSplit, 4u);
    while (count < lim) {
        uint bestIdx = 0xFFFFFFFFu;
        float bestScore = 0.0;
        for (uint i = 0u; i < count; ++i) {
            uint nb = 8u + stack[i] * 16u;
            if (gLightGrid[nb + 13u] == 0xFFFFFFFFu) continue; // a leaf cannot split
            float sc = 0.0;
            for (uint k = 0u; k < 4u; ++k) {
                sc = max(sc, wfLightTreeSplitScore(ro + rd * ((float(k) + 0.5) * 0.25 * tLen), stack[i]));
            }
            if (sc > bestScore) {
                bestScore = sc;
                bestIdx = i;
            }
        }
        if (bestIdx == 0xFFFFFFFFu) break;
        uint b = 8u + stack[bestIdx] * 16u;
        uint c0 = gLightGrid[b + 7u];
        uint c1 = gLightGrid[b + 13u];
        stack[bestIdx] = c0;
        stack[count] = c1;
        count += 1u;
    }
}

// Light-tree pick for a camera segment: each node's importance is wfFogNodeImportanceSeg (one point picked mid-ray
// starved a light lighting another part of the beam: fireflies), the probability returned is exact for the light
// picked.
bool wfPickFromSubtreeSeg(float3 ro, float3 rd, float tLen, float segT, uint startNode, float uTree, out uint outLi, out float outPSelect) {
    uint node = startNode;
    float pdf = 1.0;
    float u = clamp(uTree, 0.0, 0.99999994);
    for (uint depth = 0u; depth < 32u; ++depth) {
        uint b = 8u + node * 16u;
        uint child0 = gLightGrid[b + 7u];
        uint child1 = gLightGrid[b + 13u];
        if (child1 == 0xFFFFFFFFu) {
            outLi = child0;
            outPSelect = max(pdf, 1e-10);
            return true;
        }
        float wL = wfFogNodeImportanceSeg(ro, rd, tLen, segT, child0);
        float wR = wfFogNodeImportanceSeg(ro, rd, tLen, segT, child1);
        float pL = (wL + wR > 1e-12) ? wL / (wL + wR) : 0.5;
        if (u < pL) {
            u = clamp(u / max(pL, 1e-10), 0.0, 0.99999994);
            pdf *= pL;
            node = child0;
        } else {
            u = clamp((u - pL) / max(1.0 - pL, 1e-10), 0.0, 0.99999994);
            pdf *= (1.0 - pL);
            node = child1;
        }
    }
    outLi = 0u;
    outPSelect = 0.0;
    return false;
}

// Renders of at least this many spp (csWfIntersect's gPush.p0 = the render's total spp; 0 for interactive / DLSS
// frames, read as 1) take one equiangular fog light sample per camera ray instead of 2-3.
static const uint WF_FOG_ONE_SAMPLE_SPP = 32u;

// wfSanitize at the path's wavelengths
WfTp wfSpSanitize(WfTp v) {
    return select(isfinite(v) & (v > 0.0), v, WfTp(0.0));
}

// Kulla & Fajardo (2012) Equiangular Single-Scattering for World Fog (headlight beams, lantern halos, night mist)
// Luna (e): the in-scattered light comes back at the path's wavelengths (WfTp): the fog's albedo upsampled, each
// light's own spectrum (Planck's law where it has a colour temperature) and the glass a fog light sample's shadow ray
// crosses at each wavelength (traceVisibilitySpectral4). The RGB kernels: exactly the linear Rec.709 sum it was.
WfTp wfEvalEquiangularFog(
    uint2 px,
    uint qmcSample,
    uint bounce,
    float3 ro,
    float3 rd,
    float segT,
    uint firstLocal,
    uint numLocal,
    bool hasDome,
    uint totalSpp,
    inout uint rng
) {
    float fogD = gCam.fogParams0.w;
    if (fogD <= 1e-6 || segT <= 1e-3) return WfTp(0.0);
    WfTp fogCol = wfSpR(max(gCam.fogParams0.rgb, float3(0.0)));
    float anisoG = clamp(gCam.fogParams1.y, -0.92, 0.92);
    WfTp inScat = WfTp(0.0);
    uint vDim = 150u + bounce * 8u;

    // 1. Local lights (spotlights/headlights/streetlamps/bulbs/neon) via Ray-Segment Equiangular Importance Sampling,
    //    each light's distance sampled only over the parts of the segment it can light (wfFogLightClip)
    if (numLocal > 0u) {
        // camera rays of a low-spp (draft / interactive) render: 2 fog light samples, 3 from 8 local lights (smoother
        // halos round lamps, tubes, pylons at 1-16 spp). From WF_FOG_ONE_SAMPLE_SPP spp one sample a camera ray: still
        // that many unbiased fog samples a pixel, a third of the fog shadow rays (the denoiser sees the same halo).
        bool fogHighSpp = totalSpp >= WF_FOG_ONE_SAMPLE_SPP;
        uint vSamples = (bounce == 0u && numLocal > 1u && !fogHighSpp) ? ((numLocal >= 8u) ? 3u : 2u) : 1u;
        // Light pick: (li, pL) per sample, then one shared equiangular + NEE evaluation below
        uint picks[4];
        float pickP[4];
        uint nPicks = 0u;
        if (numLocal <= 64u) {
            // Exact Kulla-Fajardo ray-segment weights (power x (thB - thA) / D over the lit part of the segment)
            // A quarter of the picks go evenly to every light that lights the segment (a defensive mixture): the weights
            // don't know what is in the way, so inside the cone of a strong spot shaded by its own lamp nearly every pick
            // was that spot, and the haze the other lights make there was all but never sampled: a dark wedge.
            float totalW = 0.0;
            uint nLit = 0u;
            for (uint i = 0u; i < numLocal; ++i) {
                float wi = wfFogLightWeight(gLights[firstLocal + i], ro, rd, segT);
                totalW += wi;
                nLit += (wi > 0.0) ? 1u : 0u;
            }
            if (totalW > 1e-12) {
                float evenW = totalW / (3.0 * float(max(nLit, 1u)));
                totalW += evenW * float(nLit);
                for (uint s = 0u; s < vSamples; ++s) {
                    float uRaw = sobolBurley1D(qmcSample, qmcDimSeed(px, vDim + s, 0x6011u + s * 41u));
                    float target = ((float(s) + uRaw) / float(vSamples)) * totalW;
                    uint li = 0xFFFFFFFFu;
                    float chosenW = 0.0;
                    float accW = 0.0;
                    for (uint i = 0u; i < numLocal; ++i) {
                        float wi = wfFogLightWeight(gLights[firstLocal + i], ro, rd, segT);
                        wi += (wi > 0.0) ? evenW : 0.0;
                        accW += wi;
                        if (wi > 0.0) {
                            li = firstLocal + i;
                            chosenW = wi;
                            if (accW >= target) break;
                        }
                    }
                    if (li == 0xFFFFFFFFu || chosenW <= 0.0) continue;
                    picks[nPicks] = li;
                    pickP[nPicks] = (chosenW / totalW) * float(vSamples);
                    nPicks += 1u;
                }
            }
        } else {
            // (this branch: > 64 local lights) camera rays split the tree into up to 3 subtrees along the segment
            uint maxV = (bounce == 0u && !fogHighSpp && gLightGrid[0] == 2u && gLightGrid[2] > 0u) ? ((numLocal >= 8u) ? 3u : 2u) : 1u;
            uint vStack[4];
            uint vCnt = 1u;
            float tLen = min(segT, 45.0);
            if (maxV > 1u) {
                wfBuildSplitStackSeg(ro, rd, tLen, maxV, vStack, vCnt);
            } else if (gLightGrid[0] == 2u && gLightGrid[2] > 0u) {
                vStack[0] = gLightGrid[1];
            } else {
                vStack[0] = 0xFFFFFFFFu;
            }
            for (uint s = 0u; s < vCnt; ++s) {
                uint li = firstLocal;
                float pL = 1.0 / float(numLocal);
                float uTree = sobolBurley1D(qmcSample, qmcDimSeed(px, vDim + s, 0x6011u + s * 41u));
                if (vStack[0] != 0xFFFFFFFFu) {
                    // Importance over the whole segment (4 points), not one random mid-ray point
                    if (!wfPickFromSubtreeSeg(ro, rd, tLen, segT, vStack[s], uTree, li, pL) || pL <= 0.0) continue;
                } else {
                    li = firstLocal + min(uint(uTree * float(numLocal)), numLocal - 1u);
                }
                picks[nPicks] = li;
                pickP[nPicks] = pL;
                nPicks += 1u;
            }
        }

        for (uint s = 0u; s < nPicks; ++s) {
            uint li = picks[s];
            float pL = pickP[s];
            GpuLight gl = gLights[li];
            if (!lightReachesFog(gl)) continue;
            float2 i0, i1;
            wfFogLightClip(gl, ro, rd, segT, i0, i1);
            float3 lPos = wfFogLightPoint(gl, rand02(rng));
            float delta, D;
            float4 th;
            float dTh = wfEquiangularSetup(lPos, ro, rd, i0, i1, delta, D, th);
            if (dTh <= 1e-5) continue;
            float uEq = sobolBurley1D(qmcSample, qmcDimSeed(px, vDim + 2u + s, 0x6077u + s * 59u));
            float pdfEq;
            float tEq = wfEquiangularSample(uEq, delta, D, th, dTh, i0, i1, segT, pdfEq);
            float3 Pv = ro + rd * tEq;
            float sigmaS = wfFogExtAt(Pv);
            if (sigmaS <= 1e-6) continue;
            LightSample ls;
            float2 uL = sobolBurley2D(qmcSample, qmcDimSeed(px, vDim + 4u + s, 0x60ddu + s * 73u));
            if (sampleAnalyticLight(li, Pv, uL, ls) && ls.pdf > 1e-8 && any(ls.radiance > 0.0)) {
                float tMax = ls.isDistant ? 1e20 : max(ls.dist - 1e-3, 1e-4);
                // spectral: a lamp behind a shop window still lights the air outside it (tinted, dimmed)
                uint fogVisCode = 0u;
#if WF_SPECTRAL
                WfTp fogVis = WfTp(1.0);
                if (ls.castShadow) {
                    float3 fogVisRgb;
                    fogVis = traceVisibilitySpectral4(Pv, ls.dir, 1e-3, tMax, rand01(rng), lightShadowLinkTag(li), fogVisCode, fogVisRgb);
                }
#else
                float3 fogVis = ls.castShadow ? traceVisibilitySpectral(Pv, ls.dir, 1e-3, tMax, rand01(rng), lightShadowLinkTag(li), fogVisCode)
                                              : float3(1.0);
#endif
                if (any(fogVis > 0.0)) {
                    float trCam = exp(-evalFogOpticalDepth(ro, rd, tEq));
                    // Wave 22 (stage god-rays FAULT-LOG #3): Cycles' homogeneous volume is one Henyey-Greenstein lobe
                    // of the fog's own g and plain Beer-Lambert to the light. The dual-lobe "Mie" mix (gFwd 0.86 +
                    // gWide 0.42 at g 0.65) was 0.67x HG at 17-30 deg, the angles a spot aimed near the lens is seen
                    // at (the rim halo read 0.51x), 1.1x at 60 deg, and 12x forward at g 0 (no isotropic fog at all);
                    // the trL^0.55 "multi-scatter lift" faked what volume_bounces now traces (csWfIntersect).
                    float trL = exp(-evalFogOpticalDepth(Pv, ls.dir, min(tMax, 200.0)));
                    float ph = hgPhase(dot(rd, ls.dir), anisoG);
                    inScat += fogCol * (sigmaS * trCam * trL * ph) * fogVis * wfSpLight(li, ls.radiance) / max(pdfEq * ls.pdf * pL, 1e-8);
                }
            }
        }
    }

    // 2. Distant Sun & Dome ambient atmospheric glow along [0, segT]
    if (firstLocal > 0u || hasDome) {
        float uT = sobolBurley1D(qmcSample, qmcDimSeed(px, vDim + 6u, 0x6113u));
        float tS = clamp(uT * segT, 1e-3, segT - 1e-3);
        float pdfT = 1.0 / max(segT, 1e-4);
        float3 Pv = ro + rd * tS;
        float sigmaS = wfFogExtAt(Pv);
        if (sigmaS > 1e-6) {
            float trCam = exp(-evalFogOpticalDepth(ro, rd, tS));
            if (firstLocal > 0u) {
                float pSunIdx;
                uint di = wfPickSun(firstLocal, firstLocal > 1u ? rand01(rng) : 0.0, pSunIdx);
                LightSample ls;
                if (lightReachesFog(gLights[di]) && sampleAnalyticLight(di, Pv, rand02(rng), ls) && ls.pdf > 1e-8 && any(ls.radiance > 0.0)) {
                    if (!ls.castShadow || traceVisibilityEx(Pv, ls.dir, 1e-3, 1e20, rand01(rng), lightShadowLinkTag(di)) == 0u) {
                        float trL = exp(-evalFogOpticalDepth(Pv, ls.dir, 200.0));
                        float ph = hgPhase(dot(rd, ls.dir), anisoG);
                        inScat += fogCol * (sigmaS * trCam * trL * ph / pSunIdx) * wfSpLight(di, ls.radiance) / max(pdfT * ls.pdf, 1e-8);
                    }
                }
            }
            if (hasDome) {
                float3 dDir, dRad;
                float dPdf;
                float2 uD = sobolBurley2D(qmcSample, qmcDimSeed(px, vDim + 7u, 0x6179u));
                sampleDome(uD, dDir, dRad, dPdf);
                if (dPdf > 1e-8 && any(dRad > 0.0) && traceVisibility(Pv, dDir, 1e-3, 1e20, rand01(rng))) {
                    float trL = exp(-evalFogOpticalDepth(Pv, dDir, 200.0));
                    float ph = hgPhase(dot(rd, dDir), anisoG);
                    inScat += fogCol * (sigmaS * trCam * trL * ph) * wfSpE(dRad) / max(pdfT * dPdf, 1e-8);
                }
            }
        }
    }
    return wfSpSanitize(inScat);
}

// M4: 3D grid volumes (OpenVDB / dense grids, gVolumes) on the wavefront, ported from the megakernel's
// sampleSegmentMedia: per volume the Planck blackbody / flame emission by 16-step quadrature along the segment
// (transmittance-weighted), then Woodcock delta tracking against the volume's majorant. World fog keeps its own
// equiangular single scattering above. Returns true when the ray scatters inside a volume before the surface.
// Wave 6: optical depth of every grid volume but `skip` along [ta, tb] of the ray (nSteps midpoint samples per volume
// segment): what attenuates one volume's emission on its way out through the volumes it overlaps
float wfOtherVolumesTau(float3 ro, float3 rd, float3 invDir, float ta, float tb, uint skip, uint numVol, uint nSteps) {
    float tau = 0.0;
    if (tb <= ta) return 0.0;
    for (uint vj = 0u; vj < numVol; ++vj) {
        if (vj == skip) continue;
        GpuVolume ov = gVolumes[vj];
        float dScale = ov.bboxMinDens.w;
        if (dScale <= 1e-6) continue;
        float a, b;
        if (!intersectAabb(ro, invDir, ov.bboxMinDens.xyz, ov.bboxMaxMaxExt.xyz, a, b)) continue;
        a = max(a, ta);
        b = min(b, tb);
        if (b <= a) continue;
        float dt = (b - a) / float(nSteps);
        float sumD = 0.0;
#if RT_ENABLE_NANOVDB
        if (volIsNanovdb(ov)) {
            if (nanovdbGridValid(ov.dimsOffset.w)) {
                NvdbAccessor na = volNanovdbAccessor(ov);
                for (uint s = 0u; s < nSteps; ++s) sumD += nanovdbSampleWorld(na, ro + rd * (a + (float(s) + 0.5) * dt), true);
            }
        } else
#endif
        for (uint s = 0u; s < nSteps; ++s) sumD += sampleVolumeGrid(ov, ro + rd * (a + (float(s) + 0.5) * dt)).x;
        tau += sumD * dt * dScale;
    }
    return tau;
}

static const uint WF_WOODCOCK_MAX_STEPS = 1024u;  // dense-grid delta tracking cap (tau > 50 clouds)

// A grid volume's emission at the path's wavelengths (common.slang evalVolumeEmission): Planck's law per wavelength
// in blackbody mode (heat = kK), else the emission colour as an illuminant
WfTp wfSpVolumeEmission(GpuVolume vol, float heatOrFlame) {
#if WF_SPECTRAL
    if (heatOrFlame <= 1e-4 || abs(vol.emitColorStr.w) <= 1e-5) return float4(0.0);
    if (vol.emitColorStr.w < 0.0) {
        float T = max(heatOrFlame * 1000.0, 0.0);
        float T2 = T * T;
        float power = 1.8049358e-14 * T2 * T2;  // as planckBlackbodyRadiance: luminance sigma T^4 (scene units)
        return specPlanckNormalised(T) * (power * (-vol.emitColorStr.w)) * specReflect(vol.emitColorStr.rgb);
    }
    return specIlluminant((vol.emitColorStr.rgb * vol.emitColorStr.w) * heatOrFlame);
#else
    return evalVolumeEmission(vol, heatOrFlame);
#endif
}

bool wfSampleGridVolumes(
    float3 ro,
    float3 rd,
    float segT,
    uint numVol,
    inout uint rng,
    out float scatterT,
    out float3 scatterColor,
    out float anisoG,
    out uint receiverSet,
    out WfTp volumeEmit
) {
    scatterT = segT;
    scatterColor = float3(1.0);
    anisoG = 0.0;
    receiverSet = 0u;
    volumeEmit = WfTp(0.0);
    float3 invDir = 1.0 / select(abs(rd) > 1e-6, rd, float3(1e-6));
    for (uint vi = 0u; vi < numVol; ++vi) {
        GpuVolume vol = gVolumes[vi];
        float t0, t1;
        if (!intersectAabb(ro, invDir, vol.bboxMinDens.xyz, vol.bboxMaxMaxExt.xyz, t0, t1)) continue;
        t0 = max(t0, 0.0);
        t1 = min(t1, segT);
        if (t1 <= t0) continue;
        float dScale = vol.bboxMinDens.w;
        float majorant = max(vol.bboxMaxMaxExt.w, 1e-4);
#if RT_ENABLE_NANOVDB
        if (volIsNanovdb(vol)) {
            // Phase 1A: emission, as a dense grid's (16-step transmittance-weighted quadrature, other volumes
            // attenuating it). The heat / flame value comes from the volume's second FloatGrid when it has one
            // (dimsOffset.z = 1, its byte offset in dimsOffset.y: flame, or for blackbody mode the file's temperature,
            // vol.heat to kK), else from the density grid itself (emission x density).
            if (abs(vol.emitColorStr.w) > 1e-5 && nanovdbGridValid(vol.dimsOffset.w)) {
                NvdbAccessor nd = volNanovdbAccessor(vol);
                bool hasFlame = vol.dimsOffset.z == 1u && nanovdbGridValid(vol.dimsOffset.y);
                NvdbAccessor nf = nanovdbAccessorInit(hasFlame ? vol.dimsOffset.y : vol.dimsOffset.w, 1.0);
                const uint eSteps = 16u;
                float dt = (t1 - t0) / float(eSteps);
                float tau = 0.0;
                bool others = numVol > 1u;
                float otherTau = others ? wfOtherVolumesTau(ro, rd, invDir, 0.0, t0, vi, numVol, 8u) : 0.0;
                float tPrev = t0;
                for (uint es = 0u; es < eSteps; ++es) {
                    float tm = t0 + (float(es) + rand01(rng)) * dt;
                    if (others) {
                        otherTau += wfOtherVolumesTau(ro, rd, invDir, tPrev, tm, vi, numVol, 1u);
                        tPrev = tm;
                    }
                    float3 p = ro + rd * tm;
                    float d = nanovdbSampleWorld(nd, p, true);
                    float heat = d;
                    if (hasFlame) heat = vol.heat.y > 0.0 ? volNanovdbFire(vol, nf, p) : nanovdbSampleWorld(nf, p, true) * vol.heat.x;
                    float segTau = d * dScale * dt;
                    WfTp em = wfSpVolumeEmission(vol, heat);
                    if (any(em > 0.0)) {
                        volumeEmit += exp(-(tau + 0.5 * segTau + otherTau)) * em * dt;
                    }
                    tau += segTau;
                }
            }
            // Luna M5 Slice C: NanoVDB density grid: HDDA Woodcock delta tracking
            if (dScale > 1e-6 && t0 < scatterT && nanovdbGridValid(vol.dimsOffset.w)) {
                NvdbAccessor na = volNanovdbAccessor(vol);
                NvdbTrackResult tr = nanovdbDeltaTrack(na, ro, rd, t0, min(t1, scatterT), dScale, true, rng);
                if (tr.collided && tr.t < scatterT) {
                    scatterT = tr.t;
                    scatterColor = vol.colorAniso.rgb;
                    anisoG = vol.colorAniso.w;
                    receiverSet = uint(vol.heat.z);
                }
            }
            continue;
        }
#endif
        if (abs(vol.emitColorStr.w) > 1e-5) {
            const uint eSteps = 16u;
            float dt = (t1 - t0) / float(eSteps);
            float tau = 0.0;
            // Wave 6: overlapping volumes also attenuate this one's emission (their optical depth from the ray
            // origin to each emission sample, accumulated step by step)
            bool others = numVol > 1u;
            float otherTau = others ? wfOtherVolumesTau(ro, rd, invDir, 0.0, t0, vi, numVol, 8u) : 0.0;
            float tPrev = t0;
            for (uint es = 0u; es < eSteps; ++es) {
                float tm = t0 + (float(es) + rand01(rng)) * dt;
                if (others) {
                    otherTau += wfOtherVolumesTau(ro, rd, invDir, tPrev, tm, vi, numVol, 1u);
                    tPrev = tm;
                }
                float2 df = vol.heat.y > 0.0 ? sampleVolumeFire(vol, ro + rd * tm, false)
                                             : sampleVolumeGrid(vol, ro + rd * tm) * float2(1.0, vol.heat.x);
                float segTau = df.x * dScale * dt;
                WfTp em = wfSpVolumeEmission(vol, df.y);
                if (any(em > 0.0)) {
                    volumeEmit += exp(-(tau + 0.5 * segTau + otherTau)) * em * dt;
                }
                tau += segTau;
            }
        }
        if (dScale > 1e-6 && majorant > 1e-5) {
            float t = t0;
            bool done = false;
            for (uint step = 0u; step < WF_WOODCOCK_MAX_STEPS; ++step) {
                t += -log(max(1.0 - rand01(rng), 1e-5)) / majorant;
                if (t >= min(t1, scatterT)) {
                    done = true;
                    break;
                }
                float ext = sampleVolumeGrid(vol, ro + rd * t).x * dScale;
                if (rand01(rng) * majorant < ext) {
                    scatterT = t;
                    scatterColor = vol.colorAniso.rgb;
                    anisoG = vol.colorAniso.w;
                    receiverSet = uint(vol.heat.z);
                    done = true;
                    break;
                }
            }
            if (!done) {
                // Wave 6: still inside after the cap (extreme optical depth): the medium absorbs the path here
                // (scatterColor 0: the caller ends it) instead of leaking the background through
                scatterT = t;
                scatterColor = float3(0.0);
                anisoG = 0.0;
            }
        }
    }
    return scatterT < segT;
}

// M4: next-event estimation from a volume scatter vertex. The lights are picked as csWfShade picks them at bounces
// >= 1 (sun share wfSunPickProb, local lights through the light tree from its root) and the dome through its portals
// at bounces 0..1, so the next step's MIS on a light / dome hit (lastBsdfPdf = the phase pdf, marked negative: no
// bounce-0 tree splitting) weighs the same two strategies. Shadow rays go to the fused queue; the shadow kernel's
// ratio tracking (WF_SHADOW_MEDIA) attenuates them through the volumes and the fog.
void wfVolumeNee(
    uint fullPx,
    uint bounce,
    float3 pos,
    float3 inDir,
    float anisoG,
    uint receiverSet,
    WfTp throughput,
    float cl,
    uint firstLocal,
    uint numLocal,
    bool hasDome,
    uint shadowMeta,
    float3 b0Frac,
    GuideQuery vq,
    float vBeta,
    inout uint rng
) {
    uint selLi[2];
    float selP[2];
    uint nSel = 0u;
    if (firstLocal > 0u || numLocal > 0u) {
        float pSun = wfSunPickProb(firstLocal, numLocal);
        float uPick = rand01(rng);
        if (uPick < pSun) {
            float pSunIdx;
            selLi[0] = wfPickSun(firstLocal, firstLocal > 1u ? rand01(rng) : 0.0, pSunIdx);
            selP[0] = max(pSun, 1e-6) * pSunIdx;
            nSel = 1u;
        } else if (numLocal > 0u) {
            uint li = firstLocal;
            float pL = 1.0 / float(numLocal);
            if (gLightGrid[0] == 2u && gLightGrid[2] > 0u) {
                if (!wfPickFromSubtree(pos, gLightGrid[1], rand01(rng), li, pL)) pL = 0.0;
            } else {
                li = firstLocal + min(uint(rand01(rng) * float(numLocal)), numLocal - 1u);
            }
            if (pL > 0.0) {
                selLi[0] = li;
                selP[0] = pL * max(1.0 - pSun, 1e-6);
                nSel = 1u;
            }
        }
    }
    if (hasDome) {
        selLi[nSel] = 0xFFFFFFFFu;
        selP[nSel] = 1.0;
        nSel += 1u;
    }
    for (uint k = 0u; k < nSel; ++k) {
        uint li = selLi[k];
        float3 lDir, lRad;
        float lPdf, tMax;
        bool isDelta = false;
        bool castShadow = true;
        if (li == 0xFFFFFFFFu) {
            if (bounce <= 1u) {
                sampleDomePortalMix(pos, rand02(rng), lDir, lRad, lPdf);
            } else {
                sampleDome(rand02(rng), lDir, lRad, lPdf);
            }
            tMax = 1e20;
        } else {
            if (!lightReachesVolume(gLights[li], receiverSet)) continue;
            LightSample ls;
            if (!sampleAnalyticLight(li, pos, rand02(rng), ls)) continue;
            lDir = ls.dir;
            lRad = ls.radiance;
            lPdf = ls.pdf * selP[k];
            tMax = ls.isDistant ? 1e20 : max(ls.dist - 1e-3, 1e-4);
            isDelta = ls.isDelta;
            castShadow = ls.castShadow;
        }
        if (!(lPdf > 1e-8) || !any(lRad > 0.0)) continue;
        float ph = hgPhase(dot(inDir, lDir), anisoG);
        // Rank 10: the scatter direction's technique is the phase / guide mixture (wfVolumeScatterDir)
        float pScat = (vBeta > 0.0) ? guideMixPdf(ph, pdfVmfGuide(vq, lDir), vBeta) : ph;
        float mis = isDelta ? 1.0 : powerHeuristic(lPdf, pScat);
        WfTp lRadS;
        if (li == 0xFFFFFFFFu) lRadS = wfSpE(lRad); else lRadS = wfSpLight(li, lRad);
        uint linkTag = (li == 0xFFFFFFFFu) ? 0u : lightShadowLinkTag(li);
        WfTp cSp = throughput * lRadS * ph * (linkTag != 0u && castShadow ? 1.0 : mis) / lPdf;
        float3 c0 = wfSanitize(wfSpRgb(cSp));
        float3 c = clampLightSum(c0, cl);
        float3 df = (bounce == 0u) ? float3(1.0) : b0Frac;
        uint lgIdx = 0u;
#if WF_ENABLE_AOVS
        lgIdx = (li == 0xFFFFFFFFu) ? gCam.aovSlots5.y : lightGroupOf(li);
#endif
        if (!castShadow) {
            // a light that casts no shadow: still attenuated by the media between (ratio tracking here)
            float tr = evalMediaTransmittanceRatio(pos, lDir, min(tMax, 200.0), rng);
            c *= tr * ((shadowMeta & WF_SM_FILTER_NEG) != 0u ? -1.0 : 1.0);
            uint sb = fullPx * WF_SUM_STRIDE;
            wfAddDiffSpec(sb, wfSanitize(c * df), wfSanitize(c * (1.0 - df)));
#if WF_ENABLE_AOVS
            wfDeepAddColor(fullPx, (shadowMeta >> WF_SM_DEEP_SHIFT) & 15u, wfSanitize(c));
#endif
            continue;
        }
        uint meta = shadowMeta | WF_SM_VOLUME;
        if (((shadowMeta >> WF_SM_NBIN_SHIFT) & 7u) == GUIDE_BIN_VOLUME && !isDelta) {
            // Rank 10: an unoccluded volume NEE ray trains the medium's guide cell (Le luma / light pdf, f16)
            float tw = luma(max(lRad, float3(0.0))) / lPdf;
            if (!(tw > 0.0 && tw < 65000.0)) meta = (meta & ~(7u << WF_SM_NBIN_SHIFT)) | (WF_SPX_NBIN_NONE << WF_SM_NBIN_SHIFT);
            else meta = (meta & 0xFFFFu) | (f32tof16(tw) << 16u);
        } else {
            meta = (meta & ~(7u << WF_SM_NBIN_SHIFT)) | (WF_SPX_NBIN_NONE << WF_SM_NBIN_SHIFT);
        }
        wfEnqueueShadow(false, fullPx, pos, tMax, lDir, asuint(linkTag != 0u ? mis : rand01(rng)), c * df, c * (1.0 - df),
                        wfSpClampLike(cSp, c0, c), meta, linkTag, lgIdx);
    }
}

#if WF_ENABLE_AOVS
// Fog / volume light reaching the pixel straight from the medium: the "volume" AOV (or "transmission" when the path's
// first surface was a transmission bounce), light group "rest".
void wfIsectVolumeAov(WfPathState st, uint bounce, float3 rad) {
    float3 v = rad * wfFilterSign(st);
    bool trans = (bounce > 0u) && wfB0Trans(st);
    if (!trans) wfAovAddColor(WF_AOV_VOL, st.slotPx.x, v);
    wfAovAddLight(WF_LG_REST, trans, st.slotPx.x, v);
}
#endif

// Wave 22: which path segments take the world fog's single-scatter NEE (wfEvalEquiangularFog). volume_bounces 0 (the
// Cycles parity measured 0.84-0.88x on the stage haze): camera rays and bounce-1 glossy reflections, as before.
// volume_bounces >= 1: every segment, as Cycles samples the volume on every segment: the continuation of a fog / grid
// scatter (double scatter of the lights) and the diffuse / glossy rays of surfaces (the haze glow that lights them).
bool wfFogNeeOn(uint bounce, bool lastWasSpecular) {
    return bounce == 0u || (bounce == 1u && lastWasSpecular) || wfMaxVolumeBounces() >= 1u;
}

// The world fog's single scattering of every light over [0, segT] of this ray (when wfFogNeeOn), added to the path.
void wfFogSegmentNee(
    inout WfPathState st,
    uint2 px,
    uint sampleIdx,
    uint bounce,
    bool lastWasSpecular,
    float3 ro,
    float3 rd,
    float segT,
    WfTp throughput,
    uint firstLocal,
    uint numLocal,
    bool hasDome,
    float clampIndirect
) {
    if (!wfFogNeeOn(bounce, lastWasSpecular)) return;
    uint vQmc = wfQmcSample(sampleIdx);
    uint vRng = asuint(st.originRng.w);
    // Luna (e): the fog's in-scattered light at the path's wavelengths (wfEvalEquiangularFog)
    float3 volRad = wfSpRgb(throughput * wfEvalEquiangularFog(px, vQmc, bounce, ro, rd, segT, firstLocal, numLocal, hasDome, max(gPush.p0, 1u), vRng));
    // Primary rays keep the fog's full HDR range (lamp aureoles feed glare / bloom); the clamp only tames the fog
    // seen by deeper rays (Cycles sample_clamp_indirect)
    float vClamp = (bounce == 0u) ? 0.0 : clampIndirect;
    volRad = clampLightSum(volRad, vClamp);
    if (bounce == 0u) {
        st.diffTpB.xyz += volRad;
    } else {
        wfAddInd(st, volRad);
    }
#if WF_ENABLE_AOVS
    wfIsectVolumeAov(st, bounce, volRad);
#endif
    st.originRng.w = asfloat(vRng);
}

// Wave 22: free-flight (delta tracking) distance in the world fog over [0, segT]: the majorant is the fog's density
// (a height fog thins upward: exp(-max(y, 0) / h) <= 1), a tentative collision is real with probability local / max.
// Returns true with tScat when the ray scatters before segT: probability 1 - T(segT), pdf sigma_t(t) T(t), so the
// scattered path's weight is the albedo alone and a ray that passes keeps weight 1 (T / P(pass)). Past 256 tentative
// collisions (a very dense height fog) the ray passes.
bool wfFogFreeFlight(float3 ro, float3 rd, float segT, inout uint rng, out float tScat) {
    float maj = gCam.fogParams0.w;
    tScat = segT;
    float t = 0.0;
    for (uint k = 0u; k < 256u; ++k) {
        t += -log(max(1.0 - rand01(rng), 1e-7)) / maj;
        if (t >= segT) return false;
        if (rand01(rng) * maj <= wfFogExtAt(ro + rd * t)) {
            tScat = t;
            return true;
        }
    }
    return false;
}
#endif  // WF_ENABLE_MEDIA

// Wave 24: the cold half of a state csWfIntersect loaded hot, once (a branch before may have stored both halves:
// reading them back gives what it wrote)
void wfIsectCold(uint slot, inout WfPathState st, inout bool coldLoaded) {
    if (!coldLoaded) {
        wfLoadCold(slot, st);
        coldLoaded = true;
    }
}

// Whether a non-opaque triangle stands where the ray meets it (a cut-out by its opacity there), and whether it may let the
// ray through once it is shaded (`clear`).
bool wfStands(GpuInstance inst, uint primIdx, float2 bary, out bool clear) {
    GpuMaterial mat = gMaterials[inst.materialIndex];
    float thresh = mat.sheenParams.z;
    float alpha = mat.baseColorAlpha.a;
    if (mat.texIds1.y != TEX_NONE) {
        uint i0 = gIndices[inst.indexOffset + primIdx * 3u + 0u];
        uint i1 = gIndices[inst.indexOffset + primIdx * 3u + 1u];
        uint i2 = gIndices[inst.indexOffset + primIdx * 3u + 2u];
        float2 uv = gVertices[inst.vertexOffset + i0].uv0 * (1.0 - bary.x - bary.y)
            + gVertices[inst.vertexOffset + i1].uv0 * bary.x + gVertices[inst.vertexOffset + i2].uv0 * bary.y;
        float2 ouv;
        uint otex = matSlotTex(mat.texIds1.y, mat.udimTables.x, uv, ouv);  // a UDIM opacity: its own tile
        float4 tex = sampleSparseTex(otex, ouv, 0.0);
        alpha *= (mat.texIds1.z & 2u) != 0u ? tex.r : tex.a;
    }
    // (one whose own program says what light goes through it is asked where it is shaded; 0x80: bsdf.slang MAT_FILM)
    bool cut = (mat.texIds1.w & MAT_CUT) != 0u;
    clear = cut || (mat.texIds1.z & 0x80u) != 0u || (thresh <= 0.0 && alpha < 0.999);
    return cut || thresh <= 0.0 || alpha >= thresh;
}

void wfIntersectOne(uint i) {
    uint pingPong = gPush.p2 & 1u;
    uint qCnt = gWfCounters[WFC_RAYQ0 + pingPong];
    if (i >= qCnt) return;

    uint slot = gWfQueues[pingPong * gPush.poolSize + i];
    // Wave 24: the hot half only (48 B); a branch that reads or writes radiance, emission, guides or the
    // first-surface fractions loads the cold half first (wfIsectCold), and every store there writes both halves.
    // A plain surface hit (routed to a shade queue below) never touches the cold half.
    WfPathState st = wfLoadRay(slot);
    bool coldLoaded = false;
    uint flags = st.dirPdfTpFlags.w;
    if ((flags & 1u) == 0u) return;

    uint bounce = wfSlotStep(st);
    uint2 px = wfPxOf(st.slotPx.x);
    uint sampleIdx = wfSlotSample(st);
#if WF_SPECTRAL
    // Rank 12: the 4th wavelength's throughput lives in the cold half; the path's wavelengths from (pixel, sample)
    wfIsectCold(slot, st, coldLoaded);
    specBegin(px, wfQmcSample(sampleIdx));
#endif
    float3 rayOrigin = st.originRng.xyz;
    float3 rayDir = wfUnpackOct(st.dirPdfTpFlags.x);
    WfTp throughput = wfGetTp(st);
    float lastBsdfPdf = asfloat(st.dirPdfTpFlags.y);
    bool lastWasVolume = lastBsdfPdf < 0.0;  // M4: the ray left a volume scatter vertex (phase pdf)
    lastBsdfPdf = abs(lastBsdfPdf);
    bool lastWasFogInd = lastWasVolume && wfIsFogIndPdf(lastBsdfPdf);  // Wave 22: indirect light only (WF_FOG_IND_PDF)
    bool lastWasSpecular = (flags & 2u) != 0u;
    bool lastWasDelta = (flags & 0x1000u) != 0u;
    // Wave 25: a light / sun / dome hit is direct light (the MIS partner of the previous vertex's NEE) when at most one
    // Cycles bounce came before it (wfCyclesBounce: opacity passes are not bounces, thin-walled panes are)
    bool hitIsDirect = wfCyclesBounce(bounce, flags) <= 1u;

    // on along the line of a surface it passed (WF_SAME_LINE): that surface, and how far along it lies
    bool sameLine = (flags & WF_SAME_LINE) != 0u;
    WfHitRecord past = (WfHitRecord)0;
    if (sameLine) past = gWfHits[slot];
    float tFrom = past.t;
    flags &= ~WF_SAME_LINE;
    st.dirPdfTpFlags.w = flags;

    // Inline RayQuery (minimal payload — no vertex read until Shade!)
    RayDesc ray;
    ray.Origin = rayOrigin;
    ray.Direction = rayDir;
    ray.TMin = 1e-4;
    ray.TMax = 1e20;
    if (bounce == 0u) {  // Phase 1A: the camera's far clip plane, and the clipping region
        float tNear;
        ray.TMax = cameraClip(rayOrigin, rayDir, tNear);
        ray.TMin = max(ray.TMin, tNear);
        if (ray.TMax < ray.TMin) ray.TMax = ray.TMin;
    }
    // (from just before it, for what lies in the same place; a strand is round: past the side it was met on)
    if (sameLine) ray.TMin = max(ray.TMin, instIsCurves(gInstances[past.instIdx]) ? past.t + 1e-4 : asfloat(asuint(past.t) - 1u));
    // the first in order of see-through triangles that lie exactly as far as the hit (none: 0xFFFFFFFF)
    uint tieInst = 0xFFFFFFFFu, tiePrim = 0u;
    float2 tieBary = float2(0.0);

    uint rayMask = wfRayMask(st, bounce, flags);
#if WF_ALL_OPAQUE
    // wf_intersect_opaque: the host binds this kernel only when no instance can cut out (no alpha, no glass), so
    // the traversal never returns a candidate. FORCE_OPAQUE is part of the RayQuery type: one Proceed, no loop.
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, rayMask, ray);
    q.Proceed();
    float2 cvUh = float2(0.0, 0.5);
#else
    bool allOpaque = (gCam.aovFlags.x & 4u) != 0u;
    uint rflags = allOpaque ? RAY_FLAG_FORCE_OPAQUE : RAY_FLAG_NONE;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(gScene, rflags, rayMask, ray);
    float2 cvUh = float2(0.0, 0.5);
    bool clearHit = false;  // the last surface taken below may let the ray through
    while (q.Proceed()) {
        if (!allOpaque && q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint instIdx = q.CandidateInstanceID();
            uint primIdx = CANDIDATE_PRIM(q);
            if (sameLine && !wfAfter(instIdx, primIdx, q.CandidateTriangleRayT(), past)) continue;
            GpuInstance inst = gInstances[instIdx];
            if (instIsCurves(inst)) {
                // LUNA-NEXT rank 5: a hardware swept sphere of a non-opaque hair instance (no cut-out)
                q.CommitNonOpaqueTriangleHit();
                clearHit = false;
                continue;
            }
            bool clear;
            if (wfStands(inst, primIdx, q.CandidateTriangleBarycentrics(), clear)) {
                q.CommitNonOpaqueTriangleHit();
                clearHit = clear;
            }
        } else CV_PROCEDURAL(q, ray.TMax, cvUh)
    }
    // Of see-through triangles exactly as far, any one may have come first above: the first in order (wfAfter) is it, so
    // the ray, going on from it, meets the others. (Asked only where the ray may go through; a wall ends it.)
    if (clearHit && q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        uint firstInst = q.CommittedInstanceID();
        uint firstPrim = COMMITTED_PRIM(q);
        float comT = q.CommittedRayT();
        RayDesc there = ray;
        there.TMin = asfloat(asuint(comT) - 1u);
        there.TMax = asfloat(asuint(comT) + 1u);
        RayQuery<RAY_FLAG_NONE> tie;
        tie.TraceRayInline(gScene, RAY_FLAG_CULL_OPAQUE, rayMask, there);
        while (tie.Proceed()) {
            if (tie.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE || tie.CandidateTriangleRayT() != comT) continue;
            uint tInst = tie.CandidateInstanceID();
            uint tPrim = CANDIDATE_PRIM(tie);
            if (tInst > firstInst || (tInst == firstInst && tPrim >= firstPrim)) continue;
            if (sameLine && !wfAfter(tInst, tPrim, comT, past)) continue;
            GpuInstance inst = gInstances[tInst];
            bool clear;
            if (instIsCurves(inst) || !wfStands(inst, tPrim, tie.CandidateTriangleBarycentrics(), clear)) continue;
            firstInst = tieInst = tInst;
            firstPrim = tiePrim = tPrim;
            tieBary = tie.CandidateTriangleBarycentrics();
        }
    }
#endif

    // LUNA-NEXT rank 5: a curve segment (procedural AABB) is a hit too; its (u, h) ride in the barycentrics
    bool procHit = (q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT);
    bool gotHit = (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) || procHit;
    float tHit = gotHit ? q.CommittedRayT() : 1e20;
    // this step's piece of the line: what lies before a surface passed was gone through already
    float3 segFrom = rayOrigin + rayDir * tFrom;
    float segLen = max(tHit - tFrom, 0.0);

    uint numLights = gCam.sceneParams.x;
    uint firstLocal = gPush.p1;
    uint numLocal = (numLights > firstLocal) ? (numLights - firstLocal) : 0u;
    bool hasDome = gCam.domeColorIntensity.w > 0.0;
    bool useRestirDi = false;  // bounce-0 ReSTIR DI is not part of the streaming pool (M2)
    float clampIndirect = gCam.orthoParams.z;

#if WF_ENABLE_MEDIA
    // M4: 3D grid volumes (the megakernel fallback is retired): emission, then delta tracking; a scatter continues
    // the path from inside the medium with a Henyey-Greenstein direction
    uint numVol = uint(round(gCam.fogParams1.z));
    if (numVol > 0u && (gCam.sceneParams.z & 1u) == 0u) {
        wfIsectCold(slot, st, coldLoaded);
        uint vRng = asuint(st.originRng.w);
        float scatT, anisoG;
        float3 scatCol;
        uint volSet;
        WfTp volEmit;
        bool scattered = wfSampleGridVolumes(segFrom, rayDir, segLen, numVol, vRng, scatT, scatCol, anisoG, volSet, volEmit);
        if (any(volEmit > 0.0)) {
            float3 emC = wfSanitize(wfSpRgb(throughput * volEmit));
            if (bounce == 0u) {
                wfSetEmit(st, wfGetEmit(st) + emC);
            } else {
                wfAddInd(st, emC);
            }
#if WF_ENABLE_AOVS
            wfIsectVolumeAov(st, bounce, emC);
#endif
        }
        if (scattered) {
            float3 mPos = segFrom + rayDir * scatT;
            throughput *= wfSpR(scatCol);
            bool dlssV = (gCam.aovFlags.x & 16u) != 0u;
            if (bounce == 0u) {
                // the medium is the pixel's first "surface": guides as the megakernel (grey albedo by coverage)
                float cover = saturate(1.0 - evalMediaTransmittance(segFrom, rayDir, min(segLen, 120.0)));
                if (!dlssV) wfSetGuide(st, float3(0.5 * max(cover, 0.05)), -rayDir);
                if ((flags & 8u) == 0u && sampleIdx == 0u) {
                    gOutDepth[px] = computeWindowDepth(mPos);
                }
#if WF_ENABLE_AOVS
                if ((flags & 8u) == 0u && wfDeepOn()) {
                    wfSetDeepSlot(st, wfDeepClaim(st.slotPx.x, dot(mPos - gCam.camPosNear.xyz, gCam.camForwardFocus.xyz)));
                }
#endif
                flags |= 4u | 8u;  // hitPrimary, gotFirst
            }
            if (!any(scatCol > 0.0)) {
                // absorbed (Woodcock cap in extreme optical depth, or a black medium): the path ends here
                st.originRng.w = asfloat(vRng);
                st.dirPdfTpFlags.w = flags;
                wfExitPath(slot, st);
                return;
            }
            float clV = (bounce == 0u) ? gCam.orthoParams.w : clampIndirect;
            // Rank 10: the medium's guide cell (bin GUIDE_BIN_VOLUME) for the scatter direction and its NEE's MIS;
            // follow-up (c): times the phase lobe (guideLookupVolume), one query for the direction, weight and MIS
            GuideQuery vq = guideLookupVolume(mPos, rayDir, anisoG);
            float vBeta = guideVolumeBeta(vq, anisoG);
            uint vBin = wfGuideTraining() ? GUIDE_BIN_VOLUME : WF_SPX_NBIN_NONE;
            uint vMeta = ((bounce == 0u) ? WF_SM_BOUNCE0 : 0u) | (((sampleIdx & 1u) != 0u) ? WF_SM_ODD : 0u)
                | (wfB0Trans(st) ? WF_SM_B0_TRANS : 0u) | (((st.slotPx.y & WF_SPX_FILTER_NEG) != 0u) ? WF_SM_FILTER_NEG : 0u)
                | (vBin << WF_SM_NBIN_SHIFT) | wfMetaDeep(st);
            wfVolumeNee(st.slotPx.x, bounce, mPos, rayDir, anisoG, volSet, throughput, clV, firstLocal, numLocal, hasDome,
                        vMeta, wfB0Frac(st), vq, vBeta, vRng);
            // Wave 6: volume scatters have their own budget (maxVolumeBounces), not the surfaces' maxBounces alone:
            // past it the vertex keeps its NEE above and the path ends
            uint volB = wfVolBounces(st);
            if (volB >= wfMaxVolumeBounces()) {
                st.originRng.w = asfloat(vRng);
                st.dirPdfTpFlags.w = flags;
                wfSetTp(st, throughput);
                wfExitPath(slot, st);
                return;
            }
            wfSetVolBounces(st, volB + 1u);
            float phPdf, pMix;
            float3 nextDir = wfVolumeScatterDir(rayDir, anisoG, vq, vBeta, vRng, phPdf, pMix);
            if (vBeta > 0.0) throughput *= phPdf / pMix;
            // flags: not specular, not delta, no thin-sheet chain, no guide following; rough from here on
            flags = (flags & ~(2u | 0x1000u | 0x2000u | 0x4000u)) | 0x8000u;
            wfSetMneeCull(st, false);  // a medium scatter is no vertex of MNEE's glass chain
            wfSetNeeOne(st, false);    // Wave 23: nor a one-pick NEE vertex
            st.originRng = float4(mPos, asfloat(vRng));
            // lastBsdfPdf < 0 marks a volume vertex: the next step's light MIS takes |pdf| and the tree pdf unsplit
            st.dirPdfTpFlags = uint4(wfPackOct(nextDir), wfPackPdfBlur(-pMix, wfPathBlurAlpha(st), phPdf),
                                     packHalf2(throughput.rg), flags);
            wfSetTp(st, throughput);
            wfSetKind(st, WF_KIND_VOLUME);
            gWfHits[slot].instIdx = volSet;  // (what the next light hit asks its links of: wfLeftLitBy)
            wfSetSlotNormalBin(st, vBin);  // Rank 10: what the continuation reaches trains the medium's cell
            st.slotPx.z = packRayCone(propagateRayCone(unpackRayCone(st.slotPx.z), tFrom + scatT, 0.0));
            wfContinuePath(slot, st);
            return;
        }
        st.originRng.w = asfloat(vRng);
        wfStoreState(slot, st);
    }
#endif  // WF_ENABLE_MEDIA

    bool hitPrimary = (flags & 4u) != 0u;
    if (bounce > 0u && hitPrimary && numLocal > 0u && !(bounce == 1u && useRestirDi && !lastWasSpecular)) {
        float3 lightRad;
        float lightPdf;
        uint hitLightIdx;
        // M3 light linking: what this ray left must be lit by the light it reaches
        // a light hidden from glossy rays is no card in a sharp reflection (lights.slang LIGHTF_HIDE_GLOSSY)
        uint hideFlags = lastWasSpecular ? LIGHTF_HIDE_GLOSSY : 0u;
        if (intersectAnalyticLightsVis(rayOrigin, rayDir, tFrom, tHit, hideFlags, lightRad, lightPdf, hitLightIdx)
            && wfLeftLitBy(hitLightIdx, slot, lastWasVolume)) {
            wfIsectCold(slot, st, coldLoaded);
            // Wave 12 WF_MNEE_CULL: receiver -> >= 1 smooth-glass refraction (seenRough + bit 0x2000u) -> this light
            // is the path the receiver's MNEE already counted (it ends here, adding nothing).
            bool mneeCrossedHit = wfMneeCull(st) && ((flags & 0x8000u) != 0u) && ((flags & 0x2000u) != 0u);
            if (mneeCrossedHit && lightShadowLinkTag(hitLightIdx) == 0u) {
                wfExitPath(slot, st);
                return;
            }
            float fogTrL = 1.0;
#if WF_ENABLE_MEDIA
            // Wave 22: the world fog between this vertex and the light: its in-scatter (wfFogNeeOn) and its
            // Beer-Lambert loss, as the light's NEE shadow ray (WF_SHADOW_MEDIA) has it, so the MIS pair agrees
            if (gCam.fogParams0.w > 1e-6) {
                float dL = min(min(length(gLights[hitLightIdx].posType.xyz - segFrom), segLen), 200.0);
                wfFogSegmentNee(st, px, sampleIdx, bounce, lastWasSpecular, segFrom, rayDir, dL, throughput, firstLocal,
                                numLocal, hasDome, clampIndirect);
                fogTrL = exp(-evalFogOpticalDepth(segFrom, rayDir, dL));
            }
#endif
            // a fog scatter's continuation: this light was the fog NEE's (WF_FOG_IND_PDF)
            if (lastWasFogInd) {
                wfExitPath(slot, st);
                return;
            }
            bool b0Split = (bounce == 1u) && !lastWasVolume;
            uint maxSplit = wfBounce0MaxSplit(firstLocal);
            float pLocal = wfLightTreePdf(rayOrigin, hitLightIdx, numLocal, b0Split, maxSplit);
            float pSelect = b0Split ? pLocal : (pLocal * max(1.0 - wfSunPickProb(firstLocal, numLocal), 1e-6));
            pSelect *= wfNeeOneSel(st, lastWasVolume, false);  // Wave 23 WF_P2_NEE_ONE
            float mis = lastWasDelta ? 1.0 : powerHeuristic(lastBsdfPdf, lightPdf * pSelect);
            float3 contrib = wfSpRgb(throughput * wfSpLight(hitLightIdx, lightRad)) * (mis * fogTrL);
            // Cycles film_clamp_light: the channel sum against the limit (common.slang clampLightSum)
            float lClamp = hitIsDirect ? gCam.orthoParams.w : clampIndirect;
            contrib = clampLightSum(contrib, lClamp);
            wfAddInd(st, wfSanitize(contrib));
#if WF_ENABLE_AOVS
            wfAovAddLight(lightGroupOf(hitLightIdx), wfB0Trans(st), st.slotPx.x, wfSanitize(contrib) * wfFilterSign(st));
#endif
            if (!lastWasDelta) {
                wfGuideTrainHit(st, rayDir, length(gLights[hitLightIdx].posType.xyz - rayOrigin), lightRad, lastBsdfPdf);
            }
            wfExitPath(slot, st);
            return;
        }
    }

    bool dlssRr = (gCam.aovFlags.x & 16u) != 0u;
#if WF_ENABLE_MEDIA
    if (gCam.fogParams0.w > 1e-6) {
        wfIsectCold(slot, st, coldLoaded);
        float segT = min(segLen, 200.0);
        // 1. Single scattering of the lights along the segment (equiangular NEE, wfFogNeeOn)
        wfFogSegmentNee(st, px, sampleIdx, bounce, lastWasSpecular, segFrom, rayDir, segT, throughput, firstLocal,
                        numLocal, hasDome, clampIndirect);
        // 2. Wave 22 (stage god-rays FAULT-LOG #1): Cycles max_volume_bounces. While the path has volume bounces left
        //    it may scatter in the fog (free flight) and gather the light the fog receives from everything but the
        //    lights directly: lit surfaces (the bright floor pools), and the fog lit along the new ray (double
        //    scatter). Its direct light stays step 1's alone (WF_FOG_IND_PDF), so nothing is counted twice;
        //    volume_bounces 0 keeps single scattering and the analytic Beer-Lambert loss below, exactly as before.
        float3 fogAlb = max(gCam.fogParams0.rgb, float3(0.0));
        uint fogVolB = wfVolBounces(st);
        if (fogVolB < wfMaxVolumeBounces() && any(fogAlb > 0.0)) {
            uint vRng = asuint(st.originRng.w);
            float fT;
            if (wfFogFreeFlight(segFrom, rayDir, segT, vRng, fT)) {
                float3 mPos = segFrom + rayDir * fT;
                throughput *= wfSpR(fogAlb);
                if (bounce == 0u) {
                    // the fog is this sample's first vertex: the denoiser guide greys by coverage as a grid volume
                    // scatter's (above), but depth and the deep slot stay the surface behind the haze (an even world
                    // fog has no depth of its own; a miss keeps the cleared far depth)
                    float cover = saturate(1.0 - exp(-evalFogOpticalDepth(segFrom, rayDir, segT)));
                    if (!dlssRr) wfSetGuide(st, float3(0.5 * max(cover, 0.05)), -rayDir);
                    if (gotHit && (flags & 8u) == 0u && sampleIdx == 0u) {
                        gOutDepth[px] = computeWindowDepth(rayOrigin + rayDir * tHit);
                    }
#if WF_ENABLE_AOVS
                    if (gotHit && (flags & 8u) == 0u && wfDeepOn()) {
                        wfSetDeepSlot(st, wfDeepClaim(st.slotPx.x, dot(rayDir * tHit + rayOrigin - gCam.camPosNear.xyz, gCam.camForwardFocus.xyz)));
                    }
#endif
                    flags |= 4u | 8u;  // hitPrimary, gotFirst
                }
                wfSetVolBounces(st, fogVolB + 1u);
                float fogG = clamp(gCam.fogParams1.y, -0.92, 0.92);
                // Rank 10: guided by the medium's cell as a grid volume's scatter (its direct light stays the fog NEE's)
                GuideQuery fq = guideLookupVolume(mPos, rayDir, fogG);
                float fBeta = guideVolumeBeta(fq, fogG);
                float phPdf, pMix;
                float3 nextDir = wfVolumeScatterDir(rayDir, fogG, fq, fBeta, vRng, phPdf, pMix);
                if (fBeta > 0.0) throughput *= phPdf / pMix;
                // flags: not specular, not delta, no thin-sheet chain, no guide following; rough from here on
                flags = (flags & ~(2u | 0x1000u | 0x2000u | 0x4000u)) | 0x8000u;
                wfSetMneeCull(st, false);  // a fog scatter is no vertex of MNEE's glass chain
                st.originRng = float4(mPos, asfloat(vRng));
                // the indirect-only mark as the pdf (its blur from the real phase pdf, Cycles filter_glossy); Rank 10:
                // the mark is the real pdf x WF_FOG_PDF_SCALE, so the next vertex's NEE can train this fog vertex
                st.dirPdfTpFlags = uint4(wfPackOct(nextDir), wfPackPdfBlur(-pMix * WF_FOG_PDF_SCALE, wfPathBlurAlpha(st), phPdf),
                                         packHalf2(throughput.rg), flags);
                wfSetTp(st, throughput);
                wfSetKind(st, WF_KIND_VOLUME);
                gWfHits[slot].instIdx = 0u;  // (wfLeftLitBy: the fog's own set)
                wfSetSlotNormalBin(st, wfGuideTraining() ? GUIDE_BIN_VOLUME : WF_SPX_NBIN_NONE);
                st.slotPx.z = packRayCone(propagateRayCone(unpackRayCone(st.slotPx.z), tFrom + fT, 0.0));
                wfContinuePath(slot, st);
                return;
            }
            // passed the whole segment: P(pass) = T(segT), so the weight stays 1
            st.originRng.w = asfloat(vRng);
        } else {
            float trSeg = exp(-evalFogOpticalDepth(segFrom, rayDir, segT));
            throughput *= trSeg;
            wfSetTp(st, throughput);
        }
        wfStoreState(slot, st);
    }

#endif  // WF_ENABLE_MEDIA

    // OpenPBR 1.1 transmission_scatter: the solid dielectric the path travels inside (wfGetMedium) scatters as well as
    // absorbs (GpuMaterial.sigmaS, Henyey-Greenstein g in .w; material.cpp: mu_s = S / depth, mu_a = mu_t - mu_s
    // shifted >= 0). Homogeneous free flight with the channel average sBar: a scatter at tS < tHit weighs
    // sS exp(-sS tS) / (sBar exp(-sBar tS)) and the absorption exp(-sA tS) of the distance it went (the shade step's
    // Beer-Lambert covers only segments that reach a surface); passing weighs exp(-(sS - sBar) tHit). The scatter takes
    // no NEE (shadow rays from inside a solid end on its own wall): it continues like a delta bounce, so a light it
    // reaches counts whole. Past the volume bounce budget the scattering is plain extinction (no more vertices).
    {
        uint smed = wfGetMedium(st);
        if (smed != WF_MEDIUM_NONE && (gCam.sceneParams.z & 1u) == 0u) {
            float4 sScat = gMaterials[smed - 1u].sigmaS;
            float3 sS = max(sScat.rgb, float3(0.0));
            if (any(sS > 0.0)) {
                wfIsectCold(slot, st, coldLoaded);
                float segT = gotHit ? segLen : 1e20;
                uint sVolB = wfVolBounces(st);
                if (sVolB >= wfMaxVolumeBounces()) {
                    throughput *= wfSpTransmit(sS, min(segT, 1e6));
                    wfSetTp(st, throughput);
                    wfStoreState(slot, st);
                } else {
                    uint sRng = asuint(st.originRng.w);
                    float sBar = max((sS.r + sS.g + sS.b) * (1.0 / 3.0), 1e-8);
                    float tS = -log(max(1.0 - rand01(sRng), 1e-12)) / sBar;
                    if (tS < segT) {
                        float3 sA = max(gMaterials[smed - 1u].sigmaA.rgb, float3(0.0));
                        throughput *= wfSpR(sS * exp(-(sS - sBar) * tS) * (1.0 / sBar) * exp(-sA * (tFrom + tS)));  // a positive multiplier, at the path's wavelengths (absorbed since the vertex it left: a surface passed takes none, wfShadeOne)
                        float3 sPos = segFrom + rayDir * tS;
                        float sG = clamp(sScat.w, -0.95, 0.95);
                        float3 nextDir = sampleHG(rayDir, sG, rand02(sRng));
                        float phPdf = max(hgPhase(dot(rayDir, nextDir), sG), 1e-8);
                        wfSetVolBounces(st, sVolB + 1u);
                        // flags: delta (no NEE was taken here: a light reached next counts whole), not specular, no
                        // thin-sheet chain, no guide following; rough from here on
                        flags = (flags & ~(2u | 0x2000u | 0x4000u)) | 0x1000u | 0x8000u;
                        wfSetMneeCull(st, false);
                        wfSetNeeOne(st, false);
                        st.originRng = float4(sPos, asfloat(sRng));
                        st.dirPdfTpFlags = uint4(wfPackOct(nextDir), wfPackPdfBlur(phPdf, wfPathBlurAlpha(st), phPdf),
                                                 packHalf2(throughput.rg), flags);
                        wfSetTp(st, throughput);
                        wfSetKind(st, WF_KIND_VOLUME);
                        wfSetSlotNormalBin(st, WF_SPX_NBIN_NONE);
                        st.slotPx.z = packRayCone(propagateRayCone(unpackRayCone(st.slotPx.z), tFrom + tS, 0.0));
                        wfContinuePath(slot, st);
                        return;
                    }
                    throughput *= wfSpR(exp(-(sS - sBar) * min(segT, 1e6)));
                    st.originRng.w = asfloat(sRng);
                    wfSetTp(st, throughput);
                    wfStoreState(slot, st);
                }
            }
        }
    }

    // DLSS-RR specular hit distance: written by the pixel's sample 0 only (one writer per pixel in the pool)
    if (dlssRr && bounce == 1u && lastWasSpecular && sampleIdx == 0u) {
        float4 gm = gGbufMotion[px];
        float sh = gotHit ? min(tHit, 65504.0) : 65504.0;
        if (gotHit) {
            gm.w = (gm.w >= 65000.0) ? sh : lerp(gm.w, sh, 0.25);
            gGbufMotion[px] = gm;
        }
    }

    if (!gotHit) {
        wfIsectCold(slot, st, coldLoaded);
        if (hitPrimary && (st.slotPx.y & WF_SPX_FILM_GLASS) != 0u && (flags & 0x8000u) == 0u) {
            // seen through the glass there is nothing: no sun or dome, and the sample covers what the glass took
            // (csWfExit: gotFirst without hitPrimary)
            st.dirPdfTpFlags.w = flags & ~4u;
            wfExitPath(slot, st);
            return;
        }
        // Wave 14 (Cycles integrate_sun_lights): a BSDF ray that leaves the scene inside a sun's disc hits the sun,
        // MIS-weighted against the NEE that sampled it from the vertex the ray left: the bounce-0 vertex samples
        // one sun (wfPickSun), deeper vertices and volume scatters pick the suns with wfSunPickProb. Camera rays never
        // see the disc (as every analytic light here, lights.slang LIGHTF_HIDE_CAMERA). Skipped like Cycles: a
        // shadow-linked sun (its shadow rays alone carry it) and a path bounce 0's MNEE already counted (WF_MNEE_CULL).
        // Skipped unlike Cycles: a ray that came THROUGH shadow-casting glass whose shadow rays pass (thin / rough / partly
        // transmissive, common.slang shadowRayPassesInstanceGlass): Luna's NEE through it already carries that sun. One
        // mirrored off such glass is that vertex's own reflection, and counts beside its NEE as off any other surface.
        // Glass that casts no shadow (visibleShadow=False panes) counts both, the shadow ray and this path, as Cycles.
        // A ray from a volume scatter left no surface (its NEE, wfVolumeNee, ignores glass).
        uint prevInst = gWfHits[slot].instIdx;  // the surface this ray left (the hit record is still its own)
        bool mneeCrossedSun = wfMneeCull(st) && ((flags & 0x8000u) != 0u) && ((flags & 0x2000u) != 0u);
        if (bounce > 0u && hitPrimary && firstLocal > 0u && !lastWasFogInd
            && (lastWasVolume || (st.dirPdfTpFlags.z & WF_KIND_VOLUME) != WF_KIND_TRANSMISSION || !shadowRayPassesInstanceGlass(prevInst))) {
            uint sunHide = lastWasSpecular ? LIGHTF_HIDE_GLOSSY : 0u;
            bool sunB0 = (bounce == 1u) && !lastWasVolume;
            float sunSel = (sunB0 ? 1.0 : max(wfSunPickProb(firstLocal, numLocal), 1e-6)) / wfSunPowerSum(firstLocal)
                * wfNeeOneSel(st, lastWasVolume, false);  // Wave 23 WF_P2_NEE_ONE
            for (uint di = 0u; di < firstLocal; ++di) {
                float3 sunRad;
                float sunPdf;
                if (!evalDistantLightHit(di, rayDir, sunHide, sunRad, sunPdf)) continue;
                if (!wfLeftLitBy(di, slot, lastWasVolume) || (mneeCrossedSun && lightShadowLinkTag(di) == 0u)) continue;
                float mis = lastWasDelta ? 1.0 : powerHeuristic(lastBsdfPdf, sunPdf * (sunSel * wfSunPower(di)));
                float3 contrib = wfSpRgb(throughput * wfSpLight(di, sunRad)) * mis;
                float sClamp = hitIsDirect ? gCam.orthoParams.w : clampIndirect;
                contrib = clampLightSum(contrib, sClamp);
                wfAddInd(st, wfSanitize(contrib));
#if WF_ENABLE_AOVS
                wfAovAddLight(lightGroupOf(di), wfB0Trans(st), st.slotPx.x, wfSanitize(contrib) * wfFilterSign(st));
#endif
                if (!lastWasDelta) wfGuideTrainHit(st, rayDir, GUIDE_FAR, sunRad, lastBsdfPdf);
            }
        }
        if (bounce == 0u) {
            bool transparentBg = (gCam.aovFlags.x & 2u) != 0u;
            bool domeVisible = (gCam.domeParams.y > 0.5) && !transparentBg;
            if (domeVisible) {
                wfSetEmit(st, wfSanitize(wfSpRgb(throughput * wfSpE(seenSky(rayDir)))));
            }
#if WF_ENABLE_AOVS
            {
                // "background": the dome the camera sees (also behind a transparent film); its light group
                float3 bgC = wfSanitize(wfSpRgb(throughput * wfSpE(seenSky(rayDir)))) * wfFilterSign(st);
                wfAovAddColor(WF_AOV_BG, st.slotPx.x, bgC);
                if (domeVisible) wfAovAddLight(gCam.aovSlots5.y, false, st.slotPx.x, bgC);
            }
#endif
            if (dlssRr && sampleIdx == 0u) {
                // Exact sky camera-rotation motion vector + DLSS-RR sky defaults (Sec 3.4)
                float3 skyP = gCam.camPosNear.xyz + rayDir * 1e4;
                float4 currClip = mul(gCam.viewProj, float4(skyP, 1.0));
                float4 prevClip = mul(gCam.prevViewProj, float4(skyP, 1.0));
                float2 currUv = (currClip.xy / max(abs(currClip.w), 1e-6)) * 0.5 + 0.5;
                float2 prevUv = (prevClip.xy / max(abs(prevClip.w), 1e-6)) * 0.5 + 0.5;
                float2 mv = (prevUv - currUv) * float2(gCam.frameParams.x, gCam.frameParams.y);
                gGbufMotion[px] = float4(mv.x, mv.y, 1e6, 65504.0);
                gDiffuseHist[px] = float4(0.5, 0.5, 0.5, 0.0);
                gSvgfScratchA[px] = float4(0.0, 0.0, 0.0, 0.0);
                gSpecularHist[px] = float4(0.0, 0.0, 0.0, 0.0);
            }
        } else if (hasDome && !lastWasFogInd
                   && !(wfMneeCull(st) && ((flags & 0x8000u) != 0u) && ((flags & 0x2000u) != 0u) && ((flags & 0x4000u) != 0u))) {
            // (a fog scatter's continuation adds no sun / dome: the fog NEE sampled them, WF_FOG_IND_PDF)
            // (a rough receiver behind smooth glass already sampled Fresnel-transmitted dome NEE: WF_SM_NESTED_DOME)
            float3 domeRad = evalDome(rayDir);
            if (!dlssRr && bounce == 1u && ((flags & 0x8000u) == 0u) && ((flags & 0x2000u) != 0u)) {
                wfSetGuide(st, domeRad, -rayDir);
            }
            // M3 portals: NEE at bounces 0..1 samples the dome through its portals (mixture pdf)
            float dPdf = (bounce <= 2u) ? domePortalMixPdf(rayOrigin, rayDir) : domePdf(rayDir);
            dPdf *= wfNeeOneSel(st, lastWasVolume, true);  // Wave 23 WF_P2_NEE_ONE
            float mis = lastWasDelta ? 1.0 : powerHeuristic(lastBsdfPdf, dPdf);
            float3 contrib = wfSpRgb(throughput * wfSpE(domeRad)) * mis;
            float dClamp = hitIsDirect ? gCam.orthoParams.w : clampIndirect;
            if (bounce > 0u && dClamp > 0.0) contrib = clampLightSum(contrib, dClamp);
            wfAddInd(st, wfSanitize(contrib));
#if WF_ENABLE_AOVS
            wfAovAddLight(gCam.aovSlots5.y, wfB0Trans(st), st.slotPx.x, wfSanitize(contrib) * wfFilterSign(st));
#endif
            if (!lastWasDelta) wfGuideTrainHit(st, rayDir, GUIDE_FAR, domeRad, lastBsdfPdf);
        }
        wfExitPath(slot, st);
        return;
    }

    uint instIdx = q.CommittedInstanceID();
    uint primIdx = COMMITTED_PRIM(q);
    if (tieInst != 0xFFFFFFFFu) {
        instIdx = tieInst;
        primIdx = tiePrim;
    }
    if (procHit) primIdx = cvHitSegment(instIdx, primIdx, cvUh);
    float2 bary = procHit ? cvUh
        : (instIsCurves(gInstances[instIdx]) ? cvHitParams(instIdx, primIdx, rayOrigin, rayDir, tHit)
                                             : tieInst != 0xFFFFFFFFu ? tieBary : q.CommittedTriangleBarycentrics());
    // Shade-queue routing bits the host packs per instance into normalRow2.w (bit0 = SVM surface graph,
    // bit1 = SVM bump graph, bit2 = subsurface): no 200-byte GpuMaterial fetch per hit.
    uint route = instanceShadeRoute(gInstances[instIdx]);

    WfHitRecord hr;
    hr.instIdx = instIdx;
    hr.primIdx = primIdx;
    hr.baryPacked = wfPackBary(bary);
    hr.t = tHit;
    gWfHits[slot] = hr;

    // Route SSS materials to svmQ (the only kernels built with WF_ENABLE_SSS) so simpleQ stays RayQuery-free.
    // Wave 20: every hit up to WF_SSS_MAX_BOUNCE walks, diffuse GI hits included. Before, only camera hits and
    // bounce-1 specular hits did; a diffuse GI ray from a shadowed table that met a thin backlit SSS wall (alabaster
    // bowl, leaf, ear, grape) was shaded as opaque diffuse in simpleQ, so the sunlight that crosses the wall into the
    // shadow was lost (polyhaven_organic_sss: bowl shadow 0.65x Cycles, SSS on/off gain 0.98 vs Cycles' 1.45).
    // Cycles walks at every bounce; the budget covers the two-wall crossing (GI hit on the near wall, walk, its
    // continuation hits the far wall from inside, walk, NEE to the sun) plus one more. The walk's own Russian
    // roulette (from step 8) keeps secondary walks short.
    // M3 rostrum:rt:full_indirect_detail (scene setting or the material's flag): SSS and the full SVM graph at
    // every bounce
    const uint WF_SSS_MAX_BOUNCE = 3u;
    bool fullDetail = ((route & 7u) != 0u)
        && (((gCam.sceneParams.z & 32u) != 0u) || ((gMaterials[gInstances[instIdx].materialIndex].texIds2.z & 1u) != 0u));
    bool hitSss = ((route & 4u) != 0u) && ((bounce <= WF_SSS_MAX_BOUNCE) || fullDetail);
    bool useSvm = hitSss || ((bounce == 0u)
        ? ((route & 3u) != 0u)
        : (((bounce <= 6u && lastWasSpecular) || fullDetail) && ((route & 1u) != 0u)));
    // a surface mixed of several is one of them by its program alone (pickLayer), and one whose glow its program makes
    // gives off what that says and nothing else (a dark lamp lights nothing), at every bounce
    if (!useSvm && (route & 1u) != 0u) {
        GpuMaterial own = gMaterials[gInstances[instIdx].materialIndex];
        useSvm = (own.texIds1.z & 0xFE00u) != 0u || (own.texIds2.z & MAT2_GLOWS_BY_PROGRAM) != 0u;
    }
    // only when the host dispatches the SVM shade kernel this step (it always does when SVM / SSS exist)
    useSvm = useSvm && ((gPush.p2 & WF_P2_SVM_ON) != 0u);
    uint P = gPush.poolSize;
    // Wave 23 (WF_P2_EXT_SPLIT): a hit the core kernel cannot shade exactly goes to the extended queue
    bool useExt = !useSvm && ((gPush.p2 & WF_P2_EXT_SPLIT) != 0u)
        && (((route & 8u) != 0u) || ((gInstances[instIdx].objectId & 0x80000000u) != 0u));
    // Wave 23 (WF_P2_SVM_SPLIT): an SVM hit that needs hair goes to the hair SVM queue
    bool svmHair = useSvm && ((gPush.p2 & WF_P2_SVM_SPLIT) != 0u)
        && (((gInstances[instIdx].objectId & 0x80000000u) != 0u)
            || ((gMaterials[gInstances[instIdx].materialIndex].texIds1.z & (8u | 0xFE00u)) != 0u));  // or a mix of surfaces
    if (svmHair) {
        uint q = wfAtomicAlloc(WFC_SVM_HAIR);
        gWfQueues[4u * P - 1u - q] = slot;
    } else if (useSvm) {
        uint q = wfAtomicAlloc(WFC_SVM);
        gWfQueues[3u * P + q] = slot;
    } else if (useExt) {
        uint q = wfAtomicAlloc(WFC_EXT);
        gWfQueues[3u * P - 1u - q] = slot;
    } else {
        uint q = wfAtomicAlloc(WFC_SIMPLE);
        gWfQueues[2u * P + q] = slot;
    }
}

// One shade queue's launch args for `n` hits (`on`: the queue is shaded this render): a SER queue's raygen launch is
// n threads wide, a compute queue's dispatch ceil(n / 64) groups. Returns the threads its epilogue counts (a compute
// group counts 64, `wfLastUnits`).
uint wfShadeLaunch(uint argsIdx, uint n, bool on, uint serBit) {
    uint c = on ? n : 0u;
    if ((gPush.p2 & serBit) != 0u) {
        wfWriteArgs(argsIdx, c);
        return c;
    }
    uint g = (c + 63u) >> 6u;
    wfWriteArgs(argsIdx, g);
    return g * 64u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csWfIntersect(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    wfIntersectOne(tid.x);
    if (wfLastGroup(gtid.x, WFC_DONE_ISECT, gWfCounters[WFC_ARGS_ISECT])) {
        wfSetCounter(WFC_RAYQ0 + (gPush.p2 & 1u), 0u);  // consumed
        uint sc = wfReadCounter(WFC_SIMPLE);
        uint vc = wfReadCounter(WFC_SVM);
        uint ec = wfReadCounter(WFC_EXT);
        uint hc = wfReadCounter(WFC_SVM_HAIR);
        // each queue's launch (>= 1 thread / group on the simple queue: the shade epilogue always runs): a compute
        // dispatch's workgroups, or a SER raygen launch's threads (WF_P2_SER_*); the epilogue counts threads
        uint us = wfShadeLaunch(WFC_ARGS_SIMPLE, max(sc, 1u), true, WF_P2_SER_SIMPLE);
        uint uv = wfShadeLaunch(WFC_ARGS_SVM, vc, (gPush.p2 & WF_P2_SVM_ON) != 0u, WF_P2_SER_SVM);
        uint ue = wfShadeLaunch(WFC_ARGS_EXT, ec, (gPush.p2 & WF_P2_EXT_SPLIT) != 0u, WF_P2_SER_EXT);
        uint uh = wfShadeLaunch(WFC_ARGS_SVM_HAIR, hc, (gPush.p2 & WF_P2_SVM_SPLIT) != 0u, WF_P2_SER_HAIR);
        wfSetCounter(WFC_SHADE_GROUPS, us + uv + ue + uh);
    }
}
#endif

// =====================================================================
// SHARED HELPERS FOR STAGE 3 (SHADE)
// =====================================================================
#if (WF_STAGE == 3)
float wfFastLocalLightMaxRadius(GpuLight gl) {
    uint lt = asuint(gl.posType.w);
    if (lt == LIGHT_RECT) return 0.6 * (gl.tangentWidth.w + gl.bitangentHeight.w);
    if (lt == LIGHT_EMISSIVE_MESH) return 0.5 * length(gl.bitangentHeight.xyz - gl.tangentWidth.xyz);
    if (lt == LIGHT_TRIANGLE) return max(length(gl.tangentWidth.xyz), length(gl.bitangentHeight.xyz));
    return gl.tangentWidth.w;
}

bool wfFastRejectLocalLight(GpuLight gl, float3 pos, float3 geomN) {
    float3 toL = gl.posType.xyz - pos;
    float maxR = wfFastLocalLightMaxRadius(gl);
    return dot(geomN, toL) <= (-maxR - 1e-4);
}

float wfScoreLocalLight(GpuLight gl, float3 pos, float3 geomN, float3 shadeN) {
    if (wfFastRejectLocalLight(gl, pos, geomN)) return 0.0;
    float3 toL = gl.posType.xyz - pos;
    float d2 = max(dot(toL, toL), 0.15);
    float3 dirApprox = toL * rsqrt(d2);
    uint lt = asuint(gl.posType.w);
    if ((lt == LIGHT_RECT || lt == LIGHT_DISK) && dot(gl.dirIntensity.xyz, -dirApprox) <= -0.15) return 0.0;
    float coneW = 1.0;
    if (lt == LIGHT_SPOT) {
        float cd = dot(normalize(gl.dirIntensity.xyz), -dirApprox);
        if (cd < gl.bitangentHeight.w) coneW = 0.05;
    }
    uint lflags = uint(gl.extra.z + 0.5);
    float area = max(gl.colorArea.w, 1e-4);
    float pwr = max(luma(gl.colorArea.rgb) * gl.dirIntensity.w *
                        (((lflags & 1u) != 0u) ? 1.0 : area), 1e-4);
    float NoL_approx = max(dot(shadeN, dirApprox), 0.06);
    return pwr * coneW * NoL_approx / d2;
}

bool wfPickLocalLight(
    float3 pos,
    float3 geomN,
    float3 shadeN,
    uint firstLocal,
    uint numLocal,
    float uTree,
    out uint outLi,
    out float outPSelect,
    out float outLocalW
) {
    outLi = firstLocal;
    outPSelect = 0.0;
    outLocalW = 0.0;
    if (numLocal == 0u) return false;

    if (gLightGrid[0] == 2u && gLightGrid[2] > 0u) {
        uint root = gLightGrid[1];
        outLocalW = wfLightTreeImportance(pos, root);
        return wfPickFromSubtree(pos, root, uTree, outLi, outPSelect);
    }

    // Uniform fallback if tree buffer not initialized
    outLi = firstLocal + min(uint(clamp(uTree, 0.0, 0.99999994) * float(numLocal)), numLocal - 1u);
    outPSelect = 1.0 / float(numLocal);
    outLocalW = 1.0;
    return true;
}

#endif

#if (WF_STAGE == 2) || (WF_STAGE == 3)
// One fused shadow queue for every light and bounce (+ the MNEE queue for bounce-0 analytic rays when caustic glass
// exists). radDiff / radSpec: the unoccluded contribution's diffuse / specular parts; radSp: the whole
// of it at the path's wavelengths (Luna (e): a spectral kernel's side record; the RGB kernels ignore it). A full queue
// (never expected: the host sizes it for the most rays one path emits in one step) drops the ray.
void wfEnqueueShadow(
    bool toMnee,
    uint fullPx,
    float3 shadowOrig,
    float tMax,
    float3 dir,
    uint glassBits,          // asuint(glass rng in [0, 1)), the pending training sample index (WF_SM_GUIDE_PROP), or a
                             // linked ray's asuint(MIS weight): its radiance comes without it (csWfShadow)
    float3 radDiff,
    float3 radSpec,
    WfTp radSp,
    uint shadowMeta,
    uint linkTag,
    uint lgIdx
) {
    WfShadowRay sr;
    sr.originTmax = float4(shadowOrig, tMax);
    sr.dirRngPxMeta = uint4(wfPackOct(dir), glassBits, fullPx, shadowMeta);
    sr.radAB = wfPackRadAB(radDiff, radSpec);
    // M3 shadow linking (lightShadowLinkTag, bits 0..19) | the light's group << 20
    sr.radAB.w = (linkTag & WF_SR_LINK_MASK) | (min(lgIdx, 0xFFFu) << 20u);
    uint sl = wfAtomicAlloc2(WFC_SHADOW, WFC_SHADOW_M, toMnee);
    uint cap = toMnee ? gPush.shadowCapM : gPush.shadowCapU;
    if (sl >= cap) return;
    gWfShadows[(toMnee ? gPush.shadowCapU : 0u) + sl] = sr;
#if WF_SPECTRAL
    gWfShadowSpec[(toMnee ? gPush.shadowCapU : 0u) + sl] = uint4(packHalf2(radSp.xy), packHalf2(radSp.zw), asuint(gSpecU), 0u);
#endif
}
#endif

#if (WF_STAGE == 3)

// Wave 15 (polyhaven_optics_portrait FAULT #1: a flat #d8d0c0 Chiang brush knot at 0.314 x Cycles): Luna's grooms are
// closed 3-sided prism tubes (hydra mesh.cpp: 6 triangles per curve segment, radial vertex normals, vertex tangent =
// the segment direction). Chiang 2016's lobes already carry light through the WHOLE fibre (TT enters and leaves it),
// so every ray that leaves a hair hit into its own fibre (NEE toward a light behind the strand, a TT / TRT bounce)
// started inside the prism and hit the fibre's own back faces: every light behind a strand was shadowed by the strand
// itself and every TT bounce scattered a second time off the same fibre. Light-coloured hair, whose look is TT and
// multiple scattering through the groom, lost most of its light. Cycles intersects a curve once (its ray self-skip);
// here such a ray starts just past the fibre: the far side of its circumscribed cylinder (radius = the prism's
// circumradius r, so past every prism face).
static bool gWfHairFiber = false;
static float3 gWfHairAxisP = float3(0.0, 0.0, 0.0);  // a point on the fibre axis (world)
static float3 gWfHairAxisT = float3(1.0, 0.0, 0.0);  // unit axis direction (world)
static float3 gWfHairNOut = float3(0.0, 0.0, 1.0);   // outward normal of the hit face (away from the axis)
static float gWfHairR = 0.0;                         // prism circumradius (world units)

// The fibre around a hair hit: its axis, radius and the outward normal there. A curve hit's come from its own segment
// (primIdx counts segments there, not triangles); a flat ribbon has no far side. A prism hit's come from the face;
// gWfHairFiber stays false for anything that is not a usable one (no tangent, degenerate edges).
void wfHairFiberSetup(HitSurface hit) {
    uint instIdx = hit.instanceIdx;
    uint primIdx = hit.primIdx;
    gWfHairFiber = false;
    GpuInstance inst = gInstances[instIdx];
    if (instIsCurves(inst)) {
        GpuCurveSegment s = cvLoad(gCvSegments, instCurveBase(inst), primIdx);
        if ((s.flags & CV_FLAG_SHAPE_MASK) == CV_SHAPE_RIBBON) return;
        float4 P;
        float3 Tobj;
        cvSegmentAt(s, saturate(hit.bary.x), P, Tobj);
        float3 axisP = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, P.xyz);
        float rc = length(hit.pos - axisP);
        if (!(rc > 1e-12)) return;
        gWfHairAxisP = axisP;
        gWfHairAxisT = hit.tangent;
        gWfHairNOut = hit.geomNormal;
        gWfHairR = rc;
        gWfHairFiber = true;
        return;
    }
    uint i0 = gIndices[inst.indexOffset + primIdx * 3u + 0u];
    uint i1 = gIndices[inst.indexOffset + primIdx * 3u + 1u];
    uint i2 = gIndices[inst.indexOffset + primIdx * 3u + 2u];
    GpuVertex v0 = gVertices[inst.vertexOffset + i0];
    GpuVertex v1 = gVertices[inst.vertexOffset + i1];
    GpuVertex v2 = gVertices[inst.vertexOffset + i2];
    float3 p0 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v0.pos);
    float3 p1 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v1.pos);
    float3 p2 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v2.pos);
    float3 T = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2,
                               unpackVertexTangent(v0.tangentOctSign).xyz + unpackVertexTangent(v1.tangentOctSign).xyz
                                   + unpackVertexTangent(v2.tangentOctSign).xyz);
    float tl = length(T);
    if (!(tl > 1e-12)) return;
    T /= tl;
    // the face's across edge: the triangle edge most perpendicular to the axis (two corners at one end of the
    // segment, r * sqrt(3) apart on an equilateral prism)
    float3 ea = p1 - p0;
    float3 eb = p2 - p1;
    float3 ec = p0 - p2;
    float la = length(ea);
    float lb = length(eb);
    float lc = length(ec);
    float ca = (la > 1e-12) ? abs(dot(ea, T)) / la : 2.0;
    float cb = (lb > 1e-12) ? abs(dot(eb, T)) / lb : 2.0;
    float cc = (lc > 1e-12) ? abs(dot(ec, T)) / lc : 2.0;
    float3 mid;
    float across;
    if (ca <= cb && ca <= cc) {
        mid = 0.5 * (p0 + p1);
        across = la;
    } else if (cb <= cc) {
        mid = 0.5 * (p1 + p2);
        across = lb;
    } else {
        mid = 0.5 * (p2 + p0);
        across = lc;
    }
    if (!(across > 1e-12) || min(ca, min(cb, cc)) > 0.5) return;
    float r = across * 0.57735026919;  // circumradius = across / sqrt(3)
    float3 n = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2,
                               unpackVertexNormal(v0.normalOct) + unpackVertexNormal(v1.normalOct)
                                   + unpackVertexNormal(v2.normalOct));
    // the face's own plane normal, turned outward by the radial vertex normals (their average leans toward the
    // corner the triangle has twice, so it is not the face normal)
    float3 g = cross(p1 - p0, p2 - p0);
    g -= T * dot(g, T);
    float gl = length(g);
    if (!(gl > 1e-20)) return;
    n = (dot(g, n) < 0.0) ? (-g / gl) : (g / gl);
    // the face lies at the inradius r / 2 from the axis; the across edge's midpoint is on the face's centre line
    gWfHairAxisP = mid - n * (0.5 * r);
    gWfHairAxisT = T;
    gWfHairNOut = n;
    gWfHairR = r;
    gWfHairFiber = true;
}

#if RT_ENABLE_EXT_BSDF && RT_ENABLE_HAIR
// Wave 21 (polyhaven_fur_creature: the owl's front-lit cream face 0.65-0.75x Cycles, its back-lit rim ~1.3x): the
// normal of the ROUND fibre at this hit, for Chiang's offset h. Cycles shades a thick curve with h = the ray's signed
// offset from the axis over the radius (sd->v), uniform across the strand's silhouette. Here the hit is on a flat
// prism face whose interpolated radial vertex normals point from the axis to the hit point, so h = n . y read from
// them was (q . y) / |q|, and |q| falls to the inradius r / 2 at a face's centre: h piled up at the edges (|h| > 0.8 on
// 45 % of hits, not 20 %), where Fresnel R is strong and TT / TRT paths are short. Over a pixel that scattered 1.5-1.9x
// too much light sideways and forward (rim, side light) and less back to a front light. The ray's offset is the hit's
// distance from the axis along the frame's y (every point of the ray shares it); over the prism's silhouette
// half-width along y it is Cycles' uniform h, and the round normal h y + sqrt(1 - h^2) z carries it into
// hairChiangParamsOf (hairOffsetH).
// A curve hit carries that h itself (reconstructCurveHit's bary.y), a flat ribbon's too.
float3 wfHairRoundNormal(HitSurface hit, float3 wo, float3 nFallback) {
    if (instIsCurves(gInstances[hit.instanceIdx])) {
        HairFrame cf = hairFrame(hit.tangent, wo);
        float ch = clamp(hit.bary.y, -1.0, 1.0);
        return normalize(ch * cf.y + sqrt(max(1.0 - ch * ch, 0.0)) * cf.z);
    }
    float3 p = hit.pos;
    if (!gWfHairFiber) return nFallback;
    float3 T = gWfHairAxisT;
    HairFrame f = hairFrame(T, wo);
    float3 q = p - gWfHairAxisP;
    q -= T * dot(q, T);
    // corners at the circumradius r: the hit face's two at +-60 deg about its outward normal n, the third at -n
    float3 n = gWfHairNOut;
    float3 m = cross(T, n);
    float a = dot(n, f.y);
    float b = dot(m, f.y);
    float hw = gWfHairR * max(abs(a), max(abs(0.5 * a + 0.8660254 * b), abs(0.5 * a - 0.8660254 * b)));
    if (!(hw > 1e-12)) return nFallback;
    float h = clamp(dot(q, f.y) / hw, -1.0, 1.0);
    return normalize(h * f.y + sqrt(max(1.0 - h * h, 0.0)) * f.z);
}
#endif

// Distance along w (unit, world) from p (on the hit face) to where the ray leaves the fibre set up by
// wfHairFiberSetup: the far root of the ray against the circumscribed cylinder. 0 when w leaves the face outward (no
// fibre ahead) or no fibre is set. A ray almost along the axis is capped at 20 r (the chord's 1/|sin| blow-up).
float wfHairExitT(float3 p, float3 w) {
    if (!gWfHairFiber || dot(w, gWfHairNOut) >= 0.0) return 0.0;
    float3 T = gWfHairAxisT;
    float3 q = p - gWfHairAxisP;
    q -= T * dot(q, T);
    float3 d = w - T * dot(w, T);
    float a = max(dot(d, d), 0.0025);
    float b = dot(q, d);
    float c = dot(q, q) - gWfHairR * gWfHairR;
    float t = (-b + sqrt(max(b * b - a * c, 0.0))) / a;
    return clamp(t, 0.0, 20.0 * gWfHairR);
}

// Wave 6 multi-bounce guiding: the previous guided-eligible vertex k of the ray that reached this vertex k+1
// (bin 7 = none). Its NEE is recorded as pending training samples at k (wfGuideReservePending).
struct WfGuideProp {
    float3 pos;     // vertex k (the ray's origin)
    float3 dir;     // k -> k+1
    float dist;     // |k+1 - k|
    float pdf;      // the bounce pdf the ray was sampled with at k
    uint bin;       // k's guiding normal bin (WF_SPX_NBIN_NONE: no propagation)
};

WfGuideProp wfGuidePropNone() {
    WfGuideProp g;
    g.pos = float3(0.0);
    g.dir = float3(0.0, 0.0, 1.0);
    g.dist = GUIDE_FAR;
    g.pdf = 0.0;
    g.bin = WF_SPX_NBIN_NONE;
    return g;
}

// Appends a training sample at vertex k carrying luma `lo` NEGATED (guideRecord drops luma <= 0): csWfShadow flips it
// positive if unoccluded, or pushes the slot to gGuideSampleCount[2] for reuse if shadowed/zero. 0xFFFFFFFF: full.
uint wfGuideReservePending(WfGuideProp gp, float lo) {
    if (gp.bin > GUIDE_BIN_VOLUME || !(lo > 0.0) || isinf(lo) || !(gp.pdf > 0.0) || isinf(gp.pdf)) return 0xFFFFFFFFu;
    if ((gGuide.table.w & (GUIDE_FLAG_ENABLED | GUIDE_FLAG_TRAIN)) != (GUIDE_FLAG_ENABLED | GUIDE_FLAG_TRAIN)) return 0xFFFFFFFFu;
    uint i = guideAllocSampleSlot(true);
    if (i == 0xFFFFFFFFu) return 0xFFFFFFFFu;
    gGuideSamples[i] = guidePackTrainSampleBin(gp.pos, gp.bin, gp.dir, min(gp.dist, GUIDE_FAR), -lo, gp.pdf);
    return i;
}

// Wave 12: the bounce-0 analytic NEE of this render goes through the MNEE queue and csWfShadow can run MNEE on it:
// the queue exists (WF_P2_MNEE_Q: caustics on, caustic glass, analytic lights), shadow rays are traced
// (aovFlags bit0), not opaque-fast (bit2: no MNEE), caustics not off for the shot (bit7: smooth glass then casts the
// transparent shadow and never reports hitKind 2).
bool wfMneeReceiverActive() {
    return ((gPush.p2 & WF_P2_MNEE_Q) != 0u) && ((gCam.aovFlags.x & (1u | 4u | 128u)) == 1u);
}

// Wave 12: the glass MNEE's chain walks and solves through: smooth solid caustic glass as shadowCandidateTransmit
// sees it (the material constants, not the filter_glossy-widened roughness of this vertex) on an instance shadow rays
// see (ray mask 0x02 = GpuInstance.normalRow0.w), dielectric as caustics_vcm.slang cvIsSmoothDielectric (metallic <= 0.5).
bool wfIsMneeCausticGlass(uint instIdx) {
    GpuInstance inst = gInstances[instIdx];
    if (inst.normalRow0.w <= 0.5) return false;
    GpuMaterial gm = gMaterials[inst.materialIndex];
    return (saturate(gm.coatParams.w) >= 0.95) && ((gm.texIds1.z & 0x40u) == 0u)
        && (gm.roughMetalIorSpec.x < LUNA_SPEC_ROUGH_MAX) && (gm.roughMetalIorSpec.y <= 0.5)
        && (gm.baseColorAlpha.a >= 0.999) && (gm.texIds1.y == TEX_NONE);
}

void wfEmitNeeShadow(
    uint2 px,
    uint qmcSample,
    uint fullPx,
    uint bounce,
    float3 hitPos,
    float3 geomNormal,
    float3 wo,
    EvalMaterial mat,
    BsdfViewData bview,
    uint shadowMeta,
    uint instIdx,
    uint firstLocal,
    uint numLocal,
    bool hasDome,
    bool useRestirDi,
    WfTp throughput,
    float cl,
    bool isShadowCatcher,
    GuideQuery gq,
    float gBeta,
    uint trainBin,
    WfGuideProp gp,
    bool mneeCullNee,        // Wave 12: a glass vertex of an MNEE receiver's refraction chain (WF_MNEE_CULL)
    bool isMneeReceiver,     // First rough surface seen through 0..4 smooth specular/glass bounces (!seenRough)
    bool noBsdfRay,          // Wave 12: no BSDF ray will leave this vertex (bounce / diffuse / glossy limit): NEE MIS = 1
    bool neeOne,             // Wave 23: one NEE pick among the analytic lights and the dome (WF_P2_NEE_ONE)
    inout uint rng,
    inout WfPathState st
) {
    if (mat.transmission >= 0.95 && mat.roughness < 0.08) return;
    float3 shadowOrig = offsetRay(hitPos, geomNormal);
    uint dimBase = 2u + bounce * 16u;
#if WF_ENABLE_AOVS
    bool scProbe = (bounce == 0u) && isShadowCatcher;
#endif

    // Collect up to 5 selected light entries (0xFFFFFFFFu = dome), then run ONE unified sample/BSDF/enqueue loop.
    // Eliminates 6x Slang inlining of evalBsdf + evalTransmissionBsdfV + sampleAnalyticLight!
    uint selLi[5];
    float selP[5];
    float2 selU[5];
    uint nSel = 0u;
    bool mneeQ = (gPush.p2 & WF_P2_MNEE_Q) != 0u;
    float3 b0Frac = wfB0Frac(st);
    // Wave 23 WF_P2_NEE_ONE: the dome (WF_NEE_ONE_P_DOME) or the analytic pick, one shadow ray; the chosen one's pdf
    // carries the choice's probability (the BSDF-hit MIS side multiplies by the same, wfNeeOneSel)
    bool oneDome = false;
    float oneAnalyticP = 1.0;
    if (neeOne) {
        oneDome = sobolBurley1D(qmcSample, qmcDimSeed(px, dimBase + 3u, 0x0E1Bu)) < WF_NEE_ONE_P_DOME;
        oneAnalyticP = 1.0 - WF_NEE_ONE_P_DOME;
    }

    if (oneDome) {
        // the analytic lights are not sampled at this vertex
    } else if (bounce == 0u && (firstLocal > 0u || numLocal > 0u)) {
        if (firstLocal > 0u) {
            selLi[nSel] = wfPickSun(firstLocal, sobolBurley1D(qmcSample, qmcDimSeed(px, dimBase + 0u, 0x1111u)), selP[nSel]);
            selU[nSel] = sobolBurley2D(qmcSample, qmcDimSeed(px, dimBase + 1u, 0x2222u));
            nSel += 1u;
        }
        if (numLocal > 0u) {
            uint maxSplit = wfBounce0MaxSplit(firstLocal);
            if (gLightGrid[0] == 2u && gLightGrid[2] > 0u) {
                uint stack[4];
                uint splitCnt = 0u;
                wfBuildSplitStack(hitPos, maxSplit, stack, splitCnt);
                for (uint s = 0u; s < splitCnt; ++s) {
                    uint li = firstLocal;
                    float pCond = 0.0;
                    float uTree = sobolBurley1D(qmcSample, qmcDimSeed(px, dimBase + 2u + s, 0x2a71u + s * 131u));
                    if (wfPickFromSubtree(hitPos, stack[s], uTree, li, pCond) && pCond > 0.0) {
                        selLi[nSel] = li;
                        selP[nSel] = pCond;
                        selU[nSel] = sobolBurley2D(qmcSample, qmcDimSeed(px, dimBase + 6u + s, 0x3333u + s * 97u));
                        nSel += 1u;
                    }
                }
            } else {
                float uTree = sobolBurley1D(qmcSample, qmcDimSeed(px, dimBase + 2u, 0x2a71u));
                selLi[nSel] = firstLocal + min(uint(uTree * float(numLocal)), numLocal - 1u);
                selP[nSel] = 1.0 / float(numLocal);
                selU[nSel] = sobolBurley2D(qmcSample, qmcDimSeed(px, dimBase + 6u, 0x3333u));
                nSel += 1u;
            }
        }
    } else if (firstLocal > 0u || numLocal > 0u) {
        float pSun = wfSunPickProb(firstLocal, numLocal);
        float uPick = sobolBurley1D(qmcSample, qmcDimSeed(px, dimBase + 0u, 0x4111u));
        bool pickSun = (pSun >= 1.0) ? true : ((pSun <= 0.0) ? false : (uPick < pSun));
        if (pickSun) {
            float uSunIdx = (pSun < 1.0 && pSun > 1e-6) ? clamp(uPick / pSun, 0.0, 0.99999994) : uPick;
            float pSunIdx;
            selLi[nSel] = wfPickSun(firstLocal, uSunIdx, pSunIdx);
            selP[nSel] = pSunIdx * max(pSun, 1e-6) * oneAnalyticP;
            selU[nSel] = sobolBurley2D(qmcSample, qmcDimSeed(px, dimBase + 1u, 0x4444u));
            nSel += 1u;
        } else {
            uint bestLi = firstLocal;
            float pLocalSelect = 0.0;
            float localW = 0.0;
            float uTree = (pSun > 0.0 && pSun < 0.999999) ? clamp((uPick - pSun) / (1.0 - pSun), 0.0, 0.99999994) : uPick;
            if (wfPickLocalLight(hitPos, geomNormal, mat.normal, firstLocal, numLocal, uTree, bestLi, pLocalSelect, localW) && pLocalSelect > 0.0) {
                selLi[nSel] = bestLi;
                selP[nSel] = pLocalSelect * max(1.0 - pSun, 1e-6) * oneAnalyticP;
                selU[nSel] = sobolBurley2D(qmcSample, qmcDimSeed(px, dimBase + 6u, 0x5555u));
                nSel += 1u;
            }
        }
    }

    if (hasDome && (!neeOne || oneDome)) {
        selLi[nSel] = 0xFFFFFFFFu;
        selP[nSel] = neeOne ? WF_NEE_ONE_P_DOME : 1.0;
        selU[nSel] = sobolBurley2D(qmcSample, qmcDimSeed(px, dimBase + 10u, 0x6666u));
        nSel += 1u;
    }

    for (uint k = 0u; k < nSel; ++k) {
        uint li = selLi[k];
        float3 lDir, lRad;
        float lPdf, tMax;
        bool isDelta, castShadow;
        if (li == 0xFFFFFFFFu) {
            // M3 portals: bounces 0..1 sample the dome through the scene's light portals (one-sample mixture)
            if (bounce <= 1u) {
                sampleDomePortalMix(hitPos, selU[k], lDir, lRad, lPdf);
            } else {
                sampleDome(selU[k], lDir, lRad, lPdf);
            }
            if (!any(lRad > 0.0)) continue;
            lPdf *= selP[k];  // 1, or the one-pick share (Wave 23)
            tMax = 1e20;
            isDelta = false;
            castShadow = true;
        } else {
            if (!lightReachesInstance(gLights[li], instIdx)) continue;  // M3 light linking
            LightSample ls;
            if (!sampleAnalyticLight(li, hitPos, selU[k], ls)) continue;
            lDir = ls.dir;
            lRad = ls.radiance;
            lPdf = ls.pdf * selP[k];
            uint ltype = asuint(gLights[li].posType.w);
            float epsT = (ltype == LIGHT_TRIANGLE || ltype == LIGHT_EMISSIVE_MESH) ? 2e-3 : 1e-3;
            tMax = ls.isDistant ? 1e20 : max(ls.dist - epsT, 1e-4);
            isDelta = ls.isDelta;
            castShadow = ls.castShadow;
        }

        float NoL = dot(mat.normal, lDir);
        float gNoL = dot(geomNormal, lDir);
        // (a smooth coat, a sheen's fibres still catch light the base's bumps turn from)
        bool validRefl = gNoL > 0.0 && (NoL > 1e-5 || mat.coatWeight > 1e-4 || BSDF_SHEEN(mat));
#if RT_ENABLE_EXT_BSDF && RT_ENABLE_HAIR
        // M5-B §4 Chiang hair scatters into the whole sphere (TT lights strands from behind)
        if (mat.isHair) validRefl = true;
#endif
        // the far side: rough glass, or a Translucent BSDF's diffuse light through the surface
        bool validTrans = (!validRefl && (BSDF_TRANSLUCENT(mat) || (BSDF_TRANSMISSION(mat) && mat.roughness >= 0.08)) && NoL < -1e-5 && gNoL < 0.0);
        if (!validRefl && !validTrans) continue;
        // Wave 12: refracting out of a bounce-0 MNEE receiver's glass chain toward a light MNEE connects (analytic /
        // emissive-mesh light, not shadow-linked): MNEE already counted receiver -> glass chain -> this light.
        if (mneeCullNee && validTrans && li != 0xFFFFFFFFu && lightShadowLinkTag(li) == 0u) continue;

        BsdfEval ev = validRefl ? evalBsdfV(mat, bview, wo, lDir) : evalTransmissionBsdfV(mat, bview, wo, lDir);
        float3 f = ev.diffuse + ev.specular;
        if (!any(f > 0.0)) continue;

        float3 sOrig = validRefl ? shadowOrig : offsetRay(hitPos, -geomNormal);
#if RT_ENABLE_EXT_BSDF && RT_ENABLE_HAIR
        if (mat.isHair) {
            sOrig = offsetRay(hitPos, (gNoL < 0.0) ? -geomNormal : geomNormal);
            // Wave 15: a light behind the strand is reached through the fibre (Chiang's TT): the shadow ray starts
            // past the fibre, never inside its own prism
            float tEx = wfHairExitT(hitPos, lDir);
            if (tEx > 0.0) {
                sOrig = offsetRay(hitPos + lDir * tEx, lDir);
                tMax = max(tMax - tEx, 1e-4);
            }
        }
#endif
        float effPdf = max(lPdf, 1e-8);
        // M4: a guided vertex samples bounces from the BSDF / guide mixture: MIS against that pdf
        float bouncePdf = (gBeta > 0.0 && validRefl) ? guideMixPdf(ev.pdf, pdfVmfGuide(gq, lDir), gBeta) : ev.pdf;
        // Wave 12: NEE is the vertex's only direct-light estimator when no BSDF ray follows it (the light-hit half of
        // the MIS pair never happens): its power-heuristic share used to be dropped there, 1.5-1.8 % darker than Cycles
        // (whose last ray still finds the light, PATH_RAY_TERMINATE_ON_NEXT_SURFACE) at every bounce / diffuse limit.
        float mis = (isDelta || noBsdfRay) ? 1.0 : powerHeuristic(effPdf, bouncePdf);
        // Rank 12: the BSDF and the light at the path's wavelengths (the RGB kernels: f and lRad themselves)
        WfTp fS = wfSpBsdf(mat, ev, dot(mat.normal, wo));
        WfTp lS;
        if (li == 0xFFFFFFFFu) lS = wfSpE(lRad); else lS = wfSpLight(li, lRad);
        // (a shadow-linked light's share is the shadow ray's to say: csWfShadow)
        uint linkTag = (li == 0xFFFFFFFFu || !castShadow) ? 0u : lightShadowLinkTag(li);
        WfTp contribSp = throughput * fS * lS * (linkTag != 0u ? 1.0 : mis) / effPdf;
        float3 contrib0 = wfSanitize(wfSpRgb(contribSp));
        float3 contrib = clampLightSum(contrib0, cl);
        // bounce 0: this BSDF's own diffuse / specular split; deeper: the first surface's (as wfAddInd)
        float3 df = (bounce == 0u) ? (ev.diffuse / max(f, float3(1e-7))) : b0Frac;
        uint lgIdx = 0u;
#if WF_ENABLE_AOVS
        lgIdx = (li == 0xFFFFFFFFu) ? gCam.aovSlots5.y : lightGroupOf(li);
#endif
        if (!castShadow) {
            st.diffTpB.xyz += contrib * df;
            st.specFrac.xyz += contrib * (1.0 - df);
#if WF_ENABLE_AOVS
            float fs = wfFilterSign(st);
            wfAovAddLight(lgIdx, wfB0Trans(st), fullPx, wfSanitize(contrib) * fs);
            if (bounce == 0u) wfAovAddColor(WF_AOV_DIFF_DIRECT, fullPx, wfSanitize(contrib * df) * fs);
#endif
        } else {
            bool toMnee = mneeQ && isMneeReceiver && (li != 0xFFFFFFFFu);
            uint meta = shadowMeta;
            if (li == 0xFFFFFFFFu && isMneeReceiver && bounce >= 1u && ((gCam.aovFlags.x & (1u | 4u | 128u)) == 1u)) {
                // First rough surface behind/inside smooth solid glass (e.g. iris under cornea): Fresnel dome pass-through
                meta |= WF_SM_NESTED_DOME;
            }
            if (toMnee) {
                uint pty = asuint(gLights[li].posType.w);
                if (pty == LIGHT_DISTANT || ((pty == LIGHT_SPOT || pty == LIGHT_SPHERE) && gLights[li].tangentWidth.w <= 1e-3)) {
                    meta |= WF_SM_PHOTON_LIGHT;
                }
            }
            if (trainBin < 6u && !isDelta) {
                // M4 guiding training sample if the ray is unoccluded: Le luma / light pdf (f16) at this vertex
                float tw = luma(max(lRad, float3(0.0))) / effPdf;
                if (tw > 0.0 && tw < 65000.0) {
                    meta = (meta & 0xFFFFu & ~(7u << WF_SM_NBIN_SHIFT)) | (trainBin << WF_SM_NBIN_SHIFT) | (f32tof16(tw) << 16u);
                }
            }
#if WF_ENABLE_AOVS
            // the sample's one shadow-catcher probe: its first bounce-0 shadow ray on a catcher
            if (scProbe) {
                meta |= WF_SM_SC_PROBE;
                scProbe = false;
            }
#endif
            uint glassBits = asuint(linkTag != 0u ? mis : rand01(rng));
            if (gp.bin <= GUIDE_BIN_VOLUME && linkTag == 0u) {
                // Wave 6: this vertex's NEE is light the previous guided vertex receives along its bounce ray:
                // L_in(k) = L_out(k+1) = f * Le * |cos| / lightPdf (no MIS: NEE alone estimates the direct part)
                float lo = luma(max(f * lRad / effPdf, float3(0.0)));
                uint pIdx = wfGuideReservePending(gp, lo);
                if (pIdx != 0xFFFFFFFFu) {
                    meta |= WF_SM_GUIDE_PROP;
                    glassBits = pIdx;
                }
            }
            wfEnqueueShadow(toMnee && linkTag == 0u, fullPx, sOrig, tMax, lDir, glassBits, contrib * df, contrib * (1.0 - df),
                            wfSpClampLike(contribSp, contrib0, contrib), meta, linkTag, lgIdx);
        }
    }
}
#endif

// =====================================================================
// STAGE 3: Non-Divergent Shading (Simple vs SVM) + NEE Queueing + Cache
// =====================================================================
#if WF_STAGE == 3

#if WF_ENABLE_SSS
// Wavefront 3D Internal-Mesh Random-Walk Subsurface Scattering (skin, wax, foliage translucency)
bool wfTraceInternalMesh(
    uint instIdx,
    float3 ro,
    float3 rd,
    float maxT,
    out float outT,
    out float3 outPos,
    out float3 outOutwardNg,
    out float3 outOutwardNs
) {
    RayDesc ray;
    ray.Origin = ro;
    ray.Direction = rd;
    ray.TMin = 1e-4;
    ray.TMax = maxT;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(gScene, RAY_FLAG_FORCE_OPAQUE, RAY_ALL, ray);
    float2 cvUhq = float2(0.0, 0.5);
    // LUNA-NEXT rank 5: curve segments (procedural AABBs) are candidates even on a FORCE_OPAQUE query
    while (q.Proceed()) {
        CV_PROCEDURAL(q, ray.TMax, cvUhq)
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT && q.CommittedInstanceID() == instIdx) {
        outT = q.CommittedRayT();
        GpuInstance inst = gInstances[instIdx];
        uint primIdx = COMMITTED_PRIM(q);
        float2 bary = q.CommittedTriangleBarycentrics();
        float b0 = 1.0 - bary.x - bary.y;
        uint i0 = gIndices[inst.indexOffset + primIdx * 3u + 0u];
        uint i1 = gIndices[inst.indexOffset + primIdx * 3u + 1u];
        uint i2 = gIndices[inst.indexOffset + primIdx * 3u + 2u];
        GpuVertex v0 = gVertices[inst.vertexOffset + i0];
        GpuVertex v1 = gVertices[inst.vertexOffset + i1];
        GpuVertex v2 = gVertices[inst.vertexOffset + i2];
        float3 p0 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v0.pos);
        float3 p1 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v1.pos);
        float3 p2 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v2.pos);
        float3 gn = normalize(cross(p1 - p0, p2 - p0));
        if (dot(gn, rd) < 0.0) gn = -gn;
        float3 nLoc = unpackVertexNormal(v0.normalOct) * b0
            + unpackVertexNormal(v1.normalOct) * bary.x
            + unpackVertexNormal(v2.normalOct) * bary.y;
        float3 ns = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, nLoc);
        float nsLen = length(ns);
        ns = (nsLen > 1e-6) ? (ns / nsLen) : gn;
        if (dot(ns, gn) < 0.0) ns = -ns;
        outPos = ro + rd * outT;
        outOutwardNg = gn;
        outOutwardNs = ns;
        return true;
    }
    outT = maxT;
    outPos = ro + rd * maxT;
    outOutwardNg = rd;
    outOutwardNs = rd;
    return false;
}

// Cycles' random-walk single-scattering albedo (subsurface_random_walk_remap, van de Hulst mapping, Cycles b3f6262 /
// Blender main; d'Eon "A Hitchhiker's Guide to Multiple Scattering" v0.3.2 Eq. 53.7): from the clamped surface
// colour c and the HG anisotropy g, s = 4.20863 c - sqrt(9.59217 + 41.6808 c + 17.7126 c^2) + 4.09712,
// alpha = (1 - s^2) / (1 - g s^2), with sigma_t = 1 / radius (no 1 / (1 - g) scaling). Wave 16: was Chiang 2016's
// isotropic inversion with sigma_s similarity-scaled by 1 / (1 - g).
float3 sssAlbedoVanDeHulst(float3 c, float g) {
    float3 cc = saturate(c);
    float3 s = 4.20863 * cc - sqrt(9.59217 + 41.6808 * cc + 17.7126 * cc * cc) + 4.09712;
    float3 s2 = s * s;
    return clamp((float3(1.0) - s2) / max(float3(1.0) - g * s2, float3(1e-6)), float3(0.0), float3(0.999999));
}

static const uint WF_SSS_MAX_STEPS = 256u;     // random-walk cap (forward-scattering high-albedo skin / wax walks)
static const uint WF_SSS_RR_START = 8u;        // Russian roulette from this step on
static const float WF_SSS_FIREFLY_MAX = 64.0;  // safety guard only: clampIndirect handles fireflies

// Albedo-Preserving Hero-Wavelength Random-Walk SSS (Cycles / DreamWorks MoonRay parity:
// preserves true peach skin & golden beeswax albedo on lit areas while glowing warm red/amber at thin edges)
RT_APART
bool wfRandomWalkSss(
    uint instIdx,
    float3 entryPos,
    float3 entryNg,
    float3 entryNs,
    float3 baseAlbedo,
    float3 mfp,
    float gSss,
    float3 wo,
    float ggxAlpha,
    float ior,
    inout uint rng,
    out float3 exitPos,
    out float3 exitNg,
    out float3 exitNs,
    out float3 sssWeight
) {
    float3 safeMfp = max(mfp, float3(1e-4));
    float mfpMax = max(safeMfp.r, max(safeMfp.g, safeMfp.b));
    if (mfpMax < 2e-4) {
        exitPos = entryPos;
        exitNg = entryNg;
        exitNs = entryNs;
        sssWeight = baseAlbedo;
        return false;
    }

    // Cycles subsurface_random_walk_coefficients: sigma_t = 1 / radius, alpha from the van de Hulst mapping at the
    // material's anisotropy (unauthored = 0, Cycles' / OpenPBR's default), sigma_s = alpha sigma_t. The albedo is
    // added by the walk's scattering (the caller's weight has none). Channels with alpha < 0.2 take alpha 0.2 and
    // scale their throughput by alpha / 0.2 (Cycles' min_alpha: no infinite-phase discontinuity at dark albedo).
    float gC = clamp(gSss, -0.95, 0.95);
    float3 sigVec = 1.0 / safeMfp;                                 // sigma_t (the walk's extinction)
    float3 alphaSs = sssAlbedoVanDeHulst(baseAlbedo, gC);
    float3 pathTh = float3(1.0);
    [unroll]
    for (uint c = 0u; c < 3u; ++c) {
        if (alphaSs[c] < 0.2) {
            pathTh[c] = alphaSs[c] / 0.2;
            alphaSs[c] = 0.2;
        }
    }

    // Cycles subsurface_entry_bounce (CLOSURE_BSSRDF_RANDOM_WALK_ID): the view direction refracted into the surface
    // through a GGX microfacet normal (VNDF-sampled, alpha = roughness^2, IOR clamped to [1.01, 3.8]), no BSDF / pdf
    // weight. A failed entry (view below the shading normal, or a direction not into the geometry) ends the path,
    // as in Cycles. Wave 16: Luna entered on a cosine hemisphere, shallower than the refracted (near-normal) entry:
    // +6-16 % reflectance at albedo 0.4-0.75 in a semi-infinite medium (bust SSS 1.08-1.10x Cycles).
    float3 T, B;
    buildOnb(entryNs, T, B);
    float cosNI = dot(entryNs, wo);
    float3 rd = -entryNs;
    bool entryOk = cosNI > 1e-6;
    if (entryOk) {
        float3 localI = float3(dot(T, wo), dot(B, wo), cosNI);
        float3 hL = sampleGgxVndf(localI, clamp(ggxAlpha, 1e-4, 1.0), rand02(rng));
        float3 H = normalize(T * hL.x + B * hL.y + entryNs * hL.z);
        float neta = 1.0 / clamp(ior, 1.01, 3.8);
        float cosHI = dot(H, wo);
        float arg = 1.0 - neta * neta * (1.0 - cosHI * cosHI);
        float dnp = sqrt(max(arg, 1e-14));
        rd = normalize(-(neta * wo) + (neta * cosHI - dnp) * H);
        entryOk = dot(entryNg, rd) < 0.0;
    }
    if (!entryOk) {
        exitPos = entryPos;
        exitNg = entryNg;
        exitNs = entryNs;
        sssWeight = float3(0.0);
        return false;
    }
    float3 pos = offsetRay(entryPos, -entryNg);

    // Kulla-Conty (2017) / Cycles hero-wavelength random-walk SSS (up to WF_SSS_MAX_STEPS steps): the hero channel
    // samples distances, the exit weight is the one-sample balance-heuristic MIS over the three channels' path pdfs
    uint ch = min(uint(rand01(rng) * 3.0), 2u);
    float sigHero = (ch == 0u) ? sigVec.r : ((ch == 1u) ? sigVec.g : sigVec.b);
    float3 pathPdf = float3(1.0);

    for (uint step = 0u; step < WF_SSS_MAX_STEPS; ++step) {
        float stepDist = -log(max(1.0 - rand01(rng), 1e-6)) / max(sigHero, 1e-4);

        float hitT;
        float3 hPos, hNg, hNs;
        if (wfTraceInternalMesh(instIdx, pos, rd, stepDist, hitT, hPos, hNg, hNs)) {
            float3 exitTr = exp(-sigVec * hitT);
            pathTh *= exitTr;
            pathPdf *= exitTr;
            float misDenom = max((pathPdf.r + pathPdf.g + pathPdf.b) * (1.0 / 3.0), 1e-12);
            exitPos = hPos;
            exitNg = hNg;
            exitNs = hNs;
            sssWeight = min(pathTh / misDenom, float3(WF_SSS_FIREFLY_MAX));
            return true;
        }

        // Volume scatter event: accumulate normalized per-channel throughput & joint path PDF
        float3 stepPdf = sigVec * exp(-sigVec * stepDist);
        float pNorm = max(max(stepPdf.r, max(stepPdf.g, stepPdf.b)), 1e-12);
        float3 stepW = stepPdf / pNorm;
        pathTh *= alphaSs * stepW;
        pathPdf *= stepW;
        pos = pos + rd * stepDist;

        // Unbiased Russian roulette from step WF_SSS_RR_START (survivors divide by pSurv; deep red walks in skin and
        // wax survive in proportion to their MIS-weighted throughput)
        if (step >= WF_SSS_RR_START) {
            float curDenom = max((pathPdf.r + pathPdf.g + pathPdf.b) * (1.0 / 3.0), 1e-12);
            float maxW = max(pathTh.r, max(pathTh.g, pathTh.b)) / curDenom;
            float pSurv = clamp(maxW, 0.05, 0.99);
            if (rand01(rng) > pSurv) {
                exitPos = entryPos;
                exitNg = entryNg;
                exitNs = entryNs;
                sssWeight = float3(0.0);
                return false;
            }
            pathTh /= pSurv;
        }

        rd = sampleHG(rd, gC, rand02(rng));
    }

    // Ultra-deep fallback after WF_SSS_MAX_STEPS steps: absorb (the RR above makes this rare)
    exitPos = entryPos;
    exitNg = entryNg;
    exitNs = entryNs;
    sssWeight = float3(0.0);
    return false;
}
#endif  // WF_ENABLE_SSS

// NVIDIA DLSS-RR Integration Guide Appendix (Ray Tracing Gems Ch. 32) Specular Albedo
float3 dlssEnvBRDFApprox2(float3 specularColor, float alpha, float NoV) {
    NoV = abs(NoV);
    float4 X = float4(1.0, NoV, NoV * NoV, NoV * NoV * NoV);
    float4 Y = float4(1.0, alpha, alpha * alpha, alpha * alpha * alpha);
    float2x2 M1 = float2x2(0.99044, -1.28514, 1.29678, -0.755907);
    float3x3 M2 = float3x3(1.0, 2.92338, 59.4188, 20.3225, -27.0302, 222.592, 121.563, 626.13, 316.627);
    float2x2 M3 = float2x2(0.0365463, 3.32707, 9.0632, -9.04756);
    float3x3 M4 = float3x3(1.0, 3.59685, -1.36772, 9.04401, -16.3174, 9.22949, 5.56589, 19.7886, -20.2123);
    float bias = dot(mul(M1, X.xy), Y.xy) / max(dot(mul(M2, X.xyw), Y.xyw), 1e-6);
    float scale = dot(mul(M3, X.xy), Y.xy) / max(dot(mul(M4, X.xzw), Y.xyw), 1e-6);
    bias *= saturate(specularColor.g * 50.0);
    return saturate(specularColor * max(0.0, scale) + max(0.0, bias));
}

// M4 guiding applies to rough reflection: no transmission, no hair, roughness >= 0.08 and a rough (or no) coat
bool wfGuideEligible(EvalMaterial mat, HitSurface hit) {
    return mat.transmission <= 1e-4 && !hit.isHair && mat.roughness >= GUIDE_MIN_ROUGHNESS
        && (mat.coatWeight <= 1e-4 || mat.coatRoughness >= GUIDE_MIN_ROUGHNESS);
}

GuideQuery wfGuideNone() {
    GuideQuery q;
    [unroll]
    for (uint k = 0u; k < GUIDE_MAX_LOBES; ++k) {
        q.mix.mu[k] = float3(0.0, 0.0, 1.0);
        q.mix.kappa[k] = GUIDE_KAPPA_MIN;
        q.mix.weight[k] = 0.0;
    }
    q.beta = 0.0;
    q.valid = false;
    return q;
}

// The wavelength a path that met dispersive glass goes on at (nm)
float wfHeroNm(uint code) {
#if WF_SPECTRAL
    return gSpecLambda.x;
#else
    return heroCodeToWlNm(code);
#endif
}

// The view's half of a glass whose IOR the path's new wavelength changed (dispersion: once a path)
RT_APART
BsdfViewData wfDispersedView(EvalMaterial mat, float3 wo, bool frontFace, float etaI, float etaT) {
    return prepareBsdfView(mat, wo, frontFace, etaI, etaT);
}

// A bounce direction drawn from the guide: the BSDF evaluated there, weighted by the one-sample mixture pdf.
// It counts as glossy (bounce budget, next ray's mask) when the BSDF's specular part outweighs its diffuse part.
BsdfSample wfGuidedBsdfSample(EvalMaterial mat, BsdfViewData bview, float3 wo, float3 geomN, float3 wi, GuideQuery gq, float beta) {
    BsdfSample s;
    s.isDiffuseTrans = false;
    s.wi = wi;
    s.weight = float3(0.0);
    s.pdf = 0.0;
    s.isSpecular = false;
    s.isGlossy = false;
    s.isTransmission = false;
    s.diffFrac = float3(1.0);
    s.noDgBudget = false;
    if (dot(geomN, wi) <= 0.0) return s;
    BsdfEval ev = evalBsdfV(mat, bview, wo, wi);
    float3 f = ev.diffuse + ev.specular;
    float pMix = guideMixPdf(ev.pdf, pdfVmfGuide(gq, wi), beta);
    if (!(pMix > 1e-12) || !any(f > 0.0)) return s;
    s.weight = f / pMix;
    s.pdf = pMix;
    s.diffFrac = ev.diffuse / max(f, float3(1e-7));
    s.isGlossy = luma(ev.specular) > luma(ev.diffuse);
    s.isSpecular = s.isGlossy;
    return s;
}

#if WF_ENABLE_AOVS
// The first real surface's AOVs (bounce 0, or the surface behind transparent passes / thin sheets): position, uv,
// ambient occlusion (one cosine ray of 1.5 m), motion, sample 0's ids + depth, the cryptomatte rank of the item
// (common.slang shownId: items of one shape share a mesh and are told apart by their instance).
void wfShadeFirstSurfaceAovs(uint fullPx, uint sampleIdx, HitSurface hit, EvalMaterial mat, inout WfPathState st) {
    // deep samples: the path's first real surface claims its depth's slot in the pixel's deep record
    if (wfDeepOn() && wfDeepSlotOf(st) == WF_SPX_DEEP_NONE) {
        wfSetDeepSlot(st, wfDeepClaim(fullPx, dot(hit.pos - gCam.camPosNear.xyz, gCam.camForwardFocus.xyz)));
    }
    wfAovAddRaw(WF_AOV_POS, fullPx, float4(hit.pos, 0.0), 3u);
    wfAovAddRaw(WF_AOV_UV, fullPx, float4(hit.uv, 0.0, 0.0), 2u);
    if (wfAovSlot(WF_AOV_AO) != WF_AOV_NONE) {
        float3 aoT, aoB;
        buildOnb(mat.normal, aoT, aoB);
        uint aoRng = asuint(st.originRng.w) ^ 0xA0A0A0A1u;
        float3 aoLoc = sampleCosineHemisphere(rand02(aoRng));
        float3 aoDir = normalize(aoT * aoLoc.x + aoB * aoLoc.y + mat.normal * aoLoc.z);
        if (traceVisibility(offsetRay(hit.pos, hit.geomNormal), aoDir, 1e-3, 1.5)) {
            wfAovAddRaw(WF_AOV_AO, fullPx, float4(1.0, 0.0, 0.0, 0.0), 1u);
        }
    }
    if (wfAovSlot(WF_AOV_MOTION) != WF_AOV_NONE) {
        float W = float(gPush.width);
        float H = float(gPush.height);
        float4 clipCur = mul(gCam.viewProj, float4(hit.pos, 1.0));
        float4 clipPrev = mul(gCam.prevViewProj, float4(reconstructPrevPos(hit), 1.0));
        float2 pxCur = ((clipCur.xy / max(abs(clipCur.w), 1e-6)) * 0.5 + 0.5) * float2(W, H);
        float2 pxPrev = ((clipPrev.xy / max(abs(clipPrev.w), 1e-6)) * 0.5 + 0.5) * float2(W, H);
        float2 vel = pxPrev - pxCur;
        wfAovAddRaw(WF_AOV_MOTION, fullPx, float4(vel.x, vel.y, -vel.x, -vel.y), 4u);
    }
    uint pdsSlot = wfAovSlot(WF_AOV_PDS);
    if (pdsSlot != WF_AOV_NONE && sampleIdx == 0u && (st.dirPdfTpFlags.w & 8u) == 0u) {
        // one writer per pixel: its sample 0's first real surface
        uint b = wfAovBase(pdsSlot, fullPx);
        gAovSum[b + 0u] = shownId(hit.instanceIdx, hit.objectId);
        gAovSum[b + 1u] = hit.materialIdx;
        gAovSum[b + 2u] = asuint(hit.t);
    }
    // cryptomatte: the item's rank among the pixel's (up to 6) ids, by first claim; coverage = samples / n
    if (wfAovSlot(WF_AOV_CRYPTO0) != WF_AOV_NONE) {
        uint cid = shownId(hit.instanceIdx, hit.objectId) + 1u;
        for (uint r = 0u; r < 6u; ++r) {
            uint cs = wfAovSlot(WF_AOV_CRYPTO0 + (r >> 1u));
            if (cs == WF_AOV_NONE) break;
            uint idx = wfAovBase(cs, fullPx) + (r & 1u) * 2u;
            uint prev = 0u;
            InterlockedCompareExchange(gAovSum[idx], 0u, cid, prev);
            if (prev == 0u || prev == cid) {
                wfAovAtomicAdd(idx + 1u, 1.0);
                break;
            }
        }
    }
}
#endif

// Resolves shade queue index `i` and queue length `qCnt`, reading from `rayQ[ia]` when this queue was sorted
// (WFC_MSORT_ON bitmask), else from its own upward (`2P`, `3P`) or top-down (`3P-1`, `4P-1`) queue region.
uint wfShadeSlot(uint i, out uint qCnt) {
    uint mMask = gWfCounters[WFC_MSORT_ON];
    uint sortBase = (gPush.p2 & 1u) * gPush.poolSize;
    bool splitQ = gPush.p0 == 1u;
#if RT_ENABLE_SVM
    uint qBit = splitQ ? 8u : 4u;
    uint vc = gWfCounters[WFC_SVM];
    qCnt = splitQ ? gWfCounters[WFC_SVM_HAIR] : vc;
    if (i >= qCnt) return 0u;
    if ((mMask & qBit) != 0u) {
        uint off = ((mMask & 1u) != 0u ? gWfCounters[WFC_SIMPLE] : 0u)
                 + ((mMask & 2u) != 0u ? gWfCounters[WFC_EXT] : 0u)
                 + ((splitQ && (mMask & 4u) != 0u) ? vc : 0u);
        return gWfQueues[sortBase + off + i];
    }
    return splitQ ? gWfQueues[4u * gPush.poolSize - 1u - i] : gWfQueues[3u * gPush.poolSize + i];
#else
    uint qBit = splitQ ? 2u : 1u;
    uint sc = gWfCounters[WFC_SIMPLE];
    qCnt = splitQ ? gWfCounters[WFC_EXT] : sc;
    if (i >= qCnt) return 0u;
    if ((mMask & qBit) != 0u) {
        uint off = (splitQ && (mMask & 1u) != 0u) ? sc : 0u;
        return gWfQueues[sortBase + off + i];
    }
    return splitQ ? gWfQueues[3u * gPush.poolSize - 1u - i] : gWfQueues[2u * gPush.poolSize + i];
#endif
}

void wfShadeOne(uint i) {
    uint qCnt;
    uint slot = wfShadeSlot(i, qCnt);
    if (i >= qCnt) return;
    WfPathState st = wfLoadRay(slot);
    uint flags = st.dirPdfTpFlags.w;
    if ((flags & 1u) == 0u) return;
    flags &= ~WF_SAME_LINE;  // (the intersection's own: a surface passed here sets it again)
    wfLoadCold(slot, st);  // Wave 24: shading reads and writes both halves

    WfHitRecord hr = gWfHits[slot];
    uint fullPx = st.slotPx.x;
    uint2 px = wfPxOf(fullPx);
    uint bounce = wfSlotStep(st);
    uint sampleIdx = wfSlotSample(st);
    uint qmcSample = wfQmcSample(sampleIdx);
    uint rng = asuint(st.originRng.w);
    float3 rayDir = wfUnpackOct(st.dirPdfTpFlags.x);
    float lastBsdfPdf = asfloat(st.dirPdfTpFlags.y);
    bool lastWasVolume = lastBsdfPdf < 0.0;  // M4: the ray left a volume scatter vertex
    lastBsdfPdf = abs(lastBsdfPdf);
    bool lastWasFogInd = lastWasVolume && wfIsFogIndPdf(lastBsdfPdf);  // Wave 22: indirect light only (WF_FOG_IND_PDF)
#if WF_SPECTRAL
    specBegin(px, qmcSample);  // Rank 12: the path's four wavelengths (the same at every vertex)
#endif
    WfTp throughput = wfGetTp(st);
    float3 wo = -rayDir;

    bool lastWasSpec = (flags & 2u) != 0u;
    bool lastWasDelta = (flags & 0x1000u) != 0u;
    bool seenRough = (flags & 0x8000u) != 0u;
    // M4 guiding: the vertex the ray left trains on this hit's emission (below); every continuation from here
    // that is not a guided-eligible BSDF bounce carries "no vertex"
    WfPathState stIn = st;
    wfSetSlotNormalBin(st, WF_SPX_NBIN_NONE);
    float2 hitBary = wfRefineBary(hr.instIdx, hr.primIdx, wfUnpackBary(hr.baryPacked), st.originRng.xyz, rayDir, hr.t);
    HitSurface hit = reconstructHit(hr.instIdx, hr.primIdx, hitBary, hr.t, rayDir);
    float3 hitPosIn = hit.pos;  // Wave 6 guiding propagation: the ray's end, before an SSS walk moves the vertex
    // Ray-cone footprint at the hit (RTG I eq. 34): texture mip LOD per texture (hitTexLod) + SVM octave fade
    RayCone cone = unpackRayCone(st.slotPx.z);
    float triUvAreaLog2, triCurv;
    wfTriConeData(hr.instIdx, hr.primIdx, triUvAreaLog2, triCurv);
    uint rootsAt;
    if (hit.isHair && strandRootUvs(hr.instIdx, rootsAt)) triUvAreaLog2 = -64.0;  // one point of the picture all along it: unblurred
    float coneW = abs(rayConeWidthAt(cone, hr.t));
    hit.coneWidth = coneW;
    hit.texLodBase = (coneW > 0.0)
        ? (triUvAreaLog2 + log2(coneW) - log2(max(abs(dot(rayDir, hit.geomNormal)), RC_MIN_COS)))
        : 0.0;
    bool fullDetailMat = ((gCam.sceneParams.z & 32u) != 0u) || ((gMaterials[hit.materialIdx].texIds2.z & 1u) != 0u);
    bool fullDetailHit = (bounce == 0u) || (bounce == 1u && lastWasSpec) || fullDetailMat;
    // rank 11: the UV map's gradients, for the footprint's anisotropic SampleGrad (sampleHitTex), on the hits the
    // camera sees (the same full-detail hits evaluateMaterial details); indirect hits keep the cone's isotropic mip,
    // whose blur no pixel shows, so a bounce costs what it did
    if (coneW > 0.0 && fullDetailHit) hitUvJacobian(hr.instIdx, hr.primIdx, hit.dUdP, hit.dVdP);
    // Light Path's own words for this ray: its kind, and the scatters so far in all and by kind
    {
        uint clear = (flags >> 4u) & 0x1Fu;
        uint depth = wfCyclesBounce(bounce, flags);
        uint kind = st.dirPdfTpFlags.z & WF_KIND_VOLUME;
        gPathKind = depth == 0u ? 1u : (kind == WF_KIND_VOLUME ? 128u : (kind == WF_KIND_TRANSMISSION ? 32u
            : (kind == WF_KIND_GLOSSY ? 24u : 20u)));
        if (depth > 0u && lastWasDelta) gPathKind |= 64u;
        gPathDepth = depth | (wfDiffuseCount(st) << 6u) | (wfGlossyCount(st) << 12u) | (clear << 18u)
            | (wfTransmissionCount(st) << 24u);
    }
#if RT_ENABLE_SVM
    {
        uint layerRng = rng ^ 0x5BD1E995u;
        float all = pickLayer(hit, rand01(layerRng), rng);
        if (all != 1.0) {
            throughput *= all;
            wfSetTp(st, throughput);
        }
    }
#if WF_ENABLE_AOVS
    // a material's own passes (AOV output blocks): the pixel's first real surface
    bool firstSeen = (bounce == 0u) || (!seenRough && ((flags & 4u) == 0u) && ((flags & 0x4000u) != 0u));
    gSvmPassPx = firstSeen ? fullPx : 0xFFFFFFFFu;
    gSvmPassSign = wfFilterSign(st);
#endif
#endif
    EvalMaterial mat = evaluateOneMaterial(hit, fullDetailHit, rng);

    // Wave 12 MNEE partition (WF_MNEE_CULL): when seenRough is set, bit 0x2000u is WF_MNEE_CROSSED (crossed >= 1
    // caustic glass interface after the receiver) and bit 0x4000u is WF_DOME_GLASS_CULL (receiver at bounce >= 1
    // already sampled Fresnel-transmitted dome NEE through glass).
    bool mneeCrossed = wfMneeCull(st) && seenRough && ((flags & 0x2000u) != 0u);
    bool domeGlassCull = wfMneeCull(st) && seenRough && ((flags & 0x4000u) != 0u);
    bool cullLightHit = mneeCrossed;
    bool mneeGlass = wfMneeCull(st) && (bounce <= 8u) && wfIsMneeCausticGlass(hr.instIdx);
    if (!mneeGlass) wfSetMneeCull(st, false);

    // M3 / Wave 18 Beer-Lambert: the segment of length hr.t just travelled inside an absorbing solid dielectric loses
    // exp(-sigmaA * hr.t), whatever it ended on. The path's medium (wfGetMedium: the solid it refracted into) gives
    // sigmaA, so a camera ray through the water to the pool floor is absorbed on the way down as well as on the way
    // back up; with no medium recorded (a path that started inside), a back-face hit on an absorbing solid still ends
    // a segment inside that solid (the M3 rule). The white furnace absorbs nothing.
    WfTp unspent = throughput;  // for a surface passed: the next one along the line takes the whole way's loss (WF_SAME_LINE)
    {
        float3 segSigma = float3(0.0);
        uint medium = wfGetMedium(st);
        if ((gCam.sceneParams.z & 1u) != 0u) {
            segSigma = float3(0.0);
        } else if (medium != WF_MEDIUM_NONE) {
            segSigma = max(gMaterials[medium - 1u].sigmaA.rgb, float3(0.0));
        } else if (BSDF_TRANSMISSION(mat) && !hit.frontFace && any(mat.sigmaA > 0.0) && mat.transmission > 0.01 && mat.metallic < 0.99) {
            segSigma = mat.sigmaA;
        }
        if (any(segSigma > 0.0)) {
            throughput *= wfSpTransmit(segSigma, hr.t);
            wfSetTp(st, throughput);
        }
    }

    // Cycles-exact monotonic filter_glossy (Kaplanyan & Dachsbacher path roughness regularization):
    // Primary camera & specular/glass chains (seenRough == false) stay 100% razor-sharp;
    // once a path hits ANY diffuse/rough surface, seenRough stays true across both inner AND outer faces
    // of shadow-casting solid glass (e.g., perfume bottles, lenses) so Walter 2007 transmission NEE finds
    // caustics cleanly. Non-shadow-casting architectural glass (visibleShadow=False, normalRow0.w == 0)
    // already lets direct NEE shadow rays pass through at bounce 0, so skip glass filter_glossy/NEE there
    // to prevent Cycles's visibleShadow=False sky/sun double-counting bug AND keep render speed fast!
    // Wave 20 (pool FAULT-LOG #3, sunlit submerged steps 0.47x Cycles while the shaded pool floor is 0.80x): the
    // widened roughness is Cycles' own blur, alpha >= 0.5 sqrt(1 - min_ray_pdf) (wfPathBlurAlpha), not a fixed
    // roughness 0.25 (alpha 0.0625). The fixed lobe was ~7x narrower than Cycles' after a diffuse bounce (alpha
    // ~0.41-0.5), so the floor -> water underside -> sun transmission NEE peaked ~40x higher (f ~ 700, D ~ 81 vs
    // ~1.9): the same mean light in rare spikes far above the indirect clamp (clampLightSum, 10), which cut most of
    // the sun under the water; the sky (spread over the whole lobe) lost little. Roughness 0.25 stays the floor.
    bool instCastsShadow = (gInstances[hr.instIdx].normalRow0.w > 0.5);
    if (bounce >= 1u && seenRough && (mat.transmission < 0.95 || instCastsShadow)) {
        float blurRough = max(0.25, sqrt(wfPathBlurAlpha(st)));
        mat.roughness = max(mat.roughness, blurRough);
        mat.alpha = max(mat.roughness * mat.roughness, 1e-4);
        mat.coatRoughness = max(mat.coatRoughness, blurRough);
        mat.coatAlpha = max(mat.coatRoughness * mat.coatRoughness, 1e-4);
    }

    bool dlssRr = (gCam.aovFlags.x & 16u) != 0u;
#if RT_ENABLE_SVM && SVM_RARE
    // Blender's Ray Portal BSDF: the path goes on from the portal's other end, tinted (Cycles integrate_surface_ray_portal).
    // A step of the path as a see-through layer is, and what it meets is the camera's own where the portal was. Light has
    // no shorter way through it (a portal blocks shadow rays), so a light it meets counts whole: the delta flag.
    if (gSvmPortal.w > 0.0 && ((flags >> 4u) & 0x1Fu) < wfMaxSeeThrough()) {
        uint step = (flags >> 4u) & 0x1Fu;
        float uPortal = sobolBurley1D(qmcSample, qmcDimSeed(px, 2u + (bounce + step) * 16u + 15u, 0xA1FBu));
        if (uPortal < gSvmPortal.w) {
            bool direct = !seenRough && ((bounce == 0u) || ((flags & 0x4000u) != 0u));
            bool guide = !dlssRr && !seenRough && (bounce <= 4u) && ((bounce == 0u) || ((flags & 0x2000u) != 0u));
            float3 from, way;
            svmPortalRay(hit, rayDir, from, way);
            wfSetTp(st, throughput * wfSpR(gSvmPortal.rgb));
            st.originRng = float4(from, asfloat(rng));
            st.dirPdfTpFlags.x = wfPackOct(way);
            st.dirPdfTpFlags.w = (flags & ~(0x1F0u | 0x1000u | 0x2000u | 0x4000u)) | ((step + 1u) << 4u) | 0x1000u
                | (direct ? 0x4000u : 0u) | (guide ? 0x2000u : 0u);
            st.slotPx.z = packRayCone(propagateRayCone(cone, hr.t, 0.0));
            wfContinuePath(slot, st);
            return;
        }
    }
#endif
    // A film (Blender's Transparent BSDF, with an Emission added): its own light joins, less than none where it takes light
    // away, and the path goes on straight through it, tinted.
    if (mat.film) {
        uint steps = (flags >> 4u) & 0x1Fu;
        bool direct = !seenRough && ((bounce == 0u) || ((flags & 0x4000u) != 0u));
        float3 own = wfSpRgb(throughput * wfSpE(abs(mat.emission)));
        if (any(own > 0.0)) {
            float most = direct ? gCam.orthoParams.w : gCam.orthoParams.z;
            if (bounce > 0u && most > 0.0) own = clampLightSum(own, most);
            own = wfSanitize(own) * select(mat.emission < 0.0, float3(-1.0), float3(1.0));
            if (direct) wfSetEmit(st, wfGetEmit(st) + own);
            else wfAddInd(st, own);
#if WF_ENABLE_AOVS
            float3 ownA = own * wfFilterSign(st);
            if (direct) wfAovAddColor(WF_AOV_EMIT, fullPx, ownA);
            wfAovAddLight((gMaterials[hit.materialIdx].texIds2.z >> 8u) & 0xFFFu, !direct && wfB0Trans(st), fullPx, ownA);
#endif
        }
        if ((flags & WF_LAST_RAY) != 0u || steps >= wfMaxSeeThrough() || !any(mat.baseColor > 0.0)) {
            st.originRng.w = asfloat(rng);
            wfExitPath(slot, st);
            return;
        }
        bool guide = !dlssRr && !seenRough && (bounce <= 4u) && ((bounce == 0u) || ((flags & 0x2000u) != 0u));
        uint onFlags = (flags & ~0x1F0u) | ((steps + 1u) << 4u);
        if (!seenRough) {
            onFlags = (onFlags & ~(0x1000u | 0x2000u | 0x4000u)) | (direct ? (0x4000u | 0x1000u) : 0u) | (guide ? 0x2000u : 0u);
        }
        wfSetTp(st, unspent * wfSpR(mat.baseColor));
        st.originRng.w = asfloat(rng);
        st.dirPdfTpFlags.w = onFlags | WF_SAME_LINE;
        wfContinuePath(slot, st);
        return;
    }
    // Stochastic opacity pass-through, up to the shot's limit of see-through layers (what lies past it is drawn solid)
    // Preserve direct-camera chain (0x4000) & delta flag (0x1000) across transparent passes so emissives
    // and lit surfaces behind semi-transparent panes (e.g. streetlamp lantern glass) stay unclamped like Cycles!
    uint opSteps = (flags >> 4u) & 0x1Fu;
    if (mat.opacity < 0.999 && mat.alphaThreshold <= 0.0 && opSteps < wfMaxSeeThrough()) {
        // Stratified Owen-scrambled Sobol QMC avoids high-variance speckle on semi-transparent glass shells / corneas.
        float uOp = sobolBurley1D(qmcSample, qmcDimSeed(px, 2u + (bounce + opSteps) * 16u + 15u, 0xA1FAu));
        if (uOp > mat.opacity) {
            bool stayDirect = !seenRough && ((bounce == 0u) || ((flags & 0x4000u) != 0u));
            bool keepOpGuide = !dlssRr && !seenRough && (bounce <= 4u) && ((bounce == 0u) || ((flags & 0x2000u) != 0u));
            uint nextOpFlags = (flags & ~0x1F0u) | ((opSteps + 1u) << 4u);
            if (!seenRough) {
                nextOpFlags = (nextOpFlags & ~(0x1000u | 0x2000u | 0x4000u))
                    | (stayDirect ? (0x4000u | 0x1000u) : 0u)
                    | (keepOpGuide ? 0x2000u : 0u);
            }
            wfSetTp(st, unspent);
            st.originRng.w = asfloat(rng);
            st.dirPdfTpFlags.w = nextOpFlags | WF_SAME_LINE;
            wfContinuePath(slot, st);
            return;
        }
    }

    // A strand's direction is its guide, as Cycles' (film/denoising_passes.h: the fibre's tangent for far hair). The normal of
    // hair faces whoever looks, so it is nearly one over a whole coat, and in a dark one the colour is too: the clean-up saw
    // no strands there and smeared them.
    float3 guideNormal = (mat.isHair && instIsCurves(gInstances[hit.instanceIdx])) ? hit.tangent : mat.normal;
    bool isFirstRealSurface = (bounce == 0u) || (!seenRough && ((flags & 4u) == 0u) && ((flags & 0x4000u) != 0u));
    if (isFirstRealSurface) {
        if (dlssRr) {
            // the guides are the pixel's sample 0 (one writer per pixel; resolve reads them)
            if (sampleIdx == 0u) {
                float3 diffAlb = mat.baseColor * (1.0 - mat.metallic);
                float f0s = (mat.ior - 1.0) / max(mat.ior + 1.0, 1e-4);
                float3 dielectricF0 = float3(clamp(f0s * f0s * mat.specularLevel * 2.0, 0.0, 1.0));
                float3 specF0 = lerp(dielectricF0, mat.baseColor, mat.metallic);
                float NoV_g = dot(mat.normal, wo);
                float3 specAlb = dlssEnvBRDFApprox2(specF0, mat.roughness * mat.roughness, NoV_g);
                if (mat.coatWeight > 1e-4) {
                    float fc0 = (mat.coatIor - 1.0) / max(mat.coatIor + 1.0, 1e-4);
                    float3 coatAlb = dlssEnvBRDFApprox2(float3(fc0 * fc0), mat.coatRoughness * mat.coatRoughness, NoV_g);
                    specAlb = saturate(specAlb + coatAlb * mat.coatWeight);
                }
                float guideRough = (mat.coatWeight > 0.3) ? min(mat.roughness, mat.coatRoughness) : mat.roughness;

                float4 currClip = mul(gCam.viewProj, float4(hit.pos, 1.0));
                float4 prevClip = mul(gCam.prevViewProj, float4(reconstructPrevPos(hit), 1.0));
                float2 currUv = (currClip.xy / max(abs(currClip.w), 1e-6)) * 0.5 + 0.5;
                float2 prevUv = (prevClip.xy / max(abs(prevClip.w), 1e-6)) * 0.5 + 0.5;
                float2 mv = (prevUv - currUv) * float2(gCam.frameParams.x, gCam.frameParams.y);

                gDiffuseHist[px] = float4(diffAlb, mat.metallic);
                gSpecularHist[px] = float4(mat.normal, clamp(guideRough, 0.005, 1.0));
                gSvgfScratchA[px] = float4(specAlb, 1.0);
                gGbufMotion[px] = float4(mv.x, mv.y, hit.t, 65504.0);
            }
        } else {
            wfSetGuide(st, mat.baseColor, guideNormal);
        }
#if WF_ENABLE_AOVS
        wfShadeFirstSurfaceAovs(fullPx, sampleIdx, hit, mat, st);
#endif
        flags |= 4u; // hitPrimary
        if ((flags & 8u) == 0u) {
            // the window depth of the pixel's first sample (as before M2: the first sample's first real surface)
            if (sampleIdx == 0u) {
                gOutDepth[px] = computeWindowDepth(hit.pos);
            }
            flags |= 8u; // gotFirst
        }
    } else if (!dlssRr && bounce <= 4u && !seenRough && ((flags & 0x2000u) != 0u)) {
        // Cycles-grade OIDN specular-chain guide following: trace through 2-sided lenses/corneas & mirrors
        // until hitting the underlying opaque iris/surface so OIDN keeps refracted eyes & crystal razor-sharp.
        wfSetGuide(st, mat.baseColor, guideNormal);
        if (mat.transmission < 0.95 && mat.roughness >= 0.08) {
            flags &= ~0x2000u;
        }
    }

    float clampIndirect = gCam.orthoParams.z;
    float clampDirect = gCam.orthoParams.w;
    uint numLights = gCam.sceneParams.x;
    uint firstLocal = gPush.p1;
    uint numLocal = (numLights > firstLocal) ? (numLights - firstLocal) : 0u;

    // Emissive surface (with exact MIS when triangle is in the unified Emissive Light Tree!)
    if (any(mat.emission > 0.0)) {
        mat.emission *= layersOver(mat, wo);  // (it glows under its coat and its sheen)
        float mis = 1.0;
        if (bounce > 0u && !lastWasDelta && numLocal > 0u) {
            uint emLi = wfLookupEmissiveLight(hr.instIdx, hr.primIdx);
            if (emLi != 0xFFFFFFFFu) {
                float triArea = max(gLights[emLi].colorArea.w, 1e-8);
                float cosL = max(abs(dot(hit.geomNormal, -rayDir)), 1e-5);
                float lightPdf = (hr.t * hr.t) * emissiveMeshDensity(gLights[emLi], hr.primIdx, hitBary) / max(triArea * cosL, 1e-8);
                bool b0Split = (bounce == 1u) && !lastWasVolume;
                uint maxSplit = wfBounce0MaxSplit(firstLocal);
                float pLocal = wfLightTreePdf(st.originRng.xyz, emLi, numLocal, b0Split, maxSplit);
                float pSelect = b0Split ? pLocal : (pLocal * max(1.0 - wfSunPickProb(firstLocal, numLocal), 1e-6));
                pSelect *= wfNeeOneSel(st, lastWasVolume, false);  // Wave 23 WF_P2_NEE_ONE
                // a fog scatter's continuation: this emitter was the fog NEE's (WF_FOG_IND_PDF)
                mis = lastWasFogInd ? 0.0 : powerHeuristic(lastBsdfPdf, lightPdf * pSelect);
            }
        }
        if (cullLightHit && numLocal > 0u) {
            uint emLiC = wfLookupEmissiveLight(hr.instIdx, hr.primIdx);
            if (emLiC != 0xFFFFFFFFu && lightShadowLinkTag(emLiC) == 0u) mis = 0.0;  // MNEE counted it at bounce 0
        }
        float3 contrib = wfSpRgb(throughput * wfSpE(mat.emission)) * mis;
        // Cycles bounce 0/1 emissive hits (opacity passes are no bounce: wfCyclesBounce) and glass-enclosed filaments use clampDirect
        float emClamp = (wfCyclesBounce(bounce, flags) <= 1u || lastWasDelta) ? clampDirect : clampIndirect;
        if (bounce > 0u && emClamp > 0.0) contrib = clampLightSum(contrib, emClamp);
        if (isFirstRealSurface) {
            wfSetEmit(st, wfGetEmit(st) + wfSanitize(contrib));
        } else {
            wfAddInd(st, wfSanitize(contrib));
        }
        // Rank 10: a grid-volume vertex (bin GUIDE_BIN_VOLUME) learns emitters too; fog marks are skipped inside
        if (bounce > 0u && !lastWasDelta && (!lastWasVolume || wfSlotNormalBin(stIn) == GUIDE_BIN_VOLUME)) {
            wfGuideTrainHit(stIn, rayDir, hr.t, mat.emission, lastBsdfPdf);
        }
#if WF_ENABLE_AOVS
        // the material's light group; the first real surface's own emission is the "emission" AOV
        float3 emA = wfSanitize(contrib) * wfFilterSign(st);
        if (isFirstRealSurface) wfAovAddColor(WF_AOV_EMIT, fullPx, emA);
        wfAovAddLight((gMaterials[hit.materialIdx].texIds2.z >> 8u) & 0xFFFu, !isFirstRealSurface && wfB0Trans(st), fullPx, emA);
#endif
    }

    if ((flags & WF_LAST_RAY) != 0u) {
        st.originRng.w = asfloat(rng);
        st.dirPdfTpFlags.w = flags;
        wfExitPath(slot, st);
        return;
    }

#if WF_ENABLE_CAUSTIC_PHOTONS && (WF_STAGE == 3)
    // Luna M5 Slice D: caustic photon gather at the first rough surface of a camera path (directly, or behind a
    // chain of smooth glass / mirrors: a caustic seen in a mirror). The photons came from point-like lights only
    // and skip the chain MNEE's refraction-only chains (renderer.rs caustic_photon_pass), so this adds paths the
    // path tracer itself never samples. The receiver is the Lambert part of the material.
    if (gCvParams.counts.x > 0u && !seenRough && !lastWasVolume && mat.roughness >= 0.08 && mat.transmission < 0.5) {
        float3 diffAlb = mat.baseColor * (1.0 - mat.metallic) * (1.0 - mat.transmission);
        if (any(diffAlb > 0.0)) {
            float3 nFront = (dot(mat.normal, wo) >= 0.0) ? mat.normal : -mat.normal;
#if WF_SPECTRAL
            // follow-up (d): the map stores linear RGB flux, so its irradiance is an illuminant at the path's
            // wavelengths (wfSpE) and the receiver's albedo a reflectance (wfSpR), as every other RGB input here;
            // the film (wfSpRgb) turns the product back into linear RGB. evalCausticPhotonGather = albedo / pi * E.
            float3 cc = wfSanitize(wfSpRgb(throughput * wfSpR(diffAlb) * wfSpE(evalCausticPhotonIrradiance(hit.pos, nFront) * INV_PI)));
#else
            float3 cc = wfSanitize(throughput * evalCausticPhotonGather(hit.pos, nFront, diffAlb));
#endif
            // Wave 15: caustic light reached the receiver through >= 1 specular bounce: indirect light, so the
            // shot's indirect clamp applies (Cycles' channel sum, as every other contribution here: clampLightSum)
            cc = clampLightSum(cc, clampIndirect);
            // indirect light on the receiver (the diffuse sum, denoised with the rest of its lighting)
            if (any(cc > 0.0)) {
                wfAddInd(st, cc);
#if WF_ENABLE_AOVS
                // (the map keeps no light's name: the group of all that have none)
                wfAovAddLight(WF_LG_REST, !isFirstRealSurface && wfB0Trans(st), fullPx, cc * wfFilterSign(st));
#endif
            }
        }
    }
#endif

    // NEE Shadow Ray Enqueue (Owen-scrambled Sobol QMC + Adaptive K=4 Light Tree Splitting)
    bool hasDome = gCam.domeColorIntensity.w > 0.0;
    bool useRestirDi = false;
    // shadow meta: bit0 = bounce 0, bit1 = odd sample (the adaptive test's even / odd luminance sums)
    uint shadowMeta = (bounce == 0u ? WF_SM_BOUNCE0 : 0u) | (((sampleIdx & 1u) != 0u) ? WF_SM_ODD : 0u)
        | (wfB0Trans(st) ? WF_SM_B0_TRANS : 0u) | (((st.slotPx.y & WF_SPX_FILTER_NEG) != 0u) ? WF_SM_FILTER_NEG : 0u)
        | (WF_SPX_NBIN_NONE << WF_SM_NBIN_SHIFT) | wfMetaDeep(st);
    // Wave 25: Cycles' direct clamp only for NEE from a vertex no bounce came before (wfCyclesBounce): the camera's
    // first surface, also behind opacity passes; a surface seen through a thin-walled pane is a bounce deep
    float cl = (wfCyclesBounce(bounce, flags) == 0u) ? clampDirect : clampIndirect;
    uint dimBase = 2u + bounce * 16u;

#if WF_ENABLE_SSS
    // Unbiased Wavefront Random-Walk SSS: stochastically splits entry specular/surface vs internal random-walk exit
    if (mat.subsurfWeight > 1e-3 && hit.frontFace && mat.metallic < 0.99 && mat.transmission < 0.95) {
        float pSss = clamp(mat.subsurfWeight * (1.0 - mat.metallic) * (1.0 - mat.transmission) * 0.80, 0.0, 0.90);
        float uSss = sobolBurley1D(qmcSample, qmcDimSeed(px, dimBase + 14u, 0x55aau));
        if (uSss < pSss) {
            float3 exP, exNg, exNs, sssW;
            wfRandomWalkSss(hr.instIdx, hit.pos, hit.geomNormal, mat.normal, mat.baseColor, mat.subsurfRadius * mat.subsurfScale, mat.sssG,
                            wo, mat.alpha, mat.ior, rng, exP, exNg, exNs, sssW);
            float NoV = max(dot(mat.normal, wo), 1e-4);
            float f0d = dielectricF0(mat).r;
            float rSpec = dielectricSpecReflectance(NoV, mat.roughness, f0d, dielectricSpecScale(mat));
            float sssScale = (mat.subsurfWeight * (1.0 - mat.metallic) * (1.0 - mat.transmission) * (1.0 - rSpec)) / max(pSss, 1e-5);
            throughput *= wfSpR(layersOver(mat, wo) * sssW) * sssScale;

            hit.pos = exP;
            hit.geomNormal = exNg;
            mat.normal = exNs;
            mat.geomNormal = exNg;
            mat.baseColor = float3(1.0);
            mat.metallic = 0.0;
            mat.specularLevel = 0.0;
            mat.coatWeight = 0.0;
            mat.transmission = 0.0;
            mat.sheenWeight = 0.0;
            mat.subsurfWeight = 0.0;
            mat.sssSuppress = 0.0;
            mat.thinFilmThickness = 0.0;
            mat.translucency = 0.0;
            mat.diffuseRoughness = 0.0;
            wo = exNs; // isotropic exit diffuse hemisphere
        } else {
            mat.sssSuppress = mat.subsurfWeight;
            throughput /= max(1.0 - pSss, 1e-5);
        }
    }
#endif  // WF_ENABLE_SSS

    // Nested Dielectrics (Schmidt & Budge 2002) + Hero-Wavelength Spectral Dispersion
    // Packed into unused upper 16 bits of flags: bits 16..21 = heroWlCode (0=broadband, 1..63=390..700nm),
    // bits 22..26 = activeNestedIorCode, bits 27..31 = bgNestedIorCode
    uint heroWlCode = (flags >> 16u) & 0x3Fu;
    uint activeIorCode = (flags >> 22u) & 0x1Fu;
    uint bgIorCode = (flags >> 27u) & 0x1Fu;
    // the IORs on the two sides of the surface, the view's first (0: air and the material's own)
    float etaI = 0.0;
    float etaT = 0.0;
    uint nextActiveIor = activeIorCode;
    uint nextBgIor = bgIorCode;
    bool isSolidDielectric = (BSDF_TRANSMISSION(mat) && mat.transmission > 0.01 && !mat.isThinWalled && mat.metallic < 0.99);
    bool disperses = isSolidDielectric && mat.dispersionScale > 0.005;
    if (isSolidDielectric) {
        if (disperses && heroWlCode != 0u) mat.ior = dispersiveIor(mat.ior, mat.dispersionScale, mat.dispersionAbbe, wfHeroNm(heroWlCode));
        bool skipInterface = false;
        resolveNestedInterface(hit.frontFace, mat.ior, activeIorCode, bgIorCode, skipInterface, etaI, etaT, nextActiveIor, nextBgIor);
        if (skipInterface) {
            // False overlap interface (lower-priority liquid inside higher-priority glass): there is no surface here, so no
            // light is sampled on it, and the path goes straight through, tinted by baseColor^0.5.
            if (wfCyclesBounce(bounce, flags) >= wfMaxBounces()) {
                st.originRng.w = asfloat(rng);
                st.dirPdfTpFlags.w = flags;
                wfExitPath(slot, st);
                return;
            }
            if (!any(mat.sigmaA > 0.0)) throughput *= wfSpR(sqrt(max(mat.baseColor, float3(1e-4))));  // absorbing: Beer-Lambert
            wfSetMneeCull(st, false);
            uint nextFlags = (flags & 0x0000FFFFu) | ((heroWlCode & 0x3Fu) << 16u) | ((nextActiveIor & 0x1Fu) << 22u) | ((nextBgIor & 0x1Fu) << 27u);
            st.originRng = float4(offsetRay(hit.pos, -hit.geomNormal), asfloat(rng));
            wfSetTp(st, throughput);
            st.dirPdfTpFlags.w = nextFlags;
            st.slotPx.z = packRayCone(propagateRayCone(cone, hr.t, 0.0));
            wfContinuePath(slot, st);
            return;
        }
    }

    // The BSDF's view-dependent half, shared by every NEE light sample and the bounce sample below.
    BsdfViewData bview = prepareBsdfView(mat, wo, hit.frontFace, etaI, etaT);
    // M4 path guiding (bounce >= 1, rough reflection-only lobes): one-sample MIS between the BSDF and the cell's
    // vMF mixture (beta <= 0.5); NEE weighs its light samples against the same mixture pdf
    bool gEligible = (bounce >= 1u) && wfGuideEligible(mat, hit);
    GuideQuery gq = wfGuideNone();
    float gBeta = 0.0;
    if (gEligible) {
        gq = guideLookup(hit.pos, hit.geomNormal);
        // Rank 10 product guiding: diffuse-dominated lobes sample the guide times the cosine (exact mixture pdf,
        // used by the bounce and by NEE's MIS alike)
        if (mat.metallic < 0.5 || mat.roughness >= 0.5) guideProductCosine(gq, mat.normal);
        gBeta = guideBeta(gq, mat.roughness, false);
    }
    uint trainBin = (gEligible && wfGuideTraining()) ? guideNormalBin(hit.geomNormal) : WF_SPX_NBIN_NONE;
    // Wave 6: the vertex the ray left (guided-eligible, a sampled non-delta bounce) learns this vertex's direct light
    // as indirect light along its bounce direction. Not after an SSS walk moved the vertex (hit.pos != the ray's end).
    WfGuideProp gProp = wfGuidePropNone();
    {
        uint prevBin = wfSlotNormalBin(stIn);
        // Rank 10: a volume scatter vertex (bin GUIDE_BIN_VOLUME) learns this vertex's direct light the same way; a fog
        // vertex's pdf comes back from its mark (WF_FOG_PDF_SCALE)
        bool propSurf = prevBin < 6u && !lastWasVolume;
        bool propVol = prevBin == GUIDE_BIN_VOLUME && lastWasVolume;
        if ((propSurf || propVol) && bounce > 0u && !lastWasDelta && wfGuideTraining() && all(hit.pos == hitPosIn)) {
            gProp.pos = stIn.originRng.xyz;
            gProp.dir = rayDir;
            gProp.dist = hr.t;
            gProp.pdf = lastWasFogInd ? lastBsdfPdf / WF_FOG_PDF_SCALE : lastBsdfPdf;
            gProp.bin = prevBin;
        }
    }
    // Wave 12: no BSDF ray leaves this vertex: the path has scattered as often as it may, or every lobe it can sample is
    // past its kind's limit. The lights are then the shadow rays' alone (no MIS), and the path ends below. Where only
    // some of the lobes are, a ray off one of those goes on to the next surface (WF_LAST_RAY).
    bool furnace = (gCam.sceneParams.z & 1u) != 0u;
    bool pastDiffuse = !furnace && wfDiffuseCount(st) >= wfMaxDiffuse() && wfMaxDiffuse() < WF_COUNT_BITS;
    bool pastGlossy = !furnace && wfGlossyCount(st) >= wfMaxGlossy() && wfMaxGlossy() < WF_COUNT_BITS;
    bool pastTransmission = !furnace && wfTransmissionCount(st) >= wfMaxTransmission() && wfMaxTransmission() < WF_COUNT_BITS;
    bool noBsdfRay = wfCyclesBounce(bounce, flags) >= wfMaxBounces()
        || (pastDiffuse && pastGlossy
            && (pastTransmission || (!mat.isHair && !(bview.pTrans > 0.0) && !BSDF_TRANSLUCENT(mat))));
    // Wave 23 WF_P2_NEE_ONE: a deep vertex of a scene with analytic lights and a dome takes one NEE pick
    bool neeOne = ((gPush.p2 & WF_P2_NEE_ONE) != 0u) && (bounce >= WF_NEE_ONE_BOUNCE) && hasDome
        && (firstLocal > 0u || numLocal > 0u);
    // Wave 15: the fibre this hair hit lies on (NEE and the bounce below start past it); nothing for other surfaces
    if (mat.isHair) {
        wfHairFiberSetup(hit);
#if RT_ENABLE_EXT_BSDF && RT_ENABLE_HAIR
        // Wave 21: Chiang's h from the ray's offset across the round fibre, as Cycles (wfHairRoundNormal)
        mat.normal = wfHairRoundNormal(hit, wo, mat.normal);
#endif
    } else {
        gWfHairFiber = false;
    }
    bool isMneeReceiver = !seenRough && !lastWasVolume && (bounce <= 4u)
        && !(mat.transmission >= 0.95 && mat.roughness < 0.08);
    wfEmitNeeShadow(px, qmcSample, fullPx, bounce, hit.pos, hit.geomNormal, wo, mat, bview, shadowMeta, hit.instanceIdx, firstLocal, numLocal, hasDome, useRestirDi, throughput, cl, hit.isShadowCatcher, gq, gBeta, trainBin, gProp, mneeGlass, isMneeReceiver, noBsdfRay, neeOne, rng, st);

    // Sample next bounce direction
    if (noBsdfRay) {
        st.originRng.w = asfloat(rng);
        st.dirPdfTpFlags.w = flags;
        wfExitPath(slot, st);
        return;
    }

    // A dispersive glass that meets a path with no wavelength yet picks one for the bounce (the light above was the whole
    // spectrum's); its IOR changes the Fresnel terms.
    if (disperses && heroWlCode == 0u) {
#if WF_SPECTRAL
        // Rank 12: the path's hero wavelength refracts; the other three cannot follow its direction, so they end
        // here and the hero carries their share (pbrt-v4 TerminateSecondary: pdf 1/4 of before, weight x 4).
        // heroWlCode != 0 marks the path as terminated (flags bits 16..21, unused for anything else here).
        throughput = float4(throughput.x * 4.0, 0.0, 0.0, 0.0);
        heroWlCode = 1u;
#else
        float uWl = sobolBurley1D(qmcSample, qmcDimSeed(px, dimBase + 15u, 0x51a7u));
        heroWlCode = 1u + min(uint(uWl * 63.0), 62u);
        throughput *= spectralRgbWeight(heroCodeToWlNm(heroWlCode));
#endif
        mat.ior = dispersiveIor(mat.ior, mat.dispersionScale, mat.dispersionAbbe, wfHeroNm(heroWlCode));
        bool unused;
        resolveNestedInterface(hit.frontFace, mat.ior, activeIorCode, bgIorCode, unused, etaI, etaT, nextActiveIor, nextBgIor);
        bview = wfDispersedView(mat, wo, hit.frontFace, etaI, etaT);
    }

    float uBsdfSel = sobolBurley1D(qmcSample, qmcDimSeed(px, dimBase + 11u, 0x7777u));
    float2 uBsdfDir = sobolBurley2D(qmcSample, qmcDimSeed(px, dimBase + 12u, 0x8888u));
    BsdfSample bs;
    float unguidedPdf;  // Cycles' min_ray_pdf takes the BSDF's own pdf (unguided_bsdf_pdf), not the guide mix
    // one-sample MIS: the guide with probability beta, else the BSDF (the one place of the kernel that samples it);
    // either way pdf = the exact mixture
    if (gBeta > 0.0 && guidePickGuide(gBeta, uBsdfSel)) {
        bs = wfGuidedBsdfSample(mat, bview, wo, hit.geomNormal, sampleVmfGuide(gq, float3(uBsdfSel, uBsdfDir)), gq, gBeta);
        unguidedPdf = bs.pdf;  // the mixture pdf (the guide only takes rough reflection lobes: close to the BSDF's)
    } else {
        bs = sampleBsdfV(mat, bview, wo, rng, uBsdfSel, uBsdfDir);
        unguidedPdf = bs.pdf;
        if (gBeta > 0.0 && bs.pdf > 1e-7 && !bs.isTransmission && !bs.isDiffuseTrans) {
            float pMix = guideMixPdf(bs.pdf, pdfVmfGuide(gq, bs.wi), gBeta);
            bs.weight *= bs.pdf / max(pMix, 1e-12);
            bs.pdf = pMix;
        }
    }
    // A reflection never leaves through the geometric back side (Cycles: bsdf_sample zeroes a reflection with
    // dot(Ng, wi) <= 0), whatever lobe or the guide sampled it: on a single-sided wall it would reach the sky behind.
    bool wfReflBelowNg = !bs.isTransmission && !bs.isDiffuseTrans && !mat.isHair && dot(bs.wi, hit.geomNormal) <= 0.0;
    if (bs.pdf <= 1e-7 || all(bs.weight <= 0.0) || wfReflBelowNg) {
        st.originRng.w = asfloat(rng);
        st.dirPdfTpFlags.w = flags;
        wfExitPath(slot, st);
        return;
    }

    if (isFirstRealSurface) {
        wfSetB0Frac(st, bs.diffFrac);
        st.guideEmit.x = bs.isTransmission ? (st.guideEmit.x | WF_GE_B0_TRANS) : (st.guideEmit.x & ~WF_GE_B0_TRANS);
    }

    // The scatter counts against its own kind's limit, as Cycles' path_state_next: through the surface (glass, a
    // translucent sheet, a fibre's TT), off a glossy lobe, or off a matte one
    uint nextKind = (bs.isTransmission || bs.isDiffuseTrans || bs.noDgBudget) ? WF_KIND_TRANSMISSION
        : (bs.isGlossy ? WF_KIND_GLOSSY : WF_KIND_DIFFUSE);
    bool lastRay = false;
    if (nextKind == WF_KIND_TRANSMISSION) {
        lastRay = pastTransmission;
        if (wfTransmissionCount(st) < WF_COUNT_BITS) st.guideEmit.w += 1u;
    } else if (nextKind == WF_KIND_GLOSSY) {
        lastRay = pastGlossy;
        if (wfGlossyCount(st) < WF_COUNT_BITS) st.guideEmit.z += 1u;
    } else {
        lastRay = pastDiffuse;
        if (wfDiffuseCount(st) < WF_COUNT_BITS) st.slotPx.w += 1u;
    }

    throughput *= wfSpWeight(mat, bs.weight, bs.diffFrac, dot(mat.normal, wo));
    // Wave 24: diffuse / glossy bounces from bounce 2; transmission and near-mirror bounces (fluted
    // crystal, an eye's cornea: throughput ~1, so p ~1 anyway) from bounce 4
    bool rrDeltaLike = bs.isTransmission || (bs.isSpecular && mat.roughness < 0.08);
    uint rrStart = rrDeltaLike ? 4u : 2u;
    if (bounce >= rrStart) {
        // Wave 12 variance: Cycles' survival probability, min(sqrt(max |throughput|), 1) (integrator/path_state.h
        // path_state_continuation_probability). The old clamp(max, 0.05, 0.95) killed ~80 % of a Cornell box's
        // 4+-bounce paths (throughput ~0.2 there) and weighted the survivors x5, and cut 5 % of even full-strength
        // paths: most of the indirect noise per sample on diffuse interiors.
        float pSurvive = clamp(sqrt(wfSpMax(throughput)), 0.05, 1.0);
        float uRr = sobolBurley1D(qmcSample, qmcDimSeed(px, dimBase + 13u, 0x9999u));
        if (uRr > pSurvive) {
            st.originRng.w = asfloat(rng);
            st.dirPdfTpFlags.w = flags;
            wfExitPath(slot, st);
            return;
        }
        throughput /= pSurvive;
    }

    bool nextSpec = bs.isSpecular || bs.isTransmission;
    bool nextDelta = (bs.isTransmission || mat.transmission >= 0.95) && (mat.roughness < 0.08);
    // Preserve direct-camera chain (0x4000) across thin-walled sheets & transparent opacity passes
    // (solid thick glass follows Cycles's sample_clamp_indirect on bounce >= 2 using exact (R+G+B)/3 clamping)
    bool nextSeenRough = seenRough || !bs.isSpecular || mat.isHair;
    bool nextThinTrans = !nextSeenRough && bs.isTransmission && mat.isThinWalled && (isFirstRealSurface || ((flags & 0x4000u) != 0u));
    bool keepGuide = (!dlssRr && !nextSeenRough && bounce <= 3u && nextSpec && (mat.roughness < 0.08 || mat.transmission >= 0.95))
        && ((bounce == 0u) || ((flags & 0x2000u) != 0u));
    uint outActiveIor = (isSolidDielectric && bs.isTransmission) ? nextActiveIor : activeIorCode;
    uint outBgIor = (isSolidDielectric && bs.isTransmission) ? nextBgIor : bgIorCode;
    bool nestedDomeOn = (bounce >= 1u && hasDome && ((gCam.aovFlags.x & (1u | 4u | 128u)) == 1u));
    bool startMneeCull = isMneeReceiver && !bs.isSpecular && !bs.isTransmission
        && ((wfMneeReceiverActive() && (firstLocal + numLocal) > 0u) || nestedDomeOn);
    bool contMneeCull = mneeGlass && bs.isTransmission;
    bool mneeNext = startMneeCull || contMneeCull;
    bool nextMneeCrossed = contMneeCull;
    bool nextDomeGlassCull = startMneeCull ? nestedDomeOn : (contMneeCull && domeGlassCull);
    uint bit2000 = nextSeenRough ? (nextMneeCrossed ? 0x2000u : 0u) : (keepGuide ? 0x2000u : 0u);
    uint bit4000 = nextSeenRough ? (nextDomeGlassCull ? 0x4000u : 0u) : (nextThinTrans ? 0x4000u : 0u);
    flags = (flags & 0x000001FDu) | (lastRay ? WF_LAST_RAY : 0u) | (nextSpec ? 2u : 0u) | (nextDelta ? 0x1000u : 0u) | bit2000 | bit4000 | (nextSeenRough ? 0x8000u : 0u)
        | ((heroWlCode & 0x3Fu) << 16u) | ((outActiveIor & 0x1Fu) << 22u) | ((outBgIor & 0x1Fu) << 27u);
    float3 nextOrig = offsetRay(hit.pos, (bs.isTransmission || bs.isDiffuseTrans || mat.isHair) ? ((dot(bs.wi, hit.geomNormal) < 0.0) ? -hit.geomNormal : hit.geomNormal) : hit.geomNormal);
    if (mat.isHair) {
        // Wave 15: a hair bounce into its own fibre (TT) leaves from the far side of the fibre (wfHairFiberSetup)
        float tEx = wfHairExitT(hit.pos, bs.wi);
        if (tEx > 0.0) nextOrig = offsetRay(hit.pos + bs.wi * tEx, bs.wi);
    }
    // Cycles' transparent_roughness_threshold, 0.1
    if (!(bs.isTransmission && mat.roughness <= 0.1) || mat.isHair) st.slotPx.y &= ~WF_SPX_FILM_GLASS;
    // Wave 12 WF_MNEE_CULL: bounce 0 starts the chain when its analytic NEE went through MNEE (wfEmitNeeShadow ran:
    // not smooth glass itself, a light to sample) and this bounce is a rough (non-specular) reflection: MNEE weighs
    // the receiver BSDF on the straight shadow ray, right for a diffuse / rough lobe but ~0 for a sharp one, so a
    // mirror's or glossy floor's specular bounce through the glass (a light seen through glass in a mirror) stays
    // the BSDF's. A chain glass vertex keeps the bit only by refracting (MNEE's chains are refraction-only: a
    // reflection inside the glass is a path MNEE never finds, so the BSDF keeps it).
    wfSetMneeCull(st, mneeNext);

    st.originRng = float4(nextOrig, asfloat(rng));
    st.dirPdfTpFlags = uint4(wfPackOct(bs.wi), wfPackPdfBlur(bs.pdf, wfPathBlurAlpha(st), unguidedPdf),
                             packHalf2(throughput.rg), flags);
    wfSetTp(st, throughput);
    wfSetKind(st, nextKind);
    wfSetNeeOne(st, neeOne);  // Wave 23: the BSDF-hit MIS of this ray's light (wfNeeOneSel) matches this NEE
    // Wave 18 Beer-Lambert medium: refracting into an absorbing solid makes it the path's medium; refracting out of
    // the medium leaves it (a clear solid entered or left inside the medium keeps it: a glass inside the water)
    if (isSolidDielectric && bs.isTransmission) {
        uint curMedium = wfGetMedium(st);
        uint thisMedium = hit.materialIdx + 1u;
        if (hit.frontFace) {
            // an absorbing or (OpenPBR transmission_scatter) scattering solid
            bool tracked = any(mat.sigmaA > 0.0) || any(gMaterials[hit.materialIdx].sigmaS.rgb > 0.0);
            if (tracked && thisMedium <= WF_MEDIUM_MAX) wfSetMedium(st, thisMedium);
        } else if (curMedium == thisMedium) {
            wfSetMedium(st, WF_MEDIUM_NONE);
        }
    }
    wfSetSlotNormalBin(st, bs.isTransmission ? WF_SPX_NBIN_NONE : trainBin);

    // The cone leaves the hit with the surface's curvature spread (reflection turns twice the normal, refraction
    // by 1 - etaI / etaT) plus the sampled lobe's spread (RTG II): diffuse bounces filter textures hard.
    float etaRatio = hit.frontFace ? (1.0 / max(mat.ior, 1e-3)) : max(mat.ior, 1e-3);
    float lobeScale = bs.isTransmission ? (1.0 - etaRatio) : 2.0;
    float spread = curvatureSpreadAngle(triCurv, coneW, lobeScale)
        + bsdfConeSpread(mat.roughness, (bs.isSpecular || bs.isTransmission) ? 1.0 : 0.0);
    st.slotPx.z = packRayCone(propagateRayCone(cone, hr.t, spread));
    wfContinuePath(slot, st);
}

// The hit triangle's ray-cone terms (RTG I / II): its UV-to-world area ratio (texture LOD) and mean curvature (cone
// spread at the bounce), from the three world-space vertices.
void wfTriConeData(uint instIdx, uint primIdx, out float triUvAreaLog2, out float curvature) {
    GpuInstance inst = gInstances[instIdx];
    if (instIsCurves(inst)) {
        // a curve segment: one face of the 3-sided tube around it (curves.rs tubes), a third of the way round in u and
        // the segment's part of the strand in v
        GpuCurveSegment s = cvLoad(gCvSegments, instCurveBase(inst), primIdx);
        float4 A, B;
        float3 T, Tb, x, y;
        cvSegmentAt(s, 0.0, A, T);
        cvSegmentAt(s, 1.0, B, Tb);
        buildOnb(T, x, y);
        float3 side = -0.5 * x + 0.8660254 * y;
        float3 m0 = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, x);
        float3 m1 = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, side);
        float3 q0 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, A.xyz + x * A.w);
        float3 q1 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, A.xyz + side * A.w);
        float3 q2 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, B.xyz + side * B.w);
        float2 range = cvStrandRange(s.flags);
        triUvAreaLog2 = computeTriUvAreaRatio(q0, q1, q2, float2(0.0, range.x), float2(1.0 / 3.0, range.x),
                                              float2(1.0 / 3.0, range.y));
        curvature = triCurvatureEstimate(q0, q1, q2, m0, m1, m1);
        return;
    }
    uint i0 = gIndices[inst.indexOffset + primIdx * 3u + 0u];
    uint i1 = gIndices[inst.indexOffset + primIdx * 3u + 1u];
    uint i2 = gIndices[inst.indexOffset + primIdx * 3u + 2u];
    GpuVertex v0 = gVertices[inst.vertexOffset + i0];
    GpuVertex v1 = gVertices[inst.vertexOffset + i1];
    GpuVertex v2 = gVertices[inst.vertexOffset + i2];
    float3 p0 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v0.pos);
    float3 p1 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v1.pos);
    float3 p2 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v2.pos);
    float3 n0 = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, unpackVertexNormal(v0.normalOct));
    float3 n1 = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, unpackVertexNormal(v1.normalOct));
    float3 n2 = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, unpackVertexNormal(v2.normalOct));
    triUvAreaLog2 = computeTriUvAreaRatio(p0, p1, p2, v0.uv0, v1.uv0, v2.uv0);
    curvature = triCurvatureEstimate(p0, p1, p2, n0, n1, n2);
}

#if !WF_SER
[shader("compute")]
[numthreads(64, 1, 1)]
void csWfShade(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    wfShadeOne(tid.x);
    if (wfLastUnits(gtid.x, WFC_DONE_SHADE, gWfCounters[WFC_SHADE_GROUPS], 64u)) {
        wfShadeEpilogue();
    }
}
#endif
#endif

#if (WF_STAGE == 3) && WF_SER
// LUNA-NEXT rank 3: the shade kernel as a raygen launch with hardware Shader Execution Reordering
// (VK_EXT_ray_tracing_invocation_reorder; Karma XPU / Cycles' OptiX SER). The queues reach shade in ray-sort order
// (Morton, for traversal coherence), so neighbouring threads hit different materials; ReorderThread regroups the
// launch's threads by a hint (the hit's material, then its lobe class) before the shading body runs, so a warp runs
// one material's code and texture set instead of diverging over many. Nothing else changes: the same wfShadeOne, the
// same queues, the same epilogue (counted per thread). The hint only moves threads between warps: every thread
// shades its own hit as before, so the picture is the same.
// SPV_EXT_shader_invocation_reorder's OpReorderThreadWithHintEXT, written out (the EXT opcode, not the NV one).
void wfSerReorder(uint hint, uint bits) {
    spirv_asm {
        OpExtension "SPV_EXT_shader_invocation_reorder";
        OpCapability ShaderInvocationReorderEXT;
        OpReorderThreadWithHintEXT $hint $bits;
    };
}

// The reorder hint of queue entry i: material index (low 12 bits) over a lobe class (bits 12..13: transmissive,
// smooth metal, glossy, rough), 14 bits used. Entries past the queue's count (the simple queue's launch is
// >= 1 wide) hint 0x3FFF: they group apart and exit at once.
static const uint WF_SER_HINT_BITS = 14u;
uint wfSerHint(uint i) {
    uint qCnt;
    uint slot = wfShadeSlot(i, qCnt);
    if (i >= qCnt) return (1u << WF_SER_HINT_BITS) - 1u;
    uint matIdx = gInstances[gWfHits[slot].instIdx].materialIndex;
    GpuMaterial m = gMaterials[matIdx];
    float rough = m.roughMetalIorSpec.x;
    uint lobe = (m.coatParams.w > 0.5) ? 3u : ((m.roughMetalIorSpec.y > 0.5 && rough < 0.2) ? 2u : ((rough < 0.35) ? 1u : 0u));
    return (lobe << 12u) | (matIdx & 0xFFFu);
}

[shader("raygeneration")]
void rgWfShade() {
    uint i = DispatchRaysIndex().x;
    wfSerReorder(wfSerHint(i), WF_SER_HINT_BITS);
    wfShadeOne(i);
    // the per-thread form of the last-group epilogue: every invocation counts itself done; the last one runs it
    DeviceMemoryBarrier();
    uint prev = 0u;
    InterlockedAdd(gWfCounters[WFC_DONE_SHADE], 1u, prev);
    if (prev + 1u >= max(gWfCounters[WFC_SHADE_GROUPS], 1u)) {
        DeviceMemoryBarrier();
        wfSetCounter(WFC_DONE_SHADE, 0u);
        wfShadeEpilogue();
    }
}
#endif

#if WF_STAGE == 3
// The step's last shade thread: the shade queues are consumed; launch shadow, exit and the next refill.
void wfShadeEpilogue() {
    {
        wfSetCounter(WFC_SIMPLE, 0u);
        wfSetCounter(WFC_SVM, 0u);
        wfSetCounter(WFC_EXT, 0u);
        wfSetCounter(WFC_SVM_HAIR, 0u);
        uint su = min(wfReadCounter(WFC_SHADOW), gPush.shadowCapU);
        uint sm = min(wfReadCounter(WFC_SHADOW_M), gPush.shadowCapM);
        wfSetCounter(WFC_SHADOW, su);
        wfSetCounter(WFC_SHADOW_M, sm);
        wfWriteArgs(WFC_ARGS_SHADOW, (su + 63u) >> 6u);
        wfWriteArgs(WFC_ARGS_SHADOW_M, (sm + 63u) >> 6u);
        uint e = (gPush.p2 >> 8u) & 1u;
        uint ex = wfReadCounter(WFC_EXITQ0 + e);
        wfWriteArgs(WFC_ARGS_EXIT, (ex + 63u) >> 6u);
        uint work = wfReadCounter(WFC_WORK_TOTAL);
        uint cursor = wfReadCounter(WFC_CURSOR);
        uint live = wfReadCounter(WFC_RAYQ0 + (1u - (gPush.p2 & 1u)));
        uint left = (cursor < work) ? (work - cursor) : 0u;
        // the next step's refill: one thread per freed slot, only while work is left (>= 1 group: its epilogue
        // writes the intersect args)
        wfWriteArgs(WFC_ARGS_REFILL, max((min(ex, left) + 63u) >> 6u, 1u));
        wfSetCounter(WFC_STATUS + 0u, ((live > 0u) || (left > 0u)) ? 1u : 0u);
        wfSetCounter(WFC_STATUS + 1u, work);
        wfSetCounter(WFC_STATUS + 2u, min(cursor, work));
        // Promote shadowed pending guiding slots from the previous step's csWfShadow [2] to the barrier-safe
        // pop list [1] when [1] is empty so csWfShadow can reuse them too.
        uint guideReady = 0u;
        InterlockedOr(gGuideSampleCount[1], 0u, guideReady);
        if (guideReady == 0u) {
            uint guideFreed = 0u;
            InterlockedExchange(gGuideSampleCount[2], 0u, guideFreed);
            if (guideFreed != 0u) {
                uint prevReady = 0u;
                InterlockedExchange(gGuideSampleCount[1], guideFreed, prevReady);
            }
        }
    }
}
#endif



// =====================================================================
// STAGE 4: Fused Shadow Rays — every light, every bounce, one queue (+ the MNEE queue); FP32 atomic adds
//   p1: 0 = the fused queue (gWfShadows[0, shadowCapU)), 1 = the MNEE queue (after it)
// =====================================================================
#if WF_STAGE == 4
// One shadow segment's transmittance through the fog and grid volumes: ratio tracking up to 200 m with the media kernels,
// the fog's optical depth without.
float wfShadowSegTr(float3 o, float3 d, float t, inout uint mRng) {
#if WF_SHADOW_MEDIA
    return evalMediaTransmittanceRatio(o, d, min(t, 200.0), mRng);
#else
    if (gCam.fogParams0.w > 1e-6) return exp(-evalFogOpticalDepth(o, d, min(t, 200.0)));
    return 1.0;
#endif
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csWfShadow(uint3 tid : SV_DispatchThreadID) {
    bool mneeQ = (gPush.p1 != 0u);
    uint cnt = mneeQ ? min(gWfCounters[WFC_SHADOW_M], gPush.shadowCapM) : min(gWfCounters[WFC_SHADOW], gPush.shadowCapU);
    if (tid.x >= cnt) return;

    WfShadowRay sr = gWfShadows[(mneeQ ? gPush.shadowCapU : 0u) + tid.x];
    float3 sDir = wfUnpackOct(sr.dirRngPxMeta.x);
    uint fullPx = sr.dirRngPxMeta.z;
    uint meta = sr.dirRngPxMeta.w;
    bool guideProp = (meta & WF_SM_GUIDE_PROP) != 0u;
    // Wave 6: a ray carrying a pending training sample index takes its glass rng from a hash of it (uniform, [0, 1))
    uint linkTag = sr.radAB.w & WF_SR_LINK_MASK;
    float glassRng = linkTag != 0u
        ? float(pcgHash(sr.dirRngPxMeta.x ^ asuint(sr.originTmax.x) ^ (fullPx * 0x9E3779B9u)) >> 8u) * (1.0 / 16777216.0)
        : guideProp
        ? float(pcgHash(sr.dirRngPxMeta.y ^ (fullPx * 0x9E3779B9u) ^ 0x6A09E667u) >> 8u) * (1.0 / 16777216.0)
        : asfloat(sr.dirRngPxMeta.y);
    bool isBounce0 = (meta & WF_SM_BOUNCE0) != 0u;
    bool nestedDome = (meta & WF_SM_NESTED_DOME) != 0u;
    float traceGlassRng = nestedDome ? -2.0 : glassRng;
    float3 radDiff, radSpec;
    wfUnpackRadAB(sr.radAB, radDiff, radSpec);

    float3 visWeight = float3(1.0);
    // Spectral visibility: transparent / thin-walled glass panes attenuate (and tint) the light, not block it
    uint visCode = 0u;
#if WF_SPECTRAL
    // Luna (e): the ray's light at its path's wavelengths (its side record) times what the glass on the way lets
    // through at each of them; spTot is the light the film gets (RGB, diffuse + specular), visWeight the RGB
    // visibility the caustic, guiding and block logic below keep reading
    uint4 spRec = gWfShadowSpec[(mneeQ ? gPush.shadowCapU : 0u) + tid.x];
    specBeginU(asfloat(spRec.z));
    float4 radSp = float4(unpackHalf2(spRec.x), unpackHalf2(spRec.y));
    float4 visSp = traceVisibilitySpectral4(sr.originTmax.xyz, sDir, 1e-4, sr.originTmax.w, traceGlassRng, linkTag, visCode, visWeight);
    float3 spTot = wfSpRgb(radSp * visSp);
#else
    visWeight = traceVisibilitySpectral(sr.originTmax.xyz, sDir, 1e-4, sr.originTmax.w, traceGlassRng, linkTag, visCode);
#endif
    if (visCode != 0u) visWeight = float3(0.0);
    // Shadow linking: what the light passes through because it isn't named still stops the path's own ray, so there the
    // light's sample is the only one and counts whole; elsewhere the two share (its MIS weight).
    if (linkTag != 0u && !gShadowPassed) {
        float share = asfloat(sr.dirRngPxMeta.y);
        radDiff *= share;
        radSpec *= share;
#if WF_SPECTRAL
        spTot *= share;
#endif
    }
    // The light that reaches this point through smooth glass and off mirrors instead (caustics_vcm.slang), on the MNEE
    // queue. With SMS every receiver -> caustic glass -> light chain to the same light point, on the line or off it, on top
    // of what the straight ray sees (the path tracer culls them all: WF_MNEE_CULL); without it MNEE's chain (Hanika 2015),
    // where smooth solid glass blocked the straight ray (visCode 2).
#if WF_ENABLE_MNEE
    float3 chainW = float3(0.0);
    CvMneeResult chain = cvMneeResultNone();
    if (mneeQ && (gCam.aovFlags.x & 4u) == 0u && any(radDiff + radSpec > 0.0) && (cvSmsOn() || visCode == 2u)) {
        chainW = evalSpecularChains(sr.originTmax.xyz, sDir, sr.originTmax.w, glassRng, cvSmsOn(), (meta & WF_SM_PHOTON_LIGHT) != 0u, chain);
        if (!chain.valid) chainW = float3(0.0);
    }
#endif

    // The fog and the 3D grid volumes on the way (ratio tracking up to 200 m, M4; the fog's optical depth without media):
    // the straight ray's, and on a chain that of its real segments in air (Wave 8, ATELIER #4): last glass vertex -> light,
    // receiver -> first glass vertex; none inside the glass
    float fogTr = 1.0;
    if (gCam.fogParams0.w > 1e-6 || gCam.fogParams1.z > 0.5) {
        uint mRng = asuint(glassRng) ^ (fullPx * 0x9E3779B9u);
#if WF_ENABLE_MNEE
        float chainTr = 1.0;
        [loop]
        for (uint seg = 0u; seg < 3u; ++seg) {
            if (!any((seg == 0u ? visWeight : chainW) > 0.0)) continue;
            float3 o = sr.originTmax.xyz;
            float3 d = sDir;
            float t = sr.originTmax.w;
            if (seg == 1u) {
                if (t <= 1e10) {
                    float3 to = o + d * t - chain.lastPos;
                    t = length(to);
                    d = normalize(to);
                }
                o = chain.lastPos;
            } else if (seg == 2u) {
                d = chain.dirToFirst;
                t = chain.firstDist;
            }
            float tr = wfShadowSegTr(o, d, t, mRng);
            if (seg == 0u) fogTr = tr;
            else chainTr *= tr;
        }
        chainW *= chainTr;
        if (!any(visWeight > 0.0)) fogTr = chainTr;
        else visWeight *= fogTr;
#else
        fogTr = wfShadowSegTr(sr.originTmax.xyz, sDir, sr.originTmax.w, mRng);
        visWeight *= fogTr;
#endif
    }
#if WF_SPECTRAL
    // the straight part spectral, a chain's (solved at its own hero wavelength) as RGB weights
    spTot *= fogTr;
#endif
#if WF_ENABLE_MNEE
    visWeight += chainW;
#if WF_SPECTRAL
    spTot += (radDiff + radSpec) * chainW;
#endif
#endif
    if (!any(visWeight > 0.0)) {
        if (guideProp) guidePushFreeSlot(2u, sr.dirRngPxMeta.y);
#if WF_ENABLE_AOVS
        // the sample's shadow-catcher probe is in shadow: its catcher value drops from 1 (exit adds it) to 0.25
        uint pdsSlot = wfAovSlot(WF_AOV_PDS);
        if ((meta & WF_SM_SC_PROBE) != 0u && pdsSlot != WF_AOV_NONE) {
            wfAovAtomicAdd(wfAovBase(pdsSlot, fullPx) + 3u, -0.75);
        }
#endif
        return;
    }

    // Wave 6: the previous guided vertex's pending sample becomes real, scaled by what reaches this vertex
    if (guideProp && sr.dirRngPxMeta.y < gGuide.misc.x) {
        uint pIdx = sr.dirRngPxMeta.y;
        float pend = -asfloat(gGuideSamples[pIdx].data.z);
        float vis = luma(max(visWeight, float3(0.0)));
        float lo = pend * vis;
        if (lo > 0.0 && !isinf(lo)) gGuideSamples[pIdx].data.z = asuint(lo);
        else guidePushFreeSlot(2u, pIdx);
    }

    // M4 guiding: an unoccluded NEE ray from a guided-eligible vertex is a training sample (Le / light pdf)
    uint trainBin = (meta >> WF_SM_NBIN_SHIFT) & 7u;
    if (trainBin <= GUIDE_BIN_VOLUME && (meta >> 16u) != 0u) {
        float tw = f16tof32(meta >> 16u) * fogTr;
        guideAppendTrainSample(guidePackTrainSampleBin(sr.originTmax.xyz, trainBin, sDir,
                                                       min(sr.originTmax.w, GUIDE_FAR), tw, 1.0));
    }

    // M4: a sample whose pixel-filter weight is negative (Mitchell) subtracts
    float fsign = ((meta & WF_SM_FILTER_NEG) != 0u) ? -1.0 : 1.0;
#if WF_SPECTRAL
    // Luna (e): the film's light split into the diffuse / specular sums by the RGB contribution's own parts
    float3 dFrac = radDiff / max(radDiff + radSpec, float3(1e-20));
    float3 d = wfSanitize(spTot * dFrac) * fsign;
    float3 s = wfSanitize(spTot * (1.0 - dFrac)) * fsign;
#else
    float3 d = wfSanitize(radDiff * visWeight) * fsign;
    float3 s = wfSanitize(radSpec * visWeight) * fsign;
#endif
    uint sb = fullPx * WF_SUM_STRIDE;
    wfAddDiffSpec(sb, d, s);
    float lum = ((gPush.p2 & WF_P2_NO_LUM) != 0u) ? 0.0 : (wfOutLum((d + s) * fsign) * fsign);
    if (lum != 0.0) {
        wfAtomicAddF(sb + (((meta & WF_SM_ODD) != 0u) ? WF_SUM_LUM_O : WF_SUM_LUM_E), lum);
    }
#if WF_ENABLE_AOVS
    wfDeepAddColor(fullPx, (meta >> WF_SM_DEEP_SHIFT) & 15u, d + s);
    {
        uint lgIdx = sr.radAB.w >> 20u;
        bool vol = (meta & WF_SM_VOLUME) != 0u;
        bool b0T = (meta & WF_SM_B0_TRANS) != 0u;
        float3 tot = (d + s);
        // bounce-0 NEE: its diffuse part is "diffuseDirect"; a volume vertex's light is "volume"
        if (vol) {
            if (isBounce0 || !b0T) wfAovAddColor(WF_AOV_VOL, fullPx, tot);
            wfAovAddLight(lgIdx, !isBounce0 && b0T, fullPx, tot);
        } else {
            if (isBounce0) wfAovAddColor(WF_AOV_DIFF_DIRECT, fullPx, d);
            wfAovAddLight(lgIdx, !isBounce0 && b0T, fullPx, tot);
        }
    }
#endif
}
#endif

// =====================================================================
// STAGE 5: Path Exit — a path that ended this step adds its own radiance (the shadow rays add theirs) and its
// sample's alpha / guides to the pixel's sums. Its slot stays in the exit queue: the next step's refill reuses it.
// =====================================================================
#if WF_STAGE == 5
[shader("compute")]
[numthreads(64, 1, 1)]
void csWfExit(uint3 tid : SV_DispatchThreadID) {
    uint e = (gPush.p2 >> 8u) & 1u;
    if (tid.x >= gWfCounters[WFC_EXITQ0 + e]) return;
    uint slot = gWfQueues[(4u + e) * gPush.poolSize + tid.x];
    WfPathState st = wfLoadState(slot);
    uint flags = st.dirPdfTpFlags.w;
    uint fullPx = st.slotPx.x;
    uint sb = fullPx * WF_SUM_STRIDE;

    float3 diff = wfSanitize(st.diffTpB.xyz);
    float3 spec = wfSanitize(st.specFrac.xyz);
    float3 emit = wfSanitize(wfGetEmit(st));
    if (!all(isfinite(diff + spec + emit))) {
        diff = float3(0.0);
        spec = float3(0.0);
        emit = float3(0.0);
    }
    bool leftByGlass = (flags & (4u | 8u)) == 8u;  // out of the scene through sharp glass alone, the film see-through
    bool hitPrimary = (flags & 4u) != 0u || leftByGlass;
    bool transparentBg = (gCam.aovFlags.x & 2u) != 0u;
    bool domeVisible = (gCam.domeParams.y > 0.5) && !transparentBg;
    float alpha = (hitPrimary || domeVisible) ? 1.0 : 0.0;
    // M4: a sample whose pixel-filter weight is negative (Mitchell) subtracts its radiance and alpha
    float fsign = wfFilterSign(st);
    diff *= fsign;
    spec *= fsign;
    emit *= fsign;
    // alpha carries the filter weight's magnitude too, exactly as the colour does through the throughput: Mitchell's
    // is the constant 1.0699708^2, the Gaussian's varies per sample (re-derived from the camera sample), box / tent /
    // Blackman-Harris 1. Colour and alpha share one weight: no silhouette fringe.
    uint pfType = uint(round(gCam.fogParams1.w));
    float alphaW = (pfType == PIXEL_FILTER_MITCHELL) ? PF_MITCHELL_ABS_WEIGHT * PF_MITCHELL_ABS_WEIGHT
        : ((pfType == PIXEL_FILTER_GAUSSIAN) ? wfPixelFilterAbsWeight(st, gPush.p0) : 1.0);
    if (leftByGlass) {
        // what the glass let through, the filter's weight taken out. Not held to 1: the paths ended early make up for it
        WfTp tp = wfGetTp(st);
#if WF_SPECTRAL
        float through = dot(tp, float4(0.25));
#else
        float through = dot(tp, float3(1.0 / 3.0));
#endif
        alpha -= through / max(alphaW, 1e-6);
    }
    alpha *= fsign * alphaW;
#if WF_ENABLE_AOVS
    // per sample: ambient occlusion of a sample with no surface is 1 (shade added 0 / 1 for the others); the shadow
    // catcher value starts at 1 (the shadow kernel takes 0.75 off a blocked probe)
    if (!hitPrimary) wfAovAddRaw(WF_AOV_AO, fullPx, float4(fsign, 0.0, 0.0, 0.0), 1u);
    uint pdsSlot = wfAovSlot(WF_AOV_PDS);
    if (pdsSlot != WF_AOV_NONE) wfAovAtomicAdd(wfAovBase(pdsSlot, fullPx) + 3u, fsign);
    uint deepK = wfDeepSlotOf(st);
    if (wfDeepOn() && deepK < DEEP_MAX_SAMPLES) {
        wfDeepAddF(wfDeepSlotWord(fullPx, deepK) + 2u, alpha);
        wfDeepAddColor(fullPx, deepK, diff + spec + emit);
    }
#endif

    wfAddDiffSpec(sb, diff, spec);
    wfAtomicAddF3(sb + WF_SUM_EMIT, emit);
    if (alpha != 0.0) wfAtomicAddF(sb + WF_SUM_ALPHA, alpha);
    float lum = ((gPush.p2 & WF_P2_NO_LUM) != 0u) ? 0.0 : (wfOutLum((diff + spec + emit) * fsign) * fsign);
    if (lum != 0.0) {
        wfAtomicAddF(sb + (((wfSlotSample(st) & 1u) != 0u) ? WF_SUM_LUM_O : WF_SUM_LUM_E), lum);
    }
    // DLSS-RR reads its sample-0 guide images instead (resolve)
    if ((st.guideEmit.x & 0x80000000u) != 0u && (gCam.aovFlags.x & 16u) == 0u && (gPush.p2 & WF_P2_NO_GUIDES) == 0u) {
        wfAtomicAddF3(sb + WF_SUM_ALB, wfUnpackFrac10(st.guideEmit.x & 0x3FFFFFFFu));
        bool specNrm = (gCam.sceneParams.z & WF_SCENE_SPECTRAL) != 0u;  // Rank 12: 8 + 8 bits there
        wfAtomicAddF3(sb + WF_SUM_NRM, specNrm ? wfUnpackOct16(st.guideEmit.y & 0xFFFFu) : wfUnpackOct(st.guideEmit.y));
    }
}
#endif

// =====================================================================
// STAGES 8..10 (Luna v3 M4): 12-bit Morton ray sort of the step's ray queue (coherent BVH traversal)
//   key = Morton(origin quantised 4 x 4 x 4 in the scene AABB, gGuide.aabbMin / aabbMax) << 6 | octahedral
//   direction bin (8 x 8, wfDirBin64): rays leaving the same region in the same direction traverse the same BVH
//   nodes. Counting sort over 4096 bins: [WFC_SORT_HIST, +4096) global histogram, [WFC_SORT_OFF, +4096) its
//   exclusive prefix offsets. A queue under WF_SORT_MIN_RAYS (128 K) is copied unsorted (the sort costs more than the
//   divergence it saves there). Streaming pool: one queue holds rays of every depth, all keyed alike (camera rays
//   share one origin, so their key is their screen direction). The host records the three passes each step and
//   flips the ray queue parity after them.
// =====================================================================
static const uint WF_SORT_BINS = 4096u;
static const uint WF_SORT_MIN_RAYS = 131072u;

#if (WF_STAGE == 8) || (WF_STAGE == 10)
uint wfRaySortKey(WfPathState st) {
    float3 lo = gGuide.aabbMin.xyz;
    float3 hi = gGuide.aabbMax.xyz;
    float3 u = saturate((st.originRng.xyz - lo) / max(hi - lo, float3(1e-6)));
    uint3 q = min(uint3(u * 4.0), uint3(3u));
    // 2 bits per axis interleaved: x0 y0 z0 x1 y1 z1
    uint m = (q.x & 1u) | ((q.y & 1u) << 1u) | ((q.z & 1u) << 2u)
        | ((q.x >> 1u) << 3u) | ((q.y >> 1u) << 4u) | ((q.z >> 1u) << 5u);
    // the spatial bits lead, so a run of bins is one region of the scene, then one direction cone in it
    return (m << 6u) | wfDirBin64(st.dirPdfTpFlags.x);
}

// Wave 23: wave-aggregated counting-sort add of 1 to gWfCounters[base + key]; returns the old value + the lane's rank
// among the wave's lanes of that key (the scatter's destination). One returning global atomic per ray serialised
// every wave whose rays share a bin (camera rays of one 4 x 8 pixel block, rays leaving one surface patch the same
// way): 32 read-modify-writes in a row on one address. Now the lanes of up to 4 distinct keys per wave add once per
// key; the rest (incoherent deep bounces) add per lane as before. The bin totals are the same; the order of rays
// within a bin was never defined (atomic order).
uint wfSortWaveAdd(uint base, uint key) {
    bool pending = true;
    uint res = 0u;
    for (uint it = 0u; it < 4u; ++it) {
        if (pending) {
            uint k0 = WaveReadLaneFirst(key);
            if (key == k0) {
                uint n = WaveActiveCountBits(true);
                uint rank = WavePrefixCountBits(true);
                uint old = 0u;
                if (rank == 0u) InterlockedAdd(gWfCounters[base + k0], n, old);
                res = WaveReadLaneFirst(old) + rank;
                pending = false;
            }
        }
    }
    if (pending) InterlockedAdd(gWfCounters[base + key], 1u, res);
    return res;
}
#endif

#if WF_STAGE == 8
[shader("compute")]
[numthreads(64, 1, 1)]
void csWfSortCount(uint3 tid : SV_DispatchThreadID) {
    uint inQ = gPush.p2 & 1u;
    uint cnt = gWfCounters[WFC_RAYQ0 + inQ];
    if (cnt < WF_SORT_MIN_RAYS || tid.x >= cnt) return;
    uint slot = gWfQueues[inQ * gPush.poolSize + tid.x];
    wfSortWaveAdd(WFC_SORT_HIST, wfRaySortKey(wfLoadRay(slot)));
}
#endif

#if WF_STAGE == 9
groupshared uint gsSortScan[512];

// one group of 512 threads, 8 bins each
[shader("compute")]
[numthreads(512, 1, 1)]
void csWfSortPrefix(uint3 gtid : SV_GroupThreadID) {
    uint t = gtid.x;
    uint inQ = gPush.p2 & 1u;
    uint outQ = 1u - inQ;
    uint cnt = gWfCounters[WFC_RAYQ0 + inQ];
    uint local[8];
    uint sum = 0u;
    for (uint k = 0u; k < 8u; ++k) {
        uint b = t * 8u + k;
        local[k] = gWfCounters[WFC_SORT_HIST + b];
        gWfCounters[WFC_SORT_HIST + b] = 0u;  // clean for the next step
        sum += local[k];
    }
    gsSortScan[t] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint off = 1u; off < 512u; off <<= 1u) {
        uint v = (t >= off) ? gsSortScan[t - off] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gsSortScan[t] += v;
        GroupMemoryBarrierWithGroupSync();
    }
    uint run = gsSortScan[t] - sum;  // exclusive
    for (uint k = 0u; k < 8u; ++k) {
        gWfCounters[WFC_SORT_OFF + t * 8u + k] = run;
        run += local[k];
    }
    if (t == 0u) {
        // the (sorted or copied) rays are in outQ: the step's intersect reads outQ
        gWfCounters[WFC_RAYQ0 + outQ] = cnt;
        gWfCounters[WFC_RAYQ0 + inQ] = 0u;
        gWfCounters[WFC_SORT_SKIP] = (cnt < WF_SORT_MIN_RAYS) ? 1u : 0u;
    }
}
#endif

#if WF_STAGE == 10
[shader("compute")]
[numthreads(64, 1, 1)]
void csWfSortScatter(uint3 tid : SV_DispatchThreadID) {
    uint inQ = gPush.p2 & 1u;
    uint outQ = 1u - inQ;
    uint cnt = gWfCounters[WFC_RAYQ0 + outQ];
    if (tid.x >= cnt) return;
    uint N = gPush.poolSize;
    uint slot = gWfQueues[inQ * N + tid.x];
    uint dst = tid.x;
    if (gWfCounters[WFC_SORT_SKIP] == 0u) {
        dst = wfSortWaveAdd(WFC_SORT_OFF, wfRaySortKey(wfLoadRay(slot)));
    }
    gWfQueues[outQ * N + dst] = slot;
}
#endif

// =====================================================================
// STAGES 11..13 (Luna v3 M3): material-ID counting sort of all active non-SER shade queues
//   Sorts WFC_SIMPLE, WFC_EXT, WFC_SVM and WFC_SVM_HAIR (skipping any queue whose WF_P2_SER_* bit is set) into
//   rayQ[ia] in queue order. The 512 bins are partitioned power-of-two across eligible active queues (512 / 256 / 128
//   bins per queue); materials < binsPerQ map 1:1, and >= binsPerQ mix with pcgHash(mat / binsPerQ) so IDs never
//   modulo-256 alias. Shade reads them via WFC_MSORT_ON's bitmask when >= WF_MSORT_MIN_HITS hits ran.
// =====================================================================
#if (WF_STAGE == 11) || (WF_STAGE == 12) || (WF_STAGE == 13)
void wfMsortSetup(
    out uint cnt[4],
    out uint activeIdx[4],
    out uint activeMask,
    out uint nActive,
    out uint total,
    out uint binsPerQ
) {
    uint p2 = gPush.p2;
    bool extOn = (p2 & WF_P2_EXT_SPLIT) != 0u;
    bool svmOn = (p2 & WF_P2_SVM_ON) != 0u;
    bool hairOn = svmOn && ((p2 & WF_P2_SVM_SPLIT) != 0u);
    bool useQ[4] = {
        (p2 & WF_P2_SER_SIMPLE) == 0u,
        extOn && ((p2 & WF_P2_SER_EXT) == 0u),
        svmOn && ((p2 & WF_P2_SER_SVM) == 0u),
        hairOn && ((p2 & WF_P2_SER_HAIR) == 0u)
    };
    uint rawCnt[4] = {
        gWfCounters[WFC_SIMPLE],
        gWfCounters[WFC_EXT],
        gWfCounters[WFC_SVM],
        gWfCounters[WFC_SVM_HAIR]
    };
    nActive = 0u;
    activeMask = 0u;
    total = 0u;
    [unroll]
    for (uint q = 0u; q < 4u; ++q) {
        cnt[q] = useQ[q] ? rawCnt[q] : 0u;
        activeIdx[q] = nActive;
        if (useQ[q]) {
            nActive += 1u;
            activeMask |= (1u << q);
            total += rawCnt[q];
        }
    }
    binsPerQ = (nActive <= 1u) ? 512u : ((nActive == 2u) ? 256u : 128u);
}
#endif

#if (WF_STAGE == 11) || (WF_STAGE == 13)
uint wfMsortKey(uint i, uint cnt[4], uint activeIdx[4], uint binsPerQ, out uint slot) {
    uint P = gPush.poolSize;
    uint c0 = cnt[0], c01 = c0 + cnt[1], c012 = c01 + cnt[2];
    uint q;
    if (i < c0) {
        q = 0u;
        slot = gWfQueues[2u * P + i];
    } else if (i < c01) {
        q = 1u;
        slot = gWfQueues[3u * P - 1u - (i - c0)];
    } else if (i < c012) {
        q = 2u;
        slot = gWfQueues[3u * P + (i - c01)];
    } else {
        q = 3u;
        slot = gWfQueues[4u * P - 1u - (i - c012)];
    }
    uint mat = gInstances[gWfHits[slot].instIdx].materialIndex;
    uint hi = mat / binsPerQ;
    uint sub = (hi == 0u) ? mat : ((mat ^ pcgHash(hi)) & (binsPerQ - 1u));
    return activeIdx[q] * binsPerQ + sub;
}
#endif

#if WF_STAGE == 11
groupshared uint gsMsortCnt[512];

[shader("compute")]
[numthreads(64, 1, 1)]
void csWfMatSortCount(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    for (uint b = gtid.x; b < 512u; b += 64u) gsMsortCnt[b] = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint cnt[4], activeIdx[4], activeMask, nActive, total, binsPerQ;
    wfMsortSetup(cnt, activeIdx, activeMask, nActive, total, binsPerQ);
    bool on = (activeMask != 0u) && (total >= WF_MSORT_MIN_HITS);
    if (on && tid.x < total) {
        uint slot;
        uint key = wfMsortKey(tid.x, cnt, activeIdx, binsPerQ, slot);
        InterlockedAdd(gsMsortCnt[key], 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    if (on) {
        for (uint b = gtid.x; b < 512u; b += 64u) {
            uint lc = gsMsortCnt[b];
            if (lc > 0u) InterlockedAdd(gWfCounters[WFC_MSORT_HIST + b], lc);
        }
    }
}
#endif

#if WF_STAGE == 12
groupshared uint gsMsortScan[512];

[shader("compute")]
[numthreads(512, 1, 1)]
void csWfMatSortPrefix(uint3 gtid : SV_GroupThreadID) {
    uint b = gtid.x;
    uint c = gWfCounters[WFC_MSORT_HIST + b];
    gWfCounters[WFC_MSORT_HIST + b] = 0u;  // clean for the next step
    gsMsortScan[b] = c;
    GroupMemoryBarrierWithGroupSync();
    for (uint off = 1u; off < 512u; off <<= 1u) {
        uint v = (b >= off) ? gsMsortScan[b - off] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gsMsortScan[b] += v;
        GroupMemoryBarrierWithGroupSync();
    }
    gWfCounters[WFC_MSORT_OFF + b] = gsMsortScan[b] - c;
    if (b == 511u) {
        uint cnt[4], activeIdx[4], activeMask, nActive, total, binsPerQ;
        wfMsortSetup(cnt, activeIdx, activeMask, nActive, total, binsPerQ);
        gWfCounters[WFC_MSORT_ON] = (activeMask != 0u && total >= WF_MSORT_MIN_HITS && gsMsortScan[511u] == total) ? activeMask : 0u;
    }
}
#endif

#if WF_STAGE == 13
groupshared uint gsMsortScatCnt[512];
groupshared uint gsMsortScatOff[512];

[shader("compute")]
[numthreads(64, 1, 1)]
void csWfMatSortScatter(uint3 tid : SV_DispatchThreadID, uint3 gtid : SV_GroupThreadID) {
    for (uint b = gtid.x; b < 512u; b += 64u) gsMsortScatCnt[b] = 0u;
    GroupMemoryBarrierWithGroupSync();
    bool on = gWfCounters[WFC_MSORT_ON] != 0u;
    uint cnt[4], activeIdx[4], activeMask, nActive, total, binsPerQ;
    wfMsortSetup(cnt, activeIdx, activeMask, nActive, total, binsPerQ);
    bool valid = on && tid.x < total;
    uint slot = 0u, key = 0u, localOff = 0u;
    if (valid) {
        key = wfMsortKey(tid.x, cnt, activeIdx, binsPerQ, slot);
        InterlockedAdd(gsMsortScatCnt[key], 1u, localOff);
    }
    GroupMemoryBarrierWithGroupSync();
    if (on) {
        for (uint b = gtid.x; b < 512u; b += 64u) {
            uint lc = gsMsortScatCnt[b];
            if (lc > 0u) {
                uint gBase = 0u;
                InterlockedAdd(gWfCounters[WFC_MSORT_OFF + b], lc, gBase);
                gsMsortScatOff[b] = gBase;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (valid) {
        gWfQueues[(gPush.p2 & 1u) * gPush.poolSize + gsMsortScatOff[key] + localOff] = slot;
    }
}
#endif
