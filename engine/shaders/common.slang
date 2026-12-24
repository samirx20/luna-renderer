// Shared GPU structs, bindings, math, and RNG utilities for Rostrum Fast RT.
//
// LUNA_RASTER (raster.slang, the graphics viewport): the same structs, bindings and helpers without the ray-query
// acceleration structure (binding 0), which a GPU without hardware RT cannot even declare. traceClosest finds nothing
// and traceVisibility is always unoccluded there, so material code (svm.slang's AO node, bsdf.slang) compiles as is.
#pragma once

// WF_ALL_OPAQUE=1: kernels the host binds only for scenes where nothing can cut out (no alpha, no glass, no
// shadow catchers): rays are FORCE_OPAQUE RayQuery types without a candidate loop.
#ifndef WF_ALL_OPAQUE
#define WF_ALL_OPAQUE 0
#endif
// WF_NEED_MOTION=0: reconstructHit skips the previous-frame position (the wavefront shade kernel asks for it with
// reconstructPrevPos only where DLSS-RR writes motion vectors).
#ifndef WF_NEED_MOTION
#define WF_NEED_MOTION 1
#endif

// Luna v3 M2 §4: ray-cone texture / procedural LOD (RayCone, packRayCone, computeTriUvAreaRatio, ...).
#include "ray_cones.slang"
#include "pixel_filter.slang"

// LUNA-NEXT rank 5: analytic hair / fur curves for every ray, not only the hair BSDF. curves.slang's segments are bound
// at 81 (renderer.rs CURVE_SEG_BIND; 70 is spectral.slang's table, 71 the spectral shadow records, and curves.slang's
// own 72.. defaults belong to caustics_vcm.slang in these kernels), without its
// validation kernels; the raster profile has no acceleration structure, so no tracing either.
#ifndef CV_BIND_SEGMENTS
#define CV_BIND_SEGMENTS 81
#endif
#ifndef CV_ENABLE_KERNELS
#define CV_ENABLE_KERNELS 0
#endif
#ifdef LUNA_RASTER
#ifndef CV_ENABLE_TRACE
#define CV_ENABLE_TRACE 0
#endif
#endif
#ifndef CV_BIND_PARAMS
#define LUNA_CV_DROP_BIND_PARAMS 1
#endif
#include "curves.slang"
#ifdef LUNA_CV_DROP_BIND_PARAMS
// caustics_vcm.slang (included later by the wavefront) sets its own CV_BIND_PARAMS
#undef CV_BIND_PARAMS
#undef LUNA_CV_DROP_BIND_PARAMS
#endif

static const float PI = 3.14159265358979323846;
static const float INV_PI = 0.31830988618379067154;
static const float TWO_PI = 6.28318530717958647692;
static const float EPS = 1e-6;

static const uint LIGHT_RECT = 0;
static const uint LIGHT_DISK = 1;
static const uint LIGHT_SPHERE = 2;
static const uint LIGHT_SPOT = 3;
static const uint LIGHT_DISTANT = 4;
static const uint LIGHT_TRIANGLE = 5;
static const uint LIGHT_EMISSIVE_MESH = 6;

static const uint TEX_NONE = 0xFFFFFFFFu;
static const uint HASH_TABLE_SIZE = 262144u; // 2^18 cells = 8 MB VRAM
static const uint HASH_TABLE_MASK = HASH_TABLE_SIZE - 1u;

// 8-bit TLAS ray-visibility masks (types.rs RAY_*)
static const uint RAY_CAMERA       = 0x01u;
static const uint RAY_SHADOW       = 0x02u;
static const uint RAY_DIFFUSE      = 0x04u;
static const uint RAY_GLOSSY       = 0x08u;
static const uint RAY_TRANSMISSION = 0x10u;
static const uint RAY_VOLUME       = 0x20u;
static const uint RAY_ALL          = 0x3Fu;

// GpuInstance.objectId tag bits above the 29-bit id (types.rs OBJECT_TAG_*)
static const uint OBJ_TAG_HOLDOUT  = 0x20000000u;
static const uint OBJ_ID_MASK      = 0x1FFFFFFFu;

// Compact 32-byte indexed vertex (types.rs GpuVertex)
struct GpuVertex {
    float3 pos;
    uint normalOct;       // octahedral snorm16x2 shading normal
    float2 uv0;           // primary UV (st)
    uint tangentOctSign;  // octahedral snorm16x2 tangent + bit0 handedness (-1 if set)
    uint colorRgba8;      // vertex displayColor: sRGB RGB + linear A (0xFFFFFFFF = white opaque)
};

struct GpuInstance {
    uint vertexOffset;
    uint indexOffset;
    uint materialIndex;
    uint objectId;
    float4 modelRow0;
    float4 modelRow1;
    float4 modelRow2;
    float4 prevModelRow0;
    float4 prevModelRow1;
    float4 prevModelRow2;
    float4 normalRow0; // inverse-transpose 3x3 rows (w: row0 casts-shadow, row1 instance flags, row2 below)
    float4 normalRow1;
    float4 normalRow2; // w = asfloat((uv1BasePlus1 << 4) | (routeBits & 0xF))
    float4 displayColor; // fallback color when no material bound
    // Luna v3 M3 light & shadow linking (types.rs GpuInstance.link_masks): xy = lightMask (lo, hi 32 bits), zw =
    // shadowLightMask (lo, hi). A linked light (GpuLight.link.xy != 0) lights this instance only when
    // (lightMask & light.link.xy) != 0; a shadow-linked light (GpuLight.link.zw != 0) is blocked by it only when
    // (shadowLightMask & light.link.zw) != 0. Unlinked instances carry every bit.
    uint4 linkMasks;
};

struct GpuMaterial {
    float4 baseColorAlpha;         // rgb = baseColor, a = alpha/opacity
    float4 roughMetalIorSpec;      // x = roughness, y = metallic, z = ior, w = specularIorLevel
    float4 emissionStrength;       // rgb = emissionColor, w = emissionStrength
    float4 coatParams;             // x = coatWeight, y = coatRoughness, z = coatIor, w = transmissionWeight
    float4 coatTintSubsurf;        // rgb = coatTint, w = subsurfaceWeight
    float4 sheenParams;            // x = sheenWeight, y = sheenRoughness, z = alphaThreshold, w = bumpStrength
    float4 sheenTintAniso;         // rgb = sheenTint, w = anisotropy
    float4 subsurfColorRadius;     // rgb = subsurfaceColor, w = thinFilmThickness (nm, 0=off)
    uint4 texIds0;                 // x = baseColorTex, y = roughnessTex, z = metallicTex, w = normalOrBumpTex
    uint4 texIds1;                 // x = emissionTex, y = opacityTex, z = flags (bit0=bumpIsHeight, bit1=opacityFromGrey, bit2=isNormalMap, bit3=isHair, bits4..5=anisoRadialAxis, bit6=thinWalled, bits16..31=thinFilmIor*10000), w = procMode
    float4 procColorB;             // xyz = colorB, w = procScale
    float4 procColorC;             // xyz = colorC/mortar, w = distortion/mortarSize
    float4 procParams;             // x = dir, y = flags (1=const), z = bumpKind (1=wave, 2=noise), w = bumpScale
    float4 procBump2;              // x = bumpStrength, y = bumpDistortion, z = bumpPhase, w = mixAmt
    uint4 svmSpan;                 // x = svmStart, y = svmCount, z = bumpStart, w = bumpCount
    float4 sssAnisoHair;           // x = sssScale (m), y = anisoRotation (turns), z = hairRadialRoughness, w = hairCuticleShiftRad
    // --- Luna v3 M3 look-dev (types.rs GpuMaterial; hydra prims.h RtMaterialLookDev) ---
    float4 specTintSssG;           // rgb = specular tint (linear Rec.709; (1,1,1) = none): dielectric = tint of the Fresnel
                                   // lobe, conductor = F82 edge tint; w = subsurface Henyey-Greenstein g in [-0.9, 0.9]
    float4 sigmaA;                 // rgb = Beer-Lambert absorption coefficient inside a solid dielectric (1 / scene unit;
                                   // 0 = off: the surface sqrt(baseColor) tint stays), w = the height-texture bump's
                                   // Cycles Bump distance (scene units; 0 = Cycles' default 0.1)
    float4 coatBump;               // x = coat normal strength, y = coat bump distance (scene units), z = 1 when inverted,
                                   // w = diffuse roughness [0, 1] (Wave 12; 0 = Lambert, > 0 = EON Oren-Nayar)
    uint4 texIds2;                 // x = specular tint texture, y = coat normal / height texture (TEX_NONE = none),
                                   // z = flags (bit0 full_indirect_detail, bits1..2 coat normal kind: 1 tangent normal map,
                                   //     2 bump height; bit3 bump program is analytic (one dual-number pass);
                                   //     bit4 base colour explicitly wired via tex/proc/SVM/melanin),
                                   // w = fused bump height register + 1 (0 = none; the surface program's register that
                                   //     holds the bump program's tap-0 height)
    uint4 udimTables;              // UDIM tile tables of the slots (gSvmData float4 offset + 1; 0 = a plain texture):
                                   // x = opacity, y = specular tint, z = coat normal / height, w = base colour. The
                                   // slot itself holds the first tile, so a reader without the table still draws it.
    float4 coatExtra;              // OpenPBR 1.1: x = coat_darkening [0, 1] (1 = full, the default and every Cycles
                                   // material), y = coat_roughness_anisotropy [0, 1], zw = 0
    float4 sigmaS;                 // rgb = scattering coefficient inside a solid dielectric (1 / scene unit; OpenPBR
                                   // transmission_scatter / transmission_depth; 0 = clear), w = its Henyey-Greenstein g
};

struct GpuVolume {
    float4 bboxMinDens;            // xyz = world bbox min, w = density scale (1/m)
    float4 bboxMaxMaxExt;          // xyz = world bbox max, w = majorant max extinction
    float4 colorAniso;             // rgb = scatter color, w = anisotropy g
    float4 emitColorStr;           // rgb = emission color, w = emission scale
    uint4 dimsOffset;              // xyz = nx, ny, nz, w = voxel offset in u32 packed f16x2 array (NanoVDB: volIsNanovdb)
    float4 heat;                   // x = kK one unit of the light's grid is (1: it is in kK, or no temperature),
                                   // y = kK^4 a full flame adds to the heat (0: no flame lies beside it), zw = 0
};

struct SvmNode {
    uint4 op;   // x = opcode, y = dstReg | (dstReg1 << 8) | (subOp << 16), z = packed 4 input regs (0xFF=const),
                // w = dataOff (full 32 bits: a gSvmData float4 index, a texture id or a small immediate)
    float4 p0;
    float4 p1;
};

struct GpuLight {
    float4 posType;                // xyz = world position, w = asfloat(type)
    float4 dirIntensity;           // xyz = world emit direction (-Z of light), w = intensity (pre-exposure)
    float4 colorArea;              // rgb = linear color, w = area (or solid angle for distant)
    float4 tangentWidth;           // xyz = world X axis, w = width (or radius)
    float4 bitangentHeight;        // xyz = world Y axis, w = height (or cosConeOuter)
    float4 extra;                  // x = cosConeInner, y = spreadCos, z = normalizeFlag, w = angleRad / shadowFlag
    // --- Luna v3 M3 production lighting (types.rs GpuLight) ---
    uint4 link;                    // xy = light-link mask (lo, hi; 0 = lights every instance), zw = shadow-link mask
                                   // (lo, hi; 0 = every instance blocks it)
    uint4 texIes;                  // x = emission / gobo texture (TEX_NONE = none), y = its importance table offset in
                                   // gLightTables (0 = none: uniform area sampling), z = IES profile texture (TEX_NONE =
                                   // none; 181 x 72, rows theta 0..180 deg, columns phi 0..355 deg), w = flags
                                   // (bit0 = the texture is a gobo projected through a spot's cone)
    float4 iesParams;              // x = IES multiplier (1 / profile mean when shaping:ies:normalize, else 1),
                                   // y = shaping:ies:angleScale, z = the colour temperature (K) the colour carries
                                   // (0 = none; Rank 12's spectral kernels emit Planck's law), w = 0
};

struct CameraUniforms {
    float4x4 viewProj;
    float4x4 invViewProj;
    float4x4 prevViewProj;
    float4x4 viewMat;
    float4x4 projMat;
    float4 camPosNear;             // xyz = eye, w = nearClip
    float4 camRightFov;            // xyz = right, w = ray-cone pixel scale (Wave 15: max(1/sqrt(spp), 1/8), 1 = whole
                                   // pixel; wavefront wfPrimaryCone)
    float4 camUpAspect;            // xyz = up, w = apertureRadius
    float4 camForwardFocus;        // xyz = forward, w = focusDistance
    float4 domeColorIntensity;     // rgb = dome tint, w = dome intensity
    float4 domeParams;             // x = domeRotRad, y = domeVisible (0/1), z = domeWidth, w = domeHeight
    uint4 frameParams;             // x = width, y = height, z = frameIndex, w = accumIndex
    uint4 sceneParams;             // x = numLights, y = maxBounces (bits 0..7 total, 8..15 diffuse, 16..23 glossy, 24..31 maxVolumeBounces + 1, 0 = 4), z = flags (bit0=whiteFurnace, bit1=hasDomeTex, bit2=interactive, bit3=ortho), w = sppPerDispatch
    float4 orthoParams;            // x = ReSTIR GI ping-pong half (0/1) of gGiRes, y = scene motion (1 = an instance moved since the last frame), z = clampIndirect, w = clampDirect
    float4 lensParams;             // x = blades, y = rotationRad, z = ratio, w = filterWidth
    float4 panoParams;             // x = panoType (-1=none, 0=equirect, 1=fisheyeEquidist, 2=fisheyeEquisolid), y = fovRad, z = lensMm, w = evGain
    float4 fogParams0;             // rgb = world fog color, w = fog density (extinction per metre, 0=off)
    float4 fogParams1;             // x = fog height (m), y = fog anisotropy g, z = numVolumes as f32, w = pixel filter type as f32 (PIXEL_FILTER_*)
    uint4 aovSlots0;               // [0]=trans, [1]=emit, [2]=bg, [3]=vol (0xFFFFFFFF=disabled)
    uint4 aovSlots1;               // [0]=diffDirect, [1]=pos, [2]=uv, [3]=ao
    uint4 aovSlots2;               // [0]=primMatDepthSc, [1]=motion, [2]=crypto0, [3]=crypto1
    uint4 aovSlots3;               // [0]=crypto2, [1]=lg0, [2]=lg1, [3]=lg2
    uint4 aovFlags;                // x: bit0=castShadows, bit1=transparentBg, bit2=allOpaque, bit3=hasAnyAov; y=lg3 slot
    uint4 aovSlots4;               // [0]=lg4, [1]=lg5, [2]=lg6, [3]=lg7
    uint4 aovSlots5;               // [0]=lgRest, [1]=domeLg1Based (0=rest, 1..8=lg0..lg7), [2]=portal table word offset in gLightGrid (0 = none), [3]=portal count (M3)
    float4 clipParams;             // x = camera near clip (0 = none), y = far - near (1e20 = none) (cameraClipTMax), z = projected decal count (decal_pt.slang, 0 = none), w = the render's noise seed (its bits: noiseSeed)
};

struct DiReservoir {
    uint lightIdx;      // 0xFFFFFFFF = dome, 0xFFFFFFFE = invalid
    float weightSum;    // sum of RIS weights
    float W;            // final unbiased weight
    uint M;             // number of samples seen
    float3 samplePos;   // world pos on light OR direction for distant/dome
    float targetPdf;    // p_hat of selected sample
    float3 radiance;    // Le of selected sample (for fast reuse)
    uint flags;         // bit0 = isDome, bit1 = isDistant
};

struct GiReservoir {
    float3 visiblePos;
    float weightSum;
    float3 visibleNormal;
    float W;
    float3 samplePos;
    uint M;
    float3 sampleNormal;
    float targetPdf;
    float3 sampleRadiance;
    uint pad;
};

// A GiReservoir as it is kept from pass to pass and frame to frame (indirect_gi.slang giStore / giLoad): 48 bytes for
// 80. The normals are octahedral 16 + 16 bit, the radiance (200 at most) three halves; weightSum and targetPdf are
// sums of one pass, never read back.
struct GiStored {
    float3 visiblePos;
    uint visibleNormal;
    float3 samplePos;
    uint sampleNormal;
    float W;
    uint radianceRG;
    uint radianceBM;    // low half: radiance blue, high half: M
    uint pad;
};

// One cell of the world-space radiance cache (indirect_gi.slang). Two phases, no locks: during a frame inserts only
// atomically add to acc* (this frame's samples, fixed point); csHashCacheResolve (one thread per cell, its own
// dispatch) folds them into the resolved mean that queries read, and clears acc*.
struct HashCacheCell {
    uint checksum;  // 0 = empty
    uint accR;      // this frame's sums, fixed-point scaled by HASH_RAD_SCALE
    uint accG;
    uint accB;
    uint accN;      // this frame's sample count
    uint age;       // resolves since the last sample (an unused cell is freed after HASH_STALE_FRAMES)
    uint resRG;     // resolved mean radiance: r, g as half floats
    uint resBN;     // resolved mean b (half, low 16 bits) | resolved sample count (high 16 bits)
};

static const float HASH_RAD_SCALE = 1024.0;

// Luna v3 M2 streaming path pool: one WfPathState per path SLOT (not per pixel). 96 bytes, std430 (six 16-byte
// rows). Radiance is linear Rec.709; every indirect contribution is split
// into the diffuse / specular parts at the moment it is added, with the first real surface's BSDF diffuse fraction.
struct WfPathState {
    float4 originRng;        // xyz = ray origin (world), w = asfloat(rng)
    uint4  dirPdfTpFlags;    // x = oct(dir), y = asuint(lastBsdfPdf), z = packHalf2(tp.rg), w = flags (bit0=active, bit1=lastWasSpec, bit2=hitPrimary, bit3=gotFirst, bit4..8=opSteps, bit9..11=dgBounces, ...)
    float4 diffTpB;          // xyz = diffuse radiance carried to the pixel at exit, w = tp.b
    float4 specFrac;         // xyz = specular radiance carried to the pixel at exit, w = asfloat(wfPackFrac9(b0DiffFrac) | volBounces << 27)
    uint4  slotPx;           // x = full-frame pixel index (y * width + x), y = sampleIdx (bits 0..23) | step (bits 24..31),
                             // z = ray cone (ray_cones.slang packRayCone: half width | half spread << 16), w = asuint(emit.r)
    uint4  guideEmit;        // x = albedo guide packFrac10 | bit31 hasGuide, y = oct(normal guide), z = asuint(emit.g), w = asuint(emit.b)
};

// Wave 24: in memory the 96 bytes are two parallel 48-byte arrays (same slot index), so csWfIntersect's plain
// surface hit (most rays, every bounce) reads half: gWfRay = originRng, dirPdfTpFlags, slotPx.xyz + diffTpB.w (the
// throughput's blue, the medium, the NEE-one bit); gWfAcc = diffTpB.xyz + slotPx.w (emit.r), specFrac, guideEmit.
// WfPathState stays the one in-register view: wfLoadState / wfStoreState move both halves, wfLoadRay / wfStoreRay
// the hot one, wfLoadCold fills the cold fields of a state loaded hot.
struct WfRayStateGpu {
    uint4 originRng;
    uint4 dirPdfTpFlags;
    uint4 slotPxTp;          // xyz = slotPx.xyz, w = asuint(diffTpB.w)
};
struct WfAccStateGpu {
    uint4 diffEmitR;         // xyz = asuint(diffTpB.xyz), w = slotPx.w (asuint(emit.r))
    uint4 specFrac;
    uint4 guideEmit;
};

struct WfHitRecord {
    uint instIdx;
    uint primIdx;
    uint baryPacked;         // lo16 = baryX * 65535, hi16 = baryY * 65535
    float t;
};

struct WfShadowRay {
    float4 originTmax;       // xyz = origin, w = tMax
    uint4  dirRngPxMeta;     // x = oct(dir), y = asuint(glassRng), z = full-frame pixel index, w = meta (bit0=isBounce0, bit1=odd sampleIdx)
    uint4  radAB;            // radA = diffuse part, radB = specular part: x = half2(radA.rg), y = half2(radA.b, radB.r), z = half2(radB.gb), w = 0
};

// gWfAccum: per-pixel sums of the current render, WF_SUM_STRIDE floats per pixel at fullPx * stride.
// Written only by atomic adds (wfAtomicAddF) from csWfExit (a path's own radiance at exit) and csWfShadow (unoccluded
// NEE), read and rewritten by csWfResolve (sums -> means every <= 8 samples).
static const uint WF_SUM_DIFF   = 0u;   // 3 floats
static const uint WF_SUM_SPEC   = 3u;   // 3 floats
static const uint WF_SUM_EMIT   = 6u;   // 3 floats (first-surface emission + visible dome; never denoised)
static const uint WF_SUM_ALPHA  = 9u;   // 1 float
static const uint WF_SUM_LUM_E  = 10u;  // luminance (Rec.709 luma 0.299/0.587/0.114 after the output transform) of even samples
static const uint WF_SUM_LUM_O  = 11u;  // ... of odd samples
static const uint WF_SUM_ALB    = 12u;  // 3 floats, OIDN albedo guide
static const uint WF_SUM_NRM    = 15u;  // 3 floats, OIDN normal guide
static const uint WF_SUM_STRIDE = 18u;

// Descriptor Set 0 bindings (shared across all compute passes)
#ifndef LUNA_RASTER
#ifdef LUNA_SOFT_RT
// a GPU without hardware ray tracing: binding 0 is the CWBVH scene buffer and RayQuery the shader's own walk of it
// (soft_rt.slang; build.rs `soft_*.spv`)
#include "soft_rt.slang"
#else
[[vk::binding(0, 0)]] RaytracingAccelerationStructure gScene;
#endif
#endif
// What a ray query hit, told as gInstances and gIndices have it: the instance by its custom index (InstanceID), the
// triangle by its place in the mesh. A clay being sculpted is traced in parts (engine/src/clay_tree.rs), each an instance of
// its own past the scene's, whose record offset is its first triangle's place; every other instance's is 0.
#define CANDIDATE_PRIM(q) ((q).CandidatePrimitiveIndex() + (q).CandidateInstanceContributionToHitGroupIndex())
#define COMMITTED_PRIM(q) ((q).CommittedPrimitiveIndex() + (q).CommittedInstanceContributionToHitGroupIndex())
[[vk::binding(1, 0)]] StructuredBuffer<GpuInstance> gInstances;
[[vk::binding(2, 0)]] StructuredBuffer<GpuVertex> gVertices;
[[vk::binding(50, 0)]] StructuredBuffer<float2> gUv1;
[[vk::binding(82, 0)]] StructuredBuffer<uint4> gAttrTable;
[[vk::binding(83, 0)]] StructuredBuffer<float4> gAttrData;
[[vk::binding(3, 0)]] StructuredBuffer<uint> gIndices;
[[vk::binding(4, 0)]] StructuredBuffer<GpuMaterial> gMaterials;
[[vk::binding(5, 0)]] StructuredBuffer<GpuLight> gLights;
[[vk::binding(6, 0)]] Sampler2D gDomeTex;
[[vk::binding(7, 0)]] StructuredBuffer<uint> gDomeAlias; // HDRI alias tables + pixel densities (lights.slang)
[[vk::binding(8, 0)]] ConstantBuffer<CameraUniforms> gCam;
[[vk::binding(9, 0)]] Sampler2D gTextures[];

[[vk::binding(10, 0)]] RWTexture2D<float4> gAccum;
[[vk::binding(11, 0)]] RWTexture2D<float4> gOutColor;
[[vk::binding(12, 0)]] RWTexture2D<float>  gOutDepth;
[[vk::binding(13, 0)]] RWTexture2D<float4> gOutAlbedo;
[[vk::binding(14, 0)]] RWTexture2D<float4> gOutNormal;
[[vk::binding(15, 0)]] RWTexture2D<float4> gGbufPosObj;
[[vk::binding(16, 0)]] RWTexture2D<float4> gGbufMotion;
[[vk::binding(17, 0)]] RWTexture2D<float4> gGbufPrevNormDepth;  // lastSurface / keepSurface below

// The surface each pixel showed last frame, kept by the denoiser (svgf.slang): xy = its normal (octahedral), z = its linear
// depth (0 = sky), w = the spread (standard deviation) of its brightness over the frames.
void keepSurface(uint2 px, float3 n, float linDepth, float spread) {
    n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    float2 o = (n.z >= 0.0) ? n.xy : ((1.0 - abs(n.yx)) * select(n.xy >= 0.0, float2(1.0), float2(-1.0)));
    gGbufPrevNormDepth[px] = float4(o, linDepth, spread);
}

// Its normal (xyz) and linear depth (w, 0 = sky)
float4 lastSurface(uint2 px, out float spread) {
    float4 s = gGbufPrevNormDepth[px];
    float3 n = float3(s.xy, 1.0 - abs(s.x) - abs(s.y));
    float t = saturate(-n.z);
    n.xy += select(n.xy >= 0.0, float2(-t), float2(t));
    spread = s.w;
    return float4(normalize(n), s.z);
}

float4 lastSurface(uint2 px) {
    float spread;
    return lastSurface(px, spread);
}

[[vk::binding(18, 0)]] RWStructuredBuffer<DiReservoir> gDiRes;  // two frames (restir_di.slang diCurBase)
[[vk::binding(19, 0)]] StructuredBuffer<uint> gLightTables;     // what stays as it is while a light moves (light_tables.rs)

[[vk::binding(20, 0)]] RWTexture2D<float4> gDiffuseRaw;
[[vk::binding(21, 0)]] RWTexture2D<float4> gSpecularRaw;
[[vk::binding(22, 0)]] RWTexture2D<float4> gDiffuseHist;
[[vk::binding(23, 0)]] RWTexture2D<float4> gSpecularHist;
[[vk::binding(24, 0)]] RWTexture2D<float4> gSvgfMoments;
[[vk::binding(25, 0)]] RWTexture2D<float4> gSvgfScratchA;
[[vk::binding(26, 0)]] RWTexture2D<float4> gSvgfScratchB;

[[vk::binding(27, 0)]] RWStructuredBuffer<HashCacheCell> gHashCache;
[[vk::binding(29, 0)]] RWStructuredBuffer<GiStored> gGiRes;     // two frames (indirect_gi.slang giCurBase)
[[vk::binding(30, 0)]] StructuredBuffer<SvmNode> gSvmNodes;
[[vk::binding(31, 0)]] StructuredBuffer<float4> gSvmData;
[[vk::binding(32, 0)]] StructuredBuffer<GpuVolume> gVolumes;
[[vk::binding(33, 0)]] StructuredBuffer<uint> gVolumeVoxels;
[[vk::binding(34, 0)]] RWStructuredBuffer<float4> gAovBuf;
[[vk::binding(35, 0)]] RWStructuredBuffer<WfRayStateGpu> gWfRay;   // Wave 24: hot half (renderer.rs wf_state_split)
[[vk::binding(55, 0)]] RWStructuredBuffer<WfAccStateGpu> gWfAcc;   // Wave 24: cold half (WF_ACC_STATE_BIND)

// The hot half only; the cold fields read 0 until wfLoadCold.
WfPathState wfLoadRay(uint slot) {
    WfRayStateGpu r = gWfRay[slot];
    WfPathState st;
    st.originRng = asfloat(r.originRng);
    st.dirPdfTpFlags = r.dirPdfTpFlags;
    st.slotPx = uint4(r.slotPxTp.xyz, 0u);
    st.diffTpB = float4(0.0, 0.0, 0.0, asfloat(r.slotPxTp.w));
    st.specFrac = float4(0.0);
    st.guideEmit = uint4(0u);
    return st;
}

void wfLoadCold(uint slot, inout WfPathState st) {
    WfAccStateGpu a = gWfAcc[slot];
    st.diffTpB.xyz = asfloat(a.diffEmitR.xyz);
    st.slotPx.w = a.diffEmitR.w;
    st.specFrac = asfloat(a.specFrac);
    st.guideEmit = a.guideEmit;
}

WfPathState wfLoadState(uint slot) {
    WfPathState st = wfLoadRay(slot);
    wfLoadCold(slot, st);
    return st;
}

void wfStoreRay(uint slot, WfPathState st) {
    WfRayStateGpu r;
    r.originRng = asuint(st.originRng);
    r.dirPdfTpFlags = st.dirPdfTpFlags;
    r.slotPxTp = uint4(st.slotPx.xyz, asuint(st.diffTpB.w));
    gWfRay[slot] = r;
}

void wfStoreState(uint slot, WfPathState st) {
    wfStoreRay(slot, st);
    WfAccStateGpu a;
    a.diffEmitR = uint4(asuint(st.diffTpB.xyz), st.slotPx.w);
    a.specFrac = asuint(st.specFrac);
    a.guideEmit = st.guideEmit;
    gWfAcc[slot] = a;
}
[[vk::binding(36, 0)]] RWStructuredBuffer<WfHitRecord> gWfHits;
[[vk::binding(37, 0)]] RWStructuredBuffer<WfShadowRay> gWfShadows;
[[vk::binding(38, 0)]] RWStructuredBuffer<uint> gWfQueues;
[[vk::binding(39, 0)]] RWStructuredBuffer<uint> gWfCounters;
[[vk::binding(40, 0)]] RWStructuredBuffer<float> gOidnShared;
[[vk::binding(41, 0)]] StructuredBuffer<uint> gLightGrid;

// --- Luna v3 M2: FP32 atomic add on the wavefront's per-pixel sums (binding 42) ---
// WF_ATOMIC_FLOAT=1 (the host binds these `_af` kernels only when VK_EXT_shader_atomic_float's
// shaderBufferFloat32AtomicAdd is enabled): native OpAtomicFAddEXT. Otherwise the same buffer is viewed as uint and
// floats are added with a compare-exchange loop, which every Vulkan 1.3 GPU runs.
#ifndef WF_ATOMIC_FLOAT
#define WF_ATOMIC_FLOAT 0
#endif
// Wave 8 (ATELIER #1): the one gate every per-sample add to a pixel's running sums goes through. A non-finite sample
// (NaN / inf from a degenerate pdf) or an absurd one (|v| >= WF_SUM_MAX_ADD, which a few adds would overflow to inf)
// is dropped HERE, before it reaches the sum: one bad sample out of 1024 can never turn the pixel's sum non-finite
// (which the resolve then showed as a black pixel for the rest of the render).
static const float WF_SUM_MAX_ADD = 1e20;
bool wfSumAddOk(float v) {
    return isfinite(v) && (abs(v) < WF_SUM_MAX_ADD);
}
#if WF_ATOMIC_FLOAT
[[vk::binding(42, 0)]] RWStructuredBuffer<float> gWfAccum;
void wfAtomicAddF(uint idx, float v) {
    if (!wfSumAddOk(v)) return;
    InterlockedAdd(gWfAccum[idx], v);
}
float wfLoadSum(uint idx) {
    return gWfAccum[idx];
}
void wfStoreSum(uint idx, float v) {
    gWfAccum[idx] = v;
}
#else
[[vk::binding(42, 0)]] RWStructuredBuffer<uint> gWfAccum;
void wfAtomicAddF(uint idx, float v) {
    if (!wfSumAddOk(v)) return;
    uint cur = gWfAccum[idx];
    for (uint guard = 0u; guard < 1024u; ++guard) {
        uint prev;
        InterlockedCompareExchange(gWfAccum[idx], cur, asuint(asfloat(cur) + v), prev);
        if (prev == cur) break;
        cur = prev;
    }
}
float wfLoadSum(uint idx) {
    return asfloat(gWfAccum[idx]);
}
void wfStoreSum(uint idx, float v) {
    gWfAccum[idx] = asuint(v);
}
#endif

// Adds a linear Rec.709 colour to three consecutive sums (skips exact zeros: no atomic traffic for black).
void wfAtomicAddF3(uint idx, float3 v) {
    if (v.x != 0.0) wfAtomicAddF(idx + 0u, v.x);
    if (v.y != 0.0) wfAtomicAddF(idx + 1u, v.y);
    if (v.z != 0.0) wfAtomicAddF(idx + 2u, v.z);
}

// --- PCG Hash RNG ---
uint pcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// a render's seed (rt_set_trace_options; 0 = the same noise as ever)
uint noiseSeed() {
    return asuint(gCam.clipParams.w) * 0x6C8E9CF5u;
}

uint initRng(uint2 px, uint frame, uint salt) {
    return pcgHash(px.x + pcgHash(px.y + pcgHash(frame * 17u + salt + noiseSeed())));
}

float rand01(inout uint state) {
    state = pcgHash(state);
    return float(state) * (1.0 / 4294967296.0);
}

float2 rand02(inout uint state) {
    return float2(rand01(state), rand01(state));
}

// --- Burley (2020) Hash-Based Owen-Scrambled Sobol QMC (0, 2)-sequence ---
uint laineKarrasPerm(uint x, uint seed) {
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

uint owenScramble(uint x, uint seed) {
    x = reversebits(x);
    x = laineKarrasPerm(x, seed);
    return reversebits(x);
}

// Sobol dimension 1 (Pascal generator matrix: v[0]=0x80000000, v[k]=v[k-1]^(v[k-1]>>1)). Column k of the
// Pascal matrix mod 2 is bit (31-j) set iff C(k, j) is odd, so the product is a prefix-XOR over bit-subsets:
// five xor-shift steps then a bit reverse, no loop, no branch (bit-exact with the loop form; the engine's
// Rust test checks every n < 65536 plus random 32-bit n).
uint sobolDim1(uint n) {
    uint a = n;
    a ^= (a >> 1u) & 0x55555555u;
    a ^= (a >> 2u) & 0x33333333u;
    a ^= (a >> 4u) & 0x0F0F0F0Fu;
    a ^= (a >> 8u) & 0x00FF00FFu;
    a ^= (a >> 16u) & 0x0000FFFFu;
    return reversebits(a);
}

float sobolBurley1D(uint sampleIdx, uint dimSeed) {
    uint idx = owenScramble(sampleIdx, dimSeed ^ 0x517cc1b7u);
    uint u = owenScramble(reversebits(idx), dimSeed ^ 0x9e3779b9u);
    return min(float(u) * (1.0 / 4294967296.0), 0.99999994);
}

float2 sobolBurley2D(uint sampleIdx, uint dimSeed) {
    uint idx = owenScramble(sampleIdx, dimSeed ^ 0x517cc1b7u);
    uint u0 = owenScramble(reversebits(idx), dimSeed ^ 0x9e3779b9u);
    uint u1 = owenScramble(sobolDim1(idx), dimSeed ^ 0x7f4a7c15u);
    return min(float2(float(u0), float(u1)) * (1.0 / 4294967296.0), float2(0.99999994));
}

uint qmcDimSeed(uint2 px, uint dimPair, uint frameSalt) {
    return pcgHash(px.x + pcgHash(px.y + pcgHash(dimPair * 0x9e3779b9u + frameSalt + noiseSeed())));
}

// Light is carried in linear Rec.709, the space every input colour is authored in and the one Cycles renders in: a
// bounce's product of colours depends on the primaries (Wave 17: ACEScg's drifted from Cycles', orange with every bounce).

// Cycles film_clamp_light (kernel/film/light_passes.h): one light contribution (throughput x radiance x MIS)
// held by the SUM of its absolute linear Rec.709 channels against the kernel limit, reduce_add(fabs(L)) >
// limit -> L *= limit / sum. Hue is kept. `limit` is the shot's sample_clamp_direct / _indirect (raw scene units,
// <= 0 = off), and Cycles' kernel limit is THREE times it: scene/integrator.cpp sets kintegrator->sample_clamp_* =
// sample_clamp_* * 3.0f (the user value stays a per-channel level). So: sum > 3 x limit, i.e. the channel average
// against the limit (the retired megakernel's test). Wave 21 (Veach Ajar Door): Wave 17 dropped the x3 and
// held every clamped sample to a third of Cycles'; at the door's raw indirect limit (10 x 1.2 x 2^-10 = 0.0117 per
// channel) that cut the rare bright sky / hallway paths through the crack (blue) and kept the frequent warm floor
// bounces: walls lit by 2+ bounces came out 0.66x with R 0.98 / G 0.49 / B 0.28.
float3 clampLightSum(float3 c, float limit) {
    if (limit <= 0.0) return c;
    float3 r = abs(c);
    float sum = r.r + r.g + r.b;
    float kernelLimit = 3.0 * limit;
    return (sum > kernelLimit) ? c * (kernelLimit / sum) : c;
}

// Luminance (Y) of a linear Rec.709 colour.
float luma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// Luminance-preserving gamut compression of a linear Rec.709 colour with negative channels (light outside
// Rec.709: saturated neon / emitters): desaturate toward its own luminance Y = max(luma, 0) just enough that the
// lowest channel lands on 0, so a bright saturated core rolls off into a luminous, lighter core with Y unchanged,
// instead of a per-channel clip (which adds luminance on some channels' expense and shifts the hue).
// In-gamut colours (min >= 0) are returned unchanged; Y <= 0 is black.
float3 rec709GamutCompress(float3 rec) {
    float m = min(rec.r, min(rec.g, rec.b));
    if (m >= 0.0) return rec;
    float Y = max(luma(rec), 0.0);
    if (Y <= 0.0) return float3(0.0);
    float k = Y / max(Y - m, 1e-12);
    return max(float3(Y) + (rec - float3(Y)) * k, float3(0.0));
}

// CIE XYZ (D65-referred, Y = 1 white) -> linear Rec.709.
float3 xyzToRec709(float3 xyz) {
    return float3(
        dot(float3(3.2404542, -1.5371385, -0.4985314), xyz),
        dot(float3(-0.9692660, 1.8760108, 0.0415560), xyz),
        dot(float3(0.0556434, -0.2040259, 1.0572252), xyz));
}

// Per-channel normalisation of a clamped XYZ -> Rec.709 hero-wavelength weight so its mean over the 63 uniform bins of
// [425, 660] nm is (1, 1, 1).
static const float3 SPECTRAL_WEIGHT_NORM = float3(1.4053181, 2.0699773, 2.3682660);

float3 fresnelSchlick(float cosTheta, float3 F0) {
    float x = clamp(1.0 - cosTheta, 0.0, 1.0);
    float x2 = x * x;
    return F0 + (1.0 - F0) * (x2 * x2 * x);
}

// Conductor F82-tint Fresnel (Gulbrandsen 2014 edge tint as OpenPBR / Hoffman 2019 'F82-tint' Schlick): Schlick(F0)
// minus a mu (1 - mu)^6 term that lands exactly on Schlick(F0, mu_b) x tint at mu_b = 1/7 (82 deg). tint 1 = Schlick.
float3 fresnelF82Tint(float cosTheta, float3 F0, float3 tint) {
    float3 Fs = fresnelSchlick(cosTheta, F0);
    if (all(tint == float3(1.0))) return Fs;
    static const float MU_B = 1.0 / 7.0;
    static const float DENOM = MU_B * 0.39657341;  // mu_b * (1 - mu_b)^6
    float3 b = fresnelSchlick(MU_B, F0) * (float3(1.0) - tint) / DENOM;
    float c = saturate(cosTheta);
    float omc = 1.0 - c;
    float omc3 = omc * omc * omc;
    return saturate(Fs - b * (c * omc3 * omc3));
}

// Beer-Lambert absorption coefficient of a solid dielectric (0 when thin-walled or in the white furnace).
float3 glassSigmaA(GpuMaterial mat) {
    if ((gCam.sceneParams.z & 1u) != 0u || (mat.texIds1.z & 0x40u) != 0u) return float3(0.0);
    return max(mat.sigmaA.rgb, float3(0.0));
}

// Dielectric surface transmission tint when Beer-Lambert absorption is off (linear Rec.709 base colour in [0, 1]).
float3 glassSurfaceTint(GpuMaterial mat) {
    if ((gCam.sceneParams.z & 1u) != 0u) return float3(1.0);
    return clamp(mat.baseColorAlpha.rgb, float3(0.0), float3(1.0));
}

// Orthonormal basis (Duff et al. 2017)
void buildOnb(float3 n, out float3 t, out float3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bb = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * bb, -s * n.x);
    b = float3(bb, s + n.y * n.y * a, -n.y);
}

// Ray offset along geometric normal to prevent self-intersection (Wachter & Binder 2019)
float3 offsetRay(float3 p, float3 n) {
    static const float origin = 1.0 / 32.0;
    static const float float_scale = 1.0 / 65536.0;
    static const float int_scale = 256.0;
    int3 of_i = int3(int(int_scale * n.x), int(int_scale * n.y), int(int_scale * n.z));
    float3 p_i = float3(
        asfloat(asint(p.x) + ((p.x < 0.0) ? -of_i.x : of_i.x)),
        asfloat(asint(p.y) + ((p.y < 0.0) ? -of_i.y : of_i.y)),
        asfloat(asint(p.z) + ((p.z < 0.0) ? -of_i.z : of_i.z))
    );
    return float3(
        abs(p.x) < origin ? p.x + float_scale * n.x : p_i.x,
        abs(p.y) < origin ? p.y + float_scale * n.y : p_i.y,
        abs(p.z) < origin ? p.z + float_scale * n.z : p_i.z
    );
}

float3 transformPoint3x4(float4 r0, float4 r1, float4 r2, float3 p) {
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}

float3 transformDir3x3(float4 r0, float4 r1, float4 r2, float3 v) {
    return float3(dot(r0.xyz, v), dot(r1.xyz, v), dot(r2.xyz, v));
}

float unsnorm16(uint bits) {
    int s = int(bits & 0xFFFFu);
    if (s >= 32768) s -= 65536;
    return max(float(s) / 32767.0, -1.0);
}

float3 unpackVertexNormal(uint bits) {
    float x = unsnorm16(bits);
    float y = unsnorm16(bits >> 16u);
    float z = 1.0 - abs(x) - abs(y);
    float t = max(-z, 0.0);
    x += (x >= 0.0) ? -t : t;
    y += (y >= 0.0) ? -t : t;
    float l = max(length(float3(x, y, z)), 1e-20);
    return float3(x, y, z) / l;
}

float4 unpackVertexTangent(uint bits) {
    float3 t = unpackVertexNormal(bits & ~1u);
    float sign = ((bits & 1u) != 0u) ? -1.0 : 1.0;
    return float4(t, sign);
}

float srgbByteToLinear(uint b) {
    float s = float(b & 0xFFu) / 255.0;
    return (s <= 0.04045) ? (s / 12.92) : pow((s + 0.055) / 1.055, 2.4);
}

float4 unpackVertexColor(uint c) {
    if (c == 0xFFFFFFFFu) return float4(1.0, 1.0, 1.0, 1.0);
    return float4(
        srgbByteToLinear(c),
        srgbByteToLinear(c >> 8u),
        srgbByteToLinear(c >> 16u),
        float((c >> 24u) & 0xFFu) / 255.0
    );
}

// bit0 = SVM surface graph, bit1 = SVM bump graph, bit2 = subsurface, bit3 = the material needs the extended shade
// kernel (renderer.rs shade_route_bits_u32; wavefront.slang WF_P2_EXT_SPLIT)
uint instanceShadeRoute(GpuInstance inst) {
    return asuint(inst.normalRow2.w) & 0xFu;
}

float2 vertexUv1(GpuInstance inst, uint localVertIdx, float2 fallbackUv0) {
    uint basePlus1 = asuint(inst.normalRow2.w) >> 4u;
    if (basePlus1 == 0u) return fallbackUv0;
    return gUv1[(basePlus1 - 1u) + localVertIdx];
}

// Generic custom primvar lookup (bindings 82 / 83, FNV-1a-64 hash of name).
// Domains: 0=Constant, 1=PerVertex (welded gVertices order), 2=PerTriangle, one float4 each; 3=along each strand (one
// more value than the strand has segments), 4=PerStrand, their `comps` floats each back to back (rostrum_rt_ffi.h).
float4 strandValue(uint off, uint i, uint comps) {
    float4 v = float4(0.0, 0.0, 0.0, 1.0);
    for (uint c = 0u; c < min(comps, 4u); ++c) {
        uint f = i * comps + c;
        v[c] = gAttrData[off + (f >> 2u)][f & 3u];
    }
    return comps == 1u ? float4(v.xxx, 1.0) : v;
}

bool sampleMeshAttribute(HitSurface hit, uint hashLo, uint hashHi, out float4 val, out uint comps) {
    val = float4(0.0, 0.0, 0.0, 1.0);
    comps = 0u;
    uint nInst = gAttrTable[0].x;
    if (hit.instanceIdx >= nInst) return false;
    uint4 entry = gAttrTable[1u + hit.instanceIdx];
    uint descStart = entry.x;
    uint descCount = entry.y;
    if (descCount == 0u) return false;
    for (uint k = 0u; k < descCount; ++k) {
        uint4 r0 = gAttrTable[descStart + k * 2u];
        if (r0.x != hashLo || r0.y != hashHi) continue;
        uint domain = r0.z;
        uint off = r0.w;
        comps = gAttrTable[descStart + k * 2u + 1u].x;
        if (domain == 0u) {
            val = gAttrData[off];
        } else if (domain == 1u) {
            GpuInstance inst = gInstances[hit.instanceIdx];
            uint i0 = gIndices[inst.indexOffset + hit.primIdx * 3u + 0u];
            uint i1 = gIndices[inst.indexOffset + hit.primIdx * 3u + 1u];
            uint i2 = gIndices[inst.indexOffset + hit.primIdx * 3u + 2u];
            float w0 = 1.0 - hit.bary.x - hit.bary.y;
            val = gAttrData[off + i0] * w0 + gAttrData[off + i1] * hit.bary.x + gAttrData[off + i2] * hit.bary.y;
        } else if (domain == 2u) {
            val = gAttrData[off + hit.primIdx];
        } else if (domain == 3u) {
            // every strand before this one has one value more than segments
            uint at = hit.strandSeg + hit.strand;
            val = lerp(strandValue(off, at, comps), strandValue(off, at + 1u, comps), saturate(hit.strandU));
        } else {
            val = strandValue(off, hit.strand, comps);
        }
        return true;
    }
    return false;
}

struct HitSurface {
    float3 pos;
    float3 prevPos;
    float3 localPos;
    float3 incoming;
    float3 geomNormal;
    float3 shadeNormal;
    float3 tangent;
    float2 uv;
    float2 uv1;
    float2 bary;  // in-register only: triangle bary (b1, b2) or curve (u, h) for generic primvar interpolation
    float4 vertexColor;
    float t;
    uint instanceIdx;
    uint primIdx;
    // hair only: the segment in its mesh, the strand it is of (cvSegStrand) and the place along it, 0..1 (custom primvars)
    uint strandSeg;
    uint strand;
    float strandU;
    uint materialIdx;
    uint objectId;
    bool frontFace;
    bool isHair;
    bool isShadowCatcher;
    bool isHoldout;
    float3 displayColor;
    // Luna v3 M2 ray cones (wavefront only; 0 everywhere else = mip 0 and every noise octave, as before):
    // coneWidth = |cone width| at this hit in world units (metres); texLodBase = every term of the RTG ray-cone mip
    // LOD except the texture's own size: log2(uvArea / worldArea) / 2 + log2(coneWidth) - log2(max(|n.d|, 0.05)).
    float coneWidth;
    float texLodBase;
    // LUNA-NEXT rank 11: the hit triangle's UV map as world-space gradients (ray_cones.slang rayConeUvJacobian; set
    // with the cone, zero elsewhere): with coneWidth they give the footprint's anisotropic UV gradients for
    // SampleGrad (sampleHitTex), so textures stay crisp along a sloped floor instead of blurring to the ray's mip.
    float3 dUdP;
    float3 dVdP;
};

// Mip level for texture texId at this hit (0 when the hit carries no cone). SampleLevel clamps to the last mip.
float hitTexLod(HitSurface hit, uint texId) {
    if (!(hit.coneWidth > 0.0)) return 0.0;
    uint tw, th, levels;
    gTextures[NonUniformResourceIndex(texId)].GetDimensions(0u, tw, th, levels);
    float lod = hit.texLodBase + 0.5 * log2(max(float(tw) * float(th), 1.0));
    return clamp(rcFinite(lod, 0.0), 0.0, max(float(levels) - 1.0, 0.0));
}

// ---- Luna M5 Slice B: sparse virtual texture streaming (renderer.rs TEX_FEEDBACK_BIND / TEX_RESIDENCY_BIND) ----
// Big textures (>= 2048 texels on a side) live in a Vulkan sparse-residency image whose fine levels stream in and out
// of a fixed page pool (sparse_tex.rs / textures.rs SparseTexturePool). Every lookup that goes through
// sampleSparseTex
//   * reports the mip it wanted, for the cell of the texture's grid it falls in: InterlockedMin into gTexFeedback; the
//     host clears the buffer to 0xFFFFFFFF after reading it once a frame and streams in the tiles that were asked for;
//   * never samples a tile that is not bound: its LOD is clamped to the finest level its cell may sample.
// gTexResidency[0] = the number of bindless slots it covers, 0 (the zeroed dummy buffer the host binds while no texture
// streams) turns both off. gTexResidency[1 + texId] = where the texture's words begin, 0 = it is not streamed; there
// (renderer.rs sparse_cell_layout / write_cell_residency) (cells across << 16) | cells down, then one word per cell
// (row-major) = the finest level a lookup in that cell may sample (every tile under it and its neighbours resident from
// there to the tail). gTexFeedback has the same words without the slots before them. The lookup's cell is taken at both
// its wrapped and its clamped UV (the sampler's address mode isn't known here), the coarser of the two kept and both
// told. RT_SPARSE_TEX=0 (raster.slang: its own descriptor layout, it samples the ordinary preview copies) compiles
// sampleSparseTex down to a plain SampleLevel.
#ifndef RT_SPARSE_TEX
#define RT_SPARSE_TEX 1
#endif
#if RT_SPARSE_TEX
[[vk::binding(52, 0)]] RWStructuredBuffer<uint> gTexFeedback;
[[vk::binding(53, 0)]] StructuredBuffer<uint> gTexResidency;
#endif

#if RT_SPARSE_TEX
// The cell of a streamed texture's g.x x g.y grid holding uv (in [0, 1) after the caller's wrap or clamp).
uint sparseCellOf(float2 uv, uint2 g) {
    uint2 c = min(uint2(max(uv, 0.0) * float2(g)), g - 1u);
    return c.y * g.x + c.x;
}

// The finest level a lookup of slot texId (< slots = gTexResidency[0]) at uv may sample (0: it is not streamed); a finer
// `want` is told to the host (only a level the cell lacks is news: it keeps the atomics off the common path).
uint sparseFinest(uint slots, uint texId, float2 uv, uint want) {
    uint head = gTexResidency[1u + texId];
    if (head == 0u) return 0u;
    uint2 g = uint2(max(gTexResidency[head] >> 16, 1u), max(gTexResidency[head] & 0xFFFFu, 1u));
    uint cw = sparseCellOf(uv - floor(uv), g);
    uint cc = sparseCellOf(saturate(uv), g);
    uint fw = gTexResidency[head + 1u + cw];
    uint fc = gTexResidency[head + 1u + cc];
    if (want < fw) InterlockedMin(gTexFeedback[head - slots + cw], want);
    if (cc != cw && want < fc) InterlockedMin(gTexFeedback[head - slots + cc], want);
    return max(fw, fc);
}
#endif

float4 sampleSparseTex(uint texId, float2 uv, float lod) {
#if RT_SPARSE_TEX
    uint slots = gTexResidency[0];
    if (texId < slots) lod = max(lod, float(sparseFinest(slots, texId, uv, uint(max(floor(lod), 0.0)))));
#endif
    return gTextures[NonUniformResourceIndex(texId)].SampleLevel(uv, lod);
}

// sampleSparseTex with UV gradients (SampleGrad: the anisotropic sampler filters along the footprint's major axis at
// the minor axis's mip). The level reported / checked against residency is the one an 8x anisotropic sampler reads:
// the minor axis's, or the major's / 8 on a longer ellipse. A streamed texture whose level is not bound samples the
// finest bound level instead (SampleLevel: a gradient sample could reach unbound pages).
float4 sampleSparseTexGrad(uint texId, float2 uv, float2 dUVdx, float2 dUVdy) {
#if RT_SPARSE_TEX
    uint slots = gTexResidency[0];
    if (texId < slots) {
        if (gTexResidency[1u + texId] > 0u) {
            uint tw, th, levels;
            gTextures[NonUniformResourceIndex(texId)].GetDimensions(0u, tw, th, levels);
            float2 size = float2(float(tw), float(th));
            float a = length(dUVdx * size);
            float b = length(dUVdy * size);
            float lod = log2(max(max(min(a, b), max(a, b) * 0.125), 1e-8));
            lod = clamp(rcFinite(lod, 0.0), 0.0, max(float(levels) - 1.0, 0.0));
            uint want = uint(floor(lod));
            uint finest = sparseFinest(slots, texId, uv, want);
            if (finest > 0u && want <= finest) return gTextures[NonUniformResourceIndex(texId)].SampleLevel(uv, max(lod, float(finest)));
        }
    }
#endif
    return gTextures[NonUniformResourceIndex(texId)].SampleGrad(uv, dUVdx, dUVdy);
}

// UDIM tile table at gSvmData[off] (engine/src/udim.rs's layout, the one svm.slang's image node and the material
// slots read): (tile count, fallback texture id as bits, 0, 0), then the texture id of every tile 1001..1100 in
// order, 4 a float4 (TEX_NONE = no file). Returns the texture a UV samples and the UV inside it: its tile's texture
// with the UV moved into the tile's square, else the fallback at the UV as given.
uint udimTableLookup(uint off, float2 uv, out float2 tileUv) {
    tileUv = uv;
    uint texId = asuint(gSvmData[off].y);
    int tx = int(floor(uv.x));
    int ty = int(floor(uv.y));
    if (tx >= 0 && tx < 10 && ty >= 0 && ty < 10) {
        uint tile = uint(ty * 10 + tx);
        float4 row = gSvmData[off + 1u + tile / 4u];
        uint t = tile & 3u;
        uint tileTex = asuint(t == 0u ? row.x : (t == 1u ? row.y : (t == 2u ? row.z : row.w)));
        if (tileTex != TEX_NONE) {
            texId = tileTex;
            tileUv = float2(uv.x - float(tx), uv.y - float(ty));
        }
    }
    return texId;
}

// A material slot's texture at uv and the UV to sample it at: the slot's own texture, unless the material carries a
// UDIM table for that slot (GpuMaterial.udimTables: offset + 1, 0 = none), whose tile the UV falls in.
uint matSlotTex(uint slotTex, uint udimTable, float2 uv, out float2 slotUv) {
    slotUv = uv;
    if (udimTable == 0u || slotTex == TEX_NONE) return slotTex;
    return udimTableLookup(udimTable - 1u, uv, slotUv);
}

// A material texture at this hit (LUNA-NEXT rank 11): with a ray cone, SampleGrad from the footprint's anisotropic UV
// gradients (rayConeUvGradientsJ on the hit's UV map); without one (or on a degenerate UV map), the cone's isotropic
// mip as before (hitTexLod: mip 0 with no cone). The gradients follow the mesh UV map, as hitTexLod's LOD does.
float4 sampleHitTex(HitSurface hit, uint texId, float2 uv) {
    if (hit.coneWidth > 0.0 && (any(hit.dUdP != float3(0.0, 0.0, 0.0)) || any(hit.dVdP != float3(0.0, 0.0, 0.0)))) {
        float2 dx, dy;
        rayConeUvGradientsJ(hit.coneWidth, -hit.incoming, hit.geomNormal, hit.dUdP, hit.dVdP, 0.0, dx, dy);
        if (any(dx != float2(0.0, 0.0)) || any(dy != float2(0.0, 0.0))) return sampleSparseTexGrad(texId, uv, dx, dy);
    }
    return sampleSparseTex(texId, uv, hitTexLod(hit, texId));
}

// The procedural footprint every SVM noise node of the current material evaluation fades its octaves against
// (world units; 0 = no fading). evaluateMaterial sets it from HitSurface.coneWidth.
static float gRcFootprint = 0.0;
// The ray that brought us to the surface being shaded, for the Light Path block (svm_more.slang svmRayInfo), as Cycles
// counts it. gPathKind: 1 the camera's, 2 a shadow's, 4 diffuse, 8 glossy, 16 reflected, 32 transmitted, 64 singular,
// 128 scattered in a volume. gPathDepth, 6 bits each: bounces, diffuse, glossy, see-through, transmitted.
static uint gPathKind = 1u;
static uint gPathDepth = 0u;
void pathIsDiffuse(uint bounces) { gPathKind = 4u | 16u; gPathDepth = min(bounces, 63u) * 65u; }
void pathIsGlossy(uint bounces, bool through) {
    uint n = min(bounces, 63u);
    gPathKind = through ? 32u : (8u | 16u);
    gPathDepth = n | (through ? n << 24u : n << 12u);
}
// Wave 13: UV change per metre along the bump frame's T / B (bsdf.slang hitBumpFrame), for svmRunBumpDual's UV
// derivatives; set by evaluateMaterial right before the dual pass.
static float2 gSvmBumpUvT = float2(1.0, 0.0);
static float2 gSvmBumpUvB = float2(0.0, 1.0);

// Cycles' ensure_valid_specular_reflection (kernel/closure/bsdf_util.h; Estevez, Kulla & Conty): a shading normal N
// (smooth, normal-mapped or bumped) is valid when the mirror reflection of the view direction about it stays above
// the geometric surface. At grazing views a bumped N can tilt so far that R = reflect(-I, N) points behind Ng: the
// bounce then leaves through a single-sided wall into whatever is behind it (the sky leak on ATELIER LUMIERE's
// plaster wall), and N may even face away from I (dark terminators). When that happens N is rotated towards Ng, in
// the plane of N and Ng, just far enough that dot(R', Ng) = threshold. The result always has dot(N', Ng) > 0 and
// dot(N', I) > 0.
//   Ng: unit geometric normal on the viewer's side (HitSurface.geomNormal); I: unit direction towards the viewer
//   (HitSurface.incoming = -rayDir); N: unit shading normal. A zero I (callers without a view) returns N unchanged.
float3 ensureValidReflection(float3 Ng, float3 I, float3 N) {
    float3 R = 2.0 * dot(N, I) * N - I;
    float Iz = max(dot(I, Ng), 0.0);
    // reflection rays may always be at least as shallow as the incoming ray
    float threshold = min(0.9 * Iz, 0.01);
    if (dot(Ng, R) >= threshold) return N;

    // frame: Z = Ng, X = the part of N orthogonal to Ng (N lies in the X-Z plane, so does N')
    float3 Xr = N - dot(N, Ng) * Ng;
    float xl = length(Xr);
    float3 X = (xl > 1e-7) ? (Xr / xl) : N;
    float Ix = dot(I, X);
    // solve 4 a Nz^4 - 2 b Nz^2 + c = 0 for the one root with 2 sqrt(1 - Nz^2) Ix Nz = t + Iz (1 - 2 Nz^2)
    float a = Ix * Ix + Iz * Iz;
    if (a < 1e-12) return Ng;
    float b = 2.0 * (a + Iz * threshold);
    float c = (threshold + Iz) * (threshold + Iz);
    float disc = sqrt(max(b * b - 4.0 * a * c, 0.0));
    float Nz2 = (Ix < 0.0) ? (0.25 * (b + disc) / a) : (0.25 * (b - disc) / a);
    float Nx = sqrt(max(1.0 - Nz2, 0.0));
    float Nz = sqrt(max(Nz2, 0.0));
    return Nx * X + Nz * Ng;
}

// ---- LUNA-NEXT rank 5: curve instances ----
// A hair / fur mesh is analytic segments (rt_set_mesh_curves) and has a BLAS of them, no triangles: hardware linear
// swept spheres (VK_NV_ray_tracing_linear_swept_spheres; the hit is committed like a triangle) or procedural AABBs
// whose candidates the ray-query loops intersect (CV_PROCEDURAL). Its GpuInstance carries INST_FLAG_CURVES in
// normalRow1.w (a float of flag bits, raster.slang instanceFlags) and its first row in gCvSegments (cvLoad) as
// displayColor.w's bits (renderer.rs build_instance_lists). A curve hit's "barycentrics" are (u, h * 0.5 + 0.5): the
// curve parameter and the signed offset across the strand (curves.slang CurveHit.u / v).
static const uint INST_FLAG_CURVES = 2u;
static const uint INST_FLAG_PRIM_COLOR = 4u;
static const uint INST_FLAG_ITEMS = 8u;  // each instance of this mesh is an item of its own (shownId)

bool instIsCurves(GpuInstance inst) {
    return (uint(inst.normalRow1.w + 0.5) & INST_FLAG_CURVES) != 0u;
}

// What the id passes (sample 0's, cryptomatte) say a hit is: the instance's slot where each instance is an item of its
// own (items of one shape share one mesh), else the object with SHOWN_OBJECT set: a scatter's copies are one thing.
// The slots become numbers when the passes are read back (scene_geometry.rs number_ids).
static const uint SHOWN_OBJECT = 0x80000000u;
uint shownId(uint instIdx, uint objectId) {
    bool items = (uint(gInstances[instIdx].normalRow1.w + 0.5) & INST_FLAG_ITEMS) != 0u;
    return items ? instIdx : (SHOWN_OBJECT | objectId);
}

bool instHasPrimColor(GpuInstance inst) {
    return (uint(inst.normalRow1.w + 0.5) & INST_FLAG_PRIM_COLOR) != 0u;
}

uint instCurveBase(GpuInstance inst) {
    return asuint(inst.displayColor.w);
}

// Object space of an instance: M^-1 = transpose(the normal rows, M^-T).
float3 instWorldToObjectDir(GpuInstance inst, float3 d) {
    return inst.normalRow0.xyz * d.x + inst.normalRow1.xyz * d.y + inst.normalRow2.xyz * d.z;
}

float3 instWorldToObjectPoint(GpuInstance inst, float3 p) {
    return instWorldToObjectDir(inst, p - float3(inst.modelRow0.w, inst.modelRow1.w, inst.modelRow2.w));
}

float2 cvPackHitParams(float u, float h) {
    return float2(saturate(u), saturate(h * 0.5 + 0.5));
}

#ifndef LUNA_RASTER
// The (u, h) of a hit committed like a triangle on a curve instance (a hardware linear swept sphere, the same primitive
// as intersectLinearCurve): the segment intersected again in object space right around the committed distance; a
// miss there (round-off at a silhouette) projects the hit point on the segment's axis.
float2 cvHitParams(uint instIdx, uint primIdx, float3 worldOrigin, float3 worldDir, float t) {
    GpuInstance inst = gInstances[instIdx];
    GpuCurveSegment s = cvLoad(gCvSegments, instCurveBase(inst), primIdx);
    float3 oro = instWorldToObjectPoint(inst, worldOrigin);
    float3 ord = instWorldToObjectDir(inst, worldDir);
    float slack = max(t * 1e-3, 1e-5);
    CurveHit h = intersectCurveSegment(s, oro, ord, max(t - slack, 0.0), t + slack);
    if (h.hit) return cvPackHitParams(h.u, h.v);
    float3 p = oro + ord * t;
    float3 ab = s.p[1].xyz - s.p[0].xyz;
    float u = saturate(dot(p - s.p[0].xyz, ab) / max(dot(ab, ab), 1e-20));
    return cvPackHitParams(u, 0.0);
}

// A curve segment's position (xyz) and radius (w) and its tangent at u, in object space.
void cvSegmentAt(GpuCurveSegment s, float u, out float4 P, out float3 T) {
    float4 c0 = s.p[0], c1 = s.p[1], c2 = s.p[2], c3 = s.p[3];
    cvToBezier(cvSegBasis(s), c0, c1, c2, c3);
    P = cvBezier(c0, c1, c2, c3, u);
    float3 d = cvBezierD(c0, c1, c2, c3, u).xyz;
    float dl = length(d);
    float3 chord = c3.xyz - c0.xyz;
    T = (dl > 1e-20) ? d / dl : ((length(chord) > 1e-20) ? normalize(chord) : float3(1.0, 0.0, 0.0));
}

// Strand parameter at the segment's ends (renderer.rs / scene.h curve flags: bits 2..16 and 17..31, 15-bit unorm).
float2 cvStrandRange(uint flags) {
    return float2(float((flags >> 2u) & 0x7FFFu), float((flags >> 17u) & 0x7FFFu)) * (1.0 / 32767.0);
}

// The surface of a curve hit from its (u, h): the round tube's point at offset h across the strand as seen along
// rayDir (curves.slang hairFrame, the convention hairOffsetH inverts), or the ray-facing ribbon's.
HitSurface reconstructCurveHit(uint instIdx, uint primIdx, float2 bary, float rayT, float3 rayDir) {
    HitSurface h;
    GpuInstance inst = gInstances[instIdx];
    GpuCurveSegment s = cvLoad(gCvSegments, instCurveBase(inst), primIdx);
    float u = saturate(bary.x);
    float hh = clamp(bary.y * 2.0 - 1.0, -1.0, 1.0);
    float4 P;
    float3 T;
    cvSegmentAt(s, u, P, T);
    float3 woObj = -instWorldToObjectDir(inst, rayDir);
    HairFrame f = hairFrame(T, woObj);
    bool ribbon = (s.flags & CV_FLAG_SHAPE_MASK) == CV_SHAPE_RIBBON;
    float3 nObj = ribbon ? f.z : (hh * f.y + sqrt(max(1.0 - hh * hh, 0.0)) * f.z);
    float3 localP = ribbon ? (P.xyz + f.y * (hh * P.w)) : (P.xyz + nObj * P.w);

    float3 gn = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, nObj);
    float gl = length(gn);
    gn = (gl > 1e-20) ? gn / gl : -rayDir;
    if (dot(gn, rayDir) > 0.0) gn = -gn;
    float3 wt = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, T);
    wt = wt - gn * dot(wt, gn);
    float wl = length(wt);
    if (wl > 1e-12) {
        h.tangent = wt / wl;
    } else {
        float3 b;
        buildOnb(gn, h.tangent, b);
    }

    h.frontFace = true;
    h.pos = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, localP);
#if WF_NEED_MOTION
    h.prevPos = transformPoint3x4(inst.prevModelRow0, inst.prevModelRow1, inst.prevModelRow2, localP);
#else
    h.prevPos = h.pos;
#endif
    h.localPos = localP;
    h.incoming = -rayDir;
    h.geomNormal = gn;
    h.shadeNormal = gn;
    float2 range = cvStrandRange(s.flags);
    // as the prism tubes' UVs: x around the strand, y from root (0) to tip (1)
    h.uv = float2(hh * 0.5 + 0.5, lerp(range.x, range.y, u));
    h.uv1 = h.uv;
    h.bary = float2(u, hh);
    h.strandSeg = primIdx;
    h.strand = cvSegStrand(s);
    h.strandU = u;
    float4 vcol = lerp(unpackVertexColor(s.color0), unpackVertexColor(s.color1), u);
    h.vertexColor = vcol;
    h.t = rayT;
    h.instanceIdx = instIdx;
    h.primIdx = primIdx;
    h.materialIdx = inst.materialIndex;
    h.objectId = inst.objectId & OBJ_ID_MASK;
    h.isHair = (inst.objectId & 0x80000000u) != 0u;
    h.isShadowCatcher = (inst.objectId & 0x40000000u) != 0u;
    h.isHoldout = (inst.objectId & OBJ_TAG_HOLDOUT) != 0u;
    h.displayColor = inst.displayColor.rgb * vcol.rgb;
    h.coneWidth = 0.0;
    h.texLodBase = 0.0;
    h.dUdP = float3(0.0, 0.0, 0.0);
    h.dVdP = float3(0.0, 0.0, 0.0);
    return h;
}

// One procedural candidate of ray query q (a curve segment's AABB): the segment intersected in object space, a hit
// closer than the committed one committed, its (u, h) left in uhOut. Expands to an `if`, so `else CV_PROCEDURAL(...)`
// chains after a triangle branch.
#define CV_PROCEDURAL(q, rayTMax, uhOut) \
    if ((q).CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) { \
        float cvTop_ = ((q).CommittedStatus() != COMMITTED_NOTHING) ? (q).CommittedRayT() : (rayTMax); \
        CurveHit cvH_ = intersectCurveSegment( \
            cvLoad(gCvSegments, instCurveBase(gInstances[(q).CandidateInstanceID()]), (q).CandidatePrimitiveIndex()), \
            (q).CandidateObjectRayOrigin(), (q).CandidateObjectRayDirection(), (q).RayTMin(), cvTop_); \
        if (cvH_.hit && cvH_.t < cvTop_) { \
            uhOut = cvPackHitParams(cvH_.u, cvH_.v); \
            (q).CommitProceduralPrimitiveHit(cvH_.t); \
        } \
    }
#endif

// Reconstruct full interpolated hit surface from RayQuery committed hit
HitSurface reconstructHit(uint instIdx, uint primIdx, float2 bary, float rayT, float3 rayDir) {
    HitSurface h;
    GpuInstance inst = gInstances[instIdx];
#ifndef LUNA_RASTER
    if (instIsCurves(inst)) return reconstructCurveHit(instIdx, primIdx, bary, rayT, rayDir);
#endif
    uint i0 = gIndices[inst.indexOffset + primIdx * 3u + 0u];
    uint i1 = gIndices[inst.indexOffset + primIdx * 3u + 1u];
    uint i2 = gIndices[inst.indexOffset + primIdx * 3u + 2u];

    GpuVertex v0 = gVertices[inst.vertexOffset + i0];
    GpuVertex v1 = gVertices[inst.vertexOffset + i1];
    GpuVertex v2 = gVertices[inst.vertexOffset + i2];

    float w0 = 1.0 - bary.x - bary.y;
    float w1 = bary.x;
    float w2 = bary.y;

    float3 localP = v0.pos * w0 + v1.pos * w1 + v2.pos * w2;
    float3 n0 = unpackVertexNormal(v0.normalOct);
    float3 n1 = unpackVertexNormal(v1.normalOct);
    float3 n2 = unpackVertexNormal(v2.normalOct);
    float3 localN = n0 * w0 + n1 * w1 + n2 * w2;
    float2 uv = v0.uv0 * w0 + v1.uv0 * w1 + v2.uv0 * w2;
    float2 uv1 = vertexUv1(inst, i0, v0.uv0) * w0
        + vertexUv1(inst, i1, v1.uv0) * w1
        + vertexUv1(inst, i2, v2.uv0) * w2;
    float4 vcol = unpackVertexColor(v0.colorRgba8) * w0
        + unpackVertexColor(v1.colorRgba8) * w1
        + unpackVertexColor(v2.colorRgba8) * w2;

    // World geometric normal without transforming three vertices: cross(M a, M b) = det(M) M^-T cross(a, b), and the
    // normal rows are M^-T, so the object-space edge cross goes through them with det(M)'s sign (mirrored instances).
    float detM = dot(inst.modelRow0.xyz, cross(inst.modelRow1.xyz, inst.modelRow2.xyz));
    float3 gn = normalize(transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, cross(v1.pos - v0.pos, v2.pos - v0.pos)))
        * ((detM < 0.0) ? -1.0 : 1.0);

    float3 sn = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, localN);
    float snLen = length(sn);
    sn = (snLen > 1e-6) ? (sn / snLen) : gn;

    h.frontFace = dot(gn, rayDir) < 0.0;
    if (!h.frontFace) {
        gn = -gn;
        sn = -sn;
    }
    if (dot(sn, gn) < 0.0) {
        sn = -sn;
    }

    h.pos = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, localP);
#if WF_NEED_MOTION
    h.prevPos = transformPoint3x4(inst.prevModelRow0, inst.prevModelRow1, inst.prevModelRow2, localP);
#else
    h.prevPos = h.pos;
#endif
    h.localPos = localP;
    h.incoming = -rayDir;
    h.geomNormal = gn;
    h.shadeNormal = sn;

    float3 localT = unpackVertexTangent(v0.tangentOctSign).xyz * w0
        + unpackVertexTangent(v1.tangentOctSign).xyz * w1
        + unpackVertexTangent(v2.tangentOctSign).xyz * w2;
    float3 worldT = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, localT);
    float tLen = length(worldT);
    if (tLen > 1e-5) {
        worldT = normalize(worldT - sn * dot(worldT, sn));
        h.tangent = worldT;
    } else {
        float3 b;
        buildOnb(sn, h.tangent, b);
    }

    h.uv = uv;
    h.uv1 = uv1;
    h.bary = bary;
    h.vertexColor = vcol;
    h.t = rayT;
    h.instanceIdx = instIdx;
    h.primIdx = primIdx;
    h.materialIdx = inst.materialIndex;
    h.objectId = inst.objectId & OBJ_ID_MASK;
    h.isHair = (inst.objectId & 0x80000000u) != 0u;
    h.strandSeg = 0u;
    h.strand = 0u;
    h.strandU = 0.0;
#ifndef LUNA_RASTER
    if (h.isHair) {
        // a strand traced as a tube (curves.rs tubes): 6 triangles a segment, the last corner of each at the segment's
        // end, and the middle one of every other
        h.strandSeg = primIdx / 6u;
        h.strand = cvLoadBasisStrand(gCvSegments, instCurveBase(inst), h.strandSeg) >> 2u;
        h.strandU = (primIdx & 1u) == 0u ? bary.y : bary.x + bary.y;
    }
#endif
    h.isShadowCatcher = (inst.objectId & 0x40000000u) != 0u;
    h.isHoldout = (inst.objectId & OBJ_TAG_HOLDOUT) != 0u;
    h.displayColor = inst.displayColor.rgb * vcol.rgb;
    h.coneWidth = 0.0;
    h.texLodBase = 0.0;
    h.dUdP = float3(0.0, 0.0, 0.0);
    h.dVdP = float3(0.0, 0.0, 0.0);
    return h;
}

// The hit triangle's UV map (uv0) as world-space gradients (rayConeUvJacobian); zero for a degenerate triangle.
// Callers that carry a ray cone set HitSurface.dUdP / dVdP from it (wavefront.slang, with coneWidth). Zero on a curve,
// which has no triangles: its textures take the cone's isotropic mip.
void hitUvJacobian(uint instIdx, uint primIdx, out float3 dUdP, out float3 dVdP) {
    GpuInstance inst = gInstances[instIdx];
    if (instIsCurves(inst)) {
        dUdP = float3(0.0, 0.0, 0.0);
        dVdP = float3(0.0, 0.0, 0.0);
        return;
    }
    uint i0 = gIndices[inst.indexOffset + primIdx * 3u + 0u];
    uint i1 = gIndices[inst.indexOffset + primIdx * 3u + 1u];
    uint i2 = gIndices[inst.indexOffset + primIdx * 3u + 2u];
    GpuVertex v0 = gVertices[inst.vertexOffset + i0];
    GpuVertex v1 = gVertices[inst.vertexOffset + i1];
    GpuVertex v2 = gVertices[inst.vertexOffset + i2];
    float3 e1 = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, v1.pos - v0.pos);
    float3 e2 = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, v2.pos - v0.pos);
    float3 n;
    rayConeUvJacobian(e1, e2, v0.uv0, v1.uv0, v2.uv0, n, dUdP, dVdP);
}

// The hit's world position one frame ago (motion vectors), from its object-space position.
float3 reconstructPrevPos(HitSurface h) {
    GpuInstance inst = gInstances[h.instanceIdx];
    return transformPoint3x4(inst.prevModelRow0, inst.prevModelRow1, inst.prevModelRow2, h.localPos);
}

// The camera ray through film position px + jitter (pixels; jitter may leave [0, 1) under a wide filter).
void generateCameraRayAt(uint2 px, float2 jitter, uint W, uint H, bool interactive, inout uint rng, out float3 origin, out float3 dir, float2 lensU) {
    float2 uv01 = (float2(px) + jitter) / float2(W, H);
    float2 ndc = uv01 * 2.0 - 1.0;

    int panoType = int(round(gCam.panoParams.x));
    bool isOrtho = (gCam.sceneParams.z & 8u) != 0u;
    if (!interactive && panoType >= 0 && !isOrtho) {
        float3 right = gCam.camRightFov.xyz;
        float3 up = gCam.camUpAspect.xyz;
        float3 fwd = gCam.camForwardFocus.xyz;
        origin = gCam.camPosNear.xyz;
        if (panoType == 0) {
            // Equirectangular 360x180
            float phi = (uv01.x - 0.5) * TWO_PI;
            float theta = (0.5 - uv01.y) * PI;
            float cp = cos(theta);
            float3 localDir = float3(sin(phi) * cp, sin(theta), cos(phi) * cp);
            dir = normalize(right * localDir.x + up * localDir.y + fwd * localDir.z);
            origin += dir * gCam.clipParams.x;  // Phase 1A: near clip along the ray (cameraClipTMax)
            return;
        } else {
            // Fisheye equidistant (1) / equisolid (2)
            float aspect = float(W) / max(float(H), 1.0);
            float2 p = float2(ndc.x * aspect, ndc.y);
            float r = length(p);
            float fov = max(gCam.panoParams.y, 0.05);
            float theta = (panoType == 2)
                ? 2.0 * asin(clamp(r * sin(fov * 0.25), -1.0, 1.0))
                : r * (fov * 0.5);
            float2 d2 = (r > 1e-6) ? (p / r) : float2(1.0, 0.0);
            float st = sin(min(theta, PI));
            float ct = cos(min(theta, PI));
            dir = normalize(right * (d2.x * st) + up * (d2.y * st) + fwd * ct);
            origin += dir * gCam.clipParams.x;  // Phase 1A: near clip along the ray (cameraClipTMax)
            return;
        }
    }

    float4 pNear = mul(gCam.invViewProj, float4(ndc.x, ndc.y, 0.0, 1.0));
    float4 pFar  = mul(gCam.invViewProj, float4(ndc.x, ndc.y, 1.0, 1.0));
    pNear /= pNear.w;
    pFar  /= pFar.w;

    if (isOrtho) {
        origin = pNear.xyz;
        dir = normalize(pFar.xyz - pNear.xyz);
    } else {
        origin = gCam.camPosNear.xyz;
        dir = normalize(pFar.xyz - origin);
        float aperture = gCam.camUpAspect.w;
        float focusDist = gCam.camForwardFocus.w;
        if (aperture > 1e-5 && focusDist > 1e-3) {
            float2 u = (lensU.x >= 0.0) ? lensU : rand02(rng);
            float blades = gCam.lensParams.x;
            float2 bokeh;
            if (blades >= 2.5) {
                float nb = floor(blades + 0.5);
                float wedge = TWO_PI / nb;
                float bi = floor(u.x * nb);
                float fu = frac(u.x * nb);
                float a0 = bi * wedge;
                float a1 = (bi + 1.0) * wedge;
                float s0 = sqrt(u.y);
                float s1 = s0 * fu;
                float s2 = s0 * (1.0 - fu);
                float2 p0 = float2(cos(a0), sin(a0));
                float2 p1 = float2(cos(a1), sin(a1));
                bokeh = p0 * s1 + p1 * s2;
            } else {
                // Shirley-Chiu concentric disk mapping preserves 2D Sobol QMC stratification
                float2 off = u * 2.0 - 1.0;
                if (off.x == 0.0 && off.y == 0.0) {
                    bokeh = float2(0.0, 0.0);
                } else {
                    float r, theta;
                    if (abs(off.x) > abs(off.y)) {
                        r = off.x;
                        theta = (PI * 0.25) * (off.y / off.x);
                    } else {
                        r = off.y;
                        theta = (PI * 0.5) - (PI * 0.25) * (off.x / off.y);
                    }
                    bokeh = float2(r * cos(theta), r * sin(theta));
                }
            }
            float rot = gCam.lensParams.y;
            float cr = cos(rot), sr = sin(rot);
            float2 rotated = float2(bokeh.x * cr - bokeh.y * sr, bokeh.x * sr + bokeh.y * cr);
            float ratio = max(gCam.lensParams.z, 0.1);
            float rs = sqrt(ratio);
            rotated = float2(rotated.x / rs, rotated.y * rs) * aperture;

            float3 lensOffset = gCam.camRightFov.xyz * rotated.x + gCam.camUpAspect.xyz * rotated.y;
            float ft = focusDist / max(dot(dir, gCam.camForwardFocus.xyz), 1e-4);
            float3 focusPt = origin + dir * ft;
            origin += lensOffset;
            dir = normalize(focusPt - origin);
        }
        // Phase 1A: the camera's near clip plane (an orthographic ray already starts on it: pNear)
        origin += dir * (gCam.clipParams.x / max(dot(dir, gCam.camForwardFocus.xyz), 1e-4));
    }
}

// Phase 1A: how far a camera ray goes (from its origin on the near plane) before the camera's far clip plane:
// planar for a perspective / orthographic camera, along the ray for a panorama; 1e20 = no far clip. Past it the
// ray misses (the dome / background shows), as Cycles' clip_end.
float cameraClipTMax(float3 dir) {
    float len = gCam.clipParams.y;
    if (len >= 1e19) return 1e20;
    bool pano = int(round(gCam.panoParams.x)) >= 0 && (gCam.sceneParams.z & 12u) == 0u;  // not interactive / ortho
    return pano ? len : len / max(dot(dir, gCam.camForwardFocus.xyz), 1e-4);
}

// Primary camera ray generation (supports perspective + orthographic + panoramic/fisheye + polygonal bokeh + pixel
// filter). M4: final renders draw the film offset from the pixel filter (pixel_filter.slang samplePixelFilter: type
// gCam.fogParams1.w, width gCam.lensParams.w pixels; jitter = the two uniform numbers) and return its unit-mean
// importance weight (signed for Mitchell; 1 for box / tent / Blackman-Harris, the live viewport and DLSS-RR).
float generateCameraRayFiltered(uint2 px, float2 jitter, inout uint rng, out float3 origin, out float3 dir, float2 lensU = float2(-1.0, -1.0)) {
    uint W = gCam.frameParams.x;
    uint H = gCam.frameParams.y;
    bool interactive = (gCam.sceneParams.z & 4u) != 0u;
    bool dlssRr = (gCam.aovFlags.x & 16u) != 0u;
    float fw = gCam.lensParams.w;
    float filterWeight = 1.0;
    if (!interactive && !dlssRr && fw > 0.01 && abs(jitter.x - 0.5) + abs(jitter.y - 0.5) > 1e-4) {
        PixelFilterSample pf = samplePixelFilter(uint(round(gCam.fogParams1.w)), fw, jitter);
        jitter = float2(0.5, 0.5) + pf.offset;
        filterWeight = pf.weight;
    }
    generateCameraRayAt(px, jitter, W, H, interactive, rng, origin, dir, lensU);
    return filterWeight;
}

// The G-buffer form: the same film offset, weight dropped (its callers never filter with weights other than 1).
void generateCameraRay(uint2 px, float2 jitter, inout uint rng, out float3 origin, out float3 dir, float2 lensU = float2(-1.0, -1.0)) {
    generateCameraRayFiltered(px, jitter, rng, origin, dir, lensU);
}

// Compute GL-style window depth [0, 1] from world position
float computeWindowDepth(float3 worldPos) {
    float4 clip = mul(gCam.viewProj, float4(worldPos, 1.0));
    float ndcZ = clip.z / max(abs(clip.w), 1e-6);
    // viewProj uses Vulkan [0, 1] depth; map cleanly to [0, 1]
    return clamp(ndcZ, 0.0, 1.0);
}

#ifdef LUNA_RASTER
// Raster profile: no acceleration structure. Nothing is hit, everything is visible (an AO node reads 1).
bool traceClosest(float3 origin, float3 dir, float tMin, float tMax, out HitSurface hit) {
    hit = (HitSurface)0;
    return false;
}
bool traceVisibility(float3 origin, float3 dir, float tMin, float tMax, float glassRng = -1.0) {
    return true;
}
#else
// Inline RayQuery closest hit (with alpha-threshold cutout support)
bool traceClosest(float3 origin, float3 dir, float tMin, float tMax, out HitSurface hit) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;

    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, 0x01, ray);
    float2 cvUh = float2(0.0, 0.5);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint instIdx = q.CandidateInstanceID();
            uint primIdx = CANDIDATE_PRIM(q);
            GpuInstance inst = gInstances[instIdx];
            if (instIsCurves(inst)) {
                // a hardware swept sphere of a non-opaque hair instance: strands have no cut-out
                q.CommitNonOpaqueTriangleHit();
                continue;
            }
            GpuMaterial mat = gMaterials[inst.materialIndex];
            float thresh = mat.sheenParams.z;
            float alpha = mat.baseColorAlpha.a;
            if (mat.texIds1.y != TEX_NONE) {
                uint i0 = gIndices[inst.indexOffset + primIdx * 3u + 0u];
                uint i1 = gIndices[inst.indexOffset + primIdx * 3u + 1u];
                uint i2 = gIndices[inst.indexOffset + primIdx * 3u + 2u];
                GpuVertex v0 = gVertices[inst.vertexOffset + i0];
                GpuVertex v1 = gVertices[inst.vertexOffset + i1];
                GpuVertex v2 = gVertices[inst.vertexOffset + i2];
                float2 bary = q.CandidateTriangleBarycentrics();
                float w0 = 1.0 - bary.x - bary.y;
                float2 uv = v0.uv0 * w0 + v1.uv0 * bary.x + v2.uv0 * bary.y;
                float2 ouv;
                uint otex = matSlotTex(mat.texIds1.y, mat.udimTables.x, uv, ouv);  // a UDIM opacity: its own tile
                float4 tex = sampleSparseTex(otex, ouv, 0.0);
                bool fromGrey = (mat.texIds1.z & 2u) != 0u;
                alpha *= fromGrey ? tex.r : tex.a;
            }
            if (thresh <= 0.0 || alpha >= thresh) {
                q.CommitNonOpaqueTriangleHit();
            }
        } else CV_PROCEDURAL(q, tMax, cvUh)
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
        uint ci = q.CommittedInstanceID();
        uint cp = COMMITTED_PRIM(q);
        float2 bary = instIsCurves(gInstances[ci]) ? cvHitParams(ci, cp, origin, dir, q.CommittedRayT())
                                                   : q.CommittedTriangleBarycentrics();
        hit = reconstructHit(ci, cp, bary, q.CommittedRayT(), dir);
        return true;
    }
    if (q.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT) {
        hit = reconstructHit(q.CommittedInstanceID(), COMMITTED_PRIM(q), cvUh, q.CommittedRayT(), dir);
        return true;
    }
    hit = (HitSurface)0;
    return false;
}

// One non-opaque shadow candidate (alpha cutout, stochastic alpha, glass): true = it blocks (hitKind set: 1 opaque /
// rough / thin wall, 2 smooth solid glass).
// Wave 8: the binary twin of shadowCandidateTransmit (one formula for both): it blocks where that returns 0, else
// stochastically with probability 1 - mean(transmittance) on the candidate's own uniform (glassRng >= 0), or when the
// mean is under one half (no glass random number). Smooth caustic glass returns exactly 0 there (1 with no glass
// random number), so it keeps its MNEE hand-off (hitKind 2).
bool shadowCandidateBlocks(uint instIdx, uint primIdx, float2 bary, float3 dir, float glassRng, inout uint hitKind) {
    uint k = 1u;
    float3 w = shadowCandidateTransmit(instIdx, primIdx, bary, dir, glassRng, k);
    float wMean = saturate((w.r + w.g + w.b) * (1.0 / 3.0));
    bool block;
    if (!any(w > 0.0)) {
        block = true;
    } else if (glassRng >= 0.0) {
        uint cSeed = asuint(glassRng) ^ pcgHash(instIdx * 0x9E3779B9u + primIdx * 0x85EBCA6Bu + 0x27D4EB2Du);
        block = rand01(cSeed) >= wMean;
    } else {
        block = wMean < 0.5;
    }
    if (block) hitKind = k;
    return block;
}

// Luna v3 M3 shadow linking: does instance instIdx cast shadows from the shadow-linked light linkTag - 1?
bool shadowLinkBlocks(uint instIdx, uint linkTag) {
    uint2 sm = gLights[linkTag - 1u].link.zw;
    uint4 im = gInstances[instIdx].linkMasks;
    return ((im.z & sm.x) | (im.w & sm.y)) != 0u;
}

// A shadow ray toward a shadow-linked light (linkTag = light index + 1): every triangle is a candidate (forced
// non-opaque) and only the light's blocker sets may occlude.
uint traceVisibilityLinked(RayDesc ray, float3 dir, float glassRng, uint linkTag) {
    uint hitKind = 1u;
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q;
    q.TraceRayInline(gScene, RAY_FLAG_FORCE_NON_OPAQUE, 0x02, ray);
    float2 cvUh = float2(0.0, 0.5);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint instIdx = q.CandidateInstanceID();
            if (!shadowLinkBlocks(instIdx, linkTag)) continue;
            uint k = 1u;
            if (shadowCandidateBlocks(instIdx, CANDIDATE_PRIM(q), q.CandidateTriangleBarycentrics(), dir, glassRng, k)) {
                hitKind = k;
                q.CommitNonOpaqueTriangleHit();
                q.Abort();
            }
        } else if (shadowLinkBlocks(q.CandidateInstanceID(), linkTag)) {
            CV_PROCEDURAL(q, ray.TMax, cvUh)
            if (q.CommittedStatus() != COMMITTED_NOTHING) q.Abort();
        }
    }
    return (q.CommittedStatus() == COMMITTED_NOTHING) ? 0u : hitKind;
}

// Inline RayQuery shadow / visibility ray: returns 0u if UNOCCLUDED, 1u if blocked by opaque/rough/thin-wall,
// 2u if blocked by smooth solid glass (eligible for bounce-0 MNEE refractive caustics)
// linkTag (M3 shadow linking): 0 = every occluder blocks; light index + 1 = only that light's blocker sets block.
uint traceVisibilityEx(float3 origin, float3 dir, float tMin, float tMax, float glassRng = -1.0, uint linkTag = 0u) {
    if ((gCam.aovFlags.x & 1u) == 0u) return 0u;
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;
    if (linkTag != 0u) return traceVisibilityLinked(ray, dir, glassRng, linkTag);

#if WF_ALL_OPAQUE
    // wf_shadow_opaque (no alpha, no glass in the scene): any hit blocks, first hit ends the search.
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE> qo;
    qo.TraceRayInline(gScene, RAY_FLAG_NONE, 0x02, ray);
    qo.Proceed();
    return (qo.CommittedStatus() == COMMITTED_NOTHING) ? 0u : 1u;
#else
    bool opaqueFast = (gCam.aovFlags.x & 4u) != 0u;
    uint rflags = opaqueFast
        ? (RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_OPAQUE)
        : RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    uint hitKind = 1u;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(gScene, rflags, 0x02, ray);
    float2 cvUh = float2(0.0, 0.5);
    while (q.Proceed()) {
        if (!opaqueFast && q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint k = 1u;
            if (shadowCandidateBlocks(q.CandidateInstanceID(), CANDIDATE_PRIM(q), q.CandidateTriangleBarycentrics(), dir, glassRng, k)) {
                hitKind = k;
                q.CommitNonOpaqueTriangleHit();
            }
        } else CV_PROCEDURAL(q, tMax, cvUh)
    }
    return (q.CommittedStatus() == COMMITTED_NOTHING) ? 0u : hitKind;
#endif
}

bool traceVisibility(float3 origin, float3 dir, float tMin, float tMax, float glassRng = -1.0) {
    return traceVisibilityEx(origin, dir, tMin, tMax, glassRng) == 0u;
}

// Luna (g): the one roughness below which a surface is "smooth" for the caustic estimators: smooth solid caustic glass
// (shadowCandidateTransmit's hand-off to MNEE / SMS, wavefront.slang wfIsMneeCausticGlass's cull, caustics_vcm.slang
// cvIsCausticGlassInst), the photon trace's and the SMS walks' smooth dielectric / mirror (cvIsSmoothDielectric,
// cvIsSmoothMirror) and the host's SMS caster table (sms.rs SPEC_ROUGH_MAX, the same number). One bound, so the
// glass a shadow ray hands to SMS is always glass SMS walks through.
static const float LUNA_SPEC_ROUGH_MAX = 0.08;

// One shadow candidate's spectral transmittance (traceVisibilitySpectral). float3(0) = it blocks (hitKind set: 1
// opaque / alpha cutout / fully covered, 2 smooth solid glass, left to MNEE as in shadowCandidateBlocks).
//   - alpha cutout (sheenParams.z > 0): binary, as on camera rays;
//   - smooth solid glass (transmission >= 0.95, not thin-walled, roughness < LUNA_SPEC_ROUGH_MAX) with caustics on:
//     always blocks with hitKind 2 (its refracted light is MNEE's / the path tracer's caustic, never a straight shadow
//     ray);
//   - every other transmissive surface (transmission > 0.01: rough / frosted solid glass, partly transmissive solid
//     glass, smooth glass with caustics off, thin-walled panes): the covered part passes straight through with its
//     exact Fresnel transmittance (Wave 8, ATELIER #3 / #6). Fresnel F is the unpolarised dielectric Fresnel at the
//     candidate's geometric incidence cosine and the material IOR:
//       thin-walled sheet (both faces in one candidate): transmission x baseColor x (1 - F) / (1 + F), the two-face
//         slab with its inter-reflections (1 - F)^2 / (1 - F^2): 0.923 at normal incidence for IOR 1.5, never > 1;
//       solid surface (one interface per candidate; a closed shell is crossed twice): sqrt(transmission x baseColor)
//         x (1 - F), so entering + leaving = transmission x baseColor x (1 - F_in)(1 - F_out);
//     (1 - alpha) passes straight through the uncovered part; an opaque covered part blocks.
// parts (Luna (e), spectral.slang specCandidateTransmit): (alpha, transmission, Fresnel F, thin-walled 1 / 0) of a
// candidate whose covered part passes tinted (the tint is the material's base colour); x < 0 = the answer is grey
// (0 or 1: a cutout, smooth caustic glass) and w is the whole of it.
float3 shadowCandidateTransmitParts(uint instIdx, uint primIdx, float2 bary, float3 dir, float glassRng, inout uint hitKind,
                                    out float4 parts) {
    parts = float4(-1.0, 0.0, 0.0, 0.0);
    GpuInstance inst = gInstances[instIdx];
    // LUNA-NEXT rank 5: a hardware swept sphere (a non-opaque or force-non-opaque hair instance) has no triangle to
    // read; strands block (hitKind stays 1)
    if (instIsCurves(inst)) return float3(0.0);
    GpuMaterial mat = gMaterials[inst.materialIndex];
    float thresh = mat.sheenParams.z;
    float alpha = mat.baseColorAlpha.a;
    uint i0 = gIndices[inst.indexOffset + primIdx * 3u + 0u];
    uint i1 = gIndices[inst.indexOffset + primIdx * 3u + 1u];
    uint i2 = gIndices[inst.indexOffset + primIdx * 3u + 2u];
    if (mat.texIds1.y != TEX_NONE) {
        float w0 = 1.0 - bary.x - bary.y;
        float2 uv = gVertices[inst.vertexOffset + i0].uv0 * w0 + gVertices[inst.vertexOffset + i1].uv0 * bary.x
                  + gVertices[inst.vertexOffset + i2].uv0 * bary.y;
        float2 ouv;
        uint otex = matSlotTex(mat.texIds1.y, mat.udimTables.x, uv, ouv);  // a UDIM opacity: its own tile
        float4 tex = sampleSparseTex(otex, ouv, 0.0);
        bool fromGrey = (mat.texIds1.z & 2u) != 0u;
        alpha *= fromGrey ? tex.r : tex.a;
    }
    alpha = saturate(alpha);
    float trans = saturate(mat.coatParams.w);
    bool isThinWall = (mat.texIds1.z & 0x40u) != 0u;
    // camera aov_flags bit 128: the shot's caustics are off (no MNEE): smooth glass transmits as rough glass does
    bool causticsOff = (gCam.aovFlags.x & 128u) != 0u;
    bool smoothCaustic = (trans >= 0.95) && !isThinWall && (mat.roughMetalIorSpec.x < LUNA_SPEC_ROUGH_MAX) && !causticsOff && (alpha >= 0.999);
    bool glassy = smoothCaustic || (trans > 0.01);
    if (!glassy && thresh > 0.0) {
        if (alpha >= thresh) {
            hitKind = 1u;
            return float3(0.0);
        }
        return float3(1.0);
    }

    // Incidence cosine on the triangle's geometric normal (Fresnel)
    float cosI = 1.0;
    float fAng = 0.0;
    if (glassy) {
        float3 gp0 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, gVertices[inst.vertexOffset + i0].pos);
        float3 gp1 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, gVertices[inst.vertexOffset + i1].pos);
        float3 gp2 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, gVertices[inst.vertexOffset + i2].pos);
        float3 gTriN = cross(gp1 - gp0, gp2 - gp0);
        float gLen = length(gTriN);
        cosI = (gLen > 1e-8) ? abs(dot(gTriN / gLen, dir)) : 1.0;
        float ior = max(mat.roughMetalIorSpec.z, 1.01);
        // exact unpolarised dielectric Fresnel (air <-> glass is symmetric for the transmitted fraction)
        fAng = saturate(mneeFresnelDielectric(cosI, 1.0, ior));
    }

    if (smoothCaustic) {
        // Nested-cornea dome shadow ray sentinel (-2.0): fall through to exact Fresnel transmittance (1 - F) * sqrt(T * tint)
        // instead of blocking 100% black so an iris inside smooth solid glass gets clean dome light (still blocked by opaque lids).
        if (glassRng >= -1.5) {
            // Solid glass: -1.0 = transparent to shadows (as shadowCandidateBlocks)
            if (glassRng < 0.0) return float3(1.0);
            // Wave 12: smooth solid glass always blocks a shadow ray (hitKind 2 = MNEE's cue).
            hitKind = 2u;
            return float3(0.0);
        }
    }

    float3 coveredT = float3(0.0);
    if (trans > 0.01) {
        float3 tint = saturate(mat.baseColorAlpha.rgb);
        coveredT = isThinWall ? (trans * (1.0 - fAng) / (1.0 + fAng)) * tint
                              : sqrt(trans * tint) * (1.0 - fAng);
    }
    float3 w = (1.0 - alpha) + alpha * coveredT;
    if (max(w.r, max(w.g, w.b)) <= 1e-4) {
        hitKind = 1u;
        return float3(0.0);
    }
    parts = float4(alpha, trans, fAng, isThinWall ? 1.0 : 0.0);
    return w;
}

float3 shadowCandidateTransmit(uint instIdx, uint primIdx, float2 bary, float3 dir, float glassRng, inout uint hitKind) {
    float4 parts;
    return shadowCandidateTransmitParts(instIdx, primIdx, bary, dir, glassRng, hitKind, parts);
}

// Wave 14: does a shadow ray already carry light through instance `instIdx`'s glass? True for shadow-casting glass
// that shadowCandidateTransmit lets through (thin-walled, rough, or partly transmissive: its (1 - F) straight pass
// stands for the light refracted through it); false for an opaque instance, for smooth solid caustic glass (it blocks:
// MNEE + the BSDF path carry its light) and for glass that casts no shadow at all (visibleShadow=False: the shadow ray
// skips it untouched, as Cycles', and the BSDF path through it counts on top, as Cycles' does). A BSDF ray that leaves
// such glass and reaches a sun adds nothing: NEE through the pane already counted that sunlight.
bool shadowRayPassesInstanceGlass(uint instIdx) {
    GpuInstance inst = gInstances[instIdx];
    if (inst.normalRow0.w <= 0.5) return false;          // casts no shadow (renderer.rs ray mask bit 1)
    if ((gCam.aovFlags.x & 4u) != 0u) return false;      // opaque-fast shadows: every hit blocks
    GpuMaterial mat = gMaterials[inst.materialIndex];
    float trans = saturate(mat.coatParams.w);
    if (trans <= 0.01) return false;
    bool isThinWall = (mat.texIds1.z & 0x40u) != 0u;
    bool causticsOff = (gCam.aovFlags.x & 128u) != 0u;
    bool fullAlpha = (mat.baseColorAlpha.a >= 0.999) && (mat.texIds1.y == TEX_NONE);
    bool smoothCaustic = (trans >= 0.95) && !isThinWall && (mat.roughMetalIorSpec.x < LUNA_SPEC_ROUGH_MAX) && !causticsOff && fullAlpha;
    return !smoothCaustic;
}

// Spectral shadow / visibility ray (Luna wavefront NEE + fog): the product of every transparent / thin-walled glass
// candidate's transmittance along [tMin, tMax] (a 38 % storefront pane lets 62 % through, tinted), 0 when an opaque
// blocker, an alpha cutout or smooth solid glass ends it, or when the product falls under 1e-3. visCode as
// traceVisibilityEx: 0 = reaches the light, 1 = blocked, 2 = blocked by smooth solid glass (MNEE).
// linkTag (M3 shadow linking): 0 = every occluder; light index + 1 = only that light's blocker sets.
// Candidates are visited in traversal order (not by distance); a committed blocker zeroes the result, so the
// order only matters for which blocker kind is reported.
float3 traceVisibilitySpectral(float3 origin, float3 dir, float tMin, float tMax, float glassRng, uint linkTag, out uint visCode) {
    visCode = 0u;
    if ((gCam.aovFlags.x & 1u) == 0u) return float3(1.0);
#if WF_ALL_OPAQUE
    visCode = traceVisibilityEx(origin, dir, tMin, tMax, glassRng, linkTag);
    return (visCode == 0u) ? float3(1.0) : float3(0.0);
#else
    if ((gCam.aovFlags.x & 4u) != 0u) {
        // opaque-fast mode: every hit blocks
        visCode = traceVisibilityEx(origin, dir, tMin, tMax, glassRng, linkTag);
        return (visCode == 0u) ? float3(1.0) : float3(0.0);
    }
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;
    bool linked = (linkTag != 0u);
    // ACCEPT_FIRST_HIT: the first committed blocker (an opaque triangle, or a candidate committed below) ends the
    // search; candidates that only attenuate are not committed, so the search goes on past them.
    uint rflags = linked ? (RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_NON_OPAQUE)
                         : RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    float3 vis = float3(1.0);
    uint hitKind = 1u;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(gScene, rflags, 0x02, ray);
    float2 cvUh = float2(0.0, 0.5);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) {
            if (!linked || shadowLinkBlocks(q.CandidateInstanceID(), linkTag)) {
                CV_PROCEDURAL(q, tMax, cvUh)
            }
        } else if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint instIdx = q.CandidateInstanceID();
            if (linked && !shadowLinkBlocks(instIdx, linkTag)) continue;
            uint k = 1u;
            float3 w = shadowCandidateTransmit(instIdx, CANDIDATE_PRIM(q), q.CandidateTriangleBarycentrics(), dir, glassRng, k);
            vis *= w;
            if (max(vis.r, max(vis.g, vis.b)) < 1e-3) {
                hitKind = any(w > 0.0) ? 1u : k;
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    if (q.CommittedStatus() != COMMITTED_NOTHING) {
        visCode = hitKind;
        return float3(0.0);
    }
    return vis;
#endif
}

// =====================================================================
// Manifold Next Event Estimation (MNEE — Hanika et al. 2015)
// Solves 2-interface refractive specular manifolds (x0 -> x1 -> x2 -> xL)
// with Weingarten surface curvature, 4x4 Schur-complement Newton-Raphson,
// analytic Snell focusing Jacobian determinant, and Cauchy hero-wavelength
// spectral dispersion for sharp & rainbow refractive caustics!
// =====================================================================
struct MneeVertex {
    float3 pos;
    float3 n;
    float3 T;
    float3 B;
    float3 dNdu;
    float3 dNdv;
};

float mneeFresnelDielectric(float cosThetaI, float etaI, float etaT) {
    float ci = clamp(abs(cosThetaI), 0.0, 1.0);
    float sinT2 = (etaI / etaT) * (etaI / etaT) * max(0.0, 1.0 - ci * ci);
    if (sinT2 >= 1.0) return 1.0;
    float ct = sqrt(max(0.0, 1.0 - sinT2));
    float rs = (etaI * ci - etaT * ct) / max(etaI * ci + etaT * ct, 1e-6);
    float rp = (etaT * ci - etaI * ct) / max(etaT * ci + etaI * ct, 1e-6);
    return 0.5 * (rs * rs + rp * rp);
}

float3 mneeSpectralWeight(float wlNm) {
    float t1 = (wlNm - 442.0) * ((wlNm < 442.0) ? 0.0624 : 0.0374);
    float t2 = (wlNm - 599.8) * ((wlNm < 599.8) ? 0.0264 : 0.0323);
    float t3 = (wlNm - 501.1) * ((wlNm < 501.1) ? 0.0490 : 0.0382);
    float X = 0.362 * exp(-0.5 * t1 * t1) + 1.056 * exp(-0.5 * t2 * t2) - 0.065 * exp(-0.5 * t3 * t3);
    float u1 = (wlNm - 568.8) * ((wlNm < 568.8) ? 0.0213 : 0.0247);
    float u2 = (wlNm - 530.9) * ((wlNm < 530.9) ? 0.0613 : 0.0322);
    float Y = 0.821 * exp(-0.5 * u1 * u1) + 0.286 * exp(-0.5 * u2 * u2);
    float v1 = (wlNm - 437.0) * ((wlNm < 437.0) ? 0.0845 : 0.0278);
    float v2 = (wlNm - 459.0) * ((wlNm < 459.0) ? 0.0385 : 0.0725);
    float Z = 1.217 * exp(-0.5 * v1 * v1) + 0.681 * exp(-0.5 * v2 * v2);
    float3 rgb = max(xyzToRec709(float3(X, Y, Z)), float3(0.0));
    return rgb * SPECTRAL_WEIGHT_NORM;
}

float mneeDispersiveIor(float iorD, float dispScale, float abbeVd, float wlNm) {
    float v = clamp(abbeVd, 1.0, 200.0);
    float B = (iorD - 1.0) / max(v * 0.52366, 1e-4);
    float invL2 = 1.0 / max((wlNm * 0.001) * (wlNm * 0.001), 0.09);
    float delta = B * (invL2 - 2.88557);
    return clamp(iorD + delta * saturate(dispScale), 1.01, 4.0);
}

MneeVertex mneeReconstructVertex(uint instIdx, uint primIdx, float2 bary, float3 hitPos, float3 nGuide) {
    GpuInstance inst = gInstances[instIdx];
    uint i0 = gIndices[inst.indexOffset + primIdx * 3u + 0u];
    uint i1 = gIndices[inst.indexOffset + primIdx * 3u + 1u];
    uint i2 = gIndices[inst.indexOffset + primIdx * 3u + 2u];
    GpuVertex v0 = gVertices[inst.vertexOffset + i0];
    GpuVertex v1 = gVertices[inst.vertexOffset + i1];
    GpuVertex v2 = gVertices[inst.vertexOffset + i2];

    float3 p0 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v0.pos);
    float3 p1 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v1.pos);
    float3 p2 = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v2.pos);
    float3 nv0 = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, unpackVertexNormal(v0.normalOct));
    float3 nv1 = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, unpackVertexNormal(v1.normalOct));
    float3 nv2 = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, unpackVertexNormal(v2.normalOct));
    nv0 = (length(nv0) > 1e-6) ? normalize(nv0) : normalize(cross(p1 - p0, p2 - p0));
    nv1 = (length(nv1) > 1e-6) ? normalize(nv1) : nv0;
    nv2 = (length(nv2) > 1e-6) ? normalize(nv2) : nv0;

    float b0 = 1.0 - bary.x - bary.y;
    float3 n = nv0 * b0 + nv1 * bary.x + nv2 * bary.y;
    float nl = length(n);
    n = (nl > 1e-6) ? (n / nl) : normalize(cross(p1 - p0, p2 - p0));
    if (dot(n, nGuide) < 0.0) {
        n = -n;
        nv0 = -nv0;
        nv1 = -nv1;
        nv2 = -nv2;
    }

    MneeVertex mv;
    mv.pos = hitPos;
    mv.n = n;
    buildOnb(n, mv.T, mv.B);

    // Exact Weingarten shape operator (dN/dT, dN/dB) from interpolated vertex normals
    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float3 dn1 = nv1 - nv0;
    float3 dn2 = nv2 - nv0;
    float u1 = dot(e1, mv.T), v1c = dot(e1, mv.B);
    float u2 = dot(e2, mv.T), v2c = dot(e2, mv.B);
    float det = u1 * v2c - u2 * v1c;
    if (abs(det) > 1e-10) {
        float invDet = 1.0 / det;
        float3 du = (dn1 * v2c - dn2 * v1c) * invDet;
        float3 dv = (dn2 * u1 - dn1 * u2) * invDet;
        mv.dNdu = du - n * dot(du, n);
        mv.dNdv = dv - n * dot(dv, n);
    } else {
        mv.dNdu = float3(0.0);
        mv.dNdv = float3(0.0);
    }
    return mv;
}

bool mneeProjectToInstance(uint targetInst, float3 predPos, float3 nGuide, float projR, out MneeVertex outV) {
    RayDesc ray;
    ray.Origin = predPos + nGuide * projR;
    ray.Direction = -nGuide;
    ray.TMin = 0.0;
    ray.TMax = 2.0 * projR;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
    q.TraceRayInline(gScene, RAY_FLAG_FORCE_OPAQUE, 0x02, ray);
    float2 cvUhq = float2(0.0, 0.5);
    // LUNA-NEXT rank 5: curve segments (procedural AABBs) are candidates even on a FORCE_OPAQUE query
    while (q.Proceed()) {
        CV_PROCEDURAL(q, ray.TMax, cvUhq)
    }
    if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT && q.CommittedInstanceID() == targetInst) {
        float3 hp = ray.Origin + ray.Direction * q.CommittedRayT();
        outV = mneeReconstructVertex(targetInst, COMMITTED_PRIM(q), q.CommittedTriangleBarycentrics(), hp, nGuide);
        return true;
    }
    outV = (MneeVertex)0;
    return false;
}

void mneeEvalConstraints(
    float3 p1, float3 n1, float3 T1, float3 B1,
    float3 p2, float3 n2, float3 T2, float3 B2,
    float3 x0, float3 xL, bool isDistant, float3 dL, float eta,
    out float2 c1, out float2 c2
) {
    float3 wi1 = normalize(x0 - p1);
    float3 wo1 = normalize(p2 - p1);
    float3 h1 = -(wi1 + eta * wo1);
    h1 /= max(length(h1), 1e-8);
    float3 t1p = normalize(T1 - n1 * dot(T1, n1));
    float3 b1p = cross(n1, t1p);
    c1 = float2(dot(h1, t1p), dot(h1, b1p));

    float3 wi2 = -wo1;
    float3 wo2 = isDistant ? dL : normalize(xL - p2);
    float3 h2 = -(eta * wi2 + wo2);
    h2 /= max(length(h2), 1e-8);
    float3 t2p = normalize(T2 - n2 * dot(T2, n2));
    float3 b2p = cross(n2, t2p);
    c2 = float2(dot(h2, t2p), dot(h2, b2p));
}

bool mneeInvert2x2(float2x2 m, out float2x2 invM) {
    float det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if (abs(det) < 1e-12) {
        invM = float2x2(1, 0, 0, 1);
        return false;
    }
    float invD = 1.0 / det;
    invM = float2x2(m[1][1] * invD, -m[0][1] * invD, -m[1][0] * invD, m[0][0] * invD);
    return true;
}

bool mneeShootAnalytic(
    float3 x0, float3 w1, MneeVertex v1, MneeVertex v2, float eta,
    bool isDistant, float3 xL, float3 lightPlaneN,
    out float3 outDir, out float3 outLightPt
) {
    outDir = float3(0.0);
    outLightPt = float3(0.0);
    float denom1 = dot(w1, v1.n);
    if (abs(denom1) < 1e-5) return false;
    float t1 = dot(v1.pos - x0, v1.n) / denom1;
    if (t1 <= 1e-5) return false;
    float3 p1 = x0 + w1 * t1;
    float3 dp1 = p1 - v1.pos;
    float3 n1 = normalize(v1.n + v1.dNdu * dot(dp1, v1.T) + v1.dNdv * dot(dp1, v1.B));
    float3 w12 = refract(w1, n1, 1.0 / eta);
    if (dot(w12, w12) < 1e-4) return false;
    w12 = normalize(w12);

    float denom2 = dot(w12, v2.n);
    if (abs(denom2) < 1e-5) return false;
    float t2 = dot(v2.pos - p1, v2.n) / denom2;
    if (t2 <= 1e-5) return false;
    float3 p2 = p1 + w12 * t2;
    float3 dp2 = p2 - v2.pos;
    float3 n2 = normalize(v2.n + v2.dNdu * dot(dp2, v2.T) + v2.dNdv * dot(dp2, v2.B));
    // Exiting glass -> air: surface normal points into air (+n2), refract expects normal opposing incident w12 (-n2)
    float3 wOut = refract(w12, -n2, eta);
    if (dot(wOut, wOut) < 1e-4) return false;
    wOut = normalize(wOut);
    outDir = wOut;
    if (!isDistant) {
        float dl = dot(wOut, lightPlaneN);
        if (abs(dl) < 1e-5) return false;
        float tL = dot(xL - p2, lightPlaneN) / dl;
        if (tL <= 1e-5) return false;
        outLightPt = p2 + wOut * tL;
    }
    return true;
}

float3 evalMneeCaustic(float3 x0, float3 dOrig, float tMax, float glassRng) {
    // 1. Find closest seed refractive caster along shadow ray (x0, dOrig)
    RayDesc seedRay;
    seedRay.Origin = x0;
    seedRay.Direction = dOrig;
    seedRay.TMin = 1e-4;
    seedRay.TMax = tMax;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q1;
    q1.TraceRayInline(gScene, RAY_FLAG_FORCE_OPAQUE, 0x02, seedRay);
    float2 cvUhq1 = float2(0.0, 0.5);
    // LUNA-NEXT rank 5: curve segments (procedural AABBs) are candidates even on a FORCE_OPAQUE query
    while (q1.Proceed()) {
        CV_PROCEDURAL(q1, seedRay.TMax, cvUhq1)
    }
    if (q1.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return float3(0.0);

    uint instIdx = q1.CommittedInstanceID();
    GpuInstance inst = gInstances[instIdx];
    GpuMaterial mat = gMaterials[inst.materialIndex];
    bool isThinWall = (mat.texIds1.z & 0x40u) != 0u;
    if (isThinWall || mat.coatParams.w < 0.85 || mat.roughMetalIorSpec.x >= 0.08 || mat.roughMetalIorSpec.y > 0.5) {
        return float3(0.0);
    }

    float t1 = q1.CommittedRayT();
    float3 p1Seed = x0 + dOrig * t1;
    MneeVertex v1 = mneeReconstructVertex(instIdx, COMMITTED_PRIM(q1), q1.CommittedTriangleBarycentrics(), p1Seed, -dOrig);

    // 2. Find exit face on the same refractive caster along dOrig
    RayDesc exitRay;
    exitRay.Origin = p1Seed + dOrig * 1e-3;
    exitRay.Direction = dOrig;
    exitRay.TMin = 1e-4;
    exitRay.TMax = max(tMax - t1 - 1e-3, 1e-4);
    RayQuery<RAY_FLAG_FORCE_OPAQUE> q2;
    q2.TraceRayInline(gScene, RAY_FLAG_FORCE_OPAQUE, 0x02, exitRay);
    float2 cvUhq2 = float2(0.0, 0.5);
    // LUNA-NEXT rank 5: curve segments (procedural AABBs) are candidates even on a FORCE_OPAQUE query
    while (q2.Proceed()) {
        CV_PROCEDURAL(q2, exitRay.TMax, cvUhq2)
    }
    if (q2.CommittedStatus() != COMMITTED_TRIANGLE_HIT || q2.CommittedInstanceID() != instIdx) {
        return float3(0.0);
    }
    float3 p2Seed = exitRay.Origin + dOrig * q2.CommittedRayT();
    MneeVertex v2 = mneeReconstructVertex(instIdx, COMMITTED_PRIM(q2), q2.CommittedTriangleBarycentrics(), p2Seed, dOrig);

    // Hero-wavelength spectral dispersion support for rainbow prism caustics!
    float baseIor = max(mat.roughMetalIorSpec.z, 1.02);
    float dispScale = float((mat.texIds1.w >> 8u) & 0xFFu) * (1.0 / 255.0);
    float dispAbbe = float((mat.texIds1.w >> 16u) & 0xFFFu) * 0.05;
    float eta = baseIor;
    float3 spectralW = float3(1.0);
    if (dispScale > 0.005) {
        uint sSeed = asuint(glassRng) ^ pcgHash(instIdx * 0x9E3779B9u + 0x51a7u);
        float wlNm = 425.0 + rand01(sSeed) * 235.0;
        eta = mneeDispersiveIor(baseIor, dispScale, dispAbbe, wlNm);
        spectralW = mneeSpectralWeight(wlNm);
    }

    bool isDistant = (tMax > 1e10);
    float3 xL = isDistant ? (x0 + dOrig * 1e6) : (x0 + dOrig * tMax);
    float3 dL = dOrig;
    float chord = max(length(v2.pos - v1.pos), 0.05);
    float projR = clamp(chord * 0.40, 0.02, 0.5);
    float maxStep = chord * 0.30;

    // 3. 4x4 Newton-Raphson Specular Manifold Walk (up to 6 iterations)
    float2 c1 = float2(0.0), c2 = float2(0.0);
    bool converged = false;
    const float eps = 1e-4;
    [loop]
    for (uint iter = 0u; iter < 6u; ++iter) {
        mneeEvalConstraints(v1.pos, v1.n, v1.T, v1.B, v2.pos, v2.n, v2.T, v2.B, x0, xL, isDistant, dL, eta, c1, c2);
        float err = length(c1) + length(c2);
        if (err < 5e-4) {
            converged = true;
            break;
        }

        // Exact 4x4 tangent-plane Jacobian via analytical Weingarten normal perturbation (0 extra rays!)
        float2 c1a, c2a, c1b, c2b, c1c, c2c, c1d, c2d;
        mneeEvalConstraints(v1.pos + v1.T * eps, normalize(v1.n + v1.dNdu * eps), v1.T, v1.B, v2.pos, v2.n, v2.T, v2.B, x0, xL, isDistant, dL, eta, c1a, c2a);
        mneeEvalConstraints(v1.pos + v1.B * eps, normalize(v1.n + v1.dNdv * eps), v1.T, v1.B, v2.pos, v2.n, v2.T, v2.B, x0, xL, isDistant, dL, eta, c1b, c2b);
        mneeEvalConstraints(v1.pos, v1.n, v1.T, v1.B, v2.pos + v2.T * eps, normalize(v2.n + v2.dNdu * eps), v2.T, v2.B, x0, xL, isDistant, dL, eta, c1c, c2c);
        mneeEvalConstraints(v1.pos, v1.n, v1.T, v1.B, v2.pos + v2.B * eps, normalize(v2.n + v2.dNdv * eps), v2.T, v2.B, x0, xL, isDistant, dL, eta, c1d, c2d);

        float invEps = 1.0 / eps;
        float2 dC1_du1 = (c1a - c1) * invEps, dC1_dv1 = (c1b - c1) * invEps;
        float2 dC2_du1 = (c2a - c2) * invEps, dC2_dv1 = (c2b - c2) * invEps;
        float2 dC1_du2 = (c1c - c1) * invEps, dC1_dv2 = (c1d - c1) * invEps;
        float2 dC2_du2 = (c2c - c2) * invEps, dC2_dv2 = (c2d - c2) * invEps;

        float2x2 A = float2x2(dC1_du1.x + 1e-5, dC1_dv1.x, dC1_du1.y, dC1_dv1.y + 1e-5);
        float2x2 B = float2x2(dC1_du2.x, dC1_dv2.x, dC1_du2.y, dC1_dv2.y);
        float2x2 D = float2x2(dC2_du1.x, dC2_dv1.x, dC2_du1.y, dC2_dv1.y);
        float2x2 E = float2x2(dC2_du2.x + 1e-5, dC2_dv2.x, dC2_du2.y, dC2_dv2.y + 1e-5);

        float2x2 invE, invS;
        if (!mneeInvert2x2(E, invE)) break;
        float2x2 B_invE = mul(B, invE);
        float2x2 S = A - mul(B_invE, D);
        if (!mneeInvert2x2(S, invS)) break;

        float2 dx1 = -mul(invS, c1 - mul(B_invE, c2));
        float2 dx2 = -mul(invE, c2 + mul(D, dx1));
        if (!all(isfinite(dx1)) || !all(isfinite(dx2))) break;

        float stepLen = max(length(dx1), length(dx2));
        float beta = (stepLen > maxStep) ? (maxStep / stepLen) : 1.0;

        MneeVertex nv1, nv2;
        bool projected = false;
        [unroll]
        for (uint ls = 0u; ls < 2u; ++ls) {
            float3 pred1 = v1.pos + v1.T * (dx1.x * beta) + v1.B * (dx1.y * beta);
            float3 pred2 = v2.pos + v2.T * (dx2.x * beta) + v2.B * (dx2.y * beta);
            if (mneeProjectToInstance(instIdx, pred1, v1.n, projR, nv1) &&
                mneeProjectToInstance(instIdx, pred2, v2.n, projR, nv2)) {
                projected = true;
                break;
            }
            beta *= 0.4;
        }
        if (!projected) break;
        v1 = nv1;
        v2 = nv2;
    }
    if (!converged) {
        mneeEvalConstraints(v1.pos, v1.n, v1.T, v1.B, v2.pos, v2.n, v2.T, v2.B, x0, xL, isDistant, dL, eta, c1, c2);
        if (length(c1) + length(c2) > 4e-3) return float3(0.0);
    }

    // 4. Verify physical refraction orientation & non-TIR at both interfaces
    float3 w1 = normalize(v1.pos - x0);
    float3 w12 = normalize(v2.pos - v1.pos);
    float3 wOut = isDistant ? dL : normalize(xL - v2.pos);
    float cosI1 = dot(-w1, v1.n);
    float cosT1 = dot(w12, -v1.n);
    float cosI2 = dot(w12, v2.n);
    float cosT2 = dot(wOut, v2.n);
    if (cosI1 <= 0.02 || cosT1 <= 0.02 || cosI2 <= 0.02 || cosT2 <= 0.02) return float3(0.0);

    // 5. Verify unobstructed visibility on x0 -> v1 and v2 -> xL
    float d01 = length(v1.pos - x0);
    if (d01 <= 1e-4) return float3(0.0);
    if (!traceVisibility(x0, w1, 1e-4, max(d01 - 2e-3, 1e-4), -1.0)) return float3(0.0);
    float d2L = isDistant ? 1e20 : max(length(xL - v2.pos) - 2e-3, 1e-4);
    if (!traceVisibility(v2.pos + v2.n * 2e-3, wOut, 1e-4, d2L, -1.0)) return float3(0.0);

    // 6. Exact Analytic Snell Focusing Factor (dimensionless magnification vs direct straight ray)
    float3 u1b, v1b;
    buildOnb(w1, u1b, v1b);
    float3 d0, dU, dV, pL0, pLU, pLV;
    float3 lPlaneN = -wOut;
    const float fEps = 1e-4;
    if (!mneeShootAnalytic(x0, w1, v1, v2, eta, isDistant, xL, lPlaneN, d0, pL0) ||
        !mneeShootAnalytic(x0, normalize(w1 + u1b * fEps), v1, v2, eta, isDistant, xL, lPlaneN, dU, pLU) ||
        !mneeShootAnalytic(x0, normalize(w1 + v1b * fEps), v1, v2, eta, isDistant, xL, lPlaneN, dV, pLV)) {
        return float3(0.0);
    }

    float focus = 1.0;
    if (isDistant) {
        float detOmega = length(cross((dU - d0) / fEps, (dV - d0) / fEps));
        focus = 1.0 / max(detOmega, 0.04);
    } else {
        float dTot = max(length(xL - x0), 0.05);
        float directArea = dTot * dTot;
        float refrArea = length(cross((pLU - pL0) / fEps, (pLV - pL0) / fEps));
        focus = directArea / max(refrArea, 0.04 * directArea);
    }
    focus = clamp(focus, 0.0, 24.0);

    // 7. Fresnel transmission + glass color tint (or Beer-Lambert along v1 -> v2) + hero-wavelength dispersion weight
    float F1 = mneeFresnelDielectric(cosI1, 1.0, eta);
    float F2 = mneeFresnelDielectric(cosT2, 1.0, eta);
    float transF = (1.0 - F1) * (1.0 - F2);
    float3 sigmaA = glassSigmaA(mat);
    float3 glassTint = any(sigmaA > 0.0)
        ? exp(-sigmaA * length(v2.pos - v1.pos))
        : glassSurfaceTint(mat);
    float3 result = glassTint * spectralW * (transF * focus);
    float mx = max(result.r, max(result.g, result.b));
    if (mx > 32.0) result *= 32.0 / mx;
    return select(isfinite(result) & (result > 0.0), result, float3(0.0));
}
#endif  // LUNA_RASTER

// --- Phase B: Volume / Fog Transmittance & Grid Helpers ---

#ifdef LUNA_RASTER
// Raster profile: IEEE half -> float with 32-bit integer ops only (f16tof32 needs Int16 / Float16, which the raster
// viewport does not ask of the GPU). Bit-exact for normals, subnormals, zeros, infinities and NaNs.
float halfBitsToFloat(uint h) {
    uint s = (h & 0x8000u) << 16u;
    uint e = (h >> 10u) & 0x1Fu;
    uint m = h & 0x3FFu;
    if (e == 0u) {
        float v = float(m) * 5.9604644775390625e-8;  // m * 2^-24
        return (s != 0u) ? -v : v;
    }
    if (e == 31u) return asfloat(s | 0x7F800000u | (m << 13u));
    return asfloat(s | ((e + 112u) << 23u) | (m << 13u));
}
float2 unpackHalf2(uint packed) {
    return float2(halfBitsToFloat(packed & 0xFFFFu), halfBitsToFloat(packed >> 16u));
}
#else
float2 unpackHalf2(uint packed) {
    uint lo = packed & 0xFFFFu;
    uint hi = packed >> 16u;
    return float2(f16tof32(lo), f16tof32(hi));
}
uint packHalf2(float2 v) {
    float2 c = clamp(v, float2(-65000.0), float2(65000.0));
    return (f32tof16(c.x) & 0xFFFFu) | ((f32tof16(c.y) & 0xFFFFu) << 16u);
}
#endif

bool intersectAabb(float3 ro, float3 invDir, float3 bmin, float3 bmax, out float tEnter, out float tExit) {
    float3 t0 = (bmin - ro) * invDir;
    float3 t1 = (bmax - ro) * invDir;
    float3 ts = min(t0, t1);
    float3 tb = max(t0, t1);
    tEnter = max(max(ts.x, ts.y), max(ts.z, 0.0));
    tExit = min(min(tb.x, tb.y), tb.z);
    return tExit > tEnter;
}

// ---- Luna M5 Slice C: NanoVDB volumes (nanovdb_hdda.slang, gNvdbBuf at binding 80) ----
// A GpuVolume with dimsOffset.x == 0 is a NanoVDB FloatGrid: dimsOffset.w = its byte offset in gNvdbBuf (the
// unmodified NanoVDB stream the host uploads, rt_set_nanovdb_volumes), bboxMinDens / bboxMaxMaxExt = its world
// bounds (culling) + density scale / majorant extinction as for a dense grid. Tracking runs the module's HDDA
// (per-region majorants: empty space skipped a region at a time). Dense grids (nx >= 1) keep the gVolumeVoxels path;
// sampleVolumeGrid returns 0 for a NanoVDB volume, so code without a NanoVDB branch (raster proxies)
// just does not see it. RT_ENABLE_NANOVDB=0 (raster.slang) leaves the module out.
// Permutations: on (1, the default here) in every shader that includes common.slang except raster.slang, which
// sets it to 0 (its layout has no NanoVDB buffer). The host matches that: core (hydra.cpp sync_rt_media) sends a
// volume sparse (rostrum:rt:nanovdb_meta / _bytes) only in the Rendered view and final renders, dense in Raster's.
#ifndef RT_ENABLE_NANOVDB
#define RT_ENABLE_NANOVDB 1
#endif
#if RT_ENABLE_NANOVDB
#define NVDB_ENABLE_KERNELS 0
#include "nanovdb_hdda.slang"
#endif

// A NanoVDB volume: dimsOffset = (0, flame grid byte offset, 1 when it has a flame grid else 0, density grid byte
// offset), both grids FloatGrids in gNvdbBuf (renderer.rs sanitize_nanovdb_volumes).
bool volIsNanovdb(GpuVolume vol) { return vol.dimsOffset.x == 0u; }

#if RT_ENABLE_NANOVDB
// The accessor of a NanoVDB volume; the grid's own min / max stats give the HDDA majorants, the volume's majorant
// extinction (in grid-value units: / density scale) stands in for a grid without stats.
NvdbAccessor volNanovdbAccessor(GpuVolume vol) {
    return nanovdbAccessorInit(vol.dimsOffset.w, vol.bboxMaxMaxExt.w / max(vol.bboxMinDens.w, 1e-6));
}

// Ratio-tracking transmittance of one NanoVDB volume along ro + rd * t, t in [t0, t1] (rd unit length).
float volNanovdbTransmittance(GpuVolume vol, float3 ro, float3 rd, float t0, float t1, inout uint rng) {
    if (!nanovdbGridValid(vol.dimsOffset.w)) return 1.0;
    NvdbAccessor a = volNanovdbAccessor(vol);
    NvdbTrackResult r = nanovdbRatioTrackTransmittance(a, ro, rd, t0, t1, vol.bboxMinDens.w, true, rng);
    return r.transmittance;
}
#endif

// A fire's two lights as one blackbody's, in kK^4: its heat's (sigma T^4) and its flame's, vol.heat.y a full one. The
// grids are as their file has them, so its temperature and its flame's strength are the record's alone.
float volFireK4(GpuVolume vol, float heat, float flame) {
    float t = max(heat * vol.heat.x, 0.0);
    return t * t * t * t + max(flame, 0.0) * vol.heat.y;
}

#if RT_ENABLE_NANOVDB
// The temperature (kK) of a fire with a flame, `a` its heat's accessor: folded at each voxel, then blended. The flames lie
// after the heat grid's own bytes: 512 halves a leaf, in the order of its leaves (volume_grids.cpp load_sparse).
float volNanovdbFire(GpuVolume vol, inout NvdbAccessor a, float3 worldPos) {
    uint tree = a.grid + NVDB_GRID_SIZE;
    uint leaves = tree + nvdbReadOffset(tree + NVDB_TREE_OFF_LEAF);
    uint flames = a.grid + nvdbReadU32(a.grid + NVDB_GRID_OFF_GRID_SIZE);
    float3 ip = nanovdbWorldToIndex(a.grid, worldPos);
    float3 lo = floor(ip);
    float3 w = ip - lo;
    float kK = 0.0;
    [loop]
    for (int k = 0; k < 8; ++k) {
        int3 up = int3(k >> 2, k >> 1, k) & 1;
        int3 c = int3(lo) + up;
        NvdbLoc loc = nvdbLocate(a, c);
        float heat = loc.value, flame = 0.0;
        if (loc.isLeaf) {
            uint n = nvdbLeafIndex(c);
            heat = nvdbReadF32(loc.addr + NVDB_LEAF_OFF_TABLE + 4u * n);
            float2 two = unpackHalf2(nvdbReadU32(flames + (loc.addr - leaves) / NVDB_LEAF_SIZE * 1024u + 4u * (n >> 1u)));
            flame = (n & 1u) != 0u ? two.y : two.x;
        }
        float3 share = lerp(1.0 - w, w, float3(up));
        kK += share.x * share.y * share.z * sqrt(sqrt(volFireK4(vol, heat, flame)));
    }
    return kK;
}
#endif

// Trilinear sample of packed half2 (normalized density, flame) from 3D volume grid
float2 sampleVolumeGrid(GpuVolume vol, float3 worldPos) {
    float3 uvw = (worldPos - vol.bboxMinDens.xyz) / max(vol.bboxMaxMaxExt.xyz - vol.bboxMinDens.xyz, float3(1e-5));
    if (any(uvw < 0.0) || any(uvw > 1.0)) return float2(0.0, 0.0);
    uint nx = vol.dimsOffset.x, ny = vol.dimsOffset.y, nz = vol.dimsOffset.z;
    if (nx == 0u || ny == 0u || nz == 0u) return float2(0.0, 0.0);
    float3 f = clamp(uvw * float3(nx - 1u, ny - 1u, nz - 1u), float3(0.0), float3(float(nx - 1u), float(ny - 1u), float(nz - 1u)));
    uint3 i0 = min(uint3(floor(f)), uint3(nx - 1u, ny - 1u, nz - 1u));
    uint3 i1 = min(i0 + 1u, uint3(nx - 1u, ny - 1u, nz - 1u));
    float3 fracP = f - float3(i0);
    uint off = vol.dimsOffset.w;
    uint sy = nx;
    uint sz = nx * ny;
    float2 c000 = unpackHalf2(gVolumeVoxels[off + i0.x + sy * i0.y + sz * i0.z]);
    float2 c100 = unpackHalf2(gVolumeVoxels[off + i1.x + sy * i0.y + sz * i0.z]);
    float2 c010 = unpackHalf2(gVolumeVoxels[off + i0.x + sy * i1.y + sz * i0.z]);
    float2 c110 = unpackHalf2(gVolumeVoxels[off + i1.x + sy * i1.y + sz * i0.z]);
    float2 c001 = unpackHalf2(gVolumeVoxels[off + i0.x + sy * i0.y + sz * i1.z]);
    float2 c101 = unpackHalf2(gVolumeVoxels[off + i1.x + sy * i0.y + sz * i1.z]);
    float2 c011 = unpackHalf2(gVolumeVoxels[off + i0.x + sy * i1.y + sz * i1.z]);
    float2 c111 = unpackHalf2(gVolumeVoxels[off + i1.x + sy * i1.y + sz * i1.z]);
    float2 c00 = lerp(c000, c100, fracP.x);
    float2 c10 = lerp(c010, c110, fracP.x);
    float2 c01 = lerp(c001, c101, fracP.x);
    float2 c11 = lerp(c011, c111, fracP.x);
    return lerp(lerp(c00, c10, fracP.y), lerp(c01, c11, fracP.y), fracP.z);
}

// As sampleVolumeGrid, of a dense blackbody: the density and its temperature (kK), or its light (kK^4) with `light`, each
// cell's own, blended. The flames (vol.heat.y > 0) lie after the volume's cells, one a cell in the same order.
float2 sampleVolumeFire(GpuVolume vol, float3 worldPos, bool light) {
    float3 uvw = (worldPos - vol.bboxMinDens.xyz) / max(vol.bboxMaxMaxExt.xyz - vol.bboxMinDens.xyz, float3(1e-5));
    uint3 n = vol.dimsOffset.xyz;
    if (any(uvw < 0.0) || any(uvw > 1.0) || any(n == 0u)) return float2(0.0, 0.0);
    float3 f = uvw * float3(n - 1u);
    uint3 lo = min(uint3(floor(f)), n - 1u);
    float3 w = f - float3(lo);
    float2 sum = float2(0.0, 0.0);
    [loop]
    for (uint k = 0u; k < 8u; ++k) {
        uint3 up = uint3(k, k >> 1u, k >> 2u) & 1u;
        uint3 c = min(lo + up, n - 1u);
        uint at = vol.dimsOffset.w + c.x + n.x * (c.y + n.y * c.z);
        float2 cell = unpackHalf2(gVolumeVoxels[at]);
        float flame = vol.heat.y > 0.0 ? unpackHalf2(gVolumeVoxels[at + n.x * n.y * n.z]).x : 0.0;
        float k4 = volFireK4(vol, cell.y, flame);
        float3 share = lerp(1.0 - w, w, float3(up));
        sum += share.x * share.y * share.z * float2(cell.x, light ? k4 : sqrt(sqrt(k4)));
    }
    return sum;
}

float evalFogOpticalDepth(float3 ro, float3 rd, float dist) {
    float d = gCam.fogParams0.w;
    if (d <= 1e-6) return 0.0;
    float len = min(dist, 200.0);
    float h = gCam.fogParams1.x;
    if (h <= 1e-4) return d * len;
    // Exact exponential height-fog integral along segment [0, len]
    float y0 = max(ro.y, 0.0);
    float k = rd.y / h;
    if (abs(k * len) < 1e-3) return d * exp(-y0 / h) * len;
    return d * exp(-y0 / h) * (exp(-k * len) - 1.0) / (-k);
}

// Blackbody volume emission radiance (linear Rec.709) for Kelvin temperature T, as Cycles'
// Principled Volume emits it (svm_node_principled_volume): colour = blackbody chromaticity normalised to Rec.709
// luminance 1 (svm_math_blackbody_color_rec709), intensity = Stefan-Boltzmann sigma * T^4 with
// sigma = 5.670373e-8 * 1e-6 / pi (W/(m^2 sr K^4) scaled into Cycles' scene units). T = 1500 K -> 0.091,
// 2200 K -> 0.42, 3000 K -> 1.46, 3670 K -> 3.27 (Wave 16: the old ad-hoc ((T-650)/1350)^4 * 2.6 ramp was
// 4.5x-20x too bright, and its 3-wavelength Planck colour too red).
// Chromaticity table: CIE 1931 2-degree colour matching functions integrated over Planck's law (360-830 nm),
// XYZ -> linear Rec.709, Y = 1; 32 entries log-spaced over 800..12000 K (Cycles' fit range; clamped outside it),
// linear interpolation error < 0.005. Negative (out-of-Rec.709-gamut) components clamp to 0.
static const float3 kBlackbodyRec709[32] = {
    float3(4.86470, -0.03907, -0.09208),
    float3(4.67224, 0.01834, -0.09383),
    float3(4.45062, 0.08437, -0.09512),
    float3(4.21055, 0.15578, -0.09530),
    float3(3.96105, 0.22981, -0.09365),
    float3(3.70940, 0.30422, -0.08937),
    float3(3.46128, 0.37722, -0.08158),
    float3(3.22091, 0.44747, -0.06940),
    float3(2.99131, 0.51399, -0.05197),
    float3(2.77445, 0.57611, -0.02851),
    float3(2.57151, 0.63342, 0.00164),
    float3(2.38304, 0.68570, 0.03895),
    float3(2.20913, 0.73290, 0.08370),
    float3(2.04952, 0.77510, 0.13593),
    float3(1.90371, 0.81245, 0.19547),
    float3(1.77105, 0.84519, 0.26194),
    float3(1.65079, 0.87361, 0.33474),
    float3(1.54216, 0.89800, 0.41314),
    float3(1.44433, 0.91870, 0.49626),
    float3(1.35651, 0.93605, 0.58311),
    float3(1.27791, 0.95039, 0.67265),
    float3(1.20779, 0.96205, 0.76379),
    float3(1.14540, 0.97135, 0.85545),
    float3(1.09004, 0.97861, 0.94661),
    float3(1.04107, 0.98413, 1.03628),
    float3(0.99782, 0.98817, 1.12361),
    float3(0.95972, 0.99100, 1.20786),
    float3(0.92620, 0.99284, 1.28842),
    float3(0.89674, 0.99389, 1.36483),
    float3(0.87086, 0.99432, 1.43680),
    float3(0.84813, 0.99429, 1.50413),
    float3(0.82816, 0.99390, 1.56677)
};

float3 blackbodyChromaRec709(float kelvin) {
    const float lnLo = 6.684612; // ln(800)
    const float lnHi = 9.392662; // ln(12000)
    float u = (log(clamp(kelvin, 800.0, 12000.0)) - lnLo) / (lnHi - lnLo) * 31.0;
    uint i = min(uint(u), 30u);
    float f = saturate(u - float(i));
    return max(lerp(kBlackbodyRec709[i], kBlackbodyRec709[i + 1u], f), float3(0.0));
}

float3 planckBlackbodyRadiance(float kelvin) {
    float T = max(kelvin, 0.0);
    float T2 = T * T;
    float power = 1.8049358e-14 * T2 * T2; // 5.670373e-8 * 1e-6 / pi
    return blackbodyChromaRec709(T) * power;
}

float3 evalVolumeEmission(GpuVolume vol, float heatOrFlame) {
    if (heatOrFlame <= 1e-4 || abs(vol.emitColorStr.w) <= 1e-5) return float3(0.0);
    if (vol.emitColorStr.w < 0.0) {
        // Planck Blackbody mode: heatOrFlame stores Kelvin * 0.001, emitColorStr.rgb = tint, -w = blackbody_intensity
        return planckBlackbodyRadiance(heatOrFlame * 1000.0) * vol.emitColorStr.rgb * (-vol.emitColorStr.w);
    }
    return (vol.emitColorStr.rgb * vol.emitColorStr.w) * heatOrFlame;
}

float evalMediaTransmittance(float3 ro, float3 rd, float dist) {
    float tau = evalFogOpticalDepth(ro, rd, dist);
    uint numVol = uint(round(gCam.fogParams1.z));
    if (numVol > 0u) {
        float3 invDir = 1.0 / select(abs(rd) > 1e-6, rd, float3(1e-6));
        for (uint vi = 0u; vi < numVol; ++vi) {
            GpuVolume vol = gVolumes[vi];
            float t0, t1;
            if (intersectAabb(ro, invDir, vol.bboxMinDens.xyz, vol.bboxMaxMaxExt.xyz, t0, t1)) {
                t1 = min(t1, dist);
                if (t1 > t0) {
                    const uint kSteps = 16u;
                    float dt = (t1 - t0) / float(kSteps);
                    float sumD = 0.0;
#if RT_ENABLE_NANOVDB
                    if (volIsNanovdb(vol)) {
                        // Slice C: midpoint quadrature through the NanoVDB grid (this estimate is deterministic)
                        if (nanovdbGridValid(vol.dimsOffset.w)) {
                            NvdbAccessor na = volNanovdbAccessor(vol);
                            for (uint s = 0u; s < kSteps; ++s) {
                                float t = t0 + (float(s) + 0.5) * dt;
                                sumD += nanovdbSampleWorld(na, ro + rd * t, true);
                            }
                        }
                    } else
#endif
                    for (uint s = 0u; s < kSteps; ++s) {
                        float t = t0 + (float(s) + 0.5) * dt;
                        sumD += sampleVolumeGrid(vol, ro + rd * t).x;
                    }
                    tau += sumD * dt * vol.bboxMinDens.w;
                }
            }
        }
    }
    return exp(-tau);
}

// Unbiased Woodcock Ratio Tracking transmittance across all heterogeneous 3D VDB volumes + world fog
float evalMediaTransmittanceRatio(float3 ro, float3 rd, float dist, inout uint rng) {
    float tr = exp(-evalFogOpticalDepth(ro, rd, dist));
    uint numVol = uint(round(gCam.fogParams1.z));
    if (numVol == 0u || tr <= 1e-5) return tr;

    float3 invDir = 1.0 / select(abs(rd) > 1e-6, rd, float3(1e-6));
    for (uint vi = 0u; vi < numVol; ++vi) {
        GpuVolume vol = gVolumes[vi];
        float dScale = vol.bboxMinDens.w;
        float majorant = vol.bboxMaxMaxExt.w;
        if (dScale <= 1e-6 || majorant <= 1e-5) continue;
        float t0, t1;
        if (!intersectAabb(ro, invDir, vol.bboxMinDens.xyz, vol.bboxMaxMaxExt.xyz, t0, t1)) continue;
        t1 = min(t1, dist);
        if (t1 <= t0) continue;
#if RT_ENABLE_NANOVDB
        if (volIsNanovdb(vol)) {
            // Slice C: HDDA ratio tracking (per-region majorants instead of the volume's one global majorant)
            tr *= volNanovdbTransmittance(vol, ro, rd, max(t0, 0.0), t1, rng);
            if (tr < 1e-4) return 0.0;
            continue;
        }
#endif

        float t = t0;
        for (uint step = 0u; step < 64u; ++step) {
            t += -log(max(1.0 - rand01(rng), 1e-5)) / majorant;
            if (t >= t1) break;
            float ext = sampleVolumeGrid(vol, ro + rd * t).x * dScale;
            tr *= max(1.0 - ext / majorant, 0.0);
            if (tr < 1e-4) return 0.0;
        }
    }
    return tr;
}

float hgPhase(float cosTheta, float g) {
    float g2 = g * g;
    return (1.0 - g2) / max(4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cosTheta, 1e-4), 1.5), 1e-6);
}

float3 sampleHG(float3 rd, float g, float2 u) {
    float cosTheta;
    if (abs(g) < 1e-3) {
        cosTheta = 1.0 - 2.0 * u.x;
    } else {
        float sqrTerm = (1.0 - g * g) / max(1.0 + g - 2.0 * g * u.x, 1e-4);
        cosTheta = clamp((1.0 + g * g - sqrTerm * sqrTerm) / (2.0 * g), -1.0, 1.0);
    }
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float phi = TWO_PI * u.y;
    float3 T, B;
    buildOnb(rd, T, B);
    return normalize(T * (sinTheta * cos(phi)) + B * (sinTheta * sin(phi)) + rd * cosTheta);
}

// --- Object motion (interactive temporal passes) ---
// gGbufMotion.xy = true prevUv - currUv (camera + this instance's own prev transform, gbuffer.slang). The part of
// it the camera alone does not explain is the surface's own motion (a dragged / rotated object). Returned in
// pixels; ~0 on static geometry.
float objectMotionPixels(float3 worldPos, float2 motionUv, uint W, uint H) {
    float4 cur = mul(gCam.viewProj, float4(worldPos, 1.0));
    float4 camPrev = mul(gCam.prevViewProj, float4(worldPos, 1.0));
    float2 curUv = (cur.xy / max(abs(cur.w), 1e-6)) * 0.5 + 0.5;
    float2 camPrevUv = (camPrev.xy / max(abs(camPrev.w), 1e-6)) * 0.5 + 0.5;
    float2 d = ((curUv + motionUv) - camPrevUv) * float2(W, H);
    return length(d);
}

// Some instance moved since the last rendered frame (renderer: ortho_params[1]). Shadows, GI and reflections of a
// moving object change on static surfaces too, so temporal passes keep a shorter history.
bool sceneInMotion() {
    return gCam.orthoParams.y > 0.5;
}

// Interactive 1-spp firefly clamp: a sample far above its 8 neighbours' mean is a spike, not a feature. Clamped to
// `ratio` x that mean (never below `floorLum`), keeping its colour. Stops one 1-spp spike from being spread by the
// À-Trous filter into a bright blotch, or from staying in temporal history as a "star".
float3 clampFireflyLuma(float3 c, float neighbourMeanLum, float ratio, float floorLum) {
    float l = luma(c);
    float cap = max(neighbourMeanLum * ratio, floorLum);
    return (l > cap && l > 0.0) ? c * (cap / l) : c;
}
