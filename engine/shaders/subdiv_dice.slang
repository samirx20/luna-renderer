// Luna rank 15: GPU adaptive Catmull-Clark dicing with watertight displacement (engine subdiv_gpu.rs).
//
// The GPU twin of hydra/subdiv_adaptive.h DiceAdaptive steps 2-4 (step 1, the base refinement with its crease rules
// and the face-varying UV topology, stays on the CPU: BuildGpuCage packs it once per topology, gTopo / gVals):
//   per cage   csSdCorner, csSdInterior, csSdPatch      Approximate Catmull-Clark Bezier patches (Loop & Schaefer
//              csSdEdgeCurve                            2008), positions and UVs; each edge's canonical curve
//   per camera csSdEdgeMetric                           projected control-polygon length + the frustum test
//              csSdCount + csSdReduce                   triangle count at one target scale (the host runs the cap's
//                                                       binary search on it, DiceAdaptive's exact sequence)
//              csSdEdgeSeg, csSdSizes, csSdScan*        segments per edge, per-face sizes, exclusive prefix sums
//              csSdCornerVerts, csSdEdgeVerts,          the shared vertices (one per corner slot / edge slot point,
//              csSdInnerVerts                           DiceAdaptive's shared-map keys) and each quad's inner grid
//              csSdEmitTris                             inner grid + zipper strips, DiceAdaptive's triangle order
//              csSdTangentAccum, csSdTangentFinal       mesh.cpp TessellateAdaptiveSubdiv's UV tangents
//   displace   csSdDispAccum, csSdDispApply,            renderPass.cpp DisplaceMeshCrackFree on a dicing: one
//              csSdDispNormalAccum, csSdDispNormalFinal normal and one height per geometric point (every UV-seam
//                                                       copy of a point reads the same sums: watertight)
// Watertight by construction: a shared edge's points come from the edge's own canonical curve (edge-only data,
// canonical direction) with the edge's one segment count, and are one vertex for both faces; corners are one vertex
// per (vertex, UV vertex). Formulas and summation orders follow DiceAdaptive line by line, so the two agree to float
// rounding (driver FMA contraction, division / acos / sin precision).

static const uint SD_GROUP = 256u;
static const uint SD_ROW = 65535u * 256u;  // threads per dispatch row (subdiv_gpu.rs dispatch_1d)
static const uint SD_GROUPS_ROW = 65535u;

struct SdPush {
    uint n;
    uint a;
    uint b;
    uint c;
    float f;
    uint pad0;
    uint pad1;
    uint pad2;
};
[[vk::push_constant]] ConstantBuffer<SdPush> gPush;

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> gTopo;     // GpuCage::words
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gVals;    // GpuCage::values
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gPatch;   // per cage: corners, valences, interiors, patches, curves
[[vk::binding(3, 0)]] RWStructuredBuffer<uint> gScratch;  // per dicing: edge metric / segments, sizes, prefix sums
[[vk::binding(4, 0)]] RWStructuredBuffer<float> gOutV;    // V_STRIDE floats per output vertex
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gOutI;     // triangle list
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> gOutF;     // control face of each triangle
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> gOutG;     // geometric point of each vertex
[[vk::binding(8, 0)]] RWStructuredBuffer<uint> gAcc;      // float sums as bits (CAS adds) + counts
[[vk::binding(9, 0)]] RWStructuredBuffer<float> gHeight;  // displacement height image (w * h), or 1 dummy float
[[vk::binding(10, 0)]] RWStructuredBuffer<uint> gParams;  // P_* (host-visible)
[[vk::binding(11, 0)]] RWStructuredBuffer<uint> gResult;  // R_* / H_* totals the host reads (host-visible)

// ---- gParams words (subdiv_gpu.rs P_*)
static const uint P_NV = 0u;
static const uint P_NF = 1u;
static const uint P_NE = 2u;
static const uint P_NUV = 3u;
static const uint P_NUE = 4u;
static const uint P_NCS = 5u;
static const uint P_NES = 6u;
static const uint P_HAS_UV = 7u;
static const uint P_EYE = 8u;           // 3 floats
static const uint P_W2C = 11u;          // 16 floats, row-major, clip = M * (x, y, z, 1)
static const uint P_HAS_FRUSTUM = 27u;
static const uint P_ORTHO = 28u;
static const uint P_PPR = 29u;
static const uint P_PPU = 30u;
static const uint P_NEAR = 31u;
static const uint P_TARGET = 32u;
static const uint P_OFFSCREEN = 33u;
static const uint P_MARGIN = 34u;
static const uint P_MIN_SEG = 35u;
static const uint P_MAX_SEG = 36u;
static const uint P_VAL_UV = 37u;       // first UV value in gVals
static const uint P_SEC = 40u;          // 36 section offsets into gTopo (S_*)
static const uint P_PATCH = 76u;        // 9 offsets into gPatch (PO_*)
static const uint P_SCR = 88u;          // 9 offsets into gScratch (SO_*)
static const uint P_D_SCALE = 100u;
static const uint P_D_MID = 101u;
static const uint P_D_KIND = 102u;
static const uint P_D_PSCALE = 103u;
static const uint P_D_DETAIL = 104u;
static const uint P_D_ROUGH = 105u;
static const uint P_D_W = 106u;
static const uint P_D_H = 107u;

// ---- gTopo sections (subdiv_adaptive.h GpuCage)
static const uint S_FACE_VERTS = 0u;
static const uint S_FACE_EDGES = 1u;
static const uint S_EDGE_V0 = 2u;
static const uint S_EDGE_V1 = 3u;
static const uint S_EDGE_FACE0 = 4u;
static const uint S_EDGE_FACE1 = 5u;
static const uint S_EDGE_FLAGS = 6u;
static const uint S_V_EDGE_START = 7u;
static const uint S_V_EDGES = 8u;
static const uint S_V_FACE_START = 9u;
static const uint S_V_FACES = 10u;
static const uint S_V_FLAGS = 11u;
static const uint S_UV_SET = 12u;       // + the above: the UV topology's arrays
static const uint S_FACE_ORIGIN = 24u;
static const uint S_CORNER_SLOT = 25u;
static const uint S_CS_V = 26u;
static const uint S_CS_UV = 27u;
static const uint S_CS_INC_START = 28u;
static const uint S_CS_INC = 29u;
static const uint S_EDGE_SLOT = 30u;
static const uint S_ES_EDGE = 31u;
static const uint S_ES_UVEDGE = 32u;
static const uint S_ES_FLIP = 33u;
static const uint S_ES_INC_START = 34u;
static const uint S_ES_INC = 35u;

// ---- gPatch offsets
static const uint PO_CORNER_POS = 0u;     // 3 per vertex
static const uint PO_CORNER_UV = 1u;      // 2 per UV vertex
static const uint PO_VALENCE = 2u;        // per vertex, then per UV vertex: n for smooth interior vertices, else 4
static const uint PO_INTERIOR_POS = 3u;   // 12 per face (4 corners x 3)
static const uint PO_INTERIOR_UV = 4u;    // 8 per face
static const uint PO_PATCH_POS = 5u;      // 48 per face, b[i + 4 j] x 3
static const uint PO_PATCH_UV = 6u;       // 32 per face
static const uint PO_EDGE_CURVE = 7u;     // 12 per edge (canonical: edgeV0 -> edgeV1)
static const uint PO_UV_EDGE_CURVE = 8u;  // 8 per UV edge

// ---- gScratch offsets (P_SCR + SO_*), header words H_* at gScratch[0..16) (mirrored into gResult)
static const uint SO_EDGE_PX = 0u;
static const uint SO_EDGE_OFF = 1u;
static const uint SO_EDGE_SEG = 2u;
static const uint SO_EDGE_PTB = 3u;    // segments - 1 per edge, then its exclusive prefix (geometric point base)
static const uint SO_SLOT_B = 4u;      // points per edge slot, then the prefix (output vertex base)
static const uint SO_INNER_B = 5u;     // inner grid points per face, then the prefix
static const uint SO_TRI_B = 6u;       // triangles per face, then the prefix
static const uint SO_PARTIALS = 7u;
static const uint SO_BLOCKS = 8u;
static const uint R_COUNT = 0u;
static const uint H_EP = 1u;
static const uint H_SP = 2u;
static const uint H_IP = 3u;
static const uint H_T = 4u;

// ---- output vertex layout (subdiv_gpu.rs V_STRIDE): mesh.cpp's RtHostVertex subset
static const uint V_STRIDE = 12u;
static const uint V_POS = 0u;
static const uint V_NRM = 3u;
static const uint V_TAN = 6u;   // xyz + bitangent sign
static const uint V_UV = 10u;
static const uint ACC_DISP_STRIDE = 12u;  // per geometric point: faceN 3, height 1, count 1, vertexN 3, newN 3, pad

static const float SD_FLT_MAX = 3.402823466e+38f;

uint threadIndex(uint3 tid) { return tid.x + tid.y * SD_ROW; }
uint groupIndex(uint3 gid) { return gid.x + gid.y * SD_GROUPS_ROW; }

float pf(uint i) { return asfloat(gParams[i]); }
uint pu(uint i) { return gParams[i]; }
uint topo(uint sec, uint i) { return gTopo[gParams[P_SEC + sec] + i]; }
uint po(uint k) { return gParams[P_PATCH + k]; }
uint so(uint k) { return gParams[P_SCR + k]; }

float3 sdNormalizeOr(float3 a, float3 fallback) {
    float l = sqrt(dot(a, a));
    return (l > 1e-20f && isfinite(l)) ? a * (1.0f / l) : fallback;
}

// ---------------------------------------------------------------------------------------------------------------
// Values of either set (positions xyz, or UVs xy with z = 0: the 2D results are the 3D ones' x, y)

float3 setValue(uint uvSet, uint v) {
    if (uvSet != 0u) {
        uint o = pu(P_VAL_UV) + v * 2u;
        return float3(gVals[o], gVals[o + 1u], 0.0f);
    }
    uint o = v * 3u;
    return float3(gVals[o], gVals[o + 1u], gVals[o + 2u]);
}

uint setDim(uint uvSet) { return uvSet != 0u ? 2u : 3u; }

float3 loadP(uint off, uint idx, uint dim) {
    uint o = off + idx * dim;
    return dim == 3u ? float3(gPatch[o], gPatch[o + 1u], gPatch[o + 2u]) : float3(gPatch[o], gPatch[o + 1u], 0.0f);
}

void storeP(uint off, uint idx, uint dim, float3 v) {
    uint o = off + idx * dim;
    gPatch[o] = v.x;
    gPatch[o + 1u] = v.y;
    if (dim == 3u) gPatch[o + 2u] = v.z;
}

uint otherEnd(uint sb, uint e, uint v) {
    uint a = topo(sb + S_EDGE_V0, e);
    return a == v ? topo(sb + S_EDGE_V1, e) : a;
}

uint cornerIndexInFace(uint sb, uint f, uint v) {
    for (uint k = 0u; k < 4u; ++k)
        if (topo(sb + S_FACE_VERTS, f * 4u + k) == v) return k;
    return 0u;
}

// ---------------------------------------------------------------------------------------------------------------
// Per cage: BuildAccPatches

// corner (limit) point and the valence the interior points use, per vertex of set a
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdCorner(uint3 tid : SV_DispatchThreadID) {
    uint v = threadIndex(tid);
    if (v >= gPush.n) return;
    uint uvSet = gPush.a;
    uint sb = uvSet != 0u ? S_UV_SET : 0u;
    uint dim = setDim(uvSet);
    uint e0 = topo(sb + S_V_EDGE_START, v), e1 = topo(sb + S_V_EDGE_START, v + 1u);
    uint f0 = topo(sb + S_V_FACE_START, v), f1 = topo(sb + S_V_FACE_START, v + 1u);
    uint nEdges = e1 - e0, nFaces = f1 - f0;
    // VertexIsInteriorSmooth
    uint sharpCount = 0u;
    uint nb0 = v, nb1 = v;
    for (uint k = e0; k < e1; ++k) {
        uint e = topo(sb + S_V_EDGES, k);
        if ((topo(sb + S_EDGE_FLAGS, e) & 1u) != 0u) {
            if (sharpCount == 0u) nb0 = otherEnd(sb, e, v);
            else if (sharpCount == 1u) nb1 = otherEnd(sb, e, v);
            ++sharpCount;
        }
    }
    bool cornerSharp = (topo(sb + S_V_FLAGS, v) & 1u) != 0u;
    bool smooth = nFaces == nEdges && nEdges >= 3u && sharpCount < 2u && !cornerSharp;
    float3 p = setValue(uvSet, v);
    float3 corner;
    float valence = 4.0f;
    if (smooth) {
        float n = float(nEdges);
        valence = n;
        float3 se = float3(0.0f), sf = float3(0.0f);
        for (uint k = e0; k < e1; ++k) se = se + setValue(uvSet, otherEnd(sb, topo(sb + S_V_EDGES, k), v));
        for (uint k = f0; k < f1; ++k) {
            uint f = topo(sb + S_V_FACES, k);
            uint ci = cornerIndexInFace(sb, f, v);
            sf = sf + setValue(uvSet, topo(sb + S_FACE_VERTS, f * 4u + (ci + 2u) % 4u));
        }
        corner = (p * (n * n) + se * 4.0f + sf) * (1.0f / (n * (n + 5.0f)));
    } else if (sharpCount == 2u && !cornerSharp && nFaces > 1u) {
        corner = (setValue(uvSet, nb0) + p * 4.0f + setValue(uvSet, nb1)) * (1.0f / 6.0f);  // crease B-spline limit
    } else {
        corner = p;
    }
    storeP(po(uvSet != 0u ? PO_CORNER_UV : PO_CORNER_POS), v, dim, corner);
    gPatch[po(PO_VALENCE) + (uvSet != 0u ? pu(P_NV) : 0u) + v] = valence;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csSdInterior(uint3 tid : SV_DispatchThreadID) {
    uint f = threadIndex(tid);
    if (f >= gPush.n) return;
    uint uvSet = gPush.a;
    uint sb = uvSet != 0u ? S_UV_SET : 0u;
    uint dim = setDim(uvSet);
    uint valBase = po(PO_VALENCE) + (uvSet != 0u ? pu(P_NV) : 0u);
    uint outOff = po(uvSet != 0u ? PO_INTERIOR_UV : PO_INTERIOR_POS);
    for (uint k = 0u; k < 4u; ++k) {
        uint v = topo(sb + S_FACE_VERTS, f * 4u + k);
        float3 a = setValue(uvSet, topo(sb + S_FACE_VERTS, f * 4u + (k + 1u) % 4u));
        float3 d = setValue(uvSet, topo(sb + S_FACE_VERTS, f * 4u + (k + 2u) % 4u));
        float3 b = setValue(uvSet, topo(sb + S_FACE_VERTS, f * 4u + (k + 3u) % 4u));
        float n = gPatch[valBase + v];
        storeP(outOff, f * 4u + k, dim, (setValue(uvSet, v) * n + a * 2.0f + b * 2.0f + d) * (1.0f / (n + 5.0f)));
    }
}

// BuildAccPatches' edgePoint: the Bezier point near corner k (nearK) or k + 1 along face side k
float3 accEdgePoint(uint uvSet, uint sb, uint dim, uint f, uint k, bool nearK) {
    uint e = topo(sb + S_FACE_EDGES, f * 4u + k);
    uint vk = topo(sb + S_FACE_VERTS, f * 4u + k), vk1 = topo(sb + S_FACE_VERTS, f * 4u + (k + 1u) % 4u);
    uint v = nearK ? vk : vk1, w = nearK ? vk1 : vk;
    if ((topo(sb + S_EDGE_FLAGS, e) & 1u) != 0u)
        return (setValue(uvSet, v) * 2.0f + setValue(uvSet, w)) * (1.0f / 3.0f);
    uint e0f = topo(sb + S_EDGE_FACE0, e);
    uint g = (e0f == f) ? topo(sb + S_EDGE_FACE1, e) : e0f;
    uint intOff = po(uvSet != 0u ? PO_INTERIOR_UV : PO_INTERIOR_POS);
    float3 own = loadP(intOff, f * 4u + (nearK ? k : (k + 1u) % 4u), dim);
    float3 other = loadP(intOff, g * 4u + cornerIndexInFace(sb, g, v), dim);
    return (own + other) * 0.5f;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csSdPatch(uint3 tid : SV_DispatchThreadID) {
    uint f = threadIndex(tid);
    if (f >= gPush.n) return;
    uint uvSet = gPush.a;
    uint sb = uvSet != 0u ? S_UV_SET : 0u;
    uint dim = setDim(uvSet);
    uint cornerOff = po(uvSet != 0u ? PO_CORNER_UV : PO_CORNER_POS);
    uint intOff = po(uvSet != 0u ? PO_INTERIOR_UV : PO_INTERIOR_POS);
    uint pb = f * 16u;
    uint outOff = po(uvSet != 0u ? PO_PATCH_UV : PO_PATCH_POS);
    // b[i + 4 j]: i along u (v0 -> v1), j along v (v0 -> v3)
    storeP(outOff, pb + 0u, dim, loadP(cornerOff, topo(sb + S_FACE_VERTS, f * 4u + 0u), dim));    // (0, 0)
    storeP(outOff, pb + 3u, dim, loadP(cornerOff, topo(sb + S_FACE_VERTS, f * 4u + 1u), dim));    // (3, 0)
    storeP(outOff, pb + 15u, dim, loadP(cornerOff, topo(sb + S_FACE_VERTS, f * 4u + 2u), dim));   // (3, 3)
    storeP(outOff, pb + 12u, dim, loadP(cornerOff, topo(sb + S_FACE_VERTS, f * 4u + 3u), dim));   // (0, 3)
    storeP(outOff, pb + 5u, dim, loadP(intOff, f * 4u + 0u, dim));                                // (1, 1)
    storeP(outOff, pb + 6u, dim, loadP(intOff, f * 4u + 1u, dim));                                // (2, 1)
    storeP(outOff, pb + 10u, dim, loadP(intOff, f * 4u + 2u, dim));                               // (2, 2)
    storeP(outOff, pb + 9u, dim, loadP(intOff, f * 4u + 3u, dim));                                // (1, 2)
    storeP(outOff, pb + 1u, dim, accEdgePoint(uvSet, sb, dim, f, 0u, true));    // (1, 0) edge 0: v0 -> v1
    storeP(outOff, pb + 2u, dim, accEdgePoint(uvSet, sb, dim, f, 0u, false));   // (2, 0)
    storeP(outOff, pb + 7u, dim, accEdgePoint(uvSet, sb, dim, f, 1u, true));    // (3, 1) edge 1: v1 -> v2
    storeP(outOff, pb + 11u, dim, accEdgePoint(uvSet, sb, dim, f, 1u, false));  // (3, 2)
    storeP(outOff, pb + 14u, dim, accEdgePoint(uvSet, sb, dim, f, 2u, true));   // (2, 3) edge 2: v2 -> v3
    storeP(outOff, pb + 13u, dim, accEdgePoint(uvSet, sb, dim, f, 2u, false));  // (1, 3)
    storeP(outOff, pb + 8u, dim, accEdgePoint(uvSet, sb, dim, f, 3u, true));    // (0, 2) edge 3: v3 -> v0
    storeP(outOff, pb + 4u, dim, accEdgePoint(uvSet, sb, dim, f, 3u, false));   // (0, 1)
}

// PatchEdge: the 4 Bezier points of local side k in face direction (corner k -> corner k + 1), as b[] indices
uint patchEdgeIndex(uint k, uint m) {
    // k 0: (0,0)(1,0)(2,0)(3,0)  1: (3,0)(3,1)(3,2)(3,3)  2: (3,3)(2,3)(1,3)(0,3)  3: (0,3)(0,2)(0,1)(0,0)
    if (k == 0u) return m;
    if (k == 1u) return 3u + 4u * m;
    if (k == 2u) return 15u - m;
    return 12u - 4u * m;
}

// each edge's canonical curve (edgeV0 -> edgeV1) from its first face, as DiceAdaptive's edgeCurve / uvEdgeCurve
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdEdgeCurve(uint3 tid : SV_DispatchThreadID) {
    uint e = threadIndex(tid);
    if (e >= gPush.n) return;
    uint uvSet = gPush.a;
    uint sb = uvSet != 0u ? S_UV_SET : 0u;
    uint dim = setDim(uvSet);
    uint f = topo(sb + S_EDGE_FACE0, e);
    uint k = 0u;
    for (uint kk = 0u; kk < 4u; ++kk) {
        if (topo(sb + S_FACE_EDGES, f * 4u + kk) == e) {
            k = kk;
            break;
        }
    }
    bool rev = topo(sb + S_FACE_VERTS, f * 4u + k) != topo(sb + S_EDGE_V0, e);
    uint patchOff = po(uvSet != 0u ? PO_PATCH_UV : PO_PATCH_POS);
    uint curveOff = po(uvSet != 0u ? PO_UV_EDGE_CURVE : PO_EDGE_CURVE);
    for (uint m = 0u; m < 4u; ++m) {
        float3 c = loadP(patchOff, f * 16u + patchEdgeIndex(k, m), dim);
        storeP(curveOff, e * 4u + (rev ? 3u - m : m), dim, c);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Per camera: edge metric, counts, the cap

float3 curvePoint(uint curveOff, uint e, uint m, uint dim) { return loadP(curveOff, e * 4u + m, dim); }

float sdLength(float3 a) { return sqrt(dot(a, a)); }

// EdgeScreenPx
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdEdgeMetric(uint3 tid : SV_DispatchThreadID) {
    uint e = threadIndex(tid);
    if (e >= gPush.n) return;
    uint co = po(PO_EDGE_CURVE);
    float3 c[4];
    for (uint m = 0u; m < 4u; ++m) c[m] = curvePoint(co, e, m, 3u);
    float len = sdLength(c[1] - c[0]) + sdLength(c[2] - c[1]) + sdLength(c[3] - c[2]);
    bool offscreen = false;
    if (pu(P_HAS_FRUSTUM) != 0u) {
        bool outL = true, outR = true, outB = true, outT = true, behind = true;
        float k = 1.0f + max(pf(P_MARGIN), 0.0f);
        for (uint m = 0u; m < 4u; ++m) {
            float3 p = c[m];
            float x = pf(P_W2C + 0u) * p.x + pf(P_W2C + 1u) * p.y + pf(P_W2C + 2u) * p.z + pf(P_W2C + 3u);
            float y = pf(P_W2C + 4u) * p.x + pf(P_W2C + 5u) * p.y + pf(P_W2C + 6u) * p.z + pf(P_W2C + 7u);
            float w = pf(P_W2C + 12u) * p.x + pf(P_W2C + 13u) * p.y + pf(P_W2C + 14u) * p.z + pf(P_W2C + 15u);
            if (w > 0.0f) behind = false;
            if (!(x < -k * w)) outL = false;
            if (!(x > k * w)) outR = false;
            if (!(y < -k * w)) outB = false;
            if (!(y > k * w)) outT = false;
        }
        offscreen = behind || outL || outR || outB || outT;
    }
    float px;
    if (pu(P_ORTHO) != 0u) {
        px = len * pf(P_PPU);
    } else {
        float3 eye = float3(pf(P_EYE), pf(P_EYE + 1u), pf(P_EYE + 2u));
        float dist = SD_FLT_MAX;
        for (uint m = 0u; m < 4u; ++m) dist = min(dist, sdLength(c[m] - eye));
        dist = min(dist, sdLength((c[0] + c[3]) * 0.5f - eye));
        px = len / max(dist, max(pf(P_NEAR), 1e-6f)) * pf(P_PPR);
    }
    gScratch[so(SO_EDGE_PX) + e] = asuint(px);
    gScratch[so(SO_EDGE_OFF) + e] = offscreen ? 1u : 0u;
}

// SegmentsFor
uint segmentsFor(float px, float target) {
    int lo = max(1, int(pu(P_MIN_SEG)));
    int hi = max(lo, int(pu(P_MAX_SEG)));
    float n = ceil(px / max(target, 1e-6f));
    if (!isfinite(n)) return uint(hi);
    return uint(clamp(int(min(n, float(hi))), lo, hi));
}

uint edgeSegmentsAt(uint e, float scale) {
    float target = (gScratch[so(SO_EDGE_OFF) + e] != 0u ? pf(P_OFFSCREEN) : pf(P_TARGET)) * scale;
    return segmentsFor(asfloat(gScratch[so(SO_EDGE_PX) + e]), target);
}

struct QuadDensity {
    uint e[4];
    uint nu;
    uint nv;
};

QuadDensity density(uint e0, uint e1, uint e2, uint e3) {
    QuadDensity q;
    q.e[0] = e0;
    q.e[1] = e1;
    q.e[2] = e2;
    q.e[3] = e3;
    q.nu = 1u;
    q.nv = 1u;
    if (e0 == 1u && e1 == 1u && e2 == 1u && e3 == 1u) return q;
    q.nu = max(2u, max(e0, e2));
    q.nv = max(2u, max(e1, e3));
    return q;
}

uint quadTriangles(QuadDensity q) {
    if (q.nu == 1u && q.nv == 1u) return 2u;
    uint inner = 2u * (q.nu - 2u) * (q.nv - 2u);
    return inner + q.e[0] + q.e[2] + 2u * (q.nu - 2u) + q.e[1] + q.e[3] + 2u * (q.nv - 2u);
}

QuadDensity faceDensity(uint f) {
    uint sE = so(SO_EDGE_SEG);
    return density(gScratch[sE + topo(S_FACE_EDGES, f * 4u + 0u)], gScratch[sE + topo(S_FACE_EDGES, f * 4u + 1u)],
                   gScratch[sE + topo(S_FACE_EDGES, f * 4u + 2u)], gScratch[sE + topo(S_FACE_EDGES, f * 4u + 3u)]);
}

uint satAdd(uint a, uint b) {
    uint s = a + b;
    return s < a ? 0xFFFFFFFFu : s;
}

groupshared uint gsRed[256];

// triangles at target scale gPush.f, one saturating partial sum per group (gPush.c groups hold faces)
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdCount(uint3 tid : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID) {
    uint f = threadIndex(tid);
    uint tris = 0u;
    if (f < gPush.n) {
        float scale = gPush.f;
        QuadDensity q = density(edgeSegmentsAt(topo(S_FACE_EDGES, f * 4u + 0u), scale),
                                edgeSegmentsAt(topo(S_FACE_EDGES, f * 4u + 1u), scale),
                                edgeSegmentsAt(topo(S_FACE_EDGES, f * 4u + 2u), scale),
                                edgeSegmentsAt(topo(S_FACE_EDGES, f * 4u + 3u), scale));
        tris = quadTriangles(q);
    }
    gsRed[lt.x] = tris;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lt.x < s) gsRed[lt.x] = satAdd(gsRed[lt.x], gsRed[lt.x + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lt.x == 0u && groupIndex(gid) < gPush.c) gScratch[so(SO_PARTIALS) + groupIndex(gid)] = gsRed[0];
}

// one group: the partials' saturating sum -> gResult[R_COUNT]
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdReduce(uint3 lt : SV_GroupThreadID) {
    uint acc = 0u;
    for (uint i = lt.x; i < gPush.n; i += SD_GROUP) acc = satAdd(acc, gScratch[so(SO_PARTIALS) + i]);
    gsRed[lt.x] = acc;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (lt.x < s) gsRed[lt.x] = satAdd(gsRed[lt.x], gsRed[lt.x + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    if (lt.x == 0u) gResult[R_COUNT] = gsRed[0];
}

// the final segments (gPush.a = 1: over budget, every edge 1 segment) and each edge's inner point count
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdEdgeSeg(uint3 tid : SV_DispatchThreadID) {
    uint e = threadIndex(tid);
    if (e >= gPush.n) return;
    uint seg = gPush.a != 0u ? 1u : edgeSegmentsAt(e, gPush.f);
    gScratch[so(SO_EDGE_SEG) + e] = seg;
    gScratch[so(SO_EDGE_PTB) + e] = seg - 1u;
}

// per face: triangles + inner grid points; per edge slot: side points
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdSizes(uint3 tid : SV_DispatchThreadID) {
    uint t = threadIndex(tid);
    if (t < pu(P_NF)) {
        QuadDensity q = faceDensity(t);
        gScratch[so(SO_TRI_B) + t] = quadTriangles(q);
        gScratch[so(SO_INNER_B) + t] = (q.nu == 1u && q.nv == 1u) ? 0u : (q.nu - 1u) * (q.nv - 1u);
    }
    if (t < pu(P_NES)) {
        gScratch[so(SO_SLOT_B) + t] = gScratch[so(SO_EDGE_SEG) + topo(S_ES_EDGE, t)] - 1u;
    }
}

// ---- exclusive prefix sum of gScratch[a .. a + n) in place: blocks of 1024, the block sums, then the add-back
groupshared uint gsScan[256];
groupshared uint gsCarry;

// scans 4 values per thread of the 1024 at `base`, adding `carry`; returns the block's total (all threads)
uint scanBlock1024(uint off, uint n, uint base, uint carry, uint lt) {
    uint v[4];
    uint sum = 0u;
    for (uint k = 0u; k < 4u; ++k) {
        uint i = base + lt * 4u + k;
        v[k] = (i < n) ? gScratch[off + i] : 0u;
        sum += v[k];
    }
    gsScan[lt] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint d = 1u; d < 256u; d <<= 1u) {
        uint add = lt >= d ? gsScan[lt - d] : 0u;
        GroupMemoryBarrierWithGroupSync();
        gsScan[lt] += add;
        GroupMemoryBarrierWithGroupSync();
    }
    uint excl = gsScan[lt] - sum + carry;
    for (uint k = 0u; k < 4u; ++k) {
        uint i = base + lt * 4u + k;
        if (i < n) gScratch[off + i] = excl;
        excl += v[k];
    }
    uint total = gsScan[255];
    GroupMemoryBarrierWithGroupSync();
    return total;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csSdScanLocal(uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID) {
    uint block = groupIndex(gid);
    if (block >= gPush.c) return;  // whole group: uniform
    uint total = scanBlock1024(gPush.a, gPush.n, block * 1024u, 0u, lt.x);
    if (lt.x == 0u) gScratch[so(SO_BLOCKS) + block] = total;
}

// one group: the block sums' exclusive prefix (gPush.n blocks); the grand total -> header / result word gPush.b
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdScanBlocks(uint3 lt : SV_GroupThreadID) {
    if (lt.x == 0u) gsCarry = 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint start = 0u; start < gPush.n; start += 1024u) {
        uint carry = gsCarry;
        uint total = scanBlock1024(so(SO_BLOCKS), gPush.n, start, carry, lt.x);
        if (lt.x == 0u) gsCarry = carry + total;
        GroupMemoryBarrierWithGroupSync();
    }
    if (lt.x == 0u) {
        gScratch[gPush.b] = gsCarry;
        gResult[gPush.b] = gsCarry;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csSdScanAdd(uint3 tid : SV_DispatchThreadID) {
    uint i = threadIndex(tid);
    if (i >= gPush.n) return;
    gScratch[gPush.a + i] += gScratch[so(SO_BLOCKS) + i / 1024u];
}

// ---------------------------------------------------------------------------------------------------------------
// Per camera: tessellation

void bernstein(float t, out float b[4], out float d[4]) {
    float s = 1.0f - t;
    b[0] = s * s * s;
    b[1] = 3.0f * s * s * t;
    b[2] = 3.0f * s * t * t;
    b[3] = t * t * t;
    d[0] = -3.0f * s * s;
    d[1] = 3.0f * s * s - 6.0f * s * t;
    d[2] = 6.0f * s * t - 3.0f * t * t;
    d[3] = 3.0f * t * t;
}

// EvalPatch of face f's patch (positions, or UVs with uvSet)
float3 evalPatch(uint uvSet, uint f, float u, float v, out float3 du, out float3 dv) {
    uint dim = setDim(uvSet);
    uint off = po(uvSet != 0u ? PO_PATCH_UV : PO_PATCH_POS);
    float bu[4], du_[4], bv[4], dv_[4];
    bernstein(u, bu, du_);
    bernstein(v, bv, dv_);
    float3 p = float3(0.0f), pu_ = float3(0.0f), pv_ = float3(0.0f);
    for (uint j = 0u; j < 4u; ++j)
        for (uint i = 0u; i < 4u; ++i) {
            float3 c = loadP(off, f * 16u + i + 4u * j, dim);
            p = p + c * (bu[i] * bv[j]);
            pu_ = pu_ + c * (du_[i] * bv[j]);
            pv_ = pv_ + c * (bu[i] * dv_[j]);
        }
    du = pu_;
    dv = pv_;
    return p;
}

float3 evalCubic(uint curveOff, uint e, uint dim, float t) {
    float b[4], d[4];
    bernstein(t, b, d);
    return loadP(curveOff, e * 4u, dim) * b[0] + loadP(curveOff, e * 4u + 1u, dim) * b[1] +
           loadP(curveOff, e * 4u + 2u, dim) * b[2] + loadP(curveOff, e * 4u + 3u, dim) * b[3];
}

void edgeUV(uint k, float t, out float u, out float v) {
    if (k == 0u) { u = t; v = 0.0f; }
    else if (k == 1u) { u = 1.0f; v = t; }
    else if (k == 2u) { u = 1.0f - t; v = 1.0f; }
    else { u = 0.0f; v = 1.0f - t; }
}

void cornerUV(uint k, out float u, out float v) {
    u = (k == 1u || k == 2u) ? 1.0f : 0.0f;
    v = (k >= 2u) ? 1.0f : 0.0f;
}

// DiceAdaptive's addNormal term: the unit patch normal at (u, v) pulled 1e-3 inside the face (0 when degenerate)
float3 normalTerm(uint f, float u, float v) {
    float uu = clamp(u, 1e-3f, 1.0f - 1e-3f), vv = clamp(v, 1e-3f, 1.0f - 1e-3f);
    float3 du, dv;
    evalPatch(0u, f, uu, vv, du, dv);
    float3 n = cross(du, dv);
    float l = sdLength(n);
    if (l > 1e-30f && isfinite(l)) return n * (1.0f / l);
    return float3(0.0f);
}

void writeVertex(uint id, float3 p, float3 n, float2 uv, uint geo) {
    uint o = id * V_STRIDE;
    gOutV[o + V_POS + 0u] = p.x;
    gOutV[o + V_POS + 1u] = p.y;
    gOutV[o + V_POS + 2u] = p.z;
    gOutV[o + V_NRM + 0u] = n.x;
    gOutV[o + V_NRM + 1u] = n.y;
    gOutV[o + V_NRM + 2u] = n.z;
    gOutV[o + V_TAN + 0u] = 1.0f;
    gOutV[o + V_TAN + 1u] = 0.0f;
    gOutV[o + V_TAN + 2u] = 0.0f;
    gOutV[o + V_TAN + 3u] = 1.0f;
    gOutV[o + V_UV + 0u] = uv.x;
    gOutV[o + V_UV + 1u] = uv.y;
    gOutG[id] = geo;
}

// one vertex per corner slot: the limit point, its UV corner, the normal summed over the slot's faces in face order
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdCornerVerts(uint3 tid : SV_DispatchThreadID) {
    uint s = threadIndex(tid);
    if (s >= pu(P_NCS)) return;
    uint v = topo(S_CS_V, s);
    float3 p = loadP(po(PO_CORNER_POS), v, 3u);
    float2 uv = float2(0.0f);
    if (pu(P_HAS_UV) != 0u) uv = loadP(po(PO_CORNER_UV), topo(S_CS_UV, s), 2u).xy;
    float3 n = float3(0.0f);
    for (uint i = topo(S_CS_INC_START, s); i < topo(S_CS_INC_START, s + 1u); ++i) {
        uint inc = topo(S_CS_INC, i);
        float cu, cv;
        cornerUV(inc & 3u, cu, cv);
        n = n + normalTerm(inc >> 2u, cu, cv);
    }
    writeVertex(s, p, sdNormalizeOr(n, float3(0.0f, 0.0f, 1.0f)), uv, v);
}

uint findLastLE(uint off, uint count, uint t) {
    uint lo = 0u, hi = count;  // base[0] = 0 <= t
    while (hi - lo > 1u) {
        uint mid = (lo + hi) >> 1u;
        if (gScratch[off + mid] <= t) lo = mid;
        else hi = mid;
    }
    return lo;
}

// the side points of every edge slot (canonical index ci = 1 .. m - 1 on the edge's own curve)
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdEdgeVerts(uint3 tid : SV_DispatchThreadID) {
    uint t = threadIndex(tid);
    if (t >= gPush.n) return;
    uint s = findLastLE(so(SO_SLOT_B), pu(P_NES), t);
    uint ci = t - gScratch[so(SO_SLOT_B) + s] + 1u;
    uint e = topo(S_ES_EDGE, s);
    uint m = gScratch[so(SO_EDGE_SEG) + e];
    float3 p = evalCubic(po(PO_EDGE_CURVE), e, 3u, float(ci) / float(m));
    float2 uv = float2(0.0f);
    if (pu(P_HAS_UV) != 0u) {
        uint cui = topo(S_ES_FLIP, s) != 0u ? m - ci : ci;
        uv = evalCubic(po(PO_UV_EDGE_CURVE), topo(S_ES_UVEDGE, s), 2u, float(cui) / float(m)).xy;
    }
    float3 n = float3(0.0f);
    for (uint i = topo(S_ES_INC_START, s); i < topo(S_ES_INC_START, s + 1u); ++i) {
        uint inc = topo(S_ES_INC, i);
        uint f = inc >> 2u, k = inc & 3u;
        bool fwd = topo(S_FACE_VERTS, f * 4u + k) == topo(S_EDGE_V0, e);
        uint fi = fwd ? ci : m - ci;
        float eu, ev;
        edgeUV(k, float(fi) / float(m), eu, ev);
        n = n + normalTerm(f, eu, ev);
    }
    uint geo = pu(P_NV) + gScratch[so(SO_EDGE_PTB) + e] + ci - 1u;
    writeVertex(pu(P_NCS) + t, p, sdNormalizeOr(n, float3(0.0f, 0.0f, 1.0f)), uv, geo);
}

// each quad's inner grid (i in 1 .. nu - 1, j in 1 .. nv - 1)
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdInnerVerts(uint3 tid : SV_DispatchThreadID) {
    uint t = threadIndex(tid);
    if (t >= gPush.n) return;
    uint f = findLastLE(so(SO_INNER_B), pu(P_NF), t);
    uint li = t - gScratch[so(SO_INNER_B) + f];
    QuadDensity q = faceDensity(f);
    uint gw = q.nu - 1u;
    uint i = li % gw + 1u, j = li / gw + 1u;
    float u = float(i) / float(q.nu), v = float(j) / float(q.nv);
    float3 du, dv;
    float3 p = evalPatch(0u, f, u, v, du, dv);
    float2 uv = float2(0.0f);
    if (pu(P_HAS_UV) != 0u) uv = evalPatch(1u, f, u, v, du, dv).xy;
    float3 n = float3(0.0f) + normalTerm(f, u, v);
    uint geo = pu(P_NV) + gScratch[H_EP] + t;
    writeVertex(pu(P_NCS) + gScratch[H_SP] + t, p, sdNormalizeOr(n, float3(0.0f, 0.0f, 1.0f)), uv, geo);
}

// the vertex at index i (0 .. m) of face f's side k, in face direction
uint outerVertex(uint f, uint k, uint i, uint m) {
    if (i == 0u) return topo(S_CORNER_SLOT, f * 4u + k);
    if (i == m) return topo(S_CORNER_SLOT, f * 4u + (k + 1u) % 4u);
    uint e = topo(S_FACE_EDGES, f * 4u + k);
    bool fwd = topo(S_FACE_VERTS, f * 4u + k) == topo(S_EDGE_V0, e);
    uint ci = fwd ? i : m - i;
    uint s = topo(S_EDGE_SLOT, f * 4u + k);
    return pu(P_NCS) + gScratch[so(SO_SLOT_B) + s] + ci - 1u;
}

uint gridVertex(uint innerBase, uint gw, uint i, uint j) { return innerBase + (i - 1u) + (j - 1u) * gw; }

// the inner ring's point j along side k, same direction as the outer side
uint innerVertex(uint innerBase, QuadDensity q, uint k, uint j) {
    uint gw = q.nu - 1u;
    if (k == 0u) return gridVertex(innerBase, gw, j + 1u, 1u);
    if (k == 1u) return gridVertex(innerBase, gw, q.nu - 1u, j + 1u);
    if (k == 2u) return gridVertex(innerBase, gw, q.nu - 1u - j, q.nv - 1u);
    return gridVertex(innerBase, gw, 1u, q.nv - 1u - j);
}

void emitTri(inout uint w, uint a, uint b, uint c, uint origin) {
    gOutI[w * 3u + 0u] = a;
    gOutI[w * 3u + 1u] = b;
    gOutI[w * 3u + 2u] = c;
    gOutF[w] = origin;
    ++w;
}

// DiceAdaptive's triangles of one quad, in its order (a degenerate triangle, which the CPU drops, stays here as a
// zero-area triangle: the counts are fixed before emitting)
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdEmitTris(uint3 tid : SV_DispatchThreadID) {
    uint f = threadIndex(tid);
    if (f >= pu(P_NF)) return;
    uint w = gScratch[so(SO_TRI_B) + f];
    uint origin = topo(S_FACE_ORIGIN, f);
    QuadDensity q = faceDensity(f);
    uint c0 = topo(S_CORNER_SLOT, f * 4u + 0u), c1 = topo(S_CORNER_SLOT, f * 4u + 1u);
    uint c2 = topo(S_CORNER_SLOT, f * 4u + 2u), c3 = topo(S_CORNER_SLOT, f * 4u + 3u);
    if (q.nu == 1u && q.nv == 1u) {
        emitTri(w, c0, c1, c2, origin);
        emitTri(w, c0, c2, c3, origin);
        return;
    }
    uint innerBase = pu(P_NCS) + gScratch[H_SP] + gScratch[so(SO_INNER_B) + f];
    uint gw = q.nu - 1u;
    for (uint j = 1u; j + 1u < q.nv; ++j)
        for (uint i = 1u; i + 1u < q.nu; ++i) {
            emitTri(w, gridVertex(innerBase, gw, i, j), gridVertex(innerBase, gw, i + 1u, j),
                    gridVertex(innerBase, gw, i + 1u, j + 1u), origin);
            emitTri(w, gridVertex(innerBase, gw, i, j), gridVertex(innerBase, gw, i + 1u, j + 1u),
                    gridVertex(innerBase, gw, i, j + 1u), origin);
        }
    // zipper strips
    for (uint k = 0u; k < 4u; ++k) {
        uint m = q.e[k];                                       // outer segments
        uint n = ((k & 1u) == 0u ? q.nu - 1u : q.nv - 1u) - 1u;  // inner segments (0 = a single point)
        uint i = 0u, j = 0u;
        while (i < m || j < n) {
            bool advOuter;
            if (j >= n) advOuter = true;
            else if (i >= m) advOuter = false;
            else advOuter = (2u * i + 1u) * n <= (2u * j + 1u) * m;  // < 2^32: m, n <= max segments
            if (advOuter) {
                emitTri(w, outerVertex(f, k, i, m), outerVertex(f, k, i + 1u, m), innerVertex(innerBase, q, k, j),
                        origin);
                ++i;
            } else {
                emitTri(w, outerVertex(f, k, i, m), innerVertex(innerBase, q, k, j + 1u),
                        innerVertex(innerBase, q, k, j), origin);
                ++j;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Sums (CAS float adds on gAcc), tangents, displacement

void accAddF(uint idx, float v) {
    if (v == 0.0f) return;
    uint cur = gAcc[idx];
    for (uint guard = 0u; guard < 4096u; ++guard) {
        uint prev;
        InterlockedCompareExchange(gAcc[idx], cur, asuint(asfloat(cur) + v), prev);
        if (prev == cur) break;
        cur = prev;
    }
}

void accAdd3(uint idx, float3 v) {
    accAddF(idx, v.x);
    accAddF(idx + 1u, v.y);
    accAddF(idx + 2u, v.z);
}

float3 accLoad3(uint idx) { return float3(asfloat(gAcc[idx]), asfloat(gAcc[idx + 1u]), asfloat(gAcc[idx + 2u])); }

float3 vPos(uint id) {
    uint o = id * V_STRIDE + V_POS;
    return float3(gOutV[o], gOutV[o + 1u], gOutV[o + 2u]);
}
float3 vNrm(uint id) {
    uint o = id * V_STRIDE + V_NRM;
    return float3(gOutV[o], gOutV[o + 1u], gOutV[o + 2u]);
}
float2 vUv(uint id) {
    uint o = id * V_STRIDE + V_UV;
    return float2(gOutV[o], gOutV[o + 1u]);
}

bool finite3(float3 a) { return isfinite(a.x + a.y + a.z); }

// mesh.cpp TessellateAdaptiveSubdiv: per triangle the UV tangent / bitangent, angle-weighted into its corners
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdTangentAccum(uint3 tid : SV_DispatchThreadID) {
    uint t = threadIndex(tid);
    if (t >= gPush.n) return;
    uint ix[3] = { gOutI[t * 3u], gOutI[t * 3u + 1u], gOutI[t * 3u + 2u] };
    float3 P[3];
    float2 UV[3];
    for (uint c = 0u; c < 3u; ++c) {
        P[c] = vPos(ix[c]);
        UV[c] = vUv(ix[c]);
    }
    float3 e1 = P[1] - P[0], e2 = P[2] - P[0];
    float2 d1 = UV[1] - UV[0], d2 = UV[2] - UV[0];
    float det = d1.x * d2.y - d2.x * d1.y;
    if (!(abs(det) > 1e-20f) || !isfinite(det)) return;
    float inv = 1.0f / det;
    float3 T = (e1 * d2.y - e2 * d1.y) * inv;
    float3 B = (e2 * d1.x - e1 * d2.x) * inv;
    if (!isfinite(T.x + T.y + T.z + B.x + B.y + B.z)) return;
    for (uint c = 0u; c < 3u; ++c) {
        float3 a = P[(c + 1u) % 3u] - P[c], b = P[(c + 2u) % 3u] - P[c];
        float la = sdLength(a), lb = sdLength(b);
        if (!(la > 1e-30f) || !(lb > 1e-30f)) continue;
        float angle = acos(min(1.0f, max(-1.0f, dot(a, b) / (la * lb))));
        accAdd3(ix[c] * 6u, T * angle);
        accAdd3(ix[c] * 6u + 3u, B * angle);
    }
}

// mesh.cpp AnyPerpendicular (Frisvad / Duff et al.)
float3 anyPerpendicular(float3 n) {
    float sgn = n.z >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (sgn + n.z);
    float b = n.x * n.y * a;
    return float3(1.0f + sgn * n.x * n.x * a, sgn * b, -sgn * n.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csSdTangentFinal(uint3 tid : SV_DispatchThreadID) {
    uint id = threadIndex(tid);
    if (id >= gPush.n) return;
    float3 N = vNrm(id);
    float ln = sdLength(N);
    N = (ln > 1e-12f && isfinite(ln)) ? N / ln : float3(0.0f, 0.0f, 1.0f);
    float3 tSum = accLoad3(id * 6u), bSum = accLoad3(id * 6u + 3u);
    float3 T = tSum - N * dot(N, tSum);
    float l = sdLength(T);
    T = (l > 1e-12f && isfinite(l)) ? T / l : anyPerpendicular(N);
    uint o = id * V_STRIDE + V_TAN;
    gOutV[o + 0u] = T.x;
    gOutV[o + 1u] = T.y;
    gOutV[o + 2u] = T.z;
    gOutV[o + 3u] = dot(cross(N, T), bSum) < 0.0f ? -1.0f : 1.0f;
}

// ---- renderPass.cpp's displacement heights (EvalProcDispHeight, SampleHeightBilinear)

float dispHash31(int ix, int iy, int iz) {
    uint h = uint(ix) * 374761393u + uint(iy) * 668265263u + uint(iz) * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    return float((h ^ (h >> 16u)) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

float dispValueNoise3(float x, float y, float z) {
    int ix = int(floor(x)), iy = int(floor(y)), iz = int(floor(z));
    float fx = x - float(ix), fy = y - float(iy), fz = z - float(iz);
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float uz = fz * fz * (3.0f - 2.0f * fz);
    float c000 = dispHash31(ix, iy, iz), c100 = dispHash31(ix + 1, iy, iz);
    float c010 = dispHash31(ix, iy + 1, iz), c110 = dispHash31(ix + 1, iy + 1, iz);
    float c001 = dispHash31(ix, iy, iz + 1), c101 = dispHash31(ix + 1, iy, iz + 1);
    float c011 = dispHash31(ix, iy + 1, iz + 1), c111 = dispHash31(ix + 1, iy + 1, iz + 1);
    float a0 = c000 + (c100 - c000) * ux, a1 = c010 + (c110 - c010) * ux;
    float b0 = c001 + (c101 - c001) * ux, b1 = c011 + (c111 - c011) * ux;
    float a = a0 + (a1 - a0) * uy, b = b0 + (b1 - b0) * uy;
    return a + (b - a) * uz;
}

float evalProcDispHeight(uint kind, float scale, float detail, float roughness, float3 pos) {
    float px = pos.x * scale, py = pos.y * scale, pz = pos.z * scale;
    if (kind == 1u) {
        int octs = clamp(int(ceil(detail)), 1, 8);
        float amp = 1.0f, freq = 1.0f, sum = 0.0f, norm = 0.0f;
        float gain = clamp(roughness, 0.1f, 0.9f);
        for (int o = 0; o < octs; ++o) {
            sum += amp * dispValueNoise3(px * freq, py * freq, pz * freq);
            norm += amp;
            amp *= gain;
            freq *= 2.0f;
        }
        return (norm > 1e-6f) ? (sum / norm) : 0.5f;
    }
    if (kind == 2u) {
        int cx = int(floor(px)), cy = int(floor(py)), cz = int(floor(pz));
        float minD2 = 1e9f;
        for (int dz = -1; dz <= 1; ++dz)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = cx + dx, ny = cy + dy, nz = cz + dz;
                    float jx = float(nx) + dispHash31(nx * 3 + 1, ny * 5 + 2, nz * 7 + 3);
                    float jy = float(ny) + dispHash31(nx * 7 + 4, ny * 3 + 5, nz * 5 + 6);
                    float jz = float(nz) + dispHash31(nx * 5 + 7, ny * 7 + 8, nz * 3 + 9);
                    float d2 = (jx - px) * (jx - px) + (jy - py) * (jy - py) + (jz - pz) * (jz - pz);
                    if (d2 < minD2) minD2 = d2;
                }
        return clamp(sqrt(minD2), 0.0f, 1.0f);
    }
    if (kind == 3u) return 0.5f + 0.5f * sin(px * 20.0f - 3.14159265358979323846f * 0.5f);
    if (kind == 4u) {
        int c = (int(floor(px + 1e-5f)) + int(floor(py + 1e-5f)) + int(floor(pz + 1e-5f))) & 1;
        return c != 0 ? 1.0f : 0.0f;
    }
    return 0.5f;
}

int wrapIndex(int i, int n) {
    int r = i % n;
    return r < 0 ? r + n : r;
}

float sampleHeightBilinear(int w, int h, float u, float v) {
    float fu = u - floor(u);
    float fv = v - floor(v);
    float x = fu * float(w) - 0.5f;
    float y = fv * float(h) - 0.5f;
    int x0 = int(floor(x));
    int y0 = int(floor(y));
    float tx = x - float(x0);
    float ty = y - float(y0);
    int ix0 = wrapIndex(x0, w), ix1 = wrapIndex(x0 + 1, w);
    int iy0 = wrapIndex(y0, h), iy1 = wrapIndex(y0 + 1, h);
    float c00 = gHeight[uint(iy0) * uint(w) + uint(ix0)];
    float c10 = gHeight[uint(iy0) * uint(w) + uint(ix1)];
    float c01 = gHeight[uint(iy1) * uint(w) + uint(ix0)];
    float c11 = gHeight[uint(iy1) * uint(w) + uint(ix1)];
    float c0 = c00 + (c10 - c00) * tx;
    float c1 = c01 + (c11 - c01) * tx;
    return c0 + (c1 - c0) * ty;
}

float dispHeight(uint id) {
    int w = int(pu(P_D_W)), h = int(pu(P_D_H));
    if (w > 0 && h > 0) {
        float2 uv = vUv(id);
        return sampleHeightBilinear(w, h, uv.x, uv.y);
    }
    uint kind = pu(P_D_KIND);
    if (kind != 0u) return evalProcDispHeight(kind, pf(P_D_PSCALE), pf(P_D_DETAIL), pf(P_D_ROUGH), vPos(id));
    return pf(P_D_MID);
}

// pass 1: per triangle corner, its face's (area-weighted) normal, height sample and count into the corner's point
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdDispAccum(uint3 tid : SV_DispatchThreadID) {
    uint t = threadIndex(tid);
    if (t >= gPush.n) return;
    uint ix[3] = { gOutI[t * 3u], gOutI[t * 3u + 1u], gOutI[t * 3u + 2u] };
    float3 p0 = vPos(ix[0]), p1 = vPos(ix[1]), p2 = vPos(ix[2]);
    float3 fn = cross(p1 - p0, p2 - p0);
    for (uint k = 0u; k < 3u; ++k) {
        uint g = gOutG[ix[k]] * ACC_DISP_STRIDE;
        accAdd3(g + 0u, fn);
        accAddF(g + 3u, dispHeight(ix[k]));
        InterlockedAdd(gAcc[g + 4u], 1u);
        accAdd3(g + 5u, vNrm(ix[k]));  // fallback direction when the face normals cancel (one per point)
    }
}

float3 dispDirection(uint g) {
    float3 n = accLoad3(g + 0u);
    if (sdLength(n) > 1e-8f) return normalize(n);
    return sdNormalizeOr(accLoad3(g + 5u), float3(0.0f, 0.0f, 1.0f));
}

// pass 2: every vertex along its point's welded normal by its point's mean height (the same for every copy)
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdDispApply(uint3 tid : SV_DispatchThreadID) {
    uint id = threadIndex(tid);
    if (id >= gPush.n) return;
    uint g = gOutG[id] * ACC_DISP_STRIDE;
    float3 n = dispDirection(g);
    uint count = gAcc[g + 4u];
    float mid = pf(P_D_MID);
    float h = count > 0u ? asfloat(gAcc[g + 3u]) / float(count) : mid;
    float disp = (h - mid) * pf(P_D_SCALE);
    uint o = id * V_STRIDE + V_POS;
    gOutV[o + 0u] += n.x * disp;
    gOutV[o + 1u] += n.y * disp;
    gOutV[o + 2u] += n.z * disp;
}

// pass 3: area-weighted normals of the displaced surface, per point
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdDispNormalAccum(uint3 tid : SV_DispatchThreadID) {
    uint t = threadIndex(tid);
    if (t >= gPush.n) return;
    uint ix[3] = { gOutI[t * 3u], gOutI[t * 3u + 1u], gOutI[t * 3u + 2u] };
    float3 p0 = vPos(ix[0]), p1 = vPos(ix[1]), p2 = vPos(ix[2]);
    float3 fn = cross(p1 - p0, p2 - p0);
    for (uint k = 0u; k < 3u; ++k) accAdd3(gOutG[ix[k]] * ACC_DISP_STRIDE + 8u, fn);
}

// the new normal (the displacement direction when degenerate) and the tangent re-orthogonalised against it
[shader("compute")]
[numthreads(256, 1, 1)]
void csSdDispNormalFinal(uint3 tid : SV_DispatchThreadID) {
    uint id = threadIndex(tid);
    if (id >= gPush.n) return;
    uint g = gOutG[id] * ACC_DISP_STRIDE;
    float3 n = accLoad3(g + 8u);
    if (sdLength(n) > 1e-8f) n = normalize(n);
    else n = dispDirection(g);
    uint o = id * V_STRIDE;
    gOutV[o + V_NRM + 0u] = n.x;
    gOutV[o + V_NRM + 1u] = n.y;
    gOutV[o + V_NRM + 2u] = n.z;
    float3 T = float3(gOutV[o + V_TAN], gOutV[o + V_TAN + 1u], gOutV[o + V_TAN + 2u]);
    T -= n * dot(n, T);
    if (sdLength(T) > 1e-6f) {
        T = normalize(T);
    } else {
        float3 a = abs(n.x) < 0.9f ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
        T = normalize(a - n * dot(n, a));
    }
    gOutV[o + V_TAN + 0u] = T.x;
    gOutV[o + V_TAN + 1u] = T.y;
    gOutV[o + V_TAN + 2u] = T.z;
}
