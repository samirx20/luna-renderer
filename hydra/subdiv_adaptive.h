// Luna v3 M5-B §3: camera-distance adaptive Catmull-Clark dicing (replaces the uniform 4-to-1 subdivision capped at
// 65k triangles in renderPass.cpp DisplaceMeshCrackFree).
//
// Pure, header-only C++17 (no USD, no OpenSubdiv): the integration step converts the HdMeshTopology / primvars into a
// ControlMesh, calls DiceAdaptive(), and hands the DicedMesh to the existing displacement + upload path. Nothing
// includes this header yet.
//
// Pipeline
//   1. Base refinement: L global Catmull-Clark levels (L = clamp(max(baseLevels, ceil(max finite crease sharpness)),
//      1, maxBaseLevels), lowered when the refined quad count alone would break the triangle budget). Rules: Catmull &
//      Clark 1978 with the Pixar semi-sharp crease rules (DeRose, Kass & Truong 1998): sharp edge -> midpoint, crease
//      vertex (2 sharp edges) -> (a + 6v + b) / 8, corner (> 2 sharp edges, corner sharpness, or a boundary vertex
//      with one face) -> v; fractional sharpness blends smooth and sharp results; each level lowers sharpness by 1.
//      Boundaries are infinitely sharp (USD "edgeAndCorner"). USD sharpness >= 10 is infinite. After level 1 every
//      face is a quad.
//   2. Patches: each refined quad becomes a bicubic Bezier patch by Approximate Catmull-Clark (Loop & Schaefer 2008):
//        corner   = limit position: smooth (n^2 v + 4 sum e_i + sum f_i) / (n (n + 5)); crease (a + 4v + b) / 6;
//                   corner v,
//        interior = (n v + 2 a + 2 b + f) / (n + 5)  (n = valence; 4 on crease / corner vertices),
//        edge     = midpoint of the two interior points across the edge (smooth edge), or (2v + w) / 3 on a sharp
//                   edge (the crease B-spline's Bezier points).
//      Exact Catmull-Clark limit on regular regions, C0 (watertight) everywhere: a patch's boundary curve depends
//      only on data both faces of the edge share. Remaining semi-sharp creases after the base levels are kept sharp.
//   3. Dicing factor per EDGE (never per face, so two faces always agree on a shared edge: no T-junctions):
//        px = (|P0P1| + |P1P2| + |P2P3|) / max(dist(eye, edge), near) * pixelsPerRadian   (perspective; the length of
//             the edge's Bezier control polygon, an upper bound of the curve length) or * pixelsPerUnit (ortho),
//        segments = clamp(ceil(px / target), minEdgeSegments, maxEdgeSegments), target = targetEdgePx (default 1 px:
//             sub-pixel triangles near the camera) or offscreenEdgePx (default 24 px) for an edge whose 4 control
//             points all lie outside one side plane of the frustum (or behind the eye).
//      Each quad's inner density is nu = max(bottom, top), nv = max(left, right) (>= 2 when any side is > 1); the
//      inner (nu - 1) x (nv - 1) grid is stitched to each side's own segment count by a zipper strip, and side points
//      are shared vertices keyed by (edge, canonical index): watertight, T-junction free.
//   4. Hard triangle cap: the exact triangle count is known before tessellating; when it exceeds maxTriangles every
//      target is scaled up (binary search on one global scale) until it fits. stats.scale reports it, stats.capped
//      whether it was needed, stats.overBudget when even 1 segment per edge does not fit (the base quads are emitted).
//   UVs: face-varying UVs get their own topology (corners welded by (vertex, uv)); UV seams and boundaries become
//   sharp boundaries of that topology, so UVs are smooth inside each chart and along its boundary curve, and seams
//   never bleed (OpenSubdiv FVAR_LINEAR_NONE behaviour). Output vertices are keyed by (geometry key, uv key), so a
//   seam splits vertices exactly where the UVs differ.
//   Normals: patch normals (dP/du x dP/dv), accumulated over the faces that share a vertex, then normalised.
//   Winding: output triangles keep the control faces' orientation (counter-clockwise faces -> counter-clockwise tris).
//   GPU (Luna rank 15): BuildGpuCage packs step 1's refined cage once per topology; engine subdiv_gpu.rs runs steps
//   2-4 (patches, edge factors, the cap's binary search over a GPU triangle count, tessellation) with the same
//   formulas, vertex sharing and point numbering. DiceAdaptive stays the CPU fallback and the reference.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rostrum_subdiv {

struct Vec2 {
    float x = 0.0f, y = 0.0f;
};
struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(Vec2 a, float s) { return {a.x * s, a.y * s}; }
inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float Dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 Cross(Vec3 a, Vec3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
inline float Length(Vec3 a) { return std::sqrt(Dot(a, a)); }
inline Vec3 NormalizeOr(Vec3 a, Vec3 fallback) {
    float l = Length(a);
    return (l > 1e-20f && std::isfinite(l)) ? a * (1.0f / l) : fallback;
}
template <class T>
inline T Lerp(T a, T b, float t) {
    return a + (b - a) * t;
}

constexpr float kInfiniteSharpness = std::numeric_limits<float>::infinity();
constexpr float kUsdInfiniteSharpness = 10.0f;  // USD / OpenSubdiv: sharpness >= 10 is infinitely sharp

// USD-shaped control mesh. creaseSharpnesses holds one value per crease (size == creaseLengths.size()) or one per
// crease EDGE (size == sum(creaseLengths[i] - 1)). faceVaryingUV: one UV per face-vertex (size ==
// faceVertexIndices.size()) or empty.
struct ControlMesh {
    std::vector<Vec3> positions;
    std::vector<int> faceVertexCounts;
    std::vector<int> faceVertexIndices;
    std::vector<Vec2> faceVaryingUV;
    std::vector<int> creaseIndices;
    std::vector<int> creaseLengths;
    std::vector<float> creaseSharpnesses;
    std::vector<int> cornerIndices;
    std::vector<float> cornerSharpnesses;
};

// Camera used for the dicing metric, world space (metres).
struct DiceCamera {
    Vec3 eye;
    // world -> clip, row-major: clip = M * (x, y, z, 1). Only the x / y side planes and w > 0 are used (so either
    // depth convention works). Set hasFrustum = false to treat everything as on screen.
    std::array<float, 16> worldToClip = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    bool hasFrustum = true;
    bool orthographic = false;
    float pixelsPerRadian = 1000.0f;  // perspective: viewport height (px) / vertical field of view (radians)
    float pixelsPerUnit = 100.0f;     // orthographic: viewport height (px) / ortho view height (world units)
    float nearClip = 0.01f;           // distances below this count as this (m)
};

struct DiceSettings {
    float targetEdgePx = 1.0f;        // on-screen edge length target (px); < 1 = sub-pixel
    float offscreenEdgePx = 24.0f;    // target for edges fully outside the frustum (they still shade reflections)
    float frustumMarginNdc = 0.15f;   // the frustum side planes are widened by this fraction before culling
    int minEdgeSegments = 1;
    int maxEdgeSegments = 64;         // per refined edge, per side of a quad
    int baseLevels = 1;               // >= 1 (the first level makes every face a quad)
    int maxBaseLevels = 7;            // semi-sharp creases ask for ceil(sharpness) levels, capped here (and lowered
                                      // while the refined cage alone would pass maxTriangles)
    size_t maxTriangles = 2000000;    // VRAM cap for this mesh; the caller sizes it from free VRAM
                                      // (RtSubdivCamera::TriangleBudget), 2 M = the 4 GB card's size
};

struct DiceStats {
    int baseLevels = 0;
    size_t baseQuads = 0;
    size_t triangles = 0;
    size_t vertices = 0;
    float scale = 1.0f;               // the global target multiplier the triangle cap applied (1 = none)
    bool capped = false;
    bool overBudget = false;          // even 1 segment per edge exceeds maxTriangles (base quads emitted anyway)
};

// Where a diced vertex lies: a face of the refined cage it is on (child i of face f is f * 4 + i after the first level,
// whose faces are the control faces' corners in turn), and u, v there (corner 0 = 0,0; 1 = 1,0; 2 = 1,1; 3 = 0,1).
struct DicePlace {
    uint32_t face = 0;
    float u = 0.0f, v = 0.0f;
};
static_assert(sizeof(DicePlace) == 12, "rt_subdiv_gpu_take's words");

struct DicedMesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<Vec2> uvs;            // empty when the control mesh has no face-varying UVs
    std::vector<uint32_t> indices;    // triangle list
    std::vector<uint32_t> faceOfTri;  // control face index of each triangle
    // The geometric point of each vertex: UV-seam copies of one point share it (ids [0, refined vertices) = corners,
    // then each refined edge's inner points in edge order, then each quad's inner grid in emit order). Displacement
    // welds by it (one normal and one height per point: watertight); the GPU dicer numbers points the same way.
    std::vector<uint32_t> geoOfVertex;
    std::vector<DicePlace> places;    // of each vertex
    uint32_t geoCount = 0;
    DiceStats stats;
};

// Luna rank 15: step 1's base levels as weights. Catmull-Clark refinement (semi-sharp creases included) is linear in
// the points: each level's child point is a fixed weighted sum of its parent points, the weights set by topology and
// sharpness alone. Recorded once per topology (RefineForDicing / BuildGpuCage with `ops`), they make the refined
// cage of new points (an animated mesh's next frame) as sparse sums: no topology, no hash maps, no re-refinement.
struct RefineOps {
    struct Level {
        uint32_t numParent = 0;
        std::vector<uint32_t> start;  // child v's terms are [start[v], start[v + 1])
        std::vector<uint32_t> idx;    // parent point
        std::vector<float> w;         // its weight
    };
    uint32_t numControl = 0;
    std::vector<Level> levels;
    bool Empty() const { return levels.empty(); }
    size_t Bytes() const {
        size_t b = 0;
        for (Level const &l : levels) b += (l.start.size() + l.idx.size() + l.w.size()) * 4;
        return b;
    }
};

namespace detail {

inline uint64_t EdgeKey(uint32_t a, uint32_t b) {
    if (a > b) std::swap(a, b);
    return (uint64_t(a) << 32) | uint64_t(b);
}

using SharpMap = std::unordered_map<uint64_t, float>;

// Polygon topology with edges, incidence and crease data.
struct Topo {
    uint32_t numVerts = 0;
    std::vector<uint32_t> faceStart, faceCount, faceVerts, faceEdges;  // faceEdges[i] = edge (v_i, v_{i+1})
    std::vector<uint32_t> faceOrigin;                                   // control face index
    std::vector<uint32_t> edgeV0, edgeV1;                               // edgeV0 < edgeV1
    std::vector<float> edgeSharp;                                       // inf = boundary / non-manifold / infinite
    std::vector<uint32_t> edgeFaceCount, edgeFace0, edgeFace1;
    std::vector<float> cornerSharp;                                     // per vertex
    std::vector<uint32_t> vEdgeStart, vEdges, vFaceStart, vFaces;      // CSR incidence
};

inline void BuildTopo(Topo &t, SharpMap const &sharp) {
    size_t nf = t.faceCount.size();
    t.faceEdges.assign(t.faceVerts.size(), 0u);
    std::unordered_map<uint64_t, uint32_t> edgeId;
    edgeId.reserve(t.faceVerts.size());
    t.edgeV0.clear();
    t.edgeV1.clear();
    t.edgeFaceCount.clear();
    t.edgeFace0.clear();
    t.edgeFace1.clear();
    for (size_t f = 0; f < nf; ++f) {
        uint32_t s = t.faceStart[f], n = t.faceCount[f];
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t a = t.faceVerts[s + i], b = t.faceVerts[s + (i + 1) % n];
            uint64_t k = EdgeKey(a, b);
            auto it = edgeId.find(k);
            uint32_t e;
            if (it == edgeId.end()) {
                e = uint32_t(t.edgeV0.size());
                edgeId.emplace(k, e);
                t.edgeV0.push_back(std::min(a, b));
                t.edgeV1.push_back(std::max(a, b));
                t.edgeFaceCount.push_back(0);
                t.edgeFace0.push_back(UINT32_MAX);
                t.edgeFace1.push_back(UINT32_MAX);
            } else {
                e = it->second;
            }
            uint32_t &cnt = t.edgeFaceCount[e];
            if (cnt == 0) t.edgeFace0[e] = uint32_t(f);
            else if (cnt == 1) t.edgeFace1[e] = uint32_t(f);
            ++cnt;
            t.faceEdges[s + i] = e;
        }
    }
    size_t ne = t.edgeV0.size();
    t.edgeSharp.assign(ne, 0.0f);
    for (size_t e = 0; e < ne; ++e) {
        if (t.edgeFaceCount[e] != 2) {
            t.edgeSharp[e] = kInfiniteSharpness;
            continue;
        }
        auto it = sharp.find(EdgeKey(t.edgeV0[e], t.edgeV1[e]));
        if (it != sharp.end()) t.edgeSharp[e] = it->second;
    }
    if (t.cornerSharp.size() != t.numVerts) t.cornerSharp.resize(t.numVerts, 0.0f);
    // CSR incidence
    std::vector<uint32_t> ec(t.numVerts + 1, 0), fc(t.numVerts + 1, 0);
    for (size_t e = 0; e < ne; ++e) {
        ++ec[t.edgeV0[e] + 1];
        ++ec[t.edgeV1[e] + 1];
    }
    for (size_t f = 0; f < nf; ++f)
        for (uint32_t i = 0; i < t.faceCount[f]; ++i) ++fc[t.faceVerts[t.faceStart[f] + i] + 1];
    for (uint32_t v = 0; v < t.numVerts; ++v) {
        ec[v + 1] += ec[v];
        fc[v + 1] += fc[v];
    }
    t.vEdgeStart = ec;
    t.vFaceStart = fc;
    t.vEdges.assign(ec[t.numVerts], 0u);
    t.vFaces.assign(fc[t.numVerts], 0u);
    std::vector<uint32_t> ep(ec.begin(), ec.end() - 1), fp(fc.begin(), fc.end() - 1);
    for (size_t e = 0; e < ne; ++e) {
        t.vEdges[ep[t.edgeV0[e]]++] = uint32_t(e);
        t.vEdges[ep[t.edgeV1[e]]++] = uint32_t(e);
    }
    for (size_t f = 0; f < nf; ++f)
        for (uint32_t i = 0; i < t.faceCount[f]; ++i) {
            uint32_t v = t.faceVerts[t.faceStart[f] + i];
            t.vFaces[fp[v]++] = uint32_t(f);
        }
}

inline uint32_t OtherEnd(Topo const &t, uint32_t e, uint32_t v) {
    return (t.edgeV0[e] == v) ? t.edgeV1[e] : t.edgeV0[e];
}

// One Catmull-Clark level with semi-sharp creases. Child vertex ids: [0, nv) vertex points, [nv, nv + ne) edge
// points, [nv + ne, nv + ne + nf) face points. Child face i*n.. keeps the parent face order.
template <class T>
inline void RefineLevel(Topo const &t, std::vector<T> const &val, SharpMap const &sharpIn, Topo &c,
                        std::vector<T> &cval, SharpMap &sharpOut) {
    (void)sharpIn;
    uint32_t nv = t.numVerts;
    uint32_t ne = uint32_t(t.edgeV0.size());
    uint32_t nf = uint32_t(t.faceCount.size());
    cval.assign(size_t(nv) + ne + nf, T{});
    // face points
    for (uint32_t f = 0; f < nf; ++f) {
        T s{};
        for (uint32_t i = 0; i < t.faceCount[f]; ++i) s = s + val[t.faceVerts[t.faceStart[f] + i]];
        cval[nv + ne + f] = s * (1.0f / float(t.faceCount[f]));
    }
    // edge points
    for (uint32_t e = 0; e < ne; ++e) {
        T mid = (val[t.edgeV0[e]] + val[t.edgeV1[e]]) * 0.5f;
        float s = t.edgeSharp[e];
        if (s >= 1.0f || t.edgeFaceCount[e] != 2) {
            cval[nv + e] = mid;
        } else {
            T smooth = (val[t.edgeV0[e]] + val[t.edgeV1[e]] + cval[nv + ne + t.edgeFace0[e]] +
                        cval[nv + ne + t.edgeFace1[e]]) * 0.25f;
            cval[nv + e] = (s > 0.0f) ? Lerp(smooth, mid, s) : smooth;
        }
    }
    // vertex points
    for (uint32_t v = 0; v < nv; ++v) {
        T p = val[v];
        uint32_t e0 = t.vEdgeStart[v], e1 = t.vEdgeStart[v + 1];
        uint32_t f0 = t.vFaceStart[v], f1 = t.vFaceStart[v + 1];
        uint32_t nEdges = e1 - e0, nFaces = f1 - f0;
        if (nEdges == 0) {
            cval[v] = p;
            continue;
        }
        uint32_t sharpCount = 0;
        float sharpSum = 0.0f;
        T sharpNb[2] = {p, p};
        for (uint32_t k = e0; k < e1; ++k) {
            uint32_t e = t.vEdges[k];
            if (t.edgeSharp[e] > 0.0f) {
                if (sharpCount < 2) sharpNb[sharpCount] = val[OtherEnd(t, e, v)];
                ++sharpCount;
                sharpSum += std::min(t.edgeSharp[e], 1.0f);
            }
        }
        bool interior = (nFaces == nEdges) && nEdges >= 3;
        T smooth = p;
        if (interior) {
            T q{}, r{};
            for (uint32_t k = f0; k < f1; ++k) q = q + cval[nv + ne + t.vFaces[k]];
            for (uint32_t k = e0; k < e1; ++k) {
                uint32_t e = t.vEdges[k];
                r = r + (val[t.edgeV0[e]] + val[t.edgeV1[e]]) * 0.5f;
            }
            float n = float(nEdges);
            q = q * (1.0f / n);
            r = r * (1.0f / n);
            smooth = (q + r * 2.0f + p * (n - 3.0f)) * (1.0f / n);
        }
        T crease = (sharpNb[0] + p * 6.0f + sharpNb[1]) * 0.125f;
        T result = smooth;
        bool boundaryCorner = (nFaces == 1);
        if (sharpCount > 2 || boundaryCorner) {
            float w = boundaryCorner ? 1.0f : std::min(sharpSum / float(sharpCount), 1.0f);
            result = Lerp(interior ? smooth : crease, p, w);
        } else if (sharpCount == 2) {
            float w = interior ? std::min(sharpSum * 0.5f, 1.0f) : 1.0f;
            result = Lerp(smooth, crease, w);
        }
        float cs = t.cornerSharp[v];
        if (cs > 0.0f) result = Lerp(result, p, std::min(cs, 1.0f));
        cval[v] = result;
    }
    // child topology
    c = Topo{};
    c.numVerts = nv + ne + nf;
    size_t childFaces = 0;
    for (uint32_t f = 0; f < nf; ++f) childFaces += t.faceCount[f];
    c.faceStart.reserve(childFaces);
    c.faceCount.reserve(childFaces);
    c.faceVerts.reserve(childFaces * 4);
    c.faceOrigin.reserve(childFaces);
    for (uint32_t f = 0; f < nf; ++f) {
        uint32_t s = t.faceStart[f], n = t.faceCount[f];
        for (uint32_t i = 0; i < n; ++i) {
            c.faceStart.push_back(uint32_t(c.faceVerts.size()));
            c.faceCount.push_back(4);
            c.faceVerts.push_back(t.faceVerts[s + i]);
            c.faceVerts.push_back(nv + t.faceEdges[s + i]);
            c.faceVerts.push_back(nv + ne + f);
            c.faceVerts.push_back(nv + t.faceEdges[s + (i + n - 1) % n]);
            c.faceOrigin.push_back(t.faceOrigin[f]);
        }
    }
    sharpOut.clear();
    for (uint32_t e = 0; e < ne; ++e) {
        float s = t.edgeSharp[e];
        if (!(s > 0.0f) || t.edgeFaceCount[e] != 2) continue;  // boundaries re-derive from face counts
        float cs = std::isinf(s) ? s : s - 1.0f;
        if (cs <= 0.0f) continue;
        sharpOut[EdgeKey(t.edgeV0[e], nv + e)] = cs;
        sharpOut[EdgeKey(nv + e, t.edgeV1[e])] = cs;
    }
    c.cornerSharp.assign(c.numVerts, 0.0f);
    for (uint32_t v = 0; v < nv; ++v) {
        float s = t.cornerSharp[v];
        c.cornerSharp[v] = std::isinf(s) ? s : std::max(0.0f, s - 1.0f);
    }
    BuildTopo(c, sharpOut);
}

// Luna rank 15: a weighted sum of one level's parent points: RefineLevel run on these records a level's weights.
struct Lin {
    std::vector<std::pair<uint32_t, float>> t;
};
inline Lin operator+(Lin a, Lin const &b) {
    a.t.insert(a.t.end(), b.t.begin(), b.t.end());
    return a;
}
inline Lin operator-(Lin a, Lin const &b) {
    a.t.reserve(a.t.size() + b.t.size());
    for (auto const &x : b.t) a.t.emplace_back(x.first, -x.second);
    return a;
}
inline Lin operator*(Lin a, float s) {
    for (auto &x : a.t) x.second *= s;
    return a;
}

// One level of `t` (its sharpness `sharp`) as weights into `out` and its child topology into `c` / `sharpOut`,
// exactly as RefineLevel makes them for points.
inline void RecordLevel(Topo const &t, SharpMap const &sharp, Topo &c, SharpMap &sharpOut, RefineOps::Level &out) {
    std::vector<Lin> basis(t.numVerts);
    for (uint32_t i = 0; i < t.numVerts; ++i) basis[i].t.emplace_back(i, 1.0f);
    std::vector<Lin> cl;
    RefineLevel(t, basis, sharp, c, cl, sharpOut);
    std::vector<Lin>().swap(basis);
    out = RefineOps::Level{};
    out.numParent = t.numVerts;
    out.start.assign(cl.size() + 1, 0u);
    for (size_t v = 0; v < cl.size(); ++v) {
        auto &terms = cl[v].t;
        std::sort(terms.begin(), terms.end(), [](auto const &a, auto const &b) { return a.first < b.first; });
        size_t const first = out.idx.size();
        for (auto const &x : terms) {
            if (out.idx.size() > first && out.idx.back() == x.first) {
                out.w.back() += x.second;
            } else {
                out.idx.push_back(x.first);
                out.w.push_back(x.second);
            }
        }
        std::vector<std::pair<uint32_t, float>>().swap(terms);  // the level's peak stays one child's terms
        out.start[v + 1] = uint32_t(out.idx.size());
    }
}

// One recorded level applied to points.
inline bool ApplyLevel(RefineOps::Level const &l, std::vector<Vec3> const &cur, std::vector<Vec3> &next) {
    if (cur.size() != l.numParent || l.start.empty()) return false;
    size_t const n = l.start.size() - 1;
    next.assign(n, Vec3{});
    for (size_t v = 0; v < n; ++v) {
        Vec3 s{};
        for (uint32_t k = l.start[v]; k < l.start[v + 1]; ++k) s = s + cur[l.idx[k]] * l.w[k];
        next[v] = s;
    }
    return true;
}

// The refined points of `control` through every recorded level. False when `control` is not the recorded count.
inline bool ApplyRefineOps(RefineOps const &ops, std::vector<Vec3> const &control, std::vector<Vec3> &out) {
    if (ops.Empty() || control.size() != ops.numControl) return false;
    std::vector<Vec3> cur = control, next;
    for (RefineOps::Level const &l : ops.levels) {
        if (!ApplyLevel(l, cur, next)) return false;
        cur.swap(next);
    }
    out = std::move(cur);
    return true;
}

// Approximate Catmull-Clark (Loop & Schaefer 2008) Bezier patches on an all-quad topology.
template <class T>
struct AccPatches {
    std::vector<T> corner;                  // per vertex: limit-ish position
    std::vector<std::array<T, 4>> interior; // per face, per corner k
    std::vector<std::array<T, 16>> patch;   // per face, b[i + 4 j], i along u (v0 -> v1), j along v (v0 -> v3)
};

inline bool VertexIsInteriorSmooth(Topo const &t, uint32_t v, uint32_t &sharpCount, uint32_t sharpNb[2]) {
    uint32_t e0 = t.vEdgeStart[v], e1 = t.vEdgeStart[v + 1];
    sharpCount = 0;
    sharpNb[0] = sharpNb[1] = v;
    for (uint32_t k = e0; k < e1; ++k) {
        uint32_t e = t.vEdges[k];
        if (t.edgeSharp[e] > 0.0f) {
            if (sharpCount < 2) sharpNb[sharpCount] = OtherEnd(t, e, v);
            ++sharpCount;
        }
    }
    uint32_t nEdges = e1 - e0, nFaces = t.vFaceStart[v + 1] - t.vFaceStart[v];
    return nFaces == nEdges && nEdges >= 3 && sharpCount < 2 && !(t.cornerSharp[v] > 0.0f);
}

inline uint32_t CornerIndexInFace(Topo const &t, uint32_t f, uint32_t v) {
    uint32_t s = t.faceStart[f];
    for (uint32_t k = 0; k < 4; ++k)
        if (t.faceVerts[s + k] == v) return k;
    return 0;
}

template <class T>
inline void BuildAccPatches(Topo const &t, std::vector<T> const &val, AccPatches<T> &out) {
    uint32_t nv = t.numVerts;
    uint32_t nf = uint32_t(t.faceCount.size());
    out.corner.assign(nv, T{});
    std::vector<uint8_t> smoothV(nv, 0);
    std::vector<float> valence(nv, 4.0f);
    for (uint32_t v = 0; v < nv; ++v) {
        uint32_t sc = 0, nb[2];
        bool smooth = VertexIsInteriorSmooth(t, v, sc, nb);
        smoothV[v] = smooth ? 1 : 0;
        uint32_t nEdges = t.vEdgeStart[v + 1] - t.vEdgeStart[v];
        if (smooth) {
            float n = float(nEdges);
            valence[v] = n;
            T se{}, sf{};
            for (uint32_t k = t.vEdgeStart[v]; k < t.vEdgeStart[v + 1]; ++k) se = se + val[OtherEnd(t, t.vEdges[k], v)];
            for (uint32_t k = t.vFaceStart[v]; k < t.vFaceStart[v + 1]; ++k) {
                uint32_t f = t.vFaces[k];
                uint32_t ci = CornerIndexInFace(t, f, v);
                sf = sf + val[t.faceVerts[t.faceStart[f] + (ci + 2) % 4]];
            }
            out.corner[v] = (val[v] * (n * n) + se * 4.0f + sf) * (1.0f / (n * (n + 5.0f)));
        } else if (sc == 2 && !(t.cornerSharp[v] > 0.0f) && (t.vFaceStart[v + 1] - t.vFaceStart[v]) > 1) {
            out.corner[v] = (val[nb[0]] + val[v] * 4.0f + val[nb[1]]) * (1.0f / 6.0f);  // crease B-spline limit
        } else {
            out.corner[v] = val[v];  // corner, boundary corner, or a fan that failed the interior test
        }
    }
    out.interior.assign(nf, std::array<T, 4>{});
    for (uint32_t f = 0; f < nf; ++f) {
        uint32_t s = t.faceStart[f];
        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t v = t.faceVerts[s + k];
            T a = val[t.faceVerts[s + (k + 1) % 4]];
            T d = val[t.faceVerts[s + (k + 2) % 4]];
            T b = val[t.faceVerts[s + (k + 3) % 4]];
            float n = smoothV[v] ? valence[v] : 4.0f;
            out.interior[f][k] = (val[v] * n + a * 2.0f + b * 2.0f + d) * (1.0f / (n + 5.0f));
        }
    }
    // Edge point near corner k of face f along its local edge (k -> k+1) (nearK = true) or near k+1.
    auto edgePoint = [&](uint32_t f, uint32_t k, bool nearK) -> T {
        uint32_t s = t.faceStart[f];
        uint32_t e = t.faceEdges[s + k];
        uint32_t vk = t.faceVerts[s + k], vk1 = t.faceVerts[s + (k + 1) % 4];
        uint32_t v = nearK ? vk : vk1, w = nearK ? vk1 : vk;
        if (t.edgeSharp[e] > 0.0f || t.edgeFaceCount[e] != 2) return (val[v] * 2.0f + val[w]) * (1.0f / 3.0f);
        uint32_t g = (t.edgeFace0[e] == f) ? t.edgeFace1[e] : t.edgeFace0[e];
        T own = out.interior[f][nearK ? k : (k + 1) % 4];
        T other = out.interior[g][CornerIndexInFace(t, g, v)];
        return (own + other) * 0.5f;
    };
    out.patch.assign(nf, std::array<T, 16>{});
    for (uint32_t f = 0; f < nf; ++f) {
        uint32_t s = t.faceStart[f];
        auto &b = out.patch[f];
        auto at = [&](int i, int j) -> T & { return b[size_t(i + 4 * j)]; };
        at(0, 0) = out.corner[t.faceVerts[s + 0]];
        at(3, 0) = out.corner[t.faceVerts[s + 1]];
        at(3, 3) = out.corner[t.faceVerts[s + 2]];
        at(0, 3) = out.corner[t.faceVerts[s + 3]];
        at(1, 1) = out.interior[f][0];
        at(2, 1) = out.interior[f][1];
        at(2, 2) = out.interior[f][2];
        at(1, 2) = out.interior[f][3];
        at(1, 0) = edgePoint(f, 0, true);   // edge 0: v0 -> v1 (bottom)
        at(2, 0) = edgePoint(f, 0, false);
        at(3, 1) = edgePoint(f, 1, true);   // edge 1: v1 -> v2 (right)
        at(3, 2) = edgePoint(f, 1, false);
        at(2, 3) = edgePoint(f, 2, true);   // edge 2: v2 -> v3 (top)
        at(1, 3) = edgePoint(f, 2, false);
        at(0, 2) = edgePoint(f, 3, true);   // edge 3: v3 -> v0 (left)
        at(0, 1) = edgePoint(f, 3, false);
    }
}

inline void Bernstein(float t, float b[4], float d[4]) {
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

template <class T>
inline T EvalPatch(std::array<T, 16> const &b, float u, float v, T *du = nullptr, T *dv = nullptr) {
    float bu[4], du_[4], bv[4], dv_[4];
    Bernstein(u, bu, du_);
    Bernstein(v, bv, dv_);
    T p{}, pu{}, pv{};
    for (int j = 0; j < 4; ++j)
        for (int i = 0; i < 4; ++i) {
            T const &c = b[size_t(i + 4 * j)];
            p = p + c * (bu[i] * bv[j]);
            pu = pu + c * (du_[i] * bv[j]);
            pv = pv + c * (bu[i] * dv_[j]);
        }
    if (du) *du = pu;
    if (dv) *dv = pv;
    return p;
}

template <class T>
inline T EvalCubic(std::array<T, 4> const &c, float t) {
    float b[4], d[4];
    Bernstein(t, b, d);
    return c[0] * b[0] + c[1] * b[1] + c[2] * b[2] + c[3] * b[3];
}

// The 4 Bezier points of local edge k of a patch, in face direction (corner k -> corner k+1).
template <class T>
inline std::array<T, 4> PatchEdge(std::array<T, 16> const &b, uint32_t k) {
    auto at = [&](int i, int j) { return b[size_t(i + 4 * j)]; };
    switch (k) {
    case 0: return {at(0, 0), at(1, 0), at(2, 0), at(3, 0)};
    case 1: return {at(3, 0), at(3, 1), at(3, 2), at(3, 3)};
    case 2: return {at(3, 3), at(2, 3), at(1, 3), at(0, 3)};
    default: return {at(0, 3), at(0, 2), at(0, 1), at(0, 0)};
    }
}

// Face-local (u, v) of the point at face-direction parameter t on local edge k.
inline void EdgeUV(uint32_t k, float t, float &u, float &v) {
    switch (k) {
    case 0: u = t; v = 0.0f; break;
    case 1: u = 1.0f; v = t; break;
    case 2: u = 1.0f - t; v = 1.0f; break;
    default: u = 0.0f; v = 1.0f - t; break;
    }
}

inline void CornerUV(uint32_t k, float &u, float &v) {
    u = (k == 1 || k == 2) ? 1.0f : 0.0f;
    v = (k >= 2) ? 1.0f : 0.0f;
}

// Screen-space length (px) of an edge from its Bezier control polygon, and whether it is fully off the frustum.
inline float EdgeScreenPx(std::array<Vec3, 4> const &c, DiceCamera const &cam, float marginNdc, bool &offscreen) {
    float len = Length(c[1] - c[0]) + Length(c[2] - c[1]) + Length(c[3] - c[2]);
    offscreen = false;
    if (cam.hasFrustum) {
        bool outL = true, outR = true, outB = true, outT = true, behind = true;
        float k = 1.0f + std::max(marginNdc, 0.0f);
        auto const &m = cam.worldToClip;
        for (auto const &p : c) {
            float x = m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3];
            float y = m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7];
            float w = m[12] * p.x + m[13] * p.y + m[14] * p.z + m[15];
            if (w > 0.0f) behind = false;
            if (!(x < -k * w)) outL = false;
            if (!(x > k * w)) outR = false;
            if (!(y < -k * w)) outB = false;
            if (!(y > k * w)) outT = false;
        }
        offscreen = behind || outL || outR || outB || outT;
    }
    if (cam.orthographic) return len * cam.pixelsPerUnit;
    float dist = std::numeric_limits<float>::max();
    for (auto const &p : c) dist = std::min(dist, Length(p - cam.eye));
    // the control polygon's nearest point can still be farther than the curve's: use the min with the chord midpoint
    dist = std::min(dist, Length((c[0] + c[3]) * 0.5f - cam.eye));
    return len / std::max(dist, std::max(cam.nearClip, 1e-6f)) * cam.pixelsPerRadian;
}

inline int SegmentsFor(float px, float target, DiceSettings const &s) {
    int lo = std::max(1, s.minEdgeSegments);
    int hi = std::max(lo, s.maxEdgeSegments);
    float n = std::ceil(px / std::max(target, 1e-6f));
    if (!std::isfinite(n)) return hi;
    return std::clamp(int(std::min(n, float(hi))), lo, hi);
}

struct QuadDensity {
    uint32_t e[4];   // per local side
    uint32_t nu, nv; // inner density (1, 1 when all sides are 1)
};

inline QuadDensity Density(uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3) {
    QuadDensity q{{e0, e1, e2, e3}, 1, 1};
    if (e0 == 1 && e1 == 1 && e2 == 1 && e3 == 1) return q;
    q.nu = std::max<uint32_t>(2, std::max(e0, e2));
    q.nv = std::max<uint32_t>(2, std::max(e1, e3));
    return q;
}

inline size_t QuadTriangles(QuadDensity const &q) {
    if (q.nu == 1 && q.nv == 1) return 2;
    size_t inner = 2 * size_t(q.nu - 2) * size_t(q.nv - 2);
    return inner + q.e[0] + q.e[2] + 2 * size_t(q.nu - 2) + q.e[1] + q.e[3] + 2 * size_t(q.nv - 2);
}

struct PairHash {
    size_t operator()(std::pair<uint64_t, uint64_t> const &k) const {
        uint64_t h = k.first * 0x9E3779B97F4A7C15ull;
        h ^= k.second + 0x632BE59BD9B4E019ull + (h << 6) + (h >> 2);
        return size_t(h ^ (h >> 31));
    }
};

constexpr uint64_t kKeyCorner = 1ull << 60;
constexpr uint64_t kKeyEdge = 2ull << 60;
inline uint64_t CornerKey(uint32_t v) { return kKeyCorner | uint64_t(v); }
inline uint64_t EdgePointKey(uint32_t e, uint32_t idx) { return kKeyEdge | (uint64_t(e) << 16) | uint64_t(idx); }

}  // namespace detail

namespace detail {

// Step 1's result: the all-quad refined cage (camera independent). DiceAdaptive dices it for a camera; BuildGpuCage
// packs it for the GPU dicer (engine subdiv_gpu.rs), which runs steps 2-4 there.
struct RefinedCage {
    Topo topo;
    std::vector<Vec3> pos;
    bool hasUv = false;
    Topo uvTopo;  // UV topology (same faces), when hasUv
    std::vector<Vec2> uvs;
    int levels = 0;
};

// Step 1: control topology, creases / corners, UV topology and the base Catmull-Clark levels. Returns false (with
// err) on malformed input; an empty mesh returns true with rc.topo holding no faces. With `ops` each level's weights
// are recorded too and the points refined through them (ApplyRefineOps of the same points gives the same cage).
inline bool RefineForDicing(ControlMesh const &in, DiceSettings const &settings, RefinedCage &rc,
                            std::string *err = nullptr, RefineOps *ops = nullptr) {
    rc = RefinedCage{};
    if (ops) *ops = RefineOps{};
    auto fail = [&](char const *msg) {
        if (err) *err = msg;
        return false;
    };
    uint32_t nPts = uint32_t(in.positions.size());
    // ---- control topology (faces with < 3 vertices or bad indices are skipped)
    Topo t0;
    t0.numVerts = nPts;
    Topo u0;  // UV topology (same faces)
    bool hasUv = !in.faceVaryingUV.empty();
    if (hasUv && in.faceVaryingUV.size() != in.faceVertexIndices.size()) return fail("faceVaryingUV size mismatch");
    std::vector<Vec2> uvVals;
    std::unordered_map<std::pair<uint64_t, uint64_t>, uint32_t, PairHash> uvWeld;
    {
        size_t off = 0;
        for (size_t f = 0; f < in.faceVertexCounts.size(); ++f) {
            int n = in.faceVertexCounts[f];
            if (n < 0 || off + size_t(n) > in.faceVertexIndices.size()) return fail("faceVertexCounts overrun");
            bool ok = n >= 3;
            for (int i = 0; ok && i < n; ++i) {
                int vi = in.faceVertexIndices[off + size_t(i)];
                if (vi < 0 || uint32_t(vi) >= nPts) ok = false;
            }
            if (ok) {
                t0.faceStart.push_back(uint32_t(t0.faceVerts.size()));
                t0.faceCount.push_back(uint32_t(n));
                t0.faceOrigin.push_back(uint32_t(f));
                if (hasUv) {
                    u0.faceStart.push_back(uint32_t(u0.faceVerts.size()));
                    u0.faceCount.push_back(uint32_t(n));
                    u0.faceOrigin.push_back(uint32_t(f));
                }
                for (int i = 0; i < n; ++i) {
                    uint32_t vi = uint32_t(in.faceVertexIndices[off + size_t(i)]);
                    t0.faceVerts.push_back(vi);
                    if (hasUv) {
                        Vec2 uv = in.faceVaryingUV[off + size_t(i)];
                        uint32_t bx, by;
                        static_assert(sizeof(float) == 4, "float32");
                        std::memcpy(&bx, &uv.x, 4);
                        std::memcpy(&by, &uv.y, 4);
                        auto key = std::make_pair(uint64_t(vi), (uint64_t(bx) << 32) | by);
                        auto it = uvWeld.find(key);
                        uint32_t id;
                        if (it == uvWeld.end()) {
                            id = uint32_t(uvVals.size());
                            uvWeld.emplace(key, id);
                            uvVals.push_back(uv);
                        } else {
                            id = it->second;
                        }
                        u0.faceVerts.push_back(id);
                    }
                }
            }
            off += size_t(n);
        }
    }
    if (t0.faceCount.empty()) return true;

    // ---- creases / corners
    SharpMap sharp0;
    float maxFiniteSharp = 0.0f;
    {
        size_t edgesTotal = 0;
        for (int l : in.creaseLengths) edgesTotal += (l > 1) ? size_t(l - 1) : 0;
        bool perEdge = in.creaseSharpnesses.size() == edgesTotal && edgesTotal != in.creaseLengths.size();
        size_t idx = 0, edgeIdx = 0;
        for (size_t c = 0; c < in.creaseLengths.size(); ++c) {
            int l = in.creaseLengths[c];
            for (int i = 0; i + 1 < l; ++i) {
                if (idx + size_t(i) + 1 >= in.creaseIndices.size()) break;
                int a = in.creaseIndices[idx + size_t(i)], b = in.creaseIndices[idx + size_t(i) + 1];
                size_t si = perEdge ? edgeIdx : c;
                float s = (si < in.creaseSharpnesses.size()) ? in.creaseSharpnesses[si] : 0.0f;
                ++edgeIdx;
                if (a < 0 || b < 0 || uint32_t(a) >= nPts || uint32_t(b) >= nPts || !(s > 0.0f)) continue;
                if (s >= kUsdInfiniteSharpness) s = kInfiniteSharpness;
                else maxFiniteSharp = std::max(maxFiniteSharp, s);
                sharp0[EdgeKey(uint32_t(a), uint32_t(b))] = s;
            }
            idx += (l > 0) ? size_t(l) : 0;
        }
        t0.cornerSharp.assign(nPts, 0.0f);
        for (size_t i = 0; i < in.cornerIndices.size(); ++i) {
            int v = in.cornerIndices[i];
            float s = (i < in.cornerSharpnesses.size()) ? in.cornerSharpnesses[i]
                      : (in.cornerSharpnesses.empty() ? 0.0f : in.cornerSharpnesses.back());
            if (v < 0 || uint32_t(v) >= nPts || !(s > 0.0f)) continue;
            if (s >= kUsdInfiniteSharpness) s = kInfiniteSharpness;
            else maxFiniteSharp = std::max(maxFiniteSharp, s);
            t0.cornerSharp[uint32_t(v)] = s;
        }
    }
    BuildTopo(t0, sharp0);
    if (hasUv) {
        u0.numVerts = uint32_t(uvVals.size());
        u0.cornerSharp.assign(u0.numVerts, 0.0f);
        BuildTopo(u0, SharpMap{});
    }

    // ---- base levels (each level multiplies faces: n-gon -> n quads, then x4)
    int levels = std::max(1, settings.baseLevels);
    levels = std::max(levels, int(std::ceil(maxFiniteSharp)));
    levels = std::clamp(levels, 1, std::max(1, settings.maxBaseLevels));
    size_t quads1 = t0.faceVerts.size();  // quads after level 1
    while (levels > 1 && quads1 * (size_t(1) << (2 * (levels - 1))) * 2 > settings.maxTriangles) --levels;

    Topo &topo = rc.topo;
    std::vector<Vec3> &pos = rc.pos;
    Topo &uvTopo = rc.uvTopo;
    std::vector<Vec2> &uvs = rc.uvs;
    topo = std::move(t0);
    pos = in.positions;
    SharpMap sharp = std::move(sharp0);
    uvTopo = std::move(u0);
    uvs = std::move(uvVals);
    if (ops) {
        ops->numControl = nPts;
        ops->levels.reserve(size_t(levels));
    }
    for (int l = 0; l < levels; ++l) {
        Topo c;
        std::vector<Vec3> cp;
        SharpMap cs;
        if (ops) {
            ops->levels.emplace_back();
            RecordLevel(topo, sharp, c, cs, ops->levels.back());
            if (!ApplyLevel(ops->levels.back(), pos, cp)) return fail("recorded level does not fit its points");
        } else {
            RefineLevel(topo, pos, sharp, c, cp, cs);
        }
        topo = std::move(c);
        pos = std::move(cp);
        sharp = std::move(cs);
        if (hasUv) {
            Topo cu;
            std::vector<Vec2> cuv;
            SharpMap none, noneOut;
            RefineLevel(uvTopo, uvs, none, cu, cuv, noneOut);
            uvTopo = std::move(cu);
            uvs = std::move(cuv);
        }
    }
    rc.hasUv = hasUv;
    rc.levels = levels;
    return true;
}

}  // namespace detail

// Main entry. Returns false (with err) on malformed input; an empty mesh returns true with nothing emitted.
inline bool DiceAdaptive(ControlMesh const &in, DiceCamera const &cam, DiceSettings const &settings, DicedMesh &out,
                         std::string *err = nullptr) {
    using namespace detail;
    out = DicedMesh{};
    RefinedCage rc;
    if (!RefineForDicing(in, settings, rc, err)) return false;
    if (rc.topo.faceCount.empty()) return true;
    Topo const &topo = rc.topo;
    std::vector<Vec3> const &pos = rc.pos;
    Topo const &uvTopo = rc.uvTopo;
    std::vector<Vec2> const &uvs = rc.uvs;
    bool const hasUv = rc.hasUv;
    int const levels = rc.levels;
    uint32_t nf = uint32_t(topo.faceCount.size());
    uint32_t ne = uint32_t(topo.edgeV0.size());
    out.stats.baseLevels = levels;
    out.stats.baseQuads = nf;

    // ---- patches
    AccPatches<Vec3> P;
    BuildAccPatches(topo, pos, P);
    AccPatches<Vec2> U;
    if (hasUv) BuildAccPatches(uvTopo, uvs, U);

    // ---- canonical edge curves + screen metric
    std::vector<std::array<Vec3, 4>> edgeCurve(ne);
    std::vector<uint8_t> edgeHave(ne, 0);
    for (uint32_t f = 0; f < nf; ++f) {
        uint32_t s = topo.faceStart[f];
        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t e = topo.faceEdges[s + k];
            if (edgeHave[e]) continue;
            auto c = PatchEdge(P.patch[f], k);
            if (topo.faceVerts[s + k] != topo.edgeV0[e]) std::reverse(c.begin(), c.end());
            edgeCurve[e] = c;
            edgeHave[e] = 1;
        }
    }
    std::vector<float> edgePx(ne, 0.0f);
    std::vector<uint8_t> edgeOff(ne, 0);
    for (uint32_t e = 0; e < ne; ++e) {
        bool off = false;
        edgePx[e] = EdgeScreenPx(edgeCurve[e], cam, settings.frustumMarginNdc, off);
        edgeOff[e] = off ? 1 : 0;
    }
    std::vector<uint32_t> edgeSeg(ne, 1);
    auto assign = [&](float scale) -> size_t {
        for (uint32_t e = 0; e < ne; ++e) {
            float target = (edgeOff[e] ? settings.offscreenEdgePx : settings.targetEdgePx) * scale;
            edgeSeg[e] = uint32_t(SegmentsFor(edgePx[e], target, settings));
        }
        size_t tris = 0;
        for (uint32_t f = 0; f < nf; ++f) {
            uint32_t s = topo.faceStart[f];
            tris += QuadTriangles(Density(edgeSeg[topo.faceEdges[s]], edgeSeg[topo.faceEdges[s + 1]],
                                          edgeSeg[topo.faceEdges[s + 2]], edgeSeg[topo.faceEdges[s + 3]]));
        }
        return tris;
    };
    float scale = 1.0f;
    size_t tris = assign(scale);
    if (tris > settings.maxTriangles) {
        out.stats.capped = true;
        float lo = 1.0f, hi = 2.0f;
        while (assign(hi) > settings.maxTriangles && hi < 1e7f) {
            lo = hi;
            hi *= 4.0f;
        }
        for (int it = 0; it < 24; ++it) {
            float mid = std::sqrt(lo * hi);
            if (assign(mid) > settings.maxTriangles) lo = mid;
            else hi = mid;
        }
        scale = hi;
        tris = assign(scale);
        if (tris > settings.maxTriangles) {
            out.stats.overBudget = true;
            std::fill(edgeSeg.begin(), edgeSeg.end(), 1u);
            tris = size_t(nf) * 2;
        }
    }
    out.stats.scale = scale;

    // ---- UV edge curves (canonical per UV edge)
    std::vector<std::array<Vec2, 4>> uvEdgeCurve;
    if (hasUv) {
        uint32_t une = uint32_t(uvTopo.edgeV0.size());
        uvEdgeCurve.resize(une);
        std::vector<uint8_t> have(une, 0);
        for (uint32_t f = 0; f < nf; ++f) {
            uint32_t s = uvTopo.faceStart[f];
            for (uint32_t k = 0; k < 4; ++k) {
                uint32_t e = uvTopo.faceEdges[s + k];
                if (have[e]) continue;
                auto c = PatchEdge(U.patch[f], k);
                if (uvTopo.faceVerts[s + k] != uvTopo.edgeV0[e]) std::reverse(c.begin(), c.end());
                uvEdgeCurve[e] = c;
                have[e] = 1;
            }
        }
    }

    // ---- geometric point ids (DicedMesh::geoOfVertex)
    std::vector<uint32_t> edgeGeoBase(ne, 0);
    uint32_t geoNext = topo.numVerts;
    for (uint32_t e = 0; e < ne; ++e) {
        edgeGeoBase[e] = geoNext;
        geoNext += edgeSeg[e] - 1;
    }

    // ---- emit
    out.indices.reserve(tris * 3);
    out.faceOfTri.reserve(tris);
    std::unordered_map<std::pair<uint64_t, uint64_t>, uint32_t, PairHash> shared;
    shared.reserve(size_t(topo.numVerts) + size_t(ne) * 2);
    auto newVertex = [&](Vec3 p, Vec2 uv, uint32_t geo, DicePlace at) -> uint32_t {
        uint32_t id = uint32_t(out.positions.size());
        out.positions.push_back(p);
        out.normals.push_back(Vec3{});
        if (hasUv) out.uvs.push_back(uv);
        out.geoOfVertex.push_back(geo);
        out.places.push_back(at);
        return id;
    };
    auto addNormal = [&](uint32_t id, uint32_t f, float u, float v) {
        float uu = std::clamp(u, 1e-3f, 1.0f - 1e-3f), vv = std::clamp(v, 1e-3f, 1.0f - 1e-3f);
        Vec3 du, dv;
        EvalPatch(P.patch[f], uu, vv, &du, &dv);
        Vec3 n = Cross(du, dv);
        float l = Length(n);
        if (l > 1e-30f && std::isfinite(l)) out.normals[id] = out.normals[id] + n * (1.0f / l);
    };
    auto tri = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t origin) {
        if (a == b || b == c || c == a) return;
        out.indices.push_back(a);
        out.indices.push_back(b);
        out.indices.push_back(c);
        out.faceOfTri.push_back(origin);
    };

    std::vector<uint32_t> grid;
    std::vector<uint32_t> outer[4], inner[4];
    for (uint32_t f = 0; f < nf; ++f) {
        uint32_t s = topo.faceStart[f];
        uint32_t us = hasUv ? uvTopo.faceStart[f] : 0;
        uint32_t origin = topo.faceOrigin[f];
        QuadDensity q = Density(edgeSeg[topo.faceEdges[s]], edgeSeg[topo.faceEdges[s + 1]],
                                edgeSeg[topo.faceEdges[s + 2]], edgeSeg[topo.faceEdges[s + 3]]);
        // corners
        uint32_t cornerId[4];
        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t v = topo.faceVerts[s + k];
            uint64_t uk = hasUv ? CornerKey(uvTopo.faceVerts[us + k]) : 0;
            auto key = std::make_pair(CornerKey(v), uk);
            auto it = shared.find(key);
            uint32_t id;
            float cu, cv;
            CornerUV(k, cu, cv);
            if (it == shared.end()) {
                Vec2 uv = hasUv ? U.corner[uvTopo.faceVerts[us + k]] : Vec2{};
                id = newVertex(P.corner[v], uv, v, {f, cu, cv});
                shared.emplace(key, id);
            } else {
                id = it->second;
            }
            addNormal(id, f, cu, cv);
            cornerId[k] = id;
        }
        // sides (face direction, corner k -> corner k+1)
        for (uint32_t k = 0; k < 4; ++k) {
            uint32_t e = topo.faceEdges[s + k];
            uint32_t m = q.e[k];
            bool fwd = topo.faceVerts[s + k] == topo.edgeV0[e];
            uint32_t ue = hasUv ? uvTopo.faceEdges[us + k] : 0;
            bool ufwd = hasUv ? (uvTopo.faceVerts[us + k] == uvTopo.edgeV0[ue]) : true;
            auto &o = outer[k];
            o.clear();
            o.push_back(cornerId[k]);
            for (uint32_t i = 1; i < m; ++i) {
                uint32_t ci = fwd ? i : m - i;
                uint32_t cui = ufwd ? i : m - i;
                auto key = std::make_pair(EdgePointKey(e, ci), hasUv ? EdgePointKey(ue, cui) : 0ull);
                auto it = shared.find(key);
                uint32_t id;
                float eu, ev;
                EdgeUV(k, float(i) / float(m), eu, ev);
                if (it == shared.end()) {
                    Vec3 p = EvalCubic(edgeCurve[e], float(ci) / float(m));
                    Vec2 uv = hasUv ? EvalCubic(uvEdgeCurve[ue], float(cui) / float(m)) : Vec2{};
                    id = newVertex(p, uv, edgeGeoBase[e] + ci - 1, {f, eu, ev});
                    shared.emplace(key, id);
                } else {
                    id = it->second;
                }
                addNormal(id, f, eu, ev);
                o.push_back(id);
            }
            o.push_back(cornerId[(k + 1) % 4]);
        }
        if (q.nu == 1 && q.nv == 1) {
            tri(cornerId[0], cornerId[1], cornerId[2], origin);
            tri(cornerId[0], cornerId[2], cornerId[3], origin);
            continue;
        }
        // inner grid (i in 1..nu-1, j in 1..nv-1)
        uint32_t gw = q.nu - 1, gh = q.nv - 1;
        grid.assign(size_t(gw) * gh, 0u);
        for (uint32_t j = 1; j < q.nv; ++j)
            for (uint32_t i = 1; i < q.nu; ++i) {
                float u = float(i) / float(q.nu), v = float(j) / float(q.nv);
                Vec3 p = EvalPatch(P.patch[f], u, v);
                Vec2 uv = hasUv ? EvalPatch(U.patch[f], u, v) : Vec2{};
                uint32_t id = newVertex(p, uv, geoNext++, {f, u, v});
                addNormal(id, f, u, v);
                grid[size_t(i - 1) + size_t(j - 1) * gw] = id;
            }
        auto G = [&](uint32_t i, uint32_t j) { return grid[size_t(i - 1) + size_t(j - 1) * gw]; };
        for (uint32_t j = 1; j + 1 < q.nv; ++j)
            for (uint32_t i = 1; i + 1 < q.nu; ++i) {
                tri(G(i, j), G(i + 1, j), G(i + 1, j + 1), origin);
                tri(G(i, j), G(i + 1, j + 1), G(i, j + 1), origin);
            }
        // inner ring sides, same direction as the outer sides
        for (auto &r : inner) r.clear();
        for (uint32_t i = 1; i < q.nu; ++i) inner[0].push_back(G(i, 1));
        for (uint32_t j = 1; j < q.nv; ++j) inner[1].push_back(G(q.nu - 1, j));
        for (uint32_t i = q.nu - 1; i >= 1; --i) inner[2].push_back(G(i, q.nv - 1));
        for (uint32_t j = q.nv - 1; j >= 1; --j) inner[3].push_back(G(1, j));
        // zipper strips
        for (uint32_t k = 0; k < 4; ++k) {
            auto const &o = outer[k];
            auto const &ir = inner[k];
            uint32_t m = uint32_t(o.size()) - 1;   // outer segments
            uint32_t n = uint32_t(ir.size()) - 1;  // inner segments (0 = a single point)
            uint32_t i = 0, j = 0;
            while (i < m || j < n) {
                bool advOuter;
                if (j >= n) advOuter = true;
                else if (i >= m) advOuter = false;
                else advOuter = uint64_t(2 * i + 1) * n <= uint64_t(2 * j + 1) * m;
                if (advOuter) {
                    tri(o[i], o[i + 1], ir[j], origin);
                    ++i;
                } else {
                    tri(o[i], ir[j + 1], ir[j], origin);
                    ++j;
                }
            }
        }
    }
    for (auto &n : out.normals) n = NormalizeOr(n, Vec3{0.0f, 0.0f, 1.0f});
    out.geoCount = geoNext;
    out.stats.triangles = out.faceOfTri.size();
    out.stats.vertices = out.positions.size();
    return true;
}

// ---- GPU dicing (Luna rank 15): step 1 here, steps 2-4 on the GPU (engine shaders/subdiv_dice.slang) ----
//
// The refined cage packed as one u32 blob + one f32 blob, uploaded once per refined topology (engine
// rt_subdiv_gpu_set_cage); only the camera steps rerun per dicing. Sections (GpuCage::offsets index, each an array
// of u32 in `words`; the same numbering as subdiv_dice.slang S_*):
//   geometry set  0 faceVerts[4F]  1 faceEdges[4F]  2 edgeV0[E]  3 edgeV1[E]  4 edgeFace0[E]  5 edgeFace1[E]
//                 6 edgeFlags[E] (bit 0: sharp for the patch build: edgeSharp > 0 or not 2 faces)
//                 7 vEdgeStart[V+1]  8 vEdges  9 vFaceStart[V+1]  10 vFaces  11 vFlags[V] (bit 0: corner sharpness)
//   UV set        12..23, the same twelve arrays for the UV topology (empty without UVs)
//   24 faceOrigin[F]
//   output-vertex sharing (DiceAdaptive's shared map, made once instead of per dicing):
//   25 cornerSlot[4F]: the corner vertex of face f corner k; one slot per distinct (vertex, UV vertex)
//   26 slotVertex[C]  27 slotUvVertex[C]  28 slotIncStart[C+1]  29 slotInc (f * 4 + k, ascending f: the normal sum
//      runs in DiceAdaptive's order)
//   30 edgeSlot[4F]: the side points of face f side k; one slot per distinct (edge, UV edge, UV direction flip)
//   31 edgeSlotEdge[S]  32 edgeSlotUvEdge[S]  33 edgeSlotFlip[S] (1: the UV edge runs against the edge)
//   34 edgeSlotIncStart[S+1]  35 edgeSlotInc (f * 4 + k, ascending f)
// `values`: refined positions (xyz per vertex), then refined UVs (xy per UV vertex) from uvValueOffset.
struct GpuCage {
    static constexpr int kSections = 36;
    uint32_t numVerts = 0, numFaces = 0, numEdges = 0;
    uint32_t numUvVerts = 0, numUvEdges = 0;
    uint32_t numCornerSlots = 0, numEdgeSlots = 0;
    bool hasUv = false;
    int baseLevels = 0;
    std::array<uint32_t, kSections> offsets{};
    std::vector<uint32_t> words;
    std::vector<float> values;
    uint32_t uvValueOffset = 0;
};

namespace detail {

inline void PutTopoSections(GpuCage &g, int first, Topo const &t) {
    auto put = [&](int sec, std::vector<uint32_t> const &v) {
        g.offsets[size_t(sec)] = uint32_t(g.words.size());
        g.words.insert(g.words.end(), v.begin(), v.end());
    };
    size_t ne = t.edgeV0.size();
    std::vector<uint32_t> edgeFlags(ne, 0u), vFlags(t.numVerts, 0u);
    for (size_t e = 0; e < ne; ++e) edgeFlags[e] = (t.edgeSharp[e] > 0.0f || t.edgeFaceCount[e] != 2) ? 1u : 0u;
    for (uint32_t v = 0; v < t.numVerts; ++v)
        vFlags[v] = (v < t.cornerSharp.size() && t.cornerSharp[v] > 0.0f) ? 1u : 0u;
    put(first + 0, t.faceVerts);
    put(first + 1, t.faceEdges);
    put(first + 2, t.edgeV0);
    put(first + 3, t.edgeV1);
    put(first + 4, t.edgeFace0);
    put(first + 5, t.edgeFace1);
    put(first + 6, edgeFlags);
    put(first + 7, t.vEdgeStart);
    put(first + 8, t.vEdges);
    put(first + 9, t.vFaceStart);
    put(first + 10, t.vFaces);
    put(first + 11, vFlags);
}

// CSR of (f * 4 + k) incidences per slot, in ascending face order (`slotOf` is per face side / corner).
inline void SlotIncidence(std::vector<uint32_t> const &slotOf, uint32_t numSlots, std::vector<uint32_t> &start,
                          std::vector<uint32_t> &inc) {
    start.assign(size_t(numSlots) + 1, 0u);
    for (uint32_t s : slotOf) ++start[size_t(s) + 1];
    for (uint32_t i = 0; i < numSlots; ++i) start[i + 1] += start[i];
    inc.assign(slotOf.size(), 0u);
    std::vector<uint32_t> fill(start.begin(), start.end() - 1);
    for (size_t i = 0; i < slotOf.size(); ++i) inc[fill[slotOf[i]]++] = uint32_t(i);
}

}  // namespace detail

// Step 1 (DiceAdaptive's own RefineForDicing, so both paths dice the same cage) packed for the GPU dicer. Only
// `settings`' base-level fields and maxTriangles matter here (they choose the levels). Returns false (with err) on
// malformed input; an empty mesh returns true with numFaces = 0. `ops` (optional): the levels' weights, for
// RefreshGpuCagePositions of later points.
inline bool BuildGpuCage(ControlMesh const &in, DiceSettings const &settings, GpuCage &out,
                         std::string *err = nullptr, RefineOps *ops = nullptr) {
    using namespace detail;
    out = GpuCage{};
    RefinedCage rc;
    if (!RefineForDicing(in, settings, rc, err, ops)) return false;
    Topo const &t = rc.topo;
    uint32_t nf = uint32_t(t.faceCount.size());
    if (nf == 0) return true;
    for (uint32_t f = 0; f < nf; ++f)
        if (t.faceCount[f] != 4 || t.faceStart[f] != 4 * f) {
            if (err) *err = "refined cage is not all quads";
            return false;
        }
    bool const hasUv = rc.hasUv;
    Topo const &ut = rc.uvTopo;
    out.numVerts = t.numVerts;
    out.numFaces = nf;
    out.numEdges = uint32_t(t.edgeV0.size());
    out.hasUv = hasUv;
    out.baseLevels = rc.levels;
    out.numUvVerts = hasUv ? ut.numVerts : 0u;
    out.numUvEdges = hasUv ? uint32_t(ut.edgeV0.size()) : 0u;
    PutTopoSections(out, 0, t);
    if (hasUv) {
        PutTopoSections(out, 12, ut);
    } else {
        for (int sec = 12; sec < 24; ++sec) out.offsets[size_t(sec)] = uint32_t(out.words.size());
    }
    auto put = [&](int sec, std::vector<uint32_t> const &v) {
        out.offsets[size_t(sec)] = uint32_t(out.words.size());
        out.words.insert(out.words.end(), v.begin(), v.end());
    };
    put(24, t.faceOrigin);

    // corner slots: DiceAdaptive's (CornerKey(v), CornerKey(uv vertex)) keys
    std::vector<uint32_t> cornerSlot(size_t(nf) * 4, 0u), slotV, slotUv;
    {
        std::unordered_map<uint64_t, uint32_t> ids;
        ids.reserve(size_t(t.numVerts) * 2);
        for (uint32_t i = 0; i < nf * 4; ++i) {
            uint32_t v = t.faceVerts[i];
            uint32_t uvv = hasUv ? ut.faceVerts[i] : 0u;
            uint64_t key = (uint64_t(v) << 32) | uvv;
            auto it = ids.find(key);
            uint32_t id;
            if (it == ids.end()) {
                id = uint32_t(slotV.size());
                ids.emplace(key, id);
                slotV.push_back(v);
                slotUv.push_back(uvv);
            } else {
                id = it->second;
            }
            cornerSlot[i] = id;
        }
    }
    // edge slots: (edge, UV edge, flip); the side point with canonical index ci has UV index flip ? m - ci : ci
    std::vector<uint32_t> edgeSlot(size_t(nf) * 4, 0u), esEdge, esUvEdge, esFlip;
    {
        std::unordered_map<std::pair<uint64_t, uint64_t>, uint32_t, PairHash> ids;
        ids.reserve(t.edgeV0.size() * 2);
        for (uint32_t i = 0; i < nf * 4; ++i) {
            uint32_t e = t.faceEdges[i];
            bool fwd = t.faceVerts[i] == t.edgeV0[e];
            uint32_t ue = hasUv ? ut.faceEdges[i] : 0u;
            bool ufwd = hasUv ? (ut.faceVerts[i] == ut.edgeV0[ue]) : fwd;
            uint32_t flip = (fwd != ufwd) ? 1u : 0u;
            auto key = std::make_pair(uint64_t(e), (uint64_t(ue) << 1) | flip);
            auto it = ids.find(key);
            uint32_t id;
            if (it == ids.end()) {
                id = uint32_t(esEdge.size());
                ids.emplace(key, id);
                esEdge.push_back(e);
                esUvEdge.push_back(ue);
                esFlip.push_back(flip);
            } else {
                id = it->second;
            }
            edgeSlot[i] = id;
        }
    }
    out.numCornerSlots = uint32_t(slotV.size());
    out.numEdgeSlots = uint32_t(esEdge.size());
    std::vector<uint32_t> start, inc;
    put(25, cornerSlot);
    put(26, slotV);
    put(27, slotUv);
    SlotIncidence(cornerSlot, out.numCornerSlots, start, inc);
    put(28, start);
    put(29, inc);
    put(30, edgeSlot);
    put(31, esEdge);
    put(32, esUvEdge);
    put(33, esFlip);
    SlotIncidence(edgeSlot, out.numEdgeSlots, start, inc);
    put(34, start);
    put(35, inc);

    out.values.reserve(size_t(t.numVerts) * 3 + (hasUv ? rc.uvs.size() * 2 : 0));
    for (Vec3 const &p : rc.pos) {
        out.values.push_back(p.x);
        out.values.push_back(p.y);
        out.values.push_back(p.z);
    }
    out.uvValueOffset = uint32_t(out.values.size());
    if (hasUv)
        for (Vec2 const &uv : rc.uvs) {
            out.values.push_back(uv.x);
            out.values.push_back(uv.y);
        }
    return true;
}

// Luna rank 15: the `values` of the cage `cage` was built as (BuildGpuCage with `ops`) for new points `control` of
// the same topology: positions through the recorded levels, the UVs as they are. False = the points don't fit.
inline bool RefreshGpuCagePositions(GpuCage const &cage, RefineOps const &ops, std::vector<Vec3> const &control,
                                    std::vector<float> &values) {
    std::vector<Vec3> pos;
    if (!detail::ApplyRefineOps(ops, control, pos) || pos.size() != cage.numVerts ||
        cage.values.size() < size_t(cage.numVerts) * 3)
        return false;
    values = cage.values;
    for (size_t i = 0; i < pos.size(); ++i) {
        values[3 * i + 0] = pos[i].x;
        values[3 * i + 1] = pos[i].y;
        values[3 * i + 2] = pos[i].z;
    }
    return true;
}

}  // namespace rostrum_subdiv
