#include "curve_segments.h"
#include "instancer.h"
#include "mesh_parts.h"
#include "mesh_weld.h"
#include "prims.h"
#include "subdiv_adaptive.h"

#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/imaging/hd/basisCurvesTopology.h>
#include <pxr/imaging/hd/dataSourceTypeDefs.h>
#include <pxr/imaging/hd/meshTopology.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/pxOsd/subdivTags.h>
#include <pxr/imaging/pxOsd/tokens.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cfloat>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>

PXR_NAMESPACE_OPEN_SCOPE

using namespace rt_weld;
using namespace rt_curves;

namespace {

// The secondary UV sets Rostrum reads, in order (USD `st1`, glTF-style `uv1`, Blender's second UV map).
char const *const kSecondaryUvNames[] = {"st1", "uv1", "UVMap.001", "st_1"};

bool IsSecondaryUvName(TfToken const &name)
{
    for (char const *n : kSecondaryUvNames)
        if (name == n) return true;
    return false;
}

// The primvar called `name`; with `texcoord`, when none is, the first texture-coordinate primvar that is not a
// secondary UV set (so `st1` never stands in for `st`).
Primvar FindPrimvar(HdSceneDelegate *sd, SdfPath const &id, TfToken const &name, bool texcoord = false)
{
    for (int i = 0; i < HdInterpolationCount; ++i) {
        auto interp = HdInterpolation(i);
        for (HdPrimvarDescriptor const &d : sd->GetPrimvarDescriptors(id, interp))
            if (d.name == name) return {sd->Get(id, d.name), interp};
    }
    if (!texcoord) return {};
    for (int i = 0; i < HdInterpolationCount; ++i) {
        auto interp = HdInterpolation(i);
        for (HdPrimvarDescriptor const &d : sd->GetPrimvarDescriptors(id, interp))
            if (d.role == HdPrimvarRoleTokens->textureCoordinate && !IsSecondaryUvName(d.name))
                return {sd->Get(id, d.name), interp};
    }
    return {};
}

Primvar FindSecondaryUv(HdSceneDelegate *sd, SdfPath const &id)
{
    for (char const *n : kSecondaryUvNames) {
        Primvar pv = FindPrimvar(sd, id, TfToken(n));
        if (pv.value.IsHolding<VtVec2fArray>() && !pv.value.UncheckedGet<VtVec2fArray>().empty()) return pv;
    }
    return {};
}

// Hydra interpolation -> element: Constant 0, Uniform the face, FaceVarying the face-vertex (corner), Vertex /
// Varying the point.
template <class T>
bool FetchArray(VtArray<T> const &a, HdInterpolation interp, int face, int vertex, int corner, T *out)
{
    size_t i = interp == HdInterpolationConstant   ? 0
             : interp == HdInterpolationUniform    ? size_t(face)
             : interp == HdInterpolationFaceVarying ? size_t(corner)
                                                   : size_t(vertex);
    if (i >= a.size()) return false;
    *out = a[i];
    return true;
}

template <class T> bool Fetch(Primvar const &pv, int face, int vertex, int corner, T *out)
{
    return pv.value.IsHolding<VtArray<T>>() &&
           FetchArray(pv.value.UncheckedGet<VtArray<T>>(), pv.interp, face, vertex, corner, out);
}

template <class T> T Constant(HdSceneDelegate *sd, SdfPath const &id, char const *name, T fallback)
{
    VtValue v = FindPrimvar(sd, id, TfToken(name)).value;
    if (v.IsHolding<T>()) return v.UncheckedGet<T>();
    if (v.IsHolding<VtArray<T>>() && !v.UncheckedGet<VtArray<T>>().empty())
        return v.UncheckedGet<VtArray<T>>()[0];
    return fallback;
}

// A primvar that holds more than one value and is not Constant: it varies over the mesh.
template <class T> bool Varies(Primvar const &pv)
{
    return pv.interp != HdInterpolationConstant && pv.value.IsHolding<VtArray<T>>() &&
           pv.value.UncheckedGet<VtArray<T>>().size() > 1;
}

bool IsBuiltinPrimvarName(TfToken const &name)
{
    std::string const &s = name.GetString();
    if (s.rfind("rostrum:volume", 0) == 0) return true;
    // the bones' weights the core keeps on a bent mesh (skin.cpp: several a point, for the Weights brush and the
    // skeleton's export): no material reads them
    if (s.rfind("rostrum:weight", 0) == 0 || s.rfind("rostrum:skel:", 0) == 0) return true;
    static char const *const kSkip[] = {
        "points", "normals", "st", "uv", "UVMap", "st1", "uv1", "UVMap.001", "st_1",
        "displayColor", "displayOpacity", "widths", "velocities", "accelerations",
        "rostrumMaskShade", "rostrum:authoredPoint", "rostrumLightSet", "rostrumShadowBlocker",
        "rostrumRayVisibility", "rostrumMatte", "rostrumShadowCatcher", "rostrum:dqsBlend", rostrum_clay::kPrimvar,
    };
    for (char const *k : kSkip)
        if (s == k) return true;
    return false;
}

// `take(RawCustomPrimvar)` for each of the prim's own primvars, one read at a time
template <class Take>
void EachCustomPrimvar(HdSceneDelegate *sd, SdfPath const &id, Take const &take)
{
    for (int i = 0; i < HdInterpolationCount; ++i) {
        auto interp = HdInterpolation(i);
        if (interp == HdInterpolationInstance) continue;
        for (HdPrimvarDescriptor const &pd : sd->GetPrimvarDescriptors(id, interp)) {
            if (IsBuiltinPrimvarName(pd.name)) continue;
            VtValue val = sd->Get(id, pd.name);
            uint32_t comps = 1;
            std::vector<float> raw;
            if (!ReadPrimvarAsFloat4(val, comps, raw)) continue;
            take(RawCustomPrimvar{pd.name.GetString(), interp, comps, std::move(raw)});
        }
    }
}

void CollectCustomPrimvars(HdSceneDelegate *sd, SdfPath const &id, std::vector<RawCustomPrimvar> &out)
{
    out.clear();
    EachCustomPrimvar(sd, id, [&](RawCustomPrimvar &&rp) { out.push_back(std::move(rp)); });
}

static std::atomic<uint32_t> gMeshCounter{1};

// Luna M5 Slice E: the prim's transform at shutter open / close = the delegate's first / last transform sample over
// its sampling interval (the camera shutter); hasMotion only when they span time and differ.
static void SampleShutterXforms(HdSceneDelegate *sd, SdfPath const &id, RtMeshData &d)
{
    constexpr size_t kMax = 16;
    float times[kMax];
    GfMatrix4d vals[kMax];
    size_t n = std::min(sd->SampleTransform(id, kMax, times, vals), kMax);
    d.hasMotion = false;
    if (n >= 2 && times[n - 1] > times[0] && vals[0] != vals[n - 1]) {
        d.xformT0 = vals[0];
        d.xformT1 = vals[n - 1];
        d.hasMotion = true;
    }
}

// LUNA-NEXT rank 6: the prim's points at the first and last of their samples over the shutter (deformation blur),
// when those span time and differ; else none.
static void SampleShutterPoints(HdSceneDelegate *sd, SdfPath const &id, RtMeshData &d)
{
    constexpr size_t kMax = 16;
    float times[kMax];
    VtValue vals[kMax];
    size_t n = std::min(sd->SamplePrimvar(id, HdTokens->points, kMax, times, vals), kMax);
    d.pointsT0.clear();
    d.pointsT1.clear();
    if (n < 2 || !(times[n - 1] > times[0])) return;
    if (!vals[0].IsHolding<VtVec3fArray>() || !vals[n - 1].IsHolding<VtVec3fArray>()) return;
    VtVec3fArray const &a = vals[0].UncheckedGet<VtVec3fArray>();
    VtVec3fArray const &b = vals[n - 1].UncheckedGet<VtVec3fArray>();
    if (a.empty() || a.size() != b.size() || a == b) return;
    d.pointsT0.assign(a.begin(), a.end());
    d.pointsT1.assign(b.begin(), b.end());
}

// The clay a prim stands for (`primvars:rostrumClay`), null for any other mesh.
std::shared_ptr<rostrum_clay::Surface> ClayOf(HdSceneDelegate *sd, SdfPath const &id)
{
    VtValue const v = FindPrimvar(sd, id, TfToken(rostrum_clay::kPrimvar)).value;
    if (!v.IsHolding<VtUInt64Array>() || v.UncheckedGet<VtUInt64Array>().size() != 2) return nullptr;
    VtValue const at = sd->GetRenderIndex().GetRenderDelegate()->GetRenderSetting(TfToken(rostrum_clay::kSetting));
    if (!at.IsHolding<uint64_t>()) return nullptr;
    auto const *clays = reinterpret_cast<rostrum_clay::Surfaces const *>(uintptr_t(at.UncheckedGet<uint64_t>()));
    return clays ? clays->Find(v.UncheckedGet<VtUInt64Array>().cdata()[0]) : nullptr;
}

std::vector<GfVec3f> ComputeSmoothNormals(GfVec3f const *pts, size_t np, VtIntArray const &counts,
                                          VtIntArray const &idx, bool flip)
{
    std::vector<GfVec3f> smooth(np, GfVec3f(0));
    size_t const idxCount = idx.size();
    for (size_t f = 0, k = 0; f < counts.size(); k += size_t(std::max(counts[f], 0)), ++f) {
        if (k + size_t(std::max(counts[f], 0)) > idxCount) break;
        for (int j = 1; j + 1 < counts[f]; ++j) {
            int a = idx[k], b = idx[k + j], c = idx[k + j + 1];
            if (a < 0 || b < 0 || c < 0 || size_t(a) >= np || size_t(b) >= np || size_t(c) >= np) continue;
            GfVec3f n = GfCross(pts[b] - pts[a], pts[c] - pts[a]) * (flip ? -1.f : 1.f);
            smooth[a] += n;
            smooth[b] += n;
            smooth[c] += n;
        }
    }
    for (GfVec3f &n : smooth) {
        if (n.GetLength() > 1e-8f) n.Normalize();
        else n = GfVec3f(0, 1, 0);
    }
    return smooth;
}

void PopulateShutterNormals(HdSceneDelegate *sd, SdfPath const &id, RtMeshData &d, Primvar const &normals,
                            VtIntArray const &counts, VtIntArray const &idx, bool flip, size_t pointCount,
                            Corners const &corners, std::vector<uint32_t> const &kept)
{
    if (d.pointsT0.empty() || d.pointsT0.size() != pointCount || d.pointsT1.size() != pointCount) return;
    size_t const nv = d.vertices.size();
    if (kept.size() != nv || nv == 0) return;
    float const orientSign = d.normalsFlipped ? -1.0f : 1.0f;
    auto normWithSign = [&](GfVec3f n) -> GfVec3f {
        if (n.GetLength() > 1e-12f) n.Normalize();
        else n = GfVec3f(0, 1, 0);
        return n * orientSign;
    };
    if (normals.value.IsEmpty()) {
        std::vector<GfVec3f> s0 = ComputeSmoothNormals(d.pointsT0.data(), pointCount, counts, idx, flip);
        std::vector<GfVec3f> s1 = ComputeSmoothNormals(d.pointsT1.data(), pointCount, counts, idx, flip);
        d.normalsT0.reserve(nv);
        d.normalsT1.reserve(nv);
        for (size_t i = 0; i < nv; ++i) {
            uint32_t const p = corners.Point(kept[i]);
            if (p >= pointCount) {
                d.normalsT0.clear();
                d.normalsT1.clear();
                return;
            }
            d.normalsT0.push_back(s0[p] * orientSign);
            d.normalsT1.push_back(s1[p] * orientSign);
        }
        return;
    }
    constexpr size_t kMax = 16;
    float times[kMax];
    VtValue vals[kMax];
    size_t n = std::min(sd->SamplePrimvar(id, HdTokens->normals, kMax, times, vals), kMax);
    if (n < 2 || !(times[n - 1] > times[0])) return;
    if (!vals[0].IsHolding<VtVec3fArray>() || !vals[n - 1].IsHolding<VtVec3fArray>()) return;
    VtVec3fArray const &na = vals[0].UncheckedGet<VtVec3fArray>();
    VtVec3fArray const &nb = vals[n - 1].UncheckedGet<VtVec3fArray>();
    if (na.empty() || na.size() != nb.size()) return;
    d.normalsT0.reserve(nv);
    d.normalsT1.reserve(nv);
    for (size_t i = 0; i < nv; ++i) {
        int const face = int(corners.Face(kept[i])), point = int(corners.Point(kept[i])), corner = int(corners.at[kept[i]]);
        GfVec3f n0, n1;
        if (!FetchArray(na, normals.interp, face, point, corner, &n0) ||
            !FetchArray(nb, normals.interp, face, point, corner, &n1)) {
            d.normalsT0.clear();
            d.normalsT1.clear();
            return;
        }
        d.normalsT0.push_back(normWithSign(n0));
        d.normalsT1.push_back(normWithSign(n1));
    }
}

// Whether `m`'s held vertices can take these points and normals (one of each a point) as they are: the corners its weld
// joined still lie together and still share a normal. A hard edge that was flat at rest opens as the mesh bends: that
// mesh is made whole again.
bool CanMovePoints(RtMeshData const &m, VtVec3fArray const &points, VtVec3fArray const &normals)
{
    size_t const np = points.size();
    if (!m.normalByPoint || m.vertices.empty() || m.pointCount != np || normals.size() != np || m.IsCurves() ||
        m.vertexPoint.size() != m.vertices.size() || !m.vertexVelocities.empty() || !m.pointsT0.empty())
        return false;
    for (uint32_t p : m.vertexPoint)
        if (p >= np) return false;
    if (m.indexPoint.empty()) return true;
    if (m.indexPoint.size() != m.indices.size()) return false;
    GfVec3f const *const P = points.cdata();
    GfVec3f const *const N = normals.cdata();
    for (size_t i = 0; i < m.indices.size(); ++i) {
        uint32_t const p = m.indexPoint[i], q = m.vertexPoint[m.indices[i]];
        if (p == q) continue;
        if (p >= np || P[p] != P[q]) return false;
        float const nn = N[p].GetLengthSq() * N[q].GetLengthSq(), d = GfDot(N[p], N[q]);
        if (d < 0.0f || d * d < 0.99999f * nn) return false;  // 0.18 degrees
    }
    return true;
}

// The next frame of a bent or animated mesh (CanMovePoints): the held vertices take the points, normals and tangents of
// it; the triangles, weld, UVs and other values stay, and renderPass patches the vertices and refits the BLAS
// (rt_update_mesh_verts) instead of building the mesh again. Standard: a game engine's skinned mesh.
void MovePoints(RtMeshData &m, VtVec3fArray const &points, VtVec3fArray const &normals)
{
    GfVec3f const *const P = points.cdata();
    GfVec3f const *const N = normals.cdata();
    float const sign = m.normalsFlipped ? -1.0f : 1.0f;
    size_t const nv = m.vertices.size();
    std::vector<GfVec3f> normal(nv), sum(nv, GfVec3f(0.0f));
    for (size_t i = 0; i < nv; ++i) {
        uint32_t const p = m.vertexPoint[i];
        GfVec3f const n = N[p] * sign;
        float const len = n.GetLength();
        normal[i] = len > 1e-12f ? n / len : GfVec3f(0, 1, 0);
        for (int k = 0; k < 3; ++k) m.vertices[i].pos[k] = P[p][k];
    }
    for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
        GfVec3f p[3], n[3], share[3];
        GfVec2f uv[3];
        for (int c = 0; c < 3; ++c) {
            uint32_t const at = m.indices[t + c];
            RtGpuVertex const &v = m.vertices[at];
            p[c] = GfVec3f(v.pos[0], v.pos[1], v.pos[2]);
            n[c] = normal[at];
            uv[c] = GfVec2f(v.uv0[0], v.uv0[1]);
        }
        TriangleTangents(p, n, uv, share);
        for (int c = 0; c < 3; ++c) sum[m.indices[t + c]] += share[c];
    }
    for (size_t i = 0; i < nv; ++i) SetFrame(m.vertices[i], normal[i], sum[i]);
    if (m.subdivCage.points.size() == points.size()) m.subdivCage.points.assign(points.cbegin(), points.cend());
    m.normalsT0.clear();
    m.normalsT1.clear();
    m.keep = true;
    if (m.rowsBase == 0) m.rowsBase = m.geomVersion;  // renderPass's patch list starts at the version it holds
    m.rowsAll = true;
    std::vector<uint32_t>().swap(m.rowsDirty);
    m.geomVersion = ++gMeshCounter;
}

// A light / shadow linking set index (1..63, core/src/cycles_lights.cpp) -> its 64-bit mask; 0 (Cycles' "not
// linked"), negative or > 63 = ~0 (matches every light).
uint64_t LinkSetMask(int set)
{
    return set >= 1 && set <= 63 ? (1ULL << set) : ~0ULL;
}

// Rostrum ray visibility & matte flags (rostrumRayVisibility, rostrumMatte: 1 = holdout, 2 = shadow catcher) ->
// the 8-bit TLAS instance mask. No rostrumRayVisibility = every ray. Also the M3 §4 linking sets (rostrumLightSet,
// rostrumShadowBlocker) -> RtMeshData::lightMask / shadowLightMask; absent = ~0 (every light).
void ReadRayFlags(HdSceneDelegate *sd, SdfPath const &id, RtMeshData &d, bool readMatte)
{
    static TfToken const kRayVisibility("rostrumRayVisibility");
    static TfToken const kLightSet("rostrumLightSet");
    static TfToken const kShadowBlocker("rostrumShadowBlocker");
    int rays = 0x3F;
    bool holdout = false;
    d.lightMask = ~0ULL;
    d.shadowLightMask = ~0ULL;
    if (auto si = sd->GetRenderIndex().GetTerminalSceneIndex()) {
        HdSceneIndexPrim prim = si->GetPrim(id);
        if (prim.dataSource) {
            if (auto ds = HdIntDataSource::Cast(prim.dataSource->Get(kRayVisibility)))
                rays = ds->GetTypedValue(0.0f);
            if (auto ds = HdIntDataSource::Cast(prim.dataSource->Get(kLightSet)))
                d.lightMask = LinkSetMask(ds->GetTypedValue(0.0f));
            if (auto ds = HdIntDataSource::Cast(prim.dataSource->Get(kShadowBlocker)))
                d.shadowLightMask = LinkSetMask(ds->GetTypedValue(0.0f));
            if (readMatte) {
                if (auto mds = HdIntDataSource::Cast(prim.dataSource->Get(TfToken("rostrumMatte")))) {
                    int matte = mds->GetTypedValue(0.0f);
                    if (matte == 2) d.isShadowCatcher = true;
                    else if (matte == 1) holdout = true;
                }
            }
        }
    }
    d.isHoldout = holdout;
    d.rayMask = RtRayMaskFromAuthored(rays, holdout);
}

// A Luna mesh's geometry (what a Sync with clean geometry keeps), moved from `from` into `to`; the rest (transform,
// visibility, flags, material) is the prim's own.
void MoveGeom(RtMeshData &from, RtMeshData &to)
{
    to.vertices = std::move(from.vertices);
    to.indices = std::move(from.indices);
    to.clay = std::move(from.clay);
    to.gone = from.gone;
    to.goneVertices = from.goneVertices;
    std::copy(std::begin(from.goneBox), std::end(from.goneBox), std::begin(to.goneBox));
    to.goneNumber = from.goneNumber;
    to.keep = from.keep;
    to.goneCage = from.goneCage;
    to.dragged = from.dragged;
    to.stale = from.stale;
    to.unwelded = from.unwelded;
    to.vertexPoint = std::move(from.vertexPoint);
    to.normalsT0 = std::move(from.normalsT0);
    to.normalsT1 = std::move(from.normalsT1);
    to.vertexVelocities = std::move(from.vertexVelocities);
    to.vertexAccelerations = std::move(from.vertexAccelerations);
    to.normalByPoint = from.normalByPoint;
    to.indexPoint = std::move(from.indexPoint);
    to.pointCount = from.pointCount;
    to.normalsAuthored = from.normalsAuthored;
    to.normalsFlipped = from.normalsFlipped;
    to.rowStart = std::move(from.rowStart);
    to.rowVerts = std::move(from.rowVerts);
    to.rowsDirty = std::move(from.rowsDirty);  // same geomVersion: renderPass's patch list stays valid
    to.rowsBase = from.rowsBase;
    to.rowsAll = from.rowsAll;
    to.maskShade = std::move(from.maskShade);
    to.faceOfTri = std::move(from.faceOfTri);
    to.hasUv1 = from.hasUv1;
    to.uv1 = std::move(from.uv1);
    to.customPrimvars = std::move(from.customPrimvars);
    to.hasVertexColor = from.hasVertexColor;
    to.displayColor = from.displayColor;
    to.geomVersion = from.geomVersion;
    to.subdivCage = std::move(from.subdivCage);
    to.subdivDiced = std::move(from.subdivDiced);  // same geomVersion: the camera cache stays valid
    from.vertices.clear();
    from.indices.clear();
    from.gone = false;
}

// The number of all a mesh is sent with but its places (renderPass.cpp's rt_set_mesh and the sets after it): the same, the
// same picture, diced for a camera or not. Of a mesh with no motion of its own.
uint64_t GeomNumber(RtMeshData const &m)
{
    uint64_t h = 0x9E3779B97F4A7C15ULL;
    auto add = [&](void const *p, size_t bytes) {
        auto const *b = static_cast<unsigned char const *>(p);
        h = (h ^ bytes) * 0xD6E8FEB86659FD93ULL;
        for (; bytes >= 8; bytes -= 8, b += 8) {
            uint64_t w;
            std::memcpy(&w, b, 8);
            h = (h ^ w) * 0x9E3779B97F4A7C15ULL;
            h ^= h >> 32;
        }
        uint64_t w = 0;
        if (bytes) std::memcpy(&w, b, bytes);
        h = (h ^ w) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 32;
    };
    auto list = [&](auto const &v) { add(v.data(), v.size() * sizeof(v[0])); };
    list(m.vertices);
    list(m.uv1);
    list(m.indices);
    list(m.vertexPoint);
    list(m.maskShade);
    list(m.faceOfTri);
    for (RtMeshData::CustomPrimvar const &p : m.customPrimvars) {
        list(p.name);
        uint32_t const lies[2] = {p.domain, p.components};
        add(lies, sizeof(lies));
        list(p.dataF4);
    }
    RtSubdivCage const &cage = m.subdivCage;
    list(cage.points);
    list(cage.faceVertexCounts);
    list(cage.faceVertexIndices);
    list(cage.faceVaryingUv);
    list(cage.creaseIndices);
    list(cage.creaseLengths);
    list(cage.creaseSharpnesses);
    list(cage.cornerIndices);
    list(cage.cornerSharpnesses);
    list(m.material.GetString());
    add(m.displayColor.data(), 3 * sizeof(float));
    uint32_t const flags = uint32_t(m.hasUv1) | uint32_t(m.hasVertexColor) << 1 | uint32_t(m.hasPrimColor) << 2 |
                           uint32_t(m.isHair) << 3 | uint32_t(m.isShadowCatcher) << 4 | uint32_t(m.isHoldout) << 5 |
                           uint32_t(m.normalByPoint) << 6 | uint32_t(m.normalsFlipped) << 7 | uint32_t(m.isGuide) << 8 |
                           uint32_t(m.visible) << 9 | uint32_t(m.normalsAuthored) << 10 | uint32_t(m.rayMask) << 16;
    uint64_t const rest[3] = {flags, uint64_t(uint32_t(m.hydraPrimId)), m.pointCount};
    add(rest, sizeof(rest));
    return h;
}

// Whether a camera's dicing can stand for the mesh: it carries position, normal, `st` and tangents only, so one whose uv1,
// vertex colour, clay mask or custom vertex / triangle primvars the shaders read keeps its plain triangulation.
bool CanDice(RtMeshData const &m)
{
    return !m.isHair && !m.hasUv1 && !m.hasVertexColor && m.maskShade.empty() &&
           std::none_of(m.customPrimvars.begin(), m.customPrimvars.end(), [](RtMeshData::CustomPrimvar const &p) {
               return p.domain == RT_PRIMVAR_VERTEX || p.domain == RT_PRIMVAR_TRIANGLE;
           });
}

// `m`, just made, takes the place of `was`. `moved`: its points alone changed.
void Follow(RtMeshData const &was, RtMeshData &m, bool moved)
{
    m.keep = was.keep || (was.gone && moved);
    m.dragged = was.dragged;
    if (!was.gone || m.keep || m.clay || !m.vertexVelocities.empty() || !m.pointsT0.empty() ||
        GeomNumber(m) != was.goneNumber)
        return;
    m.geomVersion = was.geomVersion;
    m.unwelded = was.unwelded;
    m.goneNumber = was.goneNumber;
}

// One part (mesh_parts.h) of the whole mesh's welded geometry: its own vertices and triangles. Live sculpt rows are
// off for a mesh drawn in parts (normalsAuthored false: RtWriteMeshRows declines, so a stroke syncs it whole), and so is
// the camera dicing (the cage is the whole mesh's: each part keeps its plain triangulation).
RtMeshData PartGeom(RtMeshData const &whole, rostrum_parts::Part const &p)
{
    RtMeshData g;
    g.vertices.reserve(p.verts.size());
    for (uint32_t v : p.verts) {
        g.vertices.push_back(whole.vertices[v]);
        if (v < whole.uv1.size()) g.uv1.push_back(whole.uv1[v]);
        if (v < whole.vertexPoint.size()) g.vertexPoint.push_back(whole.vertexPoint[v]);
        if (v < whole.maskShade.size()) g.maskShade.push_back(whole.maskShade[v]);
        if (v < whole.normalsT0.size()) g.normalsT0.push_back(whole.normalsT0[v]);
        if (v < whole.normalsT1.size()) g.normalsT1.push_back(whole.normalsT1[v]);
        if (v < whole.vertexVelocities.size()) g.vertexVelocities.push_back(whole.vertexVelocities[v]);
        if (v < whole.vertexAccelerations.size()) g.vertexAccelerations.push_back(whole.vertexAccelerations[v]);
    }
    if (g.vertexPoint.size() != g.vertices.size()) g.vertexPoint.clear();
    if (g.maskShade.size() != g.vertices.size()) g.maskShade.clear();
    if (g.normalsT0.size() != g.vertices.size()) g.normalsT0.clear();
    if (g.normalsT1.size() != g.vertices.size()) g.normalsT1.clear();
    if (g.vertexVelocities.size() != g.vertices.size()) g.vertexVelocities.clear();
    if (g.vertexAccelerations.size() != g.vertices.size()) g.vertexAccelerations.clear();
    g.indices = p.indices;
    g.faceOfTri.reserve(p.tris.size());
    for (uint32_t t : p.tris) g.faceOfTri.push_back(t < whole.faceOfTri.size() ? whole.faceOfTri[t] : 0u);
    if (whole.indexPoint.size() == whole.indices.size()) {
        g.indexPoint.reserve(p.tris.size() * 3);
        for (uint32_t t : p.tris)
            for (size_t c = 0; c < 3; ++c) g.indexPoint.push_back(whole.indexPoint[size_t(t) * 3 + c]);
    }
    g.normalByPoint = whole.normalByPoint;
    g.pointCount = whole.pointCount;
    g.normalsAuthored = false;
    g.normalsFlipped = whole.normalsFlipped;
    g.hasUv1 = whole.hasUv1;
    g.hasVertexColor = whole.hasVertexColor;
    g.displayColor = whole.displayColor;
    for (auto const &cp : whole.customPrimvars) {
        RtMeshData::CustomPrimvar sc;
        sc.name = cp.name;
        sc.domain = cp.domain;
        sc.components = cp.components;
        size_t const nF4 = cp.dataF4.size() / 4;
        if (cp.domain == RT_PRIMVAR_CONSTANT) {
            sc.dataF4 = cp.dataF4;
        } else if (cp.domain == RT_PRIMVAR_VERTEX) {
            sc.dataF4.reserve(p.verts.size() * 4);
            for (uint32_t v : p.verts) {
                size_t const idx = v < nF4 ? size_t(v) * 4 : 0;
                if (nF4 > 0) sc.dataF4.insert(sc.dataF4.end(), cp.dataF4.begin() + idx, cp.dataF4.begin() + idx + 4);
            }
        } else if (cp.domain == RT_PRIMVAR_TRIANGLE) {
            sc.dataF4.reserve(p.tris.size() * 4);
            for (uint32_t t : p.tris) {
                size_t const idx = t < nF4 ? size_t(t) * 4 : 0;
                if (nF4 > 0) sc.dataF4.insert(sc.dataF4.end(), cp.dataF4.begin() + idx, cp.dataF4.begin() + idx + 4);
            }
        }
        if (!sc.dataF4.empty()) g.customPrimvars.push_back(std::move(sc));
    }
    return g;
}

}  // namespace

HdRostrumRTMesh::~HdRostrumRTMesh()
{
    std::lock_guard<std::mutex> g(_scene->lock);
    _scene->meshes.erase(GetId());
    for (MaterialPart const &p : _parts) _scene->meshes.erase(p.path);
}

TfTokenVector const &HdRostrumRTMesh::GetBuiltinPrimvarNames() const
{
    static TfTokenVector names;
    return names;
}

void HdRostrumRTMesh::Sync(HdSceneDelegate *sd, HdRenderParam *, HdDirtyBits *bits, TfToken const &)
{
    RtSyncTimes::Span const timed(_scene->meshTimes);
    SdfPath const &id = GetId();
    if (*bits & HdChangeTracker::DirtyMaterialId) SetMaterialId(sd->GetMaterialId(id));

    // A live sculpt step sets only the stage's `extent` (core poly_points_request.cpp), which UsdImaging reports as
    // DirtyExtent alone (UsdImagingGprimAdapter::ProcessPropertyChange): not geometry, so the reuse path below keeps
    // the vertices, geomVersion and the RtWriteMeshRows patch list, and the stroke stays on the fast path.
    bool const geomDirty = (*bits & (HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyTopology |
                                     HdChangeTracker::DirtyNormals | HdChangeTracker::DirtyPrimvar |
                                     HdChangeTracker::DirtyMaterialId | HdChangeTracker::DirtyVisibility |
                                     HdChangeTracker::DirtySubdivTags | HdChangeTracker::DirtyDisplayStyle |
                                     HdChangeTracker::DirtyRenderTag)) != 0;

    RtMeshData d;
    // the face subsets in materials of their own, drawn apart (mesh_parts.h): each one's key, material, geometry
    struct PartData {
        MaterialPart part;
        RtMeshData geom;
    };
    std::vector<PartData> parts;
    SdfPath mainMaterial = _mainMaterial;
    bool reuseGeom = false;
    SampleShutterPoints(sd, id, d);
    // A bent or animated mesh's next frame: only its points and normals moved, so the held mesh takes them in place.
    // Not with samples over an open shutter or with velocities (their own values a vertex): made whole.
    HdDirtyBits const kMoved = HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyNormals;
    VtVec3fArray movedPoints, movedNormals;
    bool moved = geomDirty && d.pointsT0.empty() &&
                 (*bits & (HdChangeTracker::DirtyTopology | HdChangeTracker::DirtyPrimvar |
                           HdChangeTracker::DirtyMaterialId | HdChangeTracker::DirtyVisibility |
                           HdChangeTracker::DirtySubdivTags | HdChangeTracker::DirtyDisplayStyle |
                           HdChangeTracker::DirtyRenderTag)) == 0 &&
                 (*bits & kMoved) != 0;
    if (moved) {
        Primvar const n = FindPrimvar(sd, id, HdTokens->normals);
        movedPoints = sd->Get(id, HdTokens->points).GetWithDefault<VtVec3fArray>();
        moved = !movedPoints.empty() && n.value.IsHolding<VtVec3fArray>() && n.interp != HdInterpolationConstant &&
                n.interp != HdInterpolationUniform;
        if (moved) movedNormals = n.value.UncheckedGet<VtVec3fArray>();
        VtVec3fArray const vel = moved ? sd->Get(id, TfToken("velocities")).GetWithDefault<VtVec3fArray>()
                                       : VtVec3fArray();
        for (size_t i = 0; moved && i < vel.size(); ++i) moved = vel.cdata()[i].GetLengthSq() <= 1e-12f;
    }
    bool bent = false;
    if (!geomDirty || moved) {
        std::lock_guard<std::mutex> g(_scene->lock);
        auto it = _scene->meshes.find(id);
        bool kept = it != _scene->meshes.end() && it->second.HasTriangles();
        // The engine bends it: what the stage has moved to isn't drawn (it was written for something that reads it, or put
        // back after), so neither its vertices nor its triangles are made of it
        if (kept && moved) {
            auto const rig = _scene->rigs.find(id);
            RtMeshData const &m = it->second;
            bent = rig != _scene->rigs.end() && rig->second.Active() && !m.clay && !m.dragged && !m.IsCurves() &&
                   m.pointCount == movedPoints.size() && movedNormals.size() == movedPoints.size();
        }
        for (MaterialPart const &p : _parts) {
            auto const pit = _scene->meshes.find(p.path);
            kept = kept && pit != _scene->meshes.end() && pit->second.HasTriangles();
            if (kept && moved && !bent) kept = CanMovePoints(pit->second, movedPoints, movedNormals);
        }
        if (kept && moved && !bent) kept = CanMovePoints(it->second, movedPoints, movedNormals);
        if (kept) {
            if (bent) it->second.stale = true;
            MoveGeom(it->second, d);
            for (MaterialPart const &p : _parts) {
                parts.push_back({p, {}});
                MoveGeom(_scene->meshes.find(p.path)->second, parts.back().geom);
            }
            reuseGeom = true;
        }
    }

    if (reuseGeom && moved && !bent) {
        d.stale = false;
        MovePoints(d, movedPoints, movedNormals);
        for (PartData &p : parts) MovePoints(p.geom, movedPoints, movedNormals);
    }

    // A clay's surface is the core's pool (clay_pool.h): the prim says which.
    if (!reuseGeom) {
        d.clay = ClayOf(sd, id);
        std::vector<RawCustomPrimvar> own;  // the item's constant ones, which its material may read
        if (d.clay) CollectCustomPrimvars(sd, id, own);
        for (auto const &rp : own) {
            if (rp.interp != HdInterpolationConstant || rp.rawF4.size() < 4) continue;
            RtMeshData::CustomPrimvar cp;
            cp.name = rp.name;
            cp.components = rp.components;
            cp.domain = RT_PRIMVAR_CONSTANT;
            cp.dataF4.assign(rp.rawF4.begin(), rp.rawF4.begin() + 4);
            d.customPrimvars.push_back(std::move(cp));
        }
    }

    // (a mesh that isn't shown is read when it is: showing it dirties its geometry)
    if (!reuseGeom && !d.clay && sd->GetVisible(id)) {
        HdMeshTopology topo = GetMeshTopology(sd);
        VtVec3fArray points = sd->Get(id, HdTokens->points).GetWithDefault<VtVec3fArray>();
        Primvar normals = FindPrimvar(sd, id, HdTokens->normals);
        Primvar st = FindPrimvar(sd, id, TfToken("st"), true);
        Primvar st1 = FindSecondaryUv(sd, id);
        Primvar color = FindPrimvar(sd, id, HdTokens->displayColor);
        Primvar opacity = FindPrimvar(sd, id, HdTokens->displayOpacity);
        // Clay sculpt mask shade (1 = unmasked): only Luna Raster's solid view reads it, per vertex.
        Primvar mask = FindPrimvar(sd, id, TfToken("rostrumMaskShade"));
        bool const hasMask = mask.value.IsHolding<VtArray<float>>() && !mask.value.UncheckedGet<VtArray<float>>().empty();
        bool const hasUv1 = !st1.value.IsEmpty();
        // Per-vertex colour only where displayColor / displayOpacity vary; a constant one stays the mesh's colour.
        bool const colorVaries = Varies<GfVec3f>(color);
        bool const opacityVaries = Varies<float>(opacity);
        bool const hasVertexColor = colorVaries || opacityVaries;
        std::vector<RawCustomPrimvar> rawCustomPvs;
        CollectCustomPrimvars(sd, id, rawCustomPvs);
        // where only the opacity varies, every vertex carries the mesh's constant colour
        GfVec3f const constColor = Constant<GfVec3f>(sd, id, "displayColor", d.displayColor);
        VtIntArray const &counts = topo.GetFaceVertexCounts();
        VtIntArray const &idx = topo.GetFaceVertexIndices();
        bool flip = topo.GetOrientation() == HdTokens->leftHanded;

        GfVec3f const *const P = points.cdata();
        Corners corners{{}, d.faceOfTri, idx.cdata(), P, Column<GfVec3f>(normals), {}, Column<GfVec2f>(st)};
        if (normals.value.IsEmpty()) corners.smooth = ComputeSmoothNormals(P, points.size(), counts, idx, flip);

        // the faces the stage leaves undrawn (UsdGeomMesh holeIndices: the sculpt view's hidden face sets)
        VtIntArray const &holeIdx = topo.GetHoleIndices();
        std::vector<bool> hole(holeIdx.empty() ? 0 : counts.size(), false);
        for (int h : holeIdx) if (h >= 0 && size_t(h) < hole.size()) hole[size_t(h)] = true;

        size_t estTris = 0;
        for (int c : counts) if (c >= 3) estTris += size_t(c - 2);
        corners.at.reserve(estTris * 3);
        d.faceOfTri.reserve(estTris);

        size_t const idxCount = idx.size();
        for (size_t f = 0, k = 0; f < counts.size(); k += counts[f++]) {
            if (k + size_t(std::max(counts[f], 0)) > idxCount) break;
            if (!hole.empty() && hole[f]) continue;
            for (int j = 1; j + 1 < counts[f]; ++j) {
                uint32_t tri[3] = {uint32_t(k), uint32_t(k + j), uint32_t(k + j + 1)};
                if (flip) std::swap(tri[1], tri[2]);
                if (std::any_of(tri, tri + 3, [&](uint32_t c) { return idx[c] < 0 || size_t(idx[c]) >= points.size(); }))
                    continue;
                // the triangle is kept: its face, for picks (elementId). A triangle dropped above (a bad index)
                // takes no row, so the table stays in step with the triangles Luna draws and reports.
                d.faceOfTri.push_back(uint32_t(f));
                corners.at.insert(corners.at.end(), tri, tri + 3);
            }
        }

        // A mesh with every corner on one spot draws nothing, and is given to Luna as no mesh. (Never a single triangle of a mesh: it may open as it moves.)
        if (std::all_of(corners.at.begin(), corners.at.end(), [&](uint32_t c) { return P[idx[c]] == corners.Pos(0); })) {
            corners.at.clear();
            d.faceOfTri.clear();
        }

        d.normalsFlipped = AutoOrientClosed(corners);
        size_t const cornerCount = corners.at.size();
        // (each corner's group of shared tangents; the weld puts its vertex in the group's place)
        std::vector<TangentGroup> const groups = ComputeTangents(corners, d.indices);

        // the corners joined (mesh_weld.h), and each vertex's first
        std::vector<uint32_t> const kept = WeldCorners(corners, groups,
                                                       {Column<GfVec2f>(st1), Column<GfVec3f>(color), Column<float>(opacity), Column<float>(mask),
                                                        hasUv1, hasMask, colorVaries, opacityVaries, constColor, rawCustomPvs},
                                                       d);
        d.hasUv1 = hasUv1;
        d.hasVertexColor = hasVertexColor;
        d.pointCount = points.size();
        // Remap custom primvars (ocean foam, point/face/corner attrs) to welded vertices / triangles.
        for (auto const &rp : rawCustomPvs) {
            size_t const rawCount = rp.rawF4.size() / 4;
            if (rawCount == 0) continue;
            RtMeshData::CustomPrimvar cp;
            cp.name = rp.name;
            cp.components = rp.components;
            if (rp.interp == HdInterpolationConstant) {
                cp.domain = RT_PRIMVAR_CONSTANT;
                cp.dataF4.assign(rp.rawF4.begin(), rp.rawF4.begin() + 4);
            } else if (rp.interp == HdInterpolationUniform) {
                cp.domain = RT_PRIMVAR_TRIANGLE;
                cp.dataF4.reserve(d.faceOfTri.size() * 4);
                for (uint32_t f : d.faceOfTri) {
                    size_t const idx = (f < rawCount ? size_t(f) : 0) * 4;
                    cp.dataF4.insert(cp.dataF4.end(), rp.rawF4.begin() + idx, rp.rawF4.begin() + idx + 4);
                }
            } else if (rp.interp == HdInterpolationFaceVarying) {
                cp.domain = RT_PRIMVAR_VERTEX;
                cp.dataF4.reserve(kept.size() * 4);
                for (uint32_t i : kept) {
                    size_t const idx = (corners.at[i] < rawCount ? size_t(corners.at[i]) : 0) * 4;
                    cp.dataF4.insert(cp.dataF4.end(), rp.rawF4.begin() + idx, rp.rawF4.begin() + idx + 4);
                }
            } else {
                cp.domain = RT_PRIMVAR_VERTEX;
                cp.dataF4.reserve(kept.size() * 4);
                for (uint32_t p : d.vertexPoint) {
                    size_t const idx = (p < rawCount ? size_t(p) : 0) * 4;
                    cp.dataF4.insert(cp.dataF4.end(), rp.rawF4.begin() + idx, rp.rawF4.begin() + idx + 4);
                }
            }
            if (!cp.dataF4.empty()) d.customPrimvars.push_back(std::move(cp));
        }
        // a row's normal is its point's: per point (vertex / varying), or per corner where each corner is its own
        // point (an editable mesh as poly.cpp corners() writes it: faceVertexIndices 0, 1, 2, ...)
        bool rowNormals = normals.value.IsHolding<VtVec3fArray>() &&
                          normals.value.UncheckedGet<VtVec3fArray>().size() == points.size();
        if (rowNormals && normals.interp == HdInterpolationFaceVarying) {
            rowNormals = idxCount == points.size();
            for (size_t k = 0; rowNormals && k < idxCount; ++k) rowNormals = idx[k] == int(k);
        } else if (rowNormals) {
            rowNormals = normals.interp == HdInterpolationVertex || normals.interp == HdInterpolationVarying;
        }
        d.normalsAuthored = rowNormals;
        d.normalByPoint = rowNormals;
        if (rowNormals) {
            bool joined = false;  // the weld joined corners of different points: CanMovePoints looks at each
            for (size_t i = 0; !joined && i < cornerCount; ++i) joined = corners.Point(i) != d.vertexPoint[d.indices[i]];
            if (joined) {
                d.indexPoint.reserve(cornerCount);
                for (size_t i = 0; i < cornerCount; ++i) d.indexPoint.push_back(corners.Point(i));
            }
        }
        // Velocity-based deformation blur (liquids with changing topology, particles): read `velocities` & optional
        // `accelerations` and remap to welded vertices when non-zero.
        {
            VtVec3fArray velArr = sd->Get(id, TfToken("velocities")).GetWithDefault<VtVec3fArray>();
            if (velArr.size() == points.size()) {
                bool anyVel = false;
                for (GfVec3f const &vv : velArr) {
                    if (vv.GetLengthSq() > 1e-12f) { anyVel = true; break; }
                }
                if (anyVel) {
                    d.vertexVelocities.reserve(kept.size());
                    for (uint32_t p : d.vertexPoint) d.vertexVelocities.push_back(velArr.cdata()[p]);
                    VtVec3fArray accArr = sd->Get(id, TfToken("accelerations")).GetWithDefault<VtVec3fArray>();
                    if (accArr.size() == points.size()) {
                        d.vertexAccelerations.reserve(kept.size());
                        for (uint32_t p : d.vertexPoint) d.vertexAccelerations.push_back(accArr.cdata()[p]);
                    }
                }
            }
        }
        PopulateShutterNormals(sd, id, d, normals, counts, idx, flip, points.size(), corners, kept);

        // M5-B §3: a Catmull-Clark mesh also keeps its control cage (+ creases / corners + face-varying `st`), which
        // RtDiceMeshForCamera dices for the render camera. The triangulation above stays the fallback (no camera, or a
        // mesh with holes: the dicing would draw them); a mesh the dicing can't stand for has no use for a cage.
        if (hole.empty() && CanDice(d) && topo.GetScheme() == PxOsdOpenSubdivTokens->catmullClark && !counts.empty() && !points.empty()) {
            RtSubdivCage &cage = d.subdivCage;
            bool const cageUv = st.value.IsHolding<VtVec2fArray>() && !st.value.UncheckedGet<VtVec2fArray>().empty();
            cage.points.assign(points.cbegin(), points.cend());
            cage.faceVertexCounts.assign(counts.begin(), counts.end());
            cage.faceVertexIndices.reserve(idxCount);
            if (cageUv) cage.faceVaryingUv.reserve(idxCount);
            bool overrun = false;
            for (size_t f = 0, k = 0; f < counts.size(); ++f) {
                size_t const n = size_t(std::max(counts[f], 0));
                if (k + n > idxCount) {
                    overrun = true;
                    break;
                }
                for (size_t j = 0; j < n; ++j) {
                    // leftHanded: walk the face backwards from its first corner, so the cage is counter-clockwise
                    size_t const corner = k + (flip ? (n - j) % n : j);
                    int const v = idx[corner];
                    cage.faceVertexIndices.push_back(v);
                    if (cageUv) {
                        GfVec2f uv(0.0f, 0.0f);
                        Fetch(st, int(f), v, int(corner), &uv);
                        cage.faceVaryingUv.push_back(uv);
                    }
                }
                k += n;
            }
            if (overrun) {
                cage = RtSubdivCage{};
            } else {
                PxOsdSubdivTags const tags = sd->GetSubdivTags(id);
                VtIntArray const &ci = tags.GetCreaseIndices();
                VtIntArray const &cl = tags.GetCreaseLengths();
                VtFloatArray const &cw = tags.GetCreaseWeights();
                VtIntArray const &ki = tags.GetCornerIndices();
                VtFloatArray const &kw = tags.GetCornerWeights();
                cage.creaseIndices.assign(ci.begin(), ci.end());
                cage.creaseLengths.assign(cl.begin(), cl.end());
                cage.creaseSharpnesses.assign(cw.begin(), cw.end());
                cage.cornerIndices.assign(ki.begin(), ki.end());
                cage.cornerSharpnesses.assign(kw.begin(), kw.end());
                cage.refineLevel = sd->GetDisplayStyle(id).refineLevel;
            }
        }

        // Faces in materials of their own (GeomSubsets with a material: faceMaterials, a tree's leaves, an import's
        // per-face materials): one Luna mesh per material, as Storm and Cycles draw each subset in its own. Part 0
        // (the prim's own material) keeps the prim's key; the others are keyed under it.
        mainMaterial = SdfPath();
        std::vector<SdfPath> mats{GetMaterialId()};
        std::vector<std::pair<uint32_t, std::vector<int>>> sets;
        for (HdGeomSubset const &s : topo.GetGeomSubsets()) {
            if (s.type != HdGeomSubset::TypeFaceSet || s.materialId.IsEmpty()) continue;
            auto const at = std::find(mats.begin(), mats.end(), s.materialId);
            uint32_t const k = uint32_t(at - mats.begin());
            if (at == mats.end()) mats.push_back(s.materialId);
            sets.emplace_back(k, std::vector<int>(s.indices.cbegin(), s.indices.cend()));
        }
        if (!sets.empty()) {
            std::vector<rostrum_parts::Part> const split =
                rostrum_parts::Split(d.faceOfTri, d.indices, rostrum_parts::FacePart(counts.size(), sets));
            if (rostrum_parts::Splits(split)) {
                RtMeshData whole;
                MoveGeom(d, whole);
                for (size_t i = 0; i < split.size(); ++i) {
                    RtMeshData g = PartGeom(whole, split[i]);
                    SdfPath const &mat = mats[split[i].key];
                    if (i == 0) {  // the prim's own key: its own material's faces, else the first subset's
                        MoveGeom(g, d);
                        if (split[i].key != 0) mainMaterial = mat;
                    } else {
                        // a child of a prim path; beside the name of a property path (a legacy prototype rprim)
                        std::string const name = "rostrumRtPart" + std::to_string(split[i].key);
                        SdfPath const key = id.IsPrimPath() ? id.AppendChild(TfToken(name))
                                                            : id.ReplaceName(TfToken(id.GetName() + "_" + name));
                        parts.push_back({{key, mat}, {}});
                        MoveGeom(g, parts.back().geom);
                    }
                }
            }
        }
    }

    d.xform = sd->GetTransform(id);
    SampleShutterXforms(sd, id, d);
    d.visible = sd->GetVisible(id);
    d.isGuide = sd->GetRenderTag(id) == HdRenderTagTokens->guide;  // T-21: the render pass draws it only with guides on
    d.material = mainMaterial.IsEmpty() ? GetMaterialId() : mainMaterial;
    d.hydraPrimId = GetPrimId();
    // A colour that varies over the mesh lives in its vertices (multiplied in the shaders): the constant is white.
    d.displayColor = d.hasVertexColor ? GfVec3f(1.0f, 1.0f, 1.0f)
                                      : Constant<GfVec3f>(sd, id, "displayColor", d.displayColor);

    ReadRayFlags(sd, id, d, true);

    _UpdateInstancer(sd, bits);
    HdInstancer::_SyncInstancerAndParents(sd->GetRenderIndex(), GetInstancerId());
    if (!GetInstancerId().IsEmpty()) {
        if (auto *inst = static_cast<HdRostrumRTInstancer *>(sd->GetRenderIndex().GetInstancer(GetInstancerId()))) {
            for (GfMatrix4d const &m : inst->ComputeInstanceTransforms(id)) d.instances.push_back(d.xform * m);
            if (d.instances.empty()) d.visible = false;
            d.places = inst->InstancePlaces(id);
        }
    }

    if (!reuseGeom) {
        d.geomVersion = ++gMeshCounter;
    }
    d.xformVersion = ++gMeshCounter;

    // each part: the prim's own fields (transform, instances, visibility, flags, picks as the prim), its own geometry
    // and material
    std::vector<std::pair<SdfPath, RtMeshData>> drawn;
    std::vector<MaterialPart> now;
    if (!parts.empty()) {
        RtMeshData own;
        MoveGeom(d, own);
        for (PartData &p : parts) {
            RtMeshData m = d;  // d holds no geometry here: a copy of the prim's fields only
            MoveGeom(p.geom, m);
            m.displayColor = d.displayColor;
            m.material = p.part.material;
            if (!reuseGeom) m.geomVersion = ++gMeshCounter;
            m.xformVersion = ++gMeshCounter;
            now.push_back(p.part);
            drawn.emplace_back(p.part.path, std::move(m));
        }
        MoveGeom(own, d);
    }

    std::lock_guard<std::mutex> g(_scene->lock);
    for (MaterialPart const &p : _parts)
        if (std::none_of(now.begin(), now.end(), [&](MaterialPart const &q) { return q.path == p.path; }))
            _scene->meshes.erase(p.path);
    if (!reuseGeom) {
        bool const pointsAlone = (*bits & HdChangeTracker::DirtyPoints) && !(*bits & HdChangeTracker::DirtyTopology);
        auto follow = [&](SdfPath const &path, RtMeshData &m) {
            if (auto const was = _scene->meshes.find(path); was != _scene->meshes.end()) Follow(was->second, m, pointsAlone);
        };
        for (auto &[path, m] : drawn) follow(path, m);
        follow(id, d);
    }
    for (auto &[path, m] : drawn) _scene->meshes[path] = std::move(m);
    _parts = std::move(now);
    _mainMaterial = mainMaterial;
    _scene->meshes[id] = std::move(d);
    *bits = HdChangeTracker::Clean;
}

void RtUnweldPoints(RtMeshData &m)
{
    if (m.gone || m.indexPoint.empty() || m.indexPoint.size() != m.indices.size() || m.vertexPoint.size() != m.vertices.size()) return;
    m.goneNumber = GeomNumber(m);
    size_t const had = m.vertices.size();
    std::vector<uint32_t> const from = UnweldCorners(m.indices, m.indexPoint, m.vertexPoint);
    std::vector<uint32_t>().swap(m.indexPoint);
    if (from.empty()) return;
    auto grow = [&](auto &list, size_t each) {
        if (list.size() != had * each) return;
        list.reserve((had + from.size()) * each);
        for (uint32_t v : from)
            for (size_t k = 0; k < each; ++k) list.push_back(list[size_t(v) * each + k]);
    };
    grow(m.uv1, 1);
    grow(m.maskShade, 1);
    grow(m.normalsT0, 1);
    grow(m.normalsT1, 1);
    grow(m.vertexVelocities, 1);
    grow(m.vertexAccelerations, 1);
    for (RtMeshData::CustomPrimvar &p : m.customPrimvars)
        if (p.domain == RT_PRIMVAR_VERTEX) grow(p.dataF4, 4);
    grow(m.vertices, 1);
    std::vector<uint32_t>().swap(m.rowStart);
    std::vector<uint32_t>().swap(m.rowVerts);
    std::vector<uint32_t>().swap(m.rowsDirty);
    m.rowsBase = 0;
    m.rowsAll = false;
    // (read again after it was let go like this, it is what the engine has)
    if (!m.unwelded) m.geomVersion = ++gMeshCounter;
    m.unwelded = true;
}

void RtLetGoTriangles(RtMeshData &m, bool keepPoints)
{
    if (!m.unwelded) m.goneNumber = GeomNumber(m);
    m.gone = true;
    m.goneVertices = m.vertices.size();
    for (int c = 0; c < 3; ++c) m.goneBox[c] = m.goneBox[3 + c] = m.vertices.empty() ? 0.0f : m.vertices[0].pos[c];
    for (RtGpuVertex const &v : m.vertices)
        for (int c = 0; c < 3; ++c) {
            m.goneBox[c] = std::min(m.goneBox[c], v.pos[c]);
            m.goneBox[3 + c] = std::max(m.goneBox[3 + c], v.pos[c]);
        }
    auto drop = [](auto &list) { std::decay_t<decltype(list)>().swap(list); };
    drop(m.vertices);
    drop(m.uv1);
    drop(m.indices);
    drop(m.indexPoint);
    drop(m.faceOfTri);
    drop(m.maskShade);
    drop(m.normalsT0);
    drop(m.normalsT1);
    drop(m.rowStart);
    drop(m.rowVerts);
    drop(m.rowsDirty);
    drop(m.customPrimvars);
    m.goneCage = !m.subdivCage.Empty();
    m.subdivCage = RtSubdivCage{};
    m.subdivDiced = RtSubdivDiced{};
    if (!keepPoints) drop(m.vertexPoint);
}

bool RtWriteMeshRows(RtMeshData &m, size_t rows, uint32_t const *spans, size_t spanCount, GfVec3f const *points,
                     GfVec3f const *normals, size_t rowCount)
{
    if (rows == 0 || m.pointCount != rows || !m.normalsAuthored || m.vertices.empty() ||
        m.vertexPoint.size() != m.vertices.size() || m.IsCurves() || !spans || !points || !normals)
        return false;
    size_t total = 0;
    for (size_t r = 0; r < spanCount; ++r) {
        size_t const first = spans[2 * r], count = spans[2 * r + 1];
        if (count == 0 || first >= rows || count > rows - first) return false;
        total += count;
    }
    if (total != rowCount) return false;
    if (m.rowStart.size() != rows + 1) {  // each point's welded vertices, once per full Sync (counting sort)
        m.rowStart.assign(rows + 1, 0u);
        for (uint32_t p : m.vertexPoint)
            if (p < rows) ++m.rowStart[p + 1];
        for (size_t p = 0; p < rows; ++p) m.rowStart[p + 1] += m.rowStart[p];
        m.rowVerts.assign(m.rowStart[rows], 0u);
        std::vector<uint32_t> fill(m.rowStart.begin(), m.rowStart.end() - 1);
        for (size_t v = 0; v < m.vertexPoint.size(); ++v)
            if (m.vertexPoint[v] < rows) m.rowVerts[fill[m.vertexPoint[v]]++] = uint32_t(v);
    }
    m.keep = true;
    bool const cage = m.subdivCage.points.size() == rows;
    float const sign = m.normalsFlipped ? -1.0f : 1.0f;
    if (m.rowsBase == 0) {  // the first write since the full Sync: renderPass's patch list starts at its version
        m.rowsBase = m.geomVersion;
        m.rowsDirty.clear();
        m.rowsAll = false;
    }
    size_t k = 0;
    for (size_t r = 0; r < spanCount; ++r) {
        size_t const first = spans[2 * r], count = spans[2 * r + 1];
        for (size_t row = first; row < first + count; ++row, ++k) {
            GfVec3f const &P = points[k];
            GfVec3f N = normals[k] * sign;
            float const len = N.GetLength();
            N = len > 1e-12f ? N / len : GfVec3f(0, 1, 0);
            uint32_t const normalOct = RtOctEncodeSnorm16(N[0], N[1], N[2]);
            for (uint32_t i = m.rowStart[row]; i < m.rowStart[row + 1]; ++i) {
                RtGpuVertex &v = m.vertices[m.rowVerts[i]];
                v.pos[0] = P[0], v.pos[1] = P[1], v.pos[2] = P[2];
                v.normalOct = normalOct;
                if (!m.rowsAll) m.rowsDirty.push_back(m.rowVerts[i]);
            }
            if (cage) m.subdivCage.points[row] = P;
        }
    }
    if (!m.rowsAll && m.rowsDirty.size() > m.vertices.size()) {  // a long stroke: patch the whole vertex range
        m.rowsAll = true;
        std::vector<uint32_t>().swap(m.rowsDirty);
    }
    m.geomVersion = ++gMeshCounter;  // renderPass re-uploads it; a camera dicing of the old cage is stale too
    return true;
}

// --- M5-B §3: camera-adaptive Catmull-Clark dicing (subdiv_adaptive.h) ---
//
// Standard: Pixar RenderMan / Cycles adaptive subdivision (dicing rate in pixels per micropolygon edge, Pixar semi-sharp
// crease rules, OpenSubdiv's face-varying "linear none" seams). The pipeline itself is in subdiv_adaptive.h; this is
// the USD side: cage in, Luna's welded mesh out.

namespace {

namespace rs = rostrum_subdiv;

rs::ControlMesh MakeControlMesh(RtSubdivCage const &cage)
{
    rs::ControlMesh cm;
    cm.positions.reserve(cage.points.size());
    for (GfVec3f const &p : cage.points) cm.positions.push_back(rs::Vec3{p[0], p[1], p[2]});
    cm.faceVertexCounts = cage.faceVertexCounts;
    cm.faceVertexIndices = cage.faceVertexIndices;
    if (!cage.faceVaryingUv.empty() && cage.faceVaryingUv.size() == cage.faceVertexIndices.size()) {
        cm.faceVaryingUV.reserve(cage.faceVaryingUv.size());
        for (GfVec2f const &uv : cage.faceVaryingUv) cm.faceVaryingUV.push_back(rs::Vec2{uv[0], uv[1]});
    }
    cm.creaseIndices = cage.creaseIndices;
    cm.creaseLengths = cage.creaseLengths;
    cm.creaseSharpnesses = cage.creaseSharpnesses;
    cm.cornerIndices = cage.cornerIndices;
    cm.cornerSharpnesses = cage.cornerSharpnesses;
    return cm;
}

rs::DiceCamera MakeDiceCamera(RtSubdivCamera const &cam)
{
    rs::DiceCamera dc;
    dc.eye = rs::Vec3{float(cam.eyePos[0]), float(cam.eyePos[1]), float(cam.eyePos[2])};
    // USD row-vector (clip = p * M) -> DiceCamera's row-major column-vector form (clip = M' * p): M' = transpose(M).
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) dc.worldToClip[size_t(r * 4 + c)] = float(cam.viewProj[c][r]);
    dc.hasFrustum = cam.hasFrustum;
    dc.orthographic = cam.orthographic;
    dc.pixelsPerRadian = std::max(cam.pixelsPerRadian, 0.0f);
    dc.pixelsPerUnit = std::max(cam.pixelsPerUnit, 0.0f);
    dc.nearClip = std::max(cam.nearClip, 1e-6f);
    return dc;
}

rs::DiceSettings MakeDiceSettings(RtSubdivCamera const &cam)
{
    rs::DiceSettings ds;
    if (cam.targetEdgePx > 0.0f && std::isfinite(cam.targetEdgePx)) ds.targetEdgePx = cam.targetEdgePx;
    if (cam.offscreenEdgePx > 0.0f && std::isfinite(cam.offscreenEdgePx)) ds.offscreenEdgePx = cam.offscreenEdgePx;
    ds.maxTriangles = std::max<size_t>(cam.maxTriangles, 2);
    ds.maxBaseLevels = std::max(cam.maxBaseLevels, 1);
    return ds;
}

// A dicing as Luna holds a mesh, with tangents from the UVs, on the indexed mesh (the dicing already split vertices at UV seams): per triangle the
// UV-derived tangent / bitangent, weighted by the corner angle, summed per vertex, projected into the normal's
// plane (MikkTSpace's frame construction without its corner grouping, as ComputeTangents above). w = sign of
// dot(cross(N, T), B). A vertex with no usable UV direction takes any perpendicular.
void DicedVertices(rs::DicedMesh const &dm, std::vector<RtGpuVertex> &outVerts)
{
    std::vector<uint32_t> const &indices = dm.indices;
    size_t const nv = dm.positions.size();
    bool const hasUv = dm.uvs.size() == nv;
    std::vector<GfVec3f> tSum(nv, GfVec3f(0.0f)), bSum(nv, GfVec3f(0.0f));
    size_t const nt = indices.size() / 3;
    for (size_t t = 0; t < nt; ++t) {
        uint32_t const ix[3] = {indices[t * 3 + 0], indices[t * 3 + 1], indices[t * 3 + 2]};
        GfVec3f P[3];
        GfVec2f UV[3];
        for (int c = 0; c < 3; ++c) {
            auto const &p = dm.positions[ix[c]];
            P[c] = GfVec3f(p.x, p.y, p.z);
            UV[c] = hasUv ? GfVec2f(dm.uvs[ix[c]].x, dm.uvs[ix[c]].y) : GfVec2f(0.0f);
        }
        GfVec3f const e1 = P[1] - P[0], e2 = P[2] - P[0];
        GfVec2f const d1 = UV[1] - UV[0], d2 = UV[2] - UV[0];
        float const det = d1[0] * d2[1] - d2[0] * d1[1];
        if (!(std::fabs(det) > 1e-20f) || !std::isfinite(det)) continue;
        float const inv = 1.0f / det;
        GfVec3f const T = (e1 * d2[1] - e2 * d1[1]) * inv;
        GfVec3f const B = (e2 * d1[0] - e1 * d2[0]) * inv;
        if (!std::isfinite(T[0] + T[1] + T[2] + B[0] + B[1] + B[2])) continue;
        for (int c = 0; c < 3; ++c) {
            GfVec3f const a = P[(c + 1) % 3] - P[c], b = P[(c + 2) % 3] - P[c];
            float const la = a.GetLength(), lb = b.GetLength();
            if (!(la > 1e-30f) || !(lb > 1e-30f)) continue;
            float const angle = std::acos(std::min(1.0f, std::max(-1.0f, GfDot(a, b) / (la * lb))));
            tSum[ix[c]] += T * angle;
            bSum[ix[c]] += B * angle;
        }
    }
    outVerts.resize(nv);
    for (size_t i = 0; i < nv; ++i) {
        RtHostVertex v;
        auto const &p = dm.positions[i];
        auto const &n = dm.normals[i];
        v.pos[0] = p.x, v.pos[1] = p.y, v.pos[2] = p.z;
        v.normal[0] = n.x, v.normal[1] = n.y, v.normal[2] = n.z;
        if (hasUv) v.uv[0] = dm.uvs[i].x, v.uv[1] = dm.uvs[i].y;
        GfVec3f N(n.x, n.y, n.z);
        float const ln = N.GetLength();
        N = (ln > 1e-12f && std::isfinite(ln)) ? N / ln : GfVec3f(0.0f, 0.0f, 1.0f);
        GfVec3f T = tSum[i] - N * GfDot(N, tSum[i]);
        float const l = T.GetLength();
        T = (l > 1e-12f && std::isfinite(l)) ? T / l : AnyPerpendicular(N);
        v.tangent[0] = T[0];
        v.tangent[1] = T[1];
        v.tangent[2] = T[2];
        v.tangent[3] = GfDot(GfCross(N, T), bSum[i]) < 0.0f ? -1.0f : 1.0f;
        outVerts[i] = RtPackGpuVertex(v);
    }
}

// Luna rank 15: step 1's topology work once per topology. An animated subdivision mesh changes only its points (a
// new geomVersion, so a new cage key, every frame). The packed cage of a topology is kept here; the second time the
// topology comes with other points (it animates) its base levels' weights are recorded (rs::RefineOps), and from
// then on a frame's refined cage is those weights applied to its points: sparse sums, no topology, no hash maps,
// no re-refinement. The same points again (the engine let its cage go) reuse the cage as it is.
struct GpuCageTemplate {
    rs::GpuCage gc;          // the topology's packed cage; its positions are the points of `pointsKey`
    rs::RefineOps ops;       // empty until the topology is seen with other points
    uint64_t pointsKey = 0;
    size_t bytes = 0;
};

std::mutex gCageTplMutex;
std::unordered_map<uint64_t, std::shared_ptr<GpuCageTemplate>> gCageTpl;
std::vector<uint64_t> gCageTplOrder;  // least recently used first
size_t gCageTplBytes = 0;
// host RAM the kept cages may take (a hero mesh at the 2 M-triangle cap is tens of MB); the oldest go first
constexpr size_t kCageTplMaxBytes = size_t(512) << 20;

uint64_t HashWords(uint64_t h, void const *data, size_t bytes)
{
    unsigned char const *p = static_cast<unsigned char const *>(data);
    size_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x100000001B3ULL;
        h ^= h >> 29;
    }
    for (; i < bytes; ++i) h = (h ^ p[i]) * 0x100000001B3ULL;
    return (h ^ bytes) * 0x9E3779B97F4A7C15ULL;
}

template <class T>
uint64_t HashVec(uint64_t h, std::vector<T> const &v)
{
    return HashWords(h, v.data(), v.size() * sizeof(T));
}

// Everything step 1 reads except the points' values: the topology, creases, corners, UVs, the point count and the
// settings that choose the base levels.
uint64_t CageTopologyKey(RtSubdivCage const &cage, rs::DiceSettings const &ds)
{
    uint64_t h = 0xCBF29CE484222325ULL;
    h = HashVec(h, cage.faceVertexCounts);
    h = HashVec(h, cage.faceVertexIndices);
    h = HashVec(h, cage.faceVaryingUv);
    h = HashVec(h, cage.creaseIndices);
    h = HashVec(h, cage.creaseLengths);
    h = HashVec(h, cage.creaseSharpnesses);
    h = HashVec(h, cage.cornerIndices);
    h = HashVec(h, cage.cornerSharpnesses);
    uint64_t const tail[4] = {uint64_t(cage.points.size()), uint64_t(ds.maxTriangles), uint64_t(ds.maxBaseLevels),
                              uint64_t(ds.baseLevels)};
    return HashWords(h, tail, sizeof(tail));
}

std::shared_ptr<GpuCageTemplate> FindCageTemplate(uint64_t key)
{
    std::lock_guard<std::mutex> lock(gCageTplMutex);
    auto it = gCageTpl.find(key);
    if (it == gCageTpl.end()) return nullptr;
    auto o = std::find(gCageTplOrder.begin(), gCageTplOrder.end(), key);
    if (o != gCageTplOrder.end()) {
        gCageTplOrder.erase(o);
        gCageTplOrder.push_back(key);
    }
    return it->second;
}

void StoreCageTemplate(uint64_t key, std::shared_ptr<GpuCageTemplate> const &tpl)
{
    tpl->bytes = tpl->gc.words.size() * 4 + tpl->gc.values.size() * 4 + tpl->ops.Bytes();
    std::lock_guard<std::mutex> lock(gCageTplMutex);
    auto it = gCageTpl.find(key);
    if (it != gCageTpl.end()) {
        gCageTplBytes -= std::min(gCageTplBytes, it->second->bytes);
        gCageTplOrder.erase(std::find(gCageTplOrder.begin(), gCageTplOrder.end(), key));
        gCageTpl.erase(it);
    }
    gCageTpl.emplace(key, tpl);
    gCageTplOrder.push_back(key);
    gCageTplBytes += tpl->bytes;
    while (gCageTplBytes > kCageTplMaxBytes && gCageTplOrder.size() > 1) {
        uint64_t const old = gCageTplOrder.front();
        gCageTplOrder.erase(gCageTplOrder.begin());
        auto o = gCageTpl.find(old);
        if (o != gCageTpl.end()) {
            gCageTplBytes -= std::min(gCageTplBytes, o->second->bytes);
            gCageTpl.erase(o);
        }
    }
}

// Luna rank 15: TessellateAdaptiveSubdiv on the engine's GPU dicer (engine subdiv_gpu.rs). Step 1 runs here only
// when the engine does not hold `cageKey` yet (BuildGpuCage = DiceAdaptive's own refinement, or a kept topology's
// recorded levels applied to the new points: GpuCageTemplate), then the camera steps and the UV tangents run on the
// GPU. Same settings as the CPU path, so both agree to float rounding. False (out untouched or partial: the caller
// resets it) when the GPU path cannot run.
bool TessellateAdaptiveSubdivGpu(RtSubdivCage const &cage, RtSubdivCamera const &cam, uint64_t cageKey,
                                 RtSubdivDiced &out)
{
    if (!cam.gpu || cage.Empty() || !cam.Valid()) return false;
    rs::DiceSettings const ds = MakeDiceSettings(cam);
    if (!rt_subdiv_gpu_has_cage(cam.gpu, cageKey)) {
        uint64_t const topoKey = CageTopologyKey(cage, ds);
        uint64_t const pointsKey = HashVec(0x84222325CBF29CE4ULL, cage.points);
        std::shared_ptr<GpuCageTemplate> tpl = FindCageTemplate(topoKey);
        std::vector<float> fresh;  // the new points' values through tpl's recorded levels
        if (tpl && tpl->pointsKey != pointsKey && !tpl->ops.Empty()) {
            std::vector<rs::Vec3> ctrl;
            ctrl.reserve(cage.points.size());
            for (GfVec3f const &p : cage.points) ctrl.push_back(rs::Vec3{p[0], p[1], p[2]});
            if (!rs::RefreshGpuCagePositions(tpl->gc, tpl->ops, ctrl, fresh)) {
                fresh.clear();
                tpl = nullptr;  // rebuilt below
            }
        } else if (tpl && tpl->pointsKey != pointsKey) {
            // seen before with other points: it animates. Rebuild once, recording the levels' weights.
            auto rec = std::make_shared<GpuCageTemplate>();
            std::string err;
            if (!rs::BuildGpuCage(MakeControlMesh(cage), ds, rec->gc, &err, &rec->ops) || rec->gc.numFaces == 0)
                return false;
            rec->pointsKey = pointsKey;
            StoreCageTemplate(topoKey, rec);
            tpl = rec;
        }
        if (!tpl) {
            auto fst = std::make_shared<GpuCageTemplate>();
            std::string err;
            if (!rs::BuildGpuCage(MakeControlMesh(cage), ds, fst->gc, &err) || fst->gc.numFaces == 0) return false;
            fst->pointsKey = pointsKey;
            StoreCageTemplate(topoKey, fst);
            tpl = fst;
        }
        rs::GpuCage const &gc = tpl->gc;
        std::vector<float> const &values = fresh.empty() ? gc.values : fresh;
        RtSubdivGpuCageDesc cd{};
        cd.words = gc.words.data();
        cd.word_count = uint32_t(gc.words.size());
        cd.values = values.data();
        cd.value_count = uint32_t(values.size());
        uint32_t const counts[9] = {gc.numVerts, gc.numFaces, gc.numEdges, gc.numUvVerts, gc.numUvEdges,
                                    gc.numCornerSlots, gc.numEdgeSlots, gc.hasUv ? 1u : 0u,
                                    uint32_t(std::max(gc.baseLevels, 0))};
        static_assert(sizeof(cd.counts) == sizeof(counts), "RtSubdivGpuCageDesc::counts");
        std::memcpy(cd.counts, counts, sizeof(counts));
        cd.uv_value_offset = gc.uvValueOffset;
        static_assert(sizeof(cd.offsets) == sizeof(uint32_t) * rs::GpuCage::kSections, "RtSubdivGpuCageDesc::offsets");
        std::memcpy(cd.offsets, gc.offsets.data(), sizeof(cd.offsets));
        if (!rt_subdiv_gpu_set_cage(cam.gpu, cageKey, &cd)) return false;
    }
    rs::DiceCamera const dc = MakeDiceCamera(cam);
    RtSubdivGpuDiceDesc dd{};
    dd.max_triangles = uint64_t(ds.maxTriangles);
    dd.eye[0] = dc.eye.x;
    dd.eye[1] = dc.eye.y;
    dd.eye[2] = dc.eye.z;
    for (size_t i = 0; i < 16; ++i) dd.world_to_clip[i] = dc.worldToClip[i];
    dd.has_frustum = dc.hasFrustum ? 1u : 0u;
    dd.orthographic = dc.orthographic ? 1u : 0u;
    dd.pixels_per_radian = dc.pixelsPerRadian;
    dd.pixels_per_unit = dc.pixelsPerUnit;
    dd.near_clip = dc.nearClip;
    dd.target_edge_px = ds.targetEdgePx;
    dd.offscreen_edge_px = ds.offscreenEdgePx;
    dd.frustum_margin_ndc = ds.frustumMarginNdc;
    dd.min_edge_segments = ds.minEdgeSegments;
    dd.max_edge_segments = ds.maxEdgeSegments;
    RtSubdivGpuDiceResult res{};
    if (!rt_subdiv_gpu_dice(cam.gpu, cageKey, &dd, &res) || res.triangle_count == 0 || res.vertex_count == 0)
        return false;
    size_t const nv = res.vertex_count, nt = res.triangle_count;
    std::vector<float> packed(nv * RT_SUBDIV_GPU_VERTEX_FLOATS);
    out.indices.resize(nt * 3);
    out.faceOfTri.resize(nt);
    out.geoOfVertex.resize(nv);
    if (!rt_subdiv_gpu_take(cam.gpu, packed.data(), out.indices.data(), out.faceOfTri.data(), out.geoOfVertex.data(),
                            res.vertex_count, res.triangle_count))
        return false;
    out.vertices.resize(nv);
    for (size_t i = 0; i < nv; ++i) {
        float const *g = &packed[i * RT_SUBDIV_GPU_VERTEX_FLOATS];
        RtHostVertex v;
        for (int k = 0; k < 3; ++k) {
            v.pos[k] = g[0 + k];
            v.normal[k] = g[3 + k];
        }
        for (int k = 0; k < 4; ++k) v.tangent[k] = g[6 + k];
        v.uv[0] = g[10];
        v.uv[1] = g[11];
        out.vertices[i] = RtPackGpuVertex(v);
    }
    out.geoCount = res.geo_count;
    out.onGpu = true;
    out.stats.baseLevels = int(res.base_levels);
    out.stats.baseQuads = res.base_quads;
    out.stats.triangles = nt;
    out.stats.vertices = nv;
    out.stats.scale = res.scale;
    out.stats.capped = res.capped != 0;
    out.stats.overBudget = res.over_budget != 0;
    return true;
}

}  // namespace

bool TessellateAdaptiveSubdiv(RtSubdivCage const &cage, RtSubdivCamera const &cam, std::vector<RtGpuVertex> &outVerts,
                              std::vector<uint32_t> &outIndices, std::vector<uint32_t> &outFaceOfTri,
                              RtSubdivStats *stats, std::vector<uint32_t> *outGeoOfVertex, uint32_t *outGeoCount)
{
    outVerts.clear();
    outIndices.clear();
    outFaceOfTri.clear();
    if (outGeoOfVertex) outGeoOfVertex->clear();
    if (outGeoCount) *outGeoCount = 0;
    if (stats) *stats = RtSubdivStats{};
    if (cage.Empty() || !cam.Valid()) return false;

    rs::ControlMesh const cm = MakeControlMesh(cage);
    rs::DiceCamera const dc = MakeDiceCamera(cam);
    rs::DiceSettings const ds = MakeDiceSettings(cam);

    rs::DicedMesh dm;
    std::string err;
    if (!rs::DiceAdaptive(cm, dc, ds, dm, &err) || dm.indices.empty()) return false;

    size_t const nv = dm.positions.size();
    DicedVertices(dm, outVerts);

    outIndices = std::move(dm.indices);
    outFaceOfTri = std::move(dm.faceOfTri);
    if (outGeoOfVertex && dm.geoOfVertex.size() == nv) *outGeoOfVertex = std::move(dm.geoOfVertex);
    if (outGeoCount && outGeoOfVertex && outGeoOfVertex->size() == nv) *outGeoCount = dm.geoCount;
    if (stats) {
        stats->baseLevels = dm.stats.baseLevels;
        stats->baseQuads = dm.stats.baseQuads;
        stats->triangles = dm.stats.triangles;
        stats->vertices = dm.stats.vertices;
        stats->scale = dm.stats.scale;
        stats->capped = dm.stats.capped;
        stats->overBudget = dm.stats.overBudget;
    }
    return true;
}

bool RtDiceMeshForCamera(RtMeshData const &m, RtSubdivCamera const &worldCam, bool arrays)
{
    RtSubdivDiced &cache = m.subdivDiced;
    if (m.subdivCage.Empty() || !worldCam.Valid() || !CanDice(m)) {
        if (cache.key != 0) cache = RtSubdivDiced{};
        return false;
    }

    // The instance nearest the eye sets the density (all instances share the one diced BLAS).
    std::vector<GfMatrix4d> const mats = m.Matrices();
    size_t best = 0;
    double bestD = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < mats.size(); ++i) {
        double const d2 = (mats[i].ExtractTranslation() - worldCam.eyePos).GetLengthSq();
        if (d2 < bestD) {
            bestD = d2;
            best = i;
        }
    }
    GfMatrix4d const &toWorld = mats[best];
    double det = 0.0;
    GfMatrix4d const toObject = toWorld.GetInverse(&det);
    double const det3 = std::fabs(toWorld.GetDeterminant3());
    if (!(std::fabs(det) > 1e-30) || !(det3 > 1e-30) || !std::isfinite(det3)) return false;
    double const scale = std::cbrt(det3);  // object -> world length scale (exact for uniform scale)

    RtSubdivCamera oc = worldCam;
    oc.eyePos = toObject.Transform(worldCam.eyePos);
    oc.viewProj = toWorld * worldCam.viewProj;  // object -> world -> clip (row vectors)
    oc.hasFrustum = worldCam.hasFrustum && mats.size() == 1;
    oc.pixelsPerUnit = float(double(worldCam.pixelsPerUnit) * scale);
    oc.nearClip = float(double(worldCam.nearClip) / scale);

    // Cache key: FNV-1a over everything the dicing reads (the eye quantised to 0.1 mm of object space).
    uint64_t h = 1469598103934665603ULL;
    auto mix = [&h](uint64_t x) {
        for (int b = 0; b < 8; ++b) {
            h ^= (x >> (8 * b)) & 0xFFu;
            h *= 1099511628211ULL;
        }
    };
    mix(m.geomVersion);
    for (int i = 0; i < 3; ++i) mix(uint64_t(int64_t(std::llround(oc.eyePos[i] * 1e4))));
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) mix(Bits(float(oc.viewProj[r][c])));
    mix(Bits(oc.pixelsPerRadian));
    mix(Bits(oc.pixelsPerUnit));
    mix(Bits(oc.nearClip));
    mix(Bits(oc.targetEdgePx));
    mix(Bits(oc.offscreenEdgePx));
    mix(uint64_t(oc.maxTriangles));
    mix(uint64_t(oc.maxBaseLevels));
    mix((oc.hasFrustum ? 1u : 0u) | (oc.orthographic ? 2u : 0u) | (oc.gpu ? 4u : 0u));
    if (h == 0) h = 1;
    bool const same = cache.key == h && cache.geomVersion == m.geomVersion && cache.Valid();
    if (same && !(arrays && cache.gone)) return true;
    uint32_t const version = same ? cache.version : 0;
    // the camera moved on: what was diced for where it stood goes before the next is made (a moving camera never comes back
    // to it, and the engine's dicer holds the refined cage)
    cache = RtSubdivDiced{};

    RtSubdivDiced next;
    bool diced = false;
    if (oc.gpu) {
        // Luna rank 15: the engine's GPU dicer; the refined cage it holds is keyed by everything step 1 reads
        // (geomVersion is unique per geometry, the cap and the level limit choose the base levels)
        uint64_t ck = 1469598103934665603ULL;
        for (uint64_t x : {uint64_t(m.geomVersion), uint64_t(std::max<size_t>(oc.maxTriangles, 2)),
                           uint64_t(std::max(oc.maxBaseLevels, 1))}) {
            for (int b = 0; b < 8; ++b) {
                ck ^= (x >> (8 * b)) & 0xFFu;
                ck *= 1099511628211ULL;
            }
        }
        diced = TessellateAdaptiveSubdivGpu(m.subdivCage, oc, ck, next);
        if (!diced) next = RtSubdivDiced{};  // the CPU path below (DiceAdaptive)
    }
    if (!diced && !TessellateAdaptiveSubdiv(m.subdivCage, oc, next.vertices, next.indices, next.faceOfTri,
                                            &next.stats, &next.geoOfVertex, &next.geoCount))
        return false;
    next.key = h;
    next.geomVersion = m.geomVersion;
    next.version = version != 0 ? version : ++gMeshCounter;
    cache = std::move(next);
    return true;
}

HdRostrumRTCurves::~HdRostrumRTCurves()
{
    std::lock_guard<std::mutex> g(_scene->lock);
    _scene->meshes.erase(GetId());
}

TfTokenVector const &HdRostrumRTCurves::GetBuiltinPrimvarNames() const
{
    static TfTokenVector names;
    return names;
}

void HdRostrumRTCurves::Sync(HdSceneDelegate *sd, HdRenderParam *, HdDirtyBits *bits, TfToken const &)
{
    RtSyncTimes::Span const timed(_scene->curveTimes);
    SdfPath const &id = GetId();
    if (*bits & HdChangeTracker::DirtyMaterialId) SetMaterialId(sd->GetMaterialId(id));

    // Only where it is changed: its strands are not read (nor held here any more).
    HdDirtyBits const placeOnly = HdChangeTracker::DirtyTransform | HdChangeTracker::DirtyExtent | HdChangeTracker::Varying;
    if ((*bits & HdChangeTracker::DirtyTransform) && !(*bits & ~placeOnly)) {
        std::lock_guard<std::mutex> g(_scene->lock);
        auto const held = _scene->meshes.find(id);
        if (held != _scene->meshes.end() && held->second.IsCurves()) {
            RtMeshData &m = held->second;
            m.xform = sd->GetTransform(id);
            SampleShutterXforms(sd, id, m);
            m.xformVersion = ++gMeshCounter;
            *bits = HdChangeTracker::Clean;
            return;
        }
    }

    HdBasisCurvesTopology topo = GetBasisCurvesTopology(sd);
    VtVec3fArray points = sd->Get(id, HdTokens->points).GetWithDefault<VtVec3fArray>();
    Primvar widthsPv = FindPrimvar(sd, id, HdTokens->widths);
    VtIntArray const &counts = topo.GetCurveVertexCounts();

    // Only the points changed (hair on a body that is posed or plays): the strands' colours and custom primvars stay as
    // they are, here and in the engine. Reading, laying out and sending them again was most of a posed groom's sync.
    // Standard: Hydra's own dirty bits; Storm sends the points' buffer alone.
    HdDirtyBits const pointsOnly = HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyExtent | HdChangeTracker::Varying;
    if ((*bits & HdChangeTracker::DirtyPoints) && !(*bits & ~pointsOnly)) {
        RtStrands was;
        {
            std::lock_guard<std::mutex> g(_scene->lock);
            auto const held = _scene->meshes.find(id);
            if (held != _scene->meshes.end() && !held->second.hasMotion) was = held->second.strands;
        }
        _pointsMove = true;
        // (the first time a coloured groom's points move by themselves its colours are read once more, and kept)
        if (was.count > 0 && (was.white || was.colours.size() == size_t(was.count) * 2)) {
            auto now = std::make_shared<RtCurveSegments>();
            ExtractCurveSegments(topo, points, widthsPv, was.ribbon, nullptr, *now);
            if (now->size() == was.count && !was.colours.empty())
                InParts(now->size(), 16384, [&](size_t from, size_t to) {
                    for (size_t i = from; i < to; ++i) {
                        (*now)[i].color0 = was.colours[i * 2];
                        (*now)[i].color1 = was.colours[i * 2 + 1];
                    }
                });
            RtStrands is = StrandsOf(*now);
            // the same strands (else a segment came or went, and nothing can be taken over)
            if (is.count == was.count && is.order == was.order) {
                std::lock_guard<std::mutex> g(_scene->lock);
                RtMeshData &m = _scene->meshes[id];
                if (is.all != was.all) {
                    if (m.strandsBase == 0) m.strandsBase = m.geomVersion;
                    is.colours = std::move(was.colours);
                    m.curveSegments = std::move(now);
                    m.geomVersion = ++gMeshCounter;
                    is.version = m.geomVersion;
                    m.strands = std::move(is);
                }
                *bits = HdChangeTracker::Clean;
                return;
            }
        }
    }

    // The strands' own colours: the groom's `rostrumColor` (core stage_items.cpp build_groom: groom_from's / Root
    // colour's per-strand or per-point colours, vertex) else a `displayColor` that varies over the curves (uniform = per
    // curve, vertex / varying = per point). They go in each segment's end colours (the curves' constant displayColor
    // turns white below, so hit.displayColor is the strand's colour), where a material's Attribute / Hair info › Colour
    // block reads them (material.cpp cycles_attribute -> SVM_OBJECT_INFO), as Cycles' Hydra hands the primvar to its
    // Attribute node; the solid raster view multiplies them in, as for a mesh's vertex colours.
    Primvar strandColor = FindPrimvar(sd, id, TfToken("rostrumColor"));
    bool const hasRostrumColor = !strandColor.value.IsEmpty() &&
        ((strandColor.value.IsHolding<VtVec3fArray>() && !strandColor.value.UncheckedGet<VtVec3fArray>().empty()) ||
         strandColor.value.IsHolding<GfVec3f>());
    if (!hasRostrumColor) strandColor = FindPrimvar(sd, id, HdTokens->displayColor);
    bool const strandColors = hasRostrumColor || Varies<GfVec3f>(strandColor);
    GfVec3f const constColor = Constant<GfVec3f>(sd, id, "displayColor", GfVec3f(0.6f, 0.6f, 0.6f));
    // varying values per curve (one per span boundary) are wanted per control point, so a varying
    // colour is read at the nearest span boundary (segments + 1 values on a nonperiodic curve)
    auto colourAt = [&](size_t curve, size_t first, int n, int j, size_t varyingFirst, int nVarying) {
        GfVec3f col = constColor;
        if (!strandColors) return col;
        if (strandColor.value.IsHolding<GfVec3f>()) return strandColor.value.UncheckedGet<GfVec3f>();
        if (strandColor.interp == HdInterpolationVarying && nVarying > 0 && n > 1) {
            int const k = std::clamp(int(std::lround(float(j) * float(nVarying - 1) / float(n - 1))), 0, nVarying - 1);
            Fetch(strandColor, int(curve), int(varyingFirst + size_t(k)), 0, &col);
        } else {
            Fetch(strandColor, int(curve), int(first + size_t(j)), int(first + size_t(j)), &col);
        }
        return col;
    };
    RtMeshData d;
    bool const ribbon = !FindPrimvar(sd, id, HdTokens->normals).value.IsEmpty();
    // the strands' colours per point (colourAt)
    std::vector<GfVec3f> pointColours;
    if (strandColors) {
        pointColours.assign(points.size(), constColor);
        CurveShape const shape(topo);
        std::vector<CurveStart> const starts = CurveStarts(shape, counts, points.size());
        InParts(starts.size() - 1, 1, [&](size_t from, size_t to) {
            for (size_t chunk = from; chunk < to; ++chunk)
                EachCurve(shape, counts, starts, chunk, [&](size_t c, int n, CurvePlan const &plan, size_t point, size_t varying) {
                    for (int j = 0; j < n && point + size_t(j) < points.size(); ++j)
                        pointColours[point + size_t(j)] = colourAt(c, point, n, j, varying, plan.varying);
                });
        });
    }
    CurveSources segSrcs;
    auto segments = std::make_shared<RtCurveSegments>();
    ExtractCurveSegments(topo, points, widthsPv, ribbon, strandColors ? &pointColours : nullptr, *segments,
                         &segSrcs);
    size_t const strands = segSrcs.empty() ? 0 : size_t(segments->back().basisStrand >> 2) + 1;
    d.strands = StrandsOf(*segments);
    if (_pointsMove && !d.strands.white) {
        d.strands.colours.resize(segments->size() * 2);
        InParts(segments->size(), 16384, [&](size_t from, size_t to) {
            for (size_t s = from; s < to; ++s) {
                d.strands.colours[s * 2] = (*segments)[s].color0;
                d.strands.colours[s * 2 + 1] = (*segments)[s].color1;
            }
        });
    }
    d.curveSegments = std::move(segments);
    // Custom primvars on curves (RT_PRIMVAR_*): one value a strand, or one at each segment's start and the strand's end,
    // only the floats it has. A float4 at both ends of every segment, for each of a groom's five, was 112 bytes a
    // segment: more than the segment, and held three times over.
    EachCustomPrimvar(sd, id, [&](RawCustomPrimvar &&rp) {
        size_t const rawCount = rp.rawF4.size() / 4;
        // (the strands' colours are in the segments)
        if (rawCount == 0 || (hasRostrumColor && rp.name == "rostrumColor")) return;
        RtMeshData::CustomPrimvar cp;
        cp.name = rp.name;
        cp.components = rp.components;
        if (rp.interp == HdInterpolationConstant) {
            cp.domain = RT_PRIMVAR_CONSTANT;
            cp.dataF4.assign(rp.rawF4.begin(), rp.rawF4.begin() + 4);
        } else {
            cp.domain = rp.interp == HdInterpolationUniform ? RT_PRIMVAR_CURVE_UNIFORM : RT_PRIMVAR_CURVE_VERTEX;
            cp.dataF4 = LayCurvePrimvar(*d.curveSegments, segSrcs, strands, rp);
        }
        if (!cp.dataF4.empty()) d.customPrimvars.push_back(std::move(cp));
    });
    // A groom's random numbers go by its curves (core stage_items.cpp strand_info); svm.slang works them out from the seed
    // by the strands counted here. A curve all on one spot has no strand: then they are sent.
    if (strands > 0 && size_t(segSrcs.back().curve) + 1 != strands) {
        auto const seeded = std::find_if(d.customPrimvars.begin(), d.customPrimvars.end(), [](RtMeshData::CustomPrimvar const &p) {
            return p.name == "rostrumStrandSeed" && p.dataF4.size() >= 4;
        });
        if (seeded != d.customPrimvars.end()) {
            uint64_t seed = 0;
            for (int k = 0; k < 4; ++k) seed |= uint64_t(seeded->dataF4[size_t(k)]) << (16 * k);
            RtMeshData::CustomPrimvar random;
            random.name = "rostrumRandom";
            random.components = 1;
            random.domain = RT_PRIMVAR_CURVE_UNIFORM;
            for (size_t s = 0; s < segSrcs.size(); ++s) {
                if (s > 0 && segSrcs[s].curve == segSrcs[s - 1].curve) continue;
                uint64_t h = seed;
                for (int b = 0; b < 8; ++b) h = (h ^ ((uint64_t(segSrcs[s].curve) >> (8 * b)) & 0xffu)) * 1099511628211ull;
                h ^= h >> 33;
                random.dataF4.push_back(float(double(h >> 11) / double(1ull << 53)));
            }
            random.dataF4.resize((random.dataF4.size() + 3) & ~size_t(3), 0.0f);
            d.customPrimvars.push_back(std::move(random));
        }
    }

    d.xform = sd->GetTransform(id);
    SampleShutterXforms(sd, id, d);
    d.visible = sd->GetVisible(id);
    d.isGuide = sd->GetRenderTag(id) == HdRenderTagTokens->guide;  // T-21: the render pass draws it only with guides on
    d.isHair = true;
    d.material = GetMaterialId();
    d.hydraPrimId = GetPrimId();
    // per-strand colours live in the segments (above): the constant is white, as a mesh with vertex colours
    d.hasVertexColor = strandColors;
    d.hasPrimColor = strandColors;
    d.displayColor = strandColors ? GfVec3f(1.0f, 1.0f, 1.0f) : constColor;

    ReadRayFlags(sd, id, d, false);
    d.geomVersion = ++gMeshCounter;
    d.xformVersion = d.geomVersion;
    d.strands.version = d.geomVersion;

    std::lock_guard<std::mutex> g(_scene->lock);
    RtMeshData &m = _scene->meshes[id];
    // the same strands: an engine that has them is not sent them again
    if (m.strands.count == d.strands.count && m.strands.all == d.strands.all && m.strands.version != 0)
        d.strands.version = m.strands.version;
    m = std::move(d);
    *bits = HdChangeTracker::Clean;
}

// --- UsdGeomPoints / HdPoints (snow, dust, sparks, particle emitters) ---
namespace {
struct UnitSphereTemplate {
    std::vector<GfVec3f> verts;
    std::vector<uint32_t> tris;
};

UnitSphereTemplate const &IcosahedronTemplate()
{
    static UnitSphereTemplate const t = [] {
        UnitSphereTemplate s;
        float const phi = 1.618033988749895f;
        float const invLen = 1.0f / std::sqrt(1.0f + phi * phi);
        float const a = invLen;
        float const b = phi * invLen;
        s.verts = {
            {-a, b, 0}, {a, b, 0}, {-a, -b, 0}, {a, -b, 0},
            {0, -a, b}, {0, a, b}, {0, -a, -b}, {0, a, -b},
            {b, 0, -a}, {b, 0, a}, {-b, 0, -a}, {-b, 0, a},
        };
        s.tris = {
            0, 11, 5,  0, 5, 1,   0, 1, 7,   0, 7, 10,  0, 10, 11,
            1, 5, 9,   5, 11, 4,  11, 10, 2, 10, 7, 6,  7, 1, 8,
            3, 9, 4,   3, 4, 2,   3, 2, 6,   3, 6, 8,   3, 8, 9,
            4, 9, 5,   2, 4, 11,  6, 2, 10,  8, 6, 7,   9, 8, 1,
        };
        return s;
    }();
    return t;
}

UnitSphereTemplate const &OctahedronTemplate()
{
    static UnitSphereTemplate const t = [] {
        UnitSphereTemplate s;
        s.verts = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
        s.tris = {
            0, 2, 4,  4, 2, 1,  1, 2, 5,  5, 2, 0,
            4, 3, 0,  1, 3, 4,  5, 3, 1,  0, 3, 5,
        };
        return s;
    }();
    return t;
}
}  // namespace

HdRostrumRTPoints::~HdRostrumRTPoints()
{
    std::lock_guard<std::mutex> g(_scene->lock);
    _scene->meshes.erase(GetId());
}

TfTokenVector const &HdRostrumRTPoints::GetBuiltinPrimvarNames() const
{
    static TfTokenVector names;
    return names;
}

void HdRostrumRTPoints::Sync(HdSceneDelegate *sd, HdRenderParam *, HdDirtyBits *bits, TfToken const &)
{
    SdfPath const &id = GetId();
    if (*bits & HdChangeTracker::DirtyMaterialId) SetMaterialId(sd->GetMaterialId(id));

    VtVec3fArray points = sd->Get(id, HdTokens->points).GetWithDefault<VtVec3fArray>();
    Primvar widthsPv = FindPrimvar(sd, id, HdTokens->widths);
    Primvar colorPv = FindPrimvar(sd, id, HdTokens->displayColor);
    Primvar opacityPv = FindPrimvar(sd, id, HdTokens->displayOpacity);
    bool const colorVaries = Varies<GfVec3f>(colorPv);
    bool const opacityVaries = Varies<float>(opacityPv);
    bool const hasVertexColor = colorVaries || opacityVaries;
    GfVec3f const constColor = Constant<GfVec3f>(sd, id, "displayColor", GfVec3f(0.8f, 0.8f, 0.8f));

    VtVec3fArray velArr = sd->Get(id, TfToken("velocities")).GetWithDefault<VtVec3fArray>();
    bool hasVel = velArr.size() == points.size();
    if (hasVel) {
        bool anyVel = false;
        for (GfVec3f const &vv : velArr) {
            if (vv.GetLengthSq() > 1e-12f) { anyVel = true; break; }
        }
        hasVel = anyVel;
    }
    VtVec3fArray accArr = hasVel ? sd->Get(id, TfToken("accelerations")).GetWithDefault<VtVec3fArray>() : VtVec3fArray{};
    bool const hasAcc = hasVel && accArr.size() == points.size();

    std::vector<RawCustomPrimvar> rawCustomPvs;
    CollectCustomPrimvars(sd, id, rawCustomPvs);

    // Choose icosahedron (smoother) up to 20k points, octahedron above for speed/memory.
    UnitSphereTemplate const &tmpl = points.size() <= 20000 ? IcosahedronTemplate() : OctahedronTemplate();
    size_t const nvT = tmpl.verts.size();
    size_t const ntT = tmpl.tris.size() / 3;
    constexpr float kInvTwoPi = 0.15915494309189533577f;
    constexpr float kInvPi = 0.31830988618379067154f;

    RtMeshData d;
    d.vertices.reserve(points.size() * nvT);
    d.indices.reserve(points.size() * tmpl.tris.size());
    d.vertexPoint.reserve(points.size() * nvT);
    d.faceOfTri.reserve(points.size() * ntT);
    if (hasVel) d.vertexVelocities.reserve(points.size() * nvT);
    if (hasAcc) d.vertexAccelerations.reserve(points.size() * nvT);

    std::vector<uint32_t> keptPointIdx;
    keptPointIdx.reserve(points.size() * nvT);

    for (size_t i = 0; i < points.size(); ++i) {
        float w = 0.01f;  // 1 cm default diameter when widths unauthored
        Fetch(widthsPv, int(i), int(i), int(i), &w);
        float const r = std::max(w * 0.5f, 0.0f);
        if (!(r > 0.0f)) continue;
        GfVec3f const &c = points[i];
        GfVec3f col = constColor;
        float alpha = 1.0f;
        if (colorVaries) Fetch(colorPv, int(i), int(i), int(i), &col);
        if (opacityVaries) Fetch(opacityPv, int(i), int(i), int(i), &alpha);
        uint32_t const baseV = uint32_t(d.vertices.size());
        for (size_t vi = 0; vi < nvT; ++vi) {
            GfVec3f const &n = tmpl.verts[vi];
            RtHostVertex hv;
            hv.pos[0] = c[0] + n[0] * r;
            hv.pos[1] = c[1] + n[1] * r;
            hv.pos[2] = c[2] + n[2] * r;
            hv.normal[0] = n[0];
            hv.normal[1] = n[1];
            hv.normal[2] = n[2];
            hv.uv[0] = 0.5f + std::atan2(n[2], n[0]) * kInvTwoPi;
            hv.uv[1] = 0.5f - std::asin(std::clamp(n[1], -1.0f, 1.0f)) * kInvPi;
            GfVec3f const t = AnyPerpendicular(n);
            hv.tangent[0] = t[0];
            hv.tangent[1] = t[1];
            hv.tangent[2] = t[2];
            hv.tangent[3] = 1.0f;
            if (hasVertexColor) {
                hv.color[0] = col[0];
                hv.color[1] = col[1];
                hv.color[2] = col[2];
                hv.color[3] = alpha;
            }
            d.vertices.push_back(RtPackGpuVertex(hv));
            d.vertexPoint.push_back(uint32_t(i));
            keptPointIdx.push_back(uint32_t(i));
            if (hasVel) d.vertexVelocities.push_back(velArr[i]);
            if (hasAcc) d.vertexAccelerations.push_back(accArr[i]);
        }
        for (uint32_t ti : tmpl.tris) d.indices.push_back(baseV + ti);
        for (size_t fi = 0; fi < ntT; ++fi) d.faceOfTri.push_back(uint32_t(i));
    }

    // Remap custom primvars (Constant, Vertex/Varying per point -> vertex, Uniform -> triangle).
    for (auto const &rp : rawCustomPvs) {
        size_t const rawCount = rp.rawF4.size() / 4;
        if (rawCount == 0) continue;
        RtMeshData::CustomPrimvar cp;
        cp.name = rp.name;
        cp.components = rp.components;
        if (rp.interp == HdInterpolationConstant) {
            cp.domain = RT_PRIMVAR_CONSTANT;
            cp.dataF4.assign(rp.rawF4.begin(), rp.rawF4.begin() + 4);
        } else if (rp.interp == HdInterpolationUniform) {
            cp.domain = RT_PRIMVAR_TRIANGLE;
            cp.dataF4.reserve(d.faceOfTri.size() * 4);
            for (uint32_t f : d.faceOfTri) {
                size_t const idx = (f < rawCount ? size_t(f) : 0) * 4;
                cp.dataF4.insert(cp.dataF4.end(), rp.rawF4.begin() + idx, rp.rawF4.begin() + idx + 4);
            }
        } else {
            cp.domain = RT_PRIMVAR_VERTEX;
            cp.dataF4.reserve(keptPointIdx.size() * 4);
            for (uint32_t pi : keptPointIdx) {
                size_t const idx = (pi < rawCount ? size_t(pi) : 0) * 4;
                cp.dataF4.insert(cp.dataF4.end(), rp.rawF4.begin() + idx, rp.rawF4.begin() + idx + 4);
            }
        }
        if (!cp.dataF4.empty()) d.customPrimvars.push_back(std::move(cp));
    }

    d.pointCount = points.size();
    d.xform = sd->GetTransform(id);
    SampleShutterXforms(sd, id, d);
    d.visible = sd->GetVisible(id);
    d.isGuide = sd->GetRenderTag(id) == HdRenderTagTokens->guide;
    d.isHair = false;
    d.material = GetMaterialId();
    d.hydraPrimId = GetPrimId();
    d.hasVertexColor = hasVertexColor;
    d.hasPrimColor = colorVaries;
    d.displayColor = hasVertexColor ? GfVec3f(1.0f, 1.0f, 1.0f) : constColor;
    ReadRayFlags(sd, id, d, true);

    _UpdateInstancer(sd, bits);
    HdInstancer::_SyncInstancerAndParents(sd->GetRenderIndex(), GetInstancerId());
    if (!GetInstancerId().IsEmpty()) {
        if (auto *inst = static_cast<HdRostrumRTInstancer *>(sd->GetRenderIndex().GetInstancer(GetInstancerId()))) {
            for (GfMatrix4d const &m : inst->ComputeInstanceTransforms(id)) d.instances.push_back(d.xform * m);
            if (d.instances.empty()) d.visible = false;
            d.places = inst->InstancePlaces(id);
        }
    }

    d.geomVersion = ++gMeshCounter;
    d.xformVersion = d.geomVersion;

    std::lock_guard<std::mutex> g(_scene->lock);
    if (auto const was = _scene->meshes.find(id); was != _scene->meshes.end()) Follow(was->second, d, false);
    _scene->meshes[id] = std::move(d);
    *bits = HdChangeTracker::Clean;
}

PXR_NAMESPACE_CLOSE_SCOPE
