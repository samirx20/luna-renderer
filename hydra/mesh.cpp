#include "instancer.h"
#include "mesh_parts.h"
#include "mesh_source.h"
#include "places.h"
#include "prims.h"
#include "subdiv_adaptive.h"

#include <pxr/base/gf/range3f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/imaging/hd/basisCurvesTopology.h>
#include <pxr/imaging/hd/dataSourceTypeDefs.h>
#include <pxr/imaging/hd/meshTopology.h>
#include <pxr/imaging/hd/primOriginSchema.h>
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

using namespace rt_source;

namespace {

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

template <class T> T Constant(HdSceneDelegate *sd, SdfPath const &id, char const *name, T fallback)
{
    return ConstantOf(FindPrimvar(sd, id, TfToken(name)).value, fallback);
}

// The prim's own primvars, as Hydra holds them.
std::vector<NamedPrimvar> OwnPrimvars(HdSceneDelegate *sd, SdfPath const &id)
{
    std::vector<NamedPrimvar> own;
    for (int i = 0; i < HdInterpolationCount; ++i) {
        auto interp = HdInterpolation(i);
        if (interp == HdInterpolationInstance) continue;
        for (HdPrimvarDescriptor const &pd : sd->GetPrimvarDescriptors(id, interp))
            if (!IsBuiltinPrimvarName(pd.name)) own.push_back({pd.name.GetString(), {sd->Get(id, pd.name), interp}});
    }
    return own;
}

void CollectCustomPrimvars(HdSceneDelegate *sd, SdfPath const &id, std::vector<RawCustomPrimvar> &out)
{
    out.clear();
    for (NamedPrimvar const &p : OwnPrimvars(sd, id)) {
        RawCustomPrimvar raw;
        if (!ReadPrimvarAsFloat4(p.pv.value, raw.components, raw.rawF4)) continue;
        raw.name = p.name;
        raw.interp = p.pv.interp;
        out.push_back(std::move(raw));
    }
}

static std::atomic<uint32_t> gMeshCounter{1};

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

// What the core made for this process's prims, at the address a render setting gives; null: it told none.
template <class T> T *Told(HdSceneDelegate *sd, char const *setting)
{
    VtValue const at = sd->GetRenderIndex().GetRenderDelegate()->GetRenderSetting(TfToken(setting));
    return at.IsHolding<uint64_t>() ? reinterpret_cast<T *>(uintptr_t(at.UncheckedGet<uint64_t>())) : nullptr;
}

// The clay a prim stands for (`primvars:rostrumClay`), null for any other mesh.
std::shared_ptr<rostrum_clay::Surface> ClayOf(HdSceneDelegate *sd, SdfPath const &id)
{
    VtValue const v = FindPrimvar(sd, id, TfToken(rostrum_clay::kPrimvar)).value;
    if (!v.IsHolding<VtUInt64Array>() || v.UncheckedGet<VtUInt64Array>().size() != 2) return nullptr;
    auto const *clays = Told<rostrum_clay::Surfaces const>(sd, rostrum_clay::kSetting);
    return clays ? clays->Find(v.UncheckedGet<VtUInt64Array>().cdata()[0]) : nullptr;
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
    if (!m.normalByPoint || m.VertexCount() == 0 || m.pointCount != np || normals.size() != np || m.IsCurves() ||
        m.vertexPoint.size() != m.VertexCount() || !m.vertexVelocities.empty() || !m.pointsT0.empty())
        return false;
    for (uint32_t p : m.vertexPoint)
        if (p >= np) return false;
    GfVec3f const *const P = points.cdata();
    GfVec3f const *const N = normals.cdata();
    auto const together = [&](uint32_t p, uint32_t q) {
        if (p == q) return true;
        if (p >= np || q >= np || P[p] != P[q]) return false;
        float const nn = N[p].GetLengthSq() * N[q].GetLengthSq(), d = GfDot(N[p], N[q]);
        return d >= 0.0f && d * d >= 0.99999f * nn;  // 0.18 degrees
    };
    for (auto const &[p, q] : m.joined)
        if (!together(p, q)) return false;
    if (m.indexPoint.empty()) return true;
    if (m.indexPoint.size() != m.indices.size()) return false;
    for (size_t i = 0; i < m.indices.size(); ++i)
        if (!together(m.indexPoint[i], m.vertexPoint[m.indices[i]])) return false;
    return true;
}

// The points a step moved are listed for the engine from the version it holds.
RtMeshData::Moves::Step &NextMove(RtMeshData &m)
{
    if (m.moves.base == 0) {
        m.moves.Clear();
        m.moves.base = m.geomVersion;
    }
    return m.moves.steps.emplace_back();
}

// The next frame of a bent or animated mesh, or an edit let go (CanMovePoints): each vertex's place and normal go to the
// engine, which writes them where the mesh lies and works out the tangents (rt_move_mesh_verts); the triangles, weld, UVs and
// other values stay. Arrays that are held here take them too, their tangents once something reads them
// (RtSettleTangents): an engine that has the mesh never does. Standard: a game engine's skinned mesh.
void MovePoints(RtMeshData &m, VtVec3fArray const &points, VtVec3fArray const &normals)
{
    GfVec3f const *const P = points.cdata();
    GfVec3f const *const N = normals.cdata();
    float const sign = m.normalsFlipped ? -1.0f : 1.0f;
    size_t const nv = m.VertexCount(), held = m.vertices.size();
    // (all of it: what was listed before and moved no UV is written over)
    auto &steps = m.moves.steps;
    steps.erase(std::remove_if(steps.begin(), steps.end(), [](auto const &s) { return !s.uvs; }), steps.end());
    RtMeshData::Moves::Step &now = NextMove(m);
    now.words.resize(nv * 4);
    for (size_t i = 0; i < nv; ++i) {
        uint32_t const p = m.vertexPoint[i];
        GfVec3f n = N[p] * sign;
        float const len = n.GetLength();
        n = len > 1e-12f ? n / len : GfVec3f(0, 1, 0);
        std::memcpy(&now.words[i * 4], P[p].data(), 3 * sizeof(float));
        now.words[i * 4 + 3] = RtOctEncodeSnorm16(n[0], n[1], n[2]);
        if (i >= held) continue;
        m.vertices[i].normalOct = now.words[i * 4 + 3];
        for (int k = 0; k < 3; ++k) m.vertices[i].pos[k] = P[p][k];
    }
    m.tangentsDue = held > 0;
    if (m.gone && nv) {
        GfRange3f box;
        for (uint32_t p : m.vertexPoint) box.UnionWith(P[p]);
        for (int c = 0; c < 3; ++c) m.goneBox[c] = box.GetMin()[c], m.goneBox[3 + c] = box.GetMax()[c];
    }
    m.goneNumber = 0;  // (the engine has other points than those it was made with)
    if (m.subdivCage.points.size() == points.size()) m.subdivCage.points.assign(points.cbegin(), points.cend());
    m.normalsT0.clear();
    m.normalsT1.clear();
    m.keep = true;
    std::vector<uint32_t>().swap(m.rowStart);  // (a stroke's: the next one makes them again)
    std::vector<uint32_t>().swap(m.rowVerts);
    m.geomVersion = ++gMeshCounter;
}

// A light / shadow linking set index (1..63, core/src/light_filter.cpp) -> its 64-bit mask; 0 (named by no
// linked light), negative or > 63 = 0 (matches the unlinked lights alone).
uint64_t LinkSetMask(int set)
{
    return set >= 1 && set <= 63 ? (1ULL << set) : 0;
}

// Rostrum ray visibility & matte flags (rostrumRayVisibility, rostrumMatte: 1 = holdout, 2 = shadow catcher) ->
// the 8-bit TLAS instance mask. No rostrumRayVisibility = every ray. Also the M3 §4 linking sets (rostrumLightSet,
// rostrumShadowBlocker) -> RtMeshData::lightMask / shadowLightMask; absent = 0 (the unlinked lights alone).
void ReadRayFlags(HdSceneDelegate *sd, SdfPath const &id, RtMeshData &d, bool readMatte)
{
    static TfToken const kRayVisibility("rostrumRayVisibility");
    static TfToken const kLightSet("rostrumLightSet");
    static TfToken const kShadowBlocker("rostrumShadowBlocker");
    int rays = 0x3F;
    bool holdout = false;
    d.lightMask = 0;
    d.shadowLightMask = 0;
    d.origin = id;
    if (auto si = sd->GetRenderIndex().GetTerminalSceneIndex()) {
        HdSceneIndexPrim prim = si->GetPrim(id);
        if (prim.dataSource) {
            if (HdPrimOriginSchema const from = HdPrimOriginSchema::GetFromParent(prim.dataSource))
                if (SdfPath const at = from.GetOriginPath(HdPrimOriginSchemaTokens->scenePath); !at.IsEmpty()) d.origin = at;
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
    to.tangentsDue = from.tangentsDue;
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
    to.joined = std::move(from.joined);
    to.pointCount = from.pointCount;
    to.normalsAuthored = from.normalsAuthored;
    to.normalsFlipped = from.normalsFlipped;
    to.rowStart = std::move(from.rowStart);
    to.rowVerts = std::move(from.rowVerts);
    to.moves = std::move(from.moves);  // same geomVersion: what the engine is still to be sent
    from.moves.Clear();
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
    list(cage.cornerSharpnesses);  // (its attributes are customPrimvars', above)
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

// Whether a camera's dicing can stand for the mesh: it carries position, normal, `st`, tangents and attributes
// (LayCageValues), so one with a uv1, vertex colour or clay mask keeps its plain triangulation.
bool CanDice(RtMeshData const &m)
{
    return !m.isHair && !m.hasUv1 && !m.hasVertexColor && m.maskShade.empty();
}

// `m`, just made, takes the place of `was`. `moved`: its points alone changed.
void Follow(RtMeshData const &was, RtMeshData &m, bool moved)
{
    m.keep = was.keep || (was.gone && moved);
    m.dragged = was.dragged;
    if (!was.gone || m.clay || !m.vertexVelocities.empty() || !m.pointsT0.empty() ||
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

namespace {

// Puts a prim's copies where its instancer has them; no copy, nothing to show. Its transform is read before.
void PlaceCopies(HdSceneDelegate *sd, SdfPath const &id, SdfPath const &instancer, RtMeshData &m)
{
    m.instances.clear();
    m.places.clear();
    m.tints.clear();
    m.prim = id;
    m.travels = -1;
    if (instancer.IsEmpty()) return;
    auto *inst = static_cast<HdRostrumRTInstancer *>(sd->GetRenderIndex().GetInstancer(instancer));
    if (!inst) return;
    for (GfMatrix4d const &at : inst->ComputeInstanceTransforms(id)) m.instances.push_back(m.xform * at);
    if (m.instances.empty()) m.visible = false;
    m.places = inst->InstancePlaces(id);
    m.tints = inst->InstanceTints(id);
}

// Whether a prim moved, or its copies did, and nothing else of it changed.
bool PlacesAlone(HdDirtyBits bits)
{
    HdDirtyBits const moved = HdChangeTracker::DirtyTransform | HdChangeTracker::DirtyInstancer | HdChangeTracker::DirtyInstanceIndex;
    return (bits & moved) && !(bits & ~(moved | HdChangeTracker::DirtyExtent | HdChangeTracker::Varying));
}

// Such a move of a prim held here: its shape is not read. False, nothing changed, when it comes or goes with it (the
// last copy went, the first came): what isn't shown isn't held, so it is read whole. The scene's lock is held.
bool PlaceAgain(HdSceneDelegate *sd, SdfPath const &id, SdfPath const &instancer, RtMeshData &m)
{
    RtMeshData to;
    to.xform = sd->GetTransform(id);
    to.visible = sd->GetVisible(id);
    PlaceCopies(sd, id, instancer, to);
    if (to.visible != m.visible) return false;
    m.xform = to.xform;
    m.instances = std::move(to.instances);
    m.places = std::move(to.places);
    m.tints = std::move(to.tints);
    m.travels = -1;
    m.xformVersion = ++gMeshCounter;
    return true;
}

}  // namespace

RtPlaces::RtPlaces(HdRenderIndex &index, RtScene &scene) : _scene(scene)
{
    std::lock_guard<std::mutex> g(scene.lock);
    for (auto &[path, m] : scene.meshes) {
        if (m.travels == 0 || !m.visible) continue;
        HdMatrixDataSourceHandle const place = RtPlaceOf(index, m.prim);
        HdRprim const *prim = m.instances.empty() ? nullptr : index.GetRprim(m.prim);
        auto *copies = prim ? static_cast<HdRostrumRTInstancer *>(index.GetInstancer(prim->GetInstancerId())) : nullptr;
        if (m.travels < 0) m.travels = place && (RtVaries(place) || (copies && copies->Travels())) ? 1 : 0;
        if (m.travels == 1 && (copies || m.instances.empty())) _meshes.push_back({&m, place, copies, m.xform, m.instances});
    }
    for (auto &[path, l] : scene.lights)
        if (l.travels && l.enabled && l.type != HdPrimTypeTokens->domeLight)
            if (HdMatrixDataSourceHandle const place = RtPlaceOf(index, path)) _lights.push_back({&l, place, l.xform});
}

void RtPlaces::At(float frames)
{
    std::lock_guard<std::mutex> g(_scene.lock);
    for (Mesh &t : _meshes) {
        GfMatrix4d const to = t.place->GetTypedValue(frames);
        if (!t.copies && to == t.mesh->xform) continue;  // (it moves in another part of the shot)
        t.mesh->xform = to;
        t.mesh->xformVersion = ++gMeshCounter;
        if (!t.copies) continue;
        t.mesh->instances.clear();
        for (GfMatrix4d const &at : t.copies->ComputeInstanceTransforms(t.mesh->prim, frames))
            t.mesh->instances.push_back(t.mesh->xform * at);
    }
    bool moved = false;
    for (Light &t : _lights) {
        GfMatrix4d const to = t.place->GetTypedValue(frames);
        if (to == t.light->xform) continue;
        RtPlaceLight(*t.light, to);
        moved = true;
    }
    if (moved) ++_scene.lightsVersion;
}

RtPlaces::~RtPlaces()
{
    std::lock_guard<std::mutex> g(_scene.lock);
    for (Mesh &t : _meshes) {
        if (!t.copies && t.xform == t.mesh->xform) continue;
        t.mesh->xform = t.xform;
        t.mesh->instances = std::move(t.instances);
        t.mesh->xformVersion = ++gMeshCounter;
    }
    bool moved = false;
    for (Light &t : _lights) {
        if (t.xform == t.light->xform) continue;
        RtPlaceLight(*t.light, t.xform);
        moved = true;
    }
    if (moved) ++_scene.lightsVersion;
}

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
        MeshSource src;
        src.counts = topo.GetFaceVertexCounts();
        src.indices = topo.GetFaceVertexIndices();
        src.holes = topo.GetHoleIndices();  // (the sculpt view's hidden face sets)
        src.flip = topo.GetOrientation() == HdTokens->leftHanded;
        src.points = sd->Get(id, HdTokens->points).GetWithDefault<VtVec3fArray>();
        src.normals = FindPrimvar(sd, id, HdTokens->normals);
        src.st = FindPrimvar(sd, id, TfToken("st"), true);
        src.st1 = FindSecondaryUv(sd, id);
        // Per-vertex colour only where displayColor / displayOpacity vary; a constant one stays the mesh's colour.
        src.color = FindPrimvar(sd, id, HdTokens->displayColor);
        src.opacity = FindPrimvar(sd, id, HdTokens->displayOpacity);
        // Clay sculpt mask shade (1 = unmasked): only Luna Raster's solid view reads it, per vertex.
        src.mask = FindPrimvar(sd, id, TfToken("rostrumMaskShade"));
        src.custom = OwnPrimvars(sd, id);
        src.Settle();
        VtVec3fArray const &points = src.points;
        Primvar const &normals = src.normals, &st = src.st;
        VtIntArray const &counts = src.counts, &idx = src.indices;
        bool const flip = src.flip;
        size_t const idxCount = idx.size();

        // the triangles and their welded vertices (mesh_source.h): made while the project opened, or now
        std::unique_ptr<MeshMade> made;
        if (Pool *const ahead = Told<Pool>(sd, kAheadSetting)) made = ahead->meshes.Take(src, "mesh");
        if (!made) {
            made = std::make_unique<MeshMade>();
            WeldMesh(src, *made);
        }
        made->d.customPrimvars = Customs(src.custom, made->laid, [&](NamedPrimvar const &p) { return LayMeshPrimvar(p, *made); });
        MoveGeom(made->d, d);
        Corners const corners = CornersOf(src, *made, d.faceOfTri);
        std::vector<uint32_t> const &kept = made->kept;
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
        if (src.holes.empty() && CanDice(d) && topo.GetScheme() == PxOsdOpenSubdivTokens->catmullClark && !counts.empty() && !points.empty()) {
            RtSubdivCage &cage = d.subdivCage;
            bool const cageUv = st.value.IsHolding<VtVec2fArray>() && !st.value.UncheckedGet<VtVec2fArray>().empty();
            cage.points.assign(points.cbegin(), points.cend());
            cage.faceVertexCounts.assign(counts.begin(), counts.end());
            cage.faceVertexIndices.reserve(idxCount);
            if (cageUv) cage.faceVaryingUv.reserve(idxCount);
            std::vector<std::vector<float>> raws;  // the attributes' own, those of a corner laid as the cage has its corners
            for (NamedPrimvar const &p : src.custom) {
                bool const corners = p.pv.interp == HdInterpolationFaceVarying;
                if (!corners && p.pv.interp != HdInterpolationVertex && p.pv.interp != HdInterpolationVarying) continue;
                RtSubdivCage::Values v;
                std::vector<float> raw;
                if (!ReadPrimvarAsFloat4(p.pv.value, v.components, raw) || raw.size() < 4) continue;
                v.name = p.name;
                v.corners = corners;
                raw.resize((corners ? idxCount : points.size()) * 4);
                if (!corners) v.f4 = std::move(raw), raw.clear();
                cage.values.push_back(std::move(v));
                raws.push_back(std::move(raw));
            }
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
                    for (size_t i = 0; i < raws.size(); ++i)
                        if (cage.values[i].corners) cage.values[i].f4.insert(cage.values[i].f4.end(), &raws[i][corner * 4], &raws[i][corner * 4] + 4);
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
    PlaceCopies(sd, id, GetInstancerId(), d);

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
    m.moves.Clear();
    // (read again after it was let go like this, it is what the engine has)
    if (!m.unwelded) m.geomVersion = ++gMeshCounter;
    m.unwelded = true;
}

void RtSettleTangents(RtMeshData &m)
{
    if (!m.tangentsDue) return;
    m.tangentsDue = false;
    std::vector<GfVec3f> normal(m.vertices.size()), sum(m.vertices.size(), GfVec3f(0.0f));
    for (size_t i = 0; i < normal.size(); ++i) RtOctDecodeSnorm16(m.vertices[i].normalOct, normal[i].data());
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
    for (size_t i = 0; i < normal.size(); ++i) {
        GfVec3f const T = TangentFrom(normal[i], sum[i]);
        m.vertices[i].tangentOctSign = (RtOctEncodeSnorm16(T[0], T[1], T[2]) & ~1u) | (m.vertices[i].tangentOctSign & 1u);
    }
}

void RtLetGoTriangles(RtMeshData &m, bool keepPoints, RtGivenMesh *to)
{
    m.tangentsDue = false;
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
    if (to) {  // (a vector that is moved keeps its place in memory)
        to->vertices = std::move(m.vertices);
        to->indices = std::move(m.indices);
    }
    drop(m.vertices);
    drop(m.uv1);
    m.joined.clear();
    if (keepPoints && m.indexPoint.size() == m.indices.size()) {
        for (size_t i = 0; i < m.indices.size(); ++i)
            if (uint32_t const q = m.vertexPoint[m.indices[i]]; q != m.indexPoint[i]) m.joined.emplace_back(m.indexPoint[i], q);
        std::sort(m.joined.begin(), m.joined.end());
        m.joined.erase(std::unique(m.joined.begin(), m.joined.end()), m.joined.end());
    }
    drop(m.indices);
    drop(m.indexPoint);
    drop(m.faceOfTri);
    drop(m.maskShade);
    drop(m.normalsT0);
    drop(m.normalsT1);
    drop(m.rowStart);
    drop(m.rowVerts);
    drop(m.customPrimvars);
    m.goneCage = !m.subdivCage.Empty();
    m.subdivCage = RtSubdivCage{};
    m.subdivDiced = RtSubdivDiced{};
    if (!keepPoints) drop(m.vertexPoint);
}

bool RtWriteMeshRows(RtMeshData &m, size_t rows, uint32_t const *spans, size_t spanCount, GfVec3f const *points,
                     GfVec3f const *normals, size_t rowCount, GfVec2f const *uvs)
{
    if (rows == 0 || m.pointCount != rows || !m.normalsAuthored || m.VertexCount() == 0 ||
        m.vertexPoint.size() != m.VertexCount() || m.IsCurves() || !spans || !points || !normals)
        return false;
    size_t total = 0;
    for (size_t r = 0; r < spanCount; ++r) {
        size_t const first = spans[2 * r], count = spans[2 * r + 1];
        if (count == 0 || first >= rows || count > rows - first) return false;
        total += count;
    }
    if (total != rowCount) return false;
    // no picture takes them: another view's mesh, or one that isn't drawn
    size_t waiting = 0;
    for (auto const &s : m.moves.steps) waiting += s.words.size();
    if (waiting > std::max(m.VertexCount() * 16, size_t(1) << 20)) return false;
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
    if (cage && uvs) return false;  // (a surface Luna divides itself has its UVs from the cage's own list)
    float const sign = m.normalsFlipped ? -1.0f : 1.0f;
    RtMeshData::Moves::Step &now = NextMove(m);
    now.uvs = uvs != nullptr;
    size_t k = 0;
    for (size_t r = 0; r < spanCount; ++r) {
        size_t const first = spans[2 * r], count = spans[2 * r + 1];
        for (size_t row = first; row < first + count; ++row, ++k) {
            GfVec3f const &P = points[k];
            GfVec3f N = normals[k] * sign;
            float const len = N.GetLength();
            N = len > 1e-12f ? N / len : GfVec3f(0, 1, 0);
            uint32_t const normalOct = RtOctEncodeSnorm16(N[0], N[1], N[2]);
            if (m.gone)
                for (int c = 0; c < 3; ++c) m.goneBox[c] = std::min(m.goneBox[c], P[c]), m.goneBox[3 + c] = std::max(m.goneBox[3 + c], P[c]);
            for (uint32_t i = m.rowStart[row]; i < m.rowStart[row + 1]; ++i) {
                uint32_t place[3];
                std::memcpy(place, P.data(), sizeof(place));
                now.at.push_back(m.rowVerts[i]);
                now.words.insert(now.words.end(), {place[0], place[1], place[2], normalOct});
                if (uvs) {
                    uint32_t uv[2];
                    std::memcpy(uv, uvs[k].data(), sizeof(uv));
                    now.words.insert(now.words.end(), uv, uv + 2);
                }
                if (m.gone) continue;
                RtGpuVertex &v = m.vertices[m.rowVerts[i]];
                v.pos[0] = P[0], v.pos[1] = P[1], v.pos[2] = P[2];
                v.normalOct = normalOct;
                if (uvs) v.uv0[0] = uvs[k][0], v.uv0[1] = uvs[k][1];
            }
            if (cage) m.subdivCage.points[row] = P;
        }
    }
    if (now.at.empty()) m.moves.steps.pop_back();  // (points of no triangle; a step that lists none is all of the mesh)
    // a drag moves the same points at each step: the last says all that the one before did
    if (size_t const n = m.moves.steps.size(); n > 1 && m.moves.steps[n - 2].uvs == m.moves.steps[n - 1].uvs && m.moves.steps[n - 2].at == m.moves.steps[n - 1].at)
        m.moves.steps.erase(m.moves.steps.end() - 2);
    m.goneNumber = 0;
    m.geomVersion = ++gMeshCounter;  // renderPass sends them; a camera dicing of the old cage is stale too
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

// The cage's attributes (RtSubdivCage::values) at the vertices of its dicing `d`, whose cage was refined `levels` times:
// straight across a face, one of more than four sides by way of its middle (Cycles interpolates a diced mesh's attributes
// so). A vertex the faces round it say different things of is as many (the same geometric point: displacing keeps it whole).
void LayCageValues(RtSubdivCage const &cage, std::vector<rs::DicePlace> const &places, int levels, RtSubdivDiced &d)
{
    constexpr uint32_t kNone = UINT32_MAX;
    size_t const nv = d.vertices.size(), points = cage.points.size();
    if (cage.values.empty() || levels < 1 || places.size() != nv) return;
    std::vector<int> const &counts = cage.faceVertexCounts, &index = cage.faceVertexIndices;
    std::vector<uint32_t> start(counts.size(), 0u), corner, faceAt;  // (the corners the refining kept, and their faces: RefineForDicing)
    for (size_t f = 0, k = 0; f < counts.size(); k += size_t(std::max(counts[f], 0)), ++f) {
        start[f] = uint32_t(k);
        size_t const n = size_t(std::max(counts[f], 0));
        if (n < 3 || k + n > index.size() ||
            std::any_of(index.begin() + k, index.begin() + k + n, [&](int p) { return p < 0 || size_t(p) >= points; }))
            continue;
        for (size_t j = 0; j < n; ++j) corner.push_back(uint32_t(k + j)), faceAt.push_back(uint32_t(f));
    }
    // the face `at` is on, `w` = how much of each of its corners
    auto weigh = [&](rs::DicePlace const &at, std::vector<float> &w) -> uint32_t {
        float u = at.u, v = at.v;
        uint32_t q = at.face;
        for (int l = 1; l < levels; ++l, q >>= 2) {
            float const a = 0.5f * u, b = 0.5f * v;
            switch (q & 3u) {
            case 0: u = a, v = b; break;
            case 1: u = 1.0f - b, v = a; break;
            case 2: u = 1.0f - a, v = 1.0f - b; break;
            default: u = b, v = 1.0f - a; break;
            }
        }
        if (q >= corner.size()) return kNone;
        uint32_t const f = faceAt[q], n = uint32_t(counts[f]), k = corner[q] - start[f];
        w.assign(n, u * v / float(n));
        float const next = 0.5f * u * (1.0f - v), last = 0.5f * (1.0f - u) * v;
        w[k] += (1.0f - u) * (1.0f - v) + next + last;
        w[(k + 1) % n] += next;
        w[(k + n - 1) % n] += last;
        return f;
    };
    auto valueAt = [&](RtSubdivCage::Values const &c, uint32_t f, std::vector<float> const &w, float *to) {
        std::fill_n(to, 4, 0.0f);
        for (size_t k = 0; k < w.size(); ++k) {
            if (w[k] == 0.0f) continue;
            size_t const from = c.corners ? size_t(start[f]) + k : size_t(index[start[f] + k]);
            for (int i = 0; i < 4; ++i) to[i] += w[k] * c.f4[from * 4 + i];
        }
    };

    std::vector<size_t> apart;  // those that say more than one thing at some point
    for (RtSubdivCage::Values const &c : cage.values) {
        if (c.f4.size() != (c.corners ? index.size() : points) * 4) continue;
        d.values.push_back({c.name, c.components, c.corners, {}});
        d.values.back().f4.resize(nv * 4);
    }
    std::vector<RtSubdivCage::Values const *> from;
    for (RtSubdivCage::Values const &own : d.values)
        from.push_back(&*std::find_if(cage.values.begin(), cage.values.end(), [&](RtSubdivCage::Values const &c) { return c.name == own.name; }));
    for (size_t i = 0; i < from.size(); ++i) {
        if (!from[i]->corners) continue;
        std::vector<uint32_t> first(points, kNone);
        for (uint32_t c : corner) {
            uint32_t &f = first[size_t(index[c])];
            if (f == kNone) f = c;
            if (std::equal(&from[i]->f4[size_t(c) * 4], &from[i]->f4[size_t(c) * 4] + 4, &from[i]->f4[size_t(f) * 4])) continue;
            apart.push_back(i);
            break;
        }
    }
    std::vector<uint32_t> own(nv, kNone);  // the face each vertex's values are read on
    InParts(nv, 16384, [&](size_t begin, size_t end) {
        std::vector<float> w;
        for (size_t v = begin; v < end; ++v) {
            if ((own[v] = weigh(places[v], w)) == kNone) continue;
            for (size_t i = 0; i < from.size(); ++i) valueAt(*from[i], own[v], w, &d.values[i].f4[v * 4]);
        }
    });
    if (apart.empty()) return;
    std::vector<uint32_t> next(nv, kNone);  // a vertex's next copy
    std::vector<float> w, there, here(apart.size() * 4);
    for (size_t i = 0; i < d.indices.size(); ++i) {
        uint32_t const v = d.indices[i], g = d.faceOfTri[i / 3];
        if (own[v] == g || own[v] == kNone) continue;
        // (on the edge or the point both faces have: the same share of its ends)
        uint32_t const f = weigh(places[v], w);
        there.assign(size_t(counts[g]), 0.0f);
        bool met = true;
        for (size_t k = 0; met && k < w.size(); ++k) {
            if (w[k] == 0.0f) continue;
            auto const begin = index.begin() + start[g], end = begin + counts[g];
            auto const at = std::find(begin, end, index[start[f] + k]);
            met = at != end;
            if (met) there[size_t(at - begin)] += w[k];
        }
        if (!met) continue;
        for (size_t a = 0; a < apart.size(); ++a) valueAt(*from[apart[a]], g, there, &here[a * 4]);
        uint32_t at = v, last = v;
        for (; at != kNone; last = at, at = next[at]) {
            bool same = true;
            for (size_t a = 0; same && a < apart.size(); ++a)
                same = std::equal(&here[a * 4], &here[a * 4] + 4, &d.values[apart[a]].f4[size_t(at) * 4]);
            if (same) break;
        }
        if (at == kNone) {
            at = uint32_t(d.vertices.size());
            next[last] = at;
            next.push_back(kNone);
            d.vertices.push_back(RtGpuVertex(d.vertices[v]));
            if (v < d.geoOfVertex.size()) d.geoOfVertex.push_back(uint32_t(d.geoOfVertex[v]));
            for (RtSubdivCage::Values &c : d.values) {
                float const as[4] = {c.f4[size_t(v) * 4], c.f4[size_t(v) * 4 + 1], c.f4[size_t(v) * 4 + 2], c.f4[size_t(v) * 4 + 3]};
                c.f4.insert(c.f4.end(), as, as + 4);
            }
            for (size_t a = 0; a < apart.size(); ++a)
                std::copy_n(&here[a * 4], 4, &d.values[apart[a]].f4[size_t(at) * 4]);
        }
        d.indices[i] = at;
    }
    d.stats.vertices = d.vertices.size();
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
// host RAM the kept cages may take (a hero mesh at the 2 M-triangle cap is tens of MB); the oldest go first. The core's
// budget sets it (SetCagesMost).
size_t gCageTplMost = size_t(512) << 20;

// (the lock held) the oldest let go down to `most`, all but the last `keep`
void TrimCageTemplates(size_t most, size_t keep)
{
    while (gCageTplBytes > most && gCageTplOrder.size() > keep) {
        auto const o = gCageTpl.find(gCageTplOrder.front());
        gCageTplOrder.erase(gCageTplOrder.begin());
        if (o == gCageTpl.end()) continue;
        gCageTplBytes -= std::min(gCageTplBytes, o->second->bytes);
        gCageTpl.erase(o);
    }
}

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
    TrimCageTemplates(gCageTplMost, 1);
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
    std::vector<rs::DicePlace> places(nv);
    if (!rt_subdiv_gpu_take(cam.gpu, packed.data(), out.indices.data(), out.faceOfTri.data(), out.geoOfVertex.data(),
                            reinterpret_cast<uint32_t *>(places.data()), res.vertex_count, res.triangle_count))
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
    LayCageValues(cage, places, out.stats.baseLevels, out);
    return true;
}

// Dices `cage` for `cam` (both in the object's space) with rostrum_subdiv::DiceAdaptive: welded vertices (position, limit
// normal, `st`, tangent), counter-clockwise triangles, each one's authored face. False when the input is refused (`out`
// untouched): the plain triangulation stays.
bool TessellateAdaptiveSubdiv(RtSubdivCage const &cage, RtSubdivCamera const &cam, RtSubdivDiced &out)
{
    if (cage.Empty() || !cam.Valid()) return false;
    rs::DicedMesh dm;
    std::string err;
    if (!rs::DiceAdaptive(MakeControlMesh(cage), MakeDiceCamera(cam), MakeDiceSettings(cam), dm, &err) || dm.indices.empty()) return false;
    DicedVertices(dm, out.vertices);
    out.indices = std::move(dm.indices);
    out.faceOfTri = std::move(dm.faceOfTri);
    out.geoOfVertex = std::move(dm.geoOfVertex);
    out.geoCount = dm.geoCount;
    out.stats.baseLevels = dm.stats.baseLevels;
    out.stats.baseQuads = dm.stats.baseQuads;
    out.stats.triangles = dm.stats.triangles;
    out.stats.vertices = dm.stats.vertices;
    out.stats.scale = dm.stats.scale;
    out.stats.capped = dm.stats.capped;
    out.stats.overBudget = dm.stats.overBudget;
    LayCageValues(cage, dm.places, out.stats.baseLevels, out);
    return true;
}

}  // namespace

void SetCagesMost(size_t bytes)
{
    std::lock_guard<std::mutex> lock(gCageTplMutex);
    gCageTplMost = bytes;
    TrimCageTemplates(bytes, 0);
}

size_t CagesHeld()
{
    std::lock_guard<std::mutex> lock(gCageTplMutex);
    return gCageTplBytes;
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
    if (!diced && !TessellateAdaptiveSubdiv(m.subdivCage, oc, next)) return false;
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

    // Only where it is changed, or where its copies are: its strands are not read (nor held here any more).
    _UpdateInstancer(sd, bits);
    HdInstancer::_SyncInstancerAndParents(sd->GetRenderIndex(), GetInstancerId());
    if (PlacesAlone(*bits)) {
        std::lock_guard<std::mutex> g(_scene->lock);
        auto const held = _scene->meshes.find(id);
        if (held != _scene->meshes.end() && held->second.IsCurves() && PlaceAgain(sd, id, GetInstancerId(), held->second)) {
            *bits = HdChangeTracker::Clean;
            return;
        }
    }

    CurveSource src;
    src.topo = GetBasisCurvesTopology(sd);
    src.points = sd->Get(id, HdTokens->points).GetWithDefault<VtVec3fArray>();
    src.widths = FindPrimvar(sd, id, HdTokens->widths);
    src.ribbon = !FindPrimvar(sd, id, HdTokens->normals).value.IsEmpty();
    src.Colour(FindPrimvar(sd, id, TfToken("rostrumColor")), FindPrimvar(sd, id, HdTokens->displayColor));
    bool const strandColors = !src.color.value.IsEmpty();

    // Only the points changed (hair on a body that is posed or plays): the strands' custom primvars stay as they are, here
    // and in the engine. Reading, laying out and sending them again was most of a posed groom's sync.
    // Standard: Hydra's own dirty bits; Storm sends the points' buffer alone.
    HdDirtyBits const pointsOnly = HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyExtent | HdChangeTracker::Varying;
    if ((*bits & HdChangeTracker::DirtyPoints) && !(*bits & ~pointsOnly)) {
        RtStrands was;
        {
            std::lock_guard<std::mutex> g(_scene->lock);
            auto const held = _scene->meshes.find(id);
            if (held != _scene->meshes.end()) was = held->second.strands;
        }
        if (was.count > 0) {
            CurvesMade now;
            CutCurves(src, &rt_pack_curves, &rt_drop_curves, now);
            RtStrands is = now.facts;
            // the same strands (else a segment came or went, and nothing can be taken over)
            if (is.count == was.count && is.order == was.order) {
                std::lock_guard<std::mutex> g(_scene->lock);
                RtMeshData &m = _scene->meshes[id];
                if (is.all != was.all) {
                    if (m.strandsBase == 0) m.strandsBase = m.geomVersion;
                    m.packedStrands = std::move(now.packed);
                    m.geomVersion = ++gMeshCounter;
                    is.version = m.geomVersion;
                    m.strands = is;
                }
                *bits = HdChangeTracker::Clean;
                return;
            }
        }
    }

    src.custom = OwnPrimvars(sd, id);
    src.RootUvs(FindPrimvar(sd, id, TfToken("st"), true));
    // the strands, and what is laid along them (mesh_source.h): made while the project opened, or now
    std::unique_ptr<CurvesMade> made;
    if (Pool *const ahead = Told<Pool>(sd, kAheadSetting)) made = ahead->curves.Take(src, "coat");
    if (!made || !made->packed || (made->sources.empty() && AlongStrands(src.custom, src.groomColor))) {
        made = std::make_unique<CurvesMade>();
        CutCurves(src, &rt_pack_curves, &rt_drop_curves, *made);
    }
    RtMeshData d;
    d.customPrimvars = Customs(src.custom, made->laid, [&](NamedPrimvar const &p) { return LayStrandPrimvar(p, src.groomColor, *made); });
    d.strands = made->facts;
    d.packedStrands = std::move(made->packed);
    // A groom's random numbers go by its curves (core stage_items.cpp strand_info); svm.slang works them out from the seed
    // by the strands counted here. A curve all on one spot has no strand: then they are sent.
    if (made->strands > 0 && !made->missed.empty()) {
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
            std::sort(made->missed.begin(), made->missed.end());
            size_t const curves = src.topo.GetCurveVertexCounts().size();
            for (size_t c = 0, gap = 0; c < curves; ++c) {
                if (gap < made->missed.size() && made->missed[gap] == c) {
                    ++gap;
                    continue;
                }
                uint64_t h = seed;
                for (int b = 0; b < 8; ++b) h = (h ^ ((uint64_t(c) >> (8 * b)) & 0xffu)) * 1099511628211ull;
                h ^= h >> 33;
                random.dataF4.push_back(float(double(h >> 11) / double(1ull << 53)));
            }
            random.dataF4.resize((random.dataF4.size() + 3) & ~size_t(3), 0.0f);
            d.customPrimvars.push_back(std::move(random));
        }
    }

    d.xform = sd->GetTransform(id);
    d.visible = sd->GetVisible(id);
    d.isGuide = sd->GetRenderTag(id) == HdRenderTagTokens->guide;  // T-21: the render pass draws it only with guides on
    d.isHair = true;
    d.material = GetMaterialId();
    d.hydraPrimId = GetPrimId();
    // per-strand colours live in the strands (CutCurves): the constant is white, as a mesh with vertex colours
    d.hasVertexColor = strandColors;
    d.hasPrimColor = strandColors;
    d.displayColor = strandColors ? GfVec3f(1.0f, 1.0f, 1.0f) : Constant<GfVec3f>(sd, id, "displayColor", GfVec3f(0.6f, 0.6f, 0.6f));

    ReadRayFlags(sd, id, d, false);
    PlaceCopies(sd, id, GetInstancerId(), d);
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

    // Moved, or its copies were: the spheres stay.
    _UpdateInstancer(sd, bits);
    HdInstancer::_SyncInstancerAndParents(sd->GetRenderIndex(), GetInstancerId());
    if (PlacesAlone(*bits)) {
        std::lock_guard<std::mutex> g(_scene->lock);
        auto const held = _scene->meshes.find(id);
        if (held != _scene->meshes.end() && PlaceAgain(sd, id, GetInstancerId(), held->second)) {
            *bits = HdChangeTracker::Clean;
            return;
        }
    }

    VtVec3fArray points = sd->Get(id, HdTokens->points).GetWithDefault<VtVec3fArray>();
    Primvar widthsPv = FindPrimvar(sd, id, HdTokens->widths);
    Primvar colorPv = FindPrimvar(sd, id, HdTokens->displayColor);
    Primvar opacityPv = FindPrimvar(sd, id, HdTokens->displayOpacity);
    bool const colorVaries = Varies<GfVec3f>(colorPv);
    bool const opacityVaries = Varies<float>(opacityPv);
    // (one opacity for all of them, a mist's, goes on their points too: Solid draws by it)
    float const constOpacity = Constant<float>(sd, id, "displayOpacity", 1.0f);
    bool const hasVertexColor = colorVaries || opacityVaries || constOpacity < 0.999f;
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
        float alpha = constOpacity;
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
    d.visible = sd->GetVisible(id);
    d.isGuide = sd->GetRenderTag(id) == HdRenderTagTokens->guide;
    d.isHair = false;
    d.material = GetMaterialId();
    d.hydraPrimId = GetPrimId();
    d.hasVertexColor = hasVertexColor;
    d.hasPrimColor = colorVaries;
    d.displayColor = hasVertexColor ? GfVec3f(1.0f, 1.0f, 1.0f) : constColor;
    ReadRayFlags(sd, id, d, true);

    PlaceCopies(sd, id, GetInstancerId(), d);

    d.geomVersion = ++gMeshCounter;
    d.xformVersion = d.geomVersion;

    std::lock_guard<std::mutex> g(_scene->lock);
    if (auto const was = _scene->meshes.find(id); was != _scene->meshes.end()) Follow(was->second, d, false);
    _scene->meshes[id] = std::move(d);
    *bits = HdChangeTracker::Clean;
}

PXR_NAMESPACE_CLOSE_SCOPE
