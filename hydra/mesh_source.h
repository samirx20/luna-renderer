// What a big mesh's and a coat's Sync (mesh.cpp) make out of the prim's arrays alone, apart from Hydra: the arrays
// (`MeshSource`, `CurveSource`) and the making (`WeldMesh`, `CutCurves`). So it can be made before Hydra asks: while a project
// opens, its scene is built a while before the first picture, and the core has the big ones made on a thread of its own
// (core/src/luna_ahead.cpp) and laid by in the process's `Pool`. The Sync that asks for the very same arrays takes what is
// there; one that asks for others makes its own, as it does for every later edit.
//
// Standard: Unreal builds a mesh's render data when the asset is loaded, not when it is first drawn.
#pragma once

#include "curve_segments.h"
#include "face_cut.h"
#include "rostrum_rt_ffi.h"
#include "sync_times.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

namespace rt_source {

using namespace rt_weld;
using namespace rt_curves;

inline bool IsSecondaryUvName(TfToken const &name)
{
    for (char const *n : kSecondaryUvNames)
        if (name == n) return true;
    return false;
}

inline bool IsBuiltinPrimvarName(TfToken const &name)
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
    *out = a.cdata()[i];
    return true;
}

template <class T> bool Fetch(Primvar const &pv, int face, int vertex, int corner, T *out)
{
    return pv.value.IsHolding<VtArray<T>>() &&
           FetchArray(pv.value.UncheckedGet<VtArray<T>>(), pv.interp, face, vertex, corner, out);
}

// The one value a primvar stands for: its own, or its array's first.
template <class T> T ConstantOf(VtValue const &v, T fallback)
{
    if (v.IsHolding<T>()) return v.UncheckedGet<T>();
    if (v.IsHolding<VtArray<T>>() && !v.UncheckedGet<VtArray<T>>().empty()) return v.UncheckedGet<VtArray<T>>().cdata()[0];
    return fallback;
}

// A primvar that holds more than one value and is not Constant: it varies over the mesh.
template <class T> bool Varies(Primvar const &pv)
{
    return pv.interp != HdInterpolationConstant && pv.value.IsHolding<VtArray<T>>() &&
           pv.value.UncheckedGet<VtArray<T>>().size() > 1;
}

// (arrays that are one array are told at once; others value by value)
inline bool SamePrimvar(Primvar const &a, Primvar const &b)
{
    if (a.value.IsEmpty() || b.value.IsEmpty()) return a.value.IsEmpty() && b.value.IsEmpty();
    return a.interp == b.interp && a.value == b.value;
}

// One of the prim's own primvars, which its material may read.
struct NamedPrimvar {
    std::string name;
    Primvar pv;
};

struct Laid {
    NamedPrimvar from;
    RtMeshData::CustomPrimvar to;  // (no floats: not numbers, or none)
};

// `wanted` as the engine has them: those `laid` already taken, the others laid now.
template <class Lay>
std::vector<RtMeshData::CustomPrimvar> Customs(std::vector<NamedPrimvar> const &wanted, std::vector<Laid> &laid, Lay const &lay)
{
    std::vector<RtMeshData::CustomPrimvar> out;
    for (NamedPrimvar const &w : wanted) {
        auto const there = std::find_if(laid.begin(), laid.end(),
                                        [&](Laid const &l) { return l.from.name == w.name && SamePrimvar(l.from.pv, w.pv); });
        RtMeshData::CustomPrimvar cp = there != laid.end() ? std::move(there->to) : lay(w);
        if (!cp.dataF4.empty()) out.push_back(std::move(cp));
    }
    return out;
}

inline std::vector<GfVec3f> ComputeSmoothNormals(GfVec3f const *pts, size_t np, VtIntArray const &faceCounts,
                                                 VtIntArray const &faceIndices, bool flip)
{
    std::vector<GfVec3f> smooth(np, GfVec3f(0));
    int const *const counts = faceCounts.cdata(), *const idx = faceIndices.cdata();
    size_t const idxCount = faceIndices.size();
    FaceCutter cutter;
    for (size_t f = 0, k = 0; f < faceCounts.size(); k += size_t(std::max(counts[f], 0)), ++f) {
        size_t const own = size_t(std::max(counts[f], 0));
        if (k + own > idxCount) break;
        if (std::any_of(idx + k, idx + k + own, [&](int i) { return i < 0 || size_t(i) >= np; })) continue;
        std::vector<int> const &cut = cutter.Cut(pts, idx + k, int(own));
        for (size_t j = 0; j < cut.size(); j += 3) {
            int const a = idx[k + size_t(cut[j])], b = idx[k + size_t(cut[j + 1])], c = idx[k + size_t(cut[j + 2])];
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

// --- A mesh ---

struct MeshSource {
    VtIntArray counts, indices, holes;  // (holes: the faces the stage leaves undrawn, UsdGeomMesh holeIndices)
    bool flip = false;                  // left-handed
    VtVec3fArray points;
    Primvar normals, st, st1, color, opacity, mask;
    GfVec3f constColor{0.6f, 0.6f, 0.6f};  // every vertex's where only the opacity varies
    std::vector<NamedPrimvar> custom;

    // Once all is read: what the vertices don't have a value of is left out. (A colour that doesn't vary stays the mesh's.)
    void Settle()
    {
        bool const colorVaries = Varies<GfVec3f>(color), opacityVaries = Varies<float>(opacity);
        if (!colorVaries && opacityVaries) constColor = ConstantOf(color.value, constColor);
        if (!colorVaries) color = {};
        if (!opacityVaries) opacity = {};
        if (!mask.value.IsHolding<VtFloatArray>() || mask.value.UncheckedGet<VtFloatArray>().empty()) mask = {};
    }

    size_t Size() const { return indices.size(); }

    // What its vertices would be other for in `o`, by name; null: nothing. (The primvars that aren't one a corner lie on them.)
    char const *Differs(MeshSource const &o) const
    {
        if (points.size() != o.points.size() || indices.size() != o.indices.size() || counts.size() != o.counts.size()) return "size";
        if (points != o.points) return "points";
        if (counts != o.counts || indices != o.indices || holes != o.holes || flip != o.flip) return "faces";
        if (!SamePrimvar(normals, o.normals)) return "normals";
        if (!SamePrimvar(st, o.st)) return "st";
        if (!SamePrimvar(st1, o.st1)) return "st1";
        if (!SamePrimvar(color, o.color) || !SamePrimvar(opacity, o.opacity) || constColor != o.constColor) return "colour";
        if (!SamePrimvar(mask, o.mask)) return "mask";
        auto const corner = [](NamedPrimvar const &p) { return p.pv.interp == HdInterpolationFaceVarying; };
        auto const has = [&](NamedPrimvar const &p) {
            return !corner(p) || std::any_of(o.custom.begin(), o.custom.end(),
                                             [&](NamedPrimvar const &q) { return q.name == p.name && SamePrimvar(q.pv, p.pv); });
        };
        if (std::count_if(custom.begin(), custom.end(), corner) != std::count_if(o.custom.begin(), o.custom.end(), corner) ||
            !std::all_of(custom.begin(), custom.end(), has))
            return "a primvar a corner";
        return nullptr;
    }
};

struct MeshMade {
    RtMeshData d;                    // the geometry alone
    std::vector<uint32_t> at, kept;  // Corners::at, and each vertex's first corner
    std::vector<GfVec3f> smooth;     // Corners::smooth
    bool turned = false;             // Corners::turned
    std::vector<Laid> laid;
};

// The corners `m` was welded from, which it gives away; `faces`: its `faceOfTri`, wherever that is now.
inline Corners CornersOf(MeshSource const &s, MeshMade &m, std::vector<uint32_t> const &faces)
{
    return Corners{std::move(m.at), faces, s.indices.cdata(), s.points.cdata(), Column<GfVec3f>(s.normals),
                   std::move(m.smooth), Column<GfVec2f>(s.st), m.turned};
}

// All of `m` but `laid` and the custom primvars.
inline void WeldMesh(MeshSource const &s, MeshMade &m)
{
    RtMeshData &d = m.d;
    int const *const counts = s.counts.cdata(), *const idx = s.indices.cdata();
    size_t const faces = s.counts.size(), idxCount = s.indices.size(), pointCount = s.points.size();
    GfVec3f const *const P = s.points.cdata();
    Corners corners{{}, d.faceOfTri, idx, P, Column<GfVec3f>(s.normals), {}, Column<GfVec2f>(s.st)};
    if (s.normals.value.IsEmpty()) corners.smooth = ComputeSmoothNormals(P, pointCount, s.counts, s.indices, s.flip);

    std::vector<bool> hole(s.holes.empty() ? 0 : faces, false);
    for (size_t i = 0; i < s.holes.size(); ++i)
        if (int const h = s.holes.cdata()[i]; h >= 0 && size_t(h) < hole.size()) hole[size_t(h)] = true;

    size_t estTris = 0;
    for (size_t f = 0; f < faces; ++f) if (counts[f] >= 3) estTris += size_t(counts[f] - 2);
    corners.at.reserve(estTris * 3);
    d.faceOfTri.reserve(estTris);
    FaceCutter cutter;
    for (size_t f = 0, k = 0; f < faces; k += size_t(std::max(counts[f], 0)), ++f) {
        if (k + size_t(std::max(counts[f], 0)) > idxCount) break;
        if (!hole.empty() && hole[f]) continue;
        // A face with a bad index isn't drawn, and takes no row in faceOfTri, so that stays in step with the triangles Luna
        // draws and reports (picks, elementId).
        if (std::any_of(idx + k, idx + k + std::max(counts[f], 0), [&](int i) { return i < 0 || size_t(i) >= pointCount; })) continue;
        std::vector<int> const &tris = cutter.Cut(P, idx + k, counts[f]);
        for (size_t t = 0; t + 2 < tris.size(); t += 3) {
            uint32_t tri[3] = {uint32_t(k + tris[t]), uint32_t(k + tris[t + 1]), uint32_t(k + tris[t + 2])};
            if (s.flip) std::swap(tri[1], tri[2]);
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
    std::vector<RawCustomPrimvar> own;
    for (NamedPrimvar const &p : s.custom) {
        RawCustomPrimvar raw;
        if (p.pv.interp != HdInterpolationFaceVarying || !ReadPrimvarAsFloat4(p.pv.value, raw.components, raw.rawF4)) continue;
        raw.name = p.name;
        raw.interp = p.pv.interp;
        own.push_back(std::move(raw));
    }
    d.hasUv1 = !s.st1.value.IsEmpty();
    d.hasVertexColor = !s.color.value.IsEmpty() || !s.opacity.value.IsEmpty();
    m.kept = WeldCorners(corners, groups,
                         {Column<GfVec2f>(s.st1), Column<GfVec3f>(s.color), Column<float>(s.opacity), Column<float>(s.mask),
                          d.hasUv1, !s.mask.value.IsEmpty(), !s.color.value.IsEmpty(), !s.opacity.value.IsEmpty(), s.constColor, own},
                         d);
    d.pointCount = pointCount;

    // a row's normal is its point's: per point (vertex / varying), or per corner where each corner is its own
    // point (an editable mesh as poly.cpp corners() writes it: faceVertexIndices 0, 1, 2, ...)
    bool rowNormals = s.normals.value.IsHolding<VtVec3fArray>() && s.normals.value.UncheckedGet<VtVec3fArray>().size() == pointCount;
    if (rowNormals && s.normals.interp == HdInterpolationFaceVarying) {
        rowNormals = idxCount == pointCount;
        for (size_t k = 0; rowNormals && k < idxCount; ++k) rowNormals = idx[k] == int(k);
    } else if (rowNormals) {
        rowNormals = s.normals.interp == HdInterpolationVertex || s.normals.interp == HdInterpolationVarying;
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
    m.turned = corners.turned;
    m.smooth = std::move(corners.smooth);
    m.at = std::move(corners.at);
}

// A custom primvar (ocean foam, point / face / corner attributes) on the welded vertices / triangles.
inline RtMeshData::CustomPrimvar LayMeshPrimvar(NamedPrimvar const &p, MeshMade const &m)
{
    RtMeshData::CustomPrimvar cp;
    cp.name = p.name;
    std::vector<float> raw;
    if (!ReadPrimvarAsFloat4(p.pv.value, cp.components, raw) || raw.size() < 4) return cp;
    size_t const rawCount = raw.size() / 4;
    auto lay = [&](auto const &rows, auto const &of) {
        cp.dataF4.resize(rows.size() * 4);
        InParts(rows.size(), 65536, [&](size_t from, size_t to) {
            for (size_t i = from; i < to; ++i) {
                size_t const at = of(rows[i]);
                std::copy_n(raw.data() + (at < rawCount ? at : 0) * 4, 4, cp.dataF4.data() + i * 4);
            }
        });
    };
    if (p.pv.interp == HdInterpolationConstant) {
        cp.domain = RT_PRIMVAR_CONSTANT;
        cp.dataF4.assign(raw.begin(), raw.begin() + 4);
    } else if (p.pv.interp == HdInterpolationUniform) {
        cp.domain = RT_PRIMVAR_TRIANGLE;
        lay(m.d.faceOfTri, [](uint32_t f) { return size_t(f); });
    } else if (p.pv.interp == HdInterpolationFaceVarying) {
        cp.domain = RT_PRIMVAR_VERTEX;
        lay(m.kept, [&](uint32_t i) { return size_t(m.at[i]); });
    } else {
        cp.domain = RT_PRIMVAR_VERTEX;
        lay(m.d.vertexPoint, [](uint32_t point) { return size_t(point); });
    }
    return cp;
}

// --- A coat, or any other curves ---

inline constexpr char kRootUvPrimvar[] = "rostrumRootUV";

struct CurveSource {
    HdBasisCurvesTopology topo;
    VtVec3fArray points;
    Primvar widths;
    bool ribbon = false;
    // The strands' own colours: the groom's `rostrumColor` (core stage_items.cpp build_groom: groom_from's / Root
    // colour's per-strand or per-point colours, vertex) else a `displayColor` that varies over the curves (uniform = per
    // curve, vertex / varying = per point); neither, empty. They go in each segment's end colours (the curves' constant
    // displayColor turns white in mesh.cpp, so hit.displayColor is the strand's colour), where a material's Attribute / Hair
    // info > Colour block reads them (material.cpp cycles_attribute -> SVM_OBJECT_INFO), as Cycles' Hydra hands the primvar
    // to its Attribute node; the solid raster view multiplies them in, as for a mesh's vertex colours.
    Primvar color;
    bool groomColor = false;               // `color` is the groom's
    GfVec3f constColor{0.6f, 0.6f, 0.6f};  // where `color` has no value
    std::vector<NamedPrimvar> custom;

    void Colour(Primvar const &rostrumColor, Primvar const &displayColor)
    {
        VtValue const &own = rostrumColor.value;
        groomColor = own.IsHolding<GfVec3f>() || (own.IsHolding<VtVec3fArray>() && !own.UncheckedGet<VtVec3fArray>().empty());
        if (groomColor) color = rostrumColor;
        else if (Varies<GfVec3f>(displayColor)) color = displayColor;
        if (!color.value.IsEmpty()) constColor = ConstantOf(displayColor.value, constColor);
    }

    // The UV each strand's root stands on: a groom's own (core stage_items.cpp write_strands), else a file's `st`, one a
    // curve, as hair is written by other programs. First of `custom`, where common.slang strandRootUv looks for it.
    void RootUvs(Primvar const &st)
    {
        auto const uniform = [](Primvar const &p) {
            return p.interp == HdInterpolationUniform && p.value.IsHolding<VtVec2fArray>() && !p.value.UncheckedGet<VtVec2fArray>().empty();
        };
        auto const own = std::find_if(custom.begin(), custom.end(), [&](NamedPrimvar const &p) { return p.name == kRootUvPrimvar; });
        if (own != custom.end() && uniform(own->pv)) {
            std::rotate(custom.begin(), own, own + 1);
        } else if (own == custom.end() && uniform(st)) {
            custom.insert(custom.begin(), NamedPrimvar{kRootUvPrimvar, st});
        }
    }

    size_t Size() const { return points.size(); }

    char const *Differs(CurveSource const &o) const
    {
        VtIntArray const &a = topo.GetCurveVertexCounts(), &b = o.topo.GetCurveVertexCounts();
        if (points.size() != o.points.size() || a.size() != b.size()) return "size";
        if (points != o.points) return "points";
        CurveShape const x(topo), y(o.topo);
        if (a != b || x.basis != y.basis || x.periodic != y.periodic || x.pinned != y.pinned) return "curves";
        if (!SamePrimvar(widths, o.widths)) return "widths";
        if (ribbon != o.ribbon) return "normals";
        if (!SamePrimvar(color, o.color) || groomColor != o.groomColor || constColor != o.constColor) return "colour";
        return nullptr;
    }
};

// Whether `custom` holds a value that goes along the strands (LayStrandPrimvar), which is laid by what each segment was cut from.
inline bool AlongStrands(std::vector<NamedPrimvar> const &custom, bool groomColor)
{
    return std::any_of(custom.begin(), custom.end(), [&](NamedPrimvar const &p) {
        return p.pv.interp != HdInterpolationConstant && !(groomColor && p.name == "rostrumColor");
    });
}

struct CurvesMade {
    std::shared_ptr<void const> packed;  // the strands as the engine keeps them (rt_pack_curves); none: no segments, or not made
    CurveSources sources;                // each segment's, where a primvar goes along them (AlongStrands)
    std::vector<uint32_t> missed;        // the curves that have no segment, in no order
    size_t strands = 0;
    RtStrands facts;
    std::vector<Laid> laid;
};

// All of `m` but `laid`, with the engine's own `pack` and `drop` (rt_pack_curves, rt_drop_curves).
inline void CutCurves(CurveSource const &s, decltype(&rt_pack_curves) pack, decltype(&rt_drop_curves) drop, CurvesMade &m)
{
    struct Cut {
        CurveSource const &s;
        VtIntArray const &counts;
        CurveShape shape;
        std::vector<CurveStart> starts;
        std::vector<CurveChunkFacts> facts;
        std::vector<CurveSources> sources;  // (empty: not asked for)
        std::vector<uint32_t> missed;
        std::mutex lock;
        std::atomic<bool> failed{false};

        // varying values per curve (one per span boundary) are wanted per control point, so a varying
        // colour is read at the nearest span boundary (segments + 1 values on a nonperiodic curve)
        uint32_t Colour(size_t curve, size_t first, int n, int j, size_t varyingFirst, int nVarying) const
        {
            if (s.color.value.IsEmpty()) return 0xFFFFFFFFu;
            GfVec3f col = s.constColor;
            if (s.color.value.IsHolding<GfVec3f>()) {
                col = s.color.value.UncheckedGet<GfVec3f>();
            } else if (s.color.interp == HdInterpolationVarying && nVarying > 0 && n > 1) {
                int const k = std::clamp(int(std::lround(float(j) * float(nVarying - 1) / float(n - 1))), 0, nVarying - 1);
                Fetch(s.color, int(curve), int(varyingFirst + size_t(k)), 0, &col);
            } else {
                Fetch(s.color, int(curve), int(first + size_t(j)), int(first + size_t(j)), &col);
            }
            float const rgba[4] = {col[0], col[1], col[2], 1.0f};
            return RtPackVertexColor(rgba);
        }
        uint32_t Chunk(size_t chunk, void const **segments)
        {
            static thread_local CurveRoom room;
            std::vector<uint32_t> none;
            CutCurveChunk(shape, counts, starts, chunk, s.points, s.widths, s.ribbon,
                          [this](size_t c, size_t first, int n, int j, size_t varying, int nVarying) {
                              return Colour(c, first, n, j, varying, nVarying);
                          },
                          room, sources.empty() ? nullptr : &sources[chunk], none);
            facts[chunk] = CurveChunkFacts(room.segments);
            if (!none.empty()) {
                std::lock_guard<std::mutex> g(lock);
                missed.insert(missed.end(), none.begin(), none.end());
            }
            *segments = room.segments.data();
            return uint32_t(room.segments.size());
        }
    };
    m = CurvesMade();
    VtIntArray const &counts = s.topo.GetCurveVertexCounts();
    CurveShape const shape(s.topo);
    Cut cut{s, counts, shape, CurveStarts(shape, counts, s.points.size())};
    size_t const chunks = cut.starts.size() - 1;
    cut.facts.resize(chunks);
    if (AlongStrands(s.custom, s.groomColor)) cut.sources.resize(chunks);
    void *const rows = pack(&cut, uint32_t(chunks), [](void *from, uint32_t chunk, void const **segments) -> uint32_t {
        Cut &of = *static_cast<Cut *>(from);
        try {
            return of.failed ? 0u : of.Chunk(chunk, segments);
        } catch (...) {  // (no memory; the engine's threads can't carry it)
            of.failed = true;
            return 0u;
        }
    });
    if (rows) m.packed = std::shared_ptr<void const>(rows, [drop](void const *p) { drop(const_cast<void *>(p)); });
    if (cut.failed) throw std::bad_alloc();
    m.facts = StrandsOf(cut.facts);
    if (!rows) m.facts = RtStrands();
    m.missed = std::move(cut.missed);
    size_t all = 0;
    for (CurveSources const &of : cut.sources) all += of.size();
    m.sources.reserve(all);
    for (size_t chunk = 0; chunk < chunks; ++chunk) {
        if (!cut.sources.empty()) {
            for (CurveSegSrc src : cut.sources[chunk]) {
                src.strand += uint32_t(m.strands);
                m.sources.push_back(src);
            }
            CurveSources().swap(cut.sources[chunk]);
        }
        m.strands += cut.facts[chunk].strands;
    }
}

// A custom primvar on curves (RT_PRIMVAR_*): one value a strand, or one at each segment's start and the strand's end,
// only the floats it has. A float4 at both ends of every segment, for each of a groom's five, was 112 bytes a
// segment: more than the segment, and held three times over.
inline RtMeshData::CustomPrimvar LayStrandPrimvar(NamedPrimvar const &p, bool groomColor, CurvesMade const &m)
{
    RtMeshData::CustomPrimvar cp;
    cp.name = p.name;
    if (groomColor && p.name == "rostrumColor") return cp;  // (the strands' colours are in the segments)
    RawCustomPrimvar raw;
    if (!ReadPrimvarAsFloat4(p.pv.value, raw.components, raw.rawF4) || raw.rawF4.size() < 4) return cp;
    raw.interp = p.pv.interp;
    cp.components = raw.components;
    if (raw.interp == HdInterpolationConstant) {
        cp.domain = RT_PRIMVAR_CONSTANT;
        cp.dataF4.assign(raw.rawF4.begin(), raw.rawF4.begin() + 4);
    } else {
        cp.domain = raw.interp == HdInterpolationUniform ? RT_PRIMVAR_CURVE_UNIFORM : RT_PRIMVAR_CURVE_VERTEX;
        cp.dataF4 = LayCurvePrimvar(m.sources, m.strands, raw);
    }
    return cp;
}

// --- Made ahead ---

// The process's `Pool` (UInt64), as the core tells the delegate: a render setting (clay_pool.h kSetting has the clays').
inline constexpr char kAheadSetting[] = "rostrum:rt:ahead";

template <class Source, class Made> class Shelf {
public:
    using Make = std::function<void(Source const &, Made &)>;

    // One thing to make: by the thread that works through them, or by the Sync that wants it first; the other waits.
    class Job {
    public:
        Job(Source from_, Make make) : from(std::move(from_)), _make(std::move(make)) {}
        Source const from;

        void Do()
        {
            std::call_once(_once, [this] {
                auto made = std::make_unique<Made>();
                _make(from, *made);
                _made = std::move(made);
            });
        }
        std::unique_ptr<Made> Give()
        {
            Do();
            return std::move(_made);
        }
        std::atomic<bool> unwanted{false};

    private:
        Make const _make;
        std::once_flag _once;
        std::unique_ptr<Made> _made;
    };

    std::shared_ptr<Job> Put(Source from, Make make)
    {
        auto job = std::make_shared<Job>(std::move(from), std::move(make));
        std::lock_guard<std::mutex> g(_m);
        _all[job->from.Size()].push_back(job);
        return job;
    }

    // What was made of these very arrays, once; null: none. The log says what one like it differed in.
    std::unique_ptr<Made> Take(Source const &wanted, char const *what)
    {
        std::vector<std::shared_ptr<Job>> all;
        {
            std::lock_guard<std::mutex> g(_m);
            auto const same = _all.find(wanted.Size());
            if (same == _all.end()) return nullptr;
            all = same->second;
        }
        char const *other = nullptr;
        for (std::shared_ptr<Job> const &job : all) {
            if (char const *const why = wanted.Differs(job->from)) {
                if (std::string(why) != "size") other = why;
                continue;
            }
            {
                std::lock_guard<std::mutex> g(_m);
                auto const same = _all.find(wanted.Size());
                if (same == _all.end()) return nullptr;
                auto const at = std::find(same->second.begin(), same->second.end(), job);
                if (at == same->second.end()) continue;  // (another prim of the same arrays had it)
                same->second.erase(at);
            }
            auto const from = std::chrono::steady_clock::now();
            std::unique_ptr<Made> made = job->Give();
            if (RtPerfOn())
                std::fprintf(stderr, "perf-info 3d rt.ahead %.1f ms waited for a %s of %zu\n",
                             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count(), what, wanted.Size());
            return made;
        }
        if (other && RtPerfOn())
            std::fprintf(stderr, "perf-info 3d rt.ahead a %s of %zu was made of other arrays (%s)\n", what, wanted.Size(), other);
        return nullptr;
    }

    // What nobody took goes.
    void Clear()
    {
        std::unordered_map<size_t, std::vector<std::shared_ptr<Job>>> gone;
        std::lock_guard<std::mutex> g(_m);
        gone.swap(_all);
        for (auto const &[size, jobs] : gone)
            for (std::shared_ptr<Job> const &job : jobs) job->unwanted = true;
    }

private:
    std::mutex _m;
    std::unordered_map<size_t, std::vector<std::shared_ptr<Job>>> _all;  // by their size: a scene has thousands
};

struct Pool {
    Shelf<MeshSource, MeshMade> meshes;
    Shelf<CurveSource, CurvesMade> curves;
};

}  // namespace rt_source

PXR_NAMESPACE_CLOSE_SCOPE
