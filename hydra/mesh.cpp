#include "instancer.h"
#include "mesh_parts.h"
#include "prims.h"
#include "subdiv_adaptive.h"

#include <pxr/base/gf/half.h>
#include <pxr/base/gf/vec2d.h>
#include <pxr/base/gf/vec2h.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3h.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/gf/vec4h.h>
#include <pxr/imaging/hd/basisCurvesTopology.h>
#include <pxr/imaging/hd/dataSourceTypeDefs.h>
#include <pxr/imaging/hd/meshTopology.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/pxOsd/subdivTags.h>
#include <pxr/imaging/pxOsd/tokens.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_map>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

struct Primvar {
    VtValue value;
    HdInterpolation interp = HdInterpolationConstant;
};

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
        "rostrumRayVisibility", "rostrumMatte", "rostrumShadowCatcher", "rostrum:dqsBlend",
    };
    for (char const *k : kSkip)
        if (s == k) return true;
    return false;
}

bool ReadPrimvarAsFloat4(VtValue const &v, uint32_t &outComps, std::vector<float> &outF4)
{
    outF4.clear();
    auto push1 = [&](float x) { outF4.insert(outF4.end(), {x, x, x, 1.0f}); };
    auto push2 = [&](float x, float y) { outF4.insert(outF4.end(), {x, y, 0.0f, 1.0f}); };
    auto push3 = [&](float x, float y, float z) { outF4.insert(outF4.end(), {x, y, z, 1.0f}); };
    auto push4 = [&](float x, float y, float z, float w) { outF4.insert(outF4.end(), {x, y, z, w}); };

    if (v.IsHolding<float>()) { outComps = 1; push1(v.UncheckedGet<float>()); return true; }
    if (v.IsHolding<double>()) { outComps = 1; push1(float(v.UncheckedGet<double>())); return true; }
    if (v.IsHolding<int>()) { outComps = 1; push1(float(v.UncheckedGet<int>())); return true; }
    if (v.IsHolding<GfHalf>()) { outComps = 1; push1(float(v.UncheckedGet<GfHalf>())); return true; }
    if (v.IsHolding<GfVec2f>()) { auto a = v.UncheckedGet<GfVec2f>(); outComps = 2; push2(a[0], a[1]); return true; }
    if (v.IsHolding<GfVec2d>()) { auto a = v.UncheckedGet<GfVec2d>(); outComps = 2; push2(float(a[0]), float(a[1])); return true; }
    if (v.IsHolding<GfVec2h>()) { auto a = v.UncheckedGet<GfVec2h>(); outComps = 2; push2(float(a[0]), float(a[1])); return true; }
    if (v.IsHolding<GfVec3f>()) { auto a = v.UncheckedGet<GfVec3f>(); outComps = 3; push3(a[0], a[1], a[2]); return true; }
    if (v.IsHolding<GfVec3d>()) { auto a = v.UncheckedGet<GfVec3d>(); outComps = 3; push3(float(a[0]), float(a[1]), float(a[2])); return true; }
    if (v.IsHolding<GfVec3h>()) { auto a = v.UncheckedGet<GfVec3h>(); outComps = 3; push3(float(a[0]), float(a[1]), float(a[2])); return true; }
    if (v.IsHolding<GfVec4f>()) { auto a = v.UncheckedGet<GfVec4f>(); outComps = 4; push4(a[0], a[1], a[2], a[3]); return true; }
    if (v.IsHolding<GfVec4d>()) { auto a = v.UncheckedGet<GfVec4d>(); outComps = 4; push4(float(a[0]), float(a[1]), float(a[2]), float(a[3])); return true; }
    if (v.IsHolding<GfVec4h>()) { auto a = v.UncheckedGet<GfVec4h>(); outComps = 4; push4(float(a[0]), float(a[1]), float(a[2]), float(a[3])); return true; }

    if (v.IsHolding<VtFloatArray>()) {
        auto const &a = v.UncheckedGet<VtFloatArray>(); outComps = 1; outF4.reserve(a.size() * 4);
        for (float x : a) push1(x);
        return !a.empty();
    }
    if (v.IsHolding<VtDoubleArray>()) {
        auto const &a = v.UncheckedGet<VtDoubleArray>(); outComps = 1; outF4.reserve(a.size() * 4);
        for (double x : a) push1(float(x));
        return !a.empty();
    }
    if (v.IsHolding<VtIntArray>()) {
        auto const &a = v.UncheckedGet<VtIntArray>(); outComps = 1; outF4.reserve(a.size() * 4);
        for (int x : a) push1(float(x));
        return !a.empty();
    }
    if (v.IsHolding<VtHalfArray>()) {
        auto const &a = v.UncheckedGet<VtHalfArray>(); outComps = 1; outF4.reserve(a.size() * 4);
        for (GfHalf x : a) push1(float(x));
        return !a.empty();
    }
    if (v.IsHolding<VtVec2fArray>()) {
        auto const &a = v.UncheckedGet<VtVec2fArray>(); outComps = 2; outF4.reserve(a.size() * 4);
        for (auto const &e : a) push2(e[0], e[1]);
        return !a.empty();
    }
    if (v.IsHolding<VtVec2dArray>()) {
        auto const &a = v.UncheckedGet<VtVec2dArray>(); outComps = 2; outF4.reserve(a.size() * 4);
        for (auto const &e : a) push2(float(e[0]), float(e[1]));
        return !a.empty();
    }
    if (v.IsHolding<VtVec2hArray>()) {
        auto const &a = v.UncheckedGet<VtVec2hArray>(); outComps = 2; outF4.reserve(a.size() * 4);
        for (auto const &e : a) push2(float(e[0]), float(e[1]));
        return !a.empty();
    }
    if (v.IsHolding<VtVec3fArray>()) {
        auto const &a = v.UncheckedGet<VtVec3fArray>(); outComps = 3; outF4.reserve(a.size() * 4);
        for (auto const &e : a) push3(e[0], e[1], e[2]);
        return !a.empty();
    }
    if (v.IsHolding<VtVec3dArray>()) {
        auto const &a = v.UncheckedGet<VtVec3dArray>(); outComps = 3; outF4.reserve(a.size() * 4);
        for (auto const &e : a) push3(float(e[0]), float(e[1]), float(e[2]));
        return !a.empty();
    }
    if (v.IsHolding<VtVec3hArray>()) {
        auto const &a = v.UncheckedGet<VtVec3hArray>(); outComps = 3; outF4.reserve(a.size() * 4);
        for (auto const &e : a) push3(float(e[0]), float(e[1]), float(e[2]));
        return !a.empty();
    }
    if (v.IsHolding<VtVec4fArray>()) {
        auto const &a = v.UncheckedGet<VtVec4fArray>(); outComps = 4; outF4.reserve(a.size() * 4);
        for (auto const &e : a) push4(e[0], e[1], e[2], e[3]);
        return !a.empty();
    }
    if (v.IsHolding<VtVec4dArray>()) {
        auto const &a = v.UncheckedGet<VtVec4dArray>(); outComps = 4; outF4.reserve(a.size() * 4);
        for (auto const &e : a) push4(float(e[0]), float(e[1]), float(e[2]), float(e[3]));
        return !a.empty();
    }
    if (v.IsHolding<VtVec4hArray>()) {
        auto const &a = v.UncheckedGet<VtVec4hArray>(); outComps = 4; outF4.reserve(a.size() * 4);
        for (auto const &e : a) push4(float(e[0]), float(e[1]), float(e[2]), float(e[3]));
        return !a.empty();
    }
    return false;
}

struct RawCustomPrimvar {
    std::string name;
    HdInterpolation interp = HdInterpolationConstant;
    uint32_t components = 1;
    std::vector<float> rawF4;
};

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

uint32_t HashCornerCustomPrimvars(std::vector<RawCustomPrimvar> const &rawPvs, uint32_t corner)
{
    uint32_t h = 2166136261u;
    bool any = false;
    for (auto const &rp : rawPvs) {
        if (rp.interp != HdInterpolationFaceVarying) continue;
        size_t const n = rp.rawF4.size() / 4;
        if (corner >= n) continue;
        any = true;
        for (int c = 0; c < 4; ++c) {
            uint32_t b = 0;
            std::memcpy(&b, &rp.rawF4[size_t(corner) * 4 + c], 4);
            h ^= b;
            h *= 16777619u;
        }
    }
    return any ? h : 0u;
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

// Float bits for exact welding keys (-0 folds into +0).
inline uint32_t Bits(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u == 0x80000000u ? 0u : u;
}

struct Key12 {
    uint32_t k[12] = {};
    bool operator==(Key12 const &o) const { return std::memcmp(k, o.k, sizeof(k)) == 0; }
};

struct Key12Hash {
    size_t operator()(Key12 const &w) const
    {
        uint64_t h = 1469598103934665603ULL;
        for (uint32_t x : w.k) {
            h ^= x;
            h *= 1099511628211ULL;
        }
        h ^= h >> 29;
        h *= 0xBF58476D1CE4E5B9ULL;
        return size_t(h ^ (h >> 32));
    }
};

// A unit vector perpendicular to n (Frisvad / Duff et al. branchless ONB), for tangents with no UV direction.
GfVec3f AnyPerpendicular(GfVec3f const &n)
{
    float sign = n[2] >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (sign + n[2]);
    float b = n[0] * n[1] * a;
    return GfVec3f(1.0f + sign * n[0] * n[0] * a, sign * b, -sign * n[0]);
}

// One triangle corner before welding: the vertex's full attributes and its clay mask shade.
struct Corner {
    RtHostVertex v;
    float mask = 1.0f;
    uint32_t point = 0;   // the Hydra point it came from (RtMeshData::vertexPoint)
    uint32_t face = 0;    // the Hydra face / corner indices (for shutter-sampled normals)
    uint32_t corner = 0;
};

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
                            std::vector<Corner const *> const &kept)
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
            uint32_t const p = kept[i]->point;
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
        Corner const &c = *kept[i];
        GfVec3f n0, n1;
        if (!FetchArray(na, normals.interp, int(c.face), int(c.point), int(c.corner), &n0) ||
            !FetchArray(nb, normals.interp, int(c.face), int(c.point), int(c.corner), &n1)) {
            d.normalsT0.clear();
            d.normalsT1.clear();
            return;
        }
        d.normalsT0.push_back(normWithSign(n0));
        d.normalsT1.push_back(normWithSign(n1));
    }
}

// One triangle's share of its corners' tangents (ComputeTangents): each corner's UV tangent in its normal's plane, times
// its weight, into `out`; returns the handedness of the triangle's UV mapping.
float TriangleTangents(GfVec3f const P[3], GfVec3f const N[3], GfVec2f const UV[3], GfVec3f out[3])
{
    GfVec3f e1 = P[1] - P[0], e2 = P[2] - P[0];
    GfVec2f d1 = UV[1] - UV[0], d2 = UV[2] - UV[0];
    GfVec3f ng = GfCross(e1, e2);
    float det = d1[0] * d2[1] - d2[0] * d1[1];
    bool uvOk = std::fabs(det) > 1e-20f && std::isfinite(det);
    GfVec3f T(0.0f), B(0.0f);
    if (uvOk) {
        float inv = 1.0f / det;
        T = (e1 * d2[1] - e2 * d1[1]) * inv;
        B = (e2 * d1[0] - e1 * d2[0]) * inv;
        uvOk = T.GetLength() > 1e-20f && std::isfinite(T[0] + T[1] + T[2]);
    }
    float const weightScale = uvOk ? 1.0f : 1e-6f;  // a UV-less triangle only counts where nothing else does
    if (!uvOk) {
        GfVec3f n = ng.GetLength() > 1e-30f ? ng.GetNormalized() : N[0];
        T = AnyPerpendicular(n);
        B = GfCross(n, T);
    }
    float const w = GfDot(GfCross(ng, T), B) < 0.0f ? -1.0f : 1.0f;
    T.Normalize();
    for (int c = 0; c < 3; ++c) {
        GfVec3f Tp = T - N[c] * GfDot(N[c], T);
        float l = Tp.GetLength();
        if (l > 1e-12f) Tp /= l;
        GfVec3f a = P[(c + 1) % 3] - P[c], b = P[(c + 2) % 3] - P[c];
        float la = a.GetLength(), lb = b.GetLength();
        float angle = (la > 1e-30f && lb > 1e-30f)
                          ? std::acos(std::min(1.0f, std::max(-1.0f, GfDot(a, b) / (la * lb))))
                          : 0.0f;
        out[c] = Tp * (angle * weightScale + 1e-12f);
    }
    return w;
}

// A vertex's tangent from the sum of its triangles' shares: into its normal's plane, normalised (its sign stays).
void SetTangent(RtHostVertex &v, GfVec3f T)
{
    GfVec3f N(v.normal[0], v.normal[1], v.normal[2]);
    T -= N * GfDot(N, T);
    float l = T.GetLength();
    T = l > 1e-12f ? T / l : AnyPerpendicular(N);
    v.tangent[0] = T[0];
    v.tangent[1] = T[1];
    v.tangent[2] = T[2];
}

// MikkTSpace tangents (Morten Mikkelsen's method, as Blender / glTF / Unreal bake normal maps against): per triangle,
// the UV-derived tangent and the handedness of its UV mapping; each corner takes the tangent projected into its
// normal's plane, weighted by the corner angle, summed over every corner that shares the same position, normal, UV
// and handedness (so smooth shells share one frame, while UV seams, hard edges and mirrored shells split). The sum is
// re-projected and normalised per corner; w = the bitangent sign (B = cross(N, T) * w). Not bit-exact with the
// reference library (it has no degenerate-triangle neighbour search: a corner with no usable UV direction anywhere
// in its group takes any perpendicular), but the same frames on every well-formed mesh.
void ComputeTangents(std::vector<Corner> &corners)
{
    size_t const triCount = corners.size() / 3;
    std::unordered_map<Key12, uint32_t, Key12Hash> groupOf;
    groupOf.reserve(corners.size());
    std::vector<GfVec3f> groupSum;
    groupSum.reserve(corners.size() / 2 + 1);
    std::vector<uint32_t> cornerGroup(corners.size(), 0);

    for (size_t t = 0; t < triCount; ++t) {
        RtHostVertex *v[3] = {&corners[t * 3 + 0].v, &corners[t * 3 + 1].v, &corners[t * 3 + 2].v};
        GfVec3f P[3], N[3];
        GfVec2f UV[3];
        for (int c = 0; c < 3; ++c) {
            P[c] = GfVec3f(v[c]->pos[0], v[c]->pos[1], v[c]->pos[2]);
            N[c] = GfVec3f(v[c]->normal[0], v[c]->normal[1], v[c]->normal[2]);
            UV[c] = GfVec2f(v[c]->uv[0], v[c]->uv[1]);
        }
        GfVec3f share[3];
        float const w = TriangleTangents(P, N, UV, share);

        for (int c = 0; c < 3; ++c) {
            Key12 key;
            key.k[0] = Bits(P[c][0]);
            key.k[1] = Bits(P[c][1]);
            key.k[2] = Bits(P[c][2]);
            key.k[3] = RtOctEncodeSnorm16(N[c][0], N[c][1], N[c][2]);
            key.k[4] = Bits(UV[c][0]);
            key.k[5] = Bits(UV[c][1]);
            key.k[6] = w < 0.0f ? 1u : 0u;
            auto [it, isNew] = groupOf.try_emplace(key, uint32_t(groupSum.size()));
            if (isNew) groupSum.push_back(GfVec3f(0.0f));
            groupSum[it->second] += share[c];
            cornerGroup[t * 3 + c] = it->second;
            v[c]->tangent[3] = w;
        }
    }

    for (size_t i = 0; i < corners.size(); ++i) SetTangent(corners[i].v, groupSum[cornerGroup[i]]);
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
    for (size_t i = 0; i < nv; ++i) {
        RtHostVertex &v = m.vertices[i];
        uint32_t const p = m.vertexPoint[i];
        GfVec3f n = N[p] * sign;
        float const len = n.GetLength();
        n = len > 1e-12f ? n / len : GfVec3f(0, 1, 0);
        for (int k = 0; k < 3; ++k) {
            v.pos[k] = P[p][k];
            v.normal[k] = n[k];
        }
    }
    std::vector<GfVec3f> sum(nv, GfVec3f(0.0f));
    for (size_t t = 0; t + 2 < m.indices.size(); t += 3) {
        GfVec3f p[3], n[3], share[3];
        GfVec2f uv[3];
        for (int c = 0; c < 3; ++c) {
            RtHostVertex const &v = m.vertices[m.indices[t + c]];
            p[c] = GfVec3f(v.pos[0], v.pos[1], v.pos[2]);
            n[c] = GfVec3f(v.normal[0], v.normal[1], v.normal[2]);
            uv[c] = GfVec2f(v.uv[0], v.uv[1]);
        }
        TriangleTangents(p, n, uv, share);
        for (int c = 0; c < 3; ++c) sum[m.indices[t + c]] += share[c];
    }
    for (size_t i = 0; i < nv; ++i) SetTangent(m.vertices[i], sum[i]);
    if (m.subdivCage.points.size() == points.size()) m.subdivCage.points.assign(points.cbegin(), points.cend());
    m.normalsT0.clear();
    m.normalsT1.clear();
    if (m.rowsBase == 0) m.rowsBase = m.geomVersion;  // renderPass's patch list starts at the version it holds
    m.rowsAll = true;
    std::vector<uint32_t>().swap(m.rowsDirty);
    m.geomVersion = ++gMeshCounter;
}

// Auto-orient strictly closed, watertight meshes with inverted (negative-volume) winding (e.g., lathed glass
// corneas / lenses / lantern globes built clockwise): swaps each triangle's last two corners and flips its normals.
// Open shells / terrains have non-zero directed edge balance and are never modified. True: it turned the mesh.
bool AutoOrientClosed(std::vector<Corner> &corners)
{
    if (corners.size() < 12 || (corners.size() % 3) != 0) return false;
    auto quantKey = [](float x, float y, float z) -> uint64_t {
        uint64_t qx = uint64_t(int64_t(std::llround(double(x) * 1e5)));
        uint64_t qy = uint64_t(int64_t(std::llround(double(y) * 1e5)));
        uint64_t qz = uint64_t(int64_t(std::llround(double(z) * 1e5)));
        uint64_t h = qx * 0x9E3779B97F4A7C15ULL ^ (qy * 0xBF58476D1CE4E5B9ULL) ^ (qz * 0x94D049BB133111EBULL);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        h *= 0x94D049BB133111EBULL;
        return h ^ (h >> 31);
    };
    auto edgeHash = [](uint64_t a, uint64_t b) -> uint64_t {
        uint64_t h = a * 0x9E3779B97F4A7C15ULL ^ (b + 0x517CC1B727220A95ULL);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        return h ^ (h >> 27);
    };
    double signedVol = 0.0;
    uint64_t edgeBalance = 0;
    size_t const triCount = corners.size() / 3;
    for (size_t t = 0; t < triCount; ++t) {
        float const *p0 = corners[t * 3 + 0].v.pos;
        float const *p1 = corners[t * 3 + 1].v.pos;
        float const *p2 = corners[t * 3 + 2].v.pos;
        double x0 = p0[0], y0 = p0[1], z0 = p0[2];
        double x1 = p1[0], y1 = p1[1], z1 = p1[2];
        double x2 = p2[0], y2 = p2[1], z2 = p2[2];
        signedVol += (x0 * (y1 * z2 - y2 * z1) + y0 * (z1 * x2 - z2 * x1) + z0 * (x1 * y2 - x2 * y1)) / 6.0;
        uint64_t k[3] = {quantKey(p0[0], p0[1], p0[2]), quantKey(p1[0], p1[1], p1[2]), quantKey(p2[0], p2[1], p2[2])};
        for (int e = 0; e < 3; ++e) {
            uint64_t a = k[e], b = k[(e + 1) % 3];
            if (a < b) edgeBalance += edgeHash(a, b);
            else if (b < a) edgeBalance -= edgeHash(b, a);
        }
    }
    if (edgeBalance != 0 || signedVol >= -1e-12) return false;
    for (size_t t = 0; t < triCount; ++t) {
        std::swap(corners[t * 3 + 1], corners[t * 3 + 2]);
        for (int ci = 0; ci < 3; ++ci) {
            float *n = corners[t * 3 + ci].v.normal;
            n[0] = -n[0];
            n[1] = -n[1];
            n[2] = -n[2];
        }
    }
    return true;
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
    to.customPrimvars = std::move(from.customPrimvars);
    to.hasVertexColor = from.hasVertexColor;
    to.displayColor = from.displayColor;
    to.geomVersion = from.geomVersion;
    to.subdivCage = std::move(from.subdivCage);
    to.subdivDiced = std::move(from.subdivDiced);  // same geomVersion: the camera cache stays valid
    to.subdivCache = std::move(from.subdivCache);
    from.vertices.clear();
    from.indices.clear();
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
    if (!geomDirty || moved) {
        std::lock_guard<std::mutex> g(_scene->lock);
        auto it = _scene->meshes.find(id);
        bool kept = it != _scene->meshes.end() && !it->second.vertices.empty();
        for (MaterialPart const &p : _parts) {
            auto const pit = _scene->meshes.find(p.path);
            kept = kept && pit != _scene->meshes.end() && !pit->second.vertices.empty();
            if (kept && moved) kept = CanMovePoints(pit->second, movedPoints, movedNormals);
        }
        if (kept && moved) kept = CanMovePoints(it->second, movedPoints, movedNormals);
        if (kept) {
            MoveGeom(it->second, d);
            for (MaterialPart const &p : _parts) {
                parts.push_back({p, {}});
                MoveGeom(_scene->meshes.find(p.path)->second, parts.back().geom);
            }
            reuseGeom = true;
        }
    }

    if (reuseGeom && moved) {
        MovePoints(d, movedPoints, movedNormals);
        for (PartData &p : parts) MovePoints(p.geom, movedPoints, movedNormals);
    }

    if (!reuseGeom) {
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

        std::vector<GfVec3f> smooth;
        if (normals.value.IsEmpty()) smooth = ComputeSmoothNormals(points.cdata(), points.size(), counts, idx, flip);

        // the faces the stage leaves undrawn (UsdGeomMesh holeIndices: the sculpt view's hidden face sets)
        VtIntArray const &holeIdx = topo.GetHoleIndices();
        std::vector<bool> hole(holeIdx.empty() ? 0 : counts.size(), false);
        for (int h : holeIdx) if (h >= 0 && size_t(h) < hole.size()) hole[size_t(h)] = true;

        size_t estTris = 0;
        for (int c : counts) if (c >= 3) estTris += size_t(c - 2);
        std::vector<Corner> corners;
        corners.reserve(estTris * 3);
        d.faceOfTri.reserve(estTris);

        size_t const idxCount = idx.size();
        for (size_t f = 0, k = 0; f < counts.size(); k += counts[f++]) {
            if (k + size_t(std::max(counts[f], 0)) > idxCount) break;
            if (!hole.empty() && hole[f]) continue;
            for (int j = 1; j + 1 < counts[f]; ++j) {
                int cornerIdx[3] = {int(k), int(k + j), int(k + j + 1)};
                if (flip) std::swap(cornerIdx[1], cornerIdx[2]);
                Corner tri[3];
                bool ok = true;
                for (int ci = 0; ci < 3; ++ci) {
                    int corner = cornerIdx[ci];
                    int v = idx[corner];
                    if (v < 0 || size_t(v) >= points.size()) { ok = false; break; }
                    RtHostVertex &hv = tri[ci].v;
                    tri[ci].point = uint32_t(v);
                    tri[ci].face = uint32_t(f);
                    tri[ci].corner = uint32_t(corner);
                    GfVec3f const &P = points[v];
                    hv.pos[0] = P[0]; hv.pos[1] = P[1]; hv.pos[2] = P[2];
                    GfVec3f N(0, 1, 0);
                    if (!Fetch(normals, int(f), v, corner, &N) && !smooth.empty()) N = smooth[v];
                    if (N.GetLength() > 1e-12f) N.Normalize();
                    else N = GfVec3f(0, 1, 0);
                    hv.normal[0] = N[0]; hv.normal[1] = N[1]; hv.normal[2] = N[2];
                    GfVec2f uv(0, 0);
                    Fetch(st, int(f), v, corner, &uv);
                    hv.uv[0] = uv[0]; hv.uv[1] = uv[1];
                    if (hasUv1) {
                        GfVec2f uv1(0, 0);
                        Fetch(st1, int(f), v, corner, &uv1);
                        hv.uv1[0] = uv1[0]; hv.uv1[1] = uv1[1];
                    }
                    if (hasVertexColor) {
                        GfVec3f c = constColor;
                        float a = 1.0f;
                        if (colorVaries) Fetch(color, int(f), v, corner, &c);
                        if (opacityVaries) Fetch(opacity, int(f), v, corner, &a);
                        hv.color[0] = c[0]; hv.color[1] = c[1]; hv.color[2] = c[2]; hv.color[3] = a;
                    }
                    if (hasMask) Fetch(mask, int(f), v, corner, &tri[ci].mask);
                }
                if (!ok) continue;
                // the triangle is kept: its face, for picks (elementId). A triangle dropped above (a bad index)
                // takes no row, so the table stays in step with the triangles Luna draws and reports.
                d.faceOfTri.push_back(uint32_t(f));
                corners.insert(corners.end(), tri, tri + 3);
            }
        }

        d.normalsFlipped = AutoOrientClosed(corners);
        ComputeTangents(corners);

        // Weld: corners whose GPU vertex would be identical (position, packed normal / tangent + handedness, UVs,
        // packed colour, mask) share one index. Smooth shells collapse to ~1 vertex per point; hard edges, UV seams
        // and mirrored-tangent splits keep their own vertices because one of those fields differs.
        d.vertices.reserve(corners.size() / 3 + 16);
        d.vertexPoint.reserve(corners.size() / 3 + 16);
        d.indices.reserve(corners.size());
        if (hasMask) d.maskShade.reserve(corners.size() / 3 + 16);
        std::unordered_map<Key12, uint32_t, Key12Hash> weld;
        weld.reserve(corners.size() / 2 + 16);
        std::vector<Corner const *> keptCorners;
        keptCorners.reserve(corners.size() / 3 + 16);
        for (Corner const &c : corners) {
            RtHostVertex const &v = c.v;
            RtGpuVertex const g = RtPackGpuVertex(v);
            Key12 key;
            key.k[0] = Bits(v.pos[0]);
            key.k[1] = Bits(v.pos[1]);
            key.k[2] = Bits(v.pos[2]);
            key.k[3] = g.normalOct;
            key.k[4] = Bits(v.uv[0]);
            key.k[5] = Bits(v.uv[1]);
            key.k[6] = g.tangentOctSign;
            key.k[7] = g.colorRgba8;
            key.k[8] = hasUv1 ? Bits(v.uv1[0]) : 0u;
            key.k[9] = hasUv1 ? Bits(v.uv1[1]) : 0u;
            key.k[10] = hasMask ? Bits(c.mask) : 0u;
            key.k[11] = rawCustomPvs.empty() ? 0u : HashCornerCustomPrimvars(rawCustomPvs, c.corner);
            auto [it, isNew] = weld.try_emplace(key, uint32_t(d.vertices.size()));
            if (isNew) {
                d.vertices.push_back(v);
                d.vertexPoint.push_back(c.point);
                if (hasMask) d.maskShade.push_back(c.mask);
                keptCorners.push_back(&c);
            }
            d.indices.push_back(it->second);
        }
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
                cp.dataF4.reserve(keptCorners.size() * 4);
                for (Corner const *kc : keptCorners) {
                    size_t const idx = (kc->corner < rawCount ? size_t(kc->corner) : 0) * 4;
                    cp.dataF4.insert(cp.dataF4.end(), rp.rawF4.begin() + idx, rp.rawF4.begin() + idx + 4);
                }
            } else {
                cp.domain = RT_PRIMVAR_VERTEX;
                cp.dataF4.reserve(keptCorners.size() * 4);
                for (Corner const *kc : keptCorners) {
                    size_t const idx = (kc->point < rawCount ? size_t(kc->point) : 0) * 4;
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
            for (size_t i = 0; !joined && i < corners.size(); ++i)
                joined = corners[i].point != d.vertexPoint[d.indices[i]];
            if (joined) {
                d.indexPoint.reserve(corners.size());
                for (Corner const &c : corners) d.indexPoint.push_back(c.point);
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
                    d.vertexVelocities.reserve(keptCorners.size());
                    for (Corner const *kc : keptCorners) {
                        d.vertexVelocities.push_back(kc->point < velArr.size() ? velArr[kc->point] : GfVec3f(0.0f));
                    }
                    VtVec3fArray accArr = sd->Get(id, TfToken("accelerations")).GetWithDefault<VtVec3fArray>();
                    if (accArr.size() == points.size()) {
                        d.vertexAccelerations.reserve(keptCorners.size());
                        for (Corner const *kc : keptCorners) {
                            d.vertexAccelerations.push_back(kc->point < accArr.size() ? accArr[kc->point] : GfVec3f(0.0f));
                        }
                    }
                }
            }
        }
        PopulateShutterNormals(sd, id, d, normals, counts, idx, flip, points.size(), keptCorners);

        // M5-B §3: a Catmull-Clark mesh also keeps its control cage (+ creases / corners + face-varying `st`), which
        // RtDiceMeshForCamera dices for the render camera. The triangulation above stays the fallback (no camera, or a
        // mesh with holes: the dicing would draw them).
        if (hole.empty() && topo.GetScheme() == PxOsdOpenSubdivTokens->catmullClark && !counts.empty() && !points.empty()) {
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
    for (auto &[path, m] : drawn) _scene->meshes[path] = std::move(m);
    _parts = std::move(now);
    _mainMaterial = mainMaterial;
    _scene->meshes[id] = std::move(d);
    *bits = HdChangeTracker::Clean;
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
            for (uint32_t i = m.rowStart[row]; i < m.rowStart[row + 1]; ++i) {
                RtHostVertex &v = m.vertices[m.rowVerts[i]];
                v.pos[0] = P[0], v.pos[1] = P[1], v.pos[2] = P[2];
                v.normal[0] = N[0], v.normal[1] = N[1], v.normal[2] = N[2];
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
// the USD side: cage in, Luna's welded RtHostVertex mesh out.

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

// Tangents from the UVs, on the indexed mesh (the dicing already split vertices at UV seams): per triangle the
// UV-derived tangent / bitangent, weighted by the corner angle, summed per vertex, projected into the normal's
// plane (MikkTSpace's frame construction without its corner grouping, as ComputeTangents above). w = sign of
// dot(cross(N, T), B). A vertex with no usable UV direction takes any perpendicular.
void DicedTangents(std::vector<RtHostVertex> &outVerts, std::vector<uint32_t> const &indices)
{
    size_t const nv = outVerts.size();
    std::vector<GfVec3f> tSum(nv, GfVec3f(0.0f)), bSum(nv, GfVec3f(0.0f));
    size_t const nt = indices.size() / 3;
    for (size_t t = 0; t < nt; ++t) {
        uint32_t const ix[3] = {indices[t * 3 + 0], indices[t * 3 + 1], indices[t * 3 + 2]};
        GfVec3f P[3];
        GfVec2f UV[3];
        for (int c = 0; c < 3; ++c) {
            RtHostVertex const &v = outVerts[ix[c]];
            P[c] = GfVec3f(v.pos[0], v.pos[1], v.pos[2]);
            UV[c] = GfVec2f(v.uv[0], v.uv[1]);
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
    for (size_t i = 0; i < nv; ++i) {
        RtHostVertex &v = outVerts[i];
        GfVec3f N(v.normal[0], v.normal[1], v.normal[2]);
        float const ln = N.GetLength();
        N = (ln > 1e-12f && std::isfinite(ln)) ? N / ln : GfVec3f(0.0f, 0.0f, 1.0f);
        GfVec3f T = tSum[i] - N * GfDot(N, tSum[i]);
        float const l = T.GetLength();
        T = (l > 1e-12f && std::isfinite(l)) ? T / l : AnyPerpendicular(N);
        v.tangent[0] = T[0];
        v.tangent[1] = T[1];
        v.tangent[2] = T[2];
        v.tangent[3] = GfDot(GfCross(N, T), bSum[i]) < 0.0f ? -1.0f : 1.0f;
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
        RtHostVertex &v = out.vertices[i];
        for (int k = 0; k < 3; ++k) {
            v.pos[k] = g[0 + k];
            v.normal[k] = g[3 + k];
        }
        for (int k = 0; k < 4; ++k) v.tangent[k] = g[6 + k];
        v.uv[0] = g[10];
        v.uv[1] = g[11];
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

bool TessellateAdaptiveSubdiv(RtSubdivCage const &cage, RtSubdivCamera const &cam, std::vector<RtHostVertex> &outVerts,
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
    bool const hasUv = dm.uvs.size() == nv;
    outVerts.resize(nv);
    for (size_t i = 0; i < nv; ++i) {
        RtHostVertex &v = outVerts[i];
        v.pos[0] = dm.positions[i].x;
        v.pos[1] = dm.positions[i].y;
        v.pos[2] = dm.positions[i].z;
        v.normal[0] = dm.normals[i].x;
        v.normal[1] = dm.normals[i].y;
        v.normal[2] = dm.normals[i].z;
        if (hasUv) {
            v.uv[0] = dm.uvs[i].x;
            v.uv[1] = dm.uvs[i].y;
        }
    }
    DicedTangents(outVerts, dm.indices);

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

bool RtDiceMeshForCamera(RtMeshData const &m, RtSubdivCamera const &worldCam)
{
    RtSubdivDiced &cache = m.subdivDiced;
    // The dicing carries position, normal, `st` and tangents only: meshes whose uv1, vertex colour, clay mask or
    // custom vertex/triangle primvars the shaders read keep their plain triangulation.
    bool hasMeshDomainPv = false;
    for (auto const &cp : m.customPrimvars) {
        if (cp.domain == RT_PRIMVAR_VERTEX || cp.domain == RT_PRIMVAR_TRIANGLE) {
            hasMeshDomainPv = true;
            break;
        }
    }
    if (m.isHair || m.subdivCage.Empty() || !worldCam.Valid() || m.hasUv1 || m.hasVertexColor ||
        !m.maskShade.empty() || hasMeshDomainPv) {
        if (cache.key != 0) cache = RtSubdivDiced{};
        m.subdivCache.clear();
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
    auto pruneCache = [&]() {
        auto &lru = m.subdivCache;
        lru.erase(std::remove_if(lru.begin(), lru.end(),
                                 [&](RtSubdivDiced const &e) {
                                     return !e.Valid() || e.geomVersion != m.geomVersion;
                                 }),
                  lru.end());
        while (lru.size() > 8) lru.erase(lru.begin());
    };
    if (cache.key == h && cache.geomVersion == m.geomVersion && cache.Valid()) return true;
    pruneCache();
    for (size_t i = 0; i < m.subdivCache.size(); ++i) {
        if (m.subdivCache[i].key == h && m.subdivCache[i].geomVersion == m.geomVersion && m.subdivCache[i].Valid()) {
            RtSubdivDiced hit = std::move(m.subdivCache[i]);
            m.subdivCache.erase(m.subdivCache.begin() + ptrdiff_t(i));
            if (cache.Valid() && cache.geomVersion == m.geomVersion) m.subdivCache.push_back(std::move(cache));
            pruneCache();
            cache = std::move(hit);
            return true;
        }
    }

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
                                            &next.stats, &next.geoOfVertex, &next.geoCount)) {
        cache = RtSubdivDiced{};
        return false;
    }
    next.key = h;
    next.geomVersion = m.geomVersion;
    next.version = ++gMeshCounter;
    pruneCache();
    if (cache.Valid() && cache.geomVersion == m.geomVersion) {
        m.subdivCache.push_back(std::move(cache));
        pruneCache();
    }
    cache = std::move(next);
    return true;
}

// --- BasisCurves (hair / fur / strokes) as analytic curve segments (M5-B §4): HdBasisCurves topology ->
// RtCurveSegment (curves.slang GpuCurveSegment) ---
//
// The segments are all the engine gets: the path tracer traces them and the raster view draws them as camera-facing
// ribbons (raster.slang vsRibbon). A segment takes 80 bytes, where a triangle tube around it took over 500 here alone.
//
// Standard: USD BasisCurves (UsdGeomBasisCurves) and Cycles' / Embree's curve primitives. Segment counts per curve
// of n control vertices: linear nonperiodic n - 1, periodic n; cubic Bezier (vstep 3) nonperiodic (n - 4) / 3 + 1,
// periodic n / 3; B-spline / Catmull-Rom (vstep 1) nonperiodic n - 3, periodic n. Pinned B-spline / Catmull-Rom add
// one phantom point at each end, P(-1) = 2 P0 - P1 (Hydra's / USD's padding), so the curve starts at P0 and ends at
// P(n-1) for both bases: (n + 2) - 3 = n - 1 segments. Pinned Bezier / linear = nonperiodic. A cubic curve with too few
// points for one span is drawn as straight lines through them.
namespace {

// Per-control-vertex radius of curve `c` (vertices [first, first + n) of `points`): half the authored `widths`
// (>= 0, 0.004 m wide when unauthored). Interpolation: constant, uniform = per curve,
// vertex = per control vertex, varying = per segment end (one per span boundary), spread onto the control vertices.
void CurveRadii(Primvar const &widthsPv, int c, size_t first, int n, size_t varyingFirst, int nVarying,
                bool bezier, bool window, bool periodic, std::vector<float> &out)
{
    out.assign(size_t(n), 0.002f);
    auto rad = [](float w) { return std::max(w * 0.5f, 0.0f); };
    if (!widthsPv.value.IsHolding<VtFloatArray>()) return;
    VtFloatArray const &a = widthsPv.value.UncheckedGet<VtFloatArray>();
    auto at = [&](size_t i, float &w) {
        if (i >= a.size()) return false;
        w = a[i];
        return true;
    };
    if (widthsPv.interp == HdInterpolationVarying && nVarying > 0) {
        for (int j = 0; j < n; ++j) {
            float w = 0.004f;
            if (bezier) {
                // varying k sits on control vertex 3k; the inner control points interpolate between the two ends.
                int k = j / 3, f = j % 3;
                int k1 = periodic ? (k + 1) % nVarying : std::min(k + 1, nVarying - 1);
                float w0 = 0.004f, w1 = 0.004f;
                at(varyingFirst + size_t(std::min(k, nVarying - 1)), w0);
                at(varyingFirst + size_t(k1), w1);
                w = w0 + (w1 - w0) * (float(f) / 3.0f);
            } else if (periodic) {
                // linear: varying k = control vertex k; B-spline / Catmull-Rom: span k runs P(k+1) -> P(k+2), so
                // control vertex j carries varying j - 1 (wrapped).
                int k = window ? (j - 1 + nVarying) % nVarying : j % nVarying;
                at(varyingFirst + size_t(k), w);
            } else {
                // B-spline / Catmull-Rom nonperiodic: varying k sits on control vertex k + 1 (span k runs P(k+1) ->
                // P(k+2)); linear: varying k = control vertex k.
                int k = nVarying == n ? j : j - 1;
                at(varyingFirst + size_t(std::clamp(k, 0, nVarying - 1)), w);
            }
            out[size_t(j)] = rad(w);
        }
        return;
    }
    for (int j = 0; j < n; ++j) {
        float w = 0.004f;
        size_t i = widthsPv.interp == HdInterpolationConstant  ? 0
                 : widthsPv.interp == HdInterpolationUniform   ? size_t(c)
                                                               : first + size_t(j);
        at(i, w);
        out[size_t(j)] = rad(w);
    }
}

struct CurveSegSrc {
    uint32_t curve = 0;
    uint32_t p0 = 0, p1 = 0;
    uint32_t v0 = 0, v1 = 0;
};

// Appends the analytic segments of every curve in `topo` to `out` (object space, radius in w), each with the strand
// parameter at its ends and, with `pointColours` (one per point of `points`), the
// strand's colour there. Optionally records source indices per emitted segment for custom curve primvars.
void ExtractCurveSegments(HdBasisCurvesTopology const &topo, VtVec3fArray const &points, Primvar const &widthsPv,
                          bool ribbon, std::vector<GfVec3f> const *pointColours, std::vector<RtCurveSegment> &out,
                          std::vector<CurveSegSrc> *outSrc = nullptr)
{
    VtIntArray const &counts = topo.GetCurveVertexCounts();
    TfToken const type = topo.GetCurveType();
    TfToken const basis = topo.GetCurveBasis();
    TfToken const wrap = topo.GetCurveWrap();
    bool const periodic = wrap == HdTokens->periodic;
    bool const pinned = wrap == HdTokens->pinned;
    bool const cubic = type == HdTokens->cubic;
    uint32_t basisType = RT_CURVE_BASIS_LINEAR;
    if (cubic) {
        if (basis == HdTokens->bezier) basisType = RT_CURVE_BASIS_BEZIER;
        else if (basis == HdTokens->bSpline) basisType = RT_CURVE_BASIS_BSPLINE;
        else if (basis == HdTokens->catmullRom) basisType = RT_CURVE_BASIS_CATMULL_ROM;
        // an unknown cubic basis falls back to linear spans through the control points
    }
    uint32_t const topoBasis = basisType;
    bool const topoBezier = basisType == RT_CURVE_BASIS_BEZIER;
    bool const topoWindow = basisType == RT_CURVE_BASIS_BSPLINE || basisType == RT_CURVE_BASIS_CATMULL_ROM;
    uint32_t const flags = ribbon ? RT_CURVE_SHAPE_RIBBON : RT_CURVE_SHAPE_ROUND;

    std::vector<float> radii;
    std::vector<GfVec4f> cv;  // this curve's control points, radius in w (pinned phantoms included)
    std::vector<uint32_t> cc; // their colours (RtPackVertexColor; the phantoms take their end's)
    bool const coloured = pointColours && pointColours->size() == points.size();
    auto packed = [&](size_t i) -> uint32_t {
        if (!coloured) return 0xFFFFFFFFu;
        GfVec3f const &c = (*pointColours)[i];
        float const rgba[4] = {c[0], c[1], c[2], 1.0f};
        return RtPackVertexColor(rgba);
    };
    // room for every segment at once: a list grown by doubling holds up to three times its size while it moves
    size_t room = 0;
    for (int const n : counts) room += size_t(std::max(topoBezier ? n / 3 : (periodic ? n : n - 1), 0));
    out.reserve(out.size() + room);
    if (outSrc) outSrc->reserve(outSrc->size() + room);
    size_t pIdx = 0, vIdx = 0;
    uint32_t strand = 0;  // the curves with a segment so far
    for (size_t c = 0; c < counts.size(); ++c) {
        int const n = counts[c];
        size_t const before = out.size();
        // varying values on this curve: one per span boundary (USD): segments + 1, or segments when periodic
        int segs = 0;
        if (n >= 2) {
            if (topoBezier) segs = periodic ? n / 3 : (n >= 4 ? (n - 4) / 3 + 1 : 0);
            else if (topoWindow) segs = periodic ? n : (pinned ? n - 1 : std::max(n - 3, 0));
            else segs = periodic ? n : n - 1;
        }
        int const nVarying = periodic ? segs : (segs > 0 ? segs + 1 : 0);
        bool const lines = segs <= 0 && n >= 2;  // too short for its basis
        if (lines) segs = periodic ? n : n - 1;
        bool const bezier = topoBezier && !lines;
        bool const window = topoWindow && !lines;
        basisType = lines ? uint32_t(RT_CURVE_BASIS_LINEAR) : topoBasis;
        if (n < 2 || pIdx + size_t(n) > points.size()) {
            pIdx += size_t(std::max(n, 0));
            vIdx += size_t(std::max(nVarying, 0));
            continue;
        }
        CurveRadii(widthsPv, int(c), pIdx, n, vIdx, nVarying, bezier, window, periodic, radii);
        cv.clear();
        cc.clear();
        auto push = [&](GfVec3f const &p, float r, uint32_t col) {
            cv.emplace_back(p[0], p[1], p[2], r);
            cc.push_back(col);
        };
        if (window && pinned) {
            float const rPhantom0 = radii[0] * 2.0f - (n >= 2 ? radii[1] : radii[0]);
            push(points[pIdx] * 2.0f - points[pIdx + 1], rPhantom0, packed(pIdx));
        }
        for (int j = 0; j < n; ++j) push(points[pIdx + size_t(j)], radii[size_t(j)], packed(pIdx + size_t(j)));
        if (window && pinned) {
            size_t const last = pIdx + size_t(n) - 1;
            float const rLast = radii[size_t(n) - 1];
            float const rPrev = n >= 2 ? radii[size_t(n) - 2] : rLast;
            float const rPhantomN = rLast * 2.0f - rPrev;
            push(points[last] * 2.0f - points[last - 1], rPhantomN, packed(last));
        }
        int const m = int(cv.size());

        for (int s = 0; s < segs; ++s) {
            RtCurveSegment g;
            g.basisStrand = basisType | (strand << 2);
            g.flags = RtPackCurveFlags(flags, float(s) / float(segs), float(s + 1) / float(segs));
            int const start = bezier ? s * 3 : s;
            // the segment's ends among the control points: a Bezier span's first and last, a B-spline / Catmull-Rom
            // window's middle two, a linear span's two
            int const e0 = window ? start + 1 : start;
            int const e1 = bezier ? start + 3 : start + 1 + (window ? 1 : 0);
            g.color0 = cc[size_t(e0 % m)];
            g.color1 = cc[size_t(e1 % m)];
            int const nCtl = basisType == RT_CURVE_BASIS_LINEAR ? 2 : 4;
            bool degenerate = true;
            for (int k = 0; k < 4; ++k) {
                int const ki = std::min(k, nCtl - 1);  // linear: p[2] = p[3] = p[1]
                GfVec4f const &q = cv[size_t((start + ki) % m)];
                g.p[k][0] = q[0];
                g.p[k][1] = q[1];
                g.p[k][2] = q[2];
                g.p[k][3] = q[3];
                GfVec3f const d0(g.p[0][0], g.p[0][1], g.p[0][2]);
                if (k > 0 && (GfVec3f(q[0], q[1], q[2]) - d0).GetLength() >= 1e-6f) degenerate = false;
            }
            if (degenerate) continue;  // every control point on one spot: nothing to draw or hit
            out.push_back(g);
            if (outSrc) {
                auto mapPt = [&](int ce) -> uint32_t {
                    int ci = ce % m;
                    if (window && pinned) ci = std::clamp(ci - 1, 0, n - 1);
                    else ci = std::clamp(ci, 0, n - 1);
                    return uint32_t(pIdx + size_t(ci));
                };
                uint32_t const sv0 = nVarying > 0 ? uint32_t(vIdx + size_t(s % nVarying)) : uint32_t(vIdx);
                uint32_t const sv1 =
                    nVarying > 0 ? uint32_t(vIdx + size_t(periodic ? ((s + 1) % nVarying) : std::min(s + 1, nVarying - 1)))
                                 : uint32_t(vIdx);
                outSrc->push_back({uint32_t(c), mapPt(e0), mapPt(e1), sv0, sv1});
            }
        }
        if (out.size() > before) ++strand;
        pIdx += size_t(n);
        vIdx += size_t(nVarying);
    }
}

}  // namespace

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
    SdfPath const &id = GetId();
    if (*bits & HdChangeTracker::DirtyMaterialId) SetMaterialId(sd->GetMaterialId(id));

    HdBasisCurvesTopology topo = GetBasisCurvesTopology(sd);
    VtVec3fArray points = sd->Get(id, HdTokens->points).GetWithDefault<VtVec3fArray>();
    Primvar widthsPv = FindPrimvar(sd, id, HdTokens->widths);
    VtIntArray const &counts = topo.GetCurveVertexCounts();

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
    bool const cubicCurves = topo.GetCurveType() == HdTokens->cubic;
    bool const bezierCurves = cubicCurves && topo.GetCurveBasis() == HdTokens->bezier;
    bool const periodicCurves = topo.GetCurveWrap() == HdTokens->periodic;
    bool const pinnedCurves = topo.GetCurveWrap() == HdTokens->pinned;

    RtMeshData d;
    bool const ribbon = !FindPrimvar(sd, id, HdTokens->normals).value.IsEmpty();
    // the strands' colours per point (colourAt)
    std::vector<GfVec3f> pointColours;
    if (strandColors) {
        pointColours.assign(points.size(), constColor);
        size_t cIdx = 0, cvIdx = 0;
        for (size_t c = 0; c < counts.size(); ++c) {
            int const n = counts[c];
            int segs = 0;
            if (n >= 2) {
                if (!cubicCurves) segs = periodicCurves ? n : n - 1;
                else if (bezierCurves) segs = periodicCurves ? n / 3 : (n >= 4 ? (n - 4) / 3 + 1 : 0);
                else segs = periodicCurves ? n : (pinnedCurves ? n - 1 : std::max(n - 3, 0));
            }
            int const nVarying = periodicCurves ? segs : (segs > 0 ? segs + 1 : 0);
            for (int j = 0; j < n && cIdx + size_t(j) < points.size(); ++j) {
                pointColours[cIdx + size_t(j)] = colourAt(c, cIdx, n, j, cvIdx, nVarying);
            }
            cIdx += size_t(std::max(n, 0));
            cvIdx += size_t(std::max(nVarying, 0));
        }
    }
    std::vector<CurveSegSrc> segSrcs;
    auto segments = std::make_shared<std::vector<RtCurveSegment>>();
    ExtractCurveSegments(topo, points, widthsPv, ribbon, strandColors ? &pointColours : nullptr, *segments,
                         &segSrcs);
    size_t const strands = segSrcs.empty() ? 0 : size_t(segments->back().basisStrand >> 2) + 1;
    d.curveSegments = std::move(segments);
    // Custom primvars on curves (RT_PRIMVAR_*): one value a strand, or one at each segment's start and the strand's end,
    // only the floats it has. A float4 at both ends of every segment, for each of a groom's five, was 112 bytes a
    // segment: more than the segment, and held three times over.
    EachCustomPrimvar(sd, id, [&](RawCustomPrimvar &&rp) {
        size_t const rawCount = rp.rawF4.size() / 4;
        // (the strands' colours are in the segments)
        if (rawCount == 0 || (hasRostrumColor && rp.name == "rostrumColor")) return;
        auto put = [&](std::vector<float> &to, uint32_t i) {
            size_t const at = (i < rawCount ? size_t(i) : 0) * 4;
            to.insert(to.end(), rp.rawF4.begin() + at, rp.rawF4.begin() + at + rp.components);
        };
        RtMeshData::CustomPrimvar cp;
        cp.name = rp.name;
        cp.components = rp.components;
        if (rp.interp == HdInterpolationConstant) {
            cp.domain = RT_PRIMVAR_CONSTANT;
            cp.dataF4.assign(rp.rawF4.begin(), rp.rawF4.begin() + 4);
        } else if (rp.interp == HdInterpolationUniform) {
            cp.domain = RT_PRIMVAR_CURVE_UNIFORM;
            cp.dataF4.reserve((strands * rp.components + 3) & ~size_t(3));
            for (size_t s = 0; s < segSrcs.size(); ++s)
                if (s == 0 || segSrcs[s].curve != segSrcs[s - 1].curve) put(cp.dataF4, segSrcs[s].curve);
        } else {
            bool const varying = rp.interp == HdInterpolationVarying;
            cp.domain = RT_PRIMVAR_CURVE_VERTEX;
            cp.dataF4.reserve(((segSrcs.size() + strands) * rp.components + 3) & ~size_t(3));
            for (size_t s = 0; s < segSrcs.size(); ++s) {
                CurveSegSrc const &ss = segSrcs[s];
                put(cp.dataF4, varying ? ss.v0 : ss.p0);
                if (s + 1 == segSrcs.size() || segSrcs[s + 1].curve != ss.curve) put(cp.dataF4, varying ? ss.v1 : ss.p1);
            }
        }
        cp.dataF4.resize((cp.dataF4.size() + 3) & ~size_t(3), 0.0f);
        if (!cp.dataF4.empty()) d.customPrimvars.push_back(std::move(cp));
    });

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

    std::lock_guard<std::mutex> g(_scene->lock);
    _scene->meshes[id] = std::move(d);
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
            d.vertices.push_back(hv);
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
    _scene->meshes[id] = std::move(d);
    *bits = HdChangeTracker::Clean;
}

PXR_NAMESPACE_CLOSE_SCOPE
