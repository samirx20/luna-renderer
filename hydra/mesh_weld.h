// What a mesh's corners become before Luna has them (mesh.cpp Sync): its primvars read a corner, turned if it is closed
// and inside out, its shared tangents, and the corners whose vertices are one welded. Its own header: a core test
// (core/tests/first_draw_test.cpp) holds it to the plain loops it was, bit for bit.
// A big mesh's corners are worked out on every thread, a block at a time, and joined in their order on one: the numbers,
// and the sums of floats, are those of one thread going through them.
#pragma once

#include "key_index.h"
#include "scene.h"

#include <pxr/base/gf/half.h>
#include <pxr/base/gf/traits.h>
#include <pxr/base/gf/vec2d.h>
#include <pxr/base/gf/vec2h.h>
#include <pxr/base/gf/vec3h.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/gf/vec4h.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/enums.h>

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <tbb/task_arena.h>

#include <cstring>
#include <tuple>
#include <utility>

PXR_NAMESPACE_OPEN_SCOPE

namespace rt_weld {

using rostrum_mesh::Key8;
using rostrum_mesh::KeyIndex;

// `each(from, to)` over the parts of 0..n, on every thread once there are more than `grain`. Kept to itself: Hydra reads
// the prims side by side, and a thread that waits here may not begin another prim's Sync inside this one.
template <class Each> void InParts(size_t n, size_t grain, Each const &each)
{
    if (n == 0) return;
    if (n <= grain) {
        each(size_t(0), n);
        return;
    }
    tbb::this_task_arena::isolate([&] {
        tbb::parallel_for(tbb::blocked_range<size_t>(0, n, grain),
                          [&](tbb::blocked_range<size_t> const &r) { each(r.begin(), r.end()); });
    });
}

struct Primvar {
    VtValue value;
    HdInterpolation interp = HdInterpolationConstant;
};

// A primvar read once a corner of the mesh: its values where Hydra holds them, found once. (The Primvar outlives it.)
template <class T> struct Column {
    T const *values = nullptr;
    size_t count = 0;
    HdInterpolation interp = HdInterpolationConstant;

    explicit Column(Primvar const &pv) : interp(pv.interp)
    {
        if (!pv.value.IsHolding<VtArray<T>>()) return;
        VtArray<T> const &a = pv.value.UncheckedGet<VtArray<T>>();
        values = a.cdata();
        count = a.size();
    }

    bool Read(uint32_t face, uint32_t point, uint32_t corner, T *out) const
    {
        size_t const i = interp == HdInterpolationConstant      ? 0
                         : interp == HdInterpolationUniform     ? face
                         : interp == HdInterpolationFaceVarying ? corner
                                                                : point;
        if (i >= count) return false;
        *out = values[i];
        return true;
    }
};

// One value of a primvar as a float4: a number in x, y and z, what a vector lacks 0, and w 1.
template <class T> void AsFloat4(T const &x, float *out)
{
    out[3] = 1.0f;
    if constexpr (GfIsGfVec<T>::value) {
        out[2] = 0.0f;
        for (size_t c = 0; c < T::dimension; ++c) out[c] = float(x[c]);
    } else {
        out[0] = out[1] = out[2] = float(x);
    }
}

// `v`'s values, if it holds a T or an array of them.
template <class T> bool TakeFloat4(VtValue const &v, uint32_t &outComps, std::vector<float> &outF4)
{
    T const *from = nullptr;
    size_t count = 0;
    if (v.IsHolding<T>()) {
        from = &v.UncheckedGet<T>();
        count = 1;
    } else if (v.IsHolding<VtArray<T>>()) {
        from = v.UncheckedGet<VtArray<T>>().cdata();
        count = v.UncheckedGet<VtArray<T>>().size();
    }
    if (count == 0) return false;
    if constexpr (GfIsGfVec<T>::value) outComps = uint32_t(T::dimension);
    else outComps = 1;
    outF4.resize(count * 4);
    float *const to = outF4.data();
    InParts(count, 65536, [&](size_t a, size_t b) {
        for (size_t i = a; i < b; ++i) AsFloat4(from[i], to + i * 4);
    });
    return true;
}

template <class... T> bool TakeFloat4Of(VtValue const &v, uint32_t &outComps, std::vector<float> &outF4)
{
    return (TakeFloat4<T>(v, outComps, outF4) || ...);
}

// A primvar as the engine's float4s, and how many of each four it has; false: not numbers, or none.
inline bool ReadPrimvarAsFloat4(VtValue const &v, uint32_t &outComps, std::vector<float> &outF4)
{
    outF4.clear();
    return TakeFloat4Of<float, double, int, GfHalf, GfVec2f, GfVec2d, GfVec2h, GfVec3f, GfVec3d, GfVec3h, GfVec4f, GfVec4d,
                        GfVec4h>(v, outComps, outF4);
}

struct RawCustomPrimvar {
    std::string name;
    HdInterpolation interp = HdInterpolationConstant;
    uint32_t components = 1;
    std::vector<float> rawF4;
};

inline uint32_t HashCornerCustomPrimvars(std::vector<RawCustomPrimvar> const &rawPvs, uint32_t corner)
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

// Float bits for exact welding keys (-0 folds into +0).
inline uint32_t Bits(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u == 0x80000000u ? 0u : u;
}

// A mesh's triangles before welding, three corners each: which of the prim's face-vertices each corner is. What lies
// there is read from Hydra's own arrays when it is asked for: a mesh of two million triangles has six million corners,
// and one's values are 88 bytes.
struct Corners {
    std::vector<uint32_t> at;             // each corner's face-vertex (its entry of faceVertexIndices)
    std::vector<uint32_t> const &faces;   // each triangle's Hydra face
    int const *pointOf;                   // each face-vertex's point (faceVertexIndices)
    GfVec3f const *points;
    Column<GfVec3f> normals;
    std::vector<GfVec3f> smooth;          // each point's normal, where none are authored
    Column<GfVec2f> st;
    bool turned = false;                  // AutoOrientClosed turned the mesh: the normals too

    uint32_t Face(size_t i) const { return faces[i / 3]; }
    uint32_t Point(size_t i) const { return uint32_t(pointOf[at[i]]); }
    GfVec3f const &Pos(size_t i) const { return points[Point(i)]; }
    GfVec3f Normal(size_t i) const
    {
        GfVec3f N(0, 1, 0);
        if (!normals.Read(Face(i), Point(i), at[i], &N) && !smooth.empty()) N = smooth[Point(i)];
        if (N.GetLength() > 1e-12f) N.Normalize();
        else N = GfVec3f(0, 1, 0);
        return turned ? -N : N;
    }
    GfVec2f Uv(size_t i) const
    {
        GfVec2f uv(0, 0);
        st.Read(Face(i), Point(i), at[i], &uv);
        return uv;
    }
};

// MikkTSpace tangents (Morten Mikkelsen's method, as Blender / glTF / Unreal bake normal maps against): per triangle,
// the UV-derived tangent and the handedness of its UV mapping; each corner takes the tangent projected into its
// normal's plane, weighted by the corner angle, summed over every corner that shares the same position, normal, UV
// and handedness (so smooth shells share one frame, while UV seams, hard edges and mirrored shells split). The sum is
// re-projected and normalised per corner; w = the bitangent sign (B = cross(N, T) * w). Not bit-exact with the
// reference library (it has no degenerate-triangle neighbour search: a corner with no usable UV direction anywhere
// in its group takes any perpendicular), but the same frames on every well-formed mesh. Returns the groups, and each
// corner's own in `groupOf`; TangentFrom makes a corner's tangent of its group's sum.
struct TangentGroup {
    GfVec3f sum{0.0f};
    float sign = 1.0f;
};
constexpr size_t kTriangleBlock = 8192;  // what one block works out stays in the processor's cache (1.5 MB)
constexpr size_t kAhead = 12;            // corners between a key's place being asked for and read

inline std::vector<TangentGroup> ComputeTangents(Corners const &corners, std::vector<uint32_t> &groupOf)
{
    size_t const triangles = corners.at.size() / 3;
    KeyIndex index(triangles * 3 / 4);
    std::vector<TangentGroup> groups;
    groups.reserve(triangles * 3 / 4 + 1);
    groupOf.resize(corners.at.size());
    struct Share {
        Key8 key;
        uint64_t hash;
        GfVec3f share;
    };
    std::vector<Share> made(std::min(triangles, kTriangleBlock) * 3);
    for (size_t first = 0; first < triangles; first += kTriangleBlock) {
        size_t const count = std::min(kTriangleBlock, triangles - first);
        InParts(count, 1024, [&](size_t a, size_t b) {
            for (size_t t = a; t < b; ++t) {
                size_t const i = (first + t) * 3;
                GfVec3f P[3], N[3], share[3];
                GfVec2f UV[3];
                for (int c = 0; c < 3; ++c) {
                    P[c] = corners.Pos(i + c);
                    N[c] = corners.Normal(i + c);
                    UV[c] = corners.Uv(i + c);
                }
                float const w = TriangleTangents(P, N, UV, share);
                for (int c = 0; c < 3; ++c) {
                    Share &out = made[t * 3 + c];
                    out.key = Key8{};
                    out.key.k[0] = Bits(P[c][0]);
                    out.key.k[1] = Bits(P[c][1]);
                    out.key.k[2] = Bits(P[c][2]);
                    out.key.k[3] = RtOctEncodeSnorm16(N[c][0], N[c][1], N[c][2]);
                    out.key.k[4] = Bits(UV[c][0]);
                    out.key.k[5] = Bits(UV[c][1]);
                    out.key.k[6] = w < 0.0f ? 1u : 0u;
                    out.hash = KeyIndex::hash(out.key);
                    out.share = share[c];
                }
            }
        });
        for (size_t j = 0; j < count * 3; ++j) {
            if (j + kAhead < count * 3) index.prefetch(made[j + kAhead].hash);
            size_t const i = first * 3 + j;
            Share const &m = made[j];
            uint32_t group = 0;
            bool found = false;
            // a face's triangles share two corners each: the same face-vertex, the same key but for the sign
            size_t const t = i - i % 3;
            for (size_t k = t >= 3 ? t - 3 : t; k < t && !found; ++k) {
                if (corners.at[k] != corners.at[i]) continue;
                group = groupOf[k];
                found = (groups[group].sign < 0.0f) == (m.key.k[6] == 1u);
            }
            if (!found) {
                bool isNew = false;
                std::tie(group, isNew) = index.add(m.key, m.hash);
                if (isNew) groups.push_back({GfVec3f(0.0f), m.key.k[6] == 1u ? -1.0f : 1.0f});
            }
            groups[group].sum += m.share;
            groupOf[i] = group;
        }
    }
    return groups;
}

// Auto-orient strictly closed, watertight meshes with inverted (negative-volume) winding (e.g., lathed glass
// corneas / lenses / lantern globes built clockwise): swaps each triangle's last two corners and flips its normals.
// Open shells / terrains have non-zero directed edge balance and are never modified. True: it turned the mesh.
inline bool AutoOrientClosed(Corners &corners)
{
    if (corners.at.size() < 12) return false;
    auto quantKey = [](GfVec3f const &p) -> uint64_t {
        uint64_t qx = uint64_t(int64_t(std::llround(double(p[0]) * 1e5)));
        uint64_t qy = uint64_t(int64_t(std::llround(double(p[1]) * 1e5)));
        uint64_t qz = uint64_t(int64_t(std::llround(double(p[2]) * 1e5)));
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
    size_t const triCount = corners.at.size() / 3;
    // is it closed: each edge once each way (whole numbers, added in any order)
    auto balanceOf = [&](size_t from, size_t to) {
        uint64_t sum = 0;
        for (size_t t = from; t < to; ++t) {
            uint64_t const k[3] = {quantKey(corners.Pos(t * 3)), quantKey(corners.Pos(t * 3 + 1)), quantKey(corners.Pos(t * 3 + 2))};
            for (int e = 0; e < 3; ++e) {
                uint64_t const a = k[e], b = k[(e + 1) % 3];
                if (a < b) sum += edgeHash(a, b);
                else if (b < a) sum -= edgeHash(b, a);
            }
        }
        return sum;
    };
    uint64_t edgeBalance = 0;
    tbb::this_task_arena::isolate([&] {
        edgeBalance = tbb::parallel_reduce(
            tbb::blocked_range<size_t>(0, triCount, 4096), uint64_t(0),
            [&](tbb::blocked_range<size_t> const &r, uint64_t sum) { return sum + balanceOf(r.begin(), r.end()); },
            [](uint64_t a, uint64_t b) { return a + b; });
    });
    if (edgeBalance != 0) return false;
    // which way: the volume it holds
    double signedVol = 0.0;
    for (size_t t = 0; t < triCount; ++t) {
        GfVec3f const &p0 = corners.Pos(t * 3 + 0), &p1 = corners.Pos(t * 3 + 1), &p2 = corners.Pos(t * 3 + 2);
        double x0 = p0[0], y0 = p0[1], z0 = p0[2];
        double x1 = p1[0], y1 = p1[1], z1 = p1[2];
        double x2 = p2[0], y2 = p2[1], z2 = p2[2];
        signedVol += (x0 * (y1 * z2 - y2 * z1) + y0 * (z1 * x2 - z2 * x1) + z0 * (x1 * y2 - x2 * y1)) / 6.0;
    }
    if (signedVol >= -1e-12) return false;
    for (size_t t = 0; t < triCount; ++t) std::swap(corners.at[t * 3 + 1], corners.at[t * 3 + 2]);
    corners.turned = true;
    return true;
}

// What a vertex has beside its place, normal, tangent and UV, where the mesh has any.
struct WeldValues {
    Column<GfVec2f> uv1;
    Column<GfVec3f> color;
    Column<float> opacity, mask;
    bool hasUv1 = false, hasMask = false;
    bool colorVaries = false, opacityVaries = false;
    GfVec3f constColor{1.0f};  // every vertex's where only the opacity varies
    std::vector<RawCustomPrimvar> const &custom;

    bool HasColor() const { return colorVaries || opacityVaries; }
};

// Weld: corners whose GPU vertex would be identical (position, packed normal / tangent + handedness, UVs, packed colour,
// mask) share one index. Smooth shells collapse to ~1 vertex per point; hard edges, UV seams and mirrored-tangent splits
// keep their own vertices because one of those fields differs. A group of shared tangents is one position, packed normal,
// UV and handedness already: what is left to tell apart is the packed tangent (its vertices in a chain, nearly always
// one), or that and the values only some meshes have.
// `d.indices` comes in as each corner's group and goes out as its vertex; `d`'s vertices, points and values are made.
// Returns each vertex's first corner.
inline std::vector<uint32_t> WeldCorners(Corners const &corners, std::vector<TangentGroup> const &groups,
                                         WeldValues const &values, RtMeshData &d)
{
    constexpr uint32_t kNone = 0xFFFFFFFFu;
    constexpr size_t kBlock = kTriangleBlock * 3;
    size_t const cornerCount = corners.at.size();
    bool const hasUv1 = values.hasUv1, hasMask = values.hasMask, hasColor = values.HasColor();
    bool const more = hasUv1 || hasColor || hasMask || !values.custom.empty();
    std::vector<uint32_t> lastOf(more ? 0 : groups.size(), kNone), before;  // a group's last vertex, each one's before it
    KeyIndex weld(more ? groups.size() : 0);
    size_t const room = groups.size() + 16;
    d.vertices.reserve(room);
    d.vertexPoint.reserve(room);
    if (hasUv1) d.uv1.reserve(room);
    if (hasMask) d.maskShade.reserve(room);
    std::vector<uint32_t> kept;
    kept.reserve(room);
    struct Made {
        RtGpuVertex v;
        Key8 key;  // (`more` alone)
        uint64_t hash;
        GfVec2f uv1;
        float shade;
    };
    std::vector<Made> made(std::min(cornerCount, kBlock));
    struct Before {
        uint32_t at = kNone, group = kNone, vertex = kNone;
    } last[3], now[3];  // the triangle before this one's corners, and this one's
    for (size_t first = 0; first < cornerCount; first += kBlock) {
        size_t const count = std::min(kBlock, cornerCount - first);
        InParts(count, 3072, [&](size_t from, size_t to) {
            for (size_t j = from; j < to; ++j) {
                size_t const i = first + j;
                uint32_t const group = d.indices[i], face = corners.Face(i), point = corners.Point(i), corner = corners.at[i];
                GfVec3f const &pos = corners.points[point];
                GfVec3f const N = corners.Normal(i), T = TangentFrom(N, groups[group].sum);
                GfVec2f const uv = corners.Uv(i);
                float const tangent[4] = {T[0], T[1], T[2], groups[group].sign};
                Made &m = made[j];
                RtGpuVertex v{};
                for (int k = 0; k < 3; ++k) v.pos[k] = pos[k];
                v.normalOct = RtOctEncodeSnorm16(N[0], N[1], N[2]);
                v.uv0[0] = uv[0];
                v.uv0[1] = uv[1];
                v.tangentOctSign = RtTangentEncode(tangent);
                v.colorRgba8 = RT_VERTEX_COLOR_NONE;
                if (more) {
                    m.uv1 = GfVec2f(0, 0);
                    m.shade = 1.0f;
                    if (hasUv1) values.uv1.Read(face, point, corner, &m.uv1);
                    if (hasMask) values.mask.Read(face, point, corner, &m.shade);
                    if (hasColor) {
                        GfVec3f c = values.constColor;
                        float a = 1.0f;
                        if (values.colorVaries) values.color.Read(face, point, corner, &c);
                        if (values.opacityVaries) values.opacity.Read(face, point, corner, &a);
                        float const rgba[4] = {c[0], c[1], c[2], a};
                        if (c[0] < 1.0f || c[1] < 1.0f || c[2] < 1.0f || a < 1.0f) v.colorRgba8 = RtPackVertexColor(rgba);
                    }
                    m.key = Key8{};
                    m.key.k[0] = group;
                    m.key.k[1] = v.tangentOctSign;
                    m.key.k[2] = v.colorRgba8;
                    m.key.k[3] = Bits(m.uv1[0]);
                    m.key.k[4] = Bits(m.uv1[1]);
                    m.key.k[5] = Bits(m.shade);
                    m.key.k[6] = values.custom.empty() ? 0u : HashCornerCustomPrimvars(values.custom, corner);
                    m.hash = KeyIndex::hash(m.key);
                }
                m.v = v;
            }
        });
        for (size_t j = 0; j < count; ++j) {
            if (more && j + kAhead < count) weld.prefetch(made[j + kAhead].hash);
            size_t const i = first + j;
            uint32_t const group = d.indices[i], corner = corners.at[i];
            Made const &m = made[j];
            uint32_t at = kNone;
            bool isNew = false;
            for (Before const &b : last)
                if (b.at == corner && b.group == group) at = b.vertex;  // the same corner of the same face: its vertex
            if (at == kNone && more) {
                std::tie(at, isNew) = weld.add(m.key, m.hash);  // (numbered as d.vertices is)
            } else if (at == kNone) {
                for (at = lastOf[group]; at != kNone && d.vertices[at].tangentOctSign != m.v.tangentOctSign;) at = before[at];
                isNew = at == kNone;
                if (isNew) {
                    at = uint32_t(d.vertices.size());
                    before.push_back(lastOf[group]);
                    lastOf[group] = at;
                }
            }
            if (isNew) {
                d.vertices.push_back(m.v);
                d.vertexPoint.push_back(corners.Point(i));
                if (hasUv1) d.uv1.push_back(m.uv1);
                if (hasMask) d.maskShade.push_back(m.shade);
                kept.push_back(uint32_t(i));
            }
            d.indices[i] = at;
            now[i % 3] = {corner, group, at};
            if (i % 3 == 2) std::copy(now, now + 3, last);
        }
    }
    return kept;
}

// Corners the weld joined though their points differ (`indexPoint`, each corner's), given vertices of their own again:
// `indices` and `vertexPoint` take them, numbered on from the last, and what comes back is each new one's old vertex.
inline std::vector<uint32_t> UnweldCorners(std::vector<uint32_t> &indices, std::vector<uint32_t> const &indexPoint,
                                           std::vector<uint32_t> &vertexPoint)
{
    constexpr uint32_t kNone = 0xFFFFFFFFu;
    uint32_t const had = uint32_t(vertexPoint.size());
    uint32_t points = 0;
    for (uint32_t p : indexPoint) points = std::max(points, p + 1);
    // a point's last new vertex, and each one's before it: nearly always one
    std::vector<uint32_t> lastOf(points, kNone), before, from;
    for (size_t i = 0; i < indices.size(); ++i) {
        uint32_t const v = indices[i], p = indexPoint[i];
        if (vertexPoint[v] == p) continue;
        uint32_t n = lastOf[p];
        while (n != kNone && from[n] != v) n = before[n];
        if (n == kNone) {
            n = uint32_t(from.size());
            from.push_back(v);
            before.push_back(lastOf[p]);
            lastOf[p] = n;
            vertexPoint.push_back(p);
        }
        indices[i] = had + n;
    }
    return from;
}

}  // namespace rt_weld

PXR_NAMESPACE_CLOSE_SCOPE
