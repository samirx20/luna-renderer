#include "renderPass.h"
#include "delegate.h"
#include "heights.h"
#include "held_pictures.h"
#include "places.h"
#include "renderBuffer.h"
#include "prims.h"
#include "render_tags.h"
#include "mark_again.h"

#include <pxr/base/gf/half.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/range3f.h>
#include <pxr/base/gf/matrix4f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/hash.h>
#include <pxr/base/tf/stringUtils.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/types.h>
#include <pxr/imaging/hd/basisCurvesTopologySchema.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/materialSchema.h>
#include <pxr/imaging/hd/meshTopologySchema.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/renderPassState.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hio/image.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

constexpr float kPi = 3.14159265358979323846f;

// ROSTRUM_RT_SHARE_TRACE=1: one stderr line per step of the shared picture's handover (signal, take, drop, refuse,
// a pick while a picture is out), so a run shows every semReady signal matched by exactly one wait
bool ShareTrace()
{
    static bool const on = [] {
        char const *e = std::getenv("ROSTRUM_RT_SHARE_TRACE");
        return e && e[0] == '1';
    }();
    return on;
}

// LUNA-NEXT rank 6: hands the engine a mesh's per-vertex positions (and shutter normals when available at both
// shutter samples) at shutter open / close (deformation blur) when its points deform over the shutter OR when it
// carries authored `velocities` (liquids with changing topology, particles), provided its uploaded vertices are its
// own (`plain`: not diced, not displaced); clears them otherwise. `syncedEach`: the scene is synced for each time of the
// shutter, so points that Hydra has at each are where they belong already; those with velocities alone are not.
void SyncMeshDeform(RtRenderer *rt, uint64_t meshId, RtMeshData const &m, size_t uploaded, bool plain,
                    float shutterOpen, float shutterClose, float fps, bool syncedEach)
{
    if (!plain || uploaded == 0 || (syncedEach && !m.pointsT0.empty())) {
        rt_set_mesh_deform_motion(rt, meshId, nullptr, nullptr, nullptr, nullptr, 0u);
        return;
    }
    size_t const np = m.pointsT0.size();
    if (np > 0 && m.pointsT1.size() == np && m.vertexPoint.size() == uploaded) {
        std::vector<float> a(uploaded * 3), b(uploaded * 3);
        for (size_t i = 0; i < uploaded; ++i) {
            uint32_t const p = m.vertexPoint[i];
            if (p >= np) {
                rt_set_mesh_deform_motion(rt, meshId, nullptr, nullptr, nullptr, nullptr, 0u);
                return;
            }
            for (int k = 0; k < 3; ++k) {
                a[i * 3 + size_t(k)] = m.pointsT0[p][k];
                b[i * 3 + size_t(k)] = m.pointsT1[p][k];
            }
        }
        std::vector<float> na, nb;
        if (m.normalsT0.size() == uploaded && m.normalsT1.size() == uploaded) {
            na.resize(uploaded * 3);
            nb.resize(uploaded * 3);
            for (size_t i = 0; i < uploaded; ++i) {
                for (int k = 0; k < 3; ++k) {
                    na[i * 3 + size_t(k)] = m.normalsT0[i][k];
                    nb[i * 3 + size_t(k)] = m.normalsT1[i][k];
                }
            }
        }
        rt_set_mesh_deform_motion(rt, meshId, a.data(), b.data(), na.empty() ? nullptr : na.data(),
                                  nb.empty() ? nullptr : nb.data(), uint32_t(uploaded));
        return;
    }
    // Velocity-based deformation blur (liquids / particles)
    if (m.vertexVelocities.size() == uploaded && shutterClose > shutterOpen && fps > 0.0f) {
        float const dt0 = shutterOpen / fps;
        float const dt1 = shutterClose / fps;
        bool const hasAcc = m.vertexAccelerations.size() == uploaded;
        std::vector<float> a(uploaded * 3), b(uploaded * 3);
        for (size_t i = 0; i < uploaded; ++i) {
            GfVec3f const pBase(m.vertices[i].pos[0], m.vertices[i].pos[1], m.vertices[i].pos[2]);
            GfVec3f const &v = m.vertexVelocities[i];
            GfVec3f const acc = hasAcc ? m.vertexAccelerations[i] : GfVec3f(0.0f);
            GfVec3f const p0 = pBase + v * dt0 + acc * (0.5f * dt0 * dt0);
            GfVec3f const p1 = pBase + v * dt1 + acc * (0.5f * dt1 * dt1);
            for (int k = 0; k < 3; ++k) {
                a[i * 3 + size_t(k)] = p0[k];
                b[i * 3 + size_t(k)] = p1[k];
            }
        }
        rt_set_mesh_deform_motion(rt, meshId, a.data(), b.data(), nullptr, nullptr, uint32_t(uploaded));
        return;
    }
    rt_set_mesh_deform_motion(rt, meshId, nullptr, nullptr, nullptr, nullptr, 0u);
}

uint32_t CryptoRotl(uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }

uint32_t Murmur3_32(std::string const &s)
{
    auto const *d = reinterpret_cast<unsigned char const *>(s.data());
    size_t const n = s.size(), blocks = n / 4;
    uint32_t const c1 = 0xcc9e2d51u, c2 = 0x1b873593u;
    uint32_t h = 0;
    for (size_t i = 0; i < blocks; ++i) {
        uint32_t k = uint32_t(d[i * 4]) | (uint32_t(d[i * 4 + 1]) << 8) | (uint32_t(d[i * 4 + 2]) << 16) |
                     (uint32_t(d[i * 4 + 3]) << 24);
        k = CryptoRotl(k * c1, 15) * c2;
        h = CryptoRotl(h ^ k, 13) * 5u + 0xe6546b64u;
    }
    unsigned char const *tail = d + blocks * 4;
    uint32_t k = 0;
    switch (n & 3) {
        case 3: k ^= uint32_t(tail[2]) << 16; [[fallthrough]];
        case 2: k ^= uint32_t(tail[1]) << 8; [[fallthrough]];
        case 1: k ^= tail[0]; h ^= CryptoRotl(k * c1, 15) * c2;
    }
    h ^= uint32_t(n);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    return h ^ (h >> 16);
}

float CryptoHashToFloat(uint32_t h)
{
    uint32_t const exponent = (h >> 23) & 255u;
    if (exponent == 0u || exponent == 255u) h ^= 1u << 23;
    float f = 0.0f;
    std::memcpy(&f, &h, 4);
    return f;
}

std::string CryptoAssetName(SdfPath const &p)
{
    SdfPathVector const prefixes = p.GetPrefixes();
    if (prefixes.size() >= 2 && prefixes[0] == SdfPath("/World")) {
        return SdfPath("/World").AppendChild(prefixes[1].GetNameToken()).GetString();
    }
    return p.GetString();
}

// Runs fn(row0, row1) over [0, rows) split into runs, on up to 8 threads (the calling thread alone for small jobs).
template <class F> void ParallelRows(size_t rows, size_t rowElems, F const &fn)
{
    unsigned const hw = std::max(1u, std::thread::hardware_concurrency());
    size_t threads = std::min<size_t>({size_t(8), size_t(hw), rows});
    if (rows * rowElems < (size_t(1) << 16)) threads = 1;
    if (threads <= 1) {
        fn(size_t(0), rows);
        return;
    }
    size_t const per = (rows + threads - 1) / threads;
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (size_t r0 = 0; r0 < rows; r0 += per) pool.emplace_back([&fn, r0, per, rows] { fn(r0, std::min(rows, r0 + per)); });
    for (std::thread &t : pool) t.join();
}

// A float / half / 8 / 16-bit image as linear RGBA32F, top row first, negatives clamped to 0. The format
// conversion runs on up to 8 threads (a 4K equirect is 8 M pixels).
static bool ReadHdriRgba32f(std::string const &path, uint32_t &outW, uint32_t &outH, std::vector<float> &outPixels)
{
    if (path.empty()) return false;
    HioImageSharedPtr img = HioImage::OpenForReading(path);
    if (!img) return false;
    int w = img->GetWidth(), h = img->GetHeight();
    if (w <= 0 || h <= 0) return false;

    HioImage::StorageSpec spec;
    spec.width = w;
    spec.height = h;
    spec.format = img->GetFormat();
    spec.flipped = false;
    HioType ty = HioGetHioType(spec.format);
    int n = HioGetComponentCount(spec.format);
    size_t bpp = HioGetDataSizeOfFormat(spec.format);
    std::vector<unsigned char> raw(size_t(w) * h * bpp);
    spec.data = raw.data();
    if (!img->Read(spec)) return false;

    outW = uint32_t(w);
    outH = uint32_t(h);
    outPixels.resize(size_t(w) * h * 4);
    float *const dst = outPixels.data();
    unsigned char const *const src = raw.data();
    size_t const rowPx = size_t(w);
    ParallelRows(size_t(h), rowPx, [&](size_t y0, size_t y1) {
        for (size_t i = y0 * rowPx; i < y1 * rowPx; ++i) {
            unsigned char const *p = src + i * bpp;
            float rgba[4] = {0, 0, 0, 1};
            for (int c = 0; c < std::min(n, 4); ++c) {
                if (ty == HioTypeFloat) rgba[c] = reinterpret_cast<float const *>(p)[c];
                else if (ty == HioTypeHalfFloat) rgba[c] = float(reinterpret_cast<GfHalf const *>(p)[c]);
                else if (ty == HioTypeUnsignedByte) rgba[c] = float(p[c]) / 255.0f;
                else if (ty == HioTypeUnsignedShort) rgba[c] = float(reinterpret_cast<uint16_t const *>(p)[c]) / 65535.0f;
            }
            if (n == 1) rgba[1] = rgba[2] = rgba[0];
            dst[i * 4 + 0] = std::max(0.0f, rgba[0]);
            dst[i * 4 + 1] = std::max(0.0f, rgba[1]);
            dst[i * 4 + 2] = std::max(0.0f, rgba[2]);
            dst[i * 4 + 3] = rgba[3];
        }
    });
    return true;
}

// A picture the machine has no memory to open: said once for each read, the scene drawn without it (never a throw out
// of a decode thread, which would end the program).
static void NoRoomForPicture(std::string const &path)
{
    TF_WARN("%s is too large for this machine's memory, so it isn't drawn: use a smaller copy", path.c_str());
}

bool LoadHdriRgba32f(std::string const &path, uint32_t &outW, uint32_t &outH, std::vector<float> &outPixels)
{
    try {
        return ReadHdriRgba32f(path, outW, outH, outPixels);
    } catch (std::bad_alloc const &) {
        std::vector<float>().swap(outPixels);
        NoRoomForPicture(path);
        return false;
    }
}

std::string ResolveUdimFirstTile(std::string const &path)
{
    size_t pos = path.find("<UDIM>");
    if (pos == std::string::npos) return path;
    std::string tile = path;
    tile.replace(pos, 6, "1001");
    return tile;
}

struct DispQuantPos {
    int64_t x = 0, y = 0, z = 0;
    bool operator==(DispQuantPos const &o) const { return x == o.x && y == o.y && z == o.z; }
};

struct DispQuantPosHash {
    size_t operator()(DispQuantPos const &p) const noexcept {
        uint64_t h = uint64_t(p.x) * 0x9E3779B97F4A7C15ULL;
        h ^= uint64_t(p.y) * 0xBF58476D1CE4E5B9ULL + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= uint64_t(p.z) * 0x94D049BB133111EBULL + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
        h ^= h >> 30;
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27;
        h *= 0x94D049BB133111EBULL;
        return size_t(h ^ (h >> 31));
    }
};

DispQuantPos MakeDispQuantPos(float x, float y, float z)
{
    return DispQuantPos{
        int64_t(std::llround(double(x) * 1e4)),
        int64_t(std::llround(double(y) * 1e4)),
        int64_t(std::llround(double(z) * 1e4)),
    };
}

RtHostVertex MidVertex(RtHostVertex const &a, RtHostVertex const &b)
{
    RtHostVertex m;
    for (int k = 0; k < 3; ++k) m.pos[k] = 0.5f * (a.pos[k] + b.pos[k]);
    for (int k = 0; k < 2; ++k) {
        m.uv[k] = 0.5f * (a.uv[k] + b.uv[k]);
        m.uv1[k] = 0.5f * (a.uv1[k] + b.uv1[k]);
    }
    for (int k = 0; k < 4; ++k) m.color[k] = 0.5f * (a.color[k] + b.color[k]);
    GfVec3f n(a.normal[0] + b.normal[0], a.normal[1] + b.normal[1], a.normal[2] + b.normal[2]);
    if (n.GetLength() > 1e-6f) n.Normalize();
    else n = GfVec3f(a.normal[0], a.normal[1], a.normal[2]);
    m.normal[0] = n[0]; m.normal[1] = n[1]; m.normal[2] = n[2];
    GfVec3f t(a.tangent[0] + b.tangent[0], a.tangent[1] + b.tangent[1], a.tangent[2] + b.tangent[2]);
    if (t.GetLength() > 1e-6f) t.Normalize();
    else t = GfVec3f(a.tangent[0], a.tangent[1], a.tangent[2]);
    m.tangent[0] = t[0]; m.tangent[1] = t[1]; m.tangent[2] = t[2]; m.tangent[3] = a.tangent[3];
    return m;
}

// Island `n`'s random number, 0..1, as triangle `t`'s in `out` (four floats each)
void SetIsland(std::vector<float> &out, size_t t, uint32_t n)
{
    uint32_t h = n + 0x9E3779B9u;
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h ^= h >> 16;
    out[t * 4] = out[t * 4 + 1] = out[t * 4 + 2] = float(h >> 8) * (1.0f / 16777216.0f);
    out[t * 4 + 3] = 1.0f;
}

// Each triangle's island number (Blender's Random per Island), 0..1 in a float4's x: an island is what the mesh's own faces
// hold together by their points, and its number goes by its first face, so it stays as the mesh bends. `faces` = the Hydra face
// of each triangle that is sent (a dicing's, a displaced one's). Empty: the mesh doesn't say its faces.
std::vector<float> IslandOfTris(RtMeshData const &m, std::vector<uint32_t> const &faces)
{
    size_t const n = m.indices.size();
    if (faces.empty() || m.faceOfTri.size() * 3 != n) return {};
    bool const corners = m.indexPoint.size() == n, welded = m.vertexPoint.size() == m.vertices.size();
    auto const point = [&](size_t i) { return corners ? m.indexPoint[i] : welded ? m.vertexPoint[m.indices[i]] : m.indices[i]; };
    uint32_t most = 0, last = 0;
    for (size_t i = 0; i < n; ++i) most = std::max(most, point(i));
    for (uint32_t f : m.faceOfTri) last = std::max(last, f);
    std::vector<uint32_t> up(size_t(most) + 1);
    for (size_t p = 0; p < up.size(); ++p) up[p] = uint32_t(p);
    auto const root = [&](uint32_t p) {
        while (up[p] != p) p = up[p] = up[up[p]];
        return p;
    };
    for (size_t t = 0; t < m.faceOfTri.size(); ++t) {
        uint32_t const a = root(point(t * 3));
        for (size_t c = 1; c < 3; ++c) up[root(point(t * 3 + c))] = a;
    }
    std::vector<uint32_t> first(up.size(), UINT32_MAX), of(size_t(last) + 1, 0u);
    for (size_t t = 0; t < m.faceOfTri.size(); ++t) {
        uint32_t &f = first[root(point(t * 3))];
        f = std::min(f, m.faceOfTri[t]);
    }
    for (size_t t = 0; t < m.faceOfTri.size(); ++t) of[m.faceOfTri[t]] = first[root(point(t * 3))];
    std::vector<float> out(faces.size() * 4, 0.0f);
    for (size_t t = 0; t < faces.size(); ++t) SetIsland(out, t, faces[t] <= last ? of[faces[t]] : 0u);
    return out;
}

// The same for a clay, one a triangle of its pool: an island is what its points hold together over all its blocks (their
// edges have the same points bit for bit). No face of a clay stays the first, so its islands are counted from the left,
// by the middle of each: sculpting on one leaves the others' numbers, and a render counts as the window does. The places
// of triangles that aren't there take the number before them, for what a stroke lays there till it is let go. The caller
// holds its lock.
std::vector<float> IslandOfClay(rostrum_clay::Surface const &s)
{
    size_t const nb = s.blocks.size();
    struct Part {
        std::vector<uint32_t> of;                   // each triangle's island in the block
        std::vector<GfRange3f> box;                 // each one's
        std::vector<std::pair<GfVec3f, uint32_t>> edge;  // the points at the block's edge, and whose they are
    };
    std::vector<Part> parts(nb);
    // (isolated: while it waits, this thread takes no other work that could ask for the lock it holds)
    tbb::this_task_arena::isolate([&] { tbb::parallel_for(size_t(0), nb, [&](size_t b) {
        std::vector<uint32_t> from, tris;
        s.Block(b, from, tris);
        std::vector<uint32_t> up(from.size());
        for (size_t i = 0; i < up.size(); ++i) up[i] = uint32_t(i);
        auto const root = [&](uint32_t p) {
            while (up[p] != p) p = up[p] = up[up[p]];
            return p;
        };
        // a point's copies in the block (another normal or colour) are one
        auto const place = [&](uint32_t v) { return GfVec3f(s.vertices[from[v]].pos); };
        std::vector<uint32_t> order = up, same(from.size());
        auto const before = [&](uint32_t a, uint32_t b_) {
            GfVec3f const p = place(a), q = place(b_);
            return std::tie(p[0], p[1], p[2]) < std::tie(q[0], q[1], q[2]);
        };
        std::sort(order.begin(), order.end(), before);
        for (size_t i = 0; i < order.size(); ++i) same[order[i]] = i && place(order[i]) == place(order[i - 1]) ? same[order[i - 1]] : order[i];
        std::vector<std::pair<uint32_t, uint32_t>> edges;
        edges.reserve(tris.size());
        for (size_t t = 0; t + 2 < tris.size(); t += 3) {
            uint32_t const c[3] = {same[tris[t]], same[tris[t + 1]], same[tris[t + 2]]};
            if (c[0] == c[1] || c[1] == c[2] || c[2] == c[0]) continue;
            up[root(c[1])] = root(c[0]);
            up[root(c[2])] = root(c[0]);
            for (int k = 0; k < 3; ++k) edges.push_back(std::minmax(c[k], c[(k + 1) % 3]));
        }
        std::sort(edges.begin(), edges.end());
        Part &o = parts[b];
        std::vector<uint32_t> number(from.size(), UINT32_MAX);
        auto const numberOf = [&](uint32_t v) {
            uint32_t &n = number[root(v)];
            if (n == UINT32_MAX) n = uint32_t(o.box.size()), o.box.emplace_back();
            return n;
        };
        o.of.assign(tris.size() / 3, UINT32_MAX);
        for (size_t t = 0; t + 2 < tris.size(); t += 3) {
            uint32_t const c[3] = {same[tris[t]], same[tris[t + 1]], same[tris[t + 2]]};
            if (c[0] == c[1] || c[1] == c[2] || c[2] == c[0]) continue;
            uint32_t const n = o.of[t / 3] = numberOf(c[0]);
            for (uint32_t v : c) o.box[n].UnionWith(place(v));
        }
        std::vector<uint32_t> open;  // an edge one triangle has is the block's own edge
        for (size_t i = 0, j; i < edges.size(); i = j) {
            for (j = i + 1; j < edges.size() && edges[j] == edges[i];) ++j;
            if (j - i == 1) open.insert(open.end(), {edges[i].first, edges[i].second});
        }
        std::sort(open.begin(), open.end());
        open.erase(std::unique(open.begin(), open.end()), open.end());
        for (uint32_t v : open) o.edge.emplace_back(place(v), numberOf(v));
    }); });
    // the blocks' islands joined where their edges meet
    std::vector<uint32_t> base(nb + 1, 0u);
    for (size_t b = 0; b < nb; ++b) base[b + 1] = base[b] + uint32_t(parts[b].box.size());
    std::vector<uint32_t> up(base[nb]);
    for (size_t i = 0; i < up.size(); ++i) up[i] = uint32_t(i);
    auto const root = [&](uint32_t p) {
        while (up[p] != p) p = up[p] = up[up[p]];
        return p;
    };
    struct PlaceHash {
        size_t operator()(GfVec3f const &p) const { return size_t(TfHash::Combine(p[0], p[1], p[2])); }
    };
    std::unordered_map<GfVec3f, uint32_t, PlaceHash> at;
    for (size_t b = 0; b < nb; ++b)
        for (auto const &[p, n] : parts[b].edge) {
            auto const [it, isNew] = at.try_emplace(p, base[b] + n);
            if (!isNew) up[root(base[b] + n)] = root(it->second);
        }
    std::vector<GfRange3f> box(up.size());
    for (size_t b = 0; b < nb; ++b)
        for (size_t n = 0; n < parts[b].box.size(); ++n) box[root(base[b] + uint32_t(n))].UnionWith(parts[b].box[n]);
    std::vector<uint32_t> order, number(up.size(), 0u);
    for (uint32_t i = 0; i < up.size(); ++i)
        if (root(i) == i) order.push_back(i);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        GfVec3f const p = box[a].GetMidpoint(), q = box[b].GetMidpoint();
        return std::tie(p[0], p[1], p[2], a) < std::tie(q[0], q[1], q[2], b);
    });
    for (size_t i = 0; i < order.size(); ++i) number[order[i]] = uint32_t(i);
    size_t const all = s.indices.size() / 3;
    std::vector<uint32_t> of(all, UINT32_MAX);
    for (size_t b = 0; b < nb; ++b)
        for (size_t t = 0; t < parts[b].of.size(); ++t)
            if (uint32_t const n = parts[b].of[t]; n != UINT32_MAX) of[s.blocks[b].first + t] = number[root(base[b] + n)];
    std::vector<float> out(all * 4, 0.0f);
    uint32_t last = 0;
    for (size_t t = 0; t < all; ++t) SetIsland(out, t, last = of[t] != UINT32_MAX ? of[t] : last);
    return out;
}

// The attributes of a mesh that aren't one value, and its islands' numbers (`island`, one float4 a triangle, or empty), at the
// vertices and triangles `faces` tells of: the mesh's own, or (`diced`) those of its dicing
// (RtSubdivDiced::values, and what a face says of the triangles made of it).
std::vector<CarriedValues> CarriedOf(RtMeshData const &m, std::vector<uint32_t> const &faces, bool diced, std::vector<float> const &island)
{
    using rostrum_heights::V4;
    std::vector<CarriedValues> out;
    auto const values = [](std::vector<float> const &f4) {
        std::vector<V4> each(f4.size() / 4);
        if (!each.empty()) std::memcpy(each.data(), f4.data(), each.size() * sizeof(V4));
        return each;
    };
    if (!island.empty()) out.push_back({PrimvarHash(kIslandPrimvar), 1u, true, values(island)});
    if (diced)
        for (RtSubdivCage::Values const &v : m.subdivDiced.values) out.push_back({PrimvarHash(v.name), v.components, false, values(v.f4)});
    std::vector<uint32_t> first;  // a triangle of each face
    for (auto const &cp : m.customPrimvars) {
        if (cp.dataF4.size() < 4) continue;
        if (cp.domain == RT_PRIMVAR_VERTEX) {
            if (!diced) out.push_back({PrimvarHash(cp.name), cp.components, false, values(cp.dataF4)});
        } else if (cp.domain == RT_PRIMVAR_TRIANGLE) {
            std::vector<V4> const own = values(cp.dataF4);
            if (!diced) {
                out.push_back({PrimvarHash(cp.name), cp.components, true, own});
                continue;
            }
            if (first.empty())
                for (size_t t = 0; t < m.faceOfTri.size(); ++t) {
                    if (m.faceOfTri[t] >= first.size()) first.resize(size_t(m.faceOfTri[t]) + 1, 0u);
                    first[m.faceOfTri[t]] = uint32_t(t);
                }
            std::vector<V4> each(faces.size());
            for (size_t t = 0; t < faces.size(); ++t)
                if (faces[t] < first.size() && first[faces[t]] < own.size()) each[t] = own[first[faces[t]]];
            out.push_back({PrimvarHash(cp.name), cp.components, true, std::move(each)});
        }
    }
    return out;
}

// Exact welding of vertices that are the same once packed (with their uv1 and mask): the indexed buffers rt_set_mesh
// takes. `outUv1` empty without uv1; `inMask` empty (no clay mask) or parallel to `in`; `carried`: those a vertex has are
// parallel to `in`, and to `outVerts` after it.
void WeldHostVertices(
    std::vector<RtHostVertex> const &in,
    std::vector<float> const &inMask,
    bool withUv1,
    std::vector<RtGpuVertex> &outVerts,
    std::vector<GfVec2f> &outUv1,
    std::vector<uint32_t> &outIndices,
    std::vector<float> &outMask,
    std::vector<CarriedValues> &carried
) {
    struct Key {
        uint32_t k[13];
        bool operator==(Key const &o) const { return std::memcmp(k, o.k, sizeof(k)) == 0; }
    };
    struct KeyHash {
        size_t operator()(Key const &w) const {
            uint64_t h = 1469598103934665603ULL;
            for (uint32_t x : w.k) { h ^= x; h *= 1099511628211ULL; }
            return size_t(h ^ (h >> 29));
        }
    };
    auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u == 0x80000000u ? 0u : u; };
    bool const hasMask = !inMask.empty() && inMask.size() == in.size();
    std::unordered_map<Key, uint32_t, KeyHash> weld;
    weld.reserve(in.size() / 2 + 16);
    outVerts.clear();
    outUv1.clear();
    outIndices.clear();
    outMask.clear();
    outVerts.reserve(in.size() / 3 + 16);
    outIndices.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        RtGpuVertex const g = RtPackGpuVertex(in[i]);
        Key key{};
        std::memcpy(key.k, &g, sizeof(RtGpuVertex));  // 8 words
        key.k[8] = withUv1 ? bits(in[i].uv1[0]) : 0u;
        key.k[9] = withUv1 ? bits(in[i].uv1[1]) : 0u;
        key.k[10] = hasMask ? bits(inMask[i]) : 0u;
        uint64_t own = 1469598103934665603ULL;
        for (CarriedValues const &c : carried)
            if (!c.face)
                for (float x : {c.each[i].x, c.each[i].y, c.each[i].z, c.each[i].w}) own = (own ^ bits(x)) * 1099511628211ULL;
        key.k[11] = uint32_t(own), key.k[12] = uint32_t(own >> 32);
        auto [it, isNew] = weld.try_emplace(key, uint32_t(outVerts.size()));
        if (isNew) {
            outVerts.push_back(g);
            if (withUv1) outUv1.emplace_back(in[i].uv1[0], in[i].uv1[1]);
            if (hasMask) outMask.push_back(inMask[i]);
            for (CarriedValues &c : carried)
                if (!c.face) c.each[outVerts.size() - 1] = c.each[i];  // (never past `i`)
        }
        outIndices.push_back(it->second);
    }
    for (CarriedValues &c : carried)
        if (!c.face) c.each.resize(outVerts.size());
}

// Whether the graph's values go by the place in the world: its item moved, and they are others.
bool ReadsWorld(RtMaterialData::DisplacementGraph const &g)
{
    return std::any_of(g.nodes.begin(), g.nodes.end(), [](RtSvmNode const &s) {
        uint32_t const sub = s.op[1] >> 16;
        bool const placed = (s.op[2] & 0xFFu) != 0xFFu;  // its place is wired
        switch (s.op[0]) {
            case SVM_TEX_COORD: return sub == 4u || sub == 5u || sub == 6u;
            case SVM_GEOMETRY: return sub <= 4u;
            case SVM_OBJECT_INFO: return sub == 1u;
            case SVM_SPACE: case SVM_BEVEL: case SVM_NORMAL_MAP: return true;
            case SVM_NOISE_TEX: case SVM_VORONOI_TEX: case SVM_BRICK_TEX: case SVM_WAVE_TEX: case SVM_GRADIENT_TEX:
            case SVM_CHECKER_TEX: case SVM_WHITE_NOISE: return !placed;
            default: return false;
        }
    });
}

// Displaces an indexed mesh crack-free along its welded geometric normals. `alreadyDiced`: the input is a camera
// dicing (RtDiceMeshForCamera, ~1 px edges near the camera, coarse far away / off screen) and is displaced as is;
// otherwise (no cage, or no render camera) it is first refined uniformly 4-to-1 up to a 65k-triangle budget.
// A vector displacement moves each welded point by its own vector instead (Cycles svm_node_vector_displacement: X along the
// tangent, Y the normal, Z the bitangent; or the object's axes, or the world's, which `world` = the object's place turns).
// `carried`: the attributes that aren't one value, of the vertices and triangles given; afterwards of those made.
void DisplaceMeshCrackFree(
    std::vector<RtGpuVertex> const &inVerts,
    std::vector<GfVec2f> const &inUv1,
    std::vector<uint32_t> const &inIndices,
    std::vector<float> const &inMaskShade,
    std::vector<uint32_t> const &inFaceOfTri,
    bool alreadyDiced,
    RtMaterialData const &md,
    UdimHeights const *heights,
    GraphHeights const *graph,
    GfMatrix4d const &world,
    std::vector<RtGpuVertex> &outVerts,
    std::vector<GfVec2f> &outUv1,
    std::vector<uint32_t> &outIndices,
    std::vector<float> &outMask,
    std::vector<uint32_t> &outFaceOfTri,
    std::vector<CarriedValues> &carried
) {
    // Expand the indexed mesh to a triangle soup (welded back to an indexed mesh at the end)
    size_t triCount = inIndices.size() / 3;
    bool const hasMask = (!inMaskShade.empty() && inMaskShade.size() == inVerts.size());
    bool const hasUv1 = !inUv1.empty() && inUv1.size() == inVerts.size();
    bool const hasFace = (!inFaceOfTri.empty() && inFaceOfTri.size() == triCount);

    std::vector<RtHostVertex> verts;
    verts.reserve(triCount * 3);
    std::vector<float> mask;
    if (hasMask) mask.reserve(triCount * 3);
    std::vector<uint32_t> faces = hasFace ? inFaceOfTri : std::vector<uint32_t>{};
    using rostrum_heights::V4;
    carried.erase(std::remove_if(carried.begin(), carried.end(),
                                 [&](CarriedValues const &c) { return c.each.size() != (c.face ? triCount : inVerts.size()); }),
                  carried.end());
    for (CarriedValues &c : carried) {
        if (c.face) continue;
        std::vector<V4> corners(triCount * 3);
        for (size_t i = 0; i < corners.size(); ++i) corners[i] = c.each[inIndices[i]];
        c.each = std::move(corners);
    }
    for (size_t t = 0; t < triCount; ++t) {
        for (int k = 0; k < 3; ++k) {
            uint32_t idx = inIndices[t * 3 + k];
            verts.push_back(RtUnpackGpuVertex(inVerts[idx]));
            if (hasUv1) verts.back().uv1[0] = inUv1[idx][0], verts.back().uv1[1] = inUv1[idx][1];
            if (hasMask) mask.push_back(inMaskShade[idx]);
        }
    }

    // Fallback only (no camera dicing): subdivide coarse meshes uniformly (0 T-junctions) up to a 65k-triangle
    // budget per mesh
    int levels = 0;
    while (!alreadyDiced && triCount * 4 <= 65536 && levels < 7) {
        std::vector<RtHostVertex> nextVerts;
        nextVerts.reserve(triCount * 12);
        std::vector<float> nextMask;
        if (hasMask) nextMask.reserve(triCount * 12);
        std::vector<uint32_t> nextFaces;
        if (hasFace) nextFaces.reserve(triCount * 4);

        for (size_t t = 0; t < triCount; ++t) {
            RtHostVertex const &v0 = verts[t * 3 + 0];
            RtHostVertex const &v1 = verts[t * 3 + 1];
            RtHostVertex const &v2 = verts[t * 3 + 2];
            RtHostVertex m01 = MidVertex(v0, v1);
            RtHostVertex m12 = MidVertex(v1, v2);
            RtHostVertex m20 = MidVertex(v2, v0);
            RtHostVertex const sub[12] = {v0, m01, m20, m01, v1, m12, m20, m12, v2, m01, m12, m20};
            nextVerts.insert(nextVerts.end(), sub, sub + 12);
            if (hasMask) {
                float a = mask[t * 3 + 0], b = mask[t * 3 + 1], c = mask[t * 3 + 2];
                float ab = 0.5f * (a + b), bc = 0.5f * (b + c), ca = 0.5f * (c + a);
                float const sm[12] = {a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca};
                nextMask.insert(nextMask.end(), sm, sm + 12);
            }
            if (hasFace) {
                uint32_t f = faces[t];
                for (int s = 0; s < 4; ++s) nextFaces.push_back(f);
            }
        }
        for (CarriedValues &c : carried) {
            std::vector<V4> next;
            next.reserve(triCount * (c.face ? 4 : 12));
            for (size_t t = 0; t < triCount; ++t) {
                if (c.face) {
                    next.insert(next.end(), 4, c.each[t]);
                    continue;
                }
                auto const mid = [](V4 const &a, V4 const &b) {
                    return V4{0.5f * (a.x + b.x), 0.5f * (a.y + b.y), 0.5f * (a.z + b.z), 0.5f * (a.w + b.w)};
                };
                V4 const v0 = c.each[t * 3], v1 = c.each[t * 3 + 1], v2 = c.each[t * 3 + 2];
                V4 const m01 = mid(v0, v1), m12 = mid(v1, v2), m20 = mid(v2, v0);
                next.insert(next.end(), {v0, m01, m20, m01, v1, m12, m20, m12, v2, m01, m12, m20});
            }
            c.each = std::move(next);
        }
        verts = std::move(nextVerts);
        mask = std::move(nextMask);
        faces = std::move(nextFaces);
        triCount *= 4;
        ++levels;
    }

    // Pass 1: Weld positions to compute watertight displacement normal (from actual triangle geometry!)
    // and welded height across seams/hard edges. Using triangle cross products avoids any broken/stale
    // authored normals on subdivided meshes and guarantees exact outward displacement on closed shapes.
    struct ZeroVec3 {
        float x = 0.0f, y = 0.0f, z = 0.0f;
    };
    struct WeldRec {
        ZeroVec3 sumN;
        ZeroVec3 sumMove;  // a vector displacement's, in the object's space
        double sumH = 0.0;
        uint32_t count = 0;
    };
    std::unordered_map<DispQuantPos, WeldRec, DispQuantPosHash> welds;
    welds.reserve(verts.size() / 2);
    std::vector<DispQuantPos> vKeys(verts.size());

    bool const useImg = (heights != nullptr && !heights->tiles.empty());
    using Move = RtMaterialData::Move;
    Move const how = md.displacementMove;
    GfMatrix4d const toObject = how == Move::World ? world.GetInverse() : GfMatrix4d(1.0);
    std::vector<rostrum_heights::V4> const worked =
        graph ? graph->At(verts.size(), [&](size_t i) { return verts[i]; }, carried) : std::vector<rostrum_heights::V4>();
    auto moveOf = [&](size_t at) {
        RtHostVertex const &v = verts[at];
        GfVec3f d = md.displacementVector;
        if (graph) d = GfVec3f(worked[at].x, worked[at].y, worked[at].z);
        else if (useImg)
            for (int c = 0; c < 3; ++c) d[c] = heights->Sample(v.uv[0], v.uv[1], size_t(c));
        for (int c = 0; c < 3; ++c) d[c] = (d[c] - md.displacementMid) * md.displacementScale;
        if (how == Move::World) return GfVec3f(toObject.TransformDir(GfVec3d(d)));
        if (how == Move::Object) return d;
        GfVec3f const n(v.normal[0], v.normal[1], v.normal[2]), t(v.tangent[0], v.tangent[1], v.tangent[2]);
        GfVec3f const b = GfCross(n, t).GetNormalized() * (v.tangent[3] < 0.0f ? -1.0f : 1.0f);
        return t * d[0] + n * d[1] + b * d[2];
    };
    for (size_t t = 0; t < triCount; ++t) {
        auto const &v0 = verts[t * 3 + 0];
        auto const &v1 = verts[t * 3 + 1];
        auto const &v2 = verts[t * 3 + 2];
        GfVec3f p0(v0.pos[0], v0.pos[1], v0.pos[2]);
        GfVec3f p1(v1.pos[0], v1.pos[1], v1.pos[2]);
        GfVec3f p2(v2.pos[0], v2.pos[1], v2.pos[2]);
        GfVec3f fn = GfCross(p1 - p0, p2 - p0);
        for (int k = 0; k < 3; ++k) {
            size_t idx = t * 3 + k;
            auto const &v = verts[idx];
            DispQuantPos key = MakeDispQuantPos(v.pos[0], v.pos[1], v.pos[2]);
            vKeys[idx] = key;
            auto &w = welds[key];
            w.sumN.x += fn[0];
            w.sumN.y += fn[1];
            w.sumN.z += fn[2];
            if (how != Move::AlongNormal) {
                GfVec3f const d = moveOf(idx);
                w.sumMove.x += d[0];
                w.sumMove.y += d[1];
                w.sumMove.z += d[2];
                ++w.count;
                continue;
            }
            float h = md.displacementMid;
            if (graph) h = worked[idx].x;
            else if (useImg) h = heights->Sample(v.uv[0], v.uv[1]);
            w.sumH += double(h);
            ++w.count;
        }
    }

    // Pass 2: Displace every vertex along its welded geometric normal
    for (size_t i = 0; i < verts.size(); ++i) {
        auto const &w = welds[vKeys[i]];
        if (how != Move::AlongNormal) {
            float const k = w.count > 0 ? 1.0f / float(w.count) : 0.0f;
            verts[i].pos[0] += w.sumMove.x * k;
            verts[i].pos[1] += w.sumMove.y * k;
            verts[i].pos[2] += w.sumMove.z * k;
            continue;
        }
        GfVec3f n(w.sumN.x, w.sumN.y, w.sumN.z);
        if (n.GetLength() > 1e-8f) n.Normalize();
        else n = GfVec3f(verts[i].normal[0], verts[i].normal[1], verts[i].normal[2]);
        float h = (w.count > 0) ? float(w.sumH / double(w.count)) : md.displacementMid;
        float disp = (h - md.displacementMid) * md.displacementScale;
        verts[i].pos[0] += n[0] * disp;
        verts[i].pos[1] += n[1] * disp;
        verts[i].pos[2] += n[2] * disp;
    }

    // Pass 3: Recompute area-weighted smooth normals on the displaced surface (crack-free welded keys)
    std::unordered_map<DispQuantPos, ZeroVec3, DispQuantPosHash> newNormals;
    newNormals.reserve(welds.size());
    for (size_t t = 0; t < triCount; ++t) {
        auto const &v0 = verts[t * 3 + 0];
        auto const &v1 = verts[t * 3 + 1];
        auto const &v2 = verts[t * 3 + 2];
        GfVec3f p0(v0.pos[0], v0.pos[1], v0.pos[2]);
        GfVec3f p1(v1.pos[0], v1.pos[1], v1.pos[2]);
        GfVec3f p2(v2.pos[0], v2.pos[1], v2.pos[2]);
        GfVec3f fn = GfCross(p1 - p0, p2 - p0);
        for (int k = 0; k < 3; ++k) {
            auto &acc = newNormals[vKeys[t * 3 + k]];
            acc.x += fn[0];
            acc.y += fn[1];
            acc.z += fn[2];
        }
    }
    // The MikkTSpace tangents mesh.cpp made, interpolated through the subdivision, re-orthogonalised against the
    // displaced normal (Gram-Schmidt); the handedness (w) is kept.
    for (size_t i = 0; i < verts.size(); ++i) {
        auto &v = verts[i];
        auto const &acc = newNormals[vKeys[i]];
        GfVec3f n(acc.x, acc.y, acc.z);
        if (n.GetLength() > 1e-8f) n.Normalize();
        else n = GfVec3f(v.normal[0], v.normal[1], v.normal[2]);
        v.normal[0] = n[0]; v.normal[1] = n[1]; v.normal[2] = n[2];
        GfVec3f T(v.tangent[0], v.tangent[1], v.tangent[2]);
        T -= n * GfDot(n, T);
        if (T.GetLength() > 1e-6f) T.Normalize();
        else {
            GfVec3f a = std::abs(n[0]) < 0.9f ? GfVec3f(1, 0, 0) : GfVec3f(0, 1, 0);
            T = (a - n * GfDot(n, a)).GetNormalized();
        }
        v.tangent[0] = T[0]; v.tangent[1] = T[1]; v.tangent[2] = T[2];
    }

    WeldHostVertices(verts, mask, hasUv1, outVerts, outUv1, outIndices, outMask, carried);
    outFaceOfTri = std::move(faces);
}

// Luna rank 15: DisplaceMeshCrackFree's three passes for a camera dicing, on the engine's GPU
// (rt_subdiv_gpu_displace), welded by the dicing's geometric points (RtSubdivDiced::geoOfVertex) instead of quantised
// positions: every UV-seam copy of a point gets one summed face normal and one mean height, so the displaced surface
// stays watertight. Same heights (image bilinear on `st`, or the graph's, worked out here a vertex), same mid / scale,
// same normal and tangent rebuild. No uniform pre-refinement (a dicing is already camera-dense) and no final weld (the
// dicing is welded). False, outputs empty, when it cannot run: the caller displaces on the CPU.
bool DisplaceDicedOnGpu(RtRenderer *rt, RtSubdivDiced const &dc, RtMaterialData const &md, GraphHeights const *graph,
                        std::vector<CarriedValues> const &carried, int imgW, int imgH,
                        std::vector<float> const *imgPix, uint64_t imgKey, std::vector<RtGpuVertex> &outVerts,
                        std::vector<uint32_t> &outIndices, std::vector<uint32_t> &outFaces)
{
    outVerts.clear();
    outIndices.clear();
    outFaces.clear();
    size_t const nv = dc.vertices.size();
    if (!rt || nv == 0 || dc.indices.empty() || dc.geoCount == 0 || dc.geoOfVertex.size() != nv) return false;
    constexpr size_t kF = RT_SUBDIV_GPU_VERTEX_FLOATS;
    std::vector<float> packed(nv * kF);
    for (size_t i = 0; i < nv; ++i) {
        RtHostVertex const v = RtUnpackGpuVertex(dc.vertices[i]);
        float *g = &packed[i * kF];
        for (int k = 0; k < 3; ++k) {
            g[0 + k] = v.pos[k];
            g[3 + k] = v.normal[k];
        }
        for (int k = 0; k < 4; ++k) g[6 + k] = v.tangent[k];
        g[10] = v.uv[0];
        g[11] = v.uv[1];
    }
    bool const useImg = imgPix && !imgPix->empty() && imgW > 0 && imgH > 0 &&
                        imgPix->size() >= size_t(imgW) * size_t(imgH);
    RtSubdivGpuDisplaceDesc dd{};
    dd.height_key = useImg ? imgKey : 0;
    dd.height = useImg ? imgPix->data() : nullptr;
    dd.height_w = useImg ? uint32_t(imgW) : 0u;
    dd.height_h = useImg ? uint32_t(imgH) : 0u;
    dd.scale = md.displacementScale;
    dd.mid = md.displacementMid;
    std::vector<float> each;
    if (graph) {
        each.resize(nv);
        // (what a face says reads at a vertex as the last of its faces has it: an island's number is all of theirs)
        std::vector<CarriedValues> here;
        for (CarriedValues const &c : carried) {
            if (!ReadsAttribute(md.displacementGraph, c.hash) || c.each.size() != (c.face ? dc.indices.size() / 3 : nv)) continue;
            if (!c.face) {
                here.push_back(c);
                continue;
            }
            CarriedValues &own = here.emplace_back(CarriedValues{c.hash, c.components, false, std::vector<rostrum_heights::V4>(nv)});
            for (size_t i = 0; i < dc.indices.size(); ++i) own.each[dc.indices[i]] = c.each[i / 3];
        }
        std::vector<rostrum_heights::V4> const worked = graph->At(nv, [&](size_t i) { return RtUnpackGpuVertex(dc.vertices[i]); }, here);
        for (size_t i = 0; i < nv; ++i) each[i] = worked[i].x;
        dd.height = each.data();
        dd.height_w = uint32_t(nv);
        dd.height_h = 1u;
        dd.per_vertex = 1u;
    }
    if (!rt_subdiv_gpu_displace(rt, packed.data(), uint32_t(nv), dc.indices.data(), uint32_t(dc.indices.size()),
                                dc.geoOfVertex.data(), dc.geoCount, &dd))
        return false;
    outVerts = dc.vertices;
    for (size_t i = 0; i < nv; ++i) {
        float const *g = &packed[i * kF];
        RtGpuVertex &v = outVerts[i];
        for (int k = 0; k < 3; ++k) v.pos[k] = g[0 + k];
        v.normalOct = RtOctEncodeSnorm16(g[3], g[4], g[5]);
        v.tangentOctSign = (RtOctEncodeSnorm16(g[6], g[7], g[8]) & ~1u) | (v.tangentOctSign & 1u);  // (its handedness kept)
    }
    outIndices = dc.indices;
    outFaces = dc.faceOfTri;
    return true;
}

// A clay displaced, each of its blocks on its own as a mesh of its own is (DisplaceMeshCrackFree's budget is a mesh's;
// the blocks' edges have the same points and normals bit for bit, so they meet). `carried`: the triangles' of its pool (its
// islands' numbers), afterwards of those made. The caller holds its lock.
void DisplaceClay(rostrum_clay::Surface const &s, RtMaterialData const &md, UdimHeights const *heights, GraphHeights const *graph, GfMatrix4d const &world,
                  std::vector<RtGpuVertex> &outVerts, std::vector<uint32_t> &outIndices, std::vector<float> &outMask,
                  std::vector<CarriedValues> &carried)
{
    struct Made {
        std::vector<CarriedValues> carried;
        std::vector<RtGpuVertex> verts;
        std::vector<GfVec2f> uv1;
        std::vector<uint32_t> indices, faces;
        std::vector<float> mask;
    };
    std::vector<Made> made(s.blocks.size());
    // (isolated: while it waits, this thread takes no other work that could ask for the lock it holds)
    tbb::this_task_arena::isolate([&] { tbb::parallel_for(size_t(0), made.size(), [&](size_t b) {
        std::vector<uint32_t> from, tris;
        s.Block(b, from, tris);
        std::vector<RtGpuVertex> verts;
        std::vector<float> mask;
        verts.reserve(from.size());
        for (uint32_t v : from) {
            verts.push_back(s.vertices[v]);
            if (!s.shade.empty()) mask.push_back(s.shade[v]);
        }
        Made &o = made[b];
        for (CarriedValues const &c : carried) {
            auto const first = c.each.begin() + s.blocks[b].first;
            o.carried.push_back({c.hash, c.components, true, {first, first + s.blocks[b].second}});
        }
        DisplaceMeshCrackFree(verts, {}, tris, mask, {}, false, md, heights, graph, world, o.verts, o.uv1, o.indices, o.mask, o.faces, o.carried);
    }); });
    for (CarriedValues &c : carried) c.each.clear();
    for (Made const &o : made) {
        uint32_t const base = uint32_t(outVerts.size());
        outVerts.insert(outVerts.end(), o.verts.begin(), o.verts.end());
        for (uint32_t i : o.indices) outIndices.push_back(base + i);
        outMask.insert(outMask.end(), o.mask.begin(), o.mask.end());
        for (size_t c = 0; c < carried.size(); ++c) {
            auto const &each = o.carried[c].each;
            carried[c].each.insert(carried[c].each.end(), each.begin(), each.end());
        }
    }
}

// A clay new to a view that may take several pictures for it comes this much at a time (a few ms to copy on a laptop)
constexpr size_t kClayShare = size_t(8) << 20;

size_t ClayBytes(rostrum_clay::Surface const &s)
{
    return s.vertices.size() * sizeof(RtGpuVertex) + s.indices.size() * sizeof(uint32_t);
}

// The runs a clay's pool changed since the engine's copy of it (`held`), sent; `now` = what it holds after. One sent in
// shares gets its next (`shares`: the view can wait for it, and the clay is the one it was), or all that is left: its
// vertices first, so no triangle comes before them. False: the engine must be sent the whole of it. The caller holds the
// pool's lock.
bool PatchClay(RtRenderer *rt, uint64_t id, rostrum_clay::Surface const &s, ClaySync const &held, ClaySync &now, bool shares)
{
    rostrum_clay::Surface::Runs v, i;
    if (!s.Since(held.version, v, i)) return false;
    bool const shades = held.masked && now.masked;
    if (!held.Whole()) {
        size_t left = shares && held.version == now.version && held.masked == now.masked && !s.OnCard() ? kClayShare : SIZE_MAX;
        auto const next = [&left](rostrum_clay::Surface::Runs &runs, uint32_t from, size_t all, size_t unit) -> uint32_t {
            // what changed past here comes with its share
            for (auto &r : runs) r.second = std::min(r.second, from);
            runs.erase(std::remove_if(runs.begin(), runs.end(), [](auto const &r) { return r.first >= r.second; }), runs.end());
            size_t const n = std::min(all - std::min(all, size_t(from)), left / unit);
            if (n) runs.emplace_back(from, uint32_t(from + n));
            left -= n * unit;
            return from + n >= all ? ClaySync::kAll : uint32_t(from + n);
        };
        now.vSent = next(v, held.vSent, s.vertices.size(), sizeof(RtGpuVertex));
        now.iSent = now.vSent == ClaySync::kAll ? next(i, held.iSent, s.indices.size(), sizeof(uint32_t)) : held.iSent;
    }
    if (!v.empty() || !i.empty()) {
        std::vector<uint32_t> vr, ir, idx;
        std::vector<RtGpuVertex> verts;
        std::vector<float> shade;
        for (auto const &[first, end] : v) {
            vr.insert(vr.end(), {first, end - first});
            verts.insert(verts.end(), s.vertices.begin() + first, s.vertices.begin() + end);
            if (shades) shade.insert(shade.end(), s.shade.begin() + first, s.shade.begin() + end);
        }
        for (auto const &[first, end] : i) {
            ir.insert(ir.end(), {first, end - first});
            idx.insert(idx.end(), s.indices.begin() + first, s.indices.begin() + end);
        }
        if (!rt_patch_mesh(rt, id, vr.data(), uint32_t(vr.size() / 2), verts.data(), uint32_t(verts.size()), ir.data(),
                           uint32_t(ir.size() / 2), idx.data(), uint32_t(idx.size()), shades ? shade.data() : nullptr))
            return false;
    }
    if (held.masked == now.masked) return true;
    // the first stroke of a mask, or the last of it gone: all of it
    if (!now.masked) return rt_set_mesh_mask_shade(rt, id, nullptr, 0) == 1;
    return rt_set_mesh_mask_shade(rt, id, s.shade.data(), uint32_t(s.shade.size())) == 1;
}

// A clay's stroke handed to the engine that has its mesh (rt_clay_run). The caller holds the pool's lock.
void RunClay(RtRenderer *rt, uint64_t id, rostrum_clay::Surface &s)
{
    rostrum_clay::Surface::Card &c = s.card;
    auto const drop = [&c] {
        rt_clay_lose(c.ops.data(), uint32_t(c.ops.size()));
        c.ops.clear();
        c.data.clear();
    };
    c.drawn = rt, c.mesh = id;
    if (c.by == rt && rt_clay_refused(rt, id, c.used)) c.refused = true;
    if (!c.changed) {
        if (c.draw.bricks && c.by != rt) c.refused = true;  // (a second engine draws the clay: it has no bricks)
        return;
    }
    if (!c.draw.bricks) {  // the stroke is over: for the engine that ran it
        if (c.by != rt) return;
        drop();
        rt_clay_run(rt, id, nullptr, 0, nullptr, 0, &c.draw);
        c.by = nullptr;
        c.changed = false;
        return;
    }
    if (!c.by) c.by = rt;
    if (c.by != rt) {
        c.refused = true;
        drop();
        return;
    }
    if (!rt_clay_run(rt, id, c.ops.data(), uint32_t(c.ops.size()), c.data.data(), c.data.size(), &c.draw)) {
        c.refused = true;
        drop();
    }
    c.ops.clear();
    c.data.clear();
    c.changed = false;
}

// A vertex of a clay's free part where its drag has it (core/shaders/sculpt/surface_move.comp, the same on the card)
RtGpuVertex MovedVertex(RtGpuVertex const &g, float const (&by)[12], float w)
{
    GfVec3f const x(by[0], by[1], by[2]), y(by[4], by[5], by[6]), z(by[8], by[9], by[10]);
    auto const mapped = [](GfVec3f const &a, GfVec3f const &b, GfVec3f const &c, GfVec3f const &v) {
        return GfVec3f(GfDot(a, v), GfDot(b, v), GfDot(c, v));
    };
    auto const unitOr = [](GfVec3f const &v, GfVec3f const &other) {
        float const l = v.GetLength();
        return l > 1e-12f ? v / l : other;
    };
    RtHostVertex const h = RtUnpackGpuVertex(g);
    GfVec3f const p(h.pos), n(h.normal), t(h.tangent[0], h.tangent[1], h.tangent[2]);
    GfVec3f const at = p + (mapped(x, y, z, p) + GfVec3f(by[3], by[7], by[11]) - p) * w;
    // normals go by the cofactors of the map (a scale along one axis tilts them the other way)
    GfVec3f const turned = unitOr(mapped(GfCross(y, z), GfCross(z, x), GfCross(x, y), n), n);
    RtGpuVertex out = g;
    for (int c = 0; c < 3; ++c) out.pos[c] = at[c];
    SetFrame(out, unitOr(n * (1.0f - w) + turned * w, n), t * (1.0f - w) + unitOr(mapped(x, y, z, t), t) * w);
    return out;
}

// A clay whose free part is dragged, drawn where it is now: the card moves the vertices, or, where it can't, they are sent
// moved. `held`: what the engine has of it, its surface as the pool is (PatchClay). The caller holds the pool's lock.
void CarryClay(RtRenderer *rt, uint64_t id, rostrum_clay::Surface const &s, ClaySync &held)
{
    rostrum_clay::Surface::Carry const &c = s.carry;
    RtClayMove mv{};
    if (!c.key) {
        if (held.cardCarries) rt_clay_move(rt, id, &mv, nullptr, nullptr, 0);
        held.carry = 0, held.cardCarries = false;
        return;
    }
    if (held.carry != c.key || held.cardCarries) {
        mv.key = c.key, mv.first = c.first, mv.count = uint32_t(c.weight.size());
        std::copy_n(c.by, 12, mv.by);
        std::copy_n(s.lo, 3, mv.lo), std::copy_n(s.hi, 3, mv.hi);
        std::vector<uint32_t> tr;
        for (auto const &[first, end] : c.tris) tr.insert(tr.end(), {first, end - first});
        held.cardCarries = rt_clay_move(rt, id, &mv, c.weight.data(), tr.data(), uint32_t(c.tris.size())) == 1;
        held.carry = c.key;
        if (held.cardCarries) return;
    }
    std::vector<uint32_t> vr;
    std::vector<size_t> at;
    size_t n = 0;
    for (auto const &[first, end] : c.verts) {
        vr.insert(vr.end(), {first, end - first});
        at.push_back(n);
        n += end - first;
    }
    std::vector<RtGpuVertex> verts(n);
    // (isolated: while it waits, this thread takes no other work that could ask for the lock it holds)
    tbb::this_task_arena::isolate([&] { tbb::parallel_for(size_t(0), c.verts.size(), [&](size_t r) {
        for (uint32_t v = c.verts[r].first; v < c.verts[r].second; ++v)
            verts[at[r] + (v - c.verts[r].first)] = MovedVertex(s.vertices[v], c.by, float(c.weight[v - c.first]) / 65535.0f);
    }); });
    rt_patch_mesh(rt, id, vr.data(), uint32_t(vr.size() / 2), verts.data(), uint32_t(verts.size()), nullptr, 0, nullptr, 0, nullptr);
}

// Index 0 of the material table: what a prim with no material wears.
RtGpuMaterial DefaultGpuMaterial()
{
    RtGpuMaterial def{};
    def.base_color_alpha[0] = def.base_color_alpha[1] = def.base_color_alpha[2] = 0.6f;
    def.base_color_alpha[3] = 1.0f;
    def.rough_metal_ior_spec[0] = 0.5f;
    def.rough_metal_ior_spec[2] = 1.5f;
    // Wave 19 (Pixar Kitchen_set, +13 % uniform): a prim with no material is Cycles' default surface, a plain
    // Diffuse BSDF of its displayColor (Cycles ShaderManager::add_default; its Hydra delegate feeds displayColor
    // in), so no specular layer: specularLevel 0 switches Luna's dielectric lobe off at every angle
    // (bsdf.slang dielectricSpecScale), leaving the Lambert base. It was a Principled default (specular 0.5,
    // roughness 0.5), whose white GGX layer added ~5-10 % albedo at every bounce of an untextured interior.
    def.rough_metal_ior_spec[3] = 0.0f;
    def.coat_params[1] = 0.03f;
    def.coat_params[2] = 1.5f;
    def.coat_tint_subsurf[0] = def.coat_tint_subsurf[1] = def.coat_tint_subsurf[2] = 1.0f;
    def.sheen_params[1] = 0.5f;
    def.sheen_params[3] = 1.0f;
    def.sheen_tint_aniso[0] = def.sheen_tint_aniso[1] = def.sheen_tint_aniso[2] = 1.0f;
    def.tex_ids0[0] = def.tex_ids0[1] = def.tex_ids0[2] = def.tex_ids0[3] = RT_TEX_NONE;
    def.tex_ids1[0] = def.tex_ids1[1] = RT_TEX_NONE;
    // M3 look-dev defaults: no specular tint, SSS g 0 (Cycles' / OpenPBR's default), no absorption, Cycles' bump defaults
    def.spec_tint_sss_g[0] = def.spec_tint_sss_g[1] = def.spec_tint_sss_g[2] = 1.0f;
    def.spec_tint_sss_g[3] = 0.0f;
    def.coat_bump[0] = 1.0f;
    def.coat_bump[1] = 0.1f;
    def.tex_ids2[0] = def.tex_ids2[1] = RT_TEX_NONE;
    def.coat_extra[0] = 1.0f;  // coat_darkening: full (every Cycles coat)
    return def;
}

// Whether a node's op[3] is an offset into the program's data.
bool SvmReadsData(uint32_t op, uint32_t sub)
{
    return op == SVM_MAPPING || op == SVM_BRICK_TEX || op == SVM_RGB_RAMP || op == SVM_ROTATE || op == SVM_CURVES ||
           (op == SVM_VECTOR_MATH && sub >= 21u) || (op == SVM_IMAGE_TEX && (sub & 1u) != 0u) || (op == SVM_MIX_CLOSURE && sub == 2u);
}

uint64_t ComputeMatDispHash(RtMaterialData const &m)
{
    if (!m.Displaces()) return 0ULL;
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
    mix(m.displacementMethod);
    uint32_t sBits = 0, mBits = 0;
    std::memcpy(&sBits, &m.displacementScale, 4);
    std::memcpy(&mBits, &m.displacementMid, 4);
    mix(sBits); mix(mBits);
    auto words = [&](auto const &of) {
        std::string_view const bytes(reinterpret_cast<char const *>(of.data()), of.size() * sizeof(of[0]));
        mix(of.size()), mix(std::hash<std::string_view>{}(bytes));
    };
    words(m.displacementGraph.nodes);
    words(m.displacementGraph.data);
    for (SvmTexRef const &p : m.displacementGraph.pictures) mix(std::hash<std::string>{}(p.path) * 2 + uint64_t(p.srgb));
    for (unsigned char c : m.displacementTex) mix(c);
    mix(uint64_t(m.displacementMove) << 1 | uint64_t(m.displacementSrgb));
    for (int c = 0; c < 3; ++c) {
        uint32_t bits = 0;
        std::memcpy(&bits, &m.displacementVector[c], 4);
        mix(bits);
    }
    return h ? h : 1ULL;
}

}  // namespace

HdRostrumRTRenderPass::HdRostrumRTRenderPass(HdRenderIndex *index, HdRprimCollection const &collection,
                                             HdRostrumRTDelegate *delegate)
    : HdRenderPass(index, collection), _delegate(delegate), _matTable(DefaultGpuMaterial())
{
}

HdRostrumRTRenderPass::~HdRostrumRTRenderPass()
{
    if (_delegate) _delegate->ClearLivePass(this);
    if (RtRenderer *told = _rt; _clays && told) _clays->card.engine.compare_exchange_strong(told, nullptr);
    if (_rt) {
        rt_wait_idle(_rt);
    }
    if (_rt) {
        rt_engine_destroy(_rt);
        _rt = nullptr;
    }
}

void HdRostrumRTRenderPass::_EnsureEngine()
{
    if (!_rt) {
        // the engine Luna's warm-up made aside (core luna_warm.cpp, the same export_win32 1), else a new one: one
        // Vulkan device per window, not one for the warm-up and another for the view. `plain`: the window's, until
        // Rendered is asked for (core Hydra::rays_ready)
        int32_t const trace = _delegate->SettingBool("rostrum:rt:plain", false) ? 0 : 1;
        _rt = rt_engine_take(trace);
        if (!_rt) _rt = rt_engine_create(1, trace);
    }
}

RtFileStamp RtStampOf(std::string const &path)
{
    RtFileStamp st;
    if (path.empty()) return st;
    std::error_code ec;
    std::filesystem::path const p = std::filesystem::u8path(path);
    uintmax_t const size = std::filesystem::file_size(p, ec);
    if (ec) return st;
    auto const t = std::filesystem::last_write_time(p, ec);
    if (ec) return st;
    st.mtime = int64_t(t.time_since_epoch().count());
    st.size = uint64_t(size);
    return st;
}

namespace {
// A picture file decoded to what the engine takes: 4 floats a pixel for float / half images (EXR, HDR, linear) and
// 16-bit images (PNG / TIFF, as stored: 0..1), else RGBA8. Independent of how the picture is used (sRGB or data), so
// one decode serves either (UploadDecoded decodes a 16-bit colour image's sRGB); safe to run on any thread (Storm's
// texture registry also reads Hio images in parallel). ok = false when it can't be read.
struct RtDecodedImage {
    bool ok = false;
    bool isFloat = false;
    bool encoded16 = false;  // rgbaf holds a 16-bit integer image's stored values (sRGB-encoded when used as colour)
    bool grey = false;       // one number a pixel, the same in all three colours
    uint32_t w = 0, h = 0;
    std::vector<uint8_t> rgba8;
    std::vector<float> rgbaf;
    RtFileStamp before;  // the file's stamp just before it was read (the engine's cache stamp must match the pixels)
};

// Hashed into the engine's disk texture cache stamp key (rt_add_texture_cached): bump whenever DecodeImageFile /
// UploadDecoded change the pixels or flags a file turns into, so no stamp from the old decode is trusted.
constexpr uint32_t kRtTexDecodeVersion = 4;  // 4: a grey of 16 bits stays one (RT_TEX_GREY16)

// A picture file as the engine's texture cache stamp knows it: canonical absolute path (UTF-8) + RtFileStamp.
// ok = false when the file can't be resolved or stat'ed (e.g. a path inside a package): no fast path then.
struct RtTexFileId {
    bool ok = false;
    std::string path;
    RtFileStamp stamp;
};

RtTexFileId RtTexFileIdOf(std::string const &path)
{
    RtTexFileId id;
    if (path.empty()) return id;
    std::error_code ec;
    std::filesystem::path const canon = std::filesystem::canonical(std::filesystem::u8path(path), ec);
    if (ec) return id;
    id.stamp = RtStampOf(path);
    if (id.stamp == RtFileStamp{}) return id;
    id.path = canon.u8string();
    id.ok = !id.path.empty();
    return id;
}

// Hashed into the engine's dome cache stamp key (rt_set_dome_hdri_cached): bump whenever LoadHdriRgba32f changes
// the pixels a file turns into.
constexpr uint32_t kRtDomeDecodeVersion = 1;

// A sky's picture as it is now, by name (rt_keep_dome / rt_set_dome_kept): a changed file is another picture. 0: none.
uint64_t DomeKeyOf(RtTexFileId const &file)
{
    if (!file.ok) return 0;
    uint64_t h = 0xcbf29ce484222325ULL;
    std::string const words = file.path + "|" + std::to_string(file.stamp.size) + "|" +
                              std::to_string(file.stamp.mtime) + "|" + std::to_string(kRtDomeDecodeVersion);
    for (unsigned char const c : words) {
        h ^= uint64_t(c);
        h *= 0x0100000001b3ULL;
    }
    return h ? h : 1;
}

// The sky's HDRI decoded for rt_set_dome_hdri_stamped. `before` = the file's stamp just before the read: the
// engine's cache records the stamp only when it is still the file's stamp after (pixels = stamp).
struct RtDomeImage {
    std::string path;  // as the light names it
    bool ok = false;
    uint32_t w = 0, h = 0;
    std::vector<float> pixels;
    RtFileStamp before;
};

RtDomeImage DecodeDomeFile(std::string const &path)
{
    RtDomeImage out;
    out.path = path;
    out.before = RtStampOf(path);
    out.ok = LoadHdriRgba32f(path, out.w, out.h, out.pixels);
    return out;
}

RtDecodedImage ReadImageFile(std::string const &path)
{
    RtDecodedImage out;
    out.before = RtStampOf(path);
    HioImageSharedPtr img = HioImage::OpenForReading(path);
    if (!img) {
        return out;
    }
    int w = img->GetWidth(), h = img->GetHeight();
    if (w <= 0 || h <= 0) {
        return out;
    }
    HioImage::StorageSpec spec;
    spec.width = w;
    spec.height = h;
    spec.format = img->GetFormat();
    spec.flipped = true;  // USD UV (0,0) = bottom-left
    HioType ty = HioGetHioType(spec.format);
    int n = HioGetComponentCount(spec.format);
    size_t bpp = HioGetDataSizeOfFormat(spec.format);
    std::vector<unsigned char> raw(size_t(w) * h * bpp);
    spec.data = raw.data();
    if (!img->Read(spec)) {
        return out;
    }
    out.w = uint32_t(w);
    out.h = uint32_t(h);

    // Float / half images (EXR, HDR): kept high dynamic range (RGBA16F, or BC6H when compressed), never clamped to
    // 8 bits. Always linear. 16-bit integer images (height / displacement / normal maps, 16-bit colour PNG / TIFF)
    // take the same float upload with their stored 0..1 values (LUNA-NEXT rank 13): quantized to 8 bits, a height
    // map stair-stepped into terraces under bump and displacement.
    bool const u16 = (ty == HioTypeUnsignedShort);
    if (ty == HioTypeFloat || ty == HioTypeHalfFloat || u16) {
        out.isFloat = true;
        out.encoded16 = u16;
        out.grey = n == 1;
        out.rgbaf.assign(size_t(w) * h * 4, 1.0f);
        std::vector<float> &rgbaf = out.rgbaf;
        for (size_t i = 0; i < size_t(w) * h; ++i) {
            unsigned char const *p = raw.data() + i * bpp;
            for (int c = 0; c < std::min(n, 4); ++c) {
                rgbaf[i * 4 + c] = u16                  ? float(reinterpret_cast<uint16_t const *>(p)[c]) / 65535.0f
                                   : ty == HioTypeFloat ? reinterpret_cast<float const *>(p)[c]
                                                        : float(reinterpret_cast<GfHalf const *>(p)[c]);
            }
            if (n == 1) {
                rgbaf[i * 4 + 1] = rgbaf[i * 4 + 0];
                rgbaf[i * 4 + 2] = rgbaf[i * 4 + 0];
            }
        }
        out.ok = true;
        return out;
    }

    out.rgba8.assign(size_t(w) * h * 4, 255);
    std::vector<uint8_t> &rgba = out.rgba8;
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        unsigned char const *p = raw.data() + i * bpp;
        for (int c = 0; c < std::min(n, 4); ++c) {
            float v = 0.0f;
            if (ty == HioTypeUnsignedByte) v = float(p[c]) / 255.0f;
            rgba[i * 4 + c] = uint8_t(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
        }
        if (n == 1) {
            rgba[i * 4 + 1] = rgba[i * 4 + 0];
            rgba[i * 4 + 2] = rgba[i * 4 + 0];
        }
    }
    out.ok = true;
    return out;
}

RtDecodedImage DecodeImageFile(std::string const &path)
{
    try {
        return ReadImageFile(path);
    } catch (std::bad_alloc const &) {
        NoRoomForPicture(path);
        return RtDecodedImage{};
    }
}

// A decoded picture uploaded as a sampled texture: its bindless id, or RT_TEX_NONE when it couldn't be read. With
// `file`, the engine also records the file's cache stamp so the next load of the unchanged file skips the decode
// (rt_add_texture_cached); the texture itself is the same either way (float uploads ignore RT_TEX_SRGB).
uint32_t UploadDecoded(RtRenderer *rt, RtDecodedImage const &imgIn, bool srgb, RtTexFileId const *file = nullptr)
{
    if (!imgIn.ok || imgIn.w == 0 || imgIn.h == 0) {
        return RT_TEX_NONE;
    }
    // A 16-bit image used as colour is sRGB-encoded: float textures are sampled as stored (the engine ignores
    // RT_TEX_SRGB on them), so the decode happens here, in float, before the upload (alpha stays linear). The cache
    // stamp keeps the flags, so the colour and the data upload of one file never share an entry.
    RtDecodedImage decoded;
    bool const decode = imgIn.encoded16 && srgb;
    if (decode) {
        decoded.ok = true;
        decoded.isFloat = true;
        decoded.w = imgIn.w;
        decoded.h = imgIn.h;
        decoded.rgbaf = imgIn.rgbaf;
        for (size_t i = 0; i < decoded.rgbaf.size(); ++i) {
            if ((i & 3u) == 3u) continue;
            float const c = decoded.rgbaf[i];
            decoded.rgbaf[i] = (c <= 0.04045f) ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
    }
    RtDecodedImage const &img = decode ? decoded : imgIn;
    // (a height's slope is what is read of it: block-compressed or as half floats it is terraces)
    int32_t const grey16 = imgIn.encoded16 && imgIn.grey && !srgb ? RT_TEX_GREY16 : 0;
    if (file && file->ok) {
        int32_t const flags = (srgb ? RT_TEX_SRGB : 0) | grey16;
        char const *p = file->path.c_str();
        if (img.isFloat) {
            return rt_add_texture_rgbaf_stamped(rt, img.w, img.h, img.rgbaf.data(), flags, p, file->stamp.size,
                                                file->stamp.mtime, kRtTexDecodeVersion);
        }
        return rt_add_texture_rgba8_stamped(rt, img.w, img.h, img.rgba8.data(), flags, p, file->stamp.size,
                                            file->stamp.mtime, kRtTexDecodeVersion);
    }
    if (img.isFloat) {
        return rt_add_texture_rgbaf(rt, img.w, img.h, img.rgbaf.data(), grey16);
    }
    return rt_add_texture_rgba8(rt, img.w, img.h, img.rgba8.data(), srgb ? RT_TEX_SRGB : 0);
}
}  // namespace

// The pictures one material sync will load, decoded ahead on up to 6 threads in the order the sync asks for them,
// while the render thread uploads (the engine's FFI stays on the render thread). At most `window` decoded pictures
// wait unclaimed at a time, so a scene of many 4K pictures never holds them all in memory. Take() of a picture not
// started yet decodes it on the caller's thread (never waits on a stalled queue); one not on the list returns false.
struct RtTexPrefetch {
    explicit RtTexPrefetch(std::vector<std::string> paths) : _paths(std::move(paths))
    {
        _results.resize(_paths.size());
        _state.assign(_paths.size(), 0);
        for (size_t i = 0; i < _paths.size(); ++i) _index.emplace(_paths[i], i);
        unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        size_t const workers = std::min<size_t>({size_t(6), size_t(hw > 2 ? hw - 1 : 1), _paths.size()});
        _window = std::max<size_t>(2, workers * 2);
        for (size_t t = 0; t < workers; ++t) _threads.emplace_back([this] { Work(); });
    }

    ~RtTexPrefetch()
    {
        {
            std::lock_guard<std::mutex> lock(_m);
            _stop = true;
        }
        _cv.notify_all();
        for (std::thread &t : _threads) t.join();
    }

    RtTexPrefetch(RtTexPrefetch const &) = delete;
    RtTexPrefetch &operator=(RtTexPrefetch const &) = delete;

    // The picture at `path` (already resolved) when it is on the list and not taken yet: true + `out`.
    bool Take(std::string const &path, RtDecodedImage &out)
    {
        auto it = _index.find(path);
        if (it == _index.end()) return false;
        size_t const i = it->second;
        std::unique_lock<std::mutex> lock(_m);
        if (_state[i] == kTaken) return false;
        if (_state[i] == kTodo) {
            _state[i] = kTaken;  // decode here: workers skip it
            lock.unlock();
            out = DecodeImageFile(_paths[i]);
            return true;
        }
        _cv.wait(lock, [&] { return _state[i] == kDone; });
        out = std::move(_results[i]);
        _results[i] = RtDecodedImage{};
        _state[i] = kTaken;
        --_held;
        lock.unlock();
        _cv.notify_all();  // a slot in the window is free again
        return true;
    }

private:
    enum : uint8_t { kTodo = 0, kRunning = 1, kDone = 2, kTaken = 3 };

    void Work()
    {
        for (;;) {
            size_t i = 0;
            {
                std::unique_lock<std::mutex> lock(_m);
                for (;;) {
                    while (_next < _paths.size() && _state[_next] != kTodo) ++_next;
                    if (_stop || _next >= _paths.size()) return;
                    if (_held < _window) break;
                    _cv.wait(lock);
                }
                i = _next++;
                _state[i] = kRunning;
                ++_held;  // counts running + done-unclaimed
            }
            RtDecodedImage img = DecodeImageFile(_paths[i]);
            {
                std::lock_guard<std::mutex> lock(_m);
                _results[i] = std::move(img);
                _state[i] = kDone;
            }
            _cv.notify_all();
        }
    }

    std::vector<std::string> _paths;
    std::unordered_map<std::string, size_t> _index;
    std::vector<RtDecodedImage> _results;
    std::vector<uint8_t> _state;
    size_t _next = 0;
    size_t _held = 0;
    size_t _window = 2;
    bool _stop = false;
    std::mutex _m;
    std::condition_variable _cv;
    std::vector<std::thread> _threads;
};

uint32_t HdRostrumRTRenderPass::_LoadTexture2D(std::string const &rawPath, bool srgb)
{
    if (rawPath.empty() || !_rt) return RT_TEX_NONE;
    std::string path = ResolveUdimFirstTile(rawPath);
    auto key = std::make_pair(path, srgb);
    RtFileStamp const stamp = RtStampOf(path);
    uint32_t id = RT_TEX_NONE;
    auto it = _texCache.find(key);
    if (it != _texCache.end() && it->second.stamp == stamp) {
        id = it->second.id;
    } else {
        // new, or overwritten at the same path since it was loaded (another stamp): load it again. The old texture
        // goes once nothing references it (_ReleaseUnusedTextures), so a re-run with an edited picture needs no new
        // file name and leaves no copy behind.
        // First the engine's disk cache by file stamp (canonical path, size, write time): an unchanged file seen
        // before (this run or an earlier one) becomes a texture with no decode and no pixel hash.
        RtTexFileId file;
        uint64_t version = 0;
        if (std::shared_ptr<rostrum_held::Picture> const held = rostrum_held::Pictures::Of().Find(path)) {
            std::lock_guard<std::mutex> const lock(held->m);  // being painted on: its texels as they are now
            id = rt_add_texture_plain(_rt, held->w, held->h, held->px.data(),
                                      held->texel == 2 ? RT_TEX_GREY16 : srgb ? RT_TEX_SRGB : 0);
            version = held->version;
        } else {
            file = RtTexFileIdOf(path);
        }
        if (file.ok && file.stamp == stamp) {
            id = rt_add_texture_cached(_rt, file.path.c_str(), file.stamp.size, file.stamp.mtime, kRtTexDecodeVersion,
                                       srgb ? RT_TEX_SRGB : 0);
        }
        if (id == RT_TEX_NONE && version == 0) {
            RtDecodedImage img;
            if (!(_texPrefetch && _texPrefetch->Take(path, img))) img = DecodeImageFile(path);
            // the stamp is recorded only when the file was the same before and after its decode (pixels = stamp)
            bool const sameFile = file.ok && img.before == file.stamp && RtStampOf(path) == file.stamp;
            id = UploadDecoded(_rt, img, srgb, sameFile ? &file : nullptr);
        }
        if (it != _texCache.end()) _texReloaded = true;  // others may still show the old one
        _texCache[key] = TexEntry{id, stamp, version};
        if (id != RT_TEX_NONE) _texOwned.insert(id);
    }
    if (_texCollect && id != RT_TEX_NONE) _texCollect->insert(id);
    return id;
}

// The picture a material glows by: its brightness told to the engine (rt_set_texture_light), once for each texture, so its
// meshes give their light where the picture does and none where it is black.
void HdRostrumRTRenderPass::_TellGlow(std::string const &rawPath, uint32_t id)
{
    if (!_rt || id == RT_TEX_NONE || !_glowTold.insert(id).second) return;
    std::string const path = ResolveUdimFirstTile(rawPath);
    RtDecodedImage img;
    if (std::shared_ptr<rostrum_held::Picture> const held = rostrum_held::Pictures::Of().Find(path)) {
        std::lock_guard<std::mutex> const lock(held->m);
        if (held->texel != 4) return;  // (a grey of 16 bits: a height, nobody's glow)
        img.w = held->w;
        img.h = held->h;
        img.rgba8 = held->px;
        img.ok = true;
    } else {
        img = DecodeImageFile(path);
    }
    size_t const n = size_t(img.w) * img.h * 4;
    if (!img.ok || n == 0 || (img.isFloat ? img.rgbaf.size() : img.rgba8.size()) < n) return;
    // as the card reads it: 8 and 16 bit pictures are sRGB, float ones linear (UploadDecoded)
    auto const linear = [](float c) { return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f); };
    std::vector<float> px(n);
    if (img.isFloat) {
        for (size_t i = 0; i < n; ++i) px[i] = img.encoded16 && (i & 3u) != 3u ? linear(img.rgbaf[i]) : img.rgbaf[i];
    } else {
        float of[256];
        for (int i = 0; i < 256; ++i) of[i] = linear(float(i) / 255.0f);
        for (size_t i = 0; i < n; ++i) px[i] = of[img.rgba8[i]];
    }
    rt_set_texture_light(_rt, id, img.w, img.h, px.data());
}

// A light's emission / gobo image as linear float RGBA (USD UV: v up), with an importance table in the engine.
uint32_t HdRostrumRTRenderPass::_LoadLightTexture(std::string const &path)
{
    if (path.empty() || !_rt) return RT_TEX_NONE;
    RtFileStamp const stamp = RtStampOf(path);
    auto it = _lightTexCache.find(path);
    if (it != _lightTexCache.end() && it->second.stamp == stamp) {
        if (it->second.id != RT_TEX_NONE) _lightTexIds.insert(it->second.id);
        return it->second.id;
    }
    uint32_t w = 0, h = 0;
    std::vector<float> px;
    uint32_t id = RT_TEX_NONE;
    if (LoadHdriRgba32f(path, w, h, px)) {
        // LoadHdriRgba32f reads top row first; light UV v grows upward (row 0 = bottom)
        std::vector<float> flipped(px.size());
        size_t rowF = size_t(w) * 4;
        for (uint32_t y = 0; y < h; ++y) {
            std::memcpy(flipped.data() + size_t(y) * rowF, px.data() + size_t(h - 1 - y) * rowF, rowF * sizeof(float));
        }
        id = rt_add_light_texture(_rt, w, h, flipped.data());
    }
    _lightTexCache[path] = TexEntry{id, stamp};
    if (id != RT_TEX_NONE) {
        _texOwned.insert(id);
        _lightTexIds.insert(id);
    }
    return id;
}

// An IES profile's 181 x 72 grid (rows theta, columns phi) as a float texture, value in every channel.
uint32_t HdRostrumRTRenderPass::_LoadIesTexture(std::string const &path, RtIesProfile const &ies)
{
    if (!_rt || !ies.valid || ies.grid.size() != size_t(RtIesProfile::kRows) * RtIesProfile::kCols) return RT_TEX_NONE;
    auto it = _iesTexCache.find(path);
    if (it != _iesTexCache.end()) {
        if (it->second != RT_TEX_NONE) _lightTexIds.insert(it->second);
        return it->second;
    }
    std::vector<float> rgba(ies.grid.size() * 4);
    for (size_t i = 0; i < ies.grid.size(); ++i) {
        float v = std::max(ies.grid[i], 0.0f);
        rgba[i * 4 + 0] = v;
        rgba[i * 4 + 1] = v;
        rgba[i * 4 + 2] = v;
        rgba[i * 4 + 3] = 1.0f;
    }
    uint32_t id = rt_add_texture_rgbaf(_rt, RtIesProfile::kCols, RtIesProfile::kRows, rgba.data(), 0);
    _iesTexCache[path] = id;
    if (id != RT_TEX_NONE) {
        _texOwned.insert(id);
        _lightTexIds.insert(id);
    }
    return id;
}

void HdRostrumRTRenderPass::_ReleaseUnusedTextures()
{
    if (!_rt || _texOwned.empty()) return;
    std::vector<uint32_t> dead;
    for (uint32_t id : _texOwned) {
        if (!_matTexIds.count(id) && !_decalTexIds.count(id) && !_lightTexIds.count(id) &&
            !_matcapTexIds.count(id))
            dead.push_back(id);
    }
    if (dead.empty()) return;
    std::set<uint32_t> const gone(dead.begin(), dead.end());
    for (auto it = _texCache.begin(); it != _texCache.end();) {
        it = gone.count(it->second.id) ? _texCache.erase(it) : std::next(it);
    }
    for (auto it = _lightTexCache.begin(); it != _lightTexCache.end();) {
        it = gone.count(it->second.id) ? _lightTexCache.erase(it) : std::next(it);
    }
    for (auto it = _iesTexCache.begin(); it != _iesTexCache.end();) {
        it = gone.count(it->second) ? _iesTexCache.erase(it) : std::next(it);
    }
    rt_release_textures(_rt, dead.data(), uint32_t(dead.size()));
    for (uint32_t id : dead) {
        _texOwned.erase(id);
        _glowTold.erase(id);
    }
}

int32_t HdRostrumRTRenderPass::_AskedViewMode() const
{
    VtValue const *vm = _delegate->SettingBool("rostrum:rt:interactive", false) ? _delegate->SettingValue("rostrum:rt:view_mode") : nullptr;
    std::string text;
    if (vm && vm->IsHolding<std::string>()) text = vm->UncheckedGet<std::string>();
    else if (vm && vm->IsHolding<TfToken>()) text = vm->UncheckedGet<TfToken>().GetString();
    return text.empty() ? -1 : rt_view_mode_from_str(text.c_str());
}

bool HdRostrumRTRenderPass::_DrawsUnlit() const
{
    int32_t const mode = _AskedViewMode();
    return mode == RT_VIEW_SOLID || mode == RT_VIEW_WIREFRAME;
}

void HdRostrumRTRenderPass::_SendHeldPictures()
{
    rostrum_held::Pictures &all = rostrum_held::Pictures::Of();
    uint64_t const serial = all.Serial();
    if (!_rt || serial == _heldSerial) return;
    _heldSerial = serial;
    std::vector<uint32_t> boxes;
    for (auto it = _texCache.begin(); it != _texCache.end();) {
        TexEntry &e = it->second;
        std::shared_ptr<rostrum_held::Picture> const p = all.Find(it->first.first);
        if (!p && e.held == 0) {
            ++it;
            continue;
        }
        bool sent = false;
        if (p && e.held != 0) {
            std::lock_guard<std::mutex> const lock(p->m);
            boxes.clear();
            for (rostrum_held::Box const &b : p->Since(e.held)) boxes.insert(boxes.end(), {b.x, b.y, b.w, b.h});
            sent = boxes.empty() ||
                   rt_update_texture(_rt, e.id, p->w, p->h, p->texel, p->px.data(), boxes.data(),
                                     uint32_t(boxes.size() / 4)) != 0;
            if (sent) e.held = p->version;
        }
        if (sent) {
            ++it;
            continue;
        }
        // held from now on, held no longer, or another size: its materials look it up again
        it = _texCache.erase(it);
        _syncedMatVer = 0;
    }
}

void HdRostrumRTRenderPass::_CheckTextureFiles()
{
    for (auto const &[key, e] : _texCache) {
        if (RtStampOf(key.first) != e.stamp) {
            _syncedMatVer = 0;      // every material again (cached pictures are reused; only the changed one loads)
            _decalSettings = {};    // and the decals
            break;
        }
    }
    for (auto const &[path, e] : _lightTexCache) {
        if (RtStampOf(path) != e.stamp) {
            _syncedLightVer = 0;
            break;
        }
    }
    if (!_syncedDomeFile.empty() && RtStampOf(_syncedDomeFile) != _syncedDomeStamp) {
        _syncedDomeFile.clear();  // the sky's HDRI loads again
        _syncedLightVer = 0;
    }
}

std::vector<std::pair<uint32_t, uint32_t>> HdRostrumRTRenderPass::_LoadUdimTextures(std::string const &patternPath, bool srgb)
{
    std::vector<std::pair<uint32_t, uint32_t>> out;
    size_t pos = patternPath.find("<UDIM>");
    if (pos == std::string::npos) pos = patternPath.find("<udim>");
    if (pos == std::string::npos) {
        uint32_t t = _LoadTexture2D(patternPath, srgb);
        if (t != RT_TEX_NONE) out.emplace_back(1001u, t);
        return out;
    }
    for (uint32_t tile = 1001; tile < 1001 + kUdimTiles; ++tile) {
        std::string cand = patternPath;
        cand.replace(pos, 6, std::to_string(tile));
        std::error_code ec;
        if (std::filesystem::is_regular_file(std::filesystem::u8path(cand), ec)) {
            uint32_t texId = _LoadTexture2D(cand, srgb);
            if (texId != RT_TEX_NONE) out.emplace_back(tile, texId);
        }
    }
    if (out.empty()) {
        uint32_t t = _LoadTexture2D(patternPath, srgb);
        if (t != RT_TEX_NONE) out.emplace_back(1001u, t);
    }
    return out;
}

// Projected decals for Luna: Raster's material view (Storm's depth decals; decals:luna) and
// every traced surface hit (decals.slang), from the renderer settings core hydra.cpp
// set_decals writes (decal_stage.h Projections): rostrum:decals:toBox (world -> unit box per picture), :picture,
// :opacity, :fade (degrees), :targets (prim paths joined by spaces, "" = every surface), :multiply (1 = Multiply
// blend, absent = Mix), :roughness and :normal (its pictures of those, "" = none). Sent again only when a setting or the set of meshes changed.
void HdRostrumRTRenderPass::_SyncRasterDecals()
{
    static char const *const kKeys[8] = {"rostrum:decals:toBox",   "rostrum:decals:picture", "rostrum:decals:opacity",
                                         "rostrum:decals:fade",    "rostrum:decals:targets", "rostrum:decals:multiply",
                                         "rostrum:decals:roughness", "rostrum:decals:normal"};
    std::array<VtValue, 8> now;
    for (size_t k = 0; k < now.size(); ++k) {
        if (VtValue const *v = _delegate->SettingValue(kKeys[k])) now[k] = *v;
    }
    if (now == _decalSettings && _decalMeshCount == _meshSync.size()) return;
    _decalSettings = now;
    _decalMeshCount = _meshSync.size();
    _decalTexIds.clear();
    _texCollect = &_decalTexIds;

    VtMatrix4dArray const toBox = now[0].GetWithDefault<VtMatrix4dArray>();
    VtStringArray const pictures = now[1].GetWithDefault<VtStringArray>();
    VtFloatArray const opacity = now[2].GetWithDefault<VtFloatArray>();
    VtFloatArray const fade = now[3].GetWithDefault<VtFloatArray>();
    VtStringArray const targets = now[4].GetWithDefault<VtStringArray>();
    VtIntArray const multiply = now[5].GetWithDefault<VtIntArray>();
    VtStringArray const roughness = now[6].GetWithDefault<VtStringArray>();
    VtStringArray const normals = now[7].GetWithDefault<VtStringArray>();

    std::vector<float> mats;
    std::vector<uint32_t> tex, tcount, tids, mul, rgh, nrm;
    std::vector<float> op, fd;
    for (size_t i = 0; i < toBox.size() && i < pictures.size(); ++i) {
        auto const load = [&](VtStringArray const &files, bool colour) {
            return i < files.size() && !files[i].empty() ? _LoadTexture2D(files[i], colour) : RT_TEX_NONE;
        };
        uint32_t const t = load(pictures, true);
        if (t == RT_TEX_NONE && !pictures[i].empty()) continue;  // its shape is that picture's: can't be read, not drawn
        uint32_t const r = load(roughness, false), b = load(normals, false);
        if (t == RT_TEX_NONE && r == RT_TEX_NONE && b == RT_TEX_NONE) continue;
        GfMatrix4f const m(toBox[i]);  // USD row-vector memory == column-major for column vectors
        // Targets: the meshes at or under each named prim (Luna mesh ids); the decal stands once for every four of them.
        std::vector<uint32_t> ids;
        if (i < targets.size()) {
            for (std::string const &word : TfStringTokenize(targets[i])) {
                SdfPath const target(word);
                if (target.IsEmpty()) continue;
                for (auto const &[path, held] : _meshSync) {
                    if (path.HasPrefix(target)) ids.push_back(uint32_t(held.id));
                }
            }
            if (ids.empty() && !targets[i].empty()) continue;  // none of its targets is drawn: it lands on nothing
        }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        for (size_t from = 0; from == 0 || from < ids.size(); from += 4) {
            mats.insert(mats.end(), m.GetArray(), m.GetArray() + 16);
            tex.push_back(t);
            rgh.push_back(r);
            nrm.push_back(b);
            op.push_back(i < opacity.size() ? opacity[i] : 1.0f);
            fd.push_back(i < fade.size() ? fade[i] : 180.0f);
            mul.push_back(i < multiply.size() && multiply[i] != 0 ? 1u : 0u);
            uint32_t const n = uint32_t(std::min<size_t>(4, ids.size() - from));
            tcount.push_back(n);
            for (uint32_t k = 0; k < 4; ++k) tids.push_back(k < n ? ids[from + k] : 0u);
        }
    }
    rt_set_raster_decals(_rt, uint32_t(tex.size()), mats.data(), tex.data(), op.data(), fd.data(), tcount.data(),
                         tids.data(), mul.data(), rgh.data(), nrm.data());
    _texCollect = nullptr;
    _ReleaseUnusedTextures();
}

namespace {
RtRig const *RigOf(RtScene const &scene, SdfPath const &path);
bool Dragged(RtScene const &scene, SdfPath const &path);
bool SlideWaits(RtScene const &scene, SdfPath const &path, uint64_t held);
}

bool HdRostrumRTRenderPass::_MayDice() const
{
    return !_delegate->SettingBool("rostrum:rt:interactive", false) && !_delegate->SettingBool("rostrum:rt:metering", false) &&
           _delegate->SettingBool("rostrum:rt:adaptive_subdiv", true);
}

void HdRostrumRTRenderPass::_Sync()
{
    SdfPathVector lost;
    bool const cages = _dices && _MayDice();
    {
        RtScene &scene = _delegate->Scene();
        std::lock_guard<std::mutex> lock(scene.lock);
        for (auto &[path, m] : scene.meshes) {
            auto const held = _meshSync.find(path);
            bool const drag = Dragged(scene, path), rigged = RigOf(scene, path) != nullptr;
            m.dragged = m.dragged || drag;
            // (what tells the engine of a drag is by the mesh's points: they stay from now on)
            bool const points = drag || SlideWaits(scene, path, held == _meshSync.end() ? 0 : held->second.slide);
            m.keep = m.keep || points;
            bool const strands = m.IsCurves() && !m.packedStrands;
            if (!(strands || m.gone || m.stale) || !_Drawn(m)) continue;
            bool const none = held == _meshSync.end();
            if (strands && (none || held->second.strands != m.strands.version)) lost.push_back(path);
            if (m.stale && !rigged) {  // (only ever the prim itself)
                lost.push_back(path);
                continue;
            }
            // (a part is no prim of its own; a rig, whose points must each have vertices of their own, and a drag go by the points
            // that went with the rest)
            bool const has = !none && (held->second.geom == m.geomVersion || (m.moves.base != 0 && held->second.geom == m.moves.base));
            if (m.gone && ((cages && m.goneCage) || !has || (m.vertexPoint.empty() && (rigged || points)) || (rigged && !m.joined.empty())))
                lost.push_back(GetRenderIndex()->GetRprimPathFromPrimId(m.hydraPrimId));
        }
    }
    rostrum_mark::Again(*GetRenderIndex(), lost,
                        {HdMeshTopologySchema::GetDefaultLocator(), HdBasisCurvesTopologySchema::GetDefaultLocator()});
}

bool HdRostrumRTRenderPass::_Drawn(RtMeshData const &m) const
{
    return rostrum_tags::MeshDrawn(m.visible, m.isGuide, _showGuides);  // T-21: render_tags.h
}

// `m` as the engine reads it, its textures loaded (material_table.h Lowered: offsets from its own start).
void HdRostrumRTRenderPass::_LowerMaterial(SdfPath const &path, RtMaterialData const &m, rostrum_mat::Lowered &out)
{
    out = {};
    // A material slot's UDIM tile table (GpuMaterial.udim_tables: the table's svm data float4 offset + 1; 0 = a
    // plain texture, or a UDIM with only its first tile): every tile's texture in engine/src/udim.rs's layout,
    // which common.slang matSlotTex reads. The slot itself keeps _LoadTexture2D's first tile.
    auto slotUdimTable = [&](std::string const &raw, bool srgb) -> uint32_t {
        if (raw.find("<UDIM>") == std::string::npos && raw.find("<udim>") == std::string::npos) return 0u;
        auto tiles = _LoadUdimTextures(raw, srgb);
        if (tiles.empty() || (tiles.size() == 1 && tiles[0].first == 1001u)) return 0u;
        std::vector<uint32_t> pairs;
        pairs.reserve(tiles.size() * 2);
        for (auto const &[tile, tid] : tiles) {
            pairs.push_back(tile);
            pairs.push_back(tid);
        }
        size_t const off = out.data.size() / 4;
        out.data.resize(out.data.size() + RT_UDIM_TABLE_FLOATS, 0.0f);
        rt_udim_table(pairs.data(), uint32_t(tiles.size()), out.data.data() + off * 4);
        return uint32_t(off) + 1u;
    };

    RtGpuMaterial g = DefaultGpuMaterial();
    g.base_color_alpha[0] = m.baseColor[0];
    g.base_color_alpha[1] = m.baseColor[1];
    g.base_color_alpha[2] = m.baseColor[2];
    g.base_color_alpha[3] = m.opacity;
    g.rough_metal_ior_spec[0] = m.roughness;
    g.rough_metal_ior_spec[1] = m.metallic;
    g.rough_metal_ior_spec[2] = m.ior;
    g.rough_metal_ior_spec[3] = m.specularLevel;
    g.emission_strength[0] = m.emission[0];
    g.emission_strength[1] = m.emission[1];
    g.emission_strength[2] = m.emission[2];
    g.emission_strength[3] = m.emissionStrength;
    g.coat_params[0] = m.coatWeight;
    g.coat_params[1] = m.coatRoughness;
    g.coat_params[2] = m.coatIor;
    g.coat_params[3] = m.transmission;
    g.coat_tint_subsurf[0] = m.coatTint[0];
    g.coat_tint_subsurf[1] = m.coatTint[1];
    g.coat_tint_subsurf[2] = m.coatTint[2];
    g.coat_tint_subsurf[3] = m.subsurfaceWeight;
    g.sheen_params[0] = m.sheenWeight;
    g.sheen_params[1] = m.sheenRoughness;
    g.sheen_params[2] = m.alphaThreshold;
    g.sheen_params[3] = m.bumpStrength;
    g.sigma_a[3] = m.bumpDistance;  // the height texture's Cycles Bump distance (bsdf.slang)
    g.sheen_tint_aniso[0] = m.sheenTint[0];
    g.sheen_tint_aniso[1] = m.sheenTint[1];
    g.sheen_tint_aniso[2] = m.sheenTint[2];
    g.sheen_tint_aniso[3] = m.anisotropy;
    g.subsurf_color_radius[0] = m.subsurfaceColor[0];
    g.subsurf_color_radius[1] = m.subsurfaceColor[1];
    g.subsurf_color_radius[2] = m.subsurfaceColor[2];
    g.subsurf_color_radius[3] = m.thinFilmThickness;
    g.sss_aniso_hair[0] = m.subsurfaceScale;
    g.sss_aniso_hair[1] = m.anisotropyRotation;
    g.sss_aniso_hair[2] = m.hairRadialRoughness;
    g.sss_aniso_hair[3] = m.hairCuticleShiftRad;
    if (m.isHair) g.tex_ids1[2] |= 8u;
    g.tex_ids1[2] |= ((m.anisoRadialAxis & 3u) << 4u);
    if (m.thinWalled) g.tex_ids1[2] |= 0x40u;
    if (m.film) g.tex_ids1[2] |= m.filmTakes ? 0x180u : 0x80u;  // bsdf.slang MAT_FILM, MAT_FILM_TAKES
    g.tex_ids1[2] |= (std::min(m.layers, 0x7Fu) << 9u);          // bsdf.slang materialLayers
    uint32_t tfIorPack = uint32_t(std::clamp(m.thinFilmIor, 1.0f, 5.0f) * 10000.0f + 0.5f) & 0xFFFFu;
    g.tex_ids1[2] |= (tfIorPack << 16u);

    g.tex_ids0[0] = _LoadTexture2D(m.baseColorTex, true);
    // a UDIM base colour: Solid view (raster.slang) and the slot reader read every tile (common.slang matSlotTex)
    g.udim_tables[3] = slotUdimTable(m.baseColorTex, true);
    g.tex_ids0[1] = _LoadTexture2D(m.roughnessTex, false);
    g.tex_ids0[2] = _LoadTexture2D(m.metallicTex, false);
    if (!m.normalTex.empty()) {
        g.tex_ids0[3] = _LoadTexture2D(m.normalTex, false);
        g.tex_ids1[2] |= 4u;  // tangent normal map
    } else if (!m.bumpTex.empty()) {
        g.tex_ids0[3] = _LoadTexture2D(m.bumpTex, false);
        g.tex_ids1[2] |= 1u;  // height bump map
    }
    g.tex_ids1[0] = _LoadTexture2D(m.emissionTex, true);
    if (m.emissionStrength > 0.0f) _TellGlow(m.emissionTex, g.tex_ids1[0]);
    g.tex_ids1[1] = _LoadTexture2D(m.opacityTex, false);
    // a UDIM opacity: the shadow / alpha cut-out and the surface read each tile (common.slang matSlotTex)
    g.udim_tables[0] = slotUdimTable(m.opacityTex, false);
    if (m.opacityFromGrey) g.tex_ids1[2] |= 2u;
    uint32_t dispScalePack = uint32_t(std::clamp(m.dispersionScale, 0.0f, 1.0f) * 255.0f + 0.5f) & 0xFFu;
    uint32_t dispAbbePack = uint32_t(std::clamp(m.dispersionAbbe, 1.0f, 200.0f) * 20.0f + 0.5f) & 0xFFFu;
    g.tex_ids1[3] = (m.procMode & 0xFFu) | (dispScalePack << 8u) | (dispAbbePack << 16u) | (m.cut ? 1u << 28u : 0u);  // MAT_CUT
    g.proc_color_b[0] = m.procColorB[0];
    g.proc_color_b[1] = m.procColorB[1];
    g.proc_color_b[2] = m.procColorB[2];
    g.proc_color_b[3] = m.procScale;
    g.proc_color_c[0] = m.procColorC[0];
    g.proc_color_c[1] = m.procColorC[1];
    g.proc_color_c[2] = m.procColorC[2];
    g.proc_color_c[3] = m.procParam2;
    g.proc_params[0] = m.procDir;
    g.proc_params[1] = m.procFlags;
    g.proc_params[2] = m.bumpProcKind;
    g.proc_params[3] = m.bumpProcScale;
    g.proc_bump2[0] = m.bumpProcStrength;
    g.proc_bump2[1] = m.bumpProcDistortion;
    g.proc_bump2[2] = m.bumpProcPhase;
    g.proc_bump2[3] = m.procParam2;

    // The compiled GPU SVM bytecode: the surface program, then the bump program, their data offsets moved past the
    // tables above and the textures / UDIMs patched in
    uint32_t const dataBase = uint32_t(out.data.size() / 4);
    out.data.insert(out.data.end(), m.svmData.begin(), m.svmData.end());
    out.data.resize((out.data.size() + 3) / 4 * 4, 0.0f);
    // (none of its AOV output blocks' passes asked: what only they need is left out)
    auto const passAt = [&](std::string const &name) {
        auto const at = std::find(_askedPasses.begin(), _askedPasses.end(), name);
        return at == _askedPasses.end() ? 0xFFFFFFFFu : uint32_t(at - _askedPasses.begin());
    };
    bool const writes = std::any_of(m.passes.begin(), m.passes.end(), [&](std::string const &n) { return passAt(n) != 0xFFFFFFFFu; });
    uint32_t const surfCount = m.passes.empty() || writes ? uint32_t(m.svmNodes.size()) : std::min(m.passesFrom, uint32_t(m.svmNodes.size()));
    uint32_t const bumpCount = uint32_t(m.bumpSvmNodes.size());
    for (auto const *prog : {&m.svmNodes, &m.bumpSvmNodes}) {
        size_t left = prog == &m.svmNodes ? surfCount : bumpCount;
        for (RtSvmNode ins : *prog) {
            if (left-- == 0) break;
            if (ins.op[0] == SVM_WRITE_PASS) {
                ins.op[3] = ins.op[3] < m.passes.size() ? passAt(m.passes[ins.op[3]]) : 0xFFFFFFFFu;
            } else if (ins.op[0] == SVM_LAYER) {  // (its surfaces are lowered before it)
                auto const of = _matSlots.find(RtLayerPath(path, ins.op[3]));
                ins.op[3] = of != _matSlots.end() ? of->second.place.index : 0u;
            }
            bool const reads = SvmReadsData(ins.op[0], ins.op[1] >> 16);
            if (reads) ins.op[3] += dataBase;  // 32-bit data offset
            out.nodes.push_back(ins);
            out.readsData.push_back(reads);
        }
    }

    for (SvmTexRef const &tr : m.svmTexRefs) {
        if (!tr.isBump && tr.nodeIdx >= surfCount) continue;
        uint32_t const node = (tr.isBump ? surfCount : 0u) + tr.nodeIdx;
        if (node >= out.nodes.size()) continue;
        RtSvmNode &ins = out.nodes[node];
        if (!tr.isUdim) {
            ins.op[3] = _LoadTexture2D(tr.path, tr.srgb);  // the full 32-bit texture id (RT_TEX_NONE = none)
            out.readsData[node] = 0;
        } else {
            auto tiles = _LoadUdimTextures(tr.path, tr.srgb);
            uint32_t off = ins.op[3];
            if (size_t(off) * 4 + RT_UDIM_TABLE_FLOATS <= out.data.size()) {
                // the table svm.slang reads (engine/src/udim.rs): every tile's texture, none where a file is
                // missing (the shader then samples the fallback, the first tile)
                std::vector<uint32_t> pairs;
                pairs.reserve(tiles.size() * 2);
                for (auto const &[tile, tid] : tiles) {
                    pairs.push_back(tile);
                    pairs.push_back(tid);
                }
                rt_udim_table(pairs.data(), uint32_t(tiles.size()), out.data.data() + size_t(off) * 4);
            }
        }
    }

    g.svm_span[0] = 0;
    g.svm_span[1] = surfCount;
    g.svm_span[2] = surfCount;
    g.svm_span[3] = bumpCount;
    // Blender's Translucent BSDF (bsdf.slang's back-side Lambert lobe): its share of the diffuse lobe, and its colour
    // packed in one float's bits (0x3F high byte: always a normal float; bsdf.slang unpackTranslucentColor)
    {
        auto q = [](float x) { return uint32_t(std::lround(std::clamp(x, 0.0f, 1.0f) * 255.0f)); };
        uint32_t const bits = 0x3F000000u | (q(m.translucentColor[0]) << 16) | (q(m.translucentColor[1]) << 8) |
                              q(m.translucentColor[2]);
        float packed = 0.0f;
        std::memcpy(&packed, &bits, sizeof packed);
        g.coat_extra[2] = std::clamp(m.translucency, 0.0f, 1.0f);
        g.coat_extra[3] = packed;
    }

    // M3 look-dev: specular tint (dielectric tint / conductor F82), SSS anisotropy, Beer-Lambert absorption,
    // coat normal, full indirect detail, fused bump height register
    HdRenderIndex *index = GetRenderIndex();
    auto const *hm = index ? dynamic_cast<HdRostrumRTMaterial const *>(
                                 index->GetSprim(HdPrimTypeTokens->material, m.layer < 0 ? path : path.GetParentPath()))
                           : nullptr;
    if (hm) {
        RtMaterialLookDev const &ld = hm->LookDev(m.layer);
        g.spec_tint_sss_g[0] = std::max(ld.specularTint[0], 0.0f);
        g.spec_tint_sss_g[1] = std::max(ld.specularTint[1], 0.0f);
        g.spec_tint_sss_g[2] = std::max(ld.specularTint[2], 0.0f);
        g.spec_tint_sss_g[3] = std::clamp(ld.subsurfaceAnisotropy, -0.9f, 0.9f);
        if (!m.thinWalled) {
            g.sigma_a[0] = std::max(ld.sigmaA[0], 0.0f);
            g.sigma_a[1] = std::max(ld.sigmaA[1], 0.0f);
            g.sigma_a[2] = std::max(ld.sigmaA[2], 0.0f);
            // OpenPBR transmission_scatter: the medium's scattering and its HG g (wavefront.slang free flight)
            g.sigma_s[0] = std::max(ld.sigmaS[0], 0.0f);
            g.sigma_s[1] = std::max(ld.sigmaS[1], 0.0f);
            g.sigma_s[2] = std::max(ld.sigmaS[2], 0.0f);
            g.sigma_s[3] = std::clamp(ld.transmissionScatterAnisotropy, -0.95f, 0.95f);
        }
        // OpenPBR coat_darkening / coat_roughness_anisotropy (bsdf.slang)
        g.coat_extra[0] = std::clamp(ld.coatDarkening, 0.0f, 1.0f);
        g.coat_extra[1] = std::clamp(ld.coatRoughnessAnisotropy, 0.0f, 1.0f);
        // Wave 12: the diffuse lobe's own roughness (0 = Lambert), never the specular one
        g.coat_bump[3] = std::clamp(ld.diffuseRoughness, 0.0f, 1.0f);
        g.tex_ids2[0] = _LoadTexture2D(ld.specularTintTex, true);
        g.udim_tables[1] = slotUdimTable(ld.specularTintTex, true);  // a UDIM tint: every tile
        uint32_t flags2 = ld.fullIndirectDetail ? RT_MAT2_FULL_INDIRECT_DETAIL : 0u;
        if (ld.coatNormal.kind != RtCoatNormalData::None && !ld.coatNormal.tex.empty()) {
            uint32_t ct = _LoadTexture2D(ld.coatNormal.tex, ld.coatNormal.texSrgb);
            if (ct != RT_TEX_NONE) {
                g.tex_ids2[1] = ct;
                g.udim_tables[2] = slotUdimTable(ld.coatNormal.tex, ld.coatNormal.texSrgb);  // every tile
                flags2 |= (ld.coatNormal.kind == RtCoatNormalData::TangentNormalMap) ? RT_MAT2_COAT_NORMAL_MAP
                                                                                      : RT_MAT2_COAT_BUMP_HEIGHT;
                g.coat_bump[0] = ld.coatNormal.strength;
                g.coat_bump[1] = ld.coatNormal.distance;
                g.coat_bump[2] = ld.coatNormal.invert ? 1.0f : 0.0f;
            }
        }
        g.tex_ids2[2] = flags2;
        // the engine validates it against the bump program (upload_materials)
        g.tex_ids2[3] = (ld.fusedBumpHeightReg >= 0 && ld.fusedBumpHeightReg < 48 && bumpCount > 0)
                            ? uint32_t(ld.fusedBumpHeightReg + 1)
                            : 0u;
    }
    if (m.baseColorWired || !m.baseColorTex.empty() || m.procMode != 0u) {
        g.tex_ids2[2] |= RT_MAT2_BASE_COLOR_WIRED;
    }
    if (m.copyTint) g.tex_ids2[2] |= RT_MAT2_COPY_TINT;
    if (auto const lg = _lightGroupSlots.find(m.lightGroup); lg != _lightGroupSlots.end())
        g.tex_ids2[2] |= std::min(lg->second + 1u, 0xFFFu) << 8u;
    out.gpu = g;
}

namespace {

// The light group an output "lightgroup:<name>" is of; empty for another output, and for the lights of no group
std::string LightGroupOf(std::string const &aov)
{
    if (aov.compare(0, 11, "lightgroup:") != 0) return {};
    std::string const g = aov.substr(11);
    return g == "rest" || g == "__rest__" || g == "default" ? std::string() : g;
}

// A prim's parts in materials of their own are meshes under it (mesh.cpp).
bool IsPart(SdfPath const &path)
{
    return path.IsPrimPath() && TfStringStartsWith(path.GetName(), "rostrumRtPart");
}

// The rig that bends the mesh `path`, or the prim it is a part of.
RtRig const *RigOf(RtScene const &scene, SdfPath const &path)
{
    if (scene.rigs.empty()) return nullptr;
    auto at = scene.rigs.find(path);
    if (at == scene.rigs.end() && IsPart(path)) at = scene.rigs.find(path.GetParentPath());
    return at != scene.rigs.end() && at->second.Active() ? &at->second : nullptr;
}

// The engine moves points of the mesh `path`, or of the prim it is a part of (RtScene::grabs).
bool Dragged(RtScene const &scene, SdfPath const &path)
{
    if (scene.grabs.empty()) return false;
    auto at = scene.grabs.find(path);
    if (at == scene.grabs.end() && IsPart(path)) at = scene.grabs.find(path.GetParentPath());
    return at != scene.grabs.end() && !at->second.refused;
}

// Something `path` wears is to be slid by the engine (RtScene::slides), which has `held` of it: it is told by the mesh's arrays.
bool SlideWaits(RtScene const &scene, SdfPath const &path, uint64_t held)
{
    if (scene.slides.empty()) return false;
    auto at = scene.slides.find(path);
    if (at == scene.slides.end() && IsPart(path)) at = scene.slides.find(path.GetParentPath());
    return at != scene.slides.end() && !at->second.refused && at->second.key != held;
}

// `f` on the mesh of the prim `path` and on each of its parts.
template <class F>
void EachRigMesh(RtScene &scene, SdfPath const &path, F &&f)
{
    for (auto it = scene.meshes.lower_bound(path); it != scene.meshes.end() && it->first.HasPrefix(path); ++it)
        if (it->first == path || (IsPart(it->first) && it->first.GetParentPath() == path)) f(it->first, it->second);
}

// `names` as the engine has them: 0 for the one a mesh takes as its second UV set (mesh.cpp FindSecondaryUv).
std::vector<uint64_t> SlideNames(std::vector<TfToken> const &names)
{
    std::vector<uint64_t> out;
    for (TfToken const &n : names) out.push_back(PrimvarHash(n.GetString()));
    for (char const *second : kSecondaryUvNames)
        if (auto const at = std::find(names.begin(), names.end(), TfToken(second)); at != names.end()) {
            out[size_t(at - names.begin())] = 0;
            break;
        }
    return out;
}

}  // namespace

// The skinned meshes the engine bends itself: a rig is sent once, then the pose alone. One it can't bend (its picture is
// displaced or diced, its normals are not one a point, the card refused) is marked for the core, which bends it then.
void HdRostrumRTRenderPass::_SyncRigs(RtScene &scene)
{
    // the engine ends the ride of the hair on a rig that goes or changes (rt_set_mesh_ride_on)
    auto unlaid = [&](SdfPath const &path) {
        for (auto const &[hair, ride] : scene.rides)
            if (ride.surface == path)
                if (auto const at = _meshSync.find(hair); at != _meshSync.end()) at->second.ride = 0;
    };
    auto drop = [&](SdfPath const &path) {
        auto const held = _rigSync.find(path);
        if (held == _rigSync.end()) return;
        rt_set_rig(_rt, held->second.number, nullptr);
        unlaid(path);
        _rigSync.erase(held);
        EachRigMesh(scene, path, [&](SdfPath const &p, RtMeshData &) {
            auto const at = _meshSync.find(p);
            if (at == _meshSync.end() || at->second.rig == 0) return;
            at->second.rig = 0;
            at->second.Resend();  // (the engine has it bent alone)
            _arraysMissing = true;
        });
    };
    for (auto it = scene.rigs.begin(); it != scene.rigs.end();) {
        auto const &path = it->first;
        RtRig &r = it->second;
        if (r.steps.empty()) {
            drop(path);
            it = scene.rigs.erase(it);
            continue;
        }
        ++it;
        if (r.refused) continue;
        auto refuse = [&](char const *why) {
            std::fprintf(stderr, "[rostrum-rt] %s: bent by the processor (%s)\n", path.GetText(), why);
            r.refused = true;
            drop(path);
        };
        uint32_t const *const n = r.sizes.cdata();
        bool const normals = (n[5] & RT_RIG_NORMALS) != 0;
        char const *not_plain = nullptr;
        std::vector<std::pair<MeshSync *, RtMeshData const *>> drawn;
        bool any = false, waits = false;
        EachRigMesh(scene, path, [&](SdfPath const &p, RtMeshData &m) {
            any = true;
            auto const at = _meshSync.find(p);
            if (at == _meshSync.end() || !_Drawn(m) || m.VertexCount() == 0) return;
            MeshSync &s = at->second;
            if (!s.rows || !s.rows->plain || s.rows->vertexCount != m.VertexCount()) not_plain = "displaced or diced";
            else if (m.gone && (m.vertexPoint.empty() || !m.joined.empty())) waits = true;  // its points come with its next Sync (_Sync)
            else if (m.pointCount != n[0] || m.vertexPoint.size() != m.VertexCount()) not_plain = "other points";
            else if (normals && !m.normalByPoint) not_plain = "normals of its corners";
            else if (!m.vertexVelocities.empty() || !m.pointsT0.empty()) not_plain = "it holds its own motion";
            drawn.emplace_back(&s, &m);
        });
        if (not_plain) {
            refuse(not_plain);
            continue;
        }
        if (waits) {
            _arraysMissing = true;
            continue;
        }
        if (!any && !GetRenderIndex()->GetRprim(path)) {
            refuse("not a mesh drawn by itself");
            continue;
        }
        // hidden: the pose waits, but for springs, which go on from every picture, and hair on it that is seen
        bool const ridden = std::any_of(scene.rides.begin(), scene.rides.end(), [&](auto const &ride) {
            if (ride.second.surface != path) return false;
            auto const hair = scene.meshes.find(ride.first);
            return hair != scene.meshes.end() && _Drawn(hair->second);
        });
        if (drawn.empty() && !ridden && !(n[5] & RT_RIG_JIGGLE)) continue;
        RigSync &held = _rigSync[path];
        if (held.number != r.number || held.key != r.key) {
            RtRigDesc d{};
            d.key = r.key;
            d.points = n[0], d.influences = n[1], d.joints = n[2], d.shapes = n[3];
            d.capsules = n[4], d.flags = n[5], d.mush_iterations = n[6], d.substeps = n[7];
            float const *const f = r.numbers.cdata();
            d.mush_step = f[0], d.mush_amount = f[1], d.h = f[2];
            for (int k = 0; k < 3; ++k) d.gravity[k] = f[3 + k];
            VtUIntArray const words = r.words->Get();  // (made now, and gone once the card has them)
            d.words = words.cdata();
            d.word_count = words.size();
            std::memcpy(d.lists, r.lists.cdata(), sizeof(d.lists));
            held = {r.number, r.key, 0};
            for (auto &[s, m] : drawn) s->rig = 0;  // (the engine lets go of who wore the last one)
            unlaid(path);
            if (!rt_set_rig(_rt, r.number, &d)) {
                refuse("the card has no room for its rig");
                continue;
            }
        }
        bool worn = true;
        for (auto &[s, m] : drawn) {
            if (s->rig == r.key) continue;
            worn = worn && rt_set_mesh_rig(_rt, s->id, r.number, m->geomVersion, m->vertexPoint.data(),
                                           uint32_t(m->vertexPoint.size()), m->normalsFlipped ? 1 : 0);
            s->rig = r.key;
        }
        if (!worn) {
            refuse("not its vertices");
            continue;
        }
        if (held.version == r.version) continue;
        std::vector<RtRigStep> steps(r.steps.size() / 2);
        size_t capsule = 0;
        for (size_t s = 0; s < steps.size(); ++s) {
            uint32_t const count = r.steps.cdata()[s * 2 + 1];
            steps[s] = {r.steps.cdata()[s * 2], count, r.palette.cdata() + s * n[2] * 16, r.shapes.cdata() + s * n[3],
                        r.capsules.cdata() + capsule * 8};
            capsule += count;
        }
        if (!rt_set_rig_pose(_rt, r.number, steps.data(), uint32_t(steps.size()), r.baseKey,
                             r.base.empty() ? nullptr : r.base.cdata()->data(),
                             r.baseNormals.empty() ? nullptr : r.baseNormals.cdata()->data(), r.box)) {
            refuse("not its pose");
            continue;
        }
        held.version = r.version;
    }
    // rigs of prims that went are ended by the core; a mesh that went took its own off (rt_remove_mesh)
}

// Meshes whose points are being dragged: the picked points and what is round them once, then a matrix a move. After the
// meshes: the document's own points, when the drag is let go, reach the engine while it still holds the drag, and it
// writes only what lies elsewhere (rt_move_mesh_verts).
void HdRostrumRTRenderPass::_SyncGrabs(RtScene &scene)
{
    auto drop = [&](SdfPath const &path) {
        _grabSync.erase(path);
        EachRigMesh(scene, path, [&](SdfPath const &p, RtMeshData &) {
            auto const at = _meshSync.find(p);
            if (at == _meshSync.end() || !at->second.grab) return;
            rt_set_mesh_grab(_rt, at->second.id, nullptr, nullptr, 0, 0);
            at->second.grab = 0;
        });
    };
    std::vector<SdfPath> over;
    for (auto const &[path, version] : _grabSync)
        if (!scene.grabs.count(path)) over.push_back(path);
    for (SdfPath const &path : over) drop(path);
    for (auto &[path, r] : scene.grabs) {
        if (r.refused) continue;
        uint32_t const *const n = r.sizes.cdata();
        char const *why = nullptr;
        bool sent = false, waits = false;
        EachRigMesh(scene, path, [&](SdfPath const &p, RtMeshData &m) {
            auto const at = _meshSync.find(p);
            if (why || at == _meshSync.end() || !_Drawn(m) || m.VertexCount() == 0) return;
            if (m.gone && m.vertexPoint.empty()) {
                waits = true;  // its points come with its next Sync (_Sync)
                return;
            }
            MeshSync &s = at->second;
            if (!s.rows || !s.rows->plain || s.rows->vertexCount != m.VertexCount()) why = "displaced or diced";
            else if (m.pointCount != n[0] || m.vertexPoint.size() != m.VertexCount() || !m.normalByPoint) why = "other corners";
            if (why || s.grab == r.key) return;
            RtGrabDesc const d{r.key, n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], 0, r.words.cdata(), r.words.size()};
            int32_t const took = rt_set_mesh_grab(_rt, s.id, &d, m.vertexPoint.data(), uint32_t(m.vertexPoint.size()), m.normalsFlipped ? 1 : 0);
            if (!took) why = "the card can't hold it";
            s.grab = took ? r.key : 0;
            s.grabbed = took == 1;
            sent = true;
        });
        if (waits && !why) {
            _arraysMissing = true;
            continue;
        }
        uint32_t &version = _grabSync[path];
        if (!why && (sent || version != r.version))
            EachRigMesh(scene, path, [&](SdfPath const &p, RtMeshData &) {
                auto const at = _meshSync.find(p);
                if (why || at == _meshSync.end() || at->second.grab != r.key || !at->second.grabbed) return;
                if (!rt_set_grab_step(_rt, at->second.id, r.by.cdata(), n[7], r.box)) why = "not its move";
            });
        version = r.version;
        if (why) {
            std::fprintf(stderr, "[rostrum-rt] %s: its points are moved by the processor (%s)\n", path.GetText(), why);
            r.refused = true;
            drop(path);
        }
    }
}

// What meshes wear that goes with a drag: the corners that go once, then a number a move. After the meshes, as the drags.
void HdRostrumRTRenderPass::_SyncSlides(RtScene &scene)
{
    auto drop = [&](SdfPath const &path) {
        _slideSync.erase(path);
        EachRigMesh(scene, path, [&](SdfPath const &p, RtMeshData &) {
            auto const at = _meshSync.find(p);
            if (at == _meshSync.end() || !at->second.slide) return;
            rt_set_mesh_slide(_rt, at->second.id, 0, 0, nullptr, 0, nullptr, 0, nullptr, nullptr, 0);
            at->second.slide = 0;
        });
    };
    std::vector<SdfPath> over;
    for (auto const &[path, version] : _slideSync)
        if (!scene.slides.count(path)) over.push_back(path);
    for (SdfPath const &path : over) drop(path);
    for (auto &[path, r] : scene.slides) {
        if (r.refused) continue;
        char const *why = nullptr;
        bool sent = false, waits = false;
        std::vector<uint64_t> names;
        EachRigMesh(scene, path, [&](SdfPath const &p, RtMeshData &m) {
            auto const at = _meshSync.find(p);
            if (why || at == _meshSync.end() || !_Drawn(m) || m.VertexCount() == 0 || at->second.slide == r.key) return;
            if (m.gone && m.vertexPoint.empty()) {
                waits = true;  // its points come with its next Sync (_Sync)
                return;
            }
            MeshSync &s = at->second;
            if (!s.rows || !s.rows->plain || s.rows->vertexCount != m.VertexCount()) why = "displaced or diced";
            else if (m.pointCount != r.corners || m.vertexPoint.size() != m.VertexCount()) why = "other corners";
            if (why) return;
            if (names.empty()) names = SlideNames(r.names);
            if (!rt_set_mesh_slide(_rt, s.id, r.key, uint32_t(r.corners), r.rows.cdata(), uint32_t(r.rows.size()), names.data(), uint32_t(names.size()),
                                   r.values.cdata()->data(), m.vertexPoint.data(), uint32_t(m.vertexPoint.size()))) {
                why = "the card can't hold it";
                return;
            }
            s.slide = r.key;
            sent = true;
        });
        if (waits && !why) {
            _arraysMissing = true;
            continue;
        }
        uint32_t &version = _slideSync[path];
        if (!why && (sent || version != r.version))
            EachRigMesh(scene, path, [&](SdfPath const &p, RtMeshData &) {
                // (0: none of what slides is on this part of it)
                if (auto const at = _meshSync.find(p); at != _meshSync.end() && at->second.slide == r.key) rt_set_slide_step(_rt, at->second.id, r.along);
            });
        version = r.version;
        if (why) {
            std::fprintf(stderr, "[rostrum-rt] %s: what it wears is slid by the processor (%s)\n", path.GetText(), why);
            r.refused = true;
            drop(path);
        }
    }
}

void HdRostrumRTRenderPass::_SyncScene(RtSubdivCamera const *subCam, bool preserveDiced)
{
    _lastDicingMs = 0.0;
    RtScene &scene = _delegate->Scene();
    std::lock_guard<std::mutex> lock(scene.lock);
    // where this went, in the log's one line for it (ROSTRUM_PERF)
    using Clock = std::chrono::steady_clock;
    auto const since = [](Clock::time_point from) { return std::chrono::duration<double, std::milli>(Clock::now() - from).count(); };
    auto const syncFrom = Clock::now();
    double materialsMs = 0.0, unweldMs = 0.0, meshesMs = 0.0, curvesMs = 0.0, primvarsMs = 0.0;
    rostrum_clay::Surfaces *clays = nullptr;
    if (VtValue const *at = _delegate->SettingValue(rostrum_clay::kSetting); at && at->IsHolding<uint64_t>())
        clays = reinterpret_cast<rostrum_clay::Surfaces *>(uintptr_t(at->UncheckedGet<uint64_t>()));
    bool clayCardTold = false;
    bool const clayShares = clays && _delegate->SettingBool("rostrum:rt:clay_shares", false);
    // the path tracer would build the clay's tree again for each share: it draws once all of it is there
    bool const clayWaits = clays && _delegate->SettingBool("rostrum:rt:clay_waits", false);
    _clayPartly = false;

    // 0. A picture overwritten at the same path (texture, light texture, sky HDRI) with no USD change: its users sync
    // again and it loads afresh. Final renders always look; the live view at most once a second (a stat per file).
    if (!_midShutter) {
        auto const nowT = std::chrono::steady_clock::now();
        if (!_delegate->SettingBool("rostrum:rt:interactive", false) || nowT - _texStampCheck >= std::chrono::seconds(1)) {
            _texStampCheck = nowT;
            _CheckTextureFiles();
        }
    }

    // 0a. The viewport's studio, which lights a view with no scene dome in it: its strength (rostrum:rt:studio) and its
    // picture (rostrum:rt:studio_picture: Material's, a file; "" = one soft colour). A change of either is a change of
    // the lights, though no light of the scene changed (Solid to Material in a scene with none).
    // The scene's own lights are the view's to leave out (rostrum:rt:scene_lights): they stay synced here, and going to a look
    // without them and back asks Hydra for nothing. Solid and Wireframe read no light at all, so what the engine has of
    // them waits as it is for the look that does.
    static decltype(scene.lights) const kNoLights{};
    auto const &lights = _delegate->SettingBool("rostrum:rt:scene_lights", true) ? scene.lights : kNoLights;
    bool const lightsRead = _syncedLightVer == 0 || !_DrawsUnlit();
    float const studio = _delegate->SettingFloat("rostrum:rt:studio", 0.0f);
    std::string studioPicture;
    bool sceneDome = false;
    for (auto const &[lpath, l] : lights) {
        sceneDome = sceneDome || (l.enabled && l.type == HdPrimTypeTokens->domeLight);
    }
    if (!sceneDome && studio > 0.0f) {
        VtValue const *v = _delegate->SettingValue("rostrum:rt:studio_picture");
        if (v && v->IsHolding<std::string>()) studioPicture = v->UncheckedGet<std::string>();
    }
    std::string const studioNow = (&lights == &scene.lights ? "" : "alone|") +
                                  (sceneDome ? std::string() : std::to_string(studio) + "|" + studioPicture);
    if (lightsRead && studioNow != _syncedStudio) {
        _syncedStudio = studioNow;
        _syncedLightVer = 0;
    }

    // 0b. The sky's HDRI, when it changes and the engine's disk cache doesn't have it: decoded on a worker thread
    // while the materials below load their pictures; the light sync (4) takes it.
    std::future<RtDomeImage> domeAhead;
    if (_rt && lightsRead && _syncedLightVer != scene.lightsVersion) {
        std::string const *domeFile = nullptr;  // the light sync below uses the last enabled dome: so does this
        for (auto const &[lpath, l] : lights) {
            if (l.enabled && l.type == HdPrimTypeTokens->domeLight) domeFile = &l.domeFile;
        }
        if (!domeFile) domeFile = &studioPicture;
        if (domeFile && !domeFile->empty() && *domeFile != _syncedDomeFile) {
            RtTexFileId const f = RtTexFileIdOf(*domeFile);
            if (rt_dome_kept(_rt, DomeKeyOf(f)) == 0 &&
                !(f.ok && rt_dome_cache_probe(_rt, f.path.c_str(), f.stamp.size, f.stamp.mtime, kRtDomeDecodeVersion) != 0)) {
                domeAhead = std::async(std::launch::async, DecodeDomeFile, *domeFile);
            }
        }
    }

    // 0c. What was painted since the last frame
    _SendHeldPictures();

    // 1. Materials: only the ones that changed are lowered again (their textures looked up, their SVM program patched),
    // each in the place it has in the tables (material_table.h), and the engine uploads only the bytes that differ
    if (_syncedMatVer != scene.materialsVersion || _texReloaded) {
        // a picture file changed: any material may hold the old one (cached pictures are reused, only that one loads)
        bool all = _syncedMatVer == 0 || _texReloaded;
        _texReloaded = false;
        // the materials whose meshes must be sent again: another slot, displacement or BLAS opaque class
        std::set<SdfPath> resend;
        for (auto it = _matSlots.begin(); it != _matSlots.end();) {
            if (scene.materials.count(it->first)) {
                ++it;
                continue;
            }
            resend.insert(it->first);
            _matTable.Drop(it->second.place);
            it = _matSlots.erase(it);
        }
        auto due = [&](SdfPath const &path, RtMaterialData const &m) {
            if (all) return true;
            auto const it = _matSlots.find(path);
            return it == _matSlots.end() || it->second.version != m.version;
        };

        // Decode this sync's new pictures ahead on worker threads, in the order the loop below loads them (only
        // paths not cached yet with their current file stamp); the loop uploads each as it comes.
        std::vector<std::string> prefetchPaths;
        {
            std::set<std::string> seen;
            auto want = [&](std::string const &raw, bool srgb) {
                if (raw.empty() || raw.find("<UDIM>") != std::string::npos || raw.find("<udim>") != std::string::npos)
                    return;
                std::string p = ResolveUdimFirstTile(raw);
                if (rostrum_held::Pictures::Of().Find(p)) return;  // in memory
                auto it = _texCache.find(std::make_pair(p, srgb));
                if (it != _texCache.end() && it->second.stamp == RtStampOf(p)) return;
                // the engine's disk cache has it by file stamp (rt_add_texture_cached will hit): nothing to decode
                RtTexFileId const f = RtTexFileIdOf(p);
                if (_rt && f.ok &&
                    rt_tex_cache_probe(_rt, f.path.c_str(), f.stamp.size, f.stamp.mtime, kRtTexDecodeVersion,
                                       srgb ? RT_TEX_SRGB : 0) != 0)
                    return;
                if (seen.insert(p).second) prefetchPaths.push_back(std::move(p));
            };
            for (auto const &[path, m] : scene.materials) {
                if (!due(path, m)) continue;
                want(m.baseColorTex, true);
                want(m.roughnessTex, false);
                want(m.metallicTex, false);
                if (!m.normalTex.empty()) want(m.normalTex, false);
                else want(m.bumpTex, false);
                want(m.emissionTex, true);
                want(m.opacityTex, false);
                for (SvmTexRef const &tr : m.svmTexRefs) {
                    if (!tr.isUdim) want(tr.path, tr.srgb);
                }
            }
        }
        std::unique_ptr<RtTexPrefetch> prefetch;
        if (prefetchPaths.size() > 1) prefetch = std::make_unique<RtTexPrefetch>(std::move(prefetchPaths));
        _texPrefetch = prefetch.get();

        auto lowerDue = [&] {
            // a surface mixed of several names them by their slots: they go first
            for (bool const mixed : {false, true})
            for (auto const &[path, m] : scene.materials) {
                if ((m.layers > 0) != mixed || !due(path, m)) continue;
                MatSlot &slot = _matSlots[path];
                bool const isNew = slot.place.index == 0;
                slot.textures.clear();
                _texCollect = &slot.textures;
                _LowerMaterial(path, m, slot.lowered);
                _texCollect = nullptr;
                _matTable.Put(slot.place, slot.lowered);
                slot.version = m.version;
                uint64_t const dispHash = ComputeMatDispHash(m);
                // Same test as the mesh upload's BLAS opaque flag (below): only a flip of this class needs a re-upload
                bool const opaque = !m.LetsThrough();
                if (isNew || dispHash != slot.dispHash || opaque != slot.opaque) resend.insert(path);
                slot.dispHash = dispHash;
                slot.opaque = opaque;
            }
        };
        lowerDue();
        if (_texReloaded && !all) {
            // one of them found a picture overwritten since it was loaded: whoever else shows it takes the new one too
            all = true;
            lowerDue();
        }
        _texReloaded = false;
        if (_matTable.Sparse()) {
            _matTable.Unpack();
            for (auto &[path, slot] : _matSlots) rostrum_mat::Table::Unplace(slot.place);
            for (auto &[path, slot] : _matSlots) _matTable.Put(slot.place, slot.lowered);
        }
        _anyVolumeMaterial = false;
        for (auto const &[path, m] : scene.materials) {
            if (m.hasVolume && (m.volDensity > 0.0f || m.volEmissionStrength > 0.0f)) _anyVolumeMaterial = true;
        }
        rt_set_materials(_rt, _matTable.materials.data(), uint32_t(_matTable.materials.size()));
        rt_set_svm_program(_rt, _matTable.nodes.data(), uint32_t(_matTable.nodes.size()), _matTable.data.data(),
                           uint32_t(_matTable.data.size() / 4));
        // textures no material uses any more (an edited picture's old copy, a removed material's) leave the GPU
        _matTexIds.clear();
        for (auto const &[path, slot] : _matSlots) _matTexIds.insert(slot.textures.begin(), slot.textures.end());
        _ReleaseUnusedTextures();
        _texPrefetch = nullptr;
        prefetch.reset();  // joins the decoders (any picture the loop didn't ask for is dropped)
        _syncedMatVer = scene.materialsVersion;
        if (!_anyVolumeMaterial) _volMeshBounds.clear();
        // A parameter edit (a colour, animated water waves) sends no mesh: no BLAS / TLAS work at all.
        if (!resend.empty()) {
            for (auto const &[mpath, md] : scene.meshes) {
                if (!resend.count(md.material)) continue;
                auto const held = _meshSync.find(mpath);
                if (held == _meshSync.end()) continue;
                held->second.look = true;
            }
        }
    }

    materialsMs = since(syncFrom);

    // 2. Meshes (incremental sync: full upload on geometry/material change, fast TLAS refit on transform-only change!)
    float const shutterOpen = _delegate->SettingFloat("rostrum:rt:shutter_open", 0.0f);
    float const shutterClose = _delegate->SettingFloat("rostrum:rt:shutter_close", 0.0f);
    float const fps = _delegate->SettingFloat("rostrum:rt:frames_per_second", 24.0f);
    bool const syncedEach = _delegate->SettingFloat("rostrum:rt:slice_t", -1.0f) >= 0.0f;
    bool const shutterChanged = shutterOpen != _syncedShutterOpen || shutterClose != _syncedShutterClose || fps != _syncedFps ||
                                syncedEach != _syncedEach;
    _syncedShutterOpen = shutterOpen;
    _syncedShutterClose = shutterClose;
    _syncedFps = fps;
    _syncedEach = syncedEach;

    // T-21: the pass's guide tag changed since the last sync: every guide mesh syncs again (uploaded or removed)
    bool const guidesFlipped = _guidesSynced != _showGuides;
    _guidesSynced = _showGuides;
    auto const meshesFrom = Clock::now();
    // a mesh the engine bends has a vertex for each of its points, before it is sent
    for (auto const &[path, rig] : scene.rigs)
        if (rig.Active()) EachRigMesh(scene, path, [](SdfPath const &, RtMeshData &m) { RtUnweldPoints(m); });
    unweldMs = since(meshesFrom);
    // Both maps are in path order: `held` steps along with the scene's meshes. Equal paths compare by pointer; only a
    // mesh that came or went is told by its text.
    _arraysMissing = false;
    bool const anyIslands = std::any_of(scene.materials.begin(), scene.materials.end(), [](auto const &of) { return of.second.readsIslands; });
    std::vector<std::pair<RtMeshData const *, uint64_t>> sent;  // those told to the engine now, in their own colours
    auto held = _meshSync.begin();
    auto dropHeld = [&] {
        rt_remove_mesh(_rt, held->second.id);
        held = _meshSync.erase(held);
    };
    for (auto &[path, m] : scene.meshes) {
        while (held != _meshSync.end() && held->first != path && held->first < path) dropHeld();
        if (held == _meshSync.end() || held->first != path) {
            held = _meshSync.emplace_hint(held, path, MeshSync{});
            held->second.id = _nextMeshId++;
        }
        MeshSync &sync = held->second;
        ++held;
        uint64_t const idRef = sync.id;
        if (guidesFlipped && m.isGuide) sync.geom.reset();
        if (shutterChanged && (!m.vertexVelocities.empty() || !m.pointsT0.empty())) sync.geom.reset();
        bool const drawn = _Drawn(m);
        // its material reads its islands' numbers
        bool const islands = anyIslands && drawn && !m.IsCurves() && [&] {
            auto const at = scene.materials.find(m.material);
            return at != scene.materials.end() && at->second.readsIslands;
        }();
        if (islands && !sync.islands) sync.geom.reset();

        // M5-B §3 camera-adaptive Catmull-Clark (Cycles' adaptive subdivision: final renders dice for the render
        // camera, the live viewport keeps the plain triangulation). RtDiceMeshForCamera is cached on the mesh and
        // re-dices only when the camera or the geometry changed; a new dicing (version) re-uploads the mesh.
        bool diced = false;
        if (subCam && drawn && !m.subdivCage.Empty()) {
            auto td0 = std::chrono::steady_clock::now();
            diced = RtDiceMeshForCamera(m, *subCam);
            _lastDicingMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        } else if (subCam && drawn && m.goneCage) {
            _arraysMissing = true;  // (read again by the next _Sync; the plain triangulation the engine has is drawn till then)
        } else if (preserveDiced && !subCam && drawn && !m.subdivCage.Empty() && m.subdivDiced.Valid() &&
                   m.subdivDiced.geomVersion == m.geomVersion) {
            diced = true;
        }
        uint32_t const dicedVersion = diced ? m.subdivDiced.version : 0u;
        bool const dicedSynced = sync.diced == dicedVersion;
        // (bent by the engine: points Hydra moved since it was sent wait until its rig goes, then the moves below take them)
        bool const moves = !diced && m.moves.base != 0 && sync.geom == m.moves.base && sync.rows && sync.rows->plain;
        bool const posed = moves && RigOf(scene, path);
        bool const geomSynced = (sync.geom == m.geomVersion || posed) && dicedSynced;
        bool const xformSynced = sync.xform == m.xformVersion;
        bool const holdsStrands = m.IsCurves() && sync.strands == m.strands.version;
        // what the engine has is not held here as well (a guide goes and comes without a Sync, so it is)
        auto letGo = [&] {
            if (!m.isGuide) m.packedStrands.reset();
        };
        // the same of a mesh's triangles, once they are sent as they are: but for those moved over the shutter, which are read
        // here again, and those of a render that dices, till it is over
        auto maySpare = [&] {
            return !(m.gone || m.isGuide || m.clay || m.vertices.empty() || (subCam && !m.subdivCage.Empty()) ||
                     !m.vertexVelocities.empty() || !m.pointsT0.empty());
        };
        auto letGoTriangles = [&](RtGivenMesh *to = nullptr) {
            if (maySpare() && sync.rows && sync.rows->plain && sync.geom == m.geomVersion)
                RtLetGoTriangles(m, m.keep || RigOf(scene, path), to);
        };
        if (geomSynced && xformSynced && !sync.look && !(sync.clay && !sync.clay->Whole())) {
            letGoTriangles();
            continue;
        }
        if (!scene.solid.empty()) sent.emplace_back(&m, idRef);
        if (auto meta = _objMeta.find(uint32_t(idRef)); meta != _objMeta.end() && meta->second.places != m.places) {
            meta->second.places = m.places;
            ++_objMetaVersion;
        }

        if (!drawn || (!m.IsCurves() && !m.HasTriangles())) {
            rt_remove_mesh(_rt, idRef);
            sync.rows.reset();
            sync.clay.reset();
            sync.strands = 0;
            sync.look = false;
            letGo();  // (shown again, it is synced whole)
            sync.geom = m.geomVersion;
            sync.xform = m.xformVersion;
            sync.diced = dicedVersion;
            continue;
        }
        // The base surface uploaded (or displaced): the camera dicing when there is one, else the triangulation
        RtSubdivDiced const &dc = m.subdivDiced;
        std::vector<RtGpuVertex> const &baseVerts = diced ? dc.vertices : m.vertices;
        std::vector<uint32_t> const &baseIndices = diced ? dc.indices : m.indices;
        std::vector<uint32_t> const &baseFaces = diced ? dc.faceOfTri : m.faceOfTri;
        static std::vector<float> const kNoMask;
        std::vector<float> const &baseMask = diced ? kNoMask : m.maskShade;  // dicing never carries a clay mask

        // The lights it is linked to and the colours its copies are given (nothing is done of those the engine has)
        auto tellLinks = [&] {
            rt_set_mesh_links(_rt, idRef, m.lightMask, m.shadowLightMask);
            rt_set_mesh_tints(_rt, idRef, m.tints.data(), uint32_t(m.tints.size()));
        };

        // What Attribute nodes read (ocean foam, point/face/curve attributes, islands' numbers): `carried` = those of the
        // vertices and triangles sent; the mesh's own that are one value, or lie along its strands, with them
        auto sendPrimvars = [&](std::vector<CarriedValues> const &carried) {
            auto const from = Clock::now();
            std::vector<RtMeshPrimvarDesc> descs;
            std::vector<float> dataF4;
            auto const add = [&](uint64_t h, uint32_t domain, uint32_t components, void const *f4, size_t count) {
                if (count == 0) return;
                RtMeshPrimvarDesc pd{};
                pd.hash_lo = uint32_t(h);
                pd.hash_hi = uint32_t(h >> 32);
                pd.domain = domain;
                pd.components = components;
                pd.data_offset = uint32_t(dataF4.size() / 4);
                pd.data_count = uint32_t(count);
                auto const *values = static_cast<float const *>(f4);
                dataF4.insert(dataF4.end(), values, values + count * 4);
                descs.push_back(pd);
            };
            size_t floats = 0;
            for (CarriedValues const &c : carried) floats += c.each.size() * 4;
            for (auto const &cp : m.customPrimvars) floats += cp.domain == RT_PRIMVAR_VERTEX || cp.domain == RT_PRIMVAR_TRIANGLE ? 0 : cp.dataF4.size();
            dataF4.reserve(floats);
            for (CarriedValues const &c : carried) add(c.hash, c.face ? RT_PRIMVAR_TRIANGLE : RT_PRIMVAR_VERTEX, c.components, c.each.data(), c.each.size());
            for (auto const &cp : m.customPrimvars)
                if (cp.domain != RT_PRIMVAR_VERTEX && cp.domain != RT_PRIMVAR_TRIANGLE)
                    add(PrimvarHash(cp.name), cp.domain, cp.components, cp.dataF4.data(), cp.dataF4.size() / 4);
            rt_set_mesh_primvars(_rt, idRef, descs.empty() ? nullptr : descs.data(), uint32_t(descs.size()),
                                 descs.empty() ? nullptr : dataF4.data(), uint32_t(dataF4.size() / 4));
            primvarsMs += since(from);
        };

        std::vector<GfMatrix4d> mats = m.Matrices();
        std::vector<float> xfCols;
        xfCols.reserve(mats.size() * 16);
        for (GfMatrix4d const &xf : mats) {
            // USD row-vector matrix in memory == OpenGL/glam column-vector matrix in column-major order!
            GfMatrix4f f(xf);
            float const *arr = f.GetArray();
            xfCols.insert(xfCols.end(), arr, arr + 16);
        }

        // Only points moved since what the engine holds (a stroke's rows, an animated mesh's next frame, an edit let go): they
        // are written where the mesh lies (rt_move_mesh_verts), with no scene upload and no BLAS rebuild.
        if (!geomSynced && dicedSynced && moves && !sync.look && sync.rows->vertexCount == m.VertexCount()) {
            bool taken = true;
            for (auto const &s : m.moves.steps)
                taken = taken && rt_move_mesh_verts(_rt, idRef, s.at.empty() ? nullptr : s.at.data(), s.words.data(),
                                                    uint32_t(s.words.size() / (s.uvs ? 6 : 4)), s.uvs ? 1 : 0) == 1;
            // a DirtyExtent-only Sync between steps moved xformVersion: the transforms go too (TLAS refit)
            if (taken && !xformSynced) {
                taken = rt_set_mesh_transforms(_rt, idRef, xfCols.data(), uint32_t(mats.size())) != 0;  // (0: other copies)
                if (taken) {
                    tellLinks();
                    sync.xform = m.xformVersion;
                }
            }
            if (taken) {
                if (!m.moves.steps.empty()) sync.grab = 0;  // (they ended a drag of its points: another move begins it again)
                m.moves.Clear();
                sync.geom = m.geomVersion;
                letGoTriangles();
                continue;
            }
        }

        // Fast path: transform-only update -> TLAS refit without rebuilding BLAS (a clay there in part has its next share below)
        bool const turned = sync.rows && ((sync.rows->worldMove && *sync.rows->worldMove != m.xform.ExtractRotationMatrix()) ||
                                          (sync.rows->worldHeights && !mats.empty() && *sync.rows->worldHeights != mats.front()));
        if (geomSynced && !turned && !sync.look && !(sync.clay && !sync.clay->Whole()) &&
            rt_set_mesh_transforms(_rt, idRef, xfCols.data(), uint32_t(mats.size()))) {
            tellLinks();
            sync.xform = m.xformVersion;
            letGoTriangles();
            continue;
        }

        // Strands that only moved since what the engine holds (scene.h strandsBase): the strands alone, their primvars
        // (as many bytes again) and all else stay
        auto sendStrands = [&] {
            auto const from = Clock::now();
            bool const taken = m.packedStrands && rt_set_mesh_curves(_rt, idRef, m.packedStrands.get()) != 0;
            curvesMs += since(from);
            if (!taken) return false;
            sync.strands = m.strands.version;
            sync.ride = 0;
            letGo();
            return true;
        };
        if (xformSynced && !sync.look && m.IsCurves() && !holdsStrands && m.strandsBase != 0 && sync.geom && *sync.geom >= m.strandsBase &&
            sendStrands()) {
            sync.geom = m.geomVersion;
            continue;
        }

        uint32_t matIdx = 0;
        if (auto mit = _matSlots.find(m.material); mit != _matSlots.end()) matIdx = mit->second.place.index;

        bool opaque = true;
        RtMaterialData const *boundMat = nullptr;
        if (auto sit = scene.materials.find(m.material); sit != scene.materials.end()) {
            boundMat = &sit->second;
            auto const &md = sit->second;
            opaque = !md.LetsThrough();
        }

        // The 8-bit ray mask (RT_RAY_*) rides in bits 16..23 (RT_MESH_RAYMASK8); a holdout tags its object id.
        int32_t opaqueMask = RT_MESH_RAYMASK8 | (opaque ? 1 : 0) | (int32_t(m.rayMask) << 16) |
                             (m.isHair ? 0x200 : 0) | (m.isShadowCatcher ? 0x400 : 0) |
                             (m.isHoldout ? RT_MESH_HOLDOUT : 0) |
                             (m.hasPrimColor ? RT_MESH_PRIM_COLOR : 0) | (holdsStrands ? RT_MESH_KEEP_CURVES : 0);

        // Render-time displacement (below). A clay's comes when the stroke or the drag is let go: made anew, it is no patch.
        std::unique_lock<std::mutex> clayLock;
        if (m.clay) clayLock = std::unique_lock<std::mutex>(m.clay->m);
        bool const displaces = boundMat && boundMat->Displaces() && !m.isHair && !(m.clay && (m.clay->live || m.clay->carry.key));
        bool const byVector = displaces && boundMat->displacementMove != RtMaterialData::Move::AlongNormal;

        // Another material slot or class of a surface that is drawn as it is: what it has stays, and that alone goes
        if (sync.look && geomSynced && !displaces && !m.clay && sync.rows &&
            (sync.rows->plain || (diced && !sync.rows->displaced) || (m.IsCurves() && holdsStrands)) &&
            rt_set_mesh_look(_rt, idRef, matIdx, uint32_t(idRef), m.displayColor[0], m.displayColor[1], m.displayColor[2],
                             opaqueMask, xfCols.data(), uint32_t(mats.size()))) {
            tellLinks();
            ObjMeta &meta = _objMeta[uint32_t(idRef)];  // (its places are told above)
            meta.materialPath = m.material;
            meta.hydraPrimId = m.hydraPrimId;
            sync.xform = m.xformVersion;
            sync.look = false;
            letGo();
            letGoTriangles();
            continue;
        }
        // It must be sent whole, and its arrays are gone: they are read again (_Sync), what the engine has is drawn till then
        if (m.gone) {
            sync.Resend();
            _arraysMissing = true;
            continue;
        }

        if (!diced) RtSettleTangents(m);

        // (nor is a dicing kept once it is sent: with no camera to dice for again, what the engine has stays drawn)
        if (diced && m.subdivDiced.gone) {
            if (!subCam) continue;
            if (!RtDiceMeshForCamera(m, *subCam, true)) {
                sync.Resend();
                continue;
            }
        }

        // A clay (clay_pool.h): when only its surface changed since it was sent, the runs that did.
        std::optional<ClaySync> clayNow;
        if (m.clay) {
            if (clays && !clayCardTold) {  // what a stroke begun next has to go by
                uint64_t room = 0, most = 0;
                uint32_t groups = 0;
                bool const there = rt_clay_card(_rt, &room, &most, &groups) == 1;
                clays->card.free = room, clays->card.most = most, clays->card.groups = groups, clays->card.read = &rt_clay_read;
                clays->card.kernels = &rt_clay_kernels, clays->card.there = there;
                clays->card.run_now = &rt_clay_run_now, clays->card.lose = &rt_clay_lose, clays->card.rest = &rt_clay_rest, clays->card.engine = _rt;
                _clays = clays;
                clayCardTold = true;
            }
            clayNow = ClaySync{m.clay->id, m.clay->version, !m.clay->shade.empty(), matIdx, opaqueMask, m.displayColor};
            if (sync.clay) clayNow->carry = sync.clay->carry, clayNow->cardCarries = sync.clay->cardCarries;
            for (auto const &cp : m.customPrimvars) {
                std::string_view const bytes(reinterpret_cast<char const *>(cp.dataF4.data()), cp.dataF4.size() * sizeof(float));
                clayNow->primvars = clayNow->primvars * 31 + std::hash<std::string_view>{}(cp.name) * 7 + std::hash<std::string_view>{}(bytes);
            }
            if (clayWaits && !displaces && !m.clay->live && !m.clay->OnCard() &&
                (sync.clay ? !sync.clay->Whole() : ClayBytes(*m.clay) > kClayShare)) {
                _clayPartly = true;
                continue;
            }
            // (another material, class or colour of it goes by itself, as a mesh's above)
            bool const looksIt = !displaces && sync.geom && sync.clay && sync.clay->SameShape(*clayNow) &&
                                 ((!sync.look && sync.clay->SameLook(*clayNow)) ||
                                  rt_set_mesh_look(_rt, idRef, matIdx, uint32_t(idRef), m.displayColor[0], m.displayColor[1], m.displayColor[2],
                                                   opaqueMask, xfCols.data(), uint32_t(mats.size())));
            if (looksIt && PatchClay(_rt, idRef, *m.clay, *sync.clay, *clayNow, clayShares) &&
                rt_set_mesh_transforms(_rt, idRef, xfCols.data(), uint32_t(mats.size()))) {
                tellLinks();
                ObjMeta &meta = _objMeta[uint32_t(idRef)];  // (its places are told above)
                meta.materialPath = m.material;
                meta.hydraPrimId = m.hydraPrimId;
                sync.geom = m.geomVersion;
                sync.xform = m.xformVersion;
                sync.clay = clayNow;
                sync.look = false;
                if (!clayNow->Whole()) clays->more = _clayPartly = true;
                if (islands && !m.clay->live && !m.clay->carry.key && sync.islandsOf != m.clay->version) {
                    sendPrimvars(CarriedOf(m, {}, false, IslandOfClay(*m.clay)));
                    sync.islandsOf = m.clay->version;
                }
                RunClay(_rt, idRef, *m.clay);
                CarryClay(_rt, idRef, *m.clay, *sync.clay);
                continue;
            }
        }

        // Render-time crack-free adaptive micro-displacement (cycles_displacement method="true" or "both")
        std::vector<RtGpuVertex> dispVerts;
        std::vector<GfVec2f> dispUv1;
        std::vector<uint32_t> dispIndices;
        std::vector<float> dispMask;
        std::vector<uint32_t> dispFaces;
        bool useDisplaced = false;
        std::vector<CarriedValues> carried;
        {
            bool const inGraph = displaces && ReadsAttribute(boundMat->displacementGraph, PrimvarHash(kIslandPrimvar));
            std::vector<float> const island = !islands && !inGraph ? std::vector<float>() : m.clay ? IslandOfClay(*m.clay) : IslandOfTris(m, baseFaces);
            if (!island.empty() || !m.customPrimvars.empty()) carried = CarriedOf(m, baseFaces, diced, island);
        }
        if (displaces) {
            UdimHeights heights;
            if (!boundMat->displacementTex.empty()) heights = _heights.TilesOf(boundMat->displacementTex, byVector, boundMat->displacementSrgb);
            bool const hImg = !heights.tiles.empty();
            std::unique_ptr<GraphHeights> graph;
            if (auto const &g = boundMat->displacementGraph; !g.nodes.empty()) {
                graph = std::make_unique<GraphHeights>(g, m, mats.empty() ? m.xform : mats.front(), uint32_t(idRef), matIdx);
                for (SvmTexRef const &p : g.pictures) graph->pictures.emplace(size_t(p.nodeIdx), _heights.TilesOf(p.path, true, p.srgb));
            }
            if (hImg || graph || (byVector && boundMat->displacementTex.empty())) {
                // Luna rank 15: a camera dicing displaces on the GPU (watertight by its geometric points); the CPU
                // path when there is no dicing, no GPU dicer, a UDIM height set or a vector (the GPU samples one height), or the
                // GPU call fails
                bool gpuDisplaced = false;
                bool const udim = boundMat->displacementTex.find("<UDIM>") != std::string::npos ||
                                  boundMat->displacementTex.find("<udim>") != std::string::npos;
                if (diced && subCam && subCam->gpu && !udim && !byVector) {
                    // the height picture's cache entry (HeightPictures, keyed by its path) names it for the engine
                    auto const *tile = hImg ? &heights.tiles.front() : nullptr;
                    uint64_t const imgKey = tile ? (uint64_t(std::hash<std::string>{}(boundMat->displacementTex)) | 1u) : 0u;
                    gpuDisplaced = DisplaceDicedOnGpu(subCam->gpu, dc, *boundMat, graph.get(), carried, tile ? tile->w : 0,
                                                      tile ? tile->h : 0, tile ? tile->pix : nullptr, imgKey,
                                                      dispVerts, dispIndices, dispFaces);
                }
                if (m.clay) {
                    DisplaceClay(*m.clay, *boundMat, hImg ? &heights : nullptr, graph.get(), m.xform, dispVerts, dispIndices, dispMask, carried);
                } else if (!gpuDisplaced) {
                    DisplaceMeshCrackFree(
                        baseVerts, m.uv1, baseIndices, baseMask, baseFaces, diced, *boundMat,
                        hImg ? &heights : nullptr, graph.get(), m.xform,
                        dispVerts, dispUv1, dispIndices, dispMask, dispFaces, carried
                    );
                }
                useDisplaced = !dispVerts.empty();
            }
        }

        auto const &uploadVerts = useDisplaced ? dispVerts : baseVerts;
        auto const &uploadIndices = useDisplaced ? dispIndices : baseIndices;
        auto const &uploadMask = useDisplaced ? dispMask : baseMask;
        auto const &uploadFaces = useDisplaced ? dispFaces : baseFaces;

        ObjMeta &meta = _objMeta[uint32_t(idRef)];
        if (meta.meshPath != path || meta.places != m.places) ++_objMetaVersion;
        meta = {path, m.material, m.hydraPrimId, m.places};
        bool const pool = m.clay && !useDisplaced;  // the clay's own arrays, as they lie
        auto const &sendIndices = pool ? m.clay->indices : uploadIndices;
        auto const &sendMask = pool ? m.clay->shade : uploadMask;
        auto const &sendVerts = pool ? m.clay->vertices : uploadVerts;
        // a big clay the view didn't have: its place now, what is in it with the pictures after (PatchClay)
        bool const inShares = pool && clayShares && !sync.clay && !m.clay->live && !m.clay->OnCard() &&
                              ClayBytes(*m.clay) > kClayShare;
        float const box[6] = {inShares ? m.clay->lo[0] : 0, inShares ? m.clay->lo[1] : 0, inShares ? m.clay->lo[2] : 0,
                              inShares ? m.clay->hi[0] : 0, inShares ? m.clay->hi[1] : 0, inShares ? m.clay->hi[2] : 0};
        bool const blank = inShares && rt_set_mesh_blank(_rt, idRef, uint32_t(m.clay->vertices.size()), uint32_t(m.clay->indices.size()), box,
                                                         matIdx, uint32_t(idRef), m.displayColor.data(), opaqueMask, xfCols.data(),
                                                         uint32_t(mats.size()));
        if (clayNow) clayNow->vSent = clayNow->iSent = blank ? 0 : ClaySync::kAll;
        if (blank) clays->more = _clayPartly = true;
        // those nobody here reads after it are given, not copied: they move into `given` at the end, where the engine has them
        bool const plain = !diced && !useDisplaced && !m.isHair && !m.IsCurves() && !m.clay;
        std::shared_ptr<RtGivenMesh> const given = plain && maySpare() ? std::make_shared<RtGivenMesh>() : nullptr;
        bool const taken = blank || rt_set_mesh(
            _rt,
            idRef,
            sendVerts.data(),
            uint32_t(sendVerts.size()),
            sendIndices.data(),
            uint32_t(sendIndices.size()),
            matIdx,
            uint32_t(idRef),
            m.displayColor[0],
            m.displayColor[1],
            m.displayColor[2],
            opaqueMask,
            xfCols.data(),
            uint32_t(mats.size()),
            given ? new std::shared_ptr<RtGivenMesh>(given) : nullptr,
            [](void *of) { delete static_cast<std::shared_ptr<RtGivenMesh> *>(of); }
        ) != 0;
        // LUNA-NEXT rank 6: deformation blur (rt_set_mesh clears it)
        SyncMeshDeform(_rt, idRef, m, uploadVerts.size(), !diced && !useDisplaced && !m.isHair,
                       shutterOpen, shutterClose, fps, syncedEach);
        // M3 light / shadow linking (rt_set_mesh starts every mesh unlinked, its copies without colours)
        if (m.lightMask || m.shadowLightMask || !m.tints.empty()) tellLinks();
        // The secondary UV set (rt_set_mesh starts every mesh without one: meshes that author none cost nothing).
        if (auto const &uv1 = useDisplaced ? dispUv1 : m.uv1; !diced && !uv1.empty() && uv1.size() == uploadVerts.size())
            rt_set_mesh_uv1(_rt, idRef, uv1.front().data(), uint32_t(uv1.size()));
        // LUNA-NEXT rank 5: the strands as analytic segments (rt_set_mesh starts every mesh without them): all a
        // curves mesh is, for the path tracer and the raster view alike. Those it has stay, in their pose.
        bool strandsThere = true;
        if (holdsStrands && taken) {
            letGo();
        } else if (m.IsCurves()) {
            sync.strands = 0;
            strandsThere = sendStrands();
        }
        if (!m.customPrimvars.empty() || islands) sendPrimvars(carried);
        sync.islandsOf = islands && m.clay ? m.clay->version : 0;
        // Clay mask for Luna Raster's solid view (rt_set_mesh starts every mesh unmasked).
        if (!sendMask.empty() && sendMask.size() == sendVerts.size()) {
            rt_set_mesh_mask_shade(_rt, idRef, sendMask.data(), uint32_t(sendMask.size()));
        }
        // Each triangle's Hydra face (mesh.cpp faceOfTri): picks and the elementId output report faces, as Storm.
        if (!uploadFaces.empty() && uploadFaces.size() * 3 == uploadIndices.size()) {
            rt_set_mesh_face_map(_rt, idRef, uploadFaces.data(), uint32_t(uploadFaces.size()));
        }
        sync.geom = m.geomVersion;
        sync.islands = islands;
        sync.xform = m.xformVersion;
        sync.diced = dicedVersion;
        sync.rig = 0;
        sync.grab = 0;
        sync.slide = 0;
        sync.look = false;
        if (!strandsThere) {
            sync.Resend();
            _arraysMissing = true;
        }
        // what the engine now holds, for the sculpt fast path above (plain = m.vertices one-to-one)
        MeshRowsSync &rs = sync.rows.emplace();
        m.moves.Clear();
        rs.vertexCount = uploadVerts.size();
        rs.plain = plain;
        rs.displaced = useDisplaced;
        if (useDisplaced && boundMat->displacementMove == RtMaterialData::Move::World) rs.worldMove = m.xform.ExtractRotationMatrix();
        if (useDisplaced && !mats.empty() && ReadsWorld(boundMat->displacementGraph)) rs.worldHeights = mats.front();
        sync.clay = pool ? clayNow : std::nullopt;
        if (taken || given) letGoTriangles(given.get());  // (given ones go in any case: they are the engine's)
        if (taken && diced) m.subdivDiced.LetGo();
        if (pool && taken) {
            RunClay(_rt, idRef, *m.clay);
            CarryClay(_rt, idRef, *m.clay, *sync.clay);
        }
    }
    while (held != _meshSync.end()) dropHeld();  // after the scene's last
    // Solid's colours over the meshes' own, or those again
    if (_syncedSolid != scene.solidVersion) {
        _syncedSolid = scene.solidVersion;
        sent.clear();
        auto at = _meshSync.begin();  // (the two have the same paths, in the same order)
        for (auto const &[path, m] : scene.meshes) sent.emplace_back(&m, (at++)->second.id);
    }
    if (!sent.empty()) {
        std::vector<uint64_t> ids;
        std::vector<GfVec4f> colours;  // (w: Solid's own)
        ids.reserve(sent.size()), colours.reserve(sent.size());
        for (auto const &[m, id] : sent) {
            auto const at = scene.solid.find(m->origin);
            bool const solid = at != scene.solid.end();
            GfVec3f const &c = solid ? at->second : m->displayColor;
            ids.push_back(id);
            colours.emplace_back(c[0], c[1], c[2], solid ? 1.0f : 0.0f);
        }
        rt_set_mesh_colors(_rt, ids.data(), colours.data()->data(), uint32_t(ids.size()));
    }
    meshesMs = since(meshesFrom);

    auto const rigsFrom = Clock::now();
    _SyncRigs(scene);
    double const ownRigsMs = since(rigsFrom);
    _SyncGrabs(scene);
    _SyncSlides(scene);
    double const ridesFrom = since(rigsFrom);

    // the strands the engine lays on their skin itself: the pose alone (rt_set_mesh_ride)
    for (auto it = scene.rides.begin(); it != scene.rides.end();) {
        RtRide const &r = it->second;
        auto const at = _meshSync.find(it->first);
        auto const mesh = scene.meshes.find(it->first);
        bool const there = at != _meshSync.end() && mesh != scene.meshes.end() && mesh->second.IsCurves() && _Drawn(mesh->second);
        if (!r.Lays()) {
            if (there && at->second.ride != 0) {
                rt_set_mesh_ride(_rt, at->second.id, 0, nullptr, nullptr, 0, nullptr, nullptr, 0, nullptr);
                at->second.ride = 0;
            }
            it = scene.rides.erase(it);
            continue;
        }
        if (there && at->second.ride != r.version && !r.surface.IsEmpty()) {
            // (a rig the engine refused, just now or before: the core lays the hair on the stage's points then)
            auto const rig = scene.rigs.find(r.surface);
            if (rig != scene.rigs.end() && rig->second.Active() && _rigSync.count(r.surface)) {
                auto const ride = [&](VtUIntArray const &skin) {
                    return rt_set_mesh_ride_on(_rt, at->second.id, r.key, r.of.cdata(), r.by.cdata(), uint32_t(r.of.size() / 3),
                                               r.rest.cdata()->data(), uint32_t(r.rest.size()), rig->second.number, r.skinKey,
                                               skin.empty() ? nullptr : skin.cdata(), uint32_t(skin.size()), r.box);
                };
                // the skin's table is made for the first coat on it alone
                int32_t took = ride({});
                if (took == 2) took = ride(r.skin->Get());
                if (took != 1)
                    std::fprintf(stderr, "[rostrum-rt] %s: its strands are drawn at rest, they don't fit %s\n", it->first.GetText(),
                                 r.surface.GetText());
                at->second.ride = r.version;
            }
        } else if (there && at->second.ride != r.version) {
            if (!rt_set_mesh_ride(_rt, at->second.id, r.key, r.of.cdata(), r.by.cdata(), uint32_t(r.of.size() / 3),
                                  r.rest.cdata()->data(), r.turns.cdata(), uint32_t(r.rest.size()), r.box))
                std::fprintf(stderr, "[rostrum-rt] %s: its strands are drawn at rest, their roots are not theirs\n", it->first.GetText());
            at->second.ride = r.version;
        }
        ++it;
    }

    double const rigsMs = since(rigsFrom);
    auto const lightsFrom = Clock::now();

    // 3. Lights + Dome HDRI
    if (lightsRead && _syncedLightVer != scene.lightsVersion) {
        _lightTexIds.clear();
        std::vector<RtGpuLight> gpuLights;
        std::vector<RtGpuPortal> gpuPortals;
        bool foundDome = false;
        RtLightData domeData;
        HdRenderIndex *renderIndex = GetRenderIndex();

        for (auto const &[path, l] : lights) {
            if (!l.enabled) continue;
            if (l.type == HdPrimTypeTokens->domeLight) {
                domeData = l;
                foundDome = true;
                continue;
            }

            // M3 look-dev of this light (linking, texture / gobo, IES, portal)
            RtLightLookDev const *ld = nullptr;
            if (renderIndex) {
                for (TfToken const &lt : {HdPrimTypeTokens->rectLight, HdPrimTypeTokens->diskLight,
                                          HdPrimTypeTokens->sphereLight, HdPrimTypeTokens->distantLight,
                                          TfToken("portalLight")}) {
                    if (auto *sp = dynamic_cast<HdRostrumRTLight const *>(renderIndex->GetSprim(lt, path))) {
                        ld = &sp->LookDev();
                        break;
                    }
                }
            }
            if (ld && ld->isPortal) {
                // a window opening guiding the dome's sampling, never an emitter
                GfVec3d c = ld->portalXform.ExtractTranslation();
                GfVec3d ex = ld->portalXform.TransformDir(GfVec3d(1, 0, 0)).GetNormalized();
                GfVec3d ey = ld->portalXform.TransformDir(GfVec3d(0, 1, 0)).GetNormalized();
                if (ld->portalWidth > 0.0f && ld->portalHeight > 0.0f) {
                    RtGpuPortal pg{};
                    for (int k = 0; k < 3; ++k) {
                        pg.center[k] = float(c[k]);
                        pg.ex[k] = float(ex[k]);
                        pg.ey[k] = float(ey[k]);
                    }
                    pg.width = ld->portalWidth;
                    pg.height = ld->portalHeight;
                    gpuPortals.push_back(pg);
                }
                continue;
            }

            RtGpuLight g{};
            g.tex_ies[0] = RT_TEX_NONE;
            g.tex_ies[2] = RT_TEX_NONE;
            g.ies_params[0] = 1.0f;
            // the colour temperature the light's colour already carries (spectral renders emit Planck's law)
            g.ies_params[2] = l.colorTemperature;
            GfVec3d pos = l.xform.ExtractTranslation();
            GfVec3d tx = l.xform.TransformDir(GfVec3d(1, 0, 0)).GetNormalized();
            GfVec3d ty = l.xform.TransformDir(GfVec3d(0, 1, 0)).GetNormalized();
            GfVec3d dir = l.xform.TransformDir(GfVec3d(0, 0, -1)).GetNormalized();  // UsdLux emits along -Z

            uint32_t ltype = RT_LIGHT_RECT;
            if (l.type == HdPrimTypeTokens->diskLight) ltype = RT_LIGHT_DISK;
            else if (l.type == HdPrimTypeTokens->distantLight) ltype = RT_LIGHT_DISTANT;
            else if (l.type == HdPrimTypeTokens->sphereLight) {
                ltype = (l.coneAngleDeg < 179.0f) ? RT_LIGHT_SPOT : RT_LIGHT_SPHERE;
            }

            g.pos_type[0] = float(pos[0]);
            g.pos_type[1] = float(pos[1]);
            g.pos_type[2] = float(pos[2]);
            std::memcpy(&g.pos_type[3], &ltype, sizeof(uint32_t));

            g.dir_intensity[0] = float(dir[0]);
            g.dir_intensity[1] = float(dir[1]);
            g.dir_intensity[2] = float(dir[2]);
            g.dir_intensity[3] = l.intensity;

            g.color_area[0] = l.color[0];
            g.color_area[1] = l.color[1];
            g.color_area[2] = l.color[2];
            g.color_area[3] = (ltype == RT_LIGHT_RECT) ? (l.width * l.height) : (kPi * l.radius * l.radius);

            g.tangent_width[0] = float(tx[0]);
            g.tangent_width[1] = float(tx[1]);
            g.tangent_width[2] = float(tx[2]);
            g.tangent_width[3] = (ltype == RT_LIGHT_RECT) ? l.width : l.radius;

            g.bitangent_height[0] = float(ty[0]);
            g.bitangent_height[1] = float(ty[1]);
            g.bitangent_height[2] = float(ty[2]);
            if (ltype == RT_LIGHT_SPOT) {
                // Cycles' spot blend (scene/light.cpp SpotLight::copy_to_kernel, kernel/light/spot.h): smoothstep of
                // (cos - cos_half) / ((1 - cos_half) * smooth), the fade a share of the cone's (1 - cos) span, not of
                // its angle. Before Wave 25 the inner edge was outer * (1 - softness) in angle, a fade 1 - (1 - s)^2 of
                // that span (0.36 for a 0.2 key spot, 0.84 for a 0.6 fill): 9-17 % of each beam's flux lost, the
                // stage_godrays haze, floor and chair 0.87x Cycles.
                float outerRad = std::clamp(l.coneAngleDeg, 0.5f, 179.0f) * kPi / 180.0f;
                float cosOuter = std::cos(outerRad);
                g.bitangent_height[3] = cosOuter;
                g.extra[0] = cosOuter + (1.0f - cosOuter) * std::clamp(l.coneSoftness, 0.0f, 1.0f);
            } else {
                g.bitangent_height[3] = l.height;
                g.extra[0] = 0.0f;
            }

            float spreadRad = std::clamp(l.spreadDeg, 1.0f, 90.0f) * kPi / 180.0f;
            g.extra[1] = (l.spreadDeg < 89.5f) ? std::cos(spreadRad) : 0.0f;
            uint32_t lflags = (l.normalize ? 1u : 0u) | (l.shadow ? 0u : 2u);
            auto lgIt = _lightGroupSlots.find(l.lightGroup);
            if (lgIt != _lightGroupSlots.end()) lflags |= std::min(lgIt->second + 1u, 0xFFFu) << 2u;
            g.extra[2] = float(lflags);
            g.extra[3] = l.angleDeg * kPi / 180.0f;
            // ray visibility of the light's shape (lights.slang LIGHTF_HIDE_*); a sun is always in reflections
            if (!l.seenByCamera) g.tex_ies[3] |= RT_LIGHTF_HIDE_CAMERA;
            if (ltype == RT_LIGHT_DISTANT) g.ies_params[3] = l.limb;
            else if (!l.seenInGlossy) g.tex_ies[3] |= RT_LIGHTF_HIDE_GLOSSY;

            if (ld) {
                // Light / shadow linking: 0 = global (every instance lit / every instance blocks); linked to nothing = bit
                // 63, which no instance has
                auto const linked = [](bool is, uint64_t sets) { return !is ? 0 : sets ? sets : 1ULL << 63; };
                uint64_t lm = linked(ld->lightLinked, ld->lightSetMembership);
                uint64_t sm = linked(ld->shadowLinked, ld->shadowSetMembership);
                g.link[0] = uint32_t(lm);
                g.link[1] = uint32_t(lm >> 32);
                g.link[2] = uint32_t(sm);
                g.link[3] = uint32_t(sm >> 32);
                // Textured rect / disk, or a spot's gobo
                if (!ld->textureFile.empty() && ltype != RT_LIGHT_DISTANT) {
                    bool gobo = (ltype == RT_LIGHT_SPOT || ltype == RT_LIGHT_SPHERE);
                    if (!gobo || ltype == RT_LIGHT_SPOT) {
                        uint32_t tid = _LoadLightTexture(ld->textureFile);
                        if (tid != RT_TEX_NONE) {
                            g.tex_ies[0] = tid;
                            g.tex_ies[3] |= gobo ? RT_LIGHTF_GOBO : 0u;
                        }
                    }
                }
                // IES profile (any light but a distant one)
                if (ld->ies.valid && ltype != RT_LIGHT_DISTANT) {
                    uint32_t tid = _LoadIesTexture(ld->iesFile, ld->ies);
                    if (tid != RT_TEX_NONE) {
                        g.tex_ies[2] = tid;
                        g.ies_params[1] = ld->iesAngleScale;
                        float mult = 1.0f;
                        if (ld->iesNormalize) {
                            // emit the light's own power: divide by the profile's solid-angle mean
                            double sum = 0.0, wsum = 0.0;
                            for (uint32_t r = 0; r < RtIesProfile::kRows; ++r) {
                                double sw = std::sin(double(r) * kPi / 180.0);
                                for (uint32_t c = 0; c < RtIesProfile::kCols; ++c) {
                                    sum += sw * ld->ies.grid[size_t(r) * RtIesProfile::kCols + c];
                                    wsum += sw;
                                }
                            }
                            double mean = wsum > 0.0 ? sum / wsum : 0.0;
                            mult = mean > 1e-6 ? float(1.0 / mean) : 1.0f;
                        }
                        g.ies_params[0] = mult;
                    }
                }
            }

            gpuLights.push_back(g);
        }

        rt_set_backdrop(_rt, foundDome ? _LoadLightTexture(domeData.backdropFile) : RT_TEX_NONE, domeData.backdropGain);
        rt_set_lights(_rt, gpuLights.data(), uint32_t(gpuLights.size()));
        _ReleaseUnusedTextures();  // light textures / IES grids no light uses any more
        rt_set_light_portals(_rt, gpuPortals.empty() ? nullptr : gpuPortals.data(), uint32_t(gpuPortals.size()));

        if (!foundDome && !studioPicture.empty()) {  // the studio's picture: a dome of its own, never seen itself
            domeData.domeFile = studioPicture;
            domeData.intensity = studio;
            domeData.seenByCamera = false;
            foundDome = true;
        }
        if (foundDome) {
            GfVec3d dx = domeData.xform.TransformDir(GfVec3d(1, 0, 0));
            float rotRad = float(std::atan2(dx[2], dx[0]));
            bool visible = domeData.seenByCamera && _delegate->SettingBool("domeLightCameraVisibility", true);
            if (_syncedDomeFile != domeData.domeFile) {
                // the picture the engine still holds (the view gone to Material's studio and back), else
                // the engine's disk cache (pixels + importance table by file stamp: no decode, no table
                // build), else the decode started ahead (0b), else decode here
                RtTexFileId const file = RtTexFileIdOf(domeData.domeFile);
                uint64_t const key = DomeKeyOf(file);
                bool done = key != 0 && rt_set_dome_kept(_rt, key, domeData.color[0], domeData.color[1],
                                                         domeData.color[2], domeData.intensity, rotRad,
                                                         visible ? 1 : 0) != 0;
                if (!done && file.ok) {
                    done = rt_set_dome_hdri_cached(_rt, file.path.c_str(), file.stamp.size, file.stamp.mtime,
                                                   kRtDomeDecodeVersion, domeData.color[0], domeData.color[1],
                                                   domeData.color[2], domeData.intensity, rotRad,
                                                   visible ? 1 : 0) != 0;
                    if (done) rt_keep_dome(_rt, key);
                }
                RtDomeImage img;
                if (!done) {
                    if (domeAhead.valid()) img = domeAhead.get();
                    if (img.path != domeData.domeFile) img = DecodeDomeFile(domeData.domeFile);
                }
                if (!done && img.ok) {
                    bool const sameFile = file.ok && img.before == file.stamp && RtStampOf(domeData.domeFile) == file.stamp;
                    rt_set_dome_hdri_stamped(_rt, img.w, img.h, img.pixels.data(), domeData.color[0],
                                             domeData.color[1], domeData.color[2], domeData.intensity, rotRad,
                                             visible ? 1 : 0, sameFile ? file.path.c_str() : nullptr,
                                             file.stamp.size, file.stamp.mtime, kRtDomeDecodeVersion);
                    if (sameFile) rt_keep_dome(_rt, key);
                } else if (!done) {
                    rt_set_dome_hdri(_rt, 0, 0, nullptr, domeData.color[0], domeData.color[1],
                                     domeData.color[2], domeData.intensity, rotRad, visible ? 1 : 0);
                }
                _syncedDomeFile = domeData.domeFile;
                _syncedDomeStamp = RtStampOf(domeData.domeFile);
            } else {
                rt_set_dome_hdri(_rt, 0xFFFFFFFFu, 0, nullptr, domeData.color[0], domeData.color[1],
                                 domeData.color[2], domeData.intensity, rotRad, visible ? 1 : 0);
            }
            auto const domeLg = _lightGroupSlots.find(domeData.lightGroup);
            rt_set_dome_light_group(_rt, domeLg != _lightGroupSlots.end() ? domeLg->second + 1u : 0u);
        } else {
            // Optional viewport studio fallback when no scene dome is active: one soft colour
            rt_set_dome_hdri(_rt, 0, 0, nullptr, 0.85f, 0.88f, 0.95f, studio, 0.0f, 0);
            rt_set_dome_light_group(_rt, 0u);
            _syncedDomeFile.clear();
        }
        _syncedLightVer = scene.lightsVersion;
    }
    if (double const ms = since(syncFrom); ms >= 5.0 && RtPerfOn())
        std::fprintf(stderr,
                     "perf-info 3d rt.send %.1f ms (materials %.1f, meshes %.1f of which unwelding %.1f strands %.1f primvars %.1f, "
                     "rigs %.1f of which bones and poses %.1f grabs %.1f rides %.1f, lights %.1f)\n",
                     ms, materialsMs, meshesMs, unweldMs, curvesMs, primvarsMs, rigsMs, ownRigsMs, ridesFrom - ownRigsMs,
                     rigsMs - ridesFrom, since(lightsFrom));
}

namespace {
template <class T> bool ArgOf(VtDictionary const &d, char const *key, T *out)
{
    auto it = d.find(key);
    if (it == d.end() || !it->second.IsHolding<T>()) return false;
    *out = it->second.UncheckedGet<T>();
    return true;
}
}  // namespace

// The Luna objects of the items at `paths` with what each holds: every mesh at or under one (`objects`); of a mesh several
// items share, only the instances of those named (`places`).
void HdRostrumRTRenderPass::_ObjectsUnder(SdfPathVector const &paths, std::vector<uint32_t> *objects,
                                          std::vector<RtHiddenPlace> *places) const
{
    if (paths.empty()) return;
    auto const named = [&](SdfPath const &path) {
        return std::any_of(paths.begin(), paths.end(), [&](SdfPath const &p) { return path.HasPrefix(p); });
    };
    for (auto const &[oid, meta] : _objMeta) {
        if (named(meta.meshPath)) {
            objects->push_back(oid);
            continue;
        }
        for (size_t i = 0; i < meta.places.size(); ++i)
            if (named(meta.places[i])) places->push_back({oid, uint32_t(i), uint32_t(meta.places.size())});
    }
}

bool HdRostrumRTRenderPass::Pick(VtDictionary const &args, VtDictionary *out)
{
    // core hydra.cpp Hydra::pick / Hydra::ids: {width, height: the picture; x, y, w, h: the region, px from the
    // picture's top left; view, proj: GfMatrix4d as given to SetCameraState; hide, optional SdfPathVector: the
    // items left out of the pick frame, each with what it holds}. The answer, region rows top first:
    // primId (Hydra prim id, -1 = nothing), instanceId, elementId (Hydra face), depth (GL window depth, 1 = nothing)
    // and, for a 1 x 1 region on a mesh, the triangle's world normal (`normal` false: not wanted; a mesh the processor
    // holds no copy of is read back from the card for it, twice). Any picture size: a pick-only raster frame of
    // that size is drawn when the last one isn't it (refused only while Luna's images are shared at another size).
    if (!_rt || !out) return false;
    int W = 0, H = 0, x = 0, y = 0, rw = 0, rh = 0;
    GfMatrix4d view(1.0), proj(1.0);
    if (!ArgOf(args, "width", &W) || !ArgOf(args, "height", &H) || !ArgOf(args, "x", &x) || !ArgOf(args, "y", &y) ||
        !ArgOf(args, "w", &rw) || !ArgOf(args, "h", &rh) || !ArgOf(args, "view", &view) || !ArgOf(args, "proj", &proj))
        return false;
    if (W <= 0 || H <= 0 || rw <= 0 || rh <= 0 || x < 0 || y < 0 || x + rw > W || y + rh > H) return false;
    bool wantNormal = true;
    ArgOf(args, "normal", &wantNormal);
    SdfPathVector hide;
    ArgOf(args, "hide", &hide);
    std::vector<uint32_t> hidden;
    std::vector<RtHiddenPlace> hiddenPlaces;
    _ObjectsUnder(hide, &hidden, &hiddenPlaces);
    GfMatrix4f const viewF(view), projF(proj);
    if (_rhiOut && ShareTrace())
        std::fprintf(stderr, "[rostrum-rt-share] pick while #%lld out: a click or marquee (waits on Luna's frame only)\n",
                     (long long)_rhiOut);
    if (!rt_pick_prepare_hiding(_rt, uint32_t(W), uint32_t(H), viewF.GetArray(), projF.GetArray(),
                                hidden.empty() ? nullptr : hidden.data(), uint32_t(hidden.size()),
                                hiddenPlaces.empty() ? nullptr : hiddenPlaces.data(), uint32_t(hiddenPlaces.size())))
        return false;
    size_t const n = size_t(rw) * size_t(rh);
    std::vector<uint32_t> ids(n * 4, RT_PICK_NONE);
    std::vector<float> dep(n, 1.0f);
    // Luna's rows run bottom-up: the region's top row y is Luna row H - y - rh .. its bottom
    if (!rt_pick_region(_rt, uint32_t(x), uint32_t(H - y - rh), uint32_t(rw), uint32_t(rh), ids.data(), dep.data()))
        return false;
    VtIntArray prim(n, -1), inst(n, -1), elem(n, -1);
    VtFloatArray depth(n, 1.0f);
    int *const primAt = prim.data(), *const instAt = inst.data(), *const elemAt = elem.data();  //
    float *const depthAt = depth.data();
    uint32_t last = RT_PICK_NONE;  // the last pixel's object and its prim: a marquee's picture is runs of one
    int lastPrim = -1;
    for (int r = 0; r < rh; ++r) {
        for (int c = 0; c < rw; ++c) {
            size_t const src = size_t(rh - 1 - r) * size_t(rw) + size_t(c);  // Luna row (bottom first)
            size_t const dst = size_t(r) * size_t(rw) + size_t(c);           // top row first
            uint32_t const oid = ids[src * 4];
            depthAt[dst] = dep[src];
            if (oid == RT_PICK_NONE) continue;
            if (oid != last) {
                auto it = _objMeta.find(oid & RT_PICK_ID_MASK);
                lastPrim = it == _objMeta.end() ? -1 : it->second.hydraPrimId;
                last = oid;
            }
            if (lastPrim < 0) continue;
            primAt[dst] = lastPrim;
            instAt[dst] = int(ids[src * 4 + 1]);
            elemAt[dst] = ids[src * 4 + 2] == RT_PICK_NO_ELEMENT ? -1 : int(ids[src * 4 + 2]);
        }
    }
    out->clear();
    (*out)["width"] = VtValue(rw);
    (*out)["height"] = VtValue(rh);
    (*out)["primId"] = VtValue(prim);
    (*out)["instanceId"] = VtValue(inst);
    (*out)["elementId"] = VtValue(elem);
    (*out)["depth"] = VtValue(depth);
    if (wantNormal && n == 1 && ids[0] != RT_PICK_NONE && (ids[0] & RT_PICK_TAG_HAIR) == 0) {
        float nrm[3] = {0, 0, 0};
        if (rt_pick_normal(_rt, ids[0] & RT_PICK_ID_MASK, ids[1], ids[3], nrm))
            (*out)["normal"] = VtValue(GfVec3d(nrm[0], nrm[1], nrm[2]));
    }
    return true;
}

bool HdRostrumRTRenderPass::RhiTake(int64_t serial)
{
    if (!_rt || serial <= 0 || serial != _rhiOut) {
        if (ShareTrace())
            std::fprintf(stderr, "[rostrum-rt-share] take #%lld refused (out: #%lld)\n", (long long)serial,
                         (long long)_rhiOut);
        return false;
    }
    // The view submits its copy right after this answer (on the same thread, before Luna is asked for another picture).
    // Luna has the last word: no signal out, no take
    if (!rt_notify_gl_done(_rt)) {
        if (ShareTrace())
            std::fprintf(stderr, "[rostrum-rt-share] take #%lld refused by Luna (no semReady out)\n", (long long)serial);
        _rhiOut = 0;
        return false;
    }
    _rhiOut = 0;
    _rhiTaken = serial;
    if (ShareTrace()) std::fprintf(stderr, "[rostrum-rt-share] take #%lld: the view copies it\n", (long long)serial);
    return true;
}

void HdRostrumRTRenderPass::_DropShared()
{
    if (!_rhiOut) return;
    if (ShareTrace()) std::fprintf(stderr, "[rostrum-rt-share] drop #%lld: not taken\n", (long long)_rhiOut);
    rt_drop_shared_picture(_rt);
    _rhiConsumed = _rhiOut;
    _rhiConsumedBy = "Luna's drop";
    _rhiOut = 0;
}

bool HdRostrumRTRenderPass::Rest()
{
    if (!_rt) return false;
    _DropShared();
    return rt_rest(_rt) != 0;
}

bool HdRostrumRTRenderPass::RenderedLeft()
{
    return _rt && rt_rendered_left(_rt) != 0;
}

bool HdRostrumRTRenderPass::MovingReady()
{
    return !_rt || (!_clayPartly && rt_moving_ready(_rt) != 0);
}

bool HdRostrumRTRenderPass::StreamRamMost(uint64_t bytes)
{
    if (_rt) rt_set_stream_ram(_rt, bytes);
    return _rt != nullptr;
}

bool HdRostrumRTRenderPass::SayMemory(std::string const &at)
{
    if (!_rt) return false;
    auto of = [](auto const &list) { return list.capacity() * sizeof(list[0]); };
    size_t meshes = 0, values = 0, cages = 0;
    {
        RtScene &scene = _delegate->Scene();
        std::lock_guard<std::mutex> lock(scene.lock);
        for (auto const &[path, m] : scene.meshes) {
            meshes += of(m.vertices) + of(m.indices) + of(m.uv1) + of(m.maskShade) + of(m.faceOfTri) + of(m.vertexPoint) + of(m.indexPoint) +
                      of(m.rowStart) + of(m.rowVerts) + of(m.joined);
            for (auto const &step : m.moves.steps) meshes += of(step.at) + of(step.words);
            for (auto const &cp : m.customPrimvars) values += of(cp.dataF4);
            for (auto const &v : m.subdivCage.values) cages += of(v.f4);
            for (auto const &v : m.subdivDiced.values) cages += of(v.f4);
            cages += of(m.subdivCage.points) + of(m.subdivCage.faceVertexIndices) + of(m.subdivCage.faceVaryingUv) + of(m.subdivDiced.vertices) +
                     of(m.subdivDiced.indices) + of(m.subdivDiced.faceOfTri);
        }
    }
    auto mb = [](size_t bytes) { return double(bytes) / double(1 << 20); };
    std::fprintf(stderr, "perf-info 3d mem at=%s in=hydra meshes=%.0f values=%.0f cages=%.0f refined=%.0f\n", at.c_str(), mb(meshes),
                 mb(values), mb(cages), mb(CagesHeld()));
    rt_say_memory(_rt, at.c_str());
    return true;
}

bool HdRostrumRTRenderPass::RhiCopied(int64_t serial)
{
    if (!_rt || serial <= 0 || serial != _rhiTaken) {
        if (ShareTrace())
            std::fprintf(stderr, "[rostrum-rt-share] copied #%lld: not the picture taken (#%lld)\n", (long long)serial,
                         (long long)_rhiTaken);
        return false;
    }
    _rhiTaken = 0;
    rt_shared_picture_copied(_rt);
    _rhiConsumed = serial;
    _rhiConsumedBy = "copy";
    if (ShareTrace())
        std::fprintf(stderr, "[rostrum-rt-share] copied #%lld: submitted, Luna's next work waits for it\n",
                     (long long)serial);
    return true;
}

namespace {
// a rostrum:rt:rhi_selected / rhi_hovered setting: the item paths the view outlines
SdfPathVector PathsOf(VtValue const *v)
{
    if (v && v->IsHolding<SdfPathVector>()) return v->UncheckedGet<SdfPathVector>();
    return {};
}

int64_t AsInt64(void const *p) { return int64_t(reinterpret_cast<intptr_t>(p)); }
}  // namespace

// The selection ring and the hover outline (Blender's: an id picture of the picked items alone, then an edge detect in the
// view's pass): which of Luna's objects they go round. Luna draws the picture with them; a camera move sends nothing.
void HdRostrumRTRenderPass::_SendOutline()
{
    OutlineSent now{PathsOf(_delegate->SettingValue("rostrum:rt:rhi_selected")),
                    PathsOf(_delegate->SettingValue("rostrum:rt:rhi_hovered")), _objMetaVersion};
    if (_outlineSent && *_outlineSent == now) return;
    std::vector<RtOutlineMark> marks;
    if (!now.selected.empty() || !now.hovered.empty()) {
        auto const flagsOf = [&](SdfPath const &path) {
            uint32_t fl = 0;
            for (SdfPath const &p : now.selected)
                if (path.HasPrefix(p)) fl |= 1;
            for (SdfPath const &p : now.hovered)
                if (path.HasPrefix(p)) fl |= 2;
            return fl;
        };
        for (auto const &[oid, meta] : _objMeta) {
            if (uint32_t const fl = flagsOf(meta.meshPath)) {
                marks.push_back({oid, 0, 0, fl, 0});
                continue;
            }
            uint32_t const of = uint32_t(meta.places.size());  // items of one shape, drawn as one mesh: each its own flags
            for (uint32_t i = 0; i < of; ++i)
                if (uint32_t const fl = flagsOf(meta.places[i])) marks.push_back({oid, i, of, fl, 0});
        }
    }
    rt_set_outline(_rt, marks.empty() ? nullptr : marks.data(), uint32_t(marks.size()));
    _outlineSent = std::move(now);
}

// The live picture for the window's native Qt RHI view (core hydra.cpp Hydra::view, viewport_item.cpp). Published as
// the delegate's "rostrum:rt:rhi" render stat, a dictionary:
//   serial            int64, one more each picture (the view takes each picture once)
//   width, height     int, the picture's size in px
//   shared            int 1: Luna's own images, through GPU memory both devices share (Win32 handles, as
//                     rt_get_interop_handles gives them): colorHandle / colorSize (RGBA32F), depthHandle / depthSize
//                     (R32F GL window depth, 1 = nothing), semReady (Luna signals it when the picture is done: wait on
//                     it once per picture) and semTaken (the copy's last act: Luna's next work waits on it). Send
//                     rostrum:rt:rhi_take with the serial first; only when it answers true submit the copy, waiting on
//                     semReady and signalling semTaken, then send rostrum:rt:rhi_copied with the serial before Luna is
//                     asked for anything again: no fence is waited on. keptWidth / keptHeight: the size of the images
//                     Luna keeps beside these (rt_kept_size), which the view may be handed again; absent: none. deviceUuid / driverUuid (16 bytes each: the
//                     view shares only with the same GPU and driver), all int64 / string
//   shared            int 0: the processor copy, colorPtr (width x height x 4 float) and depthPtr (width x height float),
//                     int64 addresses in this process, valid until the next picture
//   compiling         int 1: kernels it needs are still being compiled: ask again. Without a serial there is no picture;
//                     with one it is drawn simpler meanwhile (Solid for Material, rt_kernels_pending)
//   refining          int 1 (no serial): a still view whose picture is being made better, none better yet: the one shown
//                     stays, ask again (rt_still_refining; only with rostrum:rt:picture_shown)
//   movingWaits       int 1: a moving Rendered view would draw nothing now (rt_moving_waits); from then on
//                     rostrum:rt:moving_ready asks whether it still would
//   clayPartly        int 1 (with compiling, no picture): a big clay isn't all there: a raster view's pictures bring it
//   holdsRendered     int 1: another look than Rendered, and Rendered's memory still held (rt_holds_rendered)
//   samples, of       int, how far a still view is (rt_still_progress), with or without a picture
//   maskHandle / maskSize, or maskPtr   the selection / hover mask (rt_get_outline: RG8): shared as the picture's images
//                     are, or an int64 address as its processor copy's. Neither: the picture has no outline
// Every image's rows run bottom up (Luna's order, as GL's).
void HdRostrumRTRenderPass::_ExecuteRhi(uint32_t w, uint32_t h, GfMatrix4f const &viewF, GfMatrix4f const &projF,
                                        bool gi, bool svgf, bool reset)
{
    VtDictionary f;
    f["width"] = VtValue(int(w));
    f["height"] = VtValue(int(h));
    if (_clayPartly && _delegate->SettingBool("rostrum:rt:clay_waits", false)) {
        for (char const *key : {"compiling", "movingWaits", "clayPartly"}) f[key] = VtValue(1);
        _delegate->SetRhiFrame(std::move(f));
        return;
    }
    bool shared = false;
    // no picture: Luna's kernels are still being compiled aside (rostrum:rt:no_wait; not an error: the view asks again), or
    // it refused
    auto const refused = [&]() {
        if (rt_moving_waits(_rt)) f["movingWaits"] = VtValue(1);
        if (rt_kernels_pending(_rt)) {
            f["compiling"] = VtValue(1);
            _delegate->SetRhiFrame(std::move(f));
            return;
        }
        TF_RUNTIME_ERROR("Rostrum Fast RT: the native view's picture failed");
        _delegate->SetRhiFrame(VtDictionary());
    };
    _SendOutline();
    // the shared picture out was never taken (RhiTake): no view will wait on its semReady (the view takes a picture
    // only while it is the one out). Luna waits on it itself before signalling it again (a binary semaphore signalled
    // twice is invalid).
    _DropShared();
    // Luna signals semReady only when a wait for its last signal is submitted: Luna's own drop, or the view's copy
    // (RhiCopied), which the frame that signals again waits for (semTaken). A picture taken whose copy was never confirmed (the view failed after the
    // take) leaves every later picture to the processor copy, which signals nothing.
    bool const unconfirmed = _rhiTaken != 0;
    if (unconfirmed && ShareTrace())
        std::fprintf(stderr,
                     "[rostrum-rt-share] semReady slot 0: last signal consumed by copy #%lld: no (its copy not "
                     "confirmed): this picture by the processor copy\n",
                     (long long)_rhiTaken);
    // rostrum:rt:rhi_cpu: a request that reads the pixels itself (panes side by side) takes the processor copy
    if (!_rhiShareFailed && !unconfirmed && !_delegate->SettingBool("rostrum:rt:rhi_cpu", false)) {
        if (ShareTrace()) {
            if (_rhiConsumed)
                std::fprintf(stderr, "[rostrum-rt-share] semReady slot 0: last signal consumed by %s #%lld: yes\n",
                             _rhiConsumedBy, (long long)_rhiConsumed);
            else
                std::fprintf(stderr, "[rostrum-rt-share] semReady slot 0: no signal before: yes\n");
        }
        // (a picture still out, its semReady never waited on, is dropped at the top: Luna waits on it itself)
        if (!rt_render_interactive(_rt, w, h, viewF.GetArray(), projF.GetArray(), gi ? 1 : 0, svgf ? 1 : 0,
                                   reset ? 1 : 0, nullptr, nullptr)) {
            refused();
            return;
        }
        if (rt_moving_waits(_rt)) f["movingWaits"] = VtValue(1);
        uint32_t samples = 0, of = 0;
        if (rt_still_progress(_rt, &samples, &of)) {
            f["samples"] = VtValue(int(samples));
            f["of"] = VtValue(int(of));
        }
        if (rt_still_refining(_rt)) {
            f["refining"] = VtValue(1);
            _delegate->SetRhiFrame(std::move(f));
            return;
        }
        if (rt_kernels_pending(_rt)) f["compiling"] = VtValue(1);
        intptr_t ch = 0, dh = 0, sr = 0, st = 0;
        uint64_t cs = 0, ds = 0;
        uint8_t dev[16] = {}, drv[16] = {};
        shared = rt_get_interop_handles(_rt, &ch, &cs, &dh, &ds, &sr, &st) && ch && dh && sr && st &&
                 rt_engine_device_uuids(_rt, dev, drv);
        if (shared) {
            f["shared"] = VtValue(1);
            f["colorHandle"] = VtValue(int64_t(ch));
            f["colorSize"] = VtValue(int64_t(cs));
            f["depthHandle"] = VtValue(int64_t(dh));
            f["depthSize"] = VtValue(int64_t(ds));
            f["semReady"] = VtValue(int64_t(sr));
            f["semTaken"] = VtValue(int64_t(st));
            uint32_t kw = 0, kh = 0;
            if (rt_kept_size(_rt, &kw, &kh)) {
                f["keptWidth"] = VtValue(int(kw));
                f["keptHeight"] = VtValue(int(kh));
            }
            f["deviceUuid"] = VtValue(std::string(reinterpret_cast<char const *>(dev), 16));
            f["driverUuid"] = VtValue(std::string(reinterpret_cast<char const *>(drv), 16));
            _rhiOut = _rhiSerial + 1;  // this picture's serial (f["serial"] below)
            if (ShareTrace()) std::fprintf(stderr, "[rostrum-rt-share] signal #%lld\n", (long long)_rhiOut);
        } else {
            // no export here: the processor copy from now on (this picture too, below). Luna signalled semReady for
            // the picture just drawn (it has the semaphores, only the handles failed): waited on here, once
            rt_drop_shared_picture(_rt);
            _rhiShareFailed = true;
        }
    }
    if (!shared) {
        _rhiColor.resize(size_t(w) * h * 4);
        _rhiDepth.resize(size_t(w) * h);
        if (!rt_render_interactive(_rt, w, h, viewF.GetArray(), projF.GetArray(), gi ? 1 : 0, svgf ? 1 : 0,
                                   reset ? 1 : 0, _rhiColor.data(), _rhiDepth.data())) {
            refused();
            return;
        }
        if (rt_kernels_pending(_rt)) f["compiling"] = VtValue(1);
        f["shared"] = VtValue(0);
        f["colorPtr"] = VtValue(AsInt64(_rhiColor.data()));
        f["depthPtr"] = VtValue(AsInt64(_rhiDepth.data()));
    }
    intptr_t maskHandle = 0;
    uint64_t maskSize = 0;
    uint8_t const *mask = nullptr;
    if (rt_get_outline(_rt, &maskHandle, &maskSize, &mask) != 0) {
        f["maskHandle"] = VtValue(int64_t(maskHandle));
        f["maskSize"] = VtValue(int64_t(maskSize));
        f["maskPtr"] = VtValue(AsInt64(mask));
    }
    if (rt_holds_rendered(_rt)) f["holdsRendered"] = VtValue(1);
    f["serial"] = VtValue(++_rhiSerial);
    _delegate->SetRhiFrame(std::move(f));
}

// Core's rostrum:rt:slices (VtVec2dArray; empty: a picture of the frame itself): a render with motion blur, each time of
// the shutter as (frames from the one synced, samples a pixel). The samples of all are one accumulation; what is shut out of
// it, a surface that changes shape by more than its velocities, core draws with a sync for each time instead (hydra.cpp).
void HdRostrumRTRenderPass::_Execute(HdRenderPassStateSharedPtr const &state, TfTokenVector const &tags)
{
    Slice whole;
    whole.toView = state->GetWorldToViewMatrix();
    VtVec2dArray times;
    if (VtValue const *v = _delegate->SettingValue("rostrum:rt:slices");
        v && v->IsHolding<VtVec2dArray>() && !_delegate->SettingBool("rostrum:rt:interactive", false))
        times = v->UncheckedGet<VtVec2dArray>();
    if (times.empty()) {
        whole.at = _delegate->SettingFloat("rostrum:rt:slice_t", -1.0f);
        _Draw(state, tags, whole);
        return;
    }
    float const open = _delegate->SettingFloat("rostrum:rt:shutter_open", 0.0f);
    float const close = _delegate->SettingFloat("rostrum:rt:shutter_close", 0.0f);
    HdRenderIndex &index = *GetRenderIndex();
    HdCamera const *const camera = state->GetCamera();
    HdMatrixDataSourceHandle const eye = camera ? RtPlaceOf(index, camera->GetId()) : nullptr;
    RtWatch const *const watch = _Watch();
    {
        RtPlaces places(index, _delegate->Scene());
        for (size_t k = 0; k < times.size(); ++k) {
            // (ended while the last one was traced, or as its files were written: none of the rest is drawn)
            if (k > 0 && watch && watch->tell(watch->user, float(k) / float(times.size())) != 0) break;
            float const frames = float(times[k][0]);
            Slice s = whole;
            if (eye) s.toView = eye->GetTypedValue(frames).GetInverse();
            s.samples = std::max(int(times[k][1]), 1);
            s.first = k == 0;
            s.last = k + 1 == times.size();
            s.at = close > open ? std::clamp((frames - open) / (close - open), 0.0f, 1.0f) : 0.0f;
            s.share = 1.0f / float(times.size());
            s.from = float(k) * s.share;
            places.At(frames);
            _midShutter = k > 0;
            if (!_Draw(state, tags, s)) break;
        }
    }
    _midShutter = false;
    if (_rt) rt_set_slice(_rt, -1.0f, 0.0f, 1.0f);
}

// `rostrum:rt:watch`: the address of the core's RtWatch while it draws a render
RtWatch const *HdRostrumRTRenderPass::_Watch() const
{
    VtValue const *const at = _delegate->SettingValue("rostrum:rt:watch");
    return at && at->IsHolding<uint64_t>() ? reinterpret_cast<RtWatch const *>(uintptr_t(at->UncheckedGet<uint64_t>())) : nullptr;
}

bool HdRostrumRTRenderPass::_Draw(HdRenderPassStateSharedPtr const &state, TfTokenVector const &tags, Slice const &slice)
{
    // T-21: Hydra's render tags for this pass (UsdImagingGLEngine: geometry, proxy; guide only with showGuides): a
    // render leaves guide out, so a decal's projection cage or a sim's bounds (USD purpose guide) is never in it.
    _showGuides = std::find(tags.begin(), tags.end(), HdRenderTagTokens->guide) != tags.end();
    HdRostrumRTRenderBuffer *color = nullptr;
    HdRostrumRTRenderBuffer *depth = nullptr;
    std::vector<HdRenderPassAovBinding> extraAovs;
    for (HdRenderPassAovBinding const &b : state->GetAovBindings()) {
        auto *rb = static_cast<HdRostrumRTRenderBuffer *>(b.renderBuffer);
        if (!rb) continue;
        if (b.aovName == HdAovTokens->color) color = rb;
        else if (b.aovName == HdAovTokens->depth) depth = rb;
        else extraAovs.push_back(b);
    }
    if (!color) return false;

    // The light groups and the materials' own passes this render asks for: lights and materials know them by number, so
    // they are sent again when it is another set (a light of no group asked for is in the rest)
    {
        std::vector<std::string> groups, passes;
        for (HdRenderPassAovBinding const &b : extraAovs) {
            std::string const &n = b.aovName.GetString();
            if (std::string const g = LightGroupOf(n); !g.empty()) groups.push_back(g);
            else if (n.compare(0, 4, "aov:") == 0) passes.push_back(n.substr(4));
        }
        for (auto *v : {&groups, &passes}) {
            std::sort(v->begin(), v->end());
            v->erase(std::unique(v->begin(), v->end()), v->end());
        }
        if (groups != _askedGroups || passes != _askedPasses) {
            _askedGroups = std::move(groups);
            _askedPasses = std::move(passes);
            _lightGroupSlots.clear();
            for (std::string const &g : _askedGroups) _lightGroupSlots.emplace(g, uint32_t(_lightGroupSlots.size()));
            _syncedLightVer = 0;
            _syncedMatVer = 0;
        }
    }

    // the stage unit or per-input MaterialX units changed after the materials synced: lower them again (next frame)
    float const mpu = _delegate->Scene().metersPerUnit.load();
    uint64_t const uver = _delegate->Scene().mtlxUnitsVersion.load();
    if (mpu != _syncedMetersPerUnit || uver != _syncedMtlxUnitsVersion) {
        if (_syncedMetersPerUnit > 0.0f) {
            HdRenderIndex *index = GetRenderIndex();
            rostrum_mark::Again(*index, index->GetSprimSubtree(HdPrimTypeTokens->material, SdfPath::AbsoluteRootPath()),
                                {HdMaterialSchema::GetDefaultLocator()});
        }
        _syncedMetersPerUnit = mpu;
        _syncedMtlxUnitsVersion = uver;
    }

    _EnsureEngine();
    if (!_rt) {
        TF_RUNTIME_ERROR("Rostrum Fast RT: Vulkan RT engine failed to initialize");
        return false;
    }

    // M5-B §3: final (non-interactive) renders dice Catmull-Clark meshes for this camera; the live viewport keeps
    // the plain triangulation (re-dicing every orbit step would stall it), as Cycles' viewport does.
    // rostrum:rt:adaptive_subdiv = false turns it off; rostrum:rt:dicing_rate = target edge length in pixels (1).
    RtSubdivCamera subCam;
    bool const isInteractive = _delegate->SettingBool("rostrum:rt:interactive", false);
    bool const isMetering = _delegate->SettingBool("rostrum:rt:metering", false);
    bool const wantDice = _MayDice() && color->GetHeight() > 240;
    if (wantDice) {
        GfMatrix4d const &worldToView = slice.toView;
        GfMatrix4d const proj = state->GetProjectionMatrix();
        subCam.eyePos = worldToView.GetInverse().ExtractTranslation();
        subCam.viewProj = worldToView * proj;  // row vectors: world -> view -> clip
        double const hPx = double(color->GetHeight());
        // GfFrustum / USD projections: perspective has proj[2][3] = -1, orthographic proj[3][3] = 1
        subCam.orthographic = std::fabs(proj[2][3]) < 1e-9 && std::fabs(proj[3][3] - 1.0) < 1e-9;
        if (subCam.orthographic) {
            // proj[1][1] = 2 / view height (units)
            subCam.pixelsPerUnit = float(hPx * std::fabs(proj[1][1]) * 0.5);
        } else if (std::fabs(proj[1][1]) > 1e-12) {
            double const vfov = 2.0 * std::atan(1.0 / std::fabs(proj[1][1]));
            subCam.pixelsPerRadian = vfov > 1e-6 ? float(hPx / vfov) : 0.0f;
        }
        // near plane from the projection (perspective: proj[3][2] = -2 n f / (f - n), proj[2][2] = -(f + n) / (f - n))
        if (!subCam.orthographic && std::fabs(proj[2][2] - 1.0) > 1e-12) {
            double const n = proj[3][2] / (proj[2][2] - 1.0);
            if (n > 1e-6 && std::isfinite(n)) subCam.nearClip = float(n);
        }
        subCam.targetEdgePx = std::max(_delegate->SettingFloat("rostrum:rt:dicing_rate", 1.0f), 0.25f);
        // the per-mesh triangle cap follows the card (2 M on a 4 GB laptop, tens of millions on 80 GB+), measured once
        if (_diceTriBudget == 0) _diceTriBudget = RtSubdivCamera::TriangleBudget(rt_vram_free_headroom(_rt));
        subCam.maxTriangles = _diceTriBudget;
        // Luna rank 15: steps 2-4 of the dicing (and the displacement of a dicing) on the GPU; the CPU path stays the
        // fallback per mesh. rostrum:rt:adaptive_subdiv_gpu = false dices on the CPU only.
        if (_delegate->SettingBool("rostrum:rt:adaptive_subdiv_gpu", true) && rt_subdiv_gpu_available(_rt))
            subCam.gpu = _rt;
    }

    // Wave 24: a final render that will be denoised: OIDN's DLL load + device init run on a worker thread meanwhile
    if (slice.first && !isInteractive && !isMetering && _delegate->SettingBool("rostrum:rt:denoise", true)) {
        rt_oidn_prewarm(_rt);
    }
    auto t0 = std::chrono::steady_clock::now();
    bool const dices = wantDice && subCam.Valid();
    if (_MayDice()) _dices = dices;
    _delegate->Scene().meshTimes.Say("rt.sync_mesh");
    _delegate->Scene().curveTimes.Say("rt.sync_curves");
    _SyncScene(dices ? &subCam : nullptr, isMetering);
    auto t1 = std::chrono::steady_clock::now();
    auto publishTimings = [&]() {
        RtFrameTimings ft{};
        rt_get_frame_timings(_rt, &ft);
        double const syncTotalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        HdRostrumRTDelegate::RtTimings td;
        td.syncMs = std::max(0.0, syncTotalMs - _lastDicingMs);
        td.dicingMs = _lastDicingMs;
        td.shaderMs = ft.shader_ms;
        td.bvhMs = ft.bvh_ms;
        td.traceMs = ft.trace_ms;
        td.denoiseMs = ft.denoise_ms;
        double *const each[] = {&td.syncMs, &td.dicingMs, &td.shaderMs, &td.bvhMs, &td.traceMs, &td.denoiseMs};
        for (size_t i = 0; i < _sliceTimes.size(); ++i) _sliceTimes[i] = *each[i] += slice.first ? 0.0 : _sliceTimes[i];
        _delegate->SetTimings(td);
    };

    uint32_t const w = color->GetWidth();
    uint32_t const h = color->GetHeight();
    if (w == 0 || h == 0) return false;

    GfMatrix4f viewF(slice.toView);
    GfMatrix4f projF(state->GetProjectionMatrix());

    int const spp = slice.samples > 0 ? slice.samples : std::max(_delegate->SettingInt("rostrum:rt:samples", 16), 1);
    int const bounces = std::max(_delegate->SettingInt("rostrum:rt:bounces", 6), 0);
    auto const limit = [&](char const* key) { return int32_t(_delegate->SettingInt(key, -1)); };  // -1 = the engine's own
    rt_set_bounce_limits(_rt, limit("rostrum:rt:diffuse_bounces"), limit("rostrum:rt:glossy_bounces"),
                         limit("rostrum:rt:transmission_bounces"), limit("rostrum:rt:transparent_bounces"),
                         limit("rostrum:rt:volume_bounces"));
    bool const denoise = _delegate->SettingBool("rostrum:rt:denoise", true);
    bool const interactive = _delegate->SettingBool("rostrum:rt:interactive", false);
    bool const enableGi = _delegate->SettingBool("rostrum:rt:gi", true);
    bool const enableSvgf = _delegate->SettingBool("rostrum:rt:svgf", true);
    bool resetAccum = slice.first && _delegate->SettingBool("rostrum:rt:reset", !interactive);
    bool const idleRefine = _delegate->SettingBool("rostrum:rt:idle_refine", false);
    bool const lockAccum = _delegate->SettingBool("rostrum:rt:accumulate", false);
    bool const castShadows = _delegate->SettingBool("rostrum:rt:cast_shadows", true);
    bool const transparentBg = _delegate->SettingBool("rostrum:rt:transparent", false);

    bool const hasExplicitAovs = _delegate->SettingBool("rostrum:rt:has_aovs", true);
    bool const engineHasRt = rt_engine_supports_rt(_rt) != 0;
    // the viewport's pass: core's pick (InvokeCommand rostrum:rt:pick) reads this engine's pick target
    if (interactive) _delegate->SetLivePass(this, engineHasRt, int(rt_engine_trace_path(_rt)));
    // M3: indirect-bounce SSS + full SVM detail scene-wide (final renders only; the engine ignores it interactive)
    rt_set_full_indirect_detail(_rt, _delegate->SettingBool("rostrum:rt:full_indirect_detail", false) ? 1 : 0);
    // M4: path guiding for final renders of >= 32 spp (on unless the setting is false)
    rt_set_path_guiding(_rt, _delegate->SettingBool("rostrum:rt:path_guiding", true) ? 1 : 0);
    // Luna Rank 12: hero-wavelength spectral transport for final renders (off unless the setting is true)
    rt_set_spectral(_rt, _delegate->SettingBool("rostrum:rt:spectral", false) ? 1 : 0);
    // the shot's adaptive sampling (a pixel stops once its noise is under the threshold; 0: never) and caustics switch
    float const noiseThr = _delegate->SettingFloat("rostrum:rt:noise_threshold", 0.01f);
    int const minSamples = std::max(_delegate->SettingInt("rostrum:rt:min_samples", 0), 0);
    bool const caustics = _delegate->SettingBool("rostrum:rt:caustics", true);
    int const noiseSeed = _delegate->SettingInt("rostrum:rt:noise_seed", 0);
    rt_set_adaptive_sampling(_rt, noiseThr, uint32_t(minSamples));
    rt_set_caustics(_rt, caustics ? 1 : 0);
    rt_set_trace_options(_rt, uint32_t(noiseSeed), _delegate->SettingFloat("rostrum:rt:time_limit", 0.0f),
                         _delegate->SettingBool("rostrum:rt:transparent_glass", false) ? 1 : 0);

    uint32_t aovMask = 0u;
    if (!interactive && hasExplicitAovs && !extraAovs.empty()) {
        for (HdRenderPassAovBinding const &b : extraAovs) {
            std::string const &n = b.aovName.GetString();
            if (n == "transmission") aovMask |= (1u << RT_AOV_TRANS);
            else if (n == "emission") aovMask |= (1u << RT_AOV_EMIT);
            else if (n == "background") aovMask |= (1u << RT_AOV_BG);
            else if (n == "volume") aovMask |= (1u << RT_AOV_VOL);
            else if (n == "diffuseDirect") aovMask |= (1u << RT_AOV_DIFF_DIRECT);
            else if (n == "position") aovMask |= (1u << RT_AOV_POS);
            else if (n == "uv") aovMask |= (1u << RT_AOV_UV);
            else if (n == "ao") aovMask |= (1u << RT_AOV_AO);
            else if (n == "primId" || n == "instanceId" || n == "shadowCatcher") aovMask |= (1u << RT_AOV_PRIM_DEPTH_SC);
            else if (n == "motion") aovMask |= (1u << RT_AOV_MOTION);
            else if (n.rfind("Crypto", 0) == 0)
                aovMask |= (1u << RT_AOV_CRYPTO0) | (1u << RT_AOV_CRYPTO1) | (1u << RT_AOV_CRYPTO2);
            else if (n.rfind("lightgroup:", 0) == 0) {
                if (LightGroupOf(n).empty()) aovMask |= (1u << RT_AOV_LG_REST);
            } else if (n == "diffuse" || n == "glossy" || n == "albedo" || n == "denoisingAlbedo" ||
                       n == "normal" || n == "denoisingNormal") {
                aovMask |= (1u << RT_AOV_BUILTIN_BIT);
            }
        }
        if (depth && aovMask != 0u) aovMask |= (1u << RT_AOV_PRIM_DEPTH_SC);
    }
    // M4: temporal sequence denoise (final renders with denoise on): its reprojection reads Luna's motion and
    // first-hit id / distance passes, so they render even when no output asks for them
    bool const temporalDenoise =
        !interactive && denoise && _delegate->SettingBool("rostrum:rt:temporal_denoise", false);
    if (temporalDenoise) aovMask |= (1u << RT_AOV_MOTION) | (1u << RT_AOV_PRIM_DEPTH_SC);
    // (live viewport frames leave the setting and the sequence's history alone)
    if (!interactive) rt_set_temporal_denoise(_rt, temporalDenoise ? 1 : 0);
    // M4: deep samples for the deep EXR (read back with rt_read_deep_samples after the render)
    if (!interactive) rt_set_deep_samples(_rt, _delegate->SettingBool("rostrum:rt:deep_samples", false) ? 1 : 0);
    rt_set_render_flags(_rt, interactive ? 1 : (castShadows ? 1 : 0), interactive ? 0 : (transparentBg ? 1 : 0));
    bool const named = !interactive && hasExplicitAovs;
    rt_set_aov_mask(_rt, aovMask, named ? uint32_t(_askedGroups.size()) : 0u, named ? uint32_t(_askedPasses.size()) : 0u);
    if (uint32_t const ids = (1u << RT_AOV_PRIM_DEPTH_SC) | (1u << RT_AOV_CRYPTO0); !interactive && (aovMask & ids) != 0u) {
        // the meshes that items of one shape share (the core names the items): told apart by their instances
        std::unordered_set<SdfPath, SdfPath::Hash> items;
        if (VtValue const *v = _delegate->SettingValue("rostrum:rt:items"); v && v->IsHolding<SdfPathVector>())
            items.insert(v->UncheckedGet<SdfPathVector>().begin(), v->UncheckedGet<SdfPathVector>().end());
        std::vector<uint32_t> shared;
        for (auto const &[oid, meta] : _objMeta)
            if (std::any_of(meta.places.begin(), meta.places.end(), [&](SdfPath const &p) { return items.count(p) != 0; }))
                shared.push_back(oid);
        rt_set_item_meshes(_rt, shared.data(), uint32_t(shared.size()));
    }

    float const apertureR = _delegate->SettingFloat("rostrum:rt:aperture_radius", 0.0f);
    float const focusDist = _delegate->SettingFloat("rostrum:rt:focus_distance", 1.0f);
    int const blades = _delegate->SettingInt("rostrum:rt:aperture_blades", 0);
    float const rotDeg = _delegate->SettingFloat("rostrum:rt:aperture_rotation", 0.0f);
    float const ratio = _delegate->SettingFloat("rostrum:rt:aperture_ratio", 1.0f);
    float const filterW = _delegate->SettingFloat("rostrum:rt:filter_width", 1.5f);
    int const panoType = _delegate->SettingInt("rostrum:rt:panorama_type", -1);
    float const fisheyeFov = _delegate->SettingFloat("rostrum:rt:fisheye_fov", 180.0f);
    float const fisheyeLens = _delegate->SettingFloat("rostrum:rt:fisheye_lens", 0.6f);
    float const evGain = _delegate->SettingFloat("rostrum:rt:ev_gain", 1.0f);
    // Unset: 50 (high-dynamic-range indirect light: bright fixtures still spread multi-bounce gradients into arches and
    // crevices; fireflies above 50x the scene's light are still held). The host's own value always wins.
    float const clampInd = _delegate->SettingFloat("rostrum:rt:clamp_indirect", 50.0f);
    float const clampDir = _delegate->SettingFloat("rostrum:rt:clamp_direct", 0.0f);

    if (interactive) {
        rt_set_still(_rt, uint32_t(std::max(_delegate->SettingInt("rostrum:rt:still_samples", 128), 1)),
                     uint32_t(std::max(_delegate->SettingInt("rostrum:rt:still_bounces", 4), 1)),
                     _delegate->SettingBool("rostrum:rt:still_denoise", true) ? 1 : 0);
        std::vector<float> optics{apertureR, focusDist, float(blades), rotDeg, ratio, filterW, float(panoType), fisheyeFov,
                                  fisheyeLens, evGain, clampInd, clampDir, noiseThr, float(minSamples),
                                  caustics ? 1.0f : 0.0f, float(noiseSeed), _delegate->SettingFloat("rostrum:rt:shutter_open", 0.0f),
                                  _delegate->SettingFloat("rostrum:rt:shutter_close", 0.0f)};
        for (char const* key : {"rostrum:rt:diffuse_bounces", "rostrum:rt:glossy_bounces", "rostrum:rt:transmission_bounces",
                                "rostrum:rt:transparent_bounces", "rostrum:rt:volume_bounces"})
            optics.push_back(float(limit(key)));
        if (optics != _liveOptics) {
            resetAccum = resetAccum || !_liveOptics.empty();
            _liveOptics = std::move(optics);
        }
    }
    rt_set_camera_optics(_rt, apertureR, focusDist, blades, rotDeg * kPi / 180.0f, ratio, filterW,
                         panoType, fisheyeFov * kPi / 180.0f, fisheyeLens, evGain, clampInd, clampDir,
                         lockAccum ? 1 : 0);
    // Per-shot linear-HDR cinema post (driven by the shot's own post / compNodes; 0 = off).
    rt_set_cinema_post(
        _rt,
        _delegate->SettingFloat("rostrum:rt:bloom", 0.0f),
        _delegate->SettingFloat("rostrum:rt:bloom_threshold", 5.5f),
        _delegate->SettingFloat("rostrum:rt:halation", 0.0f),
        _delegate->SettingFloat("rostrum:rt:vignette", 0.0f),
        _delegate->SettingFloat("rostrum:rt:film_grain", 0.0f)
    );
    rt_set_slice(_rt, interactive ? -1.0f : slice.at, slice.from, slice.share);
    // LUNA-NEXT rank 6: the whole render's samples, when this is one time of its shutter (0 = it is not)
    rt_set_render_samples(_rt, uint32_t(std::max(_delegate->SettingInt("rostrum:rt:render_samples", 0), 0)));
    rt_set_render_ends(_rt, !interactive && slice.last && _delegate->SettingBool("rostrum:rt:render_ends", false) ? 1 : 0);
    // M4: the pixel filter's shape (string or token; absent: blackman_harris)
    {
        std::string filterText;
        if (VtValue const *fv = _delegate->SettingValue("rostrum:rt:pixel_filter")) {
            if (fv->IsHolding<std::string>()) filterText = fv->UncheckedGet<std::string>();
            else if (fv->IsHolding<TfToken>()) filterText = fv->UncheckedGet<TfToken>().GetString();
        }
        rt_set_pixel_filter(_rt, filterText.empty() ? nullptr : filterText.c_str());
    }

    // Phase B: World fog & packed 3D volume grids from Core scene sync
    rt_set_world_fog(
        _rt,
        _delegate->SettingFloat("rostrum:rt:fog_r", 0.27f),
        _delegate->SettingFloat("rostrum:rt:fog_g", 0.37f),
        _delegate->SettingFloat("rostrum:rt:fog_b", 0.48f),
        _delegate->SettingFloat("rostrum:rt:fog_density", 0.0f),
        _delegate->SettingFloat("rostrum:rt:fog_height", 0.0f),
        _delegate->SettingFloat("rostrum:rt:fog_anisotropy", 0.3f));

    // Shoot screen-space Line Style (compiled from shot.lineStyle in compile/src/shot.rs)
    rt_set_line_style(
        _rt,
        _delegate->SettingBool("rostrum:rt:line_style", false) ? 1 : 0,
        _delegate->SettingBool("rostrum:rt:line_silhouettes", true) ? 1 : 0,
        _delegate->SettingBool("rostrum:rt:line_creases", true) ? 1 : 0,
        _delegate->SettingFloat("rostrum:rt:line_crease_angle", 60.0f),
        _delegate->SettingBool("rostrum:rt:line_material_borders", true) ? 1 : 0,
        _delegate->SettingBool("rostrum:rt:line_object_borders", true) ? 1 : 0,
        _delegate->SettingFloat("rostrum:rt:line_thickness", 1.5f),
        _delegate->SettingFloat("rostrum:rt:line_r", 0.0f),
        _delegate->SettingFloat("rostrum:rt:line_g", 0.0f),
        _delegate->SettingFloat("rostrum:rt:line_b", 0.0f),
        _delegate->SettingFloat("rostrum:rt:line_opacity", 1.0f),
        _delegate->SettingFloat("rostrum:rt:line_depth_taper", 0.5f));

    VtValue const *vMeta = _delegate->SettingValue("rostrum:rt:volumes_meta");
    VtValue const *vVox = _delegate->SettingValue("rostrum:rt:volumes_voxels");
    bool const coreVols = vMeta && vMeta->IsHolding<VtArray<float>>() && vVox && vVox->IsHolding<VtArray<uint32_t>>();
    static VtArray<float> const kNoMeta;
    static VtArray<uint32_t> const kNoVox;
    VtArray<float> const &coreMeta = coreVols ? vMeta->UncheckedGet<VtArray<float>>() : kNoMeta;
    VtArray<uint32_t> const &coreVox = coreVols ? vVox->UncheckedGet<VtArray<uint32_t>>() : kNoVox;
    // Wave 8 (ATELIER #7): every visible mesh whose material has a volume terminal (cycles_principled_volume, ...):
    // the world bounds of each of its instances become a homogeneous volume after Core's grids (RtGpuVolume record:
    // bbox + density, majorant = density, scatter colour + anisotropy, emission colour x strength, a 2 x 2 x 2 grid of
    // density 1 and flame 1 when it glows). Exact for a box ("haze in a box"); other shapes fill their bounding box.
    constexpr size_t kVolumeFloats = sizeof(RtGpuVolume) / sizeof(float);  // (Core's volumes::kRecord)
    std::vector<float> meshVolMeta;
    std::vector<uint32_t> meshVolVox;
    if (_anyVolumeMaterial) {
        RtScene &volScene = _delegate->Scene();
        std::lock_guard<std::mutex> volLock(volScene.lock);
        for (auto const &[path, mesh] : volScene.meshes) {
            if (!_Drawn(mesh) || (!mesh.HasTriangles() && !mesh.IsCurves())) continue;
            auto mit = volScene.materials.find(mesh.material);
            if (mit == volScene.materials.end() || !mit->second.hasVolume) continue;
            RtMaterialData const &md = mit->second;
            if (!(md.volDensity > 0.0f) && !(md.volEmissionStrength > 0.0f)) continue;
            GfVec3d lo(1e300), hi(-1e300);
            auto bIt = _volMeshBounds.find(path);
            auto const ride = volScene.rides.find(path);
            RtRig const *const rig = RigOf(volScene, path);
            if (mesh.IsCurves() && ride != volScene.rides.end() && ride->second.Lays()) {
                for (int c = 0; c < 3; ++c) lo[c] = ride->second.box[c], hi[c] = ride->second.box[3 + c];
            } else if (rig) {
                for (int c = 0; c < 3; ++c) lo[c] = rig->box[c], hi[c] = rig->box[3 + c];
            } else if (bIt != _volMeshBounds.end() && bIt->second.first == mesh.geomVersion) {
                lo = bIt->second.second.first;
                hi = bIt->second.second.second;
            } else {
                auto const hold = [&](float const *p) {
                    for (int c = 0; c < 3; ++c) {
                        lo[c] = std::min(lo[c], double(p[c]));
                        hi[c] = std::max(hi[c], double(p[c]));
                    }
                };
                for (RtGpuVertex const &v : mesh.vertices) hold(v.pos);
                if (mesh.gone) {
                    hold(mesh.goneBox);
                    hold(mesh.goneBox + 3);
                }
                if (mesh.clay) {
                    std::lock_guard<std::mutex> const clayLock(mesh.clay->m);
                    for (auto const &[first, count] : mesh.clay->blocks)
                        for (size_t i = size_t(first) * 3; i < (size_t(first) + count) * 3; ++i)
                            hold(mesh.clay->vertices[mesh.clay->indices[i]].pos);
                    if (mesh.clay->carry.key) hold(mesh.clay->lo), hold(mesh.clay->hi);
                }
                // hair and lines hold no vertices, only segments
                if (mesh.IsCurves()) for (int c = 0; c < 3; ++c) {
                    lo[c] = std::min(lo[c], double(mesh.strands.box[c]));
                    hi[c] = std::max(hi[c], double(mesh.strands.box[3 + c]));
                }
                _volMeshBounds[path] = {mesh.geomVersion, {lo, hi}};
            }
            bool const glows = md.volEmissionStrength > 0.0f;
            int receiver = 0;  // (light linking: the one bit of its mask)
            while (receiver < 63 && (mesh.lightMask >> receiver) > 1) ++receiver;
            for (GfMatrix4d const &xf : mesh.Matrices()) {
                GfVec3f wMin(1e30f), wMax(-1e30f);
                for (int i = 0; i < 8; ++i) {
                    GfVec3d const corner(i & 1 ? hi[0] : lo[0], i & 2 ? hi[1] : lo[1], i & 4 ? hi[2] : lo[2]);
                    GfVec3d const wc = xf.Transform(corner);
                    for (int c = 0; c < 3; ++c) {
                        wMin[c] = std::min(wMin[c], float(wc[c]));
                        wMax[c] = std::max(wMax[c], float(wc[c]));
                    }
                }
                uint32_t const voxOffset = uint32_t(coreVox.size() + meshVolVox.size());
                uint32_t const voxel = uint32_t(GfHalf(1.0f).bits()) | (uint32_t(GfHalf(glows ? 1.0f : 0.0f).bits()) << 16);
                for (int k = 0; k < 8; ++k) meshVolVox.push_back(voxel);
                auto u2f = [](uint32_t u) -> float { float f; std::memcpy(&f, &u, 4); return f; };
                float const dens = std::max(md.volDensity, 0.0f);
                float const rec[kVolumeFloats] = {
                    wMin[0], wMin[1], wMin[2], dens,
                    wMax[0], wMax[1], wMax[2], std::max(dens, 1e-4f),
                    md.volColor[0], md.volColor[1], md.volColor[2], md.volAnisotropy,
                    md.volEmissionColor[0], md.volEmissionColor[1], md.volEmissionColor[2], md.volEmissionStrength,
                    u2f(2u), u2f(2u), u2f(2u), u2f(voxOffset),
                    1.0f, 0.0f, float(receiver), 0.0f,  // (its glow isn't a temperature)
                };
                meshVolMeta.insert(meshVolMeta.end(), rec, rec + kVolumeFloats);
            }
        }
    }
    if (!coreMeta.empty() || !meshVolMeta.empty()) {
        using rostrum_volumes::Changed;
        Changed const core = _sentVols.Take(coreMeta, coreVox);
        bool const cells = core == Changed::Cells || meshVolVox != _sentMeshVox;
        bool const meshRecords = meshVolMeta.size() != _sentMeshVols.size() ||
            (!meshVolMeta.empty() && std::memcmp(meshVolMeta.data(), _sentMeshVols.data(), meshVolMeta.size() * sizeof(float)) != 0);
        if (cells || core == Changed::Records || meshRecords) {
            std::vector<float> meta(coreMeta.begin(), coreMeta.end());
            meta.insert(meta.end(), meshVolMeta.begin(), meshVolMeta.end());
            size_t nVol = meta.size() / kVolumeFloats;
            std::vector<RtGpuVolume> vols(nVol);
            if (nVol > 0) std::memcpy(vols.data(), meta.data(), nVol * sizeof(RtGpuVolume));
            if (cells) {
                std::vector<uint32_t> both;  // (Core's alone go as they are: a cache's frame is 200 MB)
                if (!meshVolVox.empty()) {
                    both.reserve(coreVox.size() + meshVolVox.size());
                    both.assign(coreVox.cbegin(), coreVox.cend());
                    both.insert(both.end(), meshVolVox.begin(), meshVolVox.end());
                }
                uint32_t const *const vox = both.empty() ? coreVox.cdata() : both.data();
                rt_set_volumes(_rt, vols.data(), uint32_t(nVol), vox, uint32_t(both.empty() ? coreVox.size() : both.size()));
                _sentMeshVox = std::move(meshVolVox);
            } else {
                rt_set_volume_records(_rt, vols.data(), uint32_t(nVol));
            }
            _sentMeshVols = std::move(meshVolMeta);
        }
    } else if (_sentVols.Clear()) {
        rt_set_volumes(_rt, nullptr, 0, nullptr, 0);
        _sentMeshVols.clear();
        _sentMeshVox.clear();
    }

    // Phase 1A: NanoVDB volumes from Core, beside the dense grids above: rostrum:rt:nanovdb_meta (VtArray<float>,
    // kVolumeFloats a volume, the RtGpuVolume record: bbox min + density scale, bbox max + majorant, scatter colour +
    // anisotropy, emission colour + strength, dims_offset as float bits = (0, light grid byte offset, 1 when there is a
    // light grid else 0, density grid byte offset), and how its light's grid is read as a temperature),
    // rostrum:rt:nanovdb_parts (std::vector<VtValue>, a VtArray<unsigned char> each: whole NanoVDB FloatGrids, a .nvdb
    // file's or OpenVDB converted with nanovdb::createNanoGrid, a fire's flames after its heat's) with
    // rostrum:rt:nanovdb_at (VtArray<uint64_t>: where in the engine's stream each lies, 32-byte aligned), and
    // rostrum:rt:nanovdb_maps (VtArray<unsigned char>, 264 a grid, a volume's density grid's and then its light grid's:
    // where each lies in the world, over the map its bytes have). A part is sent when it isn't there yet
    // (sent_volumes.h); a volume moved, recoloured or burning otherwise sends its record and maps alone.
    {
        VtValue const *nMeta = _delegate->SettingValue("rostrum:rt:nanovdb_meta");
        VtValue const *nParts = _delegate->SettingValue("rostrum:rt:nanovdb_parts");
        VtValue const *nAt = _delegate->SettingValue("rostrum:rt:nanovdb_at");
        VtValue const *nMaps = _delegate->SettingValue("rostrum:rt:nanovdb_maps");
        static VtArray<unsigned char> const kNoBytes;
        VtArray<float> const &meta = nMeta && nMeta->IsHolding<VtArray<float>>() ? nMeta->UncheckedGet<VtArray<float>>() : kNoMeta;
        VtArray<unsigned char> const &maps =
            nMaps && nMaps->IsHolding<VtArray<unsigned char>>() ? nMaps->UncheckedGet<VtArray<unsigned char>>() : kNoBytes;
        std::vector<VtArray<unsigned char>> parts;
        std::vector<uint64_t> at;
        if (nParts && nParts->IsHolding<std::vector<VtValue>>() && nAt && nAt->IsHolding<VtArray<uint64_t>>()) {
            for (VtValue const &p : nParts->UncheckedGet<std::vector<VtValue>>())
                if (p.IsHolding<VtArray<unsigned char>>()) parts.push_back(p.UncheckedGet<VtArray<unsigned char>>());
            VtArray<uint64_t> const &where = nAt->UncheckedGet<VtArray<uint64_t>>();
            at.assign(where.cbegin(), where.cend());
        }
        if (meta.size() >= kVolumeFloats && !parts.empty() && parts.size() == at.size()) {
            uint64_t total = 0;
            for (size_t i = 0; i < parts.size(); ++i) total = std::max(total, at[i] + uint64_t(parts[i].size()));
            std::vector<RtNvdbPart> to;
            for (size_t const i : _sentNvdb.Take(parts, at)) to.push_back({parts[i].cdata(), uint64_t(parts[i].size()), at[i]});
            if (!to.empty()) rt_set_nanovdb_parts(_rt, to.data(), uint32_t(to.size()), total);
            if (!to.empty() || !rostrum_volumes::SameArray(_sentNvdbMeta, meta) || !rostrum_volumes::SameArray(_sentNvdbMaps, maps)) {
                size_t const nVol = meta.size() / kVolumeFloats;   // every volume: the shaders loop over all
                std::vector<RtGpuVolume> vols(nVol);
                std::memcpy(vols.data(), meta.cdata(), nVol * sizeof(RtGpuVolume));
                rt_set_nanovdb_records(_rt, vols.data(), uint32_t(nVol), maps.cdata(), uint64_t(maps.size()));
            }
            _sentNvdbMeta = meta;
            _sentNvdbMaps = maps;
        } else if (_sentNvdb.Clear()) {
            rt_set_nanovdb_volumes(_rt, nullptr, 0, nullptr, 0);
            _sentNvdbMeta = VtArray<float>();
            _sentNvdbMaps = kNoBytes;
        }
    }

    rt_set_idle_refine(_rt, (interactive && idleRefine) ? 1 : 0);

    // Luna viewport shading, rostrum:rt:view_mode ("solid" | "wireframe" | "material" | "rendered"; string or
    // token). Outside "rendered", rt_render_interactive draws Luna Raster and the BLAS / TLAS wait. Absent or
    // unknown: rendered (the path tracer) where the engine traces (hardware or soft RT), else the material preview.
    // Final (non-interactive) renders always trace.
    bool const tracesHere = engineHasRt && !_delegate->SettingBool("rostrum:rt:plain", false);
    int32_t viewMode = tracesHere ? RT_VIEW_RENDERED : RT_VIEW_MATERIAL;
    if (int32_t const asked = _AskedViewMode(); asked >= 0) viewMode = asked;
    rt_set_view_mode(_rt, viewMode);
    // Live viewport AI denoise, rostrum:rt:viewport_dlss ("auto" | "quality" | "dlaa" | "off"; string or token;
    // absent or unknown: auto): DLSS 4.5 Ray Reconstruction on an RTX GPU, else SVGF + OIDN (the engine falls back
    // by itself). Whether it can is asked in Rendered only (the first ask loads NVIDIA NGX) and published as
    // GetRenderStats' rostrum:rt:supportsDlssRr.
    if (interactive && viewMode == RT_VIEW_RENDERED && tracesHere) {
        int32_t dlssMode = RT_VIEWPORT_DLSS_AUTO;
        if (VtValue const *dv = _delegate->SettingValue("rostrum:rt:viewport_dlss")) {
            std::string dlssText;
            if (dv->IsHolding<std::string>()) dlssText = dv->UncheckedGet<std::string>();
            else if (dv->IsHolding<TfToken>()) dlssText = dv->UncheckedGet<TfToken>().GetString();
            int32_t const parsed = dlssText.empty() ? -1 : rt_viewport_dlss_from_str(dlssText.c_str());
            if (parsed >= 0) dlssMode = parsed;
        }
        rt_set_viewport_dlss(_rt, dlssMode);
        _delegate->SetSupportsDlssRr(rt_engine_supports_dlss_rr(_rt));
    }
    if (viewMode != RT_VIEW_RENDERED) {
        uint32_t rasterFlags = 0u;
        if (_delegate->SettingBool("rostrum:rt:xray", false)) rasterFlags |= RT_RASTER_XRAY;
        if (_delegate->SettingBool("rostrum:rt:cavity", false)) rasterFlags |= RT_RASTER_CAVITY;
        if (_delegate->SettingBool("rostrum:rt:wire_overlay", false)) rasterFlags |= RT_RASTER_WIRE_OVERLAY;
        if (_delegate->SettingBool("rostrum:rt:textured", true)) rasterFlags |= RT_RASTER_TEXTURED;
        if (_delegate->SettingBool("rostrum:rt:single_color", false)) rasterFlags |= RT_RASTER_SINGLE_COLOR;
        if (_delegate->SettingBool("rostrum:rt:reflections", true)) rasterFlags |= RT_RASTER_REFLECT;
        if (_delegate->SettingBool("rostrum:rt:flipped", false)) rasterFlags |= RT_RASTER_FLIPPED;
        if (_delegate->SettingBool("rostrum:rt:flat", false)) rasterFlags |= RT_RASTER_FLAT;
        // Solid's MatCap (rostrum:rt:matcap, a picture file; "" or one that can't be read: the studio light)
        {
            std::set<uint32_t> held;
            uint32_t matcap = RT_TEX_NONE;
            if (VtValue const *v = _delegate->SettingValue("rostrum:rt:matcap");
                viewMode == RT_VIEW_SOLID && v && v->IsHolding<std::string>()) {
                _texCollect = &held;
                matcap = _LoadTexture2D(v->UncheckedGet<std::string>(), true);
                _texCollect = nullptr;
                _delegate->SetMatcapUnread(matcap == RT_TEX_NONE ? v->UncheckedGet<std::string>() : std::string());
            }
            rt_set_raster_matcap(_rt, matcap);
            if (viewMode == RT_VIEW_SOLID && held != _matcapTexIds) {  // (kept through Material: a flip back loads nothing)
                _matcapTexIds.swap(held);
                _ReleaseUnusedTextures();
            }
        }
        // the items shown In front (rostrum:rt:front), with what each holds; of a mesh several share, theirs alone
        {
            SdfPathVector front;
            if (VtValue const *v = _delegate->SettingValue("rostrum:rt:front"); v && v->IsHolding<SdfPathVector>())
                front = v->UncheckedGet<SdfPathVector>();
            std::vector<uint32_t> ids;
            std::vector<RtHiddenPlace> places;
            _ObjectsUnder(front, &ids, &places);
            rt_set_raster_front(_rt, ids.empty() ? nullptr : ids.data(), uint32_t(ids.size()),
                                places.empty() ? nullptr : places.data(), uint32_t(places.size()));
        }
        GfVec4f wireRgba;
        GfVec3f clayRgb;
        float const *wireP = nullptr;
        float const *clayP = nullptr;
        if (VtValue const *v = _delegate->SettingValue("rostrum:rt:wire_color"); v && v->IsHolding<GfVec4f>()) {
            wireRgba = v->UncheckedGet<GfVec4f>();
            wireP = wireRgba.data();
        }
        if (VtValue const *v = _delegate->SettingValue("rostrum:rt:clay_color"); v && v->IsHolding<GfVec3f>()) {
            clayRgb = v->UncheckedGet<GfVec3f>();
            clayP = clayRgb.data();
        }
        rt_set_raster_options(_rt, rasterFlags,
                              _delegate->SettingFloat("rostrum:rt:xray_alpha", 0.5f),
                              _delegate->SettingFloat("rostrum:rt:wire_width", 1.0f),
                              _delegate->SettingFloat("rostrum:rt:cavity_strength", 1.0f),
                              _delegate->SettingFloat("rostrum:rt:rim_strength", 1.0f),
                              wireP, clayP);
        rt_set_raster_look(_rt,
                           _delegate->SettingFloat("rostrum:rt:ibl_strength", 1.0f),
                           _delegate->SettingFloat("rostrum:rt:hair_width", 1.0f),
                           _delegate->SettingFloat("rostrum:rt:volume_grid", 0.35f));
        // smooth edges (the view's `taa`, Core: 8 on, 1 off): a picture read back is that many frames a sub-pixel
        // apart, averaged; the window's shared picture gathers them over the pictures of a still camera, counted by
        // Core (rostrum:rt:raster_picture: 0 the first, -1 moving). Absent: one frame
        rt_set_raster_samples(_rt, uint32_t(std::max(1, _delegate->SettingInt("rostrum:rt:raster_samples", 1))),
                              int32_t(_delegate->SettingInt("rostrum:rt:raster_picture", 0)));
    }
    // the clipping region (the view's Alt+B, a camera's own planes; Hydra's camera clip planes, in the camera's space):
    // turned into the world here, so a pick through another camera cuts where the picture does
    {
        std::vector<float> clip;
        GfMatrix4d const &toCam = slice.toView;
        for (GfVec4d const &q : state->GetClipPlanes()) {
            // Gf's points are rows (camera = world * toCam): the world plane is toCam * q
            for (int i = 0; i < 4; ++i)
                clip.push_back(float(toCam[i][0] * q[0] + toCam[i][1] * q[1] + toCam[i][2] * q[2] + toCam[i][3] * q[3]));
        }
        rt_set_clip_planes(_rt, clip.empty() ? nullptr : clip.data(), uint32_t(clip.size() / 4));
    }
    // the decals in every view: Raster's deferred pass and the path tracer's (decals.slang) read the same set
    _SyncRasterDecals();

    // The window's native Qt RHI view (Vulkan / Metal, no OpenGL): Luna's picture handed over as it is (_ExecuteRhi)
    bool const directRhi = interactive && _delegate->SettingBool("rostrum:rt:direct_rhi", false);
    // the window's view only: an agent's look and every render wait for the kernels they need
    rt_set_no_wait(_rt, directRhi && _delegate->SettingBool("rostrum:rt:no_wait", false) ? 1 : 0);
    rt_set_picture_shown(_rt, directRhi && _delegate->SettingBool("rostrum:rt:picture_shown", false) ? 1 : 0);
    rt_set_beside(_rt, directRhi && _delegate->SettingBool("rostrum:rt:rendered_beside", false) ? 1 : 0,
                  directRhi && _delegate->SettingBool("rostrum:rt:material_beside", false) ? 1 : 0);
    // (every other picture is of one size, and a render needs the room)
    rt_set_view_size(_rt, directRhi ? uint32_t(std::max(0, _delegate->SettingInt("rostrum:rt:view_width", 0))) : 0u,
                     directRhi ? uint32_t(std::max(0, _delegate->SettingInt("rostrum:rt:view_height", 0))) : 0u);
    rt_set_watch(_rt, directRhi ? nullptr : _Watch());
    if (directRhi) {
        _ExecuteRhi(w, h, viewF, projF, enableGi, enableSvgf, resetAccum);
        publishTimings();
        color->SetConverged(true);
        if (depth) depth->SetConverged(true);
        return true;
    }
    _delegate->SetRhiFrame(VtDictionary());  // no native view picture from this pass

    bool const skipReadback = !interactive && (!slice.last || _delegate->SettingBool("rostrum:rt:skip_readback", false));
    if (skipReadback) {
        int ok = rt_render_frame(_rt, w, h, viewF.GetArray(), projF.GetArray(),
                                 uint32_t(spp), uint32_t(bounces), 0, resetAccum ? 1 : 0,
                                 nullptr, nullptr);
        publishTimings();
        if (!ok) TF_RUNTIME_ERROR("Rostrum Fast RT: motion-blur slice dispatch failed");
        color->SetConverged(true);
        if (depth) depth->SetConverged(true);
        return ok != 0;
    }

    // Fast zero-intermediate-buffer path when Hydra AOVs are Float32Vec4 + Float32 (the standard Rostrum3D path!)
    HdFormat fmt = color->GetFormat();
    bool const directColor = (fmt == HdFormatFloat32Vec4);
    bool const directDepth = (depth && depth->GetFormat() == HdFormatFloat32 && depth->GetWidth() == w && depth->GetHeight() == h);

    std::vector<float> tmpRgba;
    std::vector<float> tmpDep;
    float *colorDst = directColor ? static_cast<float *>(color->Map()) : (tmpRgba.assign(size_t(w) * h * 4, 0.0f), tmpRgba.data());
    float *depthDst = directDepth ? static_cast<float *>(depth->Map()) : nullptr;

    int ok = 0;
    if (interactive) {
        if (_outlineSent) {  // (the window's own pictures alone have one)
            rt_set_outline(_rt, nullptr, 0);
            _outlineSent.reset();
        }
        ok = rt_render_interactive(_rt, w, h, viewF.GetArray(), projF.GetArray(),
                                   enableGi ? 1 : 0, enableSvgf ? 1 : 0, resetAccum ? 1 : 0,
                                   colorDst, depthDst);
    } else {
        ok = rt_render_frame(_rt, w, h, viewF.GetArray(), projF.GetArray(),
                             uint32_t(spp), uint32_t(bounces), denoise ? 1 : 0, resetAccum ? 1 : 0,
                             colorDst, depthDst);
        _delegate->SetProgress(double(rt_get_progress(_rt)));
    }
    publishTimings();
    auto t2 = std::chrono::steady_clock::now();
    static bool const kProf = [] {
        char *buf = nullptr;
        size_t len = 0;
        bool on = (_dupenv_s(&buf, &len, "ROSTRUM_RT_PROFILE") == 0 && buf != nullptr);
        std::free(buf);
        return on;
    }();
    if (kProf) {
        double syncMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double gpuMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
        std::fprintf(stderr, "[rostrum-rt-prof] %s %ux%u sync=%.2fms gpu=%.2fms\n",
                     interactive ? "LIVE" : "QUICK", w, h, syncMs, gpuMs);
        std::fflush(stderr);
    }
    if (!ok) {
        if (directColor) color->Unmap();
        if (directDepth) depth->Unmap();
        uint8_t why[1024] = {};
        rt_last_refusal(why, uint32_t(sizeof(why)));
        TF_RUNTIME_ERROR("%s (%s)", rt_failed_for_memory()
                                        ? "the scene needs more graphics memory than this card has free: use smaller "
                                          "pictures or fewer faces, or close other programs"
                                        : "Rostrum Fast RT: render dispatch failed",
                         reinterpret_cast<char const *>(why));
        return false;
    }

    if (directColor) {
        color->Unmap();
    } else {
        void *dst = color->Map();
        if (fmt == HdFormatFloat16Vec4) {
            auto *out = static_cast<GfHalf *>(dst);
            for (size_t i = 0; i < tmpRgba.size(); ++i) out[i] = GfHalf(tmpRgba[i]);
        } else if (fmt == HdFormatUNorm8Vec4) {
            auto *out = static_cast<uint8_t *>(dst);
            for (size_t i = 0; i < tmpRgba.size(); ++i)
                out[i] = uint8_t(std::clamp(tmpRgba[i], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
        color->Unmap();
    }
    color->SetConverged(true);

    if (directDepth) {
        if (!interactive && (aovMask & (1u << RT_AOV_PRIM_DEPTH_SC)) != 0u) {
            std::vector<float> pds(size_t(w) * h * 4, 0.0f);
            if (rt_read_aov(_rt, RT_AOV_PRIM_DEPTH_SC, pds.data(), 4)) {
                for (size_t i = 0; i < size_t(w) * h; ++i) depthDst[i] = pds[i * 4 + 2];
            }
        }
        depth->Unmap();
        depth->SetConverged(true);
    }

    // Luna Raster ids straight from its pick target (same pixels, rows bottom-up as the colour): primId through
    // _objMeta, instanceId = instance within the mesh, elementId = Hydra's face (rt_set_mesh_face_map, from
    // mesh.cpp's faceOfTri; -1 past the table).
    if (interactive && viewMode != RT_VIEW_RENDERED && !extraAovs.empty()) {
        size_t const pxCount = size_t(w) * h;
        std::vector<uint32_t> ids;
        for (HdRenderPassAovBinding const &b : extraAovs) {
            std::string const &n = b.aovName.GetString();
            bool const isPrim = n == "primId";
            bool const isInst = n == "instanceId";
            bool const isElem = n == "elementId";
            if (!isPrim && !isInst && !isElem) continue;
            auto *rb = static_cast<HdRostrumRTRenderBuffer *>(b.renderBuffer);
            if (!rb || rb->GetWidth() != w || rb->GetHeight() != h || rb->GetFormat() != HdFormatInt32) continue;
            if (ids.empty()) {
                ids.assign(pxCount * 4, RT_PICK_NONE);
                if (!rt_pick_region(_rt, 0, 0, w, h, ids.data(), nullptr))
                    std::fill(ids.begin(), ids.end(), RT_PICK_NONE);
            }
            auto *iDst = static_cast<int32_t *>(rb->Map());
            if (!iDst) continue;
            for (size_t i = 0; i < pxCount; ++i) {
                uint32_t const oid = ids[i * 4];
                int32_t v = -1;
                if (oid != RT_PICK_NONE) {
                    if (isPrim) {
                        auto it = _objMeta.find(oid & RT_PICK_ID_MASK);
                        if (it != _objMeta.end()) v = it->second.hydraPrimId;
                    } else {
                        v = int32_t(ids[i * 4 + (isInst ? 1 : 2)]);
                    }
                }
                iDst[i] = v;
            }
            rb->Unmap();
            rb->SetConverged(true);
        }
    }

    if (!interactive && !extraAovs.empty()) {
        size_t const pxCount = size_t(w) * h;
        std::vector<float> pds;
        if ((aovMask & (1u << RT_AOV_PRIM_DEPTH_SC)) != 0u) {
            pds.resize(pxCount * 4, 0.0f);
            if (!rt_read_aov(_rt, RT_AOV_PRIM_DEPTH_SC, pds.data(), 4)) pds.clear();
        }
        std::vector<float> cRaw[3];
        if ((aovMask & (1u << RT_AOV_CRYPTO0)) != 0u) {
            for (int l = 0; l < 3; ++l) {
                cRaw[l].resize(pxCount * 4, 0.0f);
                if (!rt_read_aov(_rt, RT_AOV_CRYPTO0 + uint32_t(l), cRaw[l].data(), 4)) cRaw[l].clear();
            }
        }

        // What each id of the id passes is: an object, or an item of a shape several share, which goes by its instance's
        // own scene prim (ObjMeta::places).
        struct Shown {
            int32_t prim = -1, place = -1;
            float object = 0.0f, material = 0.0f, asset = 0.0f;  // Cryptomatte's names of it, hashed
        };
        std::unordered_map<uint32_t, Shown> objects;
        std::vector<Shown> items;  // by number
        if (!pds.empty() || !cRaw[0].empty()) {
            bool const names = !cRaw[0].empty();
            auto const hash = [](std::string const &s) { return CryptoHashToFloat(Murmur3_32(s)); };
            objects.reserve(_objMeta.size());
            for (auto const &[oid, meta] : _objMeta) {
                Shown &s = objects[oid];
                s.prim = meta.hydraPrimId;
                if (!names) continue;
                s.object = hash(meta.meshPath.GetString());
                s.material = meta.materialPath.IsEmpty() ? 0.0f : hash(meta.materialPath.GetString());
                s.asset = hash(CryptoAssetName(meta.meshPath));
            }
            std::vector<uint32_t> of(size_t(rt_shown_items(_rt, nullptr, 0)) * 2);
            items.resize(rt_shown_items(_rt, of.data(), uint32_t(of.size() / 2)));
            for (size_t k = 0; k < items.size(); ++k) {
                auto const meta = _objMeta.find(of[k * 2]);
                if (meta == _objMeta.end()) continue;
                Shown &s = items[k] = objects[of[k * 2]];
                uint32_t const place = of[k * 2 + 1];
                s.place = int32_t(place);
                SdfPathVector const &places = meta->second.places;
                if (!names || place >= places.size() || places[place].IsEmpty()) continue;
                s.object = hash(places[place].GetString());
                s.asset = hash(CryptoAssetName(places[place]));
            }
        }
        auto const shownOf = [&](uint32_t id) -> Shown const * {
            if (id == UINT32_MAX) return nullptr;
            if ((id & RT_SHOWN_OBJECT) == 0u) return id < items.size() ? &items[id] : nullptr;
            auto const it = objects.find(id & ~RT_SHOWN_OBJECT);
            return it == objects.end() ? nullptr : &it->second;
        };

        for (HdRenderPassAovBinding const &b : extraAovs) {
            auto *rb = static_cast<HdRostrumRTRenderBuffer *>(b.renderBuffer);
            if (!rb || rb->GetWidth() != w || rb->GetHeight() != h) continue;
            std::string const &n = b.aovName.GetString();
            void *dst = rb->Map();
            if (!dst) continue;
            auto *fDst = static_cast<float *>(dst);

            if ((n == "primId" || n == "instanceId") && rb->GetFormat() == HdFormatInt32) {
                auto *iDst = static_cast<int32_t *>(dst);
                bool const prims = n == "primId";
                for (size_t i = 0; i < pxCount; ++i) {
                    iDst[i] = -1;
                    if (pds.empty()) continue;
                    uint32_t id = 0;
                    std::memcpy(&id, &pds[i * 4], 4);
                    if (Shown const *s = shownOf(id)) iDst[i] = prims ? s->prim : s->place;
                }
            } else if (n == "shadowCatcher") {
                for (size_t i = 0; i < pxCount; ++i) {
                    float v = pds.empty() ? 1.0f : pds[i * 4 + 3];
                    fDst[i * 3 + 0] = v;
                    fDst[i * 3 + 1] = v;
                    fDst[i * 3 + 2] = v;
                }
            } else if (n.rfind("Crypto", 0) == 0 && cRaw[0].size() == pxCount * 4) {
                bool const isMat = n.rfind("CryptoMaterial", 0) == 0;
                bool const isAsset = n.rfind("CryptoAsset", 0) == 0;
                int layer = 0;
                if (n.size() >= 2 && n.substr(n.size() - 2) == "01") layer = 1;
                else if (n.size() >= 2 && n.substr(n.size() - 2) == "02") layer = 2;

                for (size_t i = 0; i < pxCount; ++i) {
                    std::array<std::pair<float, float>, 6> ranks{};
                    int used = 0;
                    for (int r = 0; r < 6; ++r) {
                        uint32_t cid = 0;
                        std::memcpy(&cid, &cRaw[r / 2][i * 4 + (r % 2) * 2], 4);
                        float cw = cRaw[r / 2][i * 4 + (r % 2) * 2 + 1];
                        if (cid == 0u || !(cw > 0.0f)) continue;
                        Shown const *of = shownOf(cid - 1u);
                        float const hVal = !of ? 0.0f : isMat ? of->material : (isAsset ? of->asset : of->object);
                        if (hVal == 0.0f) continue;
                        int k = 0;
                        while (k < used && ranks[k].first != hVal) ++k;
                        if (k == used && used < 6) ranks[used++] = {hVal, 0.0f};
                        if (k < used) ranks[k].second += cw;
                    }
                    std::sort(ranks.begin(), ranks.begin() + used,
                              [](auto const &a, auto const &b) { return a.second > b.second; });
                    for (int p = 0; p < 2; ++p) {
                        int idxR = layer * 2 + p;
                        fDst[i * 4 + p * 2 + 0] = (idxR < used) ? ranks[idxR].first : 0.0f;
                        fDst[i * 4 + p * 2 + 1] = (idxR < used) ? ranks[idxR].second : 0.0f;
                    }
                }
            } else {
                uint32_t aovId = UINT32_MAX;
                uint32_t fpp = uint32_t(HdGetComponentCount(rb->GetFormat()));
                if (n == "diffuse") aovId = RT_AOV_BUILTIN_DIFFUSE;
                else if (n == "glossy") aovId = RT_AOV_BUILTIN_GLOSSY;
                else if (n == "albedo" || n == "denoisingAlbedo") aovId = RT_AOV_BUILTIN_ALBEDO;
                else if (n == "normal" || n == "denoisingNormal") aovId = RT_AOV_BUILTIN_NORMAL;
                else if (n == "transmission") aovId = RT_AOV_TRANS;
                else if (n == "emission") aovId = RT_AOV_EMIT;
                else if (n == "background") aovId = RT_AOV_BG;
                else if (n == "volume") aovId = RT_AOV_VOL;
                else if (n == "diffuseDirect") aovId = RT_AOV_DIFF_DIRECT;
                else if (n == "position") aovId = RT_AOV_POS;
                else if (n == "uv") aovId = RT_AOV_UV;
                else if (n == "ao") aovId = RT_AOV_AO;
                else if (n == "motion") aovId = RT_AOV_MOTION;
                else if (n.rfind("lightgroup:", 0) == 0) {
                    auto const it = _lightGroupSlots.find(LightGroupOf(n));
                    aovId = it != _lightGroupSlots.end() ? RT_AOV_EXTRA + it->second : RT_AOV_LG_REST;
                } else if (n.compare(0, 4, "aov:") == 0) {
                    auto const it = std::find(_askedPasses.begin(), _askedPasses.end(), n.substr(4));
                    if (it != _askedPasses.end())
                        aovId = RT_AOV_EXTRA + uint32_t(_askedGroups.size()) + uint32_t(it - _askedPasses.begin());
                }
                if (aovId != UINT32_MAX) {
                    rt_read_aov(_rt, aovId, fDst, fpp);
                } else {
                    std::memset(dst, 0, pxCount * HdDataSizeOfFormat(rb->GetFormat()));
                }
            }
            rb->Unmap();
            rb->SetConverged(true);
        }
    }
    return true;
}

PXR_NAMESPACE_CLOSE_SCOPE
