// Pictures and node graphs worked out on the processor at points of a surface: a true displacement's (renderPass.cpp), and
// what a clay's or a mesh's paint is filled with (delegate.cpp _Graph).
#pragma once

#include "scene.h"
#include "svm_cpu.h"

#include <pxr/base/gf/half.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/imaging/hio/image.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <system_error>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

PXR_NAMESPACE_OPEN_SCOPE

struct FloatHeightImage {
    int width = 0;
    int height = 0;
    std::vector<float> pixels;  // a height a pixel; or in colour: all its reds, greens, blues, then its alphas
};

// `plane`: which of the picture's planes (FloatHeightImage)
inline float SampleHeightBilinear(int w, int h, std::vector<float> const &pixels, float u, float v, size_t plane = 0)
{
    if (w <= 0 || h <= 0 || pixels.size() < (plane + 1) * size_t(w) * size_t(h)) return 0.5f;
    float const *pix = pixels.data() + plane * size_t(w) * size_t(h);
    float fu = u - std::floor(u);
    float fv = v - std::floor(v);
    float x = fu * float(w) - 0.5f;
    float y = fv * float(h) - 0.5f;
    int x0 = int(std::floor(x));
    int y0 = int(std::floor(y));
    float tx = x - float(x0);
    float ty = y - float(y0);
    auto wrap = [](int i, int n) { int r = i % n; return r < 0 ? r + n : r; };
    int ix0 = wrap(x0, w), ix1 = wrap(x0 + 1, w);
    int iy0 = wrap(y0, h), iy1 = wrap(y0 + 1, h);
    float c00 = pix[size_t(iy0) * w + ix0];
    float c10 = pix[size_t(iy0) * w + ix1];
    float c01 = pix[size_t(iy1) * w + ix0];
    float c11 = pix[size_t(iy1) * w + ix1];
    float c0 = c00 + (c10 - c00) * tx;
    float c1 = c01 + (c11 - c01) * tx;
    return c0 + (c1 - c0) * ty;
}

// The displacement height images, one per UDIM tile (a plain image: one, tile 1001). A UV samples its own tile's
// image inside the tile (engine/src/udim.rs numbering: 1001 + floor(u) + 10 floor(v)); a UV with no tile, or a
// single image, samples the first image wrapped, as a plain image always did.
struct UdimHeights {
    struct Tile {
        uint32_t tile = 1001;
        int w = 0;
        int h = 0;
        std::vector<float> const *pix = nullptr;
    };
    std::vector<Tile> tiles;  // the first = the fallback (the lowest tile)

    float Sample(float u, float v, size_t plane = 0) const
    {
        if (tiles.empty()) return 0.5f;
        if (tiles.size() > 1) {
            float const tx = std::floor(u), ty = std::floor(v);
            if (tx >= 0.0f && tx < 10.0f && ty >= 0.0f && ty < 10.0f) {
                uint32_t const tile = 1001u + uint32_t(tx) + 10u * uint32_t(ty);
                for (Tile const &t : tiles) {
                    if (t.tile == tile) return SampleHeightBilinear(t.w, t.h, *t.pix, u - tx, v - ty, plane);
                }
            }
        }
        Tile const &f = tiles.front();
        return SampleHeightBilinear(f.w, f.h, *f.pix, u, v, plane);
    }
};

// (FNV-1a, 64 bits: what an Attribute node looks a primvar up by)
inline uint64_t PrimvarHash(std::string const &name)
{
    uint64_t h = 0xcbf29ce484222325ULL;
    for (unsigned char ch : name) {
        h ^= uint64_t(ch);
        h *= 0x0100000001b3ULL;
    }
    return h;
}

// One of a mesh's attributes (RtMeshData::customPrimvars, or its islands' numbers) at the points of what is made of the mesh:
// a value a vertex, or (`face`) one a triangle.
struct CarriedValues {
    uint64_t hash = 0;
    uint32_t components = 1;
    bool face = false;
    std::vector<rostrum_heights::V4> each;
};

// Whether one of a graph's steps reads the attribute of that name's hash.
inline bool ReadsAttribute(RtMaterialData::DisplacementGraph const &g, uint64_t hash)
{
    return std::any_of(g.nodes.begin(), g.nodes.end(), [&](RtSvmNode const &s) {
        return s.op[0] == SVM_ATTRIBUTE && s.op[3] == uint32_t(hash) && rostrum_heights::Bits(s.p0[0]) == uint32_t(hash >> 32);
    });
}

// The graph wired to a displacement (RtMaterialData::displacementGraph) at a mesh's own points.
struct GraphHeights {
    rostrum_heights::Program program;
    rostrum_heights::Item item;
    std::unordered_map<size_t, UdimHeights> pictures;  // each picture step's, in colour
    std::vector<std::tuple<uint64_t, uint32_t, rostrum_heights::V4>> attributes;  // those one value of which is the whole mesh's
    GfVec3f color{1.0f};

    GraphHeights(RtMaterialData::DisplacementGraph const &g, RtMeshData const &m, GfMatrix4d const &world, uint32_t number, uint32_t material)
        : program{g.nodes, g.data, {}}, color(m.displayColor)
    {
        GfMatrix4d const back = world.GetInverse();
        for (int r = 0; r < 3; ++r) {  // (USD's points are rows)
            item.row[r] = {float(world[0][r]), float(world[1][r]), float(world[2][r]), float(world[3][r])};
            item.back[r] = {float(back[0][r]), float(back[1][r]), float(back[2][r]), float(back[3][r])};
        }
        item.place = {item.row[0].w, item.row[1].w, item.row[2].w};
        item.number = float(number), item.material = float(material);
        for (auto const &cp : m.customPrimvars)
            if (cp.domain == RT_PRIMVAR_CONSTANT && cp.dataF4.size() >= 4)
                attributes.emplace_back(PrimvarHash(cp.name), cp.components, rostrum_heights::V4{cp.dataF4[0], cp.dataF4[1], cp.dataF4[2], cp.dataF4[3]});
        item.attribute = [this](size_t, uint32_t lo, uint32_t hi, uint32_t &components) -> rostrum_heights::V4 const * {
            for (auto const &[hash, n, value] : attributes) {
                if (uint32_t(hash) != lo || uint32_t(hash >> 32) != hi) continue;
                components = n;
                return &value;
            }
            return nullptr;
        };
        program.picture = [this](size_t at, float u, float v) {
            auto const found = pictures.find(at);
            if (found == pictures.end() || found->second.tiles.empty()) return rostrum_heights::V4{0.8f, 0.0f, 0.8f, 1.0f};  // (none there, as the shader)
            UdimHeights const &p = found->second;
            return rostrum_heights::V4{p.Sample(u, v, 0), p.Sample(u, v, 1), p.Sample(u, v, 2), p.Sample(u, v, 3)};
        };
    }
    // Of a surface by itself: its own space is the world's
    explicit GraphHeights(RtMaterialData::DisplacementGraph const &g) : GraphHeights(g, RtMeshData{}, GfMatrix4d(1.0), 0, 0) {}
    GraphHeights(GraphHeights const &) = delete;
    GraphHeights &operator=(GraphHeights const &) = delete;

    // The graph's value at each of `n` points. `carried`: the attributes that aren't one value, a point each; those of a
    // triangle are the three points' in a row (a soup's corners).
    std::vector<rostrum_heights::V4> At(size_t n, std::function<RtHostVertex(size_t)> const &of,
                                        std::vector<CarriedValues> const &carried = {}) const
    {
        using namespace rostrum_heights;
        std::vector<V4> out(n);
        Item here = item;
        here.attribute = [&](size_t at, uint32_t lo, uint32_t hi, uint32_t &components) -> V4 const * {
            for (CarriedValues const &c : carried) {
                size_t const k = c.face ? at / 3 : at;
                if (uint32_t(c.hash) != lo || uint32_t(c.hash >> 32) != hi || k >= c.each.size()) continue;
                components = c.components;
                return &c.each[k];
            }
            return item.attribute(at, lo, hi, components);
        };
        // (isolated: a clay's lock may be held, DisplaceClay)
        tbb::this_task_arena::isolate([&] {
            tbb::parallel_for(tbb::blocked_range<size_t>(0, n, 256), [&](tbb::blocked_range<size_t> const &some) {
                for (size_t i = some.begin(); i < some.end(); ++i) {
                    RtHostVertex const v = of(i);
                    Point p;
                    p.at = i;
                    p.local = {v.pos[0], v.pos[1], v.pos[2]};
                    p.world = Moved(item.row, p.local);
                    V3 const own{v.normal[0], v.normal[1], v.normal[2]};
                    p.normal = SafeNormalize(item.back[0].xyz() * own.x + item.back[1].xyz() * own.y + item.back[2].xyz() * own.z);
                    p.localNormal = SafeNormalize(own);
                    p.tangent = SafeNormalize(Turned(item.row, {v.tangent[0], v.tangent[1], v.tangent[2]}));
                    for (int k = 0; k < 2; ++k) p.uv[k] = v.uv[k], p.uv1[k] = v.uv1[k];
                    p.color = {v.color[0] * color[0], v.color[1] * color[1], v.color[2] * color[2], v.color[3]};
                    out[i] = program.At(p, here);
                }
            });
        });
        return out;
    }
};

// The pictures heights and graphs are read from, each decoded once.
class HeightPictures {
public:
    // Every tile of a UDIM picture (a plain one: itself as tile 1001). `rgb`: its colours too, `srgb`: which are to be decoded
    UdimHeights TilesOf(std::string const &pat, bool rgb, bool srgb)
    {
        UdimHeights heights;
        size_t up = pat.find("<UDIM>");
        if (up == std::string::npos) up = pat.find("<udim>");
        if (up == std::string::npos) {
            if (FloatHeightImage const *img = Load(pat, rgb, srgb))
                heights.tiles.push_back({1001u, img->width, img->height, &img->pixels});
            return heights;
        }
        for (uint32_t tile = 1001; tile < 1001 + kUdimTiles; ++tile) {
            std::string cand = pat;
            cand.replace(up, 6, std::to_string(tile));
            std::error_code ec;
            if (!std::filesystem::is_regular_file(std::filesystem::u8path(cand), ec)) continue;
            if (FloatHeightImage const *img = Load(cand, rgb, srgb))
                heights.tiles.push_back({tile, img->width, img->height, &img->pixels});
        }
        return heights;
    }

    void Clear() { _held.clear(); }

private:
    FloatHeightImage const *Load(std::string const &resolved, bool rgb, bool srgb)
    {
        std::string const key = !rgb ? resolved : resolved + (srgb ? "|rgb|srgb" : "|rgb");
        auto hit = _held.find(key);
        if (hit == _held.end()) {
            FloatHeightImage loaded;
            HioImageSharedPtr img = HioImage::OpenForReading(resolved);
            if (img && img->GetWidth() > 0 && img->GetHeight() > 0) {
                HioImage::StorageSpec spec;
                spec.width = img->GetWidth();
                spec.height = img->GetHeight();
                spec.format = img->GetFormat();
                spec.flipped = true; // USD UV (0,0) = bottom-left
                HioType ty = HioGetHioType(spec.format);
                int nc = HioGetComponentCount(spec.format);
                size_t bpp = HioGetDataSizeOfFormat(spec.format);
                std::vector<unsigned char> raw(size_t(spec.width) * spec.height * bpp);
                spec.data = raw.data();
                if (img->Read(spec)) {
                    loaded.width = spec.width;
                    loaded.height = spec.height;
                    size_t const count = size_t(spec.width) * spec.height;
                    loaded.pixels.resize(rgb ? 4 * count : count);
                    int useC = std::min(nc, 3);
                    bool const decode = rgb && srgb && (ty == HioTypeUnsignedByte || ty == HioTypeUnsignedShort);
                    auto value = [&](unsigned char const *p, int c, bool decode) {
                        float v = 0.0f;
                        if (ty == HioTypeFloat) v = reinterpret_cast<float const *>(p)[c];
                        else if (ty == HioTypeHalfFloat) v = float(reinterpret_cast<GfHalf const *>(p)[c]);
                        else if (ty == HioTypeUnsignedShort) v = float(reinterpret_cast<uint16_t const *>(p)[c]) / 65535.0f;
                        else if (ty == HioTypeUnsignedByte) v = float(p[c]) / 255.0f;
                        if (decode) v = v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
                        return v;
                    };
                    for (size_t i = 0; i < count; ++i) {
                        unsigned char const *p = raw.data() + i * bpp;
                        if (rgb) {
                            for (int c = 0; c < 3; ++c) loaded.pixels[size_t(c) * count + i] = useC > 0 ? value(p, nc < 3 ? 0 : c, decode) : 0.0f;
                            loaded.pixels[3 * count + i] = nc == 2 || nc == 4 ? value(p, nc - 1, false) : 1.0f;
                            continue;
                        }
                        float sum = 0.0f;
                        for (int c = 0; c < useC; ++c) sum += value(p, c, false);
                        loaded.pixels[i] = sum / float(std::max(useC, 1));
                    }
                }
            }
            hit = _held.emplace(key, std::move(loaded)).first;
        }
        return (hit->second.width > 0 && hit->second.height > 0) ? &hit->second : nullptr;
    }

    std::map<std::string, FloatHeightImage> _held;
};

PXR_NAMESPACE_CLOSE_SCOPE
