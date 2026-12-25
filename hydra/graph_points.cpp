// What a material's graph gives at points of a surface, for the core (core/src/graph_texels.cpp: what a fill of another
// material is painted with): found by name in this module. No renderer and no card; any thread, one graph on one at a time.
#include "heights.h"
#include "prims.h"

#include <memory>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {
struct Points {
    RtMaterialData::DisplacementGraph graph;
    GfVec3f plain{0.0f};
    HeightPictures pictures;
    std::unique_ptr<GraphHeights> at;  // of `graph`: none, and it is `plain` everywhere
};
}  // namespace

// `network`: a HdMaterialNetwork whose surface is an Emission of the graph's value (materials.cpp bake_view); it may go once
// this returns. `srgb`: a picture that doesn't say what it holds is a colour. Null: it can't be read.
extern "C" __declspec(dllexport) void *rostrum_graph_open(void const *network, int srgb)
{
    if (!network) return nullptr;
    try {
        auto of = std::make_unique<Points>();
        if (!RtEmissionGraph(*static_cast<HdMaterialNetwork const *>(network), srgb != 0, of->graph, of->plain)) return nullptr;
        if (!of->graph.nodes.empty()) {
            of->at = std::make_unique<GraphHeights>(of->graph);
            for (SvmTexRef const &p : of->graph.pictures) of->at->pictures.emplace(size_t(p.nodeIdx), of->pictures.TilesOf(p.path, true, p.srgb));
        }
        return of.release();
    } catch (...) {
        return nullptr;
    }
}

// Its colour at `n` points, `from` 8 numbers each (place, normal, u, v), into `out`, 3 each. 0: it couldn't.
extern "C" __declspec(dllexport) int rostrum_graph_at(void *graph, size_t n, float const *from, float *out)
{
    if (!graph || (n && (!from || !out))) return 0;
    try {
        Points const &of = *static_cast<Points const *>(graph);
        if (!of.at) {
            for (size_t i = 0; i < n; ++i)
                for (int k = 0; k < 3; ++k) out[i * 3 + k] = of.plain[k];
            return 1;
        }
        auto const got = of.at->At(n, [from](size_t i) {
            RtHostVertex v;
            float const *p = from + i * 8;
            for (int k = 0; k < 3; ++k) v.pos[k] = p[k], v.normal[k] = p[3 + k];
            for (int k = 0; k < 2; ++k) v.uv[k] = v.uv1[k] = p[6 + k];
            return v;
        });
        for (size_t i = 0; i < n; ++i) out[i * 3] = got[i].x, out[i * 3 + 1] = got[i].y, out[i * 3 + 2] = got[i].z;
        return 1;
    } catch (...) {
        return 0;
    }
}

extern "C" __declspec(dllexport) void rostrum_graph_close(void *graph) { delete static_cast<Points *>(graph); }
