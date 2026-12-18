// A mesh's faces in materials of their own (USD GeomSubsets of family materialBind: an editable mesh's faceMaterials,
// a tree's leaves, an import's per-face materials) drawn by Luna as one mesh per material, as Storm and Cycles draw
// each subset with its own material. Standalone (no USD): hydra/tests/mesh_parts_test.cpp.
//
// Part 0 is the faces in the mesh's own material (no subset names them); part k is the k-th distinct subset
// material. A face named by several subsets takes the last (a materialBind family is a partition, so it never is).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace rostrum_parts {

// Per face: its part. `subsets`: (part, the faces it names); faces out of range are left out.
inline std::vector<uint32_t> FacePart(size_t faces, std::vector<std::pair<uint32_t, std::vector<int>>> const &subsets)
{
    std::vector<uint32_t> part(faces, 0u);
    for (auto const &[k, list] : subsets)
        for (int f : list)
            if (f >= 0 && size_t(f) < faces) part[size_t(f)] = k;
    return part;
}

// One part's triangles: `verts` the welded vertices it uses (indices into the whole mesh's, in first use order),
// `indices` its triangles' corners into `verts`, `tris` its triangles (into the whole mesh's, in order).
struct Part {
    uint32_t key = 0;
    std::vector<uint32_t> tris;
    std::vector<uint32_t> verts;
    std::vector<uint32_t> indices;
};

// The mesh's triangles (`indices`, 3 a triangle; `faceOfTri` the face of each) split by `facePart`, parts in key
// order, empty parts left out. A triangle whose face has no entry is in part 0.
inline std::vector<Part> Split(std::vector<uint32_t> const &faceOfTri, std::vector<uint32_t> const &indices,
                               std::vector<uint32_t> const &facePart)
{
    size_t const tris = std::min(faceOfTri.size(), indices.size() / 3);
    uint32_t most = 0;
    for (uint32_t k : facePart) most = k > most ? k : most;
    std::vector<Part> all(size_t(most) + 1);
    std::vector<std::unordered_map<uint32_t, uint32_t>> remap(all.size());
    for (size_t t = 0; t < tris; ++t) {
        size_t const f = faceOfTri[t];
        uint32_t const k = f < facePart.size() ? facePart[f] : 0u;
        Part &p = all[k];
        p.tris.push_back(uint32_t(t));
        for (size_t c = 0; c < 3; ++c) {
            uint32_t const v = indices[3 * t + c];
            auto [it, fresh] = remap[k].try_emplace(v, uint32_t(p.verts.size()));
            if (fresh) p.verts.push_back(v);
            p.indices.push_back(it->second);
        }
    }
    std::vector<Part> out;
    for (size_t k = 0; k < all.size(); ++k) {
        if (all[k].tris.empty()) continue;
        all[k].key = uint32_t(k);
        out.push_back(std::move(all[k]));
    }
    return out;
}

// Whether `parts` asks for more than the one mesh in its own material.
inline bool Splits(std::vector<Part> const &parts)
{
    return parts.size() > 1 || (parts.size() == 1 && parts[0].key != 0);
}

}  // namespace rostrum_parts
