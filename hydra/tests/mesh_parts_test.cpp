// mesh_parts.h standalone (a tree's leaves drew in its bark in Luna: per-face materials were dropped):
// cmake -DHDRT_BUILD_TESTS=ON ... && ctest
#include "mesh_parts.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char *what)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
}  // namespace

int main()
{
    using namespace rostrum_parts;
    // a trunk quad (face 0: two triangles) and two leaf quads (faces 1, 2) sharing no vertices; leaves in "leaf"
    std::vector<uint32_t> const faceOfTri{0, 0, 1, 1, 2, 2};
    std::vector<uint32_t> const indices{0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7, 8, 9, 10, 8, 10, 11};
    auto const part = FacePart(3, {{1u, {1, 2}}});
    check(part == std::vector<uint32_t>({0, 1, 1}), "the leaf faces in part 1, the trunk in the mesh's own");
    auto const parts = Split(faceOfTri, indices, part);
    check(Splits(parts) && parts.size() == 2, "a trunk and leaves: two meshes");
    check(parts[0].key == 0 && parts[0].tris == std::vector<uint32_t>({0, 1}), "the trunk's triangles first");
    check(parts[0].verts == std::vector<uint32_t>({0, 1, 2, 3}) &&
              parts[0].indices == std::vector<uint32_t>({0, 1, 2, 0, 2, 3}),
          "the trunk keeps only its own vertices");
    check(parts[1].key == 1 && parts[1].tris == std::vector<uint32_t>({2, 3, 4, 5}), "the leaves' triangles");
    check(parts[1].verts.size() == 8 &&
              parts[1].indices == std::vector<uint32_t>({0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7}),
          "the leaves' corners into their own vertices");
    // a welded vertex shared across the material edge goes to both parts
    auto const shared = Split({0, 1}, {0, 1, 2, 2, 1, 3}, {0, 1});
    check(shared.size() == 2 && shared[0].verts == std::vector<uint32_t>({0, 1, 2}) &&
              shared[1].verts == std::vector<uint32_t>({2, 1, 3}) && shared[1].indices == std::vector<uint32_t>({0, 1, 2}),
          "a shared vertex in each part");
    // every face named: no part 0, the one part is not the mesh's own material
    auto const all = Split({0, 1}, {0, 1, 2, 2, 1, 3}, FacePart(2, {{1u, {0, 1}}}));
    check(Splits(all) && all.size() == 1 && all[0].key == 1, "every face in a subset: one mesh in that material");
    // no subsets with materials: the mesh as it was
    auto const plain = Split(faceOfTri, indices, FacePart(3, {}));
    check(!Splits(plain) && plain.size() == 1 && plain[0].tris.size() == 6, "no subsets: one mesh, no split");
    // a face out of range in a subset is ignored; a triangle whose face has no entry stays in part 0
    check(FacePart(2, {{2u, {5, -1, 1}}}) == std::vector<uint32_t>({0, 2}), "faces out of range left out");
    auto const unnamed = Split({0, 7}, {0, 1, 2, 3, 4, 5}, {1});
    check(unnamed.size() == 2 && unnamed[0].key == 0 && unnamed[0].tris == std::vector<uint32_t>({1}),
          "a triangle past the face table in the mesh's own material");
    if (failures) return EXIT_FAILURE;
    std::printf("mesh_parts_test: ok\n");
    return EXIT_SUCCESS;
}
