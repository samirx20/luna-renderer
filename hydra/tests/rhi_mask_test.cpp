// rhi_mask.h standalone: cmake -DHDRT_BUILD_TESTS=ON ... && ctest (no USD, no Vulkan)
#include "rhi_mask.h"

#include <cstdio>
#include <cstdlib>

namespace {
int failures = 0;
void check(bool ok, const char *what)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
constexpr uint32_t kNone = 0xFFFFFFFFu;
constexpr uint32_t kIdMask = 0x00FFFFFFu;
constexpr uint32_t kTagHair = 0x80000000u;
}  // namespace

int main()
{
    using namespace r3d_rt;
    // 4 pixels: nothing, object 7 (selected), object 9 with the hair tag (hovered), object 3 (neither)
    uint32_t ids[16] = {kNone, 0, 0, 0, 7, 0, 0, 0, 9 | kTagHair, 0, 0, 0, 3, 0, 0, 0};
    MaskFlags flags{{7u, uint8_t(1)}, {9u, uint8_t(2)}};
    std::vector<uint8_t> out;
    check(build_outline_mask(ids, 4, kNone, kIdMask, flags, out), "a selected pixel makes a mask");
    check(out.size() == 8, "two bytes a pixel");
    check(out[0] == 0 && out[1] == 0, "nothing drawn: 0, 0");
    check(out[2] == 1 && out[3] == mask_hash(7), "selected: flag 1 and its hash");
    check(out[4] == 2 && out[5] == mask_hash(9), "hovered through the hair tag: flag 2 and the object's hash");
    check(out[6] == 0 && out[7] == 0, "an item neither selected nor hovered: 0, 0");
    check(mask_hash(7) != 0 && mask_hash(0) != 0, "the hash byte is never 0");
    check(mask_hash(7) != mask_hash(8), "neighbouring ids hash apart");
    // nothing selected or hovered: false, all 0
    check(!build_outline_mask(ids, 4, kNone, kIdMask, MaskFlags{}, out), "no flags: no mask");
    check(out.size() == 8 && out[2] == 0, "no flags: zeros");
    // flags for objects not in the picture: false
    check(!build_outline_mask(ids, 4, kNone, kIdMask, MaskFlags{{42u, uint8_t(1)}}, out), "selection off screen: no mask");
    // both flags at once
    check(build_outline_mask(ids, 4, kNone, kIdMask, MaskFlags{{7u, uint8_t(3)}}, out) && out[2] == 3, "selected and hovered");
    if (failures) return EXIT_FAILURE;
    std::printf("rhi_mask_test: ok\n");
    return EXIT_SUCCESS;
}
