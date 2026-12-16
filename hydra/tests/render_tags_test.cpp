// render_tags.h standalone (T-21: guide-purpose prims never in a Luna render): cmake -DHDRT_BUILD_TESTS=ON ... && ctest
#include "render_tags.h"

#include <cstdio>
#include <cstdlib>
#include <string>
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
    using namespace rostrum_tags;
    using Tags = std::vector<std::string>;
    // UsdImagingGLEngine's tags: a render (showGuides off) and the live view (showGuides on)
    Tags const render{"geometry", "proxy"};
    Tags const view{"geometry", "guide", "proxy"};
    check(!ShowsGuides(render), "a render's tags leave guide out");
    check(ShowsGuides(view), "the view's tags list guide");
    check(!ShowsGuides(Tags{}), "no tags: no guides (a render is the safe reading)");
    // a decal's projection cage (purpose guide): never in a render, a handle in the view
    check(!MeshDrawn(true, true, ShowsGuides(render)), "guide cage not in a render");
    check(MeshDrawn(true, true, ShowsGuides(view)), "guide cage shown in the view");
    // ordinary geometry (default / render / proxy purpose): drawn either way; hidden stays hidden
    check(MeshDrawn(true, false, false) && MeshDrawn(true, false, true), "geometry always drawn");
    check(!MeshDrawn(false, false, true) && !MeshDrawn(false, true, true), "invisible never drawn");
    if (failures) return EXIT_FAILURE;
    std::printf("render_tags_test: ok\n");
    return EXIT_SUCCESS;
}
