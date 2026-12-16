// T-21: which meshes a Luna render pass draws by Hydra's render tags (USD purpose), as Storm, Cycles and HdPrman do.
// Standalone (no USD): hydra/tests/render_tags_test.cpp.
//
// A mesh whose render tag is `guide` (USD purpose guide: a decal's projection cage, a sim's bounds, Change near's ball)
// is a handle: drawn only by a pass whose render tags list guide (the live view and pick, which turn
// UsdImagingGLRenderParams::showGuides on), never by a render (core hydra.cpp's final draw leaves it off). Every other
// tag (geometry, render, proxy) is drawn as before.
#pragma once

#include <string>

namespace rostrum_tags {

// Hydra's name for the guide tag (HdRenderTagTokens->guide).
inline constexpr char const *kGuide = "guide";

// Whether the pass's render tags (their names) list guide.
template <class Tags>
inline bool ShowsGuides(Tags const &tags)
{
    for (auto const &t : tags) {
        if (std::string(t) == kGuide) return true;
    }
    return false;
}

// Whether the pass draws a mesh: it is visible, and not a guide unless the pass shows guides.
inline bool MeshDrawn(bool visible, bool isGuide, bool passShowsGuides)
{
    return visible && (!isGuide || passShowsGuides);
}

}  // namespace rostrum_tags
