// The window's door to the pictures held while they are painted on (held_pictures.h): found by name in this module
// (window/src/paint3d/live.rs). Any thread.
#include "held_pictures.h"

#include <new>

using rostrum_held::Pictures;

// The box [x0, x1) x [y0, y1) of the w x h picture at `path` (UTF-8) is `rgba`, its rows from the top. A picture not held
// yet is held from here on, its other texels zero. 1: something changed; 0: nothing did; -1: not taken.
extern "C" __declspec(dllexport) int rostrum_held_write(char const *path, uint32_t w, uint32_t h, uint32_t x0, uint32_t y0,
                                                        uint32_t x1, uint32_t y1, uint8_t const *rgba)
{
    if (!path || !*path || !rgba || w == 0 || h == 0 || w > 16384 || h > 16384 || x0 >= x1 || y0 >= y1 || x1 > w || y1 > h)
        return -1;
    try {
        bool const changed = Pictures::Of().Make(path, w, h)->Write(x0, y0, x1, y1, rgba);
        if (changed) Pictures::Of().Told();
        return changed ? 1 : 0;
    } catch (std::bad_alloc const &) {
        return -1;
    }
}

// The picture at `path` is held no longer: its file is what is there.
extern "C" __declspec(dllexport) void rostrum_held_drop(char const *path)
{
    if (path && *path) Pictures::Of().Drop(path);
}
