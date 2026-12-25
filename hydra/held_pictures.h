// Pictures held in memory while they are painted on: the window (window/src/paint3d/live.rs, through the exports of
// held_pictures.cpp) writes the parts a stroke changed, and Luna shows them in place of the file at their path
// (renderPass.cpp _LoadTexture2D, _SendHeldPictures), only those parts sent to the card. A file is there too, a dot, so that
// whoever looks for the path finds one. One table a process. No USD here: hydra/tests/held_pictures_test.cpp.
//
// Standard: Blender's texture paint marks the image's tiles it painted and updates only those of the GPU texture.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace rostrum_held {

struct Box {
    uint32_t x, y, w, h;
};

struct Picture {
    static constexpr uint32_t kTile = 128;  // what a change is told in (the brush engine's own tiles)

    Picture(uint32_t w_, uint32_t h_, uint32_t texel_)
        : w(w_), h(h_), texel(texel_), across((w_ + kTile - 1) / kTile), px(size_t(w_) * h_ * texel_, 0),
          tiles(size_t(across) * ((h_ + kTile - 1) / kTile), 1)
    {
    }

    uint32_t const w, h;
    uint32_t const texel;  // bytes: 4 (RGBA8) or 2 (one 16-bit number)
    uint32_t const across;
    std::mutex m;             // held to read or write anything below
    std::vector<uint8_t> px;  // the bottom row first, as a texture's v goes
    uint64_t version = 1;
    std::vector<uint64_t> tiles;  // the version each tile last changed at

    // The texels of the box [x0, x1) x [y0, y1), its rows from the top (as pictures are written), `src` holding just them.
    // Only rows that differ are written; whether any did.
    bool Write(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint8_t const *src)
    {
        std::lock_guard<std::mutex> const lock(m);
        if (x1 > w || y1 > h || x0 >= x1 || y0 >= y1) return false;
        uint64_t const next = version + 1;
        bool any = false;
        for (uint32_t y = y0; y < y1; ++y) {
            uint32_t const row = h - 1 - y;
            uint8_t const *from = src + size_t(y - y0) * (x1 - x0) * texel;
            for (uint32_t x = x0; x < x1;) {
                uint32_t const end = std::min(x1, (x / kTile + 1) * kTile);
                uint8_t *to = px.data() + (size_t(row) * w + x) * texel;
                size_t const bytes = size_t(end - x) * texel;
                if (std::memcmp(to, from, bytes) != 0) {
                    std::memcpy(to, from, bytes);
                    tiles[size_t(row / kTile) * across + x / kTile] = next;
                    any = true;
                }
                from += bytes;
                x = end;
            }
        }
        if (any) version = next;
        return any;
    }

    // What changed after version `had`, apart from each other (`m` held): a row's tiles side by side in one box.
    std::vector<Box> Since(uint64_t had) const
    {
        std::vector<Box> out;
        for (uint32_t t = 0; t < tiles.size(); ++t) {
            if (tiles[t] <= had) continue;
            uint32_t const x = t % across * kTile, y = t / across * kTile;
            if (!out.empty() && out.back().y == y && out.back().x + out.back().w == x) {
                out.back().w = std::min(w, x + kTile) - out.back().x;
            } else {
                out.push_back({x, y, std::min(kTile, w - x), std::min(kTile, h - y)});
            }
        }
        return out;
    }
};

class Pictures {
public:
    static Pictures &Of()
    {
        static Pictures *const all = new Pictures;  // (never freed: the render thread may outlive the statics)
        return *all;
    }

    std::shared_ptr<Picture> Find(std::string const &path) const
    {
        if (!_any.load(std::memory_order_acquire)) return nullptr;
        std::lock_guard<std::mutex> const lock(_m);
        auto const it = _all.find(Name(path));
        return it == _all.end() ? nullptr : it->second;
    }

    // The picture at `path`, made (all zero) when there is none of this size and these texels.
    std::shared_ptr<Picture> Make(std::string const &path, uint32_t w, uint32_t h, uint32_t texel)
    {
        std::lock_guard<std::mutex> const lock(_m);
        std::shared_ptr<Picture> &p = _all[Name(path)];
        if (!p || p->w != w || p->h != h || p->texel != texel) p = std::make_shared<Picture>(w, h, texel);
        _any.store(true, std::memory_order_release);
        return p;
    }

    void Drop(std::string const &path)
    {
        std::lock_guard<std::mutex> const lock(_m);
        _all.erase(Name(path));
        _any.store(!_all.empty(), std::memory_order_release);
        Told();
    }

    void Told() { _serial.fetch_add(1, std::memory_order_acq_rel); }

    // One more whenever a picture changed: nothing to look at while it is the one looked at last.
    uint64_t Serial() const { return _serial.load(std::memory_order_acquire); }

private:
    // a path by either slash
    static std::string Name(std::string path)
    {
        std::replace(path.begin(), path.end(), '\\', '/');
        return path;
    }

    mutable std::mutex _m;
    std::map<std::string, std::shared_ptr<Picture>> _all;
    std::atomic<bool> _any{false};
    std::atomic<uint64_t> _serial{0};
};

}  // namespace rostrum_held
