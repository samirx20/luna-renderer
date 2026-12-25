// A clay's drawn surface, one for the core that writes it (core/src/clay_usd.cpp) and Luna that draws it, in the
// process both are in. The stage holds one Mesh a clay, `<clay>/surface`, with a triangle of no area, the clay's
// extent and `primvars:rostrumClay` = [surface id, version]: Hydra brings that, its material, place, copies and
// visibility here, and the mesh itself is taken from this pool (mesh.cpp Sync, renderPass.cpp _SyncScene).
//
// The pool is one indexed mesh of fixed size with spare room. Each of the clay's blocks has a place in it; a dab writes
// the places of the blocks it changed, and `changes` says which runs, so a frame sends only those (rt_patch_mesh). A
// triangle that isn't there is three times the same vertex.
//
// While a stroke is drawn on the card (`Card`), its bricks' meshes lie in a range of the pool that only the card writes: here
// it holds triangles that aren't there, and an engine that draws the surface without them says so (`refused`).
//
// While the clay's free part is dragged (`Carry`) the pool stays as it was: who draws it moves the vertices.
//
// Standard: Blender's sculpt mode has one vertex buffer a node of the mesh's tree and re-sends the dirty ones; ours is
// one buffer, so a clay is one mesh, one instance and one draw however many blocks it has.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "rostrum_rt_ffi.h"

namespace rostrum_clay {

// the surface's id and version on the stage (constant, two UInt64), and the render setting that finds the ids: the
// address of the process's `Surfaces` (UInt64), which a file can't say
inline constexpr char kPrimvar[] = "rostrumClay";
inline constexpr char kSetting[] = "rostrum:rt:clays";

struct Change {
    uint32_t version;  // the version it came with
    bool indices;      // a run of `indices`, else of `vertices` (and `shade`)
    uint32_t first, count;
};

struct Surface {
    explicit Surface(uint64_t id_) : id(id_) {}
    uint64_t const id;

    std::mutex m;  // held to read or write anything below
    std::vector<RtGpuVertex> vertices;
    std::vector<uint32_t> indices;  // into `vertices`
    std::vector<float> shade;       // the mask's, one a vertex (1 = unmasked), or empty: no mask anywhere
    uint32_t version = 1;
    uint32_t wholeSince = 1;        // who holds an earlier version takes the whole of it
    bool live = false;              // a stroke is being drawn
    // the runs of triangles that are there, one a block (what is made of the surface is made a block at a time)
    std::vector<std::pair<uint32_t, uint32_t>> blocks;  // (first triangle, count)
    float lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};         // round what is drawn
    std::vector<Change> changes;    // since wholeSince, oldest first

    // A stroke worked out by the engine that draws it: what the core asked for and the engine hasn't been handed yet
    // (rt_clay_run), and where its bricks are drawn
    struct Card {
        std::vector<RtClayOp> ops;
        std::vector<uint8_t> data;
        RtClayDraw draw{};
        bool changed = false;             // the draw is to be told
        void const *by = nullptr;         // the engine that runs it: one alone has the bricks
        void const *drawn = nullptr;      // the engine that drew the clay last, ...
        uint64_t mesh = 0;                // ... and the clay's mesh there
        std::atomic<bool> refused{false};
        uint32_t used[2] = {0, 0};        // vertices and triangles its bricks have, as the card said last
    } card;

    using Runs = std::vector<std::pair<uint32_t, uint32_t>>;  // (first, end), in order, apart

    // The part its mask leaves free, dragged: each vertex goes where `by` has it as far as its weight lets it (rt_clay_move).
    // Nothing above changes while one is there
    struct Carry {
        uint64_t key = 0;              // each drag's own in the process; 0: none
        uint32_t first = 0;            // the vertex `weight` begins with
        std::vector<uint16_t> weight;  // 65535: all the way
        Runs verts, tris;              // of the blocks that move, one a block
        float by[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};  // three rows: a turn or scale, and what is added
    } carry;

    // The card draws some of it otherwise than it lies here
    bool OnCard() const { return card.draw.bricks > 0 || carry.key != 0; }

    // What changed since version `held`; false: too much, or the arrays are others.
    bool Since(uint32_t held, Runs &verts, Runs &idx) const
    {
        verts.clear();
        idx.clear();
        if (held < wholeSince) return false;
        auto const from = std::upper_bound(changes.begin(), changes.end(), held,
                                           [](uint32_t v, Change const &c) { return v < c.version; });
        for (auto it = from; it != changes.end(); ++it) (it->indices ? idx : verts).emplace_back(it->first, it->first + it->count);
        for (Runs *r : {&verts, &idx}) {
            std::sort(r->begin(), r->end());
            size_t n = 0;
            for (auto const &x : *r) {
                if (n && x.first <= (*r)[n - 1].second) (*r)[n - 1].second = std::max((*r)[n - 1].second, x.second);
                else (*r)[n++] = x;
            }
            r->resize(n);
        }
        return true;
    }

    // One of `blocks` on vertices of its own: `vertex` = each one's place in `vertices`, `tris` into it.
    void Block(size_t b, std::vector<uint32_t> &vertex, std::vector<uint32_t> &tris) const
    {
        uint32_t const *const i = indices.data() + size_t(blocks[b].first) * 3;
        size_t const n = size_t(blocks[b].second) * 3;
        vertex.assign(i, i + n);
        std::sort(vertex.begin(), vertex.end());
        vertex.erase(std::unique(vertex.begin(), vertex.end()), vertex.end());
        tris.resize(n);
        for (size_t c = 0; c < n; ++c)
            tris[c] = uint32_t(std::lower_bound(vertex.begin(), vertex.end(), i[c]) - vertex.begin());
    }
};

// The process's clays by id.
class Surfaces {
  public:
    std::shared_ptr<Surface> Make()
    {
        std::lock_guard<std::mutex> g(_m);
        auto s = std::make_shared<Surface>(++_last);
        _at[s->id] = s;
        for (auto it = _at.begin(); it != _at.end();) it = it->second.expired() ? _at.erase(it) : std::next(it);
        return s;
    }
    std::shared_ptr<Surface> Find(uint64_t id) const
    {
        std::lock_guard<std::mutex> g(_m);
        auto const it = _at.find(id);
        return it == _at.end() ? nullptr : it->second.lock();
    }

    // The card the strokes can run on, as the engine drawing the clays last told (rt_clay_card)
    struct Room {
        std::atomic<bool> there{false};
        std::atomic<uint64_t> free{0}, most{0};
        std::atomic<uint32_t> groups{0};
        // rt_clay_read: what a stroke's RT_CLAY_READ lines read back, for any thread. Null until the first is there
        std::atomic<int32_t (*)(uint32_t ticket, uint8_t *out, uint64_t bytes, uint32_t wait_ms)> read{nullptr};
        // rt_clay_run_now, rt_clay_lose and rt_clay_rest, for the thread that draws, and the engine that told of all this
        // (null: it is gone)
        std::atomic<int32_t (*)(RtRenderer *, uint64_t, RtClayOp const *, uint32_t, uint8_t const *, uint64_t)> run_now{nullptr};
        std::atomic<void (*)(RtClayOp const *, uint32_t)> lose{nullptr};
        std::atomic<int32_t (*)(RtRenderer *)> rest{nullptr};
        std::atomic<RtRenderer *> engine{nullptr};
        // rt_clay_kernels: whether a stroke begun now can run there at once. Null until the first is there
        std::atomic<int32_t (*)()> kernels{nullptr};
    } card;

    // a clay sent in shares (renderPass.cpp PatchClay) has some left: the view is to be drawn again
    std::atomic<bool> more{false};

  private:
    mutable std::mutex _m;
    std::map<uint64_t, std::weak_ptr<Surface>> _at;
    uint64_t _last = 0;
};

}  // namespace rostrum_clay
