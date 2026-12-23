// Equal keys numbered in the order they first come (0, 1, 2 …): what a mesh's weld and its shared tangents ask once a
// triangle corner (mesh_weld.h). One flat table and the keys beside it: std::unordered_map makes and frees a node for each,
// and the two of them were most of the 160 to 265 ms a 29,400-face mesh took to be drawn again after an edit.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>
#include <xmmintrin.h>

namespace rostrum_mesh {

struct Key8 {
    uint32_t k[8] = {};
    bool operator==(Key8 const &o) const { return std::memcmp(k, o.k, sizeof(k)) == 0; }
};

class KeyIndex {
public:
    // `expected`: about how many different keys come; more only cost the table growing
    explicit KeyIndex(size_t expected)
    {
        size_t n = 16;
        while (n < expected * 2) n *= 2;
        _slots.assign(n, Slot{});
        _keys.reserve(expected);
    }

    // `key`'s number, and whether it is new
    std::pair<uint32_t, bool> add(Key8 const &key) { return add(key, hash(key)); }

    // the same, its hash worked out before (on another thread)
    std::pair<uint32_t, bool> add(Key8 const &key, uint64_t h)
    {
        if ((_keys.size() + 1) * 2 > _slots.size()) grow();
        size_t const mask = _slots.size() - 1;
        for (size_t s = size_t(h) & mask;; s = (s + 1) & mask) {
            Slot &slot = _slots[s];
            if (slot.at == kNone) {
                slot = {uint32_t(h), uint32_t(_keys.size())};
                _keys.push_back(key);
                return {slot.at, true};
            }
            if (slot.low == uint32_t(h) && _keys[slot.at] == key) return {slot.at, false};
        }
    }

    size_t size() const { return _keys.size(); }

    // the place of a key soon to be added, asked for from memory
    void prefetch(uint64_t h) const { _mm_prefetch(reinterpret_cast<char const *>(&_slots[size_t(h) & (_slots.size() - 1)]), _MM_HINT_T0); }

    static uint64_t hash(Key8 const &key)
    {
        uint64_t h = 0x9E3779B97F4A7C15ULL;
        for (int i = 0; i < 8; i += 2) {
            uint64_t const two = uint64_t(key.k[i]) | uint64_t(key.k[i + 1]) << 32;
            h = (h ^ two) * 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 32;
        }
        return h;
    }

private:
    static constexpr uint32_t kNone = 0xFFFFFFFFu;
    struct Slot {
        uint32_t low = 0;  // the hash's low half: most other keys are told apart without reading them
        uint32_t at = kNone;
    };

    void grow()
    {
        std::vector<Slot> next(_slots.size() * 2);
        size_t const mask = next.size() - 1;
        for (uint32_t at = 0; at < uint32_t(_keys.size()); ++at) {
            uint64_t const h = hash(_keys[at]);
            size_t s = size_t(h) & mask;
            while (next[s].at != kNone) s = (s + 1) & mask;
            next[s] = {uint32_t(h), at};
        }
        _slots.swap(next);
    }

    std::vector<Slot> _slots;
    std::vector<Key8> _keys;
};

}  // namespace rostrum_mesh
