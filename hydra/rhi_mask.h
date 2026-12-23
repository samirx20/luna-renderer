// The selection and hover mask Luna hands the window's Qt RHI view with each live picture (renderPass.cpp
// _ExecuteRhi), built from its pick target's object ids. Pure: no USD, no Vulkan, so it is tested standalone
// (tests/rhi_mask_test.cpp).
//
// The mask is width x height texels of two bytes (an RG8 texture), rows in Luna's order (bottom row first, as its
// colour and depth images):
//   byte 0  flags: bit 0 a selected item is at the pixel, bit 1 a hovered item (0 = neither), bit 2 it is what the
//           picture shows there. The items are drawn alone, so where bit 2 is off something in front hides them: the
//           edge of the area is always the items' own silhouette (a floor's is not round the feet that stand on it),
//           and the view draws it only where the item shows.
//   byte 1  the item's id hash, never 0 where byte 0 is not 0: the view's outline pass draws an edge where the hash
//           changes too, so two picked items that overlap keep a ring each (Blender's outline: an id prepass, then an
//           edge detect on it). 0 where byte 0 is 0.
#pragma once
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace r3d_rt {

// An object id's flags (bit 0 selected, bit 1 hovered), by Luna object id (its pick id with the tag bits off)
using MaskFlags = std::unordered_map<uint32_t, uint8_t>;

// Items of one shape are drawn as one object, an instance each: such an object's flags by instance (instance i is
// i % size), in place of its one byte in MaskFlags (which holds them all together)
using PlaceFlags = std::unordered_map<uint32_t, std::vector<uint8_t>>;

// The hash byte of an object id: Knuth's multiplicative hash's top byte, 0 lifted to 1 (0 means "no item")
inline uint8_t mask_hash(uint32_t objectId)
{
    uint8_t const h = uint8_t((objectId * 2654435761u) >> 24);
    return h ? h : uint8_t(1);
}

// `alone`: `pixels` x 4 uint32 from rt_pick_region with only the flagged items drawn (slot 0 the object id with its tag
// bits, `none` where nothing is, slot 1 the instance), `shown` the same of the whole picture, `idMask` the bits of slot 0 that are the object
// id. Fills `out` with pixels x 2 bytes; false when no flagged item shows anywhere: the view then draws no outline.
inline bool build_outline_mask(uint32_t const *alone, uint32_t const *shown, size_t pixels, uint32_t none, uint32_t idMask,
                               MaskFlags const &flags, std::vector<uint8_t> &out, PlaceFlags const &places = {})
{
    out.assign(pixels * 2, 0);
    if (!alone || !shown || flags.empty()) return false;
    bool any = false;
    uint32_t lastId = none;  // neighbouring pixels mostly show the same item: one lookup per run
    uint8_t lastFlags = 0, lastHash = 0;
    std::vector<uint8_t> const *lastPlaces = nullptr;
    for (size_t i = 0; i < pixels; ++i) {
        uint32_t const raw = alone[i * 4];
        if (raw == none) continue;
        uint32_t const oid = raw & idMask;
        if (oid != lastId) {
            lastId = oid;
            auto const it = flags.find(oid);
            lastFlags = it == flags.end() ? uint8_t(0) : it->second;
            lastHash = mask_hash(oid);
            auto const at = places.find(oid);
            lastPlaces = at == places.end() || at->second.empty() ? nullptr : &at->second;
        }
        if (!lastFlags) continue;
        uint32_t const top = shown[i * 4], instance = alone[i * 4 + 1];
        uint8_t const now = lastPlaces ? (*lastPlaces)[instance % lastPlaces->size()] : lastFlags;
        if (!now) continue;  // another item of the same shape
        bool const seen = top != none && (top & idMask) == oid && (!lastPlaces || shown[i * 4 + 1] == instance);
        out[i * 2] = uint8_t(now | (seen ? 4 : 0));
        out[i * 2 + 1] = lastPlaces ? mask_hash(oid + (instance + 1) * 0x9E3779B1u) : lastHash;
        any = any || seen;
    }
    return any;
}

}  // namespace r3d_rt
