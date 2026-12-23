// Where each material lies in the tables Luna reads (rt_set_materials, rt_set_svm_program): its slot, its shader program
// and its data keep their place while the material's program keeps its size, so an edit changes that material's bytes
// alone and a mesh keeps the slot it was sent with. The engine then uploads only what differs. As Blender's and
// Unreal's material slots: a removed one's is used again by the next. Pure: no USD, no Vulkan
// (tests/material_table_test.cpp).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <set>
#include <vector>

#include "rostrum_rt_ffi.h"

namespace rostrum_mat {

// The free gaps of a growing array
class Spans {
public:
    // Where `n` elements go: the smallest gap that holds them, else the end
    uint32_t Take(uint32_t n)
    {
        if (n == 0) return 0;
        auto best = _gaps.end();
        for (auto it = _gaps.begin(); it != _gaps.end(); ++it) {
            if (it->second >= n && (best == _gaps.end() || it->second < best->second)) best = it;
        }
        if (best == _gaps.end()) {
            uint32_t const at = _end;
            _end += n;
            return at;
        }
        auto const [at, room] = *best;
        _gaps.erase(best);
        if (room > n) _gaps[at + n] = room - n;
        return at;
    }
    void Give(uint32_t at, uint32_t n)
    {
        if (n == 0) return;
        auto next = _gaps.lower_bound(at);
        if (next != _gaps.end() && at + n == next->first) {
            n += next->second;
            next = _gaps.erase(next);
        }
        if (next != _gaps.begin()) {
            auto const prev = std::prev(next);
            if (prev->first + prev->second == at) {
                at = prev->first;
                n += prev->second;
                _gaps.erase(prev);
            }
        }
        if (at + n == _end) _end = at;
        else _gaps[at] = n;
    }
    uint32_t End() const { return _end; }
    uint32_t Unused() const
    {
        uint32_t n = 0;
        for (auto const &[at, len] : _gaps) n += len;
        return n;
    }

private:
    std::map<uint32_t, uint32_t> _gaps;  // start -> length, never touching each other or the end
    uint32_t _end = 0;
};

// One material as the engine reads it, its offsets from its own start: gpu.svm_span [0] and [2] in `nodes` (the surface
// program, then the bump program), gpu.udim_tables (+ 1, 0 = none) and the nodes' data offsets in `data`'s float4s
struct Lowered {
    RtGpuMaterial gpu{};
    std::vector<RtSvmNode> nodes;
    std::vector<uint8_t> readsData;  // per node: op[3] is a data offset
    std::vector<float> data;         // whole float4s
};

struct Place {
    uint32_t index = 0;  // the slot (0 = none yet: slot 0 is the default material's)
    uint32_t nodeAt = 0, nodeLen = 0;
    uint32_t dataAt = 0, dataLen = 0;  // float4s
};

class Table {
public:
    explicit Table(RtGpuMaterial const &fallback) : materials{fallback} {}

    // Writes `l` in `p`'s place, or in a new one
    void Put(Place &p, Lowered const &l)
    {
        if (p.index == 0) {
            if (_freeSlots.empty()) {
                p.index = uint32_t(materials.size());
                materials.push_back(materials.front());
            } else {
                p.index = *_freeSlots.begin();
                _freeSlots.erase(_freeSlots.begin());
            }
        }
        uint32_t const nodeLen = uint32_t(l.nodes.size()), dataLen = uint32_t(l.data.size() / 4);
        if (nodeLen != p.nodeLen) {
            _GiveNodes(p);
            p.nodeAt = _nodeSpans.Take(p.nodeLen = nodeLen);
            nodes.resize(_nodeSpans.End());
        }
        if (dataLen != p.dataLen) {
            _GiveData(p);
            p.dataAt = _dataSpans.Take(p.dataLen = dataLen);
            data.resize(size_t(_dataSpans.End()) * 4);
        }
        for (uint32_t i = 0; i < nodeLen; ++i) {
            RtSvmNode &n = nodes[p.nodeAt + i] = l.nodes[i];
            if (l.readsData[i]) n.op[3] += p.dataAt;
        }
        std::copy(l.data.begin(), l.data.end(), data.begin() + std::ptrdiff_t(p.dataAt) * 4);
        RtGpuMaterial g = l.gpu;
        g.svm_span[0] += p.nodeAt;
        g.svm_span[2] += p.nodeAt;
        for (uint32_t &t : g.udim_tables) {
            if (t) t += p.dataAt;
        }
        materials[p.index] = g;
    }

    // `p`'s material is gone
    void Drop(Place &p)
    {
        _GiveNodes(p);
        _GiveData(p);
        nodes.resize(_nodeSpans.End());
        data.resize(size_t(_dataSpans.End()) * 4);
        materials[p.index] = materials.front();
        _freeSlots.insert(p.index);
        while (!_freeSlots.empty() && *_freeSlots.rbegin() + 1 == materials.size()) {
            _freeSlots.erase(std::prev(_freeSlots.end()));
            materials.pop_back();
        }
        p = {};
    }

    // More of the programs' room is empty than used: Unpack, then Put every material again (each keeps its slot)
    bool Sparse() const
    {
        auto const sparse = [](Spans const &s) { return s.Unused() > 4096 && s.Unused() > s.End() / 2; };
        return sparse(_nodeSpans) || sparse(_dataSpans);
    }
    void Unpack()
    {
        _nodeSpans = {};
        _dataSpans = {};
        nodes.clear();
        data.clear();
    }
    static void Unplace(Place &p) { p = Place{p.index}; }

    std::vector<RtGpuMaterial> materials;  // [0] = the default material, which a free slot holds too
    std::vector<RtSvmNode> nodes;
    std::vector<float> data;

private:
    // What a gap holds is zero: the engine looks through every node for the ones that need more (hair, bevel)
    void _GiveNodes(Place const &p)
    {
        std::fill_n(nodes.begin() + std::ptrdiff_t(p.nodeAt), p.nodeLen, RtSvmNode{});
        _nodeSpans.Give(p.nodeAt, p.nodeLen);
    }
    void _GiveData(Place const &p)
    {
        std::fill_n(data.begin() + std::ptrdiff_t(p.dataAt) * 4, size_t(p.dataLen) * 4, 0.0f);
        _dataSpans.Give(p.dataAt, p.dataLen);
    }

    Spans _nodeSpans, _dataSpans;
    std::set<uint32_t> _freeSlots;
};

}  // namespace rostrum_mat
