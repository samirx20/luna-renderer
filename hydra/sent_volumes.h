// The volumes last sent to the engine: their records (24 floats each) and their cells (a dense grid's voxels, or the
// parts of a NanoVDB stream), held as they came. A VtArray shares its data until written, so holding them costs no memory
// while the setting has them too, and while they are held no other array can come to lie at their address: the same
// address is the same cells. Anything else is compared whole; a frame of moving smoke has the size of the one before,
// and the same empty corners.
#pragma once
#include <pxr/base/vt/array.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace rostrum_volumes {

// Bit by bit: a record holds whole numbers as float bits, among them NaNs, -0 and denormals.
template <class T>
inline bool SameArray(PXR_NS::VtArray<T> const &a, PXR_NS::VtArray<T> const &b)
{
    if (a.size() != b.size()) return false;
    return a.empty() || a.cdata() == b.cdata() || std::memcmp(a.cdata(), b.cdata(), a.size() * sizeof(T)) == 0;
}

enum class Changed { Nothing, Records, Cells };  // (Cells: and it may be the records too)

template <class Cell>
class SentVolumes {
public:
    // These are the ones now: what of them isn't as it was last sent. A volume moved or recoloured is a record alone.
    Changed Take(PXR_NS::VtArray<float> const &records, PXR_NS::VtArray<Cell> const &cells)
    {
        Changed const what = !_any || !SameArray(_cells, cells) ? Changed::Cells
                             : !SameArray(_records, records)    ? Changed::Records
                                                                : Changed::Nothing;
        _records = records;  // (alike too: at the next frame the address says it)
        _cells = cells;
        _any = true;
        return what;
    }
    // There are none now: true when there were.
    bool Clear()
    {
        bool const had = _any;
        *this = SentVolumes();
        return had;
    }

private:
    PXR_NS::VtArray<float> _records;
    PXR_NS::VtArray<Cell> _cells;
    bool _any = false;
};

// The parts of a NanoVDB stream and where in it each lies: only those that aren't there yet are sent.
class SentParts {
public:
    using Bytes = PXR_NS::VtArray<unsigned char>;
    // These are the ones now, `at` as many: the numbers of those to send.
    std::vector<size_t> Take(std::vector<Bytes> parts, std::vector<uint64_t> at)
    {
        std::vector<size_t> other;
        for (size_t i = 0; i < parts.size(); ++i) {
            bool there = false;
            for (size_t k = 0; k < _parts.size() && !there; ++k) there = _at[k] == at[i] && SameArray(_parts[k], parts[i]);
            if (!there) other.push_back(i);
        }
        _parts = std::move(parts);
        _at = std::move(at);
        return other;
    }
    // There are none now: true when there were.
    bool Clear()
    {
        bool const had = !_parts.empty();
        _parts.clear();
        _at.clear();
        return had;
    }

private:
    std::vector<Bytes> _parts;
    std::vector<uint64_t> _at;
};

}  // namespace rostrum_volumes
