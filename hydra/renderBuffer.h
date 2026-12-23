#pragma once

#include <pxr/imaging/hd/renderBuffer.h>

#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

class HdRostrumRTRenderBuffer final : public HdRenderBuffer {
public:
    explicit HdRostrumRTRenderBuffer(SdfPath const &id) : HdRenderBuffer(id) {}

    bool Allocate(GfVec3i const &dims, HdFormat format, bool) override
    {
        _w = dims[0];
        _h = dims[1];
        _format = format;
        std::vector<unsigned char>().swap(_data);
        return true;
    }
    unsigned int GetWidth() const override { return _w; }
    unsigned int GetHeight() const override { return _h; }
    unsigned int GetDepth() const override { return 1; }
    HdFormat GetFormat() const override { return _format; }
    bool IsMultiSampled() const override { return false; }
    // Its memory is made (zeroed) by the first who reads or writes it: the window's pictures never do (they are Luna's own
    // images), and each change of size cleared 20 bytes a pixel for nobody.
    void *Map() override
    {
        ++_mappers;
        if (_data.empty()) _data.resize(size_t(_w) * _h * HdDataSizeOfFormat(_format), 0);
        return _data.data();
    }
    void Unmap() override { --_mappers; }
    bool IsMapped() const override { return _mappers > 0; }
    void Resolve() override {}
    bool IsConverged() const override { return _converged; }
    void SetConverged(bool c) { _converged = c; }

private:
    void _Deallocate() override { std::vector<unsigned char>().swap(_data); _w = _h = 0; }
    unsigned _w = 0, _h = 0;
    HdFormat _format = HdFormatInvalid;
    std::vector<unsigned char> _data;
    int _mappers = 0;
    bool _converged = false;
};

PXR_NAMESPACE_CLOSE_SCOPE
