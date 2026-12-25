#pragma once

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/dataSourceTypeDefs.h>
#include <pxr/imaging/hd/instancer.h>
#include <pxr/imaging/hd/renderIndex.h>

#include <map>
#include <mutex>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

// A prim's place in the world, as the scene has it at any time round the frame drawn (null: it has none).
HdMatrixDataSourceHandle RtPlaceOf(HdRenderIndex const &index, SdfPath const &id);
// Whether `value` is another at any time of the shot.
bool RtVaries(HdSampledDataSourceHandle const &value);

class HdRostrumRTInstancer final : public HdInstancer {
public:
    HdRostrumRTInstancer(HdSceneDelegate *delegate, SdfPath const &id) : HdInstancer(delegate, id) {}
    ~HdRostrumRTInstancer() override = default;

    void Sync(HdSceneDelegate *sd, HdRenderParam *rp, HdDirtyBits *bits) override;
    // `at`: so many frames from the one drawn (a time of an open shutter)
    VtMatrix4dArray ComputeInstanceTransforms(SdfPath const &prototype, float at = 0.0f);
    // Whether its copies are elsewhere a frame before or after, by themselves or with what holds them.
    bool Travels();
    // Native instances (two items of one shape draw as one mesh): the scene prim each of `prototype`'s instances is, in
    // ComputeInstanceTransforms' order (with a parent instancer, instance i is place i % size). Empty for a point
    // instancer's: those are no prims.
    SdfPathVector InstancePlaces(SdfPath const &prototype);
    // The colour each copy is given (the core's `rostrumTint`: rgb and its share, 0..1), packed as the engine reads it
    // (rt_set_mesh_tints), in ComputeInstanceTransforms' order; 0: none of its own, then what holds it gives its. Empty: none has one.
    std::vector<uint32_t> InstanceTints(SdfPath const &prototype);

private:
    HdSampledDataSourceHandle _Value(char const *now, char const *before);
    std::mutex _lock;
    std::map<TfToken, VtValue> _primvars;
};

PXR_NAMESPACE_CLOSE_SCOPE
