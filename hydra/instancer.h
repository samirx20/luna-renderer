#pragma once

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/instancer.h>

#include <map>
#include <mutex>

PXR_NAMESPACE_OPEN_SCOPE

class HdRostrumRTInstancer final : public HdInstancer {
public:
    HdRostrumRTInstancer(HdSceneDelegate *delegate, SdfPath const &id) : HdInstancer(delegate, id) {}
    ~HdRostrumRTInstancer() override = default;

    void Sync(HdSceneDelegate *sd, HdRenderParam *rp, HdDirtyBits *bits) override;
    VtMatrix4dArray ComputeInstanceTransforms(SdfPath const &prototype);
    // Native instances (two items of one shape draw as one mesh): the scene prim each of `prototype`'s instances is, in
    // ComputeInstanceTransforms' order (with a parent instancer, instance i is place i % size). Empty for a point
    // instancer's: those are no prims.
    SdfPathVector InstancePlaces(SdfPath const &prototype);

private:
    std::mutex _lock;
    std::map<TfToken, VtValue> _primvars;
};

PXR_NAMESPACE_CLOSE_SCOPE
