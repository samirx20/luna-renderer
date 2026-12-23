#include "instancer.h"

#include <pxr/base/gf/quatd.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/quath.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/imaging/hd/instancerTopologySchema.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/tokens.h>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

VtValue const *Find(std::map<TfToken, VtValue> const &pv, char const *now, char const *before)
{
    for (char const *n : {now, before}) {
        auto it = pv.find(TfToken(n));
        if (it != pv.end() && !it->second.IsEmpty()) return &it->second;
    }
    return nullptr;
}

GfQuatd Quat(VtValue const &v, size_t i, bool *ok)
{
    *ok = true;
    if (v.IsHolding<VtQuathArray>() && i < v.UncheckedGet<VtQuathArray>().size()) return GfQuatd(v.UncheckedGet<VtQuathArray>()[i]);
    if (v.IsHolding<VtQuatfArray>() && i < v.UncheckedGet<VtQuatfArray>().size()) return GfQuatd(v.UncheckedGet<VtQuatfArray>()[i]);
    if (v.IsHolding<VtQuatdArray>() && i < v.UncheckedGet<VtQuatdArray>().size()) return v.UncheckedGet<VtQuatdArray>()[i];
    if (v.IsHolding<VtVec4fArray>() && i < v.UncheckedGet<VtVec4fArray>().size()) {
        GfVec4f q = v.UncheckedGet<VtVec4fArray>()[i];
        return GfQuatd(q[0], q[1], q[2], q[3]);
    }
    *ok = false;
    return GfQuatd(1);
}

bool Vec3(VtValue const *v, size_t i, GfVec3d *out)
{
    if (!v) return false;
    if (v->IsHolding<VtVec3fArray>() && i < v->UncheckedGet<VtVec3fArray>().size()) {
        *out = GfVec3d(v->UncheckedGet<VtVec3fArray>()[i]);
        return true;
    }
    if (v->IsHolding<VtVec3dArray>() && i < v->UncheckedGet<VtVec3dArray>().size()) {
        *out = v->UncheckedGet<VtVec3dArray>()[i];
        return true;
    }
    return false;
}

}  // namespace

void HdRostrumRTInstancer::Sync(HdSceneDelegate *sd, HdRenderParam *, HdDirtyBits *bits)
{
    _UpdateInstancer(sd, bits);
    SdfPath const &id = GetId();
    if (!HdChangeTracker::IsAnyPrimvarDirty(*bits, id)) return;
    std::lock_guard<std::mutex> g(_lock);
    for (HdPrimvarDescriptor const &d : sd->GetPrimvarDescriptors(id, HdInterpolationInstance))
        if (HdChangeTracker::IsPrimvarDirty(*bits, id, d.name)) _primvars[d.name] = sd->Get(id, d.name);
}

SdfPathVector HdRostrumRTInstancer::InstancePlaces(SdfPath const &prototype)
{
    HdSceneDelegate *sd = GetDelegate();
    auto si = sd->GetRenderIndex().GetTerminalSceneIndex();
    if (!si) return {};
    HdInstancerTopologySchema topology = HdInstancerTopologySchema::GetFromParent(si->GetPrim(GetId()).dataSource);
    HdPathArrayDataSourceHandle const places = topology ? topology.GetInstanceLocations() : nullptr;
    if (!places) return {};
    VtArray<SdfPath> const all = places->GetTypedValue(0.0f);
    SdfPathVector out;
    for (int i : sd->GetInstanceIndices(GetId(), prototype))
        out.push_back(i >= 0 && size_t(i) < all.size() ? all[size_t(i)] : SdfPath());
    return out;
}

VtMatrix4dArray HdRostrumRTInstancer::ComputeInstanceTransforms(SdfPath const &prototype)
{
    HdSceneDelegate *sd = GetDelegate();
    GfMatrix4d const own = sd->GetInstancerTransform(GetId());
    VtIntArray const indices = sd->GetInstanceIndices(GetId(), prototype);
    VtMatrix4dArray out(indices.size());
    {
        std::lock_guard<std::mutex> g(_lock);
        VtValue const *T = Find(_primvars, "hydra:instanceTranslations", "translate");
        VtValue const *R = Find(_primvars, "hydra:instanceRotations", "rotate");
        VtValue const *S = Find(_primvars, "hydra:instanceScales", "scale");
        VtValue const *M = Find(_primvars, "hydra:instanceTransforms", "instanceTransform");
        for (size_t k = 0; k < indices.size(); ++k) {
            size_t const i = size_t(indices[k]);
            GfMatrix4d m(1.0);
            if (M && M->IsHolding<VtMatrix4dArray>() && i < M->UncheckedGet<VtMatrix4dArray>().size())
                m = M->UncheckedGet<VtMatrix4dArray>()[i];
            GfVec3d v;
            if (Vec3(S, i, &v)) m = m * GfMatrix4d(1.0).SetScale(v);
            bool ok = false;
            if (R) {
                GfQuatd q = Quat(*R, i, &ok);
                if (ok) m = m * GfMatrix4d(1.0).SetRotate(GfRotation(q));
            }
            if (Vec3(T, i, &v)) m = m * GfMatrix4d(1.0).SetTranslate(v);
            out[k] = m * own;
        }
    }
    if (GetParentId().IsEmpty()) return out;
    auto *parent = static_cast<HdRostrumRTInstancer *>(sd->GetRenderIndex().GetInstancer(GetParentId()));
    if (!parent) return out;
    VtMatrix4dArray const up = parent->ComputeInstanceTransforms(GetId());
    VtMatrix4dArray all;
    all.reserve(out.size() * up.size());
    for (GfMatrix4d const &p : up)
        for (GfMatrix4d const &m : out) all.push_back(m * p);
    return all;
}

PXR_NAMESPACE_CLOSE_SCOPE
