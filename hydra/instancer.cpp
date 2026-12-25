#include "instancer.h"

#include <pxr/base/gf/quatd.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/quath.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/imaging/hd/instancerTopologySchema.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/xformSchema.h>

#include <algorithm>
#include <cmath>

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

// A copy's colour in 32 bits: R, G, B sRGB-encoded in the low 24, its share's 6 in bits 24..28 and 31; bit 29 always and bit 30
// never, so that as a float's bits they are a plain number (common.slang copyTint). 0: no colour.
uint32_t PackTint(GfVec4f const &t)
{
    if (!(t[3] > 0.0f)) return 0u;
    uint32_t bits = 1u << 29;
    for (int c = 0; c < 3; ++c) {
        float const x = std::clamp(t[c], 0.0f, 1.0f);
        float const e = x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.0f / 2.4f) - 0.055f;
        bits |= uint32_t(e * 255.0f + 0.5f) << (8 * c);
    }
    uint32_t const share = std::max(1u, uint32_t(std::min(t[3], 1.0f) * 63.0f + 0.5f));
    return bits | (share & 31u) << 24 | (share >> 5) << 31;
}

// What places the copies: each primvar's name in Hydra now, and before
constexpr char const *kPlacedBy[4][2] = {{"hydra:instanceTranslations", "translate"},
                                         {"hydra:instanceRotations", "rotate"},
                                         {"hydra:instanceScales", "scale"},
                                         {"hydra:instanceTransforms", "instanceTransform"}};

}  // namespace

HdMatrixDataSourceHandle RtPlaceOf(HdRenderIndex const &index, SdfPath const &id)
{
    HdSceneIndexBaseRefPtr const scene = index.GetTerminalSceneIndex();
    HdXformSchema const xform = scene ? HdXformSchema::GetFromParent(scene->GetPrim(id).dataSource) : HdXformSchema(nullptr);
    return xform ? xform.GetMatrix() : nullptr;
}

bool RtVaries(HdSampledDataSourceHandle const &value)
{
    std::vector<HdSampledDataSource::Time> times;
    // (all of the shot, as far as whole frames are told apart: asked once, it holds for every frame)
    return value && value->GetContributingSampleTimesForInterval(-1.0e7f, 1.0e7f, &times) && times.size() > 1;
}

HdSampledDataSourceHandle HdRostrumRTInstancer::_Value(char const *now, char const *before)
{
    HdSceneIndexBaseRefPtr const scene = GetDelegate()->GetRenderIndex().GetTerminalSceneIndex();
    HdPrimvarsSchema const all = scene ? HdPrimvarsSchema::GetFromParent(scene->GetPrim(GetId()).dataSource) : HdPrimvarsSchema(nullptr);
    if (!all) return nullptr;
    for (char const *n : {now, before})
        if (HdPrimvarSchema one = all.GetPrimvar(TfToken(n)))
            if (HdSampledDataSourceHandle const v = one.GetPrimvarValue()) return v;
    return nullptr;
}

bool HdRostrumRTInstancer::Travels()
{
    HdRenderIndex &index = GetDelegate()->GetRenderIndex();
    if (RtVaries(RtPlaceOf(index, GetId()))) return true;
    for (auto const &[now, before] : kPlacedBy)
        if (RtVaries(_Value(now, before))) return true;
    if (GetParentId().IsEmpty()) return false;
    auto *parent = static_cast<HdRostrumRTInstancer *>(index.GetInstancer(GetParentId()));
    return parent && parent->Travels();
}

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

std::vector<uint32_t> HdRostrumRTInstancer::InstanceTints(SdfPath const &prototype)
{
    HdSceneDelegate *sd = GetDelegate();
    VtIntArray const indices = sd->GetInstanceIndices(GetId(), prototype);
    std::vector<uint32_t> out(indices.size(), 0u);
    bool any = false;
    {
        std::lock_guard<std::mutex> g(_lock);
        auto const at = _primvars.find(TfToken("rostrumTint"));
        if (at != _primvars.end() && at->second.IsHolding<VtVec4fArray>()) {
            VtVec4fArray const &tints = at->second.UncheckedGet<VtVec4fArray>();
            for (size_t k = 0; k < indices.size(); ++k) {
                if (indices[k] >= 0 && size_t(indices[k]) < tints.size()) out[k] = PackTint(tints[size_t(indices[k])]);
                any = any || out[k] != 0u;
            }
        }
    }
    auto *parent = GetParentId().IsEmpty() ? nullptr : static_cast<HdRostrumRTInstancer *>(sd->GetRenderIndex().GetInstancer(GetParentId()));
    std::vector<uint32_t> const up = parent ? parent->InstanceTints(GetId()) : std::vector<uint32_t>();
    if (!parent || (up.empty() && !any)) return any ? out : std::vector<uint32_t>();
    size_t const held = up.empty() ? parent->ComputeInstanceTransforms(GetId()).size() : up.size();
    std::vector<uint32_t> all;
    all.reserve(out.size() * held);
    for (size_t p = 0; p < held; ++p)
        for (uint32_t own : out) all.push_back(own != 0u || up.empty() ? own : up[p]);
    return all;
}

VtMatrix4dArray HdRostrumRTInstancer::ComputeInstanceTransforms(SdfPath const &prototype, float at)
{
    HdSceneDelegate *sd = GetDelegate();
    HdMatrixDataSourceHandle const place = at != 0.0f ? RtPlaceOf(sd->GetRenderIndex(), GetId()) : nullptr;
    GfMatrix4d const own = place ? place->GetTypedValue(at) : sd->GetInstancerTransform(GetId());
    VtIntArray const indices = sd->GetInstanceIndices(GetId(), prototype);
    VtMatrix4dArray out(indices.size());
    {
        std::lock_guard<std::mutex> g(_lock);
        VtValue then[4];
        VtValue const *by[4];
        for (int k = 0; k < 4; ++k) {
            auto const [now, before] = kPlacedBy[k];
            by[k] = Find(_primvars, now, before);
            if (at == 0.0f || !by[k]) continue;
            if (HdSampledDataSourceHandle const v = _Value(now, before)) then[k] = v->GetValue(at), by[k] = &then[k];
        }
        auto const [T, R, S, M] = by;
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
    VtMatrix4dArray const up = parent->ComputeInstanceTransforms(GetId(), at);
    VtMatrix4dArray all;
    all.reserve(out.size() * up.size());
    for (GfMatrix4d const &p : up)
        for (GfMatrix4d const &m : out) all.push_back(m * p);
    return all;
}

PXR_NAMESPACE_CLOSE_SCOPE
