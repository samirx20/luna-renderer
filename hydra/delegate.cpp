#include "delegate.h"
#include "instancer.h"
#include "prims.h"
#include "renderBuffer.h"
#include "renderPass.h"

#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/base/vt/types.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <sstream>
#include <type_traits>

PXR_NAMESPACE_OPEN_SCOPE

namespace {
// M3 §4 light portals: UsdLuxPortalLight's sprim type. The bundled USD has no HdPrimTypeTokens->portalLight, so
// the token is spelled out (light.cpp keys its portal path on the same "portalLight" type).
TfToken const &_PortalLightToken()
{
    static TfToken const t("portalLight");
    return t;
}
} // namespace

HdRostrumRTDelegate::HdRostrumRTDelegate(HdRenderSettingsMap const &settings)
    : HdRenderDelegate(settings), _registry(std::make_shared<HdResourceRegistry>())
{
}

TfTokenVector const &HdRostrumRTDelegate::GetSupportedRprimTypes() const
{
    static TfTokenVector t = {HdPrimTypeTokens->mesh, HdPrimTypeTokens->basisCurves, HdPrimTypeTokens->points};
    return t;
}

TfTokenVector const &HdRostrumRTDelegate::GetSupportedSprimTypes() const
{
    static TfTokenVector t = {HdPrimTypeTokens->camera,      HdPrimTypeTokens->material,
                              HdPrimTypeTokens->distantLight, HdPrimTypeTokens->domeLight,
                              HdPrimTypeTokens->rectLight,    HdPrimTypeTokens->sphereLight,
                              HdPrimTypeTokens->diskLight,    _PortalLightToken()};
    return t;
}

TfTokenVector const &HdRostrumRTDelegate::GetSupportedBprimTypes() const
{
    static TfTokenVector t = {HdPrimTypeTokens->renderBuffer};
    return t;
}

HdRenderPassSharedPtr HdRostrumRTDelegate::CreateRenderPass(HdRenderIndex *index,
                                                            HdRprimCollection const &collection)
{
    return std::make_shared<HdRostrumRTRenderPass>(index, collection, this);
}

HdRprim *HdRostrumRTDelegate::CreateRprim(TfToken const &typeId, SdfPath const &id)
{
    if (typeId == HdPrimTypeTokens->mesh) return new HdRostrumRTMesh(id, &_scene);
    if (typeId == HdPrimTypeTokens->basisCurves) return new HdRostrumRTCurves(id, &_scene);
    if (typeId == HdPrimTypeTokens->points) return new HdRostrumRTPoints(id, &_scene);
    return nullptr;
}

void HdRostrumRTDelegate::DestroyRprim(HdRprim *prim) { delete prim; }

HdInstancer *HdRostrumRTDelegate::CreateInstancer(HdSceneDelegate *delegate, SdfPath const &id)
{
    return new HdRostrumRTInstancer(delegate, id);
}

void HdRostrumRTDelegate::DestroyInstancer(HdInstancer *instancer) { delete instancer; }

HdSprim *HdRostrumRTDelegate::CreateSprim(TfToken const &typeId, SdfPath const &id)
{
    if (typeId == HdPrimTypeTokens->camera) return new HdCamera(id);
    if (typeId == HdPrimTypeTokens->material) return new HdRostrumRTMaterial(id, &_scene);
    // Every light type, portalLight included, is one HdRostrumRTLight (a portal is built exactly like rectLight):
    // its Sync sees the "portalLight" type, marks it isPortal (width / height / xform) and it guides dome sampling
    // without emitting.
    return new HdRostrumRTLight(id, typeId, &_scene);
}

HdSprim *HdRostrumRTDelegate::CreateFallbackSprim(TfToken const &typeId)
{
    return CreateSprim(typeId, SdfPath::EmptyPath());
}

void HdRostrumRTDelegate::DestroySprim(HdSprim *prim) { delete prim; }

HdBprim *HdRostrumRTDelegate::CreateBprim(TfToken const &, SdfPath const &id)
{
    return new HdRostrumRTRenderBuffer(id);
}

HdBprim *HdRostrumRTDelegate::CreateFallbackBprim(TfToken const &)
{
    return new HdRostrumRTRenderBuffer(SdfPath::EmptyPath());
}

void HdRostrumRTDelegate::DestroyBprim(HdBprim *prim) { delete prim; }

HdAovDescriptor HdRostrumRTDelegate::GetDefaultAovDescriptor(TfToken const &name) const
{
    if (name == HdAovTokens->color) return HdAovDescriptor(HdFormatFloat32Vec4, false, VtValue(GfVec4f(0)));
    if (name == HdAovTokens->depth) return HdAovDescriptor(HdFormatFloat32, false, VtValue(1.0f));
    if (name == HdAovTokens->primId || name == HdAovTokens->instanceId || name == HdAovTokens->elementId)
        return HdAovDescriptor(HdFormatInt32, false, VtValue(-1));
    std::string const s = name.GetString();
    if (s == "motion" || s.rfind("Crypto", 0) == 0)
        return HdAovDescriptor(HdFormatFloat32Vec4, false, VtValue(GfVec4f(0)));
    if (name == HdAovTokens->normal || s == "denoisingNormal" || s == "denoisingAlbedo" || s == "albedo" ||
        s == "ao" || s == "uv" || s == "position" || s == "diffuse" || s == "glossy" ||
        s == "diffuseDirect" || s == "transmission" || s == "emission" || s == "background" ||
        s == "volume" || s == "shadowCatcher" || s.rfind("lightgroup:", 0) == 0 || s.rfind("aov:", 0) == 0)
        return HdAovDescriptor(HdFormatFloat32Vec3, false, VtValue(GfVec3f(0)));
    return HdAovDescriptor();
}

TfTokenVector HdRostrumRTDelegate::GetMaterialRenderContexts() const
{
    // Read Cycles Principled BSDF graphs first for 1:1 Cycles parity, falling back to MaterialX / UsdPreviewSurface
    return {TfToken("cycles"), TfToken("mtlx"), TfToken("")};
}

float HdRostrumRTDelegate::SettingFloat(char const *key, float fallback) const
{
    auto it = _settingsMap.find(TfToken(key));
    if (it == _settingsMap.end()) return fallback;
    if (it->second.IsHolding<float>()) return it->second.UncheckedGet<float>();
    if (it->second.IsHolding<double>()) return float(it->second.UncheckedGet<double>());
    if (it->second.IsHolding<int>()) return float(it->second.UncheckedGet<int>());
    return fallback;
}

int HdRostrumRTDelegate::SettingInt(char const *key, int fallback) const
{
    auto it = _settingsMap.find(TfToken(key));
    if (it == _settingsMap.end()) return fallback;
    if (it->second.IsHolding<int>()) return it->second.UncheckedGet<int>();
    if (it->second.IsHolding<float>()) return int(it->second.UncheckedGet<float>());
    if (it->second.IsHolding<double>()) return int(it->second.UncheckedGet<double>());
    return fallback;
}

bool HdRostrumRTDelegate::SettingBool(char const *key, bool fallback) const
{
    auto it = _settingsMap.find(TfToken(key));
    if (it == _settingsMap.end()) return fallback;
    if (it->second.IsHolding<bool>()) return it->second.UncheckedGet<bool>();
    if (it->second.IsHolding<int>()) return it->second.UncheckedGet<int>() != 0;
    return fallback;
}

void HdRostrumRTDelegate::SetRenderSetting(TfToken const &key, VtValue const &value)
{
    HdRenderDelegate::SetRenderSetting(key, value);
    if (key == TfToken("rostrum:rt:meters_per_unit")) {
        double const mpu = value.IsHolding<float>()    ? double(value.UncheckedGet<float>())
                           : value.IsHolding<double>() ? value.UncheckedGet<double>()
                                                       : 1.0;
        if (mpu > 0.0 && std::isfinite(mpu)) _scene.metersPerUnit.store(float(mpu));
    } else if (key == TfToken("rostrum:rt:card_room_mb")) {
        // read before the sync: geometry and textures plan inside it too
        int const mb = value.IsHolding<int>() ? value.UncheckedGet<int>() : 0;
        rt_set_card_room(uint64_t(mb > 0 ? mb : 0) << 20);
    } else if (key == TfToken("rostrum:rt:mtlx_units")) {
        std::map<std::string, std::map<std::string, std::string>> next;
        if (value.IsHolding<VtStringArray>()) {
            for (std::string const &entry : value.UncheckedGet<VtStringArray>()) {
                std::istringstream ss(entry);
                std::string nodePath, inputName, unit;
                if (ss >> nodePath >> inputName >> unit) next[nodePath][inputName] = unit;
            }
        }
        std::lock_guard<std::mutex> g(_scene.mtlxUnitsLock);
        if (next != _scene.mtlxUnits) {
            _scene.mtlxUnits = std::move(next);
            _scene.mtlxUnitsVersion.fetch_add(1);
        }
    }
}

VtValue const *HdRostrumRTDelegate::SettingValue(char const *key) const
{
    auto it = _settingsMap.find(TfToken(key));
    return (it != _settingsMap.end()) ? &it->second : nullptr;
}

VtDictionary HdRostrumRTDelegate::GetRenderStats() const
{
    VtDictionary d;
    d[TfToken("fractionDone")] = VtValue(_progressDone);
    d[TfToken("rostrum:rt:depthConvention")] = VtValue(std::string("window01"));
    d[TfToken("rostrum:rt:supportsRt")] = VtValue(_supportsRt);
    d[TfToken("rostrum:rt:tracePath")] = VtValue(_tracePath);
    d[TfToken("rostrum:rt:supportsDlssRr")] = VtValue(_supportsDlssRr);
    d[TfToken("rostrum:rt:matcapUnread")] = VtValue(_matcapUnread);
    d[TfToken("rostrum:rt:pick")] = VtValue(_pickResult);
    // the native view's picture (renderPass.cpp _ExecuteRhi), empty when the live pass drew none
    d[TfToken("rostrum:rt:rhi")] = VtValue(_rhiFrame);
    // Luna's graphics card stopped answering (a GPU wait passed its time limit, or the device was lost): every Luna
    // call fails at once from then on; the host shows the view as stopped (core hydra.cpp Hydra::luna_lost)
    d[TfToken("rostrum:rt:lost")] = VtValue(rt_device_lost() != 0);
    VtDictionary td;
    td[TfToken("syncMs")] = VtValue(_timings.syncMs);
    td[TfToken("dicingMs")] = VtValue(_timings.dicingMs);
    td[TfToken("shaderMs")] = VtValue(_timings.shaderMs);
    td[TfToken("bvhMs")] = VtValue(_timings.bvhMs);
    td[TfToken("traceMs")] = VtValue(_timings.traceMs);
    td[TfToken("denoiseMs")] = VtValue(_timings.denoiseMs);
    d[TfToken("rostrum:rt:timings")] = VtValue(td);
    return d;
}

HdCommandDescriptors HdRostrumRTDelegate::GetCommandDescriptors() const
{
    return {HdCommandDescriptor(TfToken("rostrum:rt:pick"), "Luna pick: ids and depth of a region of the live view"),
            HdCommandDescriptor(TfToken("rostrum:rt:rhi_take"), "the native view takes the shared live picture #serial"),
            HdCommandDescriptor(TfToken("rostrum:rt:rhi_copied"), "the native view's copy of picture #serial has run"),
            HdCommandDescriptor(TfToken("rostrum:rt:write_rows"), "a live sculpt step's rows into a mesh in place")};
}

bool HdRostrumRTDelegate::_WriteRows(HdCommandArgs const &args)
{
    auto get = [&](char const *key) -> VtValue const * {
        auto it = args.find(key);
        return it == args.end() ? nullptr : &it->second;
    };
    VtValue const *path = get("path"), *rows = get("rows"), *runs = get("runs"), *pts = get("points"),
                  *nrm = get("normals");
    if (!path || !rows || !runs || !pts || !nrm || !path->IsHolding<SdfPath>() || !rows->IsHolding<uint64_t>() ||
        !runs->IsHolding<VtUIntArray>() || !pts->IsHolding<VtVec3fArray>() || !nrm->IsHolding<VtVec3fArray>())
        return false;
    SdfPath const &id = path->UncheckedGet<SdfPath>();
    VtUIntArray const &spans = runs->UncheckedGet<VtUIntArray>();
    VtVec3fArray const &P = pts->UncheckedGet<VtVec3fArray>();
    VtVec3fArray const &N = nrm->UncheckedGet<VtVec3fArray>();
    VtValue const *uvs = get("uvs");  // (where they change)
    VtVec2fArray const U = uvs && uvs->IsHolding<VtVec2fArray>() ? uvs->UncheckedGet<VtVec2fArray>() : VtVec2fArray();
    if (spans.empty() || spans.size() % 2 || P.size() != N.size() || (uvs && U.size() != P.size())) return false;

    std::lock_guard<std::mutex> g(_scene.lock);
    auto mit = _scene.meshes.find(id);
    if (mit == _scene.meshes.end()) {
        _liveRows.erase(id);
        return false;
    }
    RtMeshData &m = mit->second;
    auto [lit, fresh] = _liveRows.try_emplace(id);
    LiveRows &live = lit->second;
    // Luna's mesh holds the stage's arrays: a new Sync since the stage was set whole, or the version we last wrote
    bool const current = fresh ? false : live.pending ? m.geomVersion != live.version : m.geomVersion == live.version;
    if (!current) {
        live.version = m.geomVersion;
        live.pending = true;
        m.keep = true;  // (the stage is set whole now: from the Sync that brings on, its points stay for the strokes)
        return false;
    }
    if (!RtWriteMeshRows(m, size_t(rows->UncheckedGet<uint64_t>()), spans.cdata(), spans.size() / 2, P.cdata(),
                         N.cdata(), P.size(), uvs ? U.cdata() : nullptr)) {
        live.version = m.geomVersion;
        live.pending = true;
        m.keep = true;  // (the stage is set whole now: from the Sync that brings on, its points stay for the strokes)
        return false;
    }
    live.version = m.geomVersion;
    live.pending = false;
    return true;
}

bool HdRostrumRTDelegate::_Ride(HdCommandArgs const &args)
{
    SdfPath path;
    RtRide r;
    VtVec3fArray box;
    auto take = [&](char const *key, auto *out) {
        using T = std::decay_t<decltype(*out)>;
        auto it = args.find(key);
        if (it == args.end() || !it->second.template IsHolding<T>()) return false;
        *out = it->second.template UncheckedGet<T>();
        return true;
    };
    if (!take("path", &path) || !take("key", &r.key) || !take("of", &r.of) || !take("by", &r.by) || !take("rest", &r.rest) ||
        !take("turns", &r.turns) || !take("surface", &r.surface) || !take("skin_key", &r.skinKey) || !take("skin", &r.skin) || !take("box", &box) || path.IsEmpty())
        return false;
    if (r.Lays()) {
        if (r.of.empty() || r.of.size() % 3 || r.by.size() != r.of.size() || box.size() != 2 || r.rest.empty() ||
            (r.surface.IsEmpty() ? r.turns.size() != r.rest.size() * 12 : !r.skin || !r.turns.empty()))
            return false;
        VtVec3fArray const &b = box;
        for (int k = 0; k < 3; ++k) r.box[k] = b[0][k], r.box[3 + k] = b[1][k];
    }
    static std::atomic<uint32_t> version{0};
    r.version = ++version;
    std::lock_guard<std::mutex> g(_scene.lock);
    _scene.rides[path] = std::move(r);
    return true;
}

bool HdRostrumRTDelegate::_Solid(HdCommandArgs const &args)
{
    auto const paths = args.find("meshes"), colours = args.find("colours");
    if (paths == args.end() || colours == args.end() || !paths->second.IsHolding<SdfPathVector>() ||
        !colours->second.IsHolding<VtVec3fArray>())
        return false;
    SdfPathVector const &p = paths->second.UncheckedGet<SdfPathVector>();
    VtVec3fArray const &c = colours->second.UncheckedGet<VtVec3fArray>();
    if (p.size() != c.size()) return false;
    std::lock_guard<std::mutex> g(_scene.lock);
    _scene.solid.clear();
    for (size_t i = 0; i < p.size(); ++i) _scene.solid.emplace(p[i], c.cdata()[i]);
    ++_scene.solidVersion;
    return true;
}

bool HdRostrumRTDelegate::_Rig(HdCommandArgs const &args)
{
    SdfPath path;
    RtRig r;
    VtVec3fArray box;
    auto take = [&](char const *key, auto *out) {
        using T = std::decay_t<decltype(*out)>;
        auto it = args.find(key);
        if (it == args.end() || !it->second.template IsHolding<T>()) return false;
        *out = it->second.template UncheckedGet<T>();
        return true;
    };
    if (!take("path", &path) || path.IsEmpty() || !take("steps", &r.steps)) return false;
    if (!r.steps.empty()) {
        if (!take("key", &r.key) || !take("sizes", &r.sizes) || !take("words", &r.words) || !take("lists", &r.lists) ||
            !take("numbers", &r.numbers) || !take("palette", &r.palette) || !take("shapes", &r.shapes) ||
            !take("capsules", &r.capsules) || !take("base_key", &r.baseKey) || !take("base", &r.base) ||
            !take("base_normals", &r.baseNormals) || !take("box", &box))
            return false;
        // every list as long as the counts say: the engine is given bare pointers into them
        if (!r.words || r.sizes.size() != 8 || r.numbers.size() != 6 || r.lists.size() != 2 * RT_RIG_SLOTS || box.size() != 2 || r.steps.size() % 2)
            return false;
        size_t const steps = r.steps.size() / 2, points = r.sizes.cdata()[0], joints = r.sizes.cdata()[2], shapes = r.sizes.cdata()[3];
        size_t capsules = 0;
        for (size_t s = 0; s < steps; ++s) capsules += r.steps.cdata()[s * 2 + 1];
        if (r.palette.size() != steps * joints * 16 || r.shapes.size() != steps * shapes || r.capsules.size() != capsules * 8 ||
            (!r.base.empty() && r.base.size() != points) || (!r.baseNormals.empty() && r.baseNormals.size() != points))
            return false;
        for (int k = 0; k < 3; ++k) r.box[k] = box.cdata()[0][k], r.box[3 + k] = box.cdata()[1][k];
    }
    static std::atomic<uint64_t> number{0};
    static std::atomic<uint32_t> version{0};
    r.version = ++version;
    std::lock_guard<std::mutex> g(_scene.lock);
    auto const at = _scene.rigs.find(path);
    if (at == _scene.rigs.end()) {
        if (r.steps.empty()) return true;  // (none to end)
        r.number = ++number;
        _scene.rigs[path] = std::move(r);
        return true;
    }
    r.number = at->second.number;
    r.refused = at->second.refused && at->second.key == r.key && !r.steps.empty() && !at->second.steps.empty();
    at->second = std::move(r);
    return true;
}

bool HdRostrumRTDelegate::_Grab(HdCommandArgs const &args)
{
    SdfPath path;
    RtGrab r;
    VtVec3fArray box;
    auto take = [&](char const *key, auto *out) {
        using T = std::decay_t<decltype(*out)>;
        auto it = args.find(key);
        if (it == args.end() || !it->second.template IsHolding<T>()) return false;
        *out = it->second.template UncheckedGet<T>();
        return true;
    };
    if (!take("path", &path) || path.IsEmpty() || !take("by", &r.by)) return false;
    std::lock_guard<std::mutex> g(_scene.lock);
    if (r.by.empty()) {
        _scene.grabs.erase(path);
        return true;
    }
    if (!take("key", &r.key) || !take("sizes", &r.sizes) || !take("words", &r.words) || !take("box", &box) || r.sizes.size() != 9 ||
        box.size() != 2 || r.by.size() != size_t(r.sizes.cdata()[7]) * 12)
        return false;
    auto const at = _scene.grabs.find(path);
    if (at != _scene.grabs.end() && at->second.refused && at->second.key == r.key) return false;
    // Luna holds the mesh the drag began on, corner for corner, each with a normal of its own
    auto const mesh = _scene.meshes.find(path);
    if (mesh == _scene.meshes.end()) return false;
    RtMeshData const &m = mesh->second;
    if (!m.normalByPoint || m.IsCurves() || m.clay || m.pointCount != r.sizes.cdata()[0] ||
        (!m.gone && m.vertexPoint.size() != m.vertices.size()) ||
        !m.vertexVelocities.empty() || !m.pointsT0.empty())
        return false;
    for (int k = 0; k < 3; ++k) r.box[k] = box.cdata()[0][k], r.box[3 + k] = box.cdata()[1][k];
    static std::atomic<uint32_t> version{0};
    r.version = ++version;
    _scene.grabs[path] = std::move(r);
    return true;
}

bool HdRostrumRTDelegate::_Slide(HdCommandArgs const &args)
{
    SdfPath path;
    RtSlide s;
    VtTokenArray names;
    uint64_t corners = 0;
    auto take = [&](char const *key, auto *out) {
        using T = std::decay_t<decltype(*out)>;
        auto it = args.find(key);
        if (it == args.end() || !it->second.template IsHolding<T>()) return false;
        *out = it->second.template UncheckedGet<T>();
        return true;
    };
    if (!take("path", &path) || path.IsEmpty()) return false;
    std::lock_guard<std::mutex> g(_scene.lock);
    if (!take("far", &s.along)) {
        _scene.slides.erase(path);
        return true;
    }
    if (!take("key", &s.key) || !take("corners", &corners) || !take("names", &names) || !take("rows", &s.rows) || !take("values", &s.values) ||
        names.empty() || s.rows.empty() || s.values.size() != names.size() * s.rows.size() * 2)
        return false;
    s.corners = size_t(corners);
    s.names.assign(names.begin(), names.end());
    static std::atomic<uint32_t> version{0};
    s.version = ++version;
    if (auto const at = _scene.slides.find(path); at != _scene.slides.end() && at->second.refused && at->second.key == s.key) return false;
    auto const mesh = _scene.meshes.find(path);
    if (mesh == _scene.meshes.end() || mesh->second.IsCurves() || mesh->second.clay) return false;
    _scene.slides[path] = std::move(s);
    return true;
}

bool HdRostrumRTDelegate::_RigRefused(HdCommandArgs const &args)
{
    auto const it = args.find("path");
    if (it == args.end() || !it->second.IsHolding<SdfPath>()) return false;
    std::lock_guard<std::mutex> g(_scene.lock);
    auto const at = _scene.rigs.find(it->second.UncheckedGet<SdfPath>());
    return at != _scene.rigs.end() && at->second.refused;
}

bool HdRostrumRTDelegate::InvokeCommand(TfToken const &command, HdCommandArgs const &args)
{
    if (command == TfToken("rostrum:rt:rig")) return _Rig(args);
    if (command == TfToken("rostrum:rt:rig_refused")) return _RigRefused(args);
    if (command == TfToken("rostrum:rt:ride")) return _Ride(args);
    if (command == TfToken("rostrum:rt:solid")) return _Solid(args);
    if (command == TfToken("rostrum:rt:grab")) return _Grab(args);
    if (command == TfToken("rostrum:rt:slide")) return _Slide(args);
    if (command == TfToken("rostrum:rt:rhi_take")) {
        auto const it = args.find("serial");
        if (!_livePass || it == args.end() || !it->second.IsHolding<int64_t>()) return false;
        return _livePass->RhiTake(it->second.UncheckedGet<int64_t>());
    }
    if (command == TfToken("rostrum:rt:rhi_copied")) {
        auto const it = args.find("serial");
        if (!_livePass || it == args.end() || !it->second.IsHolding<int64_t>()) return false;
        return _livePass->RhiCopied(it->second.UncheckedGet<int64_t>());
    }
    if (command == TfToken("rostrum:rt:rest")) return _livePass && _livePass->Rest();
    if (command == TfToken("rostrum:rt:rendered_left")) return _livePass && _livePass->RenderedLeft();
    if (command == TfToken("rostrum:rt:moving_ready")) return !_livePass || _livePass->MovingReady();
    if (command == TfToken("rostrum:rt:say_memory")) {
        auto const it = args.find("at");
        return _livePass && it != args.end() && it->second.IsHolding<std::string>() && _livePass->SayMemory(it->second.UncheckedGet<std::string>());
    }
    if (command == TfToken("rostrum:rt:cages_most")) {
        auto const it = args.find("bytes");
        if (it == args.end() || !it->second.IsHolding<int64_t>()) return false;
        SetCagesMost(size_t(std::max<int64_t>(it->second.UncheckedGet<int64_t>(), 0)));
        return true;
    }
    if (command == TfToken("rostrum:rt:stream_ram_most")) {
        auto const it = args.find("bytes");
        return _livePass && it != args.end() && it->second.IsHolding<int64_t>() &&
               _livePass->StreamRamMost(uint64_t(std::max<int64_t>(it->second.UncheckedGet<int64_t>(), 0)));
    }
    if (command == TfToken("rostrum:rt:write_rows")) return _WriteRows(args);
    if (command != TfToken("rostrum:rt:pick")) return false;
    _pickResult.clear();
    if (!_livePass) return false;
    VtDictionary out;
    if (!_livePass->Pick(args, &out)) return false;
    _pickResult = std::move(out);
    return true;
}

PXR_NAMESPACE_CLOSE_SCOPE
