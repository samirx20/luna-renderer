// Light sync: reads UsdLux Rect, Disk, Sphere, Spot, Distant, Dome lights with exact Cycles/H19 physical units, plus
// the M3 look-dev inputs kept on the prim (RtLightLookDev, prims.h): light / shadow linking, textured panels and spot
// gobos, IES profiles (parsed here, LM-63) and portals.
#include "instancer.h"
#include "prims.h"

#include <pxr/imaging/hd/collectionSchema.h>
#include <pxr/imaging/hd/collectionsSchema.h>
#include <pxr/imaging/hd/lightSchema.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/visibilitySchema.h>
#include <pxr/imaging/hd/xformSchema.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/pathExpression.h>
#include <pxr/usd/usdLux/blackbody.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <filesystem>
#include <sstream>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

struct LightReader {
    HdContainerDataSourceHandle light, prim;

    VtValue Get(TfToken const &key) const
    {
        if (light)
            if (auto ds = HdSampledDataSource::Cast(light->Get(key))) return ds->GetValue(0.0f);
        if (auto ds = HdPrimvarsSchema::GetFromParent(prim).GetPrimvar(key).GetPrimvarValue())
            return ds->GetValue(0.0f);
        return VtValue();
    }
    VtValue Get(char const *name) const { return Get(TfToken(name)); }

    template <class T> T Typed(TfToken const &key, T fallback) const
    {
        VtValue v = Get(key);
        if (v.IsHolding<T>()) return v.UncheckedGet<T>();
        if (v.IsHolding<VtArray<T>>() && !v.UncheckedGet<VtArray<T>>().empty())
            return v.UncheckedGet<VtArray<T>>()[0];
        if constexpr (std::is_same_v<T, float>)
            if (v.IsHolding<double>()) return float(v.UncheckedGet<double>());
        return fallback;
    }
    template <class T> T Typed(char const *name, T fallback) const { return Typed<T>(TfToken(name), fallback); }

    // The first of `names` that is authored (any of the integer widths the filters hand over), as 64 bits.
    bool Mask(std::initializer_list<char const *> names, uint64_t &out) const
    {
        for (char const *n : names) {
            VtValue v = Get(n);
            if (v.IsHolding<int64_t>()) { out = uint64_t(v.UncheckedGet<int64_t>()); return true; }
            if (v.IsHolding<uint64_t>()) { out = v.UncheckedGet<uint64_t>(); return true; }
            if (v.IsHolding<int>()) { out = uint64_t(uint32_t(v.UncheckedGet<int>())); return true; }
            if (v.IsHolding<unsigned int>()) { out = v.UncheckedGet<unsigned int>(); return true; }
        }
        return false;
    }
    bool Flag(std::initializer_list<char const *> names) const
    {
        for (char const *n : names) {
            VtValue v = Get(n);
            if (v.IsHolding<bool>()) return v.UncheckedGet<bool>();
            if (v.IsHolding<int>()) return v.UncheckedGet<int>() != 0;
        }
        return false;
    }
    std::string String(std::initializer_list<char const *> names) const
    {
        for (char const *n : names) {
            VtValue v = Get(n);
            if (v.IsHolding<std::string>()) return v.UncheckedGet<std::string>();
            if (v.IsHolding<TfToken>()) return v.UncheckedGet<TfToken>().GetString();
        }
        return "";
    }
    std::string Asset(TfToken const &key) const
    {
        VtValue v = Get(key);
        SdfAssetPath a;
        if (v.IsHolding<SdfAssetPath>()) a = v.UncheckedGet<SdfAssetPath>();
        else if (v.IsHolding<std::string>()) return v.UncheckedGet<std::string>();
        else return "";
        return a.GetResolvedPath().empty() ? a.GetAssetPath() : a.GetResolvedPath();
    }
    std::vector<SdfPath> Paths(TfToken const &key) const
    {
        VtValue v = Get(key);
        if (v.IsHolding<SdfPathVector>()) return v.UncheckedGet<SdfPathVector>();
        if (v.IsHolding<VtArray<SdfPath>>()) {
            auto const &a = v.UncheckedGet<VtArray<SdfPath>>();
            return std::vector<SdfPath>(a.begin(), a.end());
        }
        return {};
    }
};

// A UsdLux link collection as Hydra hands it (HdCollectionsSchema: collections/<name>/membershipExpression): its text
// and the plain paths it includes / excludes. A Complement, or the right side of a Difference, flips the sense.
void ReadLinkCollection(HdContainerDataSourceHandle const &prim, TfToken const &name, std::string &text,
                        std::vector<SdfPath> &includes, std::vector<SdfPath> &excludes)
{
    text.clear();
    includes.clear();
    excludes.clear();
    HdCollectionSchema col = HdCollectionsSchema::GetFromParent(prim).GetCollection(name);
    if (!col) return;
    HdPathExpressionDataSourceHandle ds = col.GetMembershipExpression();
    if (!ds) return;
    SdfPathExpression const expr = ds->GetTypedValue(0.0f);
    if (expr.IsEmpty()) return;
    text = expr.GetText();
    int negate = 0;  // how many Complements / Difference right sides we are inside
    expr.Walk(
        [&](SdfPathExpression::Op op, int where) {
            if (op == SdfPathExpression::Complement) negate += where == 0 ? 1 : -1;
            else if (op == SdfPathExpression::Difference && where == 1) ++negate;
            else if (op == SdfPathExpression::Difference && where == 2) --negate;
        },
        [](SdfPathExpression::ExpressionReference const &) {},
        [&](SdfPathExpression::PathPattern const &pat) {
            SdfPath const &prefix = pat.GetPrefix();
            if (prefix.IsEmpty()) return;
            ((negate & 1) ? excludes : includes).push_back(prefix);
        });
}

// --- LM-63 (IESNA .ies) photometric files: LM-63-1986 / 1991 / 1995 / 2002 / 2019 share the numeric block ---

// Every number after TILT= (commas and whitespace separate them). Returns false on an unreadable token.
bool IesNumbers(std::istream &in, std::vector<double> &out)
{
    std::string tok;
    while (in >> tok) {
        std::stringstream parts(tok);
        std::string part;
        while (std::getline(parts, part, ',')) {
            if (part.empty()) continue;
            char *end = nullptr;
            double v = std::strtod(part.c_str(), &end);
            if (end == part.c_str()) return false;
            out.push_back(v);
        }
    }
    return true;
}

// Linear interpolation of `vals` over increasing `angles` at `a`; outside the range: `outside`.
float IesLerp(std::vector<double> const &angles, double const *vals, double a, float outside)
{
    size_t const n = angles.size();
    if (n == 0) return outside;
    if (n == 1) return float(vals[0]);
    if (a < angles.front() - 1e-6 || a > angles.back() + 1e-6) return outside;
    size_t hi = size_t(std::upper_bound(angles.begin(), angles.end(), a) - angles.begin());
    if (hi == 0) return float(vals[0]);
    if (hi >= n) return float(vals[n - 1]);
    size_t lo = hi - 1;
    double span = angles[hi] - angles[lo];
    double t = span > 1e-9 ? (a - angles[lo]) / span : 0.0;
    return float(vals[lo] + (vals[hi] - vals[lo]) * t);
}

RtIesProfile ParseIes(std::string const &path)
{
    RtIesProfile p;
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);  // UTF-8 (USD's asset paths): a narrow name is ANSI
    if (!f) { p.error = "cannot open"; return p; }
    // Keyword lines until TILT=
    std::string line, tilt;
    bool sawTilt = false;
    while (std::getline(f, line)) {
        std::string up = line;
        std::transform(up.begin(), up.end(), up.begin(), [](unsigned char c) { return char(std::toupper(c)); });
        size_t at = up.find("TILT=");
        if (at != std::string::npos) {
            tilt = up.substr(at + 5);
            tilt.erase(std::remove_if(tilt.begin(), tilt.end(), [](unsigned char c) { return std::isspace(c); }),
                       tilt.end());
            sawTilt = true;
            break;
        }
    }
    if (!sawTilt) { p.error = "no TILT= line (not an LM-63 file)"; return p; }
    std::vector<double> num;
    if (!IesNumbers(f, num)) { p.error = "unreadable number"; return p; }
    size_t i = 0;
    auto take = [&](double &v) { if (i >= num.size()) return false; v = num[i++]; return true; };
    if (tilt == "INCLUDE") {
        // lamp-to-luminaire geometry, tilt angle count, the angles, the multiplying factors (ignored: Luna draws the
        // lamp in its photometric position)
        double geom = 0, nt = 0;
        if (!take(geom) || !take(nt) || nt < 0) { p.error = "bad TILT=INCLUDE block"; return p; }
        i += size_t(nt) * 2;
    }
    // (TILT=NONE or TILT=<file>: no tilt data in this file)
    double lamps, lumens, mult, nV, nH, ptype, units, w, l, h, ballast, future, watts;
    if (!take(lamps) || !take(lumens) || !take(mult) || !take(nV) || !take(nH) || !take(ptype) || !take(units) ||
        !take(w) || !take(l) || !take(h) || !take(ballast) || !take(future) || !take(watts)) {
        p.error = "truncated header";
        return p;
    }
    size_t const nv = size_t(std::max(nV, 0.0)), nh = size_t(std::max(nH, 0.0));
    if (nv == 0 || nh == 0 || nv > 100000 || nh > 100000) { p.error = "bad angle counts"; return p; }
    if (num.size() < i + nv + nh + nv * nh) { p.error = "truncated candela table"; return p; }
    std::vector<double> vAng(num.begin() + i, num.begin() + i + nv);
    i += nv;
    std::vector<double> hAng(num.begin() + i, num.begin() + i + nh);
    i += nh;
    std::vector<double> cd(num.begin() + i, num.begin() + i + nv * nh);  // per horizontal angle, nv values
    if (!std::is_sorted(vAng.begin(), vAng.end()) || !std::is_sorted(hAng.begin(), hAng.end())) {
        p.error = "angles not increasing";
        return p;
    }
    double const scale = mult * (ballast > 0.0 ? ballast : 1.0) * (future > 0.0 ? future : 1.0);
    double peak = 0.0;
    for (double &c : cd) {
        c = std::max(c * scale, 0.0);
        peak = std::max(peak, c);
    }
    if (!(peak > 0.0)) { p.error = "all candela values are zero"; return p; }
    p.peakCandela = float(peak);
    p.totalLumens = lumens > 0.0 ? float(lumens * std::max(lamps, 1.0)) : 0.0f;
    p.photometricType = int(ptype);

    // Unfold the horizontal symmetry (Type C): last angle 0 = round, 90 = quadrants, 180 = bilateral, else full.
    double const hFirst = hAng.front(), hLast = hAng.back();
    auto foldPhi = [&](double phi) {
        if (nh == 1 || hLast <= 0.0) return hFirst;
        if (std::abs(hLast - 90.0) < 1e-3) {
            phi = std::fmod(phi, 180.0);
            if (phi > 90.0) phi = 180.0 - phi;
            return phi;
        }
        if (std::abs(hLast - 180.0) < 1e-3) return phi > 180.0 ? 360.0 - phi : phi;
        // full (some files run 90..270 or -180..180: wrap into the file's own range)
        double span = 360.0;
        while (phi < hFirst) phi += span;
        while (phi > hFirst + span) phi -= span;
        return phi;
    };
    p.grid.assign(size_t(RtIesProfile::kRows) * RtIesProfile::kCols, 0.0f);
    std::vector<double> column(nh);
    for (uint32_t c = 0; c < RtIesProfile::kCols; ++c) {
        double phi = foldPhi(360.0 * double(c) / double(RtIesProfile::kCols));
        // past the last horizontal angle of a full file (e.g. 0..350): wrap between the last and the first
        bool wrap = nh > 1 && phi > hLast && hLast - hFirst < 360.0;
        for (uint32_t r = 0; r < RtIesProfile::kRows; ++r) {
            double theta = 180.0 * double(r) / double(RtIesProfile::kRows - 1);
            for (size_t k = 0; k < nh; ++k) column[k] = IesLerp(vAng, cd.data() + k * nv, theta, 0.0f);
            float v;
            if (wrap) {
                double t = (phi - hLast) / std::max(hFirst + 360.0 - hLast, 1e-6);
                v = float(column[nh - 1] + (column[0] - column[nh - 1]) * t);
            } else {
                v = IesLerp(hAng, column.data(), std::clamp(phi, hFirst, hLast), 0.0f);
            }
            p.grid[size_t(r) * RtIesProfile::kCols + c] = float(std::max(v, 0.0f) / peak);
        }
    }
    p.valid = true;
    return p;
}

}  // namespace

HdRostrumRTLight::~HdRostrumRTLight()
{
    std::lock_guard<std::mutex> g(_scene->lock);
    _scene->lights.erase(GetId());
    ++_scene->lightsVersion;
}

void HdRostrumRTLight::Sync(HdSceneDelegate *sd, HdRenderParam *, HdDirtyBits *bits)
{
    SdfPath const &id = GetId();
    HdSceneIndexPrim prim = sd->GetRenderIndex().GetTerminalSceneIndex()->GetPrim(id);
    LightReader r{HdLightSchema::GetFromParent(prim.dataSource).GetContainer(), prim.dataSource};

    RtLightData l;
    l.type = _type;
    HdMatrixDataSourceHandle const place = HdXformSchema::GetFromParent(prim.dataSource).GetMatrix();
    l.travels = RtVaries(place);
    l.color = r.Typed<GfVec3f>(HdLightTokens->color, GfVec3f(1));
    if (r.Typed<bool>(HdLightTokens->enableColorTemperature, false)) {
        l.colorTemperature = r.Typed<float>(HdLightTokens->colorTemperature, 6500.0f);
        l.color = GfCompMult(l.color, UsdLuxBlackbodyTemperatureAsRgb(l.colorTemperature));
    }
    l.intensity = r.Typed<float>(HdLightTokens->intensity, 1.0f) *
                  std::exp2(r.Typed<float>(HdLightTokens->exposure, 0.0f));
    l.normalize = r.Typed<bool>(HdLightTokens->normalize, false);

    l.own = GfVec3f(r.Typed<float>(HdLightTokens->width, 1.0f), r.Typed<float>(HdLightTokens->height, 1.0f),
                    r.Typed<float>(HdLightTokens->radius, 0.5f));
    RtPlaceLight(l, place ? place->GetTypedValue(0.0f) : GfMatrix4d(1.0));
    l.angleDeg = r.Typed<float>(HdLightTokens->angle, 0.53f);

    if (_type == HdPrimTypeTokens->sphereLight) {
        l.coneAngleDeg = r.Typed<float>(HdLightTokens->shapingConeAngle, 180.0f);
        l.coneSoftness = r.Typed<float>(HdLightTokens->shapingConeSoftness, 0.0f);
    }
    if (_type == HdPrimTypeTokens->rectLight || _type == HdPrimTypeTokens->diskLight) {
        l.spreadDeg = r.Typed<float>(HdLightTokens->shapingConeAngle, 90.0f);
    }
    if (_type == HdPrimTypeTokens->domeLight) {
        SdfAssetPath tex = r.Typed<SdfAssetPath>(HdLightTokens->textureFile, SdfAssetPath());
        l.domeFile = tex.GetResolvedPath().empty() ? tex.GetAssetPath() : tex.GetResolvedPath();
        l.backdropFile = r.Asset(TfToken("rostrumBackdrop"));
        l.backdropGain = std::max(r.Typed<float>("rostrumBackdropGain", 1.0f), 0.0f);
    }
    // Camera visibility (the core's light filter hands visibleInPrimaryRay = false for seen_by_camera=False, true for
    // a panel with a card): a dome's background, any other light's shape. Glossy visibility follows it unless given.
    // A sun has no disc in the sky unless it says so (the physical sky's does).
    bool const sun = _type == HdPrimTypeTokens->distantLight;
    l.seenByCamera = r.Typed<bool>("visibleInPrimaryRay", !sun);
    if (sun) l.limb = std::clamp(r.Typed<float>("rostrumLimbDarkening", 0.0f), 0.0f, 1.0f);
    l.seenInGlossy = l.seenByCamera;
    for (char const *k : {"visibleGlossy", "rostrumVisibleGlossy", "rostrum:visibleGlossy"}) {
        VtValue const v = r.Get(k);
        if (v.IsHolding<bool>()) {
            l.seenInGlossy = v.UncheckedGet<bool>();
            break;
        }
    }

    l.shadow = r.Typed<bool>(HdLightTokens->shadowEnable, true);
    l.enabled = true;
    TfToken lgTok = r.Typed<TfToken>(TfToken("rostrumLightGroup"), TfToken());
    l.lightGroup = !lgTok.IsEmpty() ? lgTok.GetString() : id.GetName();
    if (HdBoolDataSourceHandle vis = HdVisibilitySchema::GetFromParent(prim.dataSource).GetVisibility()) {
        if (!vis->GetTypedValue(0.0f)) l.enabled = false;
    }

    // --- M3 look-dev inputs (RtLightLookDev), kept on this prim; RtLightData and the FFI stay as they were ---
    RtLightLookDev ld;
    ld.lightLinked = r.Mask({"rostrumLightSets", "rostrum:lightSets"}, ld.lightSetMembership);
    if (!ld.lightLinked) ld.lightSetMembership = ~uint64_t(0);
    ld.shadowLinked = r.Mask({"rostrumShadowMembership", "rostrum:shadowMembership"}, ld.shadowSetMembership);
    if (!ld.shadowLinked) ld.shadowSetMembership = ~uint64_t(0);
    ReadLinkCollection(prim.dataSource, HdTokens->lightLink, ld.lightLinkExpression, ld.lightLinkIncludes,
                       ld.lightLinkExcludes);
    ReadLinkCollection(prim.dataSource, HdTokens->shadowLink, ld.shadowLinkExpression, ld.shadowLinkIncludes,
                       ld.shadowLinkExcludes);
    ld.lightsOnly = r.String({"rostrumLightsOnly", "rostrum:lightsOnly"});

    bool const isSphere = _type == HdPrimTypeTokens->sphereLight;
    bool const isPanel = _type == HdPrimTypeTokens->rectLight || _type == HdPrimTypeTokens->diskLight;
    if (isPanel || isSphere) {
        ld.textureFile = r.Asset(HdLightTokens->textureFile);
        if (ld.textureFile.empty()) ld.textureFile = r.Asset(TfToken("rostrumGoboFile"));
        if (ld.textureFile.empty()) ld.textureFile = r.Asset(TfToken("rostrum:gobo"));
        ld.textureIsGobo = isSphere && !ld.textureFile.empty();
    }

    if (_type != HdPrimTypeTokens->domeLight && _type != HdPrimTypeTokens->distantLight) {
        ld.iesFile = r.Asset(HdLightTokens->shapingIesFile);
        ld.iesAngleScale = r.Typed<float>(HdLightTokens->shapingIesAngleScale, 0.0f);
        ld.iesNormalize = r.Typed<bool>(HdLightTokens->shapingIesNormalize, false);
        if (!ld.iesFile.empty()) {
            // parse once per file: a light re-synced for a move keeps its table
            if (_lookDev.iesFile == ld.iesFile && (_lookDev.ies.valid || !_lookDev.ies.error.empty())) {
                ld.ies = _lookDev.ies;
            } else {
                ld.ies = ParseIes(ld.iesFile);
                if (!ld.ies.valid)
                    TF_WARN("Luna: light %s: IES profile \"%s\" not read (%s); the light draws without it",
                            id.GetText(), ld.iesFile.c_str(), ld.ies.error.c_str());
            }
        }
    }

    ld.isPortal = _type == TfToken("portalLight") || r.Flag({"rostrumPortal", "rostrum:portal", "rostrum:isPortal"});
    if (ld.isPortal) {
        ld.portalWidth = l.width;
        ld.portalHeight = l.height;
        ld.portalXform = l.xform;
    }
    if (_type == HdPrimTypeTokens->domeLight) ld.domePortals = r.Paths(HdTokens->portals);

    std::lock_guard<std::mutex> g(_scene->lock);
    _lookDev = std::move(ld);
    _scene->lights[id] = std::move(l);
    ++_scene->lightsVersion;
    *bits = Clean;
}

PXR_NAMESPACE_CLOSE_SCOPE
