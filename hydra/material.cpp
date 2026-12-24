// Material sync: reads Cycles Principled BSDF (`outputs:cycles:surface`) with 1:1 parameterization; a MaterialX
// surface (`outputs:mtlx:surface`: OpenPBR or Standard Surface with its node graph) is lowered to the same Cycles
// nodes (engine/src/mtlx.rs, rt_mtlx_lower) and compiled the same way; then `UsdPreviewSurface`.
#include "prims.h"

#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec4f.h>

#include "rostrum_rt_ffi.h"
#include "svm_regalloc.h"

#include <pxr/base/tf/diagnostic.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <optional>
#include <sstream>
#include <string>

PXR_NAMESPACE_OPEN_SCOPE

namespace {

std::string Lower(std::string s)
{
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

std::string AssetPath(VtValue const &v)
{
    if (!v.IsHolding<SdfAssetPath>()) return "";
    SdfAssetPath const &a = v.UncheckedGet<SdfAssetPath>();
    return a.GetResolvedPath().empty() ? a.GetAssetPath() : a.GetResolvedPath();
}

HdMaterialNode const *FindNode(HdMaterialNetwork const &net, SdfPath const &path)
{
    for (HdMaterialNode const &n : net.nodes)
        if (n.path == path) return &n;
    return nullptr;
}

HdMaterialNode const *SourceNode(HdMaterialNetwork const &net, SdfPath const &dstNode, char const *inputName)
{
    std::string target = Lower(inputName);
    for (HdMaterialRelationship const &r : net.relationships) {
        if (r.outputId == dstNode && Lower(r.outputName.GetString()) == target) {
            return FindNode(net, r.inputId);
        }
    }
    return nullptr;
}

// A decal's picture / words laid over a base colour by core decal_stage.cpp layer (cycles_mix_color nodes named
// "Decal_<id>_PictureMix" / "Decal_<id>_TextMix"). Luna lays projected decals itself (rt_set_raster_decals: Raster's
// deferred fsDecal, the path tracer's decal_pt.slang), so every reader here takes such a node as its "a", the colour
// under the decal: the decal is never laid twice, and its picture is never mistaken for the surface's UV-mapped base
// colour texture. The decal's roughness / normal mixes stay in the graph (Luna's own decals carry colour only).
bool IsDecalColorMix(HdMaterialNode const &n)
{
    std::string const name = n.path.GetName();
    if (name.rfind("Decal_", 0) != 0) return false;
    auto ends = [&](char const *suffix) {
        size_t const len = std::char_traits<char>::length(suffix);
        return name.size() >= len && name.compare(name.size() - len, len, suffix) == 0;
    };
    return ends("_PictureMix") || ends("_TextMix");
}

// Recursively search upstream (max depth 6) for an image texture node feeding an input
std::string FindTexture(HdMaterialNetwork const &net, SdfPath const &nodePath, char const *inputName, int depth = 0,
                        bool *outFromColor = nullptr)
{
    if (depth > 6) return "";
    std::string target = Lower(inputName);
    HdMaterialNode const *src = nullptr;
    std::string srcOutName;
    for (HdMaterialRelationship const &r : net.relationships) {
        if (r.outputId == nodePath && Lower(r.outputName.GetString()) == target) {
            src = FindNode(net, r.inputId);
            srcOutName = Lower(r.inputName.GetString());
            break;
        }
    }
    if (!src) return "";
    if (IsDecalColorMix(*src)) return FindTexture(net, src->path, "a", depth + 1, outFromColor);
    for (char const *key : {"filename", "file"}) {
        for (auto const &[k, v] : src->parameters) {
            if (Lower(k.GetString()) == key) {
                std::string p = AssetPath(v);
                if (!p.empty()) {
                    if (outFromColor) *outFromColor = (srcOutName == "color" || srcOutName == "rgb");
                    return p;
                }
            }
        }
    }
    // Follow common pass-through/tint/normal/bump/mix/math nodes
    for (char const *inKey :
         {"a", "color", "in1", "color1", "value1", "height", "input", "fg", "bg", "in", "b", "in2", "color2", "value2"}) {
        std::string p = FindTexture(net, src->path, inKey, depth + 1, outFromColor);
        if (!p.empty()) return p;
    }
    return "";
}

// The picture an image node reads (its own file), or none
std::string FindFile(HdMaterialNode const &n)
{
    for (auto const &[k, v] : n.parameters) {
        std::string const key = Lower(k.GetString());
        if (key == "filename" || key == "file") return AssetPath(v);
    }
    return "";
}

struct NodeParams {
    std::map<TfToken, VtValue> const &p;

    VtValue const *FindCI(char const *name) const
    {
        std::string target = Lower(name);
        for (auto const &[k, v] : p) {
            if (Lower(k.GetString()) == target) return &v;
        }
        return nullptr;
    }

    float Float(char const *name, float fallback) const
    {
        VtValue const *v = FindCI(name);
        if (!v) return fallback;
        if (v->IsHolding<float>()) return v->UncheckedGet<float>();
        if (v->IsHolding<double>()) return float(v->UncheckedGet<double>());
        if (v->IsHolding<int>()) return float(v->UncheckedGet<int>());
        if (v->IsHolding<bool>()) return v->UncheckedGet<bool>() ? 1.0f : 0.0f;
        return fallback;
    }

    std::string String(char const *name, std::string const &fallback = "") const
    {
        VtValue const *v = FindCI(name);
        if (!v) return fallback;
        if (v->IsHolding<std::string>()) return v->UncheckedGet<std::string>();
        if (v->IsHolding<TfToken>()) return v->UncheckedGet<TfToken>().GetString();
        return fallback;
    }

    GfVec3f Color(char const *name, GfVec3f fallback) const
    {
        VtValue const *v = FindCI(name);
        if (!v) return fallback;
        if (v->IsHolding<GfVec3f>()) return v->UncheckedGet<GfVec3f>();
        if (v->IsHolding<GfVec3d>()) return GfVec3f(v->UncheckedGet<GfVec3d>());
        if (v->IsHolding<GfVec4f>()) {
            auto c = v->UncheckedGet<GfVec4f>();
            return GfVec3f(c[0], c[1], c[2]);
        }
        if (v->IsHolding<float>()) {
            float f = v->UncheckedGet<float>();
            return GfVec3f(f, f, f);
        }
        return fallback;
    }
};

// A wire that carries one fixed value (the core sends a Mapping's move / turn / scale through a Combine XYZ, and a Box
// pattern's numbers through an "add 0" they share, so any of them can be wired): that value. Nothing for a wire that
// varies over the surface, or a node not worked out here: its register is read instead.
std::optional<VtValue> WiredConstant(HdMaterialNetwork const &net, HdMaterialRelationship const &wire, int depth = 0);

// `node`'s input `name` when it is fixed, wired or typed; `unset` when it is neither.
std::optional<VtValue> FixedInput(HdMaterialNetwork const &net, HdMaterialNode const &node, char const *name,
                                  VtValue const &unset, int depth)
{
    std::string const target = Lower(name);
    for (HdMaterialRelationship const &r : net.relationships) {
        if (r.outputId == node.path && Lower(r.outputName.GetString()) == target) return WiredConstant(net, r, depth + 1);
    }
    if (VtValue const *v = NodeParams{node.parameters}.FindCI(name)) return *v;
    return unset;
}

std::optional<VtValue> WiredConstant(HdMaterialNetwork const &net, HdMaterialRelationship const &wire, int depth)
{
    if (depth > 8) return std::nullopt;
    HdMaterialNode const *src = FindNode(net, wire.inputId);
    if (!src) return std::nullopt;
    std::string const id = Lower(src->identifier.GetString());
    NodeParams const p{src->parameters};
    auto const number = [&](char const *name, float unset) -> std::optional<float> {
        std::optional<VtValue> const v = FixedInput(net, *src, name, VtValue(unset), depth);
        if (!v) return std::nullopt;
        std::map<TfToken, VtValue> const one{{TfToken("v"), *v}};
        return NodeParams{one}.Float("v", unset);
    };
    auto const vec = [&](char const *name, GfVec3f unset) -> std::optional<GfVec3f> {
        std::optional<VtValue> const v = FixedInput(net, *src, name, VtValue(unset), depth);
        if (!v) return std::nullopt;
        std::map<TfToken, VtValue> const one{{TfToken("v"), *v}};
        return NodeParams{one}.Color("v", unset);
    };

    if (id == "cycles_combine_xyz") {
        auto const x = number("x", 0.0f), y = number("y", 0.0f), z = number("z", 0.0f);
        if (!x || !y || !z) return std::nullopt;
        return VtValue(GfVec3f(*x, *y, *z));
    }
    if (id == "cycles_combine_color") {   // the Combine block (a vector's x, y, z in its r, g, b)
        if (Lower(p.String("color_type", "rgb")) != "rgb") return std::nullopt;
        auto const x = number("r", 0.0f), y = number("g", 0.0f), z = number("b", 0.0f);
        if (!x || !y || !z) return std::nullopt;
        return VtValue(GfVec3f(*x, *y, *z));
    }
    if (id == "cycles_value") {
        auto const v = number("value", 0.0f);
        return v ? std::optional<VtValue>(VtValue(*v)) : std::nullopt;
    }
    if (id == "cycles_vector_math") {
        if (Lower(wire.inputName.GetString()) == "value") return std::nullopt;
        std::string const op = Lower(p.String("math_type", "add"));
        auto const a = vec("vector1", GfVec3f(0.0f));
        if (!a) return std::nullopt;
        if (op == "scale") {
            auto const s = number("scale", 1.0f);
            return s ? std::optional<VtValue>(VtValue(*a * *s)) : std::nullopt;
        }
        auto const b = vec("vector2", GfVec3f(0.0f));
        if (!b) return std::nullopt;
        if (op == "add") return VtValue(*a + *b);
        if (op == "subtract") return VtValue(*a - *b);
        if (op == "multiply") return VtValue(GfCompMult(*a, *b));
        return std::nullopt;
    }
    if (id == "cycles_math") {
        std::string const op = Lower(p.String("math_type", "add"));
        auto const a = number("value1", 0.0f), b = number("value2", 0.0f);
        if (!a || !b) return std::nullopt;
        float v = 0.0f;
        if (op == "add") v = *a + *b;
        else if (op == "subtract") v = *a - *b;
        else if (op == "multiply") v = *a * *b;
        else if (op == "divide") v = *b != 0.0f ? *a / *b : 0.0f;
        else return std::nullopt;
        if (p.Float("use_clamp", 0.0f) > 0.5f) v = std::clamp(v, 0.0f, 1.0f);
        return VtValue(v);
    }
    if (id == "cycles_mix_color") {
        auto const fac = number("fac", 0.5f);
        if (!fac || *fac > 0.0f) return std::nullopt;   // only the pass node: all of "a"
        auto const a = vec("a", GfVec3f(0.0f));
        return a ? std::optional<VtValue>(VtValue(*a)) : std::nullopt;
    }
    return std::nullopt;
}

// `n`'s settings with every input a wire holds fixed at its wired value, so a setting read as a number is the same
// typed in or wired.
std::map<TfToken, VtValue> SettledParams(HdMaterialNetwork const &net, HdMaterialNode const &n)
{
    std::map<TfToken, VtValue> out = n.parameters;
    for (HdMaterialRelationship const &r : net.relationships) {
        if (r.outputId != n.path) continue;
        if (std::optional<VtValue> v = WiredConstant(net, r)) out[r.outputName] = *v;
    }
    return out;
}

bool HasTextureParam(HdMaterialNode const &n)
{
    for (char const *key : {"filename", "file"}) {
        for (auto const &[k, v] : n.parameters) {
            if (Lower(k.GetString()) == key && !AssetPath(v).empty()) return true;
        }
    }
    return false;
}

float ResolveFloat(HdMaterialNetwork const &net, HdMaterialNode const &n, char const *inputName, float fallback,
                   int depth = 0);

GfVec3f ResolveColor(HdMaterialNetwork const &net, HdMaterialNode const &n, char const *inputName, GfVec3f fallback,
                     int depth = 0)
{
    if (depth > 8) return fallback;
    HdMaterialNode const *src = SourceNode(net, n.path, inputName);
    if (!src) return NodeParams{n.parameters}.Color(inputName, fallback);
    if (IsDecalColorMix(*src)) return ResolveColor(net, *src, "a", fallback, depth + 1);

    if (HasTextureParam(*src)) {
        // Image texture provides the color directly (keep multiplier = 1)
        return GfVec3f(1.0f, 1.0f, 1.0f);
    }

    std::string idLow = Lower(src->identifier.GetString());
    NodeParams sp{src->parameters};

    // Rostrum's CopyTint (`cycles_mix_color` with `fac` driven by `cycles_object_info`) & general mix nodes
    if (idLow.find("mix") != std::string::npos) {
        HdMaterialNode const *facSrc = SourceNode(net, src->path, "fac");
        if (!facSrc) facSrc = SourceNode(net, src->path, "mix");
        bool isCopyTint = facSrc && Lower(facSrc->identifier.GetString()).find("object_info") != std::string::npos;

        GfVec3f a = SourceNode(net, src->path, "a") || sp.FindCI("a")
                        ? ResolveColor(net, *src, "a", fallback, depth + 1)
                        : (SourceNode(net, src->path, "bg") || sp.FindCI("bg")
                               ? ResolveColor(net, *src, "bg", fallback, depth + 1)
                               : ResolveColor(net, *src, "color1", fallback, depth + 1));
        if (isCopyTint) return a;

        GfVec3f b = SourceNode(net, src->path, "b") || sp.FindCI("b")
                        ? ResolveColor(net, *src, "b", a, depth + 1)
                        : (SourceNode(net, src->path, "fg") || sp.FindCI("fg")
                               ? ResolveColor(net, *src, "fg", a, depth + 1)
                               : ResolveColor(net, *src, "color2", a, depth + 1));
        float fac = sp.FindCI("fac") || SourceNode(net, src->path, "fac")
                        ? ResolveFloat(net, *src, "fac", 0.5f, depth + 1)
                        : ResolveFloat(net, *src, "mix", 0.5f, depth + 1);
        fac = std::clamp(fac, 0.0f, 1.0f);
        std::string blend = Lower(sp.String("blend_type", "mix"));
        if (blend == "multiply") {
            GfVec3f mul(a[0] * b[0], a[1] * b[1], a[2] * b[2]);
            return a * (1.0f - fac) + mul * fac;
        }
        if (blend == "add") {
            return a + b * fac;
        }
        return a * (1.0f - fac) + b * fac;
    }

    if (idLow.find("multiply") != std::string::npos) {
        GfVec3f a = ResolveColor(net, *src, "in1", GfVec3f(1), depth + 1);
        GfVec3f b = ResolveColor(net, *src, "in2", GfVec3f(1), depth + 1);
        return GfVec3f(a[0] * b[0], a[1] * b[1], a[2] * b[2]);
    }

    if (idLow.find("vector_math") != std::string::npos) {
        std::string op = Lower(sp.String("math_type", "add"));
        GfVec3f a = ResolveColor(net, *src, "vector1", fallback, depth + 1);
        GfVec3f b = ResolveColor(net, *src, "vector2", GfVec3f(1), depth + 1);
        if (op == "multiply") return GfVec3f(a[0] * b[0], a[1] * b[1], a[2] * b[2]);
        if (op == "scale") return a * ResolveFloat(net, *src, "scale", 1.0f, depth + 1);
        if (op == "add") return a + b;
        return a;
    }

    if (idLow.find("brick") != std::string::npos) {
        GfVec3f c1 = ResolveColor(net, *src, "color1", sp.Color("a", fallback), depth + 1);
        GfVec3f c2 = ResolveColor(net, *src, "color2", sp.Color("b", c1), depth + 1);
        GfVec3f mo = ResolveColor(net, *src, "mortar", c1, depth + 1);
        return c1 * 0.45f + c2 * 0.45f + mo * 0.10f;
    }

    if (idLow.find("ramp") != std::string::npos || idLow.find("valtorgb") != std::string::npos) {
        if (VtValue const *v = sp.FindCI("ramp")) {
            if (v->IsHolding<VtArray<GfVec3f>>() && !v->UncheckedGet<VtArray<GfVec3f>>().empty()) {
                auto const &arr = v->UncheckedGet<VtArray<GfVec3f>>();
                float fac = std::clamp(ResolveFloat(net, *src, "fac", 0.5f, depth + 1), 0.0f, 1.0f);
                size_t idx = std::min(size_t(fac * float(arr.size() - 1) + 0.5f), arr.size() - 1);
                return arr[idx];
            }
        }
        GfVec3f c0 = sp.Color("valuel", sp.Color("color1", fallback));
        GfVec3f c1 = sp.Color("valuer", sp.Color("color2", c0));
        return (c0 + c1) * 0.5f;
    }

    if (idLow.find("gamma") != std::string::npos) {
        GfVec3f c = ResolveColor(net, *src, "color", fallback, depth + 1);
        float g = std::max(ResolveFloat(net, *src, "gamma", 1.0f, depth + 1), 0.01f);
        return GfVec3f(std::pow(std::max(c[0], 0.0f), g), std::pow(std::max(c[1], 0.0f), g),
                       std::pow(std::max(c[2], 0.0f), g));
    }

    if (idLow.find("hsv") != std::string::npos || idLow.find("hue_sat") != std::string::npos) {
        GfVec3f c = ResolveColor(net, *src, "color", fallback, depth + 1);
        float fac = std::clamp(ResolveFloat(net, *src, "fac", 1.0f, depth + 1), 0.0f, 1.0f);
        float val = std::clamp(ResolveFloat(net, *src, "value", 1.0f, depth + 1), 0.0f, 4.0f);
        return c * (1.0f - fac) + (c * val) * fac;
    }

    if (idLow.find("bright") != std::string::npos) {
        GfVec3f c = ResolveColor(net, *src, "color", fallback, depth + 1);
        float br = ResolveFloat(net, *src, "bright", 0.0f, depth + 1);
        return GfVec3f(std::max(0.0f, c[0] + br), std::max(0.0f, c[1] + br), std::max(0.0f, c[2] + br));
    }

    if (idLow.find("combine") != std::string::npos) {
        float r = ResolveFloat(net, *src, "r", sp.Float("x", sp.Float("in1", fallback[0])), depth + 1);
        float g = ResolveFloat(net, *src, "g", sp.Float("y", sp.Float("in2", fallback[1])), depth + 1);
        float b = ResolveFloat(net, *src, "b", sp.Float("z", sp.Float("in3", fallback[2])), depth + 1);
        return GfVec3f(r, g, b);
    }

    if (idLow.find("constant") != std::string::npos || idLow == "cycles_rgb") {
        return sp.Color("value", sp.Color("color", fallback));
    }

    // Procedural noise/voronoi/wave/etc. fallback to midpoint grey
    if (idLow.find("noise") != std::string::npos || idLow.find("voronoi") != std::string::npos ||
        idLow.find("wave") != std::string::npos || idLow.find("musgrave") != std::string::npos ||
        idLow.find("checker") != std::string::npos) {
        if (sp.FindCI("color1") && sp.FindCI("color2")) {
            return (sp.Color("color1", fallback) + sp.Color("color2", fallback)) * 0.5f;
        }
        return GfVec3f(0.5f, 0.5f, 0.5f);
    }

    // Generic upstream pass-through
    for (char const *k : {"a", "color", "in1", "color1", "bg", "input", "in", "value"}) {
        if (SourceNode(net, src->path, k) || sp.FindCI(k)) {
            return ResolveColor(net, *src, k, fallback, depth + 1);
        }
    }
    return fallback;
}

float ResolveFloat(HdMaterialNetwork const &net, HdMaterialNode const &n, char const *inputName, float fallback,
                   int depth)
{
    if (depth > 8) return fallback;
    HdMaterialNode const *src = SourceNode(net, n.path, inputName);
    if (!src) return NodeParams{n.parameters}.Float(inputName, fallback);

    if (HasTextureParam(*src)) {
        return 1.0f;
    }

    std::string idLow = Lower(src->identifier.GetString());
    NodeParams sp{src->parameters};

    if (idLow.find("object_info") != std::string::npos || idLow.find("geometry") != std::string::npos ||
        idLow.find("ambient_occlusion") != std::string::npos) {
        return 0.5f;
    }

    if (idLow.find("float_curve") != std::string::npos) {
        if (VtValue const *v = sp.FindCI("curve")) {
            if (v->IsHolding<VtArray<float>>() && !v->UncheckedGet<VtArray<float>>().empty()) {
                auto const &arr = v->UncheckedGet<VtArray<float>>();
                float x = std::clamp(ResolveFloat(net, *src, "value", 0.5f, depth + 1), 0.0f, 1.0f);
                size_t idx = std::min(size_t(x * float(arr.size() - 1) + 0.5f), arr.size() - 1);
                return arr[idx];
            }
        }
        return fallback;
    }

    if (idLow.find("ramp") != std::string::npos || idLow.find("valtorgb") != std::string::npos) {
        if (VtValue const *v = sp.FindCI("ramp")) {
            if (v->IsHolding<VtArray<GfVec3f>>() && !v->UncheckedGet<VtArray<GfVec3f>>().empty()) {
                auto const &arr = v->UncheckedGet<VtArray<GfVec3f>>();
                float fac = std::clamp(ResolveFloat(net, *src, "fac", 0.5f, depth + 1), 0.0f, 1.0f);
                size_t idx = std::min(size_t(fac * float(arr.size() - 1) + 0.5f), arr.size() - 1);
                GfVec3f c = arr[idx];
                return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
            }
        }
        return 0.5f;
    }

    if (idLow.find("map_range") != std::string::npos) {
        float x = ResolveFloat(net, *src, "value", 0.5f, depth + 1);
        float fMin = ResolveFloat(net, *src, "from_min", 0.0f, depth + 1);
        float fMax = ResolveFloat(net, *src, "from_max", 1.0f, depth + 1);
        float tMin = ResolveFloat(net, *src, "to_min", 0.0f, depth + 1);
        float tMax = ResolveFloat(net, *src, "to_max", 1.0f, depth + 1);
        float t = std::abs(fMax - fMin) > 1e-6f ? std::clamp((x - fMin) / (fMax - fMin), 0.0f, 1.0f) : 0.5f;
        return tMin + (tMax - tMin) * t;
    }

    if (idLow.find("math") != std::string::npos) {
        std::string op = Lower(sp.String("math_type", "add"));
        float v1 = ResolveFloat(net, *src, "value1", fallback, depth + 1);
        float v2 = ResolveFloat(net, *src, "value2", 1.0f, depth + 1);
        float v3 = ResolveFloat(net, *src, "value3", 0.0f, depth + 1);
        float res = v1;
        if (op == "multiply") res = v1 * v2;
        else if (op == "multiply_add") res = v1 * v2 + v3;
        else if (op == "add") res = v1 + v2;
        else if (op == "subtract") res = v1 - v2;
        else if (op == "divide") res = std::abs(v2) > 1e-6f ? v1 / v2 : v1;
        else if (op == "power") res = std::pow(std::max(v1, 0.0f), v2);
        else if (op == "minimum") res = std::min(v1, v2);
        else if (op == "maximum") res = std::max(v1, v2);
        else if (op == "fraction" || op == "fract") res = v1 - std::floor(v1);
        else if (op == "absolute") res = std::abs(v1);
        else if (op == "greater_than") res = v1 > v2 ? 1.0f : 0.0f;
        else if (op == "less_than") res = v1 < v2 ? 1.0f : 0.0f;
        if (sp.Float("use_clamp", 0.0f) > 0.5f) res = std::clamp(res, 0.0f, 1.0f);
        return res;
    }

    if (idLow.find("mix") != std::string::npos) {
        float a = ResolveFloat(net, *src, "a", fallback, depth + 1);
        float b = ResolveFloat(net, *src, "b", a, depth + 1);
        float fac = std::clamp(ResolveFloat(net, *src, "fac", 0.5f, depth + 1), 0.0f, 1.0f);
        return a * (1.0f - fac) + b * fac;
    }

    if (idLow.find("noise") != std::string::npos || idLow.find("voronoi") != std::string::npos ||
        idLow.find("wave") != std::string::npos) {
        return 0.5f;
    }

    if (idLow.find("constant") != std::string::npos || idLow == "cycles_value") {
        return sp.Float("value", fallback);
    }

    for (char const *k : {"a", "value", "value1", "in1", "input", "in"}) {
        if (SourceNode(net, src->path, k) || sp.FindCI(k)) {
            return ResolveFloat(net, *src, k, fallback, depth + 1);
        }
    }
    return fallback;
}

void ReadCyclesPrincipled(HdMaterialNetwork const &net, HdMaterialNode const &n, RtMaterialData &m)
{
    m.baseColor = ResolveColor(net, n, "base_color", m.baseColor);
    m.metallic = std::clamp(ResolveFloat(net, n, "metallic", m.metallic), 0.0f, 1.0f);
    m.roughness = std::clamp(ResolveFloat(net, n, "roughness", m.roughness), 0.0f, 1.0f);
    m.ior = std::max(ResolveFloat(net, n, "ior", m.ior), 1.0f);
    m.specularLevel = std::clamp(ResolveFloat(net, n, "specular_ior_level", m.specularLevel), 0.0f, 2.0f);
    m.opacity = std::clamp(ResolveFloat(net, n, "alpha", m.opacity), 0.0f, 1.0f);
    m.emission = ResolveColor(net, n, "emission_color", m.emission);
    m.emissionStrength = std::max(ResolveFloat(net, n, "emission_strength", m.emissionStrength), 0.0f);
    m.coatWeight = std::clamp(ResolveFloat(net, n, "coat_weight", m.coatWeight), 0.0f, 1.0f);
    m.coatRoughness = std::clamp(ResolveFloat(net, n, "coat_roughness", m.coatRoughness), 0.0f, 1.0f);
    m.coatIor = std::max(ResolveFloat(net, n, "coat_ior", m.coatIor), 1.0f);
    m.coatTint = ResolveColor(net, n, "coat_tint", m.coatTint);
    m.transmission = std::clamp(ResolveFloat(net, n, "transmission_weight", m.transmission), 0.0f, 1.0f);
    m.subsurfaceWeight = std::clamp(ResolveFloat(net, n, "subsurface_weight", m.subsurfaceWeight), 0.0f, 1.0f);
    m.subsurfaceColor = ResolveColor(net, n, "subsurface_radius", GfVec3f(1.0f, 0.2f, 0.1f));
    m.subsurfaceScale = std::max(ResolveFloat(net, n, "subsurface_scale", 0.05f), 1e-4f);
    m.sheenWeight = std::clamp(ResolveFloat(net, n, "sheen_weight", m.sheenWeight), 0.0f, 1.0f);
    m.sheenRoughness = std::clamp(ResolveFloat(net, n, "sheen_roughness", m.sheenRoughness), 0.0f, 1.0f);
    m.sheenTint = ResolveColor(net, n, "sheen_tint", m.sheenTint);
    m.anisotropy = std::clamp(ResolveFloat(net, n, "anisotropic", m.anisotropy), 0.0f, 1.0f);
    m.anisotropyRotation = ResolveFloat(net, n, "anisotropic_rotation", 0.0f);
    m.thinWalled = ResolveFloat(net, n, "thin_wall", 0.0f) > 0.5f;
    m.thinFilmThickness = std::max(ResolveFloat(net, n, "thin_film_thickness", 0.0f), 0.0f);
    m.thinFilmIor = std::max(ResolveFloat(net, n, "thin_film_ior", 1.33f), 1.0f);
    m.dispersionScale = std::clamp(ResolveFloat(net, n, "transmission_dispersion_scale", 0.0f), 0.0f, 1.0f);
    m.dispersionAbbe = std::clamp(ResolveFloat(net, n, "transmission_dispersion_abbe_number", 20.0f), 1.0f, 200.0f);

    // Detect radial brushing tangent (`brushDirection`: around x/y/z -> cross(axis, object_pos))
    if (HdMaterialNode const *tanSrc = SourceNode(net, n.path, "tangent")) {
        auto readAxis = [](GfVec3f const &v) -> uint32_t {
            float ax = std::abs(v[0]), ay = std::abs(v[1]), az = std::abs(v[2]);
            if (ax >= ay && ax >= az && ax > 0.5f) return 1u;
            if (ay >= ax && ay >= az && ay > 0.5f) return 2u;
            if (az >= ax && az >= ay && az > 0.5f) return 3u;
            return 0u;
        };
        std::string tid = Lower(tanSrc->identifier.GetString());
        if (tid.find("vector_transform") != std::string::npos) {
            if (HdMaterialNode const *crossSrc = SourceNode(net, tanSrc->path, "vector")) {
                NodeParams cp{crossSrc->parameters};
                m.anisoRadialAxis = readAxis(cp.Color("vector1", GfVec3f(0.0f)));
            }
        } else if (tid.find("vector_math") != std::string::npos) {
            NodeParams cp{tanSrc->parameters};
            m.anisoRadialAxis = readAxis(cp.Color("vector1", GfVec3f(0.0f)));
        } else if (tid.find("tangent") != std::string::npos) {
            NodeParams tp{tanSrc->parameters};
            if (Lower(tp.String("direction_type")) == "radial") {
                std::string axS = Lower(tp.String("axis", "y"));
                m.anisoRadialAxis = (axS == "x") ? 1u : (axS == "z") ? 3u : 2u;
            }
        }
    }

    m.baseColorTex = FindTexture(net, n.path, "base_color");
    m.roughnessTex = FindTexture(net, n.path, "roughness");
    m.metallicTex = FindTexture(net, n.path, "metallic");
    m.emissionTex = FindTexture(net, n.path, "emission_color");
    bool opacityFromColor = false;
    m.opacityTex = FindTexture(net, n.path, "alpha", 0, &opacityFromColor);
    m.opacityFromGrey = opacityFromColor;

    // Extract alpha clip threshold if `alpha` is fed by a `cycles_math` greater_than node
    if (HdMaterialNode const *alphaSrc = SourceNode(net, n.path, "alpha")) {
        NodeParams ap{alphaSrc->parameters};
        if (Lower(ap.String("math_type")) == "greater_than") {
            m.alphaThreshold = ap.Float("value2", 0.5f);
            // Restore unclipped opacity scale from the multiply node feeding greater_than.value1
            if (HdMaterialNode const *mulSrc = SourceNode(net, alphaSrc->path, "value1")) {
                NodeParams mp{mulSrc->parameters};
                m.opacity = std::clamp(mp.Float("value2", 1.0f), 0.0f, 1.0f);
            } else {
                m.opacity = 1.0f;
            }
        }
    }

    // Normal / Bump chain
    if (HdMaterialNode const *normSrc = SourceNode(net, n.path, "normal")) {
        std::string idLow = Lower(normSrc->identifier.GetString());
        NodeParams np{normSrc->parameters};
        m.bumpStrength = np.Float("strength", 1.0f);
        if (idLow.find("normal_map") != std::string::npos) {
            m.normalTex = FindTexture(net, normSrc->path, "color");
            m.normalMapIsTangent = true;
        } else if (idLow.find("bump") != std::string::npos) {
            m.bumpTex = FindTexture(net, normSrc->path, "height");
            m.bumpDistance = std::max(np.Float("distance", 0.1f), 0.0f);
            m.normalMapIsTangent = false;
            if (m.bumpTex.empty()) {
                // Detect procedural wave/noise bump (e.g. rippling canal water, Venetian plaster, stone)
                float str = std::clamp(np.Float("strength", 0.2f), 0.0f, 2.0f);
                // Walk upstream of height up to depth 5 to find wave or noise
                std::vector<HdMaterialNode const *> q;
                if (auto *h = SourceNode(net, normSrc->path, "height")) q.push_back(h);
                for (size_t qi = 0; qi < q.size() && qi < 16; ++qi) {
                    HdMaterialNode const *cur = q[qi];
                    std::string cid = Lower(cur->identifier.GetString());
                    NodeParams cp{cur->parameters};
                    if (cid.find("wave") != std::string::npos) {
                        m.bumpProcKind = 1.0f;  // multi-wave water ripples
                        m.bumpProcScale = std::max(cp.Float("scale", 0.5f), 0.05f);
                        m.bumpProcDistortion = cp.Float("distortion", 4.0f);
                        m.bumpProcPhase = cp.Float("phase", 0.0f);
                        m.bumpProcStrength = str;
                        break;
                    }
                    if (cid.find("noise") != std::string::npos) {
                        m.bumpProcKind = 2.0f;  // 3D FBM noise bump
                        m.bumpProcScale = std::max(cp.Float("scale", 5.0f), 0.05f);
                        m.bumpProcStrength = str;
                        break;
                    }
                    for (char const *k : {"a", "b", "color1", "color2", "value1", "value2", "color", "in1", "in2"}) {
                        if (auto *nxt = SourceNode(net, cur->path, k)) q.push_back(nxt);
                    }
                }
            }
        }
    }

    // Detect 3D procedural baseColor patterns when no image texture is bound (brick, wave+ramp wood/stripes, noise plaster)
    // Walk upstream prioritizing explicit brick / wave+ramp blocks before falling back to wear/noise mix layers.
    if (m.baseColorTex.empty()) {
        bool hasNoiseFallback = false;
        GfVec3f fbColA = m.baseColor, fbColB = m.baseColor;
        float fbScale = 1.8f;

        HdMaterialNode const *cur = SourceNode(net, n.path, "base_color");
        for (int step = 0; cur && step < 10; ++step) {
            if (IsDecalColorMix(*cur)) {  // Luna's own decals, not a wear layer
                cur = SourceNode(net, cur->path, "a");
                continue;
            }
            std::string cid = Lower(cur->identifier.GetString());
            NodeParams cp{cur->parameters};
            if (cid.find("mix") != std::string::npos) {
                HdMaterialNode const *facSrc = SourceNode(net, cur->path, "fac");
                bool isCopyTint = facSrc && Lower(facSrc->identifier.GetString()).find("object_info") != std::string::npos;
                if (!isCopyTint && facSrc && !hasNoiseFallback) {
                    GfVec3f colA = ResolveColor(net, *cur, "a", m.baseColor, 0);
                    GfVec3f colB = ResolveColor(net, *cur, "b", m.baseColor, 0);
                    float diff = std::abs(colA[0] - colB[0]) + std::abs(colA[1] - colB[1]) + std::abs(colA[2] - colB[2]);
                    if (diff > 0.04f) {
                        float nScale = 1.8f;
                        std::vector<HdMaterialNode const *> mq = {facSrc};
                        for (size_t mi = 0; mi < mq.size() && mi < 12; ++mi) {
                            std::string mid = Lower(mq[mi]->identifier.GetString());
                            if (mid.find("noise") != std::string::npos) {
                                nScale = std::max(NodeParams{mq[mi]->parameters}.Float("scale", 1.8f), 0.1f);
                                break;
                            }
                            for (char const *k : {"fac", "value", "value1", "a", "color"}) {
                                if (auto *nx = SourceNode(net, mq[mi]->path, k)) mq.push_back(nx);
                            }
                        }
                        hasNoiseFallback = true;
                        fbColA = colA;
                        fbColB = colB;
                        fbScale = nScale;
                    }
                }
                cur = SourceNode(net, cur->path, "a");
                continue;
            }
            if (cid.find("hsv") != std::string::npos || cid.find("hue_sat") != std::string::npos) {
                cur = SourceNode(net, cur->path, "color");
                continue;
            }
            if (cid.find("brick") != std::string::npos) {
                m.procMode = 1u;
                m.baseColor = ResolveColor(net, *cur, "color1", cp.Color("a", m.baseColor), 0);
                m.procColorB = ResolveColor(net, *cur, "color2", cp.Color("b", m.baseColor), 0);
                m.procColorC = ResolveColor(net, *cur, "mortar", GfVec3f(0.45f, 0.40f, 0.32f), 0);
                m.procScale = std::max(cp.Float("scale", 4.0f), 0.1f);
                m.procParam2 = std::clamp(cp.Float("mortar_size", 0.02f), 0.002f, 0.25f);
                break;
            }
            if (cid.find("ramp") != std::string::npos || cid.find("valtorgb") != std::string::npos) {
                if (VtValue const *rv = cp.FindCI("ramp");
                    rv && rv->IsHolding<VtArray<GfVec3f>>() && rv->UncheckedGet<VtArray<GfVec3f>>().size() >= 2) {
                    auto const &arr = rv->UncheckedGet<VtArray<GfVec3f>>();
                    GfVec3f cMin = arr.front(), cMax = arr.back();
                    float lMin = 1e9f, lMax = -1e9f;
                    for (GfVec3f const &c : arr) {
                        float l = 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
                        if (l < lMin) { lMin = l; cMin = c; }
                        if (l > lMax) { lMax = l; cMax = c; }
                    }
                    bool isConst = cp.Float("interpolate", 1.0f) < 0.5f;
                    if (HdMaterialNode const *facSrc = SourceNode(net, cur->path, "fac")) {
                        std::string fid = Lower(facSrc->identifier.GetString());
                        NodeParams fp{facSrc->parameters};
                        if (fid.find("wave") != std::string::npos) {
                            m.procMode = 2u;
                            m.baseColor = isConst ? arr.front() : cMin;
                            m.procColorB = isConst ? arr.back() : cMax;
                            m.procScale = std::max(fp.Float("scale", 2.0f), 0.05f);
                            m.procParam2 = fp.Float("distortion", 0.0f);
                            std::string bdir = Lower(fp.String("bands_direction", "x"));
                            m.procDir = (bdir == "y") ? 1.0f : (bdir == "z") ? 2.0f : (bdir == "diagonal") ? 3.0f : 0.0f;
                            m.procFlags = isConst ? 1.0f : 0.0f;
                            break;
                        }
                        if (fid.find("noise") != std::string::npos) {
                            m.procMode = 3u;
                            m.baseColor = cMin;
                            m.procColorB = cMax;
                            m.procScale = std::max(fp.Float("scale", 2.0f), 0.05f);
                            m.procParam2 = 0.65f;
                            break;
                        }
                    }
                }
                break;
            }
            break;
        }
        if (m.procMode == 0u && hasNoiseFallback) {
            m.procMode = 3u;
            m.baseColor = fbColA;
            m.procColorB = fbColB;
            m.procScale = fbScale;
            m.procParam2 = 0.55f;
        }
    }
}

// --- Cycles Material Graph -> GPU Shader VM (SVM) Compiler ---
enum : uint32_t {
    SVM_CONST4 = 0,
    SVM_TEX_COORD = 1,
    SVM_MAPPING = 2,
    SVM_IMAGE_TEX = 3,
    SVM_NOISE_TEX = 4,
    SVM_VORONOI_TEX = 5,
    SVM_BRICK_TEX = 6,
    SVM_WAVE_TEX = 7,
    SVM_GRADIENT_TEX = 8,
    SVM_CHECKER_TEX = 9,
    SVM_WHITE_NOISE = 10,
    SVM_RGB_RAMP = 11,
    SVM_MATH = 12,
    SVM_VECTOR_MATH = 13,
    SVM_MAP_RANGE = 14,
    SVM_MIX_COLOR = 15,
    SVM_HSV = 16,
    SVM_COLOR_UNARY = 17,
    SVM_SEP_COMB = 18,
    SVM_OBJECT_INFO = 19,
    SVM_GEOMETRY = 20,
    SVM_FRESNEL_LAYER = 21,
    SVM_AMBIENT_OCCLUSION = 22,
    SVM_BLACKBODY = 23,
    SVM_NORMAL_MAP = 24,
    SVM_SET_BSDF = 25,
    SVM_MIX_CLOSURE = 26,
    SVM_BUMP_HEIGHT = 27,
    SVM_BEVEL = 28,
    SVM_ATTRIBUTE = 29,
    // svm_more.slang
    SVM_SPACE = 30,
    SVM_RAY = 31,
    SVM_ROTATE = 32,
    SVM_CURVES = 33,
    SVM_MAGIC_TEX = 34,
    SVM_RADIAL_TILE = 35,
    SVM_GABOR_TEX = 36,
    SVM_WIREFRAME = 37,
    SVM_RAYCAST = 38,
};

// An operation's number in svm.slang / svm_more.slang, by Cycles' name; `none` for a name it has not.
uint32_t OpNumber(std::initializer_list<std::pair<char const *, uint32_t>> table, std::string const &op, uint32_t none)
{
    for (auto const &[name, number] : table)
        if (op == name) return number;
    return none;
}

struct SvmCompiler {
    // Registers are virtual while compiling (one per value, never reused) and mapped onto the shader's 48 by
    // liveness in Finalize (svm_regalloc.h): the old in-order counter wrapped onto live values past 48.
    using Reg = rostrum_svm::VReg;
    static constexpr Reg kNoReg = rostrum_svm::kNoReg;
    using Regs = std::array<Reg, 4>;

    HdMaterialNetwork const &net;
    RtMaterialData &mat;
    bool compilingBump = false;
    uint32_t nextReg = 0;
    std::map<std::string, Reg> cache;
    std::vector<rostrum_svm::VInsn> surfVirt;  // parallel to mat.svmNodes
    std::vector<rostrum_svm::VInsn> bumpVirt;  // parallel to mat.bumpSvmNodes
    // M3 §3 Step A: the surface program's virtual register holding the bump height's source (kNoReg = none), whether
    // a second bump height made fusion ambiguous, and the result (a physical register or -1) once Finalize ran.
    Reg fusedSurfVReg = kNoReg;
    int bumpHeights = 0;
    int fusedBumpHeightReg = -1;

    std::vector<RtSvmNode> &TargetNodes() { return compilingBump ? mat.bumpSvmNodes : mat.svmNodes; }
    std::vector<rostrum_svm::VInsn> &TargetVirt() { return compilingBump ? bumpVirt : surfVirt; }

    Reg AllocReg()
    {
        // 0xFFFF is kNoReg. 65535 values is far past any graph (a Formula is at most 256 steps); past it the last
        // id is shared, which Finalize's liveness still keeps apart only by luck, so warn once.
        if (nextReg >= uint32_t(kNoReg)) {
            if (nextReg++ == uint32_t(kNoReg)) TF_WARN("Rostrum Fast RT: material graph exceeds 65535 SVM values");
            return Reg(kNoReg - 1);
        }
        return Reg(nextReg++);
    }

    // Maps both programs' virtual registers to physical ones; a program needing more than 48 live values at once is
    // dropped with a warning (the material falls back to its constant Principled values) rather than drawn wrong.
    void Finalize()
    {
        auto one = [](std::vector<RtSvmNode> &nodes, std::vector<rostrum_svm::VInsn> const &virt,
                      char const *what, std::vector<rostrum_svm::PInsn> &phys) {
            if (virt.size() != nodes.size() || !rostrum_svm::AllocateRegisters(virt, phys)) {
                TF_WARN("Rostrum Fast RT: material %s graph needs more than %u live values; drawing its constants",
                        what, rostrum_svm::kPhysRegs);
                nodes.clear();
                return false;
            }
            for (size_t i = 0; i < nodes.size(); ++i) {
                nodes[i].op[1] = (nodes[i].op[1] & 0xFFFF0000u) | (phys[i].opY & 0xFFFFu);  // keep the subOp
                nodes[i].op[2] = phys[i].opZ;
            }
            return true;
        };
        std::vector<rostrum_svm::PInsn> surfPhys, bumpPhys;
        bool const surfOk = one(mat.svmNodes, surfVirt, "surface", surfPhys);
        if (!surfOk) {
            // texture refs index the dropped program
            mat.svmTexRefs.erase(std::remove_if(mat.svmTexRefs.begin(), mat.svmTexRefs.end(),
                                                [](SvmTexRef const &t) { return !t.isBump; }),
                                 mat.svmTexRefs.end());
        }
        bool const bumpOk = one(mat.bumpSvmNodes, bumpVirt, "bump", bumpPhys);
        if (!bumpOk) {
            mat.svmTexRefs.erase(std::remove_if(mat.svmTexRefs.begin(), mat.svmTexRefs.end(),
                                                [](SvmTexRef const &t) { return t.isBump; }),
                                 mat.svmTexRefs.end());
        }
        fusedBumpHeightReg = -1;
        if (surfOk && bumpOk && bumpHeights == 1 && fusedSurfVReg != kNoReg && !mat.svmNodes.empty() &&
            !mat.bumpSvmNodes.empty())
            fusedBumpHeightReg = SurvivingPhysReg(surfVirt, surfPhys, fusedSurfVReg);
    }

    // The physical register virtual register `v` was given in a program, if no later instruction of that program
    // writes it (so it still holds v's value when the program ends); -1 otherwise, or when v got no register (never
    // read again in this program: the allocator stores nothing for it).
    static int SurvivingPhysReg(std::vector<rostrum_svm::VInsn> const &virt,
                                std::vector<rostrum_svm::PInsn> const &phys, Reg v)
    {
        if (virt.size() != phys.size()) return -1;
        size_t def = virt.size();
        uint32_t pr = rostrum_svm::kPhysNone;
        for (size_t i = 0; i < virt.size() && def == virt.size(); ++i) {
            for (int k = 0; k < 2; ++k) {
                if (virt[i].dst[k] == v) {
                    def = i;
                    pr = (phys[i].opY >> (8 * k)) & 0xFFu;
                    break;
                }
            }
        }
        if (def == virt.size() || pr >= rostrum_svm::kPhysRegs) return -1;
        for (size_t j = def + 1; j < phys.size(); ++j) {
            if ((phys[j].opY & 0xFFu) == pr || ((phys[j].opY >> 8) & 0xFFu) == pr) return -1;
        }
        return int(pr);
    }

    // The sRGB decode an image node gets when compiled with `requested` (CompileNodeOutput's rule: an explicit
    // colour space wins). Used so a fused height is only taken from the surface when both programs decode alike.
    static bool ImageTexSrgb(HdMaterialNode const &n, bool requested, bool *explicitOut = nullptr)
    {
        NodeParams p{n.parameters};
        std::string cs = Lower(p.String("colorspace", p.String("sourcecolorspace", "")));
        bool explicitCs = true;
        bool srgb = requested;
        if (cs == "data" || cs == "non-color" || cs == "raw" || cs == "linear") srgb = false;
        else if (cs == "srgb" || cs == "__builtin_srgb") srgb = true;
        else explicitCs = false;
        if (explicitOut) *explicitOut = explicitCs;
        return srgb;
    }

    // Whether the bump height fed by `src` computes the same value in the surface program as the bump program would
    // (whose height socket is compiled with srgb = false): every image upstream either has an explicit colour space,
    // or was compiled into the surface program without the sRGB decode.
    bool HeightMatchesSurface(HdMaterialNode const &src) const
    {
        std::vector<HdMaterialNode const *> todo{&src};
        std::vector<SdfPath> seen;
        while (!todo.empty()) {
            HdMaterialNode const *cur = todo.back();
            todo.pop_back();
            if (std::find(seen.begin(), seen.end(), cur->path) != seen.end()) continue;
            seen.push_back(cur->path);
            if (seen.size() > 512) return false;
            if (HasTextureParam(*cur)) {
                bool explicitCs = false;
                ImageTexSrgb(*cur, false, &explicitCs);
                if (!explicitCs) {
                    std::string path;
                    for (char const *k : {"filename", "file"}) {
                        if (VtValue const *v = NodeParams{cur->parameters}.FindCI(k)) {
                            path = AssetPath(*v);
                            if (!path.empty()) break;
                        }
                    }
                    for (SvmTexRef const &t : mat.svmTexRefs)
                        if (!t.isBump && t.path == path && t.srgb) return false;
                }
            }
            for (HdMaterialRelationship const &r : net.relationships)
                if (r.outputId == cur->path)
                    if (HdMaterialNode const *up = FindNode(net, r.inputId)) todo.push_back(up);
        }
        return true;
    }

    uint32_t PushData4(GfVec4f const &v)
    {
        uint32_t off = uint32_t(mat.svmData.size() / 4);
        mat.svmData.push_back(v[0]);
        mat.svmData.push_back(v[1]);
        mat.svmData.push_back(v[2]);
        mat.svmData.push_back(v[3]);
        return off;
    }

    static HdMaterialRelationship const *FindRel(HdMaterialNetwork const &n, SdfPath const &dst, char const *sock)
    {
        std::string target = Lower(sock);
        for (HdMaterialRelationship const &r : n.relationships) {
            if (r.outputId == dst && Lower(r.outputName.GetString()) == target) return &r;
        }
        return nullptr;
    }

    static HdMaterialRelationship const *FindRelAny(HdMaterialNetwork const &n, SdfPath const &dst,
                                                    std::initializer_list<char const *> names)
    {
        for (char const *k : names) {
            if (auto *r = FindRel(n, dst, k)) return r;
        }
        return nullptr;
    }

    // How far each axis of the place wired to `dst`'s input moves over a metre of the surface, at most: 1 for an item's
    // own or the world's place, times what multiplies it on the way, each axis followed through Separate / Combine (Box
    // projection swaps them). Nothing for a place not in metres (UVs) or a node not followed: a pattern read there is
    // left as it is. A wobble added to a place (Distort's noise) is small against it and isn't counted.
    static std::optional<GfVec3f> PlaceRate(HdMaterialNetwork const &net, HdMaterialNode const &dst,
                                            std::initializer_list<char const *> socks, int depth = 0)
    {
        HdMaterialRelationship const *rel = FindRelAny(net, dst.path, socks);
        HdMaterialNode const *src = rel && depth <= 32 ? FindNode(net, rel->inputId) : nullptr;
        if (!src) return std::nullopt;
        std::string const id = Lower(src->identifier.GetString()), out = Lower(rel->inputName.GetString());
        std::map<TfToken, VtValue> const settled = SettledParams(net, *src);
        NodeParams const p{settled};
        auto const size = [](GfVec3f const &v) { return GfVec3f(std::abs(v[0]), std::abs(v[1]), std::abs(v[2])); };
        // one input's fixed value; nothing when it varies over the surface
        auto const fixed = [&](char const *name, GfVec3f unset) -> std::optional<GfVec3f> {
            HdMaterialRelationship const *w = FindRel(net, src->path, name);
            if (w && !WiredConstant(net, *w)) return std::nullopt;
            return p.Color(name, unset);
        };
        if (id.find("texture_coordinate") != std::string::npos || id.find("tex_coord") != std::string::npos)
            return out == "object" || out == "position" || out == "world" ? std::optional<GfVec3f>(GfVec3f(1)) : std::nullopt;
        if (id.find("geometry") != std::string::npos)
            return out == "position" ? std::optional<GfVec3f>(GfVec3f(1)) : std::nullopt;
        if (id.find("mapping") != std::string::npos) {
            auto const in = PlaceRate(net, *src, {"vector", "in"}, depth + 1);
            auto const scale = fixed("scale", GfVec3f(1)), turn = fixed("rotation", GfVec3f(0));
            std::string const kind = Lower(p.String("vector_type", "point"));
            if (!in || !scale || !turn || (kind != "point" && kind != "vector")) return std::nullopt;
            GfVec3f const r = GfCompMult(*in, size(*scale));
            return *turn == GfVec3f(0) ? r : GfVec3f(std::max({r[0], r[1], r[2]}));   // turned: any axis may be the fastest
        }
        if (id.find("vector_math") != std::string::npos && out != "value") {
            std::string const op = Lower(p.String("math_type", "add"));
            auto const a = PlaceRate(net, *src, {"vector1", "a"}, depth + 1);
            if (op == "scale") {
                auto const s = fixed("scale", GfVec3f(1));
                return a && s ? std::optional<GfVec3f>(*a * std::abs((*s)[0])) : std::nullopt;
            }
            auto const b = PlaceRate(net, *src, {"vector2", "b"}, depth + 1);
            if (op == "add" || op == "subtract") return a && b ? std::optional<GfVec3f>(*a + *b) : a ? a : b;
            if (op == "multiply") {
                auto const by = a ? fixed("vector2", GfVec3f(0)) : fixed("vector1", GfVec3f(0));
                return (a || b) && by ? std::optional<GfVec3f>(GfCompMult(a ? *a : *b, size(*by))) : std::nullopt;
            }
            return std::nullopt;
        }
        if (id.find("combine") != std::string::npos) {
            GfVec3f r(0);
            // Combine / Separate XYZ name the axes x, y, z; the Combine and Separate blocks (a colour's) r, g, b
            std::string const names = id.find("color") != std::string::npos ? "rgb" : "xyz";
            for (int k = 0; k < 3; ++k) {
                HdMaterialRelationship const *w = FindRel(net, src->path, std::string(1, names[k]).c_str());
                if (!w || WiredConstant(net, *w)) continue;    // a fixed number doesn't move
                HdMaterialNode const *from = FindNode(net, w->inputId);
                if (!from || Lower(from->identifier.GetString()).find("separate") == std::string::npos) return std::nullopt;
                auto const of = PlaceRate(net, *from, {"vector", "color"}, depth + 1);
                std::string const out = Lower(w->inputName.GetString());
                size_t const axis = out.size() == 1 ? std::string("xyzrgb").find(out[0]) : std::string::npos;
                if (!of || axis == std::string::npos) return std::nullopt;
                r[k] = (*of)[axis % 3];
            }
            return r;
        }
        return std::nullopt;
    }

    static Regs PackRegs(Reg r0, Reg r1 = kNoReg, Reg r2 = kNoReg, Reg r3 = kNoReg) { return Regs{r0, r1, r2, r3}; }

    // An instruction's sub-op and data word: the sub-op lands in op.y's high 16 bits (op.y's low 16 hold the two
    // destination registers), the data word fills op.w whole, so a scene's SVM data (UDIM tables, ramps, mappings)
    // and texture ids address the full 32-bit range (svm.slang reads subOp = op.y >> 16, dataOff = op.w).
    static uint64_t PackAux(uint32_t subOp, uint32_t dataOff = 0)
    {
        return uint64_t(subOp & 0xFFFFu) | (uint64_t(dataOff) << 32);
    }

    Reg CompileSocket(HdMaterialNode const &dst, std::initializer_list<char const *> sockNames, bool srgb,
                          int depth = 0)
    {
        if (depth > 64) return kNoReg;
        HdMaterialRelationship const *rel = FindRelAny(net, dst.path, sockNames);
        if (!rel) return kNoReg;
        HdMaterialNode const *src = FindNode(net, rel->inputId);
        if (!src) return kNoReg;

        std::string srcOut = Lower(rel->inputName.GetString());
        std::string key = src->path.GetString() + "#" + srcOut + (compilingBump ? "@b" : "@s");
        if (auto it = cache.find(key); it != cache.end()) return it->second;

        Reg reg = CompileNodeOutput(*src, srcOut, srgb, depth + 1);
        cache[key] = reg;
        return reg;
    }

    float InputFloat(HdMaterialNode const &n, std::initializer_list<char const *> names, float fallback, Reg &outReg,
                     int depth)
    {
        outReg = CompileSocket(n, names, false, depth);
        NodeParams p{n.parameters};
        for (char const *k : names) {
            if (p.FindCI(k)) return p.Float(k, fallback);
        }
        return fallback;
    }

    GfVec3f InputColor(HdMaterialNode const &n, std::initializer_list<char const *> names, GfVec3f fallback, bool srgb,
                       Reg &outReg, int depth)
    {
        outReg = CompileSocket(n, names, srgb, depth);
        NodeParams p{n.parameters};
        for (char const *k : names) {
            if (p.FindCI(k)) return p.Color(k, fallback);
        }
        return fallback;
    }

    void Emit(uint32_t op, Reg dst0, Reg dst1, Regs const &regs, uint64_t aux, GfVec4f const &p0,
              GfVec4f const &p1 = GfVec4f(0))
    {
        rostrum_svm::VInsn v;
        v.dst[0] = dst0;
        v.dst[1] = dst1;
        v.src = regs;
        TargetVirt().push_back(v);
        RtSvmNode ins{};
        ins.op[0] = op;
        ins.op[1] = 0xFFFFu | (uint32_t(aux & 0xFFFFu) << 16);  // registers (low 16) written by Finalize; subOp high
        ins.op[2] = 0xFFFFFFFFu;
        ins.op[3] = uint32_t(aux >> 32);
        for (int i = 0; i < 4; ++i) {
            ins.p0[i] = p0[i];
            ins.p1[i] = p1[i];
        }
        TargetNodes().push_back(ins);
    }

    // An Attribute step: any primvar sent with the mesh (or a strand's own data) by its name; `sub` 0 its colour, 1 its
    // value, 2 its alpha.
    Reg EmitAttribute(std::string const &name, uint32_t sub)
    {
        uint64_t h = 0xcbf29ce484222325ULL;
        for (unsigned char ch : name) {
            h ^= uint64_t(ch);
            h *= 0x0100000001b3ULL;
        }
        uint32_t const hashLo = uint32_t(h);
        uint32_t const hashHi = uint32_t(h >> 32);
        bool const isFallbackColor = (name == "displayColor" || name == "rostrumColor" || name == "Col" || name == "color");
        float hashHiF = 0.0f;
        std::memcpy(&hashHiF, &hashHi, 4);
        Reg d = AllocReg();
        Emit(SVM_ATTRIBUTE, d, kNoReg, PackRegs(kNoReg), PackAux(sub, hashLo), GfVec4f(hashHiF, isFallbackColor ? 1.0f : 0.0f, 0.0f, 0.0f),
             GfVec4f(0.0f, 0.0f, 0.0f, 1.0f));
        return d;
    }

    Reg CompileNodeOutput(HdMaterialNode const &n, std::string const &outSock, bool srgb, int depth)
    {
        std::string id = Lower(n.identifier.GetString());
        std::map<TfToken, VtValue> const settled = SettledParams(net, n);
        NodeParams p{settled};

        // the steps of svm_more.slang; an input no wire feeds goes with the step as its own number
        if (id == "cycles_vector_transform") {
            auto const space = [&](char const *name, char const *unset) {
                std::string const s = Lower(p.String(name, unset));
                return s == "object" ? 1u : s == "camera" ? 2u : 0u;
            };
            std::string const kind = Lower(p.String("transform_type", "vector"));
            uint32_t const sub = (kind == "point" ? 0u : kind == "normal" ? 2u : 1u) | (space("convert_from", "world") << 2) |
                                 (space("convert_to", "object") << 4);
            Reg rV = kNoReg;
            GfVec3f const v = InputColor(n, {"vector"}, GfVec3f(0), false, rV, depth);
            Reg d = AllocReg();
            Emit(SVM_SPACE, d, kNoReg, PackRegs(rV), PackAux(sub), GfVec4f(v[0], v[1], v[2], 0.0f));
            return d;
        }
        if (id.find("texture_coordinate") != std::string::npos && outSock == "camera") {
            Reg const at = AllocReg(), d = AllocReg();
            Emit(SVM_TEX_COORD, at, kNoReg, PackRegs(kNoReg), PackAux(4), GfVec4f(0));
            Emit(SVM_SPACE, d, kNoReg, PackRegs(at), PackAux(2u << 4), GfVec4f(0));   // a point, the world to the camera
            return d;
        }
        if (id == "cycles_camera_info" || id == "cycles_light_path" || id == "cycles_hair_info" || id == "cycles_light_falloff" ||
            id == "cycles_point_info" ||
            (id.find("texture_coordinate") != std::string::npos && (outSock == "window" || outSock == "reflection"))) {
            if (id == "cycles_hair_info") {
                // the strand's own numbers are its data by name (stage_items.cpp), read as an Attribute reads them
                char const *data = outSock == "intercept" ? "rostrumAlong" : outSock == "length" ? "rostrumLength"
                                   : outSock == "thickness" ? "rostrumWidth" : outSock == "random" ? "rostrumRandom" : nullptr;
                if (data) return EmitAttribute(data, 1u);
            }
            uint32_t const sub = OpNumber({{"view_vector", 0}, {"view_z_depth", 1}, {"view_distance", 2}, {"window", 3},
                {"reflection", 4}, {"is_camera_ray", 8}, {"is_shadow_ray", 9}, {"is_diffuse_ray", 10}, {"is_glossy_ray", 11},
                {"is_reflection_ray", 12}, {"is_transmission_ray", 13}, {"is_singular_ray", 14}, {"is_volume_scatter_ray", 15},
                {"ray_length", 16}, {"ray_depth", 17}, {"diffuse_depth", 18}, {"glossy_depth", 19}, {"transparent_depth", 20},
                {"transmission_depth", 21}, {"is_strand", 32}, {"tangent_normal", 33}, {"quadratic", 40}, {"linear", 41},
                {"constant", 42}, {"position", 48}, {"radius", 49}, {"random", 50}}, outSock, 9u);   // (none by that name: 0, as a shadow's ray, whose surfaces run no program)
            Reg rS = kNoReg, rM = kNoReg;
            float strength = 0.0f, smooth = 0.0f;
            if (id == "cycles_light_falloff") {
                strength = InputFloat(n, {"strength"}, 100.0f, rS, depth);
                smooth = InputFloat(n, {"smooth"}, 0.0f, rM, depth);
            }
            Reg d = AllocReg();
            Emit(SVM_RAY, d, kNoReg, PackRegs(rS, rM), PackAux(sub), GfVec4f(strength, smooth, 0.0f, 0.0f));
            return d;
        }
        if (id == "cycles_vector_rotate") {
            uint32_t const sub = OpNumber({{"axis", 0}, {"x_axis", 1}, {"y_axis", 2}, {"z_axis", 3}, {"euler_xyz", 4}},
                                          Lower(p.String("rotate_type", "axis")), 0u);
            Reg rV = kNoReg, rC = kNoReg, rA = kNoReg, rX = kNoReg;
            GfVec3f const v = InputColor(n, {"vector"}, GfVec3f(0), false, rV, depth);
            GfVec3f const c = InputColor(n, {"center"}, GfVec3f(0), false, rC, depth);
            float const angle = InputFloat(n, {"angle"}, 0.0f, rA, depth);
            GfVec3f const x = sub == 4u ? InputColor(n, {"rotation"}, GfVec3f(0), false, rX, depth)
                                        : InputColor(n, {"axis"}, GfVec3f(0, 0, 1), false, rX, depth);
            uint32_t const off = PushData4(GfVec4f(v[0], v[1], v[2], angle));
            PushData4(GfVec4f(c[0], c[1], c[2], p.Float("invert", 0.0f)));
            PushData4(GfVec4f(x[0], x[1], x[2], 0.0f));
            Reg d = AllocReg();
            Emit(SVM_ROTATE, d, kNoReg, PackRegs(rV, rC, rA, rX), PackAux(sub, off), GfVec4f(0));
            return d;
        }
        if (id == "cycles_vector_curves" || id == "cycles_rgb_curves") {
            Reg rV = kNoReg, rF = kNoReg;
            GfVec3f const v = InputColor(n, {"value"}, GfVec3f(0), srgb, rV, depth);
            float const fac = InputFloat(n, {"fac"}, 1.0f, rF, depth);
            VtValue const *table = p.FindCI("curves");
            VtArray<GfVec3f> const rows =
                table && table->IsHolding<VtArray<GfVec3f>>() ? table->UncheckedGet<VtArray<GfVec3f>>() : VtArray<GfVec3f>();
            if (rows.size() >= 2) {
                uint32_t const off = uint32_t(mat.svmData.size() / 4);
                for (GfVec3f const &r : rows) PushData4(GfVec4f(r[0], r[1], r[2], 0.0f));
                Reg d = AllocReg();
                Emit(SVM_CURVES, d, kNoReg, PackRegs(rV, rF), PackAux(0, off), GfVec4f(v[0], v[1], v[2], fac),
                     GfVec4f(p.Float("min_x", 0.0f), p.Float("max_x", 1.0f), p.Float("extrapolate", 1.0f), float(rows.size())));
                return d;
            }
            return rV;
        }
        if (id == "cycles_magic_texture") {
            Reg rV = CompileSocket(n, {"vector"}, false, depth), rS = kNoReg, rD = kNoReg;
            float const scale = InputFloat(n, {"scale"}, 5.0f, rS, depth), dist = InputFloat(n, {"distortion"}, 1.0f, rD, depth);
            Reg dCol = AllocReg(), dFac = AllocReg();
            Emit(SVM_MAGIC_TEX, dCol, dFac, PackRegs(rV, rS, rD), 0, GfVec4f(scale, dist, p.Float("depth", 2.0f), 0.0f));
            return outSock == "fac" ? dFac : dCol;
        }
        if (id == "cycles_radial_tiling") {
            uint32_t const sub = OpNumber({{"segment_coordinates", 0}, {"max_unit_parameter", 1}, {"x_axis_a_angle_bisector", 2},
                                           {"segment_id", 3}}, outSock, 0u);
            Reg rV = CompileSocket(n, {"vector"}, false, depth), rN = kNoReg, rR = kNoReg;
            float const sides = InputFloat(n, {"r_gon_sides"}, 5.0f, rN, depth);
            float const round = InputFloat(n, {"r_gon_roundness"}, 0.0f, rR, depth);
            Reg d = AllocReg();
            Emit(SVM_RADIAL_TILE, d, kNoReg, PackRegs(rV, rN, rR), PackAux(sub),
                 GfVec4f(sides, round, p.Float("use_normalize", 0.0f), 0.0f));
            return d;
        }
        if (id == "cycles_gabor_texture") {
            uint32_t const sub = OpNumber({{"value", 0}, {"phase", 1}, {"intensity", 2}}, outSock, 0u) |
                                 (Lower(p.String("type", "2D")) == "3d" ? 4u : 0u);
            Reg rV = CompileSocket(n, {"vector"}, false, depth), rS = kNoReg, rF = kNoReg, rA = kNoReg;
            float const scale = InputFloat(n, {"scale"}, 5.0f, rS, depth), freq = InputFloat(n, {"frequency"}, 2.0f, rF, depth);
            float const aniso = InputFloat(n, {"anisotropy"}, 1.0f, rA, depth);
            GfVec3f const way = p.Color("orientation_3d", GfVec3f(1.41421356f, 1.41421356f, 0.0f));
            Reg d = AllocReg();
            Emit(SVM_GABOR_TEX, d, kNoReg, PackRegs(rV, rS, rF, rA), PackAux(sub),
                 GfVec4f(scale, freq, aniso, p.Float("orientation_2d", 0.78539816f)), GfVec4f(way[0], way[1], way[2], 0.0f));
            return d;
        }
        if (id == "cycles_wireframe") {
            Reg rS = kNoReg;
            float const size = InputFloat(n, {"size"}, 0.01f, rS, depth);
            Reg d = AllocReg();
            Emit(SVM_WIREFRAME, d, kNoReg, PackRegs(rS), PackAux(p.Float("use_pixel_size", 0.0f) > 0.5f ? 1u : 0u),
                 GfVec4f(size, 0.0f, 0.0f, 0.0f));
            return d;
        }
        if (id == "cycles_raycast") {
            uint32_t const gives = OpNumber({{"is_hit", 0}, {"is_self_hit", 1}, {"hit_distance", 2}, {"hit_position", 3},
                                             {"hit_normal", 4}}, outSock, 0u);
            Reg rP = CompileSocket(n, {"position"}, false, depth), rD = CompileSocket(n, {"direction"}, false, depth), rL = kNoReg;
            float const length = InputFloat(n, {"length"}, 1.0f, rL, depth);
            Reg d = AllocReg();
            Emit(SVM_RAYCAST, d, kNoReg, PackRegs(rP, rD, rL),
                 PackAux((p.Float("only_local", 0.0f) > 0.5f ? 1u : 0u) | (gives << 1)), GfVec4f(length, 0.0f, 0.0f, 0.0f));
            return d;
        }
        if (id == "cycles_normal") {   // Blender's Normal: its fixed direction, and the wired (or the surface's own) one along it
            GfVec3f const way = p.Color("direction", GfVec3f(0, 0, 1));
            Reg d = AllocReg();
            if (outSock != "dot") {
                Emit(SVM_CONST4, d, kNoReg, PackRegs(kNoReg), 0, GfVec4f(way[0], way[1], way[2], 1.0f));
                return d;
            }
            Reg rN = CompileSocket(n, {"normal"}, false, depth);
            if (rN == kNoReg) {
                rN = AllocReg();
                Emit(SVM_GEOMETRY, rN, kNoReg, PackRegs(kNoReg), PackAux(1), GfVec4f(0));
            }
            Reg const unit = AllocReg(), dVec = AllocReg();
            Emit(SVM_VECTOR_MATH, unit, kNoReg, PackRegs(rN), PackAux(9), GfVec4f(0));
            Emit(SVM_VECTOR_MATH, dVec, d, PackRegs(unit), PackAux(5), GfVec4f(0), GfVec4f(way[0], way[1], way[2], 0.0f));
            return d;
        }
        if (id == "cycles_get_vector_component") {
            Reg rV = kNoReg;
            GfVec3f const v = InputColor(n, {"vector"}, GfVec3f(0), false, rV, depth);
            Reg d = AllocReg();
            Emit(SVM_SEP_COMB, d, kNoReg, PackRegs(rV), PackAux(0, uint32_t(std::clamp(p.Float("index", 0.0f), 0.0f, 2.0f))),
                 GfVec4f(v[0], v[1], v[2], 1.0f));
            return d;
        }
        if (id == "cycles_volume_info") {   // a volume's own grids: nothing on a surface, as in Cycles
            Reg d = AllocReg();
            Emit(SVM_CONST4, d, kNoReg, PackRegs(kNoReg), 0, GfVec4f(0.0f, 0.0f, 0.0f, 1.0f));
            return d;
        }

        // Texture Coordinate / UVMap
        if (id.find("tex_coord") != std::string::npos || id.find("uvmap") != std::string::npos ||
            id.find("texture_coordinate") != std::string::npos) {
            uint32_t sub = 0;
            if (outSock == "object") sub = 1;
            else if (outSock == "generated") sub = 2;
            else if (outSock == "normal") sub = 3;
            else if (outSock == "position" || outSock == "world") sub = 4;
            else if (outSock == "incoming") sub = 5;
            else if (outSock == "tangent") sub = 6;
            Reg d = AllocReg();
            Emit(SVM_TEX_COORD, d, kNoReg, PackRegs(kNoReg), PackAux(sub), GfVec4f(0));
            return d;
        }

        // Mapping (Location, Rotation, Scale)
        if (id.find("mapping") != std::string::npos) {
            Reg rVec = CompileSocket(n, {"vector", "in"}, false, depth);
            GfVec3f loc = p.Color("location", GfVec3f(0));
            GfVec3f rot = p.Color("rotation", GfVec3f(0));
            GfVec3f scl = p.Color("scale", GfVec3f(1));
            // one that varies over the surface (an Object info's Random moving each board's grain): its register
            auto const varying = [&](char const *name) {
                HdMaterialRelationship const *w = FindRelAny(net, n.path, {name});
                return w && !WiredConstant(net, *w) ? CompileSocket(n, {name}, false, depth) : kNoReg;
            };
            Reg rLoc = varying("location"), rRot = varying("rotation"), rScl = varying("scale");
            std::string vt = Lower(p.String("vector_type", "point"));
            float vtype = (vt == "texture") ? 1.0f : (vt == "vector") ? 2.0f : (vt == "normal") ? 3.0f : 0.0f;
            uint32_t off = PushData4(GfVec4f(loc[0], loc[1], loc[2], vtype));
            PushData4(GfVec4f(rot[0], rot[1], rot[2], 0.0f));
            PushData4(GfVec4f(scl[0], scl[1], scl[2], 0.0f));
            Reg d = AllocReg();
            Emit(SVM_MAPPING, d, kNoReg, PackRegs(rVec, rLoc, rRot, rScl), PackAux(0, off), GfVec4f(0));
            return d;
        }

        // Image Texture (single + UDIM)
        if (id.find("image_texture") != std::string::npos || HasTextureParam(n)) {
            std::string path;
            for (char const *k : {"filename", "file"}) {
                if (VtValue const *v = p.FindCI(k)) {
                    path = AssetPath(*v);
                    if (!path.empty()) break;
                }
            }
            if (path.empty()) {
                Reg d = AllocReg();
                Emit(SVM_CONST4, d, kNoReg, PackRegs(kNoReg), 0, GfVec4f(0.8f, 0.0f, 0.8f, 1.0f));
                return d;
            }
            Reg rVec = CompileSocket(n, {"vector", "texcoord"}, false, depth);
            Reg dCol = AllocReg();
            Reg dAlp = AllocReg();
            uint32_t nodeIdx = uint32_t(TargetNodes().size());
            bool isUdim = (path.find("<UDIM>") != std::string::npos || path.find("<udim>") != std::string::npos);
            uint32_t udimDataOff = 0;
            if (isUdim) {
                udimDataOff = PushData4(GfVec4f(0));  // patched with tileCount + fallback texId in _SyncScene
                for (uint32_t i = 0; i < kUdimTileRows; ++i) PushData4(GfVec4f(0));
            }
            Emit(SVM_IMAGE_TEX, dCol, dAlp, PackRegs(rVec), PackAux(isUdim ? 1u : 0u, isUdim ? udimDataOff : RT_TEX_NONE),
                 GfVec4f(0));
            // Respect the node's authored colorspace: Rostrum exports 8-bit color images as colorspace="data"
            // followed by an explicit cycles_gamma(2.2) decode node, so hardware sRGB decode would double-gamma!
            std::string csLow = Lower(p.String("colorspace", p.String("sourcecolorspace", "")));
            bool texSrgb = srgb;
            if (csLow == "data" || csLow == "non-color" || csLow == "raw" || csLow == "linear") {
                texSrgb = false;
            } else if (csLow == "srgb" || csLow == "__builtin_srgb") {
                texSrgb = true;
            }
            mat.svmTexRefs.push_back(SvmTexRef{path, texSrgb, nodeIdx, compilingBump, isUdim});
            cache[n.path.GetString() + "#color" + (compilingBump ? "@b" : "@s")] = dCol;
            cache[n.path.GetString() + "#rgb" + (compilingBump ? "@b" : "@s")] = dCol;
            cache[n.path.GetString() + "#alpha" + (compilingBump ? "@b" : "@s")] = dAlp;
            return (outSock == "alpha" || outSock == "a") ? dAlp : dCol;
        }

        // White Noise Texture (check BEFORE noise_texture so "white_noise" is not caught by "noise")
        if (id.find("white_noise") != std::string::npos) {
            Reg rVec = CompileSocket(n, {"vector"}, false, depth);
            Reg dVal = AllocReg(), dCol = AllocReg();
            Emit(SVM_WHITE_NOISE, dVal, dCol, PackRegs(rVec), 0, GfVec4f(0));
            return (outSock == "color") ? dCol : dVal;
        }

        // Noise Texture
        if (id.find("noise_texture") != std::string::npos || id.find("noise") != std::string::npos) {
            Reg rVec = CompileSocket(n, {"vector"}, false, depth);
            Reg rSc = kNoReg, rDet = kNoReg, rRgh = kNoReg;
            float sc = InputFloat(n, {"scale"}, 5.0f, rSc, depth);
            float det = InputFloat(n, {"detail"}, 2.0f, rDet, depth);
            float rgh = InputFloat(n, {"roughness"}, 0.5f, rRgh, depth);
            float dist = p.Float("distortion", 0.0f);
            // Cycles 4's Lacunarity (default 2) and Normalize (default on); p1.z = 1 marks them authored so an old
            // program (p1 all 0) still reads as lacunarity 2, normalized.
            float lac = p.Float("lacunarity", 2.0f);
            float normalize = p.Float("normalize", 1.0f) > 0.5f ? 1.0f : 0.0f;
            Reg dFac = AllocReg(), dCol = AllocReg();
            Emit(SVM_NOISE_TEX, dFac, dCol, PackRegs(rVec, rSc, rDet, rRgh), PackAux(0), GfVec4f(sc, det, rgh, dist),
                 GfVec4f(lac, normalize, 1.0f, 0.0f));
            cache[n.path.GetString() + "#fac" + (compilingBump ? "@b" : "@s")] = dFac;
            cache[n.path.GetString() + "#color" + (compilingBump ? "@b" : "@s")] = dCol;
            return (outSock == "color" || outSock == "rgb") ? dCol : dFac;
        }

        // Voronoi Texture
        if (id.find("voronoi") != std::string::npos) {
            Reg rVec = CompileSocket(n, {"vector"}, false, depth);
            Reg rSc = kNoReg, rSm = kNoReg, rRn = kNoReg;
            float sc = InputFloat(n, {"scale"}, 5.0f, rSc, depth);
            float sm = InputFloat(n, {"smoothness"}, 1.0f, rSm, depth);
            float rn = InputFloat(n, {"randomness"}, 1.0f, rRn, depth);
            // feature (svm.slang svmVoronoi3): 0 = F1, 1 = Smooth F1, 2 = Distance to Edge, 3 = F2, 4 = N-Sphere
            // Radius (drawn as F1); +16 = the second output is Position instead of Color
            std::string ft = Lower(p.String("feature", "f1"));
            uint32_t sub = (ft.find("edge") != std::string::npos)     ? 2u
                           : (ft.find("smooth") != std::string::npos) ? 1u
                           : (ft == "f2")                             ? 3u
                           : (ft.find("sphere") != std::string::npos) ? 4u
                                                                      : 0u;
            std::string mt = Lower(p.String("metric", "euclidean"));
            float metric = (mt == "manhattan") ? 1.0f : (mt == "chebychev" || mt == "chebyshev") ? 2.0f
                           : (mt == "minkowski") ? 3.0f : 0.0f;
            float expo = p.Float("exponent", 0.5f);
            bool const wantPos = (outSock == "position");
            std::string const tag = compilingBump ? "@b" : "@s";
            if (wantPos) {
                Reg dDist = AllocReg(), dPos = AllocReg();
                Emit(SVM_VORONOI_TEX, dDist, dPos, PackRegs(rVec, rSc, rSm, rRn), PackAux(sub | 16u),
                     GfVec4f(sc, sm, rn, metric), GfVec4f(expo, 0, 0, 0));
                cache[n.path.GetString() + "#position" + tag] = dPos;
                return dPos;
            }
            Reg dDist = AllocReg(), dCol = AllocReg();
            Emit(SVM_VORONOI_TEX, dDist, dCol, PackRegs(rVec, rSc, rSm, rRn), PackAux(sub),
                 GfVec4f(sc, sm, rn, metric), GfVec4f(expo, 0, 0, 0));
            cache[n.path.GetString() + "#distance" + tag] = dDist;
            cache[n.path.GetString() + "#color" + tag] = dCol;
            return (outSock == "color") ? dCol : dDist;
        }

        // Brick Texture
        if (id.find("brick") != std::string::npos) {
            Reg rVec = CompileSocket(n, {"vector"}, false, depth);
            Reg rC1 = kNoReg, rC2 = kNoReg;
            GfVec3f c1 = InputColor(n, {"color1", "a"}, GfVec3f(0.8f), srgb, rC1, depth);
            GfVec3f c2 = InputColor(n, {"color2", "b"}, GfVec3f(0.2f), srgb, rC2, depth);
            GfVec3f mo = p.Color("mortar", GfVec3f(0.05f));
            uint32_t off = PushData4(GfVec4f(mo[0], mo[1], mo[2], 0.0f));
            PushData4(GfVec4f(p.Float("scale", 5.0f), p.Float("mortar_size", 0.02f), p.Float("brick_width", 0.5f),
                              p.Float("row_height", 0.25f)));
            PushData4(GfVec4f(p.Float("offset", 0.5f), p.Float("bias", 0.0f), p.Float("mortar_smooth", 0.0f),
                              p.Float("offset_frequency", 2.0f)));
            GfVec3f const rate = PlaceRate(net, n, {"vector"}).value_or(GfVec3f(0));
            PushData4(GfVec4f(rate[0], rate[1], 0.0f, 0.0f));   // what the pixel's width is measured by (svm.slang)
            Reg dCol = AllocReg(), dFac = AllocReg();
            Emit(SVM_BRICK_TEX, dCol, dFac, PackRegs(rVec, rC1, rC2), PackAux(0, off),
                 GfVec4f(c1[0], c1[1], c1[2], 1.0f), GfVec4f(c2[0], c2[1], c2[2], 1.0f));
            cache[n.path.GetString() + "#color" + (compilingBump ? "@b" : "@s")] = dCol;
            cache[n.path.GetString() + "#fac" + (compilingBump ? "@b" : "@s")] = dFac;
            return (outSock == "fac") ? dFac : dCol;
        }

        // Wave Texture
        if (id.find("wave") != std::string::npos) {
            Reg rVec = CompileSocket(n, {"vector"}, false, depth);
            Reg rSc = kNoReg, rDist = kNoReg, rPh = kNoReg;
            float sc = InputFloat(n, {"scale"}, 5.0f, rSc, depth);
            float dist = InputFloat(n, {"distortion"}, 0.0f, rDist, depth);
            float ph = InputFloat(n, {"phase", "phase_offset"}, 0.0f, rPh, depth);
            float det = p.Float("detail", 2.0f);
            float detScale = p.Float("detail_scale", 1.0f);
            float detRough = p.Float("detail_roughness", 0.5f);
            std::string wt = Lower(p.String("wave_type", "bands"));
            std::string bd = Lower(p.String("bands_direction", p.String("rings_direction", "x")));
            std::string pf = Lower(p.String("profile", p.String("wave_profile", "sine")));
            uint32_t wtU = (wt == "rings") ? 1u : 0u;
            uint32_t axU = (bd == "y") ? 1u : (bd == "z") ? 2u : (bd == "diagonal" || bd == "spherical") ? 3u : 0u;
            uint32_t pfU = (pf == "saw") ? 1u : (pf == "tri" || pf == "triangle") ? 2u : 0u;
            uint32_t sub = wtU | (axU << 2) | (pfU << 4);
            Reg d = AllocReg();
            Emit(SVM_WAVE_TEX, d, kNoReg, PackRegs(rVec, rSc, rDist, rPh), PackAux(sub),
                 GfVec4f(sc, dist, det, ph), GfVec4f(detScale, detRough, 0.0f, 0.0f));
            return d;
        }

        // Gradient / Checker / White Noise
        if (id.find("gradient") != std::string::npos) {
            Reg rVec = CompileSocket(n, {"vector"}, false, depth);
            std::string gt = Lower(p.String("gradient_type", "linear"));
            uint32_t sub = 0;
            if (gt == "quadratic") sub = 1;
            else if (gt == "easing") sub = 2;
            else if (gt == "diagonal") sub = 3;
            else if (gt == "spherical") sub = 4;
            else if (gt == "quadratic_sphere") sub = 5;
            else if (gt == "radial") sub = 6;
            Reg d = AllocReg();
            Emit(SVM_GRADIENT_TEX, d, kNoReg, PackRegs(rVec), PackAux(sub), GfVec4f(0));
            return d;
        }
        if (id.find("checker") != std::string::npos) {
            Reg rVec = CompileSocket(n, {"vector"}, false, depth);
            Reg rC1 = kNoReg, rC2 = kNoReg, rSc = kNoReg;
            GfVec3f c1 = InputColor(n, {"color1"}, GfVec3f(0.8f), srgb, rC1, depth);
            GfVec3f c2 = InputColor(n, {"color2"}, GfVec3f(0.2f), srgb, rC2, depth);
            float sc = InputFloat(n, {"scale"}, 5.0f, rSc, depth);
            Reg dCol = AllocReg(), dFac = AllocReg();
            Emit(SVM_CHECKER_TEX, dCol, dFac, PackRegs(rVec, rC1, rC2, rSc), 0, GfVec4f(c1[0], c1[1], c1[2], sc),
                 GfVec4f(c2[0], c2[1], c2[2], 1.0f));
            return (outSock == "fac") ? dFac : dCol;
        }

        // RGB Ramp / Float Curve
        if (id.find("ramp") != std::string::npos || id.find("valtorgb") != std::string::npos ||
            id.find("float_curve") != std::string::npos) {
            bool isCurve = id.find("float_curve") != std::string::npos;
            Reg rFac = isCurve ? CompileSocket(n, {"value"}, false, depth) : CompileSocket(n, {"fac"}, false, depth);
            float fVal = p.Float(isCurve ? "value" : "fac", 0.5f);
            bool isConst = p.Float("interpolate", 1.0f) < 0.5f;
            std::vector<GfVec4f> stops;
            if (isCurve) {
                if (VtValue const *v = p.FindCI("curve"); v && v->IsHolding<VtArray<float>>()) {
                    auto const &arr = v->UncheckedGet<VtArray<float>>();
                    size_t nS = std::min<size_t>(arr.size(), 15);
                    for (size_t i = 0; i < nS; ++i) {
                        float pos = (nS > 1) ? float(i) / float(nS - 1) : 0.0f;
                        float val = arr[i * (arr.size() - 1) / std::max<size_t>(nS - 1, 1)];
                        stops.emplace_back(val, val, val, pos);
                    }
                }
            } else if (VtValue const *v = p.FindCI("ramp"); v && v->IsHolding<VtArray<GfVec3f>>()) {
                auto const &arr = v->UncheckedGet<VtArray<GfVec3f>>();
                VtArray<float> posArr;
                if (VtValue const *pv = p.FindCI("ramp_positions"); pv && pv->IsHolding<VtArray<float>>())
                    posArr = pv->UncheckedGet<VtArray<float>>();
                // Preserve full 256-entry Cycles uniform LUTs (O(1) direct indexing in svm.slang -> exact sharp stops like marble veins!)
                bool uniformLut = (arr.size() >= 16 && posArr.empty());
                if (uniformLut) {
                    size_t nS = std::min<size_t>(arr.size(), 256);
                    uint32_t off = PushData4(GfVec4f(float(nS), isConst ? 1.0f : 0.0f, 1.0f, 0.0f));
                    for (size_t i = 0; i < nS; ++i) {
                        size_t idx = (nS > 1) ? i * (arr.size() - 1) / (nS - 1) : 0;
                        GfVec3f c = arr[idx];
                        PushData4(GfVec4f(c[0], c[1], c[2], float(i) / float(std::max<size_t>(nS - 1, 1))));
                    }
                    Reg d = AllocReg();
                    Emit(SVM_RGB_RAMP, d, kNoReg, PackRegs(rFac), PackAux(0, off), GfVec4f(fVal, 0, 0, 0));
                    return d;
                }
                size_t nS = std::min<size_t>(arr.size(), 32);
                for (size_t i = 0; i < nS; ++i) {
                    size_t idx = (nS > 1) ? i * (arr.size() - 1) / (nS - 1) : 0;
                    float pos = (idx < posArr.size()) ? posArr[idx] : ((nS > 1) ? float(i) / float(nS - 1) : 0.0f);
                    GfVec3f c = arr[idx];
                    stops.emplace_back(c[0], c[1], c[2], pos);
                }
            }
            if (stops.empty()) stops.emplace_back(0.5f, 0.5f, 0.5f, 0.0f);
            uint32_t off = PushData4(GfVec4f(float(stops.size()), isConst ? 1.0f : 0.0f, 0.0f, 0.0f));
            for (auto const &s : stops) PushData4(s);
            Reg d = AllocReg();
            Emit(SVM_RGB_RAMP, d, kNoReg, PackRegs(rFac), PackAux(0, off), GfVec4f(fVal, 0, 0, 0));
            return d;
        }

        // Scalar Math
        if (id.find("vector_math") != std::string::npos) {
            Reg rA = kNoReg, rB = kNoReg, rS = kNoReg, rC = kNoReg;
            GfVec3f a = InputColor(n, {"vector1", "a"}, GfVec3f(0), false, rA, depth);
            GfVec3f b = InputColor(n, {"vector2", "b"}, GfVec3f(0), false, rB, depth);
            float sc = InputFloat(n, {"scale"}, 1.0f, rS, depth);
            std::string op = Lower(p.String("math_type", "add"));
            uint32_t sub = 0;
            if (op == "subtract") sub = 1;
            else if (op == "multiply") sub = 2;
            else if (op == "divide") sub = 3;
            else if (op == "cross_product" || op == "cross") sub = 4;
            else if (op == "dot_product" || op == "dot") sub = 5;
            else if (op == "distance") sub = 6;
            else if (op == "length") sub = 7;
            else if (op == "scale") sub = 8;
            else if (op == "normalize") sub = 9;
            else if (op == "absolute") sub = 10;
            else if (op == "minimum") sub = 11;
            else if (op == "maximum") sub = 12;
            else if (op == "floor") sub = 13;
            else if (op == "fraction") sub = 14;
            else if (op == "reflect") sub = 15;
            else if (op == "sine" || op == "sin") sub = 16;
            else if (op == "cosine" || op == "cos") sub = 17;
            else if (op == "tangent" || op == "tan") sub = 18;
            else if (op == "ceil") sub = 19;
            else if (op == "floored_modulo") sub = 20;
            else sub = OpNumber({{"multiply_add", 21}, {"project", 22}, {"refract", 23}, {"faceforward", 24}, {"wrap", 25},
                                 {"snap", 26}, {"power", 27}, {"sign", 28}, {"round", 29}, {"modulo", 30}}, op, 0u);
            uint32_t more = 0;   // the third vector, which these read and the first twenty don't
            if (sub >= 21u) {
                GfVec3f const c = InputColor(n, {"vector3", "c"}, GfVec3f(0), false, rC, depth);
                more = PushData4(GfVec4f(c[0], c[1], c[2], 0.0f));
            }
            Reg dVec = AllocReg(), dVal = AllocReg();
            Emit(SVM_VECTOR_MATH, dVec, dVal, PackRegs(rA, rB, rS, rC), PackAux(sub, more), GfVec4f(a[0], a[1], a[2], sc),
                 GfVec4f(b[0], b[1], b[2], 0.0f));
            return (outSock == "value") ? dVal : dVec;
        }
        if (id.find("math") != std::string::npos || id.find("squeeze") != std::string::npos) {
            Reg r1 = kNoReg, r2 = kNoReg, r3 = kNoReg;
            float v1 = InputFloat(n, {"value1", "boolean1", "value", "a"}, 0.0f, r1, depth);
            float v2 = InputFloat(n, {"value2", "boolean2", "b"}, 0.0f, r2, depth);
            float v3 = InputFloat(n, {"value3", "c"}, 0.0f, r3, depth);
            std::string op = Lower(p.String("math_type", "add"));
            uint32_t sub = 0;
            if (op == "subtract") sub = 1;
            else if (op == "multiply") sub = 2;
            else if (op == "divide" && id.find("integer") == std::string::npos) sub = 3;
            else if (op == "multiply_add") sub = 4;
            else if (op == "power") sub = 5;
            else if (op == "logarithm") sub = 6;
            else if (op == "sqrt") sub = 7;
            else if (op == "absolute") sub = 8;
            else if (op == "minimum") sub = 9;
            else if (op == "maximum") sub = 10;
            else if (op == "less_than") sub = 11;
            else if (op == "greater_than") sub = 12;
            else if (op == "sign") sub = 13;
            else if (op == "round") sub = 14;
            else if (op == "floor") sub = 15;
            else if (op == "ceil") sub = 16;
            else if (op == "fraction" || op == "fract") sub = 17;
            else if (op == "floored_modulo") sub = 18;
            else if (op == "sine" || op == "sin") sub = 19;
            else if (op == "cosine" || op == "cos") sub = 20;
            else if (op == "tangent" || op == "tan") sub = 21;
            else if (op == "smooth_min") sub = 22;
            else if (op == "exponent") sub = 23;
            else if (id.find("integer") != std::string::npos && op == "divide") sub = 48;
            else sub = OpNumber({{"arcsine", 24}, {"arccosine", 25}, {"arctangent", 26}, {"arctan2", 27}, {"inversesqrt", 28},
                                 {"inverse_sqrt", 28}, {"trunc", 29}, {"truncate", 29}, {"snap", 30}, {"wrap", 31},
                                 {"pingpong", 32}, {"compare", 33}, {"smooth_max", 34}, {"radians", 35}, {"toradians", 35},
                                 {"degrees", 36}, {"todegrees", 36}, {"sinh", 37}, {"cosh", 38}, {"tanh", 39}, {"modulo", 40},
                                 {"divide_floor", 49}, {"divide_ceil", 50}, {"divide_round", 51}, {"gcd", 52}, {"lcm", 53},
                                 {"and", 64}, {"or", 65}, {"not", 66}, {"nand", 67}, {"nor", 68}, {"xnor", 69}, {"xor", 70},
                                 {"imply", 71}, {"nimply", 72}, {"negate", 100}}, op, 0u);
            if (sub == 100u) {   // -a: a times -1
                sub = 2;
                v2 = -1.0f;
                r2 = kNoReg;
            }
            float useClamp = p.Float("use_clamp", 0.0f) > 0.5f ? 1.0f : 0.0f;
            Reg d = AllocReg();
            Emit(SVM_MATH, d, kNoReg, PackRegs(r1, r2, r3), PackAux(sub), GfVec4f(v1, v2, v3, useClamp));
            return d;
        }

        // Map Range
        if (id.find("map_range") != std::string::npos) {
            Reg rV = kNoReg, rF0 = kNoReg, rF1 = kNoReg, rT0 = kNoReg;
            float v = InputFloat(n, {"value"}, 0.5f, rV, depth);
            float f0 = InputFloat(n, {"from_min"}, 0.0f, rF0, depth);
            float f1 = InputFloat(n, {"from_max"}, 1.0f, rF1, depth);
            float t0 = InputFloat(n, {"to_min"}, 0.0f, rT0, depth);
            float t1 = p.Float("to_max", 1.0f);
            float cl = p.Float("clamp", 1.0f) > 0.5f ? 1.0f : 0.0f;
            std::string it = Lower(p.String("range_type", p.String("interpolation_type", "linear")));
            uint32_t sub = (it == "smoothstep") ? 2u : (it == "smootherstep") ? 3u : 0u;
            Reg d = AllocReg();
            Emit(SVM_MAP_RANGE, d, kNoReg, PackRegs(rV, rF0, rF1, rT0), PackAux(sub), GfVec4f(v, f0, f1, t0),
                 GfVec4f(t1, 0, cl, 0));
            return d;
        }

        // A decal's colour mix: the colour under it (IsDecalColorMix; Luna lays the decal itself)
        if (IsDecalColorMix(n)) {
            if (Reg r = CompileSocket(n, {"a"}, srgb, depth); r != kNoReg) return r;
            GfVec3f const a = p.Color("a", GfVec3f(0.8f));
            Reg d = AllocReg();
            Emit(SVM_CONST4, d, kNoReg, PackRegs(kNoReg), 0, GfVec4f(a[0], a[1], a[2], 1.0f));
            return d;
        }

        // Mix Color / Mix Float / Mix Vector
        if (id.find("mix_color") != std::string::npos || id.find("mix_float") != std::string::npos ||
            id.find("mix_vector") != std::string::npos || id == "cycles_mix") {
            // Bypass Rostrum's universal CopyTint wrapper (`fac` = `cycles_object_info.alpha` == 0)
            if (HdMaterialRelationship const *facRel = FindRelAny(net, n.path, {"fac", "mix", "factor"})) {
                if (HdMaterialNode const *fn = FindNode(net, facRel->inputId)) {
                    std::string fid = Lower(fn->identifier.GetString());
                    if (fid.find("object_info") != std::string::npos &&
                        Lower(facRel->inputName.GetString()) == "alpha") {
                        return CompileSocket(n, {"a", "bg", "color1", "value1"}, srgb, depth);
                    }
                }
            }
            Reg rF = kNoReg, rA = kNoReg, rB = kNoReg;
            float fac = InputFloat(n, {"fac", "mix", "factor"}, 0.5f, rF, depth);
            bool const byAxis = id.find("non_uniform") != std::string::npos;   // each axis by its own share
            if (byAxis && rF == kNoReg) {
                GfVec3f const f = p.Color("fac", GfVec3f(0.5f));
                rF = AllocReg();
                Emit(SVM_CONST4, rF, kNoReg, PackRegs(kNoReg), 0, GfVec4f(f[0], f[1], f[2], 1.0f));
            }
            GfVec3f a = InputColor(n, {"a", "bg", "color1", "value1"}, GfVec3f(0.5f), srgb, rA, depth);
            GfVec3f b = InputColor(n, {"b", "fg", "color2", "value2"}, GfVec3f(0.5f), srgb, rB, depth);
            std::string bt = Lower(p.String("blend_type", "mix"));
            uint32_t sub = 0;
            if (bt == "darken") sub = 1;
            else if (bt == "multiply") sub = 2;
            else if (bt == "burn" || bt == "color_burn") sub = 3;
            else if (bt == "lighten") sub = 4;
            else if (bt == "screen") sub = 5;
            else if (bt == "add") sub = 6;
            else if (bt == "overlay") sub = 7;
            else if (bt == "soft_light") sub = 8;
            else if (bt == "subtract") sub = 9;
            else if (bt == "divide") sub = 10;
            else if (bt == "difference") sub = 11;
            if (byAxis) sub = 12;
            float cl = (p.Float("clamp_result", p.Float("use_clamp", 0.0f)) > 0.5f) ? 1.0f : 0.0f;
            Reg d = AllocReg();
            Emit(SVM_MIX_COLOR, d, kNoReg, PackRegs(rF, rA, rB), PackAux(sub), GfVec4f(a[0], a[1], a[2], b[0]),
                 GfVec4f(fac, b[1], b[2], cl));
            return d;
        }

        // HSV
        if (id.find("hsv") != std::string::npos || id.find("hue_sat") != std::string::npos) {
            Reg rC = kNoReg, rH = kNoReg, rS = kNoReg, rV = kNoReg;
            GfVec3f c = InputColor(n, {"color"}, GfVec3f(1), srgb, rC, depth);
            float h = InputFloat(n, {"hue"}, 0.5f, rH, depth);
            float s = InputFloat(n, {"saturation"}, 1.0f, rS, depth);
            float v = InputFloat(n, {"value"}, 1.0f, rV, depth);
            float f = p.Float("fac", 1.0f);
            Reg d = AllocReg();
            Emit(SVM_HSV, d, kNoReg, PackRegs(rC, rH, rS, rV), 0, GfVec4f(c[0], c[1], c[2], 1.0f), GfVec4f(h, s, v, f));
            return d;
        }

        // Bright/Contrast, Gamma, Invert, BW
        if (id.find("brightness") != std::string::npos || id.find("gamma") != std::string::npos ||
            id.find("invert") != std::string::npos || id.find("rgb_to_bw") != std::string::npos) {
            Reg rC = kNoReg, rP1 = kNoReg, rP2 = kNoReg;
            GfVec3f c = InputColor(n, {"color"}, GfVec3f(0.5f), srgb, rC, depth);
            uint32_t sub = 0;
            float a1 = 0.0f, a2 = 0.0f;
            if (id.find("gamma") != std::string::npos) {
                sub = 1;
                a1 = InputFloat(n, {"gamma"}, 1.0f, rP1, depth);
            } else if (id.find("invert") != std::string::npos) {
                sub = 2;
                a1 = InputFloat(n, {"fac"}, 1.0f, rP1, depth);
            } else if (id.find("rgb_to_bw") != std::string::npos) {
                sub = 3;
            } else {
                a1 = InputFloat(n, {"bright"}, 0.0f, rP1, depth);
                a2 = InputFloat(n, {"contrast"}, 0.0f, rP2, depth);
            }
            Reg d = AllocReg();
            Emit(SVM_COLOR_UNARY, d, kNoReg, PackRegs(rC, rP1, rP2), PackAux(sub), GfVec4f(c[0], c[1], c[2], 1.0f),
                 GfVec4f(a1, a2, 0.0f, 0.0f));
            return d;
        }

        // Separate / Combine
        if (id.find("separate") != std::string::npos) {
            Reg rIn = CompileSocket(n, {"color", "vector", "image"}, srgb, depth);
            uint32_t comp = 0;
            if (outSock == "g" || outSock == "green" || outSock == "y") comp = 1;
            else if (outSock == "b" || outSock == "blue" || outSock == "z") comp = 2;
            else if (outSock == "a" || outSock == "alpha") comp = 3;
            Reg d = AllocReg();
            Emit(SVM_SEP_COMB, d, kNoReg, PackRegs(rIn), PackAux(0, comp), GfVec4f(0));
            return d;
        }
        if (id.find("combine") != std::string::npos) {
            Reg rx = kNoReg, ry = kNoReg, rz = kNoReg;
            float x = InputFloat(n, {"red", "r", "x", "in1"}, 0.0f, rx, depth);
            float y = InputFloat(n, {"green", "g", "y", "in2"}, 0.0f, ry, depth);
            float z = InputFloat(n, {"blue", "b", "z", "in3"}, 0.0f, rz, depth);
            Reg d = AllocReg();
            Emit(SVM_SEP_COMB, d, kNoReg, PackRegs(rx, ry, rz), PackAux(1), GfVec4f(x, y, z, 1.0f));
            return d;
        }

        // Attribute node (Cycles Attribute / MaterialX geompropvalue / Hair info › Colour): looks up any primvar
        // uploaded to gAttrTable/gAttrData by FNV-1a-64 hash of its name, with displayColor / rostrumColor fallback
        // for the legacy colour attribute names.
        if (id.size() >= 9 && id.compare(id.size() - 9, 9, "attribute") == 0) {
            std::string const name = p.String("attribute", p.String("attribute_name", ""));
            if (!name.empty()) return EmitAttribute(name, (outSock == "fac") ? 1u : (outSock == "alpha") ? 2u : 0u);
        }

        // Object Info / Geometry / Fresnel / LayerWeight / AO / Blackbody / Wavelength / Clamp / Bevel / NormalMap
        if (id.find("object_info") != std::string::npos) {
            uint32_t sub = 0;
            if (outSock == "location") sub = 1;
            else if (outSock == "color") sub = 2;
            else if (outSock == "alpha") sub = 3;
            else if (outSock == "object_index") sub = 4;
            else if (outSock == "material_index") sub = 5;
            Reg d = AllocReg();
            Emit(SVM_OBJECT_INFO, d, kNoReg, PackRegs(kNoReg), PackAux(sub), GfVec4f(0));
            return d;
        }
        if (id.find("clamp") != std::string::npos) {
            Reg rV = kNoReg, rMin = kNoReg, rMax = kNoReg;
            float v = InputFloat(n, {"value"}, 0.0f, rV, depth);
            float mn = InputFloat(n, {"min"}, 0.0f, rMin, depth);
            float mx = InputFloat(n, {"max"}, 1.0f, rMax, depth);
            // Reuse SVM_MAP_RANGE with to=[min,max] linear clamp, or MATH minmax. Simplest: MAP_RANGE [min,max]->[min,max] clamped!
            Reg d = AllocReg();
            Emit(SVM_MAP_RANGE, d, kNoReg, PackRegs(rV, rMin, rMax, rMin), PackAux(0), GfVec4f(v, mn, mx, mn),
                 GfVec4f(mx, 0.0f, 1.0f, 0.0f));
            return d;
        }
        if (id.find("bevel") != std::string::npos) {
            Reg rRad = kNoReg;
            float rad = InputFloat(n, {"radius"}, 0.05f, rRad, depth);
            Reg rN = CompileSocket(n, {"normal"}, false, depth);
            uint32_t samples = uint32_t(std::clamp(int(std::lround(p.Float("samples", 4.0f))), 1, 16));
            Reg d = AllocReg();
            Emit(SVM_BEVEL, d, kNoReg, PackRegs(rRad, rN), PackAux(samples), GfVec4f(rad, 0.0f, 0.0f, 0.0f));
            return d;
        }
        if (id.find("wavelength") != std::string::npos) {
            Reg rW = kNoReg;
            float wl = InputFloat(n, {"wavelength"}, 550.0f, rW, depth);
            // Approximate blackbody/spectral curve using blackbody-like helper handled inside SVM_BLACKBODY subOp=1
            Reg d = AllocReg();
            Emit(SVM_BLACKBODY, d, kNoReg, PackRegs(rW), PackAux(1u), GfVec4f(wl, 0, 0, 0));
            return d;
        }
        if (id.find("geometry") != std::string::npos) {
            uint32_t sub = 0;
            if (outSock == "normal") sub = 1;
            else if (outSock == "tangent") sub = 2;
            else if (outSock == "true_normal") sub = 3;
            else if (outSock == "incoming") sub = 4;
            else if (outSock == "backfacing") sub = 5;
            Reg d = AllocReg();
            Emit(SVM_GEOMETRY, d, kNoReg, PackRegs(kNoReg), PackAux(sub), GfVec4f(0));
            return d;
        }
        if (id.find("fresnel") != std::string::npos || id.find("layer_weight") != std::string::npos) {
            bool isLW = id.find("layer_weight") != std::string::npos;
            Reg rP = kNoReg;
            float param = InputFloat(n, {isLW ? "blend" : "ior"}, isLW ? 0.5f : 1.45f, rP, depth);
            Reg rN = CompileSocket(n, {"normal"}, false, depth);
            Reg dF = AllocReg(), dFac = AllocReg();
            Emit(SVM_FRESNEL_LAYER, dF, dFac, PackRegs(rP, rN), PackAux(isLW ? 1u : 0u), GfVec4f(param, 0, 0, 0));
            return (outSock == "facing") ? dFac : dF;
        }
        if (id.find("ambient_occlusion") != std::string::npos) {
            Reg rD = kNoReg, rC = kNoReg;
            float dist = InputFloat(n, {"distance"}, 0.4f, rD, depth);
            GfVec3f col = InputColor(n, {"color"}, GfVec3f(1), srgb, rC, depth);
            Reg dAo = AllocReg(), dCol = AllocReg();
            Emit(SVM_AMBIENT_OCCLUSION, dAo, dCol, PackRegs(rD, rC), 0, GfVec4f(dist, 0, 0, 0),
                 GfVec4f(col[0], col[1], col[2], 1.0f));
            return (outSock == "color") ? dCol : dAo;
        }
        if (id.find("blackbody") != std::string::npos) {
            Reg rT = kNoReg;
            float temp = InputFloat(n, {"temperature"}, 1500.0f, rT, depth);
            Reg d = AllocReg();
            Emit(SVM_BLACKBODY, d, kNoReg, PackRegs(rT), 0, GfVec4f(temp, 0, 0, 0));
            return d;
        }
        if (id.find("normal_map") != std::string::npos) {
            Reg rC = CompileSocket(n, {"color"}, false, depth);
            Reg rS = kNoReg;
            float str = InputFloat(n, {"strength"}, 1.0f, rS, depth);
            Reg d = AllocReg();
            Emit(SVM_NORMAL_MAP, d, kNoReg, PackRegs(rC, rS), 0, GfVec4f(str, 0, 0, 0));
            return d;
        }
        if (id.find("value") != std::string::npos || id == "cycles_rgb") {
            GfVec3f c = p.Color("value", p.Color("color", GfVec3f(p.Float("value", 0.5f))));
            Reg d = AllocReg();
            Emit(SVM_CONST4, d, kNoReg, PackRegs(kNoReg), 0, GfVec4f(c[0], c[1], c[2], 1.0f));
            return d;
        }

        // Generic pass-through (e.g. clamp/color adjust/etc.)
        for (char const *k : {"vector", "color", "a", "value", "value1", "in1", "input", "in"}) {
            if (Reg r = CompileSocket(n, {k}, srgb, depth); r != kNoReg) return r;
        }
        return kNoReg;
    }

    // Blender's Ray Portal BSDF (svm.slang SET_BSDF 21 to 23): its place and way where they are set, then its colour with
    // its share of the surface (the mix's factor, or what is left of it where the portal is the first shader; none: all).
    struct Share {
        float value = 1.0f;
        Reg wired = kNoReg;
    };
    void EmitPortal(HdMaterialNode const &n, Share const *share, bool rest, int depth)
    {
        for (auto const &[name, slot] : std::initializer_list<std::pair<char const *, uint32_t>>{{"position", 21u}, {"direction", 22u}}) {
            Reg r = kNoReg;
            GfVec3f const v = InputColor(n, {name}, GfVec3f(0.0f), false, r, depth);
            if (r != kNoReg || NodeParams{n.parameters}.FindCI(name))
                Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(r), PackAux(slot), GfVec4f(v[0], v[1], v[2], 0.0f));
        }
        Reg rC = kNoReg;
        GfVec3f const c = InputColor(n, {"color"}, GfVec3f(1.0f), true, rC, depth);
        Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(rC, share ? share->wired : kNoReg), PackAux(23), GfVec4f(c[0], c[1], c[2], 0.0f),
             GfVec4f(share ? share->value : 1.0f, rest ? 1.0f : 0.0f, 0.0f, 0.0f));
    }

    void CompileSurfaceTerminal(HdMaterialNode const &n, int depth = 0)
    {
        std::string id = Lower(n.identifier.GetString());
        if (id.find("principled_bsdf") != std::string::npos) {
            struct Slot {
                char const *sock;
                uint32_t slotId;
                bool srgb;
            };
            static constexpr Slot kSlots[] = {
                {"base_color", 0, true},          {"roughness", 1, false},          {"metallic", 2, false},
                {"ior", 3, false},                {"specular_ior_level", 4, false}, {"emission_color", 5, true},
                {"emission_strength", 6, false},  {"coat_weight", 7, false},        {"coat_roughness", 8, false},
                {"coat_ior", 9, false},           {"coat_tint", 10, true},          {"transmission_weight", 11, false},
                {"sheen_weight", 12, false},      {"sheen_roughness", 13, false},   {"sheen_tint", 14, true},
                {"alpha", 15, false},             {"subsurface_weight", 17, false}, {"subsurface_color", 18, true},
                {"anisotropic", 19, false},       {"subsurface_radius", 18, false}, {"specular_tint", 24, true},
                {"anisotropic_rotation", 25, false}, {"thin_film_thickness", 26, false}, {"coat_normal", 27, false},
            };
            auto isAlreadyDirectTex = [&](char const *sock) -> bool {
                HdMaterialRelationship const *r = FindRel(net, n.path, sock);
                if (!r) return false;
                HdMaterialNode const *cur = FindNode(net, r->inputId);
                std::string curOut = Lower(r->inputName.GetString());
                // Peel the decals' colour mixes (IsDecalColorMix): what lies under them
                while (cur && IsDecalColorMix(*cur)) {
                    r = FindRelAny(net, cur->path, {"a"});
                    if (!r) return true;  // a constant under the decals, already in m.baseColor (ResolveColor)
                    cur = FindNode(net, r->inputId);
                    curOut = Lower(r->inputName.GetString());
                }
                // Peel CopyTint wrapper
                if (cur && Lower(cur->identifier.GetString()).find("mix") != std::string::npos) {
                    if (HdMaterialRelationship const *fr = FindRelAny(net, cur->path, {"fac", "mix", "factor"})) {
                        if (HdMaterialNode const *fn = FindNode(net, fr->inputId);
                            fn && Lower(fn->identifier.GetString()).find("object_info") != std::string::npos &&
                            Lower(fr->inputName.GetString()) == "alpha") {
                            r = FindRelAny(net, cur->path, {"a", "bg", "color1", "value1"});
                            if (!r) return true;  // constant CopyTint baseColor already in m.baseColor!
                            cur = FindNode(net, r->inputId);
                            curOut = Lower(r->inputName.GetString());
                        }
                    }
                }
                if (!cur) return false;
                std::string cid = Lower(cur->identifier.GetString());
                if ((cid.find("image_texture") != std::string::npos || HasTextureParam(*cur)) &&
                    !FindRelAny(net, cur->path, {"vector", "texcoord"})) {
                    for (char const *k : {"filename", "file"}) {
                        if (VtValue const *v = NodeParams{cur->parameters}.FindCI(k)) {
                            std::string ap = AssetPath(*v);
                            if (ap.find("<UDIM>") == std::string::npos && ap.find("<udim>") == std::string::npos) {
                                std::string sname = sock;
                                if (sname == "base_color" || sname == "roughness" || sname == "metallic" ||
                                    sname == "emission_color" || sname == "alpha") {
                                    return true;
                                }
                            }
                        }
                    }
                }
                (void)curOut;
                return false;
            };
            for (Slot const &sl : kSlots) {
                if (isAlreadyDirectTex(sl.sock)) continue;
                // (a picture there is read without a program: ReadLookDevCycles)
                if ((sl.slotId == 24u || sl.slotId == 27u) && !FindTexture(net, n.path, sl.sock).empty()) continue;
                if (Reg r = CompileSocket(n, {sl.sock}, sl.srgb, depth); r != kNoReg) {
                    if (sl.slotId == 0u) mat.baseColorWired = true;
                    Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(r), PackAux(sl.slotId), GfVec4f(0));
                }
            }
            // OpenPBR geometry_coat_tangent (engine/src/mtlx.rs lowers it as Rostrum's own coat_tangent input): slot 20,
            // the anisotropic coat's tangent (world space; svm.slang gSvmCoatTangent), wired or an authored constant
            if (Reg rT = CompileSocket(n, {"coat_tangent"}, false, depth); rT != kNoReg) {
                Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(rT), PackAux(20), GfVec4f(0));
            } else if (NodeParams{n.parameters}.FindCI("coat_tangent")) {
                GfVec3f const t = NodeParams{n.parameters}.Color("coat_tangent", GfVec3f(0.0f));
                if (GfDot(t, t) > 1e-8f)
                    Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(kNoReg), PackAux(20), GfVec4f(t[0], t[1], t[2], 0.0f));
            }
            if (HdMaterialRelationship const *rel = FindRel(net, n.path, "normal")) {
                if (HdMaterialNode const *nsrc = FindNode(net, rel->inputId)) {
                    std::string nid = Lower(nsrc->identifier.GetString());
                    if (nid.find("bump") != std::string::npos) {
                        // Allow chaining Bevel / NormalMap into Bump.normal cleanly!
                        if (Reg rBaseN = CompileSocket(*nsrc, {"normal"}, false, depth + 1); rBaseN != kNoReg) {
                            Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(rBaseN), PackAux(16), GfVec4f(0));
                        }
                        // M3 §3 Step A: is the height's source already a value of the surface program?
                        Reg surfH = kNoReg;
                        if (HdMaterialRelationship const *hr = FindRel(net, nsrc->path, "height")) {
                            if (HdMaterialNode const *hs = FindNode(net, hr->inputId)) {
                                auto it = cache.find(hs->path.GetString() + "#" + Lower(hr->inputName.GetString()) +
                                                     "@s");
                                if (it != cache.end() && it->second != kNoReg && HeightMatchesSurface(*hs))
                                    surfH = it->second;
                            }
                        }
                        compilingBump = true;  // virtual registers keep counting: values stay distinct
                        cache.clear();
                        Reg rH = kNoReg, rStr = kNoReg, rDst = kNoReg;
                        float hDef = InputFloat(*nsrc, {"height"}, 0.0f, rH, depth + 1);
                        float str = InputFloat(*nsrc, {"strength"}, 0.5f, rStr, depth + 1);
                        float dst = InputFloat(*nsrc, {"distance"}, 0.1f, rDst, depth + 1);
                        if (rH != kNoReg) {
                            Reg dOut = AllocReg();
                            Emit(SVM_BUMP_HEIGHT, dOut, kNoReg, PackRegs(rH), 0, GfVec4f(hDef, str, dst, 0));
                            if (++bumpHeights == 1) fusedSurfVReg = surfH;
                        }
                        compilingBump = false;
                    } else if (Reg rN = CompileSocket(n, {"normal"}, false, depth); rN != kNoReg) {
                        Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(rN), PackAux(16), GfVec4f(0));
                    }
                }
            }
            return;
        }

        if (id.find("mix_closure") != std::string::npos || id.find("add_closure") != std::string::npos) {
            bool isAdd = id.find("add_closure") != std::string::npos;
            Reg rFac = kNoReg;
            float fac = isAdd ? 1.0f : InputFloat(n, {"fac"}, 0.5f, rFac, depth);
            HdMaterialRelationship const *c1 = FindRelAny(net, n.path, {"closure1"});
            HdMaterialRelationship const *c2 = FindRelAny(net, n.path, {"closure2"});
            HdMaterialNode const *n1 = c1 ? FindNode(net, c1->inputId) : nullptr;
            HdMaterialNode const *n2 = c2 ? FindNode(net, c2->inputId) : nullptr;
            // Blender's Translucent BSDF mixed in (a leaf, paper, a lampshade: Mix Shader of the surface and Translucent):
            // its share of the diffuse lobe (bsdf.slang's back-side Lambert), Factor for closure 2, 1 - Factor for
            // closure 1; Add Shader: half each (Luna's lobe splits the diffuse, it never adds energy). A wired Factor
            // takes its constant.
            auto translucentOf = [](HdMaterialNode const *t) {
                return t && Lower(t->identifier.GetString()).find("translucent") != std::string::npos;
            };
            if (translucentOf(n1) || translucentOf(n2)) {
                HdMaterialNode const *tn = translucentOf(n2) ? n2 : n1;
                HdMaterialNode const *other = translucentOf(n2) ? n1 : n2;
                float const share = isAdd ? 0.5f : (translucentOf(n2) ? fac : 1.0f - fac);
                if (other && !translucentOf(other)) CompileSurfaceTerminal(*other, depth + 1);
                NodeParams pt{tn->parameters};
                mat.translucentColor = pt.Color("color", GfVec3f(0.8f));
                mat.translucency = std::clamp(other ? share : 1.0f, 0.0f, 1.0f);
                return;
            }
            // A Ray Portal mixed in: the rest is the surface, and the portal takes its share of the rays. (Add Shader: half
            // each, as the Translucent's.)
            auto portalOf = [](HdMaterialNode const *t) {
                return t && Lower(t->identifier.GetString()).find("ray_portal") != std::string::npos;
            };
            if (portalOf(n1) || portalOf(n2)) {
                bool const second = portalOf(n2);
                HdMaterialNode const *other = second ? n1 : n2;
                if (other && !portalOf(other)) CompileSurfaceTerminal(*other, depth + 1);
                Share const share{isAdd ? 0.5f : fac, isAdd ? kNoReg : rFac};
                EmitPortal(second ? *n2 : *n1, &share, !second && !isAdd, depth);
                return;
            }
            if (n1) CompileSurfaceTerminal(*n1, depth + 1);
            if (n2) {
                std::string id2 = Lower(n2->identifier.GetString());
                if (id2.find("transparent") != std::string::npos) {
                    Emit(SVM_MIX_CLOSURE, kNoReg, kNoReg, PackRegs(rFac), PackAux(0), GfVec4f(fac, 0, 0, 0));
                } else if (id2.find("glass") != std::string::npos) {
                    NodeParams p2{n2->parameters};
                    Emit(SVM_MIX_CLOSURE, kNoReg, kNoReg, PackRegs(rFac), PackAux(1),
                         GfVec4f(fac, 0, 0, 0), GfVec4f(p2.Float("roughness", 0.05f), p2.Float("ior", 1.45f), 0, 0));
                } else if (id2.find("emission") != std::string::npos) {
                    Reg rEc = kNoReg, rEs = kNoReg;
                    GfVec3f ec = InputColor(*n2, {"color"}, GfVec3f(1), true, rEc, depth + 1);
                    float es = InputFloat(*n2, {"strength"}, 1.0f, rEs, depth + 1);
                    uint32_t off = PushData4(GfVec4f(ec[0], ec[1], ec[2], es));
                    Emit(SVM_MIX_CLOSURE, kNoReg, kNoReg, PackRegs(rFac, rEc, rEs), PackAux(2, off), GfVec4f(fac, 0, 0, 0));
                } else {
                    CompileSurfaceTerminal(*n2, depth + 1);
                }
            }
            return;
        }

        // Principled Hair / Hair BSDF (Wave 19): what is wired into its Colour (Direct coloring: a groom's Hair info ›
        // Colour = the `rostrumColor` Attribute, read per point from the strand's vertex colours) and Roughness runs
        // per hit, as Cycles evaluates the hair closure's inputs at the shading point. The constants stay in
        // RtMaterialData (the Sync hair branch); melanin / absorption parametrizations take no colour input.
        if (id.find("hair_bsdf") != std::string::npos) {
            std::string const param = Lower(NodeParams{n.parameters}.String("parametrization", "melanin_concentration"));
            bool const direct = param.find("melanin") == std::string::npos && param.find("absorption") == std::string::npos;
            if (direct) {
                if (Reg r = CompileSocket(n, {"color"}, true, depth); r != kNoReg) {
                    mat.baseColorWired = true;
                    Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(r), PackAux(0), GfVec4f(0));
                }
            }
            if (Reg r = CompileSocket(n, {"roughness"}, false, depth); r != kNoReg)
                Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(r), PackAux(1), GfVec4f(0));
            return;
        }
        if (id.find("ray_portal") != std::string::npos) {
            EmitPortal(n, nullptr, false, depth);
            return;
        }
        if (id.find("translucent_bsdf") != std::string::npos) {
            // Blender's Translucent BSDF alone: all its light goes through to the far side (bsdf.slang's back-side
            // Lambert lobe), none reflects
            NodeParams p{n.parameters};
            mat.translucentColor = p.Color("color", GfVec3f(0.8f));
            mat.baseColor = mat.translucentColor;
            mat.metallic = 0.0f;
            mat.transmission = 0.0f;
            mat.specularLevel = 0.0f;   // no reflection at all (Cycles' Translucent BSDF has no specular)
            mat.translucency = 1.0f;
            return;
        }
        if (id.find("glass_bsdf") != std::string::npos) {
            NodeParams p{n.parameters};
            GfVec3f col = p.Color("color", GfVec3f(1));
            float rgh = p.Float("roughness", 0.02f), ior = p.Float("ior", 1.5f);
            mat.baseColor = col; mat.roughness = rgh; mat.ior = ior; mat.transmission = 1.0f;
            if (Reg r = CompileSocket(n, {"color"}, true, depth); r != kNoReg) {
                mat.baseColorWired = true;
                Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(r), PackAux(0), GfVec4f(0));
            }
            Emit(SVM_CONST4, kNoReg, kNoReg, PackRegs(kNoReg), 0, GfVec4f(0));
            return;
        }
        if (id.find("emission") != std::string::npos) {
            Reg rC = kNoReg, rS = kNoReg;
            if (Reg r = CompileSocket(n, {"color"}, true, depth); r != kNoReg) {
                rC = r;
                Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(rC), PackAux(5), GfVec4f(0));
            }
            if (Reg r = CompileSocket(n, {"strength"}, false, depth); r != kNoReg) {
                rS = r;
                Emit(SVM_SET_BSDF, kNoReg, kNoReg, PackRegs(rS), PackAux(6), GfVec4f(0));
            }
            return;
        }
    }
};

// Returns the fused bump-height register (RtMaterialLookDev::fusedBumpHeightReg): a surface-program physical register,
// or -1.
int CompileCyclesGraphToSvm(HdMaterialNetwork const &net, HdMaterialNode const &terminal, RtMaterialData &m)
{
    SvmCompiler comp{net, m};
    comp.CompileSurfaceTerminal(terminal);
    comp.Finalize();
    return comp.fusedBumpHeightReg;
}

// Wave 18 (pool caustics FAULT-LOG #2): a Cycles volume terminal's absorption and scattering coefficients (per
// scene unit, per channel) and whether it emits, exactly as Cycles' SVM builds the closures (svm/closure.h):
//   Volume Coefficients (Rostrum's volumeCoefficients block, cycles_volume_coefficients): sigma_a = absorption_coeffs,
//     sigma_s = scatter_coeffs (Rostrum feeds each as colour x density through a Vector Math Scale), emission =
//     emission_coeffs;
//   Volume Absorption: sigma_a = (1 - color) x density (Blender's defaults: color 0.8, density 1), no scattering;
//   Volume Scatter: sigma_s = color x density, no absorption;
//   Principled Volume: sigma_s = color x density, sigma_a = max(1 - color, 0) x max(1 - sqrt(absorption_color), 0) x
//     density (defaults: color 0.5, density 1, absorption_color black), emission = emission_strength or
//     blackbody_intensity.
// An Add / Mix of volume closures takes the first volume node it finds (as ReadCyclesVolume).
struct CyclesVolumeCoefficients {
    bool found = false;
    GfVec3f sigmaA{0.0f, 0.0f, 0.0f};
    GfVec3f sigmaS{0.0f, 0.0f, 0.0f};
    bool emits = false;
};

GfVec3f MaxZero(GfVec3f c)
{
    return GfVec3f(std::max(c[0], 0.0f), std::max(c[1], 0.0f), std::max(c[2], 0.0f));
}

float MaxComponent(GfVec3f c)
{
    return std::max({c[0], c[1], c[2]});
}

CyclesVolumeCoefficients ReadCyclesVolumeCoefficients(HdMaterialNetwork const &vnet)
{
    CyclesVolumeCoefficients out;
    GfVec3f const one(1.0f, 1.0f, 1.0f);
    for (HdMaterialNode const &n : vnet.nodes) {
        std::string const idLow = Lower(n.identifier.GetString());
        if (idLow.find("volume_coefficients") != std::string::npos) {
            out.sigmaA = MaxZero(ResolveColor(vnet, n, "absorption_coeffs", one));
            out.sigmaS = MaxZero(ResolveColor(vnet, n, "scatter_coeffs", one));
            out.emits = MaxComponent(MaxZero(ResolveColor(vnet, n, "emission_coeffs", GfVec3f(0.0f)))) > 0.0f;
        } else if (idLow.find("volume_absorption") != std::string::npos) {
            float const density = std::max(ResolveFloat(vnet, n, "density", 1.0f), 0.0f);
            out.sigmaA = MaxZero(one - ResolveColor(vnet, n, "color", GfVec3f(0.8f, 0.8f, 0.8f))) * density;
        } else if (idLow.find("volume_scatter") != std::string::npos) {
            float const density = std::max(ResolveFloat(vnet, n, "density", 1.0f), 0.0f);
            out.sigmaS = MaxZero(ResolveColor(vnet, n, "color", GfVec3f(0.8f, 0.8f, 0.8f))) * density;
        } else if (idLow.find("principled_volume") != std::string::npos) {
            float const density = std::max(ResolveFloat(vnet, n, "density", 1.0f), 0.0f);
            GfVec3f const color = MaxZero(ResolveColor(vnet, n, "color", GfVec3f(0.5f, 0.5f, 0.5f)));
            GfVec3f const ac = MaxZero(ResolveColor(vnet, n, "absorption_color", GfVec3f(0.0f)));
            GfVec3f const acSqrt(std::sqrt(ac[0]), std::sqrt(ac[1]), std::sqrt(ac[2]));
            GfVec3f const a = MaxZero(one - color), b = MaxZero(one - acSqrt);
            out.sigmaS = color * density;
            out.sigmaA = GfVec3f(a[0] * b[0], a[1] * b[1], a[2] * b[2]) * density;
            out.emits = ResolveFloat(vnet, n, "emission_strength", 0.0f) > 0.0f ||
                        ResolveFloat(vnet, n, "blackbody_intensity", 0.0f) > 0.0f;
        } else {
            continue;
        }
        out.found = true;
        return out;
    }
    return out;
}

// Wave 8 (ATELIER #7): a Cycles volume terminal -> RtMaterialData's homogeneous volume (Cycles' socket names and
// defaults). Principled Volume: color, density, anisotropy, emission_strength, emission_color; Volume Scatter: color,
// density, anisotropy; Volume Absorption: density (no scattering: albedo 0). Wave 18: Volume Coefficients: the mean
// extinction (sigma_a + sigma_s) as the density, sigma_s / extinction as the albedo. An Add / Mix of them takes the
// first volume node it finds. Returns whether one was read.
bool ReadCyclesVolume(HdMaterialNetwork const &vnet, RtMaterialData &m)
{
    for (HdMaterialNode const &n : vnet.nodes) {
        std::string const idLow = Lower(n.identifier.GetString());
        if (idLow.find("volume_coefficients") != std::string::npos) {
            CyclesVolumeCoefficients const c = ReadCyclesVolumeCoefficients(vnet);
            GfVec3f const ext = c.sigmaA + c.sigmaS;
            m.hasVolume = true;
            m.volDensity = (ext[0] + ext[1] + ext[2]) / 3.0f;
            for (int k = 0; k < 3; ++k) m.volColor[k] = ext[k] > 0.0f ? std::clamp(c.sigmaS[k] / ext[k], 0.0f, 1.0f) : 0.0f;
            m.volAnisotropy = std::clamp(ResolveFloat(vnet, n, "anisotropy", 0.0f), -0.9f, 0.9f);
            return true;
        }
        bool const principled = idLow.find("principled_volume") != std::string::npos;
        bool const scatter = idLow.find("volume_scatter") != std::string::npos;
        bool const absorb = idLow.find("volume_absorption") != std::string::npos;
        if (!principled && !scatter && !absorb) continue;
        m.hasVolume = true;
        m.volDensity = std::max(ResolveFloat(vnet, n, "density", 1.0f), 0.0f);
        if (absorb) {
            m.volColor = GfVec3f(0.0f);
        } else {
            GfVec3f c = ResolveColor(vnet, n, "color", GfVec3f(0.5f, 0.5f, 0.5f));
            m.volColor = GfVec3f(std::clamp(c[0], 0.0f, 1.0f), std::clamp(c[1], 0.0f, 1.0f), std::clamp(c[2], 0.0f, 1.0f));
            m.volAnisotropy = std::clamp(ResolveFloat(vnet, n, "anisotropy", 0.0f), -0.9f, 0.9f);
        }
        if (principled) {
            m.volEmissionStrength = std::max(ResolveFloat(vnet, n, "emission_strength", 0.0f), 0.0f);
            m.volEmissionColor = ResolveColor(vnet, n, "emission_color", GfVec3f(1.0f, 1.0f, 1.0f));
        }
        return true;
    }
    return false;
}

// Wave 8 (ATELIER #7): the surface network's closure is Cycles' Transparent BSDF alone (light passes unchanged): the
// surface is invisible.
bool SurfaceIsTransparentOnly(HdMaterialNetwork const &net)
{
    bool transparent = false;
    for (HdMaterialNode const &n : net.nodes) {
        std::string const idLow = Lower(n.identifier.GetString());
        if (idLow.find("usdpreviewsurface") != std::string::npos) continue;   // a preview sibling (Storm's look)
        if (idLow.find("transparent_bsdf") != std::string::npos) {
            transparent = true;
        } else if (idLow.find("bsdf") != std::string::npos || idLow.find("emission") != std::string::npos ||
                   idLow.find("closure") != std::string::npos || idLow.find("surface") != std::string::npos) {
            return false;   // another closure (or a mix of closures) on the surface
        }
    }
    return transparent;
}

void ReadCyclesDisplacement(HdMaterialNetwork const &dnet, RtMaterialData &m)
{
    HdMaterialNode const *disp = nullptr;
    for (HdMaterialNode const &n : dnet.nodes) {
        std::string idLow = Lower(n.identifier.GetString());
        if (idLow.find("displacement") != std::string::npos) {
            disp = &n;
            break;
        }
    }
    if (!disp) return;

    NodeParams dp{disp->parameters};
    std::string method = Lower(dp.String("rostrum_method", "true"));
    if (method == "bump") m.displacementMethod = 1;
    else if (method == "both") m.displacementMethod = 3;
    else m.displacementMethod = 2; // "true" (or default for raw USD displacement terminals)

    using Move = RtMaterialData::Move;
    if (Lower(disp->identifier.GetString()).find("vector_displacement") != std::string::npos) {
        std::string const space = Lower(dp.String("space", "tangent"));
        m.displacementMove = space == "object" ? Move::Object : space == "world" ? Move::World : Move::Tangent;
    }
    bool const vector = m.displacementMove != Move::AlongNormal;
    m.displacementScale = dp.Float("scale", vector ? 1.0f : 0.05f);
    m.displacementMid = dp.Float("midlevel", vector ? 0.0f : 0.5f);
    if (std::abs(m.displacementScale) < 1e-6f) {
        m.displacementMethod = 0;
        return;
    }

    // Resolve height source: image texture first, else procedural height node
    m.displacementTex = FindTexture(dnet, disp->path, vector ? "vector" : "height");
    if (vector) {
        m.displacementVector = dp.Color("vector", GfVec3f(0.0f));
        for (HdMaterialNode const &n : dnet.nodes)
            if (!m.displacementTex.empty() && FindFile(n) == m.displacementTex)
                m.displacementSrgb = SvmCompiler::ImageTexSrgb(n, false);
    }
    if (!vector && m.displacementTex.empty()) {
        // Walk upstream from "height" through simple math/map_range/ramp wrappers to find procedural generator
        SdfPath cur = disp->path;
        for (int hops = 0; hops < 6; ++hops) {
            HdMaterialRelationship const *rel = nullptr;
            for (HdMaterialRelationship const &r : dnet.relationships) {
                if (r.outputId == cur) {
                    std::string on = Lower(r.outputName.GetString());
                    if (hops == 0 && on != "height") continue;
                    rel = &r;
                    break;
                }
            }
            if (!rel) break;
            HdMaterialNode const *src = FindNode(dnet, rel->inputId);
            if (!src) break;
            std::string sid = Lower(src->identifier.GetString());
            NodeParams sp{src->parameters};
            if (sid.find("noise") != std::string::npos) {
                m.displacementProcKind = 1;
                m.displacementProcScale = std::max(sp.Float("scale", 4.0f), 0.05f);
                m.displacementProcDetail = std::clamp(sp.Float("detail", 4.0f), 1.0f, 10.0f);
                m.displacementProcRoughness = std::clamp(sp.Float("roughness", 0.5f), 0.0f, 1.0f);
                break;
            } else if (sid.find("voronoi") != std::string::npos) {
                m.displacementProcKind = 2;
                m.displacementProcScale = std::max(sp.Float("scale", 4.0f), 0.05f);
                break;
            } else if (sid.find("wave") != std::string::npos) {
                m.displacementProcKind = 3;
                m.displacementProcScale = std::max(sp.Float("scale", 4.0f), 0.05f);
                break;
            } else if (sid.find("checker") != std::string::npos) {
                m.displacementProcKind = 4;
                m.displacementProcScale = std::max(sp.Float("scale", 4.0f), 0.05f);
                break;
            }
            cur = src->path;
        }
    }

    // For "bump" or "both", compile the height graph into bumpSvmNodes if surface has no explicit bump yet
    if ((m.displacementMethod == 1 || m.displacementMethod == 3) && m.bumpSvmNodes.empty()) {
        RtMaterialData tmp;
        tmp.svmData = m.svmData;
        SvmCompiler comp{dnet, tmp};
        comp.compilingBump = true;
        SvmCompiler::Reg rH = SvmCompiler::kNoReg;
        float hDef = 0.0f;
        if (vector) {
            // how far the move goes along the normal: the tangent frame's Y, or the world's or the object's own normal
            if (SvmCompiler::Reg rV = comp.CompileSocket(*disp, {"vector"}, false); rV != SvmCompiler::kNoReg) {
                SvmCompiler::Reg rN = SvmCompiler::kNoReg;
                if (m.displacementMove == Move::World) {
                    rN = comp.AllocReg();
                    comp.Emit(SVM_GEOMETRY, rN, SvmCompiler::kNoReg, SvmCompiler::PackRegs(SvmCompiler::kNoReg), SvmCompiler::PackAux(1), GfVec4f(0));
                } else if (m.displacementMove == Move::Object) {
                    rN = comp.AllocReg();
                    comp.Emit(SVM_TEX_COORD, rN, SvmCompiler::kNoReg, SvmCompiler::PackRegs(SvmCompiler::kNoReg), SvmCompiler::PackAux(3), GfVec4f(0));
                }
                SvmCompiler::Reg const rVec = comp.AllocReg();
                rH = comp.AllocReg();
                comp.Emit(SVM_VECTOR_MATH, rVec, rH, SvmCompiler::PackRegs(rV, rN), SvmCompiler::PackAux(5), GfVec4f(0), GfVec4f(0, 1, 0, 0));
            }
        } else {
            hDef = comp.InputFloat(*disp, {"height"}, m.displacementMid, rH, 0);
        }
        if (rH != SvmCompiler::kNoReg && m.displacementScale < 0.0f) {  // (the bump's distance is never below 0)
            SvmCompiler::Reg const rVec = comp.AllocReg(), rBack = comp.AllocReg();
            comp.Emit(SVM_VECTOR_MATH, rVec, rBack, SvmCompiler::PackRegs(rH), SvmCompiler::PackAux(5), GfVec4f(0), GfVec4f(-1, 0, 0, 0));
            rH = rBack;
        }
        if (rH != SvmCompiler::kNoReg) {
            SvmCompiler::Reg dOut = comp.AllocReg();
            comp.Emit(SVM_BUMP_HEIGHT, dOut, SvmCompiler::kNoReg, SvmCompiler::PackRegs(rH), 0,
                      GfVec4f(hDef, 1.0f, std::abs(m.displacementScale), 0.0f));
            comp.Finalize();
            if (!tmp.bumpSvmNodes.empty()) {
                m.bumpSvmNodes = std::move(tmp.bumpSvmNodes);
                m.svmData = std::move(tmp.svmData);
                for (SvmTexRef &tr : tmp.svmTexRefs) {
                    if (tr.isBump) m.svmTexRefs.push_back(std::move(tr));
                }
            }
        }
    }
}

void ReadUsdPreviewSurface(HdMaterialNetwork const &net, HdMaterialNode const &n, RtMaterialData &m)
{
    NodeParams p{n.parameters};
    m.baseColor = p.Color("diffuseColor", m.baseColor);
    m.metallic = p.Float("metallic", m.metallic);
    m.roughness = p.Float("roughness", m.roughness);
    m.ior = p.Float("ior", m.ior);
    m.coatWeight = p.Float("clearcoat", m.coatWeight);
    m.coatRoughness = p.Float("clearcoatRoughness", m.coatRoughness);
    m.opacity = p.Float("opacity", m.opacity);
    m.alphaThreshold = p.Float("opacityThreshold", m.alphaThreshold);
    GfVec3f em = p.Color("emissiveColor", GfVec3f(0));
    if (em[0] > 0.0f || em[1] > 0.0f || em[2] > 0.0f) {
        m.emission = em;
        m.emissionStrength = 1.0f;
    }

    m.baseColorTex = FindTexture(net, n.path, "diffuseColor");
    m.roughnessTex = FindTexture(net, n.path, "roughness");
    m.metallicTex = FindTexture(net, n.path, "metallic");
    m.emissionTex = FindTexture(net, n.path, "emissiveColor");
    m.opacityTex = FindTexture(net, n.path, "opacity");
    m.normalTex = FindTexture(net, n.path, "normal");
    if (!m.normalTex.empty()) m.normalMapIsTangent = true;
}

// A material read into texture slots (UsdPreviewSurface: one texture per GpuMaterial slot) draws only a UDIM's first
// tile there (renderPass.cpp ResolveUdimFirstTile). When a slot holds a UDIM, the material gets a small SVM program
// instead: each UDIM slot as an image node (svm.slang svmSampleImage: every tile, engine/src/udim.rs's table) into the
// Principled slot it fills, the normal map through a normal_map node, a height map through a bump. The other slots
// and every constant stay as read; a material with no UDIM is untouched. Returns the fused bump register (-1 = none).
int CompileUdimSlots(RtMaterialData &m)
{
    auto udim = [](std::string const &p) {
        return p.find("<UDIM>") != std::string::npos || p.find("<udim>") != std::string::npos;
    };
    if (!m.svmNodes.empty()) return -1;  // a graph already samples its own images
    struct Slot {
        std::string const *tex;
        char const *sock;
        char const *out;
    };
    Slot const slots[] = {
        {&m.baseColorTex, "base_color", "color"},
        {&m.roughnessTex, "roughness", "color"},
        {&m.metallicTex, "metallic", "color"},
        {&m.emissionTex, "emission_color", "color"},
        {&m.opacityTex, "alpha", m.opacityFromGrey ? "color" : "alpha"},
    };
    bool any = udim(m.normalTex) || udim(m.bumpTex);
    for (Slot const &s : slots) any = any || udim(*s.tex);
    if (!any) return -1;

    HdMaterialNetwork net;
    SdfPath const bsdf("/udim_slots/bsdf");
    int k = 0;
    auto image = [&](std::string const &path) {
        HdMaterialNode n;
        n.path = SdfPath("/udim_slots/image" + std::to_string(k++));
        n.identifier = TfToken("cycles_image_texture");
        n.parameters[TfToken("filename")] = VtValue(SdfAssetPath(path, path));
        net.nodes.push_back(n);
        return n.path;
    };
    auto wire = [&](SdfPath const &src, char const *out, SdfPath const &dst, char const *in) {
        HdMaterialRelationship r;
        r.inputId = src;
        r.inputName = TfToken(out);
        r.outputId = dst;
        r.outputName = TfToken(in);
        net.relationships.push_back(r);
    };
    for (Slot const &s : slots) {
        if (udim(*s.tex)) wire(image(*s.tex), s.out, bsdf, s.sock);
    }
    if (udim(m.normalTex)) {
        HdMaterialNode nm;
        nm.path = SdfPath("/udim_slots/normal_map");
        nm.identifier = TfToken("cycles_normal_map");
        nm.parameters[TfToken("strength")] = VtValue(1.0f);
        net.nodes.push_back(nm);
        wire(image(m.normalTex), "color", nm.path, "color");
        wire(nm.path, "normal", bsdf, "normal");
    } else if (udim(m.bumpTex)) {
        HdMaterialNode b;
        b.path = SdfPath("/udim_slots/bump");
        b.identifier = TfToken("cycles_bump");
        b.parameters[TfToken("strength")] = VtValue(m.bumpStrength);
        b.parameters[TfToken("distance")] = VtValue(m.bumpDistance);
        net.nodes.push_back(b);
        wire(image(m.bumpTex), "color", b.path, "height");
        wire(b.path, "normal", bsdf, "normal");
    }
    HdMaterialNode principled;
    principled.path = bsdf;
    principled.identifier = TfToken("cycles_principled_bsdf");
    net.nodes.push_back(principled);
    return CompileCyclesGraphToSvm(net, net.nodes.back(), m);
}

// --- M3 look-dev inputs (RtMaterialLookDev, prims.h) ---

// Whether `name` is authored on `n`: a value or a connection.
bool Authored(HdMaterialNetwork const &net, HdMaterialNode const &n, char const *name)
{
    return NodeParams{n.parameters}.FindCI(name) != nullptr || SourceNode(net, n.path, name) != nullptr;
}

// The image node feeding `inputName` of `nodePath` (same walk as FindTexture), for its colour space.
HdMaterialNode const *FindTextureNode(HdMaterialNetwork const &net, SdfPath const &nodePath, char const *inputName,
                                      int depth = 0)
{
    if (depth > 6) return nullptr;
    HdMaterialNode const *src = SourceNode(net, nodePath, inputName);
    if (!src) return nullptr;
    if (IsDecalColorMix(*src)) return FindTextureNode(net, src->path, "a", depth + 1);
    if (HasTextureParam(*src)) return src;
    for (char const *inKey :
         {"a", "color", "in1", "color1", "value1", "height", "input", "fg", "bg", "in", "b", "in2", "color2", "value2"}) {
        if (HdMaterialNode const *t = FindTextureNode(net, src->path, inKey, depth + 1)) return t;
    }
    return nullptr;
}

// A coat-only normal: Cycles' normal_map / bump node, or MaterialX normalmap / bump / heighttonormal, on the first of
// `sockets` that is connected.
void ReadCoatNormal(HdMaterialNetwork const &net, HdMaterialNode const &n, std::initializer_list<char const *> sockets,
                    RtCoatNormalData &out)
{
    out = RtCoatNormalData{};
    HdMaterialNode const *src = nullptr;
    for (char const *s : sockets)
        if ((src = SourceNode(net, n.path, s))) break;
    if (!src) return;
    std::string id = Lower(src->identifier.GetString());
    NodeParams p{src->parameters};
    HdMaterialNode const *img = nullptr;
    if (id.find("normal_map") != std::string::npos || id.find("normalmap") != std::string::npos) {
        out.kind = RtCoatNormalData::TangentNormalMap;
        out.strength = p.Float("strength", p.Float("scale", 1.0f));
        for (char const *k : {"color", "in"}) {
            if ((img = FindTextureNode(net, src->path, k))) break;
        }
    } else if (id.find("bump") != std::string::npos || id.find("heighttonormal") != std::string::npos) {
        out.kind = RtCoatNormalData::BumpHeight;
        out.strength = std::clamp(p.Float("strength", p.Float("scale", 1.0f)), 0.0f, 1.0f);
        out.distance = p.Float("distance", 0.1f);
        out.invert = p.Float("invert", 0.0f) > 0.5f;
        for (char const *k : {"height", "in"}) {
            if ((img = FindTextureNode(net, src->path, k))) break;
        }
    } else if (HasTextureParam(*src)) {
        // an image wired straight into the coat normal: a tangent-space normal map at full strength
        out.kind = RtCoatNormalData::TangentNormalMap;
        img = src;
    } else {
        return;  // a procedural coat normal: not handled here (the coat keeps the base normal)
    }
    if (img) {
        for (char const *k : {"filename", "file"}) {
            if (VtValue const *v = NodeParams{img->parameters}.FindCI(k)) {
                out.tex = AssetPath(*v);
                if (!out.tex.empty()) break;
            }
        }
        std::string cs = Lower(NodeParams{img->parameters}.String("colorspace",
                                                                  NodeParams{img->parameters}.String("sourcecolorspace", "")));
        out.texSrgb = cs == "srgb" || cs == "__builtin_srgb";
    }
    if (out.tex.empty() && out.kind == RtCoatNormalData::TangentNormalMap) out.kind = RtCoatNormalData::None;
}

void ReadLookDevCycles(HdMaterialNetwork const &net, HdMaterialNode const &n, RtMaterialLookDev &ld)
{
    ReadCoatNormal(net, n, {"coat_normal"}, ld.coatNormal);
    ld.specularTint = ResolveColor(net, n, "specular_tint", ld.specularTint);
    ld.specularTintTex = FindTexture(net, n.path, "specular_tint");
    if (Authored(net, n, "subsurface_anisotropy")) {
        ld.subsurfaceAnisotropy = ResolveFloat(net, n, "subsurface_anisotropy", 0.0f);
        ld.subsurfaceAnisotropyAuthored = true;
    }
    // Cycles' Principled has no medium depth: an absorption_distance on the node (Rostrum's own input) turns it on
    ld.absorptionDistance = ResolveFloat(net, n, "absorption_distance", 0.0f);
    ld.diffuseRoughness = std::clamp(ResolveFloat(net, n, "diffuse_roughness", 0.0f), 0.0f, 1.0f);
    // Cycles' Principled tints glass by its base colour (the Sync's default); a lowered MaterialX surface carries
    // its own transmission_color (white unless authored: mtlx.rs writes it)
    if (Authored(net, n, "transmission_color"))
        ld.transmissionColor = ResolveColor(net, n, "transmission_color", ld.transmissionColor);
    // OpenPBR 1.1 inputs a lowered MaterialX surface carries (engine/src/mtlx.rs; Cycles' Principled has none of them,
    // so a Cycles material keeps the defaults: a full-darkening, isotropic coat over a clear medium)
    if (Authored(net, n, "coat_darkening"))
        ld.coatDarkening = std::clamp(ResolveFloat(net, n, "coat_darkening", 1.0f), 0.0f, 1.0f);
    if (Authored(net, n, "coat_roughness_anisotropy"))
        ld.coatRoughnessAnisotropy = std::clamp(ResolveFloat(net, n, "coat_roughness_anisotropy", 0.0f), 0.0f, 1.0f);
    if (Authored(net, n, "transmission_scatter")) {
        GfVec3f const sc = ResolveColor(net, n, "transmission_scatter", GfVec3f(0.0f));
        ld.transmissionScatter = GfVec3f(std::max(sc[0], 0.0f), std::max(sc[1], 0.0f), std::max(sc[2], 0.0f));
    }
    if (Authored(net, n, "transmission_scatter_anisotropy"))
        ld.transmissionScatterAnisotropy = std::clamp(ResolveFloat(net, n, "transmission_scatter_anisotropy", 0.0f), -1.0f, 1.0f);
}

// --- MaterialX (LUNA-NEXT rank 7): the network lowered to Cycles nodes by engine/src/mtlx.rs ---

// The network's MaterialX surface (OpenPBR or Standard Surface nodedef), if any.
HdMaterialNode const *FindMaterialXSurface(HdMaterialNetwork const &net)
{
    for (HdMaterialNode const &n : net.nodes) {
        std::string const id = Lower(n.identifier.GetString());
        if (id.rfind("nd_", 0) == 0 &&
            (id.find("open_pbr_surface") != std::string::npos || id.find("standard_surface") != std::string::npos))
            return &n;
    }
    return nullptr;
}

// One value as mtlx.rs's `P` line tail ("f 0.5", "v 1 0 0", "s text", "a path"); empty = a type it does not read.
std::string MtlxValueText(VtValue const &v)
{
    std::ostringstream o;
    o.precision(9);
    if (v.IsHolding<float>()) o << "f " << v.UncheckedGet<float>();
    else if (v.IsHolding<double>()) o << "f " << v.UncheckedGet<double>();
    else if (v.IsHolding<int>()) o << "f " << v.UncheckedGet<int>();
    else if (v.IsHolding<bool>()) o << "f " << (v.UncheckedGet<bool>() ? 1 : 0);
    else if (v.IsHolding<GfVec2f>()) {
        GfVec2f const c = v.UncheckedGet<GfVec2f>();
        o << "v " << c[0] << ' ' << c[1];
    } else if (v.IsHolding<GfVec3f>()) {
        GfVec3f const c = v.UncheckedGet<GfVec3f>();
        o << "v " << c[0] << ' ' << c[1] << ' ' << c[2];
    } else if (v.IsHolding<GfVec3d>()) {
        GfVec3d const c = v.UncheckedGet<GfVec3d>();
        o << "v " << c[0] << ' ' << c[1] << ' ' << c[2];
    } else if (v.IsHolding<GfVec4f>()) {
        GfVec4f const c = v.UncheckedGet<GfVec4f>();
        o << "v " << c[0] << ' ' << c[1] << ' ' << c[2] << ' ' << c[3];
    } else if (v.IsHolding<TfToken>()) o << "s " << v.UncheckedGet<TfToken>().GetString();
    else if (v.IsHolding<std::string>()) o << "s " << v.UncheckedGet<std::string>();
    else if (v.IsHolding<SdfAssetPath>()) o << "a " << AssetPath(v);
    else return "";
    std::string t = o.str();
    std::replace(t.begin(), t.end(), '\n', ' ');
    return t;
}

using MtlxUnitMap = std::map<std::string, std::map<std::string, std::string>>;

// The network lowered to the Cycles nodes CompileCyclesGraphToSvm takes (mtlx.rs's lines both ways). What has no
// Cycles twin is said once per material.
HdMaterialNetwork LowerMaterialX(HdMaterialNetwork const &net, HdMaterialNode const &surface, SdfPath const &matId,
                                 float metersPerUnit, MtlxUnitMap const &units)
{
    std::string text;
    {
        // scene units per centimetre: OpenPBR's lengths are centimetres unless the input states a unit (mtlx.rs `U`/`D`)
        std::ostringstream u;
        u.precision(9);
        u << "U " << (0.01 / std::max(double(metersPerUnit), 1e-9)) << "\n";
        text += u.str();
    }
    for (HdMaterialNode const &n : net.nodes) text += "N " + n.path.GetString() + " " + n.identifier.GetString() + "\n";
    for (HdMaterialNode const &n : net.nodes) {
        for (auto const &[k, v] : n.parameters) {
            std::string const ks = k.GetString();
            if (ks.rfind("unit:", 0) == 0 && ks.size() > 5) {
                std::string u;
                if (v.IsHolding<TfToken>()) u = v.UncheckedGet<TfToken>().GetString();
                else if (v.IsHolding<std::string>()) u = v.UncheckedGet<std::string>();
                if (!u.empty()) text += "D " + n.path.GetString() + " " + ks.substr(5) + " " + u + "\n";
                continue;
            }
            std::string const val = MtlxValueText(v);
            if (!val.empty()) text += "P " + n.path.GetString() + " " + ks + " " + val + "\n";
        }
        if (auto uit = units.find(n.path.GetString()); uit != units.end()) {
            for (auto const &[inName, u] : uit->second) {
                if (!inName.empty() && !u.empty()) text += "D " + n.path.GetString() + " " + inName + " " + u + "\n";
            }
        }
    }
    for (HdMaterialRelationship const &r : net.relationships) {
        text += "R " + r.inputId.GetString() + " " + r.inputName.GetString() + " " + r.outputId.GetString() + " " +
                r.outputName.GetString() + "\n";
    }
    text += "T " + surface.path.GetString() + "\n";
    size_t const len = rt_mtlx_lower(text.c_str(), nullptr, 0);
    std::string out(len + 1, '\0');
    rt_mtlx_lower(text.c_str(), out.data(), out.size());
    out.resize(len);

    HdMaterialNetwork low;
    std::istringstream in(out);
    std::string line;
    std::string notes;
    auto node = [&](std::string const &path) -> HdMaterialNode * {
        for (HdMaterialNode &n : low.nodes)
            if (n.path.GetString() == path) return &n;
        return nullptr;
    };
    while (std::getline(in, line)) {
        if (line.size() < 2) continue;
        std::istringstream w(line.substr(2));
        switch (line[0]) {
        case 'N': {
            std::string path, id;
            w >> path >> id;
            if (!SdfPath::IsValidPathString(path)) break;
            HdMaterialNode n;
            n.path = SdfPath(path);
            n.identifier = TfToken(id);
            low.nodes.push_back(std::move(n));
            break;
        }
        case 'P': {
            std::string path, name, kind;
            w >> path >> name >> kind;
            HdMaterialNode *n = node(path);
            if (!n) break;
            std::string rest;
            std::getline(w, rest);
            if (!rest.empty() && rest[0] == ' ') rest.erase(0, 1);
            if (kind == "f") {
                n->parameters[TfToken(name)] = VtValue(std::strtof(rest.c_str(), nullptr));
            } else if (kind == "v") {
                std::istringstream vs(rest);
                float x[4] = {0, 0, 0, 0};
                int c = 0;
                while (c < 4 && (vs >> x[c])) ++c;
                if (c == 4) n->parameters[TfToken(name)] = VtValue(GfVec4f(x[0], x[1], x[2], x[3]));
                else n->parameters[TfToken(name)] = VtValue(GfVec3f(x[0], x[1], x[2]));
            } else if (kind == "s") {
                n->parameters[TfToken(name)] = VtValue(TfToken(rest));
            } else if (kind == "a") {
                n->parameters[TfToken(name)] = VtValue(SdfAssetPath(rest, rest));
            }
            break;
        }
        case 'R': {
            std::string src, srcOut, dst, dstIn;
            w >> src >> srcOut >> dst >> dstIn;
            if (!SdfPath::IsValidPathString(src) || !SdfPath::IsValidPathString(dst)) break;
            HdMaterialRelationship r;
            r.inputId = SdfPath(src);
            r.inputName = TfToken(srcOut);
            r.outputId = SdfPath(dst);
            r.outputName = TfToken(dstIn);
            low.relationships.push_back(std::move(r));
            break;
        }
        case 'W':
            notes += "\n  " + line.substr(2);
            break;
        default:
            break;
        }
    }
    if (!notes.empty())
        TF_WARN("Rostrum Fast RT: MaterialX material %s, drawn without:%s", matId.GetText(), notes.c_str());
    return low;
}

// rostrum:rt:full_indirect_detail on the material prim (an attribute or primvar the scene index hands over) or as an
// input on any node of its network.
bool ReadFullIndirectDetail(HdSceneDelegate *sd, SdfPath const &id, HdMaterialNetworkMap const *nm)
{
    auto truthy = [](VtValue const &v) {
        if (v.IsHolding<bool>()) return v.UncheckedGet<bool>();
        if (v.IsHolding<int>()) return v.UncheckedGet<int>() != 0;
        if (v.IsHolding<float>()) return v.UncheckedGet<float>() > 0.5f;
        if (v.IsHolding<double>()) return v.UncheckedGet<double>() > 0.5;
        return false;
    };
    if (nm) {
        for (auto const &[term, net] : nm->map)
            for (HdMaterialNode const &node : net.nodes)
                for (auto const &[k, v] : node.parameters)
                    if (Lower(k.GetString()).find("full_indirect_detail") != std::string::npos && truthy(v))
                        return true;
    }
    HdSceneIndexPrim prim = sd->GetRenderIndex().GetTerminalSceneIndex()->GetPrim(id);
    if (!prim.dataSource) return false;
    for (char const *name : {"rostrum:rt:full_indirect_detail", "rostrumFullIndirectDetail"}) {
        TfToken const key(name);
        if (auto ds = HdSampledDataSource::Cast(prim.dataSource->Get(key)))
            if (truthy(ds->GetValue(0.0f))) return true;
        if (auto ds = HdPrimvarsSchema::GetFromParent(prim.dataSource).GetPrimvar(key).GetPrimvarValue())
            if (truthy(ds->GetValue(0.0f))) return true;
    }
    return false;
}

}  // namespace

HdRostrumRTMaterial::~HdRostrumRTMaterial()
{
    std::lock_guard<std::mutex> g(_scene->lock);
    _scene->materials.erase(GetId());
    ++_scene->materialsVersion;
}

void HdRostrumRTMaterial::Sync(HdSceneDelegate *sd, HdRenderParam *, HdDirtyBits *bits)
{
    if (*bits & DirtyResource) {
        RtMaterialData m;
        RtMaterialLookDev ld;
        HdMaterialNetworkMap const *nmPtr = nullptr;
        std::optional<GfVec3f> volumeSigmaA;   // Wave 18: Beer-Lambert from the Cycles volume terminal (per scene unit)
        bool ownTransmissionColor = false;  // the surface has its own glass colour (MaterialX transmission_color)
        VtValue res = sd->GetMaterialResource(GetId());
        if (res.IsHolding<HdMaterialNetworkMap>()) {
            HdMaterialNetworkMap const &nm = res.UncheckedGet<HdMaterialNetworkMap>();
            nmPtr = &nm;
            auto it = nm.map.find(HdMaterialTerminalTokens->surface);
            if (it != nm.map.end()) {
                HdMaterialNetwork const &net = it->second;
                // FindCycles root sink closure first, then parse base principled parameters + compile full SVM DAG
                auto hasOutgoing = [&](SdfPath const &p) {
                    for (HdMaterialRelationship const &r : net.relationships) {
                        if (r.inputId == p) return true;
                    }
                    return false;
                };
                HdMaterialNode const *cyclesTerm = nullptr;
                for (HdMaterialNode const &n : net.nodes) {
                    std::string idLow = Lower(n.identifier.GetString());
                    if ((idLow.find("mix_closure") != std::string::npos ||
                         idLow.find("add_closure") != std::string::npos ||
                         idLow.find("principled_bsdf") != std::string::npos ||
                         idLow.find("glass_bsdf") != std::string::npos ||
                         idLow.find("ray_portal") != std::string::npos ||
                         idLow.find("translucent_bsdf") != std::string::npos) &&
                        !hasOutgoing(n.path)) {
                        cyclesTerm = &n;
                        break;
                    }
                }

                // Check for Chiang/Marschner Hair BSDF first so it isn't misread
                bool parsed = false;
                for (HdMaterialNode const &n : net.nodes) {
                    std::string idLow = Lower(n.identifier.GetString());
                    if (idLow.find("hair_bsdf") != std::string::npos) {
                        NodeParams hp{n.parameters};
                        m.isHair = true;
                        m.roughness = std::clamp(ResolveFloat(net, n, "roughness", 0.3f), 0.04f, 1.0f);
                        m.hairRadialRoughness = std::clamp(ResolveFloat(net, n, "radial_roughness", 0.3f), 0.04f, 1.0f);
                        m.ior = std::max(ResolveFloat(net, n, "ior", 1.55f), 1.05f);
                        // Cycles' Principled Hair `offset` socket is in radians (default 2 degrees; core materials.cpp
                        // author_hair writes offset_deg * pi / 180): no second degrees -> radians conversion
                        m.hairCuticleShiftRad = ResolveFloat(net, n, "offset", 2.0f * 3.1415926535f / 180.0f);
                        std::string param = Lower(hp.String("parametrization", "melanin_concentration"));
                        if (param.find("melanin") != std::string::npos) {
                            m.baseColorWired = true;
                            float mel = std::clamp(ResolveFloat(net, n, "melanin", 0.6f), 0.0f, 1.0f);
                            float red = std::clamp(ResolveFloat(net, n, "melanin_redness", 0.5f), 0.0f, 1.0f);
                            float conc = -std::log(std::max(1.0f - mel, 1e-4f));
                            float eu = conc * (1.0f - 0.5f * red) * 1.4f;
                            float ph = conc * (0.5f * red) * 1.6f;
                            m.baseColor = GfVec3f(
                                std::exp(-(0.419f * eu + 0.187f * ph)),
                                std::exp(-(0.697f * eu + 0.400f * ph)),
                                std::exp(-(1.370f * eu + 1.050f * ph)));
                        } else if (param.find("absorption") != std::string::npos) {
                            m.baseColorWired = true;
                            GfVec3f sig = ResolveColor(net, n, "absorption_coefficient", GfVec3f(0.25f, 0.52f, 1.36f));
                            m.baseColor = GfVec3f(std::exp(-sig[0]), std::exp(-sig[1]), std::exp(-sig[2]));
                        } else {
                            m.baseColor = ResolveColor(net, n, "color", m.baseColor);
                        }
                        m.baseColorTex = FindTexture(net, n.path, "color");
                        // Wave 19: a wired Colour / Roughness (a groom's per-point Hair info › Colour) runs per hit
                        // in the SVM program (CompileSurfaceTerminal's hair branch); the constants above are what
                        // a hit sees when nothing is wired. Before this the wire was resolved once to a constant,
                        // so every strand point got one colour (polyhaven_optics_portrait's silvertip brush).
                        if (SourceNode(net, n.path, "color") || SourceNode(net, n.path, "roughness"))
                            ld.fusedBumpHeightReg = CompileCyclesGraphToSvm(net, n, m);
                        parsed = true;
                        break;
                    }
                }
                // Next look for cycles_principled_bsdf (highest parity with Cycles)
                if (!parsed)
                for (HdMaterialNode const &n : net.nodes) {
                    std::string idLow = Lower(n.identifier.GetString());
                    if (idLow.find("principled_bsdf") != std::string::npos) {
                        ReadCyclesPrincipled(net, n, m);
                        ReadLookDevCycles(net, n, ld);
                        ld.fusedBumpHeightReg = CompileCyclesGraphToSvm(net, cyclesTerm ? *cyclesTerm : n, m);
                        parsed = true;
                        break;
                    }
                }
                if (!parsed && cyclesTerm) {
                    ld.fusedBumpHeightReg = CompileCyclesGraphToSvm(net, *cyclesTerm, m);
                    parsed = true;
                }
                // A MaterialX surface (OpenPBR / Standard Surface and its node graph): lowered to Cycles nodes and
                // compiled like them, so every texture, pattern and wire reaches the SVM program as authored
                if (!parsed) {
                    if (HdMaterialNode const *mx = FindMaterialXSurface(net)) {
                        MtlxUnitMap units;
                        {
                            std::lock_guard<std::mutex> ug(_scene->mtlxUnitsLock);
                            for (HdMaterialNode const &n : net.nodes) {
                                if (auto uit = _scene->mtlxUnits.find(n.path.GetString());
                                    uit != _scene->mtlxUnits.end())
                                    units.emplace(uit->first, uit->second);
                            }
                        }
                        HdMaterialNetwork const low =
                            LowerMaterialX(net, *mx, GetId(), _scene->metersPerUnit.load(), units);
                        if (HdMaterialNode const *pb = FindNode(low, mx->path)) {
                            ReadCyclesPrincipled(low, *pb, m);
                            ReadLookDevCycles(low, *pb, ld);
                            ownTransmissionColor = Authored(low, *pb, "transmission_color");
                            ld.fusedBumpHeightReg = CompileCyclesGraphToSvm(low, *pb, m);
                            parsed = true;
                        }
                    }
                }
                if (!parsed) {
                    for (HdMaterialNode const &n : net.nodes) {
                        std::string idLow = Lower(n.identifier.GetString());
                        if (idLow.find("usdpreviewsurface") != std::string::npos) {
                            ReadUsdPreviewSurface(net, n, m);
                            ld.fusedBumpHeightReg = CompileUdimSlots(m);
                            parsed = true;
                            break;
                        }
                    }
                }
                // Handle pure emission terminal (e.g. light cards / emissive shaders)
                if (!parsed) {
                    for (HdMaterialNode const &n : net.nodes) {
                        std::string idLow = Lower(n.identifier.GetString());
                        if (idLow.find("cycles_emission") != std::string::npos) {
                            NodeParams p{n.parameters};
                            m.baseColor = GfVec3f(0);
                            m.emission = p.Color("color", GfVec3f(1));
                            m.emissionStrength = p.Float("strength", 1.0f);
                            m.emissionTex = FindTexture(net, n.path, "color");
                            parsed = true;
                            break;
                        }
                    }
                }
                // Check for alpha threshold authored on a sibling preview node if not set
                for (HdMaterialNode const &n : net.nodes) {
                    if (Lower(n.identifier.GetString()).find("usdpreviewsurface") != std::string::npos) {
                        NodeParams p{n.parameters};
                        float thresh = p.Float("opacityThreshold", 0.0f);
                        if (thresh > 0.0f) m.alphaThreshold = thresh;
                    }
                }
            }
            if (auto dit = nm.map.find(HdMaterialTerminalTokens->displacement); dit != nm.map.end()) {
                ReadCyclesDisplacement(dit->second, m);
            }
            // Wave 8 (ATELIER #7): a volume terminal makes the mesh's bounds a Luna volume; with no surface (or only
            // a Transparent BSDF on it) the mesh itself is an invisible shell, as Cycles renders a "haze in a box"
            bool volumeRead = false;
            auto sit = nm.map.find(HdMaterialTerminalTokens->surface);
            bool const noSurface = (sit == nm.map.end()) || sit->second.nodes.empty();
            bool const transparentSurface = !noSurface && SurfaceIsTransparentOnly(sit->second);
            if (auto vit = nm.map.find(HdMaterialTerminalTokens->volume); vit != nm.map.end()) {
                // Wave 18 (pool caustics FAULT-LOG #2): an absorption-only volume (no scattering, no emission) inside
                // a refracting solid (water, honey, thick glass) is Beer-Lambert along every segment inside it, as
                // Cycles renders it: Luna's per-material sigma_a (wavefront.slang), not a volume over the mesh's
                // bounds. A scattering or emitting volume stays the homogeneous volume (ReadCyclesVolume).
                CyclesVolumeCoefficients const vc = ReadCyclesVolumeCoefficients(vit->second);
                bool const refractingSolid = !noSurface && !transparentSurface && m.transmission > 0.0f && !m.thinWalled;
                if (vc.found && refractingSolid && MaxComponent(vc.sigmaS) <= 0.0f && !vc.emits) {
                    if (MaxComponent(vc.sigmaA) > 0.0f) volumeSigmaA = vc.sigmaA;
                } else {
                    volumeRead = ReadCyclesVolume(vit->second, m);
                }
            }
            if ((volumeRead && noSurface) || transparentSurface) {
                m.opacity = 0.0f;
                m.transmission = 0.0f;
                m.emission = GfVec3f(0.0f);
                m.emissionStrength = 0.0f;
                m.svmNodes.clear();
                m.bumpSvmNodes.clear();
                m.svmData.clear();
                m.svmTexRefs.clear();
            }
        }
        // finish the look-dev values from the parsed material
        ld.subsurfaceAnisotropy = std::clamp(ld.subsurfaceAnisotropy, -0.9f, 0.9f);
        if (!ld.subsurfaceAnisotropyAuthored) ld.subsurfaceAnisotropy = 0.0f;
        ld.specularTint = GfVec3f(std::max(ld.specularTint[0], 0.0f), std::max(ld.specularTint[1], 0.0f),
                                  std::max(ld.specularTint[2], 0.0f));
        ld.absorptionDistance = std::max(ld.absorptionDistance, 0.0f);
        // MaterialX has its own transmission_color (default white); Cycles' glass colour is its base colour
        if (!ownTransmissionColor) ld.transmissionColor = m.baseColor;
        if (ld.absorptionDistance > 0.0f && !m.thinWalled && m.transmission > 0.0f) {
            // OpenPBR 1.1 translucent base medium: mu_t = -ln(T) / d, mu_s = S / d, mu_a = mu_t - mu_s, and when
            // min(mu_a) < 0, mu_a -= min(mu_a) (the extinction becomes mu_a + mu_s). S = 0 (every Cycles material,
            // an OpenPBR glass with no scatter): mu_a = mu_t, the Beer-Lambert medium as before.
            float const d = std::max(ld.absorptionDistance, 1e-4f);
            float minA = 0.0f;
            for (int c = 0; c < 3; ++c) {
                float const muT = -std::log(std::clamp(ld.transmissionColor[c], 1e-4f, 1.0f)) / d;
                ld.sigmaS[c] = ld.transmissionScatter[c] / d;
                ld.sigmaA[c] = muT - ld.sigmaS[c];
                minA = std::min(minA, ld.sigmaA[c]);
            }
            for (int c = 0; c < 3; ++c) ld.sigmaA[c] -= minA;
        }
        // Wave 18: the volume Cycles renders inside the solid wins over Rostrum's own absorption_distance input
        if (volumeSigmaA && !m.thinWalled && m.transmission > 0.0f) ld.sigmaA = *volumeSigmaA;
        ld.fullIndirectDetail = ReadFullIndirectDetail(sd, GetId(), nmPtr);
        if (m.svmNodes.empty() || m.bumpSvmNodes.empty()) ld.fusedBumpHeightReg = -1;

        std::lock_guard<std::mutex> g(_scene->lock);
        _lookDev = std::move(ld);
        m.version = ++_scene->materialsVersion;
        _scene->materials[GetId()] = std::move(m);
    }
    *bits = Clean;
}

PXR_NAMESPACE_CLOSE_SCOPE
