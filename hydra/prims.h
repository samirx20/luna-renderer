#pragma once

#include "scene.h"

#include <pxr/imaging/hd/basisCurves.h>
#include <pxr/imaging/hd/light.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/mesh.h>
#include <pxr/imaging/hd/points.h>

#include <cstdint>
#include <string>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

// ---------------------------------------------------------------------------------------------------------------------
// Luna v3 M3 look-dev authoring (M3 brief §3-§5), read at Sync by material.cpp / light.cpp and kept on the Hydra prims.
// RtMaterialData / RtLightData (scene.h) and the C ABI (rostrum_rt_ffi.h) are unchanged; M3's integration reaches these
// through the render index: renderIndex.GetSprim(HdPrimTypeTokens->material | <light type>, path) and a
// static_cast / dynamic_cast to HdRostrumRTMaterial / HdRostrumRTLight, then LookDev(). Sync runs before the render
// pass executes, so the values are current whenever the pass sees a bumped materialsVersion / lightsVersion.
// ---------------------------------------------------------------------------------------------------------------------

// A clearcoat-only normal (OpenPBR geometry_coat_normal, Cycles Principled coat_normal), independent of the base normal.
struct RtCoatNormalData {
    enum Kind : uint8_t { None = 0, TangentNormalMap = 1, BumpHeight = 2 };
    Kind kind = None;
    std::string tex;        // the image feeding it (tangent-space normal map, or a height image for a bump); "" = none
    bool texSrgb = false;   // its authored colour space says sRGB (normal / height data is normally raw: false)
    float strength = 1.0f;  // normal_map.strength, or bump.strength ([0, 1] in Cycles; 1 = full)
    float distance = 0.1f;  // bump.distance (object-space height scale, Cycles' default 0.1); unused for a normal map
    bool invert = false;    // bump.invert
};

struct RtMaterialLookDev {
    RtCoatNormalData coatNormal;

    // Specular tint: dielectric = tint of the specular (Fresnel) lobe, energy-conserving (OpenPBR specular_color,
    // Cycles Principled v4 specular_tint); conductor = F82 edge tint (OpenPBR's F82-tint conductor, Gulbrandsen-style
    // grazing hue): the metal's reflectance at 82 deg = Schlick(F0 = base colour, 82 deg) x specularTint.
    // Linear RGB, (1, 1, 1) = no tint (plain Schlick). specularTintTex: the image feeding it ("" = constant).
    GfVec3f specularTint{1.0f, 1.0f, 1.0f};
    std::string specularTintTex;

    // Henyey-Greenstein g of the subsurface random walk, clamped to [-0.9, 0.9]. Unauthored = 0, Cycles' and
    // OpenPBR's default (Wave 16: was 0.28, Luna's former hardcoded gSss, so Luna walked a different medium than
    // Cycles on the same unauthored material). Authored = OpenPBR
    // subsurface_scatter_anisotropy / Cycles Principled subsurface_anisotropy.
    float subsurfaceAnisotropy = 0.0f;
    bool subsurfaceAnisotropyAuthored = false;

    // Volumetric Beer-Lambert absorption inside a solid (not thin-walled) dielectric. absorptionDistance (scene units,
    // OpenPBR transmission_depth / authored absorption_distance) is the depth at which light keeps exactly
    // transmissionColor; 0 = off (the surface-only tint stays). sigmaA = -ln(max(transmissionColor, 1e-4)) /
    // max(absorptionDistance, 1e-4) per channel, per scene unit (0 when off or thin-walled): the shader attenuates
    // throughput by exp(-sigmaA * t) for each segment of length t travelled inside the medium.
    float absorptionDistance = 0.0f;
    GfVec3f transmissionColor{1.0f, 1.0f, 1.0f};  // OpenPBR transmission_color; Cycles: its base colour
    GfVec3f sigmaA{0.0f, 0.0f, 0.0f};
    // OpenPBR 1.1 transmission_scatter (S, the medium's scattering over transmission_depth) and its Henyey-Greenstein
    // anisotropy: with depth d > 0 the medium is mu_t = -ln(transmissionColor) / d, mu_s = S / d, mu_a = mu_t - mu_s
    // shifted up by -min(mu_a) when negative; sigmaA = mu_a, sigmaS = mu_s (per scene unit, 0 = a clear medium).
    GfVec3f transmissionScatter{0.0f, 0.0f, 0.0f};
    float transmissionScatterAnisotropy = 0.0f;
    GfVec3f sigmaS{0.0f, 0.0f, 0.0f};

    // OpenPBR 1.1 coat_darkening (1 = full: the default, and every Cycles material, whose coat always darkens) and
    // coat_roughness_anisotropy (0 = isotropic, as every Cycles coat).
    float coatDarkening = 1.0f;
    float coatRoughnessAnisotropy = 0.0f;

    // rostrum:rt:full_indirect_detail authored on the material (or on any node of its network): indirect-bounce SSS
    // and full secondary-bounce SVM detail for this material. The scene-wide render setting of the same name is the
    // render pass's (a renderer setting), not read here.
    bool fullIndirectDetail = false;

    // Wave 12: the diffuse lobe's own roughness (Cycles Principled diffuse_roughness, OpenPBR / MaterialX
    // base_diffuse_roughness), [0, 1]. Unauthored = 0 = Lambert, both references' default; > 0 = energy-preserving
    // Oren-Nayar (EON). Never the specular roughness: a rough specular dielectric keeps a Lambert base.
    float diffuseRoughness = 0.0f;

    // M3 §3 Step A (fused surface + bump height): the PHYSICAL register (0..47, svm.slang SVM_REG_COUNT) of the
    // surface SVM program (RtMaterialData::svmNodes) that, when the surface program ends, still holds exactly the
    // value the bump program's SVM_BUMP_HEIGHT reads as its height (src0) at tap 0 (the unperturbed point). M3 can then
    // skip the tap-0 run of bumpSvmNodes and read this register instead. -1 = no fusion: run the bump program at
    // every tap (the height is computed only in the bump graph, is a constant, comes from a displacement network, or
    // its register is overwritten later in the surface program).
    int fusedBumpHeightReg = -1;
};

// An LM-63 (.ies) photometric profile parsed and resampled onto a regular grid, ready to upload as an R16F texture.
// Rows = vertical angle theta (0 = straight down the light's -Z, Type C photometry; 180 = up), kRows over [0, 180] deg
// inclusive. Columns = horizontal angle phi, kCols over [0, 360) deg, measured from the light's +X towards +Y, with the
// file's symmetry (0 / 90 / 180 / 360 last horizontal angle) already unfolded. Values = candela / peakCandela (so the
// peak is 1), bilinear from the file's own angles; outside the file's vertical range 0.
struct RtIesProfile {
    static constexpr uint32_t kRows = 181;  // 1 deg steps
    static constexpr uint32_t kCols = 72;   // 5 deg steps (most files are 0 / 90 / 180 symmetric or 5-22.5 deg apart)
    bool valid = false;
    std::string error;           // why parsing failed ("" when valid)
    std::vector<float> grid;     // kRows * kCols, row-major (row = theta index)
    float peakCandela = 0.0f;    // the largest candela value (after the file's multiplier and ballast factor)
    float totalLumens = 0.0f;    // the file's lamp lumens x lamp count (-1 in the file = absolute photometry: 0 here)
    int photometricType = 1;     // 1 = C (the usual), 2 = B, 3 = A; B and A are resampled as if C (rare in practice)
};

struct RtLightLookDev {
    // --- Light linking (Blender / Cycles light sets, as core/src/light_extras.cpp builds them) ---
    // rostrumLightSets: bit i set = this light lights the items of receiver set i (1..63). An unlinked light has
    // lightLinked = false and lights everything. GPU form (M3 §4): GpuLight.linkMask = lightLinked ? lightSetMembership
    // : 0 (0 = global), GpuInstance.lightMask = 1 << receiverSet (0 for an unlinked item); a linked light skips an
    // instance when (lightMask & linkMask) == 0. A linked light of no set gets bit 63, which no item has.
    bool lightLinked = false;
    uint64_t lightSetMembership = ~uint64_t(0);
    // rostrumShadowMembership: bit j set = items of blocker set j (1..63; 0 = named by no shadow-linked light) cast
    // shadows from this light. Not shadow-linked = every item shadows it (all bits).
    bool shadowLinked = false;
    uint64_t shadowSetMembership = ~uint64_t(0);
    // UsdLux's own collections on the light (collection:lightLink / collection:shadowLink), as Hydra hands them
    // (HdCollectionsSchema membership expressions): the expression text ("" = none authored, which UsdLux reads as
    // includeRoot = everything) and the plain paths it includes / excludes (a pattern's prefix; a Complement or the
    // right side of a Difference flips include to exclude). Exact matching of wildcard patterns stays with the text.
    std::string lightLinkExpression;
    std::vector<SdfPath> lightLinkIncludes, lightLinkExcludes;
    std::string shadowLinkExpression;
    std::vector<SdfPath> shadowLinkIncludes, shadowLinkExcludes;
    // rostrum:lightsOnly (item ids, space-separated, as the 3D app authors them) when Hydra hands it to the light;
    // "" when not handed on (today only the light-set masks above reach Luna).
    std::string lightsOnly;

    // --- Textured area lights / gobos (inputs:texture:file) ---
    // RectLight / DiskLight: the emission image over the panel (u along +X / width, v along +Y / height, UsdLux).
    // SphereLight with shaping (a spot) or carrying a texture: a gobo projected over the cone (u, v from the direction's
    // angle off -Z, scaled so the cone's edge is the image's inscribed circle). "" = none.
    std::string textureFile;
    bool textureIsGobo = false;  // the texture is projected through a spot's cone (sphere light) rather than emitted

    // --- IES photometric profile (UsdLuxShapingAPI) ---
    std::string iesFile;         // shaping:ies:file, resolved ("" = none)
    float iesAngleScale = 0.0f;  // shaping:ies:angleScale (UsdLux: > 0 narrows, < 0 widens the profile; 0 = as is)
    bool iesNormalize = false;   // shaping:ies:normalize (scale so the profile emits the light's own power)
    RtIesProfile ies;            // the parsed file (re-parsed only when iesFile changes)

    // --- Light portals ---
    // A rect marked rostrum:portal (rostrumPortal, light_extras.cpp; or rostrum:isPortal) or a UsdLux PortalLight: a
    // window opening that guides dome sampling, never an emitter (its authored intensity is 0). portalWidth /
    // portalHeight: world-space size (the light's width / height x its transform's X / Y scale), centred at the
    // transform's origin, facing its -Z (UsdLux rect convention); portalXform = the light's world transform.
    bool isPortal = false;
    float portalWidth = 0.0f;
    float portalHeight = 0.0f;
    GfMatrix4d portalXform{1.0};
    // On a dome: the portal prims it names (UsdLux DomeLight_1 `portals`); empty = every portal in the scene.
    std::vector<SdfPath> domePortals;
};

class HdRostrumRTMesh final : public HdMesh {
public:
    HdRostrumRTMesh(SdfPath const &id, RtScene *scene) : HdMesh(id), _scene(scene) {}
    ~HdRostrumRTMesh() override;

    HdDirtyBits GetInitialDirtyBitsMask() const override { return HdChangeTracker::AllDirty; }
    HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override { return bits; }
    void _InitRepr(TfToken const &, HdDirtyBits *) override {}
    void Sync(HdSceneDelegate *sd, HdRenderParam *rp, HdDirtyBits *bits, TfToken const &repr) override;
    TfTokenVector const &GetBuiltinPrimvarNames() const override;

    // A face subset in a material of its own, drawn as a Luna mesh of its own (mesh_parts.h): its key in
    // RtScene::meshes (a child of the prim's path, never a stage prim) and its material.
    struct MaterialPart {
        SdfPath path;
        SdfPath material;
    };

private:
    RtScene *_scene;
    std::vector<MaterialPart> _parts;  // the subsets drawn apart at the last Sync (none: the mesh is one material)
    SdfPath _mainMaterial;             // the prim's own key's material when its faces are all in subsets, else empty
};

class HdRostrumRTCurves final : public HdBasisCurves {
public:
    HdRostrumRTCurves(SdfPath const &id, RtScene *scene) : HdBasisCurves(id), _scene(scene) {}
    ~HdRostrumRTCurves() override;

    HdDirtyBits GetInitialDirtyBitsMask() const override { return HdChangeTracker::AllDirty; }
    HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override { return bits; }
    void _InitRepr(TfToken const &, HdDirtyBits *) override {}
    void Sync(HdSceneDelegate *sd, HdRenderParam *rp, HdDirtyBits *bits, TfToken const &repr) override;
    TfTokenVector const &GetBuiltinPrimvarNames() const override;

private:
    RtScene *_scene;
};

// UsdGeomPoints / HdPoints (snow, dust, sparks, particle emitters): tessellated into smooth-normal spheres
// (icosahedron for <= 20k points, octahedron above) carrying per-point widths, displayColor/Opacity, velocities,
// and custom primvars so both Luna Path and Luna Raster draw particles with zero extra shaders.
class HdRostrumRTPoints final : public HdPoints {
public:
    HdRostrumRTPoints(SdfPath const &id, RtScene *scene) : HdPoints(id), _scene(scene) {}
    ~HdRostrumRTPoints() override;

    HdDirtyBits GetInitialDirtyBitsMask() const override { return HdChangeTracker::AllDirty; }
    HdDirtyBits _PropagateDirtyBits(HdDirtyBits bits) const override { return bits; }
    void _InitRepr(TfToken const &, HdDirtyBits *) override {}
    void Sync(HdSceneDelegate *sd, HdRenderParam *rp, HdDirtyBits *bits, TfToken const &repr) override;
    TfTokenVector const &GetBuiltinPrimvarNames() const override;

private:
    RtScene *_scene;
};

// The graph wired to the colour of a network whose surface is an Emission (none wired: `graph` stays empty and `plain` is the
// colour); false: it can't be read. `srgb`: a picture that doesn't say what it holds is a colour.
bool RtEmissionGraph(HdMaterialNetwork const &net, bool srgb, RtMaterialData::DisplacementGraph &graph, GfVec3f &plain);

class HdRostrumRTMaterial final : public HdMaterial {
public:
    HdRostrumRTMaterial(SdfPath const &id, RtScene *scene) : HdMaterial(id), _scene(scene) {}
    ~HdRostrumRTMaterial() override;

    HdDirtyBits GetInitialDirtyBitsMask() const override { return AllDirty; }
    void Sync(HdSceneDelegate *sd, HdRenderParam *rp, HdDirtyBits *bits) override;

    // M3 look-dev values (see RtMaterialLookDev), current after Sync.
    // `layer`: of which of its surfaces, where it is mixed of several (RtMaterialData::layer)
    RtMaterialLookDev const &LookDev(int layer = -1) const
    {
        return layer >= 0 && size_t(layer) < _layerLookDev.size() ? _layerLookDev[size_t(layer)] : _lookDev;
    }

private:
    RtScene *_scene;
    RtMaterialLookDev _lookDev;
    std::vector<RtMaterialLookDev> _layerLookDev;
};

class HdRostrumRTLight final : public HdLight {
public:
    HdRostrumRTLight(SdfPath const &id, TfToken const &type, RtScene *scene)
        : HdLight(id), _type(type), _scene(scene) {}
    ~HdRostrumRTLight() override;

    HdDirtyBits GetInitialDirtyBitsMask() const override { return AllDirty; }
    void Sync(HdSceneDelegate *sd, HdRenderParam *rp, HdDirtyBits *bits) override;

    // M3 look-dev values (see RtLightLookDev), current after Sync.
    RtLightLookDev const &LookDev() const { return _lookDev; }

private:
    TfToken _type;
    RtScene *_scene;
    RtLightLookDev _lookDev;
};

PXR_NAMESPACE_CLOSE_SCOPE
