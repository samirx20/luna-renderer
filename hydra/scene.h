#pragma once

#include <pxr/pxr.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>
#include <pxr/usd/sdf/path.h>

#include <algorithm>
#include <cmath>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "rostrum_rt_ffi.h"
#include "clay_pool.h"
#include "rig_words.h"
#include "sync_times.h"
#include "vertex_pack.h"

PXR_NAMESPACE_OPEN_SCOPE

// Authored rostrumRayVisibility (Blender's ray visibility, core/src/light_filter.cpp: 1 camera, 2 diffuse, 4 glossy,
// 8 transmission, 16 shadow, 32 volume) -> the 8-bit TLAS instance mask (RT_RAY_*). A holdout keeps camera rays.
inline uint8_t RtRayMaskFromAuthored(int rays, bool holdout)
{
    uint32_t m = 0;
    if (rays & 1) m |= RT_RAY_CAMERA;
    if (rays & 2) m |= RT_RAY_DIFFUSE;
    if (rays & 4) m |= RT_RAY_GLOSSY;
    if (rays & 8) m |= RT_RAY_TRANSMISSION;
    if (rays & 16) m |= RT_RAY_SHADOW;
    if (rays & 32) m |= RT_RAY_VOLUME;
    if (holdout) m |= RT_RAY_HOLDOUT | RT_RAY_CAMERA;
    return uint8_t(m);
}

// --- Luna v3 M5-B §3: camera-adaptive Catmull-Clark subdivision (subdiv_adaptive.h, wired in mesh.cpp) ---

// The control cage of a subdivision-surface mesh (subdivisionScheme = catmullClark), object space, as authored except
// for winding: a leftHanded mesh's faces are stored reversed, so every face here is counter-clockwise seen from
// outside (right-handed) and the diced triangles need no flip. Empty for scheme "none" / "bilinear" / "loop" meshes:
// those keep the plain triangulation in RtMeshData::vertices.
struct RtSubdivCage {
    // One of the attributes the mesh's material may read: four floats a point, or (`corners`) a face-vertex; of a dicing
    // (RtSubdivDiced::values), a vertex.
    struct Values {
        std::string name;
        uint32_t components = 1;
        bool corners = false;
        std::vector<float> f4;
    };
    std::vector<GfVec3f> points;
    std::vector<int> faceVertexCounts;       // authored face order: a diced triangle's face = this index (Hydra's)
    std::vector<int> faceVertexIndices;
    std::vector<GfVec2f> faceVaryingUv;      // `st`, one per face-vertex (any authored interpolation expanded), or empty
    std::vector<int> creaseIndices;          // PxOsdSubdivTags, as authored
    std::vector<int> creaseLengths;
    std::vector<float> creaseSharpnesses;    // one per crease or one per crease edge; >= 10 = infinitely sharp
    std::vector<int> cornerIndices;
    std::vector<float> cornerSharpnesses;
    std::vector<Values> values;
    int refineLevel = 0;                     // HdDisplayStyle::refineLevel (Storm's uniform level; informative here)

    bool Empty() const { return faceVertexCounts.empty() || points.empty(); }
};

// The camera the dicing metric measures against. Units are the space the cage is given in (mesh.cpp
// TessellateAdaptiveSubdiv: the cage's object space; RtDiceMeshForCamera: world space, metres).
struct RtSubdivCamera {
    GfVec3d eyePos{0.0, 0.0, 0.0};
    // space -> clip, USD row-vector convention (clip = (x, y, z, 1) * viewProj, i.e. GfFrustum view * projection).
    // Only the x / y side planes and w > 0 are read, so either depth convention works.
    GfMatrix4d viewProj{1.0};
    bool hasFrustum = true;         // false: every edge counts as on screen (no coarse off-frustum dicing)
    bool orthographic = false;
    // perspective: render height (px) / vertical field of view (radians). <= 0 = no camera: the caller keeps the
    // plain triangulation (the fallback path).
    float pixelsPerRadian = 0.0f;
    float pixelsPerUnit = 0.0f;     // orthographic: render height (px) / ortho view height (units); <= 0 = no camera
    float nearClip = 0.01f;         // distances below this count as this (units)
    float targetEdgePx = 1.0f;      // on-screen edge length target (px); 1 = pixel-sized triangles near the camera
    float offscreenEdgePx = 24.0f;  // target for edges wholly outside the frustum (they still shade reflections)
    // per-mesh triangle cap: RtDiceTriangleBudget of the free VRAM (renderPass.cpp), 2 M when it is unknown
    size_t maxTriangles = 2000000;
    int maxBaseLevels = 7;          // global Catmull-Clark levels a semi-sharp crease may ask for (the triangle cap
                                    // lowers them when the refined cage alone would break it)
    // Luna rank 15: the engine whose GPU dicer runs steps 2-4 (engine subdiv_gpu.rs); null = dice on the CPU. A GPU
    // failure falls back to the CPU (DiceAdaptive) for that mesh. rostrum:rt:adaptive_subdiv_gpu = false keeps it null.
    RtRenderer *gpu = nullptr;

    // Triangle cap for one diced mesh when `freeVramBytes` of VRAM are free (0 = unknown -> 2 M, the 4 GB size): a
    // sixteenth of it at kDicedTriBytes a triangle (vertices, index, BLAS share, face map), never under 2 M, at most
    // 2^29 (VkPhysicalDeviceAccelerationStructurePropertiesKHR::maxPrimitiveCount on current drivers). 4 GB card
    // (~2.5 GB free): 2 M; 24 GB: ~13 M; 80 GB: ~45 M.
    static constexpr size_t kDicedTriBytes = 96;
    static size_t TriangleBudget(uint64_t freeVramBytes)
    {
        size_t const kFloor = 2000000, kCeil = size_t(1) << 29;
        if (freeVramBytes == 0) return kFloor;
        uint64_t const t = freeVramBytes / 16 / kDicedTriBytes;
        return size_t(t < kFloor ? kFloor : (t > kCeil ? kCeil : t));
    }

    bool Valid() const { return orthographic ? pixelsPerUnit > 0.0f : pixelsPerRadian > 0.0f; }
};

struct RtSubdivStats {
    int baseLevels = 0;          // global Catmull-Clark levels before the patch stage
    size_t baseQuads = 0;
    size_t triangles = 0;
    size_t vertices = 0;
    float scale = 1.0f;          // the global target multiplier the triangle cap applied (1 = none)
    bool capped = false;         // the camera metric asked for more than maxTriangles
    bool overBudget = false;     // even 1 segment per edge exceeded maxTriangles (base quads emitted anyway)
};

// The last camera dicing of a mesh (RtDiceMeshForCamera), indexed and welded, ready for the 32-byte GpuVertex upload.
// `key` hashes everything the result depends on (geomVersion, object-space eye, pixelsPerRadian / pixelsPerUnit,
// viewProj, targets, cap): a static camera hits it and never re-dices. `version` changes each time the result does
// (from the same counter as geomVersion), so an uploader re-sends the mesh only then.
struct RtSubdivDiced {
    std::vector<RtGpuVertex> vertices;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> faceOfTri;   // authored (Hydra) face of each triangle
    // Each vertex's geometric point (DicedMesh::geoOfVertex: UV-seam copies share one), [0, geoCount): the GPU
    // displacement welds by it (one normal, one height per point: watertight). Empty = displace on the CPU.
    std::vector<uint32_t> geoOfVertex;
    uint32_t geoCount = 0;
    std::vector<RtSubdivCage::Values> values;  // the cage's, at each vertex
    bool onGpu = false;                // the GPU dicer made it (Luna rank 15), else DiceAdaptive
    RtSubdivStats stats;
    uint64_t key = 0;                  // 0 = nothing diced yet
    uint32_t version = 0;
    uint32_t geomVersion = 0;
    // The engine has it (renderPass.cpp), and its arrays went: whoever must send it again has it diced again
    bool gone = false;

    bool Valid() const { return key != 0 && (gone || !indices.empty()); }
    void LetGo()
    {
        std::vector<RtGpuVertex>().swap(vertices);
        std::vector<uint32_t>().swap(indices);
        std::vector<uint32_t>().swap(faceOfTri);
        std::vector<uint32_t>().swap(geoOfVertex);
        std::vector<RtSubdivCage::Values>().swap(values);
        gone = true;
    }
};

// --- Luna v3 M5-B §4: analytic curve segments (mesh.cpp HdRostrumRTCurves::Sync -> engine curves.slang) ---

// curves.slang CV_BASIS_* / CV_SHAPE_* (GpuCurveSegment.basisStrand bits 0..1, .flags bit 0).
static constexpr uint32_t RT_CURVE_BASIS_BEZIER = 0u;
static constexpr uint32_t RT_CURVE_BASIS_BSPLINE = 1u;
static constexpr uint32_t RT_CURVE_BASIS_CATMULL_ROM = 2u;
static constexpr uint32_t RT_CURVE_BASIS_LINEAR = 3u;  // p[0], p[1] only; p[2] = p[3] = p[1]
static constexpr uint32_t RT_CURVE_SHAPE_ROUND = 0u;   // a tube (no authored `normals`)
static constexpr uint32_t RT_CURVE_SHAPE_RIBBON = 1u;  // a flat ribbon (`normals` authored, USD's rule)

// One curve segment, byte-for-byte the engine's GpuCurveSegment (curves.slang / curves.rs, 80 bytes):
//   float4 p[4]; uint basisStrand; uint flags; uint color0; uint color1;
// p[k] = control point k in the curve prim's OBJECT space (metres; RtMeshData::xform / instances place it), with
// p[k][3] = the radius there (half the authored `widths`, >= 1e-4 m). The control points are in the segment's own
// basis (`basisStrand`): Bezier = the 4 Bezier points of one span; B-spline / Catmull-Rom = the 4-point window whose
// middle span is the segment (pinned curves' phantom end points 2*P0 - P1 already added); linear = p[0] -> p[1].
struct RtCurveSegment {
    float p[4][4] = {};                         // xyz = control point (object space, m), w = radius (m)
    // RT_CURVE_BASIS_* in bits 0..1; the rest = which of the prim's strands it is of, counting those with a segment:
    // what the strands' custom primvars are laid by (RT_PRIMVAR_CURVE_*)
    uint32_t basisStrand = RT_CURVE_BASIS_LINEAR;
    // RT_CURVE_SHAPE_* in bit 0; bits 2..16 / 17..31 = the strand parameter (0 root .. 1 tip) at the segment's start /
    // end as 15-bit unorms (RtPackCurveFlags, curves.rs pack_flags): the hit's UV along the strand
    uint32_t flags = RT_CURVE_SHAPE_ROUND;
    // The strand colour at the segment's start / end in RtPackVertexColor's encoding (RT_VERTEX_COLOR_NONE = white),
    // the hit's and the ribbon's vertex colour (hit.vertexColor: Attribute / Hair info > Colour)
    uint32_t color0 = 0xFFFFFFFFu;
    uint32_t color1 = 0xFFFFFFFFu;
};
static_assert(sizeof(RtCurveSegment) == 80, "RtCurveSegment must match curves.slang GpuCurveSegment (80 bytes)");
static_assert(offsetof(RtCurveSegment, basisStrand) == 64 && offsetof(RtCurveSegment, flags) == 68 &&
                  offsetof(RtCurveSegment, color0) == 72 && offsetof(RtCurveSegment, color1) == 76,
              "RtCurveSegment field offsets must match curves.slang GpuCurveSegment");

// A list that is made as long as it will be and then written by many threads: its new places are not filled first.
// (For plain values alone.)
template <class T> struct RtNoInit {
    using value_type = T;
    RtNoInit() = default;
    template <class U> RtNoInit(RtNoInit<U> const &) noexcept {}
    T *allocate(size_t n) { return std::allocator<T>().allocate(n); }
    void deallocate(T *p, size_t n) noexcept { std::allocator<T>().deallocate(p, n); }
    template <class U> void construct(U *) noexcept {}
    template <class U, class First, class... Rest> void construct(U *p, First &&first, Rest &&...rest)
    {
        ::new (static_cast<void *>(p)) U(std::forward<First>(first), std::forward<Rest>(rest)...);
    }
    template <class U> bool operator==(RtNoInit<U> const &) const noexcept { return true; }
    template <class U> bool operator!=(RtNoInit<U> const &) const noexcept { return false; }
};
using RtCurveSegments = std::vector<RtCurveSegment, RtNoInit<RtCurveSegment>>;
static_assert(std::is_trivially_copyable_v<RtCurveSegment>);

// RtCurveSegment::flags of a segment of shape `shape` running strand parameter v0 -> v1 (curves.rs pack_flags).
inline uint32_t RtPackCurveFlags(uint32_t shape, float v0, float v1)
{
    auto q = [](float v) -> uint32_t {
        v = std::min(1.0f, std::max(0.0f, v));
        return uint32_t(v * 32767.0f + 0.5f) & 0x7FFFu;
    };
    return (shape & 1u) | (q(v0) << 2) | (q(v1) << 17);
}

// What stays of a groom's strands once the engine has them (RtMeshData::packedStrands).
struct RtStrands {
    uint32_t version = 0;           // another for other segments; the same ones synced again keep it
    uint32_t count = 0;             // segments (0: no curves)
    uint64_t order = 0;             // hash of every segment's basisStrand and flags: the same, the same strands
    uint64_t all = 0;               // hash of every segment whole
    float box[6] = {0, 0, 0, 0, 0, 0};  // round what is drawn of them, radii and all: min, max
};

struct RtMeshData;

// The refined cages kept for a mesh's next points (mesh.cpp GpuCageTemplate): the most RAM they may take, the oldest let
// go down to it now, and what they hold.
void SetCagesMost(size_t bytes);
size_t CagesHeld();

// Dices mesh `m` for a WORLD-space camera, through the cache in m.subdivDiced (re-dices only when its key changes).
// The camera is taken into the mesh's object space through the instance nearest the eye (all instances share one
// BLAS, so the nearest one sets the density; with several instances the frustum test is off). Returns true when
// m.subdivDiced holds a valid result for this camera; false = use m.vertices / m.indices (no cage, no camera, or a
// mesh whose uv1 / vertex colour / clay mask the dicing does not carry; its attributes it does, RtSubdivDiced::values). Call under RtScene::lock. With
// worldCam.gpu the engine's GPU dicer dices (the refined cage uploaded once per geometry version), the CPU path when
// it fails. `arrays`: they are wanted here too; gone (RtSubdivDiced::gone), the same is diced again, its version kept.
bool RtDiceMeshForCamera(RtMeshData const &m, RtSubdivCamera const &worldCam, bool arrays = false);

// A live sculpt step's rows into a mesh (core hydra.cpp Hydra::write_rows -> delegate.cpp `rostrum:rt:write_rows`).
// `spans` = runs × [first point, count]; `points` / `normals` hold the runs' rows back to back (object space; normals
// normalised here), `uvs` too where they change. Every welded vertex of a row takes the row's (its colour, mask stay;
// its tangent stays until the points are taken whole). They are listed in m.moves and a new geomVersion follows, so
// renderPass sends them on its next picture without Hydra syncing the prim (rt_move_mesh_verts), and the engine writes them
// where the mesh lies; arrays still held here take them too. Caller holds RtScene::lock.
// False, nothing written: the mesh has no row table (curves; one let go before it was ever edited), its point count is not
// `rows`, its normals weren't authored, a span or the arrays don't fit, or no picture took the last steps' rows.
bool RtWriteMeshRows(RtMeshData &m, size_t rows, uint32_t const *spans, size_t spanCount, GfVec3f const *points,
                     GfVec3f const *normals, size_t rowCount, GfVec2f const *uvs = nullptr);

// Corners of different points that the weld joined, because they lay together and shared a normal, take vertices of their
// own: a mesh the engine bends opens there as its points do. A new geomVersion when any did (the mesh is sent again).
// Caller holds RtScene::lock.
void RtUnweldPoints(RtMeshData &m);

// The tangents of the vertices held here, where their points moved since (RtMeshData::tangentsDue). Caller holds RtScene::lock.
void RtSettleTangents(RtMeshData &m);

// The arrays of a mesh the engine has now are let go (RtMeshData::gone); `keepPoints`: but for `vertexPoint`, which a rig
// bends it by and an edit writes its points by. Caller holds RtScene::lock.
// `to`: the vertices and triangles go there, where they lie, instead of being freed.
struct RtGivenMesh;
void RtLetGoTriangles(RtMeshData &m, bool keepPoints, RtGivenMesh *to = nullptr);

// The arrays of a mesh given to the engine (rt_set_mesh `given`).
struct RtGivenMesh {
    std::vector<RtGpuVertex> vertices;
    std::vector<uint32_t> indices;
};

struct RtMeshData {
    // Welded, indexed vertices (mesh.cpp): one per distinct (position, normal, uv, uv1, tangent, colour),
    // made in the engine's own 32 bytes and sent from here as they lie.
    std::vector<RtGpuVertex> vertices;
    std::vector<uint32_t> indices;
    // The points of `vertices` moved since their tangents were worked out (MovePoints): RtSettleTangents before they are read
    bool tangentsDue = false;
    // A clay (clay_pool.h): its mesh is the core's pool, and `vertices` / `indices` stay empty
    std::shared_ptr<rostrum_clay::Surface> clay;
    // The engine has them (renderPass.cpp), which holds them on the card, packed: they are not held here too.
    // Gone with them: every array that is one value a vertex, a corner or a triangle. An engine that hasn't got them, or
    // one that needs them again, has the prim synced again (HdRostrumRTRenderPass::_Sync).
    bool gone = false;
    size_t goneVertices = 0;                // how many there were
    float goneBox[6] = {0, 0, 0, 0, 0, 0};  // round them: min, max
    // The number of what was sent (mesh.cpp GeomNumber): synced again the same, it keeps its geomVersion, and an engine that
    // has it is sent nothing.
    uint64_t goneNumber = 0;
    // It is edited, or its points move: `vertexPoint` and `joined` stay when the arrays go, for the next step's points
    bool keep = false;
    // Its control cage (subdivCage) went too: a render that dices for its camera has the prim synced again before it starts
    bool goneCage = false;
    // The engine drags its points (RtScene::grabs), or did: the let-go's points are taken (MovePoints), a rig or not
    bool dragged = false;
    // The stage's points moved while the engine bent it (something had its pose written there to read it): not taken, a rig
    // starts from its own. Once no rig bends it the prim is synced again (HdRostrumRTRenderPass::_Sync)
    bool stale = false;
    // RtUnweldPoints gave some points vertices of their own; `goneNumber` is of the arrays before that
    bool unwelded = false;
    bool HasTriangles() const { return clay || gone || (!vertices.empty() && indices.size() >= 3); }
    size_t VertexCount() const { return gone ? goneVertices : vertices.size(); }
    // Live sculpt rows (RtWriteMeshRows): each welded vertex's Hydra point (parallel to `vertices`; empty for curves),
    // the prim's point count, whether its authored normals are one per point (per vertex, or per corner where each
    // corner is its own point; else, or computed by Sync, rows can't be taken), and
    // whether AutoOrientClosed turned the whole mesh (a row's normal is then negated). `rowStart` / `rowVerts`: the
    // welded vertices of each point (CSR, rowStart has pointCount + 1 entries), built by the first RtWriteMeshRows
    // after a Sync and dropped with the mesh's data on the next full one.
    std::vector<uint32_t> vertexPoint;
    // Moved points taken in place (mesh.cpp MovePoints: a bent or animated mesh's next frame): `normalByPoint` = every
    // vertex's normal is its point's own (a mesh drawn in parts keeps this too); `indexPoint` = the Hydra point of each
    // entry of `indices`, kept only where the weld joined corners of different points (else empty).
    bool normalByPoint = false;
    std::vector<uint32_t> indexPoint;
    // ... and of a mesh whose arrays went: the pairs of different points that share a vertex (another's, the vertex's own)
    std::vector<std::pair<uint32_t, uint32_t>> joined;
    size_t pointCount = 0;
    bool normalsAuthored = false;
    bool normalsFlipped = false;
    std::vector<uint32_t> rowStart, rowVerts;
    // Points moved since geomVersion `base` (0: none), oldest first: what an engine that holds that version is sent to hold
    // this one (rt_move_mesh_verts). Gone once a picture has sent them; an engine with another version has the mesh whole.
    struct Moves {
        struct Step {
            std::vector<uint32_t> at;     // the welded vertices, each once; empty: every one, in order
            std::vector<uint32_t> words;  // x, y, z, RtGpuVertex::normalOct, and with `uvs` u, v, a vertex
            bool uvs = false;
        };
        uint32_t base = 0;
        std::vector<Step> steps;
        void Clear() { base = 0, std::vector<Step>().swap(steps); }
    } moves;
    // The secondary UVs (`st1` / `uv1` / `UVMap.001`), parallel to `vertices` where any are authored (hasUv1), else empty:
    // renderPass sends them (rt_set_mesh_uv1).
    bool hasUv1 = false;
    std::vector<GfVec2f> uv1;
    // Arbitrary custom primvars (float / vec2 / vec3 / vec4) read by Attribute nodes (rt_set_mesh_primvars).
    struct CustomPrimvar {
        std::string name;
        uint32_t domain = 0;      // RT_PRIMVAR_*
        uint32_t components = 1;  // 1..4
        std::vector<float> dataF4;  // laid by the domain (rostrum_rt_ffi.h), a whole number of float4
    };
    std::vector<CustomPrimvar> customPrimvars;
    // displayColor / displayOpacity vary over the mesh (Uniform / Vertex / Varying / FaceVarying): the colours live
    // in each vertex's `color` and the mesh's constant `displayColor` is white (the two multiply in the shaders).
    bool hasVertexColor = false;
    // Curves with strand colours (rostrumColor / varying displayColor) or points with varying displayColor: the
    // shader shows hit.vertexColor even when the bound material has no explicit base-colour texture / node / hair
    // parametrization (never set on ordinary meshes so existing meshes keep their exact look).
    bool hasPrimColor = false;
    // Per-vertex clay mask shade (primvars:rostrumMaskShade, 1 = unmasked), parallel to `vertices`, or empty.
    std::vector<float> maskShade;
    // Hydra's face (the authored face index, Storm's elementId) of each triangle, parallel to indices / 3, or empty
    // (curves: no faces). Sent with rt_set_mesh_face_map so a Luna pick reports faces, not triangles.
    std::vector<uint32_t> faceOfTri;
    GfMatrix4d xform{1.0};
    std::vector<GfMatrix4d> instances;
    std::vector<uint32_t> tints;  // the colour each instance is given (HdRostrumRTInstancer::InstanceTints), or empty
    SdfPathVector places;  // the scene prim each instance is (HdRostrumRTInstancer::InstancePlaces), or empty
    // The Hydra prim, and whether it or its copies are elsewhere at another time of the shot (-1: not asked since it was
    // placed): a render with its shutter open places it for each time of the shutter (places.h).
    SdfPath prim;
    int8_t travels = -1;
    // LUNA-NEXT rank 6: the prim's points at shutter open / close (the delegate's first / last `points` sample) when
    // they differ, else empty: deformation blur (renderPass SyncMeshDeform -> rt_set_mesh_deform_motion, per uploaded
    // vertex through vertexPoint), alongside per-uploaded-vertex normals at shutter open / close (authored or computed
    // smooth normals when available at both shutter samples, else empty).
    std::vector<GfVec3f> pointsT0;
    std::vector<GfVec3f> pointsT1;
    std::vector<GfVec3f> normalsT0;
    std::vector<GfVec3f> normalsT1;
    // Velocity-based deformation blur (liquids with changing topology, UsdGeomPoints particles): per welded vertex
    // in object space (units / second), used when pointsT0/pointsT1 are empty.
    std::vector<GfVec3f> vertexVelocities;
    std::vector<GfVec3f> vertexAccelerations;
    SdfPath material;
    SdfPath origin;  // the prim on the stage (HdPrimOriginSchema): a prototype's or a part's is not its key here
    GfVec3f displayColor{0.6f, 0.6f, 0.6f};
    bool visible = true;
    // T-21: Hydra's render tag is `guide` (USD purpose guide: a decal's projection cage, a sim's bounds, a handle).
    // Drawn only by a pass whose render tags list guide (the live view and pick: UsdImagingGLRenderParams::showGuides),
    // never by a render (core hydra.cpp's final draw leaves showGuides off), as Storm, Cycles and HdPrman do.
    bool isGuide = false;
    bool isHair = false;
    bool isShadowCatcher = false;
    // rostrumMatte = 1: a holdout (primary rays hit it and end transparent; it still shadows and bounces light).
    bool isHoldout = false;
    int32_t hydraPrimId = -1;
    uint8_t rayMask = RT_RAY_ALL;  // 8-bit TLAS instance mask (RT_RAY_* in rostrum_rt_ffi.h)
    // M3 §4 light & shadow linking (Cycles' model; core/src/light_filter.cpp publishes the sets on the prim):
    // lightMask = the lights that may light it: rostrumLightSet = receiver set 1..63 -> 1 << set; absent / 0 /
    // out of range = 0 (the unlinked lights alone). A linked light lights it when (light's rostrumLightSets & lightMask)
    // != 0; an unlinked light lights everything.
    uint64_t lightMask = 0;
    // shadowLightMask = the shadow-linked lights it blocks: rostrumShadowBlocker = blocker set 1..63 -> 1 << set;
    // absent / 0 / out of range = 0 (blocks the other lights' alone). A shadow-linked light's shadow ray is blocked by it
    // when (light's rostrumShadowMembership & shadowLightMask) != 0.
    uint64_t shadowLightMask = 0;
    uint32_t geomVersion = 0;
    uint32_t xformVersion = 0;
    // Catmull-Clark meshes that can be diced (mesh.cpp CanDice) only (M5-B §3): the control cage, and the last camera dicing of it (a cache, filled by
    // RtDiceMeshForCamera under RtScene::lock, hence mutable). `vertices` / `indices` above stay the plain
    // triangulation: the fallback when no camera is given.
    RtSubdivCage subdivCage;
    mutable RtSubdivDiced subdivDiced;
    // Curves only (M5-B §4): the strands as the engine keeps them (rt_pack_curves), for the procedural curve BLAS
    // (curves.slang). `vertices` / `indices` above are empty then: the engine draws and traces the strands, and makes tubes
    // of them itself when it must (curves.rs). None for meshes. Gone once the engine has them (renderPass.cpp), which holds
    // them on the card. `strands` says what they were; an engine that hasn't got them has the prim synced again
    // (HdRostrumRTRenderPass::_Sync).
    mutable std::shared_ptr<void const> packedStrands;
    RtStrands strands;
    // The geomVersion since which only the strands' points changed (0: none since the last full Sync): an engine that
    // holds that version, or a later one, is sent `packedStrands` alone.
    uint32_t strandsBase = 0;
    bool IsCurves() const { return strands.count > 0; }

    std::vector<GfMatrix4d> Matrices() const {
        return instances.empty() ? std::vector<GfMatrix4d>{xform} : instances;
    }
};

// A UDIM image node's tile table in the material's SVM data (svm.slang svmSampleImage): one header float4
// (tileCount, fallbackTexId, 0, 0) then kUdimTileRows float4s holding the texture id of every tile 1001..1100 in order
// (4 per row, bit-cast; RT_TEX_NONE = no file for that tile), so every tile of the standard 10 x 10 grid loads and
// the shader finds its tile in one read.
constexpr uint32_t kUdimTiles = 100;
constexpr uint32_t kUdimTileRows = kUdimTiles / 4;

struct SvmTexRef {
    std::string path;
    bool srgb = true;
    uint32_t nodeIdx = 0;   // index inside this material's svmNodes (or bumpSvmNodes if isBump)
    bool isBump = false;
    bool isUdim = false;
};

// The i-th surface of a material mixed of several (Mix / Add Shader), a material of its own in RtScene::materials
inline SdfPath RtLayerPath(SdfPath const &material, size_t i)
{
    return material.AppendChild(TfToken("rostrumLayer" + std::to_string(i)));
}

// The attribute a program reads an island's random number from (RtMaterialData::readsIslands)
constexpr char const *kIslandPrimvar = "rostrumIsland";

struct RtMaterialData {
    uint32_t version = 0;  // RtScene::materialsVersion when it last changed
    // A surface mixed of several: how many there are; svmNodes then only shares it out (SVM_LAYER, op[3] = which), and
    // what is below stands for all of them where no program runs. `layer`: which of its material's it is (-1: whole).
    uint32_t layers = 0;
    int layer = -1;
    // No surface of its own: light goes through it times baseColor and its emission joins, or is taken away (Blender's
    // Transparent BSDF, with an Emission added)
    bool film = false;
    bool filmTakes = false;
    // Its program says what light goes through it (a pattern in Alpha, a mask over a Transparent BSDF): a shadow ray runs it
    bool cut = false;
    std::string lightGroup;            // the light group its glow is in ("" = none)
    // The passes its AOV output blocks write (SVM_WRITE_PASS, op[3] = which) and the first node only they need
    std::vector<std::string> passes;
    uint32_t passesFrom = 0;
    GfVec3f baseColor{0.6f, 0.6f, 0.6f};
    float opacity = 1.0f;
    float roughness = 0.5f;
    float metallic = 0.0f;
    float ior = 1.5f;
    float specularLevel = 0.5f;
    GfVec3f emission{0.0f, 0.0f, 0.0f};
    float emissionStrength = 0.0f;
    float coatWeight = 0.0f;
    float coatRoughness = 0.03f;
    float coatIor = 1.5f;
    GfVec3f coatTint{1.0f, 1.0f, 1.0f};
    float transmission = 0.0f;
    float subsurfaceWeight = 0.0f;
    GfVec3f subsurfaceColor{1.0f, 0.2f, 0.1f};
    float sheenWeight = 0.0f;
    float sheenRoughness = 0.5f;
    GfVec3f sheenTint{1.0f, 1.0f, 1.0f};
    float alphaThreshold = 0.0f;
    float bumpStrength = 1.0f;
    float bumpDistance = 0.1f;  // Cycles Bump node `distance` (scene units) of the height texture (bumpTex)
    float anisotropy = 0.0f;
    float subsurfaceScale = 0.05f;
    float anisotropyRotation = 0.0f;
    uint32_t anisoRadialAxis = 0; // 0=uv/geom tangent, 1=around X, 2=around Y, 3=around Z
    float hairRadialRoughness = 0.3f;
    float hairCuticleShiftRad = 0.034906585f;
    bool opacityFromGrey = false;
    bool normalMapIsTangent = false;
    bool isHair = false;
    bool thinWalled = false;
    // True when base colour is explicitly driven by a texture, procedural pattern, SVM slot 0 wire, or hair
    // melanin / absorption parametrization (so strand / point colours only stand in for unwired materials).
    bool baseColorWired = false;
    // The colour a copy is given lies over its base colour (the core's CopyTint: rt_set_mesh_tints)
    bool copyTint = false;
    // It reads Geometry's Random per Island: the mesh is sent with its islands' numbers (renderPass.cpp IslandOfTris, IslandOfClay)
    bool readsIslands = false;
    float thinFilmThickness = 0.0f;  // nm (0 = disabled)
    float thinFilmIor = 1.33f;
    float dispersionScale = 0.0f;    // [0, 1] Cycles Principled v2 transmission_dispersion_scale
    float dispersionAbbe = 20.0f;    // Abbe number Vd (1..200)
    // Blender's Translucent BSDF (diffuse light through to the far side): its share of the diffuse lobe [0, 1] (Mix
    // Shader's factor; 1 = the Translucent BSDF alone) and its colour (bsdf.slang's back-side Lambert lobe)
    float translucency = 0.0f;
    GfVec3f translucentColor{0.8f, 0.8f, 0.8f};

    std::string baseColorTex;
    std::string roughnessTex;
    std::string metallicTex;
    std::string normalTex;
    std::string bumpTex;
    std::string emissionTex;
    std::string opacityTex;

    // 3D procedural pattern / bump parameters (Cycles MaterialX blocks: brick, wave+ramp, noise+mix, water ripples)
    uint32_t procMode = 0;         // 0=none, 1=brick, 2=wave_ramp, 3=noise_mix
    GfVec3f procColorB{0.0f, 0.0f, 0.0f};
    GfVec3f procColorC{0.0f, 0.0f, 0.0f};
    float procScale = 1.0f;
    float procParam2 = 0.0f;       // mortarSize (brick), distortion (wave), mixAmt (noise)
    float procDir = 0.0f;          // 0=x, 1=y, 2=z, 3=diag
    float procFlags = 0.0f;        // bit 0 = constant ramp
    float bumpProcKind = 0.0f;     // 0=none, 1=water_wave, 2=noise_fbm
    float bumpProcScale = 1.0f;
    float bumpProcStrength = 0.0f;
    float bumpProcDistortion = 0.0f;
    float bumpProcPhase = 0.0f;

    // Compiled GPU Shader VM (SVM) program + UDIM/texture patches
    std::vector<RtSvmNode> svmNodes;
    std::vector<RtSvmNode> bumpSvmNodes;
    std::vector<float> svmData;       // packed vec4 floats (stride 4 floats)
    std::vector<SvmTexRef> svmTexRefs;

    // Render-time displacement (cycles_displacement terminal)
    uint8_t displacementMethod = 0;   // 0=none, 1=bump, 2=true, 3=both
    float displacementScale = 0.0f;
    float displacementMid = 0.5f;
    std::string displacementTex;
    // What is wired to it when that is more than a picture by itself (`displacementTex` is then empty): the graph's program,
    // whose last value is the height or the vector (svm_cpu.h works it out at every point)
    struct DisplacementGraph {
        std::vector<RtSvmNode> nodes;
        std::vector<float> data;
        std::vector<SvmTexRef> pictures;
    } displacementGraph;
    // Blender's Vector Displacement: `displacementTex`'s R G B, or the graph's, or `displacementVector` where nothing is
    // wired, less Midlevel and times Scale, is the point's own move
    enum class Move : uint8_t { AlongNormal, Tangent, Object, World } displacementMove = Move::AlongNormal;
    GfVec3f displacementVector{0.0f, 0.0f, 0.0f};
    bool displacementSrgb = false;  // its picture's 8 and 16 bit values are sRGB
    // Light may go through it: its triangles are asked, one by one, what they let through
    bool LetsThrough() const
    {
        return cut || film || alphaThreshold > 0.0f || opacity < 0.999f || !opacityTex.empty() || transmission > 0.01f;
    }

    // A true displacement (not a bump), with something to move by
    bool Displaces() const
    {
        if (displacementMethod < 2 || std::abs(displacementScale) <= 1e-6f) return false;
        return !displacementTex.empty() || !displacementGraph.nodes.empty() || displacementMove != Move::AlongNormal;
    }

    // Wave 8 (ATELIER #7): the material's volume terminal (cycles_principled_volume / cycles_volume_scatter /
    // cycles_volume_absorption, Cycles' defaults). renderPass turns the world bounds of every visible mesh using it
    // into a homogeneous Luna volume (rt_set_volumes, after Core's grids). A volume-only material (no surface, or a
    // cycles_transparent_bsdf surface) gets opacity 0: its mesh is an invisible shell around the medium.
    bool hasVolume = false;
    float volDensity = 1.0f;                       // extinction per metre (Cycles density)
    GfVec3f volColor{0.5f, 0.5f, 0.5f};            // scattering albedo (Cycles color; absorption-only = 0)
    float volAnisotropy = 0.0f;                    // Henyey-Greenstein g [-0.9, 0.9]
    GfVec3f volEmissionColor{1.0f, 1.0f, 1.0f};
    float volEmissionStrength = 0.0f;
};

struct RtLightData {
    TfToken type;
    GfMatrix4d xform{1.0};
    GfVec3f color{1.0f, 1.0f, 1.0f};
    float intensity = 1.0f;
    bool normalize = false;
    float width = 1.0f;
    float height = 1.0f;
    float radius = 0.5f;
    GfVec3f own{1.0f, 1.0f, 0.5f};  // width, height and radius before its transform's scale
    bool travels = false;           // it is elsewhere at another time of the shot (places.h)
    float angleDeg = 0.53f;
    float limb = 0.0f;  // a sun's disc: how much darker its rim is
    float coneAngleDeg = 180.0f;
    float coneSoftness = 0.0f;
    float spreadDeg = 90.0f;
    // enableColorTemperature's colorTemperature in K (0 = none): color already carries its blackbody RGB; the spectral
    // kernels emit Planck's law at this temperature instead
    float colorTemperature = 0.0f;
    bool enabled = true;
    bool shadow = true;
    bool seenByCamera = true;
    // its shape seen in glossy / mirror reflections (rect, disk, sphere, spot): follows seenByCamera unless the light
    // says otherwise (visibleGlossy / rostrum:visibleGlossy), so a panel hidden from the camera is no card in a puddle
    bool seenInGlossy = true;
    std::string domeFile;
    std::string backdropFile;     // a dome's: seen behind the scene in place of domeFile, which still lights
    float backdropGain = 1.0f;
    std::string lightGroup;
};

// A light where `xf` puts it, as large as that makes it.
inline void RtPlaceLight(RtLightData &l, GfMatrix4d const &xf)
{
    l.xform = xf;
    double const sx = xf.GetRow3(0).GetLength(), sy = xf.GetRow3(1).GetLength(), sz = xf.GetRow3(2).GetLength();
    l.width = float(l.own[0] * sx);
    l.height = float(l.own[1] * sy);
    l.radius = float(l.own[2] * std::max({sx, sy, sz}));
}

// Strands the engine lays on their skin itself (rt_set_mesh_ride's arguments; delegate.cpp rostrum:rt:ride). On a mesh it
// bends itself (`surface`, in RtScene::rigs) they go with its pose (rt_set_mesh_ride_on), and there are no turns.
struct RtRide {
    uint64_t key = 0;
    SdfPath surface;
    uint64_t skinKey = 0;
    rostrum_rig::WordsPtr skin;  // made for an engine that hasn't got `skinKey`'s
    bool Lays() const { return !turns.empty() || !surface.IsEmpty(); }
    VtUIntArray of;
    VtFloatArray by, turns;  // (no turns: the strands as Hydra has them)
    VtVec3fArray rest;
    float box[6] = {0, 0, 0, 0, 0, 0};
    uint32_t version = 0;
};

// A skinned mesh the engine bends itself (rt_set_rig, rt_set_rig_pose; delegate.cpp rostrum:rt:rig): the pose alone comes
// each frame, and the mesh Hydra holds stays as it was. The arrays are shared with the core's, never copied.
struct RtRig {
    uint64_t number = 0;       // the engine's name for it, the same for the prim as long as it is held
    uint64_t key = 0;
    VtUIntArray sizes, lists;          // RtRigDesc's eight counts; its lists, two words each
    rostrum_rig::WordsPtr words;       // its words, made for an engine that hasn't got `key`
    VtFloatArray numbers;              // mush_step, mush_amount, h, gravity
    VtUIntArray steps;                 // each step's flags and capsules, two words each (none: as Hydra has it)
    VtFloatArray palette, shapes, capsules;  // step after step
    uint64_t baseKey = 0;
    VtVec4fArray base, baseNormals;
    float box[6] = {0, 0, 0, 0, 0, 0};
    uint32_t version = 0;
    bool refused = false;      // the engine can't: the core bends it (rostrum:rt:rig_refused)
    bool Active() const { return !steps.empty() && !refused; }
};

// Points, edges or faces of a mesh being dragged, moved by the engine itself (core grab.h, `rostrum:rt:grab`).
struct RtGrab {
    uint64_t key = 0;
    VtUIntArray sizes, words;  // RtGrabDesc's nine counts; its words
    VtFloatArray by;           // the move, 12 floats a side
    float box[6] = {0, 0, 0, 0, 0, 0};
    uint32_t version = 0;
    bool refused = false;      // the engine can't: the core moves the points
};

// The secondary UV sets Rostrum reads, in order (USD `st1`, glTF-style `uv1`, Blender's second UV map).
inline constexpr char const *kSecondaryUvNames[] = {"st1", "uv1", "UVMap.001", "st_1"};

// What a mesh wears a corner going with a drag's amount, slid by the engine itself (core worn_slide.h, `rostrum:rt:slide`).
struct RtSlide {
    uint64_t key = 0;
    size_t corners = 0;        // the prim's points
    std::vector<TfToken> names;
    VtUIntArray rows;          // the corners that go
    VtVec4fArray values;       // for each name, each row's value at the press and what a unit of the amount adds
    float along = 0;           // the drag's amount
    uint32_t version = 0;
    bool refused = false;      // the engine can't: the core writes them on the stage
};

struct RtScene {
    std::mutex lock;
    std::map<SdfPath, RtSlide> slides;
    std::map<SdfPath, RtGrab> grabs;
    std::map<SdfPath, RtRide> rides;
    std::map<SdfPath, RtRig> rigs;
    std::map<SdfPath, RtMeshData> meshes;
    std::map<SdfPath, RtMaterialData> materials;
    std::map<SdfPath, RtLightData> lights;
    // Solid's colours by the prim's path on the stage (rostrum:rt:solid, core requests.cpp view_colour): drawn instead of
    // displayColor while they are here. No part of a mesh: they come and go without one being synced.
    std::unordered_map<SdfPath, GfVec3f, SdfPath::Hash> solid;
    uint32_t solidVersion = 0;
    uint32_t materialsVersion = 1;
    uint32_t lightsVersion = 1;
    // the stage's metersPerUnit (renderer setting rostrum:rt:meters_per_unit, core hydra.cpp sync_rt_media): a
    // MaterialX material's centimetre lengths become scene units with it (material.cpp LowerMaterialX)
    std::atomic<float> metersPerUnit{1.0f};
    // per-input MaterialX unit metadata (rostrum:rt:mtlx_units, core hydra.cpp sync_rt_media): nodePath -> (input -> unit)
    std::mutex mtlxUnitsLock;
    std::map<std::string, std::map<std::string, std::string>> mtlxUnits;
    std::atomic<uint64_t> mtlxUnitsVersion{0};
    // how long the prims' Syncs took since the last picture (the log's rt.sync_mesh, rt.sync_curves)
    RtSyncTimes meshTimes, curveTimes;
};

PXR_NAMESPACE_CLOSE_SCOPE
