#pragma once

#include <pxr/base/gf/matrix3d.h>
#include <pxr/base/gf/matrix4f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/imaging/hd/renderPass.h>
#include <pxr/usd/sdf/path.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>

#include <vector>

#include "clay_pool.h"
#include "heights.h"
#include "material_table.h"
#include "rostrum_rt_ffi.h"
#include "sent_volumes.h"

PXR_NAMESPACE_OPEN_SCOPE

class HdRostrumRTDelegate;
struct RtIesProfile;
struct RtTexPrefetch;
struct RtSubdivCamera;
struct RtMeshData;
struct RtMaterialData;
struct RtScene;

// A picture file as the texture caches know it: last write time and size (-1 / 0 when it can't be read, e.g. a path
// inside a package), so a picture overwritten at the same path loads again instead of the stale copy.
struct RtFileStamp {
    int64_t mtime = -1;
    uint64_t size = 0;
    bool operator==(RtFileStamp const &o) const { return mtime == o.mtime && size == o.size; }
    bool operator!=(RtFileStamp const &o) const { return !(*this == o); }
};
RtFileStamp RtStampOf(std::string const &path);

// What each mesh's engine copy is, for its next moves (rt_move_mesh_verts): `vertexCount` / `plain` = the upload was
// m.vertices one-to-one (no camera dicing, no displacement), so a welded vertex index is the engine's vertex index. Set by
// every upload.
struct MeshRowsSync {
    size_t vertexCount = 0;
    bool plain = false;
    bool displaced = false;  // ... and displaced: another look may be another surface
    // ... by vectors of the world's: the object's turn and size then, for turned it is another surface too
    std::optional<GfMatrix3d> worldMove;
    // ... by heights that go by the place in the world: it moved, and they are others
    std::optional<GfMatrix4d> worldHeights;
};
// A clay as the engine holds it (clay_pool.h): the pool and its version, and all else it was sent with. The same but
// for the version: only the pool's changed runs go (rt_patch_mesh).
struct ClaySync {
    uint64_t surface = 0;
    uint32_t version = 0;
    bool masked = false;
    uint32_t material = 0;
    int32_t flags = 0;
    GfVec3f color{0.0f};
    size_t primvars = 0;  // a hash of the constant ones
    // sent in shares (PatchClay): how far in the pool's vertices and indices, kAll once all of it is there
    static constexpr uint32_t kAll = UINT32_MAX;
    uint32_t vSent = kAll, iSent = kAll;
    bool Whole() const { return vSent == kAll && iSent == kAll; }
    // the drag it draws the clay in (Surface::Carry::key; 0: none), and whether the card moves the vertices or they are sent
    uint64_t carry = 0;
    bool cardCarries = false;
    bool SameShape(ClaySync const &o) const { return surface == o.surface && primvars == o.primvars; }
    bool SameLook(ClaySync const &o) const { return material == o.material && flags == o.flags && color == o.color; }
};
// What the engine holds of each mesh of the scene: its id, and the versions it was last sent with (none: not sent,
// or to be sent again). One entry a mesh, in RtScene::meshes' order, so _SyncScene walks the two side by side: a
// mesh that didn't change costs a pointer compare, no search by path.
struct MeshSync {
    uint64_t id = 0;
    std::optional<uint32_t> geom, xform;
    bool look = false;   // its material's slot or class changed, and nothing else: rt_set_mesh_look
    bool islands = false;  // its islands' numbers went with it (RtMaterialData::readsIslands)
    uint32_t islandsOf = 0;  // and a clay's: the version of its surface they were counted on
    uint32_t diced = 0;  // M5-B §3: RtSubdivDiced::version (0 = its plain triangulation)
    std::optional<MeshRowsSync> rows;
    std::optional<ClaySync> clay;
    uint32_t strands = 0;  // RtStrands::version the engine holds (0: none)
    uint32_t ride = 0;  // RtRide::version the engine lays its strands at (0: as sent)
    uint64_t rig = 0;   // RtRig::key of the rig it is drawn from (0: as sent)
    uint64_t grab = 0;  // RtGrab::key of the drag it was given (0: none), and whether any of its vertices moves with it
    bool grabbed = false;
    uint64_t slide = 0;  // RtSlide::key of what it wears that goes with a drag (0: nothing)
    void Resend() { geom.reset(); xform.reset(); }
};

// What the items the window outlines were last sent for (rt_set_outline): the same again, and nothing is sent.
struct OutlineSent {
    SdfPathVector selected, hovered;
    uint64_t objects = 0;  // _objMetaVersion
    bool operator==(OutlineSent const &o) const
    {
        return objects == o.objects && selected == o.selected && hovered == o.hovered;
    }
};

class HdRostrumRTRenderPass final : public HdRenderPass {
public:
    HdRostrumRTRenderPass(HdRenderIndex *index, HdRprimCollection const &collection,
                          HdRostrumRTDelegate *delegate);
    ~HdRostrumRTRenderPass() override;
    // A pick through this pass's engine (the live viewport's): core's rostrum:rt:pick command (delegate.cpp
    // InvokeCommand). Argument and answer keys in renderPass.cpp. False: no engine, bad arguments, or Luna refused
    // (the live picture is another size) -- the host picks another way.
    bool Pick(VtDictionary const &args, VtDictionary *out);
    // core's rostrum:rt:rhi_take (delegate.cpp InvokeCommand), asked by the window's Qt RHI view just before it submits
    // its copy of shared picture `serial` (wait semReady, copy, signal semTaken). True only for the
    // shared picture that is out now (_rhiOut), whose frame may still be drawing (rt_notify_gl_done); the view must then
    // submit. False for any other (an older picture, one already taken or dropped, none out): the view doesn't copy it,
    // so nothing waits on a semReady that was already waited on.
    bool RhiTake(int64_t serial);
    // core's rostrum:rt:rhi_copied, sent by the view once the copy of the picture it took (`serial`) is submitted: Luna's
    // next work waits for it on the card (semTaken), and may signal semReady again. False for any other serial.
    bool RhiCopied(int64_t serial);
    // core's rostrum:rt:rest: nobody looks at the view, so Luna's working pictures go (rt_rest) with the shared one no
    // view took. False: no engine yet, or Luna couldn't.
    bool Rest();
    // core's rostrum:rt:rendered_left, by the clock: what only Rendered needs goes a while after the view left it
    // (rt_rendered_left). True: ask again.
    bool RenderedLeft();
    // core's rostrum:rt:moving_ready: whether a moving Rendered view can be drawn as itself now (rt_moving_ready). True
    // with no engine yet: the picture finds out.
    bool MovingReady();
    // core's rostrum:rt:say_memory: what is held of the scene here, and by the engine, in the log (MEMORY.md)
    bool SayMemory(std::string const &at);
    // core's rostrum:rt:stream_ram_most: the most RAM the streamed textures' levels may take
    bool StreamRamMost(uint64_t bytes);
    // False while strands or triangles this engine needs are to be read again (_Sync): the host draws once more.
    bool IsConverged() const override { return !_arraysMissing; }

protected:
    // Before the prims are synced: those whose strands or triangles the engine hasn't got and nobody holds here any more
    // (RtMeshData::packedStrands, gone) are synced again.
    void _Sync() override;
    void _Execute(HdRenderPassStateSharedPtr const &state, TfTokenVector const &tags) override;

private:
    // One picture of a render: the whole of it, or one time of an open shutter (_Execute draws those one after the other
    // into one accumulation).
    struct Slice {
        GfMatrix4d toView{1.0};  // the camera then
        int samples = 0;         // 0: the render's own (rostrum:rt:samples)
        bool first = true, last = true;
        float at = -1.0f;  // 0..1 of the shutter; < 0: none
        float from = 0.0f, share = 1.0f;  // what of the render it is, for who watches
    };
    // False: the engine drew nothing.
    bool _Draw(HdRenderPassStateSharedPtr const &state, TfTokenVector const &tags, Slice const &slice);
    RtWatch const *_Watch() const;  // the core's, while it draws a render
    void _EnsureEngine();
    // rostrum:rt:direct_rhi (core hydra.cpp, the window's native Vulkan / Metal view): the live picture rendered into
    // Luna's exported images, no OpenGL, no read back, and published for the window (delegate SetRhiFrame); a copy
    // through the processor where the images can't be shared. With the selection / hover mask (engine outline.rs).
    void _SendOutline();  // the selected and the hovered items to the engine, when they changed
    void _DropShared();  // the shared picture out, if any, that no view will take: Luna waits on its semReady itself
    void _ExecuteRhi(uint32_t w, uint32_t h, GfMatrix4f const &viewF, GfMatrix4f const &projF, bool gi, bool svgf,
                     bool reset);
    // subCam: the render camera Catmull-Clark meshes are diced for (RtDiceMeshForCamera), or null (live viewport /
    // no adaptive subdivision: the plain triangulation is uploaded).
    void _SyncScene(RtSubdivCamera const *subCam, bool preserveDiced = false);
    void _SyncRasterDecals();
    uint32_t _LoadTexture2D(std::string const &path, bool srgb);
    void _TellGlow(std::string const &path, uint32_t id);
    uint32_t _LoadLightTexture(std::string const &path);
    uint32_t _LoadIesTexture(std::string const &path, RtIesProfile const &ies);
    std::vector<std::pair<uint32_t, uint32_t>> _LoadUdimTextures(std::string const &patternPath, bool srgb);
    // Releases (rt_release_textures) every owned texture no user references and forgets its cache entries.
    void _ReleaseUnusedTextures();
    void _ObjectsUnder(pxr::SdfPathVector const &paths, std::vector<uint32_t> *objects, std::vector<RtHiddenPlace> *places) const;
    // The pictures being painted on (held_pictures.h): what changed of each since the last frame sent to its texture.
    void _SendHeldPictures();
    // A cached picture (texture, light texture, dome HDRI) changed on disk: marks its users for a re-sync.
    void _CheckTextureFiles();
    int32_t _AskedViewMode() const;  // the live view's rostrum:rt:view_mode (RT_VIEW_*), or -1: none, or a final render
    bool _DrawsUnlit() const;        // Solid or Wireframe: no light of the scene is read

    HdRostrumRTDelegate *_delegate = nullptr;
    RtRenderer *_rt = nullptr;
    rostrum_clay::Surfaces *_clays = nullptr;  // told of _rt (the process's: never freed)
    // _ExecuteRhi: the processor copy (when Luna's images can't be shared: no export, another GPU), and
    // the published pictures' count
    std::vector<float> _rhiColor, _rhiDepth;
    std::optional<OutlineSent> _outlineSent;  // none: this engine outlines nothing
    int64_t _rhiSerial = 0;
    bool _rhiShareFailed = false;  // Luna's images can't be shared here: every picture is the processor copy
    // The shared picture out (its serial; 0 none): Luna signalled its semReady once, and exactly one wait follows --
    // the view's copy (RhiTake) or, when no view takes it before the next picture, Luna's own (rt_drop_shared_picture)
    int64_t _rhiOut = 0;
    // The picture taken (RhiTake) whose copy the view hasn't confirmed yet (RhiCopied; 0 none): while set, no picture is
    // shared (Luna would signal a semaphore whose last signal may still be pending)
    int64_t _rhiTaken = 0;
    // The last picture whose semReady signal is known consumed (0 none yet), and by what ("copy" or "Luna's drop")
    int64_t _rhiConsumed = 0;
    char const *_rhiConsumedBy = "";

    // T-21: whether this Execute's render tags list `guide` (HdRenderTagTokens->guide); guide meshes (RtMeshData::
    // isGuide) are drawn only then. _guidesSynced: the value the meshes were last uploaded with (a change re-syncs them).
    bool _showGuides = false;
    bool _guidesSynced = false;
    // Whether a mesh is drawn by this pass: visible, and not a guide unless the pass's render tags ask for guides.
    bool _Drawn(RtMeshData const &m) const;

    std::map<SdfPath, MeshSync> _meshSync;
    // The rigs the engine holds (RtScene::rigs), by prim: which, and the pose it was last given.
    struct RigSync {
        uint64_t number = 0, key = 0;
        uint32_t version = 0;
    };
    std::map<SdfPath, RigSync> _rigSync;
    void _SyncRigs(RtScene &scene);
    std::map<SdfPath, uint32_t> _grabSync;  // the drags the engine was given (RtScene::grabs), and the version of each one's move
    void _SyncGrabs(RtScene &scene);
    std::map<SdfPath, uint32_t> _slideSync;  // RtScene::slides the same way
    void _SyncSlides(RtScene &scene);
    bool _arraysMissing = false;
    bool _clayPartly = false;  // a clay the engine has in part, or not at all yet (rostrum:rt:clay_shares, clay_waits)
    // Whether this render dices Catmull-Clark meshes by its settings, and whether the last one that did had a camera and a
    // size to dice for: the cages let go (RtMeshData::goneCage) are read again before the next.
    bool _MayDice() const;
    bool _dices = true;
    // Each material as the engine holds it: made again only when its RtMaterialData::version is another
    struct MatSlot {
        uint32_t version = 0;
        rostrum_mat::Lowered lowered;
        rostrum_mat::Place place;
        std::set<uint32_t> textures;  // every texture id it shows
        uint64_t dispHash = 0;
        bool opaque = true;  // meshes bound to it upload as an opaque BLAS (alpha / opacity / transmission off)
    };
    std::map<SdfPath, MatSlot> _matSlots;
    rostrum_mat::Table _matTable;
    void _LowerMaterial(SdfPath const &path, RtMaterialData const &m, rostrum_mat::Lowered &out);
    HeightPictures _heights;
    // Texture caches: (path, sRGB) / path -> the bindless id and the file stamp it was loaded from (RtFileStamp; a
    // changed stamp loads the picture again). Ids nothing references any more are released (_ReleaseUnusedTextures).
    struct TexEntry {
        uint32_t id = RT_TEX_NONE;
        RtFileStamp stamp;
        uint64_t held = 0;  // the held picture's version it shows (held_pictures.h); 0: the file's
    };
    uint64_t _heldSerial = 0;  // rostrum_held::Pictures::Serial at the last look
    std::map<std::pair<std::string, bool>, TexEntry> _texCache;
    std::map<std::string, TexEntry> _lightTexCache;  // M3 light emission / gobo images
    std::map<std::string, uint32_t> _iesTexCache;     // M3 IES profile grids
    // Every texture id the caches made and the engine still holds; what each user references now (materials incl.
    // SVM images / UDIM tiles, Luna Raster decals, lights' emission / gobo / IES). An owned id in none is released.
    std::set<uint32_t> _texOwned;
    std::set<uint32_t> _glowTold;  // the textures whose brightness the engine has (_TellGlow)
    std::set<uint32_t> _matTexIds, _decalTexIds, _lightTexIds, _matcapTexIds;
    std::set<uint32_t> *_texCollect = nullptr;  // where _LoadTexture2D records the ids it hands out (a user's set)
    bool _texReloaded = false;  // a picture was loaded again at the same path: the materials look theirs up again
    RtTexPrefetch *_texPrefetch = nullptr;      // pictures being decoded ahead during a material sync (renderPass.cpp)
    std::chrono::steady_clock::time_point _texStampCheck{};
    RtFileStamp _syncedDomeStamp;
    float _syncedMetersPerUnit = -1.0f;  // the stage unit the materials were last synced with (-1 = none yet)
    uint64_t _syncedMtlxUnitsVersion = 0;  // the per-input MaterialX units version last synced with
    struct ObjMeta {
        SdfPath meshPath;
        SdfPath materialPath;
        int32_t hydraPrimId = -1;
        SdfPathVector places;  // RtMeshData::places: items drawn as one mesh, each an instance
    };
    std::map<uint32_t, ObjMeta> _objMeta;
    uint64_t _objMetaVersion = 0;  // one more when an object's path or places change (_SendOutline)
    // What this render's outputs ask for by name: light groups (each one's number in the engine) and the passes the
    // materials' AOV output blocks write
    std::vector<std::string> _askedGroups, _askedPasses;
    std::map<std::string, uint32_t> _lightGroupSlots;
    uint64_t _nextMeshId = 1;
    uint32_t _syncedMatVer = 0;
    uint32_t _syncedLightVer = 0;
    std::string _syncedDomeFile;
    uint32_t _syncedSolid = 0;  // RtScene::solidVersion the engine's meshes are coloured by
    std::string _syncedStudio;  // the viewport's studio last synced: its strength and picture ("" = a scene dome)
    rostrum_volumes::SentVolumes<uint32_t> _sentVols;  // Core's dense grids last sent (rostrum:rt:volumes_meta / _voxels)
    std::vector<float> _sentMeshVols;                  // ... and the records of the meshes that are volumes, sent with them
    std::vector<uint32_t> _sentMeshVox;                // ... and their cells
    // adaptive dicing's per-mesh triangle cap (RtSubdivCamera::TriangleBudget of the free VRAM at the first final
    // render), held so the diced-mesh cache keys stay put while the free memory moves; 0 = not measured yet
    size_t _diceTriBudget = 0;
    rostrum_volumes::SentParts _sentNvdb;  // the NanoVDB grids last sent (rostrum:rt:nanovdb_parts / _at)
    VtArray<float> _sentNvdbMeta;          // ... their volumes' records (rostrum:rt:nanovdb_meta)
    VtArray<unsigned char> _sentNvdbMaps;  // ... and where the grids lie in the world (rostrum:rt:nanovdb_maps)
    // rostrum:decals:* as last sent to Luna (rt_set_raster_decals: Raster and the path tracer), and the mesh count
    // their targets saw
    std::array<VtValue, 8> _decalSettings;
    size_t _decalMeshCount = size_t(-1);
    // Shutter & velocity-blur settings last synced to meshes (those that change shape are sent again when they change)
    std::vector<float> _liveOptics;  // the lens and light paths of the last live picture: with others a still view starts over
    float _syncedShutterOpen = 0.0f;
    float _syncedShutterClose = 0.0f;
    float _syncedFps = 24.0f;
    bool _syncedEach = false;    // the scene is synced for each time of the shutter (rostrum:rt:slice_t)
    bool _midShutter = false;    // not the first time of a render's shutter: nothing but places is new
    std::array<double, 6> _sliceTimes{};  // what the times of the shutter drawn so far took (RtTimings, in its order)
    double _lastDicingMs = 0.0;
    bool _anyVolumeMaterial = false;
    std::map<SdfPath, std::pair<uint32_t, std::pair<GfVec3d, GfVec3d>>> _volMeshBounds;
};

PXR_NAMESPACE_CLOSE_SCOPE
