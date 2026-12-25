#pragma once

#include "scene.h"

#include <pxr/base/vt/dictionary.h>
#include <pxr/imaging/hd/command.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/resourceRegistry.h>

#include <map>
#include <string>

PXR_NAMESPACE_OPEN_SCOPE

class HdRostrumRTRenderPass;

class HdRostrumRTDelegate final : public HdRenderDelegate {
public:
    explicit HdRostrumRTDelegate(HdRenderSettingsMap const &settings);
    ~HdRostrumRTDelegate() override = default;

    TfTokenVector const &GetSupportedRprimTypes() const override;
    TfTokenVector const &GetSupportedSprimTypes() const override;
    TfTokenVector const &GetSupportedBprimTypes() const override;
    HdResourceRegistrySharedPtr GetResourceRegistry() const override { return _registry; }
    HdRenderParam *GetRenderParam() const override { return nullptr; }

    HdRenderPassSharedPtr CreateRenderPass(HdRenderIndex *index,
                                           HdRprimCollection const &collection) override;
    HdInstancer *CreateInstancer(HdSceneDelegate *delegate, SdfPath const &id) override;
    void DestroyInstancer(HdInstancer *instancer) override;
    HdRprim *CreateRprim(TfToken const &typeId, SdfPath const &id) override;
    void DestroyRprim(HdRprim *prim) override;
    HdSprim *CreateSprim(TfToken const &typeId, SdfPath const &id) override;
    HdSprim *CreateFallbackSprim(TfToken const &typeId) override;
    void DestroySprim(HdSprim *prim) override;
    HdBprim *CreateBprim(TfToken const &typeId, SdfPath const &id) override;
    HdBprim *CreateFallbackBprim(TfToken const &typeId) override;
    void DestroyBprim(HdBprim *prim) override;
    void CommitResources(HdChangeTracker *) override {}
    // rostrum:rt:pick (core hydra.cpp Hydra::pick / Hydra::ids): a pick through the live viewport pass's engine,
    // answered in GetRenderStats' "rostrum:rt:pick" (renderPass.cpp Pick for the keys); false = no live pass or
    // Luna refused, and the answer is empty.
    // rostrum:rt:rhi_take (core hydra.cpp Hydra::rhi_take): args "serial" (int64); the window's native view takes that
    // shared picture (renderPass.cpp RhiTake); false = not the picture out, or no live pass: the view mustn't copy it.
    // rostrum:rt:rhi_copied (core hydra.cpp Hydra::rhi_copied): args "serial" (int64); the view's copy of the picture it
    // took is submitted: Luna's next work waits for it on the card (renderPass.cpp RhiCopied).
    // rostrum:rt:write_rows (core hydra.cpp Hydra::write_rows): a live sculpt step's rows into the mesh `path` in
    // place (mesh.cpp RtWriteMeshRows); args "path" (SdfPath), "rows" (uint64: the prim's point count), "runs"
    // (VtUIntArray [first, count, ...]), "points" / "normals" (VtVec3fArray, the runs' rows back to back), "uvs"? (VtVec2fArray). False =
    // not taken (the caller sets the stage): see _liveRows for when Luna's mesh may be behind the stage.
    // rostrum:rt:ride (core hydra.cpp Hydra::send_rides): the strands `path` laid on their skin by the engine from the next
    // picture on; args "path" (SdfPath), "key" (uint64), "of" (VtUIntArray), "by" / "turns" (VtFloatArray), "rest"
    // (VtVec3fArray), "box" (VtVec3fArray, min and max): rostrum_rt_ffi.h rt_set_mesh_ride. On a mesh
    // the engine bends: "surface" (SdfPath, else empty), "skin_key" (uint64) and "skin" (rig_words.h WordsPtr) for turns:
    // rt_set_mesh_ride_on. Neither: as Hydra has them.
    // rostrum:rt:rig (core hydra.cpp Hydra::send_rigs): the mesh `path` bent by the engine from the next picture on; args
    // "path" (SdfPath), "key" / "base_key" (uint64), and RtRig's arrays by name (scene.h; "words" a rig_words.h WordsPtr). No "steps": as Hydra has it.
    // rostrum:rt:say_memory (core mem_said.cpp): args "at" (string); the log's lines of what this plug-in and the engine hold.
    // rostrum:rt:cages_most (the core's memory budget): args "bytes" (int64); the most RAM the refined subdivision cages
    // kept for the next points may take, the oldest let go down to it now. One let go is refined again when next needed.
    // rostrum:rt:stream_ram_most (the same budget): args "bytes" (int64); the most RAM the streamed textures' finer
    // levels may take, those past it written to a file aside. False: no live view, or no such number.
    // rostrum:rt:rig_refused: args "path"; true = the engine can't bend that mesh (found as a picture was drawn).
    // rostrum:rt:grab (core hydra.cpp Hydra::grab): the points of the mesh `path` moved by the engine from the next
    // picture on; args "path" (SdfPath), "by" (VtFloatArray, 12 a side; empty: the drag is over), "key" (uint64), "sizes" /
    // "words" (VtUIntArray, scene.h RtGrab), "box" (VtVec3fArray, min and max). False: the core moves them.
    HdCommandDescriptors GetCommandDescriptors() const override;
    bool InvokeCommand(TfToken const &command, HdCommandArgs const &args) override;

    HdAovDescriptor GetDefaultAovDescriptor(TfToken const &name) const override;
    TfTokenVector GetMaterialRenderContexts() const override;

    RtScene &Scene() { return _scene; }
    float SettingFloat(char const *key, float fallback) const;
    int SettingInt(char const *key, int fallback) const;
    bool SettingBool(char const *key, bool fallback) const;
    VtValue const *SettingValue(char const *key) const;
    // HdRenderDelegate's, and rostrum:rt:meters_per_unit kept on the scene for the material syncs (RtScene)
    void SetRenderSetting(TfToken const &key, VtValue const &value) override;
    VtDictionary GetRenderStats() const override;
    struct RtTimings {
        double syncMs = 0.0;
        double dicingMs = 0.0;
        double shaderMs = 0.0;
        double bvhMs = 0.0;
        double traceMs = 0.0;
        double denoiseMs = 0.0;
    };
    void SetTimings(RtTimings const &t) { _timings = t; }
    void SetProgress(double frac) { _progressDone = frac; }
    // The interactive pass (the viewport's) and whether its engine traces rays: picks go through it, and
    // GetRenderStats says "rostrum:rt:supportsRt" (core requests.cpp view draws Material without it) and
    // "rostrum:rt:tracePath" (rt_engine_trace_path: 1 hardware, 2 soft, 0 none; the render's status line says it).
    void SetLivePass(HdRostrumRTRenderPass *pass, bool supportsRt, int tracePath)
    {
        _livePass = pass;
        _supportsRt = supportsRt ? 1 : 0;
        _tracePath = tracePath;
    }
    // Whether the live viewport's engine can use DLSS-RR (rt_engine_supports_dlss_rr, asked by the pass in Rendered):
    // GetRenderStats says "rostrum:rt:supportsDlssRr" (the window shows its AI denoise control only when it is 1; 2 = this
    // Luna was built without it)
    void SetSupportsDlssRr(int supported) { _supportsDlssRr = supported; }
    // Solid's MatCap picture (rostrum:rt:matcap) when it can't be read, "" when it was: GetRenderStats'
    // "rostrum:rt:matcapUnread"
    void SetMatcapUnread(std::string path) { _matcapUnread = std::move(path); }
    void ClearLivePass(HdRostrumRTRenderPass const *pass)
    {
        if (_livePass == pass) _livePass = nullptr;
    }
    // The last live picture for the window's native Qt RHI view (renderPass.cpp _ExecuteRhi: its keys), published by
    // GetRenderStats as "rostrum:rt:rhi"; empty when the live pass drew none
    void SetRhiFrame(VtDictionary frame) { _rhiFrame = std::move(frame); }

private:
    HdResourceRegistrySharedPtr _registry;
    RtScene _scene;
    double _progressDone = 0.0;
    HdRostrumRTRenderPass *_livePass = nullptr;
    int _supportsRt = -1;  // -1 = no live engine yet
    int _tracePath = -1;   // -1 = no live engine yet
    int _supportsDlssRr = -1;  // -1 = not asked yet (no live Rendered frame yet)
    std::string _matcapUnread;
    VtDictionary _pickResult;
    VtDictionary _rhiFrame;
    RtTimings _timings;
    // rostrum:rt:write_rows per mesh: the geomVersion its rows were last written at (`pending` false), or, after a
    // step it didn't take (the caller then set the stage's arrays whole), the geomVersion Luna's mesh had then
    // (`pending` true). Rows are taken only onto a mesh that holds everything the stage does: one this command last
    // wrote (same version), or one Sync rebuilt since the stage was last set whole (a new version). A version this
    // command didn't make while not pending: Hydra re-synced the prim from the stage, which lacks the rows taken
    // since; not taken, so the caller sets the stage whole again. The first step on a mesh is never taken (it may
    // have a stage change Luna has not synced yet).
    struct LiveRows {
        uint32_t version = 0;
        bool pending = true;
    };
    std::map<SdfPath, LiveRows> _liveRows;
    bool _WriteRows(HdCommandArgs const &args);
    bool _Ride(HdCommandArgs const &args);
    bool _Solid(HdCommandArgs const &args);
    bool _Rig(HdCommandArgs const &args);
    bool _RigRefused(HdCommandArgs const &args);
    bool _Grab(HdCommandArgs const &args);
    // rostrum:rt:slide (core hydra.cpp Hydra::slide): what the mesh `path` wears goes with a drag, "far" (float) of its amount;
    // "key" (uint64_t), "corners" (uint64_t), "names" (VtTokenArray), "rows" (VtUIntArray), "values" (VtVec4fArray): scene.h
    // RtSlide. Without "far": it is over. False: the core writes them on the stage.
    bool _Slide(HdCommandArgs const &args);
};

PXR_NAMESPACE_CLOSE_SCOPE
