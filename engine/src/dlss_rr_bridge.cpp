// Native Vulkan NVIDIA NGX DLSS 4.5 Ray Reconstruction C-ABI bridge for Luna (rostrum-rt)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <vulkan/vulkan.h>

#include "nvsdk_ngx_vk.h"
#include "nvsdk_ngx_helpers_vk.h"
#include "nvsdk_ngx_helpers_dlssd_vk.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

static constexpr const char* kRostrumProjectId = "7b4e9c21-8f34-4d6a-b5e2-91a3c8f042d7";
static constexpr const char* kRostrumEngineVersion = "0.1.0";

struct DlssRrCtx {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    NVSDK_NGX_Parameter* params = nullptr;
    NVSDK_NGX_Handle* handle = nullptr;
    uint32_t inW = 0;
    uint32_t inH = 0;
    uint32_t outW = 0;
    uint32_t outH = 0;
    int perfQuality = -1;
    int preset = -1;
    bool ngxInitialized = false;
    std::wstring dllDir;
    std::wstring appDataDir;
};

static std::wstring defaultAppDataDir() {
    wchar_t buf[MAX_PATH] = {};
    DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", buf, MAX_PATH);
    std::filesystem::path p = (n > 0 && n < MAX_PATH) ? std::filesystem::path(buf) : std::filesystem::temp_directory_path();
    p /= L"Rostrum";
    p /= L"ngx";
    std::error_code ec;
    std::filesystem::create_directories(p, ec);
    return p.wstring();
}

static std::wstring moduleDir() {
    HMODULE hMod = nullptr;
    if (GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCWSTR>(&moduleDir),
            &hMod) && hMod) {
        wchar_t path[MAX_PATH] = {};
        if (GetModuleFileNameW(hMod, path, MAX_PATH) > 0) {
            return std::filesystem::path(path).parent_path().wstring();
        }
    }
    return L".";
}

static NVSDK_NGX_FeatureDiscoveryInfo makeDiscoveryInfo(
    const std::wstring& appData,
    const std::vector<const wchar_t*>& searchPaths,
    NVSDK_NGX_FeatureCommonInfo& commonInfo) {
    std::memset(&commonInfo, 0, sizeof(commonInfo));
    commonInfo.PathListInfo.Path = searchPaths.empty() ? nullptr : searchPaths.data();
    commonInfo.PathListInfo.Length = static_cast<unsigned int>(searchPaths.size());

    NVSDK_NGX_FeatureDiscoveryInfo info{};
    info.SDKVersion = NVSDK_NGX_Version_API;
    info.FeatureID = NVSDK_NGX_Feature_RayReconstruction;
    info.Identifier.IdentifierType = NVSDK_NGX_Application_Identifier_Type_Project_Id;
    info.Identifier.v.ProjectDesc.ProjectId = kRostrumProjectId;
    info.Identifier.v.ProjectDesc.EngineType = NVSDK_NGX_ENGINE_TYPE_CUSTOM;
    info.Identifier.v.ProjectDesc.EngineVersion = kRostrumEngineVersion;
    info.ApplicationDataPath = appData.c_str();
    info.FeatureInfo = &commonInfo;
    return info;
}

static NVSDK_NGX_Resource_VK makeImageRes(
    VkImage img,
    VkImageView view,
    VkFormat fmt,
    uint32_t w,
    uint32_t h,
    bool readWrite) {
    VkImageSubresourceRange range{};
    range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    range.baseMipLevel = 0;
    range.levelCount = 1;
    range.baseArrayLayer = 0;
    range.layerCount = 1;
    return NVSDK_NGX_Create_ImageView_Resource_VK(view, img, range, fmt, w, h, readWrite);
}

static NVSDK_NGX_PerfQuality_Value toPerfQuality(int mode) {
    switch (mode) {
        case 0: return NVSDK_NGX_PerfQuality_Value_MaxPerf;
        case 1: return NVSDK_NGX_PerfQuality_Value_Balanced;
        case 2: return NVSDK_NGX_PerfQuality_Value_MaxQuality;
        case 3: return NVSDK_NGX_PerfQuality_Value_UltraPerformance;
        case 5: return NVSDK_NGX_PerfQuality_Value_DLAA;
        default: return NVSDK_NGX_PerfQuality_Value_MaxQuality;
    }
}

static NVSDK_NGX_RayReconstruction_Hint_Render_Preset toPreset(int preset) {
    switch (preset) {
        case 4: return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_D;
        case 5: return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_E;
        case 6: return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_F;
        default: return NVSDK_NGX_RayReconstruction_Hint_Render_Preset_Default;
    }
}

static const char* presetParamName(NVSDK_NGX_PerfQuality_Value pq) {
    switch (pq) {
        case NVSDK_NGX_PerfQuality_Value_MaxPerf: return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Performance;
        case NVSDK_NGX_PerfQuality_Value_Balanced: return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Balanced;
        case NVSDK_NGX_PerfQuality_Value_MaxQuality: return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality;
        case NVSDK_NGX_PerfQuality_Value_UltraPerformance: return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_UltraPerformance;
        case NVSDK_NGX_PerfQuality_Value_DLAA: return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_DLAA;
        default: return NVSDK_NGX_Parameter_RayReconstruction_Hint_Render_Preset_Quality;
    }
}

} // namespace

extern "C" {

struct DlssRrImageDesc {
    VkImage image;
    VkImageView view;
    VkFormat format;
    uint32_t width;
    uint32_t height;
};

struct DlssRrEvalDesc {
    DlssRrImageDesc color;
    DlssRrImageDesc output;
    DlssRrImageDesc depth;
    DlssRrImageDesc motionVectors;
    DlssRrImageDesc diffuseAlbedo;
    DlssRrImageDesc specularAlbedo;
    DlssRrImageDesc normalsRoughness;
    DlssRrImageDesc specularHitDistance; // image == VK_NULL_HANDLE -> omitted
    DlssRrImageDesc responsivityMask;    // image == VK_NULL_HANDLE -> omitted (Preset F [-1, 1])
    float jitterOffsetX;
    float jitterOffsetY;
    float mvScaleX;
    float mvScaleY;
    float frameTimeDeltaMs;
    int reset;
    int hasMatrices;
    float worldToViewRowMajor[16];
    float viewToClipRowMajor[16];
    // the traced part of the inputs, from the top left (InRenderSubrectDimensions); 0 = the feature's input size.
    // The live viewport traces a smaller part of full-size inputs while moving (dynamic resolution, history kept).
    uint32_t renderW;
    uint32_t renderH;
};

uint32_t dlss_rr_get_instance_extensions(const char** outNames, uint32_t maxNames) {
    static std::vector<std::string> cached;
    cached.clear();

    std::wstring appData = defaultAppDataDir();
    std::wstring modDir = moduleDir();
    std::vector<const wchar_t*> paths = {modDir.c_str()};
    NVSDK_NGX_FeatureCommonInfo commonInfo{};
    NVSDK_NGX_FeatureDiscoveryInfo disc = makeDiscoveryInfo(appData, paths, commonInfo);

    uint32_t count = 0;
    VkExtensionProperties* props = nullptr;
    NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(&disc, &count, &props);
    if (NVSDK_NGX_FAILED(res) || count == 0 || !props) {
        return 0;
    }
    cached.reserve(count);
    uint32_t written = 0;
    for (uint32_t i = 0; i < count && written < maxNames; ++i) {
        cached.emplace_back(props[i].extensionName);
        outNames[written++] = cached.back().c_str();
    }
    return written;
}

uint32_t dlss_rr_get_device_extensions(
    VkInstance instance,
    VkPhysicalDevice pd,
    const char** outNames,
    uint32_t maxNames) {
    static std::vector<std::string> cached;
    cached.clear();

    std::wstring appData = defaultAppDataDir();
    std::wstring modDir = moduleDir();
    std::vector<const wchar_t*> paths = {modDir.c_str()};
    NVSDK_NGX_FeatureCommonInfo commonInfo{};
    NVSDK_NGX_FeatureDiscoveryInfo disc = makeDiscoveryInfo(appData, paths, commonInfo);

    uint32_t count = 0;
    VkExtensionProperties* props = nullptr;
    NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(instance, pd, &disc, &count, &props);
    if (NVSDK_NGX_FAILED(res) || count == 0 || !props) {
        return 0;
    }
    cached.reserve(count);
    uint32_t written = 0;
    for (uint32_t i = 0; i < count && written < maxNames; ++i) {
        cached.emplace_back(props[i].extensionName);
        outNames[written++] = cached.back().c_str();
    }
    return written;
}

void* dlss_rr_create(
    VkInstance instance,
    VkPhysicalDevice pd,
    VkDevice device,
    PFN_vkGetInstanceProcAddr gipa,
    PFN_vkGetDeviceProcAddr gdpa,
    const wchar_t* extraDllDir) {
    auto* ctx = new DlssRrCtx();
    ctx->instance = instance;
    ctx->physicalDevice = pd;
    ctx->device = device;
    ctx->appDataDir = defaultAppDataDir();
    ctx->dllDir = moduleDir();

    std::vector<const wchar_t*> searchPaths;
    searchPaths.push_back(ctx->dllDir.c_str());
    std::wstring extraDir;
    if (extraDllDir && extraDllDir[0] != 0) {
        extraDir = extraDllDir;
        searchPaths.push_back(extraDir.c_str());
    }

    NVSDK_NGX_FeatureCommonInfo commonInfo{};
    commonInfo.PathListInfo.Path = searchPaths.data();
    commonInfo.PathListInfo.Length = static_cast<unsigned int>(searchPaths.size());

    NVSDK_NGX_Result res = NVSDK_NGX_VULKAN_Init_with_ProjectID(
        kRostrumProjectId,
        NVSDK_NGX_ENGINE_TYPE_CUSTOM,
        kRostrumEngineVersion,
        ctx->appDataDir.c_str(),
        instance,
        pd,
        device,
        gipa,
        gdpa,
        &commonInfo,
        NVSDK_NGX_Version_API);
    if (NVSDK_NGX_FAILED(res)) {
        std::fprintf(stderr, "[rostrum-rt] DLSS-RR NGX Init failed: 0x%08x\n", static_cast<unsigned>(res));
        delete ctx;
        return nullptr;
    }
    ctx->ngxInitialized = true;

    res = NVSDK_NGX_VULKAN_GetCapabilityParameters(&ctx->params);
    if (NVSDK_NGX_FAILED(res) || !ctx->params) {
        std::fprintf(stderr, "[rostrum-rt] DLSS-RR GetCapabilityParameters failed: 0x%08x\n", static_cast<unsigned>(res));
        NVSDK_NGX_VULKAN_Shutdown1(device);
        delete ctx;
        return nullptr;
    }

    int avail = 0;
    NVSDK_NGX_Result rAvail = NVSDK_NGX_Parameter_GetI(ctx->params, NVSDK_NGX_Parameter_SuperSamplingDenoising_Available, &avail);
    if (NVSDK_NGX_FAILED(rAvail) || avail == 0) {
        int needsDriver = 0;
        NVSDK_NGX_Parameter_GetI(ctx->params, NVSDK_NGX_Parameter_SuperSamplingDenoising_NeedsUpdatedDriver, &needsDriver);
        std::fprintf(stderr, "[rostrum-rt] DLSS-RR unavailable on this GPU/driver (avail=%d needsDriver=%d res=0x%08x)\n",
                     avail, needsDriver, static_cast<unsigned>(rAvail));
        NVSDK_NGX_VULKAN_DestroyParameters(ctx->params);
        NVSDK_NGX_VULKAN_Shutdown1(device);
        delete ctx;
        return nullptr;
    }

    std::fprintf(stderr, "[rostrum-rt] DLSS 4.5 Ray Reconstruction (Vulkan NGX) initialized!\n");
    return ctx;
}

void dlss_rr_destroy(void* raw) {
    auto* ctx = static_cast<DlssRrCtx*>(raw);
    if (!ctx) return;
    if (ctx->handle) {
        NVSDK_NGX_VULKAN_ReleaseFeature(ctx->handle);
        ctx->handle = nullptr;
    }
    if (ctx->params) {
        NVSDK_NGX_VULKAN_DestroyParameters(ctx->params);
        ctx->params = nullptr;
    }
    if (ctx->ngxInitialized) {
        NVSDK_NGX_VULKAN_Shutdown1(ctx->device);
        ctx->ngxInitialized = false;
    }
    delete ctx;
}

// The network and its history go, with their memory on the card; NGX stays (dlss_rr_configure makes them again).
void dlss_rr_let_go(void* raw) {
    auto* ctx = static_cast<DlssRrCtx*>(raw);
    if (!ctx || !ctx->handle) return;
    // (NGX keeps a released feature's memory for the next one unless told so)
    if (ctx->params) NVSDK_NGX_Parameter_SetI(ctx->params, NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 1);
    NVSDK_NGX_VULKAN_ReleaseFeature(ctx->handle);
    ctx->handle = nullptr;
    if (ctx->params) NVSDK_NGX_Parameter_SetI(ctx->params, NVSDK_NGX_Parameter_FreeMemOnReleaseFeature, 0);
}

// Whether the network is there (dlss_rr_configure made it).
int dlss_rr_there(void* raw) {
    auto* ctx = static_cast<DlssRrCtx*>(raw);
    return ctx && ctx->handle ? 1 : 0;
}

int dlss_rr_get_optimal_size(
    void* raw,
    uint32_t outW,
    uint32_t outH,
    int perfQuality,
    uint32_t* optInW,
    uint32_t* optInH) {
    auto* ctx = static_cast<DlssRrCtx*>(raw);
    if (!ctx || !ctx->params || !optInW || !optInH) return 0;

    NVSDK_NGX_PerfQuality_Value pq = toPerfQuality(perfQuality);
    if (pq == NVSDK_NGX_PerfQuality_Value_DLAA) {
        *optInW = outW;
        *optInH = outH;
        return 1;
    }

    unsigned int rw = 0, rh = 0;
    void* cb = nullptr;
    NVSDK_NGX_Parameter_GetVoidPointer(ctx->params, NVSDK_NGX_Parameter_DLSSDOptimalSettingsCallback, &cb);
    NVSDK_NGX_Result res = NVSDK_NGX_Result_Fail;
    if (cb) {
        NVSDK_NGX_Parameter_SetUI(ctx->params, NVSDK_NGX_Parameter_Width, outW);
        NVSDK_NGX_Parameter_SetUI(ctx->params, NVSDK_NGX_Parameter_Height, outH);
        NVSDK_NGX_Parameter_SetI(ctx->params, NVSDK_NGX_Parameter_PerfQualityValue, pq);
        NVSDK_NGX_Parameter_SetI(ctx->params, NVSDK_NGX_Parameter_RTXValue, 0);
        auto fn = reinterpret_cast<PFN_NVSDK_NGX_DLSS_GetOptimalSettingsCallback>(cb);
        res = fn(ctx->params);
        if (NVSDK_NGX_SUCCEED(res)) {
            NVSDK_NGX_Parameter_GetUI(ctx->params, NVSDK_NGX_Parameter_OutWidth, &rw);
            NVSDK_NGX_Parameter_GetUI(ctx->params, NVSDK_NGX_Parameter_OutHeight, &rh);
        }
    }
    if (NVSDK_NGX_FAILED(res) || rw == 0 || rh == 0) {
        // Fallback ratios from DLSS-RR Integration Guide Section 3.2
        float scale = (pq == NVSDK_NGX_PerfQuality_Value_MaxPerf) ? 0.50f
                    : (pq == NVSDK_NGX_PerfQuality_Value_Balanced) ? 0.58f
                    : (pq == NVSDK_NGX_PerfQuality_Value_UltraPerformance) ? 0.3333f
                    : 0.6667f;
        *optInW = (static_cast<uint32_t>(outW * scale) + 1u) & ~1u;
        *optInH = (static_cast<uint32_t>(outH * scale) + 1u) & ~1u;
        return 1;
    }
    *optInW = rw;
    *optInH = rh;
    return 1;
}

int dlss_rr_configure(
    void* raw,
    VkCommandBuffer cmd,
    uint32_t inW,
    uint32_t inH,
    uint32_t outW,
    uint32_t outH,
    int perfQuality,
    int preset) {
    auto* ctx = static_cast<DlssRrCtx*>(raw);
    if (!ctx || !ctx->params) return 0;

    if (ctx->handle && ctx->inW == inW && ctx->inH == inH && ctx->outW == outW && ctx->outH == outH &&
        ctx->perfQuality == perfQuality && ctx->preset == preset) {
        return 1;
    }

    if (ctx->handle) {
        NVSDK_NGX_VULKAN_ReleaseFeature(ctx->handle);
        ctx->handle = nullptr;
    }

    NVSDK_NGX_PerfQuality_Value pq = toPerfQuality(perfQuality);
    NVSDK_NGX_RayReconstruction_Hint_Render_Preset rp = toPreset(preset);
    NVSDK_NGX_Parameter_SetUI(ctx->params, presetParamName(pq), static_cast<unsigned int>(rp));

    NVSDK_NGX_DLSSD_Create_Params cp{};
    cp.InDenoiseMode = NVSDK_NGX_DLSS_Denoise_Mode_DLUnified;
    cp.InRoughnessMode = NVSDK_NGX_DLSS_Roughness_Mode_Packed;
    cp.InUseHWDepth = NVSDK_NGX_DLSS_Depth_Type_HW;
    cp.InWidth = inW;
    cp.InHeight = inH;
    cp.InTargetWidth = outW;
    cp.InTargetHeight = outH;
    cp.InPerfQualityValue = pq;
    cp.InFeatureCreateFlags = NVSDK_NGX_DLSS_Feature_Flags_IsHDR | NVSDK_NGX_DLSS_Feature_Flags_MVLowRes;
    cp.InEnableOutputSubrects = false;

    NVSDK_NGX_Result res = NGX_VULKAN_CREATE_DLSSD_EXT1(
        ctx->device, cmd, 1, 1, &ctx->handle, ctx->params, &cp);
    if (NVSDK_NGX_FAILED(res) || !ctx->handle) {
        std::fprintf(stderr, "[rostrum-rt] DLSS-RR CreateFeature (%ux%u -> %ux%u pq=%d preset=%d) failed: 0x%08x\n",
                     inW, inH, outW, outH, perfQuality, preset, static_cast<unsigned>(res));
        ctx->handle = nullptr;
        return 0;
    }

    ctx->inW = inW;
    ctx->inH = inH;
    ctx->outW = outW;
    ctx->outH = outH;
    ctx->perfQuality = perfQuality;
    ctx->preset = preset;
    std::fprintf(stderr, "[rostrum-rt] DLSS-RR feature created: %ux%u -> %ux%u (pq=%d preset=%d)\n",
                 inW, inH, outW, outH, perfQuality, preset);
    return 1;
}

int dlss_rr_evaluate(void* raw, VkCommandBuffer cmd, const DlssRrEvalDesc* d) {
    auto* ctx = static_cast<DlssRrCtx*>(raw);
    if (!ctx || !ctx->params || !ctx->handle || !d) return 0;

    NVSDK_NGX_Resource_VK resColor = makeImageRes(d->color.image, d->color.view, d->color.format, d->color.width, d->color.height, false);
    NVSDK_NGX_Resource_VK resOutput = makeImageRes(d->output.image, d->output.view, d->output.format, d->output.width, d->output.height, true);
    NVSDK_NGX_Resource_VK resDepth = makeImageRes(d->depth.image, d->depth.view, d->depth.format, d->depth.width, d->depth.height, false);
    NVSDK_NGX_Resource_VK resMV = makeImageRes(d->motionVectors.image, d->motionVectors.view, d->motionVectors.format, d->motionVectors.width, d->motionVectors.height, false);
    NVSDK_NGX_Resource_VK resDiff = makeImageRes(d->diffuseAlbedo.image, d->diffuseAlbedo.view, d->diffuseAlbedo.format, d->diffuseAlbedo.width, d->diffuseAlbedo.height, false);
    NVSDK_NGX_Resource_VK resSpec = makeImageRes(d->specularAlbedo.image, d->specularAlbedo.view, d->specularAlbedo.format, d->specularAlbedo.width, d->specularAlbedo.height, false);
    NVSDK_NGX_Resource_VK resNorm = makeImageRes(d->normalsRoughness.image, d->normalsRoughness.view, d->normalsRoughness.format, d->normalsRoughness.width, d->normalsRoughness.height, false);

    NVSDK_NGX_Resource_VK resSpecHit{};
    bool hasSpecHit = (d->specularHitDistance.image != VK_NULL_HANDLE && d->hasMatrices != 0);
    if (hasSpecHit) {
        resSpecHit = makeImageRes(
            d->specularHitDistance.image,
            d->specularHitDistance.view,
            d->specularHitDistance.format,
            d->specularHitDistance.width,
            d->specularHitDistance.height,
            false);
    }

    NVSDK_NGX_Resource_VK resResp{};
    bool hasResp = (d->responsivityMask.image != VK_NULL_HANDLE);
    if (hasResp) {
        resResp = makeImageRes(
            d->responsivityMask.image,
            d->responsivityMask.view,
            d->responsivityMask.format,
            d->responsivityMask.width,
            d->responsivityMask.height,
            false);
    }

    NVSDK_NGX_VK_DLSSD_Eval_Params ep{};
    ep.pInColor = &resColor;
    ep.pInOutput = &resOutput;
    ep.pInDepth = &resDepth;
    ep.pInMotionVectors = &resMV;
    ep.pInDiffuseAlbedo = &resDiff;
    ep.pInSpecularAlbedo = &resSpec;
    ep.pInNormals = &resNorm;
    ep.pInRoughness = nullptr; // Packed in pInNormals.w
    if (hasSpecHit) {
        ep.pInSpecularHitDistance = &resSpecHit;
        ep.pInWorldToViewMatrix = const_cast<float*>(d->worldToViewRowMajor);
        ep.pInViewToClipMatrix = const_cast<float*>(d->viewToClipRowMajor);
    }
    if (hasResp) {
        ep.pInResponsivityMask = &resResp;
    }
    ep.InJitterOffsetX = d->jitterOffsetX;
    ep.InJitterOffsetY = d->jitterOffsetY;
    ep.InRenderSubrectDimensions.Width = (d->renderW > 0 && d->renderW <= ctx->inW) ? d->renderW : ctx->inW;
    ep.InRenderSubrectDimensions.Height = (d->renderH > 0 && d->renderH <= ctx->inH) ? d->renderH : ctx->inH;
    ep.InReset = d->reset;
    ep.InMVScaleX = d->mvScaleX;
    ep.InMVScaleY = d->mvScaleY;
    ep.InFrameTimeDeltaInMsec = d->frameTimeDeltaMs;
    ep.InPreExposure = 1.0f;
    ep.InExposureScale = 1.0f;

    NVSDK_NGX_Result res = NGX_VULKAN_EVALUATE_DLSSD_EXT(cmd, ctx->handle, ctx->params, &ep);
    if (NVSDK_NGX_FAILED(res)) {
        std::fprintf(stderr, "[rostrum-rt] DLSS-RR Evaluate failed: 0x%08x\n", static_cast<unsigned>(res));
        return 0;
    }
    return 1;
}

} // extern "C"
