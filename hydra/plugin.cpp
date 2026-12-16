#include "delegate.h"
#include "rostrum_rt_ffi.h"

#include <pxr/imaging/hd/rendererCreateArgs.h>
#include <pxr/imaging/hd/rendererPlugin.h>
#include <pxr/imaging/hd/rendererPluginRegistry.h>

PXR_NAMESPACE_OPEN_SCOPE

class HdRostrumRTPlugin final : public HdRendererPlugin {
public:
    HdRenderDelegate *CreateRenderDelegate() override { return new HdRostrumRTDelegate({}); }
    HdRenderDelegate *CreateRenderDelegate(HdRenderSettingsMap const &settings) override
    {
        return new HdRostrumRTDelegate(settings);
    }
    void DeleteRenderDelegate(HdRenderDelegate *d) override { delete d; }

    // Any Vulkan device loads Luna: Luna creates its own Vulkan device directly via rostrum_rt, so it does NOT
    // depend on USD's Hgi GL/Vulkan compositor (`args.gpuEnabled` may be false for headless Vulkan-only Hydra).
    bool IsSupported(HdRendererCreateArgs const & /*args*/, std::string *why) const override
    {
        if (rt_is_vulkan_supported() == 0) {
            if (why) *why = "No Vulkan device found for Luna";
            return false;
        }
        return true;
    }

    bool IsSupported(bool /*gpuEnabled*/) const override { return rt_is_vulkan_supported() != 0; }
};

TF_REGISTRY_FUNCTION(TfType)
{
    HdRendererPluginRegistry::Define<HdRostrumRTPlugin>();
}

PXR_NAMESPACE_CLOSE_SCOPE
