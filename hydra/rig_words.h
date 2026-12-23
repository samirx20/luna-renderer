// The long lists of a skinned mesh's rig, and of the skin its hair stands on (rostrum_rt_ffi.h rt_set_rig,
// rt_set_mesh_ride_on), handed from the core to Luna in the process both are in. The card holds them from then on, so they
// are made when an engine asks for them and held by neither side after: a new engine, or a card that was lost, asks again.
//
// Standard: Unreal frees a skeletal mesh's vertices on the processor once the card has them (bAllowCPUAccess off).
#pragma once

#include <memory>

#include <pxr/base/vt/array.h>
#include <pxr/base/vt/types.h>

namespace rostrum_rig {

struct Words {
    virtual ~Words() = default;
    // One block of 4-byte words. Called while a picture is synced, on its thread.
    virtual PXR_NS::VtUIntArray Get() const = 0;
};
// (in a render command's arguments)
using WordsPtr = std::shared_ptr<const Words>;

}  // namespace rostrum_rig
