// Where everything that moves is at each time of an open shutter: a render with motion blur has its scene synced by Hydra
// once, at the frame, and is drawn at many times round it (HdRostrumRTRenderPass::_Execute). Each time's places are read
// from Hydra's own scene, exactly as a sync at that time would, and put into RtScene, from which the engine is told as ever.
#pragma once

#include "instancer.h"
#include "scene.h"

#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

// The meshes, strands, copies and lights that move, put back where the frame has them when this goes. (Defined in mesh.cpp.)
class RtPlaces {
public:
    RtPlaces(HdRenderIndex &index, RtScene &scene);
    ~RtPlaces();
    RtPlaces(RtPlaces const &) = delete;
    RtPlaces &operator=(RtPlaces const &) = delete;
    // As they are so many frames after the one drawn.
    void At(float frames);

private:
    struct Mesh {
        RtMeshData *mesh;
        HdMatrixDataSourceHandle place;
        HdRostrumRTInstancer *copies;  // null: it has none
        GfMatrix4d xform;              // the frame's own
        std::vector<GfMatrix4d> instances;
    };
    struct Light {
        RtLightData *light;
        HdMatrixDataSourceHandle place;
        GfMatrix4d xform;
    };
    RtScene &_scene;
    std::vector<Mesh> _meshes;
    std::vector<Light> _lights;
};

PXR_NAMESPACE_CLOSE_SCOPE
