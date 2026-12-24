// Prims of a render index to be synced again though nothing of them changed. HdChangeTracker's own Mark*Dirty refuse it
// where the scene comes through scene indices alone ("Calling method on HdChangeTracker that requires emulation", and
// that error fails the picture), so what observes the last scene index is told of a change there, as that index would.
#pragma once
#include <pxr/imaging/hd/dataSourceLocator.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/sceneIndexObserver.h>
#include <pxr/usd/sdf/path.h>

namespace rostrum_mark {

inline void Again(PXR_NS::HdRenderIndex &index, PXR_NS::SdfPathVector const &paths, PXR_NS::HdDataSourceLocatorSet const &what)
{
    PXR_NS::HdSceneIndexBaseRefPtr const last = index.GetTerminalSceneIndex();
    PXR_NS::SdfPathVector const &drawn = index.GetRprimIds();
    if (paths.empty() || !last || drawn.empty()) return;
    // (the index's one scene delegate, which it gives by a prim it draws)
    auto *hears = dynamic_cast<PXR_NS::HdSceneIndexObserver *>(index.GetSceneDelegateForRprim(drawn.front()));
    if (!hears) return;
    PXR_NS::HdSceneIndexObserver::DirtiedPrimEntries entries;
    for (PXR_NS::SdfPath const &p : paths)
        if (!p.IsEmpty()) entries.emplace_back(p, what);
    if (!entries.empty()) hears->PrimsDirtied(*last, entries);
}

}  // namespace rostrum_mark
