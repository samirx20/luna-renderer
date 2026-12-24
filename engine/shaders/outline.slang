// The selection's and the hover's mask (outline.rs), drawn within the frame's own command buffer: the flagged items
// alone, by raster.slang's own vertex code, into two bytes a pixel the window's picture pass makes the ring from
// (core/view/shaders/native_post.frag). Whether an item shows at a pixel is read off the frame just drawn.
//
//   red    bit 0 a selected item is at the pixel, bit 1 a hovered one, bit 2 the picture shows it there (off: something
//          stands before it, and the view draws no line along that part of its edge)
//   green  the item's hash, never 0 where red is not: the view draws a seam where two flagged items meet; 255 for hair
//          and fur, which make none (outline.rs STRANDS_HASH)
#define LUNA_OUTLINE 1
#include "raster.slang"

// What the frame shows: its window depth, and (Luna Raster's frames only) its pick ids.
[[vk::binding(0, 1)]] Texture2D<float> gShownDepth;
[[vk::binding(1, 1)]] Texture2D<uint4> gShownPick;

// outline.rs MARK_*
static const uint MARK_FLAGS = 3u;
static const uint MARK_CUT = 4u;     // its material may leave pixels out in ways only the frame itself knows
static const uint MARK_PLACES = 8u;  // items of one shape: an instance is an item
static const uint MARK_TRACED = 16u; // the frame is the path tracer's: no ids, its depth alone
static const uint MARK_HASH_SHIFT = 8u;

static const uint HIDDEN = 0u;  // something stands before it
static const uint SHOWN = 1u;
static const uint OPEN = 2u;    // the picture shows what is behind it: a pixel its material, or a thinned drag, left out

// Knuth's multiplicative hash's top byte, 0 lifted to 1, 255 the strands' (outline.rs mask_hash)
uint maskHash(uint id) {
    return clamp((id * 2654435761u) >> 24u, 1u, 254u);
}

// Against a frame of Luna Raster's: the ids say it, and where they name another item, which of the two is nearer.
uint inRaster(VsOut i, uint object, float mine, bool xray) {
    int3 at = int3(int2(i.pos.xy), 0);
    uint4 top = gShownPick.Load(at);
    if (top.x == 0xFFFFFFFFu) return xray ? HIDDEN : OPEN;
    const uint marks = GLASS_BIT | FRONT_BIT;
    bool same = (top.x & OBJ_ID_MASK) == object;
    if (same && ((i.mark & MARK_PLACES) == 0u || (top.y & ~marks) == (i.localInst & ~marks))) return SHOWN;
    if (xray) return HIDDEN;
    bool front = (i.localInst & FRONT_BIT) != 0u;
    bool topFront = (top.y & FRONT_BIT) != 0u;
    if (front != topFront) return front ? OPEN : HIDDEN;
    return 1.0 - gShownDepth.Load(at) < (1.0 - mine) * 0.9999 ? OPEN : HIDDEN;
}

// Against the path tracer's: its depth is one ray's, up to a pixel away and at the live view's reduced size, so the
// nearest of the texels round this one answers.
uint inTraced(VsOut i, float mine) {
    int2 hi = int2(gRU.params.zw) - 1;
    int2 at = int2(i.pos.xy);
    float deep = 1.0 - mine;
    float slack = gRU.eyeOrtho.w > 0.5 ? 4e-6 : deep * 2e-3 + 4e-7;
    bool behind = false;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float d = 1.0 - gShownDepth.Load(int3(clamp(at + int2(x, y), int2(0), hi), 0));
            if (abs(d - deep) <= slack) return SHOWN;
            behind = behind || d < deep;
        }
    }
    return behind ? OPEN : HIDDEN;
}

VsOut steadied(VsOut o) {
    o.pos.xy += gPush.steady * o.pos.w;
    return o;
}

[shader("vertex")]
VsOut vsOutline(uint vid : SV_VulkanVertexID, uint iid : SV_VulkanInstanceID) {
    return steadied(meshVertex(vid, iid));
}

[shader("vertex")]
VsOut vsOutlineRibbon(uint vid : SV_VulkanVertexID, uint iid : SV_VulkanInstanceID) {
    return steadied(ribbonVertex(vid, iid));
}

[shader("fragment")]
float2 fsOutline(VsOut i) : SV_Target0 {
    if (clippedAway(i.worldPos)) discard;
    bool traced = (i.mark & MARK_TRACED) != 0u;
    bool xray = !traced && gRU.params.x == SHADE_WIRE && (gRU.params.y & FLAG_XRAY) != 0u;
    GpuInstance inst = gInstances[i.instIdx];
    // (as fsRaster: X-ray draws the edges alone, everything else is cut where its opacity picture cuts it)
    if (xray && edgeFactor(i, true) < 0.02) discard;
    if (!xray && alphaCut(gMaterials[inst.materialIndex], i.uv)) discard;

    uint object = inst.objectId & OBJ_ID_MASK;
    float mine = surfaceDepth(i);
    uint shows = traced ? inTraced(i, mine) : inRaster(i, object, mine, xray);
    if (shows == OPEN && (i.mark & MARK_CUT) != 0u) discard;

    uint flags = (i.mark & MARK_FLAGS) | (shows == HIDDEN ? 0u : 4u);
    uint hash = (i.mark >> MARK_HASH_SHIFT) & 0xFFu;
    if ((i.mark & MARK_PLACES) != 0u) {
        hash = maskHash(object + ((i.localInst & ~(GLASS_BIT | FRONT_BIT)) + 1u) * 0x9E3779B1u);
    }
    return float2(float(flags), float(hash)) / 255.0;
}
