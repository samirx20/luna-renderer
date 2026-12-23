// A deforming mesh at one time of the shutter (engine shutter.rs), written where it lies in Luna's vertex buffer: one
// thread a vertex. Places and, where they are known at both ends, normals; the UV, tangent and colour stay as they were
// sent. The mesh's own places and normals are put by before the first time and put back after the last.
#include "vert_pack.slang"

struct ShutterPush {
    uint vertexBase;   // the mesh's first vertex in gVerts
    uint first;        // the dispatch's first vertex of the mesh
    uint count;        // the mesh's vertices
    uint flags;        // SH_*
    float t;           // 0 the shutter opens, 1 it closes
};
[[vk::push_constant]] ConstantBuffer<ShutterPush> gPush;

static const uint SH_KEEP = 1u;      // gVerts holds the mesh's own: put by first
static const uint SH_OWN = 2u;       // the mesh's own put back
static const uint SH_NORMALS = 4u;   // gEnds has normals

[[vk::binding(0, 0)]] StructuredBuffer<uint> gEnds;    // a vertex's place and packed normal as the shutter opens, then as it closes
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gOwn;   // its own place and packed normal
[[vk::binding(2, 0)]] RWStructuredBuffer<uint> gVerts; // Luna's vertex buffer as words, VERT_WORDS a vertex

// vert_pack.slang octEncode's way back
float3 octDecode(uint bits) {
    float x = max(-1.0, float(int(bits << 16) >> 16) / 32767.0), y = max(-1.0, float(int(bits) >> 16) / 32767.0);
    float z = 1.0 - abs(x) - abs(y), t = max(-z, 0.0);
    return normalize(float3(x + (x >= 0.0 ? -t : t), y + (y >= 0.0 ? -t : t), z));
}

float3 placeAt(uint e) { return float3(asfloat(gEnds[e]), asfloat(gEnds[e + 1u]), asfloat(gEnds[e + 2u])); }

[shader("compute")]
[numthreads(64, 1, 1)]
void csShutter(uint3 tid : SV_DispatchThreadID) {
    uint v = gPush.first + tid.x;
    if (v >= gPush.count) return;
    uint at = (gPush.vertexBase + v) * VERT_WORDS, own = v * 4u, a = v * 8u, b = a + 4u;
    if ((gPush.flags & SH_OWN) != 0u) {
        for (uint k = 0u; k < 4u; ++k) gVerts[at + k] = gOwn[own + k];
        return;
    }
    if ((gPush.flags & SH_KEEP) != 0u) {
        for (uint k = 0u; k < 4u; ++k) gOwn[own + k] = gVerts[at + k];
    }
    float3 p0 = placeAt(a), P = p0 + (placeAt(b) - p0) * gPush.t;
    gVerts[at] = asuint(P.x);
    gVerts[at + 1u] = asuint(P.y);
    gVerts[at + 2u] = asuint(P.z);
    uint normal = gOwn[own + 3u];
    if ((gPush.flags & SH_NORMALS) != 0u) {
        float3 n0 = octDecode(gEnds[a + 3u]), n = n0 + (octDecode(gEnds[b + 3u]) - n0) * gPush.t;
        float l2 = dot(n, n);
        if (l2 > 1e-24 && !isinf(l2) && !isnan(l2)) normal = octEncode(n / sqrt(l2));
    }
    gVerts[at + 3u] = normal;
}
