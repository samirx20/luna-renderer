// A mesh whose points the host moves (a stroke's rows, an animated mesh's next frame), written where it lies in Luna's vertex
// buffer (engine moved.rs). csMoved: the places and normals that were sent, one thread a vertex sent. When all of the mesh
// moved its tangents follow, as hydra/mesh.cpp's own are made: csMovedShares adds each triangle's share to its three
// vertices, csMovedTangents lays the sums. The triangles add to one vertex from many threads, so the sums are whole numbers.
#include "vert_pack.slang"

struct MovedPush {
    uint first;     // this dispatch's first vertex sent, triangle or vertex
    uint count;     // how many there are of them in all
    uint vertices;  // the mesh's first vertex in gVerts
    uint indices;   // the mesh's first index in gIndices
    uint listed;    // how many vertex numbers lead gSent (0: every vertex, in order)
    uint stride;    // words a vertex sent: 4, or 6 with its UV
};
[[vk::push_constant]] ConstantBuffer<MovedPush> gPush;

[[vk::binding(0, 0)]] StructuredBuffer<uint> gSent;       // vertex numbers, then x, y, z, packed normal (, u, v) each
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gVerts;    // Luna's vertex buffer as words, VERT_WORDS a vertex
[[vk::binding(2, 0)]] StructuredBuffer<uint> gIndices;    // the triangles, numbered from the mesh's first vertex
[[vk::binding(3, 0)]] RWStructuredBuffer<int> gSums;      // 3 a vertex, SHARE_ONE = 1

// (the angles round a vertex add to a few turns: far below 2^31)
static const float SHARE_ONE = 4194304.0;
// tangentShare's own mark of a triangle with no UV direction is too small a number for the sums: a thousand times that
static const float NO_UV = 1e-5, NO_UV_LIFT = 1e3;

[shader("compute")]
[numthreads(64, 1, 1)]
void csMoved(uint3 tid : SV_DispatchThreadID) {
    uint i = gPush.first + tid.x;
    if (i >= gPush.count) return;
    uint v = gPush.listed != 0u ? gSent[i] : i;
    uint from = gPush.listed + i * gPush.stride, at = (gPush.vertices + v) * VERT_WORDS;
    for (uint k = 0u; k < gPush.stride; ++k) gVerts[at + k] = gSent[from + k];
}

float3 placeOf(uint at) { return float3(asfloat(gVerts[at]), asfloat(gVerts[at + 1u]), asfloat(gVerts[at + 2u])); }
float2 uvOf(uint at) { return float2(asfloat(gVerts[at + 4u]), asfloat(gVerts[at + 5u])); }

[shader("compute")]
[numthreads(64, 1, 1)]
void csMovedShares(uint3 tid : SV_DispatchThreadID) {
    uint t = gPush.first + tid.x;
    if (t >= gPush.count) return;
    uint v[3], at[3];
    float3 p[3];
    float2 uv[3];
    for (uint c = 0u; c < 3u; ++c) {
        v[c] = gIndices[gPush.indices + t * 3u + c];
        at[c] = (gPush.vertices + v[c]) * VERT_WORDS;
        p[c] = placeOf(at[c]);
        uv[c] = uvOf(at[c]);
    }
    for (uint c = 0u; c < 3u; ++c) {
        uint a = (c + 1u) % 3u, b = (c + 2u) % 3u;
        float3 share = tangentShare(octDecode(gVerts[at[c] + 3u]), p[a] - p[c], p[b] - p[c], uv[a] - uv[c], uv[b] - uv[c]);
        if (length(share) < NO_UV) share *= NO_UV_LIFT;
        int3 whole = int3(round(share * SHARE_ONE));
        InterlockedAdd(gSums[v[c] * 3u], whole.x);
        InterlockedAdd(gSums[v[c] * 3u + 1u], whole.y);
        InterlockedAdd(gSums[v[c] * 3u + 2u], whole.z);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csMovedTangents(uint3 tid : SV_DispatchThreadID) {
    uint v = gPush.first + tid.x;
    if (v >= gPush.count) return;
    uint at = (gPush.vertices + v) * VERT_WORDS;
    float3 sum = float3(gSums[v * 3u], gSums[v * 3u + 1u], gSums[v * 3u + 2u]) / SHARE_ONE;
    gVerts[at + 6u] = tangentWord(octDecode(gVerts[at + 3u]), sum, gVerts[at + 6u]);
}
