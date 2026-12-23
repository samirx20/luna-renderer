// A bent mesh's points into Luna's vertex buffer (engine deform_gpu.rs), after the core's deform kernels
// (core/shaders/deform) have left them in gPos / gNrm: one thread a drawn vertex. Position, normal and tangent are
// written; the UV, the tangent's handedness (bit 0) and the colour stay as rt_set_mesh sent them.
//
// The tangent is hydra/mesh.cpp MovePoints' own: each triangle round the vertex gives its UV tangent in the normal's
// plane, times the angle at the vertex (TriangleTangents), and the sum goes into the normal's plane (SetTangent). Where
// that adds over the triangles, this gathers over the vertex's own, so nothing is written by two threads.

#include "vert_pack.slang"

struct PackPush {
    uint vertexBase;   // the mesh's first vertex in gVerts
    uint vertexCount;
    uint flags;        // PK_*
    uint pad;
};
[[vk::push_constant]] ConstantBuffer<PackPush> gPush;

static const uint PK_NORMALS = 1u;   // the rig has normals
static const uint PK_FLIPPED = 2u;   // the mesh was turned inside out as it was welded (RtMeshData::normalsFlipped)

[[vk::binding(0, 0)]] StructuredBuffer<float4> gPos;       // each point now
[[vk::binding(1, 0)]] StructuredBuffer<float4> gNrm;
[[vk::binding(2, 0)]] StructuredBuffer<uint> gPoint;       // drawn vertex -> point
[[vk::binding(3, 0)]] StructuredBuffer<uint> gRoundAt;     // vertexCount + 1: each vertex's first in gRound
[[vk::binding(4, 0)]] StructuredBuffer<uint2> gRound;      // the next and the last corner of each triangle round it
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gVerts;     // Luna's vertex buffer as words, VERT_WORDS a vertex

float3 posOf(uint v) { return gPos[gPoint[v]].xyz; }

float2 uvOf(uint v) {
    uint at = (gPush.vertexBase + v) * VERT_WORDS;
    return float2(asfloat(gVerts[at + 4u]), asfloat(gVerts[at + 5u]));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csRigPack(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= gPush.vertexCount) return;
    uint at = (gPush.vertexBase + v) * VERT_WORDS;
    uint i = gPoint[v];
    float3 P = gPos[i].xyz;
    gVerts[at] = asuint(P.x);
    gVerts[at + 1u] = asuint(P.y);
    gVerts[at + 2u] = asuint(P.z);
    if ((gPush.flags & PK_NORMALS) == 0u) return;

    float3 N = (gPush.flags & PK_FLIPPED) != 0u ? -gNrm[i].xyz : gNrm[i].xyz;
    float nl = length(N);
    N = nl > 1e-12 ? N / nl : float3(0.0, 1.0, 0.0);
    gVerts[at + 3u] = octEncode(N);

    float2 uv = uvOf(v);
    float3 sum = float3(0.0, 0.0, 0.0);
    for (uint q = gRoundAt[v]; q < gRoundAt[v + 1u]; ++q) {
        uint2 o = gRound[q];
        float3 e1 = posOf(o.x) - P, e2 = posOf(o.y) - P;
        sum += tangentShare(N, e1, e2, uvOf(o.x) - uv, uvOf(o.y) - uv);
    }
    gVerts[at + 6u] = tangentWord(N, sum, gVerts[at + 6u]);
}
