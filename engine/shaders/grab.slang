// Points, edges and faces of a mesh dragged (engine grab.rs): the picked points and their weights lie here from the press
// on, a move sends one matrix a side, and the vertices round them are written where they lie in Luna's vertex buffer.
// Four passes, each over the touched part of the mesh alone: the points, their faces' normals, then the drawn vertices'
// places, normals and UVs, then their tangents (which read their neighbours' places).
//
// A corner's normal is core poly.cpp corners()': its own face's, and on a smooth mesh the sum of the faces round its
// point that lie within 30 degrees of it. grab.rs `Patch::laid` says the same on the processor.
#include "vert_pack.slang"

struct GrabPush {
    uint count;        // of what the pass goes over: points, faces, vertices
    uint vertexBase;   // the mesh's first vertex in gVerts
    uint flags;        // GRAB_*
    // where each list of gList starts:
    uint holdAt;       // each point's first hold (points + 1)
    uint hold;         // a hold: its side, its weight (float)
    uint faceAt;       // each face's first corner (faces + 1)
    uint corner;       // the corners' points
    uint ringAt;       // each point's first face (points + 1)
    uint ring;         // the faces round the points
    uint vert;         // a drawn vertex, its point, its own face
    uint roundAt;      // each drawn vertex's first triangle (vertices + 1)
    uint round;        // a triangle's next and last corner, as drawn vertices
    uint uv;           // GRAB_UVS: a drawn vertex's UV at the press and what a unit of the drag adds to it (4 floats)
    uint far;          // GRAB_UVS: the side whose move's x says how far the drag is
};
[[vk::push_constant]] ConstantBuffer<GrabPush> gPush;

static const uint GRAB_SMOOTH = 1u;
static const uint GRAB_FLIPPED = 2u;   // the mesh was turned inside out as it was welded (RtMeshData::normalsFlipped)
static const uint GRAB_UVS = 4u;
static const float COS_30 = 0.8660254;

[[vk::binding(0, 0)]] StructuredBuffer<float4> gPress;     // each point at the press
[[vk::binding(1, 0)]] StructuredBuffer<float4> gSide;      // a side: three rows (what the map adds, the move), its pivot
[[vk::binding(2, 0)]] StructuredBuffer<uint> gList;
[[vk::binding(3, 0)]] RWStructuredBuffer<float4> gPos;     // each point now
[[vk::binding(4, 0)]] RWStructuredBuffer<float4> gFace;    // each face's normal, twice its area long
[[vk::binding(5, 0)]] RWStructuredBuffer<uint> gVerts;     // Luna's vertex buffer as words, VERT_WORDS a vertex

[shader("compute")]
[numthreads(64, 1, 1)]
void csGrabPoints(uint3 tid : SV_DispatchThreadID) {
    uint q = tid.x;
    if (q >= gPush.count) return;
    float3 p = gPress[q].xyz, now = p;
    uint end = gList[gPush.holdAt + q + 1u];
    for (uint h = gList[gPush.holdAt + q]; h < end; ++h) {
        uint s = gList[gPush.hold + h * 2u] * 4u;
        float w = asfloat(gList[gPush.hold + h * 2u + 1u]);
        float3 d = p - gSide[s + 3u].xyz;
        float4 r0 = gSide[s], r1 = gSide[s + 1u], r2 = gSide[s + 2u];
        now += w * float3(dot(r0.xyz, d) + r0.w, dot(r1.xyz, d) + r1.w, dot(r2.xyz, d) + r2.w);
    }
    gPos[q] = float4(now, 0.0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csGrabFaces(uint3 tid : SV_DispatchThreadID) {
    uint f = tid.x;
    if (f >= gPush.count) return;
    uint first = gList[gPush.faceAt + f], n = gList[gPush.faceAt + f + 1u] - first;
    float3 s = float3(0.0, 0.0, 0.0);
    // (Newell's sum, taken from the face's first corner: the same normal, and no digits lost far from the origin)
    float3 o = gPos[gList[gPush.corner + first]].xyz;
    for (uint i = 0u; i < n; ++i) {
        float3 a = gPos[gList[gPush.corner + first + i]].xyz - o;
        float3 b = gPos[gList[gPush.corner + first + (i + 1u) % n]].xyz - o;
        s += float3((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y));
    }
    gFace[f] = float4(s, 0.0);
}

float3 faceUnit(uint f) {
    float3 n = gFace[f].xyz;
    float l = length(n);
    return l > 1e-20 ? n / l : float3(0.0, 1.0, 0.0);
}

float3 cornerNormal(uint q, uint f) {
    float3 own = faceUnit(f), n = own;
    if ((gPush.flags & GRAB_SMOOTH) != 0u) {
        float3 sum = float3(0.0, 0.0, 0.0);
        uint end = gList[gPush.ringAt + q + 1u];
        for (uint i = gList[gPush.ringAt + q]; i < end; ++i) {
            uint g = gList[gPush.ring + i];
            if (dot(faceUnit(g), own) >= COS_30) sum += gFace[g].xyz;
        }
        float l = length(sum);
        if (l > 1e-20) n = sum / l;
    }
    return (gPush.flags & GRAB_FLIPPED) != 0u ? -n : n;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csGrabPlaces(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gPush.count) return;
    uint r = gPush.vert + tid.x * 3u;
    uint at = (gPush.vertexBase + gList[r]) * VERT_WORDS;
    float3 P = gPos[gList[r + 1u]].xyz;
    gVerts[at] = asuint(P.x);
    gVerts[at + 1u] = asuint(P.y);
    gVerts[at + 2u] = asuint(P.z);
    gVerts[at + 3u] = octEncode(cornerNormal(gList[r + 1u], gList[r + 2u]));
    if ((gPush.flags & GRAB_UVS) != 0u) {
        uint u = gPush.uv + tid.x * 4u;
        float by = gSide[gPush.far * 4u].w;
        gVerts[at + 4u] = asuint(asfloat(gList[u]) + asfloat(gList[u + 2u]) * by);
        gVerts[at + 5u] = asuint(asfloat(gList[u + 1u]) + asfloat(gList[u + 3u]) * by);
    }
}

float3 placeOf(uint v) {
    uint at = (gPush.vertexBase + v) * VERT_WORDS;
    return float3(asfloat(gVerts[at]), asfloat(gVerts[at + 1u]), asfloat(gVerts[at + 2u]));
}

float2 uvOf(uint v) {
    uint at = (gPush.vertexBase + v) * VERT_WORDS;
    return float2(asfloat(gVerts[at + 4u]), asfloat(gVerts[at + 5u]));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void csGrabTangents(uint3 tid : SV_DispatchThreadID) {
    if (tid.x >= gPush.count) return;
    uint r = gPush.vert + tid.x * 3u;
    uint v = gList[r];
    uint at = (gPush.vertexBase + v) * VERT_WORDS;
    float3 P = placeOf(v), N = cornerNormal(gList[r + 1u], gList[r + 2u]);
    float2 uv = uvOf(v);
    float3 sum = float3(0.0, 0.0, 0.0);
    uint end = gList[gPush.roundAt + tid.x + 1u];
    for (uint q = gList[gPush.roundAt + tid.x]; q < end; ++q) {
        uint a = gList[gPush.round + q * 2u], b = gList[gPush.round + q * 2u + 1u];
        sum += tangentShare(N, placeOf(a) - P, placeOf(b) - P, uvOf(a) - uv, uvOf(b) - uv);
    }
    gVerts[at + 6u] = tangentWord(N, sum, gVerts[at + 6u]);
}
