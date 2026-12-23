// What a skinned mesh does to the hair on it, worked out where the mesh was just bent (engine groom_frames.rs): each skin
// point the roots stand between gives its turn from rest and its place now, into the gTurn strand_ride.slang lays the
// strands by. One thread a place; nothing comes from the host.
//
// core groom_ride.cpp `frame_at` and `turns_of`: the normal is the sum of the triangles round the place, the tangent
// what its neighbours make of the rest's, and the turn takes the rest's frame to this one. groom_frames.rs
// `RideSkin::turns` says the same on the processor.

struct FramesPush {
    uint places;
    uint triAt;    // where each list of gSkin starts: the first of each place's triangles (places + 1),
    uint nearAt;   // the first of its neighbours (places + 1),
    uint restAt;   // its frame at rest: tangent, third axis, normal (9 floats),
    uint tris;     // the other two corners of each triangle round it, in the face's order,
    uint near;     // each neighbour and how far it lies along the rest's tangent (float)
};
[[vk::push_constant]] ConstantBuffer<FramesPush> gPush;

[[vk::binding(0, 0)]] StructuredBuffer<float4> gPoint;     // the rig's points now (deform_common.slang gPos)
[[vk::binding(1, 0)]] StructuredBuffer<uint> gSkin;        // each place's point first, then the lists above
[[vk::binding(2, 0)]] RWStructuredBuffer<float> gTurn;     // 12 a place: a row of its turn and a coordinate, x3

// (cross products of millimetre triangles: 1e-6 long and less, far above this)
static const float NOTHING = 1e-18;

[shader("compute")]
[numthreads(64, 1, 1)]
void csGroomFrames(uint3 tid : SV_DispatchThreadID) {
    uint u = tid.x;
    if (u >= gPush.places) return;
    float3 o = gPoint[gSkin[u]].xyz;

    float3 n = float3(0.0);
    uint end = gSkin[gPush.triAt + u + 1u];
    for (uint q = gSkin[gPush.triAt + u]; q < end; ++q) {
        float3 a = gPoint[gSkin[gPush.tris + q * 2u]].xyz - o;
        float3 b = gPoint[gSkin[gPush.tris + q * 2u + 1u]].xyz - o;
        n += cross(a, b);
    }
    float l = length(n);
    n = l > NOTHING ? n / l : float3(0.0, 1.0, 0.0);

    float3 t = float3(0.0);
    end = gSkin[gPush.nearAt + u + 1u];
    for (uint q = gSkin[gPush.nearAt + u]; q < end; ++q)
        t += asfloat(gSkin[gPush.near + q * 2u + 1u]) * (gPoint[gSkin[gPush.near + q * 2u]].xyz - o);
    t -= dot(t, n) * n;
    l = length(t);
    t = l > NOTHING ? t / l : normalize(cross(n, abs(n.x) < 0.9 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0)));
    float3 s = cross(n, t);

    uint r = gPush.restAt + u * 9u;
    float3 t0 = float3(asfloat(gSkin[r]), asfloat(gSkin[r + 1u]), asfloat(gSkin[r + 2u]));
    float3 s0 = float3(asfloat(gSkin[r + 3u]), asfloat(gSkin[r + 4u]), asfloat(gSkin[r + 5u]));
    float3 n0 = float3(asfloat(gSkin[r + 6u]), asfloat(gSkin[r + 7u]), asfloat(gSkin[r + 8u]));
    for (uint k = 0u; k < 3u; ++k) {
        float3 row = t[k] * t0 + s[k] * s0 + n[k] * n0;
        uint w = u * 12u + k * 4u;
        gTurn[w] = row.x;
        gTurn[w + 1u] = row.y;
        gTurn[w + 2u] = row.z;
        gTurn[w + 3u] = o[k];
    }
}
