// Rays for a caller that draws nothing (engine ray_batch.rs; the texture baker): each ray of the batch traced through one
// set's triangles, both faces, its hit written beside it.

struct RayPush {
    uint count;
};
[[vk::push_constant]] ConstantBuffer<RayPush> gPush;

[[vk::binding(0, 0)]] RaytracingAccelerationStructure gTriangles;
[[vk::binding(1, 0)]] StructuredBuffer<float4> gRays;        // two a ray: origin, nearest; direction, farthest
[[vk::binding(2, 0)]] RWStructuredBuffer<float4> gHits;      // distance (below 0: none), triangle's bits, weights of its 2nd and 3rd corner

void follow<let FLAGS : uint>(uint i) {
    if (i >= gPush.count) return;
    float4 a = gRays[2u * i], b = gRays[2u * i + 1u];
    float4 hit = float4(-1.0, asfloat(0xffffffffu), 0.0, 0.0);
    if (b.w >= a.w) {
        RayDesc ray;
        ray.Origin = a.xyz;
        ray.TMin = a.w;
        ray.Direction = b.xyz;
        ray.TMax = b.w;
        RayQuery<FLAGS> q;
        q.TraceRayInline(gTriangles, FLAGS, 0xff, ray);
        while (q.Proceed()) {}
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
            hit = float4(q.CommittedRayT(), asfloat(q.CommittedPrimitiveIndex()), q.CommittedTriangleBarycentrics());
    }
    gHits[i] = hit;
}

// The nearest triangle.
[shader("compute")]
[numthreads(64, 1, 1)]
void csTraceClosest(uint3 tid : SV_DispatchThreadID) {
    follow<RAY_FLAG_FORCE_OPAQUE>(tid.x);
}

// Whether there is one: the first that is found.
[shader("compute")]
[numthreads(64, 1, 1)]
void csTraceAny(uint3 tid : SV_DispatchThreadID) {
    follow<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH>(tid.x);
}
