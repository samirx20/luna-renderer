// Hair on skin that moves, posed on the card (engine strand_ride.rs; its own descriptor sets).
//
// What the skin does comes in gTurn (a turn and a place for each skin point the roots stand between), from the host or
// from a kernel that works it out here; the strands at rest are kept in gRest (csStrandRest). csStrandRide writes every
// control point into gCvSegments, in place, once, its radius left alone; csStrandBoxes makes the boxes the strands' BLAS
// is built from, posed or not; csStrandTubes lays the tubes a glowing coat's light is picked from. strand_ride.rs `strand_turn` / `posed` say the same on the processor, and core
// groom_ride.cpp `lay` before both: the turns of the three points blended, made square again, about the root's place.

struct RidePush {
    uint base;      // the mesh's first row in gCvSegments (curves.slang cvLoad)
    uint segCount;  // its segments: its control points' rows follow theirs
    uint first;     // this dispatch's first segment, or point (a groom past 65535 groups takes several)
    uint count;     // csStrandRest: its control points, bit 31: they are put back; csStrandTubes: the tubes' first vertex
};
[[vk::push_constant]] ConstantBuffer<RidePush> gPush;

[[vk::binding(0, 0)]] RWStructuredBuffer<uint4> gRow;        // gCvSegments
[[vk::binding(1, 0)]] RWStructuredBuffer<float> gRest;       // the control points at rest, xyz
[[vk::binding(2, 0)]] StructuredBuffer<uint> gStrand;        // STRAND_WORDS each: skin points x3, weights x3
[[vk::binding(3, 0)]] StructuredBuffer<float> gPlaceRest;    // each skin point at rest, xyz
[[vk::binding(4, 0)]] StructuredBuffer<float> gTurn;         // each skin point now: a row of its turn and a coordinate of its place, x3
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gBoxes;      // VkAabbPositionsKHR a segment
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gCorner;     // gVertices, 8 words a vertex: its place is the first three

static const uint STRAND_WORDS = 6u;
static const uint BASIS_BEZIER = 0u;   // curves.slang CV_BASIS_*
static const uint BASIS_BSPLINE = 1u;
static const uint BASIS_CATMULL_ROM = 2u;
static const uint BASIS_LINEAR = 3u;

float3 unitOr(float3 v, float3 other) {
    float l = length(v);
    return l > 1e-20 ? v / l : other;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csStrandRide(uint3 tid : SV_DispatchThreadID) {
    uint i = gPush.first + tid.x;
    if (i >= gPush.segCount) return;
    uint4 seg = gRow[gPush.base + i];
    // its control points but those the segment before it has too: a line has two, any other segment four
    uint from = seg.x, end = seg.x + ((seg.y & 3u) == BASIS_LINEAR ? 2u : 4u);
    if (i > 0u) {
        uint4 b = gRow[gPush.base + i - 1u];
        if (b.y == seg.y) from = max(from, b.x + (end - seg.x));
    }
    uint rec = (seg.y >> 2u) * STRAND_WORDS;

    float3 row0 = float3(0.0), row1 = float3(0.0), root = float3(0.0), to = float3(0.0);
    for (uint c = 0u; c < 3u; ++c) {
        uint u = gStrand[rec + c];
        float w = asfloat(gStrand[rec + 3u + c]);
        uint t = u * 12u;
        row0 += w * float3(gTurn[t], gTurn[t + 1u], gTurn[t + 2u]);
        row1 += w * float3(gTurn[t + 4u], gTurn[t + 5u], gTurn[t + 6u]);
        to += w * float3(gTurn[t + 3u], gTurn[t + 7u], gTurn[t + 11u]);
        root += w * float3(gPlaceRest[u * 3u], gPlaceRest[u * 3u + 1u], gPlaceRest[u * 3u + 2u]);
    }
    row0 = unitOr(row0, float3(1.0, 0.0, 0.0));
    row1 = unitOr(row1 - dot(row1, row0) * row0, float3(0.0, 1.0, 0.0));
    float3 row2 = cross(row0, row1);

    for (uint k = from; k < end; ++k) {
        uint r = (k - gPush.segCount) * 3u;
        float3 v = float3(gRest[r], gRest[r + 1u], gRest[r + 2u]) - root;
        float3 now = to + float3(dot(row0, v), dot(row1, v), dot(row2, v));
        gRow[gPush.base + k] = uint4(asuint(now), gRow[gPush.base + k].w);
    }
}

// The control points as they lie in gCvSegments kept in gRest, or put back from it.
[shader("compute")]
[numthreads(256, 1, 1)]
void csStrandRest(uint3 tid : SV_DispatchThreadID) {
    uint i = gPush.first + tid.x;
    if (i >= (gPush.count & 0x7FFFFFFFu)) return;
    uint at = gPush.base + gPush.segCount + i;
    if ((gPush.count >> 31u) != 0u) {
        gRow[at] = uint4(asuint(float3(gRest[i * 3u], gRest[i * 3u + 1u], gRest[i * 3u + 2u])), gRow[at].w);
    } else {
        float3 p = asfloat(gRow[at].xyz);
        gRest[i * 3u] = p.x;
        gRest[i * 3u + 1u] = p.y;
        gRest[i * 3u + 2u] = p.z;
    }
}

// curves.rs `tubes`, of the strands as they lie now: where each segment's six corners are. Nothing else of a vertex is
// written: its uv and colour are the strand's own, and a glowing coat is traced as strands, so nobody reads its normal.
[shader("compute")]
[numthreads(256, 1, 1)]
void csStrandTubes(uint3 tid : SV_DispatchThreadID) {
    uint i = gPush.first + tid.x;
    if (i >= gPush.segCount) return;
    uint4 seg = gRow[gPush.base + i];
    uint basis = seg.y & 3u;
    uint last = basis == BASIS_LINEAR ? 1u : 3u;
    float4 q[4];
    for (uint k = 0u; k < 4u; ++k) q[k] = asfloat(gRow[gPush.base + seg.x + min(k, last)]);
    // the segment's two ends (its first and last Bezier point)
    float4 a = q[0], b = q[last];
    if (basis == BASIS_BSPLINE) {
        a = (q[0] + 4.0 * q[1] + q[2]) / 6.0;
        b = (q[1] + 4.0 * q[2] + q[3]) / 6.0;
    } else if (basis == BASIS_CATMULL_ROM) {
        a = q[1];
        b = q[2];
    }
    float3 dir = unitOr(b.xyz - a.xyz, float3(0.0, 1.0, 0.0));
    float3 x = normalize(cross(dir, abs(dir.y) < 0.95 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
    float3 y = normalize(cross(dir, x));
    for (uint c = 0u; c < 3u; ++c) {
        float at = float(c) * 6.283185307179586 / 3.0;
        float3 out3 = x * cos(at) + y * sin(at);
        float3 p0 = a.xyz + out3 * a.w, p1 = b.xyz + out3 * b.w;
        uint o = (gPush.count + i * 6u + c * 2u) * 8u;
        gCorner[o] = p0.x;
        gCorner[o + 1u] = p0.y;
        gCorner[o + 2u] = p0.z;
        gCorner[o + 8u] = p1.x;
        gCorner[o + 9u] = p1.y;
        gCorner[o + 10u] = p1.z;
    }
}

// curves.rs segment_aabb: the Bezier hull grown by its largest radius, and by the rounding of this arithmetic.
[shader("compute")]
[numthreads(256, 1, 1)]
void csStrandBoxes(uint3 tid : SV_DispatchThreadID) {
    uint i = gPush.first + tid.x;
    if (i >= gPush.segCount) return;
    uint4 seg = gRow[gPush.base + i];
    uint basis = seg.y & 3u;
    uint last = basis == BASIS_LINEAR ? 1u : 3u;
    float4 q[4];
    for (uint k = 0u; k < 4u; ++k) q[k] = asfloat(gRow[gPush.base + seg.x + min(k, last)]);
    float4 a = q[0], b = q[1], c = q[2], d = q[3];
    if (basis == BASIS_BSPLINE) {
        q[0] = (a + 4.0 * b + c) / 6.0;
        q[1] = (4.0 * b + 2.0 * c) / 6.0;
        q[2] = (2.0 * b + 4.0 * c) / 6.0;
        q[3] = (b + 4.0 * c + d) / 6.0;
    } else if (basis == BASIS_CATMULL_ROM) {
        q[0] = b;
        q[1] = b + (c - a) / 6.0;
        q[2] = c - (d - b) / 6.0;
        q[3] = c;
    } else if (basis == BASIS_LINEAR) {
        q[1] = q[0];
        q[2] = b;
        q[3] = b;
    }
    float3 lo = min(min(q[0].xyz, q[1].xyz), min(q[2].xyz, q[3].xyz));
    float3 hi = max(max(q[0].xyz, q[1].xyz), max(q[2].xyz, q[3].xyz));
    float r = max(max(max(q[0].w, q[1].w), max(q[2].w, q[3].w)), 1e-7);
    float3 grow = r + 1e-6 * max(abs(lo), abs(hi));
    lo -= grow;
    hi += grow;
    uint o = i * 6u;
    gBoxes[o] = lo.x;
    gBoxes[o + 1u] = lo.y;
    gBoxes[o + 2u] = lo.z;
    gBoxes[o + 3u] = hi.x;
    gBoxes[o + 4u] = hi.y;
    gBoxes[o + 5u] = hi.z;
}
