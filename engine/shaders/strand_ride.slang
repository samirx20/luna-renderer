// Hair on skin that moves, posed on the card (engine strand_ride.rs; its own descriptor sets).
//
// What the skin does comes in gTurn (a turn and a place for each skin point the roots stand between), from the host or
// from a kernel that works it out here; the strands at rest are kept in gRest (csStrandRest): their rows as they were sent.
// csStrandRide writes every control point into gCvSegments, in place, once, its radius left alone; csStrandBoxes makes the
// boxes the strands' BLAS is built from, posed or not; csStrandTubes lays the tubes a glowing coat's light is picked from.
// strand_ride.rs `strand_turn` / `posed` say the same on the processor, and core groom_ride.cpp `lay` before both: the turns
// of the three points blended, made square again, about the root's place.
//
// A strand turns as one, so its small points (strand_rows.rs) turn within the ball their numbers reach: the middle of each
// stretch is brought along, its 16-bit numbers are turned, and what they count in stays.

#define CV_ENABLE_KERNELS 0
#define CV_ENABLE_TRACE 0
#include "curves.slang"

struct RidePush {
    uint base;      // the mesh's first row in gCvSegments (curves.slang cvSheet)
    uint count;     // what the kernel goes through: strands or segments, or rows (csStrandRest)
    uint first;     // this dispatch's first of them (a groom past 65535 groups takes several)
    uint more;      // csStrandRest: 1 = put back; csStrandTubes: the tubes' first vertex
};
[[vk::push_constant]] ConstantBuffer<RidePush> gPush;

[[vk::binding(0, 0)]] RWStructuredBuffer<uint> gWord;        // gCvSegments, written a word at a time: two points share a row
[[vk::binding(1, 0)]] RWStructuredBuffer<uint> gRest;        // the rows a pose writes, at rest
[[vk::binding(2, 0)]] StructuredBuffer<uint> gStrand;        // STRAND_WORDS each: skin points x3, weights x3
[[vk::binding(3, 0)]] StructuredBuffer<float> gPlaceRest;    // each skin point at rest, xyz
[[vk::binding(4, 0)]] StructuredBuffer<float> gTurn;         // each skin point now: a row of its turn and a coordinate of its place, x3
[[vk::binding(5, 0)]] RWStructuredBuffer<float> gBoxes;      // VkAabbPositionsKHR each
[[vk::binding(6, 0)]] RWStructuredBuffer<float> gCorner;     // gVertices, 8 words a vertex: its place is the first three
[[vk::binding(7, 0)]] StructuredBuffer<uint4> gRow;          // gCvSegments, read

static const uint STRAND_WORDS = 6u;
float3 unitOr(float3 v, float3 other) {
    float l = length(v);
    return l > 1e-20 ? v / l : other;
}

// How a strand moves: its turn's rows, about `root`, to `to`.
struct StrandTurn {
    float3 row0, row1, row2;
    float3 root, to;
    float3 turned(float3 v) { return float3(dot(row0, v), dot(row1, v), dot(row2, v)); }
};

StrandTurn strandTurn(uint strand) {
    uint rec = strand * STRAND_WORDS;
    StrandTurn m;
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
    m.row0 = unitOr(row0, float3(1.0, 0.0, 0.0));
    m.row1 = unitOr(row1 - dot(row1, m.row0) * m.row0, float3(0.0, 1.0, 0.0));
    m.row2 = cross(m.row0, m.row1);
    m.root = root;
    m.to = to;
    return m;
}

// The place that begins row `r` of the mesh, brought along (gRest starts at its first point's row, `rest`).
void layPlace(StrandTurn m, uint r, uint rest) {
    uint a = (r - rest) * 4u, o = (gPush.base + r) * 4u;
    float3 v = m.to + m.turned(asfloat(uint3(gRest[a], gRest[a + 1u], gRest[a + 2u])) - m.root);
    gWord[o] = asuint(v.x);
    gWord[o + 1u] = asuint(v.y);
    gWord[o + 2u] = asuint(v.z);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void csStrandRide(uint3 tid : SV_DispatchThreadID) {
    uint i = gPush.first + tid.x;
    if (i >= gPush.count) return;
    CvSheet h = cvSheet(gRow, gPush.base);
    if ((h.kind & CV_EVEN) == 0u) {
        // a segment: its control points but those the segment before it has too
        uint4 seg = gRow[gPush.base + CV_HEAD + i];
        uint from = seg.x, end = seg.x + cvLast(seg.y & 3u) + 1u;
        if (i > 0u) {
            uint4 b = gRow[gPush.base + CV_HEAD + i - 1u];
            if (b.y == seg.y) from = max(from, b.x + (end - seg.x));
        }
        StrandTurn m = strandTurn(seg.y >> 2u);
        for (uint r = from; r < end; ++r) layPlace(m, r, h.points);
        return;
    }
    // a strand
    StrandTurn m = strandTurn(i);
    uint own = i * h.pointsStrand;
    if ((h.kind & CV_SMALL) == 0u) {
        for (uint j = 0u; j < h.pointsStrand; ++j) layPlace(m, h.points + own + j, h.points);
        return;
    }
    for (uint p = 0u; p < h.perStrand; ++p) layPlace(m, h.stretches + i * h.perStrand + p, h.points);
    uint at = (gPush.base + h.points) * 4u;
    for (uint j = 0u; j < h.pointsStrand; ++j) {
        uint a = (own + j) * 2u;
        uint2 q = uint2(gRest[a], gRest[a + 1u]);
        int3 v = clamp(int3(round(m.turned(float3(cvSmallPoint(q))))), int3(-32767), int3(32767));
        gWord[at + a] = (uint(v.x) & 0xFFFFu) | (uint(v.y) << 16u);
        gWord[at + a + 1u] = (uint(v.z) & 0xFFFFu) | (q.y & 0xFFFF0000u);
    }
}

// The rows a pose writes as they lie in gCvSegments kept in gRest, or put back from it.
[shader("compute")]
[numthreads(256, 1, 1)]
void csStrandRest(uint3 tid : SV_DispatchThreadID) {
    uint i = gPush.first + tid.x;
    if (i >= gPush.count) return;
    uint at = (gPush.base + cvSheet(gRow, gPush.base).points + i) * 4u;
    for (uint k = 0u; k < 4u; ++k) {
        if (gPush.more != 0u) gWord[at + k] = gRest[i * 4u + k];
        else gRest[i * 4u + k] = gWord[at + k];
    }
}

// curves.rs `tubes`, of the strands as they lie now: where each segment's six corners are. Nothing else of a vertex is
// written: its uv and colour are the strand's own, and a glowing coat is traced as strands, so nobody reads its normal.
[shader("compute")]
[numthreads(256, 1, 1)]
void csStrandTubes(uint3 tid : SV_DispatchThreadID) {
    uint i = gPush.first + tid.x;
    if (i >= gPush.count) return;
    GpuCurveSegment s = cvLoad(gRow, gPush.base, i);
    // the segment's two ends (its first and last Bezier point)
    float4 a = s.p[0], c1 = s.p[1], c2 = s.p[2], b = s.p[3];
    cvToBezier(cvSegBasis(s), a, c1, c2, b);
    float3 dir = unitOr(b.xyz - a.xyz, float3(0.0, 1.0, 0.0));
    float3 x = normalize(cross(dir, abs(dir.y) < 0.95 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0)));
    float3 y = normalize(cross(dir, x));
    for (uint c = 0u; c < 3u; ++c) {
        float at = float(c) * 6.283185307179586 / 3.0;
        float3 out3 = x * cos(at) + y * sin(at);
        float3 p0 = a.xyz + out3 * a.w, p1 = b.xyz + out3 * b.w;
        uint o = (gPush.more + i * 6u + c * 2u) * 8u;
        gCorner[o] = p0.x;
        gCorner[o + 1u] = p0.y;
        gCorner[o + 2u] = p0.z;
        gCorner[o + 8u] = p1.x;
        gCorner[o + 9u] = p1.y;
        gCorner[o + 10u] = p1.z;
    }
}

// A BLAS box: its segments' (curves.slang cvBoxOf, curveSegmentBounds; curves.rs segment_aabb), grown by the rounding of this arithmetic.
[shader("compute")]
[numthreads(256, 1, 1)]
void csStrandBoxes(uint3 tid : SV_DispatchThreadID) {
    uint i = gPush.first + tid.x;
    if (i >= gPush.count) return;
    float3 lo, hi;
    CvBox box = cvBoxOf(gRow, gPush.base, i);
    curveSegmentBounds(cvBoxSegment(gRow, gPush.base, box, 0u), lo, hi);
    for (uint k = 1u; k < box.count; ++k) {
        float3 a, b;
        curveSegmentBounds(cvBoxSegment(gRow, gPush.base, box, k), a, b);
        lo = min(lo, a);
        hi = max(hi, b);
    }
    float3 grow = 1e-7 + 1e-6 * max(abs(lo), abs(hi));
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
