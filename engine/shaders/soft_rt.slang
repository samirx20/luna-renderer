// Luna's soft ray tracing (LUNA-NEXT rank 9): the RayQuery the kernels use, walked in a compute shader over a CWBVH
// (8-wide compressed BVH) for GPUs without hardware ray tracing. Built only with LUNA_SOFT_RT (build.rs `soft_*.spv`,
// compiled without the spvRayQueryKHR capability); common.slang includes it in place of its acceleration structure.
//
// The scene is one buffer of uint4 words, laid out by cwbvh.rs (its build_scene; Rust tests check the builder and a CPU
// copy of this walk against brute force):
//   [0]                        header: TLAS root word (NONE: an empty scene), instance count
//   TLAS nodes (5 words each)  p.xyz + (e bytes, imask), (child base, item base, meta[0..4], meta[4..8]), qlo / qhi
//   instance records (7)       (BLAS root, InstanceIndex, InstanceID | mask << 24, flags), world-to-object rows x3,
//                              object-to-world rows x3
//   BLAS blocks                nodes, then triangles (3 words: v0, v1, v2, primitive index)
// A node's meta byte per slot: inner child 0x20 | (24 + slot), leaf (unary item count << 5) | item offset, 0 empty.
// Slots are in octant order: a ray of direction octant `oct` visits slot s at bit (s ^ oct), so the lowest bit first is
// the nearest child first. Everything here mirrors cwbvh.rs `trace` (keep the two the same).
//
// Use: as the hardware RayQuery (common.slang `#define RayQuery SoftRayQuery`):
//     RayQuery<RAY_FLAG_NONE> q; q.TraceRayInline(gScene, flags, mask, ray);
//     while (q.Proceed()) { ... q.CommitNonOpaqueTriangleHit(); }
//     if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) ...
// Triangles only: CANDIDATE_PROCEDURAL_PRIMITIVE never comes (Luna's curves are triangles on this path).

#pragma once

[[vk::binding(0, 0)]] StructuredBuffer<uint4> gScene;

// the hardware query's words, as plain numbers here (the kernels only compare them)
#define COMMITTED_NOTHING 0u
#define COMMITTED_TRIANGLE_HIT 1u
#define COMMITTED_PROCEDURAL_PRIMITIVE_HIT 2u
#define CANDIDATE_NON_OPAQUE_TRIANGLE 0u
#define CANDIDATE_PROCEDURAL_PRIMITIVE 1u
// (curves.slang's inline trace names the structure's type; compiled out on this path, it still parses)
#define RaytracingAccelerationStructure StructuredBuffer<uint4>

static const uint SOFT_NONE = 0xFFFFFFFFu;
static const uint SOFT_NODE_U4 = 5u;
static const uint SOFT_TRI_U4 = 3u;
static const uint SOFT_INST_U4 = 7u;
static const uint SOFT_INST_GEOMETRY_OPAQUE = 0x100u;
static const uint SOFT_INST_FORCE_OPAQUE = 0x4u;
static const uint SOFT_INST_FORCE_NO_OPAQUE = 0x8u;
static const uint SOFT_KIND_NODE = 0u;
static const uint SOFT_KIND_TRI = 1u;
static const uint SOFT_KIND_INST = 2u;
static const uint SOFT_KIND_RETURN = 3u;
// one node group per level and two entries per BLAS entered (cwbvh.rs STACK_SIZE; max_depth stays inside it)
static const uint SOFT_STACK_SIZE = 32u;
// the slab test's slack: a quantized box never loses a ray that grazes its edge (cwbvh.rs SLAB_SLACK)
static const float SOFT_SLAB_SLACK = 1.0000004f;

float softSafeInv(float d)
{
    float a = abs(d) < 1e-20f ? (d < 0.0f ? -1e-20f : 1e-20f) : d;
    return 1.0f / a;
}

uint softOctant(float3 d)
{
    return (d.x < 0.0f ? 1u : 0u) | (d.y < 0.0f ? 2u : 0u) | (d.z < 0.0f ? 4u : 0u);
}

// Möller–Trumbore: (t, u, v) with u / v the barycentrics of v1 / v2 (the hardware's); t < 0 when missed
float3 softTriHit(float3 o, float3 d, float3 v0, float3 v1, float3 v2, out bool hit)
{
    hit = false;
    float3 e1 = v1 - v0;
    float3 e2 = v2 - v0;
    float3 p = cross(d, e2);
    float det = dot(e1, p);
    if (det == 0.0f || isinf(det) || isnan(det))
        return float3(0.0f, 0.0f, 0.0f);
    float inv = 1.0f / det;
    float3 s = o - v0;
    float u = dot(s, p) * inv;
    if (!(u >= 0.0f && u <= 1.0f))
        return float3(0.0f, 0.0f, 0.0f);
    float3 q = cross(s, e1);
    float v = dot(d, q) * inv;
    if (!(v >= 0.0f && u + v <= 1.0f))
        return float3(0.0f, 0.0f, 0.0f);
    hit = true;
    return float3(dot(e2, q) * inv, u, v);
}

float3 softF3(uint4 w) { return float3(asfloat(w.x), asfloat(w.y), asfloat(w.z)); }
float4 softF4(uint4 w) { return float4(asfloat(w.x), asfloat(w.y), asfloat(w.z), asfloat(w.w)); }

struct SoftRayQuery<let QF : uint>
{
    // the ray
    uint flags;
    uint mask;
    float3 wo;          // world origin / direction
    float3 wd;
    float tmin;
    float tmax;         // shrinks with each commit
    // the level walked now (world, or the instance's object space)
    float3 lo;
    float3 ld;
    float3 linv;
    uint loct;
    uint inst;          // the instance record's word while inside a BLAS, else SOFT_NONE
    // the walk
    uint2 group;        // (base, bits | kind << 24)
    uint2 stack[SOFT_STACK_SIZE];
    uint sp;
    bool done;
    // the candidate a Proceed() stopped at
    float candT;
    float2 candBary;
    uint candPrim;
    uint candInst;      // its instance record's word
    // the committed hit
    uint status;
    float comT;
    float2 comBary;
    uint comPrim;
    uint comInst;

    [mutating]
    void setLevel(float3 o, float3 d)
    {
        lo = o;
        ld = d;
        linv = float3(softSafeInv(d.x), softSafeInv(d.y), softSafeInv(d.z));
        loct = softOctant(d);
    }

    [mutating]
    void push(uint2 e)
    {
        // a deeper tree than the stack holds (cwbvh.rs max_depth guards the scenes Luna builds): the deepest entry
        // is dropped, never a write past the end
        if (sp < SOFT_STACK_SIZE)
        {
            stack[sp] = e;
            sp++;
        }
    }

    // node `n`: its hit inner children as one group (pushed), its hit leaves' items as the returned mask
    [mutating]
    uint2 visit(uint n)
    {
        uint4 w0 = gScene[n];
        uint4 w1 = gScene[n + 1u];
        uint4 q0 = gScene[n + 2u];
        uint4 q1 = gScene[n + 3u];
        uint4 q2 = gScene[n + 4u];
        float3 p = softF3(w0);
        float3 s = float3(asfloat((w0.w & 0xFFu) << 23), asfloat(((w0.w >> 8) & 0xFFu) << 23), asfloat(((w0.w >> 16) & 0xFFu) << 23));
        uint imask = w0.w >> 24;
        // qlo x, y, z then qhi x, y, z: two words (8 bytes) each across q0 q1 q2
        uint qw[12] = { q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w, q2.x, q2.y, q2.z, q2.w };
        uint inner = 0u;
        uint items = 0u;
        for (uint slot = 0u; slot < 8u; slot++)
        {
            uint m = ((slot < 4u ? w1.z : w1.w) >> (8u * (slot & 3u))) & 0xFFu;
            if (m == 0u)
                continue;
            float tn = tmin;
            float tf = tmax;
            [unroll]
            for (uint a = 0u; a < 3u; a++)
            {
                uint wlo = a * 2u + (slot >> 2);
                uint whi = (3u + a) * 2u + (slot >> 2);
                float blo = float((qw[wlo] >> (8u * (slot & 3u))) & 0xFFu);
                float bhi = float((qw[whi] >> (8u * (slot & 3u))) & 0xFFu);
                float lo_a = p[a] + blo * s[a];
                float hi_a = p[a] + bhi * s[a];
                float t0 = (lo_a - lo[a]) * linv[a];
                float t1 = (hi_a - lo[a]) * linv[a];
                tn = max(tn, min(t0, t1));
                tf = min(tf, max(t0, t1));
            }
            if (!(tn <= tf * SOFT_SLAB_SLACK))
                continue;
            if ((imask & (1u << slot)) != 0u)
                inner |= 1u << (slot ^ loct);
            else
                items |= ((1u << countbits(m >> 5)) - 1u) << (m & 0x1Fu);
        }
        if (inner != 0u)
            push(uint2(n, inner | (SOFT_KIND_NODE << 24)));
        return uint2(w1.y, items);
    }

    [mutating]
    void TraceRayInline(StructuredBuffer<uint4> scene, uint rayFlags, uint instanceMask, RayDesc ray)
    {
        flags = rayFlags | QF;
        mask = instanceMask & 0xFFu;
        wo = ray.Origin;
        wd = ray.Direction;
        tmin = ray.TMin;
        tmax = ray.TMax;
        setLevel(wo, wd);
        inst = SOFT_NONE;
        sp = 0u;
        status = COMMITTED_NOTHING;
        comT = ray.TMax;
        comBary = float2(0.0f, 0.0f);
        comPrim = 0u;
        comInst = SOFT_NONE;
        candT = 0.0f;
        candBary = float2(0.0f, 0.0f);
        candPrim = 0u;
        candInst = SOFT_NONE;
        uint root = gScene[0].x;
        done = root == SOFT_NONE;
        group = uint2(0u, SOFT_KIND_INST << 24);
        if (!done)
        {
            uint2 g = visit(root);
            group = uint2(g.x, g.y | (SOFT_KIND_INST << 24));
        }
    }

    // Walks on to the next non-opaque triangle (true: the caller decides, as an any-hit would) or the end (false).
    // Opaque triangles commit on the way.
    [mutating]
    bool Proceed()
    {
        while (!done)
        {
            uint kind = group.y >> 24;
            uint bits = group.y & 0x00FFFFFFu;
            if (bits != 0u && kind == SOFT_KIND_TRI)
            {
                uint b = firstbitlow(bits);
                group.y &= ~(1u << b);
                uint at = group.x + SOFT_TRI_U4 * b;
                uint4 a = gScene[at];
                uint4 bb = gScene[at + 1u];
                uint4 c = gScene[at + 2u];
                float3 v0 = float3(asfloat(a.x), asfloat(a.y), asfloat(a.z));
                float3 v1 = float3(asfloat(a.w), asfloat(bb.x), asfloat(bb.y));
                float3 v2 = float3(asfloat(bb.z), asfloat(bb.w), asfloat(c.x));
                bool hit;
                float3 tuv = softTriHit(lo, ld, v0, v1, v2, hit);
                if (!hit || !(tuv.x >= tmin && tuv.x < tmax))
                    continue;
                uint iflags = gScene[inst].w;
                bool opaque;
                if ((flags & RAY_FLAG_FORCE_OPAQUE) != 0u)
                    opaque = true;
                else if ((flags & RAY_FLAG_FORCE_NON_OPAQUE) != 0u)
                    opaque = false;
                else if ((iflags & SOFT_INST_FORCE_OPAQUE) != 0u)
                    opaque = true;
                else if ((iflags & SOFT_INST_FORCE_NO_OPAQUE) != 0u)
                    opaque = false;
                else
                    opaque = (iflags & SOFT_INST_GEOMETRY_OPAQUE) != 0u;
                if ((opaque && (flags & RAY_FLAG_CULL_OPAQUE) != 0u) || (!opaque && (flags & RAY_FLAG_CULL_NON_OPAQUE) != 0u))
                    continue;
                candT = tuv.x;
                candBary = tuv.yz;
                candPrim = c.y;
                candInst = inst;
                if (!opaque)
                    return true;
                commitCandidate();
                if ((flags & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0u)
                    done = true;
                continue;
            }
            if (bits != 0u && kind == SOFT_KIND_INST)
            {
                uint b = firstbitlow(bits);
                group.y &= ~(1u << b);
                uint at = group.x + SOFT_INST_U4 * b;
                uint4 rec = gScene[at];
                if (((rec.z >> 24) & mask) == 0u)
                    continue;
                if ((group.y & 0x00FFFFFFu) != 0u)
                    push(group);
                push(uint2(0u, SOFT_KIND_RETURN << 24));
                float4 r0 = softF4(gScene[at + 1u]);
                float4 r1 = softF4(gScene[at + 2u]);
                float4 r2 = softF4(gScene[at + 3u]);
                float3 oo = float3(dot(r0.xyz, wo) + r0.w, dot(r1.xyz, wo) + r1.w, dot(r2.xyz, wo) + r2.w);
                float3 od = float3(dot(r0.xyz, wd), dot(r1.xyz, wd), dot(r2.xyz, wd));
                setLevel(oo, od);
                inst = at;
                uint2 g = visit(rec.x);
                group = uint2(g.x, g.y | (SOFT_KIND_TRI << 24));
                continue;
            }
            if (bits != 0u && kind == SOFT_KIND_NODE)
            {
                uint pos = firstbitlow(bits);
                group.y &= ~(1u << pos);
                uint n = group.x;
                if ((group.y & 0x00FFFFFFu) != 0u)
                    push(group);
                uint slot = pos ^ loct;
                uint imask = gScene[n].w >> 24;
                uint rank = countbits(imask & ((1u << slot) - 1u));
                uint child = gScene[n + 1u].x + SOFT_NODE_U4 * rank;
                bool inTlas = inst == SOFT_NONE;
                uint2 g = visit(child);
                group = uint2(g.x, g.y | ((inTlas ? SOFT_KIND_INST : SOFT_KIND_TRI) << 24));
                continue;
            }
            if (sp == 0u)
            {
                done = true;
                break;
            }
            sp--;
            uint2 top = stack[sp];
            if ((top.y >> 24) == SOFT_KIND_RETURN)
            {
                setLevel(wo, wd);
                inst = SOFT_NONE;
                group = uint2(0u, SOFT_KIND_INST << 24);
            }
            else
            {
                group = top;
            }
        }
        return false;
    }

    [mutating]
    void commitCandidate()
    {
        status = COMMITTED_TRIANGLE_HIT;
        comT = candT;
        comBary = candBary;
        comPrim = candPrim;
        comInst = candInst;
        tmax = candT;
    }

    [mutating]
    void CommitNonOpaqueTriangleHit()
    {
        commitCandidate();
        if ((flags & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0u)
            done = true;
    }

    // (no procedural primitives on this path: CandidateType never says so; kept for the kernels that name it)
    [mutating]
    void CommitProceduralPrimitiveHit(float t)
    {
        status = COMMITTED_PROCEDURAL_PRIMITIVE_HIT;
        comT = t;
        comBary = float2(0.0f, 0.0f);
        comPrim = candPrim;
        comInst = candInst;
        tmax = t;
    }

    [mutating]
    void Abort() { done = true; }

    uint CandidateType() { return CANDIDATE_NON_OPAQUE_TRIANGLE; }
    float CandidateTriangleRayT() { return candT; }
    uint CandidateInstanceID() { return gScene[candInst].z & 0x00FFFFFFu; }
    uint CandidatePrimitiveIndex() { return candPrim; }
    uint CandidateInstanceContributionToHitGroupIndex() { return 0u; }   // (a clay is one tree here: clay_tree.rs is the hardware's)
    uint CandidateGeometryIndex() { return 0u; }
    float2 CandidateTriangleBarycentrics() { return candBary; }
    float3 CandidateObjectRayOrigin() { return lo; }
    float3 CandidateObjectRayDirection() { return ld; }
    float RayTMin() { return tmin; }   // the ray's own tmin (common.slang CV_PROCEDURAL reads it; procedural never comes here)
    float3x4 CandidateWorldToObject3x4() { return float3x4(softF4(gScene[candInst + 1u]), softF4(gScene[candInst + 2u]), softF4(gScene[candInst + 3u])); }
    float3x4 CandidateObjectToWorld3x4() { return float3x4(softF4(gScene[candInst + 4u]), softF4(gScene[candInst + 5u]), softF4(gScene[candInst + 6u])); }

    uint CommittedStatus() { return status; }
    float CommittedRayT() { return comT; }
    uint CommittedInstanceID() { return comInst == SOFT_NONE ? 0u : gScene[comInst].z & 0x00FFFFFFu; }
    uint CommittedPrimitiveIndex() { return comPrim; }
    uint CommittedInstanceContributionToHitGroupIndex() { return 0u; }
    uint CommittedGeometryIndex() { return 0u; }
    float2 CommittedTriangleBarycentrics() { return comBary; }
    float3x4 CommittedWorldToObject3x4() { return comInst == SOFT_NONE ? float3x4(0.0f) : float3x4(softF4(gScene[comInst + 1u]), softF4(gScene[comInst + 2u]), softF4(gScene[comInst + 3u])); }
    float3x4 CommittedObjectToWorld3x4() { return comInst == SOFT_NONE ? float3x4(0.0f) : float3x4(softF4(gScene[comInst + 4u]), softF4(gScene[comInst + 5u]), softF4(gScene[comInst + 6u])); }
};

#define RayQuery SoftRayQuery
