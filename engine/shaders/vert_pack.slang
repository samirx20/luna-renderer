// How a drawn vertex is packed (types.rs GpuVertex), for the kernels that write them where they lie: rig_pack.slang,
// grab.slang, moved.slang, shutter.slang. The tangent is hydra/mesh.cpp's own (TriangleTangents, SetTangent), gathered over a vertex's triangles.
#pragma once

static const uint VERT_WORDS = 8u;   // types.rs GpuVertex: pos x3, normalOct, uv x2, tangentOctSign, colour

uint snorm16(float x) {
    // (away from zero at a half, as lround: RtSnorm16)
    float v = clamp(x, -1.0, 1.0) * 32767.0;
    return uint(int(v < 0.0 ? ceil(v - 0.5) : floor(v + 0.5))) & 0xFFFFu;
}

// scene.h RtOctEncodeSnorm16
uint octEncode(float3 n) {
    float l1 = abs(n.x) + abs(n.y) + abs(n.z);
    if (!(l1 > 1e-20) || isinf(l1) || isnan(l1)) return 0u;
    float x = n.x / l1, y = n.y / l1;
    if (n.z < 0.0) {
        float ox = x, oy = y;
        x = (1.0 - abs(oy)) * (ox >= 0.0 ? 1.0 : -1.0);
        y = (1.0 - abs(ox)) * (oy >= 0.0 ? 1.0 : -1.0);
    }
    return snorm16(x) | (snorm16(y) << 16);
}

// octEncode's way back
float3 octDecode(uint bits) {
    float x = max(-1.0, float(int(bits << 16) >> 16) / 32767.0), y = max(-1.0, float(int(bits) >> 16) / 32767.0);
    float z = 1.0 - abs(x) - abs(y), t = max(-z, 0.0);
    return normalize(float3(x + (x >= 0.0 ? -t : t), y + (y >= 0.0 ? -t : t), z));
}

float3 anyPerpendicular(float3 n) {
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float b = n.x * n.y * a;
    return float3(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
}

// What one triangle gives the tangent of the vertex it is seen from: its UV tangent in the normal's plane, times its angle
// there. e1 / e2: to its next and last corner; d1 / d2: their UVs' steps.
float3 tangentShare(float3 N, float3 e1, float3 e2, float2 d1, float2 d2) {
    float det = d1.x * d2.y - d2.x * d1.y;
    float3 T = float3(0.0, 0.0, 0.0);
    bool ok = abs(det) > 1e-20 && !isinf(det) && !isnan(det);
    if (ok) {
        T = (e1 * d2.y - e2 * d1.y) / det;
        float s = T.x + T.y + T.z;
        ok = length(T) > 1e-20 && !isinf(s) && !isnan(s);
    }
    if (!ok) {
        float3 ng = cross(e1, e2);
        float gl = length(ng);
        T = anyPerpendicular(gl > 1e-30 ? ng / gl : N);
    }
    T = normalize(T);
    float3 Tp = T - N * dot(N, T);
    float l = length(Tp);
    if (l > 1e-12) Tp /= l;
    float la = length(e1), lb = length(e2);
    float angle = la > 1e-30 && lb > 1e-30 ? acos(clamp(dot(e1, e2) / (la * lb), -1.0, 1.0)) : 0.0;
    return Tp * (angle * (ok ? 1.0 : 1e-6) + 1e-12);
}

// The shares' sum as the vertex keeps it; its handedness (bit 0 of what it held) stays.
uint tangentWord(float3 N, float3 sum, uint held) {
    sum -= N * dot(N, sum);
    float tl = length(sum);
    float3 T = tl > 1e-12 ? sum / tl : anyPerpendicular(N);
    return (octEncode(T) & ~1u) | (held & 1u);
}
