// A mesh vertex as Luna's host code holds it and as the engine stores it, the packing between them, and the tangents of a
// triangle's corners. Its own header: the core packs a clay's surface with it too (clay_pool.h).
#pragma once

#include <pxr/pxr.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "rostrum_rt_ffi.h"

PXR_NAMESPACE_OPEN_SCOPE

// One mesh vertex at full precision, while it is worked on: a mesh is held as the engine's 32-byte RtGpuVertex
// (RtMeshData::vertices), and renderPass.cpp's displacement and the core's clay make theirs in these.
struct RtHostVertex {
    float pos[3] = {0.0f, 0.0f, 0.0f};
    float normal[3] = {0.0f, 1.0f, 0.0f};
    float tangent[4] = {1.0f, 0.0f, 0.0f, 1.0f};  // xyz unit tangent (MikkTSpace), w = bitangent sign +1 / -1
    float uv[2] = {0.0f, 0.0f};                   // primary UV (`st`)
    float uv1[2] = {0.0f, 0.0f};                  // secondary UV (`st1`), RtMeshData::uv1
    float color[4] = {1.0f, 1.0f, 1.0f, 1.0f};    // linear displayColor + displayOpacity (white when unauthored)
};

// --- packing, bit-exact twins of engine/src/types.rs (oct_encode_snorm16, tangent_encode, pack_vertex_color) ---

inline uint32_t RtSnorm16(float x)
{
    float c = std::min(1.0f, std::max(-1.0f, x));
    return uint32_t(uint16_t(int16_t(int32_t(std::lround(c * 32767.0f)))));
}

// Unit vector -> octahedral snorm16 x2 (x low 16 bits, y high 16 bits); zero / non-finite encodes +Z.
inline uint32_t RtOctEncodeSnorm16(float x, float y, float z)
{
    float l1 = std::fabs(x) + std::fabs(y) + std::fabs(z);
    if (!(l1 > 1e-20f) || !std::isfinite(l1)) return RtSnorm16(0.0f) | (RtSnorm16(0.0f) << 16);
    x /= l1;
    y /= l1;
    z /= l1;
    if (z < 0.0f) {
        float ox = x, oy = y;
        x = (1.0f - std::fabs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        y = (1.0f - std::fabs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
    }
    return RtSnorm16(x) | (RtSnorm16(y) << 16);
}

inline void RtOctDecodeSnorm16(uint32_t bits, float out[3])
{
    float x = std::max(-1.0f, float(int16_t(uint16_t(bits & 0xFFFFu))) / 32767.0f);
    float y = std::max(-1.0f, float(int16_t(uint16_t(bits >> 16))) / 32767.0f);
    float z = 1.0f - std::fabs(x) - std::fabs(y);
    float t = std::max(-z, 0.0f);
    x += x >= 0.0f ? -t : t;
    y += y >= 0.0f ? -t : t;
    float l = std::max(std::sqrt(x * x + y * y + z * z), 1e-20f);
    out[0] = x / l;
    out[1] = y / l;
    out[2] = z / l;
}

// Tangent xyz (octahedral) with the handedness in bit 0 (set = bitangent sign -1).
inline uint32_t RtTangentEncode(float const t[4])
{
    return (RtOctEncodeSnorm16(t[0], t[1], t[2]) & ~1u) | (t[3] < 0.0f ? 1u : 0u);
}

// Linear RGBA (clamped 0..1) -> RGB sRGB-encoded bytes + linear alpha byte, R in the low byte.
inline uint32_t RtPackVertexColor(float const c[4])
{
    auto enc = [](float v) -> uint32_t {
        v = std::min(1.0f, std::max(0.0f, v));
        float s = v <= 0.0031308f ? v * 12.92f : 1.055f * std::pow(v, 1.0f / 2.4f) - 0.055f;
        return uint32_t(s * 255.0f + 0.5f) & 0xFFu;
    };
    uint32_t a = uint32_t(std::min(1.0f, std::max(0.0f, c[3])) * 255.0f + 0.5f) & 0xFFu;
    return enc(c[0]) | (enc(c[1]) << 8) | (enc(c[2]) << 16) | (a << 24);
}

// Back from RtPackVertexColor (packed again, the same bytes).
inline void RtUnpackVertexColor(uint32_t bits, float out[4])
{
    for (int c = 0; c < 3; ++c) {
        float const s = float((bits >> (8 * c)) & 0xFFu) / 255.0f;
        out[c] = s <= 0.04045f ? s / 12.92f : std::pow((s + 0.055f) / 1.055f, 2.4f);
    }
    out[3] = float(bits >> 24) / 255.0f;
}

inline RtGpuVertex RtPackGpuVertex(RtHostVertex const &h)
{
    RtGpuVertex g{};
    g.pos[0] = h.pos[0];
    g.pos[1] = h.pos[1];
    g.pos[2] = h.pos[2];
    g.normalOct = RtOctEncodeSnorm16(h.normal[0], h.normal[1], h.normal[2]);
    g.uv0[0] = h.uv[0];
    g.uv0[1] = h.uv[1];
    g.tangentOctSign = RtTangentEncode(h.tangent);
    bool white = h.color[0] >= 1.0f && h.color[1] >= 1.0f && h.color[2] >= 1.0f && h.color[3] >= 1.0f;
    g.colorRgba8 = white ? RT_VERTEX_COLOR_NONE : RtPackVertexColor(h.color);
    return g;
}

// Back from the engine's vertex (its normal and tangent to snorm16, its colour to 8 bits).
inline RtHostVertex RtUnpackGpuVertex(RtGpuVertex const &g)
{
    RtHostVertex h;
    for (int c = 0; c < 3; ++c) h.pos[c] = g.pos[c];
    RtOctDecodeSnorm16(g.normalOct, h.normal);
    RtOctDecodeSnorm16(g.tangentOctSign & ~1u, h.tangent);
    h.tangent[3] = (g.tangentOctSign & 1u) != 0 ? -1.0f : 1.0f;
    h.uv[0] = g.uv0[0];
    h.uv[1] = g.uv0[1];
    if (g.colorRgba8 != RT_VERTEX_COLOR_NONE) RtUnpackVertexColor(g.colorRgba8, h.color);
    return h;
}

// A unit vector perpendicular to n (Frisvad / Duff et al. branchless ONB), for tangents with no UV direction.
inline GfVec3f AnyPerpendicular(GfVec3f const &n)
{
    float sign = n[2] >= 0.0f ? 1.0f : -1.0f;
    float a = -1.0f / (sign + n[2]);
    float b = n[0] * n[1] * a;
    return GfVec3f(1.0f + sign * n[0] * n[0] * a, sign * b, -sign * n[0]);
}

// One triangle's share of its corners' tangents (ComputeTangents): each corner's UV tangent in its normal's plane, times
// its weight, into `out`; returns the handedness of the triangle's UV mapping.
inline float TriangleTangents(GfVec3f const P[3], GfVec3f const N[3], GfVec2f const UV[3], GfVec3f out[3])
{
    GfVec3f e1 = P[1] - P[0], e2 = P[2] - P[0];
    GfVec2f d1 = UV[1] - UV[0], d2 = UV[2] - UV[0];
    GfVec3f ng = GfCross(e1, e2);
    float det = d1[0] * d2[1] - d2[0] * d1[1];
    bool uvOk = std::fabs(det) > 1e-20f && std::isfinite(det);
    GfVec3f T(0.0f), B(0.0f);
    if (uvOk) {
        float inv = 1.0f / det;
        T = (e1 * d2[1] - e2 * d1[1]) * inv;
        B = (e2 * d1[0] - e1 * d2[0]) * inv;
        uvOk = T.GetLength() > 1e-20f && std::isfinite(T[0] + T[1] + T[2]);
    }
    float const weightScale = uvOk ? 1.0f : 1e-6f;  // a UV-less triangle only counts where nothing else does
    if (!uvOk) {
        GfVec3f n = ng.GetLength() > 1e-30f ? ng.GetNormalized() : N[0];
        T = AnyPerpendicular(n);
        B = GfCross(n, T);
    }
    float const w = GfDot(GfCross(ng, T), B) < 0.0f ? -1.0f : 1.0f;
    T.Normalize();
    for (int c = 0; c < 3; ++c) {
        GfVec3f Tp = T - N[c] * GfDot(N[c], T);
        float l = Tp.GetLength();
        if (l > 1e-12f) Tp /= l;
        GfVec3f a = P[(c + 1) % 3] - P[c], b = P[(c + 2) % 3] - P[c];
        float la = a.GetLength(), lb = b.GetLength();
        float angle = (la > 1e-30f && lb > 1e-30f)
                          ? std::acos(std::min(1.0f, std::max(-1.0f, GfDot(a, b) / (la * lb))))
                          : 0.0f;
        out[c] = Tp * (angle * weightScale + 1e-12f);
    }
    return w;
}

// A vertex's tangent from the sum of its triangles' shares: into its normal's plane, normalised.
inline GfVec3f TangentFrom(GfVec3f const &N, GfVec3f T)
{
    T -= N * GfDot(N, T);
    float l = T.GetLength();
    return l > 1e-12f ? T / l : AnyPerpendicular(N);
}

// The same into a held vertex, its normal with it (its handedness stays).
inline void SetFrame(RtGpuVertex &v, GfVec3f const &N, GfVec3f const &sum)
{
    GfVec3f const T = TangentFrom(N, sum);
    v.normalOct = RtOctEncodeSnorm16(N[0], N[1], N[2]);
    v.tangentOctSign = (RtOctEncodeSnorm16(T[0], T[1], T[2]) & ~1u) | (v.tangentOctSign & 1u);
}

inline void SetTangent(RtHostVertex &v, GfVec3f T)
{
    T = TangentFrom(GfVec3f(v.normal[0], v.normal[1], v.normal[2]), T);
    v.tangent[0] = T[0];
    v.tangent[1] = T[1];
    v.tangent[2] = T[2];
}

PXR_NAMESPACE_CLOSE_SCOPE
