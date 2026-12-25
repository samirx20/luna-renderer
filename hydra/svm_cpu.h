// A material's program (svm.slang svmRunGraph) worked out on the processor, a point at a time: what moves a displaced
// mesh's points, so a displacement is the whole graph wired to it and lies where the same graph's colours lie. The steps
// are svm.slang's and svm_more.slang's, term for term, without the ray cone (no footprint: every octave).
//
// What only a ray has isn't here: a camera's or a path's values, Wireframe and Raycast read 0,
// Ambient Occlusion 1, Bevel and Normal Map the surface's own normal.
#pragma once

#include "radial_tile.h"
#include "rostrum_rt_ffi.h"
#include "svm_ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <functional>
#include <vector>

namespace rostrum_heights {

constexpr float kPi = 3.14159265358979f;
constexpr float kTwoPi = 6.28318530717959f;

struct V3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};
struct V4 {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
    V3 xyz() const { return {x, y, z}; }
};
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, V3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline V3 operator*(V3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline V3 operator-(V3 a) { return {-a.x, -a.y, -a.z}; }
inline V3 Same(float v) { return {v, v, v}; }
inline V4 Four(V3 v, float w = 1.0f) { return {v.x, v.y, v.z, w}; }
inline V4 Grey(float v) { return {v, v, v, 1.0f}; }
inline float Dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline float Length(V3 a) { return std::sqrt(Dot(a, a)); }
inline V3 Cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
template <class F> V3 Each(V3 a, F f) { return {f(a.x), f(a.y), f(a.z)}; }
template <class F> V3 Each(V3 a, V3 b, F f) { return {f(a.x, b.x), f(a.y, b.y), f(a.z, b.z)}; }
inline float Lerp(float a, float b, float t) { return a + (b - a) * t; }
inline V3 Lerp(V3 a, V3 b, V3 t) { return {Lerp(a.x, b.x, t.x), Lerp(a.y, b.y, t.y), Lerp(a.z, b.z, t.z)}; }
inline float Saturate(float v) { return v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f; }
inline float Frac(float v) { return v - std::floor(v); }
inline float Clamp(float v, float lo, float hi) { return std::min(std::max(v, lo), hi); }
inline float Sign(float v) { return v > 0.0f ? 1.0f : v < 0.0f ? -1.0f : 0.0f; }
inline float SafeDiv(float a, float b) { return b != 0.0f ? a / b : 0.0f; }
inline float Truncate(float a) { return a >= 0.0f ? std::floor(a) : std::ceil(a); }
inline V3 SafeNormalize(V3 a)
{
    float const l = Length(a);
    return l > 0.0f ? a * (1.0f / l) : a;
}
inline int Whole(float v) { return int(Clamp(v, -2.0e9f, 2.0e9f)); }
inline uint32_t Bits(float v)
{
    uint32_t b = 0;
    std::memcpy(&b, &v, 4);
    return b;
}

// ---- hashes and noise ----
inline V3 Hash33(V3 p)
{
    V3 const q{Dot(p, {127.1f, 311.7f, 74.7f}), Dot(p, {269.5f, 183.3f, 246.1f}), Dot(p, {113.5f, 271.9f, 124.6f})};
    return Each(q, [](float v) { return Frac(std::sin(v) * 43758.5453123f); });
}
inline float Hash31(V3 p)
{
    p = {Frac(p.x * 0.1031f), Frac(p.y * 0.1030f), Frac(p.z * 0.0973f)};
    p = p + Same(Dot(p, {p.y + 33.33f, p.x + 33.33f, p.z + 33.33f}));
    return Frac((p.x + p.y) * p.z);
}
inline uint32_t Rot(uint32_t x, uint32_t k) { return (x << k) | (x >> (32u - k)); }
inline uint32_t Lookup3Final(uint32_t a, uint32_t b, uint32_t c)
{
    c ^= b; c -= Rot(b, 14u);
    a ^= c; a -= Rot(c, 11u);
    b ^= a; b -= Rot(a, 25u);
    c ^= b; c -= Rot(b, 16u);
    a ^= c; a -= Rot(c, 4u);
    b ^= a; b -= Rot(a, 14u);
    c ^= b; c -= Rot(b, 24u);
    return c;
}
inline uint32_t Hash2(uint32_t x, uint32_t y)
{
    uint32_t const s = 0xdeadbeefu + (2u << 2u) + 13u;
    return Lookup3Final(s + x, s + y, s);
}
inline uint32_t Hash3(uint32_t x, uint32_t y, uint32_t z)
{
    uint32_t const s = 0xdeadbeefu + (3u << 2u) + 13u;
    return Lookup3Final(s + x, s + y, s + z);
}
inline float Fade(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
inline float Grad(uint32_t hash, float x, float y, float z)
{
    uint32_t const h = hash & 15u;
    float const u = h < 8u ? x : y, vt = (h == 12u || h == 14u) ? x : z, v = h < 4u ? y : vt;
    return ((h & 1u) ? -u : u) + ((h & 2u) ? -v : v);
}
inline float Perlin(V3 p)
{
    float const fx = std::floor(p.x), fy = std::floor(p.y), fz = std::floor(p.z);
    float const x = p.x - fx, y = p.y - fy, z = p.z - fz;
    uint32_t const X = uint32_t(int32_t(fx)), Y = uint32_t(int32_t(fy)), Z = uint32_t(int32_t(fz));
    float const u = Fade(x), v = Fade(y), w = Fade(z);
    float c[8];
    for (uint32_t k = 0; k < 8u; ++k) {
        uint32_t const i = k & 1u, j = (k >> 1) & 1u, l = k >> 2;
        c[k] = Grad(Hash3(X + i, Y + j, Z + l), x - float(i), y - float(j), z - float(l));
    }
    return Lerp(Lerp(Lerp(c[0], c[1], u), Lerp(c[2], c[3], u), v), Lerp(Lerp(c[4], c[5], u), Lerp(c[6], c[7], u), v), w);
}
inline float SNoise(V3 p)
{
    p = Each(p, [](float v) {
        float const fix = std::fabs(v) >= 1000000.0f ? 0.5f : 0.0f;
        return v - 100000.0f * std::trunc(v / 100000.0f) + fix;
    });
    return 0.9820f * Perlin(p);
}
inline V3 Offset(float seed)
{
    uint32_t const s = Bits(seed);
    constexpr float k = 1.0f / 4294967296.0f;
    return {100.0f + float(Hash2(s, Bits(0.0f))) * k * 100.0f, 100.0f + float(Hash2(s, Bits(1.0f))) * k * 100.0f,
            100.0f + float(Hash2(s, Bits(2.0f))) * k * 100.0f};
}
inline float Fbm(V3 p, float detail, float roughness, float lacunarity, bool normalize)
{
    float const det = Clamp(detail, 0.0f, 15.0f), rough = std::max(roughness, 0.0f);
    float scale = 1.0f, amp = 1.0f, most = 0.0f, sum = 0.0f;
    int const n = int(std::floor(det));
    for (int i = 0; i <= n; ++i) {
        sum += SNoise(p * scale) * amp;
        most += amp;
        amp *= rough;
        scale *= lacunarity;
    }
    float const rest = det - std::floor(det);
    if (rest > 1e-5f) {
        float const next = sum + SNoise(p * scale) * amp;
        return normalize ? Lerp(0.5f * sum / std::max(most, 1e-6f) + 0.5f, 0.5f * next / std::max(most + amp, 1e-6f) + 0.5f, rest)
                         : Lerp(sum, next, rest);
    }
    return normalize ? 0.5f * sum / std::max(most, 1e-6f) + 0.5f : sum;
}
inline V3 Wobble(V3 p, float by) { return p + V3{SNoise(p + Offset(0.0f)), SNoise(p + Offset(1.0f)), SNoise(p + Offset(2.0f))} * by; }

// ---- Voronoi ----
inline V3 VoronoiHash(int32_t ix, int32_t iy, int32_t iz)
{
    // (worked in unsigned, whose overflow is defined; the shift alone is a signed one)
    uint32_t x = uint32_t(ix) * 1664525u + 1013904223u, y = uint32_t(iy) * 1664525u + 1013904223u, z = uint32_t(iz) * 1664525u + 1013904223u;
    auto const shift = [](uint32_t v) { return v ^ uint32_t(int32_t(v) >> 16); };
    x += y * z; y += z * x; z += x * y;
    x = shift(x), y = shift(y), z = shift(z);
    x += y * z; y += z * x; z += x * y;
    constexpr float k = 1.0f / 2147483647.0f;
    return {float(x & 0x7FFFFFFFu) * k, float(y & 0x7FFFFFFFu) * k, float(z & 0x7FFFFFFFu) * k};
}
inline float VoronoiDistance(V3 a, V3 b, uint32_t metric, float exponent)
{
    V3 const d = Each(a - b, [](float v) { return std::fabs(v); });
    if (metric == 1u) return d.x + d.y + d.z;
    if (metric == 2u) return std::max(d.x, std::max(d.y, d.z));
    if (metric == 3u) {
        float const e = std::max(exponent, 1e-4f);
        return std::pow(std::pow(d.x, e) + std::pow(d.y, e) + std::pow(d.z, e), 1.0f / e);
    }
    return Length(d);
}
struct Cell {
    float distance = 0.0f;
    V3 color, position;
};
inline Cell Voronoi(V3 p, float scale, float smoothness, float randomness, uint32_t feature, uint32_t metric, float exponent)
{
    V3 const coord = p * scale, cellf = Each(coord, [](float v) { return std::floor(v); }), local = coord - cellf;
    int32_t const cx = Whole(cellf.x), cy = Whole(cellf.y), cz = Whole(cellf.z);
    float const rnd = Clamp(randomness, 0.0f, 1.0f);
    uint32_t const kind = feature & 15u;
    Cell out;
    int const reach = kind == 1u ? 2 : 1;
    auto const around = [&](auto &&each) {
        for (int k = -reach; k <= reach; ++k)
            for (int j = -reach; j <= reach; ++j)
                for (int i = -reach; i <= reach; ++i) {
                    V3 const h = VoronoiHash(cx + i, cy + j, cz + k);
                    each(h, V3{float(i), float(j), float(k)} + h * rnd);
                }
    };
    auto const placed = [&](V3 at) { return scale != 0.0f ? (at + cellf) * (1.0f / scale) : at + cellf; };
    if (kind == 1u) {
        float const sm = Clamp(smoothness * 0.5f, 0.0f, 0.5f), smc = std::max(sm, 1.175494e-38f);
        float smoothD = 0.0f, h = -1.0f;
        V3 smoothC, smoothP;
        around([&](V3 hc, V3 pt) {
            float const d = VoronoiDistance(pt, local, metric, exponent);
            float const t = Saturate(0.5f + 0.5f * (smoothD - d) / smc);
            h = h == -1.0f ? 1.0f : t * t * (3.0f - 2.0f * t);
            float corr = sm * h * (1.0f - h);
            smoothD = Lerp(smoothD, d, h) - corr;
            corr /= 1.0f + 3.0f * sm;
            smoothC = Lerp(smoothC, hc, Same(h)) - Same(corr);
            smoothP = Lerp(smoothP, pt, Same(h)) - Same(corr);
        });
        out.distance = smoothD;
        out.color = smoothC;
        out.position = placed(smoothP);
        return out;
    }
    if (kind == 2u) {
        V3 closest;
        float least = 3.402823e38f;
        around([&](V3, V3 pt) {
            V3 const to = pt - local;
            if (float const d = Dot(to, to); d < least) least = d, closest = to;
        });
        least = 3.402823e38f;
        around([&](V3, V3 pt) {
            V3 const to = pt - local, across = to - closest;
            if (Dot(across, across) > 0.0001f) least = std::min(least, Dot((closest + to) * 0.5f, SafeNormalize(across)));
        });
        out.distance = least;
        return out;
    }
    float d1 = 3.402823e38f, d2 = 3.402823e38f;
    V3 c1, c2, p1, p2;
    around([&](V3 h, V3 pt) {
        float const d = VoronoiDistance(pt, local, metric, exponent);
        if (d < d1) {
            d2 = d1, c2 = c1, p2 = p1;
            d1 = d, c1 = h, p1 = pt;
        } else if (d < d2) {
            d2 = d, c2 = h, p2 = pt;
        }
    });
    bool const second = kind == 3u;
    out.distance = second ? d2 : d1;
    out.color = second ? c2 : c1;
    out.position = placed(second ? p2 : p1);
    return out;
}

// ---- the other patterns ----
inline V3 RotateEuler(V3 v, V3 e)
{
    float const sx = std::sin(e.x), cx = std::cos(e.x), sy = std::sin(e.y), cy = std::cos(e.y), sz = std::sin(e.z), cz = std::cos(e.z);
    v = {v.x, v.y * cx - v.z * sx, v.y * sx + v.z * cx};
    v = {v.x * cy + v.z * sy, v.y, -v.x * sy + v.z * cy};
    return {v.x * cz - v.y * sz, v.x * sz + v.y * cz, v.z};
}
inline V3 RotateEulerBack(V3 v, V3 e)
{
    float const sx = std::sin(e.x), cx = std::cos(e.x), sy = std::sin(e.y), cy = std::cos(e.y), sz = std::sin(e.z), cz = std::cos(e.z);
    v = {v.x * cz + v.y * sz, -v.x * sz + v.y * cz, v.z};
    v = {v.x * cy - v.z * sy, v.y, v.x * sy + v.z * cy};
    return {v.x, v.y * cx + v.z * sx, -v.y * sx + v.z * cx};
}
inline V3 RotateAbout(V3 p, V3 axis, float angle)
{
    float const c = std::cos(angle), s = std::sin(angle);
    return p * c + Cross(axis, p) * s + axis * (Dot(axis, p) * (1.0f - c));
}
inline float Wave(V3 p, uint32_t mode, float scale, float distortion, float detail, float detailScale, float detailRoughness, float phase)
{
    uint32_t const axis = (mode >> 2u) & 3u, profile = (mode >> 4u) & 3u;
    V3 const q = (p * scale + Same(1e-6f)) * 0.999999f;
    float n = 0.0f;
    if ((mode & 3u) == 0u) {
        n = axis == 0u ? q.x * 20.0f : axis == 1u ? q.y * 20.0f : axis == 2u ? q.z * 20.0f : (q.x + q.y + q.z) * 10.0f;
    } else {
        V3 const d = axis == 0u ? V3{0.0f, q.y, q.z} : axis == 1u ? V3{q.x, 0.0f, q.z} : axis == 2u ? V3{q.x, q.y, 0.0f} : q;
        n = Length(d) * 20.0f;
    }
    n += phase;
    if (std::fabs(distortion) > 1e-5f) n += distortion * (Fbm(q * detailScale, detail, detailRoughness, 2.0f, true) * 2.0f - 1.0f);
    if (profile == 1u) return Frac(n / kTwoPi);
    if (profile == 2u) return std::fabs(2.0f * Frac(n / kTwoPi) - 1.0f);
    return 0.5f + 0.5f * std::sin(n - kPi * 0.5f);
}
inline V3 Magic(V3 p, float scale, uint32_t n, float d)
{
    p = Each(p * scale, [](float v) { return std::fmod(v, kTwoPi); });
    float x = std::sin((p.x + p.y + p.z) * 5.0f), y = std::cos((-p.x + p.y - p.z) * 5.0f), z = -std::cos((-p.x - p.y + p.z) * 5.0f);
    if (n > 0u) { x *= d; y *= d; z *= d; y = -std::cos(x - y + z) * d; }
    if (n > 1u) x = std::cos(x - y - z) * d;
    if (n > 2u) z = std::sin(-x - y - z) * d;
    if (n > 3u) x = -std::cos(-x + y - z) * d;
    if (n > 4u) y = -std::sin(-x + y + z) * d;
    if (n > 5u) y = -std::cos(-x + y + z) * d;
    if (n > 6u) x = std::cos(x + y + z) * d;
    if (n > 7u) z = std::sin(x + y - z) * d;
    if (n > 8u) x = -std::cos(-x - y + z) * d;
    if (n > 9u) y = -std::sin(x - y + z) * d;
    if (d != 0.0f) x /= 2.0f * d, y /= 2.0f * d, z /= 2.0f * d;
    return {0.5f - x, 0.5f - y, 0.5f - z};
}
inline float HashF3(float x, float y, float z) { return float(Hash3(Bits(x), Bits(y), Bits(z))) * (1.0f / 4294967295.0f); }
inline float HashF4(float x, float y, float z, float w)
{
    uint32_t const s = 0xdeadbeefu + (4u << 2u) + 13u;
    uint32_t a = s + Bits(x), b = s + Bits(y), c = s + Bits(z);
    a -= c; a ^= Rot(c, 4u); c += b;
    b -= a; b ^= Rot(a, 6u); a += c;
    c -= b; c ^= Rot(b, 8u); b += a;
    a -= c; a ^= Rot(c, 16u); c += b;
    b -= a; b ^= Rot(a, 19u); a += c;
    c -= b; c ^= Rot(b, 4u); b += a;
    a += Bits(w);
    return float(Lookup3Final(a, b, c)) * (1.0f / 4294967295.0f);
}
inline float Gabor(V3 p, uint32_t sub, float scale, float frequency, float anisotropy, float turn, V3 way)
{
    p = p * scale;
    frequency = std::max(frequency, 0.001f);
    float const isotropy = 1.0f - Saturate(anisotropy);
    bool const deep = (sub & 4u) != 0u;
    float re = 0.0f, im = 0.0f;
    auto const add = [&](float r2, float along, bool back) {
        float const w = std::exp(-kPi * r2) * (0.5f + 0.5f * std::cos(kPi * r2)) * (back ? -1.0f : 1.0f);
        re += w * std::cos(kTwoPi * along), im += w * std::sin(kTwoPi * along);
    };
    V3 const cell = Each(p, [](float v) { return std::floor(v); }), at = p - cell;
    if (!deep) {
        for (int n = 0; n < 72; ++n) {
            float const ox = float((n / 8) % 3 - 1), oy = float(n / 24 - 1), cx = cell.x + ox, cy = cell.y + oy, k = float((n & 7) * 3);
            float const qx = at.x - ox - HashF3(cx, cy, k + 1.0f), qy = at.y - oy - HashF3(k + 1.0f, cx, cy), r2 = qx * qx + qy * qy;
            if (r2 >= 1.0f) continue;
            float const a = turn + (HashF3(cx, cy, k) - 0.5f) * kPi * isotropy;
            add(r2, frequency * (qx * std::cos(a) + qy * std::sin(a)), HashF3(cx, cy, k + 2.0f) < 0.5f);
        }
    } else {
        way = SafeNormalize(way);
        float const flat = std::sqrt(way.x * way.x + way.y * way.y), lean = std::acos(Clamp(way.z, -1.0f, 1.0f));
        float const round = flat > 0.0f ? (way.y < 0.0f ? -1.0f : 1.0f) * std::acos(Clamp(way.x / flat, -1.0f, 1.0f)) : 0.0f;
        for (int n = 0; n < 216; ++n) {
            V3 const off{float((n / 8) % 3 - 1), float((n / 24) % 3 - 1), float(n / 72 - 1)}, c = cell + off;
            float const k = float((n & 7) * 3), m = k + 1.0f;
            V3 const q = at - off - V3{HashF4(c.x, c.y, c.z, m), HashF4(c.z, c.x, m, c.y), HashF4(m, c.z, c.y, c.x)};
            float const r2 = Dot(q, q);
            if (r2 >= 1.0f) continue;
            V3 dir = way;
            if (isotropy != 0.0f) {
                float const i = lean + HashF4(c.x, c.y, c.z, k) * kPi * isotropy, a = round + HashF4(c.z, c.x, k, c.y) * kPi * isotropy;
                dir = {std::sin(i) * std::cos(a), std::sin(i) * std::sin(a), std::cos(i)};
            }
            add(r2, frequency * Dot(q, dir), HashF4(c.x, c.y, c.z, k + 2.0f) < 0.5f);
        }
    }
    float const whole = 6.0f * std::sqrt(4.0f * (deep ? 0.17677669f : 0.25f));
    uint32_t const gives = sub & 3u;
    if (gives == 0u) return im / whole * 0.5f + 0.5f;
    if (gives == 1u) return (std::atan2(im, re) + kPi) / kTwoPi;
    return std::sqrt(re * re + im * im) / whole;
}

// ---- Math ----
inline float Pow(float a, float b)
{
    if (a > 0.0f) return std::pow(a, b);
    if (a == 0.0f) return b == 0.0f ? 1.0f : 0.0f;
    if (b != Truncate(b)) return 0.0f;
    float const m = std::pow(-a, b);
    return (Whole(b) & 1) != 0 ? -m : m;
}
inline float Wrap(float v, float hi, float lo)
{
    float const range = hi - lo;
    return range != 0.0f ? v - range * std::floor((v - lo) / range) : lo;
}
inline float SmoothMin(float a, float b, float k)
{
    if (k == 0.0f) return std::min(a, b);
    float const h = std::max(k - std::fabs(a - b), 0.0f) / k;
    return std::min(a, b) - h * h * h * k * (1.0f / 6.0f);
}
inline float Math(uint32_t op, float a, float b, float c)
{
    switch (op) {
        case 0u: return a + b;
        case 1u: return a - b;
        case 2u: return a * b;
        case 3u: return std::fabs(b) > 1e-7f ? a / b : 0.0f;
        case 4u: return a * b + c;
        case 5u: return Pow(a, b);
        case 6u: return a > 1e-7f && b > 1e-7f && std::fabs(b - 1.0f) > 1e-5f ? std::log(a) / std::log(b) : 0.0f;
        case 7u: return std::sqrt(std::max(a, 0.0f));
        case 8u: return std::fabs(a);
        case 9u: return std::min(a, b);
        case 10u: return std::max(a, b);
        case 11u: return a < b ? 1.0f : 0.0f;
        case 12u: return a > b ? 1.0f : 0.0f;
        case 13u: return Sign(a);
        case 14u: return std::floor(a + 0.5f);
        case 15u: return std::floor(a);
        case 16u: return std::ceil(a);
        case 17u: return Frac(a);
        case 18u: return std::fabs(b) > 1e-7f ? a - b * std::floor(a / b) : 0.0f;
        case 19u: return std::sin(a);
        case 20u: return std::cos(a);
        case 21u: return std::tan(a);
        case 22u: return SmoothMin(a, b, c);
        case 23u: return std::exp(Clamp(a, -40.0f, 40.0f));
        case 24u: return std::asin(Clamp(a, -1.0f, 1.0f));
        case 25u: return std::acos(Clamp(a, -1.0f, 1.0f));
        case 26u: return std::atan(a);
        case 27u: return a == 0.0f && b == 0.0f ? 0.0f : std::atan2(a, b);
        case 28u: return a > 0.0f ? 1.0f / std::sqrt(a) : 0.0f;
        case 29u: return Truncate(a);
        case 30u: return std::floor(SafeDiv(a, b)) * b;
        case 31u: return Wrap(a, b, c);
        case 32u: return b != 0.0f ? std::fabs(Frac((a - b) / (b * 2.0f)) * b * 2.0f - b) : 0.0f;
        case 33u: return a == b || std::fabs(a - b) <= std::max(c, 1.1920929e-7f) ? 1.0f : 0.0f;
        case 34u: return -SmoothMin(-a, -b, c);
        case 35u: return a * (kPi / 180.0f);
        case 36u: return a * (180.0f / kPi);
        case 37u: return std::sinh(a);
        case 38u: return std::cosh(a);
        case 39u: return std::tanh(a);
        case 40u: return b != 0.0f ? a - b * Truncate(a / b) : 0.0f;
        default: break;
    }
    if (op >= 64u) {
        bool const x = a != 0.0f, y = b != 0.0f;
        bool const r = op == 64u ? x && y : op == 65u ? x || y : op == 66u ? !x : op == 67u ? !(x && y) : op == 68u ? !(x || y)
                     : op == 69u ? x == y : op == 70u ? x != y : op == 71u ? !x || y : x && !y;
        return r ? 1.0f : 0.0f;
    }
    int const i = Whole(a), j = Whole(b);
    if (op == 48u) return j != 0 ? float(i / j) : 0.0f;
    if (op == 49u) return j != 0 ? std::floor(float(i) / float(j)) : 0.0f;
    if (op == 50u) return j != 0 ? std::ceil(float(i) / float(j)) : 0.0f;
    if (op == 51u) return j != 0 ? Sign(float(i)) * Sign(float(j)) * std::floor(std::fabs(float(i) / float(j)) + 0.5f) : 0.0f;
    int g = std::abs(i), o = std::abs(j);
    while (o != 0) {
        int const t = o;
        o = g % o;
        g = t;
    }
    if (op == 52u) return float(g);
    return g != 0 ? std::fabs(float(i / g) * float(j)) : 0.0f;
}
inline V3 VectorMath(uint32_t op, V3 a, V3 b, V3 c, float s, float &value)
{
    auto const each = [&](uint32_t math) { return Each(a, b, [math](float x, float y) { return Math(math, x, y, 0.0f); }); };
    switch (op) {
        case 0u: return a + b;
        case 1u: return a - b;
        case 2u: return a * b;
        case 3u: return Each(a, b, SafeDiv);
        case 4u: return Cross(a, b);
        case 5u: return Same(value = Dot(a, b));
        case 6u: return Same(value = Length(a - b));
        case 7u: return Same(value = Length(a));
        case 8u: return a * s;
        case 9u: return Length(a) > 1e-6f ? SafeNormalize(a) : V3{};
        case 10u: return each(8u);
        case 11u: return each(9u);
        case 12u: return each(10u);
        case 13u: return each(15u);
        case 14u: return each(17u);
        case 15u: {
            V3 const n = SafeNormalize(b);
            return a - n * (2.0f * Dot(n, a));
        }
        case 16u: return each(19u);
        case 17u: return each(20u);
        case 18u: return each(21u);
        case 19u: return each(16u);
        case 20u: return Each(a, b, [](float x, float y) { return y != 0.0f ? x - y * std::floor(x / y) : 0.0f; });
        case 21u: return a * b + c;
        case 22u: {
            float const l = Dot(b, b);
            return l != 0.0f ? b * (Dot(a, b) / l) : V3{};
        }
        case 23u: {
            V3 const n = SafeNormalize(b);
            float const d = Dot(n, a), k = 1.0f - s * s * (1.0f - d * d);
            return k < 0.0f ? V3{} : a * s - n * (s * d + std::sqrt(k));
        }
        case 24u: return Dot(c, b) < 0.0f ? a : -a;
        case 25u: return {Wrap(a.x, b.x, c.x), Wrap(a.y, b.y, c.y), Wrap(a.z, b.z, c.z)};
        case 26u: return each(30u);
        case 27u: return each(5u);
        case 28u: return each(13u);
        case 29u: return each(14u);
        default: return each(40u);
    }
}

// ---- colours ----
inline V3 RgbToHsv(V3 c)
{
    float const most = std::max(c.x, std::max(c.y, c.z)), d = most - std::min(c.x, std::min(c.y, c.z));
    float h = 0.0f;
    if (d > 1e-6f) {
        if (most == c.x) h = std::fmod((c.y - c.z) / d + 6.0f, 6.0f);
        else if (most == c.y) h = (c.z - c.x) / d + 2.0f;
        else h = (c.x - c.y) / d + 4.0f;
        h /= 6.0f;
    }
    return {h, most > 1e-6f ? d / most : 0.0f, most};
}
inline V3 HsvToRgb(V3 hsv)
{
    float const h = Frac(hsv.x) * 6.0f, s = Clamp(hsv.y, 0.0f, 2.0f), v = std::max(hsv.z, 0.0f), i = std::floor(h), f = h - i;
    float const p = v * (1.0f - s), q = v * (1.0f - s * f), t = v * (1.0f - s * (1.0f - f));
    switch (int(i) % 6) {
        case 0: return {v, t, p};
        case 1: return {q, v, p};
        case 2: return {p, v, t};
        case 3: return {p, q, v};
        case 4: return {t, p, v};
        default: return {v, p, q};
    }
}
inline V3 Mix(uint32_t op, V3 a, V3 b, V3 fac, bool ownShare, bool clamp)
{
    V3 const one = Same(1.0f);
    V3 r = b;
    switch (op) {
        case 1u: r = Each(a, b, [](float x, float y) { return std::min(x, y); }); break;
        case 2u: r = a * b; break;
        case 3u: r = Each(a, b, [](float x, float y) { return std::max(1.0f - (1.0f - x) / std::max(y, 1e-4f), 0.0f); }); break;
        case 4u: r = Each(a, b, [](float x, float y) { return std::max(x, y); }); break;
        case 5u: r = one - (one - a) * (one - b); break;
        case 6u: r = a + b; break;
        case 7u: r = Each(a, b, [](float x, float y) { return x < 0.5f ? 2.0f * x * y : 1.0f - 2.0f * (1.0f - x) * (1.0f - y); }); break;
        case 8u: r = (one - a) * a * b + a * (one - (one - a) * (one - b)); break;
        case 9u: r = a - b; break;
        case 10u: r = Each(a, b, [](float x, float y) { return y != 0.0f ? x / y : x; }); break;
        case 11u: r = Each(a - b, [](float x) { return std::fabs(x); }); break;
        default: break;
    }
    if (!ownShare) fac = Same(fac.x);  // (12, a share for each axis)
    r = Lerp(a, r, Each(fac, Saturate));
    return clamp ? Each(r, Saturate) : r;
}

// A point of the surface as a program reads it.
// common.slang blackbodyChromaRec709: Rec.709, its brightness 1
inline V3 Blackbody(float kelvin)
{
    static constexpr V3 kTable[32] = {
        {4.86470f, -0.03907f, -0.09208f}, {4.67224f, 0.01834f, -0.09383f}, {4.45062f, 0.08437f, -0.09512f}, {4.21055f, 0.15578f, -0.09530f},
        {3.96105f, 0.22981f, -0.09365f}, {3.70940f, 0.30422f, -0.08937f}, {3.46128f, 0.37722f, -0.08158f}, {3.22091f, 0.44747f, -0.06940f},
        {2.99131f, 0.51399f, -0.05197f}, {2.77445f, 0.57611f, -0.02851f}, {2.57151f, 0.63342f, 0.00164f}, {2.38304f, 0.68570f, 0.03895f},
        {2.20913f, 0.73290f, 0.08370f}, {2.04952f, 0.77510f, 0.13593f}, {1.90371f, 0.81245f, 0.19547f}, {1.77105f, 0.84519f, 0.26194f},
        {1.65079f, 0.87361f, 0.33474f}, {1.54216f, 0.89800f, 0.41314f}, {1.44433f, 0.91870f, 0.49626f}, {1.35651f, 0.93605f, 0.58311f},
        {1.27791f, 0.95039f, 0.67265f}, {1.20779f, 0.96205f, 0.76379f}, {1.14540f, 0.97135f, 0.85545f}, {1.09004f, 0.97861f, 0.94661f},
        {1.04107f, 0.98413f, 1.03628f}, {0.99782f, 0.98817f, 1.12361f}, {0.95972f, 0.99100f, 1.20786f}, {0.92620f, 0.99284f, 1.28842f},
        {0.89674f, 0.99389f, 1.36483f}, {0.87086f, 0.99432f, 1.43680f}, {0.84813f, 0.99429f, 1.50413f}, {0.82816f, 0.99390f, 1.56677f}
    };
    float const lo = 6.684612f, hi = 9.392662f;
    float const u = (std::log(Clamp(kelvin, 800.0f, 12000.0f)) - lo) / (hi - lo) * 31.0f;
    uint32_t const i = std::min(uint32_t(std::max(u, 0.0f)), 30u);
    return Each(Lerp(kTable[i], kTable[i + 1u], Same(Saturate(u - float(i)))), [](float v) { return std::max(v, 0.0f); });
}
// svm.slang's Wavelength: 380 to 780 nm
inline V3 Wavelength(float w)
{
    V3 c;
    if (w >= 380.0f && w < 440.0f) c = {-(w - 440.0f) / 60.0f, 0.0f, 1.0f};
    else if (w < 490.0f) c = {0.0f, (w - 440.0f) / 50.0f, 1.0f};
    else if (w < 510.0f) c = {0.0f, 1.0f, -(w - 510.0f) / 20.0f};
    else if (w < 580.0f) c = {(w - 510.0f) / 70.0f, 1.0f, 0.0f};
    else if (w < 645.0f) c = {1.0f, -(w - 645.0f) / 65.0f, 0.0f};
    else if (w <= 780.0f) c = {1.0f, 0.0f, 0.0f};
    float const share = w < 420.0f ? 0.3f + 0.7f * (w - 380.0f) / 40.0f : w > 700.0f ? 0.3f + 0.7f * (780.0f - w) / 80.0f : 1.0f;
    return Each(c, [&](float v) { return std::pow(Saturate(v * share), 2.2f); });
}

struct Point {
    V3 local, world;
    V3 normal, localNormal, tangent;  // the world's, the item's own, and the world's
    float uv[2] = {0.0f, 0.0f}, uv1[2] = {0.0f, 0.0f};
    V4 color{1.0f, 1.0f, 1.0f, 1.0f};
    size_t at = 0;  // which of those worked out together (Item::attribute)
};

// What a program reads of the item and the scene.
struct Item {
    V3 place;
    V4 row[3], back[3];  // the item's space to the world's, and back
    float number = 0.0f, material = 0.0f;
    // an attribute at the point `at` (Point::at), by its name's hash (null: none)
    std::function<V4 const *(size_t at, uint32_t lo, uint32_t hi, uint32_t &components)> attribute;
};
inline V3 Turned(V4 const (&m)[3], V3 v) { return {Dot(m[0].xyz(), v), Dot(m[1].xyz(), v), Dot(m[2].xyz(), v)}; }
inline V3 Moved(V4 const (&m)[3], V3 v) { return Turned(m, v) + V3{m[0].w, m[1].w, m[2].w}; }

// A compiled program (its registers the shader's). `picture`: the colour of the picture step `at` reads, there.
struct Program {
    std::vector<RtSvmNode> const &nodes;
    std::vector<float> const &data;
    std::function<V4(size_t at, float u, float v)> picture;

    V4 Data(size_t at) const
    {
        V4 v;
        if ((at + 1) * 4 <= data.size()) std::memcpy(&v, data.data() + at * 4, sizeof v);
        return v;
    }
    float Curve(uint32_t at, uint32_t n, int axis, float f, bool past) const
    {
        auto const row = [&](uint32_t i) {
            V4 const v = Data(size_t(at) + i);
            return axis == 0 ? v.x : axis == 1 ? v.y : v.z;
        };
        if (n < 2u) return row(0);
        float const last = float(n - 1u);
        if (past && (f < 0.0f || f > 1.0f)) {
            float const end = f < 0.0f ? row(0) : row(n - 1u), next = f < 0.0f ? row(1) : row(n - 2u);
            return end + (end - next) * (f < 0.0f ? -f : f - 1.0f) * last;
        }
        float const g = Saturate(f) * last;
        uint32_t const i = std::min(uint32_t(g), n - 1u);
        float const t = g - float(i);
        return t > 0.0f && i + 1u < n ? Lerp(row(i), row(i + 1u), t) : row(i);
    }
    V3 Ramp(uint32_t at, float t) const
    {
        V4 const head = Data(at);
        uint32_t const stops = std::max(uint32_t(std::lround(std::max(head.x, 0.0f))), 1u);
        bool const steps = head.y > 0.5f;
        V4 const first = Data(at + 1u);
        if (head.z > 0.5f && stops > 1u) {  // a table
            float const f = t * float(stops - 1u);
            uint32_t const i = std::min(uint32_t(f), stops - 1u);
            V3 const a = Data(at + 1u + i).xyz();
            return steps ? a : Lerp(a, Data(at + 1u + std::min(i + 1u, stops - 1u)).xyz(), Same(f - float(i)));
        }
        if (!(t > first.w)) return first.xyz();
        V4 prev = first;
        for (uint32_t s = 1; s < stops && s < 32u; ++s) {
            V4 const cur = Data(at + 1u + s);
            if (t <= cur.w)
                return steps ? prev.xyz() : Lerp(prev.xyz(), cur.xyz(), Same(Saturate((t - prev.w) / std::max(cur.w - prev.w, 1e-6f))));
            prev = cur;
        }
        return prev.xyz();
    }
    void Brick(RtSvmNode const &ins, V3 p, V3 c1, V3 c2, float const *varies, V4 &res0, V4 &res1) const
    {
        V4 const d0 = Data(ins.op[3]), d1 = Data(ins.op[3] + 1u), d2 = Data(ins.op[3] + 2u);
        float const scale = std::max(varies ? varies[0] : d1.x, 0.05f), mortar = std::max(varies ? varies[1] : d1.y, 0.0f);
        float const width = std::max(d1.z, 0.05f), height = std::max(d1.w, 0.05f), bias = Clamp(d2.y, -1.0f, 1.0f);
        float const x = p.x * scale, y = p.y * scale, row = std::floor(y / height);
        float const shift = std::fmod(std::fabs(row), std::max(d2.w, 2.0f)) >= 1.0f ? d2.x * width : 0.0f;
        float const at = std::floor((x + shift) / width), fy = Frac(y / height), fx = Frac((x + shift) / width);
        float const my = mortar / height, mx = mortar / width;
        float const m = fx < mx || fx > 1.0f - mx || fy < my || fy > 1.0f - my ? 1.0f : 0.0f;
        float const h = Clamp(Hash31({at, row, 17.3f}) + bias * 0.5f, 0.0f, 1.0f);
        res0 = Four(Lerp(Lerp(c1, c2, Same(h)), d0.xyz(), Same(m)));
        res1 = Grey(m);
    }

    // The program's last value there.
    V4 At(Point const &hit, Item const &item) const
    {
        constexpr uint32_t kRegs = 48u;  // svm.slang SVM_REG_COUNT
        std::array<V4, kRegs> reg{};
        V4 last;
        for (size_t pc = 0; pc < nodes.size(); ++pc) {
            RtSvmNode const &ins = nodes[pc];
            uint32_t const dst0 = ins.op[1] & 0xFFu, dst1 = (ins.op[1] >> 8u) & 0xFFu, sub = ins.op[1] >> 16u, at = ins.op[3];
            uint32_t const r[4] = {ins.op[2] & 0xFFu, (ins.op[2] >> 8u) & 0xFFu, (ins.op[2] >> 16u) & 0xFFu, ins.op[2] >> 24u};
            auto const wired = [&](int k) { return r[k] < kRegs; };
            auto const num = [&](int k, float own) { return wired(k) ? reg[r[k]].x : own; };
            auto const vec = [&](int k, V3 own) { return wired(k) ? reg[r[k]].xyz() : own; };
            V4 const p0{ins.p0[0], ins.p0[1], ins.p0[2], ins.p0[3]}, p1{ins.p1[0], ins.p1[1], ins.p1[2], ins.p1[3]};
            V4 res0, res1;
            switch (ins.op[0]) {
                case SVM_CONST4: res0 = p0; break;
                case SVM_TEX_COORD:
                    if (sub == 0u) res0 = {hit.uv[0], hit.uv[1], 0.0f, 1.0f};
                    else if (sub == 1u) res0 = Four(hit.local);
                    else if (sub == 2u) res0 = Four(hit.local * 0.5f + Same(0.5f));
                    else if (sub == 3u) res0 = Four(hit.localNormal, 0.0f);
                    else if (sub == 4u) res0 = Four(hit.world);
                    else if (sub == 5u) res0 = Four(hit.normal, 0.0f);  // (seen straight on)
                    else if (sub == 7u) res0 = {hit.uv1[0], hit.uv1[1], 0.0f, 1.0f};
                    else res0 = Four(hit.tangent, 0.0f);
                    break;
                case SVM_MAPPING: {
                    V3 v = vec(0, p0.xyz());
                    V4 const d0 = Data(at);
                    V3 const move = vec(1, d0.xyz()), turn = vec(2, Data(at + 1u).xyz()), size = vec(3, Data(at + 2u).xyz());
                    long const kind = std::lround(d0.w);
                    if (kind == 1) v = Each(RotateEulerBack(v - move, turn), size, SafeDiv);
                    else if (kind == 2) v = RotateEuler(v * size, turn);
                    else if (kind == 3) v = SafeNormalize(RotateEuler(Each(v, size, SafeDiv), turn));
                    else v = RotateEuler(v * size, turn) + move;
                    res0 = Four(v);
                    break;
                }
                case SVM_IMAGE_TEX: {
                    V3 const uv = vec(0, {hit.uv[0], hit.uv[1], 0.0f});
                    V4 const c = picture ? picture(pc, uv.x, uv.y) : V4{0.8f, 0.0f, 0.8f, 1.0f};
                    res0 = Four(c.xyz());
                    res1 = {c.w, c.w, c.w, c.w};
                    break;
                }
                case SVM_NOISE_TEX: {
                    float scale = num(1, p0.x), det = num(2, p0.y), rough = num(3, p0.z), dist = p0.w;
                    bool const authored = p1.z > 0.5f, normalize = !authored || p1.y > 0.5f;
                    float lac = authored ? p1.x : 2.0f;
                    if (sub == 1u && wired(1) && wired(2)) {
                        V3 const first = reg[r[1]].xyz();
                        scale = first.x, det = first.y, rough = first.z;
                        dist = reg[r[2]].x, lac = reg[r[2]].y;
                    }
                    V3 sp = vec(0, hit.world) * scale;
                    if (std::fabs(dist) > 1e-5f) sp = Wobble(sp, dist);
                    float const fac = Fbm(sp, det, rough, lac, normalize);
                    res0 = res1 = Grey(fac);
                    if (dst1 < kRegs)
                        res1 = {fac, Fbm(sp + Offset(3.0f), det, rough, lac, normalize), Fbm(sp + Offset(4.0f), det, rough, lac, normalize), 1.0f};
                    break;
                }
                case SVM_VORONOI_TEX: {
                    Cell const c = Voronoi(vec(0, hit.world), num(1, p0.x), num(2, p0.y), num(3, p0.z), sub, uint32_t(std::lround(p0.w)), p1.x);
                    res0 = Grey(c.distance);
                    res1 = Four((sub & 16u) != 0u ? c.position : c.color);
                    break;
                }
                case SVM_BRICK_TEX: {
                    V3 p;
                    if (wired(0)) {
                        p = reg[r[0]].xyz();
                    } else {
                        V3 const n = Each(hit.normal, [](float v) { return std::fabs(v); });
                        V3 const w = hit.world;
                        p = n.y > n.x && n.y > n.z ? V3{w.x, w.z, 0.0f} : n.x > n.z ? V3{w.z, w.y, 0.0f} : V3{w.x, w.y, 0.0f};
                    }
                    float const varies[2] = {num(3, 0.0f), wired(3) ? reg[r[3]].y : 0.0f};
                    Brick(ins, p, vec(1, p0.xyz()), vec(2, p1.xyz()), wired(3) ? varies : nullptr, res0, res1);
                    break;
                }
                case SVM_WAVE_TEX: {
                    float scale = num(1, p0.x), dist = num(2, p0.y), det = p0.z, phase = num(3, p0.w), detScale = p1.x, detRough = p1.y;
                    if ((sub & 64u) != 0u && wired(1) && wired(2)) {
                        V3 const first = reg[r[1]].xyz(), then = reg[r[2]].xyz();
                        scale = first.x, dist = first.y, phase = first.z;
                        det = then.x, detScale = then.y, detRough = then.z;
                    }
                    res0 = Grey(Wave(vec(0, hit.world), sub & 63u, scale, dist, det, detScale, detRough, phase));
                    break;
                }
                case SVM_GRADIENT_TEX: {
                    V3 const p = vec(0, hit.world);
                    float f = 0.0f;
                    if (sub <= 2u) {
                        f = Saturate(p.x);
                        if (sub != 0u) f = f * f * (sub == 1u ? 1.0f : 3.0f - 2.0f * f);
                    } else if (sub == 3u) {
                        f = Saturate(0.5f * (p.x + p.y));
                    } else if (sub <= 5u) {
                        f = Saturate(1.0f - Length(p));
                        if (sub == 5u) f *= f;
                    } else {
                        f = std::atan2(p.y, p.x) / kTwoPi + 0.5f;
                    }
                    res0 = Grey(f);
                    break;
                }
                case SVM_CHECKER_TEX: {
                    V3 const q = vec(0, hit.world) * num(3, p0.w);
                    int64_t const cells = int64_t(std::floor(q.x + 1e-4f)) + int64_t(std::floor(q.y + 1e-4f)) + int64_t(std::floor(q.z + 1e-4f));
                    bool const even = (cells & 1) == 0;
                    res0 = Four(even ? vec(1, p0.xyz()) : vec(2, p1.xyz()));
                    res1 = Grey(even ? 1.0f : 0.0f);
                    break;
                }
                case SVM_WHITE_NOISE: {
                    V3 const p = vec(0, hit.world);
                    res0 = Grey(Hash31(p));
                    res1 = Four(Hash33(p));
                    break;
                }
                case SVM_RGB_RAMP: res0 = Four(Ramp(at, Saturate(num(0, p0.x)))); break;
                case SVM_MATH: {
                    float const v = Math(sub, num(0, p0.x), num(1, p0.y), num(2, p0.z));
                    res0 = Grey(p0.w > 0.5f ? Saturate(v) : v);
                    break;
                }
                case SVM_VECTOR_MATH: {
                    float value = 0.0f;
                    V3 const c = sub >= 21u ? vec(3, Data(at).xyz()) : V3{};
                    res0 = Four(VectorMath(sub, vec(0, p0.xyz()), vec(1, p1.xyz()), c, num(2, p0.w), value));
                    res1 = Grey(value);
                    break;
                }
                case SVM_MAP_RANGE: {
                    float const v = num(0, p0.x), lo = num(1, p0.y), hi = num(2, p0.z), range = hi - lo;
                    float u = std::fabs(range) > 1e-7f ? (v - lo) / range : v >= hi ? 1.0f : 0.0f;
                    if (p1.z > 0.5f || sub >= 2u) u = Saturate(u);
                    if (sub == 2u) u = u * u * (3.0f - 2.0f * u);
                    else if (sub == 3u) u = Fade(u);
                    res0 = Grey(Lerp(num(3, p0.w), p1.x, u));
                    break;
                }
                case SVM_MIX_COLOR:
                    res0 = Four(Mix(sub, vec(1, p0.xyz()), vec(2, {p0.w, p1.y, p1.z}), vec(0, Same(p1.x)), sub == 12u && wired(0), p1.w > 0.5f));
                    break;
                case SVM_HSV: {
                    V3 const c = vec(0, p0.xyz());
                    V3 hsv = RgbToHsv(Each(c, [](float v) { return std::max(v, 0.0f); }));
                    hsv = {Frac(hsv.x + num(1, p1.x) - 0.5f), Saturate(hsv.y * num(2, p1.y)), std::max(hsv.z * num(3, p1.z), 0.0f)};
                    res0 = Four(Lerp(c, HsvToRgb(hsv), Same(Saturate(p1.w))));
                    break;
                }
                case SVM_COLOR_UNARY: {
                    V3 c = vec(0, p0.xyz());
                    if (sub == 0u) {
                        float const bright = num(1, p1.x), contrast = num(2, p1.y);
                        c = Each(c, [&](float v) { return std::max(v + bright + (v - 0.5f) * contrast, 0.0f); });
                    } else if (sub == 1u) {
                        float const g = std::max(num(1, p1.x), 1e-4f);
                        c = Each(c, [&](float v) { return std::pow(std::max(v, 0.0f), g); });
                    } else if (sub == 2u) {
                        c = Lerp(c, Same(1.0f) - c, Same(Saturate(num(1, p1.x))));
                    } else {
                        c = Same(Dot(c, {0.2126f, 0.7152f, 0.0722f}));
                    }
                    res0 = Four(c);
                    break;
                }
                case SVM_SEP_COMB:
                    if (sub == 0u) {
                        V4 const v = wired(0) ? reg[r[0]] : p0;
                        uint32_t const k = at & 3u;
                        res0 = Grey(k == 0u ? v.x : k == 1u ? v.y : k == 2u ? v.z : v.w);
                    } else {
                        res0 = {num(0, p0.x), num(1, p0.y), num(2, p0.z), 1.0f};
                    }
                    break;
                case SVM_OBJECT_INFO:
                    if (sub == 1u) res0 = Four(item.place);
                    else if (sub == 2u) res0 = Four(hit.color.xyz());
                    else if (sub == 7u) res0 = Grey((hit.color.x + hit.color.y + hit.color.z) * (1.0f / 3.0f));
                    else if (sub == 3u) res0 = V4{};
                    else if (sub == 4u) res0 = Grey(item.number);
                    else if (sub == 5u) res0 = Grey(item.material);
                    else res0 = Grey(Frac(std::sin(item.number * 12.9898f + 78.233f) * 43758.5453f));
                    break;
                case SVM_ATTRIBUTE: {
                    uint32_t comps = 4u;
                    V4 const *found = item.attribute ? item.attribute(hit.at, at, Bits(p0.x), comps) : nullptr;
                    V4 v = found ? *found : V4{0.0f, 0.0f, 0.0f, 1.0f};
                    bool there = found != nullptr;
                    if (!there) comps = 0u;
                    if (!there && p0.y > 0.5f) v = hit.color, comps = 3u, there = true;
                    if (sub == 1u) res0 = Grey(comps == 1u ? v.x : (v.x + v.y + v.z) * (1.0f / 3.0f));
                    else if (sub == 2u) res0 = Grey(there ? v.w : p1.w);
                    else res0 = Four(comps == 1u ? Same(v.x) : v.xyz());
                    break;
                }
                case SVM_GEOMETRY:
                    if (sub == 0u) res0 = Four(hit.world);
                    else if (sub == 2u) res0 = Four(hit.tangent, 0.0f);
                    else if (sub <= 4u) res0 = Four(hit.normal, 0.0f);
                    else res0 = Grey(0.0f);
                    break;
                case SVM_FRESNEL_LAYER: {  // (seen straight on)
                    float const p = num(0, p0.x), eta = std::max(sub == 0u ? p : 1.0f - p, 1e-5f), f = (eta - 1.0f) / (eta + 1.0f);
                    res0 = Grey(f * f);
                    res1 = sub == 0u ? res0 : Grey(0.0f);
                    break;
                }
                case SVM_AMBIENT_OCCLUSION:
                    res0 = Grey(1.0f);
                    res1 = Four(vec(1, p1.xyz()));
                    break;
                case SVM_BLACKBODY: res0 = Four(sub == 1u ? Wavelength(num(0, p0.x)) : Blackbody(num(0, p0.x))); break;
                case SVM_NORMAL_MAP: res0 = Four(hit.normal); break;
                case SVM_BUMP_HEIGHT: res0 = {num(0, p0.x), num(1, p0.y), num(2, p0.z), 1.0f}; break;
                case SVM_BEVEL: res0 = Four(vec(1, hit.normal), 0.0f); break;
                case SVM_SPACE: {
                    V3 v = vec(0, p0.xyz());
                    uint32_t const kind = sub & 3u, from = (sub >> 2u) & 3u, to = (sub >> 4u) & 3u;
                    if (from == 1u && to != 1u) {
                        if (kind == 0u) v = Moved(item.row, v);
                        else if (kind == 1u) v = Turned(item.row, v);
                        else v = SafeNormalize(V3{item.back[0].x, item.back[0].y, item.back[0].z} * v.x +
                                               V3{item.back[1].x, item.back[1].y, item.back[1].z} * v.y +
                                               V3{item.back[2].x, item.back[2].y, item.back[2].z} * v.z);
                    } else if (to == 1u && from != 1u) {
                        if (kind == 0u) v = Moved(item.back, v);
                        else if (kind == 1u) v = Turned(item.back, v);
                        else v = SafeNormalize(item.row[0].xyz() * v.x + item.row[1].xyz() * v.y + item.row[2].xyz() * v.z);
                    }
                    res0 = Four(v);
                    break;
                }
                case SVM_ROTATE: {
                    V4 const d0 = Data(at), d1 = Data(at + 1u);
                    V3 const v = vec(0, d0.xyz()), mid = vec(1, d1.xyz());
                    V3 axis = vec(3, Data(at + 2u).xyz());
                    bool const back = d1.w > 0.5f;
                    if (sub == 4u) {
                        res0 = Four((back ? RotateEulerBack(v - mid, axis) : RotateEuler(v - mid, axis)) + mid);
                    } else {
                        float const angle = num(2, d0.w);
                        if (sub != 0u) axis = {sub == 1u ? 1.0f : 0.0f, sub == 2u ? 1.0f : 0.0f, sub == 3u ? 1.0f : 0.0f};
                        res0 = Four(Length(axis) != 0.0f ? RotateAbout(v - mid, SafeNormalize(axis), back ? -angle : angle) + mid : v);
                    }
                    break;
                }
                case SVM_CURVES: {
                    V3 const v = vec(0, p0.xyz()), f = (v - Same(p1.x)) * (1.0f / std::max(p1.y - p1.x, 1e-8f));
                    uint32_t const n = uint32_t(std::max(p1.w, 0.0f));
                    bool const past = p1.z > 0.5f;
                    res0 = Four(Lerp(v, {Curve(at, n, 0, f.x, past), Curve(at, n, 1, f.y, past), Curve(at, n, 2, f.z, past)}, Same(num(1, p0.w))));
                    break;
                }
                case SVM_MAGIC_TEX: {
                    V3 const c = Magic(vec(0, hit.local), num(1, p0.x), uint32_t(std::max(p0.z, 0.0f)), num(2, p0.y));
                    res0 = Four(c);
                    res1 = Grey((c.x + c.y + c.z) * (1.0f / 3.0f));
                    break;
                }
                case SVM_RADIAL_TILE: {
                    V3 const p = vec(0, hit.local);
                    float const sides = std::max(num(1, p0.x), 2.0f);
                    if (sub == 3u) {
                        res0 = Grey(radial::svmRadialSegment(sides, {p.x, p.y}));
                    } else {
                        radial::float4 const o = radial::svmRadial(sub == 0u, sub == 1u, p0.z > 0.5f, sides, Saturate(num(2, p0.y)), {p.x, p.y});
                        res0 = sub == 0u ? Four({o.y, o.x, 0.0f}) : Grey(sub == 1u ? o.z : o.w);
                    }
                    break;
                }
                case SVM_GABOR_TEX:
                    res0 = Grey(Gabor(vec(0, hit.local), sub, num(1, p0.x), num(2, p0.y), num(3, p0.z), p0.w, p1.xyz()));
                    break;
                default: res0 = Grey(0.0f); break;
            }
            if (dst0 < kRegs) reg[dst0] = res0;
            if (dst1 < kRegs) reg[dst1] = res1;
            last = res0;
        }
        return last;
    }
};

}  // namespace rostrum_heights
