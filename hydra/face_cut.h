// A face in triangles: what Luna draws it as (mesh_source.h) and what copies stand on (core/src/copies.cpp).
#pragma once

#include <pxr/base/gf/vec2d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/pxr.h>

#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

PXR_NAMESPACE_OPEN_SCOPE

namespace rt_source {

// A face's triangles, as places among its `n` corners (`c`, all of them good): the fan from its first corner where that
// lies on the face, else (an L, a gear's end: the fan would cover the notch) cut an ear at a time.
class FaceCutter {
public:
    std::vector<int> const &Cut(GfVec3f const *P, int const *c, int n)
    {
        _tris.clear();
        if (n < 3) return _tris;
        for (int j = 1; j + 1 < n; ++j) _tris.insert(_tris.end(), {0, j, j + 1});
        if (n == 3) return _tris;
        GfVec3f up(0);
        auto const across = [&](int j) { return GfCross(P[c[j]] - P[c[0]], P[c[j + 1]] - P[c[0]]); };
        for (int j = 1; j + 1 < n; ++j) up += across(j);
        float const tiny = 1e-6f * GfDot(up, up);
        bool lies = true;
        for (int j = 1; lies && j + 1 < n; ++j) lies = GfDot(across(j), up) >= -tiny;
        if (!lies && Ears(P, c, n, up)) std::swap(_tris, _ears);
        return _tris;
    }

private:
    // Looked at along the axis the face looks along most, anticlockwise. False: it crosses itself, and has no such triangles.
    bool Ears(GfVec3f const *P, int const *c, int n, GfVec3f const &up)
    {
        int axis = 0;
        for (int k = 1; k < 3; ++k) if (std::abs(up[k]) > std::abs(up[axis])) axis = k;
        int const x = (axis + (up[axis] > 0 ? 1 : 2)) % 3, y = (axis + (up[axis] > 0 ? 2 : 1)) % 3;
        _flat.clear();
        _ring.clear();
        for (int i = 0; i < n; ++i) {
            _flat.emplace_back(double(P[c[i]][x]) - P[c[0]][x], double(P[c[i]][y]) - P[c[0]][y]);
            _ring.push_back(i);
        }
        auto const area = [&](int a, int b, int d) {
            GfVec2d const u = _flat[b] - _flat[a], v = _flat[d] - _flat[a];
            return u[0] * v[1] - u[1] * v[0];
        };
        double const none = 1e-9 * std::abs(double(up[axis]));
        auto const ear = [&](size_t i, bool straight) {
            size_t const m = _ring.size();
            int const a = _ring[(i + m - 1) % m], b = _ring[i], d = _ring[(i + 1) % m];
            double const size = area(a, b, d);
            if (straight ? std::abs(size) > none : size <= none) return false;
            if (straight) return true;  // (a corner on a straight edge: nothing is covered)
            for (int o : _ring) {
                if (o == a || o == b || o == d || _flat[o] == _flat[a] || _flat[o] == _flat[b] || _flat[o] == _flat[d]) continue;
                if (area(a, b, o) >= 0 && area(b, d, o) >= 0 && area(d, a, o) >= 0) return false;
            }
            return true;
        };
        _ears.clear();
        for (size_t at = 0; _ring.size() > 3;) {
            size_t const m = _ring.size();
            size_t found = m;
            for (bool straight : {false, true})
                for (size_t i = 0; found == m && i < m; ++i)
                    if (ear((at + i) % m, straight)) found = (at + i) % m;
            if (found == m) return false;
            _ears.insert(_ears.end(), {_ring[(found + m - 1) % m], _ring[found], _ring[(found + 1) % m]});
            _ring.erase(_ring.begin() + ptrdiff_t(found));
            at = found % _ring.size();
        }
        _ears.insert(_ears.end(), _ring.begin(), _ring.end());
        return true;
    }

    std::vector<int> _tris, _ears, _ring;
    std::vector<GfVec2d> _flat;
};

}  // namespace rt_source

PXR_NAMESPACE_CLOSE_SCOPE
