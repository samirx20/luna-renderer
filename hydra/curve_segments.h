// A prim's curves as the segments Luna draws (mesh.cpp HdRostrumRTCurves::Sync): cut from its points and widths, what is
// kept of them once the engine has them, and its primvars laid along them.
// Curves are independent: they are cut on every thread, a chunk of them at a time, and each chunk is packed as the engine
// keeps it before the thread cuts its next (rt_pack_curves), so a coat's segments never lie in memory together.
#pragma once

#include "mesh_weld.h"

#include <pxr/imaging/hd/basisCurvesTopology.h>
#include <pxr/imaging/hd/tokens.h>

#include <cfloat>

PXR_NAMESPACE_OPEN_SCOPE

// --- BasisCurves (hair / fur / strokes) as analytic curve segments (M5-B §4): HdBasisCurves topology ->
// RtCurveSegment (curves.slang GpuCurveSegment) ---
//
// The segments are all the engine gets: the path tracer traces them and the raster view draws them as camera-facing
// ribbons (raster.slang vsRibbon). A segment takes 80 bytes, where a triangle tube around it took over 500 here alone.
//
// Standard: USD BasisCurves (UsdGeomBasisCurves) and Cycles' / Embree's curve primitives. Segment counts per curve
// of n control vertices: linear nonperiodic n - 1, periodic n; cubic Bezier (vstep 3) nonperiodic (n - 4) / 3 + 1,
// periodic n / 3; B-spline / Catmull-Rom (vstep 1) nonperiodic n - 3, periodic n. Pinned B-spline / Catmull-Rom add
// one phantom point at each end, P(-1) = 2 P0 - P1 (Hydra's / USD's padding), so the curve starts at P0 and ends at
// P(n-1) for both bases: (n + 2) - 3 = n - 1 segments. Pinned Bezier / linear = nonperiodic. A cubic curve with too few
// points for one span is drawn as straight lines through them.
namespace rt_curves {

using rt_weld::InParts;
using rt_weld::Primvar;

// Per-control-vertex radius of curve `c` (vertices [first, first + n) of `points`): half the authored `widths`
// (>= 0, 0.004 m wide when unauthored). Interpolation: constant, uniform = per curve,
// vertex = per control vertex, varying = per segment end (one per span boundary), spread onto the control vertices.
inline void CurveRadii(Primvar const &widthsPv, int c, size_t first, int n, size_t varyingFirst, int nVarying,
                bool bezier, bool window, bool periodic, std::vector<float> &out)
{
    out.assign(size_t(n), 0.002f);
    auto rad = [](float w) { return std::max(w * 0.5f, 0.0f); };
    if (!widthsPv.value.IsHolding<VtFloatArray>()) return;
    VtFloatArray const &a = widthsPv.value.UncheckedGet<VtFloatArray>();
    auto at = [&](size_t i, float &w) {
        if (i >= a.size()) return false;
        w = a[i];
        return true;
    };
    if (widthsPv.interp == HdInterpolationVarying && nVarying > 0) {
        for (int j = 0; j < n; ++j) {
            float w = 0.004f;
            if (bezier) {
                // varying k sits on control vertex 3k; the inner control points interpolate between the two ends.
                int k = j / 3, f = j % 3;
                int k1 = periodic ? (k + 1) % nVarying : std::min(k + 1, nVarying - 1);
                float w0 = 0.004f, w1 = 0.004f;
                at(varyingFirst + size_t(std::min(k, nVarying - 1)), w0);
                at(varyingFirst + size_t(k1), w1);
                w = w0 + (w1 - w0) * (float(f) / 3.0f);
            } else if (periodic) {
                // linear: varying k = control vertex k; B-spline / Catmull-Rom: span k runs P(k+1) -> P(k+2), so
                // control vertex j carries varying j - 1 (wrapped).
                int k = window ? (j - 1 + nVarying) % nVarying : j % nVarying;
                at(varyingFirst + size_t(k), w);
            } else {
                // B-spline / Catmull-Rom nonperiodic: varying k sits on control vertex k + 1 (span k runs P(k+1) ->
                // P(k+2)); linear: varying k = control vertex k.
                int k = nVarying == n ? j : j - 1;
                at(varyingFirst + size_t(std::clamp(k, 0, nVarying - 1)), w);
            }
            out[size_t(j)] = rad(w);
        }
        return;
    }
    for (int j = 0; j < n; ++j) {
        float w = 0.004f;
        size_t i = widthsPv.interp == HdInterpolationConstant  ? 0
                 : widthsPv.interp == HdInterpolationUniform   ? size_t(c)
                                                               : first + size_t(j);
        at(i, w);
        out[size_t(j)] = rad(w);
    }
}

// How many segments a curve of `n` points gives, and how many varying values it has.
struct CurvePlan {
    int segments = 0;
    int varying = 0;     // one per span boundary (USD): segments + 1, or segments when periodic
    bool lines = false;  // too short for its basis: straight lines through its points
};

struct CurveShape {
    bool periodic = false, pinned = false, bezier = false, window = false;
    uint32_t basis = RT_CURVE_BASIS_LINEAR;

    explicit CurveShape(HdBasisCurvesTopology const &topo)
    {
        TfToken const wrap = topo.GetCurveWrap(), b = topo.GetCurveBasis();
        periodic = wrap == HdTokens->periodic;
        pinned = wrap == HdTokens->pinned;
        if (topo.GetCurveType() == HdTokens->cubic) {
            if (b == HdTokens->bezier) basis = RT_CURVE_BASIS_BEZIER;
            else if (b == HdTokens->bSpline) basis = RT_CURVE_BASIS_BSPLINE;
            else if (b == HdTokens->catmullRom) basis = RT_CURVE_BASIS_CATMULL_ROM;
            // an unknown cubic basis falls back to linear spans through the control points
        }
        bezier = basis == RT_CURVE_BASIS_BEZIER;
        window = basis == RT_CURVE_BASIS_BSPLINE || basis == RT_CURVE_BASIS_CATMULL_ROM;
    }

    CurvePlan Plan(int n) const
    {
        CurvePlan p;
        if (n < 2) return p;
        if (bezier) p.segments = periodic ? n / 3 : (n >= 4 ? (n - 4) / 3 + 1 : 0);
        else if (window) p.segments = periodic ? n : (pinned ? n - 1 : std::max(n - 3, 0));
        else p.segments = periodic ? n : n - 1;
        p.varying = periodic ? p.segments : (p.segments > 0 ? p.segments + 1 : 0);
        p.lines = p.segments <= 0;
        if (p.lines) p.segments = periodic ? n : n - 1;
        return p;
    }
};

constexpr size_t kCurveChunk = 512;

// Where a chunk of kCurveChunk curves begins: its first point, varying value and segment.
struct CurveStart {
    size_t point = 0, varying = 0, segment = 0;
};

// Each chunk's start, and after the last what there is in all. (Every segment counted as drawn: CutCurveChunk.)
inline std::vector<CurveStart> CurveStarts(CurveShape const &shape, VtIntArray const &counts, size_t pointCount)
{
    std::vector<CurveStart> starts;
    starts.reserve(counts.size() / kCurveChunk + 2);
    CurveStart at;
    for (size_t c = 0; c < counts.size(); ++c) {
        if (c % kCurveChunk == 0) starts.push_back(at);
        int const n = counts.cdata()[c];
        CurvePlan const plan = shape.Plan(n);
        if (n >= 2 && at.point + size_t(n) <= pointCount) at.segment += size_t(plan.segments);
        at.point += size_t(std::max(n, 0));
        at.varying += size_t(plan.varying);
    }
    starts.push_back(at);
    return starts;
}

// `each(curve, points, plan, first point, first varying value)` for the curves of a chunk.
template <class Each>
void EachCurve(CurveShape const &shape, VtIntArray const &counts, std::vector<CurveStart> const &starts, size_t chunk, Each const &each)
{
    size_t point = starts[chunk].point, varying = starts[chunk].varying;
    size_t const end = std::min(counts.size(), (chunk + 1) * kCurveChunk);
    for (size_t c = chunk * kCurveChunk; c < end; ++c) {
        int const n = counts.cdata()[c];
        CurvePlan const plan = shape.Plan(n);
        each(c, n, plan, point, varying);
        point += size_t(std::max(n, 0));
        varying += size_t(plan.varying);
    }
}

// What a segment was cut from, for the curves' own primvars.
struct CurveSegSrc {
    uint32_t curve = 0;
    uint32_t strand = 0;  // which of the curves with a segment
    uint32_t p0 = 0, p1 = 0;
    uint32_t v0 = 0, v1 = 0;
};
using CurveSources = std::vector<CurveSegSrc, RtNoInit<CurveSegSrc>>;
static_assert(std::is_trivially_copyable_v<CurveSegSrc>);

// A thread's own lists, for the chunk it cuts now.
struct CurveRoom {
    RtCurveSegments segments;
    std::vector<float> radii;
    std::vector<GfVec4f> points;    // a curve's control points, radius in w (pinned phantoms included)
    std::vector<uint32_t> colours;  // theirs (RtPackVertexColor; the phantoms take their end's)
};

// The analytic segments of the curves of a chunk (object space, radius in w), each with the strand parameter at its ends and
// the strand's colour there: `colour(curve, its first point, points, which of them, its first varying value, how many)`.
// Their strands are numbered from the chunk's first. `sources`: each one's, its strand numbered so too. `missed`: the curves
// that have no segment.
template <class Colour>
void CutCurveChunk(CurveShape const &shape, VtIntArray const &counts, std::vector<CurveStart> const &starts, size_t chunk,
                   VtVec3fArray const &pointArray, Primvar const &widthsPv, bool ribbon, Colour const &colour, CurveRoom &room,
                   CurveSources *sources, std::vector<uint32_t> &missed)
{
    GfVec3f const *const points = pointArray.cdata();
    size_t const pointCount = pointArray.size();
    bool const periodic = shape.periodic, pinned = shape.pinned;
    uint32_t const flags = ribbon ? RT_CURVE_SHAPE_RIBBON : RT_CURVE_SHAPE_ROUND;
    std::vector<float> &radii = room.radii;
    std::vector<GfVec4f> &cv = room.points;
    std::vector<uint32_t> &cc = room.colours;
    RtCurveSegments &out = room.segments;
    out.clear();
    out.reserve(starts[chunk + 1].segment - starts[chunk].segment);
    uint32_t strand = 0;
    EachCurve(shape, counts, starts, chunk, [&](size_t c, int n, CurvePlan const &plan, size_t pIdx, size_t vIdx) {
        size_t const before = out.size();
        if (n < 2 || pIdx + size_t(n) > pointCount) {
            missed.push_back(uint32_t(c));
            return;
        }
        int const segs = plan.segments, nVarying = plan.varying;
        bool const bezier = shape.bezier && !plan.lines;
        bool const window = shape.window && !plan.lines;
        uint32_t const basisType = plan.lines ? uint32_t(RT_CURVE_BASIS_LINEAR) : shape.basis;
        CurveRadii(widthsPv, int(c), pIdx, n, vIdx, nVarying, bezier, window, periodic, radii);
        cv.clear();
        cc.clear();
        auto push = [&](GfVec3f const &p, float r, uint32_t col) {
            cv.emplace_back(p[0], p[1], p[2], r);
            cc.push_back(col);
        };
        auto at = [&](int j) { return colour(c, pIdx, n, j, vIdx, nVarying); };
        if (window && pinned) push(points[pIdx] * 2.0f - points[pIdx + 1], radii[0] * 2.0f - radii[1], at(0));
        for (int j = 0; j < n; ++j) push(points[pIdx + size_t(j)], radii[size_t(j)], at(j));
        if (window && pinned) {
            size_t const last = pIdx + size_t(n) - 1;
            push(points[last] * 2.0f - points[last - 1], radii[size_t(n) - 1] * 2.0f - radii[size_t(n) - 2], at(n - 1));
        }
        int const m = int(cv.size());

        for (int s = 0; s < segs; ++s) {
            RtCurveSegment g;
            g.basisStrand = basisType | (strand << 2);
            g.flags = RtPackCurveFlags(flags, float(s) / float(segs), float(s + 1) / float(segs));
            int const start = bezier ? s * 3 : s;
            // the segment's ends among the control points: a Bezier span's first and last, a B-spline / Catmull-Rom
            // window's middle two, a linear span's two
            int const e0 = window ? start + 1 : start;
            int const e1 = bezier ? start + 3 : start + 1 + (window ? 1 : 0);
            g.color0 = cc[size_t(e0 % m)];
            g.color1 = cc[size_t(e1 % m)];
            int const nCtl = basisType == RT_CURVE_BASIS_LINEAR ? 2 : 4;
            bool degenerate = true;
            for (int k = 0; k < 4; ++k) {
                int const ki = std::min(k, nCtl - 1);  // linear: p[2] = p[3] = p[1]
                GfVec4f const &q = cv[size_t((start + ki) % m)];
                g.p[k][0] = q[0];
                g.p[k][1] = q[1];
                g.p[k][2] = q[2];
                g.p[k][3] = q[3];
                GfVec3f const d0(g.p[0][0], g.p[0][1], g.p[0][2]);
                if (k > 0 && (GfVec3f(q[0], q[1], q[2]) - d0).GetLength() >= 1e-6f) degenerate = false;
            }
            if (degenerate) continue;  // every control point on one spot: nothing to draw or hit
            out.push_back(g);
            if (sources) {
                auto mapPt = [&](int ce) -> uint32_t {
                    int ci = ce % m;
                    if (window && pinned) ci = std::clamp(ci - 1, 0, n - 1);
                    else ci = std::clamp(ci, 0, n - 1);
                    return uint32_t(pIdx + size_t(ci));
                };
                uint32_t const sv0 = nVarying > 0 ? uint32_t(vIdx + size_t(s % nVarying)) : uint32_t(vIdx);
                uint32_t const sv1 =
                    nVarying > 0 ? uint32_t(vIdx + size_t(periodic ? ((s + 1) % nVarying) : std::min(s + 1, nVarying - 1)))
                                 : uint32_t(vIdx);
                sources->push_back({uint32_t(c), strand, mapPt(e0), mapPt(e1), sv0, sv1});
            }
        }
        if (out.size() > before) ++strand;
        else missed.push_back(uint32_t(c));
    });
}

inline uint64_t StrandsMix(uint64_t h, void const *data, size_t bytes)
{
    unsigned char const *p = static_cast<unsigned char const *>(data);
    for (size_t i = 0; i + 8 <= bytes; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 32;
    }
    return h;
}

// What stays of a chunk's strands once their segments are gone.
struct CurveChunkFacts {
    uint32_t count = 0, strands = 0;
    uint64_t order = 0, all = 0;
    float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};

    CurveChunkFacts() = default;
    explicit CurveChunkFacts(RtCurveSegments const &segs) : count(uint32_t(segs.size()))
    {
        static_assert(offsetof(RtCurveSegment, flags) == offsetof(RtCurveSegment, basisStrand) + 4);
        if (segs.empty()) return;
        strands = (segs.back().basisStrand >> 2) + 1;
        for (RtCurveSegment const &g : segs) {
            order = StrandsMix(order, &g.basisStrand, 8);
            all = StrandsMix(all, &g, sizeof(g));
            // the control points with their radii (a B-spline's or Catmull-Rom's span is its middle two)
            uint32_t const basis = g.basisStrand & 3u;
            bool const spline = basis == RT_CURVE_BASIS_BSPLINE || basis == RT_CURVE_BASIS_CATMULL_ROM;
            for (int p = spline ? 1 : 0; p < (spline ? 3 : 4); ++p) {
                for (int c = 0; c < 3; ++c) {
                    lo[c] = std::min(lo[c], g.p[p][c] - g.p[p][3]);
                    hi[c] = std::max(hi[c], g.p[p][c] + g.p[p][3]);
                }
            }
        }
    }
};

// Those of all the chunks (all of RtStrands but `version`). A chunk is as many curves whatever the threads: the same
// segments, the same hashes.
inline RtStrands StrandsOf(std::vector<CurveChunkFacts> const &chunks)
{
    RtStrands s;
    CurveChunkFacts sum;
    for (CurveChunkFacts const &k : chunks) {
        s.count += k.count;
        uint64_t const drew[2] = {k.count, k.strands};
        s.order = StrandsMix(StrandsMix(s.order, drew, 16), &k.order, 8);
        s.all = StrandsMix(StrandsMix(s.all, drew, 16), &k.all, 8);
        for (int c = 0; c < 3; ++c) {
            sum.lo[c] = std::min(sum.lo[c], k.lo[c]);
            sum.hi[c] = std::max(sum.hi[c], k.hi[c]);
        }
    }
    if (s.count > 0)
        for (int c = 0; c < 3; ++c) s.box[c] = sum.lo[c], s.box[3 + c] = sum.hi[c];
    return s;
}

// A primvar of the curves, laid along their segments (RT_PRIMVAR_CURVE_*): a uniform one a value a strand; the others
// one at each segment's start and the strand's end. Only the floats it has, filled up with 0 to a whole float4.
inline std::vector<float> LayCurvePrimvar(CurveSources const &sources, size_t strands, rt_weld::RawCustomPrimvar const &rp)
{
    bool const uniform = rp.interp == HdInterpolationUniform, varying = rp.interp == HdInterpolationVarying;
    size_t const comps = rp.components, rawCount = rp.rawF4.size() / 4;
    std::vector<float> laid((((uniform ? 0 : sources.size()) + strands) * comps + 3) & ~size_t(3), 0.0f);
    auto put = [&](size_t to, uint32_t i) {
        float const *const from = rp.rawF4.data() + (i < rawCount ? size_t(i) : 0) * 4;
        std::copy(from, from + comps, laid.data() + to * comps);
    };
    InParts(sources.size(), 16384, [&](size_t from, size_t to) {
        for (size_t s = from; s < to; ++s) {
            CurveSegSrc const &ss = sources[s];
            size_t const strand = ss.strand;
            if (uniform) {
                if (s == 0 || sources[s - 1].curve != ss.curve) put(strand, ss.curve);
                continue;
            }
            put(s + strand, varying ? ss.v0 : ss.p0);
            if (s + 1 == sources.size() || sources[s + 1].curve != ss.curve) put(s + strand + 1, varying ? ss.v1 : ss.p1);
        }
    });
    return laid;
}

}  // namespace rt_curves

PXR_NAMESPACE_CLOSE_SCOPE
