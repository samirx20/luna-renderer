// A prim's curves as the segments Luna draws (mesh.cpp HdRostrumRTCurves::Sync): cut from its points and widths, what is
// kept of them once the engine has them, and its primvars laid along them. Its own header: a core test
// (core/tests/first_draw_test.cpp) holds it to the plain loops it was.
// Curves are independent: they are cut on every thread, a chunk of them at a time, each at the place it was counted to.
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

// Where a chunk of kCurveChunk curves begins: its first point, varying value, segment and strand.
struct CurveStart {
    size_t point = 0, varying = 0, segment = 0;
    uint32_t strand = 0;
};

// Each chunk's start, and after the last what there is in all. (Every segment counted as drawn: ExtractCurveSegments.)
inline std::vector<CurveStart> CurveStarts(CurveShape const &shape, VtIntArray const &counts, size_t pointCount)
{
    std::vector<CurveStart> starts;
    starts.reserve(counts.size() / kCurveChunk + 2);
    CurveStart at;
    for (size_t c = 0; c < counts.size(); ++c) {
        if (c % kCurveChunk == 0) starts.push_back(at);
        int const n = counts.cdata()[c];
        CurvePlan const plan = shape.Plan(n);
        if (n >= 2 && at.point + size_t(n) <= pointCount) {
            at.segment += size_t(plan.segments);
            ++at.strand;
        }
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
    uint32_t p0 = 0, p1 = 0;
    uint32_t v0 = 0, v1 = 0;
};
using CurveSources = std::vector<CurveSegSrc, RtNoInit<CurveSegSrc>>;
static_assert(std::is_trivially_copyable_v<CurveSegSrc>);

// The analytic segments of every curve in `topo` (object space, radius in w), each with the strand parameter at its ends
// and, with `pointColours` (one per point of `points`), the strand's colour there. Optionally each one's source.
inline void ExtractCurveSegments(HdBasisCurvesTopology const &topo, VtVec3fArray const &pointArray, Primvar const &widthsPv,
                                 bool ribbon, std::vector<GfVec3f> const *pointColours, RtCurveSegments &out,
                                 CurveSources *outSrc = nullptr)
{
    VtIntArray const &counts = topo.GetCurveVertexCounts();
    CurveShape const shape(topo);
    GfVec3f const *const points = pointArray.cdata();
    size_t const pointCount = pointArray.size();
    bool const periodic = shape.periodic, pinned = shape.pinned;
    uint32_t const flags = ribbon ? RT_CURVE_SHAPE_RIBBON : RT_CURVE_SHAPE_ROUND;
    bool const coloured = pointColours && pointColours->size() == pointCount;
    auto packed = [&](size_t i) -> uint32_t {
        if (!coloured) return 0xFFFFFFFFu;
        GfVec3f const &c = (*pointColours)[i];
        float const rgba[4] = {c[0], c[1], c[2], 1.0f};
        return RtPackVertexColor(rgba);
    };
    std::vector<CurveStart> const starts = CurveStarts(shape, counts, pointCount);
    size_t const chunks = starts.size() - 1;
    out.resize(starts.back().segment);
    if (outSrc) outSrc->resize(starts.back().segment);
    // what each chunk drew: fewer than counted where a segment has no length
    std::vector<CurveStart> drew(chunks);
    auto cut = [&](size_t chunk, std::vector<float> &radii, std::vector<GfVec4f> &cv, std::vector<uint32_t> &cc) {
        size_t to = starts[chunk].segment;
        uint32_t strand = starts[chunk].strand;  // the curves with a segment so far
        EachCurve(shape, counts, starts, chunk, [&](size_t c, int n, CurvePlan const &plan, size_t pIdx, size_t vIdx) {
            if (n < 2 || pIdx + size_t(n) > pointCount) return;
            size_t const before = to;
            int const segs = plan.segments, nVarying = plan.varying;
            bool const bezier = shape.bezier && !plan.lines;
            bool const window = shape.window && !plan.lines;
            uint32_t const basisType = plan.lines ? uint32_t(RT_CURVE_BASIS_LINEAR) : shape.basis;
            CurveRadii(widthsPv, int(c), pIdx, n, vIdx, nVarying, bezier, window, periodic, radii);
            cv.clear();  // this curve's control points, radius in w (pinned phantoms included)
            cc.clear();  // their colours (RtPackVertexColor; the phantoms take their end's)
            auto push = [&](GfVec3f const &p, float r, uint32_t col) {
                cv.emplace_back(p[0], p[1], p[2], r);
                cc.push_back(col);
            };
            if (window && pinned) push(points[pIdx] * 2.0f - points[pIdx + 1], radii[0] * 2.0f - radii[1], packed(pIdx));
            for (int j = 0; j < n; ++j) push(points[pIdx + size_t(j)], radii[size_t(j)], packed(pIdx + size_t(j)));
            if (window && pinned) {
                size_t const last = pIdx + size_t(n) - 1;
                push(points[last] * 2.0f - points[last - 1], radii[size_t(n) - 1] * 2.0f - radii[size_t(n) - 2], packed(last));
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
                out[to] = g;
                if (outSrc) {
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
                    (*outSrc)[to] = {uint32_t(c), mapPt(e0), mapPt(e1), sv0, sv1};
                }
                ++to;
            }
            if (to > before) ++strand;
        });
        drew[chunk].segment = to - starts[chunk].segment;
        drew[chunk].strand = strand - starts[chunk].strand;
    };
    InParts(chunks, 1, [&](size_t from, size_t to) {
        std::vector<float> radii;
        std::vector<GfVec4f> cv;
        std::vector<uint32_t> cc;
        for (size_t chunk = from; chunk < to; ++chunk) cut(chunk, radii, cv, cc);
    });
    // the gaps closed, and the strands after them numbered again
    size_t segment = 0;
    uint32_t strand = 0;
    for (size_t chunk = 0; chunk < chunks; ++chunk) {
        size_t const at = starts[chunk].segment, count = drew[chunk].segment;
        if (uint32_t const off = (strand - starts[chunk].strand) << 2)
            for (size_t s = at; s < at + count; ++s) out[s].basisStrand += off;
        if (at != segment) {
            std::copy(out.begin() + at, out.begin() + at + count, out.begin() + segment);
            if (outSrc) std::copy(outSrc->begin() + at, outSrc->begin() + at + count, outSrc->begin() + segment);
        }
        segment += count;
        strand += drew[chunk].strand;
    }
    out.resize(segment);
    if (outSrc) outSrc->resize(segment);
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

// What stays of the strands once their segments are gone (all but `version` and `colours`). The hashes are of the
// segments in blocks, one size whatever the threads: the same segments, the same hashes.
inline RtStrands StrandsOf(RtCurveSegments const &segs)
{
    static_assert(offsetof(RtCurveSegment, flags) == offsetof(RtCurveSegment, basisStrand) + 4);
    constexpr size_t kBlock = 4096;
    RtStrands s;
    s.count = uint32_t(segs.size());
    if (segs.empty()) return s;
    s.ribbon = (segs.front().flags & 1u) == RT_CURVE_SHAPE_RIBBON;
    struct Block {
        uint64_t order = 0, all = 0;
        bool white = true;
        float lo[3] = {FLT_MAX, FLT_MAX, FLT_MAX}, hi[3] = {-FLT_MAX, -FLT_MAX, -FLT_MAX};
    };
    std::vector<Block> blocks((segs.size() + kBlock - 1) / kBlock);
    InParts(blocks.size(), 4, [&](size_t from, size_t to) {
        for (size_t b = from; b < to; ++b) {
            Block k;
            size_t const end = std::min(segs.size(), (b + 1) * kBlock);
            for (size_t i = b * kBlock; i < end; ++i) {
                RtCurveSegment const &g = segs[i];
                k.order = StrandsMix(k.order, &g.basisStrand, 8);
                k.all = StrandsMix(k.all, &g, sizeof(g));
                k.white = k.white && g.color0 == 0xFFFFFFFFu && g.color1 == 0xFFFFFFFFu;
                // the control points with their radii (a B-spline's or Catmull-Rom's span is its middle two)
                uint32_t const basis = g.basisStrand & 3u;
                bool const spline = basis == RT_CURVE_BASIS_BSPLINE || basis == RT_CURVE_BASIS_CATMULL_ROM;
                for (int p = spline ? 1 : 0; p < (spline ? 3 : 4); ++p) {
                    for (int c = 0; c < 3; ++c) {
                        k.lo[c] = std::min(k.lo[c], g.p[p][c] - g.p[p][3]);
                        k.hi[c] = std::max(k.hi[c], g.p[p][c] + g.p[p][3]);
                    }
                }
            }
            blocks[b] = k;
        }
    });
    s.order = s.all = segs.size();
    Block sum;
    for (Block const &k : blocks) {
        s.order = StrandsMix(s.order, &k.order, 8);
        s.all = StrandsMix(s.all, &k.all, 8);
        s.white = s.white && k.white;
        for (int c = 0; c < 3; ++c) {
            sum.lo[c] = std::min(sum.lo[c], k.lo[c]);
            sum.hi[c] = std::max(sum.hi[c], k.hi[c]);
        }
    }
    for (int c = 0; c < 3; ++c) s.box[c] = sum.lo[c], s.box[3 + c] = sum.hi[c];
    return s;
}

// A primvar of the curves, laid along their segments (RT_PRIMVAR_CURVE_*): a uniform one a value a strand; the others
// one at each segment's start and the strand's end. Only the floats it has, filled up with 0 to a whole float4.
inline std::vector<float> LayCurvePrimvar(RtCurveSegments const &segs, CurveSources const &sources, size_t strands,
                                          rt_weld::RawCustomPrimvar const &rp)
{
    bool const uniform = rp.interp == HdInterpolationUniform, varying = rp.interp == HdInterpolationVarying;
    size_t const comps = rp.components, rawCount = rp.rawF4.size() / 4;
    std::vector<float> laid((((uniform ? 0 : segs.size()) + strands) * comps + 3) & ~size_t(3), 0.0f);
    auto put = [&](size_t to, uint32_t i) {
        float const *const from = rp.rawF4.data() + (i < rawCount ? size_t(i) : 0) * 4;
        std::copy(from, from + comps, laid.data() + to * comps);
    };
    InParts(segs.size(), 16384, [&](size_t from, size_t to) {
        for (size_t s = from; s < to; ++s) {
            CurveSegSrc const &ss = sources[s];
            size_t const strand = segs[s].basisStrand >> 2;
            if (uniform) {
                if (s == 0 || sources[s - 1].curve != ss.curve) put(strand, ss.curve);
                continue;
            }
            put(s + strand, varying ? ss.v0 : ss.p0);
            if (s + 1 == segs.size() || sources[s + 1].curve != ss.curve) put(s + strand + 1, varying ? ss.v1 : ss.p1);
        }
    });
    return laid;
}

}  // namespace rt_curves

PXR_NAMESPACE_CLOSE_SCOPE
