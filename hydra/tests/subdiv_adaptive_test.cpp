// Unit tests for subdiv_adaptive.h (Luna v3 M5-B §3 camera-adaptive Catmull-Clark dicing). Standalone: no USD, no
// Vulkan, no OpenSubdiv.
//   cl /std:c++17 /EHsc /O2 /I.. subdiv_adaptive_test.cpp && subdiv_adaptive_test.exe   (or the HDRT_BUILD_TESTS target)
//
// Fixtures: a unit cube (edge 1, centred on the origin, counter-clockwise faces seen from outside) and a square
// pyramid (one quad + four triangles). Camera: perspective, looking down -Z from (0, 0, eyeZ), 60 degree vertical
// field of view on a 1080 px tall image.
#include "subdiv_adaptive.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace rostrum_subdiv;

static int g_fail = 0;
#define CHECK(c)                                                                      \
    do {                                                                              \
        if (!(c)) {                                                                   \
            std::fprintf(stderr, "%s:%d CHECK failed: %s\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                                 \
        }                                                                             \
    } while (0)

static float const kPi = 3.14159265358979f;
static float const kHalf = 0.5f;                       // cube half edge
static float const kCubeRadius = 0.8660254f;           // half diagonal: the cube's bounding sphere

// ---- fixtures

static ControlMesh Cube(Vec3 off = Vec3{})
{
    float const h = kHalf;
    ControlMesh m;
    m.positions = {{-h, -h, -h}, {h, -h, -h}, {h, h, -h}, {-h, h, -h},
                   {-h, -h, h},  {h, -h, h},  {h, h, h},  {-h, h, h}};
    for (auto &p : m.positions) p = p + off;
    m.faceVertexCounts = {4, 4, 4, 4, 4, 4};
    m.faceVertexIndices = {0, 3, 2, 1,   // -Z
                           4, 5, 6, 7,   // +Z
                           0, 1, 5, 4,   // -Y
                           3, 7, 6, 2,   // +Y
                           0, 4, 7, 3,   // -X
                           1, 2, 6, 5};  // +X
    return m;
}

// Every cube edge as one 2-vertex crease of `sharpness`.
static void CreaseAllEdges(ControlMesh &m, float sharpness)
{
    std::set<std::pair<int, int>> edges;
    size_t off = 0;
    for (int n : m.faceVertexCounts) {
        for (int i = 0; i < n; ++i) {
            int a = m.faceVertexIndices[off + size_t(i)], b = m.faceVertexIndices[off + size_t((i + 1) % n)];
            edges.insert({std::min(a, b), std::max(a, b)});
        }
        off += size_t(n);
    }
    for (auto const &e : edges) {
        m.creaseIndices.push_back(e.first);
        m.creaseIndices.push_back(e.second);
        m.creaseLengths.push_back(2);
        m.creaseSharpnesses.push_back(sharpness);
    }
}

// Face f its own UV chart, u in [f / F, (f + 1) / F], v in [0, 1] (F faces): every cube edge is a UV seam, every
// cube corner carries three UVs.
static void SeamUVs(ControlMesh &m)
{
    m.faceVaryingUV.clear();
    float const F = float(m.faceVertexCounts.size());
    float f = 0.0f;
    for (int n : m.faceVertexCounts) {
        Vec2 const quad[4] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        for (int i = 0; i < n; ++i) m.faceVaryingUV.push_back(Vec2{(f + quad[i % 4].x) / F, quad[i % 4].y});
        f += 1.0f;
    }
}

static ControlMesh Pyramid()
{
    float const h = kHalf;
    ControlMesh m;
    m.positions = {{-h, 0, -h}, {h, 0, -h}, {h, 0, h}, {-h, 0, h}, {0, 1, 0}};
    m.faceVertexCounts = {4, 3, 3, 3, 3};
    m.faceVertexIndices = {0, 1, 2, 3, 0, 4, 1, 1, 4, 2, 2, 4, 3, 3, 4, 0};
    return m;
}

// Perspective camera at (0, 0, eyeZ) looking down -Z. clip = M * (x, y, z, 1): x' = f x, y' = f y, w = eyeZ - z.
static DiceCamera Cam(float eyeZ, bool frustum = true)
{
    DiceCamera c;
    c.eye = Vec3{0.0f, 0.0f, eyeZ};
    float const fov = kPi / 3.0f;
    float const f = 1.0f / std::tan(fov * 0.5f);
    c.worldToClip = {f, 0, 0, 0,    //
                     0, f, 0, 0,    //
                     0, 0, -1, 0,   // depth: unused by the dicing
                     0, 0, -1, eyeZ};
    c.hasFrustum = frustum;
    c.pixelsPerRadian = 1080.0f / fov;
    return c;
}

static DicedMesh Dice(ControlMesh const &m, DiceCamera const &c, DiceSettings const &s = DiceSettings{})
{
    DicedMesh d;
    std::string err;
    bool ok = DiceAdaptive(m, c, s, d, &err);
    if (!ok) std::fprintf(stderr, "DiceAdaptive failed: %s\n", err.c_str());
    CHECK(ok);
    CHECK(d.indices.size() % 3 == 0);
    CHECK(d.faceOfTri.size() * 3 == d.indices.size());
    CHECK(d.stats.triangles == d.faceOfTri.size());
    CHECK(d.stats.vertices == d.positions.size());
    CHECK(d.normals.size() == d.positions.size());
    return d;
}

// ---- checks

static uint32_t FBits(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u == 0x80000000u ? 0u : u;
}

struct Manifold {
    size_t V = 0, E = 0, F = 0;
    size_t badEdges = 0;        // undirected edges not shared by exactly 2 triangles
    size_t badDirected = 0;     // directed edges used twice / without their opposite (inconsistent winding)
    size_t degenerate = 0;      // triangles with two identical corners
    double volume = 0.0;        // signed (> 0: counter-clockwise outward)
};

// byPosition: weld vertices by exact position bits first (UV seams split vertices on purpose; the geometry must still
// be closed). Otherwise use the output indices as they are.
static Manifold CheckManifold(DicedMesh const &d, bool byPosition)
{
    Manifold r;
    std::vector<uint32_t> id(d.positions.size());
    if (byPosition) {
        std::map<std::array<uint32_t, 3>, uint32_t> weld;
        for (size_t i = 0; i < d.positions.size(); ++i) {
            std::array<uint32_t, 3> k = {FBits(d.positions[i].x), FBits(d.positions[i].y), FBits(d.positions[i].z)};
            auto it = weld.emplace(k, uint32_t(weld.size())).first;
            id[i] = it->second;
        }
        r.V = weld.size();
    } else {
        for (size_t i = 0; i < id.size(); ++i) id[i] = uint32_t(i);
        r.V = id.size();
    }
    std::map<std::pair<uint32_t, uint32_t>, int> directed, undirected;
    size_t nt = d.indices.size() / 3;
    r.F = nt;
    for (size_t t = 0; t < nt; ++t) {
        uint32_t v[3] = {id[d.indices[t * 3]], id[d.indices[t * 3 + 1]], id[d.indices[t * 3 + 2]]};
        if (v[0] == v[1] || v[1] == v[2] || v[2] == v[0]) ++r.degenerate;
        for (int k = 0; k < 3; ++k) {
            uint32_t a = v[k], b = v[(k + 1) % 3];
            ++directed[{a, b}];
            ++undirected[{std::min(a, b), std::max(a, b)}];
        }
        Vec3 p0 = d.positions[d.indices[t * 3]], p1 = d.positions[d.indices[t * 3 + 1]],
             p2 = d.positions[d.indices[t * 3 + 2]];
        r.volume += double(Dot(p0, Cross(p1, p2))) / 6.0;
    }
    r.E = undirected.size();
    for (auto const &e : undirected)
        if (e.second != 2) ++r.badEdges;
    for (auto const &e : directed) {
        auto opp = directed.find({e.first.second, e.first.first});
        if (e.second != 1 || opp == directed.end() || opp->second != 1) ++r.badDirected;
    }
    return r;
}

static void CheckClosedSphere(DicedMesh const &d, bool byPosition)
{
    Manifold m = CheckManifold(d, byPosition);
    CHECK(m.F > 0);
    CHECK(m.badEdges == 0);     // watertight: every edge shared by exactly 2 triangles (no cracks, no T-junctions)
    CHECK(m.badDirected == 0);  // consistently wound
    CHECK(m.degenerate == 0);
    CHECK(long(m.V) - long(m.E) + long(m.F) == 2);  // genus 0, one shell
    CHECK(m.volume > 0.0);      // counter-clockwise outward kept
    if (m.badEdges || m.badDirected || m.degenerate)
        std::fprintf(stderr, "  V %zu E %zu F %zu badEdges %zu badDirected %zu degenerate %zu\n", m.V, m.E, m.F,
                     m.badEdges, m.badDirected, m.degenerate);
}

static void CheckNormals(DicedMesh const &d, Vec3 centre = Vec3{})
{
    size_t bad = 0, inward = 0;
    for (size_t i = 0; i < d.normals.size(); ++i) {
        Vec3 n = d.normals[i];
        float l = Length(n);
        if (!std::isfinite(n.x) || !std::isfinite(n.y) || !std::isfinite(n.z) || std::fabs(l - 1.0f) > 1e-3f) ++bad;
        if (Dot(n, d.positions[i] - centre) <= 0.0f) ++inward;
    }
    CHECK(bad == 0);
    CHECK(inward == 0);  // convex closed shape around `centre`: every normal points away from it
}

static void CheckFaceOfTri(DicedMesh const &d, size_t numControlFaces)
{
    std::vector<size_t> perFace(numControlFaces, 0);
    size_t bad = 0;
    for (uint32_t f : d.faceOfTri) {
        if (f >= numControlFaces) ++bad;
        else ++perFace[f];
    }
    CHECK(bad == 0);
    for (size_t f = 0; f < numControlFaces; ++f) CHECK(perFace[f] > 0);  // every control face is drawn
}

// Distance from p to the nearest output vertex.
static float NearestVertex(DicedMesh const &d, Vec3 p)
{
    float best = 1e30f;
    for (Vec3 const &q : d.positions) best = std::min(best, Length(q - p));
    return best;
}

// ---- tests

// 1. Smooth unit cube: closed, watertight, consistently wound, finite outward normals, inside the bounding sphere.
static void TestSmoothCube()
{
    ControlMesh m = Cube();
    DicedMesh d = Dice(m, Cam(4.0f));
    CHECK(d.uvs.empty());
    CHECK(!d.stats.capped);
    CHECK(d.stats.baseLevels >= 1);
    CheckClosedSphere(d, false);  // no UVs: the output indices themselves are shared
    CheckClosedSphere(d, true);
    CheckNormals(d);
    size_t outside = 0;
    float rMin = 1e30f;
    for (Vec3 const &p : d.positions) {
        float r = Length(p);
        if (!(r <= kCubeRadius + 1e-4f)) ++outside;
        rMin = std::min(rMin, r);
    }
    CHECK(outside == 0);
    CHECK(rMin > 0.25f);  // a rounded shell, not collapsed onto the centre
    std::printf("smooth cube: %zu tris, %zu verts, %d base levels\n", d.stats.triangles, d.stats.vertices,
                d.stats.baseLevels);
}

// 2. Creases: the sharper the cube's edges, the nearer the surface stays to the control edges (here: the control edge
// midpoint (0.5, 0.5, 0) and the corner (0.5, 0.5, 0.5)).
static void TestCreasedCube()
{
    Vec3 const edgeMid{kHalf, kHalf, 0.0f};
    Vec3 const corner{kHalf, kHalf, kHalf};
    DiceCamera const cam = Cam(4.0f);
    DicedMesh smooth = Dice(Cube(), cam);
    ControlMesh m3 = Cube();
    CreaseAllEdges(m3, 3.0f);
    DicedMesh semi = Dice(m3, cam);
    ControlMesh mInf = Cube();
    CreaseAllEdges(mInf, 10.0f);  // USD: >= 10 is infinitely sharp
    DicedMesh sharp = Dice(mInf, cam);

    float dSmooth = NearestVertex(smooth, edgeMid), dSemi = NearestVertex(semi, edgeMid), dSharp = NearestVertex(sharp, edgeMid);
    std::printf("creased cube: edge-mid distance smooth %.4f, sharpness 3 %.4f, infinite %.5f\n", dSmooth, dSemi, dSharp);
    CHECK(dSemi < dSmooth);
    CHECK(dSharp < dSemi);
    CHECK(dSharp < 1e-3f);  // infinite creases: the control edges themselves (corners kept by the 3-crease rule)
    CHECK(NearestVertex(sharp, corner) < 1e-4f);
    CHECK(NearestVertex(semi, corner) < NearestVertex(smooth, corner));
    CHECK(semi.stats.baseLevels >= 3);  // ceil(sharpness) levels (maxBaseLevels = 7 allows them)
    for (DicedMesh const *d : {&semi, &sharp}) {
        CheckClosedSphere(*d, true);
        for (Vec3 const &n : d->normals) CHECK(std::isfinite(n.x) && std::isfinite(n.y) && std::isfinite(n.z));
        for (Vec3 const &p : d->positions) CHECK(Length(p) <= kCubeRadius + 1e-4f);
    }
}

// 3. Face-varying UV seams: vertices split where the UVs differ, positions stay watertight.
static void TestUvSeamCube()
{
    DiceCamera const cam = Cam(4.0f);
    DicedMesh plain = Dice(Cube(), cam);
    ControlMesh m = Cube();
    SeamUVs(m);
    DicedMesh d = Dice(m, cam);
    CHECK(d.uvs.size() == d.positions.size());
    CHECK(d.stats.triangles == plain.stats.triangles);  // UVs never change the dicing
    CHECK(d.positions.size() > plain.positions.size()); // seams split vertices
    CheckClosedSphere(d, true);                         // ...but the geometry is still closed
    Manifold byIndex = CheckManifold(d, false);
    CHECK(byIndex.badEdges > 0);                        // the UV seams are open in index space
    CheckNormals(d);
    // a seam position carries several distinct UVs; each UV stays in its chart
    std::map<std::array<uint32_t, 3>, std::set<std::pair<uint32_t, uint32_t>>> uvsAt;
    size_t outOfChart = 0;
    for (size_t i = 0; i < d.positions.size(); ++i) {
        Vec2 uv = d.uvs[i];
        if (!(uv.x >= -1e-4f && uv.x <= 1.0f + 1e-4f && uv.y >= -1e-4f && uv.y <= 1.0f + 1e-4f)) ++outOfChart;
        uvsAt[{FBits(d.positions[i].x), FBits(d.positions[i].y), FBits(d.positions[i].z)}].insert({FBits(uv.x), FBits(uv.y)});
    }
    CHECK(outOfChart == 0);
    size_t split = 0;
    for (auto const &kv : uvsAt)
        if (kv.second.size() > 1) ++split;
    CHECK(split > 0);
    // cube corners: three charts meet, so three UVs
    size_t threeWay = 0;
    for (auto const &kv : uvsAt)
        if (kv.second.size() == 3) ++threeWay;
    CHECK(threeWay == 8);
    std::printf("uv seam cube: %zu verts (%zu without UVs), %zu split positions\n", d.positions.size(),
                plain.positions.size(), split);
}

// 4. Camera distance LOD + off-frustum dicing.
static void TestCameraLod()
{
    ControlMesh m = Cube();
    DicedMesh nearD = Dice(m, Cam(2.0f));
    DicedMesh farD = Dice(m, Cam(60.0f));
    std::printf("lod: near %zu tris, far %zu tris\n", nearD.stats.triangles, farD.stats.triangles);
    CHECK(nearD.stats.triangles > farD.stats.triangles);
    CHECK(farD.stats.triangles >= farD.stats.baseQuads * 2);
    CheckClosedSphere(nearD, false);
    CheckClosedSphere(farD, false);

    // Same distance from the eye (~20.6), one cube on the view axis, one 20 units to the side (outside the frustum).
    DiceCamera const cam = Cam(5.0f);
    float const dist = std::sqrt(20.0f * 20.0f + 5.0f * 5.0f);
    DicedMesh onScreen = Dice(Cube(Vec3{0.0f, 0.0f, 5.0f - dist}), cam);
    DicedMesh offScreen = Dice(Cube(Vec3{20.0f, 0.0f, 0.0f}), cam);
    std::printf("frustum: on screen %zu tris, off screen %zu tris\n", onScreen.stats.triangles,
                offScreen.stats.triangles);
    CHECK(offScreen.stats.triangles * 10 < onScreen.stats.triangles);
    CheckClosedSphere(offScreen, false);
    // the frustum switch off: the side cube dices as finely as the one on screen
    DicedMesh noFrustum = Dice(Cube(Vec3{20.0f, 0.0f, 0.0f}), Cam(5.0f, false));
    CHECK(noFrustum.stats.triangles > offScreen.stats.triangles * 10);
    // behind the eye counts as off screen
    DicedMesh behind = Dice(Cube(Vec3{0.0f, 0.0f, 5.0f + dist}), cam);
    CHECK(behind.stats.triangles * 10 < onScreen.stats.triangles);
}

// 5. The hard triangle cap.
static void TestBudgetCap()
{
    ControlMesh m = Cube();
    DicedMesh uncapped = Dice(m, Cam(1.5f));
    CHECK(uncapped.stats.triangles > 128);
    CHECK(!uncapped.stats.capped);
    DiceSettings s;
    s.maxTriangles = 128;
    DicedMesh d = Dice(m, Cam(1.5f), s);
    std::printf("cap: %zu tris uncapped, %zu capped (scale %.2f)\n", uncapped.stats.triangles, d.stats.triangles,
                d.stats.scale);
    CHECK(d.stats.triangles <= 128);
    CHECK(d.faceOfTri.size() <= 128);
    CHECK(d.stats.capped);
    CHECK(!d.stats.overBudget);
    CHECK(d.stats.scale > 1.0f);
    CheckClosedSphere(d, false);  // the cap still leaves a watertight mesh
    // a cap below the base quads: overBudget, the base quads are emitted anyway
    DiceSettings tiny;
    tiny.maxTriangles = 10;
    DicedMesh t = Dice(m, Cam(1.5f), tiny);
    CHECK(t.stats.capped);
    CHECK(t.stats.overBudget);
    CHECK(t.stats.triangles == t.stats.baseQuads * 2);
}

// 6. faceOfTri: every triangle maps to a control face in [0, numControlFaces), every face is covered; mixed n-gons.
static void TestFaceOfTri()
{
    ControlMesh cube = Cube();
    CreaseAllEdges(cube, 3.0f);
    SeamUVs(cube);
    DicedMesh d = Dice(cube, Cam(3.0f));
    CheckFaceOfTri(d, cube.faceVertexCounts.size());

    ControlMesh pyr = Pyramid();
    DicedMesh p = Dice(pyr, Cam(4.0f));
    CheckFaceOfTri(p, pyr.faceVertexCounts.size());
    CheckClosedSphere(p, false);
    CheckNormals(p, Vec3{0.0f, 0.25f, 0.0f});  // the pyramid's centroid

    // A skipped face (2 vertices) keeps the authored numbering of the faces after it.
    ControlMesh holey = Cube();
    holey.faceVertexCounts.insert(holey.faceVertexCounts.begin() + 1, 2);
    holey.faceVertexIndices.insert(holey.faceVertexIndices.begin() + 4, {0, 1});
    DicedMesh h = Dice(holey, Cam(4.0f));
    size_t bad = 0, onSkipped = 0;
    std::set<uint32_t> seen;
    for (uint32_t f : h.faceOfTri) {
        if (f >= holey.faceVertexCounts.size()) ++bad;
        if (f == 1) ++onSkipped;
        seen.insert(f);
    }
    CHECK(bad == 0);
    CHECK(onSkipped == 0);
    CHECK(seen.size() == 6);
    CHECK(seen.count(6) == 1);  // the last cube face, authored index 6
}

// Bad input fails cleanly; an empty mesh succeeds with nothing.
static void TestMalformed()
{
    DicedMesh d;
    std::string err;
    ControlMesh empty;
    CHECK(DiceAdaptive(empty, Cam(4.0f), DiceSettings{}, d, &err));
    CHECK(d.indices.empty());
    ControlMesh over = Cube();
    over.faceVertexCounts.push_back(4);  // runs past faceVertexIndices
    CHECK(!DiceAdaptive(over, Cam(4.0f), DiceSettings{}, d, &err));
    ControlMesh uvBad = Cube();
    uvBad.faceVaryingUV.resize(3);
    CHECK(!DiceAdaptive(uvBad, Cam(4.0f), DiceSettings{}, d, &err));
}

// 7. Geometric point ids (the GPU displacement's weld) and the GPU cage package (Luna rank 15).
static void TestGeoAndGpuCage()
{
    ControlMesh m = Cube();
    SeamUVs(m);
    DicedMesh d = Dice(m, Cam(4.0f));
    CHECK(d.geoOfVertex.size() == d.positions.size());
    // one point id per position: every UV-seam copy of a point shares it, distinct points never do
    std::map<uint32_t, std::array<uint32_t, 3>> posOf;
    std::map<std::array<uint32_t, 3>, uint32_t> geoAt;
    size_t badRange = 0, badShare = 0;
    for (size_t i = 0; i < d.positions.size(); ++i) {
        uint32_t g = d.geoOfVertex[i];
        if (g >= d.geoCount) ++badRange;
        std::array<uint32_t, 3> k = {FBits(d.positions[i].x), FBits(d.positions[i].y), FBits(d.positions[i].z)};
        auto [it, isNew] = posOf.emplace(g, k);
        if (!isNew && it->second != k) ++badShare;
        auto [jt, isNewPos] = geoAt.emplace(k, g);
        if (!isNewPos && jt->second != g) ++badShare;
    }
    CHECK(badRange == 0);
    CHECK(badShare == 0);
    CHECK(posOf.size() < d.positions.size());  // the seams split vertices, not points

    GpuCage gc;
    std::string err;
    CHECK(BuildGpuCage(m, DiceSettings{}, gc, &err));
    CHECK(gc.numFaces == d.stats.baseQuads);
    CHECK(gc.baseLevels == d.stats.baseLevels);
    CHECK(gc.hasUv);
    CHECK(gc.numCornerSlots > gc.numVerts);  // seam corners: one slot per (vertex, UV vertex)
    CHECK(gc.numEdgeSlots > gc.numEdges);
    CHECK(gc.values.size() == size_t(gc.numVerts) * 3 + size_t(gc.numUvVerts) * 2);
    size_t prev = 0, badOrder = 0;
    for (int sec = 0; sec < GpuCage::kSections; ++sec) {
        if (gc.offsets[size_t(sec)] < prev || gc.offsets[size_t(sec)] > gc.words.size()) ++badOrder;
        prev = gc.offsets[size_t(sec)];
    }
    CHECK(badOrder == 0);
    // every face corner / side has its incidence entry once
    CHECK(gc.words[gc.offsets[28] + gc.numCornerSlots] == gc.numFaces * 4);
    CHECK(gc.words[gc.offsets[34] + gc.numEdgeSlots] == gc.numFaces * 4);
    std::printf("gpu cage: %u quads, %u corner slots, %u edge slots, %zu words\n", gc.numFaces, gc.numCornerSlots,
                gc.numEdgeSlots, gc.words.size());
}

// Luna rank 15: the recorded levels (RefineOps) make the same refined cage as RefineForDicing, for the points they
// were recorded with and for any other points of the topology (an animated mesh's next frame).
static float MaxValueGap(std::vector<float> const &a, std::vector<float> const &b)
{
    if (a.size() != b.size()) return 1e30f;
    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) worst = std::max(worst, std::fabs(a[i] - b[i]));
    return worst;
}

static void TestRecordedLevels()
{
    struct Case {
        char const *name;
        ControlMesh m;
    };
    std::vector<Case> cases;
    cases.push_back({"smooth cube", Cube()});
    {
        ControlMesh m = Cube();
        CreaseAllEdges(m, 2.5f);  // semi-sharp: 3 levels, sharpness decays through them
        cases.push_back({"semi-sharp cube", m});
    }
    {
        ControlMesh m = Cube();
        CreaseAllEdges(m, 10.0f);
        m.cornerIndices = {0, 6};
        m.cornerSharpnesses = {1.5f, 10.0f};
        SeamUVs(m);
        cases.push_back({"sharp cube with corners and UV seams", m});
    }
    cases.push_back({"pyramid (triangles + boundary-free n-gons)", Pyramid()});
    {
        ControlMesh m = Pyramid();
        m.faceVertexCounts.pop_back();  // an open pyramid: a boundary
        m.faceVertexIndices.resize(m.faceVertexIndices.size() - 3);
        cases.push_back({"open pyramid", m});
    }
    for (Case const &c : cases) {
        DiceSettings s;
        s.baseLevels = 2;
        GpuCage plain, rec, moved, refreshed;
        RefineOps ops;
        std::string err;
        CHECK(BuildGpuCage(c.m, s, plain, &err));
        CHECK(BuildGpuCage(c.m, s, rec, &err, &ops));
        CHECK(!ops.Empty());
        CHECK(int(ops.levels.size()) == rec.baseLevels);
        CHECK(ops.numControl == c.m.positions.size());
        CHECK(rec.words == plain.words);
        CHECK(rec.offsets == plain.offsets);
        CHECK(rec.numVerts == plain.numVerts && rec.baseLevels == plain.baseLevels);
        float const same = MaxValueGap(rec.values, plain.values);
        CHECK(same < 1e-5f);
        // every child's weights sum to 1 (affine: a moved mesh refines moved)
        size_t badSum = 0;
        for (RefineOps::Level const &l : ops.levels)
            for (size_t v = 0; v + 1 < l.start.size(); ++v) {
                float sum = 0.0f;
                for (uint32_t k = l.start[v]; k < l.start[v + 1]; ++k) sum += l.w[k];
                if (std::fabs(sum - 1.0f) > 1e-5f) ++badSum;
            }
        CHECK(badSum == 0);
        // another frame: every point moved (a twist + a squash), the topology the same
        ControlMesh m2 = c.m;
        for (Vec3 &p : m2.positions) {
            float const a = 0.7f * p.y;
            p = Vec3{p.x * std::cos(a) - p.z * std::sin(a), p.y * 0.6f + 0.1f, p.x * std::sin(a) + p.z * std::cos(a)};
        }
        CHECK(BuildGpuCage(m2, s, moved, &err));
        std::vector<float> vals;
        CHECK(RefreshGpuCagePositions(rec, ops, m2.positions, vals));
        float const gap = MaxValueGap(vals, moved.values);
        CHECK(gap < 1e-5f);
        CHECK(MaxValueGap(vals, rec.values) > 1e-3f);  // it really moved
        // the wrong point count is refused, values untouched
        ControlMesh m3 = m2;
        m3.positions.push_back(Vec3{});
        std::vector<float> none;
        CHECK(!RefreshGpuCagePositions(rec, ops, m3.positions, none));
        std::printf("recorded levels (%s): %zu levels, %zu KB of weights, same %.2g, moved %.2g\n", c.name,
                    ops.levels.size(), ops.Bytes() / 1024, double(same), double(gap));
    }
}

int main()
{
    TestSmoothCube();
    TestCreasedCube();
    TestUvSeamCube();
    TestCameraLod();
    TestBudgetCap();
    TestFaceOfTri();
    TestMalformed();
    TestGeoAndGpuCage();
    TestRecordedLevels();
    if (g_fail) {
        std::fprintf(stderr, "subdiv_adaptive_test: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("subdiv_adaptive_test: all checks passed\n");
    return 0;
}
