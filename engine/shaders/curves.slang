// Luna v3 M5-B §4: analytic hair / fur curves + exact Chiang et al. (2016) hair BSDF importance sampling
// (`rostrum:rt:curves`).
//
// Self-contained module: includes nothing, and every helper is cv- / hc- prefixed so it can be #included next to
// common.slang / bsdf.slang without a name clash. The public API is
//
//   intersectLinearCurve   exact ray vs linear swept sphere ("round cone" with spherical end caps) -- the same
//                          primitive as VK_NV_ray_tracing_linear_swept_spheres, so the software path and the hardware
//                          LSS path agree hit-for-hit;
//   intersectCubicCurve    exact ray vs cubic round tube (circle of radius r(u) swept in the curve's normal plane):
//                          a conservative swept-sphere bracket per sub-segment, refined to the true surface by the
//                          Phantom ray-hair iteration (Reshetov & Luebke, HPG 2018) in ray-centric coordinates;
//   intersectRibbonCurve   exact ray vs ray-facing flat ribbon (Embree "flat" curve), Newton-refined;
//   sampleHairChiang / evalHairChiang / pdfHairChiang
//                          Chiang, Bitterli, Tappan, Burley 2016 "A Practical and Controllable Hair and Fur Model for
//                          Production Path Tracing": R / TT / TRT lobes + the closed-form residual p >= 3, tilted by
//                          the cuticle angle alpha, longitudinal M_p (exact, numerically stable log-space Bessel form)
//                          and azimuthal N_p (trimmed logistic) both sampled by their exact inverse CDFs, lobes chosen
//                          by the A_p luminance. No clamps: the weight f*cos/pdf is returned as-is (the old bsdf.slang
//                          path clamps it with min(..., 4.0)); every division and log is guarded so it never makes
//                          a NaN / Inf, and for sigma_a = 0 the lobes integrate to exactly 1 (A_p sums to 1 in closed
//                          form, M_p and N_p are normalised) -- csHairFurnace checks this on the GPU.
//
// Every intersector returns CurveHit { hit, t, u, v, tangent, normal, position }: t along the caller's ray (rd need not
// be unit length), u in [0, 1] the curve parameter, v = h in [-1, 1] the signed offset across the strand as Chiang's
// N_p expects it (the same convention hairOffsetH() uses, so v can be fed straight into hairChiangSetup).
//
// Wiring (build.rs targets, accel.rs procedural curve BLAS, mesh.cpp curve ingest, swapping evalHairBsdf in
// bsdf.slang) is the M5-B integration step; this file only adds the kernels csCurveIntersect / csHairFurnace.

#ifndef LUNA_CURVES_SLANG
#define LUNA_CURVES_SLANG

// ---------------------------------------------------------------------------------------------------------------
// Tunables
// ---------------------------------------------------------------------------------------------------------------
#ifndef CV_CUBIC_SEGMENTS
#define CV_CUBIC_SEGMENTS 8 // swept-sphere sub-segments that bracket a cubic before Phantom refinement
#endif
#ifndef CV_PHANTOM_ITERS
#define CV_PHANTOM_ITERS 12 // damped Phantom / Newton refinement iterations (2..4 suffice for hair)
#endif
#ifndef CV_RESIDUAL_TOL
#define CV_RESIDUAL_TOL 1e-3 // accepted surface residual, relative to the strand radius
#endif
#ifndef CV_ENABLE_KERNELS
#define CV_ENABLE_KERNELS 1
#endif

// Descriptor slots: set 0 bindings 0..47 are common.slang's / wavefront's, 48..53 guide.slang's, 56..66
// temporal_denoise.slang's; curves take 72..77 and nanovdb_hdda.slang 80.. so nothing can clash.
#ifndef CV_SET
#define CV_SET 0
#endif
#ifndef CV_BIND_SEGMENTS
#define CV_BIND_SEGMENTS 72
#endif
#ifndef CV_BIND_RAYS
#define CV_BIND_RAYS 73
#endif
#ifndef CV_BIND_HITS
#define CV_BIND_HITS 74
#endif
#ifndef CV_BIND_PARAMS
#define CV_BIND_PARAMS 75
#endif
#ifndef CV_BIND_FURNACE
#define CV_BIND_FURNACE 76
#endif

static const float CV_PI = 3.14159265358979323846;
static const float CV_TWO_PI = 6.28318530717958647692;
static const float CV_INV_TWO_PI = 0.15915494309189533577;
static const float CV_SQRT_PI_OVER_8 = 0.62665706865775012560;
static const float CV_INF = 1e30;

// Curve bases (cvSegBasis)
static const uint CV_BASIS_BEZIER = 0u;
static const uint CV_BASIS_BSPLINE = 1u;
static const uint CV_BASIS_CATMULL_ROM = 2u;
static const uint CV_BASIS_LINEAR = 3u; // p[0], p[1] only
// Curve shapes (GpuCurveSegment.flags & CV_FLAG_SHAPE_MASK)
static const uint CV_SHAPE_ROUND = 0u;
static const uint CV_SHAPE_RIBBON = 1u;
static const uint CV_FLAG_SHAPE_MASK = 1u;

// ---------------------------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------------------------
float cvSafeSqrt(float x) { return sqrt(max(x, 0.0)); }
float cvSafeAsin(float x) { return asin(clamp(x, -1.0, 1.0)); }
float cvSq(float x) { return x * x; }

// Branchless orthonormal basis around unit n (Duff et al. 2017).
void cvBasis(float3 n, out float3 b1, out float3 b2) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float b = n.x * n.y * a;
    b1 = float3(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    b2 = float3(b, s + n.y * n.y * a, -n.y);
}

// Cubic Bezier with radius in .w
float4 cvBezier(float4 c0, float4 c1, float4 c2, float4 c3, float u) {
    float s = 1.0 - u;
    return c0 * (s * s * s) + c1 * (3.0 * s * s * u) + c2 * (3.0 * s * u * u) + c3 * (u * u * u);
}
float4 cvBezierD(float4 c0, float4 c1, float4 c2, float4 c3, float u) {
    float s = 1.0 - u;
    return (c1 - c0) * (3.0 * s * s) + (c2 - c1) * (6.0 * s * u) + (c3 - c2) * (3.0 * u * u);
}
float4 cvBezierDD(float4 c0, float4 c1, float4 c2, float4 c3, float u) {
    return (c2 - 2.0 * c1 + c0) * (6.0 * (1.0 - u)) + (c3 - 2.0 * c2 + c1) * (6.0 * u);
}

// Basis conversion to Bezier control points (in place), so one intersector serves every basis.
void cvToBezier(uint basis, inout float4 p0, inout float4 p1, inout float4 p2, inout float4 p3) {
    float4 a = p0, b = p1, c = p2, d = p3;
    if (basis == CV_BASIS_BSPLINE) {
        p0 = (a + 4.0 * b + c) / 6.0;
        p1 = (4.0 * b + 2.0 * c) / 6.0;
        p2 = (2.0 * b + 4.0 * c) / 6.0;
        p3 = (b + 4.0 * c + d) / 6.0;
    } else if (basis == CV_BASIS_CATMULL_ROM) {
        p0 = b;
        p1 = b + (c - a) / 6.0;
        p2 = c - (d - b) / 6.0;
        p3 = c;
    } else if (basis == CV_BASIS_LINEAR) {
        p0 = a;
        p1 = lerp(a, b, 1.0 / 3.0);
        p2 = lerp(a, b, 2.0 / 3.0);
        p3 = b;
    }
    p0.w = max(p0.w, 0.0);
    p1.w = max(p1.w, 0.0);
    p2.w = max(p2.w, 0.0);
    p3.w = max(p3.w, 0.0);
}

// ---------------------------------------------------------------------------------------------------------------
// Hair shading frame (shared by the intersectors' v = h and by the Chiang BSDF)
//   x = unit tangent, z = wo projected into the normal plane (toward the viewer), y = cross(z, x).
//   In this frame wo = (sin theta_o, 0, cos theta_o), phi = atan2(w.z, w.y), and h = n . y, which reproduces
//   Chiang's Phi(p = 0, h) = -2 gamma_o for a mirror reflection off the fiber (gamma_o = asin h).
// ---------------------------------------------------------------------------------------------------------------
struct HairFrame {
    float3 x;
    float3 y;
    float3 z;
};

HairFrame hairFrame(float3 tangent, float3 wo) {
    HairFrame f;
    float tl = length(tangent);
    f.x = (tl > 1e-20) ? tangent / tl : float3(1.0, 0.0, 0.0);
    float3 zt = wo - dot(wo, f.x) * f.x;
    float zl = length(zt);
    if (zl < 1e-6) {
        float3 b1, b2;
        cvBasis(f.x, b1, b2);
        zt = b1;
        zl = 1.0;
    }
    f.z = zt / zl;
    f.y = cross(f.z, f.x);
    return f;
}

float3 hairToLocal(HairFrame f, float3 w) { return float3(dot(w, f.x), dot(w, f.y), dot(w, f.z)); }
float3 hairToWorld(HairFrame f, float3 l) { return l.x * f.x + l.y * f.y + l.z * f.z; }

// Signed offset h in [-1, 1] of a surface normal across the strand, in the frame above.
float hairOffsetH(HairFrame f, float3 normal) {
    float3 np = normal - dot(normal, f.x) * f.x;
    float l = length(np);
    if (l < 1e-8) return 0.0;
    return clamp(dot(np, f.y) / l, -1.0, 1.0);
}

// ---------------------------------------------------------------------------------------------------------------
// Curve hit record
// ---------------------------------------------------------------------------------------------------------------
struct CurveHit {
    bool hit;
    float t;         // along the caller's ray
    float u;         // curve parameter in [0, 1]
    float v;         // h in [-1, 1] across the strand (Chiang's offset)
    float3 tangent;  // unit, d(position)/du direction
    float3 normal;   // unit geometric normal (round: true surface normal; ribbon: faces the ray)
    float3 position; // world hit point
};

CurveHit cvMiss() {
    CurveHit h;
    h.hit = false;
    h.t = CV_INF;
    h.u = 0.0;
    h.v = 0.0;
    h.tangent = float3(1.0, 0.0, 0.0);
    h.normal = float3(0.0, 0.0, 1.0);
    h.position = float3(0.0, 0.0, 0.0);
    return h;
}

// ---------------------------------------------------------------------------------------------------------------
// Ray vs linear swept sphere (round cone pa/ra -> pb/rb with spherical caps). rd must be UNIT; returns the entry
// distance s and (w, normal). Origin-shifted cross-product quadratic + Hearn-Baker sphere caps eliminate float32
// cancellation when camera distance >> strand radius (8-20 um fur tips).
// ---------------------------------------------------------------------------------------------------------------
bool cvRoundCone(float3 ro, float3 rd, float sMin, float sMax, float3 pa, float ra, float3 pb, float rb,
                 out float sHit, out float wHit, out float3 nHit) {
    sHit = CV_INF;
    wHit = 0.0;
    nHit = float3(0.0, 0.0, 1.0);
    // Shift ray origin close to the segment midpoint so every quadratic term is O(r + L), never O(camDist^2).
    float tShift = dot(0.5 * (pa + pb) - ro, rd);
    float3 roS = ro + rd * tShift;
    float sMinS = sMin - tShift;
    float sMaxS = sMax - tShift;

    float3 ba = pb - pa;
    float m0 = dot(ba, ba);
    float rr = ra - rb;
    float d2 = m0 - rr * rr;
    float3 oa = roS - pa;

    if (m0 > 1e-24 && d2 > 1e-12 * m0) {
        float bl = sqrt(m0);
        float3 bHat = ba / bl;
        float sinA = clamp(rr / bl, -0.999999, 0.999999);
        float sinA2 = sinA * sinA;
        float3 rdXb = cross(rd, bHat);
        float3 eXb = cross(oa, bHat);
        float m2 = dot(bHat, rd);
        float m1 = dot(bHat, oa);
        float m3 = dot(oa, rd);
        float k2 = dot(rdXb, rdXb) - sinA2;
        float k1 = dot(eXb, rdXb) - sinA2 * m3 + m2 * sinA * ra;
        float k0 = dot(eXb, eXb) - sinA2 * dot(oa, oa) + 2.0 * m1 * sinA * ra - ra * ra;
        float h = k1 * k1 - k0 * k2;
        if (h < 0.0) return false;
        if (abs(k2) > 1e-12) {
            float sh = sqrt(h);
            float q = -(k1 + ((k1 >= 0.0) ? sh : -sh));
            float s0 = q / k2;
            float s1 = (abs(q) > 1e-30) ? (k0 / q) : s0;
            float sL = min(s0, s1);
            float sH = max(s0, s1);
            float s = (k2 > 0.0) ? sL : sH;
            float y = (m1 + s * m2) * bl - ra * rr;
            if (y > 0.0 && y < d2) {
                if (s >= sMinS && s <= sMaxS) {
                    sHit = tShift + s;
                    wHit = y / d2;
                    float3 pRel = oa + s * rd;
                    nHit = normalize(d2 * pRel - ba * y);
                    return true;
                }
                return false;
            }
        }
    }
    // Hearn-Baker spherical caps (only for positive radii)
    bool found = false;
    float bestS = sMaxS;
    if (ra > 0.0) {
        float b = dot(oa, rd);
        float3 perp = oa - rd * b;
        float h1 = ra * ra - dot(perp, perp);
        if (h1 >= 0.0) {
            float s = -b - sqrt(h1);
            if (s >= sMinS && s <= bestS) {
                bestS = s;
                sHit = tShift + s;
                wHit = 0.0;
                nHit = (oa + s * rd) / ra;
                found = true;
            }
        }
    }
    if (rb > 0.0) {
        float3 ob = roS - pb;
        float b = dot(ob, rd);
        float3 perp = ob - rd * b;
        float h2 = rb * rb - dot(perp, perp);
        if (h2 >= 0.0) {
            float s = -b - sqrt(h2);
            if (s >= sMinS && s <= bestS) {
                bestS = s;
                sHit = tShift + s;
                wHit = 1.0;
                nHit = (ob + s * rd) / rb;
                found = true;
            }
        }
    }
    if (found) nHit = normalize(nHit);
    return found;
}

// Public: linear swept sphere (matches VK_NV_ray_tracing_linear_swept_spheres). rd may be any length.
CurveHit intersectLinearCurve(float3 ro, float3 rd, float tMin, float tMax, float3 pa, float ra, float3 pb, float rb) {
    CurveHit r = cvMiss();
    float len = length(rd);
    if (!(len > 0.0)) return r;
    float3 d = rd / len;
    float s, w;
    float3 n;
    if (!cvRoundCone(ro, d, tMin * len, tMax * len, pa, ra, pb, rb, s, w, n)) return r;
    r.hit = true;
    r.t = s / len;
    r.u = w;
    float3 ba = pb - pa;
    float bl = length(ba);
    r.tangent = (bl > 1e-20) ? ba / bl : float3(1.0, 0.0, 0.0);
    r.normal = n;
    r.position = ro + d * s;
    r.v = hairOffsetH(hairFrame(r.tangent, -d), n);
    return r;
}

// ---------------------------------------------------------------------------------------------------------------
// Phantom ray-curve iteration in ray-centric coordinates (ray = origin, +z), Reshetov & Luebke (HPG 2018).
// Shifts the ray parameter s = P.z + ds so P.z cancels algebraically: every term in the quadratic is O(r) / O(r^2),
// eliminating float32 cancellation on sub-pixel 8-20 um fur shafts. When the cone discriminant is negative (common
// on curved thin strands before convergence), takes the exact phantom closest-point step in XY instead of aborting.
// ---------------------------------------------------------------------------------------------------------------
bool cvPhantomCone(float4 P, float4 D, float sMin, out float sOut, out float dsOut, out float wOut, out bool realHit) {
    sOut = 0.0;
    dsOut = 0.0;
    wOut = 0.0;
    realHit = false;
    float dl = length(D.xyz);
    if (dl < 1e-12) return false;
    float3 T = D.xyz / dl;
    float ks = D.w / dl;
    float u0 = -(P.x * T.x + P.y * T.y);
    float dPerp = P.x * T.y - P.y * T.x;
    float aPerp2 = T.x * T.x + T.y * T.y;
    float R0 = max(P.w + ks * u0, 0.0);
    float A = aPerp2 - ks * ks * T.z * T.z;
    float Bhalf = -T.z * (u0 + ks * R0);
    float C = dPerp * dPerp + T.z * T.z * (P.x * P.x + P.y * P.y) - R0 * R0;
    float disc = Bhalf * Bhalf - A * C;
    if (disc >= 0.0 && abs(A) > 1e-20) {
        float sd = sqrt(disc);
        float q = -(Bhalf + ((Bhalf >= 0.0) ? sd : -sd));
        float ds0 = q / A;
        float ds1 = (abs(q) > 1e-30) ? (C / q) : ds0;
        float dsL = min(ds0, ds1);
        float dsH = max(ds0, ds1);
        float ds = (P.z + dsL >= sMin) ? dsL : dsH;
        if (P.z + ds >= sMin) {
            sOut = P.z + ds;
            dsOut = ds;
            wOut = (u0 + ds * T.z) / dl;
            realHit = true;
            return true;
        }
    }
    // Phantom step: closest point on the projected tangent line to the ray axis (never aborts on disc < 0).
    float xy2 = dot(D.xy, D.xy);
    if (xy2 < 1e-24) return false;
    float dw = -dot(P.xy, D.xy) / xy2;
    float ds = dw * D.z;
    sOut = P.z + ds;
    dsOut = ds;
    wOut = dw;
    realHit = false;
    return true;
}

// Public: exact ray vs cubic round tube. Control points are Bezier unless `basis` says otherwise; .w is the radius
// at each control point (cubic radius profile). rd may be any length.
CurveHit intersectCubicCurveBasis(float3 ro, float3 rd, float tMin, float tMax,
                                  float4 cp0, float4 cp1, float4 cp2, float4 cp3, uint basis) {
    CurveHit res = cvMiss();
    float len = length(rd);
    if (!(len > 0.0)) return res;
    float3 dz = rd / len;
    float3 dx, dy;
    cvBasis(dz, dx, dy);
    float sMin = tMin * len;
    float sMax = tMax * len;

    cvToBezier(basis, cp0, cp1, cp2, cp3);
    // ray-centric control points
    float4 c[4];
    float4 cpw[4] = { cp0, cp1, cp2, cp3 };
    float maxR = 0.0;
    float3 lo = float3(CV_INF, CV_INF, CV_INF);
    float3 hi = -lo;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float3 q = cpw[i].xyz - ro;
        c[i] = float4(dot(q, dx), dot(q, dy), dot(q, dz), max(cpw[i].w, 0.0));
        maxR = max(maxR, c[i].w);
        lo = min(lo, c[i].xyz);
        hi = max(hi, c[i].xyz);
    }
    // convex-hull reject (Bezier hull contains the curve; the tube is inside hull (+) maxR)
    if (lo.x > maxR || hi.x < -maxR || lo.y > maxR || hi.y < -maxR) return res;
    if (hi.z + maxR < sMin || lo.z - maxR > sMax) return res;

    float bestS = sMax;
    float bestU = 0.0;
    float3 bestN = float3(0.0, 0.0, 1.0);
    float3 bestT = float3(0.0, 0.0, 1.0);
    bool found = false;
    const float invN = 1.0 / float(CV_CUBIC_SEGMENTS);
    float ddMax = 6.0 * max(length(c[2] - 2.0 * c[1] + c[0]), length(c[3] - 2.0 * c[2] + c[1]));
    float devBound = ddMax * invN * invN * 0.125 * 1.001 + 1e-7 * maxR;
    float4 A = cvBezier(c[0], c[1], c[2], c[3], 0.0);
    for (int seg = 0; seg < CV_CUBIC_SEGMENTS; ++seg) {
        float ua = float(seg) * invN;
        float ub = float(seg + 1) * invN;
        float4 B = cvBezier(c[0], c[1], c[2], c[3], ub);
        // conservative bracket: swept sphere of this chord, radius padded by the rigorous linear-interpolation
        // error bound max|B''| * h^2 / 8 (B'' is linear in u, so its max is at an end; .w covers the radius too)
        float dev = devBound;
        float s, w;
        float3 n;
        bool segHit = cvRoundCone(float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), sMin, bestS,
                                  A.xyz, A.w + dev, B.xyz, B.w + dev, s, w, n);
        if (segHit) {
            // Phantom refinement onto the true tube. Damped: the step is halved each time its sign flips, which
            // breaks the 2-cycles the plain iteration falls into at grazing incidence on tight bends. Acceptance is by
            // the surface residual (on the circle of radius r(u) in the normal plane at u), not by step size.
            float u = lerp(ua, ub, w);
            float lam = 1.0;
            float prevDw = 0.0;
            for (int it = 0; it < CV_PHANTOM_ITERS; ++it) {
                float sN, dsN, dw;
                bool realHit = false;
                if (!cvPhantomCone(cvBezier(c[0], c[1], c[2], c[3], u), cvBezierD(c[0], c[1], c[2], c[3], u), sMin, sN, dsN, dw, realHit)) break;
                if (dw * prevDw < 0.0) lam *= 0.5;
                prevDw = dw;
                dw = clamp(dw * lam, -invN, invN); // trust region of one sub-segment per step
                u = clamp(u + dw, 0.0, 1.0);
                if (realHit && abs(dw) < 1e-7) break;
            }
            if (u >= 0.0 && u <= 1.0) {
                float4 P = cvBezier(c[0], c[1], c[2], c[3], u);
                float4 D = cvBezierD(c[0], c[1], c[2], c[3], u);
                float sk, dsEnd, dwEnd;
                bool endRealHit = false;
                float dl = length(D.xyz);
                if (dl > 1e-20 && P.w > 0.0 && cvPhantomCone(P, D, sMin, sk, dsEnd, dwEnd, endRealHit) && endRealHit && sk >= sMin && sk < bestS) {
                    float3 T = D.xyz / dl;
                    // Shifted residual: dsEnd avoids sk - P.z cancellation at long camera distances.
                    float3 e = float3(-P.x, -P.y, dsEnd);
                    float ax = dot(e, T);
                    e -= ax * T;
                    float el = length(e);
                    // relative residual tolerance, floored by float precision at this distance
                    float tol = max(CV_RESIDUAL_TOL * P.w, 4e-7 * max(abs(sk), 1.0));
                    if (el > 1e-20 && abs(ax) <= tol && abs(el - P.w) <= tol) {
                        e /= el;
                        // swept-circle normal with radius slope dr/ds = D.w / |D|
                        float3 nn = normalize(e - T * (D.w / dl));
                        bestS = sk;
                        bestU = u;
                        bestN = nn;
                        bestT = T;
                        found = true;
                    }
                }
            }
        }
        A = B;
    }
    // Rounded end caps (u = 0 / u = 1): spheres of the end radii, so open strand tips are closed like LSS curves.
    {
        float4 E0 = c[0];
        float4 E1 = c[3];
        float s, w;
        float3 n;
        if (cvRoundCone(float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), sMin, bestS, E0.xyz, E0.w, E0.xyz, E0.w, s, w, n)) {
            // only accept if the cap point is outside the tube body (behind the end plane)
            float4 D0 = cvBezierD(c[0], c[1], c[2], c[3], 0.0);
            float3 pc = float3(0.0, 0.0, s) - E0.xyz;
            if (dot(pc, D0.xyz) <= 0.0) {
                bestS = s;
                bestU = 0.0;
                bestN = n;
                float l0 = length(D0.xyz);
                bestT = (l0 > 1e-20) ? D0.xyz / l0 : float3(0.0, 0.0, 1.0);
                found = true;
            }
        }
        if (cvRoundCone(float3(0.0, 0.0, 0.0), float3(0.0, 0.0, 1.0), sMin, bestS, E1.xyz, E1.w, E1.xyz, E1.w, s, w, n)) {
            float4 D1 = cvBezierD(c[0], c[1], c[2], c[3], 1.0);
            float3 pc = float3(0.0, 0.0, s) - E1.xyz;
            if (dot(pc, D1.xyz) >= 0.0) {
                bestS = s;
                bestU = 1.0;
                bestN = n;
                float l1 = length(D1.xyz);
                bestT = (l1 > 1e-20) ? D1.xyz / l1 : float3(0.0, 0.0, 1.0);
                found = true;
            }
        }
    }
    if (!found) return res;
    res.hit = true;
    res.t = bestS / len;
    res.u = bestU;
    res.tangent = normalize(bestT.x * dx + bestT.y * dy + bestT.z * dz);
    res.normal = normalize(bestN.x * dx + bestN.y * dy + bestN.z * dz);
    res.position = ro + dz * bestS;
    res.v = hairOffsetH(hairFrame(res.tangent, -dz), res.normal);
    return res;
}

CurveHit intersectCubicCurve(float3 ro, float3 rd, float tMin, float tMax, float4 cp0, float4 cp1, float4 cp2, float4 cp3) {
    return intersectCubicCurveBasis(ro, rd, tMin, tMax, cp0, cp1, cp2, cp3, CV_BASIS_BEZIER);
}

// Public: exact ray vs ray-facing flat ribbon of half-width r(u) (Embree flat curve). The hit is where the ray
// pierces the curve's xy-projection band (ray-centric); the depth is the curve's depth at the closest point.
CurveHit intersectRibbonCurve(float3 ro, float3 rd, float tMin, float tMax,
                              float4 cp0, float4 cp1, float4 cp2, float4 cp3, uint basis) {
    CurveHit res = cvMiss();
    float len = length(rd);
    if (!(len > 0.0)) return res;
    float3 dz = rd / len;
    float3 dx, dy;
    cvBasis(dz, dx, dy);
    float sMin = tMin * len;
    float sMax = tMax * len;
    cvToBezier(basis, cp0, cp1, cp2, cp3);
    float4 c[4];
    float4 cpw[4] = { cp0, cp1, cp2, cp3 };
    float maxR = 0.0;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float3 q = cpw[i].xyz - ro;
        c[i] = float4(dot(q, dx), dot(q, dy), dot(q, dz), max(cpw[i].w, 0.0));
        maxR = max(maxR, c[i].w);
    }
    float zRef = 0.5 * (c[0].z + c[3].z);
    [unroll]
    for (int i = 0; i < 4; ++i) {
        c[i].z -= zRef;
    }
    float bestS = sMax;
    float bestU = 0.0;
    float bestH = 0.0;
    float3 bestT = float3(0.0, 0.0, 1.0);
    bool found = false;
    const float invN = 1.0 / float(CV_CUBIC_SEGMENTS);
    float ddMax = 6.0 * max(length(c[2].xy - 2.0 * c[1].xy + c[0].xy), length(c[3].xy - 2.0 * c[2].xy + c[1].xy));
    float devBound = ddMax * invN * invN * 0.125 * 1.001 + 1e-7 * maxR;
    float4 A = c[0];
    for (int seg = 0; seg < CV_CUBIC_SEGMENTS; ++seg) {
        float ua = float(seg) * invN;
        float ub = float(seg + 1) * invN;
        float4 B = cvBezier(c[0], c[1], c[2], c[3], ub);
        float2 ab = B.xy - A.xy;
        float l2 = dot(ab, ab);
        float w = (l2 > 1e-30) ? clamp(dot(-A.xy, ab) / l2, 0.0, 1.0) : 0.0;
        float2 cp = A.xy + ab * w;
        float rr = lerp(A.w, B.w, w) + devBound; // rigorous curve-deviation bracket even when r << devBound
        if (dot(cp, cp) <= rr * rr) {
            float u = lerp(ua, ub, w);
            // Newton on f(u) = c(u).xy . c'(u).xy = 0 (closest point of the projected curve to the ray)
            for (int it = 0; it < CV_PHANTOM_ITERS; ++it) {
                float4 P = cvBezier(c[0], c[1], c[2], c[3], u);
                float4 D = cvBezierD(c[0], c[1], c[2], c[3], u);
                float4 DD = cvBezierDD(c[0], c[1], c[2], c[3], u);
                float f = dot(P.xy, D.xy);
                float fp = dot(D.xy, D.xy) + dot(P.xy, DD.xy);
                if (abs(fp) < 1e-30) break;
                float du = clamp(-f / fp, -invN, invN);
                u = clamp(u + du, 0.0, 1.0);
                if (abs(du) < 1e-6) break;
            }
            float4 P = cvBezier(c[0], c[1], c[2], c[3], u);
            float4 D = cvBezierD(c[0], c[1], c[2], c[3], u);
            float dist2 = dot(P.xy, P.xy);
            float s = zRef + P.z;
            if (P.w > 0.0 && dist2 <= P.w * P.w && s >= sMin && s < bestS && u >= ua - invN && u <= ub + invN) {
                float dl = length(D.xyz);
                float3 T = (dl > 1e-20) ? D.xyz / dl : float3(0.0, 0.0, 1.0);
                // h = (hit - centre) . y / r in the hair frame of (T, wo = -z)
                float3 zf = float3(0.0, 0.0, -1.0) - T * (-T.z);
                float zl = length(zf);
                float3 yf = (zl > 1e-8) ? cross(zf / zl, T) : float3(0.0, 1.0, 0.0);
                float3 e = float3(-P.x, -P.y, 0.0);
                bestS = s;
                bestU = u;
                bestH = clamp(dot(e, yf) / P.w, -1.0, 1.0);
                bestT = T;
                found = true;
            }
        }
        A = B;
    }
    if (!found) return res;
    res.hit = true;
    res.t = bestS / len;
    res.u = bestU;
    res.v = bestH;
    res.tangent = normalize(bestT.x * dx + bestT.y * dy + bestT.z * dz);
    res.normal = -dz;
    res.position = ro + dz * bestS;
    return res;
}

// ---------------------------------------------------------------------------------------------------------------
// Chiang 2016 hair BSDF
// ---------------------------------------------------------------------------------------------------------------
static const int HC_PMAX = 3;

struct HairChiangParams {
    float3 sigmaA;        // absorption per unit radius-normalised path (Chiang: sigma_a)
    float eta;            // cortex IOR (1.55)
    float h;              // offset across the fiber in [-1, 1]
    float gammaO;         // asin(h)
    float4 v;             // longitudinal variances v_0..v_3 (R, TT, TRT, residual)
    float s;              // azimuthal logistic scale
    float3 sin2kAlpha;    // sin(2^k alpha), k = 0..2
    float3 cos2kAlpha;
    float3 lobes;         // R, TT and TRT times these (Huang's R, TT, TRT; 1 = physical)
    float aspect;         // the cross-section's minor / major axis (1 = round)
    float2 major;         // its major axis in the hair frame's y, z (aspect < 1)
    // Blender's Hair BSDF: one plain lobe that gives back `plain` of the light (1 its reflection, 2 its transmission)
    uint only;
    float3 plain;
};

struct HairChiangEval {
    float3 f;     // BSDF value (pbrt convention: already divided by |cos theta_i| about the frame's z)
    float3 fCos;  // throughput-ready f * |cos|  = sum_p M_p A_p N_p
    float pdf;    // solid-angle pdf of sampleHairChiang
};

struct HairChiangSample {
    float3 wi;       // local frame (x along the fiber)
    float3 weight;   // fCos / pdf (exact, no clamp)
    float pdf;
    int lobe;        // 0 R, 1 TT, 2 TRT, 3 residual
    bool valid;
};

// betaM / betaN in [0, 1] (longitudinal / azimuthal roughness), alphaRad = cuticle tilt (Chiang default 2 deg).
HairChiangParams hairChiangSetup(float3 sigmaA, float eta, float h, float betaM, float betaN, float alphaRad) {
    HairChiangParams p;
    p.sigmaA = max(sigmaA, float3(0.0, 0.0, 0.0));
    p.eta = max(eta, 1.0001);
    p.h = clamp(h, -1.0, 1.0);
    p.gammaO = cvSafeAsin(p.h);
    float bm = clamp(betaM, 1e-3, 1.0);
    float bn = clamp(betaN, 1e-3, 1.0);
    float v0 = cvSq(0.726 * bm + 0.812 * bm * bm + 3.7 * pow(bm, 20.0));
    p.v = float4(v0, 0.25 * v0, 4.0 * v0, 4.0 * v0);
    p.s = CV_SQRT_PI_OVER_8 * (0.265 * bn + 1.194 * bn * bn + 5.372 * pow(bn, 22.0));
    float s0 = sin(alphaRad);
    float c0 = cvSafeSqrt(1.0 - s0 * s0);
    float s1 = 2.0 * c0 * s0;
    float c1 = c0 * c0 - s0 * s0;
    float s2 = 2.0 * c1 * s1;
    float c2 = c1 * c1 - s1 * s1;
    p.sin2kAlpha = float3(s0, s1, s2);
    p.cos2kAlpha = float3(c0, c1, c2);
    p.lobes = float3(1.0);
    p.aspect = 1.0;
    p.major = float2(1.0, 0.0);
    p.only = 0u;
    p.plain = float3(0.0);
    return p;
}

// Chiang 2016 eq. (absorption from a target diffuse-ish colour and the azimuthal roughness)
float3 hairSigmaAFromReflectance(float3 c, float betaN) {
    float b = clamp(betaN, 0.0, 1.0);
    float b2 = b * b;
    float d = 5.969 - 0.215 * b + 2.532 * b2 - 10.73 * b2 * b + 5.574 * b2 * b2 + 0.245 * b2 * b2 * b;
    float3 l = log(clamp(c, float3(1e-4, 1e-4, 1e-4), float3(1.0, 1.0, 1.0)));
    float3 q = l / d;
    return q * q;
}

// Eumelanin / pheomelanin concentrations (d'Eon 2011 coefficients, as pbrt / Cycles)
float3 hairSigmaAFromConcentration(float ce, float cp) {
    return max(ce, 0.0) * float3(0.419, 0.697, 1.37) + max(cp, 0.0) * float3(0.187, 0.4, 1.05);
}

float hcLuminance(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

// log I0(x), I0 = modified Bessel function of the first kind, order 0. Power series to convergence for x <= 12
// (the 10-term series pbrt uses is not converged near x = 10), asymptotic expansion beyond.
float hcLogI0(float x) {
    if (x > 12.0) {
        float ix = 1.0 / x;
        return x - 0.5 * log(CV_TWO_PI * x) + log(1.0 + 0.125 * ix + 0.0703125 * ix * ix);
    }
    float val = 1.0;
    float term = 1.0;
    float x2 = 0.25 * x * x;
    for (int i = 1; i < 40; ++i) {
        term *= x2 / float(i * i);
        val += term;
        if (term < val * 1e-8) break;
    }
    return log(val);
}

// log(1 - exp(-y)) for y > 0, accurate for large y
float hcLog1mExp(float y) {
    float e = exp(-y);
    return (e < 1e-3) ? (-e - 0.5 * e * e) : log(1.0 - e);
}

// Longitudinal scattering M_p, exact and stable for every v:
//   M = exp(-b) I0(a) / (2 v sinh(1/v)),  a = cosI cosO / v, b = sinI sinO / v
//   log(2 v sinh(1/v)) = log v + 1/v + log(1 - exp(-2/v))
float hcMp(float cosThetaI, float cosThetaO, float sinThetaI, float sinThetaO, float v) {
    float a = cosThetaI * cosThetaO / v;
    float b = sinThetaI * sinThetaO / v;
    float lg = hcLogI0(a) - b - log(v) - 1.0 / v - hcLog1mExp(2.0 / v);
    return exp(min(lg, 80.0));
}

float hcFrDielectric(float cosThetaI, float eta) {
    cosThetaI = clamp(cosThetaI, -1.0, 1.0);
    float etaI = 1.0;
    float etaT = eta;
    if (cosThetaI < 0.0) {
        etaI = eta;
        etaT = 1.0;
        cosThetaI = -cosThetaI;
    }
    float sinThetaI = cvSafeSqrt(1.0 - cosThetaI * cosThetaI);
    float sinThetaT = etaI / etaT * sinThetaI;
    if (sinThetaT >= 1.0) return 1.0;
    float cosThetaT = cvSafeSqrt(1.0 - sinThetaT * sinThetaT);
    float rParl = (etaT * cosThetaI - etaI * cosThetaT) / max(etaT * cosThetaI + etaI * cosThetaT, 1e-30);
    float rPerp = (etaI * cosThetaI - etaT * cosThetaT) / max(etaI * cosThetaI + etaT * cosThetaT, 1e-30);
    return 0.5 * (rParl * rParl + rPerp * rPerp);
}

// Attenuation A_p for p = 0..3 (3 = closed-form geometric tail of p >= 3). For T = 1 they sum to exactly 1.
void hcAp(float cosThetaO, float eta, float h, float3 T, out float3 ap[4]) {
    float cosGammaO = cvSafeSqrt(1.0 - h * h);
    float f = hcFrDielectric(cosThetaO * cosGammaO, eta);
    ap[0] = float3(f, f, f);
    ap[1] = cvSq(1.0 - f) * T;
    ap[2] = ap[1] * T * f;
    ap[3] = ap[2] * f * T / max(float3(1.0, 1.0, 1.0) - T * f, float3(1e-7, 1e-7, 1e-7));
}

float hcPhi(int p, float gammaO, float gammaT) { return 2.0 * float(p) * gammaT - 2.0 * gammaO + float(p) * CV_PI; }

float hcLogistic(float x, float s) {
    x = abs(x);
    float e = exp(-x / s);
    return e / (s * cvSq(1.0 + e));
}
float hcLogisticCDF(float x, float s) { return 1.0 / (1.0 + exp(-x / s)); }
float hcTrimmedLogistic(float x, float s, float a, float b) {
    float k = hcLogisticCDF(b, s) - hcLogisticCDF(a, s);
    return hcLogistic(x, s) / max(k, 1e-30);
}
float hcSampleTrimmedLogistic(float u, float s, float a, float b) {
    float ca = hcLogisticCDF(a, s);
    float k = hcLogisticCDF(b, s) - ca;
    float y = clamp(u * k + ca, 1e-30, 1.0);
    float x = -s * log(max(1.0 / y - 1.0, 1e-30));
    return clamp(x, a, b);
}

float hcWrapPi(float x) {
    // into [-pi, pi]
    x = x - CV_TWO_PI * floor((x + CV_PI) * CV_INV_TWO_PI);
    return clamp(x, -CV_PI, CV_PI);
}

// `centre`: where lobe p leaves the fibre, about it, from the way it is seen (HcOutgoing.phi)
float hcNp(float phi, float centre, float s) {
    float dphi = hcWrapPi(phi - centre);
    return hcTrimmedLogistic(dphi, s, -CV_PI, CV_PI);
}

// cuticle-tilted (sin, cos) theta_o for lobe p (Chiang 2016 §4.2 / pbrt)
void hcTilt(HairChiangParams hp, int p, float sinThetaO, float cosThetaO, out float sinOp, out float cosOp) {
    if (p == 0) {
        sinOp = sinThetaO * hp.cos2kAlpha.y - cosThetaO * hp.sin2kAlpha.y;
        cosOp = cosThetaO * hp.cos2kAlpha.y + sinThetaO * hp.sin2kAlpha.y;
    } else if (p == 1) {
        sinOp = sinThetaO * hp.cos2kAlpha.x + cosThetaO * hp.sin2kAlpha.x;
        cosOp = cosThetaO * hp.cos2kAlpha.x - sinThetaO * hp.sin2kAlpha.x;
    } else if (p == 2) {
        sinOp = sinThetaO * hp.cos2kAlpha.z + cosThetaO * hp.sin2kAlpha.z;
        cosOp = cosThetaO * hp.cos2kAlpha.z - sinThetaO * hp.sin2kAlpha.z;
    } else {
        sinOp = sinThetaO;
        cosOp = cosThetaO;
    }
    cosOp = abs(cosOp);
}

float hcVariance(HairChiangParams hp, int p) {
    return (p == 0) ? hp.v.x : ((p == 1) ? hp.v.y : ((p == 2) ? hp.v.z : hp.v.w));
}

// Shared per-wo terms
struct HcOutgoing {
    float sinThetaO;
    float cosThetaO;
    float phiO;
    float3 phi;      // the azimuths R, TT and TRT leave at, less phiO
    float3 ap[4];
    float apPdf[4];
};

// A flat fibre (Huang et al. 2022: hair is an ellipse across, minor / major axis `b`): where a ray seen along +z and hp.h
// across what the fibre shows of itself comes in, crosses it, is turned back and leaves, each at the ellipse's own normal.
// Returns the cosine it comes in at; `phi`: R, TT and TRT's azimuths less phiO; `chords`: the two ways through, in major
// radii (2 cos gammaT where it is round).
float hcFlat(HairChiangParams hp, float etap, out float3 phi, out float2 chords) {
    float2 u = hp.major, v = float2(-u.y, u.x);
    float b = clamp(hp.aspect, 0.01, 1.0);
    float2 inv = float2(1.0, 1.0 / (b * b));  // the ellipse is q.x² inv.x + q.y² inv.y = 1, in its own axes
    float2 sight = float2(u.y, v.y);          // the frame's z, towards the eye
    float2 side = float2(u.x, v.x);           // its y
    float wide = sqrt(side.x * side.x + b * b * side.y * side.y);  // half the width it shows
    float2 q0 = side * (hp.h * wide * 0.9999);
    float A = dot(sight * inv, sight), B = dot(q0 * inv, sight), C = dot(q0 * inv, q0) - 1.0;
    float2 p1 = q0 + sight * ((-B + cvSafeSqrt(B * B - A * C)) / A);
    float2 n1 = normalize(p1 * inv);
    float cosIn = saturate(dot(n1, sight));
    float k = 1.0 / max(etap, 1.0001);
    // in: Snell in the plane across the fibre
    float2 t1 = -sight * k + n1 * (k * cosIn - cvSafeSqrt(1.0 - k * k * (1.0 - cosIn * cosIn)));
    t1 = normalize(t1);
    float c1 = -2.0 * dot(p1 * inv, t1) / dot(t1 * inv, t1);
    float2 p2 = p1 + t1 * c1;
    float2 n2 = normalize(p2 * inv);
    float2 t2 = t1 - 2.0 * dot(t1, n2) * n2;
    float c2 = -2.0 * dot(p2 * inv, t2) / dot(t2 * inv, t2);
    float2 p3 = p2 + t2 * c2;
    float2 n3 = normalize(p3 * inv);
    float2 r = 2.0 * cosIn * n1 - sight;
    // out again: past the angle of total reflection it leaves along the surface
    float ci2 = saturate(dot(t1, n2)), ci3 = saturate(dot(t2, n3));
    float2 o1 = etap * (t1 - n2 * ci2) + n2 * cvSafeSqrt(1.0 - etap * etap * (1.0 - ci2 * ci2));
    float2 o2 = etap * (t2 - n3 * ci3) + n3 * cvSafeSqrt(1.0 - etap * etap * (1.0 - ci3 * ci3));
    // back from the ellipse's axes to the frame's y, z; the eye is at pi / 2 there
    float2 back[3] = { r, o1, o2 };
    [unroll]
    for (int i = 0; i < 3; ++i) {
        float2 w = u * back[i].x + v * back[i].y;
        phi[i] = atan2(w.y, w.x) - 0.5 * CV_PI;
    }
    chords = float2(abs(c1), abs(c2));
    return cosIn;
}

HcOutgoing hcOutgoing(HairChiangParams hp, float3 wo) {
    HcOutgoing o;
    o.sinThetaO = clamp(wo.x, -1.0, 1.0);
    o.cosThetaO = max(cvSafeSqrt(1.0 - o.sinThetaO * o.sinThetaO), 1e-5);
    o.phiO = atan2(wo.z, wo.y);
    float sinThetaT = o.sinThetaO / hp.eta;
    float cosThetaT = max(cvSafeSqrt(1.0 - sinThetaT * sinThetaT), 1e-5);
    float etap = cvSafeSqrt(hp.eta * hp.eta - o.sinThetaO * o.sinThetaO) / o.cosThetaO;
    float sinGammaT = clamp(hp.h / max(etap, 1e-5), -1.0, 1.0);
    float cosGammaT = cvSafeSqrt(1.0 - sinGammaT * sinGammaT);
    float gammaT = asin(sinGammaT);
    if (hp.only != 0u) {
        o.phi = float3(hcPhi(0, hp.gammaO, gammaT), hcPhi(1, hp.gammaO, gammaT), 0.0);
        for (uint p = 0u; p < 4u; ++p) o.ap[p] = p + 1u == hp.only ? hp.plain : float3(0.0);
    } else if (hp.aspect < 0.999) {
        float2 chords;
        float f = hcFrDielectric(o.cosThetaO * hcFlat(hp, etap, o.phi, chords), hp.eta);
        float3 T1 = exp(-hp.sigmaA * (chords.x / cosThetaT)), T2 = exp(-hp.sigmaA * (chords.y / cosThetaT));
        o.ap[0] = float3(f);
        o.ap[1] = cvSq(1.0 - f) * T1;
        o.ap[2] = o.ap[1] * T2 * f;
        o.ap[3] = o.ap[2] * f * T2 / max(float3(1.0) - T2 * f, float3(1e-7));
    } else {
        o.phi = float3(hcPhi(0, hp.gammaO, gammaT), hcPhi(1, hp.gammaO, gammaT), hcPhi(2, hp.gammaO, gammaT));
        float3 T = exp(-hp.sigmaA * (2.0 * cosGammaT / cosThetaT));
        hcAp(o.cosThetaO, hp.eta, hp.h, T, o.ap);
    }
    o.ap[0] *= hp.lobes.x;
    o.ap[1] *= hp.lobes.y;
    o.ap[2] *= hp.lobes.z;
    o.ap[3] *= hp.lobes.z;
    float sum = 0.0;
    float lum[4];
    [unroll]
    for (int i = 0; i < 4; ++i) {
        lum[i] = max(hcLuminance(o.ap[i]), 0.0);
        sum += lum[i];
    }
    [unroll]
    for (int i = 0; i < 4; ++i) {
        o.apPdf[i] = (sum > 0.0) ? lum[i] / sum : 0.25;
    }
    return o;
}

// Full evaluation (local frame). f, f*cos and the pdf share one pass.
HairChiangEval evalHairChiang(HairChiangParams hp, float3 wo, float3 wi) {
    HairChiangEval e;
    e.f = float3(0.0, 0.0, 0.0);
    e.fCos = float3(0.0, 0.0, 0.0);
    e.pdf = 0.0;
    HcOutgoing o = hcOutgoing(hp, wo);
    float sinThetaI = clamp(wi.x, -1.0, 1.0);
    float cosThetaI = cvSafeSqrt(1.0 - sinThetaI * sinThetaI);
    float phiI = atan2(wi.z, wi.y);
    float phi = phiI - o.phiO;
    float3 fsum = float3(0.0, 0.0, 0.0);
    float pdf = 0.0;
    [unroll]
    for (int p = 0; p < HC_PMAX; ++p) {
        float sOp, cOp;
        hcTilt(hp, p, o.sinThetaO, o.cosThetaO, sOp, cOp);
        float mp = hcMp(cosThetaI, cOp, sinThetaI, sOp, hcVariance(hp, p));
        float np = hcNp(phi, o.phi[p], hp.s);
        fsum += mp * o.ap[p] * np;
        pdf += mp * o.apPdf[p] * np;
    }
    float mpR = hcMp(cosThetaI, o.cosThetaO, sinThetaI, o.sinThetaO, hp.v.w);
    fsum += mpR * o.ap[3] * CV_INV_TWO_PI;
    pdf += mpR * o.apPdf[3] * CV_INV_TWO_PI;
    e.fCos = fsum;
    float ac = abs(wi.z);
    e.f = (ac > 1e-7) ? fsum / ac : float3(0.0, 0.0, 0.0);
    e.pdf = pdf;
    return e;
}

float pdfHairChiang(HairChiangParams hp, float3 wo, float3 wi) {
    HcOutgoing o = hcOutgoing(hp, wo);
    float sinThetaI = clamp(wi.x, -1.0, 1.0);
    float cosThetaI = cvSafeSqrt(1.0 - sinThetaI * sinThetaI);
    float phi = atan2(wi.z, wi.y) - o.phiO;
    float pdf = 0.0;
    [unroll]
    for (int p = 0; p < HC_PMAX; ++p) {
        float sOp, cOp;
        hcTilt(hp, p, o.sinThetaO, o.cosThetaO, sOp, cOp);
        pdf += hcMp(cosThetaI, cOp, sinThetaI, sOp, hcVariance(hp, p)) * o.apPdf[p] * hcNp(phi, o.phi[p], hp.s);
    }
    pdf += hcMp(cosThetaI, o.cosThetaO, sinThetaI, o.sinThetaO, hp.v.w) * o.apPdf[3] * CV_INV_TWO_PI;
    return pdf;
}

// Exact importance sampling: lobe by A_p luminance (u.x), M_p by its inverse CDF (u.y, u.z: d'Eon / Chiang),
// N_p by the inverse trimmed-logistic CDF (u.w; uniform for the residual lobe).
HairChiangSample sampleHairChiang(HairChiangParams hp, float3 wo, float4 u) {
    HairChiangSample r;
    r.wi = float3(0.0, 0.0, 1.0);
    r.weight = float3(0.0, 0.0, 0.0);
    r.pdf = 0.0;
    r.lobe = 0;
    r.valid = false;
    HcOutgoing o = hcOutgoing(hp, wo);

    // 1. lobe
    float ux = clamp(u.x, 0.0, 0.99999994);
    int p = 3;
    float acc = 0.0;
    [unroll]
    for (int i = 0; i < 3; ++i) {
        if (p == 3 && ux < acc + o.apPdf[i]) {
            p = i;
        }
        if (p == 3) acc += o.apPdf[i];
    }
    if (o.apPdf[p] <= 0.0) return r;

    // 2. longitudinal (tilted about the lobe's cuticle angle)
    float sOp, cOp;
    hcTilt(hp, p, o.sinThetaO, o.cosThetaO, sOp, cOp);
    float vp = hcVariance(hp, p);
    float u1 = max(u.y, 1e-5);
    float cosTheta = clamp(1.0 + vp * log(u1 + (1.0 - u1) * exp(-2.0 / vp)), -1.0, 1.0);
    float sinTheta = cvSafeSqrt(1.0 - cosTheta * cosTheta);
    float cosPhi = cos(CV_TWO_PI * u.z);
    float sinThetaI = clamp(-cosTheta * sOp + sinTheta * cosPhi * cOp, -1.0, 1.0);
    float cosThetaI = cvSafeSqrt(1.0 - sinThetaI * sinThetaI);

    // 3. azimuthal
    float dphi = (p < HC_PMAX)
        ? o.phi[p] + hcSampleTrimmedLogistic(u.w, hp.s, -CV_PI, CV_PI)
        : CV_TWO_PI * u.w;
    float phiI = o.phiO + dphi;
    r.wi = float3(sinThetaI, cosThetaI * cos(phiI), cosThetaI * sin(phiI));

    HairChiangEval e = evalHairChiang(hp, wo, r.wi);
    r.pdf = e.pdf;
    r.lobe = p;
    if (!(e.pdf > 0.0) || isinf(e.pdf)) return r;
    float3 w = e.fCos / e.pdf;
    if (any(isnan(w)) || any(isinf(w))) return r;
    r.weight = w;
    r.valid = true;
    return r;
}

// World-space convenience wrappers (tangent from CurveHit, wo/wi world directions).
HairChiangEval evalHairChiangWorld(HairChiangParams hp, float3 tangent, float3 woW, float3 wiW) {
    HairFrame f = hairFrame(tangent, woW);
    return evalHairChiang(hp, hairToLocal(f, woW), hairToLocal(f, wiW));
}

HairChiangSample sampleHairChiangWorld(HairChiangParams hp, float3 tangent, float3 woW, float4 u, out float3 wiW) {
    HairFrame f = hairFrame(tangent, woW);
    HairChiangSample s = sampleHairChiang(hp, hairToLocal(f, woW), u);
    wiW = hairToWorld(f, s.wi);
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// GPU curve segment buffer + procedural-AABB curve BLAS helper
// ---------------------------------------------------------------------------------------------------------------
// One segment by itself, as cvLoad gives it.
struct GpuCurveSegment {
    float4 p[4];     // control points, w = radius (Bezier / B-spline / Catmull-Rom / linear per `basis`)
    uint basisStrand;  // CV_BASIS_* in bits 0..1 (cvSegBasis), the segment's strand in the rest (cvSegStrand)
    uint flags;      // CV_SHAPE_* in bit 0; bits 2..16 / 17..31 the strand parameter at the ends (common.slang cvStrandRange)
    uint color0;     // the strand colour at u = 0 / 1 (GpuVertex colorRgba8 encoding)
    uint color1;
};

uint cvSegBasis(GpuCurveSegment s) { return s.basisStrand & 3u; }

// Which of its mesh's strands the segment is of, counting those with a segment (scene.h RtCurveSegment::basisStrand).
uint cvSegStrand(GpuCurveSegment s) { return s.basisStrand >> 2u; }

// gCvSegments holds rows of 16 bytes (engine strand_rows.rs, which says how they lie): a mesh's first three are its CvSheet,
// every place in them counted from the first of all, `base`.
static const uint CV_FLAG_COLOURS_VARY = 2u;  // the colour word is the place of two colours, not one
static const uint CV_EVEN = 1u;               // each strand made alike: no row a segment
static const uint CV_SMALL = 2u;              // its points take 8 bytes, a stretch's 16 more
static const uint CV_RIBBON = 4u;             // even: its strands are ribbons (cvLoad gives each segment's own flags)
static const uint CV_HEAD = 3u;
static const uint CV_BOX_SHIFT = 8u;

struct CvSheet {
    uint kind;         // CV_EVEN, CV_SMALL, CV_RIBBON; above them (CV_BOX_SHIFT) how many segments a BLAS box holds
    uint basis;
    uint perStrand;    // even: stretches, segments and points a strand
    uint segsStrand;
    uint pointsStrand;
    uint segs;
    uint shift;        // point >> shift: its stretch
    uint points;       // rows
    uint stretches;
    uint colours;      // words
    uint coloursStrand;
    uint flags;
    float radiusUnit;
};

CvSheet cvSheet(StructuredBuffer<uint4> rows, uint base) {
    uint4 a = rows[base], b = rows[base + 1u], c = rows[base + 2u];
    CvSheet h;
    h.kind = a.x;
    h.basis = a.y & 3u;
    h.perStrand = a.y >> 2u;
    h.segsStrand = a.z;
    h.segs = a.w;
    h.pointsStrand = b.x;
    h.shift = b.y;
    h.points = b.z;
    h.stretches = b.w;
    h.colours = c.x;
    h.coloursStrand = c.y;
    h.flags = c.z;
    h.radiusUnit = asfloat(c.w);
    return h;
}

// A mesh's segments.
uint cvSegments(StructuredBuffer<uint4> rows, uint base) { return rows[base].w; }

// The three signed 16-bit numbers of a small point's two words.
int3 cvSmallPoint(uint2 q) {
    return int3(int(q.x << 16u) >> 16, int(q.x) >> 16, int(q.y << 16u) >> 16);
}

// A small point: its stretch's middle and count, its two words, what a radius counts in.
float4 cvPlace(float4 mid, uint2 q, float radiusUnit) {
    return float4(mid.xyz + mid.w * float3(cvSmallPoint(q)), float(int(q.y) >> 16) * radiusUnit);
}

// The first control point of an even strand's segment `k`, from the strand's first; its last is `cvLast` past it.
uint cvFirstPoint(uint basis, uint k) { return basis == CV_BASIS_BEZIER ? 3u * k : k; }
uint cvLast(uint basis) { return basis == CV_BASIS_LINEAR ? 1u : 3u; }

uint cvWord(StructuredBuffer<uint4> rows, uint base, uint at) { return rows[base + (at >> 2u)][at & 3u]; }

// A segment's basis and strand (GpuCurveSegment.basisStrand) alone.
uint cvLoadBasisStrand(StructuredBuffer<uint4> rows, uint base, uint i) {
    uint4 a = rows[base];
    if ((a.x & CV_EVEN) == 0u) return rows[base + CV_HEAD + i].y;
    return (a.y & 3u) | ((i / a.z) << 2u);
}

// Four control points of strand `strand` of an even sheet, from its segment `k` on (the last one again where the basis has
// fewer): each row of them read once. `held`, `mid`: the stretch read last, for who goes on along the strand.
void cvStrandPoints(StructuredBuffer<uint4> rows, uint base, CvSheet h, uint strand, uint k, inout uint held, inout float4 mid, out float4 p[4]) {
    uint from = cvFirstPoint(h.basis, k);
    uint last = cvLast(h.basis);
    uint w = strand * h.pointsStrand + from;
    if ((h.kind & CV_SMALL) == 0u) {
        uint at = base + h.points + w;
        p[0] = asfloat(rows[at]);
        p[1] = asfloat(rows[at + 1u]);
        p[2] = p[1];
        p[3] = p[1];
        if (last == 3u) {
            p[2] = asfloat(rows[at + 2u]);
            p[3] = asfloat(rows[at + 3u]);
        }
        return;
    }
    // two points a row: a first one in the second half of its row takes a row more
    uint row = base + h.points + (w >> 1u);
    bool half_ = (w & 1u) != 0u;
    uint4 a = rows[row];
    uint2 q[4];
    q[0] = half_ ? a.zw : a.xy;
    if (last == 3u) {
        uint4 b = rows[row + 1u];
        if (half_) {
            q[1] = b.xy;
            q[2] = b.zw;
            q[3] = rows[row + 2u].xy;
        } else {
            q[1] = a.zw;
            q[2] = b.xy;
            q[3] = b.zw;
        }
    } else {
        q[1] = a.zw;
        if (half_) q[1] = rows[row + 1u].xy;
        q[2] = q[1];
        q[3] = q[1];
    }
    uint middles = base + h.stretches + strand * h.perStrand;
    if (h.perStrand == 1u) {
        if (held != 0u) {
            held = 0u;
            mid = asfloat(rows[middles]);
        }
        [unroll] for (uint c = 0u; c < 4u; ++c) p[c] = cvPlace(mid, q[c], h.radiusUnit);
        return;
    }
    [unroll] for (uint c = 0u; c < 4u; ++c) {
        uint in_ = (from + min(c, last)) >> h.shift;
        if (in_ != held) {
            held = in_;
            mid = asfloat(rows[middles + held]);
        }
        p[c] = cvPlace(mid, q[c], h.radiusUnit);
    }
}

// The control points of a segment with a row `r` of its own.
void cvRowPoints(StructuredBuffer<uint4> rows, uint base, uint4 r, out float4 p[4]) {
    uint at = base + r.x;
    p[0] = asfloat(rows[at]);
    p[1] = asfloat(rows[at + 1u]);
    p[2] = p[1];
    p[3] = p[1];
    if (cvLast(r.y & 3u) == 3u) {
        p[2] = asfloat(rows[at + 2u]);
        p[3] = asfloat(rows[at + 3u]);
    }
}

GpuCurveSegment cvLoad(StructuredBuffer<uint4> rows, uint base, uint i) {
    CvSheet h = cvSheet(rows, base);
    GpuCurveSegment s;
    if ((h.kind & CV_EVEN) == 0u) {
        uint4 r = rows[base + CV_HEAD + i];
        s.basisStrand = r.y;
        s.flags = r.z & ~CV_FLAG_COLOURS_VARY;
        cvRowPoints(rows, base, r, s.p);
        bool vary = (r.z & CV_FLAG_COLOURS_VARY) != 0u;
        s.color0 = vary ? cvWord(rows, base, r.w) : r.w;
        s.color1 = vary ? cvWord(rows, base, r.w + 1u) : r.w;
        return s;
    }
    uint strand = i / h.segsStrand;
    uint k = i - strand * h.segsStrand;
    s.basisStrand = h.basis | (strand << 2u);
    s.flags = cvWord(rows, base, h.flags + k);
    uint held = 0xffffffffu;
    float4 mid = float4(0.0, 0.0, 0.0, 0.0);
    cvStrandPoints(rows, base, h, strand, k, held, mid, s.p);
    uint colour = h.colours + strand * h.coloursStrand + (h.coloursStrand > 1u ? k : 0u);
    s.color0 = cvWord(rows, base, colour);
    s.color1 = h.coloursStrand > 1u ? cvWord(rows, base, colour + 1u) : s.color0;
    return s;
}

CurveHit intersectCurveSegment(GpuCurveSegment sgm, float3 ro, float3 rd, float tMin, float tMax) {
    if ((sgm.flags & CV_FLAG_SHAPE_MASK) == CV_SHAPE_RIBBON) {
        return intersectRibbonCurve(ro, rd, tMin, tMax, sgm.p[0], sgm.p[1], sgm.p[2], sgm.p[3], cvSegBasis(sgm));
    }
    if (cvSegBasis(sgm) == CV_BASIS_LINEAR) {
        return intersectLinearCurve(ro, rd, tMin, tMax, sgm.p[0].xyz, sgm.p[0].w, sgm.p[1].xyz, sgm.p[1].w);
    }
    return intersectCubicCurveBasis(ro, rd, tMin, tMax, sgm.p[0], sgm.p[1], sgm.p[2], sgm.p[3], cvSegBasis(sgm));
}

// The segments in box `box` of a mesh's BLAS: the first of them, and how many follow each other there. One each, unless its
// even strands were packed with more (curves.rs segments_a_box); a box never holds two strands'.
uint2 cvBoxRun(StructuredBuffer<uint4> rows, uint base, uint box) {
    uint4 a = rows[base];
    uint each = a.x >> CV_BOX_SHIFT;
    if (each < 2u) return uint2(box, 1u);
    uint boxes = (a.z + each - 1u) / each;
    uint strand = box / boxes;
    uint k = (box - strand * boxes) * each;
    return uint2(strand * a.z + k, min(each, a.z - k));
}

// A box being read: the sheet once, which strand and which of its segments come first, and the stretch read last.
struct CvBox {
    CvSheet h;
    uint strand;  // (0 where each segment has a row of its own)
    uint k;
    uint count;
    uint held;
    float4 mid;
};

CvBox cvBoxOf(StructuredBuffer<uint4> rows, uint base, uint box) {
    CvBox b;
    b.h = cvSheet(rows, base);
    b.strand = 0u;
    b.k = box;
    b.count = 1u;
    if ((b.h.kind & CV_EVEN) != 0u) {
        uint each = max(b.h.kind >> CV_BOX_SHIFT, 1u);
        uint boxes = (b.h.segsStrand + each - 1u) / each;
        b.strand = box / boxes;
        b.k = (box - b.strand * boxes) * each;
        b.count = min(each, b.h.segsStrand - b.k);
    }
    b.held = 0xffffffffu;
    b.mid = float4(0.0, 0.0, 0.0, 0.0);
    return b;
}

// The mesh's number of the box's first segment.
uint cvBoxFirst(CvBox b) { return b.strand * b.h.segsStrand + b.k; }

// Segment `j` of the box as far as its shape goes: control points, basis, strand and round or ribbon. Most boxes a ray
// meets are missed: its colours and where it is along the strand are read of the hit alone (cvLoad).
GpuCurveSegment cvBoxSegment(StructuredBuffer<uint4> rows, uint base, inout CvBox b, uint j) {
    GpuCurveSegment s;
    s.color0 = 0u;
    s.color1 = 0u;
    if ((b.h.kind & CV_EVEN) == 0u) {
        uint4 r = rows[base + CV_HEAD + b.k + j];
        s.basisStrand = r.y;
        s.flags = r.z & CV_FLAG_SHAPE_MASK;
        cvRowPoints(rows, base, r, s.p);
        return s;
    }
    s.basisStrand = b.h.basis | (b.strand << 2u);
    s.flags = (b.h.kind & CV_RIBBON) != 0u ? CV_SHAPE_RIBBON : CV_SHAPE_ROUND;
    cvStrandPoints(rows, base, b.h, b.strand, b.k + j, b.held, b.mid, s.p);
    return s;
}

// The closest hit in box `box`, and which of its segments has it.
CurveHit cvIntersectBox(StructuredBuffer<uint4> rows, uint base, uint box, float3 ro, float3 rd, float tMin, float tMax, out uint which) {
    CvBox b = cvBoxOf(rows, base, box);
    CurveHit best = cvMiss();
    which = 0u;
    for (uint k = 0u; k < b.count; ++k) {
        CurveHit h = intersectCurveSegment(cvBoxSegment(rows, base, b, k), ro, rd, tMin, tMax);
        if (h.hit && h.t < tMax) {
            tMax = h.t;
            best = h;
            which = k;
        }
    }
    return best;
}

// Conservative world AABB of a segment (what accel.rs should feed the procedural BLAS).
void curveSegmentBounds(GpuCurveSegment sgm, out float3 lo, out float3 hi) {
    float4 c0 = sgm.p[0], c1 = sgm.p[1], c2 = sgm.p[2], c3 = sgm.p[3];
    if (cvSegBasis(sgm) == CV_BASIS_LINEAR) {
        c2 = c1;
        c3 = c1;
        c1 = c0;
    } else {
        cvToBezier(cvSegBasis(sgm), c0, c1, c2, c3);
    }
    float r = max(max(c0.w, c1.w), max(c2.w, c3.w));
    lo = min(min(c0.xyz, c1.xyz), min(c2.xyz, c3.xyz)) - r;
    hi = max(max(c0.xyz, c1.xyz), max(c2.xyz, c3.xyz)) + r;
}

#ifndef CV_ENABLE_TRACE
#define CV_ENABLE_TRACE 1 // 0: no gCvSegments binding (BSDF-only users, e.g. bsdf.slang)
#endif
#if CV_ENABLE_TRACE
[[vk::binding(CV_BIND_SEGMENTS, CV_SET)]] StructuredBuffer<uint4> gCvSegments;  // rows: cvLoad

#endif // CV_ENABLE_TRACE

// ---------------------------------------------------------------------------------------------------------------
// Kernels: brute-force curve intersection (validation / small grooms) and the Chiang white-furnace self-test
// ---------------------------------------------------------------------------------------------------------------
#if CV_ENABLE_KERNELS

struct CurveRay {
    float4 originTMin;
    float4 dirTMax;
};

struct CurveHitRecord {
    float4 tuvSeg;   // t, u, v, asfloat(segment index or 0xffffffff)
    float4 normal;   // xyz
    float4 tangent;  // xyz
};

struct CurveParams {
    uint rayCount;
    uint segmentCount;
    uint furnaceSamples; // samples per furnace thread
    uint seed;
    float4 hair;         // betaM, betaN, alpha (radians), eta
    float4 sigmaA;       // xyz (0 for the white furnace)
};

[[vk::binding(CV_BIND_RAYS, CV_SET)]] StructuredBuffer<CurveRay> gCvRays;
[[vk::binding(CV_BIND_HITS, CV_SET)]] RWStructuredBuffer<CurveHitRecord> gCvHits;
[[vk::binding(CV_BIND_PARAMS, CV_SET)]] ConstantBuffer<CurveParams> gCvParams;
[[vk::binding(CV_BIND_FURNACE, CV_SET)]] RWStructuredBuffer<float4> gCvFurnace;

[shader("compute")]
[numthreads(64, 1, 1)]
void csCurveIntersect(uint3 tid : SV_DispatchThreadID) {
    uint i = tid.x;
    if (i >= gCvParams.rayCount) return;
    CurveRay ray = gCvRays[i];
    float tMax = ray.dirTMax.w;
    CurveHit best = cvMiss();
    uint bestSeg = 0xffffffffu;
    for (uint s = 0u; s < gCvParams.segmentCount; ++s) {
        CurveHit h = intersectCurveSegment(cvLoad(gCvSegments, 0u, s), ray.originTMin.xyz, ray.dirTMax.xyz, ray.originTMin.w, tMax);
        if (h.hit && h.t < tMax) {
            tMax = h.t;
            best = h;
            bestSeg = s;
        }
    }
    CurveHitRecord rec;
    rec.tuvSeg = float4(best.hit ? best.t : -1.0, best.u, best.v, asfloat(bestSeg));
    rec.normal = float4(best.normal, 0.0);
    rec.tangent = float4(best.tangent, 0.0);
    gCvHits[i] = rec;
}

uint cvPcg(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint w = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (w >> 22u) ^ w;
}
float cvRand(inout uint state) { return float(cvPcg(state) >> 8u) * (1.0 / 16777216.0); }

// One thread = one (theta_o, h) pair; writes (mean weight luminance (=1 for sigma_a = 0), max weight luminance,
// invalid/NaN count, mean |pdfHairChiang - sample pdf| / pdf).
[shader("compute")]
[numthreads(64, 1, 1)]
void csHairFurnace(uint3 tid : SV_DispatchThreadID) {
    uint state = tid.x * 9781u + gCvParams.seed * 6271u + 1u;
    float h = -1.0 + 2.0 * cvRand(state);
    float sinThetaO = -0.99 + 1.98 * cvRand(state);
    float phiO = CV_TWO_PI * cvRand(state);
    float cosThetaO = cvSafeSqrt(1.0 - sinThetaO * sinThetaO);
    float3 wo = float3(sinThetaO, cosThetaO * cos(phiO), cosThetaO * sin(phiO));
    HairChiangParams hp = hairChiangSetup(gCvParams.sigmaA.xyz, gCvParams.hair.w, h,
                                          gCvParams.hair.x, gCvParams.hair.y, gCvParams.hair.z);
    float sumW = 0.0;
    float maxW = 0.0;
    float bad = 0.0;
    float pdfErr = 0.0;
    uint n = max(gCvParams.furnaceSamples, 1u);
    for (uint k = 0u; k < n; ++k) {
        float4 u = float4(cvRand(state), cvRand(state), cvRand(state), cvRand(state));
        HairChiangSample s = sampleHairChiang(hp, wo, u);
        if (!s.valid) {
            bad += 1.0;
            continue;
        }
        float wl = hcLuminance(s.weight);
        sumW += wl;
        maxW = max(maxW, wl);
        float p2 = pdfHairChiang(hp, wo, s.wi);
        pdfErr += abs(p2 - s.pdf) / max(s.pdf, 1e-20);
    }
    gCvFurnace[tid.x] = float4(sumW / float(n), maxW, bad, pdfErr / float(n));
}

#endif // CV_ENABLE_KERNELS

#endif // LUNA_CURVES_SLANG
