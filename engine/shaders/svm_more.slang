// The node programs' less used steps, each as Cycles computes it (kernel/svm/*.h, Apache-2.0): spaces, the camera and the
// path, Vector Rotate, Vector Curves, Magic, Radial Tiling, Gabor, Wireframe, Raycast, and the maths past the common ones.
// svm.slang includes this and runs steps 30 and up through svmMore. A shader is built without what most scenes never use,
// and a scene that uses it binds one built with it (svm_uses.rs):
//   SVM_MORE 0: none of the steps here, nor the maths from svmMathMore / svmVectorMathMore (Material's everyday shader);
//   SVM_RARE 0: none of the steps from 34 up, which are large (the path tracer's kernels without the bevel).
#ifndef SVM_MORE
#define SVM_MORE 1
#endif
#ifndef SVM_RARE
#define SVM_RARE (SVM_MORE && RT_ENABLE_BEVEL)
#endif

static const uint SVM_SPACE       = 30u;
static const uint SVM_RAY         = 31u;
static const uint SVM_ROTATE      = 32u;
static const uint SVM_CURVES      = 33u;
static const uint SVM_MAGIC_TEX   = 34u;
static const uint SVM_RADIAL_TILE = 35u;
static const uint SVM_GABOR_TEX   = 36u;
static const uint SVM_WIREFRAME   = 37u;
static const uint SVM_RAYCAST     = 38u;

float svmSqr(float a) { return a * a; }
float svmSafeDiv(float a, float b) { return b != 0.0 ? a / b : 0.0; }
float3 svmSafeDiv3(float3 a, float3 b) { return float3(svmSafeDiv(a.x, b.x), svmSafeDiv(a.y, b.y), svmSafeDiv(a.z, b.z)); }
float3 svmSafeNormalize(float3 a) { float l = length(a); return l > 0.0 ? a / l : a; }
float svmTruncate(float a) { return a >= 0.0 ? floor(a) : ceil(a); }
float svmPow(float a, float b) {   // Cycles' safe_powf: a number below 0 only to a whole power
    if (a > 0.0) return pow(a, b);
    if (a == 0.0) return b == 0.0 ? 1.0 : 0.0;
    if (b != svmTruncate(b)) return 0.0;
    float m = pow(-a, b);
    return (int(b) & 1) != 0 ? -m : m;
}
float svmWrap(float v, float hi, float lo) {
    float range = hi - lo;
    return range != 0.0 ? v - range * floor((v - lo) / range) : lo;
}
float svmSmoothMin(float a, float b, float k) {
    if (k == 0.0) return min(a, b);
    float h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * h * k * (1.0 / 6.0);
}

// svmRotateEuler undone (Cycles' transform_direction_transposed of the same turn)
float3 svmRotateEulerBack(float3 v, float3 euler) {
    float sx = sin(euler.x), cx = cos(euler.x);
    float sy = sin(euler.y), cy = cos(euler.y);
    float sz = sin(euler.z), cz = cos(euler.z);
    v = float3(v.x * cz + v.y * sz, -v.x * sz + v.y * cz, v.z);
    v = float3(v.x * cy - v.z * sy, v.y, v.x * sy + v.z * cy);
    return float3(v.x, v.y * cx + v.z * sx, -v.y * sx + v.z * cx);
}

int svmGcd(int a, int b) {
    a = abs(a);
    b = abs(b);
    [loop]
    for (uint i = 0u; i < 48u && b != 0; ++i) {
        int t = b;
        b = a % b;
        a = t;
    }
    return a;
}

// Math from 24 up (material.cpp's table), Integer Math from 48, Boolean Math from 64
float svmMathMore(uint op, float a, float b, float c) {
    switch (op) {
        case 24u: return asin(clamp(a, -1.0, 1.0));
        case 25u: return acos(clamp(a, -1.0, 1.0));
        case 26u: return atan(a);
        case 27u: return a == 0.0 && b == 0.0 ? 0.0 : atan2(a, b);
        case 28u: return a > 0.0 ? 1.0 / sqrt(a) : 0.0;
        case 29u: return svmTruncate(a);
        case 30u: return floor(svmSafeDiv(a, b)) * b;
        case 31u: return svmWrap(a, b, c);
        case 32u: return b != 0.0 ? abs(frac((a - b) / (b * 2.0)) * b * 2.0 - b) : 0.0;
        case 33u: return a == b || abs(a - b) <= max(c, 1.1920929e-7) ? 1.0 : 0.0;
        case 34u: return -svmSmoothMin(-a, -b, c);
        case 35u: return a * (PI / 180.0);
        case 36u: return a * (180.0 / PI);
        case 37u: return sinh(a);
        case 38u: return cosh(a);
        case 39u: return tanh(a);
        case 40u: return b != 0.0 ? a - b * svmTruncate(a / b) : 0.0;
        default: break;
    }
    if (op >= 64u) {
        bool x = a != 0.0, y = b != 0.0, r = false;
        if (op == 64u) r = x && y;
        else if (op == 65u) r = x || y;
        else if (op == 66u) r = !x;
        else if (op == 67u) r = !(x && y);
        else if (op == 68u) r = !(x || y);
        else if (op == 69u) r = x == y;
        else if (op == 70u) r = x != y;
        else if (op == 71u) r = !x || y;
        else r = x && !y;
        return r ? 1.0 : 0.0;
    }
    int i = int(a), j = int(b);
    if (op == 48u) return j != 0 ? float(i / j) : 0.0;
    if (op == 49u) return j != 0 ? floor(float(i) / float(j)) : 0.0;
    if (op == 50u) return j != 0 ? ceil(float(i) / float(j)) : 0.0;
    if (op == 51u) return j != 0 ? sign(float(i)) * sign(float(j)) * floor(abs(float(i) / float(j)) + 0.5) : 0.0;
    int g = svmGcd(i, j);
    if (op == 52u) return float(g);
    return g != 0 ? float(abs(i / g * j)) : 0.0;
}

// Vector Math from 21 up
float3 svmVectorMathMore(uint op, float3 a, float3 b, float3 c, float s) {
    switch (op) {
        case 21u: return a * b + c;
        case 22u: { float l = dot(b, b); return l != 0.0 ? b * (dot(a, b) / l) : float3(0.0); }
        case 23u: {
            float3 n = svmSafeNormalize(b);
            float d = dot(n, a), k = 1.0 - s * s * (1.0 - d * d);
            return k < 0.0 ? float3(0.0) : s * a - (s * d + sqrt(k)) * n;
        }
        case 24u: return dot(c, b) < 0.0 ? a : -a;
        case 25u: return float3(svmWrap(a.x, b.x, c.x), svmWrap(a.y, b.y, c.y), svmWrap(a.z, b.z, c.z));
        case 26u: return floor(svmSafeDiv3(a, b)) * b;
        case 27u: return float3(svmPow(a.x, b.x), svmPow(a.y, b.y), svmPow(a.z, b.z));
        case 28u: return float3(sign(a));
        case 29u: return floor(a + 0.5);
        default: {
            float3 q = svmSafeDiv3(a, b);
            return a - b * float3(svmTruncate(q.x), svmTruncate(q.y), svmTruncate(q.z));
        }
    }
}

// A normal of the world in the item's own space: M^T n (a direction goes by the inverse, instWorldToObjectDir)
float3 svmNormalToObject(GpuInstance inst, float3 n) {
    return svmSafeNormalize(inst.modelRow0.xyz * n.x + inst.modelRow1.xyz * n.y + inst.modelRow2.xyz * n.z);
}

float3 svmToCamera(float3 d) {   // x right, y up, z into the picture (Cycles' camera space)
    return float3(dot(d, gCam.camRightFov.xyz), dot(d, gCam.camUpAspect.xyz), dot(d, gCam.camForwardFocus.xyz));
}

// Vector Transform. kind: 0 a point, 1 a direction, 2 a normal; from / to: 0 the world, 1 the item, 2 the camera
float3 svmSpaces(float3 v, uint kind, uint from, uint to, GpuInstance inst) {
    if (from == to) return v;
    if (from == 1u) {
        if (kind == 0u) v = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v);
        else if (kind == 1u) v = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, v);
        else v = svmSafeNormalize(transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, v));
    } else if (from == 2u) {
        v = gCam.camRightFov.xyz * v.x + gCam.camUpAspect.xyz * v.y + gCam.camForwardFocus.xyz * v.z;
        if (kind == 0u) v += gCam.camPosNear.xyz;
        else if (kind == 2u) v = svmSafeNormalize(v);
    }
    if (to == 1u) {
        if (kind == 0u) v = instWorldToObjectPoint(inst, v);
        else if (kind == 1u) v = instWorldToObjectDir(inst, v);
        else v = svmNormalToObject(inst, v);
    } else if (to == 2u) {
        v = svmToCamera(kind == 0u ? v - gCam.camPosNear.xyz : v);
        if (kind == 2u) v = svmSafeNormalize(v);
    }
    return v;
}

// The point whose ball this is (Point Info; mesh.cpp makes each point of a cloud a ball, its normals those of a sphere):
// xyz its place in the world, w its radius; 0 on any other surface, as in Cycles.
float4 svmPointOf(HitSurface hit) {
    if (hit.isHair) return float4(0.0);
    GpuInstance inst = gInstances[hit.instanceIdx];
    float3 p[3], n[3];
    for (uint k = 0u; k < 3u; ++k) {
        GpuVertex v = gVertices[inst.vertexOffset + gIndices[inst.indexOffset + hit.primIdx * 3u + k]];
        p[k] = v.pos;
        n[k] = unpackVertexNormal(v.normalOct);
    }
    float turn = length(n[1] - n[0]);
    if (turn < 1e-3) return float4(0.0);
    float r = length(p[1] - p[0]) / turn;
    float3 mid = p[0] - n[0] * r;
    if (distance(mid, p[1] - n[1] * r) > 0.02 * r || distance(mid, p[2] - n[2] * r) > 0.02 * r) return float4(0.0);
    float scale = length(float3(inst.modelRow0.x, inst.modelRow1.x, inst.modelRow2.x));
    return float4(transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, mid), r * scale);
}

// Camera Data, Light Path (common.slang gPathKind: the ray that brought us here), Hair Info, Light Falloff
float3 svmRayInfo(uint what, HitSurface hit, float3 rayDir, float strength, float smooth) {
    float v = 0.0;
    if (what <= 2u) {
        float3 p = svmToCamera(hit.pos - gCam.camPosNear.xyz);
        if (what == 0u) return svmSafeNormalize(p);
        v = what == 1u ? p.z : length(p);
    } else if (what == 3u) {   // Texture Coordinate, Window: the place in the picture, 0..1 from its lower left corner
        float4 c = mul(gCam.viewProj, float4(hit.pos, 1.0));
        return c.w != 0.0 ? float3(c.xy / c.w * 0.5 + 0.5, 0.0) : float3(0.0);
    } else if (what == 4u) {   // Texture Coordinate, Reflection
        return reflect(rayDir, hit.shadeNormal);
    } else if (what >= 8u && what < 16u) {
        v = (gPathKind & (1u << (what - 8u))) != 0u ? 1.0 : 0.0;
    } else if (what == 16u) {
        v = hit.t;
    } else if (what >= 17u && what <= 21u) {
        v = float((gPathDepth >> (6u * (what - 17u))) & 63u);
    } else if (what == 32u) {
        v = hit.isHair ? 1.0 : 0.0;
    } else if (what == 33u) {
        if (!hit.isHair) return float3(0.0);
        float3 T = svmSafeNormalize(hit.tangent);
        return svmSafeNormalize(-rayDir + T * dot(T, rayDir));
    } else if (what >= 48u) {
        float4 ball = svmPointOf(hit);
        if (what == 48u) return ball.xyz;
        v = what == 49u ? ball.w : (ball.w > 0.0 ? svmHash31(floor(ball.xyz * 4096.0 + 0.5) * 0.37) : 0.0);
    } else {                   // 40 quadratic, 41 linear, 42 constant
        float sq = hit.t * hit.t;
        v = strength * (what == 41u ? hit.t : (what == 42u ? sq : 1.0));
        if (smooth > 0.0) v *= sq / (smooth + sq);
    }
    return float3(v);
}

float3 svmRotateAbout(float3 p, float3 axis, float angle) {
    float c = cos(angle), s = sin(angle);
    return p * c + cross(axis, p) * s + axis * (dot(axis, p) * (1.0 - c));
}

// One channel of a curves table (`n` rows from gSvmData[at]), straight on past its ends (rgb_ramp_lookup, extrapolate)
float svmCurveAt(uint at, uint n, uint axis, float f, bool past) {
    float last = float(n - 1u);
    if (past && (f < 0.0 || f > 1.0)) {
        float end = f < 0.0 ? gSvmData[at][axis] : gSvmData[at + n - 1u][axis];
        float next = f < 0.0 ? gSvmData[at + 1u][axis] : gSvmData[at + n - 2u][axis];
        return end + (end - next) * (f < 0.0 ? -f : f - 1.0) * last;
    }
    float g = saturate(f) * last;
    uint i = min(uint(g), n - 1u);
    float t = g - float(i);
    float a = gSvmData[at + i][axis];
    return t > 0.0 && i + 1u < n ? lerp(a, gSvmData[at + i + 1u][axis], t) : a;
}

float3 svmMagic(float3 p, float scale, uint n, float d) {
    p = fmod(p * scale, float3(TWO_PI));
    float x = sin((p.x + p.y + p.z) * 5.0);
    float y = cos((-p.x + p.y - p.z) * 5.0);
    float z = -cos((-p.x - p.y + p.z) * 5.0);
    if (n > 0u) { x *= d; y *= d; z *= d; y = -cos(x - y + z) * d; }
    if (n > 1u) x = cos(x - y - z) * d;
    if (n > 2u) z = sin(-x - y - z) * d;
    if (n > 3u) x = -cos(-x + y - z) * d;
    if (n > 4u) y = -sin(-x + y + z) * d;
    if (n > 5u) y = -cos(-x + y + z) * d;
    if (n > 6u) x = cos(x + y + z) * d;
    if (n > 7u) z = sin(x + y - z) * d;
    if (n > 8u) x = -cos(-x - y + z) * d;
    if (n > 9u) y = -sin(x - y + z) * d;
    if (d != 0.0) { x /= 2.0 * d; y /= 2.0 * d; z /= 2.0 * d; }
    return float3(0.5 - x, 0.5 - y, 0.5 - z);
}

// ---- Gabor (Lagae et al. 2009, Tavernier et al. 2019; its phase and strength, Tricard et al. 2019) ----
float svmHashF3(float3 k) {
    return float(svmCyclesHash3(asuint(k.x), asuint(k.y), asuint(k.z))) * (1.0 / 4294967295.0);
}
float svmHashF4(float4 k) {
    uint s = 0xdeadbeefu + (4u << 2u) + 13u;
    uint a = s + asuint(k.x), b = s + asuint(k.y), c = s + asuint(k.z);
    a -= c; a ^= svmRot(c, 4u); c += b;
    b -= a; b ^= svmRot(a, 6u); a += c;
    c -= b; c ^= svmRot(b, 8u); b += a;
    a -= c; a ^= svmRot(c, 16u); c += b;
    b -= a; b ^= svmRot(a, 19u); a += c;
    c -= b; c ^= svmRot(b, 4u); b += a;
    a += asuint(k.w);
    return float(svmLookup3Final(a, b, c)) * (1.0 / 4294967295.0);
}

float2 svmGaborKernel(float r2, float along) {
    float w = exp(-PI * r2) * (0.5 + 0.5 * cos(PI * r2));
    return w * float2(cos(TWO_PI * along), sin(TWO_PI * along));
}

float2 svmGabor2(float2 p, float frequency, float isotropy, float turn) {
    float2 cell = floor(p), at = p - cell, sum = float2(0.0);
    [loop]
    for (int n = 0; n < 72; ++n) {
        float2 off = float2(float((n / 8) % 3 - 1), float(n / 24 - 1));
        float2 c = cell + off;
        float k = float((n & 7) * 3);
        float2 q = at - off - float2(svmHashF3(float3(c, k + 1.0)), svmHashF3(float3(k + 1.0, c)));
        float r2 = dot(q, q);
        if (r2 >= 1.0) continue;
        float a = turn + (svmHashF3(float3(c, k)) - 0.5) * PI * isotropy;
        float2 v = svmGaborKernel(r2, frequency * dot(q, float2(cos(a), sin(a))));
        sum += svmHashF3(float3(c, k + 2.0)) < 0.5 ? -v : v;
    }
    return sum;
}

float2 svmGabor3(float3 p, float frequency, float isotropy, float3 way) {
    float3 cell = floor(p), at = p - cell;
    float2 sum = float2(0.0);
    float flat = length(way.xy);
    float lean = acos(clamp(way.z, -1.0, 1.0));
    float round = flat > 0.0 ? (way.y < 0.0 ? -1.0 : 1.0) * acos(clamp(way.x / flat, -1.0, 1.0)) : 0.0;
    [loop]
    for (int n = 0; n < 216; ++n) {
        float3 off = float3(float((n / 8) % 3 - 1), float((n / 24) % 3 - 1), float(n / 72 - 1));
        float3 c = cell + off;
        float k = float((n & 7) * 3);
        float m = k + 1.0;
        float3 q = at - off - float3(svmHashF4(float4(c, m)), svmHashF4(float4(c.z, c.x, m, c.y)), svmHashF4(float4(m, c.z, c.y, c.x)));
        float r2 = dot(q, q);
        if (r2 >= 1.0) continue;
        float3 dir = way;
        if (isotropy != 0.0) {
            float i = lean + svmHashF4(float4(c, k)) * PI * isotropy;
            float a = round + svmHashF4(float4(c.z, c.x, k, c.y)) * PI * isotropy;
            dir = float3(sin(i) * cos(a), sin(i) * sin(a), cos(i));
        }
        float2 v = svmGaborKernel(r2, frequency * dot(q, dir));
        sum += svmHashF4(float4(c, k + 2.0)) < 0.5 ? -v : v;
    }
    return sum;
}

float svmGabor(float3 p, uint sub, float scale, float frequency, float anisotropy, float turn, float3 way) {
    p *= scale;
    frequency = max(frequency, 0.001);
    float isotropy = 1.0 - saturate(anisotropy);
    bool deep = (sub & 4u) != 0u;
    float2 v = deep ? svmGabor3(p, frequency, isotropy, svmSafeNormalize(way)) : svmGabor2(p.xy, frequency, isotropy, turn);
    // six times the noise's spread: sqrt(8 kernels a cell * 1/2 * the kernel's own, 1/4 or 1 / (4 sqrt 2))
    float whole = 6.0 * sqrt(4.0 * (deep ? 0.17677669 : 0.25));
    uint gives = sub & 3u;
    if (gives == 0u) return v.y / whole * 0.5 + 0.5;
    if (gives == 1u) return (atan2(v.y, v.x) + PI) / TWO_PI;
    return length(v) / whole;
}

// 1 within half of `size` of one of its triangle's sides; pixels: `size` in the picture's pixels
float svmWire(HitSurface hit, float size, bool pixels) {
    if (hit.isHair) return 0.0;
    GpuInstance inst = gInstances[hit.instanceIdx];
    float half_ = 0.5 * size;
    if (pixels) {
        float across = hit.coneWidth;
        if (across <= 0.0) across = 2.0 * hit.t / max(abs(gCam.projMat[1][1]) * float(gCam.frameParams.y), 1e-6);
        half_ *= across;
    }
    float3 at[3];
    for (uint k = 0u; k < 3u; ++k) {
        float3 v = gVertices[inst.vertexOffset + gIndices[inst.indexOffset + hit.primIdx * 3u + k]].pos;
        at[k] = transformPoint3x4(inst.modelRow0, inst.modelRow1, inst.modelRow2, v);
    }
    for (uint i = 0u; i < 3u; ++i) {
        float3 edge = at[(i + 1u) % 3u] - at[i];
        float3 off = cross(edge, hit.pos - at[i]);
        if (dot(off, off) < dot(edge, edge) * half_ * half_) return 1.0;
    }
    return 0.0;
}

// ---- Radial Tiling (radial_tiling_shared.h) ----
float4
svmRadialUneven(bool calculate_r_gon_parameter_field,
                                           bool calculate_max_unit_parameter,
                                           bool normalize_r_gon_parameter,
                                           float r_gon_sides,
                                           float r_gon_roundness,
                                           float2 coord,
                                           float l_coord)
{
  
  float x_axis_A_coord = atan2(coord.y, coord.x) + (coord.y < 0.0 ? 1.0 : 0.0) * TWO_PI;
  float segment_divider_A_angle_bisector = PI / r_gon_sides;
  float segment_divider_A_next_segment_divider = 2.0 * segment_divider_A_angle_bisector;
  float segment_id = floor(x_axis_A_coord / segment_divider_A_next_segment_divider);
  float segment_divider_A_coord = x_axis_A_coord -
                                  segment_id * segment_divider_A_next_segment_divider;
  float segment_divider_A_bevel_start = segment_divider_A_angle_bisector -
                                        atan((1.0 - r_gon_roundness) *
                                              tan(segment_divider_A_angle_bisector));
  float last_angle_bisector_A_x_axis = PI -
                                       floor(r_gon_sides) * segment_divider_A_angle_bisector;
  float last_segment_divider_A_x_axis = 2.0 * last_angle_bisector_A_x_axis;
  float inner_last_bevel_start_A_x_axis = last_angle_bisector_A_x_axis -
                                          atan((1.0 - r_gon_roundness) *
                                                tan(last_angle_bisector_A_x_axis));
  float l_last_circle_radius = r_gon_roundness * tan(last_angle_bisector_A_x_axis) /
                               tan(0.5 * (segment_divider_A_angle_bisector +
                                                  last_angle_bisector_A_x_axis));
  float2 last_circle_center = float2(
      (cos(inner_last_bevel_start_A_x_axis) /
       cos(last_angle_bisector_A_x_axis - inner_last_bevel_start_A_x_axis)) -
          l_last_circle_radius * cos(last_angle_bisector_A_x_axis),
      l_last_circle_radius * sin(last_angle_bisector_A_x_axis) -
          (sin(inner_last_bevel_start_A_x_axis) /
           cos(last_angle_bisector_A_x_axis - inner_last_bevel_start_A_x_axis)));
  float2 outer_last_bevel_start = last_circle_center +
                                  l_last_circle_radius *
                                      float2(cos(segment_divider_A_angle_bisector),
                                                  sin(segment_divider_A_angle_bisector));
  float x_axis_A_outer_last_bevel_start = atan(outer_last_bevel_start.y /
                                                outer_last_bevel_start.x);
  float outer_last_bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                                  x_axis_A_outer_last_bevel_start;
  if ((x_axis_A_coord >= x_axis_A_outer_last_bevel_start) &&
      (x_axis_A_coord < TWO_PI - last_segment_divider_A_x_axis - x_axis_A_outer_last_bevel_start))
  {
    float bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                         segment_divider_A_bevel_start;
    if (((segment_divider_A_coord >= segment_divider_A_bevel_start) &&
         (segment_divider_A_coord <
          segment_divider_A_next_segment_divider - segment_divider_A_bevel_start)) ||
        (x_axis_A_coord >=
         TWO_PI - last_segment_divider_A_x_axis - segment_divider_A_bevel_start) ||
        (x_axis_A_coord < segment_divider_A_bevel_start))
    {
      float l_angle_bisector = 0.0;
      float r_gon_parameter = 0.0;
      float max_unit_parameter = 0.0;
      l_angle_bisector = l_coord *
                         cos(segment_divider_A_angle_bisector - segment_divider_A_coord);
      float spline_start_A_bevel_start = (1.0 - r_gon_roundness) *
                                         segment_divider_A_bevel_start;
      if ((x_axis_A_coord >=
           TWO_PI - last_segment_divider_A_x_axis - segment_divider_A_angle_bisector) ||
          (x_axis_A_coord < segment_divider_A_angle_bisector))
      {
        float effective_roundness = 1.0 - tan(segment_divider_A_angle_bisector -
                                                      x_axis_A_outer_last_bevel_start) /
                                                     tan(segment_divider_A_angle_bisector);
        float spline_start_outer_last_bevel_start = (1.0 - effective_roundness) *
                                                    x_axis_A_outer_last_bevel_start;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tan(abs(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    (0.5 * l_angle_bisector + 0.5) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
      }
      else {
        float spline_start_A_bevel_start = (1.0 - r_gon_roundness) *
                                           segment_divider_A_bevel_start;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tan(abs(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * (0.5 * l_angle_bisector + 0.5) +
                r_gon_roundness * segment_divider_A_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
      }
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = l_angle_bisector *
                          tan(abs(segment_divider_A_angle_bisector - segment_divider_A_coord));
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -1.0;
        }
        if (normalize_r_gon_parameter) {
          if ((x_axis_A_coord >=
               TWO_PI - last_segment_divider_A_x_axis - segment_divider_A_angle_bisector) ||
              (x_axis_A_coord < segment_divider_A_angle_bisector))
          {
            float effective_roundness = 1.0 - tan(segment_divider_A_angle_bisector -
                                                          x_axis_A_outer_last_bevel_start) /
                                                         tan(segment_divider_A_angle_bisector);
            float spline_start_outer_last_bevel_start = (1.0 - effective_roundness) *
                                                        x_axis_A_outer_last_bevel_start;
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    (0.5 * l_angle_bisector + 0.5) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
          else {
            float spline_start_A_bevel_start = (1.0 - r_gon_roundness) *
                                               segment_divider_A_bevel_start;
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * (0.5 * l_angle_bisector + 0.5) +
                r_gon_roundness * segment_divider_A_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                             r_gon_roundness * segment_divider_A_bevel_start;
      }
      return float4(l_angle_bisector,
                         r_gon_parameter,
                         max_unit_parameter,
                         segment_id * segment_divider_A_next_segment_divider +
                             segment_divider_A_angle_bisector);
    }
    else {
      
      float nearest_segment_divider_SA_coord = segment_divider_A_coord -
                                               (segment_divider_A_coord >
                                                     segment_divider_A_angle_bisector ? 1.0 : 0.0) *
                                                   segment_divider_A_next_segment_divider;
      float l_angle_bisector = 0.0;
      float r_gon_parameter = 0.0;
      float max_unit_parameter = 0.0;
      float l_circle_center = (1.0 - r_gon_roundness) /
                              cos(segment_divider_A_angle_bisector);
      float l_coord_R_l_bevel_start = cos(nearest_segment_divider_SA_coord) * l_circle_center +
                                      sqrt(svmSqr(cos(nearest_segment_divider_SA_coord) *
                                                l_circle_center) +
                                            svmSqr(r_gon_roundness) - svmSqr(l_circle_center));
      l_angle_bisector = l_coord / l_coord_R_l_bevel_start;
      float spline_start_A_bevel_start = (1.0 - r_gon_roundness) *
                                         segment_divider_A_bevel_start;
      if (calculate_r_gon_parameter_field) {
        float coord_A_bevel_start = segment_divider_A_bevel_start -
                                    abs(nearest_segment_divider_SA_coord);
        r_gon_parameter = l_coord * sin(bevel_start_A_angle_bisector);
        if (coord_A_bevel_start < spline_start_A_bevel_start) {
          r_gon_parameter += l_coord * cos(bevel_start_A_angle_bisector) * coord_A_bevel_start +
                             0.5 *
                                 (1.0 - l_coord * cos(bevel_start_A_angle_bisector)) *
                                 svmSqr(coord_A_bevel_start) / spline_start_A_bevel_start;
        }
        else {
          r_gon_parameter += spline_start_A_bevel_start *
                                 (0.5 * l_coord * cos(bevel_start_A_angle_bisector) -
                                  0.5) +
                             coord_A_bevel_start;
        }
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -1.0;
        }
        if (normalize_r_gon_parameter) {
          float normalize_based_on_l_angle_bisector =
              l_angle_bisector * tan(bevel_start_A_angle_bisector) +
              spline_start_A_bevel_start * (0.5 * l_angle_bisector + 0.5) +
              r_gon_roundness * segment_divider_A_bevel_start;
          float normalize_based_on_l_coord =
              l_coord * sin(bevel_start_A_angle_bisector) +
              spline_start_A_bevel_start *
                  (0.5 * l_coord * cos(bevel_start_A_angle_bisector) + 0.5) +
              r_gon_roundness * segment_divider_A_bevel_start;
          
          r_gon_parameter /= lerp(normalize_based_on_l_angle_bisector,
                                 normalize_based_on_l_coord,
                                 coord_A_bevel_start / segment_divider_A_bevel_start);
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                             r_gon_roundness * segment_divider_A_bevel_start;
      }
      return float4(l_angle_bisector,
                         r_gon_parameter,
                         max_unit_parameter,
                         segment_id * segment_divider_A_next_segment_divider +
                             segment_divider_A_angle_bisector);
    }
  }
  else {
    float inner_last_bevel_start_A_last_angle_bisector = last_angle_bisector_A_x_axis -
                                                         inner_last_bevel_start_A_x_axis;
    if ((x_axis_A_coord >=
         TWO_PI - last_segment_divider_A_x_axis + inner_last_bevel_start_A_x_axis) &&
        (x_axis_A_coord < TWO_PI - inner_last_bevel_start_A_x_axis))
    {
      float l_angle_bisector = 0.0;
      float r_gon_parameter = 0.0;
      float max_unit_parameter = 0.0;
      float l_angle_bisector_R_l_last_angle_bisector = cos(segment_divider_A_angle_bisector) /
                                                       cos(last_angle_bisector_A_x_axis);
      float l_last_angle_bisector = l_coord *
                                    cos(last_angle_bisector_A_x_axis - segment_divider_A_coord);
      l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;
      float spline_start_A_bevel_start = (1.0 - r_gon_roundness) *
                                         inner_last_bevel_start_A_x_axis;
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                          tan(abs(last_angle_bisector_A_x_axis - segment_divider_A_coord));
        if (segment_divider_A_coord < last_angle_bisector_A_x_axis) {
          r_gon_parameter *= -1.0;
        }
        if (normalize_r_gon_parameter) {
          float normalize_based_on_l_l_angle_bisector =
              l_angle_bisector_R_l_last_angle_bisector *
              (l_last_angle_bisector * tan(inner_last_bevel_start_A_last_angle_bisector) +
               spline_start_A_bevel_start * (0.5 * l_last_angle_bisector + 0.5) +
               r_gon_roundness * inner_last_bevel_start_A_x_axis);
          r_gon_parameter /= normalize_based_on_l_l_angle_bisector;
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = tan(inner_last_bevel_start_A_last_angle_bisector) +
                             l_angle_bisector_R_l_last_angle_bisector *
                                 (spline_start_A_bevel_start *
                                      ((0.5 / l_angle_bisector_R_l_last_angle_bisector) +
                                       0.5) +
                                  r_gon_roundness * inner_last_bevel_start_A_x_axis);
      }
      return float4(l_angle_bisector,
                         r_gon_parameter,
                         max_unit_parameter,
                         segment_id * segment_divider_A_next_segment_divider +
                             last_angle_bisector_A_x_axis);
    }
    else {
      
      float nearest_segment_divider_MSA_coord = atan2(coord.y, coord.x);
      if ((x_axis_A_coord >=
           TWO_PI - last_segment_divider_A_x_axis - x_axis_A_outer_last_bevel_start) &&
          (x_axis_A_coord < TWO_PI - last_angle_bisector_A_x_axis))
      {
        nearest_segment_divider_MSA_coord += last_segment_divider_A_x_axis;
        nearest_segment_divider_MSA_coord *= -1.0;
      }
      float l_angle_bisector = 0.0;
      float r_gon_parameter = 0.0;
      float max_unit_parameter = 0.0;
      float x_axis_A_angle_bisector = 0.0;
      float l_coord_R_l_last_angle_bisector =
          sin(nearest_segment_divider_MSA_coord) * last_circle_center.y +
          cos(nearest_segment_divider_MSA_coord) * last_circle_center.x +
          sqrt(svmSqr(sin(nearest_segment_divider_MSA_coord) * last_circle_center.y +
                    cos(nearest_segment_divider_MSA_coord) * last_circle_center.x) +
                svmSqr(l_last_circle_radius) - svmSqr(last_circle_center.x) - svmSqr(last_circle_center.y));
      float l_angle_bisector_R_l_last_angle_bisector = cos(segment_divider_A_angle_bisector) /
                                                       cos(last_angle_bisector_A_x_axis);
      float l_last_angle_bisector = l_coord / l_coord_R_l_last_angle_bisector;
      l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;
      if (nearest_segment_divider_MSA_coord < 0.0) {
        float spline_start_A_bevel_start = (1.0 - r_gon_roundness) *
                                           inner_last_bevel_start_A_x_axis;
        if (calculate_r_gon_parameter_field) {
          float coord_A_bevel_start = inner_last_bevel_start_A_x_axis -
                                      abs(nearest_segment_divider_MSA_coord);
          r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_coord *
                            sin(inner_last_bevel_start_A_last_angle_bisector);
          if (coord_A_bevel_start < spline_start_A_bevel_start) {
            r_gon_parameter +=
                l_angle_bisector_R_l_last_angle_bisector *
                (l_coord * cos(inner_last_bevel_start_A_last_angle_bisector) *
                     coord_A_bevel_start +
                 0.5 *
                     (1.0 - l_coord * cos(inner_last_bevel_start_A_last_angle_bisector)) *
                     svmSqr(coord_A_bevel_start) / spline_start_A_bevel_start);
          }
          else {
            r_gon_parameter += l_angle_bisector_R_l_last_angle_bisector *
                               (spline_start_A_bevel_start *
                                    (0.5 * l_coord *
                                         cos(inner_last_bevel_start_A_last_angle_bisector) -
                                     0.5) +
                                coord_A_bevel_start);
          }
          if (segment_divider_A_coord < last_angle_bisector_A_x_axis) {
            r_gon_parameter *= -1.0;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_l_angle_bisector =
                l_last_angle_bisector * tan(inner_last_bevel_start_A_last_angle_bisector) +
                spline_start_A_bevel_start * (0.5 * l_last_angle_bisector + 0.5) +
                r_gon_roundness * inner_last_bevel_start_A_x_axis;
            float normalize_based_on_l_coord =
                l_coord * sin(inner_last_bevel_start_A_last_angle_bisector) +
                spline_start_A_bevel_start *
                    (0.5 * l_coord * cos(inner_last_bevel_start_A_last_angle_bisector) +
                     0.5) +
                r_gon_roundness * inner_last_bevel_start_A_x_axis;
            
            r_gon_parameter /= l_angle_bisector_R_l_last_angle_bisector *
                               lerp(normalize_based_on_l_l_angle_bisector,
                                   normalize_based_on_l_coord,
                                   coord_A_bevel_start / inner_last_bevel_start_A_x_axis);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tan(inner_last_bevel_start_A_last_angle_bisector) +
                               l_angle_bisector_R_l_last_angle_bisector *
                                   (spline_start_A_bevel_start *
                                        ((0.5 / l_angle_bisector_R_l_last_angle_bisector) +
                                         0.5) +
                                    r_gon_roundness * inner_last_bevel_start_A_x_axis);
        }
        x_axis_A_angle_bisector = segment_id * segment_divider_A_next_segment_divider +
                                  last_angle_bisector_A_x_axis;
      }
      else {
        float effective_roundness = 1.0 - tan(segment_divider_A_angle_bisector -
                                                      x_axis_A_outer_last_bevel_start) /
                                                     tan(segment_divider_A_angle_bisector);
        float spline_start_outer_last_bevel_start = (1.0 - effective_roundness) *
                                                    x_axis_A_outer_last_bevel_start;
        if (calculate_r_gon_parameter_field) {
          float coord_A_bevel_start = x_axis_A_outer_last_bevel_start -
                                      abs(nearest_segment_divider_MSA_coord);
          r_gon_parameter = l_coord * sin(outer_last_bevel_start_A_angle_bisector);
          if (coord_A_bevel_start < spline_start_outer_last_bevel_start) {
            r_gon_parameter += l_coord * cos(outer_last_bevel_start_A_angle_bisector) *
                                   coord_A_bevel_start +
                               0.5 *
                                   (1.0 -
                                    l_coord * cos(outer_last_bevel_start_A_angle_bisector)) *
                                   svmSqr(coord_A_bevel_start) / spline_start_outer_last_bevel_start;
          }
          else {
            r_gon_parameter += spline_start_outer_last_bevel_start *
                                   (0.5 * l_coord *
                                        cos(outer_last_bevel_start_A_angle_bisector) -
                                    0.5) +
                               coord_A_bevel_start;
          }
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    (0.5 * l_angle_bisector + 0.5) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            float normalize_based_on_l_coord =
                l_coord * sin(outer_last_bevel_start_A_angle_bisector) +
                spline_start_outer_last_bevel_start *
                    (0.5 * l_coord * cos(outer_last_bevel_start_A_angle_bisector) +
                     0.5) +
                effective_roundness * x_axis_A_outer_last_bevel_start;
            
            r_gon_parameter /= lerp(normalize_based_on_l_angle_bisector,
                                   normalize_based_on_l_coord,
                                   coord_A_bevel_start / x_axis_A_outer_last_bevel_start);
          }
        }
        if (calculate_max_unit_parameter) {
          float bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                               segment_divider_A_bevel_start;
          float spline_start_A_bevel_start = (1.0 - r_gon_roundness) *
                                             segment_divider_A_bevel_start;
          max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                               r_gon_roundness * segment_divider_A_bevel_start;
        }
        x_axis_A_angle_bisector = segment_id * segment_divider_A_next_segment_divider +
                                  segment_divider_A_angle_bisector;
      }
      return float4(
          l_angle_bisector, r_gon_parameter, max_unit_parameter, x_axis_A_angle_bisector);
    }
  }
}

float4 svmRadial(bool calculate_r_gon_parameter_field,
                                          bool calculate_max_unit_parameter,
                                          bool normalize_r_gon_parameter,
                                          float r_gon_sides,
                                          float r_gon_roundness,
                                          float2 coord)
{
  
  float l_coord = sqrt(svmSqr(coord.x) + svmSqr(coord.y));
  float4 out_variables;
  if (frac(r_gon_sides) == 0.0) {
    float x_axis_A_coord = atan2(coord.y, coord.x) + (coord.y < 0.0 ? 1.0 : 0.0) * TWO_PI;
    float segment_divider_A_angle_bisector = PI / r_gon_sides;
    float segment_divider_A_next_segment_divider = 2.0 * segment_divider_A_angle_bisector;
    float segment_id = floor(x_axis_A_coord / segment_divider_A_next_segment_divider);
    float segment_divider_A_coord = x_axis_A_coord -
                                    segment_id * segment_divider_A_next_segment_divider;
    if (r_gon_roundness == 0.0) {
      float l_angle_bisector = 0.0;
      float r_gon_parameter = 0.0;
      float max_unit_parameter = 0.0;
      l_angle_bisector = l_coord *
                         cos(segment_divider_A_angle_bisector - segment_divider_A_coord);
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = l_angle_bisector *
                          tan(abs(segment_divider_A_angle_bisector - segment_divider_A_coord));
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -1.0;
        }
        if (normalize_r_gon_parameter && (r_gon_sides != 2.0) &&
            (l_angle_bisector != 0.0))
        {
          r_gon_parameter /= l_angle_bisector * tan(segment_divider_A_angle_bisector);
        }
      }
      if (calculate_max_unit_parameter) {
        max_unit_parameter = (r_gon_sides != 2.0) ? tan(segment_divider_A_angle_bisector) :
                                                           0.0;
      }
      out_variables = float4(l_angle_bisector,
                                  r_gon_parameter,
                                  max_unit_parameter,
                                  segment_id * segment_divider_A_next_segment_divider +
                                      segment_divider_A_angle_bisector);
    }
    else if (r_gon_roundness == 1.0) {
      float r_gon_parameter = 0.0;
      if (calculate_r_gon_parameter_field) {
        r_gon_parameter = abs(segment_divider_A_angle_bisector - segment_divider_A_coord);
        if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
          r_gon_parameter *= -1.0;
        }
        if (normalize_r_gon_parameter) {
          r_gon_parameter /= segment_divider_A_angle_bisector;
        }
      }
      out_variables = float4(l_coord,
                                  r_gon_parameter,
                                  segment_divider_A_angle_bisector,
                                  segment_id * segment_divider_A_next_segment_divider +
                                      segment_divider_A_angle_bisector);
    }
    else {
      float segment_divider_A_bevel_start = segment_divider_A_angle_bisector -
                                            atan((1.0 - r_gon_roundness) *
                                                  tan(segment_divider_A_angle_bisector));
      float bevel_start_A_angle_bisector = segment_divider_A_angle_bisector -
                                           segment_divider_A_bevel_start;
      if ((segment_divider_A_coord >=
           segment_divider_A_next_segment_divider - segment_divider_A_bevel_start) ||
          (segment_divider_A_coord < segment_divider_A_bevel_start))
      {
        
        float nearest_segment_divider_SA_coord = segment_divider_A_coord -
                                                 (segment_divider_A_coord >
                                                       segment_divider_A_angle_bisector ? 1.0 : 0.0) *
                                                     segment_divider_A_next_segment_divider;
        float l_angle_bisector = 0.0;
        float r_gon_parameter = 0.0;
        float max_unit_parameter = 0.0;
        float l_circle_center = (1.0 - r_gon_roundness) /
                                cos(segment_divider_A_angle_bisector);
        float l_coord_R_l_bevel_start = cos(nearest_segment_divider_SA_coord) * l_circle_center +
                                        sqrt(svmSqr(cos(nearest_segment_divider_SA_coord) *
                                                  l_circle_center) +
                                              svmSqr(r_gon_roundness) - svmSqr(l_circle_center));
        l_angle_bisector = l_coord / l_coord_R_l_bevel_start;
        float spline_start_A_bevel_start = (1.0 - r_gon_roundness) *
                                           segment_divider_A_bevel_start;
        if (calculate_r_gon_parameter_field) {
          float coord_A_bevel_start = segment_divider_A_bevel_start -
                                      abs(nearest_segment_divider_SA_coord);
          r_gon_parameter = l_coord * sin(bevel_start_A_angle_bisector);
          if (coord_A_bevel_start < spline_start_A_bevel_start) {
            r_gon_parameter += l_coord * cos(bevel_start_A_angle_bisector) * coord_A_bevel_start +
                               0.5 *
                                   (1.0 - l_coord * cos(bevel_start_A_angle_bisector)) *
                                   svmSqr(coord_A_bevel_start) / spline_start_A_bevel_start;
          }
          else {
            r_gon_parameter += spline_start_A_bevel_start *
                                   (0.5 * l_coord * cos(bevel_start_A_angle_bisector) -
                                    0.5) +
                               coord_A_bevel_start;
          }
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * (0.5 * l_angle_bisector + 0.5) +
                r_gon_roundness * segment_divider_A_bevel_start;
            float normalize_based_on_l_coord =
                l_coord * sin(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start *
                    (0.5 * l_coord * cos(bevel_start_A_angle_bisector) + 0.5) +
                r_gon_roundness * segment_divider_A_bevel_start;
            
            r_gon_parameter /= lerp(normalize_based_on_l_angle_bisector,
                                   normalize_based_on_l_coord,
                                   coord_A_bevel_start / segment_divider_A_bevel_start);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                               r_gon_roundness * segment_divider_A_bevel_start;
        }
        out_variables = float4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        segment_divider_A_angle_bisector);
      }
      else {
        float l_angle_bisector = 0.0;
        float r_gon_parameter = 0.0;
        float max_unit_parameter = 0.0;
        l_angle_bisector = l_coord *
                           cos(segment_divider_A_angle_bisector - segment_divider_A_coord);
        float spline_start_A_bevel_start = (1.0 - r_gon_roundness) *
                                           segment_divider_A_bevel_start;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tan(abs(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0;
          }
          if (normalize_r_gon_parameter) {
            float normalize_based_on_l_angle_bisector =
                l_angle_bisector * tan(bevel_start_A_angle_bisector) +
                spline_start_A_bevel_start * (0.5 * l_angle_bisector + 0.5) +
                r_gon_roundness * segment_divider_A_bevel_start;
            r_gon_parameter /= normalize_based_on_l_angle_bisector;
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tan(bevel_start_A_angle_bisector) + spline_start_A_bevel_start +
                               r_gon_roundness * segment_divider_A_bevel_start;
        }
        out_variables = float4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        segment_divider_A_angle_bisector);
      }
    }
  }
  else {
    if (r_gon_roundness == 0.0) {
      float x_axis_A_coord = atan2(coord.y, coord.x) + (coord.y < 0.0 ? 1.0 : 0.0) * TWO_PI;
      float segment_divider_A_angle_bisector = PI / r_gon_sides;
      float segment_divider_A_next_segment_divider = 2.0 * segment_divider_A_angle_bisector;
      float segment_id = floor(x_axis_A_coord / segment_divider_A_next_segment_divider);
      float segment_divider_A_coord = x_axis_A_coord -
                                      segment_id * segment_divider_A_next_segment_divider;
      float last_angle_bisector_A_x_axis = PI -
                                           floor(r_gon_sides) * segment_divider_A_angle_bisector;
      float last_segment_divider_A_x_axis = 2.0 * last_angle_bisector_A_x_axis;
      if (x_axis_A_coord < TWO_PI - last_segment_divider_A_x_axis) {
        float l_angle_bisector = 0.0;
        float r_gon_parameter = 0.0;
        float max_unit_parameter = 0.0;
        l_angle_bisector = l_coord *
                           cos(segment_divider_A_angle_bisector - segment_divider_A_coord);
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector * tan(abs(segment_divider_A_angle_bisector -
                                                          segment_divider_A_coord));
          if (segment_divider_A_coord < segment_divider_A_angle_bisector) {
            r_gon_parameter *= -1.0;
          }
          if (normalize_r_gon_parameter && (l_angle_bisector != 0.0)) {
            r_gon_parameter /= l_angle_bisector * tan(segment_divider_A_angle_bisector);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tan(segment_divider_A_angle_bisector);
        }
        out_variables = float4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        segment_divider_A_angle_bisector);
      }
      else {
        float l_angle_bisector = 0.0;
        float r_gon_parameter = 0.0;
        float max_unit_parameter = 0.0;
        float l_angle_bisector_R_l_last_angle_bisector = cos(segment_divider_A_angle_bisector) /
                                                         cos(last_angle_bisector_A_x_axis);
        float l_last_angle_bisector = l_coord *
                                      cos(last_angle_bisector_A_x_axis - segment_divider_A_coord);
        l_angle_bisector = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector;
        if (calculate_r_gon_parameter_field) {
          r_gon_parameter = l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                            tan(abs(last_angle_bisector_A_x_axis - segment_divider_A_coord));
          if (segment_divider_A_coord < last_angle_bisector_A_x_axis) {
            r_gon_parameter *= -1.0;
          }
          if (normalize_r_gon_parameter) {
            r_gon_parameter /= l_angle_bisector_R_l_last_angle_bisector * l_last_angle_bisector *
                               tan(last_angle_bisector_A_x_axis);
          }
        }
        if (calculate_max_unit_parameter) {
          max_unit_parameter = tan(last_angle_bisector_A_x_axis);
        }
        out_variables = float4(l_angle_bisector,
                                    r_gon_parameter,
                                    max_unit_parameter,
                                    segment_id * segment_divider_A_next_segment_divider +
                                        last_angle_bisector_A_x_axis);
      }
    }
    else {
      out_variables = svmRadialUneven(calculate_r_gon_parameter_field,
                                                                 calculate_max_unit_parameter,
                                                                 normalize_r_gon_parameter,
                                                                 r_gon_sides,
                                                                 r_gon_roundness,
                                                                 coord,
                                                                 l_coord);
    }
  }
  if ((coord.x == 0.0) && (coord.y == 0.0)) {
    out_variables.y = 0.0;
  }
  if (normalize_r_gon_parameter) {
    out_variables.y = 0.5 * out_variables.y + 0.5;
  }
  else {
    out_variables.x -= 1.0;
  }
  return out_variables;
}

float svmRadialSegment(float r_gon_sides, float2 coord)
{
  return floor(r_gon_sides *
                ((atan2(coord.y, coord.x) / TWO_PI) + (coord.y < 0.0 ? 1.0 : 0.0)));
}

// A ray from the surface to what stands `most` metres along `way` (Raycast). gives: 0 hit or not, 1 hit itself, 2 how far,
// 3 where, 4 the hit's normal. The rasterizer has nothing to ask: nothing is hit.
float3 svmRaycast(HitSurface hit, float3 from, float3 way, float most, bool own, uint gives) {
    float3 none = gives == 2u ? float3(most) : float3(0.0);
#ifdef LUNA_RASTER
    return none;
#else
    if (most <= 0.0) return none;
    float l = length(way);
    if (l <= 0.0) return none;
    way /= l;
    float3 start = all(from == hit.pos) ? offsetRay(hit.pos, dot(way, hit.geomNormal) >= 0.0 ? hit.geomNormal : -hit.geomNormal) : from;
    RayDesc ray;
    ray.Origin = start;
    ray.Direction = way;
    ray.TMin = 0.0;
    ray.TMax = most;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(gScene, RAY_FLAG_NONE, own ? RAY_ALL : RAY_LIGHT, ray);
    float2 cvUhq = float2(0.0, 0.5);
    [loop]
    while (q.Proceed()) {
        if (own && q.CandidateInstanceID() != hit.instanceIdx) continue;
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            q.CommitNonOpaqueTriangleHit();
            continue;
        }
        CV_PROCEDURAL(q, most, cvUhq)
    }
    if (q.CommittedStatus() == COMMITTED_NOTHING) return none;
    uint at = q.CommittedInstanceID();
    if (own && at != hit.instanceIdx) return none;
    if (gives == 0u) return float3(1.0);
    if (gives == 1u) return float3(at == hit.instanceIdx ? 1.0 : 0.0);
    if (gives == 2u) return float3(q.CommittedRayT());
    if (gives == 3u) return from + way * q.CommittedRayT();
    if (q.CommittedStatus() != COMMITTED_TRIANGLE_HIT) return -way;  // a strand
    GpuInstance inst = gInstances[at];
    uint first = inst.indexOffset + COMMITTED_PRIM(q) * 3u;
    float2 b = q.CommittedTriangleBarycentrics();
    float3 n = unpackVertexNormal(gVertices[inst.vertexOffset + gIndices[first]].normalOct) * (1.0 - b.x - b.y)
             + unpackVertexNormal(gVertices[inst.vertexOffset + gIndices[first + 1u]].normalOct) * b.x
             + unpackVertexNormal(gVertices[inst.vertexOffset + gIndices[first + 2u]].normalOct) * b.y;
    n = svmSafeNormalize(transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2, n));
    return dot(n, way) > 0.0 ? -n : n;
#endif
}

// Steps 30 and up. `wired`: which of the four inputs a register holds; the others are the step's own numbers.
RT_APART
float4 svmMore(SvmNode ins, HitSurface hit, float3 rayDir, uint wired, float4 i0, float4 i1, float4 i2, float4 i3, out float4 other) {
    uint sub = ins.op.y >> 16u, at = ins.op.w;
    bool w0 = (wired & 1u) != 0u, w1 = (wired & 2u) != 0u, w2 = (wired & 4u) != 0u, w3 = (wired & 8u) != 0u;
    float3 r = float3(0.0);
    other = float4(0.0);
    switch (ins.op.x) {
        case SVM_SPACE:
            r = svmSpaces(w0 ? i0.xyz : ins.p0.xyz, sub & 3u, (sub >> 2u) & 3u, (sub >> 4u) & 3u, gInstances[hit.instanceIdx]);
            break;
        case SVM_RAY:
            r = svmRayInfo(sub, hit, rayDir, w0 ? i0.x : ins.p0.x, w1 ? i1.x : ins.p0.y);
            break;
        case SVM_ROTATE: {
            float3 v = w0 ? i0.xyz : gSvmData[at].xyz;
            float3 mid = w1 ? i1.xyz : gSvmData[at + 1u].xyz;
            float3 axis = w3 ? i3.xyz : gSvmData[at + 2u].xyz;
            bool back = gSvmData[at + 1u].w > 0.5;
            if (sub == 4u) {
                r = (back ? svmRotateEulerBack(v - mid, axis) : svmRotateEuler(v - mid, axis)) + mid;
            } else {
                float angle = w2 ? i2.x : gSvmData[at].w;
                if (sub != 0u) axis = float3(sub == 1u ? 1.0 : 0.0, sub == 2u ? 1.0 : 0.0, sub == 3u ? 1.0 : 0.0);
                float l = length(axis);
                r = l != 0.0 ? svmRotateAbout(v - mid, axis / l, back ? -angle : angle) + mid : v;
            }
            break;
        }
        case SVM_CURVES: {
            float3 v = w0 ? i0.xyz : ins.p0.xyz;
            uint n = uint(ins.p1.w);
            float3 f = (v - ins.p1.x) / max(ins.p1.y - ins.p1.x, 1e-8);
            bool past = ins.p1.z > 0.5;
            r = float3(svmCurveAt(at, n, 0u, f.x, past), svmCurveAt(at, n, 1u, f.y, past), svmCurveAt(at, n, 2u, f.z, past));
            r = lerp(v, r, w1 ? i1.x : ins.p0.w);
            break;
        }
#if SVM_RARE
        case SVM_MAGIC_TEX: {
            r = svmMagic(w0 ? i0.xyz : hit.localPos, w1 ? i1.x : ins.p0.x, uint(ins.p0.z), w2 ? i2.x : ins.p0.y);
            float f = (r.x + r.y + r.z) * (1.0 / 3.0);
            other = float4(f, f, f, 1.0);
            break;
        }
        case SVM_RADIAL_TILE: {
            float2 p = w0 ? i0.xy : hit.localPos.xy;
            float sides = max(w1 ? i1.x : ins.p0.x, 2.0);
            if (sub == 3u) {
                r = float3(svmRadialSegment(sides, p));
            } else {
                float4 o = svmRadial(sub == 0u, sub == 1u, ins.p0.z > 0.5, sides, saturate(w2 ? i2.x : ins.p0.y), p);
                r = sub == 0u ? float3(o.y, o.x, 0.0) : float3(sub == 1u ? o.z : o.w);
            }
            break;
        }
        case SVM_GABOR_TEX:
            r = float3(svmGabor(w0 ? i0.xyz : hit.localPos, sub, w1 ? i1.x : ins.p0.x, w2 ? i2.x : ins.p0.y, w3 ? i3.x : ins.p0.z,
                                ins.p0.w, ins.p1.xyz));
            break;
        case SVM_WIREFRAME:
            r = float3(svmWire(hit, w0 ? i0.x : ins.p0.x, sub != 0u));
            break;
        case SVM_RAYCAST:
            r = svmRaycast(hit, w0 ? i0.xyz : hit.pos, w1 ? i1.xyz : hit.shadeNormal, w2 ? i2.x : ins.p0.x, (sub & 1u) != 0u, sub >> 1u);
            break;
#endif
        default:
            break;
    }
    return float4(r, 1.0);
}
