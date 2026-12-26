// The first Rendered pictures on a machine whose driver has not compiled Luna's kernels yet (first_light.rs).
//
// A driver compiles by the instruction: the path tracer's kernels are tens of thousands, this one is meant to be two or
// three. So it is a path tracer of its own and shares only the scene's buffers with them: the camera's ray, one bounce,
// the lamps, the sky, a plain Principled surface with its pictures. A node graph, a coat, sheen, scattering under the
// skin, fog, a volume, a lens out of focus are the real kernels'. They take over, starting their own mean, once compiled.
//
// To keep it small every costly thing has ONE place in the code, whatever number of times it runs: one trace (camera,
// bounce and shadow rays go round the same loop), one picture lookup (the material's five go round a loop), one light
// evaluation (a lamp or the sky, picked at random). A call is inlined where it stands, so a second call site is a second
// copy: `kernels_of_the_first_picture_stay_small` (first_light.rs) holds it to that.
//
// FL_STRANDS=1: with hair and fur of analytic segments (their boxes are candidates here). Without, a scene that has none.
#define WF_NEED_MOTION 0
#include "common.slang"
#include "lights.slang"

#ifndef FL_STRANDS
#define FL_STRANDS 0
#endif

struct FirstLightPush {
    uint spp;   // samples this frame
    uint done;  // samples the mean holds already
    uint pad0;
    uint pad1;
};
[[vk::push_constant]] ConstantBuffer<FirstLightPush> gPush;

static const uint FL_STEPS = 14u;       // rays a sample may cast, shadow rays with them
static const uint FL_GLASS = 6u;        // of which through or off clear glass, not counted as the bounce
static const uint FL_LAMPS = 64u;       // lamps weighed for one pick
static const float FL_FAR = 1e20;
static const float FL_MIRROR = 0.25;    // a smoother surface sees the sky in its bounce, a rougher one by the light pick

struct FlSurface {
    float3 n;
    float3 diffuse;
    float3 f0;
    float rough;
    bool strand;
    float3 along;   // a strand's direction
};

// ---- strands ----

#if FL_STRANDS
// A segment's two ends (xyz, w = radius), whatever its curve: the chord stands for it, the segments are short.
void flEnds(GpuCurveSegment s, out float4 a, out float4 b) {
    uint basis = cvSegBasis(s);
    a = s.p[0];
    b = s.p[3];
    if (basis == CV_BASIS_LINEAR) {
        b = s.p[1];
    } else if (basis == CV_BASIS_CATMULL_ROM) {
        a = s.p[1];
        b = s.p[2];
    } else if (basis == CV_BASIS_BSPLINE) {
        a = (s.p[0] + 4.0 * s.p[1] + s.p[2]) / 6.0;
        b = (s.p[1] + 4.0 * s.p[2] + s.p[3]) / 6.0;
    }
}

// Where the ray enters the chord's tube (object space), or a negative number.
float flStrandHit(GpuCurveSegment s, float3 ro, float3 rd) {
    float4 a, b;
    flEnds(s, a, b);
    float3 e = b.xyz - a.xyz;
    float dd = dot(rd, rd);
    float beside = dot(a.xyz - ro, rd) / dd;  // from the point beside the strand: a far camera's digits stay out of it
    float3 w = ro + rd * beside - a.xyz;
    float de = dot(rd, e), dw = dot(rd, w);
    float denom = dd * dot(e, e) - de * de;
    float u = denom > 1e-24 ? saturate((dd * dot(e, w) - de * dw) / denom) : 0.0;
    float along = (u * de - dw) / dd;
    float3 gap = w + rd * along - e * u;
    float r = lerp(a.w, b.w, u);
    float in2 = r * r - dot(gap, gap);
    return in2 > 0.0 ? beside + along - sqrt(in2 / dd) : -1.0;
}
#endif

// ---- the one trace ----

struct FlHit {
    bool hit;
    uint inst;
    uint prim;
    float2 bary;
    float t;
};

float2 flUv(GpuInstance inst, uint prim, float2 bary) {
    uint at = inst.indexOffset + prim * 3u;
    return gVertices[inst.vertexOffset + gIndices[at]].uv0 * (1.0 - bary.x - bary.y)
        + gVertices[inst.vertexOffset + gIndices[at + 1u]].uv0 * bary.x
        + gVertices[inst.vertexOffset + gIndices[at + 2u]].uv0 * bary.y;
}

// Whether a ray goes on through a triangle that isn't opaque: a cut-out's hole, and for a shadow ray clear glass.
bool flPasses(uint instIdx, uint prim, float2 bary, bool shadow) {
    GpuInstance inst = gInstances[instIdx];
    if (instIsCurves(inst)) return false;
    GpuMaterial m = gMaterials[inst.materialIndex];
    if (shadow && m.coatParams.w > 0.5) return true;
    float alpha = m.baseColorAlpha.a;
    if (m.texIds1.y != TEX_NONE) {
        float2 at;
        uint tex = matSlotTex(m.texIds1.y, m.udimTables.x, flUv(inst, prim, bary), at);
        float4 c = sampleSparseTex(tex, at, 1.0);
        alpha *= (m.texIds1.z & 2u) != 0u ? c.r : c.a;
    }
    return alpha < (m.sheenParams.z > 0.0 ? m.sheenParams.z : 0.5);
}

FlHit flTrace(float3 origin, float3 dir, float tMax, bool shadow, uint seenBy) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.0;
    ray.TMax = tMax;
    uint strandSeg = 0u;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(gScene, shadow ? uint(RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) : uint(RAY_FLAG_NONE),
                     shadow ? RAY_SHADOW : seenBy, ray);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            if (!flPasses(q.CandidateInstanceID(), CANDIDATE_PRIM(q), q.CandidateTriangleBarycentrics(), shadow)) {
                q.CommitNonOpaqueTriangleHit();
            }
        }
#if FL_STRANDS
        else if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) {
            uint strands = instCurveBase(gInstances[q.CandidateInstanceID()]);
            CvBox box = cvBoxOf(gCvSegments, strands, q.CandidatePrimitiveIndex());
            float top = q.CommittedStatus() != COMMITTED_NOTHING ? q.CommittedRayT() : tMax;
            bool closer = false;
            for (uint k = 0u; k < box.count; ++k) {
                float t = flStrandHit(cvBoxSegment(gCvSegments, strands, box, k), q.CandidateObjectRayOrigin(), q.CandidateObjectRayDirection());
                if (t > 0.0 && t < top) {
                    top = t;
                    strandSeg = cvBoxFirst(box) + k;
                    closer = true;
                }
            }
            if (closer) q.CommitProceduralPrimitiveHit(top);
        }
#endif
    }
    FlHit h = (FlHit)0;
    h.hit = q.CommittedStatus() != COMMITTED_NOTHING;
    if (h.hit) {
        h.inst = q.CommittedInstanceID();
        h.prim = COMMITTED_PRIM(q);
        h.t = q.CommittedRayT();
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) h.bary = q.CommittedTriangleBarycentrics();
        else h.prim = strandSeg;
    }
    return h;
}

// ---- the surface ----

// A material picture at the mip its footprint (uv across) asks for.
float4 flPicture(uint tex, float2 uv, float across) {
    uint w, h, levels;
    gTextures[NonUniformResourceIndex(tex)].GetDimensions(0u, w, h, levels);
    float lod = clamp(log2(max(across * float(max(w, h)), 1.0)), 0.0, float(levels) - 1.0);
    return sampleSparseTex(tex, uv, lod);
}

// light = f * cosine toward l, the picture's share of a lamp or the sky there. v and l leave the surface.
float3 flReflect(FlSurface s, float3 v, float3 l, bool mirrorToo) {
    if (s.strand) {
        // Kajiya and Kay's fibre: as bright all round as the light crosses it, lit from behind too
        float c = dot(s.along, l);
        return s.diffuse * (sqrt(max(1.0 - c * c, 0.0)) * INV_PI * INV_PI);
    }
    float nl = dot(s.n, l);
    if (nl <= 0.0) return float3(0.0);
    float3 out_ = s.diffuse * (INV_PI * nl);
    if (mirrorToo) {
        float3 h = normalize(v + l);
        float nv = max(dot(s.n, v), 1e-3), nh = saturate(dot(s.n, h));
        float a = s.rough * s.rough, a2 = a * a;
        float d = nh * nh * (a2 - 1.0) + 1.0;
        float g = nl * sqrt(a2 + (1.0 - a2) * nv * nv) + nv * sqrt(a2 + (1.0 - a2) * nl * nl);
        out_ += fresnelSchlick(saturate(dot(v, h)), s.f0) * (a2 / max(PI * d * d, 1e-9) * 0.5 / max(g, 1e-6) * nl);
    }
    return out_;
}

// A half vector of the GGX lobe the eye sees (Heitz 2018), about n: a = roughness squared.
float3 flHalf(float3 n, float3 v, float a, float2 u) {
    float3 t, b;
    buildOnb(n, t, b);
    float3 e = normalize(float3(a * dot(v, t), a * dot(v, b), max(dot(v, n), 1e-3)));
    float phi = TWO_PI * u.y;
    // the cap of the sphere the eye sees (Dupuy and Benyoub 2023): the same lobe, in fewer steps
    float z = (1.0 - u.x) * (1.0 + e.z) - e.z;
    float r = sqrt(saturate(1.0 - z * z));
    float3 h = float3(r * cos(phi), r * sin(phi), z) + e;
    return normalize(t * (a * h.x) + b * (a * h.y) + n * max(h.z, 1e-6));
}

// ---- the lamps ----

// One lamp picked for p by what it could send there, and one point of it: the light's direction, how far, and its
// radiance over the pick's density. Emitting meshes are left to the bounce, which finds them. dist 0: none.
float3 flLamp(float3 p, uint instIdx, inout uint rng, out float3 l, out float dist) {
    l = float3(0.0, 1.0, 0.0);
    dist = 0.0;
    uint total = gCam.sceneParams.x;
    uint n = min(total, FL_LAMPS);
    uint first = total > n ? uint(rand01(rng) * float(total)) : 0u;
    float sum = 0.0, mine = 0.0;
    uint pick = 0u;
    for (uint i = 0u; i < n; ++i) {
        uint at = (first + i) % total;
        GpuLight c = gLights[at];
        uint kind = asuint(c.posType.w);
        if (kind == LIGHT_TRIANGLE || kind == LIGHT_EMISSIVE_MESH || !lightReachesInstance(c, instIdx)) continue;
        float w = max(c.dirIntensity.w * max(c.colorArea.x, max(c.colorArea.y, c.colorArea.z)), 0.0);
        if (kind != LIGHT_DISTANT) {
            float3 to = p - c.posType.xyz;
            if (kind != LIGHT_SPHERE && dot(to, c.dirIntensity.xyz) <= 0.0) continue;  // behind it
            float size = kind == LIGHT_RECT ? c.tangentWidth.w * c.bitangentHeight.w : c.tangentWidth.w * c.tangentWidth.w;
            if ((uint(c.extra.z + 0.5) & 1u) == 0u) w *= size;
            w /= max(dot(to, to), max(size, 1e-6));
        }
        sum += w;
        if (w > 0.0 && rand01(rng) * sum < w) {
            pick = at;
            mine = w;
        }
    }
    if (mine <= 0.0) return float3(0.0);

    GpuLight c = gLights[pick];
    uint kind = asuint(c.posType.w);
    uint flags = uint(c.extra.z + 0.5);
    float3 x = c.tangentWidth.xyz, y = c.bitangentHeight.xyz;
    float3 facing = normalize(c.dirIntensity.xyz);
    float2 u = rand02(rng) * 2.0 - 1.0;
    if (kind != LIGHT_RECT) {
        float r = sqrt(0.5 * (u.x + 1.0)), a = PI * u.y;
        u = r * float2(cos(a), sin(a));
    }
    float light = c.dirIntensity.w;  // radiance over density, from here on
    float3 tint = c.colorArea.rgb;
    if (kind == LIGHT_DISTANT) {
        // (its intensity is what lands on a surface that faces it, whatever its angle)
        buildOnb(facing, x, y);
        l = normalize((x * u.x + y * u.y) * tan(min(max(c.extra.w * 0.5, 0.0), 1.5)) - facing);
        dist = FL_FAR;
    } else {
        float3 centre = c.posType.xyz;
        bool ball = kind == LIGHT_SPHERE || kind == LIGHT_SPOT;
        float rx = c.tangentWidth.w, ry = c.bitangentHeight.w;
        float area = rx * ry;
        float glows = area;  // the surface its power is spread over
        if (kind == LIGHT_RECT) {
            rx *= 0.5;
            ry *= 0.5;
        } else {
            rx = max(rx, 1e-4);
            ry = rx;
            area = PI * rx * rx;
            glows = ball ? 4.0 * area : area;
        }
        float3 n_ = facing;
        if (ball) {  // seen as the disc it shows p
            n_ = normalize(p - centre);
            buildOnb(n_, x, y);
        }
        float3 to = centre + x * (u.x * rx) + y * (u.y * ry) - p;
        float d2 = max(dot(to, to), 1e-8);
        dist = sqrt(d2);
        l = to / dist;
        light *= area * max(dot(n_, -l), 0.0) / max(d2, 0.25 * area);
        if ((flags & 1u) != 0u) light /= max(glows, 1e-8);
        if (kind == LIGHT_SPOT) {
            float outer = c.bitangentHeight.w;
            light *= smoothstep(outer, max(c.extra.x, outer + 1e-4), dot(facing, -l));
        } else if (!ball) {
            light *= evalAreaSpread(dot(facing, -l), c.extra.y);
            tint *= lightTexRgb(c, 0.5 + 0.5 * u);
        }
        light *= iesFactor(c, -l);
    }
    // a lamp that casts no shadow: a ray too short to meet anything
    if ((flags & 2u) != 0u || (gCam.aovFlags.x & 1u) == 0u) dist = min(dist, 1e-5);
    return max(tint, float3(0.0)) * (light * sum / mine * float(total) / float(n));
}

// ---- one pixel ----

void flCamera(uint2 px, float2 jitter, out float3 o, out float3 d) {
    float2 ndc = (float2(px) + jitter) / float2(gCam.frameParams.xy) * 2.0 - 1.0;
    float4 pNear = mul(gCam.invViewProj, float4(ndc, 0.0, 1.0));
    float4 pFar = mul(gCam.invViewProj, float4(ndc, 1.0, 1.0));
    pNear /= pNear.w;
    pFar /= pFar.w;
    bool flat_ = (gCam.sceneParams.z & 8u) != 0u;
    o = flat_ ? pNear.xyz : gCam.camPosNear.xyz;
    d = normalize(pFar.xyz - o);
    if (!flat_) o += d * (gCam.clipParams.x / max(dot(d, gCam.camForwardFocus.xyz), 1e-4));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void csFirstLight(uint3 tid : SV_DispatchThreadID) {
    uint2 px = tid.xy;
    if (any(px >= gCam.frameParams.xy)) return;
    uint rng = initRng(px, gPush.done, 0x4F1A5733u);
    bool domeSeen = gCam.domeParams.y > 0.5;
    bool domeLights = gCam.domeColorIntensity.w > 0.0;
    float domeShare = domeLights ? (gCam.sceneParams.x > 0u ? 0.5 : 1.0) : 0.0;
    // the picture's own brightest white, eight times over: what one indirect sample may bring (a lone bright speck)
    float most = 8.0 / max(gCam.panoParams.w, 1e-6);
    bool ortho = (gCam.sceneParams.z & 8u) != 0u;
    float pixel = 2.0 / max(abs(gCam.projMat[1][1]) * float(gCam.frameParams.y), 1.0);

    // this frame's sums: light (denoised), what the camera sees glow (never is), the denoiser's guides
    float3 lit = float3(0.0), glow = float3(0.0), albedo = float3(0.0), normal = float3(0.0);
    float covered = 0.0;

    for (uint s = 0u; s < gPush.spp; ++s) {
        bool middle = gPush.done + s == 0u;  // the first sample is the pixel's centre: its depth is the picture's
        float3 o, d;
        flCamera(px, middle ? float2(0.5, 0.5) : rand02(rng), o, d);
        float tNear;
        float tMax = cameraClip(o, d, tNear) - tNear;
        o += d * tNear;
        float3 through = float3(1.0);
        float3 waiting = float3(0.0);   // light that counts if the shadow ray meets nothing
        float3 nextO = o, nextD = d, nextThrough = float3(0.0);
        bool shadow = false, goesOn = false, first = true, sky = true;
        uint bounces = 0u, glass = 0u;
        if (middle) gOutDepth[px] = 1.0;

        for (uint k = 0u; k < FL_STEPS; ++k) {
            FlHit h = flTrace(o, d, tMax, shadow, first ? RAY_CAMERA : (RAY_DIFFUSE | RAY_GLOSSY | RAY_TRANSMISSION));
            if (shadow) {
                if (!h.hit) lit += bounces > 1u ? min(waiting, float3(most)) : waiting;
            } else if (!h.hit) {
                if (first) {
                    if (domeSeen) {
                        glow += seenSky(d);
                        covered += 1.0;
                    }
                } else if (sky && domeLights) {
                    lit += min(through * evalDome(d), float3(most));
                }
                break;
            } else {
                GpuInstance inst = gInstances[h.inst];
                GpuMaterial m = gMaterials[inst.materialIndex];
                float3 p = o + d * h.t;
                float3 v = -d;
                if (first && middle) gOutDepth[px] = computeWindowDepth(p);

                // where it is
                FlSurface f;
                float3 ng, along = float3(0.0);
                float2 uv;
                float4 tone;
                float perMetre = 0.0;  // uv across a metre of it
                bool front = true;
                f.strand = false;
                f.along = float3(0.0);
#if FL_STRANDS
                if (instIsCurves(inst)) {
                    GpuCurveSegment seg = cvLoad(gCvSegments, instCurveBase(inst), h.prim);
                    float4 a, b;
                    flEnds(seg, a, b);
                    float3 e = b.xyz - a.xyz;
                    float u = saturate(dot(instWorldToObjectPoint(inst, p) - a.xyz, e) / max(dot(e, e), 1e-24));
                    f.strand = true;
                    f.along = normalize(transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, e));
                    ng = v - f.along * dot(v, f.along);
                    ng = dot(ng, ng) > 1e-8 ? normalize(ng) : v;
                    f.n = ng;
                    float2 run = cvStrandRange(seg.flags);
                    uv = strandRootUv(h.inst, cvSegStrand(seg), float2(0.5, lerp(run.x, run.y, u)));
                    tone = lerp(unpackVertexColor(seg.color0), unpackVertexColor(seg.color1), u);
                } else
#endif
                {
                    uint at = inst.indexOffset + h.prim * 3u;
                    GpuVertex a = gVertices[inst.vertexOffset + gIndices[at]];
                    GpuVertex b = gVertices[inst.vertexOffset + gIndices[at + 1u]];
                    GpuVertex c = gVertices[inst.vertexOffset + gIndices[at + 2u]];
                    float3 w = float3(1.0 - h.bary.x - h.bary.y, h.bary);
                    float3 e1 = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, b.pos - a.pos);
                    float3 e2 = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, c.pos - a.pos);
                    float3 face = cross(e1, e2);
                    float size = max(length(face), 1e-20);
                    ng = face / size;
                    front = dot(ng, v) > 0.0;
                    if (!front) ng = -ng;
                    f.n = transformDir3x3(inst.normalRow0, inst.normalRow1, inst.normalRow2,
                                          unpackVertexNormal(a.normalOct) * w.x + unpackVertexNormal(b.normalOct) * w.y
                                              + unpackVertexNormal(c.normalOct) * w.z);
                    f.n = dot(f.n, f.n) > 1e-12 ? normalize(f.n) : ng;
                    if (dot(f.n, ng) < 0.0) f.n = -f.n;
                    along = transformDir3x3(inst.modelRow0, inst.modelRow1, inst.modelRow2, unpackVertexTangent(a.tangentOctSign).xyz);
                    uv = a.uv0 * w.x + b.uv0 * w.y + c.uv0 * w.z;
                    float2 u1 = b.uv0 - a.uv0, u2 = c.uv0 - a.uv0;
                    perMetre = sqrt(abs(u1.x * u2.y - u1.y * u2.x) / size);
                    tone = unpackVertexColor(a.colorRgba8) * w.x + unpackVertexColor(b.colorRgba8) * w.y
                        + unpackVertexColor(c.colorRgba8) * w.z;
                }

                // what it is made of: colour, roughness, metal, normal and glow, one lookup going round
                uint ids[5] = { m.texIds0.x, m.texIds0.y, m.texIds0.z, m.texIds0.w, m.texIds1.x };
                float4 seen[5];
                float across = perMetre * pixel * (ortho ? 1.0 : h.t) * (first ? 1.0 : 8.0);
                [loop]
                for (uint i = 0u; i < 5u; ++i) {
                    seen[i] = float4(1.0);
                    if (ids[i] == TEX_NONE) continue;
                    float2 at = uv;
                    uint tex = ids[i];
                    if (i == 0u) tex = matSlotTex(tex, m.udimTables.w, uv, at);
                    seen[i] = flPicture(tex, at, across);
                }
                float3 base = m.baseColorAlpha.rgb * seen[0].rgb;
                if (inst.materialIndex == 0u) {
                    base = inst.displayColor.rgb * tone.rgb;
                } else if (instHasPrimColor(inst) && ids[0] == TEX_NONE && (m.texIds2.z & 16u) == 0u) {
                    base = tone.rgb;
                }
                if (inst.materialIndex == 0u || (m.texIds2.z & MAT2_COPY_TINT) != 0u) {
                    float4 given = copyTint(inst);  // the colour this copy is given
                    base = lerp(base, given.rgb, given.a);
                }
                base = saturate(base);
                f.rough = clamp(ids[1] != TEX_NONE ? seen[1].r : m.roughMetalIorSpec.x, 0.045, 1.0);
                float metal = saturate(ids[2] != TEX_NONE ? seen[2].r : m.roughMetalIorSpec.y);
                if (ids[3] != TEX_NONE && (m.texIds1.z & 4u) != 0u) {
                    float3 t = along - f.n * dot(along, f.n);
                    if (dot(t, t) > 1e-12) {
                        t = normalize(t);
                        float3 bump = seen[3].xyz * 2.0 - 1.0;
                        float3 bent = t * (bump.x * m.sheenParams.w) + cross(f.n, t) * (bump.y * m.sheenParams.w)
                            + f.n * max(bump.z, 1e-3);
                        f.n = normalize(bent);
                    }
                }
                float ior = max(m.roughMetalIorSpec.z, 1.0001);
                float r0 = (ior - 1.0) / (ior + 1.0);
                f.f0 = lerp(float3(saturate(r0 * r0 * 2.0 * m.roughMetalIorSpec.w)), base, metal);
                f.diffuse = base * (1.0 - metal);

                float3 glows = max((ids[4] != TEX_NONE ? seen[4].rgb : float3(1.0)) * m.emissionStrength.rgb, float3(0.0))
                    * m.emissionStrength.w;
                if (first) {
                    glow += glows;
                    covered += 1.0;
                    albedo += lerp(base, f.f0, metal);
                    normal += f.n;
                } else if ((m.texIds2.z & MAT2_GLOWS_BY_PROGRAM) == 0u) {  // (no program runs here: its light is not known)
                    lit += min(through * glows, float3(most));
                }
                first = false;

                float nv = saturate(dot(f.n, v));
                float3 mirror = f.strand ? float3(0.0) : fresnelSchlick(nv, f.f0);
                float off = 1e-4 + h.t * 1e-5;  // clear of the surface it leaves
                float2 u = rand02(rng);
                waiting = float3(0.0);
                goesOn = false;

                if (rand01(rng) < m.coatParams.w * (1.0 - metal) && glass < FL_GLASS) {
                    // clear glass: off it or through it, to whatever is there
                    glass += 1u;
                    float3 half_ = flHalf(f.n, v, f.rough * f.rough, u);
                    bool thin = (m.texIds1.z & 0x40u) != 0u;
                    float3 in_ = thin ? d : refract(d, half_, front ? 1.0 / ior : ior);
                    float share = fresnelSchlick(saturate(dot(v, half_)), float3(r0 * r0)).x;
                    bool back = dot(in_, in_) < 0.5 || rand01(rng) < share;
                    nextD = back ? reflect(d, half_) : normalize(in_);
                    nextO = p + ng * (back ? off : -off);
                    nextThrough = back ? through : through * sqrt(base);
                    sky = true;
                    goesOn = (dot(nextD, ng) > 0.0) == back;
                } else {
                    // the light that reaches it: one lamp's or the sky's
                    f.diffuse *= float3(1.0) - mirror;
                    float3 l, light;
                    bool ofSky = rand01(rng) < domeShare;
                    if (ofSky) {
                        float pdf;
                        sampleDome(rand02(rng), l, light, pdf);
                        light /= max(pdf * domeShare, 1e-8);
                        tMax = FL_FAR;
                    } else {
                        light = flLamp(p, h.inst, rng, l, tMax) / (1.0 - domeShare);
                        tMax *= 0.9995;
                    }
                    if (f.strand || dot(l, ng) > 0.0) {
                        waiting = through * light * flReflect(f, v, l, !(ofSky && f.rough < FL_MIRROR));
                    }
                    waiting = select(isfinite(waiting), waiting, float3(0.0));

                    // and the bounce
                    if (bounces == 0u) {
                        float a = dot(mirror, float3(1.0)), b = dot(f.diffuse, float3(1.0));
                        float share = a > 0.0 ? clamp(a / (a + b), 0.1, 1.0) : 0.0;
                        if (rand01(rng) < share) {
                            float r = f.rough * f.rough;
                            float3 half_ = flHalf(f.n, v, r, u);
                            nextD = reflect(d, half_);
                            float nl = saturate(dot(f.n, nextD));
                            // Smith's shadowing of the way out alone: the half vector was drawn from what the eye sees
                            float g = 2.0 * nl / max(nl + sqrt(r * r + (1.0 - r * r) * nl * nl), 1e-6);
                            nextThrough = through * fresnelSchlick(saturate(dot(v, half_)), f.f0) * (g / share);
                            sky = f.rough < FL_MIRROR;
                        } else {
                            float phi = TWO_PI * u.y, r = sqrt(u.x);
                            float3 t, bt;
                            buildOnb(f.n, t, bt);
                            nextD = normalize(t * (r * cos(phi)) + bt * (r * sin(phi)) + f.n * sqrt(max(1.0 - u.x, 1e-6)));
                            nextThrough = through * f.diffuse / max(1.0 - share, 1e-3);
                            sky = false;
                        }
                        nextO = p + ng * off;
                        goesOn = dot(nextD, ng) > 0.0;
                    }
                    bounces += 1u;
                    shadow = any(waiting > float3(0.0));
                    if (shadow) {
                        o = p + (f.strand ? l : ng) * off;
                        d = l;
                        continue;
                    }
                }
            }
            // the ray that was kept while the shadow ray went, or the only one
            if (!goesOn) break;
            goesOn = false;
            shadow = false;
            o = nextO;
            d = nextD;
            through = nextThrough;
            tMax = FL_FAR;
        }
    }

    // into the mean. The light and what glows are kept apart (gAccum, gSvgfMoments): the picture is their sum, and the
    // denoiser cleans the first alone (oidn_pack.slang takes gAccum + gGbufPosObj, and adds back what the picture has over it)
    float n0 = float(gPush.done), inv = 1.0 / float(gPush.done + gPush.spp);
    float4 newLit = float4(select(isfinite(lit), lit, float3(0.0)), covered);
    float4 newGlow = float4(select(isfinite(glow), glow, float3(0.0)), 0.0);
    float4 newAlbedo = float4(albedo, float(gPush.spp));
    float4 newNormal = float4(normal, float(gPush.spp));
    if (gPush.done > 0u) {
        newLit += gAccum[px] * n0;
        newGlow += gSvgfMoments[px] * n0;
        newAlbedo += gOutAlbedo[px] * n0;
        newNormal += gOutNormal[px] * n0;
    }
    newLit *= inv;
    newGlow *= inv;
    gAccum[px] = newLit;
    gSvgfMoments[px] = float4(newGlow.rgb, 0.0);
    gGbufPosObj[px] = float4(0.0, 0.0, 0.0, newLit.a);
    gOutAlbedo[px] = newAlbedo * inv;
    gOutNormal[px] = newNormal * inv;
    gOutColor[px] = float4(newLit.rgb + newGlow.rgb, newLit.a);
}
