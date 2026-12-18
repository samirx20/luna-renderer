// Luna Rank 12: hero-wavelength spectral transport (the `_spectral` wavefront kernels, WF_SPECTRAL = 1).
//
// wavefront.slang includes this after common.slang and bsdf.slang. Every path carries four wavelengths: a hero drawn
// per path (pixel, sample) from the visible-range density and three rotations of it by a quarter of that density's
// CDF (Wilkie et al., "Hero Wavelength Spectral Sampling", EGSR 2014). Throughput, BSDF values, light and volume
// colours are float4, one value per wavelength (WfTp). RGB inputs are upsampled with Jakob & Hanika's sigmoid
// polynomials (CGF 2019) from the table renderer.rs builds once (spectral.rs spectral_table, binding SPECTRAL_BIND):
// a colour c is max(c) * S(c / max(c)), so greys are exactly flat, every value is homogeneous in the colour's scale
// and a reflectance <= 1 stays <= 1 at every wavelength. Illuminants (RGB lights, the dome, emission) are the same
// spectrum times D65 / Y(D65) (pbrt-v4 RGBIlluminantSpectrum); lights and volumes with a colour temperature emit
// Planck's law normalised to luminance 1.
//
// Film: every contribution goes to the working RGB as XYZ = (1/4) sum_i L(l_i) cmf(l_i) / pdf(l_i), then the working
// space's matrix (xyzToWorking) and its white balance (w: D65 at Y = 1 -> (1, 1, 1)). That is an unbiased estimate of
// the XYZ integral, linear in the radiance, so the path's sums, the shadow rays and every later pass stay RGB.
//
// The RGB kernels never include this file: their WfTp is float3 and every helper below is the identity there
// (wavefront.slang wfSp*), so they compile to what they were.

#ifndef LUNA_SPECTRAL_SLANG
#define LUNA_SPECTRAL_SLANG

#ifndef SPECTRAL_BIND
#define SPECTRAL_BIND 70
#endif
// the shade stage (bsdf.slang included first) also gets the per-wavelength Fresnel of specSpecularLobe
#ifndef SPECTRAL_WITH_BSDF
#define SPECTRAL_WITH_BSDF 0
#endif

// spectral.rs OFS_* (the f32 table's layout)
static const uint SPEC_OFS_RES = 0u;
static const uint SPEC_OFS_INV_Y_D65 = 1u;
static const uint SPEC_OFS_W_REC709 = 4u;
static const uint SPEC_OFS_W_ACESCG = 8u;
static const uint SPEC_OFS_D65 = 12u;
static const uint SPEC_D65_COUNT = 44u;
static const uint SPEC_OFS_BLACKBODY = 64u;
static const uint SPEC_BLACKBODY_COUNT = 32u;
static const uint SPEC_OFS_COEFFS = 96u;

static const float SPEC_LAMBDA_MIN = 360.0;
static const float SPEC_LAMBDA_MAX = 780.0;
static const float SPEC_VIS_A = 0.0072;
static const float SPEC_VIS_C = 538.0;
static const float SPEC_LN_T_MIN = 6.684612;   // ln 800 K
static const float SPEC_LN_T_MAX = 9.392662;   // ln 12000 K

[[vk::binding(SPECTRAL_BIND, 0)]] StructuredBuffer<float> gSpecTable;

// The path's wavelengths (set once per kernel invocation by specBegin; thread-private statics)
static float4 gSpecLambda;     // nm
static float4 gSpecT;          // (l - 360) / 420: the sigmoid polynomial's variable
static float4 gSpecIllum;      // D65(l) / Y(D65)
static float3 gSpecBasis0;     // working RGB of one unit of radiance at wavelength i (cmf / (4 pdf), balanced)
static float3 gSpecBasis1;
static float3 gSpecBasis2;
static float3 gSpecBasis3;
static float gSpecU;           // the hero's sample in [0, 1) (specBeginU rebuilds the four from it)

float specGauss(float t) {
    return exp(-0.5 * t * t);
}

// CIE 1931 2-degree matching functions (Wyman, Sloan & Shirley 2013 multi-lobe fit; spectral.rs cie_xyz)
float3 specCmf(float l) {
    float t1 = (l - 442.0) * ((l < 442.0) ? 0.0624 : 0.0374);
    float t2 = (l - 599.8) * ((l < 599.8) ? 0.0264 : 0.0323);
    float t3 = (l - 501.1) * ((l < 501.1) ? 0.0490 : 0.0382);
    float x = 0.362 * specGauss(t1) + 1.056 * specGauss(t2) - 0.065 * specGauss(t3);
    float u1 = (l - 568.8) * ((l < 568.8) ? 0.0213 : 0.0247);
    float u2 = (l - 530.9) * ((l < 530.9) ? 0.0613 : 0.0322);
    float y = 0.821 * specGauss(u1) + 0.286 * specGauss(u2);
    float v1 = (l - 437.0) * ((l < 437.0) ? 0.0845 : 0.0278);
    float v2 = (l - 459.0) * ((l < 459.0) ? 0.0385 : 0.0725);
    float z = 1.217 * specGauss(v1) + 0.681 * specGauss(v2);
    return float3(x, y, z);
}

float specD65(float l) {
    float idx = clamp((l - 360.0) * 0.1, 0.0, float(SPEC_D65_COUNT - 1u));
    uint i = min(uint(idx), SPEC_D65_COUNT - 2u);
    float f = idx - float(i);
    return lerp(gSpecTable[SPEC_OFS_D65 + i], gSpecTable[SPEC_OFS_D65 + i + 1u], f);
}

// visible-range density on [360, 780] (spectral.rs visible_pdf / sample_visible)
float specVisibleT0() { return tanh(SPEC_VIS_A * (SPEC_LAMBDA_MIN - SPEC_VIS_C)); }
float specVisibleT1() { return tanh(SPEC_VIS_A * (SPEC_LAMBDA_MAX - SPEC_VIS_C)); }

float specVisiblePdf(float l) {
    float c = cosh(SPEC_VIS_A * (l - SPEC_VIS_C));
    return SPEC_VIS_A / ((specVisibleT1() - specVisibleT0()) * c * c);
}

float specSampleVisible(float u) {
    float t0 = specVisibleT0();
    float t = t0 + saturate(u) * (specVisibleT1() - t0);
    t = clamp(t, -0.9999999, 0.9999999);
    float at = 0.5 * log((1.0 + t) / (1.0 - t));   // atanh
    return clamp(SPEC_VIS_C + at / SPEC_VIS_A, SPEC_LAMBDA_MIN, SPEC_LAMBDA_MAX);
}

float3 specWhite() {
    return wsAcescg()
        ? float3(gSpecTable[SPEC_OFS_W_ACESCG], gSpecTable[SPEC_OFS_W_ACESCG + 1u], gSpecTable[SPEC_OFS_W_ACESCG + 2u])
        : float3(gSpecTable[SPEC_OFS_W_REC709], gSpecTable[SPEC_OFS_W_REC709 + 1u], gSpecTable[SPEC_OFS_W_REC709 + 2u]);
}

float3 specBasisOf(float l, float3 invW) {
    float pdf = max(specVisiblePdf(l), 1e-8);
    return xyzToWorking(specCmf(l) * (0.25 / pdf)) * invW;
}

// The four wavelengths of hero sample u: the hero from the visible-range density, the rest a quarter of its CDF apart
// (specBegin's; a shadow ray's u comes from its side record, the shadow stage having no sample index)
void specBeginU(float u) {
    gSpecU = u;
    float invY = gSpecTable[SPEC_OFS_INV_Y_D65];
    float3 invW = 1.0 / max(specWhite(), float3(1e-6));
    [unroll]
    for (uint i = 0u; i < 4u; ++i) {
        float l = specSampleVisible(frac(u + 0.25 * float(i)));
        gSpecLambda[i] = l;
        gSpecT[i] = (l - SPEC_LAMBDA_MIN) / (SPEC_LAMBDA_MAX - SPEC_LAMBDA_MIN);
        gSpecIllum[i] = specD65(l) * invY;
    }
    gSpecBasis0 = specBasisOf(gSpecLambda.x, invW);
    gSpecBasis1 = specBasisOf(gSpecLambda.y, invW);
    gSpecBasis2 = specBasisOf(gSpecLambda.z, invW);
    gSpecBasis3 = specBasisOf(gSpecLambda.w, invW);
}

// The path's four wavelengths: the hero from its own Sobol dimension (pixel, sample: the same at every vertex of the
// path, so nothing is stored), the rest a quarter of the CDF apart.
void specBegin(uint2 px, uint qmcSample) {
    specBeginU(sobolBurley1D(qmcSample, qmcDimSeed(px, 0x5EC7u, 0x1EAD5u)));
}

// Radiance at the path's wavelengths -> working RGB (the film's estimate for this sample)
float3 specToRgb(float4 L) {
    return L.x * gSpecBasis0 + L.y * gSpecBasis1 + L.z * gSpecBasis2 + L.w * gSpecBasis3;
}

float4 specSigmoid(float4 x) {
    return 0.5 + x / (2.0 * sqrt(1.0 + x * x));
}

// The sigmoid-polynomial coefficients of a linear Rec.709 colour whose largest channel is 1 (bilinear in the table)
float3 specCoeffs(float3 n) {
    uint res = uint(gSpecTable[SPEC_OFS_RES]);
    uint mc = (n.r >= n.g && n.r >= n.b) ? 0u : ((n.g >= n.b) ? 1u : 2u);
    float a = (mc == 0u) ? n.g : ((mc == 1u) ? n.b : n.r);
    float b = (mc == 0u) ? n.b : ((mc == 1u) ? n.r : n.g);
    float x = saturate(a) * float(res - 1u);
    float y = saturate(b) * float(res - 1u);
    uint xi = min(uint(x), res - 2u);
    uint yi = min(uint(y), res - 2u);
    float dx = x - float(xi);
    float dy = y - float(yi);
    uint o00 = SPEC_OFS_COEFFS + ((mc * res + yi) * res + xi) * 3u;
    uint o01 = o00 + 3u;
    uint o10 = o00 + res * 3u;
    uint o11 = o10 + 3u;
    float3 c00 = float3(gSpecTable[o00], gSpecTable[o00 + 1u], gSpecTable[o00 + 2u]);
    float3 c01 = float3(gSpecTable[o01], gSpecTable[o01 + 1u], gSpecTable[o01 + 2u]);
    float3 c10 = float3(gSpecTable[o10], gSpecTable[o10 + 1u], gSpecTable[o10 + 2u]);
    float3 c11 = float3(gSpecTable[o11], gSpecTable[o11 + 1u], gSpecTable[o11 + 2u]);
    return lerp(lerp(c00, c01, dx), lerp(c10, c11, dx), dy);
}

// A linear Rec.709 colour (any scale >= 0) at the path's wavelengths: max(c) * S(c / max(c)); greys exactly flat
float4 specUpsample709(float3 c709) {
    float3 c = max(c709, float3(0.0));
    float m = max(c.r, max(c.g, c.b));
    if (!(m > 0.0)) return float4(0.0);
    float lo = min(c.r, min(c.g, c.b));
    if (m - lo <= 1e-5 * m) return float4(m);
    float3 k = specCoeffs(c / m);
    return m * specSigmoid((k.x * gSpecT + k.y) * gSpecT + k.z);
}

// A working-space reflectance / multiplier / absorption colour at the path's wavelengths
float4 specReflect(float3 working) {
    return specUpsample709(rec709GamutCompress(workingToRec709(working)));
}

// A working-space illuminant (RGB light, dome, emission): the same spectrum x D65 / Y(D65)
float4 specIlluminant(float3 working) {
    return specReflect(working) * gSpecIllum;
}

// Planck's law at the path's wavelengths, normalised to luminance 1 (the table's ln Y at 32 log-spaced temperatures)
float4 specPlanckNormalised(float kelvin) {
    float T = clamp(kelvin, 800.0, 12000.0);
    float u = (log(T) - SPEC_LN_T_MIN) / (SPEC_LN_T_MAX - SPEC_LN_T_MIN) * float(SPEC_BLACKBODY_COUNT - 1u);
    uint i = min(uint(max(u, 0.0)), SPEC_BLACKBODY_COUNT - 2u);
    float f = saturate(u - float(i));
    float lnY = lerp(gSpecTable[SPEC_OFS_BLACKBODY + i], gSpecTable[SPEC_OFS_BLACKBODY + i + 1u], f);
    float invY = exp(-lnY);
    const float C1 = 1.191042972e8;    // 2 h c^2, W um^4 m^-2 sr^-1
    const float C2 = 14387.7688;       // h c / k, um K
    float4 lu = gSpecLambda * 1e-3;
    float4 x = min(C2 / (lu * T), float4(80.0));
    float4 l2 = lu * lu;
    float4 B = C1 / (l2 * l2 * lu * (exp(x) - 1.0));
    return B * invY;
}

// A light / emitter whose RGB carries a blackbody colour (blackbodyChromaRec709(T), Y = 1) times a tint: the tint
// upsampled, times Planck's spectrum of luminance 1
float4 specBlackbody(float3 working, float kelvin) {
    float3 bb = max(blackbodyChromaRec709(kelvin), float3(1e-3));
    float3 tint709 = max(workingToRec709(working), float3(0.0)) / bb;
    return specUpsample709(tint709) * specPlanckNormalised(kelvin);
}

// Monochromatic Airy reflectance of a dielectric thin film over a dielectric substrate (s and p averaged, every
// order: R = (r12^2 + r23^2 + 2 r12 r23 cos d) / (1 + r12^2 r23^2 + 2 r12 r23 cos d), d = 2 pi OPD / l), the exact
// form of bsdf.slang evalThinFilmIridescence's dielectric branch at one wavelength.
float specThinFilmMono(float cos1, float thicknessNm, float eta2, float eta3, float lambdaNm) {
    float sin2Sq = (1.0 / max(eta2 * eta2, 1e-4)) * max(0.0, 1.0 - cos1 * cos1);
    if (sin2Sq >= 1.0) return 1.0;
    float cos2 = sqrt(max(0.0, 1.0 - sin2Sq));
    float sin3Sq = (1.0 / max(eta3 * eta3, 1e-4)) * max(0.0, 1.0 - cos1 * cos1);
    if (sin3Sq >= 1.0) return 1.0;
    float cos3 = sqrt(max(0.0, 1.0 - sin3Sq));
    float r12s = (cos1 - eta2 * cos2) / max(cos1 + eta2 * cos2, 1e-6);
    float r12p = (eta2 * cos1 - cos2) / max(eta2 * cos1 + cos2, 1e-6);
    float r23s = (eta2 * cos2 - eta3 * cos3) / max(eta2 * cos2 + eta3 * cos3, 1e-6);
    float r23p = (eta3 * cos2 - eta2 * cos3) / max(eta3 * cos2 + eta2 * cos3, 1e-6);
    float cd = cos(TWO_PI * (2.0 * eta2 * thicknessNm * cos2) / max(lambdaNm, 1.0));
    float rs = (r12s * r12s + r23s * r23s + 2.0 * r12s * r23s * cd)
        / max(1.0 + r12s * r12s * r23s * r23s + 2.0 * r12s * r23s * cd, 1e-6);
    float rp = (r12p * r12p + r23p * r23p + 2.0 * r12p * r23p * cd)
        / max(1.0 + r12p * r12p * r23p * r23p + 2.0 * r12p * r23p * cd, 1e-6);
    return saturate(0.5 * (rs + rp));
}

// Monochromatic Airy reflectance of a dielectric thin film over a metal (s and p averaged, every order), the exact
// per-wavelength form of bsdf.slang evalThinFilmIridescence's conductor branch: the metal's n + ik from its F0 at
// this wavelength (Gulbrandsen, white edge tint: g = Schlick at cos 1/7), its reflectance against the film by the
// F82 model (R23 = a^2) and the exact phase of its complex Fresnel coefficient per polarization (phi23), then
// R = (r12^2 + a^2 + 2 r12 a cos(d + phi23)) / (1 + r12^2 a^2 + 2 r12 a cos(d + phi23)), r12 the signed air -> film
// amplitude, d = 2 pi OPD / l. Film IOR 1 gives the bare metal at any thickness.
float specThinFilmConductorMono(float cos1, float thicknessNm, float eta2, float f0, float lambdaNm) {
    float sin2Sq = (1.0 / max(eta2 * eta2, 1e-4)) * max(0.0, 1.0 - cos1 * cos1);
    if (sin2Sq >= 1.0) return 1.0;
    float cos2 = sqrt(max(0.0, 1.0 - sin2Sq));
    float r12s = (cos1 - eta2 * cos2) / max(cos1 + eta2 * cos2, 1e-6);
    float r12p = (eta2 * cos1 - cos2) / max(eta2 * cos1 + cos2, 1e-6);
    // the metal at this wavelength (bsdf.slang evalThinFilmIridescence, one channel)
    float r = min(saturate(f0), 0.999);
    float fq = 6.0 / 7.0;
    float fq5 = (fq * fq) * (fq * fq) * fq;
    float g = r + (1.0 - r) * fq5;
    float sr = sqrt(r);
    float n = lerp((1.0 + sr) / max(1.0 - sr, 1e-4), (1.0 - r) / (1.0 + r), g);
    float k = sqrt(max((r * (n + 1.0) * (n + 1.0) - (n - 1.0) * (n - 1.0)) / max(1.0 - r, 1e-4), 0.0));
    // bsdf.slang thinFilmConductorPolarized, one channel: F82 reflectance against the film, exact phases
    float n2 = n * n, k2 = k * k;
    float t1 = n2 - k2 - eta2 * eta2 * (1.0 - cos2 * cos2);
    float t2 = sqrt(t1 * t1 + (2.0 * n * k) * (2.0 * n * k));
    float uSq = max(0.5 * (t2 + t1), 0.0), vSq = max(0.5 * (t2 - t1), 0.0);
    float u = sqrt(uSq), v = sqrt(vSq);
    float nr = n / eta2, kSq = k2 / (eta2 * eta2);
    float F0f = ((nr - 1.0) * (nr - 1.0) + kSq) / ((nr + 1.0) * (nr + 1.0) + kSq);
    float B = (7.0 / (fq5 * fq)) * (lerp(F0f, 1.0, fq5) - g);
    float sc = saturate(1.0 - cos2);
    float s5 = (sc * sc) * (sc * sc) * sc;
    float a = sqrt(saturate(lerp(F0f, 1.0, s5) - B * (cos2 * s5 * sc)));
    float ac = eta2 * cos2;
    float phiS = atan2(-2.0 * ac * v, ac * ac - uSq - vSq);
    float phiP = atan2(2.0 * ac * (2.0 * n * k * u - (n2 - k2) * v),
                       ((n2 + k2) * cos2) * ((n2 + k2) * cos2) - eta2 * eta2 * (uSq + vSq));
    float d = TWO_PI * (2.0 * eta2 * thicknessNm * cos2) / max(lambdaNm, 1.0);
    float cs = cos(d + phiS), cp = cos(d + phiP);
    float rs = (r12s * r12s + a * a + 2.0 * r12s * a * cs) / max(1.0 + r12s * r12s * a * a + 2.0 * r12s * a * cs, 1e-6);
    float rp = (r12p * r12p + a * a + 2.0 * r12p * a * cp) / max(1.0 + r12p * r12p * a * a + 2.0 * r12p * a * cp, 1e-6);
    return saturate(0.5 * (rs + rp));
}

#if SPECTRAL_WITH_BSDF
// bsdf.slang fresnelF82Tint for one wavelength
float specF82Tint(float cosTheta, float F0, float tint) {
    float x = clamp(1.0 - cosTheta, 0.0, 1.0);
    float x5 = (x * x) * (x * x) * x;
    float Fs = F0 + (1.0 - F0) * x5;
    const float MU_B = 1.0 / 7.0;
    const float DENOM = MU_B * 0.39657341;
    float xb = 1.0 - MU_B;
    float FsB = F0 + (1.0 - F0) * ((xb * xb) * (xb * xb) * xb);
    float b = FsB * (1.0 - tint) / DENOM;
    float c = saturate(cosTheta);
    float omc = 1.0 - c;
    float omc3 = omc * omc * omc;
    return saturate(Fs - b * (c * omc3 * omc3));
}

// The specular lobe of an evaluated BSDF at the path's wavelengths. Where the reflectance has a spectral form of
// its own the RGB Fresnel at the view angle is divided out and the per-wavelength one put in: a dielectric thin film
// (exact Airy per wavelength), a thin film over a pure conductor (exact Airy against the metal's n + ik) and a pure
// conductor (F82-tint from the upsampled base colour and edge tint). A coat
// or sheen on top (their lobes share ev.specular) keeps the plain upsampling.
float4 specSpecularLobe(EvalMaterial m, float3 specRgb, float cosV) {
    cosV = clamp(abs(cosV), 1e-4, 1.0);
    bool plainTop = m.coatWeight <= 1e-4 && m.sheenWeight <= 1e-4;
    if (plainTop && m.thinFilmThickness > 1.0 && m.metallic <= 1e-4 && m.transmission <= 1e-4) {
        float3 fRgb = max(evalThinFilmIridescence(cosV, m.thinFilmThickness, m.thinFilmIor, m.ior, m.baseColor, 0.0),
                          float3(1e-3));
        float4 fL;
        [unroll]
        for (uint i = 0u; i < 4u; ++i) fL[i] = specThinFilmMono(cosV, m.thinFilmThickness, m.thinFilmIor, m.ior, gSpecLambda[i]);
        return specReflect(specRgb / fRgb) * fL;
    }
    if (plainTop && m.metallic >= 0.999 && m.thinFilmThickness > 1.0) {
        float3 fRgb = max(evalThinFilmIridescence(cosV, m.thinFilmThickness, m.thinFilmIor, m.ior, m.baseColor, 1.0),
                          float3(1e-3));
        float4 f0 = min(specReflect(m.baseColor), float4(1.0));
        float4 fL;
        [unroll]
        for (uint i = 0u; i < 4u; ++i)
            fL[i] = specThinFilmConductorMono(cosV, m.thinFilmThickness, m.thinFilmIor, f0[i], gSpecLambda[i]);
        return specReflect(specRgb / fRgb) * fL;
    }
    if (plainTop && m.metallic >= 0.999 && m.thinFilmThickness <= 1.0) {
        float3 fRgb = max(fresnelF82Tint(cosV, m.baseColor, m.specTint), float3(1e-3));
        float4 f0 = min(specReflect(m.baseColor), float4(1.0));
        float4 tint = specReflect(m.specTint);
        float4 fL;
        [unroll]
        for (uint i = 0u; i < 4u; ++i) fL[i] = specF82Tint(cosV, f0[i], tint[i]);
        return specReflect(specRgb / fRgb) * fL;
    }
    return specReflect(specRgb);
}
#endif  // SPECTRAL_WITH_BSDF

#ifndef LUNA_RASTER
// Luna (e): one shadow candidate's transmittance at the path's wavelengths. The same candidate, the same Fresnel and
// the same block decision as shadowCandidateTransmit (common.slang); only the tint is the base colour upsampled at
// each wavelength instead of its RGB, so a coloured pane tints the light it passes spectrally (a thin wall
// transmission x tint x (1 - F) / (1 + F), one face of a solid sqrt(transmission x tint) x (1 - F)). wRgb gets the
// RGB answer (the MNEE / SMS and guiding logic keep reading it).
float4 specCandidateTransmit(uint instIdx, uint primIdx, float2 bary, float3 dir, float glassRng, inout uint hitKind,
                             out float3 wRgb) {
    float4 parts;
    wRgb = shadowCandidateTransmitParts(instIdx, primIdx, bary, dir, glassRng, hitKind, parts);
    if (parts.x < 0.0) return float4(wRgb.r);       // grey: 0 (blocks) or 1
    float alpha = parts.x;
    float trans = parts.y;
    float fAng = parts.z;
    float4 coveredT = float4(0.0);
    if (trans > 0.01) {
        GpuMaterial mat = gMaterials[gInstances[instIdx].materialIndex];
        float4 tint = saturate(specReflect(saturate(mat.baseColorAlpha.rgb)));
        coveredT = (parts.w > 0.5) ? (trans * (1.0 - fAng) / (1.0 + fAng)) * tint
                                   : sqrt(trans * tint) * (1.0 - fAng);
    }
    return (1.0 - alpha) + alpha * coveredT;
}

// Luna (e): traceVisibilitySpectral at the path's wavelengths (the current specBegin / specBeginU set). The same
// traversal, candidates and block decisions (on the RGB product, so visCode and every blocked ray are the RGB
// kernel's); the returned transmittance is the product of specCandidateTransmit per wavelength, visRgb the RGB one.
float4 traceVisibilitySpectral4(float3 origin, float3 dir, float tMin, float tMax, float glassRng, uint linkTag,
                                out uint visCode, out float3 visRgb) {
    visCode = 0u;
    visRgb = float3(1.0);
    if ((gCam.aovFlags.x & 1u) == 0u) return float4(1.0);
#if WF_ALL_OPAQUE
    visCode = traceVisibilityEx(origin, dir, tMin, tMax, glassRng, linkTag);
    visRgb = float3((visCode == 0u) ? 1.0 : 0.0);
    return float4(visRgb.r);
#else
    if ((gCam.aovFlags.x & 4u) != 0u) {
        visCode = traceVisibilityEx(origin, dir, tMin, tMax, glassRng, linkTag);
        visRgb = float3((visCode == 0u) ? 1.0 : 0.0);
        return float4(visRgb.r);
    }
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = tMin;
    ray.TMax = tMax;
    bool linked = (linkTag != 0u);
    uint rflags = linked ? (RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_FORCE_NON_OPAQUE)
                         : RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    float4 vis = float4(1.0);
    uint hitKind = 1u;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
    q.TraceRayInline(gScene, rflags, 0x02, ray);
    float2 cvUh = float2(0.0, 0.5);
    while (q.Proceed()) {
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) {
            // LUNA-NEXT rank 5: a hair / fur curve segment blocks as in traceVisibilitySpectral
            if (!linked || shadowLinkBlocks(q.CandidateInstanceIndex(), linkTag)) {
                CV_PROCEDURAL(q, tMax, cvUh)
            }
        } else if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
            uint instIdx = q.CandidateInstanceIndex();
            if (linked && !shadowLinkBlocks(instIdx, linkTag)) continue;
            uint k = 1u;
            float3 wRgb;
            vis *= specCandidateTransmit(instIdx, q.CandidatePrimitiveIndex(), q.CandidateTriangleBarycentrics(), dir,
                                         glassRng, k, wRgb);
            visRgb *= wRgb;
            if (max(visRgb.r, max(visRgb.g, visRgb.b)) < 1e-3) {
                hitKind = any(wRgb > 0.0) ? 1u : k;
                q.CommitNonOpaqueTriangleHit();
            }
        }
    }
    if (q.CommittedStatus() != COMMITTED_NOTHING) {
        visCode = hitKind;
        visRgb = float3(0.0);
        return float4(0.0);
    }
    return vis;
#endif
}
#endif  // LUNA_RASTER

#endif  // LUNA_SPECTRAL_SLANG
