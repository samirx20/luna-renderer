//! Luna Rank 12: hero-wavelength spectral transport, the host half.
//!
//! The `rostrum:rt:spectral` render setting runs a final render's wavefront kernels in their `_spectral` builds
//! (wavefront.slang WF_SPECTRAL, spectral.slang): every path carries four wavelengths, a hero drawn per path from the
//! visible-range density below and three rotations of it by a quarter of that density's CDF (Wilkie et al., "Hero
//! Wavelength Spectral Sampling", EGSR 2014). RGB inputs (material colours, light colours, volume albedos,
//! absorption) are upsampled to spectra with Jakob & Hanika's sigmoid polynomials ("A Low-Dimensional Function Space
//! for Efficient Spectral Upsampling", CGF 2019); every contribution goes back to the working RGB through the CIE
//! 1931 matching functions, divided by the wavelength pdf (an unbiased estimate of the XYZ integral).
//!
//! This module builds the one table the shaders read (binding `SPECTRAL_BIND`, `spectral_table`):
//! - film constants: 1 / Y of D65, and the per-channel white of each working space (`w`), so a D65 spectrum of
//!   luminance 1 lands on RGB (1, 1, 1) exactly with these matching functions (a white furnace converges to the RGB
//!   render's answer);
//! - D65 at 10 nm (the illuminant RGB lights are upsampled against, as pbrt-v4's RGBIlluminantSpectrum);
//! - ln Y of Planck's law at 32 log-spaced temperatures (lights and volumes with a colour temperature emit Planck's
//!   spectrum normalised to luminance 1, matching blackbodyChromaRec709's Y = 1);
//! - the sigmoid-polynomial coefficients over the colours whose largest channel is 1: three N x N slices, one per
//!   largest channel, indexed by the other two channels. The shader upsamples a colour c as max(c) * S(c / max(c)):
//!   homogeneous (BSDF values of any scale keep their spectral shape), exact for greys (S = 1 is the flat spectrum)
//!   and bounded by max(c) at every wavelength, so a reflectance <= 1 stays energy-conserving.
//!
//! The matching functions are Wyman, Sloan & Shirley's multi-lobe fit (JCGT 2013), the same the dispersion weight
//! (bsdf.slang spectralRgbWeight) uses; the fit, the film constants and the shader all use the same functions, so the
//! round trip RGB -> spectrum -> RGB is exact up to the table fit and its bilinear interpolation.

use std::sync::OnceLock;

/// The sampled wavelength range (nm). The CIE 1931 functions outside it carry < 0.01 % of Y.
pub const LAMBDA_MIN: f64 = 360.0;
pub const LAMBDA_MAX: f64 = 780.0;
/// Wavelengths per path (the hero and its rotations).
pub const WAVELENGTHS: usize = 4;
/// The visible-range sampling density pdf(l) ~ sech^2(a (l - c)) (pbrt-v4 SampleVisibleWavelengths), renormalised to
/// [LAMBDA_MIN, LAMBDA_MAX].
const VIS_A: f64 = 0.0072;
const VIS_C: f64 = 538.0;

/// Sigmoid-polynomial table resolution per axis (the shader reads it from the header).
pub const TABLE_RES: usize = 32;
/// Layout of the f32 table (spectral.slang SPEC_OFS_*).
pub const OFS_RES: usize = 0;
pub const OFS_INV_Y_D65: usize = 1;
pub const OFS_W_REC709: usize = 4;
pub const OFS_W_ACESCG: usize = 8;
pub const OFS_D65: usize = 12;
/// D65 at 360, 370, ..., 790 nm.
pub const D65_COUNT: usize = 44;
pub const OFS_BLACKBODY: usize = 64;
pub const BLACKBODY_COUNT: usize = 32;
pub const BLACKBODY_T_MIN: f64 = 800.0;
pub const BLACKBODY_T_MAX: f64 = 12000.0;
pub const OFS_COEFFS: usize = 96;

/// CIE standard illuminant D65, 360..790 nm in 10 nm steps (relative, 100 at 560 nm).
const D65: [f64; D65_COUNT] = [
    46.6383, 52.0891, 49.9755, 54.6482, 82.7549, 91.486, 93.4318, 86.6823, 104.865, 117.008, 117.812, 114.861,
    115.923, 108.811, 109.354, 107.802, 104.79, 107.689, 104.405, 104.046, 100.0, 96.3342, 95.788, 88.6856, 90.0062,
    89.5991, 87.6987, 83.2886, 83.6992, 80.0268, 80.2146, 82.2778, 78.2842, 69.7213, 71.6091, 74.349, 61.604, 69.8856,
    75.087, 63.5927, 46.4182, 66.8054, 63.3828, 64.304,
];

/// CIE XYZ (D65-referred) -> linear Rec.709, as common.slang xyzToWorking.
const XYZ_TO_REC709: [[f64; 3]; 3] = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];
/// CIE XYZ (D65-referred) -> ACEScg with the Bradford adaptation, as common.slang xyzToWorking.
const XYZ_TO_ACESCG: [[f64; 3]; 3] = [
    [1.6602622, -0.3151333, -0.2414483],
    [-0.6599827, 1.6084477, 0.0173085],
    [0.0090011, -0.0035997, 0.9138662],
];

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Inverse of a 3x3 matrix (None when singular).
fn mat_inv(m: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-300 {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [c00 * inv, (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv, (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv],
        [c01 * inv, (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv, (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv],
        [c02 * inv, (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv, (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv],
    ])
}

fn gauss(t: f64) -> f64 {
    (-0.5 * t * t).exp()
}

/// CIE 1931 2-degree matching functions at `l` nm: Wyman, Sloan & Shirley 2013 multi-lobe fit (bsdf.slang
/// spectralRgbWeight and spectral.slang specCmf use the same lobes).
pub fn cie_xyz(l: f64) -> [f64; 3] {
    let t1 = (l - 442.0) * if l < 442.0 { 0.0624 } else { 0.0374 };
    let t2 = (l - 599.8) * if l < 599.8 { 0.0264 } else { 0.0323 };
    let t3 = (l - 501.1) * if l < 501.1 { 0.0490 } else { 0.0382 };
    let x = 0.362 * gauss(t1) + 1.056 * gauss(t2) - 0.065 * gauss(t3);
    let u1 = (l - 568.8) * if l < 568.8 { 0.0213 } else { 0.0247 };
    let u2 = (l - 530.9) * if l < 530.9 { 0.0613 } else { 0.0322 };
    let y = 0.821 * gauss(u1) + 0.286 * gauss(u2);
    let v1 = (l - 437.0) * if l < 437.0 { 0.0845 } else { 0.0278 };
    let v2 = (l - 459.0) * if l < 459.0 { 0.0385 } else { 0.0725 };
    let z = 1.217 * gauss(v1) + 0.681 * gauss(v2);
    [x, y, z]
}

/// D65 at `l` nm, linear between the 10 nm entries (clamped to the table).
pub fn d65(l: f64) -> f64 {
    let idx = ((l - 360.0) / 10.0).clamp(0.0, (D65_COUNT - 1) as f64);
    let i = (idx.floor() as usize).min(D65_COUNT - 2);
    let f = idx - i as f64;
    D65[i] + (D65[i + 1] - D65[i]) * f
}

/// The visible-range wavelength pdf (per nm) on [LAMBDA_MIN, LAMBDA_MAX].
pub fn visible_pdf(l: f64) -> f64 {
    if !(LAMBDA_MIN..=LAMBDA_MAX).contains(&l) {
        return 0.0;
    }
    let t0 = (VIS_A * (LAMBDA_MIN - VIS_C)).tanh();
    let t1 = (VIS_A * (LAMBDA_MAX - VIS_C)).tanh();
    let c = (VIS_A * (l - VIS_C)).cosh();
    VIS_A / ((t1 - t0) * c * c)
}

/// Inverse CDF of visible_pdf: u in [0, 1) -> nm.
pub fn sample_visible(u: f64) -> f64 {
    let t0 = (VIS_A * (LAMBDA_MIN - VIS_C)).tanh();
    let t1 = (VIS_A * (LAMBDA_MAX - VIS_C)).tanh();
    let t = t0 + u.clamp(0.0, 1.0) * (t1 - t0);
    (VIS_C + t.atanh() / VIS_A).clamp(LAMBDA_MIN, LAMBDA_MAX)
}

/// The path's four wavelengths from its hero sample u: CDF positions u, u + 1/4, u + 1/2, u + 3/4 (mod 1). Each one
/// is distributed by visible_pdf, and together they stratify the range.
pub fn hero_wavelengths(u: f64) -> [f64; WAVELENGTHS] {
    let mut out = [0.0; WAVELENGTHS];
    for (i, o) in out.iter_mut().enumerate() {
        let ui = (u + i as f64 / WAVELENGTHS as f64).fract();
        *o = sample_visible(ui);
    }
    out
}

/// Planck's spectral radiance at `l` nm and `kelvin` (W m^-2 sr^-1 um^-1), as spectral.slang specPlanck.
pub fn planck(l: f64, kelvin: f64) -> f64 {
    if kelvin <= 0.0 {
        return 0.0;
    }
    const C1: f64 = 1.191_042_972e8; // 2 h c^2 in W um^4 m^-2 sr^-1
    const C2: f64 = 14_387.768_8; // h c / k in um K
    let lu = l * 1e-3;
    let x = C2 / (lu * kelvin);
    if x > 700.0 {
        return 0.0;
    }
    C1 / (lu.powi(5) * x.exp_m1())
}

/// Y of Planck's law at `kelvin` (integral of planck * ybar over the sampled range, 1 nm steps).
pub fn planck_luminance(kelvin: f64) -> f64 {
    integrate(|l| planck(l, kelvin) * cie_xyz(l)[1], 1.0)
}

/// The k-th of the BLACKBODY_COUNT log-spaced table temperatures.
pub fn blackbody_table_kelvin(k: usize) -> f64 {
    let f = k as f64 / (BLACKBODY_COUNT - 1) as f64;
    (BLACKBODY_T_MIN.ln() + f * (BLACKBODY_T_MAX.ln() - BLACKBODY_T_MIN.ln())).exp()
}

/// Trapezoid integral of `f` over [LAMBDA_MIN, LAMBDA_MAX] in steps of `step` nm.
fn integrate(f: impl Fn(f64) -> f64, step: f64) -> f64 {
    let n = ((LAMBDA_MAX - LAMBDA_MIN) / step).round() as usize;
    let mut sum = 0.0;
    for i in 0..=n {
        let l = LAMBDA_MIN + i as f64 * step;
        let w = if i == 0 || i == n { 0.5 } else { 1.0 };
        sum += w * f(l);
    }
    sum * step
}

/// The film's constants: XYZ of D65 normalised to Y = 1, 1 / Y(D65), the white of Rec.709 and of ACEScg.
#[derive(Clone, Copy, Debug)]
pub struct FilmConstants {
    pub inv_y_d65: f64,
    pub xyz_white: [f64; 3],
    pub w_rec709: [f64; 3],
    pub w_acescg: [f64; 3],
}

pub fn film_constants() -> FilmConstants {
    let x = integrate(|l| d65(l) * cie_xyz(l)[0], 1.0);
    let y = integrate(|l| d65(l) * cie_xyz(l)[1], 1.0);
    let z = integrate(|l| d65(l) * cie_xyz(l)[2], 1.0);
    let white = [x / y, 1.0, z / y];
    FilmConstants {
        inv_y_d65: 1.0 / y,
        xyz_white: white,
        w_rec709: mat_vec(&XYZ_TO_REC709, white),
        w_acescg: mat_vec(&XYZ_TO_ACESCG, white),
    }
}

/// Jakob & Hanika's sigmoid: (0, 1), 0.5 at 0.
pub fn sigmoid(x: f64) -> f64 {
    if x.is_infinite() {
        return if x > 0.0 { 1.0 } else { 0.0 };
    }
    0.5 + x / (2.0 * (1.0 + x * x).sqrt())
}

/// The sigmoid polynomial S(l) = sigmoid(c0 t^2 + c1 t + c2), t = (l - LAMBDA_MIN) / (LAMBDA_MAX - LAMBDA_MIN).
pub fn sigmoid_poly(c: [f64; 3], l: f64) -> f64 {
    let t = (l - LAMBDA_MIN) / (LAMBDA_MAX - LAMBDA_MIN);
    sigmoid((c[0] * t + c[1]) * t + c[2])
}

/// The fit's quadrature: 5 nm steps, each step's D65 x matching function weight (XYZ normalised to D65's Y = 1).
struct FitBasis {
    lambdas: Vec<f64>,
    weights: Vec<[f64; 3]>,
    white: [f64; 3],
    rec709_to_xyz: [[f64; 3]; 3],
    w_rec709: [f64; 3],
}

impl FitBasis {
    fn new() -> Self {
        let step = 5.0;
        let n = ((LAMBDA_MAX - LAMBDA_MIN) / step).round() as usize;
        let mut lambdas = Vec::with_capacity(n + 1);
        let mut raw = Vec::with_capacity(n + 1);
        let mut y = 0.0;
        for i in 0..=n {
            let l = LAMBDA_MIN + i as f64 * step;
            let tw = if i == 0 || i == n { 0.5 } else { 1.0 };
            let c = cie_xyz(l);
            let d = d65(l) * tw * step;
            lambdas.push(l);
            raw.push([c[0] * d, c[1] * d, c[2] * d]);
            y += c[1] * d;
        }
        let weights: Vec<[f64; 3]> = raw.iter().map(|w| [w[0] / y, w[1] / y, w[2] / y]).collect();
        let mut white = [0.0; 3];
        for w in &weights {
            for k in 0..3 {
                white[k] += w[k];
            }
        }
        FitBasis {
            lambdas,
            weights,
            white,
            rec709_to_xyz: mat_inv(&XYZ_TO_REC709).expect("Rec.709 matrix is invertible"),
            w_rec709: mat_vec(&XYZ_TO_REC709, white),
        }
    }

    /// XYZ (D65 white at Y = 1) of a reflectance spectrum lit by D65.
    fn xyz_of(&self, s: impl Fn(f64) -> f64) -> [f64; 3] {
        let mut xyz = [0.0; 3];
        for (l, w) in self.lambdas.iter().zip(&self.weights) {
            let v = s(*l);
            for k in 0..3 {
                xyz[k] += v * w[k];
            }
        }
        xyz
    }

    /// Linear Rec.709 of an XYZ, white-balanced so the flat spectrum is (1, 1, 1) (the shader's film does the same).
    fn rec709_of_xyz(&self, xyz: [f64; 3]) -> [f64; 3] {
        let r = mat_vec(&XYZ_TO_REC709, xyz);
        [r[0] / self.w_rec709[0], r[1] / self.w_rec709[1], r[2] / self.w_rec709[2]]
    }

    /// The XYZ a white-balanced linear Rec.709 colour stands for.
    fn xyz_of_rec709(&self, rgb: [f64; 3]) -> [f64; 3] {
        mat_vec(&self.rec709_to_xyz, [rgb[0] * self.w_rec709[0], rgb[1] * self.w_rec709[1], rgb[2] * self.w_rec709[2]])
    }

    fn lab(&self, xyz: [f64; 3]) -> [f64; 3] {
        let f = |t: f64| {
            const D: f64 = 6.0 / 29.0;
            if t > D * D * D {
                t.cbrt()
            } else {
                t / (3.0 * D * D) + 4.0 / 29.0
            }
        };
        let fx = f(xyz[0] / self.white[0]);
        let fy = f(xyz[1] / self.white[1]);
        let fz = f(xyz[2] / self.white[2]);
        [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
    }
}

/// Gauss-Newton with step halving: the sigmoid-polynomial coefficients whose spectrum, lit by D65, has the CIELAB
/// colour of `target` (white-balanced linear Rec.709). Returns the coefficients and the final Lab residual length.
fn fit_coeffs(basis: &FitBasis, target: [f64; 3], start: [f64; 3]) -> ([f64; 3], f64) {
    let lab_t = basis.lab(basis.xyz_of_rec709(target));
    let residual = |c: [f64; 3]| -> [f64; 3] {
        let lab = basis.lab(basis.xyz_of(|l| sigmoid_poly(c, l)));
        [lab[0] - lab_t[0], lab[1] - lab_t[1], lab[2] - lab_t[2]]
    };
    let norm = |r: [f64; 3]| (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
    let mut c = start;
    let mut r = residual(c);
    let mut e = norm(r);
    for _ in 0..24 {
        if e < 1e-6 {
            break;
        }
        // forward-difference Jacobian (columns = d residual / d c_j)
        let mut jac = [[0.0f64; 3]; 3];
        for j in 0..3 {
            let mut cp = c;
            let h = 1e-5 * c[j].abs().max(1.0);
            cp[j] += h;
            let rp = residual(cp);
            for i in 0..3 {
                jac[i][j] = (rp[i] - r[i]) / h;
            }
        }
        let Some(inv) = mat_inv(&jac) else { break };
        let d = mat_vec(&inv, r);
        let mut step = 1.0;
        let mut improved = false;
        for _ in 0..10 {
            let mut cn = [c[0] - step * d[0], c[1] - step * d[1], c[2] - step * d[2]];
            // keep the polynomial in a range the shader's float sigmoid evaluates well (pbrt-v4 rgb2spec_opt: 200)
            let m = cn[0].abs().max(cn[1].abs()).max(cn[2].abs());
            if m > 200.0 {
                for v in cn.iter_mut() {
                    *v *= 200.0 / m;
                }
            }
            let rn = residual(cn);
            let en = norm(rn);
            if en.is_finite() && en < e {
                c = cn;
                r = rn;
                e = en;
                improved = true;
                break;
            }
            step *= 0.5;
        }
        if !improved {
            break;
        }
    }
    (c, e)
}

/// The coefficient table: 3 slices (largest channel r, g, b) x TABLE_RES (y) x TABLE_RES (x) x 3 coefficients. Slice
/// `m`, cell (yi, xi) holds the colour with channel m = 1, channel (m + 1) % 3 = xi / (N - 1), channel (m + 2) % 3 =
/// yi / (N - 1). Each cell is reached by a warm-started sweep of the colour's scale from dark to 1 (Jakob & Hanika's
/// continuation along the brightness axis; their table keeps every brightness, the transport needs only 1 because it
/// upsamples c / max(c)).
pub fn fit_table(res: usize) -> Vec<[f32; 3]> {
    let basis = FitBasis::new();
    let n = res.max(2);
    let cells = 3 * n * n;
    let mut out = vec![[0.0f32; 3]; cells];
    let threads = std::thread::available_parallelism().map_or(4, |p| p.get()).clamp(1, 16);
    let chunk = (cells + threads - 1) / threads;
    std::thread::scope(|scope| {
        for (ci, part) in out.chunks_mut(chunk).enumerate() {
            let basis = &basis;
            scope.spawn(move || {
                for (k, slot) in part.iter_mut().enumerate() {
                    let cell = ci * chunk + k;
                    let m = cell / (n * n);
                    let yi = (cell / n) % n;
                    let xi = cell % n;
                    let x = xi as f64 / (n - 1) as f64;
                    let y = yi as f64 / (n - 1) as f64;
                    let mut rgb = [0.0; 3];
                    rgb[m] = 1.0;
                    rgb[(m + 1) % 3] = x;
                    rgb[(m + 2) % 3] = y;
                    let mut c = [0.0f64; 3];
                    const STEPS: usize = 24;
                    for s in (STEPS / 5)..STEPS {
                        // smoothstep(smoothstep(t)): fine steps near black and near 1, as pbrt-v4's z nodes
                        let t = s as f64 / (STEPS - 1) as f64;
                        let ss = |v: f64| v * v * (3.0 - 2.0 * v);
                        let z = ss(ss(t)).max(1e-3);
                        c = fit_coeffs(basis, [rgb[0] * z, rgb[1] * z, rgb[2] * z], c).0;
                    }
                    *slot = [c[0] as f32, c[1] as f32, c[2] as f32];
                }
            });
        }
    });
    out
}

/// The whole table the shaders read (binding SPECTRAL_BIND), built once per process.
pub fn spectral_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| build_table(TABLE_RES))
}

fn build_table(res: usize) -> Vec<f32> {
    let film = film_constants();
    let coeffs = fit_table(res);
    let mut t = vec![0.0f32; OFS_COEFFS + coeffs.len() * 3];
    t[OFS_RES] = res as f32;
    t[OFS_INV_Y_D65] = film.inv_y_d65 as f32;
    t[2] = LAMBDA_MIN as f32;
    t[3] = LAMBDA_MAX as f32;
    for k in 0..3 {
        t[OFS_W_REC709 + k] = film.w_rec709[k] as f32;
        t[OFS_W_ACESCG + k] = film.w_acescg[k] as f32;
    }
    for (i, v) in D65.iter().enumerate() {
        t[OFS_D65 + i] = *v as f32;
    }
    for k in 0..BLACKBODY_COUNT {
        t[OFS_BLACKBODY + k] = planck_luminance(blackbody_table_kelvin(k)).max(1e-30).ln() as f32;
    }
    for (i, c) in coeffs.iter().enumerate() {
        t[OFS_COEFFS + i * 3..OFS_COEFFS + i * 3 + 3].copy_from_slice(c);
    }
    t
}

/// What spectral.slang's specUpsample does, on the CPU: the spectrum of a linear Rec.709 colour at `l` nm.
pub fn upsample(table: &[f32], rgb: [f64; 3], l: f64) -> f64 {
    let c = [rgb[0].max(0.0), rgb[1].max(0.0), rgb[2].max(0.0)];
    let m = c[0].max(c[1]).max(c[2]);
    if m <= 0.0 {
        return 0.0;
    }
    let lo = c[0].min(c[1]).min(c[2]);
    if m - lo <= 1e-5 * m {
        return m;
    }
    let n = table[OFS_RES] as usize;
    let mc = if c[0] >= c[1] && c[0] >= c[2] { 0 } else if c[1] >= c[2] { 1 } else { 2 };
    let x = c[(mc + 1) % 3] / m * (n - 1) as f64;
    let y = c[(mc + 2) % 3] / m * (n - 1) as f64;
    let xi = (x.floor() as usize).min(n - 2);
    let yi = (y.floor() as usize).min(n - 2);
    let (dx, dy) = (x - xi as f64, y - yi as f64);
    let at = |yy: usize, xx: usize, k: usize| table[OFS_COEFFS + ((mc * n + yy) * n + xx) * 3 + k] as f64;
    let mut coef = [0.0; 3];
    for (k, v) in coef.iter_mut().enumerate() {
        let a = at(yi, xi, k) + (at(yi, xi + 1, k) - at(yi, xi, k)) * dx;
        let b = at(yi + 1, xi, k) + (at(yi + 1, xi + 1, k) - at(yi + 1, xi, k)) * dx;
        *v = a + (b - a) * dy;
    }
    m * sigmoid_poly(coef, l)
}

/// Whether a render runs the spectral kernels: the `rostrum:rt:spectral` setting (`setting`, default off) on a
/// final render (the interactive viewport always stays RGB), unless ROSTRUM_RT_SPECTRAL (`env`) is "0"; "1" turns it
/// on for every final render whatever the setting says.
pub fn spectral_wanted(setting: bool, interactive: bool, env: Option<&str>) -> bool {
    if interactive {
        return false;
    }
    match env.map(str::trim) {
        Some("0") => false,
        Some("1") => true,
        _ => setting,
    }
}

/// Mirror of spectral.slang `specThinFilmConductorMono`: the reflectance at one wavelength of a dielectric thin film
/// (`eta2`, `thickness_nm`) over a metal whose F0 at that wavelength is `f0` (n + ik by Gulbrandsen with a white
/// edge tint, F82 reflectance against the film, exact complex phase per polarization), every Airy order in closed
/// form, s and p averaged. The spectral kernels use it for a thin film on a metallic (>= 0.999) material.
pub fn thin_film_conductor_mono(cos1: f64, thickness_nm: f64, eta2: f64, f0: f64, lambda_nm: f64) -> f64 {
    let (r12s, r12p, a, phi_s, phi_p, d) = match thin_film_conductor_terms(cos1, thickness_nm, eta2, f0, lambda_nm) {
        Some(t) => t,
        None => return 1.0,
    };
    let one = |r12: f64, phi: f64| {
        let c = (d + phi).cos();
        (r12 * r12 + a * a + 2.0 * r12 * a * c) / (1.0 + r12 * r12 * a * a + 2.0 * r12 * a * c).max(1e-6)
    };
    (0.5 * (one(r12s, phi_s) + one(r12p, phi_p))).clamp(0.0, 1.0)
}

/// The terms of [`thin_film_conductor_mono`]: signed air -> film amplitudes (s, p), the metal's amplitude against
/// the film, its phases (s, p) and the film's phase delay. None = total internal reflection into the film.
fn thin_film_conductor_terms(
    cos1: f64,
    thickness_nm: f64,
    eta2: f64,
    f0: f64,
    lambda_nm: f64,
) -> Option<(f64, f64, f64, f64, f64, f64)> {
    let sin2_sq = (1.0 / (eta2 * eta2).max(1e-4)) * (1.0 - cos1 * cos1).max(0.0);
    if sin2_sq >= 1.0 {
        return None;
    }
    let cos2 = (1.0 - sin2_sq).max(0.0).sqrt();
    let r12s = (cos1 - eta2 * cos2) / (cos1 + eta2 * cos2).max(1e-6);
    let r12p = (eta2 * cos1 - cos2) / (eta2 * cos1 + cos2).max(1e-6);
    let r = f0.clamp(0.0, 0.999);
    let fq: f64 = 6.0 / 7.0;
    let fq5 = fq.powi(5);
    let g = r + (1.0 - r) * fq5;
    let sr = r.sqrt();
    let lerp = |x: f64, y: f64, t: f64| x + (y - x) * t;
    let n = lerp((1.0 + sr) / (1.0 - sr).max(1e-4), (1.0 - r) / (1.0 + r), g);
    let k = ((r * (n + 1.0) * (n + 1.0) - (n - 1.0) * (n - 1.0)) / (1.0 - r).max(1e-4)).max(0.0).sqrt();
    let (n2, k2) = (n * n, k * k);
    let t1 = n2 - k2 - eta2 * eta2 * (1.0 - cos2 * cos2);
    let t2 = (t1 * t1 + (2.0 * n * k) * (2.0 * n * k)).sqrt();
    let (u_sq, v_sq) = ((0.5 * (t2 + t1)).max(0.0), (0.5 * (t2 - t1)).max(0.0));
    let (u, v) = (u_sq.sqrt(), v_sq.sqrt());
    let (nr, k_sq) = (n / eta2, k2 / (eta2 * eta2));
    let f0f = ((nr - 1.0) * (nr - 1.0) + k_sq) / ((nr + 1.0) * (nr + 1.0) + k_sq);
    let b = (7.0 / (fq5 * fq)) * (lerp(f0f, 1.0, fq5) - g);
    let sc = (1.0 - cos2).clamp(0.0, 1.0);
    let s5 = sc.powi(5);
    let a = (lerp(f0f, 1.0, s5) - b * (cos2 * s5 * sc)).clamp(0.0, 1.0).sqrt();
    let ac = eta2 * cos2;
    let phi_s = (-2.0 * ac * v).atan2(ac * ac - u_sq - v_sq);
    let phi_p = (2.0 * ac * (2.0 * n * k * u - (n2 - k2) * v))
        .atan2(((n2 + k2) * cos2) * ((n2 + k2) * cos2) - eta2 * eta2 * (u_sq + v_sq));
    let d = std::f64::consts::TAU * (2.0 * eta2 * thickness_nm * cos2) / lambda_nm.max(1.0);
    Some((r12s, r12p, a, phi_s, phi_p, d))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgb_of_spectrum(s: impl Fn(f64) -> f64) -> [f64; 3] {
        let b = FitBasis::new();
        b.rec709_of_xyz(b.xyz_of(s))
    }

    #[test]
    fn wavelength_pdf_integrates_to_one_and_inverts() {
        let total = integrate(visible_pdf, 0.25);
        assert!((total - 1.0).abs() < 1e-4, "pdf integral {total}");
        for k in 0..=20 {
            let u = k as f64 / 20.0 * 0.999;
            let l = sample_visible(u);
            assert!((LAMBDA_MIN..=LAMBDA_MAX).contains(&l));
            // the CDF at the sample is u again
            let cdf = integrate(|x| if x <= l { visible_pdf(x) } else { 0.0 }, 0.05);
            assert!((cdf - u).abs() < 2e-3, "u {u} cdf {cdf}");
        }
    }

    #[test]
    fn hero_rotations_stratify_the_range() {
        for k in 0..16 {
            let u = k as f64 / 16.0 + 0.013;
            let ls = hero_wavelengths(u);
            // one wavelength in each quarter of the CDF
            let mut quarters = [false; 4];
            let t0 = (VIS_A * (LAMBDA_MIN - VIS_C)).tanh();
            let t1 = (VIS_A * (LAMBDA_MAX - VIS_C)).tanh();
            for l in ls {
                let cdf = ((VIS_A * (l - VIS_C)).tanh() - t0) / (t1 - t0);
                quarters[((cdf * 4.0) as usize).min(3)] = true;
            }
            assert!(quarters.iter().all(|q| *q), "u {u}: {ls:?}");
        }
    }

    #[test]
    fn film_white_is_one() {
        let f = film_constants();
        // D65 normalised to Y = 1 through the white-balanced film is (1, 1, 1)
        for k in 0..3 {
            let r = mat_vec(&XYZ_TO_REC709, f.xyz_white)[k] / f.w_rec709[k];
            let a = mat_vec(&XYZ_TO_ACESCG, f.xyz_white)[k] / f.w_acescg[k];
            assert!((r - 1.0).abs() < 1e-12 && (a - 1.0).abs() < 1e-12);
        }
        // and the white is close to D65's chromaticity (the matching-function fit is within a few thousandths)
        let s = f.xyz_white[0] + f.xyz_white[1] + f.xyz_white[2];
        assert!((f.xyz_white[0] / s - 0.3127).abs() < 0.01 && (f.xyz_white[1] / s - 0.3290).abs() < 0.01);
        assert!(f.w_rec709.iter().all(|w| (w - 1.0).abs() < 0.1));
    }

    #[test]
    fn planck_luminance_table_normalises_blackbody() {
        // Planck's peak (Wien: 2897.77 um K / T) and the table's luminance normalisation
        let t = 5000.0;
        let peak = 2_897_771.955 / t;
        assert!(planck(peak, t) > planck(peak - 40.0, t) && planck(peak, t) > planck(peak + 40.0, t));
        for k in [0, 7, 15, 31] {
            let kel = blackbody_table_kelvin(k);
            let y = planck_luminance(kel);
            let normalised = integrate(|l| planck(l, kel) / y * cie_xyz(l)[1], 1.0);
            assert!((normalised - 1.0).abs() < 1e-9);
        }
        assert!((blackbody_table_kelvin(0) - BLACKBODY_T_MIN).abs() < 1e-6);
        assert!((blackbody_table_kelvin(BLACKBODY_COUNT - 1) - BLACKBODY_T_MAX).abs() < 1e-6);
        assert_eq!(planck(500.0, 0.0), 0.0);
    }

    #[test]
    fn greys_and_white_upsample_flat_and_exact() {
        let table = spectral_table();
        for g in [0.0, 0.18, 0.5, 0.9, 1.0, 3.5] {
            for l in [380.0, 450.0, 555.0, 700.0] {
                assert_eq!(upsample(table, [g, g, g], l), g);
            }
        }
        // the flat spectrum's colour is white (film white balance)
        let w = rgb_of_spectrum(|_| 1.0);
        assert!(w.iter().all(|c| (c - 1.0).abs() < 1e-9), "{w:?}");
    }

    #[test]
    fn saturated_colours_stay_inside_zero_one() {
        let table = spectral_table();
        for rgb in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.9, 0.1, 0.6]] {
            for i in 0..=84 {
                let l = LAMBDA_MIN + i as f64 * 5.0;
                let v = upsample(table, rgb, l);
                assert!((0.0..=1.0).contains(&v), "{rgb:?} at {l}: {v}");
            }
        }
        // scaling the colour scales its spectrum (BSDF values of any magnitude)
        let a = upsample(table, [0.8, 0.3, 0.1], 610.0);
        let b = upsample(table, [8.0, 3.0, 1.0], 610.0);
        assert!((b - 10.0 * a).abs() < 1e-9 * b.abs().max(1.0));
    }

    #[test]
    fn round_trip_rgb_spectrum_rgb() {
        let table = spectral_table();
        let colours = [
            [0.8, 0.2, 0.1],
            [0.1, 0.5, 0.2],
            [0.2, 0.3, 0.9],
            [0.9, 0.85, 0.3],
            [0.5, 0.5, 0.45],
            [0.05, 0.02, 0.01],
            [0.7, 0.1, 0.7],
        ];
        for c in colours {
            let back = rgb_of_spectrum(|l| upsample(table, c, l));
            for k in 0..3 {
                let err = (back[k] - c[k]).abs();
                assert!(err < 0.02 * c[0].max(c[1]).max(c[2]), "{c:?} -> {back:?}");
            }
        }
    }

    #[test]
    fn table_layout_matches_the_header() {
        let t = spectral_table();
        assert_eq!(t[OFS_RES] as usize, TABLE_RES);
        assert_eq!(t.len(), OFS_COEFFS + 3 * TABLE_RES * TABLE_RES * 3);
        assert!(OFS_D65 + D65_COUNT <= OFS_BLACKBODY && OFS_BLACKBODY + BLACKBODY_COUNT <= OFS_COEFFS);
        assert!((t[OFS_D65 + 20] - 100.0).abs() < 1e-6);
        assert!(t.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn setting_is_final_renders_only() {
        assert!(!spectral_wanted(false, false, None));
        assert!(spectral_wanted(true, false, None));
        assert!(!spectral_wanted(true, true, None));
        assert!(!spectral_wanted(true, true, Some("1")));
        assert!(!spectral_wanted(true, false, Some("0")));
        assert!(spectral_wanted(false, false, Some(" 1 ")));
        assert!(spectral_wanted(true, false, Some("yes")));
    }

    // LUNA-NEXT rank 12: a thin film over a metal, per wavelength
    #[test]
    fn conductor_film_of_ior_one_is_the_bare_metal() {
        for &f0 in &[0.04, 0.3, 0.6, 0.95] {
            for &t in &[0.0, 120.0, 333.0, 900.0] {
                for &l in &[400.0, 550.0, 700.0] {
                    let r = thin_film_conductor_mono(1.0, t, 1.0, f0, l);
                    assert!((r - f0).abs() < 1e-6, "f0 {f0} t {t} l {l}: {r}");
                }
            }
            // grazing still reaches white, whatever the (invisible) film's thickness
            let a = thin_film_conductor_mono(0.05, 100.0, 1.0, f0, 550.0);
            let b = thin_film_conductor_mono(0.05, 700.0, 1.0, f0, 550.0);
            assert!((a - b).abs() < 1e-9 && a > f0);
        }
    }

    #[test]
    fn conductor_film_closed_form_is_the_airy_series() {
        // r = r12 + (1 - r12^2) r23 e^{id} sum_m (-r12 r23 e^{id})^m, r23 = a e^{i phi}: summed to 400 orders
        let series = |r12: f64, a: f64, phi: f64, d: f64| {
            let (zr, zi) = (a * (d + phi).cos(), a * (d + phi).sin());
            let (qr, qi) = (-r12 * zr, -r12 * zi);
            let (mut sr, mut si, mut pr, mut pi) = (0.0, 0.0, 1.0, 0.0);
            for _ in 0..400 {
                sr += pr;
                si += pi;
                let (nr, ni) = (pr * qr - pi * qi, pr * qi + pi * qr);
                pr = nr;
                pi = ni;
            }
            let t = 1.0 - r12 * r12;
            let (er, ei) = (r12 + t * (zr * sr - zi * si), t * (zr * si + zi * sr));
            er * er + ei * ei
        };
        for &(cos1, t, eta2, f0, l) in &[
            (1.0, 300.0, 1.5, 0.6, 550.0),
            (0.7, 250.0, 2.2, 0.08, 480.0),
            (0.3, 610.0, 1.33, 0.9, 650.0),
            (0.9, 90.0, 1.8, 0.25, 420.0),
        ] {
            let (r12s, r12p, a, ps, pp, d) = thin_film_conductor_terms(cos1, t, eta2, f0, l).unwrap();
            let want = 0.5 * (series(r12s, a, ps, d) + series(r12p, a, pp, d));
            let got = thin_film_conductor_mono(cos1, t, eta2, f0, l);
            assert!((got - want).abs() < 1e-9, "{cos1} {t} {eta2} {f0} {l}: {got} vs {want}");
        }
    }

    #[test]
    fn conductor_film_stays_in_range_and_fringes_move_with_thickness() {
        for i in 0..=20 {
            let cos1 = 0.01 + 0.99 * i as f64 / 20.0;
            for &eta2 in &[1.2, 1.5, 2.2, 2.8] {
                for &f0 in &[0.0, 0.02, 0.5, 1.0] {
                    for t in (0..1000).step_by(37) {
                        let r = thin_film_conductor_mono(cos1, t as f64, eta2, f0, 555.0);
                        assert!(r.is_finite() && (0.0..=1.0).contains(&r));
                    }
                }
            }
        }
        // a blued steel: the film's colour comes from interference, so the spectrum changes with thickness
        let spec = |t: f64| [420.0, 500.0, 580.0, 660.0].map(|l| thin_film_conductor_mono(1.0, t, 2.2, 0.1, l));
        let (a, b) = (spec(60.0), spec(90.0));
        assert!(a.iter().zip(&b).any(|(x, y)| (x - y).abs() > 0.05), "{a:?} vs {b:?}");
        // a quarter wave (in the film) apart flips a fringe: max and min of one wavelength
        let l = 550.0;
        let rs: Vec<f64> = (0..200).map(|t| thin_film_conductor_mono(1.0, t as f64, 2.2, 0.1, l)).collect();
        let (lo, hi) = rs.iter().fold((1.0f64, 0.0f64), |(lo, hi), &r| (lo.min(r), hi.max(r)));
        assert!(hi - lo > 0.2, "fringe contrast {lo}..{hi}");
    }
}
