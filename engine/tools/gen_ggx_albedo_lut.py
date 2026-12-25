"""Generate the GGX directional-albedo table used by bsdf.slang (ggxSplitSum / ggxDirectionalAlbedo).

Integrates the single-scatter isotropic GGX BRDF with the height-correlated Smith G2 (the same
ggxD / ggxG1 / ggxG2 bsdf.slang evaluates), split over the Schlick Fresnel the way the split-sum
stores it:

    A(mu, r) = Int (1 - (1 - VoH)^5) f_ss(F = 1) NoL dwi
    B(mu, r) = Int (1 - VoH)^5       f_ss(F = 1) NoL dwi
    E(mu, r) = A + B                 (white directional albedo, F = 1)

so the Schlick single-scatter albedo for normal reflectance F0 is F0 * A + B.

Grid: roughness r = i / (NR - 1) (alpha = r^2, as EvalMaterial.alpha), mu = NoV = (j / (NM - 1))^2
(dense at grazing, where the albedo changes fastest). r = 0 is analytic (mirror).
Estimator: Heitz 2018 VNDF sampling, weight = G2 / G1(V), 128 x 128 stratified samples per cell.

Run:  python gen_ggx_albedo_lut.py  > table.txt   and paste the two arrays into bsdf.slang.

Glass (bsdf.slang glassAlbedo): what one bounce on rough glass keeps, reflection and refraction together, from its
thin side (into the glass) and from its dense side (out of it).
Grid: z = 0.75 (k / 11)^2 = (n - 1) / (n + 1) for 12 IOR ratios n, x 16 roughnesses i / 15, x 16 cosines (j / 15)^2.

Run:  python gen_ggx_albedo_lut.py glass   writes shaders/glass_albedo.txt (pairs of whole numbers, 65535 = 1).
"""

import sys
from pathlib import Path

import numpy as np

NR = 16
NM = 32
SQ = 128


def g1(mu, a2):
    return 2.0 * mu / (mu + np.sqrt(a2 + (1.0 - a2) * mu * mu))


def g2(nv, nl, a2):
    lv = nl * np.sqrt(a2 + (1.0 - a2) * nv * nv)
    ll = nv * np.sqrt(a2 + (1.0 - a2) * nl * nl)
    return 2.0 * nv * nl / (lv + ll)


def cell(mu, r):
    if r == 0.0:
        s = (1.0 - mu) ** 5
        return 1.0 - s, s
    alpha = r * r
    a2 = alpha * alpha
    ve = np.array([np.sqrt(max(0.0, 1.0 - mu * mu)), 0.0, mu])
    g = (np.arange(SQ) + 0.5) / SQ
    u1, u2 = np.meshgrid(g, g)
    u1 = u1.ravel()
    u2 = u2.ravel()
    vh = np.array([alpha * ve[0], alpha * ve[1], ve[2]])
    vh /= np.linalg.norm(vh)
    lensq = vh[0] ** 2 + vh[1] ** 2
    t1v = np.array([-vh[1], vh[0], 0.0]) / np.sqrt(lensq) if lensq > 1e-12 else np.array([1.0, 0.0, 0.0])
    t2v = np.cross(vh, t1v)
    rr = np.sqrt(u1)
    phi = 2.0 * np.pi * u2
    t1 = rr * np.cos(phi)
    t2 = rr * np.sin(phi)
    s = 0.5 * (1.0 + vh[2])
    t2 = (1.0 - s) * np.sqrt(np.maximum(0.0, 1.0 - t1 * t1)) + s * t2
    t3 = np.sqrt(np.maximum(0.0, 1.0 - t1 * t1 - t2 * t2))
    nh = np.outer(t1, t1v) + np.outer(t2, t2v) + np.outer(t3, vh)
    h = np.stack([alpha * nh[:, 0], alpha * nh[:, 1], np.maximum(0.0, nh[:, 2])], axis=1)
    h /= np.linalg.norm(h, axis=1, keepdims=True)
    voh = h @ ve
    l = 2.0 * voh[:, None] * h - ve[None, :]
    nl = l[:, 2]
    ok = nl > 0.0
    w = np.where(ok, g2(mu, np.maximum(nl, 1e-9), a2) / g1(mu, a2), 0.0)
    fc = (1.0 - np.clip(voh, 0.0, 1.0)) ** 5
    return float(np.mean(w * (1.0 - fc))), float(np.mean(w * fc))


def smith_lambda(c2, a2):
    return (np.sqrt(1.0 + a2 * np.maximum(1.0 - c2, 0.0) / np.maximum(c2, 1e-12)) - 1.0) / 2.0


def glass_cell(mu, r, eta_i, eta_t, u1, u2):
    a = max(r * r, 1e-4)
    a2 = a * a
    v = np.array([np.sqrt(max(1.0 - mu * mu, 0.0)), 0.0, mu])
    vh = np.array([a * v[0], 0.0, v[2]])
    vh /= np.linalg.norm(vh)
    # visible normals by spherical caps (Dupuy & Benyoub 2023)
    phi = 2.0 * np.pi * u1
    z = (1.0 - u2) * (1.0 + vh[2]) - vh[2]
    st = np.sqrt(np.clip(1.0 - z * z, 0.0, 1.0))
    h = np.stack([a * (st * np.cos(phi) + vh[0]), a * st * np.sin(phi), np.maximum(z + vh[2], 0.0)])
    h /= np.linalg.norm(h, axis=0)
    c = np.maximum(v @ h, 1e-7)
    e = eta_i / eta_t
    sin2 = np.maximum(1.0 - c * c, 0.0) * e * e
    ct = np.sqrt(np.maximum(1.0 - sin2, 0.0))
    rs = (eta_i * c - eta_t * ct) / (eta_i * c + eta_t * ct)
    rp = (eta_t * c - eta_i * ct) / (eta_t * c + eta_i * ct)
    fr = np.where(sin2 >= 1.0, 1.0, 0.5 * (rs * rs + rp * rp))
    lv = 1.0 + smith_lambda(mu * mu, a2)
    lz = 2.0 * c * h[2] - v[2]
    tz = (e * c - ct) * h[2] - e * v[2]
    refl = np.where(lz > 1e-6, lv / (lv + smith_lambda(lz * lz, a2)), 0.0) * fr
    trans = np.where(tz < -1e-6, lv / (lv + smith_lambda(tz * tz, a2)), 0.0) * (1.0 - fr)
    return float(np.mean(refl + trans))


def glass():
    g = (np.arange(SQ // 2) + 0.5) / (SQ // 2)
    u1, u2 = (u.ravel() for u in np.meshgrid(g, g))
    out = []
    for k in range(12):
        z = 0.75 * (k / 11) ** 2
        n = max((1.0 + z) / (1.0 - z), 1.0001)
        for i in range(16):
            for j in range(16):
                mu = max((j / 15) ** 2, 1e-3)
                out += [glass_cell(mu, i / 15, 1.0, n, u1, u2), glass_cell(mu, i / 15, n, 1.0, u1, u2)]
    table = np.round(np.clip(np.array(out), 0.0, 1.0) * 65535.0).astype(int)
    rows = (" ".join(map(str, table[i:i + 32])) for i in range(0, len(table), 32))
    (Path(__file__).parent.parent / "shaders" / "glass_albedo.txt").write_text("\n".join(rows) + "\n", newline="\n")


def main():
    a = np.zeros((NR, NM))
    b = np.zeros((NR, NM))
    for i in range(NR):
        r = i / (NR - 1)
        for j in range(NM):
            mu = max((j / (NM - 1)) ** 2, 1e-4)
            a[i, j], b[i, j] = cell(mu, r)
    for name, t in (("GGX_ALB_A", a), ("GGX_ALB_B", b)):
        print(f"static const float {name}[{NR * NM}] = {{")
        for i in range(NR):
            print("    " + ", ".join(f"{v:.5f}" for v in t[i]) + ",")
        print("};")
    e = a + b
    print(f"// E range: min {e.min():.4f} max {e.max():.4f}")


if __name__ == "__main__":
    glass() if sys.argv[1:] == ["glass"] else main()
