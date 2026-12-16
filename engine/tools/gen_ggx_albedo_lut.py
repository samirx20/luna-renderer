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
"""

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
    main()
