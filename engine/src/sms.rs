//! LUNA-NEXT rank 8: the host half of specular manifold sampling (caustics_vcm.slang A2). The shadow stage seeds its
//! manifold walks toward the caustic glass through a table of world bounding spheres (CvParams.smsCasters); this
//! module builds that table and the `sms` control word that switches SMS on in place of the straight-seed MNEE.

use glam::{Mat4, Vec3};

use crate::types::GpuMaterial;

/// CvParams.smsCasters entries (caustics_vcm.slang CV_SMS_MAX_CASTERS).
pub const SMS_MAX_CASTERS: usize = 32;
/// Byte offset of CvParams.sms (after sceneCenterRadius, gather, mnee, counts, control).
pub const SMS_PARAMS_OFFSET: usize = 5 * 16;
/// CvParams.sms + smsCasters, in u32 words.
pub const SMS_WORDS: usize = 4 + 4 * SMS_MAX_CASTERS;
/// CvParams.sms.w: some caustic glass disperses (caustics_vcm.slang CV_SMS_DISPERSIVE).
pub const SMS_DISPERSIVE: u32 = 1;
/// caustics_vcm.slang CV_FLAG_SMS (CvParams.control.x): photons skip the chains SMS sums.
pub const CV_FLAG_SMS: u32 = 16;

/// Luna (g): common.slang LUNA_SPEC_ROUGH_MAX, the one roughness below which the caustic estimators call a surface
/// smooth (the shaders' caustic-glass and smooth dielectric / mirror tests use the same number).
pub const SPEC_ROUGH_MAX: f32 = 0.08;

/// Smooth solid caustic glass: wavefront.slang wfIsMneeCausticGlass and caustics_vcm.slang cvIsCausticGlassInst
/// (the instance must also cast shadows: ray mask bit 2, the caller's test).
pub fn is_caustic_glass(mat: &GpuMaterial) -> bool {
    mat.coat_params[3] >= 0.95
        && (mat.tex_ids1[2] & 0x40) == 0
        && mat.rough_metal_ior_spec[0] < SPEC_ROUGH_MAX
        && mat.rough_metal_ior_spec[1] <= 0.5
}

/// A smooth mirror SMS reflects off for point-like lights: caustics_vcm.slang cvIsSmoothMirror (the instance must
/// also cast shadows: cvIsSmsMirrorInst, the caller's test).
pub fn is_sms_mirror(mat: &GpuMaterial) -> bool {
    mat.rough_metal_ior_spec[1] > 0.5 && mat.rough_metal_ior_spec[0] < SPEC_ROUGH_MAX
}

/// The material disperses (caustics_vcm.slang cvMaterialDisperses: dispersion scale > 0.005 of 255).
pub fn disperses(mat: &GpuMaterial) -> bool {
    ((mat.tex_ids1[3] >> 8) & 0xFF) as f32 / 255.0 > 0.005
}

/// The world sphere around a local box `a` (min xyz, max xyz) placed by `xf`: centred in the placed corners' box,
/// reaching the farthest corner. None for an empty box or a non-finite placement.
pub fn sphere_of_aabb(a: [f32; 6], xf: &Mat4) -> Option<[f32; 4]> {
    if a[0] > a[3] || a[1] > a[4] || a[2] > a[5] {
        return None;
    }
    let corners: Vec<Vec3> = (0..8u32)
        .map(|c| {
            xf.transform_point3(Vec3::new(
                if c & 1 != 0 { a[3] } else { a[0] },
                if c & 2 != 0 { a[4] } else { a[1] },
                if c & 4 != 0 { a[5] } else { a[2] },
            ))
        })
        .collect();
    if corners.iter().any(|p| !p.is_finite()) {
        return None;
    }
    let lo = corners.iter().fold(Vec3::splat(f32::MAX), |m, p| m.min(*p));
    let hi = corners.iter().fold(Vec3::splat(f32::MIN), |m, p| m.max(*p));
    let c = (lo + hi) * 0.5;
    let r = corners.iter().map(|p| (*p - c).length()).fold(0.0f32, f32::max);
    Some([c.x, c.y, c.z, r.max(1e-4)])
}

/// The sphere enclosing every sphere of `s` (centre of their boxes, out to the farthest surface).
fn enclosing(s: &[[f32; 4]]) -> [f32; 4] {
    let mut lo = Vec3::splat(f32::MAX);
    let mut hi = Vec3::splat(f32::MIN);
    for q in s {
        let c = Vec3::new(q[0], q[1], q[2]);
        lo = lo.min(c - Vec3::splat(q[3]));
        hi = hi.max(c + Vec3::splat(q[3]));
    }
    let c = (lo + hi) * 0.5;
    let r = s.iter().map(|q| (Vec3::new(q[0], q[1], q[2]) - c).length() + q[3]).fold(0.0f32, f32::max);
    [c.x, c.y, c.z, r]
}

/// At most `max` spheres covering every sphere of `s`: the spheres themselves when they fit, else runs of them along
/// the axis their centres spread most, each replaced by its enclosing sphere. Every caster stays inside a seed cone
/// target (a caster outside all of them would lose its caustics).
pub fn merge_spheres(mut s: Vec<[f32; 4]>, max: usize) -> Vec<[f32; 4]> {
    if s.len() <= max || max == 0 {
        return s;
    }
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for q in &s {
        for k in 0..3 {
            lo[k] = lo[k].min(q[k]);
            hi[k] = hi[k].max(q[k]);
        }
    }
    let axis = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap_or(0);
    s.sort_by(|a, b| a[axis].total_cmp(&b[axis]));
    let n = s.len();
    (0..max).map(|i| enclosing(&s[i * n / max..(i + 1) * n / max])).collect()
}

/// The glass and mirror spheres within SMS_MAX_CASTERS together: each kind merged (merge_spheres) to its share, the
/// mirrors to at most half when both are there, the glass to the rest.
pub fn allot(glass: Vec<[f32; 4]>, mirrors: Vec<[f32; 4]>) -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
    let half = SMS_MAX_CASTERS / 2;
    let mirror_max = if glass.is_empty() { SMS_MAX_CASTERS } else { mirrors.len().min(half) };
    let mirrors = merge_spheres(mirrors, mirror_max);
    let glass = merge_spheres(glass, SMS_MAX_CASTERS - mirrors.len());
    (glass, mirrors)
}

/// CvParams.sms + smsCasters as words: caster count, trial cap (0 = the shader's 64), result cap (f32 bits, 0 = none),
/// flags (dispersive | mirror count << 8), then (centre, radius) per caster, the glass first. No spheres = SMS off (the
/// shadow stage keeps chain MNEE).
pub fn sms_words(glass: &[[f32; 4]], mirrors: &[[f32; 4]], trials: u32, cap: f32, dispersive: bool) -> [u32; SMS_WORDS] {
    let mut w = [0u32; SMS_WORDS];
    let spheres: Vec<[f32; 4]> = glass.iter().chain(mirrors.iter()).copied().take(SMS_MAX_CASTERS).collect();
    let n = spheres.len();
    if n == 0 {
        return w;
    }
    let nm = n - glass.len().min(n);
    w[0] = n as u32;
    w[1] = trials;
    w[2] = cap.max(0.0).to_bits();
    w[3] = (if dispersive { SMS_DISPERSIVE } else { 0 }) | ((nm as u32) << 8);
    for (i, q) in spheres.iter().enumerate() {
        for k in 0..4 {
            w[4 + 4 * i + k] = q[k].to_bits();
        }
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inside(outer: [f32; 4], inner: [f32; 4]) -> bool {
        let d = Vec3::new(outer[0] - inner[0], outer[1] - inner[1], outer[2] - inner[2]).length();
        d + inner[3] <= outer[3] * 1.0001 + 1e-5
    }

    #[test]
    fn a_placed_box_sphere_reaches_every_corner() {
        let xf = Mat4::from_scale_rotation_translation(
            Vec3::new(2.0, 1.0, 1.0),
            glam::Quat::from_rotation_y(0.7),
            Vec3::new(5.0, -1.0, 3.0),
        );
        let a = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        let s = sphere_of_aabb(a, &xf).unwrap();
        for c in 0..8u32 {
            let p = xf.transform_point3(Vec3::new(
                if c & 1 != 0 { 1.0 } else { -1.0 },
                if c & 2 != 0 { 1.0 } else { -1.0 },
                if c & 4 != 0 { 1.0 } else { -1.0 },
            ));
            assert!((p - Vec3::new(s[0], s[1], s[2])).length() <= s[3] + 1e-4);
        }
        assert!(sphere_of_aabb([1.0, 0.0, 0.0, 0.0, 1.0, 1.0], &xf).is_none());
    }

    #[test]
    fn merged_spheres_cover_every_caster() {
        let s: Vec<[f32; 4]> = (0..100).map(|i| [i as f32 * 0.5, (i % 7) as f32, 0.0, 0.1 + (i % 3) as f32 * 0.05]).collect();
        let m = merge_spheres(s.clone(), SMS_MAX_CASTERS);
        assert_eq!(m.len(), SMS_MAX_CASTERS);
        for q in &s {
            assert!(m.iter().any(|o| inside(*o, *q)), "caster {q:?} outside every seed sphere");
        }
        // few enough: kept as they are
        assert_eq!(merge_spheres(s[..5].to_vec(), SMS_MAX_CASTERS), s[..5].to_vec());
    }

    #[test]
    fn glass_and_mirrors_share_the_table() {
        let g: Vec<[f32; 4]> = (0..40).map(|i| [i as f32, 0.0, 0.0, 0.2]).collect();
        let m: Vec<[f32; 4]> = (0..40).map(|i| [0.0, i as f32, 0.0, 0.2]).collect();
        let (gg, mm) = allot(g.clone(), m.clone());
        assert_eq!((gg.len(), mm.len()), (SMS_MAX_CASTERS / 2, SMS_MAX_CASTERS / 2));
        let (gg, mm) = allot(g[..3].to_vec(), m.clone());
        assert_eq!((gg.len(), mm.len()), (3, SMS_MAX_CASTERS / 2));
        let (gg, mm) = allot(Vec::new(), m.clone());
        assert_eq!((gg.len(), mm.len()), (0, SMS_MAX_CASTERS));
        let (gg, mm) = allot(g.clone(), Vec::new());
        assert_eq!((gg.len(), mm.len()), (SMS_MAX_CASTERS, 0));
        for q in &m {
            assert!(allot(g.clone(), m.clone()).1.iter().any(|o| inside(*o, *q)));
        }
    }

    #[test]
    fn the_control_words_match_the_shader_layout() {
        assert_eq!(sms_words(&[], &[], 0, 0.0, true), [0u32; SMS_WORDS]);
        let w = sms_words(&[[1.0, 2.0, 3.0, 0.5]], &[], 16, 0.0, true);
        assert_eq!(&w[..4], &[1, 16, 0, SMS_DISPERSIVE]);
        assert_eq!(f32::from_bits(w[4]), 1.0);
        assert_eq!(f32::from_bits(w[7]), 0.5);
        // mirrors follow the glass; their count in sms.w bits 8..15
        let w = sms_words(&[[1.0, 2.0, 3.0, 0.5]], &[[4.0, 0.0, 0.0, 1.0], [5.0, 0.0, 0.0, 1.0]], 0, 0.0, false);
        assert_eq!(w[0], 3);
        assert_eq!(w[3], 2 << 8);
        assert_eq!(f32::from_bits(w[8]), 4.0);
        // CvParams: five vec4s, sms, 32 casters
        assert_eq!(SMS_PARAMS_OFFSET + SMS_WORDS * 4, (5 + 1 + 32) * 16);
    }
}
