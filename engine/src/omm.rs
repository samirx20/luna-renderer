//! LUNA-NEXT rank 14: opacity micromaps (VK_EXT_opacity_micromap) for alpha cut-outs (foliage, fences, hair cards).
//!
//! Every ray that meets an alpha-tested triangle runs the shaders' cut-out test (a texture lookup in the any-hit loop),
//! even where the texture is plainly solid or plainly empty. An opacity micromap tells the traversal hardware which
//! parts of a triangle are known opaque (committed without the loop) or known transparent (skipped), and leaves the
//! rest "unknown" to the loop as before.
//!
//! The bake must never be wrong, only unsure. It reads a small conservative copy of the texture (`Coverage`: per cell
//! the minimum and maximum of the texels under it) and calls a region opaque only when its smallest possible alpha
//! passes the threshold, transparent only when its largest fails, both over the cells its UVs touch grown by
//! `DILATE` cells (bilinear filtering and a coarser resident mip reach past a texel), at the wrapped and the clamped
//! UV (the sampler's address mode isn't known here). Anything else stays unknown.
//!
//! Each triangle is either one special index (fully transparent / opaque / unknown: no data) or a level-1, 4-state
//! micromap of its four sub-triangles packed in the Vulkan specification's bird-curve micro-triangle index order
//! (`VK_EXT_opacity_micromap`, Vulkan Specification, "Ray Opacity Micromap" `[[ray-opacity-micromap]]` and
//! `BarycentricsToSpaceFillingCurveIndex`):
//!   - index 0 (bits 0..1): sub-triangle nearest vertex 0 (`w0 >= 0.5`)
//!   - index 1 (bits 2..3): middle sub-triangle, ordering flipped (`w0 <= 0.5 && w1 <= 0.5 && w2 <= 0.5`)
//!   - index 2 (bits 4..5): sub-triangle nearest vertex 1 (`w1 >= 0.5`)
//!   - index 3 (bits 6..7): sub-triangle nearest vertex 2, ordering flipped (`w2 >= 0.5`)
//!
//! `ROSTRUM_RT_OMM=0` turns micromaps off; `ROSTRUM_RT_OMM=tri` keeps whole-triangle special indices only.

use std::sync::Arc;

/// Longest side of a `Coverage` grid.
pub const COVERAGE_MAX_SIDE: u32 = 128;
/// Cells a region grows by on each side before its min / max is read.
pub const DILATE: i32 = 2;
/// A sub-triangle spanning more than this many cells along an edge stays unknown (bake time stays bounded).
pub const MAX_SAMPLES_PER_EDGE: u32 = 64;

/// Min and max (0..255) of one channel per cell.
#[derive(Clone, Debug, PartialEq)]
pub struct Channel {
    pub min: Vec<u8>,
    pub max: Vec<u8>,
}

/// A texture's conservative opacity copy: its red channel (grey opacity maps, material flag "from grey") and its
/// alpha (None = every texel 255).
#[derive(Clone, Debug, PartialEq)]
pub struct Coverage {
    pub cw: u32,
    pub ch: u32,
    pub r: Channel,
    pub a: Option<Channel>,
}

fn grid(w: u32, h: u32) -> (u32, u32) {
    let s = w.max(h).max(1);
    let f = s.div_ceil(COVERAGE_MAX_SIDE).max(1);
    (w.div_ceil(f).max(1), h.div_ceil(f).max(1))
}

impl Coverage {
    /// Serialised bytes for the disk texture cache (`cw`, `ch`, `has_a`, channel mins/maxes).
    pub fn encode(&self) -> Vec<u8> {
        let n = (self.cw as usize) * (self.ch as usize);
        let mut out = Vec::with_capacity(9 + n * if self.a.is_some() { 4 } else { 2 });
        out.extend_from_slice(&self.cw.to_le_bytes());
        out.extend_from_slice(&self.ch.to_le_bytes());
        out.push(self.a.is_some() as u8);
        out.extend_from_slice(&self.r.min);
        out.extend_from_slice(&self.r.max);
        if let Some(a) = &self.a {
            out.extend_from_slice(&a.min);
            out.extend_from_slice(&a.max);
        }
        out
    }

    /// Reads [`Self::encode`] back; None when malformed or out of bounds.
    pub fn decode(bytes: &[u8]) -> Option<Arc<Self>> {
        if bytes.len() < 9 {
            return None;
        }
        let cw = u32::from_le_bytes(bytes[0..4].try_into().ok()?);
        let ch = u32::from_le_bytes(bytes[4..8].try_into().ok()?);
        let has_a = bytes[8];
        if !(1..=COVERAGE_MAX_SIDE).contains(&cw) || !(1..=COVERAGE_MAX_SIDE).contains(&ch) || has_a > 1 {
            return None;
        }
        let n = (cw as usize).checked_mul(ch as usize)?;
        let need = 9usize.checked_add(n.checked_mul(if has_a == 1 { 4 } else { 2 })?)?;
        if bytes.len() != need {
            return None;
        }
        let rest = &bytes[9..];
        let r = Channel { min: rest[0..n].to_vec(), max: rest[n..2 * n].to_vec() };
        let a = (has_a == 1).then(|| Channel { min: rest[2 * n..3 * n].to_vec(), max: rest[3 * n..4 * n].to_vec() });
        Some(Arc::new(Self { cw, ch, r, a }))
    }

    /// From 8-bit RGBA texels (`px.len() >= w * h * 4`).
    pub fn from_rgba8(w: u32, h: u32, px: &[u8]) -> Option<Arc<Self>> {
        Self::build(w, h, |i, c| px.get(i * 4 + c).map_or(255, |&b| b))
    }

    /// From float RGBA texels: each value floored into the minimum and ceiled into the maximum (conservative).
    pub fn from_rgbaf(w: u32, h: u32, px: &[f32]) -> Option<Arc<Self>> {
        // floor and ceil go to the two passes: min uses floor, max uses ceil (Coverage::build takes one value, so the
        // float path builds its two grids itself)
        if w == 0 || h == 0 || px.len() < (w as usize) * (h as usize) * 4 {
            return None;
        }
        let q = |v: f32, up: bool| {
            let s = v.clamp(0.0, 1.0) * 255.0;
            (if up { s.ceil() } else { s.floor() }) as u8
        };
        let lo = Self::build(w, h, |i, c| q(px[i * 4 + c], false))?;
        let hi = Self::build(w, h, |i, c| q(px[i * 4 + c], true))?;
        let mut out = (*lo).clone();
        out.r.max = hi.r.max.clone();
        out.a = match (&lo.a, &hi.a) {
            (None, None) => None,
            _ => {
                let n = (out.cw * out.ch) as usize;
                let amin = lo.a.as_ref().map_or(vec![255; n], |a| a.min.clone());
                let amax = hi.a.as_ref().map_or(vec![255; n], |a| a.max.clone());
                Some(Channel { min: amin, max: amax })
            }
        };
        Some(Arc::new(out))
    }

    fn build(w: u32, h: u32, texel: impl Fn(usize, usize) -> u8) -> Option<Arc<Self>> {
        if w == 0 || h == 0 {
            return None;
        }
        let (cw, ch) = grid(w, h);
        let n = (cw * ch) as usize;
        let mut r = Channel { min: vec![255; n], max: vec![0; n] };
        let mut a = Channel { min: vec![255; n], max: vec![0; n] };
        let mut a_varies = false;
        for y in 0..h {
            let cy = (y as u64 * ch as u64 / h as u64) as u32;
            for x in 0..w {
                let cx = (x as u64 * cw as u64 / w as u64) as u32;
                let c = (cy * cw + cx) as usize;
                let i = (y * w + x) as usize;
                let (rv, av) = (texel(i, 0), texel(i, 3));
                r.min[c] = r.min[c].min(rv);
                r.max[c] = r.max[c].max(rv);
                a.min[c] = a.min[c].min(av);
                a.max[c] = a.max[c].max(av);
                a_varies |= av != 255;
            }
        }
        Some(Arc::new(Self { cw, ch, r, a: a_varies.then_some(a) }))
    }

    /// The (min, max) in 0..1 of the chosen channel over every cell `uv` can reach (wrapped and clamped, grown by
    /// DILATE cells).
    fn range_at(&self, grey: bool, uv: [f32; 2], lo: &mut f32, hi: &mut f32) {
        let ch = if grey {
            Some(&self.r)
        } else {
            match &self.a {
                Some(a) => Some(a),
                None => {
                    *lo = lo.min(1.0);
                    *hi = hi.max(1.0);
                    return;
                }
            }
        };
        let Some(ch) = ch else { return };
        let (w, h) = (self.cw as i32, self.ch as i32);
        let wrapped = [uv[0] - uv[0].floor(), uv[1] - uv[1].floor()];
        let clamped = [uv[0].clamp(0.0, 1.0), uv[1].clamp(0.0, 1.0)];
        for (k, p) in [wrapped, clamped].iter().enumerate() {
            if k == 1 && clamped == wrapped {
                break;
            }
            let cx = ((p[0] * w as f32) as i32).clamp(0, w - 1);
            let cy = ((p[1] * h as f32) as i32).clamp(0, h - 1);
            for dy in -DILATE..=DILATE {
                for dx in -DILATE..=DILATE {
                    // a grown cell wraps (repeat) and clamps (edge): both are possible texels
                    for (x, y) in [((cx + dx).rem_euclid(w), (cy + dy).rem_euclid(h)), ((cx + dx).clamp(0, w - 1), (cy + dy).clamp(0, h - 1))] {
                        let c = (y * w + x) as usize;
                        *lo = lo.min(ch.min[c] as f32 / 255.0);
                        *hi = hi.max(ch.max[c] as f32 / 255.0);
                    }
                }
            }
        }
    }
}

/// 4-state opacity values (VK_EXT_opacity_micromap).
pub const STATE_TRANSPARENT: u8 = 0;
pub const STATE_OPAQUE: u8 = 1;
pub const STATE_UNKNOWN: u8 = 2; // unknown transparent: the any-hit loop decides

/// `VkOpacityMicromapSpecialIndexEXT`
pub const SPECIAL_FULLY_TRANSPARENT: i32 = -1;
pub const SPECIAL_FULLY_OPAQUE: i32 = -2;
pub const SPECIAL_FULLY_UNKNOWN_TRANSPARENT: i32 = -3;

/// How a material cuts out (the shaders' test: base alpha x the texel's alpha (or red) >= threshold).
#[derive(Clone, Copy, Debug)]
pub struct Cutout {
    pub alpha_factor: f32,
    pub threshold: f32,
    pub grey: bool,
}

/// The state of the region of the UV triangle (a, b, c).
pub fn region_state(cov: &Coverage, cut: Cutout, a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> u8 {
    let cells = |p: [f32; 2], q: [f32; 2]| ((p[0] - q[0]) * cov.cw as f32).abs().max(((p[1] - q[1]) * cov.ch as f32).abs());
    let span = cells(a, b).max(cells(b, c)).max(cells(c, a));
    if !span.is_finite() || span > MAX_SAMPLES_PER_EDGE as f32 {
        return STATE_UNKNOWN;
    }
    // samples no further apart than a cell (the dilation covers the cells between them)
    let n = span.ceil().max(1.0) as u32;
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for i in 0..=n {
        for j in 0..=(n - i) {
            let (s, t) = (i as f32 / n as f32, j as f32 / n as f32);
            let p = [a[0] + (b[0] - a[0]) * s + (c[0] - a[0]) * t, a[1] + (b[1] - a[1]) * s + (c[1] - a[1]) * t];
            cov.range_at(cut.grey, p, &mut lo, &mut hi);
        }
    }
    if !lo.is_finite() {
        return STATE_UNKNOWN;
    }
    if hi * cut.alpha_factor < cut.threshold {
        STATE_TRANSPARENT
    } else if lo * cut.alpha_factor >= cut.threshold {
        STATE_OPAQUE
    } else {
        STATE_UNKNOWN
    }
}

fn mix(w: [f32; 3], uv: &[[f32; 2]; 3]) -> [f32; 2] {
    [
        w[0] * uv[0][0] + w[1] * uv[1][0] + w[2] * uv[2][0],
        w[0] * uv[0][1] + w[1] * uv[1][1] + w[2] * uv[2][1],
    ]
}

/// The four level-1 sub-triangles in the Vulkan `VK_EXT_opacity_micromap` bird-curve micro-triangle index order
/// (`chapters/raytraversal.adoc` § "Ray Opacity Micromap" `[[ray-opacity-micromap]]` and
/// `appendices/VK_EXT_opacity_micromap.adoc` `BarycentricsToSpaceFillingCurveIndex`,
/// https://registry.khronos.org/vulkan/specs/latest/html/vkspec.html#ray-opacity-micromap), as barycentric weights
/// `(w0, w1, w2)` of their corners:
/// - index 0: nearest vertex 0 (`(1,0,0), (0.5,0.5,0), (0.5,0,0.5)`)
/// - index 1: middle sub-triangle, ordering flipped (`(0.5,0.5,0), (0,0.5,0.5), (0.5,0,0.5)`)
/// - index 2: nearest vertex 1 (`(0.5,0.5,0), (0,1,0), (0,0.5,0.5)`)
/// - index 3: nearest vertex 2, ordering flipped (`(0.5,0,0.5), (0,0.5,0.5), (0,0,1)`)
pub const LEVEL1: [[[f32; 3]; 3]; 4] = [
    [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5]],
    [[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]],
    [[0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 0.5]],
    [[0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]],
];

/// One mesh's bake: per triangle its micromap index (>= 0: an entry of `triangles`) or a special index; per entry
/// (data byte offset, subdivision level, format) and the packed 4-state data (2 bits a sub-triangle, LSB first).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bake {
    pub index: Vec<i32>,
    pub triangles: Vec<(u32, u16, u16)>,
    pub data: Vec<u8>,
    /// triangles whose traversal no longer runs the cut-out test everywhere
    pub known: u32,
}

/// Bakes every triangle of `indices` (UVs per vertex in `uvs`). `per_triangle_only` = special indices only.
pub fn bake(uvs: &[[f32; 2]], indices: &[u32], cov: &Coverage, cut: Cutout, per_triangle_only: bool) -> Bake {
    let mut out = Bake::default();
    for t in indices.chunks_exact(3) {
        let Some(uv) = (|| Some([*uvs.get(t[0] as usize)?, *uvs.get(t[1] as usize)?, *uvs.get(t[2] as usize)?]))() else {
            out.index.push(SPECIAL_FULLY_UNKNOWN_TRANSPARENT);
            continue;
        };
        let whole = region_state(cov, cut, uv[0], uv[1], uv[2]);
        if whole != STATE_UNKNOWN || per_triangle_only {
            out.index.push(match whole {
                STATE_TRANSPARENT => SPECIAL_FULLY_TRANSPARENT,
                STATE_OPAQUE => SPECIAL_FULLY_OPAQUE,
                _ => SPECIAL_FULLY_UNKNOWN_TRANSPARENT,
            });
            out.known += (whole != STATE_UNKNOWN) as u32;
            continue;
        }
        let states: Vec<u8> =
            LEVEL1.iter().map(|s| region_state(cov, cut, mix(s[0], &uv), mix(s[1], &uv), mix(s[2], &uv))).collect();
        if states.iter().all(|&s| s == STATE_UNKNOWN) {
            out.index.push(SPECIAL_FULLY_UNKNOWN_TRANSPARENT);
            continue;
        }
        let byte = states.iter().enumerate().fold(0u8, |b, (k, &s)| b | (s << (2 * k)));
        out.index.push(out.triangles.len() as i32);
        out.triangles.push((out.data.len() as u32, 1, 2));
        out.data.push(byte);
        out.known += 1;
    }
    out
}

/// `ROSTRUM_RT_OMM`: "0" / "off" = none; "tri" = whole-triangle special indices only; else level 1.
pub fn omm_mode_from_env(v: Option<&str>) -> Option<bool> {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("0") | Some("off") => None,
        Some("tri") | Some("triangle") => Some(true),
        _ => Some(false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 64 x 64 RGBA: alpha 255 left of column `x0`, 0 from it on.
    fn cut_at(x0: u32) -> Arc<Coverage> {
        let (w, h) = (64u32, 64u32);
        let mut px = vec![255u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in x0..w {
                px[((y * w + x) * 4 + 3) as usize] = 0;
            }
        }
        Coverage::from_rgba8(w, h, &px).unwrap()
    }

    fn half() -> Arc<Coverage> {
        cut_at(32)
    }

    const CUT: Cutout = Cutout { alpha_factor: 1.0, threshold: 0.5, grey: false };

    #[test]
    fn solid_and_empty_regions_are_known_the_edge_is_not() {
        let c = half();
        assert_eq!(region_state(&c, CUT, [0.1, 0.2], [0.2, 0.2], [0.1, 0.3]), STATE_OPAQUE);
        assert_eq!(region_state(&c, CUT, [0.7, 0.2], [0.8, 0.2], [0.7, 0.3]), STATE_TRANSPARENT);
        assert_eq!(region_state(&c, CUT, [0.45, 0.2], [0.55, 0.2], [0.45, 0.3]), STATE_UNKNOWN);
        // a region one texel from the edge is still unsure (bilinear filtering reaches across)
        assert_eq!(region_state(&c, CUT, [0.49, 0.2], [0.495, 0.2], [0.49, 0.21]), STATE_UNKNOWN);
        // the base alpha takes part: half alpha never passes a 0.6 threshold
        let dim = Cutout { alpha_factor: 0.5, threshold: 0.6, grey: false };
        assert_eq!(region_state(&c, dim, [0.1, 0.2], [0.2, 0.2], [0.1, 0.3]), STATE_TRANSPARENT);
    }

    #[test]
    fn a_texture_without_alpha_is_opaque_and_grey_reads_red() {
        let px = vec![0u8, 0, 0, 255].repeat(16 * 16);
        let c = Coverage::from_rgba8(16, 16, &px).unwrap();
        assert!(c.a.is_none());
        assert_eq!(region_state(&c, CUT, [0.1, 0.1], [0.9, 0.1], [0.1, 0.9]), STATE_OPAQUE);
        let grey = Cutout { grey: true, ..CUT };
        assert_eq!(region_state(&c, grey, [0.1, 0.1], [0.9, 0.1], [0.1, 0.9]), STATE_TRANSPARENT);
    }

    #[test]
    fn the_wrap_edge_counts_both_sides() {
        // just past u = 1 wraps to the opaque left and clamps to the transparent right column
        let c = half();
        assert_eq!(region_state(&c, CUT, [1.01, 0.2], [1.02, 0.2], [1.01, 0.21]), STATE_UNKNOWN);
    }

    #[test]
    fn whole_triangles_take_special_indices_and_split_ones_a_level_1_map() {
        let c = half();
        // a quad over the whole texture: two triangles, each crossing the edge
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.1, 0.1], [0.2, 0.1], [0.1, 0.2]];
        let idx = [0u32, 1, 2, 0, 2, 3, 4, 5, 6];
        let b = bake(&uvs, &idx, &c, CUT, false);
        assert_eq!(b.index.len(), 3);
        assert_eq!(b.index[2], SPECIAL_FULLY_OPAQUE);
        for &i in &b.index[..2] {
            assert!(i >= 0 || i == SPECIAL_FULLY_UNKNOWN_TRANSPARENT);
        }
        for &(off, level, fmt) in &b.triangles {
            assert!((off as usize) < b.data.len());
            assert_eq!((level, fmt), (1, 2));
        }
        // the per-triangle mode never writes data
        let t = bake(&uvs, &idx, &c, CUT, true);
        assert!(t.triangles.is_empty() && t.data.is_empty());
        assert_eq!(t.index[2], SPECIAL_FULLY_OPAQUE);
    }

    #[test]
    fn level_1_states_pack_lsb_first_in_order() {
        let state = |byte: u8, idx: usize| (byte >> (2 * idx)) & 3;

        // 1. Index 2 (nearest vertex 1) uniquely transparent; indices 0, 1, 3 unknown.
        let c16 = cut_at(16);
        let uvs = [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]];
        let b = bake(&uvs, &[0, 1, 2], &c16, CUT, false);
        assert_eq!(b.index, vec![0]);
        assert_eq!(
            [state(b.data[0], 0), state(b.data[0], 1), state(b.data[0], 2), state(b.data[0], 3)],
            [STATE_UNKNOWN, STATE_UNKNOWN, STATE_TRANSPARENT, STATE_UNKNOWN]
        );

        // 2. Index 0 (nearest vertex 0) uniquely unknown; indices 1, 2, 3 opaque.
        let c48 = cut_at(48);
        let b0 = bake(&[[0.9, 0.1], [0.1, 0.1], [0.1, 0.9]], &[0, 1, 2], &c48, CUT, false);
        assert_eq!(
            [state(b0.data[0], 0), state(b0.data[0], 1), state(b0.data[0], 2), state(b0.data[0], 3)],
            [STATE_UNKNOWN, STATE_OPAQUE, STATE_OPAQUE, STATE_OPAQUE]
        );

        // 3. Index 3 (nearest vertex 2) uniquely unknown; indices 0, 1, 2 opaque.
        let b3 = bake(&[[0.1, 0.1], [0.1, 0.9], [0.9, 0.1]], &[0, 1, 2], &c48, CUT, false);
        assert_eq!(
            [state(b3.data[0], 0), state(b3.data[0], 1), state(b3.data[0], 2), state(b3.data[0], 3)],
            [STATE_OPAQUE, STATE_OPAQUE, STATE_OPAQUE, STATE_UNKNOWN]
        );

        // 4. Index 1 (middle sub-triangle) uniquely opaque; indices 0, 2, 3 unknown.
        let (w, h) = (64u32, 64u32);
        let mut px = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                if x + y >= 32 && x < 37 && y < 37 {
                    let i = ((y * w + x) * 4) as usize;
                    px[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
        let mid_cov = Coverage::from_rgba8(w, h, &px).unwrap();
        let b1 = bake(&uvs, &[0, 1, 2], &mid_cov, CUT, false);
        assert_eq!(
            [state(b1.data[0], 0), state(b1.data[0], 1), state(b1.data[0], 2), state(b1.data[0], 3)],
            [STATE_UNKNOWN, STATE_OPAQUE, STATE_UNKNOWN, STATE_UNKNOWN]
        );
    }

    #[test]
    fn float_coverage_is_conservative() {
        let px = vec![0.5f32, 0.5, 0.5, 0.501].repeat(4);
        let c = Coverage::from_rgbaf(2, 2, &px).unwrap();
        let a = c.a.as_ref().unwrap();
        assert!(a.min[0] as f32 / 255.0 <= 0.501 && a.max[0] as f32 / 255.0 >= 0.501);
        assert_eq!(omm_mode_from_env(Some("0")), None);
        assert_eq!(omm_mode_from_env(Some("tri")), Some(true));
        assert_eq!(omm_mode_from_env(None), Some(false));
    }

    #[test]
    fn coverage_round_trips_through_cache_bytes() {
        let c = half();
        let bytes = c.encode();
        assert_eq!(Coverage::decode(&bytes).as_deref(), Some(&*c));
        assert_eq!(Coverage::decode(&bytes[..bytes.len() - 1]), None);
        let opaque = Coverage::from_rgba8(8, 8, &vec![255u8; 8 * 8 * 4]).unwrap();
        assert!(opaque.a.is_none());
        assert_eq!(Coverage::decode(&opaque.encode()).as_deref(), Some(&*opaque));
    }
}
