//! Screen-space Line Style (Shoot; `structure-rethink/3D.md` § 6): comic / anime outlines drawn from the frame's own
//! depth, normal, object ID and material ID, with no extra geometry.
//!
//! ONE method, three copies that must agree (each one's test draws `line_style_scene.txt` and must give its mask):
//! - this file: Luna finals and exports (the read-back frame, `RtRenderer::apply_line_style_flat`);
//! - `shaders/line_style.slang` (`line_gpu.rs`): the viewport, a post pass over Luna Raster's own targets (Solid,
//!   Material) and over the live path tracer's (Rendered: `LinePtGpu`, its ids and normals packed by line_pack.slang);
//! - `apps/3d/core/src/line_style_pass.h`: Cycles finals, over its depth / normal / IndexOB (primId) passes and
//!   CryptoMaterial's first rank.
//!
//! Depth for the silhouette and the taper is planar (view-space z) in all of them: the viewport and Luna finals turn
//! window depth into it through the inverse projection (`planar_depth`), Cycles' Z pass is it.
//!
//! The rule, pixel by pixel, against its 4 neighbours (right, left, down, up; off-frame neighbours skipped):
//! - foreground: depth finite and > 0 (background: infinite or <= 0);
//! - **silhouette**: this pixel is foreground and the neighbour is background, or the neighbour is farther by more
//!   than `depth_threshold` of its own depth (`(z1 - z0) / max(z1, 1e-4)`): the line lies on the nearer surface only;
//! - **object border**: this pixel has an object (id != 0) and the neighbour's object differs (background too);
//! - **material border**: both have a material (id != 0) and they differ;
//! - **crease**: both foreground, both normals non-zero (length² > 1e-4), and `dot(n0, n1) < cos(crease_angle)`.
//!
//! An edge pixel is the middle of its line: a round dab of half-width `r = thickness / 2` px, narrowed by depth
//! (`r / (1 + depth_taper * z / taper_distance)`, never below 0.25 px), each pixel within reach covered
//! `clamp(r + 0.5 - distance, 0, 1)` times the opacity, the strongest dab kept. The line goes over the picture as
//! `c * a + px * (1 - a)` (alpha `a + alpha * (1 - a)`). Off: nothing runs and the picture is untouched.

/// Minimum relative depth jump (of the farther depth) that counts as a silhouette (shot `lineStyle`'s default).
pub const DEPTH_THRESHOLD: f32 = 0.08;
/// Depth (scene units, m) at which `depth_taper` 1 halves a line's width.
pub const TAPER_DISTANCE: f32 = 20.0;
/// A tapered line's half-width never goes below this (px).
pub const RADIUS_FLOOR_PX: f32 = 0.25;
/// A normal shorter than this (squared length) is "none" (background, no normal written).
pub const MIN_NORMAL_LEN_SQ: f32 = 1e-4;
/// Floor of the farther depth in the relative jump.
pub const DEPTH_EPS: f32 = 1e-4;

/// Shoot Line Style settings: the shot's `lineStyle` section (`apps/3d/base/src/order.rs`, compiled by
/// `apps/3d/compile/src/shot.rs`), the same fields as `line_style_pass.h`'s `LineStyleParams` and
/// `line_style.slang`'s push constants.
#[derive(Clone, Debug, PartialEq)]
pub struct LineStyle {
    pub enabled: bool,
    pub silhouettes: bool,
    pub creases: bool,
    pub material_borders: bool,
    pub object_borders: bool,
    /// Minimum angle (degrees) between neighbouring normals that counts as a crease (60 catches 90 degree edges).
    pub crease_angle_deg: f32,
    /// The line's width in px (a dab of half that radius on each edge pixel).
    pub thickness_px: f32,
    /// Linear RGB.
    pub color: [f32; 3],
    /// 0..1.
    pub opacity: f32,
    /// Relative depth jump that counts as a silhouette (`DEPTH_THRESHOLD`).
    pub depth_threshold: f32,
    /// 0 = the same width at every depth; 1 = half as wide at `taper_distance`.
    pub depth_taper: f32,
    pub taper_distance: f32,
}

impl Default for LineStyle {
    fn default() -> Self {
        Self {
            enabled: false,
            silhouettes: true,
            creases: true,
            material_borders: true,
            object_borders: true,
            crease_angle_deg: 60.0,
            thickness_px: 1.5,
            color: [0.0, 0.0, 0.0],
            opacity: 1.0,
            depth_threshold: DEPTH_THRESHOLD,
            depth_taper: 0.5,
            taper_distance: TAPER_DISTANCE,
        }
    }
}

impl LineStyle {
    /// Whether a frame drawn with this style gets any line at all (off, no kind on, or invisible: nothing runs).
    pub fn draws(&self) -> bool {
        self.enabled
            && (self.silhouettes || self.creases || self.material_borders || self.object_borders)
            && self.opacity > 0.0
            && self.thickness_px > 0.0
    }

    /// The dab's half-width (px) on an edge pixel at depth `z` (0 or not finite: untapered).
    pub fn radius_px(&self, z: f32) -> f32 {
        let r = 0.5 * self.thickness_px.max(0.0);
        if self.depth_taper <= 0.0 || !z.is_finite() || z <= 0.0 {
            return r;
        }
        let d = self.taper_distance.max(1e-3);
        let t = r / (1.0 + self.depth_taper.clamp(0.0, 1.0) * (z / d));
        t.max(r.min(RADIUS_FLOOR_PX))
    }

    /// How far (whole px) the widest dab reaches from its edge pixel (the GPU pass's gather window).
    pub fn reach_px(&self) -> u32 {
        (0.5 * self.thickness_px.max(0.0) - 0.5).ceil().max(0.0) as u32
    }

    pub fn cos_crease(&self) -> f32 {
        self.crease_angle_deg.clamp(0.0, 180.0).to_radians().cos()
    }

    /// Plain key/value list for save / reopen round trips.
    pub fn to_kv(&self) -> Vec<(&'static str, f32)> {
        let b = |v: bool| if v { 1.0 } else { 0.0 };
        vec![
            ("enabled", b(self.enabled)),
            ("silhouettes", b(self.silhouettes)),
            ("creases", b(self.creases)),
            ("material_borders", b(self.material_borders)),
            ("object_borders", b(self.object_borders)),
            ("crease_angle", self.crease_angle_deg),
            ("thickness", self.thickness_px),
            ("r", self.color[0]),
            ("g", self.color[1]),
            ("b", self.color[2]),
            ("opacity", self.opacity),
            ("depth_threshold", self.depth_threshold),
            ("depth_taper", self.depth_taper),
            ("taper_distance", self.taper_distance),
        ]
    }

    /// Back from `to_kv()` (missing keys keep their defaults).
    pub fn from_kv(entries: &[(&str, f32)]) -> Self {
        let mut s = Self::default();
        for &(k, v) in entries {
            let on = v > 0.5;
            match k {
                "enabled" => s.enabled = on,
                "silhouettes" => s.silhouettes = on,
                "creases" => s.creases = on,
                "material_borders" => s.material_borders = on,
                "object_borders" => s.object_borders = on,
                "crease_angle" => s.crease_angle_deg = v,
                "thickness" => s.thickness_px = v,
                "r" => s.color[0] = v,
                "g" => s.color[1] = v,
                "b" => s.color[2] = v,
                "opacity" => s.opacity = v,
                "depth_threshold" => s.depth_threshold = v,
                "depth_taper" => s.depth_taper = v,
                "taper_distance" => s.taper_distance = v,
                _ => {}
            }
        }
        s
    }
}

/// One frame's buffers, row-major, `width * height` each.
pub struct EdgeBuffers<'a> {
    pub width: usize,
    pub height: usize,
    /// Depth per pixel (infinite or <= 0 = background).
    pub depth: &'a [f32],
    /// Normals per pixel (`[0, 0, 0]` = none).
    pub normals: &'a [[f32; 3]],
    /// Object IDs (0 = none).
    pub object_ids: &'a [u32],
    /// Material IDs (0 = none).
    pub material_ids: &'a [u32],
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn foreground(z: f32) -> bool {
    z.is_finite() && z > 0.0
}

/// Whether pixel `i` is an edge pixel against neighbour `j` (the module's rule).
fn edge_between(
    buf: &EdgeBuffers<'_>,
    style: &LineStyle,
    cos_crease: f32,
    i: usize,
    j: usize,
) -> bool {
    let (z0, z1) = (buf.depth[i], buf.depth[j]);
    let (fg0, fg1) = (foreground(z0), foreground(z1));
    if style.silhouettes
        && fg0
        && (!fg1 || (z0 < z1 && (z1 - z0) / z1.max(DEPTH_EPS) > style.depth_threshold))
    {
        return true;
    }
    let (o0, o1) = (buf.object_ids[i], buf.object_ids[j]);
    if style.object_borders && o0 != 0 && o0 != o1 {
        return true;
    }
    let (m0, m1) = (buf.material_ids[i], buf.material_ids[j]);
    if style.material_borders && m0 != 0 && m1 != 0 && m0 != m1 {
        return true;
    }
    if style.creases && fg0 && fg1 {
        let (n0, n1) = (buf.normals[i], buf.normals[j]);
        if dot3(n0, n0) > MIN_NORMAL_LEN_SQ
            && dot3(n1, n1) > MIN_NORMAL_LEN_SQ
            && dot3(n0, n1) < cos_crease
        {
            return true;
        }
    }
    false
}

/// The line's alpha (0..1, opacity included) for every pixel of `buf`.
pub fn detect_edges(buf: &EdgeBuffers<'_>, style: &LineStyle) -> Vec<f32> {
    let (w, h) = (buf.width, buf.height);
    let n = w * h;
    let mut alpha = vec![0.0f32; n];
    if !style.draws() || w == 0 || h == 0 {
        return alpha;
    }
    if buf.depth.len() < n
        || buf.normals.len() < n
        || buf.object_ids.len() < n
        || buf.material_ids.len() < n
    {
        return alpha;
    }
    let cos_crease = style.cos_crease();
    let opacity = style.opacity.clamp(0.0, 1.0);
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let hit = [(1isize, 0isize), (-1, 0), (0, 1), (0, -1)]
                .iter()
                .any(|&(dx, dy)| {
                    let (nx, ny) = (x as isize + dx, y as isize + dy);
                    nx >= 0
                        && ny >= 0
                        && nx < w as isize
                        && ny < h as isize
                        && edge_between(buf, style, cos_crease, i, ny as usize * w + nx as usize)
                });
            if hit {
                let z = buf.depth[i];
                stamp(
                    &mut alpha,
                    w,
                    h,
                    x,
                    y,
                    opacity,
                    style.radius_px(if foreground(z) { z } else { 0.0 }),
                );
            }
        }
    }
    alpha
}

/// A round dab of half-width `r` px on pixel (cx, cy): each pixel within reach gets `opacity * clamp(r + 0.5 - d)`,
/// kept where stronger than what is there.
fn stamp(alpha: &mut [f32], w: usize, h: usize, cx: usize, cy: usize, opacity: f32, r: f32) {
    let reach = (r - 0.5).ceil().max(0.0) as isize;
    for dy in -reach..=reach {
        for dx in -reach..=reach {
            let (x, y) = (cx as isize + dx, cy as isize + dy);
            if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
                continue;
            }
            let d = ((dx * dx + dy * dy) as f32).sqrt();
            let a = opacity * (r + 0.5 - d).clamp(0.0, 1.0);
            let px = &mut alpha[y as usize * w + x as usize];
            if a > *px {
                *px = a;
            }
        }
    }
}

/// Draws the lines over `rgba` (straight or premultiplied alike: `c * a + px * (1 - a)`). Off: untouched.
pub fn apply_line_style(rgba: &mut [[f32; 4]], buf: &EdgeBuffers<'_>, style: &LineStyle) {
    if !style.draws() {
        return;
    }
    let c = style.color;
    for (px, &a) in rgba.iter_mut().zip(detect_edges(buf, style).iter()) {
        if a <= 0.0 {
            continue;
        }
        let inv = 1.0 - a;
        px[0] = c[0] * a + px[0] * inv;
        px[1] = c[1] * a + px[1] * inv;
        px[2] = c[2] * a + px[2] * inv;
        px[3] = a + px[3] * inv;
    }
}

// --- Luna Raster's pick target (line_pick.slang): x object id, z material + 1 while lines draw, w the decal normal ---

/// line_pick.slang packDecalNormal: the unit normal octahedral, each coordinate 1..65535 (0 = none).
pub fn pack_decal_normal(n: [f32; 3]) -> u32 {
    if dot3(n, n) <= MIN_NORMAL_LEN_SQ {
        return 0;
    }
    let l1 = (n[0].abs() + n[1].abs() + n[2].abs()).max(1e-20);
    let v = [n[0] / l1, n[1] / l1, n[2] / l1];
    let (mut ex, mut ey) = (v[0], v[1]);
    if v[2] < 0.0 {
        ex = (1.0 - v[1].abs()) * if v[0] >= 0.0 { 1.0 } else { -1.0 };
        ey = (1.0 - v[0].abs()) * if v[1] >= 0.0 { 1.0 } else { -1.0 };
    }
    let q = |e: f32| ((e * 0.5 + 0.5).clamp(0.0, 1.0) * 65534.0).round() as u32 + 1;
    q(ex) | (q(ey) << 16)
}

// --- Depth for the taper: planar (view-space z), the same in the viewport, Luna finals and Cycles ---

/// Planar depth (distance along the camera's forward axis) of pixel (x, y) from its window depth `d` (0..1, Vulkan
/// clip, 1 = nothing there) through `inv_proj` (the inverse of the Vulkan-depth projection, column-major as glam
/// stores it): line_style.slang's DEPTH_WINDOW path. Background (d >= 1 or not finite): infinity.
pub fn planar_depth(
    inv_proj: &[[f32; 4]; 4],
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    d: f32,
) -> f32 {
    if !(d < 1.0) || !d.is_finite() || w == 0 || h == 0 {
        return f32::INFINITY;
    }
    let ndc = [
        (x as f32 + 0.5) / w as f32 * 2.0 - 1.0,
        (y as f32 + 0.5) / h as f32 * 2.0 - 1.0,
        d,
        1.0,
    ];
    let row = |r: usize| (0..4).map(|c| inv_proj[c][r] * ndc[c]).sum::<f32>();
    let (vz, vw) = (row(2), row(3));
    if vw.abs() < 1e-20 {
        return f32::INFINITY;
    }
    let z = -vz / vw;
    if z > 0.0 && z.is_finite() {
        z
    } else {
        f32::INFINITY
    }
}

/// Luna finals' planar depth for a whole frame from its read-back window depth (row 0 = the top, as read back).
pub fn planar_depths(
    inv_proj: &[[f32; 4]; 4],
    w: usize,
    h: usize,
    window_depth: &[f32],
) -> Vec<f32> {
    (0..w * h)
        .map(|i| match window_depth.get(i) {
            Some(&d) => planar_depth(inv_proj, i % w, i / w, w, h, d),
            None => f32::INFINITY,
        })
        .collect()
}

/// The mask comparison the three versions' tests share: every pixel set in one has a set pixel within
/// 1 px (8-neighbourhood) in the other, both ways.
#[cfg(test)]
pub fn masks_match_within_1px(a: &[bool], b: &[bool], w: usize, h: usize) -> bool {
    let near = |m: &[bool], x: usize, y: usize| {
        (y.saturating_sub(1)..=(y + 1).min(h - 1))
            .any(|yy| (x.saturating_sub(1)..=(x + 1).min(w - 1)).any(|xx| m[yy * w + xx]))
    };
    (0..h).all(|y| {
        (0..w).all(|x| (!a[y * w + x] || near(b, x, y)) && (!b[y * w + x] || near(a, x, y)))
    })
}

/// The shared scene (`line_style_scene.txt`): its buffers, the style it is drawn with and the mask it must give.
#[cfg(test)]
pub mod fixture {
    use super::LineStyle;

    pub const TEXT: &str = include_str!("line_style_scene.txt");

    pub struct Scene {
        pub width: usize,
        pub height: usize,
        pub depth: Vec<f32>,
        pub normals: Vec<[f32; 3]>,
        pub object_ids: Vec<u32>,
        pub material_ids: Vec<u32>,
        pub mask: Vec<bool>,
    }

    /// The style the fixture's mask is drawn with.
    pub fn style() -> LineStyle {
        LineStyle {
            enabled: true,
            thickness_px: 1.0,
            opacity: 1.0,
            depth_taper: 0.0,
            ..Default::default()
        }
    }

    pub fn scene() -> Scene {
        let mut cells: Vec<(char, f32, [f32; 3], u32, u32)> = Vec::new();
        let (mut scene_rows, mut mask_rows): (Vec<&str>, Vec<&str>) = (Vec::new(), Vec::new());
        let mut section = 0;
        for line in TEXT.lines().map(str::trim_end) {
            if line.is_empty() || line.starts_with('#') && section == 0 {
                continue;
            }
            match line {
                "scene" => section = 1,
                "mask" => section = 2,
                _ if section == 0 => {
                    let f: Vec<&str> = line.split_whitespace().collect();
                    assert_eq!(f.len(), 8, "cell line: {line}");
                    let num = |s: &str| {
                        if s == "inf" {
                            f32::INFINITY
                        } else {
                            s.parse::<f32>().unwrap()
                        }
                    };
                    let c = f[1].chars().next().unwrap();
                    cells.push((
                        c,
                        num(f[2]),
                        [num(f[3]), num(f[4]), num(f[5])],
                        f[6].parse().unwrap(),
                        f[7].parse().unwrap(),
                    ));
                }
                _ if section == 1 => scene_rows.push(line),
                _ => mask_rows.push(line),
            }
        }
        let (w, h) = (scene_rows[0].len(), scene_rows.len());
        assert_eq!(mask_rows.len(), h);
        let mut s = Scene {
            width: w,
            height: h,
            depth: Vec::with_capacity(w * h),
            normals: Vec::with_capacity(w * h),
            object_ids: Vec::with_capacity(w * h),
            material_ids: Vec::with_capacity(w * h),
            mask: Vec::with_capacity(w * h),
        };
        for (row, mrow) in scene_rows.iter().zip(&mask_rows) {
            assert_eq!(row.len(), w);
            assert_eq!(mrow.len(), w);
            for (c, m) in row.chars().zip(mrow.chars()) {
                let cell = cells
                    .iter()
                    .find(|k| k.0 == c)
                    .unwrap_or_else(|| panic!("no cell '{c}'"));
                s.depth.push(cell.1);
                s.normals.push(cell.2);
                s.object_ids.push(cell.3);
                s.material_ids.push(cell.4);
                s.mask.push(m == '#');
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffers(s: &fixture::Scene) -> EdgeBuffers<'_> {
        EdgeBuffers {
            width: s.width,
            height: s.height,
            depth: &s.depth,
            normals: &s.normals,
            object_ids: &s.object_ids,
            material_ids: &s.material_ids,
        }
    }

    fn only(f: impl FnOnce(&mut LineStyle)) -> LineStyle {
        let mut s = fixture::style();
        s.silhouettes = false;
        s.creases = false;
        s.material_borders = false;
        s.object_borders = false;
        f(&mut s);
        s
    }

    /// The shared scene (line_style_scene.txt) gives its mask: exactly here (this file is the reference), and the
    /// C++ and Slang copies are held to it within 1 px.
    #[test]
    fn the_shared_scene_gives_its_mask() {
        let s = fixture::scene();
        let alpha = detect_edges(&buffers(&s), &fixture::style());
        let got: Vec<bool> = alpha.iter().map(|&a| a > 0.5).collect();
        let rows: Vec<String> = (0..s.height)
            .map(|y| {
                (0..s.width)
                    .map(|x| if got[y * s.width + x] { '#' } else { '.' })
                    .collect()
            })
            .collect();
        assert_eq!(got, s.mask, "drawn:\n{}", rows.join("\n"));
        assert!(masks_match_within_1px(&got, &s.mask, s.width, s.height));
    }

    /// Each kind alone marks what it should in the shared scene.
    #[test]
    fn each_kind_finds_its_own_edges() {
        let s = fixture::scene();
        let b = buffers(&s);
        let w = s.width;
        let at = |st: &LineStyle, x: usize, y: usize| detect_edges(&b, st)[y * w + x] > 0.5;
        // E (2 m) in front of A (5 m), one object: the silhouette on E's side only
        let sil = only(|s| s.silhouettes = true);
        assert!(at(&sil, 2, 5), "E's edge pixel");
        assert!(
            !at(&sil, 5, 5),
            "A's pixel beside E stays clear of the silhouette"
        );
        // A | B at 90 degrees: a crease on both sides; A | F at 30: none
        let cr = only(|s| s.creases = true);
        assert!(at(&cr, 6, 1) && at(&cr, 7, 1), "the 90 degree crease");
        assert!(!at(&cr, 6, 7), "30 degrees is under the crease angle");
        // C inside A: a material border on both sides
        let mat = only(|s| s.material_borders = true);
        assert!(at(&mat, 3, 2) && at(&mat, 2, 2), "the material border");
        assert!(!at(&mat, 5, 5), "one material: nothing");
        // D beside B, the same depth: an object border on both sides
        let obj = only(|s| s.object_borders = true);
        assert!(at(&obj, 10, 2) && at(&obj, 11, 2), "the object border");
        assert!(!at(&obj, 5, 5), "inside one object: nothing");
    }

    /// The thickness is the line's width: 1 px stays on the edge pixel, 6 px (half-width 3) reaches 2 px further in;
    /// the depth taper narrows it far away.
    #[test]
    fn thickness_widens_the_line_and_depth_taper_narrows_it() {
        let (w, h) = (20usize, 20usize);
        let square = |z: f32| {
            let mut depth = vec![f32::INFINITY; w * h];
            let mut obj = vec![0u32; w * h];
            for y in 4..16 {
                for x in 4..16 {
                    depth[y * w + x] = z;
                    obj[y * w + x] = 1;
                }
            }
            (depth, vec![[0.0, 0.0, 1.0f32]; w * h], obj.clone(), obj)
        };
        let sil = |px: f32, taper: f32| {
            only(|s| {
                s.silhouettes = true;
                s.thickness_px = px;
                s.depth_taper = taper;
                s.taper_distance = 1.0;
            })
        };
        let (d, n, o, m) = square(1.0);
        let b = EdgeBuffers {
            width: w,
            height: h,
            depth: &d,
            normals: &n,
            object_ids: &o,
            material_ids: &m,
        };
        let at = |e: &[f32], x: usize| e[10 * w + x];
        let thick = detect_edges(&b, &sil(6.0, 0.0));
        let thin = detect_edges(&b, &sil(1.0, 0.0));
        assert!(
            at(&thick, 4) > 0.99 && at(&thick, 6) > 0.99,
            "6 px reaches 2 px in: {} {}",
            at(&thick, 4),
            at(&thick, 6)
        );
        assert!(
            at(&thin, 4) > 0.99 && at(&thin, 5) == 0.0,
            "1 px stays on the edge pixel"
        );
        let (fd, ..) = square(30.0);
        let far = EdgeBuffers {
            width: w,
            height: h,
            depth: &fd,
            normals: &n,
            object_ids: &o,
            material_ids: &m,
        };
        let wide = |e: Vec<f32>| (4..10).filter(|&x| at(&e, x) > 0.5).count();
        let (near_w, far_w) = (
            wide(detect_edges(&b, &sil(6.0, 1.0))),
            wide(detect_edges(&far, &sil(6.0, 1.0))),
        );
        assert!(
            far_w < near_w,
            "tapered with depth: {far_w} px far, {near_w} px near"
        );
        assert_eq!(sil(6.0, 0.0).reach_px(), 3);
        assert_eq!(sil(1.0, 0.0).reach_px(), 0);
    }

    #[test]
    fn off_leaves_the_picture_byte_identical() {
        let s = fixture::scene();
        let mut rgba = vec![[0.5f32, 0.25, 0.75, 1.0]; s.width * s.height];
        let before = rgba.clone();
        apply_line_style(&mut rgba, &buffers(&s), &LineStyle::default());
        assert_eq!(rgba, before);
        let mut no_kind = only(|_| {});
        apply_line_style(&mut rgba, &buffers(&s), &no_kind);
        no_kind.silhouettes = true;
        no_kind.opacity = 0.0;
        apply_line_style(&mut rgba, &buffers(&s), &no_kind);
        assert_eq!(rgba, before);
    }

    #[test]
    fn on_draws_the_line_colour_and_leaves_clear_pixels() {
        let s = fixture::scene();
        let mut rgba = vec![[0.2f32, 0.3, 0.4, 1.0]; s.width * s.height];
        let style = LineStyle {
            color: [1.0, 0.0, 0.0],
            ..fixture::style()
        };
        apply_line_style(&mut rgba, &buffers(&s), &style);
        assert_eq!(
            rgba[s.width + 1],
            [1.0, 0.0, 0.0, 1.0],
            "an edge pixel takes the line colour"
        );
        assert_eq!(rgba[0], [0.2, 0.3, 0.4, 1.0], "background stays");
    }

    #[test]
    fn settings_round_trip_and_the_taper_narrows() {
        let style = LineStyle {
            enabled: true,
            thickness_px: 2.5,
            crease_angle_deg: 75.0,
            color: [1.0, 0.0, 0.0],
            ..Default::default()
        };
        assert_eq!(LineStyle::from_kv(&style.to_kv()), style);
        assert!(style.radius_px(40.0) < style.radius_px(2.0));
        assert!(style.radius_px(1e6) >= RADIUS_FLOOR_PX);
        assert_eq!(style.radius_px(0.0), 1.25);
    }

    /// line_pick.slang packDecalNormal's format: octahedral 16:16, 0 = none.
    #[test]
    fn the_pick_w_is_the_decal_normal() {
        assert_eq!(pack_decal_normal([0.0, 0.0, 0.0]), 0);
        let z = pack_decal_normal([0.0, 0.0, 1.0]);
        assert_eq!(z & 0xFFFF, 32768);
        assert_eq!(z >> 16, 32768);
        assert_ne!(pack_decal_normal([1.0, 0.0, 0.0]), z);
        assert_ne!(pack_decal_normal([0.0, 0.0, -1.0]), 0);
    }

    /// Planar depth from window depth gives the view-space z back for every pixel, the frame edges included (the
    /// taper is the same in the middle and at the corners), and background stays background.
    #[test]
    fn planar_depth_is_the_same_across_the_frame() {
        let proj = glam::Mat4::perspective_rh(1.2, 1.6, 0.1, 100.0);
        let inv = proj.inverse().to_cols_array_2d();
        let (w, h) = (16usize, 10usize);
        for &z in &[0.5f32, 2.0, 5.0, 40.0] {
            for &(x, y) in &[(0usize, 0usize), (8, 5), (15, 9), (0, 9)] {
                // window depth depends on the planar depth only, wherever the pixel is
                let clip = proj * glam::Vec4::new(0.0, 0.0, -z, 1.0);
                let d = clip.z / clip.w;
                let got = planar_depth(&inv, x, y, w, h, d);
                assert!((got - z).abs() < z * 1e-3, "z {z} at ({x},{y}): {got}");
            }
        }
        assert!(planar_depth(&inv, 3, 3, w, h, 1.0).is_infinite());
    }

    /// Luna finals' route: the shared scene's planar depths written as window depth through a projection, then read
    /// back as planar, give the shared mask.
    #[test]
    fn the_finals_route_through_window_depth_gives_the_mask() {
        let s = fixture::scene();
        let proj = glam::Mat4::perspective_rh(1.0, s.width as f32 / s.height as f32, 0.1, 100.0);
        let inv = proj.inverse().to_cols_array_2d();
        let window: Vec<f32> = s
            .depth
            .iter()
            .map(|&z| {
                if z.is_finite() && z > 0.0 {
                    let c = proj * glam::Vec4::new(0.0, 0.0, -z, 1.0);
                    c.z / c.w
                } else {
                    1.0
                }
            })
            .collect();
        let depth = planar_depths(&inv, s.width, s.height, &window);
        let b = EdgeBuffers {
            depth: &depth,
            ..buffers(&s)
        };
        let got: Vec<bool> = detect_edges(&b, &fixture::style())
            .iter()
            .map(|&a| a > 0.5)
            .collect();
        assert!(masks_match_within_1px(&got, &s.mask, s.width, s.height));
    }

    #[test]
    fn the_1px_comparison_allows_a_shift_but_not_a_miss() {
        let (w, h) = (5, 5);
        let mut a = vec![false; 25];
        let mut b = vec![false; 25];
        a[12] = true;
        b[13] = true;
        assert!(masks_match_within_1px(&a, &b, w, h));
        b[13] = false;
        b[14] = true;
        assert!(!masks_match_within_1px(&a, &b, w, h));
    }
}
