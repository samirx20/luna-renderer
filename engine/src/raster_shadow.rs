//! Luna Raster's shadow maps (shaders/raster_shadow.slang): the standard real-time techniques, as EEVEE and the
//! engines it learned from use them, so a light's shadow in Material / the quick look stands where Luna Path's does.
//!
//! - Sun (distant): 4 cascaded shadow maps, split by the practical scheme (log / linear, lambda 0.75), each fitted to
//!   its slice of the view frustum by a bounding sphere (a size that never changes as the camera turns) and snapped
//!   to whole texels in light space, so the shadow does not shimmer as the camera moves (Valient, "Stable Rendering of
//!   Cascaded Shadow Maps", ShaderX6 / Killzone 2; MJP's "A Sampling of Shadow Techniques").
//! - Spot: one perspective map over its cone (half-angle up to 60 degrees; wider cones take the cube).
//! - Sphere / point: a cube (6 perspective faces). Rect and disk (one-sided): the 5 faces in front of the emitter.
//! - Filtering: PCF over a rotated Poisson disk; PCSS (Fernando, NVIDIA 2005) sizes the filter by a blocker search
//!   and the light's size (sun: its angle; local lights: the emitter's diameter), so a big light gives a soft
//!   shadow as Luna Path's does. Acne: normal offset + slope-scaled depth bias + a receiver-plane depth per tap.
//!
//! The cap: `SHADOW_LAYERS_MAX` layers in one D32 array; suns first, then the other lights by power, each taking
//! its layers while they fit (sun 4, spot 1, rect / disk 5, sphere / wide spot 6). Triangle and emissive-mesh
//! lights, and lights past the cap, light without a shadow map. A layer is drawn again only when what it sees
//! changed (`ShadowSetup::keys`: the light, its matrix; shadow_watch.rs: something that moved reaches into it).
//!
//! Where few things move among many still ones, the still ones of a layer are kept in a map of their own (`StillMaps`),
//! and each picture copies it and draws the movers over it. A moving camera's cascades are fitted with some room and
//! stay where they are until their slice leaves them (`HeldSun`); a resting one's are fitted exactly.

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use std::ffi::CString;
use std::hash::{Hash, Hasher};

use crate::mem::GpuBuffer;
use crate::shadow_watch::{reaches, ShadowWatch};
use crate::types::{GpuLight, LIGHT_DISK, LIGHT_DISTANT, LIGHT_RECT, LIGHT_SPHERE, LIGHT_SPOT};
use crate::vk_ctx::VkContext;

const SPV_SHADOW_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/raster_shadow_vs.spv"));
const SPV_SHADOW_RIBBON_VS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/raster_shadow_ribbon_vs.spv"));
const SPV_SHADOW_FS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/raster_shadow_fs.spv"));

/// Layers in the shadow atlas at most (one D32 2D array).
pub const SHADOW_LAYERS_MAX: usize = 16;
/// A sun's cascades.
pub const CASCADES: usize = 4;
/// The practical split's blend: 0 = linear, 1 = logarithmic (MJP / NVIDIA's "Cascaded Shadow Maps" use 0.5-0.8).
pub const SPLIT_LAMBDA: f32 = 0.75;
/// A spot cone up to this half-angle takes one perspective map; a wider one takes the cube.
pub const SPOT_SINGLE_MAX_HALF: f32 = std::f32::consts::FRAC_PI_3;
pub const SHADOW_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
/// Rasterizer depth bias while drawing a map (D32: the constant is in units of 2^-23 at the depth's exponent).
pub const DEPTH_BIAS_CONSTANT: f32 = 2.0;
/// Kept small, unclamped (the device's depthBiasClamp feature isn't asked for): a coarse sphere's rings seen edge-on
/// from the light got a bias that grows without bound, pushed back past the ground at its contact (striped acne under
/// the ball, round 28); the normal offset and the receiver-plane depth per tap (raster_shadow.slang) do the rest.
pub const DEPTH_BIAS_SLOPE: f32 = 1.0;

/// A groom's segments drawn into one map at most: a map is drawn again at every step of a light or a pose dragged, and
/// past this many a texel already holds several.
pub const SHADOW_SEGMENTS_MAX: u32 = 250_000;

/// A moving camera's cascade has this much more reach than its slice asks for; one with more than the second is fitted anew.
const CASCADE_ROOM: f32 = 1.12;
const CASCADE_LOOSE: f32 = 1.3;

/// Still things are kept apart from moving ones when they have this many triangles at least, and this many times the
/// movers' (`split_pays`).
const STILL_TRIS: u64 = 300_000;
const STILL_TIMES: u64 = 3;

/// Whether the still casters' own maps are worth a copy a picture.
pub fn split_pays(still: u64, moving: u64) -> bool {
    moving > 0 && still >= STILL_TRIS && still >= moving.saturating_mul(STILL_TIMES)
}

/// Of how many of a groom's `segments` its shadow draws one, that much wider (vsShadowRibbon).
pub fn strand_step(segments: u32) -> u32 {
    segments.div_ceil(SHADOW_SEGMENTS_MAX).max(1)
}

/// What a map draws: `count` = a mesh's triangle vertices, or a groom's segments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caster {
    pub first_instance: u32,
    pub instances: u32,
    pub count: u32,
    pub strands: bool,
    /// A mesh whose material's own program cuts holes in it: drawn by that program (vsShadowCut, fsShadowCut).
    pub cut: bool,
}

impl Caster {
    /// The triangles one map draws of it.
    pub fn triangles(&self) -> u64 {
        u64::from(if self.strands { self.count / strand_step(self.count) * 2 } else { self.count / 3 }) * u64::from(self.instances)
    }
}

/// `casters` in two: what stands still, and what lies in one of `moving` (places in gInstances, sorted).
pub fn apart(casters: &[Caster], moving: &[u32]) -> (Vec<Caster>, Vec<Caster>) {
    let (mut still, mut goes) = (Vec::with_capacity(casters.len()), Vec::new());
    for c in casters {
        let end = c.first_instance + c.instances;
        let mut at = c.first_instance;
        let from = moving.partition_point(|&m| m < at);
        for &m in moving[from..].iter().take_while(|&&m| m < end) {
            if m > at {
                still.push(Caster { first_instance: at, instances: m - at, ..*c });
            }
            goes.push(Caster { first_instance: m, instances: 1, ..*c });
            at = m + 1;
        }
        if at < end {
            still.push(Caster { first_instance: at, instances: end - at, ..*c });
        }
    }
    (still, goes)
}

/// GpuShadowLight.head.x
pub const KIND_NONE: u32 = 0;
pub const KIND_SUN: u32 = 1;
pub const KIND_SPOT: u32 = 2;
pub const KIND_CUBE: u32 = 3;
/// A cube face with no layer (behind a one-sided emitter).
pub const FACE_NONE: u32 = 0xF;

/// The map's side by the GPU's memory: the 4 GB card (the floor) takes 1024, larger cards 2048.
/// 16 layers: 64 MiB at 1024, 256 MiB at 2048 (the atlas only holds the layers the lights use).
pub fn shadow_map_size(total_vram: u64) -> u32 {
    const TIER: u64 = 4608 * 1024 * 1024; // 4.5 GiB
    if total_vram == 0 || total_vram <= TIER {
        1024
    } else {
        2048
    }
}

/// raster_shadow.slang GpuShadowLight (std430, 112 bytes), one per analytic light (gLights order).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuShadowLight {
    /// x = KIND_*, y = first layer, z = layers, w = cube face -> layer offset, 4 bits a face (+A -A +B -B +F -F;
    /// FACE_NONE = no map).
    pub head: [u32; 4],
    /// xyz = the light's position (local lights), w = its size: sun 2 tan(half-angle) (penumbra per unit of
    /// distance), local lights the emitter's diameter (m).
    pub pos_size: [f32; 4],
    /// x = map side (texels), y = 1 / side, zw unused.
    pub params: [f32; 4],
    /// Sun: the cascades' far view depths (the camera's view space, m).
    pub splits: [f32; 4],
    /// Cube: the frame the faces are cut along (+F = the emitter's normal for one-sided lights).
    pub axis_a: [f32; 4],
    pub axis_b: [f32; 4],
    pub axis_f: [f32; 4],
}

/// raster_shadow.slang GpuShadowLayer (std430, 160 bytes): one map's matrices.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuShadowLayer {
    /// World -> clip (Vulkan [0, 1] depth), rows.
    pub vp: [[f32; 4]; 4],
    /// World -> the light's view (looking down -Z), rows 0..2.
    pub view: [[f32; 4]; 3],
    /// x = 1 orthographic / 0 perspective, y = near, z = far, w = orthographic half-extent r | perspective
    /// c = 1 / tan(fov / 2).
    pub proj: [f32; 4],
    /// x = a texel's world size at unit distance (perspective) or anywhere (orthographic). A sky's map (raster_sky.rs):
    /// y = 1 once it is drawn, z = its side (texels), w = 1 / side.
    pub texel: [f32; 4],
    /// A sky's map: rgb = the light its direction stands for, w = the tangent of the direction's half-angle.
    pub sky: [f32; 4],
}

/// One map's camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerMats {
    pub view: Mat4,
    /// Vulkan [0, 1] depth (glam's *_rh).
    pub proj: Mat4,
    pub ortho: bool,
    pub near: f32,
    pub far: f32,
    /// Orthographic half-extent r, or perspective c = 1 / tan(fov / 2).
    pub scale: f32,
}

impl LayerMats {
    pub fn vp(&self) -> Mat4 {
        self.proj * self.view
    }

    pub fn gpu(&self, size: u32) -> GpuShadowLayer {
        let vp = self.vp().transpose().to_cols_array_2d();
        let v = self.view.transpose().to_cols_array_2d();
        let texel = if self.ortho {
            2.0 * self.scale / size as f32
        } else {
            2.0 / (self.scale * size as f32)
        };
        GpuShadowLayer {
            vp,
            view: [v[0], v[1], v[2]],
            proj: [if self.ortho { 1.0 } else { 0.0 }, self.near, self.far, self.scale],
            texel: [texel, 0.0, 0.0, 0.0],
            sky: [0.0; 4],
        }
    }
}

/// The shape of a light's shadow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowShape {
    Sun,
    Spot,
    /// Cube faces in use, bit k = face k (+A -A +B -B +F -F).
    Cube(u32),
}

impl ShadowShape {
    pub fn layers(self) -> u32 {
        match self {
            ShadowShape::Sun => CASCADES as u32,
            ShadowShape::Spot => 1,
            ShadowShape::Cube(mask) => mask.count_ones(),
        }
    }
}

fn light_type(l: &GpuLight) -> u32 {
    l.pos_type[3].to_bits()
}

/// The light's own shadow toggle (lights.slang: extra.z bit 2 = no shadow), as Luna Path reads it.
pub fn light_casts(l: &GpuLight) -> bool {
    ((l.extra[2] + 0.5) as u32 & 2) == 0 && l.dir_intensity[3] > 0.0
}

/// The map a light takes (None: no shadow map: no shadow asked, or a triangle / emissive-mesh light).
pub fn light_shape(l: &GpuLight) -> Option<ShadowShape> {
    if !light_casts(l) {
        return None;
    }
    match light_type(l) {
        LIGHT_DISTANT => Some(ShadowShape::Sun),
        LIGHT_SPOT => {
            let cos_outer = l.bitangent_height[3].clamp(-1.0, 1.0);
            let half = cos_outer.acos();
            if half <= SPOT_SINGLE_MAX_HALF {
                Some(ShadowShape::Spot)
            } else if cos_outer >= 0.0 {
                Some(ShadowShape::Cube(0b01_1111))
            } else {
                Some(ShadowShape::Cube(0b11_1111))
            }
        }
        LIGHT_SPHERE => Some(ShadowShape::Cube(0b11_1111)),
        // one-sided emitters: nothing behind them is lit, so no -F face
        LIGHT_RECT | LIGHT_DISK => Some(ShadowShape::Cube(0b01_1111)),
        _ => None,
    }
}

/// What a light gives off, to rank the lights the cap keeps (intensity x luminance x area unless normalized).
pub fn light_power(l: &GpuLight) -> f32 {
    let c = l.color_area;
    let luma = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
    let normalized = ((l.extra[2] + 0.5) as u32 & 1) != 0;
    let area = if normalized { 1.0 } else { c[3].max(1e-6) };
    (l.dir_intensity[3] * luma * area).max(0.0)
}

/// One light's place in the atlas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedLight {
    pub light: usize,
    pub shape: ShadowShape,
    pub first: u32,
}

/// The cap: suns first (in order), then the rest by power, each taking its layers while they fit.
pub fn plan_lights(lights: &[GpuLight], budget: usize) -> Vec<PlannedLight> {
    let mut order: Vec<(usize, ShadowShape)> =
        lights.iter().enumerate().filter_map(|(i, l)| light_shape(l).map(|s| (i, s))).collect();
    order.sort_by(|a, b| {
        let sun = |s: ShadowShape| if s == ShadowShape::Sun { 0 } else { 1 };
        sun(a.1)
            .cmp(&sun(b.1))
            .then_with(|| {
                if a.1 == ShadowShape::Sun {
                    std::cmp::Ordering::Equal
                } else {
                    light_power(&lights[b.0]).total_cmp(&light_power(&lights[a.0]))
                }
            })
            .then(a.0.cmp(&b.0))
    });
    let mut used = 0u32;
    let mut out = Vec::new();
    for (i, shape) in order {
        let n = shape.layers();
        if (used + n) as usize <= budget {
            out.push(PlannedLight { light: i, shape, first: used });
            used += n;
        }
    }
    out
}

/// The camera's near / far from its GL projection (perspective or orthographic; an infinite far gives f32::MAX).
pub fn proj_near_far(proj_gl: Mat4) -> (f32, f32) {
    let (z, w) = (proj_gl.z_axis.z, proj_gl.w_axis.z);
    let ortho = (proj_gl.w_axis.w - 1.0).abs() < 1e-4 && proj_gl.z_axis.w.abs() < 1e-4;
    if ortho {
        let n = (w + 1.0) / z;
        let f = (w - 1.0) / z;
        (n, f)
    } else {
        let n = w / (z - 1.0);
        let f = if (z + 1.0).abs() < 1e-7 { f32::MAX } else { w / (z + 1.0) };
        (n, f)
    }
}

/// The practical split scheme: the far depth of each of `CASCADES` slices of [near, far].
pub fn practical_splits(near: f32, far: f32, lambda: f32) -> [f32; CASCADES] {
    let near = near.max(1e-4);
    let far = far.max(near * 1.001);
    let mut s = [0.0; CASCADES];
    for (i, out) in s.iter_mut().enumerate() {
        let p = (i + 1) as f32 / CASCADES as f32;
        let log = near * (far / near).powf(p);
        let lin = near + (far - near) * p;
        *out = lambda * log + (1.0 - lambda) * lin;
    }
    s[CASCADES - 1] = far;
    s
}

/// The 8 world corners of the view frustum between view depths `s0` and `s1`.
pub fn slice_corners(view: Mat4, proj_gl: Mat4, s0: f32, s1: f32) -> [Vec3; 8] {
    let inv_proj = proj_gl.inverse();
    let inv_view = view.inverse();
    let mut out = [Vec3::ZERO; 8];
    let mut k = 0;
    for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        // two finite points on the corner's line (GL NDC z -1 and 0: finite for an infinite far too)
        let a4 = inv_proj * Vec4::new(x, y, -1.0, 1.0);
        let b4 = inv_proj * Vec4::new(x, y, 0.0, 1.0);
        let a = a4.truncate() / a4.w;
        let b = b4.truncate() / b4.w;
        let (sa, sb) = (-a.z, -b.z);
        let denom = if (sb - sa).abs() < 1e-12 { 1e-12 } else { sb - sa };
        for s in [s0, s1] {
            let p = a + (b - a) * ((s - sa) / denom);
            out[k] = inv_view.transform_point3(p);
            k += 1;
        }
    }
    out
}

/// The scene box's 8 corners.
pub fn aabb_corners(b: [f32; 6]) -> [Vec3; 8] {
    let mut out = [Vec3::ZERO; 8];
    for (c, o) in out.iter_mut().enumerate() {
        *o = Vec3::new(
            if c & 1 != 0 { b[3] } else { b[0] },
            if c & 2 != 0 { b[4] } else { b[1] },
            if c & 4 != 0 { b[5] } else { b[2] },
        );
    }
    out
}

fn up_for(dir: Vec3) -> Vec3 {
    if dir.y.abs() < 0.99 {
        Vec3::Y
    } else {
        Vec3::X
    }
}

/// An orthonormal (A, B) around F.
pub fn frame_around(f: Vec3) -> (Vec3, Vec3) {
    let a = up_for(f).cross(f).normalize();
    let b = f.cross(a);
    (a, b)
}

/// The sphere a cascade covers: its slice's (radius rounded up to 1/16 m, so its size stays put as the camera turns), or
/// the scene's own where that is smaller (it then stands still, whatever the camera does).
fn sphere_of(slice: &[Vec3; 8], scene: &[Vec3; 8]) -> (Vec3, f32) {
    let around = |c: &[Vec3; 8]| {
        let centre = c.iter().copied().sum::<Vec3>() / 8.0;
        let r = c.iter().map(|p| (*p - centre).length()).fold(0.0f32, f32::max);
        (centre, ((r * 16.0).ceil() / 16.0).max(1.0 / 16.0))
    };
    let (of_slice, of_scene) = (around(slice), around(scene));
    if of_scene.1 <= of_slice.1 {
        of_scene
    } else {
        of_slice
    }
}

/// One cascade (Valient / MJP stable fit) over the sphere (`centre`, `r`): the light looking along `dir` at its centre, the
/// depth range pulled back to every caster in the scene, and the world's origin snapped to a whole texel (so the texel
/// grid stays put as the camera moves).
fn cascade_at(dir: Vec3, centre: Vec3, r: f32, scene: &[Vec3; 8], size: u32) -> LayerMats {
    let dir = dir.normalize();
    let view = Mat4::look_to_rh(centre, dir, up_for(dir));
    // s = distance along dir from the centre; casters up-light of the sphere have s < -r
    let s_min = scene.iter().map(|c| (*c - centre).dot(dir)).fold(f32::MAX, f32::min);
    let near = s_min.min(-r) - 0.01;
    let far = r;
    let mut proj = Mat4::orthographic_rh(-r, r, -r, r, near, far);
    let o = (proj * view) * Vec4::new(0.0, 0.0, 0.0, 1.0);
    let half = size as f32 * 0.5;
    let (tx, ty) = (o.x * half, o.y * half);
    proj.w_axis.x += (tx.round() - tx) / half;
    proj.w_axis.y += (ty.round() - ty) / half;
    LayerMats { view, proj, ortho: true, near, far, scale: r }
}

fn local_range(pos: Vec3, radius: f32, scene: &[Vec3; 8]) -> (f32, f32) {
    let far_raw = scene.iter().map(|c| (*c - pos).length()).fold(0.0f32, f32::max) * 1.01 + 0.01;
    let near = (0.25 * radius).max(0.02).max(far_raw * 1e-5);
    (near, far_raw.max(near * 4.0))
}

/// A spot's one map: its cone, widened by a few texels of margin for the filter.
pub fn spot_layer(pos: Vec3, dir: Vec3, half_angle: f32, radius: f32, scene: &[Vec3; 8], size: u32) -> LayerMats {
    let dir = dir.normalize();
    let half = half_angle.clamp(0.01, SPOT_SINGLE_MAX_HALF);
    let fov = 2.0 * (half.tan() * (1.0 + 8.0 / size as f32)).atan();
    let (near, far) = local_range(pos, radius, scene);
    let view = Mat4::look_to_rh(pos, dir, up_for(dir));
    let proj = Mat4::perspective_rh(fov, 1.0, near, far);
    LayerMats { view, proj, ortho: false, near, far, scale: 1.0 / (fov * 0.5).tan() }
}

/// Cube face `face` (+A -A +B -B +F -F) of a local light, a little over 90 degrees (the filter's margin).
pub fn cube_face(pos: Vec3, axes: [Vec3; 3], face: u32, radius: f32, scene: &[Vec3; 8], size: u32) -> LayerMats {
    let [a, b, f] = axes;
    let (dir, up) = match face {
        0 => (a, f),
        1 => (-a, f),
        2 => (b, f),
        3 => (-b, f),
        4 => (f, b),
        _ => (-f, b),
    };
    let fov = 2.0 * (1.0 + 6.0 / size as f32).atan();
    let (near, far) = local_range(pos, radius, scene);
    let view = Mat4::look_to_rh(pos, dir, up);
    let proj = Mat4::perspective_rh(fov, 1.0, near, far);
    LayerMats { view, proj, ortho: false, near, far, scale: 1.0 / (fov * 0.5).tan() }
}

/// Raw [0, 1] map depth from distance along the light's view (raster_shadow.slang shadowRawDepth).
pub fn raw_depth(ortho: bool, near: f32, far: f32, s: f32) -> f32 {
    if ortho {
        (s - near) / (far - near)
    } else {
        far * (s - near) / (s * (far - near))
    }
}

/// Distance along the light's view from raw map depth (raster_shadow.slang shadowLinearDepth).
pub fn linear_depth(ortho: bool, near: f32, far: f32, d: f32) -> f32 {
    if ortho {
        near + d * (far - near)
    } else {
        far * near / (far - d * (far - near))
    }
}

/// A sun's cascades as last fitted, for the pictures of a moving camera that they still cover.
#[derive(Clone, Copy, Debug)]
struct HeldCascade {
    dir: Vec3,
    scene: [f32; 6],
    size: u32,
    centre: Vec3,
    mats: LayerMats,
}

#[derive(Default)]
pub struct HeldSun {
    /// (light, cascade)
    of: std::collections::HashMap<(usize, usize), HeldCascade>,
}

impl HeldSun {
    /// The cascade for the sphere (`centre`, `r`): the one there while the camera moves and it holds the sphere, else a new
    /// one, with room to move in while it does.
    #[allow(clippy::too_many_arguments)]
    fn fit(&mut self, at: (usize, usize), dir: Vec3, (centre, r): (Vec3, f32), scene: [f32; 6], size: u32, moving: bool) -> LayerMats {
        let whole = r * 1.0001;
        if let Some(h) = self.of.get(&at).filter(|h| h.dir == dir && h.scene == scene && h.size == size) {
            let off = centre - h.centre;
            let along = off.dot(dir);
            let holds = (off - dir * along).length() + r <= h.mats.scale * 1.0001 && along + r <= h.mats.far * 1.0001;
            if holds && h.mats.scale <= if moving { r * CASCADE_LOOSE } else { whole } {
                return h.mats;
            }
        }
        // (the scene's own sphere has nowhere to go)
        let corners = aabb_corners(scene);
        let scenes = corners.iter().all(|c| (*c - centre).length() <= whole);
        let reach = if moving && !scenes { r * CASCADE_ROOM } else { r };
        let mats = cascade_at(dir, centre, reach, &corners, size);
        self.of.insert(at, HeldCascade { dir, scene, size, centre, mats });
        mats
    }
}

/// What this frame's shadows need.
pub struct ShadowInputs<'a> {
    /// The analytic lights the shader loops over (gLights; the first `MAX_RASTER_LIGHTS`).
    pub lights: &'a [GpuLight],
    pub view: Mat4,
    /// The camera's unjittered GL projection (the cascades are fitted to it, so the smooth edges' jitter never
    /// moves them).
    pub proj_gl: Mat4,
    /// The scene's world box (meshes x instances).
    pub scene: [f32; 6],
    pub size: u32,
    /// The camera moves: its cascades have some room, and stay while they cover it.
    pub moving: bool,
}

/// The frame's shadow buffers and each layer's identity.
#[derive(Clone, Debug, Default)]
pub struct ShadowSetup {
    /// One a light (`lights.len()`), KIND_NONE for the unshadowed.
    pub lights: Vec<GpuShadowLight>,
    pub layers: Vec<GpuShadowLayer>,
    /// The light each layer belongs to.
    pub layer_light: Vec<u32>,
    /// What each layer shows, beside what casts into it: drawn again when it differs from the last drawing.
    pub keys: Vec<u64>,
    /// Each layer's world -> clip.
    pub vps: Vec<Mat4>,
}

fn light_size(l: &GpuLight) -> f32 {
    match light_type(l) {
        LIGHT_DISTANT => 2.0 * (l.extra[3].max(0.0) * 0.5).min(1.5).tan(),
        LIGHT_RECT => 0.5 * (l.tangent_width[3].abs() + l.bitangent_height[3].abs()),
        _ => 2.0 * l.tangent_width[3].abs(),
    }
}

fn v3(a: [f32; 4]) -> Vec3 {
    Vec3::new(a[0], a[1], a[2])
}

fn norm_or(v: Vec3, fallback: Vec3) -> Vec3 {
    let n = v.normalize_or_zero();
    if n == Vec3::ZERO {
        fallback
    } else {
        n
    }
}

/// The frame's shadow maps: which lights take which layers, every layer's matrices, and their keys.
pub fn build_shadows(inp: &ShadowInputs, held: &mut HeldSun) -> ShadowSetup {
    let size = inp.size.max(1);
    let scene = aabb_corners(inp.scene);
    let mut out = ShadowSetup {
        lights: vec![GpuShadowLight::default(); inp.lights.len()],
        ..Default::default()
    };
    let params = [size as f32, 1.0 / size as f32, 0.0, 0.0];
    for p in plan_lights(inp.lights, SHADOW_LAYERS_MAX) {
        let l = &inp.lights[p.light];
        let pos = v3(l.pos_type);
        let dir = norm_or(v3(l.dir_intensity), -Vec3::Z);
        let radius = l.tangent_width[3].abs();
        let mut sl = GpuShadowLight {
            head: [KIND_NONE, p.first, p.shape.layers(), 0xFFFF_FFFF],
            pos_size: [pos.x, pos.y, pos.z, light_size(l)],
            params,
            ..Default::default()
        };
        let mats: Vec<LayerMats> = match p.shape {
            ShadowShape::Sun => {
                sl.head[0] = KIND_SUN;
                let (near, far_cam) = proj_near_far(inp.proj_gl);
                // shadows as far as the scene reaches in front of the camera
                let deepest = scene.iter().map(|c| -(inp.view.transform_point3(*c)).z).fold(0.0f32, f32::max);
                let far = deepest.min(far_cam).max(near * 2.0);
                let splits = practical_splits(near, far, SPLIT_LAMBDA);
                sl.splits = splits;
                let mut s0 = near;
                splits
                    .iter()
                    .enumerate()
                    .map(|(k, &s1)| {
                        let slice = slice_corners(inp.view, inp.proj_gl, s0, s1);
                        s0 = s1;
                        held.fit((p.light, k), dir, sphere_of(&slice, &scene), inp.scene, size, inp.moving)
                    })
                    .collect()
            }
            ShadowShape::Spot => {
                sl.head[0] = KIND_SPOT;
                let half = l.bitangent_height[3].clamp(-1.0, 1.0).acos();
                vec![spot_layer(pos, dir, half, radius, &scene, size)]
            }
            ShadowShape::Cube(mask) => {
                sl.head[0] = KIND_CUBE;
                let axes = if light_type(l) == LIGHT_SPHERE {
                    [Vec3::X, Vec3::Y, Vec3::Z]
                } else {
                    let (a, b) = frame_around(dir);
                    [a, b, dir]
                };
                sl.axis_a = [axes[0].x, axes[0].y, axes[0].z, 0.0];
                sl.axis_b = [axes[1].x, axes[1].y, axes[1].z, 0.0];
                sl.axis_f = [axes[2].x, axes[2].y, axes[2].z, 0.0];
                let mut slots = 0u32;
                let mut k = 0u32;
                let mut faces = Vec::new();
                for face in 0..6u32 {
                    let slot = if mask & (1 << face) != 0 {
                        faces.push(cube_face(pos, axes, face, radius, &scene, size));
                        k += 1;
                        k - 1
                    } else {
                        FACE_NONE
                    };
                    slots |= slot << (4 * face);
                }
                sl.head[3] = slots;
                faces
            }
        };
        for m in &mats {
            let layer = m.gpu(size);
            // (of the light a map holds its place, in the matrix, and what its shadow is linked to: not how bright it is)
            let mut h = std::collections::hash_map::DefaultHasher::new();
            p.light.hash(&mut h);
            size.hash(&mut h);
            l.link.hash(&mut h);
            l.pos_type.map(f32::to_bits).hash(&mut h);
            bytemuck::bytes_of(&layer).hash(&mut h);
            out.keys.push(h.finish());
            out.vps.push(m.vp());
            out.layers.push(layer);
            out.layer_light.push(p.light as u32);
        }
        out.lights[p.light] = sl;
    }
    out
}

// ------------------------------------------------------------------------------------------------------------------
// GPU side
// ------------------------------------------------------------------------------------------------------------------

pub(crate) struct ShadowAtlas {
    image: vk::Image,
    memory: vk::DeviceMemory,
    /// The whole array, depth aspect (the shader's Texture2DArray).
    pub view: vk::ImageView,
    layer_views: Vec<vk::ImageView>,
    fbs: Vec<vk::Framebuffer>,
    pub size: u32,
    pub layers: u32,
    /// Bytes a texel, by its format.
    texel: u64,
}

impl ShadowAtlas {
    pub fn bytes(&self) -> u64 {
        u64::from(self.size) * u64::from(self.size) * u64::from(self.layers) * self.texel
    }

    pub fn destroy(self, ctx: &VkContext) {
        let bytes = self.bytes();
        unsafe {
            for fb in self.fbs {
                ctx.device.destroy_framebuffer(fb, None);
            }
            for v in self.layer_views {
                ctx.device.destroy_image_view(v, None);
            }
            ctx.device.destroy_image_view(self.view, None);
            ctx.device.destroy_image(self.image, None);
        }
        ctx.give_back(self.memory, bytes);
    }
}

/// The maps, their depth-only pass and pipeline (vsShadow / fsShadow on Luna Raster's layout and set), the
/// comparison sampler and the two buffers the shader reads.
pub struct ShadowGpu {
    pass: vk::RenderPass,
    pipe: vk::Pipeline,
    /// strands (vsShadowRibbon)
    ribbon_pipe: vk::Pipeline,
    modules: [vk::ShaderModule; 3],
    pub sampler: vk::Sampler,
    atlas: Option<ShadowAtlas>,
    /// One of each for each of the two frames (raster.rs `RasterState::turn`).
    lights_buf: [GpuBuffer; 2],
    lights_cap: usize,
    layers_buf: [GpuBuffer; 2],
    /// Each layer as last drawn (None: never drawn in this atlas).
    drawn: Vec<Option<DrawnLayer>>,
    /// The pass that draws over what a layer holds (a still map's copy).
    over_pass: vk::RenderPass,
    still: Option<StillMaps>,
}

#[derive(Clone, Copy, Debug)]
struct DrawnLayer {
    key: u64,
    /// Nothing reached into it since it was drawn, up to here (ShadowWatch::now).
    good: u64,
}

/// The still casters of the layers that something moves in, a map each.
struct StillMaps {
    atlas: ShadowAtlas,
    /// What each map holds: (its layer, that layer's key, ShadowWatch::stills).
    held: Vec<Option<(u32, u64, u64)>>,
}

/// A layer to draw again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerWork {
    pub layer: u32,
    /// The still map it is copied from before what moves is drawn over it, and whether that is drawn first.
    pub still: Option<(u32, bool)>,
}

/// The most still maps, by a map's side: 64 MiB of them on a small card, 96 on a large one.
fn still_maps_most(size: u32) -> usize {
    if size <= 1024 {
        SHADOW_LAYERS_MAX
    } else {
        6
    }
}

/// The dependencies around a map's drawing: last frame's reads before the clear, the depth writes before this
/// frame's fragment reads.
/// `over`: the map keeps what was just copied into it.
pub(crate) fn shadow_render_pass(ctx: &VkContext, format: vk::Format, over: bool) -> Result<vk::RenderPass, String> {
    let att = [vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(if over { vk::AttachmentLoadOp::LOAD } else { vk::AttachmentLoadOp::CLEAR })
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(if over { vk::ImageLayout::TRANSFER_DST_OPTIMAL } else { vk::ImageLayout::UNDEFINED })
        .final_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
    let depth_ref = vk::AttachmentReference {
        attachment: 0,
        layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
    };
    let sub = [vk::SubpassDescription::default()
        .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
        .depth_stencil_attachment(&depth_ref)];
    let tests = vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
    let deps = [
        vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::TRANSFER)
            .dst_stage_mask(tests)
            .src_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(tests)
            .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER | vk::PipelineStageFlags::TRANSFER)
            .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::TRANSFER_READ),
    ];
    let ci = vk::RenderPassCreateInfo::default().attachments(&att).subpasses(&sub).dependencies(&deps);
    unsafe { ctx.device.create_render_pass(&ci, None) }.map_err(|e| format!("shadow render pass: {e}"))
}

fn shader_module(ctx: &VkContext, spv: &[u8], what: &str) -> Result<vk::ShaderModule, String> {
    if spv.len() % 4 != 0 {
        return Err(format!("{what}: SPIR-V length {} not a multiple of 4", spv.len()));
    }
    let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let ci = vk::ShaderModuleCreateInfo::default().code(&words);
    unsafe { ctx.device.create_shader_module(&ci, None) }.map_err(|e| format!("create_shader_module({what}): {e}"))
}

/// `clamped`: what lies nearer the light than the map's range, or past it, is drawn at its edge (needs `depthClamp`).
pub(crate) fn shadow_pipeline(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    pass: vk::RenderPass,
    (vs, vs_entry): (vk::ShaderModule, &str),
    (fs, fs_entry): (vk::ShaderModule, &str),
    clamped: bool,
) -> Result<vk::Pipeline, String> {
    let (n_vs, n_fs) = (CString::new(vs_entry).unwrap(), CString::new(fs_entry).unwrap());
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(&n_vs),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(&n_fs),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    // double-sided, as Luna Path's shadow rays are; slope-scaled bias against acne
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .depth_clamp_enable(clamped)
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .depth_bias_enable(true)
        .depth_bias_constant_factor(DEPTH_BIAS_CONSTANT)
        .depth_bias_slope_factor(DEPTH_BIAS_SLOPE)
        .depth_bias_clamp(0.0)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL);
    let cb = vk::PipelineColorBlendStateCreateInfo::default();
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(layout)
        .render_pass(pass)
        .subpass(0)];
    let pipes = unsafe { device.create_graphics_pipelines(cache, &ci, None) }
        .map_err(|(_, e)| format!("shadow create_graphics_pipelines: {e}"))?;
    Ok(pipes[0])
}

fn host_storage(ctx: &VkContext, bytes: u64) -> Result<GpuBuffer, String> {
    GpuBuffer::new(
        ctx,
        bytes.max(16),
        vk::BufferUsageFlags::STORAGE_BUFFER,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        false,
    )
}

pub(crate) fn make_atlas(
    ctx: &VkContext,
    pass: vk::RenderPass,
    format: vk::Format,
    size: u32,
    layers: u32,
) -> Result<ShadowAtlas, String> {
    let dev = &ctx.device;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width: size, height: size, depth: 1 })
        .mip_levels(1)
        .array_layers(layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
                | vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let image = unsafe { dev.create_image(&ci, None) }.map_err(|e| format!("shadow atlas create_image: {e}"))?;
    let req = unsafe { dev.get_image_memory_requirements(image) };
    let mem_type = match ctx.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
        Ok(t) => t,
        Err(e) => {
            unsafe { dev.destroy_image(image, None) };
            return Err(e);
        }
    };
    let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(mem_type);
    let memory = match ctx.allocate(&alloc) {
        Ok(m) => m,
        Err(e) => {
            unsafe { dev.destroy_image(image, None) };
            return Err(format!("shadow atlas allocate_memory: {e}"));
        }
    };
    let mut atlas = ShadowAtlas {
        image,
        memory,
        view: vk::ImageView::null(),
        layer_views: Vec::new(),
        fbs: Vec::new(),
        size,
        layers,
        texel: if format == vk::Format::D16_UNORM { 2 } else { 4 },
    };
    if let Err(e) = unsafe { dev.bind_image_memory(image, memory, 0) } {
        atlas.destroy(ctx);
        return Err(format!("shadow atlas bind_image_memory: {e}"));
    }
    let range = |base: u32, count: u32| vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::DEPTH,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: base,
        layer_count: count,
    };
    let view_ci = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
        .format(format)
        .subresource_range(range(0, layers));
    match unsafe { dev.create_image_view(&view_ci, None) } {
        Ok(v) => atlas.view = v,
        Err(e) => {
            atlas.destroy(ctx);
            return Err(format!("shadow atlas view: {e}"));
        }
    }
    for i in 0..layers {
        let lv_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(range(i, 1));
        let lv = match unsafe { dev.create_image_view(&lv_ci, None) } {
            Ok(v) => v,
            Err(e) => {
                atlas.destroy(ctx);
                return Err(format!("shadow layer view: {e}"));
            }
        };
        atlas.layer_views.push(lv);
        let views = [lv];
        let fb_ci = vk::FramebufferCreateInfo::default()
            .render_pass(pass)
            .attachments(&views)
            .width(size)
            .height(size)
            .layers(1);
        match unsafe { dev.create_framebuffer(&fb_ci, None) } {
            Ok(fb) => atlas.fbs.push(fb),
            Err(e) => {
                atlas.destroy(ctx);
                return Err(format!("shadow layer framebuffer: {e}"));
            }
        }
    }
    // every layer readable from the start (a layer no light uses is still in the array the shader names)
    let r = ctx.submit_one_shot(|cmd| unsafe {
        let b = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .src_access_mask(vk::AccessFlags2::NONE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .image(image)
            .subresource_range(range(0, layers))];
        dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b));
    });
    if let Err(e) = r {
        atlas.destroy(ctx);
        return Err(e);
    }
    Ok(atlas)
}

/// Whether the GPU filters `format`: a comparison tap then weighs 2x2 of them (bilinear PCF).
pub(crate) fn linear_filter(ctx: &VkContext, format: vk::Format) -> bool {
    let props = unsafe { ctx.instance.get_physical_device_format_properties(ctx.physical_device, format) };
    props.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR)
}

/// The comparison sampler a map is read through.
pub(crate) fn map_sampler(ctx: &VkContext, linear: bool) -> Result<vk::Sampler, String> {
    let filter = if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let ci = vk::SamplerCreateInfo::default()
        .mag_filter(filter)
        .min_filter(filter)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .compare_enable(true)
        .compare_op(vk::CompareOp::LESS_OR_EQUAL)
        .min_lod(0.0)
        .max_lod(0.0);
    unsafe { ctx.device.create_sampler(&ci, None) }.map_err(|e| format!("shadow sampler: {e}"))
}

/// One map to draw: its layer in the image, in gShadowLayers, and its light (gLights; raster_sky.rs SKY_LIGHT = the sky).
pub(crate) struct LayerDraw {
    pub map: u32,
    pub layer: u32,
    pub light: u32,
}

/// Draws maps (outside any render pass): each a depth-only pass over the meshes, then the grooms, push constants [first
/// instance, layer, light, strand step] (vsShadow, vsShadowRibbon, vsShadowCut). `pipes`: the meshes', the grooms', the meshes' whose material cuts
/// them (Caster.cut; null when no caster is).
///
/// # Safety
/// `cmd` is recording; `set` is Luna Raster's set, bound to this frame's buffers and the atlas.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn draw_layers(
    ctx: &VkContext,
    cmd: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
    pass: vk::RenderPass,
    pipes: [vk::Pipeline; 3],
    atlas: &ShadowAtlas,
    casters: &[Caster],
    draws: &[LayerDraw],
) {
    let dev = &ctx.device;
    let size = atlas.size;
    let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: size, height: size } };
    let viewport =
        [vk::Viewport { x: 0.0, y: 0.0, width: size as f32, height: size as f32, min_depth: 0.0, max_depth: 1.0 }];
    let clears = [vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } }];
    for d in draws {
        let Some(&fb) = atlas.fbs.get(d.map as usize) else { continue };
        let begin =
            vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(fb).render_area(area).clear_values(&clears);
        dev.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
        dev.cmd_set_viewport(cmd, 0, &viewport);
        dev.cmd_set_scissor(cmd, 0, &[area]);
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
        for (strands, cut, pipe) in [(false, false, pipes[0]), (false, true, pipes[2]), (true, false, pipes[1])] {
            let of = |c: &&Caster| c.strands == strands && c.cut == cut;
            if !casters.iter().any(|c| of(&c)) {
                continue;
            }
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            for c in casters.iter().filter(of) {
                let step = if strands { strand_step(c.count) } else { 1 };
                let vertices = if strands { c.count / step * 6 } else { c.count };
                let p = [c.first_instance, d.layer, d.light, step];
                dev.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::VERTEX, 0, bytemuck::bytes_of(&p));
                dev.cmd_draw(cmd, vertices, c.instances, 0, 0);
            }
        }
        dev.cmd_end_render_pass(cmd);
    }
}

/// Still maps into the layers they stand for ((layer, map, _) each), which are left for `over_pass`.
unsafe fn copy_maps(ctx: &VkContext, cmd: vk::CommandBuffer, from: &ShadowAtlas, to: &ShadowAtlas, parts: &[(u32, u32, bool)]) {
    use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
    let turn = |image: vk::Image, layer: u32, was: (S, A, L), is: (S, A, L)| {
        vk::ImageMemoryBarrier2::default()
            .src_stage_mask(was.0)
            .src_access_mask(was.1)
            .old_layout(was.2)
            .dst_stage_mask(is.0)
            .dst_access_mask(is.1)
            .new_layout(is.2)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: layer,
                layer_count: 1,
            })
    };
    let tests = S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS;
    let written = (tests | S::TRANSFER | S::FRAGMENT_SHADER, A::DEPTH_STENCIL_ATTACHMENT_WRITE, L::SHADER_READ_ONLY_OPTIMAL);
    let read = (S::TRANSFER, A::TRANSFER_READ, L::TRANSFER_SRC_OPTIMAL);
    let gone = (S::FRAGMENT_SHADER | tests, A::DEPTH_STENCIL_ATTACHMENT_WRITE, L::UNDEFINED);
    let filled = (S::TRANSFER, A::TRANSFER_WRITE, L::TRANSFER_DST_OPTIMAL);
    let before: Vec<_> = parts
        .iter()
        .flat_map(|&(layer, map, _)| [turn(from.image, map, written, read), turn(to.image, layer, gone, filled)])
        .collect();
    ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&before));
    let one = |layer: u32| vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::DEPTH,
        mip_level: 0,
        base_array_layer: layer,
        layer_count: 1,
    };
    let regions: Vec<vk::ImageCopy> = parts
        .iter()
        .map(|&(layer, map, _)| vk::ImageCopy {
            src_subresource: one(map),
            dst_subresource: one(layer),
            extent: vk::Extent3D { width: to.size, height: to.size, depth: 1 },
            ..Default::default()
        })
        .collect();
    ctx.device.cmd_copy_image(cmd, from.image, L::TRANSFER_SRC_OPTIMAL, to.image, L::TRANSFER_DST_OPTIMAL, &regions);
    let after: Vec<_> = parts
        .iter()
        .map(|&(_, map, _)| {
            turn(from.image, map, read, (S::FRAGMENT_SHADER | S::TRANSFER, A::SHADER_READ | A::TRANSFER_READ, L::SHADER_READ_ONLY_OPTIMAL))
        })
        .collect();
    ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&after));
}

impl ShadowGpu {
    /// Made with Luna Raster's state: `layout` is its pipeline layout (one set, 16-byte vertex push constants).
    pub fn new(ctx: &VkContext, layout: vk::PipelineLayout) -> Result<Self, String> {
        let pass = shadow_render_pass(ctx, SHADOW_FORMAT, false)?;
        let over_pass = shadow_render_pass(ctx, SHADOW_FORMAT, true)?;
        let vs = shader_module(ctx, SPV_SHADOW_VS, "vsShadow")?;
        let fs = shader_module(ctx, SPV_SHADOW_FS, "fsShadow")?;
        let ribbon_vs = shader_module(ctx, SPV_SHADOW_RIBBON_VS, "vsShadowRibbon")?;
        let pipe = shadow_pipeline(&ctx.device, ctx.pipeline_cache, layout, pass, (vs, "vsShadow"), (fs, "fsShadow"), false)?;
        let ribbon_pipe = shadow_pipeline(&ctx.device, ctx.pipeline_cache, layout, pass, (ribbon_vs, "vsShadowRibbon"), (fs, "fsShadow"), false)?;
        let sampler = map_sampler(ctx, linear_filter(ctx, SHADOW_FORMAT))?;
        let atlas = make_atlas(ctx, pass, SHADOW_FORMAT, 1, 1)?;
        let one_light = || host_storage(ctx, std::mem::size_of::<GpuShadowLight>() as u64);
        let lights_buf = [one_light()?, one_light()?];
        // (the sky's maps have theirs after the lights')
        let layers = SHADOW_LAYERS_MAX + crate::raster_sky::SKY_LAYERS_MAX;
        let all_layers = || host_storage(ctx, (std::mem::size_of::<GpuShadowLayer>() * layers) as u64);
        let layers_buf = [all_layers()?, all_layers()?];
        lights_buf.iter().for_each(|b| b.write_mapped(bytemuck::bytes_of(&GpuShadowLight::default())));
        Ok(Self {
            pass,
            pipe,
            ribbon_pipe,
            modules: [vs, ribbon_vs, fs],
            sampler,
            atlas: Some(atlas),
            lights_buf,
            lights_cap: 1,
            layers_buf,
            drawn: vec![None],
            over_pass,
            still: None,
        })
    }

    /// The pass its maps are drawn in.
    pub fn pass(&self) -> vk::RenderPass {
        self.pass
    }

    pub fn atlas_view(&self) -> vk::ImageView {
        self.atlas.as_ref().map_or(vk::ImageView::null(), |a| a.view)
    }

    pub fn lights_buffer(&self, turn: usize) -> vk::Buffer {
        self.lights_buf[turn].buffer
    }

    pub fn layers_buffer(&self, turn: usize) -> &GpuBuffer {
        &self.layers_buf[turn]
    }

    /// vsShadow, vsShadowRibbon, fsShadow.
    pub fn shaders(&self) -> (vk::ShaderModule, vk::ShaderModule, vk::ShaderModule) {
        let [vs, ribbon_vs, fs] = self.modules;
        (vs, ribbon_vs, fs)
    }

    /// Writes this frame's lights and layers into `turn`'s buffers, (re)makes the atlas when it is too small or of another
    /// side, and returns the layers to draw again: their key changed, something that moved reaches into them, or the atlas is
    /// new. `split`: what stands still is kept by where only what moves is new. The caller binds the set afterwards.
    pub fn prepare(
        &mut self,
        ctx: &VkContext,
        setup: &ShadowSetup,
        size: u32,
        turn: usize,
        watch: &ShadowWatch,
        split: bool,
    ) -> Result<Vec<LayerWork>, String> {
        let need = setup.layers.len().max(1) as u32;
        let remake = self.atlas.as_ref().map_or(true, |a| a.size != size || a.layers < need);
        if remake {
            ctx.wait_in_flight()?;
            if let Some(old) = self.atlas.take() {
                old.destroy(ctx);
            }
            // grown to the next power of two, so a light more does not remake it every time
            let layers = need.next_power_of_two().min(SHADOW_LAYERS_MAX as u32).max(need);
            self.drop_still(ctx);
            self.atlas = Some(make_atlas(ctx, self.pass, SHADOW_FORMAT, size, layers)?);
            self.drawn = vec![None; layers as usize];
        }
        if setup.lights.len() > self.lights_cap {
            ctx.wait_in_flight()?;
            let cap = setup.lights.len().next_power_of_two();
            for b in &mut self.lights_buf {
                let new = host_storage(ctx, (std::mem::size_of::<GpuShadowLight>() * cap) as u64)?;
                std::mem::replace(b, new).destroy(ctx);
            }
            self.lights_cap = cap;
        }
        if !setup.lights.is_empty() {
            self.lights_buf[turn].write_mapped(bytemuck::cast_slice(&setup.lights));
        }
        if !setup.layers.is_empty() {
            self.layers_buf[turn].write_mapped(bytemuck::cast_slice(&setup.layers));
        }
        let now = watch.now();
        let mut redraw = Vec::new();
        for (i, (key, vp)) in setup.keys.iter().zip(&setup.vps).enumerate() {
            let Some(d) = self.drawn.get_mut(i) else { continue };
            let same = d.filter(|d| d.key == *key);
            if !same.is_some_and(|d| !watch.moved_since(d.good, |b| reaches(b, vp, true))) {
                // (a camera's or a light's move: the still ones are another picture too, and may be the next time)
                redraw.push((i as u32, *key, same.is_some()));
            }
            *d = Some(DrawnLayer { key: *key, good: now });
        }
        let kept = if split && redraw.iter().any(|r| r.2) { self.still_ready(ctx, size)? } else { false };
        Ok(redraw
            .into_iter()
            .map(|(layer, key, same)| LayerWork {
                layer,
                still: if kept && same { self.still_map(layer, key, watch.stills) } else { None },
            })
            .collect())
    }

    /// The still maps' room is there. False: the card has none to spare, and every layer is drawn whole.
    fn still_ready(&mut self, ctx: &VkContext, size: u32) -> Result<bool, String> {
        if self.still.as_ref().is_some_and(|s| s.atlas.size == size) {
            return Ok(true);
        }
        self.all_still(ctx)?;
        let maps = still_maps_most(size).min(self.atlas.as_ref().map_or(0, |a| a.layers as usize));
        let bytes = maps as u64 * u64::from(size) * u64::from(size) * 4;
        if maps == 0 || ctx.vram_free_headroom() < ctx.vram_safety_reserve().saturating_add(bytes) {
            return Ok(false);
        }
        let atlas = make_atlas(ctx, self.pass, SHADOW_FORMAT, size, maps as u32)?;
        self.still = Some(StillMaps { atlas, held: vec![None; maps] });
        Ok(true)
    }

    /// The still map of `layer` and whether it is to be drawn first; None: they are all taken.
    fn still_map(&mut self, layer: u32, key: u64, stills: u64) -> Option<(u32, bool)> {
        let held = &mut self.still.as_mut()?.held;
        let at = held
            .iter()
            .position(|h| h.is_some_and(|h| h.0 == layer))
            .or_else(|| held.iter().position(|h| !h.is_some_and(|h| h.2 == stills)))?;
        let want = Some((layer, key, stills));
        let fill = held[at] != want;
        held[at] = want;
        Some((at as u32, fill))
    }

    /// The still maps go; no frame in flight.
    fn drop_still(&mut self, ctx: &VkContext) {
        if let Some(s) = self.still.take() {
            s.atlas.destroy(ctx);
        }
    }

    /// Nothing moves any more: the still maps are given back.
    pub fn all_still(&mut self, ctx: &VkContext) -> Result<(), String> {
        if self.still.is_some() {
            ctx.wait_in_flight()?;
            self.drop_still(ctx);
        }
        Ok(())
    }

    /// Bytes the maps take on the card.
    pub fn bytes(&self) -> u64 {
        self.atlas.as_ref().map_or(0, |a| a.bytes()) + self.still.as_ref().map_or(0, |s| s.atlas.bytes())
    }

    /// Gives the maps back for one of a single texel (the set names an atlas always); Material makes and draws them
    /// again. The caller binds the set before the next frame.
    pub fn release(&mut self, ctx: &VkContext) -> Result<(), String> {
        if self.atlas.as_ref().is_some_and(|a| a.size <= 1) {
            return Ok(());
        }
        ctx.wait_in_flight()?;
        let small = make_atlas(ctx, self.pass, SHADOW_FORMAT, 1, 1)?;
        if let Some(old) = self.atlas.replace(small) {
            old.destroy(ctx);
        }
        self.drop_still(ctx);
        self.drawn = vec![None];
        Ok(())
    }

    /// Forgets what the layers hold (a frame that was to draw them failed): the next frame draws them all again.
    pub fn invalidate(&mut self) {
        if let Some(s) = self.still.as_mut() {
            s.held.iter_mut().for_each(|h| *h = None);
        }
        for d in &mut self.drawn {
            *d = None;
        }
    }

    /// Draws `layers` (outside any render pass, before Luna Raster's): whole, or the still map it is copied from (drawn first
    /// where that says so) with what moves (`moving`, places in gInstances) over it. `cut_pipe`: RasterPipe::ShadowCut.
    ///
    /// # Safety
    /// `cmd` is recording; `set` is Luna Raster's set, bound to this frame's buffers and this atlas.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn record(
        &self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        set: vk::DescriptorSet,
        casters: &[Caster],
        layers: &[LayerWork],
        layer_light: &[u32],
        moving: &[u32],
        cut_pipe: vk::Pipeline,
    ) {
        let Some(atlas) = self.atlas.as_ref() else { return };
        let pipes = [self.pipe, self.ribbon_pipe, cut_pipe];
        let to = |layer: u32, map: u32| LayerDraw { map, layer, light: layer_light.get(layer as usize).copied().unwrap_or(0) };
        let whole: Vec<LayerDraw> = layers.iter().filter(|w| w.still.is_none()).map(|w| to(w.layer, w.layer)).collect();
        draw_layers(ctx, cmd, layout, set, self.pass, pipes, atlas, casters, &whole);
        let parts: Vec<(u32, u32, bool)> = layers.iter().filter_map(|w| w.still.map(|(map, fill)| (w.layer, map, fill))).collect();
        let Some(still) = self.still.as_ref().filter(|_| !parts.is_empty()) else { return };
        let (stand, go) = apart(casters, moving);
        let fill: Vec<LayerDraw> = parts.iter().filter(|p| p.2).map(|p| to(p.0, p.1)).collect();
        draw_layers(ctx, cmd, layout, set, self.pass, pipes, &still.atlas, &stand, &fill);
        copy_maps(ctx, cmd, &still.atlas, atlas, &parts);
        let over: Vec<LayerDraw> = parts.iter().map(|p| to(p.0, p.0)).collect();
        draw_layers(ctx, cmd, layout, set, self.over_pass, pipes, atlas, &go, &over);
    }

    pub fn destroy(mut self, ctx: &VkContext) {
        if let Some(a) = self.atlas.take() {
            a.destroy(ctx);
        }
        self.drop_still(ctx);
        self.lights_buf.into_iter().chain(self.layers_buf).for_each(|b| b.destroy(ctx));
        unsafe {
            ctx.device.destroy_pipeline(self.pipe, None);
            ctx.device.destroy_pipeline(self.ribbon_pipe, None);
            for m in self.modules {
                ctx.device.destroy_shader_module(m, None);
            }
            ctx.device.destroy_sampler(self.sampler, None);
            ctx.device.destroy_render_pass(self.over_pass, None);
            ctx.device.destroy_render_pass(self.pass, None);
        }
    }
}
