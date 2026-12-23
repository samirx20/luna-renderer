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
//! changed (`ShadowSetup::keys`: the scene's casters, the light, its matrix).

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use std::ffi::CString;
use std::hash::{Hash, Hasher};

use crate::mem::GpuBuffer;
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

/// Bytes of an atlas of `layers` maps of `size` texels a side.
pub fn atlas_bytes(size: u32, layers: u32) -> u64 {
    size as u64 * size as u64 * layers as u64 * 4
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

/// raster_shadow.slang GpuShadowLayer (std430, 144 bytes): one map's matrices.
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
    /// x = a texel's world size at unit distance (perspective) or anywhere (orthographic), yzw unused.
    pub texel: [f32; 4],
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

/// One cascade (Valient / MJP stable fit): the slice's bounding sphere (radius rounded up to 1/16 m, so its size
/// stays put as the camera turns), the light looking along `dir` at its centre, the depth range pulled back to every
/// caster in the scene, and the world's origin snapped to a whole texel (so the texel grid stays put as the camera
/// moves).
pub fn sun_cascade(dir: Vec3, slice: &[Vec3; 8], scene: &[Vec3; 8], size: u32) -> LayerMats {
    let dir = dir.normalize();
    let centre = slice.iter().copied().sum::<Vec3>() / 8.0;
    let mut r = slice.iter().map(|c| (*c - centre).length()).fold(0.0f32, f32::max);
    r = ((r * 16.0).ceil() / 16.0).max(1.0 / 16.0);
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
    /// Bumped whenever what casts changed (geometry, instances, materials' cut-outs).
    pub casters_serial: u64,
}

/// The frame's shadow buffers and each layer's identity.
#[derive(Clone, Debug, Default)]
pub struct ShadowSetup {
    /// One a light (`lights.len()`), KIND_NONE for the unshadowed.
    pub lights: Vec<GpuShadowLight>,
    pub layers: Vec<GpuShadowLayer>,
    /// The light each layer belongs to.
    pub layer_light: Vec<u32>,
    /// What each layer shows: drawn again when it differs from the last drawing.
    pub keys: Vec<u64>,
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
pub fn build_shadows(inp: &ShadowInputs) -> ShadowSetup {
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
                    .map(|&s1| {
                        let slice = slice_corners(inp.view, inp.proj_gl, s0, s1);
                        s0 = s1;
                        sun_cascade(dir, &slice, &scene, size)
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
        let light_bytes: &[u8] = bytemuck::bytes_of(l);
        for m in &mats {
            let layer = m.gpu(size);
            let mut h = std::collections::hash_map::DefaultHasher::new();
            inp.casters_serial.hash(&mut h);
            p.light.hash(&mut h);
            size.hash(&mut h);
            light_bytes.hash(&mut h);
            bytemuck::bytes_of(&layer).hash(&mut h);
            out.keys.push(h.finish());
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

struct ShadowAtlas {
    image: vk::Image,
    memory: vk::DeviceMemory,
    /// The whole array, depth aspect (the shader's Texture2DArray).
    view: vk::ImageView,
    layer_views: Vec<vk::ImageView>,
    fbs: Vec<vk::Framebuffer>,
    size: u32,
    layers: u32,
}

impl ShadowAtlas {
    fn destroy(self, ctx: &VkContext) {
        unsafe {
            for fb in self.fbs {
                ctx.device.destroy_framebuffer(fb, None);
            }
            for v in self.layer_views {
                ctx.device.destroy_image_view(v, None);
            }
            ctx.device.destroy_image_view(self.view, None);
            ctx.device.destroy_image(self.image, None);
            ctx.device.free_memory(self.memory, None);
        }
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
    lights_buf: GpuBuffer,
    lights_cap: usize,
    layers_buf: GpuBuffer,
    /// Each layer's key as last drawn (None: never drawn in this atlas).
    drawn: Vec<Option<u64>>,
}

/// The dependencies around a map's drawing: last frame's reads before the clear, the depth writes before this
/// frame's fragment reads.
fn shadow_render_pass(ctx: &VkContext) -> Result<vk::RenderPass, String> {
    let att = [vk::AttachmentDescription::default()
        .format(SHADOW_FORMAT)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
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
            .src_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .dst_stage_mask(tests)
            .src_access_mask(vk::AccessFlags::SHADER_READ)
            .dst_access_mask(
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
        vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(tests)
            .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ),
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

fn shadow_pipeline(
    ctx: &VkContext,
    layout: vk::PipelineLayout,
    pass: vk::RenderPass,
    (vs, vs_entry): (vk::ShaderModule, &str),
    fs: vk::ShaderModule,
) -> Result<vk::Pipeline, String> {
    let (n_vs, n_fs) = (CString::new(vs_entry).unwrap(), CString::new("fsShadow").unwrap());
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(&n_vs),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(&n_fs),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default();
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    // double-sided, as Luna Path's shadow rays are; slope-scaled bias against acne
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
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
    let pipes = unsafe { ctx.device.create_graphics_pipelines(ctx.pipeline_cache, &ci, None) }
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

fn make_atlas(ctx: &VkContext, pass: vk::RenderPass, size: u32, layers: u32) -> Result<ShadowAtlas, String> {
    let dev = &ctx.device;
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(SHADOW_FORMAT)
        .extent(vk::Extent3D { width: size, height: size, depth: 1 })
        .mip_levels(1)
        .array_layers(layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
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
    let memory = match unsafe { dev.allocate_memory(&alloc, None) } {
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
        .format(SHADOW_FORMAT)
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
            .format(SHADOW_FORMAT)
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

impl ShadowGpu {
    /// Made with Luna Raster's state: `layout` is its pipeline layout (one set, 16-byte vertex push constants).
    pub fn new(ctx: &VkContext, layout: vk::PipelineLayout) -> Result<Self, String> {
        let pass = shadow_render_pass(ctx)?;
        let vs = shader_module(ctx, SPV_SHADOW_VS, "vsShadow")?;
        let fs = shader_module(ctx, SPV_SHADOW_FS, "fsShadow")?;
        let ribbon_vs = shader_module(ctx, SPV_SHADOW_RIBBON_VS, "vsShadowRibbon")?;
        let pipe = shadow_pipeline(ctx, layout, pass, (vs, "vsShadow"), fs)?;
        let ribbon_pipe = shadow_pipeline(ctx, layout, pass, (ribbon_vs, "vsShadowRibbon"), fs)?;
        // bilinear PCF where the GPU filters D32 (each tap then weighs 2x2 comparisons)
        let props =
            unsafe { ctx.instance.get_physical_device_format_properties(ctx.physical_device, SHADOW_FORMAT) };
        let linear = props.optimal_tiling_features.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR);
        let filter = if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
        let s_ci = vk::SamplerCreateInfo::default()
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
        let sampler =
            unsafe { ctx.device.create_sampler(&s_ci, None) }.map_err(|e| format!("shadow sampler: {e}"))?;
        let atlas = make_atlas(ctx, pass, 1, 1)?;
        let lights_buf = host_storage(ctx, std::mem::size_of::<GpuShadowLight>() as u64)?;
        let layers_buf = host_storage(ctx, (std::mem::size_of::<GpuShadowLayer>() * SHADOW_LAYERS_MAX) as u64)?;
        lights_buf.write_mapped(bytemuck::bytes_of(&GpuShadowLight::default()));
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
        })
    }

    pub fn atlas_view(&self) -> vk::ImageView {
        self.atlas.as_ref().map_or(vk::ImageView::null(), |a| a.view)
    }

    pub fn lights_buffer(&self) -> vk::Buffer {
        self.lights_buf.buffer
    }

    pub fn layers_buffer(&self) -> vk::Buffer {
        self.layers_buf.buffer
    }

    /// Writes this frame's lights and layers, (re)makes the atlas when it is too small or of another side, and
    /// returns the layers to draw again (their key changed, or the atlas is new). The caller has no frame in flight
    /// that reads the buffers or the atlas (render_raster_once: after wait_async), and binds the set afterwards.
    pub fn prepare(&mut self, ctx: &VkContext, setup: &ShadowSetup, size: u32) -> Result<Vec<u32>, String> {
        let need = setup.layers.len().max(1) as u32;
        let remake = self.atlas.as_ref().map_or(true, |a| a.size != size || a.layers < need);
        if remake {
            ctx.wait_in_flight()?;
            if let Some(old) = self.atlas.take() {
                old.destroy(ctx);
            }
            // grown to the next power of two, so a light more does not remake it every time
            let layers = need.next_power_of_two().min(SHADOW_LAYERS_MAX as u32).max(need);
            self.atlas = Some(make_atlas(ctx, self.pass, size, layers)?);
            self.drawn = vec![None; layers as usize];
        }
        if setup.lights.len() > self.lights_cap {
            ctx.wait_in_flight()?;
            let cap = setup.lights.len().next_power_of_two();
            let buf = host_storage(ctx, (std::mem::size_of::<GpuShadowLight>() * cap) as u64)?;
            let old = std::mem::replace(&mut self.lights_buf, buf);
            old.destroy(ctx);
            self.lights_cap = cap;
        }
        if !setup.lights.is_empty() {
            self.lights_buf.write_mapped(bytemuck::cast_slice(&setup.lights));
        }
        if !setup.layers.is_empty() {
            self.layers_buf.write_mapped(bytemuck::cast_slice(&setup.layers));
        }
        let mut redraw = Vec::new();
        for (i, key) in setup.keys.iter().enumerate() {
            if self.drawn.get(i).copied().flatten() != Some(*key) {
                redraw.push(i as u32);
                if let Some(d) = self.drawn.get_mut(i) {
                    *d = Some(*key);
                }
            }
        }
        Ok(redraw)
    }

    /// Bytes the maps take on the card.
    pub fn bytes(&self) -> u64 {
        self.atlas.as_ref().map_or(0, |a| atlas_bytes(a.size, a.layers))
    }

    /// Gives the maps back for one of a single texel (the set names an atlas always); Material makes and draws them
    /// again. The caller binds the set before the next frame.
    pub fn release(&mut self, ctx: &VkContext) -> Result<(), String> {
        if self.atlas.as_ref().is_some_and(|a| a.size <= 1) {
            return Ok(());
        }
        ctx.wait_in_flight()?;
        let small = make_atlas(ctx, self.pass, 1, 1)?;
        if let Some(old) = self.atlas.replace(small) {
            old.destroy(ctx);
        }
        self.drawn = vec![None];
        Ok(())
    }

    /// Forgets what the layers hold (a frame that was to draw them failed): the next frame draws them all again.
    pub fn invalidate(&mut self) {
        for d in &mut self.drawn {
            *d = None;
        }
    }

    /// Draws `layers` (outside any render pass, before Luna Raster's): each a depth-only pass over the
    /// meshes, then the grooms, push constants [first instance, layer, light, strand step] (vsShadow, vsShadowRibbon).
    ///
    /// # Safety
    /// `cmd` is recording; `set` is Luna Raster's set, bound to this frame's buffers and this atlas.
    pub unsafe fn record(
        &self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        layout: vk::PipelineLayout,
        set: vk::DescriptorSet,
        casters: &[Caster],
        layers: &[u32],
        layer_light: &[u32],
    ) {
        let Some(atlas) = self.atlas.as_ref() else { return };
        let dev = &ctx.device;
        let size = atlas.size;
        let area = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: size, height: size } };
        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: size as f32,
            height: size as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let clears = [vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } }];
        for &layer in layers {
            let Some(&fb) = atlas.fbs.get(layer as usize) else { continue };
            let light = layer_light.get(layer as usize).copied().unwrap_or(0);
            let begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.pass)
                .framebuffer(fb)
                .render_area(area)
                .clear_values(&clears);
            dev.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
            dev.cmd_set_viewport(cmd, 0, &viewport);
            dev.cmd_set_scissor(cmd, 0, &[area]);
            dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
            for (strands, pipe) in [(false, self.pipe), (true, self.ribbon_pipe)] {
                if !casters.iter().any(|c| c.strands == strands) {
                    continue;
                }
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
                for c in casters.iter().filter(|c| c.strands == strands) {
                    let step = if strands { strand_step(c.count) } else { 1 };
                    let vertices = if strands { c.count / step * 6 } else { c.count };
                    let p = [c.first_instance, layer, light, step];
                    dev.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::VERTEX, 0, bytemuck::bytes_of(&p));
                    dev.cmd_draw(cmd, vertices, c.instances, 0, 0);
                }
            }
            dev.cmd_end_render_pass(cmd);
        }
    }

    pub fn destroy(mut self, ctx: &VkContext) {
        if let Some(a) = self.atlas.take() {
            a.destroy(ctx);
        }
        self.lights_buf.destroy(ctx);
        self.layers_buf.destroy(ctx);
        unsafe {
            ctx.device.destroy_pipeline(self.pipe, None);
            ctx.device.destroy_pipeline(self.ribbon_pipe, None);
            for m in self.modules {
                ctx.device.destroy_shader_module(m, None);
            }
            ctx.device.destroy_sampler(self.sampler, None);
            ctx.device.destroy_render_pass(self.pass, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The comment at shadow_map_size, in bytes.
    #[test]
    fn a_full_atlas_is_64_mib_on_a_small_card_and_256_on_a_large_one() {
        assert_eq!(atlas_bytes(shadow_map_size(4 << 30), 16), 64 << 20);
        assert_eq!(atlas_bytes(shadow_map_size(8 << 30), 16), 256 << 20);
    }

    fn light(ty: u32) -> GpuLight {
        let mut l: GpuLight = Zeroable::zeroed();
        l.pos_type = [0.0, 2.0, 0.0, f32::from_bits(ty)];
        l.dir_intensity = [0.0, -1.0, 0.0, 1.0];
        l.color_area = [1.0, 1.0, 1.0, 1.0];
        l.tangent_width = [1.0, 0.0, 0.0, 0.1];
        l.bitangent_height = [0.0, 0.0, 1.0, 0.1];
        l
    }

    #[test]
    fn gpu_structs_match_the_shader() {
        assert_eq!(std::mem::size_of::<GpuShadowLight>(), 112);
        assert_eq!(std::mem::size_of::<GpuShadowLayer>(), 144);
    }

    #[test]
    fn a_big_groom_casts_a_share_of_its_segments() {
        assert_eq!([0, 1, 250_000, 250_001, 7_000_000].map(strand_step), [1, 1, 1, 2, 28]);
    }

    #[test]
    fn the_four_gig_card_takes_1024() {
        assert_eq!(shadow_map_size(4 << 30), 1024);
        assert_eq!(shadow_map_size(0), 1024);
        assert_eq!(shadow_map_size(8 << 30), 2048);
    }

    #[test]
    fn splits_climb_from_near_to_far_between_linear_and_log() {
        let s = practical_splits(0.1, 100.0, SPLIT_LAMBDA);
        assert!(s.windows(2).all(|w| w[1] > w[0]));
        assert_eq!(s[CASCADES - 1], 100.0);
        let lin = practical_splits(0.1, 100.0, 0.0);
        let log = practical_splits(0.1, 100.0, 1.0);
        for i in 0..CASCADES - 1 {
            assert!(s[i] >= log[i] - 1e-4 && s[i] <= lin[i] + 1e-4);
        }
    }

    #[test]
    fn near_far_come_back_from_the_projection() {
        let p = Mat4::perspective_rh_gl(0.8, 1.5, 0.1, 50.0);
        let (n, f) = proj_near_far(p);
        assert!((n - 0.1).abs() < 1e-4 && (f - 50.0).abs() < 0.05);
        let o = Mat4::orthographic_rh_gl(-2.0, 2.0, -1.0, 1.0, 0.5, 20.0);
        let (n, f) = proj_near_far(o);
        assert!((n - 0.5).abs() < 1e-4 && (f - 20.0).abs() < 1e-3);
    }

    #[test]
    fn a_cascade_holds_its_slice_and_its_depth_maps_into_zero_one() {
        let view = Mat4::look_at_rh(Vec3::new(4.0, 3.0, 5.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh_gl(0.9, 1.6, 0.1, 100.0);
        let slice = slice_corners(view, proj, 2.0, 8.0);
        let scene = aabb_corners([-5.0, -1.0, -5.0, 5.0, 4.0, 5.0]);
        let m = sun_cascade(Vec3::new(-0.3, -1.0, -0.2), &slice, &scene, 1024);
        for c in slice.iter() {
            let p = m.vp() * c.extend(1.0);
            assert!(p.x.abs() <= 1.0 + 2e-3 && p.y.abs() <= 1.0 + 2e-3, "{p}");
            assert!(p.z >= -1e-4 && p.z <= 1.0 + 1e-4, "{p}");
        }
        // every scene corner lies at or past the map's near plane (a caster up-light is never clipped)
        for c in scene {
            assert!((m.vp() * c.extend(1.0)).z >= -1e-4);
        }
    }

    #[test]
    fn a_cascade_texel_grid_stays_put_as_the_camera_moves() {
        let proj = Mat4::perspective_rh_gl(0.9, 1.6, 0.1, 100.0);
        let scene = aabb_corners([-5.0, -1.0, -5.0, 5.0, 4.0, 5.0]);
        let dir = Vec3::new(-0.3, -1.0, -0.2);
        let size = 1024;
        let at = |dx: f32| {
            let view = Mat4::look_at_rh(Vec3::new(4.0 + dx, 3.0, 5.0), Vec3::new(dx, 0.0, 0.0), Vec3::Y);
            let slice = slice_corners(view, proj, 2.0, 8.0);
            sun_cascade(dir, &slice, &scene, size)
        };
        let (a, b) = (at(0.0), at(0.0137));
        assert_eq!(a.scale, b.scale, "the sphere's radius moved");
        // a fixed world point lands on the same sub-texel position in both
        let p = Vec3::new(0.3, 0.0, -0.7).extend(1.0);
        let frac = |m: &LayerMats| {
            let q = m.vp() * p;
            let t = (q.truncate().truncate() * 0.5 + glam::Vec2::splat(0.5)) * size as f32;
            t - t.round()
        };
        assert!((frac(&a) - frac(&b)).abs().max_element() < 1e-2, "{} vs {}", frac(&a), frac(&b));
    }

    #[test]
    fn depth_linearizes_both_ways() {
        for &(ortho, n, f) in &[(true, -3.0, 7.0), (false, 0.05, 40.0)] {
            for &s in &[0.1f32, 1.0, 5.0] {
                let d = raw_depth(ortho, n, f, s);
                assert!((linear_depth(ortho, n, f, d) - s).abs() < 1e-3 * s.max(1.0), "{ortho} {s}");
            }
        }
        // the shader's perspective formula is glam's perspective_rh depth
        let p = Mat4::perspective_rh(1.2, 1.0, 0.05, 40.0);
        let q = p * Vec4::new(0.0, 0.0, -3.0, 1.0);
        assert!((q.z / q.w - raw_depth(false, 0.05, 40.0, 3.0)).abs() < 1e-5);
        let o = Mat4::orthographic_rh(-1.0, 1.0, -1.0, 1.0, -3.0, 7.0);
        let q = o * Vec4::new(0.0, 0.0, -2.0, 1.0);
        assert!((q.z - raw_depth(true, -3.0, 7.0, 2.0)).abs() < 1e-5);
    }

    #[test]
    fn the_cap_takes_suns_first_then_the_strongest() {
        let mut lights = vec![light(LIGHT_SPHERE), light(LIGHT_DISTANT), light(LIGHT_RECT), light(LIGHT_SPOT)];
        lights[0].dir_intensity[3] = 0.5;
        lights[2].dir_intensity[3] = 50.0;
        lights[3].bitangent_height[3] = 0.8; // ~37 degrees: one map
        let p = plan_lights(&lights, SHADOW_LAYERS_MAX);
        let order: Vec<usize> = p.iter().map(|x| x.light).collect();
        assert_eq!(order, vec![1, 2, 3, 0]);
        assert_eq!(p.iter().map(|x| x.shape.layers()).sum::<u32>(), 4 + 5 + 1 + 6);
        // a budget too small for the sphere still keeps what fits
        let q = plan_lights(&lights, 11);
        assert_eq!(q.iter().map(|x| x.light).collect::<Vec<_>>(), vec![1, 2, 3]);
        // the light's own toggle and emissive meshes take no map
        let mut off = light(LIGHT_SPHERE);
        off.extra[2] = 2.0;
        assert_eq!(light_shape(&off), None);
        assert_eq!(light_shape(&light(crate::types::LIGHT_EMISSIVE_MESH)), None);
    }

    #[test]
    fn cube_faces_name_their_layers_and_keys_follow_the_light() {
        let lights = vec![light(LIGHT_RECT)];
        let inp = ShadowInputs {
            lights: &lights,
            view: Mat4::look_at_rh(Vec3::new(3.0, 2.0, 3.0), Vec3::ZERO, Vec3::Y),
            proj_gl: Mat4::perspective_rh_gl(0.9, 1.5, 0.1, 100.0),
            scene: [-2.0, 0.0, -2.0, 2.0, 1.0, 2.0],
            size: 1024,
            casters_serial: 1,
        };
        let s = build_shadows(&inp);
        assert_eq!(s.layers.len(), 5);
        assert_eq!(s.lights[0].head[0], KIND_CUBE);
        let slots = s.lights[0].head[3];
        for face in 0..5 {
            assert_eq!((slots >> (4 * face)) & 0xF, face);
        }
        assert_eq!((slots >> 20) & 0xF, FACE_NONE);
        // the same scene again: the same keys (nothing redrawn); a moved light or new casters: new keys
        assert_eq!(build_shadows(&inp).keys, s.keys);
        let moved = {
            let mut l = lights.clone();
            l[0].pos_type[1] = 2.5;
            l
        };
        assert_ne!(build_shadows(&ShadowInputs { lights: &moved, ..inp }).keys, s.keys);
        assert_ne!(build_shadows(&ShadowInputs { casters_serial: 2, ..inp }).keys, s.keys);
    }

    #[test]
    fn a_cube_face_sees_its_major_axis() {
        let scene = aabb_corners([-5.0, -5.0, -5.0, 5.0, 5.0, 5.0]);
        let axes = [Vec3::X, Vec3::Y, Vec3::Z];
        for face in 0..6u32 {
            let m = cube_face(Vec3::ZERO, axes, face, 0.1, &scene, 1024);
            let sign = if face % 2 == 0 { 1.0 } else { -1.0 };
            let p = axes[(face / 2) as usize] * sign * 2.0 + Vec3::new(0.3, -0.2, 0.25) * 0.5;
            let q = m.vp() * p.extend(1.0);
            let ndc = q.truncate() / q.w;
            assert!(ndc.x.abs() < 1.0 && ndc.y.abs() < 1.0 && ndc.z > 0.0 && ndc.z < 1.0, "face {face}: {ndc}");
        }
    }
}
