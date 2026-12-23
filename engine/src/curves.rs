//! LUNA-NEXT rank 5: hair and fur as curves, not prism tubes.
//!
//! Hydra sends a curve prim's strands as analytic segments (`rt_set_mesh_curves`, curves.slang `GpuCurveSegment`),
//! 80 bytes each. The raster viewport draws its ribbons from them (raster.slang vsRibbon); the path tracer picks one
//! path per mesh (`choose_curve_path`):
//!   - `Lss`: hardware linear swept spheres (`VK_NV_ray_tracing_linear_swept_spheres`). Each segment is cut into
//!     linear pieces (`linear_pieces`) close enough to the cubic, and the BLAS holds one swept sphere per piece. The
//!     shaders reconstruct the hit from the same piece with `intersectLinearCurve`, the same primitive.
//!   - `Analytic`: one procedural AABB per segment (`segment_aabb`); the shaders' ray-query loops intersect the exact
//!     cubic / linear tube or ribbon (curves.slang `intersectCurveSegment`). Any ray-tracing device.
//!   - `Tubes`: 3-sided prism tubes, made from the segments (`tubes`) when the path tracer first needs them: no ray
//!     tracing hardware, `ROSTRUM_RT_CURVES=tubes`, or strands that glow (the light sampler picks triangles). They
//!     take 264 bytes a segment in RAM and again on the card, so nothing else makes them.
//!
//! The card holds them packed (strand_rows.rs), and is the only one that does once they are uploaded.

use crate::mem::GpuBuffer;
use crate::types::{pack_vertex_color, unpack_vertex_color, GpuVertex};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use std::borrow::Cow;
use std::ffi::CStr;

pub const BASIS_BEZIER: u32 = 0;
pub const BASIS_BSPLINE: u32 = 1;
pub const BASIS_CATMULL_ROM: u32 = 2;
pub const BASIS_LINEAR: u32 = 3;
pub const SHAPE_ROUND: u32 = 0;
pub const SHAPE_RIBBON: u32 = 1;

/// curves.slang `GpuCurveSegment` and hydra/scene.h `RtCurveSegment`, byte for byte (80 bytes).
/// `p[k]` = control point k in the curve prim's object space, `w` = the radius there. `basis_strand`: bits 0..1 = the
/// basis (`BASIS_*`), the rest = which of the mesh's strands it is of (those with a segment, counted from 0): what a
/// strand's custom primvars are read by. `flags`: bit 0 = shape
/// (`SHAPE_*`), bits 2..16 / 17..31 = the strand parameter (0 root .. 1 tip) at the segment's start / end as 15-bit
/// unorms (`pack_flags`). `color0` / `color1` = the strand colour at the segment's ends, `GpuVertex::color_rgba8`'s
/// encoding (`pack_vertex_color`; 0xFFFFFFFF = white).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCurveSegment {
    pub p: [[f32; 4]; 4],
    pub basis_strand: u32,
    pub flags: u32,
    pub color0: u32,
    pub color1: u32,
}
const _: () = assert!(std::mem::size_of::<GpuCurveSegment>() == 80);

impl GpuCurveSegment {
    /// `BASIS_*` (curves.slang cvSegBasis).
    pub fn basis(&self) -> u32 {
        self.basis_strand & 3
    }
}

const RANGE_MAX: f32 = 32767.0;

/// `flags` of a segment: its shape and the strand parameter at its ends.
pub fn pack_flags(shape: u32, v0: f32, v1: f32) -> u32 {
    let q = |v: f32| ((v.clamp(0.0, 1.0) * RANGE_MAX + 0.5) as u32) & 0x7FFF;
    (shape & 1) | (q(v0) << 2) | (q(v1) << 17)
}

/// The strand parameter at a segment's ends (common.slang `cvStrandRange`).
pub fn strand_range(flags: u32) -> (f32, f32) {
    (((flags >> 2) & 0x7FFF) as f32 / RANGE_MAX, ((flags >> 17) & 0x7FFF) as f32 / RANGE_MAX)
}

pub fn is_ribbon(s: &GpuCurveSegment) -> bool {
    (s.flags & 1) == SHAPE_RIBBON
}

type V4 = [f32; 4];

fn add(a: V4, b: V4) -> V4 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]]
}
fn scale(a: V4, s: f32) -> V4 {
    [a[0] * s, a[1] * s, a[2] * s, a[3] * s]
}
fn lerp4(a: V4, b: V4, t: f32) -> V4 {
    add(scale(a, 1.0 - t), scale(b, t))
}
fn dist3(a: V4, b: V4) -> f32 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The segment's Bezier control points (curves.slang `cvToBezier`).
pub fn to_bezier(s: &GpuCurveSegment) -> [V4; 4] {
    let [a, b, c, d] = s.p;
    match s.basis() {
        BASIS_BSPLINE => [
            scale(add(add(a, scale(b, 4.0)), c), 1.0 / 6.0),
            scale(add(scale(b, 4.0), scale(c, 2.0)), 1.0 / 6.0),
            scale(add(scale(b, 2.0), scale(c, 4.0)), 1.0 / 6.0),
            scale(add(add(b, scale(c, 4.0)), d), 1.0 / 6.0),
        ],
        BASIS_CATMULL_ROM => [b, add(b, scale(add(c, scale(a, -1.0)), 1.0 / 6.0)), add(c, scale(add(d, scale(b, -1.0)), -1.0 / 6.0)), c],
        BASIS_LINEAR => [a, lerp4(a, b, 1.0 / 3.0), lerp4(a, b, 2.0 / 3.0), b],
        _ => [a, b, c, d],
    }
}

/// Position (xyz) and radius (w) at curve parameter u.
pub fn eval(s: &GpuCurveSegment, u: f32) -> V4 {
    let [c0, c1, c2, c3] = to_bezier(s);
    let v = 1.0 - u;
    add(add(scale(c0, v * v * v), scale(c1, 3.0 * v * v * u)), add(scale(c2, 3.0 * v * u * u), scale(c3, u * u * u)))
}

/// Conservative object-space box of a segment: the Bezier hull grown by its largest radius (curves.slang
/// `curveSegmentBounds`), as `VkAabbPositionsKHR`. Padded by at least `1e-7` so an axis-aligned zero-radius tip
/// never produces a degenerate zero-thickness BVH box.
pub fn segment_aabb(s: &GpuCurveSegment) -> vk::AabbPositionsKHR {
    let c = to_bezier(s);
    let r = c.iter().fold(0.0f32, |m, p| m.max(p[3])).max(1e-7);
    let lo = |k: usize| c.iter().fold(f32::INFINITY, |m, p| m.min(p[k])) - r;
    let hi = |k: usize| c.iter().fold(f32::NEG_INFINITY, |m, p| m.max(p[k])) + r;
    vk::AabbPositionsKHR { min_x: lo(0), min_y: lo(1), min_z: lo(2), max_x: hi(0), max_y: hi(1), max_z: hi(2) }
}

/// At most this many linear pieces per cubic segment on the hardware path.
pub const MAX_PIECES: u32 = 16;
/// A cubic is cut until each piece's chord stays within this fraction of the strand radius of the curve.
pub const PIECE_TOLERANCE: f32 = 0.1;

/// How many linear pieces bring every chord of segment `s` within `PIECE_TOLERANCE` of its radius (checked at each
/// piece's quarter points): 1 for a linear segment, doubled up to `MAX_PIECES`.
pub fn piece_count(s: &GpuCurveSegment) -> u32 {
    if s.basis() == BASIS_LINEAR {
        return 1;
    }
    let mut n = 1u32;
    while n < MAX_PIECES {
        let mut ok = true;
        'pieces: for i in 0..n {
            let (u0, u1) = (i as f32 / n as f32, (i + 1) as f32 / n as f32);
            let (a, b) = (eval(s, u0), eval(s, u1));
            for f in [0.25f32, 0.5, 0.75] {
                let on_curve = eval(s, u0 + (u1 - u0) * f);
                let on_chord = lerp4(a, b, f);
                let tol = PIECE_TOLERANCE * on_curve[3].max(1e-6);
                if dist3(on_curve, on_chord) > tol {
                    ok = false;
                    break 'pieces;
                }
            }
        }
        if ok {
            break;
        }
        n *= 2;
    }
    n.min(MAX_PIECES)
}

fn lerp_color(c0: u32, c1: u32, t: f32) -> u32 {
    if c0 == c1 {
        return c0;
    }
    let (a, b) = (unpack_vertex_color(c0), unpack_vertex_color(c1));
    pack_vertex_color(lerp4(a, b, t))
}

/// The segment as `piece_count` linear segments (basis `LINEAR`, round), their ends on the curve, the strand
/// parameter and colours carried over: what the hardware path's BLAS and `gCvSegments` hold.
pub fn linear_pieces(s: &GpuCurveSegment) -> Vec<GpuCurveSegment> {
    let n = piece_count(s);
    let (v0, v1) = strand_range(s.flags);
    (0..n)
        .map(|i| {
            let (u0, u1) = (i as f32 / n as f32, (i + 1) as f32 / n as f32);
            let (a, b) = (eval(s, u0), eval(s, u1));
            GpuCurveSegment {
                p: [a, b, b, b],
                basis_strand: BASIS_LINEAR | (s.basis_strand & !3),
                flags: pack_flags(SHAPE_ROUND, v0 + (v1 - v0) * u0, v0 + (v1 - v0) * u1),
                color0: lerp_color(s.color0, s.color1, u0),
                color1: lerp_color(s.color0, s.color1, u1),
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CurvePath {
    Lss,
    Analytic,
    Tubes,
}

/// What the device can trace.
#[derive(Clone, Copy, Debug)]
pub struct CurveCaps {
    pub ray_tracing: bool,
    /// `VK_NV_ray_tracing_linear_swept_spheres` enabled with `linearSweptSpheres` (`VkContext::supports_lss`).
    pub lss: bool,
}

/// The hardware path is taken by default only once a render has shown that the ray-query kernels see swept spheres
/// without the SPIR-V `RayTracingLinearSweptSpheresGeometryNV` capability (they don't declare it: a device without
/// the extension would refuse them). Until then `ROSTRUM_RT_CURVES=lss` asks for it.
pub const LSS_BY_DEFAULT: bool = false;

/// `ROSTRUM_RT_CURVES`: `lss` | `analytic` | `tubes`; anything else = the default choice.
pub fn curve_path_from_env(v: Option<&str>) -> Option<CurvePath> {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("lss") | Some("hardware") => Some(CurvePath::Lss),
        Some("analytic") | Some("aabb") => Some(CurvePath::Analytic),
        Some("tubes") | Some("triangles") => Some(CurvePath::Tubes),
        _ => None,
    }
}

/// A mesh's curve path: no segments or no ray tracing = its tubes; the hardware path where the device has it (and it
/// is wanted) and no segment is a ribbon (swept spheres are round); else the analytic segments.
pub fn choose_curve_path(segs: u32, ribbon: bool, caps: CurveCaps, forced: Option<CurvePath>) -> CurvePath {
    if segs == 0 || !caps.ray_tracing {
        return CurvePath::Tubes;
    }
    let lss_ok = caps.lss && !ribbon;
    match forced {
        Some(CurvePath::Tubes) => CurvePath::Tubes,
        Some(CurvePath::Analytic) => CurvePath::Analytic,
        Some(CurvePath::Lss) if lss_ok => CurvePath::Lss,
        Some(CurvePath::Lss) => CurvePath::Analytic,
        None if lss_ok && LSS_BY_DEFAULT => CurvePath::Lss,
        None => CurvePath::Analytic,
    }
}

/// Whether a mesh of strands is traced as tubes whatever its segments are (`choose_curve_path`'s first questions).
pub fn traces_tubes(caps: CurveCaps, forced: Option<CurvePath>) -> bool {
    !caps.ray_tracing || forced == Some(CurvePath::Tubes)
}

/// The segments `gCvSegments` holds for a mesh on its path, a BLAS primitive each: its own, or their linear pieces on
/// the hardware path.
pub fn traced(segs: &[GpuCurveSegment], path: CurvePath) -> Cow<'_, [GpuCurveSegment]> {
    match path {
        CurvePath::Lss => Cow::Owned(segs.iter().flat_map(linear_pieces).collect()),
        CurvePath::Analytic | CurvePath::Tubes => Cow::Borrowed(segs),
    }
}

/// f32s of BLAS build input a traced segment takes: a `VkAabbPositionsKHR`, or two (xyz, radius) vertices; none for
/// tubes, whose BLAS is triangles.
pub fn input_floats(path: CurvePath) -> usize {
    match path {
        CurvePath::Analytic => 6,
        CurvePath::Lss => 8,
        CurvePath::Tubes => 0,
    }
}

/// The build input of `traced` segments, `input_floats` each, into `out`.
pub fn write_inputs(traced: &[GpuCurveSegment], path: CurvePath, out: &mut [f32]) {
    for (s, to) in traced.iter().zip(out.chunks_exact_mut(input_floats(path).max(1))) {
        match path {
            CurvePath::Analytic => {
                let b = segment_aabb(s);
                to.copy_from_slice(&[b.min_x, b.min_y, b.min_z, b.max_x, b.max_y, b.max_z]);
            }
            CurvePath::Lss => to.copy_from_slice(s.p[..2].as_flattened()),
            CurvePath::Tubes => {}
        }
    }
}

/// `traced`'s build input on the card, for as long as its BLAS is being built (24 bytes a segment that nothing reads
/// after that).
pub fn build_input(ctx: &crate::vk_ctx::VkContext, traced: &[GpuCurveSegment], path: CurvePath) -> Result<GpuBuffer, String> {
    let floats = input_floats(path);
    let mut left = traced;
    GpuBuffer::new_device_with(
        ctx,
        (traced.len() * floats * 4) as vk::DeviceSize,
        floats * 4,
        vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR,
        true,
        |run| {
            let out: &mut [f32] = bytemuck::cast_slice_mut(run);
            let (now, rest) = left.split_at(out.len() / floats.max(1));
            write_inputs(now, path, out);
            left = rest;
        },
    )
}

/// How many straight ribbon pieces the raster viewport draws a segment as (raster.slang vsRibbon asks the segment's
/// basis the same way): a Bezier span is three control points long, every other segment one.
pub fn ribbon_steps(segs: &[GpuCurveSegment]) -> u32 {
    if segs.first().is_some_and(|s| s.basis() == BASIS_BEZIER) { 3 } else { 1 }
}

/// What a view that draws strands small needs to know of a groom.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StrandShape {
    /// Segments a strand, when every strand has as many (0: not so, and the view draws every one).
    pub per: u32,
    /// How long the longest strand is, from segment end to segment end.
    pub length: f32,
    /// The box of all of them, their thickness with them (min, max).
    pub bounds: [f32; 6],
}

/// A coat cut between its strands into parts of `each` segments or a few more, and what `work` makes of each part (the
/// place of its first segment, its segments), in their order: side by side once there is more than one.
pub fn by_strands<T: Send>(segs: &[GpuCurveSegment], each: usize, work: impl Fn(usize, &[GpuCurveSegment]) -> T + Sync) -> Vec<T> {
    let mut parts = vec![];
    let mut from = 0;
    while from < segs.len() {
        let mut to = from.saturating_add(each.max(1)).min(segs.len());
        while to < segs.len() && segs[to].basis_strand >> 2 == segs[to - 1].basis_strand >> 2 {
            to += 1;
        }
        parts.push((from, &segs[from..to]));
        from = to;
    }
    if parts.len() < 2 {
        return parts.into_iter().map(|(at, part)| work(at, part)).collect();
    }
    let work = &work;
    std::thread::scope(|s| {
        let made: Vec<_> = parts.into_iter().map(|(at, part)| s.spawn(move || work(at, part))).collect();
        made.into_iter().map(|t| t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    })
}

/// How many of `n` segments a thread takes: fewer than this are not worth one.
pub fn segs_a_thread(n: usize) -> usize {
    n.div_ceil(crate::tex_cache::worker_threads()).max(16384)
}

pub fn strand_shape(segs: &[GpuCurveSegment]) -> StrandShape {
    strand_shape_in(segs, segs_a_thread(segs.len()))
}

/// `strand_shape`, in parts of `each` segments: the same whatever they are.
fn strand_shape_in(segs: &[GpuCurveSegment], each: usize) -> StrandShape {
    let Some(last) = segs.last() else { return StrandShape::default() };
    let strands = (last.basis_strand >> 2) as usize + 1;
    let per = segs.len() / strands;
    let whole = per * strands == segs.len();
    let parts = by_strands(segs, each, |at, part| {
        let even = whole && part.iter().enumerate().all(|(i, s)| (s.basis_strand >> 2) as usize == (at + i) / per);
        (even, extent(part))
    });
    let mut b = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
    let (mut even, mut longest) = (true, 0.0f32);
    for (e, (length, bounds)) in parts {
        even &= e;
        longest = longest.max(length);
        for k in 0..3 {
            b[k] = b[k].min(bounds[k]);
            b[3 + k] = b[3 + k].max(bounds[3 + k]);
        }
    }
    StrandShape { per: if even { per as u32 } else { 0 }, length: longest, bounds: b }
}

/// The longest strand's length, and the box of all.
fn extent(segs: &[GpuCurveSegment]) -> (f32, [f32; 6]) {
    let mut b = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
    let (mut longest, mut now, mut of) = (0.0f32, 0.0f32, u32::MAX);
    for s in segs {
        let [c0, .., c3] = to_bezier(s);
        if of != s.basis_strand >> 2 {
            (of, now) = (s.basis_strand >> 2, 0.0);
        }
        now += dist3(c0, c3);
        longest = longest.max(now);
        let a = segment_aabb(s);
        for (k, (lo, hi)) in [(a.min_x, a.max_x), (a.min_y, a.max_y), (a.min_z, a.max_z)].into_iter().enumerate() {
            b[k] = b[k].min(lo);
            b[3 + k] = b[3 + k].max(hi);
        }
    }
    (longest, b)
}

/// The strands as 3-sided prism tubes: 6 vertices a segment (k = 0..2 around it, each its start then its end, radial
/// normals, the segment's direction as tangent) and 18 indices. Triangle `6 s` is segment `s`'s first.
pub fn tubes(segs: &[GpuCurveSegment]) -> (Vec<GpuVertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity(segs.len() * 6);
    let mut idx = Vec::with_capacity(segs.len() * 18);
    for s in segs {
        let (a, b) = (eval(s, 0.0), eval(s, 1.0));
        let (v0, v1) = strand_range(s.flags);
        let dir = glam::Vec3::new(b[0] - a[0], b[1] - a[1], b[2] - a[2]).try_normalize().unwrap_or(glam::Vec3::Y);
        let up = if dir.y.abs() < 0.95 { glam::Vec3::Y } else { glam::Vec3::X };
        let x = dir.cross(up).normalize();
        let y = dir.cross(x).normalize();
        let base = verts.len() as u32;
        for k in 0..3u32 {
            let (sin, cos) = (k as f32 * std::f32::consts::TAU / 3.0).sin_cos();
            let out = x * cos + y * sin;
            for (p, v, colour) in [(a, v0, s.color0), (b, v1, s.color1)] {
                let at = glam::Vec3::new(p[0], p[1], p[2]) + out * p[3];
                let tangent = [dir.x, dir.y, dir.z, 1.0];
                verts.push(GpuVertex::new(at.to_array(), out.to_array(), tangent, [k as f32 / 3.0, v], colour));
            }
        }
        for k in 0..3u32 {
            let (a0, b0) = (base + k * 2, base + (k + 1) % 3 * 2);
            idx.extend_from_slice(&[a0, b0, b0 + 1, a0, b0 + 1, a0 + 1]);
        }
    }
    (verts, idx)
}

// ---- VK_NV_ray_tracing_linear_swept_spheres (ash 0.38 = Vulkan 1.3.281 predates it: raw structs) ----
// Verified against KhronosGroup/Vulkan-Docs xml/vk.xml: extension 430 (enum base = 1000000000 + (430 - 1) * 1000 =
// 1000429000).

pub const LSS_EXT_NAME: &CStr = c"VK_NV_ray_tracing_linear_swept_spheres"; // VK_NV_RAY_TRACING_LINEAR_SWEPT_SPHERES_EXTENSION_NAME
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_LINEAR_SWEPT_SPHERES_FEATURES_NV` (`ext 430, offset 8`).
pub const LSS_FEATURES_STYPE: vk::StructureType = vk::StructureType::from_raw(1_000_429_008);
/// `VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_LINEAR_SWEPT_SPHERES_DATA_NV` (`ext 430, offset 9`).
pub const LSS_GEOMETRY_DATA_STYPE: vk::StructureType = vk::StructureType::from_raw(1_000_429_009);
/// `VK_GEOMETRY_TYPE_LINEAR_SWEPT_SPHERES_NV` (`ext 430, offset 5`).
pub const GEOMETRY_TYPE_LSS: vk::GeometryTypeKHR = vk::GeometryTypeKHR::from_raw(1_000_429_005);
/// `VK_RAY_TRACING_LSS_INDEXING_MODE_LIST_NV` (`VkRayTracingLssIndexingModeNV` value `0`).
pub const LSS_INDEXING_MODE_LIST: i32 = 0;
/// `VK_RAY_TRACING_LSS_PRIMITIVE_END_CAPS_MODE_CHAINED_NV` (`VkRayTracingLssPrimitiveEndCapsModeNV` value `1`).
pub const LSS_END_CAPS_CHAINED: i32 = 1;

/// `VkPhysicalDeviceRayTracingLinearSweptSpheresFeaturesNV`
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct LssFeaturesNv {
    pub s_type: vk::StructureType,
    pub p_next: *mut std::ffi::c_void,
    pub spheres: vk::Bool32,
    pub linear_swept_spheres: vk::Bool32,
}

impl Default for LssFeaturesNv {
    fn default() -> Self {
        Self { s_type: LSS_FEATURES_STYPE, p_next: std::ptr::null_mut(), spheres: vk::FALSE, linear_swept_spheres: vk::FALSE }
    }
}

/// `VkAccelerationStructureGeometryLinearSweptSpheresDataNV`, chained to a `VkAccelerationStructureGeometryKHR`
/// whose `geometryType` is `GEOMETRY_TYPE_LSS`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct LssGeometryDataNv {
    pub s_type: vk::StructureType,
    pub p_next: *const std::ffi::c_void,
    pub vertex_format: vk::Format,
    pub vertex_data: vk::DeviceOrHostAddressConstKHR,
    pub vertex_stride: vk::DeviceSize,
    pub radius_format: vk::Format,
    pub radius_data: vk::DeviceOrHostAddressConstKHR,
    pub radius_stride: vk::DeviceSize,
    pub index_type: vk::IndexType,
    pub index_data: vk::DeviceOrHostAddressConstKHR,
    pub index_stride: vk::DeviceSize,
    pub indexing_mode: i32,
    pub end_caps_mode: i32,
}

/// Swept spheres over `write_inputs`' vertices at `addr`: (xyz, radius) f32 quads, two a piece, no index buffer
/// (successive pairs), both caps on every piece (no two pieces share a vertex, so none chain) - what
/// `intersectLinearCurve` intersects.
pub fn lss_geometry_data(addr: vk::DeviceAddress) -> LssGeometryDataNv {
    LssGeometryDataNv {
        s_type: LSS_GEOMETRY_DATA_STYPE,
        p_next: std::ptr::null(),
        vertex_format: vk::Format::R32G32B32_SFLOAT,
        vertex_data: vk::DeviceOrHostAddressConstKHR { device_address: addr },
        vertex_stride: 16,
        radius_format: vk::Format::R32_SFLOAT,
        radius_data: vk::DeviceOrHostAddressConstKHR { device_address: addr + 12 },
        radius_stride: 16,
        index_type: vk::IndexType::NONE_KHR,
        index_data: vk::DeviceOrHostAddressConstKHR { device_address: 0 },
        index_stride: 0,
        indexing_mode: LSS_INDEXING_MODE_LIST,
        end_caps_mode: LSS_END_CAPS_CHAINED,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(basis: u32, p: [[f32; 4]; 4]) -> GpuCurveSegment {
        GpuCurveSegment { p, basis_strand: basis, flags: pack_flags(SHAPE_ROUND, 0.0, 1.0), color0: u32::MAX, color1: u32::MAX }
    }

    fn bent() -> GpuCurveSegment {
        seg(BASIS_BEZIER, [[0.0, 0.0, 0.0, 0.01], [0.0, 0.05, 0.0, 0.01], [0.05, 0.1, 0.0, 0.01], [0.1, 0.1, 0.0, 0.01]])
    }

    const CAPS: CurveCaps = CurveCaps { ray_tracing: true, lss: true };

    #[test]
    fn a_grooms_shape_is_its_longest_strand_and_whether_all_have_as_many_segments() {
        let line = |strand: u32, from: f32, to: f32| GpuCurveSegment {
            basis_strand: BASIS_LINEAR | strand << 2,
            ..seg(BASIS_LINEAR, [[0.0, from, 0.0, 0.1], [0.0, to, 0.0, 0.1], [0.0, to, 0.0, 0.1], [0.0, to, 0.0, 0.1]])
        };
        let even = [line(0, 0.0, 1.0), line(0, 1.0, 2.0), line(1, 0.0, 1.0), line(1, 1.0, 4.0)];
        let s = strand_shape(&even);
        assert_eq!((s.per, s.length), (2, 4.0));
        assert_eq!((s.bounds[1], s.bounds[4]), (-0.1, 4.1));
        assert_eq!(strand_shape(&even[..3]).per, 0, "one strand shorter: every segment is drawn");
        assert_eq!(strand_shape(&[]), StrandShape::default());
        for each in [1, 5, 7, 100] {
            assert_eq!((strand_shape_in(&even, each), strand_shape_in(&even[..3], each)), (s, strand_shape(&even[..3])), "in parts of {each}");
        }
    }

    #[test]
    fn the_path_follows_the_device_and_the_strands() {
        let path = |caps, forced| choose_curve_path(1, false, caps, forced);
        assert_eq!(choose_curve_path(0, false, CAPS, None), CurvePath::Tubes);
        assert_eq!(path(CurveCaps { ray_tracing: false, lss: true }, None), CurvePath::Tubes);
        assert_eq!(path(CurveCaps { ray_tracing: true, lss: false }, None), CurvePath::Analytic);
        let by_default = if LSS_BY_DEFAULT { CurvePath::Lss } else { CurvePath::Analytic };
        assert_eq!(path(CAPS, None), by_default);
        assert_eq!(path(CAPS, Some(CurvePath::Lss)), CurvePath::Lss);
        assert_eq!(path(CurveCaps { ray_tracing: true, lss: false }, Some(CurvePath::Lss)), CurvePath::Analytic);
        assert_eq!(path(CAPS, Some(CurvePath::Tubes)), CurvePath::Tubes);
        // a ribbon can't be a swept sphere
        assert_eq!(choose_curve_path(2, true, CAPS, Some(CurvePath::Lss)), CurvePath::Analytic);
        assert_eq!(curve_path_from_env(Some(" LSS ")), Some(CurvePath::Lss));
        assert_eq!(curve_path_from_env(Some("tubes")), Some(CurvePath::Tubes));
        assert_eq!(curve_path_from_env(Some("x")), None);
    }

    #[test]
    fn every_basis_meets_its_bezier_form() {
        let p = [[0.0, 0.0, 0.0, 0.01], [1.0, 2.0, 0.0, 0.02], [3.0, 2.0, 1.0, 0.03], [4.0, 0.0, 1.0, 0.04]];
        // a B-spline window starts at (P0 + 4 P1 + P2) / 6, a Catmull-Rom one at P1, a linear one at P0
        let b = eval(&seg(BASIS_BSPLINE, p), 0.0);
        assert!((b[0] - (0.0 + 4.0 + 3.0) / 6.0).abs() < 1e-6);
        assert_eq!(eval(&seg(BASIS_CATMULL_ROM, p), 0.0), p[1]);
        assert_eq!(eval(&seg(BASIS_CATMULL_ROM, p), 1.0), p[2]);
        let l = eval(&seg(BASIS_LINEAR, p), 0.5);
        assert!((l[0] - 0.5).abs() < 1e-6 && (l[1] - 1.0).abs() < 1e-6 && (l[3] - 0.015).abs() < 1e-6);
    }

    #[test]
    fn the_box_holds_the_whole_tube() {
        let s = bent();
        let b = segment_aabb(&s);
        for i in 0..=64 {
            let p = eval(&s, i as f32 / 64.0);
            assert!(p[0] - p[3] >= b.min_x - 1e-6 && p[0] + p[3] <= b.max_x + 1e-6);
            assert!(p[1] - p[3] >= b.min_y - 1e-6 && p[1] + p[3] <= b.max_y + 1e-6);
            assert!(p[2] - p[3] >= b.min_z - 1e-6 && p[2] + p[3] <= b.max_z + 1e-6);
        }
    }

    #[test]
    fn pieces_follow_the_cubic_and_join_end_to_end() {
        let s = bent();
        let pieces = linear_pieces(&s);
        assert!(pieces.len() > 1 && pieces.len() <= MAX_PIECES as usize);
        assert_eq!(pieces[0].p[0], eval(&s, 0.0));
        assert_eq!(pieces.last().unwrap().p[1], eval(&s, 1.0));
        for w in pieces.windows(2) {
            assert_eq!(w[0].p[1], w[1].p[0]);
            assert_eq!(strand_range(w[0].flags).1, strand_range(w[1].flags).0);
        }
        // every chord within the tolerance of the curve between its ends (this curve needs fewer than MAX_PIECES)
        assert!(pieces.len() < MAX_PIECES as usize);
        let n = pieces.len() as f32;
        for (i, p) in pieces.iter().enumerate() {
            for f in [0.25f32, 0.5, 0.75] {
                let on_curve = eval(&s, (i as f32 + f) / n);
                let on_chord = lerp4(p.p[0], p.p[1], f);
                assert!(dist3(on_curve, on_chord) <= PIECE_TOLERANCE * on_curve[3] + 1e-6);
            }
        }
        // a straight segment stays one piece
        let straight = seg(BASIS_LINEAR, [[0.0; 4], [1.0, 0.0, 0.0, 0.01], [1.0, 0.0, 0.0, 0.01], [1.0, 0.0, 0.0, 0.01]]);
        assert_eq!(linear_pieces(&straight).len(), 1);
    }

    #[test]
    fn strand_range_and_colours_survive_the_cut() {
        let mut s = bent();
        s.flags = pack_flags(SHAPE_ROUND, 0.25, 0.5);
        s.basis_strand |= 41 << 2;
        s.color0 = pack_vertex_color([1.0, 0.0, 0.0, 1.0]);
        s.color1 = pack_vertex_color([0.0, 0.0, 1.0, 1.0]);
        let pieces = linear_pieces(&s);
        let (a, _) = strand_range(pieces[0].flags);
        let (_, b) = strand_range(pieces.last().unwrap().flags);
        assert!((a - 0.25).abs() < 1e-4 && (b - 0.5).abs() < 1e-4);
        assert!(pieces.iter().all(|p| p.basis() == BASIS_LINEAR && p.basis_strand >> 2 == 41));
        assert_eq!(pieces[0].color0, s.color0);
        assert_eq!(pieces.last().unwrap().color1, s.color1);
    }

    #[test]
    fn inputs_match_their_blas_layout() {
        let segs = [bent(), bent()];
        let inputs = |path| {
            let g = traced(&segs, path).into_owned();
            let mut b = vec![0.0f32; g.len() * input_floats(path)];
            write_inputs(&g, path, &mut b);
            (g, b)
        };
        let (g, boxes) = inputs(CurvePath::Analytic);
        assert_eq!(g.len(), 2);
        assert_eq!(boxes.len(), 12);
        assert_eq!(boxes[9], segment_aabb(&segs[1]).max_x);
        let (pieces, verts) = inputs(CurvePath::Lss);
        assert_eq!(verts.len(), pieces.len() * 8);
        assert_eq!(&verts[0..4], &pieces[0].p[0]);
        assert_eq!(&verts[4..8], &pieces[0].p[1]);
        let d = lss_geometry_data(4096);
        assert_eq!(unsafe { d.radius_data.device_address }, 4096 + 12);
        // tubes: the segments (the ribbons read them), no curve BLAS
        assert_eq!(inputs(CurvePath::Tubes).0.len(), 2);
        assert_eq!(inputs(CurvePath::Tubes).1.len(), 0);
    }

    #[test]
    fn tubes_stand_a_radius_off_the_strand() {
        let segs = [bent(), bent()];
        let (v, i) = tubes(&segs);
        assert_eq!((v.len(), i.len()), (12, 36));
        assert_eq!(i[18], 6); // the second segment's first triangle starts at its own first vertex
        let (a, b) = (eval(&segs[0], 0.0), eval(&segs[0], 1.0));
        for k in 0..3 {
            for (p, end) in [(v[k * 2].pos, a), (v[k * 2 + 1].pos, b)] {
                assert!((dist3([p[0], p[1], p[2], 0.0], end) - end[3]).abs() < 1e-6);
            }
        }
        // the three corners' middle is the strand itself
        let mid: f32 = (0..3).map(|k| v[k * 2].pos[0]).sum::<f32>() / 3.0;
        assert!((mid - a[0]).abs() < 1e-6);
        assert_eq!(ribbon_steps(&segs), 3);
    }

    #[test]
    fn raw_lss_structs_have_the_c_layout() {
        let ptr = std::mem::size_of::<usize>();
        assert_eq!(std::mem::offset_of!(LssFeaturesNv, spheres), 2 * ptr);
        assert_eq!(std::mem::offset_of!(LssFeaturesNv, linear_swept_spheres), 2 * ptr + 4);
        assert_eq!(std::mem::offset_of!(LssGeometryDataNv, vertex_format), 2 * ptr);
        assert_eq!(std::mem::offset_of!(LssGeometryDataNv, vertex_data), 2 * ptr + 8);
        assert_eq!(std::mem::offset_of!(LssGeometryDataNv, end_caps_mode), std::mem::size_of::<LssGeometryDataNv>() - 4);
    }

    #[test]
    fn zero_radius_axis_aligned_tip_keeps_non_degenerate_aabb() {
        let tip = seg(
            BASIS_CATMULL_ROM,
            [
                [0.0, 0.0, 0.0, 0.00003],
                [0.0, 0.0, 0.01, 0.000015],
                [0.0, 0.0, 0.02, 0.0],
                [0.0, 0.0, 0.03, 0.0],
            ],
        );
        let b = segment_aabb(&tip);
        assert!(b.max_x - b.min_x >= 1e-7);
        assert!(b.max_y - b.min_y >= 1e-7);
        assert!(b.max_z - b.min_z >= 0.01);
        let end = eval(&tip, 1.0);
        assert_eq!(end[3], 0.0);
    }
}
