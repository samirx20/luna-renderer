//! LUNA-NEXT rank 5: hair and fur as curves, not prism tubes.
//!
//! Hydra sends a curve prim's strands twice: as 3-sided prism tubes (the raster viewport's ribbons, and the last
//! fallback) and as analytic segments (`rt_set_mesh_curves`, curves.slang `GpuCurveSegment`). The path tracer picks
//! one path per mesh (`choose_curve_path`):
//!   - `Lss`: hardware linear swept spheres (`VK_NV_ray_tracing_linear_swept_spheres`). Each segment is cut into
//!     linear pieces (`linear_pieces`) close enough to the cubic, and the BLAS holds one swept sphere per piece. The
//!     shaders reconstruct the hit from the same piece with `intersectLinearCurve`, the same primitive.
//!   - `Analytic`: one procedural AABB per segment (`segment_aabb`); the shaders' ray-query loops intersect the exact
//!     cubic / linear tube or ribbon (curves.slang `intersectCurveSegment`). Any ray-tracing device.
//!   - `Tubes`: the prism tubes, as before (no ray tracing, no segments, or `ROSTRUM_RT_CURVES=tubes`).

use crate::types::{pack_vertex_color, unpack_vertex_color};
use ash::vk;
use bytemuck::{Pod, Zeroable};
use std::ffi::CStr;

pub const BASIS_BEZIER: u32 = 0;
pub const BASIS_BSPLINE: u32 = 1;
pub const BASIS_CATMULL_ROM: u32 = 2;
pub const BASIS_LINEAR: u32 = 3;
pub const SHAPE_ROUND: u32 = 0;
pub const SHAPE_RIBBON: u32 = 1;

/// curves.slang `GpuCurveSegment` and hydra/scene.h `RtCurveSegment`, byte for byte (80 bytes).
/// `p[k]` = control point k in the curve prim's object space, `w` = the radius there. `flags`: bit 0 = shape
/// (`SHAPE_*`), bits 2..16 / 17..31 = the strand parameter (0 root .. 1 tip) at the segment's start / end as 15-bit
/// unorms (`pack_flags`). `color0` / `color1` = the strand colour at the segment's ends, `GpuVertex::color_rgba8`'s
/// encoding (`pack_vertex_color`; 0xFFFFFFFF = white).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct GpuCurveSegment {
    pub p: [[f32; 4]; 4],
    pub basis: u32,
    pub flags: u32,
    pub color0: u32,
    pub color1: u32,
}
const _: () = assert!(std::mem::size_of::<GpuCurveSegment>() == 80);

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
    match s.basis {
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
    if s.basis == BASIS_LINEAR {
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
                basis: BASIS_LINEAR,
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
pub fn choose_curve_path(segs: &[GpuCurveSegment], caps: CurveCaps, forced: Option<CurvePath>) -> CurvePath {
    if segs.is_empty() || !caps.ray_tracing {
        return CurvePath::Tubes;
    }
    let lss_ok = caps.lss && !segs.iter().any(is_ribbon);
    match forced {
        Some(CurvePath::Tubes) => CurvePath::Tubes,
        Some(CurvePath::Analytic) => CurvePath::Analytic,
        Some(CurvePath::Lss) if lss_ok => CurvePath::Lss,
        Some(CurvePath::Lss) => CurvePath::Analytic,
        None if lss_ok && LSS_BY_DEFAULT => CurvePath::Lss,
        None => CurvePath::Analytic,
    }
}

/// What a mesh puts in the arenas for its path: the segments `gCvSegments` holds for it (the pieces on the hardware
/// path) and its BLAS build input as f32s (`VkAabbPositionsKHR` per segment, or two (xyz, radius) vertices per piece).
pub fn build_inputs(segs: &[GpuCurveSegment], path: CurvePath) -> (Vec<GpuCurveSegment>, Vec<f32>) {
    match path {
        CurvePath::Tubes => (Vec::new(), Vec::new()),
        CurvePath::Analytic => {
            let mut boxes = Vec::with_capacity(segs.len() * 6);
            for s in segs {
                let b = segment_aabb(s);
                boxes.extend_from_slice(&[b.min_x, b.min_y, b.min_z, b.max_x, b.max_y, b.max_z]);
            }
            (segs.to_vec(), boxes)
        }
        CurvePath::Lss => {
            let pieces: Vec<GpuCurveSegment> = segs.iter().flat_map(linear_pieces).collect();
            let mut verts = Vec::with_capacity(pieces.len() * 8);
            for p in &pieces {
                verts.extend_from_slice(&p.p[0]);
                verts.extend_from_slice(&p.p[1]);
            }
            (pieces, verts)
        }
    }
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

/// Swept spheres over `build_inputs`' vertices at `addr`: (xyz, radius) f32 quads, two a piece, no index buffer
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
        GpuCurveSegment { p, basis, flags: pack_flags(SHAPE_ROUND, 0.0, 1.0), color0: u32::MAX, color1: u32::MAX }
    }

    fn bent() -> GpuCurveSegment {
        seg(BASIS_BEZIER, [[0.0, 0.0, 0.0, 0.01], [0.0, 0.05, 0.0, 0.01], [0.05, 0.1, 0.0, 0.01], [0.1, 0.1, 0.0, 0.01]])
    }

    const CAPS: CurveCaps = CurveCaps { ray_tracing: true, lss: true };

    #[test]
    fn the_path_follows_the_device_and_the_strands() {
        let s = [bent()];
        assert_eq!(choose_curve_path(&[], CAPS, None), CurvePath::Tubes);
        assert_eq!(choose_curve_path(&s, CurveCaps { ray_tracing: false, lss: true }, None), CurvePath::Tubes);
        assert_eq!(choose_curve_path(&s, CurveCaps { ray_tracing: true, lss: false }, None), CurvePath::Analytic);
        let by_default = if LSS_BY_DEFAULT { CurvePath::Lss } else { CurvePath::Analytic };
        assert_eq!(choose_curve_path(&s, CAPS, None), by_default);
        assert_eq!(choose_curve_path(&s, CAPS, Some(CurvePath::Lss)), CurvePath::Lss);
        assert_eq!(choose_curve_path(&s, CurveCaps { ray_tracing: true, lss: false }, Some(CurvePath::Lss)), CurvePath::Analytic);
        assert_eq!(choose_curve_path(&s, CAPS, Some(CurvePath::Tubes)), CurvePath::Tubes);
        // a ribbon can't be a swept sphere
        let mut r = bent();
        r.flags |= SHAPE_RIBBON;
        assert_eq!(choose_curve_path(&[bent(), r], CAPS, Some(CurvePath::Lss)), CurvePath::Analytic);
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
        s.color0 = pack_vertex_color([1.0, 0.0, 0.0, 1.0]);
        s.color1 = pack_vertex_color([0.0, 0.0, 1.0, 1.0]);
        let pieces = linear_pieces(&s);
        let (a, _) = strand_range(pieces[0].flags);
        let (_, b) = strand_range(pieces.last().unwrap().flags);
        assert!((a - 0.25).abs() < 1e-4 && (b - 0.5).abs() < 1e-4);
        assert_eq!(pieces[0].color0, s.color0);
        assert_eq!(pieces.last().unwrap().color1, s.color1);
    }

    #[test]
    fn build_inputs_match_their_blas_layout() {
        let segs = [bent(), bent()];
        let (g, boxes) = build_inputs(&segs, CurvePath::Analytic);
        assert_eq!(g.len(), 2);
        assert_eq!(boxes.len(), 12);
        let (pieces, verts) = build_inputs(&segs, CurvePath::Lss);
        assert_eq!(verts.len(), pieces.len() * 8);
        assert_eq!(&verts[0..4], &pieces[0].p[0]);
        assert_eq!(&verts[4..8], &pieces[0].p[1]);
        let d = lss_geometry_data(4096);
        assert_eq!(unsafe { d.radius_data.device_address }, 4096 + 12);
        assert_eq!(build_inputs(&segs, CurvePath::Tubes).0.len(), 0);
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
