//! What the light tree keeps of a glowing mesh once its triangles are on the card alone: the share of its area up to each
//! triangle (what lights.slang picks one by), and boxes round runs of them. The shares do not change as the mesh is moved,
//! turned or made larger, so they are made once for all of its places; one stretched otherwise has shares of its own.

use glam::{Mat3, Mat4, Vec3};

use crate::types::GpuVertex;

/// Boxes a mesh: a turned mesh's box is made of theirs, and is as tight as they are small.
const RUNS: usize = 64;

/// How a place stretches a mesh: the bits of its three axes, or zeros when it is moved, turned and scaled alone
/// (to nothing too).
pub type Stretch = [u32; 9];

/// `place`'s stretch, and how much larger than the shape's (`GlowShape::area`) the area is there.
pub fn stretch(place: &Mat4) -> (Stretch, f32) {
    let m = Mat3::from_mat4(*place);
    let (x, y, z) = (m.x_axis, m.y_axis, m.z_axis);
    let s = (x.length_squared() + y.length_squared() + z.length_squared()) / 3.0;
    let off = [x.length_squared() - s, y.length_squared() - s, z.length_squared() - s, x.dot(y), y.dot(z), z.dot(x)];
    if s.is_finite() && off.iter().all(|o| o.abs() <= s * 1e-5) {
        return ([0; 9], s);
    }
    (m.to_cols_array().map(f32::to_bits), 1.0)
}

pub struct GlowShape {
    /// each triangle's share of the area and all before it (f32 bits), the last 1
    pub shares: Vec<u32>,
    pub area: f32,
    boxes: Vec<[Vec3; 2]>,
}

impl GlowShape {
    pub fn of(vertices: &[GpuVertex], indices: &[u32], stretch: &Stretch) -> Self {
        let turn = match stretch {
            [0, 0, 0, 0, 0, 0, 0, 0, 0] => Mat3::IDENTITY,
            bits => Mat3::from_cols_array(&bits.map(f32::from_bits)),
        };
        let count = indices.len() / 3;
        let mut upto: Vec<f64> = Vec::with_capacity(count);
        let mut boxes: Vec<[Vec3; 2]> = Vec::new();
        let run = count.div_ceil(RUNS).max(1);
        let mut sum = 0.0f64;
        for (k, t) in indices.chunks_exact(3).enumerate() {
            if k % run == 0 {
                boxes.push([Vec3::INFINITY, Vec3::NEG_INFINITY]);
            }
            let at = |c: usize| vertices.get(t[c] as usize).map(|v| Vec3::from_array(v.pos));
            if let (Some(a), Some(b), Some(c), Some(room)) = (at(0), at(1), at(2), boxes.last_mut()) {
                *room = [room[0].min(a).min(b).min(c), room[1].max(a).max(b).max(c)];
                let area = 0.5 * (turn * (b - a)).cross(turn * (c - a)).length();
                sum += if area.is_finite() { area as f64 } else { 0.0 };
            }
            upto.push(sum);
        }
        let mut shares: Vec<u32> = upto.iter().map(|a| ((a / sum.max(f64::MIN_POSITIVE)) as f32).min(1.0).to_bits()).collect();
        if let Some(last) = shares.last_mut() {
            *last = 1.0f32.to_bits();
        }
        boxes.retain(|b| b[0].is_finite() && b[1].is_finite());
        GlowShape { shares, area: sum as f32, boxes }
    }

    /// The box round the mesh at `place`: nothing of it lies outside. None: it has no triangle.
    pub fn round(&self, place: &Mat4) -> Option<(Vec3, Vec3)> {
        let m = Mat3::from_mat4(*place);
        let reach = Mat3::from_cols(m.x_axis.abs(), m.y_axis.abs(), m.z_axis.abs());
        self.boxes
            .iter()
            .map(|[lo, hi]| (place.transform_point3(0.5 * (*lo + *hi)), reach * (0.5 * (*hi - *lo))))
            .map(|(at, by)| (at - by, at + by))
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
            .filter(|(lo, hi)| lo.is_finite() && hi.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::{EulerRot, Quat};

    /// 500 triangles along a twisted strip, each of another size.
    fn strip() -> (Vec<GpuVertex>, Vec<u32>) {
        let at = |i: usize| {
            let (a, r) = (i as f32 * 0.13, 1.0 + (i as f32 * 0.7).sin() * 0.5);
            GpuVertex::at([a.cos() * r, i as f32 * 0.02, a.sin() * r])
        };
        ((0..502).map(at).collect(), (0..500u32).flat_map(|i| [i, i + 1, i + 2]).collect())
    }

    #[test]
    fn a_place_changes_the_shares_only_where_it_stretches() {
        let (v, i) = strip();
        let turn = Quat::from_euler(EulerRot::XYZ, 0.4, 1.1, -2.0);
        let moved = Mat4::from_scale_rotation_translation(Vec3::splat(2.5), turn, Vec3::new(5.0, -3.0, 2.0));
        let mirrored = moved * Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
        let long = moved * Mat4::from_scale(Vec3::new(1.0, 4.0, 1.0));
        assert_eq!(stretch(&Mat4::IDENTITY), ([0; 9], 1.0));
        assert_eq!(stretch(&moved).0, [0; 9]);
        assert_eq!(stretch(&mirrored).0, [0; 9]);
        assert_ne!(stretch(&long).0, [0; 9]);
        for place in [Mat4::IDENTITY, moved, mirrored, long] {
            let (key, larger) = stretch(&place);
            let shape = GlowShape::of(&v, &i, &key);
            // as each triangle lies in the world
            let p = |k: usize| place.transform_point3(Vec3::from_array(v[i[k] as usize].pos));
            let areas: Vec<f32> = (0..500).map(|t| 0.5 * (p(t * 3 + 1) - p(t * 3)).cross(p(t * 3 + 2) - p(t * 3)).length()).collect();
            let all: f32 = areas.iter().sum();
            assert!((shape.area * larger / all - 1.0).abs() < 1e-4, "{} is not {all}", shape.area * larger);
            let mut sum = 0.0;
            for (s, a) in shape.shares.iter().zip(&areas) {
                sum += a / all;
                assert!((f32::from_bits(*s) - sum).abs() < 1e-4);
            }
            assert_eq!(f32::from_bits(shape.shares[499]), 1.0);
            // round all of it, and hardly larger than it is
            let (lo, hi) = shape.round(&place).unwrap();
            let (tl, th) = (0..1500).map(p).fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |b, x| (b.0.min(x), b.1.max(x)));
            assert!((lo - tl).max_element() < 1e-4 && (th - hi).max_element() < 1e-4, "{lo} {hi} is not round {tl} {th}");
            assert!((hi - lo).length() < (th - tl).length() * 1.15);
        }
    }

    #[test]
    fn a_mesh_of_nothing_gives_no_light() {
        let shape = GlowShape::of(&[], &[], &[0; 9]);
        assert!(shape.area == 0.0 && shape.round(&Mat4::IDENTITY).is_none());
        // a corner that isn't there, and room no triangle has taken
        let shape = GlowShape::of(&[GpuVertex::at([1.0; 3])], &[0, 0, 0, 0, 1, 2], &[0; 9]);
        assert_eq!((shape.area, shape.shares.len()), (0.0, 2));
    }
}
