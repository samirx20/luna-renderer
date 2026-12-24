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
        round(&self.boxes, place)
    }
}

/// The box round `boxes` at `place`.
pub fn round(boxes: &[[Vec3; 2]], place: &Mat4) -> Option<(Vec3, Vec3)> {
    let m = Mat3::from_mat4(*place);
    let reach = Mat3::from_cols(m.x_axis.abs(), m.y_axis.abs(), m.z_axis.abs());
    boxes
        .iter()
        .map(|[lo, hi]| (place.transform_point3(0.5 * (*lo + *hi)), reach * (0.5 * (*hi - *lo))))
        .map(|(at, by)| (at - by, at + by))
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
        .filter(|(lo, hi)| lo.is_finite() && hi.is_finite())
}
