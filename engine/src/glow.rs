//! What the light tree keeps of a glowing mesh once its triangles are on the card alone: the share of its light up to each
//! triangle (what lights.slang picks one by), and boxes round runs of them. The shares do not change as the mesh is moved,
//! turned or made larger, so they are made once for all of its places; one stretched otherwise has shares of its own.
//!
//! A mesh that glows by a picture gives its light where the picture does: each triangle is cut into cells (lights.slang
//! glowCell) and each cell weighed by the picture on it, so one card of two triangles lights like its drawing.

use glam::{Mat3, Mat4, Vec3};

use crate::types::GpuVertex;

/// Boxes a mesh: a turned mesh's box is made of theirs, and is as tight as they are small.
const RUNS: usize = 64;
/// The cells of a mesh that glows by a picture: at most so many, and at most so many along a triangle's side (a power of
/// two each; a card's two triangles take them all).
const CELLS: usize = 1 << 15;
const FINEST: u32 = 7;
/// Every cell keeps this share of an even light: what the small copy of the picture missed is found all the same.
const EVEN: f64 = 0.05;

/// A colour's brightness (Rec.709), never under none.
pub fn luma(c: [f32; 3]) -> f32 {
    (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(0.0)
}

/// The brightness of the picture a material glows by: a small copy (width, height, a value a pixel, rows as v grows).
pub struct Shine<'a> {
    pub width: u32,
    pub height: u32,
    pub values: &'a [f32],
}

impl Shine<'_> {
    /// The picture repeats, as the card samples it.
    fn at(&self, u: f32, v: f32) -> f64 {
        let on = |x: f32, n: u32| ((x.rem_euclid(1.0) * n as f32) as usize).min(n as usize - 1);
        if !(u.is_finite() && v.is_finite()) || self.width == 0 || self.height == 0 {
            return 0.0;
        }
        let k = on(v, self.height) * self.width as usize + on(u, self.width);
        self.values.get(k).map_or(0.0, |x| if x.is_finite() { x.max(0.0) as f64 } else { 0.0 })
    }
}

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
    /// The table the card draws a point by (light_tables.rs, lights.slang `emissiveMeshSamplePointUv`), u32 words:
    ///   `[0]` how often each triangle's sides are halved, plus `BY_PICTURE` where a picture weighs the cells;
    ///   then each cell's share of the light and all before it (f32 bits), the last 1, triangle after triangle;
    ///   then, with a picture, how much denser than evenly over the mesh each cell is drawn (f32 bits).
    pub table: Vec<u32>,
    pub triangles: usize,
    pub area: f32,
    /// the picture's mean brightness over the mesh (1 without one)
    pub shine: f32,
    boxes: Vec<[Vec3; 2]>,
}

/// `GlowShape::table[0]`: the cells' densities follow their shares (lights.slang GLOW_BY_PICTURE).
const BY_PICTURE: u32 = 0x100;

/// The corners of a triangle's cell `k`, of `n` along each side, as the weights of its second and third corner
/// (lights.slang glowCell: rows from the first corner to the second, in each the cells that point one way and the other
/// by turns).
fn cell(k: usize, n: usize) -> [[f32; 2]; 3] {
    let mut row = 0;
    let mut left = k;
    while left >= 2 * (n - row) - 1 {
        left -= 2 * (n - row) - 1;
        row += 1;
    }
    let (i, j, s) = (row as f32, (left / 2) as f32, 1.0 / n as f32);
    if left % 2 == 0 {
        [[i * s, j * s], [(i + 1.0) * s, j * s], [i * s, (j + 1.0) * s]]
    } else {
        [[(i + 1.0) * s, (j + 1.0) * s], [i * s, (j + 1.0) * s], [(i + 1.0) * s, j * s]]
    }
}

/// The picture's mean brightness on a piece of a triangle, `c`: its corners' places on the picture. As many looks as it has
/// pixels there, within reason.
fn mean_on(shine: &Shine, c: [[f32; 2]; 3]) -> f64 {
    let far = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]) * shine.width as f32).abs().max(((a[1] - b[1]) * shine.height as f32).abs());
    let pixels = far(c[0], c[1]).max(far(c[1], c[2])).max(far(c[2], c[0]));
    let n = if pixels.is_finite() { (pixels.ceil() as usize).clamp(1, 16) } else { 1 };
    let sum: f64 = (0..n * n)
        .map(|k| {
            let m = cell(k, n);
            let (x, y) = ((m[0][0] + m[1][0] + m[2][0]) / 3.0, (m[0][1] + m[1][1] + m[2][1]) / 3.0);
            let to = |a: usize| c[0][a] + (c[1][a] - c[0][a]) * x + (c[2][a] - c[0][a]) * y;
            shine.at(to(0), to(1))
        })
        .sum();
    sum / (n * n) as f64
}

impl GlowShape {
    pub fn of(vertices: &[GpuVertex], indices: &[u32], stretch: &Stretch, shine: Option<&Shine>) -> Self {
        let turn = match stretch {
            [0, 0, 0, 0, 0, 0, 0, 0, 0] => Mat3::IDENTITY,
            bits => Mat3::from_cols_array(&bits.map(f32::from_bits)),
        };
        let count = indices.len() / 3;
        let halved = shine.map_or(0, |_| (0..FINEST).take_while(|k| count << (2 * (k + 1)) <= CELLS).count() as u32);
        let side = 1usize << halved;
        let mut areas: Vec<f64> = Vec::with_capacity(count);
        let mut bright: Vec<f64> = Vec::new();
        let mut boxes: Vec<[Vec3; 2]> = Vec::new();
        let run = count.div_ceil(RUNS).max(1);
        let mut sum = 0.0f64;
        for (k, t) in indices.chunks_exact(3).enumerate() {
            if k % run == 0 {
                boxes.push([Vec3::INFINITY, Vec3::NEG_INFINITY]);
            }
            let at = |c: usize| vertices.get(t[c] as usize).map(|v| Vec3::from_array(v.pos));
            let mut area = 0.0f64;
            if let (Some(a), Some(b), Some(c), Some(room)) = (at(0), at(1), at(2), boxes.last_mut()) {
                *room = [room[0].min(a).min(b).min(c), room[1].max(a).max(b).max(c)];
                area = 0.5 * (turn * (b - a)).cross(turn * (c - a)).length() as f64;
                area = if area.is_finite() { area } else { 0.0 };
            }
            areas.push(area);
            sum += area;
            if let Some(shine) = shine {
                let uv = [0, 1, 2].map(|c| vertices.get(t[c] as usize).map_or([0.0; 2], |v| v.uv0));
                let on = |p: [f32; 2]| [0, 1].map(|a: usize| uv[0][a] + (uv[1][a] - uv[0][a]) * p[0] + (uv[2][a] - uv[0][a]) * p[1]);
                bright.extend((0..side * side).map(|k| if area > 0.0 { mean_on(shine, cell(k, side).map(on)) } else { 0.0 }));
            }
        }
        boxes.retain(|b| b[0].is_finite() && b[1].is_finite());

        // each cell's light: its part of the area times the picture's brightness on it
        let cells = side * side;
        let part = |k: usize| areas[k / cells] / cells as f64;
        let light: f64 = bright.iter().enumerate().map(|(k, b)| part(k) * b).sum();
        let mean = if sum > 0.0 { light / sum } else { 0.0 };
        let dense = |k: usize| if mean > 0.0 { EVEN + (1.0 - EVEN) * bright[k] / mean } else { 1.0 };
        let mut upto = 0.0f64;
        let mut table: Vec<u32> = Vec::with_capacity(1 + count * cells * 2);
        table.push(halved | if shine.is_some() { BY_PICTURE } else { 0 });
        for k in 0..count * cells {
            upto += part(k) * if shine.is_some() { dense(k) } else { 1.0 };
            table.push(((upto / sum.max(f64::MIN_POSITIVE)) as f32).min(1.0).to_bits());
        }
        if count > 0 {
            table[count * cells] = 1.0f32.to_bits();
        }
        if shine.is_some() {
            table.extend((0..count * cells).map(|k| (dense(k) as f32).to_bits()));
        }
        let shine = if shine.is_some() { mean as f32 } else { 1.0 };
        GlowShape { table, triangles: count, area: sum as f32, shine, boxes }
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
