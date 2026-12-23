//! A groom's strands as gCvSegments holds them (curves.slang `cvLoad`): each control point once, and 16 bytes a segment.
//! A segment by itself is 80 bytes, its control points in it, each of them in up to four segments: a coat of two million
//! took 160 MB on the card and as much again in system memory.
//!
//! Standard: Embree's and OptiX's curves (a vertex buffer, and an index a segment); Blender keeps a groom's points once.
//!
//! One mesh's rows lie together, every place in them counted from its first row, so they are moved as they are:
//!   a row a segment    first control point's row | `basis_strand` | `flags` | colour
//!   a row a point      place (object space) | radius
//!   the colours        four a row, where a segment's two ends differ: neighbours of a strand share the one between them
//!
//! `flags` bit 1 (`COLOURS_VARY`): the colour word is the place of the segment's first end among the colours, its row
//! times 4 plus which of the row; its other end's is the next one.

use std::borrow::Cow;

use crate::curves::{
    by_strands, is_ribbon, ribbon_steps, segs_a_thread, strand_shape, traced, CurvePath, GpuCurveSegment, StrandShape, BASIS_BEZIER,
    BASIS_LINEAR,
};

pub type Row = [u32; 4];

/// `flags` bit 1 of a segment's row (curves.rs `pack_flags` leaves it free).
pub const COLOURS_VARY: u32 = 2;

/// What the engine asks of a groom once its strands are on the card alone.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Facts {
    pub segs: u32,
    pub points: u32,
    pub rows: u32,
    pub strands: u32,
    /// One of them is a flat ribbon.
    pub ribbon: bool,
    /// curves.rs `ribbon_steps`
    pub steps: u32,
    pub shape: StrandShape,
    /// Of every row: the same two numbers, the same strands.
    pub hash: [u64; 2],
}

#[derive(Clone, Debug, Default)]
pub struct Rows {
    pub rows: Vec<Row>,
    pub facts: Facts,
}

/// A mesh's strands: what they are, and their rows until the card has them.
#[derive(Clone, Debug)]
pub struct Groom {
    pub facts: Facts,
    pub sent: Option<std::sync::Arc<Rows>>,
}

/// The last of a segment's own control points, and how many it is past the segment before it on the strand.
fn reach(basis: u32) -> (usize, usize) {
    match basis {
        BASIS_LINEAR => (1, 1),
        BASIS_BEZIER => (3, 3),
        _ => (3, 1),
    }
}

fn hash(rows: &[Row]) -> [u64; 2] {
    let (mut a, mut b) = (rows.len() as u64, !(rows.len() as u64));
    for r in rows {
        for w in [r[0] as u64 | (r[1] as u64) << 32, r[2] as u64 | (r[3] as u64) << 32] {
            a = (a.rotate_left(23) ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            b = (b ^ w).wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(32);
        }
    }
    [a ^ (a >> 32), b ^ (b >> 29)]
}

pub fn pack(segs: &[GpuCurveSegment]) -> Rows {
    pack_in(segs, segs_a_thread(segs.len()))
}

/// Some strands' rows, each kind apart, the places in them counted from the part's own first.
struct Part {
    segs: Vec<Row>,
    points: Vec<Row>,
    colours: Vec<u32>,
    strands: u32,
    ribbon: bool,
}

/// `pack`, in parts of `each` segments: the same rows whatever they are, a strand having nothing of the one before it.
fn pack_in(segs: &[GpuCurveSegment], each: usize) -> Rows {
    let n = segs.len();
    let parts = by_strands(segs, each, |_, part| pack_part(part));
    let points: usize = parts.iter().map(|p| p.points.len()).sum();
    let colours: usize = parts.iter().map(|p| p.colours.len()).sum();
    let mut rows: Vec<Row> = vec![[0; 4]; n + points + colours.div_ceil(4)];
    let (seg_rows, rest) = rows.split_at_mut(n);
    let (point_rows, colour_rows) = rest.split_at_mut(points);
    let flat: &mut [u32] = bytemuck::cast_slice_mut(colour_rows);
    let place = |part: &Part, segs: &mut [Row], own: &mut [Row], first: u32, colour: u32| {
        own.copy_from_slice(&part.points);
        for (to, r) in segs.iter_mut().zip(&part.segs) {
            *to = [r[0] + first, r[1], r[2], if r[2] & COLOURS_VARY != 0 { r[3] + colour } else { r[3] }];
        }
    };
    std::thread::scope(|s| {
        let (mut seg_left, mut point_left) = (seg_rows, point_rows);
        let (mut point_at, mut colour_at) = (0, 0);
        for part in &parts {
            let (to, left) = std::mem::take(&mut seg_left).split_at_mut(part.segs.len());
            seg_left = left;
            let (own, left) = std::mem::take(&mut point_left).split_at_mut(part.points.len());
            point_left = left;
            flat[colour_at..colour_at + part.colours.len()].copy_from_slice(&part.colours);
            let (first, colour) = ((n + point_at) as u32, ((n + points) * 4 + colour_at) as u32);
            point_at += part.points.len();
            colour_at += part.colours.len();
            if parts.len() < 2 {
                place(part, to, own, first, colour);
            } else {
                let place = &place;
                s.spawn(move || place(part, to, own, first, colour));
            }
        }
    });
    let facts = Facts {
        segs: n as u32,
        points: points as u32,
        rows: rows.len() as u32,
        strands: parts.iter().map(|p| p.strands).max().unwrap_or(0),
        ribbon: parts.iter().any(|p| p.ribbon),
        steps: ribbon_steps(segs),
        shape: strand_shape(segs),
        hash: hash(&rows),
    };
    Rows { rows, facts }
}

fn pack_part(segs: &[GpuCurveSegment]) -> Part {
    let mut rows: Vec<Row> = Vec::with_capacity(segs.len());
    // (every strand of a coat has a few points more than segments)
    let mut points: Vec<Row> = Vec::with_capacity(segs.len() * 3 / 2);
    let mut colours: Vec<u32> = Vec::new();
    for (i, s) in segs.iter().enumerate() {
        let (last, step) = reach(s.basis());
        let own = s.p.map(|p| p.map(f32::to_bits));
        let before = i.checked_sub(1).filter(|&b| segs[b].basis_strand == s.basis_strand);
        let shared = last + 1 - step;
        let joined = before
            .map(|b| rows[b][0] as usize + step)
            .filter(|&at| points[at..at + shared] == own[..shared]);
        let first = match joined {
            Some(at) => {
                points.extend_from_slice(&own[shared..=last]);
                at
            }
            None => {
                points.extend_from_slice(&own[..=last]);
                points.len() - last - 1
            }
        };
        let (flags, colour) = if s.color0 == s.color1 {
            (s.flags & !COLOURS_VARY, s.color0)
        } else {
            let goes_on = before.is_some_and(|b| rows[b][2] & COLOURS_VARY != 0) && colours.last() == Some(&s.color0);
            if !goes_on {
                colours.push(s.color0);
            }
            colours.push(s.color1);
            (s.flags | COLOURS_VARY, colours.len() as u32 - 2)
        };
        rows.push([first as u32, s.basis_strand, flags, colour]);
    }
    Part {
        segs: rows,
        points,
        colours,
        strands: segs.iter().map(|s| (s.basis_strand >> 2) + 1).max().unwrap_or(0),
        ribbon: segs.iter().any(is_ribbon),
    }
}

/// The first `segs` segments of a mesh's rows, each by itself again (curves.slang `cvLoad`).
pub fn unpack(rows: &[Row], segs: usize) -> Vec<GpuCurveSegment> {
    rows[..segs]
        .iter()
        .map(|r| {
            let (last, _) = reach(r[1] & 3);
            let p = |k: usize| rows[r[0] as usize + k.min(last)].map(f32::from_bits);
            let colour = |c: u32| rows[(c >> 2) as usize][(c & 3) as usize];
            let vary = r[2] & COLOURS_VARY != 0;
            GpuCurveSegment {
                p: [p(0), p(1), p(2), p(3)],
                basis_strand: r[1],
                flags: r[2] & !COLOURS_VARY,
                color0: if vary { colour(r[3]) } else { r[3] },
                color1: if vary { colour(r[3] + 1) } else { r[3] },
            }
        })
        .collect()
}

/// The rows gCvSegments holds for strands on this path (curves.rs `traced`): as sent, or their pieces'.
pub fn laid(sent: &Rows, path: CurvePath) -> Cow<'_, Rows> {
    match path {
        CurvePath::Lss => Cow::Owned(pack(&traced(&unpack(&sent.rows, sent.facts.segs as usize), path))),
        CurvePath::Analytic | CurvePath::Tubes => Cow::Borrowed(sent),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curves::{pack_flags, BASIS_BSPLINE, BASIS_CATMULL_ROM};

    /// `strands` strands of `n` control points each, as curve_segments.h ExtractCurveSegments lays them; `colour` of a point.
    pub fn coat(basis: u32, strands: u32, n: usize, colour: impl Fn(u32, usize) -> u32) -> Vec<GpuCurveSegment> {
        let (last, step) = reach(basis);
        let mut out = vec![];
        for s in 0..strands {
            let p = |j: usize| [s as f32 * 0.01 + (j * j) as f32 * 0.001, j as f32 * 0.02, (s % 7) as f32 * 0.03, 0.001 / (1 + j) as f32];
            for at in (0..n - last).step_by(step) {
                let q = |k: usize| p(at + k.min(last));
                out.push(GpuCurveSegment {
                    p: [q(0), q(1), q(2), q(3)],
                    basis_strand: basis | s << 2,
                    flags: pack_flags(0, at as f32 / n as f32, (at + step) as f32 / n as f32),
                    color0: colour(s, at),
                    color1: colour(s, at + step),
                });
            }
        }
        out
    }

    #[test]
    fn every_segment_comes_back_as_it_was() {
        for basis in [BASIS_BEZIER, BASIS_BSPLINE, BASIS_CATMULL_ROM, BASIS_LINEAR] {
            let colours: [fn(u32, usize) -> u32; 3] = [|_, _| u32::MAX, |s, _| s * 77, |s, j| s * 1000 + j as u32];
            for colour in colours {
                let c = coat(basis, 50, 10, colour);
                let r = pack(&c);
                assert_eq!(unpack(&r.rows, c.len()), c);
                assert_eq!((r.facts.points, r.facts.strands), (500, 50), "each control point once");
                assert_eq!(r.facts.rows as usize, r.rows.len());
                assert_eq!(r.facts.shape, strand_shape(&c));
            }
        }
        assert_eq!(pack(&[]).rows.len(), 0);
    }

    #[test]
    fn a_segment_left_out_or_of_its_own_points_comes_back_too() {
        let mut c = coat(BASIS_BSPLINE, 3, 9, |s, j| (s + j as u32) % 3);
        c.remove(2);
        c[5].p[1][3] = 0.5; // a width the segment beside it has not
        c[7].color0 = 1234;
        assert_eq!(unpack(&pack(&c).rows, c.len()), c);
    }

    /// The rows one loop over the whole coat made of it, as `pack` was before it went in parts.
    fn in_one_go(segs: &[GpuCurveSegment]) -> Vec<Row> {
        let n = segs.len();
        let mut rows: Vec<Row> = vec![[0; 4]; n];
        let mut colours: Vec<u32> = vec![];
        for (i, s) in segs.iter().enumerate() {
            let (last, step) = reach(s.basis());
            let own = s.p.map(|p| p.map(f32::to_bits));
            let before = i.checked_sub(1).filter(|&b| segs[b].basis_strand == s.basis_strand);
            let shared = last + 1 - step;
            let first = match before.map(|b| rows[b][0] as usize + step).filter(|&at| rows[at..at + shared] == own[..shared]) {
                Some(at) => {
                    rows.extend_from_slice(&own[shared..=last]);
                    at
                }
                None => {
                    rows.extend_from_slice(&own[..=last]);
                    rows.len() - last - 1
                }
            };
            let (flags, colour) = if s.color0 == s.color1 {
                (s.flags & !COLOURS_VARY, s.color0)
            } else {
                if !(before.is_some_and(|b| rows[b][2] & COLOURS_VARY != 0) && colours.last() == Some(&s.color0)) {
                    colours.push(s.color0);
                }
                colours.push(s.color1);
                (s.flags | COLOURS_VARY, colours.len() as u32 - 2)
            };
            rows[i] = [first as u32, s.basis_strand, flags, colour];
        }
        let at = rows.len() as u32 * 4;
        for r in rows[..n].iter_mut().filter(|r| r[2] & COLOURS_VARY != 0) {
            r[3] += at;
        }
        for c in colours.chunks(4) {
            let mut row = [0u32; 4];
            row[..c.len()].copy_from_slice(c);
            rows.push(row);
        }
        rows
    }

    #[test]
    fn a_coat_packed_in_parts_is_the_coat_packed_whole() {
        for basis in [BASIS_BEZIER, BASIS_BSPLINE, BASIS_CATMULL_ROM, BASIS_LINEAR] {
            let colours: [fn(u32, usize) -> u32; 3] = [|_, _| u32::MAX, |s, j| s * 1000 + j as u32, |s, j| if s % 3 == 0 { 7 } else { j as u32 / 2 }];
            for colour in colours {
                let mut c = coat(basis, 40, 10, colour);
                c.remove(4);
                c[9].p[1][3] = 0.5;
                c[11].color0 = 1234;
                let want = in_one_go(&c);
                let whole = pack_in(&c, usize::MAX);
                assert_eq!(whole.rows, want);
                for each in [1, 3, 8, 50] {
                    let parts = pack_in(&c, each);
                    assert!(parts.rows == want && parts.facts == whole.facts, "basis {basis}, parts of {each}");
                }
            }
        }
        // enough of them for `pack` itself to go in parts
        let c = coat(BASIS_BSPLINE, 9000, 10, |s, j| s * 10 + j as u32);
        assert!(c.len() > 2 * 16384 && pack(&c).rows == in_one_go(&c));
    }

    #[test]
    fn the_coat_of_the_finish_line_takes_less_than_half() {
        // 7 segments of 10 points a strand: 224 + 160 bytes of 560 where the strands are of one colour each
        let c = coat(BASIS_BSPLINE, 1000, 10, |s, _| s);
        assert_eq!(pack(&c).rows.len() * 16, 1000 * (7 + 10) * 16);
        assert_eq!(std::mem::size_of_val(&c[..]), 1000 * 560);
        // a colour a point: 8 more a strand, 4 bytes each
        assert_eq!(pack(&coat(BASIS_BSPLINE, 1000, 10, |s, j| s * 10 + j as u32)).rows.len() * 16, 1000 * (17 * 16 + 8 * 4));
    }

    #[test]
    fn other_strands_have_another_number() {
        let c = coat(BASIS_CATMULL_ROM, 20, 8, |_, _| u32::MAX);
        let one = pack(&c).facts.hash;
        assert_eq!(pack(&c.clone()).facts.hash, one);
        let changes: [fn(&mut GpuCurveSegment); 3] = [|s| s.p[3][0] += 1e-3, |s| s.color0 = 1, |s| s.flags ^= 1];
        for change in changes {
            let mut d = c.clone();
            change(&mut d[99]);
            let other = pack(&d).facts.hash;
            assert!(other[0] != one[0] && other[1] != one[1]);
        }
    }
}
