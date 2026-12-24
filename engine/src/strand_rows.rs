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
