//! A groom's strands as gCvSegments holds them (curves.slang `cvLoad`): 8 bytes a control point, 16 a strand, and nothing a
//! segment. A segment by itself is 80 bytes, its control points in it, each of them in up to four segments: a coat of two
//! million took 160 MB on the card and as much again in system memory.
//!
//! Standard: Embree's and OptiX's curves (a vertex buffer, and an index a segment); Blender keeps a groom's points once,
//! and Unreal's Groom each point as 16 bits in its groom's box, its radius beside it.
//!
//! One mesh's rows lie together, every place in them counted from its first row, so they are moved as they are. `HEAD`
//! rows say how they lie (curves.slang `CvSheet`):
//!   `EVEN` | `SMALL` | `RIBBON`  basis | stretches a strand << 2   segments a strand      segments
//!   points a strand            points a stretch, as a shift      first row of points    first row of stretches
//!   where the colours start    colours a strand                  where the flags start  what a radius counts in
//! The first word also says, from `BOX_SHIFT` up, how many segments a box of the BLAS holds (curves.rs `segments_a_box`).
//!
//! Even strands (as many segments each, every segment starting where the one before it ends, the same `flags` at the same
//! place of each, all of one shape) need no row a segment: which points, flags and colours are its own is counted out. After the head:
//!   the points       `SMALL`: two a row, its place and radius signed 16 bits each; else one, place | radius
//!                    (a radius may be below nothing: that of the point past a tip that tapers to nothing)
//!   the stretches    `SMALL`: a row each, the middle of its points | what they count in
//!   the colours      four a row: one for all, or one a strand, or one a segment's end
//!   the flags        four a row, one a segment of a strand
//! Any others (hardware swept spheres' pieces, a groom with a strand cut short) have a row a segment before their points:
//!   first control point's row | `basis_strand` | `flags` | colour
//! and `flags` bit 1 (`COLOURS_VARY`) says the colour word is the place of the segment's first end among the colours, its
//! row times 4 plus which of the row; its other end's is the next one.
//!
//! How far a small point lies from its own: a stretch's points stay within a ball round its middle, of radius R, and count
//! in R / 32767, so a turn never takes one out of its range. Rounding moves a point by at most half a count along each
//! axis, sqrt(3) / 2 of one in all; a pose rounds once more. Both together stay under an eighth of the strand's thickest
//! radius (`fits`), or the strands are cut into shorter stretches, or keep 32 bits: wool 3 cm long moves by 0.8
//! micrometres at the most, and as it is the control points of one smooth curve that move, it stays one smooth curve.

use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::curves::{extent, is_ribbon, ribbon_steps, traced, CurvePath, GpuCurveSegment, StrandShape, BASIS_BEZIER, BASIS_LINEAR, SHAPE_RIBBON};

pub type Row = [u32; 4];

/// `flags` bit 1 of a segment's row (curves.rs `pack_flags` leaves it free).
pub const COLOURS_VARY: u32 = 2;

/// The rows before a mesh's strands.
const HEAD: usize = 3;
/// The first word's bits.
const EVEN: u32 = 1;
const SMALL: u32 = 2;
/// Even strands that are ribbons: a ray's test needs no segment's flags.
const RIBBON: u32 = 4;
const BOX_SHIFT: u32 = 8;
/// The points of a stretch, as a shift: the whole strand, or fewer where that is too long for 16 bits.
const STRETCHES: [u32; 4] = [WHOLE, 4, 3, 2];
const WHOLE: u32 = 31;
/// The most a small point may lie off its own, both roundings together, as part of the strand's thickest radius.
const OFF_BY: f32 = 1.0 / 8.0;

/// What the engine asks of a groom once its strands are on the card alone.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Facts {
    pub segs: u32,
    /// Its BLAS's primitives: a segment each, or a few that follow each other.
    pub boxes: u32,
    pub rows: u32,
    pub strands: u32,
    /// What a pose writes: the rows of points (and of their stretches), the first of them and how many.
    pub laid: (u32, u32),
    /// What a pose goes through one by one: strands, or segments where they are not even (strand_ride.slang csStrandRide).
    pub lays: u32,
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

/// The segments of a part `pack` makes, or a few more: parts are cut between strands.
const A_PART: usize = 16384;

/// The rows of segments that lie together.
pub fn pack(segs: &[GpuCurveSegment]) -> Rows {
    let mut parts = vec![];
    let mut from = 0;
    while from < segs.len() {
        let mut to = (from + A_PART).min(segs.len());
        while to < segs.len() && segs[to].basis_strand >> 2 == segs[to - 1].basis_strand >> 2 {
            to += 1;
        }
        parts.push(&segs[from..to]);
        from = to;
    }
    pack_by(parts.len(), 1, |i, take| take(parts[i]))
}

/// The rows of a coat that is cut as it is packed: `cut` gives part `i`'s segments, whole strands of them, to the function it
/// is handed, and may let them go when that returns. A thread has one part at a time, so of the 80 bytes a segment only a
/// few thousand are ever there at once: a coat of three million was 240 MB of them. A strand's number counts from the part's
/// first. The same rows whatever the parts are, a strand having nothing of the one before it. `a_box`: how many segments of
/// even strands a box of their BLAS holds.
pub fn pack_by(parts: usize, a_box: u32, cut: impl Fn(usize, &mut dyn FnMut(&[GpuCurveSegment])) + Sync) -> Rows {
    let threads = crate::tex_cache::worker_threads().min(parts).max(1);
    let next = AtomicUsize::new(0);
    let some = || {
        let mut made: Vec<(usize, Part)> = vec![];
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= parts {
                return made;
            }
            cut(i, &mut |segs: &[GpuCurveSegment]| {
                if !segs.is_empty() {
                    made.push((i, pack_part(segs)));
                }
            });
        }
    };
    let mut made: Vec<(usize, Part)> = if threads < 2 {
        some()
    } else {
        let some = &some;
        std::thread::scope(|s| {
            let all: Vec<_> = (0..threads).map(|_| s.spawn(some)).collect();
            all.into_iter().flat_map(|t| t.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
        })
    };
    made.sort_unstable_by_key(|p| p.0);
    lay_out(made.into_iter().map(|p| p.1).collect(), a_box, threads)
}

/// How each strand of a groom is made, when all are made alike.
#[derive(Clone, Debug, PartialEq)]
struct Even {
    basis: u32,
    /// Control points a strand.
    points: usize,
    /// Of each segment of a strand.
    flags: Vec<u32>,
}

/// Some strands, each kind of row apart, the places and the strands in them counted from the part's own first.
struct Part {
    /// Empty where `even` says it all (`loosen`).
    segs: Vec<Row>,
    points: Vec<Row>,
    /// Even: `a_strand` each, or one for all; else as `segs` names them.
    colours: Vec<u32>,
    a_strand: usize,
    strands: u32,
    even: Option<Even>,
    /// The longest stretches its points are small in (None: in none, or it is not even).
    small: Option<u32>,
    thickest: f32,
    /// Segments a strand, when each of its strands has as many (else 0).
    per: u32,
    ribbon: bool,
    steps: u32,
    length: f32,
    bounds: [f32; 6],
}

impl Part {
    fn segments(&self) -> usize {
        self.even.as_ref().map_or(self.segs.len(), |e| e.flags.len() * self.strands as usize)
    }

    /// The colour at end `k` of a strand's segments (even).
    fn colour(&self, strand: usize, k: usize) -> u32 {
        self.colours[strand * self.a_strand + if self.a_strand > 1 { k } else { 0 }]
    }

    /// Even strands with a row a segment after all: those of another part are not made as they are.
    fn loosen(&mut self) {
        let Some(e) = self.even.take() else { return };
        let (_, step) = reach(e.basis);
        let mut segs = Vec::with_capacity(e.flags.len() * self.strands as usize);
        for s in 0..self.strands as usize {
            for (k, &flags) in e.flags.iter().enumerate() {
                let first = (s * e.points + k * step) as u32;
                let (flags, colour) =
                    if self.a_strand > 1 { (flags | COLOURS_VARY, (s * self.a_strand + k) as u32) } else { (flags, self.colour(s, 0)) };
                segs.push([first, e.basis | (s as u32) << 2, flags, colour]);
            }
        }
        if self.a_strand < 2 {
            self.colours = Vec::new();
        }
        self.segs = segs;
    }
}

/// `f` of each, on `threads` of them, and let go as it is done.
fn on_threads<T: Send>(mut all: Vec<T>, threads: usize, f: impl Fn(T) + Sync) {
    if threads < 2 {
        return all.into_iter().for_each(f);
    }
    let (each, f) = (all.len().div_ceil(threads).max(1), &f);
    std::thread::scope(|s| {
        while !all.is_empty() {
            let left = all.split_off(each.min(all.len()));
            let lot = std::mem::replace(&mut all, left);
            s.spawn(move || lot.into_iter().for_each(f));
        }
    });
}

/// The first `n` of what is left, which are taken from it.
fn take_first<'a, T>(left: &mut &'a mut [T], n: usize) -> &'a mut [T] {
    let (own, rest) = std::mem::take(left).split_at_mut(n);
    *left = rest;
    own
}

/// The parts in their order as one mesh's rows. Each goes once its rows are in their place.
fn lay_out(mut parts: Vec<Part>, a_box: u32, threads: usize) -> Rows {
    let Some(first) = parts.first() else { return Rows::default() };
    let per = if parts.iter().all(|p| p.per == first.per) { first.per } else { 0 };
    let mut shape = StrandShape { per, length: 0.0, bounds: first.bounds };
    for p in &parts {
        shape.length = shape.length.max(p.length);
        for k in 0..3 {
            shape.bounds[k] = shape.bounds[k].min(p.bounds[k]);
            shape.bounds[3 + k] = shape.bounds[3 + k].max(p.bounds[3 + k]);
        }
    }
    let mut facts = Facts {
        segs: parts.iter().map(Part::segments).sum::<usize>() as u32,
        strands: parts.iter().map(|p| p.strands).sum(),
        ribbon: parts.iter().any(|p| p.ribbon),
        steps: first.steps,
        shape,
        ..Default::default()
    };
    let even = first.even.clone().filter(|e| parts.iter().all(|p| p.even.as_ref() == Some(e)));
    let rows = match even {
        Some(e) => lay_even(parts, a_box, threads, &e, &mut facts),
        None => {
            parts.iter_mut().for_each(Part::loosen);
            lay_loose(parts, threads, &mut facts)
        }
    };
    facts.rows = rows.len() as u32;
    facts.hash = hash(&rows);
    Rows { rows, facts }
}

/// The rows of strands that are not made alike.
fn lay_loose(parts: Vec<Part>, threads: usize, facts: &mut Facts) -> Vec<Row> {
    struct Place<'a> {
        part: Part,
        segs: &'a mut [Row],
        points: &'a mut [Row],
        colours: &'a mut [u32],
        /// The places of its first point and colour, and its first strand's number.
        point: u32,
        colour: u32,
        strand: u32,
    }
    let sum = |of: fn(&Part) -> usize| parts.iter().map(of).sum::<usize>();
    let (segs, points, colours) = (sum(|p| p.segs.len()), sum(|p| p.points.len()), sum(|p| p.colours.len()));
    let at = HEAD + segs;
    let mut rows: Vec<Row> = vec![[0; 4]; at + points + colours.div_ceil(4)];
    rows[0] = [0, 0, 0, segs as u32];
    rows[1] = [0, 0, at as u32, 0];
    (facts.laid, facts.lays) = ((at as u32, points as u32), segs as u32);
    facts.boxes = facts.segs;
    let (mut seg_left, rest) = rows[HEAD..].split_at_mut(segs);
    let (mut point_left, colour_rows) = rest.split_at_mut(points);
    let mut colour_left: &mut [u32] = bytemuck::cast_slice_mut(colour_rows);
    let (mut point, mut colour, mut strand) = (at as u32, ((at + points) * 4) as u32, 0);
    let mut places: Vec<Place> = Vec::with_capacity(parts.len());
    for part in parts {
        let own_segs = take_first(&mut seg_left, part.segs.len());
        let own_points = take_first(&mut point_left, part.points.len());
        let own_colours = take_first(&mut colour_left, part.colours.len());
        let next = (point + part.points.len() as u32, colour + part.colours.len() as u32, strand + part.strands);
        places.push(Place { part, segs: own_segs, points: own_points, colours: own_colours, point, colour, strand });
        (point, colour, strand) = next;
    }
    on_threads(places, threads, |to| {
        to.points.copy_from_slice(&to.part.points);
        to.colours.copy_from_slice(&to.part.colours);
        for (row, r) in to.segs.iter_mut().zip(&to.part.segs) {
            let colour = if r[2] & COLOURS_VARY != 0 { r[3] + to.colour } else { r[3] };
            *row = [r[0] + to.point, r[1] + (to.strand << 2), r[2], colour];
        }
    });
    rows
}

/// The rows of strands made alike.
fn lay_even(parts: Vec<Part>, a_box: u32, threads: usize, e: &Even, facts: &mut Facts) -> Vec<Row> {
    struct Place<'a> {
        part: Part,
        points: &'a mut [u32],
        stretches: &'a mut [Row],
        colours: &'a mut [u32],
    }
    let (n, strands) = (e.points, facts.strands as usize);
    // (the shortest any part asks for; none is right for a part that has none)
    let small = parts.iter().map(|p| p.small).min().flatten();
    let a_stretch = small.map_or(n, |s| stretch(n, s));
    let stretches = if small.is_some() { n.div_ceil(a_stretch) } else { 0 };
    let words = if small.is_some() { 2 } else { 4 };
    let unit = parts.iter().fold(0.0f32, |m, p| m.max(p.thickest)) / 32767.0;
    let one = parts[0].colours[0];
    let all_one = parts.iter().all(|p| p.a_strand == 0 && p.colours[0] == one);
    let a_strand = if all_one { 0 } else { parts.iter().map(|p| p.a_strand).max().unwrap_or(0).max(1) };
    let colours = if all_one { 1 } else { strands * a_strand };

    let point_rows = (strands * n * words).div_ceil(4);
    let stretch_at = HEAD + point_rows;
    let colour_at = stretch_at + strands * stretches;
    let flags_at = colour_at + colours.div_ceil(4);
    let mut rows: Vec<Row> = vec![[0; 4]; flags_at + e.flags.len().div_ceil(4)];
    let ribbon = e.flags.first().is_some_and(|f| f & SHAPE_RIBBON != 0);
    let kind = EVEN | if small.is_some() { SMALL } else { 0 } | if ribbon { RIBBON } else { 0 } | a_box << BOX_SHIFT;
    rows[0] = [kind, e.basis | (stretches as u32) << 2, e.flags.len() as u32, facts.segs];
    rows[1] = [n as u32, small.unwrap_or(WHOLE), HEAD as u32, stretch_at as u32];
    rows[2] = [colour_at as u32 * 4, a_strand as u32, flags_at as u32 * 4, unit.to_bits()];
    (facts.laid, facts.lays) = ((HEAD as u32, (colour_at - HEAD) as u32), facts.strands);
    facts.boxes = facts.strands * (e.flags.len() as u32).div_ceil(a_box.max(1));
    bytemuck::cast_slice_mut::<Row, u32>(&mut rows[flags_at..])[..e.flags.len()].copy_from_slice(&e.flags);
    if all_one {
        rows[colour_at][0] = one;
    }

    let (points, rest) = rows[HEAD..flags_at].split_at_mut(point_rows);
    let (mut stretch_left, colour_rows) = rest.split_at_mut(strands * stretches);
    let mut point_left: &mut [u32] = bytemuck::cast_slice_mut(points);
    let mut colour_left: &mut [u32] = bytemuck::cast_slice_mut(colour_rows);
    let mut places: Vec<Place> = Vec::with_capacity(parts.len());
    for part in parts {
        let s = part.strands as usize;
        let points = take_first(&mut point_left, s * n * words);
        let stretches = take_first(&mut stretch_left, s * stretches);
        let colours = take_first(&mut colour_left, s * a_strand);
        places.push(Place { part, points, stretches, colours });
    }
    on_threads(places, threads, |to| {
        if small.is_some() {
            for (s, own) in to.part.points.chunks_exact(n).enumerate() {
                let (words, middles) = (&mut to.points[s * n * 2..][..n * 2], &mut to.stretches[s * stretches..][..stretches]);
                for ((run, words), middle) in own.chunks(a_stretch).zip(words.chunks_mut(a_stretch * 2)).zip(middles) {
                    *middle = shrink(run, unit, words);
                }
            }
        } else {
            to.points.copy_from_slice(bytemuck::cast_slice(&to.part.points));
        }
        if a_strand > 0 {
            for (s, own) in to.colours.chunks_exact_mut(a_strand).enumerate() {
                own.iter_mut().enumerate().for_each(|(k, c)| *c = to.part.colour(s, k));
            }
        }
    });
    rows
}

/// The points of a stretch of strands of `n` points.
fn stretch(n: usize, shift: u32) -> usize {
    n.min(1 << shift)
}

/// The box of some points: its middle, and how far that is from its corner.
fn middle(run: &[Row]) -> ([f32; 3], f32) {
    let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
    for p in run {
        for k in 0..3 {
            let v = f32::from_bits(p[k]);
            (lo[k], hi[k]) = (lo[k].min(v), hi[k].max(v));
        }
    }
    let half = [0, 1, 2].map(|k| (hi[k] - lo[k]) * 0.5);
    ([0, 1, 2].map(|k| lo[k] + half[k]), (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt())
}

/// A stretch's points in 16 bits each, into `words`; its row.
fn shrink(run: &[Row], unit: f32, words: &mut [u32]) -> Row {
    let (c, corner) = middle(run);
    let count = corner / 32767.0;
    for (p, to) in run.iter().zip(words.chunks_exact_mut(2)) {
        let q = |k: usize| {
            let v = if count > 0.0 { (f32::from_bits(p[k]) - c[k]) / count } else { 0.0 };
            v.round().clamp(-32767.0, 32767.0) as i16 as u16 as u32
        };
        let radius = (f32::from_bits(p[3]) / unit).round().clamp(-32767.0, 32767.0) as i16 as u16 as u32;
        (to[0], to[1]) = (q(0) | q(1) << 16, q(2) | radius << 16);
    }
    [c[0].to_bits(), c[1].to_bits(), c[2].to_bits(), count.to_bits()]
}

/// The longest stretches in which 16 bits say where each point of strands of `n` is (the module's arithmetic). None: in none
/// of them, or it would take no less room. (A box in another has the shorter way to its corner, so what fits long ones fits
/// shorter ones.)
fn fits(points: &[Row], n: usize) -> Option<u32> {
    let less = |s: u32| 2 * n + 4 * n.div_ceil(stretch(n, s)) < 4 * n;
    let right = |s: u32| {
        points.chunks_exact(n).all(|own| {
            let thick = own.iter().fold(0.0f32, |m, p| m.max(f32::from_bits(p[3])));
            own.chunks(stretch(n, s)).all(|run| middle(run).1 * (3.0f32.sqrt() / 32767.0) < thick * OFF_BY)
        })
    };
    STRETCHES.into_iter().find(|&s| less(s) && right(s))
}

fn pack_part(segs: &[GpuCurveSegment]) -> Part {
    let strand = |s: &GpuCurveSegment| s.basis_strand >> 2;
    let first_strand = segs.first().map_or(0, strand);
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
        rows.push([first as u32, s.basis_strand - (first_strand << 2), flags, colour]);
    }
    points.shrink_to_fit();
    let strands = segs.last().map_or(0, |s| strand(s) - first_strand + 1);
    let per = segs.len() as u32 / strands.max(1);
    let each = segs.iter().enumerate().all(|(i, s)| strand(s) - first_strand == i as u32 / per.max(1));
    let per = if each && per * strands == segs.len() as u32 { per } else { 0 };
    let (length, bounds) = extent(segs);
    let mut part = Part {
        segs: rows,
        points,
        colours,
        a_strand: 0,
        strands,
        even: None,
        small: None,
        thickest: 0.0,
        per,
        ribbon: segs.iter().any(is_ribbon),
        steps: ribbon_steps(segs),
        length,
        bounds,
    };
    if let Some(e) = alike(segs, &part) {
        part.small = fits(&part.points, e.points);
        part.thickest = part.points.iter().fold(0.0f32, |m, p| m.max(f32::from_bits(p[3]).abs()));
        (part.colours, part.a_strand) = strand_colours(segs, per as usize);
        part.segs = Vec::new();
        part.even = Some(e);
    }
    part.colours.shrink_to_fit();
    part
}

/// How each of a part's strands is made, if all are alike.
fn alike(segs: &[GpuCurveSegment], part: &Part) -> Option<Even> {
    let per = part.per as usize;
    let first = segs.get(..per).filter(|f| !f.is_empty())?;
    let basis = first[0].basis();
    let (last, step) = reach(basis);
    let points = (per - 1) * step + last + 1;
    let flags: Vec<u32> = first.iter().map(|s| s.flags & !COLOURS_VARY).collect();
    let one_shape = flags.iter().all(|f| (f ^ flags[0]) & SHAPE_RIBBON == 0);
    let same = one_shape && segs.iter().zip(&part.segs).enumerate().all(|(i, (s, r))| {
        let (strand, k) = (i / per, i % per);
        s.basis() == basis
            && s.flags & !COLOURS_VARY == flags[k]
            && r[0] as usize == strand * points + k * step
            && (k == 0 || s.color0 == segs[i - 1].color1)
    });
    same.then_some(Even { basis, points, flags })
}

/// The colours of even strands, and how many a strand has of its own: one for all, one each, or one at each segment's end.
fn strand_colours(segs: &[GpuCurveSegment], per: usize) -> (Vec<u32>, usize) {
    let one = segs[0].color0;
    if segs.iter().all(|s| s.color0 == one && s.color1 == one) {
        return (vec![one], 0);
    }
    if segs.chunks_exact(per).all(|own| own.iter().all(|s| s.color0 == own[0].color0 && s.color1 == own[0].color0)) {
        return (segs.iter().step_by(per).map(|s| s.color0).collect(), 1);
    }
    (segs.chunks_exact(per).flat_map(|own| std::iter::once(own[0].color0).chain(own.iter().map(|s| s.color1))).collect(), per + 1)
}

/// Each of a mesh's segments by itself again (curves.slang `cvLoad`).
pub fn unpack(rows: &[Row]) -> Vec<GpuCurveSegment> {
    let Some(&[kind, how, per, segs]) = rows.first() else { return Vec::new() };
    let ([n, shift, points, stretches], [colours, a_strand, flags, unit]) = (rows[1], rows[2]);
    let word = |at: u32| rows[(at >> 2) as usize][(at & 3) as usize];
    let segment = |p: [[f32; 4]; 4], basis_strand: u32, flags: u32, color0: u32, color1: u32| GpuCurveSegment { p, basis_strand, flags, color0, color1 };
    if kind & EVEN == 0 {
        return rows[HEAD..HEAD + segs as usize]
            .iter()
            .map(|r| {
                let (last, _) = reach(r[1] & 3);
                let p = [0, 1, 2, 3].map(|k: usize| rows[r[0] as usize + k.min(last)].map(f32::from_bits));
                let vary = r[2] & COLOURS_VARY != 0;
                let ends = if vary { (word(r[3]), word(r[3] + 1)) } else { (r[3], r[3]) };
                segment(p, r[1], r[2] & !COLOURS_VARY, ends.0, ends.1)
            })
            .collect();
    }
    let (basis, stretches_each) = (how & 3, how >> 2);
    let (last, step) = reach(basis);
    let point = |strand: u32, j: u32| -> [f32; 4] {
        let at = strand * n + j;
        if kind & SMALL == 0 {
            return rows[(points + at) as usize].map(f32::from_bits);
        }
        let (a, b) = (word(points * 4 + at * 2), word(points * 4 + at * 2 + 1));
        let c = rows[(stretches + strand * stretches_each + (j >> shift)) as usize].map(f32::from_bits);
        let v = [a as u16 as i16, (a >> 16) as u16 as i16, b as u16 as i16];
        let radius = (b >> 16) as u16 as i16 as f32 * f32::from_bits(unit);
        [c[0] + c[3] * v[0] as f32, c[1] + c[3] * v[1] as f32, c[2] + c[3] * v[2] as f32, radius]
    };
    (0..segs)
        .map(|i| {
            let (strand, k) = (i / per, i % per);
            let p = [0, 1, 2, 3].map(|q: usize| point(strand, k * step as u32 + q.min(last) as u32));
            let colour = |k: u32| word(colours + strand * a_strand + if a_strand > 1 { k } else { 0 });
            segment(p, basis | strand << 2, word(flags + k), colour(k), colour(k + 1))
        })
        .collect()
}

/// The rows gCvSegments holds for strands on this path (curves.rs `traced`): as sent, or their pieces'.
pub fn laid(sent: &Rows, path: CurvePath) -> Cow<'_, Rows> {
    match path {
        CurvePath::Lss => Cow::Owned(pack(&traced(&unpack(&sent.rows), path))),
        CurvePath::Analytic | CurvePath::Tubes => Cow::Borrowed(sent),
    }
}
