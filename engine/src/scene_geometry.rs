//! Where each mesh lies in the geometry buffers (gVertices, gIndices, gUv1 and gCvSegments),
//! and which of them an edit has to write again. No Vulkan here: renderer.rs `upload_scene_geometry` writes what this
//! says, and the tests below hold a long run of edits against a fresh upload without a card.
//!
//! As Unreal's GPU scene and Blender's per-object batches: a mesh keeps its place while its length stays, a new one
//! takes the smallest gap that holds it, a mesh that goes gives its room back. The buffers have spare room (`room_for`),
//! so an added mesh is written alone; only a buffer that is full is laid out again.
//!
//! Meshes of one shape share one place and one BLAS.
//!
//! A buffer laid out again takes what it still holds of the old one from there, card to card (`Move`): only what is new
//! comes from the processor. Strands are on the card alone once they are uploaded (strand_rows.rs `Groom`), and so are
//! the triangles and second UVs of a mesh nothing here reads (renderer.rs `let_meshes_go`, held.rs): a mesh that needs
//! a place of its own then is read back first (`away`), and one no picture shows keeps the place it has.
//!
//! What a mesh holds is told by its stamp (`Stamps`): a number that changes with its bytes and comes back when the
//! host sends the same bytes again, so a mesh sent for its material alone writes nothing and keeps its BLAS.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use crate::curves::{choose_curve_path, CurveCaps, CurvePath};
use crate::held::Held;
use crate::raster::OBJECT_TAG_HAIR;
use crate::renderer::MeshCpu;
use crate::strand_rows::{laid, Groom, Row};
use crate::types::{GpuVertex, OBJECT_ID_MASK};

// ---- the buffers ----

pub const STREAMS: usize = 4;

/// One geometry buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    Vertices = 0,
    Indices = 1,
    Uv1 = 2,
    Segments = 3,
}

impl Stream {
    pub const ALL: [Stream; STREAMS] =
        [Stream::Vertices, Stream::Indices, Stream::Uv1, Stream::Segments];

    /// Bytes of one element.
    pub fn unit(self) -> u64 {
        match self {
            Stream::Vertices => std::mem::size_of::<GpuVertex>() as u64,
            Stream::Indices => 4,
            Stream::Uv1 => 8,
            Stream::Segments => std::mem::size_of::<Row>() as u64,
        }
    }
}

const MIB: u64 = 1024 * 1024;
/// Spare room of a buffer: an eighth of what it holds, at least 64 KiB, at most 32 MiB.
pub const SPARE_SHARE: u64 = 8;
pub const SPARE_MIN: u64 = 64 * 1024;
pub const SPARE_MAX: u64 = 32 * MIB;
/// Room left empty by deleted meshes that a buffer may keep: a quarter of what it holds or this, the larger.
pub const LOOSE_MAX: u64 = 64 * MIB;

/// The size of a new buffer that must hold `need` bytes, `spare_left` being what the card can still give away: the
/// exact size when that is nothing, and never past `range_max` (what one storage buffer may cover; 0 = unknown).
pub fn room_for(need: u64, spare_left: u64, range_max: u64) -> u64 {
    let spare = (need / SPARE_SHARE).clamp(SPARE_MIN, SPARE_MAX).min(spare_left);
    let cap = need + spare;
    if range_max == 0 { cap } else { cap.min(range_max.max(need)) }
}

/// Whether a buffer of `cap` bytes holding `need` keeps too much empty (then it is laid out again, smaller).
pub fn too_loose(cap: u64, need: u64) -> bool {
    cap.saturating_sub(need) > (need / 4).max(LOOSE_MAX)
}

/// What a mesh needs in one buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Want {
    pub key: u64,
    pub len: u32,
    pub stamp: u64,
}

#[derive(Clone, Copy, Debug)]
struct Place {
    off: u32,
    len: u32,
    stamp: u64,
}

/// The places in one buffer, in elements.
#[derive(Clone, Debug, Default)]
pub struct Room {
    cap: u32,
    /// gap start -> length; neighbours are always joined
    free: BTreeMap<u32, u32>,
    at: HashMap<u64, Place>,
}

impl Room {
    pub fn cap(&self) -> u32 {
        self.cap
    }

    /// The element past the last one taken.
    pub fn end(&self) -> u32 {
        match self.free.iter().next_back() {
            Some((&o, &l)) if o + l == self.cap => o,
            _ => self.cap,
        }
    }

    /// `more` free elements at the end.
    fn grow(&mut self, more: u32) {
        if more > 0 {
            let at = self.cap;
            self.cap += more;
            self.give_back(at, more);
        }
    }

    /// Where `key`'s elements start (None: it has none here).
    pub fn off(&self, key: u64) -> Option<u32> {
        self.at.get(&key).map(|p| p.off)
    }

    /// Whether `key`'s place holds the bytes of `stamp`, all `len` elements.
    pub fn holds(&self, key: u64, stamp: u64, len: usize) -> bool {
        self.at.get(&key).is_some_and(|p| stamp != 0 && p.stamp == stamp && p.len as usize == len)
    }

    /// `key`'s place is `to`'s now, its bytes brought to `stamp` by someone else (a sculpt step's patch).
    pub fn rename(&mut self, key: u64, to: u64, stamp: u64) {
        if let Some(mut p) = self.at.remove(&key) {
            p.stamp = stamp;
            self.at.insert(to, p);
        }
    }

    /// `key`'s bytes in the buffer are `stamp`'s (0: of no mesh, a shutter time's).
    pub fn set_stamp(&mut self, key: u64, stamp: u64) {
        if let Some(p) = self.at.get_mut(&key) {
            p.stamp = stamp;
        }
    }

    fn give_back(&mut self, off: u32, len: u32) {
        let (mut off, mut len) = (off, len);
        if let Some((&o, &l)) = self.free.range(..off).next_back() {
            if o + l == off {
                self.free.remove(&o);
                off = o;
                len += l;
            }
        }
        if let Some(l) = self.free.remove(&(off + len)) {
            len += l;
        }
        self.free.insert(off, len);
    }

    fn take(&mut self, len: u32) -> Option<u32> {
        let (&off, &gap) = self.free.iter().filter(|(_, &l)| l >= len).min_by_key(|(&o, &l)| (l, o))?;
        self.free.remove(&off);
        if gap > len {
            self.free.insert(off + len, gap - len);
        }
        Some(off)
    }

    /// Brings the places to `wants`: what is gone gives its room back, what is new or another length takes a gap. The
    /// keys whose bytes must be written; None when something doesn't fit (then `lay_out` has to follow).
    pub fn sync(&mut self, wants: &[Want]) -> Option<Vec<u64>> {
        let by_key: HashMap<u64, u32> = wants.iter().map(|w| (w.key, w.len)).collect();
        let gone: Vec<u64> =
            self.at.iter().filter(|(k, p)| by_key.get(k) != Some(&p.len)).map(|(&k, _)| k).collect();
        for k in gone {
            if let Some(p) = self.at.remove(&k) {
                self.give_back(p.off, p.len);
            }
        }
        let mut write = Vec::new();
        for w in wants.iter().filter(|w| w.len > 0) {
            match self.at.get_mut(&w.key) {
                Some(p) if p.stamp == w.stamp => continue,
                Some(p) => p.stamp = w.stamp,
                None => {
                    let off = self.take(w.len)?;
                    self.at.insert(w.key, Place { off, len: w.len, stamp: w.stamp });
                }
            }
            write.push(w.key);
        }
        Some(write)
    }

    /// The places of `now`'s meshes that held the same bytes before, here: what goes over from the old buffer.
    pub fn moves_to(&self, now: &Room) -> Vec<Move> {
        let mut out: Vec<Move> = now
            .at
            .iter()
            .filter_map(|(k, n)| {
                let w = self.at.get(k).filter(|w| w.stamp == n.stamp && w.len == n.len && w.stamp != 0)?;
                Some(Move { key: *k, from: w.off, to: n.off, len: n.len })
            })
            .collect();
        out.sort_unstable_by_key(|m| m.to);
        out
    }

    /// Every mesh packed from the start, in order, in a buffer of `cap` elements (at least their sum).
    pub fn lay_out(&mut self, wants: &[Want], cap: u32) -> Vec<u64> {
        self.at.clear();
        self.free.clear();
        let mut off = 0u32;
        let mut write = Vec::new();
        for w in wants.iter().filter(|w| w.len > 0) {
            self.at.insert(w.key, Place { off, len: w.len, stamp: w.stamp });
            off += w.len;
            write.push(w.key);
        }
        self.cap = cap.max(off);
        if self.cap > off {
            self.free.insert(off, self.cap - off);
        }
        write
    }
}

/// Elements of the old buffer that go to a place in the new one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    pub key: u64,
    pub from: u32,
    pub to: u32,
    pub len: u32,
}

// ---- what a mesh holds ----

/// The stamps of a mesh's bytes: its triangles (vertices and indices), its second UV set, its strands. 0 = none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stamp {
    pub mesh: u64,
    pub uv1: u64,
    pub curves: u64,
    /// the pose its strands lie in (strand_ride.rs; 0: as they were sent)
    pub pose: u64,
}

#[derive(Default)]
struct Resent {
    /// (`array_hash`)
    uv1: Option<([u64; 2], u64)>,
    /// strand_rows.rs `Facts::hash`
    curves: Option<([u64; 2], u64)>,
}

/// Every mesh's stamp. Meshes of the same triangles, bit for bit, have the same one: they share their place in the
/// buffers and their BLAS (a duplicate, an item made again by an undo, one shape in two materials). A new mesh
/// (`rt_set_mesh`) starts without its second UVs and strands, which the host sends after it: what it had is held until
/// then, so the same ones sent again keep their stamp.
pub struct Stamps {
    last: u64,
    of: HashMap<u64, Stamp>,
    resent: HashMap<u64, Resent>,
    /// a `mesh` stamp -> the meshes that have it
    users: HashMap<u64, Vec<u64>>,
    /// the shapes to compare a new mesh with: the number of their bytes (`shape_hash`) -> their stamp, and back. The bytes
    /// themselves are on the card alone: 128 bits tell them apart, as strands (strand_rows.rs `Facts::hash`)
    by_hash: HashMap<[u64; 2], u64>,
    hash_of: HashMap<u64, [u64; 2]>,
    /// the same of each mesh's second UVs
    uv1_hash: HashMap<u64, [u64; 2]>,
    /// the stamps left without a mesh since the last upload, their shapes still known (the host takes the mesh out before
    /// or after it sends the one that stands for it: two items of one shape become one mesh with two places)
    idle: Vec<u64>,
}

fn same_shape(a: &MeshCpu, b: &MeshCpu) -> bool {
    fn same<T: bytemuck::Pod>(a: &Held<T>, b: &Held<T>) -> bool {
        a.len() == b.len() && matches!((a.all(), b.all()), (Some(x), Some(y)) if same_bytes(x, y))
    }
    same(&a.indices, &b.indices) && same(&a.vertices, &b.vertices)
}

/// The number of some arrays' bytes, 8 at a time, in two sums that share nothing.
fn array_hash(parts: &[&[u8]]) -> [u64; 2] {
    let (mut a, mut b) = (parts.len() as u64, !(parts.len() as u64));
    let mut add = |w: u64| {
        a = (a.rotate_left(23) ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        b = (b ^ w).wrapping_mul(0xD6E8_FEB8_6659_FD93).rotate_left(32);
    };
    for part in parts {
        add(part.len() as u64);
        let mut words = part.chunks_exact(8);
        for c in &mut words {
            add(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        }
        let rest = words.remainder();
        if !rest.is_empty() {
            let mut w = [0u8; 8];
            w[..rest.len()].copy_from_slice(rest);
            add(u64::from_le_bytes(w));
        }
    }
    [a ^ (a >> 32), b ^ (b >> 29)]
}

/// A stamp made of the bytes themselves (never 0), for arrays that are told apart by nothing else: the same bytes, the same
/// place.
pub fn stamp_of_bytes(bytes: &[u8]) -> u64 {
    let [a, b] = array_hash(&[bytes]);
    (a ^ b.rotate_left(29)).max(1)
}

/// The number of a mesh's triangles (both arrays are here).
fn shape_hash(m: &MeshCpu) -> [u64; 2] {
    let (v, i) = (m.vertices.all().unwrap_or(&[]), m.indices.all().unwrap_or(&[]));
    array_hash(&[bytemuck::cast_slice(v), bytemuck::cast_slice(i)])
}

/// The stamp of the triangle an empty scene holds.
const PLACEHOLDER_STAMP: u64 = 1;

impl Default for Stamps {
    fn default() -> Self {
        Self {
            last: PLACEHOLDER_STAMP,
            of: HashMap::new(),
            resent: HashMap::new(),
            users: HashMap::new(),
            by_hash: HashMap::new(),
            hash_of: HashMap::new(),
            uv1_hash: HashMap::new(),
            idle: Vec::new(),
        }
    }
}

pub fn same_bytes<T: bytemuck::Pod>(a: &[T], b: &[T]) -> bool {
    bytemuck::cast_slice::<T, u8>(a) == bytemuck::cast_slice::<T, u8>(b)
}

impl Stamps {
    /// A number no mesh had before.
    pub fn fresh(&mut self) -> u64 {
        self.last += 1;
        self.last
    }

    pub fn of(&self, id: u64) -> Stamp {
        self.of.get(&id).copied().unwrap_or_default()
    }

    /// Whether another mesh has the same triangles (and so the same place in the buffers).
    pub fn shared(&self, id: u64) -> bool {
        self.users.get(&self.of(id).mesh).is_some_and(|u| u.len() > 1)
    }

    /// Whether a mesh has these triangles now.
    pub fn in_use(&self, stamp: u64) -> bool {
        self.users.contains_key(&stamp)
    }

    fn join(&mut self, id: u64, stamp: u64) {
        self.users.entry(stamp).or_default().push(id);
    }

    /// `id` has the triangles of its stamp no more.
    fn leave(&mut self, id: u64) {
        let stamp = self.of(id).mesh;
        if let Some(u) = self.users.get_mut(&stamp) {
            u.retain(|x| *x != id);
            if u.is_empty() {
                self.users.remove(&stamp);
                self.idle.push(stamp);
            }
        }
    }

    /// The mesh `id` is `new` now, `meshes` as they were before; `curves` is the number of the strands it had
    /// (`Facts::hash`), None when they stay as they are. Its second UVs are sent again after it.
    /// Whether its triangles are the same.
    pub fn mesh_set(
        &mut self,
        id: u64,
        meshes: &HashMap<u64, MeshCpu>,
        new: &MeshCpu,
        curves: Option<[u64; 2]>,
    ) -> bool {
        let was = self.of(id);
        // (strands have no triangles to share)
        // (nor has one that is blank yet: another as large is another clay)
        let hash = (!new.vertices.is_empty() && !new.indices.is_empty() && !new.blank()).then(|| shape_hash(new));
        // one changed in place since it was sent has no number, but is here still (or is another one)
        let same = match (self.hash_of.get(&was.mesh), hash) {
            (Some(o), Some(n)) => *o == n,
            _ => meshes.get(&id).is_some_and(|o| same_shape(o, new)),
        };
        let uv1 = self.uv1_hash.remove(&id);
        let mesh = if same && was.mesh != 0 {
            was.mesh
        } else {
            self.leave(id);
            let stamp = match hash.and_then(|h| self.by_hash.get(&h).copied()) {
                Some(s) => s,
                None => {
                    let s = self.fresh();
                    if let Some(h) = hash {
                        self.by_hash.insert(h, s);
                        self.hash_of.insert(s, h);
                    }
                    s
                }
            };
            self.join(id, stamp);
            stamp
        };
        if uv1.is_some() || curves.is_some() {
            let r = self.resent.entry(id).or_default();
            if let Some(u) = uv1 {
                r.uv1 = Some((u, was.uv1));
            }
            if let Some(c) = curves {
                r.curves = Some((c, was.curves));
            }
        }
        let (curves, pose) = if curves.is_some() { (0, 0) } else { (was.curves, was.pose) };
        self.of.insert(id, Stamp { mesh, uv1: 0, curves, pose });
        same
    }

    /// The triangles changed in place (a sculpt step, tubes made or freed).
    pub fn mesh_moved(&mut self, id: u64) {
        self.leave(id);
        let s = self.fresh();
        self.join(id, s);
        self.of.entry(id).or_default().mesh = s;
    }

    /// The mesh's second UVs (empty: none).
    pub fn uv1_set(&mut self, id: u64, uv1: &[[f32; 2]]) {
        let held = self.resent.get_mut(&id).and_then(|r| r.uv1.take());
        let hash = array_hash(&[bytemuck::cast_slice(uv1)]);
        let s = match held {
            _ if uv1.is_empty() => 0,
            Some((was, s)) if s != 0 && was == hash => s,
            _ => self.fresh(),
        };
        self.uv1_hash.remove(&id);
        if s != 0 {
            self.uv1_hash.insert(id, hash);
        }
        self.of.entry(id).or_default().uv1 = s;
    }

    /// The mesh's strands, by their number (None: none).
    pub fn curves_set(&mut self, id: u64, hash: Option<[u64; 2]>) {
        let held = self.resent.get_mut(&id).and_then(|r| r.curves.take());
        let s = match held {
            _ if hash.is_none() => 0,
            Some((was, s)) if s != 0 && Some(was) == hash => s,
            _ => self.fresh(),
        };
        let of = self.of.entry(id).or_default();
        (of.curves, of.pose) = (s, 0);
    }

    /// The mesh's strands are laid in a pose (`rides`), or lie as they were sent. The pose's number.
    pub fn posed(&mut self, id: u64, rides: bool) -> u64 {
        let pose = if rides { self.fresh() } else { 0 };
        self.of.entry(id).or_default().pose = pose;
        pose
    }

    /// The mesh is taken out.
    pub fn removed(&mut self, id: u64) {
        self.leave(id);
        self.of.remove(&id);
        self.resent.remove(&id);
        self.uv1_hash.remove(&id);
    }

    /// Everything the host had to send is in: what was held for comparing goes.
    pub fn settled(&mut self) {
        self.resent.clear();
        for s in std::mem::take(&mut self.idle) {
            if self.users.contains_key(&s) {
                continue;
            }
            let Some(h) = self.hash_of.remove(&s) else { continue };
            if self.by_hash.get(&h) == Some(&s) {
                self.by_hash.remove(&h);
            }
        }
    }
}

/// Where a mesh's `len` elements of `stamp` lie in the vertex or index buffer: in its shape's place, or in its own.
pub fn lies(room: &Room, id: u64, stamp: u64, len: usize) -> Option<u32> {
    [stamp, OWN | id].into_iter().find(|&key| room.holds(key, stamp, len)).and_then(|key| room.off(key))
}

// ---- the scene's ranges ----

/// One mesh's slices of the geometry buffers, in instance order (by mesh id).
#[derive(Clone, Copy, Debug)]
pub struct MeshRange {
    pub mesh_id: u64,
    pub v_off: u32,
    pub v_cnt: u32,
    pub i_off: u32,
    pub tri_cnt: u32,
    pub uv1_off_plus_1: u32,
    pub opaque: bool,
    pub ray_mask: u8,
    pub mat_id: u32,
    pub obj_id: u32,
    pub disp_col: [f32; 3],
    /// Hair / curves (object id tag).
    pub hair: bool,
    /// Curves / points carrying authored per-curve or per-point colour (INST_FLAG_PRIM_COLOR).
    pub prim_color: bool,
    /// A curves mesh's strands in gCvSegments: raster draws them as ribbons, whatever the path tracer traces.
    pub strands: Option<StrandRange>,
    /// LUNA-NEXT rank 5: the path tracer traces this mesh's analytic segments instead of its tubes (None = tubes).
    pub curve: Option<CurveRange>,
    /// What its triangles hold, and its strands (Stamps).
    pub stamp: Stamp,
    /// The key of its vertices' and indices' place (SceneGeometry::place_of).
    pub place: u64,
    /// Its instances in gInstances and the TLAS, one a transform: the first slot, and how many.
    pub inst_off: u32,
    pub inst_cnt: u32,
}

/// The mark of an object id in the id passes (common.slang SHOWN_OBJECT); without it the id is an item's number.
pub const SHOWN_OBJECT: u32 = 0x8000_0000;

/// Every instance that is an item of its own (`items`: the object ids of the meshes that items of one shape share), in a
/// fixed order (by mesh id, then place in the mesh), the same on every device: (object id, place in it). An item's number
/// in the id passes (`number_ids`) is its place in this list.
pub fn shown_items<'a>(ranges: &'a [MeshRange], items: &'a HashSet<u32>) -> impl Iterator<Item = (u32, u32)> + 'a {
    let object = |r: &MeshRange| r.obj_id & OBJECT_ID_MASK;
    ranges.iter().filter(move |r| items.contains(&object(r))).flat_map(move |r| (0..r.inst_cnt).map(move |j| (object(r), j)))
}

/// The id passes as the card wrote them (common.slang shownId: an object id, or an item's slot in gInstances, which each
/// device lays out its own way) with the items' numbers instead of their slots. `slots`: how many there are; `first`:
/// sample 0's pass (x = the id, all bits set for none); `ranks`: the cryptomatte passes (x and z = the id + 1, 0 for none).
pub fn number_ids<'a>(ranges: &[MeshRange], items: &HashSet<u32>, slots: u32, first: Option<&mut [f32]>, ranks: impl Iterator<Item = &'a mut [f32]>) {
    if items.is_empty() {
        return;
    }
    let mut numbers = vec![u32::MAX; slots as usize];
    let shared = ranges.iter().filter(|r| items.contains(&(r.obj_id & OBJECT_ID_MASK)));
    for (n, slot) in shared.flat_map(|r| r.inst_off..r.inst_off + r.inst_cnt).enumerate() {
        if let Some(at) = numbers.get_mut(slot as usize) {
            *at = n as u32;
        }
    }
    let number = |id: u32| if id & SHOWN_OBJECT != 0 { id } else { numbers.get(id as usize).copied().unwrap_or(u32::MAX) };
    for px in first.into_iter().flat_map(|p| p.chunks_exact_mut(4)) {
        px[0] = f32::from_bits(number(px[0].to_bits()));
    }
    for px in ranks.flat_map(|p| p.chunks_exact_mut(4)) {
        for c in [0, 2] {
            // (none: 0 - 1 has the mark, and + 1 is 0 again)
            px[c] = f32::from_bits(number(px[c].to_bits().wrapping_sub(1)).wrapping_add(1));
        }
    }
}

impl MeshRange {
    /// `GpuInstance::display_color[3]`: a curves instance's first row in gCvSegments (common.slang
    /// instCurveBase), as bits; 1.0 for any other mesh.
    pub fn strand_base(&self) -> f32 {
        self.strands.map_or(1.0, |s| f32::from_bits(s.seg_off))
    }

    /// Its triangles where they lie, as its tree is built from them.
    pub fn traced(&self, vertex_bda: u64, index_bda: u64) -> crate::accel::BlasInput {
        crate::accel::BlasInput::Triangles {
            vertex_bda,
            index_bda,
            vertex_offset: self.v_off,
            vertex_count: self.v_cnt,
            index_offset: self.i_off,
            triangle_count: self.tri_cnt,
            opaque: self.opaque,
        }
    }

    /// What its BLAS is built from.
    pub fn blas_key(&self) -> BlasKey {
        blas_key(self.mesh_id, self.place, self.stamp, self.opaque, self.curve.map(|c| c.path))
    }
}

/// A curves mesh's segments in gCvSegments.
#[derive(Clone, Copy, Debug)]
pub struct StrandRange {
    /// first row (the instance's displayColor.w), and how many: strand_rows.rs
    pub seg_off: u32,
    pub rows: u32,
    pub seg_cnt: u32,
    /// straight ribbon pieces a segment (curves.rs ribbon_steps)
    pub steps: u32,
    pub shape: crate::curves::StrandShape,
}

/// What a curves mesh's BLAS of segments is built from (curves.rs traced, build_input).
#[derive(Clone, Copy, Debug)]
pub struct CurveRange {
    pub path: CurvePath,
    /// how many segments (= BLAS primitives)
    pub seg_cnt: u32,
}

/// What a BLAS was built from: the same key, the same BLAS, one for all the meshes that have it (it holds the geometry
/// itself: which material the mesh wears is not part of it).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlasKey {
    /// the place of its vertices (MeshRange::place), or the mesh's own when it is a BLAS of segments
    pub place: u64,
    /// the triangles' stamp, or the strands' when it is a BLAS of segments
    pub stamp: u64,
    pub opaque: bool,
    /// 0 = triangles, else the curve path
    pub path: u8,
}

fn blas_key(mesh_id: u64, place: u64, s: Stamp, opaque: bool, path: Option<CurvePath>) -> BlasKey {
    match path {
        // strands have no cut-out: their BLAS is the same for any opaque flag
        Some(p) => BlasKey { place: OWN | mesh_id, stamp: if s.pose != 0 { s.pose } else { s.curves }, opaque: true, path: 1 + p as u8 },
        None => BlasKey { place, stamp: s.mesh, opaque, path: 0 },
    }
}

/// The meshes as the host sent them.
pub struct Scene<'a> {
    pub meshes: &'a HashMap<u64, MeshCpu>,
    pub uv1: &'a HashMap<u64, Held<[f32; 2]>>,
    pub curves: &'a HashMap<u64, Groom>,
    pub prim_color: &'a HashSet<u64>,
    pub stamps: &'a Stamps,
    /// the meshes whose vertices are written in place (sculpted, or moved over the shutter)
    pub written: &'a HashSet<u64>,
    pub caps: CurveCaps,
    pub forced: Option<CurvePath>,
}

/// How a curves mesh's strands lie in the buffers, kept while its strands are the same.
#[derive(Clone, Copy, Debug)]
struct Strands {
    stamp: u64,
    path: CurvePath,
    rows: u32,
    seg_cnt: u32,
    steps: u32,
    shape: crate::curves::StrandShape,
}

/// The key of the triangle an empty scene holds (Vulkan needs a buffer and a TLAS with something in it).
const PLACEHOLDER: u64 = u64::MAX;
/// A place no other mesh may share, by its mesh's id (a shared one goes by its stamp).
const OWN: u64 = 1 << 63;
const PLACEHOLDER_INDICES: [u32; 3] = [0, 1, 2];

fn placeholder_vertices() -> [GpuVertex; 3] {
    [GpuVertex::at([0.0, -1e6, 0.0]), GpuVertex::at([1e-4, -1e6, 0.0]), GpuVertex::at([0.0, -1e6, 1e-4])]
}

/// What one edit changes in the buffers.
#[derive(Debug, Default)]
pub struct Change {
    /// the meshes drawn, in order
    ids: Vec<u64>,
    wants: [Vec<Want>; STREAMS],
    /// per buffer: the keys to write
    pub write: [Vec<u64>; STREAMS],
    /// per buffer: it is full (`lay_out` it)
    pub full: [bool; STREAMS],
    /// per buffer: the places as they were before this edit, which the buffer still holds
    pub was: [Room; STREAMS],
}

impl Change {
    /// The elements a buffer must hold.
    pub fn need(&self, s: Stream) -> u64 {
        self.wants[s as usize].iter().map(|w| w.len as u64).sum()
    }

    /// The stamp of what `key` must hold in a buffer (0: nothing).
    pub fn stamp(&self, s: Stream, key: u64) -> u64 {
        self.wants[s as usize].iter().find(|w| w.key == key).map_or(0, |w| w.stamp)
    }
}

/// The places of every mesh in every buffer.
#[derive(Debug, Default)]
pub struct SceneGeometry {
    pub rooms: [Room; STREAMS],
    /// The instances' slots in gInstances: a mesh keeps its own while it has as many places, so an added or deleted
    /// one moves no other. The TLAS has an instance a slot, an inactive one (no BLAS) where a slot is free: the
    /// shaders find an instance by its index in the TLAS.
    slots: Room,
    strands: HashMap<u64, Strands>,
    /// Each drawn mesh's place in the vertex and index buffers: the stamp of its triangles, so meshes of one shape
    /// share it, but its own for one whose vertices are written in place or masked (a mask lies where the vertices do)
    /// while another has the same shape. And a mesh that has each place.
    place_of: HashMap<u64, u64>,
    owner: HashMap<u64, u64>,
}

impl SceneGeometry {
    /// How many slots gInstances and the TLAS have (the empty scene's placeholder takes one).
    pub fn slot_count(&self, placeholder: bool) -> u32 {
        self.slots.end().max(placeholder as u32)
    }

    fn sync_slots(&mut self, scene: &Scene, ids: &[u64]) {
        let wants: Vec<Want> =
            ids.iter().map(|&id| Want { key: id, len: scene.meshes[&id].transforms.len() as u32, stamp: 0 }).collect();
        let need: u32 = wants.iter().map(|w| w.len).sum();
        // more than half of them free (most of a big scene deleted): numbered again from the start
        if self.slots.end() > 2 * need + 1024 {
            self.slots.lay_out(&wants, need);
        } else if self.slots.sync(&wants).is_none() {
            self.slots.grow(need);
            self.slots.sync(&wants);
        }
    }

    /// Brings the places to the scene as it is now.
    pub fn sync(&mut self, scene: &Scene) -> Change {
        let mut c = Change::default();
        c.ids = scene
            .meshes
            .iter()
            .filter(|(id, m)| {
                let empty = !scene.curves.contains_key(id) && (m.vertices.is_empty() || m.indices.len() < 3);
                !(empty || m.transforms.is_empty() || m.ray_mask == 0)
            })
            .map(|(&id, _)| id)
            .collect();
        c.ids.sort_unstable();
        self.sync_slots(scene, &c.ids);
        self.strands.retain(|id, _| scene.curves.contains_key(id));
        self.place_of.clear();
        self.owner.clear();
        for &id in &c.ids {
            let m = &scene.meshes[&id];
            let s = scene.stamps.of(id);
            let own = scene.stamps.shared(id) && (!m.mask_shade.is_empty() || scene.written.contains(&id));
            let place = if own { OWN | id } else { s.mesh };
            self.place_of.insert(id, place);
            let before = self.owner.get(&place).copied();
            // (the one that has its triangles here, if any has: they are written from it)
            if before.map_or(true, |o| scene.meshes[&o].away()) {
                self.owner.insert(place, id);
            }
            if before.is_none() {
                for (stream, len) in [(Stream::Vertices, m.vertices.len()), (Stream::Indices, m.indices.len())] {
                    c.wants[stream as usize].push(Want { key: place, len: len as u32, stamp: s.mesh });
                }
            }
            let mut want = |stream: Stream, len: usize, stamp: u64| {
                c.wants[stream as usize].push(Want { key: id, len: len as u32, stamp });
            };
            if let Some(u) = scene.uv1.get(&id).filter(|u| u.len() == m.vertices.len()) {
                want(Stream::Uv1, u.len(), s.uv1);
            }
            if let Some(groom) = scene.curves.get(&id) {
                // (strands laid on the card are traced as they lie in gCvSegments, a primitive each, never cut into pieces)
                let rides = s.pose != 0;
                let held = self.strands.get(&id).copied().filter(|h| h.stamp == s.curves && !(rides && h.path == CurvePath::Lss));
                let h = held.unwrap_or_else(|| {
                    let path = match choose_curve_path(groom.facts.segs, groom.facts.ribbon, scene.caps, scene.forced) {
                        CurvePath::Lss if rides => CurvePath::Analytic,
                        p => p,
                    };
                    let f = groom.sent.as_ref().map_or(groom.facts, |sent| laid(sent, path).facts);
                    Strands { stamp: s.curves, path, rows: f.rows, seg_cnt: f.segs, steps: f.steps, shape: f.shape }
                });
                self.strands.insert(id, h);
                want(Stream::Segments, h.rows as usize, s.curves);
            }
        }
        // strands no picture shows now stay where they are: nobody else has them
        for (&id, h) in self.strands.iter().filter(|(id, _)| !self.place_of.contains_key(id)) {
            if h.stamp == scene.stamps.of(id).curves && self.rooms[Stream::Segments as usize].off(id).is_some() {
                c.wants[Stream::Segments as usize].push(Want { key: id, len: h.rows, stamp: h.stamp });
            }
        }
        c.wants[Stream::Segments as usize].sort_unstable_by_key(|w| w.key);
        // a scene with nothing in it, or of strands alone, still gets a triangle: drawn and traced by nothing
        if c.need(Stream::Vertices) == 0 && (scene.caps.ray_tracing || !c.ids.is_empty()) {
            for s in [Stream::Vertices, Stream::Indices] {
                c.wants[s as usize].push(Want { key: PLACEHOLDER, len: 3, stamp: PLACEHOLDER_STAMP });
            }
        }
        // triangles and second UVs no picture shows now, which the card alone has: they stay too
        let mut hidden: Vec<u64> = scene.meshes.keys().filter(|id| !self.place_of.contains_key(id)).copied().collect();
        hidden.sort_unstable();
        for id in hidden {
            let (m, s) = (&scene.meshes[&id], scene.stamps.of(id));
            if let Some(u) = scene.uv1.get(&id).filter(|u| u.away()) {
                c.wants[Stream::Uv1 as usize].push(Want { key: id, len: u.len() as u32, stamp: s.uv1 });
            }
            if !m.away() || self.owner.contains_key(&s.mesh) {
                continue;
            }
            let here = |key| self.rooms[Stream::Vertices as usize].holds(key, s.mesh, m.vertices.len());
            let place = if here(OWN | id) && !here(s.mesh) { OWN | id } else { s.mesh };
            self.owner.insert(place, id);
            for (stream, len) in [(Stream::Vertices, m.vertices.len()), (Stream::Indices, m.indices.len())] {
                c.wants[stream as usize].push(Want { key: place, len: len as u32, stamp: s.mesh });
            }
        }
        for s in Stream::ALL {
            let k = s as usize;
            c.was[k] = self.rooms[k].clone();
            match self.rooms[k].sync(&c.wants[k]) {
                Some(w) => c.write[k] = w,
                None => c.full[k] = true,
            }
        }
        c
    }

    /// The meshes whose triangles (`Stream::Vertices`), and those whose second UVs (`Stream::Uv1`), this edit has to write
    /// and nobody has here. They are read back from where the buffers held them (`Change::was`) before anything is
    /// written: the room they leave may be taken.
    pub fn away(&self, scene: &Scene, c: &Change) -> Vec<(Stream, u64)> {
        let mut out: Vec<(Stream, u64)> = Vec::new();
        for s in [Stream::Vertices, Stream::Indices, Stream::Uv1] {
            let k = s as usize;
            // a buffer laid out again takes over what lies in it under the same key
            let anew = c.wants[k].iter().filter(|w| c.full[k] && !c.was[k].holds(w.key, w.stamp, w.len as usize)).map(|w| w.key);
            for key in anew.chain(c.write[k].iter().copied()).filter(|&key| key != PLACEHOLDER) {
                if s == Stream::Uv1 {
                    if scene.uv1[&key].away() {
                        out.push((Stream::Uv1, key));
                    }
                } else if scene.meshes.get(&self.owner[&key]).is_some_and(|m| m.away() && !m.blank()) {
                    out.push((Stream::Vertices, self.owner[&key]));
                }
            }
        }
        out.sort_unstable_by_key(|&(s, id)| (s as usize, id));
        out.dedup();
        out
    }

    /// Lays one buffer out from its start, `cap` elements long: a new one. What goes over from the old one, which `held`
    /// says is still there; the rest is to be written.
    pub fn lay_out(&mut self, s: Stream, cap: u32, held: bool, c: &mut Change) -> Vec<Move> {
        let k = s as usize;
        c.write[k] = self.rooms[k].lay_out(&c.wants[k], cap);
        c.full[k] = false;
        if !held {
            return Vec::new();
        }
        let moves = c.was[k].moves_to(&self.rooms[k]);
        let there: HashSet<u64> = moves.iter().map(|m| m.key).collect();
        c.write[k].retain(|key| !there.contains(key));
        moves
    }

    /// How the strands of `id` lie in gCvSegments: their first row, how many, and whether they are as they were sent
    /// (else their pieces, curves.rs `traced`).
    pub fn strand_rows(&self, id: u64) -> Option<(u32, u32, bool)> {
        let (h, off) = (self.strands.get(&id)?, self.rooms[Stream::Segments as usize].off(id)?);
        Some((off, h.rows, h.path != CurvePath::Lss))
    }

    /// Triangles and segments of the drawn meshes whose BLAS `has` says is not there yet.
    pub fn primitives_without(&self, scene: &Scene, c: &Change, has: impl Fn(&BlasKey) -> bool) -> u64 {
        let mut seen = HashSet::new();
        c.ids
            .iter()
            .filter(|&&id| {
                let k = self.blas_key_of(scene, id);
                !has(&k) && seen.insert(k)
            })
            .map(|id| {
                let segs = self.strands.get(id).map_or(0, |h| h.seg_cnt as u64);
                (scene.meshes[id].indices.len() / 3) as u64 + segs
            })
            .sum()
    }

    fn blas_key_of(&self, scene: &Scene, id: u64) -> BlasKey {
        let path = self.strands.get(&id).map(|h| h.path).filter(|p| *p != CurvePath::Tubes);
        blas_key(id, self.place_of.get(&id).copied().unwrap_or(OWN | id), scene.stamps.of(id), scene.meshes[&id].opaque, path)
    }

    /// The BLAS keys of the drawn meshes: any other BLAS is of no use now.
    pub fn blas_keys(&self, scene: &Scene, c: &Change) -> HashSet<BlasKey> {
        c.ids.iter().map(|&id| self.blas_key_of(scene, id)).collect()
    }

    /// The drawn meshes' ranges (every buffer laid out), and whether they are the empty scene's placeholder.
    pub fn ranges(&self, scene: &Scene, c: &Change) -> (Vec<MeshRange>, bool) {
        let off = |s: Stream, id: u64| self.rooms[s as usize].off(id);
        let mut out: Vec<MeshRange> = Vec::with_capacity(c.ids.len());
        for &id in &c.ids {
            let m = &scene.meshes[&id];
            let h = self.strands.get(&id);
            let place = self.place_of.get(&id).copied().unwrap_or(OWN | id);
            out.push(MeshRange {
                mesh_id: id,
                v_off: off(Stream::Vertices, place).unwrap_or(0),
                v_cnt: m.vertices.len() as u32,
                i_off: off(Stream::Indices, place).unwrap_or(0),
                tri_cnt: (m.indices.len() / 3) as u32,
                uv1_off_plus_1: off(Stream::Uv1, id).map_or(0, |o| o + 1),
                opaque: m.opaque,
                ray_mask: m.ray_mask,
                mat_id: m.material_id,
                obj_id: m.object_id,
                disp_col: m.display_color,
                hair: (m.object_id & OBJECT_TAG_HAIR) != 0,
                prim_color: scene.prim_color.contains(&id),
                strands: h.map(|h| StrandRange {
                    seg_off: off(Stream::Segments, id).unwrap_or(0),
                    rows: h.rows,
                    seg_cnt: h.seg_cnt,
                    steps: h.steps,
                    shape: h.shape,
                }),
                curve: h.filter(|h| h.path != CurvePath::Tubes).map(|h| CurveRange {
                    path: h.path,
                    seg_cnt: h.seg_cnt,
                }),
                stamp: scene.stamps.of(id),
                place,
                inst_off: self.slots.off(id).unwrap_or(0),
                inst_cnt: m.transforms.len() as u32,
            });
        }
        let placeholder = out.is_empty() && scene.caps.ray_tracing;
        if placeholder {
            out.push(MeshRange {
                mesh_id: 0,
                v_off: off(Stream::Vertices, PLACEHOLDER).unwrap_or(0),
                v_cnt: 3,
                i_off: off(Stream::Indices, PLACEHOLDER).unwrap_or(0),
                tri_cnt: 1,
                uv1_off_plus_1: 0,
                opaque: true,
                ray_mask: 0x03,
                mat_id: 0,
                obj_id: 0,
                disp_col: [0.5, 0.5, 0.5],
                hair: false,
                prim_color: false,
                strands: None,
                curve: None,
                stamp: Stamp { mesh: PLACEHOLDER_STAMP, ..Stamp::default() },
                place: PLACEHOLDER,
                inst_off: 0,
                inst_cnt: 1,
            });
        }
        (out, placeholder)
    }

    /// Where one written key's zeros go in the buffer, and how many bytes; None: it has bytes of its own (`bytes`).
    pub fn blank(&self, scene: &Scene, s: Stream, key: u64) -> Option<(u64, u64)> {
        if key == PLACEHOLDER || !matches!(s, Stream::Vertices | Stream::Indices) {
            return None;
        }
        let m = scene.meshes.get(self.owner.get(&key)?).filter(|m| m.blank())?;
        let len = if s == Stream::Vertices { m.vertices.len() } else { m.indices.len() };
        Some((self.rooms[s as usize].off(key)? as u64 * s.unit(), len as u64 * s.unit()))
    }

    /// The bytes of one written key, and where they go in the buffer.
    pub fn bytes<'a>(&self, scene: &Scene<'a>, s: Stream, key: u64) -> (u64, Cow<'a, [u8]>) {
        let at = self.rooms[s as usize].off(key).unwrap_or(0) as u64 * s.unit();
        if key == PLACEHOLDER {
            let b: Vec<u8> = match s {
                Stream::Vertices => bytemuck::cast_slice(&placeholder_vertices()).to_vec(),
                _ => bytemuck::cast_slice(&PLACEHOLDER_INDICES).to_vec(),
            };
            return (at, Cow::Owned(b));
        }
        let b: Cow<'a, [u8]> = match s {
            Stream::Vertices => Cow::Borrowed(bytemuck::cast_slice(scene.meshes[&self.owner[&key]].vertices.all().unwrap_or(&[]))),
            Stream::Indices => Cow::Borrowed(bytemuck::cast_slice(scene.meshes[&self.owner[&key]].indices.all().unwrap_or(&[]))),
            Stream::Uv1 => Cow::Borrowed(bytemuck::cast_slice(scene.uv1[&key].all().unwrap_or(&[]))),
            Stream::Segments => {
                let path = self.strands.get(&key).map_or(CurvePath::Tubes, |h| h.path);
                match scene.curves[&key].sent.as_ref().map(|sent| laid(sent, path)) {
                    Some(Cow::Borrowed(l)) => Cow::Borrowed(bytemuck::cast_slice(&l.rows)),
                    Some(Cow::Owned(l)) => Cow::Owned(bytemuck::cast_slice(&l.rows).to_vec()),
                    // (never written again: `lay_out` moves them)
                    None => Cow::Borrowed(&[]),
                }
            }
        };
        (at, b)
    }
}

// ---- the clay masks (raster.rs set_mask) ----

/// A masked mesh's vertices in the vertex buffer, and the number of what its mask holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MaskRun {
    pub off: u32,
    pub len: u32,
    pub stamp: u64,
}

/// From the masks a buffer holds to those it must: the runs to unmask, then the indices in `want` to write.
pub fn mask_changes(held: &[MaskRun], want: &[MaskRun]) -> (Vec<MaskRun>, Vec<usize>) {
    let (was, is): (HashSet<&MaskRun>, HashSet<&MaskRun>) = (held.iter().collect(), want.iter().collect());
    let gone = held.iter().filter(|r| !is.contains(r)).copied().collect();
    (gone, (0..want.len()).filter(|&i| !was.contains(&want[i])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::curves::{input_floats, traced, write_inputs, GpuCurveSegment};
    use crate::strand_rows::{pack, unpack};
    use crate::renderer::{instance_lists, InstanceScene};
    use crate::types::{GpuInstance, GpuMaterial};
    use glam::{Mat4, Vec3};

    /// The mesh a mask or an in-place write shares its vertices with would be drawn wrong.
    const EDITED: f32 = 77.0;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
        fn f(&mut self) -> f32 {
            self.below(2000) as f32 * 0.001 - 1.0
        }
    }

    /// The host's scene as the renderer keeps it, and its buffers as plain bytes.
    struct Model {
        meshes: HashMap<u64, MeshCpu>,
        uv1: HashMap<u64, Held<[f32; 2]>>,
        /// what the host sent, and the sculpt steps since: `meshes` and `uv1` let theirs go
        shapes: HashMap<u64, (Vec<GpuVertex>, Vec<u32>)>,
        uvs: HashMap<u64, Vec<[f32; 2]>>,
        /// (their rows go with the upload, as the renderer's)
        curves: HashMap<u64, Groom>,
        segs: HashMap<u64, Vec<GpuCurveSegment>>,
        prim_color: HashSet<u64>,
        links: HashMap<u64, [u32; 4]>,
        items: HashSet<u32>,
        written_in: HashSet<u64>,
        stamps: Stamps,
        /// gInstances as it was left, and how many rows of it the last upload wrote
        held: Vec<GpuInstance>,
        rows: usize,
        geo: SceneGeometry,
        bufs: [Vec<u8>; STREAMS],
        /// key -> what the BLAS was built from, as bytes (what a build reads off the buffers)
        blases: HashMap<BlasKey, Vec<u8>>,
        /// elements written and BLASes built by the last upload
        written: u64,
        built: usize,
        /// arrays it had to read back first
        fetched: usize,
    }

    fn read<T: bytemuck::Pod>(buf: &[u8], s: Stream, off: u32, len: usize) -> Vec<T> {
        let u = s.unit() as usize;
        assert_eq!(u, std::mem::size_of::<T>());
        buf[off as usize * u..(off as usize + len) * u].chunks_exact(u).map(bytemuck::pod_read_unaligned).collect()
    }

    const CAPS: CurveCaps = CurveCaps { ray_tracing: true, lss: false };

    impl Model {
        fn new() -> Self {
            Model {
                meshes: HashMap::new(),
                uv1: HashMap::new(),
                shapes: HashMap::new(),
                uvs: HashMap::new(),
                curves: HashMap::new(),
                segs: HashMap::new(),
                prim_color: HashSet::new(),
                links: HashMap::new(),
                items: HashSet::new(),
                written_in: HashSet::new(),
                stamps: Stamps::default(),
                held: Vec::new(),
                rows: 0,
                geo: SceneGeometry::default(),
                bufs: Default::default(),
                blases: HashMap::new(),
                written: 0,
                built: 0,
                fetched: 0,
            }
        }

        /// RtRenderer::set_mesh, then the sets the host sends after it.
        fn set(&mut self, id: u64, m: MeshCpu, uv1: Vec<[f32; 2]>, segs: Vec<GpuCurveSegment>) {
            let c = self.curves.remove(&id);
            self.uv1.remove(&id);
            self.uvs.remove(&id);
            self.segs.remove(&id);
            self.stamps.mesh_set(id, &self.meshes, &m, Some(c.map_or([0; 2], |g| g.facts.hash)));
            self.shapes.insert(id, (m.vertices.all().unwrap().to_vec(), m.indices.all().unwrap().to_vec()));
            self.meshes.insert(id, m);
            if !uv1.is_empty() {
                self.stamps.uv1_set(id, &uv1);
                self.uvs.insert(id, uv1.clone());
                self.uv1.insert(id, uv1.into());
            }
            if !segs.is_empty() {
                let rows = pack(&segs);
                self.stamps.curves_set(id, Some(rows.facts.hash));
                self.curves.insert(id, Groom { facts: rows.facts, sent: Some(std::sync::Arc::new(rows)) });
                self.segs.insert(id, segs);
            }
        }

        fn remove(&mut self, id: u64) {
            self.uv1.remove(&id);
            self.uvs.remove(&id);
            self.shapes.remove(&id);
            self.curves.remove(&id);
            self.segs.remove(&id);
            self.links.remove(&id);
            self.stamps.removed(id);
            self.written_in.remove(&id);
            self.meshes.remove(&id);
        }

        /// The mesh as the host has it.
        fn full(&self, id: u64) -> MeshCpu {
            let (v, i) = self.shapes[&id].clone();
            MeshCpu { vertices: v.into(), indices: i.into(), ..self.meshes[&id].clone() }
        }

        /// RtRenderer::mesh_here, off the buffers as `rooms` say they lie.
        fn here(&mut self, id: u64, rooms: &[Room; STREAMS]) {
            let m = self.meshes.get_mut(&id).unwrap();
            if m.away() {
                let at = |s: Stream, len: usize| lies(&rooms[s as usize], id, m.card, len).expect("away, and nowhere");
                let (v, i) = (at(Stream::Vertices, m.vertices.len()), at(Stream::Indices, m.indices.len()));
                assert!(m.vertices.come_back(read(&self.bufs[0], Stream::Vertices, v, m.vertices.len())));
                assert!(m.indices.come_back(read(&self.bufs[1], Stream::Indices, i, m.indices.len())));
            }
        }

        fn uv1_here(&mut self, id: u64, rooms: &[Room; STREAMS]) {
            let (u, room) = (self.uv1.get_mut(&id).unwrap(), &rooms[Stream::Uv1 as usize]);
            if u.away() {
                assert!(room.holds(id, self.stamps.of(id).uv1, u.len()), "away, and nowhere");
                assert!(u.come_back(read(&self.bufs[Stream::Uv1 as usize], Stream::Uv1, room.off(id).unwrap(), u.len())));
            }
        }

        /// RtRenderer::update_mesh_verts of one vertex.
        fn sculpt(&mut self, id: u64, x: f32) {
            let rooms = self.geo.rooms.clone();
            self.here(id, &rooms);
            self.meshes.get_mut(&id).unwrap().vertices.all_mut().unwrap()[0].pos[0] = x;
            self.shapes.get_mut(&id).unwrap().0[0].pos[0] = x;
            self.written_in.insert(id);
            self.stamps.mesh_moved(id);
        }

        /// RtRenderer::place_geometry_anew up to its upload: the buffers are given back, what they alone had is here.
        fn lose_buffers(&mut self) {
            let rooms = std::mem::take(&mut self.geo).rooms;
            let ids: Vec<u64> = self.meshes.keys().copied().collect();
            ids.into_iter().for_each(|id| self.here(id, &rooms));
            let ids: Vec<u64> = self.uv1.keys().copied().collect();
            ids.into_iter().for_each(|id| self.uv1_here(id, &rooms));
            for (id, g) in self.curves.iter_mut() {
                g.sent = Some(std::sync::Arc::new(pack(&self.segs[id])));
            }
            self.bufs = Default::default();
            self.blases.clear();
        }

        /// RtRenderer::let_meshes_go; and nothing is away that lies nowhere.
        fn let_go(&mut self, ranges: &[MeshRange], placeholder: bool) {
            let rooms = &self.geo.rooms;
            for r in ranges.iter().filter(|_| !placeholder) {
                let (id, stamp) = (r.mesh_id, self.stamps.of(r.mesh_id));
                if let Some(u) = self.uv1.get_mut(&id) {
                    assert!(rooms[Stream::Uv1 as usize].holds(id, stamp.uv1, u.len()));
                    u.let_go();
                }
                if !self.written_in.contains(&id) && !self.curves.contains_key(&id) {
                    self.meshes.get_mut(&id).unwrap().let_go(stamp.mesh);
                }
            }
            for (&id, m) in self.meshes.iter().filter(|(_, m)| m.away()) {
                assert!(lies(&rooms[0], id, m.card, m.vertices.len()).is_some() && lies(&rooms[1], id, m.card, m.indices.len()).is_some());
            }
        }

        /// upload_scene_geometry and build_accel, the buffers and BLASes plain bytes.
        fn upload(&mut self, spare: u64) -> (Vec<MeshRange>, bool) {
            self.stamps.settled();
            macro_rules! scene {
                () => {
                    Scene {
                        meshes: &self.meshes,
                        uv1: &self.uv1,
                        curves: &self.curves,
                        prim_color: &self.prim_color,
                        stamps: &self.stamps,
                        written: &self.written_in,
                        caps: CAPS,
                        forced: None,
                    }
                };
            }
            let mut c = self.geo.sync(&scene!());
            let away = self.geo.away(&scene!(), &c);
            self.fetched = away.len();
            for (s, id) in away {
                match s {
                    Stream::Uv1 => self.uv1_here(id, &c.was),
                    _ => self.here(id, &c.was),
                }
            }
            let scene = scene!();
            self.written = 0;
            for s in Stream::ALL {
                let k = s as usize;
                if c.full[k] {
                    let cap = room_for(c.need(s) * s.unit(), spare, 0) / s.unit();
                    // a new buffer holds anything: what isn't written must never be read
                    let old = std::mem::replace(&mut self.bufs[k], vec![0xCD; (cap * s.unit()) as usize]);
                    for m in self.geo.lay_out(s, cap as u32, true, &mut c) {
                        let at = |e: u32| e as usize * s.unit() as usize;
                        self.bufs[k][at(m.to)..at(m.to + m.len)].copy_from_slice(&old[at(m.from)..at(m.from + m.len)]);
                    }
                }
                for &key in &c.write[k] {
                    let (at, b) = self.geo.bytes(&scene, s, key);
                    let want = c.wants[k].iter().find(|w| w.key == key).unwrap().len as u64;
                    assert_eq!(b.len() as u64, want * s.unit(), "written from arrays that are away");
                    self.bufs[k][at as usize..at as usize + b.len()].copy_from_slice(&b);
                    self.written += b.len() as u64;
                }
            }
            let keys = self.geo.blas_keys(&scene, &c);
            let (ranges, placeholder) = self.geo.ranges(&scene, &c);
            for (id, g) in self.curves.iter_mut().filter(|(id, _)| self.geo.strand_rows(**id).is_some()) {
                g.sent = None;
                assert!(self.segs.contains_key(id));
            }
            self.blases.retain(|k, _| keys.contains(k));
            self.built = 0;
            for r in &ranges {
                if !self.blases.contains_key(&r.blas_key()) {
                    let input = self.blas_input(r);
                    self.blases.insert(r.blas_key(), input);
                    self.built += 1;
                }
            }
            let (gpu, _) = self.lists(&ranges, placeholder, &[GpuMaterial::default(); 4]);
            self.rows = crate::mem::changed_runs(&self.held, &gpu).iter().map(|r| r.1).sum();
            self.held = gpu;
            self.let_go(&ranges, placeholder);
            (ranges, placeholder)
        }

        fn slice(&self, s: Stream, off: u32, len: u32) -> &[u8] {
            let u = s.unit() as usize;
            &self.bufs[s as usize][off as usize * u..(off + len) as usize * u]
        }

        /// The positions and indices, or the boxes, a build of this range's BLAS reads, and its opaque flag.
        fn blas_input(&self, r: &MeshRange) -> Vec<u8> {
            if let Some(c) = r.curve {
                let list = traced(&self.segs[&r.mesh_id], c.path);
                assert_eq!(list.len(), c.seg_cnt as usize);
                let at = r.strands.unwrap();
                let rows: Vec<Row> = read(&self.bufs[Stream::Segments as usize], Stream::Segments, at.seg_off, at.rows as usize);
                assert_eq!(unpack(&rows, list.len()), list[..], "the strands of {}", r.mesh_id);
                let mut input = vec![0.0f32; list.len() * input_floats(c.path)];
                write_inputs(&list, c.path, &mut input);
                return bytemuck::cast_slice(&input).to_vec();
            }
            let mut out: Vec<u8> = Vec::new();
            for v in self.slice(Stream::Vertices, r.v_off, r.v_cnt).chunks_exact(32) {
                out.extend_from_slice(&v[..12]);
            }
            out.extend_from_slice(self.slice(Stream::Indices, r.i_off, r.tri_cnt * 3));
            out.push(r.opaque as u8);
            out
        }

        /// gInstances and the rest of `instance_lists`: each BLAS's address is the range it stands for, plus one (an
        /// address of 0 is no instance).
        fn lists(&self, ranges: &[MeshRange], placeholder: bool, mats: &[GpuMaterial]) -> (Vec<GpuInstance>, Lists) {
            let addrs: Vec<u64> = (1..=ranges.len() as u64).collect();
            let slots = self.geo.slot_count(placeholder);
            let scene = InstanceScene { ranges, placeholder, meshes: &self.meshes, materials: mats, links: &self.links, items: &self.items, slots };
            let (gpu, vk, draws) = instance_lists(&scene, Some(&addrs), &|_, _| Default::default());
            assert_eq!((gpu.len(), vk.len()), (slots as usize, slots as usize));
            (gpu, Lists { vk, draws })
        }

        /// The instances in the ranges' order with their TLAS instances and the draws, their slots left out, after
        /// checking the slots: each its own, and nothing where one is free.
        fn instances(&self, ranges: &[MeshRange], placeholder: bool, mats: &[GpuMaterial]) -> (Vec<GpuInstance>, Vec<Vec<u8>>) {
            let (gpu, Lists { vk, draws }) = self.lists(ranges, placeholder, mats);
            let mut taken = vec![false; gpu.len()];
            let (mut rows, mut out) = (Vec::new(), Vec::new());
            for (ri, r) in ranges.iter().enumerate() {
                for slot in r.inst_off as usize..(r.inst_off + r.inst_cnt) as usize {
                    assert!(!std::mem::replace(&mut taken[slot], true), "a slot of its own");
                    rows.push(gpu[slot]);
                    let i = &vk[slot];
                    assert_eq!(i.instance_custom_index_and_mask.low_24(), slot as u32);
                    assert_eq!(unsafe { i.acceleration_structure_reference.device_handle }, ri as u64 + 1);
                    let mut b: Vec<u8> = bytemuck::cast_slice(&i.transform.matrix).to_vec();
                    b.push(i.instance_custom_index_and_mask.high_8());
                    b.push(i.instance_shader_binding_table_record_offset_and_flags.high_8());
                    b.extend(&self.blases[&r.blas_key()]);
                    out.push(b);
                }
            }
            for slot in (0..taken.len()).filter(|&s| !taken[s]) {
                assert_eq!(unsafe { vk[slot].acceleration_structure_reference.device_handle }, 0, "a free slot has no instance");
                assert_eq!(vk[slot].instance_custom_index_and_mask.high_8(), 0);
            }
            let first: HashMap<u32, u64> = ranges.iter().map(|r| (r.inst_off, r.mesh_id)).collect();
            out.extend(draws.iter().map(|d| {
                let mut b = first[&d.first_instance].to_le_bytes().to_vec();
                b.extend([d.object_id, d.instance_count, d.vertex_count, d.kind as u32].iter().flat_map(|x| x.to_le_bytes()));
                b
            }));
            (rows, out)
        }

        /// The same scene sent whole to a new renderer.
        fn fresh(&self) -> Model {
            let mut f = Model::new();
            f.written_in = self.written_in.clone();
            f.prim_color = self.prim_color.clone();
            f.links = self.links.clone();
            for &id in self.meshes.keys() {
                let uv1 = self.uvs.get(&id).cloned().unwrap_or_default();
                f.set(id, self.full(id), uv1, self.segs.get(&id).cloned().unwrap_or_default());
            }
            f
        }

        /// Every mesh's slices, BLAS input, instance and draw equal those of a fresh upload.
        fn check(&self, ranges: &[MeshRange], placeholder: bool, mats: &[GpuMaterial], step: usize) {
            let mut f = self.fresh();
            let (fr, fp) = f.upload(0);
            assert_eq!((ranges.len(), placeholder), (fr.len(), fp), "step {step}");
            for (a, b) in ranges.iter().zip(&fr) {
                assert_eq!((a.mesh_id, a.v_cnt, a.tri_cnt), (b.mesh_id, b.v_cnt, b.tri_cnt), "step {step}");
                assert_eq!(self.slice(Stream::Vertices, a.v_off, a.v_cnt), f.slice(Stream::Vertices, b.v_off, b.v_cnt), "step {step}: vertices of {}", a.mesh_id);
                assert_eq!(self.slice(Stream::Indices, a.i_off, a.tri_cnt * 3), f.slice(Stream::Indices, b.i_off, b.tri_cnt * 3), "step {step}: indices of {}", a.mesh_id);
                assert_eq!(a.uv1_off_plus_1 == 0, b.uv1_off_plus_1 == 0, "step {step}");
                if a.uv1_off_plus_1 != 0 {
                    assert_eq!(self.slice(Stream::Uv1, a.uv1_off_plus_1 - 1, a.v_cnt), f.slice(Stream::Uv1, b.uv1_off_plus_1 - 1, b.v_cnt), "step {step}: uv1 of {}", a.mesh_id);
                }
                assert_eq!(a.strands.is_some(), b.strands.is_some());
                if let (Some(x), Some(y)) = (a.strands, b.strands) {
                    assert_eq!((x.seg_cnt, x.rows, x.steps), (y.seg_cnt, y.rows, y.steps));
                    assert_eq!(self.slice(Stream::Segments, x.seg_off, x.rows), f.slice(Stream::Segments, y.seg_off, y.rows), "step {step}: strands of {}", a.mesh_id);
                }
                // the BLAS kept from an earlier step was built from what the buffers hold now
                assert_eq!(self.blases[&a.blas_key()], self.blas_input(a), "step {step}: a stale BLAS of {}", a.mesh_id);
                assert_eq!(self.blases[&a.blas_key()], f.blases[&b.blas_key()], "step {step}: BLAS of {}", a.mesh_id);
            }
            // one shape, one place, but for the vertices something is laid on or written over
            for (i, a) in ranges.iter().enumerate().filter(|_| !placeholder) {
                let alone = |r: &MeshRange| !self.meshes[&r.mesh_id].mask_shade.is_empty() || self.written_in.contains(&r.mesh_id);
                for b in ranges[..i].iter().filter(|b| a.v_cnt > 0 && b.v_cnt > 0 && b.stamp.mesh == a.stamp.mesh) {
                    assert_eq!(a.v_off == b.v_off, !alone(a) && !alone(b), "step {step}: {} and {}", a.mesh_id, b.mesh_id);
                }
            }
            let (gi, ti) = self.instances(ranges, placeholder, mats);
            let (gf, tf) = f.instances(&fr, fp, mats);
            assert_eq!(ti, tf, "step {step}: the TLAS and the draws");
            for (a, b) in gi.iter().zip(&gf) {
                // where a mesh lies is its own: everything else of its instance is the same
                let mut a = *a;
                a.vertex_offset = b.vertex_offset;
                a.index_offset = b.index_offset;
                a.normal_row2[3] = b.normal_row2[3];
                a.display_color[3] = b.display_color[3];
                assert_eq!(bytemuck::bytes_of(&a), bytemuck::bytes_of(b), "step {step}: instance");
            }
        }

        /// No two meshes share an element, and gaps and places fill each buffer.
        fn check_rooms(&self) {
            for r in &self.geo.rooms {
                let mut all: Vec<(u32, u32)> = r.at.values().map(|p| (p.off, p.len)).collect();
                all.extend(r.free.iter().map(|(&o, &l)| (o, l)));
                all.sort_unstable();
                let mut at = 0;
                for (o, l) in all {
                    assert_eq!(o, at, "a hole or an overlap");
                    at = o + l;
                }
                assert_eq!(at, r.cap);
            }
        }
    }

    struct Lists {
        vk: Vec<ash::vk::AccelerationStructureInstanceKHR>,
        draws: Vec<crate::raster::RasterDraw>,
    }

    fn mesh(r: &mut Rng, id: u64) -> MeshCpu {
        let (nv, nt) = (3 + r.below(40), 1 + r.below(60));
        MeshCpu {
            vertices: (0..nv).map(|_| GpuVertex::at([r.f(), r.f(), r.f()])).collect::<Vec<_>>().into(),
            indices: (0..nt * 3).map(|_| r.below(nv) as u32).collect::<Vec<_>>().into(),
            card: 0,
            material_id: r.below(4) as u32,
            object_id: id as u32 & OBJECT_ID_MASK,
            display_color: [r.f().abs(), 0.5, 0.25],
            opaque: r.below(4) != 0,
            ray_mask: 0xFF,
            transforms: vec![place(r)],
            prev_transforms: vec![],
            mask_shade: vec![],
        }
    }

    fn place(r: &mut Rng) -> Mat4 {
        Mat4::from_translation(Vec3::new(r.f(), r.f(), r.f()))
    }

    fn strands(r: &mut Rng) -> Vec<GpuCurveSegment> {
        (0..1 + r.below(9))
            .map(|_| {
                let p = |r: &mut Rng| [r.f(), r.f(), r.f(), 0.01];
                let (a, b) = (p(r), p(r));
                GpuCurveSegment { p: [a, b, b, b], basis_strand: 3, flags: 0, color0: u32::MAX, color1: u32::MAX }
            })
            .collect()
    }

    fn uv1(r: &mut Rng, n: usize) -> Vec<[f32; 2]> {
        (0..n).map(|_| [r.f(), r.f()]).collect()
    }

    /// A long random run of what the host does, each step's buffers, BLASes, TLAS, instances and draws held against a
    /// fresh upload of the scene as it is then.
    #[test]
    fn any_run_of_edits_leaves_what_a_fresh_upload_would() {
        let mut fetched = 0;
        for seed in 1..=12u64 {
            let mut r = Rng(seed * 0x9E37_79B9_7F4A_7C15);
            let mut m = Model::new();
            let mats = vec![GpuMaterial::default(); 4];
            let mut next = 1u64;
            let (ranges, placeholder) = m.upload(SPARE_MIN);
            assert!(placeholder);
            m.check(&ranges, placeholder, &mats, 0);
            // little room at some seeds: every growth, reuse and exact fit is met
            let spare = [0, 700, 5000, SPARE_MIN][seed as usize % 4];
            for step in 1..=150usize {
                for _ in 0..1 + r.below(3) {
                    let mut ids: Vec<u64> = m.meshes.keys().copied().collect();
                    ids.sort_unstable();
                    let pick = (!ids.is_empty()).then(|| ids[r.below(ids.len().max(1))]);
                    match (r.below(15), pick) {
                        (0..=2, _) | (_, None) => {
                            let id = next;
                            next += 1;
                            let g = mesh(&mut r, id);
                            let u = if r.below(3) == 0 { uv1(&mut r, g.vertices.len()) } else { vec![] };
                            m.set(id, g, u, vec![]);
                        }
                        (3, Some(_)) => {
                            let id = next;
                            next += 1;
                            let mut g = mesh(&mut r, id);
                            g.vertices = Held::default();
                            g.indices = Held::default();
                            let s = strands(&mut r);
                            m.set(id, g, vec![], s);
                        }
                        (4..=5, Some(id)) => m.remove(id),
                        // sent again as it is, with another material or opaque flag
                        (6, Some(id)) => {
                            let mut g = m.full(id);
                            g.material_id = r.below(4) as u32;
                            g.opaque ^= r.below(2) == 0;
                            let u = m.uvs.get(&id).cloned().unwrap_or_default();
                            let c = m.segs.get(&id).cloned().unwrap_or_default();
                            m.set(id, g, u, c);
                        }
                        // other geometry in the same item, its second UVs with it or gone
                        (7, Some(id)) => {
                            let g = mesh(&mut r, id);
                            let u = if r.below(2) == 0 { uv1(&mut r, g.vertices.len()) } else { vec![] };
                            m.set(id, g, u, vec![]);
                        }
                        // a sculpt step on the CPU copy
                        (8, Some(id)) => {
                            let v = r.f();
                            if !m.shapes[&id].0.is_empty() {
                                m.sculpt(id, v);
                            }
                        }
                        (9, Some(id)) => {
                            let t = (0..r.below(4)).map(|_| place(&mut r)).collect();
                            m.meshes.get_mut(&id).unwrap().transforms = t;
                        }
                        (10, Some(id)) => {
                            m.meshes.get_mut(&id).unwrap().ray_mask = [0, 1, 2, 0xFF][r.below(4)];
                        }
                        // the same shape in another item, in its own material and place; the first one gone or not
                        (12..=13, Some(id)) => {
                            let to = next;
                            next += 1;
                            let mut g = m.full(id);
                            g.material_id = r.below(4) as u32;
                            g.transforms = vec![place(&mut r)];
                            let c = m.segs.get(&id).cloned().unwrap_or_default();
                            let moved = r.below(3);
                            if moved == 0 {
                                m.remove(id);
                            }
                            m.set(to, g, vec![], c);
                            if moved == 1 {
                                m.remove(id);
                            }
                        }
                        (14, Some(id)) => {
                            let g = m.meshes.get_mut(&id).unwrap();
                            g.mask_shade = if g.mask_shade.is_empty() { vec![EDITED; g.vertices.len()] } else { vec![] };
                        }
                        (_, Some(id)) => {
                            m.links.insert(id, [r.next() as u32, 1, 2, 3]);
                        }
                    }
                }
                // a full card, or one that was lost
                if r.below(20) == 0 {
                    m.lose_buffers();
                }
                let (ranges, placeholder) = m.upload(spare);
                fetched += m.fetched;
                m.check(&ranges, placeholder, &mats, step);
                m.check_rooms();
            }
        }
        assert!(fetched > 0, "a shape that needs a place of its own is read back");
    }

    /// Hidden, a mesh the card alone has keeps its place; shown again it is neither read back nor written. A buffer that
    /// is laid out anew takes it over without the processor.
    #[test]
    fn a_mesh_the_card_alone_has_is_not_lost() {
        let mut r = Rng(31);
        let mut m = Model::new();
        for id in 1..=6 {
            let g = mesh(&mut r, id);
            let u = uv1(&mut r, g.vertices.len());
            m.set(id, g, u, vec![]);
        }
        m.upload(0);
        assert!(m.meshes.values().all(|g| g.away()) && m.uv1.values().all(|u| u.away()));
        let shown = std::mem::take(&mut m.meshes.get_mut(&3).unwrap().transforms);
        // (no room to spare: the buffers grow)
        let g = mesh(&mut r, 7);
        let bytes = (g.vertices.len() * 32 + g.indices.len() * 4) as u64;
        m.set(7, g, vec![], vec![]);
        let (ranges, p) = m.upload(0);
        assert_eq!((m.written, m.fetched), (bytes, 0));
        m.check(&ranges, p, &[GpuMaterial::default(); 4], 1);
        m.meshes.get_mut(&3).unwrap().transforms = shown;
        let (ranges, p) = m.upload(0);
        assert_eq!((m.written, m.fetched), (0, 0));
        m.check(&ranges, p, &[GpuMaterial::default(); 4], 2);
        // masked beside another of its shape: a place of its own, written from what is read back
        let g = m.full(3);
        m.set(8, g, vec![], vec![]);
        m.upload(0);
        assert_eq!((m.written, m.fetched), (0, 0));
        let n = m.meshes[&8].vertices.len();
        m.meshes.get_mut(&8).unwrap().mask_shade = vec![EDITED; n];
        let (ranges, p) = m.upload(0);
        assert!(m.fetched == 1 && m.written > 0);
        m.check(&ranges, p, &[GpuMaterial::default(); 4], 3);
        m.lose_buffers();
        let (ranges, p) = m.upload(0);
        m.check(&ranges, p, &[GpuMaterial::default(); 4], 4);
    }

    fn many(n: u64) -> (Model, Rng) {
        let mut r = Rng(77);
        let mut m = Model::new();
        for id in 1..=n {
            let g = mesh(&mut r, id);
            m.set(id, g, vec![], vec![]);
        }
        m.upload(SPARE_MAX);
        assert_eq!(m.built, n as usize);
        (m, r)
    }

    /// 3,000 items: what one edit writes and builds. Before 2026-12-22 each of these but the move wrote every mesh and
    /// built every BLAS.
    #[test]
    fn one_edit_costs_its_own_mesh_in_a_scene_of_three_thousand() {
        let (mut m, mut r) = many(3000);
        let size = |g: &MeshCpu| (g.vertices.len() * 32 + g.indices.len() * 4) as u64;
        // added
        let g = mesh(&mut r, 3001);
        let bytes = size(&g);
        m.set(3001, g, vec![], vec![]);
        m.upload(SPARE_MAX);
        assert_eq!((m.written, m.built, m.rows), (bytes, 1, 1));
        // moved
        m.meshes.get_mut(&1500).unwrap().transforms[0] = place(&mut r);
        m.upload(SPARE_MAX);
        assert_eq!((m.written, m.built, m.rows), (0, 0, 1));
        // moved, a copy more of it
        m.meshes.get_mut(&5).unwrap().transforms.push(Mat4::IDENTITY);
        m.upload(SPARE_MAX);
        assert_eq!((m.written, m.built), (0, 0));
        // another material of the same class: nothing; of the other class: its BLAS alone
        let mut g = m.full(9);
        g.material_id ^= 1;
        m.set(9, g.clone(), vec![], vec![]);
        m.upload(SPARE_MAX);
        assert_eq!((m.written, m.built), (0, 0));
        g.opaque = !g.opaque;
        m.set(9, g, vec![], vec![]);
        m.upload(SPARE_MAX);
        assert_eq!((m.written, m.built), (0, 1));
        // deleted, and put back by an undo (a new id): its own bytes, into the room it left
        let g = m.full(40);
        let place_at = |m: &Model, id: u64| m.geo.place_of.get(&id).and_then(|&p| m.geo.rooms[0].off(p));
        let (bytes, at) = (size(&g), place_at(&m, 40));
        m.remove(40);
        m.upload(SPARE_MAX);
        assert_eq!((m.written, m.built, m.rows), (0, 0, 1), "its row emptied, the others where they were");
        m.set(3002, g, vec![], vec![]);
        m.upload(SPARE_MAX);
        assert_eq!((m.written, m.built, m.rows), (bytes, 1, 1));
        assert_eq!(place_at(&m, 3002), at, "the freed room is used again");
    }

    /// A duplicate in a scene of 3,000, as Hydra sends it: two items of one shape become one new mesh with two places
    /// and the first one's goes (either may come first); in another material it is a mesh of its own.
    #[test]
    fn a_duplicate_writes_no_geometry_and_builds_no_blas() {
        for gone_first in [true, false] {
            let (mut m, mut r) = many(3000);
            let mut g = m.full(70);
            g.transforms.push(place(&mut r));
            if gone_first {
                m.remove(70);
                m.set(3001, g.clone(), vec![], vec![]);
            } else {
                m.set(3001, g.clone(), vec![], vec![]);
                m.remove(70);
            }
            m.upload(SPARE_MAX);
            assert_eq!((m.written, m.built), (0, 0));
            assert!(m.rows <= 3, "the row it left and its two, not {}", m.rows);
            // another material: the same place, the same BLAS
            g.material_id ^= 1;
            g.transforms.truncate(1);
            m.set(3002, g.clone(), vec![], vec![]);
            m.upload(SPARE_MAX);
            assert_eq!((m.written, m.built, m.rows), (0, 0, 1));
            // one of them sculpted: it alone gets a place and a BLAS, the other keeps what it had
            m.sculpt(3002, EDITED);
            m.upload(SPARE_MAX);
            assert_eq!((m.written, m.built), ((g.vertices.len() * 32 + g.indices.len() * 4) as u64, 1));
            assert_eq!(m.blases.len(), 3001);
            // nothing is held for shapes that are gone
            m.stamps.settled();
            assert_eq!((m.stamps.hash_of.len(), m.stamps.by_hash.len()), (3000, 3000));
        }
    }

    /// Items of one shape share one mesh and one BLAS and are told apart in the id passes all the same, by numbers that
    /// don't depend on where a device put their instances.
    #[test]
    fn items_of_one_shape_are_numbered_and_share_a_mesh() {
        let (mut m, mut r) = many(6);
        for (id, more) in [(2, 3), (4, 1)] {
            let to = &mut m.meshes.get_mut(&id).unwrap().transforms;
            to.extend((0..more).map(|_| place(&mut r)));
        }
        // the shared shape is the 2nd mesh; the 4th is a scatter: its copies are one thing
        m.items = HashSet::from([2]);
        let (ranges, p) = m.upload(SPARE_MAX);
        assert_eq!((ranges.len(), m.written, m.built), (6, 0, 0));
        assert_eq!(shown_items(&ranges, &m.items).collect::<Vec<_>>(), [(2, 0), (2, 1), (2, 2), (2, 3)]);
        let mats = [GpuMaterial::default(); 4];
        let slots = m.geo.slot_count(p);
        // what common.slang shownId writes for a hit on each instance, slot by slot
        let hits = |gpu: &[GpuInstance], ranges: &[MeshRange]| -> Vec<u32> {
            let of = |r: &MeshRange| (r.inst_off..r.inst_off + r.inst_cnt).collect::<Vec<_>>();
            ranges
                .iter()
                .flat_map(of)
                .map(|slot| {
                    let i = &gpu[slot as usize];
                    let items = i.normal_row1[3] as u32 & crate::renderer::INSTANCE_FLAG_ITEMS != 0;
                    if items { slot } else { SHOWN_OBJECT | (i.object_id & OBJECT_ID_MASK) }
                })
                .collect()
        };
        let object = |id: u32| SHOWN_OBJECT | id;
        let want = [object(1), 0, 1, 2, 3, object(3), object(4), object(4), object(5), object(6)];
        let px = |id: u32| [f32::from_bits(id), 7.0, f32::from_bits(id), 0.5];
        let numbered = |ranges: &[MeshRange], ids: &[u32], slots: u32| {
            let mut first: Vec<f32> = ids.iter().chain(&[u32::MAX]).flat_map(|&id| px(id)).collect();
            let mut rank: Vec<f32> = ids.iter().map(|id| id + 1).chain([0]).flat_map(px).collect();
            number_ids(ranges, &m.items, slots, Some(&mut first), std::iter::once(&mut rank[..]));
            let got: Vec<u32> = first.chunks(4).map(|p| p[0].to_bits()).collect();
            let ranks: Vec<u32> = rank.chunks(4).map(|p| p[0].to_bits()).collect();
            assert!(rank.chunks(4).all(|p| p[0].to_bits() == p[2].to_bits() && p[1] == 7.0 && p[3] == 0.5));
            assert_eq!((got.last(), ranks.last()), (Some(&u32::MAX), Some(&0)), "nothing there stays nothing");
            assert!(got.iter().zip(&ranks).all(|(g, r)| g.wrapping_add(1) == *r));
            got[..ids.len()].to_vec()
        };
        let (gpu, _) = m.lists(&ranges, p, &mats);
        assert_eq!(numbered(&ranges, &hits(&gpu, &ranges), slots), want);
        // another device, whose instances lie elsewhere
        let turned: Vec<MeshRange> = ranges.iter().map(|r| MeshRange { inst_off: slots - r.inst_off - r.inst_cnt, ..*r }).collect();
        let (gpu, _) = m.lists(&turned, p, &mats);
        assert_eq!(numbered(&turned, &hits(&gpu, &turned), slots), want);
    }

    /// The masks written step by step equal the whole mask written at once, a freed place taken by another mesh too.
    #[test]
    fn masks_written_alone_are_the_whole_mask() {
        let mut r = Rng(9);
        let whole = |runs: &[MaskRun]| {
            let mut b = vec![1u64 << 40; 64];
            runs.iter().for_each(|m| b[m.off as usize..(m.off + m.len) as usize].fill(m.stamp));
            b
        };
        let (mut held, mut buf): (Vec<MaskRun>, Vec<u64>) = (vec![], whole(&[]));
        for _ in 0..200 {
            let mut want = vec![];
            let mut off = 0;
            while off < 50 {
                let len = 1 + r.below(12) as u32;
                if r.below(2) == 0 {
                    want.push(MaskRun { off, len, stamp: r.below(3) as u64 });
                }
                off += len;
            }
            let (gone, new) = mask_changes(&held, &want);
            gone.iter().for_each(|m| buf[m.off as usize..(m.off + m.len) as usize].fill(1 << 40));
            for i in new {
                let m = want[i];
                buf[m.off as usize..(m.off + m.len) as usize].fill(m.stamp);
            }
            assert_eq!(buf, whole(&want));
            held = want;
        }
    }

    #[test]
    fn the_same_second_uvs_and_strands_sent_again_are_the_same() {
        let mut r = Rng(5);
        let mut m = Model::new();
        let (g, s) = (mesh(&mut r, 1), strands(&mut r));
        let u = uv1(&mut r, g.vertices.len());
        m.set(1, g.clone(), u.clone(), vec![]);
        let mut hair = g.clone();
        hair.vertices = Held::default();
        hair.indices = Held::default();
        m.set(2, hair.clone(), vec![], s.clone());
        let was = (m.stamps.of(1), m.stamps.of(2));
        m.set(1, g.clone(), u.clone(), vec![]);
        m.set(2, hair, vec![], s);
        assert_eq!((m.stamps.of(1), m.stamps.of(2)), was);
        m.set(1, g.clone(), uv1(&mut r, g.vertices.len()), vec![]);
        assert_ne!(m.stamps.of(1).uv1, was.0.uv1);
        m.set(1, g, vec![], vec![]);
        assert_eq!(m.stamps.of(1).uv1, 0);
    }

    #[test]
    fn spare_room_is_a_share_within_bounds_and_none_on_a_full_card() {
        assert_eq!(room_for(80 * MIB, u64::MAX, 0), 90 * MIB);
        assert_eq!(room_for(1000, u64::MAX, 0), 1000 + SPARE_MIN);
        assert_eq!(room_for(4096 * MIB, u64::MAX, 0), 4096 * MIB + SPARE_MAX);
        assert_eq!(room_for(80 * MIB, 0, 0), 80 * MIB, "the exact fit");
        assert_eq!(room_for(120 * MIB, u64::MAX, 128 * MIB), 128 * MIB, "one storage buffer's reach");
        assert_eq!(room_for(200 * MIB, u64::MAX, 128 * MIB), 200 * MIB, "never less than it must hold");
        assert!(!too_loose(64 * MIB, 0) && too_loose(65 * MIB, 0));
        assert!(!too_loose(1250 * MIB, 1000 * MIB) && too_loose(1251 * MIB, 1000 * MIB));
    }
}
