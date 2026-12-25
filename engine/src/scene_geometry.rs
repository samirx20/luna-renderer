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
    /// The meshes whose stamp was written since they were last asked for (the shadow maps': shadow_watch.rs).
    changed: HashSet<u64>,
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
            changed: HashSet::new(),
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

    fn change(&mut self, id: u64) -> &mut Stamp {
        self.changed.insert(id);
        self.of.entry(id).or_default()
    }

    pub fn take_changed(&mut self) -> HashSet<u64> {
        std::mem::take(&mut self.changed)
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
        self.changed.insert(id);
        self.of.insert(id, Stamp { mesh, uv1: 0, curves, pose });
        same
    }

    /// The triangles changed in place (a sculpt step, tubes made or freed).
    pub fn mesh_moved(&mut self, id: u64) {
        self.leave(id);
        let s = self.fresh();
        self.join(id, s);
        self.change(id).mesh = s;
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
        self.change(id).uv1 = s;
    }

    /// The mesh's second UVs change where they lie from now on: no others are taken for them.
    pub fn uv1_moves(&mut self, id: u64) {
        self.uv1_hash.remove(&id);
        let s = self.fresh();
        self.change(id).uv1 = s;
    }

    /// The mesh's strands, by their number (None: none).
    pub fn curves_set(&mut self, id: u64, hash: Option<[u64; 2]>) {
        let held = self.resent.get_mut(&id).and_then(|r| r.curves.take());
        let s = match held {
            _ if hash.is_none() => 0,
            Some((was, s)) if s != 0 && Some(was) == hash => s,
            _ => self.fresh(),
        };
        let of = self.change(id);
        (of.curves, of.pose) = (s, 0);
    }

    /// The mesh's strands are laid in a pose (`rides`), or lie as they were sent. The pose's number.
    pub fn posed(&mut self, id: u64, rides: bool) -> u64 {
        let pose = if rides { self.fresh() } else { 0 };
        self.change(id).pose = pose;
        pose
    }

    /// The mesh is taken out.
    pub fn removed(&mut self, id: u64) {
        self.leave(id);
        self.changed.insert(id);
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

    /// Its triangles in the shared buffers, as a BLAS is built from them.
    pub fn blas_spec(&self) -> crate::accel::BlasSpec {
        crate::accel::BlasSpec { v_off: self.v_off, v_cnt: self.v_cnt, i_off: self.i_off, tri_cnt: self.tri_cnt, opaque: self.opaque }
    }

    /// What its BLAS is built from.
    pub fn blas_key(&self) -> BlasKey {
        blas_key(self.mesh_id, self.place, self.stamp, self.opaque, self.curve.map(|c| c.path))
    }
}

/// A curves mesh's segments in gCvSegments.
#[derive(Clone, Copy, Debug)]
pub struct StrandRange {
    /// first row (common.slang instCurveBase), and how many: strand_rows.rs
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
    /// how many BLAS primitives (strand_rows.rs `Facts::boxes`)
    pub boxes: u32,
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
    boxes: u32,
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
                    Strands { stamp: s.curves, path, rows: f.rows, seg_cnt: f.segs, boxes: f.boxes, steps: f.steps, shape: f.shape }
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
                    boxes: h.boxes,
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
