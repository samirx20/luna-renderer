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
//! What a mesh holds is told by its stamp (`Stamps`): a number that changes with its bytes and comes back when the
//! host sends the same bytes again, so a mesh sent for its material alone writes nothing and keeps its BLAS.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use crate::curves::{choose_curve_path, ribbon_steps, traced, CurveCaps, CurvePath, GpuCurveSegment, SharedSegments};
use crate::raster::OBJECT_TAG_HAIR;
use crate::renderer::MeshCpu;
use crate::types::GpuVertex;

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
            Stream::Segments => std::mem::size_of::<GpuCurveSegment>() as u64,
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
#[derive(Debug, Default)]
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

// ---- what a mesh holds ----

/// The stamps of a mesh's bytes: its triangles (vertices and indices), its second UV set, its strands. 0 = none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stamp {
    pub mesh: u64,
    pub uv1: u64,
    pub curves: u64,
}

#[derive(Default)]
struct Resent {
    uv1: Option<(Vec<[f32; 2]>, u64)>,
    curves: Option<(Arc<SharedSegments>, u64)>,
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
    /// the shapes to compare a new mesh with: the hash of their bytes -> their stamps, and back
    by_hash: HashMap<u64, Vec<u64>>,
    hash_of: HashMap<u64, u64>,
    /// shapes whose last mesh went since the last upload (the host takes the mesh out before or after it sends the one
    /// that stands for it: two items of one shape become one mesh with two places), up to PARKED_MAX bytes
    parked: HashMap<u64, MeshCpu>,
    parked_bytes: usize,
    /// the stamps left without a mesh since then
    idle: Vec<u64>,
}

const PARKED_MAX: usize = 256 << 20;

fn mesh_bytes(m: &MeshCpu) -> usize {
    std::mem::size_of_val(&m.vertices[..]) + std::mem::size_of_val(&m.indices[..])
}

fn same_shape(a: &MeshCpu, b: &MeshCpu) -> bool {
    a.vertices.len() == b.vertices.len() && a.indices == b.indices && same_bytes(&a.vertices, &b.vertices)
}

/// A quick hash of a mesh's triangles, 8 bytes at a time: what it finds is compared whole.
fn shape_hash(m: &MeshCpu) -> u64 {
    let mut h = (m.vertices.len() as u64) << 32 | m.indices.len() as u64;
    for part in [bytemuck::cast_slice::<GpuVertex, u8>(&m.vertices), bytemuck::cast_slice::<u32, u8>(&m.indices)] {
        for c in part.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            h = (h.rotate_left(5) ^ u64::from_le_bytes(w)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    h ^ (h >> 32)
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
            parked: HashMap::new(),
            parked_bytes: 0,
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

    fn join(&mut self, id: u64, stamp: u64) {
        self.users.entry(stamp).or_default().push(id);
        if let Some(m) = self.parked.remove(&stamp) {
            self.parked_bytes -= mesh_bytes(&m);
        }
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

    /// The stamp of a mesh with `new`'s triangles.
    fn held(&self, new: &MeshCpu, hash: u64, meshes: &HashMap<u64, MeshCpu>) -> Option<u64> {
        let one = |s: &&u64| {
            let user = self.users.get(*s).and_then(|u| u.first()).and_then(|i| meshes.get(i));
            user.or_else(|| self.parked.get(*s)).is_some_and(|m| same_shape(m, new))
        };
        self.by_hash.get(&hash)?.iter().find(one).copied()
    }

    /// The mesh `id` is `new` now, `meshes` as they were before; `uv1` / `curves` are the sets it had, taken from it.
    /// Whether its triangles are the same. The mesh it replaces goes to `gone` after.
    pub fn mesh_set(
        &mut self,
        id: u64,
        meshes: &HashMap<u64, MeshCpu>,
        new: &MeshCpu,
        uv1: Option<Vec<[f32; 2]>>,
        curves: Option<Arc<SharedSegments>>,
    ) -> bool {
        let same = meshes.get(&id).is_some_and(|o| same_shape(o, new));
        let was = self.of(id);
        let mesh = if same && was.mesh != 0 {
            was.mesh
        } else {
            self.leave(id);
            // (strands have no triangles to share)
            let hash = (!new.vertices.is_empty() && !new.indices.is_empty()).then(|| shape_hash(new));
            let stamp = match hash.and_then(|h| self.held(new, h, meshes)) {
                Some(s) => s,
                None => {
                    let s = self.fresh();
                    if let Some(h) = hash {
                        self.by_hash.entry(h).or_default().push(s);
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
        self.of.insert(id, Stamp { mesh, uv1: 0, curves: 0 });
        same
    }

    /// A mesh that is no more, and the `mesh` stamp it had: held till the upload when no other has its triangles.
    pub fn gone(&mut self, stamp: u64, old: MeshCpu) {
        let bytes = mesh_bytes(&old);
        let wanted = self.hash_of.contains_key(&stamp) && !self.users.contains_key(&stamp);
        if wanted && self.parked_bytes + bytes <= PARKED_MAX && self.parked.insert(stamp, old).is_none() {
            self.parked_bytes += bytes;
        }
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
        let s = match held {
            _ if uv1.is_empty() => 0,
            Some((was, s)) if s != 0 && same_bytes(&was, uv1) => s,
            _ => self.fresh(),
        };
        self.of.entry(id).or_default().uv1 = s;
    }

    /// The mesh's strands (empty: none).
    pub fn curves_set(&mut self, id: u64, segs: &[GpuCurveSegment]) {
        let held = self.resent.get_mut(&id).and_then(|r| r.curves.take());
        let s = match held {
            _ if segs.is_empty() => 0,
            Some((was, s)) if s != 0 && same_bytes(&was[..], segs) => s,
            _ => self.fresh(),
        };
        self.of.entry(id).or_default().curves = s;
    }

    /// The mesh is taken out (`gone` after, with what it was).
    pub fn removed(&mut self, id: u64) {
        self.leave(id);
        self.of.remove(&id);
        self.resent.remove(&id);
    }

    /// Everything the host had to send is in: what was held for comparing goes.
    pub fn settled(&mut self) {
        self.resent.clear();
        self.parked.clear();
        self.parked_bytes = 0;
        for s in std::mem::take(&mut self.idle) {
            if self.users.contains_key(&s) {
                continue;
            }
            let Some(h) = self.hash_of.remove(&s) else { continue };
            if let Some(l) = self.by_hash.get_mut(&h) {
                l.retain(|x| *x != s);
                if l.is_empty() {
                    self.by_hash.remove(&h);
                }
            }
        }
    }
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

impl MeshRange {
    /// `GpuInstance::display_color[3]`: a curves instance's first segment in gCvSegments (common.slang
    /// instCurveBase), as bits; 1.0 for any other mesh.
    pub fn strand_base(&self) -> f32 {
        self.strands.map_or(1.0, |s| f32::from_bits(s.seg_off))
    }

    /// What its BLAS is built from.
    pub fn blas_key(&self) -> BlasKey {
        blas_key(self.mesh_id, self.place, self.stamp, self.opaque, self.curve.map(|c| c.path))
    }
}

/// A curves mesh's segments in gCvSegments.
#[derive(Clone, Copy, Debug)]
pub struct StrandRange {
    /// first segment (the instance's displayColor.w)
    pub seg_off: u32,
    pub seg_cnt: u32,
    /// straight ribbon pieces a segment (curves.rs ribbon_steps)
    pub steps: u32,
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
        Some(p) => BlasKey { place: OWN | mesh_id, stamp: s.curves, opaque: true, path: 1 + p as u8 },
        None => BlasKey { place, stamp: s.mesh, opaque, path: 0 },
    }
}

/// The meshes as the host sent them.
pub struct Scene<'a> {
    pub meshes: &'a HashMap<u64, MeshCpu>,
    pub uv1: &'a HashMap<u64, Vec<[f32; 2]>>,
    pub curves: &'a HashMap<u64, Arc<SharedSegments>>,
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
    seg_cnt: u32,
    steps: u32,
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
}

impl Change {
    /// The elements a buffer must hold.
    pub fn need(&self, s: Stream) -> u64 {
        self.wants[s as usize].iter().map(|w| w.len as u64).sum()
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
            if self.owner.insert(place, id).is_none() {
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
            if let Some(segs) = scene.curves.get(&id) {
                let held = self.strands.get(&id).copied().filter(|h| h.stamp == s.curves);
                let h = held.unwrap_or_else(|| {
                    let path = choose_curve_path(segs, scene.caps, scene.forced);
                    let made = traced(segs, path);
                    Strands {
                        stamp: s.curves,
                        path,
                        seg_cnt: made.len() as u32,
                        steps: ribbon_steps(&made),
                    }
                });
                self.strands.insert(id, h);
                want(Stream::Segments, h.seg_cnt as usize, s.curves);
            }
        }
        // a scene with nothing in it, or of strands alone, still gets a triangle: drawn and traced by nothing
        if c.need(Stream::Vertices) == 0 && (scene.caps.ray_tracing || !c.ids.is_empty()) {
            for s in [Stream::Vertices, Stream::Indices] {
                c.wants[s as usize].push(Want { key: PLACEHOLDER, len: 3, stamp: PLACEHOLDER_STAMP });
            }
        }
        for s in Stream::ALL {
            let k = s as usize;
            match self.rooms[k].sync(&c.wants[k]) {
                Some(w) => c.write[k] = w,
                None => c.full[k] = true,
            }
        }
        c
    }

    /// Lays one buffer out from its start, `cap` elements long.
    pub fn lay_out(&mut self, s: Stream, cap: u32, c: &mut Change) {
        let k = s as usize;
        c.write[k] = self.rooms[k].lay_out(&c.wants[k], cap);
        c.full[k] = false;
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
                    seg_cnt: h.seg_cnt,
                    steps: h.steps,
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
                stamp: Stamp { mesh: PLACEHOLDER_STAMP, uv1: 0, curves: 0 },
                place: PLACEHOLDER,
                inst_off: 0,
                inst_cnt: 1,
            });
        }
        (out, placeholder)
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
            Stream::Vertices => Cow::Borrowed(bytemuck::cast_slice(&scene.meshes[&self.owner[&key]].vertices[..])),
            Stream::Indices => Cow::Borrowed(bytemuck::cast_slice(&scene.meshes[&self.owner[&key]].indices[..])),
            Stream::Uv1 => Cow::Borrowed(bytemuck::cast_slice(&scene.uv1[&key][..])),
            Stream::Segments => {
                let path = self.strands.get(&key).map_or(CurvePath::Tubes, |h| h.path);
                match traced(&scene.curves[&key][..], path) {
                    Cow::Borrowed(l) => Cow::Borrowed(bytemuck::cast_slice(l)),
                    Cow::Owned(l) => Cow::Owned(bytemuck::cast_slice(&l).to_vec()),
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
    use crate::curves::{input_floats, write_inputs};
    use crate::renderer::{instance_lists, InstanceScene};
    use crate::types::{GpuInstance, GpuMaterial, OBJECT_ID_MASK};
    use glam::{Mat4, Vec3};

    /// The mesh a mask or an in-place write shares its vertices with would be drawn wrong.
    const EDITED: f32 = 77.0;

    /// `list` as the host holds a groom's segments.
    fn shared(list: Vec<GpuCurveSegment>) -> Arc<SharedSegments> {
        unsafe extern "C" fn give_back(owner: *mut std::ffi::c_void) {
            drop(unsafe { Box::from_raw(owner.cast::<Vec<GpuCurveSegment>>()) });
        }
        let list = Box::new(list);
        let (at, count) = (list.as_ptr(), list.len());
        Arc::new(unsafe { SharedSegments::new(at, count, Box::into_raw(list).cast(), Some(give_back)) })
    }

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
        uv1: HashMap<u64, Vec<[f32; 2]>>,
        curves: HashMap<u64, Arc<SharedSegments>>,
        prim_color: HashSet<u64>,
        links: HashMap<u64, [u32; 4]>,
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
    }

    const CAPS: CurveCaps = CurveCaps { ray_tracing: true, lss: false };

    impl Model {
        fn new() -> Self {
            Model {
                meshes: HashMap::new(),
                uv1: HashMap::new(),
                curves: HashMap::new(),
                prim_color: HashSet::new(),
                links: HashMap::new(),
                written_in: HashSet::new(),
                stamps: Stamps::default(),
                held: Vec::new(),
                rows: 0,
                geo: SceneGeometry::default(),
                bufs: Default::default(),
                blases: HashMap::new(),
                written: 0,
                built: 0,
            }
        }

        /// RtRenderer::set_mesh, then the sets the host sends after it.
        fn set(&mut self, id: u64, m: MeshCpu, uv1: Vec<[f32; 2]>, segs: Vec<GpuCurveSegment>) {
            let (u, c) = (self.uv1.remove(&id), self.curves.remove(&id));
            let was = self.stamps.of(id).mesh;
            self.stamps.mesh_set(id, &self.meshes, &m, u, c);
            if let Some(old) = self.meshes.insert(id, m) {
                self.stamps.gone(was, old);
            }
            if !uv1.is_empty() {
                self.stamps.uv1_set(id, &uv1);
                self.uv1.insert(id, uv1);
            }
            if !segs.is_empty() {
                self.stamps.curves_set(id, &segs);
                self.curves.insert(id, shared(segs));
            }
        }

        fn remove(&mut self, id: u64) {
            let was = self.stamps.of(id).mesh;
            self.uv1.remove(&id);
            self.curves.remove(&id);
            self.links.remove(&id);
            self.stamps.removed(id);
            self.written_in.remove(&id);
            if let Some(old) = self.meshes.remove(&id) {
                self.stamps.gone(was, old);
            }
        }

        /// upload_scene_geometry and build_accel, the buffers and BLASes plain bytes.
        fn upload(&mut self, spare: u64) -> (Vec<MeshRange>, bool) {
            self.stamps.settled();
            let scene = Scene {
                meshes: &self.meshes,
                uv1: &self.uv1,
                curves: &self.curves,
                prim_color: &self.prim_color,
                stamps: &self.stamps,
                written: &self.written_in,
                caps: CAPS,
                forced: None,
            };
            let mut c = self.geo.sync(&scene);
            self.written = 0;
            for s in Stream::ALL {
                let k = s as usize;
                if c.full[k] {
                    let cap = room_for(c.need(s) * s.unit(), spare, 0) / s.unit();
                    self.geo.lay_out(s, cap as u32, &mut c);
                    // a new buffer holds anything: what isn't written must never be read
                    self.bufs[k] = vec![0xCD; (cap * s.unit()) as usize];
                }
                for &key in &c.write[k] {
                    let (at, b) = self.geo.bytes(&scene, s, key);
                    self.bufs[k][at as usize..at as usize + b.len()].copy_from_slice(&b);
                    self.written += b.len() as u64;
                }
            }
            let keys = self.geo.blas_keys(&scene, &c);
            let (ranges, placeholder) = self.geo.ranges(&scene, &c);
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
            (ranges, placeholder)
        }

        fn slice(&self, s: Stream, off: u32, len: u32) -> &[u8] {
            let u = s.unit() as usize;
            &self.bufs[s as usize][off as usize * u..(off + len) as usize * u]
        }

        /// The positions and indices, or the boxes, a build of this range's BLAS reads, and its opaque flag.
        fn blas_input(&self, r: &MeshRange) -> Vec<u8> {
            if let Some(c) = r.curve {
                let list = traced(&self.curves[&r.mesh_id], c.path);
                assert_eq!(list.len(), c.seg_cnt as usize);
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
            let scene = InstanceScene { ranges, placeholder, meshes: &self.meshes, materials: mats, links: &self.links, slots };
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
            for (&id, m) in &self.meshes {
                let uv1 = self.uv1.get(&id).cloned().unwrap_or_default();
                f.set(id, m.clone(), uv1, self.curves.get(&id).map_or(vec![], |c| c.to_vec()));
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
                    assert_eq!((x.seg_cnt, x.steps), (y.seg_cnt, y.steps));
                    assert_eq!(self.slice(Stream::Segments, x.seg_off, x.seg_cnt), f.slice(Stream::Segments, y.seg_off, y.seg_cnt), "step {step}: strands of {}", a.mesh_id);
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
            vertices: (0..nv).map(|_| GpuVertex::at([r.f(), r.f(), r.f()])).collect(),
            indices: (0..nt * 3).map(|_| r.below(nv) as u32).collect(),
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
                            g.vertices.clear();
                            g.indices.clear();
                            let s = strands(&mut r);
                            m.set(id, g, vec![], s);
                        }
                        (4..=5, Some(id)) => m.remove(id),
                        // sent again as it is, with another material or opaque flag
                        (6, Some(id)) => {
                            let mut g = m.meshes[&id].clone();
                            g.material_id = r.below(4) as u32;
                            g.opaque ^= r.below(2) == 0;
                            let u = m.uv1.get(&id).cloned().unwrap_or_default();
                            let c = m.curves.get(&id).map_or(vec![], |c| c.to_vec());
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
                            if let Some(x) = m.meshes.get_mut(&id).and_then(|g| g.vertices.first_mut()) {
                                x.pos[0] = v;
                                m.written_in.insert(id);
                                m.stamps.mesh_moved(id);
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
                            let mut g = m.meshes[&id].clone();
                            g.material_id = r.below(4) as u32;
                            g.transforms = vec![place(&mut r)];
                            let c = m.curves.get(&id).map_or(vec![], |c| c.to_vec());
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
                let (ranges, placeholder) = m.upload(spare);
                m.check(&ranges, placeholder, &mats, step);
                m.check_rooms();
            }
        }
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
        let mut g = m.meshes[&9].clone();
        g.material_id ^= 1;
        m.set(9, g.clone(), vec![], vec![]);
        m.upload(SPARE_MAX);
        assert_eq!((m.written, m.built), (0, 0));
        g.opaque = !g.opaque;
        m.set(9, g, vec![], vec![]);
        m.upload(SPARE_MAX);
        assert_eq!((m.written, m.built), (0, 1));
        // deleted, and put back by an undo (a new id): its own bytes, into the room it left
        let g = m.meshes[&40].clone();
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
            let mut g = m.meshes[&70].clone();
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
            m.meshes.get_mut(&3002).unwrap().vertices[0].pos[1] = EDITED;
            m.stamps.mesh_moved(3002);
            m.written_in.insert(3002);
            m.upload(SPARE_MAX);
            assert_eq!((m.written, m.built), ((g.vertices.len() * 32 + g.indices.len() * 4) as u64, 1));
            assert_eq!(m.blases.len(), 3001);
            // nothing is held for shapes that are gone
            m.stamps.settled();
            assert_eq!((m.stamps.parked.len(), m.stamps.by_hash.len()), (0, 3000));
        }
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
        hair.vertices.clear();
        hair.indices.clear();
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
