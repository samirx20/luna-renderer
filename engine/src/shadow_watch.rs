//! What casts, and what of it moved: Luna Raster's shadow maps (raster_shadow.rs, raster_sky.rs) are drawn again only
//! where something moved, by its box before and after, reaches into them; and what moves is told from what stands still, so
//! a map that has both keeps the still ones by.

use std::collections::{HashMap, HashSet, VecDeque};

use glam::{Mat4, Vec3, Vec4};

use crate::scene_geometry::Stamp;

/// A world box: least x, y, z, most x, y, z.
pub type WorldBox = [f32; 6];

/// Steps remembered. A map asks at every picture that shows it; one asked after longer than this is drawn again.
const STEPS: usize = 32;
/// Boxes a step is asked by at most: a crowd's are taken together, neighbours in one.
const BOXES: usize = 512;
/// More places than this on the move are no few things moving among many still ones.
const MOVERS: usize = 4096;
/// Pictures in which nothing moved after which what moved counts as still again.
const STILL_AFTER: u32 = 6;

/// What a mesh is to a shadow, beside its places.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Look {
    pub shape: Stamp,
    pub material: u32,
    /// It casts at all.
    pub casts: bool,
    pub links: [u32; 4],
}

/// A mesh as it casts now.
pub struct Casting<'a> {
    pub mesh: u64,
    pub look: Look,
    /// Its first place in gInstances.
    pub first: u32,
    /// Its own box.
    pub shape: WorldBox,
    pub places: &'a [Mat4],
}

struct Stood {
    look: Look,
    first: u32,
    shape: WorldBox,
    /// Of each place: its number, and the box there.
    places: Vec<(u64, WorldBox)>,
    /// The box round all of them (none that is somewhere: None).
    round: Option<WorldBox>,
}

/// One step: the boxes of what moved, None: anything may have.
struct Step {
    serial: u64,
    moved: Option<Vec<WorldBox>>,
}

#[derive(Default)]
pub struct ShadowWatch {
    of: HashMap<u64, Stood>,
    /// The serial (Renderer.shadow_casters_serial) `of` stands for.
    serial: Option<u64>,
    steps: VecDeque<Step>,
    /// The places that have moved lately: (mesh, place in it).
    movers: HashSet<(u64, u32)>,
    /// Another number: `movers` are others, or what stands still is.
    pub stills: u64,
    at_rest: u32,
    /// Materials whose holes changed; None: any.
    cut: Option<HashSet<u32>>,
    /// The box all of `of` lies in (nothing there: None).
    pub bounds: Option<WorldBox>,
    /// The box the maps are fitted to (`fit`).
    fitted: Option<WorldBox>,
}

fn key_of(m: &Mat4) -> u64 {
    // (one for every place of the scene at every step: no slow hash)
    m.to_cols_array().iter().fold(0xcbf2_9ce4_8422_2325, |h, v| (h ^ u64::from(v.to_bits())).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(23))
}

fn join(a: WorldBox, b: &WorldBox) -> WorldBox {
    std::array::from_fn(|k| if k < 3 { a[k].min(b[k]) } else { a[k].max(b[k]) })
}

/// The world box of `shape` at `place`.
pub fn placed(shape: &WorldBox, place: &Mat4) -> WorldBox {
    let mut out = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
    for c in crate::raster_shadow::aabb_corners(*shape) {
        let p = place.transform_point3(c);
        if p.is_finite() {
            out = join(out, &[p.x, p.y, p.z, p.x, p.y, p.z]);
        }
    }
    out
}

/// Whether a box lies, some of it, in a map's picture. `depth`: only between the map's nearest and farthest (else at any
/// distance along the light: a map that draws what lies nearer at its edge).
pub fn reaches(b: &WorldBox, vp: &Mat4, depth: bool) -> bool {
    if !(b[0] <= b[3]) {
        return true; // a box nobody could tell
    }
    let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let mut behind = 0;
    for c in crate::raster_shadow::aabb_corners(*b) {
        let p: Vec4 = *vp * c.extend(1.0);
        if p.w <= 1e-6 {
            behind += 1;
            continue;
        }
        let n = p.truncate() / p.w;
        lo = lo.min(n);
        hi = hi.max(n);
    }
    match behind {
        0 => {}
        8 => return false,
        _ => return true, // partly behind a lamp: no bounds
    }
    let across = lo.x <= 1.0 && hi.x >= -1.0 && lo.y <= 1.0 && hi.y >= -1.0;
    across && (!depth || (lo.z <= 1.0 && hi.z >= 0.0)) || !(lo.is_finite() && hi.is_finite())
}

impl ShadowWatch {
    /// The holes of these materials changed (None: of any).
    pub fn cut_changed(&mut self, materials: Option<HashSet<u32>>) {
        self.cut = match (self.cut.take(), materials) {
            (Some(mut a), Some(b)) => {
                a.extend(b);
                Some(a)
            }
            _ => None,
        };
    }

    /// Whether `step` is to be told of `serial`.
    pub fn stale(&self, serial: u64) -> bool {
        self.serial != Some(serial)
    }

    /// Whether it was told of a scene at all.
    pub fn begun(&self) -> bool {
        self.serial.is_some()
    }

    /// The scene as it casts at `serial`: what is another since the last step is noted. `only`: `now` is of these meshes, the
    /// others cast as they did (one of these that `now` hasn't is gone).
    pub fn step<'a>(&mut self, serial: u64, only: Option<&HashSet<u64>>, now: impl Iterator<Item = Casting<'a>>) {
        let first_time = self.serial.is_none();
        let cut = std::mem::replace(&mut self.cut, Some(HashSet::new()));
        let mut moved: Vec<WorldBox> = Vec::new();
        let mut was = match only {
            None => std::mem::take(&mut self.of),
            Some(l) => l.iter().filter_map(|id| Some((*id, self.of.remove(id)?))).collect(),
        };
        let (mut newly, before) = (false, self.movers.len());
        for c in now {
            let old = was.remove(&c.mesh);
            let stood: &[(u64, WorldBox)] = match old.as_ref().filter(|o| o.shape == c.shape) {
                Some(o) => &o.places,
                None => &[],
            };
            let places: Vec<(u64, WorldBox)> = c
                .places
                .iter()
                .enumerate()
                .map(|(j, m)| {
                    let key = key_of(m);
                    stood.get(j).filter(|p| p.0 == key).copied().unwrap_or_else(|| (key, placed(&c.shape, m)))
                })
                .collect();
            let same_look = old.as_ref().is_some_and(|o| o.look == c.look)
                && cut.as_ref().is_some_and(|m| !m.contains(&c.look.material));
            let old_casts = old.as_ref().is_some_and(|o| o.look.casts);
            let old_places: &[(u64, WorldBox)] = match old.as_ref() {
                Some(o) => &o.places,
                None => &[],
            };
            for j in 0..places.len().max(old_places.len()) {
                let (a, b) = (old_places.get(j), places.get(j));
                if same_look && a.map(|x| x.0) == b.map(|x| x.0) {
                    continue;
                }
                moved.extend(a.filter(|_| old_casts).map(|x| x.1));
                moved.extend(b.filter(|_| c.look.casts).map(|x| x.1));
                match b {
                    Some(_) => newly |= self.movers.insert((c.mesh, j as u32)),
                    None => newly = true, // (one gone: the still ones had it)
                }
            }
            let round = places.iter().map(|p| p.1).filter(|b| b[0] <= b[3]).reduce(|a, b| join(a, &b));
            self.of.insert(c.mesh, Stood { look: c.look, first: c.first, shape: c.shape, places, round });
        }
        for (_, gone) in was {
            newly = true;
            moved.extend(gone.places.iter().filter(|_| gone.look.casts).map(|p| p.1));
        }
        let all = first_time || cut.is_none();
        if all {
            self.movers.clear();
        }
        if all || newly || self.movers.len() != before {
            self.stills = self.stills.wrapping_add(1);
        }
        if moved.len() > BOXES {
            let each = moved.len().div_ceil(BOXES);
            moved = moved.chunks(each).map(|c| c[1..].iter().fold(c[0], join)).collect();
        }
        if self.steps.len() >= STEPS {
            self.steps.pop_front();
        }
        self.bounds = self.of.values().filter_map(|s| s.round).reduce(|a, b| join(a, &b));
        self.steps.push_back(Step { serial, moved: (!all).then_some(moved) });
        self.serial = Some(serial);
        self.at_rest = 0;
    }

    /// The number a map drawn now is good from.
    pub fn now(&self) -> u64 {
        self.serial.unwrap_or(0)
    }

    /// Whether something moved since `from` (`now` as it was then) that `hits` says yes to.
    pub fn moved_since(&self, from: u64, hits: impl Fn(&WorldBox) -> bool) -> bool {
        if from == self.now() {
            return false;
        }
        // (the step that led to `from` itself is to be remembered, else those after it may be forgotten)
        let Some(at) = self.steps.iter().position(|s| s.serial == from) else { return true };
        self.steps.iter().skip(at + 1).any(|s| s.moved.as_ref().map_or(true, |m| m.iter().any(&hits)))
    }

    /// Asked at every picture with shadows: after a while in which nothing moved, all is still again. True: just now.
    pub fn rest(&mut self) -> bool {
        self.at_rest = self.at_rest.saturating_add(1);
        if self.at_rest != STILL_AFTER {
            return false;
        }
        self.movers.clear();
        self.stills = self.stills.wrapping_add(1);
        true
    }

    /// The places in gInstances of what moves, sorted; empty: nothing does, or too much to be kept apart.
    pub fn moving(&self) -> Vec<u32> {
        if self.movers.len() > MOVERS {
            return Vec::new();
        }
        let mut out: Vec<u32> = self
            .movers
            .iter()
            .filter_map(|(mesh, j)| self.of.get(mesh).filter(|s| (*j as usize) < s.places.len()).map(|s| s.first + j))
            .collect();
        out.sort_unstable();
        out
    }

    /// The box the live view's maps are fitted to, the scene's being `now`: the one they have while it still holds all and is
    /// not much too large, so a thing dragged past the others' edge doesn't move every map; a side it grows on gets some room.
    pub fn fit(&mut self, now: WorldBox) -> WorldBox {
        let Some(had) = self.fitted else {
            self.fitted = Some(now);
            return now;
        };
        let size = |b: &WorldBox, k: usize| (b[k + 3] - b[k]).max(1e-3);
        let holds = (0..3).all(|k| had[k] <= now[k] && had[k + 3] >= now[k + 3]);
        let roomy = (0..3).any(|k| size(&had, k) > 1.3 * size(&now, k));
        if holds && !roomy {
            return had;
        }
        let next = if roomy {
            now
        } else {
            std::array::from_fn(|k| {
                let room = 0.08 * size(&now, k % 3);
                match k {
                    0..=2 if now[k] < had[k] => now[k] - room,
                    3..=5 if now[k] > had[k] => now[k] + room,
                    _ => had[k],
                }
            })
        };
        self.fitted = Some(next);
        next
    }
}
