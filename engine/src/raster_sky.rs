//! The sky's soft shadow in Luna Raster's Material (shaders/raster_sky.slang): how much of the dome's light reaches a
//! point, from depth maps of the scene seen from `SKY_DIRS` directions of the sky.
//!
//! - The directions follow a low-discrepancy sequence (Roberts' R2) through the sky picture's brightness (`SkyTable`):
//!   a bright side of the sky, or its sun, gets more of them, each carries the light it stands for, and each is as wide
//!   as its share of the sky, which sets how soft its shadow is.
//! - The maps stand still in the world: they are fitted to the scene, not to the camera, so a moving camera redraws none
//!   of them and nothing in them flickers. A large scene has finer maps too (`sky_levels`), around the place the camera
//!   looks at; they move on only when it has gone some way (`sky_centre`).
//! - A map is drawn again when something that moved reaches into it (shadow_watch.rs), or the sky or its place changed;
//!   no more triangles a picture than keep a moving view smooth (`redraw_count`). One drawn before stays good
//!   with the matrix it was drawn by until then.
//! - While the view rests, and over a still's frames, the oldest directions give way to the next of the sequence: the
//!   pictures' mean then holds many more directions than there are maps.
//! - Depth maps alone, no traced rays, on every card: one answer everywhere, and no ray tracing structures to hold.

use ash::vk;
use glam::{Mat4, Vec3};

use crate::mem::GpuBuffer;
use crate::raster_shadow::{
    aabb_corners, draw_layers, linear_filter, make_atlas, map_sampler, shadow_pipeline, shadow_render_pass, Caster, GpuShadowLayer,
    LayerDraw, LayerMats, ShadowAtlas, SHADOW_LAYERS_MAX,
};
use crate::shadow_watch::{reaches, ShadowWatch};
use crate::vk_ctx::VkContext;

/// Directions of the sky with a map at a time (raster_sky.slang SKY_DIRS).
pub const SKY_DIRS: usize = 16;
/// The sets of maps a large scene has at most, each finer than the one before.
pub const SKY_LEVELS_MAX: usize = 3;
/// Their layers in gShadowLayers, after the lights' own.
pub const SKY_LAYERS_MAX: usize = SKY_DIRS * SKY_LEVELS_MAX;
/// RasterPush.shadowLight while a sky map is drawn: no light, so no light linking (raster_shadow.slang shadowCasts).
pub const SKY_LIGHT: u32 = u32::MAX;
/// 16 bits: every Vulkan card draws and reads it, half the lights' maps.
const SKY_FORMAT: vk::Format = vk::Format::D16_UNORM;

/// The share of the directions that follow the brightness; the rest are spread evenly, so a dim part is never left out.
const BRIGHT_SHARE: f64 = 0.7;
/// The table's larger side: a cell of 1.4 degrees.
const TABLE_SIDE: usize = 256;
/// A direction is no wider than this (the tangent of its half-angle).
const WIDEST: f32 = 0.6;
/// A set of maps this far across (its radius, m) is fine enough.
const FINE_RADIUS: f32 = 12.0;
/// How much finer each set is than the one before, at least: a wider scene's sets are as far apart as it takes for the
/// last to be this fine.
const LEVEL_STEP: f32 = 6.0;
/// How far along the light a finer set's maps reach each way, in their radii: the 16 bits then tell its small things
/// apart, however wide the scene. What stands nearer the sky still casts, from the range's edge.
const FINE_DEPTH: f32 = 8.0;

/// Triangles drawn into the maps in one picture: of a moving view; of a resting one; and no more than this together, so
/// the card is never held long enough for the system to take it away.
const MOVING_TRIS: u64 = 2_000_000;
const MOVING_ONE_MAP: u64 = 6_000_000;
const RESTING_TRIS: u64 = 40_000_000;
const TOGETHER_TRIS: u64 = 150_000_000;
/// New directions for each of a still's frames.
const STILL_TRIS: u64 = 60_000_000;
/// Material pictures in a row without a sky after which the maps are given back.
const SKYLESS_PICTURES_LET_GO: u32 = 8;

/// The side of a map by the card's memory. 16 maps: 8 MiB at 512, 32 MiB at 1024; three times that at most.
pub fn sky_map_size(total_vram: u64) -> u32 {
    crate::raster_shadow::shadow_map_size(total_vram) / 2
}

/// The sky's brightness, by which its directions are chosen: the dome picture's mean colour over a coarse grid of cells
/// (row 0 = the zenith, as the picture), and the running sums that pick one.
pub struct SkyTable {
    w: usize,
    h: usize,
    rgb: Vec<[f32; 3]>,
    /// Up to and with row y: the chance of a direction in it.
    rows: Vec<f64>,
    /// Up to and with cell x of its row, of the whole.
    cells: Vec<f64>,
}

/// A direction of the sky: towards it (world), the light it stands for a colour, the tangent of its half-angle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkyDir {
    pub to_sky: Vec3,
    pub light: [f32; 3],
    pub spread: f32,
}

impl SkyTable {
    /// A sky of one colour.
    pub fn even() -> SkyTable {
        SkyTable::from_cells(64, 32, vec![[1.0; 3]; 64 * 32])
    }

    /// Of a dome picture (its RGBA32F pixels as bytes).
    pub fn of_picture(w: u32, h: u32, pixels: &[u8]) -> SkyTable {
        let (w, h) = (w.max(1) as usize, h.max(1) as usize);
        if pixels.len() < w * h * 16 {
            return SkyTable::even();
        }
        let step = w.max(h).div_ceil(TABLE_SIDE).max(1);
        let (cw, ch) = (w.div_ceil(step), h.div_ceil(step));
        let mut rgb = vec![[0.0f32; 3]; cw * ch];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
        let share = ch.div_ceil(threads);
        std::thread::scope(|s| {
            for (part, out) in rgb.chunks_mut(share * cw).enumerate() {
                s.spawn(move || {
                    for (i, cell) in out.iter_mut().enumerate() {
                        let (cx, cy) = (i % cw, part * share + i / cw);
                        *cell = cell_mean(pixels, w, cx * step..((cx + 1) * step).min(w), cy * step..((cy + 1) * step).min(h));
                    }
                });
            }
        });
        SkyTable::from_cells(cw, ch, rgb)
    }

    fn from_cells(w: usize, h: usize, rgb: Vec<[f32; 3]>) -> SkyTable {
        let luma = |c: &[f32; 3]| 0.2126 * f64::from(c[0]) + 0.7152 * f64::from(c[1]) + 0.0722 * f64::from(c[2]);
        let total: f64 = (0..h).map(|y| solid(w, h, y) * rgb[y * w..(y + 1) * w].iter().map(luma).sum::<f64>()).sum();
        let bright = if total > 0.0 { BRIGHT_SHARE } else { 0.0 };
        let (mut rows, mut cells) = (Vec::with_capacity(h), Vec::with_capacity(w * h));
        let mut whole = 0.0f64;
        for y in 0..h {
            let omega = solid(w, h, y);
            let mut row = 0.0f64;
            for c in &rgb[y * w..(y + 1) * w] {
                row += omega * ((1.0 - bright) / (4.0 * std::f64::consts::PI) + bright * luma(c) / total.max(f64::MIN_POSITIVE));
                cells.push(row);
            }
            whole += row;
            rows.push(whole);
        }
        SkyTable { w, h, rgb, rows, cells }
    }

    /// The direction for the point (a, b) of the unit square, the dome turned by `turn`; one of `of` that share the sky.
    fn at(&self, a: f64, b: f64, turn: f32, of: usize) -> SkyDir {
        let (w, h) = (self.w, self.h);
        let want = a * self.rows[h - 1];
        let y = self.rows.partition_point(|&s| s <= want).min(h - 1);
        let above = if y > 0 { self.rows[y - 1] } else { 0.0 };
        let in_y = ((want - above) / (self.rows[y] - above).max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
        let row = &self.cells[y * w..(y + 1) * w];
        let want = b * row[w - 1];
        let x = row.partition_point(|&s| s <= want).min(w - 1);
        let left = if x > 0 { row[x - 1] } else { 0.0 };
        let chance = (row[x] - left).max(f64::MIN_POSITIVE);
        let in_x = ((want - left) / chance).clamp(0.0, 1.0);
        // chance per steradian
        let density = chance / self.rows[h - 1].max(f64::MIN_POSITIVE) / solid(w, h, y);
        let (u, v) = ((x as f64 + in_x) / w as f64, (y as f64 + in_y) / h as f64);
        // raster_sky.slang's directions are the dome's own: lights.slang domeUvToDir
        let phi = ((u - 0.25) * std::f64::consts::TAU) as f32;
        let theta = (v * std::f64::consts::PI) as f32;
        let d = Vec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
        let (s, c) = (-turn).sin_cos();
        let to_sky = Vec3::new(c * d.x + s * d.z, d.y, -s * d.x + c * d.z).normalize_or(Vec3::Y);
        let share = (1.0 / (of.max(1) as f64 * density)).min(std::f64::consts::PI);
        let spread = (1.0 - share / std::f64::consts::TAU).clamp(0.05, 1.0).acos().tan() as f32;
        let rgb = self.rgb[y * w + x];
        SkyDir { to_sky, light: rgb.map(|c| (f64::from(c) / density) as f32), spread: spread.min(WIDEST) }
    }

    /// The sequence's `index`-th direction.
    pub fn direction(&self, index: u32, turn: f32, of: usize) -> SkyDir {
        let n = f64::from(index);
        let a = (0.5 + n * 0.754_877_666_246_692_8).fract();
        let b = (0.5 + n * 0.569_840_290_998_053_3).fract();
        self.at(a, b, turn, of)
    }
}

/// The solid angle of a cell of row `y`.
fn solid(w: usize, h: usize, y: usize) -> f64 {
    let edge = |k: usize| (std::f64::consts::PI * k as f64 / h as f64).cos();
    std::f64::consts::TAU / w as f64 * (edge(y) - edge(y + 1)).max(1e-12)
}

fn cell_mean(pixels: &[u8], w: usize, xs: std::ops::Range<usize>, ys: std::ops::Range<usize>) -> [f32; 3] {
    let mut sum = [0.0f64; 3];
    let n = (xs.len() * ys.len()).max(1) as f64;
    for y in ys {
        for x in xs.clone() {
            let at = (y * w + x) * 16;
            for (k, s) in sum.iter_mut().enumerate() {
                let b = at + k * 4;
                let v = f32::from_le_bytes([pixels[b], pixels[b + 1], pixels[b + 2], pixels[b + 3]]);
                if v.is_finite() && v > 0.0 {
                    *s += f64::from(v);
                }
            }
        }
    }
    sum.map(|s| (s / n) as f32)
}

/// The radius each set of maps covers, the whole scene's first. The scene's is rounded up in steps of a fifth, so a small
/// change of its box keeps the maps' scale.
pub fn sky_levels(scene_radius: f32) -> Vec<f32> {
    let r = scene_radius.max(0.01);
    let mut at = 1.2f32.powf((r.ln() / 1.2f32.ln()).ceil()).max(r);
    let mut out = vec![at];
    let step = (at / FINE_RADIUS).powf(1.0 / (SKY_LEVELS_MAX - 1) as f32).max(LEVEL_STEP);
    while at > FINE_RADIUS * 1.01 && out.len() < SKY_LEVELS_MAX {
        at = (at / step).max(FINE_RADIUS * 0.5);
        out.push(at);
    }
    out
}

/// Where a finer set of maps stands: ahead of the eye, inside the scene's box, on a grid; `now` as long as it is near
/// enough to that (None: found anew, as a still does, so its picture never hangs on what was looked at before).
pub fn sky_centre(view: Mat4, scene: [f32; 6], radius: f32, now: Option<Vec3>) -> Vec3 {
    let (lo, hi) = (Vec3::new(scene[0], scene[1], scene[2]), Vec3::new(scene[3], scene[4], scene[5]));
    let back = view.inverse();
    let eye = back.transform_point3(Vec3::ZERO);
    let ahead = back.transform_vector3(-Vec3::Z).normalize_or(-Vec3::Z);
    // from outside, the way to the box first
    let mut enter = 0.0f32;
    let mut leave = f32::MAX;
    for k in 0..3 {
        if ahead[k].abs() > 1e-6 {
            let (a, b) = ((lo[k] - eye[k]) / ahead[k], (hi[k] - eye[k]) / ahead[k]);
            enter = enter.max(a.min(b));
            leave = leave.min(a.max(b));
        }
    }
    let enter = if enter <= leave { enter } else { 0.0 };
    let want = (eye + ahead * (enter + 0.6 * radius)).clamp(lo.min(hi), hi.max(lo));
    if let Some(c) = now.filter(|c| (*c - want).length() < 0.5 * radius) {
        return c;
    }
    let cell = radius / 8.0;
    (want / cell).round() * cell
}

/// One map: the scene along the light from `to_sky`, `radius` around `centre`, as deep as the whole scene reaches, so all
/// that casts is in it and every point beneath it can be asked; or, a finer set's, `reach` each way of the centre.
pub fn sky_layer(to_sky: Vec3, centre: Vec3, radius: f32, scene: &[Vec3; 8], reach: Option<f32>) -> LayerMats {
    let dir = -to_sky;
    let up = if dir.y.abs() < 0.99 { Vec3::Y } else { Vec3::X };
    let view = Mat4::look_to_rh(centre, dir, up);
    let along = scene.iter().map(|c| (*c - centre).dot(dir));
    let (lo, hi) = along.fold((f32::MAX, f32::MIN), |(a, b), s| (a.min(s), b.max(s)));
    let margin = 0.01 + 0.002 * (hi - lo).max(0.0);
    let (mut near, mut far) = (lo - margin, hi + margin);
    if let Some(r) = reach {
        (near, far) = (near.max(-r), far.min(r).max(near.max(-r) + margin));
    }
    let proj = Mat4::orthographic_rh(-radius, radius, -radius, radius, near, far);
    LayerMats { view, proj, ortho: true, near, far, scale: radius }
}

/// What a picture is, to the sky's maps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkyPace {
    /// A moving view's, or the first of a resting one.
    Moving,
    /// A resting view's next one; `more`: its mean still takes pictures in.
    Resting { more: bool },
    /// A frame of a still, its first or a later one.
    Still { first: bool },
}

pub struct SkyInputs<'a> {
    pub table: &'a SkyTable,
    /// Says which sky `table` is.
    pub dome: u64,
    /// The dome's turn about the vertical (gCam.domeParams.x).
    pub turn: f32,
    pub view: Mat4,
    /// The scene's world box.
    pub scene: [f32; 6],
    pub watch: &'a ShadowWatch,
    /// The triangles one map draws.
    pub tris: u64,
    pub pace: SkyPace,
    pub size: u32,
}

/// What a map shows; drawn again when it differs.
#[derive(Clone, Copy, Debug, PartialEq)]
struct SkyKey {
    index: u32,
    centre: Vec3,
    radius: f32,
    dome: u64,
    turn: f32,
}

/// A map as last drawn.
#[derive(Clone, Copy, Debug)]
struct SkyMap {
    key: SkyKey,
    vp: Mat4,
    /// What moved is looked at up to here (ShadowWatch::now); `stale`: some of it reached into the map since it was drawn.
    looked: u64,
    stale: bool,
}

/// This picture's part: the maps to draw, and whether they put right what it showed (a mean then starts again), not only
/// add a direction to it.
#[derive(Clone, Debug, Default)]
pub struct SkyStep {
    pub draw: Vec<u32>,
    pub renewed: bool,
}

/// How many of `due` maps of `tris` triangles each this picture draws.
pub fn redraw_count(pace: SkyPace, tris: u64, due: usize) -> usize {
    let tris = tris.max(1);
    let n = match pace {
        SkyPace::Moving => (MOVING_TRIS / tris).max(u64::from(tris <= MOVING_ONE_MAP)),
        // (all of them within a few pictures: the window asks for eight)
        SkyPace::Resting { .. } => (RESTING_TRIS / tris).max(due.div_ceil(3) as u64).min((TOGETHER_TRIS / tris).max(1)),
        SkyPace::Still { .. } => due as u64,
    };
    (n as usize).min(due)
}

/// How many new directions a picture takes in once every map is right.
fn next_directions(pace: SkyPace, tris: u64, levels: usize) -> usize {
    let a_direction = tris.max(1) * levels as u64;
    let n = match pace {
        SkyPace::Moving | SkyPace::Resting { more: false } | SkyPace::Still { first: true } => 0,
        SkyPace::Resting { more: true } => (RESTING_TRIS / a_direction).max(u64::from(a_direction <= TOGETHER_TRIS)),
        SkyPace::Still { first: false } => (STILL_TRIS / a_direction).max(1),
    };
    (n as usize).min(SKY_DIRS)
}

/// The maps, what each shows, and their own pass, pipelines and sampler (made by the first sky).
pub struct SkyGpu {
    layout: vk::PipelineLayout,
    made: Option<SkyPipes>,
    pass: vk::RenderPass,
    pub sampler: vk::Sampler,
    atlas: Option<ShadowAtlas>,
    /// The sequence's first direction with a map; the next SKY_DIRS - 1 have the others, each in the place its number
    /// leaves over SKY_DIRS.
    base: u32,
    centres: Vec<Vec3>,
    drawn: Vec<Option<SkyMap>>,
    /// gShadowLayers' sky part (a map not drawn yet: its direction, and texel.y = 0).
    records: Vec<GpuShadowLayer>,
    levels: usize,
    skyless: u32,
}

struct SkyPipes {
    mesh: vk::Pipeline,
    ribbon: vk::Pipeline,
}

impl SkyGpu {
    /// `layout` is Luna Raster's pipeline layout.
    pub fn new(ctx: &VkContext, layout: vk::PipelineLayout) -> Result<Self, String> {
        let pass = shadow_render_pass(ctx, SKY_FORMAT, false)?;
        let sampler = map_sampler(ctx, linear_filter(ctx, SKY_FORMAT))?;
        let atlas = make_atlas(ctx, pass, SKY_FORMAT, 1, 1)?;
        Ok(Self {
            layout,
            made: None,
            pass,
            sampler,
            atlas: Some(atlas),
            base: 0,
            centres: Vec::new(),
            drawn: Vec::new(),
            records: Vec::new(),
            levels: 0,
            skyless: 0,
        })
    }

    /// The pass its maps are drawn in.
    pub fn pass(&self) -> vk::RenderPass {
        self.pass
    }

    pub fn atlas_view(&self) -> vk::ImageView {
        self.atlas.as_ref().map_or(vk::ImageView::null(), |a| a.view)
    }

    /// The sets of maps in use (0: no sky was prepared).
    pub fn levels(&self) -> u32 {
        self.levels as u32
    }

    /// Bytes the maps take on the card.
    pub fn bytes(&self) -> u64 {
        self.atlas.as_ref().map_or(0, |a| a.bytes())
    }

    /// This picture's maps: makes them when there are none of this size, chooses which to draw, and writes their
    /// matrices into `layers` (gShadowLayers, one no frame in flight reads). The caller binds the set afterwards.
    pub fn prepare(
        &mut self,
        ctx: &VkContext,
        inp: &SkyInputs,
        (vs, ribbon_vs, fs): (vk::ShaderModule, vk::ShaderModule, vk::ShaderModule),
        layers: &GpuBuffer,
    ) -> Result<SkyStep, String> {
        self.skyless = 0;
        if self.made.is_none() {
            let (dev, cache) = (&ctx.device, ctx.pipeline_cache);
            let mesh = shadow_pipeline(dev, cache, self.layout, self.pass, (vs, "vsShadow"), (fs, "fsShadow"), ctx.supports_depth_clamp)?;
            let ribbon = shadow_pipeline(dev, cache, self.layout, self.pass, (ribbon_vs, "vsShadowRibbon"), (fs, "fsShadow"), ctx.supports_depth_clamp)?;
            self.made = Some(SkyPipes { mesh, ribbon });
        }
        let corners = aabb_corners(inp.scene);
        let middle = (corners[0] + corners[7]) * 0.5;
        let radii = sky_levels((corners[7] - corners[0]).length() * 0.5);
        let need = (radii.len() * SKY_DIRS) as u32;
        if self.atlas.as_ref().map_or(true, |a| a.size != inp.size || a.layers < need) {
            ctx.wait_in_flight()?;
            self.levels = 0;
            self.drawn.clear();
            let made = make_atlas(ctx, self.pass, SKY_FORMAT, inp.size, need)?;
            if let Some(old) = self.atlas.replace(made) {
                old.destroy(ctx);
            }
        }
        if self.levels != radii.len() {
            self.levels = radii.len();
            self.drawn.resize(need as usize, None);
            self.centres.clear();
        }
        self.records.resize(need as usize, GpuShadowLayer::default());

        let anew = inp.pace == SkyPace::Still { first: true };
        if anew {
            self.base = 0;
        }
        let hold = |k: usize| if anew { None } else { self.centres.get(k).copied() };
        self.centres = radii
            .iter()
            .enumerate()
            .map(|(k, &r)| if k == 0 { middle } else { sky_centre(inp.view, inp.scene, r, hold(k)) })
            .collect();

        for d in self.drawn.iter_mut().flatten() {
            d.stale = d.stale || inp.watch.moved_since(d.looked, |b| reaches(b, &d.vp, false));
            d.looked = inp.watch.now();
        }
        let mut due = self.due(inp, &radii);
        let renewed = !due.is_empty();
        if renewed {
            // those with nothing to show yet first, the whole scene's before the finer
            due.sort_by_key(|&i| (self.drawn[i as usize].is_some(), i));
            due.truncate(redraw_count(inp.pace, inp.tris, due.len()));
        } else {
            self.base = self.base.wrapping_add(next_directions(inp.pace, inp.tris, self.levels) as u32);
            due = self.due(inp, &radii);
        }
        for i in 0..need {
            let drawing = due.contains(&i);
            if !drawing && self.drawn[i as usize].is_some() {
                continue;
            }
            let key = self.key(inp, &radii, i);
            let dir = inp.table.direction(key.index, inp.turn, SKY_DIRS);
            let finer = ctx.supports_depth_clamp && i as usize >= SKY_DIRS;
            let reach = finer.then_some(FINE_DEPTH * key.radius);
            let mats = sky_layer(dir.to_sky, key.centre, key.radius, &corners, reach);
            let mut rec = mats.gpu(inp.size);
            rec.texel[1] = if drawing { 1.0 } else { 0.0 };
            rec.texel[2] = inp.size as f32;
            rec.texel[3] = 1.0 / inp.size as f32;
            rec.sky = [dir.light[0], dir.light[1], dir.light[2], dir.spread];
            self.records[i as usize] = rec;
            if drawing {
                self.drawn[i as usize] = Some(SkyMap { key, vp: mats.vp(), looked: inp.watch.now(), stale: false });
            }
        }
        layers.write_mapped_at(SHADOW_LAYERS_MAX * std::mem::size_of::<GpuShadowLayer>(), bytemuck::cast_slice(&self.records));
        Ok(SkyStep { renewed: renewed && !due.is_empty(), draw: due })
    }

    /// What layer `i` is to show.
    fn key(&self, inp: &SkyInputs, radii: &[f32], i: u32) -> SkyKey {
        let (dirs, slot, level) = (SKY_DIRS as u32, i % SKY_DIRS as u32, i as usize / SKY_DIRS);
        // the one number of base .. base + SKY_DIRS that falls on this place
        let index = self.base + (slot + dirs - self.base % dirs) % dirs;
        SkyKey { index, centre: self.centres[level], radius: radii[level], dome: inp.dome, turn: inp.turn }
    }

    fn due(&self, inp: &SkyInputs, radii: &[f32]) -> Vec<u32> {
        let good = |i: u32| self.drawn[i as usize].is_some_and(|d| !d.stale && d.key == self.key(inp, radii, i));
        (0..(radii.len() * SKY_DIRS) as u32).filter(|&i| !good(i)).collect()
    }

    /// Forgets what the maps hold (a frame that was to draw them failed).
    pub fn invalidate(&mut self) {
        self.drawn.iter_mut().for_each(|d| *d = None);
    }

    /// A Material picture without a sky: after a few in a row the maps are given back.
    pub fn without(&mut self, ctx: &VkContext) -> Result<(), String> {
        self.skyless = self.skyless.saturating_add(1);
        if self.skyless == SKYLESS_PICTURES_LET_GO {
            self.release(ctx)?;
        }
        Ok(())
    }

    /// Gives the maps back for one of a single texel (the set names one always).
    pub fn release(&mut self, ctx: &VkContext) -> Result<(), String> {
        if self.atlas.as_ref().is_some_and(|a| a.size <= 1) {
            return Ok(());
        }
        ctx.wait_in_flight()?;
        let small = make_atlas(ctx, self.pass, SKY_FORMAT, 1, 1)?;
        if let Some(old) = self.atlas.replace(small) {
            old.destroy(ctx);
        }
        self.drawn.clear();
        self.records.clear();
        self.levels = 0;
        Ok(())
    }

    /// Draws `maps` (outside any render pass, before Luna Raster's). `cut_pipe`: RasterPipe::SkyCut.
    ///
    /// # Safety
    /// `cmd` is recording; `set` is Luna Raster's set, bound to this frame's buffers.
    pub unsafe fn record(
        &self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        casters: &[Caster],
        maps: &[u32],
        cut_pipe: vk::Pipeline,
    ) {
        let (Some(atlas), Some(p)) = (self.atlas.as_ref(), self.made.as_ref()) else { return };
        let draws: Vec<LayerDraw> =
            maps.iter().map(|&map| LayerDraw { map, layer: SHADOW_LAYERS_MAX as u32 + map, light: SKY_LIGHT }).collect();
        draw_layers(ctx, cmd, self.layout, set, self.pass, [p.mesh, p.ribbon, cut_pipe], atlas, casters, &draws);
    }

    pub fn destroy(mut self, ctx: &VkContext) {
        if let Some(a) = self.atlas.take() {
            a.destroy(ctx);
        }
        unsafe {
            if let Some(p) = self.made.take() {
                ctx.device.destroy_pipeline(p.mesh, None);
                ctx.device.destroy_pipeline(p.ribbon, None);
            }
            ctx.device.destroy_sampler(self.sampler, None);
            ctx.device.destroy_render_pass(self.pass, None);
        }
    }
}

/// The parts a still's maps are drawn in, each one submission, none of them long.
pub fn in_parts(maps: &[u32], tris: u64) -> std::slice::Chunks<'_, u32> {
    maps.chunks((TOGETHER_TRIS / tris.max(1)).clamp(1, SKY_LAYERS_MAX as u64) as usize)
}
