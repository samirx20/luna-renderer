//! Luna Raster's pipelines (raster.rs), each made when a frame first draws with it, off the thread that draws.
//!
//! They were all made with the raster state, before its first picture, and Material's fragment shader (every node a
//! material can have and the whole Principled BSDF, some forty times Solid's) held that picture back: on a machine new to
//! this build an opened scene showed nothing for some 24 s, in Solid too. Now a frame asks for the ones it draws with
//! (`RasterPipes::ready`): Solid's few small ones are waited for, Material's are compiled aside (kernel_bank.rs) while the
//! window shows first Solid, then Material by its small shader (`MeshCore`: no node graphs, the everyday BSDF), then the
//! whole. In a scene whose materials need no more than that the small one is the whole (`core_is_enough`).
//!
//! Each has a file of its own in the driver cache folder (pipeline_cache.rs), so it is compiled once a build and driver.

use ash::vk;
use std::ffi::CString;

use crate::kernel_bank::{KernelBank, Maker, Wait};
use crate::pipeline_cache::KernelFiles;
use crate::raster::{plan_passes, PassPlan, SurfacePipe, ViewMode, FLAG_CAVITY, FLAG_REFLECT};

macro_rules! spv {
    ($file:literal) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $file))
    };
}

/// One shader stage: its SPIR-V and entry point.
#[derive(Clone, Copy)]
pub(crate) struct Stage {
    pub spv: &'static [u8],
    pub entry: &'static str,
}

const RASTER_VS: Stage = Stage { spv: spv!("raster_vs.spv"), entry: "vsRaster" };
const RASTER_FS: Stage = Stage { spv: spv!("raster_fs.spv"), entry: "fsRaster" };
const RIBBON_VS: Stage = Stage { spv: spv!("raster_ribbon_vs.spv"), entry: "vsRibbon" };
const MATERIAL_FS: Stage = Stage { spv: spv!("raster_material_fs.spv"), entry: "fsMaterial" };
const MATERIAL_CORE_FS: Stage = Stage { spv: spv!("raster_material_core_fs.spv"), entry: "fsMaterial" };
const FULLSCREEN_VS: Stage = Stage { spv: spv!("raster_fullscreen_vs.spv"), entry: "vsFullscreen" };
const BACKGROUND_FS: Stage = Stage { spv: spv!("raster_background_fs.spv"), entry: "fsBackground" };
const DECAL_VS: Stage = Stage { spv: spv!("raster_decal_vs.spv"), entry: "vsDecal" };
const DECAL_FS: Stage = Stage { spv: spv!("raster_decal_fs.spv"), entry: "fsDecal" };
const VOLUME_VS: Stage = Stage { spv: spv!("raster_volume_vs.spv"), entry: "vsVolume" };
const VOLUME_FS: Stage = Stage { spv: spv!("raster_volume_fs.spv"), entry: "fsVolume" };
const GTAO_FS: Stage = Stage { spv: spv!("raster_gtao_fs.spv"), entry: "fsGtao" };
const CAVITY_FS: Stage = Stage { spv: spv!("raster_cavity_fs.spv"), entry: "fsCavity" };
const REFLECT_FS: Stage = Stage { spv: spv!("raster_reflect_fs.spv"), entry: "fsReflect" };
const PREFILTER_CS: Stage = Stage { spv: spv!("raster_prefilter_cs.spv"), entry: "csPrefilterEnv" };

/// Every shader here, for the driver cache's key (pipeline_cache.rs shader_set_hash).
pub const SPVS: [&[u8]; 15] = [
    RASTER_VS.spv, RASTER_FS.spv, RIBBON_VS.spv, MATERIAL_FS.spv, MATERIAL_CORE_FS.spv, FULLSCREEN_VS.spv,
    BACKGROUND_FS.spv, DECAL_VS.spv, DECAL_FS.spv, VOLUME_VS.spv, VOLUME_FS.spv, GTAO_FS.spv, REFLECT_FS.spv,
    PREFILTER_CS.spv, CAVITY_FS.spv,
];

/// Luna Raster's pipelines, by what they draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RasterPipe {
    /// Solid, and Wireframe without X-ray.
    MeshSolid,
    /// Wireframe with X-ray.
    MeshXray,
    /// Material, whole.
    MeshMaterial,
    /// Material without node graphs and the BSDF's rarer lobes.
    MeshCore,
    RibbonSolid,
    RibbonXray,
    RibbonMaterial,
    RibbonCore,
    /// Subpass 1: the dome behind, depth decals, VDB proxies.
    Background,
    Decal,
    Volume,
    /// Over the finished colour: Material's corner and contact shadows, reflections in the picture.
    Gtao,
    Reflect,
    /// csPrefilterEnv: the dome's blurred atlas.
    Prefilter,
    /// Over the finished colour: Solid's Cavity.
    Cavity,
}

impl RasterPipe {
    pub const ALL: [RasterPipe; 15] = [
        RasterPipe::MeshSolid,
        RasterPipe::MeshXray,
        RasterPipe::MeshMaterial,
        RasterPipe::MeshCore,
        RasterPipe::RibbonSolid,
        RasterPipe::RibbonXray,
        RasterPipe::RibbonMaterial,
        RasterPipe::RibbonCore,
        RasterPipe::Background,
        RasterPipe::Decal,
        RasterPipe::Volume,
        RasterPipe::Gtao,
        RasterPipe::Reflect,
        RasterPipe::Prefilter,
        RasterPipe::Cavity,
    ];

    /// Its name in the bank and on disk.
    pub fn key(self) -> String {
        format!("raster_{self:?}")
    }

    fn of(key: &str) -> Option<RasterPipe> {
        Self::ALL.into_iter().find(|p| p.key() == key)
    }

    /// What it is made of; None: the one compute pipeline.
    fn desc(self) -> Option<PipeDesc> {
        use {BlendMode as B, DepthMode as D};
        Some(match self {
            Self::MeshSolid => surface(RASTER_VS, RASTER_FS, D::TestWrite),
            Self::MeshXray => surface(RASTER_VS, RASTER_FS, D::Off),
            Self::MeshMaterial => surface(RASTER_VS, MATERIAL_FS, D::TestWrite),
            Self::MeshCore => surface(RASTER_VS, MATERIAL_CORE_FS, D::TestWrite),
            Self::RibbonSolid => surface(RIBBON_VS, RASTER_FS, D::TestWrite),
            Self::RibbonXray => surface(RIBBON_VS, RASTER_FS, D::Off),
            Self::RibbonMaterial => surface(RIBBON_VS, MATERIAL_FS, D::TestWrite),
            Self::RibbonCore => surface(RIBBON_VS, MATERIAL_CORE_FS, D::TestWrite),
            Self::Background => deferred(FULLSCREEN_VS, BACKGROUND_FS, B::Off),
            Self::Decal => deferred(DECAL_VS, DECAL_FS, B::Off),
            Self::Volume => deferred(VOLUME_VS, VOLUME_FS, B::Premultiplied),
            Self::Gtao => over(GTAO_FS, B::Multiply),
            Self::Cavity => over(CAVITY_FS, B::Multiply),
            Self::Reflect => over(REFLECT_FS, B::Add),
            Self::Prefilter => return None,
        })
    }
}

/// The mesh and the strand pipeline a frame's surfaces are drawn with. `core`: Material by its small shader.
pub fn surface_pipes(surface: SurfacePipe, core: bool) -> [RasterPipe; 2] {
    use RasterPipe as P;
    match (surface, core) {
        (SurfacePipe::Opaque, _) => [P::MeshSolid, P::RibbonSolid],
        (SurfacePipe::Xray, _) => [P::MeshXray, P::RibbonXray],
        (SurfacePipe::Material, false) => [P::MeshMaterial, P::RibbonMaterial],
        (SurfacePipe::Material, true) => [P::MeshCore, P::RibbonCore],
    }
}

/// Every pipeline a frame of `plan` binds, and none it doesn't.
pub fn needed(plan: &PassPlan, core: bool) -> Vec<RasterPipe> {
    let [mesh, ribbon] = surface_pipes(plan.surface, core);
    [
        (true, mesh),
        (plan.ribbons, ribbon),
        (plan.background, RasterPipe::Background),
        (plan.decals, RasterPipe::Decal),
        (plan.volumes, RasterPipe::Volume),
        (plan.gtao, RasterPipe::Gtao),
        (plan.cavity, RasterPipe::Cavity),
        (plan.reflect, RasterPipe::Reflect),
        (plan.needs_env, RasterPipe::Prefilter),
    ]
    .into_iter()
    .filter_map(|(used, p)| used.then_some(p))
    .collect()
}

/// Made ahead when the window opens, first needed first: hair's plain one and Cavity (a first picture with them waits), then
/// Material by its small shader, then the whole of it. (Solid's mesh is waited for, `RasterPipes::ready`; strands' in
/// Material and the rarer passes' are made by the first frame that draws them.)
pub const AHEAD: [RasterPipe; 8] = [
    RasterPipe::RibbonSolid,
    RasterPipe::Cavity,
    RasterPipe::MeshCore,
    RasterPipe::Prefilter,
    RasterPipe::Background,
    RasterPipe::Gtao,
    RasterPipe::Reflect,
    RasterPipe::MeshMaterial,
];

/// What a moving Rendered view needs to be drawn as Material while its own kernels are missing, whatever the host asks of
/// Material then: reflections, contact shadows and the studio's dome with it.
pub fn stand_in_plan(ribbons: usize, decals: u32, volumes: u32) -> Option<PassPlan> {
    plan_passes(ViewMode::Material, FLAG_REFLECT | FLAG_CAVITY, ribbons, decals, volumes, true)
}

/// What a frame is drawn with when it doesn't wait for a compile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drawn {
    /// As asked.
    Asked,
    /// Material by its small shader, the whole still being compiled.
    Core,
    /// Solid, no Material shader compiled yet.
    Solid,
}

/// How a frame is drawn: as asked when its pipelines are there, else Material by its small shader, else Solid. `ready`
/// asks for pipelines: true when they can be bound now.
pub fn drawn_as(asked: &PassPlan, core: bool, mut ready: impl FnMut(&[RasterPipe]) -> Result<bool, String>) -> Result<Drawn, String> {
    if ready(&needed(asked, core))? {
        return Ok(Drawn::Asked);
    }
    if asked.surface == SurfacePipe::Material && !core && ready(&needed(asked, true))? {
        return Ok(Drawn::Core);
    }
    Ok(Drawn::Solid)
}

/// Makes them on the bank's workers.
pub struct RasterMaker {
    pub device: ash::Device,
    pub layout: vk::PipelineLayout,
    /// the surfaces' and the deferred layers' pass, and the one over the finished colour
    pub surface_pass: vk::RenderPass,
    pub over_pass: vk::RenderPass,
    pub files: KernelFiles,
}

impl Maker for RasterMaker {
    type Made = vk::Pipeline;

    fn make(&self, key: &str) -> Result<vk::Pipeline, String> {
        let pipe = RasterPipe::of(key).ok_or_else(|| format!("unknown raster pipeline '{key}'"))?;
        // (Solid's take the driver a moment and little memory, and the first picture waits for them: no helper is)
        if !matches!(pipe, RasterPipe::MeshSolid | RasterPipe::RibbonSolid) {
            self.files.aside(key)?;
        }
        self.files.with_cache(&self.device, key, |cache| match pipe.desc() {
            Some(d) => {
                let over = matches!(pipe, RasterPipe::Gtao | RasterPipe::Cavity | RasterPipe::Reflect);
                let pass = if over { self.over_pass } else { self.surface_pass };
                create_graphics_pipe(&self.device, cache, self.layout, pass, &d, key)
            }
            None => create_compute_pipe(&self.device, cache, self.layout, PREFILTER_CS, key),
        })
    }

    fn on_disk(&self, key: &str) -> bool {
        self.files.has(key)
    }

    fn discard(&self, made: vk::Pipeline) {
        unsafe { self.device.destroy_pipeline(made, None) };
    }

    fn make_ahead(&self, key: &str) -> Result<Option<vk::Pipeline>, String> {
        if self.files.aside_ahead(key)? { Ok(None) } else { self.make(key).map(Some) }
    }

    fn later(&self, keys: &[String]) {
        self.files.later(keys);
    }

    fn hurry(&self, on: bool) {
        self.files.helper().iter().for_each(|h| h.hurry(on));
    }

    fn rest(&self) {
        self.files.helper().iter().for_each(|h| h.rest(|k| self.files.has(k)));
    }

    fn stop(&self) {
        self.files.helper().iter().for_each(|h| h.stop());
    }
}

/// The pipelines made so far, and the workers that make the rest.
pub struct RasterPipes {
    bank: KernelBank<RasterMaker>,
    device: ash::Device,
    made: [vk::Pipeline; RasterPipe::ALL.len()],
    keeps: bool,
}

impl RasterPipes {
    pub fn new(maker: RasterMaker) -> Self {
        let (device, keeps) = (maker.device.clone(), maker.files.keeps());
        Self { bank: KernelBank::new(maker), device, made: [vk::Pipeline::null(); RasterPipe::ALL.len()], keeps }
    }

    /// Whether `want` can all be bound now; asks for the ones that can't. `Wait::ForAll`: they are when it returns.
    pub fn ready(&mut self, want: &[RasterPipe], wait: Wait) -> Result<bool, String> {
        let missing: Vec<String> = want.iter().filter(|p| self.get(**p) == vk::Pipeline::null()).map(|p| p.key()).collect();
        if missing.is_empty() {
            return Ok(true);
        }
        let Some(made) = self.bank.ask(&missing, wait)? else { return Ok(false) };
        for (key, pipe) in made {
            if let Some(p) = RasterPipe::of(&key) {
                self.made[p as usize] = pipe;
            }
        }
        Ok(true)
    }

    /// Whether `want` can all be bound now. Those on disk are read back on the workers for a later look; nothing is waited
    /// for, and nothing compiled. (One that fails is asked for again, and said, by the picture that needs it.)
    pub fn look(&mut self, want: &[RasterPipe]) -> bool {
        let mut all = true;
        for p in want {
            let there = self.get(*p) != vk::Pipeline::null()
                || (self.bank.on_disk(&p.key()) && matches!(self.ready(&[*p], Wait::Look), Ok(true)));
            all &= there;
        }
        all
    }

    /// Material's compiled aside now, so that they are on disk when a view asks.
    pub fn ahead(&mut self) {
        if self.keeps {
            self.bank.ahead(AHEAD.iter().map(|p| p.key()));
        }
    }

    /// For the helper: compiles one onto the disk (kernel_helper.rs).
    pub fn compiler(&self) -> impl Fn(&str) -> Result<(), String> + Send + Sync + 'static {
        self.bank.compiler()
    }

    /// The pipeline, null when no frame asked for it (`ready`).
    pub fn get(&self, p: RasterPipe) -> vk::Pipeline {
        self.made[p as usize]
    }

    /// Before the layout and the passes go; no frame in flight.
    pub fn destroy(&mut self) {
        self.bank.stop();
        for p in &mut self.made {
            unsafe { self.device.destroy_pipeline(std::mem::take(p), None) };
        }
    }
}

/// A shader module for as long as a pipeline is being made of it.
struct Module<'a> {
    device: &'a ash::Device,
    module: vk::ShaderModule,
}

impl<'a> Module<'a> {
    fn new(device: &'a ash::Device, s: Stage) -> Result<Self, String> {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(s.spv)).map_err(|e| format!("{}: SPIR-V: {e}", s.entry))?;
        let ci = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe { device.create_shader_module(&ci, None) }
            .map_err(|e| format!("create_shader_module({}): {e}", s.entry))?;
        Ok(Self { device, module })
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        unsafe { self.device.destroy_shader_module(self.module, None) };
    }
}

fn entry_name(s: Stage) -> Result<CString, String> {
    CString::new(s.entry).map_err(|e| e.to_string())
}

fn create_compute_pipe(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    cs: Stage,
    what: &str,
) -> Result<vk::Pipeline, String> {
    let name = entry_name(cs)?;
    let module = Module::new(device, cs)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module.module)
        .name(&name);
    // (raster.rs record_prefilter starts at the mean band)
    let ci = [vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DISPATCH_BASE).stage(stage).layout(layout)];
    let pipes = unsafe { device.create_compute_pipelines(cache, &ci, None) }
        .map_err(|(_, e)| format!("raster create_compute_pipelines({what}): {e}"))?;
    Ok(pipes[0])
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum DepthMode {
    /// Depth-tested and written (LESS_OR_EQUAL).
    TestWrite,
    /// No depth test or write (X-ray; subpass 1 has no depth attachment).
    Off,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlendMode {
    Off,
    /// Premultiplied over: ONE, ONE_MINUS_SRC_ALPHA.
    Premultiplied,
    /// Multiplicative AO / contact shadow: dst.rgb *= src.rgb, dst.a unchanged.
    Multiply,
    /// dst.rgb += src.rgb, dst.a unchanged.
    Add,
}

pub(crate) struct PipeDesc {
    pub vs: Stage,
    pub fs: Stage,
    pub subpass: u32,
    pub color_attachments: usize,
    pub depth: DepthMode,
    pub blend: BlendMode,
}

/// Subpass 0: colour, depth-out, pick and reflect written, opaque.
fn surface(vs: Stage, fs: Stage, depth: DepthMode) -> PipeDesc {
    PipeDesc { vs, fs, subpass: 0, color_attachments: 4, depth, blend: BlendMode::Off }
}

/// Subpass 1: colour only, no depth attachment.
fn deferred(vs: Stage, fs: Stage, blend: BlendMode) -> PipeDesc {
    PipeDesc { vs, fs, subpass: 1, color_attachments: 1, depth: DepthMode::Off, blend }
}

/// The pass over the finished colour (fsReflect, fsGtao, fsCavity).
fn over(fs: Stage, blend: BlendMode) -> PipeDesc {
    PipeDesc { vs: FULLSCREEN_VS, fs, subpass: 0, color_attachments: 1, depth: DepthMode::Off, blend }
}

pub(crate) fn create_graphics_pipe(
    device: &ash::Device,
    cache: vk::PipelineCache,
    layout: vk::PipelineLayout,
    render_pass: vk::RenderPass,
    d: &PipeDesc,
    what: &str,
) -> Result<vk::Pipeline, String> {
    let (n_vs, n_fs) = (entry_name(d.vs)?, entry_name(d.fs)?);
    let vs = Module::new(device, d.vs)?;
    let fs = Module::new(device, d.fs)?;
    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vs.module)
            .name(&n_vs),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fs.module)
            .name(&n_fs),
    ];
    let vi = vk::PipelineVertexInputStateCreateInfo::default(); // vertex pulling
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vp = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    // Double-sided (the path tracer is): no culling, so winding conventions never hide a surface.
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let one = match d.blend {
        BlendMode::Off => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(false)
            .color_write_mask(vk::ColorComponentFlags::RGBA),
        BlendMode::Premultiplied => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA),
        BlendMode::Multiply => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::DST_COLOR)
            .dst_color_blend_factor(vk::BlendFactor::ZERO)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ZERO)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA),
        BlendMode::Add => vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::ONE)
            .dst_color_blend_factor(vk::BlendFactor::ONE)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ZERO)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA),
    };
    let blends = vec![one; d.color_attachments];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
    let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
    let ds = match d.depth {
        DepthMode::TestWrite => vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(true)
            .depth_write_enable(true)
            .depth_compare_op(vk::CompareOp::LESS_OR_EQUAL),
        DepthMode::Off => vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(false)
            .depth_write_enable(false)
            .depth_compare_op(vk::CompareOp::ALWAYS),
    };
    let ci = [vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vi)
        .input_assembly_state(&ia)
        .viewport_state(&vp)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(layout)
        .render_pass(render_pass)
        .subpass(d.subpass)];
    let pipes = unsafe {
        device.create_graphics_pipelines(cache, &ci, None)
    }
    .map_err(|(_, e)| format!("raster create_graphics_pipelines({what}): {e}"))?;
    Ok(pipes[0])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::FLAG_XRAY;
    use RasterPipe as P;

    fn plan(mode: ViewMode, flags: u32, ribbons: usize) -> PassPlan {
        plan_passes(mode, flags, ribbons, 0, 0, true).unwrap()
    }

    #[test]
    fn a_stand_in_finds_all_it_binds_made_ahead() {
        // whatever Material is asked with once the view moves, the look before it asked for the same or more
        for (flags, ribbons, dome) in [(0, 0, true), (FLAG_REFLECT, 0, true), (FLAG_CAVITY, 2, false), (FLAG_CAVITY | FLAG_REFLECT, 2, true)] {
            let ahead = needed(&stand_in_plan(ribbons, 0, 0).unwrap(), false);
            let drawn = needed(&plan_passes(ViewMode::Material, flags, ribbons, 0, 0, dome).unwrap(), false);
            assert!(drawn.iter().all(|p| ahead.contains(p)), "{drawn:?} of {ahead:?}");
        }
    }

    #[test]
    fn solid_needs_one_small_pipeline() {
        assert_eq!(needed(&plan(ViewMode::Solid, 0, 0), false), [P::MeshSolid]);
        assert_eq!(needed(&plan(ViewMode::Solid, FLAG_CAVITY, 0), false), [P::MeshSolid, P::Cavity]);
        assert_eq!(needed(&plan(ViewMode::Solid, 0, 2), false), [P::MeshSolid, P::RibbonSolid]);
        // hair's first picture is waited for (Solid stands in for Material too): the window makes its pipeline ahead
        assert!(AHEAD.contains(&P::RibbonSolid));
        assert_eq!(needed(&plan(ViewMode::Wireframe, FLAG_XRAY, 0), false), [P::MeshXray]);
    }

    #[test]
    fn material_needs_the_strands_shader_only_with_strands() {
        let flags = FLAG_CAVITY | FLAG_REFLECT;
        let m = needed(&plan(ViewMode::Material, flags, 0), false);
        assert_eq!(m, [P::MeshMaterial, P::Background, P::Gtao, P::Reflect, P::Prefilter]);
        assert!(needed(&plan(ViewMode::Material, flags, 1), true).contains(&P::RibbonCore));
        // what the window makes ahead is all a Material view without strands draws with, small and whole
        for core in [true, false] {
            assert!(needed(&plan(ViewMode::Material, flags, 0), core).iter().all(|p| AHEAD.contains(p)));
        }
    }

    /// A new machine's first Material view: what each picture is drawn with while its shaders come one by one, and how
    /// many pipelines the first picture waited for.
    #[test]
    fn a_view_is_drawn_from_the_first_ask_and_grows_into_material() {
        let asked = plan(ViewMode::Material, 0, 0);
        let mut made: Vec<P> = vec![];
        let as_of = |made: &[P]| drawn_as(&asked, false, |want| Ok(want.iter().all(|p| made.contains(p)))).unwrap();
        assert_eq!(as_of(&made), Drawn::Solid);
        made.extend([P::Prefilter, P::Background, P::MeshCore]);
        assert_eq!(as_of(&made), Drawn::Core);
        made.push(P::MeshMaterial);
        assert_eq!(as_of(&made), Drawn::Asked);
        // a scene whose materials need no more: the small one is as asked
        let core = drawn_as(&asked, true, |want| Ok(!want.contains(&P::MeshMaterial))).unwrap();
        assert_eq!(core, Drawn::Asked);
    }

    #[test]
    fn a_failed_pipeline_is_said() {
        assert!(drawn_as(&plan(ViewMode::Material, 0, 0), false, |_| Err("bad".into())).is_err());
    }

    #[test]
    fn each_has_its_own_name_and_place() {
        for (i, p) in P::ALL.into_iter().enumerate() {
            assert_eq!(p as usize, i);
            assert_eq!(P::of(&p.key()), Some(p));
        }
        assert_eq!(P::of("wf_exit"), None);
    }
}
