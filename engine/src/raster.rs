//! Luna Raster: the viewport's solid / wireframe / material / pick pass (shaders/raster.slang).
//!
//! A plain Vulkan graphics render pass over the scene buffers the path tracer already uploads (instances,
//! vertices, indices, materials, bindless textures, SVM bytecode, lights, the dome): no ray tracing, so it runs on
//! every Vulkan 1.3 GPU, and while the viewport is not `rendered` the path tracer's BLAS / TLAS are not built at all
//! (`accel_policy`), so sculpting and orbiting never wait on an acceleration-structure build.
//!
//! The descriptor set uses the path tracer's own binding numbers (common.slang, LUNA_RASTER profile) for what both
//! read, so `material` mode runs Luna's exact material code (bsdf.slang evaluateMaterial: textures, the SVM graph,
//! bump; evalBsdf) in ONE fragment pipeline made at startup: never a pipeline per material.
//!
//! Subpass 0 draws the surfaces (meshes; hair as camera-facing ribbons) into colour
//! RGBA32F, depth-out R32F, pick RGBA32UI and D32. Subpass 1 reads depth-out, pick and colour back as input
//! attachments for the deferred layers: the dome behind (material mode), depth decals (Storm's, against Luna's
//! depth), VDB volume proxies. Colour and depth are then copied into the renderer's presentation targets, the images
//! the native view already imports, so the raster frame reaches the Qt viewport through the same zero-copy path as a
//! path-traced one. The pick attachment stays behind for `read_region` (a few pixels through a tiny staging buffer).

use ash::vk;
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};
use std::borrow::Cow;

use crate::line_gpu::{LineGpu, LinePush};
use crate::mem::{GpuBuffer, GpuImage};
use crate::outline::{Outline, OutlineAsk, Shown};
use crate::pipeline_cache::KernelFiles;
use crate::raster_pipes::{surface_pipes, RasterMaker, RasterPipe, RasterPipes};
use crate::raster_shadow::{ShadowGpu, ShadowSetup};
use crate::scene_geometry::{mask_changes, MaskRun};
use crate::two_sizes::{Turn, TwoSizes};
use crate::vk_ctx::VkContext;

const SPV_RASTER_ACCUM_CS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/raster_accum_cs.spv"));

/// The renderer's presentation colour (FrameTargets.out_color, imported by GL as GL_RGBA32F).
pub const COLOR_FORMAT: vk::Format = vk::Format::R32G32B32A32_SFLOAT;
/// The renderer's presentation depth (FrameTargets.out_depth, R32F; the host writes it as the window depth).
pub const DEPTH_OUT_FORMAT: vk::Format = vk::Format::R32_SFLOAT;
/// primId-style ids: x = object id (tagged), y = instance in mesh, z = triangle in mesh, w = the smooth normal for the
/// deferred decals (raster.slang packDecalNormal; 0 = none), which read_region's callers never see (map_pick_elements).
pub const PICK_FORMAT: vk::Format = vk::Format::R32G32B32A32_UINT;
/// What a smooth surface mirrors, and about which normal (raster.slang packReflect; 0 = nothing), for fsReflect.
pub const REFLECT_FORMAT: vk::Format = vk::Format::R32G32_UINT;
pub const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
/// The prefiltered dome atlas (csPrefilterEnv), storage-written and sampled: RGBA16F, whose storage use and linear
/// filtering Vulkan requires of every GPU (RGBA32F filtering is optional).
pub const ENV_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
/// Pick target's background (and an absent hit's) object id.
pub const PICK_NONE: u32 = 0xFFFF_FFFF;

/// raster.slang SHADE_* (RasterUniforms.params.x).
pub const SHADE_SOLID: u32 = 0;
pub const SHADE_WIRE: u32 = 1;
pub const SHADE_MATERIAL: u32 = 2;

/// raster.slang FLAG_* (RasterUniforms.params.y).
pub const FLAG_XRAY: u32 = 1;
pub const FLAG_CAVITY: u32 = 2;
pub const FLAG_WIRE_OVERLAY: u32 = 4;
pub const FLAG_HAS_MASK: u32 = 8;
pub const FLAG_TEXTURED: u32 = 16;
pub const FLAG_SINGLE_COLOR: u32 = 32;
/// Material mode: smooth surfaces mirror what the picture shows (fsReflect; the shaders read no bit of it).
pub const FLAG_REFLECT: u32 = 64;
/// Solid and Material: a face seen from its back is red (Blender's Face Orientation).
pub const FLAG_FLIPPED: u32 = 128;
/// Solid: every surface its own colour, unshaded (Blender's Solid › Lighting › Flat).
pub const FLAG_FLAT: u32 = 256;
/// The flags a host may set (rt_set_raster_options); HAS_MASK is the renderer's own.
pub const HOST_FLAGS: u32 =
    FLAG_XRAY | FLAG_CAVITY | FLAG_WIRE_OVERLAY | FLAG_TEXTURED | FLAG_SINGLE_COLOR | FLAG_REFLECT | FLAG_FLIPPED | FLAG_FLAT;

/// raster.slang ENV_* (RasterUniforms.counts.w).
pub const ENV_PREFILTERED: u32 = 1;
pub const ENV_SHOW_DOME: u32 = 2;
/// raster.slang ENV_W / ENV_H / ENV_LEVELS: the prefiltered dome atlas is ENV_W x (ENV_H * ENV_LEVELS).
pub const ENV_W: u32 = 128;
pub const ENV_H: u32 = 64;
pub const ENV_LEVELS: u32 = 7;
/// raster.slang ENV_MEAN_BAND, the atlas's last band: the dome's own means, which the other bands are summed from.
pub const ENV_MEAN_BAND: u32 = 6;

/// Object-id tag of a hair / curves mesh (rt_set_mesh), drawn as ribbons in raster.
pub const OBJECT_TAG_HAIR: u32 = 0x8000_0000;

/// At most this many analytic lights are evaluated per material-mode pixel (raster.slang caps the loop too).
pub const MAX_RASTER_LIGHTS: u32 = 256;
/// Decal target ids per decal (raster.slang GpuRasterDecal.targets).
pub const MAX_DECAL_TARGETS: usize = 4;

// Descriptor bindings (set 0). 1..33: common.slang's own numbers (the path tracer's set); 42..: raster's own.
pub const B_INSTANCES: u32 = 1;
pub const B_VERTICES: u32 = 2;
pub const B_INDICES: u32 = 3;
pub const B_MATERIALS: u32 = 4;
pub const B_LIGHTS: u32 = 5;
pub const B_DOME_TEX: u32 = 6;
pub const B_CAMERA: u32 = 8;
pub const B_TEXTURES: u32 = 9;
pub const B_LIGHT_TABLES: u32 = 19;
pub const B_SVM_NODES: u32 = 30;
pub const B_SVM_DATA: u32 = 31;
pub const B_VOLUMES: u32 = 32;
pub const B_VOLUME_VOXELS: u32 = 33;
pub const B_MASK: u32 = 42;
pub const B_UNIFORMS: u32 = 43;
pub const B_DECALS: u32 = 44;
pub const B_ENV_PRE: u32 = 45;
pub const B_ENV_PRE_OUT: u32 = 46;
pub const B_IN_DEPTH: u32 = 47;
pub const B_IN_PICK: u32 = 48;
pub const B_IN_COLOR: u32 = 49;
pub const B_UV1: u32 = 50;
/// fsReflect's: the reflect target, and a copy of the finished colour (it writes the colour itself).
pub const B_SAMPLED_REFLECT: u32 = 56;
pub const B_SAMPLED_COLOR: u32 = 57;
pub const B_SAMPLED_DEPTH: u32 = 58;
pub const B_SAMPLED_PICK: u32 = 59;
/// The lights' shadow maps (raster_shadow.slang): the D32 array, its comparison sampler, the per-light and per-layer
/// buffers.
pub const B_SHADOW_MAP: u32 = 60;
pub const B_SHADOW_CMP: u32 = 61;
pub const B_SHADOW_LIGHTS: u32 = 62;
pub const B_SHADOW_LAYERS: u32 = 63;
/// gCvSegments, the strands vsRibbon draws: the path tracer's number too (renderer.rs CURVE_SEG_BIND).
pub const B_CURVES: u32 = 81;
pub const B_ATTR_TABLE: u32 = 82;
pub const B_ATTR_DATA: u32 = 83;

/// One descriptor-set-layout entry (a pure description, so the layout is testable without a device).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutEntry {
    pub binding: u32,
    pub ty: vk::DescriptorType,
    pub count: u32,
    pub stages: vk::ShaderStageFlags,
}

/// The raster descriptor set: every binding raster.slang's entry points read (slangc-checked list in the tests).
/// `textures` is the bindless array's size (`VkContext::max_raster_textures`).
pub fn descriptor_layout(textures: u32) -> Vec<LayoutEntry> {
    let all = vk::ShaderStageFlags::VERTEX
        | vk::ShaderStageFlags::FRAGMENT
        | vk::ShaderStageFlags::COMPUTE;
    let frag = vk::ShaderStageFlags::FRAGMENT;
    let e = |binding: u32, ty: vk::DescriptorType, count: u32, stages: vk::ShaderStageFlags| {
        LayoutEntry {
            binding,
            ty,
            count,
            stages,
        }
    };
    let sb = vk::DescriptorType::STORAGE_BUFFER;
    vec![
        e(B_INSTANCES, sb, 1, all),
        e(B_VERTICES, sb, 1, all),
        e(B_UV1, sb, 1, all),
        e(B_INDICES, sb, 1, all),
        e(B_MATERIALS, sb, 1, all),
        e(B_LIGHTS, sb, 1, all),
        e(
            B_DOME_TEX,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            1,
            all,
        ),
        e(B_CAMERA, vk::DescriptorType::UNIFORM_BUFFER, 1, all),
        e(
            B_TEXTURES,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            textures.max(1),
            all,
        ),
        e(B_LIGHT_TABLES, sb, 1, all),
        e(B_SVM_NODES, sb, 1, all),
        e(B_SVM_DATA, sb, 1, all),
        e(B_VOLUMES, sb, 1, all),
        e(B_VOLUME_VOXELS, sb, 1, all),
        e(B_MASK, sb, 1, all),
        e(B_UNIFORMS, vk::DescriptorType::UNIFORM_BUFFER, 1, all),
        e(B_DECALS, sb, 1, all),
        e(
            B_ENV_PRE,
            vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            1,
            all,
        ),
        e(B_ENV_PRE_OUT, vk::DescriptorType::STORAGE_IMAGE, 1, all),
        // Input attachments are fragment-only (Vulkan: stageFlags 0 or FRAGMENT).
        e(B_IN_DEPTH, vk::DescriptorType::INPUT_ATTACHMENT, 1, frag),
        e(B_IN_PICK, vk::DescriptorType::INPUT_ATTACHMENT, 1, frag),
        e(B_IN_COLOR, vk::DescriptorType::INPUT_ATTACHMENT, 1, frag),
        // fsReflect: the reflect target and the finished colour's copy.
        e(B_SAMPLED_REFLECT, vk::DescriptorType::SAMPLED_IMAGE, 1, frag),
        e(B_SAMPLED_COLOR, vk::DescriptorType::SAMPLED_IMAGE, 1, frag),
        // Sampled depth & pick for the Material-mode GTAO + contact-shadow pass (fsGtao, Texture2D::Load).
        e(B_SAMPLED_DEPTH, vk::DescriptorType::SAMPLED_IMAGE, 1, frag),
        e(B_SAMPLED_PICK, vk::DescriptorType::SAMPLED_IMAGE, 1, frag),
        // fsMaterial's shadow lookups (raster_shadow.slang); vsShadow reads the layers and lights
        e(B_SHADOW_MAP, vk::DescriptorType::SAMPLED_IMAGE, 1, frag),
        e(B_SHADOW_CMP, vk::DescriptorType::SAMPLER, 1, frag),
        e(B_SHADOW_LIGHTS, sb, 1, all),
        e(B_SHADOW_LAYERS, sb, 1, all),
        e(B_CURVES, sb, 1, all),
        e(B_ATTR_TABLE, sb, 1, all),
        e(B_ATTR_DATA, sb, 1, all),
    ]
}

/// Pool sizes covering one set of `layout`.
pub fn pool_sizes(layout: &[LayoutEntry]) -> Vec<vk::DescriptorPoolSize> {
    let mut out: Vec<vk::DescriptorPoolSize> = Vec::new();
    for e in layout {
        if let Some(p) = out.iter_mut().find(|p| p.ty == e.ty) {
            p.descriptor_count += e.count;
        } else {
            out.push(vk::DescriptorPoolSize {
                ty: e.ty,
                descriptor_count: e.count,
            });
        }
    }
    out
}

/// The viewport's shading, Hydra render setting `rostrum:rt:view_mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ViewMode {
    /// Studio MatCap / 3-point light, cavity, clay mask (modelling & sculpting).
    Solid = 0,
    /// Barycentric edges, optional X-ray.
    Wireframe = 1,
    /// Lookdev preview: Luna's own materials (SVM graph, textures, bump) lit by its lights and the dome.
    Material = 2,
    /// Luna's hardware path tracer (unchanged).
    Rendered = 3,
}

impl ViewMode {
    /// `rostrum:rt:view_mode` text: case and surrounding space ignored; a few common aliases accepted.
    pub fn parse(s: &str) -> Option<ViewMode> {
        match s.trim().to_ascii_lowercase().as_str() {
            "solid" | "clay" | "sculpt" | "studio" | "matcap" => Some(ViewMode::Solid),
            "wireframe" | "wire" => Some(ViewMode::Wireframe),
            "material" | "lookdev" | "preview" | "material_preview" => Some(ViewMode::Material),
            "rendered" | "render" | "pathtrace" | "path_trace" | "rt" => Some(ViewMode::Rendered),
            _ => None,
        }
    }

    /// The FFI's integer (ViewMode as i32); anything unknown is `Rendered`, the behaviour before view modes.
    pub fn from_i32(v: i32) -> ViewMode {
        match v {
            0 => ViewMode::Solid,
            1 => ViewMode::Wireframe,
            2 => ViewMode::Material,
            _ => ViewMode::Rendered,
        }
    }

    pub fn is_raster(self) -> bool {
        self != ViewMode::Rendered
    }

    /// raster.slang's params.x: SHADE_SOLID, SHADE_WIRE or SHADE_MATERIAL.
    pub fn raster_shading(self) -> u32 {
        match self {
            ViewMode::Wireframe => SHADE_WIRE,
            ViewMode::Material => SHADE_MATERIAL,
            _ => SHADE_SOLID,
        }
    }
}

/// What a frame may do with the path tracer's acceleration structures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccelPolicy {
    /// Build / refit BLAS + TLAS now (rendered view, or a final render).
    Build,
    /// Leave them stale: geometry and instances are uploaded for raster, the BLAS build waits for `rendered`.
    Defer,
    /// No path tracer on this GPU (its set could not be made): never built.
    Unavailable,
}

/// The one rule: BLAS / TLAS (or the soft path's CWBVH) only for the path tracer (`rendered` or a final render), never
/// for raster modes. `can_trace`: hardware ray tracing, or the soft kernels (LUNA-NEXT rank 9).
pub fn accel_policy(can_trace: bool, mode: ViewMode, final_render: bool) -> AccelPolicy {
    if !can_trace {
        AccelPolicy::Unavailable
    } else if final_render || mode == ViewMode::Rendered {
        AccelPolicy::Build
    } else {
        AccelPolicy::Defer
    }
}

/// Which surface pipeline subpass 0 binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfacePipe {
    /// fsRaster, depth-tested: solid, and wireframe without X-ray.
    Opaque = 0,
    /// fsRaster, no depth: wireframe X-ray (every edge, hidden ones too).
    Xray = 1,
    /// fsMaterial (Luna's materials), depth-tested: material mode.
    Material = 2,
}

/// Which passes a raster frame records (pure: the gating the tests pin down).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassPlan {
    pub surface: SurfacePipe,
    /// Hair / curves ribbons (vsRibbon) after the meshes, with the same fragment shader.
    pub ribbons: bool,
    /// Subpass 1: the dome behind everything (material mode, dome seen by the camera).
    pub background: bool,
    /// Subpass 1: deferred depth decals, wherever a surface shows its colour (Material, and Solid but for one colour).
    pub decals: bool,
    /// Subpass 1: VDB volume proxies (every raster mode: in wireframe / solid they show where a volume is).
    pub volumes: bool,
    /// Material shading: the prefiltered dome must be current (csPrefilterEnv before the pass when it is not).
    pub needs_env: bool,
    /// Material shading: smooth surfaces mirror what the picture shows, over the dome fsMaterial gave them (fsReflect).
    pub reflect: bool,
    /// Material mode GTAO + screen-space contact shadows over the finished colour target (fsGtao).
    pub gtao: bool,
    /// Solid's Cavity over the finished colour target (fsCavity).
    pub cavity: bool,
}

/// The passes of one raster frame; `None` in `Rendered` (the path tracer draws that).
pub fn plan_passes(
    mode: ViewMode,
    host_flags: u32,
    ribbon_draws: usize,
    decals: u32,
    volumes: u32,
    show_dome: bool,
) -> Option<PassPlan> {
    let surface = match mode {
        ViewMode::Rendered => return None,
        ViewMode::Material => SurfacePipe::Material,
        ViewMode::Wireframe if (host_flags & FLAG_XRAY) != 0 => SurfacePipe::Xray,
        _ => SurfacePipe::Opaque,
    };
    let material = mode == ViewMode::Material;
    Some(PassPlan {
        surface,
        ribbons: ribbon_draws > 0,
        background: material && show_dome,
        decals: decals > 0
            && (material || (mode == ViewMode::Solid && (host_flags & FLAG_SINGLE_COLOR) == 0)),
        volumes: volumes > 0,
        needs_env: material,
        reflect: material && (host_flags & FLAG_REFLECT) != 0,
        gtao: material && (host_flags & FLAG_CAVITY) != 0,
        cavity: mode == ViewMode::Solid && (host_flags & FLAG_CAVITY) != 0,
    })
}

/// One pick-target texel, decoded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PickHit {
    /// Luna's mesh id (rt_set_mesh `object_id`), tag bits removed.
    pub object_id: u32,
    /// Instance within the mesh (0 for an uninstanced mesh).
    pub instance: u32,
    /// Triangle within the mesh (the path tracer's primitive index; Hydra's face is the host's mapping). For a
    /// hair ribbon: 6 x its segment.
    pub element: u32,
    /// Window depth [0, 1] (viewProj's Vulkan z, as the host's window depth).
    pub depth: f32,
    pub is_hair: bool,
    pub is_shadow_catcher: bool,
}

/// Pick y's top bit while a frame is drawn: a clear thing's (raster.slang GLASS_BIT). No caller of read_region sees it.
pub const GLASS_BIT: u32 = 0x8000_0000;
/// Its next bit: an item shown In front (raster.slang FRONT_BIT).
pub const FRONT_BIT: u32 = 0x4000_0000;
/// The share of the depth buffer, from the eye, that items shown In front are drawn into (raster.slang FRONT_DEPTH): a
/// thing nearer than that is within a hundredth of the near plane's distance from the plane itself.
pub const FRONT_DEPTH: f32 = 0.01;

/// One pick texel with its glass and In front marks taken off (the background's, all ones, stays as it is).
pub fn take_off_glass(texel: &mut [u32]) {
    if texel[0] != PICK_NONE {
        texel[1] &= !(GLASS_BIT | FRONT_BIT);
    }
}

/// Decodes one pick texel (+ its depth); `None` for background.
pub fn unpack_pick(texel: [u32; 4], depth: f32) -> Option<PickHit> {
    if texel[0] == PICK_NONE {
        return None;
    }
    Some(PickHit {
        object_id: texel[0] & PICK_ID_MASK,
        instance: texel[1],
        element: texel[2],
        depth,
        is_hair: (texel[0] & 0x8000_0000) != 0,
        is_shadow_catcher: (texel[0] & 0x4000_0000) != 0,
    })
}

// --- Depth conventions (the edit cage, gizmos and the host all read this depth) ---

/// GL projection (z in [-w, w]) -> Vulkan clip (z in [0, w]): z_vk = 0.5 z_gl + 0.5 w. The raster pass's and the
/// path tracer's viewProj both start from the host's GL projection through this.
pub fn gl_to_vk_depth_remap() -> Mat4 {
    Mat4::from_cols(
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 0.5, 0.0),
        Vec4::new(0.0, 0.0, 0.5, 1.0),
    )
}

/// The depth Luna writes (out_depth, the window depth through the host) for a world point: Vulkan NDC z of
/// remap * proj * view, in [0, 1]. Equal to GL's window depth with the default glDepthRange(0, 1).
pub fn luna_window_depth(view: Mat4, proj_gl: Mat4, world: Vec3) -> f32 {
    let c = gl_to_vk_depth_remap() * proj_gl * view * world.extend(1.0);
    c.z / c.w
}

/// GL's window depth (glDepthRange(0, 1)) of GL NDC z in [-1, 1]: what a GL depth buffer holds.
pub fn gl_window_depth_from_ndc(z_ndc_gl: f32) -> f32 {
    0.5 * z_ndc_gl + 0.5
}

/// GL NDC z in [-1, 1] back from a window depth in [0, 1] (edit_cage.cpp's viewDepth: `z * 2 - 1`).
pub fn gl_ndc_from_window_depth(depth: f32) -> f32 {
    depth * 2.0 - 1.0
}

/// A pixel centre's NDC (x, y) as every Luna target lays rows out: row 0 = NDC y -1 (GL's bottom row).
pub fn pixel_to_ndc(px: u32, py: u32, width: u32, height: u32) -> (f32, f32) {
    (
        (px as f32 + 0.5) / width.max(1) as f32 * 2.0 - 1.0,
        (py as f32 + 0.5) / height.max(1) as f32 * 2.0 - 1.0,
    )
}

/// Vertices a hair mesh's ribbons draw: 6 (2 triangles) for each straight piece of each segment (`steps` pieces,
/// curves.rs `ribbon_steps`).
pub fn ribbon_vertex_count(segments: u32, steps: u32) -> u32 {
    segments * steps * 6
}

/// raster.slang RasterUniforms (std140: matrices and 16-byte vectors only).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct RasterUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub view_mat: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub eye_ortho: [f32; 4],
    pub params: [u32; 4],
    pub tuning: [f32; 4],
    pub wire_color: [f32; 4],
    pub clay_color: [f32; 4],
    /// x = analytic lights, y = decals, z = volumes, w = ENV_* bits.
    pub counts: [u32; 4],
    /// x = IBL strength, y = projection's y scale (P[1][1]), z = hair width scale, w = volume grid opacity.
    pub look: [f32; 4],
    /// x = 1 while the Line Style's pass runs on this frame: the pick target's z then carries the material + 1
    /// instead of the triangle (line_pick.slang). y = the frame's index (the shadow filter's rotation), z = 1
    /// while the lights' shadow maps are drawn for this frame (raster_shadow.slang). w = Solid's MatCap picture, its
    /// texture id + 1 (0 = the studio light).
    pub line: [u32; 4],
    /// The clipping region (RasterOptions.clip).
    pub clip: [[f32; 4]; MAX_CLIP_PLANES],
}

/// The clipping region's planes at most (raster.slang RasterUniforms.clip).
pub const MAX_CLIP_PLANES: usize = 6;
/// A plane that cuts nothing.
pub const NO_CLIP: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

/// The host's planes (4 floats each) as the uniform's: the places left over cut nothing.
pub fn clip_planes(given: &[f32]) -> [[f32; 4]; MAX_CLIP_PLANES] {
    let mut out = [NO_CLIP; MAX_CLIP_PLANES];
    for (o, p) in out.iter_mut().zip(given.chunks_exact(4)) {
        o.copy_from_slice(p);
    }
    out
}

/// raster.slang GpuRasterDecal (std430, 112 bytes): one projected decal, as raster's deferred fsDecal and the path
/// tracer's decal_pt.slang (GpuPtDecal, renderer.rs PT_DECALS_BIND) both read it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuRasterDecal {
    /// World -> unit box (-0.5..0.5, projecting along its -Z), rows 0..2 (xyz linear, w translation).
    pub to_box: [[f32; 4]; 3],
    /// xyz = the box's +Z in world (normalized), w = cos of the fade angle.
    pub facing_cos_a: [f32; 4],
    /// x = opacity, y = fade k (0 = no angle fade), z = blend (0 = mix, 1 = multiply), w = 0.
    pub params: [f32; 4],
    /// x = texture id (TEX_NONE: not drawn), y = target count (0 = every surface).
    pub meta: [u32; 4],
    /// Target object ids (Luna mesh ids, tags removed).
    pub targets: [u32; 4],
}

/// Storm's angle fade terms (view_post.cpp, decal_stage.cpp fade_terms; FADE_BAND 15 degrees): (cos a, k), k = 0 =
/// no fade (180 degrees or more, or no band).
pub fn decal_fade_terms(angle_deg: f32) -> (f32, f32) {
    let a = (angle_deg as f64).clamp(0.0, 180.0);
    if a >= 180.0 {
        return (-1.0, 0.0);
    }
    let rad = std::f64::consts::PI / 180.0;
    let cos_a = (a * rad).cos();
    let span = ((a - 15.0).max(0.0) * rad).cos() - cos_a;
    if span <= 1e-9 {
        (cos_a as f32, 0.0)
    } else {
        (cos_a as f32, (1.0 / span) as f32)
    }
}

/// One decal from its world -> box matrix (column-vector, as glam / USD's row-vector memory), picture, opacity,
/// angle fade (degrees), target object ids (at most MAX_DECAL_TARGETS; empty = every surface) and blend (`multiply`:
/// core decal_stage.cpp decalBlend "Multiply", base x lerp(1, picture, cover); else lerp(base, picture, cover)).
pub fn make_decal(
    world_to_box: Mat4,
    texture: u32,
    opacity: f32,
    fade_deg: f32,
    targets: &[u32],
    multiply: bool,
) -> GpuRasterDecal {
    let r = world_to_box.transpose();
    let facing = world_to_box
        .inverse()
        .transform_vector3(Vec3::Z)
        .normalize_or_zero();
    let (cos_a, k) = decal_fade_terms(fade_deg);
    let n = targets.len().min(MAX_DECAL_TARGETS);
    let mut t = [0u32; 4];
    for (i, id) in targets.iter().take(n).enumerate() {
        t[i] = id & PICK_ID_MASK;
    }
    GpuRasterDecal {
        to_box: [
            r.x_axis.to_array(),
            r.y_axis.to_array(),
            r.z_axis.to_array(),
        ],
        facing_cos_a: [facing.x, facing.y, facing.z, cos_a],
        params: [
            opacity.clamp(0.0, 1.0),
            k,
            if multiply { 1.0 } else { 0.0 },
            0.0,
        ],
        meta: [texture, n as u32, 0, 0],
        targets: t,
    }
}

/// The path tracer's decal buffer contents (renderer.rs PT_DECALS_BIND): the decals in order, or, with none, one
/// placeholder whose picture is TEX_NONE (a storage buffer cannot be empty; the count 0 means it is never read).
pub fn pt_decal_upload(decals: &[GpuRasterDecal]) -> Vec<GpuRasterDecal> {
    if decals.is_empty() {
        let mut none = GpuRasterDecal::default();
        none.meta[0] = crate::types::TEX_NONE;
        vec![none]
    } else {
        decals.to_vec()
    }
}

/// Where one decal lands on a surface point, as decal_pt.slang ptDecalsOver and raster.slang fsDecal decide it
/// (the CPU copy the tests hold the shaders to): `p` the world point, `n` the smooth shading normal (unit, on the
/// viewer's side), `object_id` the surface's Luna mesh id (tags removed), `hair` a curve / hair hit. Some((u, v),
/// fade) inside the box on a target surface: (u, v) = (bx + 0.5, by + 0.5) where the picture is read, fade in
/// (0, 1] the angle fade; the cover is then picture alpha x opacity x fade. None: the decal leaves the point as is.
pub fn decal_footprint(
    d: &GpuRasterDecal,
    p: Vec3,
    n: Vec3,
    object_id: u32,
    hair: bool,
) -> Option<([f32; 2], f32)> {
    if hair || d.meta[0] == crate::types::TEX_NONE {
        return None;
    }
    let row = |r: [f32; 4]| r[0] * p.x + r[1] * p.y + r[2] * p.z + r[3];
    let b = Vec3::new(row(d.to_box[0]), row(d.to_box[1]), row(d.to_box[2]));
    if !b.is_finite() || b.abs().max_element() > 0.5 {
        return None;
    }
    let nt = (d.meta[1] as usize).min(MAX_DECAL_TARGETS);
    if nt > 0 && !d.targets[..nt].contains(&(object_id & PICK_ID_MASK)) {
        return None;
    }
    let k = d.params[1];
    let facing = Vec3::new(d.facing_cos_a[0], d.facing_cos_a[1], d.facing_cos_a[2]);
    let fade = if k == 0.0 {
        1.0
    } else {
        ((n.dot(facing) - d.facing_cos_a[3]) * k).clamp(0.0, 1.0)
    };
    if fade <= 0.0 {
        return None;
    }
    Some(([b.x + 0.5, b.y + 0.5], fade))
}

/// One decal's picture texel (linear rgb, alpha) laid over a base colour with cover `fade` x opacity x alpha, as
/// decal_pt.slang: mix = lerp(base, picture, cover), multiply = base x lerp(1, picture, cover).
pub fn decal_over(d: &GpuRasterDecal, base: Vec3, texel: Vec4, fade: f32) -> Vec3 {
    let a = (texel.w * d.params[0].clamp(0.0, 1.0) * fade).clamp(0.0, 1.0);
    let pic = texel.truncate();
    if d.params[2] > 0.5 {
        base * Vec3::ONE.lerp(pic, a)
    } else {
        base.lerp(pic, a)
    }
}

/// The host's raster look (rt_set_raster_options).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasterOptions {
    /// FLAG_* subset (HOST_FLAGS).
    pub flags: u32,
    pub xray_alpha: f32,
    pub wire_width_px: f32,
    pub cavity_strength: f32,
    pub rim_strength: f32,
    pub wire_color: [f32; 4],
    pub clay_color: [f32; 3],
    /// Material mode: the dome's split-sum IBL strength (1 = as the path tracer's dome).
    pub ibl_strength: f32,
    /// Hair ribbons: their width against the curves' own (1 = the `widths` primvar).
    pub hair_width_scale: f32,
    /// VDB proxies: the bounds' grid opacity (0 = none).
    pub volume_grid_alpha: f32,
    /// Smooth edges (the view's `taa`, rt_set_raster_samples): a frame read back (a look, a still, the processor
    /// copy) is this many frames drawn a sub-pixel apart and averaged (`still_jitter`); the window's shared picture
    /// gathers that many over the pictures of a still camera (AccumGpu). 1 = one frame, as before.
    pub samples: u32,
    /// The host's count of the window's pictures of one still camera (Core::view: any change or move starts it over):
    /// 0 its first, k the (k + 1)-th; PICTURE_MOVING a moving camera's (one frame, the mean starts over).
    pub picture: i32,
    /// The clipping region (rt_set_raster_clip): world planes [a, b, c, d], a*x + b*y + c*z + d >= 0 is drawn and picked.
    pub clip: [[f32; 4]; MAX_CLIP_PLANES],
    /// Solid's MatCap picture (rt_set_raster_matcap): its texture id + 1, 0 = the studio light.
    pub matcap: u32,
}

/// RasterOptions.picture of a moving camera's picture.
pub const PICTURE_MOVING: i32 = -1;

impl Default for RasterOptions {
    fn default() -> Self {
        Self {
            flags: FLAG_CAVITY | FLAG_TEXTURED | FLAG_REFLECT,
            xray_alpha: 0.5,
            wire_width_px: 1.0,
            cavity_strength: 1.0,
            rim_strength: 1.0,
            wire_color: [0.85, 0.85, 0.85, 0.35],
            clay_color: [0.8, 0.8, 0.8],
            ibl_strength: 1.0,
            hair_width_scale: 1.0,
            volume_grid_alpha: 0.35,
            samples: 1,
            picture: 0,
            clip: [NO_CLIP; MAX_CLIP_PLANES],
            matcap: 0,
        }
    }
}

/// The view's smooth edges when on: 8 frames a sub-pixel apart (Blender's viewport samples for a still are 8 to 16).
pub const STILL_SAMPLES: u32 = 8;
/// The most frames a still averages (rt_set_raster_samples clamps to it).
pub const MAX_STILL_SAMPLES: u32 = 64;

/// How many frames a raster frame averages: `samples` (the host's) for a frame read back to the host, never for a
/// frame shared with the window (its picture is not read here) or a pick-only frame (ids and depth, never averaged).
pub fn still_samples(samples: u32, shared: bool, pick_only: bool) -> u32 {
    if shared || pick_only {
        1
    } else {
        samples.clamp(1, MAX_STILL_SAMPLES)
    }
}

/// Frame `k` of `n`'s offset in pixels, each way in -0.5..0.5: a Halton (2, 3) point for every frame but the last,
/// which is (0, 0), so the last frame (whose depth and pick ids stay in the targets) is the picture's own camera.
pub fn still_jitter(k: u32, n: u32) -> [f32; 2] {
    if n <= 1 || k + 1 >= n {
        return [0.0, 0.0];
    }
    [crate::dlss_rr::halton(k + 1, 2) - 0.5, crate::dlss_rr::halton(k + 1, 3) - 0.5]
}

/// `proj` moved by `jitter` pixels of a `width` x `height` picture: a shift in NDC after the projection, so it holds
/// for a perspective and an orthographic camera alike (clip x' = x + dx * w: NDC x' = x / w + dx).
pub fn jittered_proj(proj: Mat4, jitter: [f32; 2], width: u32, height: u32) -> Mat4 {
    if jitter == [0.0, 0.0] {
        return proj;
    }
    let dx = 2.0 * jitter[0] / width.max(1) as f32;
    let dy = 2.0 * jitter[1] / height.max(1) as f32;
    Mat4::from_translation(Vec3::new(dx, dy, 0.0)) * proj
}

/// Adds frame `add` (RGBA, scene-linear) into the sum `acc`, its colour weighted down by its own brightness
/// (`compress`): a tonemap-weighted mean (Karis' resolve, as MSAA and TAA resolve HDR). A plain mean of scene light
/// keeps a hard edge where one side is far past white: a pixel an eighth on a lamp-lit ball (linear 8) and the
/// rest on a backdrop (0.1) averages to 1.1, white again on the screen (round 26: a sphere's silhouette in a quick
/// look had no mixed pixels). Alpha is averaged as it is.
pub fn accumulate(acc: &mut [f32], add: &[f32]) {
    for (a, b) in acc.chunks_exact_mut(4).zip(add.chunks_exact(4)) {
        let c = compress([b[0], b[1], b[2]]);
        a[0] += c[0];
        a[1] += c[1];
        a[2] += c[2];
        a[3] += b[3];
    }
}

/// The sum of `n` frames (`accumulate`) as their mean, the colour brought back out of its weighting (`expand`).
pub fn resolve(acc: &mut [f32], n: u32) {
    let s = 1.0 / n.max(1) as f32;
    for a in acc.chunks_exact_mut(4) {
        let c = expand([a[0] * s, a[1] * s, a[2] * s]);
        a[0] = c[0];
        a[1] = c[1];
        a[2] = c[2];
        a[3] *= s;
    }
}

/// c / (1 + max(c)): every colour below 1 each way, a bright one weighted no more than a dim one (raster_accum.slang
/// compress, the same).
pub fn compress(c: [f32; 3]) -> [f32; 3] {
    let k = 1.0 / (1.0 + c[0].max(c[1]).max(c[2]).max(0.0));
    [c[0] * k, c[1] * k, c[2] * k]
}

/// `compress` undone: t / (1 - max(t)).
pub fn expand(t: [f32; 3]) -> [f32; 3] {
    let k = 1.0 / (1.0 - t[0].max(t[1]).max(t[2]).clamp(0.0, 0.999_999));
    [t[0] * k, t[1] * k, t[2] * k]
}

/// raster_accum.slang ACCUM_FOLD / ACCUM_HOLD.
pub const ACCUM_FOLD: u32 = 0;
pub const ACCUM_HOLD: u32 = 1;

/// One live-view frame's part in the smooth-edges mean (the window's shared picture, `AccumGpu`): it is the
/// (k + 1)-th frame of the still camera, folded in; or the mean is complete (`hold`): the frame is replaced by it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccumStep {
    pub k: u32,
    pub hold: bool,
}

/// The step of the next live frame: the host's `restart` (the window's first picture of a still camera, or a moving
/// one: Core::view counts them and starts over on any change) begins the mean again; otherwise it goes on from the
/// frames the mean holds (`filled`, counted here, so a frame the host counted that never reached the mean, a resize
/// or a pick between, never folds into a mean that isn't there); `n` frames make it complete.
pub fn accum_step(filled: u32, restart: bool, n: u32) -> AccumStep {
    let k = if restart { 0 } else { filled };
    AccumStep { k, hold: k >= n.max(1) }
}

/// A live frame's offset in pixels: the first frame of a still camera and a held one are the camera's own (the depth
/// and pick ids the window reads line up), the others a Halton (2, 3) point each, -0.5..0.5.
pub fn live_jitter(step: AccumStep) -> [f32; 2] {
    if step.hold || step.k == 0 {
        return [0.0, 0.0];
    }
    [crate::dlss_rr::halton(step.k, 2) - 0.5, crate::dlss_rr::halton(step.k, 3) - 0.5]
}

/// raster_accum.slang's pass over Luna Raster's colour (the live view's smooth edges): a running mean kept in its own
/// RGBA32F image, written back into the colour the copy out hands to the window. Made by the first shared frame with
/// smooth edges on; nothing of it exists while they are off.
struct AccumGpu {
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipe: vk::Pipeline,
    /// The colour view the set names now, with its targets' mean (RasterTargets.mean).
    bound: Option<vk::ImageView>,
    /// Frames the mean holds (0: none; a new image holds none).
    filled: u32,
}

impl AccumGpu {
    fn new(ctx: &VkContext) -> Result<Self, String> {
        let binding = |b: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [binding(0), binding(1)];
        let dsl = unsafe {
            ctx.device.create_descriptor_set_layout(
                &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                None,
            )
        }
        .map_err(|e| format!("smooth edges dsl: {e}"))?;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_IMAGE)
            .descriptor_count(2)];
        let pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes),
                None,
            )
        }
        .map_err(|e| format!("smooth edges pool: {e}"))?;
        let set = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(&[dsl]),
            )
        }
        .map_err(|e| format!("smooth edges set: {e}"))?[0];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(16)];
        let layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&[dsl])
                    .push_constant_ranges(&push),
                None,
            )
        }
        .map_err(|e| format!("smooth edges layout: {e}"))?;
        let pipe = crate::line_gpu::build_pipe(ctx, layout, SPV_RASTER_ACCUM_CS, "csRasterAccum")?;
        Ok(Self { dsl, pool, set, layout, pipe, bound: None, filled: 0 })
    }

    /// Points the pass at the targets' colour (RGBA32F with storage use) and their mean, made here (holding nothing).
    /// The caller has no frame using it in flight (render_raster: after the renderer's wait_async).
    fn bind(&mut self, ctx: &VkContext, t: &mut RasterTargets) -> Result<(), String> {
        let color = t.color.view;
        if t.mean.is_none() {
            self.bound = None;
            let mean = GpuImage::new_2d(ctx, t.width, t.height, COLOR_FORMAT, vk::ImageUsageFlags::STORAGE, false)?;
            let made = ctx.submit_one_shot(|cmd| {
                GpuImage::transition(ctx, cmd, mean.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            });
            if let Err(e) = made {
                mean.destroy(ctx);
                return Err(e);
            }
            t.mean = Some(mean);
        }
        if self.bound == Some(color) {
            return Ok(());
        }
        let mean_view = t.mean.as_ref().ok_or("no mean")?.view;
        let infos: Vec<[vk::DescriptorImageInfo; 1]> = [color, mean_view]
            .iter()
            .map(|&v| [vk::DescriptorImageInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL)])
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(b, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(b as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(info)
            })
            .collect();
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        // other targets (new ones, or the other size's): the mean is of frames no longer drawn into it, so it starts over
        self.filled = 0;
        self.bound = Some(color);
        Ok(())
    }

    /// The dispatch, colour in GENERAL; the mean's last frame's writes (an earlier submit) made visible first.
    unsafe fn record(&self, ctx: &VkContext, cmd: vk::CommandBuffer, step: AccumStep, w: u32, h: u32) {
        let dev = &ctx.device;
        let mb = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)];
        dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
        dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
        let push = [w, h, step.k, if step.hold { ACCUM_HOLD } else { ACCUM_FOLD }];
        dev.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe);
        dev.cmd_dispatch(cmd, w.div_ceil(8), h.div_ceil(8), 1);
    }

    fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_pipeline(self.pipe, None);
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_pool(self.pool, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
        }
    }
}

/// What a raster draw pulls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawKind {
    /// Triangles through gIndices (vsRaster).
    Mesh,
    /// A hair / curves mesh's segments as camera-facing ribbons (vsRibbon).
    Ribbon,
    /// Triangles no camera sees that still cast: drawn into the shadow maps only (raster_shadow.rs).
    ShadowOnly,
}

/// One mesh's draw: `instance_count` instances from gInstances[first_instance]; `vertex_count` = triangles * 3
/// (Mesh) or `ribbon_vertex_count` (Ribbon).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RasterDraw {
    /// The mesh's object id as rt_set_mesh gave it (tag bits included; compare `& PICK_ID_MASK`).
    pub object_id: u32,
    pub first_instance: u32,
    /// The first of its instances that is drawn, `instance_count` from there (0 but in a pick frame that leaves some
    /// out: `draws_without`). The pick's instance still counts from `first_instance`.
    pub from: u32,
    pub instance_count: u32,
    pub vertex_count: u32,
    /// a groom's segments (Ribbon), else 0
    pub segments: u32,
    /// Its material (Renderer.materials): what lets light through is drawn last (`RasterFrame.clear`).
    pub material: u32,
    /// Shown In front: before everything else in the picture, and picked first (`draws_front`).
    pub front: bool,
    pub kind: DrawKind,
}

/// One of the items drawn as one mesh: of object `object` (without tags) every instance i with i % `of` == `place`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HiddenPlace {
    pub object: u32,
    pub place: u32,
    pub of: u32,
}

/// `draws` without the `hidden` objects and the hidden `places` of the others (both sorted, ids without tags): a mesh
/// that keeps some of its instances is drawn once for each run of them.
pub fn draws_without(draws: &[RasterDraw], hidden: &[u32], places: &[HiddenPlace]) -> Vec<RasterDraw> {
    let mut out = Vec::with_capacity(draws.len());
    for d in draws {
        let id = d.object_id & PICK_ID_MASK;
        if hidden.binary_search(&id).is_ok() {
            continue;
        }
        let at = places.partition_point(|p| p.object < id);
        let gone = &places[at..at + places[at..].partition_point(|p| p.object == id)];
        let Some(of) = gone.first().map(|p| p.of).filter(|&of| of > 0) else {
            out.push(*d);
            continue;
        };
        let mut run: Option<u32> = None;
        for i in 0..=d.instance_count {
            let kept = i < d.instance_count && gone.binary_search(&HiddenPlace { object: id, place: i % of, of }).is_err();
            match (run, kept) {
                (None, true) => run = Some(i),
                (Some(from), false) => {
                    out.push(RasterDraw { from: d.from + from, instance_count: i - from, ..*d });
                    run = None;
                }
                _ => {}
            }
        }
    }
    out
}

/// `draws` with the `front` objects and the `places` of the others marked In front (both sorted, ids without tags). A mesh
/// several items share is drawn in runs, marked and not.
pub fn draws_front(draws: &[RasterDraw], front: &[u32], places: &[HiddenPlace]) -> Vec<RasterDraw> {
    let mut out = Vec::with_capacity(draws.len());
    for d in draws {
        let id = d.object_id & PICK_ID_MASK;
        if front.binary_search(&id).is_ok() {
            out.push(RasterDraw { front: true, ..*d });
            continue;
        }
        let at = places.partition_point(|p| p.object < id);
        let mine = &places[at..at + places[at..].partition_point(|p| p.object == id)];
        let Some(of) = mine.first().map(|p| p.of).filter(|&of| of > 0) else {
            out.push(*d);
            continue;
        };
        // (counted from the mesh's own first instance: a pick frame's draw may start past it)
        let marked = |i: u32| mine.binary_search(&HiddenPlace { object: id, place: (d.from + i) % of, of }).is_ok();
        let mut from = 0;
        for i in 1..=d.instance_count {
            if i == d.instance_count || marked(i) != marked(from) {
                out.push(RasterDraw { from: d.from + from, instance_count: i - from, front: marked(from), ..*d });
                from = i;
            }
        }
    }
    out
}

/// How a live view draws a groom's strands at the size they have on screen (raster.slang vsRibbon): `per` segments a
/// strand, `skip` of them one straight piece, one strand of `every`. The default draws every segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StrandLod {
    pub per: u32,
    pub skip: u32,
    pub every: u32,
}

impl Default for StrandLod {
    fn default() -> Self {
        StrandLod { per: 0, skip: 1, every: 1 }
    }
}

/// A straight piece of a strand is at least this long on screen, before a strand is drawn in fewer of them: the bend
/// left out is under half a pixel for any hair that turns less than a right angle over its length.
pub const STRAND_PIECE_PX: f32 = 4.0;
/// Strands are left out only where this many lie over each pixel (each is drawn a pixel wide at least).
pub const STRANDS_DEEP: f32 = 16.0;

/// `strands` strands of `per` segments, `length_px` long on screen where they are nearest, over `area_px` of it.
pub fn strand_lod(per: u32, strands: u32, length_px: f32, area_px: f32) -> StrandLod {
    // (a word holds both; NaN: all of them)
    if per == 0 || per > 0x7FFF || strands == 0 || !(length_px >= 0.0) || !(area_px >= 0.0) {
        return StrandLod::default();
    }
    let pieces = ((length_px / STRAND_PIECE_PX).ceil() as u32).clamp(1, per);
    let deep = strands as f32 * length_px.max(1.0) / (area_px.max(1.0) * STRANDS_DEEP);
    StrandLod { per, skip: per / pieces, every: (deep as u32).clamp(1, strands) }
}

impl StrandLod {
    /// The vertices `segments` take, `steps` straight pieces each where all are drawn (`ribbon_vertex_count`).
    pub fn vertices(&self, segments: u32, steps: u32) -> u32 {
        if self.per == 0 || (self.skip <= 1 && self.every <= 1) {
            return ribbon_vertex_count(segments, steps);
        }
        let pieces = if self.skip > 1 { self.per.div_ceil(self.skip) } else { self.per * steps };
        segments / self.per / self.every * pieces * 6
    }

    /// RasterPush.shadowLight and .every.
    pub(crate) fn push(&self) -> [u32; 2] {
        [self.per | self.skip << 16, self.every]
    }
}

/// How large a box is through a camera: pixels a unit of length at its nearest, and the pixels of the picture its outline
/// covers at most. None: the eye is in it, or as good as.
pub fn box_on_screen(b: &[f32; 6], to_world: &Mat4, view: &Mat4, proj_gl: &Mat4, w: u32, h: u32) -> Option<(f32, f32)> {
    let m = *view * *to_world;
    let (mut near, mut lo, mut hi) = (f32::MAX, [f32::MAX; 2], [f32::MIN; 2]);
    let ortho = (proj_gl.w_axis.w - 1.0).abs() < 1e-4;
    for c in 0..8 {
        let at = |k: usize| if c >> k & 1 == 1 { b[3 + k] } else { b[k] };
        let p = m.transform_point3(Vec3::new(at(0), at(1), at(2)));
        near = near.min(-p.z);
        let q = *proj_gl * p.extend(1.0);
        for k in 0..2 {
            let x = q[k] / if ortho { 1.0 } else { q.w };
            (lo[k], hi[k]) = (lo[k].min(x), hi[k].max(x));
        }
    }
    if !(near > 1e-4) && !ortho {
        return None;
    }
    // the longest a unit of the box's own space is in the world
    let scale = m.x_axis.truncate().length().max(m.y_axis.truncate().length()).max(m.z_axis.truncate().length());
    let px = proj_gl.y_axis.y.abs() * 0.5 * h as f32 / if ortho { 1.0 } else { near } * scale;
    let side = |k: usize, n: u32| (hi[k].min(1.0) - lo[k].max(-1.0)).max(0.0) * 0.5 * n as f32;
    Some((px, side(0, w) * side(1, h)))
}

/// The triangles of repeated things (a scatter's copies) a moving view's picture draws at most.
const MOVING_TRIANGLES: u64 = 400_000;
/// Of a mesh drawn this many times or more a moving view may leave some out, never leaving fewer than this.
const THIN_FROM: u32 = 1_000;

/// One of how many of `d`'s instances a moving view draws, so that a forest turns smoothly: 100,000 leaves (2.2 million
/// triangles) took 86 ms a picture in Material and 29 ms in Solid on an RTX 3050 laptop, 13,000 of them 26 and 13 ms
/// (2026-12-22). Every copy is there again in the first still picture, and always in the shadow maps and a render. The
/// same for every mesh of one thing repeated (a tree's trunk and its leaves), so no tree is drawn by half.
///
/// Standard: Blender's Viewport Display > Amount thins a scatter evenly in the view alone; ours needs no setting and
/// ends with the move.
pub fn instance_step(draws: &[RasterDraw], d: &RasterDraw) -> u32 {
    let many = |d: &RasterDraw| d.kind == DrawKind::Mesh && d.instance_count >= THIN_FROM;
    if !many(d) {
        return 1;
    }
    let all: u64 = draws.iter().filter(|d| many(d)).map(|d| u64::from(d.instance_count) * u64::from(d.vertex_count / 3)).sum();
    let step = all.div_ceil(MOVING_TRIANGLES).max(1);
    step.min(u64::from(d.instance_count / THIN_FROM)) as u32
}

/// The renderer's buffers / textures the raster pass reads (bound every frame: `RasterState::bind`).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct RasterBindings {
    pub instances: vk::Buffer,
    pub vertices: vk::Buffer,
    pub uv1: vk::Buffer,
    pub indices: vk::Buffer,
    pub materials: vk::Buffer,
    /// The analytic lights (raster's own copy; the path tracer's light tree also holds emissive meshes).
    pub lights: vk::Buffer,
    /// The path tracer's camera uniforms (CameraUniforms: the dome's colour / rotation, flags).
    pub camera: vk::Buffer,
    pub svm_nodes: vk::Buffer,
    pub svm_data: vk::Buffer,
    pub volumes: vk::Buffer,
    pub volume_voxels: vk::Buffer,
    /// Any storage buffer: the light tables the material code names but raster never reads.
    pub light_tables: vk::Buffer,
    pub dome_view: vk::ImageView,
    pub textures: Vec<vk::ImageView>,
    /// The strands' segments (gCvSegments), or any storage buffer when the scene has none.
    pub curves: vk::Buffer,
    pub attr_table: vk::Buffer,
    pub attr_data: vk::Buffer,
}

/// What the prefiltered dome was made from: (dome texture serial, colour / intensity / rotation bits).
pub type EnvKey = (u64, [u32; 5]);

/// The dome's identity for the prefilter: a new picture, colour, intensity or rotation makes it again.
pub fn env_key(dome_serial: u64, color: [f32; 3], intensity: f32, rot_rad: f32) -> EnvKey {
    (
        dome_serial,
        [
            color[0].to_bits(),
            color[1].to_bits(),
            color[2].to_bits(),
            intensity.to_bits(),
            rot_rad.to_bits(),
        ],
    )
}

/// One frame's work for `RasterState::record`.
pub struct RasterFrame<'a> {
    pub draws: &'a [RasterDraw],
    /// A moving view's picture: things repeated many times are drawn evenly thinned (`instance_step`).
    pub thin: bool,
    /// By object id: how a live view draws its strands (`strand_lod`); one not named, and any other picture: all of them.
    pub strands: &'a std::collections::HashMap<u32, (StrandLod, u32)>,
    /// Material and Solid: whether a material lets light through (types.rs material_is_clear). Its meshes are drawn over the
    /// finished picture of the others, a copy of which they show, bent and tinted (raster.slang pictureThrough), in Solid
    /// through a film of their own colour.
    /// None = all in one pass, a clear thing then shows the dome or the backdrop alone (a pick-only frame).
    pub clear: Option<&'a dyn Fn(u32) -> bool>,
    pub plan: PassPlan,
    /// Material drawn by its small shader (raster_pipes.rs surface_pipes).
    pub core: bool,
    pub volume_count: u32,
    /// The dome the prefilter must match (material mode); `None` = leave it.
    pub env: Option<EnvKey>,
    /// The renderer's presentation colour / depth (GENERAL layout, same size) to copy into.
    pub present: Option<(vk::Image, vk::Image)>,
    /// The Line Style's pass over this frame's targets (line_gpu.rs), drawn before the copies out; None = off (the
    /// targets were made without storage use and nothing of the pass runs).
    pub line: Option<LinePush>,
    /// The live view's smooth edges (a shared picture with them on): this frame's part in the mean.
    pub accum: Option<AccumStep>,
    /// The shadow map layers to draw before the surfaces (`prepare_shadows`' list; None or empty: none changed).
    pub shadows: Option<ShadowDraw<'a>>,
}

/// The shadow layers a frame draws again, and the light each layer of the atlas belongs to.
#[derive(Clone, Copy, Debug)]
pub struct ShadowDraw<'a> {
    pub layers: &'a [u32],
    pub layer_light: &'a [u32],
}

struct RasterTargets {
    width: u32,
    height: u32,
    /// Made with storage use too, for the Line Style's pass (only while it is on: storage can cost the colour
    /// attachments their compression on some GPUs).
    storage: bool,
    color: GpuImage,
    depth_out: GpuImage,
    pick: GpuImage,
    reflect: GpuImage,
    /// The finished colour as fsReflect reads it: made by the first frame that mirrors (record).
    color_copy: Option<GpuImage>,
    /// The mean of the live view's smooth edges (AccumGpu): made by the first shared frame with them on.
    mean: Option<GpuImage>,
    depth_image: vk::Image,
    depth_memory: vk::DeviceMemory,
    depth_view: vk::ImageView,
    framebuffer: vk::Framebuffer,
    /// Colour alone, for the passes over the finished picture (fsReflect, fsGtao, fsCavity).
    gtao_fb: vk::Framebuffer,
}

impl RasterTargets {
    fn held_bytes(&self) -> u64 {
        let made = [Some(&self.color), Some(&self.depth_out), Some(&self.pick), Some(&self.reflect), self.color_copy.as_ref(), self.mean.as_ref()];
        // (and the depth buffer, D32)
        made.into_iter().flatten().map(|i| i.alloc_size).sum::<u64>() + self.width as u64 * self.height as u64 * 4
    }

    fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_framebuffer(self.gtao_fb, None);
            ctx.device.destroy_framebuffer(self.framebuffer, None);
            ctx.device.destroy_image_view(self.depth_view, None);
            ctx.device.destroy_image(self.depth_image, None);
            ctx.device.free_memory(self.depth_memory, None);
        }
        self.color.destroy(ctx);
        self.depth_out.destroy(ctx);
        self.pick.destroy(ctx);
        self.reflect.destroy(ctx);
        for i in [self.color_copy, self.mean].into_iter().flatten() {
            i.destroy(ctx);
        }
    }
}

pub struct RasterState {
    render_pass: vk::RenderPass,
    /// The same pass over what the first one left (its attachments kept, not cleared): the clear things' turn.
    render_pass_more: vk::RenderPass,
    gtao_pass: vk::RenderPass,
    desc_layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    /// Its pipelines, each made when a frame first draws with it (raster_pipes.rs).
    pub pipes: RasterPipes,
    ubo: GpuBuffer,
    mask_buf: GpuBuffer,
    pub has_mask: bool,
    /// The shades mask_buf holds (set_mask).
    mask_held: Vec<MaskRun>,
    decal_buf: GpuBuffer,
    decal_count: u32,
    env_image: GpuImage,
    env_key: Option<EnvKey>,
    env_layout_ready: bool,
    targets: Option<RasterTargets>,
    /// Those of the view's other size (two_sizes.rs).
    sizes: TwoSizes<RasterTargets>,
    /// A frame has been drawn into the current targets (pick reads need one).
    frame_valid: bool,
    /// That frame drew the Line Style (pick z = material, not triangle): never reused as a pick (pick_reusable).
    lined: bool,
    pick_rb: Option<GpuBuffer>,
    /// The Line Style's pass, made by the first frame that draws lines.
    line: Option<LineGpu>,
    line_failed: bool,
    /// The live view's smooth edges (AccumGpu), made by the first shared frame with them on.
    accum: Option<AccumGpu>,
    accum_failed: bool,
    /// The lights' shadow maps (raster_shadow.rs): always made (the set names its atlas); drawn only for Material.
    shadow: ShadowGpu,
    /// The selection's and the hover's mask (outline.rs), over this state's frames and the path tracer's.
    pub outline: Outline,
}

/// Colour-attachment-written image ready for the copies out (attachment description shared by colour / depth-out /
/// pick).
fn color_attachment(format: vk::Format) -> vk::AttachmentDescription {
    vk::AttachmentDescription::default()
        .format(format)
        .samples(vk::SampleCountFlags::TYPE_1)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::STORE)
        .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
        .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
        .initial_layout(vk::ImageLayout::UNDEFINED)
        .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
}

impl RasterState {
    /// `files`: where its pipelines are kept on disk, a file each.
    pub fn new(ctx: &VkContext, files: KernelFiles) -> Result<Self, String> {
        if !ctx.supports_graphics {
            return Err("the GPU's queue has no graphics: Luna raster unavailable".into());
        }
        let dev = &ctx.device;

        // --- Render pass: 0 colour, 1 depth-out, 2 pick, 3 depth, 4 reflect; subpass 1 reads 1, 2, 0 back ---
        let mut attachments = [
            color_attachment(COLOR_FORMAT),
            color_attachment(DEPTH_OUT_FORMAT),
            color_attachment(PICK_FORMAT),
            vk::AttachmentDescription::default()
                .format(DEPTH_FORMAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE) // render_pass_more tests against it
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL),
            color_attachment(REFLECT_FORMAT),
        ];
        let att = |attachment: u32, layout: vk::ImageLayout| vk::AttachmentReference {
            attachment,
            layout,
        };
        let s0_colors = [
            att(0, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            att(1, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            att(2, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            att(4, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
        ];
        let s0_depth = att(3, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        // Input attachment indices: raster.slang gInDepth 0, gInPick 1, gInColor 2. Colour is read and written in
        // subpass 1 (Storm's decal reads the lit colour it replaces), which Vulkan allows in GENERAL.
        let s1_inputs = [
            att(1, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            att(2, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            att(0, vk::ImageLayout::GENERAL),
        ];
        let s1_colors = [att(0, vk::ImageLayout::GENERAL)];
        let subpasses = [
            vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&s0_colors)
                .depth_stencil_attachment(&s0_depth),
            vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .input_attachments(&s1_inputs)
                .color_attachments(&s1_colors)
                .preserve_attachments(&[4]),
        ];
        let dependencies = [
            // Last frame's copies / pick readback (transfer reads) before this frame's attachment writes; the first
            // pass's writes before render_pass_more reads and writes them (both passes name the same dependencies, or
            // they would not be compatible and the pipelines could not serve both).
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(
                    vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .dst_stage_mask(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(
                    vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                )
                .dst_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                ),
            // The surfaces before the deferred layers read them (same pixel: by region).
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(1)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(
                    vk::PipelineStageFlags::FRAGMENT_SHADER
                        | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                )
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::INPUT_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                )
                .dependency_flags(vk::DependencyFlags::BY_REGION),
            // Self-dependency: one deferred layer's colour before the next decal reads it (record's barrier).
            vk::SubpassDependency::default()
                .src_subpass(1)
                .dst_subpass(1)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::INPUT_ATTACHMENT_READ)
                .dependency_flags(vk::DependencyFlags::BY_REGION),
            // Attachment writes (and input reads) before the copies out.
            vk::SubpassDependency::default()
                .src_subpass(1)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::FRAGMENT_SHADER,
                )
                .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ),
        ];
        let rp_ci = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        let render_pass = unsafe { dev.create_render_pass(&rp_ci, None) }
            .map_err(|e| format!("raster create_render_pass: {e}"))?;
        for a in &mut attachments {
            a.load_op = vk::AttachmentLoadOp::LOAD;
            a.initial_layout = a.final_layout;
        }
        let more_ci = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&subpasses)
            .dependencies(&dependencies);
        let render_pass_more = unsafe { dev.create_render_pass(&more_ci, None) }
            .map_err(|e| format!("raster create_render_pass(more): {e}"))?;

        // --- GTAO / contact-shadow render pass: multiplies colour in place (TRANSFER_SRC -> COLOR_ATTACHMENT -> TRANSFER_SRC) ---
        let gtao_att = [vk::AttachmentDescription::default()
            .format(COLOR_FORMAT)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
        let gtao_color = [att(0, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let gtao_sub = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&gtao_color)];
        let gtao_deps = [
            vk::SubpassDependency::default()
                .src_subpass(vk::SUBPASS_EXTERNAL)
                .dst_subpass(0)
                .src_stage_mask(
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::TRANSFER,
                )
                .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::TRANSFER_READ,
                )
                .dst_access_mask(
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                ),
            vk::SubpassDependency::default()
                .src_subpass(0)
                .dst_subpass(vk::SUBPASS_EXTERNAL)
                .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
                .dst_stage_mask(
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                )
                .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_READ,
                ),
        ];
        let gtao_rp_ci = vk::RenderPassCreateInfo::default()
            .attachments(&gtao_att)
            .subpasses(&gtao_sub)
            .dependencies(&gtao_deps);
        let gtao_pass = unsafe { dev.create_render_pass(&gtao_rp_ci, None) }
            .map_err(|e| format!("raster create_render_pass(gtao): {e}"))?;

        // --- Descriptors (descriptor_layout) ---
        let entries = descriptor_layout(ctx.max_raster_textures);
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = entries
            .iter()
            .map(|e| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(e.binding)
                    .descriptor_type(e.ty)
                    .descriptor_count(e.count)
                    .stage_flags(e.stages)
            })
            .collect();
        let flags: Vec<vk::DescriptorBindingFlags> = entries
            .iter()
            .map(|e| {
                // (the colour's copy is made by the first frame that mirrors or has a clear thing; fsMaterial names it)
                if e.binding == B_TEXTURES || e.binding == B_SAMPLED_COLOR {
                    vk::DescriptorBindingFlags::PARTIALLY_BOUND
                } else {
                    vk::DescriptorBindingFlags::empty()
                }
            })
            .collect();
        let mut binding_flags =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&bindings)
            .push_next(&mut binding_flags);
        let desc_layout = unsafe { dev.create_descriptor_set_layout(&dsl_ci, None) }
            .map_err(|e| format!("raster create_descriptor_set_layout: {e}"))?;

        let pc = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX,
            offset: 0,
            size: 16,
        }];
        let layouts = [desc_layout];
        let pl_ci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(&pc);
        let pipe_layout = unsafe { dev.create_pipeline_layout(&pl_ci, None) }
            .map_err(|e| format!("raster create_pipeline_layout: {e}"))?;
        let shadow = ShadowGpu::new(ctx, pipe_layout)?;

        let sizes = pool_sizes(&entries);
        let pool_ci = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&sizes);
        let desc_pool = unsafe { dev.create_descriptor_pool(&pool_ci, None) }
            .map_err(|e| format!("raster create_descriptor_pool: {e}"))?;
        let alloc_ci = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(&layouts);
        let desc_set = unsafe { dev.allocate_descriptor_sets(&alloc_ci) }
            .map_err(|e| format!("raster allocate_descriptor_sets: {e}"))?[0];

        let outline = Outline::new(ctx, desc_layout, files.clone())?;
        // No pipeline is made here: each when a frame first draws with it, or ahead (raster_pipes.rs).
        let pipes = RasterPipes::new(RasterMaker {
            device: dev.clone(),
            layout: pipe_layout,
            surface_pass: render_pass,
            over_pass: gtao_pass,
            files,
        });

        let ubo = GpuBuffer::new(
            ctx,
            std::mem::size_of::<RasterUniforms>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        let mask_buf = GpuBuffer::new_device_from_bytes(
            ctx,
            bytemuck::cast_slice(&[1.0f32; 4]),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let decal_buf = GpuBuffer::new_device_from_bytes(
            ctx,
            bytemuck::bytes_of(&GpuRasterDecal::default()),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let env_image = GpuImage::new_2d(
            ctx,
            ENV_W,
            ENV_H * ENV_LEVELS,
            ENV_FORMAT,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            false,
        )?;

        Ok(Self {
            render_pass,
            render_pass_more,
            gtao_pass,
            desc_layout,
            pipe_layout,
            desc_pool,
            desc_set,
            pipes,
            ubo,
            mask_buf,
            has_mask: false,
            mask_held: Vec::new(),
            decal_buf,
            decal_count: 0,
            env_image,
            env_key: None,
            env_layout_ready: false,
            targets: None,
            sizes: TwoSizes::default(),
            frame_valid: false,
            lined: false,
            pick_rb: None,
            line: None,
            line_failed: false,
            accum: None,
            accum_failed: false,
            shadow,
            outline,
        })
    }

    pub fn dims(&self) -> Option<(u32, u32)> {
        self.targets.as_ref().map(|t| (t.width, t.height))
    }

    pub fn frame_valid(&self) -> bool {
        self.frame_valid
    }

    /// The last frame can answer a pick as it stands: drawn, and without the Line Style (whose frames hold the
    /// material in pick z, not the triangle).
    pub fn pick_reusable(&self) -> bool {
        self.frame_valid && !self.lined
    }

    pub fn decal_count(&self) -> u32 {
        self.decal_count
    }

    /// Whether `record` with this dome will run the prefilter first (the atlas is stale or never made).
    /// The attachments let go (RtRenderer::rest; the caller has the device idle): `ensure_targets` makes them again.
    pub fn free_targets(&mut self, ctx: &VkContext) {
        for t in [self.targets.take(), self.sizes.take_by()].into_iter().flatten() {
            t.destroy(ctx);
        }
        if let Some(l) = self.line.take() {
            l.destroy(ctx);
        }
        if let Some(a) = self.accum.take() {
            a.destroy(ctx);
        }
        self.outline.free(ctx);
        self.frame_valid = false;
    }

    /// The view's own size (None: no second size is kept); no frame in flight.
    pub fn set_view_size(&mut self, ctx: &VkContext, full: Option<(u32, u32)>) {
        if let Some(t) = self.sizes.set_full(full) {
            t.destroy(ctx);
        }
        self.outline.set_view_size(ctx, full);
    }

    /// The other size's images go; no frame in flight.
    pub fn drop_size_by(&mut self, ctx: &VkContext) {
        if let Some(t) = self.sizes.take_by() {
            t.destroy(ctx);
        }
        self.outline.drop_size_by(ctx);
    }

    /// Bytes of the other size's images.
    pub fn held_by(&self) -> u64 {
        self.sizes.by().map_or(0, |t| t.held_bytes()) + self.outline.held_by()
    }

    pub fn env_stale(&self, key: &EnvKey) -> bool {
        self.env_key.as_ref() != Some(key)
    }

    /// (Re)makes the attachments at `width` x `height` (with storage use while `line`: the Line Style's pass reads
    /// and writes them, or `accum`: the live view's smooth edges write the mean into colour) and points the input
    /// attachments at them. The caller has the device idle for a resize.
    pub fn ensure_targets(
        &mut self,
        ctx: &VkContext,
        width: u32,
        height: u32,
        line: bool,
        accum: bool,
    ) -> Result<(), String> {
        // smooth edges turned off: their pass and mean go (made again by the next shared frame with them on)
        if !accum {
            if let Some(a) = self.accum.take() {
                a.destroy(ctx);
                if let Some(m) = self.targets.as_mut().and_then(|t| t.mean.take()) {
                    m.destroy(ctx);
                }
                self.sizes.take_by().into_iter().for_each(|t| t.destroy(ctx));
            }
        }
        let storage = line || accum;
        // (made with or without storage use: another one is no use at any size)
        if self.sizes.by().is_some_and(|t| t.storage != storage) {
            self.sizes.take_by().into_iter().for_each(|t| t.destroy(ctx));
        }
        if self.targets.as_ref().is_some_and(|t| t.storage != storage) {
            self.targets.take().into_iter().for_each(|t| t.destroy(ctx));
        }
        let gone = match self.sizes.turn(&mut self.targets, (width.max(1), height.max(1)), |t| (t.width, t.height)) {
            Turn::Same => return Ok(()),
            Turn::Back => None,
            Turn::Make(gone) => Some(gone),
        };
        self.frame_valid = false;
        let Some(gone) = gone else {
            if let Some(t) = self.targets.as_ref() {
                self.point_at(ctx, t);
            }
            return Ok(());
        };
        gone.into_iter().for_each(|t| t.destroy(ctx));
        // (a view made next may be given the handle of one just gone)
        if let Some(a) = self.accum.as_mut() {
            a.bound = None;
        }
        // the Line Style turned off: its pass and scratch go too (made again by the next frame that draws lines)
        if !line {
            if let Some(l) = self.line.take() {
                l.destroy(ctx);
            }
        }
        let w = width.max(1);
        let h = height.max(1);
        let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            | vk::ImageUsageFlags::TRANSFER_SRC
            | vk::ImageUsageFlags::INPUT_ATTACHMENT;
        if storage {
            usage |= vk::ImageUsageFlags::STORAGE;
        }
        let sampled_usage = usage | vk::ImageUsageFlags::SAMPLED;
        let color = GpuImage::new_2d(ctx, w, h, COLOR_FORMAT, usage, false)?;
        let depth_out = GpuImage::new_2d(ctx, w, h, DEPTH_OUT_FORMAT, sampled_usage, false)?;
        let pick = GpuImage::new_2d(ctx, w, h, PICK_FORMAT, sampled_usage, false)?;
        let reflect = GpuImage::new_2d(
            ctx,
            w,
            h,
            REFLECT_FORMAT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::SAMPLED,
            false,
        )?;
        let (depth_image, depth_memory, depth_view) = unsafe { create_depth_image(ctx, w, h)? };
        let views = [color.view, depth_out.view, pick.view, depth_view, reflect.view];
        let fb_ci = vk::FramebufferCreateInfo::default()
            .render_pass(self.render_pass)
            .attachments(&views)
            .width(w)
            .height(h)
            .layers(1);
        let framebuffer = unsafe { ctx.device.create_framebuffer(&fb_ci, None) }
            .map_err(|e| format!("raster create_framebuffer: {e}"))?;
        let gtao_views = [color.view];
        let gtao_fb_ci = vk::FramebufferCreateInfo::default()
            .render_pass(self.gtao_pass)
            .attachments(&gtao_views)
            .width(w)
            .height(h)
            .layers(1);
        let gtao_fb = unsafe { ctx.device.create_framebuffer(&gtao_fb_ci, None) }
            .map_err(|e| format!("raster create_framebuffer(gtao): {e}"))?;
        let made = RasterTargets {
            width: w,
            height: h,
            storage,
            color,
            depth_out,
            pick,
            reflect,
            color_copy: None,
            mean: None,
            depth_image,
            depth_memory,
            depth_view,
            framebuffer,
            gtao_fb,
        };
        self.point_at(ctx, &made);
        self.targets = Some(made);
        Ok(())
    }

    /// The set names these targets' images. No frame in flight.
    fn point_at(&self, ctx: &VkContext, t: &RasterTargets) {
        let input = |view: vk::ImageView, layout: vk::ImageLayout| {
            [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(layout)]
        };
        let i_depth = input(t.depth_out.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let i_pick = input(t.pick.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let i_color = input(t.color.view, vk::ImageLayout::GENERAL);
        let i_reflect = input(t.reflect.view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let mut writes: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(6);
        for (binding, info) in [
            (B_IN_DEPTH, &i_depth),
            (B_IN_PICK, &i_pick),
            (B_IN_COLOR, &i_color),
        ] {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.desc_set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::INPUT_ATTACHMENT)
                    .image_info(info),
            );
        }
        for (binding, info) in [(B_SAMPLED_DEPTH, &i_depth), (B_SAMPLED_PICK, &i_pick), (B_SAMPLED_REFLECT, &i_reflect)] {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.desc_set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(info),
            );
        }
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        if let Some(copy) = t.color_copy.as_ref() {
            self.point_at_copy(ctx, copy);
        }
    }

    /// The set names the finished colour's copy.
    fn point_at_copy(&self, ctx: &VkContext, copy: &GpuImage) {
        let info = [vk::DescriptorImageInfo::default()
            .image_view(copy.view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(self.desc_set)
            .dst_binding(B_SAMPLED_COLOR)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&info)];
        unsafe { ctx.device.update_descriptor_sets(&write, &[]) };
    }

    /// Per-vertex clay mask shades, where their meshes lie in the vertex buffer of `cap` vertices (none = no mesh has
    /// one); every other vertex is unmasked. Writes only the shades that changed or moved while the buffer is the same.
    /// The caller has the device idle (the buffer may be in use by the last frame).
    pub fn set_mask(&mut self, ctx: &VkContext, cap: u32, shades: &[(MaskRun, &[f32])]) -> Result<(), String> {
        let runs: Vec<MaskRun> = shades.iter().map(|s| s.0).collect();
        if shades.is_empty() && !self.has_mask {
            return Ok(());
        }
        if self.has_mask && !shades.is_empty() && self.mask_buf.size == cap as u64 * 4 {
            let (gone, new) = mask_changes(&self.mask_held, &runs);
            // unknown until both writes are done
            self.mask_held.clear();
            let ones = vec![1.0f32; gone.iter().map(|r| r.len as usize).max().unwrap_or(0)];
            let at = |r: &MaskRun, shade: &[f32]| -> (u64, Vec<u8>) {
                (r.off as u64 * 4, bytemuck::cast_slice::<f32, u8>(shade).to_vec())
            };
            let unmask: Vec<(u64, Vec<u8>)> = gone.iter().map(|r| at(r, &ones[..r.len as usize])).collect();
            let mask: Vec<(u64, Vec<u8>)> = new.iter().map(|&i| at(&runs[i], shades[i].1)).collect();
            for part in [unmask, mask] {
                let part: Vec<(u64, Cow<[u8]>)> = part.into_iter().map(|(o, b)| (o, Cow::Owned(b))).collect();
                self.mask_buf.write_runs(ctx, &part)?;
            }
            self.mask_held = runs;
            return Ok(());
        }
        let mut data = vec![1.0f32; if shades.is_empty() { 4 } else { cap as usize }];
        for (r, shade) in shades {
            data[r.off as usize..(r.off + r.len) as usize].copy_from_slice(shade);
        }
        let buf = GpuBuffer::new_device_from_bytes(
            ctx,
            bytemuck::cast_slice(&data),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let old = std::mem::replace(&mut self.mask_buf, buf);
        ctx.trace_replaced_buffer("raster mask", old.buffer, self.mask_buf.buffer);
        old.destroy(ctx);
        self.has_mask = !shades.is_empty();
        self.mask_held = runs;
        Ok(())
    }

    /// A mesh's changed shades, queued ahead of the next frame, where set_mask put the rest of them (`run`, with the
    /// number of what it holds after). False: they aren't there (then set_mask).
    pub fn patch_mask(&mut self, ctx: &VkContext, run: MaskRun, shades: &[(u64, &[u8])]) -> bool {
        let Some(held) = self.mask_held.iter_mut().find(|h| h.off == run.off && h.len == run.len) else { return false };
        if self.mask_buf.write_runs_queued(ctx, shades).is_err() {
            return false;
        }
        held.stamp = run.stamp;
        true
    }

    /// The deferred depth decals (material mode). The caller has the device idle.
    pub fn set_decals(&mut self, ctx: &VkContext, decals: &[GpuRasterDecal]) -> Result<(), String> {
        let one = [GpuRasterDecal::default()];
        let data: &[GpuRasterDecal] = if decals.is_empty() { &one } else { decals };
        let buf = GpuBuffer::new_device_from_bytes(
            ctx,
            bytemuck::cast_slice(data),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let old = std::mem::replace(&mut self.decal_buf, buf);
        ctx.trace_replaced_buffer("raster decals", old.buffer, self.decal_buf.buffer);
        old.destroy(ctx);
        self.decal_count = decals.len() as u32;
        Ok(())
    }

    /// Points the descriptor set at the renderer's current buffers / textures, every frame. The caller has waited for
    /// the previous frame (the set is not in use). Never skipped when the handles equal the last frame's: a buffer or
    /// image destroyed and made again (a sculpt step's mask, gInstances, the lights, a texture slot) can be given the
    /// very handle value it had, and a set left as it was would point at the freed memory -- the GPU then reads
    /// memory that is gone, and the frame never ends (the shared view's sculpt hang). ~20 descriptor writes a frame.
    pub fn bind(
        &mut self,
        ctx: &VkContext,
        b: &RasterBindings,
        fallback_view: vk::ImageView,
        sampler: vk::Sampler,
    ) {
        let sb = |buf: vk::Buffer| {
            [vk::DescriptorBufferInfo {
                buffer: buf,
                offset: 0,
                range: vk::WHOLE_SIZE,
            }]
        };
        let storage = [
            (B_INSTANCES, sb(b.instances)),
            (B_VERTICES, sb(b.vertices)),
            (B_UV1, sb(b.uv1)),
            (B_INDICES, sb(b.indices)),
            (B_MATERIALS, sb(b.materials)),
            (B_LIGHTS, sb(b.lights)),
            (B_SVM_NODES, sb(b.svm_nodes)),
            (B_SVM_DATA, sb(b.svm_data)),
            (B_VOLUMES, sb(b.volumes)),
            (B_VOLUME_VOXELS, sb(b.volume_voxels)),
            (B_LIGHT_TABLES, sb(b.light_tables)),
            (B_MASK, sb(self.mask_buf.buffer)),
            (B_DECALS, sb(self.decal_buf.buffer)),
            (B_CURVES, sb(b.curves)),
            (B_ATTR_TABLE, sb(b.attr_table)),
            (B_ATTR_DATA, sb(b.attr_data)),
            (B_SHADOW_LIGHTS, sb(self.shadow.lights_buffer())),
            (B_SHADOW_LAYERS, sb(self.shadow.layers_buffer())),
        ];
        let uniform = [(B_CAMERA, sb(b.camera)), (B_UNIFORMS, sb(self.ubo.buffer))];
        let sampled = |view: vk::ImageView, layout: vk::ImageLayout| {
            [vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(view)
                .image_layout(layout)]
        };
        let dome = sampled(
            if b.dome_view == vk::ImageView::null() {
                fallback_view
            } else {
                b.dome_view
            },
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        );
        let env = sampled(self.env_image.view, vk::ImageLayout::GENERAL);
        let env_out = [vk::DescriptorImageInfo::default()
            .image_view(self.env_image.view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let views: Vec<vk::ImageView> = if b.textures.is_empty() {
            vec![fallback_view]
        } else {
            b.textures.clone()
        };
        let tex_infos: Vec<vk::DescriptorImageInfo> = views
            .iter()
            .take(ctx.max_raster_textures.max(1) as usize)
            .map(|&v| {
                vk::DescriptorImageInfo::default()
                    .sampler(sampler)
                    .image_view(v)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            })
            .collect();
        let mut writes: Vec<vk::WriteDescriptorSet> = Vec::with_capacity(20);
        for (binding, info) in storage.iter() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.desc_set)
                    .dst_binding(*binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info),
            );
        }
        for (binding, info) in uniform.iter() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.desc_set)
                    .dst_binding(*binding)
                    .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                    .buffer_info(info),
            );
        }
        for (binding, info) in [(B_DOME_TEX, &dome), (B_ENV_PRE, &env)] {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(self.desc_set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(info),
            );
        }
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set)
                .dst_binding(B_ENV_PRE_OUT)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&env_out),
        );
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set)
                .dst_binding(B_TEXTURES)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&tex_infos),
        );
        let shadow_map = [vk::DescriptorImageInfo::default()
            .image_view(self.shadow.atlas_view())
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let shadow_cmp = [vk::DescriptorImageInfo::default().sampler(self.shadow.sampler)];
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set)
                .dst_binding(B_SHADOW_MAP)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&shadow_map),
        );
        writes.push(
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set)
                .dst_binding(B_SHADOW_CMP)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&shadow_cmp),
        );
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        if crate::vk_ctx::share_trace() {
            eprintln!(
                "[rostrum-rt-share] raster descriptors rewritten for this frame ({} writes): instances {:#x}, vertices \
                 {:#x}, indices {:#x}, lights {:#x}, mask {:#x}",
                writes.len(),
                vk::Handle::as_raw(b.instances),
                vk::Handle::as_raw(b.vertices),
                vk::Handle::as_raw(b.indices),
                vk::Handle::as_raw(b.lights),
                vk::Handle::as_raw(self.mask_buf.buffer)
            );
        }
    }

    pub fn write_uniforms(&self, u: &RasterUniforms) {
        self.ubo.write_mapped(bytemuck::bytes_of(u));
    }

    /// This frame's shadow maps (raster_shadow.rs): writes the lights' and layers' buffers, (re)makes the atlas when
    /// it is too small or of another side, and returns the layers to draw again. Before `bind` (a new atlas is a new
    /// view), with no frame in flight.
    pub fn prepare_shadows(&mut self, ctx: &VkContext, setup: &ShadowSetup, size: u32) -> Result<Vec<u32>, String> {
        self.shadow.prepare(ctx, setup, size)
    }

    /// The shadow maps' memory given back (raster_shadow.rs release).
    pub fn release_shadows(&mut self, ctx: &VkContext) -> Result<(), String> {
        self.shadow.release(ctx)
    }

    /// Bytes on the card: (the view's own images, the shadow maps).
    pub fn held_bytes(&self) -> (u64, u64) {
        (self.targets.as_ref().map_or(0, |t| t.held_bytes()), self.shadow.bytes())
    }

    /// The shadow maps hold nothing trustworthy (a frame that was to draw them failed): all drawn again next time.
    pub fn invalidate_shadows(&mut self) {
        self.shadow.invalidate();
    }

    /// The prefiltered dome atlas (csPrefilterEnv): GGX bands + cosine irradiance of the current dome, recorded
    /// before the render pass. Its first use moves the atlas to GENERAL, where it stays.
    fn record_prefilter(&mut self, ctx: &VkContext, cmd: vk::CommandBuffer) {
        let dev = &ctx.device;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        // Earlier frames' fragment reads before the compute writes (and the one-time layout change).
        let before = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_READ)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .old_layout(if self.env_layout_ready {
                vk::ImageLayout::GENERAL
            } else {
                vk::ImageLayout::UNDEFINED
            })
            .new_layout(vk::ImageLayout::GENERAL)
            .image(self.env_image.image)
            .subresource_range(range)];
        let between = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(self.env_image.image)
            .subresource_range(range)];
        let after = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(self.env_image.image)
            .subresource_range(range)];
        unsafe {
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&before),
            );
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipes.get(RasterPipe::Prefilter));
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_layout,
                0,
                &[self.desc_set],
                &[],
            );
            // the mean band, then the bands that read it
            let mean_row = ENV_H * ENV_MEAN_BAND / 8;
            dev.cmd_dispatch_base(cmd, 0, mean_row, 0, ENV_W.div_ceil(8), ENV_H.div_ceil(8), 1);
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&between),
            );
            dev.cmd_dispatch(cmd, ENV_W.div_ceil(8), mean_row, 1);
            dev.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&after),
            );
        }
        self.env_layout_ready = true;
    }

    /// Records the frame: the prefilter when the dome changed (material mode), subpass 0's surfaces, subpass 1's
    /// deferred layers; with `present`, copies colour / depth into the renderer's presentation images
    /// (FrameTargets.out_color / out_depth, kept in GENERAL layout, same size).
    pub fn record(
        &mut self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        frame: &RasterFrame,
    ) -> Result<(), String> {
        if self.targets.is_none() {
            return Err("raster: no targets".into());
        }
        let mut plan = frame.plan;
        // before anything is recorded: the set must not change once a command uses it
        if plan.reflect {
            if let Err(e) = self.ensure_color_copy(ctx) {
                eprintln!("[rostrum-rt] viewport reflections left out: {e}");
                plan.reflect = false;
            }
        }
        let drawn = |d: &&RasterDraw| d.kind == DrawKind::Mesh && d.vertex_count > 0 && d.instance_count > 0;
        let clear = frame.clear.filter(|_| plan.surface != SurfacePipe::Xray);
        let is_clear = |d: &RasterDraw| clear.is_some_and(|c| c(d.material));
        let mut glass: Vec<&RasterDraw> = frame.draws.iter().filter(drawn).filter(|d| is_clear(d)).collect();
        if !glass.is_empty() {
            if let Err(e) = self.ensure_color_copy(ctx) {
                eprintln!("[rostrum-rt] the picture behind glass left out: {e}");
                glass.clear();
            }
        }
        let last = !glass.is_empty();
        if plan.needs_env {
            if let Some(key) = frame.env {
                if self.env_stale(&key) {
                    self.record_prefilter(ctx, cmd);
                    self.env_key = Some(key);
                }
            }
        }
        // the lights' shadow maps whose casters, light or matrix changed, before the surfaces read them
        if let Some(sd) = frame.shadows.filter(|s| !s.layers.is_empty()) {
            let casters: Vec<crate::raster_shadow::Caster> = frame
                .draws
                .iter()
                .filter(|d| d.vertex_count > 0 && d.instance_count > 0)
                .map(|d| crate::raster_shadow::Caster {
                    first_instance: d.first_instance + d.from,
                    instances: d.instance_count,
                    count: if d.kind == DrawKind::Ribbon { d.segments } else { d.vertex_count },
                    strands: d.kind == DrawKind::Ribbon,
                })
                .collect();
            unsafe {
                self.shadow.record(ctx, cmd, self.pipe_layout, self.desc_set, &casters, sd.layers, sd.layer_light);
            }
        }
        let t = self.targets.as_ref().unwrap();
        let dev = &ctx.device;
        let (w, h) = (t.width, t.height);
        let clears = [
            vk::ClearValue {
                color: vk::ClearColorValue { float32: [0.0; 4] },
            },
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [1.0, 1.0, 1.0, 1.0],
                },
            },
            vk::ClearValue {
                color: vk::ClearColorValue {
                    uint32: [PICK_NONE; 4],
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
            vk::ClearValue {
                color: vk::ClearColorValue { uint32: [0; 4] },
            },
        ];
        let area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: w,
                height: h,
            },
        };
        let begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(t.framebuffer)
            .render_area(area)
            .clear_values(&clears);
        // Standard viewport: NDC y = -1 lands on row 0, the path tracer's row 0 (generateCameraRay), so no flip.
        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: w as f32,
            height: h as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        // the items shown In front, in the depth buffer's nearest part (raster.slang surfaceDepth undoes it)
        let before = [vk::Viewport { max_depth: FRONT_DEPTH, ..viewport[0] }];
        let push_as = |first: u32, glass: bool, front: bool, step: u32| {
            let p = [first, u32::from(glass) | u32::from(front) << 1, 0u32, step];
            unsafe {
                dev.cmd_push_constants(
                    cmd,
                    self.pipe_layout,
                    vk::ShaderStageFlags::VERTEX,
                    0,
                    bytemuck::bytes_of(&p),
                )
            };
        };
        let push = |first: u32, step: u32| push_as(first, false, false, step);
        // a surface's draw: its numbers, and the part of the depth buffer it goes in
        let surface = |d: &RasterDraw, glass: bool, step: u32| {
            push_as(d.first_instance, glass, d.front, step);
            unsafe {
                dev.cmd_set_viewport(cmd, 0, if d.front { &before } else { &viewport });
                dev.cmd_draw(cmd, d.vertex_count, d.instance_count / step, 0, d.from);
            }
        };
        // a groom's: at the size it has on screen
        let groom = |d: &RasterDraw| {
            let (lod, steps) = frame.strands.get(&d.object_id).copied().unwrap_or_default();
            let count = if lod.per == 0 { d.vertex_count } else { lod.vertices(d.segments, steps) };
            let [shape, every] = lod.push();
            let p = [d.first_instance, u32::from(d.front) << 1, shape, every];
            unsafe {
                dev.cmd_push_constants(cmd, self.pipe_layout, vk::ShaderStageFlags::VERTEX, 0, bytemuck::bytes_of(&p));
                dev.cmd_set_viewport(cmd, 0, if d.front { &before } else { &viewport });
                dev.cmd_draw(cmd, count, d.instance_count, 0, d.from);
            }
        };
        let [mesh_pipe, ribbon_pipe] = surface_pipes(plan.surface, frame.core).map(|p| self.pipes.get(p));
        unsafe {
            dev.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
            dev.cmd_set_viewport(cmd, 0, &viewport);
            dev.cmd_set_scissor(cmd, 0, &[area]);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipe_layout,
                0,
                &[self.desc_set],
                &[],
            );

            // --- Subpass 0: surfaces ---
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, mesh_pipe);
            for d in frame.draws.iter().filter(drawn).filter(|d| !last || !is_clear(d)) {
                let step = if frame.thin && d.from == 0 { instance_step(frame.draws, d) } else { 1 };
                surface(d, false, step);
            }
            if plan.ribbons {
                dev.cmd_bind_pipeline(
                    cmd,
                    vk::PipelineBindPoint::GRAPHICS,
                    ribbon_pipe,
                );
                for d in frame.draws.iter().filter(|d| d.kind == DrawKind::Ribbon) {
                    if d.vertex_count == 0 || d.instance_count == 0 {
                        continue;
                    }
                    groom(d);
                }
            }
            dev.cmd_set_viewport(cmd, 0, &viewport);

            // --- Subpass 1: deferred layers over the surfaces ---
            dev.cmd_next_subpass(cmd, vk::SubpassContents::INLINE);
            let mut wrote_color = false;
            if plan.background {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipes.get(RasterPipe::Background));
                dev.cmd_draw(cmd, 3, 1, 0, 0);
                wrote_color = true;
            }
            if plan.decals && self.decal_count > 0 {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipes.get(RasterPipe::Decal));
                for di in 0..self.decal_count {
                    // Each decal reads the colour the one before wrote (subpass self-dependency).
                    if wrote_color {
                        self.decal_barrier(ctx, cmd);
                    }
                    push(di, 0);
                    dev.cmd_draw(cmd, 6, 1, 0, 0);
                    wrote_color = true;
                }
            }
            if plan.volumes && frame.volume_count > 0 {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipes.get(RasterPipe::Volume));
                push(0, 0);
                dev.cmd_draw(cmd, 6, frame.volume_count, 0, 0);
            }
            dev.cmd_end_render_pass(cmd);

            // --- What lets light through, over a copy of all that, then the decals that lie on it ---
            if let Some(copy) = t.color_copy.as_ref().filter(|_| last) {
                self.record_color_copy(ctx, cmd, t, copy);
                let more = vk::RenderPassBeginInfo::default()
                    .render_pass(self.render_pass_more)
                    .framebuffer(t.framebuffer)
                    .render_area(area);
                dev.cmd_begin_render_pass(cmd, &more, vk::SubpassContents::INLINE);
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, mesh_pipe);
                for d in &glass {
                    let step = if frame.thin && d.from == 0 { instance_step(frame.draws, d) } else { 1 };
                    surface(d, true, step);
                }
                dev.cmd_set_viewport(cmd, 0, &viewport);
                dev.cmd_next_subpass(cmd, vk::SubpassContents::INLINE);
                if plan.decals && self.decal_count > 0 {
                    dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipes.get(RasterPipe::Decal));
                    for di in 0..self.decal_count {
                        if di > 0 {
                            self.decal_barrier(ctx, cmd);
                        }
                        push_as(di, true, false, 0);
                        dev.cmd_draw(cmd, 6, 1, 0, 0);
                    }
                }
                dev.cmd_end_render_pass(cmd);
            }

            if plan.reflect || plan.gtao || plan.cavity {
                self.record_over(ctx, cmd, t, area, &viewport, &plan);
            }

            if let Some(push) = frame.line.as_ref() {
                self.record_line(ctx, cmd, push);
            }

            // the live view's smooth edges: after the lines (they are smoothed too), before the copy out
            if let Some(step) = frame.accum {
                self.record_accum(ctx, cmd, step);
            }

            self.record_outline(ctx, cmd, t);

            if let Some((dst_color, dst_depth)) = frame.present {
                // (exported presentation images: their ownership transfers wrap the whole command buffer, vk_ctx.rs)
                let to_xfer = [
                    general_barrier(dst_color, true),
                    general_barrier(dst_depth, true),
                ];
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&to_xfer),
                );
                let layers = vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let region = [vk::ImageCopy {
                    src_subresource: layers,
                    src_offset: vk::Offset3D::default(),
                    dst_subresource: layers,
                    dst_offset: vk::Offset3D::default(),
                    extent: vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    },
                }];
                dev.cmd_copy_image(
                    cmd,
                    t.color.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_color,
                    vk::ImageLayout::GENERAL,
                    &region,
                );
                dev.cmd_copy_image(
                    cmd,
                    t.depth_out.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_depth,
                    vk::ImageLayout::GENERAL,
                    &region,
                );
                let from_xfer = [
                    general_barrier(dst_color, false),
                    general_barrier(dst_depth, false),
                ];
                dev.cmd_pipeline_barrier2(
                    cmd,
                    &vk::DependencyInfo::default().image_memory_barriers(&from_xfer),
                );
            }
        }
        self.frame_valid = true;
        self.lined = frame.line.is_some();
        Ok(())
    }

    /// The mask this frame's `outline.prepare` made ready, against the ids and the depth the frame left.
    unsafe fn record_outline(&self, ctx: &VkContext, cmd: vk::CommandBuffer, t: &RasterTargets) {
        let read = |to_read: bool| {
            let (left, sampled) = (
                (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_WRITE),
                (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_READ),
            );
            let after = (vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags2::ALL_COMMANDS, vk::AccessFlags2::MEMORY_READ);
            let (from, to) = if to_read { (left, sampled) } else { (sampled, after) };
            let one = |image: vk::Image| {
                vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(from.1)
                    .src_access_mask(from.2)
                    .dst_stage_mask(to.1)
                    .dst_access_mask(to.2)
                    .old_layout(from.0)
                    .new_layout(to.0)
                    .image(image)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
            };
            let both = [one(t.depth_out.image), one(t.pick.image)];
            ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&both));
        };
        let draws = self.outline.draws();
        if draws {
            read(true);
        }
        self.outline.record(ctx, cmd, self.desc_set);
        if draws {
            read(false);
        }
    }

    /// The same over a frame of the path tracer's (`Shown::Traced`): nothing of this state's own targets is read.
    pub fn record_outline_traced(&self, ctx: &VkContext, cmd: vk::CommandBuffer) {
        self.outline.record(ctx, cmd, self.desc_set);
    }

    /// This frame's outline over the picture `record` draws, before it is recorded.
    pub fn prepare_outline(&mut self, ctx: &VkContext, ask: OutlineAsk) {
        if let Some(t) = self.targets.as_ref() {
            self.outline.prepare(ctx, ask, Shown::Raster { depth: &t.depth_out, pick: &t.pick });
        }
    }

    /// Makes the Line Style's pass (the first time) and points it at the current targets, before a frame that draws
    /// lines is recorded (it may submit its scratch's layout change; the caller has no frame in flight). A GPU that
    /// can't make it draws no lines (said once), never a failed frame.
    pub fn prepare_line(&mut self, ctx: &VkContext) {
        if self.line_failed || !self.targets.as_ref().map_or(false, |t| t.storage) {
            return;
        }
        if self.line.is_none() {
            match LineGpu::new(ctx) {
                Ok(l) => self.line = Some(l),
                Err(e) => {
                    eprintln!("[rostrum-rt] Line Style viewport pass unavailable: {e}");
                    self.line_failed = true;
                    return;
                }
            }
        }
        let (Some(t), Some(line)) = (self.targets.as_ref(), self.line.as_mut()) else {
            return;
        };
        if let Err(e) = line.bind(
            ctx,
            t.color.view,
            t.depth_out.view,
            t.pick.view,
            t.width,
            t.height,
        ) {
            eprintln!("[rostrum-rt] Line Style viewport pass: {e}");
        }
    }

    /// The finished colour's copy (fsReflect reads it while it writes the colour), in the current targets.
    fn ensure_color_copy(&mut self, ctx: &VkContext) -> Result<(), String> {
        let Some((w, h)) = self.targets.as_ref().filter(|t| t.color_copy.is_none()).map(|t| (t.width, t.height)) else {
            return Ok(());
        };
        let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
        let copy = GpuImage::new_2d(ctx, w, h, COLOR_FORMAT, usage, false)?;
        self.point_at_copy(ctx, &copy);
        if let Some(t) = self.targets.as_mut() {
            t.color_copy = Some(copy);
        }
        Ok(())
    }

    /// One decal's colour written before the next reads it (subpass 1's self-dependency).
    unsafe fn decal_barrier(&self, ctx: &VkContext, cmd: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::INPUT_ATTACHMENT_READ)];
        ctx.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::DependencyFlags::BY_REGION,
            &mb,
            &[],
            &[],
        );
    }

    /// The colour as it stands (TRANSFER_SRC, between two passes) copied for the shaders to read (gSampledColor).
    unsafe fn record_color_copy(&self, ctx: &VkContext, cmd: vk::CommandBuffer, t: &RasterTargets, copy: &GpuImage) {
        let dev = &ctx.device;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let copy_barrier = |to_write: bool| {
            let b = vk::ImageMemoryBarrier2::default().image(copy.image).subresource_range(range);
            [if to_write {
                // whatever the last copy left in it is written over
                b.src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_READ)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            } else {
                b.src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            }]
        };
        dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&copy_barrier(true)));
        let layers = vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        let region = [vk::ImageCopy {
            src_subresource: layers,
            dst_subresource: layers,
            extent: vk::Extent3D { width: t.width, height: t.height, depth: 1 },
            ..Default::default()
        }];
        dev.cmd_copy_image(
            cmd,
            t.color.image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            copy.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &region,
        );
        dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&copy_barrier(false)));
    }

    /// The passes over the finished attachments (TRANSFER_SRC after the main render pass): reflections in the picture
    /// (fsReflect, from a copy of the colour), then Material-mode GTAO + screen-space contact shadows (fsGtao)
    /// or Solid's Cavity (fsCavity). Transitions depth_out, pick and reflect to SHADER_READ_ONLY_OPTIMAL, changes the
    /// colour in place via gtao_pass,
    /// then restores TRANSFER_SRC_OPTIMAL for Line Style / copies out / pick readback.
    unsafe fn record_over(
        &self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        t: &RasterTargets,
        area: vk::Rect2D,
        viewport: &[vk::Viewport],
        plan: &PassPlan,
    ) {
        let dev = &ctx.device;
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let barrier = |image: vk::Image, to_read: bool| {
            let (old, new, src_stage, src_access, dst_stage, dst_access) = if to_read {
                (
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                )
            } else {
                (
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::SHADER_READ,
                    vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::SHADER_STORAGE_READ
                        | vk::AccessFlags2::SHADER_STORAGE_WRITE
                        | vk::AccessFlags2::TRANSFER_READ,
                )
            };
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .old_layout(old)
                .new_layout(new)
                .image(image)
                .subresource_range(range)
        };
        let to_read = [
            barrier(t.depth_out.image, true),
            barrier(t.pick.image, true),
            barrier(t.reflect.image, true),
        ];
        dev.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&to_read),
        );
        let over = |pipe: vk::Pipeline| {
            let begin = vk::RenderPassBeginInfo::default()
                .render_pass(self.gtao_pass)
                .framebuffer(t.gtao_fb)
                .render_area(area);
            dev.cmd_begin_render_pass(cmd, &begin, vk::SubpassContents::INLINE);
            dev.cmd_set_viewport(cmd, 0, viewport);
            dev.cmd_set_scissor(cmd, 0, &[area]);
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipe_layout,
                0,
                &[self.desc_set],
                &[],
            );
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipe);
            dev.cmd_draw(cmd, 3, 1, 0, 0);
            dev.cmd_end_render_pass(cmd);
        };
        if let Some(copy) = t.color_copy.as_ref().filter(|_| plan.reflect) {
            self.record_color_copy(ctx, cmd, t, copy);
            over(self.pipes.get(RasterPipe::Reflect));
        }
        if plan.gtao {
            over(self.pipes.get(RasterPipe::Gtao));
        }
        if plan.cavity {
            over(self.pipes.get(RasterPipe::Cavity));
        }
        let back = [
            barrier(t.depth_out.image, false),
            barrier(t.pick.image, false),
            barrier(t.reflect.image, false),
        ];
        dev.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&back),
        );
    }

    /// The Line Style's pass over the finished attachments (TRANSFER_SRC after the render pass): to GENERAL for the
    /// compute pass, then back for the copies out. Nothing unless prepare_line made it ready for these targets.
    unsafe fn record_line(&self, ctx: &VkContext, cmd: vk::CommandBuffer, push: &LinePush) {
        let (Some(t), Some(line)) = (self.targets.as_ref(), self.line.as_ref()) else {
            return;
        };
        if !t.storage || !line.ready() {
            return;
        }
        let images = [t.color.image, t.depth_out.image, t.pick.image];
        let barrier = |image: vk::Image, to_compute: bool| {
            let (old, new, src_stage, src_access, dst_stage, dst_access) = if to_compute {
                (
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags2::FRAGMENT_SHADER,
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE,
                )
            } else {
                (
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    vk::AccessFlags2::SHADER_STORAGE_WRITE,
                    vk::PipelineStageFlags2::TRANSFER,
                    vk::AccessFlags2::TRANSFER_READ,
                )
            };
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(src_stage)
                .src_access_mask(src_access)
                .dst_stage_mask(dst_stage)
                .dst_access_mask(dst_access)
                .old_layout(old)
                .new_layout(new)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
        };
        let to_compute = images.map(|i| barrier(i, true));
        ctx.device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&to_compute),
        );
        line.record(ctx, cmd, push);
        let back = images.map(|i| barrier(i, false));
        ctx.device.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&back),
        );
    }

    /// Makes the live view's smooth-edges pass (the first time) and points it at the current targets, then says this
    /// frame's part in the mean (`accum_step`) and counts it. None: the targets have no storage use, or the GPU can't
    /// make the pass (said once; the picture is then one frame, as before). The caller has no frame in flight.
    pub fn prepare_accum(&mut self, ctx: &VkContext, restart: bool, n: u32) -> Option<AccumStep> {
        if self.accum_failed || !self.targets.as_ref().map_or(false, |t| t.storage) {
            return None;
        }
        if self.accum.is_none() {
            match AccumGpu::new(ctx) {
                Ok(a) => self.accum = Some(a),
                Err(e) => {
                    eprintln!("[rostrum-rt] Luna Raster smooth edges unavailable: {e}");
                    self.accum_failed = true;
                    return None;
                }
            }
        }
        let (Some(t), Some(acc)) = (self.targets.as_mut(), self.accum.as_mut()) else {
            return None;
        };
        if let Err(e) = acc.bind(ctx, t) {
            eprintln!("[rostrum-rt] Luna Raster smooth edges: {e}");
            return None;
        }
        let step = accum_step(acc.filled, restart, n);
        if !step.hold {
            acc.filled = step.k + 1;
        }
        Some(step)
    }

    /// The smooth-edges pass over the finished colour (TRANSFER_SRC after the render pass, GTAO and the lines): to
    /// GENERAL for the compute pass, then back for the copy out. Nothing unless prepare_accum made it ready.
    unsafe fn record_accum(&self, ctx: &VkContext, cmd: vk::CommandBuffer, step: AccumStep) {
        let (Some(t), Some(acc)) = (self.targets.as_ref(), self.accum.as_ref()) else {
            return;
        };
        if !t.storage || acc.bound != Some(t.color.view) {
            return;
        }
        let range = vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
        let to_compute = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags2::FRAGMENT_SHADER
                    | vk::PipelineStageFlags2::COMPUTE_SHADER,
            )
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .image(t.color.image)
            .subresource_range(range)];
        ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&to_compute));
        acc.record(ctx, cmd, step, t.width, t.height);
        let back = [vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(t.color.image)
            .subresource_range(range)];
        ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&back));
    }

    /// Records copies of the whole colour / depth-out attachments into host buffers (the non-GL readback path).
    pub fn record_readback(
        &self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        color_buf: vk::Buffer,
        depth_buf: vk::Buffer,
    ) {
        let Some(t) = self.targets.as_ref() else {
            return;
        };
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: t.width,
                height: t.height,
                depth: 1,
            })];
        unsafe {
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                t.color.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                color_buf,
                &region,
            );
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                t.depth_out.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                depth_buf,
                &region,
            );
        }
    }

    /// Reads pick ids (4 u32 per pixel) and depth for the `w` x `h` region at (`x`, `y`) of the last frame, rows
    /// bottom-up like every Luna output (row 0 = the image's bottom). The region must lie inside the frame.
    /// One tiny transfer: a click (1 x 1) or a marquee costs a submit + a few KB.
    pub fn read_region(
        &mut self,
        ctx: &VkContext,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        out_ids: &mut [u32],
        out_depth: &mut [f32],
    ) -> Result<(), String> {
        let (tw, th) = self.dims().ok_or("raster pick: nothing rendered yet")?;
        if !self.frame_valid {
            return Err("raster pick: nothing rendered yet".into());
        }
        if !region_inside(x, y, w, h, tw, th) {
            return Err(format!(
                "raster pick: region {x},{y} {w}x{h} outside the {tw}x{th} frame"
            ));
        }
        let px = (w as usize) * (h as usize);
        if out_ids.len() < px * 4 || out_depth.len() < px {
            return Err("raster pick: output too small".into());
        }
        let ids_bytes = (px * 16) as u64;
        let need = ids_bytes + (px * 4) as u64;
        if self.pick_rb.as_ref().map_or(true, |b| b.size < need) {
            if let Some(old) = self.pick_rb.take() {
                old.destroy(ctx);
            }
            let cached = vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED;
            let plain =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let size = need.max(4096);
            self.pick_rb = Some(
                GpuBuffer::new(ctx, size, vk::BufferUsageFlags::TRANSFER_DST, cached, false)
                    .or_else(|_| {
                        GpuBuffer::new(ctx, size, vk::BufferUsageFlags::TRANSFER_DST, plain, false)
                    })?,
            );
        }
        let t = self.targets.as_ref().ok_or("raster pick: no targets")?;
        let rb = self.pick_rb.as_ref().unwrap();
        let (pick_img, depth_img, rb_buf) = (t.pick.image, t.depth_out.image, rb.buffer);
        ctx.submit_one_shot(|cmd| unsafe {
            let layers = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            let off = vk::Offset3D {
                x: x as i32,
                y: y as i32,
                z: 0,
            };
            let ext = vk::Extent3D {
                width: w,
                height: h,
                depth: 1,
            };
            let r_ids = [vk::BufferImageCopy::default()
                .buffer_offset(0)
                .image_subresource(layers)
                .image_offset(off)
                .image_extent(ext)];
            let r_dep = [vk::BufferImageCopy::default()
                .buffer_offset(ids_bytes)
                .image_subresource(layers)
                .image_offset(off)
                .image_extent(ext)];
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                pick_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                rb_buf,
                &r_ids,
            );
            ctx.device.cmd_copy_image_to_buffer(
                cmd,
                depth_img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                rb_buf,
                &r_dep,
            );
        })?;
        unsafe {
            std::ptr::copy_nonoverlapping(rb.mapped as *const u32, out_ids.as_mut_ptr(), px * 4);
            std::ptr::copy_nonoverlapping(
                rb.mapped.add(ids_bytes as usize) as *const f32,
                out_depth.as_mut_ptr(),
                px,
            );
        }
        for t in out_ids[..px * 4].chunks_exact_mut(4) {
            take_off_glass(t);
        }
        Ok(())
    }

    pub fn destroy(mut self, ctx: &VkContext) {
        self.pipes.destroy(); // (before the layout and the passes its workers make them with)
        for t in [self.targets.take(), self.sizes.take_by()].into_iter().flatten() {
            t.destroy(ctx);
        }
        self.shadow.destroy(ctx);
        self.outline.destroy(ctx);
        if let Some(b) = self.pick_rb.take() {
            b.destroy(ctx);
        }
        if let Some(l) = self.line.take() {
            l.destroy(ctx);
        }
        if let Some(a) = self.accum.take() {
            a.destroy(ctx);
        }
        unsafe {
            ctx.device.destroy_descriptor_pool(self.desc_pool, None);
            ctx.device.destroy_pipeline_layout(self.pipe_layout, None);
            ctx.device
                .destroy_descriptor_set_layout(self.desc_layout, None);
            ctx.device.destroy_render_pass(self.gtao_pass, None);
            ctx.device.destroy_render_pass(self.render_pass_more, None);
            ctx.device.destroy_render_pass(self.render_pass, None);
        }
        self.ubo.destroy(ctx);
        self.mask_buf.destroy(ctx);
        self.decal_buf.destroy(ctx);
        self.env_image.destroy(ctx);
    }
}

/// `w` x `h` at (`x`, `y`) lies inside a `tw` x `th` frame (and is not empty).
pub fn region_inside(x: u32, y: u32, w: u32, h: u32, tw: u32, th: u32) -> bool {
    w > 0 && h > 0 && (x as u64) + (w as u64) <= tw as u64 && (y as u64) + (h as u64) <= th as u64
}

// --- Phase 3: Hydra faces for picks, the pick frame plan, a hit's normal, no-RT rendered ---

/// Mask of a pick texel's object id without its tag bits (hair, shadow catcher).
pub const PICK_ID_MASK: u32 = 0x1FFF_FFFF;
/// A pick element the host's face table has no entry for (Hydra's elementId -1).
pub const PICK_NO_ELEMENT: u32 = 0xFFFF_FFFF;

/// Hydra's face for each triangle of a mesh fanned as hydra/mesh.cpp fans it: face `f` with `n` corners gives
/// `n - 2` triangles in order, a face under 3 corners none. hydra/mesh.cpp sends its own table (it also drops a
/// triangle with an out-of-range index); this is that table for a clean mesh, the reference the tests hold it to.
pub fn fan_face_map(face_vertex_counts: &[i32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(
        face_vertex_counts
            .iter()
            .map(|&n| (n.max(2) - 2) as usize)
            .sum(),
    );
    for (f, &n) in face_vertex_counts.iter().enumerate() {
        for _ in 2..n.max(2) {
            out.push(f as u32);
        }
    }
    out
}

/// One pick texel's element through its mesh's face table (`faces`, None = the mesh has none: its triangle
/// stands, as before Phase 3). A triangle past the table's end is `PICK_NO_ELEMENT`.
pub fn face_of_triangle(faces: Option<&[u32]>, triangle: u32) -> u32 {
    match faces {
        None => triangle,
        Some(t) => t.get(triangle as usize).copied().unwrap_or(PICK_NO_ELEMENT),
    }
}

/// Rewrites a pick region's texels (4 u32 each) in place: slot 3 gets the raw triangle in the mesh, slot 2 Hydra's
/// face (`faces_of(object id)` = that mesh's triangle -> face table). Background and hair texels are left alone:
/// hair's element is 6 x its segment, which Hydra's curves have no faces for.
pub fn map_pick_elements<'a, F>(ids: &mut [u32], mut faces_of: F)
where
    F: FnMut(u32) -> Option<&'a [u32]>,
{
    for t in ids.chunks_exact_mut(4) {
        if t[0] == PICK_NONE || (t[0] & OBJECT_TAG_HAIR) != 0 {
            continue;
        }
        let tri = t[2];
        t[3] = tri;
        t[2] = face_of_triangle(faces_of(t[0] & PICK_ID_MASK), tri);
    }
}

/// The camera and size a raster frame was drawn with (the pick target holds that frame's ids).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RasterCam {
    pub width: u32,
    pub height: u32,
    pub view: Mat4,
    pub proj: Mat4,
}

impl RasterCam {
    /// Same size and (to float noise) the same matrices.
    pub fn same_as(&self, o: &RasterCam) -> bool {
        let close = |a: &Mat4, b: &Mat4| {
            a.to_cols_array()
                .iter()
                .zip(b.to_cols_array().iter())
                .all(|(x, y)| (x - y).abs() <= 1e-5 * x.abs().max(y.abs()).max(1.0))
        };
        self.width == o.width
            && self.height == o.height
            && close(&self.view, &o.view)
            && close(&self.proj, &o.proj)
    }
}

/// What a pick through `ask` does with Luna's frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PickFrame {
    /// The last raster frame is this very picture: read its pick target as it is (the usual click on the view).
    Reuse,
    /// Draw one pick-only raster frame first (Rendered, another camera, or nothing drawn yet).
    Render,
    /// The live targets are exported to the host (the window's shared images) and another size: a pick frame would
    /// resize them under it, so the host picks some other way. Also an empty picture.
    Refuse,
}

/// The target size pick_frame_plan must keep: the live targets' size only when they are exported to the host
/// (the window's shared images); private targets may be resized for a pick frame of any size (None).
pub fn pick_size_guard(targets: Option<(u32, u32)>, exported: bool) -> Option<(u32, u32)> {
    if exported {
        targets
    } else {
        None
    }
}

/// `exported_targets`: the live targets' size when they are exported (pick_size_guard), else None.
pub fn pick_frame_plan(
    last: Option<&RasterCam>,
    frame_valid: bool,
    exported_targets: Option<(u32, u32)>,
    ask: &RasterCam,
) -> PickFrame {
    if ask.width == 0 || ask.height == 0 {
        return PickFrame::Refuse;
    }
    if let Some((tw, th)) = exported_targets {
        if (tw, th) != (ask.width, ask.height) {
            return PickFrame::Refuse;
        }
    }
    match last {
        Some(l) if frame_valid && l.same_as(ask) => PickFrame::Reuse,
        _ => PickFrame::Render,
    }
}

/// A picked triangle's world-space geometric normal (object-space corners through the instance's transform), unit
/// length, wound as the mesh is (the host turns it towards the camera). None for a degenerate triangle.
pub fn triangle_world_normal(corners: [[f32; 3]; 3], xf: Mat4) -> Option<Vec3> {
    let p = corners.map(|c| xf.transform_point3(Vec3::from(c)));
    let n = (p[1] - p[0]).cross(p[2] - p[0]);
    let len = n.length();
    if !(len > 1e-20) || !len.is_finite() {
        return None;
    }
    Some(n / len)
}

/// The view raster actually draws for `mode`: without hardware RT, Rendered is the material preview (Luna's own
/// materials, lights and dome), and the host shows Cycles instead when it can (core luna_policy.h).
pub fn raster_mode_for(mode: ViewMode) -> ViewMode {
    if mode == ViewMode::Rendered {
        ViewMode::Material
    } else {
        mode
    }
}

/// A GENERAL -> GENERAL barrier around the copies into the presentation images (other passes and the 3D view use
/// them in GENERAL): before = everything earlier, then transfer writes; after = transfer writes, then everything later.
/// Exported presentation images need nothing more here: every command buffer of the context takes them back from
/// VK_QUEUE_FAMILY_EXTERNAL first and hands them out again last (VkContext::note_exported_image).
fn general_barrier(image: vk::Image, before_copy: bool) -> vk::ImageMemoryBarrier2<'static> {
    let (src_stage, src_access, dst_stage, dst_access) = if before_copy {
        (
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
        )
    } else {
        (
            vk::PipelineStageFlags2::TRANSFER,
            vk::AccessFlags2::TRANSFER_WRITE,
            vk::PipelineStageFlags2::ALL_COMMANDS,
            vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
        )
    };
    vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src_stage)
        .src_access_mask(src_access)
        .dst_stage_mask(dst_stage)
        .dst_access_mask(dst_access)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        })
}

pub(crate) unsafe fn create_depth_image(
    ctx: &VkContext,
    w: u32,
    h: u32,
) -> Result<(vk::Image, vk::DeviceMemory, vk::ImageView), String> {
    let ci = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(DEPTH_FORMAT)
        .extent(vk::Extent3D {
            width: w,
            height: h,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let image = ctx
        .device
        .create_image(&ci, None)
        .map_err(|e| format!("raster depth create_image: {e}"))?;
    let req = ctx.device.get_image_memory_requirements(image);
    let mem_type =
        match ctx.find_memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            Ok(t) => t,
            Err(e) => {
                ctx.device.destroy_image(image, None);
                return Err(e);
            }
        };
    let alloc = vk::MemoryAllocateInfo::default()
        .allocation_size(req.size)
        .memory_type_index(mem_type);
    let memory = match ctx.device.allocate_memory(&alloc, None) {
        Ok(m) => m,
        Err(e) => {
            ctx.device.destroy_image(image, None);
            return Err(format!("raster depth allocate_memory: {e}"));
        }
    };
    if let Err(e) = ctx.device.bind_image_memory(image, memory, 0) {
        ctx.device.destroy_image(image, None);
        ctx.device.free_memory(memory, None);
        return Err(format!("raster depth bind_image_memory: {e}"));
    }
    let view_ci = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(DEPTH_FORMAT)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    match ctx.device.create_image_view(&view_ci, None) {
        Ok(view) => Ok((image, memory, view)),
        Err(e) => {
            ctx.device.destroy_image(image, None);
            ctx.device.free_memory(memory, None);
            Err(format!("raster depth create_image_view: {e}"))
        }
    }
}

#[cfg(test)]
mod tests {
    /// Two items of one shape are two instances of one mesh: one left out of a pick leaves the other, by its own number.
    #[test]
    fn a_pick_leaves_out_one_of_two_twins() {
        let d = |object_id: u32, instance_count: u32| RasterDraw { object_id, first_instance: 10, from: 0, instance_count, vertex_count: 3, segments: 0, material: 0, front: false, kind: DrawKind::Mesh };
        let gone = |object: u32, place: u32, of: u32| HiddenPlace { object, place, of };
        let runs = |out: Vec<RasterDraw>| out.iter().map(|d| (d.object_id, d.first_instance, d.from, d.instance_count)).collect::<Vec<_>>();
        let all = [d(7, 2), d(8, 1), d(9, 5)];
        assert_eq!(draws_without(&all, &[], &[]), all);
        assert_eq!(runs(draws_without(&all, &[8], &[gone(7, 0, 2)])), [(7, 10, 1, 1), (9, 10, 0, 5)]);
        assert_eq!(runs(draws_without(&all, &[], &[gone(7, 0, 2), gone(7, 1, 2), gone(9, 2, 5)])), [(8, 10, 0, 1), (9, 10, 0, 2), (9, 10, 3, 2)]);
        // more instances than items (each item's own copies): every one of the item's
        assert_eq!(runs(draws_without(&[d(9, 5)], &[], &[gone(9, 1, 2)])), [(9, 10, 0, 1), (9, 10, 2, 1), (9, 10, 4, 1)]);
        // shown In front: the same places marked, every instance still drawn once
        let marks = |out: Vec<RasterDraw>| out.iter().map(|d| (d.object_id, d.from, d.instance_count, d.front)).collect::<Vec<_>>();
        assert_eq!(draws_front(&all, &[], &[]), all);
        assert_eq!(marks(draws_front(&all, &[8], &[gone(7, 0, 2)])), [(7, 0, 1, true), (7, 1, 1, false), (8, 0, 1, true), (9, 0, 5, false)]);
        // a pick frame that left the first twin out: the second keeps its own mark
        assert_eq!(marks(draws_front(&draws_without(&all[..1], &[], &[gone(7, 0, 2)]), &[], &[gone(7, 1, 2)])), [(7, 1, 1, true)]);
    }

    use super::*;
    use crate::types::MAX_BINDLESS_TEXTURES;

    #[test]
    fn the_live_view_gathers_its_mean_over_pictures_and_holds_it_once_full() {
        let n = STILL_SAMPLES;
        // the host's first picture of a still camera starts over, whatever the mean held
        assert_eq!(accum_step(5, true, n), AccumStep { k: 0, hold: false });
        assert_eq!(live_jitter(accum_step(5, true, n)), [0.0, 0.0], "the first frame is the camera's own");
        // then one more frame each picture, each a sub-pixel elsewhere, until n
        let mut filled = 1;
        let mut seen = vec![[0.0f32, 0.0]];
        while filled < n {
            let s = accum_step(filled, false, n);
            assert_eq!(s, AccumStep { k: filled, hold: false });
            let j = live_jitter(s);
            assert!(j[0].abs() <= 0.5 && j[1].abs() <= 0.5);
            assert!(!seen.contains(&j), "frame {filled} repeats an offset");
            seen.push(j);
            filled = s.k + 1;
        }
        // full: held (a hover or selection redraw adds nothing), drawn on the camera's own
        let s = accum_step(filled, false, n);
        assert!(s.hold);
        assert_eq!(live_jitter(s), [0.0, 0.0]);
        assert!(accum_step(filled + 3, false, n).hold);
        assert!(accum_step(0, false, 1).hold == false && accum_step(1, false, 1).hold);
    }

    #[test]
    fn a_still_averages_frames_a_sub_pixel_apart_ending_on_its_own_camera() {
        assert_eq!(still_samples(8, false, false), 8);
        assert_eq!(still_samples(8, true, false), 1, "a frame shared with the window is never averaged here");
        assert_eq!(still_samples(8, false, true), 1, "a pick-only frame is ids and depth");
        assert_eq!(still_samples(0, false, false), 1);
        assert_eq!(still_samples(1000, false, false), MAX_STILL_SAMPLES);
        let n = STILL_SAMPLES;
        let js: Vec<[f32; 2]> = (0..n).map(|k| still_jitter(k, n)).collect();
        assert_eq!(js[n as usize - 1], [0.0, 0.0], "the last frame is the camera's own");
        assert!(js.iter().all(|j| j[0].abs() <= 0.5 && j[1].abs() <= 0.5));
        for a in 0..n as usize {
            for b in a + 1..n as usize {
                assert_ne!(js[a], js[b], "frames {a} and {b} share an offset");
            }
        }
        assert_eq!(still_jitter(0, 1), [0.0, 0.0]);
        // the offset moves a point by exactly that many pixels, in perspective and orthographic alike
        let persp = Mat4::perspective_rh_gl(0.8, 16.0 / 9.0, 0.1, 100.0);
        let ortho = Mat4::orthographic_rh_gl(-2.0, 2.0, -1.0, 1.0, 0.1, 100.0);
        for proj in [persp, ortho] {
            let p = Vec4::new(0.3, -0.2, -5.0, 1.0);
            let ndc = |m: Mat4| {
                let c = m * p;
                (c.x / c.w, c.y / c.w, c.z / c.w)
            };
            let (x0, y0, z0) = ndc(proj);
            let (x1, y1, z1) = ndc(jittered_proj(proj, [0.25, -0.5], 640, 360));
            assert!(((x1 - x0) * 640.0 / 2.0 - 0.25).abs() < 1e-4, "{x0} {x1}");
            assert!(((y1 - y0) * 360.0 / 2.0 + 0.5).abs() < 1e-4, "{y0} {y1}");
            assert!((z1 - z0).abs() < 1e-6, "depth unchanged");
            assert_eq!(jittered_proj(proj, [0.0, 0.0], 640, 360), proj);
        }
        // one frame comes back as it was
        let mut acc = vec![0.0; 4];
        accumulate(&mut acc, &[3.0, 0.5, 0.25, 1.0]);
        resolve(&mut acc, 1);
        for (a, b) in acc.iter().zip([3.0, 0.5, 0.25, 1.0]) {
            assert!((a - b).abs() < 1e-5, "{acc:?}");
        }
    }

    #[test]
    fn an_edge_against_a_light_far_past_white_keeps_its_mixed_pixels() {
        // a ball lit to 8 against a backdrop at 0.1: a pixel half on each is a mid grey, not white (a plain mean, 4.05)
        let (ball, back) = ([8.0f32, 8.0, 8.0, 1.0], [0.1f32, 0.1, 0.1, 1.0]);
        let mut acc = vec![0.0; 4];
        for k in 0..8 {
            accumulate(&mut acc, if k < 4 { &ball } else { &back });
        }
        resolve(&mut acc, 8);
        assert!(acc[0] > 0.5 && acc[0] < 1.5, "half and half: {acc:?}");
        assert!((acc[3] - 1.0).abs() < 1e-6);
        // a pixel an eighth on the ball stays darker than one seven eighths on it, and both between the two sides
        let part = |on: usize| {
            let mut a = vec![0.0; 4];
            for k in 0..8 {
                accumulate(&mut a, if k < on { &ball } else { &back });
            }
            resolve(&mut a, 8);
            a[0]
        };
        let v: Vec<f32> = (0..=8).map(part).collect();
        assert!((v[0] - 0.1).abs() < 1e-5 && (v[8] - 8.0).abs() < 1e-3, "{v:?}");
        assert!(v.windows(2).all(|w| w[1] > w[0]), "coverage orders the mean: {v:?}");
        assert!(v[1] < 0.25 && v[7] > 2.0, "an eighth is near the backdrop, seven eighths near the ball: {v:?}");
        // a colour keeps its hue
        let c = expand(compress([4.0, 2.0, 1.0]));
        assert!((c[0] - 4.0).abs() < 1e-4 && (c[1] - 2.0).abs() < 1e-4 && (c[2] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn view_mode_parses_names_and_aliases() {
        assert_eq!(ViewMode::parse("solid"), Some(ViewMode::Solid));
        assert_eq!(ViewMode::parse("  Solid "), Some(ViewMode::Solid));
        assert_eq!(ViewMode::parse("CLAY"), Some(ViewMode::Solid));
        assert_eq!(ViewMode::parse("wireframe"), Some(ViewMode::Wireframe));
        assert_eq!(ViewMode::parse("wire"), Some(ViewMode::Wireframe));
        assert_eq!(ViewMode::parse("material"), Some(ViewMode::Material));
        assert_eq!(ViewMode::parse("lookdev"), Some(ViewMode::Material));
        assert_eq!(ViewMode::parse("rendered"), Some(ViewMode::Rendered));
        assert_eq!(ViewMode::parse("Render"), Some(ViewMode::Rendered));
        assert_eq!(ViewMode::parse(""), None);
        assert_eq!(ViewMode::parse("storm"), None);
    }

    #[test]
    fn view_mode_ints_round_trip_and_unknown_is_rendered() {
        for m in [
            ViewMode::Solid,
            ViewMode::Wireframe,
            ViewMode::Material,
            ViewMode::Rendered,
        ] {
            assert_eq!(ViewMode::from_i32(m as i32), m);
        }
        assert_eq!(ViewMode::from_i32(-1), ViewMode::Rendered);
        assert_eq!(ViewMode::from_i32(42), ViewMode::Rendered);
        assert!(
            ViewMode::Solid.is_raster()
                && ViewMode::Material.is_raster()
                && ViewMode::Wireframe.is_raster()
        );
        assert!(!ViewMode::Rendered.is_raster());
        assert_eq!(ViewMode::Wireframe.raster_shading(), SHADE_WIRE);
        assert_eq!(ViewMode::Solid.raster_shading(), SHADE_SOLID);
        // Phase 2: material mode has its own shading (fsMaterial), no longer solid with material colours.
        assert_eq!(ViewMode::Material.raster_shading(), SHADE_MATERIAL);
    }

    #[test]
    fn accel_is_deferred_outside_rendered_and_never_without_rt() {
        assert_eq!(
            accel_policy(true, ViewMode::Rendered, false),
            AccelPolicy::Build
        );
        assert_eq!(
            accel_policy(true, ViewMode::Solid, false),
            AccelPolicy::Defer
        );
        assert_eq!(
            accel_policy(true, ViewMode::Wireframe, false),
            AccelPolicy::Defer
        );
        assert_eq!(
            accel_policy(true, ViewMode::Material, false),
            AccelPolicy::Defer
        );
        // A final render builds whatever the viewport shows.
        assert_eq!(
            accel_policy(true, ViewMode::Solid, true),
            AccelPolicy::Build
        );
        for m in [
            ViewMode::Solid,
            ViewMode::Wireframe,
            ViewMode::Material,
            ViewMode::Rendered,
        ] {
            assert_eq!(accel_policy(false, m, false), AccelPolicy::Unavailable);
            assert_eq!(accel_policy(false, m, true), AccelPolicy::Unavailable);
        }
    }

    #[test]
    fn pick_texels_unpack() {
        assert_eq!(unpack_pick([PICK_NONE, 0, 0, 0], 1.0), None);
        let hit = unpack_pick([42, 3, 1234, 0], 0.25).unwrap();
        assert_eq!(hit.object_id, 42);
        assert_eq!(hit.instance, 3);
        assert_eq!(hit.element, 1234);
        assert_eq!(hit.depth, 0.25);
        assert!(!hit.is_hair && !hit.is_shadow_catcher);
        // rt_set_mesh's tag bits: hair (bit 31), shadow catcher (bit 30)
        let hair = unpack_pick([0x8000_0007, 0, 5, 0], 0.5).unwrap();
        assert_eq!(hair.object_id, 7);
        assert!(hair.is_hair && !hair.is_shadow_catcher);
        let sc = unpack_pick([0x4000_0009, 1, 2, 0], 0.5).unwrap();
        assert_eq!(sc.object_id, 9);
        assert!(sc.is_shadow_catcher && !sc.is_hair);
    }

    #[test]
    fn fan_face_map_follows_hydra_triangulation() {
        // tri, quad, a degenerate 2-corner face, pentagon: 1 + 2 + 0 + 3 triangles
        assert_eq!(fan_face_map(&[3, 4, 2, 5]), vec![0, 1, 1, 3, 3, 3]);
        assert!(fan_face_map(&[]).is_empty());
        assert!(fan_face_map(&[0, 1, 2, -4]).is_empty());
        // an all-quad grid: triangle t is face t / 2, as Storm's elementId reports it
        let quads = fan_face_map(&[4; 100]);
        assert_eq!(quads.len(), 200);
        for (t, &f) in quads.iter().enumerate() {
            assert_eq!(f as usize, t / 2);
        }
    }

    #[test]
    fn face_of_triangle_uses_the_table() {
        let table = [0u32, 1, 1, 3, 3, 3];
        assert_eq!(face_of_triangle(Some(&table), 0), 0);
        assert_eq!(face_of_triangle(Some(&table), 2), 1);
        assert_eq!(face_of_triangle(Some(&table), 5), 3);
        assert_eq!(face_of_triangle(Some(&table), 6), PICK_NO_ELEMENT);
        // no table: the triangle stands (meshes not sent one, e.g. ribbons)
        assert_eq!(face_of_triangle(None, 17), 17);
    }

    #[test]
    fn pick_elements_become_hydra_faces() {
        let table_7 = vec![0u32, 0, 1, 1, 2, 2];
        let texels: [[u32; 4]; 6] = [
            [7, 0, 3, 0],            // mesh 7, triangle 3 -> face 1
            [PICK_NONE, 0, 0, 0],    // background untouched
            [0x8000_0009, 0, 12, 0], // hair: 6 x its segment stays
            [0x4000_0007, 2, 5, 0], // shadow-catcher-tagged mesh 7, instance 2, triangle 5 -> face 2
            [8, 0, 4, 0],           // mesh 8 has no table: triangle stands
            [7, 0, 99, 0],          // past the table: no element
        ];
        let mut ids: Vec<u32> = texels.iter().flatten().copied().collect();
        map_pick_elements(&mut ids, |oid| {
            if oid == 7 {
                Some(table_7.as_slice())
            } else {
                None
            }
        });
        assert_eq!(&ids[0..4], &[7, 0, 1, 3]);
        assert_eq!(&ids[4..8], &[PICK_NONE, 0, 0, 0]);
        assert_eq!(&ids[8..12], &[0x8000_0009, 0, 12, 0]);
        assert_eq!(&ids[12..16], &[0x4000_0007, 2, 2, 5]);
        assert_eq!(&ids[16..20], &[8, 0, 4, 4]);
        assert_eq!(&ids[20..24], &[7, 0, PICK_NO_ELEMENT, 99]);
        // and the decoded hit carries the face
        let hit = unpack_pick([ids[12], ids[13], ids[14], ids[15]], 0.3).unwrap();
        assert_eq!((hit.object_id, hit.instance, hit.element), (7, 2, 2));
    }

    #[test]
    fn pick_frame_reuses_only_the_same_picture() {
        let cam = RasterCam {
            width: 640,
            height: 360,
            view: Mat4::look_at_rh(Vec3::new(3.0, 2.0, 5.0), Vec3::ZERO, Vec3::Y),
            proj: Mat4::perspective_rh_gl(0.8, 640.0 / 360.0, 0.1, 100.0),
        };
        // the click on the view just drawn
        assert_eq!(
            pick_frame_plan(Some(&cam), true, Some((640, 360)), &cam),
            PickFrame::Reuse
        );
        // float noise in the host's matrices still reuses
        let mut noisy = cam;
        noisy.view.w_axis.x += 1e-7;
        assert_eq!(
            pick_frame_plan(Some(&cam), true, Some((640, 360)), &noisy),
            PickFrame::Reuse
        );
        // the frame was invalidated (resize, Rendered drew since): draw a pick frame
        assert_eq!(
            pick_frame_plan(Some(&cam), false, Some((640, 360)), &cam),
            PickFrame::Render
        );
        // another camera, same size
        let mut moved = cam;
        moved.view = Mat4::look_at_rh(Vec3::new(-3.0, 2.0, 5.0), Vec3::ZERO, Vec3::Y);
        assert_eq!(
            pick_frame_plan(Some(&cam), true, Some((640, 360)), &moved),
            PickFrame::Render
        );
        // nothing drawn yet (an engine program with no live view): draw one
        assert_eq!(pick_frame_plan(None, false, None, &cam), PickFrame::Render);
        // the exported live targets are another size: never resize the window's shared images for a pick
        let mut small = cam;
        small.width = 128;
        assert_eq!(
            pick_frame_plan(Some(&cam), true, Some((640, 360)), &small),
            PickFrame::Refuse
        );
        // private targets of another size: draw a pick frame of the asked size
        assert_eq!(
            pick_frame_plan(
                Some(&cam),
                true,
                pick_size_guard(Some((640, 360)), false),
                &small
            ),
            PickFrame::Render
        );
        assert_eq!(pick_size_guard(Some((640, 360)), true), Some((640, 360)));
        assert_eq!(pick_size_guard(Some((640, 360)), false), None);
        assert_eq!(pick_size_guard(None, true), None);
        // a hiding pick passes frame_valid = false: never the last frame, even the same picture
        assert_eq!(
            pick_frame_plan(Some(&cam), false, Some((640, 360)), &cam),
            PickFrame::Render
        );
        let mut empty = cam;
        empty.height = 0;
        assert_eq!(
            pick_frame_plan(None, false, None, &empty),
            PickFrame::Refuse
        );
    }

    #[test]
    fn picked_triangle_normals_follow_the_instance() {
        let tri = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let n = triangle_world_normal(tri, Mat4::IDENTITY).unwrap();
        assert!((n - Vec3::Z).length() < 1e-6);
        // rotated 90 degrees about X: +Z -> -Y
        let r =
            triangle_world_normal(tri, Mat4::from_rotation_x(std::f32::consts::FRAC_PI_2)).unwrap();
        assert!((r - Vec3::NEG_Y).length() < 1e-5, "{r:?}");
        // non-uniform scale keeps it unit length and perpendicular to the scaled triangle
        let s = triangle_world_normal(tri, Mat4::from_scale(Vec3::new(4.0, 1.0, 9.0))).unwrap();
        assert!((s.length() - 1.0).abs() < 1e-5);
        assert!((s - Vec3::Z).length() < 1e-5);
        // translation changes nothing
        let t =
            triangle_world_normal(tri, Mat4::from_translation(Vec3::new(5.0, -2.0, 1.0))).unwrap();
        assert!((t - Vec3::Z).length() < 1e-6);
        // degenerate
        assert!(triangle_world_normal(
            [[0.0; 3], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
            Mat4::IDENTITY
        )
        .is_none());
    }

    #[test]
    fn no_rt_rendered_draws_the_material_preview() {
        assert_eq!(raster_mode_for(ViewMode::Rendered), ViewMode::Material);
        assert_eq!(raster_mode_for(ViewMode::Solid), ViewMode::Solid);
        assert_eq!(raster_mode_for(ViewMode::Wireframe), ViewMode::Wireframe);
        assert_eq!(raster_mode_for(ViewMode::Material), ViewMode::Material);
        // and nothing on a GPU that cannot trace at all ever builds acceleration structures
        assert_eq!(
            accel_policy(false, ViewMode::Rendered, true),
            AccelPolicy::Unavailable
        );
    }

    #[test]
    fn pick_regions_must_fit() {
        assert!(region_inside(0, 0, 1, 1, 10, 10));
        assert!(region_inside(9, 9, 1, 1, 10, 10));
        assert!(region_inside(0, 0, 10, 10, 10, 10));
        assert!(!region_inside(10, 0, 1, 1, 10, 10));
        assert!(!region_inside(5, 5, 6, 1, 10, 10));
        assert!(!region_inside(0, 0, 0, 1, 10, 10));
        assert!(!region_inside(u32::MAX, 0, 2, 1, 10, 10)); // no overflow
    }

    #[test]
    fn uniforms_are_std140_sized() {
        // 3 x float4x4 + 14 x 16-byte vectors; raster.slang RasterUniforms must match, field for field.
        assert_eq!(std::mem::size_of::<RasterUniforms>(), 3 * 64 + 14 * 16);
        assert_eq!(std::mem::size_of::<RasterUniforms>() % 16, 0);
        // field offsets in raster.slang order
        let u = RasterUniforms::default();
        let base = &u as *const _ as usize;
        assert_eq!(&u.inv_view_proj as *const _ as usize - base, 128);
        assert_eq!(&u.eye_ortho as *const _ as usize - base, 192);
        assert_eq!(&u.counts as *const _ as usize - base, 272);
        assert_eq!(&u.look as *const _ as usize - base, 288);
        assert_eq!(&u.line as *const _ as usize - base, 304);
        assert_eq!(&u.clip as *const _ as usize - base, 320);
    }

    #[test]
    fn clip_planes_left_over_cut_nothing() {
        let one = clip_planes(&[1.0, 0.0, 0.0, -2.0]);
        assert_eq!(one[0], [1.0, 0.0, 0.0, -2.0]);
        assert!(one[1..].iter().all(|p| *p == NO_CLIP));
        assert_eq!(clip_planes(&[]), RasterOptions::default().clip);
        assert_eq!(clip_planes(&[0.5; 28]), [[0.5; 4]; MAX_CLIP_PLANES]); // a seventh is left out
    }

    #[test]
    fn decals_are_std430_sized() {
        // raster.slang GpuRasterDecal: 7 x 16 bytes, no padding.
        assert_eq!(std::mem::size_of::<GpuRasterDecal>(), 112);
    }

    #[test]
    fn host_flags_exclude_the_mask_bit() {
        assert_eq!(HOST_FLAGS & FLAG_HAS_MASK, 0);
        assert_eq!(RasterOptions::default().flags & !HOST_FLAGS, 0);
        assert_eq!(RasterOptions::default().flags & (FLAG_FLIPPED | FLAG_FLAT), 0, "off until asked for");
        assert_eq!(HOST_FLAGS & FLAG_FLAT, FLAG_FLAT, "the view's Flat reaches the shader");
        assert_eq!(RasterOptions::default().matcap, 0, "the studio light until a MatCap is chosen");
    }

    /// Every binding raster.slang's entry points reference (slangc -target spirv-asm, `Decorate .. Binding`):
    /// vsRaster 1 2 3 42 43, fsRaster 1 4 9 43, vsRibbon 1 43 81, fsMaterial 1 2 3 4 5 6 8 9 30 31 41 43 45 81 82 83,
    /// csPrefilterEnv 6 8 46, fsBackground 6 8 43 47, vsDecal 43 44, fsDecal 6 8 9 43 44 45 47 48 49, vsVolume 32 43,
    /// fsVolume 6 8 32 33 43 45 47, fsGtao 5 6 8 43 58 59 62, fsCavity 43 58 59, fsReflect 6 8 43 45 56 57 58; the shadow maps (raster_shadow.slang): fsMaterial also
    /// 60 61 62 63, vsShadow 1 2 3 5 63, vsShadowRibbon 1 5 63 81, fsShadow 4 9 31.
    const SHADER_BINDINGS: [u32; 32] = [
        1, 2, 3, 4, 5, 6, 8, 9, 30, 31, 32, 33, 41, 42, 43, 44, 45, 46, 47, 48, 49, 56, 57, 58, 59, 60, 61, 62, 63, 81, 82, 83,
    ];

    #[test]
    fn a_clear_things_mark_never_leaves_the_pick() {
        let src = include_str!("../shaders/raster.slang");
        assert!(src.contains("GLASS_BIT = 0x80000000u"), "the shader's mark is raster.rs GLASS_BIT");
        assert!(src.contains("FRONT_BIT = 0x40000000u"), "and its In front mark raster.rs FRONT_BIT");
        assert!(src.contains(&format!("FRONT_DEPTH = {FRONT_DEPTH};")), "the depth's share is raster.rs FRONT_DEPTH");
        let mut t = [42, 3 | GLASS_BIT | FRONT_BIT, 7, 9];
        take_off_glass(&mut t);
        assert_eq!(t, [42, 3, 7, 9]);
        let mut none = [PICK_NONE; 4];
        take_off_glass(&mut none);
        assert_eq!(none, [PICK_NONE; 4]);
    }

    #[test]
    fn cavity_reads_the_finished_picture_and_no_triangles_own_steps() {
        // a triangle thinner than a pixel carries its derivatives past its edges: dark dots on smooth clay
        let src = include_str!("../shaders/raster.slang").replace("\r\n", "\n");
        let body = |from: &str| {
            let at = src.find(from).expect(from);
            src[at..at + src[at..].find("\n}\n").expect("its end")].to_string()
        };
        assert!(!body("FsOut fsRaster(").contains("FLAG_CAVITY"), "Solid's own shader leaves it to the pass");
        let cavity = body("float4 fsCavity(");
        assert!(cavity.contains("cavityNeighbour(") && !cavity.contains("ddx") && !cavity.contains("ddy"));
    }

    #[test]
    fn every_noise_of_the_occlusion_pass_turns_with_the_frame() {
        // a noise the frames share stays in their mean (a woven shade, stripes along a thin rail)
        let src = include_str!("../shaders/raster.slang");
        let gtao = &src[src.find("float4 fsGtao(").expect("the occlusion pass")..];
        let noisy: Vec<&str> = gtao.lines().filter(|l| l.contains("ign(")).collect();
        assert_eq!(noisy.len(), 2, "{noisy:?}");
        for l in noisy {
            assert!(l.contains("gRU.line.y"), "the same in every frame: {l}");
        }
    }

    #[test]
    fn material_layout_covers_every_shader_binding_once() {
        let l = descriptor_layout(MAX_BINDLESS_TEXTURES);
        let mut seen: Vec<u32> = l.iter().map(|e| e.binding).collect();
        seen.sort_unstable();
        let mut dedup = seen.clone();
        dedup.dedup();
        assert_eq!(seen, dedup, "a binding listed twice");
        for b in SHADER_BINDINGS {
            assert!(
                seen.contains(&b),
                "binding {b} missing from the raster layout"
            );
        }
        // The ray-query acceleration structure (common.slang binding 0) is never part of raster: no RT needed.
        assert!(!seen.contains(&0));
        assert!(l
            .iter()
            .all(|e| e.ty != vk::DescriptorType::ACCELERATION_STRUCTURE_KHR));
    }

    #[test]
    fn material_layout_uses_the_path_tracers_binding_numbers() {
        // common.slang: the material code (svm / bsdf / lights) reads these at the path tracer's numbers.
        let l = descriptor_layout(MAX_BINDLESS_TEXTURES);
        let ty = |b: u32| l.iter().find(|e| e.binding == b).map(|e| e.ty);
        assert_eq!(ty(B_INSTANCES), Some(vk::DescriptorType::STORAGE_BUFFER));
        assert_eq!(ty(B_MATERIALS), Some(vk::DescriptorType::STORAGE_BUFFER));
        assert_eq!(ty(B_LIGHTS), Some(vk::DescriptorType::STORAGE_BUFFER));
        assert_eq!(
            ty(B_DOME_TEX),
            Some(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        );
        assert_eq!(ty(B_CAMERA), Some(vk::DescriptorType::UNIFORM_BUFFER));
        assert_eq!(
            ty(B_TEXTURES),
            Some(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        );
        assert_eq!(ty(B_SVM_NODES), Some(vk::DescriptorType::STORAGE_BUFFER));
        assert_eq!(ty(B_SVM_DATA), Some(vk::DescriptorType::STORAGE_BUFFER));
        assert_eq!(
            (B_INSTANCES, B_TEXTURES, B_SVM_NODES, B_SVM_DATA),
            (1, 9, 30, 31)
        );
        // the bindless array is as large as the path tracer's
        let tex = l.iter().find(|e| e.binding == B_TEXTURES).unwrap();
        assert_eq!(tex.count, MAX_BINDLESS_TEXTURES);
    }

    #[test]
    fn input_attachments_are_fragment_only_and_the_rest_reach_compute() {
        for e in descriptor_layout(MAX_BINDLESS_TEXTURES) {
            if e.ty == vk::DescriptorType::INPUT_ATTACHMENT
                || e.ty == vk::DescriptorType::SAMPLED_IMAGE
                || e.ty == vk::DescriptorType::SAMPLER
            {
                assert_eq!(
                    e.stages,
                    vk::ShaderStageFlags::FRAGMENT,
                    "binding {}",
                    e.binding
                );
            } else {
                assert!(e.stages.contains(
                    vk::ShaderStageFlags::VERTEX
                        | vk::ShaderStageFlags::FRAGMENT
                        | vk::ShaderStageFlags::COMPUTE
                ));
            }
        }
        let inputs: Vec<u32> = descriptor_layout(MAX_BINDLESS_TEXTURES)
            .iter()
            .filter(|e| e.ty == vk::DescriptorType::INPUT_ATTACHMENT)
            .map(|e| e.binding)
            .collect();
        assert_eq!(inputs, vec![B_IN_DEPTH, B_IN_PICK, B_IN_COLOR]);
        let sampled: Vec<u32> = descriptor_layout(MAX_BINDLESS_TEXTURES)
            .iter()
            .filter(|e| e.ty == vk::DescriptorType::SAMPLED_IMAGE)
            .map(|e| e.binding)
            .collect();
        assert_eq!(sampled, vec![B_SAMPLED_REFLECT, B_SAMPLED_COLOR, B_SAMPLED_DEPTH, B_SAMPLED_PICK, B_SHADOW_MAP]);
        let samplers: Vec<u32> = descriptor_layout(MAX_BINDLESS_TEXTURES)
            .iter()
            .filter(|e| e.ty == vk::DescriptorType::SAMPLER)
            .map(|e| e.binding)
            .collect();
        assert_eq!(samplers, vec![B_SHADOW_CMP]);
    }

    #[test]
    fn pool_holds_one_set_of_the_layout() {
        let l = descriptor_layout(MAX_BINDLESS_TEXTURES);
        let p = pool_sizes(&l);
        let count = |t: vk::DescriptorType| {
            p.iter()
                .find(|s| s.ty == t)
                .map_or(0, |s| s.descriptor_count)
        };
        assert_eq!(count(vk::DescriptorType::STORAGE_BUFFER), 18);
        assert_eq!(count(vk::DescriptorType::UNIFORM_BUFFER), 2);
        assert_eq!(
            count(vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
            MAX_BINDLESS_TEXTURES + 2
        );
        assert_eq!(count(vk::DescriptorType::STORAGE_IMAGE), 1);
        assert_eq!(count(vk::DescriptorType::INPUT_ATTACHMENT), 3);
        assert_eq!(count(vk::DescriptorType::SAMPLED_IMAGE), 5);
        assert_eq!(count(vk::DescriptorType::SAMPLER), 1);
        let total: u32 = p.iter().map(|s| s.descriptor_count).sum();
        let want: u32 = l.iter().map(|e| e.count).sum();
        assert_eq!(total, want);
    }

    #[test]
    fn material_mode_has_its_own_pipeline_and_the_prefilter() {
        let m = plan_passes(ViewMode::Material, 0, 0, 0, 0, false).unwrap();
        assert_eq!(m.surface, SurfacePipe::Material);
        assert!(m.needs_env && !m.reflect && !m.gtao);
        assert!(plan_passes(ViewMode::Material, FLAG_REFLECT, 0, 0, 0, false).unwrap().reflect);
        let m_ao = plan_passes(ViewMode::Material, FLAG_CAVITY, 0, 0, 0, false).unwrap();
        assert!(m_ao.gtao && !m_ao.cavity);
        let s = plan_passes(ViewMode::Solid, FLAG_XRAY | FLAG_CAVITY | FLAG_REFLECT, 0, 0, 0, true).unwrap();
        // solid stays on fsRaster, ignores X-ray (a wireframe flag), never prefilters, draws the dome or runs fsGtao
        assert_eq!(s.surface, SurfacePipe::Opaque);
        assert!(!s.needs_env && !s.background && !s.gtao && !s.reflect);
        // Cavity is its own pass there, and a Solid view without it runs none
        assert!(s.cavity && !plan_passes(ViewMode::Solid, 0, 0, 0, 0, true).unwrap().cavity);
        assert!(!plan_passes(ViewMode::Wireframe, FLAG_CAVITY, 0, 0, 0, false).unwrap().cavity);
        let w = plan_passes(ViewMode::Wireframe, 0, 0, 0, 0, false).unwrap();
        assert_eq!(w.surface, SurfacePipe::Opaque);
        let x = plan_passes(ViewMode::Wireframe, FLAG_XRAY, 0, 0, 0, false).unwrap();
        assert_eq!(x.surface, SurfacePipe::Xray);
        assert_eq!(plan_passes(ViewMode::Rendered, 0, 3, 3, 3, true), None);
        // SurfacePipe indexes the pipeline arrays
        assert_eq!(
            (
                SurfacePipe::Opaque as usize,
                SurfacePipe::Xray as usize,
                SurfacePipe::Material as usize
            ),
            (0, 1, 2)
        );
    }

    #[test]
    fn curve_decal_and_volume_passes_are_gated() {
        // ribbons whenever there are hair draws, in every raster mode
        for m in [ViewMode::Solid, ViewMode::Wireframe, ViewMode::Material] {
            assert!(plan_passes(m, 0, 2, 0, 0, false).unwrap().ribbons);
            assert!(!plan_passes(m, 0, 0, 0, 0, false).unwrap().ribbons);
        }
        // decals: Material and Solid (a label is part of the colour the work view shows), and only with decals
        assert!(
            plan_passes(ViewMode::Material, 0, 0, 2, 0, false)
                .unwrap()
                .decals
        );
        assert!(
            !plan_passes(ViewMode::Material, 0, 0, 0, 0, false)
                .unwrap()
                .decals
        );
        assert!(
            plan_passes(ViewMode::Solid, 0, 0, 2, 0, false)
                .unwrap()
                .decals
        );
        assert!(
            !plan_passes(ViewMode::Solid, FLAG_SINGLE_COLOR, 0, 2, 0, false)
                .unwrap()
                .decals
        );
        assert!(
            !plan_passes(ViewMode::Wireframe, 0, 0, 2, 0, false)
                .unwrap()
                .decals
        );
        // VDB proxies in every raster mode that has volumes
        for m in [ViewMode::Solid, ViewMode::Wireframe, ViewMode::Material] {
            assert!(plan_passes(m, 0, 0, 0, 1, false).unwrap().volumes);
            assert!(!plan_passes(m, 0, 0, 0, 0, false).unwrap().volumes);
        }
        // the dome behind: material mode, dome seen
        assert!(
            plan_passes(ViewMode::Material, 0, 0, 0, 0, true)
                .unwrap()
                .background
        );
        assert!(
            !plan_passes(ViewMode::Material, 0, 0, 0, 0, false)
                .unwrap()
                .background
        );
        assert!(
            !plan_passes(ViewMode::Wireframe, 0, 0, 0, 0, true)
                .unwrap()
                .background
        );
    }

    #[test]
    fn a_moving_view_thins_what_repeats_evenly_and_never_to_nothing() {
        let draw = |instance_count: u32, triangles: u32, kind| RasterDraw { object_id: 1, first_instance: 0, from: 0, instance_count, vertex_count: triangles * 3, segments: 0, material: 0, front: false, kind };
        let step = |all: &[RasterDraw]| all.iter().map(|d| instance_step(all, d)).collect::<Vec<_>>();
        // 100,000 leaves of 22 triangles: one of 6, about 370,000 triangles
        assert_eq!(step(&[draw(100_000, 22, DrawKind::Mesh), draw(1, 5_000_000, DrawKind::Mesh)]), [6, 1]);
        // a tree's trunk and leaves by the same step; few enough, or not many of them: all drawn
        assert_eq!(step(&[draw(4_000, 300, DrawKind::Mesh), draw(4_000, 100, DrawKind::Mesh)]), [4, 4]);
        assert_eq!(step(&[draw(10_000, 22, DrawKind::Mesh)]), [1]);
        assert_eq!(step(&[draw(900, 100_000, DrawKind::Mesh)]), [1]);
        // however heavy one is, a thousand stay
        assert_eq!(step(&[draw(20_000, 100_000, DrawKind::Mesh)]), [20]);
        assert_eq!(step(&[draw(100_000, 22, DrawKind::ShadowOnly)]), [1]);
    }

    #[test]
    fn strands_are_drawn_at_the_size_they_have_on_screen() {
        // the finish line's coat, 285,000 strands of 7 segments, 10 px long over 900 x 600 px: two million pieces before
        let coat = strand_lod(7, 285_000, 10.0, 540_000.0);
        assert_eq!(coat, StrandLod { per: 7, skip: 2, every: 1 });
        assert_eq!(coat.vertices(285_000 * 7, 1), 285_000 * 4 * 6);
        // far off, 3 px long over 100 x 60: one piece a strand, seven of eight left out, 16 deep still
        let far = strand_lod(7, 285_000, 3.0, 6_000.0);
        assert_eq!((far.skip, far.every), (7, 8));
        assert!(far.vertices(285_000 * 7, 1) < 220_000);
        // near: every segment, and lashes are never left out however small
        assert_eq!(strand_lod(7, 285_000, 60.0, 2.0e6), StrandLod { per: 7, skip: 1, every: 1 });
        assert_eq!(strand_lod(7, 200, 2.0, 400.0).every, 1);
        // strands that differ, or a size that can't be told: every segment
        for full in [strand_lod(0, 10, 1.0, 1.0), strand_lod(7, 10, f32::NAN, 1.0)] {
            assert_eq!((full, full.vertices(70, 3)), (StrandLod::default(), 70 * 3 * 6));
        }
    }

    #[test]
    fn a_box_is_as_large_as_the_camera_sees_it() {
        let proj = Mat4::perspective_rh_gl(std::f32::consts::FRAC_PI_2, 2.0, 0.1, 100.0);
        let b = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        let view = Mat4::from_translation(Vec3::new(0.0, 0.0, -11.0));
        let (px, area) = box_on_screen(&b, &Mat4::IDENTITY, &view, &proj, 2000, 1000).unwrap();
        assert!((px - 50.0).abs() < 1e-3, "1000 px over 20 units at 10 away");
        assert!((area - 100.0 * 100.0).abs() < 1.0);
        let twice = box_on_screen(&b, &Mat4::from_scale(Vec3::splat(2.0)), &view, &proj, 2000, 1000).unwrap();
        assert!(twice.0 > 2.0 * px, "larger, and nearer");
        assert!(box_on_screen(&b, &Mat4::IDENTITY, &Mat4::IDENTITY, &proj, 2000, 1000).is_none(), "the eye is in it");
    }

    #[test]
    fn ribbons_draw_two_triangles_a_piece() {
        assert_eq!(ribbon_vertex_count(1, 1), 6);
        assert_eq!(ribbon_vertex_count(10, 3), 180); // Bezier spans: three pieces each
        assert_eq!(ribbon_vertex_count(0, 1), 0);
    }

    #[test]
    fn depth_is_gl_window_depth_at_near_mid_and_far() {
        let (near, far) = (0.1f32, 100.0f32);
        let proj = Mat4::perspective_rh_gl(0.9, 1.5, near, far);
        let view = Mat4::look_at_rh(Vec3::new(1.0, 2.0, 5.0), Vec3::ZERO, Vec3::Y);
        let eye_fwd = |d: f32| {
            // a point d along the view's -Z
            view.inverse().transform_point3(Vec3::new(0.0, 0.0, -d))
        };
        assert!((luna_window_depth(view, proj, eye_fwd(near)) - 0.0).abs() < 1e-5);
        assert!((luna_window_depth(view, proj, eye_fwd(far)) - 1.0).abs() < 1e-4);
        for d in [0.5f32, 2.0, 7.3, 40.0] {
            let p = eye_fwd(d);
            let c = proj * view * p.extend(1.0);
            let gl = gl_window_depth_from_ndc(c.z / c.w);
            let luna = luna_window_depth(view, proj, p);
            assert!((gl - luna).abs() < 1e-6, "d {d}: GL {gl} vs Luna {luna}");
            assert!(luna > 0.0 && luna < 1.0);
            // edit_cage.cpp's viewDepth: ndc z = depth * 2 - 1 gives the GL NDC z back
            assert!((gl_ndc_from_window_depth(luna) - c.z / c.w).abs() < 1e-5);
        }
    }

    #[test]
    fn depth_remap_is_exactly_half_z_plus_half_w() {
        let r = gl_to_vk_depth_remap();
        for (z, w) in [
            (-1.0f32, 1.0f32),
            (1.0, 1.0),
            (0.0, 2.0),
            (-3.0, 3.0),
            (2.5, 4.0),
        ] {
            let c = r * Vec4::new(0.3, -0.7, z, w);
            assert_eq!((c.x, c.y, c.w), (0.3, -0.7, w));
            assert!((c.z - (0.5 * z + 0.5 * w)).abs() < 1e-6);
        }
        assert_eq!(gl_window_depth_from_ndc(-1.0), 0.0);
        assert_eq!(gl_window_depth_from_ndc(1.0), 1.0);
        assert_eq!(gl_ndc_from_window_depth(0.5), 0.0);
    }

    #[test]
    fn orthographic_depth_is_linear_and_matches_gl() {
        let proj = Mat4::orthographic_rh_gl(-2.0, 2.0, -1.0, 1.0, 0.5, 20.5);
        let view = Mat4::IDENTITY;
        for d in [0.5f32, 5.5, 10.5, 20.5] {
            let luna = luna_window_depth(view, proj, Vec3::new(0.0, 0.0, -d));
            assert!((luna - (d - 0.5) / 20.0).abs() < 1e-5, "d {d}: {luna}");
        }
    }

    #[test]
    fn pixel_rows_count_up_from_ndc_minus_one() {
        // row 0 is GL's bottom row (NDC y -1), as generateCameraRay and the host read every Luna target
        let (x0, y0) = pixel_to_ndc(0, 0, 4, 2);
        assert!((x0 - -0.75).abs() < 1e-6 && (y0 - -0.5).abs() < 1e-6);
        let (x1, y1) = pixel_to_ndc(3, 1, 4, 2);
        assert!((x1 - 0.75).abs() < 1e-6 && (y1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn decal_fade_terms_match_storm() {
        // view_post.cpp: 180 or more = no fade; band 15 degrees under the angle
        assert_eq!(decal_fade_terms(180.0), (-1.0, 0.0));
        assert_eq!(decal_fade_terms(400.0), (-1.0, 0.0));
        let (c, k) = decal_fade_terms(0.0);
        assert!((c - 1.0).abs() < 1e-6 && k == 0.0);
        let (c, k) = decal_fade_terms(60.0);
        let want_c = (60.0f64.to_radians()).cos();
        let want_k = 1.0 / ((45.0f64.to_radians()).cos() - want_c);
        assert!((c as f64 - want_c).abs() < 1e-6);
        assert!((k as f64 - want_k).abs() < 1e-3);
    }

    #[test]
    fn decals_carry_their_box_facing_and_targets() {
        // a 2 m box at (1, 0, 0) facing +X: world -> box = (scale 0.5, turn -Y onto Z, move)
        let box_to_world = Mat4::from_translation(Vec3::new(1.0, 0.0, 0.0))
            * Mat4::from_rotation_y(std::f32::consts::FRAC_PI_2)
            * Mat4::from_scale(Vec3::splat(2.0));
        let d = make_decal(
            box_to_world.inverse(),
            7,
            1.5,
            180.0,
            &[3, 0x8000_0005, 9, 11, 13],
            false,
        );
        assert_eq!(d.meta, [7, 4, 0, 0]);
        assert_eq!(d.targets, [3, 5, 9, 11]); // tags removed, at most 4
        assert_eq!(d.params[0], 1.0); // opacity clamped
        assert_eq!(d.params[1], 0.0); // no fade
                                      // facing: the box's +Z in world = +X
        assert!(
            (Vec3::new(d.facing_cos_a[0], d.facing_cos_a[1], d.facing_cos_a[2]) - Vec3::X).length()
                < 1e-5
        );
        // the rows take the box's centre to 0 and a face centre to 0.5
        let row = |r: [f32; 4], p: Vec3| r[0] * p.x + r[1] * p.y + r[2] * p.z + r[3];
        let to_b = |p: Vec3| {
            Vec3::new(
                row(d.to_box[0], p),
                row(d.to_box[1], p),
                row(d.to_box[2], p),
            )
        };
        assert!(to_b(Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5);
        assert!((to_b(Vec3::new(2.0, 0.0, 0.0)) - Vec3::new(0.0, 0.0, 0.5)).length() < 1e-5);
    }

    #[test]
    fn pt_decal_buffer_matches_the_shader_layout() {
        // decal_pt.slang GpuPtDecal: 7 x 16 bytes, std430 = repr(C), the fields at the shader's offsets
        assert_eq!(std::mem::size_of::<GpuRasterDecal>(), 112);
        assert_eq!(std::mem::align_of::<GpuRasterDecal>(), 4);
        let d = GpuRasterDecal::default();
        let base = &d as *const GpuRasterDecal as usize;
        assert_eq!(&d.to_box as *const _ as usize - base, 0);
        assert_eq!(&d.facing_cos_a as *const _ as usize - base, 48);
        assert_eq!(&d.params as *const _ as usize - base, 64);
        assert_eq!(&d.meta as *const _ as usize - base, 80);
        assert_eq!(&d.targets as *const _ as usize - base, 96);
        // none: one placeholder the shader would skip (TEX_NONE), never an empty buffer
        let none = pt_decal_upload(&[]);
        assert_eq!(none.len(), 1);
        assert_eq!(none[0].meta[0], crate::types::TEX_NONE);
        assert!(decal_footprint(&none[0], Vec3::ZERO, Vec3::Z, 0, false).is_none());
        // some: the decals in order, byte for byte
        let a = make_decal(Mat4::IDENTITY, 1, 1.0, 180.0, &[], false);
        let b = make_decal(Mat4::IDENTITY, 2, 0.5, 60.0, &[4], true);
        let up = pt_decal_upload(&[a, b]);
        assert_eq!(up, vec![a, b]);
        assert_eq!(bytemuck::cast_slice::<GpuRasterDecal, u8>(&up).len(), 224);
        assert_eq!(b.params[2], 1.0); // multiply
        assert_eq!(a.params[2], 0.0); // mix
    }

    #[test]
    fn pt_decals_land_in_the_box_on_their_targets_only() {
        // a 1 m box at the origin projecting down -Z onto the ground (facing +Z), only on objects 3 and 7
        let d = make_decal(Mat4::IDENTITY, 5, 1.0, 180.0, &[3, 0x4000_0007], false);
        let up = Vec3::Z;
        // inside, on a target (tag bits ignored on the hit too): the picture's (u, v) is the box's (x, y) + 0.5
        let (uv, fade) = decal_footprint(&d, Vec3::new(0.25, -0.25, 0.0), up, 3, false).unwrap();
        assert!((uv[0] - 0.75).abs() < 1e-6 && (uv[1] - 0.25).abs() < 1e-6);
        assert_eq!(fade, 1.0);
        assert!(decal_footprint(&d, Vec3::ZERO, up, 0x4000_0007, false).is_some());
        // not a target, outside the box, a hair / curve hit (the decal's own cage): untouched
        assert!(decal_footprint(&d, Vec3::ZERO, up, 4, false).is_none());
        assert!(decal_footprint(&d, Vec3::new(0.0, 0.0, 0.6), up, 3, false).is_none());
        assert!(decal_footprint(&d, Vec3::new(0.51, 0.0, 0.0), up, 3, false).is_none());
        assert!(decal_footprint(&d, Vec3::ZERO, up, 3, true).is_none());
        // no targets: every surface
        let all = make_decal(Mat4::IDENTITY, 5, 1.0, 180.0, &[], false);
        assert!(decal_footprint(&all, Vec3::ZERO, up, 12345, false).is_some());
    }

    #[test]
    fn pt_decal_angle_fade_follows_the_smooth_normal() {
        // 60 degree fade (band 45..60): full cover facing it, none past 60, linear in cos inside the band
        let d = make_decal(Mat4::IDENTITY, 5, 1.0, 60.0, &[], false);
        let at = |deg: f32| {
            let r = deg.to_radians();
            decal_footprint(&d, Vec3::ZERO, Vec3::new(r.sin(), 0.0, r.cos()), 0, false).map(|f| f.1)
        };
        assert_eq!(at(0.0), Some(1.0));
        assert_eq!(at(44.0), Some(1.0));
        assert!(at(61.0).is_none());
        let mid = at(52.5).unwrap();
        assert!(mid > 0.0 && mid < 1.0);
        // a surface facing away (the decal projecting through a wall's back face) takes nothing
        assert!(decal_footprint(&d, Vec3::ZERO, -Vec3::Z, 0, false).is_none());
    }

    #[test]
    fn pt_decal_blends_as_cycles_mixes() {
        let base = Vec3::new(0.5, 0.25, 1.0);
        let red = Vec4::new(1.0, 0.0, 0.0, 1.0);
        let mix = make_decal(Mat4::IDENTITY, 5, 0.5, 180.0, &[], false);
        let mul = make_decal(Mat4::IDENTITY, 5, 0.5, 180.0, &[], true);
        // mix: lerp(base, picture, alpha x opacity x fade)
        let m = decal_over(&mix, base, red, 1.0);
        assert!((m - Vec3::new(0.75, 0.125, 0.5)).length() < 1e-6);
        // multiply: base x lerp(1, picture, cover); a white picture leaves the surface as it was
        let k = decal_over(&mul, base, red, 1.0);
        assert!((k - Vec3::new(0.5, 0.125, 0.5)).length() < 1e-6);
        assert_eq!(decal_over(&mul, base, Vec4::ONE, 1.0), base);
        // a transparent texel or no fade: untouched
        let clear = Vec4::new(1.0, 0.0, 0.0, 0.0);
        assert_eq!(decal_over(&mix, base, clear, 1.0), base);
        assert_eq!(decal_over(&mix, base, red, 0.0), base);
    }

    #[test]
    fn env_key_changes_with_the_dome() {
        let a = env_key(1, [1.0, 1.0, 1.0], 1.0, 0.0);
        assert_eq!(a, env_key(1, [1.0, 1.0, 1.0], 1.0, 0.0));
        assert_ne!(a, env_key(2, [1.0, 1.0, 1.0], 1.0, 0.0));
        assert_ne!(a, env_key(1, [1.0, 0.9, 1.0], 1.0, 0.0));
        assert_ne!(a, env_key(1, [1.0, 1.0, 1.0], 2.0, 0.0));
        assert_ne!(a, env_key(1, [1.0, 1.0, 1.0], 1.0, 0.5));
    }

    #[test]
    fn env_atlas_bands_match_the_shader() {
        // raster.slang ENV_W / ENV_H / ENV_LEVELS, csPrefilterEnv's numthreads(8, 8)
        assert_eq!((ENV_W, ENV_H, ENV_LEVELS), (128, 64, 7));
        assert_eq!(ENV_MEAN_BAND, ENV_LEVELS - 1, "made first, by a dispatch of its own rows");
        let src = include_str!("../shaders/raster.slang");
        for line in ["ENV_LEVELS = 7u;", "ENV_MEAN_BAND = 6u;"] {
            assert!(src.contains(line), "{line}");
        }
        assert_eq!(ENV_W % 8, 0);
        assert_eq!((ENV_H * ENV_LEVELS) % 8, 0);
    }
}
