use bytemuck::{Pod, Zeroable};

pub const TEX_NONE: u32 = 0xFFFF_FFFF;
/// The bindless table's size when no device is known (tests, layouts built before a device): the old fixed size.
/// A live device's table is `VkContext::max_bindless_textures` (bindless_texture_capacity of its own limits).
pub const MAX_BINDLESS_TEXTURES: u32 = 1024;
/// Upper end of a device's bindless table. Not a scene limit: every slot is one descriptor in a pool allocated up
/// front (NVIDIA's descriptor heap is shared by the whole process, Qt and Hydra included), and 65,536 textures is
/// ~650 full UDIM sets of 100 tiles. Raise it here when a scene needs more; the device limit still bounds it.
pub const BINDLESS_TEXTURES_CEIL: u32 = 65_536;
/// Combined image samplers the descriptor sets hold besides the bindless array (renderer: dome; raster: dome,
/// prefiltered env), kept out of the device's sampler budget.
pub const BINDLESS_RESERVED_SAMPLERS: u32 = 8;

/// Slots of the bindless texture array on a device whose per-stage and per-set sampler / sampled-image limits are
/// `limits` (any 0 = not reported, ignored): the smallest limit minus the other samplers, at most
/// BINDLESS_TEXTURES_CEIL, at least 1.
pub fn bindless_texture_capacity(limits: &[u32]) -> u32 {
    let dev = limits.iter().copied().filter(|&l| l > 0).min().unwrap_or(MAX_BINDLESS_TEXTURES);
    dev.saturating_sub(BINDLESS_RESERVED_SAMPLERS).clamp(1, BINDLESS_TEXTURES_CEIL)
}
pub const HASH_TABLE_SIZE: usize = 262_144; // 2^18 cells = 8 MB

pub const LIGHT_RECT: u32 = 0;
pub const LIGHT_DISK: u32 = 1;
pub const LIGHT_SPHERE: u32 = 2;
pub const LIGHT_SPOT: u32 = 3;
pub const LIGHT_DISTANT: u32 = 4;
pub const LIGHT_TRIANGLE: u32 = 5;
pub const LIGHT_EMISSIVE_MESH: u32 = 6;

/// Ray-visibility bits of a TLAS instance's 8-bit `instanceMask` (`rt_set_mesh` flag `RT_MESH_RAYMASK8`,
/// bits 16..23). A ray traces with the mask of its kind: camera rays `RAY_CAMERA`, shadow / light-visibility rays
/// `RAY_SHADOW`, a bounce after a diffuse / glossy / transmission lobe `RAY_DIFFUSE` / `RAY_GLOSSY` /
/// `RAY_TRANSMISSION`, volume scatter rays `RAY_VOLUME`. `RAY_HOLDOUT` is a marker only (no ray traces with it): a
/// holdout keeps `RAY_CAMERA` so primary rays hit it and punch a transparent hole (the instance's object id also
/// carries `OBJECT_TAG_HOLDOUT`, which shaders read; the mask bit itself is not readable in a ray query).
pub const RAY_CAMERA: u8 = 0x01;
pub const RAY_SHADOW: u8 = 0x02;
pub const RAY_DIFFUSE: u8 = 0x04;
pub const RAY_GLOSSY: u8 = 0x08;
pub const RAY_TRANSMISSION: u8 = 0x10;
pub const RAY_VOLUME: u8 = 0x20;
pub const RAY_HOLDOUT: u8 = 0x40;
/// Every ray kind (the default of a mesh with no `rostrumRayVisibility`).
pub const RAY_ALL: u8 = 0x3F;

/// Tag bits on `GpuInstance.object_id` (the low 29 bits are the object id, `OBJECT_ID_MASK`).
pub const OBJECT_TAG_HAIR: u32 = 0x8000_0000;
pub const OBJECT_TAG_SHADOW_CATCHER: u32 = 0x4000_0000;
/// A holdout (`rostrumMatte == 1`): a camera ray that hits it ends with colour 0 and alpha 0; every other ray sees an
/// ordinary surface (it still casts shadows and blocks / bounces light).
pub const OBJECT_TAG_HOLDOUT: u32 = 0x2000_0000;
pub const OBJECT_ID_MASK: u32 = 0x1FFF_FFFF;

/// One mesh vertex on the GPU: 32 bytes (two 16-byte rows), shared by every triangle that uses it (indexed meshes).
///
/// | offset | field              | meaning                                                                         |
/// |--------|--------------------|---------------------------------------------------------------------------------|
/// | 0      | `pos`              | object-space position, f32 x3                                                   |
/// | 12     | `normal_oct`       | unit shading normal, octahedral snorm16 x2 (x = low 16 bits, y = high 16 bits)  |
/// | 16     | `uv0`              | primary UV (`st`), f32 x2 (full precision for UDIM tiles)                       |
/// | 24     | `tangent_oct_sign` | unit tangent, octahedral snorm16 x2; bit 0 = handedness (1: bitangent sign -1)  |
/// | 28     | `color_rgba8`      | vertex `displayColor`: R low byte .. A high byte; RGB sRGB-encoded, A linear;   |
/// |        |                    | `0xFFFF_FFFF` (white, opaque) when unauthored                                   |
///
/// `uv0` sits before the tangent so every field is naturally aligned in std430 and scalar layouts alike (a float2 at
/// offset 20 would be padded to 24 under std430). The secondary UV set (`st1`) lives in its own buffer (`gUv1`), only
/// for meshes that author one.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct GpuVertex {
    pub pos: [f32; 3],
    pub normal_oct: u32,
    pub uv0: [f32; 2],
    pub tangent_oct_sign: u32,
    pub color_rgba8: u32,
}

const _: () = assert!(std::mem::size_of::<GpuVertex>() == 32);

/// White, opaque: the vertex colour of a mesh with no per-vertex `displayColor`.
pub const VERTEX_COLOR_NONE: u32 = 0xFFFF_FFFF;

impl Default for GpuVertex {
    fn default() -> Self {
        Self::new([0.0; 3], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0], VERTEX_COLOR_NONE)
    }
}

impl GpuVertex {
    /// A vertex from unpacked parts: `tangent[3]` is the bitangent sign (< 0 = mirrored UVs).
    pub fn new(pos: [f32; 3], normal: [f32; 3], tangent: [f32; 4], uv0: [f32; 2], color_rgba8: u32) -> Self {
        Self {
            pos,
            normal_oct: oct_encode_snorm16(normal),
            uv0,
            tangent_oct_sign: tangent_encode(tangent),
            color_rgba8,
        }
    }

    /// A vertex at `pos` facing +Y with no UVs (placeholder geometry, e.g. the empty scene's hidden triangle).
    pub fn at(pos: [f32; 3]) -> Self {
        Self { pos, ..Self::default() }
    }

    pub fn normal(&self) -> [f32; 3] {
        oct_decode_snorm16(self.normal_oct)
    }

    /// xyz = unit tangent, w = bitangent sign (+1 / -1).
    pub fn tangent(&self) -> [f32; 4] {
        tangent_decode(self.tangent_oct_sign)
    }

    pub fn u(&self) -> f32 {
        self.uv0[0]
    }

    pub fn v(&self) -> f32 {
        self.uv0[1]
    }
}

fn sign_not_zero(x: f32) -> f32 {
    if x >= 0.0 { 1.0 } else { -1.0 }
}

fn snorm16(x: f32) -> u32 {
    ((x.clamp(-1.0, 1.0) * 32767.0).round() as i32 as i16) as u16 as u32
}

fn unsnorm16(bits: u32) -> f32 {
    ((bits & 0xFFFF) as u16 as i16 as f32 / 32767.0).max(-1.0)
}

/// Unit vector -> octahedral snorm16 x2 (x low 16 bits, y high 16 bits). A zero / non-finite vector encodes +Z.
pub fn oct_encode_snorm16(n: [f32; 3]) -> u32 {
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    if !(l1 > 1e-20) || !l1.is_finite() {
        return snorm16(0.0) | (snorm16(0.0) << 16);
    }
    let (mut x, mut y, z) = (n[0] / l1, n[1] / l1, n[2] / l1);
    if z < 0.0 {
        let (ox, oy) = (x, y);
        x = (1.0 - oy.abs()) * sign_not_zero(ox);
        y = (1.0 - ox.abs()) * sign_not_zero(oy);
    }
    snorm16(x) | (snorm16(y) << 16)
}

/// Octahedral snorm16 x2 -> unit vector (the exact inverse of `oct_encode_snorm16` up to quantisation; matches
/// `octDecodeSnorm16` in common.slang / raster.slang).
pub fn oct_decode_snorm16(bits: u32) -> [f32; 3] {
    let mut x = unsnorm16(bits);
    let mut y = unsnorm16(bits >> 16);
    let z = 1.0 - x.abs() - y.abs();
    let t = (-z).max(0.0);
    x += if x >= 0.0 { -t } else { t };
    y += if y >= 0.0 { -t } else { t };
    let l = (x * x + y * y + z * z).sqrt().max(1e-20);
    [x / l, y / l, z / l]
}

/// Tangent xyz (octahedral, 15-bit x) + handedness in bit 0: set when `tangent[3] < 0`.
pub fn tangent_encode(t: [f32; 4]) -> u32 {
    let oct = oct_encode_snorm16([t[0], t[1], t[2]]);
    (oct & !1u32) | if t[3] < 0.0 { 1 } else { 0 }
}

pub fn tangent_decode(bits: u32) -> [f32; 4] {
    let n = oct_decode_snorm16(bits & !1u32);
    [n[0], n[1], n[2], if (bits & 1) != 0 { -1.0 } else { 1.0 }]
}

/// Linear RGBA (0..1, clamped) -> `color_rgba8`: RGB sRGB-encoded, A linear.
pub fn pack_vertex_color(rgba: [f32; 4]) -> u32 {
    let enc = |c: f32| {
        let c = c.clamp(0.0, 1.0);
        let s = if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
        (s * 255.0 + 0.5) as u32 & 0xFF
    };
    let a = ((rgba[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u32) & 0xFF;
    enc(rgba[0]) | (enc(rgba[1]) << 8) | (enc(rgba[2]) << 16) | (a << 24)
}

/// `color_rgba8` -> linear RGBA (matches `unpackVertexColor` in the shaders).
pub fn unpack_vertex_color(c: u32) -> [f32; 4] {
    let dec = |b: u32| {
        let s = (b & 0xFF) as f32 / 255.0;
        if s <= 0.040_45 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
    };
    [dec(c), dec(c >> 8), dec(c >> 16), ((c >> 24) & 0xFF) as f32 / 255.0]
}

/// Authored `rostrumRayVisibility` (Blender's Object > Visibility > Ray visibility, `core/src/cycles_lights.cpp`:
/// 1 camera, 2 diffuse, 4 glossy, 8 transmission, 16 shadow, 32 volume) -> the instance mask bits above. Hydra's
/// mesh.cpp does the same mapping (`RtRayMaskFromAuthored`); this copy is for Rust callers and tests.
pub fn ray_mask_from_authored(rays: i32, holdout: bool) -> u8 {
    let mut m = 0u8;
    if rays & 1 != 0 { m |= RAY_CAMERA; }
    if rays & 2 != 0 { m |= RAY_DIFFUSE; }
    if rays & 4 != 0 { m |= RAY_GLOSSY; }
    if rays & 8 != 0 { m |= RAY_TRANSMISSION; }
    if rays & 16 != 0 { m |= RAY_SHADOW; }
    if rays & 32 != 0 { m |= RAY_VOLUME; }
    if holdout {
        // a holdout must be hit by camera rays to cut its hole
        m |= RAY_HOLDOUT | RAY_CAMERA;
    }
    m
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuInstance {
    pub vertex_offset: u32,
    pub index_offset: u32,
    pub material_index: u32,
    pub object_id: u32,
    pub model_row0: [f32; 4],
    pub model_row1: [f32; 4],
    pub model_row2: [f32; 4],
    pub prev_model_row0: [f32; 4],
    pub prev_model_row1: [f32; 4],
    pub prev_model_row2: [f32; 4],
    pub normal_row0: [f32; 4],
    pub normal_row1: [f32; 4],
    pub normal_row2: [f32; 4],
    pub display_color: [f32; 4],
    /// Luna v3 M3 light & shadow linking: [0], [1] = lightMask (low, high 32 bits), [2], [3] = shadowLightMask
    /// (low, high). Hydra's RtMeshData::lightMask / shadowLightMask (`rt_set_mesh_links`); `LINK_ALL` when unlinked.
    pub link_masks: [u32; 4],
}

/// GpuInstance.link_masks of an instance with no light / shadow linking: every bit (lit by and blocking every light).
pub const LINK_ALL: [u32; 4] = [u32::MAX; 4];

/// Splits a 64-bit link mask into the (low, high) 32-bit words the shaders read.
pub fn split_mask64(m: u64) -> [u32; 2] {
    [m as u32, (m >> 32) as u32]
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuMaterial {
    pub base_color_alpha: [f32; 4],
    pub rough_metal_ior_spec: [f32; 4],
    pub emission_strength: [f32; 4],
    pub coat_params: [f32; 4],
    pub coat_tint_subsurf: [f32; 4],
    pub sheen_params: [f32; 4],
    pub sheen_tint_aniso: [f32; 4],
    pub subsurf_color_radius: [f32; 4],
    pub tex_ids0: [u32; 4],
    pub tex_ids1: [u32; 4],
    pub proc_color_b: [f32; 4], // xyz = colorB, w = procScale
    pub proc_color_c: [f32; 4], // xyz = colorC/mortar, w = distortion/mortarSize
    pub proc_params: [f32; 4],  // x = dir (0=x,1=y,2=z,3=diag), y = flags (1=constant), z = bumpKind (1=wave,2=noise), w = bumpScale
    pub proc_bump2: [f32; 4],   // x = bumpStrength, y = bumpDistortion, z = bumpPhase, w = mixAmt
    pub svm_span: [u32; 4],     // x = svmStart, y = svmCount, z = bumpStart, w = bumpCount
    pub sss_aniso_hair: [f32; 4], // x = sssScale (m), y = anisoRotation (turns), z = hairRadialRoughness, w = hairCuticleShiftRad
    /// Luna v3 M3: rgb = specular tint (linear Rec.709, 1 = none; dielectric Fresnel tint / conductor F82 edge tint),
    /// w = subsurface anisotropy g ([-0.9, 0.9]; 0 = Cycles' / OpenPBR's default).
    pub spec_tint_sss_g: [f32; 4],
    /// rgb = Beer-Lambert sigma_a inside a solid dielectric (1 / scene unit; 0 = off), w = the height-texture bump's
    /// Cycles Bump distance (scene units; Wave 13, 0 = Cycles' default 0.1).
    pub sigma_a: [f32; 4],
    /// x = coat normal strength, y = coat bump distance (scene units), z = 1 inverted, w = diffuse roughness (Wave 12:
    /// Cycles `diffuse_roughness` / OpenPBR `base_diffuse_roughness`, [0, 1]; 0 = Lambert, > 0 = EON Oren-Nayar).
    pub coat_bump: [f32; 4],
    /// x = specular tint texture, y = coat normal / height texture, z = flags (`MAT2_*`), w = fused bump height
    /// register + 1 (0 = none).
    pub tex_ids2: [u32; 4],
    /// UDIM tile tables of the slots (svm data float4 offset + 1, 0 = a plain texture; udim.rs's layout): x = opacity,
    /// y = specular tint, z = coat normal / height, w = base colour. The slot keeps the first tile for readers without them.
    pub udim_tables: [u32; 4],
    /// OpenPBR 1.1: x = coat_darkening [0, 1] (1 = full: the default, every Cycles material), y =
    /// coat_roughness_anisotropy [0, 1]; z = translucency [0, 1] (Blender's Translucent BSDF: the share of the diffuse
    /// lobe that goes through to the far side, bsdf.slang evalTranslucentV), w = its colour packed in the float's bits
    /// (`pack_translucent_color`).
    pub coat_extra: [f32; 4],
    /// rgb = scattering coefficient inside a solid dielectric (1 / scene unit; OpenPBR transmission_scatter /
    /// transmission_depth, 0 = clear), w = its Henyey-Greenstein g ([-0.95, 0.95]).
    pub sigma_s: [f32; 4],
}

/// GpuMaterial.tex_ids2[2] flags.
pub const MAT2_FULL_INDIRECT_DETAIL: u32 = 1;
pub const MAT2_COAT_NORMAL_MAP: u32 = 1 << 1;
pub const MAT2_COAT_BUMP_HEIGHT: u32 = 2 << 1;
pub const MAT2_COAT_KIND_MASK: u32 = 3 << 1;
/// Set by the engine (renderer.rs upload_materials): every node of the bump program has an exact derivative rule
/// (svm.slang svmRunBumpDual), so the bump normal takes one dual-number pass instead of three graph runs.
pub const MAT2_BUMP_ANALYTIC: u32 = 1 << 3;
/// Set when base colour is explicitly driven by a texture, procedural pattern, SVM slot 0 wire, or hair
/// melanin / absorption parametrization (bsdf.slang skips automatic strand/point colour override).
pub const MAT2_BASE_COLOR_WIRED: u32 = 1 << 4;

/// Generic custom primvar domains for `rt_set_mesh_primvars` / `sampleMeshAttribute`.
pub const PRIMVAR_CONSTANT: u32 = 0;
pub const PRIMVAR_VERTEX: u32 = 1;
pub const PRIMVAR_TRIANGLE: u32 = 2;
/// along each strand: a value at every segment's start and one at the strand's end, `components` floats each
pub const PRIMVAR_CURVE_VERTEX: u32 = 3;
/// one value a strand, `components` floats each
pub const PRIMVAR_CURVE_UNIFORM: u32 = 4;

/// FFI descriptor of one custom primvar uploaded via `rt_set_mesh_primvars`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct RtMeshPrimvarDesc {
    pub hash_lo: u32,
    pub hash_hi: u32,
    pub domain: u32,
    pub components: u32,
    pub data_offset: u32,
    pub data_count: u32,
}

/// Per-frame GPU / host timings reported by `rt_get_frame_timings` (milliseconds).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RtFrameTimings {
    pub shader_ms: f64,
    pub bvh_ms: f64,
    pub trace_ms: f64,
    pub denoise_ms: f64,
}

/// Shared CPU mirror of the shader caustic-glass predicate (`common.slang` `shadowCandidateTransmitParts`,
/// `shadowRayPassesInstanceGlass`, `caustics_vcm.slang` `cvIsCausticGlassInst`, `wavefront.slang`
/// `wfIsMneeCausticGlass`): only fully opaque, solid, smooth, high-transmission dielectrics hand off to MNEE / SMS.
pub fn is_smooth_caustic_glass(
    transmission: f32,
    roughness: f32,
    alpha: f32,
    has_opacity_tex: bool,
    thin_walled: bool,
    metallic: f32,
    caustics_on: bool,
) -> bool {
    caustics_on
        && !thin_walled
        && !has_opacity_tex
        && alpha >= 0.999
        && transmission.clamp(0.0, 1.0) >= 0.95
        && roughness < 0.08
        && metallic <= 0.5
}

/// FNV-1a 64-bit hash of a primvar name, split into `(lo, hi)` 32-bit words (matches material.cpp & svm.slang).
pub fn fnv1a_64_pair(name: &str) -> (u32, u32) {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in name.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    (h as u32, (h >> 32) as u32)
}

/// M3 scene-driven BSDF specialization: whether a material needs more than the core BSDF (bsdf.slang
/// RT_BSDF_CORE: EON diffuse, isotropic GGX, metallic, clearcoat, opacity, normal / bump maps). The thresholds are
/// the shader's own (BSDF_TRANSMISSION, BSDF_THIN_FILM, BSDF_SHEEN, anisotropy > 1e-3).
pub fn material_needs_ext_bsdf(m: &GpuMaterial) -> bool {
    let transmission = m.coat_params[3] > 1e-4;
    let thin_film = m.subsurf_color_radius[3] > 1.0;
    let sheen = m.sheen_params[0] > 1e-4;
    // the coat's OpenPBR roughness anisotropy (bsdf.slang's anisotropic coat lives in the extended BSDF too)
    let aniso = m.sheen_tint_aniso[3] > 1e-3 || (m.tex_ids1[2] >> 4) & 3 != 0 || m.coat_extra[1] > 1e-3;
    let hair = m.tex_ids1[2] & 8 != 0;
    let translucent = m.coat_extra[2] > 1e-4; // bsdf.slang BSDF_TRANSLUCENT: the core BSDF has no far-side lobe
    let dispersion = (m.tex_ids1[3] >> 8) & 0xFF != 0;
    let proc_albedo = m.tex_ids1[3] & 0xFF != 0;
    let proc_bump = m.proc_params[2] > 0.5 && m.proc_bump2[0] > 1e-4;
    transmission || thin_film || sheen || aniso || hair || dispersion || proc_albedo || proc_bump || translucent
}

/// GpuMaterial.coat_extra[3]: a translucent colour (linear, 0..1 each) packed in one float's bits, 8 bits a channel
/// under a 0x3F high byte so the float is always a normal number (hydra renderPass.cpp writes it the same way;
/// bsdf.slang unpackTranslucentColor reads it).
pub fn pack_translucent_color(c: [f32; 3]) -> f32 {
    let q = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u32;
    f32::from_bits(0x3F00_0000 | (q(c[0]) << 16) | (q(c[1]) << 8) | q(c[2]))
}

/// The colour `pack_translucent_color` packed (bsdf.slang unpackTranslucentColor).
pub fn unpack_translucent_color(f: f32) -> [f32; 3] {
    let b = f.to_bits();
    [((b >> 16) & 0xFF) as f32 / 255.0, ((b >> 8) & 0xFF) as f32 / 255.0, (b & 0xFF) as f32 / 255.0]
}

/// Whether an SVM program can switch on a non-core lobe at run time: SET_BSDF writes of transmission (11), sheen
/// (12..14) or anisotropy (19), or a MIX_CLOSURE with a Glass BSDF (subOp 1).
pub fn svm_needs_ext_bsdf(nodes: &[SvmNode]) -> bool {
    const SVM_OP_SET_BSDF: u32 = 25;
    const SVM_OP_MIX_CLOSURE: u32 = 26;
    nodes.iter().any(|n| {
        let sub = n.op[1] >> 16;
        (n.op[0] == SVM_OP_SET_BSDF && matches!(sub, 11..=14 | 19)) || (n.op[0] == SVM_OP_MIX_CLOSURE && sub == 1)
    })
}

/// Whether light goes through a material: its own transmission, or a graph of its own that sets it (SET_BSDF 11, a
/// MIX_CLOSURE with a Glass BSDF). Hair scatters: it is never clear. `nodes`: the scene's (Renderer.svm_nodes).
pub fn material_is_clear(m: &GpuMaterial, nodes: &[SvmNode]) -> bool {
    const SVM_OP_SET_BSDF: u32 = 25;
    const SVM_OP_MIX_CLOSURE: u32 = 26;
    let hair = m.tex_ids1[2] & 8 != 0;
    let (from, count) = (m.svm_span[0] as usize, m.svm_span[1] as usize);
    let graph = nodes.get(from..from.saturating_add(count).min(nodes.len())).unwrap_or(&[]);
    !hair
        && (m.coat_params[3] > 1e-4
            || graph.iter().any(|n| {
                let sub = n.op[1] >> 16;
                (n.op[0] == SVM_OP_SET_BSDF && sub == 11) || (n.op[0] == SVM_OP_MIX_CLOSURE && sub == 1)
            }))
}

/// SVM opcodes (svm.slang) the M3 analytic bump (svmRunBumpDual) differentiates.
const SVM_OP_CONST4: u32 = 0;
const SVM_OP_TEX_COORD: u32 = 1;
const SVM_OP_MAPPING: u32 = 2;
const SVM_OP_IMAGE_TEX: u32 = 3;
const SVM_OP_NOISE_TEX: u32 = 4;
const SVM_OP_WAVE_TEX: u32 = 7;
const SVM_OP_RGB_RAMP: u32 = 11;
const SVM_OP_MATH: u32 = 12;
const SVM_OP_VECTOR_MATH: u32 = 13;
const SVM_OP_MAP_RANGE: u32 = 14;
const SVM_OP_MIX_COLOR: u32 = 15;
const SVM_OP_SEP_COMB: u32 = 18;
const SVM_OP_BUMP_HEIGHT: u32 = 27;

/// Whether one SVM node is one svmRunBumpDual differentiates (the shader re-checks and falls back to finite
/// differences on anything else, e.g. a normal-type mapping or a position-dependent range).
fn svm_node_differentiable(n: &SvmNode) -> bool {
    let sub = n.op[1] >> 16;
    match n.op[0] {
        SVM_OP_CONST4 | SVM_OP_TEX_COORD | SVM_OP_MAPPING | SVM_OP_IMAGE_TEX | SVM_OP_WAVE_TEX
        | SVM_OP_RGB_RAMP | SVM_OP_SEP_COMB | SVM_OP_BUMP_HEIGHT => true,
        SVM_OP_NOISE_TEX => n.p0[3].abs() <= 1e-5,
        SVM_OP_MATH => matches!(sub, 0..=5 | 7..=10 | 19 | 20 | 23),
        SVM_OP_VECTOR_MATH => matches!(sub, 0 | 1 | 2 | 5 | 7 | 8),
        SVM_OP_MAP_RANGE => sub != 1,
        SVM_OP_MIX_COLOR => matches!(sub, 0 | 2 | 6 | 9),
        _ => false,
    }
}

/// M3 §3 fast bump, host side: sets MAT2_BUMP_ANALYTIC on every material whose bump program ends in its
/// SVM_BUMP_HEIGHT and holds only differentiable nodes, and keeps a fused tap-0 register (tex_ids2[3], Step A) only
/// when the bump program ends in a SVM_BUMP_HEIGHT whose strength / distance are constants and the register is real.
pub fn annotate_bump_programs(materials: &mut [GpuMaterial], nodes: &[SvmNode]) {
    for m in materials.iter_mut() {
        let start = m.svm_span[2] as usize;
        let count = m.svm_span[3] as usize;
        m.tex_ids2[2] &= !MAT2_BUMP_ANALYTIC;
        let prog = if count > 0 && start + count <= nodes.len() { &nodes[start..start + count] } else { &[][..] };
        let ends_in_bump = prog.last().map_or(false, |n| n.op[0] == SVM_OP_BUMP_HEIGHT);
        if ends_in_bump && prog.iter().all(svm_node_differentiable) {
            m.tex_ids2[2] |= MAT2_BUMP_ANALYTIC;
        }
        let fused_ok = ends_in_bump && m.tex_ids2[3] >= 1 && m.tex_ids2[3] <= 48 && m.svm_span[1] > 0;
        if !fused_ok {
            m.tex_ids2[3] = 0;
        }
    }
}

impl Default for GpuMaterial {
    fn default() -> Self {
        Self {
            base_color_alpha: [0.6, 0.6, 0.6, 1.0],
            rough_metal_ior_spec: [0.5, 0.0, 1.5, 0.5],
            emission_strength: [0.0, 0.0, 0.0, 0.0],
            coat_params: [0.0, 0.03, 1.5, 0.0],
            coat_tint_subsurf: [1.0, 1.0, 1.0, 0.0],
            sheen_params: [0.0, 0.5, 0.0, 1.0],
            sheen_tint_aniso: [1.0, 1.0, 1.0, 0.0],
            subsurf_color_radius: [1.0, 0.2, 0.1, 0.0],
            tex_ids0: [TEX_NONE; 4],
            tex_ids1: [TEX_NONE, TEX_NONE, 0, 0],
            proc_color_b: [0.0; 4],
            proc_color_c: [0.0; 4],
            proc_params: [0.0; 4],
            proc_bump2: [0.0; 4],
            svm_span: [0; 4],
            sss_aniso_hair: [0.05, 0.0, 0.3, 0.034906585],
            spec_tint_sss_g: [1.0, 1.0, 1.0, 0.0],
            sigma_a: [0.0; 4],
            coat_bump: [1.0, 0.1, 0.0, 0.0],
            tex_ids2: [TEX_NONE, TEX_NONE, 0, 0],
            udim_tables: [0; 4],
            coat_extra: [1.0, 0.0, 0.0, 0.0],
            sigma_s: [0.0; 4],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SvmNode {
    pub op: [u32; 4],   // x = opcode, y = dst0 | dst1 << 8 | subOp << 16, z = 4 input regs, w = dataOff (32-bit)
    pub p0: [f32; 4],   // op-specific args / encoded input regs
    pub p1: [f32; 4],   // op-specific args / data offset
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GpuLight {
    pub pos_type: [f32; 4],
    pub dir_intensity: [f32; 4],
    pub color_area: [f32; 4],
    pub tangent_width: [f32; 4],
    pub bitangent_height: [f32; 4],
    pub extra: [f32; 4],
    /// Luna v3 M3: [0], [1] = light-link mask (low, high; 0 = lights everything), [2], [3] = shadow-link mask (low,
    /// high; 0 = every instance shadows it).
    pub link: [u32; 4],
    /// [0] = emission / gobo texture (TEX_NONE = none), [1] = where its importance table lies in the light tables (written
    /// by the engine; 0 = none), [2] = IES profile texture (TEX_NONE = none), [3] = `LIGHTF_*` flags.
    pub tex_ies: [u32; 4],
    /// [0] = IES multiplier (1 / profile mean when normalised, else 1), [1] = IES angle scale, [2] = the colour
    /// temperature (K) the light's colour carries (0 = none; the spectral kernels emit Planck's law), [3] = 0.
    pub ies_params: [f32; 4],
}

/// GpuLight.tex_ies[3]: the texture is a gobo projected through a spot's cone.
pub const LIGHTF_GOBO: u32 = 1;
/// GpuLight.tex_ies[3]: the light's shape is not seen by camera rays (`visibleInPrimaryRay = false`, Rostrum's
/// `seen_by_camera=False`). Luna's camera rays never hit analytic lights, so this records the intent.
pub const LIGHTF_HIDE_CAMERA: u32 = 2;
/// GpuLight.tex_ies[3]: the light's shape is not seen by rays that left a glossy / mirror-like lobe (lights.slang
/// intersectAnalyticLightsVis): no flat card in a puddle or chrome. It still lights everything through NEE.
pub const LIGHTF_HIDE_GLOSSY: u32 = 4;

impl Default for GpuLight {
    fn default() -> Self {
        Self {
            pos_type: [0.0; 4],
            dir_intensity: [0.0; 4],
            color_area: [0.0; 4],
            tangent_width: [0.0; 4],
            bitangent_height: [0.0; 4],
            extra: [0.0; 4],
            link: [0; 4],
            tex_ies: [TEX_NONE, 0, TEX_NONE, 0],
            ies_params: [1.0, 0.0, 0.0, 0.0],
        }
    }
}

/// One light portal (`rt_set_light_portals`, 12 floats): a window that guides dome sampling, never an emitter.
/// `center` world position, `ex` / `ey` unit world axes (the portal's +X / +Y), `width` / `height` along them; the
/// interior is on the side its -Z (`ex x ey` negated) faces, as a UsdLux rect light emits.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct GpuPortal {
    pub center: [f32; 3],
    pub ex: [f32; 3],
    pub ey: [f32; 3],
    pub width: f32,
    pub height: f32,
    pub pad: f32,
}

const _: () = assert!(std::mem::size_of::<GpuLight>() == 144);
const _: () = assert!(std::mem::size_of::<GpuMaterial>() == 368);
const _: () = assert!(std::mem::size_of::<GpuInstance>() == 192);
const _: () = assert!(std::mem::size_of::<DiReservoir>() == 48);
const _: () = assert!(std::mem::size_of::<GiStored>() == 48);
const _: () = assert!(std::mem::size_of::<GpuPortal>() == 48);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct CameraUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub view_mat: [[f32; 4]; 4],
    pub proj_mat: [[f32; 4]; 4],
    pub cam_pos_near: [f32; 4],
    pub cam_right_fov: [f32; 4],
    pub cam_up_aspect: [f32; 4],
    pub cam_forward_focus: [f32; 4],
    pub dome_color_intensity: [f32; 4],
    pub dome_params: [f32; 4],
    pub frame_params: [u32; 4],
    pub scene_params: [u32; 4],
    pub ortho_params: [f32; 4],
    pub lens_params: [f32; 4],  // x = blades, y = rotationRad, z = ratio, w = filterWidth
    pub pano_params: [f32; 4],  // x = panoType (-1=none, 0=equirect, 1=fisheyeEquidist, 2=fisheyeEquisolid), y = fovRad, z = lensMm, w = evGain
    pub fog_params0: [f32; 4],  // rgb = world fog color, w = fog density (extinction per metre, 0=off)
    pub fog_params1: [f32; 4],  // x = fog height (m), y = fog anisotropy (g), z = numVolumes as f32, w = unused
    pub aov_slots0: [u32; 4],   // [0]=trans, [1]=emit, [2]=bg, [3]=vol (0xFFFFFFFF=disabled)
    pub aov_slots1: [u32; 4],   // [0]=diffDirect, [1]=pos, [2]=uv, [3]=ao
    pub aov_slots2: [u32; 4],   // [0]=primMatDepthSc, [1]=motion, [2]=crypto0, [3]=crypto1
    pub aov_slots3: [u32; 4],   // [0]=crypto2, [1]=lg0, [2]=lg1, [3]=lg2
    pub aov_flags: [u32; 4],    // [0]: bit0=castShadows, bit1=transparentBg, bit2=allOpaque, bit3=hasAnyAov; [1]=lg3 slot
    pub aov_slots4: [u32; 4],   // [0]=lg4, [1]=lg5, [2]=lg6, [3]=lg7
    pub aov_slots5: [u32; 4],   // [0]=lgRest, [1]=domeLg1Based (0=rest, 1..8=lg0..lg7), [2]=0, [3]=0
    /// Phase 1A: the camera's clipping range from its projection (renderer.rs camera_clip_range): x = near (camera
    /// rays start on the near plane; 0 = none), y = far - near (camera rays end on the far plane; 1e20 = none),
    /// z = the path tracer's projected decal count as f32 (renderer.rs PT_DECALS_BIND, decal_pt.slang; 0 = none),
    /// w = 0. Only camera rays are clipped: a ray past the far plane misses and sees the dome.
    pub clip_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct GpuVolume {
    pub bbox_min_dens: [f32; 4],   // xyz = world bbox min, w = density scale (1/m)
    pub bbox_max_maxext: [f32; 4], // xyz = world bbox max, w = majorant max extinction (density * top)
    pub color_aniso: [f32; 4],     // rgb = scatter color, w = anisotropy g
    pub emit_color_str: [f32; 4],  // rgb = emission color, w = emission scale
    pub dims_offset: [u32; 4],     // xyz = nx, ny, nz, w = voxel offset in u32 packed f16x2 array
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct DiReservoir {
    pub light_idx: u32,
    pub weight_sum: f32,
    pub w: f32,
    pub m: u32,
    pub sample_pos: [f32; 3],
    pub target_pdf: f32,
    pub radiance: [f32; 3],
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
/// common.slang GiStored: a ReSTIR GI reservoir as it is kept between passes and frames.
pub struct GiStored {
    pub visible_pos: [f32; 3],
    pub visible_normal: u32,
    pub sample_pos: [f32; 3],
    pub sample_normal: u32,
    pub w: f32,
    pub radiance_rg: u32,
    pub radiance_bm: u32,
    pub pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
/// common.slang HashCacheCell: this frame's atomic sums (acc_*), then what csHashCacheResolve folded them into.
pub struct HashCacheCell {
    pub checksum: u32,
    pub acc_r: u32,
    pub acc_g: u32,
    pub acc_b: u32,
    pub acc_n: u32,
    pub age: u32,
    pub res_rg: u32,
    pub res_bn: u32,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    fn norm(v: [f32; 3]) -> [f32; 3] {
        let l = dot(v, v).sqrt();
        [v[0] / l, v[1] / l, v[2] / l]
    }

    #[test]
    fn gpu_vertex_is_32_bytes_and_fields_are_where_the_shaders_read_them() {
        assert_eq!(std::mem::size_of::<GpuVertex>(), 32);
        let v = GpuVertex::default();
        let base = &v as *const GpuVertex as usize;
        assert_eq!(&v.normal_oct as *const u32 as usize - base, 12);
        assert_eq!(v.uv0.as_ptr() as usize - base, 16);
        assert_eq!(&v.tangent_oct_sign as *const u32 as usize - base, 24);
        assert_eq!(&v.color_rgba8 as *const u32 as usize - base, 28);
        assert_eq!(v.color_rgba8, VERTEX_COLOR_NONE);
    }

    #[test]
    fn octahedral_normals_round_trip_within_a_hundredth_of_a_degree() {
        let dirs = [
            [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0], [0.3, -0.5, -0.81], [-0.7, 0.1, -0.2], [0.577, 0.577, 0.577], [-0.2, -0.9, 0.3],
        ];
        for d in dirs {
            let n = norm(d);
            let back = oct_decode_snorm16(oct_encode_snorm16(n));
            let len_n = ((n[0] as f64).powi(2) + (n[1] as f64).powi(2) + (n[2] as f64).powi(2)).sqrt();
            let len_b = ((back[0] as f64).powi(2) + (back[1] as f64).powi(2) + (back[2] as f64).powi(2)).sqrt();
            let cos_err = ((n[0] as f64) * (back[0] as f64) + (n[1] as f64) * (back[1] as f64) + (n[2] as f64) * (back[2] as f64)) / (len_n * len_b);
            assert!(cos_err >= (0.01f64.to_radians()).cos(), "{n:?} -> {back:?}");
        }
    }

    #[test]
    fn tangent_keeps_its_handedness() {
        for w in [1.0f32, -1.0] {
            let t = norm([0.2, -0.4, 0.89]);
            let back = tangent_decode(tangent_encode([t[0], t[1], t[2], w]));
            assert_eq!(back[3], w);
            assert!(dot(t, [back[0], back[1], back[2]]) > 0.99999);
        }
    }

    #[test]
    fn vertex_color_round_trips_in_srgb_steps() {
        let c = [0.5, 0.02, 1.0, 0.25];
        let back = unpack_vertex_color(pack_vertex_color(c));
        for k in 0..4 {
            assert!((back[k] - c[k]).abs() < 0.01, "{k}: {back:?}");
        }
        assert_eq!(pack_vertex_color([1.0; 4]), VERTEX_COLOR_NONE);
    }

    #[test]
    fn a_translucent_colour_packs_into_a_normal_float_and_back() {
        for c in [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.3, 0.8, 0.1]] {
            let f = pack_translucent_color(c);
            assert!(f.is_normal(), "{c:?} packs to a normal float ({f})");
            let back = unpack_translucent_color(f);
            for k in 0..3 {
                assert!((back[k] - c[k]).abs() <= 0.5 / 255.0 + 1e-6, "{k}: {back:?}");
            }
        }
    }

    #[test]
    fn core_bsdf_eligibility() {
        let plain = GpuMaterial::default();
        assert!(!material_needs_ext_bsdf(&plain));
        let mut glass = GpuMaterial::default();
        glass.coat_params[3] = 1.0;
        assert!(material_needs_ext_bsdf(&glass));
        // an OpenPBR anisotropic coat is drawn by the extended BSDF
        let mut brushed_coat = GpuMaterial::default();
        brushed_coat.coat_extra[1] = 0.5;
        assert!(material_needs_ext_bsdf(&brushed_coat));
        // a Translucent BSDF's far-side lobe is the extended BSDF's
        let mut leaf = GpuMaterial::default();
        leaf.coat_extra[2] = 0.4;
        leaf.coat_extra[3] = pack_translucent_color([0.3, 0.8, 0.1]);
        assert!(material_needs_ext_bsdf(&leaf));
        let set = |sub: u32| SvmNode { op: [25, 0xFF | (sub << 16), 0, 0], p0: [0.0; 4], p1: [0.0; 4] };
        assert!(!svm_needs_ext_bsdf(&[set(0), set(7)]));
        // clear: its own transmission, or its own graph's; another material's graph is not its
        assert!(material_is_clear(&glass, &[]) && !material_is_clear(&plain, &[set(11)]));
        let mut graph = plain;
        graph.svm_span = [1, 1, 0, 0];
        assert!(material_is_clear(&graph, &[set(0), set(11)]) && !material_is_clear(&graph, &[set(11), set(0)]));
        graph.svm_span = [9, 3, 0, 0];
        assert!(!material_is_clear(&graph, &[set(11)]), "a span past the nodes is none");
        assert!(svm_needs_ext_bsdf(&[set(0), set(12)]));
    }

    #[test]
    fn bump_programs_flag_analytic_and_drop_bad_fusion() {
        let node = |op: u32, sub: u32| SvmNode { op: [op, 0xFF | (sub << 16), 0xFFFF_FFFF, 0], p0: [0.0; 4], p1: [0.0; 4] };
        let nodes = vec![
            node(SVM_OP_TEX_COORD, 4),
            node(SVM_OP_NOISE_TEX, 0),
            node(SVM_OP_BUMP_HEIGHT, 0),
            node(5, 0), // voronoi: not differentiable
            node(SVM_OP_BUMP_HEIGHT, 0),
        ];
        let mut a = GpuMaterial::default();
        a.svm_span = [0, 1, 0, 3];
        a.tex_ids2[3] = 5;
        let mut b = GpuMaterial::default();
        b.svm_span = [0, 1, 3, 2];
        b.tex_ids2[3] = 60;
        let mut ms = [a, b];
        annotate_bump_programs(&mut ms, &nodes);
        assert_ne!(ms[0].tex_ids2[2] & MAT2_BUMP_ANALYTIC, 0);
        assert_eq!(ms[0].tex_ids2[3], 5);
        assert_eq!(ms[1].tex_ids2[2] & MAT2_BUMP_ANALYTIC, 0);
        assert_eq!(ms[1].tex_ids2[3], 0);
    }

    #[test]
    fn link_masks_split_low_then_high() {
        assert_eq!(split_mask64(0x0000_0002_0000_0001), [1, 2]);
        assert_eq!(split_mask64(u64::MAX), [u32::MAX, u32::MAX]);
        let l = GpuLight::default();
        assert_eq!(l.tex_ies[0], TEX_NONE);
        assert_eq!(l.tex_ies[2], TEX_NONE);
        assert_eq!(l.link, [0; 4]);
    }

    #[test]
    fn ray_mask_maps_blender_bits_and_holdouts_stay_camera_visible() {
        assert_eq!(ray_mask_from_authored(63, false), RAY_ALL);
        assert_eq!(ray_mask_from_authored(16, false), RAY_SHADOW);
        assert_eq!(ray_mask_from_authored(2 | 4, false), RAY_DIFFUSE | RAY_GLOSSY);
        assert_eq!(ray_mask_from_authored(16, true), RAY_SHADOW | RAY_HOLDOUT | RAY_CAMERA);
    }

    #[test]
    fn bindless_capacity_follows_the_device() {
        // NVIDIA-class update-after-bind limits (~1M): the ceiling
        assert_eq!(bindless_texture_capacity(&[1_048_576, 1_048_576, 1_048_576, 1_048_576]), BINDLESS_TEXTURES_CEIL);
        // a device below the ceiling: its smallest limit less the other samplers
        assert_eq!(bindless_texture_capacity(&[500_000, 4_000, 8_000, 0]), 4_000 - BINDLESS_RESERVED_SAMPLERS);
        // nothing reported: the old fixed size less the reserve
        assert_eq!(bindless_texture_capacity(&[0, 0]), MAX_BINDLESS_TEXTURES - BINDLESS_RESERVED_SAMPLERS);
        assert_eq!(bindless_texture_capacity(&[3]), 1);
    }

    #[test]
    fn mat2_base_color_wired_flag_is_distinct() {
        let existing = MAT2_FULL_INDIRECT_DETAIL | MAT2_COAT_KIND_MASK | MAT2_BUMP_ANALYTIC;
        assert_eq!(existing & MAT2_BASE_COLOR_WIRED, 0);
        assert_eq!(MAT2_BASE_COLOR_WIRED, 16);
    }

    #[test]
    fn primvar_desc_layout_and_fnv1a_hash() {
        assert_eq!(std::mem::size_of::<RtMeshPrimvarDesc>(), 24);
        assert_ne!(fnv1a_64_pair("foam"), fnv1a_64_pair("displayColor"));
        assert_ne!(fnv1a_64_pair("foam"), fnv1a_64_pair("rostrumColor"));
        assert_eq!(fnv1a_64_pair(""), (0x8422_2325, 0xcbf2_9ce4));
    }

    #[test]
    fn smooth_caustic_glass_matches_cornea_rules() {
        assert!(is_smooth_caustic_glass(1.0, 0.0, 1.0, false, false, 0.0, true));
        // Semi-transparent glass (alpha < 0.999) or opacity-mapped glass must pass shadow rays instead of blocking black.
        assert!(!is_smooth_caustic_glass(1.0, 0.0, 0.2, false, false, 0.0, true));
        assert!(!is_smooth_caustic_glass(1.0, 0.0, 1.0, true, false, 0.0, true));
        // Thin-walled cornea shell uses thin-wall Fresnel pass-through, never solid caustic blocking.
        assert!(!is_smooth_caustic_glass(1.0, 0.0, 1.0, false, true, 0.0, true));
        assert!(!is_smooth_caustic_glass(1.0, 0.12, 1.0, false, false, 0.0, true));
        assert!(!is_smooth_caustic_glass(1.0, 0.0, 1.0, false, false, 0.0, false));
    }

    #[test]
    fn frame_timings_c_layout() {
        assert_eq!(std::mem::size_of::<RtFrameTimings>(), 32);
        let t = RtFrameTimings::default();
        assert_eq!(t.shader_ms, 0.0);
        assert_eq!(t.bvh_ms, 0.0);
        assert_eq!(t.trace_ms, 0.0);
        assert_eq!(t.denoise_ms, 0.0);
    }
}
