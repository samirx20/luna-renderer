//! Luna rank 15: GPU adaptive Catmull-Clark dicing with watertight displacement (shaders/subdiv_dice.slang).
//!
//! The GPU twin of hydra/subdiv_adaptive.h `DiceAdaptive` steps 2-4. Step 1 (base Catmull-Clark refinement, semi-sharp
//! creases, the face-varying UV topology) stays on the CPU: hydra packs it with `BuildGpuCage` and uploads it once per
//! refined topology (`rt_subdiv_gpu_set_cage`); the Bezier patches and canonical edge curves are built on the GPU then
//! and kept with the cage. Each camera (`rt_subdiv_gpu_dice`) reruns only the camera steps:
//!   1. edge metric (projected control-polygon length, frustum test) per edge;
//!   2. triangle count at scale 1 (one GPU reduction); over the cap, `DiceAdaptive`'s binary search on the one global
//!      target scale, each probe a GPU count read back here (the same probe sequence, so the same scale);
//!   3. final segments per edge, per-face sizes, four exclusive prefix sums (edge points, edge-slot points, inner grid
//!      points, triangles);
//!   4. shared vertices (corner slots, edge-slot points from each edge's canonical curve), inner grids, triangles in
//!      `DiceAdaptive`'s order, UV tangents (mesh.cpp `TessellateAdaptiveSubdiv`), all into device buffers, then one
//!      copy to a host-visible buffer `rt_subdiv_gpu_take` reads.
//! The result goes to the engine through `rt_set_mesh` like any mesh (every XPU peer gets it; the BLAS builds from
//! it). `rt_subdiv_gpu_displace` is renderPass.cpp `DisplaceMeshCrackFree` for a dicing: per geometric point (the
//! dicing's point ids, shared by every UV-seam copy) one summed face normal and one mean height, so every copy of a
//! point moves to the same place: watertight.
//!
//! Fallback: every entry point returns 0 when the GPU path cannot run (no engine, pipelines missing,
//! out of memory, a check failing); hydra then dices on the CPU (`DiceAdaptive`) and
//! displaces on the CPU, as before.

use ash::vk;

use crate::mem::GpuBuffer;
use crate::renderer::RtRenderer;
use crate::vk_ctx::VkContext;

const fn spv(bytes: &'static [u8]) -> &'static [u8] {
    bytes
}

/// (entry point, SPIR-V) per kernel, K_* order (build.rs compiles each entry of subdiv_dice.slang on its own).
const KERNELS: [(&str, &[u8]); 22] = [
    ("csSdCorner", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_corner.spv")))),
    ("csSdInterior", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_interior.spv")))),
    ("csSdPatch", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_patch.spv")))),
    ("csSdEdgeCurve", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_edge_curve.spv")))),
    ("csSdEdgeMetric", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_edge_metric.spv")))),
    ("csSdCount", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_count.spv")))),
    ("csSdReduce", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_reduce.spv")))),
    ("csSdEdgeSeg", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_edge_seg.spv")))),
    ("csSdSizes", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_sizes.spv")))),
    ("csSdScanLocal", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_scan_local.spv")))),
    ("csSdScanBlocks", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_scan_blocks.spv")))),
    ("csSdScanAdd", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_scan_add.spv")))),
    ("csSdCornerVerts", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_corner_verts.spv")))),
    ("csSdEdgeVerts", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_edge_verts.spv")))),
    ("csSdInnerVerts", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_inner_verts.spv")))),
    ("csSdEmitTris", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_emit_tris.spv")))),
    ("csSdTangentAccum", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_tangent_accum.spv")))),
    ("csSdTangentFinal", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_tangent_final.spv")))),
    ("csSdDispAccum", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_disp_accum.spv")))),
    ("csSdDispApply", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_disp_apply.spv")))),
    ("csSdDispNormalAccum", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_disp_normal_accum.spv")))),
    ("csSdDispNormalFinal", spv(include_bytes!(concat!(env!("OUT_DIR"), "/sd_disp_normal_final.spv")))),
];
const K_CORNER: usize = 0;
const K_INTERIOR: usize = 1;
const K_PATCH: usize = 2;
const K_EDGE_CURVE: usize = 3;
const K_EDGE_METRIC: usize = 4;
const K_COUNT: usize = 5;
const K_REDUCE: usize = 6;
const K_EDGE_SEG: usize = 7;
const K_SIZES: usize = 8;
const K_SCAN_LOCAL: usize = 9;
const K_SCAN_BLOCKS: usize = 10;
const K_SCAN_ADD: usize = 11;
const K_CORNER_VERTS: usize = 12;
const K_EDGE_VERTS: usize = 13;
const K_INNER_VERTS: usize = 14;
const K_EMIT_TRIS: usize = 15;
const K_TANGENT_ACCUM: usize = 16;
const K_TANGENT_FINAL: usize = 17;
const K_DISP_ACCUM: usize = 18;
const K_DISP_APPLY: usize = 19;
const K_DISP_NORMAL_ACCUM: usize = 20;
const K_DISP_NORMAL_FINAL: usize = 21;

/// Descriptor bindings (subdiv_dice.slang gTopo .. gResult), all storage buffers.
const BINDINGS: u32 = 12;
const GROUP: u32 = 256;
const GROUPS_ROW: u32 = 65535;
const SCAN_BLOCK: u32 = 1024;

// gParams words (subdiv_dice.slang P_*)
const P_WORDS: usize = 128;
const P_NV: usize = 0;
const P_NF: usize = 1;
const P_NE: usize = 2;
const P_NUV: usize = 3;
const P_NUE: usize = 4;
const P_NCS: usize = 5;
const P_NES: usize = 6;
const P_HAS_UV: usize = 7;
const P_EYE: usize = 8;
const P_W2C: usize = 11;
const P_HAS_FRUSTUM: usize = 27;
const P_ORTHO: usize = 28;
const P_PPR: usize = 29;
const P_PPU: usize = 30;
const P_NEAR: usize = 31;
const P_TARGET: usize = 32;
const P_OFFSCREEN: usize = 33;
const P_MARGIN: usize = 34;
const P_MIN_SEG: usize = 35;
const P_MAX_SEG: usize = 36;
const P_VAL_UV: usize = 37;
const P_SEC: usize = 40;
const P_PATCH: usize = 76;
const P_SCR: usize = 88;
const P_D_SCALE: usize = 100;
const P_D_MID: usize = 101;
const P_D_EACH: usize = 102;
const P_D_W: usize = 106;
const P_D_H: usize = 107;

/// GpuCage sections (subdiv_adaptive.h / subdiv_dice.slang S_*).
const NSEC: usize = 36;
const S_FACE_VERTS: usize = 0;
const S_FACE_EDGES: usize = 1;
const S_EDGE_V0: usize = 2;
const S_EDGE_V1: usize = 3;
const S_EDGE_FACE0: usize = 4;
const S_EDGE_FACE1: usize = 5;
const S_EDGE_FLAGS: usize = 6;
const S_V_EDGE_START: usize = 7;
const S_V_EDGES: usize = 8;
const S_V_FACE_START: usize = 9;
const S_V_FACES: usize = 10;
const S_V_FLAGS: usize = 11;
const S_UV_SET: usize = 12;
const S_FACE_ORIGIN: usize = 24;
const S_CORNER_SLOT: usize = 25;
const S_CS_V: usize = 26;
const S_CS_UV: usize = 27;
const S_CS_INC_START: usize = 28;
const S_CS_INC: usize = 29;
const S_EDGE_SLOT: usize = 30;
const S_ES_EDGE: usize = 31;
const S_ES_UVEDGE: usize = 32;
const S_ES_FLIP: usize = 33;
const S_ES_INC_START: usize = 34;
const S_ES_INC: usize = 35;

/// gPatch sections (PO_*), floats.
const NPO: usize = 9;
/// gScratch sections (SO_*) and header words (H_*, mirrored into gResult; R_COUNT = gResult[0]).
const NSO: usize = 9;
const SCR_HEADER: u32 = 16;
const R_COUNT: usize = 0;
const H_EP: u32 = 1;
const H_SP: u32 = 2;
const H_IP: u32 = 3;
const H_T: u32 = 4;
const RESULT_WORDS: usize = 16;

/// Output vertex: position 3, normal 3, tangent 4 (w = bitangent sign), uv 2 (subdiv_dice.slang V_STRIDE).
pub const V_STRIDE: usize = 12;
const ACC_DISP_STRIDE: u64 = 12;

/// `BuildGpuCage`'s package (hydra rostrum_rt_ffi.h RtSubdivGpuCageDesc).
#[repr(C)]
pub struct RtSubdivGpuCageDesc {
    pub words: *const u32,
    pub word_count: u32,
    pub values: *const f32,
    pub value_count: u32,
    /// numVerts, numFaces, numEdges, numUvVerts, numUvEdges, numCornerSlots, numEdgeSlots, hasUv, baseLevels
    pub counts: [u32; 9],
    pub uv_value_offset: u32,
    pub offsets: [u32; NSEC],
}

/// The camera and settings of one dicing (`DiceCamera` + `DiceSettings`, rostrum_rt_ffi.h RtSubdivGpuDiceDesc).
#[repr(C)]
pub struct RtSubdivGpuDiceDesc {
    pub max_triangles: u64,
    pub eye: [f32; 3],
    /// row-major, clip = M * (x, y, z, 1) (DiceCamera::worldToClip)
    pub world_to_clip: [f32; 16],
    pub has_frustum: u32,
    pub orthographic: u32,
    pub pixels_per_radian: f32,
    pub pixels_per_unit: f32,
    pub near_clip: f32,
    pub target_edge_px: f32,
    pub offscreen_edge_px: f32,
    pub frustum_margin_ndc: f32,
    pub min_edge_segments: i32,
    pub max_edge_segments: i32,
}

/// What a dicing made (`DiceStats` + sizes for `rt_subdiv_gpu_take`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct RtSubdivGpuDiceResult {
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub geo_count: u32,
    pub base_levels: u32,
    pub base_quads: u32,
    pub capped: u32,
    pub over_budget: u32,
    pub scale: f32,
}

/// renderPass.cpp's displacement inputs (RtMaterialData + the height image, rostrum_rt_ffi.h RtSubdivGpuDisplaceDesc).
#[repr(C)]
pub struct RtSubdivGpuDisplaceDesc {
    /// identifies `height` across calls (0 = upload it every call)
    pub height_key: u64,
    pub height: *const f32,
    pub height_w: u32,
    pub height_h: u32,
    pub scale: f32,
    pub mid: f32,
    /// `height` holds one for each vertex, not an image
    pub per_vertex: u32,
}

#[derive(Clone, Copy)]
struct CageInfo {
    nv: u32,
    nf: u32,
    ne: u32,
    nuv: u32,
    nue: u32,
    ncs: u32,
    nes: u32,
    has_uv: bool,
    base_levels: u32,
    val_uv: u32,
    sec: [u32; NSEC],
    patch: [u32; NPO],
}

struct Cage {
    key: u64,
    words: GpuBuffer,
    vals: GpuBuffer,
    patch: GpuBuffer,
    info: CageInfo,
    bytes: u64,
    last_use: u64,
}

/// One device's GPU dicer: pipelines, the cages it holds (least recently used go first past the byte budget) and
/// grow-only scratch / output buffers shared by every dicing.
pub struct SubdivGpu {
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipes: Vec<vk::Pipeline>,
    params: GpuBuffer,
    result: GpuBuffer,
    dummy: GpuBuffer,
    scratch: Option<GpuBuffer>,
    out_v: Option<GpuBuffer>,
    out_i: Option<GpuBuffer>,
    out_f: Option<GpuBuffer>,
    out_g: Option<GpuBuffer>,
    acc: Option<GpuBuffer>,
    height: Option<GpuBuffer>,
    height_key: u64,
    height_len: u64,
    readback: Option<GpuBuffer>,
    cages: Vec<Cage>,
    tick: u64,
    /// (vertices, triangles) of the dicing waiting in `readback`
    last: Option<(u32, u32)>,
}

fn build_pipe(ctx: &VkContext, layout: vk::PipelineLayout, spv: &[u8], entry: &str) -> Result<vk::Pipeline, String> {
    let words: Vec<u32> = spv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let sm = unsafe { ctx.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
        .map_err(|e| format!("subdiv_gpu shader {entry}: {e}"))?;
    let cname = std::ffi::CString::new(entry).unwrap();
    let stage =
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(sm).name(&cname);
    let pipe = unsafe {
        ctx.device.create_compute_pipelines(
            ctx.pipeline_cache,
            &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
            None,
        )
    };
    unsafe { ctx.device.destroy_shader_module(sm, None) };
    pipe.map(|p| p[0]).map_err(|(_, e)| format!("subdiv_gpu pipe {entry}: {e}"))
}

fn host_buffer(ctx: &VkContext, bytes: u64) -> Result<GpuBuffer, String> {
    GpuBuffer::new(
        ctx,
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        false,
    )
}

fn device_buffer(ctx: &VkContext, bytes: u64) -> Result<GpuBuffer, String> {
    GpuBuffer::new(
        ctx,
        bytes,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
        false,
    )
}

/// Grow-only: `slot` holds at least `bytes` afterwards (a new buffer when it was smaller; nothing is in flight here:
/// every submit of this module waits for itself).
fn ensure(ctx: &VkContext, slot: &mut Option<GpuBuffer>, bytes: u64, host: bool) -> Result<(), String> {
    let bytes = bytes.max(16);
    if slot.as_ref().is_some_and(|b| b.size >= bytes) {
        return Ok(());
    }
    if let Some(old) = slot.take() {
        old.destroy(ctx);
    }
    // a little headroom so a camera move that grows the dicing by a few percent keeps the buffer
    let want = bytes + bytes / 8;
    *slot = Some(if host { host_buffer(ctx, want)? } else { device_buffer(ctx, want)? });
    Ok(())
}

unsafe fn barrier(
    ctx: &VkContext,
    cmd: vk::CommandBuffer,
    src: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst: vk::PipelineStageFlags,
    dst_access: vk::AccessFlags,
) {
    let mb = [vk::MemoryBarrier::default().src_access_mask(src_access).dst_access_mask(dst_access)];
    ctx.device.cmd_pipeline_barrier(cmd, src, dst, vk::DependencyFlags::empty(), &mb, &[], &[]);
}

/// compute -> compute (every kernel reads what the one before wrote)
unsafe fn cc(ctx: &VkContext, cmd: vk::CommandBuffer) {
    barrier(
        ctx,
        cmd,
        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
        vk::PipelineStageFlags::COMPUTE_SHADER,
        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
    );
}

/// everything written so far -> the host (gResult) and transfers (the readback copies)
unsafe fn to_host(ctx: &VkContext, cmd: vk::CommandBuffer) {
    barrier(
        ctx,
        cmd,
        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
        vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::TRANSFER,
        vk::AccessFlags::HOST_READ | vk::AccessFlags::TRANSFER_READ,
    );
}

fn groups_for(n: u32) -> u32 {
    n.div_ceil(GROUP).max(1)
}

/// Section `s` of the cage blob, `len` words long (an error when it runs past the end).
fn sec<'a>(words: &'a [u32], info: &CageInfo, s: usize, len: u64) -> Result<&'a [u32], String> {
    let off = info.sec[s] as u64;
    let end = off + len;
    if end > words.len() as u64 {
        return Err(format!("cage section {s} past the end ({end} > {})", words.len()));
    }
    Ok(&words[off as usize..end as usize])
}

fn all_below(v: &[u32], bound: u32, what: &str) -> Result<(), String> {
    match v.iter().position(|&x| x >= bound) {
        Some(i) => Err(format!("cage {what}[{i}] = {} out of range (< {bound})", v[i])),
        None => Ok(()),
    }
}

/// CSR start array of `n + 1` entries: non-decreasing, starting at 0; returns the total.
fn csr_total(start: &[u32], what: &str) -> Result<u32, String> {
    if start.first() != Some(&0) || start.windows(2).any(|w| w[1] < w[0]) {
        return Err(format!("cage {what} is not a CSR start array"));
    }
    Ok(*start.last().unwrap())
}

/// The topology arrays of one set (geometry: base 0, UV: S_UV_SET) index inside their ranges.
fn validate_set(info: &CageInfo, words: &[u32], base: usize, nv: u32, ne: u32) -> Result<(), String> {
    let f4 = info.nf as u64 * 4;
    let ne64 = ne as u64;
    all_below(sec(words, info, base + S_FACE_VERTS, f4)?, nv, "faceVerts")?;
    all_below(sec(words, info, base + S_FACE_EDGES, f4)?, ne, "faceEdges")?;
    all_below(sec(words, info, base + S_EDGE_V0, ne64)?, nv, "edgeV0")?;
    all_below(sec(words, info, base + S_EDGE_V1, ne64)?, nv, "edgeV1")?;
    all_below(sec(words, info, base + S_EDGE_FACE0, ne64)?, info.nf, "edgeFace0")?;
    let flags = sec(words, info, base + S_EDGE_FLAGS, ne64)?;
    let face1 = sec(words, info, base + S_EDGE_FACE1, ne64)?;
    if let Some(e) = (0..ne as usize).find(|&e| flags[e] & 1 == 0 && face1[e] >= info.nf) {
        return Err(format!("cage smooth edge {e} has no second face"));
    }
    let n_edges = csr_total(sec(words, info, base + S_V_EDGE_START, nv as u64 + 1)?, "vEdgeStart")?;
    all_below(sec(words, info, base + S_V_EDGES, n_edges as u64)?, ne, "vEdges")?;
    let n_faces = csr_total(sec(words, info, base + S_V_FACE_START, nv as u64 + 1)?, "vFaceStart")?;
    all_below(sec(words, info, base + S_V_FACES, n_faces as u64)?, info.nf, "vFaces")?;
    sec(words, info, base + S_V_FLAGS, nv as u64)?;
    Ok(())
}

/// Every index the kernels follow stays inside its array (the GPU never reads past a buffer, whatever the host sent).
fn validate_cage(info: &CageInfo, words: &[u32], value_count: u32) -> Result<(), String> {
    let f4 = info.nf as u64 * 4;
    let f4_bound = u32::try_from(f4).map_err(|_| "cage over 1 G faces".to_string())?.max(1);
    validate_set(info, words, 0, info.nv, info.ne)?;
    if info.has_uv {
        validate_set(info, words, S_UV_SET, info.nuv, info.nue)?;
    }
    let (ncs, nes) = (info.ncs as u64, info.nes as u64);
    sec(words, info, S_FACE_ORIGIN, info.nf as u64)?;
    all_below(sec(words, info, S_CORNER_SLOT, f4)?, info.ncs, "cornerSlot")?;
    all_below(sec(words, info, S_CS_V, ncs)?, info.nv, "slotVertex")?;
    all_below(sec(words, info, S_CS_UV, ncs)?, if info.has_uv { info.nuv } else { 1 }, "slotUvVertex")?;
    let n = csr_total(sec(words, info, S_CS_INC_START, ncs + 1)?, "slotIncStart")?;
    all_below(sec(words, info, S_CS_INC, n as u64)?, f4_bound, "slotInc")?;
    all_below(sec(words, info, S_EDGE_SLOT, f4)?, info.nes, "edgeSlot")?;
    all_below(sec(words, info, S_ES_EDGE, nes)?, info.ne, "edgeSlotEdge")?;
    all_below(sec(words, info, S_ES_UVEDGE, nes)?, if info.has_uv { info.nue } else { 1 }, "edgeSlotUvEdge")?;
    sec(words, info, S_ES_FLIP, nes)?;
    let n = csr_total(sec(words, info, S_ES_INC_START, nes + 1)?, "edgeSlotIncStart")?;
    all_below(sec(words, info, S_ES_INC, n as u64)?, f4_bound, "edgeSlotInc")?;
    let need_pos = info.nv as u64 * 3;
    let need_uv = if info.has_uv { info.val_uv as u64 + info.nuv as u64 * 2 } else { 0 };
    if (value_count as u64) < need_pos.max(need_uv) || (info.has_uv && (info.val_uv as u64) < need_pos) {
        return Err(format!("cage values: {value_count} floats, {} needed", need_pos.max(need_uv)));
    }
    Ok(())
}

impl SubdivGpu {
    pub fn new(ctx: &VkContext) -> Result<Self, String> {
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..BINDINGS)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let dsl = unsafe {
            ctx.device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
        }
        .map_err(|e| format!("subdiv_gpu dsl: {e}"))?;
        let pool_sizes =
            [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(BINDINGS)];
        let pool = match unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes),
                None,
            )
        } {
            Ok(p) => p,
            Err(e) => {
                unsafe { ctx.device.destroy_descriptor_set_layout(dsl, None) };
                return Err(format!("subdiv_gpu pool: {e}"));
            }
        };
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(32)];
        let layout = unsafe {
            ctx.device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]).push_constant_ranges(&push),
                None,
            )
        };
        let set = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[dsl]),
            )
        };
        let (layout, set) = match (layout, set) {
            (Ok(l), Ok(s)) => (l, s[0]),
            (l, s) => {
                unsafe {
                    if let Ok(l) = l {
                        ctx.device.destroy_pipeline_layout(l, None);
                    }
                    ctx.device.destroy_descriptor_pool(pool, None);
                    ctx.device.destroy_descriptor_set_layout(dsl, None);
                }
                return Err(format!("subdiv_gpu layout / set: {:?} {:?}", l.err(), s.err()));
            }
        };
        let mut me = Self {
            dsl,
            pool,
            set,
            layout,
            pipes: Vec::with_capacity(KERNELS.len()),
            params: host_buffer(ctx, (P_WORDS * 4) as u64)?,
            result: host_buffer(ctx, (RESULT_WORDS * 4) as u64)?,
            dummy: device_buffer(ctx, 256)?,
            scratch: None,
            out_v: None,
            out_i: None,
            out_f: None,
            out_g: None,
            acc: None,
            height: None,
            height_key: 0,
            height_len: 0,
            readback: None,
            cages: Vec::new(),
            tick: 0,
            last: None,
        };
        for (entry, spv) in KERNELS {
            match build_pipe(ctx, layout, spv, entry) {
                Ok(p) => me.pipes.push(p),
                Err(e) => {
                    me.destroy(ctx);
                    return Err(e);
                }
            }
        }
        Ok(me)
    }

    pub fn destroy(&mut self, ctx: &VkContext) {
        unsafe {
            for p in self.pipes.drain(..) {
                ctx.device.destroy_pipeline(p, None);
            }
            ctx.device.destroy_pipeline_layout(self.layout, None);
            ctx.device.destroy_descriptor_pool(self.pool, None);
            ctx.device.destroy_descriptor_set_layout(self.dsl, None);
        }
        for c in self.cages.drain(..) {
            c.words.destroy(ctx);
            c.vals.destroy(ctx);
            c.patch.destroy(ctx);
        }
        for slot in [
            &mut self.scratch,
            &mut self.out_v,
            &mut self.out_i,
            &mut self.out_f,
            &mut self.out_g,
            &mut self.acc,
            &mut self.height,
            &mut self.readback,
        ] {
            if let Some(b) = slot.take() {
                b.destroy(ctx);
            }
        }
        // the always-present buffers: swapped for empty handles so a second destroy is harmless
        for b in [&mut self.params, &mut self.result, &mut self.dummy] {
            let gone = std::mem::replace(
                b,
                GpuBuffer {
                    buffer: vk::Buffer::null(),
                    memory: vk::DeviceMemory::null(),
                    size: 0,
                    device_address: 0,
                    mapped: std::ptr::null_mut(),
                    win32_handle: 0,
                    ext_fd: -1,
                },
            );
            if gone.buffer != vk::Buffer::null() {
                gone.destroy(ctx);
            }
        }
    }

    fn write_params(&self, p: &[u32; P_WORDS]) {
        self.params.write_mapped(bytemuck::cast_slice(p.as_slice()));
    }

    fn result_word(&self, i: usize) -> u32 {
        // host-coherent, read after the submit's fence and a SHADER_WRITE -> HOST_READ barrier
        unsafe { std::ptr::read_volatile((self.result.mapped as *const u32).add(i)) }
    }

    /// Points the 12 bindings at `cage`'s buffers (or the dummy) and the current scratch / outputs.
    fn bind(&self, ctx: &VkContext, cage: Option<usize>) {
        let pick = |b: &Option<GpuBuffer>| b.as_ref().map_or(self.dummy.buffer, |b| b.buffer);
        let (topo, vals, patch) = match cage {
            Some(i) => (self.cages[i].words.buffer, self.cages[i].vals.buffer, self.cages[i].patch.buffer),
            None => (self.dummy.buffer, self.dummy.buffer, self.dummy.buffer),
        };
        let bufs: [vk::Buffer; BINDINGS as usize] = [
            topo,
            vals,
            patch,
            pick(&self.scratch),
            pick(&self.out_v),
            pick(&self.out_i),
            pick(&self.out_f),
            pick(&self.out_g),
            pick(&self.acc),
            pick(&self.height),
            self.params.buffer,
            self.result.buffer,
        ];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs
            .iter()
            .map(|&b| [vk::DescriptorBufferInfo::default().buffer(b).offset(0).range(vk::WHOLE_SIZE)])
            .collect();
        let writes: Vec<vk::WriteDescriptorSet> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(self.set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
    }

    /// Records kernel `k` over `n` threads (2D groups past 65535; the kernels fold them back, SD_ROW).
    #[allow(clippy::too_many_arguments)]
    unsafe fn dispatch(
        &self,
        ctx: &VkContext,
        cmd: vk::CommandBuffer,
        k: usize,
        n: u32,
        a: u32,
        b: u32,
        c: u32,
        f: f32,
    ) {
        let groups = groups_for(n);
        self.dispatch_groups(ctx, cmd, k, groups, [n, a, b, c, f.to_bits(), 0, 0, 0]);
    }

    unsafe fn dispatch_groups(&self, ctx: &VkContext, cmd: vk::CommandBuffer, k: usize, groups: u32, push: [u32; 8]) {
        ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipes[k]);
        ctx.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
        ctx.device.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
        let gx = groups.clamp(1, GROUPS_ROW);
        let gy = groups.div_ceil(GROUPS_ROW).max(1);
        ctx.device.cmd_dispatch(cmd, gx, gy, 1);
    }

    /// Exclusive prefix sum of gScratch[off .. off + n) in place; the total lands in header / result word `slot`.
    unsafe fn scan(&self, ctx: &VkContext, cmd: vk::CommandBuffer, off: u32, n: u32, slot: u32) {
        let blocks = n.div_ceil(SCAN_BLOCK).max(1);
        self.dispatch_groups(ctx, cmd, K_SCAN_LOCAL, blocks, [n, off, 0, blocks, 0, 0, 0, 0]);
        cc(ctx, cmd);
        self.dispatch_groups(ctx, cmd, K_SCAN_BLOCKS, 1, [blocks, 0, slot, 0, 0, 0, 0, 0]);
        cc(ctx, cmd);
        self.dispatch(ctx, cmd, K_SCAN_ADD, n, off, 0, 0, 0.0);
        cc(ctx, cmd);
    }

    fn find_cage(&self, key: u64) -> Option<usize> {
        self.cages.iter().position(|c| c.key == key)
    }

    /// Whether the cage `key` is held (and marks it used).
    pub fn has_cage(&mut self, key: u64) -> bool {
        self.tick += 1;
        let tick = self.tick;
        match self.cages.iter_mut().find(|c| c.key == key) {
            Some(c) => {
                c.last_use = tick;
                true
            }
            None => false,
        }
    }

    /// Bytes all held cages may use together: an eighth of the free VRAM, between 64 MB and 1 GB (256 MB unknown).
    fn cage_budget(ctx: &VkContext) -> u64 {
        let free = ctx.vram_free_headroom();
        if free == 0 {
            256 << 20
        } else {
            (free / 8).clamp(64 << 20, 1 << 30)
        }
    }

    /// Uploads one refined cage (`BuildGpuCage`) and builds its patches and canonical edge curves on the GPU.
    pub fn set_cage(
        &mut self,
        ctx: &VkContext,
        key: u64,
        desc: &RtSubdivGpuCageDesc,
        words: &[u32],
        values: &[f32],
    ) -> Result<(), String> {
        let [nv, nf, ne, nuv, nue, ncs, nes, has_uv, base_levels] = desc.counts;
        if nf == 0 || nv == 0 || ne == 0 {
            return Err("empty cage".into());
        }
        let mut info = CageInfo {
            nv,
            nf,
            ne,
            nuv: if has_uv != 0 { nuv } else { 0 },
            nue: if has_uv != 0 { nue } else { 0 },
            ncs,
            nes,
            has_uv: has_uv != 0,
            base_levels,
            val_uv: desc.uv_value_offset,
            sec: desc.offsets,
            patch: [0; NPO],
        };
        validate_cage(&info, words, values.len() as u32)?;
        // gPatch layout (PO_*)
        let sizes: [u64; NPO] = [
            nv as u64 * 3,
            info.nuv as u64 * 2,
            nv as u64 + info.nuv as u64,
            nf as u64 * 12,
            nf as u64 * 8,
            nf as u64 * 48,
            nf as u64 * 32,
            ne as u64 * 12,
            info.nue as u64 * 8,
        ];
        let mut at = 0u64;
        for (i, s) in sizes.iter().enumerate() {
            info.patch[i] = u32::try_from(at).map_err(|_| "cage patch buffer over 4 G floats".to_string())?;
            at += s;
        }
        let patch_bytes = at * 4;
        if let Some(i) = self.find_cage(key) {
            let old = self.cages.remove(i);
            old.words.destroy(ctx);
            old.vals.destroy(ctx);
            old.patch.destroy(ctx);
        }
        let bytes = words.len() as u64 * 4 + values.len() as u64 * 4 + patch_bytes;
        // least recently used cages go while the new one would pass the budget
        let budget = Self::cage_budget(ctx);
        let mut held: u64 = self.cages.iter().map(|c| c.bytes).sum();
        while held + bytes > budget && !self.cages.is_empty() {
            let oldest = (0..self.cages.len()).min_by_key(|&i| self.cages[i].last_use).unwrap();
            let c = self.cages.remove(oldest);
            held -= c.bytes;
            c.words.destroy(ctx);
            c.vals.destroy(ctx);
            c.patch.destroy(ctx);
        }
        let words_buf = GpuBuffer::new_device_from_bytes(
            ctx,
            bytemuck::cast_slice(words),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let vals_buf = match GpuBuffer::new_device_from_bytes(
            ctx,
            bytemuck::cast_slice(values),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        ) {
            Ok(b) => b,
            Err(e) => {
                words_buf.destroy(ctx);
                return Err(e);
            }
        };
        let patch_buf = match device_buffer(ctx, patch_bytes) {
            Ok(b) => b,
            Err(e) => {
                words_buf.destroy(ctx);
                vals_buf.destroy(ctx);
                return Err(e);
            }
        };
        self.tick += 1;
        self.cages.push(Cage {
            key,
            words: words_buf,
            vals: vals_buf,
            patch: patch_buf,
            info,
            bytes,
            last_use: self.tick,
        });
        let ci = self.cages.len() - 1;
        let built = self.build_patches(ctx, ci);
        if built.is_err() {
            let c = self.cages.remove(ci);
            c.words.destroy(ctx);
            c.vals.destroy(ctx);
            c.patch.destroy(ctx);
        }
        built
    }

    fn cage_params(info: &CageInfo) -> [u32; P_WORDS] {
        let mut p = [0u32; P_WORDS];
        p[P_NV] = info.nv;
        p[P_NF] = info.nf;
        p[P_NE] = info.ne;
        p[P_NUV] = info.nuv;
        p[P_NUE] = info.nue;
        p[P_NCS] = info.ncs;
        p[P_NES] = info.nes;
        p[P_HAS_UV] = info.has_uv as u32;
        p[P_VAL_UV] = info.val_uv;
        p[P_SEC..P_SEC + NSEC].copy_from_slice(&info.sec);
        p[P_PATCH..P_PATCH + NPO].copy_from_slice(&info.patch);
        p
    }

    /// Step 2 once per cage: corners (+ valences), interior points, the 16-point patches, the canonical edge curves.
    fn build_patches(&mut self, ctx: &VkContext, ci: usize) -> Result<(), String> {
        let info = self.cages[ci].info;
        self.write_params(&Self::cage_params(&info));
        self.bind(ctx, Some(ci));
        // (set, vertices, edges): geometry, then the UV topology
        let mut sets = vec![(0u32, info.nv, info.ne)];
        if info.has_uv {
            sets.push((1, info.nuv, info.nue));
        }
        ctx.submit_one_shot(|cmd| unsafe {
            for &(uv, n, _) in &sets {
                self.dispatch(ctx, cmd, K_CORNER, n, uv, 0, 0, 0.0);
            }
            cc(ctx, cmd);
            for &(uv, _, _) in &sets {
                self.dispatch(ctx, cmd, K_INTERIOR, info.nf, uv, 0, 0, 0.0);
            }
            cc(ctx, cmd);
            for &(uv, _, _) in &sets {
                self.dispatch(ctx, cmd, K_PATCH, info.nf, uv, 0, 0, 0.0);
            }
            cc(ctx, cmd);
            for &(uv, _, e) in &sets {
                self.dispatch(ctx, cmd, K_EDGE_CURVE, e, uv, 0, 0, 0.0);
            }
            cc(ctx, cmd);
        })
    }

    /// Steps 3-4 for one camera. Leaves the result in `readback` for `take`.
    pub fn dice(
        &mut self,
        ctx: &VkContext,
        key: u64,
        d: &RtSubdivGpuDiceDesc,
    ) -> Result<RtSubdivGpuDiceResult, String> {
        self.last = None;
        let ci = self.find_cage(key).ok_or_else(|| format!("cage {key:#x} not held"))?;
        self.tick += 1;
        self.cages[ci].last_use = self.tick;
        let info = self.cages[ci].info;
        let (nf, ne, nes) = (info.nf, info.ne, info.nes);

        // gScratch layout (SO_*)
        let partials = groups_for(nf);
        let blocks = ne.max(nes).max(nf).div_ceil(SCAN_BLOCK).max(1);
        let sizes: [u64; NSO] = [
            ne as u64,
            ne as u64,
            ne as u64,
            ne as u64,
            nes as u64,
            nf as u64,
            nf as u64,
            partials as u64,
            blocks as u64,
        ];
        let mut so = [0u32; NSO];
        let mut at = SCR_HEADER as u64;
        for (i, s) in sizes.iter().enumerate() {
            so[i] = u32::try_from(at).map_err(|_| "scratch over 4 G words".to_string())?;
            at += s;
        }
        ensure(ctx, &mut self.scratch, at * 4, false)?;

        let mut p = Self::cage_params(&info);
        for i in 0..3 {
            p[P_EYE + i] = d.eye[i].to_bits();
        }
        for i in 0..16 {
            p[P_W2C + i] = d.world_to_clip[i].to_bits();
        }
        p[P_HAS_FRUSTUM] = (d.has_frustum != 0) as u32;
        p[P_ORTHO] = (d.orthographic != 0) as u32;
        p[P_PPR] = d.pixels_per_radian.to_bits();
        p[P_PPU] = d.pixels_per_unit.to_bits();
        p[P_NEAR] = d.near_clip.to_bits();
        p[P_TARGET] = d.target_edge_px.to_bits();
        p[P_OFFSCREEN] = d.offscreen_edge_px.to_bits();
        p[P_MARGIN] = d.frustum_margin_ndc.to_bits();
        p[P_MIN_SEG] = d.min_edge_segments as u32;
        p[P_MAX_SEG] = d.max_edge_segments as u32;
        p[P_SCR..P_SCR + NSO].copy_from_slice(&so);
        self.write_params(&p);
        self.bind(ctx, Some(ci));

        // DiceAdaptive's assign(scale) as one GPU reduction
        let max_tris = d.max_triangles;
        let count_at = |me: &Self, scale: f32, metric: bool| -> Result<u64, String> {
            ctx.submit_one_shot(|cmd| unsafe {
                if metric {
                    me.dispatch(ctx, cmd, K_EDGE_METRIC, ne, 0, 0, 0, 0.0);
                    cc(ctx, cmd);
                }
                me.dispatch(ctx, cmd, K_COUNT, nf, 0, 0, partials, scale);
                cc(ctx, cmd);
                me.dispatch_groups(ctx, cmd, K_REDUCE, 1, [partials, 0, 0, 0, 0, 0, 0, 0]);
                to_host(ctx, cmd);
            })?;
            // saturating on the GPU: u32::MAX reads as "more than any cap"
            let c = me.result_word(R_COUNT);
            Ok(if c == u32::MAX { u64::MAX } else { c as u64 })
        };
        let mut res =
            RtSubdivGpuDiceResult { base_levels: info.base_levels, base_quads: nf, scale: 1.0, ..Default::default() };
        let mut scale = 1.0f32;
        let mut tris = count_at(self, scale, true)?;
        let mut over_budget = false;
        if tris > max_tris {
            res.capped = 1;
            let (mut lo, mut hi) = (1.0f32, 2.0f32);
            while count_at(self, hi, false)? > max_tris && hi < 1e7 {
                lo = hi;
                hi *= 4.0;
            }
            for _ in 0..24 {
                let mid = (lo * hi).sqrt();
                if count_at(self, mid, false)? > max_tris {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            scale = hi;
            tris = count_at(self, scale, false)?;
            if tris > max_tris {
                over_budget = true;
                tris = nf as u64 * 2;
            }
        }
        res.scale = scale;
        res.over_budget = over_budget as u32;
        if tris > u32::MAX as u64 / 3 {
            return Err(format!("{tris} triangles do not fit 32-bit indices"));
        }

        // final segments, sizes, prefix sums
        ctx.submit_one_shot(|cmd| unsafe {
            self.dispatch(ctx, cmd, K_EDGE_SEG, ne, over_budget as u32, 0, 0, scale);
            cc(ctx, cmd);
            self.dispatch(ctx, cmd, K_SIZES, nf.max(nes), 0, 0, 0, 0.0);
            cc(ctx, cmd);
            self.scan(ctx, cmd, so[3], ne, H_EP);
            self.scan(ctx, cmd, so[4], nes, H_SP);
            self.scan(ctx, cmd, so[5], nf, H_IP);
            self.scan(ctx, cmd, so[6], nf, H_T);
            to_host(ctx, cmd);
        })?;
        let ep = self.result_word(H_EP as usize) as u64;
        let sp = self.result_word(H_SP as usize) as u64;
        let ip = self.result_word(H_IP as usize) as u64;
        let t = self.result_word(H_T as usize) as u64;
        if t != tris {
            return Err(format!("triangle count {t} after the prefix sum, {tris} from the cap"));
        }
        let nverts = info.ncs as u64 + sp + ip;
        let geo = info.nv as u64 + ep + ip;
        if nverts > u32::MAX as u64 || geo > u32::MAX as u64 || sp > u32::MAX as u64 || ip > u32::MAX as u64 {
            return Err("dicing over 4 G vertices".into());
        }
        let (nverts, t32) = (nverts as u32, t as u32);

        ensure(ctx, &mut self.out_v, nverts as u64 * V_STRIDE as u64 * 4, false)?;
        ensure(ctx, &mut self.out_i, t * 12, false)?;
        ensure(ctx, &mut self.out_f, t * 4, false)?;
        ensure(ctx, &mut self.out_g, nverts as u64 * 16, false)?;
        ensure(ctx, &mut self.acc, nverts as u64 * 24, false)?;
        let rb_bytes = nverts as u64 * (V_STRIDE as u64 * 4 + 16) + t * 16;
        ensure(ctx, &mut self.readback, rb_bytes, true)?;
        self.bind(ctx, Some(ci));

        let (v_bytes, i_bytes, f_bytes, g_bytes) =
            (nverts as u64 * V_STRIDE as u64 * 4, t * 12, t * 4, nverts as u64 * 16);
        let has_uv = info.has_uv;
        ctx.submit_one_shot(|cmd| unsafe {
            self.dispatch(ctx, cmd, K_CORNER_VERTS, info.ncs, 0, 0, 0, 0.0);
            if sp > 0 {
                self.dispatch(ctx, cmd, K_EDGE_VERTS, sp as u32, 0, 0, 0, 0.0);
            }
            if ip > 0 {
                self.dispatch(ctx, cmd, K_INNER_VERTS, ip as u32, 0, 0, 0, 0.0);
            }
            let acc = self.acc.as_ref().unwrap().buffer;
            ctx.device.cmd_fill_buffer(cmd, acc, 0, (nverts as u64 * 24).max(4), 0);
            cc(ctx, cmd);
            self.dispatch(ctx, cmd, K_EMIT_TRIS, nf, 0, 0, 0, 0.0);
            cc(ctx, cmd);
            if has_uv {
                self.dispatch(ctx, cmd, K_TANGENT_ACCUM, t32, 0, 0, 0, 0.0);
                cc(ctx, cmd);
            }
            self.dispatch(ctx, cmd, K_TANGENT_FINAL, nverts, 0, 0, 0, 0.0);
            to_host(ctx, cmd);
            let rb = self.readback.as_ref().unwrap().buffer;
            let copies = [
                (self.out_v.as_ref().unwrap().buffer, 0u64, v_bytes),
                (self.out_i.as_ref().unwrap().buffer, v_bytes, i_bytes),
                (self.out_f.as_ref().unwrap().buffer, v_bytes + i_bytes, f_bytes),
                (self.out_g.as_ref().unwrap().buffer, v_bytes + i_bytes + f_bytes, g_bytes),
            ];
            for (src, dst_off, size) in copies {
                if size > 0 {
                    ctx.device.cmd_copy_buffer(
                        cmd,
                        src,
                        rb,
                        &[vk::BufferCopy::default().dst_offset(dst_off).size(size)],
                    );
                }
            }
            to_host(ctx, cmd);
        })?;
        self.last = Some((nverts, t32));
        res.vertex_count = nverts;
        res.triangle_count = t32;
        res.geo_count = geo as u32;
        Ok(res)
    }

    /// Copies the last dicing out: `V_STRIDE` floats per vertex, 3 indices + 1 face per triangle, 1 point and 3 words of
    /// its place (refined face, u and v as bits) per vertex.
    pub fn take(
        &mut self,
        verts: &mut [f32],
        indices: &mut [u32],
        faces: &mut [u32],
        geo: &mut [u32],
        places: &mut [u32],
    ) -> Result<(), String> {
        let (nv, nt) = self.last.take().ok_or("no dicing to take")?;
        let (nv, nt) = (nv as usize, nt as usize);
        if verts.len() < nv * V_STRIDE || indices.len() < nt * 3 || faces.len() < nt || geo.len() < nv || places.len() < nv * 3 {
            return Err("take: output arrays too small".into());
        }
        let rb = self.readback.as_ref().ok_or("no readback buffer")?;
        unsafe {
            let base = rb.mapped as *const u8;
            let mut off = 0usize;
            std::ptr::copy_nonoverlapping(base.add(off) as *const f32, verts.as_mut_ptr(), nv * V_STRIDE);
            off += nv * V_STRIDE * 4;
            std::ptr::copy_nonoverlapping(base.add(off) as *const u32, indices.as_mut_ptr(), nt * 3);
            off += nt * 12;
            std::ptr::copy_nonoverlapping(base.add(off) as *const u32, faces.as_mut_ptr(), nt);
            off += nt * 4;
            std::ptr::copy_nonoverlapping(base.add(off) as *const u32, geo.as_mut_ptr(), nv);
            off += nv * 4;
            std::ptr::copy_nonoverlapping(base.add(off) as *const u32, places.as_mut_ptr(), nv * 3);
        }
        Ok(())
    }

    /// Displaces a dicing in place (renderPass.cpp DisplaceMeshCrackFree's three passes, welded by `geo`).
    #[allow(clippy::too_many_arguments)]
    pub fn displace(
        &mut self,
        ctx: &VkContext,
        verts: &mut [f32],
        indices: &[u32],
        geo: &[u32],
        geo_count: u32,
        d: &RtSubdivGpuDisplaceDesc,
        height: Option<&[f32]>,
    ) -> Result<(), String> {
        self.last = None;
        let nv = (verts.len() / V_STRIDE) as u64;
        let nt = (indices.len() / 3) as u64;
        if nv == 0 || nt == 0 || geo.len() as u64 != nv || geo_count == 0 {
            return Err("displace: empty or mismatched input".into());
        }
        all_below(indices, nv as u32, "displace index")?;
        all_below(geo, geo_count, "displace point")?;
        let (v_bytes, i_bytes, g_bytes) = (nv * V_STRIDE as u64 * 4, nt * 12, nv * 4);
        ensure(ctx, &mut self.out_v, v_bytes, false)?;
        ensure(ctx, &mut self.out_i, i_bytes, false)?;
        ensure(ctx, &mut self.out_g, g_bytes, false)?;
        let acc_bytes = geo_count as u64 * ACC_DISP_STRIDE * 4;
        ensure(ctx, &mut self.acc, acc_bytes, false)?;
        ensure(ctx, &mut self.readback, v_bytes + i_bytes + g_bytes, true)?;
        let (hw, hh) = match height {
            Some(px)
                if d.height_w > 0 && d.height_h > 0 && px.len() as u64 >= d.height_w as u64 * d.height_h as u64 =>
            {
                let len = d.height_w as u64 * d.height_h as u64;
                if d.height_key == 0
                    || d.height_key != self.height_key
                    || self.height_len != len
                    || self.height.is_none()
                {
                    if let Some(old) = self.height.take() {
                        old.destroy(ctx);
                    }
                    self.height = Some(GpuBuffer::new_device_from_bytes(
                        ctx,
                        bytemuck::cast_slice(&px[..len as usize]),
                        vk::BufferUsageFlags::STORAGE_BUFFER,
                        false,
                    )?);
                    self.height_key = d.height_key;
                    self.height_len = len;
                }
                (d.height_w, d.height_h)
            }
            _ => (0, 0),
        };
        let mut p = [0u32; P_WORDS];
        p[P_D_SCALE] = d.scale.to_bits();
        p[P_D_MID] = d.mid.to_bits();
        p[P_D_EACH] = u32::from(d.per_vertex != 0 && hw as u64 * hh as u64 == nv);
        p[P_D_W] = hw;
        p[P_D_H] = hh;
        self.write_params(&p);
        self.bind(ctx, None);
        {
            let rb = self.readback.as_ref().unwrap();
            unsafe {
                let base = rb.mapped;
                std::ptr::copy_nonoverlapping(verts.as_ptr() as *const u8, base, v_bytes as usize);
                std::ptr::copy_nonoverlapping(
                    indices.as_ptr() as *const u8,
                    base.add(v_bytes as usize),
                    i_bytes as usize,
                );
                std::ptr::copy_nonoverlapping(
                    geo.as_ptr() as *const u8,
                    base.add((v_bytes + i_bytes) as usize),
                    g_bytes as usize,
                );
            }
        }
        let (nv32, nt32) = (nv as u32, nt as u32);
        ctx.submit_one_shot(|cmd| unsafe {
            let rb = self.readback.as_ref().unwrap().buffer;
            let ov = self.out_v.as_ref().unwrap().buffer;
            ctx.device.cmd_copy_buffer(cmd, rb, ov, &[vk::BufferCopy::default().size(v_bytes)]);
            ctx.device.cmd_copy_buffer(
                cmd,
                rb,
                self.out_i.as_ref().unwrap().buffer,
                &[vk::BufferCopy::default().src_offset(v_bytes).size(i_bytes)],
            );
            ctx.device.cmd_copy_buffer(
                cmd,
                rb,
                self.out_g.as_ref().unwrap().buffer,
                &[vk::BufferCopy::default().src_offset(v_bytes + i_bytes).size(g_bytes)],
            );
            ctx.device.cmd_fill_buffer(cmd, self.acc.as_ref().unwrap().buffer, 0, acc_bytes, 0);
            cc(ctx, cmd);
            self.dispatch(ctx, cmd, K_DISP_ACCUM, nt32, 0, 0, 0, 0.0);
            cc(ctx, cmd);
            self.dispatch(ctx, cmd, K_DISP_APPLY, nv32, 0, 0, 0, 0.0);
            cc(ctx, cmd);
            self.dispatch(ctx, cmd, K_DISP_NORMAL_ACCUM, nt32, 0, 0, 0, 0.0);
            cc(ctx, cmd);
            self.dispatch(ctx, cmd, K_DISP_NORMAL_FINAL, nv32, 0, 0, 0, 0.0);
            to_host(ctx, cmd);
            ctx.device.cmd_copy_buffer(cmd, ov, rb, &[vk::BufferCopy::default().size(v_bytes)]);
            to_host(ctx, cmd);
        })?;
        unsafe {
            std::ptr::copy_nonoverlapping(
                self.readback.as_ref().unwrap().mapped as *const u8,
                verts.as_mut_ptr() as *mut u8,
                v_bytes as usize,
            );
        }
        Ok(())
    }
}

// ---- FFI (hydra mesh.cpp / renderPass.cpp; declared in rostrum_rt_ffi.h) ----

fn guard<T>(name: &str, fallback: T, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => {
            eprintln!("[rostrum-rt] PANIC in {name} (caught at the FFI boundary; CPU subdivision instead)");
            fallback
        }
    }
}

/// The renderer's dicer (`RtRenderer::subdiv_gpu`), made on first use; None when it cannot run (the caller falls back
/// to the CPU). Takes the renderer's fields apart so the caller keeps `ctx` beside the dicer.
fn dicer<'a>(ctx: &VkContext, slot: &'a mut Option<SubdivGpu>, failed: &mut bool) -> Option<&'a mut SubdivGpu> {
    if ctx.is_lost() {
        return None;
    }
    if slot.is_none() && !*failed {
        match SubdivGpu::new(ctx) {
            Ok(s) => *slot = Some(s),
            Err(e) => {
                eprintln!("[rostrum-rt] GPU subdivision unavailable ({e}): CPU dicing");
                *failed = true;
            }
        }
    }
    slot.as_mut()
}

fn report(what: &str, e: &str) {
    eprintln!("[rostrum-rt] GPU subdivision {what} failed ({e}): CPU instead");
}

/// 1 when the GPU dicer can run on this renderer (made now if it was not yet).
#[no_mangle]
pub unsafe extern "C" fn rt_subdiv_gpu_available(ptr: *mut RtRenderer) -> i32 {
    guard("rt_subdiv_gpu_available", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let r = &mut *ptr;
        dicer(&r.ctx, &mut r.subdiv_gpu, &mut r.subdiv_gpu_failed).is_some() as i32
    })
}

/// 1 when the refined cage `key` is held (no upload needed).
#[no_mangle]
pub unsafe extern "C" fn rt_subdiv_gpu_has_cage(ptr: *mut RtRenderer, key: u64) -> i32 {
    guard("rt_subdiv_gpu_has_cage", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let r = &mut *ptr;
        dicer(&r.ctx, &mut r.subdiv_gpu, &mut r.subdiv_gpu_failed).is_some_and(|s| s.has_cage(key)) as i32
    })
}

/// Uploads a refined cage under `key` (replacing one of the same key). 1 = held.
#[no_mangle]
pub unsafe extern "C" fn rt_subdiv_gpu_set_cage(
    ptr: *mut RtRenderer,
    key: u64,
    desc: *const RtSubdivGpuCageDesc,
) -> i32 {
    guard("rt_subdiv_gpu_set_cage", 0, || {
        if ptr.is_null() || desc.is_null() {
            return 0;
        }
        let d = &*desc;
        if d.words.is_null() || d.values.is_null() || d.word_count == 0 || d.value_count == 0 {
            return 0;
        }
        let words = std::slice::from_raw_parts(d.words, d.word_count as usize);
        let values = std::slice::from_raw_parts(d.values, d.value_count as usize);
        let r = &mut *ptr;
        let Some(s) = dicer(&r.ctx, &mut r.subdiv_gpu, &mut r.subdiv_gpu_failed) else { return 0 };
        match s.set_cage(&r.ctx, key, d, words, values) {
            Ok(()) => 1,
            Err(e) => {
                report("cage upload", &e);
                0
            }
        }
    })
}

/// Dices cage `key` for one camera. 1 = done: `out` holds the sizes; fetch the arrays with rt_subdiv_gpu_take.
#[no_mangle]
pub unsafe extern "C" fn rt_subdiv_gpu_dice(
    ptr: *mut RtRenderer,
    key: u64,
    desc: *const RtSubdivGpuDiceDesc,
    out: *mut RtSubdivGpuDiceResult,
) -> i32 {
    guard("rt_subdiv_gpu_dice", 0, || {
        if ptr.is_null() || desc.is_null() || out.is_null() {
            return 0;
        }
        let r = &mut *ptr;
        let Some(s) = dicer(&r.ctx, &mut r.subdiv_gpu, &mut r.subdiv_gpu_failed) else { return 0 };
        match s.dice(&r.ctx, key, &*desc) {
            Ok(res) => {
                *out = res;
                1
            }
            Err(e) => {
                report("dicing", &e);
                0
            }
        }
    })
}

/// The last dicing's arrays (sizes from rt_subdiv_gpu_dice): verts = 12 floats per vertex (position, normal, tangent
/// xyz + sign, uv), indices = 3 per triangle, face_of_tri = 1 per triangle, geo_of_vertex = 1 per vertex, place_of_vertex
/// = 3 per vertex (a refined face it is on, u and v there as bits). 1 = copied.
#[no_mangle]
pub unsafe extern "C" fn rt_subdiv_gpu_take(
    ptr: *mut RtRenderer,
    verts: *mut f32,
    indices: *mut u32,
    face_of_tri: *mut u32,
    geo_of_vertex: *mut u32,
    place_of_vertex: *mut u32,
    vertex_count: u32,
    triangle_count: u32,
) -> i32 {
    guard("rt_subdiv_gpu_take", 0, || {
        let missing = verts.is_null() || indices.is_null() || face_of_tri.is_null() || geo_of_vertex.is_null();
        if ptr.is_null() || missing || place_of_vertex.is_null() {
            return 0;
        }
        let (nv, nt) = (vertex_count as usize, triangle_count as usize);
        let r = &mut *ptr;
        let Some(s) = r.subdiv_gpu.as_mut() else { return 0 };
        let v = std::slice::from_raw_parts_mut(verts, nv * V_STRIDE);
        let i = std::slice::from_raw_parts_mut(indices, nt * 3);
        let f = std::slice::from_raw_parts_mut(face_of_tri, nt);
        let g = std::slice::from_raw_parts_mut(geo_of_vertex, nv);
        let p = std::slice::from_raw_parts_mut(place_of_vertex, nv * 3);
        match s.take(v, i, f, g, p) {
            Ok(()) => 1,
            Err(e) => {
                report("readback", &e);
                0
            }
        }
    })
}

/// Displaces a dicing in place on the GPU (welded by geo_of_vertex: watertight). verts: 12 floats per vertex, as
/// rt_subdiv_gpu_take gives them. 1 = done; 0 = verts untouched (displace on the CPU).
#[no_mangle]
pub unsafe extern "C" fn rt_subdiv_gpu_displace(
    ptr: *mut RtRenderer,
    verts: *mut f32,
    vertex_count: u32,
    indices: *const u32,
    index_count: u32,
    geo_of_vertex: *const u32,
    geo_count: u32,
    desc: *const RtSubdivGpuDisplaceDesc,
) -> i32 {
    guard("rt_subdiv_gpu_displace", 0, || {
        if ptr.is_null() || verts.is_null() || indices.is_null() || geo_of_vertex.is_null() || desc.is_null() {
            return 0;
        }
        let d = &*desc;
        let v = std::slice::from_raw_parts_mut(verts, vertex_count as usize * V_STRIDE);
        let i = std::slice::from_raw_parts(indices, index_count as usize);
        let g = std::slice::from_raw_parts(geo_of_vertex, vertex_count as usize);
        let height = if d.height.is_null() || d.height_w == 0 || d.height_h == 0 {
            None
        } else {
            Some(std::slice::from_raw_parts(d.height, d.height_w as usize * d.height_h as usize))
        };
        let r = &mut *ptr;
        let Some(s) = dicer(&r.ctx, &mut r.subdiv_gpu, &mut r.subdiv_gpu_failed) else { return 0 };
        // the GPU writes into a copy first: a failure leaves the caller's vertices as they were
        let mut work = v.to_vec();
        match s.displace(&r.ctx, &mut work, i, g, geo_count, d, height) {
            Ok(()) => {
                v.copy_from_slice(&work);
                1
            }
            Err(e) => {
                report("displacement", &e);
                0
            }
        }
    })
}
