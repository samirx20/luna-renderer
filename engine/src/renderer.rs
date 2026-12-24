use ash::vk;
use glam::{Mat3, Mat4, Vec3, Vec4};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

use crate::accel::{no_instance, Blas, BlasInput, Tlas};
use crate::clay_tree::ClayTree;
use crate::two_sizes::{Turn, TwoSizes};
use crate::frame_images::{FrameTargets, Img, DLSS, HELD_STILL, HISTORY, LIVE, RASTER_PICTURES_LET_GO, TRACED, UNSHADOWED_PICTURES_LET_GO};
use crate::mem::{changed_runs, put_table, GpuBuffer, GpuImage};
use crate::oidn::OidnDenoiser;
use crate::outline::{OutlineAsk, OutlineKey, OutlineMark, OutlineOut};
use crate::kernel_bank::{KernelBank, Maker, Wait};
use crate::light_tables::Table;
use crate::pipeline_cache::{shader_set_hash, KernelFiles, PersistentPipelineCache};
use crate::raster::{
    accel_policy, env_key, gl_to_vk_depth_remap, map_pick_elements, pick_frame_plan, pick_size_guard, plan_passes,
    raster_mode_for, ribbon_vertex_count, triangle_world_normal, AccelPolicy, DrawKind,
    GpuRasterDecal, HiddenPlace, PickFrame, RasterBindings, RasterCam, RasterDraw, RasterFrame, RasterOptions,
    RasterState, RasterUniforms, ViewMode, ENV_PREFILTERED, ENV_SHOW_DOME, FLAG_HAS_MASK,
    HOST_FLAGS, MAX_RASTER_LIGHTS, OBJECT_TAG_HAIR, PICK_ID_MASK,
};
use crate::live_times::{LiveTimes, Pass};
use crate::raster_pipes::{drawn_as, needed, stand_in_plan, Drawn, RasterPipe};
use crate::curves::GpuCurveSegment;
use crate::held::Held;
use crate::scene_geometry::{
    lies, number_ids, room_for, same_bytes, shown_items, stamp_of_bytes, too_loose, BlasKey, Change, MaskRun, MeshRange, Move, Room, Scene, SceneGeometry,
    Stamps, Stream, Want, SHOWN_OBJECT, STREAMS,
};
use crate::strand_ride::{At, Ride, StrandRider};
use crate::strand_rows::{unpack, Groom, Row, Rows};
use crate::textures::{create_linear_sampler, GpuTexture};
use crate::trace_kernels;
use crate::types::*;
use crate::vk_ctx::{CmdRing, GpuTimestamps, TsStage, VkContext};

mod rigs;
mod still;
#[cfg(test)]
mod away_test;
#[cfg(test)]
mod live_test;

#[path = "dome_alias.rs"]
pub mod dome_alias;

/// CameraUniforms.aovFlags.x bits 8..31 carrying the XPU sample base (24 bits: bases past 16.7 M samples clamp).
pub fn xpu_sample_base_bits(base: u32) -> u32 {
    base.min(0x00FF_FFFF) << 8
}

/// Wave 8 (ATELIER #1): csWfResolve's push p1 adaptive-sampling bits from the shot's noise threshold and min samples
/// (Cycles' adaptive_threshold / adaptive_min_samples). Bits 3..15 = min samples (0 = automatic, clamped to 8191),
/// bits 16..31 = the threshold as f16 (a positive threshold only; 0 = the shader's default 0.01), and bit 2 (no early
/// out: every pixel takes every sample) when the threshold is 0 or less, as Cycles' use_adaptive_sampling = false.
pub fn wf_adaptive_push_bits(noise_threshold: f32, min_samples: u32) -> u32 {
    let min_bits = min_samples.min(0x1FFF) << 3;
    if !(noise_threshold > 0.0) {
        return 4 | min_bits;
    }
    let t = noise_threshold.clamp(1e-4, 1.0);
    let h = half::f16::from_f32(t).to_bits() as u32;
    min_bits | (h << 16)
}

/// caustics_vcm.slang `CV_BIND_PARAMS` in Luna's one descriptor set (wavefront.slang includes it for MNEE).
pub const CAUSTIC_BIND_PARAMS: u32 = 72;
/// Wave 24: bsdf.slang gGgxAlb, the GGX directional-albedo split-sum table (512 x float2), once per renderer.
pub const GGX_ALB_BIND: u32 = 54;
/// Wave 24: common.slang gWfAcc, the cold half of the wavefront path state (gWfRay, the hot half, is binding 35).
pub const WF_ACC_STATE_BIND: u32 = 55;
/// decal_pt.slang gPtDecals: the projected decals the path tracer lays over each surface hit's base colour
/// (raster.rs GpuRasterDecal, 112 bytes each; the count rides in gCam.clipParams.z, 0 = none).
pub const PT_DECALS_BIND: u32 = 56;
/// composite.slang gTaaHistA / gTaaHistB: the viewport TAA resolve's ping-pong history (past temporal_denoise.slang's
/// own 56..66, which live in its separate layout)
pub const VP_TAA_BIND_A: u32 = 67;
pub const VP_TAA_BIND_B: u32 = 68;
/// gbuf_material.slang gGbufExtra (RGBA32UI): the viewport G-buffer's tangent, coat normal, specular tint,
/// geometric normal, SSS weight, anisotropy, diffuse roughness and hair / thin-walled flags
pub const VP_GBUF_EXTRA_BIND: u32 = 69;
/// Luna Rank 12: spectral.slang gSpecTable, the spectral upsampling + film table (spectral.rs spectral_table), made
/// at the first `rostrum:rt:spectral` render and kept.
pub const SPECTRAL_BIND: u32 = 70;
/// Luna (e): wavefront.slang gWfShadowSpec, a spectral final's shadow rays' side records (their light at the path's
/// four wavelengths + the hero's sample, WF_SHADOW_SPEC_BYTES each, indexed by the shadow queue slot). Held only while
/// spectral finals run (the dummy buffer otherwise): RGB shadow rays stay WF_SHADOW_BYTES.
pub const WF_SHADOW_SPEC_BIND: u32 = 71;
/// Luna M5 Slice B: common.slang's gTexFeedback (per bindless texture, the finest mip any lookup asked for since the
/// last tick, `InterlockedMin`, cleared to `sparse_tex::FEEDBACK_NONE`).
pub const TEX_FEEDBACK_BIND: u32 = 52;
/// Luna M5 Slice B: common.slang's gTexResidency: `[0]` = slots N (0 = streaming off, the zeroed dummy buffer),
/// `[1 + t]` = finest resident mip of bindless texture `t` (0 for a texture that is not streamed).
pub const TEX_RESIDENCY_BIND: u32 = 53;
/// Luna M5 Slice C: nanovdb_hdda.slang's gNvdbBuf (the NanoVDB byte stream of every NanoVDB volume, as u32 words).
pub const NVDB_BIND: u32 = 80;
/// Luna M5 Slice D: caustics_vcm.slang's photon map buffers (gCvPhotons / gCvHeads / gCvCounters / gCvLightCdf).
pub const CAUSTIC_BIND_PHOTONS: u32 = 73;
pub const CAUSTIC_BIND_HEADS: u32 = 74;
pub const CAUSTIC_BIND_COUNTERS: u32 = 75;
pub const CAUSTIC_BIND_LIGHT_CDF: u32 = 76;
/// Smallest photon map: 512k stored photons (32 B each) + as many hash heads (4 B) = 18 MB, a 4 GB GPU's share.
pub const CAUSTIC_PHOTON_CAPACITY: u32 = 512 * 1024;
/// Share of the card's VRAM the photon map is sized to: 1 / 128 (a power of two of photons at most that).
pub const CAUSTIC_VRAM_SHARE_DEN: u64 = 128;
/// Bytes one photon slot costs: the photon (32 B) and its hash head (4 B; the head table has one per photon).
pub const CAUSTIC_BYTES_PER_PHOTON: u64 = 36;
/// One dispatch row of the photon clear / trace kernels: 65,535 groups of 64 (the smallest `maxComputeWorkGroupCount`
/// a device may report); larger maps dispatch more rows (caustics_vcm.slang CV_DISPATCH_ROW).
const CAUSTIC_DISPATCH_ROW_GROUPS: u32 = 65_535;

/// Photon map capacity (stored photons = hash heads, a power of two) on a card of `total_vram` bytes whose storage
/// buffers may cover `max_storage_buffer_range` bytes: 1/128 of the VRAM in 36-byte slots, rounded down to a power of
/// two, never past one storage buffer of photons, never under CAUSTIC_PHOTON_CAPACITY. 4 GB: 512k; 24 GB: 4M;
/// 80 GB: 16M; 400 GB: 64M. Each pass emits half of it (caustic_photons_per_pass).
pub fn caustic_photon_capacity(total_vram: u64, max_storage_buffer_range: u64) -> u32 {
    let want = (total_vram / CAUSTIC_VRAM_SHARE_DEN / CAUSTIC_BYTES_PER_PHOTON)
        .min(max_storage_buffer_range / 32)
        .min(1 << 31);
    let pow2 = if want == 0 { 0 } else { 1u64 << (63 - want.leading_zeros()) };
    pow2.max(CAUSTIC_PHOTON_CAPACITY as u64) as u32
}

/// Photons emitted per pass (one csCausticPhotonTrace thread each): half the map, room for chains that deposit twice.
pub fn caustic_photons_per_pass(capacity: u32) -> u32 {
    (capacity / 2).max(1)
}

/// Dispatches `threads` threads of a 64-wide photon kernel: one row of up to 65,535 groups, more rows past it.
fn caustic_dispatch(device: &ash::Device, cmd: vk::CommandBuffer, threads: u32) {
    let groups = threads.div_ceil(64).max(1);
    let x = groups.min(CAUSTIC_DISPATCH_ROW_GROUPS);
    unsafe { device.cmd_dispatch(cmd, x, groups.div_ceil(CAUSTIC_DISPATCH_ROW_GROUPS), 1) };
}
/// gCvCounters (caustics_vcm.slang CV_CTR_COUNT uints): stored / dropped / emitted / reserved + the Wave 24 stored-photon
/// box (min xyz, max xyz) the gather rejects far points against.
pub const CAUSTIC_COUNTERS_BYTES: u64 = 10 * 4;
/// Wave 24: samples per pixel between two SPPM photon passes (a fresh map at every 16 spp, not every 8-spp round:
/// still 16 passes at 256 spp, half the photon tracing).
pub const CAUSTIC_RETRACE_SPP: u32 = 16;
/// Initial gather radius as a fraction of the scene's bounding-sphere radius (shrinks per pass, SPPM alpha 0.7).
pub const CAUSTIC_RADIUS_FRACTION: f32 = 0.003;
const CV_FLAG_MNEE_PARTITION: u32 = 1;
const CV_FLAG_LIGHT_CDF: u32 = 2;
/// Textures at least this many texels on their longer side stream through the sparse pool (when it exists).
pub const SPARSE_STREAM_MIN_SIDE: u32 = 2048;
/// Longest side of a streamed texture's ordinary copy: the raster viewport samples it (its pipeline has no
/// residency clamp), the path tracer samples the sparse image.
pub const SPARSE_PREVIEW_SIDE: u32 = 1024;

/// composite.slang CompPush.taa for the interactive frame `frame_index` (0 = history just reset): the resolve is on;
/// frames alternate which history image they read (bit 1) and write (the other); the history is read only after
/// the first frame wrote one (bit 2).
pub fn viewport_taa_flags(frame_index: u32) -> u32 {
    let read_b = (frame_index & 1) == 1;
    1 | (u32::from(read_b) << 1) | (u32::from(frame_index > 0) << 2)
}

/// indirect_gi.slang csHashCacheResolve's workgroups: one 64-wide group per 64 radiance-cache cells.
pub const HASH_RESOLVE_GROUP: u32 = 64;
pub fn hash_resolve_groups() -> u32 {
    (HASH_TABLE_SIZE as u32).div_ceil(HASH_RESOLVE_GROUP)
}

/// Slice E: the samples slice `k` of `n` renders of a `total`-sample render (the first `total % n` slices take one
/// more): every sample is rendered once.
pub fn slice_spp(total: u32, n: u32, k: u32) -> u32 {
    let n = n.max(1);
    total / n + u32::from(k < total % n)
}

/// LUNA-NEXT rank 6: the most time slices a render takes (rt_set_motion_slices). Each slice is one shutter time for
/// all its samples, so more slices = smoother blur; a render never takes more slices than samples.
pub const MOTION_SLICES_MAX: u32 = 4096;

/// LUNA-NEXT rank 6: shutter time (0..1) of slice `k` of `n` in the `round`-th sliced render of one accumulation:
/// stratum k, at its centre in the first render (round 0) and rotated by the golden ratio in every later one
/// (Cranley-Patterson), so an accumulation of sliced renders fills the shutter instead of repeating `n` instants.
pub fn slice_time(k: u32, n: u32, round: u32) -> f32 {
    let n = n.max(1);
    let j = (0.5 + round as f64 * 0.618_033_988_749_894_9).fract();
    ((k.min(n - 1) as f64 + j) / n as f64) as f32
}

/// LUNA-NEXT rank 6: the samples per pixel a wavefront render chooses by (light split, path guiding): the whole
/// sliced render's (`motion_render`) for a time slice, its own for anything else and for the 1-spp texture prepass.
pub fn render_decide_spp(total_spp: u32, motion_render: Option<u32>, prepass: bool) -> u32 {
    match motion_render {
        Some(r) if !prepass => r.max(total_spp),
        _ => total_spp,
    }
}

/// LUNA-NEXT rank 6: a guided time slice continues the table of the slices before it (not the first: its reset
/// starts the table, as a final's Init does) while nothing else used or replaced the table (`live`).
pub fn slice_guide_continues(slice_guiding: bool, reset_accum: bool, live: bool) -> bool {
    slice_guiding && !reset_accum && live
}

/// LUNA-NEXT rank 6: whether a time slice of `slice_spp` fits the guide at its end: once the samples since the last
/// fit reach a final's fit interval (WF_ROUND_SPP), so a render in many small slices fits as often as one unsliced.
pub fn slice_guide_fit_due(since_fit: u32, slice_spp: u32) -> bool {
    since_fit.saturating_add(slice_spp) >= WF_ROUND_SPP
}

/// Slice E: whether gInstances (now `current` bytes, None = none) takes `need` bytes in place. In-engine motion blur
/// is time slices on every device: Luna traces with ray queries, and VK_NV_ray_tracing_motion_blur moves rays in
/// time only in ray-tracing pipelines (traceRayMotionNV), so its motion TLAS (accel.rs Tlas::build_motion) can't
/// serve the wavefront kernels.
pub fn instance_buf_reusable(current: Option<u64>, need: u64) -> bool {
    current.is_some_and(|c| need > 0 && need <= c)
}

/// Whether a `w` x `h` texture goes through the sparse pool (where the device has one): at least
/// SPARSE_STREAM_MIN_SIDE on its larger side and within the device's largest image (a bigger one is halved to fit
/// first, as the ordinary upload does).
pub fn streams_texture(w: u32, h: u32, max_image_side: u32) -> bool {
    let side = w.max(h);
    side >= SPARSE_STREAM_MIN_SIDE && side <= max_image_side
}

/// A bindless texture streamed through the sparse pool: its pool id and every level, encoded, for re-uploads after
/// an eviction (the pool frees a level's pages; its texels must come from here when it is asked for again). The
/// levels wait in the renderer's `level_store` (LUNA-NEXT rank 4): RAM up to its budget, the rest in its spill file.
pub struct SparseTexSrc {
    pub id: crate::sparse_tex::TextureId,
    pub levels: crate::level_store::StoredLevels,
}
/// LUNA-NEXT rank 4: where each tiled texture's request cells sit in gTexFeedback / gTexResidency past the `n`
/// bindless slots (common.slang sampleSparseTex): `tiled` = (bindless index, pool id, cells across / down) in index
/// order; each gets a header word then its cells, at an offset (words past the slots) handed back with it.
pub fn sparse_cell_layout(
    tiled: &[(u32, crate::sparse_tex::TextureId, (u32, u32))],
) -> Vec<(u32, crate::sparse_tex::TextureId, (u32, u32), u32)> {
    let mut at = 0u32;
    tiled
        .iter()
        .map(|&(t, id, g)| {
            let here = at;
            at += 1 + g.0 * g.1;
            (t, id, g, here)
        })
        .collect()
}

/// Flag of a gTexResidency slot word: the texture is tiled; the low 31 bits are its cells' offset past the slots.
pub const TEX_RESIDENCY_TILED: u32 = 0x8000_0000;

/// A tiled texture's words in the gTexResidency `table` (word 0 = `n` slots): its slot word (flag | offset), its header
/// (cells across << 16 | down) and per cell the finest level a lookup there may sample (`res`, row-major).
pub fn write_cell_residency(table: &mut [u32], n: u32, t: u32, g: (u32, u32), at: u32, res: &[u32]) {
    if let Some(e) = table.get_mut(1 + t as usize) {
        *e = TEX_RESIDENCY_TILED | at;
    }
    let head = (1 + n + at) as usize;
    if let Some(h) = table.get_mut(head) {
        *h = (g.0 << 16) | g.1;
    }
    for (i, &r) in res.iter().enumerate().take((g.0 * g.1) as usize) {
        if let Some(c) = table.get_mut(head + 1 + i) {
            *c = r;
        }
    }
}

/// `CvParams`: five 16-byte vectors (sceneCenterRadius, gather, mnee, counts, control), then LUNA-NEXT rank 8's
/// specular manifold sampling words (sms, smsCasters: sms.rs).
pub const CAUSTIC_PARAMS_BYTES: u64 = (crate::sms::SMS_PARAMS_OFFSET + crate::sms::SMS_WORDS * 4) as u64;

const SPV_GBUFFER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/gbuffer.spv"));
const SPV_RESTIR_DI_INIT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/restir_di_initial.spv"));
const SPV_RESTIR_DI_TEMP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/restir_di_temporal.spv"));
const SPV_RESTIR_DI_SPAT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/restir_di_spatial.spv"));
/// Idle-refine viewport denoise starts at this many accumulated samples (Blender's viewport
/// denoiser "start sample" range is 1..; 16 keeps OIDN from smearing a too-noisy picture).
const IDLE_DN_START: u32 = 16;
/// The live viewport's DLSS-RR trace: bounces per path (1 spp a frame; DLSS-RR accumulates over time).
const VIEWPORT_DLSS_BOUNCES: u32 = 4;
const SPV_INDIRECT_GI: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/indirect_gi.spv"));
const SPV_HASH_CACHE_RESOLVE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hash_cache_resolve.spv"));
const SPV_RESTIR_GI_TEMP: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/restir_gi_temporal.spv"));
const SPV_RESTIR_GI_SPAT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/restir_gi_spatial.spv"));
const SPV_SVGF_TEMPORAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/svgf_temporal.spv"));
const SPV_SVGF_ATROUS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/svgf_atrous.spv"));
const SPV_COMPOSITE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/composite.spv"));
const SPV_OIDN_PACK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oidn_pack.spv"));
const SPV_OIDN_UNPACK: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oidn_unpack.spv"));
const SPV_WF_REFILL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_refill.spv"));
const SPV_WF_RESOLVE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_resolve.spv"));
const SPV_WF_INTERSECT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_intersect.spv"));
const SPV_WF_INTERSECT_MEDIA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_intersect_media.spv"));
const SPV_WF_INTERSECT_OPAQUE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_intersect_opaque.spv"));
const SPV_WF_INTERSECT_AOV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_intersect_aov.spv"));
const SPV_WF_SHADE_CORE_AOV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_core_aov.spv"));
const SPV_WF_SHADE_EXT_AOV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_ext_aov.spv"));
const SPV_WF_SHADE_SIMPLE_AOV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_simple_aov.spv"));
const SPV_WF_SHADE_SVM_AOV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_aov.spv"));
// Wave 24: AOV renders' lean kernels (no fog / volumes in intersect and the fused shadow queue; SVM without hair / bevel)
const SPV_WF_INTERSECT_AOV_NOMEDIA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_intersect_aov_nomedia.spv"));
const SPV_WF_SHADOW_AOV_LEAN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_aov_lean.spv"));
const SPV_WF_SHADOW_AOV_LEAN_AF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_aov_lean_af.spv"));
const SPV_WF_SHADE_SVM_SSS8_AOV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_sss8_aov.spv"));
const SPV_WF_SHADE_SVM_SSS_AOV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_sss_aov.spv"));
const SPV_WF_SHADOW_MEDIA: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_media.spv"));
const SPV_WF_SHADOW_MEDIA_AF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_media_af.spv"));
const SPV_WF_SHADOW_AOV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_aov.spv"));
const SPV_WF_SHADOW_AOV_AF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_aov_af.spv"));
const SPV_WF_EXIT_AOV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_exit_aov.spv"));
const SPV_WF_EXIT_AOV_AF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_exit_aov_af.spv"));
const SPV_WF_SHADE_CORE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_core.spv"));
// Wave 24: the core kernel without the caustic photon gather (bound while no photon map is live)
const SPV_WF_SHADE_CORE_NOC: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_core_noc.spv"));
const SPV_WF_SHADE_EXT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_ext.spv"));
const SPV_WF_SHADE_SVM_CORE8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_core8.spv"));
const SPV_WF_SHADE_SIMPLE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_simple.spv"));
const SPV_WF_SHADE_SVM_FAST: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_fast.spv"));
const SPV_WF_SHADE_SVM_FAST16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_fast16.spv"));
const SPV_WF_SHADE_SVM_FAST8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_fast8.spv"));
const SPV_WF_SHADE_SVM_SSS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_sss.spv"));
const SPV_WF_SHADE_SVM_SSS16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_sss16.spv"));
const SPV_WF_SHADE_SVM_SSS8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_sss8.spv"));
const SPV_WF_SHADE_SVM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm.spv"));
const SPV_WF_SHADE_SVM_HAIR16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_hair16.spv"));
const SPV_WF_SHADE_SVM_HAIR8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_hair8.spv"));
const SPV_WF_SHADOW: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow.spv"));
const SPV_WF_SHADOW_MNEE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_mnee.spv"));
const SPV_WF_SHADOW_OPAQUE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_opaque.spv"));
const SPV_WF_SHADOW_AF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_af.spv"));
const SPV_WF_SHADOW_MNEE_AF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_mnee_af.spv"));
const SPV_WF_SHADOW_OPAQUE_AF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_opaque_af.spv"));
const SPV_WF_EXIT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_exit.spv"));
const SPV_WF_EXIT_AF: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_exit_af.spv"));
const SPV_WF_SORT_COUNT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_sort_count.spv"));
const SPV_WF_SORT_PREFIX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_sort_prefix.spv"));
const SPV_WF_SORT_SCATTER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_sort_scatter.spv"));
const SPV_WF_MSORT_COUNT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_msort_count.spv"));
const SPV_WF_MSORT_PREFIX: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_msort_prefix.spv"));
const SPV_WF_MSORT_SCATTER: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_msort_scatter.spv"));
// Luna Rank 12 `rostrum:rt:spectral`: the four-wavelength intersect / shade kernels (spectral.slang)
const SPV_WF_INTERSECT_SPECTRAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_intersect_spectral.spv"));
const SPV_WF_INTERSECT_AOV_SPECTRAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_intersect_aov_spectral.spv"));
const SPV_WF_SHADE_SIMPLE_SPECTRAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_simple_spectral.spv"));
const SPV_WF_SHADE_SIMPLE_AOV_SPECTRAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_simple_aov_spectral.spv"));
const SPV_WF_SHADE_SVM_SPECTRAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_spectral.spv"));
const SPV_WF_SHADE_SVM_AOV_SPECTRAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shade_svm_aov_spectral.spv"));
// Luna (e): the spectral shadow kernels (the glass a shadow ray crosses, at its path's wavelengths)
const SPV_WF_SHADOW_SPECTRAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_spectral.spv"));
const SPV_WF_SHADOW_AOV_SPECTRAL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_shadow_aov_spectral.spv"));
const SPV_WF_GUIDE_RECORD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_guide_record.spv"));
const SPV_WF_GUIDE_FIT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/wf_guide_fit.spv"));
// Luna M5 Slice D: caustic photon map (caustics_vcm.slang part B)
const SPV_CAUSTIC_PHOTON_CLEAR: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/caustic_photon_clear.spv"));
const SPV_CAUSTIC_PHOTON_TRACE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/caustic_photon_trace.spv"));
const SPV_TEMPORAL_DENOISE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/temporal_denoise.spv"));
const SPV_TEMPORAL_GUIDES_STORE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/temporal_guides_store.spv"));

/// The path tracer's other compute pipelines (key, SPIR-V, entry), all on its ray-query pipeline layout.
const RT_EXTRA_PIPES: &[(&str, &[u8], &str)] = &[
    ("first_light", crate::first_light::SPV, "csFirstLight"),
    ("first_light_strands", crate::first_light::SPV_STRANDS, "csFirstLight"),
    ("caustic_photon_clear", SPV_CAUSTIC_PHOTON_CLEAR, "csCausticPhotonClear"),
    ("caustic_photon_trace", SPV_CAUSTIC_PHOTON_TRACE, "csCausticPhotonTrace"),
    ("gbuffer", SPV_GBUFFER, "csGBuffer"),
    ("restir_di_init", SPV_RESTIR_DI_INIT, "csRestirDiInitial"),
    ("restir_di_temp", SPV_RESTIR_DI_TEMP, "csRestirDiTemporal"),
    ("restir_di_spat", SPV_RESTIR_DI_SPAT, "csRestirDiSpatial"),
    ("indirect_gi", SPV_INDIRECT_GI, "csIndirectGi"),
    ("hash_cache_resolve", SPV_HASH_CACHE_RESOLVE, "csHashCacheResolve"),
    ("restir_gi_temp", SPV_RESTIR_GI_TEMP, "csRestirGiTemporal"),
    ("restir_gi_spat", SPV_RESTIR_GI_SPAT, "csRestirGiSpatial"),
    ("svgf_temporal", SPV_SVGF_TEMPORAL, "csSvgfTemporal"),
    ("svgf_atrous", SPV_SVGF_ATROUS, "csSvgfAtrous"),
    ("composite", SPV_COMPOSITE, "csComposite"),
    ("oidn_pack", SPV_OIDN_PACK, "csOidnPack"),
    ("oidn_unpack", SPV_OIDN_UNPACK, "csOidnUnpack"),
    ("wf_refill", SPV_WF_REFILL, "csWfRefill"),
    ("wf_resolve", SPV_WF_RESOLVE, "csWfResolve"),
    ("wf_intersect", SPV_WF_INTERSECT, "csWfIntersect"),
    ("wf_intersect_media", SPV_WF_INTERSECT_MEDIA, "csWfIntersect"),
    ("wf_intersect_opaque", SPV_WF_INTERSECT_OPAQUE, "csWfIntersect"),
    ("wf_intersect_aov", SPV_WF_INTERSECT_AOV, "csWfIntersect"),
    ("wf_shade_core_aov", SPV_WF_SHADE_CORE_AOV, "csWfShade"),
    ("wf_shade_ext_aov", SPV_WF_SHADE_EXT_AOV, "csWfShade"),
    ("wf_shade_simple_aov", SPV_WF_SHADE_SIMPLE_AOV, "csWfShade"),
    ("wf_shade_svm_aov", SPV_WF_SHADE_SVM_AOV, "csWfShade"),
    ("wf_intersect_aov_nomedia", SPV_WF_INTERSECT_AOV_NOMEDIA, "csWfIntersect"),
    ("wf_shadow_aov_lean", SPV_WF_SHADOW_AOV_LEAN, "csWfShadow"),
    ("wf_shadow_aov_lean_af", SPV_WF_SHADOW_AOV_LEAN_AF, "csWfShadow"),
    ("wf_shade_svm_sss8_aov", SPV_WF_SHADE_SVM_SSS8_AOV, "csWfShade"),
    ("wf_shade_svm_sss_aov", SPV_WF_SHADE_SVM_SSS_AOV, "csWfShade"),
    ("wf_shadow_media", SPV_WF_SHADOW_MEDIA, "csWfShadow"),
    ("wf_shadow_media_af", SPV_WF_SHADOW_MEDIA_AF, "csWfShadow"),
    ("wf_shadow_aov", SPV_WF_SHADOW_AOV, "csWfShadow"),
    ("wf_shadow_aov_af", SPV_WF_SHADOW_AOV_AF, "csWfShadow"),
    ("wf_exit_aov", SPV_WF_EXIT_AOV, "csWfExit"),
    ("wf_exit_aov_af", SPV_WF_EXIT_AOV_AF, "csWfExit"),
    ("wf_shade_core", SPV_WF_SHADE_CORE, "csWfShade"),
    ("wf_shade_core_noc", SPV_WF_SHADE_CORE_NOC, "csWfShade"),
    ("wf_shade_ext", SPV_WF_SHADE_EXT, "csWfShade"),
    ("wf_shade_svm_core8", SPV_WF_SHADE_SVM_CORE8, "csWfShade"),
    ("wf_shade_simple", SPV_WF_SHADE_SIMPLE, "csWfShade"),
    ("wf_shade_svm_fast", SPV_WF_SHADE_SVM_FAST, "csWfShade"),
    ("wf_shade_svm_fast16", SPV_WF_SHADE_SVM_FAST16, "csWfShade"),
    ("wf_shade_svm_fast8", SPV_WF_SHADE_SVM_FAST8, "csWfShade"),
    ("wf_shade_svm_sss", SPV_WF_SHADE_SVM_SSS, "csWfShade"),
    ("wf_shade_svm_sss16", SPV_WF_SHADE_SVM_SSS16, "csWfShade"),
    ("wf_shade_svm_sss8", SPV_WF_SHADE_SVM_SSS8, "csWfShade"),
    ("wf_shade_svm", SPV_WF_SHADE_SVM, "csWfShade"),
    ("wf_shade_svm_hair16", SPV_WF_SHADE_SVM_HAIR16, "csWfShade"),
    ("wf_shade_svm_hair8", SPV_WF_SHADE_SVM_HAIR8, "csWfShade"),
    ("wf_shadow", SPV_WF_SHADOW, "csWfShadow"),
    ("wf_shadow_mnee", SPV_WF_SHADOW_MNEE, "csWfShadow"),
    ("wf_shadow_opaque", SPV_WF_SHADOW_OPAQUE, "csWfShadow"),
    ("wf_shadow_af", SPV_WF_SHADOW_AF, "csWfShadow"),
    ("wf_shadow_mnee_af", SPV_WF_SHADOW_MNEE_AF, "csWfShadow"),
    ("wf_shadow_opaque_af", SPV_WF_SHADOW_OPAQUE_AF, "csWfShadow"),
    ("wf_exit", SPV_WF_EXIT, "csWfExit"),
    ("wf_exit_af", SPV_WF_EXIT_AF, "csWfExit"),
    ("wf_sort_count", SPV_WF_SORT_COUNT, "csWfSortCount"),
    ("wf_sort_prefix", SPV_WF_SORT_PREFIX, "csWfSortPrefix"),
    ("wf_sort_scatter", SPV_WF_SORT_SCATTER, "csWfSortScatter"),
    ("wf_msort_count", SPV_WF_MSORT_COUNT, "csWfMatSortCount"),
    ("wf_msort_prefix", SPV_WF_MSORT_PREFIX, "csWfMatSortPrefix"),
    ("wf_msort_scatter", SPV_WF_MSORT_SCATTER, "csWfMatSortScatter"),
    ("wf_intersect_spectral", SPV_WF_INTERSECT_SPECTRAL, "csWfIntersect"),
    ("wf_intersect_aov_spectral", SPV_WF_INTERSECT_AOV_SPECTRAL, "csWfIntersect"),
    ("wf_shade_simple_spectral", SPV_WF_SHADE_SIMPLE_SPECTRAL, "csWfShade"),
    ("wf_shade_simple_aov_spectral", SPV_WF_SHADE_SIMPLE_AOV_SPECTRAL, "csWfShade"),
    ("wf_shade_svm_spectral", SPV_WF_SHADE_SVM_SPECTRAL, "csWfShade"),
    ("wf_shade_svm_aov_spectral", SPV_WF_SHADE_SVM_AOV_SPECTRAL, "csWfShade"),
    ("wf_shadow_spectral", SPV_WF_SHADOW_SPECTRAL, "csWfShadow"),
    ("wf_shadow_aov_spectral", SPV_WF_SHADOW_AOV_SPECTRAL, "csWfShadow"),
    ("wf_guide_record", SPV_WF_GUIDE_RECORD, "csWfGuideRecord"),
    ("wf_guide_fit", SPV_WF_GUIDE_FIT, "csWfGuideFit"),
];

/// LUNA-NEXT rank 9: each RT_EXTRA_PIPES kernel built for a GPU without hardware ray tracing (build.rs `soft_*.spv`:
/// LUNA_SOFT_RT, RayQuery is soft_rt.slang's walk of the CWBVH buffer at binding 0). Same keys, same entry points.
const RT_EXTRA_SOFT: &[(&str, &[u8])] = &[
    ("first_light", include_bytes!(concat!(env!("OUT_DIR"), "/soft_first_light.spv"))),
    ("first_light_strands", include_bytes!(concat!(env!("OUT_DIR"), "/soft_first_light_strands.spv"))),
    ("caustic_photon_clear", include_bytes!(concat!(env!("OUT_DIR"), "/soft_caustic_photon_clear.spv"))),
    ("caustic_photon_trace", include_bytes!(concat!(env!("OUT_DIR"), "/soft_caustic_photon_trace.spv"))),
    ("gbuffer", include_bytes!(concat!(env!("OUT_DIR"), "/soft_gbuffer.spv"))),
    ("restir_di_init", include_bytes!(concat!(env!("OUT_DIR"), "/soft_restir_di_initial.spv"))),
    ("restir_di_temp", include_bytes!(concat!(env!("OUT_DIR"), "/soft_restir_di_temporal.spv"))),
    ("restir_di_spat", include_bytes!(concat!(env!("OUT_DIR"), "/soft_restir_di_spatial.spv"))),
    ("indirect_gi", include_bytes!(concat!(env!("OUT_DIR"), "/soft_indirect_gi.spv"))),
    ("restir_gi_temp", include_bytes!(concat!(env!("OUT_DIR"), "/soft_restir_gi_temporal.spv"))),
    ("restir_gi_spat", include_bytes!(concat!(env!("OUT_DIR"), "/soft_restir_gi_spatial.spv"))),
    ("svgf_temporal", include_bytes!(concat!(env!("OUT_DIR"), "/soft_svgf_temporal.spv"))),
    ("svgf_atrous", include_bytes!(concat!(env!("OUT_DIR"), "/soft_svgf_atrous.spv"))),
    ("composite", include_bytes!(concat!(env!("OUT_DIR"), "/soft_composite.spv"))),
    ("oidn_pack", include_bytes!(concat!(env!("OUT_DIR"), "/soft_oidn_pack.spv"))),
    ("oidn_unpack", include_bytes!(concat!(env!("OUT_DIR"), "/soft_oidn_unpack.spv"))),
    ("wf_refill", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_refill.spv"))),
    ("wf_resolve", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_resolve.spv"))),
    ("wf_intersect", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_intersect.spv"))),
    ("wf_intersect_media", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_intersect_media.spv"))),
    ("wf_intersect_opaque", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_intersect_opaque.spv"))),
    ("wf_intersect_aov", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_intersect_aov.spv"))),
    ("wf_shade_core_aov", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_core_aov.spv"))),
    ("wf_shade_ext_aov", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_ext_aov.spv"))),
    ("wf_shade_simple_aov", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_simple_aov.spv"))),
    ("wf_shade_svm_aov", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_aov.spv"))),
    ("wf_intersect_aov_nomedia", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_intersect_aov_nomedia.spv"))),
    ("wf_shadow_aov_lean", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow_aov_lean.spv"))),
    ("wf_shadow_aov_lean_af", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow_aov_lean_af.spv"))),
    ("wf_shade_svm_sss8_aov", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_sss8_aov.spv"))),
    ("wf_shade_svm_sss_aov", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_sss_aov.spv"))),
    ("wf_shadow_media", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow_media.spv"))),
    ("wf_shadow_media_af", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow_media_af.spv"))),
    ("wf_shadow_aov", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow_aov.spv"))),
    ("wf_shadow_aov_af", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow_aov_af.spv"))),
    ("wf_exit_aov", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_exit_aov.spv"))),
    ("wf_exit_aov_af", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_exit_aov_af.spv"))),
    ("wf_shade_core", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_core.spv"))),
    ("wf_shade_core_noc", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_core_noc.spv"))),
    ("wf_shade_ext", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_ext.spv"))),
    ("wf_shade_svm_core8", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_core8.spv"))),
    ("wf_shade_simple", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_simple.spv"))),
    ("wf_shade_svm_fast", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_fast.spv"))),
    ("wf_shade_svm_fast16", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_fast16.spv"))),
    ("wf_shade_svm_fast8", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_fast8.spv"))),
    ("wf_shade_svm_sss", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_sss.spv"))),
    ("wf_shade_svm_sss16", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_sss16.spv"))),
    ("wf_shade_svm_sss8", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_sss8.spv"))),
    ("wf_shade_svm", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm.spv"))),
    ("wf_shade_svm_hair16", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_hair16.spv"))),
    ("wf_shade_svm_hair8", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shade_svm_hair8.spv"))),
    ("wf_shadow", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow.spv"))),
    ("wf_shadow_mnee", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow_mnee.spv"))),
    ("wf_shadow_opaque", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow_opaque.spv"))),
    ("wf_shadow_af", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow_af.spv"))),
    ("wf_shadow_mnee_af", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow_mnee_af.spv"))),
    ("wf_shadow_opaque_af", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_shadow_opaque_af.spv"))),
    ("wf_exit", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_exit.spv"))),
    ("wf_exit_af", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_exit_af.spv"))),
    ("wf_sort_count", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_sort_count.spv"))),
    ("wf_sort_prefix", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_sort_prefix.spv"))),
    ("wf_sort_scatter", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_sort_scatter.spv"))),
    ("wf_msort_count", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_msort_count.spv"))),
    ("wf_msort_prefix", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_msort_prefix.spv"))),
    ("wf_msort_scatter", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_msort_scatter.spv"))),
    ("wf_guide_record", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_guide_record.spv"))),
    ("wf_guide_fit", include_bytes!(concat!(env!("OUT_DIR"), "/soft_wf_guide_fit.spv"))),
];

/// The soft build of RT_EXTRA_PIPES kernel `key`.
fn soft_spv(key: &str) -> Option<&'static [u8]> {
    RT_EXTRA_SOFT.iter().find(|e| e.0 == key).map(|e| e.1)
}

/// LUNA-NEXT rank 3: the wavefront.slang WF_P2_SER_* push bits for the shade queues (simple, extended, SVM, hair
/// SVM) that launch on the ray-tracing pipeline: intersect then writes those queues' args as raygen widths.
fn wf_ser_bits(on: [bool; 4]) -> u32 {
    let mut b = 0u32;
    for (i, &o) in on.iter().enumerate() {
        if o {
            b |= 1u32 << (18 + i);
        }
    }
    b
}

/// The stages the path tracer's descriptor set and push constants are visible to: compute, plus raygen when the SER
/// shade kernels can run (LUNA-NEXT rank 3; vk_ctx `hw_ser`: the ray-tracing pipeline feature is enabled then).
/// Every `cmd_push_constants` on `pipe_layout` passes exactly these.
pub fn wf_push_stages(ctx: &VkContext) -> vk::ShaderStageFlags {
    if ctx.hw_ser {
        vk::ShaderStageFlags::COMPUTE | vk::ShaderStageFlags::RAYGEN_KHR
    } else {
        vk::ShaderStageFlags::COMPUTE
    }
}

/// The RT_EXTRA_PIPES entry (key, SPIR-V, entry point) for `key`, if one is embedded.
fn rt_extra_pipe_entry(key: &str) -> Option<&'static (&'static str, &'static [u8], &'static str)> {
    RT_EXTRA_PIPES.iter().find(|e| e.0 == key)
}

/// A kernel's SER build has its compute key with this ending in the bank and on disk.
const SER_KEY: &str = "_ser";

/// `key`, or its `_af` build (native float atomics) where the device has them and one is embedded.
fn af_key(key: &str, af: bool) -> String {
    let of = format!("{key}_af");
    if af && rt_extra_pipe_entry(&of).is_some() {
        of
    } else {
        key.to_string()
    }
}

/// Every kernel worth making ahead on a device, first needed first (trace_kernels.rs), as this device takes them: a shade
/// kernel with a SER build only so where the device has SER (its queue never runs the compute one).
fn kernels_in_order(af: bool, ser: bool) -> Vec<String> {
    trace_kernels::ahead().map(|key| device_key(key, af, ser)).collect()
}

/// `ROSTRUM_RT_NO_PREWARM`: only what a picture waits for is compiled (a view kept from its picture by a kernel still asks for
/// that one: `live_kernels_there`).
fn no_prewarm() -> bool {
    std::env::var("ROSTRUM_RT_NO_PREWARM").is_ok_and(|v| !matches!(v.trim(), "" | "0"))
}

/// How long what only Rendered draws with, and is slow to make, outlives the view's leaving it.
const RENDERED_KEPT: std::time::Duration = std::time::Duration::from_secs(20);

/// The build of `key` a device runs, as the bank and the disk name it.
fn device_key(key: &str, af: bool, ser: bool) -> String {
    if ser && crate::ser::has_ser(key) {
        format!("{key}{SER_KEY}")
    } else {
        af_key(key, af)
    }
}

/// What a frame says when kernels it needs are still being compiled aside and it doesn't wait (`RtRenderer::no_wait`).
const KERNELS_PENDING: &str = "kernels still being compiled";

/// Makes the path tracer's kernels on the bank's workers, each through its own file of the disk cache.
pub struct KernelMaker {
    device: ash::Device,
    rt: Option<ash::khr::ray_tracing_pipeline::Device>,
    layout: vk::PipelineLayout,
    /// hardware ray tracing; else the kernels built over soft_rt.slang's walk (LUNA-NEXT rank 9)
    hardware: bool,
    files: KernelFiles,
}

impl Maker for KernelMaker {
    type Made = ComputePipeline;

    fn make(&self, key: &str) -> Result<ComputePipeline, String> {
        self.files.aside(key)?;
        let t = std::time::Instant::now();
        let made = self.files.with_cache(&self.device, key, |cache| {
            if let Some(of) = key.strip_suffix(SER_KEY) {
                let rt = self.rt.as_ref().ok_or("SER needs VK_KHR_ray_tracing_pipeline (vk_ctx hw_ser)")?;
                let spv = crate::ser::ser_spv(of).ok_or_else(|| format!("'{of}' has no SER build"))?;
                let (pipeline, module) = crate::ser::SerShadePipeline::compile(&self.device, rt, cache, self.layout, spv)?;
                return Ok(ComputePipeline { pipeline, module });
            }
            let &(k, hw_spv, entry) = rt_extra_pipe_entry(key).ok_or_else(|| format!("unknown compute pipeline '{key}'"))?;
            let spv = if self.hardware {
                hw_spv
            } else {
                soft_spv(k).ok_or_else(|| format!("compute pipeline '{key}' has no soft ray tracing build"))?
            };
            ComputePipeline::compile(&self.device, cache, self.layout, spv, entry)
        });
        // (a new build or driver only: read back, it takes milliseconds)
        if t.elapsed().as_secs_f64() > 1.0 {
            eprintln!("[rostrum-rt] kernel '{key}' compiled in {:.1} s", t.elapsed().as_secs_f64());
        }
        made
    }

    fn on_disk(&self, key: &str) -> bool {
        self.files.has(key)
    }

    fn discard(&self, made: ComputePipeline) {
        unsafe {
            self.device.destroy_pipeline(made.pipeline, None);
            self.device.destroy_shader_module(made.module, None);
        }
    }

    fn make_ahead(&self, key: &str) -> Result<Option<ComputePipeline>, String> {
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

#[derive(Clone)]
pub struct MeshCpu {
    /// its triangles, here until the card has them (`RtRenderer::let_meshes_go`): both here, or both away
    pub vertices: Held<GpuVertex>,
    pub indices: Held<u32>,
    /// while they are away: the stamp (scene_geometry.rs `Stamps`) of what the card has of them, but for the runs of a
    /// clay still queued (clay_mesh.rs)
    pub card: u64,
    pub material_id: u32,
    pub object_id: u32,
    pub display_color: [f32; 3],
    pub opaque: bool,
    pub ray_mask: u8,
    pub transforms: Vec<Mat4>,
    pub prev_transforms: Vec<Mat4>,
    /// Per-vertex clay mask shade (`primvars:rostrumMaskShade`, 1 = unmasked), same length as `vertices` or
    /// empty. Only the raster viewport reads it.
    pub mask_shade: Vec<f32>,
}

impl MeshCpu {
    /// Its triangles are on the card alone.
    pub fn away(&self) -> bool {
        self.vertices.away() || self.indices.away()
    }

    /// They are all zeros, and the card doesn't have them yet (`Held::zeros`).
    pub fn blank(&self) -> bool {
        self.vertices.blank() || self.indices.blank()
    }

    /// The card has them under `stamp`.
    pub fn let_go(&mut self, stamp: u64) {
        self.vertices.let_go();
        self.indices.let_go();
        self.card = stamp;
    }
}

/// GpuInstance.normal_row1[3]: raster.slang's per-instance flags (the path tracer ignores the rows' w).
/// `VkContext::submit_one_shot` with the work timed as one `stage` range when `ROSTRUM_RT_TIMESTAMPS=1`
/// (`ts` is Some). One-shot submits complete before returning, so they use timestamp region 0 and collect at once
/// (the wavefront ring has finished by then).
/// The wavefront kernels one render binds (render_wavefront_impl picks them from the scene's features).
#[derive(Clone, Copy)]
struct WfPipes {
    refill: vk::Pipeline,
    resolve: vk::Pipeline,
    sort_count: vk::Pipeline,
    sort_prefix: vk::Pipeline,
    sort_scatter: vk::Pipeline,
    /// M3 material-ID counting sort of the shade queues (stages 11..13)
    msort_count: vk::Pipeline,
    msort_prefix: vk::Pipeline,
    msort_scatter: vk::Pipeline,
    /// M4 path guiding: training samples into the table, then the per-cell vMF fit (guide.slang)
    guide_record: vk::Pipeline,
    guide_fit: vk::Pipeline,
    isect: vk::Pipeline,
    shade_simple: vk::Pipeline,
    shade_svm: vk::Pipeline,
    /// Wave 23: the extended kernel over the extended queue (`ext_split`; else unused)
    shade_ext: vk::Pipeline,
    /// Wave 23: the hair SVM kernel over the hair SVM queue (`svm_split`; else unused)
    shade_svm_hair: vk::Pipeline,
    /// LUNA-NEXT rank 3: each shade queue's SER launch (simple, extended, SVM, hair SVM), None = compute
    ser: [Option<crate::ser::SerLaunch>; 4],
    /// the fused shadow queue (every light, every bounce)
    shadow_u: vk::Pipeline,
    /// the MNEE queue (bounce-0 analytic lights, only with caustic glass)
    shadow_m: vk::Pipeline,
    exit: vk::Pipeline,
}

/// Everything render_wavefront_impl decided before recording its batches.
#[derive(Clone, Copy)]
struct WfBatchPlan {
    width: u32,
    height: u32,
    total_spp: u32,
    reset_accum: bool,
    /// P: path slots in the pool (vram_budget::plan)
    pool: u32,
    shadow_cap_u: u32,
    shadow_cap_m: u32,
    b0_split_bits: u32,
    mnee_q: bool,
    svm_on: bool,
    /// Wave 23: plain hits take the core kernel, extended ones their own queue (wavefront.slang WF_P2_EXT_SPLIT)
    ext_split: bool,
    /// Wave 23: deep vertices take one NEE pick among the lights and the dome (wavefront.slang WF_P2_NEE_ONE)
    nee_one: bool,
    /// Wave 23: SVM hits that need hair take their own queue (wavefront.slang WF_P2_SVM_SPLIT)
    svm_split: bool,
    eff_max_b: u32,
    sort_rays: bool,
    /// M3: sort the shade queues by material before shading
    sort_materials: bool,
    /// M4: path guiding trains (and, after the first fit, samples) this render
    guiding: bool,
    /// (b) an idle-refine frame that keeps the table, samples and fit state the previous idle frame left (Init does
    /// not clear them)
    guide_continue: bool,
    /// (b) an idle-refine frame that fits at its last checkpoint (finals fit only between rounds) and hands the
    /// advanced parameter block back to guide_params_cpu for the next idle frame
    guide_idle_fit: bool,
    first_local: u32,
    pipes: WfPipes,
    cnt_buf: vk::Buffer,
    hash_buf: vk::Buffer,
    hash_bytes: u64,
}

/// What a batch does before its path steps.
#[derive(Clone, Copy, Debug, PartialEq)]
enum WfPrelude {
    /// render start: counters to 0, (hash clear), resolve in init mode, first round's spp
    Init(u32),
    /// round end: resolve checkpoint of `done` spp, the next round's spp (0 = none)
    Checkpoint(u32, u32),
    None,
}

/// How far a render's batches are: what `record_wavefront_batches` goes on from when it was stopped at a time
/// (`wf_until`). Nothing of it is on the card then, but in the wavefront's own buffers.
#[derive(Clone, Copy)]
struct WfRun {
    prelude: WfPrelude,
    round: usize,
    round_steps: u32,
    finishing: bool,
    /// rayQ parity `a` (refill appends to rayQ[a]) and exit parity `e` (refill reads exitQ[e]): carried from
    /// batch to batch, back to 0 at every round start (the resolve empties both ray queues and makes exitQ[0]
    /// "every slot")
    par: (u32, u32),
    /// which round each ring slot's last batch belongs to (its status row is that round's)
    slot_round: [Option<usize>; crate::vk_ctx::CMD_RING_SLOTS],
    steps_per_batch: u32,
    /// the heaviest path step of this round so far, in ms (wf_round_first_steps)
    heaviest_ms: f64,
    /// M4: the guide parameter block as the GPU sees it this batch (each round-end fit advances it)
    gp: GuideParamsGpu,
    /// Wave 24: samples per pixel traced on the current photon map; a fresh map once it has served
    /// CAUSTIC_RETRACE_SPP (rounds of 8 spp: every other checkpoint; rounds of 16: every one)
    photon_map_spp: u32,
    clear_hash_cache: bool,
}

/// What is left to say of a render once its last batch is done.
#[derive(Clone, Copy)]
struct WfAfter {
    idle_guiding: bool,
    guide_idle_fit: bool,
    slice_guiding: bool,
    slice_fit: bool,
    furnace: bool,
}

/// A render of the wavefront's, begun or about to be: its plan, its camera, and how far it is.
struct WfJob {
    plan: WfBatchPlan,
    after: WfAfter,
    cam: CameraUniforms,
    clear_hash_cache: bool,
    run: Option<WfRun>,
}

// Streaming wavefront sizes (common.slang WfPathState / WfHitRecord / WfShadowRay, WF_SUM_STRIDE floats per pixel)
const WF_STATE_BYTES: u64 = 96;

/// Live-viewport wavefront pool ceilings (paths per batch). One batch is up to 16 path steps over the whole pool in
/// one submit; on a small GPU (RTX 3050 4 GB) a 2.29 M-path batch beside Qt and OIDN-CUDA outlasted Windows' 2 s
/// TDR watchdog -> VK_ERROR_DEVICE_LOST (2026-12-13 logs). 256 K paths already fill every SM of such a GPU, so the
/// cap costs the viewport no throughput; finals keep the uncapped vram_budget pool.
const VP_PATHS_SMALL_GPU: u64 = 131_072;
const VP_PATHS_SMALL_GPU_OIDN: u64 = 65_536;
const VP_PATHS_LARGE_GPU: u64 = 262_144;
/// A GPU at or below this much VRAM counts as small (4-6 GB laptop / entry cards)
const VP_SMALL_GPU_VRAM: u64 = 6 << 30;

/// (A larger pool would not make the view faster: with 65,536 paths a picture of 2 samples took 141 ms, 140 of them the
/// card's own work, `ROSTRUM_RT_TIMESTAMPS`, 2026-12-23.)
/// Most paths one live-viewport wavefront batch may hold: <= 6 GB VRAM -> 512 K (256 K while OIDN runs on the same
/// GPU through CUDA / HIP / SYCL / Metal), larger GPUs -> 1 M. `total_vram_bytes` 0 (unknown) counts as small.
fn interactive_path_cap(total_vram_bytes: u64, gpu_oidn: bool) -> u64 {
    if total_vram_bytes <= VP_SMALL_GPU_VRAM {
        if gpu_oidn { VP_PATHS_SMALL_GPU_OIDN } else { VP_PATHS_SMALL_GPU }
    } else {
        VP_PATHS_LARGE_GPU
    }
}
/// The longest one batch of a final should hold the GPU. Windows resets a GPU that one piece of work holds for 2 s: a
/// batch of 14 steps over 2.8 M paths on a heavy scene (a 4 M triangle knitted throw, glass) did (2026-12-22,
/// VK_ERROR_DEVICE_LOST), so a final's batches are sized by the time the last one took, not by the pool alone.
const WF_BATCH_TARGET_MS: f64 = 250.0;
/// The same of the live view: short enough that a picture's share of the card (renderer/still.rs `SLICE`) is kept to,
/// long enough that the card is not waiting for the next one.
const WF_LIVE_BATCH_TARGET_MS: f64 = 4.0;
/// A render's first batch: nothing has been timed yet.
const WF_FIRST_STEPS: u32 = 2;

/// Path steps for the next batch when one of `steps` took `ms`: as many as fit `target` ms, at most twice as
/// many as that one (later steps can be heavier than the ones timed), 1 to `most`.
fn wf_next_steps(steps: u32, ms: f64, most: u32, target: f64) -> u32 {
    let steps = steps.max(1);
    let fit = target * steps as f64 / ms.max(0.01);
    (fit as u32).min(steps * 2).clamp(1, most.max(1))
}

/// Path steps for a round's first batch, from the heaviest step of the round before (ms; 0 = none timed). A round's
/// last batches trace the few paths left and take next to nothing, so wf_next_steps doubles over them; the round after
/// starts with every path again, and that many steps of it held the GPU past Windows' 2 s (2026-12-23, a room by day:
/// VK_ERROR_DEVICE_LOST a minute into the render, with nothing else on the GPU).
fn wf_round_first_steps(steps: u32, heaviest_ms: f64, most: u32, target: f64) -> u32 {
    let fit = (target / heaviest_ms.max(0.01)) as u32;
    steps.min(fit).clamp(1, most.max(1))
}

/// Wave 24: the path state is two parallel arrays in wf_state_buf: gWfRay (48 B per slot: origin, direction, pdf,
/// flags, throughput, pixel, sample, step, ray cone; all csWfIntersect reads on a plain hit) at offset 0 and gWfAcc
/// (48 B: radiance sums, emission, guides, first-surface fractions) at wf_state_split(pool).0.
const WF_STATE_HALF_BYTES: u64 = WF_STATE_BYTES / 2;

/// (offset of gWfAcc in wf_state_buf, bytes of each half) for a pool of `pool` slots; the offset is rounded up to 256
/// bytes (every GPU's minStorageBufferOffsetAlignment is <= 256).
fn wf_state_split(pool: u64) -> (u64, u64) {
    let half = pool.max(1) * WF_STATE_HALF_BYTES;
    (half.div_ceil(256) * 256, half)
}
const WF_HIT_BYTES: u64 = 16;
const WF_SHADOW_BYTES: u64 = 48;
/// Luna (e): one spectral shadow side record (uint4: half4 light, the hero's sample, 0)
const WF_SHADOW_SPEC_BYTES: u64 = 16;
const WF_SUM_BYTES_PER_PX: u64 = 18 * 4;
/// Samples per active pixel in one round (the adaptive test runs at the 8-sample checkpoints).
const WF_ROUND_SPP: u32 = 8;
/// Wave 24: the round of a fixed-spp render (no noise threshold: no adaptive test to run at 8-sample checkpoints) of
/// at least WF_LONG_ROUND_MIN_SPP and no path guiding (whose fits follow the rounds): csWfResolve runs half as often.
const WF_LONG_ROUND_SPP: u32 = 16;
const WF_LONG_ROUND_MIN_SPP: u32 = 64;

/// Wave 24: samples per active pixel in one round of a render.
fn wf_round_spp(total_spp: u32, noise_threshold: f32, guiding: bool) -> u32 {
    if total_spp >= WF_LONG_ROUND_MIN_SPP && !(noise_threshold > 0.0) && !guiding {
        WF_LONG_ROUND_SPP
    } else {
        WF_ROUND_SPP
    }
}
/// gWfCounters bytes (wavefront.slang WFC_COUNT = 9408 uints: the M3 material sort's 512-bin histogram + offsets
/// at 192..1215, the M4 Morton ray sort's 4096-bin histogram + offsets at 1216..9407).
const WF_COUNTERS_BYTES: u64 = 9408 * 4;

/// guide.slang GuideParams (binding 43, uniform, 80 bytes). Always bound: its AABB is also the Morton ray sort's.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct GuideParamsGpu {
    /// xyz: the fixed scene AABB (world metres), w: 1 / minimum parallax distance (0 = guide.slang's default)
    aabb_min: [f32; 4],
    /// xyz: AABB max, w: luma normalisation (0 = 1)
    aabb_max: [f32; 4],
    /// x: hash slot count (power of two), y: cells along the AABB's longest axis, z: fit index, w: GUIDE_FLAG_* bits
    table: [u32; 4],
    /// x: EMA decay per fit, y: kappa max, z: N0 (effective samples for full confidence), w: max sample weight
    fit: [f32; 4],
    /// x: training sample capacity, y: frame index, z: deepest octree level (guide_max_depth), w: claimed-slot cap
    /// past which no cell splits (guide_split_cap)
    misc: [u32; 4],
}
/// pixel_filter.slang DeepPixelList (std430): count, 3 zero words, 8 x DeepSample {zFront, zBack, alpha, 0, r, g, b, 0}.
pub const DEEP_RECORD_BYTES: u64 = 16 + 8 * 32;

/// pixel_filter.slang PIXEL_FILTER_* (camera uniforms fogParams1.w)
pub const PIXEL_FILTER_BOX: u32 = 0;
pub const PIXEL_FILTER_TENT: u32 = 1;
pub const PIXEL_FILTER_GAUSSIAN: u32 = 2;
pub const PIXEL_FILTER_BLACKMAN_HARRIS: u32 = 3;
pub const PIXEL_FILTER_MITCHELL: u32 = 4;

/// `rostrum:rt:pixel_filter` text: box | tent (triangle) | gaussian | blackman_harris (blackman-harris) | mitchell,
/// any case; None when unknown.
pub fn pixel_filter_from_str(text: &str) -> Option<u32> {
    match text.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "box" => Some(PIXEL_FILTER_BOX),
        "tent" | "triangle" => Some(PIXEL_FILTER_TENT),
        "gaussian" => Some(PIXEL_FILTER_GAUSSIAN),
        "blackman_harris" => Some(PIXEL_FILTER_BLACKMAN_HARRIS),
        "mitchell" => Some(PIXEL_FILTER_MITCHELL),
        _ => None,
    }
}

/// guide.slang GUIDE_FLAG_* (GuideParams.table.w)
const GUIDE_FLAG_ENABLED: u32 = 1;
const GUIDE_FLAG_SAMPLE: u32 = 2;
const GUIDE_FLAG_TRAIN: u32 = 4;
/// Bytes per guide hash slot, split over three buffers (guide.slang GuideCell 40 B, GuideStats 32 B, the
/// GUIDE_ACCUM_STRIDE = 14 uint accumulators 56 B; vram_budget::GUIDE_CELL_BYTES = their sum, 128 B).
const GUIDE_CELL_BYTES: u64 = 40;
const GUIDE_STATS_BYTES: u64 = 32;
const GUIDE_ACCUM_BYTES: u64 = 56;
/// One guide.slang GuideTrainSample (32 B).
const GUIDE_SAMPLE_BYTES: u64 = 32;
/// Path guiding turns on by itself for renders of at least this many samples per pixel.
const GUIDE_MIN_SPP: u32 = 32;

/// Wave 15: the camera ray cone's pixel-footprint scale for an accumulation of `spp` samples per pixel:
/// max(1 / sqrt(spp), 1 / 8), as pbrt-v4 scales its camera ray differentials (`std::max<Float>(.125f, 1 /
/// std::sqrt(spp))`). 1 spp = the full pixel (the old footprint).
pub fn tex_cone_pixel_scale(spp: u32) -> f32 {
    (1.0 / (spp.max(1) as f32).sqrt()).clamp(0.125, 1.0)
}

/// Bounce-0 light-tree split (local-light shadow rays per camera hit) for a wavefront render of `total_spp` with
/// `num_local` local and `first_local` distant lights (see the caller in the wavefront render for the policy).
pub fn b0_split_for(num_local: u32, first_local: u32, total_spp: u32) -> u32 {
    let total_spp = total_spp.max(1);
    let b0_cap: u32 = if first_local > 0 { 3 } else { 4 };
    let b0_scene_split: u32 = if num_local >= 16 {
        3
    } else if num_local >= 4 {
        2
    } else {
        1
    };
    if num_local == 0 {
        0
    } else if total_spp <= 16 {
        b0_cap
    } else {
        let spp_split: u32 = if total_spp <= 48 && first_local == 0 { 2 } else { 1 };
        let scene = if total_spp >= 64 { b0_scene_split.min(2) } else { b0_scene_split };
        spp_split.max(scene).min(b0_cap)
    }
}

/// Whether a render of `total_spp` samples guides its paths: on for offline renders of >= 32 spp unless the
/// `rostrum:rt:path_guiding` setting (`setting`) is false or ROSTRUM_RT_PATH_GUIDING is "0" (`env`). The
/// white-furnace test never reaches the wavefront, so it never guides.
fn path_guiding_wanted(setting: bool, total_spp: u32, env: Option<&str>) -> bool {
    setting && total_spp >= GUIDE_MIN_SPP && env.map_or(true, |v| v.trim() != "0")
}

/// LUNA-NEXT follow-up (b): whether the live viewport's idle-refine frames train (and then sample) the guide: the
/// same switches as path_guiding_wanted without its sample floor (each idle frame is 2-4 spp; together they are a
/// progressive render of the still view).
fn idle_guiding_wanted(setting: bool, env: Option<&str>) -> bool {
    setting && env.map_or(true, |v| v.trim() != "0")
}

/// (b) An idle-refine frame continues the table the previous idle frames left when it guides, its accumulation goes
/// on (no scene / camera change: those restart it with reset_accum, as a final's Init clears its table) and nothing
/// else used or replaced the table since (`live`).
fn idle_guide_continues(idle_guiding: bool, reset_accum: bool, live: bool) -> bool {
    idle_guiding && !reset_accum && live
}

/// Idle-refine samples per pixel before the guide's first fit: sampling starts after the first idle frame (4 spp).
const IDLE_GUIDE_FIRST_FIT_SPP: u32 = 4;

/// (b) Whether an idle-refine frame of `frame_spp` fits the guide at its end: once `since_fit + frame_spp` reaches
/// a final's fit interval (WF_ROUND_SPP, 8 spp, so the EMA decay per fit means the same), the first time
/// (`fitted` false) already at IDLE_GUIDE_FIRST_FIT_SPP.
fn idle_guide_fit_due(since_fit: u32, frame_spp: u32, fitted: bool) -> bool {
    let interval = if fitted { WF_ROUND_SPP } else { IDLE_GUIDE_FIRST_FIT_SPP };
    since_fit.saturating_add(frame_spp) >= interval
}

/// Training samples one fit interval (8 spp) keeps: 4 per table slot, at least 1 M, at most 65 535 x 64 (one
/// csWfGuideRecord dispatch of 64-thread groups). 32 MB for a 256 K-slot table, 128 MB for 2 M slots.
fn guide_sample_capacity(slots: u64) -> u32 {
    slots.saturating_mul(4).clamp(1 << 20, 65_535 * 64) as u32
}

/// Grid cells along the scene AABB's longest axis: 128 for a 256 K-slot table, growing with the cube root of the
/// slot count (one hash slot per ~8 occupied-or-not grid cells keeps collisions low), 16..1024.
fn guide_grid_cells(slots: u32) -> u32 {
    (128.0 * (slots as f64 / 262_144.0).cbrt())
        .round()
        .clamp(16.0, 1024.0) as u32
}

/// Rank 10: the guide's deepest octree level for a table of `slots` (guide.slang GuideParams.misc.z): the hashed
/// octree's children share the table, so small tables keep the flat hash (level 0 only) and every doubling of room
/// allows one more level, at most guide.slang's GUIDE_MAX_DEPTH (3). Below 256 K slots: 0; the 4 GB tier (256 K): 1;
/// 1 M: 2; 2 M (24 GB and up): 3.
fn guide_max_depth(slots: u32) -> u32 {
    match slots {
        0..=262_143 => 0,
        262_144..=1_048_575 => 1,
        1_048_576..=2_097_151 => 2,
        _ => 3,
    }
}

/// Rank 10: claimed slots past which no guide cell splits (guide.slang GuideParams.misc.w): 5 / 8 of the table, so
/// the open-addressed probes (GUIDE_PROBES = 8) keep finding room for level-0 cells new in the shot.
fn guide_split_cap(slots: u32) -> u32 {
    ((slots as u64 * 5) / 8) as u32
}

/// Rank 10: guide.slang guideSplitWanted's rule (kept in step with it): a cell splits once its effective sample count
/// reaches N0 x 4 where the cell is larger than a quarter of the distance to its radiance sources (parallax), else
/// N0 x 16. `dist` >= 60 000 (guide.slang GUIDE_FAR) is "at infinity".
#[cfg_attr(not(test), allow(dead_code))]
fn guide_split_wanted(n_eff: f32, n0: f32, cell_size: f32, dist: f32) -> bool {
    let n0 = n0.max(1.0);
    let near = dist < 60_000.0 && cell_size > 0.25 * dist;
    n_eff >= n0 * if near { 4.0 } else { 16.0 }
}

/// guide.slang guideRecord's luma normalisation (GuideParams.aabbMax.w): one over the scene's representative
/// irradiance, so a training sample's weight `luma / pdf * norm` lands near 1 (256 fixed-point units) for both dim
/// interiors and sunlit exteriors, inside the record's useful range [1 / 256, 16] (`w * GUIDE_FIXED_SCALE` in
/// [1, 4096]). With norm = 1 a dim scene's indirect samples fell under the fixed point's resolution and were dropped,
/// and a bright one's clipped at the weight cap.
///
/// Each source's irradiance on a receiver half the scene diagonal away (`scene_diag`, metres): a distant light's
/// intensity is already irradiance; an area light gives radiance x area / d^2 (a sphere / spot its projected disk);
/// every emissive triangle together counts as one source; the dome gives pi x its radiance. The representative is
/// the 75th percentile (the bright half that dominates the guided directions, not the single brightest), clamped
/// to [1e-3, 1e4]. Luminance is Rec.709 luma of colour x intensity. No light at all: 0 (guide.slang reads 1).
fn guide_luma_norm(lights: &[GpuLight], dome_rgb: [f32; 3], dome_intensity: f32, scene_diag: f32) -> f32 {
    fn luma(c: [f32; 3]) -> f32 {
        0.2126 * c[0].max(0.0) + 0.7152 * c[1].max(0.0) + 0.0722 * c[2].max(0.0)
    }
    let half = if scene_diag.is_finite() { (scene_diag * 0.5).max(0.05) } else { 1.0 };
    let d2 = half * half;
    let mut est: Vec<f32> = Vec::with_capacity(lights.len() + 2);
    let mut emissive_sum = 0.0f32;
    for l in lights {
        let ty = l.pos_type[3].to_bits();
        let lum = luma([l.color_area[0], l.color_area[1], l.color_area[2]]) * l.dir_intensity[3].max(0.0);
        if !(lum > 0.0) || !lum.is_finite() {
            continue;
        }
        let normalize_area = ((l.extra[2] + 0.5) as u32 & 1) != 0;
        let pi = std::f32::consts::PI;
        let e = match ty {
            LIGHT_DISTANT => lum,
            LIGHT_RECT | LIGHT_DISK => {
                let area = if ty == LIGHT_RECT {
                    l.tangent_width[3] * l.bitangent_height[3]
                } else {
                    pi * l.tangent_width[3] * l.tangent_width[3]
                }
                .max(1e-8);
                let radiance = if normalize_area { lum / area } else { lum };
                radiance * area / d2
            }
            LIGHT_SPHERE | LIGHT_SPOT => {
                let r = l.tangent_width[3].max(1e-4);
                let radiance = if normalize_area { lum / (4.0 * pi * r * r) } else { lum };
                radiance * pi * r * r / d2
            }
            _ => {
                // LIGHT_TRIANGLE / LIGHT_EMISSIVE_MESH: colour x intensity is the radiance, colorArea.w the area
                emissive_sum += lum * l.color_area[3].max(0.0) / d2;
                continue;
            }
        };
        if e > 0.0 && e.is_finite() {
            est.push(e);
        }
    }
    if emissive_sum > 0.0 && emissive_sum.is_finite() {
        est.push(emissive_sum);
    }
    let dome = luma(dome_rgb) * dome_intensity.max(0.0) * std::f32::consts::PI;
    if dome > 0.0 && dome.is_finite() {
        est.push(dome);
    }
    if est.is_empty() {
        return 0.0;
    }
    est.sort_by(|a, b| a.total_cmp(b));
    let idx = ((est.len() - 1) as f32 * 0.75).round() as usize;
    1.0 / est[idx.min(est.len() - 1)].clamp(1e-3, 1e4)
}

/// Camera scene_params.y bits 24..31 (wavefront.slang wfMaxVolumeBounces): volume bounces + 1, 0 = default (4).
fn pack_volume_bounces(volume_bounces: i32) -> u32 {
    if volume_bounces < 0 {
        0
    } else {
        (volume_bounces as u32).min(254) + 1
    }
}

/// The M4 ray sort's smallest queue (wavefront.slang WF_SORT_MIN_RAYS): smaller queues are copied unsorted.
const WF_SORT_MIN_RAYS: u32 = 131072;
/// The M3 material sort runs when the pool can hold at least this many hits (wavefront.slang WF_MSORT_MIN_HITS:
/// the GPU skips a step with fewer).
const WF_MSORT_MIN_POOL: u32 = 32768;
// gWfCounters indices the host uses (wavefront.slang WFC_*)
const WFC_ARGS_REFILL: u64 = 8;
const WFC_ARGS_ISECT: u64 = 11;
const WFC_ARGS_SIMPLE: u64 = 14;
const WFC_ARGS_SVM: u64 = 20;
const WFC_ARGS_EXT: u64 = 33;
const WFC_ARGS_SVM_HAIR: u64 = 37;
const WFC_ARGS_SHADOW: u64 = 23;
const WFC_ARGS_SHADOW_M: u64 = 26;
const WFC_ARGS_EXIT: u64 = 160;
const WFC_STATUS: u64 = 168;

/// Linear Rec.709 (D65) -> ACEScg (AP1, D60), Bradford-adapted as OCIO's configs; rows, applied as M * rgb.
/// The same numbers as common.slang rec709ToAcescg (the transport's input conversion).
pub const REC709_TO_ACESCG: [[f64; 3]; 3] = [
    [0.6130974, 0.3395231, 0.0473795],
    [0.0701937, 0.9163539, 0.0134524],
    [0.0206156, 0.1095698, 0.8698151],
];
/// ACEScg -> linear Rec.709: the inverse of REC709_TO_ACESCG (common.slang acescgToRec709, the output boundary).
pub const ACESCG_TO_REC709: [[f64; 3]; 3] = [
    [1.7050510, -0.6217921, -0.0832590],
    [-0.1302565, 1.1408048, -0.0105483],
    [-0.0240034, -0.1289690, 1.1529724],
];

/// `ROSTRUM_RT_WORKING_SPACE`: `acescg` / `aces` / `ap1` (any case) carries the transport in ACEScg; anything else,
/// or unset, keeps it in linear Rec.709, the space every input colour is authored in and the one Cycles renders in.
/// Wave 17 (Veach Ajar Door #2): the transport multiplies colours per bounce, and that product depends on the
/// primaries. In AP1 a Rec.709 albedo's bounce-to-bounce product loses blue and gains saturation (sun x wood x
/// plaster x plaster: B 0.70x, R/B 1.2x of Rec.709's; it compounds with every bounce), so a room lit only by
/// interreflection came out orange-brown where Cycles is grey-pink (back wall R/B 9.5 vs 2.1).
fn working_space_acescg_from(v: Option<&str>) -> bool {
    matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("acescg") | Some("aces") | Some("ap1"))
}

fn submit_timed<F: FnOnce(vk::CommandBuffer)>(
    ctx: &VkContext,
    ts: &mut Option<GpuTimestamps>,
    stage: TsStage,
    f: F,
) -> Result<(), String> {
    let Some(t) = ts.as_mut() else { return ctx.submit_one_shot(f) };
    ctx.submit_one_shot(|cmd| unsafe {
        t.reset_region(ctx, cmd, 0);
        let q = t.begin(ctx, cmd, 0);
        f(cmd);
        t.end(ctx, cmd, 0, q, stage);
    })?;
    t.collect(ctx, 0);
    Ok(())
}

/// Shade-queue routing bits of an instance's material (bits 0..2: SVM surface, SVM bump, subsurface; bit 3: the
/// hit needs the extended shade kernel, wavefront.slang WF_P2_EXT_SPLIT) packed with its optional secondary UV
/// (`st1`) base offset (`(uv1_off_plus_1 << 4) | (route & 0xF)`) into `GpuInstance.normal_row2[3]` via
/// `f32::from_bits`.
fn shade_route_bits_u32(materials: &[GpuMaterial], mat_id: u32) -> u32 {
    let Some(m) = materials.get(mat_id as usize) else { return 0 };
    let mut bits = 0u32;
    if m.svm_span[1] > 0 {
        bits |= 1;
    }
    if m.svm_span[3] > 0 {
        bits |= 2;
    }
    if m.coat_tint_subsurf[3] > 1e-3 {
        bits |= 4;
    }
    // Wave 23: a lobe the core kernel strips (crate::types::material_needs_ext_bsdf), or subsurface (a hit past the
    // SSS walk budget is shaded by the extended kernel, as it was when the whole scene took it)
    if crate::types::material_needs_ext_bsdf(m) || m.coat_tint_subsurf[3] > 1e-3 {
        bits |= 8;
    }
    bits
}

/// What Luna Raster cuts a mesh's pixels away with in its shadow maps and its picks: the opacity, the cut-out and the
/// program that may drive them.
fn cutout_key(m: &GpuMaterial) -> [u32; 7] {
    [
        m.base_color_alpha[3].to_bits(),
        m.sheen_params[2].to_bits(),
        m.tex_ids1[1],
        m.tex_ids1[2] & 2,
        m.udim_tables[0],
        m.svm_span[0],
        m.svm_span[1],
    ]
}

/// Whether `perf-info` lines are printed (ROSTRUM_PERF).
fn perf_info_on() -> bool {
    std::env::var("ROSTRUM_PERF").ok().is_some_and(|v| !matches!(v.trim(), "" | "0" | "false" | "no" | "off"))
}

/// Where one Luna Raster picture's time went on the processor, told in the log when it took longer than two frames (an
/// orbit's one 150 ms picture had nothing to say which part of it that was).
struct SlowPicture {
    from: Option<std::time::Instant>,
    last: f64,
    parts: Vec<(&'static str, f64)>,
}

impl SlowPicture {
    const MS: f64 = 34.0;

    fn begin() -> SlowPicture {
        SlowPicture { from: perf_info_on().then(std::time::Instant::now), last: 0.0, parts: Vec::new() }
    }

    fn at(&mut self, part: &'static str) {
        let Some(from) = self.from else { return };
        let now = from.elapsed().as_secs_f64() * 1000.0;
        self.parts.push((part, now - self.last));
        self.last = now;
    }

    fn say(&self, pick: bool, shadows: usize, strands: usize) {
        if self.from.is_none() || self.last < Self::MS {
            return;
        }
        let parts: Vec<String> = self.parts.iter().map(|(p, ms)| format!("{p} {ms:.1}")).collect();
        eprintln!(
            "perf-info 3d rt.raster slow {:.1} ms{} ({}) shadow maps={shadows} strand draws={strands}",
            self.last,
            if pick { " for a pick" } else { "" },
            parts.join(", ")
        );
    }
}

fn pack_instance_nr2_w(uv1_off_plus_1: u32, route_bits: u32) -> f32 {
    f32::from_bits((uv1_off_plus_1 << 4) | (route_bits & 0xF))
}

/// LUNA-NEXT rank 14: what an opacity micromap bake of a material depends on: alpha texture, threshold, alpha
/// factor, grey-alpha bit, and 1 = no transmission (a bake is only made then).
fn omm_material_key(m: &GpuMaterial) -> [u32; 5] {
    [
        m.tex_ids1[1],
        m.sheen_params[2].to_bits(),
        m.base_color_alpha[3].to_bits(),
        m.tex_ids1[2] & 2,
        (m.coat_params[3] < 0.01) as u32,
    ]
}

/// What the opacity micromap of a cut-out mesh was baked from besides its geometry: the same, and its BLAS stays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct OmmKey {
    material: [u32; 5],
    /// the alpha texture's coverage grid (RtRenderer::texture_coverage's serial: a released slot takes another picture)
    coverage: u64,
    per_triangle_only: bool,
}

/// What a BLAS was built from, whole: its geometry and, for a cut-out's, what its micromap was baked from.
type BlasMade = (BlasKey, Option<OmmKey>);

/// The BLASes a scene's ranges need, each once: a range of each, and each range's (its index among them).
fn blases_of(keys: &[BlasMade]) -> (Vec<usize>, Vec<usize>) {
    let mut at: HashMap<BlasMade, usize> = HashMap::with_capacity(keys.len());
    let mut first = Vec::new();
    let of = keys
        .iter()
        .enumerate()
        .map(|(ri, k)| {
            *at.entry(*k).or_insert_with(|| {
                first.push(ri);
                first.len() - 1
            })
        })
        .collect();
    (first, of)
}

/// A cut-out range's BLAS over its opacity micromap (omm.rs bake), which it owns (none when every triangle took a
/// special index); the per-triangle index buffer is only a build input.
fn build_omm_blas(
    ctx: &VkContext,
    vb_addr: vk::DeviceAddress,
    ib_addr: vk::DeviceAddress,
    r: &MeshRange,
    bake: &crate::omm::Bake,
) -> Result<Blas, String> {
    let map = if bake.triangles.is_empty() { None } else { Some(crate::accel::Micromap::build(ctx, bake)?) };
    let index = match GpuBuffer::new_device_from_bytes(
        ctx,
        bytemuck::cast_slice(&bake.index),
        vk::BufferUsageFlags::MICROMAP_BUILD_INPUT_READ_ONLY_EXT,
        true,
    ) {
        Ok(b) => b,
        Err(e) => {
            if let Some(m) = map {
                m.destroy(ctx);
            }
            return Err(e);
        }
    };
    let built = Blas::build_with_micromap(
        ctx,
        vb_addr,
        ib_addr,
        r.v_off,
        r.v_cnt,
        r.i_off,
        r.tri_cnt,
        map.as_ref(),
        index.device_address,
    );
    index.destroy(ctx);
    match built {
        Ok(b) => Ok(Blas { cutout: true, micromap: map, ..b }),
        Err(e) => {
            if let Some(m) = map {
                m.destroy(ctx);
            }
            Err(e)
        }
    }
}

/// Records a mesh's new instance transforms. `prev_transforms` stays at the transforms of the last rendered
/// frame (`commit_rendered_transforms`), so several host updates between two frames still give motion vectors
/// from what was on screen. A changed instance count starts without motion. Returns whether the instance count
/// stayed the same (a TLAS refit is enough).
fn stage_mesh_transforms(m: &mut MeshCpu, transforms: Vec<Mat4>) -> bool {
    let same_count = m.transforms.len() == transforms.len();
    let old = std::mem::replace(&mut m.transforms, transforms);
    if !same_count {
        m.prev_transforms = m.transforms.clone();
    } else if m.prev_transforms.len() != m.transforms.len() {
        m.prev_transforms = old;
    }
    same_count
}

/// The box of some vertices: min, max.
fn box_of(vertices: &[GpuVertex]) -> [f32; 6] {
    let mut a = [f32::MAX, f32::MAX, f32::MAX, f32::MIN, f32::MIN, f32::MIN];
    for v in vertices {
        for k in 0..3 {
            a[k] = a[k].min(v.pos[k]);
            a[3 + k] = a[3 + k].max(v.pos[k]);
        }
    }
    a
}

/// Whether any instance of the mesh moved between the last rendered frame and now (non-zero object motion).
fn mesh_has_motion(m: &MeshCpu) -> bool {
    m.prev_transforms.len() == m.transforms.len() && m.prev_transforms.iter().zip(&m.transforms).any(|(a, b)| a != b)
}

/// Whether pending edits leave the world-space radiance hash cache holding radiance of a scene that is no
/// longer there: geometry, a moved instance (TLAS refit), materials, lights, volumes, or edits raster consumed.
/// A motion settle (gInstances rewritten with prev = current, nothing moved) is not one of them.
fn hash_cache_stale(
    scene_dirty: bool,
    tlas_dirty: bool,
    materials_dirty: bool,
    lights_dirty: bool,
    volumes_dirty: bool,
    raster_changed: bool,
) -> bool {
    scene_dirty || tlas_dirty || materials_dirty || lights_dirty || volumes_dirty || raster_changed
}

/// End of a rendered frame: the transforms just drawn become the next frame's previous transforms. Returns
/// whether any mesh had motion. gInstances then still holds prev != current and must be rewritten, or else an
/// object that stopped keeps its last motion vector forever, and SVGF / ReSTIR reproject history from the wrong
/// pixels every frame (the smear across a moved object's faces).
fn commit_rendered_transforms<'a>(meshes: impl IntoIterator<Item = &'a mut MeshCpu>) -> bool {
    let mut any = false;
    for m in meshes {
        let moved = mesh_has_motion(m);
        any |= moved;
        if moved || m.prev_transforms.len() != m.transforms.len() {
            m.prev_transforms.clone_from(&m.transforms);
        }
    }
    any
}

/// Brings the geometry buffers to `change`: a buffer that is full or keeps too much empty is laid out again (`spare`:
/// with room to grow, as much as the card can give; else the exact size), what it still holds goes over card to card, and
/// only what changed is written. Returns the bytes written. `kept` tells which BLASes are there already. The caller has the
/// device idle.
///
/// Strands and meshes may be nowhere but in their buffers: on Err those are there still, and `geometry` says where each
/// lies in them.
///
/// LUNA-NEXT rank 4 (out-of-core geometry): new buffers which, with their BLASes and the render's floor (paths, texture
/// pool, reserve), don't fit the card go to system RAM the GPU reads over PCIe, so a 4 GB card renders the scene; the
/// BLASes, the path pool and the texture pool keep the VRAM. They come back to the card once it has the room.
fn write_geometry(
    ctx: &VkContext,
    geometry: &mut SceneGeometry,
    scene: &Scene,
    change: &mut Change,
    kept: &dyn Fn(&BlasKey) -> bool,
    bufs: &mut [Option<GpuBuffer>; STREAMS],
    spare: bool,
) -> Result<u64, String> {
    use crate::vram_budget::{geometry_place, render_floor_bytes, GeoInputs, GeoPlace, BLAS_BYTES_PER_TRI};
    let rt = ctx.supports_rt;
    let mut renew: Vec<Stream> = Vec::new();
    for s in Stream::ALL {
        let k = s as usize;
        let need = change.need(s) * s.unit();
        if need == 0 {
            if let Some(old) = bufs[k].take() {
                old.destroy(ctx);
            }
            geometry.rooms[k] = Room::default();
            change.full[k] = false;
            continue;
        }
        match bufs[k].as_ref().map(|b| b.size) {
            Some(size) if !too_loose(size, need) && !change.full[k] => {}
            _ => renew.push(s),
        }
    }
    // a curve BLAS holds a box a segment
    let triangles = geometry.primitives_without(scene, change, kept);
    let forced = match std::env::var("ROSTRUM_RT_GEO_HOST").ok().as_deref() {
        Some("1") => Some(GeoPlace::Host),
        Some("0") => Some(GeoPlace::Device),
        _ => None,
    };
    // what the buffers about to be renewed give back: on the card, in system RAM
    let freed = |bufs: &[Option<GpuBuffer>; STREAMS], l: &[Stream], host: bool| -> u64 {
        l.iter().filter_map(|s| bufs[*s as usize].as_ref()).filter(|b| b.mapped.is_null() != host).map(|b| b.size).sum()
    };
    let place = |arena_bytes: u64, card: u64, host: u64| {
        geometry_place(&GeoInputs {
            total_vram: ctx.total_vram_bytes,
            free_headroom: ctx.vram_free_headroom() + card,
            arena_bytes,
            triangles,
            // (0: not known)
            host_free: match ctx.host_heap_free() {
                0 => 0,
                n => n + host,
            },
            forced,
        })
    };
    let arena = |c: &Change, l: &[Stream]| -> u64 { l.iter().map(|s| c.need(*s) * s.unit()).sum() };
    let in_ram: Vec<Stream> = Stream::ALL
        .into_iter()
        .filter(|s| !renew.contains(s) && bufs[*s as usize].as_ref().is_some_and(|b| !b.mapped.is_null()))
        .collect();
    if !in_ram.is_empty() && place(arena(change, &in_ram), freed(bufs, &renew, false), 0) == GeoPlace::Device {
        renew.extend(in_ram);
    }
    if !renew.is_empty() {
        let arena_bytes = arena(change, &renew);
        let (card, host) = (freed(bufs, &renew, false), freed(bufs, &renew, true));
        let mut on_host = place(arena_bytes, card, host) == GeoPlace::Host;
        if on_host {
            eprintln!("[rostrum-rt] geometry arena {} MiB in system RAM (scene bigger than the card's budget)", arena_bytes >> 20);
        }
        let mut left = match (spare, on_host) {
            (false, _) => 0,
            (true, true) => (ctx.host_heap_free() + host).saturating_sub(arena_bytes + arena_bytes / 2),
            (true, false) => (ctx.vram_free_headroom() + card)
                .saturating_sub(arena_bytes + triangles * BLAS_BYTES_PER_TRI + render_floor_bytes(ctx.total_vram_bytes)),
        };
        for s in renew {
            let need = change.need(s) * s.unit();
            // BLAS build inputs (and their device addresses) only where a BLAS can exist.
            let input = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
            // (read back too, where a bent mesh's own points are asked for: deform_gpu.rs read_vertices)
            let storage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST;
            let (usage, bda) = match s {
                Stream::Vertices | Stream::Indices if rt => (storage | input, true),
                _ => (storage, false),
            };
            let cap = room_for(need, left, ctx.max_storage_buffer_range) / s.unit();
            let size = cap * s.unit();
            left = left.saturating_sub(size - need);
            let mut make = |beside: bool| -> Result<GpuBuffer, String> {
                if on_host {
                    match GpuBuffer::new_host(ctx, size, usage, bda) {
                        Ok(b) => return Ok(b),
                        Err(e) => {
                            eprintln!("[rostrum-rt] geometry in system RAM failed ({e}); on the card instead");
                            on_host = false;
                        }
                    }
                }
                if beside && ctx.vram_free_headroom() < size {
                    return Err("no room beside the old buffer".into());
                }
                GpuBuffer::new(ctx, size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, bda)
            };
            renew_stream(ctx, geometry, change, &mut bufs[s as usize], s, cap as u32, &mut make)?;
        }
    }
    let mut written = 0u64;
    for s in Stream::ALL {
        let Some(b) = &bufs[s as usize] else { continue };
        let (blank, keys): (Vec<u64>, Vec<u64>) = change.write[s as usize].iter().partition(|&&key| geometry.blank(scene, s, key).is_some());
        let runs: Vec<_> = keys.iter().map(|&key| geometry.bytes(scene, s, key)).collect();
        written += runs.iter().map(|(_, r)| r.len() as u64).sum::<u64>();
        b.write_runs(ctx, &runs)?;
        let blank: Vec<(u64, u64)> = blank.iter().filter_map(|&key| geometry.blank(scene, s, key)).collect();
        b.write_zeros(ctx, &blank)?;
    }
    Ok(written)
}

/// The buffer `buf` of stream `s` made new, `cap` elements long, by `make` (told whether the old one is still there), and
/// laid out from its start: what the old one holds goes over on the card. Where the two don't fit side by side the old one
/// goes first, and what it held waits in system memory.
fn renew_stream(
    ctx: &VkContext,
    geometry: &mut SceneGeometry,
    change: &mut Change,
    buf: &mut Option<GpuBuffer>,
    s: Stream,
    cap: u32,
    make: &mut dyn FnMut(bool) -> Result<GpuBuffer, String>,
) -> Result<(), String> {
    let k = s as usize;
    let u = s.unit();
    let regions = |moves: &[Move]| -> Vec<vk::BufferCopy> {
        moves
            .iter()
            .map(|m| vk::BufferCopy { src_offset: m.from as u64 * u, dst_offset: m.to as u64 * u, size: m.len as u64 * u })
            .collect()
    };
    let Some(old) = buf.take() else {
        *buf = Some(make(false)?);
        geometry.lay_out(s, cap, false, change);
        return Ok(());
    };
    // the old buffer as it is: its places are those before this edit
    let as_it_was = |geometry: &mut SceneGeometry, change: &Change| geometry.rooms[k] = change.was[k].clone();
    if let Ok(new) = make(true) {
        let moves = geometry.lay_out(s, cap, true, change);
        return match new.take_from(ctx, &old, &regions(&moves)) {
            Ok(()) => {
                old.destroy(ctx);
                *buf = Some(new);
                Ok(())
            }
            Err(e) => {
                new.destroy(ctx);
                as_it_was(geometry, change);
                *buf = Some(old);
                Err(e)
            }
        };
    }
    let moves = geometry.lay_out(s, cap, true, change);
    if moves.is_empty() {
        old.destroy(ctx);
        *buf = Some(make(false)?);
        return Ok(());
    }
    let mut packed = Room::default();
    let wants: Vec<Want> = moves.iter().map(|m| Want { key: m.key, len: m.len, stamp: change.stamp(s, m.key) }).collect();
    let all: u32 = moves.iter().map(|m| m.len).sum();
    packed.lay_out(&wants, all);
    let put_by = |m: &Move| Move { to: packed.off(m.key).unwrap_or(0), ..*m };
    let away: Vec<Move> = moves.iter().map(put_by).collect();
    let back: Vec<Move> = away.iter().zip(&moves).map(|(a, m)| Move { from: a.to, ..*m }).collect();
    let usage = vk::BufferUsageFlags::TRANSFER_SRC;
    let aside = GpuBuffer::new_host(ctx, all as u64 * u, usage, false).and_then(|a| match a.take_from(ctx, &old, &regions(&away)) {
        Ok(()) => Ok(a),
        Err(e) => {
            a.destroy(ctx);
            Err(e)
        }
    });
    let aside = match aside {
        Ok(a) => a,
        Err(e) => {
            as_it_was(geometry, change);
            *buf = Some(old);
            return Err(e);
        }
    };
    old.destroy(ctx);
    let made = make(false).and_then(|new| match new.take_from(ctx, &aside, &regions(&back)) {
        Ok(()) => Ok(new),
        Err(e) => {
            new.destroy(ctx);
            Err(e)
        }
    });
    match made {
        Ok(new) => {
            aside.destroy(ctx);
            *buf = Some(new);
            Ok(())
        }
        Err(e) => {
            // where they wait is their buffer now: place_geometry_anew reads them there
            geometry.rooms[k] = packed;
            *buf = Some(aside);
            Err(e)
        }
    }
}

/// What `instance_lists` reads of the scene.
pub struct InstanceScene<'a> {
    pub ranges: &'a [MeshRange],
    /// the only range is the empty scene's triangle
    pub placeholder: bool,
    pub meshes: &'a HashMap<u64, MeshCpu>,
    pub materials: &'a [GpuMaterial],
    pub links: &'a HashMap<u64, [u32; 4]>,
    /// the object ids of the meshes whose instances are items of their own (RtRenderer::item_meshes)
    pub items: &'a HashSet<u32>,
    /// how many slots there are (SceneGeometry::slot_count)
    pub slots: u32,
}

/// gInstances (each range's in its own slots, zero where a slot is free), their TLAS instances when the BLAS addresses are given
/// (parallel to the ranges; `flags_of` tells their flags from the range's opaque flag and its BLAS), and the raster
/// pass's draws.
pub fn instance_lists(
    scene: &InstanceScene,
    blas_addrs: Option<&[vk::DeviceAddress]>,
    flags_of: &dyn Fn(bool, vk::DeviceAddress) -> vk::GeometryInstanceFlagsKHR,
) -> (Vec<GpuInstance>, Vec<vk::AccelerationStructureInstanceKHR>, Vec<RasterDraw>) {
    let mut gpu_instances: Vec<GpuInstance> = vec![GpuInstance::default(); scene.slots as usize];
    let mut vk_instances: Vec<vk::AccelerationStructureInstanceKHR> =
        if blas_addrs.is_some() { (0..scene.slots).map(no_instance).collect() } else { Vec::new() };
    let mut draws: Vec<RasterDraw> = Vec::new();
    let identity = [Mat4::IDENTITY];
    for (ri, r) in scene.ranges.iter().enumerate() {
        let (xforms, prev_xforms): (&[Mat4], &[Mat4]) = if scene.placeholder {
            (&identity[..], &identity[..])
        } else {
            let Some(m) = scene.meshes.get(&r.mesh_id) else { continue };
            let prev = if m.prev_transforms.len() == m.transforms.len() { &m.prev_transforms } else { &m.transforms };
            (&m.transforms[..], &prev[..])
        };
        let first_instance = r.inst_off;
        let placed = xforms.len().min(r.inst_cnt as usize);
        let safe_mat = if (r.mat_id as usize) < scene.materials.len() { r.mat_id } else { 0 };
        for (j, (xf, pxf)) in xforms.iter().zip(prev_xforms.iter()).take(placed).enumerate() {
            let row_mat = xf.transpose();
            let r0 = row_mat.x_axis.to_array();
            let r1 = row_mat.y_axis.to_array();
            let r2 = row_mat.z_axis.to_array();

            let prow_mat = pxf.transpose();
            let pr0 = prow_mat.x_axis.to_array();
            let pr1 = prow_mat.y_axis.to_array();
            let pr2 = prow_mat.z_axis.to_array();

            let nmat = Mat3::from_mat4(*xf).inverse().transpose();
            let nr = nmat.transpose();
            let casts_shadow = if (r.ray_mask & 2) != 0 { 1.0 } else { 0.0 };
            let nr0 = [nr.x_axis.x, nr.x_axis.y, nr.x_axis.z, casts_shadow];
            let inst_flags = (if r.curve.is_some() { INSTANCE_FLAG_CURVES } else { 0 })
                | (if r.prim_color { INSTANCE_FLAG_PRIM_COLOR } else { 0 })
                | (if scene.items.contains(&(r.obj_id & OBJECT_ID_MASK)) { INSTANCE_FLAG_ITEMS } else { 0 });
            let nr1 = [nr.y_axis.x, nr.y_axis.y, nr.y_axis.z, inst_flags as f32];
            let nr2 = [nr.z_axis.x, nr.z_axis.y, nr.z_axis.z, pack_instance_nr2_w(r.uv1_off_plus_1, shade_route_bits_u32(scene.materials, safe_mat))];

            let inst_idx = first_instance + j as u32;
            gpu_instances[inst_idx as usize] = GpuInstance {
                vertex_offset: r.v_off,
                index_offset: r.i_off,
                material_index: safe_mat,
                object_id: r.obj_id,
                model_row0: r0,
                model_row1: r1,
                model_row2: r2,
                prev_model_row0: pr0,
                prev_model_row1: pr1,
                prev_model_row2: pr2,
                normal_row0: nr0,
                normal_row1: nr1,
                normal_row2: nr2,
                // a curves instance: its first segment in gCvSegments (common.slang instCurveBase)
                display_color: [r.disp_col[0], r.disp_col[1], r.disp_col[2], r.strand_base()],
                link_masks: scene.links.get(&r.mesh_id).copied().unwrap_or(LINK_ALL),
            };

            if let Some(addrs) = blas_addrs {
                let mut matrix = [0.0f32; 12];
                matrix[0..4].copy_from_slice(&r0);
                matrix[4..8].copy_from_slice(&r1);
                matrix[8..12].copy_from_slice(&r2);
                let flags = flags_of(r.opaque, addrs[ri]);
                vk_instances[inst_idx as usize] = vk::AccelerationStructureInstanceKHR {
                    transform: vk::TransformMatrixKHR { matrix },
                    instance_custom_index_and_mask: vk::Packed24_8::new(inst_idx & 0x00FF_FFFF, r.ray_mask),
                    instance_shader_binding_table_record_offset_and_flags: vk::Packed24_8::new(
                        0,
                        flags.as_raw() as u8,
                    ),
                    acceleration_structure_reference: vk::AccelerationStructureReferenceKHR {
                        device_handle: addrs[ri],
                    },
                };
            }
        }
        // Raster draws camera-visible meshes; the empty scene's placeholder is not drawn. Hair / curves: their
        // segments as camera-facing ribbons (raster.slang vsRibbon), 6 vertices a segment.
        // A mesh no camera sees that still casts (rostrumRayVisibility: shadow without camera) is drawn into
        // Luna Raster's shadow maps alone (DrawKind::ShadowOnly), as Luna Path's shadow rays still meet it.
        let shadow_only = !r.hair && (r.ray_mask & 1) == 0 && (r.ray_mask & 2) != 0;
        if !scene.placeholder && ((r.ray_mask & 1) != 0 || shadow_only) {
            let (kind, vertex_count) = if let Some(s) = r.strands {
                (DrawKind::Ribbon, ribbon_vertex_count(s.seg_cnt, s.steps))
            } else if shadow_only {
                (DrawKind::ShadowOnly, r.tri_cnt * 3)
            } else {
                (DrawKind::Mesh, r.tri_cnt * 3)
            };
            draws.push(RasterDraw {
                object_id: r.obj_id,
                first_instance,
                from: 0,
                instance_count: placed as u32,
                vertex_count,
                segments: r.strands.map_or(0, |s| s.seg_cnt),
                material: safe_mat,
                front: false,
                kind,
            });
        }
    }
    (gpu_instances, vk_instances, draws)
}

/// GpuInstance.normal_row1[3] bit of a curves instance (common.slang INST_FLAG_CURVES); its segments start at
/// display_color[3]'s bits.
pub const INSTANCE_FLAG_CURVES: u32 = 2;
/// GpuInstance.normal_row1[3] bit of curves / points with authored per-curve / per-point colour (INST_FLAG_PRIM_COLOR).
pub const INSTANCE_FLAG_PRIM_COLOR: u32 = 4;
/// GpuInstance.normal_row1[3] bit of a mesh whose instances are items of their own (INST_FLAG_ITEMS).
pub const INSTANCE_FLAG_ITEMS: u32 = 8;

/// gCvSegments (common.slang / curves.slang CV_BIND_SEGMENTS). Not 70: that is SPECTRAL_BIND (rank 5 and rank 12
/// were written apart and both took it).
pub const CURVE_SEG_BIND: u32 = 81;
/// Generic custom primvars (common.slang gAttrTable / gAttrData; rt_set_mesh_primvars).
pub const ATTR_TABLE_BIND: u32 = 82;
pub const ATTR_DATA_BIND: u32 = 83;

#[derive(Clone)]
struct MeshPrimvarsCpu {
    descs: Vec<crate::types::RtMeshPrimvarDesc>,
    /// away once they lie in `attr_data_buf`
    data: Held<[f32; 4]>,
    /// of its bytes (`stamp_of_bytes`): their place in the buffer, which meshes with the same values share
    stamp: u64,
}

pub struct ComputePipeline {
    pub pipeline: vk::Pipeline,
    pub module: vk::ShaderModule,
}

impl ComputePipeline {
    /// No pipeline (a GPU without hardware RT never makes the path tracer's); destroying it is a no-op.
    pub fn null() -> Self {
        Self { pipeline: vk::Pipeline::null(), module: vk::ShaderModule::null() }
    }

    /// A pipeline of the renderer's own cache (`ctx.pipeline_cache`).
    pub fn new(ctx: &VkContext, layout: vk::PipelineLayout, spv_bytes: &[u8], entry: &str) -> Result<Self, String> {
        let _cache_guard = ctx.pipeline_cache_lock.lock().unwrap_or_else(|e| e.into_inner());
        Self::compile(&ctx.device, ctx.pipeline_cache, layout, spv_bytes, entry)
    }

    fn compile(device: &ash::Device, cache: vk::PipelineCache, layout: vk::PipelineLayout, spv_bytes: &[u8], entry: &str) -> Result<Self, String> {
        assert_eq!(spv_bytes.len() % 4, 0, "SPIR-V byte length must be multiple of 4");
        let words: Vec<u32> = spv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mod_ci = vk::ShaderModuleCreateInfo::default().code(&words);
        let module = unsafe { device.create_shader_module(&mod_ci, None) }
            .map_err(|e| format!("create_shader_module({entry}): {e}"))?;
        let entry_c = CString::new(entry).unwrap();
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_c);
        let ci = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        match unsafe { device.create_compute_pipelines(cache, &ci, None) } {
            Ok(p) => Ok(Self { pipeline: p[0], module }),
            Err((_, e)) => {
                unsafe { device.destroy_shader_module(module, None) };
                Err(format!("create_compute_pipelines({entry}): {e}"))
            }
        }
    }

    pub fn destroy(self, ctx: &VkContext) {
        unsafe {
            ctx.device.destroy_pipeline(self.pipeline, None);
            ctx.device.destroy_shader_module(self.module, None);
        }
    }
}

/// temporal_denoise.slang TdParams (binding 56, uniform, 48 B).
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct TdParamsGpu {
    /// x: width, y: height, z: frame index, w: TD_FLAG_*
    size: [u32; 4],
    /// x: relative depth tolerance, y: normal cos tolerance, z: min valid tap weight, w: depth-slope allowance (px)
    reject: [f32; 4],
    /// x: alpha min, y: max history length, z: clip gamma, w: clip distance (sigmas) that shortens the history
    blend: [f32; 4],
}
const TD_FLAG_RESET: u32 = 1;
const TD_FLAG_OBJECT_ID: u32 = 2;
const TD_FLAG_KARIS: u32 = 4;
const TD_FLAG_NORMAL: u32 = 8;
/// temporal_denoise.slang's default bindings: the params at 56, then its ten images at 57..66 in TD_IMAGE_ORDER.
const TD_BIND_PARAMS: u32 = 56;
/// VRAM per pixel: color, motion, normal, prev normal, 2 history (RGBA32F) + depth, id, prev depth, prev id (32-bit).
const TD_VRAM_BYTES_PER_PX: u64 = 6 * 16 + 4 * 4;
/// Host staging per pixel: color, motion, normal (RGBA32F) + depth, id (32-bit); the result reads back into color.
const TD_STAGING_BYTES_PER_PX: u64 = 3 * 16 + 2 * 4;

/// M4 `rostrum:rt:temporal_denoise`: temporal_denoise.slang run on each final frame of a sequence after its OIDN
/// pass, with Luna's own motion (the motion AOV, pixels -> UV), first-hit distance and object id (the
/// prim/material/depth AOV) and the OIDN normal guide. Its own descriptor set and pipeline layout; the colour
/// history ping-pongs between two images (set[p] reads hist[p] and writes hist[1 - p]).
struct TemporalDenoiser {
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    sets: [vk::DescriptorSet; 2],
    layout: vk::PipelineLayout,
    p_denoise: ComputePipeline,
    p_store: ComputePipeline,
    params: GpuBuffer,
    width: u32,
    height: u32,
    /// color, motion, depth, normal, object id, prev depth, prev normal, prev object id (bindings 57..61, 63..65)
    inputs: Vec<GpuImage>,
    /// the two colour histories (bindings 62 / 66 by parity)
    hist: Vec<GpuImage>,
    staging: Option<GpuBuffer>,
    parity: usize,
    frame: u32,
    /// false until a frame of this size ran: the next one restarts the history (TD_FLAG_RESET)
    valid: bool,
}

impl TemporalDenoiser {
    fn new(ctx: &VkContext) -> Result<Self, String> {
        let mut bindings = vec![vk::DescriptorSetLayoutBinding::default()
            .binding(TD_BIND_PARAMS)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        for b in TD_BIND_PARAMS + 1..=TD_BIND_PARAMS + 10 {
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            );
        }
        let dsl = unsafe {
            ctx.device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
        }
        .map_err(|e| format!("temporal denoise dsl: {e}"))?;
        let pool_sizes = [
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(2),
            vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(20),
        ];
        let pool = unsafe {
            ctx.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| format!("temporal denoise pool: {e}"))?;
        let layouts = [dsl; 2];
        let v = unsafe {
            ctx.device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts),
            )
        }
        .map_err(|e| format!("temporal denoise sets: {e}"))?;
        let layout = unsafe {
            ctx.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&[dsl]), None)
        }
        .map_err(|e| format!("temporal denoise layout: {e}"))?;
        let p_denoise = ComputePipeline::new(ctx, layout, SPV_TEMPORAL_DENOISE, "csTemporalDenoise")?;
        let p_store = ComputePipeline::new(ctx, layout, SPV_TEMPORAL_GUIDES_STORE, "csTemporalGuidesStore")?;
        let params = GpuBuffer::new(
            ctx,
            std::mem::size_of::<TdParamsGpu>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        Ok(Self {
            dsl,
            pool,
            sets: [v[0], v[1]],
            layout,
            p_denoise,
            p_store,
            params,
            width: 0,
            height: 0,
            inputs: Vec::new(),
            hist: Vec::new(),
            staging: None,
            parity: 0,
            frame: 0,
            valid: false,
        })
    }

    fn free_images(&mut self, ctx: &VkContext) {
        for img in self.inputs.drain(..).chain(self.hist.drain(..)) {
            img.destroy(ctx);
        }
        if let Some(b) = self.staging.take() {
            b.destroy(ctx);
        }
        self.width = 0;
        self.height = 0;
        self.valid = false;
    }

    fn ensure_size(&mut self, ctx: &VkContext, w: u32, h: u32) -> Result<(), String> {
        if self.width == w && self.height == h && self.staging.is_some() {
            return Ok(());
        }
        let _ = ctx.wait_in_flight();
        self.free_images(ctx);
        let usage = vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        let rgba = vk::Format::R32G32B32A32_SFLOAT;
        let r32f = vk::Format::R32_SFLOAT;
        let r32u = vk::Format::R32_UINT;
        for f in [rgba, rgba, r32f, rgba, r32u, r32f, rgba, r32u] {
            self.inputs.push(GpuImage::new_2d(ctx, w, h, f, usage, false)?);
        }
        for _ in 0..2 {
            self.hist.push(GpuImage::new_2d(ctx, w, h, rgba, usage, false)?);
        }
        let px = (w as u64) * (h as u64);
        self.staging = Some(GpuBuffer::new(
            ctx,
            px * TD_STAGING_BYTES_PER_PX,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?);
        let all: Vec<vk::Image> = self.inputs.iter().chain(self.hist.iter()).map(|i| i.image).collect();
        ctx.submit_one_shot(|cmd| {
            for img in &all {
                GpuImage::transition(ctx, cmd, *img, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            }
        })?;
        for p in 0..2usize {
            let views = [
                self.inputs[0].view,
                self.inputs[1].view,
                self.inputs[2].view,
                self.inputs[3].view,
                self.inputs[4].view,
                self.hist[p].view,
                self.inputs[5].view,
                self.inputs[6].view,
                self.inputs[7].view,
                self.hist[1 - p].view,
            ];
            let infos: Vec<[vk::DescriptorImageInfo; 1]> = views
                .iter()
                .map(|v| [vk::DescriptorImageInfo::default().image_view(*v).image_layout(vk::ImageLayout::GENERAL)])
                .collect();
            let b_params = [vk::DescriptorBufferInfo::default().buffer(self.params.buffer).range(vk::WHOLE_SIZE)];
            let mut writes = vec![vk::WriteDescriptorSet::default()
                .dst_set(self.sets[p])
                .dst_binding(TD_BIND_PARAMS)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(&b_params)];
            for (k, info) in infos.iter().enumerate() {
                writes.push(
                    vk::WriteDescriptorSet::default()
                        .dst_set(self.sets[p])
                        .dst_binding(TD_BIND_PARAMS + 1 + k as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(info),
                );
            }
            unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        }
        self.width = w;
        self.height = h;
        self.parity = 0;
        self.valid = false;
        Ok(())
    }

    /// Denoises `color` (w x h RGBA, the frame after OIDN) in place against the history. `motion`: the motion AOV
    /// (xy = previous minus current position in pixels), `pds`: the prim/material/depth AOV (x = object id bits,
    /// z = first-hit distance, 1e10 for none), `normal`: the OIDN normal guide when there is one. Alpha is kept.
    fn run(
        &mut self,
        ctx: &VkContext,
        w: u32,
        h: u32,
        color: &mut [f32],
        motion: &[f32],
        pds: &[f32],
        normal: Option<&[f32]>,
    ) -> Result<(), String> {
        let px = (w as usize) * (h as usize);
        if color.len() < px * 4 || motion.len() < px * 4 || pds.len() < px * 4 {
            return Err("temporal denoise: short input".into());
        }
        self.ensure_size(ctx, w, h)?;
        let stg = self.staging.as_ref().unwrap();
        let o_color = 0usize;
        let o_motion = px * 16;
        let o_depth = px * 32;
        let o_normal = px * 36;
        let o_id = px * 52;
        let (inv_w, inv_h) = (1.0 / w as f32, 1.0 / h as f32);
        unsafe {
            let f = stg.mapped as *mut f32;
            std::ptr::copy_nonoverlapping(color.as_ptr(), f.add(o_color / 4), px * 4);
            let m = std::slice::from_raw_parts_mut(f.add(o_motion / 4), px * 4);
            let d = std::slice::from_raw_parts_mut(f.add(o_depth / 4), px);
            let id = std::slice::from_raw_parts_mut((stg.mapped as *mut u32).add(o_id / 4), px);
            for i in 0..px {
                m[i * 4] = motion[i * 4] * inv_w;
                m[i * 4 + 1] = motion[i * 4 + 1] * inv_h;
                m[i * 4 + 2] = 0.0;
                m[i * 4 + 3] = 0.0;
                d[i] = pds[i * 4 + 2];
                id[i] = pds[i * 4].to_bits();
            }
            if let Some(n) = normal.filter(|n| n.len() >= px * 4) {
                std::ptr::copy_nonoverlapping(n.as_ptr(), f.add(o_normal / 4), px * 4);
            }
        }
        let has_normal = normal.map_or(false, |n| n.len() >= px * 4);
        let flags = TD_FLAG_OBJECT_ID
            | TD_FLAG_KARIS
            | if has_normal { TD_FLAG_NORMAL } else { 0 }
            | if self.valid { 0 } else { TD_FLAG_RESET };
        // depth 8 % relative, normals within ~25 deg, 5 % minimum tap weight, 1.5 px of slope; alpha >= 0.1 (at
        // most a 16-frame history), clip at 1.25 sigma, shorten the history past 1.5 sigma
        let prm = TdParamsGpu {
            size: [w, h, self.frame, flags],
            reject: [0.08, 0.9, 0.05, 1.5],
            blend: [0.1, 16.0, 1.25, 1.5],
        };
        self.params.write_mapped(bytemuck::bytes_of(&prm));

        let region = |off: usize| {
            [vk::BufferImageCopy::default()
                .buffer_offset(off as u64)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })]
        };
        let barrier = |cmd: vk::CommandBuffer, src: vk::PipelineStageFlags2, dst: vk::PipelineStageFlags2| {
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(src)
                .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
                .dst_stage_mask(dst)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)];
            unsafe { ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb)) };
        };
        let set = self.sets[self.parity];
        let out_img = self.hist[1 - self.parity].image;
        let (gx, gy) = (w.div_ceil(8), h.div_ceil(8));
        let stg_buf = stg.buffer;
        let uploads = [
            (self.inputs[0].image, o_color),
            (self.inputs[1].image, o_motion),
            (self.inputs[2].image, o_depth),
            (self.inputs[3].image, o_normal),
            (self.inputs[4].image, o_id),
        ];
        ctx.submit_one_shot(|cmd| unsafe {
            for (img, off) in uploads {
                ctx.device.cmd_copy_buffer_to_image(cmd, stg_buf, img, vk::ImageLayout::GENERAL, &region(off));
            }
            barrier(cmd, vk::PipelineStageFlags2::TRANSFER, vk::PipelineStageFlags2::COMPUTE_SHADER);
            ctx.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[set], &[]);
            ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_denoise.pipeline);
            ctx.device.cmd_dispatch(cmd, gx, gy, 1);
            barrier(cmd, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::PipelineStageFlags2::COMPUTE_SHADER);
            ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.p_store.pipeline);
            ctx.device.cmd_dispatch(cmd, gx, gy, 1);
            barrier(cmd, vk::PipelineStageFlags2::COMPUTE_SHADER, vk::PipelineStageFlags2::TRANSFER);
            ctx.device.cmd_copy_image_to_buffer(cmd, out_img, vk::ImageLayout::GENERAL, stg_buf, &region(o_color));
            barrier(cmd, vk::PipelineStageFlags2::TRANSFER, vk::PipelineStageFlags2::HOST);
        })?;
        unsafe {
            let out = std::slice::from_raw_parts(stg.mapped as *const f32, px * 4);
            for i in 0..px {
                color[i * 4] = out[i * 4];
                color[i * 4 + 1] = out[i * 4 + 1];
                color[i * 4 + 2] = out[i * 4 + 2];
            }
        }
        self.parity = 1 - self.parity;
        self.frame = self.frame.wrapping_add(1);
        self.valid = true;
        Ok(())
    }

    fn destroy(mut self, ctx: &VkContext) {
        let _ = ctx.wait_in_flight();
        self.free_images(ctx);
        let TemporalDenoiser { dsl, pool, layout, p_denoise, p_store, params, .. } = self;
        p_denoise.destroy(ctx);
        p_store.destroy(ctx);
        params.destroy(ctx);
        unsafe {
            ctx.device.destroy_pipeline_layout(layout, None);
            ctx.device.destroy_descriptor_pool(pool, None);
            ctx.device.destroy_descriptor_set_layout(dsl, None);
        }
    }
}

/// A dome picture taken out of use and kept (RtRenderer::set_dome_kept): its pixels and importance table on the card.
struct KeptDome {
    key: u64,
    tex: GpuTexture,
    cdf: GpuBuffer,
    w: u32,
    h: u32,
}

impl KeptDome {
    fn bytes(&self) -> u64 {
        u64::from(self.w) * u64::from(self.h) * 16
    }

    fn destroy(self, ctx: &VkContext) {
        self.tex.destroy(ctx);
        self.cdf.destroy(ctx);
    }
}

/// Whether the kept dome pictures (their bytes, oldest first) are more than is held: two, 160 MB together (a 4K sky and
/// the studio's). A bigger one is read again from the disk cache instead.
fn kept_domes_too_many(bytes: &[u64]) -> bool {
    bytes.len() > 2 || bytes.iter().sum::<u64>() > 160 << 20
}

#[cfg(test)]
mod kept_dome_tests {
    use super::kept_domes_too_many;

    #[test]
    fn a_4k_sky_and_the_studio_are_kept_an_8k_one_is_not() {
        let px = |w: u64| w * (w / 2) * 16;
        assert!(!kept_domes_too_many(&[]));
        assert!(!kept_domes_too_many(&[px(4096), px(1024)]));
        assert!(kept_domes_too_many(&[px(8192)]));
        assert!(kept_domes_too_many(&[px(1024), px(1024), px(1024)]));
    }
}

/// After a shared frame the processor still waited this long for, the next is seen done before the window's queue is
/// made to wait for it (take_shared_picture).
const TAKE_WAITS_MS: u32 = 100;

pub struct RtRenderer {
    pub ctx: VkContext,
    pub sampler: vk::Sampler,
    pub desc_layout: vk::DescriptorSetLayout,
    pub pipe_layout: vk::PipelineLayout,
    pub desc_pool: vk::DescriptorPool,
    pub desc_set: vk::DescriptorSet,
    pub extra_pipes: HashMap<String, ComputePipeline>,
    /// LUNA-NEXT rank 3: the SER raygen variants of the shade kernels (ser.rs), by compute key, made on first use;
    /// None = that kernel's SER pipeline failed to build (it stays on compute for the session).
    pub ser_pipes: HashMap<String, Option<crate::ser::SerShadePipeline>>,

    // Persistent scene GPU resources
    pub meshes: HashMap<u64, MeshCpu>,
    pub materials: Vec<GpuMaterial>,
    pub lights: Vec<GpuLight>,
    pub analytic_lights: Vec<GpuLight>,
    pub has_emissive_meshes: bool,
    pub textures: Vec<GpuTexture>,
    /// Free slots of `textures` (rt_release_textures): a released texture's slot holds a 1 x 1 stand-in until the
    /// next added texture takes it (textures.rs TexSlots), so indices held by materials / lights never move.
    pub tex_slots: crate::textures::TexSlots,
    /// Luna M5 Slice B: the sparse virtual texture pool (Vulkan sparse residency only), made at the first texture of
    /// at least SPARSE_STREAM_MIN_SIDE; None on GPUs / drivers without it (every texture then stays ordinary).
    sparse_pool: Option<crate::textures::SparseTexturePool>,
    sparse_pool_tried: bool,
    /// Bindless index -> streamed texture. `textures[i]` of such an index holds only its raster preview.
    sparse_tex: HashMap<u32, SparseTexSrc>,
    /// LUNA-NEXT rank 4: where the streamed textures' levels wait between uploads (`level_store`).
    level_store: crate::level_store::LevelStore,
    tex_feedback_buf: Option<GpuBuffer>,
    tex_residency_buf: Option<GpuBuffer>,
    /// N the two buffers above were sized for (bindless slots), 0 = none.
    sparse_tex_slots: u32,
    /// LUNA-NEXT rank 4: the tiled textures' request cells in the two buffers after the slots: (bindless index, pool
    /// id, cells across / down, offset past the slots); `sparse_cell_layout`.
    sparse_cells: Vec<(u32, crate::sparse_tex::TextureId, (u32, u32), u32)>,
    sparse_residency_dirty: bool,
    /// Set while the 1-spp feedback prepass of a final render runs (render_wavefront_impl).
    sparse_prepass: bool,
    /// Wave 15: samples per pixel of the accumulation the current wavefront render belongs to (set by
    /// render_wavefront_sliced at each accumulation reset). The camera ray cone's pixel footprint is scaled by
    /// max(1 / sqrt(spp), 1 / 8) (pbrt-v4's camera ray-differential scale): jittered samples already integrate
    /// the pixel, so each sample's mip only needs to cover the sample spacing, not the whole pixel.
    tex_cone_spp: u32,
    pub fallback_tex: GpuTexture,
    pub dummy_storage_img: GpuImage,
    pub dome_tex: Option<GpuTexture>,
    pub dome_cdf_buf: GpuBuffer,
    pub dome_w: u32,
    pub dome_h: u32,
    pub dome_color: [f32; 3],
    pub dome_intensity: f32,
    pub dome_rot_rad: f32,
    pub dome_visible: bool,
    /// The name the host gave the dome picture in use (rt_keep_dome: its file's stamp), 0 = none: freed when replaced.
    dome_key: u64,
    /// Named dome pictures taken out of use, newest last (set_dome_kept puts one back without reading it again): the
    /// view goes between the scene's sky and Material's studio, a split view several times a picture.
    dome_kept: Vec<KeptDome>,

    // Compiled scene buffers & AS
    pub vertex_buf: Option<GpuBuffer>,
    pub uv1_buf: Option<GpuBuffer>,
    pub uv1_sets: HashMap<u64, Held<[f32; 2]>>,
    /// LUNA-NEXT rank 5: hair / curves meshes' strands (rt_set_mesh_curves), object space: what they are, and their rows
    /// until gCvSegments has them. From then on they are on the card alone (`strands_now` brings them back).
    pub mesh_curves: HashMap<u64, Groom>,
    /// Hair on skin that moves (rt_set_mesh_ride): gCvSegments holds its strands as they lie in the pose, `strand_rider`
    /// as they were sent. `rides_due`: to be laid in their pose, or, with no ride, put back; `card_posed`: laid in a pose
    /// there, this one or one before.
    mesh_rides: HashMap<u64, Arc<Ride>>,
    rides_due: HashSet<u64>,
    card_posed: HashSet<u64>,
    /// Made with the first ride or BLAS of strands; None after a failure said once (`rider_failed`): the strands stay
    /// where they are then.
    strand_rider: Option<StrandRider>,
    rider_failed: bool,
    /// Skinned meshes bent on the card (deform_gpu.rs). Made with the first rig; None after a failure said once
    /// (`rigs_failed`): the host bends them then.
    rigs: Option<crate::deform_gpu::Rigs>,
    rigs_failed: bool,
    /// Meshes whose points are being dragged (grab.rs). Made with the first drag, laid with the rigs' poses.
    grabs: Option<crate::grab::Grabs>,
    /// gCvSegments (common.slang, CURVE_SEG_BIND): every curve range's segments (its linear pieces on the
    /// hardware path); None = no curves (the dummy is bound).
    pub curve_buf: Option<GpuBuffer>,
    pub index_buf: Option<GpuBuffer>,
    pub instance_buf: Option<GpuBuffer>,
    pub material_buf: Option<GpuBuffer>,
    pub light_buf: Option<GpuBuffer>,
    pub cam_buf: GpuBuffer,
    /// The live view's and the path tracer's radiance cache, made by the first of their pictures.
    pub hash_cache_buf: Option<GpuBuffer>,
    pub blases: Vec<Blas>,
    pub tlas: Option<Tlas>,
    /// The soft path's scene (LUNA-NEXT rank 9): the CWBVH words at binding 0 on a GPU without hardware RT.
    pub soft_scene: Option<GpuBuffer>,
    pub mesh_blas_info: Vec<(u64, u32, u32, u32, u32, u32, [f32; 3], bool, u8, vk::DeviceAddress)>,
    pub dummy_buf: GpuBuffer,
    /// Wave 24: bsdf.slang's GGX albedo table (GGX_ALB_BIND), uploaded once.
    pub ggx_alb_buf: GpuBuffer,

    pub scene_dirty: bool,
    pub tlas_dirty: bool,
    pub materials_dirty: bool,
    pub lights_dirty: bool,
    pub svm_dirty: bool,
    /// What material_buf / svm_nodes_buf / svm_data_buf / attr_table_buf / light_buf / light_grid_buf hold (mem.rs
    /// put_table writes the difference).
    material_held: Vec<GpuMaterial>,
    svm_nodes_held: Vec<SvmNode>,
    svm_data_held: Vec<[f32; 4]>,
    attr_table_held: Vec<[u32; 4]>,
    light_held: Vec<GpuLight>,
    light_grid_held: Vec<u32>,
    /// Where the meshes' primvars lie in attr_data_buf (float4s), by the stamp of their bytes.
    attr_room: Room,
    /// A material edit changed what cuts pixels away (cutout_key): the shadow maps and picks are drawn again.
    cutouts_dirty: bool,
    /// The emissive meshes the light tree was built with (emissive_key).
    lit_by: Option<Vec<u32>>,
    pub descriptors_dirty: bool,

    // Shader VM (SVM bytecode nodes + constant/ramp/UDIM data)
    pub svm_nodes: Vec<SvmNode>,
    pub svm_data: Vec<[f32; 4]>,
    pub svm_nodes_buf: Option<GpuBuffer>,
    pub svm_data_buf: Option<GpuBuffer>,

    // Phase B: World fog & 3D grid volumes (bindings 32..33)
    pub fog_color: [f32; 3],
    pub fog_density: f32,
    pub fog_height: f32,
    pub fog_anisotropy: f32,
    pub volumes: Vec<GpuVolume>,
    pub volume_voxels: Vec<u32>,
    pub volume_buf: Option<GpuBuffer>,
    pub volume_voxel_buf: Option<GpuBuffer>,
    pub volumes_dirty: bool,
    /// Luna M5 Slice C: `volumes` = dense grids (set_volumes) followed by NanoVDB grids (set_nanovdb_volumes).
    dense_volumes: Vec<GpuVolume>,
    nvdb_volumes: Vec<GpuVolume>,
    /// The concatenated NanoVDB grid stream (each grid 32-byte aligned), padded to whole u32 words.
    nvdb_bytes: Vec<u8>,
    nvdb_buf: Option<GpuBuffer>,

    // Phase C: Lazy AOV buffers, fast opaque shadow path & render flags (0 MB when aov_slot_count == 0)
    pub cast_shadows: bool,
    pub transparent_bg: bool,
    pub all_opaque_scene: bool,
    pub aov_mask: u32,
    /// The AOVs the host asked for (rt_set_aov_mask); `aov_mask` adds what the Line Style reads (apply_aov_mask).
    pub aov_host_mask: u32,
    pub aov_slot_count: u32,
    pub aov_slots: [u32; 22],
    pub dome_light_group: u32,
    /// Luna v3 M3 light & shadow linking: per-mesh GpuInstance.link_masks (rt_set_mesh_links); absent = LINK_ALL.
    pub mesh_links: HashMap<u64, [u32; 4]>,
    /// The object ids of the meshes that items of one shape share: the id passes tell their instances apart
    /// (rt_set_item_meshes).
    item_meshes: HashSet<u32>,
    /// Luminance copies of light textures (rt_add_light_texture), box-filtered to LIGHT_TABLE_MAX_SIDE, by bindless
    /// index: textured rect / disk lights importance-sample them (dome_alias::build_light_alias).
    pub light_tex_lum: HashMap<u32, (u32, u32, Vec<f32>)>,
    /// Light portals (rt_set_light_portals): guide dome NEE at bounces 0 and 1, never emit.
    pub portals: Vec<GpuPortal>,
    /// Offset of the portal table in the light grid (0 = none): camera aov_slots5[2]; aov_slots5[3] = its count.
    pub portal_table_off: u32,
    /// rostrum:rt:full_indirect_detail: SSS and full SVM detail on every bounce (camera scene_params.z bit 5).
    pub full_indirect_detail: bool,
    pub aov_w: u32,
    pub aov_h: u32,
    pub aov_buf: Option<GpuBuffer>,
    pub aov_readback_buf: Option<GpuBuffer>,
    pub aov_cpu: Vec<f32>,
    pub aov_diff_cpu: Vec<f32>,
    pub aov_spec_cpu: Vec<f32>,
    pub aov_albedo_cpu: Vec<f32>,
    pub aov_normal_cpu: Vec<f32>,

    // Physical camera optics & progress/cancel
    pub aperture_radius: f32,
    pub focus_distance: f32,
    pub aperture_blades: i32,
    pub aperture_rotation: f32,
    pub aperture_ratio: f32,
    pub filter_width: f32,
    /// M4 `rostrum:rt:pixel_filter` (pixel_filter.slang PIXEL_FILTER_*): Blackman-Harris by default, as Cycles
    pub pixel_filter: u32,
    pub pano_type: i32,
    pub fisheye_fov: f32,
    pub fisheye_lens: f32,
    pub ev_gain: f32,
    /// Firefly clamps (0 = off) in radiance units: already scaled by the EV gain by the host (hydra.cpp), never
    /// again here.
    pub clamp_indirect: f32,
    pub clamp_direct: f32,
    pub diffuse_bounces: u32,
    pub glossy_bounces: u32,
    /// rostrum:rt:volume_bounces: volume scatter vertices a path may continue from (each still takes NEE); < 0 = the
    /// engine default (4). Packed in camera scene_params.y bits 24..31 as value + 1 (0 = default).
    pub volume_bounces: i32,
    pub lock_accum: bool,
    pub cancel_flag: Arc<AtomicBool>,
    pub progress_done: Arc<AtomicU32>,

    // Frame targets & interop
    targets: Option<FrameTargets>,
    /// Still pictures drawn by Luna Raster since the path tracer or the live view last drew (count_raster_picture).
    raster_pictures: u32,
    /// Pictures in a row drawn without shadow maps (count_unshadowed).
    unshadowed_pictures: u32,
    /// ROSTRUM_RT_MEM=1: what the card held when it was last said (say_held).
    held_said: Option<Vec<(&'static str, u64)>>,
    pub export_win32: bool,
    /// Signalled once by each shared frame; the host's view waits on it once (its copy), or Luna does
    /// (`drop_shared_picture`).
    pub sem_ready: Option<(vk::Semaphore, isize)>,
    /// A `sem_ready` signal was submitted and nobody has waited on it yet: no view took that picture
    /// (rt_notify_gl_done clears it: the view's copy waits on it). Before the next signal it is waited on here
    /// (`drop_shared_picture`), so the binary semaphore is never signalled twice, whatever the host does.
    pub sem_ready_out: bool,
    /// Exportable, signalled by the view's device when its copy of a shared picture has run (`shared_picture_copied`):
    /// the two queues take turns at the shared images with these two, and the processor waits for neither.
    pub sem_taken: Option<(vk::Semaphore, isize)>,
    /// The view took the shared picture and has not said its copy is submitted.
    view_copies: bool,
    /// The kind of picture the view last took, known to be drawn in time (take_shared_picture): how, how big, of how many
    /// meshes.
    took_like: [Option<(ViewMode, (u32, u32), usize)>; 2],
    /// The images of the view's other size, whole or a gesture's (two_sizes.rs).
    sizes: TwoSizes<FrameTargets>,
    /// The view's size as the host last said it (`set_view_size`).
    view_size: Option<(u32, u32)>,
    /// The frame images were changed for others: the live view's history in them is of another time.
    history_lost: bool,

    // Camera / accumulation tracking
    pub frame_index: u32,
    pub accum_index: u32,
    pub prev_view_proj: Mat4,
    pub last_camera_sig: [f32; 32],
    pub last_mode_pathtrace: bool,
    pub last_was_furnace: bool,
    pub idle_refine_enabled: bool,
    pub still_frames: u32,
    /// Idle-refine viewport denoise (Blender's viewport denoiser): sample count of the held
    /// denoised picture in `idle_dn_buf` (0 = none), and whether OIDN failed / is missing.
    pub idle_dn_samples: u32,
    pub idle_dn_buf: Option<GpuBuffer>,
    pub idle_dn_off: bool,
    /// A viewport idle-refine path trace failed (not a lost device): the live picture stays, no more refine this
    /// session, so one bad refine never leaves the viewport erroring every frame
    idle_pt_off: bool,

    // OIDN 2 denoiser (lazy-loaded on first use)
    pub oidn: Option<OidnDenoiser>,
    pub oidn_tried: bool,
    /// the denoiser of a view that left Rendered a moment ago (`put_oidn_by`)
    oidn_by: Option<crate::put_by::PutBy<OidnDenoiser>>,
    /// when a Rendered picture was last drawn; None: its structures are let go
    rendered_at: Option<std::time::Instant>,
    /// Rendered pictures drawn since the view last left it
    traced_pictures: u32,
    /// Wave 24: OIDN's DLL load + device init running on a worker thread since prewarm_oidn (a final render that
    /// will be denoised); the first denoise joins it (take_oidn_init) instead of initialising on the render thread.
    oidn_prewarm: Option<std::thread::JoinHandle<Result<OidnDenoiser, String>>>,
    /// The denoiser at work on a still view's picture, on a thread of its own (renderer/still.rs).
    oidn_run: Option<still::OidnRun>,
    /// The still view the window looks at, and how far its picture is (renderer/still.rs).
    still: still::Still,
    /// Its render stopped part way: the next ask goes on from there. Any other picture of the path tracer's drops it.
    wf_paused: Option<Box<WfJob>>,
    /// When the next render_wavefront_impl stops (taken by it).
    wf_until: Option<std::time::Instant>,
    /// The window still shows the last picture of this very ask (`rt_set_picture_shown`): one no better isn't drawn.
    pub picture_shown: bool,
    /// The last frame drew nothing because of that (no error): `rt_still_refining`.
    pub refining: bool,
    /// Per-frame GPU / host phase timings returned by `rt_get_frame_timings`.
    pub last_timings: RtFrameTimings,
    /// The workers that compile the path tracer's kernels (`extra_pipes`, `ser_pipes`), each once.
    kernels: KernelBank<KernelMaker>,
    /// The live view's frames never wait for a kernel still to compile (`rt_set_no_wait`: the window's drawing thread).
    pub no_wait: bool,
    /// The last frame drew nothing because of that: ask again (`rt_kernels_pending`).
    pub kernels_pending: bool,
    /// The live view's own kernels were still to compile at the last Rendered frame, drawn otherwise or not: a moving view
    /// has none (`rt_moving_waits`).
    pub live_missing: bool,
    /// The frame before this one was refused so (its lines on stderr are said once, not at each ask).
    pub kernels_again: bool,
    /// The camera the last live Rendered frame was asked through, drawn or not: whether the view is held still while the
    /// live kernels are compiled (`live_kernels_there`).
    asked_view: Option<[Mat4; 2]>,
    /// The still view's pictures until the path tracer's kernels are compiled (first_light.rs).
    first_light: crate::first_light::FirstLight,
    /// Its kernel failed: the view waits for the real ones.
    first_light_off: bool,
    /// Every kernel a plain still view needs was seen made or on disk (`path_kernels_there`).
    path_kernels: bool,

    // Native Vulkan NVIDIA DLSS 4.5 Ray Reconstruction (lazy-loaded when ROSTRUM_RT_DLSS_RR=1)
    pub dlss_rr: Option<crate::dlss_rr::DlssRrState>,
    pub dlss_rr_tried: bool,
    pub dlss_rr_active: bool,
    /// ROSTRUM_RT_TIMESTAMPS=1: per-stage GPU timing of each frame, printed when its output is read back
    gpu_ts: Option<GpuTimestamps>,
    /// ROSTRUM_PERF=1: a moving Rendered picture's passes on the card, said once a gesture (live_times.rs)
    live_times: Option<LiveTimes>,
    /// The wavefront tracer's two reusable command buffers (made on its first batch)
    wf_ring: Option<CmdRing>,
    /// ROSTRUM_RT_WORKING_SPACE (rec709, the default | acescg): the space final wavefront renders carry light in
    working_space_acescg: bool,
    /// Set only while a final (non-DLSS) wavefront render builds its camera uniforms: sceneParams.z bit4
    ws_acescg_active: bool,
    /// Luna Rank 12 `rostrum:rt:spectral` (default off): final renders run the four-wavelength kernels
    spectral: bool,
    /// Set only while a spectral wavefront render builds its camera uniforms: sceneParams.z bit6
    spectral_active: bool,
    /// spectral.slang's table at SPECTRAL_BIND (None until the first spectral render; the dummy buffer is bound then)
    spectral_table_buf: Option<GpuBuffer>,
    /// The working space the last wavefront render used (the radiance cache is cleared when it changes)
    last_ws_acescg: Option<bool>,
    /// Set only while render_pathtrace_impl runs the white-furnace test on the wavefront (sceneParams.z bit0)
    wf_white_furnace: bool,
    pub dlss_jitter: [f32; 2],
    pub dlss_frame_idx: u32,
    pub has_prev_view_proj: bool,
    pub dlss_last_eye: Vec3,
    pub dlss_last_fwd: Vec3,
    pub dlss_last_mode: i32,
    pub dlss_last_dims: (u32, u32),

    /// Live viewport AI denoise (`rostrum:rt:viewport_dlss`, rt_set_viewport_dlss): DLSS-RR in render_interactive_ex
    /// on an RTX GPU, else SVGF + OIDN idle-refine as before. Default Auto.
    pub viewport_dlss_mode: crate::dlss_rr::ViewportDlssMode,
    /// Auto's Quality <-> Native state (dlss_rr::ViewportDlssPolicy)
    vp_dlss_policy: crate::dlss_rr::ViewportDlssPolicy,
    /// DLSS-RR failed in the viewport (NGX missing / init / evaluate): SVGF from then on, said once
    vp_dlss_failed: bool,
    /// the last viewport frame was DLSS-RR's (it owns the viewport's VRAM: SVGF's extra images and the ReSTIR
    /// reservoirs are freed)
    vp_dlss_active: bool,
    /// DLSS frames since the viewport (re)entered DLSS-RR; 0 = the next one resets the history
    vp_dlss_frames: u32,
    /// NGX takes a smaller render subrect of a full-size feature (one history for Quality and Native); false after it
    /// refused once: a feature per tier, reset on each switch
    vp_dlss_dynamic_res: bool,
    /// the NGX feature's input size and mode the viewport last configured
    vp_dlss_last_cfg: (u32, u32, i32),
    vp_dlss_last_out: (u32, u32),
    vp_last_eye: Vec3,
    vp_last_fwd: Vec3,
    vp_last_eye_step: f32,
    vp_last_fov_scale: f32,
    vp_last_ortho: bool,
    /// (meshes, triangles) the last DLSS frame drew: a change is a topology rebuild (reset); a sculpt stroke or a
    /// transform drag keeps it
    vp_topology: (usize, usize),
    vp_last_time: Option<std::time::Instant>,
    /// While set, render_pathtrace_impl keeps the frame targets at this (the viewport's) size and traces a smaller
    /// width x height into their top left (DLSS Quality's input, dynamic resolution)
    viewport_trace_targets: Option<(u32, u32)>,
    /// the viewport's per-frame DLSS trace: no per-frame size / tiling log lines
    vp_quiet: bool,
    /// Set for the whole of render_interactive_ex: a wavefront render under it is a live-viewport frame (idle
    /// refine), whose path pool is capped by interactive_path_cap so no batch outlasts Windows' 2 s TDR watchdog.
    /// Finals never see it (their pool stays uncapped).
    wf_interactive: bool,

    // Tier 2: Wavefront path tracer queues + Zero-Copy Win32 OIDN shared buffer (bindings 35..40)
    // Mode-exclusive lazy reservoirs (bindings 18, 29)
    /// Two frames of them (gi_parity)
    pub di_res: Option<GpuBuffer>,
    pub di_px_capacity: u32,
    /// Two frames of them (gi_parity)
    pub gi_res: Option<GpuBuffer>,
    pub gi_px_capacity: u32,
    /// Which half of di_res and gi_res (each holds 2 frames) the interactive ReSTIR passes write this frame;
    /// the other half is last frame's, read by temporal reuse. Flips once per interactive frame.
    pub gi_parity: u32,
    pub wf_state_buf: Option<GpuBuffer>,
    pub wf_hits_buf: Option<GpuBuffer>,
    pub wf_shadows_buf: Option<GpuBuffer>,
    /// Luna (e): the spectral shadow side records (WF_SHADOW_SPEC_BIND; wf_shadow_cap entries, spectral finals only)
    pub wf_shadow_spec_buf: Option<GpuBuffer>,
    pub wf_queues_buf: Option<GpuBuffer>,
    pub wf_counters_buf: GpuBuffer,
    /// M4: guide.slang's parameter block (binding 43; device-local, written with vkCmdUpdateBuffer between batches)
    guide_params_buf: GpuBuffer,
    /// M5-B §5: caustics_vcm.slang's `CvParams` (binding 72, host-visible, all zero = the module's defaults:
    /// spec roughness 0.08, Newton tolerance 5e-4, accept 4e-3, focus clamp 24, result clamp 32)
    caustic_params_buf: GpuBuffer,
    /// Luna M5 Slice D: the photon map, made when the scene has caustic glass / smooth mirrors lit by point-like
    /// lights (dummy_buf at 73..76 otherwise).
    caustic_photons_buf: Option<GpuBuffer>,
    caustic_heads_buf: Option<GpuBuffer>,
    caustic_counters_buf: Option<GpuBuffer>,
    caustic_light_cdf_buf: Option<GpuBuffer>,
    /// Photon passes since the photon map's scene last changed (the SPPM radius schedule).
    caustic_pass_index: u32,
    /// Wave 15: while a photon map is live, its CvParams words and initial gather radius r0, so the wavefront
    /// re-traces the map with a fresh seed (and the next SPPM radius) at every sample-round checkpoint.
    caustic_round: Option<([u32; 20], f32)>,
    /// M4: per-mesh object-space bounds (vertex count, min xyz, max xyz) for the scene AABB
    mesh_local_aabb: HashMap<u64, (usize, [f32; 6])>,
    /// M4: the shot's scene AABB, grown (never shrunk) while the same meshes render, so the Morton sort's and the
    /// guiding grid's cells never move under an animated shot; (mesh count it was built for, min xyz, max xyz)
    scene_aabb: Option<(usize, [f32; 6])>,
    /// M4: what the next render's Init prelude writes into guide_params_buf (checkpoints update table.z / .w)
    guide_params_cpu: GuideParamsGpu,
    /// M4 path guiding buffers (bindings 44..48, sized by vram_budget::plan; None = guiding never ran)
    guide_cells_buf: Option<GpuBuffer>,
    guide_stats_buf: Option<GpuBuffer>,
    guide_accum_buf: Option<GpuBuffer>,
    guide_samples_buf: Option<GpuBuffer>,
    guide_count_buf: Option<GpuBuffer>,
    /// slots in guide_cells_buf and training samples guide_samples_buf holds (0 when None)
    guide_slots: u32,
    guide_sample_cap: u32,
    /// `rostrum:rt:path_guiding` (default on; see path_guiding_wanted)
    path_guiding: bool,
    /// LUNA-NEXT follow-up (b): the wavefront render in progress is a live-viewport idle-refine frame (set only around
    /// that call in render_interactive_frame): it trains the guide (idle_guiding_wanted)
    idle_guide_frame: bool,
    /// the guide table holds the current still view's idle training (the next idle frame continues it)
    idle_guide_live: bool,
    /// idle-refine samples per pixel traced since the table's last fit (idle_guide_fit_due)
    idle_guide_spp: u32,
    /// LUNA-NEXT rank 6: set by render_wavefront_sliced to the whole render's samples per pixel while its time slices
    /// run (each slice traces only its share): every per-render choice (light split, path guiding) is the render's
    motion_render_spp: Option<u32>,
    /// LUNA-NEXT rank 6: the host's own slice loop (core hydra.cpp, deforming scenes: one Hydra render per slice,
    /// accumulated) names its whole render's samples per pixel here (rt_set_render_samples; None = not in one): its
    /// slices decide and share the guide table as the in-engine slices do
    host_render_spp: Option<u32>,
    /// the guide table holds this sliced render's training so far (the next slice continues it)
    slice_guide_live: bool,
    /// samples per pixel the slices traced since the table's last fit (slice_guide_fit_due)
    slice_guide_spp: u32,
    /// sliced renders accumulated since the last reset: each rotates the slices' shutter times (slice_time)
    motion_accum_round: u32,
    /// Wave 8 `rostrum:rt:noise_threshold` (Cycles' adaptive_threshold, default 0.01; 0 = adaptive sampling off) and
    /// `rostrum:rt:min_samples` (0 = automatic): the wavefront resolve's adaptive test (wf_adaptive_push_bits)
    noise_threshold: f32,
    adaptive_min_samples: u32,
    /// Wave 8 `rostrum:rt:caustics` (default on): off = no MNEE and no caustic photon map; smooth solid glass then
    /// casts the approximate transparent shadow of rough glass (camera aov_flags bit 128) instead of a black one
    caustics: bool,
    /// M4 `rostrum:rt:deep_samples` (default off): final wavefront renders keep a DeepPixelList per pixel in
    /// deep_buf (DEEP_RECORD_BYTES each, deep_w x deep_h), read by read_deep_samples
    deep_samples: bool,
    /// Wave 24: this render's OIDN albedo / normal guides are never read (lib.rs rt_render_frame sets it for the one
    /// call: a frame read back at once, not denoised, no albedo / normal AOV; motion-blur slices that a later call
    /// denoises read nothing back, so they keep them). csWfExit then skips their atomics (WF_P2_NO_GUIDES).
    pub wf_skip_guides: bool,
    deep_buf: Option<GpuBuffer>,
    deep_w: u32,
    deep_h: u32,
    /// M4 `rostrum:rt:temporal_denoise` (default off) and its state (made on the first frame that runs it)
    temporal_denoise: bool,
    temporal: Option<TemporalDenoiser>,
    /// Per-pixel sums of the streaming wavefront (binding 42, WF_SUM_STRIDE floats per pixel) + the active-pixel
    /// list lives in wf_queues_buf after the 6 queues.
    pub wf_accum_buf: Option<GpuBuffer>,
    /// Path slots (P) the pool buffers hold.
    pub wf_pool_capacity: u32,
    /// Shadow queue entries wf_shadows_buf holds (fused + MNEE queues).
    pub wf_shadow_cap: u32,
    /// Frame pixels the sums / active list hold.
    pub wf_frame_px: u32,
    /// Host-visible copy of the wavefront round status (counters 168..171), one 16-byte row per ring slot.
    pub wf_status_rb: GpuBuffer,
    /// The last VRAM budget plan of a wavefront render (its OIDN part sizes the denoiser that follows).
    pub wf_vram_plan: Option<crate::vram_budget::VramPlan>,
    pub oidn_shared_buf: Option<GpuBuffer>,
    pub oidn_shared_w: u32,
    pub oidn_shared_h: u32,
    pub oidn_shared_plane_bytes: usize,
    pub oidn_flag_rb: GpuBuffer,
    pub oidn_shared_disabled: bool,

    // Tier 3: 3D Spatial Light Grid (binding 41) & Tier 4 persistent hash cache tracking
    pub light_grid_buf: Option<GpuBuffer>,
    /// The tables a light's points are drawn by (binding 19), and where each lies: a light that moves leaves them alone
    light_tables_buf: Option<GpuBuffer>,
    light_tables: BTreeMap<Table, u32>,
    pub hash_cache_dirty: bool,
    pub cinema_post: Option<crate::cinema_post::CinemaPostState>,
    pub cinema_post_params: crate::cinema_post::CinemaPostParams,
    /// Screen-space Shoot Line Style settings (replaces Grease Pencil lineArt modifier).
    pub line_style: crate::line_style::LineStyle,
    /// The inverse of the last path-traced frame's Vulkan-depth projection (build_camera_uniforms): Luna finals' line
    /// taper reads planar depth from the window depth through it, as the viewport does (line_style.slang DEPTH_WINDOW).
    line_inv_proj: [[f32; 4]; 4],
    /// The Line Style over the live Rendered view (line_gpu.rs LinePtGpu), made by the first such frame with lines.
    line_pt: Option<crate::line_gpu::LinePtGpu>,
    line_pt_failed: bool,
    /// out_color holds lines drawn by line_pt over a progressive frame: its clean colour is put back before the next
    /// trace continues from it (render_pathtrace_impl), and finals' read-back draws no second set.
    line_pt_drawn: bool,
    /// The progressive accumulation's means (out_color as the trace left it), kept while the viewport shows something
    /// else in out_color: a held denoised picture (show_held_picture) or the Line Style. The trace's continue mode
    /// rebuilds its sums from out_color, so render_pathtrace_impl puts these back first (restore_accumulation).
    accum_keep: Option<GpuImage>,
    /// out_color holds a display picture over the kept accumulation (accum_keep is the truth).
    display_over_accum: bool,
    /// Wave 24: CinemaPostState::new failed once (no retry every frame).
    cinema_post_failed: bool,
    /// Luna rank 15: the GPU Catmull-Clark dicer (subdiv_gpu.rs), made on the first rt_subdiv_gpu_* call.
    pub subdiv_gpu: Option<crate::subdiv_gpu::SubdivGpu>,
    /// SubdivGpu::new failed once: hydra dices on the CPU from then on (no retry per mesh).
    pub subdiv_gpu_failed: bool,
    pub pipeline_cache_store: PersistentPipelineCache,

    // Luna Raster (raster.rs): the viewport's solid / wireframe / pick pass, and the deferred BLAS / TLAS.
    /// `rostrum:rt:view_mode`; `Rendered` (the path tracer) until the host says otherwise.
    pub view_mode: ViewMode,
    pub raster_opts: RasterOptions,
    raster: Option<RasterState>,
    raster_failed: bool,
    /// The next raster frame is the window's shared picture with smooth edges on: (the mean starts over, its frames).
    /// Set by render_raster, taken by render_raster_once.
    raster_live: Option<(bool, u32)>,
    /// What the last raster frame was drawn as while Material's shaders are compiled aside (raster_pipes.rs): the view it
    /// showed and whether by the small shader. A change is another picture (the live mean starts over, picks are asked again).
    raster_drawn: Option<(ViewMode, bool)>,
    /// The same of the last pick frame.
    raster_pick_drawn: Option<(ViewMode, bool)>,
    /// The frames of one averaged picture are all drawn as its first one was.
    raster_as_first: bool,
    raster_draws: Vec<RasterDraw>,
    /// The camera and size of the last raster frame (its pick target's picture): a pick through the same one
    /// reads it as it is (raster::pick_frame_plan).
    last_raster: Option<RasterCam>,
    /// Object ids (`& PICK_ID_MASK`, sorted, deduplicated) render_raster leaves out: set only while
    /// pick_prepare_hiding draws its pick frame.
    pick_hidden: Vec<u32>,
    /// The same for single items of a mesh several share (sorted).
    pick_hidden_places: Vec<HiddenPlace>,
    /// The items the view shows In front (rt_set_raster_front): object ids and places as pick_hidden's.
    raster_front: (Vec<u32>, Vec<HiddenPlace>),
    /// What the window outlines (rt_set_outline, outline.rs sorted_marks), and one more at each change of it.
    outline_marks: Vec<OutlineMark>,
    outline_serial: u64,
    /// The frame being drawn is one of several averaged, and not the last: no outline yet.
    outline_later: bool,
    /// The last live picture has an outline: true = on the card, for the window's device; false = for the processor.
    outline_shown: Option<bool>,
    /// A pick-only raster frame is being drawn (pick_prepare_hiding): it fills the pick target and depth only, never
    /// the presentation images (they may hold a shared picture the view hasn't taken yet, or the path tracer's).
    pick_frame: bool,
    /// Hydra's face for each triangle, per mesh id (rt_set_mesh_face_map): pick texels' elements become Hydra
    /// faces (elementId), as Storm reports them. A mesh without one keeps its triangle index.
    face_maps: HashMap<u64, Vec<u32>>,
    raster_mask_dirty: bool,
    /// The analytic lights for raster's material mode (the path tracer's light_buf is its light tree, emissive
    /// meshes included, and is only built when it traces).
    raster_light_buf: Option<GpuBuffer>,
    raster_lights_dirty: bool,
    /// Bumped when what casts shadows changed (geometry, instances, materials' cut-outs, a sculpt step): Luna
    /// Raster's shadow maps are drawn again (raster_shadow.rs keys).
    shadow_casters_serial: u64,
    /// The scene box the shadow maps were fitted to, and the casters serial it was measured at.
    shadow_bounds: Option<(u64, [f32; 6])>,
    /// Deferred depth decals (rt_set_raster_decals), uploaded into the raster state when dirty.
    raster_decals: Vec<GpuRasterDecal>,
    raster_decals_dirty: bool,
    /// The same decals for the path tracer (decal_pt.slang gPtDecals at PT_DECALS_BIND), uploaded when dirty;
    /// `pt_decal_count` is what the buffer holds (gCam.clipParams.z; 0 = none, the shade reads nothing).
    pt_decal_buf: Option<GpuBuffer>,
    pt_decal_count: u32,
    pt_decals_dirty: bool,
    /// Bumped whenever the dome picture changes: the raster prefiltered dome is made again (raster::env_key).
    dome_serial: u64,
    /// Slices of vertex_buf / index_buf per mesh (instance order), kept for a deferred BLAS build.
    scene_ranges: Vec<MeshRange>,
    /// Where each mesh lies in the geometry buffers, and what of it is written there (upload_scene_geometry).
    geometry: SceneGeometry,
    /// A number per mesh for what its geometry holds: the same number, nothing to write and the BLAS stays.
    stamps: Stamps,
    /// What instance_buf holds (put_instances writes the difference; empty: unknown).
    instance_held: Vec<GpuInstance>,
    /// A TLAS out of use while the scene is uploaded, for the next build to build in (Tlas::build).
    tlas_kept: Option<Tlas>,
    /// Each range's BLAS in `blases` (ranges of one shape have the same), and what it was built from (parallel to
    /// `scene_ranges`).
    blas_at: Vec<usize>,
    blas_keys: Vec<BlasMade>,
    /// BLASes no range has now, for the next build to take back when a mesh of their shape is drawn (build_accel).
    kept_blases: HashMap<BlasMade, Blas>,
    /// The soft path's tree of each mesh, with the stamp of the triangles it was built from (build_soft_accel).
    soft_blases: HashMap<u64, crate::cwbvh::BlasBlock>,
    /// A number per clay mask (set_mesh_mask_shade), so raster's mask buffer takes only the changed ones.
    mask_stamps: HashMap<u64, u64>,
    /// Luna M5 Slice E: per mesh, each instance's shutter-open / shutter-close transform (row-major 3x4), from
    /// rt_set_mesh_motion_transforms. Used only while `motion_slices > 1`.
    mesh_motion: HashMap<u64, Vec<crate::accel::MotionTransformPair>>,
    /// LUNA-NEXT rank 6: the meshes that change shape over the shutter (rt_set_mesh_deform_motion): deformation blur on top
    /// of the transform slices (apply_deform_slice).
    shutter: Option<crate::shutter::Shutter>,
    /// What the light tree has of each glowing shape (its stamp) in each way it is stretched (glow.rs).
    glow: HashMap<(u64, crate::glow::Stretch), crate::glow::GlowShape>,
    /// Curves / points carrying authored per-curve or per-point colour (`MESH_FLAG_PRIM_COLOR`).
    mesh_prim_color: HashSet<u64>,
    /// Generic custom primvars per mesh (rt_set_mesh_primvars), packed into `attr_table_buf` / `attr_data_buf`.
    mesh_primvars: HashMap<u64, MeshPrimvarsCpu>,
    attr_table_buf: Option<GpuBuffer>,
    attr_data_buf: Option<GpuBuffer>,
    attr_bufs_dirty: bool,
    /// LUNA-NEXT rank 14: the alpha coverage grid of each texture the host added with its pixels (lib.rs
    /// rt_add_texture_*; not the disk-cached ones), what opacity micromaps are baked from (omm.rs).
    /// With a serial of its own each, as a slot is used again (OmmKey).
    texture_coverage: HashMap<u32, (u64, Arc<crate::omm::Coverage>)>,
    coverage_serial: u64,
    /// The BLASes built with a micromap: their instances drop FORCE_NO_OPAQUE, which would override its states.
    omm_blases: HashSet<vk::DeviceAddress>,
    /// Luna M5 Slice E: time slices per wavefront render (1 = no in-engine motion blur; rt_set_motion_slices).
    motion_slices: u32,
    /// The only range is the empty scene's placeholder triangle (Vulkan needs a non-empty TLAS); raster skips it.
    has_placeholder_mesh: bool,
    /// The geometry buffers are newer than the BLAS / TLAS (or there are none): build before tracing.
    accel_pending: bool,
    /// Sculpt fast path (update_mesh_verts): meshes that took a vertex-only update. The first refit of one whose
    /// BLAS was built static (compacted, no ALLOW_UPDATE) rebuilds that one BLAS updatable; later edits refit it
    /// in place. Kept until the mesh is removed.
    dynamic_meshes: HashSet<u64>,
    /// Vertex runs (mesh id, first vertex in the mesh, count) written into MeshCpu.vertices that vertex_buf has
    /// not seen yet; flush_vert_patches copies them in one submit. A full upload (scene_dirty) drops them.
    vert_patches: Vec<(u64, u32, u32)>,
    /// Clays' runs (patch_mesh) the card has not seen; flush_clay_patches queues them ahead of the frame. As above.
    clay_patches: crate::clay_mesh::PatchQueue,
    /// The meshes `patch_mesh` changes: written in place, but by runs that come with their data, so no copy is kept here.
    clays: HashSet<u64>,
    /// Clays' strokes on the card (clay_card.rs), from the first one on; whether its kernels couldn't be made.
    clay_cards: Option<crate::clay_card::ClayCards>,
    clay_cards_failed: bool,
    /// Of `blas_refit_pending`, the meshes whose triangles turned, and which (first, count): a refit keeps the old ones, so
    /// they are built again.
    blas_turned: HashMap<u64, crate::clay_tree::Runs>,
    /// The clays traced in parts (clay_tree.rs), their place in `blases` empty meanwhile (`Blas::none`).
    clay_trees: HashMap<u64, ClayTree>,
    /// Meshes whose vertex_buf slice changed after their BLAS was built: refit_dynamic_blases refits them (and the
    /// TLAS) before the path tracer next traces. A full accel build drops them.
    blas_refit_pending: HashSet<u64>,
    /// Meshes whose BLAS was refitted since it was built, and how many pictures nothing of it has moved
    /// (tighten_blases builds them well then).
    blas_loose: HashSet<u64>,
    loose_for: u32,
    /// Instance transforms changed since instance_buf was written (raster rewrites it without a TLAS refit).
    instances_dirty: bool,
    /// Raster consumed scene / material changes the path tracer's derived data (emissive light tree, hash
    /// cache) has not seen yet.
    rt_derived_stale: bool,
    /// M5-A XPU: first QMC sample index of this device's share of a multi-device frame (`[s0..s1)`, sent to the
    /// wavefront in CameraUniforms.aovFlags.x bits 8..31); 0 for every single-device render.
    pub xpu_sample_base: u32,
    /// M5-A XPU: the other GPUs of a `ROSTRUM_RT_DEVICES` multi-GPU render, each a full renderer on its own Vulkan
    /// device holding a copy of this scene (lib.rs forwards every scene call to them; xpu_render.rs renders with
    /// them). Empty = single device.
    pub xpu_peers: Vec<RtRenderer>,
    /// Luna rank 16 XPU: the deep records of the last multi-device frame, merged over every device (xpu.rs
    /// XpuDeepMerger): (width, height, records). read_deep_samples hands these out instead of this device's own
    /// slice; any later render clears them.
    pub xpu_deep_merged: Option<(u32, u32, Vec<u8>)>,
}

impl RtRenderer {
    pub fn new(export_win32: bool) -> Result<Self, String> {
        let private = || crate::kernel_helper::os::private_bytes() >> 20;
        let before = private();
        let ctx = VkContext::new()?;
        let device = private();
        let r = Self::with_context(ctx, export_win32)?;
        if perf_info_on() {
            // (what the view costs before it draws anything: the driver's own share of it is in no other line)
            eprintln!("perf-info 3d mem at=start in=process private={before} with-luna-device={device} with-luna={}", private());
        }
        Ok(r)
    }

    /// A renderer on the GPU at `index` (`vkEnumeratePhysicalDevices` order): an XPU peer device. No GL interop
    /// export (only the primary device presents).
    pub fn new_for_device(index: u32) -> Result<Self, String> {
        Self::with_context(VkContext::new_for_device(index)?, false)
    }

    /// What the kernel helper compiles with (kernel_helper.rs): a renderer on the card at `index` that draws nothing and
    /// stays for as long as the program does. Err too when its cache files would have other names than `cache_key`'s.
    pub fn compiler(index: u32, cache_key: &str) -> Result<impl Fn(&str) -> Result<(), String> + Send + Sync + 'static, String> {
        let r = Box::leak(Box::new(Self::new_for_device(index)?));
        let store = &r.pipeline_cache_store;
        if store.dir.is_none() || store.key_prefix != cache_key {
            return Err(format!("its disk cache is {:?}, asked for {cache_key}", store.key_prefix));
        }
        let trace = r.kernels.compiler();
        let state = Box::leak(Box::new(RasterState::new(&r.ctx, store.kernel_files())?));
        let raster = state.pipes.compiler();
        Ok(move |kernel: &str| if kernel.starts_with("raster_") { raster(kernel) } else { trace(kernel) })
    }

    /// Every RT_EXTRA_PIPES entry in `keys` made (before any command buffer is recorded): the ones not made yet from the
    /// kernel bank, which this frame waits for, or, a window's, not (`no_wait`): then `kernels_pending` and an error that
    /// only says to ask again.
    pub fn ensure_extra_pipes(&mut self, keys: &[&str]) -> Result<(), String> {
        let missing: Vec<String> = keys.iter().filter(|k| !self.extra_pipes.contains_key(**k)).map(|k| k.to_string()).collect();
        if missing.is_empty() {
            return Ok(());
        }
        let t_shader = std::time::Instant::now();
        let wait = self.kernel_wait();
        let made = self.kernels.ask(&missing, wait);
        self.last_timings.shader_ms += t_shader.elapsed().as_secs_f64() * 1000.0;
        let Some(made) = made? else {
            self.kernels_pending = true;
            return Err(KERNELS_PENDING.into());
        };
        self.extra_pipes.extend(made);
        Ok(())
    }

    fn kernel_wait(&self) -> Wait {
        if self.no_wait && self.wf_interactive { Wait::Never } else { Wait::ForAll }
    }

    /// Whether the live Rendered view's kernels are made (read back from disk here), or this frame waits for them anyway;
    /// false: they are being compiled behind the path tracer's.
    fn live_kernels_there(&mut self) -> Result<bool, String> {
        let live = trace_kernels::LIVE;
        // (nothing is kept on disk: made ahead they would be thrown away, so they are asked for as before)
        if self.kernel_wait() == Wait::ForAll || !self.kernels_kept() || live.iter().all(|k| self.extra_pipes.contains_key(*k)) {
            return Ok(true);
        }
        // (a view's first picture waits the moment they take to read back; one drawn without them so far takes them once
        // they are in hand, and never waits)
        if !self.live_missing && live.iter().all(|k| self.extra_pipes.contains_key(*k) || self.kernels.on_disk(k)) {
            return self.ensure_extra_pipes(live).map(|_| true);
        }
        Ok(self.live_kernels_look())
    }

    /// Whether the live Rendered view's kernels are in hand. On disk: they are read back on the bank's workers, for a later
    /// look. Not there: compiled behind the path tracer's. Nothing is waited for.
    fn live_kernels_look(&mut self) -> bool {
        let missing: Vec<String> =
            trace_kernels::LIVE.iter().filter(|k| !self.extra_pipes.contains_key(**k)).map(|k| k.to_string()).collect();
        if missing.is_empty() {
            return true;
        }
        if !missing.iter().all(|k| self.kernels.on_disk(k)) {
            self.kernels.ahead(missing);
            return false;
        }
        match self.kernels.ask(&missing, Wait::Look) {
            Ok(Some(made)) => {
                self.extra_pipes.extend(made);
                true
            }
            Ok(None) => false,
            Err(_) => true, // (the picture asks for it again and says why it failed)
        }
    }

    /// Whether a moving Rendered view can be drawn as itself now (`rt_moving_ready`): a question, no picture. It lays
    /// nothing, builds nothing and waits for nothing, so the host may ask it at each step of a gesture.
    pub fn moving_ready(&mut self) -> bool {
        !self.live_missing || !self.kernels_kept() || self.live_kernels_look()
    }

    /// Material's pipelines read back while the view stands still, on the bank's workers: Material is what draws the view
    /// when it moves until the live kernels are there, and made inside the gesture's first picture they held it 38 ms.
    fn stand_in_ahead(&mut self) {
        let ribbons = self.raster_draws.iter().filter(|d| d.kind == DrawKind::Ribbon).count();
        let enough = self.core_is_enough(ribbons);
        let volumes = self.volumes.len() as u32;
        let Some(raster) = self.raster.as_mut() else { return };
        let Some(plan) = stand_in_plan(ribbons, raster.decal_count(), volumes) else { return };
        if !raster.pipes.look(&needed(&plan, enough)) && !enough {
            raster.pipes.look(&needed(&plan, true)); // (the small shader draws until the whole one is compiled)
        }
    }

    /// Nothing in the scene needs node graphs or the BSDF's rarer lobes: Material's small shader draws the same picture.
    fn core_is_enough(&self, ribbons: usize) -> bool {
        self.svm_nodes.is_empty() && !self.materials.iter().any(crate::types::material_needs_ext_bsdf) && ribbons == 0
    }

    /// Whether every kernel a plain still view needs is made, or compiled before and on disk.
    fn path_kernels_there(&mut self) -> bool {
        self.path_kernels = self.path_kernels || trace_kernels::FIRST.iter().all(|k| self.kernel_there(k));
        self.path_kernels
    }

    /// The small kernel asked for before the path tracer's, while those are still to compile: it is what draws meanwhile.
    fn ask_first_light(&mut self) {
        if self.kernel_wait() == Wait::ForAll || self.first_light_off || self.path_kernels_there() {
            return;
        }
        let pending = self.kernels_pending;
        let _ = self.ensure_extra_pipes(&[crate::first_light::kernel(!self.mesh_curves.is_empty())]);
        self.kernels_pending = pending; // (only this frame's own kernels are waited for)
    }

    /// What is made ahead is kept for the frame that asks: the disk cache is on.
    fn kernels_kept(&self) -> bool {
        self.pipeline_cache_store.dir.is_some()
    }

    /// The window opened: what a view and then a render will need is compiled now, a kernel at a time behind whatever a
    /// frame asks for. One already on disk costs nothing.
    pub fn kernels_ahead(&mut self) {
        self.prepare_raster();
        self.bending_ahead();
        if no_prewarm() || self.pipeline_cache_store.dir.is_none() {
            return;
        }
        self.kernels.ahead(kernels_in_order(self.ctx.supports_atomic_float_add, self.ctx.hw_ser));
    }

    /// The RT_EXTRA_PIPES pipeline `key`, compiled on first use.
    pub fn extra_pipe(&mut self, key: &str) -> Result<vk::Pipeline, String> {
        self.ensure_extra_pipes(&[key])?;
        Ok(self.extra_pipes[key].pipeline)
    }

    /// `key`'s pipeline where the frame dispatches it, else null (never bound).
    fn pipe_if(&mut self, used: bool, key: &str) -> Result<vk::Pipeline, String> {
        if used { self.extra_pipe(key) } else { Ok(vk::Pipeline::null()) }
    }

    /// A shade queue's kernel: its SER launch, or the compute pipeline where it has none; neither for a queue not `used`.
    fn shade_pipe(&mut self, used: bool, key: &str) -> Result<(vk::Pipeline, Option<crate::ser::SerLaunch>), String> {
        let ser = if used { self.ser_pipe(key) } else { None };
        Ok((self.pipe_if(used && ser.is_none(), key)?, ser))
    }

    /// Whether `key`'s queue shades by its SER build: the device has SER, there is one, and it did not fail to build.
    fn shades_by_ser(&self, key: &str) -> bool {
        self.ctx.hw_ser && crate::ser::has_ser(key) && !matches!(self.ser_pipes.get(key), Some(None))
    }

    /// Whether `key` can be drawn with now: made, or compiled before and on disk.
    fn kernel_there(&self, key: &str) -> bool {
        let k = device_key(key, self.ctx.supports_atomic_float_add, self.shades_by_ser(key));
        self.extra_pipes.contains_key(&k) || matches!(self.ser_pipes.get(key), Some(Some(_))) || self.kernels.on_disk(&k)
    }

    /// The SER launch of compute shade kernel `key` (LUNA-NEXT rank 3, ser.rs), made on first use: None on a device
    /// without hardware SER (vk_ctx `hw_ser`), for a kernel with no SER variant, or when its pipeline failed to build
    /// (said once; the queue then shades on compute with the software sorts, as before).
    pub fn ser_pipe(&mut self, key: &str) -> Option<crate::ser::SerLaunch> {
        self.ensure_ser_pipes(&[key]).ok()?;
        self.ser_pipes.get(key)?.as_ref().map(|p| p.launch())
    }

    /// The SER builds of `keys` made, as `ensure_extra_pipes` makes the compute ones (nothing without hardware SER).
    fn ensure_ser_pipes(&mut self, keys: &[&str]) -> Result<(), String> {
        if !self.ctx.hw_ser {
            return Ok(());
        }
        let t_shader = std::time::Instant::now();
        let (mut pending, wait) = (false, self.kernel_wait());
        for &key in keys {
            if self.ser_pipes.contains_key(key) || !crate::ser::has_ser(key) {
                continue;
            }
            let made = match self.kernels.ask(&[format!("{key}{SER_KEY}")], wait) {
                Ok(None) => {
                    pending = true;
                    continue;
                }
                Ok(Some(mut v)) => match v.pop() {
                    Some((_, p)) => crate::ser::SerShadePipeline::new(&self.ctx, p.pipeline, p.module),
                    None => Err("no pipeline came back".into()),
                },
                Err(e) => Err(e),
            };
            if let Err(e) = &made {
                eprintln!("[rostrum-rt] SER shade kernel {key}: {e}; that queue shades on compute");
            }
            self.ser_pipes.insert(key.to_string(), made.ok());
        }
        self.last_timings.shader_ms += t_shader.elapsed().as_secs_f64() * 1000.0;
        if pending {
            self.kernels_pending = true;
            return Err(KERNELS_PENDING.into());
        }
        Ok(())
    }

    fn with_context(ctx: VkContext, export_win32: bool) -> Result<Self, String> {
        let mut ctx = ctx;
        // Persistent driver pipeline cache: after the first start, pipelines come from the driver's
        // cached binaries (keyed by GPU / driver / shader set; see pipeline_cache.rs).
        let pipeline_cache_store = PersistentPipelineCache::open(
            &mut ctx,
            shader_set_hash(&[&[
                crate::first_light::SPV, crate::first_light::SPV_STRANDS,
                SPV_GBUFFER,
                SPV_RESTIR_DI_INIT, SPV_RESTIR_DI_TEMP, SPV_RESTIR_DI_SPAT, SPV_INDIRECT_GI, SPV_HASH_CACHE_RESOLVE, SPV_RESTIR_GI_TEMP, SPV_RESTIR_GI_SPAT,
                SPV_SVGF_TEMPORAL, SPV_SVGF_ATROUS, SPV_COMPOSITE, SPV_OIDN_PACK, SPV_OIDN_UNPACK,
                SPV_WF_REFILL, SPV_WF_RESOLVE, SPV_WF_INTERSECT, SPV_WF_INTERSECT_MEDIA, SPV_WF_INTERSECT_OPAQUE,
                SPV_WF_SHADE_CORE, SPV_WF_SHADE_CORE_NOC, SPV_WF_SHADE_EXT, SPV_WF_SHADE_SVM_CORE8, SPV_WF_SHADE_SIMPLE, SPV_WF_SHADE_SVM_FAST, SPV_WF_SHADE_SVM_FAST16,
                SPV_WF_SHADE_SVM_FAST8, SPV_WF_SHADE_SVM_SSS, SPV_WF_SHADE_SVM_SSS16, SPV_WF_SHADE_SVM_SSS8,
                SPV_WF_SHADE_SVM, SPV_WF_SHADE_SVM_HAIR16, SPV_WF_SHADE_SVM_HAIR8, SPV_WF_SHADOW, SPV_WF_SHADOW_MNEE,
                SPV_WF_SHADOW_OPAQUE,
                SPV_WF_SHADOW_AF, SPV_WF_SHADOW_MNEE_AF, SPV_WF_SHADOW_OPAQUE_AF, SPV_WF_EXIT, SPV_WF_EXIT_AF,
                SPV_WF_SORT_COUNT, SPV_WF_SORT_PREFIX, SPV_WF_SORT_SCATTER, SPV_WF_MSORT_COUNT,
                SPV_WF_MSORT_PREFIX, SPV_WF_MSORT_SCATTER, SPV_WF_INTERSECT_AOV, SPV_WF_SHADE_CORE_AOV,
                SPV_WF_SHADE_EXT_AOV, SPV_WF_SHADE_SIMPLE_AOV, SPV_WF_SHADE_SVM_AOV, SPV_WF_SHADOW_MEDIA,
                SPV_WF_SHADOW_MEDIA_AF, SPV_WF_SHADOW_AOV, SPV_WF_SHADOW_AOV_AF, SPV_WF_EXIT_AOV, SPV_WF_EXIT_AOV_AF,
                SPV_WF_INTERSECT_AOV_NOMEDIA, SPV_WF_SHADOW_AOV_LEAN, SPV_WF_SHADOW_AOV_LEAN_AF,
                SPV_WF_SHADE_SVM_SSS8_AOV, SPV_WF_SHADE_SVM_SSS_AOV,
                SPV_WF_INTERSECT_SPECTRAL, SPV_WF_INTERSECT_AOV_SPECTRAL, SPV_WF_SHADE_SIMPLE_SPECTRAL,
                SPV_WF_SHADE_SIMPLE_AOV_SPECTRAL, SPV_WF_SHADE_SVM_SPECTRAL, SPV_WF_SHADE_SVM_AOV_SPECTRAL,
                SPV_WF_GUIDE_RECORD, SPV_WF_GUIDE_FIT, SPV_TEMPORAL_DENOISE, SPV_TEMPORAL_GUIDES_STORE,
                SPV_CAUSTIC_PHOTON_CLEAR, SPV_CAUSTIC_PHOTON_TRACE,
                // Wave 24: the cinema post's pipelines go through the same driver cache
                crate::cinema_post::SPV_POST_PREFILTER, crate::cinema_post::SPV_POST_DOWN,
                crate::cinema_post::SPV_POST_UP, crate::cinema_post::SPV_POST_COMPOSITE,
                // the Line Style's viewport pass (line_gpu.rs), made by the first frame that draws lines
                crate::line_gpu::SPV_LINE_EDGES, crate::line_gpu::SPV_LINE_COMPOSITE, crate::line_gpu::SPV_LINE_PACK,
            ][..], &crate::raster_pipes::SPVS[..], &crate::outline::SPVS[..]].concat()),
        );
        let sampler = create_linear_sampler(&ctx)?;
        let fallback_tex = GpuTexture::from_rgba8(&ctx, 1, 1, &[255, 255, 255, 255], false)?;
        let dummy_storage_img = GpuImage::new_2d(
            &ctx,
            1,
            1,
            vk::Format::R16G16B16A16_SFLOAT,
            vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            false,
        )?;
        ctx.submit_one_shot(|cmd| {
            GpuImage::transition(&ctx, cmd, dummy_storage_img.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
        })?;

        // The path tracer's set on every GPU (LUNA-NEXT rank 9): binding 0 is the TLAS with hardware RT, else the
        // CWBVH scene buffer the soft kernels walk (soft_rt.slang, `soft_*.spv`)
        let (desc_layout, pipe_layout, desc_pool, desc_set) = Self::create_descriptors(&ctx)?;
        // No compute pipeline is compiled here: every RT_EXTRA_PIPES entry (the wavefront path tracer's kernels too)
        // is made on the bank's workers, when a frame asks for it (ensure_extra_pipes) or ahead (kernels_ahead: the
        // window), so a new build's first frame costs only the kernels it runs, and a window none of that.
        let maker = KernelMaker {
            device: ctx.device.clone(),
            rt: ctx.rt_pipeline.clone(),
            layout: pipe_layout,
            hardware: ctx.supports_rt,
            files: pipeline_cache_store.kernel_files(),
        };
        let kernels = KernelBank::with_workers(maker, crate::kernel_bank::workers_here());
        let extra_pipes: HashMap<String, ComputePipeline> = HashMap::new();

        let cam_buf = GpuBuffer::new(
            &ctx,
            std::mem::size_of::<CameraUniforms>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        let dummy_buf = GpuBuffer::new_device_from_bytes(
            &ctx,
            &[0u8; 256],
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        // Wave 24: the GGX albedo split-sum table every RT kernel reads (bsdf.slang gGgxAlb)
        let ggx_alb_buf = GpuBuffer::new_device_from_bytes(
            &ctx,
            bytemuck::cast_slice(&ggx_albedo_table()),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        // HDRI alias table (dome_alias.rs); a placeholder until a dome texture is set (the shaders sample the
        // uniform sphere without one)
        let dome_cdf_buf = GpuBuffer::new_device_from_bytes(
            &ctx,
            bytemuck::cast_slice(&[0u32; 4]),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        // (its address too with hardware SER: vkCmdTraceRaysIndirectKHR reads a SER queue's width by address)
        let wf_counters_buf = GpuBuffer::new(
            &ctx,
            WF_COUNTERS_BYTES,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::INDIRECT_BUFFER
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ctx.hw_ser,
        )?;
        let guide_params_buf = GpuBuffer::new(
            &ctx,
            std::mem::size_of::<GuideParamsGpu>() as u64,
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?;
        let caustic_params_buf = GpuBuffer::new(
            &ctx,
            CAUSTIC_PARAMS_BYTES,
            // TRANSFER_DST: Wave 15's per-round photon re-trace rewrites it in the command stream
            vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        // zero = every CvParams field takes its caustics_vcm.slang default
        unsafe { std::ptr::write_bytes(caustic_params_buf.mapped, 0, caustic_params_buf.size as usize) };
        let oidn_flag_rb = GpuBuffer::new(
            &ctx,
            64,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        let wf_status_rb = GpuBuffer::new(
            &ctx,
            (16 * crate::vk_ctx::CMD_RING_SLOTS) as u64,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;

        let shares = export_win32 && ctx.supports_win32_interop;
        let sem_ready = if shares { Some(ctx.create_exportable_semaphore()?) } else { None };
        let sem_taken = if shares { Some(ctx.create_exportable_semaphore()?) } else { None };

        // Wave 24: made on the first frame that applies it (ensure_cinema_post), not at startup: 4 pipelines
        // fewer before the first frame, none at all while the post is off (every strength 0)
        let cinema_post: Option<crate::cinema_post::CinemaPostState> = None;
        let live_times = if perf_info_on() { LiveTimes::new(&ctx) } else { None };
        let gpu_ts = if crate::vk_ctx::timestamps_requested() { GpuTimestamps::new(&ctx) } else { None };
        let working_space_acescg =
            working_space_acescg_from(std::env::var("ROSTRUM_RT_WORKING_SPACE").ok().as_deref());
        Ok(Self {
            ctx,
            sampler,
            desc_layout,
            pipe_layout,
            desc_pool,
            desc_set,
            extra_pipes,
            ser_pipes: HashMap::new(),
            meshes: HashMap::new(),
            materials: vec![GpuMaterial::default()],
            lights: Vec::new(),
            analytic_lights: Vec::new(),
            has_emissive_meshes: false,
            textures: Vec::new(),
            tex_slots: crate::textures::TexSlots::default(),
            sparse_pool: None,
            sparse_pool_tried: false,
            sparse_tex: HashMap::new(),
            level_store: crate::level_store::LevelStore::from_env(),
            tex_feedback_buf: None,
            tex_residency_buf: None,
            sparse_tex_slots: 0,
            sparse_cells: Vec::new(),
            sparse_residency_dirty: false,
            sparse_prepass: false,
            tex_cone_spp: 1,
            fallback_tex,
            dummy_storage_img,
            dome_tex: None,
            dome_cdf_buf,
            dome_w: 0,
            dome_h: 0,
            dome_color: [1.0, 1.0, 1.0],
            dome_intensity: 0.0,
            dome_rot_rad: 0.0,
            dome_visible: true,
            dome_key: 0,
            dome_kept: Vec::new(),
            vertex_buf: None,
            uv1_buf: None,
            uv1_sets: HashMap::new(),
            mesh_curves: HashMap::new(),
            mesh_rides: HashMap::new(),
            rides_due: HashSet::new(),
            card_posed: HashSet::new(),
            strand_rider: None,
            rider_failed: false,
            rigs: None,
            grabs: None,
            rigs_failed: false,
            curve_buf: None,
            index_buf: None,
            instance_buf: None,
            material_buf: None,
            light_buf: None,
            cam_buf,
            hash_cache_buf: None,
            blases: Vec::new(),
            tlas: None,
            soft_scene: None,
            mesh_blas_info: Vec::new(),
            dummy_buf,
            ggx_alb_buf,
            scene_dirty: true,
            tlas_dirty: false,
            materials_dirty: true,
            lights_dirty: true,
            svm_dirty: true,
            material_held: Vec::new(),
            svm_nodes_held: Vec::new(),
            svm_data_held: Vec::new(),
            attr_table_held: Vec::new(),
            light_held: Vec::new(),
            light_grid_held: Vec::new(),
            attr_room: Room::default(),
            cutouts_dirty: false,
            lit_by: None,
            descriptors_dirty: true,
            svm_nodes: Vec::new(),
            svm_data: Vec::new(),
            svm_nodes_buf: None,
            svm_data_buf: None,
            fog_color: [0.27, 0.37, 0.48],
            fog_density: 0.0,
            fog_height: 0.0,
            fog_anisotropy: 0.3,
            volumes: Vec::new(),
            volume_voxels: Vec::new(),
            volume_buf: None,
            volume_voxel_buf: None,
            volumes_dirty: true,
            dense_volumes: Vec::new(),
            nvdb_volumes: Vec::new(),
            nvdb_bytes: Vec::new(),
            nvdb_buf: None,
            cast_shadows: true,
            transparent_bg: false,
            all_opaque_scene: false,
            aov_mask: 0,
            aov_host_mask: 0,
            aov_slot_count: 0,
            aov_slots: [u32::MAX; 22],
            dome_light_group: 0,
            mesh_links: HashMap::new(),
            item_meshes: HashSet::new(),
            light_tex_lum: HashMap::new(),
            portals: Vec::new(),
            portal_table_off: 0,
            full_indirect_detail: false,
            aov_w: 0,
            aov_h: 0,
            aov_buf: None,
            aov_readback_buf: None,
            aov_cpu: Vec::new(),
            aov_diff_cpu: Vec::new(),
            aov_spec_cpu: Vec::new(),
            aov_albedo_cpu: Vec::new(),
            aov_normal_cpu: Vec::new(),
            aperture_radius: 0.0,
            focus_distance: 1.0,
            aperture_blades: 0,
            aperture_rotation: 0.0,
            aperture_ratio: 1.0,
            filter_width: 1.5,
            pixel_filter: PIXEL_FILTER_BLACKMAN_HARRIS,
            pano_type: -1,
            fisheye_fov: std::f32::consts::PI,
            fisheye_lens: 10.5,
            ev_gain: 1.0,
            clamp_indirect: 200.0,
            clamp_direct: 0.0,
            diffuse_bounces: 0,
            glossy_bounces: 0,
            volume_bounces: -1,
            lock_accum: false,
            cancel_flag: Arc::new(AtomicBool::new(false)),
            progress_done: Arc::new(AtomicU32::new(0.0f32.to_bits())),
            targets: None,
            export_win32,
            sem_ready,
            sem_ready_out: false,
            sem_taken,
            view_copies: false,
            took_like: [None; 2],
            sizes: TwoSizes::default(),
            view_size: None,
            history_lost: false,
            frame_index: 0,
            accum_index: 0,
            prev_view_proj: Mat4::IDENTITY,
            last_camera_sig: [0.0; 32],
            last_mode_pathtrace: false,
            last_was_furnace: false,
            idle_refine_enabled: false,
            still_frames: 0,
            idle_dn_samples: 0,
            idle_dn_buf: None,
            idle_dn_off: false,
            idle_pt_off: false,
            oidn: None,
            oidn_tried: false,
            oidn_by: None,
            rendered_at: None,
            traced_pictures: 0,
            oidn_prewarm: None,
            oidn_run: None,
            still: Default::default(),
            wf_paused: None,
            wf_until: None,
            picture_shown: false,
            refining: false,
            last_timings: RtFrameTimings::default(),
            kernels,
            no_wait: false,
            kernels_pending: false,
            live_missing: false,
            kernels_again: false,
            first_light: Default::default(),
            first_light_off: false,
            path_kernels: false,
            asked_view: None,
            dlss_rr: None,
            dlss_rr_tried: false,
            dlss_rr_active: false,
            gpu_ts,
            live_times,
            wf_ring: None,
            working_space_acescg,
            ws_acescg_active: false,
            spectral: false,
            spectral_active: false,
            spectral_table_buf: None,
            last_ws_acescg: None,
            wf_white_furnace: false,
            dlss_jitter: [0.0, 0.0],
            dlss_frame_idx: 0,
            has_prev_view_proj: false,
            dlss_last_eye: Vec3::ZERO,
            dlss_last_fwd: Vec3::NEG_Z,
            dlss_last_mode: -1,
            dlss_last_dims: (0, 0),
            viewport_dlss_mode: crate::dlss_rr::ViewportDlssMode::Auto,
            vp_dlss_policy: crate::dlss_rr::ViewportDlssPolicy::default(),
            vp_dlss_failed: false,
            vp_dlss_active: false,
            vp_dlss_frames: 0,
            vp_dlss_dynamic_res: true,
            vp_dlss_last_cfg: (0, 0, -1),
            vp_dlss_last_out: (0, 0),
            vp_last_eye: Vec3::ZERO,
            vp_last_fwd: Vec3::NEG_Z,
            vp_last_eye_step: 0.0,
            vp_last_fov_scale: 0.0,
            vp_last_ortho: false,
            vp_topology: (0, 0),
            vp_last_time: None,
            viewport_trace_targets: None,
            vp_quiet: false,
            wf_interactive: false,
            di_res: None,
            di_px_capacity: 0,
            gi_res: None,
            gi_px_capacity: 0,
            gi_parity: 0,
            wf_state_buf: None,
            wf_hits_buf: None,
            wf_shadows_buf: None,
            wf_shadow_spec_buf: None,
            wf_queues_buf: None,
            wf_counters_buf,
            guide_params_buf,
            caustic_params_buf,
            caustic_photons_buf: None,
            caustic_heads_buf: None,
            caustic_counters_buf: None,
            caustic_light_cdf_buf: None,
            caustic_pass_index: 0,
            caustic_round: None,
            mesh_local_aabb: HashMap::new(),
            scene_aabb: None,
            guide_params_cpu: GuideParamsGpu::default(),
            guide_cells_buf: None,
            guide_stats_buf: None,
            guide_accum_buf: None,
            guide_samples_buf: None,
            guide_count_buf: None,
            guide_slots: 0,
            guide_sample_cap: 0,
            path_guiding: true,
            idle_guide_frame: false,
            idle_guide_live: false,
            idle_guide_spp: 0,
            motion_render_spp: None,
            host_render_spp: None,
            slice_guide_live: false,
            slice_guide_spp: 0,
            motion_accum_round: 0,
            noise_threshold: 0.01,
            adaptive_min_samples: 0,
            caustics: true,
            temporal_denoise: false,
            deep_samples: false,
            wf_skip_guides: false,
            deep_buf: None,
            deep_w: 0,
            deep_h: 0,
            temporal: None,
            wf_accum_buf: None,
            wf_pool_capacity: 0,
            wf_shadow_cap: 0,
            wf_frame_px: 0,
            wf_status_rb,
            wf_vram_plan: None,
            oidn_shared_buf: None,
            oidn_shared_w: 0,
            oidn_shared_h: 0,
            oidn_shared_plane_bytes: 0,
            oidn_flag_rb,
            oidn_shared_disabled: false,
            light_grid_buf: None,
            light_tables_buf: None,
            light_tables: BTreeMap::new(),
            hash_cache_dirty: true,
            cinema_post,
            cinema_post_params: crate::cinema_post::CinemaPostParams::default(),
            line_style: crate::line_style::LineStyle::default(),
            line_inv_proj: Mat4::IDENTITY.to_cols_array_2d(),
            line_pt: None,
            line_pt_failed: false,
            line_pt_drawn: false,
            accum_keep: None,
            raster_pictures: 0,
            unshadowed_pictures: 0,
            held_said: std::env::var_os("ROSTRUM_RT_MEM").map(|_| Vec::new()),
            display_over_accum: false,
            cinema_post_failed: false,
            subdiv_gpu: None,
            subdiv_gpu_failed: false,
            pipeline_cache_store,
            view_mode: ViewMode::Rendered,
            raster_opts: RasterOptions::default(),
            raster: None,
            raster_failed: false,
            raster_live: None,
            raster_drawn: None,
            raster_pick_drawn: None,
            raster_as_first: false,
            raster_draws: Vec::new(),
            last_raster: None,
            pick_hidden: Vec::new(),
            pick_hidden_places: Vec::new(),
            raster_front: Default::default(),
            outline_marks: Vec::new(),
            outline_serial: 0,
            outline_later: false,
            outline_shown: None,
            pick_frame: false,
            face_maps: HashMap::new(),
            raster_mask_dirty: true,
            raster_light_buf: None,
            raster_lights_dirty: true,
            shadow_casters_serial: 0,
            shadow_bounds: None,
            raster_decals: Vec::new(),
            raster_decals_dirty: false,
            pt_decal_buf: None,
            pt_decal_count: 0,
            pt_decals_dirty: false,
            dome_serial: 0,
            scene_ranges: Vec::new(),
            mesh_motion: HashMap::new(),
            shutter: None,
            glow: HashMap::new(),
            mesh_prim_color: HashSet::new(),
            mesh_primvars: HashMap::new(),
            attr_table_buf: None,
            attr_data_buf: None,
            attr_bufs_dirty: false,
            texture_coverage: HashMap::new(),
            coverage_serial: 0,
            omm_blases: HashSet::new(),
            motion_slices: 1,
            has_placeholder_mesh: false,
            accel_pending: false,
            dynamic_meshes: HashSet::new(),
            vert_patches: Vec::new(),
            clay_patches: Default::default(),
            clays: HashSet::new(),
            clay_cards: None,
            clay_cards_failed: false,
            blas_turned: HashMap::new(),
            clay_trees: HashMap::new(),
            geometry: SceneGeometry::default(),
            stamps: Stamps::default(),
            instance_held: Vec::new(),
            tlas_kept: None,
            blas_at: Vec::new(),
            blas_keys: Vec::new(),
            kept_blases: HashMap::new(),
            soft_blases: HashMap::new(),
            mask_stamps: HashMap::new(),
            blas_refit_pending: HashSet::new(),
            blas_loose: HashSet::new(),
            loose_for: 0,
            instances_dirty: false,
            rt_derived_stale: false,
            xpu_sample_base: 0,
            xpu_peers: Vec::new(),
            xpu_deep_merged: None,
        })
    }

    /// Binding 0's kind: an acceleration structure with hardware RT, else a storage buffer (the CWBVH scene).
    fn scene_descriptor_type(ctx: &VkContext) -> vk::DescriptorType {
        if ctx.supports_rt {
            vk::DescriptorType::ACCELERATION_STRUCTURE_KHR
        } else {
            vk::DescriptorType::STORAGE_BUFFER
        }
    }

    fn create_descriptors(
        ctx: &VkContext,
    ) -> Result<(vk::DescriptorSetLayout, vk::PipelineLayout, vk::DescriptorPool, vk::DescriptorSet), String> {
        let stage = wf_push_stages(ctx);
        let b = |binding: u32, ty: vk::DescriptorType, count: u32| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(count)
                .stage_flags(stage)
        };
        let bindings = [
            // the TLAS, or the soft path's CWBVH buffer (soft_rt.slang) on a GPU without hardware RT
            b(0, Self::scene_descriptor_type(ctx), 1),
            b(1, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(2, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(3, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(4, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(5, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(6, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, 1),
            b(7, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(8, vk::DescriptorType::UNIFORM_BUFFER, 1),
            b(9, vk::DescriptorType::COMBINED_IMAGE_SAMPLER, ctx.max_bindless_textures),
            b(10, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(11, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(12, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(13, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(14, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(15, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(16, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(17, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(18, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(19, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(20, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(21, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(22, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(23, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(24, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(25, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(26, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(27, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(29, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(30, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(31, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(32, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(33, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(34, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(35, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(36, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(37, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(38, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(39, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(40, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(41, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(42, vk::DescriptorType::STORAGE_BUFFER, 1),
            // M4 path guiding (guide.slang): parameters (+ the ray sort's scene AABB), cells, stats, fit accumulators,
            // training samples, training sample count
            b(43, vk::DescriptorType::UNIFORM_BUFFER, 1),
            b(44, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(45, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(46, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(47, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(48, vk::DescriptorType::STORAGE_BUFFER, 1),
            // M4: gAovSum, the wavefront's scalar view of gAovBuf (binding 34, the same buffer)
            b(49, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(50, vk::DescriptorType::STORAGE_BUFFER, 1),
            // M4: gDeepBuf, the `rostrum:rt:deep_samples` per-pixel deep records (wavefront.slang)
            b(51, vk::DescriptorType::STORAGE_BUFFER, 1),
            // M5-B §5: caustics_vcm.slang's CvParams (gCvParams; the wavefront's multi-interface MNEE reads its
            // tolerances, zero = the module defaults)
            b(CAUSTIC_BIND_PARAMS, vk::DescriptorType::UNIFORM_BUFFER, 1),
            // Luna M5 Slice B: sparse texture feedback + residency (common.slang gTexFeedback / gTexResidency)
            b(TEX_FEEDBACK_BIND, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(TEX_RESIDENCY_BIND, vk::DescriptorType::STORAGE_BUFFER, 1),
            // LUNA-NEXT rank 5: gCvSegments, the analytic hair / fur segments (common.slang)
            b(CURVE_SEG_BIND, vk::DescriptorType::STORAGE_BUFFER, 1),
            // Luna M5 Slice C: NanoVDB grid stream (nanovdb_hdda.slang gNvdbBuf)
            b(NVDB_BIND, vk::DescriptorType::STORAGE_BUFFER, 1),
            // Luna M5 Slice D: caustic photon map
            b(CAUSTIC_BIND_PHOTONS, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(CAUSTIC_BIND_HEADS, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(CAUSTIC_BIND_COUNTERS, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(CAUSTIC_BIND_LIGHT_CDF, vk::DescriptorType::STORAGE_BUFFER, 1),
            // Wave 24: bsdf.slang's GGX albedo table
            b(GGX_ALB_BIND, vk::DescriptorType::STORAGE_BUFFER, 1),
            // Luna Rank 12: spectral.slang's upsampling + film table
            b(SPECTRAL_BIND, vk::DescriptorType::STORAGE_BUFFER, 1),
            // Luna (e): a spectral final's shadow side records
            b(WF_SHADOW_SPEC_BIND, vk::DescriptorType::STORAGE_BUFFER, 1),
            // Wave 24: the cold half of the wavefront path state
            b(WF_ACC_STATE_BIND, vk::DescriptorType::STORAGE_BUFFER, 1),
            // decal_pt.slang gPtDecals: projected decals over surface hits' base colour
            b(PT_DECALS_BIND, vk::DescriptorType::STORAGE_BUFFER, 1),
            // § 4 item 3: the viewport TAA's history (composite.slang)
            b(VP_TAA_BIND_A, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(VP_TAA_BIND_B, vk::DescriptorType::STORAGE_IMAGE, 1),
            b(VP_GBUF_EXTRA_BIND, vk::DescriptorType::STORAGE_IMAGE, 1),
            // Generic custom primvar table + data buffers (common.slang gAttrTable / gAttrData)
            b(ATTR_TABLE_BIND, vk::DescriptorType::STORAGE_BUFFER, 1),
            b(ATTR_DATA_BIND, vk::DescriptorType::STORAGE_BUFFER, 1),
        ];

        let mut flags = vec![vk::DescriptorBindingFlags::empty(); bindings.len()];
        flags[9] = vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
        let mut binding_flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default()
            .binding_flags(&flags);

        let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut binding_flags);
        let desc_layout = unsafe { ctx.device.create_descriptor_set_layout(&dsl_ci, None) }
            .map_err(|e| format!("create_descriptor_set_layout: {e}"))?;

        let pc_range = [vk::PushConstantRange {
            stage_flags: stage,
            offset: 0,
            size: 32,
        }];
        let layouts = [desc_layout];
        let pl_ci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(&pc_range);
        let pipe_layout = unsafe { ctx.device.create_pipeline_layout(&pl_ci, None) }
            .map_err(|e| format!("create_pipeline_layout: {e}"))?;

        let pool_sizes = [
            vk::DescriptorPoolSize { ty: Self::scene_descriptor_type(ctx), descriptor_count: 2 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 72 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: 4 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: ctx.max_bindless_textures + 4 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_IMAGE, descriptor_count: 20 },
        ];
        let pool_ci = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let desc_pool = unsafe { ctx.device.create_descriptor_pool(&pool_ci, None) }
            .map_err(|e| format!("create_descriptor_pool: {e}"))?;

        let alloc_ci = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(&layouts);
        let desc_set = unsafe { ctx.device.allocate_descriptor_sets(&alloc_ci) }
            .map_err(|e| format!("allocate_descriptor_sets: {e}"))?[0];

        Ok((desc_layout, pipe_layout, desc_pool, desc_set))
    }

    pub fn set_mesh(&mut self, id: u64, mesh: MeshCpu) {
        self.set_mesh_with(id, mesh, false);
    }

    /// `keep_strands`: the strands it has, and the pose they lie in, are its own still (another material or place). False:
    /// it has none to keep, and the host must send them.
    pub fn set_mesh_with(&mut self, id: u64, mesh: MeshCpu, keep_strands: bool) -> bool {
        // (no timing line a mesh: a clay's let-go sends 700, and 700 lines into a check's log held the drawing thread
        // 2.5 s, 300 times the write itself; `rt.geometry` says them together)
        // new geometry: its triangles are new too, the host sends their faces again (rt_set_mesh_face_map)
        self.face_maps.remove(&id);
        if self.undress(id) {
            // (its place holds it bent: the same triangles again are not what lies there)
            self.stamps.mesh_moved(id);
        }
        self.clay_patches.forget(id);
        // its second UVs come again with rt_set_mesh_uv1 and its strands with rt_set_mesh_curves, if it has any; its
        // deformation with rt_set_mesh_deform_motion
        self.uv1_sets.remove(&id);
        let kept = keep_strands && self.mesh_curves.contains_key(&id);
        if kept {
            self.stamps.mesh_set(id, &self.meshes, &mesh, None);
        } else {
            let curves = self.mesh_curves.remove(&id);
            self.end_ride(id);
            let hash = curves.as_ref().map_or([0; 2], |g| g.facts.hash);
            if !self.stamps.mesh_set(id, &self.meshes, &mesh, Some(hash)) || curves.is_some() {
                // the bounds are held by vertex count: another shape of as many vertices has others
                self.mesh_local_aabb.remove(&id);
            }
        }
        self.mask_stamps.remove(&id);
        self.deforms_no_more(id);
        // links start unlinked again; the host sends them after each rt_set_mesh (rt_set_mesh_links)
        self.mesh_links.remove(&id);
        self.mesh_prim_color.remove(&id);
        if self.mesh_primvars.remove(&id).is_some() {
            self.attr_bufs_dirty = true;
        }
        self.meshes.insert(id, mesh);
        self.scene_dirty = true;
        if !self.lock_accum {
            self.accum_index = 0;
        }
        kept || !keep_strands
    }

    /// A mesh of zeros, whose arrays come in shares (`patch_mesh`), inside `bounds` (lo, hi) once they have. False, nothing
    /// changed: not on this machine (the processor keeps a copy of its meshes, or each card a scene of its own).
    pub fn set_mesh_blank(&mut self, id: u64, mesh: MeshCpu, bounds: [f32; 6]) -> bool {
        if !self.ctx.supports_rt || !self.xpu_peers.is_empty() || !mesh.blank() {
            return false;
        }
        let count = mesh.vertices.len();
        self.set_mesh_with(id, mesh, false);
        self.mesh_local_aabb.insert(id, (count, bounds));
        true
    }

    /// A mesh in another material, class or place, all else it has staying: its triangles, second UVs, strands, mask,
    /// primvars, faces and rig are not sent again. False: no such mesh.
    pub fn set_mesh_look(
        &mut self,
        id: u64,
        material_id: u32,
        object_id: u32,
        display_color: [f32; 3],
        opaque: bool,
        ray_mask: u8,
        transforms: Vec<Mat4>,
    ) -> bool {
        let Some(m) = self.meshes.get_mut(&id) else { return false };
        m.material_id = material_id;
        m.object_id = object_id;
        m.display_color = display_color;
        m.opaque = opaque;
        m.ray_mask = ray_mask;
        stage_mesh_transforms(m, transforms);
        self.scene_dirty = true;
        if !self.lock_accum {
            self.accum_index = 0;
        }
        true
    }

    /// The triangles of a mesh whose arrays are away, from where `rooms` say they lie. Its queued runs are not in them.
    fn triangles_on_card(&self, id: u64, rooms: &[Room; STREAMS]) -> Result<(Vec<GpuVertex>, Vec<u32>), String> {
        let m = self.meshes.get(&id).ok_or("no such mesh")?;
        let (nv, ni) = (m.vertices.len(), m.indices.len());
        let v = lies(&rooms[Stream::Vertices as usize], id, m.card, nv).ok_or("its vertices lie nowhere")?;
        let i = lies(&rooms[Stream::Indices as usize], id, m.card, ni).ok_or("its triangles lie nowhere")?;
        let (Some(vb), Some(ib)) = (self.vertex_buf.as_ref(), self.index_buf.as_ref()) else {
            return Err("a mesh without its buffers".into());
        };
        let mut vertices = vb.read(&self.ctx, v as u64 * Stream::Vertices.unit(), nv)?;
        let mut indices: Vec<u32> = ib.read(&self.ctx, i as u64 * Stream::Indices.unit(), ni)?;
        if let Some(c) = self.clay_cards.as_ref() {
            c.without_bricks(id, &mut indices);
        }
        if let Some(s) = self.shutter.as_ref() {
            s.as_sent(&self.ctx, id, &mut vertices)?;
        }
        Ok((vertices, indices))
    }

    fn uv1_on_card(&self, id: u64, rooms: &[Room; STREAMS]) -> Result<Vec<[f32; 2]>, String> {
        let u = self.uv1_sets.get(&id).ok_or("no second UVs")?;
        let room = &rooms[Stream::Uv1 as usize];
        let at = room.off(id).filter(|_| room.holds(id, self.stamps.of(id).uv1, u.len())).ok_or("second UVs that lie nowhere")?;
        self.uv1_buf.as_ref().ok_or("second UVs without their buffer")?.read(&self.ctx, at as u64 * Stream::Uv1.unit(), u.len())
    }

    /// The mesh's triangles as they are now, read back when they are on the card alone.
    fn triangles_now(&self, id: u64) -> Result<(Cow<'_, [GpuVertex]>, Cow<'_, [u32]>), String> {
        let m = self.meshes.get(&id).ok_or("no such mesh")?;
        if let (Some(v), Some(i)) = (m.vertices.all(), m.indices.all()) {
            return Ok((Cow::Borrowed(v), Cow::Borrowed(i)));
        }
        if m.blank() {
            return Ok((Cow::Owned(vec![bytemuck::Zeroable::zeroed(); m.vertices.len()]), Cow::Owned(vec![0; m.indices.len()])));
        }
        let (mut v, mut i) = self.triangles_on_card(id, &self.geometry.rooms)?;
        self.clay_patches.put(id, &mut v, &mut i);
        Ok((Cow::Owned(v), Cow::Owned(i)))
    }

    /// The mesh's triangles brought back here, for who writes them or keeps reading them: they stay until `let_meshes_go`
    /// finds nobody needs them. False: no such mesh, or they are lost.
    pub(super) fn mesh_here(&mut self, id: u64) -> bool {
        match self.meshes.get(&id) {
            None => return false,
            Some(m) if !m.away() => return true,
            Some(_) => {}
        }
        let back = self.triangles_now(id).map(|(v, i)| (v.into_owned(), i.into_owned()));
        match (back, self.meshes.get_mut(&id)) {
            (Ok((v, i)), Some(m)) => m.vertices.come_back(v) && m.indices.come_back(i),
            (Err(e), _) => {
                eprintln!("[rostrum-rt] the triangles of {id} are not to be read back: {e}");
                false
            }
            _ => false,
        }
    }

    /// Before the buffers are given back: what lies in them alone is brought back here, to be written again.
    fn bring_meshes_back(&mut self) {
        let alone: Vec<u64> = self.meshes.iter().filter(|(_, m)| m.away()).map(|(&id, _)| id).collect();
        for id in alone {
            self.mesh_here(id);
        }
        let alone: Vec<u64> = self.uv1_sets.iter().filter(|(_, u)| u.away()).map(|(&id, _)| id).collect();
        for id in alone {
            match (self.uv1_on_card(id, &self.geometry.rooms), self.uv1_sets.get_mut(&id)) {
                (Ok(all), Some(u)) => {
                    u.come_back(all);
                }
                (Err(e), _) => eprintln!("[rostrum-rt] the second UVs of {id} were lost: {e}"),
                _ => {}
            }
        }
    }

    /// The box of a mesh's own vertices, held for `scene_bounds_now`: found while they are here.
    fn hold_bounds(&mut self, id: u64) {
        let Some(m) = self.meshes.get(&id) else { return };
        let count = m.vertices.len();
        if self.mesh_local_aabb.get(&id).is_some_and(|b| b.0 == count) {
            return;
        }
        match self.triangles_now(id).map(|(v, _)| box_of(&v)) {
            Ok(b) => {
                self.mesh_local_aabb.insert(id, (count, b));
            }
            Err(e) => eprintln!("[rostrum-rt] no box of {id}: {e}"),
        }
    }

    /// The mesh's triangles as they are drawn: one that is bent or dragged where it lies has another shape there than the
    /// copy of it here.
    fn triangles_drawn(&self, id: u64) -> Result<(Cow<'_, [GpuVertex]>, Cow<'_, [u32]>), String> {
        if !self.meshes.get(&id).is_some_and(|m| !m.away()) || !self.moved_on_card(id) {
            return self.triangles_now(id);
        }
        let r = self.scene_ranges.iter().find(|r| r.mesh_id == id).ok_or("it is not drawn")?;
        let vertices = self.vertex_buf.as_ref().ok_or("no vertices' buffer")?;
        let now = vertices.read(&self.ctx, r.v_off as u64 * Stream::Vertices.unit(), r.v_cnt as usize)?;
        Ok((Cow::Owned(now), Cow::Owned(self.indices_now(id)?)))
    }

    /// The light tree's shapes of a glowing mesh, one for each way its places stretch it, made of its triangles where they
    /// are missing: a mesh that is only moved, turned or scaled has them already.
    fn hold_glow(&mut self, id: u64) -> Result<(), String> {
        let Some(m) = self.meshes.get(&id) else { return Ok(()) };
        let stamp = self.stamps.of(id).mesh;
        let missing: HashSet<crate::glow::Stretch> =
            m.transforms.iter().map(|t| crate::glow::stretch(t).0).filter(|s| !self.glow.contains_key(&(stamp, *s))).collect();
        if missing.is_empty() {
            return Ok(());
        }
        let made: Vec<_> = {
            let (v, i) = self.triangles_drawn(id)?;
            missing.into_iter().map(|s| (s, crate::glow::GlowShape::of(&v, &i, &s))).collect()
        };
        self.glow.extend(made.into_iter().map(|(s, shape)| ((stamp, s), shape)));
        Ok(())
    }

    /// The light tables brought to `wanted`: the same ones stay where they lie, untouched.
    fn lay_light_tables(&mut self, wanted: &BTreeSet<Table>) -> Result<(), String> {
        if wanted.is_empty() {
            self.light_tables.clear();
            if let Some(old) = self.light_tables_buf.take() {
                let _ = self.ctx.wait_in_flight();
                old.destroy(&self.ctx);
                self.descriptors_dirty = true;
            }
            return Ok(());
        }
        if self.light_tables_buf.is_some() && self.light_tables.keys().eq(wanted) {
            return Ok(());
        }
        // unknown until the write is done
        self.light_tables.clear();
        let (at, words) = crate::light_tables::lay(wanted, |t| match t {
            Table::Glow(stamp, stretch) => self.glow.get(&(*stamp, *stretch)).map(|g| Cow::Borrowed(&g.shares[..])),
            Table::Picture(tex, disk) => {
                let (w, h, lum) = self.light_tex_lum.get(tex)?;
                dome_alias::build_light_alias(*w, *h, lum, *disk).ok().map(Cow::Owned)
            }
        });
        let _ = self.ctx.wait_in_flight();
        // (no copy of them is held here: they are written whole)
        self.descriptors_dirty |= put_table(&self.ctx, &mut self.light_tables_buf, &mut Vec::new(), &words)?;
        self.light_tables = at;
        Ok(())
    }

    /// The processor reads this mesh's triangles again and again: a card without ray tracing has its trees built here, tubes
    /// are made here.
    fn read_here(&self, id: u64) -> bool {
        !self.ctx.supports_rt || self.mesh_curves.contains_key(&id)
    }

    /// After an upload: the meshes it left on the card keep no copy here, nor their second UVs, but those the processor
    /// reads (`read_here`) or writes in place (`dynamic_meshes`: a sculpt step's; not those a rig bends on the card). Whoever needs one
    /// later reads it back (`triangles_now`, `mesh_here`).
    fn let_meshes_go(&mut self) {
        if self.has_placeholder_mesh {
            return;
        }
        let drawn: Vec<u64> = self.scene_ranges.iter().map(|r| r.mesh_id).collect();
        let live: HashSet<u64> = drawn.iter().map(|&id| self.stamps.of(id).mesh).collect();
        self.glow.retain(|k, _| live.contains(&k.0));
        for id in drawn {
            let stamp = self.stamps.of(id);
            let rooms = &self.geometry.rooms;
            if let Some(u) = self.uv1_sets.get_mut(&id).filter(|u| rooms[Stream::Uv1 as usize].holds(id, stamp.uv1, u.len())) {
                u.let_go();
            }
            let Some(m) = self.meshes.get(&id) else { continue };
            let there = lies(&rooms[Stream::Vertices as usize], id, stamp.mesh, m.vertices.len()).is_some()
                && lies(&rooms[Stream::Indices as usize], id, stamp.mesh, m.indices.len()).is_some();
            let bent = self.rigs.as_ref().is_some_and(|r| r.wears(id));
            let written = self.dynamic_meshes.contains(&id) && !self.clays.contains(&id) && !bent;
            if (m.away() && !m.blank()) || !there || written || self.read_here(id) {
                continue;
            }
            self.hold_bounds(id);
            // (one that is bent is read in its pose, once that is laid)
            if !bent && self.meshes.get(&id).is_some_and(|m| self.mesh_light(m.material_id).is_some()) {
                if let Err(e) = self.hold_glow(id) {
                    eprintln!("[rostrum-rt] the light of {id}: {e}");
                }
            }
            if let Some(m) = self.meshes.get_mut(&id) {
                m.let_go(stamp.mesh);
            }
        }
    }

    /// Stores arbitrary custom primvars (float / vec2 / vec3 / vec4) for a mesh/curve/points prim.
    pub fn set_mesh_primvars(
        &mut self,
        id: u64,
        descs: Vec<crate::types::RtMeshPrimvarDesc>,
        data: Vec<[f32; 4]>,
    ) -> bool {
        if !self.meshes.contains_key(&id) {
            return false;
        }
        if descs.is_empty() {
            if self.mesh_primvars.remove(&id).is_some() {
                self.attr_bufs_dirty = true;
                if !self.lock_accum {
                    self.accum_index = 0;
                }
            }
            return true;
        }
        for d in &descs {
            if (d.data_offset as u64) + (d.data_count as u64) > data.len() as u64 {
                return false;
            }
        }
        let stamp = stamp_of_bytes(bytemuck::cast_slice(&data));
        self.mesh_primvars.insert(id, MeshPrimvarsCpu { descs, data: data.into(), stamp });
        self.attr_bufs_dirty = true;
        if !self.lock_accum {
            self.accum_index = 0;
        }
        true
    }

    /// The primvars that lie on the card alone, where `room` says, read back to be written again.
    fn primvars_come_back(&mut self, room: &Room) -> Result<(), String> {
        let Some(buf) = self.attr_data_buf.as_ref() else { return Ok(()) };
        for p in self.mesh_primvars.values_mut().filter(|p| p.data.away()) {
            let at = room.off(p.stamp).ok_or("a mesh's primvars lie nowhere")?;
            p.data.come_back(buf.read(&self.ctx, at as u64 * 16, p.data.len())?);
        }
        Ok(())
    }

    /// Brings `gAttrTable` / `gAttrData` (bindings 82 / 83) to the scene, the table in exact `build_instance_lists`
    /// instance order. The values keep their place, and no copy here; only new ones are written, and a buffer made anew takes
    /// the rest from the old one on the card.
    fn rebuild_attr_buffers(&mut self) -> Result<(), String> {
        let _ = self.ctx.wait_in_flight();
        // (a mesh no picture shows as well: its values may be there alone)
        let mut wants: Vec<Want> =
            self.mesh_primvars.values().map(|p| Want { key: p.stamp, len: p.data.len() as u32, stamp: p.stamp }).collect();
        wants.sort_unstable_by_key(|w| w.key);
        wants.dedup_by_key(|w| w.key);
        let need = wants.iter().map(|w| w.len as u64).sum::<u64>() * 16;
        if need == 0 {
            for b in [&mut self.attr_table_buf, &mut self.attr_data_buf] {
                if let Some(old) = b.take() {
                    old.destroy(&self.ctx);
                    self.descriptors_dirty = true;
                }
            }
            self.attr_table_held.clear();
            self.attr_room = Room::default();
            self.attr_bufs_dirty = false;
            return Ok(());
        }
        let was = self.attr_room.clone();
        let placed = self.attr_room.sync(&wants);
        let fits = self.attr_data_buf.as_ref().is_some_and(|b| !too_loose(b.size, need));
        let write = match placed.filter(|_| fits) {
            Some(w) => w,
            None => {
                let left = self.ctx.vram_free_headroom().saturating_sub(crate::vram_budget::render_floor_bytes(self.ctx.total_vram_bytes));
                let cap = room_for(need, left, self.ctx.max_storage_buffer_range) / 16;
                let usage =
                    vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
                let make = |ctx: &VkContext| {
                    let new = |n: u64| GpuBuffer::new(ctx, n * 16, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false).map(|b| (b, n));
                    new(cap).or_else(|_| new(need / 16))
                };
                let made = match make(&self.ctx) {
                    // no room for it beside the old one: what lies there alone waits here
                    Err(e) if self.attr_data_buf.is_some() => self.primvars_come_back(&was).and_then(|()| {
                        eprintln!("[rostrum-rt] primvars: {e}; the old buffer goes first");
                        if let Some(old) = self.attr_data_buf.take() {
                            old.destroy(&self.ctx);
                        }
                        self.descriptors_dirty = true;
                        make(&self.ctx)
                    }),
                    made => made,
                };
                let (new, cap) = match made {
                    Ok(b) => b,
                    Err(e) => {
                        self.attr_room = if self.attr_data_buf.is_some() { was } else { Room::default() };
                        return Err(e);
                    }
                };
                let mut write = self.attr_room.lay_out(&wants, cap as u32);
                if let Some(old) = self.attr_data_buf.take() {
                    let moves = was.moves_to(&self.attr_room);
                    let regions: Vec<vk::BufferCopy> = moves
                        .iter()
                        .map(|m| vk::BufferCopy { src_offset: m.from as u64 * 16, dst_offset: m.to as u64 * 16, size: m.len as u64 * 16 })
                        .collect();
                    if let Err(e) = new.take_from(&self.ctx, &old, &regions) {
                        new.destroy(&self.ctx);
                        self.attr_data_buf = Some(old);
                        self.attr_room = was;
                        return Err(e);
                    }
                    old.destroy(&self.ctx);
                    let moved: HashSet<u64> = moves.iter().map(|m| m.key).collect();
                    write.retain(|k| !moved.contains(k));
                }
                self.attr_data_buf = Some(new);
                self.descriptors_dirty = true;
                write
            }
        };
        let here: HashMap<u64, &[[f32; 4]]> = self.mesh_primvars.values().filter_map(|p| Some((p.stamp, p.data.all()?))).collect();
        let runs: Vec<(u64, std::borrow::Cow<[u8]>)> = write
            .iter()
            .filter_map(|key| {
                let bytes: &[u8] = bytemuck::cast_slice(here.get(key)?);
                Some((self.attr_room.off(*key)? as u64 * 16, std::borrow::Cow::Borrowed(bytes)))
            })
            .collect();
        if let Some(b) = self.attr_data_buf.as_ref() {
            if let Err(e) = b.write_runs(&self.ctx, &runs) {
                // what these places hold is unknown: the next call writes them
                for key in &write {
                    self.attr_room.set_stamp(*key, 0);
                }
                return Err(e);
            }
        }
        for p in self.mesh_primvars.values_mut() {
            p.data.let_go();
        }
        let num_inst = self.geometry.slot_count(self.has_placeholder_mesh) as usize;
        let mut table: Vec<[u32; 4]> = vec![[0u32; 4]; 1 + num_inst];
        table[0] = [num_inst as u32, 0, 0, 0];
        for r in &self.scene_ranges {
            if let Some(mp) = self.mesh_primvars.get(&r.mesh_id) {
                let start = table.len() as u32;
                let base = self.attr_room.off(mp.stamp).unwrap_or(0);
                for d in &mp.descs {
                    table.push([d.hash_lo, d.hash_hi, d.domain, base + d.data_offset]);
                    table.push([d.components, 0, 0, 0]);
                }
                let at = 1 + r.inst_off as usize;
                table[at..at + r.inst_cnt as usize].fill([start, mp.descs.len() as u32, 0, 0]);
            }
        }
        if put_table(&self.ctx, &mut self.attr_table_buf, &mut self.attr_table_held, &table)? {
            self.descriptors_dirty = true;
        }
        self.attr_bufs_dirty = false;
        Ok(())
    }

    /// Marks a mesh (curves / points) as carrying authored per-curve or per-point colour (`INSTANCE_FLAG_PRIM_COLOR`).
    pub fn set_mesh_prim_color(&mut self, id: u64, on: bool) {
        let changed = if on {
            self.mesh_prim_color.insert(id)
        } else {
            self.mesh_prim_color.remove(&id)
        };
        if changed {
            self.scene_dirty = true;
            if !self.lock_accum {
                self.accum_index = 0;
            }
        }
    }

    /// Sculpt / deform fast path (Blender's partial VBO update + an in-place BVH refit, standing in for a scene
    /// re-upload and BLAS rebuild): a vertex-only update of a mesh already set (same vertex count, same indices,
    /// only positions / normals moved). `runs` = (first vertex, count) pairs, mesh-local in rt_set_mesh order;
    /// `verts` = the runs' new 32-byte vertices back to back. Writes them into the mesh's CPU copy and queues a
    /// partial vertex_buf upload (flush_vert_patches) and a BLAS refit (refit_dynamic_blases); the mesh's uv1,
    /// clay mask, face map, links and transforms stay. False, nothing changed: no such mesh, no runs, a zero-length
    /// run or one past its vertex count, or run counts that don't add up to `verts.len()`; the host then sends
    /// the whole mesh (rt_set_mesh). A mesh being dragged on the card (grab.rs) is let go by it.
    pub fn update_mesh_verts(&mut self, id: u64, runs: &[(u32, u32)], verts: &[GpuVertex]) -> bool {
        // a curves mesh's BLAS holds its segments, not these triangles: the host sends it whole again
        if self.mesh_curves.contains_key(&id) {
            return false;
        }
        let Some(n) = self.meshes.get(&id).map(|m| m.vertices.len() as u64) else { return false };
        let mut total = 0u64;
        for &(first, count) in runs {
            if count == 0 || first as u64 + count as u64 > n {
                return false;
            }
            total += count as u64;
        }
        if runs.is_empty() || total != verts.len() as u64 {
            return false;
        }
        // (a mesh the card alone has, bent: as it was sent it is with the host, who sends it whole)
        if self.rigs.as_ref().is_some_and(|r| r.wears(id)) && self.meshes.get(&id).is_some_and(|m| m.away()) {
            return false;
        }
        // (its first step: it stays here from then on)
        if !self.mesh_here(id) {
            return false;
        }
        let strays = self.drag_let_go(id, runs, verts);
        let Some(held) = self.meshes.get_mut(&id).and_then(|m| m.vertices.all_mut()) else { return false };
        let mut k = 0usize;
        for &(first, count) in runs {
            let (f, c) = (first as usize, count as usize);
            held[f..f + c].copy_from_slice(&verts[k..k + c]);
            k += c;
        }
        // a drag let go: the card has these where its own kernels left them, all but the ones that lie elsewhere
        let strays = strays.unwrap_or_else(|| runs.to_vec());
        // update_scene_aabb caches object-space bounds by vertex count: grow them by the moved vertices
        if let Some(e) = self.mesh_local_aabb.get_mut(&id) {
            for v in verts {
                for k in 0..3 {
                    e.1[k] = e.1[k].min(v.pos[k]);
                    e.1[3 + k] = e.1[3 + k].max(v.pos[k]);
                }
            }
        }
        if strays.is_empty() {
            return true;
        }
        self.dynamic_meshes.insert(id);
        self.clays.remove(&id);
        if self.clay_patches.has(id) {
            // (its runs are in the copy these vertices went into)
            self.clay_patches.forget(id);
            self.scene_dirty = true;
        }
        // its vertices lie where another mesh's of the same shape do: it gets a place of its own first
        self.scene_dirty |= self.stamps.shared(id);
        self.stamps.mesh_moved(id);
        // A full upload already due carries the new vertices (and builds the BLAS from them).
        if !self.scene_dirty {
            self.vert_patches.extend(strays.iter().map(|&(f, c)| (id, f, c)));
        }
        if !self.lock_accum {
            self.accum_index = 0;
        }
        true
    }

    /// A clay's dab (clay_mesh.rs): runs of vertices, corners and mask shades of a mesh already set, in place. Its
    /// size, material, transforms and draw stay. False, nothing changed: the host sends the whole mesh.
    pub fn patch_mesh(&mut self, id: u64, p: &crate::clay_mesh::MeshPatch) -> bool {
        if self.mesh_curves.contains_key(&id) || self.uv1_sets.contains_key(&id) || self.deforms(id) {
            return false;
        }
        if !self.meshes.get(&id).is_some_and(|m| p.fits(m)) {
            return false;
        }
        let kept = !self.ctx.supports_rt;
        let card = self
            .lies_alone(id)
            .filter(|&s| s == self.stamps.of(id).mesh || self.clay_patches.has(id))
            .filter(|_| !self.vert_patches.iter().any(|v| v.0 == id));
        // its box grows by the vertices that come (as update_mesh_verts)
        self.hold_bounds(id);
        // one that lies where only it does is patched there, and no copy of it is kept here but for who reads it; any other
        // gets a place of its own with the next upload
        if (card.is_none() || kept) && !self.mesh_here(id) {
            return false;
        }
        let Some(m) = self.meshes.get_mut(&id) else { return false };
        match card {
            Some(stamp) if !kept && !m.away() => m.let_go(stamp),
            _ => {}
        }
        p.put(m);
        if let Some(e) = self.mesh_local_aabb.get_mut(&id) {
            for v in p.vertices.data {
                for k in 0..3 {
                    e.1[k] = e.1[k].min(v.pos[k]);
                    e.1[3 + k] = e.1[3 + k].max(v.pos[k]);
                }
            }
        }
        if !p.indices.at.is_empty() {
            self.face_maps.remove(&id);
        }
        self.dynamic_meshes.insert(id);
        self.clays.insert(id);
        self.stamps.mesh_moved(id);
        if !p.shade.is_empty() {
            self.mask_stamps.insert(id, self.stamps.fresh());
        }
        match card {
            Some(_) => self.clay_patches.add(id, p),
            None => {
                self.clay_patches.forget(id);
                self.scene_dirty = true;
            }
        }
        if !self.lock_accum {
            self.accum_index = 0;
        }
        true
    }

    /// The card's free bytes and its largest buffer, when a clay's stroke can run there. Not on several cards (each traces
    /// its own copy of the scene), nor where rays are traced through the processor's structure.
    pub fn clay_card_room(&mut self) -> Option<(u64, u64)> {
        if !self.xpu_peers.is_empty() || (!self.ctx.supports_rt && self.tlas.is_some()) {
            return None;
        }
        if self.clay_cards.is_none() && !self.clay_cards_failed {
            match crate::clay_card::ClayCards::new(&self.ctx) {
                Ok(c) => self.clay_cards = Some(c),
                Err(e) => {
                    eprintln!("[rostrum-rt] {e}; clay strokes are shown by the processor");
                    self.clay_cards_failed = true;
                }
            }
        }
        self.clay_cards.as_ref()?;
        Some((self.ctx.vram_free_headroom(), self.ctx.max_storage_buffer_range))
    }

    pub fn clay_run(&mut self, id: u64, ops: &[crate::clay_card::ClayOp], data: &[u8], draw: &crate::clay_card::ClayDraw) -> bool {
        let inside = |m: &MeshCpu| {
            draw.v_first as usize + draw.v_room as usize <= m.vertices.len()
                && (draw.t_first as usize + draw.t_room as usize) * 3 <= m.indices.len()
        };
        if !self.meshes.get(&id).is_some_and(inside) || self.clay_card_room().is_none() {
            return false;
        }
        if draw.bricks > 0 {
            if let Some(e) = self.mesh_local_aabb.get_mut(&id) {
                for k in 0..3 {
                    e.1[k] = e.1[k].min(draw.lo[k]);
                    e.1[3 + k] = e.1[3 + k].max(draw.hi[k]);
                }
            }
        }
        // (written in place, by the card: no copy of it is needed here)
        self.dynamic_meshes.insert(id);
        self.clays.insert(id);
        if !self.lock_accum {
            self.accum_index = 0;
        }
        let Some(cards) = self.clay_cards.as_mut() else { return false };
        cards.take(&self.ctx, id, ops, data, draw)
    }

    pub fn clay_refused(&self, id: u64) -> (bool, [u32; 2]) {
        self.clay_cards.as_ref().map_or((false, [0; 2]), |c| c.refused(id))
    }

    /// The strokes' work since the last frame, queued ahead of the next, once the scene lies in its buffers.
    fn run_clay_cards(&mut self) {
        if self.scene_dirty {
            return;
        }
        if !self.clay_cards.as_ref().is_some_and(|c| c.due()) {
            return;
        }
        // each where it alone lies (`clays_apart`)
        let places: HashMap<u64, (u32, u32)> = self
            .scene_ranges
            .iter()
            .filter(|r| self.clays.contains(&r.mesh_id) && self.lies_alone(r.mesh_id).is_some())
            .map(|r| (r.mesh_id, (r.v_off, r.i_off)))
            .collect();
        let (Some(cards), Some(vb), Some(ib)) = (self.clay_cards.as_mut(), self.vertex_buf.as_ref(), self.index_buf.as_ref()) else { return };
        let drawn = cards.run(&self.ctx, vb.buffer, ib.buffer, |id| places.get(&id).copied());
        if drawn.is_empty() {
            return;
        }
        // what lies there is another shape now: no mesh sent as the clay was may share it, no BLAS of before is it
        for ri in 0..self.scene_ranges.len() {
            let id = self.scene_ranges[ri].mesh_id;
            if drawn.contains(&id) {
                self.stamps.mesh_moved(id);
                self.lies_as_it_is(ri);
            }
        }
        if !self.accel_pending && self.tlas.is_some() {
            self.blas_refit_pending.extend(&drawn);
            for id in drawn {
                let laid = self.clay_cards.as_ref().and_then(|c| c.laid(id));
                self.blas_turned.entry(id).or_default().extend(laid);
            }
        }
        self.hash_cache_dirty = true;
        self.still_frames = 0;
    }

    /// The stamp of what lies where a mesh is drawn from, when that place is its alone and holds as much as it has.
    fn lies_alone(&self, id: u64) -> Option<u64> {
        let (m, r) = (self.meshes.get(&id)?, self.scene_ranges.iter().find(|r| r.mesh_id == id)?);
        let (s, rooms) = (r.stamp.mesh, &self.geometry.rooms);
        let there = rooms[Stream::Vertices as usize].holds(r.place, s, m.vertices.len())
            && rooms[Stream::Indices as usize].holds(r.place, s, m.indices.len());
        // (another mesh may have taken the shape it had)
        let alone = if s == self.stamps.of(id).mesh { !self.stamps.shared(id) } else { !self.stamps.in_use(s) };
        (there && alone && self.vertex_buf.is_some() && self.index_buf.is_some()).then_some(s)
    }

    /// What lies in the buffers for this range is its mesh as it is now: the next upload has nothing to write for it.
    fn lies_as_it_is(&mut self, ri: usize) {
        let r = &mut self.scene_ranges[ri];
        let (id, place, stamp) = (r.mesh_id, r.place, self.stamps.of(r.mesh_id).mesh);
        (r.stamp.mesh, r.place) = (stamp, stamp);
        self.geometry.rooms[Stream::Vertices as usize].rename(place, stamp, stamp);
        self.geometry.rooms[Stream::Indices as usize].rename(place, stamp, stamp);
        if let Some(m) = self.meshes.get_mut(&id) {
            m.card = stamp;
        }
    }

    /// A clay whose stroke the card draws, lying where another of its shape does, gets a place of its own first.
    fn clays_apart(&mut self) {
        for id in self.clay_cards.as_ref().map_or(Vec::new(), |c| c.drawn()) {
            if self.stamps.shared(id) {
                self.stamps.mesh_moved(id);
                self.scene_dirty = true;
            }
        }
    }

    /// The clays' runs into gVertices, gIndices and the raster's mask, queued ahead of the next frame: nothing waits. An
    /// upload that is due lays them itself, before anything moves.
    fn flush_clay_patches(&mut self) {
        self.clays_apart();
        if !self.scene_dirty {
            self.lay_clay_patches();
        }
    }

    /// The queued runs of a clay that can't be patched where it lies go into its copy, brought back here: it is uploaded with
    /// the scene.
    fn clay_comes_home(&mut self, queue: &crate::clay_mesh::PatchQueue, id: u64) {
        self.scene_dirty = true;
        if !self.mesh_here(id) {
            return;
        }
        if let Some(m) = self.meshes.get_mut(&id) {
            if let (Some(v), Some(i)) = (m.vertices.all_mut(), m.indices.all_mut()) {
                queue.put(id, v, i);
            }
        }
    }

    fn lay_clay_patches(&mut self) {
        if self.clay_patches.is_empty() {
            return;
        }
        let t0 = std::time::Instant::now();
        let mut queue = std::mem::take(&mut self.clay_patches);
        for id in queue.ids() {
            if self.lies_alone(id).is_none() {
                self.clay_comes_home(&queue, id);
                queue.forget(id);
            }
        }
        let put = |b: &Option<GpuBuffer>, runs: &[(u64, &[u8])]| {
            runs.is_empty() || b.as_ref().is_some_and(|b| b.write_runs_queued(&self.ctx, runs).is_ok())
        };
        let w = queue.copies(&self.scene_ranges, &self.meshes);
        let laid = w.as_ref().is_some_and(|w| put(&self.vertex_buf, &w.vertices) && put(&self.index_buf, &w.indices));
        let Some(w) = w.filter(|_| laid) else {
            for id in queue.ids() {
                self.clay_comes_home(&queue, id);
            }
            return;
        };
        for (ri, runs) in &w.shade {
            let r = &self.scene_ranges[*ri];
            let stamp = self.mask_stamps.get(&r.mesh_id).copied().unwrap_or(0);
            let run = MaskRun { off: r.v_off, len: r.v_cnt, stamp };
            // (a mask buffer that doesn't hold this mesh yet is written whole)
            if !self.raster_mask_dirty {
                self.raster_mask_dirty = !self.raster.as_mut().is_some_and(|x| x.patch_mask(&self.ctx, run, runs));
            }
        }
        if perf_info_on() {
            eprintln!(
                "perf-info 3d rt.clay {:.1} ms bytes={} runs={}",
                t0.elapsed().as_secs_f64() * 1000.0,
                w.bytes(),
                w.vertices.len() + w.indices.len()
            );
        }
        let blas_live = !self.accel_pending
            && self.tlas.is_some()
            && self.blas_at.len() == self.scene_ranges.len()
            && self.mesh_blas_info.len() == self.scene_ranges.len();
        for (ri, turned) in w.ranges {
            self.lies_as_it_is(ri);
            let id = self.scene_ranges[ri].mesh_id;
            if blas_live {
                self.blas_refit_pending.insert(id);
                if let Some(runs) = turned {
                    self.blas_turned.entry(id).or_default().extend(runs);
                }
            }
        }
        self.hash_cache_dirty = true;
        self.rt_derived_stale |= self.has_emissive_meshes;
        self.still_frames = 0;
    }

    /// Copies the queued vertex runs (update_mesh_verts) from the meshes' CPU copies into vertex_buf with one
    /// queued submit: runs of a mesh fewer than 64 vertices apart are joined (one copy region each, the gap's vertices
    /// sent as they stand), so a brush step costs its touched vertices, never the mesh or the scene. Queues the
    /// meshes' BLAS refits when their BLAS exists (a pending full build reads the patched buffer anyway). A no-op
    /// with nothing queued; while a full upload is due (scene_dirty) it only drops the queue. A mesh whose slice no
    /// longer matches its vertex count falls back to a full upload.
    fn flush_vert_patches(&mut self) -> Result<(), String> {
        if self.vert_patches.is_empty() {
            return Ok(());
        }
        if self.scene_dirty || self.vertex_buf.is_none() {
            self.vert_patches.clear();
            return Ok(());
        }
        let mut patches = std::mem::take(&mut self.vert_patches);
        patches.sort_unstable();
        // Joined runs per mesh: (mesh id, first, end) in mesh-local vertices.
        const JOIN_GAP: u32 = 64;
        let mut joined: Vec<(u64, u32, u32)> = Vec::new();
        for (id, first, count) in patches {
            let end = first + count;
            match joined.last_mut() {
                Some(j) if j.0 == id && first <= j.2.saturating_add(JOIN_GAP) => j.2 = j.2.max(end),
                _ => joined.push((id, first, end)),
            }
        }
        let stride = std::mem::size_of::<GpuVertex>() as u64;
        let mut runs: Vec<(u64, &[u8])> = Vec::new();
        let mut touched: Vec<u64> = Vec::new();
        let mut slices: Vec<usize> = Vec::new();
        for &(id, first, end) in &joined {
            let Some(ri) = self.scene_ranges.iter().position(|r| r.mesh_id == id) else { continue };
            let r = &self.scene_ranges[ri];
            let Some(m) = self.meshes.get(&id) else { continue };
            if r.v_cnt as usize != m.vertices.len() || end > r.v_cnt {
                // the uploaded slice is not this mesh as it stands: upload the scene whole
                self.scene_dirty = true;
                return Ok(());
            }
            let Some(held) = m.vertices.all() else {
                self.scene_dirty = true;
                return Ok(());
            };
            runs.push(((r.v_off as u64 + first as u64) * stride, bytemuck::cast_slice::<GpuVertex, u8>(&held[first as usize..end as usize])));
            if touched.last() != Some(&id) {
                touched.push(id);
                slices.push(ri);
            }
        }
        let Some(vertices) = self.vertex_buf.as_ref().filter(|_| !runs.is_empty()) else { return Ok(()) };
        if crate::vk_ctx::share_trace() {
            eprintln!(
                "[rostrum-rt-share] sculpt vertex patch: {} run(s), {} bytes into vertex_buf in place (no buffer \
                 replaced); the next raster frame records a new command buffer and rewrites its descriptors",
                runs.len(),
                runs.iter().map(|r| r.1.len()).sum::<usize>()
            );
        }
        // written after the frames that read them as they were, before the next one: nothing waits
        vertices.write_runs_queued(&self.ctx, &runs)?;
        // the buffer holds these meshes as they are now: the next upload has nothing to write for them
        for ri in slices {
            let r = &mut self.scene_ranges[ri];
            let (stamp, place) = (self.stamps.of(r.mesh_id).mesh, r.place);
            (r.stamp.mesh, r.place) = (stamp, stamp);
            self.geometry.rooms[Stream::Vertices as usize].rename(place, stamp, stamp);
            self.geometry.rooms[Stream::Indices as usize].rename(place, stamp, stamp);
        }
        let blas_live = !self.accel_pending
            && self.tlas.is_some()
            && self.blas_at.len() == self.scene_ranges.len()
            && self.mesh_blas_info.len() == self.scene_ranges.len();
        if blas_live {
            self.blas_refit_pending.extend(touched.iter().copied());
        }
        // The radiance cache holds light off the old surface; an emissive mesh's light tree reads its triangles.
        self.hash_cache_dirty = true;
        if self.has_emissive_meshes {
            self.rt_derived_stale = true;
        }
        self.still_frames = 0;
        Ok(())
    }

    /// Refits the BLAS of every mesh flush_vert_patches patched (`VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR`,
    /// one submit for all, queued ahead of the frame), then the TLAS over them. A mesh whose BLAS was built static is rebuilt alone, with
    /// ALLOW_UPDATE (once per mesh until the next full build), and the TLAS then rebuilt (an instance points at
    /// a new BLAS). A clay whose triangles turn is traced in parts from its first dab on (clay_tree.rs), and only the parts
    /// it wrote in are built, in the same submit. Nothing to do while a full accel build is pending (it reads the patched
    /// buffer).
    fn refit_dynamic_blases(&mut self) -> Result<(), String> {
        if self.blas_refit_pending.is_empty() {
            return Ok(());
        }
        let pending = std::mem::take(&mut self.blas_refit_pending);
        let turned = std::mem::take(&mut self.blas_turned);
        if self.accel_pending
            || self.tlas.is_none()
            || self.blas_at.len() != self.scene_ranges.len()
            || self.mesh_blas_info.len() != self.scene_ranges.len()
        {
            return Ok(());
        }
        let (vb, ib) = match (self.vertex_buf.as_ref(), self.index_buf.as_ref()) {
            (Some(v), Some(i)) => (v.device_address, i.device_address),
            _ => return Ok(()),
        };
        self.loose_for = 0;
        let mut refit: Vec<usize> = Vec::new();
        // strands: their boxes are made anew where they were just laid, ahead of the refit
        let mut coats: Vec<(usize, At, BlasInput)> = Vec::new();
        let mut parts: Vec<(u64, BlasInput)> = Vec::new();
        let mut rebuilt = false;
        for (ri, r) in self.scene_ranges.iter().enumerate() {
            if !pending.contains(&r.mesh_id) {
                continue;
            }
            let at = self.blas_at[ri];
            if let Some(c) = r.curve {
                let place = r.strands.map(|s| At { base: s.seg_off, segs: c.seg_cnt, points: 0 });
                let rigs = &mut self.rigs;
                let ctx = &self.ctx;
                let boxes = match (self.strand_rider.as_mut(), place) {
                    (Some(rider), Some(place)) if c.path == crate::curves::CurvePath::Analytic => {
                        let idle = || {
                            ctx.wait_in_flight()?;
                            rigs.as_mut().map_or(Ok(()), |r| r.wait(ctx))
                        };
                        rider.ready_boxes(ctx, place, r.mesh_id, idle).map(|bda| (place, bda))
                    }
                    _ => Err("strands that are not refitted".to_string()),
                };
                let Ok((place, bda)) = boxes else {
                    // (no room for the boxes, or traced in pieces: built whole)
                    self.accel_pending = true;
                    return Ok(());
                };
                let input = BlasInput::Boxes { bda, count: c.seg_cnt };
                if !self.blases[at].updatable() {
                    ctx.wait_in_flight()?;
                    let rider = self.strand_rider.as_ref().ok_or("strands without their kernels")?;
                    ctx.submit_one_shot(|cmd| rider.record_boxes(ctx, cmd, place, r.mesh_id))?;
                    let nb = Blas::build_updatable(ctx, &input)?;
                    self.mesh_blas_info[ri].9 = nb.device_address;
                    std::mem::replace(&mut self.blases[at], nb).destroy(ctx);
                    self.blas_keys[ri] = (r.blas_key(), None);
                    rebuilt = true;
                } else {
                    coats.push((ri, place, input));
                }
                continue;
            }
            if !self.dynamic_meshes.contains(&r.mesh_id) {
                continue;
            }
            let (input, runs) = (r.traced(vb, ib), turned.get(&r.mesh_id));
            if let Some(t) = self.clay_trees.get_mut(&r.mesh_id) {
                t.touch(runs.map(|l| &l[..]));
                parts.push((r.mesh_id, input));
                continue;
            }
            if self.blases[at].updatable() && runs.is_none() {
                refit.push(ri);
                continue;
            }
            // (once a mesh, at its first move: the one it had goes when no frame traces it)
            let _ = self.ctx.wait_in_flight();
            if self.wf_interactive && self.goes_in_parts(r) && self.blas_at.iter().filter(|a| **a == at).count() == 1 {
                // (it goes before the parts are made: the card needn't hold both)
                let old = std::mem::replace(&mut self.blases[at], Blas::none());
                self.omm_blases.remove(&old.device_address);
                old.destroy(&self.ctx);
                self.mesh_blas_info[ri].9 = 0;
                self.blas_keys[ri] = (r.blas_key(), None);
                self.clay_trees.insert(r.mesh_id, ClayTree::new(&self.ctx, &input)?);
                parts.push((r.mesh_id, input));
                rebuilt = true;
                continue;
            }
            let nb = Blas::build(&self.ctx, vb, ib, r.v_off, r.v_cnt, r.i_off, r.tri_cnt, r.opaque, true)?;
            self.mesh_blas_info[ri].9 = nb.device_address;
            let old = std::mem::replace(&mut self.blases[at], nb);
            self.omm_blases.remove(&old.device_address);
            old.destroy(&self.ctx);
            self.blas_keys[ri] = (r.blas_key(), None);
            rebuilt = true;
        }
        if !refit.is_empty() || !coats.is_empty() || !parts.is_empty() {
            let t0 = std::time::Instant::now();
            let ctx = &self.ctx;
            let trees = &self.clay_trees;
            let (blases, at) = (&self.blases, &self.blas_at);
            let ranges = &self.scene_ranges;
            let rider = self.strand_rider.as_ref();
            // ahead of the frame, after the pose that was laid and the frames that traced the one before
            ctx.submit_ahead(None, |cmd| unsafe {
                crate::accel::around_builds(ctx, cmd, || {
                    for &ri in &refit {
                        blases[at[ri]].cmd_update(ctx, cmd, &ranges[ri].traced(vb, ib));
                    }
                    for (id, input) in &parts {
                        if let Some(t) = trees.get(id) {
                            t.record(ctx, cmd, input);
                        }
                    }
                    for (ri, place, input) in &coats {
                        if let Some(rider) = rider {
                            rider.record_boxes(ctx, cmd, *place, ranges[*ri].mesh_id);
                        }
                        blases[at[*ri]].cmd_update(ctx, cmd, input);
                    }
                })
            })?;
            self.parts_built(&parts, t0);
            // (only once it is queued: a BLAS that says it is this pose's and isn't would be kept by the next build)
            for ri in refit.into_iter().chain(coats.into_iter().map(|c| c.0)) {
                let r = &self.scene_ranges[ri];
                self.blas_keys[ri].0 = r.blas_key();
                self.blas_loose.insert(r.mesh_id);
            }
        }
        if rebuilt {
            self.rebuild_tlas_only()?;
        } else {
            // the BLAS bounds moved: the TLAS refit in rebuild_scene_if_dirty takes them
            self.tlas_dirty = true;
        }
        Ok(())
    }

    /// The parts of these clays are queued.
    fn parts_built(&mut self, parts: &[(u64, BlasInput)], since: std::time::Instant) {
        for (id, _) in parts {
            let Some(t) = self.clay_trees.get_mut(id) else { continue };
            if perf_info_on() {
                let (n, of) = t.stale();
                eprintln!("perf-info 3d rt.clay_tree {:.1} ms built={n} parts={of}", since.elapsed().as_secs_f64() * 1000.0);
            }
            t.built();
        }
    }

    /// Whether a mesh is a clay that may be traced in parts, as the live view does while it is sculpted.
    fn goes_in_parts(&self, r: &MeshRange) -> bool {
        r.curve.is_none() && (1..crate::clay_tree::MOST_TRIS).contains(&r.tri_cnt) && self.clays.contains(&r.mesh_id)
    }

    /// The trees in parts of the ranges build_missing_blases left without one, queued.
    fn part_clays(&mut self) -> Result<(), String> {
        let (Some(v), Some(i)) = (self.vertex_buf.as_ref(), self.index_buf.as_ref()) else { return Ok(()) };
        let t0 = std::time::Instant::now();
        let mut parts: Vec<(u64, BlasInput)> = Vec::new();
        for (r, &at) in self.scene_ranges.iter().zip(&self.blas_at) {
            if self.blases[at].is_none() {
                let input = r.traced(v.device_address, i.device_address);
                self.clay_trees.insert(r.mesh_id, ClayTree::new(&self.ctx, &input)?);
                parts.push((r.mesh_id, input));
            }
        }
        if parts.is_empty() {
            return Ok(());
        }
        let (ctx, trees) = (&self.ctx, &self.clay_trees);
        ctx.submit_ahead(None, |cmd| unsafe {
            crate::accel::around_builds(ctx, cmd, || {
                for (id, input) in &parts {
                    if let Some(t) = trees.get(id) {
                        t.record(ctx, cmd, input);
                    }
                }
            })
        })?;
        self.parts_built(&parts, t0);
        Ok(())
    }

    /// A clay in parts gets its whole tree again once nobody sculpts it and the view is still: built on the card while the
    /// parts are traced, taken when it is there. The picture is the same, so no mean starts over.
    fn gather_clays(&mut self) -> Result<(), String> {
        /// Still pictures before: the path tracer's begin then, and a hand that rests between two strokes has gone on.
        const STILL: u32 = 24;
        if self.clay_trees.is_empty() || self.accel_pending || self.tlas.is_none() || self.blas_at.len() != self.scene_ranges.len() {
            return Ok(());
        }
        let (Some(v), Some(i)) = (self.vertex_buf.as_ref(), self.index_buf.as_ref()) else { return Ok(()) };
        let still = self.still_frames >= STILL;
        let sculpted = self.clay_cards.as_ref().map_or(Vec::new(), |c| c.drawn());
        let mut there: Vec<usize> = Vec::new();
        for (ri, r) in self.scene_ranges.iter().enumerate() {
            let Some(t) = self.clay_trees.get_mut(&r.mesh_id) else { continue };
            if t.whole_ready(&self.ctx) {
                there.extend(still.then_some(ri));
            } else if still && !t.whole_begun() && !sculpted.contains(&r.mesh_id) {
                t.begin_whole(&self.ctx, &r.traced(v.device_address, i.device_address))?;
            }
        }
        if there.is_empty() {
            return Ok(());
        }
        self.ctx.wait_in_flight()?;
        for ri in there {
            let r = &self.scene_ranges[ri];
            let Some(whole) = self.clay_trees.remove(&r.mesh_id).and_then(|t| t.into_whole(&self.ctx)) else {
                self.accel_pending = true;
                return Ok(());
            };
            self.mesh_blas_info[ri].9 = whole.device_address;
            self.blas_keys[ri] = (r.blas_key(), None);
            std::mem::replace(&mut self.blases[self.blas_at[ri]], whole).destroy(&self.ctx);
        }
        self.rebuild_tlas_only()
    }

    /// What was refitted while it moved is built well once it is still: a refit keeps the tree of an earlier pose, which
    /// is slower to trace the farther the shape has gone from it. In place, so no picture changes and the instances stay.
    ///
    /// Standard: Unreal refits its skeletal meshes' ray tracing geometry while they move and builds it again in between.
    fn tighten_blases(&mut self) {
        /// Pictures without a pose: a drag that rests a moment is not over.
        const STILL: u32 = 8;
        if self.blas_loose.is_empty() || self.accel_pending || self.tlas.is_none() || self.blas_at.len() != self.scene_ranges.len() {
            return;
        }
        self.loose_for += 1;
        if self.loose_for <= STILL {
            return;
        }
        let loose = std::mem::take(&mut self.blas_loose);
        let (vertex_bda, index_bda) = match (self.vertex_buf.as_ref(), self.index_buf.as_ref()) {
            (Some(v), Some(i)) => (v.device_address, i.device_address),
            _ => return,
        };
        let _ = self.ctx.wait_in_flight();
        let mut done: HashSet<usize> = HashSet::new();
        for (ri, r) in self.scene_ranges.iter().enumerate() {
            let at = self.blas_at[ri];
            if !loose.contains(&r.mesh_id) || !self.blases[at].updatable() || !done.insert(at) {
                continue;
            }
            let input = match (r.curve, r.strands) {
                (Some(c), Some(s)) => {
                    let place = At { base: s.seg_off, segs: c.seg_cnt, points: 0 };
                    // (its boxes are those of its last refit)
                    let Some(Ok(bda)) = self.strand_rider.as_mut().map(|x| x.ready_boxes(&self.ctx, place, r.mesh_id, || Err("none".into()))) else {
                        continue;
                    };
                    BlasInput::Boxes { bda, count: c.seg_cnt }
                }
                (Some(_), None) => continue,
                (None, _) => r.traced(vertex_bda, index_bda),
            };
            if let Err(e) = self.blases[at].build_again(&self.ctx, &input) {
                eprintln!("[rostrum-rt] mesh {} is traced as it was refitted: {e}", r.mesh_id);
            }
        }
        // (the boxes round them may be tighter now)
        self.tlas_dirty |= !done.is_empty();
    }

    /// A new TLAS (and gInstances) over the BLASes as they stand (`mesh_blas_info` addresses), for when a BLAS was
    /// replaced (refit_dynamic_blases); the BLASes and the vertex / index arenas stay.
    fn rebuild_tlas_only(&mut self) -> Result<(), String> {
        let perf_on = std::env::var("ROSTRUM_PERF").ok().is_some_and(|v| !matches!(v.trim(), "" | "0" | "false" | "no" | "off"));
        let t0 = if perf_on { Some(std::time::Instant::now()) } else { None };
        let addrs: Vec<vk::DeviceAddress> = self.mesh_blas_info.iter().map(|b| b.9).collect();
        let (gpu_instances, vk_instances, draws) = self.build_instance_lists(Some(&addrs));
        let _ = self.ctx.wait_in_flight();
        self.descriptors_dirty |= !self.tlas.as_ref().is_some_and(|t| t.takes(vk_instances.len() as u32));
        let tlas = Tlas::build(&self.ctx, self.tlas.take(), &vk_instances)?;
        if let Some(t0) = t0 {
            eprintln!("perf-info 3d rt.tlas {:.1} ms mode=rebuild instances={} reason=tlas_only", t0.elapsed().as_secs_f64() * 1000.0, vk_instances.len());
        }
        self.tlas = Some(tlas);
        self.put_instances(&gpu_instances, false)?;
        self.raster_draws = draws;
        self.tlas_dirty = false;
        self.instances_dirty = false;
        Ok(())
    }

    /// LUNA-NEXT rank 5: the strands of a mesh already set (none clears them). False: no such mesh.
    pub fn set_mesh_curves(&mut self, id: u64, strands: Arc<Rows>) -> bool {
        if !self.meshes.contains_key(&id) {
            return false;
        }
        let facts = strands.facts;
        self.stamps.curves_set(id, (facts.segs > 0).then_some(facts.hash));
        self.end_ride(id);
        self.mesh_local_aabb.remove(&id);
        self.drop_tubes(id);
        let changed = if facts.segs == 0 {
            self.mesh_curves.remove(&id).is_some()
        } else {
            self.mesh_curves.insert(id, Groom { facts, sent: Some(strands) });
            true
        };
        if changed {
            self.scene_dirty = true;
            if !self.lock_accum {
                self.accum_index = 0;
            }
        }
        true
    }

    /// The strands of `id` ride no more: those on the card are put back as they were sent (lay_rides). Whether they rode.
    fn end_ride(&mut self, id: u64) -> bool {
        if self.card_posed.contains(&id) {
            self.rides_due.insert(id);
        } else {
            self.rides_due.remove(&id);
        }
        // (the next rig may have its points in a buffer of the same name)
        if let Some(r) = self.strand_rider.as_mut() {
            r.unname(Some(id));
        }
        self.mesh_rides.remove(&id).is_some()
    }

    /// The tubes made of the strands a mesh had (fit_curve_tubes) go: made of the ones it has now when they are needed.
    fn drop_tubes(&mut self, id: u64) {
        if self.mesh_curves.contains_key(&id) {
            if let Some(m) = self.meshes.get_mut(&id).filter(|m| !m.vertices.is_empty()) {
                m.vertices = Held::default();
                m.indices = Held::default();
                self.stamps.mesh_moved(id);
                self.scene_dirty = true;
            }
        }
    }

    /// Whether the table of a rig's places is on the card (strand_ride.rs).
    pub fn holds_ride_skin(&self, on: crate::strand_ride::OnRig, places: u32) -> bool {
        self.strand_rider.as_ref().is_some_and(|r| r.holds_skin(on, places))
    }

    /// The strands of a mesh laid on their skin as it is now (None: as they were sent). Nothing of the scene is uploaded
    /// but the pose (`lay_rides`), and `lists` with its skin the first time: they are not kept here. False: it has no
    /// strands, or not as many as `ride` has roots, or the card has no room for what they ride on.
    pub fn set_mesh_ride(
        &mut self,
        id: u64,
        ride: Option<Arc<Ride>>,
        lists: Option<(&crate::strand_ride::RideLists, Option<&crate::groom_frames::RideSkin>)>,
    ) -> bool {
        let Some(facts) = self.mesh_curves.get(&id).map(|g| g.facts) else { return false };
        if ride.as_ref().is_some_and(|r| facts.strands != r.bind.strands || r.rig().is_some_and(|rig| self.rig_key(rig).is_none())) {
            return false;
        }
        match ride {
            Some(r) => {
                self.ensure_rider();
                let Some(rider) = self.strand_rider.as_mut() else { return false };
                if !rider.holds(id, &r) {
                    let Some((lists, skin)) = lists else { return false };
                    let (ctx, rigs) = (&self.ctx, &mut self.rigs);
                    let idle = || {
                        ctx.wait_in_flight()?;
                        rigs.as_mut().map_or(Ok(()), |r| r.wait(ctx))
                    };
                    if let Err(e) = rider.take(ctx, id, &r, lists, skin, idle) {
                        eprintln!("[rostrum-rt] hair {id}: {e}");
                        return false;
                    }
                }
                self.mesh_rides.insert(id, r);
            }
            None => {
                if !self.end_ride(id) {
                    return true;
                }
            }
        }
        self.ride_told(id);
        true
    }

    /// The strands of `id` lie elsewhere from the next picture on: what goes by where they are learns of it.
    pub(super) fn ride_told(&mut self, id: u64) {
        let Some(segs) = self.mesh_curves.get(&id).map(|g| g.facts.segs as usize) else { return };
        let bounds = self.mesh_rides.get(&id).map(|r| r.bounds);
        let pose = self.stamps.posed(id, bounds.is_some());
        self.drop_tubes(id);
        match bounds {
            Some(b) => {
                // what scene_bounds_now would find in them
                self.mesh_local_aabb.insert(id, (segs, b));
                self.rides_due.insert(id);
            }
            None => {
                self.mesh_local_aabb.remove(&id);
            }
        }
        match self.scene_ranges.iter_mut().find(|x| x.mesh_id == id) {
            // traced in pieces till now: a piece is no segment
            Some(x) if x.curve.is_some_and(|c| c.path == crate::curves::CurvePath::Lss) => self.scene_dirty = true,
            Some(x) => x.stamp.pose = pose,
            None => {}
        }
        if !self.lock_accum {
            self.accum_index = 0;
        }
    }

    /// The strands of `id` were just laid, or put back: the BLAS over them is refitted before it is next traced, or
    /// built where there is none to refit.
    pub(super) fn strands_laid(&mut self, id: u64) {
        let traced = |r: &MeshRange| r.mesh_id == id && r.curve.is_some_and(|c| c.path == crate::curves::CurvePath::Analytic);
        let live = self.ctx.supports_rt
            && !self.accel_pending
            && self.tlas.is_some()
            && self.blas_at.len() == self.scene_ranges.len()
            && self.mesh_blas_info.len() == self.scene_ranges.len();
        if live && self.scene_ranges.iter().any(traced) {
            self.blas_refit_pending.insert(id);
        } else {
            self.accel_pending = true;
        }
    }

    /// The rows of `id` as they were sent, brought back from the card when they are there alone.
    fn strands_sent(&self, id: u64) -> Result<Arc<Rows>, String> {
        let g = self.mesh_curves.get(&id).ok_or("no strands")?;
        if let Some(sent) = &g.sent {
            return Ok(sent.clone());
        }
        let (first, count, true) = self.geometry.strand_rows(id).ok_or("strands that lie nowhere")? else {
            return Err("strands that lie in pieces".into());
        };
        let buf = self.curve_buf.as_ref().ok_or("strands without their buffer")?;
        let mut rows: Vec<Row> = buf.read(&self.ctx, first as u64 * Stream::Segments.unit(), count as usize)?;
        if self.card_posed.contains(&id) {
            let rider = self.strand_rider.as_ref().ok_or("posed strands without their rest")?;
            let at = g.facts.segs as usize;
            for (row, p) in rows[at..].iter_mut().zip(rider.rest_points(&self.ctx, id)?) {
                row[..3].copy_from_slice(&p.map(f32::to_bits));
            }
        }
        Ok(Arc::new(Rows { rows, facts: g.facts }))
    }

    /// The strands of `id` where they are: in their pose, or as they were sent.
    fn strands_now(&self, id: u64) -> Result<Vec<GpuCurveSegment>, String> {
        let sent = self.strands_sent(id)?;
        let segs = unpack(&sent.rows, sent.facts.segs as usize);
        let Some(r) = self.mesh_rides.get(&id) else { return Ok(segs) };
        let on = self.strand_rider.as_ref().ok_or("strands that ride without their kernels")?.lists(&self.ctx, id)?;
        // on a rig: as its points say, which the card has
        if let (Some(rig), Some(skin)) = (r.rig(), &on.skin) {
            let (points, _) = self.rigs.as_ref().ok_or("strands on a rig that is not there")?.points_now(&self.ctx, rig)?;
            return Ok(crate::strand_ride::posed(&segs, &on.lists(), &skin.turns(&points)));
        }
        Ok(crate::strand_ride::posed(&segs, &on.lists(), &r.turns))
    }

    /// Before the buffers are given back: the strands that lie in them alone are brought back here, to be written again.
    fn bring_strands_back(&mut self) {
        let alone: Vec<u64> = self.mesh_curves.iter().filter(|(_, g)| g.sent.is_none()).map(|(&id, _)| id).collect();
        for id in alone {
            match self.strands_sent(id) {
                Ok(rows) => {
                    if let Some(g) = self.mesh_curves.get_mut(&id) {
                        g.sent = Some(rows);
                    }
                }
                Err(e) => eprintln!("[rostrum-rt] the strands of {id} were lost: {e}"),
            }
        }
    }

    fn ensure_rider(&mut self) {
        if self.strand_rider.is_none() && !self.rider_failed {
            match StrandRider::new(&self.ctx) {
                Ok(r) => self.strand_rider = Some(r),
                Err(e) => {
                    eprintln!("[rostrum-rt] {e}; hair stays where it was sent");
                    self.rider_failed = true;
                }
            }
        }
    }

    /// How a live view through this camera draws each groom (raster.rs strand_lod), by object id, with its pieces a
    /// segment. A groom in several places: as the nearest and the least crowded of them needs.
    fn strand_lods(&self, view: &Mat4, proj_gl: &Mat4, w: u32, h: u32) -> HashMap<u32, (crate::raster::StrandLod, u32)> {
        let mut out = HashMap::new();
        for r in &self.scene_ranges {
            let (Some(s), Some(m)) = (r.strands, self.meshes.get(&r.mesh_id)) else { continue };
            if s.shape.per == 0 {
                continue;
            }
            let b = self.mesh_rides.get(&r.mesh_id).map_or(s.shape.bounds, |x| x.bounds);
            let mut at = (0.0f32, f32::MAX);
            let seen = m.transforms.iter().all(|t| match crate::raster::box_on_screen(&b, t, view, proj_gl, w, h) {
                Some((px, area)) => {
                    // (one out of the picture asks for nothing)
                    if area > 0.0 {
                        at = (at.0.max(px), at.1.min(area));
                    }
                    true
                }
                None => false,
            });
            if seen {
                let area = if at.1 == f32::MAX { 0.0 } else { at.1 };
                out.insert(r.obj_id, (crate::raster::strand_lod(s.shape.per, s.seg_cnt / s.shape.per, at.0 * s.shape.length, area), s.steps));
            }
        }
        out
    }

    /// The strands that are due and not on a rig: laid from the turns the host sent, or put back. Those on a rig are
    /// laid with it (rigs.rs lay_rigs), and nothing waits for them.
    fn rides_to_lay(&self) -> HashSet<u64> {
        let on_rig = |id: &u64| self.mesh_rides.get(id).is_some_and(|r| r.on.is_some());
        self.rides_due.iter().copied().filter(|id| !on_rig(id)).collect()
    }

    /// Lays the strands whose pose changed in gCvSegments, on the card (strand_ride.rs), and puts back those that ride no
    /// more. After any upload of the scene, before anything draws or builds from them.
    fn lay_rides(&mut self) -> Result<(), String> {
        let due = self.rides_to_lay();
        if due.is_empty() {
            return Ok(());
        }
        let t0 = std::time::Instant::now();
        let _ = self.ctx.wait_in_flight();
        self.rigs_settle();
        self.rides_due.retain(|id| !due.contains(id));
        let mut back: Vec<u64> = Vec::new();
        self.ensure_rider();
        let (Some(rider), Some(buf)) = (self.strand_rider.as_mut(), self.curve_buf.as_ref()) else { return Ok(()) };
        let (mut sent, mut strands) = (0usize, 0usize);
        let mut laid: Vec<(u64, At)> = Vec::new();
        for &id in &due {
            let (Some(g), Some((base, _, true))) = (self.mesh_curves.get(&id), self.geometry.strand_rows(id)) else { continue };
            // (rows still on their way: the upload that brings them asks again)
            if g.sent.is_some() {
                self.rides_due.insert(id);
                continue;
            }
            let at = At { base, segs: g.facts.segs, points: g.facts.points };
            match self.mesh_rides.get(&id) {
                Some(ride) => {
                    let stamp = self.stamps.of(id).curves;
                    // kept by nobody and not at rest: nothing may be taken for their rest
                    if self.card_posed.contains(&id) && !rider.keeps(id, stamp) {
                        eprintln!("[rostrum-rt] hair {id} has lost its rest");
                        continue;
                    }
                    match rider.ready(&self.ctx, buf.buffer, at, id, stamp, ride) {
                        Ok(()) => {
                            sent += ride.bytes();
                            strands += ride.bind.strands as usize;
                            laid.push((id, at));
                        }
                        Err(e) => eprintln!("[rostrum-rt] hair {id} stays where it lay: {e}"),
                    }
                }
                None if self.card_posed.contains(&id) => {
                    if let Err(e) = rider.put_back(&self.ctx, buf.buffer, at, id) {
                        self.rides_due.extend(&due);
                        return Err(e);
                    }
                    self.card_posed.remove(&id);
                    back.push(id);
                }
                None => {}
            }
        }
        if !laid.is_empty() {
            let rider = &*rider;
            let done = self.ctx.submit_one_shot(|cmd| rider.record(&self.ctx, cmd, &laid));
            // (laid or not: their rest is kept either way)
            self.card_posed.extend(laid.iter().map(|l| l.0));
            if let Err(e) = done {
                self.rides_due.extend(&due);
                return Err(e);
            }
        }
        for id in laid.iter().map(|l| l.0).chain(back) {
            self.strands_laid(id);
        }
        if perf_info_on() {
            eprintln!("perf-info 3d rt.ride {:.1} ms bytes={sent} strands={strands}", t0.elapsed().as_secs_f64() * 1000.0);
        }
        self.rt_derived_stale = true;
        Ok(())
    }

    /// Makes a curves mesh's tubes when the path tracer is about to need them, and frees them when it no longer does
    /// (curves.rs: traced as tubes, or glowing, since the light sampler picks triangles). Raster never does, so a
    /// groom that is only looked at, or traced as curves, has none.
    fn fit_curve_tubes(&mut self) {
        if self.mesh_curves.is_empty() {
            return;
        }
        let caps = crate::curves::CurveCaps { ray_tracing: self.ctx.supports_rt, lss: self.ctx.supports_lss };
        let forced = crate::curves::curve_path_from_env(std::env::var("ROSTRUM_RT_CURVES").ok().as_deref());
        let all = crate::curves::traces_tubes(caps, forced);
        let changed: Vec<(u64, bool)> = self
            .mesh_curves
            .keys()
            .filter_map(|id| {
                let m = self.meshes.get(id)?;
                let want = all || self.mesh_light(m.material_id).is_some();
                (want == m.vertices.is_empty()).then_some((*id, want))
            })
            .collect();
        for (id, want) in changed {
            // (its rig may have a pose no picture has laid)
            if let (true, Some(rig), Some(rigs)) = (want, self.mesh_rides.get(&id).and_then(|r| r.rig()), self.rigs.as_mut()) {
                if let Err(e) = rigs.pose_now(&self.ctx, rig) {
                    eprintln!("[rostrum-rt] {e}");
                }
            }
            let made = if want { self.strands_now(id).map(|s| crate::curves::tubes(&s)) } else { Ok(Default::default()) };
            let (vertices, indices) = match made {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("[rostrum-rt] no tubes for the strands of {id}: {e}");
                    continue;
                }
            };
            if let Some(m) = self.meshes.get_mut(&id) {
                m.vertices = vertices.into();
                m.indices = indices.into();
                self.stamps.mesh_moved(id);
                self.scene_dirty = true;
            }
        }
    }

    /// The light a material's surface gives off as (colour, strength), when the light tree samples its meshes; None =
    /// it doesn't glow, or its glow comes from a node graph (no closed form here: its hits still add emission).
    fn mesh_light(&self, mat_id: u32) -> Option<([f32; 3], f32)> {
        let mat = self.materials.get(mat_id as usize).or_else(|| self.materials.first())?;
        let op_scale = if mat.sheen_params[2] <= 0.0 && mat.tex_ids1[1] == TEX_NONE {
            mat.base_color_alpha[3].clamp(0.0, 1.0)
        } else {
            1.0
        };
        let e_str = mat.emission_strength[3].max(0.0) * op_scale;
        // An emission texture REPLACES the emission colour (bsdf.slang emitColor = texture rgb; lights.slang
        // emissiveMeshRadiance does the same per sample), so the tree's energy uses the texture's mean
        // luminance when we hold one (light_tex_lum), else a conservative 0.5.
        let emit_tex = mat.tex_ids1[0];
        let emit_rgb: [f32; 3] = if emit_tex != TEX_NONE {
            let mean = self
                .light_tex_lum
                .get(&emit_tex)
                .filter(|(_, _, lum)| !lum.is_empty())
                .map(|(_, _, lum)| (lum.iter().map(|v| v.max(0.0)).sum::<f32>() / lum.len() as f32).max(0.0))
                .unwrap_or(0.5);
            [mean, mean, mean]
        } else {
            [mat.emission_strength[0], mat.emission_strength[1], mat.emission_strength[2]]
        };
        let e_lum = (0.2126 * emit_rgb[0] + 0.7152 * emit_rgb[1] + 0.0722 * emit_rgb[2]).max(0.0) * e_str;
        (e_lum > 1e-4 && mat.svm_span[1] == 0).then_some((emit_rgb, e_str))
    }

    /// All the light tree takes from the meshes: each glowing one's triangles (their stamp), light, places and first
    /// instance, and how many instances there are (its table by instance). Empty when nothing glows.
    fn emissive_key(&self) -> Vec<u32> {
        let mut key: Vec<u32> = Vec::new();
        for (b, r) in self.mesh_blas_info.iter().zip(&self.scene_ranges) {
            let Some(m) = self.meshes.get(&b.0) else { continue };
            if let Some((rgb, strength)) = self.mesh_light(b.4) {
                let stamp = self.stamps.of(b.0).mesh;
                key.extend([stamp as u32, (stamp >> 32) as u32, r.inst_off, m.transforms.len() as u32, strength.to_bits()]);
                key.extend(rgb.map(f32::to_bits));
                m.transforms.iter().for_each(|t| key.extend(t.to_cols_array().map(f32::to_bits)));
            }
        }
        if !key.is_empty() {
            key.push(self.geometry.slot_count(self.has_placeholder_mesh));
        }
        key
    }

    /// Secondary UV set (`st1`) for a mesh already set (`uv1.len()` = vertex count; empty clears it).
    pub fn set_mesh_uv1(&mut self, id: u64, uv1: Vec<[f32; 2]>) -> bool {
        let Some(m) = self.meshes.get(&id) else { return false };
        if uv1.is_empty() {
            self.stamps.uv1_set(id, &uv1);
            if self.uv1_sets.remove(&id).is_some() {
                self.scene_dirty = true;
                if !self.lock_accum {
                    self.accum_index = 0;
                }
            }
            return true;
        }
        if uv1.len() != m.vertices.len() {
            return false;
        }
        self.stamps.uv1_set(id, &uv1);
        self.uv1_sets.insert(id, uv1.into());
        self.scene_dirty = true;
        if !self.lock_accum {
            self.accum_index = 0;
        }
        true
    }

    /// Per-vertex clay mask shade for a mesh already set (`shade.len()` = its vertex count; empty clears it).
    /// Raster-only: the path tracer's buffers and acceleration structures are untouched.
    pub fn set_mesh_mask_shade(&mut self, id: u64, shade: Vec<f32>) -> bool {
        let Some(m) = self.meshes.get_mut(&id) else { return false };
        if !shade.is_empty() && shade.len() != m.vertices.len() {
            return false;
        }
        if m.mask_shade == shade {
            return true;
        }
        // (as update_mesh_verts: a mask lies where the vertices do)
        self.scene_dirty |= !shade.is_empty() && self.stamps.shared(id);
        m.mask_shade = shade;
        self.mask_stamps.insert(id, self.stamps.fresh());
        self.raster_mask_dirty = true;
        true
    }

    /// Fast transform-only update (<0.2 ms TLAS refit, keeps existing BLASes intact!)
    pub fn set_mesh_transforms(&mut self, id: u64, transforms: Vec<Mat4>) -> bool {
        if let Some(m) = self.meshes.get_mut(&id) {
            if m.transforms == transforms {
                return true;
            }
            // prev_transforms keeps what the last rendered frame drew (motion vectors are frame to frame).
            let same_count = stage_mesh_transforms(m, transforms);
            if same_count && !self.scene_dirty {
                self.tlas_dirty = true;
                self.instances_dirty = true;
                if !self.lock_accum {
                    self.accum_index = 0;
                }
                return true;
            }
            self.scene_dirty = true;
            if !self.lock_accum {
                self.accum_index = 0;
            }
            return true;
        }
        false
    }

    /// Luna M5 Slice E: each instance's transform at shutter open (`t0`) and close (`t1`) for in-engine motion
    /// blur (`t0.len() == t1.len()` == the mesh's instance count; empty clears). The renderer's current transforms
    /// stay what raster, picking and a non-sliced render use. False = no such mesh or mismatched counts.
    pub fn set_mesh_motion_transforms(&mut self, id: u64, t0: &[Mat4], t1: &[Mat4]) -> bool {
        let Some(m) = self.meshes.get(&id) else { return false };
        if t0.is_empty() {
            if self.mesh_motion.remove(&id).is_some() && self.motion_slices > 1 && !self.lock_accum {
                self.accum_index = 0;
            }
            return true;
        }
        if t0.len() != t1.len() || t0.len() != m.transforms.len() {
            return false;
        }
        let pairs = t0
            .iter()
            .zip(t1.iter())
            .map(|(a, b)| crate::accel::MotionTransformPair { t0: mat4_rows3x4(a), t1: mat4_rows3x4(b) })
            .collect();
        self.mesh_motion.insert(id, pairs);
        if self.motion_slices > 1 && !self.lock_accum {
            self.accum_index = 0;
        }
        true
    }

    /// LUNA-NEXT rank 6: a mesh's vertex positions (and optional shutter normals when available at both shutter
    /// samples) at shutter open (`p0`/`n0`) and close (`p1`/`n1`), one per vertex (empty clears). The vertices
    /// themselves stay what raster, picking and an unsliced render use. A mesh whose two position sets match is not
    /// stored (nothing to blur). False = no such mesh, counts that are not its vertex count, or no room on the card.
    pub fn set_mesh_deform_motion(
        &mut self,
        id: u64,
        p0: &[[f32; 3]],
        p1: &[[f32; 3]],
        n0: &[[f32; 3]],
        n1: &[[f32; 3]],
    ) -> bool {
        let Some(n) = self.meshes.get(&id).map(|m| m.vertices.len()) else { return false };
        let had = self.deforms(id);
        if p0.is_empty() {
            self.deforms_no_more(id);
        } else {
            if p0.len() != p1.len() || p0.len() != n {
                return false;
            }
            if (!n0.is_empty() || !n1.is_empty()) && (n0.len() != n || n1.len() != n) {
                return false;
            }
            // (a card without ray tracing has no slices: motion_slice_setup)
            if self.ctx.supports_rt && crate::shutter::is_moving(p0, p1, crate::accel::MOTION_EPS) {
                if let Err(e) = self.deform_on_card(id, p0, p1, n0, n1) {
                    eprintln!("[rostrum-rt] mesh {id} is not blurred as it deforms: {e}");
                    self.deforms_no_more(id);
                    return false;
                }
            } else {
                self.deforms_no_more(id);
            }
        }
        // a deforming mesh needs an updatable BLAS (build_accel), one that stopped deforming may keep it
        if self.deforms(id) && !had {
            self.scene_dirty |= self.stamps.shared(id); // (as update_mesh_verts)
            self.accel_pending = self.ctx.supports_rt;
        }
        if self.motion_slices > 1 && !self.lock_accum {
            self.accum_index = 0;
        }
        true
    }

    fn deforms(&self, id: u64) -> bool {
        self.shutter.as_ref().is_some_and(|s| s.holds(id))
    }

    fn deforms_no_more(&mut self, id: u64) {
        if let Some(s) = self.shutter.as_mut() {
            s.forget(&self.ctx, id);
        }
    }

    fn deform_on_card(&mut self, id: u64, p0: &[[f32; 3]], p1: &[[f32; 3]], n0: &[[f32; 3]], n1: &[[f32; 3]]) -> Result<(), String> {
        if self.shutter.is_none() {
            self.shutter = Some(crate::shutter::Shutter::new(&self.ctx)?);
        }
        self.shutter.as_mut().map_or(Ok(()), |s| s.set(&self.ctx, id, p0, p1, n0, n1))
    }

    /// Before the vertices are moved or written: the meshes left at a time of the shutter lie as they were sent again.
    fn shutter_shuts(&mut self) {
        if self.shutter.as_ref().is_some_and(|s| s.any_apart()) {
            if let Err(e) = self.apply_deform_slice(-1.0) {
                eprintln!("[rostrum-rt] deforming meshes are not put back: {e}");
            }
        }
    }

    /// LUNA-NEXT rank 6: every deforming mesh's vertices at shutter time `t` (0..1; < 0 = its own vertices), made where they
    /// lie (shutter.rs), and its BLAS refit, all in one submit. A mesh whose BLAS can't refit (built before it deformed)
    /// keeps its own vertices.
    fn apply_deform_slice(&mut self, t: f32) -> Result<(), String> {
        if self.blas_at.len() != self.scene_ranges.len() {
            return Ok(());
        }
        let Some(s) = self.shutter.as_mut().filter(|s| !s.is_empty()) else { return Ok(()) };
        let (Some(vbuf), Some(ib)) = (self.vertex_buf.as_ref(), self.index_buf.as_ref()) else { return Ok(()) };
        let (vb, ib) = (vbuf.device_address, ib.device_address);
        let (blases, at, ranges) = (&self.blases, &self.blas_at, &self.scene_ranges);
        let refit: Vec<usize> = (0..ranges.len())
            .filter(|&ri| ranges[ri].curve.is_none() && blases[at[ri]].updatable() && s.fits(ranges[ri].mesh_id, ranges[ri].v_cnt))
            .collect();
        if refit.is_empty() {
            return Ok(());
        }
        let meshes: Vec<(u64, u32)> = refit.iter().map(|&ri| (ranges[ri].mesh_id, ranges[ri].v_off)).collect();
        let ctx = &self.ctx;
        ctx.submit_one_shot(|cmd| {
            crate::deform_gpu::barrier(ctx, cmd);
            s.record(ctx, cmd, vbuf.buffer, &meshes, t);
            crate::deform_gpu::barrier(ctx, cmd);
            for &ri in &refit {
                let r = &ranges[ri];
                unsafe { blases[at[ri]].cmd_update(ctx, cmd, &r.traced(vb, ib)) };
            }
            crate::deform_gpu::barrier(ctx, cmd);
        })?;
        s.done(&meshes, t);
        // at a shutter time the BLAS holds another shape than the mesh's: one kept past it is built again
        for ri in refit {
            self.blas_keys[ri].0.stamp = if t < 0.0 { self.scene_ranges[ri].blas_key().stamp } else { 0 };
        }
        Ok(())
    }

    /// Luna M5 Slice E: time slices per wavefront render (1 = off; at most MOTION_SLICES_MAX, and never more than a
    /// render's samples). With > 1 and a moving instance, a render's samples are split evenly over `slices` shutter
    /// times (stratified: slice_time): the TLAS is refit and gInstances rewritten at each, all into one accumulation.
    /// LUNA-NEXT rank 6: the whole render's samples per pixel while the host renders it as accumulated slices
    /// (0 = no such render). Changes no picture by itself: the next slices choose and guide as that render.
    pub fn set_render_samples(&mut self, spp: u32) {
        self.host_render_spp = (spp > 0).then_some(spp);
        if spp == 0 {
            self.slice_guide_live = false;
        }
    }

    pub fn set_motion_slices(&mut self, slices: u32) {
        let s = slices.clamp(1, MOTION_SLICES_MAX);
        if s != self.motion_slices {
            self.motion_slices = s;
            if !self.lock_accum {
                self.accum_index = 0;
            }
        }
    }

    /// Slice E: the scene's instances in TLAS order with their motion pairs (MotionTransformPair, custom index,
    /// mask, instance flags, BLAS address), plus gInstances as they stand. None when nothing moves (or no TLAS).
    fn motion_slice_setup(
        &self,
    ) -> Option<(Vec<GpuInstance>, Vec<(crate::accel::MotionTransformPair, u32, u8, u8, vk::DeviceAddress)>)> {
        if self.has_placeholder_mesh || (self.mesh_motion.is_empty() && !self.shutter.as_ref().is_some_and(|s| !s.is_empty())) || self.tlas.is_none() {
            return None;
        }
        if self.mesh_blas_info.len() != self.scene_ranges.len() {
            return None;
        }
        let addrs: Vec<vk::DeviceAddress> = self.mesh_blas_info.iter().map(|b| b.9).collect();
        let (gpu, _, _) = self.build_instance_lists(None);
        // (a free slot stays one)
        let still = crate::accel::MotionTransformPair::fixed(mat4_rows3x4(&Mat4::IDENTITY));
        let mut pairs: Vec<_> = (0..gpu.len() as u32).map(|i| (still, i, 0u8, 0u8, 0 as vk::DeviceAddress)).collect();
        // LUNA-NEXT rank 6: a deforming mesh moves too (apply_deform_slice)
        let mut moving = self
            .scene_ranges
            .iter()
            .any(|r| r.curve.is_none() && self.deforms(r.mesh_id));
        for (ri, r) in self.scene_ranges.iter().enumerate() {
            let Some(m) = self.meshes.get(&r.mesh_id) else { continue };
            let mm = self.mesh_motion.get(&r.mesh_id).filter(|v| v.len() == m.transforms.len());
            let flags = self.instance_flags(r.opaque, addrs[ri]);
            for (j, xf) in m.transforms.iter().take(r.inst_cnt as usize).enumerate() {
                let pair = match mm {
                    Some(v) => v[j],
                    None => crate::accel::MotionTransformPair::fixed(mat4_rows3x4(xf)),
                };
                moving |= crate::accel::is_moving_transform(&pair, crate::accel::MOTION_EPS);
                let inst_idx = r.inst_off + j as u32;
                pairs[inst_idx as usize] = (pair, inst_idx, r.ray_mask, flags.as_raw() as u8, addrs[ri]);
            }
        }
        if !moving || gpu.len() != pairs.len() {
            return None;
        }
        Some((gpu, pairs))
    }

    /// Slice E: gInstances + the TLAS at shutter time `t` (0..1). `t` < 0 = the current transforms.
    fn apply_motion_slice(
        &mut self,
        gpu_base: &[GpuInstance],
        pairs: &[(crate::accel::MotionTransformPair, u32, u8, u8, vk::DeviceAddress)],
        t: f32,
    ) -> Result<(), String> {
        let inst = if t < 0.0 {
            let fixed: Vec<_> = pairs
                .iter()
                .zip(gpu_base.iter())
                .map(|(p, g)| {
                    let mut m = [0.0f32; 12];
                    m[0..4].copy_from_slice(&g.model_row0);
                    m[4..8].copy_from_slice(&g.model_row1);
                    m[8..12].copy_from_slice(&g.model_row2);
                    (crate::accel::MotionTransformPair::fixed(m), p.1, p.2, p.3, p.4)
                })
                .collect();
            crate::accel::build_motion_tlas_instances_at_time(&fixed, 0.0)
        } else {
            crate::accel::build_motion_tlas_instances_at_time(pairs, t)
        };
        let mut gpu = gpu_base.to_vec();
        if t >= 0.0 {
            for (g, vi) in gpu.iter_mut().zip(inst.iter()) {
                let m = vi.transform.matrix;
                g.model_row0.copy_from_slice(&m[0..4]);
                g.model_row1.copy_from_slice(&m[4..8]);
                g.model_row2.copy_from_slice(&m[8..12]);
                // normal rows = (M^-1)^T as rows = the columns of M^-1 (as build_instance_lists), .w flags kept
                let inv = Mat3::from_mat4(crate::accel::rows_to_mat4(&m)).inverse();
                let inv = if inv.is_finite() { inv } else { Mat3::IDENTITY };
                g.normal_row0 = [inv.x_axis.x, inv.x_axis.y, inv.x_axis.z, g.normal_row0[3]];
                g.normal_row1 = [inv.y_axis.x, inv.y_axis.y, inv.y_axis.z, g.normal_row1[3]];
                g.normal_row2 = [inv.z_axis.x, inv.z_axis.y, inv.z_axis.z, g.normal_row2[3]];
            }
        }
        // The slice before is done on the GPU (render_wavefront_impl waits for its ring; the refit below
        // is queued ahead of this one, each behind its own barrier): only an interactive frame still in flight may read these. No
        // whole-device drain per slice (§ 4 item 2).
        self.ctx.wait_async()?;
        // LUNA-NEXT rank 6: the deforming meshes' vertices at t and their BLASes refit, before the TLAS takes their
        // new bounds
        self.apply_deform_slice(t)?;
        let inst = self.with_parts(inst);
        self.tlas.as_mut().ok_or("No TLAS")?.refit(&self.ctx, &inst)?;
        // the same slots every slice: gInstances written in place, its descriptors untouched
        let had = self.instance_buf.as_ref().map(|b| b.buffer);
        self.put_instances(&gpu, false)?;
        if self.instance_buf.as_ref().map(|b| b.buffer) != had {
            self.maybe_refresh_descriptors();
        }
        Ok(())
    }

    /// Slice E: a wavefront render split over `motion_slices` shutter times when something moves (else one plain
    /// render). Slice k renders spp_k = its share of `total_spp` at t = (k + 0.5) / n, all into one accumulation
    /// (reset only at k = 0; adaptive early-out off until the last sample, so every pixel sees every slice). The
    /// TLAS and gInstances go back to the current transforms afterwards; OIDN / readback run once, after this.
    fn render_wavefront_sliced(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        total_spp: u32,
        max_bounces: u32,
        reset_accum: bool,
    ) -> Result<(), String> {
        if reset_accum {
            // every slice (and the sparse-texture prepass) of this accumulation uses the same cone scale
            // (a host slice loop's first slice: the whole render's, LUNA-NEXT rank 6)
            self.tex_cone_spp = self.host_render_spp.unwrap_or(0).max(total_spp).max(1);
        }
        let n = self.motion_slices.min(total_spp.max(1));
        let setup = if n > 1 { self.motion_slice_setup() } else { None };
        let Some((gpu_base, pairs)) = setup else {
            return self.render_wavefront_impl(width, height, view_mat, proj_mat, total_spp, max_bounces, reset_accum);
        };
        self.wf_until = None; // (the scene is moved from slice to slice: none stops part way)
        let total = total_spp.max(1);
        let was_locked = self.lock_accum;
        self.lock_accum = true;
        // LUNA-NEXT rank 6: every slice decides (light split, path guiding) as this whole render and the slices share
        // one guide table; an accumulation of several sliced renders rotates their shutter times (slice_time)
        self.motion_render_spp = Some(total);
        self.slice_guide_live = false;
        self.motion_accum_round = if reset_accum { 0 } else { self.motion_accum_round.wrapping_add(1) };
        let round = self.motion_accum_round;
        let mut res = Ok(());
        for k in 0..n {
            let spp_k = slice_spp(total, n, k);
            if spp_k == 0 {
                continue;
            }
            let t = slice_time(k, n, round);
            res = self
                .apply_motion_slice(&gpu_base, &pairs, t)
                .and_then(|_| {
                    self.render_wavefront_impl(width, height, view_mat, proj_mat, spp_k, max_bounces, reset_accum && k == 0)
                });
            if res.is_err() {
                break;
            }
        }
        self.lock_accum = was_locked;
        self.motion_render_spp = None;
        self.slice_guide_live = false;
        let restored = self.apply_motion_slice(&gpu_base, &pairs, -1.0);
        res.and(restored)
    }

    /// Hydra's face for each triangle of a mesh already set (`faces.len()` = its triangle count; empty clears it).
    /// Pick-only: nothing is drawn differently, no buffer changes.
    pub fn set_mesh_face_map(&mut self, id: u64, faces: Vec<u32>) -> bool {
        let Some(m) = self.meshes.get(&id) else { return false };
        if faces.is_empty() {
            self.face_maps.remove(&id);
            return true;
        }
        if faces.len() != m.indices.len() / 3 {
            return false;
        }
        self.face_maps.insert(id, faces);
        true
    }

    /// Light / shadow link masks of a mesh already set (RtMeshData::lightMask / shadowLightMask, `u64::MAX` =
    /// unlinked). Only the instance buffer changes (TLAS refit path, no BLAS work).
    pub fn set_mesh_links(&mut self, id: u64, light_mask: u64, shadow_mask: u64) -> bool {
        if !self.meshes.contains_key(&id) {
            return false;
        }
        let l = split_mask64(light_mask);
        let sh = split_mask64(shadow_mask);
        let v = [l[0], l[1], sh[0], sh[1]];
        let old = self.mesh_links.get(&id).copied().unwrap_or(LINK_ALL);
        if v == LINK_ALL {
            self.mesh_links.remove(&id);
        } else {
            self.mesh_links.insert(id, v);
        }
        if old != v {
            self.tlas_dirty = true;
            self.instances_dirty = true;
            if !self.lock_accum {
                self.accum_index = 0;
            }
        }
        true
    }

    /// The meshes that items of one shape share, all of them, by object id: each instance is an item in the id passes.
    pub fn set_item_meshes(&mut self, objects: HashSet<u32>) {
        if objects != self.item_meshes {
            self.item_meshes = objects;
            self.tlas_dirty = true;
            self.instances_dirty = true;
            if !self.lock_accum {
                self.accum_index = 0;
            }
        }
    }

    /// Every light portal of the scene (empty clears). Rebuilds the light grid (the portal table lives there).
    pub fn set_light_portals(&mut self, portals: Vec<GpuPortal>) {
        if portals == self.portals {
            return;
        }
        self.portals = portals;
        self.lights_dirty = true;
        if !self.lock_accum {
            self.accum_index = 0;
        }
    }

    pub fn set_full_indirect_detail(&mut self, enable: bool) {
        if self.full_indirect_detail != enable {
            self.full_indirect_detail = enable;
            if !self.lock_accum {
                self.accum_index = 0;
            }
        }
    }

    /// A light's emission / gobo image: a bindless RGBA16F (or BC6H) texture plus a luminance copy for the textured
    /// rect / disk importance table. Returns the bindless index or TEX_NONE.
    pub fn add_light_texture(&mut self, w: u32, h: u32, rgba32f: &[f32]) -> u32 {
        if w == 0 || h == 0 || rgba32f.len() < (w as usize) * (h as usize) * 4 {
            return TEX_NONE;
        }
        if self.texture_table_full() {
            return TEX_NONE;
        }
        let kind = crate::textures::TexKind::from_flags(0);
        let tex = match GpuTexture::from_rgba32f_kind(&self.ctx, w, h, rgba32f, kind) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[rostrum-rt] rt_add_light_texture {w}x{h}: {e}");
                return TEX_NONE;
            }
        };
        let idx = self.place_texture(tex);
        let lum = dome_alias::downsample_luminance(w, h, rgba32f, dome_alias::LIGHT_TABLE_MAX_SIDE);
        self.light_tex_lum.insert(idx, lum);
        // (the slot may have held another picture, whose table lies there)
        self.light_tables.clear();
        self.lights_dirty = true;
        idx
    }

    pub fn remove_mesh(&mut self, id: u64) {
        self.face_maps.remove(&id);
        self.undress(id);
        self.mesh_curves.remove(&id);
        self.end_ride(id);
        self.uv1_sets.remove(&id);
        self.stamps.removed(id);
        self.mask_stamps.remove(&id);
        self.deforms_no_more(id);
        self.mesh_motion.remove(&id);
        self.mesh_links.remove(&id);
        self.mesh_prim_color.remove(&id);
        if self.mesh_primvars.remove(&id).is_some() {
            self.attr_bufs_dirty = true;
        }
        self.dynamic_meshes.remove(&id);
        self.blas_refit_pending.remove(&id);
        self.clay_patches.forget(id);
        self.clays.remove(&id);
        if let Some(c) = self.clay_cards.as_mut() {
            c.forget(&self.ctx, id);
        }
        if self.meshes.remove(&id).is_some() {
            self.scene_dirty = true;
            if !self.lock_accum {
                self.accum_index = 0;
            }
        }
    }

    /// The material table, whole; only what differs from the one before is uploaded, and the same again changes nothing.
    pub fn set_materials(&mut self, mats: Vec<GpuMaterial>) {
        let mats = if mats.is_empty() { vec![GpuMaterial::default()] } else { mats };
        if same_bytes(&self.materials, &mats) {
            return;
        }
        // gInstances carries the shade routing bits of the material each mesh wears (shade_route_bits), and index 0 for
        // one past the table: written again only when that is another for a mesh drawn
        let route = |m: &[GpuMaterial], i: u32| ((i as usize) < m.len(), shade_route_bits_u32(m, if (i as usize) < m.len() { i } else { 0 }));
        if self.scene_ranges.iter().any(|r| route(&mats, r.mat_id) != route(&self.materials, r.mat_id)) {
            self.instances_dirty = true;
        }
        self.cutouts_dirty |= self.materials.iter().zip(&mats).any(|(a, b)| cutout_key(a) != cutout_key(b));
        self.materials = mats;
        self.materials_dirty = true;
        if !self.lock_accum {
            self.accum_index = 0;
        }
    }

    /// The analytic lights, whole; the same again changes nothing.
    pub fn set_lights(&mut self, lights: Vec<GpuLight>) {
        if same_bytes(&self.analytic_lights, &lights) {
            return;
        }
        self.analytic_lights = lights;
        self.lights_dirty = true;
        self.raster_lights_dirty = true;
        if !self.lock_accum {
            self.accum_index = 0;
        }
    }

    /// The materials' shader programs and their data, whole; uploaded as set_materials.
    pub fn set_svm_program(&mut self, nodes: &[SvmNode], data: &[[f32; 4]]) {
        if same_bytes(&self.svm_nodes, nodes) && same_bytes(&self.svm_data, data) {
            return;
        }
        self.svm_nodes = nodes.to_vec();
        self.svm_data = data.to_vec();
        self.svm_dirty = true;
        self.materials_dirty = true; // the bump annotations (upload_materials) follow the program
        self.cutouts_dirty = true; // a program may drive the opacity
        if !self.lock_accum {
            self.accum_index = 0;
        }
    }

    pub fn set_world_fog(&mut self, color: [f32; 3], density: f32, height: f32, anisotropy: f32) {
        let new_d = density.max(0.0);
        let new_h = height.max(0.0);
        let new_g = anisotropy.clamp(-0.9, 0.9);
        let changed = (self.fog_density - new_d).abs() > 1e-6
            || (self.fog_height - new_h).abs() > 1e-5
            || (self.fog_anisotropy - new_g).abs() > 1e-5
            || (self.fog_color[0] - color[0]).abs() > 1e-5
            || (self.fog_color[1] - color[1]).abs() > 1e-5
            || (self.fog_color[2] - color[2]).abs() > 1e-5;
        if changed {
            self.fog_color = color;
            self.fog_density = new_d;
            self.fog_height = new_h;
            self.fog_anisotropy = new_g;
            if !self.lock_accum {
                self.accum_index = 0;
            }
        }
    }

    pub fn set_volumes(&mut self, vols: &[GpuVolume], vox: &[u32]) {
        if same_bytes(&self.dense_volumes, vols) && self.volume_voxels == vox {
            return;
        }
        self.dense_volumes = vols.to_vec();
        self.volumes = combined_volumes(&self.dense_volumes, &self.nvdb_volumes);
        self.volume_voxels = vox.to_vec();
        self.volumes_dirty = true;
        if !self.lock_accum {
            self.accum_index = 0;
        }
    }

    /// Luna M5 Slice C: NanoVDB FloatGrid volumes. `bytes` = the unmodified NanoVDB stream (one or more grids
    /// concatenated, each starting 32-byte aligned); each volume's `dims_offset[3]` = its grid's byte offset in it,
    /// and is tagged NanoVDB by `dims_offset[0..3] = 0` (forced here). bbox / density / majorant / colour fields mean
    /// what they mean for a dense grid. A volume whose offset is unaligned or past the stream is dropped (logged).
    /// Dense grids (set_volumes) stay first in `volumes`; the shaders loop over all of them (no count cap: VRAM is).
    pub fn set_nanovdb_volumes(&mut self, vols: &[GpuVolume], bytes: &[u8]) {
        self.nvdb_volumes = sanitize_nanovdb_volumes(vols, bytes.len());
        self.nvdb_bytes = bytes.to_vec();
        let pad = (4 - self.nvdb_bytes.len() % 4) % 4;
        self.nvdb_bytes.extend(std::iter::repeat(0u8).take(pad));
        self.volumes = combined_volumes(&self.dense_volumes, &self.nvdb_volumes);
        self.volumes_dirty = true;
        if !self.lock_accum {
            self.accum_index = 0;
        }
    }

    pub fn set_camera_optics(
        &mut self,
        aperture_radius: f32,
        focus_distance: f32,
        blades: i32,
        rotation_rad: f32,
        ratio: f32,
        filter_width: f32,
        pano_type: i32,
        fisheye_fov_rad: f32,
        fisheye_lens_mm: f32,
        ev_gain: f32,
        clamp_indirect: f32,
        clamp_direct: f32,
        lock_accum: bool,
    ) {
        self.aperture_radius = aperture_radius.max(0.0);
        self.focus_distance = focus_distance.max(0.01);
        self.aperture_blades = blades.max(0);
        self.aperture_rotation = rotation_rad;
        self.aperture_ratio = ratio.clamp(0.1, 10.0);
        self.filter_width = filter_width.clamp(0.0, 4.0);
        self.pano_type = pano_type;
        self.fisheye_fov = fisheye_fov_rad.max(0.05);
        self.fisheye_lens = fisheye_lens_mm.max(1.0);
        self.ev_gain = if ev_gain > 0.0 { ev_gain } else { 1.0 };
        // Wave 20: the cinema post's bloom levels are exposed-linear (cinema_post.rs set_exposure_gain)
        if let Some(cp) = self.cinema_post.as_mut() {
            cp.set_exposure_gain(self.ev_gain);
        }
        self.clamp_indirect = clamp_indirect.max(0.0);
        self.clamp_direct = clamp_direct.max(0.0);
        self.lock_accum = lock_accum;
    }

    /// LUNA-NEXT rank 14: whether this device builds opacity micromaps (lib.rs then keeps each texture's coverage).
    pub fn omm_enabled(&self) -> bool {
        self.ctx.omm.is_some()
    }

    /// The alpha coverage of the texture at bindless `idx` (lib.rs, right after adding it); TEX_NONE is skipped.
    pub fn set_texture_coverage(&mut self, idx: u32, cov: Arc<crate::omm::Coverage>) {
        if idx != TEX_NONE && (idx as usize) < self.textures.len() && self.omm_enabled() {
            self.coverage_serial += 1;
            self.texture_coverage.insert(idx, (self.coverage_serial, cov));
        }
    }

    /// The TLAS instance flags of a range: opaque ones are forced opaque; a cut-out BLAS with a micromap keeps its
    /// own (non-opaque geometry, the micromap's states); every other non-opaque one is forced non-opaque.
    fn instance_flags(&self, opaque: bool, blas: vk::DeviceAddress) -> vk::GeometryInstanceFlagsKHR {
        if opaque {
            vk::GeometryInstanceFlagsKHR::FORCE_OPAQUE
        } else if self.omm_blases.contains(&blas) {
            vk::GeometryInstanceFlagsKHR::empty()
        } else {
            vk::GeometryInstanceFlagsKHR::FORCE_NO_OPAQUE
        }
    }

    /// How opacity micromaps are baked now (ROSTRUM_RT_OMM; Some(true) = per triangle only), None: not at all.
    fn omm_mode(&self) -> Option<bool> {
        if !self.omm_enabled() {
            return None;
        }
        crate::omm::omm_mode_from_env(std::env::var("ROSTRUM_RT_OMM").ok().as_deref())
    }

    /// Meshes that took sculpt / deform vertex updates get an updatable BLAS of their own (no compaction), so their
    /// next edits refit in place; a curves mesh's BLAS of segments is never refit.
    fn blas_is_dynamic(&self, r: &MeshRange) -> bool {
        r.curve.is_none() && (self.dynamic_meshes.contains(&r.mesh_id) || self.deforms(r.mesh_id))
    }

    /// What the opacity micromap of a range (LUNA-NEXT rank 14) is baked from, None to build it without: only a
    /// static, non-opaque triangle mesh whose material is a pure alpha cut-out (threshold > 0, an alpha texture with
    /// known coverage, no transmission: common.slang shadow / closest-hit loops treat exactly those as binary).
    fn omm_want(&self, r: &MeshRange, mode: Option<bool>) -> Option<OmmKey> {
        let per_triangle_only = mode?;
        let none = self.has_placeholder_mesh || r.opaque || r.curve.is_some() || r.hair || r.tri_cnt == 0;
        if none || self.blas_is_dynamic(r) {
            return None;
        }
        let mat = self.materials.get(r.mat_id as usize)?;
        let material = omm_material_key(mat);
        if mat.sheen_params[2] <= 0.0 || mat.tex_ids1[1] == TEX_NONE || material[4] == 0 {
            return None;
        }
        let coverage = self.texture_coverage.get(&mat.tex_ids1[1])?.0;
        Some(OmmKey { material, coverage, per_triangle_only })
    }

    /// The bake of a range omm_want named; None when it settles no triangle (then the BLAS is built without).
    fn omm_bake(&self, r: &MeshRange, per_triangle_only: bool) -> Option<crate::omm::Bake> {
        let mat = self.materials.get(r.mat_id as usize)?;
        let (_, cov) = self.texture_coverage.get(&mat.tex_ids1[1])?;
        let m = self.meshes.get(&r.mesh_id)?;
        if m.vertices.len() != r.v_cnt as usize || m.indices.len() != r.tri_cnt as usize * 3 {
            return None;
        }
        let (vertices, indices) = self
            .triangles_now(r.mesh_id)
            .map_err(|e| eprintln!("[rostrum-rt] opacity micromap for mesh {}: {e}; built without", r.mesh_id))
            .ok()?;
        let uvs: Vec<[f32; 2]> = vertices.iter().map(|v| v.uv0).collect();
        let cut = crate::omm::Cutout {
            alpha_factor: mat.base_color_alpha[3],
            threshold: mat.sheen_params[2],
            grey: mat.tex_ids1[2] & 2 != 0,
        };
        let bake = crate::omm::bake(&uvs, &indices, cov, cut, per_triangle_only);
        (bake.known > 0).then_some(bake)
    }

    /// A material edit that changed what a cut-out's micromap was baked from has that BLAS built again.
    fn note_cutouts(&mut self) {
        if self.accel_pending || self.blas_keys.len() != self.scene_ranges.len() {
            return;
        }
        let mode = self.omm_mode();
        if self.scene_ranges.iter().zip(&self.blas_keys).any(|(r, k)| self.omm_want(r, mode) != k.1) {
            self.accel_pending = true;
        }
    }

    pub fn add_texture_rgba8(&mut self, w: u32, h: u32, rgba: &[u8], srgb: bool) -> Result<u32, String> {
        let perf_on = std::env::var("ROSTRUM_PERF").ok().is_some_and(|v| !matches!(v.trim(), "" | "0" | "false" | "no" | "off"));
        let t0 = if perf_on { Some(std::time::Instant::now()) } else { None };
        let kind = crate::textures::TexKind { srgb, normal_map: false };
        let out = self.add_texture_streamed_first(
            w,
            h,
            |ctx| crate::textures::streamed_texture(ctx, w, h, crate::textures::StreamSource::Rgba8(rgba), kind, None),
            |ctx| GpuTexture::from_rgba8(ctx, w, h, rgba, srgb),
        );
        if let Some(t0) = t0 {
            eprintln!("perf-info 3d rt.texture {:.1} ms w={w} h={h} bytes={} srgb={srgb}", t0.elapsed().as_secs_f64() * 1000.0, rgba.len());
        }
        out
    }

    /// Every texture the host adds (lib.rs rt_add_texture_*, add_texture_rgba8): a big one (streams_texture) through
    /// the sparse pool when this device has it (its mip tail pinned, finer levels streamed as the frames ask), else,
    /// or when that fails, the ordinary whole texture. `streamed` and `whole` build either from the same picture.
    pub fn add_texture_streamed_first(
        &mut self,
        w: u32,
        h: u32,
        streamed: impl FnOnce(&VkContext) -> Result<crate::textures::StreamedTexture, String>,
        whole: impl FnOnce(&VkContext) -> Result<GpuTexture, String>,
    ) -> Result<u32, String> {
        if self.texture_table_full() {
            return Err("Bindless texture limit reached".into());
        }
        if streams_texture(w, h, self.ctx.max_image_side) && self.sparse_pool_ready() {
            match streamed(&self.ctx) {
                Ok(st) => {
                    if let Some(idx) = self.try_add_streamed_texture(st) {
                        return Ok(idx);
                    }
                }
                Err(e) => eprintln!("[rostrum-rt] streamed texture {w}x{h}: {e}; kept whole"),
            }
        }
        let tex = whole(&self.ctx)?;
        Ok(self.place_texture(tex))
    }

    /// No bindless slot left: the table is at the device's `VkContext::max_bindless_textures` and none was released.
    pub fn texture_table_full(&self) -> bool {
        self.textures.len() >= self.ctx.max_bindless_textures as usize && self.tex_slots.is_empty()
    }

    /// Puts `tex` in the bindless table: the lowest released slot (its stand-in destroyed), else a new slot at the
    /// end. Returns its index. The caller checked texture_table_full.
    pub fn place_texture(&mut self, tex: GpuTexture) -> u32 {
        self.descriptors_dirty = true;
        if let Some(idx) = self.tex_slots.take() {
            // the stand-in may still be bound in a frame in flight
            let _ = self.ctx.wait_in_flight();
            let old = std::mem::replace(&mut self.textures[idx as usize], tex);
            old.destroy(&self.ctx);
            return idx;
        }
        let idx = self.textures.len() as u32;
        self.textures.push(tex);
        idx
    }

    /// Frees the GPU textures at `ids` (bindless indices no material, light or decal references any more: the host
    /// decides, hydra renderPass.cpp _ReleaseUnusedTextures) and their CPU copies (streamed levels, light importance
    /// tables). Each slot keeps a 1 x 1 stand-in until the next added texture takes it (TexSlots), so other indices
    /// never move. Unknown, already free or repeated ids are skipped. Returns how many were freed.
    pub fn release_textures(&mut self, ids: &[u32]) -> u32 {
        let n = self.textures.len();
        let mut todo: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&i| (i as usize) < n && !self.tex_slots.is_free(i))
            .collect();
        todo.sort_unstable();
        todo.dedup();
        if todo.is_empty() {
            return 0;
        }
        // nothing in flight may still sample what goes
        let _ = self.ctx.wait_in_flight();
        let mut freed = 0u32;
        for idx in todo {
            let stand_in = match GpuTexture::from_rgba8(&self.ctx, 1, 1, &[0, 0, 0, 0], false) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("[rostrum-rt] release texture {idx}: no stand-in ({e}); kept");
                    continue;
                }
            };
            let old = std::mem::replace(&mut self.textures[idx as usize], stand_in);
            old.destroy(&self.ctx);
            if let Some(src) = self.sparse_tex.remove(&idx) {
                if let Some(pool) = self.sparse_pool.as_mut() {
                    let _ = pool.unregister(&self.ctx, src.id);
                }
                self.sparse_residency_dirty = true;
            }
            if self.light_tex_lum.remove(&idx).is_some() {
                self.lights_dirty = true;
            }
            self.texture_coverage.remove(&idx);
            self.tex_slots.release(idx, n);
            freed += 1;
        }
        if freed > 0 {
            self.descriptors_dirty = true;
            if !self.vp_quiet {
                eprintln!(
                    "[rostrum-rt] textures: {freed} released, {} live of {} slots",
                    self.tex_slots.live(n),
                    n
                );
            }
        }
        freed
    }

    /// The sparse pool, made on first ask when `SparseFeatures::enabled` gives the Vulkan sparse backend: whether
    /// this device streams textures.
    fn sparse_pool_ready(&mut self) -> bool {
        if !self.sparse_pool_tried {
            self.sparse_pool_tried = true;
            let feats = crate::textures::SparseFeatures::enabled(&self.ctx);
            if feats.vulkan_sparse() {
                let bytes = crate::vram_budget::texture_pool_target(self.ctx.total_vram_bytes);
                match crate::textures::SparseTexturePool::new(bytes, feats) {
                    Ok(p) => {
                        eprintln!("[rostrum-rt] sparse texture streaming on: {} MB pool", bytes >> 20);
                        self.sparse_pool = Some(p);
                    }
                    Err(e) => eprintln!("[rostrum-rt] sparse texture pool unavailable ({e}); textures stay whole"),
                }
            }
        }
        self.sparse_pool.is_some()
    }

    /// Luna M5 Slice B: adds a big texture through the sparse pool: pins and uploads its mip tail, keeps every level
    /// for streaming, and places a <= SPARSE_PREVIEW_SIDE ordinary copy (its own smaller levels) for the raster
    /// viewport. None = the caller adds an ordinary texture (no pool, pool full, any error).
    fn try_add_streamed_texture(&mut self, st: crate::textures::StreamedTexture) -> Option<u32> {
        use crate::sparse_tex::TextureDesc;
        let (w, h) = (st.width, st.height);
        let preview = match st.preview(&self.ctx, SPARSE_PREVIEW_SIDE) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("[rostrum-rt] streamed texture {w}x{h} preview: {e}; kept whole");
                return None;
            }
        };
        // registering may evict other textures' streamed levels: nothing in flight may still sample them
        let _ = self.ctx.wait_in_flight();
        let Some(pool) = self.sparse_pool.as_mut() else {
            preview.destroy(&self.ctx);
            return None;
        };
        // tile by tile (LUNA-NEXT rank 4) unless ROSTRUM_RT_SPARSE_TILES=0 (whole levels, as before)
        let desc = TextureDesc { width: w, height: h, format: st.format };
        let registered = if crate::textures::sparse_tiles_allowed() {
            pool.register_tiled(&self.ctx, desc, st.srgb)
        } else {
            pool.register(&self.ctx, desc, st.srgb)
        };
        let reg = match registered {
            Ok(r) => r,
            Err(e) => {
                eprintln!("[rostrum-rt] streamed texture {w}x{h}: {e}; kept whole");
                preview.destroy(&self.ctx);
                return None;
            }
        };
        let tail = pool.manager.layout(reg.id).map(|l| (l.first_tail, l.mip_levels)).map_err(|e| e.to_string());
        let keep_from = tail.as_ref().map_or(0, |&(first_tail, _)| first_tail as usize);
        let up = tail.and_then(|(first_tail, mip_levels)| {
            (first_tail..mip_levels).try_for_each(|l| match st.levels.get(l as usize) {
                Some(b) => pool.upload_level(&self.ctx, reg.id, l, b),
                None => Err(format!("level {l} missing")),
            })
        });
        if let Err(e) = up {
            eprintln!("[rostrum-rt] streamed texture {w}x{h} tail: {e}; kept whole");
            let _ = pool.unregister(&self.ctx, reg.id);
            preview.destroy(&self.ctx);
            return None;
        }
        let idx = self.place_texture(preview);
        // the streamed levels (above the pinned tail) past the RAM budget wait on disk, read back when asked for
        let levels = self.level_store.put(st.levels, keep_from);
        self.sparse_tex.insert(idx, SparseTexSrc { id: reg.id, levels });
        self.sparse_residency_dirty = true;
        Some(idx)
    }

    /// Luna M5 Slice B: per frame (rebuild_scene_if_dirty). Sizes gTexFeedback / gTexResidency to the bindless
    /// slots and the tiled textures' request cells (`sparse_cell_layout`), reads the feedback the GPU wrote since the
    /// last tick, streams in (and evicts) levels and tiles through the pool when a texture or a cell of one asks for
    /// a finer level than it has, rewrites the residency table and clears the feedback. A changed residency restarts
    /// progressive accumulation (the picture gets sharper).
    fn sparse_tex_sync(&mut self) -> Result<(), String> {
        use crate::sparse_tex::FEEDBACK_NONE;
        let n = if self.sparse_tex.is_empty() { 0 } else { self.textures.len() as u32 };
        if n == 0 {
            if self.tex_feedback_buf.is_some() || self.tex_residency_buf.is_some() {
                let _ = self.ctx.wait_in_flight();
                if let Some(b) = self.tex_feedback_buf.take() {
                    b.destroy(&self.ctx);
                }
                if let Some(b) = self.tex_residency_buf.take() {
                    b.destroy(&self.ctx);
                }
                self.descriptors_dirty = true;
            }
            self.sparse_tex_slots = 0;
            self.sparse_cells.clear();
            return Ok(());
        }
        let cells = match self.sparse_pool.as_ref() {
            Some(pool) => {
                let mut tiled: Vec<(u32, crate::sparse_tex::TextureId, (u32, u32))> = self
                    .sparse_tex
                    .iter()
                    .filter_map(|(&t, src)| Some((t, src.id, pool.manager.tile_grid(src.id).ok()??)))
                    .collect();
                tiled.sort_by_key(|c| c.0);
                sparse_cell_layout(&tiled)
            }
            None => vec![],
        };
        let words = n + cells.last().map_or(0, |&(_, _, g, at)| at + 1 + g.0 * g.1);
        if n != self.sparse_tex_slots
            || cells != self.sparse_cells
            || self.tex_feedback_buf.is_none()
            || self.tex_residency_buf.is_none()
        {
            let _ = self.ctx.wait_in_flight();
            if let Some(b) = self.tex_feedback_buf.take() {
                b.destroy(&self.ctx);
            }
            if let Some(b) = self.tex_residency_buf.take() {
                b.destroy(&self.ctx);
            }
            let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let fb = GpuBuffer::new(&self.ctx, words as u64 * 4, vk::BufferUsageFlags::STORAGE_BUFFER, host, false)?;
            fb.write_mapped(bytemuck::cast_slice(&vec![FEEDBACK_NONE; words as usize]));
            let rb = GpuBuffer::new(&self.ctx, (words as u64 + 1) * 4, vk::BufferUsageFlags::STORAGE_BUFFER, host, false)?;
            self.tex_feedback_buf = Some(fb);
            self.tex_residency_buf = Some(rb);
            self.sparse_tex_slots = n;
            self.sparse_cells = cells;
            self.sparse_residency_dirty = true;
            self.descriptors_dirty = true;
        }
        // read the feedback (GPU writes are visible: host-coherent, and every render waits for its queue)
        let feedback: Vec<u32> = {
            let fb = self.tex_feedback_buf.as_ref().unwrap();
            unsafe { std::slice::from_raw_parts(fb.mapped as *const u32, words as usize) }.to_vec()
        };
        if let Some(pool) = self.sparse_pool.as_mut() {
            let mut per_slot = vec![FEEDBACK_NONE; pool.manager.slot_count() as usize];
            let mut wants_finer = false;
            for (&t, src) in &self.sparse_tex {
                let v = feedback.get(t as usize).copied().unwrap_or(FEEDBACK_NONE);
                if v == FEEDBACK_NONE || pool.manager.tile_grid(src.id).ok().flatten().is_some() {
                    continue;
                }
                if let Some(slot) = per_slot.get_mut(src.id.slot as usize) {
                    *slot = v;
                }
                if pool.manager.finest_resident_mip(src.id).map_or(false, |r| v < r as u32) {
                    wants_finer = true;
                }
            }
            // the tiled textures' cells (only a cell asking finer than it may sample is news)
            let mut asked: Vec<(crate::sparse_tex::TextureId, Vec<u32>)> = vec![];
            for &(_, id, g, at) in &self.sparse_cells {
                let from = (n + at + 1) as usize;
                let Some(v) = feedback.get(from..from + (g.0 * g.1) as usize) else { continue };
                if v.iter().all(|&x| x == FEEDBACK_NONE) {
                    continue;
                }
                let res = pool.manager.cell_residency(id).map_err(|e| e.to_string())?;
                if v.iter().zip(&res).any(|(&a, &r)| a != FEEDBACK_NONE && a < r) {
                    wants_finer = true;
                }
                asked.push((id, v.to_vec()));
            }
            if wants_finer {
                // evictions unbind pages an in-flight frame may still sample
                let _ = self.ctx.wait_in_flight();
                let upd = pool.update_tiled(&self.ctx, &per_slot, &asked)?;
                for b in &upd.binds {
                    if let Some(src) = self.sparse_tex.values().find(|s| s.id == b.texture) {
                        if (b.level as usize) < src.levels.len() {
                            let (l, slot) = (b.level, b.texture.slot);
                            let bytes = src
                                .levels
                                .level(l as usize)
                                .ok_or_else(|| format!("streamed level {l} of slot {slot}: its bytes can't be read"))?;
                            pool.upload_level(&self.ctx, b.texture, b.level, &bytes)?;
                        }
                    }
                }
                // a spilled level reads only the block rows each tile spans (level_store::StoredLevels::packed_rect)
                let tiles: Vec<(crate::sparse_tex::TextureId, u8, u32, &crate::level_store::StoredLevels)> = upd
                    .tile_binds
                    .iter()
                    .filter_map(|b| {
                        let src = self.sparse_tex.values().find(|s| s.id == b.texture)?;
                        ((b.level as usize) < src.levels.len()).then_some((b.texture, b.level, b.tile, &src.levels))
                    })
                    .collect();
                let ids: Vec<(crate::sparse_tex::TextureId, u8, u32)> = tiles.iter().map(|t| (t.0, t.1, t.2)).collect();
                pool.upload_tiles_with(&self.ctx, &ids, |i, format, lw, lh, rect| {
                    tiles[i].3.packed_rect(format, tiles[i].1 as usize, lw, lh, rect)
                })?;
                let changed = upd.binds.len() + upd.evictions.len() + upd.tile_binds.len() + upd.tile_evictions.len();
                if changed > 0 {
                    self.sparse_residency_dirty = true;
                    if !self.lock_accum {
                        self.accum_index = 0;
                    }
                    if !self.vp_quiet {
                        eprintln!(
                            "[rostrum-rt] texture streaming: {} levels and {} tiles in ({} MB), {} levels and {} tiles out, {} deferred",
                            upd.binds.len(),
                            upd.tile_binds.len(),
                            upd.uploaded_bytes >> 20,
                            upd.evictions.len(),
                            upd.tile_evictions.len(),
                            upd.deferred.len()
                        );
                    }
                }
            }
        }
        if self.sparse_residency_dirty {
            let mut table = vec![0u32; words as usize + 1];
            table[0] = n;
            if let Some(pool) = self.sparse_pool.as_ref() {
                for (&t, src) in &self.sparse_tex {
                    if let (Some(e), Ok(r)) = (table.get_mut(1 + t as usize), pool.manager.finest_resident_mip(src.id)) {
                        *e = r as u32;
                    }
                }
                for &(t, id, g, at) in &self.sparse_cells {
                    let res = pool.manager.cell_residency(id).map_err(|e| e.to_string())?;
                    write_cell_residency(&mut table, n, t, g, at, &res);
                }
            }
            self.tex_residency_buf.as_ref().unwrap().write_mapped(bytemuck::cast_slice(&table));
            self.sparse_residency_dirty = false;
        }
        self.tex_feedback_buf.as_ref().unwrap().write_mapped(bytemuck::cast_slice(&vec![FEEDBACK_NONE; words as usize]));
        Ok(())
    }

    pub fn clear_textures(&mut self) {
        let _ = self.ctx.wait_in_flight();
        for t in self.textures.drain(..) {
            t.destroy(&self.ctx);
        }
        if let Some(pool) = self.sparse_pool.as_mut() {
            for (_, src) in self.sparse_tex.drain() {
                let _ = pool.unregister(&self.ctx, src.id);
            }
        }
        self.sparse_tex.clear();
        self.light_tex_lum.clear();
        self.texture_coverage.clear();
        self.tex_slots.clear();
        self.descriptors_dirty = true;
    }

    /// The dome: `rgba32f` = a new W x H equirect image (its importance table is built here), None with `w` ==
    /// u32::MAX = keep the image and change only colour / intensity / rotation / visibility, None otherwise = no image.
    pub fn set_dome_hdri(
        &mut self,
        w: u32,
        h: u32,
        rgba32f: Option<&[f32]>,
        color: [f32; 3],
        intensity: f32,
        rot_rad: f32,
        visible: bool,
    ) -> Result<(), String> {
        match rgba32f {
            Some(pixels) => {
                // built before anything is freed, so a refused size leaves the old dome in place
                let table = dome_alias::build_dome_alias(w, h, pixels)?;
                let image = (bytemuck::cast_slice::<f32, u8>(pixels), bytemuck::cast_slice::<u32, u8>(&table));
                self.set_dome_hdri_with_table(w, h, Some(image), color, intensity, rot_rad, visible)
            }
            None => self.set_dome_hdri_with_table(w, h, None, color, intensity, rot_rad, visible),
        }
    }

    /// [`Self::set_dome_hdri`] with the image's importance table already built: `image` = (the RGBA32F pixels, the
    /// dome_alias::build_dome_alias table of those pixels), both as little-endian bytes (as the disk cache keeps
    /// them). XPU devices share one build, a warm cache skips it.
    pub fn set_dome_hdri_with_table(
        &mut self,
        w: u32,
        h: u32,
        image: Option<(&[u8], &[u8])>,
        color: [f32; 3],
        intensity: f32,
        rot_rad: f32,
        visible: bool,
    ) -> Result<(), String> {
        let dome_changed = image.is_some()
            || self.dome_color != color
            || (self.dome_intensity - intensity).abs() > 1e-6
            || (self.dome_rot_rad - rot_rad).abs() > 1e-6;
        if dome_changed {
            self.hash_cache_dirty = true;
        }
        // the same sky again (sent with every light edit) leaves the picture as it is
        let same = image.is_none()
            && !(w != u32::MAX && self.dome_tex.is_some())
            && self.dome_color == color
            && self.dome_intensity == intensity
            && self.dome_rot_rad == rot_rad
            && self.dome_visible == visible;
        self.dome_color = color;
        self.dome_intensity = intensity;
        self.dome_rot_rad = rot_rad;
        self.dome_visible = visible;
        if let Some((pixels, table)) = image {
            let need = (w as usize) * (h as usize) * 16;
            let table_bytes = dome_alias::table_len(w, h) * 4;
            if w == 0 || h == 0 || pixels.len() < need || table.len() != table_bytes {
                return Err(format!(
                    "dome HDRI {w}x{h}: {} pixel bytes and {} table bytes, need {need} and {table_bytes}",
                    pixels.len(),
                    table.len()
                ));
            }
            let _ = self.ctx.wait_in_flight();
            self.put_dome_by()?;
            let tex = match GpuTexture::from_rgba32f_bytes(&self.ctx, w, h, &pixels[..need]) {
                Ok(t) => t,
                Err(_) if !self.dome_kept.is_empty() => {
                    self.free_kept_domes(); // their room may be what it lacks
                    GpuTexture::from_rgba32f_bytes(&self.ctx, w, h, &pixels[..need])?
                }
                Err(e) => return Err(e),
            };
            let new_cdf = GpuBuffer::new_device_from_bytes(
                &self.ctx,
                table,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                false,
            )?;
            let old_cdf = std::mem::replace(&mut self.dome_cdf_buf, new_cdf);
            old_cdf.destroy(&self.ctx);
            self.dome_tex = Some(tex);
            self.dome_w = w;
            self.dome_h = h;
            self.dome_serial += 1;
            self.descriptors_dirty = true;
        } else if w != u32::MAX && self.dome_tex.is_some() {
            let _ = self.ctx.wait_in_flight();
            self.put_dome_by()?;
        }
        if !same && !self.lock_accum {
            self.accum_index = 0;
        }
        Ok(())
    }

    /// The dome picture out of use (the GPU done with it): kept when it has a name, else freed. No picture then.
    fn put_dome_by(&mut self) -> Result<(), String> {
        if self.dome_tex.is_none() {
            return Ok(());
        }
        let empty = GpuBuffer::new_device_from_bytes(
            &self.ctx,
            bytemuck::cast_slice(&[0u32; 4]),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        let Some(tex) = self.dome_tex.take() else { return Ok(()) };
        let old = KeptDome {
            key: std::mem::take(&mut self.dome_key),
            tex,
            cdf: std::mem::replace(&mut self.dome_cdf_buf, empty),
            w: std::mem::take(&mut self.dome_w),
            h: std::mem::take(&mut self.dome_h),
        };
        self.dome_serial += 1;
        self.descriptors_dirty = true;
        self.dome_kept.push(old);
        if self.dome_kept.last().is_some_and(|d| d.key == 0) {
            if let Some(d) = self.dome_kept.pop() {
                d.destroy(&self.ctx);
            }
        }
        while kept_domes_too_many(&self.dome_kept.iter().map(KeptDome::bytes).collect::<Vec<_>>()) {
            self.dome_kept.remove(0).destroy(&self.ctx);
        }
        Ok(())
    }

    fn free_kept_domes(&mut self) {
        for d in self.dome_kept.drain(..) {
            d.destroy(&self.ctx);
        }
    }

    /// Names the dome picture in use, so it is kept when another takes its place (0 = not kept).
    pub fn keep_dome(&mut self, key: u64) {
        if self.dome_tex.is_some() {
            self.dome_key = key;
        }
    }

    /// Whether the picture named `key` is in use or kept.
    pub fn has_dome(&self, key: u64) -> bool {
        key != 0 && ((self.dome_tex.is_some() && self.dome_key == key) || self.dome_kept.iter().any(|d| d.key == key))
    }

    /// The picture named `key` as the dome again, with no read and no upload. False: not here, nothing changed.
    pub fn set_dome_kept(&mut self, key: u64, color: [f32; 3], intensity: f32, rot_rad: f32, visible: bool) -> Result<bool, String> {
        if !self.has_dome(key) {
            return Ok(false);
        }
        if self.dome_tex.is_none() || self.dome_key != key {
            let Some(at) = self.dome_kept.iter().position(|d| d.key == key) else { return Ok(false) };
            let _ = self.ctx.wait_in_flight();
            let next = self.dome_kept.remove(at);
            if let Err(e) = self.put_dome_by() {
                self.dome_kept.push(next);
                return Err(e);
            }
            std::mem::replace(&mut self.dome_cdf_buf, next.cdf).destroy(&self.ctx);
            self.dome_tex = Some(next.tex);
            self.dome_w = next.w;
            self.dome_h = next.h;
            self.dome_key = key;
            self.dome_serial += 1;
            self.descriptors_dirty = true;
            self.hash_cache_dirty = true;
            if !self.lock_accum {
                self.accum_index = 0;
            }
        }
        self.set_dome_hdri_with_table(u32::MAX, 0, None, color, intensity, rot_rad, visible)?;
        Ok(true)
    }

    /// The host gave out a shared picture (its `sem_ready` signalled) that no view took: nobody will wait on that
    /// signal, and signalling a binary semaphore that is still signalled is invalid. Luna's own queue waits on it
    /// here, so the next picture's signal is valid again. No-op without interop semaphores.
    pub fn drop_shared_picture(&mut self) -> Result<(), String> {
        if !self.sem_ready_out {
            return Ok(());
        }
        if let Some((sem_ready, _)) = self.sem_ready {
            self.ctx.submit_async(Some(sem_ready), None, |_| {})?;
            self.sem_ready_out = false;
            self.ctx.wait_async()?;
        }
        Ok(())
    }

    /// The semaphore a shared frame signals (None without interop), after a signal still out was waited on
    /// (`drop_shared_picture`): at most one `sem_ready` signal is ever pending. The caller sets `sem_ready_out`
    /// once its signalling submit went through.
    fn ready_sem_for_signal(&mut self) -> Result<Option<vk::Semaphore>, String> {
        self.drop_shared_picture()?;
        Ok(self.sem_ready.map(|(s, _)| s))
    }

    /// The view takes the shared picture out (rt_notify_gl_done): true when a `sem_ready` signal is out. The view then
    /// submits its copy, which waits on `sem_ready` and signals `sem_taken`, and says so (`shared_picture_copied`).
    /// False: nothing out, or this card stopped answering, and the view must not copy (its wait would never end).
    ///
    /// The frame may still be drawing: the copy waits for it on the card. Not so a picture unlike the ones before it, or
    /// after a slow one (`TAKE_WAITS_MS`): if the card is lost over a frame, it is over one of those, and the window's own
    /// queue must not be left waiting for a signal that never comes. Those are waited for here, as every one was.
    pub fn take_shared_picture(&mut self) -> bool {
        if !self.sem_ready_out || self.ctx.is_lost() {
            return false;
        }
        let size = self.targets.as_ref().map_or((0, 0), |t| (t.width, t.height));
        let like = (self.view_mode, size, self.raster_draws.len());
        if !self.took_like.contains(&Some(like)) || self.ctx.last_async_wait_ms() >= TAKE_WAITS_MS {
            if let Err(e) = self.ctx.wait_async() {
                eprintln!("[rostrum-rt] shared picture not given to the view: {e}");
                return false;
            }
            // (a gesture's small picture and the whole one after it take turns: both are known)
            self.took_like = [Some(like), self.took_like[0]];
        }
        self.sem_ready_out = false;
        self.view_copies = true;
        true
    }

    /// The view's copy of the picture it took is submitted (not done): Luna's next submission waits for it on the card.
    /// False when no picture was taken. A copy that never went out leaves `sem_ready` signalled and `sem_taken` not: the
    /// host then asks for no shared picture again (renderPass.cpp _rhiTaken).
    pub fn shared_picture_copied(&mut self) -> bool {
        if !std::mem::take(&mut self.view_copies) {
            return false;
        }
        if let Some((taken, _)) = self.sem_taken {
            self.ctx.after_the_view(taken);
        }
        true
    }

    pub fn set_aov_mask(&mut self, mask: u32) {
        self.aov_host_mask = mask;
        self.apply_aov_mask();
    }

    /// The AOVs rendered: the host's, plus sample 0's object / material / hit distance (AOV 8) while the Line Style
    /// draws: Luna finals outline from them (apply_line_style_flat). Off: exactly the host's.
    fn apply_aov_mask(&mut self) {
        let line = if self.line_style.draws() { 1u32 << crate::xpu::AOV_PRIM_DEPTH_SC } else { 0 };
        let mask = self.aov_host_mask | line;
        if self.aov_mask == mask {
            return;
        }
        self.aov_mask = mask;
        let mut slot = 0u32;
        for i in 0..22u32 {
            if (mask & (1u32 << i)) != 0 {
                self.aov_slots[i as usize] = slot;
                slot += 1;
            } else {
                self.aov_slots[i as usize] = u32::MAX;
            }
        }
        self.aov_slot_count = slot;
        self.accum_index = 0;
    }

    pub fn set_dome_light_group(&mut self, lg_one_based: u32) {
        let clamped = if lg_one_based <= 8 { lg_one_based } else { 0 };
        if self.dome_light_group != clamped {
            self.dome_light_group = clamped;
            if !self.lock_accum {
                self.accum_index = 0;
            }
        }
    }

    /// `rostrum:rt:pixel_filter`: one of PIXEL_FILTER_* (an unknown value is Blackman-Harris). The width stays
    /// set_camera_optics' filter_width (pixels).
    pub fn set_pixel_filter(&mut self, filter: u32) {
        let f = if filter <= PIXEL_FILTER_MITCHELL { filter } else { PIXEL_FILTER_BLACKMAN_HARRIS };
        if self.pixel_filter != f {
            self.pixel_filter = f;
            if !self.lock_accum {
                self.accum_index = 0;
            }
        }
    }

    /// `rostrum:rt:deep_samples`: final wavefront renders keep up to 8 deep samples per pixel (front to back, one
    /// per surface depth the pixel's samples first hit; see read_deep_samples). Off frees the buffer.
    pub fn set_deep_samples(&mut self, enable: bool) {
        if self.deep_samples == enable {
            return;
        }
        self.deep_samples = enable;
        if !enable {
            self.free_deep_buf();
        }
    }

    fn free_deep_buf(&mut self) {
        if let Some(b) = self.deep_buf.take() {
            let _ = self.ctx.wait_in_flight();
            b.destroy(&self.ctx);
            self.deep_w = 0;
            self.deep_h = 0;
            self.maybe_refresh_descriptors();
        }
    }

    fn ensure_deep_buf(&mut self, w: u32, h: u32) -> Result<(), String> {
        if self.deep_buf.is_some() && self.deep_w == w && self.deep_h == h {
            return Ok(());
        }
        self.free_deep_buf();
        // the descriptor set is rewritten below: nothing may still be using it
        let _ = self.ctx.wait_in_flight();
        let bytes = (w as u64) * (h as u64) * DEEP_RECORD_BYTES;
        self.deep_buf = Some(GpuBuffer::new(
            &self.ctx,
            bytes,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?);
        self.deep_w = w;
        self.deep_h = h;
        self.update_descriptors()
    }

    /// The last final render's deep samples into `dst` (deep_w x deep_h records of DEEP_RECORD_BYTES, row 0 = the
    /// film's row 0, the same order as the colour readback). Returns (width, height); an error when deep samples
    /// are off, nothing rendered yet, or `dst` is too small.
    pub fn read_deep_samples(&self, dst: &mut [u8]) -> Result<(u32, u32), String> {
        if let Some((w, h, merged)) = self.xpu_deep_merged.as_ref() {
            if dst.len() < merged.len() {
                return Err(format!("deep samples need {} bytes, got {}", merged.len(), dst.len()));
            }
            dst[..merged.len()].copy_from_slice(merged);
            return Ok((*w, *h));
        }
        let src = self.deep_buf.as_ref().ok_or("deep samples are off (rostrum:rt:deep_samples)")?;
        let bytes = (self.deep_w as u64) * (self.deep_h as u64) * DEEP_RECORD_BYTES;
        if (dst.len() as u64) < bytes {
            return Err(format!("deep samples need {bytes} bytes, got {}", dst.len()));
        }
        let stg = GpuBuffer::new(
            &self.ctx,
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            false,
        )?;
        let res = self.ctx.submit_one_shot(|cmd| unsafe {
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            self.ctx.device.cmd_copy_buffer(cmd, src.buffer, stg.buffer, &[vk::BufferCopy::default().size(bytes)]);
        });
        if res.is_ok() {
            unsafe { std::ptr::copy_nonoverlapping(stg.mapped as *const u8, dst.as_mut_ptr(), bytes as usize) };
        }
        stg.destroy(&self.ctx);
        res.map(|_| (self.deep_w, self.deep_h))
    }

    /// `rostrum:rt:temporal_denoise`: final frames of a sequence blend with the previous frames' result after OIDN
    /// (needs the motion and prim/material/depth AOVs, which the Hydra pass adds while this is on). Turning it off
    /// frees its images; turning it on starts a new history.
    pub fn set_temporal_denoise(&mut self, enable: bool) {
        if self.temporal_denoise == enable {
            return;
        }
        self.temporal_denoise = enable;
        if let Some(td) = self.temporal.take() {
            td.destroy(&self.ctx);
        }
    }

    /// `rostrum:rt:path_guiding`: false keeps every render unguided (renders of < 32 spp never guide).
    pub fn set_path_guiding(&mut self, enable: bool) {
        self.path_guiding = enable;
    }

    /// Luna Rank 12 `rostrum:rt:spectral`: true runs final renders with four wavelengths per path (the interactive
    /// viewport stays RGB; spectral::spectral_wanted).
    pub fn set_spectral(&mut self, enable: bool) {
        self.spectral = enable;
    }

    /// The spectral table (spectral.rs spectral_table, fitted once per process) on the GPU at SPECTRAL_BIND.
    fn ensure_spectral_table(&mut self) -> Result<(), String> {
        if self.spectral_table_buf.is_some() {
            return Ok(());
        }
        let table = crate::spectral::spectral_table();
        // the descriptor set is rewritten below: nothing may still be using it
        let _ = self.ctx.wait_in_flight();
        self.spectral_table_buf = Some(GpuBuffer::new_device_from_bytes(
            &self.ctx,
            bytemuck::cast_slice(table),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?);
        self.update_descriptors()
    }

    /// `rostrum:rt:noise_threshold` / `rostrum:rt:min_samples` (Cycles' adaptive sampling): a pixel stops once its
    /// noise is under the threshold, after at least the min samples (0 = automatic). threshold <= 0 = every pixel
    /// takes every sample.
    pub fn set_adaptive_sampling(&mut self, noise_threshold: f32, min_samples: u32) {
        self.noise_threshold = if noise_threshold.is_finite() { noise_threshold.max(0.0) } else { 0.01 };
        self.adaptive_min_samples = min_samples;
    }

    /// `rostrum:rt:caustics` (Cycles' caustics_reflective / caustics_refractive): false turns MNEE and the caustic
    /// photon map off; smooth glass then lets light through as rough glass does (no focused spots, no black shadow).
    pub fn set_caustics(&mut self, enable: bool) {
        self.caustics = enable;
    }

    pub fn ensure_aov_buf(&mut self, width: u32, height: u32) -> Result<(), String> {
        let slots = self.aov_slot_count;
        if slots == 0 {
            if self.aov_buf.is_some() || self.aov_readback_buf.is_some() {
                self.ctx.wait_async()?;
                if let Some(b) = self.aov_buf.take() { b.destroy(&self.ctx); }
                if let Some(b) = self.aov_readback_buf.take() { b.destroy(&self.ctx); }
                self.aov_w = 0;
                self.aov_h = 0;
                self.descriptors_dirty = true;
            }
            return Ok(());
        }
        let need_bytes = (slots as u64) * (width as u64) * (height as u64) * 16;
        let need = self.aov_buf.as_ref().map_or(true, |b| b.size < need_bytes || self.aov_w != width || self.aov_h != height);
        if need {
            self.ctx.wait_async()?;
            if let Some(b) = self.aov_buf.take() { b.destroy(&self.ctx); }
            if let Some(b) = self.aov_readback_buf.take() { b.destroy(&self.ctx); }
            let dev_b = GpuBuffer::new(
                &self.ctx,
                need_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
            )?;
            let cached_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED;
            let fallback_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let rb_b = GpuBuffer::new(&self.ctx, need_bytes, vk::BufferUsageFlags::TRANSFER_DST, cached_flags, false)
                .or_else(|_| GpuBuffer::new(&self.ctx, need_bytes, vk::BufferUsageFlags::TRANSFER_DST, fallback_flags, false))?;
            self.aov_buf = Some(dev_b);
            self.aov_readback_buf = Some(rb_b);
            self.aov_w = width;
            self.aov_h = height;
            self.descriptors_dirty = true;
        }
        Ok(())
    }

    pub fn target_dims(&self) -> Option<(u32, u32)> {
        self.targets.as_ref().map(|t| (t.width, t.height))
    }

    /// The shot's Line Style (rt_set_line_style). The viewport draws it on the GPU (line_gpu.rs), finals on the
    /// read-back frame (apply_line_style_flat), both by line_style.rs's one method.
    pub fn set_line_style(&mut self, style: crate::line_style::LineStyle) {
        if self.line_style == style {
            return;
        }
        self.line_style = style;
        self.apply_aov_mask();
    }

    /// Whether a final frame reads back the normal guide for the Line Style's creases.
    fn line_needs_normals(&self) -> bool {
        self.line_style.draws() && self.line_style.creases
    }

    /// Luna finals and exports: the Line Style over a read-back RGBA frame (`width` x `height`, 4 floats a pixel),
    /// from sample 0's object, material and hit distance (AOV 8, which set_line_style adds to the frame's passes)
    /// and the normal guide (read back while creases are on). Off, or without that pass: untouched.
    pub fn apply_line_style_flat(&self, width: usize, height: usize, rgba_flat: &mut [f32], window_depth: &[f32]) {
        if !self.line_style.draws() || width == 0 || height == 0 {
            return;
        }
        let n = width * height;
        let slot = self.aov_slots[crate::xpu::AOV_PRIM_DEPTH_SC as usize];
        if rgba_flat.len() < n * 4 || slot == u32::MAX {
            return;
        }
        let off = slot as usize * n * 4;
        let Some(pds) = self.aov_cpu.get(off..off + n * 4) else {
            return;
        };
        // planar depth for the taper (the viewport's and Cycles' measure, the same at the frame edges as in the middle)
        let planar = crate::line_style::planar_depths(&self.line_inv_proj, width, height, window_depth);
        let mut depth = vec![f32::INFINITY; n];
        let mut object_ids = vec![0u32; n];
        let mut material_ids = vec![0u32; n];
        let object_of = self.object_of_shown();
        for i in 0..n {
            // ids as uint bits, 0xFFFFFFFF where sample 0 met no surface (scene_geometry.rs number_ids)
            let o = pds[i * 4].to_bits();
            if o == u32::MAX {
                continue;
            }
            object_ids[i] = object_of(o).map_or(0, |o| o + 1);
            let m = pds[i * 4 + 1].to_bits();
            material_ids[i] = if m == u32::MAX { 0 } else { m.wrapping_add(1) };
            // foreground where sample 0 met a surface (its hit distance), measured as planar depth
            let t = pds[i * 4 + 2];
            if t.is_finite() && t > 0.0 && t < 1e9 {
                depth[i] = if planar[i].is_finite() { planar[i] } else { t };
            }
        }
        let normals: Vec<[f32; 3]> = if self.aov_normal_cpu.len() >= n * 4 {
            self.aov_normal_cpu[..n * 4].chunks_exact(4).map(|c| [c[0], c[1], c[2]]).collect()
        } else {
            vec![[0.0; 3]; n]
        };
        let buf = crate::line_style::EdgeBuffers {
            width,
            height,
            depth: &depth,
            normals: &normals,
            object_ids: &object_ids,
            material_ids: &material_ids,
        };
        let mut rgba: Vec<[f32; 4]> = rgba_flat[..n * 4].chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        crate::line_style::apply_line_style(&mut rgba, &buf, &self.line_style);
        for (dst, px) in rgba_flat.chunks_exact_mut(4).zip(&rgba) {
            dst.copy_from_slice(px);
        }
    }

    /// The object id behind an id of the id passes (None: nothing there).
    fn object_of_shown(&self) -> impl Fn(u32) -> Option<u32> {
        let items: Vec<u32> = self.shown_items().map(|d| d.0).collect();
        move |id| match id {
            u32::MAX => None,
            id if id & SHOWN_OBJECT != 0 => Some(id & !SHOWN_OBJECT),
            n => items.get(n as usize).copied(),
        }
    }

    /// Whose each item number in the id passes is: (object id, place in its mesh).
    pub fn shown_items(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        shown_items(&self.scene_ranges, &self.item_meshes)
    }

    pub fn read_aov(&self, aov_id: u32, dst: &mut [f32], fpp: usize) -> Result<(), String> {
        let t = self.targets.as_ref().ok_or("No frame targets")?;
        let px = (t.width as usize) * (t.height as usize);
        if dst.len() < px * fpp {
            return Err("AOV dst buffer too small".into());
        }
        let src: &[f32] = match aov_id {
            100 => &self.aov_diff_cpu,
            101 => &self.aov_spec_cpu,
            102 => &self.aov_albedo_cpu,
            103 => &self.aov_normal_cpu,
            id if (id as usize) < self.aov_slots.len() => {
                let slot = self.aov_slots[id as usize];
                if slot == u32::MAX {
                    return Err(format!("AOV slot {id} not enabled"));
                }
                let start = (slot as usize) * px * 4;
                let end = start + px * 4;
                if end > self.aov_cpu.len() {
                    return Err(format!("AOV slot {id} data missing"));
                }
                &self.aov_cpu[start..end]
            }
            _ => return Err(format!("Unknown AOV id {aov_id}")),
        };
        if src.len() < px * 4 {
            return Err(format!("AOV {aov_id} buffer empty"));
        }
        if fpp == 4 {
            dst[..px * 4].copy_from_slice(&src[..px * 4]);
        } else {
            let take = fpp.min(4);
            for i in 0..px {
                for c in 0..take {
                    dst[i * fpp + c] = src[i * 4 + c];
                }
            }
        }
        Ok(())
    }

    pub fn ensure_targets(&mut self, width: u32, height: u32) -> Result<(), String> {
        let ask = (width, height);
        let size = |t: &FrameTargets| (t.width, t.height);
        if self.targets.as_ref().is_some_and(|t| size(t) == ask) {
            return Ok(());
        }
        let from = std::time::Instant::now();
        self.ctx.wait_async()?;
        self.drop_paused();
        // the one to be left stays only where there is room for the new one beside it
        if let Some(t) = self.targets.as_ref().filter(|_| self.sizes.full().is_some() && self.kept_size() != Some(ask)) {
            let px = |(w, h): (u32, u32)| (w as u64 * h as u64).max(1);
            let need = t.held_bytes() / 1024 * (px(ask) * 1024 / px(size(t)));
            if self.ctx.vram_free_headroom() < self.ctx.vram_safety_reserve() + need {
                self.give_up_sizes();
            }
        }
        let how = match self.sizes.turn(&mut self.targets, ask, size) {
            Turn::Same => return Ok(()),
            Turn::Back => "back",
            Turn::Make(gone) => {
                for old in gone {
                    old.destroy(&self.ctx);
                }
                // Another view's size: what was as large as the old one goes before the new one is made, so that they never
                // overlap. A gesture's smaller picture works in the whole one's buffers.
                if self.sizes.by().is_none() {
                    self.free_oidn_shared_buf();
                    self.free_wf_buffers();
                    self.free_di_buffers();
                    self.free_gi_buffers();
                }
                let mut made = FrameTargets::new(&self.ctx, width, height, self.export_win32);
                if made.is_err() && self.sizes.by().is_some() {
                    self.give_up_sizes();
                    made = FrameTargets::new(&self.ctx, width, height, self.export_win32);
                }
                self.targets = Some(made?);
                "made"
            }
        };
        self.descriptors_dirty = true;
        self.accum_index = 0;
        self.still_frames = 0;
        self.history_lost = true;
        self.display_over_accum = false;
        if perf_info_on() {
            let kept = self.kept_size().map_or(0, |(w, _)| w);
            eprintln!("perf-info 3d rt.size {:.1} at={width}x{height} images={how} kept={kept}", from.elapsed().as_secs_f64() * 1000.0);
        }
        Ok(())
    }

    /// The window's view has this size: its moving pictures may be asked for smaller, and what each size is drawn into is
    /// kept. Another size than before: nothing of the old one stays.
    pub fn set_view_size(&mut self, size: Option<(u32, u32)>) {
        if self.view_size != size {
            self.view_size = size;
            self.keep_sizes_of(size);
        }
    }

    /// The size of the images kept beside the ones drawn into.
    pub fn kept_size(&self) -> Option<(u32, u32)> {
        self.sizes.by().map(|t| (t.width, t.height))
    }

    /// The card has no room for a second size: it goes, and none is kept until the view has another size.
    fn give_up_sizes(&mut self) {
        self.keep_sizes_of(None);
    }

    fn keep_sizes_of(&mut self, full: Option<(u32, u32)>) {
        let old = self.sizes.set_full(full);
        let _ = self.ctx.wait_in_flight();
        if let Some(t) = old {
            t.destroy(&self.ctx);
        }
        if let Some(r) = self.raster.as_mut() {
            r.set_view_size(&self.ctx, full);
        }
    }

    /// The other size's images go; the next gesture makes them again.
    fn drop_size_by(&mut self) {
        let _ = self.ctx.wait_in_flight();
        if let Some(t) = self.sizes.take_by() {
            t.destroy(&self.ctx);
        }
        if let Some(r) = self.raster.as_mut() {
            r.drop_size_by(&self.ctx);
        }
    }

    /// Nobody looks at the view (its window is minimised, left a while, or memory is low): what is only there to draw its
    /// next picture goes, as for another size (`ensure_targets` makes the targets again at that picture, the rest is made
    /// on first use). The scene stays: geometry, its structures, textures, the sky. Nothing while a final render
    /// accumulates.
    pub fn rest(&mut self) -> Result<(), String> {
        if self.lock_accum {
            return Ok(());
        }
        self.drop_shared_picture()?;
        self.ctx.wait_async()?;
        self.free_rendered();
        if let Some(t) = self.targets.take() {
            t.destroy(&self.ctx);
        }
        if let Some(r) = self.raster.as_mut() {
            r.free_targets(&self.ctx);
        }
        if let Some(c) = self.clay_cards.as_mut() {
            c.rest(&self.ctx);
        }
        self.last_raster = None;
        self.outline_shown = None;
        self.descriptors_dirty = true;
        Ok(())
    }

    /// The path tracer runs on every Vulkan GPU (LUNA-NEXT rank 9): hardware RT, or the soft kernels walking the
    /// CWBVH buffer. Only a set that could not be made stops it.
    fn require_rt(&self) -> Result<(), String> {
        if self.desc_set != vk::DescriptorSet::null() {
            Ok(())
        } else {
            Err("Luna's path tracer could not start on this GPU (solid / wireframe work)".into())
        }
    }

    /// How this renderer traces rays: "hardware" (Vulkan ray queries) or "soft" (soft_rt.slang over a CWBVH built on
    /// the CPU, a GPU without hardware ray tracing). The status line says it (Rostrum 3D's render words).
    pub fn can_trace(&self) -> bool {
        self.desc_set != vk::DescriptorSet::null()
    }

    /// (see `can_trace`) "hardware" or "soft".
    pub fn trace_path(&self) -> &'static str {
        if self.ctx.supports_rt {
            "hardware"
        } else {
            "soft"
        }
    }

    /// Drops the TLAS and what the path tracer keeps beside it (the caller has the device idle); the BLASes stay.
    /// The TLAS is of a scene that is no more: put by, for the next one to be built in its buffers.
    fn drop_tlas(&mut self) {
        if let Some(t) = self.tlas.take() {
            if let Some(old) = self.tlas_kept.replace(t) {
                old.destroy(&self.ctx);
            }
        }
        if let Some(old) = self.soft_scene.take() {
            old.destroy(&self.ctx);
        }
        self.mesh_blas_info.clear();
        // the next build reads the patched arenas: nothing left to refit
        self.blas_refit_pending.clear();
    }

    /// Puts the ranges' BLASes by, for the next build to take back those whose mesh is the same (build_accel).
    fn shelve_blases(&mut self) {
        let keys = std::mem::take(&mut self.blas_keys);
        let mut of: Vec<Option<BlasMade>> = vec![None; self.blases.len()];
        for (at, key) in std::mem::take(&mut self.blas_at).into_iter().zip(keys) {
            of[at] = Some(key);
        }
        for (_, t) in self.clay_trees.drain() {
            t.destroy(&self.ctx);
        }
        for (blas, key) in std::mem::take(&mut self.blases).into_iter().zip(of) {
            let old = match key {
                Some(k) if !blas.is_none() => self.kept_blases.insert(k, blas),
                _ => Some(blas),
            };
            if let Some(old) = old {
                old.destroy(&self.ctx);
            }
        }
        self.omm_blases.clear();
    }

    /// Gives back the geometry buffers and every BLAS: what they hold is not known (an upload failed) or their memory
    /// is needed. The next upload writes and builds the whole scene.
    fn forget_geometry(&mut self) {
        let _ = self.ctx.wait_in_flight();
        self.rigs_settle();
        self.drop_tlas();
        if let Some(t) = self.tlas_kept.take() {
            t.destroy(&self.ctx);
        }
        self.shelve_blases();
        for (_, k) in self.kept_blases.drain() {
            k.destroy(&self.ctx);
        }
        for b in [&mut self.vertex_buf, &mut self.index_buf, &mut self.uv1_buf, &mut self.curve_buf] {
            if let Some(old) = b.take() {
                old.destroy(&self.ctx);
            }
        }
        self.geometry = SceneGeometry::default();
        self.scene_dirty = true;
        self.accel_pending = true;
    }

    /// Brings the shared vertex / index arenas and the instance buffer to the scene as it is: what the raster pass
    /// draws and the path tracer reads. Each mesh keeps its place in the buffers and only the new or changed ones are
    /// written (scene_geometry.rs). No acceleration structure is built here; `accel_pending` is set so the path tracer
    /// builds the TLAS and the missing BLASes before it next traces (`build_accel`).
    fn upload_scene_geometry(&mut self) -> Result<(), String> {
        let _ = self.ctx.wait_in_flight();
        self.shutter_shuts();
        self.rigs_settle();
        // a clay's runs go where it lies first: it moves with them, card to card
        self.lay_clay_patches();
        self.bent_where_they_lie(None);
        // (they are queued, and the buffers they go into may be given back)
        self.ctx.reclaim_uploads(true);
        self.drop_tlas();
        self.shelve_blases();
        // a mesh with queued vertex runs is written from its CPU copy (its stamp changed with them)
        self.vert_patches.clear();
        if let Some(c) = self.clay_cards.as_mut() {
            c.drawn_over();
        }
        self.stamps.settled();
        if let Err(e) = self.place_geometry(true) {
            // a full card: the exact fit, every buffer and BLAS made new, as a scene just loaded
            eprintln!("[rostrum-rt] geometry upload: {e}; once more, packed tight");
            self.place_geometry_anew()?;
        }
        self.finish_upload()
    }

    /// Every geometry buffer given back and made again at its exact size, every BLAS due.
    fn place_geometry_anew(&mut self) -> Result<(), String> {
        let _ = self.ctx.wait_in_flight();
        self.shutter_shuts();
        self.ctx.reclaim_uploads(true);
        self.bring_strands_back();
        self.bring_meshes_back();
        self.forget_geometry();
        let placed = self.place_geometry(false);
        if placed.is_err() {
            self.forget_geometry();
        }
        placed
    }

    /// The geometry buffers and `scene_ranges` for the scene as it is, and the BLASes no mesh needs any more given
    /// back. `spare`: new buffers get room to grow. On Err what the buffers hold is unknown (`forget_geometry`), but for
    /// the strands and meshes that are there alone.
    fn place_geometry(&mut self, spare: bool) -> Result<(), String> {
        let t0 = std::time::Instant::now();
        let grooms = &self.mesh_curves;
        self.card_posed.retain(|id| grooms.contains_key(id));
        if let Some(r) = self.strand_rider.as_mut() {
            let (rides, posed) = (&self.mesh_rides, &self.card_posed);
            r.retain(&self.ctx, |id| rides.contains_key(&id) || posed.contains(&id), |id| rides.contains_key(&id));
        }
        let written: HashSet<u64> = self.dynamic_meshes.iter().copied().chain(self.shutter.iter().flat_map(|s| s.meshes())).collect();
        let caps = crate::curves::CurveCaps { ray_tracing: self.ctx.supports_rt, lss: self.ctx.supports_lss };
        let forced = crate::curves::curve_path_from_env(std::env::var("ROSTRUM_RT_CURVES").ok().as_deref());
        let (mut change, away) = {
            let scene = Scene {
                meshes: &self.meshes,
                uv1: &self.uv1_sets,
                curves: &self.mesh_curves,
                prim_color: &self.mesh_prim_color,
                stamps: &self.stamps,
                written: &written,
                caps,
                forced,
            };
            let change = self.geometry.sync(&scene);
            let away = self.geometry.away(&scene, &change);
            (change, away)
        };
        // a shape that needs a place of its own now, and that the card alone has: nothing is written yet
        if let Err(e) = self.fetch_away(&away, &change.was) {
            self.geometry.rooms = std::mem::take(&mut change.was);
            return Err(e);
        }
        let scene = Scene {
            meshes: &self.meshes,
            uv1: &self.uv1_sets,
            curves: &self.mesh_curves,
            prim_color: &self.mesh_prim_color,
            stamps: &self.stamps,
            written: &written,
            caps,
            forced,
        };
        let live = self.geometry.blas_keys(&scene, &change);
        let dead: Vec<BlasMade> = self.kept_blases.keys().filter(|k| !live.contains(&k.0)).copied().collect();
        for k in dead {
            if let Some(old) = self.kept_blases.remove(&k) {
                old.destroy(&self.ctx);
            }
        }
        // in the order of Stream
        let mut bufs: [Option<GpuBuffer>; STREAMS] = [
            self.vertex_buf.take(),
            self.index_buf.take(),
            self.uv1_buf.take(),
            self.curve_buf.take(),
        ];
        let kept: HashSet<BlasKey> = self.kept_blases.keys().map(|k| k.0).collect();
        let done = write_geometry(&self.ctx, &mut self.geometry, &scene, &mut change, &|k| kept.contains(k), &mut bufs, spare);
        let [vertex, index, uv1, curve] = bufs;
        self.vertex_buf = vertex;
        self.index_buf = index;
        self.uv1_buf = uv1;
        self.curve_buf = curve;
        if done.is_err() {
            // a buffer that never came to its turn is still the one before this edit
            for k in (0..STREAMS).filter(|&k| change.full[k]) {
                self.geometry.rooms[k] = std::mem::take(&mut change.was[k]);
            }
        }
        let written = done?;
        let (ranges, placeholder) = self.geometry.ranges(&scene, &change);
        // strands just written lie as they were sent: laid in their pose again
        for id in &change.write[Stream::Segments as usize] {
            self.card_posed.remove(id);
            if self.mesh_rides.contains_key(id) {
                self.rides_due.insert(*id);
            }
        }
        // the card has them now; those cut into pieces for it are not what was sent
        for (id, g) in self.mesh_curves.iter_mut() {
            if self.geometry.strand_rows(*id).is_some_and(|s| s.2) {
                g.sent = None;
            }
        }
        self.scene_ranges = ranges;
        self.has_placeholder_mesh = placeholder;
        // the strands' buffer may be another
        if let Some(r) = self.strand_rider.as_mut() {
            r.unname(None);
        }
        self.let_meshes_go();
        // bent meshes just written lie as they were sent, and the buffer may be another: laid in their pose again
        if let Some(r) = self.rigs.as_mut() {
            r.buffer_changed();
        }
        if let Some(g) = self.grabs.as_mut() {
            g.buffer_changed();
        }
        if perf_info_on() {
            eprintln!(
                "perf-info 3d rt.geometry {:.1} ms bytes={written} meshes={} written={}",
                t0.elapsed().as_secs_f64() * 1000.0,
                self.scene_ranges.len(),
                change.write[Stream::Vertices as usize].len()
            );
        }
        Ok(())
    }

    /// The triangles and second UVs named are brought back from where they lay before this edit (`SceneGeometry::away`).
    fn fetch_away(&mut self, away: &[(Stream, u64)], was: &[Room; STREAMS]) -> Result<(), String> {
        for &(s, id) in away {
            if s == Stream::Uv1 {
                let all = self.uv1_on_card(id, was)?;
                if let Some(u) = self.uv1_sets.get_mut(&id) {
                    u.come_back(all);
                }
            } else {
                let (v, i) = self.triangles_on_card(id, was)?;
                if let Some(m) = self.meshes.get_mut(&id) {
                    m.vertices.come_back(v);
                    m.indices.come_back(i);
                }
            }
        }
        Ok(())
    }

    /// The rest of an upload, once the ranges are known: gInstances, the primvars' table, the draws.
    fn finish_upload(&mut self) -> Result<(), String> {
        let (gpu_instances, _, draws) = self.build_instance_lists(None);
        self.put_instances(&gpu_instances, false)?;
        self.rebuild_attr_buffers()?;
        self.raster_draws = draws;
        self.scene_dirty = false;
        // The pending build takes the current transforms: no separate refit.
        self.tlas_dirty = false;
        self.instances_dirty = false;
        // (the soft path's CWBVH too: build_accel builds it on the CPU)
        self.accel_pending = true;
        self.raster_mask_dirty = true;
        self.descriptors_dirty = true;
        Ok(())
    }

    /// Brings gInstances to `instances`: only the ones that differ are written, in place while the buffer holds them
    /// (`queued`: ahead of the next frame, nothing waits), else all into a new one with some room to grow.
    fn put_instances(&mut self, instances: &[GpuInstance], queued: bool) -> Result<(), String> {
        let bytes: &[u8] = bytemuck::cast_slice(instances);
        let need = bytes.len() as u64;
        if let Some(b) = self.instance_buf.as_ref().filter(|b| instance_buf_reusable(Some(b.size), need)) {
            let unit = std::mem::size_of::<GpuInstance>();
            let runs: Vec<(u64, &[u8])> = changed_runs(&self.instance_held, instances)
                .into_iter()
                .map(|(at, n)| ((at * unit) as u64, &bytes[at * unit..(at + n) * unit]))
                .collect();
            if perf_info_on() {
                let written: usize = runs.iter().map(|r| r.1.len()).sum();
                eprintln!("perf-info 3d rt.instances 0.0 ms bytes={written} instances={}", instances.len());
            }
            if !runs.is_empty() && !(queued && b.write_runs_queued(&self.ctx, &runs).is_ok()) {
                let _ = self.ctx.wait_in_flight();
                // unknown until the write is done
                self.instance_held.clear();
                let runs: Vec<_> = runs.into_iter().map(|(at, r)| (at, std::borrow::Cow::Borrowed(r))).collect();
                b.write_runs(&self.ctx, &runs)?;
            }
            self.instance_held.clear();
            self.instance_held.extend_from_slice(instances);
            return Ok(());
        }
        self.instance_held.clear();
        let _ = self.ctx.wait_in_flight();
        // an earlier queued write may still be on its way into the old buffer
        self.ctx.reclaim_uploads(true);
        let old = self.instance_buf.take();
        let old_raw = old.as_ref().map_or(vk::Buffer::null(), |b| b.buffer);
        if let Some(old) = old {
            old.destroy(&self.ctx);
        }
        let left = self.ctx.vram_free_headroom().saturating_sub(crate::vram_budget::render_floor_bytes(self.ctx.total_vram_bytes));
        let unit = std::mem::size_of::<GpuInstance>() as u64;
        let roomy = room_for(need, left, self.ctx.max_storage_buffer_range) / unit * unit;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let make = |size: u64| GpuBuffer::new(&self.ctx, size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL, false);
        let buf = make(roomy).or_else(|_| make(need))?;
        if let Err(e) = buf.write_device(&self.ctx, bytes) {
            buf.destroy(&self.ctx);
            return Err(e);
        }
        self.ctx.trace_replaced_buffer("gInstances", old_raw, buf.buffer);
        self.instance_buf = Some(buf);
        self.instance_held.extend_from_slice(instances);
        self.descriptors_dirty = true;
        Ok(())
    }

    /// The scene's `instance_lists` as it stands; `blas_addrs` are parallel to `scene_ranges`.
    fn build_instance_lists(
        &self,
        blas_addrs: Option<&[vk::DeviceAddress]>,
    ) -> (Vec<GpuInstance>, Vec<vk::AccelerationStructureInstanceKHR>, Vec<RasterDraw>) {
        let scene = InstanceScene {
            ranges: &self.scene_ranges,
            placeholder: self.has_placeholder_mesh,
            meshes: &self.meshes,
            materials: &self.materials,
            links: &self.mesh_links,
            items: &self.item_meshes,
            slots: self.geometry.slot_count(self.has_placeholder_mesh),
        };
        let (gpu, traced, draws) = instance_lists(&scene, blas_addrs, &|opaque, blas| self.instance_flags(opaque, blas));
        (gpu, self.with_parts(traced), draws)
    }

    /// The TLAS's instances with those of the clays in parts after them.
    fn with_parts(&self, mut traced: Vec<vk::AccelerationStructureInstanceKHR>) -> Vec<vk::AccelerationStructureInstanceKHR> {
        if !self.clay_trees.is_empty() && !traced.is_empty() {
            for r in &self.scene_ranges {
                if let Some(t) = self.clay_trees.get(&r.mesh_id) {
                    t.spread(r.inst_off..r.inst_off + r.inst_cnt, &mut traced);
                }
            }
        }
        traced
    }

    /// Builds the BLASes the uploaded ranges (`scene_ranges`) miss and the TLAS over all of them; a mesh whose geometry,
    /// opaque flag and cut-out are the same keeps the BLAS it has. Only the path tracer calls this (accel_policy).
    fn build_accel(&mut self) -> Result<(), String> {
        if !self.ctx.supports_rt {
            return self.build_soft_accel();
        }
        let t_bvh = std::time::Instant::now();
        let _ = self.ctx.wait_in_flight();
        self.drop_tlas();
        self.shelve_blases();
        let omm_mode = self.omm_mode();
        let keys: Vec<BlasMade> = self.scene_ranges.iter().map(|r| (r.blas_key(), self.omm_want(r, omm_mode))).collect();
        // one a shape: the ranges that have the same key trace the same BLAS
        let (first, blas_at) = blases_of(&keys);
        let mut have: Vec<Option<Blas>> = Vec::with_capacity(first.len());
        for &ri in &first {
            // (a clay's next dab puts it in parts: no refit asks for one that takes it)
            let r = &self.scene_ranges[ri];
            let dynamic = self.blas_is_dynamic(r) && !self.goes_in_parts(r);
            let same = self.kept_blases.get(&keys[ri]).is_some_and(|b| !dynamic || b.updatable());
            have.push(if same { self.kept_blases.remove(&keys[ri]) } else { None });
        }
        // the rest is of no use: its memory is there for the new ones
        for (_, k) in self.kept_blases.drain() {
            k.destroy(&self.ctx);
        }
        let missing = have.iter().filter(|b| b.is_none()).count();
        if self.scene_ranges.iter().any(|r| r.curve.is_some()) {
            self.ensure_rider();
        }
        let t_blas = std::time::Instant::now();
        if let Err(e) = self.build_missing_blases(&first, &keys, &mut have) {
            for b in have.into_iter().flatten() {
                b.destroy(&self.ctx);
            }
            return Err(e);
        }
        let blas_ms = t_blas.elapsed().as_secs_f64() * 1000.0;
        self.blases = have.into_iter().flatten().collect();
        self.blas_keys = keys;
        self.blas_at = blas_at;
        self.omm_blases = self.blases.iter().filter(|b| b.cutout).map(|b| b.device_address).collect();
        self.part_clays()?;
        let addrs: Vec<vk::DeviceAddress> = self.blas_at.iter().map(|&b| self.blases[b].device_address).collect();
        self.mesh_blas_info = self
            .scene_ranges
            .iter()
            .zip(addrs.iter())
            .map(|(r, &a)| (r.mesh_id, r.v_off, r.i_off, r.uv1_off_plus_1, r.mat_id, r.obj_id, r.disp_col, r.opaque, r.ray_mask, a))
            .collect();
        let (gpu_instances, vk_instances, draws) = self.build_instance_lists(Some(&addrs));
        let t_tlas = std::time::Instant::now();
        let tlas = Tlas::build(&self.ctx, self.tlas_kept.take(), &vk_instances)?;
        if perf_info_on() {
            eprintln!("perf-info 3d rt.tlas {:.1} ms mode=rebuild instances={} reason=full", t_tlas.elapsed().as_secs_f64() * 1000.0, vk_instances.len());
            eprintln!("perf-info 3d rt.blas {blas_ms:.1} ms built={missing} kept={}", self.blases.len() - missing);
        }
        self.tlas = Some(tlas);
        // an upload just before wrote the same instances
        if self.instances_dirty || self.instance_buf.is_none() {
            self.put_instances(&gpu_instances, false)?;
        }
        self.raster_draws = draws;
        self.accel_pending = false;
        self.tlas_dirty = false;
        self.instances_dirty = false;
        self.descriptors_dirty = true;
        self.last_timings.bvh_ms += t_bvh.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    /// Fills every None of `have` (parallel to `first`, a range of each BLAS: blases_of) with a new BLAS. On Err `have` holds what was
    /// there and what was made so far.
    fn build_missing_blases(
        &self,
        first: &[usize],
        keys: &[BlasMade],
        have: &mut [Option<Blas>],
    ) -> Result<(), String> {
        let (vb_addr, ib_addr) = match (self.vertex_buf.as_ref(), self.index_buf.as_ref()) {
            (Some(v), Some(i)) => (v.device_address, i.device_address),
            _ => return Err("build_accel: no scene geometry uploaded".into()),
        };
        let sculpted = self.clay_cards.as_ref().map_or(Vec::new(), |c| c.drawn());
        let mut batch: Vec<usize> = Vec::new();
        let mut cutouts = 0usize;
        let missing: Vec<usize> = (0..first.len()).filter(|&b| have[b].is_none()).collect();
        for at in missing {
            let r = &self.scene_ranges[first[at]];
            // LUNA-NEXT rank 5: a curves range builds its own BLAS of segments, never refit
            if let Some(c) = r.curve {
                // strands lie on the card: their boxes are made there
                let boxes = match (self.strand_rider.as_ref(), self.curve_buf.as_ref(), r.strands) {
                    (Some(rider), Some(b), Some(s)) if c.path == crate::curves::CurvePath::Analytic => {
                        // (its points follow its segments: csStrandBoxes finds them by each segment's row)
                        rider.boxes(&self.ctx, b.buffer, At { base: s.seg_off, segs: c.seg_cnt, points: 0 }).ok()
                    }
                    _ => None,
                };
                let input = match boxes {
                    Some(b) => b,
                    None => {
                        let segs = self.strands_now(r.mesh_id)?;
                        crate::curves::build_input(&self.ctx, &crate::curves::traced(&segs, c.path), c.path)?
                    }
                };
                let made = Blas::build_curves(&self.ctx, c.path, input.device_address, c.seg_cnt);
                input.destroy(&self.ctx);
                have[at] = Some(made?);
                continue;
            }
            // one the card draws a stroke on goes on in parts: the next dab is a picture away
            if self.wf_interactive && self.goes_in_parts(r) && !self.stamps.shared(r.mesh_id) && sculpted.contains(&r.mesh_id) {
                have[at] = Some(Blas::none());
                continue;
            }
            if self.blas_is_dynamic(r) {
                have[at] = Some(Blas::build(&self.ctx, vb_addr, ib_addr, r.v_off, r.v_cnt, r.i_off, r.tri_cnt, r.opaque, true)?);
                continue;
            }
            // LUNA-NEXT rank 14: static alpha cut-outs get an opacity micromap and a BLAS of their own (omm_bake)
            if let Some(bake) = keys[first[at]].1.and_then(|k| self.omm_bake(r, k.per_triangle_only)) {
                match build_omm_blas(&self.ctx, vb_addr, ib_addr, r, &bake) {
                    Ok(b) => {
                        cutouts += 1;
                        have[at] = Some(b);
                        continue;
                    }
                    // the device path stays: the plain non-opaque BLAS, its any-hit loop deciding as before
                    Err(e) => eprintln!("[rostrum-rt] opacity micromap for mesh {}: {e}; built without", r.mesh_id),
                }
            }
            batch.push(at);
        }
        if cutouts > 0 {
            eprintln!("[rostrum-rt] opacity micromaps: {cutouts} cut-out meshes");
        }
        // every other mesh goes through the compacted batch
        let specs: Vec<(u32, u32, u32, u32, bool)> = batch
            .iter()
            .map(|&at| &self.scene_ranges[first[at]])
            .map(|r| (r.v_off, r.v_cnt, r.i_off, r.tri_cnt, r.opaque))
            .collect();
        if !specs.is_empty() {
            for (at, b) in batch.into_iter().zip(Blas::build_batch(&self.ctx, vb_addr, ib_addr, &specs)?) {
                have[at] = Some(b);
            }
        }
        if have.iter().any(Option::is_none) {
            return Err("build_accel: BLAS batch returned too few".into());
        }
        Ok(())
    }

    /// The soft path's acceleration structure (LUNA-NEXT rank 9): a CWBVH per mesh and the TLAS over every instance,
    /// built on the CPU (cwbvh.rs) into one storage buffer at binding 0. Instance order, InstanceIndex / InstanceID,
    /// masks and opaque flags are the hardware TLAS's (build_instance_lists), so the kernels read the same hits.
    fn build_soft_accel(&mut self) -> Result<(), String> {
        let t_bvh = std::time::Instant::now();
        let _ = self.ctx.wait_in_flight();
        self.drop_tlas();
        // a shape keeps its tree, one for all the meshes that have it
        let live: HashSet<u64> = self.scene_ranges.iter().map(|r| r.stamp.mesh).collect();
        self.soft_blases.retain(|stamp, _| live.contains(stamp));
        let mut blases: Vec<u64> = Vec::new();
        let mut blas_of: HashMap<u64, u32> = HashMap::new();
        for r in &self.scene_ranges {
            if !self.meshes.contains_key(&r.mesh_id) {
                continue;
            }
            if !self.soft_blases.contains_key(&r.stamp.mesh) {
                let tree = {
                    let (vertices, indices) = self.triangles_now(r.mesh_id)?;
                    let positions: Vec<[f32; 3]> = vertices.iter().map(|v| v.pos).collect();
                    crate::cwbvh::build_blas(&positions, &indices)
                };
                self.soft_blases.insert(r.stamp.mesh, tree);
            }
            blas_of.entry(r.stamp.mesh).or_insert_with(|| {
                blases.push(r.stamp.mesh);
                blases.len() as u32 - 1
            });
        }
        let blases: Vec<&crate::cwbvh::BlasBlock> = blases.iter().map(|s| &self.soft_blases[s]).collect();
        let mut instances: Vec<crate::cwbvh::SoftInstance> = Vec::new();
        let identity = [Mat4::IDENTITY];
        for r in &self.scene_ranges {
            let Some(m) = self.meshes.get(&r.mesh_id) else { continue };
            let xforms: &[Mat4] = if self.has_placeholder_mesh { &identity[..] } else { &m.transforms[..] };
            for (j, xf) in xforms.iter().take(r.inst_cnt as usize).enumerate() {
                let rows = xf.transpose();
                let instance_index = r.inst_off + j as u32;
                instances.push(crate::cwbvh::SoftInstance {
                    blas: blas_of[&r.stamp.mesh],
                    object_to_world: [rows.x_axis.to_array(), rows.y_axis.to_array(), rows.z_axis.to_array()],
                    instance_index,
                    custom_index: instance_index,
                    mask: r.ray_mask,
                    flags: if r.opaque { crate::cwbvh::INST_FORCE_OPAQUE as u8 } else { crate::cwbvh::INST_FORCE_NO_OPAQUE as u8 },
                    geometry_opaque: r.opaque,
                });
            }
        }
        let words = crate::cwbvh::build_scene(&blases, &instances);
        let depth = crate::cwbvh::max_depth(&words);
        if depth as usize * 2 > crate::cwbvh::STACK_SIZE {
            eprintln!("[rostrum-rt] soft ray tracing: a tree {depth} levels deep is past the shader's stack; deep parts may be missed");
        }
        self.soft_scene = Some(GpuBuffer::new_device_from_bytes(
            &self.ctx,
            bytemuck::cast_slice(&words),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?);
        let (gpu_instances, _, draws) = self.build_instance_lists(None);
        self.put_instances(&gpu_instances, false)?;
        self.raster_draws = draws;
        self.accel_pending = false;
        self.tlas_dirty = false;
        self.instances_dirty = false;
        self.descriptors_dirty = true;
        self.last_timings.bvh_ms += t_bvh.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    fn upload_materials(&mut self) -> Result<(), String> {
        let _ = self.ctx.wait_in_flight();
        // M3 §3 fast bump: the analytic flag / fused tap-0 register against the current SVM program (on a copy, so
        // a later program upload re-derives them from what the host sent)
        let mut mats = self.materials.clone();
        crate::types::annotate_bump_programs(&mut mats, &self.svm_nodes);
        if put_table(&self.ctx, &mut self.material_buf, &mut self.material_held, &mats)? {
            self.descriptors_dirty = true;
        }
        self.materials_dirty = false;
        Ok(())
    }

    /// The SVM bytecode + data buffers (shared by the path tracer and raster's material mode).
    fn upload_svm(&mut self) -> Result<(), String> {
        let _ = self.ctx.wait_in_flight();
        let nodes_slice: &[SvmNode] = if self.svm_nodes.is_empty() {
            &[SvmNode::default()]
        } else {
            &self.svm_nodes
        };
        let data_slice: &[[f32; 4]] = if self.svm_data.is_empty() {
            &[[0.0f32; 4]]
        } else {
            &self.svm_data
        };
        let nodes_new = put_table(&self.ctx, &mut self.svm_nodes_buf, &mut self.svm_nodes_held, nodes_slice)?;
        let data_new = put_table(&self.ctx, &mut self.svm_data_buf, &mut self.svm_data_held, data_slice)?;
        self.descriptors_dirty |= nodes_new || data_new;
        self.svm_dirty = false;
        Ok(())
    }

    /// The VDB volume grids (shared by the path tracer and raster's volume proxies).
    fn upload_volumes(&mut self) -> Result<(), String> {
        let _ = self.ctx.wait_in_flight();
        if let Some(old) = self.volume_buf.take() {
            old.destroy(&self.ctx);
        }
        if let Some(old) = self.volume_voxel_buf.take() {
            old.destroy(&self.ctx);
        }
        let vols_slice: &[GpuVolume] = if self.volumes.is_empty() {
            &[GpuVolume::default()]
        } else {
            &self.volumes
        };
        let vox_slice: &[u32] = if self.volume_voxels.is_empty() {
            &[0u32]
        } else {
            &self.volume_voxels
        };
        self.volume_buf = Some(GpuBuffer::new_device_from_bytes(
            &self.ctx,
            bytemuck::cast_slice(vols_slice),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?);
        self.volume_voxel_buf = Some(GpuBuffer::new_device_from_bytes(
            &self.ctx,
            bytemuck::cast_slice(vox_slice),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?);
        // Slice C: the NanoVDB stream (binding 80; the dummy buffer while there is none)
        if let Some(old) = self.nvdb_buf.take() {
            old.destroy(&self.ctx);
        }
        if !self.nvdb_volumes.is_empty() && !self.nvdb_bytes.is_empty() {
            self.nvdb_buf = Some(GpuBuffer::new_device_from_bytes(
                &self.ctx,
                &self.nvdb_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                false,
            )?);
        }
        self.volumes_dirty = false;
        self.descriptors_dirty = true;
        Ok(())
    }

    /// Raster material mode's lights: the analytic lights alone (no emissive-mesh entries, no light tree).
    fn upload_raster_lights(&mut self) -> Result<(), String> {
        let _ = self.ctx.wait_in_flight();
        if let Some(old) = self.raster_light_buf.take() {
            old.destroy(&self.ctx);
        }
        let one = [GpuLight::default()];
        let data: &[GpuLight] = if self.analytic_lights.is_empty() {
            &one
        } else {
            &self.analytic_lights
        };
        self.raster_light_buf = Some(GpuBuffer::new_device_from_bytes(
            &self.ctx,
            bytemuck::cast_slice(data),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?);
        self.raster_lights_dirty = false;
        Ok(())
    }

    /// Projected decals: raster material mode's deferred depth decals (Storm's decals, now against Luna's depth)
    /// and the path tracer's (decal_pt.slang, over each surface hit's base colour). The same set again changes
    /// nothing (no upload, the path tracer keeps accumulating).
    pub fn set_raster_decals(&mut self, decals: Vec<GpuRasterDecal>) {
        if decals == self.raster_decals {
            return;
        }
        self.raster_decals = decals;
        self.raster_decals_dirty = true;
        self.pt_decals_dirty = true;
        if !self.lock_accum {
            self.accum_index = 0;
        }
    }

    /// The path tracer's decal buffer (PT_DECALS_BIND) from the decals rt_set_raster_decals sent.
    fn upload_pt_decals(&mut self) -> Result<(), String> {
        let _ = self.ctx.wait_in_flight();
        if let Some(old) = self.pt_decal_buf.take() {
            old.destroy(&self.ctx);
        }
        let data = crate::raster::pt_decal_upload(&self.raster_decals);
        self.pt_decal_buf = Some(GpuBuffer::new_device_from_bytes(
            &self.ctx,
            bytemuck::cast_slice(&data),
            vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?);
        self.pt_decal_count = self.raster_decals.len() as u32;
        self.pt_decals_dirty = false;
        self.descriptors_dirty = true;
        Ok(())
    }
    /// The raster viewport's half of `rebuild_scene_if_dirty`: geometry, instances, materials and the clay mask,
    /// never a BLAS / TLAS (accel_policy: deferred until the path tracer runs). What it consumes, the path
    /// tracer's derived data (emissive light tree, hash cache) learns of through `rt_derived_stale`.
    fn sync_raster_scene(&mut self, steps: &mut SlowPicture) -> Result<(), String> {
        self.note_shadow_casters();
        // sculpt steps' vertex runs into vertex_buf (the BLAS refit waits for the path tracer)
        self.flush_vert_patches()?;
        self.flush_clay_patches();
        if self.materials_dirty {
            // LUNA-NEXT rank 14: a baked cut-out whose threshold / alpha / texture / transmission changed re-bakes
            self.note_cutouts();
        }
        if self.scene_dirty || self.materials_dirty || self.raster_mask_dirty || !self.rides_to_lay().is_empty() {
            self.ctx.wait_async()?;
        }
        if self.scene_dirty {
            self.upload_scene_geometry()?;
            self.rt_derived_stale = true;
        } else if self.instances_dirty {
            // Transform-only edit (gizmo drag): rewrite gInstances; a TLAS refit waits (tlas_dirty stays set).
            // Written in place, queued before the frame that draws them, so nothing waits for the copy.
            let (gpu_instances, _, draws) = self.build_instance_lists(None);
            self.put_instances(&gpu_instances, true)?;
            self.raster_draws = draws;
            self.instances_dirty = false;
            self.rt_derived_stale = true;
        }
        steps.at("geometry");
        self.run_clay_cards();
        self.lay_rigs()?;
        self.lay_rides()?;
        steps.at("rigs");
        if self.materials_dirty {
            self.upload_materials()?;
            self.rt_derived_stale = true;
        }
        // Material mode's SVM programs, VDB proxies' grids and lights: the same buffers the path tracer binds
        // (its descriptors are rewritten on its next frame: upload_* set descriptors_dirty).
        if self.svm_dirty {
            self.upload_svm()?;
        }
        if self.volumes_dirty {
            self.upload_volumes()?;
            self.rt_derived_stale = true;
        }
        if self.raster_lights_dirty || self.raster_light_buf.is_none() {
            self.upload_raster_lights()?;
        }
        if self.raster_mask_dirty && self.raster.is_some() {
            let _ = self.ctx.wait_in_flight();
            let mut shades: Vec<(MaskRun, &[f32])> = Vec::new();
            for r in self.scene_ranges.iter().filter(|_| !self.has_placeholder_mesh) {
                let Some(m) = self.meshes.get(&r.mesh_id) else { continue };
                if !m.mask_shade.is_empty() && m.mask_shade.len() == r.v_cnt as usize {
                    let stamp = self.mask_stamps.get(&r.mesh_id).copied().unwrap_or(0);
                    shades.push((MaskRun { off: r.v_off, len: r.v_cnt, stamp }, &m.mask_shade[..]));
                }
            }
            // every vertex the buffer has room for: a mesh's mask lies where its vertices do
            let cap = self.geometry.rooms[Stream::Vertices as usize].cap();
            if let Some(raster) = self.raster.as_mut() {
                raster.set_mask(&self.ctx, cap, &shades)?;
            }
            self.raster_mask_dirty = false;
        }
        steps.at("materials and lights");
        Ok(())
    }

    /// Luna Raster's shadow maps learn that what casts changed, before the dirty flags are consumed (by either
    /// renderer: a change the path tracer took in still redraws the maps when the view goes back to Material).
    fn note_shadow_casters(&mut self) {
        let cut = std::mem::take(&mut self.cutouts_dirty);
        if self.scene_dirty || self.instances_dirty || cut || !self.vert_patches.is_empty() || !self.clay_patches.is_empty() || !self.rides_due.is_empty() || self.rigs_due() || self.clay_cards.as_ref().is_some_and(|c| c.due()) {
            self.shadow_casters_serial = self.shadow_casters_serial.wrapping_add(1);
        }
    }

    pub fn rebuild_scene_if_dirty(&mut self) -> Result<(), String> {
        self.fit_curve_tubes();
        self.note_shadow_casters();
        self.require_rt()?;
        self.sparse_tex_sync()?;
        // sculpt steps' vertex runs into vertex_buf first (it may mark the light tree stale)
        self.flush_vert_patches()?;
        self.flush_clay_patches();
        let raster_changed = self.rt_derived_stale || self.accel_pending || !self.rides_due.is_empty() || self.rigs_due();
        if self.materials_dirty {
            // LUNA-NEXT rank 14: a baked cut-out whose threshold / alpha / texture / transmission changed re-bakes
            self.note_cutouts();
        }
        if self.scene_dirty || self.tlas_dirty || self.materials_dirty || self.lights_dirty || self.svm_dirty || raster_changed {
            self.still_frames = 0;
        }
        // Items that moved, poses and drags are queued ahead of the frame, each behind a barrier of its own, while the last
        // one still draws. What is written from here, or into a new buffer, waits for it
        let anew = self.scene_dirty || self.materials_dirty || self.lights_dirty || self.svm_dirty;
        if anew || self.rt_derived_stale || self.accel_pending || !self.rides_to_lay().is_empty() {
            self.ctx.wait_async()?;
        }
        if hash_cache_stale(
            self.scene_dirty,
            self.tlas_dirty,
            self.materials_dirty,
            self.lights_dirty,
            // decals change surfaces' base colour: the cached radiance is of the scene before
            self.volumes_dirty || self.pt_decals_dirty,
            raster_changed,
        ) {
            self.hash_cache_dirty = true;
        }
        if self.scene_dirty {
            self.upload_scene_geometry()?;
        }
        self.run_clay_cards();
        self.lay_rigs()?;
        self.lay_rides()?;
        self.rt_derived_stale = false;
        if !self.ctx.supports_rt && (self.tlas_dirty || !self.blas_refit_pending.is_empty()) {
            // the soft path has no refit: moved instances or sculpted meshes build the CWBVH again (cwbvh.rs, CPU)
            self.blas_refit_pending.clear();
            self.accel_pending = true;
        }
        // a render traces for longer than a tree takes to build
        self.accel_pending |= !self.wf_interactive && !self.clay_trees.is_empty();
        if !self.accel_pending {
            // Sculpt fast path: refit the patched meshes' BLASes in place (sets tlas_dirty for the refit below);
            // anything it cannot do falls back to the full build.
            if let Err(e) = self.refit_dynamic_blases() {
                eprintln!("[rostrum-rt] BLAS refit failed ({e}); rebuilding the acceleration structures");
                self.accel_pending = true;
            }
            self.tighten_blases();
            if let Err(e) = self.gather_clays() {
                eprintln!("[rostrum-rt] a clay's whole tree: {e}; rebuilding the acceleration structures");
                self.accel_pending = true;
            }
        }
        if self.accel_pending {
            // Geometry is newer than the BLAS / TLAS: first rendered frame after raster editing, or a new scene.
            if let Err(e) = self.build_accel() {
                if !crate::mem::out_of_memory(&e) {
                    return Err(e);
                }
                // the card is full: everything given back, the geometry packed without spare room, and once more
                eprintln!("[rostrum-rt] acceleration structures: {e}; once more with the geometry packed tight");
                self.place_geometry_anew()?;
                self.finish_upload()?;
                if let Some(c) = self.clay_cards.as_mut() {
                    c.drawn_over();
                }
                self.run_clay_cards();
                self.lay_rigs()?;
                self.lay_rides()?;
                self.build_accel()?;
            }
        } else if self.tlas_dirty {
            // the TLAS brought to them in place, all BLASes and the vertex / index arenas kept; queued, nothing waits
            let addrs: Vec<vk::DeviceAddress> = self.mesh_blas_info.iter().map(|b| b.9).collect();
            let (gpu_instances, vk_instances, draws) = self.build_instance_lists(Some(&addrs));
            let t_refit = std::time::Instant::now();
            match self.tlas.as_mut().map(|t| t.refit(&self.ctx, &vk_instances)) {
                None => {}
                Some(Ok(())) => {
                    if perf_info_on() {
                        eprintln!("perf-info 3d rt.tlas {:.1} ms mode=refit instances={}", t_refit.elapsed().as_secs_f64() * 1000.0, vk_instances.len());
                    }
                    self.put_instances(&gpu_instances, true)?;
                    self.raster_draws = draws;
                    self.tlas_dirty = false;
                    self.instances_dirty = false;
                }
                Some(Err(_)) => {
                    // Refit refused (e.g. instance count changed): the TLAS built again, over the BLASes it has.
                    self.accel_pending = true;
                    self.tlas_dirty = false;
                    return self.rebuild_scene_if_dirty();
                }
            }
        } else if self.instances_dirty {
            // Motion settle (end_frame_motion): an object stopped, so gInstances gets prev = current. The TLAS,
            // BLASes and hash cache stay as they are: nothing moved, only the motion vectors go back to zero.
            let (gpu_instances, _, draws) = self.build_instance_lists(None);
            self.put_instances(&gpu_instances, true)?;
            self.raster_draws = draws;
            self.instances_dirty = false;
        }

        if self.materials_dirty {
            self.upload_materials()?;
        }

        // an edit that leaves every light and every glowing mesh as they were keeps the light tree
        let lit_by = self.emissive_key();
        if self.lights_dirty || self.light_buf.is_none() || self.lit_by.as_ref() != Some(&lit_by) {
            self.lit_by = None;
            let _ = self.ctx.wait_in_flight();

            // Start from UsdLux analytic lights, then harvest constant-emission mesh triangles
            // into the SAME unified GPU Binary Light Tree BVH (exact MIS via emissive hash table).
            self.lights = self.analytic_lights.clone();

            // Object-Clustered Emissive Light Tree: 1 LIGHT_EMISSIVE_MESH leaf per emissive mesh instance
            // + compact per-mesh triangle-area CDF, one for all the places that don't stretch it apart (glow.rs)
            let mut em_mesh_count = 0usize;
            let glowing: Vec<u64> = self.mesh_blas_info.iter().filter(|b| self.mesh_light(b.4).is_some()).map(|b| b.0).collect();
            for id in glowing {
                self.hold_glow(id)?;
            }
            // (each such light's, which its tangent_width[3] counts until they are laid)
            let mut shares: Vec<Table> = Vec::new();
            for (&(mesh_id, _v_off, _i_off, _uv1_off_plus_1, mat_id, _obj_id, _disp_col, _opaque, _ray_mask, _blas_addr), r) in self.mesh_blas_info.iter().zip(&self.scene_ranges) {
                let Some(m) = self.meshes.get(&mesh_id) else { continue };
                let mut inst_idx = r.inst_off;
                let glow = self.mesh_light(mat_id);
                let tri_cnt = m.indices.len() / 3;
                let stamp = self.stamps.of(mesh_id).mesh;
                for xf in &m.transforms {
                    let (stretch, larger) = crate::glow::stretch(xf);
                    let shape = self.glow.get(&(stamp, stretch)).filter(|_| tri_cnt > 0);
                    if let (Some((emit_rgb, e_str)), Some(shape)) = (glow, shape) {
                        let total_area = shape.area * larger;
                        if let Some((bmin, bmax)) = shape.round(xf).filter(|_| total_area > 1e-8) {
                            let center = 0.5 * (bmin + bmax);
                            self.lights.push(GpuLight {
                                pos_type: [center.x, center.y, center.z, f32::from_bits(LIGHT_EMISSIVE_MESH)],
                                dir_intensity: [0.0, 0.0, 0.0, e_str],
                                color_area: [emit_rgb[0], emit_rgb[1], emit_rgb[2], total_area],
                                tangent_width: [bmin.x, bmin.y, bmin.z, f32::from_bits(shares.len() as u32)],
                                bitangent_height: [bmax.x, bmax.y, bmax.z, f32::from_bits(tri_cnt as u32)],
                                extra: [f32::from_bits(inst_idx), 0.0, 0.0, 0.0],
                                ..GpuLight::default()
                            });
                            shares.push(Table::Glow(stamp, stretch));
                            em_mesh_count += 1;
                        }
                    }
                    inst_idx += 1;
                }
            }
            // what stays as it is while the lights move: laid anew only where it is of other shapes or pictures
            let picture = |l: &GpuLight| {
                let lt = l.pos_type[3].to_bits();
                let emits = (lt == LIGHT_RECT || lt == LIGHT_DISK) && (l.tex_ies[3] & LIGHTF_GOBO) == 0 && l.tex_ies[0] != TEX_NONE;
                emits.then_some(Table::Picture(l.tex_ies[0], lt == LIGHT_DISK))
            };
            let mut wanted: BTreeSet<Table> = shares.iter().copied().collect();
            self.glow.retain(|k, _| wanted.contains(&Table::Glow(k.0, k.1)));
            let seen = |t: &Table| matches!(t, Table::Picture(tex, _) if self.light_tex_lum.contains_key(tex));
            wanted.extend(self.lights.iter().filter_map(picture).filter(seen));
            self.lay_light_tables(&wanted)?;
            for l in &mut self.lights {
                l.tex_ies[1] = 0;
                if l.pos_type[3].to_bits() == LIGHT_EMISSIVE_MESH {
                    let of = &shares[l.tangent_width[3].to_bits() as usize];
                    l.tangent_width[3] = f32::from_bits(self.light_tables[of]);
                } else if let Some(at) = picture(l).and_then(|p| self.light_tables.get(&p)) {
                    l.tex_ies[1] = *at;
                }
            }
            let total_instances = self.geometry.slot_count(self.has_placeholder_mesh) as usize;
            self.has_emissive_meshes = em_mesh_count > 0;

            self.lights.sort_by_key(|l| if l.pos_type[3].to_bits() == LIGHT_DISTANT { 0u32 } else { 1u32 });

            // Build GPU Binary Light Tree BVH (Conty & Kulla 2018) by partitioning
            // local lights in-place BEFORE uploading `self.light_buf` so every subtree
            // corresponds to a contiguous index range [start, split_idx) / [split_idx, end).
            let first_local = self
                .lights
                .iter()
                .take_while(|l| l.pos_type[3].to_bits() == LIGHT_DISTANT)
                .count();
            let num_local = self.lights.len().saturating_sub(first_local);

            let mut grid_words: Vec<u32> = if num_local > 0 {
                #[derive(Clone, Copy)]
                struct LtItem {
                    light: GpuLight,
                    bmin: Vec3,
                    bmax: Vec3,
                    centroid: Vec3,
                    energy: f32,
                    axis: Vec3,
                    theta_o: f32,
                    theta_e: f32,
                }
                #[derive(Clone, Copy)]
                struct LtNode {
                    bmin: Vec3,
                    bmax: Vec3,
                    energy: f32,
                    axis: Vec3,
                    theta_o: f32,
                    theta_e: f32,
                    child0: u32,
                    child1: u32,
                    split_idx: u32,
                }

                fn cone_union(
                    mut a_ax: Vec3, mut a_to: f32, a_te: f32,
                    mut b_ax: Vec3, mut b_to: f32, b_te: f32,
                ) -> (Vec3, f32, f32) {
                    let pi = std::f32::consts::PI;
                    let te = a_te.max(b_te);
                    if a_to >= pi - 1e-4 || b_to >= pi - 1e-4 {
                        return (Vec3::Y, pi, pi.max(te));
                    }
                    if b_to > a_to {
                        std::mem::swap(&mut a_ax, &mut b_ax);
                        std::mem::swap(&mut a_to, &mut b_to);
                    }
                    let cos_d = a_ax.dot(b_ax).clamp(-1.0, 1.0);
                    let theta_d = cos_d.acos();
                    if (theta_d + b_to).min(pi) <= a_to {
                        return (a_ax, a_to, te);
                    }
                    let theta_o = 0.5 * (a_to + theta_d + b_to);
                    if theta_o >= pi - 1e-4 {
                        return (Vec3::Y, pi, te);
                    }
                    let theta_r = theta_o - a_to;
                    let sin_d = theta_d.sin();
                    let ax = if sin_d < 1e-4 {
                        a_ax
                    } else {
                        ((a_ax * (theta_d - theta_r).sin() + b_ax * theta_r.sin()) / sin_d)
                            .normalize_or_zero()
                    };
                    let ax = if ax.length_squared() > 1e-6 { ax } else { a_ax };
                    (ax, theta_o, te)
                }

                fn bbox_area(bmin: Vec3, bmax: Vec3) -> f32 {
                    let e = (bmax - bmin).max(Vec3::ZERO);
                    2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
                }

                fn build_rec(
                    items: &mut [LtItem],
                    start: usize,
                    end: usize,
                    first_local: usize,
                    nodes: &mut Vec<LtNode>,
                ) -> u32 {
                    let node_idx = nodes.len() as u32;
                    nodes.push(LtNode {
                        bmin: Vec3::ZERO,
                        bmax: Vec3::ZERO,
                        energy: 0.0,
                        axis: Vec3::Y,
                        theta_o: std::f32::consts::PI,
                        theta_e: std::f32::consts::PI,
                        child0: 0,
                        child1: 0xFFFF_FFFF,
                        split_idx: 0,
                    });

                    if end - start == 1 {
                        let it = items[start];
                        nodes[node_idx as usize] = LtNode {
                            bmin: it.bmin,
                            bmax: it.bmax,
                            energy: it.energy,
                            axis: it.axis,
                            theta_o: it.theta_o,
                            theta_e: it.theta_e,
                            child0: (first_local + start) as u32,
                            child1: 0xFFFF_FFFF,
                            split_idx: (first_local + start) as u32,
                        };
                        return node_idx;
                    }

                    // 8-bin flux-weighted SAH split across X, Y, Z
                    let mut best_cost = f32::INFINITY;
                    let mut best_axis = 0usize;
                    let mut best_split = 0.0f32;
                    let mut found_split = false;

                    for ax in 0..3usize {
                        let mut cmin = f32::INFINITY;
                        let mut cmax = f32::NEG_INFINITY;
                        for it in &items[start..end] {
                            let c = it.centroid[ax];
                            if c < cmin { cmin = c; }
                            if c > cmax { cmax = c; }
                        }
                        let span = cmax - cmin;
                        if span < 1e-5 { continue; }
                        let inv_span = 8.0 / span;

                        let mut bin_min = [Vec3::splat(f32::INFINITY); 8];
                        let mut bin_max = [Vec3::splat(f32::NEG_INFINITY); 8];
                        let mut bin_e = [0.0f32; 8];
                        let mut bin_cnt = [0u32; 8];

                        for it in &items[start..end] {
                            let b = (((it.centroid[ax] - cmin) * inv_span) as usize).min(7);
                            bin_min[b] = bin_min[b].min(it.bmin);
                            bin_max[b] = bin_max[b].max(it.bmax);
                            bin_e[b] += it.energy;
                            bin_cnt[b] += 1;
                        }

                        let mut l_min = [Vec3::splat(f32::INFINITY); 7];
                        let mut l_max = [Vec3::splat(f32::NEG_INFINITY); 7];
                        let mut l_e = [0.0f32; 7];
                        let mut l_cnt = [0u32; 7];
                        let mut acc_min = Vec3::splat(f32::INFINITY);
                        let mut acc_max = Vec3::splat(f32::NEG_INFINITY);
                        let mut acc_e = 0.0f32;
                        let mut acc_cnt = 0u32;
                        for p in 0..7 {
                            if bin_cnt[p] > 0 {
                                acc_min = acc_min.min(bin_min[p]);
                                acc_max = acc_max.max(bin_max[p]);
                                acc_e += bin_e[p];
                                acc_cnt += bin_cnt[p];
                            }
                            l_min[p] = acc_min;
                            l_max[p] = acc_max;
                            l_e[p] = acc_e;
                            l_cnt[p] = acc_cnt;
                        }

                        let mut r_min = Vec3::splat(f32::INFINITY);
                        let mut r_max = Vec3::splat(f32::NEG_INFINITY);
                        let mut r_e = 0.0f32;
                        let mut r_cnt = 0u32;
                        for p in (0..7).rev() {
                            if bin_cnt[p + 1] > 0 {
                                r_min = r_min.min(bin_min[p + 1]);
                                r_max = r_max.max(bin_max[p + 1]);
                                r_e += bin_e[p + 1];
                                r_cnt += bin_cnt[p + 1];
                            }
                            if l_cnt[p] > 0 && r_cnt > 0 {
                                let cost = (bbox_area(l_min[p], l_max[p]) + 1e-4) * l_e[p]
                                    + (bbox_area(r_min, r_max) + 1e-4) * r_e;
                                if cost < best_cost {
                                    best_cost = cost;
                                    best_axis = ax;
                                    best_split = cmin + (p + 1) as f32 * (span / 8.0);
                                    found_split = true;
                                }
                            }
                        }
                    }

                    let mut mid = if found_split {
                        let mut i = start;
                        let mut j = end;
                        while i < j {
                            if items[i].centroid[best_axis] < best_split {
                                i += 1;
                            } else {
                                j -= 1;
                                items.swap(i, j);
                            }
                        }
                        i
                    } else {
                        (start + end) / 2
                    };
                    if mid <= start || mid >= end {
                        mid = (start + end) / 2;
                    }

                    let left_idx = build_rec(items, start, mid, first_local, nodes);
                    let right_idx = build_rec(items, mid, end, first_local, nodes);
                    let ln = nodes[left_idx as usize];
                    let rn = nodes[right_idx as usize];
                    let (axis, theta_o, theta_e) = cone_union(
                        ln.axis, ln.theta_o, ln.theta_e,
                        rn.axis, rn.theta_o, rn.theta_e,
                    );
                    nodes[node_idx as usize] = LtNode {
                        bmin: ln.bmin.min(rn.bmin),
                        bmax: ln.bmax.max(rn.bmax),
                        energy: ln.energy + rn.energy,
                        axis,
                        theta_o,
                        theta_e,
                        child0: left_idx,
                        child1: right_idx,
                        split_idx: (first_local + mid) as u32,
                    };
                    node_idx
                }

                let pi = std::f32::consts::PI;
                let mut items: Vec<LtItem> = Vec::with_capacity(num_local);
                for l in &self.lights[first_local..] {
                    let p = Vec3::new(l.pos_type[0], l.pos_type[1], l.pos_type[2]);
                    let lt = l.pos_type[3].to_bits();
                    let (bmin, bmax) = if lt == LIGHT_RECT {
                        let t = Vec3::new(l.tangent_width[0], l.tangent_width[1], l.tangent_width[2]) * (0.5 * l.tangent_width[3].abs());
                        let b = Vec3::new(l.bitangent_height[0], l.bitangent_height[1], l.bitangent_height[2]) * (0.5 * l.bitangent_height[3].abs());
                        let ext = t.abs() + b.abs();
                        (p - ext, p + ext)
                    } else if lt == LIGHT_EMISSIVE_MESH {
                        (
                            Vec3::new(l.tangent_width[0], l.tangent_width[1], l.tangent_width[2]),
                            Vec3::new(l.bitangent_height[0], l.bitangent_height[1], l.bitangent_height[2]),
                        )
                    } else if lt == LIGHT_TRIANGLE {
                        let p1 = p + Vec3::new(l.tangent_width[0], l.tangent_width[1], l.tangent_width[2]);
                        let p2 = p + Vec3::new(l.bitangent_height[0], l.bitangent_height[1], l.bitangent_height[2]);
                        (p.min(p1).min(p2), p.max(p1).max(p2))
                    } else {
                        let r = l.tangent_width[3].abs().max(1e-3);
                        (p - Vec3::splat(r), p + Vec3::splat(r))
                    };
                    let lum = (0.2126 * l.color_area[0] + 0.7152 * l.color_area[1] + 0.0722 * l.color_area[2]).max(0.0);
                    let intensity = l.dir_intensity[3].abs();
                    let lflags = (l.extra[2] + 0.5) as u32;
                    let area_factor = if (lflags & 1) != 0 { 1.0 } else { l.color_area[3].max(1e-4) };
                    let energy = (lum * intensity * area_factor).max(1e-4);

                    let dir_v = Vec3::new(l.dir_intensity[0], l.dir_intensity[1], l.dir_intensity[2]);
                    let dir_n = if dir_v.length_squared() > 1e-6 { dir_v.normalize() } else { Vec3::Y };
                    let (axis, theta_o, theta_e) = match lt {
                        LIGHT_RECT => {
                            let spread_cos = l.extra[1];
                            let te = if spread_cos > 0.001 { spread_cos.clamp(-1.0, 1.0).acos() } else { pi * 0.5 };
                            (dir_n, 0.0, te)
                        }
                        LIGHT_DISK => (dir_n, 0.0, pi * 0.5),
                        LIGHT_SPOT => {
                            let cos_outer = l.bitangent_height[3].clamp(-1.0, 1.0);
                            (dir_n, 0.0, cos_outer.acos())
                        }
                        _ => (Vec3::Y, pi, pi), // LIGHT_SPHERE omnidirectional
                    };

                    items.push(LtItem {
                        light: *l,
                        bmin,
                        bmax,
                        centroid: 0.5 * (bmin + bmax),
                        energy,
                        axis,
                        theta_o,
                        theta_e,
                    });
                }

                let mut nodes: Vec<LtNode> = Vec::with_capacity(num_local * 2);
                let root_idx = build_rec(&mut items, 0, num_local, first_local, &mut nodes);

                // Write partitioned local lights back into self.lights before GPU upload!
                for (i, it) in items.iter().enumerate() {
                    self.lights[first_local + i] = it.light;
                }

                // Pack header (8 words) + 16 words (64B) per node
                let mut words = Vec::with_capacity(8 + nodes.len() * 16);
                words.push(2u32); // magic = 2 (Binary Light Tree BVH)
                words.push(root_idx);
                words.push(nodes.len() as u32);
                words.push(first_local as u32);
                words.push(num_local as u32);
                words.push(0u32);
                words.push(0u32);
                words.push(1u32); // valid flag

                for n in &nodes {
                    words.push(n.bmin.x.to_bits());
                    words.push(n.bmin.y.to_bits());
                    words.push(n.bmin.z.to_bits());
                    words.push(n.energy.to_bits());
                    words.push(n.bmax.x.to_bits());
                    words.push(n.bmax.y.to_bits());
                    words.push(n.bmax.z.to_bits());
                    words.push(n.child0);
                    words.push(n.axis.x.to_bits());
                    words.push(n.axis.y.to_bits());
                    words.push(n.axis.z.to_bits());
                    words.push(n.theta_o.cos().to_bits());
                    words.push(n.theta_e.cos().to_bits());
                    words.push(n.child1);
                    words.push(n.split_idx);
                    // sin(theta_o): wfLightTreeImportance bounds the cone angle with cos / sin identities, no trig
                    words.push(n.theta_o.sin().max(0.0).to_bits());
                }

                // Append O(1) direct instIdx -> lightIdx lookup table for emissive-mesh MIS (zero collisions!)
                let mut inst_to_light = vec![0xFFFF_FFFFu32; total_instances];
                let mut has_em_inst = false;
                let mut analytic_locals: Vec<u32> = Vec::new();
                for (offset, l) in self.lights[first_local..].iter().enumerate() {
                    let li = (first_local + offset) as u32;
                    let lt = l.pos_type[3].to_bits();
                    if lt == LIGHT_EMISSIVE_MESH {
                        let ii = l.extra[0].to_bits() as usize;
                        if ii < inst_to_light.len() {
                            inst_to_light[ii] = li;
                            has_em_inst = true;
                        }
                    } else if lt != LIGHT_DISTANT && lt != LIGHT_TRIANGLE {
                        analytic_locals.push(li);
                    }
                }
                if has_em_inst {
                    let tbl_off = words.len() as u32;
                    words[5] = tbl_off;
                    words[6] = inst_to_light.len() as u32;
                    words.extend_from_slice(&inst_to_light);
                }
                // Append compact list of non-emissive analytic local lights [count, idx0, idx1, ...]
                let list_off = words.len() as u32;
                words[7] = list_off;
                words.push(analytic_locals.len() as u32);
                words.extend_from_slice(&analytic_locals);
                words
            } else {
                vec![0u32; 8]
            };

            // Luna v3 M3 extension data after the tree: the portal table (absolute grid offset, 0 = none; 12 words a portal,
            // GpuPortal; camera aov_slots5[2] / [3]).
            self.portal_table_off = 0;
            if !self.portals.is_empty() {
                self.portal_table_off = grid_words.len() as u32;
                grid_words.extend_from_slice(bytemuck::cast_slice::<GpuPortal, u32>(&self.portals));
            }

            let light_data: &[GpuLight] = if self.lights.is_empty() {
                &[GpuLight::default()]
            } else {
                &self.lights
            };
            // (a lamp that moves writes its own row, the tree and the lights the tree puts elsewhere)
            self.descriptors_dirty |= put_table(&self.ctx, &mut self.light_buf, &mut self.light_held, light_data)?;
            self.descriptors_dirty |= put_table(&self.ctx, &mut self.light_grid_buf, &mut self.light_grid_held, &grid_words)?;

            self.lights_dirty = false;
            self.lit_by = Some(lit_by);
        }

        if self.svm_dirty {
            self.upload_svm()?;
        }

        if self.volumes_dirty {
            self.upload_volumes()?;
        }

        if self.pt_decals_dirty {
            self.upload_pt_decals()?;
        }

        if self.attr_bufs_dirty {
            self.rebuild_attr_buffers()?;
        }

        if self.descriptors_dirty {
            self.ctx.wait_async()?; // (the last frame's too)
            self.update_descriptors()?;
            self.descriptors_dirty = false;
        }
        Ok(())
    }

    fn update_descriptors(&self) -> Result<(), String> {
        let t = self.targets.as_ref().ok_or("No frame targets")?;
        // binding 0: the TLAS, or on a GPU without hardware RT the CWBVH scene buffer soft_rt.slang walks
        let soft = !self.ctx.supports_rt;
        let as_handles = if soft {
            [vk::AccelerationStructureKHR::null()]
        } else {
            [self.tlas.as_ref().ok_or("No TLAS")?.handle]
        };
        let mut as_write = vk::WriteDescriptorSetAccelerationStructureKHR::default()
            .acceleration_structures(&as_handles);
        let b_scene = [vk::DescriptorBufferInfo::default()
            .buffer(if soft { self.soft_scene.as_ref().ok_or("No soft scene")?.buffer } else { self.dummy_buf.buffer })
            .range(vk::WHOLE_SIZE)];
        let w_scene = if soft {
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(0).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_scene)
        } else {
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(0).descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR).descriptor_count(1).push_next(&mut as_write)
        };

        let b_inst = [vk::DescriptorBufferInfo::default().buffer(self.instance_buf.as_ref().unwrap().buffer).range(vk::WHOLE_SIZE)];
        let b_vert = [vk::DescriptorBufferInfo::default().buffer(self.vertex_buf.as_ref().unwrap().buffer).range(vk::WHOLE_SIZE)];
        let b_uv1 = [vk::DescriptorBufferInfo::default().buffer(self.uv1_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer)).range(vk::WHOLE_SIZE)];
        let b_attr_table = [vk::DescriptorBufferInfo::default().buffer(self.attr_table_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer)).range(vk::WHOLE_SIZE)];
        let b_attr_data = [vk::DescriptorBufferInfo::default().buffer(self.attr_data_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer)).range(vk::WHOLE_SIZE)];
        let b_curves = [vk::DescriptorBufferInfo::default().buffer(self.curve_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer)).range(vk::WHOLE_SIZE)];
        let b_idx  = [vk::DescriptorBufferInfo::default().buffer(self.index_buf.as_ref().unwrap().buffer).range(vk::WHOLE_SIZE)];
        let b_mat  = [vk::DescriptorBufferInfo::default().buffer(self.material_buf.as_ref().unwrap().buffer).range(vk::WHOLE_SIZE)];
        let b_lgt  = [vk::DescriptorBufferInfo::default().buffer(self.light_buf.as_ref().unwrap().buffer).range(vk::WHOLE_SIZE)];
        let b_cdf  = [vk::DescriptorBufferInfo::default().buffer(self.dome_cdf_buf.buffer).range(vk::WHOLE_SIZE)];
        let b_cam  = [vk::DescriptorBufferInfo::default().buffer(self.cam_buf.buffer).range(vk::WHOLE_SIZE)];
        let di_buf = self.di_res.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let gi_buf = self.gi_res.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let b_di   = [vk::DescriptorBufferInfo::default().buffer(di_buf).range(vk::WHOLE_SIZE)];
        let b_hash = [vk::DescriptorBufferInfo::default().buffer(self.hash_cache_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer)).range(vk::WHOLE_SIZE)];
        let b_gi   = [vk::DescriptorBufferInfo::default().buffer(gi_buf).range(vk::WHOLE_SIZE)];
        let svm_n_buf = self.svm_nodes_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let svm_d_buf = self.svm_data_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let vol_m_buf = self.volume_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let vol_v_buf = self.volume_voxel_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let b_svmn = [vk::DescriptorBufferInfo::default().buffer(svm_n_buf).range(vk::WHOLE_SIZE)];
        let b_svmd = [vk::DescriptorBufferInfo::default().buffer(svm_d_buf).range(vk::WHOLE_SIZE)];
        let b_volm = [vk::DescriptorBufferInfo::default().buffer(vol_m_buf).range(vk::WHOLE_SIZE)];
        let b_volv = [vk::DescriptorBufferInfo::default().buffer(vol_v_buf).range(vk::WHOLE_SIZE)];
        let aov_dev_buf = self.aov_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let b_aov = [vk::DescriptorBufferInfo::default().buffer(aov_dev_buf).range(vk::WHOLE_SIZE)];
        let deep_dev_buf = self.deep_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let b_deep = [vk::DescriptorBufferInfo::default().buffer(deep_dev_buf).range(vk::WHOLE_SIZE)];
        let wf_st_buf = self.wf_state_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let wf_ht_buf = self.wf_hits_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let wf_sh_buf = self.wf_shadows_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let wf_qu_buf = self.wf_queues_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let oidn_sh_buf = self.oidn_shared_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let lgrid_buf = self.light_grid_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let wf_acc_buf = self.wf_accum_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let b_wf_acc = [vk::DescriptorBufferInfo::default().buffer(wf_acc_buf).range(vk::WHOLE_SIZE)];
        // Wave 24: gWfRay (binding 35) and gWfAcc (WF_ACC_STATE_BIND), two ranges of the one state buffer
        let (b_wf_st, b_wf_acc_st) = if self.wf_state_buf.is_some() {
            let (acc_off, half) = wf_state_split(self.wf_pool_capacity as u64);
            (
                [vk::DescriptorBufferInfo::default().buffer(wf_st_buf).offset(0).range(half)],
                [vk::DescriptorBufferInfo::default().buffer(wf_st_buf).offset(acc_off).range(half)],
            )
        } else {
            (
                [vk::DescriptorBufferInfo::default().buffer(wf_st_buf).range(vk::WHOLE_SIZE)],
                [vk::DescriptorBufferInfo::default().buffer(wf_st_buf).range(vk::WHOLE_SIZE)],
            )
        };
        let b_ggx_alb = [vk::DescriptorBufferInfo::default().buffer(self.ggx_alb_buf.buffer).range(vk::WHOLE_SIZE)];
        let pt_decal_dev_buf = self.pt_decal_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        let b_pt_decals = [vk::DescriptorBufferInfo::default().buffer(pt_decal_dev_buf).range(vk::WHOLE_SIZE)];
        let b_wf_ht = [vk::DescriptorBufferInfo::default().buffer(wf_ht_buf).range(vk::WHOLE_SIZE)];
        let b_wf_sh = [vk::DescriptorBufferInfo::default().buffer(wf_sh_buf).range(vk::WHOLE_SIZE)];
        let b_wf_qu = [vk::DescriptorBufferInfo::default().buffer(wf_qu_buf).range(vk::WHOLE_SIZE)];
        let b_wf_cn = [vk::DescriptorBufferInfo::default().buffer(self.wf_counters_buf.buffer).range(vk::WHOLE_SIZE)];
        let b_oidn_sh = [vk::DescriptorBufferInfo::default().buffer(oidn_sh_buf).range(vk::WHOLE_SIZE)];
        let b_ltab = [vk::DescriptorBufferInfo::default().buffer(self.light_tables_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer)).range(vk::WHOLE_SIZE)];
        let b_lgrid = [vk::DescriptorBufferInfo::default().buffer(lgrid_buf).range(vk::WHOLE_SIZE)];
        let b_guide_params = [vk::DescriptorBufferInfo::default().buffer(self.guide_params_buf.buffer).range(vk::WHOLE_SIZE)];
        let b_tex_fb = [vk::DescriptorBufferInfo::default()
            .buffer(self.tex_feedback_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer))
            .range(vk::WHOLE_SIZE)];
        let b_tex_res = [vk::DescriptorBufferInfo::default()
            .buffer(self.tex_residency_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer))
            .range(vk::WHOLE_SIZE)];
        let b_nvdb = [vk::DescriptorBufferInfo::default()
            .buffer(self.nvdb_buf.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer))
            .range(vk::WHOLE_SIZE)];
        let cv_buf = |b: &Option<GpuBuffer>| {
            [vk::DescriptorBufferInfo::default()
                .buffer(b.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer))
                .range(vk::WHOLE_SIZE)]
        };
        let b_cv_photons = cv_buf(&self.caustic_photons_buf);
        let b_cv_heads = cv_buf(&self.caustic_heads_buf);
        let b_cv_counters = cv_buf(&self.caustic_counters_buf);
        let b_cv_cdf = cv_buf(&self.caustic_light_cdf_buf);
        let b_caustic_params = [vk::DescriptorBufferInfo::default().buffer(self.caustic_params_buf.buffer).range(vk::WHOLE_SIZE)];
        let guide_buf = |b: &Option<GpuBuffer>| {
            [vk::DescriptorBufferInfo::default().buffer(b.as_ref().map_or(self.dummy_buf.buffer, |g| g.buffer)).range(vk::WHOLE_SIZE)]
        };
        let b_guide_cells = guide_buf(&self.guide_cells_buf);
        let b_guide_stats = guide_buf(&self.guide_stats_buf);
        let b_guide_accum = guide_buf(&self.guide_accum_buf);
        let b_guide_samples = guide_buf(&self.guide_samples_buf);
        let b_guide_count = guide_buf(&self.guide_count_buf);
        let b_spectral = guide_buf(&self.spectral_table_buf);
        let b_shadow_spec = guide_buf(&self.wf_shadow_spec_buf);

        let dome_view = self.dome_tex.as_ref().map_or(self.fallback_tex.image.view, |d| d.image.view);
        let i_dome = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(dome_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];

        let mut bindless_infos: Vec<vk::DescriptorImageInfo> = Vec::with_capacity(self.textures.len().max(1));
        if self.textures.is_empty() {
            bindless_infos.push(
                vk::DescriptorImageInfo::default()
                    .sampler(self.sampler)
                    .image_view(self.fallback_tex.image.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            );
        } else {
            for (i, tex) in self.textures.iter().enumerate() {
                // Slice B: a streamed texture's path-tracer view is its sparse image (the raster keeps the preview)
                let view = self
                    .sparse_tex
                    .get(&(i as u32))
                    .and_then(|s| self.sparse_pool.as_ref()?.image(s.id))
                    .map_or(tex.image.view, |img| img.view);
                bindless_infos.push(
                    vk::DescriptorImageInfo::default()
                        .sampler(self.sampler)
                        .image_view(view)
                        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
                );
            }
        }

        let simg = |img: &GpuImage| {
            [vk::DescriptorImageInfo::default()
                .image_view(img.view)
                .image_layout(vk::ImageLayout::GENERAL)]
        };
        // no shader reads one while it is missing (each frame makes its own first: ensure_images)
        let at = |i: Img| simg(t.get(i).unwrap_or(&self.dummy_storage_img));
        let i10 = at(Img::Accum);
        let i11 = simg(&t.out_color);
        let i12 = simg(&t.out_depth);
        let i13 = at(Img::Albedo);
        let i14 = at(Img::Normal);
        let i15 = at(Img::PosObj);
        let i16 = at(Img::Motion);
        let i17 = at(Img::PrevNormDepth);
        let i20 = at(Img::DiffRaw);
        let i21 = at(Img::SpecRaw);
        let i22 = at(Img::DiffHist);
        let i23 = at(Img::SpecHist);
        let i24 = at(Img::Moments);
        let i25 = at(Img::ScratchA);
        let i26 = at(Img::ScratchB);
        let i_taa_a = at(Img::TaaA);
        let i_taa_b = at(Img::TaaB);
        let i_gbuf_extra = at(Img::Extra);

        let w_buf = |binding: u32, ty: vk::DescriptorType, info: &'static [vk::DescriptorBufferInfo]| {
            vk::WriteDescriptorSet::default()
                .dst_set(self.desc_set)
                .dst_binding(binding)
                .descriptor_type(ty)
                .buffer_info(info)
        };
        let _ = w_buf; // lifetime helper avoided below

        let writes = [
            w_scene,
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_inst),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_vert),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_idx),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(4).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_mat),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(5).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_lgt),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(6).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&i_dome),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(7).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_cdf),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(8).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&b_cam),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(9).descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&bindless_infos),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(10).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i10),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(11).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i11),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(12).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i12),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(13).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i13),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(14).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i14),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(15).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i15),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(16).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i16),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(17).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i17),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(18).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_di),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(19).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_ltab),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(20).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i20),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(21).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i21),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(22).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i22),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(23).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i23),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(24).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i24),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(25).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i25),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(26).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i26),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(27).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_hash),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(29).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_gi),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(30).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_svmn),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(31).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_svmd),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(32).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_volm),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(33).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_volv),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(34).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_aov),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(35).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_wf_st),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(36).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_wf_ht),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(37).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_wf_sh),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(38).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_wf_qu),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(39).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_wf_cn),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(40).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_oidn_sh),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(41).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_lgrid),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(42).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_wf_acc),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(43).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&b_guide_params),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(44).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_guide_cells),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(45).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_guide_stats),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(46).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_guide_accum),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(47).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_guide_samples),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(48).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_guide_count),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(49).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_aov),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(50).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_uv1),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(51).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_deep),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(CAUSTIC_BIND_PARAMS).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&b_caustic_params),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(TEX_FEEDBACK_BIND).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_tex_fb),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(TEX_RESIDENCY_BIND).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_tex_res),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(CURVE_SEG_BIND).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_curves),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(NVDB_BIND).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_nvdb),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(CAUSTIC_BIND_PHOTONS).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_cv_photons),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(CAUSTIC_BIND_HEADS).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_cv_heads),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(CAUSTIC_BIND_COUNTERS).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_cv_counters),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(CAUSTIC_BIND_LIGHT_CDF).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_cv_cdf),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(GGX_ALB_BIND).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_ggx_alb),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(SPECTRAL_BIND).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_spectral),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(WF_SHADOW_SPEC_BIND).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_shadow_spec),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(WF_ACC_STATE_BIND).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_wf_acc_st),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(PT_DECALS_BIND).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_pt_decals),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(VP_TAA_BIND_A).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i_taa_a),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(VP_TAA_BIND_B).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i_taa_b),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(VP_GBUF_EXTRA_BIND).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&i_gbuf_extra),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(ATTR_TABLE_BIND).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_attr_table),
            vk::WriteDescriptorSet::default().dst_set(self.desc_set).dst_binding(ATTR_DATA_BIND).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&b_attr_data),
        ];

        unsafe {
            self.ctx.device.update_descriptor_sets(&writes, &[]);
        }
        Ok(())
    }

    pub fn build_camera_uniforms(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        spp: u32,
        max_bounces: u32,
        white_furnace: bool,
        interactive: bool,
        reset_accum: bool,
    ) -> CameraUniforms {
        // Convert OpenGL [-1, 1] NDC Z projection to Vulkan [0, 1] NDC Z cleanly if needed,
        // or invert directly: note generateCameraRay unprojects ndc.z in [0, 1].
        // Standard GL proj maps z_near -> -1, z_far -> +1; remap row2: z_vk = 0.5*z_gl + 0.5*w
        let remap = Mat4::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.5, 0.0),
            Vec4::new(0.0, 0.0, 0.5, 1.0),
        );
        let proj_vk = remap * proj_mat;
        self.line_inv_proj = proj_vk.inverse().to_cols_array_2d();
        let view_proj = proj_vk * view_mat;
        let inv_view_proj = view_proj.inverse();
        let inv_view = view_mat.inverse();

        // Detect camera motion to reset accumulation automatically
        let mut sig = [0.0f32; 32];
        sig[0..16].copy_from_slice(&view_mat.to_cols_array());
        sig[16..32].copy_from_slice(&proj_mat.to_cols_array());
        let moved = sig
            .iter()
            .zip(self.last_camera_sig.iter())
            .any(|(a, b)| (a - b).abs() > 1e-5);
        if (moved && !self.lock_accum) || reset_accum {
            self.accum_index = 0;
            self.last_camera_sig = sig;
        }

        let eye = inv_view.col(3).truncate();
        let right = inv_view.col(0).truncate().normalize_or_zero();
        let up = inv_view.col(1).truncate().normalize_or_zero();
        let forward = (-inv_view.col(2).truncate()).normalize_or_zero();
        let is_ortho = (proj_mat.w_axis.w - 1.0).abs() < 1e-4 && proj_mat.z_axis.w.abs() < 1e-4;

        let mut flags = 0u32;
        if white_furnace { flags |= 1; }
        if self.dome_tex.is_some() { flags |= 2; }
        if interactive { flags |= 4; }
        if is_ortho { flags |= 8; }
        if self.ws_acescg_active && !white_furnace && !interactive { flags |= 16; }
        if self.full_indirect_detail && !interactive { flags |= 32; }
        if self.spectral_active && !interactive { flags |= 64; }

        let prev_vp = self.prev_view_proj;
        self.prev_view_proj = view_proj;

        CameraUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            view_mat: view_mat.to_cols_array_2d(),
            proj_mat: proj_vk.to_cols_array_2d(),
            cam_pos_near: [eye.x, eye.y, eye.z, 0.01],
            // w: Wave 15 ray-cone pixel scale (wavefront wfPrimaryCone): max(1 / sqrt(spp), 1 / 8), pbrt-v4's
            // camera ray-differential scale. Jittered samples integrate the pixel themselves; a full-pixel mip per
            // sample under the pixel filter blurred every texture ~1-2 mips past Cycles (full-res texels).
            cam_right_fov: [right.x, right.y, right.z, tex_cone_pixel_scale(self.tex_cone_spp)],
            cam_up_aspect: [up.x, up.y, up.z, if interactive { 0.0 } else { self.aperture_radius }],
            cam_forward_focus: [forward.x, forward.y, forward.z, self.focus_distance],
            dome_color_intensity: [self.dome_color[0], self.dome_color[1], self.dome_color[2], self.dome_intensity],
            dome_params: [
                self.dome_rot_rad,
                if self.dome_visible { 1.0 } else { 0.0 },
                self.dome_w as f32,
                self.dome_h as f32,
            ],
            frame_params: [width, height, self.frame_index, self.accum_index],
            scene_params: [self.lights.len() as u32, max_bounces, flags, spp],
            ortho_params: [
                self.gi_parity as f32,
                // 1.0 while an instance moved since the last rendered frame: temporal passes shorten history
                if self.meshes.values().any(mesh_has_motion) { 1.0 } else { 0.0 },
                // the clamps arrive already in Luna's radiance units: the host (hydra.cpp, as for Cycles) scales
                // the picture clamps by the EV gain once; scaling here again clamped at gain^2 x the picture value
                self.clamp_indirect,
                self.clamp_direct,
            ],
            lens_params: [
                self.aperture_blades as f32,
                self.aperture_rotation,
                self.aperture_ratio,
                if interactive { 0.0 } else { self.filter_width },
            ],
            pano_params: [
                if interactive { -1.0 } else { self.pano_type as f32 },
                self.fisheye_fov,
                self.fisheye_lens,
                self.ev_gain,
            ],
            fog_params0: [
                self.fog_color[0],
                self.fog_color[1],
                self.fog_color[2],
                if white_furnace { 0.0 } else { self.fog_density },
            ],
            fog_params1: [
                self.fog_height,
                self.fog_anisotropy,
                if white_furnace { 0.0 } else { self.volumes.len() as f32 },
                self.pixel_filter as f32,
            ],
            aov_slots0: [self.aov_slots[0], self.aov_slots[1], self.aov_slots[2], self.aov_slots[3]],
            aov_slots1: [self.aov_slots[4], self.aov_slots[5], self.aov_slots[6], self.aov_slots[7]],
            aov_slots2: [self.aov_slots[8], self.aov_slots[9], self.aov_slots[10], self.aov_slots[11]],
            aov_slots3: [self.aov_slots[12], self.aov_slots[13], self.aov_slots[14], self.aov_slots[15]],
            aov_flags: [
                (if self.cast_shadows { 1 } else { 0 })
                    | (if self.transparent_bg && !interactive { 2 } else { 0 })
                    | (if self.all_opaque_scene { 4 } else { 0 })
                    | (if !interactive && self.aov_slot_count > 0 && !white_furnace { 8 } else { 0 })
                    | (if !interactive && self.dlss_rr_active && !white_furnace { 16 } else { 0 })
                    | (if self.lock_accum { 32 } else { 0 })
                    | (if !interactive && self.deep_samples && self.deep_buf.is_some() && !white_furnace { 64 } else { 0 })
                    // Wave 8: caustics off (no MNEE / photons): smooth solid glass casts a transparent shadow
                    | (if !self.caustics { 128 } else { 0 })
                    // M5-A XPU sample base (wavefront wfXpuSampleBase); DLSS-RR frames keep their own indexing
                    | (if !interactive && !self.dlss_rr_active { xpu_sample_base_bits(self.xpu_sample_base) } else { 0 }),
                self.aov_slots[16],
                self.dlss_jitter[0].to_bits(),
                self.dlss_jitter[1].to_bits(),
            ],
            aov_slots4: [self.aov_slots[17], self.aov_slots[18], self.aov_slots[19], self.aov_slots[20]],
            aov_slots5: [
                self.aov_slots[21],
                self.dome_light_group,
                self.portal_table_off,
                if self.portal_table_off != 0 { self.portals.len() as u32 } else { 0 },
            ],
            clip_params: {
                let (near, far) = camera_clip_range(&proj_mat, is_ortho);
                // z: the path tracer's projected decal count (decal_pt.slang ptDecalCount; exact in f32)
                [near, (far - near).min(1e20), self.pt_decal_count as f32, 0.0]
            },
        }
    }

    pub fn camera_sig_moved(&self, view_mat: Mat4, proj_mat: Mat4) -> bool {
        let mut sig = [0.0f32; 32];
        sig[0..16].copy_from_slice(&view_mat.to_cols_array());
        sig[16..32].copy_from_slice(&proj_mat.to_cols_array());
        sig.iter()
            .zip(self.last_camera_sig.iter())
            .any(|(a, b)| (a - b).abs() > 1e-5)
    }

    pub fn render_pathtrace(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        spp: u32,
        max_bounces: u32,
        white_furnace: bool,
        reset_accum: bool,
    ) -> Result<(), String> {
        self.render_pathtrace_impl(
            width,
            height,
            view_mat,
            proj_mat,
            spp,
            max_bounces,
            white_furnace,
            reset_accum,
            false,
        )?;
        // once per frame, not per impl call: DLSS-RR's warm-up runs the impl several times for one frame
        self.end_frame_motion();
        Ok(())
    }

    pub fn render_pathtrace_impl(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        spp: u32,
        max_bounces: u32,
        white_furnace: bool,
        reset_accum: bool,
        async_gl: bool,
    ) -> Result<(), String> {
        self.require_rt()?;
        self.drop_paused();
        self.last_timings = RtFrameTimings::default();
        self.xpu_deep_merged = None;
        // the live viewport's DLSS Quality trace: a smaller width x height into the top left of its full-size targets
        // (the GL interop images keep their size; DLSS reads the subrect)
        match self.viewport_trace_targets {
            Some((tw, th)) if width <= tw && height <= th => self.ensure_targets(tw, th)?,
            _ => self.ensure_targets(width, height)?,
        }
        // (made anew: no mean to go on from)
        let reset_accum = self.ensure_images(TRACED)? || reset_accum;
        self.ensure_aov_buf(width, height)?;
        self.all_opaque_scene = self.meshes.values().all(|m| m.opaque && (m.object_id & 0xC000_0000) == 0)
            && self.materials.iter().all(|m| {
                m.base_color_alpha[3] >= 0.999
                    && m.coat_params[3] < 0.05
                    && m.tex_ids1[1] == TEX_NONE
                    && (m.tex_ids1[2] & 8) == 0
            });
        let t_prof0 = std::time::Instant::now();
        let was_scene_dirty = self.scene_dirty;
        let was_tlas_dirty = self.tlas_dirty;
        let was_mat_dirty = self.materials_dirty;
        let was_light_dirty = self.lights_dirty;
        self.rebuild_scene_if_dirty()?;
        if std::env::var_os("ROSTRUM_RT_PROFILE").is_some() {
            eprintln!(
                "[rostrum-rt-prof] rebuild={:.2}ms (scene={} tlas={} mat={} light={})",
                t_prof0.elapsed().as_secs_f64() * 1000.0,
                was_scene_dirty,
                was_tlas_dirty,
                was_mat_dirty,
                was_light_dirty,
            );
        }

        // Every path-traced frame runs on the wavefront: finals, AOVs, volumes, the live viewport's refinement
        // frames and the white-furnace test. A live-viewport frame that asked for an async GL signal waits for the
        // compositor's release, renders synchronously, then signals the compositor itself (one signal per frame).
        let need_aovs = self.aov_slot_count > 0 && !white_furnace;
        let has_volumes = !white_furnace && !self.volumes.is_empty();
        let async_ok = async_gl && self.sem_ready.is_some();
        self.ctx.wait_async()?;
        // the accumulation continues from its own means, never from what the viewport showed over them (a held
        // denoised picture, the Line Style): put back here before the trace reads them (keep_accumulation)
        self.line_pt_drawn = false;
        if reset_accum {
            self.display_over_accum = false; // a new accumulation: nothing to continue from
        } else {
            self.restore_accumulation()?;
        }

        let total_spp = spp.max(1);
        let full_px_u64 = (width as u64) * (height as u64);
        if full_px_u64 >= 1920 * 1080 && !self.vp_quiet {
            eprintln!(
                "[rostrum-rt] render_pathtrace {}x{} {}spp | aov={} volumes={} free={} MB",
                width,
                height,
                total_spp,
                need_aovs,
                has_volumes,
                self.ctx.vram_free_headroom() / (1024 * 1024),
            );
        }

        self.wf_white_furnace = white_furnace;
        let res = self.render_wavefront_sliced(width, height, view_mat, proj_mat, total_spp, max_bounces, reset_accum);
        self.wf_white_furnace = false;
        res?;
        if async_ok {
            // exactly one ready-signal per frame for the GL compositor (this frame ran synchronously)
            let sig_sem = self.ready_sem_for_signal()?;
            self.ctx.submit_async(None, sig_sem, |_| {})?;
            self.sem_ready_out = sig_sem.is_some();
        }
        Ok(())
    }

    /// After a rendered frame: the transforms it drew become the previous transforms. If anything moved, the
    /// next frame rewrites gInstances with prev = current (unless the host moves it again first), so an object
    /// that stopped has zero motion again instead of its last drag step's motion vectors forever.
    fn end_frame_motion(&mut self) {
        if commit_rendered_transforms(self.meshes.values_mut()) {
            self.instances_dirty = true;
        }
    }

    fn maybe_refresh_descriptors(&mut self) {
        if self.targets.is_some()
            && self.tlas.is_some()
            && self.vertex_buf.is_some()
            && self.material_buf.is_some()
            && self.light_buf.is_some()
        {
            let _ = self.update_descriptors();
        } else {
            self.descriptors_dirty = true;
        }
    }

    fn free_caustic_photon_buffers(&mut self) {
        self.caustic_round = None;
        for b in [
            self.caustic_photons_buf.take(),
            self.caustic_heads_buf.take(),
            self.caustic_counters_buf.take(),
            self.caustic_light_cdf_buf.take(),
        ]
        .into_iter()
        .flatten()
        {
            b.destroy(&self.ctx);
        }
    }

    /// Luna M5 Slice D: one caustic photon pass before the wavefront loop (caustics_vcm.slang part B). Photons leave
    /// the point-like lights only (spot / sphere of radius <= 1 mm, distant): the path tracer can never reach a
    /// light-specular-diffuse path to a delta light, so the photon map adds exactly the missing light and never
    /// counts a path the BSDF sampling also finds (area lights stay with the path tracer). Refraction-only chains
    /// of <= 4 vertices are the shadow stage's chain MNEE's (CV_FLAG_MNEE_PARTITION); photons store the rest
    /// (reflections, mirrors, thin walls). csWfShade gathers at the first rough surface of a camera path
    /// (evalCausticPhotonGather). Off (CvParams counts zeroed, buffers freed) without caustic geometry or lights.
    fn caustic_photon_pass(
        &mut self,
        has_caustic_geometry: bool,
        reset_accum: bool,
        aabb: [f32; 6],
        sms_on: bool,
    ) -> Result<(), String> {
        let cdf = if has_caustic_geometry { photon_light_cdf(&self.lights) } else { None };
        let Some(cdf) = cdf else {
            if self.caustic_photons_buf.is_some() {
                let _ = self.ctx.wait_in_flight();
                self.free_caustic_photon_buffers();
                self.descriptors_dirty = true;
            }
            unsafe { std::ptr::write_bytes(self.caustic_params_buf.mapped, 0, CAUSTIC_PARAMS_BYTES as usize) };
            self.caustic_round = None;
            if self.descriptors_dirty {
                self.maybe_refresh_descriptors();
            }
            return Ok(());
        };
        let dev = vk::BufferUsageFlags::STORAGE_BUFFER;
        let mut fresh = false;
        let capacity = caustic_photon_capacity(self.ctx.total_vram_bytes, self.ctx.max_storage_buffer_range);
        let per_pass = caustic_photons_per_pass(capacity);
        if self.caustic_photons_buf.is_none() {
            let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
            self.caustic_photons_buf = Some(GpuBuffer::new(&self.ctx, capacity as u64 * 32, dev, local, false)?);
            self.caustic_heads_buf = Some(GpuBuffer::new(&self.ctx, capacity as u64 * 4, dev, local, false)?);
            self.caustic_counters_buf = Some(GpuBuffer::new(&self.ctx, CAUSTIC_COUNTERS_BYTES, dev, local, false)?);
            fresh = true;
        }
        // the light CDF is tiny: host-visible, rewritten every pass (lights change without a scene flag here)
        let cdf_bytes = (cdf.len() * 4) as u64;
        if self.caustic_light_cdf_buf.as_ref().map_or(true, |b| b.size < cdf_bytes) {
            let _ = self.ctx.wait_in_flight();
            if let Some(b) = self.caustic_light_cdf_buf.take() {
                b.destroy(&self.ctx);
            }
            let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            self.caustic_light_cdf_buf = Some(GpuBuffer::new(&self.ctx, cdf_bytes, dev, host, false)?);
            fresh = true;
        }
        self.caustic_light_cdf_buf.as_ref().unwrap().write_mapped(bytemuck::cast_slice(&cdf));
        if fresh {
            self.descriptors_dirty = true;
        }
        if self.descriptors_dirty {
            self.maybe_refresh_descriptors();
        }
        if reset_accum {
            self.caustic_pass_index = 0;
        }
        let center = [(aabb[0] + aabb[3]) * 0.5, (aabb[1] + aabb[4]) * 0.5, (aabb[2] + aabb[5]) * 0.5];
        let ext = [aabb[3] - aabb[0], aabb[4] - aabb[1], aabb[5] - aabb[2]];
        let radius = (0.5 * (ext[0] * ext[0] + ext[1] * ext[1] + ext[2] * ext[2]).sqrt()).max(1e-3);
        let r0 = radius * CAUSTIC_RADIUS_FRACTION;
        let r = caustic_progressive_radius(r0, self.caustic_pass_index, 0.7);
        let num_lights = self.lights.len() as u32;
        // CvParams (caustics_vcm.slang): sceneCenterRadius, gather (r, cell 0 = 2r, cosMin 0 = default, w unused: the
        // smooth bound is common.slang LUNA_SPEC_ROUGH_MAX), mnee (0 = defaults), counts, control (flags, frame seed,
        // depth / visits 0 = defaults)
        let mut params = [0u32; 20];
        params[0] = center[0].to_bits();
        params[1] = center[1].to_bits();
        params[2] = center[2].to_bits();
        params[3] = radius.to_bits();
        params[4] = r.to_bits();
        params[12] = per_pass;
        params[13] = capacity;
        params[14] = capacity - 1; // the head table: one head per photon, a power of two
        params[15] = num_lights;
        // with SMS the shadow stage sums the refraction chains and, for these point-like lights, the mirror ones
        params[16] = (if sms_on { crate::sms::CV_FLAG_SMS } else { CV_FLAG_MNEE_PARTITION }) | CV_FLAG_LIGHT_CDF;
        params[17] = self.frame_index.wrapping_add(self.caustic_pass_index.wrapping_mul(0x9E37_79B9));
        self.caustic_params_buf.write_mapped(bytemuck::cast_slice(&params[..]));
        self.caustic_round = Some((params, r0));
        let clear = self.extra_pipe("caustic_photon_clear")?;
        let trace = self.extra_pipe("caustic_photon_trace")?;
        let (layout, set) = (self.pipe_layout, self.desc_set);
        let ctx = &self.ctx;
        ctx.submit_one_shot(|cmd| unsafe {
            let barrier = |cmd: vk::CommandBuffer| {
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
                ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            };
            ctx.device.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
            ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, clear);
            caustic_dispatch(&ctx.device, cmd, capacity);
            barrier(cmd);
            ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, trace);
            caustic_dispatch(&ctx.device, cmd, per_pass);
            // the wavefront's shade kernels (later submissions) read the map
            barrier(cmd);
        })?;
        self.caustic_pass_index = self.caustic_pass_index.wrapping_add(1);
        Ok(())
    }

    /// LUNA-NEXT rank 8: SMS runs in finals (a live-viewport frame keeps chain MNEE's single solve, as fast as
    /// before) unless ROSTRUM_RT_SMS=0.
    fn sms_enabled(&self) -> bool {
        !self.wf_interactive && std::env::var("ROSTRUM_RT_SMS").map(|v| v.trim() != "0").unwrap_or(true)
    }

    /// LUNA-NEXT rank 8: CvParams.sms + smsCasters (sms.rs): a bounding sphere per placed caustic-glass mesh, then per
    /// placed smooth mirror (merged down to SMS_MAX_CASTERS together) for the shadow stage's manifold-walk seeds.
    /// Zero words (SMS off, chain MNEE as before) without the MNEE queue or when sms_enabled says no.
    /// ROSTRUM_RT_SMS_TRIALS caps the Bernoulli trials (default 64), ROSTRUM_RT_SMS_CAP the result (default none).
    fn sms_caster_words(&self, mnee_q: bool) -> [u32; crate::sms::SMS_WORDS] {
        let mut glass: Vec<[f32; 4]> = Vec::new();
        let mut mirrors: Vec<[f32; 4]> = Vec::new();
        let mut dispersive = false;
        if mnee_q && self.sms_enabled() {
            for (key, m) in &self.meshes {
                if m.transforms.is_empty() || (m.ray_mask & 2) == 0 {
                    continue;
                }
                let Some(mat) = self.materials.get(m.material_id as usize) else { continue };
                let is_glass = crate::sms::is_caustic_glass(mat);
                if !is_glass && !crate::sms::is_sms_mirror(mat) {
                    continue;
                }
                let Some(&(_, a)) = self.mesh_local_aabb.get(key) else { continue };
                let placed = m.transforms.iter().filter_map(|t| crate::sms::sphere_of_aabb(a, t));
                if is_glass {
                    dispersive |= crate::sms::disperses(mat);
                    glass.extend(placed);
                } else {
                    mirrors.extend(placed);
                }
            }
        }
        let (glass, mirrors) = crate::sms::allot(glass, mirrors);
        let env_num = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<f32>().ok());
        let trials = env_num("ROSTRUM_RT_SMS_TRIALS").map_or(0, |t| t.max(1.0) as u32);
        let cap = env_num("ROSTRUM_RT_SMS_CAP").unwrap_or(0.0);
        crate::sms::sms_words(&glass, &mirrors, trials, cap, dispersive)
    }

    /// CvParams.sms + smsCasters into the host-visible params buffer, after the photon map's five vectors.
    fn write_sms_words(&mut self, words: &[u32; crate::sms::SMS_WORDS]) {
        let bytes: &[u8] = bytemuck::cast_slice(&words[..]);
        debug_assert!((crate::sms::SMS_PARAMS_OFFSET + bytes.len()) as u64 <= self.caustic_params_buf.size);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.caustic_params_buf.mapped.add(crate::sms::SMS_PARAMS_OFFSET),
                bytes.len(),
            );
        }
    }

    fn free_wf_buffers(&mut self) {
        self.drop_paused();
        if self.wf_state_buf.is_none()
            && self.wf_hits_buf.is_none()
            && self.wf_shadows_buf.is_none()
            && self.wf_shadow_spec_buf.is_none()
            && self.wf_queues_buf.is_none()
            && self.wf_accum_buf.is_none()
        {
            return;
        }
        let _ = self.ctx.wait_in_flight();
        if let Some(b) = self.wf_state_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.wf_hits_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.wf_shadows_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.wf_shadow_spec_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.wf_queues_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.wf_accum_buf.take() { b.destroy(&self.ctx); }
        self.wf_pool_capacity = 0;
        self.wf_shadow_cap = 0;
        self.wf_frame_px = 0;
        self.maybe_refresh_descriptors();
    }

    fn free_di_buffers(&mut self) {
        if self.di_res.is_none() {
            return;
        }
        let _ = self.ctx.wait_in_flight();
        if let Some(b) = self.di_res.take() { b.destroy(&self.ctx); }
        self.di_px_capacity = 0;
        self.maybe_refresh_descriptors();
    }

    fn free_gi_buffers(&mut self) {
        if self.gi_res.is_none() {
            return;
        }
        let _ = self.ctx.wait_in_flight();
        if let Some(b) = self.gi_res.take() { b.destroy(&self.ctx); }
        self.gi_px_capacity = 0;
        self.maybe_refresh_descriptors();
    }

    /// The frame images `set` (frame_images.rs) for a frame of the path tracer or the live view; true when one was made
    /// (it holds nothing yet, and the descriptor set is due).
    fn ensure_images(&mut self, set: &[Img]) -> Result<bool, String> {
        self.raster_pictures = 0;
        let mut made = self.targets.as_mut().ok_or("No frame targets")?.ensure(&self.ctx, set);
        if made.is_err() && self.sizes.by().is_some() {
            self.give_up_sizes();
            made = self.targets.as_mut().ok_or("No frame targets")?.ensure(&self.ctx, set);
        }
        let made = made?;
        self.descriptors_dirty |= made;
        Ok(made)
    }

    /// Frees the frame images not in `set`.
    fn keep_images(&mut self, set: &[Img]) {
        if !self.targets.as_ref().is_some_and(|t| t.has_beyond(set)) {
            return;
        }
        let _ = self.ctx.wait_in_flight();
        if let Some(t) = self.targets.as_mut() {
            t.keep_only(&self.ctx, set);
        }
        self.maybe_refresh_descriptors();
    }

    /// The still view's clean picture is shown: what only a moving one writes goes where memory is short (or nobody said the
    /// view's size). Else it stays for the next move, which would make it again.
    fn trim_held_still(&mut self) {
        if self.sizes.full().is_none() || self.ctx.vram_free_headroom() < self.ctx.vram_safety_reserve() {
            self.keep_images(HELD_STILL);
        }
    }

    /// Everything only the Rendered view and the path tracer draw with, but the scene's own (its BLASes, its sky): their
    /// images, path pool, reservoirs, denoiser planes, guiding table and photons. Made again on first use. The caller has
    /// waited for the last frame.
    fn free_rendered(&mut self) {
        self.leave_viewport_dlss();
        self.drop_size_by();
        self.keep_images(&[]);
        if let Some(t) = self.targets.as_mut() {
            t.drop_readbacks(&self.ctx);
        }
        self.free_oidn_shared_buf();
        self.free_wf_buffers();
        self.free_di_buffers();
        self.free_gi_buffers();
        self.free_guide_buffers();
        self.put_oidn_by();
        if self.caustic_photons_buf.is_some() || self.idle_dn_buf.is_some() || self.accum_keep.is_some() || self.hash_cache_buf.is_some() {
            let _ = self.ctx.wait_in_flight();
            if let Some(b) = self.hash_cache_buf.take() {
                b.destroy(&self.ctx);
            }
            self.free_caustic_photon_buffers();
            if let Some(b) = self.idle_dn_buf.take() {
                b.destroy(&self.ctx);
            }
            if let Some(k) = self.accum_keep.take() {
                k.destroy(&self.ctx);
            }
            self.maybe_refresh_descriptors();
        }
        self.display_over_accum = false;
        self.idle_dn_samples = 0;
        self.accum_index = 0;
        self.still_frames = 0;
    }

    /// The view left Rendered: its denoiser stays for `RENDERED_KEPT` more, for a view that comes back, then goes; at once
    /// when the card is short of memory. Coming back later makes it anew beside the first pictures (`prewarm_oidn`).
    fn put_oidn_by(&mut self) {
        self.settle_oidn();
        let Some(oidn) = self.oidn.take() else { return };
        self.oidn_tried = false;
        let short = self.ctx.vram_free_headroom() < self.ctx.vram_safety_reserve();
        let keep = if short { std::time::Duration::ZERO } else { RENDERED_KEPT };
        self.oidn_by = Some(crate::put_by::PutBy::new(oidn, keep, || {
            if perf_info_on() {
                eprintln!("perf-info 3d mem at=denoiser-gone in=process private={}", crate::kernel_helper::os::private_bytes() >> 20);
            }
        }));
    }

    /// The view has been out of Rendered for `RENDERED_KEPT`: the ray tracing structures go too. The first picture back
    /// builds them from the buffers that stay (`perf-info 3d rt.blas`: 44 ms for a clay, 179 ms for a furry character).
    fn let_structures_go(&mut self) -> Result<(), String> {
        let left = self.rendered_at.is_some_and(|t| t.elapsed() >= RENDERED_KEPT);
        if !left || self.lock_accum || !self.ctx.supports_rt || self.tlas.is_none() {
            return Ok(());
        }
        self.rendered_at = None;
        self.ctx.wait_in_flight()?;
        self.drop_tlas();
        if let Some(t) = self.tlas_kept.take() {
            t.destroy(&self.ctx);
        }
        self.shelve_blases();
        for (_, k) in self.kept_blases.drain() {
            k.destroy(&self.ctx);
        }
        self.accel_pending = true;
        self.say_process("rendered-gone");
        Ok(())
    }

    /// One line: what the process holds by itself, what of the card, and what of that is this renderer's (`held_bytes`):
    /// said when Rendered is entered, as it goes on, and when it is left, so each step's cost can be read off.
    fn say_process(&self, at: &str) {
        if !perf_info_on() {
            return;
        }
        let held = self.held_bytes();
        let ours: u64 = held.iter().map(|h| h.1).sum();
        let parts: Vec<String> =
            held.iter().filter(|(_, b)| *b >= 4 << 20).map(|(n, b)| format!("{}={}", n.replace(", ", ",").replace(' ', "-"), b >> 20)).collect();
        eprintln!(
            "perf-info 3d mem at={at} in=process private={} card={} ours={} denoiser={} pictures={} {}",
            crate::kernel_helper::os::private_bytes() >> 20,
            self.ctx.query_vram_budget().1 >> 20,
            ours >> 20,
            i32::from(self.oidn.is_some()),
            self.traced_pictures,
            parts.join(" ")
        );
    }

    /// A Rendered picture was drawn: the first, and then each doubling, says what is held.
    fn count_traced_picture(&mut self) {
        self.rendered_at = Some(std::time::Instant::now());
        self.traced_pictures += 1;
        if self.traced_pictures.is_power_of_two() {
            self.say_process("rendered");
        }
    }

    /// Counts a picture drawn without shadow maps; at the eighth in a row Material's go.
    fn count_unshadowed(&mut self) -> Result<(), String> {
        self.unshadowed_pictures = self.unshadowed_pictures.saturating_add(1);
        if self.unshadowed_pictures != UNSHADOWED_PICTURES_LET_GO {
            return Ok(());
        }
        self.ctx.wait_async()?;
        match self.raster.as_mut() {
            Some(r) => r.release_shadows(&self.ctx),
            None => Ok(()),
        }
    }

    /// What this renderer holds on the card, by what it is for, in bytes. Not the driver's own, nor the denoiser's.
    pub fn held_bytes(&self) -> Vec<(&'static str, u64)> {
        let sum = |bufs: &[&Option<GpuBuffer>]| bufs.iter().copied().flatten().map(|b| b.size).sum::<u64>();
        let blas = |b: &Blas| b.buffer.size + b.update_scratch.as_ref().map_or(0, |s| s.size);
        let tlas = |t: &Tlas| t.buffer.size + t.inst_buf.size + t.scratch_buf.size;
        let (raster, shadows) = self.raster.as_ref().map_or((0, 0), |r| r.held_bytes());
        vec![
            ("meshes", sum(&[&self.vertex_buf, &self.uv1_buf, &self.index_buf, &self.attr_table_buf, &self.attr_data_buf])),
            ("strands", sum(&[&self.curve_buf])),
            ("clay strokes", self.clay_cards.as_ref().map_or(0, |c| c.held_bytes())),
            ("strands at rest", self.strand_rider.as_ref().map_or(0, |r| r.held_bytes())),
            ("rigs", self.rigs.as_ref().map_or(0, |r| r.held_bytes()) + self.grabs.as_ref().map_or(0, |g| g.held_bytes())),
            ("the shutter's ends", self.shutter.as_ref().map_or(0, |s| s.held_bytes())),
            ("instances, materials, lights", sum(&[&self.instance_buf, &self.material_buf, &self.light_buf, &self.light_grid_buf, &self.light_tables_buf, &self.svm_nodes_buf, &self.svm_data_buf])),
            ("volumes", sum(&[&self.volume_buf, &self.volume_voxel_buf, &self.nvdb_buf])),
            ("textures", self.textures.iter().chain(self.dome_tex.as_ref()).map(|t| t.image.alloc_size).sum::<u64>()),
            ("ray tracing structures", self.blases.iter().map(blas).sum::<u64>() + self.clay_trees.values().map(|t| t.held_bytes()).sum::<u64>() + self.tlas.as_ref().map_or(0, tlas)),
            ("structures put by", self.kept_blases.values().map(blas).sum::<u64>() + self.tlas_kept.as_ref().map_or(0, tlas)),
            ("view images", self.targets.as_ref().map_or(0, |t| t.held_bytes())),
            ("other size kept", self.sizes.by().map_or(0, |t| t.held_bytes()) + self.raster.as_ref().map_or(0, |r| r.held_by())),
            ("raster images", raster),
            ("shadow maps", shadows),
            ("reservoirs", sum(&[&self.di_res, &self.gi_res])),
            ("path pool", sum(&[&self.wf_state_buf, &self.wf_hits_buf, &self.wf_shadows_buf, &self.wf_shadow_spec_buf, &self.wf_queues_buf, &self.wf_accum_buf])),
            ("denoiser planes", sum(&[&self.oidn_shared_buf])),
            ("path guiding", sum(&[&self.guide_cells_buf, &self.guide_stats_buf, &self.guide_accum_buf, &self.guide_samples_buf, &self.guide_count_buf])),
            ("photons", sum(&[&self.caustic_photons_buf, &self.caustic_heads_buf, &self.caustic_counters_buf])),
            ("radiance cache", sum(&[&self.hash_cache_buf])),
            ("passes", sum(&[&self.aov_buf, &self.deep_buf])),
            ("kept accumulation", self.accum_keep.as_ref().map_or(0, |i| i.alloc_size)),
        ]
    }

    /// One line of what is held of the scene here, one of what the card holds (`held_bytes`), in MB.
    pub fn say_memory(&self, at: &str) {
        let mb = |b: u64| b as f64 / 1048576.0;
        let meshes: usize =
            self.meshes.values().map(|m| m.vertices.bytes() + m.indices.bytes() + m.mask_shade.capacity() * 4).sum::<usize>()
                + self.uv1_sets.values().map(Held::bytes).sum::<usize>();
        let values: usize = self.mesh_primvars.values().map(|p| p.data.bytes()).sum();
        let strands: usize = self.mesh_curves.values().filter_map(|g| g.sent.as_ref()).map(|r| std::mem::size_of_val(&r.rows[..])).sum();
        eprintln!(
            "perf-info 3d mem at={at} in=luna meshes={:.0} values={:.0} strands={:.0}",
            mb(meshes as u64),
            mb(values as u64),
            mb(strands as u64)
        );
        let held = self.held_bytes();
        let parts: Vec<String> =
            held.iter().filter(|(_, b)| *b >= 1 << 20).map(|(n, b)| format!("{}={:.0}", n.replace(", ", ",").replace(' ', "-"), mb(*b))).collect();
        eprintln!("perf-info 3d mem at={at} in=card all={:.0} {}", mb(held.iter().map(|h| h.1).sum()), parts.join(" "));
    }

    /// ROSTRUM_RT_MEM=1: says what the card holds, each time a picture left it another amount.
    fn say_held(&mut self) {
        if self.held_said.is_none() {
            return;
        }
        let held = self.held_bytes();
        if self.held_said.as_ref() == Some(&held) {
            return;
        }
        let mb = |b: u64| b as f64 / 1e6;
        let parts: Vec<String> = held.iter().filter(|(_, b)| *b >= 500_000).map(|(n, b)| format!("{n} {:.0}", mb(*b))).collect();
        let ours: u64 = held.iter().map(|(_, b)| b).sum();
        let (_, used, _) = self.ctx.query_vram_budget();
        eprintln!(
            "[rostrum-rt-mem] {:?}: {:.0} MB of ours, {:.0} MB in the process | {}",
            self.view_mode,
            mb(ours),
            mb(used),
            parts.join(", ")
        );
        self.held_said = Some(held);
    }

    /// Counts a picture of a still Solid, Wireframe or Material view; at the eighth in a row Rendered's memory goes. Not
    /// while a render accumulates, or its diffuse / glossy passes are read back.
    fn count_raster_picture(&mut self) -> Result<(), String> {
        self.raster_pictures = self.raster_pictures.saturating_add(1);
        if self.raster_pictures != RASTER_PICTURES_LET_GO || self.lock_accum || self.aov_mask & (1u32 << 22) != 0 {
            return Ok(());
        }
        self.ctx.wait_async()?;
        if self.traced_pictures > 0 {
            self.say_process("rendered-left");
        }
        self.free_rendered();
        if std::mem::take(&mut self.traced_pictures) > 0 {
            self.say_process("rendered-freed");
        }
        Ok(())
    }

    fn free_oidn_shared_buf(&mut self) {
        self.settle_oidn();
        if let Some(oidn) = self.oidn.as_mut() {
            oidn.release_shared_buf();
        }
        if let Some(b) = self.oidn_shared_buf.take() {
            let _ = self.ctx.wait_in_flight();
            b.destroy(&self.ctx);
            self.oidn_shared_w = 0;
            self.oidn_shared_h = 0;
            self.oidn_shared_plane_bytes = 0;
            self.maybe_refresh_descriptors();
        }
    }

    fn ensure_di_buffers(&mut self, px: u32, allow_shrink: bool) -> Result<bool, String> {
        let px = px.max(1);
        let too_big = allow_shrink && self.di_px_capacity > px.saturating_mul(2);
        if self.di_px_capacity >= px && !too_big && self.di_res.is_some() {
            return Ok(false);
        }
        let _ = self.ctx.wait_in_flight();
        if let Some(b) = self.di_res.take() { b.destroy(&self.ctx); }
        // two frames (ping-pong halves, see gi_parity / restir_di.slang diCurBase)
        let bytes = (px as u64) * 2 * (std::mem::size_of::<DiReservoir>() as u64);
        self.di_res = Some(GpuBuffer::new(&self.ctx, bytes, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)?);
        self.di_px_capacity = px;
        Ok(true)
    }

    fn ensure_gi_buffers(&mut self, px: u32) -> Result<bool, String> {
        let px = px.max(1);
        if self.gi_px_capacity >= px && self.gi_res.is_some() {
            return Ok(false);
        }
        let _ = self.ctx.wait_in_flight();
        if let Some(b) = self.gi_res.take() { b.destroy(&self.ctx); }
        // two frames (ping-pong halves, see gi_parity / indirect_gi.slang giCurBase)
        let bytes = (px as u64) * 2 * (std::mem::size_of::<GiStored>() as u64);
        self.gi_res = Some(GpuBuffer::new(&self.ctx, bytes, vk::BufferUsageFlags::STORAGE_BUFFER, vk::MemoryPropertyFlags::DEVICE_LOCAL, false)?);
        self.gi_px_capacity = px;
        Ok(true)
    }

    /// The live view's images and reservoirs. True when one its next frame reads its last one from was made: it holds
    /// nothing, so the history starts over.
    fn ensure_interactive_reservoirs(&mut self, width: u32, height: u32, enable_gi: bool) -> Result<bool, String> {
        // Free offline wavefront queues and oversized OIDN buffer when interactive mode is active
        self.free_wf_buffers();
        if self.ctx.vram_free_headroom() < self.ctx.vram_safety_reserve() {
            self.free_oidn_shared_buf();
        }
        let px = width.max(1) * height.max(1);
        let mut lost = std::mem::take(&mut self.history_lost) || !self.targets.as_ref().is_some_and(|t| t.has(HISTORY));
        let mut dirty = self.ensure_images(LIVE)?;
        lost |= self.ensure_di_buffers(px, false)?;
        if enable_gi {
            lost |= self.ensure_gi_buffers(px)?;
        }
        dirty |= lost;
        dirty |= self.ensure_hash_cache()?;
        if dirty {
            self.update_descriptors()?;
        }
        Ok(lost)
    }

    /// The radiance cache there, empty when it is made here (the frame that made it clears it: `hash_cache_dirty`). True:
    /// made, the set is to be written.
    fn ensure_hash_cache(&mut self) -> Result<bool, String> {
        if self.hash_cache_buf.is_some() {
            return Ok(false);
        }
        self.ctx.wait_in_flight()?;
        self.hash_cache_buf = Some(GpuBuffer::new(
            &self.ctx,
            (HASH_TABLE_SIZE * std::mem::size_of::<HashCacheCell>()) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            false,
        )?);
        self.hash_cache_dirty = true;
        Ok(true)
    }

    /// Allocates the streaming wavefront's buffers: `pool` path slots (state 96 B + hit 16 B + 6 queue entries),
    /// `shadow_entries` shadow rays (48 B, fused + MNEE queues) and `frame_px` pixels of sums (WF_SUM_STRIDE
    /// floats) + active-list entries. Grows on demand; shrinks (to the exact need) only when VRAM is tight, so
    /// the pool is held across frames of the same size. `spectral` (Luna (e)): a spectral final, which also holds a
    /// side record per shadow entry (WF_SHADOW_SPEC_BYTES); any other render gives those back.
    fn ensure_wf_buffers(&mut self, pool: u32, shadow_entries: u32, frame_px: u32, spectral: bool) -> Result<(), String> {
        let pool = pool.max(1);
        let shadow_entries = shadow_entries.max(1);
        let frame_px = frame_px.max(1);
        let tight = self.ctx.vram_free_headroom() < self.ctx.vram_safety_reserve();
        let too_big = tight
            && (self.wf_pool_capacity > pool.saturating_mul(2)
                || self.wf_shadow_cap > shadow_entries.saturating_mul(2)
                || self.wf_frame_px > frame_px.saturating_mul(2));
        let mut dirty = self.ensure_hash_cache()?;

        if self.wf_pool_capacity < pool
            || self.wf_shadow_cap < shadow_entries
            || self.wf_frame_px < frame_px
            || too_big
            || self.wf_state_buf.is_none()
            || self.wf_accum_buf.is_none()
        {
            let _ = self.ctx.wait_in_flight();
            if let Some(b) = self.wf_state_buf.take() { b.destroy(&self.ctx); }
            if let Some(b) = self.wf_hits_buf.take() { b.destroy(&self.ctx); }
            if let Some(b) = self.wf_shadows_buf.take() { b.destroy(&self.ctx); }
            if let Some(b) = self.wf_queues_buf.take() { b.destroy(&self.ctx); }
            if let Some(b) = self.wf_accum_buf.take() { b.destroy(&self.ctx); }
            self.wf_pool_capacity = 0;
            self.wf_shadow_cap = 0;
            self.wf_frame_px = 0;

            let p = pool as u64;
            let flags = vk::BufferUsageFlags::STORAGE_BUFFER;
            let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
            let (acc_off, half) = wf_state_split(p);
            self.wf_state_buf = Some(GpuBuffer::new(&self.ctx, acc_off + half, flags, dl, false)?);
            self.wf_hits_buf = Some(GpuBuffer::new(&self.ctx, p * WF_HIT_BYTES, flags, dl, false)?);
            self.wf_shadows_buf = Some(GpuBuffer::new(&self.ctx, shadow_entries as u64 * WF_SHADOW_BYTES, flags, dl, false)?);
            // rayQ0, rayQ1, simpleQ, svmQ, exitQ0, exitQ1 (P each) + the active-pixel list (one per pixel)
            self.wf_queues_buf = Some(GpuBuffer::new(&self.ctx, (6 * p + frame_px as u64) * 4, flags, dl, false)?);
            self.wf_accum_buf = Some(GpuBuffer::new(&self.ctx, frame_px as u64 * WF_SUM_BYTES_PER_PX, flags, dl, false)?);
            self.wf_pool_capacity = pool;
            self.wf_shadow_cap = shadow_entries;
            self.wf_frame_px = frame_px;
            dirty = true;
            // (update_descriptors below reads wf_pool_capacity for gWfRay / gWfAcc's ranges)
        }

        // Luna (e): the spectral shadow side records, as many as the shadow queues hold, only for a spectral final
        let spec_bytes = self.wf_shadow_cap as u64 * WF_SHADOW_SPEC_BYTES;
        let spec_ok = self.wf_shadow_spec_buf.as_ref().is_some_and(|b| b.size >= spec_bytes);
        if (spectral && !spec_ok) || (!spectral && self.wf_shadow_spec_buf.is_some()) {
            let _ = self.ctx.wait_in_flight();
            if let Some(b) = self.wf_shadow_spec_buf.take() { b.destroy(&self.ctx); }
            if spectral {
                let flags = vk::BufferUsageFlags::STORAGE_BUFFER;
                let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
                self.wf_shadow_spec_buf = Some(GpuBuffer::new(&self.ctx, spec_bytes.max(16), flags, dl, false)?);
            }
            dirty = true;
        }

        // the interactive ReSTIR DI reservoirs are not used by final renders: give them back when VRAM is tight
        if tight && self.di_res.is_some() {
            self.free_di_buffers();
        }

        if dirty {
            self.update_descriptors()?;
        }
        Ok(())
    }

    /// The OIDN zero-copy buffer (7 planes of `max_px` RGB f32) and its exported handle: `OPAQUE_WIN32` on
    /// Windows, `OPAQUE_FD` on Linux / BSD (M5-A §2).
    fn ensure_oidn_shared_buf(&mut self, max_px: usize) -> Result<(crate::oidn::ExternalMemHandle, usize), String> {
        let plane_bytes = ((max_px * 12 + 255) / 256) * 256;
        let total_bytes = plane_bytes * 7;
        let tight = self.ctx.vram_free_headroom() < self.ctx.vram_safety_reserve();
        let cur_size = self.oidn_shared_buf.as_ref().map_or(0, |b| b.size as usize);
        let too_big = tight && cur_size > total_bytes.saturating_mul(2);
        let need_alloc = self.oidn_shared_buf.is_none() || cur_size < total_bytes || too_big;
        if need_alloc {
            self.free_oidn_shared_buf();
            let buf = GpuBuffer::new_exportable(&self.ctx, total_bytes as u64, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            self.oidn_shared_buf = Some(buf);
            self.oidn_shared_w = max_px as u32;
            self.oidn_shared_h = 1;
            self.oidn_shared_plane_bytes = plane_bytes;
            self.update_descriptors()?;
        }
        let b = self.oidn_shared_buf.as_ref().unwrap();
        let handle = b.external_handle().ok_or_else(|| "OIDN shared buffer has no exported handle".to_string())?;
        Ok((handle, b.size as usize))
    }

    /// M4: the path guiding table (`slots` hash slots in three buffers), `cap` training samples and their counter.
    /// Reallocated when either grows, or shrinks by more than half while VRAM is tight.
    fn ensure_guide_buffers(&mut self, slots: u32, cap: u32) -> Result<(), String> {
        let tight = self.ctx.vram_free_headroom() < self.ctx.vram_safety_reserve();
        let too_big = tight && (self.guide_slots > slots.saturating_mul(2) || self.guide_sample_cap > cap.saturating_mul(2));
        if self.guide_cells_buf.is_some() && self.guide_slots >= slots && self.guide_sample_cap >= cap && !too_big {
            return Ok(());
        }
        self.free_guide_buffers();
        // the descriptor set is rewritten below: nothing may still be using it
        let _ = self.ctx.wait_in_flight();
        let n = slots as u64;
        let flags = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let dl = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        self.guide_cells_buf = Some(GpuBuffer::new(&self.ctx, n * GUIDE_CELL_BYTES, flags, dl, false)?);
        self.guide_stats_buf = Some(GpuBuffer::new(&self.ctx, n * GUIDE_STATS_BYTES, flags, dl, false)?);
        self.guide_accum_buf = Some(GpuBuffer::new(&self.ctx, n * GUIDE_ACCUM_BYTES, flags, dl, false)?);
        self.guide_samples_buf = Some(GpuBuffer::new(&self.ctx, cap as u64 * GUIDE_SAMPLE_BYTES, flags, dl, false)?);
        self.guide_count_buf = Some(GpuBuffer::new(&self.ctx, 16, flags, dl, false)?);
        self.guide_slots = slots;
        self.guide_sample_cap = cap;
        self.update_descriptors()
    }

    fn free_guide_buffers(&mut self) {
        if self.guide_cells_buf.is_none()
            && self.guide_stats_buf.is_none()
            && self.guide_accum_buf.is_none()
            && self.guide_samples_buf.is_none()
            && self.guide_count_buf.is_none()
        {
            return;
        }
        let _ = self.ctx.wait_in_flight();
        if let Some(b) = self.guide_cells_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.guide_stats_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.guide_accum_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.guide_samples_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.guide_count_buf.take() { b.destroy(&self.ctx); }
        self.guide_slots = 0;
        self.guide_sample_cap = 0;
        self.idle_guide_live = false;
        self.slice_guide_live = false;
        self.maybe_refresh_descriptors();
    }

    /// M4: the shot's world AABB (meshes x instances + volume grids), padded 1 % (min 1 cm). Grown, never shrunk,
    /// while the same number of meshes renders (an animated shot keeps one grid); a new mesh set starts it over.
    /// Mesh bounds come from object-space vertices, cached by vertex count.
    fn update_scene_aabb(&mut self) -> [f32; 6] {
        let (lo, hi) = self.scene_bounds_now();
        let n = self.meshes.len();
        let merged = match self.scene_aabb {
            Some((m, b)) if m == n => [
                lo.x.min(b[0]),
                lo.y.min(b[1]),
                lo.z.min(b[2]),
                hi.x.max(b[3]),
                hi.y.max(b[4]),
                hi.z.max(b[5]),
            ],
            _ => [lo.x, lo.y, lo.z, hi.x, hi.y, hi.z],
        };
        self.scene_aabb = Some((n, merged));
        merged
    }

    /// The scene's world box as it stands (meshes x instances + volume grids), padded 1 % (min 1 cm): the M4 grid's
    /// (update_scene_aabb grows it) and Luna Raster's shadow maps' (fitted to it).
    fn scene_bounds_now(&mut self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::MAX);
        let mut hi = Vec3::splat(f32::MIN);
        // (their boxes were found as they went: `let_meshes_go`)
        let boxless: Vec<u64> = self.meshes.iter().filter(|(_, m)| m.away()).map(|(&id, _)| id).collect();
        boxless.into_iter().for_each(|id| self.hold_bounds(id));
        let cache = &mut self.mesh_local_aabb;
        cache.retain(|k, _| self.meshes.contains_key(k));
        for (key, m) in &self.meshes {
            // strands by their segments: they have no triangles, or some only while the path tracer needs them
            let strands = self.mesh_curves.get(key).map(|g| g.facts);
            let count = strands.map_or(m.vertices.len(), |f| f.segs as usize);
            if m.transforms.is_empty() || count == 0 {
                continue;
            }
            let entry = cache.entry(*key).or_insert((usize::MAX, [0.0; 6]));
            if entry.0 != count {
                *entry = (count, strands.map_or_else(|| box_of(m.vertices.all().unwrap_or(&[])), |f| f.shape.bounds));
            }
            let a = entry.1;
            for t in &m.transforms {
                for corner in 0..8u32 {
                    let p = Vec3::new(
                        if corner & 1 != 0 { a[3] } else { a[0] },
                        if corner & 2 != 0 { a[4] } else { a[1] },
                        if corner & 4 != 0 { a[5] } else { a[2] },
                    );
                    let w = t.transform_point3(p);
                    if w.is_finite() {
                        lo = lo.min(w);
                        hi = hi.max(w);
                    }
                }
            }
        }
        for v in &self.volumes {
            let (a, b) = (v.bbox_min_dens, v.bbox_max_maxext);
            lo = lo.min(Vec3::new(a[0], a[1], a[2]));
            hi = hi.max(Vec3::new(b[0], b[1], b[2]));
        }
        if lo.x > hi.x {
            lo = Vec3::splat(-1.0);
            hi = Vec3::splat(1.0);
        }
        let pad = ((hi - lo) * 0.01).max(Vec3::splat(0.01));
        lo -= pad;
        hi += pad;
        (lo, hi)
    }

    fn render_wavefront_impl(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        total_spp: u32,
        max_bounces: u32,
        reset_accum: bool,
    ) -> Result<(), String> {
        // (the prepass below, a render of its own, runs whole)
        let until = self.wf_until.take();
        // Slice B: a final render with streamed textures first traces 1 spp so the GPU says which mip levels it
        // needs; they are streamed in before the real samples, so a final never ships mip-tail-blurred textures.
        if !self.sparse_tex.is_empty() && reset_accum && total_spp > 1 && !self.vp_quiet && !self.sparse_prepass {
            self.sparse_prepass = true;
            let r = self
                .render_wavefront_impl(width, height, view_mat, proj_mat, 1, max_bounces, true)
                .and_then(|_| self.sparse_tex_sync());
            self.sparse_prepass = false;
            r?;
        }
        let first_local = self
            .lights
            .iter()
            .take_while(|l| l.pos_type[3].to_bits() == LIGHT_DISTANT)
            .count() as u32;
        let num_local = (self.lights.len() as u32).saturating_sub(first_local);
        let has_analytic = first_local > 0 || num_local > 0;
        let has_dome = self.dome_intensity > 0.0;
        let has_svm = !self.svm_nodes.is_empty();
        let total_spp = total_spp.max(1);
        // LUNA-NEXT rank 6: a motion-blur time slice chooses as the whole render it is part of (a 256-spp final in 64
        // slices traced 4 spp a slice: under GUIDE_MIN_SPP, so path guiding was off, and the low-spp light split)
        let render_spp = self.motion_render_spp.or(self.host_render_spp);
        let decide_spp = render_decide_spp(total_spp, render_spp, self.sparse_prepass);

        // Bounce-0 light-tree splitting (how many local-light shadow rays a camera hit casts). Low spp: the most.
        // Higher spp keeps a floor set by the scene's local light count (2 from 4 lights, 3 from 16), so a
        // multi-light scene still samples several lights per camera hit and its layered penumbrae stay crisp at
        // 256+ spp; one-to-three-light scenes drop to 1 as before. Capped so the sun's ray + the split <= 4. Final
        // renders of >= 64 spp take at most 2 (256 spp x 2 = 512 light samples a pixel): a third fewer camera-hit
        // shadow rays than 3, which stays for 17..63 spp where fewer samples need more lights each.
        let b0_max_split: u32 = b0_split_for(num_local, first_local, decide_spp);
        let b0_split_bits = (b0_max_split.min(4)) << 4;
        let num_b0_analytic = ((if first_local > 0 { 1 } else { 0 }) + b0_max_split).min(4) as u64;

        // Select hyper-specialized zero-bloat wavefront kernels matching the exact active scene features
        // (strips RayQuery from csWfShade when no SSS/bevel, strips 250 KB VDB from csWfIntersect when no media,
        //  strips 65 KB MNEE from csWfShadow when no smooth solid glass).
        let has_media = self.fog_density > 1e-6 || !self.volumes.is_empty();
        let has_bevel = self.svm_nodes.iter().any(|n| n.op[0] == 28);
        let has_sss = self.materials.iter().any(|m| m.coat_tint_subsurf[3] > 1e-3)
            || self.svm_nodes.iter().any(|n| n.op[0] == 25 && (n.op[1] >> 16) == 17);
        let has_hair = self.materials.iter().any(|m| (m.tex_ids1[2] & 8) != 0)
            || self.meshes.values().any(|m| (m.object_id & OBJECT_TAG_HAIR) != 0);
        let has_caustic_glass = self.meshes.values().any(|m| {
            !m.transforms.is_empty()
                && (m.ray_mask & 2) != 0
                && self.materials.get(m.material_id as usize).map_or(false, crate::sms::is_caustic_glass)
        });
        // the separate MNEE shadow queue exists only when caustic glass can be lit by analytic lights
        // Wave 8: `rostrum:rt:caustics` off -> no MNEE queue (smooth glass casts a transparent shadow instead)
        // LUNA-NEXT rank 8: in a final with SMS, a shadow-casting smooth mirror alone makes one too (its caustics from
        // point-like lights are SMS's, sms.rs)
        let has_sms_mirror = self.sms_enabled()
            && self.meshes.values().any(|m| {
                !m.transforms.is_empty()
                    && (m.ray_mask & 2) != 0
                    && self.materials.get(m.material_id as usize).map_or(false, crate::sms::is_sms_mirror)
            });
        let mnee_q = self.caustics && (has_caustic_glass || has_sms_mirror) && has_analytic;

        // Shadow rays one path step can cast (each <= 1 per selected light): bounce 0 casts the sun + the light
        // tree's split picks (num_b0_analytic) + the dome; deeper bounces one analytic + the dome. With the MNEE
        // queue, bounce-0 analytic rays go there instead of the fused queue.
        let dome_k = if has_dome { 1u64 } else { 0 };
        let analytic_k = if has_analytic { 1u64 } else { 0 };
        let (k_u, k_m) = if mnee_q {
            (analytic_k + dome_k, num_b0_analytic.max(1))
        } else {
            (num_b0_analytic.max(analytic_k) + dome_k, 0)
        };
        let k_u = k_u.max(1);
        // Wave 23: surface vertices at bounce >= 2 cast one shadow ray for the lights and the dome together (one
        // pick, wavefront.slang WF_P2_NEE_ONE), as Cycles / pbrt-v4. Only scenes with both can save a ray; the
        // queue capacity stays k_u (bounces 0..1 still cast both). ROSTRUM_RT_NEE_ONE=0: two rays at every bounce.
        let nee_one = has_dome
            && has_analytic
            && std::env::var("ROSTRUM_RT_NEE_ONE").map(|v| v.trim() != "0").unwrap_or(true);
        // Luna Rank 12 `rostrum:rt:spectral`: a final render runs the four-wavelength kernels (spectral_wanted: never
        // the live viewport); Luna (e): each of its shadow entries also holds a side record
        let spectral = crate::spectral::spectral_wanted(
            self.spectral,
            self.wf_interactive || self.dlss_rr_active,
            std::env::var("ROSTRUM_RT_SPECTRAL").ok().as_deref(),
        );
        let shadow_entry_bytes = WF_SHADOW_BYTES + if spectral { WF_SHADOW_SPEC_BYTES } else { 0 };
        // B_path: path state + hit record + 6 queue entries + its shadow-queue share
        let bytes_per_path = WF_STATE_BYTES + WF_HIT_BYTES + 6 * 4 + shadow_entry_bytes * (k_u + k_m);
        let frame_px = (width as u64) * (height as u64);
        // per-pixel sums + the active-pixel list entry: sized by the frame, outside the path pool law
        // (+ the deep-sample records when they are on and not yet held at this size)
        let deep_new = self.deep_samples && !(self.deep_buf.is_some() && self.deep_w == width && self.deep_h == height);
        let frame_bytes = frame_px * (WF_SUM_BYTES_PER_PX + 4 + if deep_new { DEEP_RECORD_BYTES } else { 0 });

        // every pool buffer must fit one storage-buffer descriptor (maxStorageBufferRange): the only ceiling on P
        // besides the VRAM, the frame's work and the SM count
        let range = self.ctx.max_storage_buffer_range.max(1 << 27);
        let range_cap = (range / WF_STATE_BYTES)
            .min(range / (WF_SHADOW_BYTES * (k_u + k_m)))
            .min((range / 4).saturating_sub(frame_px) / 6);
        // VRAM budget law (vram_budget::plan): P scales with free VRAM (512 K paths on 4 GB, tens of millions on
        // 80-400 GB), independent of the image size. The wavefront buffers this renderer already holds count as free.
        // M4 path guiding: the table comes out of the plan (guide_cells); its training-sample buffer is held back
        // from the headroom at the GPU class's full size
        let guide_env = std::env::var("ROSTRUM_RT_PATH_GUIDING").ok();
        let final_guiding = path_guiding_wanted(self.path_guiding, decide_spp, guide_env.as_deref());
        // LUNA-NEXT follow-up (b): the live viewport's idle refine trains the guide from its first frame (2-4 spp
        // frames, one table across them: idle_guide_*); a moving frame never trains (idle_guide_frame is set only
        // around the idle refine's trace in render_interactive_frame)
        let idle_train = self.idle_guide_frame
            && !self.sparse_prepass
            && !self.wf_white_furnace
            && idle_guiding_wanted(self.path_guiding, guide_env.as_deref());
        let mut want_guiding = final_guiding || idle_train;
        // a live frame that does not guide leaves the idle table where it is (freeing it waits for the GPU: a stall in
        // the moving viewport) and plans without it; it goes only when VRAM runs short
        let keep_idle_guide = !want_guiding && self.wf_interactive;
        let guide_sample_reserve =
            guide_sample_capacity(crate::vram_budget::guide_cells_target(self.ctx.total_vram_bytes)) as u64
                * GUIDE_SAMPLE_BYTES;
        let guide_sample_reserve_for = |g: bool| -> u64 { if g { guide_sample_reserve } else { 0 } };
        let current_reusable = |r: &Self, keep_guide: bool| -> u64 {
            let guide = r.guide_cells_buf.as_ref().map_or(0, |b| b.size)
                + r.guide_stats_buf.as_ref().map_or(0, |b| b.size)
                + r.guide_accum_buf.as_ref().map_or(0, |b| b.size)
                + r.guide_samples_buf.as_ref().map_or(0, |b| b.size);
            (if keep_guide { 0 } else { guide })
                + r.wf_state_buf.as_ref().map_or(0, |b| b.size)
                + r.wf_hits_buf.as_ref().map_or(0, |b| b.size)
                + r.wf_shadows_buf.as_ref().map_or(0, |b| b.size)
                + r.wf_shadow_spec_buf.as_ref().map_or(0, |b| b.size)
                + r.wf_queues_buf.as_ref().map_or(0, |b| b.size)
                + r.wf_accum_buf.as_ref().map_or(0, |b| b.size)
        };
        let make_plan = |r: &Self, g: bool, keep_guide: bool| -> Result<crate::vram_budget::VramPlan, String> {
            let mut inp = crate::vram_budget::BudgetInputs::new(
                r.ctx.total_vram_bytes,
                r.ctx.vram_free_headroom().saturating_sub(frame_bytes + guide_sample_reserve_for(g)),
                r.ctx.sm_count,
                width,
                height,
                total_spp,
            );
            inp.reusable = current_reusable(r, keep_guide);
            inp.safety_reserve = Some(r.ctx.vram_safety_reserve());
            inp.bytes_per_path = bytes_per_path;
            inp.max_buffer_paths = range_cap.max(1);
            inp.denoise = true;
            inp.path_guiding = g;
            // Slice B: the pool (made at the first big texture) is held for the whole session: reserve it
            inp.sparse_textures = r.sparse_pool.is_some();
            crate::vram_budget::plan(&inp).map_err(|e| format!("vram budget: {e}"))
        };
        let mut keep_guide = keep_idle_guide && self.guide_cells_buf.is_some();
        let mut vplan = make_plan(self, want_guiding, keep_guide)?;
        if idle_train && !final_guiding && (vplan.starved || !vplan.fits()) {
            // idle training is a nicety: it never costs the viewport its interactive buffers
            want_guiding = false;
            vplan = make_plan(self, false, false)?;
        }
        if keep_guide && (vplan.starved || !vplan.fits()) {
            self.free_guide_buffers();
            keep_guide = false;
            vplan = make_plan(self, want_guiding, false)?;
        }
        if vplan.starved || !vplan.fits() {
            // give back what interactive mode and the previous denoise held, then plan again
            self.free_gi_buffers();
            if !self.dlss_rr_active {
                self.keep_images(TRACED);
            }
            self.free_oidn_shared_buf();
            self.free_di_buffers();
            vplan = make_plan(self, want_guiding, keep_guide)?;
        }
        let guiding = want_guiding && vplan.guide_cells > 0;
        if guiding {
            let slots = vplan.guide_cells.min(1 << 30) as u32;
            self.ensure_guide_buffers(slots, guide_sample_capacity(slots as u64))?;
        } else if !keep_guide {
            self.free_guide_buffers();
        }
        // (b) this idle frame trains on: it continues the table the previous idle frames of this still view left
        // (same scene, same camera: any change restarts the accumulation, reset_accum) unless a final or a
        // reallocation used the buffers since (free_guide_buffers / a non-idle guided render clear idle_guide_live)
        let idle_guiding = idle_train && guiding;
        // LUNA-NEXT rank 6: a time slice after the first continues the table the render's slices so far trained, and
        // fits it at its end once a final's fit interval of samples is in (slice_guide_fit_due)
        let slice_guiding =
            guiding && (self.motion_render_spp.is_some() || self.host_render_spp.is_some()) && !self.sparse_prepass;
        let guide_continue = idle_guide_continues(idle_guiding, reset_accum, self.idle_guide_live)
            || slice_guide_continues(slice_guiding, reset_accum, self.slice_guide_live);
        if !guide_continue {
            self.idle_guide_spp = 0;
            self.slice_guide_spp = 0;
        }
        let guide_idle_fit =
            idle_guiding && idle_guide_fit_due(self.idle_guide_spp, total_spp, guide_continue && self.guide_params_cpu.table[2] > 0);
        let slice_fit = slice_guiding && slice_guide_fit_due(self.slice_guide_spp, total_spp);
        let mut pool = vplan.active_paths.min(range_cap).max(1);
        if self.wf_interactive {
            // live viewport only: TDR-safe batch size (finals stay uncapped)
            let gpu_oidn = self.oidn.as_ref().map_or(false, |d| d.backend().is_gpu()) || self.oidn_prewarm.is_some();
            pool = pool.min(interactive_path_cap(self.ctx.total_vram_bytes, gpu_oidn));
        }
        if pool >= crate::vram_budget::PATH_GRANULE && pool != vplan.active_paths {
            pool -= pool % crate::vram_budget::PATH_GRANULE;
        }
        let pool = pool.min(u32::MAX as u64 / (k_u + k_m).max(6)) as u32;
        let shadow_cap_u = pool * k_u as u32;
        let shadow_cap_m = pool * k_m as u32;
        if reset_accum && !self.vp_quiet && !self.kernels_again {
            eprintln!(
                "[rostrum-rt] Streaming wavefront: {}x{} {} spp, P={} paths ({} B/path, {} MB) shadows={}+{} \
                 frame={} MB avail={} MB reserve={} MB oidn={:?} {}x{} tiles max_mem={} MB{}{}",
                width,
                height,
                total_spp,
                pool,
                bytes_per_path,
                (pool as u64 * bytes_per_path) >> 20,
                k_u,
                k_m,
                frame_bytes >> 20,
                vplan.available >> 20,
                vplan.safety_reserve >> 20,
                vplan.oidn.mode,
                vplan.oidn.tiles_x,
                vplan.oidn.tiles_y,
                vplan.oidn.max_mem_mb,
                if vplan.starved { " STARVED" } else { "" },
                if self.wf_interactive { " viewport" } else { "" },
            );
        }
        self.ensure_wf_buffers(pool, shadow_cap_u + shadow_cap_m, frame_px as u32, spectral)?;
        if self.deep_samples {
            self.ensure_deep_buf(width, height)?;
        }
        self.wf_vram_plan = Some(vplan);

        let mut max_svm_reg = 0u32;
        for n in &self.svm_nodes {
            for r in [
                n.op[1] & 0xFF,
                (n.op[1] >> 8) & 0xFF,
                n.op[2] & 0xFF,
                (n.op[2] >> 8) & 0xFF,
                (n.op[2] >> 16) & 0xFF,
                (n.op[2] >> 24) & 0xFF,
            ] {
                if r < 48 {
                    max_svm_reg = max_svm_reg.max(r);
                }
            }
        }
        let svm_fits_8 = max_svm_reg < 8;
        let svm_fits_16 = max_svm_reg < 16;

        // All-opaque scenes (no alpha cutout, no glass, no shadow catcher: all_opaque_scene) take the compile-time
        // FORCE_OPAQUE kernels: no candidate loop, no material fetch on the traversal path.
        let all_opaque = self.all_opaque_scene;
        // `_af`: native FP32 atomic add into the per-pixel sums (VK_EXT_shader_atomic_float), else CAS loops
        let af = self.ctx.supports_atomic_float_add;
        // (the `_af` variant when one is embedded; compiled on first use like every extra pipeline)
        let pipe_key = |key: &str| af_key(key, af);
        // M4: AOVs (light groups, cryptomatte, data passes) take the `_aov` kernels; a render without AOVs runs the
        // plain ones (zero overhead)
        // (deep samples ride on the same kernels: their first-surface claim and colour adds are AOV-kernel code)
        let aov_on = self.aov_slot_count > 0 || self.deep_samples;
        let has_volumes = !self.volumes.is_empty();
        // Wave 24: an AOV render without fog or 3D volumes (most EXR renders carry the masks pass) takes the AOV
        // intersect kernel built without media
        let k_isect = if aov_on && has_media {
            "wf_intersect_aov"
        } else if aov_on {
            "wf_intersect_aov_nomedia"
        } else if has_media {
            "wf_intersect_media"
        } else if all_opaque {
            "wf_intersect_opaque"
        } else {
            "wf_intersect"
        };
        // M3 scene-driven specialization: the core BSDF kernels (no thin film / transmission / dispersion / sheen /
        // anisotropy / procedural patterns / hair) when no material or SVM program can reach those lobes
        let core_bsdf = !has_hair
            && !self.materials.iter().any(crate::types::material_needs_ext_bsdf)
            && !crate::types::svm_needs_ext_bsdf(&self.svm_nodes);
        // SSS hits are routed to svmQ in csWfIntersect, so simpleQ NEVER needs RayQuery unless hair is present!
        // The kernel every non-SVM hit would need: hair (with the SSS walk past its budget) > extended > core.
        let key_shade_ext = if aov_on {
            if has_hair {
                "wf_shade_simple_aov"
            } else {
                "wf_shade_ext_aov"
            }
        } else if has_hair {
            "wf_shade_simple"
        } else {
            "wf_shade_ext"
        };
        // Wave 23: with any material needing that kernel, it shades only the hits that need it (instance route
        // bit3 / hair instances, their own queue) and every plain hit stays in the core kernel. Before, one glass,
        // sheen or hair material sent every hit of the frame through the extended kernel (polyhaven_optics_portrait:
        // core=false, shade_simple 34 % of the GPU). ROSTRUM_RT_SHADE_SPLIT=0: the whole-scene choice as before.
        let ext_split = !core_bsdf
            && std::env::var("ROSTRUM_RT_SHADE_SPLIT").map(|v| v.trim() != "0").unwrap_or(true);
        // Wave 24: the caustic photon gather lives only in the photon-map kernels: with no live photon map (no caustic
        // geometry, caustics off, or no point-like light to emit from: caustic_photon_pass's own test) the core
        // kernel is built without caustics_vcm.slang. The AOV kernel keeps it (rare, one kernel for every case).
        let has_caustic_mirror = self.meshes.values().any(|m| {
            !m.transforms.is_empty()
                && self.materials.get(m.material_id as usize).map_or(false, |mat| {
                    mat.rough_metal_ior_spec[1] > 0.5 && mat.rough_metal_ior_spec[0] < 0.08
                })
        });
        let caustic_geometry = self.caustics && (has_caustic_glass || has_caustic_mirror);
        let photons_live = caustic_geometry && photon_light_cdf(&self.lights).is_some();
        let key_shade_core = if aov_on {
            "wf_shade_core_aov"
        } else if photons_live {
            "wf_shade_core"
        } else {
            "wf_shade_core_noc"
        };
        let k_shade_simple = if core_bsdf || ext_split { key_shade_core } else { key_shade_ext };
        let k_shade_ext = if ext_split { key_shade_ext } else { k_shade_simple };
        // Wave 23: in a hair scene without bevel the SVM hits that need hair take wf_shade_svm on their own queue
        // (wavefront.slang WF_P2_SVM_SPLIT) and the rest (the SSS walk, textured graphs) the lean kernel below; before,
        // one groom put every SVM / SSS hit through the 48-register hair + bevel kernel. ROSTRUM_RT_SHADE_SPLIT=0 too.
        let svm_split = (has_svm || has_sss)
            && has_hair
            && !has_bevel
            && std::env::var("ROSTRUM_RT_SHADE_SPLIT").map(|v| v.trim() != "0").unwrap_or(true);
        // Wave 24: AOV renders split too (an EXR's default masks pass turned every render's SVM / SSS hits into the
        // hair + bevel kernel): the lean AOV kernel unless bevel or an unsplit groom needs the full one
        let k_shade_svm = if aov_on {
            if has_bevel || (has_hair && !svm_split) {
                "wf_shade_svm_aov"
            } else if svm_fits_8 {
                "wf_shade_svm_sss8_aov"
            } else {
                "wf_shade_svm_sss_aov"
            }
        } else if has_bevel || (has_hair && !svm_split) {
            "wf_shade_svm"
        } else if core_bsdf && !has_sss && svm_fits_8 {
            "wf_shade_svm_core8"
        } else if has_sss {
            if svm_fits_8 {
                "wf_shade_svm_sss8"
            } else if svm_fits_16 {
                "wf_shade_svm_sss16"
            } else {
                "wf_shade_svm_sss"
            }
        } else if svm_fits_8 {
            "wf_shade_svm_fast8"
        } else if svm_fits_16 {
            "wf_shade_svm_fast16"
        } else {
            "wf_shade_svm_fast"
        };
        // Wave 25: the split hair queue needs no bevel (svm_split: none in the scene), and with every SVM program inside
        // 16 / 8 registers no 48-register file either (shade_svm 13.5 % of the GPU on optics_portrait)
        let k_shade_svm_hair = match (svm_split, aov_on) {
            (true, true) => "wf_shade_svm_aov",
            (true, false) if svm_fits_8 => "wf_shade_svm_hair8",
            (true, false) if svm_fits_16 => "wf_shade_svm_hair16",
            (true, false) => "wf_shade_svm",
            (false, _) => k_shade_svm,
        };
        // Luna Rank 12 `rostrum:rt:spectral` (`spectral` above): a final render's intersect, shade and (Luna (e)) shadow
        // stages take the four-wavelength kernels (one general build per stage, with or without AOVs); refill and
        // exit stay the RGB ones (the path's sums carry working RGB). The live viewport never does (spectral_wanted).
        let (k_isect, k_shade_simple, k_shade_ext, k_shade_svm, k_shade_svm_hair) = if spectral {
            self.ensure_spectral_table()?;
            let (isect, simple, svm) = if aov_on {
                ("wf_intersect_aov_spectral", "wf_shade_simple_aov_spectral", "wf_shade_svm_aov_spectral")
            } else {
                ("wf_intersect_spectral", "wf_shade_simple_spectral", "wf_shade_svm_spectral")
            };
            (isect, simple, simple, svm, svm)
        } else {
            // For low-spp looks/meters, reuse an already-warm superset shade kernel instead of stalling on a
            // specialized variant compilation. (The live view: below, any kernel's.)
            let mut k_shade_svm = k_shade_svm;
            let mut k_shade_svm_hair = k_shade_svm_hair;
            if decide_spp <= 8 {
                let superset = if aov_on { "wf_shade_svm_aov" } else { "wf_shade_svm" };
                if !self.extra_pipes.contains_key(k_shade_svm) {
                    if !aov_on
                        && k_shade_svm.starts_with("wf_shade_svm_sss")
                        && self.extra_pipes.contains_key("wf_shade_svm_sss")
                    {
                        k_shade_svm = "wf_shade_svm_sss";
                    } else if self.extra_pipes.contains_key(superset) {
                        k_shade_svm = superset;
                    }
                }
                if !self.extra_pipes.contains_key(k_shade_svm_hair) && self.extra_pipes.contains_key(superset) {
                    k_shade_svm_hair = superset;
                }
            }
            (k_isect, k_shade_simple, k_shade_ext, k_shade_svm, k_shade_svm_hair)
        };
        // The live view never waits for a variant while a larger kernel that draws the same is there (trace_kernels.rs):
        // its own is compiled behind it, and a later picture takes it.
        let stands_in = self.wf_interactive && !aov_on && !spectral;
        let mut behind: Vec<String> = vec![];
        let mut nearest = |r: &Self, key: &'static str| -> &'static str {
            let k = if stands_in { trace_kernels::stand_in(key, |k| r.kernel_there(k)) } else { key };
            if k != key {
                behind.push(device_key(key, af, r.ctx.hw_ser));
            }
            k
        };
        let k_isect = nearest(self, k_isect);
        let k_shade_simple = nearest(self, k_shade_simple);
        let k_shade_ext = nearest(self, k_shade_ext);
        let k_shade_svm = nearest(self, k_shade_svm);
        let k_shade_svm_hair = nearest(self, k_shade_svm_hair);
        // Analytic world fog transmittance is built into lean wf_shadow; MNEE only runs on its own queue.
        // M4: with 3D volumes every shadow ray is ratio-tracked through them (wf_shadow_media); the AOV shadow
        // kernel does MNEE (on its own queue only) and volumes at run time
        // (Wave 24: an AOV render without 3D volumes: the lean AOV kernel, fog analytic as in wf_shadow; MNEE keeps
        // wf_shadow_aov on its own queue)
        let key_shadow_u = if aov_on && has_volumes {
            "wf_shadow_aov"
        } else if aov_on {
            "wf_shadow_aov_lean"
        } else if has_volumes {
            "wf_shadow_media"
        } else if all_opaque {
            "wf_shadow_opaque"
        } else {
            "wf_shadow"
        };
        let k_shadow_u = pipe_key(nearest(self, key_shadow_u));
        if !behind.is_empty() {
            self.kernels.ahead(behind);
        }
        let key_shadow_m = if aov_on { "wf_shadow_aov" } else { "wf_shadow_mnee" };
        let k_shadow_m = pipe_key(key_shadow_m);
        // Luna (e): a spectral final's shadow rays carry their light at the path's wavelengths (the side records):
        // one general spectral shadow kernel (MNEE, SMS and grid volumes at run time) for both queues, CAS atomics
        let (k_shadow_u, k_shadow_m) = if spectral {
            let k = if aov_on { "wf_shadow_aov_spectral" } else { "wf_shadow_spectral" }.to_string();
            (k.clone(), k)
        } else {
            (k_shadow_u, k_shadow_m)
        };
        let k_exit = pipe_key(if aov_on { "wf_exit_aov" } else { "wf_exit" });
        // M4 Morton ray sort (origin in the scene AABB + direction, 4096 bins) of every step's ray queue before
        // intersection: on by default, the GPU skips a step with fewer than 128 K rays (wavefront.slang
        // WF_SORT_MIN_RAYS); ROSTRUM_RT_SORT_BOUNCES=0 turns it off. A pool that can never hold 128 K rays skips it.
        let sort_rays = pool >= WF_SORT_MIN_RAYS
            && std::env::var("ROSTRUM_RT_SORT_BOUNCES").map(|v| v.trim() != "0").unwrap_or(true);
        // M3 material sort: a pool big enough for >= 32K hits a step and more than one material to group (the GPU
        // still skips a step with fewer hits); ROSTRUM_RT_MATERIAL_SORT=0 turns it off
        let sort_materials = pool >= WF_MSORT_MIN_POOL
            && self.materials.len() > 1
            && std::env::var("ROSTRUM_RT_MATERIAL_SORT").map(|v| v != "0").unwrap_or(true);
        // Every kernel this render dispatches and no other (trace_kernels.rs), asked for at once, so the workers have them
        // all and a window's frame that must come back for one finds the rest on their way. A shade kernel's SER build
        // where the device has one, its compute build only where that failed.
        let svm_on = has_svm || has_sss;
        {
            let needs = trace_kernels::Needs {
                isect: k_isect,
                shade: k_shade_simple,
                shade_ext: ext_split.then_some(k_shade_ext),
                shade_svm: svm_on.then_some(k_shade_svm),
                shade_svm_hair: svm_split.then_some(k_shade_svm_hair),
                shadow: k_shadow_u.as_str(),
                shadow_mnee: mnee_q.then_some(k_shadow_m.as_str()),
                exit: k_exit.as_str(),
                sort_rays,
                sort_materials,
                guiding,
                photons: photons_live,
                denoised: self.wf_interactive,
            };
            let shades = needs.shades();
            let ser = self.ensure_ser_pipes(&shades);
            let computes = shades.into_iter().filter(|k| !self.shades_by_ser(k));
            let keys: Vec<&str> = computes.chain(needs.others()).collect();
            self.ensure_extra_pipes(&keys)?;
            ser?;
        }
        let p_isect = self.extra_pipe(k_isect)?;
        let p_shadow_u = self.extra_pipe(&k_shadow_u)?;
        let p_shadow_m = self.pipe_if(mnee_q, &k_shadow_m)?;
        let p_exit = self.extra_pipe(&k_exit)?;
        let cnt_buf = self.wf_counters_buf.buffer;
        let hash_buf = self.hash_cache_buf.as_ref().ok_or("no radiance cache")?.buffer;
        let hash_bytes = (HASH_TABLE_SIZE * std::mem::size_of::<HashCacheCell>()) as u64;

        let max_b = max_bounces.max(1);
        let diff_b = if self.diffuse_bounces > 0 {
            self.diffuse_bounces.min(max_b)
        } else if max_b >= 8 {
            4
        } else {
            max_b
        };
        let glossy_b = if self.glossy_bounces > 0 {
            self.glossy_bounces.min(max_b)
        } else if max_b >= 8 {
            4
        } else {
            max_b
        };
        let has_trans_or_op = self.materials.iter().any(|m| {
            m.coat_params[3] > 0.01
                || m.base_color_alpha[3] < 0.999
                || m.tex_ids1[1] != TEX_NONE
        });
        let eff_max_b = if has_trans_or_op {
            max_b.min(12)
        } else {
            max_b.min(diff_b.max(glossy_b)).min(12)
        };
        let packed_bounces = (eff_max_b & 0xFF)
            | ((diff_b.min(255) & 0xFF) << 8)
            | ((glossy_b.min(255) & 0xFF) << 16)
            | (pack_volume_bounces(self.volume_bounces) << 24);
        if frame_px >= 1920 * 1080 && !self.vp_quiet {
            eprintln!(
                "[rostrum-rt] WF opt: core={} split={} nee1={} svmsplit={} svm8={} (maxReg={}) sss={} media={} mnee={} sort={} msort={} af={} b=(tot:{} d:{} g:{})",
                core_bsdf, ext_split, nee_one, svm_split, svm_fits_8, max_svm_reg, has_sss, has_media, mnee_q, sort_rays, sort_materials, af,
                eff_max_b, diff_b, glossy_b
            );
        }
        // M4: the scene AABB for the Morton ray sort (and the guiding grid, path_guiding below)
        let aabb = self.update_scene_aabb();
        self.guide_params_cpu.aabb_min = [aabb[0], aabb[1], aabb[2], 0.0];
        let scene_diag = Vec3::new(aabb[3] - aabb[0], aabb[4] - aabb[1], aabb[5] - aabb[2]).length();
        let luma_norm = guide_luma_norm(&self.lights, self.dome_color, self.dome_intensity, scene_diag);
        self.guide_params_cpu.aabb_max = [aabb[3], aabb[4], aabb[5], luma_norm];
        // table: slots, grid cells on the longest axis, fit index 0, train only (sampling starts after the first fit)
        // fit: EMA decay 0.8 per fit, kappa max 64, full confidence at 32 effective samples, sample weight cap 16
        let prev_gp = self.guide_params_cpu;
        self.guide_params_cpu.table = if guiding {
            [self.guide_slots, guide_grid_cells(self.guide_slots), 0, GUIDE_FLAG_ENABLED | GUIDE_FLAG_TRAIN]
        } else {
            [0; 4]
        };
        self.guide_params_cpu.fit = [0.8, 64.0, 32.0, 16.0];
        self.guide_params_cpu.misc = if guiding {
            [
                self.guide_sample_cap,
                self.frame_index,
                guide_max_depth(self.guide_slots),
                guide_split_cap(self.guide_slots),
            ]
        } else {
            [0, self.frame_index, 0, 0]
        };
        if guide_continue {
            // (b) the fits so far: fit index, sampling on after the first, the fit's frame count
            self.guide_params_cpu.table[2] = prev_gp.table[2];
            self.guide_params_cpu.table[3] = prev_gp.table[3];
            self.guide_params_cpu.misc[1] = prev_gp.misc[1];
            // and the grid the table was trained on (a time slice's moved objects change the scene's box; an idle
            // frame's still view has the same one)
            self.guide_params_cpu.aabb_min = prev_gp.aabb_min;
            self.guide_params_cpu.aabb_max = prev_gp.aabb_max;
        }
        // Final renders carry light in the working space (ROSTRUM_RT_WORKING_SPACE, Rec.709 unless acescg); DLSS-RR's guides stay Rec.709. The
        // radiance cache holds working-space values, so a change of space starts it over.
        let ws_acescg = self.working_space_acescg && !self.dlss_rr_active;
        if self.last_ws_acescg != Some(ws_acescg) {
            self.hash_cache_dirty = true;
            self.last_ws_acescg = Some(ws_acescg);
        }
        let furnace = self.wf_white_furnace;
        // the white furnace's radiance must not reach a later real render's cache (nor the scene's the furnace's)
        let clear_hash_cache = self.hash_cache_dirty || !self.last_mode_pathtrace || self.last_was_furnace != furnace;
        self.ws_acescg_active = ws_acescg && !furnace;
        self.spectral_active = spectral;
        let cam = self.build_camera_uniforms(
            width,
            height,
            view_mat,
            proj_mat,
            1,
            packed_bounces,
            furnace,
            false,
            reset_accum,
        );
        // the raster viewport shares cam_buf and builds its own uniforms: never with the working-space bit
        self.ws_acescg_active = false;
        self.spectral_active = false;
        self.cam_buf.write_mapped(bytemuck::bytes_of(&cam));
        // Slice D: after the camera uniforms (the photon trace reads gCam.sceneParams.x = numLights)
        // Wave 8: `rostrum:rt:caustics` off -> no photon map either
        // (Luna M5 Slice D: the caustic photon map for this render, or CvParams counts zeroed = gather off)
        // LUNA-NEXT rank 8: the MNEE queue's caustics by specular manifold sampling; the photon map then skips the
        // chains SMS sums (CV_FLAG_SMS), and the words go in after the photon pass (which may zero CvParams)
        let sms_words = self.sms_caster_words(mnee_q);
        self.caustic_photon_pass(caustic_geometry, reset_accum, aabb, sms_words[0] > 0)?;
        self.write_sms_words(&sms_words);
        // Wave 24: a live photon map needs the kernel that gathers it (photons_live predicted it). The other way round the
        // gathering kernel draws the same: CvParams' counts are zero.
        let k_shade_simple = if k_shade_simple == "wf_shade_core_noc" && self.caustic_round.is_some() { "wf_shade_core" } else { k_shade_simple };
        // LUNA-NEXT rank 3: the queues whose kernel has an SER variant shade on the ray-tracing pipeline (reordered
        // by material and lobe in hardware) where vk_ctx enabled VK_EXT_ray_tracing_invocation_reorder; the rest, and
        // every queue on any other device, on compute after the software sorts as before
        let (p_shade_simple, ser_simple) = self.shade_pipe(true, k_shade_simple)?;
        let (p_shade_ext, ser_ext) = self.shade_pipe(ext_split, k_shade_ext)?;
        let (p_shade_svm, ser_svm) = self.shade_pipe(svm_on, k_shade_svm)?;
        let (p_shade_svm_hair, ser_hair) = self.shade_pipe(svm_split, k_shade_svm_hair)?;
        // ext_split off: the extended queue is the simple queue's kernel
        let ser = [ser_simple, if ext_split { ser_ext } else { ser_simple }, ser_svm, ser_hair];
        self.progress_done.store(0.0f32.to_bits(), Ordering::Relaxed);

        // Batches go through a persistent 2-slot command ring: batch k is recorded while batch k-1 runs, and
        // nothing is allocated or freed per batch. The ring and the timestamp pool leave `self` for the loop (the
        // recording closures borrow `self`) and come back on every exit.
        // the remaining wavefront kernels, compiled now (on first use) before the ring is taken
        let p_refill = self.extra_pipe("wf_refill")?;
        let p_resolve = self.extra_pipe("wf_resolve")?;
        let p_sort_count = self.pipe_if(sort_rays, "wf_sort_count")?;
        let p_sort_prefix = self.pipe_if(sort_rays, "wf_sort_prefix")?;
        let p_sort_scatter = self.pipe_if(sort_rays, "wf_sort_scatter")?;
        let p_msort_count = self.pipe_if(sort_materials, "wf_msort_count")?;
        let p_msort_prefix = self.pipe_if(sort_materials, "wf_msort_prefix")?;
        let p_msort_scatter = self.pipe_if(sort_materials, "wf_msort_scatter")?;
        let p_guide_record = self.pipe_if(guiding, "wf_guide_record")?;
        let p_guide_fit = self.pipe_if(guiding, "wf_guide_fit")?;
        // (b) a render that writes the guide table (a final, or an idle frame until it succeeds) ends the idle table
        if guiding {
            self.idle_guide_live = false;
            if !slice_guiding {
                self.slice_guide_live = false;
            }
        }
        let job = WfJob {
            plan: WfBatchPlan {
                width,
                height,
                total_spp,
                reset_accum,
                pool,
                shadow_cap_u,
                shadow_cap_m,
                b0_split_bits,
                mnee_q,
                svm_on: has_svm || has_sss,
                ext_split,
                nee_one,
                svm_split,
                eff_max_b,
                sort_rays,
                sort_materials,
                guiding,
                guide_continue,
                guide_idle_fit: guide_idle_fit || slice_fit,
                first_local,
                pipes: WfPipes {
                    refill: p_refill,
                    resolve: p_resolve,
                    sort_count: p_sort_count,
                    sort_prefix: p_sort_prefix,
                    sort_scatter: p_sort_scatter,
                    msort_count: p_msort_count,
                    msort_prefix: p_msort_prefix,
                    msort_scatter: p_msort_scatter,
                    guide_record: p_guide_record,
                    guide_fit: p_guide_fit,
                    isect: p_isect,
                    shade_simple: p_shade_simple,
                    shade_svm: p_shade_svm,
                    shade_ext: p_shade_ext,
                    shade_svm_hair: p_shade_svm_hair,
                    ser,
                    shadow_u: p_shadow_u,
                    shadow_m: p_shadow_m,
                    exit: p_exit,
                },
                cnt_buf,
                hash_buf,
                hash_bytes,
            },
            after: WfAfter { idle_guiding, guide_idle_fit, slice_guiding, slice_fit, furnace },
            cam,
            clear_hash_cache,
            run: None,
        };
        self.run_wavefront(Box::new(job), until)
    }

    /// The batches of `job`, from where it is: to its end, or until `until` has passed, and then the rest is put by
    /// (`wf_paused`) with nothing in flight.
    fn run_wavefront(&mut self, mut job: Box<WfJob>, until: Option<std::time::Instant>) -> Result<(), String> {
        let mut ring = match self.wf_ring.take() {
            Some(r) => r,
            None => CmdRing::new(&self.ctx)?,
        };
        let mut ts = self.gpu_ts.take();
        if let Some(t) = ts.as_mut().filter(|_| job.run.is_none()) {
            t.report("previous frame (no readback)");
        }
        let t_trace = std::time::Instant::now();
        let res = self.record_wavefront_batches(&mut ring, &mut ts, &job, until);
        let drained = ring.wait_all(&self.ctx);
        self.last_timings.trace_ms += t_trace.elapsed().as_secs_f64() * 1000.0;
        if let Some(t) = ts.as_mut() {
            for slot in 0..crate::vk_ctx::CMD_RING_SLOTS {
                t.collect(&self.ctx, slot);
            }
        }
        self.wf_ring = Some(ring);
        self.gpu_ts = ts;
        let stopped = res?;
        drained?;
        if stopped.is_some() {
            job.run = stopped;
            self.wf_paused = Some(job);
            return Ok(());
        }
        let WfAfter { idle_guiding, guide_idle_fit, slice_guiding, slice_fit, furnace } = job.after;
        let total_spp = job.plan.total_spp;
        if idle_guiding {
            self.idle_guide_live = true;
            self.idle_guide_spp = if guide_idle_fit { 0 } else { self.idle_guide_spp.saturating_add(total_spp) };
        }
        if slice_guiding {
            self.slice_guide_live = true;
            self.slice_guide_spp = if slice_fit { 0 } else { self.slice_guide_spp.saturating_add(total_spp) };
        }

        self.frame_index = self.frame_index.wrapping_add(total_spp);
        self.accum_index = self.accum_index.wrapping_add(total_spp);
        self.last_mode_pathtrace = true;
        self.last_was_furnace = furnace;
        Ok(())
    }

    /// Records and submits a streaming wavefront render through `ring`, timing the stages into `ts` when it is
    /// Some. A render is rounds of at most WF_ROUND_SPP samples per active pixel; a round is batches of S path
    /// steps (refill -> [sort] -> intersect -> shade -> shadow + exit) until its work is done, then csWfResolve
    /// turns the sums into means, runs the adaptive test and compacts the active list. The host learns that a
    /// round is done from the status counters of the batch before the one just submitted (one batch of lag, no
    /// stall), or from the step bound ceil(W * L / P) + L. Returns once the last batch is submitted (the caller
    /// drains the ring), or, a batch or more after `until` has passed, with where the render is.
    fn record_wavefront_batches(
        &mut self,
        ring: &mut CmdRing,
        ts: &mut Option<GpuTimestamps>,
        job: &WfJob,
        until: Option<std::time::Instant>,
    ) -> Result<Option<WfRun>, String> {
        let WfBatchPlan {
            width,
            height,
            total_spp,
            reset_accum,
            pool,
            shadow_cap_u,
            shadow_cap_m,
            b0_split_bits,
            mnee_q,
            svm_on,
            ext_split,
            nee_one,
            svm_split,
            eff_max_b,
            sort_rays,
            sort_materials,
            guiding,
            guide_continue,
            guide_idle_fit,
            first_local,
            pipes: p,
            cnt_buf,
            hash_buf,
            hash_bytes,
        } = job.plan;
        let gx = width.div_ceil(8);
        let gy = height.div_ceil(8);
        let frame_px = (width as u64) * (height as u64);
        // rounds: WF_ROUND_SPP samples each (the adaptive test's 8-sample checkpoints), the last one the rest
        // (Wave 24: 16 on a long fixed-spp render, wf_round_spp)
        let round_spp = wf_round_spp(total_spp, self.noise_threshold, guiding);
        let mut sched: Vec<u32> = Vec::new();
        let mut left = total_spp;
        while left > 0 {
            let r = left.min(round_spp);
            sched.push(r);
            left -= r;
        }
        let num_rounds = sched.len();
        // L = most steps one path takes (bounces 0..=eff_max_b); S = steps per batch: sized by how long the last batch
        // held the GPU (wf_next_steps), up to most_steps
        let path_steps = (eff_max_b + 1) as u64;
        let most_steps = (eff_max_b + 2).clamp(4, 16);
        let batch_ms = if self.wf_interactive { WF_LIVE_BATCH_TARGET_MS } else { WF_BATCH_TARGET_MS };
        // Upper bound of a round's steps: every slot is busy while work is left (a slot freed in step j is
        // refilled and traced in step j + 1), so a round of W items ends within ceil(W * L / P) + L steps.
        // (W <= P: every item starts in step 0 and ends within L steps)
        let round_cap = |spp: u32| -> u32 {
            let work = frame_px * spp as u64;
            let p = pool.max(1) as u64;
            let steps = if work <= p { path_steps } else { (work * path_steps).div_ceil(p) + path_steps };
            steps.clamp(1, u32::MAX as u64) as u32
        };
        let lock = self.lock_accum;
        let (noise_threshold, adaptive_min_samples) = (self.noise_threshold, self.adaptive_min_samples);
        let status_rb = self.wf_status_rb.buffer;
        let status_ptr = self.wf_status_rb.mapped as *const u32;
        let svm_bit = if svm_on { 1u32 << 9 } else { 0 };
        let mnee_bit = if mnee_q { 1u32 << 10 } else { 0 };
        let ext_bit = if ext_split { 1u32 << 11 } else { 0 };
        let nee_one_bit = if nee_one { 1u32 << 12 } else { 0 };
        let svm_split_bit = if svm_split { 1u32 << 13 } else { 0 };
        // Wave 24: Russian roulette from bounce 2 on diffuse / glossy bounces (wavefront.slang WF_P2_RR_LATE);
        // ROSTRUM_RT_RR_EARLY=0 keeps every bounce safe until 4 as before
        // Wave 24: no one reads this render's albedo / normal guides (wavefront.slang WF_P2_NO_GUIDES, exit only)
        let no_guides_bit = if self.wf_skip_guides && (self.aov_mask & (1u32 << 22)) == 0 && !self.line_needs_normals() {
            1u32 << 15
        } else {
            0
        };
        // Wave 24: adaptive sampling off: no one reads the even / odd luminance sums (wavefront.slang WF_P2_NO_LUM)
        let no_lum_bit = if !(self.noise_threshold > 0.0) { 1u32 << 16 } else { 0 };
        // Wave 25: nobody reads the diffuse / specular split either (the same frame as no_guides_bit, and no adaptive
        // test, whose diffShare reads it): shadow rays and path exits add both to one sum (wavefront.slang
        // WF_P2_ONE_SUM, 3 atomics instead of 6). ROSTRUM_RT_ONE_SUM=0 keeps the split.
        let one_sum_bit = if no_guides_bit != 0
            && no_lum_bit != 0
            && std::env::var("ROSTRUM_RT_ONE_SUM").map(|v| v.trim() != "0").unwrap_or(true)
        {
            1u32 << 17
        } else {
            0
        };
        // LUNA-NEXT rank 3: the shade queues that launch on the ray-tracing pipeline (wavefront.slang WF_P2_SER_*:
        // intersect writes their args as raygen widths); their writes and indirect reads join every barrier below
        let ser_bits = wf_ser_bits(p.ser.map(|l| l.is_some()));
        let sh_stage = if ser_bits != 0 {
            vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR
        } else {
            vk::PipelineStageFlags2::COMPUTE_SHADER
        };
        let cnt_addr = self.wf_counters_buf.device_address;
        // the M3 material sort groups the non-SER active shade queues; when hardware reorders every active queue it is
        // only cost
        let all_ser = p.ser[0].is_some()
            && (!ext_split || p.ser[1].is_some())
            && (!svm_on || (p.ser[2].is_some() && (!svm_split || p.ser[3].is_some())));
        let sort_materials = sort_materials && !all_ser;
        let rr_late_bit = if std::env::var("ROSTRUM_RT_RR_EARLY").map(|v| v.trim() == "0").unwrap_or(false) {
            1u32 << 14
        } else {
            0
        };

        let WfRun {
            mut prelude,
            mut round,
            mut round_steps,
            mut finishing,
            mut par,
            mut slot_round,
            mut steps_per_batch,
            mut heaviest_ms,
            mut gp,
            mut photon_map_spp,
            mut clear_hash_cache,
        } = job.run.unwrap_or(WfRun {
            prelude: WfPrelude::Init(sched[0]),
            round: 0,
            round_steps: 0,
            finishing: false,
            par: (0, 0),
            slot_round: [None; crate::vk_ctx::CMD_RING_SLOTS],
            steps_per_batch: most_steps.min(WF_FIRST_STEPS),
            heaviest_ms: 0.0,
            gp: self.guide_params_cpu,
            photon_map_spp: 0,
            clear_hash_cache: job.clear_hash_cache,
        });
        // each ring slot's last batch: when it was submitted and its steps; and when the batch before the last one
        // waited for was done (a batch starts at the later of the two). 0 steps: not one of this call's, not timed
        let mut slot_sent = [(std::time::Instant::now(), 0u32); crate::vk_ctx::CMD_RING_SLOTS];
        let mut last_done = slot_sent[0].0;
        let guide_record_groups = (gp.misc[0].div_ceil(64)).max(1);
        let guide_fit_groups = (gp.table[0].div_ceil(64)).max(1);
        // Wave 15: a live caustic photon map is traced again at every round checkpoint with a fresh seed and the
        // next SPPM radius (Hachisuka & Jensen 2009: a new photon map per iteration). One map for a whole render
        // let every sample gather the same stray photons, so each one stayed a fixed bright disc of the gather
        // radius on walls and counters; now it is one round's noise and averages out like any other sample.
        let caustic_retrace = match self.caustic_round {
            Some(_) if num_rounds > 1 => {
                Some((self.extra_pipe("caustic_photon_clear")?, self.extra_pipe("caustic_photon_trace")?))
            }
            _ => None,
        };
        let caustic_params_vk = self.caustic_params_buf.buffer;
        let mut sent_any = false;

        loop {
            if sent_any && until.is_some_and(|t| std::time::Instant::now() >= t) {
                return Ok(Some(WfRun {
                    prelude,
                    round,
                    round_steps,
                    finishing,
                    par,
                    slot_round,
                    steps_per_batch,
                    heaviest_ms,
                    gp,
                    photon_map_spp,
                    clear_hash_cache,
                }));
            }
            sent_any = true;
            if self.cancel_flag.load(Ordering::Relaxed) {
                self.cancel_flag.store(false, Ordering::Relaxed);
                return Err("cancelled".into());
            }
            let do_clear_hash = clear_hash_cache && matches!(prelude, WfPrelude::Init(_));
            let this_prelude = std::mem::replace(&mut prelude, WfPrelude::None);
            // a round end with another round to come fits the guide: the next round samples the new fit
            // (b) an idle-refine frame fits at its last checkpoint too when its samples are due (guide_idle_fit)
            let guide_fit_now =
                guiding && matches!(this_prelude, WfPrelude::Checkpoint(_, next) if next > 0 || guide_idle_fit);
            if guide_fit_now {
                gp.table[2] = gp.table[2].wrapping_add(1);
                gp.table[3] |= GUIDE_FLAG_SAMPLE;
                if let WfPrelude::Checkpoint(done, _) = this_prelude {
                    gp.misc[1] = gp.misc[1].wrapping_add(done);
                }
            }
            let run_steps = !finishing;
            if round_steps == 0 {
                par = (0, 0);
            }
            // Wave 15: the next round's photon map parameters (fresh seed, next SPPM radius)
            if let WfPrelude::Checkpoint(done, _) = this_prelude {
                photon_map_spp = photon_map_spp.saturating_add(done);
            }
            let photon_params: Option<[u32; 20]> = match (caustic_retrace.is_some(), &this_prelude, self.caustic_round) {
                (true, WfPrelude::Checkpoint(_, next), Some((mut prm, r0)))
                    if *next > 0 && photon_map_spp >= CAUSTIC_RETRACE_SPP =>
                {
                    photon_map_spp = 0;
                    prm[4] = caustic_progressive_radius(r0, self.caustic_pass_index, 0.7).to_bits();
                    prm[17] = self.frame_index.wrapping_add(self.caustic_pass_index.wrapping_mul(0x9E37_79B9));
                    self.caustic_pass_index = self.caustic_pass_index.wrapping_add(1);
                    Some(prm)
                }
                _ => None,
            };

            // The slot's previous batch (two back) must be done before its timestamps are read and its command
            // buffer re-recorded.
            let slot = ring.next_slot();
            ring.wait_slot(&self.ctx, slot)?;
            if let Some(t) = ts.as_mut() {
                t.collect(&self.ctx, slot);
            }
            let ctx = &self.ctx;
            ring.submit(&self.ctx, |cmd| unsafe {
                let barrier_indirect = |cmd: vk::CommandBuffer| {
                    let mb = [vk::MemoryBarrier2::default()
                        .src_stage_mask(sh_stage)
                        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::DRAW_INDIRECT | sh_stage)
                        .dst_access_mask(vk::AccessFlags2::INDIRECT_COMMAND_READ | vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
                    let dep = vk::DependencyInfo::default().memory_barriers(&mb);
                    self.ctx.device.cmd_pipeline_barrier2(cmd, &dep);
                };
                let bind_push = |cmd: vk::CommandBuffer, pipe: vk::Pipeline, p0: u32, p1: u32, p2: u32| {
                    let push: [u32; 8] = [p0, p1, p2, pool, width, height, shadow_cap_u, shadow_cap_m];
                    self.ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout,
                        0,
                        &[self.desc_set],
                        &[],
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.pipe_layout,
                        wf_push_stages(&self.ctx),
                        0,
                        bytemuck::bytes_of(&push),
                    );
                };
                let indirect = |cmd: vk::CommandBuffer, args: u64| {
                    self.ctx.device.cmd_dispatch_indirect(cmd, cnt_buf, args * 4);
                };
                // a shade queue: its SER raygen launch (the args are its width in threads) or the compute kernel
                let shade = |cmd: vk::CommandBuffer, pipe: vk::Pipeline, ser: Option<crate::ser::SerLaunch>, p0: u32, p2: u32, args: u64| {
                    match ser {
                        Some(l) => {
                            let push: [u32; 8] = [p0, first_local, p2, pool, width, height, shadow_cap_u, shadow_cap_m];
                            crate::ser::record(
                                &self.ctx,
                                cmd,
                                l,
                                self.pipe_layout,
                                self.desc_set,
                                wf_push_stages(&self.ctx),
                                bytemuck::bytes_of(&push),
                                cnt_addr + args * 4,
                            );
                        }
                        None => {
                            bind_push(cmd, pipe, p0, first_local, p2);
                            indirect(cmd, args);
                        }
                    }
                };

                // Time ranges (no-ops unless ROSTRUM_RT_TIMESTAMPS=1)
                if let Some(t) = ts.as_mut() {
                    t.reset_region(ctx, cmd, slot);
                }
                let tsb = |ts: &mut Option<GpuTimestamps>| ts.as_mut().and_then(|t| t.begin(ctx, cmd, slot));
                let tse = |ts: &mut Option<GpuTimestamps>, q: Option<u32>, stage: TsStage| {
                    if let Some(t) = ts.as_mut() {
                        t.end(ctx, cmd, slot, q, stage);
                    }
                };

                // Order against the previous batch (still running when this one was recorded): a barrier covers
                // everything submitted earlier on the queue.
                let mb_prev = [vk::MemoryBarrier2::default()
                    .src_stage_mask(sh_stage | vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(
                        vk::PipelineStageFlags2::DRAW_INDIRECT
                            | sh_stage
                            | vk::PipelineStageFlags2::TRANSFER,
                    )
                    .dst_access_mask(
                        vk::AccessFlags2::INDIRECT_COMMAND_READ
                            | vk::AccessFlags2::SHADER_READ
                            | vk::AccessFlags2::SHADER_WRITE
                            | vk::AccessFlags2::TRANSFER_WRITE,
                    )];
                self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb_prev));

                let lock_bit = if lock { 4u32 } else { 0 };
                // Wave 8: the shot's noise threshold / min samples (bit 2 too when the threshold is 0)
                let adapt_bits = wf_adaptive_push_bits(noise_threshold, adaptive_min_samples);
                match this_prelude {
                    WfPrelude::Init(next) => {
                        // every counter, indirect arg and done counter starts at 0
                        self.ctx.device.cmd_fill_buffer(cmd, cnt_buf, 0, WF_COUNTERS_BYTES, 0);
                        // M4: the guide / ray-sort parameter block of this render; a guided render starts an
                        // empty table and sample count
                        self.ctx.device.cmd_update_buffer(cmd, self.guide_params_buf.buffer, 0, bytemuck::bytes_of(&gp));
                        if guiding && !guide_continue {
                            for b in [&self.guide_cells_buf, &self.guide_stats_buf, &self.guide_accum_buf, &self.guide_count_buf]
                                .into_iter()
                                .flatten()
                            {
                                self.ctx.device.cmd_fill_buffer(cmd, b.buffer, 0, vk::WHOLE_SIZE, 0);
                            }
                        }
                        if do_clear_hash {
                            self.ctx.device.cmd_fill_buffer(cmd, hash_buf, 0, hash_bytes, 0);
                        }
                        let mb = [vk::MemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
                        self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
                        let reset_bit = if reset_accum { 2u32 } else { 0 };
                        let q = tsb(ts);
                        bind_push(cmd, p.resolve, total_spp, reset_bit | lock_bit | adapt_bits, next << 16);
                        self.ctx.device.cmd_dispatch(cmd, gx, gy, 1);
                        tse(ts, q, TsStage::Accum);
                        barrier_indirect(cmd);
                    }
                    WfPrelude::Checkpoint(done, next) => {
                        let q = tsb(ts);
                        bind_push(cmd, p.resolve, total_spp, 1 | lock_bit | adapt_bits, done | (next << 16));
                        self.ctx.device.cmd_dispatch(cmd, gx, gy, 1);
                        tse(ts, q, TsStage::Accum);
                        barrier_indirect(cmd);
                        if guide_fit_now {
                            // M4: the round's training samples into the table, the per-cell fit, then an empty
                            // sample list and the advanced parameter block (fit index + 1, sampling on)
                            bind_push(cmd, p.guide_record, 0, 0, 0);
                            self.ctx.device.cmd_dispatch(cmd, guide_record_groups, 1, 1);
                            barrier_indirect(cmd);
                            bind_push(cmd, p.guide_fit, 0, 0, 0);
                            self.ctx.device.cmd_dispatch(cmd, guide_fit_groups, 1, 1);
                            let to_xfer = [vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                                .src_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                                .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                            self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_xfer));
                            // word 0 only: word 1 counts the claimed slots for the whole render (Rank 10 split cap)
                            if let Some(b) = self.guide_count_buf.as_ref() {
                                self.ctx.device.cmd_fill_buffer(cmd, b.buffer, 0, 4, 0);
                            }
                            self.ctx.device.cmd_update_buffer(cmd, self.guide_params_buf.buffer, 0, bytemuck::bytes_of(&gp));
                            let to_cs = [vk::MemoryBarrier2::default()
                                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
                            self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_cs));
                        }
                    }
                    WfPrelude::None => {}
                }

                // Wave 15: every path of the finished round has exited (the checkpoint resolve emptied the ray
                // queues), so the photon map can be rebuilt here for the next round's gathers.
                if let (Some(prm), Some((clear_pipe, trace_pipe))) = (photon_params.as_ref(), caustic_retrace) {
                    let to_xfer = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)];
                    self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_xfer));
                    self.ctx.device.cmd_update_buffer(cmd, caustic_params_vk, 0, bytemuck::cast_slice(&prm[..]));
                    let to_cs = [vk::MemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                        .dst_access_mask(vk::AccessFlags2::UNIFORM_READ | vk::AccessFlags2::SHADER_READ)];
                    self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&to_cs));
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout,
                        0,
                        &[self.desc_set],
                        &[],
                    );
                    self.ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, clear_pipe);
                    caustic_dispatch(&self.ctx.device, cmd, prm[14].wrapping_add(1)); // the head table
                    barrier_indirect(cmd);
                    self.ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, trace_pipe);
                    caustic_dispatch(&self.ctx.device, cmd, prm[12]); // photons this pass
                    barrier_indirect(cmd);
                }

                if run_steps {
                    let (mut a, mut e) = par;
                    for _ in 0..steps_per_batch {
                        let ew = 1 - e;
                        let q = tsb(ts);
                        bind_push(cmd, p.refill, total_spp, 0, a | (e << 8));
                        indirect(cmd, WFC_ARGS_REFILL);
                        tse(ts, q, TsStage::Gen);
                        barrier_indirect(cmd);

                        let mut ia = a;
                        if sort_rays {
                            let q = tsb(ts);
                            bind_push(cmd, p.sort_count, 0, 0, ia);
                            indirect(cmd, WFC_ARGS_ISECT);
                            barrier_indirect(cmd);
                            bind_push(cmd, p.sort_prefix, 0, 0, ia);
                            self.ctx.device.cmd_dispatch(cmd, 1, 1, 1);
                            barrier_indirect(cmd);
                            bind_push(cmd, p.sort_scatter, 0, 0, ia);
                            indirect(cmd, WFC_ARGS_ISECT);
                            tse(ts, q, TsStage::Sort);
                            barrier_indirect(cmd);
                            ia = 1 - ia;
                        }

                        let flags = ia
                            | b0_split_bits
                            | (ew << 8)
                            | svm_bit
                            | mnee_bit
                            | ext_bit
                            | nee_one_bit
                            | svm_split_bit
                            | rr_late_bit
                            | no_lum_bit
                            | one_sum_bit
                            | ser_bits;
                        let q = tsb(ts);
                        // p0: the render spp (>= 32: one fog light sample per camera ray, wavefront.slang)
                        bind_push(cmd, p.isect, total_spp, first_local, flags);
                        indirect(cmd, WFC_ARGS_ISECT);
                        tse(ts, q, TsStage::IsectInd);
                        barrier_indirect(cmd);

                        // M3: group the step's hits by material (into the rayQ[ia] region intersect consumed)
                        if sort_materials {
                            let q = tsb(ts);
                            bind_push(cmd, p.msort_count, 0, 0, flags);
                            indirect(cmd, WFC_ARGS_ISECT);
                            barrier_indirect(cmd);
                            bind_push(cmd, p.msort_prefix, 0, 0, flags);
                            self.ctx.device.cmd_dispatch(cmd, 1, 1, 1);
                            barrier_indirect(cmd);
                            bind_push(cmd, p.msort_scatter, 0, 0, flags);
                            indirect(cmd, WFC_ARGS_ISECT);
                            tse(ts, q, TsStage::Sort);
                            barrier_indirect(cmd);
                        }

                        // simple, extended and SVM shading run concurrently (one shared last-group epilogue); with
                        // timing on they are split by a barrier so each range is its own kernel
                        let q = tsb(ts);
                        shade(cmd, p.shade_simple, p.ser[0], 0, flags, WFC_ARGS_SIMPLE);
                        tse(ts, q, TsStage::ShadeSimple);
                        if ext_split {
                            // Wave 23: the extended queue (p0 = 1), timed with the simple kernel
                            if ts.is_some() {
                                barrier_indirect(cmd);
                            }
                            let q = tsb(ts);
                            shade(cmd, p.shade_ext, p.ser[1], 1, flags, WFC_ARGS_EXT);
                            tse(ts, q, TsStage::ShadeSimple);
                        }
                        if svm_on {
                            if ts.is_some() {
                                barrier_indirect(cmd);
                            }
                            let q = tsb(ts);
                            shade(cmd, p.shade_svm, p.ser[2], 0, flags, WFC_ARGS_SVM);
                            tse(ts, q, TsStage::ShadeSvm);
                            if svm_split {
                                // Wave 23: the hair SVM queue (p0 = 1), timed with the SVM kernel
                                if ts.is_some() {
                                    barrier_indirect(cmd);
                                }
                                let q = tsb(ts);
                                shade(cmd, p.shade_svm_hair, p.ser[3], 1, flags, WFC_ARGS_SVM_HAIR);
                                tse(ts, q, TsStage::ShadeSvm);
                            }
                        }
                        barrier_indirect(cmd);

                        // fused shadow queue, MNEE queue and path exits: independent atomic adds, no barriers
                        let q = tsb(ts);
                        bind_push(cmd, p.shadow_u, 0, 0, flags);
                        indirect(cmd, WFC_ARGS_SHADOW);
                        if mnee_q {
                            bind_push(cmd, p.shadow_m, 0, 1, flags);
                            indirect(cmd, WFC_ARGS_SHADOW_M);
                        }
                        tse(ts, q, TsStage::ShadowInd);
                        let q = tsb(ts);
                        // p0: the render spp (csWfExit re-derives the Gaussian pixel-filter weight for alpha)
                        bind_push(cmd, p.exit, total_spp, 0, (ew << 8) | no_guides_bit | no_lum_bit | one_sum_bit);
                        indirect(cmd, WFC_ARGS_EXIT);
                        tse(ts, q, TsStage::Accum);
                        barrier_indirect(cmd);

                        // shade appended the continuing paths to rayQ[1 - ia]; this step's exits are the next
                        // step's free slots
                        a = 1 - ia;
                        e = ew;
                    }
                    par = (a, e);
                }

                // the round status (pending, work, cursor, active pixels) for the host, one batch later
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
                self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
                let region = [vk::BufferCopy { src_offset: WFC_STATUS * 4, dst_offset: (slot * 16) as u64, size: 16 }];
                self.ctx.device.cmd_copy_buffer(cmd, cnt_buf, status_rb, &region);
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)];
                self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb));
            })?;

            if do_clear_hash {
                self.hash_cache_dirty = false;
                clear_hash_cache = false;
            }
            if finishing {
                self.progress_done.store(1.0f32.to_bits(), Ordering::Relaxed);
                // (b) the next idle frame starts from this frame's fit state (it continues the same table)
                if guiding {
                    self.guide_params_cpu = gp;
                }
                return Ok(None);
            }
            slot_round[slot] = Some(round);
            slot_sent[slot] = (std::time::Instant::now(), steps_per_batch);
            round_steps = round_steps.saturating_add(steps_per_batch);

            // The batch before this one (the other ring slot): its status says whether this round's work is done.
            let mut round_done = round_steps >= round_cap(sched[round]);
            let mut all_converged = false;
            let other = (slot + 1) % crate::vk_ctx::CMD_RING_SLOTS;
            if slot_round[other] == Some(round) {
                ring.wait_slot(&self.ctx, other)?;
                let (sent, steps) = slot_sent[other];
                if steps > 0 {
                    let done = std::time::Instant::now();
                    let ms = done.duration_since(sent.max(last_done)).as_secs_f64() * 1000.0;
                    last_done = done;
                    steps_per_batch = wf_next_steps(steps, ms, most_steps, batch_ms);
                    heaviest_ms = heaviest_ms.max(ms / steps as f64);
                }
                let st = unsafe { std::slice::from_raw_parts(status_ptr.add(other * 4), 4) };
                let (pending, work, cursor) = (st[0], st[1], st[2]);
                if pending == 0 {
                    round_done = true;
                    all_converged = work == 0;
                }
                let frac_round = if work > 0 { cursor as f32 / work as f32 } else { 1.0 };
                let frac = ((round as f32 + frac_round) / num_rounds as f32).clamp(0.0, 1.0);
                self.progress_done.store(frac.to_bits(), Ordering::Relaxed);
            }
            if round_done {
                let done = sched[round];
                round += 1;
                round_steps = 0;
                steps_per_batch = wf_round_first_steps(steps_per_batch, heaviest_ms, most_steps, batch_ms);
                heaviest_ms = 0.0;
                if all_converged {
                    // every pixel passed the adaptive test: no later round has work
                    round = num_rounds;
                }
                let next = if round < num_rounds { sched[round] } else { 0 };
                prelude = WfPrelude::Checkpoint(done, next);
                finishing = round >= num_rounds;
                let frac = (round as f32 / num_rounds as f32).clamp(0.0, 1.0);
                self.progress_done.store(frac.to_bits(), Ordering::Relaxed);
            }
        }
    }

    /// Render a frame with native Vulkan NVIDIA DLSS 4.5 Ray Reconstruction:
    /// traces `spp` at optimal DLSS input resolution (e.g. 720p -> 1080p Quality or 1080p DLAA)
    /// with 64-phase Halton jitter + unjittered motion vectors + PBR specular albedo + specular hit distance,
    /// runs optional warm-up pre-roll on cut/frame-0, then evaluates DLSS-RR into full output resolution.
    pub fn render_pathtrace_dlss_rr(
        &mut self,
        out_w: u32,
        out_h: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        spp: u32,
        max_bounces: u32,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.require_rt()?;
        if !self.dlss_rr_tried {
            self.dlss_rr_tried = true;
            match crate::dlss_rr::DlssRrState::new(&self.ctx) {
                Ok(state) => self.dlss_rr = Some(state),
                Err(e) => {
                    eprintln!("[rostrum-rt] DLSS-RR unavailable: {e}");
                    return Err(e);
                }
            }
        }
        let mode = crate::dlss_rr::DlssRrMode::from_env();
        let preset = crate::dlss_rr::preset_from_env();
        let (in_w, in_h) = {
            let dlss = self.dlss_rr.as_ref().ok_or("DLSS-RR unavailable")?;
            dlss.optimal_input_size(out_w, out_h, mode)
        };

        // Ensure targets & interactive guide images (gGbufMotion, gSvgfScratchA) at input resolution
        self.ensure_targets(in_w, in_h)?;
        self.ensure_images(DLSS)?;
        self.free_oidn_shared_buf();

        let remap = Mat4::from_cols(
            Vec4::new(1.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.5, 0.0),
            Vec4::new(0.0, 0.0, 0.5, 1.0),
        );
        let proj_vk = remap * proj_mat;
        let view_proj = proj_vk * view_mat;
        let inv_view = view_mat.inverse();
        let eye = inv_view.col(3).truncate();
        let fwd = (-inv_view.col(2).truncate()).normalize_or_zero();

        let force_reset = std::env::var("ROSTRUM_RT_DLSS_RESET")
            .map(|v| v == "1" || v == "true")
            .unwrap_or(false);
        let cut_detected = self.dlss_frame_idx == 0
            || !self.has_prev_view_proj
            || self.dlss_last_mode != (mode as i32)
            || self.dlss_last_dims != (out_w, out_h)
            || (eye - self.dlss_last_eye).length() > 10.0
            || fwd.dot(self.dlss_last_fwd) < 0.7;
        let is_reset = force_reset || cut_detected;

        let warmup = if is_reset {
            crate::dlss_rr::warmup_frames_from_env()
        } else {
            0
        };
        let total_passes = warmup + 1;
        let saved_prev_vp = if is_reset || !self.has_prev_view_proj {
            view_proj
        } else {
            self.prev_view_proj
        };

        let t_total = std::time::Instant::now();
        let mut out_color: Option<Vec<f32>> = None;
        let mut dlss_ms = 0.0f64;

        self.ensure_cinema_post();
        self.dlss_rr_active = true;
        let run_res: Result<(), String> = (|| {
            for pass in 0..total_passes {
                let is_last = pass + 1 == total_passes;
                let jitter = crate::dlss_rr::halton_jitter(self.dlss_frame_idx);
                self.dlss_jitter = jitter;
                // Static pre-roll warm-up uses zero camera MV; real frame uses true prev_view_proj
                self.prev_view_proj = if is_last { saved_prev_vp } else { view_proj };

                self.render_pathtrace_impl(
                    in_w,
                    in_h,
                    view_mat,
                    proj_mat,
                    spp.max(1),
                    max_bounces.max(1),
                    false,
                    true,
                    false,
                )?;

                let t_dlss = std::time::Instant::now();
                let mut dlss = self.dlss_rr.take().ok_or("DLSS-RR missing")?;
                let eval_res = {
                    let t = self.targets.as_ref().ok_or("No frame targets")?;
                    let gbuf_motion = t.need(Img::Motion)?;
                    let spec_alb = t.need(Img::ScratchA)?;
                    dlss.evaluate_and_readback(
                        &self.ctx,
                        in_w,
                        in_h,
                        out_w,
                        out_h,
                        mode,
                        preset,
                        &t.out_color,
                        t.need(Img::Albedo)?,
                        gbuf_motion,
                        &t.out_depth,
                        spec_alb,
                        t.need(Img::SpecHist)?,
                        jitter,
                        is_reset && pass == 0,
                        view_mat,
                        proj_vk,
                        is_last,
                        if is_last { self.cinema_post.as_mut() } else { None },
                        self.dlss_frame_idx,
                    )
                };
                self.dlss_rr = Some(dlss);
                dlss_ms += t_dlss.elapsed().as_secs_f64() * 1000.0;

                if is_last {
                    out_color = eval_res?;
                } else {
                    let _ = eval_res?;
                }
                self.dlss_frame_idx = self.dlss_frame_idx.wrapping_add(1);
            }
            Ok(())
        })();
        self.dlss_rr_active = false;
        self.dlss_jitter = [0.0, 0.0];
        run_res?;

        self.prev_view_proj = view_proj;
        self.has_prev_view_proj = true;
        self.end_frame_motion();
        self.dlss_last_eye = eye;
        self.dlss_last_fwd = fwd;
        self.dlss_last_mode = mode as i32;
        self.dlss_last_dims = (out_w, out_h);

        // Read back & nearest-upscale depth to output resolution (fast, < 1ms)
        self.ensure_shown()?;
        let depth_out = {
            let t = self.targets.as_ref().ok_or("No frame targets")?;
            let depth = t.shown()?.1;
            self.ctx.submit_one_shot(|cmd| unsafe {
                GpuImage::transition(&self.ctx, cmd, t.out_depth.image, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: in_w, height: in_h, depth: 1 })];
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    t.out_depth.image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    depth.buffer,
                    &region,
                );
                GpuImage::transition(&self.ctx, cmd, t.out_depth.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
            })?;
            let in_dep = unsafe {
                std::slice::from_raw_parts(depth.mapped as *const f32, (in_w as usize) * (in_h as usize))
            };
            if in_w == out_w && in_h == out_h {
                in_dep.to_vec()
            } else {
                let mut dep = vec![1.0f32; (out_w as usize) * (out_h as usize)];
                for oy in 0..out_h as usize {
                    let iy = (oy * (in_h as usize)) / (out_h as usize);
                    let src_row = &in_dep[iy * (in_w as usize)..(iy + 1) * (in_w as usize)];
                    let dst_row = &mut dep[oy * (out_w as usize)..(oy + 1) * (out_w as usize)];
                    for ox in 0..out_w as usize {
                        let ix = (ox * (in_w as usize)) / (out_w as usize);
                        dst_row[ox] = src_row[ix];
                    }
                }
                dep
            }
        };

        if std::env::var_os("ROSTRUM_RT_PROFILE").is_some() {
            eprintln!(
                "[rostrum-rt-prof] DLSS-RR {}x{}->{}x{} {}spp passes={} reset={} dlss={:.2}ms total={:.2}ms",
                in_w,
                in_h,
                out_w,
                out_h,
                spp,
                total_passes,
                is_reset,
                dlss_ms,
                t_total.elapsed().as_secs_f64() * 1000.0,
            );
        }

        let color = out_color.ok_or("DLSS-RR returned no color")?;
        Ok((color, depth_out))
    }

    /// Denoise the idle path-traced accumulation (OIDN, albedo + normal guides) and keep the result
    /// in `idle_dn_buf` (RGBA32F, width*height) so it can be shown until the next denoise.
    /// Keeps the accumulation's means (out_color as the trace left it) before the viewport draws a display picture
    /// over them. Once per frame: a second overlay (lines over the held picture) keeps nothing more.
    fn keep_accumulation(&mut self) -> Result<(), String> {
        if self.display_over_accum {
            return Ok(());
        }
        let Some((w, h)) = self.targets.as_ref().map(|t| (t.width, t.height)) else {
            return Ok(());
        };
        if self.accum_keep.as_ref().map_or(true, |k| k.width != w || k.height != h) {
            if let Some(old) = self.accum_keep.take() {
                self.ctx.wait_in_flight()?;
                old.destroy(&self.ctx);
            }
            let keep = GpuImage::new_2d(
                &self.ctx,
                w,
                h,
                vk::Format::R32G32B32A32_SFLOAT,
                vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST,
                false,
            )?;
            self.ctx.submit_one_shot(|cmd| {
                GpuImage::transition(&self.ctx, cmd, keep.image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            })?;
            self.accum_keep = Some(keep);
        }
        let (src, dst) = (self.targets.as_ref().unwrap().out_color.image, self.accum_keep.as_ref().unwrap().image);
        self.ctx.submit_one_shot(|cmd| unsafe { copy_color_general(&self.ctx, cmd, src, dst, w, h) })?;
        self.display_over_accum = true;
        Ok(())
    }

    /// Puts the kept accumulation back into out_color (keep_accumulation), if a display picture went over it.
    fn restore_accumulation(&mut self) -> Result<(), String> {
        if !std::mem::take(&mut self.display_over_accum) {
            return Ok(());
        }
        let (Some(t), Some(k)) = (self.targets.as_ref(), self.accum_keep.as_ref()) else {
            return Ok(());
        };
        // (new targets of another size since: a new picture, nothing to continue)
        if (k.width, k.height) != (t.width, t.height) {
            return Ok(());
        }
        let (src, dst, w, h) = (k.image, t.out_color.image, t.width, t.height);
        self.ctx.submit_one_shot(|cmd| unsafe { copy_color_general(&self.ctx, cmd, src, dst, w, h) })
    }

    /// The viewport's held denoised picture (idle_dn_buf) shown in out_color, the accumulation kept under it.
    fn show_held_picture(&mut self, width: u32, height: u32) -> Result<(), String> {
        let Some(dn_buf) = self.idle_dn_buf.as_ref().map(|d| d.buffer) else {
            return Ok(());
        };
        self.keep_accumulation()?;
        self.ctx.submit_one_shot(|cmd| unsafe {
            let t = self.targets.as_ref().unwrap();
            let img = t.out_color.image;
            GpuImage::transition(&self.ctx, cmd, img, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width, height, depth: 1 })];
            self.ctx.device.cmd_copy_buffer_to_image(cmd, dn_buf, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &region);
            GpuImage::transition(&self.ctx, cmd, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::GENERAL);
        })
    }

    fn idle_denoise_capture(&mut self, width: u32, height: u32) -> Result<(), String> {
        // the held picture without lines: the Rendered view's line pass draws them over it on the GPU (line_pt)
        let (color, _depth) = self.readback_color_and_depth_unlined(true)?;
        if self.oidn.is_none() {
            return Err("OIDN unavailable".into());
        }
        let bytes = (width as u64) * (height as u64) * 16;
        if (color.len() as u64) * 4 != bytes {
            return Err("denoised size mismatch".into());
        }
        if self.idle_dn_buf.as_ref().map_or(true, |b| b.size < bytes || b.mapped.is_null()) {
            if let Some(b) = self.idle_dn_buf.take() {
                let _ = self.ctx.wait_in_flight();
                b.destroy(&self.ctx);
            }
            self.idle_dn_buf = Some(GpuBuffer::new(
                &self.ctx,
                bytes,
                // TRANSFER_DST too: the DLSS-RR hand-over copies the presented picture in (hold_presented_picture)
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                false,
            )?);
        }
        let dn = self.idle_dn_buf.as_ref().unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(color.as_ptr() as *const u8, dn.mapped, bytes as usize);
        }
        self.idle_dn_samples = self.accum_index.max(1);
        Ok(())
    }

    pub fn render_interactive(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        enable_gi: bool,
        enable_svgf: bool,
        reset_history: bool,
    ) -> Result<(), String> {
        self.render_interactive_ex(
            width,
            height,
            view_mat,
            proj_mat,
            enable_gi,
            enable_svgf,
            reset_history,
            false,
        )
    }

    pub fn render_interactive_ex(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        enable_gi: bool,
        enable_svgf: bool,
        reset_history: bool,
        direct_gl: bool,
    ) -> Result<(), String> {
        let was = self.wf_interactive;
        self.wf_interactive = true;
        self.first_light.drew = false;
        self.refining = false;
        if self.kept_size().is_some() && self.ctx.vram_free_headroom() < self.ctx.vram_safety_reserve() {
            self.give_up_sizes(); // before anything a picture needs is
        }
        let from = std::time::Instant::now();
        let res = self.render_interactive_frame(
            width,
            height,
            view_mat,
            proj_mat,
            enable_gi,
            enable_svgf,
            reset_history,
            direct_gl,
        );
        if let Some(t) = self.live_times.as_mut() {
            t.frame(from.elapsed().as_secs_f64() * 1000.0, self.ctx.async_waits_us());
        }
        self.wf_interactive = was;
        if res.is_ok() && !self.first_light.drew {
            self.first_light = Default::default(); // another picture is shown now
        }
        if res.is_ok() && !self.refining && self.accel_policy(false) == AccelPolicy::Build {
            self.count_traced_picture();
        }
        self.say_held();
        res
    }

    fn render_interactive_frame(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        enable_gi: bool,
        enable_svgf: bool,
        reset_history: bool,
        direct_gl: bool,
    ) -> Result<(), String> {
        // Solid / wireframe / material view (or no hardware RT): Luna Raster, no BLAS / TLAS (accel_policy).
        if self.accel_policy(false) != AccelPolicy::Build {
            return self.render_raster(width, height, view_mat, proj_mat, direct_gl);
        }
        self.count_unshadowed()?;
        self.last_timings = RtFrameTimings::default();
        self.outline_shown = None;
        self.ensure_targets(width, height)?;
        self.ensure_aov_buf(width, height)?;
        self.all_opaque_scene = self.meshes.values().all(|m| m.opaque && (m.object_id & 0xC000_0000) == 0)
            && self.materials.iter().all(|m| {
                m.base_color_alpha[3] >= 0.999
                    && m.coat_params[3] < 0.05
                    && m.tex_ids1[1] == TEX_NONE
                    && (m.tex_ids1[2] & 8) == 0
            });
        let t_prof0 = std::time::Instant::now();
        let was_scene_dirty = self.scene_dirty;
        let was_tlas_dirty = self.tlas_dirty;
        let was_mat_dirty = self.materials_dirty;
        let was_light_dirty = self.lights_dirty;
        self.rebuild_scene_if_dirty()?;
        if std::env::var_os("ROSTRUM_RT_PROFILE").is_some() {
            eprintln!(
                "[rostrum-rt-prof] rebuild={:.2}ms (scene={} tlas={} mat={} light={})",
                t_prof0.elapsed().as_secs_f64() * 1000.0,
                was_scene_dirty,
                was_tlas_dirty,
                was_mat_dirty,
                was_light_dirty,
            );
        }

        let cam_moved = self.camera_sig_moved(view_mat, proj_mat);
        let mut reset_history = reset_history;
        if reset_history || cam_moved {
            self.still_frames = 0;
        } else if self.idle_refine_enabled {
            self.still_frames = self.still_frames.saturating_add(1);
        }
        if self.still_frames <= 1 {
            self.leave_still(); // the view turned, or the scene changed
        }

        let held = self.asked_view.replace([view_mat, proj_mat]) == Some([view_mat, proj_mat]) && !reset_history;
        if !held {
            self.first_light = Default::default();
        }
        self.ask_first_light();

        // Live viewport AI denoise (DLSS 4.5 RR) on an RTX GPU, else SVGF + OIDN idle refine (below) as before
        let dlss_vp = self.viewport_dlss_mode != crate::dlss_rr::ViewportDlssMode::Off
            && self.viewport_dlss_eligible()
            && self.supports_dlss_rr();
        if !dlss_vp && self.vp_dlss_active {
            self.leave_viewport_dlss();
            reset_history = true; // SVGF's history is from before DLSS-RR took over
        }
        // DLSS-RR hands over to progressive path tracing + OIDN later (its own picture is clean at once), and only
        // where OIDN works (else DLAA keeps converging)
        let idle_start: u32 = if !dlss_vp {
            24
        } else if self.idle_dn_off {
            u32::MAX
        } else {
            crate::dlss_rr::HANDOFF_TO_PATHTRACE_STILL
        };

        // The live view's own kernels are still being compiled (a new machine: minutes; trace_kernels.rs LIVE): the path
        // tracer's, a sixth of them, draw the still view at once, and until they are there a small one of its own
        // (first_light.rs). A moving view is Material's meanwhile (the host's).
        let live_missing = !dlss_vp && self.idle_refine_enabled && !self.idle_pt_off && !self.live_kernels_there()?;
        self.live_missing = live_missing;
        if live_missing {
            self.stand_in_ahead();
            if !held {
                self.still_frames = 0;
                self.kernels_pending = true;
                return Err(KERNELS_PENDING.into());
            }
            self.still_frames = self.still_frames.max(idle_start);
        }

        // Seamless idle-to-progressive path-traced refinement after holding still `idle_start` frames
        // (the window's: a share of it at each ask, so the window goes on answering)
        if self.idle_refine_enabled
            && !self.idle_pt_off
            && self.still_frames >= idle_start
            && direct_gl
            && self.no_wait
            && self.sem_ready.is_some()
        {
            let drawn = self.still_picture(width, height, view_mat, proj_mat, !live_missing);
            let Err(e) = drawn else { return Ok(()) };
            self.leave_still();
            // its kernels are still being compiled: the live picture stays, or there is none yet and the first light draws;
            // and this frame is asked for again
            if self.kernels_pending {
                self.still_frames = idle_start - 1;
                if !live_missing {
                    return Err(e);
                }
                return self.first_light_instead(e, held, width, height, view_mat, proj_mat, direct_gl);
            }
            // (a lost device takes every later call with it; any other failure turns refining off, as below)
            if !e.contains("lost") {
                eprintln!("[rostrum-rt] viewport refine off: {e} (the live picture stays)");
                self.idle_pt_off = true;
                self.idle_dn_samples = 0;
                self.still_frames = 0;
            }
            return Err(e);
        }
        if self.idle_refine_enabled && !self.idle_pt_off && self.still_frames >= idle_start {
            let first_pt = self.still_frames == idle_start;
            let spp_idle = if first_pt { 4 } else { 2 };
            let use_async = direct_gl && self.sem_ready.is_some();
            // Viewport denoise, as Blender's: from IDLE_DN_START samples OIDN (albedo + normal guides)
            // cleans the accumulated picture, again each time the sample count doubles; between those,
            // the last clean picture is held on screen while path tracing keeps accumulating under it.
            let accum_after = (if first_pt { 0u32 } else { self.accum_index }).saturating_add(spp_idle);
            if first_pt || accum_after < self.idle_dn_samples {
                self.idle_dn_samples = 0; // new still view or the scene changed: the held picture is stale
            }
            // From DLSS-RR: its last (clean) picture is held as the "denoised" one until OIDN's first is ready, so the
            // hand-over never shows the noisy accumulation (1 = due again at IDLE_DN_START samples)
            if first_pt && dlss_vp && self.vp_dlss_active {
                match self.hold_presented_picture(width, height) {
                    Ok(()) => self.idle_dn_samples = 1,
                    Err(e) => eprintln!("[rostrum-rt] viewport hand-over: {e}"),
                }
            }
            // From the first light the same way: its last picture stays up until the path tracer's own is clean
            if first_pt && self.first_light.samples > 0 && self.path_kernels_there() {
                let clean = self.first_light.denoised > 0;
                if clean || self.hold_presented_picture(width, height).is_ok() {
                    self.idle_dn_samples = 1;
                }
            }
            let dn_due = !self.idle_dn_off
                && accum_after >= IDLE_DN_START
                && (self.idle_dn_samples == 0 || accum_after >= self.idle_dn_samples.saturating_mul(2));
            let hold = dn_due || self.idle_dn_samples > 0;
            // While a clean picture is shown, path trace synchronously so it can be put back over the
            // noisy accumulation before the GL side is told the frame is ready.
            // (b) idle-refine frames train path guiding (and sample it after the first fit); moving frames never do
            self.idle_guide_frame = true;
            // the Line Style draws on this frame after it is traced (and denoised): traced synchronously then, the
            // GL side told once the lines are on (below)
            let lined = self.line_style.draws() && !self.line_pt_failed;
            // (and so an outline to draw: against its depth, in the submission that signals)
            self.prepare_outline_traced(width, height, view_mat, proj_mat, use_async, true);
            let outlined = self.raster.as_ref().is_some_and(|r| r.outline.due());
            let traced = self.render_pathtrace_impl(
                width,
                height,
                view_mat,
                proj_mat,
                spp_idle,
                4,
                false,
                first_pt,
                use_async && !hold && !lined && !outlined,
            );
            self.idle_guide_frame = false;
            if let Err(e) = traced {
                // its kernels are still being compiled: the live picture stays, or there is none yet and the first light
                // draws; and this frame is asked for again
                if self.kernels_pending {
                    self.still_frames = self.still_frames.saturating_sub(1);
                    if !live_missing {
                        return Err(e);
                    }
                    self.still_frames = idle_start - 1; // the path tracer's mean starts at its first picture
                    return self.first_light_instead(e, held, width, height, view_mat, proj_mat, direct_gl);
                }
                // a lost device takes every later call with it (nothing to fall back to here); any other failure
                // (out of memory, a pipeline) turns refine off and the next frames show the live picture
                if !e.contains("lost") {
                    eprintln!("[rostrum-rt] viewport refine off: {e} (the live picture stays)");
                    self.idle_pt_off = true;
                    self.idle_dn_samples = 0;
                    self.still_frames = 0;
                }
                return Err(e);
            }
            self.end_frame_motion();
            if hold {
                if dn_due {
                    if let Err(e) = self.idle_denoise_capture(width, height) {
                        eprintln!("[rostrum-rt] viewport denoise off: {e}");
                        self.idle_dn_off = true;
                        self.idle_dn_samples = 0;
                    }
                }
                if self.idle_dn_samples > 0 {
                    self.show_held_picture(width, height)?;
                    if !dlss_vp {
                        self.trim_held_still();
                    }
                }
            }
            // The Line Style on the shown picture (sample 0's ids in AOV 8, the mean normal guide, the window depth), the
            // accumulation kept first (keep_accumulation) for the next frame to continue from
            if lined {
                if let Some((pack, push)) = self.line_pt_prepare(width, height, crate::line_gpu::PACK_WAVEFRONT) {
                    self.keep_accumulation()?;
                    let l = self.line_pt.as_ref().unwrap();
                    self.ctx.submit_one_shot(|cmd| l.record(&self.ctx, cmd, &pack, &push))?;
                    self.line_pt_drawn = true;
                }
            }
            if use_async && (hold || lined || outlined) {
                // Exactly one ready-signal per frame for the GL compositor (the PT above ran sync).
                let sig_sem = self.ready_sem_for_signal()?;
                self.ctx.submit_async(None, sig_sem, |cmd| self.record_outline_traced(cmd))?;
                self.sem_ready_out = sig_sem.is_some();
            }
            if !use_async {
                if outlined {
                    self.ctx.submit_one_shot(|cmd| self.record_outline_traced(cmd))?;
                }
                self.read_back_shown(width, height)?;
            }
            self.finish_outline(true, use_async);
            return Ok(());
        }
        self.idle_dn_samples = 0;

        if dlss_vp {
            let moving = cam_moved || was_scene_dirty || was_tlas_dirty || was_light_dirty || self.any_mesh_moving();
            match self.render_viewport_dlss(width, height, view_mat, proj_mat, moving, direct_gl) {
                Ok(true) => {
                    self.end_frame_motion();
                    return Ok(());
                }
                Ok(false) => {
                    // NGX refused after the frame was submitted (GL's ready-signal went with it): this frame shows
                    // the raw trace; SVGF from the next one on
                    self.viewport_dlss_failed();
                    self.end_frame_motion();
                    return Ok(());
                }
                Err(e) if self.kernels_pending => {
                    return self.first_light_instead(e, held, width, height, view_mat, proj_mat, direct_gl);
                }
                Err(e) => {
                    eprintln!("[rostrum-rt] viewport DLSS-RR off ({e}); SVGF + OIDN from now on");
                    self.viewport_dlss_failed();
                    reset_history = true;
                }
            }
        }

        if let Err(e) = self.ensure_extra_pipes(trace_kernels::LIVE) {
            self.still_frames = 0; // no live picture yet: the still one doesn't come before it
            return Err(e);
        }
        let use_async = direct_gl && self.sem_ready.is_some();
        self.ctx.wait_async()?;
        self.read_live_times();

        reset_history |= self.ensure_interactive_reservoirs(width, height, enable_gi)?;
        if reset_history {
            self.frame_index = 0;
        }
        let cam = self.build_camera_uniforms(
            width,
            height,
            view_mat,
            proj_mat,
            1,
            2,
            false,
            true,
            reset_history,
        );
        self.cam_buf.write_mapped(bytemuck::bytes_of(&cam));

        let gx = (width + 7) / 8;
        let gy = (height + 7) / 8;
        let p_gbuf = self.extra_pipe("gbuffer")?;
        let p_di_init = self.extra_pipe("restir_di_init")?;
        let p_di_temp = self.extra_pipe("restir_di_temp")?;
        let p_di_spat = self.extra_pipe("restir_di_spat")?;
        let p_gi = self.extra_pipe("indirect_gi")?;
        let p_hash_resolve = self.extra_pipe("hash_cache_resolve")?;
        let p_gi_temp = self.extra_pipe("restir_gi_temp")?;
        let p_gi_spat = self.extra_pipe("restir_gi_spat")?;
        let p_svgf_t = self.extra_pipe("svgf_temporal")?;
        let p_svgf_a = self.extra_pipe("svgf_atrous")?;
        let p_comp = self.extra_pipe("composite")?;
        // The world-space radiance hash cache holds radiance where surfaces WERE: after a move / edit
        // (rebuild_scene_if_dirty set hash_cache_dirty) it must be emptied, or GI / glossy rays keep reading
        // bright cells at an object's old place (the glowing band over a dragged object).
        let clear_hash_cache = self.hash_cache_dirty;
        let taa_flags = viewport_taa_flags(self.frame_index);
        let hash_buf = self.hash_cache_buf.as_ref().ok_or("no radiance cache")?.buffer;
        let hash_bytes = (HASH_TABLE_SIZE * std::mem::size_of::<HashCacheCell>()) as u64;

        // the Line Style over this moving frame (G-buffer ids + normal, the window depth), after its composite
        self.line_pt_drawn = false;
        // the composite writes out_color whole: a kept accumulation from before is stale
        self.display_over_accum = false;
        let line_a = self.line_pt_prepare(width, height, crate::line_gpu::PACK_GBUFFER);
        self.prepare_outline_traced(width, height, view_mat, proj_mat, use_async, false);
        // before the closures below borrow self (ready_sem_for_signal takes it mutably)
        let ready_sig = if use_async { self.ready_sem_for_signal()? } else { None };
        if !use_async {
            self.ensure_shown()?;
        }
        let read = match self.targets.as_ref().filter(|_| !use_async) {
            Some(t) => Some((t, t.shown()?)),
            None => None,
        };
        let barrier = |cmd: vk::CommandBuffer| unsafe {
            let mb = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            let dep = vk::DependencyInfo::default().memory_barriers(&mb);
            self.ctx.device.cmd_pipeline_barrier2(cmd, &dep);
        };

        let done = |cmd: vk::CommandBuffer, pass: Pass| {
            if let Some(t) = self.live_times.as_ref() {
                t.after(&self.ctx, cmd, pass);
            }
        };

        let record_interactive = |cmd: vk::CommandBuffer| unsafe {
            if let Some(t) = self.live_times.as_ref() {
                t.start(&self.ctx, cmd);
            }
            let bind_and_run = |pipe: vk::Pipeline| {
                self.ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
                self.ctx.device.cmd_bind_descriptor_sets(
                    cmd,
                    vk::PipelineBindPoint::COMPUTE,
                    self.pipe_layout,
                    0,
                    &[self.desc_set],
                    &[],
                );
                self.ctx.device.cmd_dispatch(cmd, gx, gy, 1);
            };

            if clear_hash_cache {
                self.ctx.device.cmd_fill_buffer(cmd, hash_buf, 0, hash_bytes, 0);
                let mb = [vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                    .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
                let dep = vk::DependencyInfo::default().memory_barriers(&mb);
                self.ctx.device.cmd_pipeline_barrier2(cmd, &dep);
            }

            // Pass 1: G-Buffer + Motion Vectors
            bind_and_run(p_gbuf);
            barrier(cmd);
            done(cmd, Pass::Surfaces);

            // Pass 2: ReSTIR DI (Initial -> Temporal -> Spatial)
            bind_and_run(p_di_init);
            barrier(cmd);
            bind_and_run(p_di_temp);
            barrier(cmd);
            bind_and_run(p_di_spat);
            barrier(cmd);
            done(cmd, Pass::FirstLight);

            // Pass 3: Indirect GI + Spatial Hash Radiance Cache + Glossy/Glass + ReSTIR GI Reuse
            if enable_gi {
                bind_and_run(p_gi);
                barrier(cmd);
                done(cmd, Pass::Bounces);
                // the radiance cache folds this frame's inserts into the means the next frame reads (one thread a cell)
                self.ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_hash_resolve);
                self.ctx.device.cmd_dispatch(cmd, hash_resolve_groups(), 1, 1);
                barrier(cmd);
                // temporal (writes this frame's half of gi_res), then spatial (reads it, shades)
                bind_and_run(p_gi_temp);
                barrier(cmd);
                bind_and_run(p_gi_spat);
                barrier(cmd);
                done(cmd, Pass::Reuse);
            }

            // Pass 4: Demodulated SVGF (Temporal + 3-pass À-Trous Wavelet Filter)
            let use_scratch_b: u32;
            if enable_svgf {
                bind_and_run(p_svgf_t);
                barrier(cmd);
                let steps = [1u32, 2u32, 4u32];
                for (i, &step) in steps.iter().enumerate() {
                    let pp = (i as u32) & 1u32;
                    let push: [u32; 4] = [step, pp, 0u32, i as u32];
                    self.ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_svgf_a);
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout,
                        0,
                        &[self.desc_set],
                        &[],
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.pipe_layout,
                        wf_push_stages(&self.ctx),
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    self.ctx.device.cmd_dispatch(cmd, gx, gy, 1);
                    barrier(cmd);
                }
                // § 4 item 3: specular's own two À-Trous passes (svgf.slang svgfSpecularAtrous: gSpecularHist ->
                // gSpecularRaw -> gSvgfScratchA, the diffuse passes being done with A)
                for pass in 0u32..2 {
                    let push: [u32; 4] = [1u32 << pass, 0, 1, pass];
                    self.ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_svgf_a);
                    self.ctx.device.cmd_bind_descriptor_sets(
                        cmd,
                        vk::PipelineBindPoint::COMPUTE,
                        self.pipe_layout,
                        0,
                        &[self.desc_set],
                        &[],
                    );
                    self.ctx.device.cmd_push_constants(
                        cmd,
                        self.pipe_layout,
                        wf_push_stages(&self.ctx),
                        0,
                        bytemuck::bytes_of(&push),
                    );
                    self.ctx.device.cmd_dispatch(cmd, gx, gy, 1);
                    barrier(cmd);
                }
                done(cmd, Pass::Denoise);
                use_scratch_b = 1;
            } else {
                use_scratch_b = 2;
            }

            // Pass 5: Composite (Demodulated Diffuse * Albedo + Specular + Emission -> Linear Rec.709), then the
            // TAA resolve of the jittered G-buffer (composite.slang)
            let comp_push: [u32; 4] = [use_scratch_b, if enable_svgf { 2 } else { 0 }, taa_flags, 0];
            self.ctx.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, p_comp);
            self.ctx.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_layout,
                0,
                &[self.desc_set],
                &[],
            );
            self.ctx.device.cmd_push_constants(
                cmd,
                self.pipe_layout,
                wf_push_stages(&self.ctx),
                0,
                bytemuck::bytes_of(&comp_push),
            );
            self.ctx.device.cmd_dispatch(cmd, gx, gy, 1);
            done(cmd, Pass::Resolve);

            if let (Some((pack, push)), Some(l)) = (line_a.as_ref(), self.line_pt.as_ref()) {
                l.record(&self.ctx, cmd, pack, push);
            }
            self.record_outline_traced(cmd);
            done(cmd, Pass::Over);

            if let Some((t, to)) = &read {
                self.record_shown_readback(cmd, t, to, width, height);
            }
        };

        if use_async {
            self.ctx.submit_async(None, ready_sig, record_interactive)?;
            self.sem_ready_out = ready_sig.is_some();
        } else {
            self.ctx.submit_one_shot(record_interactive)?;
        }
        if let Some(t) = self.live_times.as_mut() {
            t.sent(self.still_frames == 0, (width, height));
        }
        self.finish_outline(true, use_async);

        if clear_hash_cache {
            self.hash_cache_dirty = false;
        }
        self.last_mode_pathtrace = false;
        self.last_was_furnace = false;
        self.frame_index = self.frame_index.wrapping_add(1);
        self.gi_parity ^= 1;
        self.end_frame_motion();
        Ok(())
    }

    /// The live picture before this one's times, which it waited for just now; and of the gesture that ended with it the line.
    fn read_live_times(&mut self) {
        let Some(t) = self.live_times.as_mut() else { return };
        t.read(&self.ctx);
        if self.still_frames > 0 {
            if let Some(line) = t.still() {
                eprintln!("{line}");
            }
        }
    }

    /// A still view whose kernels are not compiled yet (`waiting` says so) drawn by the first light's small one: Ok, with
    /// `kernels_pending` still true, so the host shows it and asks again. `waiting` itself where it can't be.
    #[allow(clippy::too_many_arguments)]
    fn first_light_instead(
        &mut self,
        waiting: String,
        held: bool,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        direct_gl: bool,
    ) -> Result<(), String> {
        if !held || self.first_light_off {
            return Err(waiting);
        }
        let drawn = self.render_first_light(width, height, view_mat, proj_mat, direct_gl);
        self.kernels_pending = true;
        if let Err(e) = &drawn {
            if e != KERNELS_PENDING {
                eprintln!("[rostrum-rt] first light off: {e} (the view waits for the path tracer's kernels)");
                self.first_light_off = true;
            }
            return Err(waiting);
        }
        Ok(())
    }

    /// One picture of first_light.slang into its mean, denoised as the idle path tracing's is.
    fn render_first_light(&mut self, width: u32, height: u32, view_mat: Mat4, proj_mat: Mat4, direct_gl: bool) -> Result<(), String> {
        let key = crate::first_light::kernel(!self.mesh_curves.is_empty());
        self.ensure_extra_pipes(&[key])?;
        let pipe = self.extra_pipe(key)?;
        self.ensure_targets(width, height)?;
        self.ensure_images(TRACED)?;
        self.rebuild_scene_if_dirty()?;
        self.ctx.wait_async()?;
        let push = self.first_light.next(self.accum_index, (width, height));
        let cam = self.build_camera_uniforms(width, height, view_mat, proj_mat, 1, 2, false, true, push.done == 0);
        self.cam_buf.write_mapped(bytemuck::bytes_of(&cam));
        // (it writes out_color whole: nothing kept under it to put back, no lines on it)
        self.line_pt_drawn = false;
        self.display_over_accum = false;

        let after = push.done + push.spp;
        if !self.idle_dn_off {
            self.prewarm_oidn(); // (aside: this picture never waits for it)
        }
        let oidn_up = self.oidn.is_some() || self.oidn_prewarm.as_ref().is_some_and(|t| t.is_finished());
        let dn_due = !self.idle_dn_off
            && oidn_up
            && self.aov_slot_count == 0
            && self.first_light.denoise_due(after, IDLE_DN_START)
            && self.ensure_extra_pipes(&["oidn_pack", "oidn_unpack"]).is_ok();
        let clean = dn_due || self.first_light.denoised > 0;
        let use_async = direct_gl && self.sem_ready.is_some();
        let ready_sig = if use_async { self.ready_sem_for_signal()? } else { None };
        self.prepare_outline_traced(width, height, view_mat, proj_mat, use_async, true);
        let trace = |cmd: vk::CommandBuffer| unsafe {
            let d = &self.ctx.device;
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_layout, 0, &[self.desc_set], &[]);
            d.cmd_push_constants(cmd, self.pipe_layout, wf_push_stages(&self.ctx), 0, bytemuck::bytes_of(&push));
            d.cmd_dispatch(cmd, width.div_ceil(8), height.div_ceil(8), 1);
            self.record_outline_traced(cmd);
        };
        if use_async && !clean {
            self.ctx.submit_async(None, ready_sig, trace)?;
            self.sem_ready_out = ready_sig.is_some();
        } else {
            self.ctx.submit_one_shot(trace)?;
        }
        self.finish_outline(true, use_async);
        self.first_light.samples = after;
        self.first_light.drew = true;
        self.accum_index = after;
        self.frame_index = self.frame_index.wrapping_add(1);
        // the denoiser reads a path-traced frame's planes; the radiance cache got nothing from this one
        self.last_mode_pathtrace = true;
        self.last_was_furnace = false;
        self.hash_cache_dirty = true;
        self.end_frame_motion();
        if clean {
            if dn_due {
                match self.idle_denoise_capture(width, height) {
                    Ok(()) => self.first_light.denoised = after,
                    Err(e) => {
                        eprintln!("[rostrum-rt] viewport denoise off: {e}");
                        self.idle_dn_off = true;
                    }
                }
            }
            if self.first_light.denoised > 0 {
                self.show_held_picture(width, height)?;
            }
            if use_async {
                self.ctx.submit_async(None, ready_sig, |_| {})?;
                self.sem_ready_out = ready_sig.is_some();
            }
        }
        if !use_async {
            self.read_back_shown(width, height)?;
        }
        Ok(())
    }

    /// The shown picture and its depth copied for the processor (`copy_mapped_readback`).
    fn read_back_shown(&mut self, width: u32, height: u32) -> Result<(), String> {
        self.ensure_shown()?;
        let t = self.targets.as_ref().ok_or("No frame targets")?;
        let to = t.shown()?;
        self.ctx.submit_one_shot(|cmd| self.record_shown_readback(cmd, t, &to, width, height))
    }

    /// Before a frame whose picture is copied for the processor (a window's is shared, and has no such copy).
    fn ensure_shown(&mut self) -> Result<(), String> {
        self.targets.as_mut().ok_or("No frame targets")?.ensure_shown(&self.ctx)
    }

    fn record_shown_readback(&self, cmd: vk::CommandBuffer, t: &FrameTargets, to: &(&GpuBuffer, &GpuBuffer), width: u32, height: u32) {
        for (img, dst) in [(t.out_color.image, to.0.buffer), (t.out_depth.image, to.1.buffer)] {
            GpuImage::transition(&self.ctx, cmd, img, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width, height, depth: 1 })];
            unsafe { self.ctx.device.cmd_copy_image_to_buffer(cmd, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, &region) };
            GpuImage::transition(&self.ctx, cmd, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
        }
    }

    // ---- Live viewport AI denoise: DLSS 4.5 Ray Reconstruction in render_interactive_ex ---------------------------

    /// Sets the live viewport's AI denoise (`rostrum:rt:viewport_dlss`). A change starts DLSS's history over.
    pub fn set_viewport_dlss_mode(&mut self, mode: crate::dlss_rr::ViewportDlssMode) {
        if self.viewport_dlss_mode != mode {
            self.viewport_dlss_mode = mode;
            self.vp_dlss_frames = 0;
            self.vp_dlss_policy = crate::dlss_rr::ViewportDlssPolicy::default();
            self.still_frames = 0;
        }
    }

    /// Whether the live viewport can use DLSS-RR here: hardware RT, NGX made on this GPU (an NVIDIA RTX one, the
    /// DLSS-RR DLL found), not switched off (`ROSTRUM_RT_DLSS_RR=0`) and not failed this session. The first ask makes
    /// NGX's state (once). rt_engine_supports_dlss_rr / GetRenderStats' `rostrum:rt:supportsDlssRr` read this: the
    /// window shows the control only when it is true.
    pub fn supports_dlss_rr(&mut self) -> bool {
        if !self.ctx.supports_rt || self.vp_dlss_failed || crate::dlss_rr::viewport_disabled_by_env() {
            return false;
        }
        if self.dlss_rr.is_none() && !self.dlss_rr_tried {
            self.dlss_rr_tried = true;
            match crate::dlss_rr::DlssRrState::new(&self.ctx) {
                Ok(state) => self.dlss_rr = Some(state),
                Err(e) => eprintln!("[rostrum-rt] DLSS-RR unavailable: {e}; the viewport keeps SVGF + OIDN"),
            }
        }
        self.dlss_rr.is_some()
    }

    /// The frames DLSS-RR can take: the wavefront writes its guides at surfaces. AOVs belong to a final render, and a
    /// 3D volume's scatter vertices have no surface to give DLSS-RR albedo / normal / roughness guides, so scenes
    /// with volume grids keep SVGF + OIDN in the viewport.
    fn viewport_dlss_eligible(&self) -> bool {
        // the Line Style draws on the traced picture at its own size (line_pt), never under DLSS's upscale (its AOV 8
        // already makes aov_slot_count non-zero; said here too)
        self.aov_slot_count == 0 && self.volumes.is_empty() && !self.line_style.draws()
    }

    /// The live Rendered view's line pass, bound to this frame's targets: (pack, line) push constants when lines draw
    /// on it, None when off (nothing made, bound or run) or when the pass can't be made (said once).
    fn line_pt_prepare(
        &mut self,
        width: u32,
        height: u32,
        mode: u32,
    ) -> Option<(crate::line_gpu::LinePackPush, crate::line_gpu::LinePush)> {
        if !self.line_style.draws() || self.line_pt_failed {
            return None;
        }
        let t = self.targets.as_ref()?;
        if t.width != width || t.height != height {
            return None;
        }
        let inputs = crate::line_gpu::LinePtInputs {
            color: t.out_color.view,
            depth: t.out_depth.view,
            normal: t.get(Img::Normal)?.view,
            pos_obj: t.get(Img::PosObj)?.view,
            aov: self.aov_buf.as_ref().map(|b| b.buffer),
            instances: self.instance_buf.as_ref().map(|b| b.buffer),
            width,
            height,
        };
        let slot = self.aov_slots[crate::xpu::AOV_PRIM_DEPTH_SC as usize];
        if (mode == crate::line_gpu::PACK_WAVEFRONT && (slot == u32::MAX || inputs.aov.is_none()))
            || (mode == crate::line_gpu::PACK_GBUFFER && inputs.instances.is_none())
        {
            return None;
        }
        if self.line_pt.is_none() {
            match crate::line_gpu::LinePtGpu::new(&self.ctx) {
                Ok(l) => self.line_pt = Some(l),
                Err(e) => {
                    eprintln!("[rostrum-rt] Line Style in the Rendered view unavailable: {e}");
                    self.line_pt_failed = true;
                    return None;
                }
            }
        }
        if let Err(e) = self.ctx.wait_async().and_then(|_| self.line_pt.as_mut().unwrap().bind(&self.ctx, &inputs)) {
            eprintln!("[rostrum-rt] Line Style in the Rendered view unavailable: {e}");
            self.line_pt_failed = true;
            return None;
        }
        let inv_proj = Mat4::from_cols_array_2d(&self.line_inv_proj);
        Some((
            crate::line_gpu::LinePackPush::new(mode, slot, width, height),
            crate::line_gpu::LinePush::new(&self.line_style, inv_proj, crate::line_gpu::DEPTH_WINDOW, width, height),
        ))
    }

    fn any_mesh_moving(&self) -> bool {
        self.meshes.values().any(mesh_has_motion)
    }

    /// (meshes, triangles and strand segments): what a topology rebuild changes and a transform drag or a sculpt
    /// stroke doesn't.
    fn topology_signature(&self) -> (usize, usize) {
        let size = |(id, m): (&u64, &MeshCpu)| self.mesh_curves.get(id).map_or(m.indices.len() / 3, |g| g.facts.segs as usize);
        (self.meshes.len(), self.meshes.iter().map(size).sum())
    }

    /// DLSS-RR failed in the viewport: said once (the caller), SVGF for the rest of the session, its VRAM back.
    fn viewport_dlss_failed(&mut self) {
        self.vp_dlss_failed = true;
        self.leave_viewport_dlss();
    }

    /// DLSS-RR takes the viewport: SVGF's scratch B, the previous normal / depth and the interactive ReSTIR DI / GI
    /// reservoirs are unused by the wavefront + DLSS path and freed (4 GB GPUs). They come back lazily
    /// (ensure_interactive_reservoirs) if the viewport falls back to SVGF.
    fn enter_viewport_dlss(&mut self) {
        self.vp_dlss_active = true;
        self.vp_dlss_frames = 0;
        // the last SVGF frame (async) may still read these and the descriptor set
        let _ = self.ctx.wait_async();
        self.keep_images(DLSS);
        // (each refreshes the descriptors itself when it freed something)
        self.free_gi_buffers();
        self.free_di_buffers();
    }

    /// Back to SVGF (Off, a final render's AOVs / volumes, or a failure): DLSS's images freed (its feature stays).
    fn leave_viewport_dlss(&mut self) {
        if !self.vp_dlss_active {
            return;
        }
        self.vp_dlss_active = false;
        self.vp_dlss_frames = 0;
        self.viewport_trace_targets = None;
        let _ = self.ctx.wait_async();
        if let Some(d) = self.dlss_rr.as_mut() {
            d.release_targets(&self.ctx);
        }
    }

    /// Copies the presentation colour (the last DLSS-RR picture) into `idle_dn_buf`, which the idle refine's hold
    /// puts back over the noisy accumulation each frame until OIDN's first picture replaces it.
    fn hold_presented_picture(&mut self, width: u32, height: u32) -> Result<(), String> {
        let bytes = (width as u64) * (height as u64) * 16;
        let fits = self.idle_dn_buf.as_ref().map_or(false, |b| b.size >= bytes);
        if !fits {
            if let Some(b) = self.idle_dn_buf.take() {
                let _ = self.ctx.wait_in_flight();
                b.destroy(&self.ctx);
            }
            self.idle_dn_buf = Some(GpuBuffer::new(
                &self.ctx,
                bytes,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                false,
            )?);
        }
        self.ctx.wait_async()?;
        let t = self.targets.as_ref().ok_or("No frame targets")?;
        if t.width != width || t.height != height {
            return Err("the presented picture is another size".into());
        }
        let dst = self.idle_dn_buf.as_ref().unwrap().buffer;
        let img = t.out_color.image;
        self.ctx.submit_one_shot(|cmd| unsafe {
            GpuImage::transition(&self.ctx, cmd, img, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let region = [vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width, height, depth: 1 })];
            self.ctx.device.cmd_copy_image_to_buffer(cmd, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, &region);
            GpuImage::transition(&self.ctx, cmd, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
        })
    }

    /// One live viewport frame with DLSS 4.5 Ray Reconstruction: 1 spp (VIEWPORT_DLSS_BOUNCES bounces), Halton-jittered,
    /// through the wavefront path (wf_refill -> wf_intersect -> wf_shade, its DLSS guides: diffuse + specular
    /// albedo, normal + roughness, unjittered motion, specular hit distance), at Quality's input size or the full
    /// size (ViewportDlssPolicy), then DLSS-RR straight into the presentation colour and the GL ready-signal (or the
    /// readback copies). No SVGF. `moving` = the camera or the scene moves this frame.
    /// Ok(true): presented. Ok(false): submitted but NGX refused (the caller falls back from the next frame).
    /// Err: nothing submitted; the caller draws this frame with SVGF.
    fn render_viewport_dlss(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        moving: bool,
        direct_gl: bool,
    ) -> Result<bool, String> {
        use crate::dlss_rr::{DlssRrMode, ViewportDlssMode, ViewportTier};
        if !self.vp_dlss_active {
            self.enter_viewport_dlss();
        }
        let mode = self.viewport_dlss_mode;
        let tier = self.vp_dlss_policy.step(mode, moving);
        let (q_w, q_h) = self
            .dlss_rr
            .as_ref()
            .ok_or("DLSS-RR unavailable")?
            .optimal_input_size(width, height, DlssRrMode::Quality);
        let (render_w, render_h) = match tier {
            ViewportTier::Quality => (q_w.clamp(8u32.min(width), width), q_h.clamp(8u32.min(height), height)),
            ViewportTier::Native => (width, height),
        };
        // One full-size feature whose traced subrect changes (one history across Quality <-> Native); explicit Native
        // gets DLAA's own feature; without dynamic resolution, a feature per tier
        let (cfg_in, cfg_mode) = if mode == ViewportDlssMode::Dlaa {
            ((width, height), DlssRrMode::Dlaa)
        } else if self.vp_dlss_dynamic_res {
            ((width, height), DlssRrMode::Quality)
        } else if tier == ViewportTier::Quality {
            ((render_w, render_h), DlssRrMode::Quality)
        } else {
            ((width, height), DlssRrMode::Dlaa)
        };
        let feature_recreated =
            self.vp_dlss_frames > 0 && self.vp_dlss_last_cfg != (cfg_in.0, cfg_in.1, cfg_mode as i32);

        // the camera this frame, against the last DLSS frame's
        let inv_view = view_mat.inverse();
        let eye = inv_view.col(3).truncate();
        let fwd = (-inv_view.col(2).truncate()).normalize_or_zero();
        let ortho = (proj_mat.w_axis.w - 1.0).abs() < 1e-4 && proj_mat.z_axis.w.abs() < 1e-4;
        let fov_scale = proj_mat.y_axis.y.abs();
        let first_frame = self.vp_dlss_frames == 0 || !self.has_prev_view_proj;
        let eye_step = (eye - self.vp_last_eye).length();
        let camera_cut = !first_frame
            && crate::dlss_rr::is_camera_cut(
                eye_step,
                self.vp_last_eye_step,
                fwd.dot(self.vp_last_fwd),
                if self.vp_last_fov_scale > 1e-6 { fov_scale / self.vp_last_fov_scale } else { 1.0 },
                ortho != self.vp_last_ortho,
            );
        let topology = self.topology_signature();
        let reset = crate::dlss_rr::viewport_dlss_reset(&crate::dlss_rr::ViewportResetInputs {
            first_frame,
            resized: self.vp_dlss_last_out != (width, height),
            camera_cut,
            topology_changed: !first_frame && topology != self.vp_topology,
            feature_recreated,
        });

        // the DLSS guides at the viewport's size (the trace writes the top-left render part)
        self.ensure_targets(width, height)?;
        self.ensure_images(DLSS)?;

        let remap = gl_to_vk_depth_remap();
        let proj_vk = remap * proj_mat;
        if reset {
            // no camera motion into a fresh history
            self.prev_view_proj = proj_vk * view_mat;
        }
        let jitter = crate::dlss_rr::halton_jitter(self.dlss_frame_idx);
        self.dlss_jitter = jitter;
        self.dlss_rr_active = true;
        self.vp_quiet = true;
        self.viewport_trace_targets = Some((width, height));
        let saved_transparent = self.transparent_bg;
        self.transparent_bg = false; // the viewport is opaque (the SVGF composite's alpha 1)
        let t_traced = std::time::Instant::now();
        let traced = self.render_pathtrace_impl(
            render_w,
            render_h,
            view_mat,
            proj_mat,
            1,
            VIEWPORT_DLSS_BOUNCES,
            false,
            true,
            false,
        );
        self.transparent_bg = saved_transparent;
        self.viewport_trace_targets = None;
        self.vp_quiet = false;
        self.dlss_rr_active = false;
        self.dlss_jitter = [0.0, 0.0];
        traced?;
        self.ctx.wait_async()?;
        self.read_live_times();
        let traced_ms = t_traced.elapsed().as_secs_f64() * 1000.0;

        let now = std::time::Instant::now();
        let frame_ms = self
            .vp_last_time
            .map_or(16.667, |t| (now - t).as_secs_f32() * 1000.0);
        self.vp_last_time = Some(now);
        let use_async = direct_gl && self.sem_ready.is_some();
        let signal = if use_async { self.ready_sem_for_signal()? } else { None };
        let preset = crate::dlss_rr::preset_from_env();
        if !use_async {
            self.ensure_shown()?;
        }
        self.prepare_outline_traced(width, height, view_mat, proj_mat, use_async, false);

        let mut dlss = self.dlss_rr.take().ok_or("DLSS-RR missing")?;
        let eval = (|| -> Result<bool, String> {
            let t = self.targets.as_ref().ok_or("No frame targets")?;
            let gbuf_motion = t.need(Img::Motion)?;
            let spec_alb = t.need(Img::ScratchA)?;
            let readback = if use_async { None } else { t.shown().ok().map(|(c, d)| (c.buffer, d.buffer)) };
            let frame = crate::dlss_rr::ViewportFrame {
                cfg_in,
                render: (render_w, render_h),
                out: (width, height),
                mode: cfg_mode,
                preset,
                src_color: &t.out_color,
                src_diff_alb: t.need(Img::Albedo)?,
                src_gbuf_motion: gbuf_motion,
                src_depth: &t.out_depth,
                src_spec_alb: spec_alb,
                src_norm_rough: t.need(Img::SpecHist)?,
                dst_color: &t.out_color,
                dst_depth: &t.out_depth,
                jitter,
                reset,
                view_mat,
                proj_vk,
                frame_ms,
                readback,
                signal,
                use_async,
                under: &|cmd| {
                    if let Some(t) = self.live_times.as_ref() {
                        t.start(&self.ctx, cmd);
                    }
                },
                over: &|cmd| {
                    if let Some(t) = self.live_times.as_ref() {
                        t.after(&self.ctx, cmd, Pass::Upscale);
                    }
                    self.record_outline_traced(cmd);
                    if let Some(t) = self.live_times.as_ref() {
                        t.after(&self.ctx, cmd, Pass::Over);
                    }
                },
            };
            dlss.evaluate_viewport(&self.ctx, &frame)
        })();
        self.dlss_rr = Some(dlss);
        // Err: nothing submitted, the caller draws this frame with SVGF
        let eval = eval?;
        if let Some(t) = self.live_times.as_mut().filter(|_| eval) {
            t.sent(self.still_frames == 0, (width, height));
            if self.still_frames == 0 {
                t.traced(traced_ms);
            }
        }
        self.finish_outline(eval, use_async);
        self.sem_ready_out = signal.is_some(); // submitted (accepted or refused), its ready-signal with it
        if !eval {
            // submitted (GL's ready-signal went with it), NGX refused: the raw trace shows this once
            if self.vp_dlss_dynamic_res && mode != ViewportDlssMode::Dlaa {
                // NGX wouldn't take the full-size feature with a moving subrect: a feature per size from the next frame
                eprintln!("[rostrum-rt] viewport DLSS-RR: dynamic resolution refused; one feature per size");
                self.vp_dlss_dynamic_res = false;
                self.vp_dlss_frames = 0;
                return Ok(true);
            }
            eprintln!("[rostrum-rt] viewport DLSS-RR off (NGX refused the feature); SVGF + OIDN from now on");
            return Ok(false);
        }

        if std::env::var_os("ROSTRUM_RT_PROFILE").is_some() {
            eprintln!(
                "[rostrum-rt-prof] viewport DLSS-RR {:?} {}x{}->{}x{} reset={} moving={}",
                tier, render_w, render_h, width, height, reset, moving
            );
        }
        self.has_prev_view_proj = true;
        self.dlss_frame_idx = self.dlss_frame_idx.wrapping_add(1);
        self.vp_dlss_frames = self.vp_dlss_frames.saturating_add(1);
        self.vp_dlss_last_cfg = (cfg_in.0, cfg_in.1, cfg_mode as i32);
        self.vp_dlss_last_out = (width, height);
        self.vp_last_eye_step = if first_frame || camera_cut { 0.0 } else { eye_step };
        self.vp_last_eye = eye;
        self.vp_last_fwd = fwd;
        self.vp_last_fov_scale = fov_scale;
        self.vp_last_ortho = ortho;
        self.vp_topology = topology;
        Ok(true)
    }

    /// Sets the viewport's view mode (`rostrum:rt:view_mode`). Leaving `Rendered` keeps the BLAS / TLAS as they
    /// are; edits made meanwhile only mark them pending (accel_policy), so returning rebuilds once.
    pub fn set_view_mode(&mut self, mode: ViewMode) {
        if self.view_mode != mode {
            self.view_mode = mode;
            self.still_frames = 0;
            self.accum_index = 0;
        }
    }

    /// What this frame may do with the acceleration structures (raster.rs accel_policy).
    pub fn accel_policy(&self, final_render: bool) -> AccelPolicy {
        // (every GPU with the path tracer's set traces: hardware RT or the soft kernels)
        accel_policy(self.desc_set != vk::DescriptorSet::null(), self.view_mode, final_render)
    }

    /// One Luna Raster viewport frame (raster.rs): solid / wireframe / material from the uploaded scene buffers,
    /// written to the path tracer's presentation images, so GL interop (`direct_gl`) or the readback buffers
    /// (`copy_mapped_readback`) take it exactly as an interactive path-traced frame. Never builds a BLAS / TLAS.
    /// Luna Raster's state (its render pass and pipelines, from the driver's pipeline cache) made now, before any
    /// frame: an engine parked for the window's view (rt_engine_park) is made with it on the warm-up's worker, so the
    /// first Solid picture doesn't make it on the window's drawing thread. Nothing when it is made; a failure is left
    /// for render_raster to meet and say, as before.
    pub fn prepare_raster(&mut self) {
        if self.raster.is_some() || self.raster_failed {
            return;
        }
        if let Ok(mut r) = RasterState::new(&self.ctx, self.pipeline_cache_store.kernel_files()) {
            // Solid's own, read back or compiled in a moment, then Material's aside: this worker, and the engine it parks,
            // wait for no large shader
            if let Err(e) = r.pipes.ready(&[RasterPipe::MeshSolid], Wait::ForAll) {
                eprintln!("[rostrum-rt] {e}");
            }
            if let Err(e) = r.outline.ahead() {
                eprintln!("[rostrum-rt] {e}");
            }
            if !no_prewarm() {
                r.pipes.ahead();
            }
            self.raster = Some(r);
            self.raster_mask_dirty = true;
            self.raster_decals_dirty = true;
            // on disk now, on this worker: a window that ends never takes its engine apart (viewport_item.cpp leave_core)
            self.pipeline_cache_store.save(&self.ctx);
            self.say_process("raster-ready");
        }
    }

    /// One Luna Raster picture. Read back (`direct_gl` false: a look, a still, the processor copy) with smooth edges
    /// on (raster_opts.samples > 1, the view's `taa`), it is that many frames drawn a sub-pixel apart (Halton) and
    /// averaged in the readback; the last frame is the camera's own, so the depth read back and the pick ids that
    /// stay in the targets are the picture's (a click or the selection outline lines up). Luna Raster draws one
    /// sample a pixel: a single frame's edges are stair-steps (round 25: a cube's silhouette in a look).
    pub fn render_raster(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        direct_gl: bool,
    ) -> Result<(), String> {
        let o = self.raster_opts;
        let moving = o.picture == crate::raster::PICTURE_MOVING;
        if !moving && !self.pick_frame {
            self.count_raster_picture()?;
        }
        if !self.pick_frame {
            // (a pick in a Rendered view draws beside its picture)
            self.drop_paused();
            self.let_structures_go()?;
        }
        // the window's shared picture: its smooth edges gather over the pictures the window asks of a still camera
        // (Blender's viewport samples), one frame a picture, on the GPU (AccumGpu); a moving camera's starts over
        self.raster_live = (direct_gl && !self.pick_frame && o.samples > 1).then_some((o.picture <= 0, o.samples));
        let n = if moving { 1 } else { crate::raster::still_samples(o.samples, direct_gl, self.pick_frame) };
        if n <= 1 {
            return self.render_raster_once(width, height, view_mat, proj_mat, proj_mat, direct_gl);
        }
        let first_frame = self.frame_index;
        let mut sum: Vec<f32> = Vec::new();
        let mut timings = RtFrameTimings::default();
        for k in 0..n {
            let jitter = crate::raster::still_jitter(k, n);
            let proj = crate::raster::jittered_proj(proj_mat, jitter, width, height);
            // the shadow cascades fit the camera's own projection: the frames a sub-pixel apart share their maps
            self.raster_as_first = k > 0;
            self.outline_later = k + 1 < n;
            let drawn = self.render_raster_once(width, height, view_mat, proj, proj_mat, false);
            self.raster_as_first = false;
            self.outline_later = false;
            drawn?;
            timings.shader_ms += self.last_timings.shader_ms;
            timings.trace_ms += self.last_timings.trace_ms;
            let t = self.targets.as_ref().ok_or("No frame targets")?;
            let len = (t.width as usize) * (t.height as usize) * 4;
            // the readback is host-mapped and the frame's one-shot submit has finished (not async: direct_gl false)
            let frame = unsafe { std::slice::from_raw_parts(t.shown()?.0.mapped as *const f32, len) };
            if sum.is_empty() {
                sum.resize(len, 0.0);
            }
            crate::raster::accumulate(&mut sum, frame);
        }
        // a tonemap-weighted mean: a plain one of light past white keeps its edges hard (raster.rs accumulate)
        crate::raster::resolve(&mut sum, n);
        let t = self.targets.as_ref().ok_or("No frame targets")?;
        t.shown()?.0.write_mapped(bytemuck::cast_slice(&sum));
        self.last_timings = timings;
        // one picture: the path tracer's history and the TAA flags count it once
        self.frame_index = first_frame.wrapping_add(1);
        Ok(())
    }

    /// The view a frame asked for as `mode` is drawn as, and whether Material by its small shader, with every pipeline it
    /// draws with made: Material while its shaders are still compiled aside is Solid, then the small shader's Material
    /// (raster_pipes.rs `drawn_as`), and `kernels_pending` then says to ask again. A render, or an agent's look, waits.
    fn raster_drawable(&mut self, mode: ViewMode) -> Result<(ViewMode, bool), String> {
        let ribbons = self.raster_draws.iter().filter(|d| d.kind == DrawKind::Ribbon).count();
        let volumes = self.volumes.len() as u32;
        let dome = self.dome_visible && self.dome_intensity > 0.0;
        let flags = self.raster_opts.flags & HOST_FLAGS;
        let enough = self.core_is_enough(ribbons);
        let aside = self.no_wait && (self.wf_interactive || self.pick_frame);
        let first = self.raster_drawn.filter(|_| self.raster_as_first);
        let raster = self.raster.as_mut().ok_or("raster state missing")?;
        let decals = raster.decal_count();
        let plan_of = |mode| plan_passes(mode, flags, ribbons, decals, volumes, dome).ok_or("render_raster: the rendered view is the path tracer's");
        if let Some((mode, core)) = first {
            return Ok((mode, core));
        }
        let asked = plan_of(mode)?;
        let t_shader = std::time::Instant::now();
        // (Solid's and Wireframe's few small ones are waited for: there is nothing to show before them)
        let wait = if aside && mode == ViewMode::Material { Wait::Never } else { Wait::ForAll };
        let drawn = drawn_as(&asked, enough, |want| raster.pipes.ready(want, wait))?;
        let as_drawn = match drawn {
            Drawn::Asked => (mode, enough),
            Drawn::Core => (mode, true),
            Drawn::Solid => {
                raster.pipes.ready(&needed(&plan_of(ViewMode::Solid)?, false), Wait::ForAll)?;
                (ViewMode::Solid, false)
            }
        };
        self.last_timings.shader_ms += t_shader.elapsed().as_secs_f64() * 1000.0;
        // (a pick answers for the picture shown and asks for nothing)
        self.kernels_pending |= drawn != Drawn::Asked && !self.pick_frame;
        Ok(as_drawn)
    }

    /// Luna Raster's state made, if it isn't yet.
    fn raster_there(&mut self) -> Result<(), String> {
        if self.raster.is_some() {
            return Ok(());
        }
        if self.raster_failed {
            return Err("Luna raster unavailable on this GPU".into());
        }
        let t_shader = std::time::Instant::now();
        match RasterState::new(&self.ctx, self.pipeline_cache_store.kernel_files()) {
            Ok(r) => {
                self.last_timings.shader_ms += t_shader.elapsed().as_secs_f64() * 1000.0;
                self.raster = Some(r);
                self.raster_mask_dirty = true;
                self.raster_decals_dirty = true;
                Ok(())
            }
            Err(e) => {
                self.raster_failed = true;
                Err(e)
            }
        }
    }

    /// The scene's buffers and textures as Luna Raster's set names them.
    fn raster_bindings(&self) -> RasterBindings {
        let buf_or_dummy =
            |b: &Option<GpuBuffer>| b.as_ref().map_or(self.dummy_buf.buffer, |b| b.buffer);
        RasterBindings {
            instances: buf_or_dummy(&self.instance_buf),
            vertices: buf_or_dummy(&self.vertex_buf),
            uv1: buf_or_dummy(&self.uv1_buf),
            indices: buf_or_dummy(&self.index_buf),
            materials: buf_or_dummy(&self.material_buf),
            lights: buf_or_dummy(&self.raster_light_buf),
            camera: self.cam_buf.buffer,
            svm_nodes: buf_or_dummy(&self.svm_nodes_buf),
            svm_data: buf_or_dummy(&self.svm_data_buf),
            volumes: buf_or_dummy(&self.volume_buf),
            volume_voxels: buf_or_dummy(&self.volume_voxel_buf),
            light_tables: self.dummy_buf.buffer,
            dome_view: self
                .dome_tex
                .as_ref()
                .map_or(self.fallback_tex.image.view, |d| d.image.view),
            textures: self.textures.iter().map(|t| t.image.view).collect(),
            curves: buf_or_dummy(&self.curve_buf),
            attr_table: buf_or_dummy(&self.attr_table_buf),
            attr_data: buf_or_dummy(&self.attr_data_buf),
        }
    }

    /// The items the window outlines from the next live picture on; none: no outline.
    pub fn set_outline(&mut self, marks: &[OutlineMark]) {
        let marks = crate::outline::sorted_marks(marks);
        if self.outline_marks != marks {
            self.outline_marks = marks;
            self.outline_serial += 1;
        }
    }

    /// The outline of a frame through this camera, None when nothing in it is flagged. `mode`: how Luna Raster draws the
    /// frame; Err = the path tracer does, and whether at its full size (a moving view's depth is coarser). Its draws are left out while the mask there already is this one.
    fn outline_ask(&self, size: (u32, u32), view: &Mat4, proj: &Mat4, mode: Result<(ViewMode, bool), bool>, shared: bool) -> Option<OutlineAsk> {
        use std::hash::{Hash, Hasher};
        if self.outline_marks.is_empty() || self.pick_frame || self.outline_later {
            return None;
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.pick_scene_key(), self.outline_serial, mode.map(|(m, core)| (m as i32, core))).hash(&mut h);
        let key = OutlineKey { size, view: view.to_cols_array(), proj: proj.to_cols_array(), scene: h.finish() };
        let shaded = mode.map_or(true, |(m, _)| m == ViewMode::Material);
        let mut ask = OutlineAsk {
            key,
            draws: Vec::new(),
            strands: HashMap::new(),
            jitter: [0.0; 2],
            xray: matches!(mode, Ok((ViewMode::Wireframe, _))) && (self.raster_opts.flags & crate::raster::FLAG_XRAY) != 0,
            export: self.export_win32,
            shared,
        };
        if self.raster.as_ref().is_some_and(|r| r.outline.stands(&key)) {
            return Some(ask);
        }
        // (In front is Luna Raster's alone: the path tracer draws every item where it stands)
        let front: (&[u32], &[HiddenPlace]) = if mode.is_ok() { (&self.raster_front.0, &self.raster_front.1) } else { (&[], &[]) };
        let cut = |m: u32| shaded && self.materials.get(m as usize).is_some_and(crate::outline::may_cut);
        ask.draws = crate::outline::marked_draws(&self.raster_draws, &self.outline_marks, front, cut);
        if ask.draws.iter().any(|d| d.draw.kind == DrawKind::Ribbon) {
            ask.strands = self.strand_lods(view, proj, size.0, size.1);
        }
        (!ask.draws.is_empty()).then_some(ask)
    }

    /// The outline over a picture of the path tracer's, before the submission that draws it (`record_outline_traced`) and
    /// with none in flight. A card that can't draw it draws none; the picture never fails for it.
    fn prepare_outline_traced(&mut self, w: u32, h: u32, view: Mat4, proj: Mat4, shared: bool, still: bool) {
        let ask = if self.outline_marks.is_empty() || self.raster_there().is_err() {
            None
        } else {
            self.outline_ask((w, h), &view, &proj, Err(still), shared)
        };
        let Some(ask) = ask else {
            self.finish_outline(false, shared);
            return;
        };
        let bindings = self.raster_bindings();
        let (ctx, o) = (&self.ctx, self.raster_opts);
        let (Some(raster), Some(t)) = (self.raster.as_mut(), self.targets.as_ref()) else { return };
        raster.set_view_size(ctx, self.sizes.full());
        if !raster.outline.stands(&ask.key) {
            raster.bind(ctx, &bindings, self.fallback_tex.image.view, self.sampler);
            let view_proj = gl_to_vk_depth_remap() * proj * view;
            let eye = view.inverse().col(3).truncate();
            let is_ortho = (proj.w_axis.w - 1.0).abs() < 1e-4 && proj.z_axis.w.abs() < 1e-4;
            raster.write_uniforms(&RasterUniforms {
                view_proj: view_proj.to_cols_array_2d(),
                view_mat: view.to_cols_array_2d(),
                inv_view_proj: view_proj.inverse().to_cols_array_2d(),
                eye_ortho: [eye.x, eye.y, eye.z, if is_ortho { 1.0 } else { 0.0 }],
                params: [crate::raster::SHADE_MATERIAL, 0, w, h],
                look: [1.0, proj.y_axis.y, 1.0, 0.0],
                clip: o.clip,
                ..Default::default()
            });
        }
        raster.outline.prepare(ctx, ask, crate::outline::Shown::Traced { depth: &t.out_depth });
    }

    fn record_outline_traced(&self, cmd: vk::CommandBuffer) {
        if let Some(r) = self.raster.as_ref() {
            r.record_outline_traced(&self.ctx, cmd);
        }
    }

    /// The live picture an outline was made ready for went to the card (or didn't).
    fn finish_outline(&mut self, submitted: bool, shared: bool) {
        let there = self.raster.as_mut().is_some_and(|r| r.outline.finish(submitted));
        self.outline_shown = there.then_some(shared);
    }

    /// How many masks were drawn (a frame whose mask stands draws none).
    #[cfg(test)]
    pub(crate) fn outlines_drawn(&self) -> u32 {
        self.raster.as_ref().map_or(0, |r| r.outline.times)
    }

    /// The last live picture's outline, None when it has none.
    pub fn outline_out(&self) -> Option<OutlineOut> {
        let o = &self.raster.as_ref()?.outline;
        if self.outline_shown? {
            o.shared().map(|(handle, bytes)| OutlineOut::Shared { handle, bytes })
        } else {
            o.on_host().map(|m| OutlineOut::Host(m.as_ptr()))
        }
    }

    fn render_raster_once(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        fit_proj: Mat4,
        direct_gl: bool,
    ) -> Result<(), String> {
        self.last_timings = RtFrameTimings::default();
        let mut steps = SlowPicture::begin();
        self.raster_there()?;
        steps.at("raster state");
        if !self.pick_frame {
            self.outline_shown = None;
        }
        // A pick-only frame (pick_prepare: a click, the hover under the pointer, the selection ring of a Rendered view)
        // draws into Luna Raster's own targets alone (read_region reads them): the presentation targets, the path
        // tracer's, stay as they are. Resized to a pick of another size they freed the path tracer's buffers and
        // started its accumulation over, so a Rendered view with the pointer over an item showed its first raw
        // samples again on every hover pick (L300, round 27: the hovered ball covered in grain).
        if !self.pick_frame {
            self.ensure_targets(width, height)?;
        }
        steps.at("targets");
        self.sync_raster_scene(&mut steps)?;
        if self.attr_bufs_dirty {
            self.rebuild_attr_buffers()?;
        }
        steps.at("primvars");
        // The previous (async) frame may still read the uniforms, the descriptor set and the attachments.
        self.ctx.wait_async()?;
        steps.at("last frame's wait");
        if self.raster_decals_dirty {
            let _ = self.ctx.wait_in_flight();
            if let Some(raster) = self.raster.as_mut() {
                raster.set_decals(&self.ctx, &self.raster_decals)?;
            }
            self.raster_decals_dirty = false;
        }

        // The path tracer's camera uniforms (gCam): material mode's dome colour / rotation / flags read them, and
        // the path tracer is not running while raster is, so its buffer is free to take this frame's camera.
        // (the path tracer's accumulation is its own: a raster frame's camera, a pick's above all, never moves its
        // camera signature or starts its samples over; the path tracer writes cam_buf again on its next frame)
        let (keep_accum, keep_sig) = (self.accum_index, self.last_camera_sig);
        let cam =
            self.build_camera_uniforms(width, height, view_mat, proj_mat, 1, 1, false, true, false);
        self.accum_index = keep_accum;
        self.last_camera_sig = keep_sig;
        self.cam_buf.write_mapped(bytemuck::bytes_of(&cam));

        if !direct_gl && !self.pick_frame {
            self.ensure_shown()?;
        }
        // (null where nothing is read back: a shared picture)
        let (rb_color, rb_depth) =
            self.targets.as_ref().and_then(|t| t.shown().ok()).map_or((vk::Buffer::null(), vk::Buffer::null()), |(c, d)| (c.buffer, d.buffer));
        let (w, h, dst_color, dst_depth, rb_color, rb_depth) = match self.targets.as_ref() {
            Some(t) if !self.pick_frame => (
                t.width,
                t.height,
                t.out_color.image,
                t.out_depth.image,
                rb_color,
                rb_depth,
            ),
            // a pick-only frame: its own size, nothing presented or read back (present None, record_readback skipped)
            _ if self.pick_frame => (
                width.max(1),
                height.max(1),
                vk::Image::null(),
                vk::Image::null(),
                vk::Buffer::null(),
                vk::Buffer::null(),
            ),
            _ => return Err("No frame targets".into()),
        };
        let bindings = self.raster_bindings();

        // Same camera as the path tracer (build_camera_uniforms): GL projection, z remapped to Vulkan [0, 1].
        let view_proj = gl_to_vk_depth_remap() * proj_mat * view_mat;
        let eye = view_mat.inverse().col(3).truncate();
        let is_ortho = (proj_mat.w_axis.w - 1.0).abs() < 1e-4 && proj_mat.z_axis.w.abs() < 1e-4;
        let o = self.raster_opts;
        // No hardware RT and `rendered` asked: the material preview is the nearest look raster has (Luna's own
        // materials, lights and dome); the host routes final renders to Cycles (Phase 3).
        steps.at("camera");
        let (mode, core) = self.raster_drawable(raster_mode_for(self.view_mode))?;
        steps.at("pipelines");
        let use_async = direct_gl && self.sem_ready.is_some();
        let ready_sig = if use_async { self.ready_sem_for_signal()? } else { None };
        // The lights' shadow maps (raster_shadow.rs): Material (the quick look, the window's Material on a GPU
        // without RT, the engine's own views), never a pick-only frame (its picture is not shown), and only while the
        // scene casts shadows at all (Luna Path's castShadows). Fitted to the camera's unjittered projection.
        let shadow_lights = self.analytic_lights.len().min(MAX_RASTER_LIGHTS as usize);
        let shadow_size = crate::raster_shadow::shadow_map_size(self.ctx.total_vram_bytes);
        let shadow_setup = if mode.raster_shading() == crate::raster::SHADE_MATERIAL
            && !self.pick_frame
            && self.cast_shadows
            && shadow_lights > 0
        {
            let serial = self.shadow_casters_serial;
            let bounds = match self.shadow_bounds {
                Some((s, b)) if s == serial => b,
                _ => {
                    let (lo, hi) = self.scene_bounds_now();
                    let b = [lo.x, lo.y, lo.z, hi.x, hi.y, hi.z];
                    self.shadow_bounds = Some((serial, b));
                    b
                }
            };
            Some(crate::raster_shadow::build_shadows(&crate::raster_shadow::ShadowInputs {
                lights: &self.analytic_lights[..shadow_lights],
                view: view_mat,
                proj_gl: fit_proj,
                scene: bounds,
                size: shadow_size,
                casters_serial: serial,
            }))
        } else {
            None
        };
        if shadow_setup.is_some() {
            self.unshadowed_pictures = 0;
        } else if !self.pick_frame && !self.raster_as_first {
            self.count_unshadowed()?;
        }
        // A hiding pick frame (pick_prepare_hiding) draws every mesh but the hidden objects.
        let kept_draws: Option<Vec<RasterDraw>> = (!self.pick_hidden.is_empty() || !self.pick_hidden_places.is_empty())
            .then(|| crate::raster::draws_without(&self.raster_draws, &self.pick_hidden, &self.pick_hidden_places));
        let draws: &[RasterDraw] = kept_draws.as_deref().unwrap_or(self.raster_draws.as_slice());
        let front_draws: Option<Vec<RasterDraw>> = (!self.raster_front.0.is_empty() || !self.raster_front.1.is_empty())
            .then(|| crate::raster::draws_front(draws, &self.raster_front.0, &self.raster_front.1));
        let draws: &[RasterDraw] = front_draws.as_deref().unwrap_or(draws);
        let ribbon_draws = draws.iter().filter(|d| d.kind == DrawKind::Ribbon).count();
        // the window's pictures draw strands at the size they have on screen; a pick, a read-back and a render all of them
        let live_view = !self.pick_frame && (self.raster_live.is_some() || o.picture == crate::raster::PICTURE_MOVING);
        let strand_lods = if live_view && ribbon_draws > 0 { self.strand_lods(&view_mat, &proj_mat, w, h) } else { HashMap::new() };
        let volume_count = self.volumes.len() as u32;
        let light_count = (self.analytic_lights.len() as u32).min(MAX_RASTER_LIGHTS);
        let show_dome = self.dome_visible && self.dome_intensity > 0.0;
        let key = env_key(
            self.dome_serial,
            self.dome_color,
            self.dome_intensity,
            self.dome_rot_rad,
        );

        // The Line Style's pass (line_gpu.rs) over this frame's targets: Solid and Material, never a pick-only frame
        // (its picture is not shown) or wireframe (no faces to outline). Off: no push, no storage use, nothing runs.
        let line_push = (self.line_style.draws() && mode.raster_shading() != crate::raster::SHADE_WIRE && !self.pick_frame).then(|| {
            let inv_proj = (gl_to_vk_depth_remap() * proj_mat).inverse();
            crate::line_gpu::LinePush::new(&self.line_style, inv_proj, crate::line_gpu::DEPTH_WINDOW, w, h)
        });
        let mut outline = self.outline_ask((w, h), &view_mat, &fit_proj, Ok((mode, core)), use_async);
        // the targets take storage use while the Line Style is on at all (not per frame: a pick-only or wireframe
        // frame between two lined ones must not remake them)
        let line_targets = self.line_style.draws();
        let ctx = &self.ctx;
        let raster = self.raster.as_mut().ok_or("raster state missing")?;
        // storage use while smooth edges are on at all (as the Line Style's): a pick or read-back frame between two
        // shared ones must not remake the targets
        raster.set_view_size(ctx, self.sizes.full());
        raster.ensure_targets(ctx, w, h, line_targets, o.samples > 1)?;
        // the maps whose casters, light or matrix changed (before bind: a remade atlas is a new view)
        let mut shadow_redraw: Vec<u32> = Vec::new();
        let shadows_ready = match shadow_setup.as_ref() {
            Some(setup) => match raster.prepare_shadows(ctx, setup, shadow_size) {
                Ok(list) => {
                    shadow_redraw = list;
                    true
                }
                Err(e) => {
                    eprintln!("[rostrum-rt] Luna Raster shadows: {e}");
                    false
                }
            },
            None => false,
        };
        // a shadow drawn again is a new picture: the live view's mean starts over
        // (as is Material taking over from the Solid shown while its shaders were compiled)
        let shown = if self.pick_frame { &mut self.raster_pick_drawn } else { &mut self.raster_drawn };
        let other = shown.replace((mode, core)) != Some((mode, core));
        let live = self.raster_live.take().map(|(restart, n)| (restart || other || !shadow_redraw.is_empty(), n));
        let accum = live.and_then(|(restart, n)| raster.prepare_accum(ctx, restart, n));
        // a frame of the mean is drawn a sub-pixel apart (its first and a held one: the camera's own)
        let view_proj = match accum {
            Some(step) => {
                let jitter = crate::raster::live_jitter(step);
                if let Some(o) = outline.as_mut() {
                    o.jitter = jitter;
                }
                gl_to_vk_depth_remap() * crate::raster::jittered_proj(proj_mat, jitter, w, h) * view_mat
            }
            None => view_proj,
        };
        if line_push.is_some() {
            raster.prepare_line(ctx);
        }
        raster.bind(ctx, &bindings, self.fallback_tex.image.view, self.sampler);
        let mut flags = o.flags & HOST_FLAGS;
        if raster.has_mask {
            flags |= FLAG_HAS_MASK;
        }
        let plan = plan_passes(
            mode,
            flags,
            ribbon_draws,
            raster.decal_count(),
            volume_count,
            show_dome,
        )
        .ok_or("render_raster: the rendered view is the path tracer's")?;
        let mut env_bits = 0u32;
        if plan.needs_env {
            env_bits |= ENV_PREFILTERED; // record() runs the prefilter first when the dome changed
        }
        if plan.background {
            env_bits |= ENV_SHOW_DOME;
        }
        raster.write_uniforms(&RasterUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            view_mat: view_mat.to_cols_array_2d(),
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            eye_ortho: [eye.x, eye.y, eye.z, if is_ortho { 1.0 } else { 0.0 }],
            params: [mode.raster_shading(), flags, w, h],
            tuning: [
                o.xray_alpha,
                o.wire_width_px,
                o.cavity_strength,
                o.rim_strength,
            ],
            wire_color: o.wire_color,
            clay_color: [o.clay_color[0], o.clay_color[1], o.clay_color[2], 1.0],
            counts: [light_count, raster.decal_count(), volume_count, env_bits],
            look: [
                o.ibl_strength,
                proj_mat.y_axis.y,
                o.hair_width_scale,
                o.volume_grid_alpha,
            ],
            line: [line_push.is_some() as u32, self.frame_index, shadows_ready as u32, o.matcap],
            clip: o.clip,
        });

        match outline {
            Some(ask) => raster.prepare_outline(ctx, ask),
            None => {
                raster.outline.finish(false);
            }
        }

        let (materials, nodes) = (&self.materials, &self.svm_nodes);
        let clear = |m: u32| materials.get(m as usize).is_some_and(|m| crate::types::material_is_clear(m, nodes));
        let frame = RasterFrame {
            draws,
            // (a pick frame's picture is not shown: its ids are the same in one pass; Wireframe draws edges, no surface)
            clear: if self.pick_frame || mode == crate::raster::ViewMode::Wireframe { None } else { Some(&clear) },
            thin: self.raster_opts.picture == crate::raster::PICTURE_MOVING && !self.pick_frame,
            strands: &strand_lods,
            plan,
            core,
            volume_count,
            env: if plan.needs_env { Some(key) } else { None },
            // a pick-only frame leaves the presentation images as they are: the picture out to the view stays the one
            // it was given
            present: if self.pick_frame { None } else { Some((dst_color, dst_depth)) },
            line: line_push,
            accum,
            shadows: shadow_setup.as_ref().filter(|_| shadows_ready).map(|s| crate::raster::ShadowDraw {
                layers: &shadow_redraw,
                layer_light: &s.layer_light,
            }),
        };
        steps.at("shadows and bindings");
        let mut rec_err: Option<String> = None;
        let pick_only = self.pick_frame;
        let record = |cmd: vk::CommandBuffer| {
            if let Err(e) = raster.record(ctx, cmd, &frame) {
                rec_err = Some(e);
                return;
            }
            if !use_async && !pick_only {
                raster.record_readback(ctx, cmd, rb_color, rb_depth);
            }
        };
        let t_trace = std::time::Instant::now();
        let submitted = if use_async {
            ctx.submit_async(None, ready_sig, record)
        } else {
            ctx.submit_one_shot(record)
        };
        if submitted.is_err() || rec_err.is_some() {
            // the maps this frame was to draw may not be there: all drawn again next time
            if let Some(r) = self.raster.as_mut() {
                r.invalidate_shadows();
            }
        }
        steps.at(if use_async { "recorded and sent" } else { "recorded, sent and drawn" });
        steps.say(self.pick_frame, shadow_redraw.len(), ribbon_draws);
        let drawn = submitted.is_ok() && rec_err.is_none();
        if !self.pick_frame {
            self.finish_outline(drawn, use_async);
        }
        submitted?;
        if use_async {
            self.sem_ready_out = ready_sig.is_some();
        }
        self.last_timings.trace_ms += t_trace.elapsed().as_secs_f64() * 1000.0;
        if let Some(e) = rec_err {
            self.last_raster = None;
            return Err(e);
        }
        self.last_raster = Some(RasterCam {
            width: w,
            height: h,
            view: view_mat,
            proj: proj_mat,
        });
        self.last_mode_pathtrace = false;
        self.frame_index = self.frame_index.wrapping_add(1);
        Ok(())
    }
    /// Pick ids and window depth of a region of the last raster frame, rows bottom-up (row 0 = bottom, as every
    /// Luna output). `out_ids` holds 4 u32 per pixel: object id with tag bits, instance, Hydra's face (the mesh's
    /// rt_set_mesh_face_map; its triangle when it has none), the triangle in the mesh.
    pub fn pick_region(
        &mut self,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        out_ids: &mut [u32],
        out_depth: &mut [f32],
    ) -> Result<(), String> {
        // a frame that drew the Line Style holds the material in pick z, not the face: a read straight after one
        // (Hydra's primId / elementId AOVs) gets a pick frame of the same view first
        let lined = self.raster.as_ref().map_or(false, |r| r.frame_valid() && !r.pick_reusable());
        if let (true, Some((cw, ch, view, proj))) =
            (lined, self.last_raster.as_ref().map(|c| (c.width, c.height, c.view, c.proj)))
        {
            self.pick_prepare(cw, ch, view, proj)?;
        }
        let raster = self.raster.as_mut().ok_or("raster pick: no raster frame yet")?;
        raster.read_region(&self.ctx, x, y, w, h, out_ids, out_depth)?;
        if !self.face_maps.is_empty() {
            let mut by_object: HashMap<u32, &[u32]> = HashMap::with_capacity(self.face_maps.len());
            for (id, faces) in &self.face_maps {
                if let Some(m) = self.meshes.get(id) {
                    by_object.insert(m.object_id & PICK_ID_MASK, faces.as_slice());
                }
            }
            map_pick_elements(out_ids, |oid| by_object.get(&oid).copied());
        } else {
            // still move the triangle into slot 3, so the layout never depends on whether faces were sent
            map_pick_elements(out_ids, |_| None);
        }
        Ok(())
    }

    /// What a pick through one camera and size answers from, as one number: the meshes, their places, their materials'
    /// cut-outs and sculpt steps (shadow_casters_serial: note_shadow_casters runs before any of them is drawn), and the
    /// raster look's settings that leave pixels out. The same number, camera and size: the same ids. Read after a frame.
    pub fn pick_scene_key(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let o = &self.raster_opts;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (self.shadow_casters_serial, self.view_mode as i32, o.flags).hash(&mut h);
        // (Solid drawn for Material while its shaders compile cuts nothing out)
        [self.raster_drawn, self.raster_pick_drawn].map(|d| d.map(|(m, core)| (m as i32, core))).hash(&mut h);
        [o.xray_alpha, o.wire_width_px, o.hair_width_scale].map(f32::to_bits).hash(&mut h);
        o.clip.map(|p| p.map(f32::to_bits)).hash(&mut h); // what is cut away has no ids
        self.raster_front.hash(&mut h);
        h.finish()
    }

    /// The items shown In front from the next raster frame on: objects (rt_set_mesh ids; tag bits ignored) and the places
    /// of a mesh several items share.
    pub fn set_raster_front(&mut self, objects: &[u32], places: &[HiddenPlace]) {
        let mut ids: Vec<u32> = objects.iter().map(|&id| id & PICK_ID_MASK).collect();
        ids.sort_unstable();
        ids.dedup();
        let mut at: Vec<HiddenPlace> = places.iter().map(|p| HiddenPlace { object: p.object & PICK_ID_MASK, ..*p }).collect();
        at.sort_unstable();
        at.dedup();
        if self.raster_front != (ids.clone(), at.clone()) {
            self.raster_front = (ids, at);
            self.last_raster = None; // its pick target's ids are the old order's
        }
    }

    /// Makes the pick target hold the `width` x `height` picture through (`view_mat`, `proj_mat`) for
    /// pick_region: the last raster frame when it is that picture (a click on the view just drawn), else one
    /// pick-only raster frame (Rendered view, another camera, another size). Ok(false): the live targets are
    /// exported to the host (the window's shared images) and another size, and a pick frame would resize them under
    /// it (the host picks another way); private targets are resized. The path tracer's refinement is not restarted
    /// by a pick frame: its history flags are put back.
    pub fn pick_prepare(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
    ) -> Result<bool, String> {
        self.pick_prepare_hiding(width, height, view_mat, proj_mat, &[], &[])
    }

    /// As pick_prepare, with the objects `hidden` (rt_set_mesh object ids; tag bits ignored) and the `places` of a mesh
    /// several items share left out of the pick frame. Anything hidden always draws a pick-only raster frame (never reuses the last frame), and that
    /// frame is not kept for a later reuse (last_raster = None).
    pub fn pick_prepare_hiding(
        &mut self,
        width: u32,
        height: u32,
        view_mat: Mat4,
        proj_mat: Mat4,
        hidden: &[u32],
        places: &[HiddenPlace],
    ) -> Result<bool, String> {
        let ask = RasterCam {
            width,
            height,
            view: view_mat,
            proj: proj_mat,
        };
        let exported = self.targets.as_ref().map_or(false, |t| t.out_color.win32_handle != 0);
        let targets = pick_size_guard(self.targets.as_ref().map(|t| (t.width, t.height)), exported);
        let hiding = !hidden.is_empty() || !places.is_empty();
        let frame_valid = !hiding && self.raster.as_ref().map_or(false, |r| r.pick_reusable());
        match pick_frame_plan(self.last_raster.as_ref(), frame_valid, targets, &ask) {
            PickFrame::Reuse => Ok(true),
            PickFrame::Refuse => Ok(false),
            PickFrame::Render => {
                self.ctx.wait_async()?;
                let (was_pt, was_frame) = (self.last_mode_pathtrace, self.frame_index);
                let mut ids: Vec<u32> = hidden.iter().map(|&id| id & PICK_ID_MASK).collect();
                ids.sort_unstable();
                ids.dedup();
                self.pick_hidden = ids;
                self.pick_hidden_places = places.iter().map(|p| HiddenPlace { object: p.object & PICK_ID_MASK, ..*p }).collect();
                self.pick_hidden_places.sort_unstable();
                self.pick_hidden_places.dedup();
                self.pick_frame = true;
                let r = self.render_raster(width, height, view_mat, proj_mat, false);
                self.pick_frame = false;
                self.pick_hidden.clear();
                self.pick_hidden_places.clear();
                self.last_mode_pathtrace = was_pt;
                self.frame_index = was_frame;
                if was_pt || hiding {
                    // the shown picture is the path tracer's, or this frame left objects out: the next pick must
                    // not take this frame for the view
                    self.last_raster = None;
                }
                r.map(|_| true)
            }
        }
    }

    /// World-space geometric normal of a picked triangle (`object_id` without tags, `instance` in the mesh,
    /// `triangle` in the mesh: pick_region's slots 0, 1, 3). None when no such mesh / triangle.
    pub fn pick_normal(&self, object_id: u32, instance: u32, triangle: u32) -> Option<Vec3> {
        let (&id, m) = self.meshes.iter().find(|(_, m)| (m.object_id & PICK_ID_MASK) == (object_id & PICK_ID_MASK))?;
        let i0 = (triangle as usize).checked_mul(3)?;
        let idx: Vec<u32> = match m.indices.all() {
            Some(all) => all.get(i0..i0 + 3)?.to_vec(),
            None => {
                let r = self.scene_ranges.iter().find(|r| r.mesh_id == id).filter(|r| triangle < r.tri_cnt)?;
                self.index_buf.as_ref()?.read(&self.ctx, (r.i_off as u64 + i0 as u64) * 4, 3).ok()?
            }
        };
        let corners = self.corners_now(id, [idx[0], idx[1], idx[2]])?;
        let xf = m
            .transforms
            .get(instance as usize)
            .or_else(|| m.transforms.first())
            .copied()
            .unwrap_or(Mat4::IDENTITY);
        triangle_world_normal(corners, xf)
    }

    /// Zero-alloc copy directly from persistently mapped readback staging buffers (after render_interactive)
    pub unsafe fn copy_mapped_readback(&self, out_color: *mut f32, out_depth: *mut f32) -> Result<(), String> {
        let t = self.targets.as_ref().ok_or("No frame targets")?;
        let (color, depth) = t.shown()?;
        let px = (t.width as usize) * (t.height as usize);
        if !out_color.is_null() {
            std::ptr::copy_nonoverlapping(color.mapped as *const f32, out_color, px * 4);
        }
        if !out_depth.is_null() {
            std::ptr::copy_nonoverlapping(depth.mapped as *const f32, out_depth, px);
        }
        Ok(())
    }

    /// Wave 24: start OIDN's DLL load and device init (the Vulkan GPU's OIDN device, as take_oidn_init would open it)
    /// on a worker thread, so it overlaps the scene sync and the path tracing of a final render that will be
    /// denoised. Once per renderer; nothing when OIDN was already opened or tried, or ROSTRUM_RT_OIDN_PREWARM=0.
    pub fn prewarm_oidn(&mut self) {
        if self.oidn_tried || self.oidn.is_some() || self.oidn_run.is_some() || self.oidn_prewarm.is_some() || self.oidn_by.as_ref().is_some_and(|b| b.there()) {
            return;
        }
        if std::env::var("ROSTRUM_RT_OIDN_PREWARM").map(|v| v.trim() == "0").unwrap_or(false) {
            return;
        }
        let (uuid, luid) = (self.ctx.device_uuid, self.ctx.device_luid);
        match std::thread::Builder::new()
            .name("rostrum-oidn-init".into())
            .spawn(move || OidnDenoiser::new_for_vulkan_device(Some(uuid), luid))
        {
            Ok(h) => self.oidn_prewarm = Some(h),
            Err(e) => eprintln!("[rostrum-rt] OIDN prewarm thread: {e}"),
        }
    }

    /// The OIDN denoiser for the Vulkan GPU (zero-copy sharing needs the same device): the prewarmed one when
    /// prewarm_oidn started it (waits for it to finish), else opened here.
    fn take_oidn_init(&mut self) -> Result<OidnDenoiser, String> {
        if let Some(oidn) = self.oidn_by.take().and_then(|b| b.take()) {
            return Ok(oidn);
        }
        match self.oidn_prewarm.take() {
            Some(h) => h.join().unwrap_or_else(|_| Err("OIDN init thread panicked".into())),
            None => OidnDenoiser::new_for_vulkan_device(Some(self.ctx.device_uuid), self.ctx.device_luid),
        }
    }

    /// Per-shot film post parameters from the shot's own fields / `compNodes` (`rt_set_cinema_post`).
    pub fn set_cinema_post(&mut self, bloom: f32, bloom_threshold: f32, halation: f32, vignette: f32, grain: f32) {
        let p = crate::cinema_post::CinemaPostParams {
            bloom,
            bloom_threshold,
            halation,
            vignette,
            grain,
        }
        .sanitized();
        self.cinema_post_params = p;
        if let Some(cp) = self.cinema_post.as_mut() {
            cp.set_params(p);
        }
    }

    /// Wave 24: the cinema post (bloom, halation, vignette, grain), made the first time a frame would apply it; None
    /// while every strength is 0 (CinemaPostParams::is_noop: apply would return at once).
    fn ensure_cinema_post(&mut self) {
        if let Some(cp) = self.cinema_post.as_mut() {
            cp.set_params(self.cinema_post_params);
            return;
        }
        if self.cinema_post_failed || self.cinema_post_params.is_noop() {
            return;
        }
        match crate::cinema_post::CinemaPostState::new(&self.ctx) {
            Ok(mut cp) => {
                cp.set_exposure_gain(self.ev_gain);
                cp.set_params(self.cinema_post_params);
                self.cinema_post = Some(cp);
                // its 4 pipelines into the disk cache (a no-op when they came from it: same size as loaded)
                self.pipeline_cache_store.save(&self.ctx);
            }
            Err(e) => {
                eprintln!("[rostrum-rt] cinema post unavailable: {e}");
                self.cinema_post_failed = true;
            }
        }
    }

    pub fn readback_color_and_depth(
        &mut self,
        denoise: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let mut res = self.readback_color_and_depth_unlined(denoise);
        // a path-traced frame (a Luna Raster frame drew its lines on the GPU: line_gpu.rs); off: returns at once
        if let (Ok((color, depth)), Some(t), true) =
            (res.as_mut(), self.targets.as_ref(), self.last_mode_pathtrace && !self.line_pt_drawn)
        {
            self.apply_line_style_flat(t.width as usize, t.height as usize, color, depth);
        }
        res
    }

    /// readback_color_and_depth without the Line Style: an XPU slice's (its lines go on the merged frame once,
    /// xpu_render.rs render_frame_xpu, where the merged AOV 8 holds sample 0's ids).
    pub fn readback_color_and_depth_unlined(
        &mut self,
        denoise: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let res = self.readback_color_and_depth_impl(denoise);
        // ROSTRUM_RT_TIMESTAMPS=1: the frame ends with its output, so its per-stage summary prints here
        if let Some(t) = self.gpu_ts.as_mut() {
            t.report("frame");
        }
        res
    }

    /// OIDN's scratch scales with the GPU (brief 03 §5): half of what is free above half the reserve, no fixed ceiling
    /// (was 8 GB, before that 2 GB): the free VRAM decides.
    fn oidn_max_mem_mb(&self) -> i32 {
        let free_mb = (self.ctx.vram_free_headroom() >> 20) as i32;
        let reserve_mb = (self.ctx.vram_safety_reserve() >> 20) as i32;
        let avail_mb = (free_mb - reserve_mb / 2).max(128);
        ((avail_mb / 2) as u64).clamp(crate::vram_budget::OIDN_MAX_MEM_MB_FLOOR, i32::MAX as u64) as i32
    }

    /// The frame's planes (or a tile's) packed for OIDN (`push`: size, floats a plane, 0, corner); true when some of it
    /// is specular.
    fn oidn_pack(&mut self, pipe: vk::Pipeline, push: [u32; 8]) -> Result<bool, String> {
        let (cnt_buf, flag_rb) = (self.wf_counters_buf.buffer, self.oidn_flag_rb.buffer);
        let mut ts = self.gpu_ts.take();
        let res = submit_timed(&self.ctx, &mut ts, TsStage::OidnPack, |cmd| unsafe {
            let mb_fill = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)];
            self.ctx.device.cmd_fill_buffer(cmd, cnt_buf, 0, 128, 0);
            self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb_fill));
            self.record_oidn(cmd, pipe, &push);
            let mb_copy = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
            self.ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&mb_copy));
            let copy_flag = [vk::BufferCopy::default().src_offset(19 * 4).dst_offset(0).size(4)];
            self.ctx.device.cmd_copy_buffer(cmd, cnt_buf, flag_rb, &copy_flag);
        });
        self.gpu_ts = ts;
        res?;
        Ok(unsafe { *(self.oidn_flag_rb.mapped as *const u32) != 0 })
    }

    /// What OIDN made of them back into the picture (`push`: as `oidn_pack`'s, then the tile's own part, x | y << 16).
    fn oidn_unpack(&mut self, pipe: vk::Pipeline, has_spec: bool, mut push: [u32; 8]) -> Result<(), String> {
        let grain_q8 = ((self.cinema_post_params.grain * 256.0).round() as u32).min(65535);
        push[3] = u32::from(has_spec) | (grain_q8 << 1);
        let mut ts = self.gpu_ts.take();
        let res = submit_timed(&self.ctx, &mut ts, TsStage::OidnUnpack, |cmd| self.record_oidn(cmd, pipe, &push));
        self.gpu_ts = ts;
        res
    }

    fn record_oidn(&self, cmd: vk::CommandBuffer, pipe: vk::Pipeline, push: &[u32; 8]) {
        let d = &self.ctx.device;
        unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.pipe_layout, 0, &[self.desc_set], &[]);
            d.cmd_push_constants(cmd, self.pipe_layout, wf_push_stages(&self.ctx), 0, bytemuck::bytes_of(push));
            d.cmd_dispatch(cmd, push[0].div_ceil(8), push[1].div_ceil(8), 1);
        }
    }

    fn readback_color_and_depth_impl(
        &mut self,
        denoise: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        self.ctx.wait_async()?;
        self.settle_oidn();
        self.ensure_cinema_post();
        let (w, h) = {
            let t = self.targets.as_ref().ok_or("No frame targets")?;
            (t.width, t.height)
        };
        let px = (w as usize) * (h as usize);
        let need_builtin = (self.aov_mask & (1u32 << 22)) != 0;
        let aov_split = denoise && self.last_mode_pathtrace && !self.last_was_furnace;
        let need_albedo_normal = denoise || need_builtin || self.line_needs_normals();
        let need_diff_spec = aov_split || need_builtin;
        let aov_slots_bytes = (self.aov_slot_count as usize) * px * 16;
        let has_lazy_aovs = self.aov_slot_count > 0
            && self.last_mode_pathtrace
            && !self.last_was_furnace
            && self.aov_buf.is_some()
            && self.aov_readback_buf.is_some();
        // the beauty (gOutColor) already holds the GPU (zero-copy) OIDN result: the readback below then only copies it
        // and the passes, and denoises the passes (light groups / diffuse / glossy), never the beauty a second time
        let mut beauty_denoised = false;

        // Zero-Copy Vulkan <-> CUDA OIDN 2 of the beauty. Also with extra passes bound (has_lazy_aovs: an EXR's Masks /
        // depth / cryptomatte, light groups): the beauty is denoised on the GPU exactly as a beauty-only frame is (the
        // same pack: DoF frames denoise the whole colour, bokeh included), then the passes are read back below. Was
        // `!has_lazy_aovs` here, so any bound pass sent the beauty to the host split path (diffuse + glossy denoised,
        // the rest added back raw: speckled bokeh) and core drew such frames twice (core hydra.cpp Hydra::draw).
        if denoise
            && aov_split
            && !self.oidn_shared_disabled
            && (self.ctx.supports_win32_interop || self.ctx.supports_fd_interop)
        {
            if !self.oidn_tried {
                self.oidn_tried = true;
                // M4: the OIDN device that IS the Vulkan GPU (zero-copy sharing needs the same device)
                match self.take_oidn_init() {
                    Ok(d) => {
                        eprintln!("[rostrum-rt] OIDN 2 initialized ({})", d.device_kind);
                        self.oidn = Some(d);
                    }
                    Err(e) => eprintln!("[rostrum-rt] OIDN unavailable: {e}"),
                }
            }
            // any GPU backend that imports this platform's Vulkan memory (CUDA, SYCL, HIP), not only CUDA
            let zero_copy = self.oidn.as_ref().map_or(false, |d| d.supports_external_mem());
            if zero_copy {
                const OIDN_PAD: u32 = 64;
                let full_shared_bytes = ((((w as u64) * (h as u64) * 12 + 255) / 256) * 256) * 7;
                let reserve = self.ctx.vram_safety_reserve();
                let cur_shared = self.oidn_shared_buf.as_ref().map_or(0, |b| b.size);
                if self.ctx.vram_free_headroom() + cur_shared < full_shared_bytes + reserve + 512 * 1024 * 1024 {
                    self.free_gi_buffers();
                    self.keep_images(TRACED);
                    self.free_wf_buffers();
                    self.free_di_buffers();
                }

                let cur_shared_after = self.oidn_shared_buf.as_ref().map_or(0, |b| b.size);
                let free_now = self.ctx.vram_free_headroom() + cur_shared_after;
                let ceil_div = |a: u32, b: u32| (a + b - 1) / b;
                let (ox, oy) = if full_shared_bytes + reserve + 512 * 1024 * 1024 <= free_now {
                    (1u32, 1u32)
                } else {
                    let oidn_buf_budget = free_now
                        .saturating_sub(reserve + 512 * 1024 * 1024)
                        .max(128 * 1024 * 1024);
                    let wh_px = ((w as u64) * (h as u64)).max(1);
                    let max_oidn_px = (oidn_buf_budget / 84).clamp((512 * 512).min(wh_px), wh_px);
                    let mut tx = 1u32;
                    let mut ty = 1u32;
                    loop {
                        let cw = ceil_div(w, tx);
                        let ch = ceil_div(h, ty);
                        let pw = (cw + 2 * OIDN_PAD).min(w);
                        let ph = (ch + 2 * OIDN_PAD).min(h);
                        if (pw as u64) * (ph as u64) <= max_oidn_px || (tx >= 8 && ty >= 8) {
                            break;
                        }
                        if cw >= ch && tx < 8 {
                            tx += 1;
                        } else if ty < 8 {
                            ty += 1;
                        } else {
                            tx += 1;
                        }
                    }
                    (tx, ty)
                };

                let core_w = ceil_div(w, ox);
                let core_h = ceil_div(h, oy);
                let max_padded_px = if ox == 1 && oy == 1 {
                    (w as usize) * (h as usize)
                } else {
                    ((core_w + 2 * OIDN_PAD).min(w) as usize) * ((core_h + 2 * OIDN_PAD).min(h) as usize)
                };
                if ox * oy > 1 {
                    let est_mb = ((max_padded_px * 84) / (1024 * 1024)).max(1);
                    eprintln!(
                        "[rostrum-rt] Adaptive Tiled OIDN: {}x{} -> {}x{} tiles (pad={}px, shared={} MB)",
                        w, h, ox, oy, OIDN_PAD, est_mb
                    );
                }

                if let Ok((ext_handle, total_bytes)) = self.ensure_oidn_shared_buf(max_padded_px) {
                    let max_mem_mb = self.oidn_max_mem_mb();

                    let p_pack = self.extra_pipe("oidn_pack")?;
                    let p_unpack = self.extra_pipe("oidn_unpack")?;
                    // the denoised beauty (and the cinema post) go into out_color in place: the accumulation's own
                    // means are kept for a progressive render that continues after this read
                    self.keep_accumulation()?;
                    let mut all_ok = true;

                    for ty in 0..oy {
                        let cy0 = ty * core_h;
                        let cy1 = (cy0 + core_h).min(h);
                        if cy0 >= cy1 { continue; }
                        let py0 = if oy == 1 { 0 } else { cy0.saturating_sub(OIDN_PAD) };
                        let py1 = if oy == 1 { h } else { (cy1 + OIDN_PAD).min(h) };
                        let ph = py1 - py0;

                        for tx in 0..ox {
                            let cx0 = tx * core_w;
                            let cx1 = (cx0 + core_w).min(w);
                            if cx0 >= cx1 { continue; }
                            let px0 = if ox == 1 { 0 } else { cx0.saturating_sub(OIDN_PAD) };
                            let px1 = if ox == 1 { w } else { (cx1 + OIDN_PAD).min(w) };
                            let pw = px1 - px0;

                            let t_px = (pw as usize) * (ph as usize);
                            let plane_bytes = ((t_px * 12 + 255) / 256) * 256;
                            let plane_floats = (plane_bytes / 4) as u32;
                            let has_spec = self.oidn_pack(p_pack, [pw, ph, plane_floats, 0, px0, py0, 0, 0])?;
                            let t_oidn = std::time::Instant::now();
                            let zc_res = self.oidn.as_mut().unwrap().denoise_aov_split_external(
                                pw as usize,
                                ph as usize,
                                ext_handle,
                                total_bytes,
                                plane_bytes,
                                has_spec,
                                false,
                                max_mem_mb,
                            );
                            let zc_dt = t_oidn.elapsed();
                            self.last_timings.denoise_ms += zc_dt.as_secs_f64() * 1000.0;
                            if let Some(t) = self.gpu_ts.as_mut() {
                                t.add_host(TsStage::OidnRun, zc_dt);
                            }

                            match zc_res {
                                Ok(true) => {
                                    let ix0 = cx0 - px0;
                                    let iy0 = cy0 - py0;
                                    let ix1 = cx1 - px0;
                                    let iy1 = cy1 - py0;
                                    let inner_min = (ix0 & 0xFFFF) | ((iy0 & 0xFFFF) << 16);
                                    let inner_max = (ix1 & 0xFFFF) | ((iy1 & 0xFFFF) << 16);
                                    self.oidn_unpack(p_unpack, has_spec, [pw, ph, plane_floats, 0, px0, py0, inner_min, inner_max])?;
                                }
                                Ok(false) => {
                                    eprintln!("[rostrum-rt] Zero-copy Win32 OIDN unsupported; using host staging");
                                    self.oidn_shared_disabled = true;
                                    all_ok = false;
                                    break;
                                }
                                Err(e) => {
                                    eprintln!("[rostrum-rt] Zero-copy Win32 OIDN fallback ({e})");
                                    self.oidn_shared_disabled = true;
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        if !all_ok { break; }
                    }

                    if all_ok && has_lazy_aovs {
                        // the passes still need their readback (and their own denoise): the shared path below.
                        // No cinema post here, so the beauty stays strictly pre-post linear, matching the passes.
                        beauty_denoised = true;
                        if self.ctx.vram_free_headroom() < reserve.saturating_mul(2) {
                            self.free_oidn_shared_buf();
                        }
                    } else if all_ok {
                        // GPU Linear-HDR Cinema Optical Finishing (Bloom + Kodak Halation + Vignette + Sensor Grain)
                        if let (Some(cp), Some(t)) = (self.cinema_post.as_mut(), self.targets.as_ref()) {
                            cp.apply(&self.ctx, &t.out_color, w, h, self.frame_index)?;
                        }
                        self.ensure_shown()?;
                        let mut ts = self.gpu_ts.take();
                        let copy_res = match self.targets.as_ref().ok_or("No frame targets".to_string()).and_then(|t| Ok((t, t.shown()?))) {
                            Ok((t, to)) => submit_timed(&self.ctx, &mut ts, TsStage::Readback, |cmd| {
                                self.record_shown_readback(cmd, t, &to, w, h);
                            }),
                            Err(e) => Err(e),
                        };
                        self.gpu_ts = ts;
                        copy_res?;

                        let (color, depth) = {
                            let (rb_color, rb_depth) = self.targets.as_ref().ok_or("No frame targets")?.shown()?;
                            let mut color = vec![0.0f32; px * 4];
                            let mut depth = vec![1.0f32; px];
                            unsafe {
                                std::ptr::copy_nonoverlapping(rb_color.mapped as *const f32, color.as_mut_ptr(), px * 4);
                                std::ptr::copy_nonoverlapping(rb_depth.mapped as *const f32, depth.as_mut_ptr(), px);
                            }
                            (color, depth)
                        };
                        // Keep the Win32 shared buffer (and OIDN's import of it) for the next frame while free VRAM
                        // stays comfortably above the reserve: re-exporting it per frame cost a device-wide wait.
                        if self.ctx.vram_free_headroom() < reserve.saturating_mul(2) {
                            self.free_oidn_shared_buf();
                        }
                        return Ok((color, depth));
                    }
                }
            }
        }

        if need_albedo_normal || need_diff_spec {
            self.ensure_images(TRACED)?;
        }
        self.targets
            .as_mut()
            .unwrap()
            .ensure_aux_readbacks(&self.ctx, need_albedo_normal, need_diff_spec)?;
        self.ensure_shown()?;
        let t = self.targets.as_ref().unwrap();
        let (rb_color, rb_depth) = t.shown()?;
        let mut ts = self.gpu_ts.take();
        let copy_res = submit_timed(&self.ctx, &mut ts, TsStage::Readback, |cmd| unsafe {
            let copy_img = |img: vk::Image, dst: vk::Buffer| {
                GpuImage::transition(&self.ctx, cmd, img, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })];
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst,
                    &region,
                );
                GpuImage::transition(&self.ctx, cmd, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
            };
            copy_img(t.out_color.image, rb_color.buffer);
            copy_img(t.out_depth.image, rb_depth.buffer);
            // (made above when they are read back)
            let traced = |i: Img| t.get(i).unwrap().image;
            if need_albedo_normal {
                copy_img(traced(Img::Albedo), t.readback_aux.as_ref().unwrap().buffer);
                copy_img(traced(Img::Normal), t.readback_normal.as_ref().unwrap().buffer);
            }
            if need_diff_spec {
                copy_img(traced(Img::Accum), t.readback_diff.as_ref().unwrap().buffer);
                copy_img(traced(Img::PosObj), t.readback_spec.as_ref().unwrap().buffer);
            }
            if has_lazy_aovs {
                let src_b = self.aov_buf.as_ref().unwrap().buffer;
                let dst_b = self.aov_readback_buf.as_ref().unwrap().buffer;
                let copy_reg = [vk::BufferCopy::default().size(aov_slots_bytes as u64)];
                self.ctx.device.cmd_copy_buffer(cmd, src_b, dst_b, &copy_reg);
            }
        });
        self.gpu_ts = ts;
        copy_res?;

        let mut color = vec![0.0f32; px * 4];
        let mut depth = vec![1.0f32; px];
        unsafe {
            std::ptr::copy_nonoverlapping(rb_color.mapped as *const f32, color.as_mut_ptr(), px * 4);
            std::ptr::copy_nonoverlapping(rb_depth.mapped as *const f32, depth.as_mut_ptr(), px);
        }

        if has_lazy_aovs {
            let nf = (self.aov_slot_count as usize) * px * 4;
            self.aov_cpu.resize(nf, 0.0);
            let rb = self.aov_readback_buf.as_ref().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(rb.mapped as *const f32, self.aov_cpu.as_mut_ptr(), nf);
            }
            // which item each pixel is, by number (the card knows only its own slots)
            let ids = [crate::xpu::AOV_PRIM_DEPTH_SC, crate::xpu::AOV_CRYPTO0, crate::xpu::AOV_CRYPTO0 + 1, crate::xpu::AOV_CRYPTO0 + 2];
            let at = ids.map(|id| self.aov_slots[id as usize]);
            if at.iter().any(|&s| s != u32::MAX) {
                let (mut first, mut ranks) = (None, vec![]);
                for (slot, pass) in self.aov_cpu.chunks_exact_mut(px * 4).enumerate() {
                    if slot as u32 == at[0] {
                        first = Some(pass);
                    } else if at[1..].contains(&(slot as u32)) {
                        ranks.push(pass);
                    }
                }
                number_ids(&self.scene_ranges, &self.item_meshes, self.geometry.slot_count(self.has_placeholder_mesh), first, ranks.into_iter());
            }
        } else {
            self.aov_cpu.clear();
        }

        if need_albedo_normal {
            self.aov_albedo_cpu.resize(px * 4, 0.0);
            self.aov_normal_cpu.resize(px * 4, 0.0);
            unsafe {
                std::ptr::copy_nonoverlapping(t.readback_aux.as_ref().unwrap().mapped as *const f32, self.aov_albedo_cpu.as_mut_ptr(), px * 4);
                std::ptr::copy_nonoverlapping(t.readback_normal.as_ref().unwrap().mapped as *const f32, self.aov_normal_cpu.as_mut_ptr(), px * 4);
            }
        }
        if need_diff_spec {
            self.aov_diff_cpu.resize(px * 4, 0.0);
            self.aov_spec_cpu.resize(px * 4, 0.0);
            unsafe {
                std::ptr::copy_nonoverlapping(t.readback_diff.as_ref().unwrap().mapped as *const f32, self.aov_diff_cpu.as_mut_ptr(), px * 4);
                std::ptr::copy_nonoverlapping(t.readback_spec.as_ref().unwrap().mapped as *const f32, self.aov_spec_cpu.as_mut_ptr(), px * 4);
            }
        }

        if denoise {
            // host fallback (no zero-copy OIDN): exactly the GPU pack's denoise (oidn_pack.slang). A depth-of-field frame
            // denoises its whole colour (out-of-focus emitters and sky included, else their bokeh stays raw speckle); a
            // pinhole frame denoises ONE beauty, diffuse + glossy, against the albedo / normal guides and adds the sharp
            // emission back untouched. Wave 17 (Veach Ajar Door #4): this path used to denoise the glossy half on its
            // own against a flat white albedo (denoise_aov_split). Everything seen through glass or in a mirror is in
            // that half (the camera path's first event is a transmission / specular one), so the painting behind
            // thin-walled cover glass, guided by its own albedo in the GPU path, was smeared into a flat sheet here.
            let dof_active = self.aperture_radius > 1e-5 && self.focus_distance > 1e-3;
            let host_split = aov_split && !dof_active && !beauty_denoised;
            let (mut beauty, emit) = if host_split {
                let diff = &self.aov_diff_cpu;
                let spec = &self.aov_spec_cpu;
                let mut beauty = vec![0.0f32; px * 4];
                let mut emit = vec![0.0f32; px * 4];
                for i in 0..px {
                    let k = i * 4;
                    for c in 0..3 {
                        let ds = (diff[k + c] + spec[k + c]).max(0.0);
                        beauty[k + c] = ds;
                        emit[k + c] = (color[k + c] - diff[k + c] - spec[k + c]).max(0.0);
                    }
                    beauty[k + 3] = color[k + 3];
                }
                (beauty, emit)
            } else {
                (Vec::new(), Vec::new())
            };

            if !self.oidn_tried {
                self.oidn_tried = true;
                // M4: the OIDN device that IS the Vulkan GPU (zero-copy sharing needs the same device)
                match self.take_oidn_init() {
                    Ok(d) => {
                        eprintln!("[rostrum-rt] OIDN 2 initialized ({})", d.device_kind);
                        self.oidn = Some(d);
                    }
                    Err(e) => eprintln!("[rostrum-rt] OIDN unavailable: {e}"),
                }
            }
            let albedo = &self.aov_albedo_cpu;
            let normal = &self.aov_normal_cpu;
            let t_oidn = std::time::Instant::now();
            if let Some(oidn) = self.oidn.as_mut() {
                if beauty_denoised {
                    // the beauty was denoised on the GPU above: only the passes below
                } else if host_split {
                    oidn.denoise_rgba32f(w as usize, h as usize, &mut beauty, albedo, normal)?;
                    for k in 0..px * 4 {
                        if k % 4 != 3 {
                            color[k] = (beauty[k] + emit[k]).max(0.0);
                        }
                    }
                } else {
                    oidn.denoise_rgba32f(w as usize, h as usize, &mut color, albedo, normal)?;
                }
                // M4: the light groups (lg0..lg7 + lgRest, AOV ids 13..=21) and the readable diffuse / glossy passes
                // are denoised against ONE prefiltered albedo / normal pair (OIDN cleanAux, as Cycles / Blender's
                // light-group denoising): every pass sees the same guides, so the sum of the denoised light groups
                // stays the denoised beauty and Compose relights without noise.
                let lg_slots: Vec<usize> = if has_lazy_aovs {
                    (13usize..=21)
                        .map(|id| self.aov_slots[id])
                        .filter(|s| *s != u32::MAX)
                        .map(|s| s as usize)
                        .collect()
                } else {
                    Vec::new()
                };
                let ds_on = need_builtin && self.aov_diff_cpu.len() >= px * 4 && self.aov_spec_cpu.len() >= px * 4;
                if !lg_slots.is_empty() || ds_on {
                    let mut g_albedo = albedo.clone();
                    let mut g_normal = normal.clone();
                    let max_mem = self.wf_vram_plan.as_ref().and_then(|p| crate::oidn::plan_max_mem_mb(&p.oidn));
                    let res = oidn.prefilter_guides(w as usize, h as usize, &mut g_albedo, &mut g_normal).and_then(|_| {
                        let mut passes: Vec<&mut [f32]> = self
                            .aov_cpu
                            .chunks_mut(px * 4)
                            .enumerate()
                            .filter(|(i, ch)| ch.len() == px * 4 && lg_slots.contains(i))
                            .map(|(_, ch)| ch)
                            .collect();
                        if ds_on {
                            passes.push(&mut self.aov_diff_cpu[..px * 4]);
                            passes.push(&mut self.aov_spec_cpu[..px * 4]);
                        }
                        oidn.denoise_aov_batch(w as usize, h as usize, &g_albedo, &g_normal, &mut passes, max_mem)
                    });
                    if let Err(e) = res {
                        eprintln!("[rostrum-rt] light-group / AOV denoise skipped: {e}");
                    }
                }
            }
            let oidn_dt = t_oidn.elapsed();
            self.last_timings.denoise_ms += oidn_dt.as_secs_f64() * 1000.0;
            if std::env::var("ROSTRUM_PERF").ok().is_some_and(|v| !matches!(v.trim(), "" | "0" | "false" | "no" | "off")) {
                eprintln!("perf-info 3d rt.oidn {:.1} ms w={w} h={h}", oidn_dt.as_secs_f64() * 1000.0);
            }
            if let Some(t) = self.gpu_ts.as_mut() {
                t.add_host(TsStage::OidnRun, oidn_dt);
            }
        }

        if denoise && has_lazy_aovs {
            self.temporal_denoise_final(w, h, &mut color)?;
        }

        if has_lazy_aovs && need_builtin && self.aov_slots[0] != u32::MAX && self.aov_spec_cpu.len() >= px * 4 {
            let t_off = (self.aov_slots[0] as usize) * px * 4;
            if t_off + px * 4 <= self.aov_cpu.len() {
                for i in 0..px {
                    let k = i * 4;
                    self.aov_spec_cpu[k] = (self.aov_spec_cpu[k] - self.aov_cpu[t_off + k]).max(0.0);
                    self.aov_spec_cpu[k + 1] = (self.aov_spec_cpu[k + 1] - self.aov_cpu[t_off + k + 1]).max(0.0);
                    self.aov_spec_cpu[k + 2] = (self.aov_spec_cpu[k + 2] - self.aov_cpu[t_off + k + 2]).max(0.0);
                }
            }
        }

        Ok((color, depth))
    }

    /// M4: temporal sequence denoise of a final (OIDN) frame, guided by Luna's motion / hit distance / object id
    /// passes (AOV ids 9 and 8, read from `aov_cpu`): with rostrum:rt:temporal_denoise on and both passes rendered.
    /// One-device frames call it from the readback; multi-device frames (xpu_render.rs) call it on the merged frame.
    pub fn temporal_denoise_final(&mut self, w: u32, h: u32, color: &mut [f32]) -> Result<(), String> {
        let px = (w as usize) * (h as usize);
        let (s_mot, s_pds) = (self.aov_slots[9], self.aov_slots[8]);
        if self.temporal_denoise && s_mot != u32::MAX && s_pds != u32::MAX {
            let vram_need = px as u64 * TD_VRAM_BYTES_PER_PX;
            let held = self.temporal.as_ref().map_or(0, |t| (t.width as u64) * (t.height as u64) * TD_VRAM_BYTES_PER_PX);
            if self.ctx.vram_free_headroom() + held < vram_need + self.ctx.vram_safety_reserve() {
                eprintln!("[rostrum-rt] temporal denoise skipped: {} MB of VRAM needed", vram_need >> 20);
            } else {
                if self.temporal.is_none() {
                    self.temporal = Some(TemporalDenoiser::new(&self.ctx)?);
                }
                let (mo, po) = (s_mot as usize * px * 4, s_pds as usize * px * 4);
                if mo + px * 4 <= self.aov_cpu.len() && po + px * 4 <= self.aov_cpu.len() {
                    // by object: an item's number moves when items before it come or go between frames
                    let object_of = self.object_of_shown();
                    let mut first = self.aov_cpu[po..po + px * 4].to_vec();
                    for p in first.chunks_exact_mut(4) {
                        p[0] = f32::from_bits(object_of(p[0].to_bits()).unwrap_or(u32::MAX));
                    }
                    let normal = (self.aov_normal_cpu.len() >= px * 4).then(|| &self.aov_normal_cpu[..px * 4]);
                    let td = self.temporal.as_mut().unwrap();
                    if let Err(e) = td.run(
                        &self.ctx,
                        w,
                        h,
                        color,
                        &self.aov_cpu[mo..mo + px * 4],
                        &first,
                        normal,
                    ) {
                        eprintln!("[rostrum-rt] temporal denoise skipped: {e}");
                    }
                }
            }
        }
        Ok(())
    }

    /// `rostrum:rt:deep_samples` is on (a multi-device frame merges every device's records: xpu_render.rs).
    pub fn deep_samples_on(&self) -> bool {
        self.deep_samples
    }

    /// Luna rank 16 XPU: the AOV passes of a merged multi-device frame (xpu.rs XpuAovMerger: (aov id, px x 4)) become
    /// this renderer's passes, exactly where its own readback puts them (ids 0..21 in `aov_cpu` by slot, 100..103 the
    /// built-in diffuse / glossy / albedo / normal), so read_aov hands them out as after a one-device frame.
    pub fn set_xpu_merged_aovs(&mut self, px: usize, passes: Vec<(u32, Vec<f32>)>) {
        let nf = (self.aov_slot_count as usize) * px * 4;
        if nf > 0 {
            self.aov_cpu.resize(nf, 0.0);
        }
        for (id, data) in passes {
            if data.len() < px * 4 {
                continue;
            }
            match id {
                100 => self.aov_diff_cpu = data,
                101 => self.aov_spec_cpu = data,
                102 => self.aov_albedo_cpu = data,
                103 => self.aov_normal_cpu = data,
                id if (id as usize) < self.aov_slots.len() => {
                    let slot = self.aov_slots[id as usize];
                    if slot == u32::MAX {
                        continue;
                    }
                    let start = slot as usize * px * 4;
                    if start + px * 4 <= self.aov_cpu.len() {
                        self.aov_cpu[start..start + px * 4].copy_from_slice(&data[..px * 4]);
                    }
                }
                _ => {}
            }
        }
    }

    /// Luna rank 16 XPU: denoises a merged frame's light groups (ids 13..21) and built-in diffuse / glossy passes
    /// against one prefiltered albedo / normal pair, as readback_color_and_depth does after a one-device frame (the
    /// sum of the denoised light groups stays the denoised beauty). Guides: the merged built-in albedo / normal when
    /// present, else this device's first-hit guides.
    pub fn denoise_xpu_merged_aovs(&mut self, w: u32, h: u32) -> Result<(), String> {
        let px = (w as usize) * (h as usize);
        let lg_slots: Vec<usize> = (13usize..=21)
            .map(|id| self.aov_slots[id])
            .filter(|s| *s != u32::MAX && (*s as usize + 1) * px * 4 <= self.aov_cpu.len())
            .map(|s| s as usize)
            .collect();
        let need_builtin = (self.aov_mask & (1u32 << 22)) != 0;
        let ds_on = need_builtin && self.aov_diff_cpu.len() >= px * 4 && self.aov_spec_cpu.len() >= px * 4;
        if lg_slots.is_empty() && !ds_on {
            return Ok(());
        }
        let merged_guides = self.aov_albedo_cpu.len() >= px * 4 && self.aov_normal_cpu.len() >= px * 4;
        let (mut g_albedo, mut g_normal) = if merged_guides {
            (self.aov_albedo_cpu[..px * 4].to_vec(), self.aov_normal_cpu[..px * 4].to_vec())
        } else {
            self.readback_aux()?
        };
        if !self.oidn_tried {
            self.oidn_tried = true;
            match self.take_oidn_init() {
                Ok(d) => {
                    eprintln!("[rostrum-rt] OIDN 2 initialized ({})", d.device_kind);
                    self.oidn = Some(d);
                }
                Err(e) => eprintln!("[rostrum-rt] OIDN unavailable: {e}"),
            }
        }
        let max_mem = self.wf_vram_plan.as_ref().and_then(|p| crate::oidn::plan_max_mem_mb(&p.oidn));
        let oidn = self.oidn.as_mut().ok_or("OIDN unavailable")?;
        oidn.prefilter_guides(w as usize, h as usize, &mut g_albedo, &mut g_normal)?;
        let mut passes: Vec<&mut [f32]> = self
            .aov_cpu
            .chunks_mut(px * 4)
            .enumerate()
            .filter(|(i, ch)| ch.len() == px * 4 && lg_slots.contains(i))
            .map(|(_, ch)| ch)
            .collect();
        if ds_on {
            passes.push(&mut self.aov_diff_cpu[..px * 4]);
            passes.push(&mut self.aov_spec_cpu[..px * 4]);
        }
        oidn.denoise_aov_batch(w as usize, h as usize, &g_albedo, &g_normal, &mut passes, max_mem)
    }

    /// M5-A XPU: denoises a merged multi-device frame (`color`: w x h linear RGBA, the mean over every device's
    /// samples) once, with OIDN on this (the primary) device, guided by this device's own first-hit albedo / normal
    /// of the same camera (first-hit guides barely depend on the sample set). Needs a finished render of this
    /// size on this renderer (its targets hold the guides).
    pub fn denoise_merged_rgba(&mut self, w: u32, h: u32, color: &mut [f32]) -> Result<(), String> {
        let px = (w as usize) * (h as usize);
        if color.len() < px * 4 {
            return Err("merged frame is smaller than w x h RGBA".into());
        }
        match self.targets.as_ref() {
            Some(t) if t.width == w && t.height == h => {}
            _ => return Err("no finished render of this size on the primary device".into()),
        }
        let (albedo, normal) = self.readback_aux()?;
        if !self.oidn_tried {
            self.oidn_tried = true;
            match self.take_oidn_init() {
                Ok(d) => {
                    eprintln!("[rostrum-rt] OIDN 2 initialized ({})", d.device_kind);
                    self.oidn = Some(d);
                }
                Err(e) => eprintln!("[rostrum-rt] OIDN unavailable: {e}"),
            }
        }
        match self.oidn.as_mut() {
            Some(oidn) => oidn.denoise_rgba32f(w as usize, h as usize, &mut color[..px * 4], &albedo, &normal),
            None => Err("OIDN unavailable".into()),
        }
    }

    pub fn readback_aux(&mut self) -> Result<(Vec<f32>, Vec<f32>), String> {
        let (w, h) = {
            self.ensure_images(TRACED)?;
            let t = self.targets.as_mut().ok_or("No frame targets")?;
            t.ensure_aux_readbacks(&self.ctx, true, false)?;
            (t.width, t.height)
        };
        let px = (w as usize) * (h as usize);

        let mut albedo = vec![0.0f32; px * 4];
        let mut normal = vec![0.0f32; px * 4];

        let read_one = |img: vk::Image, dst_slice: &mut [f32]| -> Result<(), String> {
            let t = self.targets.as_ref().unwrap();
            let aux_buf = t.readback_aux.as_ref().unwrap();
            self.ctx.submit_one_shot(|cmd| unsafe {
                GpuImage::transition(&self.ctx, cmd, img, vk::ImageLayout::GENERAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })];
                self.ctx.device.cmd_copy_image_to_buffer(
                    cmd,
                    img,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    aux_buf.buffer,
                    &region,
                );
                GpuImage::transition(&self.ctx, cmd, img, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::GENERAL);
            })?;
            unsafe {
                std::ptr::copy_nonoverlapping(aux_buf.mapped as *const f32, dst_slice.as_mut_ptr(), px * 4);
            }
            Ok(())
        };

        let (alb_img, norm_img) = {
            let t = self.targets.as_ref().unwrap();
            (t.need(Img::Albedo)?.image, t.need(Img::Normal)?.image)
        };
        read_one(alb_img, &mut albedo)?;
        read_one(norm_img, &mut normal)?;
        Ok((albedo, normal))
    }

    /// The shared picture: (colour's handle, bytes, depth's handle, bytes, `sem_ready`'s handle, `sem_taken`'s).
    pub fn interop_handles(&self) -> Option<(isize, u64, isize, u64, isize, isize)> {
        let t = self.targets.as_ref()?;
        let (sr, st) = (self.sem_ready?.1, self.sem_taken?.1);
        if t.out_color.win32_handle == 0 || t.out_depth.win32_handle == 0 {
            return None;
        }
        Some((
            t.out_color.win32_handle,
            t.out_color.alloc_size,
            t.out_depth.win32_handle,
            t.out_depth.alloc_size,
            sr,
            st,
        ))
    }
}

/// The shaders' volume list (Slice C): dense grids first, then NanoVDB grids, every one of them (the shaders loop to
/// `fogParams1.z` = its length; the grids' memory is the only bound).
fn combined_volumes(dense: &[GpuVolume], nvdb: &[GpuVolume]) -> Vec<GpuVolume> {
    dense.iter().chain(nvdb.iter()).copied().collect()
}

/// Slice C: tags each NanoVDB volume (`dims_offset = [0, flame offset, has flame, density offset]`, common.slang
/// volIsNanovdb) and drops the ones whose density grid offset is not 32-byte aligned or leaves no room for a grid
/// header (672 bytes) inside a `stream_len`-byte stream. Phase 1A: `dims_offset[2] == 1` names a second FloatGrid at
/// byte `dims_offset[1]` (flame, or temperature in kK for blackbody emission) that drives the volume's emission; an
/// unaligned / out-of-stream flame grid is dropped (logged) and the density grid drives it instead.
fn sanitize_nanovdb_volumes(vols: &[GpuVolume], stream_len: usize) -> Vec<GpuVolume> {
    const NVDB_GRID_HEADER_BYTES: usize = 672;
    let fits = |off: usize| off % 32 == 0 && off.saturating_add(NVDB_GRID_HEADER_BYTES) <= stream_len;
    vols.iter()
        .filter_map(|v| {
            let off = v.dims_offset[3] as usize;
            if !fits(off) {
                eprintln!("[rostrum-rt] NanoVDB volume at byte {off} of a {stream_len}-byte stream: dropped");
                return None;
            }
            let mut flame = [0u32, 0u32];
            if v.dims_offset[2] == 1 {
                let f = v.dims_offset[1] as usize;
                if fits(f) {
                    flame = [f as u32, 1];
                } else {
                    eprintln!("[rostrum-rt] NanoVDB flame grid at byte {f} of a {stream_len}-byte stream: dropped");
                }
            }
            let mut t = *v;
            t.dims_offset = [0, flame[0], flame[1], off as u32];
            Some(t)
        })
        .collect()
}

/// The camera's (near, far) clipping distances from its OpenGL-style projection (glam's *_rh_gl: z_axis.z = A,
/// w_axis.z = B). Perspective: A = (f + n) / (n - f), B = 2 f n / (n - f), so n = B / (A - 1), f = B / (A + 1)
/// (A = -1: an infinite far plane). Orthographic: A = -2 / (f - n), B = -(f + n) / (f - n), so n = (B + 1) / A,
/// f = (B - 1) / A. Distances along the view axis (Cycles' clip_start / clip_end are planar too). A near that is
/// not finite or negative is 0 (no near clip); an infinite far is 1e20 (no far clip); a far not past the near plane
/// (no real projection, e.g. identity) clips nothing. The sky / dome is never clipped, only geometry past the far plane.
fn camera_clip_range(proj: &Mat4, is_ortho: bool) -> (f32, f32) {
    let (a, b) = (proj.z_axis.z, proj.w_axis.z);
    let (n, f) = if is_ortho {
        if a.abs() < 1e-30 {
            return (0.0, 1e20);
        }
        ((b + 1.0) / a, (b - 1.0) / a)
    } else {
        let n = if (a - 1.0).abs() > 1e-30 { b / (a - 1.0) } else { 0.0 };
        let f = if (a + 1.0).abs() > 1e-7 { b / (a + 1.0) } else { f32::INFINITY };
        (n, f)
    };
    let n = if n.is_finite() && n > 0.0 { n } else { 0.0 };
    if f.is_nan() || f <= n {
        return (0.0, 1e20); // not a projection with a clipping range: clip nothing
    }
    (n, if f.is_finite() { f } else { 1e20 })
}

/// A glam affine Mat4 as the row-major 3x4 a VkTransformMatrixKHR holds (as build_instance_lists packs it).
fn mat4_rows3x4(m: &Mat4) -> [f32; 12] {
    let r = m.transpose();
    let mut out = [0.0f32; 12];
    out[0..4].copy_from_slice(&r.x_axis.to_array());
    out[4..8].copy_from_slice(&r.y_axis.to_array());
    out[8..12].copy_from_slice(&r.z_axis.to_array());
    out
}

/// Wave 24: bsdf.slang's GGX directional-albedo split-sum table as the GPU reads it (gGgxAlb: 512 x (A, B), row-major
/// 16 roughness rows x 32 NoV columns), parsed from the shader's own GGX_ALB_A / GGX_ALB_B arrays (one source; the
/// raster viewport still compiles them in).
fn ggx_albedo_table() -> Vec<[f32; 2]> {
    const SRC: &str = include_str!("../shaders/bsdf.slang");
    let parse = |name: &str| -> Vec<f32> {
        let head = format!("static const float {name}[512] = {{");
        let start = SRC.find(&head).map(|i| i + head.len()).expect("bsdf.slang GGX albedo table");
        let len = SRC[start..].find("};").expect("bsdf.slang GGX albedo table end");
        SRC[start..start + len]
            .split(',')
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(|t| t.parse::<f32>().expect("bsdf.slang GGX albedo value"))
            .collect()
    };
    let (a, b) = (parse("GGX_ALB_A"), parse("GGX_ALB_B"));
    assert!(a.len() == 512 && b.len() == 512, "bsdf.slang GGX albedo tables must hold 512 values each");
    a.into_iter().zip(b).map(|(a, b)| [a, b]).collect()
}

/// Slice D: the photon light-pick CDF over `lights` (numLights + 1 floats, cdf[0] = 0, cdf[n] = 1). Only point-like
/// lights get weight (distant, and spot / sphere of radius <= 1 mm): the path tracer cannot hit those, so their
/// caustics come from photons alone. None when no light can emit a photon (the pass is skipped).
fn photon_light_cdf(lights: &[GpuLight]) -> Option<Vec<f32>> {
    let mut cdf = Vec::with_capacity(lights.len() + 1);
    cdf.push(0.0f32);
    let mut sum = 0.0f64;
    for l in lights {
        let ty = l.pos_type[3].to_bits();
        let luma = 0.2126 * l.color_area[0] + 0.7152 * l.color_area[1] + 0.0722 * l.color_area[2];
        let point_like = ty == LIGHT_DISTANT || ((ty == LIGHT_SPOT || ty == LIGHT_SPHERE) && l.tangent_width[3] <= 1e-3);
        let w = if point_like { (luma.max(0.0) * l.dir_intensity[3].max(0.0)) as f64 } else { 0.0 };
        sum += if w.is_finite() { w } else { 0.0 };
        cdf.push(sum as f32);
    }
    if !(sum > 0.0) {
        return None;
    }
    for c in cdf.iter_mut() {
        *c = (*c as f64 / sum) as f32;
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }
    Some(cdf)
}

/// Slice D: the SPPM gather radius after `iteration` photon passes (caustics_vcm.slang cvProgressiveRadius):
/// r^2 = r0^2 * prod_{i < k} (i + alpha) / (i + 1), exact to 256 passes, its k^(alpha - 1) asymptote beyond.
fn caustic_progressive_radius(r0: f32, iteration: u32, alpha: f32) -> f32 {
    let a = alpha.clamp(0.05, 1.0) as f64;
    let m = iteration.min(256);
    let mut r2 = (r0 as f64) * (r0 as f64);
    for i in 0..m {
        r2 *= (i as f64 + a) / (i as f64 + 1.0);
    }
    if iteration > m {
        r2 *= (iteration as f64 / m as f64).powf(a - 1.0);
    }
    r2.sqrt() as f32
}

/// Copies one RGBA32F image into another of the same size, both in GENERAL, everything written before visible to the
/// copy and the copy visible to everything after.
unsafe fn copy_color_general(ctx: &VkContext, cmd: vk::CommandBuffer, src: vk::Image, dst: vk::Image, w: u32, h: u32) {
    let all = || {
        [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)]
    };
    ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all()));
    let layers = vk::ImageSubresourceLayers {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 1,
    };
    let region = [vk::ImageCopy::default()
        .src_subresource(layers)
        .dst_subresource(layers)
        .extent(vk::Extent3D { width: w, height: h, depth: 1 })];
    ctx.device.cmd_copy_image(cmd, src, vk::ImageLayout::GENERAL, dst, vk::ImageLayout::GENERAL, &region);
    ctx.device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&all()));
}

impl Drop for RtRenderer {
    fn drop(&mut self) {
        self.kernels.stop();
        // Wave 24: an OIDN init still running finishes (and its denoiser is released) before anything goes
        if let Some(h) = self.oidn_prewarm.take() {
            let _ = h.join();
        }
        self.settle_oidn();
        drop(self.oidn_by.take().and_then(|b| b.take()));
        unsafe { let _ = self.ctx.wait_idle(); }
        if let Some(r) = self.wf_ring.take() { r.destroy(&self.ctx); }
        if let Some(b) = self.hash_cache_buf.take() { b.destroy(&self.ctx); }
        if let Some(t) = self.gpu_ts.take() { t.destroy(&self.ctx); }
        if let Some(t) = self.live_times.take() { t.destroy(&self.ctx); }
        // Lazily made pipelines (AOV / full path tracer) join the on-disk cache too.
        self.pipeline_cache_store.save(&self.ctx);
        if let Some(r) = self.raster.take() { r.destroy(&self.ctx); }
        if let Some(l) = self.line_pt.take() { l.destroy(&self.ctx); }
        if let Some(k) = self.accum_keep.take() { k.destroy(&self.ctx); }
        if let Some(b) = self.raster_light_buf.take() { b.destroy(&self.ctx); }
        for t in [self.targets.take(), self.sizes.take_by()].into_iter().flatten() { t.destroy(&self.ctx); }
        for t in [self.tlas.take(), self.tlas_kept.take()].into_iter().flatten() { t.destroy(&self.ctx); }
        if let Some(t) = self.soft_scene.take() { t.destroy(&self.ctx); }
        for b in self.blases.drain(..) { b.destroy(&self.ctx); }
        for (_, t) in self.clay_trees.drain() { t.destroy(&self.ctx); }
        for (_, k) in self.kept_blases.drain() { k.destroy(&self.ctx); }
        if let Some(b) = self.vertex_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.uv1_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.attr_table_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.attr_data_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.curve_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.index_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.instance_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.material_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.light_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.light_grid_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.light_tables_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.svm_nodes_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.svm_data_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.volume_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.volume_voxel_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.nvdb_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.pt_decal_buf.take() { b.destroy(&self.ctx); }
        self.free_caustic_photon_buffers();
        if let Some(b) = self.aov_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.aov_readback_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.di_res.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.gi_res.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.wf_state_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.wf_hits_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.wf_shadows_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.wf_shadow_spec_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.wf_queues_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.wf_accum_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.guide_cells_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.guide_stats_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.guide_accum_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.guide_samples_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.guide_count_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.spectral_table_buf.take() { b.destroy(&self.ctx); }
        if let Some(mut cp) = self.cinema_post.take() { cp.destroy(&self.ctx); }
        if let Some(mut sg) = self.subdiv_gpu.take() { sg.destroy(&self.ctx); }
        if let Some(r) = self.strand_rider.take() { r.destroy(&self.ctx); }
        if let Some(c) = self.clay_cards.take() { c.destroy(&self.ctx); }
        if let Some(r) = self.rigs.take() { r.destroy(&self.ctx); }
        if let Some(g) = self.grabs.take() { g.destroy(&self.ctx); }
        if let Some(s) = self.shutter.take() { s.destroy(&self.ctx); }
        if let Some(td) = self.temporal.take() { td.destroy(&self.ctx); }
        if let Some(b) = self.deep_buf.take() { b.destroy(&self.ctx); }
        if let Some(mut d) = self.dlss_rr.take() { d.destroy(&self.ctx); }
        if let Some(oidn) = self.oidn.as_mut() { oidn.release_shared_buf(); }
        if let Some(b) = self.oidn_shared_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.idle_dn_buf.take() { b.destroy(&self.ctx); }
        if let Some(t) = self.dome_tex.take() { t.destroy(&self.ctx); }
        self.free_kept_domes();
        for t in self.textures.drain(..) { t.destroy(&self.ctx); }
        if let Some(b) = self.tex_feedback_buf.take() { b.destroy(&self.ctx); }
        if let Some(b) = self.tex_residency_buf.take() { b.destroy(&self.ctx); }
        self.sparse_tex.clear();
        if let Some(p) = self.sparse_pool.take() { p.destroy(&self.ctx); }
        // Destroy buffers held by value via swap/dummy or manual free
        unsafe {
            self.ctx.device.destroy_sampler(self.sampler, None);
            self.ctx.forget_the_view();
            for (s, _) in self.sem_ready.take().into_iter().chain(self.sem_taken.take()) {
                self.ctx.device.destroy_semaphore(s, None);
            }
            for (_, p) in self.extra_pipes.drain() { p.destroy(&self.ctx); }
            for (_, p) in self.ser_pipes.drain() { if let Some(p) = p { p.destroy(&self.ctx); } }
            self.ctx.device.destroy_descriptor_pool(self.desc_pool, None);
            self.ctx.device.destroy_pipeline_layout(self.pipe_layout, None);
            self.ctx.device.destroy_descriptor_set_layout(self.desc_layout, None);
            self.ctx.device.destroy_image_view(self.fallback_tex.image.view, None);
            self.ctx.device.destroy_image(self.fallback_tex.image.image, None);
            self.ctx.device.free_memory(self.fallback_tex.image.memory, None);
            self.ctx.device.destroy_image_view(self.dummy_storage_img.view, None);
            self.ctx.device.destroy_image(self.dummy_storage_img.image, None);
            self.ctx.device.free_memory(self.dummy_storage_img.memory, None);
            for b in [&self.cam_buf, &self.dummy_buf, &self.ggx_alb_buf, &self.dome_cdf_buf, &self.wf_counters_buf, &self.guide_params_buf, &self.caustic_params_buf, &self.oidn_flag_rb, &self.wf_status_rb] {
                if !b.mapped.is_null() { self.ctx.device.unmap_memory(b.memory); }
                self.ctx.device.destroy_buffer(b.buffer, None);
                self.ctx.device.free_memory(b.memory, None);
            }
        }
    }
}

/// Simple ACES/AgX-like preview tonemap + sRGB encode for standalone `rt_bench` PNG output
pub fn linear_to_srgb_u8(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

pub fn save_rgba32f_png(path: &std::path::Path, w: u32, h: u32, rgba: &[f32], tonemap: bool) -> Result<(), String> {
    let mut out = vec![0u8; (w * h * 4) as usize];
    for y in 0..h as usize {
        // Flip Y so GL bottom-up becomes PNG top-down
        let src_y = (h as usize - 1) - y;
        for x in 0..w as usize {
            let si = (src_y * w as usize + x) * 4;
            let di = (y * w as usize + x) * 4;
            let mut c = Vec3::new(rgba[si], rgba[si + 1], rgba[si + 2]).max(Vec3::ZERO);
            if tonemap {
                // Filmic ACES approximation for quick standalone preview (real app uses exact OCIO AgX)
                c = (c * (2.51 * c + Vec3::splat(0.03))) / (c * (2.43 * c + Vec3::splat(0.59)) + Vec3::splat(0.14));
            }
            out[di] = linear_to_srgb_u8(c.x);
            out[di + 1] = linear_to_srgb_u8(c.y);
            out[di + 2] = linear_to_srgb_u8(c.z);
            out[di + 3] = 255;
        }
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().map_err(|e| format!("png header: {e}"))?;
    writer.write_image_data(&out).map_err(|e| format!("png write: {e}"))?;
    Ok(())
}

#[cfg(test)]
mod motion_tests {
    use super::*;
    use glam::{Quat, Vec3};

    fn mesh(transforms: Vec<Mat4>) -> MeshCpu {
        MeshCpu {
            vertices: Held::default(),
            indices: Held::default(),
            card: 0,
            material_id: 0,
            object_id: 1,
            display_color: [0.8; 3],
            opaque: true,
            ray_mask: 3,
            prev_transforms: transforms.clone(),
            transforms,
            mask_shade: Vec::new(),
        }
    }

    /// Screen-space object motion as the interactive shaders see it (common.slang objectMotionPixels): the
    /// true previous position (prev view-proj x prev instance transform) minus the camera-only reprojection.
    fn object_motion_px(m: &MeshCpu, inst: usize, local: Vec3, view_proj: Mat4, w: f32, h: f32) -> f32 {
        let uv = |vp: Mat4, p: Vec3| {
            let c = vp * p.extend(1.0);
            glam::Vec2::new(c.x, c.y) / c.w.abs().max(1e-6) * 0.5 + 0.5
        };
        let cur = m.transforms[inst].transform_point3(local);
        let prev = m.prev_transforms[inst].transform_point3(local);
        let true_prev = uv(view_proj, prev);
        let cam_prev = uv(view_proj, cur);
        ((true_prev - cam_prev) * glam::Vec2::new(w, h)).length()
    }

    fn view_proj() -> Mat4 {
        let proj = Mat4::perspective_rh(0.8, 16.0 / 9.0, 0.1, 100.0);
        let view = Mat4::look_at_rh(Vec3::new(4.0, 3.0, 6.0), Vec3::ZERO, Vec3::Y);
        proj * view
    }

    #[test]
    fn moving_instance_has_motion_until_the_next_rendered_frame() {
        let mut m = mesh(vec![Mat4::IDENTITY]);
        assert!(!mesh_has_motion(&m));
        let moved = vec![Mat4::from_translation(Vec3::new(0.5, 0.0, 0.0))];
        assert!(stage_mesh_transforms(&mut m, moved));
        assert!(mesh_has_motion(&m));
        assert_eq!(m.prev_transforms[0], Mat4::IDENTITY, "prev = what the last frame drew");
        let corner = Vec3::new(1.0, 1.0, 1.0);
        assert!(object_motion_px(&m, 0, corner, view_proj(), 1920.0, 1080.0) > 10.0);

        // frame rendered: the motion is committed, gInstances must be rewritten (settle)
        assert!(commit_rendered_transforms(std::iter::once(&mut m)));
        assert!(!mesh_has_motion(&m), "a stopped object keeps no motion");
        assert_eq!(m.prev_transforms, m.transforms);
        assert!(object_motion_px(&m, 0, corner, view_proj(), 1920.0, 1080.0) < 1e-4);
        // the next frame has nothing left to settle
        assert!(!commit_rendered_transforms(std::iter::once(&mut m)));
    }

    #[test]
    fn rotating_instance_has_object_motion() {
        let start = Mat4::from_translation(Vec3::new(0.0, 0.5, 0.0));
        let mut m = mesh(vec![start]);
        let rotated = start * Mat4::from_quat(Quat::from_rotation_y(0.2));
        stage_mesh_transforms(&mut m, vec![rotated]);
        assert!(mesh_has_motion(&m));
        // a face corner of a unit cube sweeps across the screen; the rotation axis point does not move
        assert!(object_motion_px(&m, 0, Vec3::new(1.0, 1.0, 1.0), view_proj(), 1920.0, 1080.0) > 5.0);
        assert!(object_motion_px(&m, 0, Vec3::new(0.0, 1.0, 0.0), view_proj(), 1920.0, 1080.0) < 1e-3);
    }

    #[test]
    fn static_instance_has_no_motion() {
        let xf = Mat4::from_scale_rotation_translation(Vec3::splat(2.0), Quat::from_rotation_x(0.3), Vec3::ONE);
        let mut m = mesh(vec![xf, Mat4::IDENTITY]);
        // the host re-sends the same transforms: still no motion
        stage_mesh_transforms(&mut m, vec![xf, Mat4::IDENTITY]);
        assert!(!mesh_has_motion(&m));
        assert!(!commit_rendered_transforms(std::iter::once(&mut m)));
        for i in 0..2 {
            assert!(object_motion_px(&m, i, Vec3::new(0.3, -0.7, 0.2), view_proj(), 1920.0, 1080.0) < 1e-4);
        }
    }

    #[test]
    fn several_updates_between_frames_keep_the_rendered_prev() {
        let mut m = mesh(vec![Mat4::IDENTITY]);
        stage_mesh_transforms(&mut m, vec![Mat4::from_translation(Vec3::X)]);
        stage_mesh_transforms(&mut m, vec![Mat4::from_translation(Vec3::X * 2.0)]);
        // the motion vector spans both updates: from the frame on screen to now
        assert_eq!(m.prev_transforms[0], Mat4::IDENTITY);
        assert_eq!(m.transforms[0], Mat4::from_translation(Vec3::X * 2.0));
    }

    #[test]
    fn instance_count_change_starts_without_motion() {
        let mut m = mesh(vec![Mat4::IDENTITY]);
        let next = vec![Mat4::from_translation(Vec3::X), Mat4::from_translation(Vec3::Y)];
        assert!(!stage_mesh_transforms(&mut m, next.clone()), "count changed");
        assert_eq!(m.prev_transforms, next);
        assert!(!mesh_has_motion(&m));
    }

    #[test]
    fn only_moving_meshes_are_reported_and_committed() {
        let mut still = mesh(vec![Mat4::IDENTITY]);
        let mut moving = mesh(vec![Mat4::IDENTITY]);
        stage_mesh_transforms(&mut moving, vec![Mat4::from_translation(Vec3::Z)]);
        assert!(commit_rendered_transforms([&mut still, &mut moving]));
        assert!(!mesh_has_motion(&still) && !mesh_has_motion(&moving));
        assert!(!commit_rendered_transforms([&mut still, &mut moving]));
    }

    #[test]
    fn transform_change_invalidates_hash_cache_but_motion_settle_does_not() {
        // a moved instance (TLAS refit pending): the cache holds radiance at the object's old place
        assert!(hash_cache_stale(false, true, false, false, false, false));
        // geometry / material / light / volume / raster-consumed edits
        assert!(hash_cache_stale(true, false, false, false, false, false));
        assert!(hash_cache_stale(false, false, true, false, false, false));
        assert!(hash_cache_stale(false, false, false, true, false, false));
        assert!(hash_cache_stale(false, false, false, false, true, false));
        assert!(hash_cache_stale(false, false, false, false, false, true));
        // settle frame (only gInstances' prev rows rewritten) and a still scene keep the warm cache
        assert!(!hash_cache_stale(false, false, false, false, false, false));
    }
}

#[cfg(test)]
mod m1_hotpath_tests {
    use super::*;

    /// A final's batch is sized by the last one's time: a fast GPU reaches the most steps in a few batches, a heavy
    /// scene is cut down at once and never holds the GPU near Windows' 2 s.
    #[test]
    fn a_finals_batches_follow_the_time_they_take() {
        let run = |ms_per_step: f64| {
            let (mut steps, mut worst) = (WF_FIRST_STEPS, 0.0f64);
            for _ in 0..8 {
                let ms = steps as f64 * ms_per_step;
                worst = worst.max(ms);
                steps = wf_next_steps(steps, ms, 14, WF_BATCH_TARGET_MS);
            }
            (steps, worst)
        };
        assert_eq!(run(2.0).0, 14); // light: the most steps
        assert_eq!(run(50.0).0, 5);
        assert_eq!(run(400.0).0, 1); // one step is the least there is
        assert!(run(400.0).1 <= 800.0);
        assert_eq!(wf_next_steps(14, 1900.0, 14, WF_BATCH_TARGET_MS), 1);
        assert_eq!(wf_next_steps(2, 0.0, 14, WF_BATCH_TARGET_MS), 4); // at most twice as many
    }

    /// The empty batches that end a round say nothing about the next one, which starts with every path again.
    #[test]
    fn a_round_starts_at_the_steps_its_heaviest_step_allows() {
        let steps = (0..4).fold(1, |s, _| wf_next_steps(s, 0.1, 8, WF_BATCH_TARGET_MS)); // the round's last, empty batches
        assert_eq!(steps, 8);
        assert_eq!(wf_round_first_steps(steps, 280.0, 8, WF_BATCH_TARGET_MS), 1); // 8 of these would hold the GPU for 2.2 s
        assert_eq!(wf_round_first_steps(steps, 100.0, 8, WF_BATCH_TARGET_MS), 2);
        assert_eq!(wf_round_first_steps(steps, 2.0, 8, WF_BATCH_TARGET_MS), 8); // light: nothing is lost
        assert_eq!(wf_round_first_steps(steps, 0.0, 8, WF_BATCH_TARGET_MS), 8); // none timed
    }

    /// The live viewport's wavefront pool is TDR-safe on small GPUs; the 2026-12-13 crash pool (2.29 M paths on a
    /// 4 GB RTX 3050) is never allowed again, and large GPUs stay at most 1 M a batch.
    #[test]
    fn interactive_path_cap_is_tdr_safe() {
        let gb = 1u64 << 30;
        assert_eq!(interactive_path_cap(4 * gb, false), 131_072);
        assert_eq!(interactive_path_cap(4 * gb, true), 65_536);
        assert_eq!(interactive_path_cap(6 * gb, false), 131_072);
        assert_eq!(interactive_path_cap(0, false), 131_072);
        assert_eq!(interactive_path_cap(8 * gb, true), 262_144);
        assert_eq!(interactive_path_cap(80 * gb, false), 262_144);
        assert!(interactive_path_cap(4 * gb, true) < 2_293_760);
        // every cap is whole path granules (the pool rounding keeps it as is)
        for c in [VP_PATHS_SMALL_GPU, VP_PATHS_SMALL_GPU_OIDN, VP_PATHS_LARGE_GPU] {
            assert_eq!(c % crate::vram_budget::PATH_GRANULE, 0);
        }
    }

    /// The loop form of Sobol dimension 1 the shaders used before (common.slang sobolDim1).
    fn sobol_dim1_loop(mut n: u32) -> u32 {
        let mut r = 0u32;
        let mut v = 0x8000_0000u32;
        while n != 0 {
            if n & 1 != 0 {
                r ^= v;
            }
            v ^= v >> 1;
            n >>= 1;
        }
        r
    }

    /// The branchless form now in common.slang.
    fn sobol_dim1_branchless(n: u32) -> u32 {
        let mut a = n;
        a ^= (a >> 1) & 0x5555_5555;
        a ^= (a >> 2) & 0x3333_3333;
        a ^= (a >> 4) & 0x0F0F_0F0F;
        a ^= (a >> 8) & 0x00FF_00FF;
        a ^= (a >> 16) & 0x0000_FFFF;
        a.reverse_bits()
    }

    #[test]
    fn sobol_dim1_branchless_is_bit_exact() {
        for n in 0..65536u32 {
            assert_eq!(sobol_dim1_branchless(n), sobol_dim1_loop(n), "n = {n}");
        }
        let mut x = 0x9E37_79B9u32;
        for _ in 0..200_000 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            assert_eq!(sobol_dim1_branchless(x), sobol_dim1_loop(x), "n = {x:#x}");
        }
        assert_eq!(sobol_dim1_branchless(u32::MAX), sobol_dim1_loop(u32::MAX));
    }

    #[test]
    fn working_space_matrices_invert_and_keep_white() {
        for i in 0..3 {
            for j in 0..3 {
                let v: f64 = (0..3).map(|k| REC709_TO_ACESCG[i][k] * ACESCG_TO_REC709[k][j]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((v - want).abs() < 1e-5, "[{i}][{j}] = {v}");
            }
            assert!((REC709_TO_ACESCG[i].iter().sum::<f64>() - 1.0).abs() < 1e-5);
            assert!((ACESCG_TO_REC709[i].iter().sum::<f64>() - 1.0).abs() < 1e-5);
        }
        // common.slang luma(): the ACEScg row is luma709 x acescgToRec709
        let l709 = [0.2126, 0.7152, 0.0722];
        let want = [0.2676014, 0.6743990, 0.0579996];
        for j in 0..3 {
            let v: f64 = (0..3).map(|k| l709[k] * ACESCG_TO_REC709[k][j]).sum();
            assert!((v - want[j]).abs() < 1e-6, "luma row {j}: {v}");
        }
    }

    #[test]
    fn working_space_env() {
        // shader struct sizes: DeepPixelList, temporal_denoise TdParams, guide.slang GuideParams
        assert_eq!(DEEP_RECORD_BYTES, 272);
        assert_eq!(std::mem::size_of::<TdParamsGpu>(), 48);
        assert_eq!(std::mem::size_of::<GuideParamsGpu>(), 80);
        assert_eq!(pixel_filter_from_str("Blackman-Harris"), Some(PIXEL_FILTER_BLACKMAN_HARRIS));
        assert_eq!(pixel_filter_from_str(" mitchell "), Some(PIXEL_FILTER_MITCHELL));
        assert_eq!(pixel_filter_from_str("triangle"), Some(PIXEL_FILTER_TENT));
        assert_eq!(pixel_filter_from_str("lanczos"), None);
        assert!(path_guiding_wanted(true, 32, None));
        assert!(!path_guiding_wanted(true, 31, None));
        assert!(!path_guiding_wanted(false, 256, None));
        assert!(!path_guiding_wanted(true, 256, Some("0")));
        assert!(path_guiding_wanted(true, 256, Some("1")));
        // (b) idle refine: the same switches, no sample floor
        assert!(idle_guiding_wanted(true, None));
        assert!(idle_guiding_wanted(true, Some("1")));
        assert!(!idle_guiding_wanted(false, None));
        assert!(!idle_guiding_wanted(true, Some(" 0 ")));
        // bounce-0 light split: low spp the most, 16+ lights keep 3 below 64 spp, final renders >= 64 spp at most 2
        assert_eq!(b0_split_for(0, 1, 256), 0);
        assert_eq!(b0_split_for(20, 0, 8), 4);
        assert_eq!(b0_split_for(20, 1, 8), 3);
        assert_eq!(b0_split_for(20, 0, 32), 3);
        assert_eq!(b0_split_for(20, 0, 63), 3);
        assert_eq!(b0_split_for(20, 0, 64), 2);
        assert_eq!(b0_split_for(20, 1, 256), 2);
        assert_eq!(b0_split_for(5, 0, 256), 2);
        assert_eq!(b0_split_for(2, 0, 256), 1);
        assert_eq!(b0_split_for(2, 0, 32), 2);
        // Wave 15 camera ray-cone pixel scale: 1 spp = whole pixel, 1 / sqrt(spp), floored at 1 / 8 (pbrt-v4)
        assert_eq!(tex_cone_pixel_scale(0), 1.0);
        assert_eq!(tex_cone_pixel_scale(1), 1.0);
        assert_eq!(tex_cone_pixel_scale(16), 0.25);
        assert_eq!(tex_cone_pixel_scale(64), 0.125);
        assert_eq!(tex_cone_pixel_scale(4096), 0.125);
        assert_eq!(guide_sample_capacity(262_144), 1 << 20);
        assert_eq!(guide_sample_capacity(2_097_152), 65_535 * 64);
        assert_eq!(guide_grid_cells(262_144), 128);
        assert_eq!(guide_grid_cells(2_097_152), 256);
        assert_eq!(GUIDE_CELL_BYTES + GUIDE_STATS_BYTES + GUIDE_ACCUM_BYTES, crate::vram_budget::GUIDE_CELL_BYTES);
    }

    /// Rank 10: the hashed octree's depth follows the table (flat hash below the 4 GB tier), the split cap leaves room,
    /// and the split rule splits near-source cells first.
    /// (b) Idle-refine guiding: one table across a still view's idle frames, restarted by a reset or by anything else
    /// that used the table; fits after the first 4 spp, then every 8 spp (a final's interval).
    #[test]
    fn idle_guide_continuation_and_fit_cadence() {
        assert!(idle_guide_continues(true, false, true));
        assert!(!idle_guide_continues(true, true, true));
        assert!(!idle_guide_continues(true, false, false));
        assert!(!idle_guide_continues(false, false, true));
        // the first idle frame (4 spp) fits at once
        assert!(idle_guide_fit_due(0, 4, false));
        assert!(!idle_guide_fit_due(0, 2, false));
        // then 2-spp frames fit every fourth frame
        assert!(!idle_guide_fit_due(0, 2, true));
        assert!(!idle_guide_fit_due(2, 2, true));
        assert!(!idle_guide_fit_due(4, 2, true));
        assert!(idle_guide_fit_due(6, 2, true));
        assert!(idle_guide_fit_due(u32::MAX, 2, true));
    }

    #[test]
    fn guide_octree_sizing_and_split_rule() {
        use crate::vram_budget::{guide_cells_target, GUIDE_MIN_CELLS};
        assert_eq!(guide_max_depth(0), 0);
        assert_eq!(guide_max_depth(GUIDE_MIN_CELLS as u32), 0);
        assert_eq!(guide_max_depth(131_072), 0);
        assert_eq!(guide_max_depth(262_144), 1);
        assert_eq!(guide_max_depth(524_288), 1);
        assert_eq!(guide_max_depth(1_048_576), 2);
        assert_eq!(guide_max_depth(2_097_152), 3);
        assert_eq!(guide_max_depth(u32::MAX), 3);
        // every tier's table: depth within guide.slang's GUIDE_MAX_DEPTH, monotone in VRAM
        let mut last = 0;
        for gb in [2u64, 4, 6, 8, 12, 16, 24, 48, 80] {
            let d = guide_max_depth(guide_cells_target(gb << 30) as u32);
            assert!(d <= 3 && d >= last, "{gb} GB: depth {d}");
            last = d;
        }
        // the cap: 5 / 8 of the table, no overflow on the largest table, room for a split's 8 children below it
        assert_eq!(guide_split_cap(262_144), 163_840);
        assert_eq!(guide_split_cap(1 << 30), (1u32 << 30) / 8 * 5);
        assert!(guide_split_cap(2_097_152) + 8 < 2_097_152);
        // split rule: near-source cells at N0 x 4, far / dome-lit cells at N0 x 16
        assert!(!guide_split_wanted(127.0, 32.0, 1.0, 2.0));
        assert!(guide_split_wanted(128.0, 32.0, 1.0, 2.0));
        assert!(!guide_split_wanted(128.0, 32.0, 0.1, 2.0));
        assert!(guide_split_wanted(512.0, 32.0, 0.1, 2.0));
        assert!(!guide_split_wanted(511.0, 32.0, 1.0, 60_000.0));
        assert!(guide_split_wanted(512.0, 32.0, 1.0, 60_000.0));
        // N0 floors at 1
        assert!(guide_split_wanted(16.0, 0.0, 0.1, 2.0));
        assert!(!working_space_acescg_from(None));
        assert!(!working_space_acescg_from(Some("")));
        assert!(working_space_acescg_from(Some("acescg")));
        assert!(working_space_acescg_from(Some("ACEScg")));
        assert!(working_space_acescg_from(Some(" ap1 ")));
        assert!(!working_space_acescg_from(Some("rec709")));
        assert!(!working_space_acescg_from(Some(" Rec709 ")));
        assert!(!working_space_acescg_from(Some("srgb")));
    }

    #[test]
    fn ranges_of_one_shape_have_one_blas() {
        let k = |place: u64, opaque: bool| (BlasKey { place, stamp: place, opaque, path: 0 }, None);
        let (first, at) = blases_of(&[k(5, true), k(6, true), k(5, true), k(5, false), k(6, true)]);
        assert_eq!((first, at), (vec![0, 1, 3], vec![0, 1, 0, 2, 1]));
    }

    #[test]
    fn a_colour_edit_changes_neither_routes_nor_cut_outs() {
        let was = GpuMaterial::default();
        let mut now = was;
        now.base_color_alpha[0] = 0.1;
        now.rough_metal_ior_spec[0] = 0.9;
        assert_eq!(cutout_key(&was), cutout_key(&now));
        assert_eq!(shade_route_bits_u32(&[was], 0), shade_route_bits_u32(&[now], 0));
        now.base_color_alpha[3] = 0.5;
        assert_ne!(cutout_key(&was), cutout_key(&now), "an opacity edit redraws the shadow maps");
    }

    #[test]
    fn shade_route_bits_follow_the_material() {
        let mut mats = vec![GpuMaterial::default(); 2];
        assert_eq!(shade_route_bits_u32(&mats, 0), 0);
        mats[1].svm_span = [0, 3, 0, 2];
        mats[1].coat_tint_subsurf[3] = 0.5;
        assert_eq!(shade_route_bits_u32(&mats, 1), 15);
        assert_eq!(shade_route_bits_u32(&mats, 9), 0);
        // Wave 23: an extended lobe alone (transmission) routes to the extended queue only
        let mut glass = GpuMaterial::default();
        glass.coat_params[3] = 1.0;
        assert_eq!(shade_route_bits_u32(&[glass], 0), 8);
        let packed = pack_instance_nr2_w(42, 15).to_bits();
        assert_eq!(packed & 0xF, 15);
        assert_eq!(packed >> 4, 42);
    }
}

#[cfg(test)]
mod lazy_pipe_tests {
    use super::*;

    /// LUNA-NEXT rank 9: every kernel has its soft build (a GPU without hardware RT runs the same keys), each a
    /// SPIR-V module of its own that declares no ray-query capability (SpvCapabilityRayQueryKHR = 4472).
    #[test]
    fn every_kernel_has_a_soft_build_without_ray_queries() {
        for &(key, hw, _) in RT_EXTRA_PIPES {
            let soft = soft_spv(key).unwrap_or_else(|| panic!("no soft build of '{key}'"));
            assert_eq!(&soft[0..4], &[0x03, 0x02, 0x23, 0x07], "'{key}': not SPIR-V");
            assert_ne!(soft, hw, "'{key}': the soft build is the hardware one");
            let words: Vec<u32> = soft.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let mut at = 5;
            while at < words.len() {
                let (len, op) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
                if op == 17 {
                    assert_ne!(words[at + 1], 4472, "'{key}': the soft build declares RayQueryKHR");
                }
                at += len.max(1);
            }
        }
        assert_eq!(RT_EXTRA_SOFT.len(), RT_EXTRA_PIPES.len());
    }

    /// Every RT_EXTRA_PIPES key is unique and the lazy lookup finds exactly its own entry (key, SPIR-V, entry point).
    #[test]
    fn rt_extra_pipe_keys_unique_and_found() {
        let mut seen = std::collections::HashSet::new();
        for &(key, spv, entry) in RT_EXTRA_PIPES {
            assert!(seen.insert(key), "duplicate RT_EXTRA_PIPES key '{key}'");
            let found = rt_extra_pipe_entry(key).unwrap_or_else(|| panic!("'{key}' not found by lookup"));
            assert_eq!(found.0, key);
            assert_eq!(found.1, spv, "'{key}' found the wrong SPIR-V");
            assert_eq!(found.2, entry);
            assert_eq!(spv.len() % 4, 0, "'{key}' SPIR-V is not whole words");
        }
        assert!(rt_extra_pipe_entry("no_such_pipe").is_none());
        // what is made ahead: once each, by the one build the device runs
        for (af, ser) in [(true, true), (false, false)] {
            let ahead = kernels_in_order(af, ser);
            assert_eq!(ahead.iter().collect::<std::collections::HashSet<_>>().len(), ahead.len(), "one twice: {ahead:?}");
            for k in &ahead {
                let known = k.strip_suffix(SER_KEY).map_or(rt_extra_pipe_entry(k).is_some(), |of| ser && crate::ser::has_ser(of));
                assert!(known, "no kernel '{k}'");
            }
            let shade = ahead.iter().filter(|k| k.starts_with("wf_shade_svm_sss8") && !k.contains("aov")).count();
            assert_eq!(shade, 1, "SER or compute, never both: {ahead:?}");
        }
        for &(key, _, _) in RT_EXTRA_PIPES {
            for s in crate::trace_kernels::supersets(key) {
                assert!(rt_extra_pipe_entry(s).is_some(), "'{key}' is stood in for by no kernel '{s}'");
            }
        }
        // every `_af` variant has its plain kernel (the wavefront falls back to it without atomic float add)
        for &(key, _, _) in RT_EXTRA_PIPES {
            if let Some(base) = key.strip_suffix("_af") {
                assert!(rt_extra_pipe_entry(base).is_some(), "'{key}' has no plain '{base}'");
            }
        }
    }
}

#[cfg(test)]
mod guide_norm_tests {
    use super::*;

    fn light(ty: u32, rgb: [f32; 3], intensity: f32) -> GpuLight {
        let mut l = GpuLight::default();
        l.pos_type[3] = f32::from_bits(ty);
        l.color_area = [rgb[0], rgb[1], rgb[2], 0.0];
        l.dir_intensity[3] = intensity;
        l
    }

    /// maxVolumeBounces packs as value + 1 in one byte; negative = the shader's default.
    #[test]
    fn volume_bounces_pack() {
        assert_eq!(pack_volume_bounces(-1), 0);
        assert_eq!(pack_volume_bounces(0), 1);
        assert_eq!(pack_volume_bounces(4), 5);
        assert_eq!(pack_volume_bounces(10_000), 255);
    }

    /// No light at all keeps guide.slang's default (0 -> 1); the clamp bounds hold for absurd scenes.
    #[test]
    fn empty_and_clamped() {
        assert_eq!(guide_luma_norm(&[], [1.0; 3], 0.0, 10.0), 0.0);
        let sun = light(LIGHT_DISTANT, [1.0; 3], 1e9);
        assert!((guide_luma_norm(&[sun], [0.0; 3], 0.0, 10.0) - 1e-4).abs() < 1e-9);
        let dim = light(LIGHT_DISTANT, [1.0; 3], 1e-9);
        assert!((guide_luma_norm(&[dim], [0.0; 3], 0.0, 10.0) - 1e3).abs() < 1e-2);
    }

    /// A sunlit scene normalises to 1 / sun irradiance; a dim interior gets a much larger norm, so its samples stay
    /// above the fixed point's resolution.
    #[test]
    fn sun_vs_dim_interior() {
        let sun = light(LIGHT_DISTANT, [1.0; 3], 5.0);
        let n_sun = guide_luma_norm(&[sun], [0.0; 3], 0.0, 20.0);
        assert!((n_sun - 0.2).abs() < 1e-5, "{n_sun}");
        let mut rect = light(LIGHT_RECT, [1.0; 3], 1.0);
        rect.tangent_width[3] = 0.5;
        rect.bitangent_height[3] = 0.5;
        let n_dim = guide_luma_norm(&[rect], [0.0; 3], 0.0, 8.0);
        // irradiance = 1 * 0.25 / 4^2
        assert!((n_dim - 64.0).abs() < 1e-2, "{n_dim}");
        assert!(n_dim > n_sun * 100.0);
    }

    /// The dome counts as pi x its radiance; emissive triangles add up to one source.
    #[test]
    fn dome_and_emissive_triangles() {
        let n = guide_luma_norm(&[], [1.0; 3], 2.0, 10.0);
        assert!((n - 1.0 / (2.0 * std::f32::consts::PI)).abs() < 1e-5);
        let mut tris = Vec::new();
        for _ in 0..100 {
            let mut t = light(LIGHT_TRIANGLE, [1.0; 3], 10.0);
            t.color_area[3] = 0.01;
            tris.push(t);
        }
        // one source: 100 x 10 x 0.01 / 5^2 = 0.4
        let n = guide_luma_norm(&tris, [0.0; 3], 0.0, 10.0);
        assert!((n - 2.5).abs() < 1e-3, "{n}");
    }
}

#[cfg(test)]
mod adaptive_push_tests {
    use super::*;

    /// Wave 8 (ATELIER #1): the resolve's p1 adaptive bits never touch bits 0..1 (checkpoint / reset), a threshold of
    /// 0 sets "no early out" (bit 2), and the threshold / min samples round-trip through their fields.
    #[test]
    fn adaptive_push_bits_layout() {
        let off = wf_adaptive_push_bits(0.0, 0);
        assert_eq!(off & 3, 0);
        assert_eq!(off & 4, 4, "threshold 0 must disable the early out");
        assert_eq!(wf_adaptive_push_bits(-1.0, 0) & 4, 4);
        assert_eq!(wf_adaptive_push_bits(f32::NAN, 0) & 4, 4);

        let on = wf_adaptive_push_bits(0.01, 0);
        assert_eq!(on & 7, 0);
        let t = half::f16::from_bits((on >> 16) as u16).to_f32();
        assert!((t - 0.01).abs() < 1e-4, "{t}");
        assert_eq!((on >> 3) & 0x1FFF, 0);

        let m = wf_adaptive_push_bits(0.05, 128);
        assert_eq!((m >> 3) & 0x1FFF, 128);
        assert_eq!(wf_adaptive_push_bits(0.05, 1_000_000) >> 3 & 0x1FFF, 0x1FFF);
    }
}

#[cfg(test)]
mod ggx_albedo_tests {
    use super::*;

    #[test]
    fn long_rounds_only_for_fixed_spp_unguided() {
        assert_eq!(wf_round_spp(256, 0.0, false), 16);
        assert_eq!(wf_round_spp(64, 0.0, false), 16);
        assert_eq!(wf_round_spp(63, 0.0, false), 8);
        assert_eq!(wf_round_spp(256, 0.01, false), 8);
        assert_eq!(wf_round_spp(256, 0.0, true), 8);
        assert_eq!(wf_state_split(1000), (48_128, 48_000));
        assert_eq!(wf_state_split(4096).0 % 256, 0);
    }

    #[test]
    fn table_parses_from_bsdf_slang() {
        let t = ggx_albedo_table();
        assert_eq!(t.len(), 512);
        // row 0 (roughness 0) at NoV = 0 and the last entry, as written in bsdf.slang
        assert_eq!(t[0], [0.00050, 0.99950]);
        assert!((t[511][0] - 0.30683).abs() < 1e-6 && (t[511][1] - 3e-05).abs() < 1e-9);
        assert!(t.iter().all(|e| e[0].is_finite() && e[1].is_finite() && e[0] >= 0.0 && e[1] >= 0.0));
    }
}

#[cfg(test)]
mod nanovdb_sanitize_tests {
    use super::*;

    fn vol(dims_offset: [u32; 4]) -> GpuVolume {
        GpuVolume { dims_offset, ..GpuVolume::default() }
    }

    /// Phase 1A: the NanoVDB tag, the density grid's checks, and the optional flame grid (kept only when aligned and
    /// inside the stream; otherwise the volume stays with its density grid driving emission).
    #[test]
    fn tags_density_and_flame_grids() {
        let len = 4096usize;
        let out = sanitize_nanovdb_volumes(
            &[
                vol([7, 9, 9, 0]),        // no flame flag: offsets 1..2 cleared
                vol([7, 1024, 1, 64]),    // flame grid at 1024
                vol([7, 1000, 1, 128]),   // unaligned flame: dropped, volume kept
                vol([7, 0, 0, 33]),       // unaligned density: volume dropped
                vol([7, 0, 0, 4064]),     // no room for a grid header: dropped
            ],
            len,
        );
        assert_eq!(out.len(), 3);
        assert_eq!(out[0].dims_offset, [0, 0, 0, 0]);
        assert_eq!(out[1].dims_offset, [0, 1024, 1, 64]);
        assert_eq!(out[2].dims_offset, [0, 0, 0, 128]);
    }
}

#[cfg(test)]
mod camera_clip_tests {
    use super::*;

    #[test]
    fn clip_range_round_trips_perspective_and_ortho() {
        let p = Mat4::perspective_rh_gl(0.8, 1.5, 0.05, 500.0);
        let (n, f) = camera_clip_range(&p, false);
        assert!((n - 0.05).abs() < 1e-5 && (f - 500.0).abs() < 0.5, "{n} {f}");
        let o = Mat4::orthographic_rh_gl(-2.0, 2.0, -1.0, 1.0, 0.1, 100.0);
        let (n, f) = camera_clip_range(&o, true);
        assert!((n - 0.1).abs() < 1e-4 && (f - 100.0).abs() < 1e-3, "{n} {f}");
        // an infinite far plane: no far clip
        let inf = Mat4::perspective_infinite_rh(0.8, 1.5, 0.1);
        let (_, f) = camera_clip_range(&inf, false);
        assert!(f >= 1e19, "{f}");
        // identity (no projection given): no clip at all
        assert_eq!(camera_clip_range(&Mat4::IDENTITY, false), (0.0, 1e20));
    }
}

#[cfg(test)]
mod caustic_capacity_tests {
    use super::*;

    #[test]
    fn photon_map_grows_with_the_card() {
        const MIB: u64 = 1 << 20;
        let range = u32::MAX as u64; // NVIDIA / AMD maxStorageBufferRange
        assert_eq!(caustic_photon_capacity(4095 * MIB, range), 512 * 1024);
        assert_eq!(caustic_photon_capacity(80 * 1024 * MIB, range), 16 << 20);
        assert_eq!(caustic_photon_capacity(400 * 1024 * MIB, range), 64 << 20);
        // one storage buffer of photons bounds it (2^27 B range: 4M photons), the 4 GB size floors it
        assert_eq!(caustic_photon_capacity(400 * 1024 * MIB, 1 << 27), 4 << 20);
        assert_eq!(caustic_photon_capacity(512 * MIB, range), CAUSTIC_PHOTON_CAPACITY);
        assert!(caustic_photon_capacity(80 * 1024 * MIB, range).is_power_of_two());
        assert_eq!(caustic_photons_per_pass(512 * 1024), 256 * 1024);
    }
}

#[cfg(test)]
mod motion_slice_tests {
    use super::*;

    #[test]
    fn every_sample_is_in_one_slice() {
        for (total, n) in [(1u32, 1u32), (7, 3), (64, 64), (5, 8), (1000, 7)] {
            let sum: u32 = (0..n).map(|k| slice_spp(total, n, k)).sum();
            assert_eq!(sum, total, "{total} over {n}");
            let most = (0..n).map(|k| slice_spp(total, n, k)).max().unwrap();
            let least = (0..n).map(|k| slice_spp(total, n, k)).min().unwrap();
            assert!(most - least <= 1);
        }
    }

    #[test]
    fn slices_write_the_instances_in_place() {
        // § 4 item 2: one gInstances for all slices of a render (no reallocation, no descriptor rebuild)
        assert!(instance_buf_reusable(Some(640), 640));
        assert!(instance_buf_reusable(Some(1024), 640));
        assert!(!instance_buf_reusable(Some(512), 640));
        assert!(!instance_buf_reusable(None, 640));
        assert!(!instance_buf_reusable(Some(640), 0));
    }

    // LUNA-NEXT rank 6
    #[test]
    fn a_slice_chooses_as_its_whole_render() {
        // 256 spp in 64 slices: each slice decides as 256 (guiding on, the 256-spp light split)
        assert_eq!(render_decide_spp(4, Some(256), false), 256);
        assert!(path_guiding_wanted(true, render_decide_spp(4, Some(256), false), None));
        assert!(!path_guiding_wanted(true, 4, None), "what the slice alone would have chosen");
        assert_eq!(b0_split_for(20, 1, render_decide_spp(4, Some(256), false)), b0_split_for(20, 1, 256));
        // the texture prepass and unsliced renders keep their own
        assert_eq!(render_decide_spp(1, Some(256), true), 1);
        assert_eq!(render_decide_spp(64, None, false), 64);
        assert_eq!(render_decide_spp(8, Some(4), false), 8);
        // the host's slice loop (core hydra.cpp, rt_set_render_samples): 64 slices of a 256-spp final, 4 spp each
        let (in_engine, host): (Option<u32>, Option<u32>) = (None, Some(256));
        assert!(path_guiding_wanted(true, render_decide_spp(4, in_engine.or(host), false), None));
        assert_eq!(render_decide_spp(4, None.or(None), false), 4, "no slice loop: the render's own");
    }

    #[test]
    fn slices_share_one_guide_table_and_fit_on_schedule() {
        assert!(!slice_guide_continues(true, true, true), "the first slice starts the table");
        assert!(slice_guide_continues(true, false, true));
        assert!(!slice_guide_continues(true, false, false), "a table something else used or freed");
        assert!(!slice_guide_continues(false, false, true));
        // 4-spp slices fit every other slice (8 spp, a final's interval); 8-spp and larger slices every slice
        let mut since = 0;
        let mut fits = 0;
        for _ in 0..64 {
            if slice_guide_fit_due(since, 4) {
                fits += 1;
                since = 0;
            } else {
                since += 4;
            }
        }
        assert_eq!(fits, 32);
        assert!(slice_guide_fit_due(0, 8) && slice_guide_fit_due(0, 100));
        assert!(!slice_guide_fit_due(0, 1) && slice_guide_fit_due(7, 1));
    }

    #[test]
    fn slice_times_stratify_and_later_renders_fill_the_shutter() {
        // the first render: slice centres, as before
        for n in [1u32, 2, 7, 64] {
            for k in 0..n {
                assert!((slice_time(k, n, 0) - (k as f32 + 0.5) / n as f32).abs() < 1e-6);
            }
        }
        // every time stays in its stratum, in [0, 1)
        for round in 0..50 {
            for k in 0..8 {
                let t = slice_time(k, 8, round);
                assert!(t >= k as f32 / 8.0 && t < (k + 1) as f32 / 8.0, "{k} {round}: {t}");
            }
        }
        // 32 accumulated 4-slice renders: 128 distinct times, no gap wider than a few strata of 1/128
        let mut ts: Vec<f32> = (0..32).flat_map(|r| (0..4).map(move |k| slice_time(k, 4, r))).collect();
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ts.dedup_by(|a, b| (*a - *b).abs() < 1e-7);
        assert_eq!(ts.len(), 128);
        let widest = ts.windows(2).map(|w| w[1] - w[0]).fold(ts[0], f32::max).max(1.0 - ts[ts.len() - 1]);
        assert!(widest < 4.0 / 128.0, "widest gap {widest}");
        assert!(MOTION_SLICES_MAX >= 1024);
    }
}

#[cfg(test)]
mod viewport_taa_tests {
    use super::viewport_taa_flags;

    #[test]
    fn each_frame_reads_what_the_last_one_wrote() {
        // frame k reads B when bit 1 is set and writes the other image
        let writes_b = |f: u32| viewport_taa_flags(f) & 2 == 0;
        let reads_b = |f: u32| viewport_taa_flags(f) & 2 != 0;
        for f in 0..8u32 {
            assert_eq!(reads_b(f + 1), writes_b(f), "frame {}", f + 1);
            assert_eq!(viewport_taa_flags(f) & 1, 1);
        }
    }

    #[test]
    fn no_history_right_after_a_reset() {
        assert_eq!(viewport_taa_flags(0) & 4, 0);
        assert_eq!(viewport_taa_flags(1) & 4, 4);
    }
}

#[cfg(test)]
mod ser_bit_tests {
    use super::wf_ser_bits;

    /// wavefront.slang WF_P2_SER_SIMPLE / EXT / SVM / HAIR, in the WfPipes::ser order
    #[test]
    fn the_ser_queue_bits_match_the_shader() {
        assert_eq!(wf_ser_bits([false; 4]), 0);
        assert_eq!(wf_ser_bits([true, false, false, false]), 262_144);
        assert_eq!(wf_ser_bits([false, true, false, false]), 524_288);
        assert_eq!(wf_ser_bits([false, false, true, false]), 1_048_576);
        assert_eq!(wf_ser_bits([false, false, false, true]), 2_097_152);
        // clear of every older p2 bit (the highest is WF_P2_ONE_SUM, 1 << 17)
        assert_eq!(wf_ser_bits([true; 4]) & ((1u32 << 18) - 1), 0);
    }
}

#[cfg(test)]
mod sparse_cell_tests {
    use super::*;
    use crate::sparse_tex::TextureId;

    /// The words common.slang's sampleSparseTex reads for a tiled texture: the slot word's flag and offset, the
    /// header after the slots, the cells after it; and the feedback word of a cell at the same offset.
    #[test]
    fn tiled_textures_cells_sit_where_the_shader_reads_them() {
        let a = TextureId { slot: 0, generation: 0 };
        let b = TextureId { slot: 1, generation: 0 };
        let layout = sparse_cell_layout(&[(3, a, (4, 2)), (7, b, (32, 32))]);
        assert_eq!(layout, vec![(3, a, (4, 2), 0), (7, b, (32, 32), 9)]);
        let n = 10u32;
        let words = n + 9 + 1 + 32 * 32;
        let mut table = vec![0u32; words as usize + 1];
        table[0] = n;
        let res_a: Vec<u32> = (0..8).collect();
        let res_b: Vec<u32> = (0..1024).map(|i| i % 6).collect();
        write_cell_residency(&mut table, n, 3, (4, 2), 0, &res_a);
        write_cell_residency(&mut table, n, 7, (32, 32), 9, &res_b);
        // the shader's reads (slots = table[0])
        let slots = table[0];
        let word = table[1 + 7];
        assert_ne!(word & TEX_RESIDENCY_TILED, 0);
        let at = word & 0x7FFF_FFFF;
        let head = table[(1 + slots + at) as usize];
        assert_eq!((head >> 16, head & 0xFFFF), (32, 32));
        let cell = 5 * 32 + 17;
        assert_eq!(table[(2 + slots + at + cell) as usize], res_b[cell as usize]);
        // texture a's last cell stays before b's header
        assert_eq!(table[(2 + slots + 7) as usize], 7);
        assert_eq!(table[(1 + slots + 9) as usize], (32 << 16) | 32);
        // the feedback word of a cell is the same offset in gTexFeedback (no leading count word)
        assert_eq!((slots + at + 1 + cell) as usize + 1, (2 + slots + at + cell) as usize);
        assert!(((slots + at + 1 + cell) as usize) < words as usize);
    }
}

#[cfg(test)]
mod hash_cache_tests {
    use super::{hash_resolve_groups, HASH_RESOLVE_GROUP};
    use crate::types::{HashCacheCell, HASH_TABLE_SIZE};

    #[test]
    fn resolve_covers_every_cell() {
        assert!(hash_resolve_groups() as usize * HASH_RESOLVE_GROUP as usize >= HASH_TABLE_SIZE);
        assert!((hash_resolve_groups() as usize - 1) * (HASH_RESOLVE_GROUP as usize) < HASH_TABLE_SIZE);
    }

    #[test]
    fn cell_matches_the_shader() {
        // common.slang HashCacheCell: eight u32
        assert_eq!(std::mem::size_of::<HashCacheCell>(), 32);
    }

    #[test]
    fn frame_sums_never_overflow() {
        // indirect_gi.slang: HASH_FRAME_SAMPLES * HASH_SAMPLE_CEIL * HASH_RAD_SCALE < 2^32
        assert!(256.0f64 * 16000.0 * 1024.0 < 4294967296.0);
    }
}

/// The live viewport's held denoised picture never feeds the progressive accumulation: a refine after a held frame
/// equals a refine with no hold in between (the trace's continue mode rebuilds its sums from out_color, which the
/// hold overwrites for display; keep_accumulation / restore_accumulation). Skipped without a ray-tracing GPU.
#[cfg(test)]
mod held_picture_tests {
    use super::*;
    use crate::types::{GpuLight, GpuMaterial, GpuVertex, LIGHT_RECT, VERTEX_COLOR_NONE};

    const W: u32 = 32;
    const H: u32 = 24;

    fn quad(p: [Vec3; 4]) -> MeshCpu {
        let n = (p[1] - p[0]).cross(p[2] - p[0]).normalize();
        let t = (p[1] - p[0]).normalize();
        let v = |q: Vec3, u: f32, w: f32| {
            GpuVertex::new(q.to_array(), n.to_array(), [t.x, t.y, t.z, 1.0], [u, w], VERTEX_COLOR_NONE)
        };
        MeshCpu {
            vertices: vec![v(p[0], 0.0, 0.0), v(p[1], 1.0, 0.0), v(p[2], 1.0, 1.0), v(p[3], 0.0, 1.0)].into(),
            indices: vec![0, 1, 2, 0, 2, 3].into(),
            card: 0,
            material_id: 1,
            object_id: 1,
            display_color: [1.0; 3],
            opaque: true,
            ray_mask: 0x03,
            transforms: vec![Mat4::IDENTITY],
            prev_transforms: vec![Mat4::IDENTITY],
            mask_shade: Vec::new(),
        }
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Between {
        Nothing,
        /// the viewport's held picture (flat grey, unlike the accumulation, as a denoised picture is) shown
        Held,
        /// a denoised read-back (zero-copy OIDN and the cinema post write out_color in place; without OIDN the
        /// host path leaves it alone and this is Nothing)
        DenoisedRead,
    }

    /// Two refine frames (4 spp from a reset, then 2 more continuing), with `between` done between them. None: no RT
    /// device.
    fn refine(between: Between) -> Option<Vec<f32>> {
        let mut r = match RtRenderer::new(false) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("no Vulkan device ({e}): the held-picture test is skipped");
                return None;
            }
        };
        if let Err(e) = r.require_rt() {
            eprintln!("no ray tracing ({e}): the held-picture test is skipped");
            return None;
        }
        r.set_materials(vec![
            GpuMaterial::default(),
            GpuMaterial {
                base_color_alpha: [0.7, 0.6, 0.5, 1.0],
                rough_metal_ior_spec: [0.6, 0.0, 1.5, 0.5],
                ..Default::default()
            },
        ]);
        r.set_mesh(
            1,
            quad([
                Vec3::new(-1.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, 1.0),
                Vec3::new(1.0, 0.0, -1.0),
                Vec3::new(-1.0, 0.0, -1.0),
            ]),
        );
        r.set_lights(vec![GpuLight {
            pos_type: [0.0, 1.5, 0.0, f32::from_bits(LIGHT_RECT)],
            dir_intensity: [0.0, -1.0, 0.0, 10.0],
            color_area: [1.0, 1.0, 1.0, 0.25],
            tangent_width: [1.0, 0.0, 0.0, 0.5],
            bitangent_height: [0.0, 0.0, 1.0, 0.5],
            extra: [0.0, 0.0, 1.0, 0.0],
            ..GpuLight::default()
        }]);
        let view = Mat4::look_at_rh(Vec3::new(0.0, 1.2, 2.2), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh_gl(50.0f32.to_radians(), W as f32 / H as f32, 0.05, 50.0);
        r.render_pathtrace_impl(W, H, view, proj, 4, 4, false, true, false).unwrap();
        if between == Between::DenoisedRead {
            r.readback_color_and_depth_unlined(true).unwrap();
        }
        if between == Between::Held {
            let px = (W * H) as usize;
            let bytes = (px * 16) as u64;
            let buf = GpuBuffer::new(
                &r.ctx,
                bytes,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                false,
            )
            .unwrap();
            buf.write_mapped(bytemuck::cast_slice(&vec![0.5f32; px * 4]));
            r.idle_dn_buf = Some(buf);
            r.show_held_picture(W, H).unwrap();
            let (shown, _) = r.readback_color_and_depth_unlined(false).unwrap();
            assert!(shown.iter().all(|&c| c == 0.5), "the held picture is what the viewport shows");
        }
        r.render_pathtrace_impl(W, H, view, proj, 2, 4, false, false, false).unwrap();
        let (color, _) = r.readback_color_and_depth_unlined(false).unwrap();
        if let Some(b) = r.idle_dn_buf.take() {
            b.destroy(&r.ctx);
        }
        Some(color)
    }

    #[test]
    fn a_refine_after_a_held_picture_equals_one_without() {
        let Some(plain) = refine(Between::Nothing) else {
            return;
        };
        assert!(plain.iter().any(|&c| c > 0.01), "the scene is lit");
        for (between, what) in [(Between::Held, "the held picture"), (Between::DenoisedRead, "the denoised read")] {
            let other = refine(between).unwrap();
            let worst = plain.iter().zip(&other).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(worst <= 1e-4, "{what} leaked into the accumulation: off by up to {worst}");
        }
    }
}

/// The shared picture goes from Luna to the window and back with one wait for every signal, and no thread waiting.
/// The window's queue is played by the test, on Luna's own device. Skipped where pictures can't be shared.
#[cfg(test)]
mod shared_picture_tests {
    use super::*;
    use crate::types::GpuMaterial;

    fn draw(r: &mut RtRenderer, x: f32, size: u32) {
        let view = Mat4::look_at_rh(Vec3::new(x, 0.0, 3.0), Vec3::ZERO, Vec3::Y);
        let proj = Mat4::perspective_rh_gl(45.0f32.to_radians(), 1.0, 0.05, 50.0);
        r.render_interactive_ex(size, size, view, proj, false, false, false, true).unwrap();
        assert!(r.sem_ready_out, "the frame signalled that it is there");
    }

    /// The window's copy: waits for the picture, signals that it has it.
    fn copy(r: &RtRenderer) {
        let (ready, taken) = ([r.sem_ready.unwrap().0], [r.sem_taken.unwrap().0]);
        let stage = [vk::PipelineStageFlags::TRANSFER];
        let one = vk::SubmitInfo::default().wait_semaphores(&ready).wait_dst_stage_mask(&stage).signal_semaphores(&taken);
        unsafe { r.ctx.device.queue_submit(r.ctx.queue, &[one], vk::Fence::null()) }.unwrap();
    }

    #[test]
    fn the_two_queues_take_turns() {
        let mut r = match RtRenderer::new(true) {
            Ok(r) if r.sem_taken.is_some() => r,
            Ok(_) => return eprintln!("no shared pictures on this card: skipped"),
            Err(e) => return eprintln!("no Vulkan device ({e}): skipped"),
        };
        r.set_materials(vec![GpuMaterial::default(); 2]);
        r.set_mesh(1, crate::outline::tests::square(7, 0.5, &[Vec3::ZERO]));
        r.set_view_mode(ViewMode::Solid);
        assert!(!r.take_shared_picture(), "nothing drawn yet");
        assert!(!r.shared_picture_copied());
        for k in 0..6 {
            // (another size half way: the images are made anew after the window's last copy)
            draw(&mut r, k as f32 * 0.1, if k < 3 { 64 } else { 48 });
            assert!(!r.ctx.waits_for_the_view(), "picture {k} waited for the copy before it");
            assert!(r.take_shared_picture());
            assert!(!r.take_shared_picture(), "a picture is taken once");
            copy(&r);
            assert!(r.shared_picture_copied());
            assert!(!r.shared_picture_copied(), "a copy is said once");
            assert!(r.ctx.waits_for_the_view());
        }
        // two pictures nobody takes: Luna waits for its own signal before the next
        draw(&mut r, 0.0, 48);
        draw(&mut r, 0.1, 48);
        r.drop_shared_picture().unwrap();
        assert!(!r.take_shared_picture(), "a dropped picture is nobody's");
        r.ctx.wait_idle().unwrap();
        assert!(!r.ctx.is_lost());
    }
}
