pub mod accel;
pub mod cinema_post;
pub mod clay_answers;
pub mod clay_card;
pub mod clay_mesh;
pub mod clay_tree;
pub mod curves;
pub mod cwbvh;
pub mod deform_gpu;
pub mod dlss_rr;
pub mod first_light;
pub mod frame_images;
pub mod glow;
pub mod grab;
pub mod groom_frames;
pub mod held;
pub mod kernel_bank;
pub mod kernel_helper;
pub mod put_by;
pub mod two_sizes;
pub mod let_go;
pub mod level_store;
pub mod light_tables;
pub mod light_tree;
pub mod line_gpu;
pub mod line_style;
pub mod live_times;
pub mod mem;
pub mod moved;
pub mod mtlx;
pub mod oidn;
pub mod omm;
pub mod outline;
pub mod pipeline_cache;
pub mod raster;
pub mod raster_pipes;
pub mod raster_shadow;
pub mod raster_sky;
pub mod ray_batch;
pub mod renderer;
pub mod scene_geometry;
pub mod ser;
pub mod shadow_watch;
pub mod shutter;
pub mod slide;
pub mod sms;
pub mod sparse_tex;
pub mod spectral;
pub mod strand_ride;
pub mod strand_rows;
pub mod subdiv_gpu;
pub mod svm_uses;
pub mod tex_cache;
pub mod textures;
pub mod trace_kernels;
pub mod types;
pub mod udim;
pub mod vk_count;
pub mod vk_ctx;
pub mod vram_budget;
pub mod xpu;
pub mod xpu_render;

use glam::Mat4;
use std::ffi::CStr;
use std::os::raw::c_char;

use crate::raster::ViewMode;
use crate::renderer::{dome_alias, MeshCpu, RtRenderer};
use crate::types::{GpuLight, GpuMaterial, GpuPortal, GpuVertex, GpuVolume, SvmNode};
use crate::vk_ctx::VkContext;

// --- C FFI for thin C++ Hydra Delegate (`hdRostrumRT.dll`) ---
//
// Every `extern "C"` entry point runs its body through `ffi_guard`: a Rust panic must never unwind into the C++
// host (undefined behaviour; in practice the whole 3D app aborts). A caught panic is logged to stderr with the entry
// point's name and the call returns that entry point's own "failed / nothing" value (0, TEX_NONE, -1 for the
// *_from_str parsers, null for a pointer), the same value its callers already handle for an ordinary failure.
// Null pointers are still checked first in each body; the guard is the net for everything else (an out-of-range
// slice index, an `unwrap` / `expect` deep in the renderer, an arithmetic overflow in a debug build).

/// The text of a caught panic's payload (`panic!("...")` gives `&str` or `String`).
fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.as_str()
    } else {
        "(non-text panic payload)"
    }
}

/// Runs `f`, catching any panic: logs `[rostrum-rt] PANIC in <name>: <message>` to stderr and returns `fallback`.
fn ffi_guard<T>(name: &str, fallback: T, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            eprintln!(
                "[rostrum-rt] PANIC in {name}: {} (caught at the FFI boundary; the call returns its failure value)",
                panic_message(payload.as_ref())
            );
            fallback
        }
    }
}

/// `trace` 0: an engine that only draws (Luna Raster), on a device without ray tracing, which holds 145 MB by itself: the
/// 3D window's until Rendered is asked for. On a GPU that has none it is the same either way.
#[no_mangle]
pub extern "C" fn rt_engine_create(export_win32: i32, trace: i32) -> *mut RtRenderer {
    ffi_guard("rt_engine_create", std::ptr::null_mut(), || {
        match RtRenderer::new(export_win32 != 0, trace != 0) {
            Ok(mut r) => {
                eprintln!("[rostrum-rt] Vulkan device: {} (ray tracing {})", r.ctx.device_name, r.ctx.supports_rt);
                // M5-A: ROSTRUM_RT_DEVICES = all | 0,1 | 0,cpu | primary (default) -> XPU peers / CPU fallback
                if trace != 0 {
                    xpu_render::attach_devices(&mut r);
                }
                Box::into_raw(Box::new(r))
            }
            Err(e) => {
                eprintln!("[rostrum-rt] rt_engine_create failed: {e}");
                std::ptr::null_mut()
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_engine_destroy(ptr: *mut RtRenderer) {
    ffi_guard("rt_engine_destroy", (), || {
        if !ptr.is_null() {
            drop(Box::from_raw(ptr));
        }
    })
}

// One engine made ahead of time and kept for the next render pass (core luna_warm.cpp makes it on a worker so the
// window's drawing thread never waits for the Vulkan device and pipelines; renderPass.cpp _EnsureEngine takes it): the
// window's first, and the one that traces when Rendered is first asked for. A pointer as usize: the engine is only ever
// touched by its one owner at a time (the parker, then the taker).
static PARKED: std::sync::Mutex<usize> = std::sync::Mutex::new(0);

/// Keeps `ptr` (from rt_engine_create, never rendered) for the next rt_engine_take; one already kept is destroyed. Null
/// does nothing.
#[no_mangle]
pub unsafe extern "C" fn rt_engine_park(ptr: *mut RtRenderer) {
    ffi_guard("rt_engine_park", (), || {
        if ptr.is_null() {
            return;
        }
        // the window's first view draws Solid (Luna Raster): its raster state made here, on the parker's worker
        (*ptr).prepare_raster();
        let old = std::mem::replace(&mut *PARKED.lock().unwrap_or_else(|e| e.into_inner()), ptr as usize) as *mut RtRenderer;
        if !old.is_null() {
            drop(Box::from_raw(old));
        }
    })
}

/// The parked engine (now the caller's: rt_engine_destroy when done), or null when none is kept that traces where `trace`
/// says so and doesn't where it doesn't.
#[no_mangle]
pub extern "C" fn rt_engine_take(trace: i32) -> *mut RtRenderer {
    ffi_guard("rt_engine_take", std::ptr::null_mut(), || {
        let mut slot = PARKED.lock().unwrap_or_else(|e| e.into_inner());
        let parked = *slot as *const RtRenderer;
        if parked.is_null() || unsafe { (*parked).ctx.gpu_traces && (*parked).ctx.supports_rt != (trace != 0) } {
            return std::ptr::null_mut();
        }
        let ptr = std::mem::replace(&mut *slot, 0) as *mut RtRenderer;
        drop(slot);
        // its device was lost while it was parked: the caller makes a new one
        if !ptr.is_null() && unsafe { (*ptr).ctx.is_lost() } {
            drop(unsafe { Box::from_raw(ptr) });
            return std::ptr::null_mut();
        }
        ptr
    })
}

/// Bytes of VRAM this renderer may still allocate now (`VK_EXT_memory_budget` budget - usage; with multi-GPU peers,
/// the smallest of them; 0 = null / unknown). Per-mesh sizes that scale with the card (adaptive dicing's triangle
/// budget) are taken from it.
#[no_mangle]
pub unsafe extern "C" fn rt_vram_free_headroom(ptr: *const RtRenderer) -> u64 {
    ffi_guard("rt_vram_free_headroom", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let r = &*ptr;
        r.xpu_peers
            .iter()
            .map(|p| p.ctx.vram_free_headroom())
            .fold(r.ctx.vram_free_headroom(), u64::min)
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_engine_device_uuids(
    ptr: *const RtRenderer,
    out_dev_uuid: *mut u8,
    out_drv_uuid: *mut u8,
) -> i32 {
    ffi_guard("rt_engine_device_uuids", 0, || {
        if ptr.is_null() || out_dev_uuid.is_null() || out_drv_uuid.is_null() {
            return 0;
        }
        let r = &*ptr;
        std::ptr::copy_nonoverlapping(r.ctx.device_uuid.as_ptr(), out_dev_uuid, 16);
        std::ptr::copy_nonoverlapping(r.ctx.driver_uuid.as_ptr(), out_drv_uuid, 16);
        if r.ctx.supports_win32_interop {
            1
        } else {
            0
        }
    })
}

/// The most of the card this process may hold, in bytes, beside what other programs hold there now (0: not known). The host
/// reads it from Windows' counters: the driver's own budget does not count other programs.
#[no_mangle]
pub extern "C" fn rt_set_card_room(bytes: u64) {
    ffi_guard("rt_set_card_room", (), || crate::vk_ctx::set_card_room(bytes))
}

/// 1 while a Luna GPU device of this process that stopped answering is still held (`vk_ctx::any_device_lost`: a GPU wait passed
/// `GPU_WAIT_TIMEOUT_SECS`, or the driver said VK_ERROR_DEVICE_LOST). Every later call on that device fails at once; 0
/// again once its engine was destroyed.
#[no_mangle]
pub extern "C" fn rt_device_lost() -> i32 {
    ffi_guard("rt_device_lost", 0, || if crate::vk_ctx::any_device_lost() { 1 } else { 0 })
}

/// M5-A XPU: runs `f` on every peer device, then on the primary, and returns the primary's result. Every call that
/// changes what the path tracer renders goes through here so all devices hold the same scene (texture / light
/// texture indices stay equal: every device receives the same calls in the same order). With peers, the host work of
/// one upload is shared: a texture's mip chain is filtered / encoded / read from disk once (tex_cache.rs
/// FanoutScope) and every device uploads that one chain.
unsafe fn each_device<T>(ptr: *mut RtRenderer, mut f: impl FnMut(&mut RtRenderer) -> T) -> T {
    let r = &mut *ptr;
    let _shared_host_chains = tex_cache::FanoutScope::new(!r.xpu_peers.is_empty());
    for p in r.xpu_peers.iter_mut() {
        f(p);
    }
    f(r)
}

/// `each_device`, each given `list` to keep: a copy for a peer, the list itself for the first card (the only one, nearly
/// always).
unsafe fn each_device_given<L: Clone, T>(ptr: *mut RtRenderer, list: L, mut f: impl FnMut(&mut RtRenderer, L) -> T) -> T {
    let r = &mut *ptr;
    let _shared_host_chains = tex_cache::FanoutScope::new(!r.xpu_peers.is_empty());
    for p in r.xpu_peers.iter_mut() {
        f(p, list.clone());
    }
    f(r, list)
}

/// rt_set_mesh `opaque` flag: bits 16..23 hold the 8-bit ray mask (`types::RAY_*`).
pub const MESH_FLAG_RAYMASK8: i32 = 0x1000;
/// rt_set_mesh `opaque` flag: the mesh is a holdout (`rostrumMatte = 1`); its object id gets `OBJECT_TAG_HOLDOUT`.
pub const MESH_FLAG_HOLDOUT: i32 = 0x2000;
/// rt_set_mesh `opaque` flag: curves / points carrying per-curve or per-point colour (`INSTANCE_FLAG_PRIM_COLOR`).
pub const MESH_FLAG_PRIM_COLOR: i32 = 0x4000;
/// rt_set_mesh `opaque` flag: the strands the mesh has, and the pose they lie in, stay (no rt_set_mesh_curves follows).
pub const MESH_FLAG_KEEP_CURVES: i32 = 0x8000;

/// What rt_set_mesh's `opaque` says beside its first bit: the object id with its tags, and the ray mask.
fn mesh_flags(object_id: u32, opaque: i32) -> (u32, u8) {
    // The TLAS instance mask, 8 bits (types::RAY_*): RT_MESH_RAYMASK8 (0x1000) carries it in bits 16..23; the old
    // 7-bit form (0x100, bits 1..7) is still read; neither = every ray.
    let ray_mask: u8 = if (opaque & MESH_FLAG_RAYMASK8) != 0 {
        ((opaque >> 16) & 0xFF) as u8
    } else if (opaque & 0x100) != 0 {
        ((opaque >> 1) & 0x7F) as u8
    } else {
        types::RAY_ALL
    };
    let mut tagged = object_id & types::OBJECT_ID_MASK;
    if (opaque & 0x200) != 0 {
        tagged |= types::OBJECT_TAG_HAIR;
    }
    if (opaque & 0x400) != 0 {
        tagged |= types::OBJECT_TAG_SHADOW_CATCHER;
    }
    // A holdout: shaders end camera rays that hit it with colour 0, alpha 0 (the mask keeps RAY_CAMERA).
    if (opaque & MESH_FLAG_HOLDOUT) != 0 {
        tagged |= types::OBJECT_TAG_HOLDOUT;
    }
    (tagged, ray_mask)
}

/// 1 = taken as told; 0 = nothing was, or, with MESH_FLAG_KEEP_CURVES, there are no strands to keep: they must be sent.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    vertices: *const GpuVertex,
    vertex_count: u32,
    indices: *const u32,
    index_count: u32,
    material_id: u32,
    object_id: u32,
    display_r: f32,
    display_g: f32,
    display_b: f32,
    opaque: i32,
    transforms_col_major_f32: *const f32,
    transform_count: u32,
    given: *mut std::ffi::c_void,
    give_back: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
) -> i32 {
    // the arrays are the engine's to keep where they lie, until it gives `given` back
    let given = give_back.filter(|_| !given.is_null()).map(|back| held::Given::new(given, back));
    ffi_guard("rt_set_mesh", 0, || {
        // strands come without triangles (0 / 0): their segments follow (rt_set_mesh_curves)
        let no_tris = vertex_count == 0 && index_count == 0;
        if ptr.is_null()
            || (!no_tris && (vertices.is_null() || indices.is_null()))
            || transforms_col_major_f32.is_null()
        {
            return 0;
        }
        let r = &mut *ptr;
        let (verts, idxs): (held::Held<GpuVertex>, held::Held<u32>) = match &given {
            _ if no_tris => Default::default(),
            Some(g) => (held::Held::given(vertices, vertex_count as usize, g), held::Held::given(indices, index_count as usize, g)),
            None => (
                std::slice::from_raw_parts(vertices, vertex_count as usize).to_vec().into(),
                std::slice::from_raw_parts(indices, index_count as usize).to_vec().into(),
            ),
        };
        let xf_raw =
            std::slice::from_raw_parts(transforms_col_major_f32, (transform_count as usize) * 16);
        let mut transforms = Vec::with_capacity(transform_count as usize);
        for c in xf_raw.chunks_exact(16) {
            transforms.push(Mat4::from_cols_slice(c));
        }
        // The transforms the last rendered frame drew (prev_transforms; end_frame_motion), so motion
        // vectors stay frame to frame even when the host updates a mesh more than once between two frames.
        let prev_transforms = r
            .meshes
            .get(&mesh_id)
            .filter(|old| old.prev_transforms.len() == transforms.len())
            .map(|old| old.prev_transforms.clone())
            .unwrap_or_else(|| transforms.clone());

        let is_opaque = (opaque & 1) != 0;
        let (obj_id_tagged, ray_mask) = mesh_flags(object_id, opaque);
        let mesh = MeshCpu {
            vertices: verts,
            indices: idxs,
            card: 0,
            material_id,
            object_id: obj_id_tagged,
            display_color: [display_r, display_g, display_b],
            opaque: is_opaque,
            ray_mask,
            transforms,
            prev_transforms,
            // A new mesh starts unmasked; the host sends its mask after (rt_set_mesh_mask_shade).
            mask_shade: Vec::new(),
        };
        let has_prim_color = (opaque & MESH_FLAG_PRIM_COLOR) != 0;
        let keep = (opaque & MESH_FLAG_KEEP_CURVES) != 0;
        let mut taken = true;
        for p in r.xpu_peers.iter_mut() {
            taken &= p.set_mesh_with(mesh_id, mesh.clone(), keep);
            if has_prim_color {
                p.set_mesh_prim_color(mesh_id, true);
            }
        }
        taken &= r.set_mesh_with(mesh_id, mesh, keep);
        if has_prim_color {
            r.set_mesh_prim_color(mesh_id, true);
        }
        taken as i32
    })
}

/// `mesh_id` as a mesh of `vertex_count` / `index_count` zeros: a big clay's place, whose arrays come in shares over the next
/// frames (rt_patch_mesh), inside `bounds` = lo xyz, hi xyz once they have. All else as rt_set_mesh. 1 = taken; 0 = nothing
/// changed, this machine takes it whole (rt_set_mesh).
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_blank(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    vertex_count: u32,
    index_count: u32,
    bounds: *const f32,
    material_id: u32,
    object_id: u32,
    display_rgb: *const f32,
    opaque: i32,
    transforms_col_major_f32: *const f32,
    transform_count: u32,
) -> i32 {
    ffi_guard("rt_set_mesh_blank", 0, || {
        if ptr.is_null()
            || vertex_count == 0
            || index_count == 0
            || bounds.is_null()
            || display_rgb.is_null()
            || transforms_col_major_f32.is_null()
            || transform_count == 0
        {
            return 0;
        }
        let r = &mut *ptr;
        let raw = std::slice::from_raw_parts(transforms_col_major_f32, transform_count as usize * 16);
        let transforms: Vec<Mat4> = raw.chunks_exact(16).map(Mat4::from_cols_slice).collect();
        let (obj_id_tagged, ray_mask) = mesh_flags(object_id, opaque);
        let mesh = MeshCpu {
            vertices: held::Held::zeros(vertex_count as usize),
            indices: held::Held::zeros(index_count as usize),
            card: 0,
            material_id,
            object_id: obj_id_tagged,
            display_color: *(display_rgb as *const [f32; 3]),
            opaque: (opaque & 1) != 0,
            ray_mask,
            prev_transforms: transforms.clone(),
            transforms,
            mask_shade: Vec::new(),
        };
        if !r.set_mesh_blank(mesh_id, mesh, *(bounds as *const [f32; 6])) {
            return 0;
        }
        if (opaque & MESH_FLAG_PRIM_COLOR) != 0 {
            r.set_mesh_prim_color(mesh_id, true);
        }
        1
    })
}

/// What rt_set_mesh says of a mesh beside its triangles, for one the engine has: those, and all that was sent for it since,
/// stay (MESH_FLAG_KEEP_CURVES says nothing here). 0: no such mesh, it must be sent.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_look(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    material_id: u32,
    object_id: u32,
    display_r: f32,
    display_g: f32,
    display_b: f32,
    opaque: i32,
    transforms_col_major_f32: *const f32,
    transform_count: u32,
) -> i32 {
    ffi_guard("rt_set_mesh_look", 0, || {
        if ptr.is_null() || transforms_col_major_f32.is_null() || transform_count == 0 {
            return 0;
        }
        let raw = std::slice::from_raw_parts(transforms_col_major_f32, transform_count as usize * 16);
        let transforms: Vec<Mat4> = raw.chunks_exact(16).map(Mat4::from_cols_slice).collect();
        let (object, ray_mask) = mesh_flags(object_id, opaque);
        let color = [display_r, display_g, display_b];
        each_device(ptr, |r| {
            let known = r.set_mesh_look(mesh_id, material_id, object, color, (opaque & 1) != 0, ray_mask, transforms.clone());
            if known {
                r.set_mesh_prim_color(mesh_id, (opaque & MESH_FLAG_PRIM_COLOR) != 0);
            }
            known
        }) as i32
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_transforms(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    transforms_col_major_f32: *const f32,
    transform_count: u32,
) -> i32 {
    ffi_guard("rt_set_mesh_transforms", 0, || {
        if ptr.is_null() || transforms_col_major_f32.is_null() || transform_count == 0 {
            return 0;
        }
        let xf_raw =
            std::slice::from_raw_parts(transforms_col_major_f32, (transform_count as usize) * 16);
        let mut transforms = Vec::with_capacity(transform_count as usize);
        for c in xf_raw.chunks_exact(16) {
            transforms.push(Mat4::from_cols_slice(c));
        }
        if each_device(ptr, |x| x.set_mesh_transforms(mesh_id, transforms.clone())) {
            1
        } else {
            0
        }
    })
}

/// Points the host moves (moved.rs): new places and normals for vertices of a mesh already set, written where it lies ahead of
/// the next frame; nothing waits, and its BLAS is refitted in place. `at` = `count` vertices of the mesh, each once, or null:
/// all of them, in order, whose tangents are then worked out again. `words` = x, y, z, the packed normal (GpuVertex) and with
/// `uvs` u and v, a vertex. Colours, triangles, uv1, mask, face map, links and transforms stay. 1 = taken; 0 = nothing
/// changed: send the mesh (rt_set_mesh).
#[no_mangle]
pub unsafe extern "C" fn rt_move_mesh_verts(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    at: *const u32,
    words: *const u32,
    count: u32,
    uvs: i32,
) -> i32 {
    ffi_guard("rt_move_mesh_verts", 0, || {
        if ptr.is_null() || words.is_null() || count == 0 {
            return 0;
        }
        let uvs = uvs != 0;
        let moved = moved::Moved {
            at: if at.is_null() { &[] } else { std::slice::from_raw_parts(at, count as usize) },
            words: std::slice::from_raw_parts(words, count as usize * if uvs { 6 } else { 4 }),
            uvs,
        };
        // every device or none: a peer that refused would hold a different scene than the primary
        let r = &*ptr;
        let known = |x: &RtRenderer| x.meshes.get(&mesh_id).is_some_and(|m| moved.fits(m.vertices.len()));
        if !known(r) || !r.xpu_peers.iter().all(|p| known(p)) {
            return 0;
        }
        i32::from(each_device(ptr, |x| x.move_mesh_verts(mesh_id, &moved)))
    })
}

/// A clay's dab: new vertices, corners and mask shades for runs of a mesh already set, its size kept (clay_mesh.rs).
/// `vruns` / `iruns` = `vrun_count` / `irun_count` pairs [first, count] of vertices / indices; `vertices` and `indices`
/// their elements back to back; `shade` = one per vertex sent, or null (a mesh with no mask, or one that keeps it). The
/// copies run ahead of the next frame and nothing waits. 1 = taken; 0 = nothing changed: send the mesh (rt_set_mesh).
#[no_mangle]
pub unsafe extern "C" fn rt_patch_mesh(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    vruns: *const u32,
    vrun_count: u32,
    vertices: *const GpuVertex,
    vertex_count: u32,
    iruns: *const u32,
    irun_count: u32,
    indices: *const u32,
    index_count: u32,
    shade: *const f32,
) -> i32 {
    ffi_guard("rt_patch_mesh", 0, || {
        if ptr.is_null() {
            return 0;
        }
        unsafe fn list<'a, T>(p: *const T, n: u32) -> &'a [T] {
            if p.is_null() || n == 0 { &[] } else { std::slice::from_raw_parts(p, n as usize) }
        }
        let pairs = |p: *const u32, n: u32| -> Vec<(u32, u32)> {
            list(p, n.saturating_mul(2)).chunks_exact(2).map(|c| (c[0], c[1])).collect()
        };
        let (vat, iat) = (pairs(vruns, vrun_count), pairs(iruns, irun_count));
        let patch = clay_mesh::MeshPatch {
            vertices: clay_mesh::Runs { at: &vat, data: list(vertices, vertex_count) },
            indices: clay_mesh::Runs { at: &iat, data: list(indices, index_count) },
            shade: list(shade, vertex_count),
        };
        // the mask is the raster's, which draws on the first device alone (rt_set_mesh_mask_shade)
        let bare = clay_mesh::MeshPatch { shade: &[], ..patch };
        // every device or none: a peer that refused would hold a different scene than the primary
        let r = &mut *ptr;
        let takes = |x: &RtRenderer, p: &clay_mesh::MeshPatch| x.meshes.get(&mesh_id).is_some_and(|m| p.fits(m));
        if !takes(r, &patch) || !r.xpu_peers.iter().all(|p| takes(p, &bare)) || !r.patch_mesh(mesh_id, &patch) {
            return 0;
        }
        for p in r.xpu_peers.iter_mut() {
            p.patch_mesh(mesh_id, &bare);
        }
        1
    })
}

/// Whether a clay's stroke can run on the card this renderer draws with (clay_card.rs): 1, and the bytes free there, the
/// largest buffer it takes and the workgroups of a dispatch. 0: the host shows it itself.
#[no_mangle]
pub unsafe extern "C" fn rt_clay_card(ptr: *mut RtRenderer, free_bytes: *mut u64, most_buffer: *mut u64, most_groups: *mut u32) -> i32 {
    ffi_guard("rt_clay_card", 0, || {
        if ptr.is_null() || free_bytes.is_null() || most_buffer.is_null() || most_groups.is_null() {
            return 0;
        }
        let Some((free, most)) = (*ptr).clay_card_room() else { return 0 };
        (*free_bytes, *most_buffer, *most_groups) = (free, most, clay_card::MOST_GROUPS);
        1
    })
}

/// 1 = the kernels rt_clay_run and rt_clay_move run are made. Asked from any thread; 0 while they are made aside, or can't be.
#[no_mangle]
pub extern "C" fn rt_clay_kernels() -> i32 {
    i32::from(clay_card::made())
}

/// The next lines of a clay's stroke and what is drawn after them, run ahead of the next frame; nothing waits. `data`:
/// the bytes the lines name. 1 = taken; 0 = it can't be shown so: the host shows it itself.
#[no_mangle]
pub unsafe extern "C" fn rt_clay_run(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    ops: *const clay_card::ClayOp,
    op_count: u32,
    data: *const u8,
    data_bytes: u64,
    draw: *const clay_card::ClayDraw,
) -> i32 {
    ffi_guard("rt_clay_run", 0, || {
        if ptr.is_null() || draw.is_null() || (ops.is_null() && op_count > 0) || (data.is_null() && data_bytes > 0) {
            return 0;
        }
        let ops = if op_count == 0 { &[][..] } else { std::slice::from_raw_parts(ops, op_count as usize) };
        let data = if data_bytes == 0 { &[][..] } else { std::slice::from_raw_parts(data, data_bytes as usize) };
        i32::from((*ptr).clay_run(mesh_id, ops, data, &*draw))
    })
}

/// The next lines of a clay's stroke run now, not ahead of the next frame: what they read back is waited for. What is drawn
/// comes with the next rt_clay_run. From the thread that draws. 1 = they run; 0 = they can't, and what they were to read is lost.
#[no_mangle]
pub unsafe extern "C" fn rt_clay_run_now(ptr: *mut RtRenderer, mesh_id: u64, ops: *const clay_card::ClayOp, op_count: u32, data: *const u8, data_bytes: u64) -> i32 {
    ffi_guard("rt_clay_run_now", 0, || {
        if ptr.is_null() || ops.is_null() || op_count == 0 || (data.is_null() && data_bytes > 0) {
            return 0;
        }
        let data = if data_bytes == 0 { &[][..] } else { std::slice::from_raw_parts(data, data_bytes as usize) };
        i32::from((*ptr).clay_run_now(mesh_id, std::slice::from_raw_parts(ops, op_count as usize), data))
    })
}

/// 1 = the clay's last stroke couldn't be shown whole (known a frame or two after). `used`: the vertices and triangles its
/// bricks have (0 till a picture of them is done).
#[no_mangle]
pub unsafe extern "C" fn rt_clay_refused(ptr: *mut RtRenderer, mesh_id: u64, used: *mut u32) -> i32 {
    ffi_guard("rt_clay_refused", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let (refused, has) = (*ptr).clay_refused(mesh_id);
        if !used.is_null() {
            std::ptr::copy_nonoverlapping(has.as_ptr(), used, 2);
        }
        i32::from(refused)
    })
}

/// A clay's free part dragged (clay_card.rs `carry`), drawn there from the next frame on; nothing waits. `weight`: one for
/// each of `mv.count` vertices, `truns` the triangles on them, pairs (first, count); both are read at the first move of a
/// `mv.key`, which finds the clay sent as it is at rest. A key of 0: the drag is over. 1 = taken; 0 = the host sends the
/// vertices moved.
#[no_mangle]
pub unsafe extern "C" fn rt_clay_move(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    mv: *const clay_card::ClayMove,
    weight: *const u16,
    truns: *const u32,
    trun_count: u32,
) -> i32 {
    ffi_guard("rt_clay_move", 0, || {
        let Some(m) = mv.as_ref().filter(|_| !ptr.is_null()) else { return 0 };
        if m.key == 0 {
            return i32::from((*ptr).clay_move(mesh_id, m, &[], &[]));
        }
        if weight.is_null() || (truns.is_null() && trun_count > 0) {
            return 0;
        }
        let weight = std::slice::from_raw_parts(weight, m.count as usize);
        let tris: Vec<(u32, u32)> = if trun_count == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(truns, trun_count as usize * 2).chunks_exact(2).map(|t| (t[0], t[1])).collect()
        };
        i32::from((*ptr).clay_move(mesh_id, m, weight, &tris))
    })
}

/// The bytes a READ line of a clay's stroke asked for (clay_answers.rs), from any thread, whatever the engine does. 1 = in
/// `out`; 0 = not yet, after `wait_ms`; -1 = never. The ticket is used up by 1 and -1. A null `out`: nobody asks any more.
#[no_mangle]
pub unsafe extern "C" fn rt_clay_read(ticket: u32, out: *mut u8, bytes: u64, wait_ms: u32) -> i32 {
    ffi_guard("rt_clay_read", -1, || {
        if out.is_null() || bytes == 0 {
            clay_answers::forget(ticket);
            return -1;
        }
        let out = std::slice::from_raw_parts_mut(out, bytes as usize);
        match clay_answers::take(ticket, out, std::time::Duration::from_millis(u64::from(wait_ms))) {
            clay_answers::Told::Here => 1,
            clay_answers::Told::NotYet => 0,
            clay_answers::Told::Lost => -1,
        }
    })
}

/// Sculpt was left: what the card kept for the next stroke is let go, nothing waited for. 1: some is still read, the next
/// picture lets go of it. From the thread that draws.
#[no_mangle]
pub unsafe extern "C" fn rt_clay_rest(ptr: *mut RtRenderer) -> i32 {
    ffi_guard("rt_clay_rest", 0, || i32::from(!ptr.is_null() && (*ptr).clay_rest(false)))
}

/// These lines of a stroke are handed to no engine: what they would have read back is lost (`rt_clay_read`).
#[no_mangle]
pub unsafe extern "C" fn rt_clay_lose(ops: *const clay_card::ClayOp, op_count: u32) {
    ffi_guard("rt_clay_lose", (), || {
        if !ops.is_null() && op_count > 0 {
            clay_card::lose(std::slice::from_raw_parts(ops, op_count as usize));
        }
    })
}

/// The next picture is one time `t` (0..1) of an open shutter: the meshes that change shape (rt_set_mesh_deform_motion) are
/// drawn as they are then, and what the render's watch is told is the share `share` of it from `from` on. The host places
/// everything else for that time. `t` < 0: no longer (0, 1: the whole of a render); the meshes lie as they were sent.
#[no_mangle]
pub unsafe extern "C" fn rt_set_slice(ptr: *mut RtRenderer, t: f32, from: f32, share: f32) {
    ffi_guard("rt_set_slice", (), || {
        if ptr.is_null() {
            return;
        }
        each_device(ptr, |x| x.set_slice(t, (from, share)));
    })
}

/// LUNA-NEXT rank 6: the whole render's samples per pixel while the host renders it as accumulated slices (core
/// hydra.cpp: motion blur), 0 = none: each slice then chooses (light split, path guiding) as
/// that render and the slices share one guide table.
#[no_mangle]
pub unsafe extern "C" fn rt_set_render_samples(ptr: *mut RtRenderer, spp: u32) {
    ffi_guard("rt_set_render_samples", (), || {
        if ptr.is_null() {
            return;
        }
        each_device(ptr, |x| x.set_render_samples(spp));
    })
}

/// The next path-traced picture read back is the last of its render (1): what it was traced with goes before it is denoised,
/// and the denoiser after it. 0: another follows at once, or it is the live view's.
#[no_mangle]
pub unsafe extern "C" fn rt_set_render_ends(ptr: *mut RtRenderer, ends: i32) {
    ffi_guard("rt_set_render_ends", (), || {
        if ptr.is_null() {
            return;
        }
        each_device(ptr, |x| x.render_ends = ends != 0);
    })
}

/// LUNA-NEXT rank 6: deformation blur. A mesh's vertex positions (and optional normals when non-null) (3 floats each,
/// object space, rt_set_mesh order; `count` = its vertex count) at shutter open (`p0`/`n0`) and close (`p1`/`n1`).
/// A picture at a time of the shutter (rt_set_slice) lerps them (and normalises normals when given, else keeps current normals) into
/// the vertex buffer and refits the mesh's BLAS (on top of the instance-transform slices). null / 0 clears. 1 = taken;
/// 0 = no such mesh or a count that is not its vertex count.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_deform_motion(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    p0: *const f32,
    p1: *const f32,
    n0: *const f32,
    n1: *const f32,
    count: u32,
) -> i32 {
    ffi_guard("rt_set_mesh_deform_motion", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let read = |p: *const f32| -> &[[f32; 3]] {
            if p.is_null() || count == 0 {
                return &[];
            }
            std::slice::from_raw_parts(p as *const [f32; 3], count as usize)
        };
        let (p0, p1) = (read(p0), read(p1));
        let (n0, n1) = (read(n0), read(n1));
        if p0.len() != p1.len() || n0.len() != n1.len() {
            return 0;
        }
        if each_device(ptr, |x| x.set_mesh_deform_motion(mesh_id, p0, p1, n0, n1)) {
            1
        } else {
            0
        }
    })
}

/// Gives part `part` of a coat: where its segments are and, returned, how many. They stay there until the same thread asks for
/// another part, or the coat is packed.
pub type CutCurves = unsafe extern "C" fn(from: *mut std::ffi::c_void, part: u32, segments: *mut *const curves::GpuCurveSegment) -> u32;

/// Who cuts a coat, handed back to its `CutCurves` on every thread that packs it.
struct CutFrom(*mut std::ffi::c_void);
// SAFETY: `rt_pack_curves` asks its host for a cut that several threads may call at once
unsafe impl Sync for CutFrom {}
impl CutFrom {
    fn get(&self) -> *mut std::ffi::c_void {
        self.0
    }
}

/// LUNA-NEXT rank 5: a hair / curves mesh's strands as the engine keeps them (strand_rows.rs), made of analytic segments
/// (hydra/scene.h `RtCurveSegment`, 80 bytes each, object space; curves.rs `GpuCurveSegment`) that `cut` gives in `parts`,
/// whole strands each, numbered from the part's first. Several threads ask it at once, each for a part at a time, so a
/// coat's segments are never there together. On any thread, with no engine there yet: while a project opens, before its first
/// picture. Null: it has no segments.
///
/// # Safety
/// `cut` may be called from several threads at once with `from`, and does not throw.
#[no_mangle]
pub unsafe extern "C" fn rt_pack_curves(from: *mut std::ffi::c_void, parts: u32, cut: Option<CutCurves>) -> *mut std::sync::Arc<strand_rows::Rows> {
    ffi_guard("rt_pack_curves", std::ptr::null_mut(), || {
        let Some(cut) = cut else { return std::ptr::null_mut() };
        let from = CutFrom(from);
        let rows = strand_rows::pack_by(parts as usize, curves::segments_a_box(), |part, take| {
            let mut segments = std::ptr::null();
            let count = cut(from.get(), part as u32, &mut segments);
            if count > 0 && !segments.is_null() {
                take(std::slice::from_raw_parts(segments, count as usize));
            }
        });
        if rows.facts.segs == 0 {
            return std::ptr::null_mut();
        }
        Box::into_raw(Box::new(std::sync::Arc::new(rows)))
    })
}

/// Gives a mesh its strands, after its `rt_set_mesh` (which clears them, but with MESH_FLAG_KEEP_CURVES; it needs no
/// triangles then). The path tracer traces them (hardware swept spheres, exact analytic curves, or tubes the engine
/// makes from them when it must: curves.rs `choose_curve_path`), raster draws them as ribbons. `packed` stays the caller's;
/// the engine keeps it until the card has the strands, and then no more. 1 = taken, 0 = no such mesh, or null.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_curves(ptr: *mut RtRenderer, mesh_id: u64, packed: *const std::sync::Arc<strand_rows::Rows>) -> i32 {
    ffi_guard("rt_set_mesh_curves", 0, || {
        if ptr.is_null() || packed.is_null() {
            return 0;
        }
        i32::from(each_device(ptr, |x| x.set_mesh_curves(mesh_id, (*packed).clone())))
    })
}

/// Lets go of what `rt_pack_curves` made; what a mesh was given of it stays.
#[no_mangle]
pub unsafe extern "C" fn rt_drop_curves(packed: *mut std::sync::Arc<strand_rows::Rows>) {
    ffi_guard("rt_drop_curves", (), || {
        if !packed.is_null() {
            drop(Box::from_raw(packed));
        }
    })
}

/// What the host says strands ride on, where it lies.
///
/// # Safety
/// `of` and `by` hold three values a strand, `rest` three a place, for as long as the lists are used.
unsafe fn ride_lists<'a>(of: *const u32, by: *const f32, strands: u32, rest: *const f32, places: u32) -> strand_ride::RideLists<'a> {
    strand_ride::RideLists {
        of: std::slice::from_raw_parts(of.cast::<[u32; 3]>(), strands as usize),
        by: std::slice::from_raw_parts(by.cast::<[f32; 3]>(), strands as usize),
        rest: std::slice::from_raw_parts(rest.cast::<[f32; 3]>(), places as usize),
    }
}

/// Hair on skin that moves: the strands of `mesh_id` (rt_set_mesh_curves, at rest) laid on their skin as it is now
/// (strand_ride.rs). `of` / `by`: each strand's three skin points and their weights; `rest`: each skin point at rest (3
/// floats); `turns`: each one's turn from rest and its place now (12 floats: a row of the turn and a coordinate, x 3);
/// `bounds`: the strands' box in this pose. `key` names `of`, `by` and `rest`: the same key again and they are not read.
/// They go to the card in this call, and none is kept here. `turns` null: the strands as they were sent. A new rt_set_mesh or rt_set_mesh_curves ends the ride.
/// 1 = taken; 0 = no such strands, or as many roots as it has not got: the host sends the strands where they are.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_ride(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    key: u64,
    of: *const u32,
    by: *const f32,
    strands: u32,
    rest: *const f32,
    turns: *const f32,
    places: u32,
    bounds: *const f32,
) -> i32 {
    ffi_guard("rt_set_mesh_ride", 0, || {
        if ptr.is_null() {
            return 0;
        }
        if turns.is_null() {
            return each_device(ptr, |x| x.set_mesh_ride(mesh_id, None, None)) as i32;
        }
        if of.is_null() || by.is_null() || rest.is_null() || bounds.is_null() {
            return 0;
        }
        let lists = ride_lists(of, by, strands, rest, places);
        let ride = std::sync::Arc::new(strand_ride::Ride {
            bind: strand_ride::RideBind { key, strands, places },
            turns: std::slice::from_raw_parts(turns.cast::<[f32; 12]>(), places as usize).to_vec(),
            on: None,
            bounds: *bounds.cast::<[f32; 6]>(),
        });
        if !ride.sound() {
            return 0;
        }
        each_device(ptr, |x| x.set_mesh_ride(mesh_id, Some(ride.clone()), Some((&lists, None)))) as i32
    })
}

/// rt_set_mesh_ride for strands on a mesh the card bends itself: `rig` (rt_set_rig) says at each of its poses where the
/// skin is, and nothing is sent for the strands but their box. `skin`: what the turn of each of the `places` skin points is
/// worked out from, in one block of 4-byte words (groom_frames.rs RideSkin): the rig's point each is; where each one's
/// triangles start (places + 1), and its neighbours (places + 1); its frame at rest (9 floats: tangent, third axis,
/// normal); each triangle's other two corners, in the face's order; each neighbour and how far it lies along the tangent
/// at rest (float). `skin_key` names it and `rest`: every coat on the rig that gives the same number shares the one table,
/// and it is read for the first of them alone. `key` names `of` and `by`. `bounds`: the strands' box in the pose given last.
/// The rig gone or another put in its place, the ride ends. All goes to the card in this call, and none is kept here.
/// 1 = taken; 2 = `skin` is null and the table is not here: nothing was done, call again with it.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_ride_on(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    key: u64,
    of: *const u32,
    by: *const f32,
    strands: u32,
    rest: *const f32,
    places: u32,
    rig: u64,
    skin_key: u64,
    skin: *const u32,
    skin_words: u32,
    bounds: *const f32,
) -> i32 {
    ffi_guard("rt_set_mesh_ride_on", 0, || {
        if ptr.is_null() || of.is_null() || by.is_null() || rest.is_null() || bounds.is_null() {
            return 0;
        }
        let held: &RtRenderer = &*ptr;
        let Some(points) = held.rig_desc(rig).map(|d| d.points) else { return 0 };
        let on = strand_ride::OnRig { rig, skin: skin_key };
        let mut wanted = false;
        each_device(ptr, |x| wanted |= !x.holds_ride_skin(on, places));
        let table = match (wanted, skin.is_null()) {
            (false, _) => None,
            (true, true) => return 2,
            (true, false) => {
                let words = std::slice::from_raw_parts(skin, skin_words as usize).to_vec();
                let read = groom_frames::RideSkin::read(words, places as usize, points);
                if read.is_none() {
                    eprintln!("[rostrum-rt] hair {mesh_id} names skin its rig of {points} points hasn't got");
                    return 0;
                }
                read
            }
        };
        let lists = ride_lists(of, by, strands, rest, places);
        let bind = strand_ride::RideBind { key, strands, places };
        let ride = std::sync::Arc::new(strand_ride::Ride { bind, turns: Vec::new(), on: Some(on), bounds: *bounds.cast::<[f32; 6]>() });
        if !ride.sound() {
            return 0;
        }
        each_device(ptr, |x| x.set_mesh_ride(mesh_id, Some(ride.clone()), Some((&lists, table.as_ref())))) as i32
    })
}

/// A drag of a mesh's points as rt_set_mesh_grab takes it (grab.rs Patch): every list in one block of 4-byte words.
#[repr(C)]
pub struct RtGrabDesc {
    pub key: u64,
    pub corners: u32,
    pub points: u32,
    pub holds: u32,
    pub faces: u32,
    pub face_corners: u32,
    pub ring: u32,
    pub rows: u32,
    pub sides: u32,
    /// 1: smooth, 2: the rows' UVs go with the drag (grab.rs `Patch::uvs`)
    pub flags: u32,
    pub pad: u32,
    pub words: *const u32,
    pub word_count: u64,
}
const _: () = assert!(std::mem::size_of::<RtGrabDesc>() == 64);

/// `mesh_id`'s points, edges or faces are dragged on the card from now on (grab.rs): `corner` is the host's corner each of
/// its vertices stands for (`count` = its vertices), `flipped` 1 where the mesh was turned inside out as it was welded.
/// Copied. The same `desc.key` again reads nothing. `desc` null: the drag ends and the mesh is drawn as it was sent.
/// rt_set_mesh ends it too, and rt_move_mesh_verts of the whole mesh: that writes only what the card has elsewhere.
/// 1 = held, 2 = none of its vertices moves (nothing is held), 0 = the host moves the points.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_grab(ptr: *mut RtRenderer, mesh_id: u64, desc: *const RtGrabDesc, corner: *const u32, count: u32, flipped: i32) -> i32 {
    ffi_guard("rt_set_mesh_grab", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let Some(d) = desc.as_ref() else {
            each_device(ptr, |x| x.set_mesh_grab(mesh_id, None, &[], false).is_some());
            return 1;
        };
        let held: &RtRenderer = &*ptr;
        if held.grab_key(mesh_id) == Some(d.key) {
            return 1;
        }
        if d.words.is_null() || corner.is_null() || d.word_count > u32::MAX as u64 {
            return 0;
        }
        let patch = std::sync::Arc::new(grab::Patch {
            key: d.key,
            corners: d.corners,
            points: d.points,
            holds: d.holds,
            faces: d.faces,
            face_corners: d.face_corners,
            ring: d.ring,
            rows: d.rows,
            sides: d.sides,
            smooth: d.flags & 1 != 0,
            uvs: d.flags & 2 != 0,
            words: std::slice::from_raw_parts(d.words, d.word_count as usize).to_vec(),
        });
        if !patch.sound() {
            eprintln!("[rostrum-rt] a drag of {} points names what it hasn't got: moved by the host", d.points);
            return 0;
        }
        let corner = std::slice::from_raw_parts(corner, count as usize);
        let mut moves = false;
        if !each_device(ptr, |x| x.set_mesh_grab(mesh_id, Some(patch.clone()), corner, flipped != 0).map(|m| moves |= m).is_some()) {
            return 0;
        }
        if moves { 1 } else { 2 }
    })
}

/// A move of the drag, laid with the next frame: 12 floats a side (three rows: what the map adds to a point from the
/// side's pivot, and the move), `sides` as the drag has. `bounds`: min and max round the mesh's points. Copied. 1 = taken.
#[no_mangle]
pub unsafe extern "C" fn rt_set_grab_step(ptr: *mut RtRenderer, mesh_id: u64, by: *const f32, sides: u32, bounds: *const f32) -> i32 {
    ffi_guard("rt_set_grab_step", 0, || {
        if ptr.is_null() || by.is_null() || bounds.is_null() {
            return 0;
        }
        let by = std::slice::from_raw_parts(by.cast::<grab::By>(), sides as usize);
        let bounds = *bounds.cast::<[f32; 6]>();
        each_device(ptr, |x| x.set_grab_step(mesh_id, by, bounds)) as i32
    })
}

/// What `mesh_id` wears goes with a drag's amount from now on (slide.rs): `rows` of its host's `corners` corners, and for each
/// of `names` (rt_set_mesh_primvars' hash; 0: the second UV set) two float4 a row, its value at the press and what a unit of
/// the amount adds. `corner`: the host's corner each of its vertices stands for (`count` = its vertices). Copied. The same
/// `key` again reads nothing. `rows` null: the drag is over, and they go back to the press; rt_set_mesh, rt_set_mesh_uv1 and
/// rt_set_mesh_primvars end it too. 1 = taken, 0 = the host slides them.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_slide(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    key: u64,
    corners: u32,
    rows: *const u32,
    row_count: u32,
    names: *const u64,
    name_count: u32,
    values: *const [f32; 4],
    corner: *const u32,
    count: u32,
) -> i32 {
    ffi_guard("rt_set_mesh_slide", 0, || {
        if ptr.is_null() {
            return 0;
        }
        if rows.is_null() {
            each_device(ptr, |x| x.set_mesh_slide(mesh_id, None, &[]));
            return 1;
        }
        let held: &RtRenderer = &*ptr;
        if held.slide_key(mesh_id) == Some(key) {
            return 1;
        }
        if names.is_null() || values.is_null() || corner.is_null() {
            return 0;
        }
        let ways = slide::Ways {
            key,
            corners,
            rows: std::slice::from_raw_parts(rows, row_count as usize).to_vec(),
            names: std::slice::from_raw_parts(names, name_count as usize).to_vec(),
            values: std::slice::from_raw_parts(values, name_count as usize * row_count as usize * 2).to_vec(),
        };
        if !ways.sound() {
            eprintln!("[rostrum-rt] what mesh {mesh_id} wears slides by corners it hasn't got: slid by the host");
            return 0;
        }
        let (ways, corner) = (std::sync::Arc::new(ways), std::slice::from_raw_parts(corner, count as usize));
        let mut taken = true;
        each_device(ptr, |x| taken &= x.set_mesh_slide(mesh_id, Some(ways.clone()), corner));
        taken as i32
    })
}

/// How far the drag of rt_set_mesh_slide is now, laid with the next frame. 1 = taken, 0 = nothing of the mesh slides.
#[no_mangle]
pub unsafe extern "C" fn rt_set_slide_step(ptr: *mut RtRenderer, mesh_id: u64, far: f32) -> i32 {
    ffi_guard("rt_set_slide_step", 0, || {
        if ptr.is_null() || !far.is_finite() {
            return 0;
        }
        each_device(ptr, |x| x.set_slide_step(mesh_id, far)) as i32
    })
}

/// A rig as rt_set_rig takes it (deform_gpu.rs RigDesc): every list in one block of 4-byte words.
#[repr(C)]
pub struct RtRigDesc {
    pub key: u64,
    pub points: u32,
    pub influences: u32,
    pub joints: u32,
    pub shapes: u32,
    pub capsules: u32,
    pub flags: u32,
    pub mush_iterations: u32,
    pub substeps: u32,
    pub mush_step: f32,
    pub mush_amount: f32,
    pub h: f32,
    pub gravity: [f32; 3],
    pub words: *const u32,
    pub word_count: u64,
    pub lists: [[u32; 2]; deform_gpu::SLOTS],
}

/// One frame of a rig as rt_set_rig_pose takes it.
#[repr(C)]
pub struct RtRigStep {
    pub flags: u32,
    pub capsule_count: u32,
    /// 16 floats a joint
    pub palette: *const f32,
    /// a weight a shape
    pub shapes: *const f32,
    /// 8 floats a capsule
    pub capsules: *const f32,
}

/// A skinned mesh's rig on the card, as `rig` (the host's number, 1 up; the same as before takes its place). Copied.
/// `desc.key` the same as the one held: nothing is read. 1 = held; 0 = this card can't, or the rig names what it hasn't:
/// the host bends the mesh and sends its vertices. `desc` null: the rig goes, its meshes are drawn as they were sent.
#[no_mangle]
pub unsafe extern "C" fn rt_set_rig(ptr: *mut RtRenderer, rig: u64, desc: *const RtRigDesc) -> i32 {
    ffi_guard("rt_set_rig", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let Some(d) = desc.as_ref() else {
            each_device(ptr, |x| x.drop_rig(rig));
            return 1;
        };
        let held: &RtRenderer = &*ptr;
        if held.rig_key(rig) == Some(d.key) {
            return 1;
        }
        if d.words.is_null() || d.word_count > u32::MAX as u64 {
            return 0;
        }
        let made = std::sync::Arc::new(deform_gpu::RigDesc {
            key: d.key,
            points: d.points,
            influences: d.influences,
            joints: d.joints,
            shapes: d.shapes,
            capsules: d.capsules,
            flags: d.flags,
            mush_iterations: d.mush_iterations,
            substeps: d.substeps,
            mush_step: d.mush_step,
            mush_amount: d.mush_amount,
            h: d.h,
            gravity: d.gravity,
            words: std::slice::from_raw_parts(d.words, d.word_count as usize).to_vec(),
            lists: d.lists.map(|[at, len]| (at, len)),
        });
        if !made.sound() {
            eprintln!("[rostrum-rt] a rig of {} points names what it hasn't got: bent by the host", d.points);
            return 0;
        }
        // (a peer card without room keeps the mesh as it was sent: the first card is the view's)
        each_device(ptr, |x| x.set_rig(rig, made.clone())) as i32
    })
}

/// Draws `mesh_id` from the points of `rig`: `point` is the rig's point of each of its vertices (rt_set_mesh's order),
/// `key` the host's number for that list (the same again and nothing is read), `flipped` 1 where the mesh was turned
/// inside out as it was welded. `rig` 0: its rig comes off, and it stays as it was last bent until rt_set_mesh sends it
/// again. After each rt_set_mesh, which ends it. 1 = taken.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_rig(ptr: *mut RtRenderer, mesh_id: u64, rig: u64, key: u64, point: *const u32, count: u32, flipped: i32) -> i32 {
    ffi_guard("rt_set_mesh_rig", 0, || {
        if ptr.is_null() {
            return 0;
        }
        if rig == 0 {
            return each_device(ptr, |x| x.set_mesh_rig(mesh_id, None, 0, &[], false)) as i32;
        }
        if point.is_null() {
            return 0;
        }
        let point = std::slice::from_raw_parts(point, count as usize);
        each_device(ptr, |x| x.set_mesh_rig(mesh_id, Some(rig), key, point, flipped != 0)) as i32
    })
}

/// The rig's pose, laid with the next frame: `steps` frames, the last one drawn (more than one for springs alone).
/// `base` / `base_normals`: the points before the bones where they are not the rest's (4 floats each; null: the rest's);
/// they are read only where `base_key` is another than the last pose's. `bounds`: min and max round the posed points.
/// All are copied. 1 = taken.
#[no_mangle]
pub unsafe extern "C" fn rt_set_rig_pose(
    ptr: *mut RtRenderer,
    rig: u64,
    steps: *const RtRigStep,
    step_count: u32,
    base_key: u64,
    base: *const f32,
    base_normals: *const f32,
    bounds: *const f32,
) -> i32 {
    ffi_guard("rt_set_rig_pose", 0, || {
        if ptr.is_null() || steps.is_null() || step_count == 0 || bounds.is_null() {
            return 0;
        }
        let held: &RtRenderer = &*ptr;
        let Some(d) = held.rig_desc(rig) else { return 0 };
        let list = |p: *const f32, n: usize| if n == 0 || p.is_null() { &[][..] } else { std::slice::from_raw_parts(p, n) };
        let mut made: Vec<deform_gpu::RigStep> = Vec::with_capacity(step_count as usize);
        for s in std::slice::from_raw_parts(steps, step_count as usize) {
            if s.palette.is_null() || s.capsule_count > d.capsules {
                return 0;
            }
            made.push(deform_gpu::RigStep {
                flags: s.flags,
                palette: std::slice::from_raw_parts(s.palette.cast::<[f32; 16]>(), d.joints as usize).to_vec(),
                shapes: list(s.shapes, d.shapes as usize).to_vec(),
                capsules: list(s.capsules, s.capsule_count as usize * 8).chunks_exact(8).map(|c| std::array::from_fn(|i| c[i])).collect(),
            });
        }
        let n = d.points as usize;
        let base = if base.is_null() {
            None
        } else {
            Some(held.rig_base(rig, base_key).unwrap_or_else(|| {
                let four = |p: *const f32| std::slice::from_raw_parts(p.cast::<[f32; 4]>(), n).to_vec();
                std::sync::Arc::new(deform_gpu::RigBase {
                    key: base_key,
                    points: four(base),
                    normals: if base_normals.is_null() { Vec::new() } else { four(base_normals) },
                })
            }))
        };
        let pose = std::sync::Arc::new(deform_gpu::RigPose { steps: made, base, bounds: *bounds.cast::<[f32; 6]>() });
        each_device(ptr, |x| x.set_rig_pose(rig, pose.clone())) as i32
    })
}

/// The secondary UV set of a mesh already set (`st1` / `uv1` / `UVMap.001`): 2 floats per vertex in rt_set_mesh
/// order, `count` = its vertex count; null / 0 clears. Uploaded to the optional `gUv1` buffer (allocated only when
/// some mesh has one). 1 = taken; 0 = no such mesh or a count that is not its vertex count.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_uv1(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    uv1: *const f32,
    count: u32,
) -> i32 {
    ffi_guard("rt_set_mesh_uv1", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let uv: Vec<[f32; 2]> = if uv1.is_null() || count == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(uv1 as *const [f32; 2], count as usize).to_vec()
        };
        if each_device_given(ptr, uv, |x, uv| x.set_mesh_uv1(mesh_id, uv)) {
            1
        } else {
            0
        }
    })
}

/// Arbitrary per-mesh / per-curve primvars read by Attribute nodes (`gAttrTable` / `gAttrData`, bindings 82 / 83).
/// Call after `rt_set_mesh`; null / 0 clears. 1 = taken; 0 = no such mesh or invalid ranges.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_primvars(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    descs: *const crate::types::RtMeshPrimvarDesc,
    desc_count: u32,
    data_f4: *const f32,
    data_f4_count: u32,
) -> i32 {
    ffi_guard("rt_set_mesh_primvars", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let d_vec: Vec<crate::types::RtMeshPrimvarDesc> = if descs.is_null() || desc_count == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(descs, desc_count as usize).to_vec()
        };
        let f_vec: Vec<[f32; 4]> = if data_f4.is_null() || data_f4_count == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(data_f4 as *const [f32; 4], data_f4_count as usize).to_vec()
        };
        if each_device_given(ptr, (d_vec, f_vec), |x, (descs, data)| x.set_mesh_primvars(mesh_id, descs, data)) {
            1
        } else {
            0
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_remove_mesh(ptr: *mut RtRenderer, mesh_id: u64) {
    ffi_guard("rt_remove_mesh", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| x.remove_mesh(mesh_id));
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_materials(
    ptr: *mut RtRenderer,
    materials: *const GpuMaterial,
    count: u32,
) {
    ffi_guard("rt_set_materials", (), || {
        if ptr.is_null() {
            return;
        }
        let slice = if materials.is_null() || count == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(materials, count as usize)
        };
        each_device(ptr, |x| x.set_materials(slice.to_vec()));
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_svm_program(
    ptr: *mut RtRenderer,
    nodes: *const SvmNode,
    num_nodes: u32,
    data_f4: *const f32,
    num_data_f4: u32,
) {
    ffi_guard("rt_set_svm_program", (), || {
        if ptr.is_null() {
            return;
        }
        let n_slice = if nodes.is_null() || num_nodes == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(nodes, num_nodes as usize)
        };
        let d_slice: &[[f32; 4]] = if data_f4.is_null() || num_data_f4 == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(data_f4 as *const [f32; 4], num_data_f4 as usize)
        };
        each_device(ptr, |x| x.set_svm_program(n_slice, d_slice));
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_world_fog(
    ptr: *mut RtRenderer,
    r: f32,
    g: f32,
    b: f32,
    density: f32,
    height: f32,
    anisotropy: f32,
) {
    ffi_guard("rt_set_world_fog", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| {
                x.set_world_fog([r, g, b], density, height, anisotropy)
            });
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_volumes(
    ptr: *mut RtRenderer,
    volumes: *const GpuVolume,
    num_volumes: u32,
    voxels_f16x2: *const u32,
    num_voxels: u32,
) {
    ffi_guard("rt_set_volumes", (), || {
        if ptr.is_null() {
            return;
        }
        let vols = if volumes.is_null() || num_volumes == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(volumes, num_volumes as usize)
        };
        let vox = if voxels_f16x2.is_null() || num_voxels == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(voxels_f16x2, num_voxels as usize)
        };
        each_device(ptr, |x| x.set_volumes(vols, vox));
    })
}

/// The records alone of the volumes `rt_set_volumes` was given last (moved, recoloured): their voxels stay on the card.
#[no_mangle]
pub unsafe extern "C" fn rt_set_volume_records(ptr: *mut RtRenderer, volumes: *const GpuVolume, num_volumes: u32) {
    ffi_guard("rt_set_volume_records", (), || {
        if ptr.is_null() || volumes.is_null() {
            return;
        }
        let vols = std::slice::from_raw_parts(volumes, num_volumes as usize);
        each_device(ptr, |x| x.set_volume_records(vols));
    })
}

/// Luna M5 Slice C: NanoVDB FloatGrid volumes. `nvdb_bytes` = the unmodified NanoVDB stream (grids concatenated,
/// each 32-byte aligned); each volume's `dims_offset[3]` = its density grid's byte offset, and `dims_offset[2] == 1`
/// names an optional second FloatGrid at byte `dims_offset[1]` (flame, or temperature in kK when the emission
/// strength is negative = blackbody) that drives the volume's emission; without it the density grid does. The
/// engine sets `dims_offset[0]` to 0 (the NanoVDB tag). Replaces the previous NanoVDB set; dense grids
/// (rt_set_volumes) are kept, first; the shaders read every volume.
#[no_mangle]
pub unsafe extern "C" fn rt_set_nanovdb_volumes(
    ptr: *mut RtRenderer,
    volumes: *const GpuVolume,
    num_volumes: u32,
    nvdb_bytes: *const u8,
    num_bytes: u64,
) {
    ffi_guard("rt_set_nanovdb_volumes", (), || {
        if ptr.is_null() {
            return;
        }
        let vols = if volumes.is_null() || num_volumes == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(volumes, num_volumes as usize)
        };
        let bytes = if nvdb_bytes.is_null() || num_bytes == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(nvdb_bytes, num_bytes as usize)
        };
        each_device(ptr, |x| x.set_nanovdb_volumes(vols, bytes));
    })
}

/// Whole NanoVDB grids and where in the stream they lie (rostrum_rt_ffi.h).
#[repr(C)]
pub struct RtNvdbPart {
    bytes: *const u8,
    num_bytes: u64,
    at: u64,
}

/// These parts of the NanoVDB stream, now `total` bytes, the others left as they are on the card too (each from a multiple
/// of 32, none over another). `rt_set_nanovdb_records` says after it which volumes there are, and gives every grid's map.
#[no_mangle]
pub unsafe extern "C" fn rt_set_nanovdb_parts(ptr: *mut RtRenderer, parts: *const RtNvdbPart, num_parts: u32, total: u64) {
    ffi_guard("rt_set_nanovdb_parts", (), || {
        if ptr.is_null() || parts.is_null() {
            return;
        }
        let parts: Vec<(usize, &[u8])> = std::slice::from_raw_parts(parts, num_parts as usize)
            .iter()
            .filter(|p| !p.bytes.is_null())
            .map(|p| (p.at as usize, std::slice::from_raw_parts(p.bytes, p.num_bytes as usize)))
            .collect();
        each_device(ptr, |x| x.set_nanovdb_parts(&parts, total as usize));
    })
}

/// The records alone of the volumes whose grids `rt_set_nanovdb_volumes` or `_parts` was given, and where their grids lie: `maps` has 264
/// bytes (nanovdb::Map) a grid, a volume's density grid's and then, when `dims_offset[2] == 1`, its second grid's. They
/// are written over the maps in the stream, on the card too; the stream isn't sent again.
#[no_mangle]
pub unsafe extern "C" fn rt_set_nanovdb_records(
    ptr: *mut RtRenderer,
    volumes: *const GpuVolume,
    num_volumes: u32,
    maps: *const u8,
    num_bytes: u64,
) {
    ffi_guard("rt_set_nanovdb_records", (), || {
        if ptr.is_null() || volumes.is_null() {
            return;
        }
        let vols = std::slice::from_raw_parts(volumes, num_volumes as usize);
        let maps = if maps.is_null() { &[][..] } else { std::slice::from_raw_parts(maps, num_bytes as usize) };
        each_device(ptr, |x| x.set_nanovdb_records(vols, maps));
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_camera_optics(
    ptr: *mut RtRenderer,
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
    lock_accum: i32,
) {
    ffi_guard("rt_set_camera_optics", (), || {
        if ptr.is_null() {
            return;
        }
        each_device(ptr, |x| {
            x.set_camera_optics(
                aperture_radius,
                focus_distance,
                blades,
                rotation_rad,
                ratio,
                filter_width,
                pano_type,
                fisheye_fov_rad,
                fisheye_lens_mm,
                ev_gain,
                clamp_indirect,
                clamp_direct,
                lock_accum != 0,
            )
        });
    })
}

/// Per-shot linear-HDR film finishing pass (`rostrum:rt:bloom`, `bloom_threshold`, `halation`, `vignette`,
/// `film_grain`). All strengths 0 leaves the frame untouched.
#[no_mangle]
pub unsafe extern "C" fn rt_set_cinema_post(
    ptr: *mut RtRenderer,
    bloom: f32,
    bloom_threshold: f32,
    halation: f32,
    vignette: f32,
    grain: f32,
) {
    ffi_guard("rt_set_cinema_post", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| {
                x.set_cinema_post(bloom, bloom_threshold, halation, vignette, grain);
            });
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_bounce_limits(
    ptr: *mut RtRenderer,
    diffuse: i32,
    glossy: i32,
    transmission: i32,
    see_through: i32,
    volume: i32,
) {
    ffi_guard("rt_set_bounce_limits", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| {
                x.bounce_limits = renderer::BounceLimits { diffuse, glossy, transmission, see_through, volume };
            });
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_get_progress(ptr: *const RtRenderer) -> f32 {
    ffi_guard("rt_get_progress", 0.0, || {
        if ptr.is_null() {
            return 0.0;
        }
        f32::from_bits(
            (*ptr)
                .progress_done
                .load(std::sync::atomic::Ordering::Relaxed),
        )
    })
}

/// Told how far a render is, on its own thread, after each batch it waits for (null: nobody). An answer other than 0 ends
/// the render there: rt_render_frame then answers 0, and the next one starts over.
#[no_mangle]
pub unsafe extern "C" fn rt_set_watch(ptr: *mut RtRenderer, watch: *const renderer::Watch) {
    ffi_guard("rt_set_watch", (), || {
        if !ptr.is_null() {
            (*ptr).watch = watch.as_ref().copied();
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_lights(ptr: *mut RtRenderer, lights: *const GpuLight, count: u32) {
    ffi_guard("rt_set_lights", (), || {
        if ptr.is_null() {
            return;
        }
        let slice = if lights.is_null() || count == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(lights, count as usize)
        };
        each_device(ptr, |x| x.set_lights(slice.to_vec()));
    })
}

/// The display colour alone of `count` meshes already set (`rgba`: 4 floats each; a > 0: Solid's, instead of the
/// material's); one not here is passed over.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_colors(ptr: *mut RtRenderer, mesh_ids: *const u64, rgba: *const f32, count: u32) {
    ffi_guard("rt_set_mesh_colors", (), || {
        if ptr.is_null() || mesh_ids.is_null() || rgba.is_null() || count == 0 {
            return;
        }
        let ids = std::slice::from_raw_parts(mesh_ids, count as usize);
        let colors = std::slice::from_raw_parts(rgba as *const [f32; 4], count as usize);
        each_device(ptr, |x| x.set_mesh_colors(ids.iter().copied().zip(colors.iter().copied())));
    })
}

/// Luna v3 M3 light / shadow linking of a mesh already set (0 = unlinked). 1 = taken.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_links(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    light_mask: u64,
    shadow_mask: u64,
) -> i32 {
    ffi_guard("rt_set_mesh_links", 0, || {
        if ptr.is_null() {
            return 0;
        }
        each_device(ptr, |x| x.set_mesh_links(mesh_id, light_mask, shadow_mask)) as i32
    })
}

/// The colour each copy of a mesh already set is given, in its transforms' order (rostrum_rt_ffi.h; 0, or past the end:
/// none). 1 = taken.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_tints(ptr: *mut RtRenderer, mesh_id: u64, tints: *const u32, count: u32) -> i32 {
    ffi_guard("rt_set_mesh_tints", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let tints: &[u32] =
            if tints.is_null() || count == 0 { &[] } else { std::slice::from_raw_parts(tints, count as usize) };
        each_device(ptr, |x| x.set_mesh_tints(mesh_id, tints)) as i32
    })
}

/// A light's emission / gobo image (linear RGBA f32): bindless index or TEX_NONE (renderer.rs add_light_texture).
#[no_mangle]
pub unsafe extern "C" fn rt_add_light_texture(
    ptr: *mut RtRenderer,
    width: u32,
    height: u32,
    rgba32f: *const f32,
) -> u32 {
    ffi_guard("rt_add_light_texture", types::TEX_NONE, || {
        if ptr.is_null() || rgba32f.is_null() || width == 0 || height == 0 {
            return types::TEX_NONE;
        }
        let slice = std::slice::from_raw_parts(rgba32f, (width as usize) * (height as usize) * 4);
        each_device(ptr, |x| x.add_light_texture(width, height, slice))
    })
}

/// The brightness of a texture already added that a material glows by (its pixels, linear RGBA f32, rows as they were
/// uploaded): its meshes give their light where the picture does (renderer.rs set_texture_light). 1 = taken.
#[no_mangle]
pub unsafe extern "C" fn rt_set_texture_light(
    ptr: *mut RtRenderer,
    tex: u32,
    width: u32,
    height: u32,
    rgba32f: *const f32,
) -> i32 {
    ffi_guard("rt_set_texture_light", 0, || {
        if ptr.is_null() || rgba32f.is_null() || width == 0 || height == 0 {
            return 0;
        }
        let slice = std::slice::from_raw_parts(rgba32f, (width as usize) * (height as usize) * 4);
        each_device(ptr, |x| x.set_texture_light(tex, width, height, slice) as i32)
    })
}

/// Every light portal of the scene (12 floats each, types.rs GpuPortal); count 0 / null clears.
#[no_mangle]
pub unsafe extern "C" fn rt_set_light_portals(
    ptr: *mut RtRenderer,
    portals: *const GpuPortal,
    count: u32,
) {
    ffi_guard("rt_set_light_portals", (), || {
        if ptr.is_null() {
            return;
        }
        let v = if portals.is_null() || count == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(portals, count as usize).to_vec()
        };
        each_device(ptr, |x| x.set_light_portals(v.clone()));
    })
}

/// rostrum:rt:full_indirect_detail (render setting).
#[no_mangle]
pub unsafe extern "C" fn rt_set_full_indirect_detail(ptr: *mut RtRenderer, enable: i32) {
    ffi_guard("rt_set_full_indirect_detail", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| x.set_full_indirect_detail(enable != 0));
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_add_texture_rgba8(
    ptr: *mut RtRenderer,
    width: u32,
    height: u32,
    rgba: *const u8,
    srgb: i32,
) -> u32 {
    ffi_guard("rt_add_texture_rgba8", types::TEX_NONE, || {
        if ptr.is_null() || rgba.is_null() || width == 0 || height == 0 {
            return types::TEX_NONE;
        }
        let slice = std::slice::from_raw_parts(rgba, (width as usize) * (height as usize) * 4);
        // srgb: bit 0 = colour data (sRGB), bit 1 = tangent-space normal map (linear, renormalised mips)
        let kind = textures::TexKind::from_flags(srgb);
        let cov = coverage_rgba8(ptr, width, height, slice, kind);
        each_device(ptr, |r| {
            let idx = add_texture_or_none(
                r,
                "rt_add_texture_rgba8",
                width,
                height,
                |ctx| textures::streamed_texture(ctx, width, height, textures::StreamSource::Rgba8(slice), kind, None),
                |ctx| textures::GpuTexture::from_rgba8_kind(ctx, width, height, slice, kind),
            );
            keep_coverage(r, idx, &cov)
        })
    })
}

/// A picture that is painted on: RGBA8 (or, by `flags`, one 16-bit number a texel) with its mips, whole on the card, so that
/// `rt_update_texture` can write parts of it (never compressed, streamed or kept on disk). Returns the bindless index or
/// TEX_NONE.
#[no_mangle]
pub unsafe extern "C" fn rt_add_texture_plain(ptr: *mut RtRenderer, width: u32, height: u32, px: *const u8, flags: i32) -> u32 {
    ffi_guard("rt_add_texture_plain", types::TEX_NONE, || {
        if ptr.is_null() || px.is_null() || width == 0 || height == 0 {
            return types::TEX_NONE;
        }
        let kind = textures::TexKind::from_flags(flags);
        let slice = std::slice::from_raw_parts(px, (width as usize) * (height as usize) * if kind.grey16 { 2 } else { 4 });
        each_device(ptr, |r| {
            r.add_texture_plain(width, height, slice, kind).unwrap_or_else(|e| {
                eprintln!("[rostrum-rt] rt_add_texture_plain {width}x{height}: {e}");
                types::TEX_NONE
            })
        })
    })
}

/// `count` boxes (x, y, w, h each) of the texture `id` (rt_add_texture_plain's, `width` × `height`) written from `px`, the
/// whole picture's texels of `texel` bytes, with the mips under them, ahead of the next frame. 1 = written, 0 = refused (logged).
#[no_mangle]
pub unsafe extern "C" fn rt_update_texture(ptr: *mut RtRenderer, id: u32, width: u32, height: u32, texel: u32, px: *const u8, boxes: *const u32, count: u32) -> i32 {
    ffi_guard("rt_update_texture", 0, || {
        if ptr.is_null() || px.is_null() || boxes.is_null() || count == 0 {
            return 0;
        }
        let slice = std::slice::from_raw_parts(px, (width as usize) * (height as usize) * texel as usize);
        let boxes: &[[u32; 4]] = std::slice::from_raw_parts(boxes as *const [u32; 4], count as usize);
        let mut done = 1;
        each_device(ptr, |r| {
            if let Err(e) = r.update_texture(id, width, height, slice, texel as usize, boxes) {
                eprintln!("[rostrum-rt] rt_update_texture: {e}");
                done = 0;
            }
        });
        done
    })
}

/// A high-dynamic-range texture (4 linear floats a pixel): RGBA16F with mips, or BC6H when compressed. `flags` bit 1
/// = normal map (bit 0, sRGB, is ignored: float data is linear).
#[no_mangle]
pub unsafe extern "C" fn rt_add_texture_rgbaf(
    ptr: *mut RtRenderer,
    width: u32,
    height: u32,
    rgba: *const f32,
    flags: i32,
) -> u32 {
    ffi_guard("rt_add_texture_rgbaf", types::TEX_NONE, || {
        if ptr.is_null() || rgba.is_null() || width == 0 || height == 0 {
            return types::TEX_NONE;
        }
        let slice = std::slice::from_raw_parts(rgba, (width as usize) * (height as usize) * 4);
        let kind = textures::TexKind::from_flags(flags & !1);
        let cov = coverage_rgbaf(ptr, width, height, slice, kind);
        each_device(ptr, |r| {
            let idx = add_texture_or_none(
                r,
                "rt_add_texture_rgbaf",
                width,
                height,
                |ctx| textures::streamed_texture(ctx, width, height, textures::StreamSource::Rgbaf(slice), kind, None),
                |ctx| textures::GpuTexture::from_rgba32f_kind(ctx, width, height, slice, kind),
            );
            keep_coverage(r, idx, &cov)
        })
    })
}

/// The stamp of a picture file from the FFI (see rt_add_texture_cached): None for a null / non-UTF-8 / empty path.
unsafe fn ffi_tex_stamp(
    path_utf8: *const c_char,
    file_size: u64,
    mtime_ticks: i64,
    host_version: u32,
    flags: i32,
) -> Option<tex_cache::TexStamp> {
    if path_utf8.is_null() {
        return None;
    }
    let path = CStr::from_ptr(path_utf8).to_str().ok()?;
    if path.is_empty() {
        return None;
    }
    Some(tex_cache::TexStamp {
        path: path.to_owned(),
        size: file_size,
        mtime: mtime_ticks,
        host_version,
        flags: (flags & !textures::FLAG_GREY16) as u32, // (asked for before the file is read: textures.rs `grey16`)
    })
}

/// Fast path of a picture file the disk texture cache saw before (tex_cache.rs stamp key): the cached chain for
/// (canonical path, size, last write time, host decoder version, `flags`) becomes a texture with no pixels from the
/// host, exactly as rt_add_texture_rgba8 / rt_add_texture_rgbaf would build it from the decoded file. Returns the
/// bindless index, or TEX_NONE on a miss (cache off, no alias, a stale / corrupt entry, a device that would build the
/// picture another way, the table full): the host then decodes and calls the *_stamped upload.
#[no_mangle]
pub unsafe extern "C" fn rt_add_texture_cached(
    ptr: *mut RtRenderer,
    path_utf8: *const c_char,
    file_size: u64,
    mtime_ticks: i64,
    host_version: u32,
    flags: i32,
) -> u32 {
    ffi_guard("rt_add_texture_cached", types::TEX_NONE, || {
        if ptr.is_null() {
            return types::TEX_NONE;
        }
        let cache = tex_cache::TexCache::global();
        if !cache.enabled() {
            return types::TEX_NONE;
        }
        let Some(stamp) = ffi_tex_stamp(path_utf8, file_size, mtime_ticks, host_version, flags)
        else {
            return types::TEX_NONE;
        };
        let r = &*ptr;
        if r.texture_table_full() {
            return types::TEX_NONE;
        }
        let Some((key, chain)) = cache.load_by_stamp(stamp.key(textures::bc_allowed(&r.ctx)))
        else {
            return types::TEX_NONE;
        };
        // every device must take the very same chain, or none does (indices stay equal across XPU devices)
        let fits = |x: &RtRenderer| textures::cached_chain_fits(&x.ctx, &key, flags, &chain.levels);
        if !fits(r) || !r.xpu_peers.iter().all(|p| fits(p)) {
            return types::TEX_NONE;
        }
        let kind = textures::TexKind::from_flags(flags);
        let cov = if !kind.normal_map && (r.omm_enabled() || r.xpu_peers.iter().any(|p| p.omm_enabled())) {
            chain.coverage.as_deref().and_then(omm::Coverage::decode)
        } else {
            None
        };
        let format = ash::vk::Format::from_raw(key.format);
        each_device(ptr, |r| {
            let idx = add_texture_or_none(
                r,
                "rt_add_texture_cached",
                key.width,
                key.height,
                |ctx| {
                    // the cached chain is the very levels the pool streams: no decode, no encode
                    let src = textures::StreamSource::Chain { format, levels: chain.levels.clone() };
                    textures::streamed_texture(ctx, key.width, key.height, src, kind, None)
                },
                |ctx| textures::GpuTexture::from_cached_chain(ctx, &key, flags, &chain.levels),
            );
            keep_coverage(r, idx, &cov)
        })
    })
}

/// Whether rt_add_texture_cached would likely hit for this file (its alias and chain file are present and this
/// device takes the chain's format), reading only the tiny alias: 1 = likely, 0 = no. For the host to skip
/// decoding such pictures ahead. Same thread rules as every other call on `ptr`.
#[no_mangle]
pub unsafe extern "C" fn rt_tex_cache_probe(
    ptr: *const RtRenderer,
    path_utf8: *const c_char,
    file_size: u64,
    mtime_ticks: i64,
    host_version: u32,
    flags: i32,
) -> i32 {
    ffi_guard("rt_tex_cache_probe", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let cache = tex_cache::TexCache::global();
        if !cache.enabled() {
            return 0;
        }
        let Some(stamp) = ffi_tex_stamp(path_utf8, file_size, mtime_ticks, host_version, flags)
        else {
            return 0;
        };
        let r = &*ptr;
        let Some(key) = cache.probe_stamp(stamp.key(textures::bc_allowed(&r.ctx))) else {
            return 0;
        };
        // format / kind / route only: the chain's shape is checked when rt_add_texture_cached loads it
        let fits = |x: &RtRenderer| textures::cached_key_fits(&x.ctx, &key, flags);
        (fits(r) && r.xpu_peers.iter().all(|p| fits(p))) as i32
    })
}

/// rt_add_texture_rgba8, plus the file stamp of the picture (as rt_add_texture_cached takes it; `flags` = `srgb`):
/// when the chain goes through the disk cache, the stamp's alias is recorded so the next load of the unchanged file
/// hits rt_add_texture_cached. A null `path_utf8` = plain rt_add_texture_rgba8.
#[no_mangle]
pub unsafe extern "C" fn rt_add_texture_rgba8_stamped(
    ptr: *mut RtRenderer,
    width: u32,
    height: u32,
    rgba: *const u8,
    srgb: i32,
    path_utf8: *const c_char,
    file_size: u64,
    mtime_ticks: i64,
    host_version: u32,
) -> u32 {
    ffi_guard("rt_add_texture_rgba8_stamped", types::TEX_NONE, || {
        if ptr.is_null() || rgba.is_null() || width == 0 || height == 0 {
            return types::TEX_NONE;
        }
        let stamp = ffi_tex_stamp(path_utf8, file_size, mtime_ticks, host_version, srgb);
        let slice = std::slice::from_raw_parts(rgba, (width as usize) * (height as usize) * 4);
        let kind = textures::TexKind::from_flags(srgb);
        let cov = coverage_rgba8(ptr, width, height, slice, kind);
        each_device(ptr, |r| {
            let alias = stamp.as_ref().map(|s| s.key(textures::bc_allowed(&r.ctx)));
            let idx = add_texture_or_none(
                r,
                "rt_add_texture_rgba8_stamped",
                width,
                height,
                |ctx| textures::streamed_texture(ctx, width, height, textures::StreamSource::Rgba8(slice), kind, alias),
                |ctx| textures::GpuTexture::from_rgba8_kind_stamped(ctx, width, height, slice, kind, alias),
            );
            keep_coverage(r, idx, &cov)
        })
    })
}

/// rt_add_texture_rgbaf, plus the file stamp (as rt_add_texture_rgba8_stamped). `flags` is hashed into the stamp
/// as given (pass the same flags to rt_add_texture_cached); the texture itself ignores bit 0 (sRGB) as
/// rt_add_texture_rgbaf does.
#[no_mangle]
pub unsafe extern "C" fn rt_add_texture_rgbaf_stamped(
    ptr: *mut RtRenderer,
    width: u32,
    height: u32,
    rgba: *const f32,
    flags: i32,
    path_utf8: *const c_char,
    file_size: u64,
    mtime_ticks: i64,
    host_version: u32,
) -> u32 {
    ffi_guard("rt_add_texture_rgbaf_stamped", types::TEX_NONE, || {
        if ptr.is_null() || rgba.is_null() || width == 0 || height == 0 {
            return types::TEX_NONE;
        }
        let stamp = ffi_tex_stamp(path_utf8, file_size, mtime_ticks, host_version, flags);
        let slice = std::slice::from_raw_parts(rgba, (width as usize) * (height as usize) * 4);
        let kind = textures::TexKind::from_flags(flags & !1);
        let cov = coverage_rgbaf(ptr, width, height, slice, kind);
        each_device(ptr, |r| {
            let alias = stamp.as_ref().map(|s| s.key(textures::bc_allowed(&r.ctx)));
            let idx = add_texture_or_none(
                r,
                "rt_add_texture_rgbaf_stamped",
                width,
                height,
                |ctx| textures::streamed_texture(ctx, width, height, textures::StreamSource::Rgbaf(slice), kind, alias),
                |ctx| textures::GpuTexture::from_rgba32f_kind_stamped(ctx, width, height, slice, kind, alias),
            );
            keep_coverage(r, idx, &cov)
        })
    })
}

/// LUNA-NEXT rank 14: the alpha coverage of a texture the host hands over with its pixels, for opacity micromaps
/// (omm.rs): only when a device builds them, never for normal maps.
unsafe fn coverage_rgba8(
    ptr: *mut RtRenderer,
    w: u32,
    h: u32,
    px: &[u8],
    kind: textures::TexKind,
) -> Option<std::sync::Arc<omm::Coverage>> {
    let r = &*ptr;
    let wanted = !kind.normal_map && (r.omm_enabled() || r.xpu_peers.iter().any(|p| p.omm_enabled()));
    if wanted { omm::Coverage::from_rgba8(w, h, px) } else { None }
}

/// coverage_rgba8 for 4-float pixels.
unsafe fn coverage_rgbaf(
    ptr: *mut RtRenderer,
    w: u32,
    h: u32,
    px: &[f32],
    kind: textures::TexKind,
) -> Option<std::sync::Arc<omm::Coverage>> {
    let r = &*ptr;
    let wanted = !kind.normal_map && (r.omm_enabled() || r.xpu_peers.iter().any(|p| p.omm_enabled()));
    if wanted { omm::Coverage::from_rgbaf(w, h, px) } else { None }
}

/// Records `cov` for the texture just added at `idx` on `r` (TEX_NONE skipped); returns `idx`.
fn keep_coverage(r: &mut RtRenderer, idx: u32, cov: &Option<std::sync::Arc<omm::Coverage>>) -> u32 {
    if let Some(c) = cov {
        r.set_texture_coverage(idx, c.clone());
    }
    idx
}

/// Adds a texture on one device (RtRenderer::add_texture_streamed_first: a big one through the sparse pool where
/// the device streams, else whole, a released slot first): its bindless index, or TEX_NONE (said on stderr) when it
/// could not be made or the table is full.
fn add_texture_or_none(
    r: &mut RtRenderer,
    what: &str,
    width: u32,
    height: u32,
    streamed: impl FnOnce(&VkContext) -> Result<textures::StreamedTexture, String>,
    whole: impl FnOnce(&VkContext) -> Result<textures::GpuTexture, String>,
) -> u32 {
    match r.add_texture_streamed_first(width, height, streamed, whole) {
        Ok(idx) => idx,
        Err(e) => {
            eprintln!("[rostrum-rt] {what} {width}x{height}: {e}");
            types::TEX_NONE
        }
    }
}

/// Frees the textures at `ids` (bindless indices from rt_add_texture_* / rt_add_light_texture that nothing references
/// any more): their GPU images and CPU copies go, each slot is reused by the next texture added, other indices never
/// move. Unknown, already freed or TEX_NONE ids are skipped. Returns how many were freed (on the primary device).
#[no_mangle]
pub unsafe extern "C" fn rt_release_textures(
    ptr: *mut RtRenderer,
    ids: *const u32,
    count: u32,
) -> u32 {
    ffi_guard("rt_release_textures", 0, || {
        if ptr.is_null() || ids.is_null() || count == 0 {
            return 0;
        }
        let v = std::slice::from_raw_parts(ids, count as usize).to_vec();
        each_device(ptr, |x| x.release_textures(&v))
    })
}

/// The dome on every device: `image` = (RGBA32F pixel bytes, their importance table bytes), built / read once for
/// all of them. 1 = set, 0 = refused (logged).
unsafe fn set_dome_all(
    ptr: *mut RtRenderer,
    width: u32,
    height: u32,
    image: Option<(&[u8], &[u8])>,
    color: [f32; 3],
    intensity: f32,
    rot_rad: f32,
    visible: i32,
) -> i32 {
    let mut result = Ok(());
    each_device(ptr, |x| {
        let r = x.set_dome_hdri_with_table(
            width,
            height,
            image,
            color,
            intensity,
            rot_rad,
            visible != 0,
        );
        if r.is_err() && result.is_ok() {
            result = r;
        }
    });
    match result {
        Ok(()) => 1,
        Err(e) => {
            eprintln!("[rostrum-rt] rt_set_dome_hdri failed: {e}");
            0
        }
    }
}

/// The dome's pixels from the FFI as a slice (None for null / empty).
unsafe fn dome_pixels<'a>(width: u32, height: u32, rgba32f: *const f32) -> Option<&'a [f32]> {
    if !rgba32f.is_null() && width > 0 && height > 0 && width != u32::MAX {
        Some(std::slice::from_raw_parts(
            rgba32f,
            (width as usize) * (height as usize) * 4,
        ))
    } else {
        None
    }
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_dome_hdri(
    ptr: *mut RtRenderer,
    width: u32,
    height: u32,
    rgba32f: *const f32,
    r_col: f32,
    g_col: f32,
    b_col: f32,
    intensity: f32,
    rot_rad: f32,
    visible: i32,
) -> i32 {
    ffi_guard("rt_set_dome_hdri", 0, || {
        rt_set_dome_hdri_stamped(
            ptr,
            width,
            height,
            rgba32f,
            r_col,
            g_col,
            b_col,
            intensity,
            rot_rad,
            visible,
            std::ptr::null(),
            0,
            0,
            0,
        )
    })
}

/// Whether rt_set_dome_hdri_cached would likely hit for this HDRI file (reads only a tiny alias file): 1 / 0.
#[no_mangle]
pub unsafe extern "C" fn rt_dome_cache_probe(
    ptr: *const RtRenderer,
    path_utf8: *const c_char,
    file_size: u64,
    mtime_ticks: i64,
    host_version: u32,
) -> i32 {
    ffi_guard("rt_dome_cache_probe", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let cache = tex_cache::TexCache::global();
        if !cache.enabled() {
            return 0;
        }
        let Some(st) = ffi_tex_stamp(path_utf8, file_size, mtime_ticks, host_version, 0) else {
            return 0;
        };
        let stamp = dome_alias::cache_stamp_key(&st.path, st.size, st.mtime, st.host_version);
        dome_alias::cache_probe(cache, stamp) as i32
    })
}

/// Fast path of an HDRI file the disk cache saw before (canonical path, size, last write time, host decoder
/// version): its pixels and importance table become the dome with no decode and no table build. 1 = the dome was
/// set (exactly as rt_set_dome_hdri with the decoded pixels would), 0 = a miss and nothing changed: decode and call
/// rt_set_dome_hdri_stamped.
#[no_mangle]
pub unsafe extern "C" fn rt_set_dome_hdri_cached(
    ptr: *mut RtRenderer,
    path_utf8: *const c_char,
    file_size: u64,
    mtime_ticks: i64,
    host_version: u32,
    r_col: f32,
    g_col: f32,
    b_col: f32,
    intensity: f32,
    rot_rad: f32,
    visible: i32,
) -> i32 {
    ffi_guard("rt_set_dome_hdri_cached", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let cache = tex_cache::TexCache::global();
        if !cache.enabled() {
            return 0;
        }
        let Some(st) = ffi_tex_stamp(path_utf8, file_size, mtime_ticks, host_version, 0) else {
            return 0;
        };
        let stamp = dome_alias::cache_stamp_key(&st.path, st.size, st.mtime, st.host_version);
        let Some(d) = dome_alias::cache_load(cache, stamp) else {
            return 0;
        };
        let image = (d.pixels.as_slice(), d.table.as_slice());
        set_dome_all(
            ptr,
            d.width,
            d.height,
            Some(image),
            [r_col, g_col, b_col],
            intensity,
            rot_rad,
            visible,
        )
    })
}

/// Names the dome picture in use (`key`: the host's own name for the file as it is now, 0 = none): when another takes
/// its place it stays on the card, for rt_set_dome_kept.
#[no_mangle]
pub unsafe extern "C" fn rt_keep_dome(ptr: *mut RtRenderer, key: u64) {
    ffi_guard("rt_keep_dome", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| x.keep_dome(key));
        }
    })
}

/// Whether the picture named `key` (rt_keep_dome) is still here, in use or kept: 1 / 0.
#[no_mangle]
pub unsafe extern "C" fn rt_dome_kept(ptr: *mut RtRenderer, key: u64) -> i32 {
    ffi_guard("rt_dome_kept", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let mut all = true;
        each_device(ptr, |x| all &= x.has_dome(key));
        all as i32
    })
}

/// The picture named `key` (rt_keep_dome) as the dome again, with no read and no upload. 1 = set, 0 = no longer kept,
/// nothing changed: set it from its file.
#[no_mangle]
pub unsafe extern "C" fn rt_set_dome_kept(
    ptr: *mut RtRenderer,
    key: u64,
    r_col: f32,
    g_col: f32,
    b_col: f32,
    intensity: f32,
    rot_rad: f32,
    visible: i32,
) -> i32 {
    ffi_guard("rt_set_dome_kept", 0, || {
        if rt_dome_kept(ptr, key) == 0 {
            return 0;
        }
        let mut done = true;
        each_device(ptr, |x| match x.set_dome_kept(key, [r_col, g_col, b_col], intensity, rot_rad, visible != 0) {
            Ok(set) => done &= set,
            Err(e) => {
                eprintln!("[rostrum-rt] rt_set_dome_kept failed: {e}");
                done = false;
            }
        });
        done as i32
    })
}

/// rt_set_dome_hdri, plus the file stamp of the HDRI (as rt_set_dome_hdri_cached takes it): the pixels and their
/// importance table go to the disk cache on a background thread, so the next cold start of the unchanged file
/// hits rt_set_dome_hdri_cached. A null `path_utf8` = plain rt_set_dome_hdri. The table is built once on up to 8
/// CPU threads and shared by every device.
#[no_mangle]
pub unsafe extern "C" fn rt_set_dome_hdri_stamped(
    ptr: *mut RtRenderer,
    width: u32,
    height: u32,
    rgba32f: *const f32,
    r_col: f32,
    g_col: f32,
    b_col: f32,
    intensity: f32,
    rot_rad: f32,
    visible: i32,
    path_utf8: *const c_char,
    file_size: u64,
    mtime_ticks: i64,
    host_version: u32,
) -> i32 {
    ffi_guard("rt_set_dome_hdri_stamped", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let color = [r_col, g_col, b_col];
        let Some(pixels) = dome_pixels(width, height, rgba32f) else {
            // no image (width 0) or keep the image (width u32::MAX): colour / intensity / rotation / visibility only
            return set_dome_all(ptr, width, height, None, color, intensity, rot_rad, visible);
        };
        // no bigger than every card here can hold beside a scene
        let (mut most_side, mut card) = (u32::MAX, u64::MAX);
        each_device(ptr, |x| {
            most_side = most_side.min(x.ctx.max_image_side);
            card = card.min(x.ctx.total_vram_bytes);
        });
        let mut smaller: Option<(u32, u32, Vec<f32>)> = None;
        for _ in 0..textures::dome_halvings(width, height, most_side, card) {
            let (w, h, px) = smaller.as_ref().map_or((width, height, pixels), |(w, h, px)| (*w, *h, px.as_slice()));
            let next = textures::half_f32(w, h, px, textures::TexKind::default());
            smaller = Some(next);
        }
        let (width, height, pixels) = smaller.as_ref().map_or((width, height, pixels), |(w, h, px)| (*w, *h, px.as_slice()));
        // built before anything is freed, so a refused size leaves the old dome in place
        let table = match dome_alias::build_dome_alias(width, height, pixels) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[rostrum-rt] rt_set_dome_hdri failed: {e}");
                return 0;
            }
        };
        let px_bytes: &[u8] = bytemuck::cast_slice(pixels);
        let tb_bytes: &[u8] = bytemuck::cast_slice(&table);
        let ok = set_dome_all(
            ptr,
            width,
            height,
            Some((px_bytes, tb_bytes)),
            color,
            intensity,
            rot_rad,
            visible,
        );
        if ok != 0 {
            if let Some(st) = ffi_tex_stamp(path_utf8, file_size, mtime_ticks, host_version, 0) {
                let cache = tex_cache::TexCache::global();
                let stamp =
                    dome_alias::cache_stamp_key(&st.path, st.size, st.mtime, st.host_version);
                if cache.enabled() && !dome_alias::cache_probe(cache, stamp) {
                    dome_alias::cache_store_in_background(
                        cache,
                        stamp,
                        width,
                        height,
                        px_bytes.to_vec(),
                        tb_bytes.to_vec(),
                    );
                }
            }
        }
        ok
    })
}

/// Whether the last frame refused (rt_render_frame, rt_render_interactive) was for want of graphics memory.
static FAILED_FOR_MEMORY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 1 = the last frame that failed needed more graphics memory than is free; 0 = another reason (on stderr).
#[no_mangle]
pub extern "C" fn rt_failed_for_memory() -> i32 {
    ffi_guard("rt_failed_for_memory", 0, || {
        FAILED_FOR_MEMORY.load(std::sync::atomic::Ordering::Relaxed) as i32
    })
}

/// The last frame's refusal in words: the engine's error and, when its device was lost, the call, its Vulkan result and
/// the card's memory then.
static LAST_REFUSAL: std::sync::Mutex<String> = std::sync::Mutex::new(String::new());

fn frame_refused(what: &str, e: &str) {
    let lost = if vk_ctx::any_device_lost() { vk_ctx::lost_why() } else { String::new() };
    let said = if lost.is_empty() { e.to_string() } else { format!("{e}: {lost}") };
    eprintln!("[rostrum-rt] {what} failed: {said}");
    FAILED_FOR_MEMORY.store(mem::out_of_memory(e), std::sync::atomic::Ordering::Relaxed);
    *LAST_REFUSAL.lock().unwrap_or_else(|p| p.into_inner()) = said;
}

/// The last frame's refusal (`frame_refused`) as UTF-8 with an ending 0, cut to `len` bytes; returns the bytes written
/// without the 0.
#[no_mangle]
pub unsafe extern "C" fn rt_last_refusal(out: *mut u8, len: u32) -> u32 {
    ffi_guard("rt_last_refusal", 0, || {
        if out.is_null() || len == 0 {
            return 0;
        }
        let said = LAST_REFUSAL.lock().unwrap_or_else(|p| p.into_inner());
        let mut n = said.len().min(len as usize - 1);
        while !said.is_char_boundary(n) {
            n -= 1;
        }
        std::ptr::copy_nonoverlapping(said.as_ptr(), out, n);
        *out.add(n) = 0;
        n as u32
    })
}



#[no_mangle]
pub unsafe extern "C" fn rt_get_frame_timings(
    ptr: *const RtRenderer,
    out: *mut crate::types::RtFrameTimings,
) -> i32 {
    ffi_guard("rt_get_frame_timings", 0, || {
        if ptr.is_null() || out.is_null() {
            return 0;
        }
        *out = (*ptr).last_timings;
        1
    })
}

/// The window opened: every kernel not on disk yet is compiled on a worker, in the order a view meets them.
#[no_mangle]
pub unsafe extern "C" fn rt_prewarm_shaders(ptr: *mut RtRenderer) {
    ffi_guard("rt_prewarm_shaders", (), || {
        if !ptr.is_null() {
            (*ptr).kernels_ahead();
        }
    })
}

/// The whole work of the program luna_kernels (kernel_helper.rs): compiles what its input asks for until that closes.
#[no_mangle]
pub unsafe extern "C" fn rt_kernel_helper(card: *const c_char, cache_key: *const c_char) -> i32 {
    ffi_guard("rt_kernel_helper", 1, || {
        if card.is_null() || cache_key.is_null() {
            return 2;
        }
        kernel_helper::serve(&CStr::from_ptr(card).to_string_lossy(), &CStr::from_ptr(cache_key).to_string_lossy())
    })
}

/// 1: the next `rt_render_interactive` is a window's: it never waits for a kernel still to compile, it refuses
/// (`rt_kernels_pending`). 0: it waits (an agent's look). `rt_render_frame` always waits.
#[no_mangle]
pub unsafe extern "C" fn rt_set_no_wait(ptr: *mut RtRenderer, on: i32) {
    ffi_guard("rt_set_no_wait", (), || {
        if !ptr.is_null() {
            (*ptr).no_wait = on != 0;
        }
    })
}

/// 1 when the last `rt_render_interactive` drew nothing (it returned 0: no error), or something simpler than it was asked
/// (1: Solid for Material), because kernels it needs are still being compiled aside: ask again.
#[no_mangle]
pub unsafe extern "C" fn rt_kernels_pending(ptr: *const RtRenderer) -> i32 {
    ffi_guard("rt_kernels_pending", 0, || i32::from(!ptr.is_null() && (*ptr).kernels_pending))
}

/// 1 when a moving Rendered view would draw nothing now: its kernels were still being compiled at the last frame, or a
/// large mesh's tree is being built (a still
/// one may be path traced meanwhile).
#[no_mangle]
pub unsafe extern "C" fn rt_moving_waits(ptr: *const RtRenderer) -> i32 {
    ffi_guard("rt_moving_waits", 0, || i32::from(!ptr.is_null() && (*ptr).moving_waits()))
}

/// 1 when a moving Rendered view can be drawn as itself now. A question for each step of a gesture after `rt_moving_waits`
/// said 1: no picture, no lights, no wait; what is on disk is read back aside for the next time.
#[no_mangle]
pub unsafe extern "C" fn rt_moving_ready(ptr: *mut RtRenderer) -> i32 {
    ffi_guard("rt_moving_ready", 1, || i32::from(ptr.is_null() || (*ptr).moving_ready()))
}

/// 1: the window still shows the last picture of the very ask that comes next (nothing asked differently since), so a still
/// Rendered view draws one only when it is better (`rt_still_refining`). 0: it needs one.
#[no_mangle]
pub unsafe extern "C" fn rt_set_picture_shown(ptr: *mut RtRenderer, on: i32) {
    ffi_guard("rt_set_picture_shown", (), || {
        if !ptr.is_null() {
            (*ptr).picture_shown = on != 0;
        }
    })
}

/// The next picture is one pane of a split view, and among its panes one shows Rendered (`rendered`), one Material or
/// another look with shadow maps (`shadows`): what those need is kept however long the others are drawn.
#[no_mangle]
pub unsafe extern "C" fn rt_set_beside(ptr: *mut RtRenderer, rendered: i32, shadows: i32) {
    ffi_guard("rt_set_beside", (), || {
        if !ptr.is_null() {
            ((*ptr).rendered_beside, (*ptr).shadows_beside) = (rendered != 0, shadows != 0);
        }
    })
}

/// The size of the window's own view, whose moving pictures may be asked for smaller: what both sizes are drawn into is
/// kept (two_sizes.rs). 0, 0: no such view, nothing is kept.
#[no_mangle]
pub unsafe extern "C" fn rt_set_view_size(ptr: *mut RtRenderer, width: u32, height: u32) {
    ffi_guard("rt_set_view_size", (), || {
        if !ptr.is_null() {
            (*ptr).set_view_size((width > 0 && height > 0).then_some((width, height)));
        }
    })
}

/// The size of the shared images kept beside the ones the last picture is in: a view keeps its import of those too, and
/// of no others. 0: none.
#[no_mangle]
pub unsafe extern "C" fn rt_kept_size(ptr: *const RtRenderer, width: *mut u32, height: *mut u32) -> i32 {
    ffi_guard("rt_kept_size", 0, || {
        if ptr.is_null() || width.is_null() || height.is_null() {
            return 0;
        }
        let Some((w, h)) = (*ptr).kept_size() else { return 0 };
        (*width, *height) = (w, h);
        1
    })
}

/// 1 when the last `rt_render_interactive` (it returned 1) drew no picture, because the one shown is as good: ask again.
#[no_mangle]
pub unsafe extern "C" fn rt_still_refining(ptr: *const RtRenderer) -> i32 {
    ffi_guard("rt_still_refining", 0, || i32::from(!ptr.is_null() && (*ptr).refining))
}

/// How far a still Rendered view is: its samples, of how many (equal once it is done). 0: it isn't being refined.
#[no_mangle]
pub unsafe extern "C" fn rt_still_progress(ptr: *const RtRenderer, samples: *mut u32, of: *mut u32) -> i32 {
    ffi_guard("rt_still_progress", 0, || {
        if ptr.is_null() || samples.is_null() || of.is_null() {
            return 0;
        }
        let Some((at, all)) = (*ptr).still_progress() else { return 0 };
        (*samples, *of) = (at, all);
        1
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_render_frame(
    ptr: *mut RtRenderer,
    width: u32,
    height: u32,
    view_col_major: *const f32,
    proj_col_major: *const f32,
    spp: u32,
    max_bounces: u32,
    denoise: i32,
    reset_accum: i32,
    out_color_rgba32f: *mut f32,
    out_depth_f32: *mut f32,
) -> i32 {
    ffi_guard("rt_render_frame", 0, || {
        if ptr.is_null() || view_col_major.is_null() || proj_col_major.is_null() {
            return 0;
        }
        let r = &mut *ptr;
        let view = Mat4::from_cols_slice(std::slice::from_raw_parts(view_col_major, 16));
        let proj = Mat4::from_cols_slice(std::slice::from_raw_parts(proj_col_major, 16));
        r.ctx.set_wait_limit(vk_ctx::FINAL_WAIT_TIMEOUT_SECS);
        r.xpu_peers.iter().for_each(|p| p.ctx.set_wait_limit(vk_ctx::FINAL_WAIT_TIMEOUT_SECS));
        // M5-A: a multi-GPU setup splits fresh final frames over every device and denoises the merged frame once
        // (the peers: other GPUs and, with `cpu`, the Vulkan CPU device; without peers the primary renders alone).
        let xpu_out = if !r.xpu_peers.is_empty() {
            match xpu_render::xpu_frame_blocker(reset_accum != 0) {
                None => Some(xpu_render::render_frame_xpu(
                    r,
                    width,
                    height,
                    view,
                    proj,
                    spp.max(1),
                    max_bounces,
                    denoise != 0,
                )),
                Some(why) => {
                    eprintln!(
                        "[rostrum-rt] XPU: this frame renders on the primary GPU only ({why})"
                    );
                    None
                }
            }
        } else {
            None
        };
        match xpu_out {
            Some(Ok((col, dep))) => {
                if !out_color_rgba32f.is_null() {
                    std::ptr::copy_nonoverlapping(col.as_ptr(), out_color_rgba32f, col.len());
                }
                if !out_depth_f32.is_null() {
                    std::ptr::copy_nonoverlapping(dep.as_ptr(), out_depth_f32, dep.len());
                }
                return 1;
            }
            Some(Err(e)) => {
                eprintln!("[rostrum-rt] XPU frame failed ({e}); rendering on the primary GPU")
            }
            None => {}
        }
        // Wave 24: a frame read back now without denoise needs no OIDN guides (renderer.rs wf_skip_guides); one that
        // reads nothing back (a motion-blur slice) may be denoised by a later call, so it keeps them
        r.wf_skip_guides = denoise == 0 && !out_color_rgba32f.is_null();
        let rendered = r.render_pathtrace(
            width,
            height,
            view,
            proj,
            spp.max(1),
            max_bounces,
            false,
            reset_accum != 0,
        );
        r.wf_skip_guides = false;
        if let Err(e) = rendered {
            frame_refused("render_pathtrace", &e);
            return 0;
        }
        if !out_color_rgba32f.is_null() || !out_depth_f32.is_null() {
            match r.readback_color_and_depth(denoise != 0) {
                Ok((col, dep)) => {
                    if !out_color_rgba32f.is_null() {
                        std::ptr::copy_nonoverlapping(col.as_ptr(), out_color_rgba32f, col.len());
                    }
                    if !out_depth_f32.is_null() {
                        std::ptr::copy_nonoverlapping(dep.as_ptr(), out_depth_f32, dep.len());
                    }
                }
                Err(e) => {
                    frame_refused("readback", &e);
                    return 0;
                }
            }
        }
        1
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_render_interactive(
    ptr: *mut RtRenderer,
    width: u32,
    height: u32,
    view_col_major: *const f32,
    proj_col_major: *const f32,
    enable_gi: i32,
    enable_svgf: i32,
    reset_history: i32,
    out_color_rgba32f: *mut f32,
    out_depth_f32: *mut f32,
) -> i32 {
    ffi_guard("rt_render_interactive", 0, || {
        if ptr.is_null() || view_col_major.is_null() || proj_col_major.is_null() {
            return 0;
        }
        let r = &mut *ptr;
        let view = Mat4::from_cols_slice(std::slice::from_raw_parts(view_col_major, 16));
        let proj = Mat4::from_cols_slice(std::slice::from_raw_parts(proj_col_major, 16));
        let direct_gl = out_color_rgba32f.is_null() && out_depth_f32.is_null();
        r.ctx.set_wait_limit(vk_ctx::GPU_WAIT_TIMEOUT_SECS);
        r.kernels_again = std::mem::take(&mut r.kernels_pending);
        if let Err(e) = r.render_interactive_ex(
            width,
            height,
            view,
            proj,
            enable_gi != 0,
            enable_svgf != 0,
            reset_history != 0,
            direct_gl,
        ) {
            if r.kernels_pending {
                return 0;
            }
            frame_refused("render_interactive", &e);
            return 0;
        }
        if !direct_gl {
            if let Err(e) = r.copy_mapped_readback(out_color_rgba32f, out_depth_f32) {
                eprintln!("[rostrum-rt] interactive readback failed: {e}");
                return 0;
            }
        }
        1
    })
}

/// The view takes the shared picture out (RtRenderer::take_shared_picture). 1 = taken: it submits its copy now, waiting on
/// sem_ready and signalling sem_taken, and says so (rt_shared_picture_copied); 0 = no sem_ready signal is out (none
/// drawn since, or already waited on), or the card stopped answering: the view must not copy (its wait would never end).
#[no_mangle]
pub unsafe extern "C" fn rt_notify_gl_done(ptr: *mut RtRenderer) -> i32 {
    ffi_guard("rt_notify_gl_done", 0, || i32::from(!ptr.is_null() && (*ptr).take_shared_picture()))
}

/// The view's copy of the picture it took is submitted: Luna's next submission waits for it on the card, not the thread
/// (RtRenderer::shared_picture_copied). 1 = noted; 0 = none was taken.
#[no_mangle]
pub unsafe extern "C" fn rt_shared_picture_copied(ptr: *mut RtRenderer) -> i32 {
    ffi_guard("rt_shared_picture_copied", 0, || i32::from(!ptr.is_null() && (*ptr).shared_picture_copied()))
}

/// The shared picture last given out was never taken by a view (its ready signal is still pending): Luna consumes
/// that signal itself, so the next shared picture may signal it again (RtRenderer::drop_shared_picture). 1 = done.
#[no_mangle]
pub unsafe extern "C" fn rt_drop_shared_picture(ptr: *mut RtRenderer) -> i32 {
    ffi_guard("rt_drop_shared_picture", 0, || {
        if ptr.is_null() {
            return 0;
        }
        match (*ptr).drop_shared_picture() {
            Ok(()) => 1,
            Err(e) => {
                eprintln!("[rostrum-rt] drop shared picture: {e}");
                0
            }
        }
    })
}

/// In the log: what is held of the scene here, and on the card by what it is for (RtRenderer::say_memory). `at`: when, a word.
#[no_mangle]
pub unsafe extern "C" fn rt_say_memory(ptr: *mut RtRenderer, at: *const c_char) {
    ffi_guard("rt_say_memory", (), || {
        if ptr.is_null() || at.is_null() {
            return;
        }
        (*ptr).say_memory(&CStr::from_ptr(at).to_string_lossy());
    })
}

/// The most RAM the streamed textures' finer levels may take; what is past it goes to a file, written aside
/// (level_store.rs). ROSTRUM_RT_STREAM_RAM_MB, when set, wins.
#[no_mangle]
pub unsafe extern "C" fn rt_set_stream_ram(ptr: *mut RtRenderer, bytes: u64) {
    ffi_guard("rt_set_stream_ram", (), || {
        if !ptr.is_null() {
            (*ptr).set_stream_ram(bytes);
        }
    })
}

/// 1 = the view shows another look than Rendered and holds what only Rendered needs: rt_rendered_left is to be asked.
#[no_mangle]
pub unsafe extern "C" fn rt_holds_rendered(ptr: *const RtRenderer) -> i32 {
    ffi_guard("rt_holds_rendered", 0, || i32::from(!ptr.is_null() && (*ptr).holds_rendered()))
}

/// The host's clock, picture or not (RtRenderer::rendered_left). 1 = ask again in a while, 0 = nothing is left to let go.
#[no_mangle]
pub unsafe extern "C" fn rt_rendered_left(ptr: *mut RtRenderer) -> i32 {
    ffi_guard("rt_rendered_left", 0, || {
        if ptr.is_null() {
            return 0;
        }
        match (*ptr).rendered_left() {
            Ok(again) => i32::from(again),
            Err(e) => {
                eprintln!("[rostrum-rt] what Rendered held: {e}");
                0
            }
        }
    })
}

/// Nobody looks at the view: what is only there to draw its next picture goes (RtRenderer::rest). 1 = done.
#[no_mangle]
pub unsafe extern "C" fn rt_rest(ptr: *mut RtRenderer) -> i32 {
    ffi_guard("rt_rest", 0, || {
        if ptr.is_null() {
            return 0;
        }
        match (*ptr).rest() {
            Ok(()) => 1,
            Err(e) => {
                eprintln!("[rostrum-rt] rest: {e}");
                0
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_wait_idle(ptr: *mut RtRenderer) {
    ffi_guard("rt_wait_idle", (), || {
        if !ptr.is_null() {
            let r = &mut *ptr;
            let _ = r.ctx.wait_async();
            let _ = r.ctx.wait_idle();
        }
    })
}

/// What a still view is traced to (`rostrum:rt:still_samples`, `still_bounces`, `still_denoise`): 128, 4 and 1 unless set.
#[no_mangle]
pub unsafe extern "C" fn rt_set_still(ptr: *mut RtRenderer, samples: u32, bounces: u32, denoise: i32) {
    ffi_guard("rt_set_still", (), || {
        if !ptr.is_null() {
            (*ptr).set_still(samples, bounces, denoise != 0);
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_idle_refine(ptr: *mut RtRenderer, enable: i32) {
    ffi_guard("rt_set_idle_refine", (), || {
        if !ptr.is_null() {
            (*ptr).idle_refine_enabled = enable != 0;
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_get_interop_handles(
    ptr: *const RtRenderer,
    out_color_handle: *mut isize,
    out_color_size: *mut u64,
    out_depth_handle: *mut isize,
    out_depth_size: *mut u64,
    out_sem_ready: *mut isize,
    out_sem_taken: *mut isize,
) -> i32 {
    ffi_guard("rt_get_interop_handles", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let Some((ch, cs, dh, ds, sr, st)) = (*ptr).interop_handles() else {
            return 0;
        };
        if !out_color_handle.is_null() {
            *out_color_handle = ch;
        }
        if !out_color_size.is_null() {
            *out_color_size = cs;
        }
        if !out_depth_handle.is_null() {
            *out_depth_handle = dh;
        }
        if !out_depth_size.is_null() {
            *out_depth_size = ds;
        }
        if !out_sem_ready.is_null() {
            *out_sem_ready = sr;
        }
        if !out_sem_taken.is_null() {
            *out_sem_taken = st;
        }
        1
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_render_flags(
    ptr: *mut RtRenderer,
    cast_shadows: i32,
    transparent_bg: i32,
) {
    ffi_guard("rt_set_render_flags", (), || {
        if ptr.is_null() {
            return;
        }
        let cs = cast_shadows != 0;
        let tb = transparent_bg != 0;
        each_device(ptr, |r| {
            if r.cast_shadows != cs || r.transparent_bg != tb {
                r.cast_shadows = cs;
                r.transparent_bg = tb;
                r.accum_index = 0;
            }
        });
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_aov_mask(ptr: *mut RtRenderer, mask: u32, light_groups: u32, material_passes: u32) {
    ffi_guard("rt_set_aov_mask", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| x.set_aov_mask(mask, light_groups, material_passes));
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_set_dome_light_group(ptr: *mut RtRenderer, lg_one_based: u32) {
    ffi_guard("rt_set_dome_light_group", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| x.set_dome_light_group(lg_one_based));
        }
    })
}

/// The picture the camera sees in place of the dome's, times `gain` (TEX_NONE: the dome's own): a lat-long texture whose
/// first row is its bottom one, turned with the dome.
#[no_mangle]
pub unsafe extern "C" fn rt_set_backdrop(ptr: *mut RtRenderer, texture: u32, gain: f32) {
    ffi_guard("rt_set_backdrop", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| x.set_backdrop(texture, gain));
        }
    })
}

/// `rostrum:rt:pixel_filter` by name (box | tent | gaussian | blackman_harris | mitchell, any case; null or unknown:
/// blackman_harris). The width stays rt_set_camera_optics' filter_width.
#[no_mangle]
pub unsafe extern "C" fn rt_set_pixel_filter(ptr: *mut RtRenderer, name: *const c_char) {
    ffi_guard("rt_set_pixel_filter", (), || {
        if ptr.is_null() {
            return;
        }
        let f = if name.is_null() {
            None
        } else {
            std::ffi::CStr::from_ptr(name)
                .to_str()
                .ok()
                .and_then(crate::renderer::pixel_filter_from_str)
        };
        let f = f.unwrap_or(crate::renderer::PIXEL_FILTER_BLACKMAN_HARRIS);
        each_device(ptr, |x| x.set_pixel_filter(f));
    })
}

/// `rostrum:rt:deep_samples` (default 0): 1 keeps up to 8 deep samples per pixel for final renders.
#[no_mangle]
pub unsafe extern "C" fn rt_set_deep_samples(ptr: *mut RtRenderer, enable: i32) {
    ffi_guard("rt_set_deep_samples", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| x.set_deep_samples(enable != 0));
        }
    })
}

/// Copies the last final render's deep samples (width x height records of 272 bytes, rostrum_rt_ffi.h
/// RtDeepPixel) into `dst` (`dst_bytes` long) and writes the size to `out_w` / `out_h`. 1 = copied, 0 = off,
/// nothing rendered, or `dst` too small.
#[no_mangle]
pub unsafe extern "C" fn rt_read_deep_samples(
    ptr: *const RtRenderer,
    dst: *mut u8,
    dst_bytes: u64,
    out_w: *mut u32,
    out_h: *mut u32,
) -> i32 {
    ffi_guard("rt_read_deep_samples", 0, || {
        if ptr.is_null() || dst.is_null() {
            return 0;
        }
        let buf = std::slice::from_raw_parts_mut(dst, dst_bytes as usize);
        match (*ptr).read_deep_samples(buf) {
            Ok((w, h)) => {
                if !out_w.is_null() {
                    *out_w = w;
                }
                if !out_h.is_null() {
                    *out_h = h;
                }
                1
            }
            Err(e) => {
                eprintln!("[rostrum-rt] rt_read_deep_samples: {e}");
                0
            }
        }
    })
}

/// Wave 24: a final render that will be denoised with OIDN is coming (call it before the scene sync): OIDN's DLL load
/// and device init start on a worker thread, joined by the first denoise. No-op when OIDN was
/// already opened.
#[no_mangle]
pub unsafe extern "C" fn rt_oidn_prewarm(ptr: *mut RtRenderer) {
    ffi_guard("rt_oidn_prewarm", (), || {
        if ptr.is_null() {
            return;
        }
        let r = &mut *ptr;
        r.prewarm_oidn();
    })
}

/// `rostrum:rt:temporal_denoise` (default 0): 1 blends each denoised final frame of a sequence with the previous
/// frames' result (motion-reprojected). The caller adds the motion and prim/material/depth AOVs to its AOV mask.
#[no_mangle]
pub unsafe extern "C" fn rt_set_temporal_denoise(ptr: *mut RtRenderer, enable: i32) {
    ffi_guard("rt_set_temporal_denoise", (), || {
        if !ptr.is_null() {
            (*ptr).set_temporal_denoise(enable != 0);
        }
    })
}

/// `rostrum:rt:path_guiding` (default 1): 0 keeps final renders unguided. Renders of < 32 spp never guide.
#[no_mangle]
pub unsafe extern "C" fn rt_set_path_guiding(ptr: *mut RtRenderer, enable: i32) {
    ffi_guard("rt_set_path_guiding", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| x.set_path_guiding(enable != 0));
        }
    })
}

/// Luna Rank 12 `rostrum:rt:spectral` (default 0): 1 runs final renders with four wavelengths per path (hero-wavelength
/// spectral transport); the interactive viewport stays RGB.
#[no_mangle]
pub unsafe extern "C" fn rt_set_spectral(ptr: *mut RtRenderer, enable: i32) {
    ffi_guard("rt_set_spectral", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| x.set_spectral(enable != 0));
        }
    })
}

/// Wave 8 `rostrum:rt:noise_threshold` / `rostrum:rt:min_samples` (Cycles' adaptive sampling): threshold <= 0 =
/// every pixel takes every sample; min_samples 0 = automatic.
#[no_mangle]
pub unsafe extern "C" fn rt_set_adaptive_sampling(
    ptr: *mut RtRenderer,
    noise_threshold: f32,
    min_samples: u32,
) {
    ffi_guard("rt_set_adaptive_sampling", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| {
                x.set_adaptive_sampling(noise_threshold, min_samples)
            });
        }
    })
}

/// `rostrum:rt:noise_seed` (0 = the same noise in every picture), `rostrum:rt:time_limit` (seconds a render may trace for,
/// 0 = no limit; it ends at a round of samples, with the picture it has) and `rostrum:rt:transparent_glass` (with a
/// see-through film: see-through behind sharp glass too).
#[no_mangle]
pub unsafe extern "C" fn rt_set_trace_options(ptr: *mut RtRenderer, noise_seed: u32, time_limit: f32, film_glass: i32) {
    ffi_guard("rt_set_trace_options", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| x.set_trace_options(noise_seed, time_limit, film_glass != 0));
        }
    })
}

/// Wave 8 `rostrum:rt:caustics` (default 1): 0 = no MNEE, no caustic photon map; smooth glass casts a transparent
/// shadow instead.
#[no_mangle]
pub unsafe extern "C" fn rt_set_caustics(ptr: *mut RtRenderer, enable: i32) {
    ffi_guard("rt_set_caustics", (), || {
        if !ptr.is_null() {
            each_device(ptr, |x| x.set_caustics(enable != 0));
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_read_aov(
    ptr: *const RtRenderer,
    aov_id: u32,
    dst: *mut f32,
    floats_per_pixel: u32,
) -> i32 {
    ffi_guard("rt_read_aov", 0, || {
        if ptr.is_null() || dst.is_null() || floats_per_pixel == 0 || floats_per_pixel > 4 {
            return 0;
        }
        let r = &*ptr;
        let Some((w, h)) = r.target_dims() else {
            return 0;
        };
        let px = (w as usize) * (h as usize);
        let out = std::slice::from_raw_parts_mut(dst, px * (floats_per_pixel as usize));
        if let Err(e) = r.read_aov(aov_id, out, floats_per_pixel as usize) {
            eprintln!("[rostrum-rt] read_aov({aov_id}) failed: {e}");
            return 0;
        }
        1
    })
}

/// The meshes that items of one shape share, all of them, by object id (rt_set_mesh `object_id`): in the id passes each of
/// their instances is an item of its own. Kept until set again.
#[no_mangle]
pub unsafe extern "C" fn rt_set_item_meshes(ptr: *mut RtRenderer, objects: *const u32, count: u32) {
    ffi_guard("rt_set_item_meshes", (), || {
        if ptr.is_null() || (objects.is_null() && count > 0) {
            return;
        }
        let of: std::collections::HashSet<u32> =
            if count == 0 { Default::default() } else { std::slice::from_raw_parts(objects, count as usize).iter().copied().collect() };
        each_device(ptr, |x| x.set_item_meshes(of.clone()));
    })
}

/// Whose each item number in the id passes is: 2 u32 an item into `out` (at most `cap` items): the object id and the
/// place among that mesh's transforms. How many there are.
#[no_mangle]
pub unsafe extern "C" fn rt_shown_items(ptr: *const RtRenderer, out: *mut u32, cap: u32) -> u32 {
    ffi_guard("rt_shown_items", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let all = (*ptr).shown_items();
        if out.is_null() {
            return all.count() as u32;
        }
        let out = std::slice::from_raw_parts_mut(out, cap as usize * 2);
        let mut n = 0;
        for (to, (object, place)) in out.chunks_exact_mut(2).zip(all) {
            to.copy_from_slice(&[object, place]);
            n += 1;
        }
        n
    })
}

// --- Luna Raster viewport (raster.rs): view modes, clay mask, pick ---

/// 1 when a Vulkan 1.3 GPU with a compute queue exists (Luna's raster viewport), with or without hardware RT.
/// `rt_engine_supports_rt` answers "can Luna path-trace".
#[no_mangle]
pub extern "C" fn rt_is_vulkan_supported() -> i32 {
    ffi_guard("rt_is_vulkan_supported", 0, || {
        if VkContext::is_vulkan_available() {
            1
        } else {
            0
        }
    })
}

/// 1 when this engine traces rays (the rendered view and final renders): hardware RT, or on a GPU without it the
/// soft kernels over a CWBVH (LUNA-NEXT rank 9; `rt_engine_trace_path` says which); 0 = raster viewport only.
#[no_mangle]
pub unsafe extern "C" fn rt_engine_supports_rt(ptr: *const RtRenderer) -> i32 {
    ffi_guard("rt_engine_supports_rt", 0, || {
        if !ptr.is_null() && (*ptr).can_trace() {
            1
        } else {
            0
        }
    })
}

/// How this engine traces rays: 1 hardware ray tracing, 2 soft (soft_rt.slang over a CWBVH built on the CPU: a GPU
/// without RT cores), 0 none (raster only). The host says it in the render's status line.
#[no_mangle]
pub unsafe extern "C" fn rt_engine_trace_path(ptr: *const RtRenderer) -> i32 {
    ffi_guard("rt_engine_trace_path", 0, || {
        if ptr.is_null() || !(*ptr).can_trace() {
            0
        } else if (*ptr).trace_path() == "hardware" {
            1
        } else {
            2
        }
    })
}

/// 1 when the live viewport can use DLSS 4.5 Ray Reconstruction on this engine's GPU (hardware RT, NVIDIA NGX made
/// here, not switched off by `ROSTRUM_RT_DLSS_RR=0`, not failed this session); 0 = SVGF + OIDN only, and the window
/// shows no AI denoise control; 2 = this Luna was built without it (dlss_rr.rs BUILT), and the window says so. The first call makes NGX's state (once); call it on the render thread.
#[no_mangle]
pub unsafe extern "C" fn rt_engine_supports_dlss_rr(ptr: *mut RtRenderer) -> i32 {
    ffi_guard("rt_engine_supports_dlss_rr", 0, || {
        if ptr.is_null() {
            return 0;
        }
        if (*ptr).supports_dlss_rr() {
            1
        } else if !dlss_rr::BUILT {
            2
        } else {
            0
        }
    })
}

/// A UDIM table (udim.rs: 1 + 25 float4s, the layout svm.slang svmSampleImage reads) for `count` (tile, texture id)
/// pairs at `tiles` (2 * count u32s), written to `out` (udim::UDIM_TABLE_FLOATS = 104 floats).
#[no_mangle]
pub unsafe extern "C" fn rt_udim_table(tiles: *const u32, count: u32, out: *mut f32) {
    ffi_guard("rt_udim_table", (), || {
        if out.is_null() {
            return;
        }
        let pairs: Vec<(u32, u32)> = if tiles.is_null() || count == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(tiles, count as usize * 2).chunks_exact(2).map(|c| (c[0], c[1])).collect()
        };
        let table = udim::udim_table(&pairs);
        std::ptr::copy_nonoverlapping(table.as_ptr(), out, table.len());
    })
}

/// A MaterialX network (mtlx.rs's lines: N / P / R / T) lowered to the Cycles nodes Luna's SVM compiler takes,
/// written as lines into `out` (NUL-terminated) when `cap` holds them. Returns the lowered text's length in bytes
/// (without the NUL): call with `cap` 0 to size the buffer, then again. A network with no MaterialX surface comes
/// back unchanged; 0 = no input.
#[no_mangle]
pub unsafe extern "C" fn rt_mtlx_lower(text: *const c_char, out: *mut c_char, cap: usize) -> usize {
    ffi_guard("rt_mtlx_lower", 0, || {
        if text.is_null() {
            return 0;
        }
        let src = String::from_utf8_lossy(CStr::from_ptr(text).to_bytes());
        let lowered = mtlx::lower(&mtlx::Graph::parse(&src)).write();
        let n = lowered.len();
        if !out.is_null() && cap > n {
            std::ptr::copy_nonoverlapping(lowered.as_ptr(), out as *mut u8, n);
            *out.add(n) = 0;
        }
        n
    })
}

/// `rostrum:rt:viewport_dlss` text (`"auto" | "quality" | "dlaa" | "native" | "off"`) -> the integer
/// rt_set_viewport_dlss takes (0 auto, 1 quality, 2 dlaa, 3 off); -1 when the text is none of them.
#[no_mangle]
pub unsafe extern "C" fn rt_viewport_dlss_from_str(text: *const c_char) -> i32 {
    ffi_guard("rt_viewport_dlss_from_str", -1, || {
        if text.is_null() {
            return -1;
        }
        match CStr::from_ptr(text)
            .to_str()
            .ok()
            .and_then(dlss_rr::ViewportDlssMode::parse)
        {
            Some(m) => m as i32,
            None => -1,
        }
    })
}

/// The live viewport's AI denoise (rt_viewport_dlss_from_str's integers; anything else = auto). Off, or a GPU
/// without DLSS-RR: SVGF + OIDN idle refine as before.
#[no_mangle]
pub unsafe extern "C" fn rt_set_viewport_dlss(ptr: *mut RtRenderer, mode: i32) {
    ffi_guard("rt_set_viewport_dlss", (), || {
        if !ptr.is_null() {
            (*ptr).set_viewport_dlss_mode(dlss_rr::ViewportDlssMode::from_i32(mode));
        }
    })
}

/// `rostrum:rt:view_mode` text -> the view-mode integer rt_set_view_mode takes (0 solid, 1 wireframe,
/// 2 material, 3 rendered); -1 when the text is no view mode.
#[no_mangle]
pub unsafe extern "C" fn rt_view_mode_from_str(text: *const c_char) -> i32 {
    ffi_guard("rt_view_mode_from_str", -1, || {
        if text.is_null() {
            return -1;
        }
        match CStr::from_ptr(text).to_str().ok().and_then(ViewMode::parse) {
            Some(m) => m as i32,
            None => -1,
        }
    })
}

/// Sets the viewport's view mode (rt_view_mode_from_str's integers; anything else = rendered). Outside
/// `rendered`, rt_render_interactive draws Luna Raster and BLAS / TLAS builds wait.
#[no_mangle]
pub unsafe extern "C" fn rt_set_view_mode(ptr: *mut RtRenderer, mode: i32) {
    ffi_guard("rt_set_view_mode", (), || {
        if !ptr.is_null() {
            (*ptr).set_view_mode(ViewMode::from_i32(mode));
        }
    })
}

/// Raster look: `flags` = raster.rs FLAG_* (1 X-ray, 2 cavity, 4 wire overlay, 16 textured, 32 single clay
/// colour); `wire_rgba` / `clay_rgb` may be null (kept).
#[no_mangle]
pub unsafe extern "C" fn rt_set_raster_options(
    ptr: *mut RtRenderer,
    flags: u32,
    xray_alpha: f32,
    wire_width_px: f32,
    cavity_strength: f32,
    rim_strength: f32,
    wire_rgba: *const f32,
    clay_rgb: *const f32,
) {
    ffi_guard("rt_set_raster_options", (), || {
        if ptr.is_null() {
            return;
        }
        let o = &mut (*ptr).raster_opts;
        o.flags = flags & crate::raster::HOST_FLAGS;
        o.xray_alpha = xray_alpha.clamp(0.0, 1.0);
        o.wire_width_px = wire_width_px.max(0.25);
        o.cavity_strength = cavity_strength.max(0.0);
        o.rim_strength = rim_strength.max(0.0);
        if !wire_rgba.is_null() {
            o.wire_color
                .copy_from_slice(std::slice::from_raw_parts(wire_rgba, 4));
        }
        if !clay_rgb.is_null() {
            o.clay_color
                .copy_from_slice(std::slice::from_raw_parts(clay_rgb, 3));
        }
    })
}

/// Luna Raster's smooth edges (the view's `taa`; renderPass rostrum:rt:raster_samples / raster_picture). `samples`
/// (1 = off; clamped to 1..=64): a picture read back (a look, a still, the processor copy) is that many frames drawn a
/// sub-pixel apart and averaged at once; the window's shared picture gathers that many over the pictures the window
/// asks of one still camera (raster.rs AccumGpu, Blender's viewport samples). `picture`: the host's count of those
/// pictures (0 the first: the mean starts over; -1 a moving camera's: one frame). A pick-only frame is one frame.
#[no_mangle]
pub unsafe extern "C" fn rt_set_raster_samples(ptr: *mut RtRenderer, samples: u32, picture: i32) {
    ffi_guard("rt_set_raster_samples", (), || {
        if ptr.is_null() {
            return;
        }
        let o = &mut (*ptr).raster_opts;
        o.samples = samples.clamp(1, crate::raster::MAX_STILL_SAMPLES);
        o.picture = picture.max(crate::raster::PICTURE_MOVING);
    })
}

/// The clipping region (the view's Alt+B, a camera's own planes; renderPass, Hydra's camera clip planes): `count` world
/// planes (at most 6), 4 floats each [a, b, c, d], a*x + b*y + c*z + d >= 0 is seen by the camera; what is cut away has no
/// depth and no pick id, and still casts its shadow. 0 or a null list = nothing cut. Kept until set again, so a pick
/// through any camera cuts as the picture does.
#[no_mangle]
pub unsafe extern "C" fn rt_set_clip_planes(ptr: *mut RtRenderer, planes: *const f32, count: u32) {
    ffi_guard("rt_set_clip_planes", (), || {
        if ptr.is_null() {
            return;
        }
        let n = if planes.is_null() { 0 } else { (count as usize).min(crate::raster::MAX_CLIP_PLANES) };
        let given = if n == 0 { &[] as &[f32] } else { std::slice::from_raw_parts(planes, n * 4) };
        let planes = crate::raster::clip_planes(given);
        each_device(ptr, |x| x.set_clip_planes(planes));
    })
}

/// Solid's MatCap (the view's Lighting › MatCap): the picture of a lit ball every surface is shaded by, a texture id
/// (rt_add_texture_*, sRGB); RT_TEX_NONE = the studio light. Kept until set again.
#[no_mangle]
pub unsafe extern "C" fn rt_set_raster_matcap(ptr: *mut RtRenderer, texture_id: u32) {
    ffi_guard("rt_set_raster_matcap", (), || {
        if !ptr.is_null() {
            (*ptr).raster_opts.matcap = texture_id.wrapping_add(1); // (none is u32::MAX: 0)
        }
    })
}

/// Raster look beyond rt_set_raster_options: material mode's dome IBL strength (1 = the path tracer's dome), hair
/// ribbons' width against the curves' own `widths` (1 = as authored), VDB proxies' bounds-grid opacity (0 = none).
#[no_mangle]
pub unsafe extern "C" fn rt_set_raster_look(
    ptr: *mut RtRenderer,
    ibl_strength: f32,
    hair_width_scale: f32,
    volume_grid_alpha: f32,
) {
    ffi_guard("rt_set_raster_look", (), || {
        if ptr.is_null() {
            return;
        }
        let o = &mut (*ptr).raster_opts;
        o.ibl_strength = ibl_strength.max(0.0);
        o.hair_width_scale = hair_width_scale.max(0.0);
        o.volume_grid_alpha = volume_grid_alpha.clamp(0.0, 1.0);
    })
}

/// Projected decals: raster material mode's deferred depth decals (against Luna's own depth) and the path
/// tracer's (decals.slang, over each surface hit before lighting). `count` decals; per decal:
/// `world_to_box_col_major` 16 floats (world -> the unit box -0.5..0.5 projecting along its -Z, column-major for
/// column vectors: a USD GfMatrix4f's own memory), `texture_ids`, `roughness_ids`, `normal_ids` (its
/// colour, roughness and normal pictures: rt_add_texture_*, RT_TEX_NONE = none, null = none has one), `opacity`
/// 0..1, `fade_deg` (the angle fade, 180 = none), `target_counts` (0 = every surface, at most 4), `targets` 4 object
/// ids each (rt_set_mesh object ids) and `multiply` (1 = Multiply blend, 0 = Mix; null = every decal Mix). `count` 0
/// clears; the same set again changes nothing. Returns 1 when applied.
#[no_mangle]
pub unsafe extern "C" fn rt_set_raster_decals(
    ptr: *mut RtRenderer,
    count: u32,
    world_to_box_col_major: *const f32,
    texture_ids: *const u32,
    opacity: *const f32,
    fade_deg: *const f32,
    target_counts: *const u32,
    targets: *const u32,
    multiply: *const u32,
    roughness_ids: *const u32,
    normal_ids: *const u32,
) -> i32 {
    ffi_guard("rt_set_raster_decals", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let n = count as usize;
        if n == 0 {
            (*ptr).set_raster_decals(Vec::new());
            return 1;
        }
        if world_to_box_col_major.is_null()
            || texture_ids.is_null()
            || opacity.is_null()
            || fade_deg.is_null()
        {
            return 0;
        }
        let mats = std::slice::from_raw_parts(world_to_box_col_major, n * 16);
        let tex = std::slice::from_raw_parts(texture_ids, n);
        let op = std::slice::from_raw_parts(opacity, n);
        let fade = std::slice::from_raw_parts(fade_deg, n);
        let tcount = if target_counts.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(target_counts, n))
        };
        let tids = if targets.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(targets, n * 4))
        };
        let blend = if multiply.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(multiply, n))
        };
        let finish = |ids: *const u32, i: usize| if ids.is_null() { crate::types::TEX_NONE } else { *ids.add(i) };
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let m = Mat4::from_cols_slice(&mats[i * 16..i * 16 + 16]);
            let k = match (tcount, tids) {
                (Some(c), Some(_)) => (c[i] as usize).min(crate::raster::MAX_DECAL_TARGETS).min(4),
                _ => 0,
            };
            let t: &[u32] = match tids {
                Some(t) => &t[i * 4..i * 4 + k],
                None => &[],
            };
            let mul = blend.map_or(false, |b| b[i] != 0);
            let pictures = [tex[i], finish(roughness_ids, i), finish(normal_ids, i)];
            out.push(crate::raster::make_decal(m, pictures, op[i], fade[i], t, mul));
        }
        (*ptr).set_raster_decals(out);
        1
    })
}
/// Per-vertex clay mask shade (`primvars:rostrumMaskShade`, 1 = unmasked) for a mesh already set, in the
/// vertex order rt_set_mesh had; `count` must equal its vertex count, or 0 / null to clear. Raster-only:
/// no BLAS / TLAS work. Returns 1 when applied.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_mask_shade(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    shade: *const f32,
    count: u32,
) -> i32 {
    ffi_guard("rt_set_mesh_mask_shade", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let v = if shade.is_null() || count == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(shade, count as usize).to_vec()
        };
        if (*ptr).set_mesh_mask_shade(mesh_id, v) {
            1
        } else {
            0
        }
    })
}

/// Pick ids + depth of the `w` x `h` region at (`x`, `y`) of the last raster frame (rows bottom-up, row 0 =
/// the image's bottom). `out_ids` gets 4 u32 per pixel: object id (rt_set_mesh `object_id` with its tag bits:
/// 0x80000000 hair, 0x40000000 shadow catcher; 0xFFFFFFFF = nothing), instance in the mesh, Hydra's face
/// (rt_set_mesh_face_map; the triangle when the mesh has no table, 0xFFFFFFFF past its end; hair: 6 x its
/// segment), triangle in the mesh. `out_depth` (may be null) gets window depth [0, 1] (1 = background).
/// Returns 1 on success.
#[no_mangle]
pub unsafe extern "C" fn rt_pick_region(
    ptr: *mut RtRenderer,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    out_ids: *mut u32,
    out_depth: *mut f32,
) -> i32 {
    ffi_guard("rt_pick_region", 0, || {
        if ptr.is_null() || out_ids.is_null() || w == 0 || h == 0 {
            return 0;
        }
        let px = (w as usize) * (h as usize);
        let ids = std::slice::from_raw_parts_mut(out_ids, px * 4);
        let mut depth_tmp: Vec<f32>;
        let depth: &mut [f32] = if out_depth.is_null() {
            depth_tmp = vec![0.0; px];
            &mut depth_tmp
        } else {
            std::slice::from_raw_parts_mut(out_depth, px)
        };
        match (*ptr).pick_region(x, y, w, h, ids, depth) {
            Ok(()) => 1,
            Err(e) => {
                eprintln!("[rostrum-rt] pick_region failed: {e}");
                0
            }
        }
    })
}

/// Hydra's face for each triangle of mesh `mesh_id` (rt_set_mesh order; `count` = its index count / 3), so
/// rt_pick_region reports Hydra faces (elementId) as Storm did. Null / 0 clears it. Call after each rt_set_mesh
/// (a new rt_set_mesh drops the old table). Returns 1 when taken.
#[no_mangle]
pub unsafe extern "C" fn rt_set_mesh_face_map(
    ptr: *mut RtRenderer,
    mesh_id: u64,
    faces: *const u32,
    count: u32,
) -> i32 {
    ffi_guard("rt_set_mesh_face_map", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let v = if faces.is_null() || count == 0 {
            Vec::new()
        } else {
            std::slice::from_raw_parts(faces, count as usize).to_vec()
        };
        if (*ptr).set_mesh_face_map(mesh_id, v) {
            1
        } else {
            0
        }
    })
}

/// Makes the pick target hold the `width` x `height` picture through `view` / `proj` (the host's GL matrices,
/// column-major): the last raster frame when it is that picture, else one pick-only raster frame (no presentation, the
/// path tracer's refinement left running). 1 = ready for rt_pick_region; 0 = refused (the live targets are exported to
/// the host's window and another size: a pick frame would resize the window's images; private targets of any size are
/// resized) or failed. The objects `hidden` (object ids as rt_set_mesh gave them, tag bits ignored: & PICK_ID_MASK) are
/// left out of the pick frame, and single items of a mesh several share (`places`: place_count x {object id, place, of},
/// every instance i of the object with i % of == place). Either count > 0 always draws a pick-only raster frame without
/// them (never reuses the last frame) and that frame is not kept for a later reuse. Each may be null when its count is 0.
#[no_mangle]
pub unsafe extern "C" fn rt_pick_prepare_hiding(
    ptr: *mut RtRenderer,
    width: u32,
    height: u32,
    view_col_major: *const f32,
    proj_col_major: *const f32,
    hidden: *const u32,
    hidden_count: u32,
    places: *const raster::HiddenPlace,
    place_count: u32,
) -> i32 {
    ffi_guard("rt_pick_prepare_hiding", 0, || {
        if ptr.is_null() || view_col_major.is_null() || proj_col_major.is_null() {
            return 0;
        }
        if hidden.is_null() && hidden_count > 0 || places.is_null() && place_count > 0 {
            return 0;
        }
        let view = Mat4::from_cols_slice(std::slice::from_raw_parts(view_col_major, 16));
        let proj = Mat4::from_cols_slice(std::slice::from_raw_parts(proj_col_major, 16));
        let ids: &[u32] = if hidden_count == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(hidden, hidden_count as usize)
        };
        let places: &[raster::HiddenPlace] = if place_count == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(places, place_count as usize)
        };
        match (*ptr).pick_prepare_hiding(width, height, view, proj, ids, places) {
            Ok(true) => 1,
            Ok(false) => 0,
            Err(e) => {
                eprintln!("[rostrum-rt] pick_prepare_hiding failed: {e}");
                0
            }
        }
    })
}

/// The items the raster views show In front (Blender's In Front): `objects` (object ids as rt_set_mesh gave them, tag
/// bits ignored) and single items of a mesh several share (`places`, as rt_pick_prepare_hiding's). Drawn before
/// everything else, shaded as ever, and picked first. Kept until set again; each may be null when its count is 0.
#[no_mangle]
pub unsafe extern "C" fn rt_set_raster_front(
    ptr: *mut RtRenderer,
    objects: *const u32,
    count: u32,
    places: *const raster::HiddenPlace,
    place_count: u32,
) {
    ffi_guard("rt_set_raster_front", (), || {
        if ptr.is_null() {
            return;
        }
        let ids: &[u32] = if objects.is_null() || count == 0 { &[] } else { std::slice::from_raw_parts(objects, count as usize) };
        let at: &[raster::HiddenPlace] =
            if places.is_null() || place_count == 0 { &[] } else { std::slice::from_raw_parts(places, place_count as usize) };
        (*ptr).set_raster_front(ids, at);
    })
}

/// The items the window outlines (outline.rs OutlineMark: objects, and single items of a mesh several share), drawn into
/// a mask with every live picture (rt_render_interactive) from the next on. Kept until set again; none = no outline.
#[no_mangle]
pub unsafe extern "C" fn rt_set_outline(ptr: *mut RtRenderer, marks: *const outline::OutlineMark, count: u32) {
    ffi_guard("rt_set_outline", (), || {
        if ptr.is_null() {
            return;
        }
        let m: &[outline::OutlineMark] =
            if marks.is_null() || count == 0 { &[] } else { std::slice::from_raw_parts(marks, count as usize) };
        (*ptr).set_outline(m);
    })
}

/// The last live picture's mask: 1 = `out_handle` / `out_size` name its memory (a shared picture: rt_get_interop_handles),
/// 2 = `out_ptr` is width x height x 2 bytes on the processor, until the next picture; 0 = the picture has no outline.
#[no_mangle]
pub unsafe extern "C" fn rt_get_outline(
    ptr: *const RtRenderer,
    out_handle: *mut isize,
    out_size: *mut u64,
    out_ptr: *mut *const u8,
) -> i32 {
    ffi_guard("rt_get_outline", 0, || {
        if ptr.is_null() || out_handle.is_null() || out_size.is_null() || out_ptr.is_null() {
            return 0;
        }
        match (*ptr).outline_out() {
            Some(outline::OutlineOut::Shared { handle, bytes }) => {
                *out_handle = handle;
                *out_size = bytes;
                1
            }
            Some(outline::OutlineOut::Host(mask)) => {
                *out_ptr = mask;
                2
            }
            None => 0,
        }
    })
}

/// World-space unit geometric normal of a picked triangle (rt_pick_region's object id, instance and triangle:
/// slots 0, 1 and 3) into `out_xyz` (3 floats), wound as the mesh is. 1 = written, 0 = no such triangle.
#[no_mangle]
pub unsafe extern "C" fn rt_pick_normal(
    ptr: *const RtRenderer,
    object_id: u32,
    instance: u32,
    triangle: u32,
    out_xyz: *mut f32,
) -> i32 {
    ffi_guard("rt_pick_normal", 0, || {
        if ptr.is_null() || out_xyz.is_null() {
            return 0;
        }
        match (*ptr).pick_normal(object_id, instance, triangle) {
            Some(n) => {
                let o = std::slice::from_raw_parts_mut(out_xyz, 3);
                o.copy_from_slice(&[n.x, n.y, n.z]);
                1
            }
            None => 0,
        }
    })
}

/// Set Shoot screen-space Line Style parameters on the renderer.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn rt_set_line_style(
    ptr: *mut RtRenderer,
    enabled: i32,
    silhouettes: i32,
    creases: i32,
    crease_angle_deg: f32,
    material_borders: i32,
    object_borders: i32,
    thickness_px: f32,
    r: f32,
    g: f32,
    b: f32,
    opacity: f32,
    depth_taper: f32,
) -> i32 {
    ffi_guard("rt_set_line_style", 0, || {
        if ptr.is_null() {
            return 0;
        }
        let style = crate::line_style::LineStyle {
            enabled: enabled != 0,
            silhouettes: silhouettes != 0,
            creases: creases != 0,
            material_borders: material_borders != 0,
            object_borders: object_borders != 0,
            crease_angle_deg,
            thickness_px,
            color: [r, g, b],
            opacity,
            depth_taper,
            ..Default::default()
        };
        each_device(ptr, |x| x.set_line_style(style.clone()));
        1
    })
}

/// Triangles for `rt_trace_rays` (ray_batch.rs), on a device of its own: `sets` sets of `counts[i]` triangles, 9 floats
/// each, one after another in `tri_verts`. Null: the card has no ray tracing, or no room for them; why goes to stderr.
#[no_mangle]
pub unsafe extern "C" fn rt_rays_create(tri_verts: *const f32, counts: *const u64, sets: u32) -> *mut ray_batch::RayBatch {
    ffi_guard("rt_rays_create", std::ptr::null_mut(), || {
        if tri_verts.is_null() || counts.is_null() || sets == 0 {
            return std::ptr::null_mut();
        }
        let counts = std::slice::from_raw_parts(counts, sets as usize);
        let verts = std::slice::from_raw_parts(tri_verts, counts.iter().sum::<u64>() as usize * 9);
        match ray_batch::RayBatch::new(verts, counts) {
            Ok(r) => Box::into_raw(Box::new(r)),
            Err(e) => {
                eprintln!("[rostrum-rt] rt_rays_create: {e}");
                std::ptr::null_mut()
            }
        }
    })
}

/// `count` rays (8 floats: origin, nearest, direction, farthest) through the triangles of `set`; a hit each into `hits`
/// (4 floats: distance, below 0 a miss; the triangle's number in its set, as bits; the weights of its second and third
/// corner). `any_hit` 1: the first triangle found, not the nearest. 1: traced; 0: the card failed, why goes to stderr.
#[no_mangle]
pub unsafe extern "C" fn rt_trace_rays(
    ptr: *mut ray_batch::RayBatch,
    set: u32,
    rays: *const f32,
    count: u32,
    any_hit: i32,
    hits: *mut f32,
) -> i32 {
    ffi_guard("rt_trace_rays", 0, || {
        if ptr.is_null() || rays.is_null() || hits.is_null() {
            return 0;
        }
        let rays = std::slice::from_raw_parts(rays, count as usize * ray_batch::RAY);
        let hits = std::slice::from_raw_parts_mut(hits, count as usize * ray_batch::HIT);
        match (*ptr).trace(set as usize, rays, any_hit != 0, hits) {
            Ok(()) => 1,
            Err(e) => {
                eprintln!("[rostrum-rt] rt_trace_rays: {e}");
                0
            }
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn rt_rays_destroy(ptr: *mut ray_batch::RayBatch) {
    ffi_guard("rt_rays_destroy", (), || {
        if !ptr.is_null() {
            drop(Box::from_raw(ptr));
        }
    })
}
