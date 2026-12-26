#pragma once
#include <cstddef>
#include <cstdint>

extern "C" {

static constexpr uint32_t RT_TEX_NONE = 0xFFFFFFFFu;
static constexpr uint32_t RT_LIGHT_RECT = 0u;
static constexpr uint32_t RT_LIGHT_DISK = 1u;
static constexpr uint32_t RT_LIGHT_SPHERE = 2u;
static constexpr uint32_t RT_LIGHT_SPOT = 3u;
static constexpr uint32_t RT_LIGHT_DISTANT = 4u;

// One mesh vertex as the engine stores it on the GPU (engine/src/types.rs GpuVertex): 32 bytes, shared by every
// triangle that indexes it. Fill it with RtPackGpuVertex (scene.h) from an RtHostVertex.
//   pos              object-space position
//   normalOct        unit normal, octahedral snorm16 x2 (x low 16 bits, y high 16 bits)
//   uv0              primary UV (`st`), full f32
//   tangentOctSign   unit tangent, octahedral snorm16 x2; bit 0 set = bitangent sign -1 (mirrored UVs)
//   colorRgba8       vertex displayColor, R low byte; RGB sRGB-encoded, A linear; 0xFFFFFFFF when unauthored
struct RtGpuVertex {
    float pos[3];
    uint32_t normalOct;
    float uv0[2];
    uint32_t tangentOctSign;
    uint32_t colorRgba8;
};
static_assert(sizeof(RtGpuVertex) == 32, "RtGpuVertex must match the engine's 32-byte GpuVertex");
static constexpr uint32_t RT_VERTEX_COLOR_NONE = 0xFFFFFFFFu;

// Ray visibility: the 8-bit TLAS instance mask (rt_set_mesh flag RT_MESH_RAYMASK8, mask in bits 16..23 of `opaque`).
// Each ray traces with the bit of its kind; RT_RAY_HOLDOUT is a marker (a holdout keeps RT_RAY_CAMERA so primary
// rays hit it and cut a transparent hole; flag RT_MESH_HOLDOUT tags its object id for the shaders).
static constexpr uint32_t RT_RAY_CAMERA = 0x01u;
static constexpr uint32_t RT_RAY_SHADOW = 0x02u;
static constexpr uint32_t RT_RAY_DIFFUSE = 0x04u;
static constexpr uint32_t RT_RAY_GLOSSY = 0x08u;
static constexpr uint32_t RT_RAY_TRANSMISSION = 0x10u;
static constexpr uint32_t RT_RAY_VOLUME = 0x20u;
static constexpr uint32_t RT_RAY_HOLDOUT = 0x40u;
static constexpr uint32_t RT_RAY_ALL = 0x3Fu;

struct RtGpuMaterial {
    float base_color_alpha[4];
    float rough_metal_ior_spec[4];
    float emission_strength[4];
    float coat_params[4];
    float coat_tint_subsurf[4];
    float sheen_params[4];
    float sheen_tint_aniso[4];
    float subsurf_color_radius[4];
    uint32_t tex_ids0[4];
    uint32_t tex_ids1[4];
    float proc_color_b[4];
    float proc_color_c[4];
    float proc_params[4];
    float proc_bump2[4];
    uint32_t svm_span[4];
    float sss_aniso_hair[4];
    // --- Luna v3 M3 look-dev (engine types.rs GpuMaterial; values from prims.h RtMaterialLookDev) ---
    float spec_tint_sss_g[4];  // rgb = specular tint (1 = none), w = subsurface anisotropy g [-0.9, 0.9] (0 default)
    float sigma_a[4];          // rgb = Beer-Lambert sigma_a per scene unit inside a solid dielectric (0 = off), w = 0
    float coat_bump[4];        // x = coat normal strength, y = coat bump distance, z = 1 inverted, w = diffuse roughness [0, 1]
    uint32_t tex_ids2[4];      // x = specular tint tex, y = coat normal tex, z = RT_MAT2_* flags, bits 8..19 the glow's light group, w = fused bump reg + 1
    uint32_t udim_tables[4];   // UDIM tile tables (svm data float4 offset + 1, 0 = none): x opacity, y spec tint, z coat normal, w base colour
    float coat_extra[4];       // OpenPBR: x = coat_darkening [0, 1] (1 = full, the default), y = coat_roughness_anisotropy,
                               // z = translucency [0, 1] (Translucent BSDF's share of the diffuse lobe), w = its colour
                               // packed (rt_pack_translucent_color: 0x3F | r8 | g8 | b8, a normal float's bits)
    float sigma_s[4];          // rgb = scattering coefficient inside a solid dielectric per scene unit (0 = clear), w = HG g
};
static_assert(sizeof(RtGpuMaterial) == 368, "RtGpuMaterial must match the engine's GpuMaterial");
static constexpr uint32_t RT_MAT2_FULL_INDIRECT_DETAIL = 1u;
static constexpr uint32_t RT_MAT2_COAT_NORMAL_MAP = 2u;   // coat normal kind (bits 1..2): tangent-space normal map
static constexpr uint32_t RT_MAT2_COAT_BUMP_HEIGHT = 4u;  // coat normal kind: height bump
static constexpr uint32_t RT_MAT2_BASE_COLOR_WIRED = 16u; // base colour explicitly driven (texture/proc/SVM/melanin)
static constexpr uint32_t RT_MAT2_COPY_TINT = 32u;        // a copy's own colour lies over the base colour (rt_set_mesh_tints)

struct RtGpuVolume {
    float bbox_min_dens[4];
    float bbox_max_maxext[4];
    float color_aniso[4];
    float emit_color_str[4];
    uint32_t dims_offset[4];
    float heat[4];  // kK one unit of the light's grid is (1: kK, or no temperature), kK^4 a full flame adds (0: none), its
                    // receiver set (light linking, 1..63; 0: named by no linked light), 0
};
static_assert(sizeof(RtGpuVolume) == 96, "RtGpuVolume must match the engine's GpuVolume");

// Whole NanoVDB grids and where they lie in the engine's stream (rt_set_nanovdb_parts)
struct RtNvdbPart {
    const uint8_t* bytes;
    uint64_t num_bytes;
    uint64_t at;
};

struct RtSvmNode {
    uint32_t op[4];
    float p0[4];
    float p1[4];
};

struct RtGpuLight {
    float pos_type[4];
    float dir_intensity[4];
    float color_area[4];
    float tangent_width[4];
    float bitangent_height[4];
    float extra[4];
    // --- Luna v3 M3 (engine types.rs GpuLight) ---
    uint32_t link[4];       // [0..1] light-link mask lo / hi (0 = lights every item), [2..3] shadow-link mask (0 = all block)
    uint32_t tex_ies[4];    // [0] texture (RT_TEX_NONE), [1] engine-owned (0), [2] IES profile texture, [3] RT_LIGHTF_*
    float ies_params[4];    // [0] IES multiplier (1 / mean when normalised, else 1), [1] IES angle scale, [2] colour
                            // temperature in K (0 = none; the spectral kernels emit Planck's law), [3] a sun's limb darkening
};
static_assert(sizeof(RtGpuLight) == 144, "RtGpuLight must match the engine's GpuLight");
static constexpr uint32_t RT_LIGHTF_GOBO = 1u;  // tex_ies[0] is a gobo projected through a spot's cone
static constexpr uint32_t RT_LIGHTF_HIDE_CAMERA = 2u;  // shape not seen by camera rays (visibleInPrimaryRay false; a sun: unless true)
static constexpr uint32_t RT_LIGHTF_HIDE_GLOSSY = 4u;  // shape not seen in glossy / mirror reflections (no card)

// One light portal (12 floats): centre, unit +X / +Y axes, width / height along them. The interior is the side the
// portal's -Z faces (UsdLux rect convention). Portals guide dome sampling at bounces 0 and 1; they never emit.
struct RtGpuPortal {
    float center[3];
    float ex[3];
    float ey[3];
    float width;
    float height;
    float pad;
};
static_assert(sizeof(RtGpuPortal) == 48, "RtGpuPortal must match the engine's GpuPortal");

struct RtRenderer;

// trace 0: an engine that only draws (Luna Raster), on a device without ray tracing where the GPU has it (145 MB less)
RtRenderer* rt_engine_create(int32_t export_win32, int32_t trace);
void rt_engine_destroy(RtRenderer* ptr);
// The engine core luna_warm.cpp made ahead of time on its worker (rt_engine_park), or null when none of that kind
// (`trace`, as rt_engine_create's) is kept: the render pass takes it instead of starting a second Vulkan device
void rt_engine_park(RtRenderer* ptr);
RtRenderer* rt_engine_take(int32_t trace);
int32_t rt_engine_device_uuids(const RtRenderer* ptr, uint8_t* out_dev_uuid, uint8_t* out_drv_uuid);
// 1 while a Luna GPU device of this process that stopped answering is held (a GPU wait passed its 10 s limit, or the driver said
// device lost): every later call on it fails at once, and the live view lets its engine go and makes a new one. 0 otherwise.
int32_t rt_device_lost();
// The most of the card this process may hold (bytes) beside what other programs hold there; 0 = not known. The driver's own
// budget does not count other programs.
void rt_set_card_room(uint64_t bytes);

// 1 = taken as told; 0 = with RT_MESH_KEEP_CURVES, it has no strands to keep: they must be sent.
// `given` with `give_back`: vertices and indices are the engine's from here on, read where they lie and never changed, until
// give_back(given) says it is done with them (once, from any thread, before this returns if it took nothing). Null: copied.
int32_t rt_set_mesh(
    RtRenderer* ptr,
    uint64_t mesh_id,
    const RtGpuVertex* vertices,
    uint32_t vertex_count,
    const uint32_t* indices,
    uint32_t index_count,
    uint32_t material_id,
    uint32_t object_id,
    float display_r,
    float display_g,
    float display_b,
    int32_t opaque,
    const float* transforms_col_major_f32,
    uint32_t transform_count,
    void* given,
    void (*give_back)(void*)
);
// A clay to be sent in shares: rt_set_mesh of a mesh this large with nothing in it yet (every triangle three times vertex
// 0), box = lo xyz, hi xyz round all that will come. rt_patch_mesh fills it, from the next frame on. 0 = not here (no ray
// tracing, several cards): send it whole.
int32_t rt_set_mesh_blank(
    RtRenderer* ptr,
    uint64_t mesh_id,
    uint32_t vertex_count,
    uint32_t index_count,
    const float* box,
    uint32_t material_id,
    uint32_t object_id,
    const float* display_rgb,
    int32_t opaque,
    const float* transforms_col_major_f32,
    uint32_t transform_count
);
// What rt_set_mesh says of a mesh beside its triangles, for one the engine has: another material, class, colour or places.
// All else that was sent for it stays. 0 = no such mesh: it must be sent.
int32_t rt_set_mesh_look(
    RtRenderer* ptr,
    uint64_t mesh_id,
    uint32_t material_id,
    uint32_t object_id,
    float display_r,
    float display_g,
    float display_b,
    int32_t opaque,
    const float* transforms_col_major_f32,
    uint32_t transform_count
);
int32_t rt_set_mesh_transforms(
    RtRenderer* ptr,
    uint64_t mesh_id,
    const float* transforms_col_major_f32,
    uint32_t transform_count
);
// Points the host moves (engine/src/moved.rs): new places and normals for vertices of a mesh already set, written where it
// lies ahead of the next frame, its BLAS refitted in place. at = count vertices of the mesh, each once, or null: all of them,
// in order, and their tangents are worked out again. words = x, y, z, RtGpuVertex::normalOct, and with uvs u and v, a vertex.
// All else of the mesh stays. 1 = taken; 0 = nothing changed: call rt_set_mesh.
int32_t rt_move_mesh_verts(RtRenderer* ptr, uint64_t mesh_id, const uint32_t* at, const uint32_t* words, uint32_t count, int32_t uvs);
// A clay's dab (engine/src/clay_mesh.rs): runs [first, count] of vertices and of indices of a mesh already set, its size
// kept; shade = one a vertex sent, or null. Copied ahead of the next frame, nothing waits; a turned triangle builds that
// one BLAS again when the path tracer next traces. 1 = taken; 0 = nothing changed: call rt_set_mesh.
int32_t rt_patch_mesh(
    RtRenderer* ptr,
    uint64_t mesh_id,
    const uint32_t* vruns,
    uint32_t vrun_count,
    const RtGpuVertex* vertices,
    uint32_t vertex_count,
    const uint32_t* iruns,
    uint32_t irun_count,
    const uint32_t* indices,
    uint32_t index_count,
    const float* shade
);
// A clay's stroke on the card (engine/src/clay_card.rs). The core lists what the stroke does; it runs in a command buffer
// ahead of the next frame, nothing waits, and the bricks it leaves are drawn in the clay's own range of its mesh.
enum RtClayOpKind : uint32_t {
    RT_CLAY_MAKE = 0,     // buffer `id` of `bytes`; an id is given once
    RT_CLAY_FREE = 1,
    RT_CLAY_WRITE = 2,    // `bytes` of the data from `data` on, into `id` at `at` (words)
    RT_CLAY_READ = 3,     // parts of `id`, as the lines before leave them, for the host: the data's `bytes` from `data` on list
                          // them, two uint32 each (offset, length: words); `groups`: the ticket, one the process has once
    RT_CLAY_DAB = 4,      // the kernels core/shaders/sculpt/*.comp: `groups` workgroups over `bind`, push constants
    RT_CLAY_COMMIT = 5,   // `bytes` of the data from `data` on
    RT_CLAY_EXTRACT = 6,
    RT_CLAY_LEVEL = 7,
    RT_CLAY_PLANE = 8,
    RT_CLAY_PLANE_SUM = 9,
    RT_CLAY_RISE = 10,
};
static constexpr uint32_t RT_CLAY_BINDINGS = 9u;
struct RtClayOp {
    uint32_t kind;
    uint32_t id;
    uint32_t bind[RT_CLAY_BINDINGS];  // 0: no buffer there
    uint32_t groups;
    uint64_t at, bytes, data;
};
static_assert(sizeof(RtClayOp) == 72, "RtClayOp must match the engine's ClayOp");
struct RtClayDraw {
    uint32_t mesh, list, bricks;                 // the slots of meshes, the slots drawn (uint32 each); 0 bricks: the stroke is over
    uint32_t v_first, v_room, t_first, t_room;   // the range: the mesh's own vertices and triangles
    float lo[3], hi[3];                          // round what is drawn
};
static_assert(sizeof(RtClayDraw) == 52, "RtClayDraw must match the engine's ClayDraw");
// 1 = strokes can run on this renderer's card: its free bytes, the largest buffer it takes, a dispatch's workgroups
int32_t rt_clay_card(RtRenderer* ptr, uint64_t* free_bytes, uint64_t* most_buffer, uint32_t* most_groups);
// 1 = the kernels of rt_clay_run and rt_clay_move are made (aside, from the first rt_clay_card on). Any thread; nothing waits:
// till then both say 0
int32_t rt_clay_kernels();
// 1 = taken; 0 = it can't be shown so
int32_t rt_clay_run(
    RtRenderer* ptr,
    uint64_t mesh_id,
    const RtClayOp* ops,
    uint32_t op_count,
    const uint8_t* data,
    uint64_t data_bytes,
    const RtClayDraw* draw
);
// The next lines run now, not ahead of the next frame: what they read back is waited for. What is drawn comes with the next
// rt_clay_run. From the thread that draws. 1 = they run; 0 = they can't, and what they were to read is lost
int32_t rt_clay_run_now(RtRenderer* ptr, uint64_t mesh_id, const RtClayOp* ops, uint32_t op_count, const uint8_t* data, uint64_t data_bytes);
// 1 = the last stroke couldn't be shown whole (known a frame or two after it ran). `used`: the vertices and triangles its
// bricks have (0, 0 till a picture of them is done); more than the range's: some weren't drawn, and it is to grow
int32_t rt_clay_refused(RtRenderer* ptr, uint64_t mesh_id, uint32_t used[2]);
// A clay's free part dragged: the engine draws the clay as it was sent with each vertex moved by `by` as far as its weight
// lets it, from the next frame on; a move sends this and nothing else
struct RtClayMove {
    uint64_t key;                 // each drag has its own; 0: the drag is over, and what it moved comes by rt_patch_mesh
    uint32_t first, count;        // the mesh's vertices that may move
    float by[12];                 // three rows: a turn or scale, and what is added
    float lo[3], hi[3];           // round what is drawn
};
static_assert(sizeof(RtClayMove) == 88, "RtClayMove must match the engine's ClayMove");
// `weight`: `count` of them, 65535 = all the way; `truns`: pairs (first, count) of the triangles on those vertices. Both are
// read at a key's first move, before which the mesh is as it is at rest. 1 = taken; 0 = the host sends the vertices moved
int32_t rt_clay_move(
    RtRenderer* ptr,
    uint64_t mesh_id,
    const RtClayMove* move,
    const uint16_t* weight,
    const uint32_t* truns,
    uint32_t trun_count
);
// What an RT_CLAY_READ line asked for: `bytes`, all its parts one after another. From any thread, whatever the engine does.
// 1 = put in `out`; 0 = not yet, after `wait_ms` (its line runs ahead of the next frame drawn, a pick's too, or by rt_clay_run_now); -1 = never: the
// stroke was refused or over before the line ran, or the card was lost. The ticket is used up by 1 and by -1. A null `out`:
// nobody asks for it any more. It holds past the stroke's end and the engine's
int32_t rt_clay_read(uint32_t ticket, uint8_t* out, uint64_t bytes, uint32_t wait_ms);
// Sculpt was left: what the card kept for the next stroke is let go, nothing waited for. 1: some is still read, the next
// picture lets go of it. From the thread that draws
int32_t rt_clay_rest(RtRenderer* ptr);
// These lines are handed to no engine: what they were to read back is lost
void rt_clay_lose(const RtClayOp* ops, uint32_t op_count);
// The next picture is one time t (0..1) of an open shutter: the meshes that change shape (rt_set_mesh_deform_motion) are
// drawn as they are then, and what its watch is told is the share `share` of the render from `from` on. The host places
// everything else for that time. t < 0: no longer (0, 1: the whole render); the meshes lie as they were sent.
void rt_set_slice(RtRenderer* ptr, float t, float from, float share);
// LUNA-NEXT rank 6: the whole render's samples per pixel while the host renders it as accumulated slices (0 = none):
// each slice chooses light split and path guiding as that render; the slices share one guide table.
void rt_set_render_samples(RtRenderer* ptr, uint32_t spp);
// The next path-traced picture read back is the last of its render (1): what it was traced with goes before it is denoised,
// and the denoiser after it. 0: another follows at once, or it is the live view's.
void rt_set_render_ends(RtRenderer* ptr, int32_t ends);
// LUNA-NEXT rank 6: deformation blur. A mesh's vertex positions (and optional normals when non-null) (xyz, object
// space, rt_set_mesh order, `count` = its vertex count) at shutter open and close; a picture at a time between (rt_set_slice) lerps them (and
// normalises normals when given, else keeps current normals) and refits its BLAS. null / 0 clears.
int32_t rt_set_mesh_deform_motion(
    RtRenderer* ptr,
    uint64_t mesh_id,
    const float* p0,
    const float* p1,
    const float* n0,
    const float* n1,
    uint32_t count
);
// rt_set_mesh `opaque` flags (bit 0 = opaque; 0x200 hair, 0x400 shadow catcher)
static constexpr int32_t RT_MESH_RAYMASK8 = 0x1000;  // bits 16..23 hold the 8-bit ray mask (RT_RAY_*)
static constexpr int32_t RT_MESH_HOLDOUT = 0x2000;   // rostrumMatte = 1: object id tagged RT_PICK_TAG_HOLDOUT
static constexpr int32_t RT_MESH_PRIM_COLOR = 0x4000; // curves/points with per-prim/point colour (INST_FLAG_PRIM_COLOR)
static constexpr int32_t RT_MESH_KEEP_CURVES = 0x8000; // the strands it has and the pose they lie in stay
// Generic custom primvar domains for rt_set_mesh_primvars (common.slang sampleMeshAttribute)
static constexpr uint32_t RT_PRIMVAR_CONSTANT = 0u;      // 1 float4
static constexpr uint32_t RT_PRIMVAR_VERTEX = 1u;        // 1 float4 per welded vertex (gVertices order)
static constexpr uint32_t RT_PRIMVAR_TRIANGLE = 2u;      // 1 float4 per triangle (primIdx order)
static constexpr uint32_t RT_PRIMVAR_CURVE_VERTEX = 3u;  // along each strand with a segment, one after the
// other: a value at every segment's start, then one at the strand's end; `components` floats each, back to back
static constexpr uint32_t RT_PRIMVAR_CURVE_UNIFORM = 4u; // 1 value per strand with a segment, `components` floats
typedef struct RtMeshPrimvarDesc {
    uint32_t hash_lo;
    uint32_t hash_hi;
    uint32_t domain;
    uint32_t components;
    uint32_t data_offset;
    uint32_t data_count;
} RtMeshPrimvarDesc;
static_assert(sizeof(RtMeshPrimvarDesc) == 24, "RtMeshPrimvarDesc must match engine types.rs");
// Arbitrary per-mesh / per-curve primvars read by Attribute nodes (FNV-1a-64 hash of name). Call after rt_set_mesh;
// null / 0 clears. 1 = taken.
int32_t rt_set_mesh_primvars(
    RtRenderer* ptr,
    uint64_t mesh_id,
    const RtMeshPrimvarDesc* descs,
    uint32_t desc_count,
    const float* data_f4,
    uint32_t data_f4_count
);
// The secondary UV set (`st1` / `uv1` / `UVMap.001`) of a mesh already set: 2 floats per vertex, count = its vertex
// count (rt_set_mesh order); null / 0 clears (a mesh without one costs no memory). Call after each rt_set_mesh.
// 1 = taken.
int32_t rt_set_mesh_uv1(RtRenderer* ptr, uint64_t mesh_id, const float* uv1, uint32_t count);
// LUNA-NEXT rank 5: a hair mesh's strands, packed as the engine keeps them out of analytic segments (scene.h
// RtCurveSegment, 80 bytes each). `cut` gives part `part` (0 .. parts - 1) of them: where they are and, returned, how many;
// whole strands, numbered from the part's first, which stay there until the same thread asks for another part. Several
// threads ask at once, each for a part at a time: a coat's segments are never there together. It must not throw. On any
// thread, and with no engine there yet. Null: no segments. rt_drop_curves lets the strands go (what a mesh was given stays).
typedef uint32_t (*RtCutCurves)(void* from, uint32_t part, const void** segments);
void* rt_pack_curves(void* from, uint32_t parts, RtCutCurves cut);
// Gives them to a mesh, once or more: after its rt_set_mesh (which clears them, but with RT_MESH_KEEP_CURVES, and may then
// have 0 vertices and indices); the path tracer traces them, the raster view draws them as ribbons. Also without a new
// rt_set_mesh, for strands that only moved: the mesh's primvars, links and material stay. 1 = taken.
int32_t rt_set_mesh_curves(RtRenderer* ptr, uint64_t mesh_id, const void* packed);
void rt_drop_curves(void* packed);
// Hair on skin that moves: the strands of `mesh_id`, sent at rest (rt_set_mesh_curves), laid on their skin as it is now on
// the card. `of` / `by`: each strand's three skin points and their weights; `rest`: each skin point at rest (3 floats);
// `turns`: its turn from rest and its place now (12 floats: a row and a coordinate, x 3); `bounds`: min and max round the
// strands. `key` names `of`, `by` and `rest`: the same key again and they are not read. All go to the card. `turns` null: the
// strands as sent. A new rt_set_mesh or rt_set_mesh_curves ends it. 1 = taken, 0 = no strands, or not as many.
int32_t rt_set_mesh_ride(RtRenderer* ptr, uint64_t mesh_id, uint64_t key, const uint32_t* of, const float* by, uint32_t strands,
                         const float* rest, const float* turns, uint32_t places, const float* bounds);
// The same for strands on a mesh the engine bends itself (rt_set_rig below): the rig's points say where the skin is at each
// pose, and the strands are laid with it; only `bounds` changes with a pose. `skin` (skin_words 4-byte words): each of the
// `places` skin points' point of the rig; where its triangles start (places + 1) and its neighbours (places + 1); its frame
// at rest (9 floats); each triangle's other two corners; each neighbour and how far it lies along the rest's tangent (float).
// `skin_key` names it and `rest`: every coat on the rig with the same number shares one table on the card, read for the first
// of them alone. `key` names `of` and `by`. Everything goes to the card in the call. The rig gone, or another set as `rig`:
// the ride ends. 1 = taken, 2 = `skin` is null and the table isn't there yet: nothing done, call again with it.
int32_t rt_set_mesh_ride_on(RtRenderer* ptr, uint64_t mesh_id, uint64_t key, const uint32_t* of, const float* by, uint32_t strands,
                            const float* rest, uint32_t places, uint64_t rig, uint64_t skin_key, const uint32_t* skin, uint32_t skin_words,
                            const float* bounds);
// Points, edges or faces of a mesh dragged, moved on the card (engine grab.rs Patch): the touched part of the mesh in one
// block of 4-byte words, list after list (core grab.h CardGrab). `corner`: which of the host's `corners` each vertex stands
// for (count = its vertex count); flipped: as rt_set_mesh_rig. The same `key` again reads nothing. `desc` null: the drag
// ends, the mesh is drawn as it was sent. rt_set_mesh ends it too, and rt_move_mesh_verts of the whole mesh, which then
// writes only what the card has elsewhere. 1 = held, 2 = none of its vertices moves, 0 = the host moves the points.
typedef struct RtGrabDesc {
    uint64_t key;
    uint32_t corners, points, holds, faces, face_corners, ring, rows, sides, flags, pad;  // flags: 1 smooth, 2 its rows' UVs
    const uint32_t* words;
    uint64_t word_count;
} RtGrabDesc;
static_assert(sizeof(RtGrabDesc) == 64, "RtGrabDesc must match engine lib.rs");
int32_t rt_set_mesh_grab(RtRenderer* ptr, uint64_t mesh_id, const RtGrabDesc* desc, const uint32_t* corner, uint32_t count,
                         int32_t flipped);
// A move of the drag, laid with the next frame: 12 floats a side (three rows: what the map adds to a point from the side's
// pivot, and the move). `bounds`: min and max round the mesh's points. Copied. 1 = taken.
int32_t rt_set_grab_step(RtRenderer* ptr, uint64_t mesh_id, const float* by, uint32_t sides, const float* bounds);
// What a mesh wears a corner, slid on the card with a drag's amount (engine slide.rs): `rows` of the host's `corners`, and
// for each of `names` (rt_set_mesh_primvars' hash; 0: the second UV set) 2 float4 a row: its value at the press, what a unit
// adds. `corner`: as rt_set_mesh_grab's. The same `key` again reads nothing. `rows` null: over, they go back to the press;
// rt_set_mesh, rt_set_mesh_uv1 and rt_set_mesh_primvars end it too. 1 = taken, 0 = the host slides them.
int32_t rt_set_mesh_slide(RtRenderer* ptr, uint64_t mesh_id, uint64_t key, uint32_t corners, const uint32_t* rows, uint32_t row_count,
                          const uint64_t* names, uint32_t name_count, const float* values, const uint32_t* corner, uint32_t count);
// How far that drag is now, laid with the next frame. 1 = taken, 0 = nothing of the mesh slides.
int32_t rt_set_slide_step(RtRenderer* ptr, uint64_t mesh_id, float far);
// A skinned mesh's rig, held on the card: the points at rest, their weights, correctives, Delta Mush's neighbours and the
// jiggle's springs in one block of 4-byte words; `lists`: where each binding of core shaders/deform/deform_common.slang lies
// in it (its first word, how many). flags: RT_RIG_*, and shifted by RT_RIG_FACES how many of the shapes, the last ones, are
// the mesh's face shapes, mixed in before its bones and before Delta Mush looks at it. (engine deform_gpu.rs RigDesc)
#define RT_RIG_SLOTS 25
#define RT_RIG_SHAPES 1u
#define RT_RIG_NORMALS 2u
#define RT_RIG_FACE_NORMALS 16u
#define RT_RIG_JIGGLE 32u
#define RT_RIG_FACES 16
typedef struct RtRigDesc {
    uint64_t key;
    uint32_t points, influences, joints, shapes, capsules, flags, mush_iterations, substeps;
    float mush_step, mush_amount, h, gravity[3];
    const uint32_t* words;
    uint64_t word_count;
    uint32_t lists[RT_RIG_SLOTS][2];
} RtRigDesc;
static_assert(sizeof(RtRigDesc) == 280, "RtRigDesc must match engine lib.rs");
// One frame of a rig: 16 floats a joint (core skin.h DeformJoint), a weight a shape, 8 floats a capsule. flags: the
// springs start at rest on it; they go back to where they were before the last step first (the same frame posed again); the
// pose is the last one's on other points at rest, and no time passes.
#define RT_RIG_STEP_START 1u
#define RT_RIG_STEP_AGAIN 2u
#define RT_RIG_STEP_HOLD 4u
typedef struct RtRigStep {
    uint32_t flags, capsule_count;
    const float *palette, *shapes, *capsules;
} RtRigStep;
static_assert(sizeof(RtRigStep) == 32, "RtRigStep must match engine lib.rs");
// `rig`: the host's number for it, 1 up. The same `key` again reads nothing. 1 = held; 0 = this card can't: the host bends
// the mesh. `desc` null: the rig goes; its meshes stay as they were last bent until rt_set_mesh sends them again.
int32_t rt_set_rig(RtRenderer* ptr, uint64_t rig, const RtRigDesc* desc);
// `mesh_id` is drawn from the rig's points: `point`, one a vertex (count = its vertex count). rig 0: it comes off (as
// above). A new rt_set_mesh ends it. 1 = taken.
int32_t rt_set_mesh_rig(RtRenderer* ptr, uint64_t mesh_id, uint64_t rig, uint64_t key, const uint32_t* point, uint32_t count,
                        int32_t flipped);
// The rig's pose, laid with the next frame: `steps`, the last one drawn (more than one: springs). `base` / `base_normals`
// (4 floats a point, may be null): the points before the bones where they aren't the rest's, read only for a new
// `base_key`. `bounds`: min and max round the posed points. All are copied. 1 = taken.
int32_t rt_set_rig_pose(RtRenderer* ptr, uint64_t rig, const RtRigStep* steps, uint32_t step_count, uint64_t base_key,
                        const float* base, const float* base_normals, const float* bounds);
void rt_remove_mesh(RtRenderer* ptr, uint64_t mesh_id);
// The display colour alone of `count` meshes already set (rgba = 4 floats each; a > 0: Solid shows it instead of the
// material's): no mesh, tree or place is made again. An id the engine doesn't have is passed over. rt_set_mesh, _blank and
// _look bring the mesh's own colour again.
void rt_set_mesh_colors(RtRenderer* ptr, uint64_t const* mesh_ids, float const* rgba, uint32_t count);
// Luna v3 M3 light / shadow linking of a mesh already set (RtMeshData::lightMask / shadowLightMask; 0 = unlinked).
// rt_set_mesh resets both to 0; call after each rt_set_mesh. 1 = taken.
int32_t rt_set_mesh_links(RtRenderer* ptr, uint64_t mesh_id, uint64_t light_mask, uint64_t shadow_mask);
// The colour each copy of a mesh already set is given, in its transforms' order (instancer.cpp PackTint; 0: none), over the
// base colour of a material with RT_MAT2_COPY_TINT and what an Object Info node gives. `count` 0: none has one.
// rt_set_mesh starts every mesh without. 1 = taken.
int32_t rt_set_mesh_tints(RtRenderer* ptr, uint64_t mesh_id, const uint32_t* tints, uint32_t count);
// A light's emission / gobo image (linear RGBA float): uploaded like rt_add_texture_rgbaf, and the engine keeps a
// luminance copy (at most 256 px a side) to importance-sample textured rect / disk lights (Vose alias table, as the
// dome). Returns the bindless index for RtGpuLight::tex_ies[0], or RT_TEX_NONE.
uint32_t rt_add_light_texture(RtRenderer* ptr, uint32_t width, uint32_t height, const float* rgba32f);
// The brightness of a texture already added that a material glows by (RtGpuMaterial::tex_ids1[0]): its pixels as linear RGBA
// float, rows as they were uploaded. Its meshes then give their light where the picture does; without it, evenly. 1 = taken.
int32_t rt_set_texture_light(RtRenderer* ptr, uint32_t tex, uint32_t width, uint32_t height, const float* rgba32f);
// Every light portal of the scene (count 0 / null clears). They mix with the dome's own sampling (MIS) for NEE at
// bounces 0 and 1 when a dome is lit.
void rt_set_light_portals(RtRenderer* ptr, const RtGpuPortal* portals, uint32_t count);
// rostrum:rt:full_indirect_detail (render setting): SSS and full SVM detail at every bounce, not only the first ones.
void rt_set_full_indirect_detail(RtRenderer* ptr, int32_t enable);
void rt_set_materials(RtRenderer* ptr, const RtGpuMaterial* materials, uint32_t count);
void rt_set_svm_program(
    RtRenderer* ptr,
    const RtSvmNode* nodes,
    uint32_t num_nodes,
    const float* data_f4,
    uint32_t num_data_f4
);
void rt_set_world_fog(
    RtRenderer* ptr,
    float r,
    float g,
    float b,
    float density,
    float height,
    float anisotropy
);
void rt_set_volumes(
    RtRenderer* ptr,
    const RtGpuVolume* volumes,
    uint32_t num_volumes,
    const uint32_t* voxels_f16x2,
    uint32_t num_voxels
);
// The records alone of the volumes rt_set_volumes was given last (moved, recoloured): their voxels stay on the card.
void rt_set_volume_records(RtRenderer* ptr, const RtGpuVolume* volumes, uint32_t num_volumes);
// Luna M5 Slice C: NanoVDB FloatGrid volumes. nvdb_bytes = the unmodified NanoVDB stream (grids concatenated, each
// 32-byte aligned); volumes[i].dims_offset[3] = its density grid's byte offset; dims_offset[2] = 1 names a second
// FloatGrid at byte dims_offset[1] (flame, or temperature in kK for blackbody = negative emission strength) driving
// its emission (else the density grid does). The engine sets dims_offset[0] = 0: the NanoVDB tag. Replaces the
// previous NanoVDB set; dense grids (rt_set_volumes) are kept, first; the shaders read every volume.
void rt_set_nanovdb_volumes(
    RtRenderer* ptr,
    const RtGpuVolume* volumes,
    uint32_t num_volumes,
    const uint8_t* nvdb_bytes,
    uint64_t num_bytes
);
// These parts of the NanoVDB stream, now `total` bytes, the others left as they are on the card too (each from a multiple
// of 32, none over another). rt_set_nanovdb_records says after it which volumes there are, and gives every grid's map.
void rt_set_nanovdb_parts(RtRenderer* ptr, const RtNvdbPart* parts, uint32_t num_parts, uint64_t total);
// The records alone of the volumes whose grids rt_set_nanovdb_volumes or _parts was given, and where their grids lie: `maps` has 264
// bytes (nanovdb::Map) a grid, a volume's density grid's and then, when dims_offset[2] = 1, its second grid's. They are
// written over the maps in the stream, on the card too; the stream isn't sent again.
void rt_set_nanovdb_records(
    RtRenderer* ptr,
    const RtGpuVolume* volumes,
    uint32_t num_volumes,
    const uint8_t* maps,
    uint64_t num_bytes
);
void rt_set_camera_optics(
    RtRenderer* ptr,
    float aperture_radius,
    float focus_distance,
    int32_t blades,
    float rotation_rad,
    float ratio,
    float filter_width,
    int32_t pano_type,
    float fisheye_fov_rad,
    float fisheye_lens_mm,
    float ev_gain,
    float clamp_indirect,
    float clamp_direct,
    int32_t lock_accum
);
void rt_set_cinema_post(
    RtRenderer* ptr,
    float bloom,
    float bloom_threshold,
    float halation,
    float vignette,
    float grain
);
// How often a path may scatter by kind (each < 0 = the engine's own); the total goes with the frame. `see_through`:
// see-through layers a ray passes, which are no bounce.
void rt_set_bounce_limits(RtRenderer* ptr, int32_t diffuse, int32_t glossy, int32_t transmission, int32_t see_through,
                          int32_t volume);
float rt_get_progress(const RtRenderer* ptr);
// Told how far a render is (0..1), on its own thread, some times a second; an answer other than 0 ends the render there
// (rt_render_frame answers 0). `compiling`: told, some times a second too, while the frame stands waiting for kernels the
// driver compiles; its answer counts the same, and the kernels are finished all the same. Null: nobody.
typedef struct RtCompiling {
    char const* what;  // what the kernel is for, in words (UTF-8)
    float seconds;     // how long it has been compiled
    float waited;      // how long the frame has waited here
    uint32_t left;     // kernels it still waits for, this one among them
} RtCompiling;
typedef struct RtWatch {
    int32_t (*tell)(void* user, float done);
    int32_t (*compiling)(void* user, RtCompiling const* now);
    void* user;
} RtWatch;
void rt_set_watch(RtRenderer* ptr, RtWatch const* watch);
// Bytes of VRAM the renderer may still allocate now (the smallest of its GPUs; 0 = unknown): budgets per-mesh sizes
// such as adaptive dicing's triangle cap.
uint64_t rt_vram_free_headroom(const RtRenderer* ptr);
void rt_set_lights(RtRenderer* ptr, const RtGpuLight* lights, uint32_t count);
// Frees the textures at `ids` (indices from rt_add_texture_* / rt_add_light_texture nothing references any more):
// their GPU images and CPU copies go, each slot is reused by the next texture added, other indices never move.
// Unknown, already freed or RT_TEX_NONE ids are skipped. Returns how many were freed.
uint32_t rt_release_textures(RtRenderer* ptr, const uint32_t* ids, uint32_t count);
// Sampled textures get a full mip chain and, on a GPU with BC support,
// BC7 (8-bit, srgb = colour data, else linear: normal / data maps are never sRGB-compressed) or BC6H (float) when
// both sides are >= 256 px; smaller textures and non-BC GPUs stay RGBA8 / RGBA16F. Bit 1 of `srgb` (RT_TEX_NORMAL_MAP)
// marks a tangent-space normal map (linear, renormalised mips). Returns the bindless index or RT_TEX_NONE.
static constexpr int32_t RT_TEX_SRGB = 1;
static constexpr int32_t RT_TEX_NORMAL_MAP = 2;
// Of a float picture that is one 16-bit number a texel (a height): kept as those 16 bits (R16, read in all three colours),
// never block-compressed. Not part of a file's stamp: rt_add_texture_cached finds such a picture without it.
static constexpr int32_t RT_TEX_GREY16 = 4;
uint32_t rt_add_texture_rgba8(RtRenderer* ptr, uint32_t width, uint32_t height, const uint8_t* rgba, int32_t srgb);
// A picture that is painted on (held_pictures.h): RGBA8 (or one 16-bit number a texel: RT_TEX_GREY16) with its mips, whole
// on the card whatever its size, never compressed, streamed or kept on disk, so that a part of it can be written.
// rt_update_texture writes the boxes ({x, y, w, h} each, apart from each other, in `px`, the whole picture's texels of
// `texel` bytes: 4, or 2) and the mips under them ahead of the next frame, waiting for nothing: 1, or 0 when `id` isn't such
// a texture of that size.
uint32_t rt_add_texture_plain(RtRenderer* ptr, uint32_t width, uint32_t height, const uint8_t* px, int32_t flags);
int32_t rt_update_texture(RtRenderer* ptr, uint32_t id, uint32_t width, uint32_t height, uint32_t texel, const uint8_t* px,
                          const uint32_t* boxes, uint32_t count);
// High dynamic range (EXR / HDR / half / float images): 4 floats per pixel, linear. `flags` as rt_add_texture_rgba8
// (RT_TEX_SRGB is ignored).
uint32_t rt_add_texture_rgbaf(RtRenderer* ptr, uint32_t width, uint32_t height, const float* rgba, int32_t flags);
// Disk texture cache fast path (engine tex_cache.rs stamp key): a picture file is known by its canonical absolute
// path (UTF-8), file size, last write time (`mtime_ticks`: the host's file-clock count, only compared for equality)
// and `host_version` (bump when the host's file decode changes the pixels it uploads), plus the upload `flags`.
// rt_add_texture_cached: the cached chain of an unchanged file straight to a texture (no decode, no pixel hash),
// identical to what rt_add_texture_rgba8 / rt_add_texture_rgbaf build from the decoded pixels with the same `flags`.
// Returns the bindless index, or RT_TEX_NONE on a miss (cache off, unknown / changed file, stale entry, another
// format on this device, table full): then decode and upload with the *_stamped call, which records the stamp so
// the next load hits. rt_tex_cache_probe: 1 when rt_add_texture_cached would likely hit (reads only a tiny alias
// file), else 0. The *_stamped uploads behave exactly as rt_add_texture_rgba8 / rt_add_texture_rgbaf (`srgb` /
// `flags` the same, and the same value as the stamp's flags); a null `path_utf8` records nothing.
uint32_t rt_add_texture_cached(RtRenderer* ptr, const char* path_utf8, uint64_t file_size, int64_t mtime_ticks,
                               uint32_t host_version, int32_t flags);
int32_t rt_tex_cache_probe(const RtRenderer* ptr, const char* path_utf8, uint64_t file_size, int64_t mtime_ticks,
                           uint32_t host_version, int32_t flags);
uint32_t rt_add_texture_rgba8_stamped(RtRenderer* ptr, uint32_t width, uint32_t height, const uint8_t* rgba,
                                      int32_t srgb, const char* path_utf8, uint64_t file_size, int64_t mtime_ticks,
                                      uint32_t host_version);
uint32_t rt_add_texture_rgbaf_stamped(RtRenderer* ptr, uint32_t width, uint32_t height, const float* rgba,
                                      int32_t flags, const char* path_utf8, uint64_t file_size, int64_t mtime_ticks,
                                      uint32_t host_version);
int32_t rt_set_dome_hdri(
    RtRenderer* ptr,
    uint32_t width,
    uint32_t height,
    const float* rgba32f,
    float r_col,
    float g_col,
    float b_col,
    float intensity,
    float rot_rad,
    int32_t visible
);
// The dome HDRI by file stamp (as the texture cache above: canonical absolute path UTF-8, size, last write time,
// host decoder version). rt_set_dome_hdri_cached: the cached pixels + importance table of an unchanged file become
// the dome with no decode and no table build; 1 = set, 0 = a miss (nothing changed): decode the file and call
// rt_set_dome_hdri_stamped, which sets it exactly as rt_set_dome_hdri and writes pixels + table to the disk cache on
// a background thread (a null path_utf8 records nothing). rt_dome_cache_probe: 1 when the cached call would likely
// hit (reads only a tiny alias file), else 0.
int32_t rt_dome_cache_probe(const RtRenderer* ptr, const char* path_utf8, uint64_t file_size, int64_t mtime_ticks,
                            uint32_t host_version);
int32_t rt_set_dome_hdri_cached(RtRenderer* ptr, const char* path_utf8, uint64_t file_size, int64_t mtime_ticks,
                                uint32_t host_version, float r_col, float g_col, float b_col, float intensity,
                                float rot_rad, int32_t visible);
int32_t rt_set_dome_hdri_stamped(RtRenderer* ptr, uint32_t width, uint32_t height, const float* rgba32f, float r_col,
                                 float g_col, float b_col, float intensity, float rot_rad, int32_t visible,
                                 const char* path_utf8, uint64_t file_size, int64_t mtime_ticks,
                                 uint32_t host_version);
// rt_keep_dome: names the dome picture in use (0 = none), so it stays on the card when another takes its place.
// rt_dome_kept: 1 while that picture is still here. rt_set_dome_kept: the picture of that name as the dome again, with
// no read and no upload; 1 = set, 0 = not kept any more (nothing changed): set it from its file.
void rt_keep_dome(RtRenderer* ptr, uint64_t key);
int32_t rt_dome_kept(RtRenderer* ptr, uint64_t key);
int32_t rt_set_dome_kept(RtRenderer* ptr, uint64_t key, float r_col, float g_col, float b_col, float intensity,
                         float rot_rad, int32_t visible);
int32_t rt_render_frame(
    RtRenderer* ptr,
    uint32_t width,
    uint32_t height,
    const float* view_col_major,
    const float* proj_col_major,
    uint32_t spp,
    uint32_t max_bounces,
    int32_t denoise,
    int32_t reset_accum,
    float* out_color_rgba32f,
    float* out_depth_f32
);

// 1 = the last frame that failed needed more graphics memory than is free; 0 = another reason (on stderr)
int32_t rt_failed_for_memory(void);
// The last frame's refusal in words (the call, its Vulkan result, the card's memory), UTF-8 with an ending 0, cut to
// `len` bytes; returns its length
uint32_t rt_last_refusal(uint8_t* out, uint32_t len);

// Interactive 5-pass mode (G-Buffer -> ReSTIR DI -> Indirect GI + Spatial Hash Cache -> SVGF -> Composite)
int32_t rt_render_interactive(
    RtRenderer* ptr,
    uint32_t width,
    uint32_t height,
    const float* view_col_major,
    const float* proj_col_major,
    int32_t enable_gi,
    int32_t enable_svgf,
    int32_t reset_history,
    float* out_color_rgba32f,
    float* out_depth_f32
);

// Luna's images shared with the window's device: Win32 external memory and semaphores
int32_t rt_get_interop_handles(
    const RtRenderer* ptr,
    intptr_t* out_color_handle,
    uint64_t* out_color_size,
    intptr_t* out_depth_handle,
    uint64_t* out_depth_size,
    intptr_t* out_sem_ready,
    intptr_t* out_sem_taken
);

// The view takes the shared picture out: 1 = it submits its copy now, waiting on semReady and signalling semTaken; 0 = no
// semReady signal is out: the view must not copy.
int32_t rt_notify_gl_done(RtRenderer* ptr);
// That copy is submitted: Luna's next submission waits for it (semTaken) on the card. 1 = noted; 0 = none was taken.
int32_t rt_shared_picture_copied(RtRenderer* ptr);
// The shared picture last given out was never taken by a view (its semReady signal still pending): Luna waits on it
// itself, so the next shared picture may signal it again (a binary semaphore signalled twice is invalid). 1 = done.
int32_t rt_drop_shared_picture(RtRenderer* ptr);
// Nobody looks at the view: what is only there to draw its next picture goes; the scene stays (RtRenderer::rest)
int32_t rt_rest(RtRenderer* ptr);
// 1 = the view left a look whose memory is still held (Rendered's images, denoiser, ray tracing structures, kernels and
// DLSS network; Material's shadow maps): rt_rendered_left is to be asked by the clock, for no picture may come
int32_t rt_holds_rendered(RtRenderer const* ptr);
// By the clock: images and shadow maps go 5 s after the view left them, the rest after 20 s. 1 = not yet, ask again; 0 = nothing is left to let go
int32_t rt_rendered_left(RtRenderer* ptr);
// In the log: what the engine holds of the scene in the processor's memory, and on the card by what it is for. `at`: a word.
void rt_say_memory(RtRenderer* ptr, const char* at);
// The most RAM the streamed textures' finer levels may take; what is past it goes to a file, written aside.
// ROSTRUM_RT_STREAM_RAM_MB, when set, wins.
void rt_set_stream_ram(RtRenderer* ptr, uint64_t bytes);
void rt_wait_idle(RtRenderer* ptr);
void rt_set_idle_refine(RtRenderer* ptr, int32_t enable);
// What a still view is traced to: samples a pixel, a path's scatters in all, its noise cleaned up or not (128, 4, 1
// unless set). Another answer starts it over.
void rt_set_still(RtRenderer* ptr, uint32_t samples, uint32_t bounces, int32_t denoise);
void rt_set_render_flags(RtRenderer* ptr, int32_t cast_shadows, int32_t transparent_bg);
// `light_groups`: how many light groups are kept apart (a light's, a dome's and a material's number is 1 or more);
// `material_passes`: how many passes the materials write of their own (svm.slang SVM_WRITE_PASS).
void rt_set_aov_mask(RtRenderer* ptr, uint32_t mask, uint32_t light_groups, uint32_t material_passes);
void rt_set_dome_light_group(RtRenderer* ptr, uint32_t lg_one_based);
// The picture the camera sees in place of the dome's, times `gain` (RT_TEX_NONE: the dome's own): a lat-long texture whose
// first row is its bottom one, turned with the dome.
void rt_set_backdrop(RtRenderer* ptr, uint32_t texture, float gain);
// rostrum:rt:path_guiding (default 1): 0 keeps final renders unguided. Guiding runs only for final renders of
// >= 32 spp (the table is sized from free VRAM).
void rt_set_path_guiding(RtRenderer* ptr, int32_t enable);
// rostrum:rt:spectral (default 0): 1 runs final renders with four wavelengths per path (hero-wavelength spectral
// transport: RGB colours upsampled to spectra, lights with a colour temperature emit Planck's law). The interactive
// viewport stays RGB.
void rt_set_spectral(RtRenderer* ptr, int32_t enable);
// rostrum:rt:noise_threshold (Cycles' adaptive_threshold, default 0.01; 0 = adaptive sampling off: every pixel takes
// every sample) and rostrum:rt:min_samples (0 = automatic: max(ceil(16 / threshold^0.3), 16, spp / 4)).
void rt_set_adaptive_sampling(RtRenderer* ptr, float noise_threshold, uint32_t min_samples);
// Renders only. noise_seed: 0 = the same noise in every picture. time_limit: seconds a render may trace for, 0 = no limit;
// it ends at a round of samples, with the picture it has. film_glass: with a see-through film, see-through behind sharp
// glass too (Cycles' Transparent Glass).
void rt_set_trace_options(RtRenderer* ptr, uint32_t noise_seed, float time_limit, int32_t film_glass);
// rostrum:rt:caustics (default 1): 0 turns MNEE and the caustic photon map off; smooth glass then casts the
// approximate transparent shadow of rough glass (no focused spots, no black shadow).
void rt_set_caustics(RtRenderer* ptr, int32_t enable);
// rostrum:rt:pixel_filter: "box" | "tent" | "gaussian" | "blackman_harris" (default, as Cycles) | "mitchell", any
// case; null / unknown = blackman_harris. Width in pixels: rt_set_camera_optics' filter_width (1.5 default).
void rt_set_pixel_filter(RtRenderer* ptr, const char* name);
// rostrum:rt:temporal_denoise (default 0): 1 = each denoised final frame of a sequence is blended with the previous
// frames' (motion-reprojected, disocclusion-rejected). Add RT_AOV_MOTION and RT_AOV_PRIM_DEPTH_SC to the AOV mask.
void rt_set_temporal_denoise(RtRenderer* ptr, int32_t enable);
// Wave 24: a final render that will be denoised with OIDN is coming: OIDN's DLL load + device init start on a worker
// thread now (overlapping the scene sync and the path tracing), joined by the first denoise. Call before the sync.
void rt_oidn_prewarm(RtRenderer* ptr);
// rostrum:rt:deep_samples (default 0): final renders keep up to 8 deep samples per pixel (OpenEXR deep data: one
// per surface depth the pixel's samples first hit, front to back; misses add none).
void rt_set_deep_samples(RtRenderer* ptr, int32_t enable);
// One pixel's deep samples (std430, 272 bytes; the engine's DeepPixelList). z / zBack: camera-space depth along the
// view axis (scene units); alpha: coverage 0..1; rgb: colour premultiplied by alpha (linear, scene-referred).
struct RtDeepSample {
    float z, zBack, alpha, _pad;
    float r, g, b, _pad2;
};
struct RtDeepPixel {
    uint32_t count;  // samples[0 .. count - 1] are valid, sorted by z
    uint32_t _pad[3];
    RtDeepSample samples[8];
};
// The last final render's deep pixels (width x height, row-major in the colour readback's order) into dst
// (dst_bytes >= width * height * sizeof(RtDeepPixel)); out_w / out_h get the size. 1 = copied, 0 = off / none / small.
int32_t rt_read_deep_samples(const RtRenderer* ptr, void* dst, uint64_t dst_bytes, uint32_t* out_w, uint32_t* out_h);
int32_t rt_read_aov(const RtRenderer* ptr, uint32_t aov_id, float* dst, uint32_t floats_per_pixel);
// The id passes (RT_AOV_PRIM_DEPTH_SC x, all bits set = nothing; the cryptomatte ranks' ids + 1, 0 = none) say what a
// pixel shows: an object id with RT_SHOWN_OBJECT set, or an item's number where the mesh is one that items of one shape
// share. rt_set_item_meshes names those meshes, all of them, by object id (kept until set again). rt_shown_items: whose
// each number is, 2 uint32 an item into out (at most cap items), the object id and the place among that mesh's
// transforms; returns how many (out null: how many there are).
static constexpr uint32_t RT_SHOWN_OBJECT = 0x80000000u;
void rt_set_item_meshes(RtRenderer* ptr, const uint32_t* objects, uint32_t count);
uint32_t rt_shown_items(const RtRenderer* ptr, uint32_t* out, uint32_t cap);

static constexpr uint32_t RT_AOV_TRANS = 0u;
static constexpr uint32_t RT_AOV_EMIT = 1u;
static constexpr uint32_t RT_AOV_BG = 2u;
static constexpr uint32_t RT_AOV_VOL = 3u;
static constexpr uint32_t RT_AOV_DIFF_DIRECT = 4u;
static constexpr uint32_t RT_AOV_POS = 5u;
static constexpr uint32_t RT_AOV_UV = 6u;
static constexpr uint32_t RT_AOV_AO = 7u;
static constexpr uint32_t RT_AOV_PRIM_DEPTH_SC = 8u;
static constexpr uint32_t RT_AOV_MOTION = 9u;
static constexpr uint32_t RT_AOV_CRYPTO0 = 10u;
static constexpr uint32_t RT_AOV_CRYPTO1 = 11u;
static constexpr uint32_t RT_AOV_CRYPTO2 = 12u;
static constexpr uint32_t RT_AOV_LG_REST = 13u;  // the light of no group asked for
static constexpr uint32_t RT_AOV_BUILTIN_BIT = 22u;
static constexpr uint32_t RT_AOV_BUILTIN_DIFFUSE = 100u;
static constexpr uint32_t RT_AOV_BUILTIN_GLOSSY = 101u;
static constexpr uint32_t RT_AOV_BUILTIN_ALBEDO = 102u;
static constexpr uint32_t RT_AOV_BUILTIN_NORMAL = 103u;
// the light groups rt_set_aov_mask counts, then the materials own passes
static constexpr uint32_t RT_AOV_EXTRA = 200u;

// --- Luna Raster viewport (engine/src/raster.rs): view modes, clay mask, pick ---
// View modes (rostrum:rt:view_mode). Outside RENDERED, rt_render_interactive draws Luna Raster and the
// BLAS / TLAS builds wait until RENDERED (or a final render) needs them.
static constexpr int32_t RT_VIEW_SOLID = 0;
static constexpr int32_t RT_VIEW_WIREFRAME = 1;
static constexpr int32_t RT_VIEW_MATERIAL = 2;
static constexpr int32_t RT_VIEW_RENDERED = 3;
// rt_set_raster_options flags
static constexpr uint32_t RT_RASTER_XRAY = 1u;
static constexpr uint32_t RT_RASTER_CAVITY = 2u;
static constexpr uint32_t RT_RASTER_WIRE_OVERLAY = 4u;
static constexpr uint32_t RT_RASTER_TEXTURED = 16u;
static constexpr uint32_t RT_RASTER_SINGLE_COLOR = 32u;
static constexpr uint32_t RT_RASTER_REFLECT = 64u;  // material: smooth surfaces mirror what the picture shows
static constexpr uint32_t RT_RASTER_FLIPPED = 128u;  // solid, material: a face seen from its back is red
static constexpr uint32_t RT_RASTER_FLAT = 256u;  // solid: every surface its own colour, unshaded
// rt_pick_region: object id of an empty pixel; tag bits on a hit's object id
static constexpr uint32_t RT_PICK_NONE = 0xFFFFFFFFu;
static constexpr uint32_t RT_PICK_TAG_HAIR = 0x80000000u;
static constexpr uint32_t RT_PICK_TAG_SHADOW_CATCHER = 0x40000000u;
static constexpr uint32_t RT_PICK_TAG_HOLDOUT = 0x20000000u;
static constexpr uint32_t RT_PICK_ID_MASK = 0x1FFFFFFFu;

int32_t rt_is_vulkan_supported();
int32_t rt_engine_supports_rt(const RtRenderer* ptr);  // 1: traces rays (hardware RT or the soft path)
int32_t rt_engine_trace_path(const RtRenderer* ptr);   // 1 hardware ray tracing, 2 soft (no RT cores), 0 none
// UDIM table (engine/src/udim.rs; the layout svm.slang reads) for count (tile, texture id) pairs: out holds
// RT_UDIM_TABLE_FLOATS floats (header + 25 float4s: tiles 1001..1100, RT_TEX_NONE where missing)
static constexpr uint32_t RT_UDIM_TABLE_FLOATS = 104;
void rt_udim_table(const uint32_t* tiles, uint32_t count, float* out);
// MaterialX network (engine/src/mtlx.rs lines) -> the Cycles nodes the SVM compiler takes, as lines; returns the
// length (no NUL), writing into out when cap > it: call with cap 0 to size, then again
size_t rt_mtlx_lower(const char* text, char* out, size_t cap);
int32_t rt_view_mode_from_str(const char* text);  // -1 = not a view mode
void rt_set_view_mode(RtRenderer* ptr, int32_t mode);

// --- Live viewport AI denoise (engine/src/dlss_rr.rs ViewportDlssMode): DLSS 4.5 Ray Reconstruction in
// rt_render_interactive on an NVIDIA RTX GPU (rostrum:rt:viewport_dlss), else SVGF + OIDN idle refine ---
static constexpr int32_t RT_VIEWPORT_DLSS_AUTO = 0;     // Quality's input size while moving, DLAA when still
static constexpr int32_t RT_VIEWPORT_DLSS_QUALITY = 1;  // always Quality's input size, upscaled
static constexpr int32_t RT_VIEWPORT_DLSS_DLAA = 2;     // always the full size ("native")
static constexpr int32_t RT_VIEWPORT_DLSS_OFF = 3;      // SVGF + OIDN
// 1 when this engine's viewport can use DLSS-RR, 0 when not, 2 when this Luna was built without it (makes NVIDIA
// NGX's state on the first call: render thread)
int32_t rt_engine_supports_dlss_rr(RtRenderer* ptr);
int32_t rt_viewport_dlss_from_str(const char* text);  // "auto" | "quality" | "dlaa" | "native" | "off"; -1 = none
void rt_set_viewport_dlss(RtRenderer* ptr, int32_t mode);
void rt_set_raster_options(
    RtRenderer* ptr,
    uint32_t flags,
    float xray_alpha,
    float wire_width_px,
    float cavity_strength,
    float rim_strength,
    const float* wire_rgba,  // 4 floats or null
    const float* clay_rgb    // 3 floats or null
);
// Solid's MatCap: the picture of a lit ball every surface is shaded by, a texture id (rt_add_texture_*, sRGB);
// RT_TEX_NONE = the studio light. Kept until set again.
void rt_set_raster_matcap(RtRenderer* ptr, uint32_t texture_id);
// Raster look beyond rt_set_raster_options: material mode's dome IBL strength (1 = the path tracer's dome), hair
// ribbons' width against the curves' own widths (1 = as authored), VDB proxies' bounds-grid opacity (0 = none).
void rt_set_raster_look(RtRenderer* ptr, float ibl_strength, float hair_width_scale, float volume_grid_alpha);
// Luna Raster's smooth edges (the view's taa): `samples` (1 = off; 1..64) frames a sub-pixel apart, averaged at once
// for a picture read back (a look, the processor copy), gathered over the window's pictures of one still camera for its
// shared picture. `picture`: the host's count of those (0 the first: the mean starts over; -1 a moving camera's).
void rt_set_raster_samples(RtRenderer* ptr, uint32_t samples, int32_t picture);
// The clipping region (the view's Alt+B): `count` world planes (at most 6), 4 floats each [a, b, c, d]:
// a*x + b*y + c*z + d >= 0 is drawn and picked. 0 = nothing cut. Kept until set again.
void rt_set_clip_planes(RtRenderer* ptr, const float* planes, uint32_t count);
// Projected decals: Luna Raster's material view (its colour deferred, against its depth) and every traced surface hit
// (before lighting). Per decal: 16 floats world -> unit box (a GfMatrix4f's own memory), a texture
// id (rt_add_texture_*), opacity 0..1, angle fade in degrees (180 = none), a target count (0 = every surface, at most
// 4: one with more is sent once for every four), 4 target object ids (rt_set_mesh object ids), a blend (`multiply`:
// 1 = Multiply, 0 = Mix; null = all Mix) and its roughness and normal pictures (RT_TEX_NONE = none, null = none at all).
// count 0 clears. The same set again changes nothing. 1 = applied.
int32_t rt_set_raster_decals(
    RtRenderer* ptr,
    uint32_t count,
    const float* world_to_box_col_major,
    const uint32_t* texture_ids,
    const float* opacity,
    const float* fade_deg,
    const uint32_t* target_counts,
    const uint32_t* targets,
    const uint32_t* multiply,
    const uint32_t* roughness_ids,
    const uint32_t* normal_ids
);
// count = the mesh's vertex count (rt_set_mesh order), or 0 / null to clear. Call after each rt_set_mesh.
int32_t rt_set_mesh_mask_shade(RtRenderer* ptr, uint64_t mesh_id, const float* shade, uint32_t count);
// Region of the last raster frame, rows bottom-up. out_ids: 4 uint32 per pixel (object id | tags, instance,
// Hydra face (rt_set_mesh_face_map; the triangle when the mesh has no table, RT_PICK_NO_ELEMENT past its end;
// hair: 6 x its segment), triangle in mesh); out_depth: 1 float per pixel or null.
int32_t rt_pick_region(
    RtRenderer* ptr,
    uint32_t x,
    uint32_t y,
    uint32_t w,
    uint32_t h,
    uint32_t* out_ids,
    float* out_depth
);
static constexpr uint32_t RT_PICK_NO_ELEMENT = 0xFFFFFFFFu;
// Hydra's face for each triangle of a mesh (rt_set_mesh order, count = index count / 3); null / 0 clears.
// Call after each rt_set_mesh (it drops the old table). 1 = taken.
int32_t rt_set_mesh_face_map(RtRenderer* ptr, uint64_t mesh_id, const uint32_t* faces, uint32_t count);
// Makes the pick target hold the width x height picture through view / proj (GL, column-major): the last raster
// frame when it is that picture, else one pick-only raster frame (of any size: refused only while the live targets
// are shared with another device at another size). 1 = ready for rt_pick_region; 0 = refused or failed.
// The objects `hidden` (object ids as rt_set_mesh gave them; tag bits ignored) are left out of
// the pick frame, and so are single items of a mesh several share (`places`: every instance i of the object with
// i % of == place). Either count > 0 always draws a pick-only raster frame without them, never kept for a later reuse.
struct RtHiddenPlace { uint32_t object, place, of; };
int32_t rt_pick_prepare_hiding(RtRenderer* ptr, uint32_t width, uint32_t height, const float* view_col_major,
                               const float* proj_col_major, const uint32_t* hidden, uint32_t hidden_count,
                               const RtHiddenPlace* places, uint32_t place_count);
// The items the raster views show In front (Blender's In Front): objects, and single items of a mesh several share, as
// rt_pick_prepare_hiding's. Drawn before everything else and picked first. Kept until set again; null when the count is 0.
void rt_set_raster_front(RtRenderer* ptr, const uint32_t* objects, uint32_t count, const RtHiddenPlace* places,
                         uint32_t place_count);
// The items the window outlines: object `object` whole (`of` 0), or every instance i of it with i % of == place. flags:
// bit 0 selected, bit 1 hovered. hash: the byte of the item the object is a piece of (one outline round all its pieces),
// 0 = its own. Drawn into a mask with every live picture (rt_render_interactive) from the next on, on the card, in the
// picture's own submission (engine outline.rs). Kept until set again; none = no outline.
struct RtOutlineMark { uint32_t object, place, of, flags, hash; };
void rt_set_outline(RtRenderer* ptr, const RtOutlineMark* marks, uint32_t count);
// The last live picture's mask, width x height x 2 bytes, bottom row first. Byte 0: the flags of the item at the pixel,
// bit 2 when the picture shows it there (off: something stands before it; its area is its own silhouette all the same).
// Byte 1: its hash, never 0 where byte 0 is not. 1 = the picture is shared and so is the mask: an RG8 image of its own, by
// its memory's handle and size; 2 = on the processor, valid until the next picture; 0 = the picture has no outline.
int32_t rt_get_outline(const RtRenderer* ptr, intptr_t* out_handle, uint64_t* out_size, const uint8_t** out_ptr);
// World-space unit geometric normal of a picked triangle (object id, instance, triangle = rt_pick_region slots
// 0, 1, 3). 1 = written.
int32_t rt_pick_normal(const RtRenderer* ptr, uint32_t object_id, uint32_t instance, uint32_t triangle, float* out_xyz);

// --- Luna rank 15: GPU adaptive Catmull-Clark dicing (engine subdiv_gpu.rs + shaders/subdiv_dice.slang) ---
// Step 1 (refinement, creases, UV topology) stays in hydra (subdiv_adaptive.h BuildGpuCage), uploaded once per refined
// topology; each camera reruns only the GPU steps. Every call returns 0 when the GPU path cannot run (no dicer,
// out of memory, a failed check): the caller dices / displaces on the CPU instead.

// subdiv_adaptive.h GpuCage: counts = numVerts, numFaces, numEdges, numUvVerts, numUvEdges, numCornerSlots,
// numEdgeSlots, hasUv, baseLevels; offsets = GpuCage::offsets.
struct RtSubdivGpuCageDesc {
    const uint32_t* words;
    uint32_t word_count;
    const float* values;
    uint32_t value_count;
    uint32_t counts[9];
    uint32_t uv_value_offset;
    uint32_t offsets[36];
};
// rostrum_subdiv::DiceCamera + DiceSettings of one dicing (world_to_clip row-major: clip = M * (x, y, z, 1)).
struct RtSubdivGpuDiceDesc {
    uint64_t max_triangles;
    float eye[3];
    float world_to_clip[16];
    uint32_t has_frustum;
    uint32_t orthographic;
    float pixels_per_radian;
    float pixels_per_unit;
    float near_clip;
    float target_edge_px;
    float offscreen_edge_px;
    float frustum_margin_ndc;
    int32_t min_edge_segments;
    int32_t max_edge_segments;
};
struct RtSubdivGpuDiceResult {
    uint32_t vertex_count;
    uint32_t triangle_count;
    uint32_t geo_count;      // geometric points (DicedMesh::geoCount)
    uint32_t base_levels;
    uint32_t base_quads;
    uint32_t capped;
    uint32_t over_budget;
    float scale;
};
// renderPass.cpp DisplaceMeshCrackFree's inputs: the material's true displacement and its height image, or a height for each
// vertex (`per_vertex`: height_w of them). height_key names the image across calls (0 = re-upload it every call).
struct RtSubdivGpuDisplaceDesc {
    uint64_t height_key;
    const float* height;
    uint32_t height_w;
    uint32_t height_h;
    float scale;
    float mid;
    uint32_t per_vertex;
};
static constexpr uint32_t RT_SUBDIV_GPU_VERTEX_FLOATS = 12u;  // position 3, normal 3, tangent xyz + sign, uv 2

// 1 when the GPU dicer runs on this renderer (made on first use).
int32_t rt_subdiv_gpu_available(RtRenderer* ptr);
// 1 when the refined cage `key` is held (no upload needed); held cages past the engine's byte budget go least
// recently used first.
int32_t rt_subdiv_gpu_has_cage(RtRenderer* ptr, uint64_t key);
// Uploads a refined cage under `key` and builds its patches on the GPU. 1 = held.
int32_t rt_subdiv_gpu_set_cage(RtRenderer* ptr, uint64_t key, const RtSubdivGpuCageDesc* desc);
// Dices cage `key` for one camera; 1 = done, `out` holds the sizes for rt_subdiv_gpu_take.
int32_t rt_subdiv_gpu_dice(RtRenderer* ptr, uint64_t key, const RtSubdivGpuDiceDesc* desc, RtSubdivGpuDiceResult* out);
// The last dicing: RT_SUBDIV_GPU_VERTEX_FLOATS per vertex, 3 indices + 1 control face per triangle, 1 geometric point
// and 3 words of place (a refined face it is on, u and v there as float bits) per vertex (counts as rt_subdiv_gpu_dice gave them). 1 = copied.
int32_t rt_subdiv_gpu_take(RtRenderer* ptr, float* verts, uint32_t* indices, uint32_t* face_of_tri,
                           uint32_t* geo_of_vertex, uint32_t* place_of_vertex, uint32_t vertex_count,
                           uint32_t triangle_count);
// Displaces a dicing in place, welded by its geometric points (one normal, one height per point: watertight).
// 1 = done; 0 = verts untouched.
int32_t rt_subdiv_gpu_displace(RtRenderer* ptr, float* verts, uint32_t vertex_count, const uint32_t* indices,
                               uint32_t index_count, const uint32_t* geo_of_vertex, uint32_t geo_count,
                               const RtSubdivGpuDisplaceDesc* desc);

// Shoot screen-space Line Style parameters.
int32_t rt_set_line_style(RtRenderer* ptr, int32_t enabled, int32_t silhouettes, int32_t creases,
                          float crease_angle_deg, int32_t material_borders, int32_t object_borders,
                          float thickness_px, float r, float g, float b, float opacity, float depth_taper);

// Per-frame engine phase timings (ms), filled by rt_get_frame_timings after each render / raster pass.
typedef struct RtFrameTimings {
    double shader_ms;
    double bvh_ms;
    double trace_ms;
    double denoise_ms;
} RtFrameTimings;
static_assert(sizeof(RtFrameTimings) == 32, "RtFrameTimings must match engine types.rs");
int32_t rt_get_frame_timings(const RtRenderer* ptr, RtFrameTimings* out);

// The window opened: every kernel of the path tracer not on disk yet is compiled on a worker, first needed first, each
// written to the disk cache as it is done (engine kernel_bank.rs).
void rt_prewarm_shaders(RtRenderer* ptr);
// 1: the next rt_render_interactive never waits for a kernel still to compile (the window's drawing thread): it returns 0
// with rt_kernels_pending 1, no error, to be asked again; or 1 with rt_kernels_pending 1: drawn simpler meanwhile (Solid
// for Material). 0: it waits.
void rt_set_no_wait(RtRenderer* ptr, int32_t on);
int32_t rt_kernels_pending(const RtRenderer* ptr);
// 1: a moving Rendered view would draw nothing now, its kernels were still being compiled at the last frame.
int32_t rt_moving_waits(const RtRenderer* ptr);
// 1: it can be drawn as itself now. A question for each step of a gesture after rt_moving_waits said 1: no picture, no
// lights, no wait; kernels on disk are read back aside for the next time.
int32_t rt_moving_ready(RtRenderer* ptr);
// A still Rendered view of the window's (rt_set_no_wait, shared pictures) is made better a share of a frame at a time
// (engine renderer/still.rs). rt_set_picture_shown 1: the window still shows the last picture of the very ask that comes
// next, so one is drawn only when it is better; else rt_render_interactive returns 1 with rt_still_refining 1 and no
// picture (nothing is signalled): ask again. rt_still_progress: its samples, of how many (equal: done); 0: not refined.
void rt_set_picture_shown(RtRenderer* ptr, int32_t on);
// The next picture is one pane of a split view with a Rendered pane, or one with shadow maps (Material), among its panes:
// what those need is kept however long the others are drawn. 0, 0: a picture by itself.
void rt_set_beside(RtRenderer* ptr, int32_t rendered, int32_t shadows);
// The size of the window's own view, whose moving pictures may be asked for smaller: what both sizes are drawn into is kept,
// so that a gesture's first picture and the one after it make nothing (engine two_sizes.rs). 0, 0: nothing is kept.
void rt_set_view_size(RtRenderer* ptr, uint32_t width, uint32_t height);
// The size of the shared images kept beside the last picture's: a view keeps its import of those too, and no others. 0: none.
int32_t rt_kept_size(const RtRenderer* ptr, uint32_t* width, uint32_t* height);
int32_t rt_still_refining(const RtRenderer* ptr);
int32_t rt_still_progress(const RtRenderer* ptr, uint32_t* samples, uint32_t* of);

// Rays for a caller that draws nothing (engine ray_batch.rs; core bake_rt.cpp), on a device of its own: any thread, one at
// a time. `counts[i]` triangles a set, 9 floats each, the sets one after another in `tri_verts`. Null: the card has no ray
// tracing, or no room for them.
struct RtRays;
RtRays* rt_rays_create(const float* tri_verts, const uint64_t* counts, uint32_t sets);
// `count` rays through the triangles of `set`: 8 floats each (origin, nearest, direction, farthest). A hit each: 4 floats
// (distance, below 0 a miss; the triangle's number in its set, as bits; the weights of its second and third corner).
// `any_hit` 1: the first triangle found, not the nearest. 1: traced; 0: the card failed.
int32_t rt_trace_rays(RtRays* ptr, uint32_t set, const float* rays, uint32_t count, int32_t any_hit, float* hits);
void rt_rays_destroy(RtRays* ptr);

}  // extern "C"
