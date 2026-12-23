//! Who reads a mesh's triangles finds them once they are on the card alone (`let_meshes_go`). On a card with ray tracing;
//! skipped without one (there the processor keeps them).

use std::sync::Arc;

use super::*;
use crate::clay_mesh::{MeshPatch, Runs};
use crate::deform_gpu::{RigDesc, RigPose, RigStep};
use crate::types::VERTEX_COLOR_NONE;

const N: usize = 9;

/// A bumpy sheet of N x N vertices, `seed` apart from any other.
fn sheet(seed: f32) -> (Vec<GpuVertex>, Vec<u32>) {
    let at = |i: usize| {
        let (x, y) = ((i % N) as f32, (i / N) as f32);
        let p = [x + seed * 20.0, y, (x * 1.7 + y * 2.3 + seed).sin() * 0.4];
        GpuVertex::new(p, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [x / 8.0, y / 8.0], VERTEX_COLOR_NONE)
    };
    let n = N as u32;
    let quads = (0..(n - 1) * (n - 1)).map(|q| q / (n - 1) * n + q % (n - 1));
    let tris = quads.flat_map(|a| [a, a + 1, a + n + 1, a, a + n + 1, a + n]).collect();
    ((0..N * N).map(at).collect(), tris)
}

fn mesh(id: u32, (v, i): &(Vec<GpuVertex>, Vec<u32>)) -> MeshCpu {
    MeshCpu {
        vertices: v.clone().into(),
        indices: i.clone().into(),
        card: 0,
        material_id: 0,
        object_id: id,
        display_color: [1.0; 3],
        opaque: true,
        ray_mask: 0xFF,
        transforms: vec![Mat4::IDENTITY],
        prev_transforms: vec![Mat4::IDENTITY],
        mask_shade: Vec::new(),
    }
}

fn renderer() -> Option<RtRenderer> {
    match RtRenderer::new(false) {
        Ok(mut r) if r.ctx.supports_rt => {
            // (what a frame makes first: the descriptors name its pictures)
            r.ensure_targets(64, 64).unwrap();
            Some(r)
        }
        Ok(_) => {
            eprintln!("no ray tracing: skipped");
            None
        }
        Err(e) => {
            eprintln!("no Vulkan device ({e}): skipped");
            None
        }
    }
}

fn away(r: &RtRenderer, id: u64) -> bool {
    r.meshes[&id].away()
}

/// What is drawn of `id`, and what a reader gets of it, are `want`.
fn holds(r: &mut RtRenderer, id: u64, want: &(Vec<GpuVertex>, Vec<u32>), what: &str) {
    let drawn = r.read_mesh_vertices(id).unwrap();
    assert!(same_bytes(&drawn, &want.0), "{what}: the vertices drawn of {id}");
    let (v, i) = r.triangles_now(id).unwrap();
    assert!(same_bytes(&v, &want.0) && i[..] == want.1[..], "{what}: the triangles read of {id}");
}

#[test]
fn every_reader_finds_a_mesh_the_card_alone_has() {
    let Some(mut r) = renderer() else { return };
    let shapes: Vec<_> = (0..4).map(|k| sheet(k as f32)).collect();
    let uv1: Vec<[f32; 2]> = (0..N * N).map(|i| [i as f32, 0.5]).collect();
    for (k, s) in shapes.iter().enumerate() {
        r.set_mesh(k as u64 + 1, mesh(k as u32 + 1, s));
    }
    assert!(r.set_mesh_uv1(2, uv1.clone()));
    let bounds = r.scene_bounds_now();
    for (k, s) in shapes.iter().enumerate() {
        holds(&mut r, k as u64 + 1, s, "sent");
        assert!(away(&r, k as u64 + 1), "its copy went");
    }
    assert!(r.uv1_sets[&2].away());
    assert_eq!(r.uv1_on_card(2, &r.geometry.rooms).unwrap(), uv1);

    // the boxes
    assert_eq!(r.scene_bounds_now(), bounds);
    r.mesh_local_aabb.clear();
    assert_eq!(r.scene_bounds_now(), bounds, "found again off the card");

    // a pick
    let (v, i) = &shapes[2];
    let p = |c: usize| Vec3::from_array(v[i[5 * 3 + c] as usize].pos);
    let normal = (p(1) - p(0)).cross(p(2) - p(0)).normalize();
    let got = r.pick_normal(3, 0, 5).expect("a triangle of it");
    assert!(got.dot(normal).abs() > 0.9999, "{got} is not {normal}");
    assert!(r.pick_normal(3, 0, i.len() as u32).is_none(), "past its triangles");

    // another material and place: its stamp and all it was sent stay
    let was = r.stamps.of(2);
    assert!(r.set_mesh_look(2, 1, 2, [0.5; 3], false, 0x03, vec![Mat4::IDENTITY; 2]));
    assert!(!r.set_mesh_look(99, 1, 2, [0.5; 3], false, 0x03, vec![Mat4::IDENTITY]), "no such mesh");
    holds(&mut r, 2, &shapes[1], "another look");
    assert!(away(&r, 2) && r.stamps.of(2) == was);
    let range = *r.scene_ranges.iter().find(|x| x.mesh_id == 2).unwrap();
    assert_eq!((range.mat_id, range.opaque, range.ray_mask, range.inst_cnt), (1, false, 0x03, 2));
    assert_ne!(range.uv1_off_plus_1, 0);

    // the acceleration structures, and a light tree of one that glows from now on
    r.rebuild_scene_if_dirty().unwrap();
    assert!(!r.has_emissive_meshes && away(&r, 2));
    r.set_materials(vec![GpuMaterial::default(), GpuMaterial { emission_strength: [1.0, 1.0, 1.0, 5.0], ..Default::default() }]);
    r.rebuild_scene_if_dirty().unwrap();
    assert!(r.has_emissive_meshes, "its triangles were read back");
    let area: f32 = shapes[1].1.chunks(3).fold(0.0, |a, t| {
        let p = |c: usize| Vec3::from_array(shapes[1].0[t[c] as usize].pos);
        a + 0.5 * (p(1) - p(0)).cross(p(2) - p(0)).length()
    });
    let lit = r.lights.iter().filter(|l| (l.color_area[3] - area).abs() < area * 1e-3).count();
    assert_eq!(lit, 2, "a light an instance, as large as it");
    assert!(away(&r, 2), "and nothing of it stays here but its triangles' shares");
    let share_at = |r: &RtRenderer| -> Vec<u32> {
        let mut at: Vec<u32> = r.lights.iter().filter(|l| l.pos_type[3].to_bits() == LIGHT_EMISSIVE_MESH).map(|l| l.tangent_width[3].to_bits()).collect();
        at.dedup();
        at
    };
    assert_eq!((share_at(&r).len(), r.glow.len()), (1, 1), "one list of them for both places");
    // turned and made larger its light goes by the same shares; stretched it has others
    let turned = Mat4::from_scale_rotation_translation(Vec3::splat(3.0), glam::Quat::from_rotation_y(1.0), Vec3::X);
    assert!(r.set_mesh_transforms(2, vec![Mat4::IDENTITY, turned]));
    r.rebuild_scene_if_dirty().unwrap();
    assert_eq!((share_at(&r).len(), r.glow.len()), (1, 1));
    assert!(r.lights.iter().any(|l| (l.color_area[3] - area * 9.0).abs() < area * 1e-2), "nine times the area");
    assert!(r.set_mesh_transforms(2, vec![Mat4::IDENTITY, Mat4::from_scale(Vec3::new(1.0, 5.0, 1.0))]));
    r.rebuild_scene_if_dirty().unwrap();
    assert_eq!((share_at(&r).len(), r.glow.len()), (2, 2));
    assert!(away(&r, 2));

    // sent again as it is: the same stamp, nothing kept
    let was = r.stamps.of(3);
    r.set_mesh(3, mesh(3, &shapes[2]));
    assert_eq!(r.stamps.of(3).mesh, was.mesh);
    holds(&mut r, 3, &shapes[2], "sent again");
    assert!(away(&r, 3));

    // moved over the shutter: every time's vertices are made on the card
    let p0: Vec<[f32; 3]> = shapes[3].0.iter().map(|v| v.pos).collect();
    let p1: Vec<[f32; 3]> = p0.iter().map(|p| [p[0] + 1.0, p[1], p[2]]).collect();
    assert!(r.set_mesh_deform_motion(4, &p0, &p1, &[], &[]));
    assert!(away(&r, 4));

    // every buffer given back and made again, as on a full card
    r.place_geometry_anew().unwrap();
    r.finish_upload().unwrap();
    for (k, s) in shapes.iter().enumerate() {
        holds(&mut r, k as u64 + 1, s, "made anew");
    }
    assert_eq!(r.uv1_on_card(2, &r.geometry.rooms).unwrap(), uv1);
    assert!(away(&r, 1) && away(&r, 3));
}

#[test]
fn a_deforming_mesh_lies_on_the_card_at_every_time_of_the_shutter() {
    let Some(mut r) = renderer() else { return };
    let shapes = [sheet(0.0), sheet(1.0)];
    r.set_mesh(1, mesh(1, &shapes[0]));
    r.set_mesh(2, mesh(2, &shapes[1]));
    let own = &shapes[0].0;
    let p0: Vec<[f32; 3]> = own.iter().map(|v| [v.pos[0] - 2.0, v.pos[1], v.pos[2]]).collect();
    let p1: Vec<[f32; 3]> = own.iter().map(|v| [v.pos[0] + 1.0, v.pos[1] * 2.0, 0.5]).collect();
    let (n0, n1) = (vec![[1.0, 0.0, 0.0]; own.len()], vec![[0.0, 0.6, -0.8]; own.len()]);
    assert!(!r.set_mesh_deform_motion(1, &p0[1..], &p1[1..], &[], &[]), "another count");
    for (n0, n1) in [(&n0[..], &n1[..]), (&[][..], &[][..])] {
        assert!(r.set_mesh_deform_motion(1, &p0, &p1, n0, n1));
        r.rebuild_scene_if_dirty().unwrap();
        assert!(away(&r, 1));
        for t in [0.25, 0.75, 1.0] {
            r.apply_deform_slice(t).unwrap();
            let want = crate::shutter::at(own, &p0, &p1, n0, n1, t);
            for (now, want) in r.read_mesh_vertices(1).unwrap().iter().zip(&want) {
                assert!((0..3).all(|k| (now.pos[k] - want.pos[k]).abs() < 1e-4), "{t}: {:?} is not {:?}", now.pos, want.pos);
                assert!((0..3).all(|k| (now.normal()[k] - want.normal()[k]).abs() < 1e-3), "{t}: its normal");
                assert_eq!((now.uv0, now.tangent_oct_sign, now.color_rgba8), (want.uv0, want.tangent_oct_sign, want.color_rgba8));
            }
            assert!(same_bytes(&r.triangles_now(1).unwrap().0, own), "{t}: a reader gets it as it was sent");
        }
        // an upload that comes before the shutter shuts
        r.place_geometry_anew().unwrap();
        r.finish_upload().unwrap();
        holds(&mut r, 1, &shapes[0], "uploaded in between");
        r.rebuild_scene_if_dirty().unwrap();
        r.apply_deform_slice(0.5).unwrap();
        r.apply_deform_slice(-1.0).unwrap();
        holds(&mut r, 1, &shapes[0], "the shutter shut");
        holds(&mut r, 2, &shapes[1], "the other");
        assert!(away(&r, 1));
    }
    assert!(r.set_mesh_deform_motion(1, &p0, &p0, &[], &[]) && !r.deforms(1), "it stands still");
}

#[test]
fn a_sculpt_step_and_a_rig_take_it_back() {
    let Some(mut r) = renderer() else { return };
    let mut shapes: Vec<_> = (0..2).map(|k| sheet(k as f32)).collect();
    r.set_mesh(1, mesh(1, &shapes[0]));
    r.set_mesh(2, mesh(2, &shapes[1]));
    holds(&mut r, 1, &shapes[0], "sent");
    assert!(away(&r, 1) && away(&r, 2));
    // the first step reads it back, the next ones write what is here
    for k in 0..3u32 {
        let mut v = shapes[0].0[(7 + k) as usize];
        v.pos[2] = 9.0 + k as f32;
        shapes[0].0[(7 + k) as usize] = v;
        assert!(r.update_mesh_verts(1, &[(7 + k, 1)], &[v]));
        holds(&mut r, 1, &shapes[0], "a step");
        assert!(!away(&r, 1));
    }
    // a rig bends it where it lies: no copy is kept, and off the rig the host sends it again
    let n = N * N;
    let mut d = RigDesc { key: 5, points: n as u32, influences: 1, joints: 1, ..Default::default() };
    for (slot, list) in [
        (crate::deform_gpu::REST, shapes[1].0.iter().flat_map(|v| [v.pos[0], v.pos[1], v.pos[2], 1.0]).map(f32::to_bits).collect()),
        (2, vec![0u32; n]),
        (3, vec![1.0f32.to_bits(); n]),
    ] {
        let list: Vec<u32> = list;
        d.lists[slot] = (d.words.len() as u32, list.len() as u32);
        d.words.extend(list);
    }
    assert!(d.sound());
    let point: Vec<u32> = (0..n as u32).collect();
    if !r.set_rig(3, Arc::new(d)) {
        eprintln!("this card holds no rig: skipped");
        return;
    }
    assert!(!r.set_mesh_rig(2, Some(3), 5, &point[1..], false), "another count of points");
    assert!(away(&r, 2), "refused, it stays where it is");
    assert!(r.set_mesh_rig(2, Some(3), 5, &point, false));
    let moved = |x: f32| -> Vec<[f32; 3]> { shapes[1].0.iter().map(|v| [v.pos[0] + x, v.pos[1], v.pos[2]]).collect() };
    let pose = |x: f32| {
        // (deform_common.slang DeformJoint: three rows of its move, its turn)
        let joint = [1.0, 0.0, 0.0, x, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        let steps = vec![RigStep { palette: vec![joint], ..Default::default() }];
        Arc::new(RigPose { steps, base: None, bounds: [-100.0, -100.0, -100.0, 100.0, 100.0, 100.0] })
    };
    let bent = |r: &mut RtRenderer, x: f32, what: &str| {
        let now = r.read_mesh_vertices(2).unwrap();
        for ((v, p), was) in now.iter().zip(moved(x)).zip(&shapes[1].0) {
            assert!((0..3).all(|k| (v.pos[k] - p[k]).abs() < 1e-4), "{what}: {:?} is not {p:?}", v.pos);
            assert_eq!(v.uv0, was.uv0, "{what}");
        }
        assert!(away(r, 2), "{what}: no copy here");
        assert_eq!(r.triangles_now(2).unwrap().1[..], shapes[1].1[..], "{what}");
    };
    for x in [1.0, 2.0] {
        assert!(r.set_rig_pose(3, pose(x)));
        bent(&mut r, x, "posed");
    }
    // a pose in the same picture as an upload, and buffers given back
    assert!(r.set_rig_pose(3, pose(3.0)));
    r.remove_mesh(1);
    bent(&mut r, 3.0, "with an upload");
    r.place_geometry_anew().unwrap();
    r.finish_upload().unwrap();
    bent(&mut r, 3.0, "made anew");
    // put on again by another list of points: nothing is uploaded
    assert!(r.set_mesh_rig(2, Some(3), 6, &point, false));
    assert!(!r.scene_dirty);
    bent(&mut r, 3.0, "put on again");
    assert!(r.set_mesh_rig(2, None, 0, &[], false));
    r.set_mesh(2, mesh(2, &shapes[1]));
    holds(&mut r, 2, &shapes[1], "its rig off, sent again");
}

#[test]
fn a_step_of_a_drag_is_queued_ahead_of_the_frame_and_nobody_waits() {
    let Some(mut r) = renderer() else { return };
    let mut shape = sheet(0.0);
    r.set_mesh(1, mesh(1, &shape));
    r.set_mesh(2, mesh(2, &sheet(1.0)));
    r.rebuild_scene_if_dirty().unwrap();
    let mut step = |r: &mut RtRenderer, z: f32| {
        shape.0[7].pos[2] = z;
        assert!(r.update_mesh_verts(1, &[(7, 1)], &[shape.0[7]]));
        r.rebuild_scene_if_dirty().unwrap();
        shape.clone()
    };
    // the first one builds a BLAS that can be refitted, once
    step(&mut r, 1.0);
    r.ctx.wait_in_flight().unwrap();
    for k in 0..5 {
        let (waited, tlas) = (r.ctx.waited_for(), r.tlas.as_ref().unwrap().handle);
        step(&mut r, 2.0 + k as f32);
        assert_eq!(r.ctx.waited_for(), waited, "step {k}: the vertices, the refit, the TLAS and the instances are all queued");
        assert!(r.ctx.queued_ahead() && !r.tlas_dirty && r.blas_refit_pending.is_empty());
        assert_eq!(r.tlas.as_ref().unwrap().handle, tlas, "where it was");
        // an item moved, no BLAS touched
        assert!(r.set_mesh_transforms(2, vec![Mat4::from_translation(Vec3::new(k as f32 + 1.0, 0.0, 0.0))]));
        r.rebuild_scene_if_dirty().unwrap();
        assert_eq!(r.ctx.waited_for(), waited, "step {k}: an item moved");
    }
    // whoever is about to free what they write waits for them, once
    r.ctx.wait_in_flight().unwrap();
    assert!(!r.ctx.queued_ahead());
    let now = step(&mut r, 9.0);
    holds(&mut r, 1, &now, "after the drag");
}

#[test]
fn a_clay_is_patched_where_it_lies_and_keeps_no_copy() {
    let Some(mut r) = renderer() else { return };
    let (mut clay, still) = (sheet(0.0), sheet(1.0));
    let mut m = mesh(1, &clay);
    m.mask_shade = vec![1.0; N * N];
    r.set_mesh(1, m);
    r.set_mesh(2, mesh(2, &still));
    holds(&mut r, 1, &clay, "sent");
    assert!(away(&r, 1));
    let mut dab = |r: &mut RtRenderer, id: u64, first: u32, count: u32, z: f32| {
        let new: Vec<GpuVertex> = (first..first + count)
            .map(|k| {
                let mut v = clay.0[k as usize];
                v.pos[2] = z;
                v
            })
            .collect();
        clay.0[first as usize..(first + count) as usize].copy_from_slice(&new);
        let turned = [clay.1[1], clay.1[2], clay.1[0]];
        clay.1[..3].copy_from_slice(&turned);
        let p = MeshPatch {
            vertices: Runs { at: &[(first, count)], data: &new },
            indices: Runs { at: &[(0, 3)], data: &turned },
            shade: &vec![0.5; if id == 1 { count as usize } else { 0 }],
        };
        assert!(r.patch_mesh(id, &p));
        clay.clone()
    };
    // two dabs over each other between two pictures, read before they are laid and after
    dab(&mut r, 1, 10, 20, 3.0);
    let now = dab(&mut r, 1, 20, 30, 4.0);
    assert!(away(&r, 1) && !r.scene_dirty && r.clay_patches.has(1));
    let (v, i) = r.triangles_now(1).unwrap();
    assert!(same_bytes(&v, &now.0) && i[..] == now.1[..], "with the runs that wait");
    drop((v, i));
    r.flush_clay_patches();
    assert!(!r.scene_dirty && r.clay_patches.is_empty() && away(&r, 1));
    holds(&mut r, 1, &now, "laid");
    // a dab in the same picture as an upload: it moves with the clay
    let now = dab(&mut r, 1, 5, 9, 5.0);
    r.remove_mesh(2);
    holds(&mut r, 1, &now, "with an upload");
    assert!(away(&r, 1));
    // one that shares its place with another of its shape gets a place of its own
    r.set_mesh(3, mesh(3, &now));
    holds(&mut r, 3, &now, "sent beside it");
    r.set_mesh(4, mesh(4, &now));
    holds(&mut r, 4, &now, "its twin");
    assert!(r.stamps.shared(4) && away(&r, 4));
    let after = dab(&mut r, 4, 0, 4, 6.0);
    assert!(r.scene_dirty, "no patch where the other lies");
    holds(&mut r, 4, &after, "dabbed");
    holds(&mut r, 3, &now, "the other stays");
    holds(&mut r, 1, &now, "the other stays");
    assert!(away(&r, 4));
    // the runs that wait when the buffers are given back are not lost
    let now = dab(&mut r, 4, 40, 6, 7.0);
    r.place_geometry_anew().unwrap();
    r.finish_upload().unwrap();
    holds(&mut r, 4, &now, "made anew");
}

#[test]
fn a_stroke_the_card_draws_is_never_taken_for_the_clays_own_triangles() {
    use crate::clay_card::{ClayDraw, ClayOp, MAKE, WRITE};
    let Some(mut r) = renderer() else { return };
    // room for a brick, as the host keeps it: triangles that aren't there
    let (mut clay, still) = (sheet(0.0), sheet(1.0));
    let (v_first, t_first) = (clay.0.len() as u32, clay.1.len() as u32 / 3);
    clay.0.extend(vec![clay.0[0]; 8]);
    clay.1.extend([0; 12]);
    for id in [1, 2] {
        r.set_mesh(id, mesh(id as u32, &clay));
        holds(&mut r, id, &clay, "sent");
    }
    r.set_mesh(3, mesh(3, &still));
    holds(&mut r, 3, &still, "sent");
    assert!(r.stamps.shared(1) && away(&r, 1) && away(&r, 2));
    if r.clay_card_room().is_none() {
        eprintln!("no clay on this card: skipped");
        return;
    }
    // one brick of one triangle (brick_extract.comp's slot), and the list that names it
    let mut slot = vec![0u32; 2308];
    (slot[0], slot[1]) = (3, 1);
    for k in 0..3 {
        slot[4 + k * 4..7 + k * 4].copy_from_slice(&[k as f32, 2.0, 3.0].map(f32::to_bits));
        slot[1540] |= (k as u32) << (10 * k);
    }
    slot.push(0);
    let data: Vec<u8> = bytemuck::cast_slice(&slot).to_vec();
    let op = |kind, id, bytes, data| ClayOp { kind, id, bytes, data, ..Default::default() };
    let ops = [op(MAKE, 1, 9232, 0), op(MAKE, 2, 4, 0), op(WRITE, 1, 9232, 0), op(WRITE, 2, 4, 9232)];
    let draw = ClayDraw { mesh: 1, list: 2, bricks: 1, v_first, v_room: 8, t_first, t_room: 4, lo: [0.0, 2.0, 3.0], hi: [2.0, 2.0, 3.0] };
    assert!(r.clay_run(1, &ops, &data, &draw));
    let drawn = |r: &RtRenderer, id: u64| -> Vec<u32> {
        let at = r.scene_ranges.iter().find(|x| x.mesh_id == id).unwrap().i_off as u64;
        r.index_buf.as_ref().unwrap().read(&r.ctx, at * Stream::Indices.unit(), clay.1.len()).unwrap()
    };
    let brick = [v_first, v_first + 1, v_first + 2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let own = t_first as usize * 3;
    let shown = |r: &mut RtRenderer, what: &str| {
        r.rebuild_raster_geometry().unwrap();
        assert_eq!(drawn(r, 1)[own..], brick, "{what}: the brick is drawn");
        assert_eq!(r.triangles_now(1).unwrap().1[..], clay.1[..], "{what}: and is none of the clay's own");
        assert_eq!(drawn(r, 2), clay.1, "{what}: its twin has none of it");
    };
    shown(&mut r, "a stroke begun");
    assert!(away(&r, 1) && !r.stamps.shared(1));
    r.remove_mesh(3);
    shown(&mut r, "moved with an upload");
    assert!(r.mesh_here(1));
    assert_eq!(r.meshes[&1].indices.all().unwrap()[..], clay.1[..], "brought home");
    r.scene_dirty = true;
    shown(&mut r, "written anew");
    // the stroke is over: the range is the host's again
    let new = [0, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    assert!(r.clay_run(1, &[], &[], &ClayDraw::default()));
    let p = MeshPatch { vertices: Runs { at: &[], data: &[] }, indices: Runs { at: &[(own as u32, 12)], data: &new }, shade: &[] };
    assert!(r.patch_mesh(1, &p));
    r.rebuild_raster_geometry().unwrap();
    assert_eq!(drawn(&r, 1)[own..], new);
    assert_eq!(r.triangles_now(1).unwrap().1[own..], new, "its own triangles are read");
}

#[test]
fn a_mesh_sent_in_shares_is_the_mesh_sent_whole() {
    let Some(mut r) = renderer() else { return };
    let (clay, other) = (sheet(0.0), sheet(1.0));
    let blank = |id: u32, (v, i): &(Vec<GpuVertex>, Vec<u32>)| MeshCpu {
        vertices: crate::held::Held::zeros(v.len()),
        indices: crate::held::Held::zeros(i.len()),
        ..mesh(id, &other)
    };
    let zeros = (vec![<GpuVertex as bytemuck::Zeroable>::zeroed(); clay.0.len()], vec![0u32; clay.1.len()]);
    let share = |r: &mut RtRenderer, id: u64, v: (usize, usize), i: (usize, usize)| {
        let run = |(from, to): (usize, usize)| if to > from { vec![(from as u32, (to - from) as u32)] } else { vec![] };
        let (vat, iat) = (run(v), run(i));
        let p = MeshPatch {
            vertices: Runs { at: &vat, data: &clay.0[v.0..v.1] },
            indices: Runs { at: &iat, data: &clay.1[i.0..i.1] },
            shade: &[],
        };
        assert!(r.patch_mesh(id, &p));
    };
    r.set_mesh(2, mesh(2, &other));
    r.rebuild_raster_geometry().unwrap();
    assert!(r.set_mesh_blank(1, blank(1, &clay), box_of(&clay.0)));
    assert!(!r.set_mesh_blank(3, mesh(3, &clay), box_of(&clay.0)), "one that has its triangles is set as any");
    r.rebuild_raster_geometry().unwrap();
    assert!(away(&r, 1) && !r.meshes[&1].blank(), "its place is the card's, cleared");
    holds(&mut r, 1, &zeros, "nothing sent yet");
    let (nv, ni) = (clay.0.len(), clay.1.len());
    share(&mut r, 1, (0, 40), (0, 0));
    r.rebuild_raster_geometry().unwrap();
    share(&mut r, 1, (40, nv), (0, ni / 2));
    // moved with an upload half way
    r.set_mesh(4, mesh(4, &sheet(4.0)));
    r.remove_mesh(2);
    r.rebuild_raster_geometry().unwrap();
    share(&mut r, 1, (0, 0), (ni / 2, ni));
    r.rebuild_raster_geometry().unwrap();
    assert!(away(&r, 1), "no copy of it was made here");
    holds(&mut r, 1, &clay, "all of it sent");
    assert_eq!(r.mesh_local_aabb[&1], (nv, box_of(&clay.0)));
    // a share that comes before its place is on the card, and one read before it
    assert!(r.set_mesh_blank(5, blank(5, &clay), box_of(&clay.0)));
    share(&mut r, 5, (0, nv), (0, ni));
    r.rebuild_raster_geometry().unwrap();
    holds(&mut r, 5, &clay, "sent at once");
    assert!(r.set_mesh_blank(6, blank(6, &clay), box_of(&clay.0)) && r.mesh_here(6));
    assert!(same_bytes(r.meshes[&6].vertices.all().unwrap(), &zeros.0), "zeros, brought here");
}

#[test]
fn custom_primvars_lie_on_the_card_alone_and_the_same_ones_once() {
    use crate::types::{RtMeshPrimvarDesc, PRIMVAR_VERTEX};
    let Some(mut r) = renderer() else { return };
    let values = |n: usize, seed: f32| -> Vec<[f32; 4]> { (0..n).map(|i| [i as f32, seed, 0.5, 1.0]).collect() };
    let desc = |n: usize| vec![RtMeshPrimvarDesc { hash_lo: 7, domain: PRIMVAR_VERTEX, components: 3, data_count: n as u32, ..Default::default() }];
    let on_card = |r: &RtRenderer, id: u64| -> Vec<[f32; 4]> {
        let p = &r.mesh_primvars[&id];
        assert!(p.data.away(), "no copy of {id}'s here");
        let at = r.attr_room.off(p.stamp).unwrap();
        r.attr_data_buf.as_ref().unwrap().read(&r.ctx, at as u64 * 16, p.data.len()).unwrap()
    };
    let n = N * N;
    for id in 1..=3 {
        r.set_mesh(id, mesh(id as u32, &sheet(id as f32)));
    }
    // two with the same values, one with others
    for (id, seed) in [(1, 1.0), (2, 1.0), (3, 3.0)] {
        assert!(r.set_mesh_primvars(id, desc(n), values(n, seed)));
    }
    r.rebuild_raster_geometry().unwrap();
    for (id, seed) in [(1, 1.0), (2, 1.0), (3, 3.0)] {
        assert_eq!(on_card(&r, id), values(n, seed));
    }
    let place = |r: &RtRenderer, id: u64| r.attr_room.off(r.mesh_primvars[&id].stamp);
    assert_eq!(place(&r, 1), place(&r, 2));
    assert_ne!(place(&r, 1), place(&r, 3));
    // one of the two goes: the other keeps the place
    r.remove_mesh(1);
    r.rebuild_raster_geometry().unwrap();
    assert_eq!(on_card(&r, 2), values(n, 1.0));
    // more than the buffer holds: the rest goes over to the new one on the card
    let had = r.attr_data_buf.as_ref().unwrap().size;
    let many = had as usize / 16 + 1;
    r.set_mesh(4, mesh(4, &sheet(4.0)));
    assert!(r.set_mesh_primvars(4, desc(many), values(many, 4.0)));
    r.rebuild_raster_geometry().unwrap();
    assert!(r.attr_data_buf.as_ref().unwrap().size > had);
    for (id, count, seed) in [(2, n, 1.0), (3, n, 3.0), (4, many, 4.0)] {
        assert_eq!(on_card(&r, id), values(count, seed), "moved");
    }
    // read back when there is no room for two buffers
    let room = r.attr_room.clone();
    r.primvars_come_back(&room).unwrap();
    assert_eq!(r.mesh_primvars[&3].data.all().unwrap()[..], values(n, 3.0)[..]);
}
