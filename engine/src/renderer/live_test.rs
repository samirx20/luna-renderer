//! What the live Rendered view keeps from one frame to the next. On a card with ray tracing; skipped without one.

use super::*;
use crate::types::VERTEX_COLOR_NONE;

const W: u32 = 96;
const H: u32 = 64;

/// A floor under a lamp, seen by a camera that goes sideways.
fn scene(r: &mut RtRenderer) {
    let corner = |x: f32, z: f32| GpuVertex::new([x, 0.0, z], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0; 2], VERTEX_COLOR_NONE);
    r.set_mesh(
        1,
        MeshCpu {
            vertices: vec![corner(-9.0, -9.0), corner(-9.0, 9.0), corner(9.0, 9.0), corner(9.0, -9.0)].into(),
            indices: vec![0, 1, 2, 0, 2, 3].into(),
            card: 0,
            material_id: 0,
            object_id: 1,
            display_color: [1.0; 3],
            opaque: true,
            ray_mask: 0xFF,
            transforms: vec![Mat4::IDENTITY],
            prev_transforms: vec![Mat4::IDENTITY],
            mask_shade: Vec::new(),
        },
    );
    r.set_lights(vec![lamp(0.0)]);
}

fn lamp(x: f32) -> GpuLight {
    GpuLight {
        pos_type: [x, 2.0, 0.0, f32::from_bits(LIGHT_SPHERE)],
        dir_intensity: [0.0, -1.0, 0.0, 20.0],
        color_area: [1.0, 1.0, 1.0, 0.5],
        tangent_width: [1.0, 0.0, 0.0, 0.2],
        ..GpuLight::default()
    }
}

/// While the camera moves every pixel reuses another's sample of the last frame: those stay as they were until the frame
/// after, or a pixel would read what another has just written.
#[test]
fn a_frame_leaves_the_last_ones_reservoirs_alone() {
    let mut r = match RtRenderer::new(false) {
        Ok(r) if r.ctx.supports_rt => r,
        _ => return eprintln!("no ray tracing: skipped"),
    };
    scene(&mut r);
    r.set_view_mode(ViewMode::Rendered);
    r.set_viewport_dlss_mode(crate::dlss_rr::ViewportDlssMode::Off);
    let proj = Mat4::perspective_rh_gl(45.0f32.to_radians(), W as f32 / H as f32, 0.05, 50.0);
    let px = (W * H) as usize;
    let mut last: Option<(u32, Vec<DiReservoir>)> = None;
    let mut most = Vec::new();
    for k in 0..5 {
        let at = Vec3::new(k as f32 * 0.4, 0.0, 0.0);
        let view = Mat4::look_at_rh(at + Vec3::new(0.0, 3.0, 5.0), at, Vec3::Y);
        let half = r.gi_parity;
        r.render_interactive(W, H, view, proj, false, true, k == 0).unwrap();
        assert_ne!(r.gi_parity, half, "the next frame's is the other half");
        let all: Vec<DiReservoir> = r.di_res.as_ref().unwrap().read(&r.ctx, 0, 2 * px).unwrap();
        let of = |h: u32| &all[h as usize * px..(h as usize + 1) * px];
        if let Some((was, held)) = &last {
            assert_eq!(*was, half ^ 1);
            assert!(same_bytes(of(*was), held), "frame {k} wrote in the last one's half");
        }
        most.push(of(half).iter().map(|d| d.m).max().unwrap());
        last = Some((half, of(half).to_vec()));
    }
    assert!(most[1] > most[0] && most[4] > most[1], "a moving view reuses what it had: {most:?}");
}

/// Every pixel of a moving view reads the denoiser's history of others: were it written in the same pass, the picture would
/// be as the card happened to run them. Drawn again from the start it is the same to the bit.
#[test]
fn a_moving_view_drawn_again_is_the_same_picture() {
    let mut r = match RtRenderer::new(false) {
        Ok(r) if r.ctx.supports_rt => r,
        _ => return eprintln!("no ray tracing: skipped"),
    };
    scene(&mut r);
    r.set_view_mode(ViewMode::Rendered);
    r.set_viewport_dlss_mode(crate::dlss_rr::ViewportDlssMode::Off);
    let proj = Mat4::perspective_rh_gl(45.0f32.to_radians(), W as f32 / H as f32, 0.05, 50.0);
    // (five: the second time the reservoirs' halves are the other way round)
    let mut drawn = || {
        for k in 0..5 {
            let at = Vec3::new(k as f32 * 0.4, 0.0, 0.0);
            let view = Mat4::look_at_rh(at + Vec3::new(0.0, 3.0, 5.0), at, Vec3::Y);
            r.render_interactive(W, H, view, proj, false, true, k == 0).unwrap();
        }
        r.readback_color_and_depth(false).unwrap().0
    };
    let first = drawn();
    assert!(first.iter().any(|c| *c > 0.01) && first.iter().all(|c| c.is_finite()), "the lamp lights the floor");
    let again = drawn();
    let off = first.iter().zip(&again).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(off, 0, "of {} values", first.len());
}

/// A lamp dragged about a scene with a glowing mesh and a lit picture: the tables their points are drawn by are neither
/// made nor sent again, and the lights go into the buffers that are there.
#[test]
fn a_lamp_that_moves_leaves_the_light_tables_alone() {
    let mut r = match RtRenderer::new(false) {
        Ok(r) if r.ctx.supports_rt => r,
        _ => return eprintln!("no ray tracing: skipped"),
    };
    scene(&mut r);
    r.ensure_targets(W, H).unwrap();
    r.set_materials(vec![GpuMaterial { emission_strength: [1.0, 1.0, 1.0, 5.0], ..Default::default() }]);
    let picture: Vec<f32> = (0..8).flat_map(|i| [i as f32, 1.0, 1.0, 1.0]).collect();
    let tex = r.add_light_texture(4, 2, &picture);
    let screen = GpuLight {
        pos_type: [3.0, 2.0, 0.0, f32::from_bits(LIGHT_RECT)],
        bitangent_height: [0.0, 0.0, 1.0, 1.0],
        tex_ies: [tex, 0, TEX_NONE, 0],
        ..lamp(3.0)
    };
    // (where the lights say their tables lie: the mesh's, the picture's)
    let said = |r: &RtRenderer| {
        let of = |kind: u32| r.lights.iter().find(|l| l.pos_type[3].to_bits() == kind).unwrap();
        (of(LIGHT_EMISSIVE_MESH).tangent_width[3].to_bits(), of(LIGHT_RECT).tex_ies[1])
    };
    let bufs = |r: &RtRenderer| [&r.light_buf, &r.light_grid_buf, &r.light_tables_buf].map(|b| b.as_ref().unwrap().buffer);
    r.set_lights(vec![lamp(0.0), screen]);
    r.rebuild_scene_if_dirty().unwrap();
    // the floor's two shares, then the picture's sides, rows, columns and densities
    assert_eq!(said(&r), (1, 3));
    assert!(r.light_tables_buf.as_ref().unwrap().size >= (1 + 2 + 2 + 2 + 2 * 8) * 4);

    // (marked, so that tables laid again would show)
    let first = bufs(&r);
    r.light_tables.values_mut().for_each(|at| *at += 70);
    for k in 1..4 {
        r.set_lights(vec![lamp(k as f32 * 4.0 - 9.0), screen]);
        r.rebuild_scene_if_dirty().unwrap();
        assert_eq!(said(&r), (71, 73), "step {k}");
        assert!(bufs(&r) == first, "step {k} made a buffer");
        assert!(same_bytes(&r.light_held, &r.lights), "step {k}: the lights sent");
    }
    // the mesh moved: its shares are the same. Stretched they are others, and another picture has a table of its own
    assert!(r.set_mesh_transforms(1, vec![Mat4::from_translation(Vec3::X)]));
    r.rebuild_scene_if_dirty().unwrap();
    assert_eq!(said(&r), (71, 73));
    assert!(r.set_mesh_transforms(1, vec![Mat4::from_scale(Vec3::new(1.0, 1.0, 2.0))]));
    r.rebuild_scene_if_dirty().unwrap();
    assert_eq!(said(&r), (1, 3));
    r.light_tables.values_mut().for_each(|at| *at += 70);
    r.add_light_texture(4, 2, &picture);
    r.rebuild_scene_if_dirty().unwrap();
    assert_eq!(said(&r), (1, 3), "a new picture may lie in an old one's slot");

    // nothing glows and nothing shows a picture: no tables
    r.set_materials(Vec::new());
    r.set_lights(vec![lamp(0.0)]);
    r.rebuild_scene_if_dirty().unwrap();
    assert!(r.light_tables_buf.is_none() && r.light_tables.is_empty() && !r.has_emissive_meshes);
}
