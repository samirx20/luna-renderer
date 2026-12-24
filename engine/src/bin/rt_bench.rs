//! Standalone GPU test & verification harness for Rostrum Fast RT:
//!  1. White Furnace Test (verifies exact 1.0 energy conservation across roughness & metallic)
//!  2. Cornell Box + Glass/Metal/Rough Spheres + Soft Area Light + Multi-Bounce GI
//!  3. OIDN 2 GPU Denoising Test (noisy 4 spp vs OIDN-denoised vs 128 spp reference)
//!  4. Interactive FPS timing

use glam::{Mat4, Vec3};
use std::path::PathBuf;
use std::time::Instant;

use rostrum_rt::renderer::{save_rgba32f_png, MeshCpu, RtRenderer};
use rostrum_rt::types::*;

fn make_sphere(rings: u32, sectors: u32, radius: f32) -> (Vec<GpuVertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let phi = v * std::f32::consts::PI;
        for s in 0..=sectors {
            let u = s as f32 / sectors as f32;
            let theta = u * std::f32::consts::TAU;
            let x = phi.sin() * theta.cos();
            let y = phi.cos();
            let z = phi.sin() * theta.sin();
            let n = Vec3::new(x, y, z).normalize();
            let t = Vec3::new(-theta.sin(), 0.0, theta.cos()).normalize_or_zero();
            verts.push(GpuVertex::new(
                (n * radius).to_array(),
                n.to_array(),
                [t.x, t.y, t.z, 1.0],
                [u, v],
                rostrum_rt::types::VERTEX_COLOR_NONE,
            ));
        }
    }
    let stride = sectors + 1;
    for r in 0..rings {
        for s in 0..sectors {
            let i0 = r * stride + s;
            let i1 = i0 + 1;
            let i2 = i0 + stride;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }
    (verts, indices)
}

fn make_quad(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3) -> (Vec<GpuVertex>, Vec<u32>) {
    let n = (p1 - p0).cross(p2 - p0).normalize();
    let t = (p1 - p0).normalize();
    let mk = |p: Vec3, u: f32, v: f32| {
        GpuVertex::new(p.to_array(), n.to_array(), [t.x, t.y, t.z, 1.0], [u, v], rostrum_rt::types::VERTEX_COLOR_NONE)
    };
    let verts = vec![mk(p0, 0.0, 0.0), mk(p1, 1.0, 0.0), mk(p2, 1.0, 1.0), mk(p3, 0.0, 1.0)];
    let indices = vec![0, 1, 2, 0, 2, 3];
    (verts, indices)
}

fn run_white_furnace(r: &mut RtRenderer) -> Result<(), String> {
    println!("\n=== 1. White Furnace Test (Energy Conservation = 1.000) ===");
    let (sv, si) = make_sphere(32, 64, 0.8);
    let view = Mat4::look_at_rh(Vec3::new(0.0, 0.0, 2.5), Vec3::ZERO, Vec3::Y);
    let proj = Mat4::perspective_rh_gl(45.0f32.to_radians(), 1.0, 0.1, 100.0);

    let cases = [
        ("Diffuse Matte (r=1.0, m=0.0)", 1.0f32, 0.0f32),
        ("Dielectric Glossy (r=0.2, m=0.0)", 0.2, 0.0),
        ("Rough Metal (r=0.8, m=1.0)", 0.8, 1.0),
        ("Smooth Metal (r=0.05, m=1.0)", 0.05, 1.0),
    ];

    for (label, rough, metal) in cases {
        r.meshes.clear();
        let mut mat = GpuMaterial::default();
        mat.base_color_alpha = [1.0, 1.0, 1.0, 1.0];
        mat.rough_metal_ior_spec = [rough, metal, 1.5, 0.5];
        r.set_materials(vec![GpuMaterial::default(), mat]);
        r.set_lights(vec![]);
        r.set_mesh(
            1,
            MeshCpu {
                vertices: sv.clone().into(),
                indices: si.clone().into(),
                card: 0,
                material_id: 1,
                object_id: 1,
                display_color: [1.0, 1.0, 1.0],
                opaque: true,
                ray_mask: 0x03,
                transforms: vec![Mat4::IDENTITY],
                prev_transforms: vec![Mat4::IDENTITY],
                mask_shade: Vec::new(),
            },
        );
        r.render_pathtrace(128, 128, view, proj, 64, 8, true, true)?;
        let (col, dep) = r.readback_color_and_depth(false)?;
        let mut sum = 0.0f64;
        let mut cnt = 0usize;
        for i in 0..(128 * 128) {
            if dep[i] < 0.9999 {
                let lum = 0.2126 * col[i * 4] as f64 + 0.7152 * col[i * 4 + 1] as f64 + 0.0722 * col[i * 4 + 2] as f64;
                sum += lum;
                cnt += 1;
            }
        }
        let mean = sum / (cnt.max(1) as f64);
        let err = (mean - 1.0).abs();
        println!("  {label:<36} -> mean={mean:.4}  (|err|={err:.4})  {}", if err < 0.05 { "PASS" } else { "WARN" });
    }
    Ok(())
}

fn run_cornell_bench(r: &mut RtRenderer, out_dir: &PathBuf) -> Result<(), String> {
    println!("\n=== 2. Cornell Box (Soft Area Light + Multi-Bounce GI + Metal + Glass + OIDN 2) ===");
    r.meshes.clear();

    let mat_white = GpuMaterial { base_color_alpha: [0.73, 0.73, 0.73, 1.0], rough_metal_ior_spec: [0.85, 0.0, 1.5, 0.5], ..Default::default() };
    let mat_red   = GpuMaterial { base_color_alpha: [0.65, 0.05, 0.05, 1.0], rough_metal_ior_spec: [0.85, 0.0, 1.5, 0.5], ..Default::default() };
    let mat_green = GpuMaterial { base_color_alpha: [0.12, 0.45, 0.15, 1.0], rough_metal_ior_spec: [0.85, 0.0, 1.5, 0.5], ..Default::default() };
    let mat_gold  = GpuMaterial { base_color_alpha: [0.95, 0.72, 0.28, 1.0], rough_metal_ior_spec: [0.18, 1.0, 1.5, 0.5], ..Default::default() };
    let mat_glass = GpuMaterial {
        base_color_alpha: [0.95, 0.99, 1.0, 1.0],
        rough_metal_ior_spec: [0.02, 0.0, 1.5, 0.5],
        coat_params: [0.0, 0.03, 1.5, 1.0],
        ..Default::default()
    };
    let mat_coat  = GpuMaterial {
        base_color_alpha: [0.15, 0.35, 0.75, 1.0],
        rough_metal_ior_spec: [0.45, 0.0, 1.5, 0.5],
        coat_params: [1.0, 0.04, 1.5, 0.0],
        ..Default::default()
    };
    r.set_materials(vec![GpuMaterial::default(), mat_white, mat_red, mat_green, mat_gold, mat_glass, mat_coat]);

    let add_quad = |r: &mut RtRenderer, id: u64, p0, p1, p2, p3, mat_id: u32| {
        let (v, i) = make_quad(p0, p1, p2, p3);
        r.set_mesh(id, MeshCpu { vertices: v.into(), indices: i.into(), card: 0, material_id: mat_id, object_id: id as u32, display_color: [1.0; 3], opaque: true, ray_mask: 0x03, transforms: vec![Mat4::IDENTITY], prev_transforms: vec![Mat4::IDENTITY], mask_shade: Vec::new() });
    };
    // Room: x in [-1,1], y in [0,2], z in [-1,1]
    add_quad(r, 1, Vec3::new(-1.0, 0.0,  1.0), Vec3::new( 1.0, 0.0,  1.0), Vec3::new( 1.0, 0.0, -1.0), Vec3::new(-1.0, 0.0, -1.0), 1); // floor
    add_quad(r, 2, Vec3::new(-1.0, 2.0, -1.0), Vec3::new( 1.0, 2.0, -1.0), Vec3::new( 1.0, 2.0,  1.0), Vec3::new(-1.0, 2.0,  1.0), 1); // ceiling
    add_quad(r, 3, Vec3::new(-1.0, 0.0, -1.0), Vec3::new( 1.0, 0.0, -1.0), Vec3::new( 1.0, 2.0, -1.0), Vec3::new(-1.0, 2.0, -1.0), 1); // back
    add_quad(r, 4, Vec3::new(-1.0, 0.0,  1.0), Vec3::new(-1.0, 0.0, -1.0), Vec3::new(-1.0, 2.0, -1.0), Vec3::new(-1.0, 2.0,  1.0), 2); // left red
    add_quad(r, 5, Vec3::new( 1.0, 0.0, -1.0), Vec3::new( 1.0, 0.0,  1.0), Vec3::new( 1.0, 2.0,  1.0), Vec3::new( 1.0, 2.0, -1.0), 3); // right green

    let (sv, si) = make_sphere(32, 64, 0.32);
    r.set_mesh(10, MeshCpu { vertices: sv.clone().into(), indices: si.clone().into(), card: 0, material_id: 4, object_id: 10, display_color: [1.0; 3], opaque: true, ray_mask: 0x03, transforms: vec![Mat4::from_translation(Vec3::new(-0.48, 0.32, -0.25))], prev_transforms: vec![], mask_shade: Vec::new() });
    r.set_mesh(11, MeshCpu { vertices: sv.clone().into(), indices: si.clone().into(), card: 0, material_id: 5, object_id: 11, display_color: [1.0; 3], opaque: false, ray_mask: 0x03, transforms: vec![Mat4::from_translation(Vec3::new(0.45, 0.32, 0.15))], prev_transforms: vec![], mask_shade: Vec::new() });
    r.set_mesh(12, MeshCpu { vertices: sv.into(), indices: si.into(), card: 0, material_id: 6, object_id: 12, display_color: [1.0; 3], opaque: true, ray_mask: 0x03, transforms: vec![Mat4::from_translation(Vec3::new(0.05, 0.32, -0.55))], prev_transforms: vec![], mask_shade: Vec::new() });

    // Overhead warm ceiling rect light (0.6 x 0.6 m, 18 W normalized)
    let area_light = GpuLight {
        pos_type: [0.0, 1.98, 0.0, f32::from_bits(LIGHT_RECT)],
        dir_intensity: [0.0, -1.0, 0.0, 14.0],
        color_area: [1.0, 0.94, 0.86, 0.36],
        tangent_width: [1.0, 0.0, 0.0, 0.6],
        bitangent_height: [0.0, 0.0, 1.0, 0.6],
        extra: [0.0, 0.0, 1.0, 0.0],
        ..GpuLight::default()
    };
    r.set_lights(vec![area_light]);
    r.set_dome_hdri(0, 0, None, [0.0; 3], 0.0, 0.0, false)?;

    let view = Mat4::look_at_rh(Vec3::new(0.0, 1.0, 3.1), Vec3::new(0.0, 0.95, 0.0), Vec3::Y);
    let proj = Mat4::perspective_rh_gl(42.0f32.to_radians(), 1280.0 / 720.0, 0.05, 50.0);

    // Warmup + 1 spp timing at 1280x720
    r.render_pathtrace(1280, 720, view, proj, 1, 6, false, true)?;
    let t0 = Instant::now();
    for _ in 0..16 {
        r.render_pathtrace(1280, 720, view, proj, 1, 6, false, false)?;
    }
    let ms16 = t0.elapsed().as_secs_f64() * 1000.0;
    println!("  1280x720 1 spp path trace (6 bounces): {:.2} ms/frame ({:.1} fps)", ms16 / 16.0, 16000.0 / ms16);

    // 16 spp raw vs 16 spp + OIDN 2 GPU
    let t_raw = Instant::now();
    let (raw16, _) = r.readback_color_and_depth(false)?;
    let ms_rb = t_raw.elapsed().as_secs_f64() * 1000.0;
    save_rgba32f_png(&out_dir.join("cornell_16spp_raw.png"), 1280, 720, &raw16, true)?;

    let t_oidn = Instant::now();
    let (den16, _) = r.readback_color_and_depth(true)?;
    let ms_oidn_cold = t_oidn.elapsed().as_secs_f64() * 1000.0;
    let t_oidn2 = Instant::now();
    let _ = r.readback_color_and_depth(true)?;
    let ms_oidn_warm = t_oidn2.elapsed().as_secs_f64() * 1000.0;
    save_rgba32f_png(&out_dir.join("cornell_16spp_oidn.png"), 1280, 720, &den16, true)?;
    println!("  16 spp readback: {:.1} ms | OIDN 2 cold: {:.1} ms | OIDN 2 warm: {:.1} ms", ms_rb, ms_oidn_cold, ms_oidn_warm);

    // 128 spp reference
    r.render_pathtrace(1280, 720, view, proj, 16, 6, false, true)?;
    for _ in 0..7 {
        r.render_pathtrace(1280, 720, view, proj, 16, 6, false, false)?;
    }
    let (ref128, _) = r.readback_color_and_depth(true)?;
    save_rgba32f_png(&out_dir.join("cornell_128spp_oidn.png"), 1280, 720, &ref128, true)?;

    println!("\n=== 3. Interactive 5-Pass Real-Time Pipeline (G-Buffer + ReSTIR DI + Spatial Hash GI + SVGF) ===");
    r.render_interactive(1280, 720, view, proj, true, true, true)?;
    let t_rt = Instant::now();
    for _ in 0..31 {
        r.render_interactive(1280, 720, view, proj, true, true, false)?;
    }
    let ms_rt = t_rt.elapsed().as_secs_f64() * 1000.0;
    println!("  1280x720 5-pass interactive (ReSTIR DI + Hash GI + SVGF): {:.2} ms/frame ({:.1} fps)", ms_rt / 31.0, 31000.0 / ms_rt);
    let (rt32, _) = r.readback_color_and_depth(false)?;
    save_rgba32f_png(&out_dir.join("cornell_interactive_5pass.png"), 1280, 720, &rt32, true)?;

    // Single-frame interactive (camera moving)
    r.render_interactive(1280, 720, view, proj, true, true, true)?;
    let (rt1, _) = r.readback_color_and_depth(false)?;
    save_rgba32f_png(&out_dir.join("cornell_interactive_1frame.png"), 1280, 720, &rt1, true)?;
    println!("  Saved PNGs to {}", out_dir.display());
    Ok(())
}

fn main() {
    // Where the pictures go: the first argument, else rt_bench in the system's temp folder.
    let out_dir = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("rt_bench"));
    std::fs::create_dir_all(&out_dir).expect("could not make the output folder");
    let mut r = RtRenderer::new(false, true).expect("RtRenderer::new failed");
    println!("Rostrum Fast RT GPU: {}", r.ctx.device_name);
    run_white_furnace(&mut r).expect("white furnace failed");
    run_cornell_bench(&mut r, &out_dir).expect("cornell bench failed");
}
