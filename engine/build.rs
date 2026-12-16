use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_slangc() -> PathBuf {
    if let Ok(p) = env::var("SLANGC") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return pb;
        }
    }
    if let Ok(home) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
        let cand = PathBuf::from(home).join(".rostrum/tools/slang/bin/slangc.exe");
        if cand.is_file() {
            return cand;
        }
    }
    PathBuf::from("slangc")
}

fn compile_shader(slangc: &Path, shader_dir: &Path, out_dir: &Path, file: &str, entry: &str, out_name: &str, defines: &[&str]) {
    let src = shader_dir.join(file);
    let dst = out_dir.join(out_name);
    println!("cargo:rerun-if-changed={}", src.display());
    let mut cmd = Command::new(slangc);
    cmd.arg(&src)
        .arg("-I")
        .arg(shader_dir)
        .arg("-target")
        .arg("spirv")
        .arg("-profile")
        .arg("spirv_1_6")
        .arg("-capability")
        .arg("spvRayQueryKHR")
        .arg("-capability")
        .arg("spvShaderNonUniformEXT")
        .arg("-capability")
        .arg("spvGroupNonUniformBallot")
        .arg("-entry")
        .arg(entry)
        .arg("-stage")
        .arg("compute")
        .arg("-fvk-use-entrypoint-name")
        .arg("-matrix-layout-column-major")
        .arg("-O3");
    for d in defines {
        cmd.arg(format!("-D{d}"));
    }
    let status = cmd
        .arg("-o")
        .arg(&dst)
        .status()
        .unwrap_or_else(|e| panic!("failed to run slangc ({}): {e}", slangc.display()));
    assert!(
        status.success(),
        "slangc failed compiling {} ({})",
        src.display(),
        entry
    );
}

/// A raster.slang stage (vertex / fragment / its prefilter compute): no ray-query capability, so it also runs on GPUs
/// without hardware RT.
fn compile_graphics_shader(slangc: &Path, shader_dir: &Path, out_dir: &Path, file: &str, entry: &str, stage: &str, out_name: &str) {
    let src = shader_dir.join(file);
    let dst = out_dir.join(out_name);
    println!("cargo:rerun-if-changed={}", src.display());
    let status = Command::new(slangc)
        .arg(&src)
        .arg("-I")
        .arg(shader_dir)
        .arg("-target")
        .arg("spirv")
        .arg("-profile")
        .arg("spirv_1_6")
        .arg("-capability")
        .arg("spvShaderNonUniformEXT")
        .arg("-capability")
        .arg("spvGroupNonUniformBallot")
        .arg("-entry")
        .arg(entry)
        .arg("-stage")
        .arg(stage)
        .arg("-fvk-use-entrypoint-name")
        .arg("-matrix-layout-column-major")
        .arg("-O3")
        .arg("-o")
        .arg(&dst)
        .status()
        .unwrap_or_else(|e| panic!("failed to run slangc ({}): {e}", slangc.display()));
    assert!(status.success(), "slangc failed compiling {} ({entry}, {stage})", src.display());
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let slangc = find_slangc();

    println!("cargo:rerun-if-env-changed=SLANGC");
    println!("cargo:rerun-if-changed={}", shader_dir.display());
    for shared in ["common.slang", "bsdf.slang", "lights.slang", "svm.slang", "guide.slang", "ray_cones.slang", "pixel_filter.slang", "nanovdb_hdda.slang", "caustics_vcm.slang", "curves.slang", "decal_pt.slang"] {
        let p = shader_dir.join(shared);
        if p.exists() {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }

    // guide.slang's descriptor bindings in Luna's one set (its defaults collide with gUv1 at 50)
    const GUIDE_BINDINGS: [&str; 6] = [
        "GUIDE_BIND_PARAMS=43",
        "GUIDE_BIND_CELLS=44",
        "GUIDE_BIND_STATS=45",
        "GUIDE_BIND_ACCUM=46",
        "GUIDE_BIND_SAMPLES=47",
        "GUIDE_BIND_SAMPLE_COUNT=48",
    ];
    let shaders: [(&str, &str, &str, &[&str]); 72] = [
        ("gbuffer.slang", "csGBuffer", "gbuffer.spv", &["RT_ENABLE_EXT_BSDF=0"]),
        ("restir_di.slang", "csRestirDiInitial", "restir_di_initial.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
        ("restir_di.slang", "csRestirDiTemporal", "restir_di_temporal.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
        ("restir_di.slang", "csRestirDiSpatial", "restir_di_spatial.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
        ("indirect_gi.slang", "csIndirectGi", "indirect_gi.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
        ("indirect_gi.slang", "csRestirGiReuse", "restir_gi_reuse.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
        ("svgf.slang", "csSvgfTemporal", "svgf_temporal.spv", &[]),
        ("svgf.slang", "csSvgfAtrous", "svgf_atrous.spv", &[]),
        ("composite.slang", "csComposite", "composite.spv", &[]),
        ("oidn_pack.slang", "csOidnPack", "oidn_pack.spv", &[]),
        ("oidn_pack.slang", "csOidnUnpack", "oidn_unpack.spv", &[]),
        ("dlss_pack.slang", "csDlssPack", "dlss_pack.spv", &[]),
        ("dlss_present.slang", "csDlssPresent", "dlss_present.spv", &[]),
        // M4 temporal sequence denoise: its own descriptor set (temporal_denoise.slang's default bindings 56..66)
        ("temporal_denoise.slang", "csTemporalDenoise", "temporal_denoise.spv", &[]),
        ("temporal_denoise.slang", "csTemporalGuidesStore", "temporal_guides_store.spv", &[]),
        ("cinema_post.slang", "csBloomPrefilter", "post_prefilter.spv", &["POST_STAGE=0"]),
        ("cinema_post.slang", "csBloomDown", "post_down.spv", &["POST_STAGE=1"]),
        ("cinema_post.slang", "csBloomUp", "post_up.spv", &["POST_STAGE=2"]),
        ("cinema_post.slang", "csCinemaComposite", "post_composite.spv", &["POST_STAGE=3"]),
        ("wavefront.slang", "csWfRefill", "wf_refill.spv", &["WF_STAGE=0"]),
        ("wavefront.slang", "csWfResolve", "wf_resolve.spv", &["WF_STAGE=1"]),
        ("wavefront.slang", "csWfIntersect", "wf_intersect.spv", &["WF_STAGE=2", "WF_ENABLE_MEDIA=0"]),
        ("wavefront.slang", "csWfIntersect", "wf_intersect_media.spv", &["WF_STAGE=2", "WF_ENABLE_MEDIA=1"]),
        // All-opaque scenes (no alpha cutout anywhere): RayQuery<FORCE_OPAQUE>, no candidate loop.
        ("wavefront.slang", "csWfIntersect", "wf_intersect_opaque.spv", &["WF_STAGE=2", "WF_ENABLE_MEDIA=0", "WF_ALL_OPAQUE=1"]),
        // Luna v3 M4 `_aov` kernels (bound only when an AOV is asked for): AOVs, light groups, cryptomatte, data
        // passes into gAovBuf's sums; the intersect one also carries fog + 3D volumes
        ("wavefront.slang", "csWfIntersect", "wf_intersect_aov.spv", &["WF_STAGE=2", "WF_ENABLE_MEDIA=1", "WF_ENABLE_AOVS=1"]),
        // Wave 24: AOV renders without fog or 3D volumes (most EXR renders: the default masks pass)
        ("wavefront.slang", "csWfIntersect", "wf_intersect_aov_nomedia.spv", &["WF_STAGE=2", "WF_ENABLE_MEDIA=0", "WF_ENABLE_AOVS=1"]),
        // Luna v3 M3 scene-driven specialization (renderer.rs picks the leanest the scene's materials allow):
        // core = EON diffuse + isotropic GGX + metallic + clearcoat + opacity / normal / bump maps (target < 140 KB);
        // ext = + anisotropy, thin film, transmission, dispersion, sheen, procedural patterns (no hair, no SSS).
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_core.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=0", "RT_BSDF_CORE=1", "WF_ENABLE_SSS=0", "RT_ENABLE_HAIR=0"],
        ),
        // Wave 24: core without the caustic photon gather (caustics_vcm.slang not compiled in), bound while the scene
        // has no live photon map
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_core_noc.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=0", "RT_BSDF_CORE=1", "WF_ENABLE_SSS=0", "RT_ENABLE_HAIR=0", "WF_ENABLE_CAUSTIC_PHOTONS=0"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_ext.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=0", "RT_ENABLE_HAIR=0"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_core8.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "SVM_REG_COUNT=8", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=0", "RT_BSDF_CORE=1", "WF_ENABLE_SSS=0", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_simple.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=1"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_fast8.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "SVM_REG_COUNT=8", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=0", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_sss8.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "SVM_REG_COUNT=8", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_fast16.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "SVM_REG_COUNT=16", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=0", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_sss16.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "SVM_REG_COUNT=16", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_fast.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=0", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_sss.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=1", "RT_ENABLE_BEVEL=1"],
        ),
        // Wave 25: the hair queue of a split hair scene (no bevel anywhere, renderer.rs svm_split) with every SVM program
        // inside 16 / 8 registers: wf_shade_svm without bevel and its 48-register file
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_hair16.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "SVM_REG_COUNT=16", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=1", "RT_ENABLE_BEVEL=0"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_hair8.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "SVM_REG_COUNT=8", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=1", "RT_ENABLE_BEVEL=0"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_core_aov.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=0", "RT_BSDF_CORE=1", "WF_ENABLE_SSS=0", "RT_ENABLE_HAIR=0", "WF_ENABLE_AOVS=1"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_ext_aov.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=0", "RT_ENABLE_HAIR=0", "WF_ENABLE_AOVS=1"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_simple_aov.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=1", "WF_ENABLE_AOVS=1"],
        ),
        // Wave 24: lean SVM AOV kernels (no hair, no bevel): an AOV render's SVM / SSS hits, the hair ones split off
        // to wf_shade_svm_aov (WF_P2_SVM_SPLIT)
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_sss8_aov.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "SVM_REG_COUNT=8", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0", "WF_ENABLE_AOVS=1"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_sss_aov.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0", "WF_ENABLE_AOVS=1"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_aov.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=1", "RT_ENABLE_BEVEL=1", "WF_ENABLE_AOVS=1"],
        ),
        ("wavefront.slang", "csWfShadow", "wf_shadow.spv", &["WF_STAGE=4", "WF_ENABLE_MNEE=0", "WF_ENABLE_MEDIA=0"]),
        // Wave 24: the fused shadow queue of an AOV render without 3D volumes (MNEE stays on wf_shadow_aov's own queue)
        ("wavefront.slang", "csWfShadow", "wf_shadow_aov_lean.spv", &["WF_STAGE=4", "WF_ENABLE_MNEE=0", "WF_ENABLE_MEDIA=0", "WF_ENABLE_AOVS=1"]),
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_aov_lean_af.spv",
            &["WF_STAGE=4", "WF_ENABLE_MNEE=0", "WF_ENABLE_MEDIA=0", "WF_ENABLE_AOVS=1", "WF_ATOMIC_FLOAT=1"],
        ),
        ("wavefront.slang", "csWfShadow", "wf_shadow_mnee.spv", &["WF_STAGE=4", "WF_ENABLE_MNEE=1", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1"]),
        // M4: scenes with 3D grid volumes: every shadow ray ratio-tracked through them
        ("wavefront.slang", "csWfShadow", "wf_shadow_media.spv", &["WF_STAGE=4", "WF_ENABLE_MNEE=0", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1"]),
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_aov.spv",
            &["WF_STAGE=4", "WF_ENABLE_MNEE=1", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1", "WF_ENABLE_AOVS=1"],
        ),
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_opaque.spv",
            &["WF_STAGE=4", "WF_ENABLE_MNEE=0", "WF_ENABLE_MEDIA=0", "WF_ALL_OPAQUE=1"],
        ),
        // `_af`: native FP32 atomic add (VK_EXT_shader_atomic_float) on the per-pixel sums; the plain kernels CAS
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_af.spv",
            &["WF_STAGE=4", "WF_ENABLE_MNEE=0", "WF_ENABLE_MEDIA=0", "WF_ATOMIC_FLOAT=1"],
        ),
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_mnee_af.spv",
            &["WF_STAGE=4", "WF_ENABLE_MNEE=1", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1", "WF_ATOMIC_FLOAT=1"],
        ),
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_media_af.spv",
            &["WF_STAGE=4", "WF_ENABLE_MNEE=0", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1", "WF_ATOMIC_FLOAT=1"],
        ),
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_aov_af.spv",
            &["WF_STAGE=4", "WF_ENABLE_MNEE=1", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1", "WF_ENABLE_AOVS=1", "WF_ATOMIC_FLOAT=1"],
        ),
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_opaque_af.spv",
            &["WF_STAGE=4", "WF_ENABLE_MNEE=0", "WF_ENABLE_MEDIA=0", "WF_ALL_OPAQUE=1", "WF_ATOMIC_FLOAT=1"],
        ),
        ("wavefront.slang", "csWfExit", "wf_exit.spv", &["WF_STAGE=5"]),
        ("wavefront.slang", "csWfExit", "wf_exit_af.spv", &["WF_STAGE=5", "WF_ATOMIC_FLOAT=1"]),
        ("wavefront.slang", "csWfExit", "wf_exit_aov.spv", &["WF_STAGE=5", "WF_ENABLE_AOVS=1"]),
        ("wavefront.slang", "csWfExit", "wf_exit_aov_af.spv", &["WF_STAGE=5", "WF_ENABLE_AOVS=1", "WF_ATOMIC_FLOAT=1"]),
        ("wavefront.slang", "csWfSortCount", "wf_sort_count.spv", &["WF_STAGE=8"]),
        ("wavefront.slang", "csWfSortPrefix", "wf_sort_prefix.spv", &["WF_STAGE=9"]),
        ("wavefront.slang", "csWfSortScatter", "wf_sort_scatter.spv", &["WF_STAGE=10"]),
        // M3 material-ID counting sort of the shade queues
        ("wavefront.slang", "csWfMatSortCount", "wf_msort_count.spv", &["WF_STAGE=11"]),
        ("wavefront.slang", "csWfMatSortPrefix", "wf_msort_prefix.spv", &["WF_STAGE=12"]),
        ("wavefront.slang", "csWfMatSortScatter", "wf_msort_scatter.spv", &["WF_STAGE=13"]),
        // Luna v3 M4 path guiding: training-sample E-step and per-cell M-step, at every round checkpoint
        // (bindings 43..48, as wavefront.slang includes it)
        ("guide.slang", "csWfGuideRecord", "wf_guide_record.spv", &GUIDE_BINDINGS),
        ("guide.slang", "csWfGuideFit", "wf_guide_fit.spv", &GUIDE_BINDINGS),
        // Luna M5 Slice D: caustic photon map clear + trace (caustics_vcm.slang part B) on the path tracer's layout;
        // no standalone G-buffer gather pass (its gCvOut would sit on gNvdbBuf's binding 80)
        ("caustics_vcm.slang", "csCausticPhotonClear", "caustic_photon_clear.spv", &["CV_ENABLE_GATHER_PASS=0"]),
        ("caustics_vcm.slang", "csCausticPhotonTrace", "caustic_photon_trace.spv", &["CV_ENABLE_GATHER_PASS=0"]),
    ];

    for (file, entry, out_name, defines) in shaders {
        if shader_dir.join(file).exists() {
            compile_shader(&slangc, &shader_dir, &out_dir, file, entry, out_name, defines);
        }
    }

    // Luna Raster (raster.rs): the viewport's solid / wireframe / material / pick pass, hair ribbons, and the
    // deferred subpass (dome behind, depth decals, VDB proxies). All made into pipelines once at startup.
    for (entry, stage, out_name) in [
        ("vsRaster", "vertex", "raster_vs.spv"),
        ("fsRaster", "fragment", "raster_fs.spv"),
        ("vsRibbon", "vertex", "raster_ribbon_vs.spv"),
        ("fsMaterial", "fragment", "raster_material_fs.spv"),
        ("vsFullscreen", "vertex", "raster_fullscreen_vs.spv"),
        ("fsBackground", "fragment", "raster_background_fs.spv"),
        ("vsDecal", "vertex", "raster_decal_vs.spv"),
        ("fsDecal", "fragment", "raster_decal_fs.spv"),
        ("vsVolume", "vertex", "raster_volume_vs.spv"),
        ("fsVolume", "fragment", "raster_volume_fs.spv"),
        ("csPrefilterEnv", "compute", "raster_prefilter_cs.spv"),
    ] {
        compile_graphics_shader(&slangc, &shader_dir, &out_dir, "raster.slang", entry, stage, out_name);
    }

    // Optional native Vulkan NVIDIA DLSS 4.5 Ray Reconstruction C++ bridge
    println!("cargo::rustc-check-cfg=cfg(have_dlss_rr)");
    println!("cargo:rerun-if-changed=src/dlss_rr_bridge.cpp");
    if let Ok(home) = env::var("USERPROFILE").or_else(|_| env::var("HOME")) {
        let home_p = PathBuf::from(home);
        let dlss_sdk = home_p.join(".rostrum/tools/dlss-sdk");
        let dlss_inc = dlss_sdk.join("include");
        let dlss_lib_dir = dlss_sdk.join("lib/Windows_x86_64/x64");
        let dlss_lib = dlss_lib_dir.join("nvsdk_ngx_d.lib");
        let vk_inc = home_p.join(".rostrum/src/cycles/lib/windows_x64/vulkan/include");
        let bridge_cpp = manifest.join("src/dlss_rr_bridge.cpp");
        if dlss_lib.is_file() && dlss_inc.is_dir() && vk_inc.is_dir() && bridge_cpp.is_file() {
            let obj = out_dir.join("dlss_rr_bridge.obj");
            let lib = out_dir.join("dlss_rr_bridge.lib");
            let cl_out = Command::new("cl.exe")
                .args([
                    "/nologo",
                    "/c",
                    "/O2",
                    "/MD",
                    "/EHsc",
                    "/std:c++17",
                    &format!("/I{}", dlss_inc.display()),
                    &format!("/I{}", vk_inc.display()),
                    &format!("/Fo{}", obj.display()),
                    &bridge_cpp.display().to_string(),
                ])
                .output();
            let cl_ok = match cl_out {
                Ok(ref o) if o.status.success() => true,
                Ok(ref o) => {
                    println!("cargo:warning=dlss_rr_bridge cl.exe failed: {} {}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
                    false
                }
                Err(ref e) => {
                    println!("cargo:warning=dlss_rr_bridge cl.exe spawn failed: {e}");
                    false
                }
            };
            let lib_ok = cl_ok
                && Command::new("lib.exe")
                    .args(["/nologo", &format!("/OUT:{}", lib.display()), &obj.display().to_string()])
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false);
            if lib_ok {
                println!("cargo:rustc-cfg=have_dlss_rr");
                println!("cargo:rustc-link-search=native={}", out_dir.display());
                println!("cargo:rustc-link-search=native={}", dlss_lib_dir.display());
                println!("cargo:rustc-link-lib=static=dlss_rr_bridge");
                println!("cargo:rustc-link-lib=static=nvsdk_ngx_d");
                println!("cargo:rustc-link-lib=dylib=user32");
                println!("cargo:rustc-link-lib=dylib=advapi32");
                println!("cargo:rustc-link-lib=dylib=ole32");
                println!("cargo:rustc-link-lib=dylib=shell32");
            }
        }
    }
}
