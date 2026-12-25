use std::collections::HashSet;
use std::env;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;

/// The Vulkan headers folder (the one holding vulkan/vulkan.h), found as the window's build.rs finds it.
fn vulkan_headers(home: &Path) -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed=ROSTRUM_VULKAN_HEADERS");
    println!("cargo:rerun-if-env-changed=VULKAN_SDK");
    let named = env::var_os("ROSTRUM_VULKAN_HEADERS").map(PathBuf::from);
    let sdk = env::var_os("VULKAN_SDK").map(|p| PathBuf::from(p).join("Include"));
    named
        .into_iter()
        .chain(sdk)
        .chain([home.join(".rostrum/libs/vulkan-headers/include")])
        .find(|p| p.join("vulkan/vulkan.h").is_file())
}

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

/// One slangc run: its source, the folder its `#include`s are also looked for in, its arguments and the file it makes.
struct Job {
    src: PathBuf,
    include: PathBuf,
    args: Vec<String>,
    out_name: String,
}

/// slangc's arguments for a stage of a Slang file. `ray_query`: the hardware RayQuery capability (off for what also runs on
/// a GPU without ray tracing: the soft kernels, LUNA_SOFT_RT, whose soft_rt.slang walks the CWBVH buffer instead, and every
/// raster stage).
fn job(shader_dir: &Path, file: &str, entry: &str, stage: &str, out_name: &str, defines: &[&str], ray_query: bool) -> Job {
    let src = shader_dir.join(file);
    println!("cargo:rerun-if-changed={}", src.display());
    let mut args: Vec<String> = ["-target", "spirv", "-profile", "spirv_1_6"].map(String::from).to_vec();
    if ray_query {
        args.extend(["-capability", "spvRayQueryKHR"].map(String::from));
    }
    args.extend(["-capability", "spvShaderNonUniformEXT", "-capability", "spvGroupNonUniformBallot"].map(String::from));
    args.extend(["-entry", entry, "-stage", stage, "-fvk-use-entrypoint-name", "-matrix-layout-column-major", "-O3"].map(String::from));
    args.extend(defines.iter().map(|d| format!("-D{d}")));
    Job { src, include: shader_dir.to_path_buf(), args, out_name: out_name.to_string() }
}

/// Every job, several slangc runs side by side: the cores, at most 6, or LUNA_SLANG_JOBS. A kernel with caustics and
/// media in one takes about 4 GB and minutes: of those only as many at once as the memory has 7 GB for (16 GB: two; six
/// at once took 20 GB and swapped for good), begun first, the small ones beside them.
fn run_jobs(slangc: &Path, out_dir: &Path, jobs: Vec<Job>) {
    println!("cargo:rerun-if-env-changed=LUNA_SLANG_JOBS");
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let width = env::var("LUNA_SLANG_JOBS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(cores.min(6)).max(1);
    let wide = ((memory_bytes().unwrap_or(16 << 30) as f64 / (7u64 << 30) as f64).round() as usize).clamp(1, width);
    let compiler = compiler_mark(slangc);
    let (all, made) = (jobs.len(), std::sync::atomic::AtomicUsize::new(0));
    let (large, small): (Vec<Job>, Vec<Job>) = jobs.into_iter().partition(|j| j.args.iter().any(|a| a == "-DWF_ENABLE_MNEE=1"));
    let (large, small) = (std::sync::Mutex::new(large.into_iter()), std::sync::Mutex::new(small.into_iter()));
    std::thread::scope(|s| {
        let workers: Vec<_> = (0..width)
            .map(|n| {
                let (large, small, made) = (&large, &small, &made);
                s.spawn(move || loop {
                    let first = if n < wide { large.lock().unwrap().next() } else { None };
                    let Some(j) = first.or_else(|| small.lock().unwrap().next()) else { break };
                    if compile(slangc, compiler, out_dir, &j) {
                        made.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                })
            })
            .collect();
        for w in workers {
            if let Err(e) = w.join() {
                std::panic::resume_unwind(e);
            }
        }
    });
    eprintln!("shaders: {} of {all} compiled, the rest as they were", made.into_inner());
}

/// The machine's memory, where it can be asked.
#[cfg(windows)]
fn memory_bytes() -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct Status {
        length: u32,
        load: u32,
        sizes: [u64; 7], // all of the memory first
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(status: *mut Status) -> i32;
    }
    let mut s = Status { length: std::mem::size_of::<Status>() as u32, ..Default::default() };
    // SAFETY: a struct of the length it is told
    (unsafe { GlobalMemoryStatusEx(&mut s) } != 0).then_some(s.sizes[0])
}

#[cfg(target_os = "macos")]
fn memory_bytes() -> Option<u64> {
    let o = Command::new("sysctl").args(["-n", "hw.memsize"]).output().ok()?;
    String::from_utf8(o.stdout).ok()?.trim().parse().ok()
}

#[cfg(not(any(windows, target_os = "macos")))]
fn memory_bytes() -> Option<u64> {
    let all = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = all.lines().find_map(|l| l.strip_prefix("MemTotal:"))?.trim().trim_end_matches("kB").trim().parse::<u64>().ok()?;
    Some(kb * 1024)
}

/// Makes the job's file, unless the one in OUT_DIR was made of the same (`key_of`, kept beside it). True: slangc ran.
fn compile(slangc: &Path, compiler: Option<u64>, out_dir: &Path, j: &Job) -> bool {
    let dst = out_dir.join(&j.out_name);
    let kept = out_dir.join(format!("{}.key", j.out_name));
    let key = key_of(compiler, j);
    if key.is_some() && dst.is_file() && std::fs::read_to_string(&kept).ok() == key {
        return false;
    }
    // (a run that is stopped halfway leaves no key)
    let _ = std::fs::remove_file(&kept);
    let status = Command::new(slangc)
        .arg(&j.src)
        .arg("-I")
        .arg(&j.include)
        .args(&j.args)
        .arg("-o")
        .arg(&dst)
        .status()
        .unwrap_or_else(|e| panic!("failed to run slangc ({}): {e}", slangc.display()));
    assert!(status.success(), "slangc failed compiling {} ({})", j.src.display(), j.args.join(" "));
    // (not kept when a source was saved meanwhile)
    if let Some(k) = key.filter(|k| key_of(compiler, j).as_ref() == Some(k)) {
        let _ = std::fs::write(&kept, k);
    }
    true
}

/// Which slangc this is: every file beside it, with its size and time. None: one found on the PATH, which is not known.
fn compiler_mark(slangc: &Path) -> Option<u64> {
    let mut files: Vec<_> = std::fs::read_dir(slangc.parent().filter(|p| p.is_dir() && slangc.is_file())?)
        .ok()?
        .flatten()
        .filter_map(|f| f.metadata().ok().filter(|m| m.is_file()).map(|m| (f.file_name(), m.len(), m.modified().ok())))
        .collect();
    files.sort();
    let mut h = DefaultHasher::new();
    files.hash(&mut h);
    Some(h.finish())
}

/// What a job's file is made of: the compiler, the arguments, and its source with all it includes. None: not to be known
/// (a file that can't be read, or a module, which is not looked into): such a job always runs.
fn key_of(compiler: Option<u64>, j: &Job) -> Option<String> {
    let mut h = DefaultHasher::new();
    (compiler?, &j.args).hash(&mut h);
    let (mut todo, mut seen) = (vec![j.src.clone()], HashSet::new());
    while let Some(f) = todo.pop() {
        if !seen.insert(f.canonicalize().ok()?) {
            continue;
        }
        let text = std::fs::read_to_string(&f).ok()?;
        text.hash(&mut h);
        for line in text.lines().map(str::trim_start) {
            if ["import ", "__include ", "implementing ", "__exported "].iter().any(|w| line.starts_with(w)) {
                return None;
            }
            let Some(rest) = line.strip_prefix('#').map(str::trim_start).and_then(|l| l.strip_prefix("include")) else { continue };
            let name = rest.trim_start().strip_prefix('"')?.split('"').next()?;
            todo.push([f.parent()?.join(name), j.include.join(name)].into_iter().find(|p| p.is_file())?);
        }
    }
    Some(format!("{:016x}", h.finish()))
}

/// A clay's sculpt kernels, the core's own files (core/shaders/sculpt, GLSL): one source for both.
fn clay_jobs(manifest: &Path) -> Vec<Job> {
    let dir = manifest.join("../../core/shaders/sculpt");
    for shared in ["clay_common.glsl", "clay_field.glsl", "clay_dab.glsl"] {
        println!("cargo:rerun-if-changed={}", dir.join(shared).display());
    }
    let one = |name: &str| {
        let src = dir.join(format!("{name}.comp"));
        println!("cargo:rerun-if-changed={}", src.display());
        let args = ["-lang", "glsl", "-target", "spirv", "-profile", "spirv_1_3", "-stage", "compute", "-entry", "main"].map(String::from).to_vec();
        Job { src, include: dir.clone(), args, out_name: format!("clay_{name}.spv") }
    };
    ["brick_dab", "brick_commit", "brick_extract", "brick_level", "brick_plane", "plane_sum", "brick_rise", "brick_draw", "surface_move"].map(one).into_iter().collect()
}

/// The shade kernels built a second time as SER raygen kernels (ser.rs SER_SHADE_SPV lists the same).
const SER_SHADE_KERNELS: [&str; 13] = [
    "wf_shade_ext.spv",
    "wf_shade_simple.spv",
    "wf_shade_svm_fast8.spv",
    "wf_shade_svm_sss8.spv",
    "wf_shade_svm_fast16.spv",
    "wf_shade_svm_sss16.spv",
    "wf_shade_svm_fast.spv",
    "wf_shade_svm_sss.spv",
    "wf_shade_svm.spv",
    // Luna (f): a spectral final reorders as well (its shade kernels are one general build each, AOVs included)
    "wf_shade_simple_spectral.spv",
    "wf_shade_simple_aov_spectral.spv",
    "wf_shade_svm_spectral.spv",
    "wf_shade_svm_aov_spectral.spv",
];

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let shader_dir = manifest.join("shaders");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let slangc = find_slangc();

    println!("cargo:rerun-if-env-changed=SLANGC");
    println!("cargo:rerun-if-changed={}", shader_dir.display());
    for shared in ["common.slang", "soft_rt.slang", "bsdf.slang", "cut.slang", "lights.slang", "svm.slang", "svm_more.slang", "guide.slang", "ray_cones.slang", "pixel_filter.slang", "nanovdb_hdda.slang", "caustics_vcm.slang", "curves.slang", "decals.slang", "spectral.slang", "gbuf_material.slang", "line_pick.slang", "raster_shadow.slang", "raster_sky.slang"] {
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
    let shaders: [(&str, &str, &str, &[&str]); 117] = [
        // the first Rendered pictures of a new machine, while its driver compiles the rest (first_light.rs)
        ("first_light.slang", "csFirstLight", "first_light.spv", &[]),
        ("first_light.slang", "csFirstLight", "first_light_strands.spv", &["FL_STRANDS=1"]),
        ("gbuffer.slang", "csGBuffer", "gbuffer.spv", &["RT_ENABLE_EXT_BSDF=0", "SVM_RARE=0"]),
        // for a scene that uses one of svm_more.slang's large steps (svm_uses.rs)
        ("gbuffer.slang", "csGBuffer", "gbuffer_rare.spv", &["RT_ENABLE_EXT_BSDF=0"]),
        ("restir_di.slang", "csRestirDiInitial", "restir_di_initial.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
        ("restir_di.slang", "csRestirDiTemporal", "restir_di_temporal.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
        ("restir_di.slang", "csRestirDiSpatial", "restir_di_spatial.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
        ("indirect_gi.slang", "csIndirectGi", "indirect_gi.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
        ("indirect_gi.slang", "csHashCacheResolve", "hash_cache_resolve.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
        ("indirect_gi.slang", "csRestirGiTemporal", "restir_gi_temporal.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
        ("indirect_gi.slang", "csRestirGiSpatial", "restir_gi_spatial.spv", &["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=0"]),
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
        // Luna Rank 12 `rostrum:rt:spectral`: four wavelengths per path (spectral.slang). Final renders only, one general
        // kernel per stage (media in intersect; hair, SSS and the extended BSDF in shade; the full SVM), each also as an
        // AOV build. The shade kernels gather the caustic photon map too (its RGB flux upsampled at the path's
        // wavelengths, wavefront.slang); refill and exit are the RGB ones (the path's sums carry working RGB).
        ("wavefront.slang", "csWfIntersect", "wf_intersect_spectral.spv", &["WF_STAGE=2", "WF_ENABLE_MEDIA=1", "WF_SPECTRAL=1"]),
        ("wavefront.slang", "csWfIntersect", "wf_intersect_aov_spectral.spv", &["WF_STAGE=2", "WF_ENABLE_MEDIA=1", "WF_ENABLE_AOVS=1", "WF_SPECTRAL=1"]),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_simple_spectral.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=1", "WF_ENABLE_CAUSTIC_PHOTONS=1", "WF_SPECTRAL=1"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_simple_aov_spectral.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=1", "WF_ENABLE_AOVS=1", "WF_ENABLE_CAUSTIC_PHOTONS=1", "WF_SPECTRAL=1"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_spectral.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=1", "RT_ENABLE_BEVEL=1", "WF_ENABLE_CAUSTIC_PHOTONS=1", "WF_SPECTRAL=1"],
        ),
        (
            "wavefront.slang",
            "csWfShade",
            "wf_shade_svm_aov_spectral.spv",
            &["WF_STAGE=3", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=1", "WF_ENABLE_SSS=1", "RT_ENABLE_HAIR=1", "RT_ENABLE_BEVEL=1", "WF_ENABLE_AOVS=1", "WF_ENABLE_CAUSTIC_PHOTONS=1", "WF_SPECTRAL=1"],
        ),
        // Luna (e): the spectral shadow kernel (both queues: MNEE / SMS, fog and grid volumes at run time, as
        // wf_shadow_aov): each ray's light at its path's wavelengths (the side record) times the glass it crosses at
        // each of them
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_spectral.spv",
            &["WF_STAGE=4", "WF_ENABLE_MNEE=1", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1", "WF_SPECTRAL=1"],
        ),
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_aov_spectral.spv",
            &["WF_STAGE=4", "WF_ENABLE_MNEE=1", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1", "WF_ENABLE_AOVS=1", "WF_SPECTRAL=1"],
        ),
        // a scene whose materials' programs say what light goes through them (MAT_CUT): one general build for each
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_cut.spv",
            &["WF_STAGE=4", "WF_SHADOW_CUT=1", "WF_ENABLE_MNEE=1", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=1", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0"],
        ),
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_aov_cut.spv",
            &["WF_STAGE=4", "WF_SHADOW_CUT=1", "WF_ENABLE_MNEE=1", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=1", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0", "WF_ENABLE_AOVS=1"],
        ),
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_cut_spectral.spv",
            &["WF_STAGE=4", "WF_SHADOW_CUT=1", "WF_ENABLE_MNEE=1", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=1", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0", "WF_SPECTRAL=1"],
        ),
        (
            "wavefront.slang",
            "csWfShadow",
            "wf_shadow_aov_cut_spectral.spv",
            &["WF_STAGE=4", "WF_SHADOW_CUT=1", "WF_ENABLE_MNEE=1", "WF_ENABLE_MEDIA=1", "WF_SHADOW_MEDIA=1", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=1", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0", "WF_ENABLE_AOVS=1", "WF_SPECTRAL=1"],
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
        // Luna M5 Slice D: caustic photon map clear + trace (caustics_vcm.slang part B) on the path tracer's layout
        ("caustics_vcm.slang", "csCausticPhotonClear", "caustic_photon_clear.spv", &[]),
        ("caustics_vcm.slang", "csCausticPhotonTrace", "caustic_photon_trace.spv", &[]),
        // Luna rank 15: GPU adaptive Catmull-Clark dicing + watertight displacement (subdiv_gpu.rs, its own set)
        ("subdiv_dice.slang", "csSdCorner", "sd_corner.spv", &[]),
        ("subdiv_dice.slang", "csSdInterior", "sd_interior.spv", &[]),
        ("subdiv_dice.slang", "csSdPatch", "sd_patch.spv", &[]),
        ("subdiv_dice.slang", "csSdEdgeCurve", "sd_edge_curve.spv", &[]),
        ("subdiv_dice.slang", "csSdEdgeMetric", "sd_edge_metric.spv", &[]),
        ("subdiv_dice.slang", "csSdCount", "sd_count.spv", &[]),
        ("subdiv_dice.slang", "csSdReduce", "sd_reduce.spv", &[]),
        ("subdiv_dice.slang", "csSdEdgeSeg", "sd_edge_seg.spv", &[]),
        ("subdiv_dice.slang", "csSdSizes", "sd_sizes.spv", &[]),
        ("subdiv_dice.slang", "csSdScanLocal", "sd_scan_local.spv", &[]),
        ("subdiv_dice.slang", "csSdScanBlocks", "sd_scan_blocks.spv", &[]),
        ("subdiv_dice.slang", "csSdScanAdd", "sd_scan_add.spv", &[]),
        ("subdiv_dice.slang", "csSdCornerVerts", "sd_corner_verts.spv", &[]),
        ("subdiv_dice.slang", "csSdEdgeVerts", "sd_edge_verts.spv", &[]),
        ("subdiv_dice.slang", "csSdInnerVerts", "sd_inner_verts.spv", &[]),
        ("subdiv_dice.slang", "csSdEmitTris", "sd_emit_tris.spv", &[]),
        ("subdiv_dice.slang", "csSdTangentAccum", "sd_tangent_accum.spv", &[]),
        ("subdiv_dice.slang", "csSdTangentFinal", "sd_tangent_final.spv", &[]),
        ("subdiv_dice.slang", "csSdDispAccum", "sd_disp_accum.spv", &[]),
        ("subdiv_dice.slang", "csSdDispApply", "sd_disp_apply.spv", &[]),
        ("subdiv_dice.slang", "csSdDispNormalAccum", "sd_disp_normal_accum.spv", &[]),
        ("subdiv_dice.slang", "csSdDispNormalFinal", "sd_disp_normal_final.spv", &[]),
        // hair on skin that moves, posed on the card (strand_ride.rs, its own set)
        ("strand_ride.slang", "csStrandRide", "strand_ride.spv", &[]),
        ("strand_ride.slang", "csStrandBoxes", "strand_boxes.spv", &[]),
        ("strand_ride.slang", "csStrandRest", "strand_rest.spv", &[]),
        ("strand_ride.slang", "csStrandTubes", "strand_tubes.spv", &[]),
        // the texture baker's rays (ray_batch.rs, its own set)
        ("ray_batch.slang", "csTraceClosest", "trace_closest.spv", &[]),
        ("ray_batch.slang", "csTraceAny", "trace_any.spv", &[]),
    ];

    let mut jobs = clay_jobs(&manifest);
    for (file, entry, out_name, defines) in shaders {
        if shader_dir.join(file).exists() {
            jobs.push(job(&shader_dir, file, entry, "compute", out_name, defines, true));
            // LUNA-NEXT rank 9: the same kernel for a GPU without hardware ray tracing, `soft_<name>.spv`: RayQuery is
            // soft_rt.slang's walk of the CWBVH buffer at binding 0 (renderer.rs picks these when the device has no RT).
            // The baker's rays have none: without ray tracing its caller traces on the processor
            if file == "ray_batch.slang" {
                continue;
            }
            let mut d: Vec<&str> = defines.to_vec();
            d.push("LUNA_SOFT_RT=1");
            jobs.push(job(&shader_dir, file, entry, "compute", &format!("soft_{out_name}"), &d, false));
        }
    }

    // LUNA-NEXT rank 3: the SER variants of the shade kernels whose hits diverge most (SVM graphs, the extended and
    // hair BSDFs): the same defines + WF_SER=1, entry rgWfShade as a raygen shader (VK_EXT_ray_tracing_invocation_reorder).
    // renderer.rs binds them only on a device with the extension (vk_ctx hw_ser); `<name>_ser.spv`.
    for (file, _, out_name, defines) in shaders.iter().filter(|s| SER_SHADE_KERNELS.contains(&s.2)) {
        let mut d: Vec<&str> = defines.to_vec();
        d.push("WF_SER=1");
        let ser_name = out_name.replace(".spv", "_ser.spv");
        jobs.push(job(&shader_dir, file, "rgWfShade", "raygeneration", &ser_name, &d, true));
    }

    // Luna Raster (raster.rs): the viewport's solid / wireframe / material / pick pass, hair ribbons, and the
    // deferred subpass (dome behind, depth decals, VDB proxies). Each made into a pipeline when first drawn with.
    for (entry, stage, out_name) in [
        ("vsRaster", "vertex", "raster_vs.spv"),
        ("fsRaster", "fragment", "raster_fs.spv"),
        ("vsRibbon", "vertex", "raster_ribbon_vs.spv"),
        ("vsFullscreen", "vertex", "raster_fullscreen_vs.spv"),
        ("fsBackground", "fragment", "raster_background_fs.spv"),
        ("vsDecal", "vertex", "raster_decal_vs.spv"),
        ("fsDecal", "fragment", "raster_decal_fs.spv"),
        ("vsVolume", "vertex", "raster_volume_vs.spv"),
        ("fsVolume", "fragment", "raster_volume_fs.spv"),
        ("fsGtao", "fragment", "raster_gtao_fs.spv"),
        ("fsCavity", "fragment", "raster_cavity_fs.spv"),
        ("fsReflect", "fragment", "raster_reflect_fs.spv"),
        ("csPrefilterEnv", "compute", "raster_prefilter_cs.spv"),
        // the lights' shadow maps (raster_shadow.rs / raster_shadow.slang, included by raster.slang)
        ("vsShadow", "vertex", "raster_shadow_vs.spv"),
        ("vsShadowRibbon", "vertex", "raster_shadow_ribbon_vs.spv"),
        ("fsShadow", "fragment", "raster_shadow_fs.spv"),
    ] {
        jobs.push(job(&shader_dir, "raster.slang", entry, stage, out_name, &[], false));
    }
    // and of the materials whose own programs cut holes: the switches of the path tracer's `_cut` shadow kernels
    let cut = ["LUNA_SHADOW_CUT=1", "RT_ENABLE_SVM=1", "RT_ENABLE_BUMP=0", "RT_ENABLE_EXT_BSDF=1", "RT_ENABLE_HAIR=0", "RT_ENABLE_BEVEL=0"];
    jobs.push(job(&shader_dir, "raster.slang", "vsShadowCut", "vertex", "raster_shadow_cut_vs.spv", &cut, false));
    jobs.push(job(&shader_dir, "raster.slang", "fsShadowCut", "fragment", "raster_shadow_cut_fs.spv", &cut, false));
    // Material's everyday shader; its small one (raster_pipes.rs MeshCore): the core shade kernels' switches, no node graphs. It is all a scene
    // of plain materials needs, and what a new machine shows while the whole one compiles.
    jobs.push(job(&shader_dir, "raster.slang", "fsMaterial", "fragment", "raster_material_fs.spv", &["SVM_MORE=0"], false));
    // and with the node steps most scenes never use (svm_more.slang), for one that does (svm_uses.rs)
    jobs.push(job(&shader_dir, "raster.slang", "fsMaterial", "fragment", "raster_material_rare_fs.spv", &[], false));
    let core = ["RT_ENABLE_SVM=0", "RT_ENABLE_BUMP=1", "RT_ENABLE_EXT_BSDF=0", "RT_BSDF_CORE=1", "RT_ENABLE_HAIR=0"];
    jobs.push(job(&shader_dir, "raster.slang", "fsMaterial", "fragment", "raster_material_core_fs.spv", &core, false));
    // Skinned meshes bent on Luna's card (deform_gpu.rs): the core's own kernels in the layout they keep for Luna, then the
    // pack into the vertex buffer. Compute only, no ray query.
    let deform = "../../../core/shaders/deform";
    println!("cargo:rerun-if-changed={}", shader_dir.join(deform).join("deform_common.slang").display());
    for (file, entry, out_name) in [
        ("deform_skin", "skinMain", "rig_skin.spv"),
        ("deform_mush", "mushCopy", "rig_mush_copy.spv"),
        ("deform_mush", "mushSmooth", "rig_mush_smooth.spv"),
        ("deform_mush", "mushApply", "rig_mush_apply.spv"),
        ("deform_jiggle", "jiggleMain", "rig_jiggle.spv"),
        ("deform_normals", "normalsMain", "rig_normals.spv"),
    ] {
        jobs.push(job(&shader_dir, &format!("{deform}/{file}.slang"), entry, "compute", out_name, &[], false));
    }
    jobs.push(job(&shader_dir, "rig_pack.slang", "csRigPack", "compute", "rig_pack.spv", &[], false));
    // a drag of a mesh's own points, edges and faces (grab.rs)
    for (entry, out_name) in [
        ("csGrabPoints", "grab_points.spv"),
        ("csGrabFaces", "grab_faces.spv"),
        ("csGrabPlaces", "grab_places.spv"),
        ("csGrabTangents", "grab_tangents.spv"),
    ] {
        jobs.push(job(&shader_dir, "grab.slang", entry, "compute", out_name, &[], false));
    }
    // what a mesh wears going with a drag (slide.rs)
    jobs.push(job(&shader_dir, "slide.slang", "csSlide", "compute", "slide.spv", &[], false));
    // points the host moves, into the mesh where it lies (moved.rs)
    for (entry, out_name) in [("csMoved", "moved.spv"), ("csMovedShares", "moved_shares.spv"), ("csMovedTangents", "moved_tangents.spv")] {
        jobs.push(job(&shader_dir, "moved.slang", entry, "compute", out_name, &[], false));
    }
    // a deforming mesh at a time of the shutter (shutter.rs)
    jobs.push(job(&shader_dir, "shutter.slang", "csShutter", "compute", "shutter.spv", &[], false));
    // and what those points do to the hair on them (groom_frames.rs)
    jobs.push(job(&shader_dir, "groom_frames.slang", "csGroomFrames", "compute", "groom_frames.spv", &[], false));
    // The selection's and the hover's mask (outline.rs), by raster.slang's own vertex code.
    for (entry, stage, out_name) in [
        ("vsOutline", "vertex", "outline_vs.spv"),
        ("vsOutlineRibbon", "vertex", "outline_ribbon_vs.spv"),
        ("fsOutline", "fragment", "outline_fs.spv"),
    ] {
        jobs.push(job(&shader_dir, "outline.slang", entry, stage, out_name, &[], false));
    }
    // The Line Style's viewport pass (line_gpu.rs) over Luna Raster's targets: compute only, no ray query.
    for (entry, out_name) in [("csLineEdges", "line_edges_cs.spv"), ("csLineComposite", "line_composite_cs.spv")] {
        jobs.push(job(&shader_dir, "line_style.slang", entry, "compute", out_name, &[], false));
    }
    // ... and over the live Rendered view: the path tracer's passes packed into the pick texel it reads (LinePtGpu).
    jobs.push(job(&shader_dir, "line_pack.slang", "csLinePack", "compute", "line_pack_cs.spv", &[], false));
    // Luna Raster's smooth edges in the live view (raster.rs AccumGpu): a still camera's frames folded into a mean.
    jobs.push(job(&shader_dir, "raster_accum.slang", "csRasterAccum", "compute", "raster_accum_cs.spv", &[], false));
    run_jobs(&slangc, &out_dir, jobs);

    // Optional native Vulkan NVIDIA DLSS 4.5 Ray Reconstruction C++ bridge
    println!("cargo::rustc-check-cfg=cfg(have_dlss_rr)");
    println!("cargo:rerun-if-changed=src/dlss_rr_bridge.cpp");
    // left out for any reason, the build says so (and Luna's status does: dlss_rr.rs BUILT)
    if let Err(why) = build_dlss_rr(&manifest, &out_dir) {
        println!("cargo:warning=this Luna is built WITHOUT DLSS Ray Reconstruction: {why}");
    }
}

/// dlss_rr_bridge.cpp compiled and linked with NVIDIA's library, `have_dlss_rr` set; or why it can't be.
fn build_dlss_rr(manifest: &Path, out_dir: &Path) -> Result<(), String> {
    let home = env::var("USERPROFILE").or_else(|_| env::var("HOME")).map_err(|_| "no home folder is named".to_string())?;
    let home = PathBuf::from(home);
    let dlss_sdk = home.join(".rostrum/tools/dlss-sdk");
    let dlss_inc = dlss_sdk.join("include");
    let dlss_lib_dir = dlss_sdk.join("lib/Windows_x86_64/x64");
    // asked for before the SDK, so that the build runs again when either comes
    let vk_inc = vulkan_headers(&home);
    for part in [&dlss_inc, &dlss_lib_dir.join("nvsdk_ngx_d.lib")] {
        println!("cargo:rerun-if-changed={}", part.display());
        if !part.exists() {
            return Err(format!("the DLSS SDK's {} is not there", part.display()));
        }
    }
    let vk_inc = vk_inc.ok_or("no Vulkan headers (ROSTRUM_VULKAN_HEADERS, VULKAN_SDK or ~/.rostrum/libs/vulkan-headers/include)")?;
    let obj = out_dir.join("dlss_rr_bridge.obj");
    let lib = out_dir.join("dlss_rr_bridge.lib");
    let run = |tool: &str, args: &[String]| -> Result<(), String> {
        let o = Command::new(tool).args(args).output().map_err(|e| format!("{tool} didn't start: {e}"))?;
        if o.status.success() {
            return Ok(());
        }
        // on one line: a warning's second line is not shown as part of it
        let said = format!("{} {}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
        Err(format!("{tool} failed: {}", said.split_whitespace().collect::<Vec<_>>().join(" ")))
    };
    let mut cl: Vec<String> = ["/nologo", "/c", "/O2", "/MD", "/EHsc", "/std:c++17"].map(String::from).to_vec();
    cl.push(format!("/I{}", dlss_inc.display()));
    cl.push(format!("/I{}", vk_inc.display()));
    cl.push(format!("/Fo{}", obj.display()));
    cl.push(manifest.join("src/dlss_rr_bridge.cpp").display().to_string());
    run("cl.exe", &cl)?;
    run("lib.exe", &["/nologo".into(), format!("/OUT:{}", lib.display()), obj.display().to_string()])?;
    println!("cargo:rustc-cfg=have_dlss_rr");
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native={}", dlss_lib_dir.display());
    println!("cargo:rustc-link-lib=static=dlss_rr_bridge");
    println!("cargo:rustc-link-lib=static=nvsdk_ngx_d");
    for sys in ["user32", "advapi32", "ole32", "shell32"] {
        println!("cargo:rustc-link-lib=dylib={sys}");
    }
    Ok(())
}
