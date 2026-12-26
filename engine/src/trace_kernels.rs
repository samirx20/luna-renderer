//! Which of the path tracer's kernels a frame needs, which are made ahead, and which can stand in for one still being
//! compiled.
//!
//! A kernel new to a machine takes its driver about a second per thousand instructions, so what is asked for decides when
//! the first Rendered picture comes. A frame asks for exactly the kernels it dispatches (`Needs`), the largest first. It
//! asked for all it might have used, dispatched or not, and for each shade kernel twice (its compute build and its SER
//! one, of which a queue runs one). The variants (registers, hidden lobes) are the same code with less in it: one still
//! compiling is stood in for by a larger one that is there (`supersets`), in the view, a look and a final render alike (the
//! same picture, a little slower), so only the largest are made ahead and a scene's own when it is met, behind the picture
//! that met it.
//!
//! Nothing here knows Vulkan, so what a frame asks for is counted without a card.

/// The kernels of the live Rendered view (`render_interactive_ex`): resampled light, one bounce of light from the others,
/// its denoiser. Six times the code of what a plain scene's path tracing needs, so on a new machine a still view is path
/// traced until they are made.
pub const LIVE: &[&str] = &[
    "gbuffer", "restir_di_init", "restir_di_temp", "restir_di_spat", "indirect_gi", "hash_cache_resolve", "restir_gi_temp",
    "restir_gi_spat", "svgf_temporal", "svgf_atrous", "composite",
];

/// LIVE as a scene needs it. `rare`: one of its node programs uses a large step of svm_more.slang (svm_uses.rs).
pub fn live(rare: bool) -> Vec<&'static str> {
    LIVE.iter().map(|k| if rare { live_gbuffer(*k) } else { *k }).collect()
}

fn live_gbuffer(key: &'static str) -> &'static str {
    if key == "gbuffer" { "gbuffer_rare" } else { key }
}

/// Made ahead before LIVE: all that a plain scene held still needs.
pub const FIRST: &[&str] = &[
    "wf_shade_core_noc", "wf_intersect_opaque", "wf_shadow_opaque", "wf_refill", "wf_resolve", "wf_exit", "wf_sort_count",
    "wf_sort_prefix", "wf_sort_scatter", "wf_msort_count", "wf_msort_prefix", "wf_msort_scatter", "wf_guide_record",
    "wf_guide_fit", "oidn_pack", "oidn_unpack",
];

/// Made ahead after it: node graphs, then the kernel every other one can be replaced by, stage by stage.
pub const NEXT: &[&str] = &[
    "wf_intersect", "wf_shadow", "wf_shade_svm_core8", "wf_shade_ext", "wf_shade_svm_sss8", "wf_shade_svm", "wf_shade_simple",
];

/// And after LIVE: caustics, fog and volumes, and a render's passes.
pub const LAST: &[&str] = &[
    "wf_shadow_mnee", "wf_shade_core", "caustic_photon_clear", "caustic_photon_trace", "wf_intersect_media", "wf_shadow_media",
    "wf_intersect_aov_nomedia", "wf_shadow_aov_lean", "wf_exit_aov", "wf_shade_core_aov", "wf_shade_svm_sss8_aov",
    "wf_shade_svm_aov", "wf_shade_simple_aov", "wf_shadow_aov", "wf_intersect_aov",
];

/// Every kernel made ahead, first needed first: the small one that draws while the others are made (first_light.rs), then
/// theirs. The rest (`supersets`' keys, the spectral ones) are made when met.
pub fn ahead() -> impl Iterator<Item = &'static str> {
    [&crate::first_light::KERNELS[..], FIRST, NEXT, LIVE, LAST].into_iter().flatten().copied()
}

/// The kernels that draw what `key` draws and more, the nearest first: the same code with more registers, lobes or cases
/// in it (build.rs), so the picture is the same and only its time differs. (A render's passes are written by the `_aov`
/// ones alone, and by none for a render without: never one for the other.)
pub fn supersets(key: &str) -> &'static [&'static str] {
    match key {
        "wf_intersect_opaque" => &["wf_intersect", "wf_intersect_media"],
        "wf_intersect" => &["wf_intersect_media"],
        "wf_shadow_opaque" => &["wf_shadow", "wf_shadow_media"],
        "wf_shadow" => &["wf_shadow_media"],
        "wf_shade_core_noc" => &["wf_shade_core", "wf_shade_ext", "wf_shade_simple"],
        "wf_shade_core" => &["wf_shade_ext", "wf_shade_simple"],
        "wf_shade_ext" => &["wf_shade_simple"],
        "wf_shade_svm_core8" => &["wf_shade_svm_fast8", "wf_shade_svm_sss8", "wf_shade_svm_sss16", "wf_shade_svm_sss", "wf_shade_svm"],
        "wf_shade_svm_fast8" => &["wf_shade_svm_sss8", "wf_shade_svm_fast16", "wf_shade_svm_sss16", "wf_shade_svm_sss", "wf_shade_svm"],
        "wf_shade_svm_sss8" => &["wf_shade_svm_sss16", "wf_shade_svm_sss", "wf_shade_svm"],
        "wf_shade_svm_fast16" => &["wf_shade_svm_sss16", "wf_shade_svm_fast", "wf_shade_svm_sss", "wf_shade_svm"],
        "wf_shade_svm_sss16" => &["wf_shade_svm_sss", "wf_shade_svm"],
        "wf_shade_svm_fast" => &["wf_shade_svm_sss", "wf_shade_svm"],
        "wf_shade_svm_sss" => &["wf_shade_svm"],
        "wf_shade_svm_hair8" => &["wf_shade_svm_hair16", "wf_shade_svm"],
        "wf_shade_svm_hair16" => &["wf_shade_svm"],
        "wf_intersect_aov_nomedia" => &["wf_intersect_aov"],
        "wf_shadow_aov_lean" => &["wf_shadow_aov"],
        "wf_shade_core_aov" => &["wf_shade_ext_aov", "wf_shade_simple_aov"],
        "wf_shade_ext_aov" => &["wf_shade_simple_aov"],
        "wf_shade_svm_sss8_aov" => &["wf_shade_svm_sss_aov", "wf_shade_svm_aov"],
        "wf_shade_svm_sss_aov" => &["wf_shade_svm_aov"],
        _ => &[],
    }
}

/// What a kernel is for, as a person reads it while it is compiled (the bank's name for it, trace or raster).
pub fn words(key: &str) -> &'static str {
    const OF: &[(&str, &str)] = &[
        ("wf_shade_svm_hair", "hair with node materials"),
        ("wf_shade_svm", "node materials"),
        ("wf_shade_ext", "glass, sheen and film"),
        ("wf_shade_simple", "hair, skin and glass"),
        ("wf_shade", "plain materials"),
        ("wf_shadow_cut", "shadows of materials with holes"),
        ("wf_shadow_aov_cut", "shadows of materials with holes"),
        ("wf_shadow_mnee", "light through glass"),
        ("wf_shadow", "shadows"),
        ("wf_intersect", "what each ray meets"),
        ("caustic", "caustics"),
        ("raster_ShadowCut", "shadows of materials with holes"),
        ("raster_SkyCut", "shadows of materials with holes"),
        ("raster", "the Material look"),
    ];
    OF.iter().find(|(of, _)| key.starts_with(of)).map_or("the path tracer", |(_, w)| w)
}

/// `key` where it is `there` (made, or on disk), else the nearest that can stand in for it and is, else `key`: compiled.
pub fn stand_in<'a>(key: &'a str, there: impl Fn(&str) -> bool) -> &'a str {
    if there(key) {
        return key;
    }
    supersets(key).iter().copied().find(|k| there(k)).unwrap_or(key)
}

/// What one path-traced frame dispatches.
#[derive(Clone, Copy, Debug, Default)]
pub struct Needs<'a> {
    pub isect: &'a str,
    pub shade: &'a str,
    /// The extended, the node graph and the hair graph queues, each only where the frame has it.
    pub shade_ext: Option<&'a str>,
    pub shade_svm: Option<&'a str>,
    pub shade_svm_hair: Option<&'a str>,
    pub shadow: &'a str,
    /// The queue of light through clear glass.
    pub shadow_mnee: Option<&'a str>,
    pub exit: &'a str,
    pub sort_rays: bool,
    pub sort_materials: bool,
    pub guiding: bool,
    pub photons: bool,
    /// The live view's still picture is denoised after it is traced.
    pub denoised: bool,
}

impl<'a> Needs<'a> {
    /// The shade kernels, each once.
    pub fn shades(&self) -> Vec<&'a str> {
        let mut out: Vec<&str> = vec![];
        for k in [self.shade_svm, self.shade_svm_hair, self.shade_ext, Some(self.shade)].into_iter().flatten() {
            if !out.contains(&k) {
                out.push(k);
            }
        }
        out
    }

    /// Everything else, each once, the largest first (the long ones start at once).
    pub fn others(&self) -> Vec<&'a str> {
        let mut out = vec![];
        if let Some(k) = self.shadow_mnee {
            out.push(k);
        }
        if self.photons {
            out.extend(["caustic_photon_trace", "caustic_photon_clear"]);
        }
        out.extend([self.isect, self.shadow, self.exit, "wf_refill", "wf_resolve"]);
        if self.sort_rays {
            out.extend(["wf_sort_count", "wf_sort_prefix", "wf_sort_scatter"]);
        }
        if self.sort_materials {
            out.extend(["wf_msort_count", "wf_msort_prefix", "wf_msort_scatter"]);
        }
        if self.guiding {
            out.extend(["wf_guide_record", "wf_guide_fit"]);
        }
        if self.denoised {
            out.extend(["oidn_pack", "oidn_unpack"]);
        }
        let mut seen = std::collections::HashSet::new();
        out.retain(|k| seen.insert(*k));
        out
    }
}
