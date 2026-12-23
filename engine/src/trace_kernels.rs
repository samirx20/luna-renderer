//! Which of the path tracer's kernels a frame needs, which are made ahead, and which can stand in for one still being
//! compiled.
//!
//! A kernel new to a machine takes its driver about a second per thousand instructions, so what is asked for decides when
//! the first Rendered picture comes. A frame asks for exactly the kernels it dispatches (`Needs`), the largest first. It
//! asked for all it might have used, dispatched or not, and for each shade kernel twice (its compute build and its SER
//! one, of which a queue runs one). The variants (registers, hidden lobes) are the same code with less in it: one still
//! compiling is stood in for by a larger one that is there (`supersets`), so only the largest are made ahead and a
//! scene's own when it is met.
//!
//! Nothing here knows Vulkan, so what a frame asks for is counted without a card.

/// The kernels of the live Rendered view (`render_interactive_ex`): resampled light, one bounce of light from the others,
/// its denoiser. Six times the code of what a plain scene's path tracing needs, so on a new machine a still view is path
/// traced until they are made.
pub const LIVE: &[&str] = &[
    "gbuffer", "restir_di_init", "restir_di_temp", "restir_di_spat", "indirect_gi", "hash_cache_resolve", "restir_gi_temp",
    "restir_gi_spat", "svgf_temporal", "svgf_atrous", "composite",
];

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
];

/// Every kernel made ahead, first needed first: the small one that draws while the others are made (first_light.rs), then
/// theirs. The rest (`supersets`' keys, the spectral ones) are made when met.
pub fn ahead() -> impl Iterator<Item = &'static str> {
    [&crate::first_light::KERNELS[..], FIRST, NEXT, LIVE, LAST].into_iter().flatten().copied()
}

/// The kernels that draw what `key` draws and more, the nearest first: the same code with more registers, lobes or cases
/// in it (build.rs), so the picture is the same and only its time differs.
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
        _ => &[],
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A cube under a sky on a 4 GB card.
    fn plain() -> Needs<'static> {
        Needs {
            isect: "wf_intersect_opaque",
            shade: "wf_shade_core_noc",
            shadow: "wf_shadow_opaque",
            exit: "wf_exit",
            denoised: true,
            ..Default::default()
        }
    }

    #[test]
    fn a_plain_scene_asks_for_eight_kernels_and_one_shade() {
        let n = plain();
        assert_eq!(n.shades(), ["wf_shade_core_noc"]);
        assert_eq!(n.others().len(), 7, "{:?}", n.others());
        assert!(n.shades().iter().chain(&n.others()).all(|k| FIRST.contains(k)), "all of it is made ahead first");
    }

    #[test]
    fn each_feature_asks_for_its_own_and_none_twice() {
        let all = Needs {
            shade_ext: Some("wf_shade_simple"),
            shade_svm: Some("wf_shade_svm"),
            shade_svm_hair: Some("wf_shade_svm"),
            shadow_mnee: Some("wf_shadow_mnee"),
            sort_rays: true,
            sort_materials: true,
            guiding: true,
            photons: true,
            ..plain()
        };
        assert_eq!(all.shades(), ["wf_shade_svm", "wf_shade_simple", "wf_shade_core_noc"]);
        assert_eq!(all.others().len(), 7 + 3 + 3 + 2 + 2 + 1);
        // a spectral render's shadow kernel serves both queues
        let spectral = Needs { shadow: "wf_shadow_spectral", shadow_mnee: Some("wf_shadow_spectral"), ..plain() };
        assert_eq!(spectral.others().len(), 7);
    }

    #[test]
    fn a_larger_kernel_stands_in_until_its_own_is_there() {
        let only = |have: &'static [&'static str]| move |k: &str| have.contains(&k);
        assert_eq!(stand_in("wf_shade_svm_fast8", only(&[])), "wf_shade_svm_fast8", "none there: its own is compiled");
        assert_eq!(stand_in("wf_shade_svm_fast8", only(&["wf_shade_svm", "wf_shade_svm_sss8"])), "wf_shade_svm_sss8");
        assert_eq!(stand_in("wf_shade_svm_fast8", only(&["wf_shade_svm", "wf_shade_svm_fast8"])), "wf_shade_svm_fast8");
        assert_eq!(stand_in("wf_shade_svm_hair8", only(&["wf_shade_svm_sss8"])), "wf_shade_svm_hair8", "no hair in that one");
    }

    #[test]
    fn whatever_a_view_meets_has_one_made_ahead_to_stand_in() {
        let made: Vec<&str> = ahead().collect();
        assert_eq!(made.iter().collect::<std::collections::HashSet<_>>().len(), made.len(), "one twice: {made:?}");
        assert!(made.len() <= 47, "{}: each is a minute of a new machine's processor", made.len());
        for k in [
            "wf_shade_svm_fast8", "wf_shade_svm_fast16", "wf_shade_svm_fast", "wf_shade_svm_sss16", "wf_shade_svm_sss",
            "wf_shade_svm_hair8", "wf_shade_svm_hair16",
        ] {
            assert!(!made.contains(&k) && supersets(k).iter().any(|s| made.contains(s)), "{k}");
        }
        // the path tracer's before the live view's
        let at = |k: &str| made.iter().position(|m| *m == k).unwrap();
        assert!(FIRST.iter().chain(NEXT).all(|k| at(k) < at(LIVE[0])));
    }
}
