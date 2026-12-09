//! Research profiles offered to campaigns, derived from the authoritative engine definitions
//! (`qml_quant::ResonanceProfile`) rather than a duplicated hand-maintained list.

use qml_quant::ResonanceProfile;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileFamily {
    /// The single conventional baseline per source model (AGENTS.md QMR-first policy).
    ConventionalBaseline,
    /// Original Project Resonance MAP-B ladder.
    Resonance,
    /// PROJECT TITAN role-protected / calibrated sub-2-bit ladder.
    TitanResonance,
}

/// One selectable campaign profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileSpec {
    /// Value accepted by `qml resonance-ladder --profiles`.
    pub key: String,
    /// Label the ladder engine uses for the artifact (`<label lowercase>.qmf`).
    pub label: String,
    /// Engine target bits per parameter (the measured complete-artifact bpp is reported later).
    pub target_bpp: f64,
    pub family: ProfileFamily,
}

/// Every profile the ladder engine accepts for campaigns, in descending target bpp per family.
pub fn research_profiles() -> Vec<ProfileSpec> {
    let mut out = vec![ProfileSpec {
        key: "int3".into(),
        label: "INT3_HADAMARD".into(),
        target_bpp: 3.25,
        family: ProfileFamily::ConventionalBaseline,
    }];
    for (family, list) in [
        (ProfileFamily::Resonance, &ResonanceProfile::ALL[..]),
        (
            ProfileFamily::TitanResonance,
            &ResonanceProfile::TITAN_LADDER[..],
        ),
    ] {
        for p in list {
            out.push(ProfileSpec {
                key: p.code().to_lowercase(),
                label: p.code().to_owned(),
                target_bpp: p.target_bpp(),
                family,
            });
        }
    }
    out
}

/// Conservative default selection: the INT3 baseline plus two QMR rungs. Expensive campaigns
/// never select every profile automatically.
pub fn default_profile_keys() -> Vec<String> {
    vec!["int3".into(), "qmr-275".into(), "qmr-200-v2".into()]
}

/// Map a ladder artifact label (optionally `_GPTQ`-suffixed) back to its profile key.
pub fn key_for_label(label: &str) -> Option<String> {
    let base = label.strip_suffix("_GPTQ").unwrap_or(label);
    research_profiles()
        .into_iter()
        .find(|p| p.label.eq_ignore_ascii_case(base))
        .map(|p| p.key)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_keys_are_accepted_by_the_engine_and_unique() {
        let profiles = research_profiles();
        let mut keys: Vec<_> = profiles.iter().map(|p| p.key.clone()).collect();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), profiles.len(), "duplicate profile keys");
        for p in &profiles {
            if p.family != ProfileFamily::ConventionalBaseline {
                let parsed = ResonanceProfile::from_code(&p.key).expect("engine accepts key");
                assert_eq!(parsed.code(), p.label);
            }
        }
        for required in [
            "int3",
            "qmr-300",
            "qmr-275",
            "qmr-250",
            "qmr-225",
            "qmr-200",
            "qmr-200-v2",
            "qmr-190",
            "qmr-180",
            "qmr-175",
            "qmr-175-v2",
            "qmr-165",
            "qmr-150",
            "qmr-150-v2",
        ] {
            assert!(keys.iter().any(|k| k == required), "missing {required}");
        }
        for d in default_profile_keys() {
            assert!(keys.contains(&d));
        }
        assert!(default_profile_keys().len() < profiles.len());
    }

    #[test]
    fn labels_map_back_to_keys() {
        assert_eq!(key_for_label("INT3_HADAMARD_GPTQ").as_deref(), Some("int3"));
        assert_eq!(key_for_label("QMR-175-V2").as_deref(), Some("qmr-175-v2"));
        assert_eq!(key_for_label("UNKNOWN"), None);
    }
}
