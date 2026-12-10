//! Pure helpers behind the Advanced Research Campaigns form: source discovery, path
//! validation, campaign naming and persisted operator preferences. Kept free of egui so the
//! behaviour is unit-tested.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const PREFERENCES_FILE: &str = "campaign-preferences.json";

/// Files discovered next to a selected source checkpoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceDiscovery {
    pub directory: PathBuf,
    pub config_json: Option<PathBuf>,
    pub tokenizer_json: Option<PathBuf>,
    pub suggested_name: String,
}

/// Resolve the checkpoint directory for a source (a directory, a `.safetensors` file or a
/// `*.safetensors.index.json`) and look for `config.json` / `tokenizer.json` beside it.
pub fn discover_source(source: &str) -> Option<SourceDiscovery> {
    let p = Path::new(source.trim());
    if p.as_os_str().is_empty() {
        return None;
    }
    let directory = if p.is_dir() {
        p.to_path_buf()
    } else if p.is_file() {
        p.parent()?.to_path_buf()
    } else {
        return None;
    };
    let find = |name: &str| {
        let c = directory.join(name);
        c.is_file().then_some(c)
    };
    let model = directory
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "model".into());
    Some(SourceDiscovery {
        config_json: find("config.json"),
        tokenizer_json: find("tokenizer.json"),
        suggested_name: format!("{model} research campaign"),
        directory,
    })
}

/// What a path field is expected to contain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathKind {
    /// Safetensors file, sharded index or checkpoint directory.
    Source,
    /// A JSON file (`config.json`, `tokenizer.json`).
    JsonFile,
    /// An output directory that may be created if its parent exists.
    OutputDir,
    /// An existing directory.
    ExistingDir,
    /// The `qml` engine executable.
    Executable,
}

/// Validation outcome for a single field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldCheck {
    /// Valid; carries a short confirmation.
    Ok(String),
    /// Empty optional field.
    Unset,
    /// Problem the operator must fix before starting.
    Error(String),
}

#[cfg(test)]
impl FieldCheck {
    pub fn is_error(&self) -> bool {
        matches!(self, Self::Error(_))
    }
}

pub fn check_path(value: &str, kind: PathKind, required: bool) -> FieldCheck {
    let t = value.trim();
    if t.is_empty() {
        return if required {
            FieldCheck::Error("required".into())
        } else {
            FieldCheck::Unset
        };
    }
    let p = Path::new(t);
    match kind {
        PathKind::Source => {
            if p.is_dir() {
                FieldCheck::Ok("checkpoint folder".into())
            } else if p.is_file() {
                let name = p
                    .file_name()
                    .map(|n| n.to_string_lossy().to_ascii_lowercase())
                    .unwrap_or_default();
                if name.ends_with(".safetensors") || name.ends_with(".safetensors.index.json") {
                    FieldCheck::Ok("safetensors source".into())
                } else {
                    FieldCheck::Error(
                        "expected a .safetensors file, a .safetensors.index.json index or a folder"
                            .into(),
                    )
                }
            } else {
                FieldCheck::Error("not found".into())
            }
        }
        PathKind::JsonFile => {
            if p.is_file() {
                FieldCheck::Ok("found".into())
            } else if p.is_dir() {
                FieldCheck::Error("this is a folder; select the JSON file".into())
            } else {
                FieldCheck::Error("file not found".into())
            }
        }
        PathKind::OutputDir => {
            if p.is_dir() {
                FieldCheck::Ok("folder exists".into())
            } else if p.exists() {
                FieldCheck::Error("exists but is not a folder".into())
            } else if p
                .parent()
                .is_some_and(|q| q.as_os_str().is_empty() || q.is_dir())
                || nearest_existing_ancestor(p).is_some()
            {
                FieldCheck::Ok("will be created".into())
            } else {
                FieldCheck::Error("drive or parent folder not found".into())
            }
        }
        PathKind::ExistingDir => {
            if p.is_dir() {
                FieldCheck::Ok("folder exists".into())
            } else {
                FieldCheck::Error("folder not found".into())
            }
        }
        PathKind::Executable => {
            if p.is_file() {
                FieldCheck::Ok("engine found".into())
            } else {
                FieldCheck::Error(
                    "engine not found — the Portable ZIP ships qml.exe next to qml-desktop.exe"
                        .into(),
                )
            }
        }
    }
}

fn nearest_existing_ancestor(p: &Path) -> Option<&Path> {
    p.ancestors()
        .skip(1)
        .find(|a| !a.as_os_str().is_empty() && a.is_dir())
}

/// Operator settings remembered between sessions. Profile selection is deliberately not
/// persisted: every new campaign starts from the conservative default selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct CampaignPreferences {
    pub output_root: Option<String>,
    pub scratch_dir: Option<String>,
    pub qml_exe: Option<String>,
    pub backend: Option<String>,
    pub kv_cache: Option<String>,
    pub benchmark_suite: Option<String>,
    pub benchmark_suites: Option<Vec<String>>,
    pub max_generation_tokens: Option<usize>,
    pub max_threads: Option<usize>,
    pub min_free_ram_gib: Option<f32>,
    pub max_temp_gib: Option<String>,
    pub use_checkpoints: Option<bool>,
    pub streaming_reference: Option<bool>,
    pub calibrate: Option<bool>,
}

pub fn preferences_path() -> PathBuf {
    crate::state::app_data_dir().join(PREFERENCES_FILE)
}

pub fn load_preferences_from(path: &Path) -> CampaignPreferences {
    std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok())
        .unwrap_or_default()
}

pub fn save_preferences_to(path: &Path, prefs: &CampaignPreferences) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(prefs).map_err(|e| e.to_string())?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    qml_campaign::layout::write_atomic(path, &bytes).map_err(|e| e.to_string())
}

/// Only accept a persisted enumerated value if it is still one of the supported options.
pub fn accept_choice(saved: Option<&String>, allowed: &[&str]) -> Option<String> {
    saved.filter(|s| allowed.contains(&s.as_str())).cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("qml_form_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn discovers_config_and_tokenizer_beside_folder_or_file() {
        let d = tmp("discover").join("LFM2.5-24B-A2B");
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), "{}").unwrap();
        std::fs::write(d.join("tokenizer.json"), "{}").unwrap();
        std::fs::write(d.join("model.safetensors.index.json"), "{}").unwrap();
        let a = discover_source(&d.display().to_string()).unwrap();
        assert_eq!(a.config_json, Some(d.join("config.json")));
        assert_eq!(a.tokenizer_json, Some(d.join("tokenizer.json")));
        assert_eq!(a.suggested_name, "LFM2.5-24B-A2B research campaign");
        let b =
            discover_source(&d.join("model.safetensors.index.json").display().to_string()).unwrap();
        assert_eq!(a, b);
        std::fs::remove_file(d.join("tokenizer.json")).unwrap();
        assert_eq!(
            discover_source(&d.display().to_string())
                .unwrap()
                .tokenizer_json,
            None
        );
        assert!(discover_source("").is_none());
        assert!(discover_source(&d.join("missing").display().to_string()).is_none());
    }

    #[test]
    fn path_checks_distinguish_required_optional_and_kinds() {
        let d = tmp("checks");
        let st = d.join("m.safetensors");
        std::fs::write(&st, b"x").unwrap();
        let other = d.join("notes.txt");
        std::fs::write(&other, b"x").unwrap();
        let s = |p: &Path| p.display().to_string();
        assert!(check_path("", PathKind::Source, true).is_error());
        assert_eq!(
            check_path("  ", PathKind::ExistingDir, false),
            FieldCheck::Unset
        );
        assert!(matches!(
            check_path(&s(&st), PathKind::Source, true),
            FieldCheck::Ok(_)
        ));
        assert!(matches!(
            check_path(&s(&d), PathKind::Source, true),
            FieldCheck::Ok(_)
        ));
        assert!(check_path(&s(&other), PathKind::Source, true).is_error());
        assert!(check_path(&s(&d), PathKind::JsonFile, true).is_error());
        assert_eq!(
            check_path(&s(&d.join("new/campaigns")), PathKind::OutputDir, true),
            FieldCheck::Ok("will be created".into())
        );
        assert!(check_path(&s(&st), PathKind::OutputDir, true).is_error());
        assert!(check_path(&s(&d.join("nope")), PathKind::ExistingDir, false).is_error());
        assert!(check_path(&s(&d.join("qml.exe")), PathKind::Executable, true).is_error());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn preferences_round_trip_and_tolerate_corruption() {
        let d = tmp("prefs");
        let path = d.join("sub").join(PREFERENCES_FILE);
        assert_eq!(load_preferences_from(&path), CampaignPreferences::default());
        let p = CampaignPreferences {
            output_root: Some("D:\\QML\\campaigns".into()),
            backend: Some("gpu-hybrid".into()),
            max_threads: Some(10),
            min_free_ram_gib: Some(6.0),
            ..Default::default()
        };
        save_preferences_to(&path, &p).unwrap();
        assert_eq!(load_preferences_from(&path), p);
        std::fs::write(&path, b"{not json").unwrap();
        assert_eq!(load_preferences_from(&path), CampaignPreferences::default());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn persisted_choices_must_remain_supported() {
        let allowed = ["gpu-hybrid", "gpu", "cpu"];
        assert_eq!(
            accept_choice(Some(&"cpu".to_owned()), &allowed),
            Some("cpu".into())
        );
        assert_eq!(accept_choice(Some(&"cuda".to_owned()), &allowed), None);
        assert_eq!(accept_choice(None, &allowed), None);
    }
}
