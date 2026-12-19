//! Q-Forge — ADVANCED RESEARCH CAMPAIGNS.
//!
//! Front end for the shared `qml-campaign` controller: configure a campaign, start it with
//! BEGIN RESEARCH CAMPAIGN, watch the twelve stages and live engine telemetry, cancel, and
//! browse / reopen / resume / compare / export past campaigns. All measurements shown here come
//! from engine output stored in the campaign directory; anything not measured is labelled so.
//!
//! Pause is deliberately not offered: heavy stages run in a child `qml` process that cannot be
//! suspended portably. Cancel + Resume provides the supported equivalent (verified caches,
//! checkpoints and completed profiles are reused).

use crate::QmlDesktopApp;
use crate::campaign_form::{
    CampaignPreferences, FieldCheck, PathKind, accept_choice, check_path, discover_source,
    load_preferences_from, preferences_path, save_preferences_to,
};
use crate::theme::{
    AMBER, AMETHYST, CRIMSON, CYAN, EMERALD, TEXT_MUTED, TEXT_PRIMARY, ULTRAVIOLET, accent_card,
    glass_card, metric_tile, pill_badge,
};
use eframe::egui::{self, Color32, RichText};
use qml_campaign::{
    CampaignConfig, CampaignRunner, CampaignState, CampaignSummary, ProfileFamily, ProfileStatus,
    StageStatus, default_profile_keys, list_campaigns, research_profiles,
};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const ROOTS_FILE: &str = "campaign-roots.json";

pub struct CampaignUi {
    pub open: bool,
    name: String,
    source: String,
    config_json: String,
    tokenizer_json: String,
    source_model_id: String,
    source_revision: String,
    output_root: String,
    scratch_dir: String,
    selected: BTreeSet<String>,
    streaming_reference: bool,
    calibrate: bool,
    corpus: String,
    corpus_file: String,
    run_benchmarks: bool,
    benchmark_suite: String,
    benchmark_suites: Vec<String>,
    backend: String,
    kv_cache: String,
    context_limit: String,
    max_generation_tokens: usize,
    use_checkpoints: bool,
    max_threads: usize,
    min_free_ram_gib: f32,
    max_temp_gib: String,
    hash_source: bool,
    hash_artifacts: bool,
    estimate: Option<Result<qml_campaign::source::ResourceEstimate, String>>,
    runner: Option<CampaignRunner>,
    viewing: Option<CampaignState>,
    history: Vec<CampaignSummary>,
    compare: BTreeSet<PathBuf>,
    known_roots: Vec<PathBuf>,
    message: Option<(String, Color32)>,
    qml_exe: String,
    confirm_start: bool,
    /// Values last filled automatically from source discovery; a field is only overwritten
    /// again while it still holds the automatic value (never after the operator edits it).
    auto_config: Option<String>,
    auto_tokenizer: Option<String>,
    auto_name: Option<String>,
}

const BACKENDS: &[&str] = &["gpu-hybrid", "gpu", "cpu"];
const KV_CACHES: &[&str] = &["int8", "fp64"];
const SUITES: &[&str] = &[
    "titan-suite-v1",
    "chimera-suite-v1",
    "scribe-suite-v1",
    "convergence-suite-v1",
];

fn default_output_root() -> String {
    if cfg!(windows) && Path::new("D:\\").exists() {
        "D:\\QML-CHIMERA\\research-campaigns".into()
    } else {
        std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" })
            .map(|h| {
                PathBuf::from(h)
                    .join("QML-Research-Campaigns")
                    .display()
                    .to_string()
            })
            .unwrap_or_default()
    }
}

fn roots_path() -> PathBuf {
    crate::state::app_data_dir().join(ROOTS_FILE)
}

fn load_roots() -> Vec<PathBuf> {
    std::fs::read(roots_path())
        .ok()
        .and_then(|b| serde_json::from_slice::<Vec<PathBuf>>(&b).ok())
        .unwrap_or_default()
}

fn save_roots(roots: &[PathBuf]) {
    if let Ok(b) = serde_json::to_vec_pretty(roots) {
        let _ = qml_campaign::layout::write_atomic(&roots_path(), &b);
    }
}

impl Default for CampaignUi {
    fn default() -> Self {
        let mut ui = Self {
            open: false,
            name: String::new(),
            source: String::new(),
            config_json: String::new(),
            tokenizer_json: String::new(),
            source_model_id: String::new(),
            source_revision: String::new(),
            output_root: default_output_root(),
            scratch_dir: String::new(),
            selected: default_profile_keys().into_iter().collect(),
            streaming_reference: true,
            calibrate: false,
            corpus: "general".into(),
            corpus_file: String::new(),
            run_benchmarks: true,
            benchmark_suite: "titan-suite-v1".into(),
            benchmark_suites: vec!["titan-suite-v1".into()],
            backend: "gpu-hybrid".into(),
            kv_cache: "int8".into(),
            context_limit: String::new(),
            max_generation_tokens: 96,
            use_checkpoints: true,
            max_threads: qml_forge::ForgeResourcePolicy::safe_default_threads(),
            min_free_ram_gib: 4.0,
            max_temp_gib: String::new(),
            hash_source: false,
            hash_artifacts: true,
            estimate: None,
            runner: None,
            viewing: None,
            history: Vec::new(),
            compare: BTreeSet::new(),
            known_roots: load_roots(),
            message: None,
            qml_exe: qml_campaign::locate_qml_executable()
                .map(|p| p.display().to_string())
                .unwrap_or_default(),
            confirm_start: false,
            auto_config: None,
            auto_tokenizer: None,
            auto_name: None,
        };
        ui.apply_preferences(&load_preferences_from(&preferences_path()));
        ui.refresh_history();
        ui
    }
}

fn gib(b: u64) -> String {
    format!("{:.2} GiB", b as f64 / 1_073_741_824.0)
}

fn stage_color(s: &StageStatus) -> Color32 {
    match s {
        StageStatus::Completed { .. } => EMERALD,
        StageStatus::Skipped { .. } => TEXT_MUTED,
        StageStatus::Running => CYAN,
        StageStatus::Pending => AMETHYST,
        StageStatus::Failed { .. } | StageStatus::Interrupted => CRIMSON,
        StageStatus::Blocked { .. } | StageStatus::Cancelled => AMBER,
    }
}

fn row_f64(p: &qml_campaign::ProfileRecord, key: &str) -> Option<f64> {
    p.ladder_row.as_ref()?.get(key)?.as_f64()
}

fn fmt_opt(v: Option<f64>, d: usize) -> String {
    v.map_or_else(|| "not measured".into(), |x| format!("{x:.d$}"))
}

fn open_folder(path: &Path) {
    let cmd = if cfg!(windows) {
        "explorer"
    } else if cfg!(target_os = "macos") {
        "open"
    } else {
        "xdg-open"
    };
    let _ = std::process::Command::new(cmd).arg(path).spawn();
}

impl CampaignUi {
    /// Apply saved operator preferences. Invalid or stale values are ignored; profile
    /// selection is intentionally never restored (defaults stay conservative).
    fn apply_preferences(&mut self, p: &CampaignPreferences) {
        if let Some(v) = p.output_root.as_ref().filter(|v| !v.trim().is_empty()) {
            self.output_root = v.clone();
        }
        if let Some(v) = &p.scratch_dir {
            self.scratch_dir = v.clone();
        }
        if let Some(v) = p.qml_exe.as_ref().filter(|v| Path::new(v.trim()).is_file()) {
            self.qml_exe = v.clone();
        }
        if let Some(v) = accept_choice(p.backend.as_ref(), BACKENDS) {
            self.backend = v;
        }
        if let Some(v) = accept_choice(p.kv_cache.as_ref(), KV_CACHES) {
            self.kv_cache = v;
        }
        if let Some(v) = accept_choice(p.benchmark_suite.as_ref(), SUITES) {
            self.benchmark_suite = v;
            self.benchmark_suites = vec![self.benchmark_suite.clone()];
        }
        if let Some(saved) = &p.benchmark_suites {
            self.benchmark_suites = SUITES
                .iter()
                .filter(|s| saved.iter().any(|v| v == **s))
                .map(|s| (*s).to_string())
                .collect();
        }
        if let Some(v) = p.max_generation_tokens.filter(|v| (1..=2048).contains(v)) {
            self.max_generation_tokens = v;
        }
        if let Some(v) = p.max_threads.filter(|v| (1..=256).contains(v)) {
            self.max_threads = v;
        }
        if let Some(v) = p
            .min_free_ram_gib
            .filter(|v| v.is_finite() && (0.0..=256.0).contains(v))
        {
            self.min_free_ram_gib = v;
        }
        if let Some(v) = &p.max_temp_gib {
            self.max_temp_gib = v.clone();
        }
        if let Some(v) = p.use_checkpoints {
            self.use_checkpoints = v;
        }
        if let Some(v) = p.streaming_reference {
            self.streaming_reference = v;
        }
        if let Some(v) = p.calibrate {
            self.calibrate = v;
        }
    }

    fn current_preferences(&self) -> CampaignPreferences {
        CampaignPreferences {
            output_root: Some(self.output_root.trim().to_owned()),
            scratch_dir: Some(self.scratch_dir.trim().to_owned()),
            qml_exe: Some(self.qml_exe.trim().to_owned()),
            backend: Some(self.backend.clone()),
            kv_cache: Some(self.kv_cache.clone()),
            benchmark_suite: Some(self.benchmark_suite.clone()),
            benchmark_suites: Some(self.benchmark_suites.clone()),
            max_generation_tokens: Some(self.max_generation_tokens),
            max_threads: Some(self.max_threads),
            min_free_ram_gib: Some(self.min_free_ram_gib),
            max_temp_gib: Some(self.max_temp_gib.trim().to_owned()),
            use_checkpoints: Some(self.use_checkpoints),
            streaming_reference: Some(self.streaming_reference),
            calibrate: Some(self.calibrate),
        }
    }

    /// Fill config.json, tokenizer.json and the campaign name from the source location,
    /// without overwriting anything the operator typed.
    fn apply_source_discovery(&mut self) {
        self.estimate = None;
        let Some(d) = discover_source(&self.source) else {
            return;
        };
        let fill = |field: &mut String, auto: &mut Option<String>, found: Option<String>| {
            let untouched = field.trim().is_empty() || auto.as_deref() == Some(field.as_str());
            if let (true, Some(v)) = (untouched, found) {
                *field = v.clone();
                *auto = Some(v);
            }
        };
        let cfg = d.config_json.map(|p| p.display().to_string());
        let tok = d.tokenizer_json.map(|p| p.display().to_string());
        let name = (!d.suggested_name.is_empty())
            .then(|| format!("{} research campaign", d.suggested_name));
        fill(&mut self.config_json, &mut self.auto_config, cfg);
        fill(&mut self.tokenizer_json, &mut self.auto_tokenizer, tok);
        fill(&mut self.name, &mut self.auto_name, name);
    }

    /// Human-readable reasons the campaign cannot start yet (empty when ready).
    fn blocking_problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.run_benchmarks && self.benchmark_suites.is_empty() {
            out.push("Select at least one benchmark suite, or turn benchmarks off.".into());
        }
        let mut check =
            |label: &str, value: &str, kind: PathKind| match check_path(value, kind, true) {
                FieldCheck::Error(e) => out.push(format!("{label}: {e}")),
                FieldCheck::Unset => out.push(format!("{label} is required")),
                FieldCheck::Ok(_) => {}
            };
        check("Source checkpoint", &self.source, PathKind::Source);
        check("config.json", &self.config_json, PathKind::JsonFile);
        check("tokenizer.json", &self.tokenizer_json, PathKind::JsonFile);
        check("Output folder", &self.output_root, PathKind::OutputDir);
        check("qml engine", &self.qml_exe, PathKind::Executable);
        if let FieldCheck::Error(e) = check_path(&self.scratch_dir, PathKind::ExistingDir, false) {
            out.push(format!("Scratch folder: {e}"));
        }
        if self.name.trim().is_empty() {
            out.push("Campaign name is required".into());
        }
        if self.selected.is_empty() {
            out.push("select at least one compression profile".into());
        }
        if !self.max_temp_gib.trim().is_empty()
            && self
                .max_temp_gib
                .trim()
                .parse::<f64>()
                .map_or(true, |v| v.is_nan() || v <= 0.0)
        {
            out.push("max temp must be a positive number of GiB".into());
        }
        if !self.context_limit.trim().is_empty()
            && !self
                .context_limit
                .trim()
                .parse::<usize>()
                .is_ok_and(|v| qml_campaign::CONTEXT_LIMIT_RANGE.contains(&v))
        {
            out.push(format!(
                "context limit must be a whole number from {} to {}",
                qml_campaign::CONTEXT_LIMIT_RANGE.start(),
                qml_campaign::CONTEXT_LIMIT_RANGE.end()
            ));
        }
        out
    }

    pub fn is_running(&self) -> bool {
        self.runner.as_ref().is_some_and(CampaignRunner::is_running)
    }

    pub fn refresh_history(&mut self) {
        let live = self.is_running();
        let mut roots = self.known_roots.clone();
        let current = PathBuf::from(self.output_root.trim());
        if !current.as_os_str().is_empty() && !roots.contains(&current) {
            roots.push(current);
        }
        let mut all: Vec<CampaignSummary> = roots
            .iter()
            .flat_map(|r| list_campaigns(r, !live))
            .collect();
        all.sort_by_key(|a| std::cmp::Reverse(a.updated_unix));
        all.dedup_by(|a, b| a.directory == b.directory);
        self.history = all;
    }

    fn build_config(&self) -> Result<CampaignConfig, String> {
        let req = |s: &str, what: &str| -> Result<PathBuf, String> {
            let t = s.trim();
            if t.is_empty() {
                Err(format!("{what} is required"))
            } else {
                Ok(PathBuf::from(t))
            }
        };
        let opt_str = |s: &str| {
            let t = s.trim();
            (!t.is_empty()).then(|| t.to_owned())
        };
        let config = CampaignConfig {
            name: self.name.trim().to_owned(),
            source: req(&self.source, "source checkpoint")?,
            config_json: req(&self.config_json, "config.json")?,
            tokenizer_json: req(&self.tokenizer_json, "tokenizer.json")?,
            source_model_id: opt_str(&self.source_model_id),
            source_revision: opt_str(&self.source_revision),
            model_scope: None,
            // Preserve catalog order (descending bpp per family) for the engine.
            profiles: research_profiles()
                .into_iter()
                .filter(|p| self.selected.contains(&p.key))
                .map(|p| p.key)
                .collect(),
            streaming_reference: self.streaming_reference,
            calibrate: self.calibrate,
            calibration_corpus: self.calibrate.then(|| self.corpus.clone()),
            calibration_file: (self.calibrate && self.corpus == "custom")
                .then(|| PathBuf::from(&self.corpus_file)),
            run_benchmarks: self.run_benchmarks,
            benchmark_suite: self.benchmark_suite.clone(),
            benchmark_suites: self.benchmark_suites.clone(),
            backend: self.backend.clone(),
            kv_cache: self.kv_cache.clone(),
            context_limit: match self.context_limit.trim() {
                "" => None,
                v => Some(
                    v.parse()
                        .map_err(|_| "context limit must be a positive integer".to_owned())?,
                ),
            },
            max_generation_tokens: self.max_generation_tokens,
            output_root: req(&self.output_root, "campaign output folder")?,
            scratch_dir: opt_str(&self.scratch_dir).map(PathBuf::from),
            use_checkpoints: self.use_checkpoints,
            max_threads: Some(self.max_threads.max(1)),
            min_free_ram_gib: Some(f64::from(self.min_free_ram_gib.max(0.0))),
            max_temp_gib: match self.max_temp_gib.trim() {
                "" => None,
                v => Some(
                    v.parse()
                        .map_err(|_| "temporary-storage limit must be a number (GiB)".to_owned())?,
                ),
            },
            hash_source: self.hash_source,
            hash_artifacts: self.hash_artifacts,
        };
        config.validate()?;
        for (p, what) in [
            (&config.config_json, "config.json"),
            (&config.tokenizer_json, "tokenizer.json"),
        ] {
            if !p.is_file() {
                return Err(format!("{what} not found: {}", p.display()));
            }
        }
        Ok(config)
    }

    fn engine(&mut self) -> Option<PathBuf> {
        let p = PathBuf::from(self.qml_exe.trim());
        if p.is_file() {
            return Some(p);
        }
        self.message = Some((
            "The qml command-line engine was not found. Use the Portable ZIP package (qml.exe \
             ships next to qml-desktop.exe) or set the engine path in the configuration."
                .into(),
            CRIMSON,
        ));
        None
    }

    fn run_estimate(&mut self) {
        self.estimate = Some(self.build_config().and_then(|c| {
            let (bytes, params, _) = qml_campaign::source::quick_scan(&c.source)?;
            Ok(qml_campaign::source::estimate_resources(&c, bytes, params))
        }));
    }

    fn begin(&mut self) {
        let Some(exe) = self.engine() else {
            return;
        };
        match self.build_config() {
            Ok(cfg) => {
                let root = cfg.output_root.clone();
                match CampaignRunner::start(cfg, exe) {
                    Ok(r) => {
                        if !self.known_roots.contains(&root) {
                            self.known_roots.push(root);
                            save_roots(&self.known_roots);
                        }
                        self.viewing = None;
                        self.runner = Some(r);
                        self.message = Some(("Research campaign started.".into(), EMERALD));
                        if let Err(e) =
                            save_preferences_to(&preferences_path(), &self.current_preferences())
                        {
                            self.message = Some((
                                format!("Campaign started; preferences not saved: {e}"),
                                AMBER,
                            ));
                        }
                    }
                    Err(e) => self.message = Some((e, CRIMSON)),
                }
            }
            Err(e) => self.message = Some((e, CRIMSON)),
        }
    }

    fn resume(&mut self, dir: &Path) {
        let Some(exe) = self.engine() else {
            return;
        };
        match CampaignRunner::resume(dir, exe) {
            Ok(r) => {
                self.viewing = None;
                self.runner = Some(r);
                self.message = Some((
                    "Campaign resumed — completed profiles and verified caches are reused.".into(),
                    EMERALD,
                ));
            }
            Err(e) => self.message = Some((e, CRIMSON)),
        }
    }

    /// Load a stored campaign's configuration into the form (for a new run with changes).
    fn load_into_form(&mut self, s: &CampaignState) {
        let c = &s.config;
        self.name = format!("{} (rerun)", c.name);
        self.source = c.source.display().to_string();
        self.config_json = c.config_json.display().to_string();
        self.tokenizer_json = c.tokenizer_json.display().to_string();
        self.source_model_id = c.source_model_id.clone().unwrap_or_default();
        self.source_revision = c.source_revision.clone().unwrap_or_default();
        self.output_root = c.output_root.display().to_string();
        self.scratch_dir = c
            .scratch_dir
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        self.selected = c.profiles.iter().cloned().collect();
        self.streaming_reference = c.streaming_reference;
        self.calibrate = c.calibrate;
        self.corpus = c
            .calibration_corpus
            .clone()
            .unwrap_or_else(|| "general".into());
        self.corpus_file = c
            .calibration_file
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_default();
        self.run_benchmarks = c.run_benchmarks;
        self.benchmark_suite = c.benchmark_suite.clone();
        self.benchmark_suites = c.suites().to_vec();
        self.backend = c.backend.clone();
        self.kv_cache = c.kv_cache.clone();
        self.context_limit = c.context_limit.map(|v| v.to_string()).unwrap_or_default();
        self.max_generation_tokens = c.max_generation_tokens;
        self.use_checkpoints = c.use_checkpoints;
        self.max_threads = c.max_threads.unwrap_or(self.max_threads);
        self.min_free_ram_gib = c.min_free_ram_gib.unwrap_or(4.0) as f32;
        self.max_temp_gib = c.max_temp_gib.map(|v| v.to_string()).unwrap_or_default();
        self.hash_source = c.hash_source;
        self.hash_artifacts = c.hash_artifacts;
    }
}

/// Width reserved for the label column of the configuration form.
const LABEL_WIDTH: f32 = 210.0;
/// Approximate width of one file-selection button (used to size the text field beside it).
const PICKER_WIDTH: f32 = 118.0;
/// Narrowest text field before the row is allowed to scroll horizontally.
const MIN_FIELD_WIDTH: f32 = 220.0;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Picker {
    None,
    Folder,
    Source,
    Json,
    Exe,
}

impl Picker {
    fn buttons(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Source => 2.0,
            _ => 1.0,
        }
    }
}

/// Right-aligned label cell with a required/optional marker and an explanatory tooltip.
fn form_label(ui: &mut egui::Ui, label: &str, required: bool, tip: &str) {
    ui.allocate_ui_with_layout(
        egui::vec2(LABEL_WIDTH, ui.spacing().interact_size.y),
        egui::Layout::right_to_left(egui::Align::Center),
        |ui| {
            ui.set_min_width(LABEL_WIDTH);
            if required {
                ui.label(RichText::new("*").color(CYAN).strong())
                    .on_hover_text("Required");
            } else {
                ui.label(RichText::new("optional").color(TEXT_MUTED).small());
            }
            ui.label(RichText::new(label).color(TEXT_PRIMARY))
                .on_hover_text(tip);
        },
    );
}

/// Status line under a field, aligned with the input column.
fn field_status(ui: &mut egui::Ui, check: &FieldCheck) {
    let (text, color) = match check {
        FieldCheck::Ok(m) => (format!("✔ {m}"), EMERALD),
        FieldCheck::Error(m) => (format!("✖ {m}"), CRIMSON),
        FieldCheck::Unset => return,
    };
    ui.horizontal(|ui| {
        ui.add_space(LABEL_WIDTH + ui.spacing().item_spacing.x);
        ui.label(RichText::new(text).color(color).small());
    });
}

/// One responsive form row: label, a text field that fills the remaining width (full path on
/// hover, horizontal scrolling for long values) and file-selection buttons. Returns true when
/// the value changed (typed or picked).
#[allow(clippy::too_many_arguments)]
fn form_row(
    ui: &mut egui::Ui,
    label: &str,
    required: bool,
    tip: &str,
    value: &mut String,
    hint: &str,
    picker: Picker,
    enabled: bool,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        form_label(ui, label, required, tip);
        let reserve = picker.buttons() * PICKER_WIDTH;
        let width = (ui.available_width() - reserve).max(MIN_FIELD_WIDTH);
        let edit = egui::TextEdit::singleline(value)
            .hint_text(hint)
            .desired_width(width)
            .font(egui::TextStyle::Monospace);
        let resp = ui.add_enabled(enabled, edit);
        changed |= resp.changed();
        let full = value.trim();
        if !full.is_empty() {
            resp.on_hover_text(full.to_owned());
        }
        ui.add_enabled_ui(enabled, |ui| {
            let picked = match picker {
                Picker::None => None,
                Picker::Folder => ui
                    .button("Browse folder…")
                    .clicked()
                    .then(|| rfd::FileDialog::new().pick_folder())
                    .flatten(),
                Picker::Source => {
                    let file = ui
                        .button("File…")
                        .on_hover_text("A .safetensors file or a .safetensors.index.json index")
                        .clicked()
                        .then(|| {
                            rfd::FileDialog::new()
                                .add_filter("Safetensors / Index", &["safetensors", "json"])
                                .pick_file()
                        })
                        .flatten();
                    let dir = ui
                        .button("Folder…")
                        .on_hover_text("A checkpoint folder (sharded models)")
                        .clicked()
                        .then(|| rfd::FileDialog::new().pick_folder())
                        .flatten();
                    file.or(dir)
                }
                Picker::Json => ui
                    .button("Browse file…")
                    .clicked()
                    .then(|| {
                        rfd::FileDialog::new()
                            .add_filter("JSON", &["json"])
                            .pick_file()
                    })
                    .flatten(),
                Picker::Exe => ui
                    .button("Browse file…")
                    .clicked()
                    .then(|| rfd::FileDialog::new().pick_file())
                    .flatten(),
            };
            if let Some(p) = picked {
                *value = p.display().to_string();
                changed = true;
            }
        });
    });
    changed
}

/// Keep a full-width card so its contents can use all horizontal space.
fn wide_card(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui)) {
    glass_card().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        add(ui);
    });
}

fn section_title(ui: &mut egui::Ui, title: &str, subtitle: &str) {
    ui.label(RichText::new(title).color(TEXT_PRIMARY).strong().size(14.5));
    if !subtitle.is_empty() {
        ui.label(RichText::new(subtitle).color(TEXT_MUTED));
    }
    ui.add_space(4.0);
}

/// Register a campaign artifact in Q-Hub; returns the registry entry.
fn register_artifact(
    app: &mut QmlDesktopApp,
    state: &CampaignState,
    p: &qml_campaign::ProfileRecord,
) -> Result<qml_serve::RegisteredModel, String> {
    let rel = p.artifact.as_ref().ok_or("profile has no artifact")?;
    let path = state.directory.join(rel);
    let mut reg = qml_serve::ModelRegistry::load_default();
    let entry = reg.register_local_path(
        &path,
        None,
        Some(&state.config.config_json),
        Some(&state.config.tokenizer_json),
        state.config.source_model_id.clone(),
        state.config.source_revision.clone(),
        Some(p.label.clone()),
        p.artifact_sha256.clone(),
        false,
    )?;
    reg.save_default()?;
    app.qsynapse.refresh_qhub();
    Ok(entry)
}

pub fn show(app: &mut QmlDesktopApp, ui: &mut egui::Ui, ctx: &egui::Context) {
    let running = app.campaigns.is_running();
    if running {
        ctx.request_repaint_after(std::time::Duration::from_millis(500));
    } else if app.campaigns.runner.is_some() {
        // The worker finished: keep its final state visible and refresh history once.
        if let Some(r) = app.campaigns.runner.take() {
            app.campaigns.viewing = Some(r.snapshot());
            app.campaigns.refresh_history();
        }
    }

    if let Some((msg, color)) = app.campaigns.message.clone() {
        accent_card().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(msg).color(color));
                if ui.small_button("Dismiss").clicked() {
                    app.campaigns.message = None;
                }
            });
        });
        ui.add_space(6.0);
    }

    egui::CollapsingHeader::new(
        RichText::new("Campaign configuration")
            .color(TEXT_PRIMARY)
            .strong(),
    )
    .default_open(!running)
    .show(ui, |ui| show_config(app, ui, running));
    ui.add_space(8.0);
    show_progress(app, ui, ctx);
    ui.add_space(8.0);
    show_history(app, ui);
}

const TIP_STREAMING: &str = "Evaluate the original model layer by layer from disk instead of \
loading it whole. Needed for models larger than host RAM (e.g. 24B); slower for small models.";
const TIP_CALIBRATE: &str = "Collect activation statistics (a Hessian approximation) on a small \
calibration corpus and use GPTQ error compensation while quantizing. Usually improves quality at \
the cost of extra time, RAM and a cached calibration file.";
const TIP_BACKEND: &str = "Execution backend for evaluation and benchmarks. gpu-hybrid places as \
many layers on the GPU as fit in VRAM and runs the rest on the CPU.";
const TIP_KV: &str = "Attention key/value cache precision. int8 stores keys and values in 8 bits \
with scales instead of 64-bit floats, greatly reducing KV memory at a small accuracy cost.";
const TIP_CHECKPOINTS: &str = "Write forge checkpoints so an interrupted compression resumes from \
the last completed tensor instead of starting over.";
const TIP_THREADS: &str = "Upper bound on worker threads for compression, calibration and \
evaluation. Lower it if the host becomes unstable.";
const TIP_MIN_RAM: &str = "If free host RAM falls below this value the forge suspends safely \
and records its checkpoint status instead of risking host instability.";
const TIP_MAX_TEMP: &str = "Upper bound on temporary scratch storage. Leave empty for the engine \
default.";
const TIP_HASH_SOURCE: &str = "Record SHA-256 of every source file in the campaign provenance. \
Reads the whole checkpoint once (slow for large models).";
const TIP_HASH_ARTIFACTS: &str = "Re-read each published artifact and verify its SHA-256 before \
writing the recovery bundle and archive manifest.";

fn family_tip(f: ProfileFamily) -> &'static str {
    match f {
        ProfileFamily::ConventionalBaseline => {
            "Conventional scalar quantization baselines (e.g. INT3 with Hadamard rotation). \
             Useful reference points for the research profiles."
        }
        ProfileFamily::Resonance => {
            "Project Resonance mixed-precision allocations (MAP-B) near 2 bits per parameter. \
             The target bpp is the allocator budget; the measured artifact bpp is reported later."
        }
        ProfileFamily::TitanResonance => {
            "Project Titan sub-2-bit allocations. Experimental: expect large quality loss on \
             most models."
        }
    }
}

fn show_config(app: &mut QmlDesktopApp, ui: &mut egui::Ui, running: bool) {
    let c = &mut app.campaigns;
    let editable = !running;
    ui.spacing_mut().interact_size.y = ui.spacing().interact_size.y.max(26.0);

    wide_card(ui, |ui| {
        section_title(
            ui,
            "Source model",
            "Select a checkpoint folder or file; config.json and tokenizer.json beside it are \
             filled in automatically.",
        );
        if form_row(
            ui,
            "Source checkpoint",
            true,
            "Safetensors file, sharded index or checkpoint folder. Opened read-only.",
            &mut c.source,
            "D:\\models\\LFM2.5-24B-A2B",
            Picker::Source,
            editable,
        ) {
            c.apply_source_discovery();
        }
        field_status(ui, &check_path(&c.source, PathKind::Source, true));
        if form_row(
            ui,
            "config.json",
            true,
            "Model architecture configuration.",
            &mut c.config_json,
            "detected from the source folder",
            Picker::Json,
            editable,
        ) {
            c.auto_config = None;
            c.estimate = None;
        }
        field_status(ui, &check_path(&c.config_json, PathKind::JsonFile, true));
        if form_row(
            ui,
            "tokenizer.json",
            true,
            "Hugging Face tokenizer definition.",
            &mut c.tokenizer_json,
            "detected from the source folder",
            Picker::Json,
            editable,
        ) {
            c.auto_tokenizer = None;
        }
        field_status(ui, &check_path(&c.tokenizer_json, PathKind::JsonFile, true));
        form_row(
            ui,
            "Source model ID",
            false,
            "Hugging Face repository ID recorded in provenance; not used to download anything.",
            &mut c.source_model_id,
            "e.g. LiquidAI/LFM2.5-24B-A2B",
            Picker::None,
            editable,
        );
        form_row(
            ui,
            "Source revision",
            false,
            "Commit hash of the source checkpoint, recorded in provenance.",
            &mut c.source_revision,
            "commit hash",
            Picker::None,
            editable,
        );
    });
    ui.add_space(6.0);

    wide_card(ui, |ui| {
        section_title(ui, "Campaign & storage", "");
        if form_row(
            ui,
            "Campaign name",
            true,
            "Shown in history and reports. Suggested from the source folder name.",
            &mut c.name,
            "e.g. LFM2.5-24B-A2B research campaign",
            Picker::None,
            editable,
        ) {
            c.auto_name = None;
        }
        if c.name.trim().is_empty() {
            field_status(ui, &FieldCheck::Error("required".into()));
        }
        if form_row(
            ui,
            "Campaign output folder",
            true,
            "Each campaign gets its own subfolder with profiles, reports, logs and recovery data.",
            &mut c.output_root,
            "D:\\QML-CHIMERA\\research-campaigns",
            Picker::Folder,
            editable,
        ) {
            c.estimate = None;
        }
        field_status(ui, &check_path(&c.output_root, PathKind::OutputDir, true));
        form_row(
            ui,
            "Scratch folder",
            false,
            "Temporary construction storage. Defaults to the output volume; use a fast drive with \
             enough free space.",
            &mut c.scratch_dir,
            "same volume as the output folder",
            Picker::Folder,
            editable,
        );
        field_status(
            ui,
            &check_path(&c.scratch_dir, PathKind::ExistingDir, false),
        );
        form_row(
            ui,
            "qml engine",
            true,
            "The qml command-line engine that runs each stage. Detected automatically next to \
             qml-desktop (Portable ZIP / Linux archive), or select a trusted matching CLI.",
            &mut c.qml_exe,
            if cfg!(windows) { "qml.exe" } else { "qml" },
            Picker::Exe,
            editable,
        );
        field_status(ui, &check_path(&c.qml_exe, PathKind::Executable, true));
    });
    ui.add_space(6.0);

    wide_card(ui, |ui| {
        section_title(
            ui,
            "Compression profiles",
            "Each selected profile is compressed, verified and evaluated in turn; every extra \
             profile adds runtime and disk use. Defaults are a conservative starting set.",
        );
        ui.add_enabled_ui(editable, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .button("Recommended defaults")
                    .on_hover_text("INT3 baseline plus QMR-275 and QMR-200-v2")
                    .clicked()
                {
                    c.selected = default_profile_keys().into_iter().collect();
                    c.estimate = None;
                }
                if ui.button("Clear").clicked() {
                    c.selected.clear();
                    c.estimate = None;
                }
                ui.label(
                    RichText::new(format!("{} selected", c.selected.len()))
                        .color(if c.selected.is_empty() { CRIMSON } else { CYAN }),
                );
            });
            for (family, title) in [
                (ProfileFamily::ConventionalBaseline, "Conventional baseline"),
                (ProfileFamily::Resonance, "Project Resonance (MAP-B)"),
                (ProfileFamily::TitanResonance, "Project Titan (sub-2-bit)"),
            ] {
                ui.label(RichText::new(title).color(AMETHYST).strong())
                    .on_hover_text(family_tip(family));
                ui.horizontal_wrapped(|ui| {
                    for p in research_profiles()
                        .into_iter()
                        .filter(|p| p.family == family)
                    {
                        let mut on = c.selected.contains(&p.key);
                        if ui
                            .checkbox(&mut on, format!("{}  ·  {:.2} bpp", p.label, p.target_bpp))
                            .on_hover_text(format!(
                                "Engine key `{}`; allocator target {:.2} bits per parameter.",
                                p.key, p.target_bpp
                            ))
                            .changed()
                        {
                            if on {
                                c.selected.insert(p.key.clone());
                            } else {
                                c.selected.remove(&p.key);
                            }
                            c.estimate = None;
                        }
                    }
                });
            }
        });
    });
    ui.add_space(6.0);

    wide_card(ui, |ui| {
        section_title(ui, "Evaluation, execution & resources", "");
        ui.add_enabled_ui(editable, |ui| {
            ui.horizontal_wrapped(|ui| {
                form_label(
                    ui,
                    "Evaluation",
                    false,
                    "Reference and calibration options.",
                );
                ui.checkbox(&mut c.streaming_reference, "Streaming reference")
                    .on_hover_text(TIP_STREAMING);
                ui.checkbox(&mut c.calibrate, "GPTQ calibration")
                    .on_hover_text(TIP_CALIBRATE);
            });
            if c.calibrate{ui.horizontal_wrapped(|ui|{ui.label("Calibration corpus");for v in ["general","coding","scientific","latex","custom"]{ui.selectable_value(&mut c.corpus,v.into(),v);}if c.corpus=="custom"{ui.label("Local UTF-8 lines");ui.text_edit_singleline(&mut c.corpus_file);}});}
            ui.horizontal_wrapped(|ui| {
                form_label(ui, "Backend", true, TIP_BACKEND);
                for b in BACKENDS {
                    ui.selectable_value(&mut c.backend, (*b).to_owned(), *b)
                        .on_hover_text(TIP_BACKEND);
                }
                ui.add_space(16.0);
                ui.label(RichText::new("KV cache").color(TEXT_PRIMARY))
                    .on_hover_text(TIP_KV);
                for k in KV_CACHES {
                    ui.selectable_value(&mut c.kv_cache, (*k).to_owned(), *k)
                        .on_hover_text(TIP_KV);
                }
            });
            ui.horizontal_wrapped(|ui| {
                form_label(
                    ui,
                    "Benchmarks",
                    false,
                    "Deterministic capability suites run on each successful profile.",
                );
                ui.checkbox(&mut c.run_benchmarks, "Run suite");
                for s in SUITES {
                    let mut selected = c.benchmark_suites.iter().any(|v|v==s);
                    if ui.checkbox(&mut selected,*s).changed() {c.benchmark_suites.retain(|v|v!=s); if selected {c.benchmark_suites.push((*s).to_string());}}
                }
                ui.add_space(12.0);
                ui.label(RichText::new("max tokens").color(TEXT_PRIMARY))
                    .on_hover_text("Generation limit per benchmark prompt.");
                ui.add(egui::DragValue::new(&mut c.max_generation_tokens).range(1..=2048));
                ui.label(RichText::new("context limit").color(TEXT_PRIMARY))
                    .on_hover_text("Override the model context length: 256 to 131072 tokens; empty uses the model default.");
                ui.add(
                    egui::TextEdit::singleline(&mut c.context_limit)
                        .hint_text("model default")
                        .desired_width(110.0),
                );
            });
            ui.horizontal_wrapped(|ui| {
                form_label(
                    ui,
                    "Resources",
                    true,
                    "Host safety limits honoured by the engine.",
                );
                ui.label(RichText::new("threads").color(TEXT_PRIMARY))
                    .on_hover_text(TIP_THREADS);
                ui.add(egui::DragValue::new(&mut c.max_threads).range(1..=256))
                    .on_hover_text(TIP_THREADS);
                ui.label(RichText::new("min free RAM (GiB)").color(TEXT_PRIMARY))
                    .on_hover_text(TIP_MIN_RAM);
                ui.add(
                    egui::DragValue::new(&mut c.min_free_ram_gib)
                        .range(0.0..=256.0)
                        .speed(0.25),
                )
                .on_hover_text(TIP_MIN_RAM);
                ui.label(RichText::new("max temp (GiB)").color(TEXT_PRIMARY))
                    .on_hover_text(TIP_MAX_TEMP);
                ui.add(
                    egui::TextEdit::singleline(&mut c.max_temp_gib)
                        .hint_text("engine default")
                        .desired_width(110.0),
                );
                ui.checkbox(&mut c.use_checkpoints, "Forge checkpoints")
                    .on_hover_text(TIP_CHECKPOINTS);
            });
            ui.horizontal_wrapped(|ui| {
                form_label(
                    ui,
                    "Integrity",
                    false,
                    "Provenance and archive verification.",
                );
                ui.checkbox(&mut c.hash_source, "SHA-256 source files")
                    .on_hover_text(TIP_HASH_SOURCE);
                ui.checkbox(&mut c.hash_artifacts, "Re-verify artifact SHA-256")
                    .on_hover_text(TIP_HASH_ARTIFACTS);
            });
        });
    });
    ui.add_space(8.0);

    let problems = c.blocking_problems();
    ui.horizontal(|ui| {
        if ui
            .add_enabled(editable, egui::Button::new("Estimate resources"))
            .on_hover_text("Arithmetic from file headers; nothing is compressed.")
            .clicked()
        {
            c.run_estimate();
        }
        let begin = egui::Button::new(
            RichText::new("BEGIN RESEARCH CAMPAIGN")
                .color(Color32::WHITE)
                .strong(),
        )
        .fill(ULTRAVIOLET)
        .min_size(egui::vec2(240.0, 30.0));
        let resp = ui.add_enabled(editable && problems.is_empty(), begin);
        if !problems.is_empty() {
            resp.on_disabled_hover_text(problems.join("\n"));
        } else if resp.clicked() {
            c.run_estimate();
            c.confirm_start = matches!(c.estimate, Some(Ok(_)));
            if let Some(Err(e)) = &c.estimate {
                c.message = Some((e.clone(), CRIMSON));
            }
        }
    });
    if editable && !problems.is_empty() {
        ui.label(RichText::new(format!("Before starting: {}", problems.join(" · "))).color(AMBER));
    }

    if let Some(est) = &c.estimate {
        wide_card(ui, |ui| match est {
            Ok(e) => {
                ui.label(
                    RichText::new(
                        "Planning estimate — arithmetic from file headers, not a measurement",
                    )
                    .color(CYAN),
                );
                let needed = e
                    .estimated_artifact_bytes
                    .saturating_add(e.estimated_peak_scratch_bytes);
                ui.horizontal_wrapped(|ui| {
                    metric_tile(
                        ui,
                        "Source",
                        &gib(e.source_bytes),
                        &format!("{} parameters", group_digits(e.parameters)),
                        CYAN,
                    );
                    metric_tile(
                        ui,
                        "Artifacts (est.)",
                        &gib(e.estimated_artifact_bytes),
                        "sum of selected profiles",
                        ULTRAVIOLET,
                    );
                    metric_tile(
                        ui,
                        "Peak scratch (est.)",
                        &gib(e.estimated_peak_scratch_bytes),
                        "largest single profile",
                        AMETHYST,
                    );
                    metric_tile(
                        ui,
                        "Storage needed (est.)",
                        &gib(needed),
                        "artifacts + peak scratch",
                        AMBER,
                    );
                    let (free, sub, col) = match e.output_volume_free_bytes {
                        Some(f) if f < needed => (gib(f), "free now — insufficient", CRIMSON),
                        Some(f) => (gib(f), "free now on output volume", EMERALD),
                        None => ("unknown".into(), "volume not detected", TEXT_MUTED),
                    };
                    metric_tile(ui, "Output volume", &free, sub, col);
                    metric_tile(ui, "Host RAM", &gib(e.host_total_ram_bytes), "total", AMBER);
                });
                for w in &e.warnings {
                    ui.label(RichText::new(format!("Warning: {w}")).color(AMBER));
                }
            }
            Err(e) => {
                ui.label(RichText::new(format!("Cannot estimate: {e}")).color(CRIMSON));
            }
        });
    }

    if c.confirm_start {
        accent_card().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.label(
                RichText::new("Confirm research campaign")
                    .color(TEXT_PRIMARY)
                    .strong()
                    .size(14.5),
            );
            let labels: Vec<String> = research_profiles()
                .into_iter()
                .filter(|p| c.selected.contains(&p.key))
                .map(|p| p.label)
                .collect();
            let opt = |b: bool| if b { "yes" } else { "no" };
            let rows = [
                ("Name", c.name.trim().to_owned()),
                ("Source", c.source.trim().to_owned()),
                ("Output folder", c.output_root.trim().to_owned()),
                (
                    "Profiles",
                    format!("{} — {}", labels.len(), labels.join(", ")),
                ),
                (
                    "Backend / KV cache",
                    format!("{} / {}", c.backend, c.kv_cache),
                ),
                (
                    "Evaluation",
                    format!(
                        "streaming reference: {} · GPTQ calibration: {}",
                        opt(c.streaming_reference),
                        opt(c.calibrate)
                    ),
                ),
                (
                    "Benchmarks",
                    if c.run_benchmarks {
                        format!(
                            "{} (max {} tokens)",
                            c.benchmark_suites.join(", "),
                            c.max_generation_tokens
                        )
                    } else {
                        "not run".into()
                    },
                ),
                (
                    "Resources",
                    format!(
                        "{} threads · min free RAM {:.1} GiB · max temp {} · checkpoints {}",
                        c.max_threads,
                        c.min_free_ram_gib,
                        if c.max_temp_gib.trim().is_empty() {
                            "engine default".into()
                        } else {
                            format!("{} GiB", c.max_temp_gib.trim())
                        },
                        opt(c.use_checkpoints)
                    ),
                ),
            ];
            egui::Grid::new("campaign_confirm")
                .num_columns(2)
                .spacing([14.0, 4.0])
                .show(ui, |ui| {
                    for (k, v) in rows {
                        ui.label(RichText::new(k).color(TEXT_MUTED));
                        ui.label(RichText::new(v).color(TEXT_PRIMARY));
                        ui.end_row();
                    }
                });
            ui.label(
                RichText::new(
                    "Long campaigns can run for many hours. You can cancel at any time and \
                     resume later; verified work is reused.",
                )
                .color(TEXT_MUTED),
            );
            ui.horizontal(|ui| {
                if ui
                    .button(RichText::new("Confirm and start").color(EMERALD).strong())
                    .clicked()
                {
                    c.confirm_start = false;
                    c.begin();
                }
                if ui.button("Back").clicked() {
                    c.confirm_start = false;
                }
            });
        });
    }
}

fn group_digits(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, ch) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn show_progress(app: &mut QmlDesktopApp, ui: &mut egui::Ui, _ctx: &egui::Context) {
    let running = app.campaigns.is_running();
    let (state, log) = match (&app.campaigns.runner, &app.campaigns.viewing) {
        (Some(r), _) => (Some(r.snapshot()), r.log_tail()),
        (None, Some(v)) => (Some(v.clone()), Vec::new()),
        _ => (None, Vec::new()),
    };
    let Some(state) = state else {
        return;
    };
    glass_card().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new(format!("{} — {}", state.config.name, state.campaign_id))
                    .color(TEXT_PRIMARY)
                    .strong(),
            );
            pill_badge(
                ui,
                if running { "RUNNING" } else { "STOPPED" },
                if running { CYAN } else { TEXT_MUTED },
            );
            if running {
                if ui.button(RichText::new("Cancel").color(CRIMSON)).clicked()
                    && let Some(r) = &app.campaigns.runner
                {
                    r.cancel();
                }
                ui.label(
                    RichText::new("Pause is not available: use Cancel, then Resume later.")
                        .color(TEXT_MUTED)
                        .small(),
                );
            } else {
                let resumable = !state.is_finished()
                    || state
                        .profiles
                        .iter()
                        .any(|p| p.status != ProfileStatus::Evaluated);
                if resumable && ui.button("Resume").clicked() {
                    let dir = state.directory.clone();
                    app.campaigns.resume(&dir);
                }
                if ui.button("Close").clicked() {
                    app.campaigns.viewing = None;
                }
            }
            if ui.button("Open folder").clicked() {
                open_folder(&state.directory);
            }
        });
        ui.add(
            egui::ProgressBar::new(state.overall_progress() as f32)
                .show_percentage()
                .fill(ULTRAVIOLET),
        );

        egui::Grid::new("campaign_stages")
            .num_columns(4)
            .striped(true)
            .spacing([12.0, 3.0])
            .show(ui, |ui| {
                for rec in &state.stages {
                    ui.label(RichText::new(format!("{:>2}", rec.stage.number())).color(TEXT_MUTED));
                    ui.label(rec.stage.title());
                    ui.label(RichText::new(rec.status.label()).color(stage_color(&rec.status)));
                    let detail = match &rec.status {
                        StageStatus::Completed { detail } => detail.clone(),
                        StageStatus::Skipped { reason } | StageStatus::Blocked { reason } => {
                            reason.clone()
                        }
                        StageStatus::Failed { error } => error.clone(),
                        StageStatus::Running => rec
                            .progress
                            .map(|p| format!("{:.0}%", p * 100.0))
                            .unwrap_or_default(),
                        _ => String::new(),
                    };
                    ui.label(RichText::new(detail).color(TEXT_MUTED).small());
                    ui.end_row();
                }
            });

        if running {
            let l = &state.live;
            ui.separator();
            ui.label(RichText::new("Live engine telemetry").color(CYAN));
            ui.horizontal_wrapped(|ui| {
                metric_tile(
                    ui,
                    "Profile",
                    l.current_profile.as_deref().unwrap_or("—"),
                    l.current_operation.as_deref().unwrap_or(""),
                    ULTRAVIOLET,
                );
                metric_tile(
                    ui,
                    "Forge",
                    &l.forge_percent.map_or("—".into(), |p| format!("{p:.1}%")),
                    &match (l.completed_tensors, l.total_tensors) {
                        (Some(a), Some(b)) => format!("{a}/{b} tensors"),
                        _ => String::new(),
                    },
                    CYAN,
                );
                metric_tile(
                    ui,
                    "Threads",
                    &l.threads.map_or("—".into(), |t| t.to_string()),
                    "engine limit",
                    AMETHYST,
                );
                metric_tile(
                    ui,
                    "Host RAM free",
                    &l.host_free_ram_bytes.map_or("—".into(), gib),
                    &l.host_total_ram_bytes
                        .map_or(String::new(), |t| format!("of {}", gib(t))),
                    if l.pressure_warning { CRIMSON } else { EMERALD },
                );
                metric_tile(
                    ui,
                    "Scratch in use",
                    &l.scratch_bytes.map_or("—".into(), gib),
                    "temporary files",
                    AMBER,
                );
            });
            if let Some(t) = &l.current_tensor {
                ui.label(RichText::new(t).color(TEXT_MUTED).small().monospace());
            }
        }

        show_profiles_table(app, ui, &state);

        if !state.warnings.is_empty() {
            ui.separator();
            for w in &state.warnings {
                ui.label(RichText::new(format!("Warning: {w}")).color(AMBER).small());
            }
        }
        if !log.is_empty() {
            egui::CollapsingHeader::new("Engine log (tail)").show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .max_height(180.0)
                    .stick_to_bottom(true)
                    .show(ui, |ui| {
                        for line in log.iter().rev().take(200).rev() {
                            ui.label(RichText::new(line).monospace().small().color(TEXT_MUTED));
                        }
                    });
            });
        }
    });
}

fn show_profiles_table(app: &mut QmlDesktopApp, ui: &mut egui::Ui, state: &CampaignState) {
    ui.separator();
    let mut action: Option<(usize, bool)> = None;
    egui::ScrollArea::horizontal()
        .id_salt("campaign_profiles")
        .show(ui, |ui| {
            egui::Grid::new("campaign_profiles_grid")
                .num_columns(9)
                .striped(true)
                .spacing([10.0, 3.0])
                .show(ui, |ui| {
                    for h in [
                        "Profile",
                        "Status",
                        "Size",
                        "bpp",
                        "PPL ratio",
                        "KL",
                        "Top-1",
                        "Bench pass",
                        "",
                    ] {
                        ui.label(RichText::new(h).color(AMETHYST).small());
                    }
                    ui.end_row();
                    for (i, p) in state.profiles.iter().enumerate() {
                        ui.label(&p.label);
                        let color = match p.status {
                            ProfileStatus::Evaluated => EMERALD,
                            ProfileStatus::Failed => CRIMSON,
                            ProfileStatus::Compressing => CYAN,
                            _ => TEXT_MUTED,
                        };
                        ui.label(RichText::new(format!("{:?}", p.status)).color(color));
                        ui.label(p.artifact_bytes.map_or("not measured".into(), gib));
                        ui.label(fmt_opt(p.effective_bpp, 3));
                        ui.label(fmt_opt(row_f64(p, "perplexity_ratio"), 4));
                        ui.label(fmt_opt(row_f64(p, "mean_logit_kl"), 4));
                        ui.label(fmt_opt(row_f64(p, "top1_agreement"), 3));
                        if !p.suite_results.is_empty() {
                            ui.vertical(|ui| {
                                for (suite, res) in &p.suite_results {
                                    ui.label(format!(
                                        "{suite}: {}",
                                        res["summary"]["pass_rate"].as_f64().map_or_else(
                                            || "failed/unmeasured".into(),
                                            |v| format!("{:.1}% checks", 100. * v)
                                        )
                                    ));
                                }
                            });
                        } else {
                            ui.label(fmt_opt(
                                p.benchmark_summary
                                    .as_ref()
                                    .and_then(|b| b.get("pass_rate")?.as_f64()),
                                3,
                            ));
                        }
                        ui.horizontal(|ui| {
                            let has = p.artifact.is_some()
                                && matches!(
                                    p.status,
                                    ProfileStatus::Evaluated | ProfileStatus::Published
                                );
                            if ui
                                .add_enabled(has, egui::Button::new("Register in Q-Hub").small())
                                .clicked()
                            {
                                action = Some((i, false));
                            }
                            if ui
                                .add_enabled(has, egui::Button::new("Open in Q-Synapse").small())
                                .clicked()
                            {
                                action = Some((i, true));
                            }
                        });
                        ui.end_row();
                        if let Some(e) = &p.error {
                            ui.label("");
                            ui.label(RichText::new(e).color(CRIMSON).small());
                            ui.end_row();
                        }
                    }
                });
        });
    if let Some((i, open)) = action {
        let p = state.profiles[i].clone();
        match register_artifact(app, state, &p) {
            Ok(entry) => {
                if open {
                    app.qsynapse.select_qhub_model(&entry);
                    app.active_tab = crate::NavTab::QSynapse;
                }
                app.campaigns.message =
                    Some((format!("{} registered in Q-Hub.", p.label), EMERALD));
            }
            Err(e) => {
                app.campaigns.message = Some((format!("Q-Hub registration failed: {e}"), CRIMSON))
            }
        }
    }
}

fn show_history(app: &mut QmlDesktopApp, ui: &mut egui::Ui) {
    let c = &mut app.campaigns;
    glass_card().show(ui, |ui| {
        ui.horizontal(|ui| {
            ui.label(
                RichText::new("Campaign history")
                    .color(TEXT_PRIMARY)
                    .strong(),
            );
            if ui.small_button("Refresh").clicked() {
                c.refresh_history();
            }
            if ui.small_button("Add folder...").clicked()
                && let Some(p) = rfd::FileDialog::new().pick_folder()
            {
                if !c.known_roots.contains(&p) {
                    c.known_roots.push(p);
                    save_roots(&c.known_roots);
                }
                c.refresh_history();
            }
        });
        if c.history.is_empty() {
            ui.label(
                RichText::new("No campaigns found in the configured folders.").color(TEXT_MUTED),
            );
            return;
        }
        let running = c.is_running();
        let mut reopen: Option<PathBuf> = None;
        let mut resume: Option<PathBuf> = None;
        let mut rerun: Option<PathBuf> = None;
        let mut export: Option<PathBuf> = None;
        egui::Grid::new("campaign_history")
            .num_columns(6)
            .striped(true)
            .spacing([10.0, 3.0])
            .show(ui, |ui| {
                for h in &c.history {
                    let mut cmp = c.compare.contains(&h.directory);
                    if ui
                        .checkbox(&mut cmp, "")
                        .on_hover_text("Select for comparison")
                        .changed()
                    {
                        if cmp {
                            c.compare.insert(h.directory.clone());
                        } else {
                            c.compare.remove(&h.directory);
                        }
                    }
                    ui.label(&h.name);
                    let color = match h.outcome.as_str() {
                        "completed" => EMERALD,
                        "failed" => CRIMSON,
                        "in-progress" => CYAN,
                        _ => AMBER,
                    };
                    ui.label(RichText::new(&h.outcome).color(color));
                    ui.label(format!(
                        "{}/{} evaluated{}",
                        h.profiles_evaluated,
                        h.profiles_total,
                        if h.profiles_failed > 0 {
                            format!(", {} failed", h.profiles_failed)
                        } else {
                            String::new()
                        }
                    ));
                    ui.label(
                        RichText::new(format!("v{}", h.qml_version))
                            .color(TEXT_MUTED)
                            .small(),
                    );
                    ui.horizontal(|ui| {
                        if ui.small_button("Reopen").clicked() {
                            reopen = Some(h.directory.clone());
                        }
                        if ui
                            .add_enabled(
                                !running && h.outcome != "completed" && h.outcome != "in-progress",
                                egui::Button::new("Resume").small(),
                            )
                            .clicked()
                        {
                            resume = Some(h.directory.clone());
                        }
                        if ui
                            .add_enabled(!running, egui::Button::new("Rerun with changes").small())
                            .clicked()
                        {
                            rerun = Some(h.directory.clone());
                        }
                        if ui.small_button("Export report").clicked() {
                            export = Some(h.directory.clone());
                        }
                        if ui.small_button("Folder").clicked() {
                            open_folder(&h.directory);
                        }
                    });
                    ui.end_row();
                }
            });
        if let Some(d) = reopen {
            match CampaignState::load(&d) {
                Ok(mut s) => {
                    if !running {
                        s.mark_interrupted();
                    }
                    c.viewing = Some(s);
                }
                Err(e) => c.message = Some((e.to_string(), CRIMSON)),
            }
        }
        if let Some(d) = resume {
            c.resume(&d);
        }
        if let Some(d) = rerun
            && let Ok(s) = CampaignState::load(&d)
        {
            c.load_into_form(&s);
            c.message = Some((
                "Configuration loaded into the form; adjust and begin a new campaign.".into(),
                CYAN,
            ));
        }
        if let Some(d) = export {
            let report = d.join("reports").join("campaign-report.md");
            if !report.is_file() {
                c.message = Some(("This campaign has no generated report yet.".into(), AMBER));
            } else if let Some(dest) = rfd::FileDialog::new()
                .set_file_name("campaign-report.md")
                .save_file()
            {
                c.message = Some(match std::fs::copy(&report, &dest) {
                    Ok(_) => (format!("Report exported to {}", dest.display()), EMERALD),
                    Err(e) => (e.to_string(), CRIMSON),
                });
            }
        }
        if c.compare.len() >= 2 {
            show_comparison(ui, &c.compare);
        }
    });
}

fn show_comparison(ui: &mut egui::Ui, dirs: &BTreeSet<PathBuf>) {
    let states: Vec<CampaignState> = dirs
        .iter()
        .filter_map(|d| CampaignState::load(d).ok())
        .collect();
    ui.separator();
    ui.label(RichText::new("Comparison (measured values only)").color(CYAN));
    egui::ScrollArea::horizontal()
        .id_salt("campaign_compare")
        .show(ui, |ui| {
            egui::Grid::new("campaign_compare_grid")
                .striped(true)
                .spacing([12.0, 3.0])
                .show(ui, |ui| {
                    ui.label(RichText::new("Profile").color(AMETHYST));
                    for s in &states {
                        ui.label(RichText::new(&s.config.name).color(AMETHYST));
                    }
                    ui.end_row();
                    let labels: BTreeSet<String> = states
                        .iter()
                        .flat_map(|s| s.profiles.iter().map(|p| p.label.clone()))
                        .collect();
                    for l in labels {
                        ui.label(&l);
                        for s in &states {
                            let cell = s.profiles.iter().find(|p| p.label == l).map_or_else(
                                || "—".to_owned(),
                                |p| {
                                    format!(
                                        "bpp {} | PPLx {} | KL {}",
                                        fmt_opt(p.effective_bpp, 3),
                                        fmt_opt(row_f64(p, "perplexity_ratio"), 3),
                                        fmt_opt(row_f64(p, "mean_logit_kl"), 4)
                                    )
                                },
                            );
                            ui.label(RichText::new(cell).small());
                        }
                        ui.end_row();
                    }
                });
        });
}
