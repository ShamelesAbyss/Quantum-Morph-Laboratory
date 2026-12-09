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
    run_benchmarks: bool,
    benchmark_suite: String,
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
}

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
            name: "LFM2.5-24B-A2B research campaign".into(),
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
            run_benchmarks: true,
            benchmark_suite: "titan-suite-v1".into(),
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
        };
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
    fn is_running(&self) -> bool {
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
            // Preserve catalog order (descending bpp per family) for the engine.
            profiles: research_profiles()
                .into_iter()
                .filter(|p| self.selected.contains(&p.key))
                .map(|p| p.key)
                .collect(),
            streaming_reference: self.streaming_reference,
            calibrate: self.calibrate,
            run_benchmarks: self.run_benchmarks,
            benchmark_suite: self.benchmark_suite.clone(),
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
        self.run_benchmarks = c.run_benchmarks;
        self.benchmark_suite = c.benchmark_suite.clone();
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

fn path_row(ui: &mut egui::Ui, label: &str, value: &mut String, kind: &str, enabled: bool) {
    ui.label(label);
    ui.add_enabled(
        enabled,
        egui::TextEdit::singleline(value).desired_width(420.0),
    );
    ui.horizontal(|ui| {
        ui.add_enabled_ui(enabled, |ui| match kind {
            "dir" => {
                if ui.button("Folder...").clicked()
                    && let Some(p) = rfd::FileDialog::new().pick_folder()
                {
                    *value = p.display().to_string();
                }
            }
            "source" => {
                if ui.button("File...").clicked()
                    && let Some(p) = rfd::FileDialog::new()
                        .add_filter("Safetensors / Index", &["safetensors", "json"])
                        .pick_file()
                {
                    *value = p.display().to_string();
                }
                if ui.button("Sharded Folder...").clicked()
                    && let Some(p) = rfd::FileDialog::new().pick_folder()
                {
                    *value = p.display().to_string();
                }
            }
            "exe" => {
                if ui.button("File...").clicked()
                    && let Some(p) = rfd::FileDialog::new().pick_file()
                {
                    *value = p.display().to_string();
                }
            }
            _ => {
                if ui.button("File...").clicked()
                    && let Some(p) = rfd::FileDialog::new()
                        .add_filter("JSON", &["json"])
                        .pick_file()
                {
                    *value = p.display().to_string();
                }
            }
        });
    });
    ui.end_row();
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

fn show_config(app: &mut QmlDesktopApp, ui: &mut egui::Ui, running: bool) {
    let c = &mut app.campaigns;
    let editable = !running;
    glass_card().show(ui, |ui| {
        egui::Grid::new("campaign_cfg")
            .num_columns(3)
            .spacing([10.0, 6.0])
            .show(ui, |ui| {
                ui.label("Campaign name:");
                ui.add_enabled(
                    editable,
                    egui::TextEdit::singleline(&mut c.name).desired_width(420.0),
                );
                ui.end_row();
                path_row(ui, "Source checkpoint:", &mut c.source, "source", editable);
                path_row(ui, "config.json:", &mut c.config_json, "json", editable);
                path_row(
                    ui,
                    "tokenizer.json:",
                    &mut c.tokenizer_json,
                    "json",
                    editable,
                );
                ui.label("Source model ID (optional):");
                ui.add_enabled(
                    editable,
                    egui::TextEdit::singleline(&mut c.source_model_id)
                        .hint_text("e.g. LiquidAI/LFM2.5-24B-A2B")
                        .desired_width(420.0),
                );
                ui.end_row();
                ui.label("Source revision (optional):");
                ui.add_enabled(
                    editable,
                    egui::TextEdit::singleline(&mut c.source_revision)
                        .hint_text("commit hash")
                        .desired_width(420.0),
                );
                ui.end_row();
                path_row(
                    ui,
                    "Campaign output folder:",
                    &mut c.output_root,
                    "dir",
                    editable,
                );
                path_row(
                    ui,
                    "Scratch folder (optional):",
                    &mut c.scratch_dir,
                    "dir",
                    editable,
                );
                path_row(ui, "qml engine (qml.exe):", &mut c.qml_exe, "exe", editable);
            });
    });
    ui.add_space(6.0);

    glass_card().show(ui, |ui| {
        ui.label(
            RichText::new("Compression profiles")
                .color(TEXT_PRIMARY)
                .strong(),
        );
        ui.label(
            RichText::new(
                "Listed from the engine's profile definitions. Each selected profile is compressed, \
                 verified and evaluated sequentially; selecting many profiles multiplies runtime \
                 and disk use.",
            )
            .color(TEXT_MUTED)
            .small(),
        );
        ui.add_enabled_ui(editable, |ui| {
            ui.horizontal(|ui| {
                if ui.small_button("Defaults").clicked() {
                    c.selected = default_profile_keys().into_iter().collect();
                }
                if ui.small_button("Clear").clicked() {
                    c.selected.clear();
                }
            });
            for (family, title) in [
                (ProfileFamily::ConventionalBaseline, "Conventional baseline"),
                (ProfileFamily::Resonance, "Project Resonance (MAP-B)"),
                (ProfileFamily::TitanResonance, "Project Titan (sub-2-bit)"),
            ] {
                ui.label(RichText::new(title).color(AMETHYST));
                ui.horizontal_wrapped(|ui| {
                    for p in research_profiles().into_iter().filter(|p| p.family == family) {
                        let mut on = c.selected.contains(&p.key);
                        if ui
                            .checkbox(&mut on, format!("{} ({:.2} bpp target)", p.label, p.target_bpp))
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

    glass_card().show(ui, |ui| {
        ui.add_enabled_ui(editable, |ui| {
            egui::Grid::new("campaign_opts")
                .num_columns(2)
                .spacing([12.0, 6.0])
                .show(ui, |ui| {
                    ui.label("Evaluation:");
                    ui.horizontal(|ui| {
                        ui.checkbox(
                            &mut c.streaming_reference,
                            "Streaming reference (large models)",
                        );
                        ui.checkbox(&mut c.calibrate, "GPTQ calibration");
                    });
                    ui.end_row();
                    ui.label("Backend / KV cache:");
                    ui.horizontal(|ui| {
                        for b in ["gpu-hybrid", "gpu", "cpu"] {
                            ui.selectable_value(&mut c.backend, b.to_owned(), b);
                        }
                        ui.separator();
                        for k in ["int8", "fp64"] {
                            ui.selectable_value(&mut c.kv_cache, k.to_owned(), k);
                        }
                    });
                    ui.end_row();
                    ui.label("Benchmarks:");
                    ui.horizontal(|ui| {
                        ui.checkbox(&mut c.run_benchmarks, "Run");
                        for s in ["titan-suite-v1", "chimera-suite-v1"] {
                            ui.selectable_value(&mut c.benchmark_suite, s.to_owned(), s);
                        }
                        ui.label("max tokens");
                        ui.add(egui::DragValue::new(&mut c.max_generation_tokens).range(1..=2048));
                        ui.label("context limit");
                        ui.add(
                            egui::TextEdit::singleline(&mut c.context_limit)
                                .hint_text("model default")
                                .desired_width(90.0),
                        );
                    });
                    ui.end_row();
                    ui.label("Resources:");
                    ui.horizontal(|ui| {
                        ui.label("threads");
                        ui.add(egui::DragValue::new(&mut c.max_threads).range(1..=256));
                        ui.label("min free RAM GiB");
                        ui.add(
                            egui::DragValue::new(&mut c.min_free_ram_gib)
                                .range(0.0..=256.0)
                                .speed(0.25),
                        );
                        ui.label("max temp GiB");
                        ui.add(
                            egui::TextEdit::singleline(&mut c.max_temp_gib)
                                .hint_text("engine default")
                                .desired_width(90.0),
                        );
                        ui.checkbox(&mut c.use_checkpoints, "Forge checkpoints");
                    });
                    ui.end_row();
                    ui.label("Integrity:");
                    ui.horizontal(|ui| {
                        ui.checkbox(
                            &mut c.hash_source,
                            "SHA-256 source files (reads whole checkpoint)",
                        );
                        ui.checkbox(
                            &mut c.hash_artifacts,
                            "Re-verify artifact SHA-256 for archive",
                        );
                    });
                    ui.end_row();
                });
        });
    });
    ui.add_space(6.0);

    ui.horizontal(|ui| {
        if ui
            .add_enabled(editable, egui::Button::new("Estimate resources"))
            .clicked()
        {
            c.run_estimate();
        }
        let begin = egui::Button::new(
            RichText::new("BEGIN RESEARCH CAMPAIGN")
                .color(Color32::WHITE)
                .strong(),
        )
        .fill(ULTRAVIOLET);
        if ui.add_enabled(editable, begin).clicked() {
            c.run_estimate();
            c.confirm_start = matches!(c.estimate, Some(Ok(_)));
            if let Some(Err(e)) = &c.estimate {
                c.message = Some((e.clone(), CRIMSON));
            }
        }
    });

    if let Some(est) = &c.estimate {
        glass_card().show(ui, |ui| match est {
            Ok(e) => {
                ui.label(
                    RichText::new(
                        "Planning estimate (arithmetic from file headers — not a measurement)",
                    )
                    .color(CYAN),
                );
                ui.horizontal_wrapped(|ui| {
                    metric_tile(
                        ui,
                        "Source",
                        &gib(e.source_bytes),
                        &format!("{} params", e.parameters),
                        CYAN,
                    );
                    metric_tile(
                        ui,
                        "Artifacts (est.)",
                        &gib(e.estimated_artifact_bytes),
                        "sum of profiles",
                        ULTRAVIOLET,
                    );
                    metric_tile(
                        ui,
                        "Peak scratch (est.)",
                        &gib(e.estimated_peak_scratch_bytes),
                        "largest profile",
                        AMETHYST,
                    );
                    metric_tile(
                        ui,
                        "Output volume free",
                        &e.output_volume_free_bytes.map_or("unknown".into(), gib),
                        "measured now",
                        EMERALD,
                    );
                    metric_tile(ui, "Host RAM", &gib(e.host_total_ram_bytes), "total", AMBER);
                });
                for w in &e.warnings {
                    ui.label(RichText::new(format!("Warning: {w}")).color(AMBER));
                }
            }
            Err(e) => {
                ui.label(RichText::new(e).color(CRIMSON));
            }
        });
    }

    if c.confirm_start {
        accent_card().show(ui, |ui| {
            ui.label(
                RichText::new(format!(
                    "Start \"{}\" with {} profile(s)? Long campaigns can run for many hours; \
                     you can cancel at any time and resume later.",
                    c.name.trim(),
                    c.selected.len()
                ))
                .color(TEXT_PRIMARY),
            );
            ui.horizontal(|ui| {
                if ui
                    .button(RichText::new("Confirm and start").color(EMERALD))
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
                        ui.label(fmt_opt(
                            p.benchmark_summary
                                .as_ref()
                                .and_then(|b| b.get("pass_rate")?.as_f64()),
                            3,
                        ));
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
