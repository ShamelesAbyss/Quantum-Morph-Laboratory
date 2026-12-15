//! Campaign controller: runs the twelve stages on a worker thread, persisting state after every
//! transition so a campaign survives application restarts.
//!
//! Stages 1–2 and 10–12 run in-process. Stages 3–7 and 9 run inside one `qml resonance-ladder
//! --events` child process (the engine that already owns reference evaluation, calibration,
//! compression, verified publication and evaluation); stage 8 runs `qml benchmark` per profile.
//! Child processes cannot be suspended portably, so the controller offers Cancel + Resume, not
//! Pause: Resume reuses verified reference/calibration caches, forge checkpoints and every
//! profile that already completed.

use crate::events::{EventStatus, LadderEvent};
use crate::layout::CampaignLayout;
use crate::state::{
    CampaignConfig, CampaignStage, CampaignState, LiveTelemetry, ProfileStatus, StageStatus,
    unix_now,
};
use std::collections::VecDeque;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

const LOG_TAIL_LINES: usize = 400;

pub use crate::engine::locate_qml_executable;

struct Shared {
    state: Mutex<CampaignState>,
    cancel: AtomicBool,
    log: Mutex<VecDeque<String>>,
}

impl Shared {
    fn with<R>(&self, f: impl FnOnce(&mut CampaignState) -> R) -> R {
        let mut g = match self.state.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        f(&mut g)
    }
    fn persist(&self) {
        let snapshot = self.with(|s| s.clone());
        if let Err(e) = snapshot.save() {
            self.log(format!("[campaign] could not persist campaign.json: {e}"));
        }
    }
    fn log(&self, line: String) {
        let mut g = match self.log.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        if g.len() >= LOG_TAIL_LINES {
            g.pop_front();
        }
        g.push_back(line);
    }
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }
}

/// Handle to a running (or finished) campaign.
pub struct CampaignRunner {
    shared: Arc<Shared>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl CampaignRunner {
    /// Create the campaign directory under `config.output_root` and start it.
    pub fn start(config: CampaignConfig, qml_exe: PathBuf) -> Result<Self, String> {
        config.validate()?;
        let qml_exe = crate::engine::verify_engine(&qml_exe)?;
        let id = crate::layout::campaign_id(&config.name, unix_now());
        let dir = config.output_root.join(&id);
        if dir.exists() {
            return Err(format!(
                "campaign directory already exists: {}",
                dir.display()
            ));
        }
        CampaignLayout::new(&dir)
            .create()
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let state = CampaignState::new(config, id, dir);
        state.save().map_err(|e| e.to_string())?;
        Ok(Self::spawn(state, qml_exe))
    }

    /// Resume a stored campaign, reusing everything that already completed.
    pub fn resume(dir: &Path, qml_exe: PathBuf) -> Result<Self, String> {
        let mut state = CampaignState::load(dir).map_err(|e| e.to_string())?;
        let qml_exe = crate::engine::verify_engine(&qml_exe)?;
        state.config.validate()?;
        state.directory = dir.to_path_buf();
        state.prepare_resume();
        state.save().map_err(|e| e.to_string())?;
        Ok(Self::spawn(state, qml_exe))
    }

    fn spawn(state: CampaignState, qml_exe: PathBuf) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(state),
            cancel: AtomicBool::new(false),
            log: Mutex::new(VecDeque::new()),
        });
        let worker = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("qml-campaign".into())
            .spawn(move || run_campaign(&worker, &qml_exe))
            .ok();
        if handle.is_none() {
            shared.with(|s| {
                s.warnings
                    .push("could not start the campaign worker thread".into());
                s.active = false;
            });
            shared.persist();
        }
        Self { shared, handle }
    }

    pub fn snapshot(&self) -> CampaignState {
        self.shared.with(|s| s.clone())
    }

    pub fn log_tail(&self) -> Vec<String> {
        match self.shared.log.lock() {
            Ok(g) => g.iter().cloned().collect(),
            Err(p) => p.into_inner().iter().cloned().collect(),
        }
    }

    /// Request cancellation; the running child process is terminated and state is persisted.
    pub fn cancel(&self) {
        self.shared.cancel.store(true, Ordering::SeqCst);
    }

    pub fn is_running(&self) -> bool {
        self.handle.as_ref().is_some_and(|h| !h.is_finished())
    }

    /// Block until the worker exits (used by tests and the CLI).
    pub fn wait(mut self) -> CampaignState {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.snapshot()
    }
}

fn run_campaign(shared: &Shared, qml_exe: &Path) {
    let prior = shared.with(|s| s.clone());
    if prior.runs > 0
        && let Err(error) = verify_resume_inputs(&prior, || shared.cancelled())
    {
        shared.log(format!("[resume refused] {error}"));
        shared.with(|s| {
            s.set_stage(
                CampaignStage::SourceInspection,
                StageStatus::Failed { error },
            );
            s.active = false;
        });
        shared.persist();
        return;
    }
    shared.with(|s| {
        s.active = true;
        s.runs = s.runs.saturating_add(1);
    });
    shared.persist();
    let layout = shared.with(|s| CampaignLayout::new(&s.directory));
    if let Err(e) = layout.create() {
        shared.log(format!("[campaign] cannot create layout: {e}"));
    }
    write_environment(shared, &layout);

    let mut ladder_done = false;
    for stage in CampaignStage::ALL {
        if shared.with(|s| s.stage(stage).status.is_satisfied()) {
            continue;
        }
        if shared.cancelled() {
            shared.with(|s| s.set_stage(stage, StageStatus::Cancelled));
            continue;
        }
        if let Some(dep) = shared.with(|s| s.unmet_dependency(stage)) {
            shared.with(|s| {
                s.set_stage(
                    stage,
                    StageStatus::Blocked {
                        reason: format!("requires stage {} ({})", dep.number(), dep.title()),
                    },
                )
            });
            shared.persist();
            continue;
        }
        match stage {
            CampaignStage::SourceInspection => stage_source(shared, &layout),
            CampaignStage::ArchitectureAdmission => stage_admission(shared),
            CampaignStage::ReferenceEvaluation
            | CampaignStage::Calibration
            | CampaignStage::Compression
            | CampaignStage::IntegrityVerification
            | CampaignStage::NumericalEvaluation
            | CampaignStage::RuntimePerformance => {
                if !ladder_done {
                    ladder_done = true;
                    run_ladder(shared, &layout, qml_exe);
                }
                if stage == CampaignStage::RuntimePerformance {
                    finish_runtime_stage(shared);
                }
            }
            CampaignStage::ModelBenchmarks => run_benchmarks(shared, &layout, qml_exe),
            CampaignStage::ReportGeneration => {
                shared.with(|s| s.set_stage(stage, StageStatus::Running));
                let snapshot = shared.with(|s| s.clone());
                let status = match crate::report::write_reports(&snapshot) {
                    Ok(d) => StageStatus::Completed { detail: d },
                    Err(e) => StageStatus::Failed { error: e },
                };
                shared.with(|s| s.set_stage(stage, status));
            }
            CampaignStage::RecoveryBundle => {
                shared.with(|s| s.set_stage(stage, StageStatus::Running));
                let snapshot = shared.with(|s| s.clone());
                let status = match crate::archive::write_recovery_bundle(&snapshot) {
                    Ok(d) => StageStatus::Completed { detail: d },
                    Err(e) => StageStatus::Failed { error: e },
                };
                shared.with(|s| s.set_stage(stage, status));
            }
            CampaignStage::ResearchArchival => {
                shared.with(|s| s.set_stage(stage, StageStatus::Running));
                shared.persist();
                let snapshot = shared.with(|s| s.clone());
                let cancel = || shared.cancelled();
                let status = match crate::archive::write_archive(&snapshot, &cancel) {
                    Ok(d) => StageStatus::Completed { detail: d },
                    Err(e) => StageStatus::Failed { error: e },
                };
                shared.with(|s| s.set_stage(stage, status));
            }
        }
        // A stage left Running (e.g. interrupted child) is a failure, never a silent success.
        shared.with(|s| {
            if matches!(s.stage(stage).status, StageStatus::Running) {
                let status = if shared.cancelled() {
                    StageStatus::Cancelled
                } else {
                    StageStatus::Failed {
                        error: "stage ended without reporting a result".into(),
                    }
                };
                s.set_stage(stage, status);
            }
        });
        shared.persist();
    }
    shared.with(|s| {
        s.active = false;
        s.live = LiveTelemetry::default();
    });
    shared.persist();
}

fn write_environment(shared: &Shared, layout: &CampaignLayout) {
    let report = qml_hardware::probe_hardware();
    let value = serde_json::json!({
        "format": "qml-campaign-environment-v1",
        "qml_version": crate::QML_VERSION,
        "recorded_unix": unix_now(),
        "hardware": report,
        "note": "Probed by the running process. GPU adapters are listed as discovered; \
                 no GPU measurement is implied by their presence.",
    });
    match serde_json::to_vec_pretty(&value) {
        Ok(b) => {
            if let Err(e) = crate::layout::write_atomic(&layout.environment(), &b) {
                shared.log(format!("[campaign] environment.json: {e}"));
            }
        }
        Err(e) => shared.log(format!("[campaign] environment.json: {e}")),
    }
}

fn verify_resume_inputs(s: &CampaignState, cancel: impl Fn() -> bool) -> Result<(), String> {
    let path = CampaignLayout::new(&s.directory).source_manifest();
    if path.exists()
        || s.stage(CampaignStage::SourceInspection)
            .status
            .is_satisfied()
        || s.profiles.iter().any(|p| p.artifact.is_some())
    {
        #[derive(serde::Deserialize)]
        struct Envelope {
            manifest: crate::source::SourceManifest,
        }
        if std::fs::metadata(&path).map_err(|e| e.to_string())?.len() > 16 * 1024 * 1024 {
            return Err("Source manifest exceeds size limit.".into());
        }
        let prior: Envelope =
            serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
                .map_err(|e| e.to_string())?;
        if prior.manifest.files.iter().any(|f| f.sha256.is_none()) {
            return Err("Source hashes were not recorded. Preserve the interrupted run and start a new campaign with SHA-256 enabled.".into());
        }
        let actual = crate::source::inspect_source(&s.config, &cancel, |_, _| {})?;
        if actual != prior.manifest {
            return Err("Source, tokenizer, corpus or config changed; original evidence preserved. Start a new campaign.".into());
        }
        for p in &s.profiles {
            if let Some(rel) = &p.artifact {
                if cancel() {
                    return Err("cancelled".into());
                }
                let actual = crate::layout::sha256_file(&s.directory.join(rel))
                    .map_err(|e| e.to_string())?;
                if p.artifact_sha256.as_deref() != Some(&actual) {
                    return Err(format!(
                        "{} artifact SHA-256 mismatch; resume refused.",
                        p.label
                    ));
                }
            }
        }
    }
    Ok(())
}
fn stage_source(shared: &Shared, layout: &CampaignLayout) {
    let stage = CampaignStage::SourceInspection;
    shared.with(|s| s.set_stage(stage, StageStatus::Running));
    shared.persist();
    let config = shared.with(|s| s.config.clone());
    let cancel = || shared.cancelled();
    let result = crate::source::inspect_source(&config, &cancel, |p, what| {
        shared.with(|s| {
            s.stage_mut(stage).progress = Some(p);
            s.live.current_operation = Some(what.to_owned());
        });
    });
    let status = match result {
        Ok(m) => {
            let estimate =
                crate::source::estimate_resources(&config, m.total_bytes, m.total_parameters);
            let value = serde_json::json!({ "manifest": m, "planning_estimate": estimate });
            let written = serde_json::to_vec_pretty(&value)
                .map_err(|e| e.to_string())
                .and_then(|b| {
                    crate::layout::write_atomic(&layout.source_manifest(), &b)
                        .map_err(|e| e.to_string())
                });
            shared.with(|s| {
                for w in &estimate.warnings {
                    if !s.warnings.contains(w) {
                        s.warnings.push(w.clone());
                    }
                }
            });
            match written {
                Ok(()) => StageStatus::Completed {
                    detail: format!(
                        "{} file(s), {:.2} GiB, {} parameters{}",
                        m.files.len(),
                        m.total_bytes as f64 / 1_073_741_824.0,
                        m.total_parameters,
                        if config.hash_source {
                            ", SHA-256 recorded"
                        } else {
                            ", SHA-256 not requested"
                        }
                    ),
                },
                Err(e) => StageStatus::Failed { error: e },
            }
        }
        Err(e) if shared.cancelled() => {
            shared.log(format!("[campaign] source inspection stopped: {e}"));
            StageStatus::Cancelled
        }
        Err(e) => StageStatus::Failed { error: e },
    };
    shared.with(|s| s.set_stage(stage, status));
}

fn stage_admission(shared: &Shared) {
    let stage = CampaignStage::ArchitectureAdmission;
    shared.with(|s| s.set_stage(stage, StageStatus::Running));
    let cfg = shared.with(|s| s.config.config_json.clone());
    let r = crate::source::admit_architecture(&cfg);
    let status = if r.admitted {
        StageStatus::Completed {
            detail: format!(
                "{} — {} layers, hidden {}, vocab {}{}",
                r.model_type.as_deref().unwrap_or("unknown model_type"),
                r.num_layers.unwrap_or(0),
                r.hidden_size.unwrap_or(0),
                r.vocab_size.unwrap_or(0),
                if r.hybrid { ", hybrid" } else { "" }
            ),
        }
    } else {
        StageStatus::Failed {
            error: format!("unsupported architecture: {}", r.detail),
        }
    };
    shared.with(|s| s.set_stage(stage, status));
}

/// Profiles that still need the ladder (not yet evaluated).
fn pending_ladder_profiles(state: &CampaignState) -> Vec<String> {
    state
        .profiles
        .iter()
        .filter(|p| p.status != ProfileStatus::Evaluated)
        .map(|p| p.key.clone())
        .collect()
}

fn ladder_args(state: &CampaignState, layout: &CampaignLayout, keys: &[String]) -> Vec<String> {
    let c = &state.config;
    // The engine treats a directory as a sharded checkpoint; an index file means its directory.
    let model = if c
        .source
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".index.json"))
    {
        c.source.parent().unwrap_or(Path::new(".")).to_path_buf()
    } else {
        c.source.clone()
    };
    let mut a: Vec<String> = vec![
        "resonance-ladder".into(),
        "--model".into(),
        model.display().to_string(),
        "--config".into(),
        c.config_json.display().to_string(),
        "--tokenizer".into(),
        c.tokenizer_json.display().to_string(),
        "--out-dir".into(),
        layout.profiles().display().to_string(),
        "--profiles".into(),
        keys.join(","),
        "--backend".into(),
        c.backend.clone(),
        "--kv-cache".into(),
        c.kv_cache.clone(),
        "--events".into(),
        "--json".into(),
    ];
    if c.calibrate {
        a.push("--calibrate".into());
        if let Some(name) = &c.calibration_corpus {
            a.extend(["--calibration-corpus".into(), name.clone()]);
        }
        if let Some(p) = &c.calibration_file {
            a.extend(["--calibration-file".into(), p.display().to_string()]);
        }
    }
    if c.streaming_reference {
        a.push("--streaming-ref".into());
    }
    if let Some(scope) = &c.model_scope {
        let normalized = match scope.as_str() {
            "text_only" | "text-only" => "text-only",
            _ => "complete",
        };
        a.extend(["--scope".into(), normalized.into()]);
    }
    if c.use_checkpoints {
        a.push("--checkpoint-dir".into());
        a.push(layout.checkpoints().display().to_string());
    }
    if let Some(d) = &c.scratch_dir {
        a.push("--scratch-dir".into());
        a.push(d.display().to_string());
    }
    if let Some(t) = c.max_threads {
        a.push("--max-threads".into());
        a.push(t.to_string());
    }
    if let Some(g) = c.min_free_ram_gib {
        a.push("--min-free-ram-gib".into());
        a.push(g.to_string());
    }
    if let Some(g) = c.max_temp_gib {
        a.push("--max-temp-gib".into());
        a.push(g.to_string());
    }
    a
}

/// Apply one engine event to the campaign state. Pure state transition (unit-tested).
pub fn apply_event(state: &mut CampaignState, event: &LadderEvent) {
    match event {
        LadderEvent::Resources {
            threads,
            scratch_dir,
            ..
        } => {
            state.live.threads = Some(*threads);
            state.live.current_operation = Some(format!("scratch: {scratch_dir}"));
        }
        LadderEvent::Stage {
            stage,
            status,
            detail,
        } => {
            let s = match status {
                EventStatus::Started => StageStatus::Running,
                EventStatus::Completed => StageStatus::Completed {
                    detail: detail.clone(),
                },
                EventStatus::Reused => StageStatus::Completed {
                    detail: format!("reused verified cache: {detail}"),
                },
                EventStatus::Skipped => StageStatus::Skipped {
                    reason: detail.clone(),
                },
                EventStatus::Failed => StageStatus::Failed {
                    error: detail.clone(),
                },
            };
            state.set_stage(*stage, s);
        }
        LadderEvent::ProfileStarted { label } => {
            if let Some(p) = state.profile_mut(label) {
                p.status = ProfileStatus::Compressing;
                p.error = None;
            }
            state.live.current_profile = Some(label.clone());
            state.live.forge_percent = Some(0.0);
            if !state
                .stage(CampaignStage::Compression)
                .status
                .is_satisfied()
            {
                state.set_stage(CampaignStage::Compression, StageStatus::Running);
            }
        }
        LadderEvent::ForgeProgress {
            label,
            percent,
            completed_tensors,
            total_tensors,
            tensor,
            operation,
            threads,
            free_ram_bytes,
            total_ram_bytes,
            pressure_warning,
        } => {
            state.live.current_profile = Some(label.clone());
            state.live.forge_percent = Some(*percent);
            state.live.completed_tensors = Some(*completed_tensors);
            state.live.total_tensors = Some(*total_tensors);
            state.live.current_tensor = Some(tensor.clone());
            state.live.current_operation = Some(operation.clone());
            state.live.threads = Some(*threads);
            state.live.host_free_ram_bytes = Some(*free_ram_bytes);
            state.live.host_total_ram_bytes = Some(*total_ram_bytes);
            state.live.pressure_warning = *pressure_warning;
            let done = state
                .profiles
                .iter()
                .filter(|p| {
                    matches!(
                        p.status,
                        ProfileStatus::Published | ProfileStatus::Evaluated
                    )
                })
                .count() as f64;
            let n = state.profiles.len().max(1) as f64;
            state.stage_mut(CampaignStage::Compression).progress =
                Some(((done + percent / 100.0) / n).clamp(0.0, 1.0));
        }
        LadderEvent::ProfilePublished {
            label,
            path,
            bytes,
            sha256,
            effective_bpp,
            total_parameters,
            mean_rel_frobenius_error,
            compression_millis,
            integrity_copy_attempts,
            integrity_recovered_reads,
            integrity_verified_blobs,
        } => {
            let dir = state.directory.clone();
            if let Some(p) = state.profile_mut(label) {
                p.status = ProfileStatus::Published;
                let path = PathBuf::from(path);
                p.artifact = Some(
                    path.strip_prefix(&dir)
                        .map(|r| r.to_string_lossy().replace('\\', "/"))
                        .unwrap_or_else(|_| path.display().to_string()),
                );
                p.artifact_bytes = Some(*bytes);
                p.artifact_sha256 = Some(sha256.clone());
                p.effective_bpp = Some(*effective_bpp);
                p.total_parameters = Some(*total_parameters);
                p.mean_rel_frobenius_error = Some(*mean_rel_frobenius_error);
                p.compression_millis = Some(*compression_millis);
                p.integrity_copy_attempts = Some(*integrity_copy_attempts);
                p.integrity_recovered_reads = Some(*integrity_recovered_reads);
                p.integrity_verified_blobs = Some(*integrity_verified_blobs);
            }
            state.live.forge_percent = Some(100.0);
            if *integrity_recovered_reads > 0 {
                state.warnings.push(format!(
                    "{label}: {integrity_recovered_reads} unstable scratch read(s) were recovered \
                     by verified re-copy — check storage health"
                ));
            }
        }
        LadderEvent::ProfileResult { label, row } => {
            if let Some(p) = state.profile_mut(label) {
                p.status = ProfileStatus::Evaluated;
                p.ladder_row = Some(row.clone());
            }
        }
        LadderEvent::ProfileFailed {
            label,
            error,
            integrity_failure,
        } => {
            if let Some(p) = state.profile_mut(label) {
                p.status = ProfileStatus::Failed;
                p.error = Some(error.clone());
            }
            if *integrity_failure {
                state.warnings.push(format!(
                    "{label}: integrity verification refused publication: {error}. Preserve the failed run's logs, verified caches and original source. Do not promote a staging file or bypass the checksum. Check source and storage independently before a new attempt; the cause is undetermined."
                ));
            }
        }
        LadderEvent::Warning { message } => {
            if !state.warnings.contains(message) {
                state.warnings.push(message.clone());
            }
        }
    }
    state.updated_unix = unix_now();
}

/// Move an unevaluated artifact left by an interrupted run aside (never deleted), so the
/// engine's no-overwrite publication can produce a fresh, verified artifact.
fn quarantine_stale_artifacts(shared: &Shared, layout: &CampaignLayout, keys: &[String]) {
    let labels: Vec<String> = shared.with(|s| {
        s.profiles
            .iter()
            .filter(|p| keys.contains(&p.key))
            .map(|p| p.label.clone())
            .collect()
    });
    for label in labels {
        let art = layout.artifact(&label);
        if art.exists() {
            let dest_dir = layout.recovery().join("superseded");
            let dest = dest_dir.join(format!("{}.qmf.{}", label.to_lowercase(), unix_now()));
            let moved =
                std::fs::create_dir_all(&dest_dir).and_then(|()| std::fs::rename(&art, &dest));
            let msg = match moved {
                Ok(()) => format!(
                    "{label}: unevaluated artifact from an earlier run moved to {}",
                    dest.display()
                ),
                Err(e) => format!("{label}: could not move unevaluated artifact aside: {e}"),
            };
            shared.log(format!("[campaign] {msg}"));
            shared.with(|s| s.warnings.push(msg));
        }
    }
}

fn scratch_bytes(dir: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };
    entries
        .filter_map(Result::ok)
        .filter(|e| e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| {
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                crate::layout::directory_bytes(&e.path())
            } else {
                e.metadata().map(|m| m.len()).unwrap_or(0)
            }
        })
        .sum()
}

fn run_ladder(shared: &Shared, layout: &CampaignLayout, qml_exe: &Path) {
    let keys = shared.with(|s| pending_ladder_profiles(s));
    let ladder_stages = [
        CampaignStage::ReferenceEvaluation,
        CampaignStage::Calibration,
        CampaignStage::Compression,
        CampaignStage::IntegrityVerification,
        CampaignStage::NumericalEvaluation,
    ];
    if keys.is_empty() {
        shared.with(|s| {
            for st in ladder_stages {
                if !s.stage(st).status.is_satisfied() {
                    s.set_stage(
                        st,
                        StageStatus::Completed {
                            detail: "all profiles already evaluated in an earlier run".into(),
                        },
                    );
                }
            }
        });
        return;
    }
    quarantine_stale_artifacts(shared, layout, &keys);
    let (args, run, scratch_dir) = shared.with(|s| {
        (
            ladder_args(s, layout, &keys),
            s.runs,
            s.config
                .scratch_dir
                .clone()
                .unwrap_or_else(|| layout.profiles()),
        )
    });
    shared.with(|s| {
        s.set_stage(CampaignStage::ReferenceEvaluation, StageStatus::Running);
    });
    shared.persist();
    let log_path = layout.logs().join(format!("ladder-run{run}.log"));
    let out_path = layout
        .benchmarks()
        .join(format!("ladder-results-run{run}.json"));
    shared.log(format!(
        "[campaign] {} {}",
        qml_exe.display(),
        args.join(" ")
    ));

    let mut child = match Command::new(qml_exe)
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            shared.with(|s| {
                s.set_stage(
                    CampaignStage::ReferenceEvaluation,
                    StageStatus::Failed {
                        error: format!("cannot start {}: {e}", qml_exe.display()),
                    },
                )
            });
            return;
        }
    };
    let (tx, rx) = mpsc::channel::<String>();
    let stderr = child.stderr.take();
    let err_thread = std::thread::spawn(move || {
        if let Some(se) = stderr {
            for line in std::io::BufReader::new(se).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        }
    });
    let stdout = child.stdout.take();
    let out_thread = std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut so) = stdout {
            let _ = std::io::Read::read_to_end(&mut so, &mut buf);
        }
        buf
    });
    let mut log_file = std::fs::File::create(&log_path).ok();
    let mut last_persist = Instant::now();
    let mut last_scratch = Instant::now() - Duration::from_secs(10);
    let mut killed = false;
    loop {
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(line) => {
                if let Some(f) = log_file.as_mut() {
                    let _ = writeln!(f, "{line}");
                }
                if let Some(ev) = LadderEvent::decode(&line) {
                    let important = !matches!(ev, LadderEvent::ForgeProgress { .. });
                    shared.with(|s| apply_event(s, &ev));
                    if important || last_persist.elapsed() > Duration::from_secs(5) {
                        shared.persist();
                        last_persist = Instant::now();
                    }
                } else {
                    shared.log(line);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if last_scratch.elapsed() > Duration::from_secs(2) {
            let b = scratch_bytes(&scratch_dir);
            shared.with(|s| s.live.scratch_bytes = Some(b));
            last_scratch = Instant::now();
        }
        if shared.cancelled() && !killed {
            shared.log("[campaign] cancellation requested — stopping the engine".into());
            let _ = child.kill();
            killed = true;
        }
    }
    let status = child.wait();
    let _ = err_thread.join();
    let stdout_bytes = out_thread.join().unwrap_or_default();
    if !stdout_bytes.is_empty()
        && let Err(e) = crate::layout::write_atomic(&out_path, &stdout_bytes)
    {
        shared.log(format!("[campaign] {}: {e}", out_path.display()));
    }
    let success = status.as_ref().is_ok_and(|s| s.success()) && !killed;
    shared.with(|s| {
        s.live.forge_percent = None;
        s.live.current_tensor = None;
        let evaluated = s
            .profiles
            .iter()
            .filter(|p| p.status == ProfileStatus::Evaluated)
            .count();
        let total = s.profiles.len();
        // Profiles the engine never reached after a stop stay Pending for Resume.
        for p in &mut s.profiles {
            if p.status == ProfileStatus::Compressing {
                p.status = if killed {
                    ProfileStatus::Pending
                } else {
                    ProfileStatus::Failed
                };
                if !killed && p.error.is_none() {
                    p.error = Some("engine exited before this profile completed".into());
                }
            }
        }
        let exit = match &status {
            Ok(st) => st.to_string(),
            Err(e) => e.to_string(),
        };
        for st in ladder_stages {
            if s.stage(st).status.is_satisfied() || s.stage(st).status.is_terminal_failure() {
                continue;
            }
            let new = if killed {
                StageStatus::Cancelled
            } else if success || evaluated > 0 {
                StageStatus::Completed {
                    detail: format!("{evaluated} of {total} profile(s) evaluated"),
                }
            } else {
                StageStatus::Failed {
                    error: format!("engine failed ({exit}); see logs/{}", file_name(&log_path)),
                }
            };
            s.set_stage(st, new);
        }
        if !success && !killed {
            let failed: Vec<String> = s
                .profiles
                .iter()
                .filter(|p| p.status != ProfileStatus::Evaluated)
                .map(|p| p.label.clone())
                .collect();
            if !failed.is_empty() {
                s.warnings.push(format!(
                    "run {}: not completed: {} — Resume retries them",
                    s.runs,
                    failed.join(", ")
                ));
            }
        }
    });
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn finish_runtime_stage(shared: &Shared) {
    shared.with(|s| {
        let st = CampaignStage::RuntimePerformance;
        if s.stage(st).status.is_satisfied() || s.stage(st).status.is_terminal_failure() {
            return;
        }
        let measured = s
            .profiles
            .iter()
            .filter(|p| {
                p.ladder_row
                    .as_ref()
                    .and_then(|r| r.get("eval_tok_per_sec"))
                    .is_some_and(|v| v.is_number())
            })
            .count();
        let status = if measured > 0 {
            StageStatus::Completed {
                detail: format!(
                    "{measured} profile(s) with measured evaluation/generation throughput on the \
                     configured backend ({})",
                    s.config.backend
                ),
            }
        } else {
            StageStatus::Skipped {
                reason: "no throughput measurements were reported by the engine".into(),
            }
        };
        s.set_stage(st, status);
    });
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct BenchmarkIdentity {
    artifact_sha256: String,
    config_sha256: String,
    tokenizer_sha256: String,
    engine_sha256: String,
    suite: String,
    backend: String,
    kv_cache: String,
    context_limit: Option<usize>,
    max_tokens: usize,
    temperature: u8,
}

#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct BenchmarkEvidence {
    version: u32,
    identity: BenchmarkIdentity,
    report_sha256: String,
    csv_sha256: String,
}

fn benchmark_identity(
    config: &CampaignConfig,
    artifact: &Path,
    suite: &str,
    engine: &Path,
) -> Result<BenchmarkIdentity, String> {
    Ok(BenchmarkIdentity {
        artifact_sha256: crate::layout::sha256_file(artifact).map_err(|e| e.to_string())?,
        config_sha256: crate::layout::sha256_file(&config.config_json)
            .map_err(|e| e.to_string())?,
        tokenizer_sha256: crate::layout::sha256_file(&config.tokenizer_json)
            .map_err(|e| e.to_string())?,
        engine_sha256: crate::layout::sha256_file(engine).map_err(|e| e.to_string())?,
        suite: suite.into(),
        backend: config.backend.clone(),
        kv_cache: config.kv_cache.clone(),
        context_limit: config.context_limit,
        max_tokens: config.max_generation_tokens,
        temperature: 0,
    })
}

fn campaign_file(root: &Path, relative: &str) -> Result<PathBuf, String> {
    if relative.is_empty()
        || relative.contains(['\\', ':'])
        || !Path::new(relative)
            .components()
            .all(|p| matches!(p, std::path::Component::Normal(_)))
    {
        return Err("benchmark evidence path must be relative and confined to the campaign".into());
    }
    let path = root.join(relative);
    let meta = std::fs::symlink_metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !meta.is_file() || meta.file_type().is_symlink() {
        return Err("benchmark evidence must be a regular file".into());
    }
    if !path
        .canonicalize()
        .map_err(|e| e.to_string())?
        .starts_with(root.canonicalize().map_err(|e| e.to_string())?)
    {
        return Err("benchmark evidence resolved outside the campaign".into());
    }
    Ok(path)
}

fn bounded_evidence(path: &Path, limit: u64) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .map_err(|e| e.to_string())?
        .take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > limit {
        return Err(format!("benchmark evidence exceeds {limit} bytes"));
    }
    Ok(bytes)
}

fn validate_benchmark_report(
    root: &Path,
    report_relative: &str,
    artifact: &Path,
    config: &CampaignConfig,
    expected: &BenchmarkIdentity,
) -> Result<(serde_json::Value, BenchmarkEvidence), String> {
    let report_path = campaign_file(root, report_relative)?;
    let bytes = bounded_evidence(&report_path, 64 * 1024 * 1024)?;
    let report: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    let count = match expected.suite.as_str() {
        "titan-suite-v1" | "chimera-suite-v1" => 12,
        "scribe-suite-v1" => 16,
        "convergence-suite-v1" => 24,
        _ => return Err("unsupported benchmark suite identity".into()),
    };
    let cases = report["cases"]
        .as_array()
        .ok_or("missing benchmark cases")?;
    // Full-precision KV uses FP64 on CPU and FP32 on a physical GPU. This is
    // the established native reporting convention for requested `fp64`.
    let effective_kv =
        if expected.kv_cache == "fp64" && report["runtime"]["gpu_adapter"].as_str().is_some() {
            "fp32"
        } else {
            expected.kv_cache.as_str()
        };
    if report["suite"].as_str() != Some(expected.suite.as_str())
        || report["temperature"].as_f64() != Some(0.0)
        || report["max_tokens"].as_u64() != Some(expected.max_tokens as u64)
        || cases.len() != count
        || report["summary"]["total_cases"].as_u64() != Some(count as u64)
        || !report["summary"].is_object()
        || report["artifact"]["qmf_bytes"].as_u64()
            != Some(
                std::fs::metadata(artifact)
                    .map_err(|e| e.to_string())?
                    .len(),
            )
        || report["runtime"]["requested_backend"].as_str() != Some(expected.backend.as_str())
        || report["runtime"]["kv_cache_mode"].as_str() != Some(effective_kv)
        || report["runtime"]["context_limit"]
            .as_u64()
            .is_none_or(|context| context == 0)
        || expected.context_limit.is_some_and(|context| {
            report["runtime"]["context_limit"].as_u64() != Some(context as u64)
        })
    {
        return Err(
            "benchmark report suite, case count, artifact or generation settings mismatch".into(),
        );
    }
    for (key, path) in [
        ("qmf_path", artifact),
        ("config_path", config.config_json.as_path()),
        ("tokenizer_path", config.tokenizer_json.as_path()),
    ] {
        let recorded = report["artifact"][key]
            .as_str()
            .ok_or("missing benchmark input path")?;
        if Path::new(recorded)
            .canonicalize()
            .map_err(|e| e.to_string())?
            != path.canonicalize().map_err(|e| e.to_string())?
        {
            return Err(format!("benchmark report {key} identity mismatch"));
        }
    }
    if expected.suite == "scribe-suite-v1" {
        for (key, digest) in [
            ("qmf", &expected.artifact_sha256),
            ("config", &expected.config_sha256),
            ("tokenizer", &expected.tokenizer_sha256),
        ] {
            if report["scribe_protocol"]["input_sha256"][key].as_str() != Some(digest.as_str()) {
                return Err(format!("SCRIBE {key} input digest mismatch"));
            }
        }
        for case in cases {
            let raw = case["scribe_checks"]["raw_file"]
                .as_str()
                .ok_or("missing SCRIBE raw output")?;
            let candidates = if Path::new(raw).is_absolute() {
                vec![PathBuf::from(raw)]
            } else {
                // Native relative campaign paths include their campaign prefix;
                // portable exports may instead be relative to the report folder.
                vec![
                    PathBuf::from(raw),
                    report_path
                        .parent()
                        .ok_or("missing report parent")?
                        .join(raw),
                ]
            };
            let canonical_root = root.canonicalize().map_err(|e| e.to_string())?;
            let relative = candidates
                .iter()
                .find_map(|candidate| {
                    let meta = std::fs::symlink_metadata(candidate).ok()?;
                    if !meta.is_file() || meta.file_type().is_symlink() {
                        return None;
                    }
                    let canonical = candidate.canonicalize().ok()?;
                    canonical
                        .strip_prefix(&canonical_root)
                        .ok()?
                        .to_str()
                        .map(|relative| relative.replace('\\', "/"))
                })
                .ok_or("SCRIBE raw output missing or escaped campaign")?;
            let raw = campaign_file(root, &relative)?;
            let raw_bytes = bounded_evidence(&raw, 4 * 1024 * 1024)?;
            if case["response"].as_str().map(str::as_bytes) != Some(raw_bytes.as_slice())
                || case["scribe_checks"]["response_bytes"].as_u64() != Some(raw_bytes.len() as u64)
                || case["scribe_checks"]["response_sha256"].as_str()
                    != Some(qml_core::sha256_hex(&raw_bytes).as_str())
            {
                return Err("SCRIBE raw output bytes or digest mismatch".into());
            }
        }
    }
    let csv_relative = Path::new(report_relative).with_extension("csv");
    let csv_path = campaign_file(root, csv_relative.to_str().ok_or("non-UTF8 CSV path")?)?;
    let csv = bounded_evidence(&csv_path, 64 * 1024 * 1024)?;
    if csv.is_empty() {
        return Err("benchmark CSV sidecar is empty".into());
    }
    Ok((
        report["summary"].clone(),
        BenchmarkEvidence {
            version: 1,
            identity: expected.clone(),
            report_sha256: qml_core::sha256_hex(&bytes),
            csv_sha256: qml_core::sha256_hex(&csv),
        },
    ))
}

fn run_benchmarks(shared: &Shared, layout: &CampaignLayout, qml_exe: &Path) {
    run_benchmarks_with_engine(shared, layout, qml_exe, run_child_logged);
}

fn run_benchmarks_with_engine(
    shared: &Shared,
    layout: &CampaignLayout,
    qml_exe: &Path,
    mut run_engine: impl FnMut(&Shared, &Path, &[String], &Path) -> Result<(), String>,
) {
    let stage = CampaignStage::ModelBenchmarks;
    let config = shared.with(|s| s.config.clone());
    if !config.run_benchmarks {
        shared.with(|s| {
            s.set_stage(
                stage,
                StageStatus::Skipped {
                    reason: "benchmarks not selected for this campaign".into(),
                },
            )
        });
        return;
    }
    let runs = shared.with(|s| s.runs);
    let candidates = shared.with(|s| {
        s.profiles
            .iter()
            .filter(|p| p.status == ProfileStatus::Evaluated)
            .filter(|p| p.artifact.is_some())
            .flat_map(|profile| {
                config
                    .suites()
                    .iter()
                    .map(move |suite| (profile.clone(), suite.clone()))
            })
            .collect::<Vec<_>>()
    });
    shared.with(|s| s.set_stage(stage, StageStatus::Running));
    shared.persist();
    let mut todo = Vec::new();
    let mut reused = 0;
    // Validate every completed pair before starting any new child. A corrupt or
    // legacy unverified result is an explicit stop, never permission to replace it.
    for (profile, suite) in &candidates {
        let planned = (|| {
            let artifact = profile.artifact.as_deref().ok_or("missing artifact")?;
            let artifact_path = campaign_file(&layout.root, artifact)?;
            let expected = benchmark_identity(&config, &artifact_path, suite, qml_exe)?;
            if profile
                .artifact_sha256
                .as_deref()
                .is_some_and(|digest| digest != expected.artifact_sha256)
            {
                return Err("benchmark artifact SHA-256 mismatch".to_string());
            }
            if let Some(record) = profile.suite_results.get(suite) {
                match record["status"].as_str() {
                    Some("completed") => {
                        let proof: BenchmarkEvidence = serde_json::from_value(record["provenance"].clone())
                            .map_err(|_| "completed benchmark has no verified provenance; preserve legacy evidence and start an explicit new campaign".to_string())?;
                        if proof.version != 1 || proof.identity != expected {
                            return Err(
                                "completed benchmark input/settings/engine identity mismatch"
                                    .into(),
                            );
                        }
                        let report = record["report"]
                            .as_str()
                            .ok_or("completed benchmark report path missing")?;
                        let (summary, actual) = validate_benchmark_report(
                            &layout.root,
                            report,
                            &artifact_path,
                            &config,
                            &expected,
                        )?;
                        if actual != proof || record["summary"] != summary {
                            return Err(
                                "completed benchmark report/CSV SHA-256 or summary mismatch".into(),
                            );
                        }
                        if config.suites().first() == Some(suite) {
                            shared.with(|s| {
                                if let Some(p) = s.profile_mut(&profile.label) {
                                    p.benchmark_summary = Some(summary);
                                    p.benchmark_report = Some(report.to_string());
                                }
                            });
                        }
                        return Ok(None);
                    }
                    Some("failed") => {}
                    _ => {
                        return Err(
                            "unrecognized stored benchmark status; evidence preserved".into()
                        );
                    }
                }
            } else if profile.suite_results.is_empty() && profile.benchmark_report.is_some() {
                return Err("legacy benchmark report lacks per-suite verified provenance; evidence preserved".into());
            }
            Ok(Some((
                profile.label.clone(),
                artifact.to_string(),
                suite.clone(),
                expected,
            )))
        })();
        match planned {
            Ok(Some(pair)) => todo.push(pair),
            Ok(None) => reused += 1,
            Err(error) => {
                shared.with(|s| {
                    s.set_stage(
                        stage,
                        StageStatus::Failed {
                            error: format!("{}/{}: {error}", profile.label, suite),
                        },
                    )
                });
                shared.persist();
                return;
            }
        }
    }
    let n = todo.len().max(1);
    let mut failures = Vec::new();
    for (i, (label, artifact, suite, expected)) in todo.iter().enumerate() {
        if shared.cancelled() {
            break;
        }
        let artifact_path = layout.root.join(artifact);
        let stem = format!("{}-{suite}-run{runs}", label.to_lowercase());
        let json_out = layout.benchmarks().join(format!("{stem}.json"));
        let csv_out = layout.benchmarks().join(format!("{stem}.csv"));
        let log_path = layout.logs().join(format!("benchmark-{stem}.log"));
        if [&json_out, &csv_out, &log_path]
            .iter()
            .any(|path| std::fs::symlink_metadata(path).is_ok())
        {
            failures.push(format!(
                "{label}/{suite}: attempt paths already exist; refusing to overwrite prior evidence"
            ));
            continue;
        }
        let mut args: Vec<String> = vec![
            "benchmark".into(),
            artifact_path.display().to_string(),
            "--config".into(),
            config.config_json.display().to_string(),
            "--tokenizer".into(),
            config.tokenizer_json.display().to_string(),
            "--suite".into(),
            suite.clone(),
            "--backend".into(),
            config.backend.clone(),
            "--kv-cache".into(),
            config.kv_cache.clone(),
            "--max-tokens".into(),
            config.max_generation_tokens.to_string(),
            "--json-out".into(),
            json_out.display().to_string(),
            "--csv-out".into(),
            csv_out.display().to_string(),
        ];
        if let Some(c) = config.context_limit {
            args.push("--context-limit".into());
            args.push(c.to_string());
        }
        shared.with(|s| {
            s.live.current_profile = Some(label.clone());
            s.live.current_operation = Some(format!("benchmark suite {suite}"));
            s.stage_mut(stage).progress = Some(i as f64 / n as f64);
        });
        shared.log(format!(
            "[campaign] {} {}",
            qml_exe.display(),
            args.join(" ")
        ));
        let report = format!("benchmarks/{stem}.json");
        let result = run_engine(shared, qml_exe, &args, &log_path).and_then(|()| {
            if benchmark_identity(&config, &artifact_path, suite, qml_exe)? != *expected {
                return Err("benchmark inputs changed while the child was running".into());
            }
            validate_benchmark_report(&layout.root, &report, &artifact_path, &config, expected)
        });
        match result {
            Ok((sum, proof)) => shared.with(|s| {
                if let Some(p) = s.profile_mut(label) {
                    if Some(suite) == config.suites().first() {p.benchmark_summary = Some(sum.clone());p.benchmark_report = Some(report.clone());}
                    p.suite_results.insert(suite.clone(),serde_json::json!({"summary":sum,"report":report,"run":runs,"status":"completed","provenance":proof}));
                }
            }),
            Err(error) => {
                failures.push(format!("{label}/{suite}: {error}"));
                shared.with(|s|if let Some(p)=s.profile_mut(label) {
                    if Some(suite)==config.suites().first() {p.benchmark_summary=None;p.benchmark_report=None;}
                    p.suite_results.insert(suite.clone(),serde_json::json!({"error":error,"run":runs,"status":"failed"}));
                });
            }
        }
        shared.persist();
    }
    let cancelled = shared.cancelled();
    shared.with(|s| {
        s.live.current_operation = None;
        let status = if cancelled {
            StageStatus::Cancelled
        } else if candidates.is_empty() {
            StageStatus::Failed {
                error: "No evaluated artifact is available for selected benchmarks".into(),
            }
        } else if failures.is_empty() {
            StageStatus::Completed {
                detail: format!(
                    "{} profile/suite pairs benchmarked, {reused} verified pairs reused: {}",
                    todo.len(),
                    config.suites().join(", ")
                ),
            }
        } else if failures.len() < todo.len() {
            for f in &failures {
                s.warnings.push(format!("benchmark: {f}"));
            }
            StageStatus::Failed {
                error: format!(
                    "{} of {} profile(s) benchmarked; {} failed (see warnings)",
                    todo.len() - failures.len(),
                    todo.len(),
                    failures.len()
                ),
            }
        } else {
            StageStatus::Failed {
                error: failures.join("; "),
            }
        };
        s.set_stage(stage, status);
    });
}

/// Run a child, streaming stderr into the log tail and `log_path`; honours cancellation.
fn run_child_logged(
    shared: &Shared,
    exe: &Path,
    args: &[String],
    log_path: &Path,
) -> Result<(), String> {
    let mut log = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(log_path)
        .map_err(|e| {
            format!(
                "cannot create a fresh child log {}: {e}",
                log_path.display()
            )
        })?;
    let mut child = Command::new(exe)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start {}: {e}", exe.display()))?;
    let (tx, rx) = mpsc::channel::<String>();
    let mut readers = Vec::new();
    for pipe in [
        child
            .stdout
            .take()
            .map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
        child
            .stderr
            .take()
            .map(|p| Box::new(p) as Box<dyn std::io::Read + Send>),
    ]
    .into_iter()
    .flatten()
    {
        let tx = tx.clone();
        readers.push(std::thread::spawn(move || {
            for line in std::io::BufReader::new(pipe).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        }));
    }
    drop(tx);
    let mut killed = false;
    loop {
        match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(line) => {
                let _ = writeln!(log, "{line}");
                shared.log(line);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if shared.cancelled() && !killed {
            let _ = child.kill();
            killed = true;
        }
    }
    for r in readers {
        let _ = r.join();
    }
    let st = child.wait().map_err(|e| e.to_string())?;
    if killed {
        Err("cancelled".into())
    } else if st.success() {
        Ok(())
    } else {
        Err(format!(
            "exited with {st}; see logs/{}",
            file_name(log_path)
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::test_config;

    fn state() -> (tempfile::TempDir, CampaignState) {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = test_config(tmp.path());
        let dir = tmp.path().join("c");
        CampaignLayout::new(&dir).create().unwrap();
        let s = CampaignState::new(cfg, "c".into(), dir);
        (tmp, s)
    }

    fn benchmark_fixture() -> (tempfile::TempDir, Shared, CampaignLayout, PathBuf) {
        let (tmp, mut s) = state();
        std::fs::write(&s.config.config_json, b"fixture configuration").unwrap();
        std::fs::write(&s.config.tokenizer_json, b"fixture tokenizer").unwrap();
        let exe = tmp.path().join("fake-engine");
        std::fs::write(&exe, b"fixture engine identity").unwrap();
        s.config.run_benchmarks = true;
        s.config.benchmark_suites = vec!["titan-suite-v1".into(), "chimera-suite-v1".into()];
        s.config.context_limit = Some(8);
        s.profiles.truncate(1);
        s.profiles[0].status = ProfileStatus::Evaluated;
        let artifact = "profiles/fixture.qmf";
        std::fs::write(s.directory.join(artifact), b"fixture artifact").unwrap();
        s.profiles[0].artifact = Some(artifact.into());
        s.profiles[0].artifact_sha256 = Some(qml_core::sha256_hex(b"fixture artifact"));
        s.runs = 1;
        let layout = CampaignLayout::new(&s.directory);
        let shared = Shared {
            state: Mutex::new(s),
            cancel: AtomicBool::new(false),
            log: Mutex::new(VecDeque::new()),
        };
        (tmp, shared, layout, exe)
    }

    /// Deterministic fake CLI engine exercising the same arguments and persisted
    /// JSON/CSV/log boundaries as the real child, without inference or a shell.
    fn fake_benchmark_engine(args: &[String], log: &Path) -> Result<(), String> {
        let arg = |key: &str| {
            args.windows(2)
                .find(|pair| pair[0] == key)
                .map(|pair| pair[1].clone())
                .ok_or_else(|| format!("missing {key}"))
        };
        let artifact = Path::new(&args[1]);
        let suite = arg("--suite")?;
        let report = serde_json::json!({
            "suite":suite,"temperature":0.0,"max_tokens":arg("--max-tokens")?.parse::<usize>().unwrap(),
            "artifact":{"qmf_path":artifact,"qmf_bytes":std::fs::metadata(artifact).unwrap().len(),"config_path":arg("--config")?,"tokenizer_path":arg("--tokenizer")?},
            "runtime":{"requested_backend":arg("--backend")?,"kv_cache_mode":arg("--kv-cache")?,"context_limit":arg("--context-limit")?.parse::<usize>().unwrap()},
            "summary":{"total_cases":12,"passed_cases":0},
            "cases":(0..12).map(|i|serde_json::json!({"id":format!("case-{i}"),"response":"fixture"})).collect::<Vec<_>>()
        });
        std::fs::write(arg("--json-out")?, serde_json::to_vec(&report).unwrap()).unwrap();
        std::fs::write(arg("--csv-out")?, b"id,result\nfixture,failed\n").unwrap();
        std::fs::write(log, format!("fixture {suite}\n")).unwrap();
        Ok(())
    }

    #[test]
    fn interrupted_two_suite_resume_runs_only_missing_pair_and_preserves_prior_attempts() {
        let (_tmp, shared, layout, exe) = benchmark_fixture();
        let mut first = Vec::new();
        run_benchmarks_with_engine(&shared, &layout, &exe, |_, _, args, log| {
            let suite = args.windows(2).find(|pair| pair[0] == "--suite").unwrap()[1].clone();
            first.push(suite.clone());
            if suite == "chimera-suite-v1" {
                std::fs::write(log, b"interrupted fixture\n").unwrap();
                return Err("interrupted fixture".into());
            }
            fake_benchmark_engine(args, log)
        });
        assert_eq!(first, vec!["titan-suite-v1", "chimera-suite-v1"]);
        let before = shared.with(|s| s.profiles[0].suite_results["titan-suite-v1"].clone());
        let report = layout.root.join(before["report"].as_str().unwrap());
        let bytes = std::fs::read(&report).unwrap();
        let logs = std::fs::read_dir(layout.logs())
            .unwrap()
            .map(|entry| {
                let path = entry.unwrap().path();
                let bytes = std::fs::read(&path).unwrap();
                (path, bytes)
            })
            .collect::<Vec<_>>();
        shared.with(|s| {
            s.prepare_resume();
            s.runs += 1;
        });
        let mut resumed = Vec::new();
        run_benchmarks_with_engine(&shared, &layout, &exe, |_, _, args, log| {
            resumed.push(args.windows(2).find(|pair| pair[0] == "--suite").unwrap()[1].clone());
            fake_benchmark_engine(args, log)
        });
        assert_eq!(resumed, vec!["chimera-suite-v1"]);
        assert_eq!(std::fs::read(report).unwrap(), bytes);
        assert_eq!(
            shared.with(|s| s.profiles[0].suite_results["titan-suite-v1"].clone()),
            before
        );
        for (path, bytes) in logs {
            assert_eq!(std::fs::read(path).unwrap(), bytes)
        }
        assert!(shared.with(|s| {
            s.stage(CampaignStage::ModelBenchmarks)
                .status
                .is_satisfied()
        }));
        shared.with(|s| {
            s.prepare_resume();
            s.runs += 1;
        });
        run_benchmarks_with_engine(&shared, &layout, &exe, |_, _, _, _| {
            panic!("completed pairs must not rerun")
        });
        assert!(shared.with(|s| {
            s.stage(CampaignStage::ModelBenchmarks)
                .status
                .is_satisfied()
        }));
    }

    #[test]
    fn completed_benchmark_rejects_corrupt_or_changed_evidence_without_launching_children() {
        for mutation in [
            "report",
            "csv",
            "artifact",
            "config",
            "tokenizer",
            "settings",
            "engine",
            "legacy",
        ] {
            let (_tmp, shared, layout, exe) = benchmark_fixture();
            run_benchmarks_with_engine(&shared, &layout, &exe, |_, _, args, log| {
                fake_benchmark_engine(args, log)
            });
            assert!(shared.with(|s| {
                s.stage(CampaignStage::ModelBenchmarks)
                    .status
                    .is_satisfied()
            }));
            let proof = shared.with(|s| s.profiles[0].suite_results["titan-suite-v1"].clone());
            let report = layout.root.join(proof["report"].as_str().unwrap());
            match mutation {
                "report" => {
                    let mut bytes = std::fs::read(&report).unwrap();
                    bytes.push(b'\n');
                    std::fs::write(&report, bytes).unwrap()
                }
                "csv" => std::fs::write(report.with_extension("csv"), b"corrupt csv").unwrap(),
                "artifact" => std::fs::write(
                    layout.root.join("profiles/fixture.qmf"),
                    b"changed artifact",
                )
                .unwrap(),
                "config" => shared.with(|s| {
                    std::fs::write(&s.config.config_json, b"changed configuration").unwrap()
                }),
                "tokenizer" => shared.with(|s| {
                    std::fs::write(&s.config.tokenizer_json, b"changed tokenizer").unwrap()
                }),
                "settings" => shared.with(|s| s.config.max_generation_tokens += 1),
                "engine" => std::fs::write(&exe, b"changed engine").unwrap(),
                "legacy" => shared.with(|s| {
                    s.profiles[0]
                        .suite_results
                        .get_mut("titan-suite-v1")
                        .unwrap()
                        .as_object_mut()
                        .unwrap()
                        .remove("provenance");
                }),
                _ => unreachable!(),
            }
            let prior = std::fs::read(&report).unwrap();
            shared.with(|s| {
                s.prepare_resume();
                s.runs += 1;
            });
            run_benchmarks_with_engine(&shared, &layout, &exe, |_, _, _, _| {
                panic!("must reject {mutation} before any child")
            });
            assert!(
                shared.with(|s| matches!(
                    s.stage(CampaignStage::ModelBenchmarks).status,
                    StageStatus::Failed { .. }
                )),
                "{mutation}"
            );
            assert_eq!(std::fs::read(&report).unwrap(), prior);
        }
    }

    #[test]
    fn adding_a_requested_suite_reuses_existing_provenance_without_treating_it_as_legacy() {
        let (_tmp, shared, layout, exe) = benchmark_fixture();
        shared.with(|s| s.config.benchmark_suites = vec!["titan-suite-v1".into()]);
        run_benchmarks_with_engine(&shared, &layout, &exe, |_, _, args, log| {
            fake_benchmark_engine(args, log)
        });
        assert!(shared.with(|s| {
            s.stage(CampaignStage::ModelBenchmarks)
                .status
                .is_satisfied()
        }));
        shared.with(|s| {
            s.config.benchmark_suites = vec!["chimera-suite-v1".into(), "titan-suite-v1".into()];
            s.prepare_resume();
            s.runs += 1;
        });
        let mut calls = Vec::new();
        run_benchmarks_with_engine(&shared, &layout, &exe, |_, _, args, log| {
            calls.push(args.windows(2).find(|pair| pair[0] == "--suite").unwrap()[1].clone());
            fake_benchmark_engine(args, log)
        });
        assert_eq!(calls, vec!["chimera-suite-v1"]);
        assert!(shared.with(|s| {
            s.stage(CampaignStage::ModelBenchmarks)
                .status
                .is_satisfied()
        }));
        assert!(shared.with(|s| {
            s.profiles[0]
                .benchmark_report
                .as_ref()
                .unwrap()
                .contains("chimera-suite-v1-run2")
        }));
    }

    #[test]
    fn benchmark_provenance_preserves_full_precision_cpu_and_gpu_kv_conventions() {
        for backend in ["cpu", "gpu", "gpu-hybrid"] {
            let (_tmp, shared, layout, exe) = benchmark_fixture();
            shared.with(|s| {
                s.config.backend = backend.into();
                s.config.kv_cache = "fp64".into();
            });
            run_benchmarks_with_engine(&shared, &layout, &exe, |_, _, args, log| {
                fake_benchmark_engine(args, log)?;
                if backend != "cpu" {
                    let path = args
                        .windows(2)
                        .find(|pair| pair[0] == "--json-out")
                        .unwrap()[1]
                        .clone();
                    let mut report: serde_json::Value =
                        serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                    report["runtime"]["gpu_adapter"] = serde_json::json!("fixture GPU");
                    report["runtime"]["kv_cache_mode"] = serde_json::json!("fp32");
                    std::fs::write(path, serde_json::to_vec(&report).unwrap()).unwrap();
                }
                Ok(())
            });
            assert!(
                shared.with(|s| s
                    .stage(CampaignStage::ModelBenchmarks)
                    .status
                    .is_satisfied()),
                "{backend}"
            );
            shared.with(|s| {
                s.prepare_resume();
                s.runs += 1;
            });
            run_benchmarks_with_engine(&shared, &layout, &exe, |_, _, _, _| {
                panic!("verified {backend} pairs must be reused")
            });
            assert!(
                shared.with(|s| s
                    .stage(CampaignStage::ModelBenchmarks)
                    .status
                    .is_satisfied()),
                "{backend}"
            );
        }
    }

    #[test]
    fn events_drive_profile_lifecycle() {
        let (_t, mut s) = state();
        let label = s.profiles[0].label.clone();
        apply_event(
            &mut s,
            &LadderEvent::Stage {
                stage: CampaignStage::ReferenceEvaluation,
                status: EventStatus::Reused,
                detail: "_ref_logits.qref".into(),
            },
        );
        assert!(
            s.stage(CampaignStage::ReferenceEvaluation)
                .status
                .is_satisfied()
        );
        apply_event(
            &mut s,
            &LadderEvent::ProfileStarted {
                label: label.clone(),
            },
        );
        assert_eq!(s.profiles[0].status, ProfileStatus::Compressing);
        assert!(matches!(
            s.stage(CampaignStage::Compression).status,
            StageStatus::Running
        ));
        let art = s
            .directory
            .join("profiles")
            .join(format!("{}.qmf", label.to_lowercase()));
        apply_event(
            &mut s,
            &LadderEvent::ProfilePublished {
                label: format!("{label}_GPTQ"),
                path: art.display().to_string(),
                bytes: 10,
                sha256: "ab".into(),
                effective_bpp: 3.2,
                total_parameters: 100,
                mean_rel_frobenius_error: 0.1,
                compression_millis: 5,
                integrity_copy_attempts: 2,
                integrity_recovered_reads: 1,
                integrity_verified_blobs: 3,
            },
        );
        let p = &s.profiles[0];
        assert_eq!(p.status, ProfileStatus::Published);
        assert_eq!(
            p.artifact.as_deref(),
            Some(format!("profiles/{}.qmf", label.to_lowercase()).as_str())
        );
        assert_eq!(
            s.warnings.len(),
            1,
            "recovered reads must surface a warning"
        );
        apply_event(
            &mut s,
            &LadderEvent::ProfileResult {
                label: label.clone(),
                row: serde_json::json!({"eval_tok_per_sec": 1.0}),
            },
        );
        assert_eq!(s.profiles[0].status, ProfileStatus::Evaluated);
        let second = s.profiles[1].label.clone();
        apply_event(
            &mut s,
            &LadderEvent::ProfileFailed {
                label: second,
                error: "CRC".into(),
                integrity_failure: true,
            },
        );
        assert_eq!(s.profiles[1].status, ProfileStatus::Failed);
        assert_eq!(pending_ladder_profiles(&s).len(), s.profiles.len() - 1);
    }

    #[test]
    fn ladder_arguments_reflect_configuration() {
        let (_t, mut s) = state();
        s.config.max_threads = Some(6);
        s.config.calibrate = true;
        s.config.use_checkpoints = true;
        s.config.model_scope = Some("text_only".into());
        let layout = CampaignLayout::new(&s.directory);
        let a = ladder_args(&s, &layout, &["int3".into()]);
        let joined = a.join(" ");
        for needle in [
            "resonance-ladder",
            "--events",
            "--json",
            "--calibrate",
            "--max-threads 6",
            "--profiles int3",
            "--checkpoint-dir",
            "--scope text-only",
        ] {
            assert!(joined.contains(needle), "missing {needle}: {joined}");
        }
    }

    #[test]
    fn missing_executable_fails_without_fabricating_results() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = test_config(tmp.path());
        cfg.run_benchmarks = true;
        let missing = tmp.path().join("definitely-not-qml");
        let refuse = CampaignRunner::start(cfg.clone(), missing.clone())
            .err()
            .expect("unverified engine must never start");
        assert!(refuse.contains("compatibility check failed"));
        let path = tmp.path().join("worker-fixture");
        let runner = CampaignRunner::spawn(
            CampaignState::new(cfg, "worker-fixture".into(), path),
            missing,
        );
        let s = runner.wait();
        assert!(!s.active);
        // The fake source in test_config is not a valid checkpoint: stage 1 fails and every
        // dependent stage is Blocked, never Completed.
        assert!(
            s.stage(CampaignStage::SourceInspection)
                .status
                .is_terminal_failure()
        );
        assert!(matches!(
            s.stage(CampaignStage::Compression).status,
            StageStatus::Blocked { .. }
        ));
        assert!(
            s.profiles
                .iter()
                .all(|p| p.status == ProfileStatus::Pending)
        );
        // Report generation depends on stage 1 only, so it is blocked too.
        assert!(
            !s.stage(CampaignStage::ReportGeneration)
                .status
                .is_satisfied()
        );
        let reloaded = CampaignState::load(&s.directory).unwrap();
        assert_eq!(reloaded.runs, 1);
    }
}
