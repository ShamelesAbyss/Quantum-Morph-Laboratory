//! Campaign configuration, stage graph, persistent state and history.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// The twelve campaign stages, in execution order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CampaignStage {
    SourceInspection,
    ArchitectureAdmission,
    ReferenceEvaluation,
    Calibration,
    Compression,
    IntegrityVerification,
    NumericalEvaluation,
    ModelBenchmarks,
    RuntimePerformance,
    ReportGeneration,
    RecoveryBundle,
    ResearchArchival,
}

impl CampaignStage {
    pub const ALL: [Self; 12] = [
        Self::SourceInspection,
        Self::ArchitectureAdmission,
        Self::ReferenceEvaluation,
        Self::Calibration,
        Self::Compression,
        Self::IntegrityVerification,
        Self::NumericalEvaluation,
        Self::ModelBenchmarks,
        Self::RuntimePerformance,
        Self::ReportGeneration,
        Self::RecoveryBundle,
        Self::ResearchArchival,
    ];

    pub fn number(self) -> usize {
        Self::ALL.iter().position(|s| *s == self).unwrap_or(0) + 1
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::SourceInspection => "Source inspection",
            Self::ArchitectureAdmission => "Architecture admission",
            Self::ReferenceEvaluation => "Reference evaluation",
            Self::Calibration => "Calibration",
            Self::Compression => "Compression",
            Self::IntegrityVerification => "Artifact integrity verification",
            Self::NumericalEvaluation => "Numerical evaluation",
            Self::ModelBenchmarks => "Automated model benchmarks",
            Self::RuntimePerformance => "Runtime performance testing",
            Self::ReportGeneration => "Scientific report generation",
            Self::RecoveryBundle => "Recovery-bundle construction",
            Self::ResearchArchival => "Research archival",
        }
    }

    /// Stages that must have completed (or been legitimately skipped) before this one runs.
    pub fn dependencies(self) -> &'static [Self] {
        use CampaignStage::*;
        match self {
            SourceInspection => &[],
            ArchitectureAdmission => &[SourceInspection],
            ReferenceEvaluation => &[ArchitectureAdmission],
            Calibration => &[ArchitectureAdmission],
            Compression => &[ReferenceEvaluation, Calibration],
            IntegrityVerification => &[Compression],
            NumericalEvaluation => &[IntegrityVerification, ReferenceEvaluation],
            ModelBenchmarks => &[IntegrityVerification],
            RuntimePerformance => &[IntegrityVerification],
            ReportGeneration => &[SourceInspection],
            RecoveryBundle => &[IntegrityVerification],
            ResearchArchival => &[ReportGeneration],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum StageStatus {
    Pending,
    Running,
    Completed {
        #[serde(default)]
        detail: String,
    },
    /// Not requested by the configuration, or not applicable to the source.
    Skipped {
        reason: String,
    },
    Failed {
        error: String,
    },
    /// Could not run because a dependency failed or was cancelled.
    Blocked {
        reason: String,
    },
    Cancelled,
    /// The process ended while this stage was running (detected on reopen).
    Interrupted,
}

impl StageStatus {
    pub fn is_satisfied(&self) -> bool {
        matches!(self, Self::Completed { .. } | Self::Skipped { .. })
    }
    pub fn is_terminal_failure(&self) -> bool {
        matches!(
            self,
            Self::Failed { .. } | Self::Blocked { .. } | Self::Cancelled | Self::Interrupted
        )
    }
    pub fn label(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Running => "running",
            Self::Completed { .. } => "completed",
            Self::Skipped { .. } => "skipped",
            Self::Failed { .. } => "failed",
            Self::Blocked { .. } => "blocked",
            Self::Cancelled => "cancelled",
            Self::Interrupted => "interrupted",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StageRecord {
    pub stage: CampaignStage,
    pub status: StageStatus,
    pub started_unix: Option<u64>,
    pub finished_unix: Option<u64>,
    /// 0.0..=1.0 when the engine reports progress, else `None`.
    pub progress: Option<f64>,
}

/// Exact, reproducible campaign configuration (persisted verbatim in `campaign.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CampaignConfig {
    pub name: String,
    /// Safetensors file, sharded checkpoint directory, or `model.safetensors.index.json`.
    pub source: PathBuf,
    pub config_json: PathBuf,
    pub tokenizer_json: PathBuf,
    /// Hugging Face identifier, when known (recorded, never fetched automatically).
    #[serde(default)]
    pub source_model_id: Option<String>,
    #[serde(default)]
    pub source_revision: Option<String>,
    /// Compression/execution scope (`"complete"` or `"text-only"` / `"text_only"`).
    #[serde(default)]
    pub model_scope: Option<String>,
    /// Keys from [`crate::catalog::research_profiles`].
    pub profiles: Vec<String>,
    pub streaming_reference: bool,
    pub calibrate: bool,
    #[serde(default)]
    pub calibration_corpus: Option<String>,
    #[serde(default)]
    pub calibration_file: Option<PathBuf>,
    pub run_benchmarks: bool,
    /// `titan-suite-v1` or `chimera-suite-v1`.
    pub benchmark_suite: String,
    #[serde(default)]
    pub benchmark_suites: Vec<String>,
    /// `cpu`, `gpu-hybrid` or `gpu`.
    pub backend: String,
    /// `int8` or `fp64` (ladder); benchmarks map `fp64` to their `fp32` cache.
    pub kv_cache: String,
    #[serde(default)]
    pub context_limit: Option<usize>,
    pub max_generation_tokens: usize,
    /// Parent directory in which the campaign directory is created.
    pub output_root: PathBuf,
    #[serde(default)]
    pub scratch_dir: Option<PathBuf>,
    pub use_checkpoints: bool,
    #[serde(default)]
    pub max_threads: Option<usize>,
    #[serde(default)]
    pub min_free_ram_gib: Option<f64>,
    #[serde(default)]
    pub max_temp_gib: Option<f64>,
    /// SHA-256 every source checkpoint file (reads the whole checkpoint once).
    pub hash_source: bool,
    /// SHA-256 every published artifact for the recovery bundle and archive.
    pub hash_artifacts: bool,
}

/// Context-length overrides accepted by the `qml` benchmark and serve engines.
pub const CONTEXT_LIMIT_RANGE: std::ops::RangeInclusive<usize> = 256..=131_072;

impl CampaignConfig {
    pub fn suites(&self) -> &[String] {
        if self.benchmark_suites.is_empty() {
            std::slice::from_ref(&self.benchmark_suite)
        } else {
            &self.benchmark_suites
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty() {
            return Err("campaign name is required".into());
        }
        if self.profiles.is_empty() {
            return Err("select at least one compression profile".into());
        }
        let known = crate::catalog::research_profiles();
        for p in &self.profiles {
            if !known.iter().any(|k| &k.key == p) {
                return Err(format!("unknown profile {p}"));
            }
        }
        if !matches!(self.backend.as_str(), "cpu" | "gpu" | "gpu-hybrid") {
            return Err(format!("unsupported backend {}", self.backend));
        }
        if !matches!(self.kv_cache.as_str(), "int8" | "fp64") {
            return Err(format!("unsupported KV-cache mode {}", self.kv_cache));
        }
        if let Some(scope) = &self.model_scope
            && !matches!(scope.as_str(), "complete" | "text_only" | "text-only")
        {
            return Err(format!(
                "unsupported model scope {scope:?} (expected 'complete' or 'text-only')"
            ));
        }
        let mut seen = std::collections::BTreeSet::new();
        let corpus = self.calibration_corpus.as_deref().unwrap_or("general");
        if !matches!(
            corpus,
            "general" | "coding" | "scientific" | "latex" | "custom"
        ) || (corpus == "custom") != self.calibration_file.is_some()
            || (corpus != "general" && !self.calibrate)
        {
            return Err("Invalid calibration corpus or file selection.".into());
        }
        for suite in self.suites() {
            if !matches!(
                suite.as_str(),
                "titan-suite-v1" | "chimera-suite-v1" | "scribe-suite-v1" | "convergence-suite-v1"
            ) || !seen.insert(suite)
            {
                return Err(format!("unknown or duplicate benchmark suite {suite}"));
            }
        }
        if self.max_threads == Some(0) {
            return Err("thread limit must be positive".into());
        }
        if self
            .min_free_ram_gib
            .is_some_and(|g| !g.is_finite() || g < 0.0)
            || self
                .max_temp_gib
                .is_some_and(|g| !g.is_finite() || g <= 0.0)
        {
            return Err("RAM / temporary-storage limits must be positive numbers".into());
        }
        if self.max_generation_tokens == 0 {
            return Err("maximum generation tokens must be positive".into());
        }
        if let Some(c) = self
            .context_limit
            .filter(|c| !CONTEXT_LIMIT_RANGE.contains(c))
        {
            return Err(format!(
                "context limit {c} is outside the supported range {}..={} tokens",
                CONTEXT_LIMIT_RANGE.start(),
                CONTEXT_LIMIT_RANGE.end()
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileStatus {
    Pending,
    Compressing,
    Published,
    Evaluated,
    Failed,
}

/// Per-profile results. `None` fields were not measured; they are never estimated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileRecord {
    pub key: String,
    pub label: String,
    pub status: ProfileStatus,
    pub artifact: Option<String>,
    pub artifact_bytes: Option<u64>,
    pub artifact_sha256: Option<String>,
    pub effective_bpp: Option<f64>,
    pub total_parameters: Option<u64>,
    pub mean_rel_frobenius_error: Option<f64>,
    pub compression_millis: Option<u64>,
    pub integrity_copy_attempts: Option<u32>,
    pub integrity_recovered_reads: Option<u32>,
    pub integrity_verified_blobs: Option<u64>,
    /// Ladder row (perplexity ratio, KL, top-1, cosine, VRAM, throughput, sample output).
    pub ladder_row: Option<serde_json::Value>,
    /// Benchmark summary (`BenchmarkSummaryStats`) when benchmarks ran.
    pub benchmark_summary: Option<serde_json::Value>,
    #[serde(default)]
    /// Per-suite status/report plus cryptographic report/input provenance for
    /// verified reuse. Legacy completed entries without provenance remain
    /// preserved but are not silently trusted or overwritten on resume.
    pub suite_results: std::collections::BTreeMap<String, serde_json::Value>,
    pub benchmark_report: Option<String>,
    pub error: Option<String>,
}

impl ProfileRecord {
    pub fn new(key: &str, label: &str) -> Self {
        Self {
            key: key.into(),
            label: label.into(),
            status: ProfileStatus::Pending,
            artifact: None,
            artifact_bytes: None,
            artifact_sha256: None,
            effective_bpp: None,
            total_parameters: None,
            mean_rel_frobenius_error: None,
            compression_millis: None,
            integrity_copy_attempts: None,
            integrity_recovered_reads: None,
            integrity_verified_blobs: None,
            ladder_row: None,
            benchmark_summary: None,
            suite_results: Default::default(),
            benchmark_report: None,
            error: None,
        }
    }
}

/// Live values observed from the engine (never persisted as results).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LiveTelemetry {
    pub current_profile: Option<String>,
    pub current_operation: Option<String>,
    pub current_tensor: Option<String>,
    pub forge_percent: Option<f64>,
    pub completed_tensors: Option<usize>,
    pub total_tensors: Option<usize>,
    pub threads: Option<usize>,
    pub host_free_ram_bytes: Option<u64>,
    pub host_total_ram_bytes: Option<u64>,
    pub scratch_bytes: Option<u64>,
    pub pressure_warning: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CampaignState {
    pub format: String,
    pub qml_version: String,
    pub campaign_id: String,
    pub directory: PathBuf,
    pub config: CampaignConfig,
    pub stages: Vec<StageRecord>,
    pub profiles: Vec<ProfileRecord>,
    pub created_unix: u64,
    pub updated_unix: u64,
    /// Number of times the campaign was started (1 = never resumed).
    pub runs: u32,
    pub warnings: Vec<String>,
    #[serde(default)]
    pub live: LiveTelemetry,
    /// True while a runner owns the campaign; false after a clean stop.
    pub active: bool,
}

pub const CAMPAIGN_FORMAT: &str = "qml-research-campaign-v1";

pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl CampaignState {
    pub fn new(config: CampaignConfig, campaign_id: String, directory: PathBuf) -> Self {
        let profiles = crate::catalog::research_profiles()
            .into_iter()
            .filter(|p| config.profiles.contains(&p.key))
            .map(|p| ProfileRecord::new(&p.key, &p.label))
            .collect();
        let now = unix_now();
        Self {
            format: CAMPAIGN_FORMAT.into(),
            qml_version: crate::QML_VERSION.into(),
            campaign_id,
            directory,
            config,
            stages: CampaignStage::ALL
                .iter()
                .map(|&stage| StageRecord {
                    stage,
                    status: StageStatus::Pending,
                    started_unix: None,
                    finished_unix: None,
                    progress: None,
                })
                .collect(),
            profiles,
            created_unix: now,
            updated_unix: now,
            runs: 0,
            warnings: Vec::new(),
            live: LiveTelemetry::default(),
            active: false,
        }
    }

    pub fn stage(&self, stage: CampaignStage) -> &StageRecord {
        &self.stages[stage.number() - 1]
    }

    pub fn stage_mut(&mut self, stage: CampaignStage) -> &mut StageRecord {
        &mut self.stages[stage.number() - 1]
    }

    pub fn set_stage(&mut self, stage: CampaignStage, status: StageStatus) {
        let now = unix_now();
        let rec = self.stage_mut(stage);
        if matches!(status, StageStatus::Running) {
            rec.started_unix.get_or_insert(now);
        } else if !matches!(status, StageStatus::Pending) {
            rec.finished_unix = Some(now);
        }
        if status.is_satisfied() {
            rec.progress = Some(1.0);
        }
        rec.status = status;
        self.updated_unix = now;
    }

    /// First unsatisfied dependency, if any.
    pub fn unmet_dependency(&self, stage: CampaignStage) -> Option<CampaignStage> {
        stage
            .dependencies()
            .iter()
            .copied()
            .find(|d| !self.stage(*d).status.is_satisfied())
    }

    pub fn profile_mut(&mut self, label: &str) -> Option<&mut ProfileRecord> {
        let base = label.strip_suffix("_GPTQ").unwrap_or(label);
        self.profiles
            .iter_mut()
            .find(|p| p.label.eq_ignore_ascii_case(base))
    }

    /// Overall progress in `0.0..=1.0` across the twelve stages.
    pub fn overall_progress(&self) -> f64 {
        let sum: f64 = self
            .stages
            .iter()
            .map(|s| {
                if s.status.is_satisfied() {
                    1.0
                } else {
                    s.progress.unwrap_or(0.0).clamp(0.0, 1.0)
                }
            })
            .sum();
        sum / self.stages.len() as f64
    }

    pub fn is_finished(&self) -> bool {
        self.stages
            .iter()
            .all(|s| s.status.is_satisfied() || s.status.is_terminal_failure())
    }

    /// Mark a campaign found with `active == true` but no owning runner as interrupted.
    pub fn mark_interrupted(&mut self) {
        if !self.active {
            return;
        }
        for s in &mut self.stages {
            if matches!(s.status, StageStatus::Running) {
                s.status = StageStatus::Interrupted;
            }
        }
        for p in &mut self.profiles {
            if p.status == ProfileStatus::Compressing {
                p.status = ProfileStatus::Pending;
            }
        }
        self.active = false;
        self.live = LiveTelemetry::default();
    }

    /// Reset non-completed stages so a resumed run re-executes them. Completed profiles,
    /// verified caches and checkpoints are preserved and reused.
    pub fn prepare_resume(&mut self) {
        self.mark_interrupted();
        for s in &mut self.stages {
            if !s.status.is_satisfied() {
                s.status = StageStatus::Pending;
                s.finished_unix = None;
                s.progress = None;
            }
        }
        // Reconcile benchmark pairs on resume: the runner validates and reuses
        // completed provenance-bound reports, running only missing/failed pairs.
        self.stage_mut(CampaignStage::ModelBenchmarks).status = StageStatus::Pending;
        // Aggregate documents are regenerated to include the resumed results.
        for stage in [
            CampaignStage::ReportGeneration,
            CampaignStage::RecoveryBundle,
            CampaignStage::ResearchArchival,
        ] {
            self.stage_mut(stage).status = StageStatus::Pending;
        }
        for p in &mut self.profiles {
            if p.status == ProfileStatus::Failed {
                p.status = ProfileStatus::Pending;
                p.error = None;
            }
        }
    }

    pub fn save(&self) -> std::io::Result<()> {
        let path = crate::layout::CampaignLayout::new(&self.directory).campaign_json();
        let bytes = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        crate::layout::write_atomic(&path, &bytes)
    }

    pub fn load(dir: &Path) -> std::io::Result<Self> {
        let path = crate::layout::CampaignLayout::new(dir).campaign_json();
        let meta = std::fs::metadata(&path)?;
        if meta.len() > 64 * 1024 * 1024 {
            return Err(std::io::Error::other("campaign.json exceeds 64 MiB"));
        }
        let state: Self =
            serde_json::from_slice(&std::fs::read(&path)?).map_err(std::io::Error::other)?;
        if state.format != CAMPAIGN_FORMAT {
            return Err(std::io::Error::other(format!(
                "unsupported campaign format {}",
                state.format
            )));
        }
        if state.stages.len() != CampaignStage::ALL.len()
            || state
                .stages
                .iter()
                .zip(CampaignStage::ALL)
                .any(|(r, s)| r.stage != s)
        {
            return Err(std::io::Error::other(
                "campaign.json stage table is corrupt",
            ));
        }
        Ok(state)
    }
}

/// History entry for the campaign browser.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CampaignSummary {
    pub directory: PathBuf,
    pub campaign_id: String,
    pub name: String,
    pub qml_version: String,
    pub created_unix: u64,
    pub updated_unix: u64,
    pub profiles_total: usize,
    pub profiles_evaluated: usize,
    pub profiles_failed: usize,
    /// `completed`, `failed`, `interrupted`, `cancelled` or `in-progress`.
    pub outcome: String,
}

impl CampaignSummary {
    pub fn from_state(s: &CampaignState) -> Self {
        let outcome = if s.active {
            "in-progress"
        } else if s
            .stages
            .iter()
            .any(|r| matches!(r.status, StageStatus::Interrupted))
        {
            "interrupted"
        } else if s
            .stages
            .iter()
            .any(|r| matches!(r.status, StageStatus::Cancelled))
        {
            "cancelled"
        } else if s
            .stages
            .iter()
            .any(|r| matches!(r.status, StageStatus::Failed { .. }))
        {
            "failed"
        } else if s.is_finished() {
            "completed"
        } else {
            "interrupted"
        };
        Self {
            directory: s.directory.clone(),
            campaign_id: s.campaign_id.clone(),
            name: s.config.name.clone(),
            qml_version: s.qml_version.clone(),
            created_unix: s.created_unix,
            updated_unix: s.updated_unix,
            profiles_total: s.profiles.len(),
            profiles_evaluated: s
                .profiles
                .iter()
                .filter(|p| p.status == ProfileStatus::Evaluated)
                .count(),
            profiles_failed: s
                .profiles
                .iter()
                .filter(|p| p.status == ProfileStatus::Failed)
                .count(),
            outcome: outcome.into(),
        }
    }
}

/// List campaigns directly under `root` (newest first). Unreadable entries are skipped.
/// Campaigns left `active` by a process that is no longer running are reported as interrupted
/// when `assume_no_live_runner` is set.
pub fn list_campaigns(root: &Path, assume_no_live_runner: bool) -> Vec<CampaignSummary> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut out: Vec<CampaignSummary> = entries
        .filter_map(Result::ok)
        .filter(|e| e.path().is_dir())
        .filter_map(|e| CampaignState::load(&e.path()).ok())
        .map(|mut s| {
            if assume_no_live_runner {
                s.mark_interrupted();
            }
            CampaignSummary::from_state(&s)
        })
        .collect();
    out.sort_by_key(|a| std::cmp::Reverse(a.created_unix));
    out
}

#[cfg(test)]
pub(crate) fn test_config(root: &Path) -> CampaignConfig {
    CampaignConfig {
        name: "unit".into(),
        source: root.join("model.safetensors"),
        config_json: root.join("config.json"),
        tokenizer_json: root.join("tokenizer.json"),
        source_model_id: Some("synthetic/llama".into()),
        source_revision: None,
        model_scope: None,
        profiles: vec!["int3".into(), "qmr-275".into()],
        streaming_reference: false,
        calibrate: false,
        calibration_corpus: None,
        calibration_file: None,
        run_benchmarks: false,
        benchmark_suite: "titan-suite-v1".into(),
        benchmark_suites: vec![],
        backend: "cpu".into(),
        kv_cache: "fp64".into(),
        context_limit: None,
        max_generation_tokens: 16,
        output_root: root.join("campaigns"),
        scratch_dir: None,
        use_checkpoints: true,
        max_threads: Some(2),
        min_free_ram_gib: None,
        max_temp_gib: None,
        hash_source: true,
        hash_artifacts: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_graph_is_acyclic_and_ordered() {
        for s in CampaignStage::ALL {
            for d in s.dependencies() {
                assert!(d.number() < s.number(), "{s:?} depends on later {d:?}");
            }
        }
        assert_eq!(CampaignStage::ResearchArchival.number(), 12);
    }

    #[test]
    fn config_validation_rejects_unknown_or_unsafe_values() {
        let tmp = tempfile::tempdir().unwrap();
        let ok = test_config(tmp.path());
        assert!(ok.validate().is_ok());
        for mutate in [
            |c: &mut CampaignConfig| c.profiles = vec![],
            |c: &mut CampaignConfig| c.profiles = vec!["qmr-999".into()],
            |c: &mut CampaignConfig| c.backend = "tpu".into(),
            |c: &mut CampaignConfig| c.kv_cache = "fp16".into(),
            |c: &mut CampaignConfig| c.max_threads = Some(0),
            |c: &mut CampaignConfig| c.min_free_ram_gib = Some(f64::NAN),
            |c: &mut CampaignConfig| c.benchmark_suite = "mmlu".into(),
            |c: &mut CampaignConfig| c.context_limit = Some(64),
            |c: &mut CampaignConfig| c.context_limit = Some(200_000),
            |c: &mut CampaignConfig| c.model_scope = Some("audio_only".into()),
        ] {
            let mut c = ok.clone();
            mutate(&mut c);
            assert!(c.validate().is_err(), "{c:?}");
        }
        let mut text_only_cfg = ok;
        text_only_cfg.model_scope = Some("text-only".into());
        assert!(text_only_cfg.validate().is_ok());
    }

    #[test]
    fn state_persists_detects_interruption_and_prepares_resume() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("c1");
        crate::layout::CampaignLayout::new(&dir).create().unwrap();
        let mut s = CampaignState::new(test_config(tmp.path()), "c1".into(), dir.clone());
        assert_eq!(s.profiles.len(), 2);
        s.active = true;
        s.set_stage(
            CampaignStage::SourceInspection,
            StageStatus::Completed {
                detail: String::new(),
            },
        );
        s.set_stage(CampaignStage::ArchitectureAdmission, StageStatus::Running);
        s.profiles[0].status = ProfileStatus::Evaluated;
        s.profiles[1].status = ProfileStatus::Compressing;
        s.save().unwrap();

        let summaries = list_campaigns(tmp.path(), true);
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].outcome, "interrupted");

        let mut loaded = CampaignState::load(&dir).unwrap();
        assert_eq!(loaded, s);
        loaded.prepare_resume();
        assert!(!loaded.active);
        assert!(
            loaded
                .stage(CampaignStage::SourceInspection)
                .status
                .is_satisfied()
        );
        assert_eq!(
            loaded.stage(CampaignStage::ArchitectureAdmission).status,
            StageStatus::Pending
        );
        assert_eq!(loaded.profiles[0].status, ProfileStatus::Evaluated);
        assert_eq!(loaded.profiles[1].status, ProfileStatus::Pending);
        assert_eq!(
            loaded.unmet_dependency(CampaignStage::Compression),
            Some(CampaignStage::ReferenceEvaluation)
        );
    }

    #[test]
    fn corrupt_campaign_files_are_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("bad");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("campaign.json"), b"{\"format\":\"other\"}").unwrap();
        assert!(CampaignState::load(&dir).is_err());
        assert!(list_campaigns(tmp.path(), true).is_empty());
    }
}
