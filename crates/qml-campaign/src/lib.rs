//! Shared research-campaign orchestration for Quantum Morph Laboratory (PROJECT CONVERGENCE).
//!
//! A *campaign* runs the existing Rust scientific engines end to end — source inspection,
//! architecture admission, reference evaluation, calibration, compression, integrity
//! verification, numerical evaluation, benchmarks, runtime measurement, reporting, recovery
//! bundling and archival — and records every result (or its explicit absence) in a standardized,
//! reproducible directory. The desktop Q-Forge "Advanced Research Campaigns" view and any other
//! front end drive campaigns through [`runner::CampaignRunner`].
//!
//! Heavy stages execute in a child `qml` process (the same binary shipped in every release), so
//! a front end never blocks, cancellation is immediate and safe (QMF publication is atomic), and
//! interrupted campaigns resume by reusing verified reference/calibration caches, Pass-1
//! checkpoints and already-completed profiles. Measurements are taken only from engine output;
//! nothing is estimated or synthesized.

pub mod archive;
pub mod catalog;
pub mod engine;
pub mod events;
pub mod layout;
pub mod report;
pub mod runner;
pub mod source;
pub mod state;

pub use catalog::{ProfileFamily, ProfileSpec, default_profile_keys, research_profiles};
pub use engine::locate_qml_executable;
pub use events::{EVENT_PREFIX, LadderEvent};
pub use layout::CampaignLayout;
pub use runner::CampaignRunner;
pub use state::{
    CONTEXT_LIMIT_RANGE, CampaignConfig, CampaignStage, CampaignState, CampaignSummary,
    ProfileRecord, ProfileStatus, StageStatus, list_campaigns,
};

/// QML version recorded in every campaign archive.
pub const QML_VERSION: &str = env!("CARGO_PKG_VERSION");
