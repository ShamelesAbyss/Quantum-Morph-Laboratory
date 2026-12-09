//! Machine-readable progress protocol emitted by `qml resonance-ladder --events` on stderr.
//!
//! Each event is a single line `QML-EVENT <json>`. Ordinary human-readable stderr lines are
//! unaffected, so old and new front ends can share the same process output.

use crate::state::CampaignStage;
use serde::{Deserialize, Serialize};

pub const EVENT_PREFIX: &str = "QML-EVENT ";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventStatus {
    Started,
    Completed,
    /// Completed by loading a verified cache instead of recomputing.
    Reused,
    Skipped,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LadderEvent {
    /// Effective resource policy of the run.
    Resources {
        threads: usize,
        scratch_dir: String,
        checkpoint_dir: Option<String>,
        min_free_ram_bytes: Option<u64>,
        max_temporary_bytes: u64,
    },
    Stage {
        stage: CampaignStage,
        status: EventStatus,
        #[serde(default)]
        detail: String,
    },
    ProfileStarted {
        label: String,
    },
    ForgeProgress {
        label: String,
        percent: f64,
        completed_tensors: usize,
        total_tensors: usize,
        tensor: String,
        operation: String,
        threads: usize,
        free_ram_bytes: u64,
        total_ram_bytes: u64,
        pressure_warning: bool,
    },
    ProfilePublished {
        label: String,
        path: String,
        bytes: u64,
        sha256: String,
        effective_bpp: f64,
        total_parameters: u64,
        mean_rel_frobenius_error: f64,
        compression_millis: u64,
        integrity_copy_attempts: u32,
        integrity_recovered_reads: u32,
        integrity_verified_blobs: u64,
    },
    /// One complete ladder row (numerical evaluation + throughput) as JSON.
    ProfileResult {
        label: String,
        row: serde_json::Value,
    },
    ProfileFailed {
        label: String,
        error: String,
        integrity_failure: bool,
    },
    Warning {
        message: String,
    },
}

impl LadderEvent {
    /// Encode as one protocol line (without trailing newline).
    pub fn encode(&self) -> String {
        format!(
            "{EVENT_PREFIX}{}",
            serde_json::to_string(self).unwrap_or_else(|_| "{}".into())
        )
    }

    /// Decode a protocol line; returns `None` for ordinary output or malformed events.
    pub fn decode(line: &str) -> Option<Self> {
        let body = line
            .trim_end_matches(['\r', '\n'])
            .strip_prefix(EVENT_PREFIX)?;
        serde_json::from_str(body).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_round_trip_and_ignore_plain_output() {
        let events = [
            LadderEvent::Stage {
                stage: CampaignStage::Calibration,
                status: EventStatus::Reused,
                detail: "cache".into(),
            },
            LadderEvent::ForgeProgress {
                label: "QMR-275".into(),
                percent: 12.5,
                completed_tensors: 3,
                total_tensors: 24,
                tensor: "model.layers.0.mlp.down_proj.weight".into(),
                operation: "encode".into(),
                threads: 10,
                free_ram_bytes: 1 << 33,
                total_ram_bytes: 1 << 35,
                pressure_warning: false,
            },
            LadderEvent::ProfileFailed {
                label: "INT3_HADAMARD".into(),
                error: "QMF CRC-32 checksum mismatch: ...".into(),
                integrity_failure: true,
            },
        ];
        for e in events {
            let line = e.encode();
            assert!(line.starts_with(EVENT_PREFIX) && !line.contains('\n'));
            assert_eq!(LadderEvent::decode(&format!("{line}\r\n")), Some(e));
        }
        assert_eq!(LadderEvent::decode("  [forge 10%] plain"), None);
        assert_eq!(LadderEvent::decode("QML-EVENT {not json"), None);
    }
}
