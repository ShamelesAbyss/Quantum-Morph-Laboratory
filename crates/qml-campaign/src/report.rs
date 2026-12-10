//! Scientific report generation (stage 10): `reports/campaign-report.md`, `reports/profiles.csv`
//! and `reports/results.json`. Values that were not measured are written as `not measured`;
//! nothing is estimated or interpolated.

use crate::layout::{CampaignLayout, write_atomic};
use crate::state::{CampaignState, ProfileRecord};
use std::fmt::Write as _;

pub const NOT_MEASURED: &str = "not measured";

fn row_f64(p: &ProfileRecord, key: &str) -> Option<f64> {
    p.ladder_row.as_ref()?.get(key)?.as_f64()
}
fn bench_f64(p: &ProfileRecord, key: &str) -> Option<f64> {
    p.benchmark_summary.as_ref()?.get(key)?.as_f64()
}
fn fmt(v: Option<f64>, decimals: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.decimals$}"),
        Some(_) => "non-finite".into(),
        None => NOT_MEASURED.into(),
    }
}
fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_owned()
    }
}

/// Columns shared by the Markdown table and the CSV export.
fn columns(p: &ProfileRecord) -> Vec<(&'static str, String)> {
    vec![
        ("profile", p.label.clone()),
        ("status", format!("{:?}", p.status)),
        (
            "artifact_bytes",
            p.artifact_bytes
                .map_or(NOT_MEASURED.into(), |b| b.to_string()),
        ),
        ("effective_bpp", fmt(p.effective_bpp, 3)),
        (
            "mean_rel_frobenius_error",
            fmt(p.mean_rel_frobenius_error, 5),
        ),
        ("perplexity_ratio", fmt(row_f64(p, "perplexity_ratio"), 4)),
        ("mean_logit_kl", fmt(row_f64(p, "mean_logit_kl"), 5)),
        ("top1_agreement", fmt(row_f64(p, "top1_agreement"), 4)),
        (
            "final_layer_cosine",
            fmt(row_f64(p, "final_layer_cosine"), 5),
        ),
        (
            "composite_fidelity_pct",
            fmt(row_f64(p, "composite_numerical_fidelity_pct"), 2),
        ),
        ("vram_weight_mib", fmt(row_f64(p, "vram_weight_mib"), 1)),
        ("eval_tok_per_sec", fmt(row_f64(p, "eval_tok_per_sec"), 2)),
        (
            "generation_tok_per_sec",
            fmt(row_f64(p, "generation_tok_per_sec"), 2),
        ),
        ("benchmark_pass_rate", fmt(bench_f64(p, "pass_rate"), 3)),
        ("mean_ttft_ms", fmt(bench_f64(p, "mean_ttft_ms"), 1)),
        (
            "mean_decode_tok_per_sec",
            fmt(bench_f64(p, "mean_decode_tokens_per_second"), 2),
        ),
        (
            "integrity_recovered_reads",
            p.integrity_recovered_reads
                .map_or(NOT_MEASURED.into(), |v| v.to_string()),
        ),
        (
            "sha256",
            p.artifact_sha256
                .clone()
                .unwrap_or_else(|| NOT_MEASURED.into()),
        ),
    ]
}

pub fn profiles_csv(state: &CampaignState) -> String {
    let mut out = String::new();
    if let Some(first) = state.profiles.first() {
        let header: Vec<&str> = columns(first).iter().map(|(k, _)| *k).collect();
        out.push_str(&header.join(","));
        out.push('\n');
    }
    for p in &state.profiles {
        let row: Vec<String> = columns(p).iter().map(|(_, v)| csv_escape(v)).collect();
        out.push_str(&row.join(","));
        out.push('\n');
    }
    out
}

pub fn markdown_report(state: &CampaignState) -> String {
    let c = &state.config;
    let mut md = String::new();
    let _ = writeln!(md, "# Research campaign report — {}\n", c.name);
    let _ = writeln!(md, "| Field | Value |\n|---|---|");
    let _ = writeln!(md, "| Campaign ID | `{}` |", state.campaign_id);
    let _ = writeln!(md, "| QML version | {} |", state.qml_version);
    let _ = writeln!(
        md,
        "| Source model | {} |",
        c.source_model_id.as_deref().unwrap_or("not recorded")
    );
    let _ = writeln!(
        md,
        "| Source revision | {} |",
        c.source_revision.as_deref().unwrap_or("not recorded")
    );
    let _ = writeln!(
        md,
        "| Backend / KV cache | {} / {} |",
        c.backend, c.kv_cache
    );
    let _ = writeln!(
        md,
        "| Reference evaluation | {} |",
        if c.streaming_reference {
            "streaming"
        } else {
            "in-memory"
        }
    );
    let _ = writeln!(
        md,
        "| Calibration | {} |",
        if c.calibrate {
            "GPTQ calibration"
        } else {
            "off"
        }
    );
    let _ = writeln!(
        md,
        "| Benchmarks | {} |",
        if c.run_benchmarks {
            c.suites().join(", ")
        } else {
            "not run".to_string()
        }
    );
    let _ = writeln!(md, "| Runs | {} |\n", state.runs);

    let _ = writeln!(
        md,
        "## Stages\n\n| # | Stage | Status | Detail |\n|---|---|---|---|"
    );
    for s in &state.stages {
        let detail = match &s.status {
            crate::StageStatus::Completed { detail } => detail.clone(),
            crate::StageStatus::Skipped { reason } | crate::StageStatus::Blocked { reason } => {
                reason.clone()
            }
            crate::StageStatus::Failed { error } => error.clone(),
            _ => String::new(),
        };
        let _ = writeln!(
            md,
            "| {} | {} | {} | {} |",
            s.stage.number(),
            s.stage.title(),
            s.status.label(),
            detail.replace('|', "\\|").replace('\n', " ")
        );
    }

    let _ = writeln!(md, "\n## Profiles\n");
    let _ = writeln!(
        md,
        "| Profile | Status | Size (MiB) | bpp | PPL ratio | KL | Top-1 | Cosine | Eval tok/s | Bench pass | TTFT ms |\n|---|---|---|---|---|---|---|---|---|---|---|"
    );
    for p in &state.profiles {
        let _ = writeln!(
            md,
            "| {} | {:?} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            p.label,
            p.status,
            p.artifact_bytes.map_or(NOT_MEASURED.into(), |b| format!(
                "{:.1}",
                b as f64 / 1_048_576.0
            )),
            fmt(p.effective_bpp, 3),
            fmt(row_f64(p, "perplexity_ratio"), 4),
            fmt(row_f64(p, "mean_logit_kl"), 5),
            fmt(row_f64(p, "top1_agreement"), 4),
            fmt(row_f64(p, "final_layer_cosine"), 5),
            fmt(row_f64(p, "eval_tok_per_sec"), 2),
            fmt(bench_f64(p, "pass_rate"), 3),
            fmt(bench_f64(p, "mean_ttft_ms"), 1),
        );
    }
    let _ = writeln!(
        md,
        "\n## Independent benchmark suites\n\n| Profile | Suite | Status | Passed / total | Evidence |\n|---|---|---|---|---|"
    );
    for p in &state.profiles {
        for (suite, record) in &p.suite_results {
            let s = &record["summary"];
            let _ = writeln!(
                md,
                "| {} | {} | {} | {} / {} | {} |",
                p.label,
                suite,
                record["status"].as_str().unwrap_or("unknown"),
                s["passed_cases"],
                s["total_cases"],
                record["report"].as_str().unwrap_or("not measured")
            );
        }
    }
    let failed: Vec<&ProfileRecord> = state
        .profiles
        .iter()
        .filter(|p| p.error.is_some())
        .collect();
    if !failed.is_empty() {
        let _ = writeln!(md, "\n## Failures\n");
        for p in failed {
            let _ = writeln!(
                md,
                "- **{}**: {}",
                p.label,
                p.error.as_deref().unwrap_or("")
            );
        }
    }
    if !state.warnings.is_empty() {
        let _ = writeln!(md, "\n## Warnings\n");
        for w in &state.warnings {
            let _ = writeln!(md, "- {w}");
        }
    }
    let _ = writeln!(
        md,
        "\n## Method notes\n\n\
         - Numerical metrics compare each artifact against the reference logits computed (or \
           reused from a verified cache) for this source; see the QML ladder documentation.\n\
         - Throughput figures are measured on the host and backend that ran this campaign \
           (see `environment.json`). They are not transferable to other hardware.\n\
         - `{NOT_MEASURED}` marks values the engine did not report; nothing is estimated.\n\
         - Environment: `environment.json`. Source provenance: `source-manifest.json`. \
           Full logs: `logs/`."
    );
    md
}

/// Write all reports; returns a short detail line for the stage record.
pub fn write_reports(state: &CampaignState) -> Result<String, String> {
    let layout = CampaignLayout::new(&state.directory);
    let reports = layout.reports();
    let md = markdown_report(state);
    write_atomic(&reports.join("campaign-report.md"), md.as_bytes()).map_err(|e| e.to_string())?;
    write_atomic(
        &reports.join("profiles.csv"),
        profiles_csv(state).as_bytes(),
    )
    .map_err(|e| e.to_string())?;
    let results = serde_json::json!({
        "format": "qml-campaign-results-v1",
        "campaign_id": state.campaign_id,
        "qml_version": state.qml_version,
        "profiles": state.profiles,
        "warnings": state.warnings,
    });
    let bytes = serde_json::to_vec_pretty(&results).map_err(|e| e.to_string())?;
    write_atomic(&reports.join("results.json"), &bytes).map_err(|e| e.to_string())?;
    let evaluated = state
        .profiles
        .iter()
        .filter(|p| p.ladder_row.is_some())
        .count();
    Ok(format!(
        "campaign-report.md, profiles.csv, results.json ({evaluated} of {} profile(s) with measurements)",
        state.profiles.len()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::test_config;

    #[test]
    fn unmeasured_values_are_labelled_not_invented() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("c");
        CampaignLayout::new(&dir).create().unwrap();
        let mut s = CampaignState::new(test_config(tmp.path()), "c".into(), dir.clone());
        s.profiles[0].ladder_row = Some(serde_json::json!({"perplexity_ratio": 1.0123}));
        s.profiles[0].label = "A,\"B\"".into();
        let csv = profiles_csv(&s);
        assert!(csv.contains("1.0123"));
        assert!(csv.contains("\"A,\"\"B\"\"\""));
        assert!(csv.contains(NOT_MEASURED));
        let md = markdown_report(&s);
        assert!(md.contains("not recorded"));
        assert!(!md.contains("NaN"));
        write_reports(&s).unwrap();
        assert!(dir.join("reports/campaign-report.md").is_file());
        assert!(dir.join("reports/profiles.csv").is_file());
        assert!(dir.join("reports/results.json").is_file());
    }
}
