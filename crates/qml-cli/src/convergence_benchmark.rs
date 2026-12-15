//! Frozen `convergence-suite-v1` (24 tasks across 8 categories) deterministic scorer.
//!
//! No untrusted code is executed on the host; every check uses deterministic structural,
//! exact numeric, tolerance, JSON schema, logical, or LaTeX AST rules over the final answer.

use qml_core::{latex, sha256_hex};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

pub const NAME: &str = "convergence-suite-v1";
pub const SPEC: &str = include_str!("../../../experiments/convergence-suite-v1.json");

pub fn spec_sha256() -> String {
    let normalized = SPEC.replace("\r\n", "\n");
    sha256_hex(normalized.as_bytes())
}

#[derive(Deserialize)]
pub struct Suite {
    pub suite_id: String,
    pub version: u32,
    pub defaults: Defaults,
    pub tasks: Vec<Task>,
}

#[derive(Clone, Deserialize, Serialize)]
pub struct Defaults {
    pub system_prompt: String,
    pub max_new_tokens: usize,
    pub context_limit_tokens: usize,
    pub seed: u64,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: Option<usize>,
    pub repetition_penalty: f64,
    pub stop_sequences: Vec<String>,
}

#[derive(Deserialize)]
pub struct Task {
    pub id: String,
    pub category: String,
    pub difficulty: String,
    pub prompt: String,
    pub automatic_checks: Vec<Check>,
    pub human_rubric: Vec<String>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Check {
    ExactNumeric {
        key: String,
        expected: i64,
    },
    NumericTolerance {
        key: String,
        expected: f64,
        tol: f64,
    },
    ValidJsonObjectWithKeys {
        keys: Vec<String>,
    },
    ValidJsonObjectWithExactKeys {
        keys: Vec<String>,
    },
    JsonArrayLen {
        key: String,
        len: usize,
    },
    JsonStringArrayEquals {
        key: String,
        values: Vec<String>,
    },
    JsonBoolEquals {
        key: String,
        expected: bool,
    },
    ContainsAll {
        values: Vec<String>,
    },
    ContainsAny {
        values: Vec<String>,
    },
    NotContains {
        values: Vec<String>,
    },
    BalancedBraces,
    BalancedEnvironments,
    WordCountMax {
        value: usize,
    },
    LineCountRange {
        min: usize,
        max: usize,
    },
    NoMarkdownFence,
    OrderedTokens {
        values: Vec<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckResult {
    pub kind: String,
    pub passed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Score {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw_file: Option<PathBuf>,
    pub difficulty: String,
    pub response_bytes: usize,
    pub response_sha256: String,
    pub reasoning_words_approx: usize,
    pub final_answer_words_approx: usize,
    pub unclosed_reasoning: bool,
    pub repetition_failure: bool,
    pub truncated: bool,
    pub checks: Vec<CheckResult>,
    pub passed_checks: usize,
    pub total_checks: usize,
    pub partial_diagnostic_score: f64,
    pub all_checks_passed: bool,
    pub complete_pass: bool,
    pub human_rubric: Vec<String>,
}

pub fn load() -> Result<Suite, String> {
    let suite: Suite = serde_json::from_str(SPEC)
        .map_err(|e| format!("invalid embedded CONVERGENCE specification: {e}"))?;
    if suite.suite_id != NAME || suite.version != 1 || suite.tasks.len() != 24 {
        return Err(format!(
            "corrupted CONVERGENCE suite: expected '{NAME}' v1 with 24 tasks, got '{}' v{} with {}",
            suite.suite_id,
            suite.version,
            suite.tasks.len()
        ));
    }
    Ok(suite)
}

/// Separate `<think>...</think>`, Gemma 4 `<|channel>thought...<channel|>`, or legacy `<|thought>...<thought|>` traces from the final answer.
/// An unclosed reasoning tag flags `unclosed_reasoning = true` with an empty final answer so
/// incomplete reasoning cannot pass final-answer checks.
pub fn split_reasoning_and_answer(raw: &str) -> (&str, &str, bool) {
    for (open, close) in [
        ("<|channel>thought\n", "<channel|>"),
        ("<|channel>thought", "<channel|>"),
        ("<think>", "</think>"),
        ("<|thought>", "<thought|>"),
    ] {
        if let Some(start) = raw.find(open) {
            let after_open = &raw[start + open.len()..];
            if let Some(end) = after_open.find(close) {
                let reasoning = after_open[..end].trim();
                let answer = after_open[end + close.len()..].trim();
                return (reasoning, answer, false);
            }
            return (after_open.trim(), "", true);
        }
    }
    ("", raw.trim(), false)
}

fn extract_json_object(answer: &str, strict_only: bool) -> Option<Value> {
    let trimmed = answer.trim();
    if let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
        return Some(v);
    }
    if strict_only {
        return None;
    }
    // Scan for balanced top-level `{ ... }` spans and parse the last valid JSON object.
    let bytes = trimmed.as_bytes();
    let mut best = None;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            let mut depth = 0usize;
            let mut in_str = false;
            let mut escape = false;
            for (rel_j, &b) in bytes[i..].iter().enumerate() {
                if in_str {
                    if escape {
                        escape = false;
                    } else if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_str = false;
                    }
                    continue;
                }
                match b {
                    b'"' => in_str = true,
                    b'{' => depth += 1,
                    b'}' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            let cand = &trimmed[i..=i + rel_j];
                            if let Ok(v @ Value::Object(_)) = serde_json::from_str::<Value>(cand) {
                                best = Some(v);
                            }
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
        i += 1;
    }
    best
}

pub fn has_repeated_3gram_loop(text: &str) -> bool {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.len() < 12 {
        return false;
    }
    let mut counts = BTreeMap::<(&str, &str, &str), usize>::new();
    for w in words.windows(3) {
        let entry = counts.entry((w[0], w[1], w[2])).or_insert(0);
        *entry += 1;
        if *entry >= 4 {
            return true;
        }
    }
    false
}

impl Check {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::ExactNumeric { .. } => "exact_numeric",
            Self::NumericTolerance { .. } => "numeric_tolerance",
            Self::ValidJsonObjectWithKeys { .. } => "valid_json_object_with_keys",
            Self::ValidJsonObjectWithExactKeys { .. } => "valid_json_object_with_exact_keys",
            Self::JsonArrayLen { .. } => "json_array_len",
            Self::JsonStringArrayEquals { .. } => "json_string_array_equals",
            Self::JsonBoolEquals { .. } => "json_bool_equals",
            Self::ContainsAll { .. } => "contains_all",
            Self::ContainsAny { .. } => "contains_any",
            Self::NotContains { .. } => "not_contains",
            Self::BalancedBraces => "balanced_braces",
            Self::BalancedEnvironments => "balanced_environments",
            Self::WordCountMax { .. } => "word_count_max",
            Self::LineCountRange { .. } => "line_count_range",
            Self::NoMarkdownFence => "no_markdown_fence",
            Self::OrderedTokens { .. } => "ordered_tokens",
        }
    }

    fn evaluate(
        &self,
        answer: &str,
        strict_json: Option<&Value>,
        lenient_json: Option<&Value>,
        structure: &Result<latex::Structure, &'static str>,
    ) -> CheckResult {
        let ok = |passed: bool, detail: Option<String>| CheckResult {
            kind: self.kind().into(),
            passed,
            detail,
        };
        match self {
            Self::ExactNumeric { key, expected } => {
                let got = lenient_json.and_then(|v| v.get(key)).and_then(|val| {
                    val.as_i64()
                        .or_else(|| val.as_f64().map(|f| f.round() as i64))
                });
                let passed = got == Some(*expected);
                ok(
                    passed,
                    (!passed).then(|| format!("key '{key}' expected {expected}, got {got:?}")),
                )
            }
            Self::NumericTolerance { key, expected, tol } => {
                let got = lenient_json
                    .and_then(|v| v.get(key))
                    .and_then(|val| val.as_f64());
                let passed = got.is_some_and(|x| x.is_finite() && (x - *expected).abs() <= *tol);
                ok(
                    passed,
                    (!passed)
                        .then(|| format!("key '{key}' expected {expected} +/- {tol}, got {got:?}")),
                )
            }
            Self::ValidJsonObjectWithKeys { keys } => {
                let passed = lenient_json
                    .and_then(Value::as_object)
                    .is_some_and(|obj| keys.iter().all(|k| obj.contains_key(k)));
                ok(
                    passed,
                    (!passed).then(|| format!("missing required JSON keys {keys:?}")),
                )
            }
            Self::ValidJsonObjectWithExactKeys { keys } => {
                let passed = strict_json.and_then(Value::as_object).is_some_and(|obj| {
                    obj.len() == keys.len() && keys.iter().all(|k| obj.contains_key(k))
                });
                ok(
                    passed,
                    (!passed).then(|| format!("expected exact strict JSON keys {keys:?}")),
                )
            }
            Self::JsonArrayLen { key, len } => {
                let actual = lenient_json
                    .and_then(|v| v.get(key))
                    .and_then(Value::as_array)
                    .map(Vec::len);
                let passed = actual == Some(*len);
                ok(
                    passed,
                    (!passed).then(|| format!("array '{key}' expected len {len}, got {actual:?}")),
                )
            }
            Self::JsonStringArrayEquals { key, values } => {
                let actual: Option<Vec<String>> = lenient_json
                    .and_then(|v| v.get(key))
                    .and_then(Value::as_array)
                    .and_then(|arr| {
                        arr.iter()
                            .map(|el| el.as_str().map(str::to_owned))
                            .collect()
                    });
                let passed = actual.as_ref() == Some(values);
                ok(
                    passed,
                    (!passed).then(|| format!("array '{key}' expected {values:?}, got {actual:?}")),
                )
            }
            Self::JsonBoolEquals { key, expected } => {
                let got = lenient_json
                    .and_then(|v| v.get(key))
                    .and_then(Value::as_bool);
                let passed = got == Some(*expected);
                ok(
                    passed,
                    (!passed).then(|| format!("bool '{key}' expected {expected}, got {got:?}")),
                )
            }
            Self::ContainsAll { values } => {
                let missing: Vec<&str> = values
                    .iter()
                    .filter(|v| !answer.contains(v.as_str()))
                    .map(String::as_str)
                    .collect();
                let passed = missing.is_empty();
                ok(
                    passed,
                    (!passed).then(|| format!("missing substrings {missing:?}")),
                )
            }
            Self::ContainsAny { values } => {
                let lower = answer.to_ascii_lowercase();
                let passed = values
                    .iter()
                    .any(|v| lower.contains(&v.to_ascii_lowercase()));
                ok(
                    passed,
                    (!passed).then(|| format!("expected at least one of {values:?}")),
                )
            }
            Self::NotContains { values } => {
                let found: Vec<&str> = values
                    .iter()
                    .filter(|v| answer.contains(v.as_str()))
                    .map(String::as_str)
                    .collect();
                let passed = found.is_empty();
                ok(
                    passed,
                    (!passed).then(|| format!("forbidden substrings present: {found:?}")),
                )
            }
            Self::BalancedBraces => {
                let passed = structure.as_ref().is_ok_and(|s| s.balanced_braces);
                ok(passed, (!passed).then(|| "unbalanced braces".into()))
            }
            Self::BalancedEnvironments => {
                let passed = structure.as_ref().is_ok_and(|s| s.balanced_environments);
                ok(
                    passed,
                    (!passed).then(|| "unbalanced LaTeX environments".into()),
                )
            }
            Self::WordCountMax { value } => {
                let count = answer.split_whitespace().count();
                let passed = count > 0 && count <= *value;
                ok(
                    passed,
                    (!passed).then(|| format!("word count {count} outside 1..={value}")),
                )
            }
            Self::LineCountRange { min, max } => {
                let count = answer.lines().filter(|l| !l.trim().is_empty()).count();
                let passed = count >= *min && count <= *max;
                ok(
                    passed,
                    (!passed)
                        .then(|| format!("non-empty line count {count} outside {min}..={max}")),
                )
            }
            Self::NoMarkdownFence => {
                let passed = !answer.contains("```");
                ok(
                    passed,
                    (!passed).then(|| "unexpected markdown code fence".into()),
                )
            }
            Self::OrderedTokens { values } => {
                let mut cursor = 0usize;
                let mut passed = !values.is_empty();
                for tok in values {
                    if let Some(pos) = answer[cursor..].find(tok.as_str()) {
                        cursor += pos + tok.len();
                    } else {
                        passed = false;
                        break;
                    }
                }
                ok(
                    passed,
                    (!passed).then(|| format!("ordered tokens {values:?} not matched in sequence")),
                )
            }
        }
    }
}

impl Task {
    pub fn filename(&self) -> String {
        format!("{}.txt", self.id)
    }

    pub fn score(&self, raw: &str, hit_token_cap: bool, raw_file: Option<PathBuf>) -> Score {
        let (reasoning, answer, unclosed_reasoning) = split_reasoning_and_answer(raw);
        let strict_json = extract_json_object(answer, true);
        let lenient_json = strict_json
            .as_ref()
            .cloned()
            .or_else(|| extract_json_object(answer, false));
        let structure = latex::structure(answer);
        let checks: Vec<CheckResult> = self
            .automatic_checks
            .iter()
            .map(|c| {
                c.evaluate(
                    answer,
                    strict_json.as_ref(),
                    lenient_json.as_ref(),
                    &structure,
                )
            })
            .collect();
        let passed_checks = checks.iter().filter(|c| c.passed).count();
        let total_checks = checks.len();
        let all_checks_passed = !checks.is_empty() && passed_checks == total_checks;
        let repetition_failure = has_repeated_3gram_loop(raw);
        let truncated = unclosed_reasoning || (hit_token_cap && !all_checks_passed);
        let complete_pass = all_checks_passed && !repetition_failure && !truncated;
        let partial_diagnostic_score = if total_checks > 0 {
            passed_checks as f64 / total_checks as f64
        } else {
            0.0
        };

        Score {
            raw_file,
            difficulty: self.difficulty.clone(),
            response_bytes: raw.len(),
            response_sha256: sha256_hex(raw.as_bytes()),
            reasoning_words_approx: reasoning.split_whitespace().count(),
            final_answer_words_approx: answer.split_whitespace().count(),
            unclosed_reasoning,
            repetition_failure,
            truncated,
            checks,
            passed_checks,
            total_checks,
            partial_diagnostic_score,
            all_checks_passed,
            complete_pass,
            human_rubric: self.human_rubric.clone(),
        }
    }

    pub fn persist_then_score(
        &self,
        dir: &Path,
        raw: &str,
        hit_token_cap: bool,
    ) -> Result<Score, String> {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let path = dir.join(self.filename());
        let mut f =
            File::create_new(&path).map_err(|e| format!("create {}: {e}", path.display()))?;
        f.write_all(raw.as_bytes())
            .and_then(|()| f.sync_all())
            .map_err(|e| format!("save {}: {e}", path.display()))?;
        Ok(self.score(raw, hit_token_cap, Some(path)))
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct CheckSummaryCount {
    pub passed: usize,
    pub failed: usize,
}

pub fn by_check<'a>(
    scores: impl Iterator<Item = &'a Score>,
) -> BTreeMap<String, CheckSummaryCount> {
    let mut counts = BTreeMap::<String, CheckSummaryCount>::new();
    for score in scores {
        for c in &score.checks {
            let entry = counts.entry(c.kind.clone()).or_default();
            if c.passed {
                entry.passed += 1;
            } else {
                entry.failed += 1;
            }
        }
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convergence_suite_has_24_frozen_tasks_across_8_categories() {
        assert_eq!(
            spec_sha256(),
            "9a8b5978be127edaff15c19bc8c1221912bc6481f05cac798bdf420e9af98bea"
        );
        let suite = load().unwrap();
        assert_eq!(suite.suite_id, NAME);
        assert_eq!(suite.version, 1);
        assert_eq!(suite.tasks.len(), 24);
        assert_eq!(suite.defaults.temperature, 0.0);

        let mut cats = BTreeMap::<String, usize>::new();
        for (idx, t) in suite.tasks.iter().enumerate() {
            assert_eq!(t.id, format!("CONV-{:02}", idx + 1));
            assert!(!t.prompt.trim().is_empty());
            assert!(!t.automatic_checks.is_empty());
            assert!(!t.human_rubric.is_empty());
            *cats.entry(t.category.clone()).or_insert(0) += 1;
            let empty_score = t.score("", false, None);
            assert!(
                !empty_score.complete_pass,
                "{} empty output must fail",
                t.id
            );
        }
        assert_eq!(
            cats.len(),
            8,
            "expected 8 distinct categories, got {cats:?}"
        );
        for (cat, count) in &cats {
            assert_eq!(*count, 3, "category {cat} must contain exactly 3 tasks");
        }
        eprintln!("convergence-suite-v1 frozen spec_sha256={}", spec_sha256());
    }

    #[test]
    fn positive_incorrect_incomplete_and_repetitive_fixtures_score_strictly() {
        let suite = load().unwrap();
        let positives: [&str; 24] = [
            // CONV-01..03
            r#"{"total_requests": 91800, "peak_percent": 47.1}"#,
            r#"{"x": 5, "y": 2, "z": 23}"#,
            r#"{"net_rate_m3_per_min": 0.4, "minutes_to_full": 94.25}"#,
            // CONV-04..06
            r#"{"min_coins": 3, "coins": [5, 5, 1]}"#,
            r#"{"distance": 11, "path": ["A", "C", "B", "D", "E"]}"#,
            "fn lower_bound(nums: &[i32], target: i32) -> usize { let (mut lo, mut hi) = (0usize, nums.len()); while lo < hi { let mid = lo + (hi - lo) / 2; if nums[mid] < target { lo = mid + 1; } else { hi = mid; } } lo }",
            // CONV-07..09
            r#"{"thermal_kj": 1780, "electric_kwh": 0.1879}"#,
            r#"{"wire_mbps": 17.92, "utilization_percent": 1.792}"#,
            r#"{"weight_gib": 2.648, "total_vram_gib": 2.898, "run_cost_usd": 18.0}"#,
            // CONV-10..12
            r#"{"alpha_quota": "96GB", "beta_status": "draining", "primary_node": "alpha"}"#,
            r#"{"lab_north_grams": 825}"#,
            r#"{"r1_days": 365, "r2_days": 7}"#,
            // CONV-13..15
            r#"{"flawed_value": 50, "reason": "Harmonic mean weighted by equal distance/time", "correct_speed_kmh": 48}"#,
            r#"{"defects": ["out[i-1] underflows at i=0", "i<=N overflows out of bounds"], "fixed_output": [2, 7, 10, 11]}"#,
            r#"{"kinetic_energy_latex": "\\frac{1}{2} m v^2", "determinant_expr": "ad - bc"}"#,
            // CONV-16..18
            "\\begin{align*}\n[c] &= \\text{kg}/\\text{s} \\\\\n\\omega_0 &= \\sqrt{k/m} \\; [\\text{rad/s}]\n\\end{align*}",
            "<think>Evaluating calibration data leakage against benchmark evaluation prompts.</think>\nCalibration data is not disjoint from test prompts: {\"leakage_present\": true, \"generalization_proven\": false}",
            "\\begin{tabular}{llll}\nINT3 & 3.38 bpp & 8/12 & 48.2 tok/s \\\\\nQMR-225 & 2.26 bpp & 6/12 & not measured \\\\\n\\end{tabular}",
            // CONV-19..21
            r#"{"protocol":"CONVERGENCE-1","stages":["ingest","quantize","verify"],"max_retries":2,"strict_mode":true}"#,
            "STEP1: Calibration measures column sensitivity under real activations.\nSTEP2: Extreme outliers inflate uniform quantization range.\nSTEP3: Block Hadamard rotation smooths outliers before rounding.",
            "PRIMES=[23,19,17,13,11]\nSUM=83",
            // CONV-22..24
            r#"{"valid": false, "violated_rule": 1}"#,
            r#"{"contradicting_pair": ["S2", "S3"], "explanation": "Layer 0 cannot both be dense and execute 8 experts."}"#,
            r#"{"order": ["S", "P", "Q", "R"], "claim_status": "contradiction"}"#,
        ];

        for (task, fixture) in suite.tasks.iter().zip(positives) {
            let s = task.score(fixture, false, None);
            assert!(
                s.complete_pass,
                "{} positive fixture failed: {:?}",
                task.id, s.checks
            );
            assert_eq!(s.partial_diagnostic_score, 1.0);
        }

        // Verify reasoning separation & negative controls:
        // 1. Incorrect math answer fails even with long reasoning trace.
        let wrong_math = "<think>3x+2y=19 so x=5,y=2,z=23 wait let me guess x=4</think>{\"x\": 4, \"y\": 2, \"z\": 14}";
        let s_wrong = suite.tasks[1].score(wrong_math, false, None);
        assert!(!s_wrong.complete_pass && s_wrong.reasoning_words_approx > 0);
        assert!(s_wrong.partial_diagnostic_score < 1.0 && s_wrong.partial_diagnostic_score > 0.0);

        // 2. Unclosed reasoning tag with correct JSON inside reasoning must fail as truncated.
        let truncated_think =
            "<|thought>The answer is {\"total_requests\": 91800, \"peak_percent\": 47.1}";
        let s_trunc = suite.tasks[0].score(truncated_think, true, None);
        assert!(s_trunc.unclosed_reasoning && s_trunc.truncated && !s_trunc.complete_pass);

        // 2b. Upstream Gemma 4 channel reasoning separation and unclosed channel truncation.
        let gemma_complete =
            "<|channel>thought\nCompute carefully.\n<channel|>{\"x\": 7, \"y\": -1, \"z\": 24}";
        let (g_reason, g_ans, g_unclosed) = split_reasoning_and_answer(gemma_complete);
        assert!(!g_unclosed);
        assert_eq!(g_reason, "Compute carefully.");
        assert_eq!(g_ans, "{\"x\": 7, \"y\": -1, \"z\": 24}");
        let gemma_trunc =
            "<|channel>thought\nStill thinking {\"total_requests\": 91800, \"peak_percent\": 47.1}";
        let s_gemma_trunc = suite.tasks[0].score(gemma_trunc, true, None);
        assert!(
            s_gemma_trunc.unclosed_reasoning
                && s_gemma_trunc.truncated
                && !s_gemma_trunc.complete_pass
        );

        // 3. Adversarial repetition loop fails complete_pass even if final answer contains tokens.
        let rep = format!(
            "wait wait wait wait wait wait wait wait wait wait wait wait wait {}",
            positives[0]
        );
        let s_rep = suite.tasks[0].score(&rep, false, None);
        assert!(s_rep.repetition_failure && !s_rep.complete_pass);

        // 4. Extra JSON key violates strict schema on CONV-19.
        let extra_key = r#"{"protocol":"CONVERGENCE-1","stages":["ingest","quantize","verify"],"max_retries":2,"strict_mode":true,"extra":1}"#;
        let s_extra = suite.tasks[18].score(extra_key, false, None);
        assert!(!s_extra.complete_pass);
    }
}
