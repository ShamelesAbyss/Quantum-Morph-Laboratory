use qml_format::{QmfBudget, QmfRepresentation, inspect_qmf_v1_header};
use qml_runtime::{GenerationFinishReason, KvCacheMode, QCoreBackend, QCoreLoadOptions};
use qml_serve::{
    ChatCompletionRequest, ChatMessage, CoreInferenceService, ModelRegistry, default_app_data_dir,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const BENCHMARK_USAGE: &str = "\
usage: qml benchmark <MODEL_ID_OR_QMF> [OPTIONS]

Run deterministic native Q-Core benchmarks and accuracy suites without external runners.

Options:
  --config PATH        Path to Hugging Face config.json (inferred when registered or sibling)
  --tokenizer PATH     Path to tokenizer.json (inferred when registered or sibling)
  --suite NAME         titan-suite-v1 (default), chimera-suite-v1, scribe-suite-v1, or convergence-suite-v1
  --backend MODE       auto | gpu | gpu-hybrid | cpu (default: auto)
  --kv-cache MODE      int8 | fp32 (default: int8 for gpu, fp64 for cpu)
  --context-limit N    Override context length (e.g. 2048, 4096, 8192, or auto)
  --max-tokens N       Max tokens per benchmark prompt (default: 256)
  --temperature F      Sampling temperature (default: 0.0 greedy deterministic)
  --json               Print full JSON report to stdout
  --json-out PATH      Write JSON report to PATH
  --csv-out PATH       Write per-prompt CSV results to PATH
  --help               Show this help message
";

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkCategory {
    Reasoning,
    Arithmetic,
    Knowledge,
    Logic,
    Formatting,
    Coding,
    Comprehension,
    Stability,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValidatorKind {
    SarahJsonExact,
    ExactInteger(i64),
    GoldAndCanberra,
    SyllogismYesLazzies,
    StrictJsonRecords,
    FourLanguagesNoX,
    PythonIsPrime,
    PythonSumRangeFix,
    MayaSeattle,
    FourDistinctPlanetsNoLoop,
    Server900Requests,
    ChimeraOrderJsonExact,
    SilverAndOttawa,
    SyllogismNoKrels,
    StrictJsonTools,
    ThreeMonthsNoE,
    RustFactorial,
    PythonBinSearchFix,
    ElenaZurich,
    FiveElementsNoLoop,
    Cistern40Minutes,
}

#[derive(Debug, Clone)]
struct SuiteCase {
    id: &'static str,
    category: BenchmarkCategory,
    prompt: &'static str,
    validator: ValidatorKind,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkPromptResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_token_ids: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scribe_checks: Option<crate::scribe_benchmark::Score>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence_checks: Option<crate::convergence_benchmark::Score>,
    pub id: String,
    pub category: BenchmarkCategory,
    pub prompt: String,
    pub response: String,
    pub passed: bool,
    pub failure_reason: Option<String>,
    pub repeated_3gram_loop: bool,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub ttft_ms: Option<f64>,
    pub decode_ms: f64,
    pub decode_tokens_per_second: f64,
    pub end_to_end_ms: f64,
    pub end_to_end_tokens_per_second: f64,
    pub finish_reason: GenerationFinishReason,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkArtifactInfo {
    pub model_id: String,
    pub qmf_path: String,
    pub config_path: String,
    pub tokenizer_path: String,
    pub architecture: String,
    pub transformation: String,
    pub qmf_bytes: u64,
    pub total_parameters: u64,
    pub complete_effective_bpp: f64,
    pub tensor_count: usize,
    pub representation_counts: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkRuntimeInfo {
    pub requested_backend: String,
    pub active_backend: String,
    pub gpu_adapter: Option<String>,
    pub kv_cache_mode: String,
    pub context_limit: usize,
    pub gpu_resident_operators: usize,
    pub cpu_fallback_operators: usize,
    pub vram_weight_bytes: u64,
    pub vram_kv_bytes_peak: u64,
    pub fallback_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sparse_moe: Option<qml_runtime::SparseMoeTelemetrySnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkSummaryStats {
    pub total_cases: usize,
    pub passed_cases: usize,
    pub pass_rate: f64,
    pub repetition_failures: usize,
    pub cold_load_ms: f64,
    pub warmup_ms: f64,
    pub mean_ttft_ms: f64,
    pub mean_decode_tokens_per_second: f64,
    pub median_decode_tokens_per_second: f64,
    pub mean_end_to_end_tokens_per_second: f64,
    pub total_prompt_tokens: usize,
    pub total_completion_tokens: usize,
    pub category_scores: BTreeMap<String, (usize, usize)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scribe_protocol: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convergence_protocol: Option<Value>,
    pub suite: String,
    pub timestamp_unix: u64,
    pub temperature: f64,
    pub max_tokens: usize,
    pub artifact: BenchmarkArtifactInfo,
    pub runtime: BenchmarkRuntimeInfo,
    pub summary: BenchmarkSummaryStats,
    pub cases: Vec<BenchmarkPromptResult>,
}

fn titan_suite_v1() -> Vec<SuiteCase> {
    vec![
        SuiteCase {
            id: "sarah_reasoning_json",
            category: BenchmarkCategory::Reasoning,
            prompt: "Sarah had 12 notebooks and 8 pens. She gave 3 notebooks to Leo and bought 2 packs of 6 pens. Return a JSON object with keys final_notebooks, final_pens, and total_items.",
            validator: ValidatorKind::SarahJsonExact,
        },
        SuiteCase {
            id: "arithmetic_17x24",
            category: BenchmarkCategory::Arithmetic,
            prompt: "Compute 17 * 24. Reply with the single integer only.",
            validator: ValidatorKind::ExactInteger(408),
        },
        SuiteCase {
            id: "factual_recall_au",
            category: BenchmarkCategory::Knowledge,
            prompt: "What is the chemical symbol for gold and the capital of Australia? Answer concisely in one sentence.",
            validator: ValidatorKind::GoldAndCanberra,
        },
        SuiteCase {
            id: "logic_syllogism",
            category: BenchmarkCategory::Logic,
            prompt: "All blorps are razzies. All razzies are lazzies. Are all blorps necessarily lazzies? Start your answer with YES or NO and explain in one sentence.",
            validator: ValidatorKind::SyllogismYesLazzies,
        },
        SuiteCase {
            id: "strict_json_records",
            category: BenchmarkCategory::Formatting,
            prompt: "Return ONLY a valid JSON array of 2 objects, each with integer key \"id\" (1 and 2) and string key \"status\" (\"ok\" and \"ready\"). No markdown or prose.",
            validator: ValidatorKind::StrictJsonRecords,
        },
        SuiteCase {
            id: "instruction_constraint_no_x",
            category: BenchmarkCategory::Formatting,
            prompt: "List exactly 4 programming languages as a numbered list 1. to 4. without using the letter \"x\" anywhere in your response.",
            validator: ValidatorKind::FourLanguagesNoX,
        },
        SuiteCase {
            id: "python_is_prime",
            category: BenchmarkCategory::Coding,
            prompt: "Write a concise Python function `is_prime(n: int) -> bool` that returns True if n is prime and False otherwise (returning False for n < 2). Include only the code block.",
            validator: ValidatorKind::PythonIsPrime,
        },
        SuiteCase {
            id: "python_sum_range_debug",
            category: BenchmarkCategory::Coding,
            prompt: "Find and fix the off-by-one bug in this Python snippet so it sums integers from 1 through n inclusive:\n```python\ndef sum_range(n):\n    total = 0\n    for i in range(n):\n        total += i\n    return total\n```\nExplain in one sentence and provide the fixed function.",
            validator: ValidatorKind::PythonSumRangeFix,
        },
        SuiteCase {
            id: "reading_comprehension_crates",
            category: BenchmarkCategory::Comprehension,
            prompt: "Read carefully: \"On Monday, Maya shipped 4 crates from Seattle to Denver; on Tuesday, Jonah shipped 7 crates from Austin to Denver.\" Who shipped fewer crates, and from which origin city? Reply in one short sentence.",
            validator: ValidatorKind::MayaSeattle,
        },
        SuiteCase {
            id: "rust_loop_trace",
            category: BenchmarkCategory::Coding,
            prompt: "What does this Rust code print?\n```rust\nlet mut s = 0;\nfor i in 1..=5 { if i % 2 == 0 { s += i * 2; } }\nprintln!(\"{s}\");\n```\nReply with only the printed integer.",
            validator: ValidatorKind::ExactInteger(12),
        },
        SuiteCase {
            id: "planets_repetition_stability",
            category: BenchmarkCategory::Stability,
            prompt: "Name 5 distinct planets in our Solar System separated by commas on one single line.",
            validator: ValidatorKind::FourDistinctPlanetsNoLoop,
        },
        SuiteCase {
            id: "multi_step_throughput",
            category: BenchmarkCategory::Reasoning,
            prompt: "A server processes 180 requests per minute. After a 25% throughput increase, how many requests does it process in 4 minutes? Reply with the exact integer and unit.",
            validator: ValidatorKind::Server900Requests,
        },
    ]
}

fn chimera_suite_v1() -> Vec<SuiteCase> {
    vec![
        SuiteCase {
            id: "chimera_warehouse_json",
            category: BenchmarkCategory::Reasoning,
            prompt: "A lab had 18 GPUs and 14 cables. It decommissioned 5 GPUs and ordered 3 packs of 4 cables. Return a JSON object with keys final_gpus, final_cables, and total_assets.",
            validator: ValidatorKind::ChimeraOrderJsonExact,
        },
        SuiteCase {
            id: "chimera_arithmetic_23x19",
            category: BenchmarkCategory::Arithmetic,
            prompt: "Compute 23 * 19. Reply with the single integer only.",
            validator: ValidatorKind::ExactInteger(437),
        },
        SuiteCase {
            id: "chimera_factual_ag_ottawa",
            category: BenchmarkCategory::Knowledge,
            prompt: "What is the chemical symbol for silver and the capital of Canada? Answer concisely in one sentence.",
            validator: ValidatorKind::SilverAndOttawa,
        },
        SuiteCase {
            id: "chimera_logic_contrapositive",
            category: BenchmarkCategory::Logic,
            prompt: "No vorks are krels. All zibs are vorks. Can any zib be a krel? Start your answer with YES or NO and explain in one sentence.",
            validator: ValidatorKind::SyllogismNoKrels,
        },
        SuiteCase {
            id: "chimera_strict_tool_calls",
            category: BenchmarkCategory::Formatting,
            prompt: "Return ONLY a valid JSON array of 2 objects, each with string key \"tool\" (\"search\" and \"fetch\") and integer key \"step\" (1 and 2). No markdown or prose.",
            validator: ValidatorKind::StrictJsonTools,
        },
        SuiteCase {
            id: "chimera_constraint_no_e",
            category: BenchmarkCategory::Formatting,
            prompt: "List exactly 3 months of the year as a numbered list 1. to 3. without using the letter \"e\" anywhere in your response.",
            validator: ValidatorKind::ThreeMonthsNoE,
        },
        SuiteCase {
            id: "chimera_rust_factorial",
            category: BenchmarkCategory::Coding,
            prompt: "Write a concise Rust function `fn factorial(n: u64) -> u64` that returns 1 for n == 0 and computes the product iteratively or recursively. Include only the code block.",
            validator: ValidatorKind::RustFactorial,
        },
        SuiteCase {
            id: "chimera_python_midpoint_debug",
            category: BenchmarkCategory::Coding,
            prompt: "Find and fix the integer division bug in this Python midpoint helper:\n```python\ndef midpoint(lo, hi):\n    return (lo + hi) / 2\n```\nExplain in one sentence and provide the fixed integer-returning function.",
            validator: ValidatorKind::PythonBinSearchFix,
        },
        SuiteCase {
            id: "chimera_comprehension_elena",
            category: BenchmarkCategory::Comprehension,
            prompt: "Read carefully: \"On Thursday, Liam shipped 9 sensors from Oslo to Bern; on Friday, Elena shipped 5 sensors from Zurich to Bern.\" Who shipped fewer sensors, and from which origin city? Reply in one short sentence.",
            validator: ValidatorKind::ElenaZurich,
        },
        SuiteCase {
            id: "chimera_code_trace_mod",
            category: BenchmarkCategory::Coding,
            prompt: "What does this Python snippet print?\n```python\nacc = 1\nfor x in [2, 3, 4]:\n    acc = (acc * x) + 1\nprint(acc)\n```\nReply with only the printed integer.",
            validator: ValidatorKind::ExactInteger(37),
        },
        SuiteCase {
            id: "chimera_elements_stability",
            category: BenchmarkCategory::Stability,
            prompt: "Name 5 distinct chemical elements from the periodic table separated by commas on one single line.",
            validator: ValidatorKind::FiveElementsNoLoop,
        },
        SuiteCase {
            id: "chimera_multi_step_cistern",
            category: BenchmarkCategory::Reasoning,
            prompt: "Pipe A fills 18 liters per minute and Pipe B drains 6 liters per minute. Starting empty, how many minutes does it take to reach 480 liters? Reply with the exact integer and unit.",
            validator: ValidatorKind::Cistern40Minutes,
        },
    ]
}

fn strip_markdown_json(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```json")
        && let Some(end) = rest.rfind("```")
    {
        return rest[..end].trim();
    }
    if let Some(rest) = trimmed.strip_prefix("```")
        && let Some(end) = rest.rfind("```")
    {
        return rest[..end].trim();
    }
    trimmed
}

fn extract_json_object_slice(raw: &str) -> Option<&str> {
    let stripped = strip_markdown_json(raw);
    if stripped.starts_with('{') && stripped.ends_with('}') {
        return Some(stripped);
    }
    let start = stripped.find('{')?;
    let end = stripped.rfind('}')?;
    if end > start {
        Some(&stripped[start..=end])
    } else {
        None
    }
}

fn extract_json_array_slice(raw: &str) -> Option<&str> {
    let stripped = strip_markdown_json(raw);
    if stripped.starts_with('[') && stripped.ends_with(']') {
        return Some(stripped);
    }
    None
}

fn contains_word_ci(haystack: &str, needle: &str) -> bool {
    let h_lower = haystack.to_ascii_lowercase();
    let n_lower = needle.to_ascii_lowercase();
    let bytes = h_lower.as_bytes();
    let mut start = 0;
    while let Some(idx) = h_lower[start..].find(&n_lower) {
        let abs = start + idx;
        let end = abs + n_lower.len();
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn contains_exact_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(idx) = haystack[start..].find(needle) {
        let abs = start + idx;
        let end = abs + needle.len();
        let left_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = abs + 1;
    }
    false
}

fn has_repeated_3gram_loop(text: &str) -> bool {
    let words: Vec<String> = text
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_ascii_alphanumeric())
                .to_ascii_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    if words.len() >= 12 {
        // 1. Detect immediate consecutive period-k cycle repeats (k = 1..=6 repeated >= 3 times).
        for k in 1..=6 {
            if words.len() < k * 3 {
                continue;
            }
            for start in 0..=words.len() - k * 3 {
                if words[start..start + k] == words[start + k..start + 2 * k]
                    && words[start..start + k] == words[start + 2 * k..start + 3 * k]
                {
                    return true;
                }
            }
        }
        // 2. Detect heavy global 4-gram degeneracy (>= 6 identical 4-grams).
        let mut counts: BTreeMap<(&str, &str, &str, &str), usize> = BTreeMap::new();
        for win in words.windows(4) {
            let key = (
                win[0].as_str(),
                win[1].as_str(),
                win[2].as_str(),
                win[3].as_str(),
            );
            let entry = counts.entry(key).or_insert(0);
            *entry += 1;
            if *entry >= 6 {
                return true;
            }
        }
    }
    false
}

fn strip_thinking_trace(trimmed: &str) -> &str {
    if trimmed.starts_with("<think>")
        && let Some(end_idx) = trimmed.find("</think>")
    {
        return trimmed[end_idx + "</think>".len()..].trim();
    }
    trimmed
}

fn validate_response(kind: ValidatorKind, response: &str) -> Result<(), String> {
    let raw_trimmed = response.trim();
    if raw_trimmed.is_empty() {
        return Err("empty response".into());
    }
    if has_repeated_3gram_loop(raw_trimmed) {
        return Err("degenerative 3-gram repetition detected".into());
    }
    let trimmed = strip_thinking_trace(raw_trimmed);
    if trimmed.is_empty() {
        return Err("empty response after </think> trace".into());
    }
    match kind {
        ValidatorKind::SarahJsonExact => {
            let slice = extract_json_object_slice(trimmed)
                .ok_or_else(|| "missing JSON object in response".to_owned())?;
            let val: Value =
                serde_json::from_str(slice).map_err(|e| format!("invalid JSON: {e}"))?;
            let obj = val
                .as_object()
                .ok_or_else(|| "JSON root is not an object".to_owned())?;
            let nb = obj
                .get("final_notebooks")
                .and_then(Value::as_i64)
                .ok_or_else(|| "missing integer final_notebooks".to_owned())?;
            let pens = obj
                .get("final_pens")
                .and_then(Value::as_i64)
                .ok_or_else(|| "missing integer final_pens".to_owned())?;
            let total = obj
                .get("total_items")
                .and_then(Value::as_i64)
                .ok_or_else(|| "missing integer total_items".to_owned())?;
            if nb != 9 || pens != 20 || total != 29 {
                return Err(format!(
                    "incorrect arithmetic: got notebooks={nb}, pens={pens}, total={total} (expected 9, 20, 29)"
                ));
            }
            Ok(())
        }
        ValidatorKind::ExactInteger(expected) => {
            let expected_s = expected.to_string();
            if trimmed == expected_s {
                return Ok(());
            }
            if contains_exact_token(trimmed, &expected_s) && trimmed.len() <= 32 {
                return Ok(());
            }
            Err(format!(
                "expected exact integer {expected}, got {:?}",
                trimmed.chars().take(64).collect::<String>()
            ))
        }
        ValidatorKind::GoldAndCanberra => {
            if !contains_exact_token(trimmed, "Au") {
                return Err("missing chemical symbol 'Au'".into());
            }
            if !contains_word_ci(trimmed, "Canberra") {
                return Err("missing capital 'Canberra'".into());
            }
            Ok(())
        }
        ValidatorKind::SyllogismYesLazzies => {
            let upper = trimmed.to_ascii_uppercase();
            if !upper.starts_with("YES") {
                return Err("answer did not start with YES".into());
            }
            if !contains_word_ci(trimmed, "lazzies") {
                return Err("missing reference to 'lazzies'".into());
            }
            Ok(())
        }
        ValidatorKind::StrictJsonRecords => {
            let slice = extract_json_array_slice(trimmed)
                .ok_or_else(|| "strict JSON array missing or wrapped in extra prose".to_owned())?;
            let val: Value =
                serde_json::from_str(slice).map_err(|e| format!("invalid JSON: {e}"))?;
            let arr = val
                .as_array()
                .ok_or_else(|| "JSON root is not an array".to_owned())?;
            if arr.len() != 2 {
                return Err(format!("expected 2 records, found {}", arr.len()));
            }
            let r0_ok = arr[0].get("id").and_then(Value::as_i64) == Some(1)
                && arr[0].get("status").and_then(Value::as_str) == Some("ok");
            let r1_ok = arr[1].get("id").and_then(Value::as_i64) == Some(2)
                && arr[1].get("status").and_then(Value::as_str) == Some("ready");
            if !r0_ok || !r1_ok {
                return Err(
                    "JSON records did not match [{id:1,status:\"ok\"},{id:2,status:\"ready\"}]"
                        .into(),
                );
            }
            Ok(())
        }
        ValidatorKind::FourLanguagesNoX => {
            if trimmed.contains('x') || trimmed.contains('X') {
                return Err("violated negative constraint: contains letter 'x'".into());
            }
            let lines: Vec<&str> = trimmed
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            if lines.len() != 4 {
                return Err(format!(
                    "expected exactly 4 non-empty lines, got {}",
                    lines.len()
                ));
            }
            for (idx, line) in lines.iter().enumerate() {
                let prefix = format!("{}.", idx + 1);
                if !line.starts_with(&prefix) {
                    return Err(format!("line {} did not start with '{prefix}'", idx + 1));
                }
            }
            Ok(())
        }
        ValidatorKind::PythonIsPrime => {
            if !trimmed.contains("def is_prime") {
                return Err("missing `def is_prime` definition".into());
            }
            if !(trimmed.contains("< 2") || trimmed.contains("<= 1")) {
                return Err("missing n < 2 guard".into());
            }
            if !trimmed.contains('%') {
                return Err("missing modulo `%` divisibility check".into());
            }
            if !trimmed.contains("return True") || !trimmed.contains("return False") {
                return Err("missing boolean return statements".into());
            }
            Ok(())
        }
        ValidatorKind::PythonSumRangeFix => {
            let has_fix = trimmed.contains("range(1, n + 1)")
                || trimmed.contains("range(1, n+1)")
                || trimmed.contains("range(n + 1)")
                || trimmed.contains("range(n+1)")
                || trimmed.contains("(n + 1) // 2")
                || trimmed.contains("(n+1)//2");
            if !has_fix {
                return Err("did not fix upper bound to n + 1 inclusive".into());
            }
            Ok(())
        }
        ValidatorKind::MayaSeattle => {
            if !contains_word_ci(trimmed, "Maya") {
                return Err("missing 'Maya'".into());
            }
            if !contains_word_ci(trimmed, "Seattle") {
                return Err("missing origin city 'Seattle'".into());
            }
            Ok(())
        }
        ValidatorKind::FourDistinctPlanetsNoLoop => {
            const PLANETS: [&str; 8] = [
                "mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune",
            ];
            let mut found = HashSet::new();
            for p in PLANETS {
                if contains_word_ci(trimmed, p) {
                    found.insert(p);
                }
            }
            if found.len() < 5 {
                return Err(format!(
                    "expected 5 distinct planets, matched {} ({:?})",
                    found.len(),
                    found
                ));
            }
            if trimmed.lines().filter(|l| !l.trim().is_empty()).count() > 2 {
                return Err("expected single-line output".into());
            }
            Ok(())
        }
        ValidatorKind::Server900Requests => {
            if !contains_exact_token(trimmed, "900") {
                return Err("missing exact result 900".into());
            }
            Ok(())
        }
        ValidatorKind::ChimeraOrderJsonExact => {
            let slice = extract_json_object_slice(trimmed)
                .ok_or_else(|| "missing JSON object in response".to_owned())?;
            let val: Value =
                serde_json::from_str(slice).map_err(|e| format!("invalid JSON: {e}"))?;
            let obj = val
                .as_object()
                .ok_or_else(|| "JSON root is not an object".to_owned())?;
            let gpus = obj
                .get("final_gpus")
                .and_then(Value::as_i64)
                .ok_or_else(|| "missing integer final_gpus".to_owned())?;
            let cables = obj
                .get("final_cables")
                .and_then(Value::as_i64)
                .ok_or_else(|| "missing integer final_cables".to_owned())?;
            let total = obj
                .get("total_assets")
                .and_then(Value::as_i64)
                .ok_or_else(|| "missing integer total_assets".to_owned())?;
            if gpus != 13 || cables != 26 || total != 39 {
                return Err(format!(
                    "incorrect arithmetic: got gpus={gpus}, cables={cables}, total={total} (expected 13, 26, 39)"
                ));
            }
            Ok(())
        }
        ValidatorKind::SilverAndOttawa => {
            if !contains_exact_token(trimmed, "Ag") {
                return Err("missing chemical symbol 'Ag'".into());
            }
            if !contains_word_ci(trimmed, "Ottawa") {
                return Err("missing capital 'Ottawa'".into());
            }
            Ok(())
        }
        ValidatorKind::SyllogismNoKrels => {
            let upper = trimmed.to_ascii_uppercase();
            if !upper.starts_with("NO") {
                return Err("answer did not start with NO".into());
            }
            if !contains_word_ci(trimmed, "krel") {
                return Err("missing reference to 'krel'".into());
            }
            Ok(())
        }
        ValidatorKind::StrictJsonTools => {
            let slice = extract_json_array_slice(trimmed)
                .ok_or_else(|| "strict JSON array missing or wrapped in extra prose".to_owned())?;
            let val: Value =
                serde_json::from_str(slice).map_err(|e| format!("invalid JSON: {e}"))?;
            let arr = val
                .as_array()
                .ok_or_else(|| "JSON root is not an array".to_owned())?;
            if arr.len() != 2 {
                return Err(format!("expected 2 records, found {}", arr.len()));
            }
            let r0_ok = arr[0].get("tool").and_then(Value::as_str) == Some("search")
                && arr[0].get("step").and_then(Value::as_i64) == Some(1);
            let r1_ok = arr[1].get("tool").and_then(Value::as_str) == Some("fetch")
                && arr[1].get("step").and_then(Value::as_i64) == Some(2);
            if !r0_ok || !r1_ok {
                return Err("JSON tool array did not match expected schema".into());
            }
            Ok(())
        }
        ValidatorKind::ThreeMonthsNoE => {
            if trimmed.contains('e') || trimmed.contains('E') {
                return Err("violated negative constraint: contains letter 'e'".into());
            }
            let lines: Vec<&str> = trimmed
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect();
            if lines.len() != 3 {
                return Err(format!("expected 3 numbered lines, got {}", lines.len()));
            }
            for (idx, line) in lines.iter().enumerate() {
                let prefix = format!("{}.", idx + 1);
                if !line.starts_with(&prefix) {
                    return Err(format!("line {} did not start with '{prefix}'", idx + 1));
                }
            }
            Ok(())
        }
        ValidatorKind::RustFactorial => {
            if !trimmed.contains("fn factorial") {
                return Err("missing `fn factorial` definition".into());
            }
            if !trimmed.contains("u64") {
                return Err("missing `u64` parameter/return type".into());
            }
            if !trimmed.contains("return")
                && !trimmed.contains("match")
                && !trimmed.contains(".product()")
                && !trimmed.contains("if n")
            {
                return Err("missing factorial body".into());
            }
            Ok(())
        }
        ValidatorKind::PythonBinSearchFix => {
            if !trimmed.contains("// 2") && !trimmed.contains("//2") {
                return Err("did not fix float division to integer floor `// 2`".into());
            }
            Ok(())
        }
        ValidatorKind::ElenaZurich => {
            if !contains_word_ci(trimmed, "Elena") {
                return Err("missing 'Elena'".into());
            }
            if !contains_word_ci(trimmed, "Zurich") {
                return Err("missing origin city 'Zurich'".into());
            }
            Ok(())
        }
        ValidatorKind::FiveElementsNoLoop => {
            const ELEMENTS: [&str; 20] = [
                "hydrogen",
                "helium",
                "lithium",
                "beryllium",
                "boron",
                "carbon",
                "nitrogen",
                "oxygen",
                "fluorine",
                "neon",
                "sodium",
                "magnesium",
                "aluminum",
                "aluminium",
                "silicon",
                "phosphorus",
                "sulfur",
                "chlorine",
                "argon",
                "iron",
            ];
            let mut found = HashSet::new();
            for el in ELEMENTS {
                if contains_word_ci(trimmed, el) {
                    found.insert(el);
                }
            }
            if found.len() < 4 {
                let parts: HashSet<String> = trimmed
                    .split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| s.len() >= 3 && s.chars().all(|c| c.is_ascii_alphabetic()))
                    .collect();
                if parts.len() < 5 {
                    return Err(format!(
                        "expected 5 distinct elements on one line, got {parts:?}"
                    ));
                }
            }
            if trimmed.lines().filter(|l| !l.trim().is_empty()).count() > 2 {
                return Err("expected single-line output".into());
            }
            Ok(())
        }
        ValidatorKind::Cistern40Minutes => {
            if !contains_exact_token(trimmed, "40") {
                return Err("missing exact result 40".into());
            }
            Ok(())
        }
    }
}

fn representation_family_label(rep: &QmfRepresentation) -> String {
    match rep {
        QmfRepresentation::DenseF32 { .. } => "dense_f32".into(),
        QmfRepresentation::DenseF16 { .. } => "dense_f16".into(),
        QmfRepresentation::DenseBf16 { .. } => "dense_bf16".into(),
        QmfRepresentation::Int8SymGroup { .. } => "int8_sym_group".into(),
        QmfRepresentation::Int4SymGroup { .. } => "int4_sym_group".into(),
        QmfRepresentation::Int4AsymGroup { .. } => "int4_asym_group".into(),
        QmfRepresentation::LowRankSvd { .. } => "low_rank_svd".into(),
        QmfRepresentation::RmqSharedBasis { .. } => "rmq_shared_basis".into(),
        QmfRepresentation::RmqSharedCore { .. } => "rmq_shared_core".into(),
        QmfRepresentation::Int3AsymGroup { .. } => "int3_asym_group".into(),
        QmfRepresentation::Int2AsymGroup { .. } => "int2_asym_group".into(),
        QmfRepresentation::TernaryPacked { .. } => "ternary_packed".into(),
        QmfRepresentation::VectorQuant { .. } => "vector_quant".into(),
        QmfRepresentation::EchoCorrected { .. } => "echo_corrected".into(),
    }
}

fn resolve_target_paths(
    target: &str,
    config_opt: Option<PathBuf>,
    tokenizer_opt: Option<PathBuf>,
) -> Result<(String, PathBuf, PathBuf, PathBuf), String> {
    let target_path = PathBuf::from(target);
    let mut model_id = target.to_owned();
    let (qmf_path, reg_cfg, reg_tok) = if target_path.is_file() {
        let inferred_id = target_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("qmf-artifact")
            .to_owned();
        model_id = inferred_id;
        (target_path, None, None)
    } else {
        let reg = ModelRegistry::load_from(&default_app_data_dir());
        if let Some(m) = reg.find(target) {
            (
                m.qmf_path.clone(),
                Some(m.config_path.clone()),
                Some(m.tokenizer_path.clone()),
            )
        } else {
            return Err(format!(
                "'{target}' is neither an existing QMF file nor a registered Q-Hub model id"
            ));
        }
    };

    let parent_dir = qmf_path.parent().unwrap_or_else(|| Path::new("."));
    let config_path = config_opt
        .or(reg_cfg)
        .or_else(|| {
            let p = parent_dir.join("config.json");
            p.is_file().then_some(p)
        })
        .ok_or_else(|| {
            format!(
                "could not resolve config.json for {}; pass --config PATH",
                qmf_path.display()
            )
        })?;
    let tokenizer_path = tokenizer_opt
        .or(reg_tok)
        .or_else(|| {
            let p = parent_dir.join("tokenizer.json");
            p.is_file().then_some(p)
        })
        .ok_or_else(|| {
            format!(
                "could not resolve tokenizer.json for {}; pass --tokenizer PATH",
                qmf_path.display()
            )
        })?;

    Ok((model_id, qmf_path, config_path, tokenizer_path))
}

fn inspect_artifact_metrics(
    model_id: &str,
    qmf_path: &Path,
    config_path: &Path,
    tokenizer_path: &Path,
) -> Result<BenchmarkArtifactInfo, String> {
    let qmf_bytes = fs::metadata(qmf_path)
        .map_err(|e| format!("cannot stat {}: {e}", qmf_path.display()))?
        .len();
    let file =
        File::open(qmf_path).map_err(|e| format!("cannot open {}: {e}", qmf_path.display()))?;
    let (manifest, _payload_bytes, _file_bytes) =
        inspect_qmf_v1_header(file, &QmfBudget::default())
            .map_err(|e| format!("invalid QMF v1 header: {e}"))?;

    let mut total_parameters = 0u64;
    let mut representation_counts = BTreeMap::new();
    for t in &manifest.tensors {
        let count = t
            .shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .ok_or_else(|| format!("tensor {} parameter count overflow", t.name))?;
        total_parameters = total_parameters
            .checked_add(count)
            .ok_or_else(|| "total parameter count overflow".to_owned())?;
        let label = representation_family_label(&t.representation);
        *representation_counts.entry(label).or_insert(0) += 1;
    }
    let complete_effective_bpp = if total_parameters > 0 {
        (qmf_bytes as f64 * 8.0) / total_parameters as f64
    } else {
        0.0
    };

    Ok(BenchmarkArtifactInfo {
        model_id: model_id.to_owned(),
        qmf_path: qmf_path.display().to_string(),
        config_path: config_path.display().to_string(),
        tokenizer_path: tokenizer_path.display().to_string(),
        architecture: manifest.architecture,
        transformation: manifest.transformation,
        qmf_bytes,
        total_parameters,
        complete_effective_bpp,
        tensor_count: manifest.tensors.len(),
        representation_counts,
    })
}

fn csv_escape(field: &str) -> String {
    if field.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", field.replace('"', "\"\""))
    } else {
        field.to_owned()
    }
}

fn format_csv_report(report: &BenchmarkReport) -> String {
    let mut out = String::from(
        "suite,model_id,effective_bpp,backend,id,category,passed,failure_reason,repeated_3gram_loop,prompt_tokens,completion_tokens,prefill_ms,ttft_ms,decode_ms,decode_tok_s,e2e_ms,e2e_tok_s,finish_reason\n",
    );
    for c in &report.cases {
        let ttft = c.ttft_ms.map(|v| format!("{v:.2}")).unwrap_or_default();
        let line = format!(
            "{},{},{:.4},{},{},{:?},{},{},{},{},{},{:.2},{},{:.2},{:.2},{:.2},{:.2},{:?}\n",
            csv_escape(&report.suite),
            csv_escape(&report.artifact.model_id),
            report.artifact.complete_effective_bpp,
            csv_escape(&report.runtime.active_backend),
            csv_escape(&c.id),
            c.category,
            c.passed,
            csv_escape(c.failure_reason.as_deref().unwrap_or("")),
            c.repeated_3gram_loop,
            c.prompt_tokens,
            c.completion_tokens,
            c.prefill_ms,
            ttft,
            c.decode_ms,
            c.decode_tokens_per_second,
            c.end_to_end_ms,
            c.end_to_end_tokens_per_second,
            c.finish_reason,
        );
        out.push_str(&line);
    }
    out
}

pub fn run_benchmark(args: Vec<String>) -> ExitCode {
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{BENCHMARK_USAGE}");
        return ExitCode::SUCCESS;
    }

    let target = args[0].clone();
    let mut config_opt: Option<PathBuf> = None;
    let mut tokenizer_opt: Option<PathBuf> = None;
    let mut suite_name = "titan-suite-v1".to_owned();
    let mut backend = QCoreBackend::Auto;
    let mut backend_label = "auto".to_owned();
    let mut kv_override: Option<KvCacheMode> = None;
    let mut context_limit: Option<usize> = None;
    let mut max_tokens: usize = 256;
    let mut temperature: f64 = 0.0;
    let mut print_json = false;
    let mut json_out: Option<PathBuf> = None;
    let mut csv_out: Option<PathBuf> = None;
    let mut text_only = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--config" => {
                i += 1;
                config_opt = args.get(i).map(PathBuf::from);
            }
            "--tokenizer" => {
                i += 1;
                tokenizer_opt = args.get(i).map(PathBuf::from);
            }
            "--suite" => {
                i += 1;
                let Some(name) = args.get(i) else {
                    eprintln!("--suite requires a value");
                    return ExitCode::from(2);
                };
                suite_name = name.clone();
            }
            "--backend" => {
                i += 1;
                let Some(val) = args.get(i).map(String::as_str) else {
                    eprintln!("--backend requires a value");
                    return ExitCode::from(2);
                };
                backend_label = val.to_owned();
                backend = match val {
                    "auto" => QCoreBackend::Auto,
                    "gpu" | "gpu-full" => QCoreBackend::GpuFull,
                    "gpu-hybrid" => QCoreBackend::GpuHybrid,
                    "cpu" => QCoreBackend::Cpu,
                    other => {
                        eprintln!(
                            "invalid --backend {other:?} (expected auto, gpu, gpu-hybrid, cpu)"
                        );
                        return ExitCode::from(2);
                    }
                };
            }
            "--kv-cache" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("int8") => kv_override = Some(KvCacheMode::Int8),
                    Some("fp32") | Some("fp64") | Some("full") => {
                        kv_override = Some(KvCacheMode::Fp64)
                    }
                    other => {
                        eprintln!("invalid --kv-cache {other:?} (expected int8 or fp32)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--context-limit" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("auto") => context_limit = None,
                    Some(v) => match v.parse::<usize>() {
                        Ok(n) if (256..=131_072).contains(&n) => context_limit = Some(n),
                        _ => {
                            eprintln!("--context-limit expects 'auto' or 256..131072");
                            return ExitCode::from(2);
                        }
                    },
                    None => {
                        eprintln!("--context-limit requires a value");
                        return ExitCode::from(2);
                    }
                }
            }
            "--max-tokens" => {
                i += 1;
                let Some(n) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("--max-tokens expects a positive integer");
                    return ExitCode::from(2);
                };
                if n == 0 || n > 4096 {
                    eprintln!("--max-tokens must be between 1 and 4096");
                    return ExitCode::from(2);
                }
                max_tokens = n;
            }
            "--temperature" => {
                i += 1;
                let Some(t) = args.get(i).and_then(|s| s.parse::<f64>().ok()) else {
                    eprintln!("--temperature expects a numeric value");
                    return ExitCode::from(2);
                };
                if !(0.0..=2.0).contains(&t) {
                    eprintln!("--temperature must be in [0.0, 2.0]");
                    return ExitCode::from(2);
                }
                temperature = t;
            }
            "--json" => print_json = true,
            "--json-out" => {
                i += 1;
                json_out = args.get(i).map(PathBuf::from);
            }
            "--csv-out" => {
                i += 1;
                csv_out = args.get(i).map(PathBuf::from);
            }
            "--text-only" => text_only = true,
            other => {
                eprintln!("unknown option for benchmark: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if !matches!(
        suite_name.as_str(),
        "titan-suite-v1" | "chimera-suite-v1" | "scribe-suite-v1" | "convergence-suite-v1"
    ) {
        eprintln!("unknown benchmark suite '{suite_name}'");
        return ExitCode::from(2);
    }

    let scribe = if suite_name == crate::scribe_benchmark::NAME {
        let suite = match crate::scribe_benchmark::load() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        };
        if temperature != suite.defaults.temperature {
            eprintln!("SCRIBE requires greedy decoding (temperature 0)");
            return ExitCode::from(2);
        }
        if !args.iter().any(|a| a == "--max-tokens") {
            max_tokens = suite.defaults.max_new_tokens;
        }
        if !args.iter().any(|a| a == "--context-limit") {
            context_limit = Some(suite.defaults.context_limit_tokens);
        }
        Some(suite)
    } else {
        None
    };
    let convergence = if suite_name == crate::convergence_benchmark::NAME {
        let suite = match crate::convergence_benchmark::load() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("{e}");
                return ExitCode::FAILURE;
            }
        };
        if temperature != suite.defaults.temperature {
            eprintln!("CONVERGENCE requires greedy decoding (temperature 0)");
            return ExitCode::from(2);
        }
        if !args.iter().any(|a| a == "--max-tokens") {
            max_tokens = suite.defaults.max_new_tokens;
        }
        if !args.iter().any(|a| a == "--context-limit") {
            context_limit = Some(suite.defaults.context_limit_tokens);
        }
        Some(suite)
    } else {
        None
    };
    let (model_id, qmf_path, config_path, tokenizer_path) =
        match resolve_target_paths(&target, config_opt, tokenizer_opt) {
            Ok(paths) => paths,
            Err(err) => {
                eprintln!("benchmark target resolution failed: {err}");
                return ExitCode::FAILURE;
            }
        };

    let artifact =
        match inspect_artifact_metrics(&model_id, &qmf_path, &config_path, &tokenizer_path) {
            Ok(a) => a,
            Err(err) => {
                eprintln!("failed inspecting QMF artifact: {err}");
                return ExitCode::FAILURE;
            }
        };

    let kv_mode = kv_override.unwrap_or(
        if matches!(backend, QCoreBackend::Auto | QCoreBackend::GpuFull) {
            KvCacheMode::Int8
        } else {
            KvCacheMode::Fp64
        },
    );

    if !print_json {
        eprintln!(
            "Loading {} ({:.3} complete bpp, {:.2} GiB) with backend={backend_label}...",
            artifact.model_id,
            artifact.complete_effective_bpp,
            artifact.qmf_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
        );
    }

    let load_start = Instant::now();
    let load_opts = QCoreLoadOptions {
        context_limit_override: context_limit,
        vram_budget_bytes: None,
        text_only,
    };
    let service = match CoreInferenceService::load_with_options(
        &model_id,
        &qmf_path,
        &config_path,
        &tokenizer_path,
        backend,
        kv_mode,
        load_opts,
    ) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("failed loading model for benchmark: {err}");
            return ExitCode::FAILURE;
        }
    };
    let cold_load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let mut identities = BTreeMap::new();
    if scribe.is_some() || convergence.is_some() {
        for (key, path) in [
            ("qmf", &qmf_path),
            ("config", &config_path),
            ("tokenizer", &tokenizer_path),
        ] {
            match File::open(path).and_then(qml_core::sha256_reader) {
                Ok(d) => {
                    identities.insert(key, d);
                }
                Err(e) => {
                    eprintln!("Cannot record {key} identity: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    // 1-token warmup pass (excluded from prompt scores) so pipeline compilation jitter does not skew case 1.
    let warmup_start = Instant::now();
    let warmup_req = ChatCompletionRequest {
        model: Some(model_id.clone()),
        messages: vec![ChatMessage::new("user", "Hi")],
        max_tokens: Some(1),
        temperature: Some(0.0),
        seed: Some(42),
        ..Default::default()
    };
    if let Err(err) = service.generate_chat(&warmup_req, |_| true) {
        eprintln!("benchmark warmup failed: {err}");
        return ExitCode::FAILURE;
    }
    let warmup_ms = warmup_start.elapsed().as_secs_f64() * 1000.0;

    let raw = if scribe.is_some() || convergence.is_some() {
        let parent = json_out
            .as_ref()
            .and_then(|p| p.parent())
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir_prefix = if convergence.is_some() {
            "convergence-raw"
        } else {
            "scribe-raw"
        };
        let dir = parent.join(format!("{dir_prefix}-{stamp}-{}", std::process::id()));
        if let Err(e) = fs::create_dir_all(parent).and_then(|()| fs::create_dir(&dir)) {
            eprintln!("cannot reserve evidence directory: {e}");
            return ExitCode::FAILURE;
        }
        eprintln!("Raw response directory: {}", dir.display());
        Some(dir)
    } else {
        None
    };
    let standard = match suite_name.as_str() {
        "scribe-suite-v1" | "convergence-suite-v1" => Vec::new(),
        "chimera-suite-v1" => chimera_suite_v1(),
        _ => titan_suite_v1(),
    };
    let suite: Vec<_> = if let Some(s) = &scribe {
        s.tasks
            .iter()
            .map(|t| {
                (
                    t.id.as_str(),
                    BenchmarkCategory::Formatting,
                    t.prompt.as_str(),
                    None,
                )
            })
            .collect()
    } else if let Some(c) = &convergence {
        c.tasks
            .iter()
            .map(|t| {
                let cat = match t.category.as_str() {
                    "multi_stage_math_reasoning" => BenchmarkCategory::Arithmetic,
                    "algorithmic_problem_solving" => BenchmarkCategory::Coding,
                    "cross_domain_integration" => BenchmarkCategory::Knowledge,
                    "contextual_memory_retrieval" => BenchmarkCategory::Comprehension,
                    "error_detection_self_correction" => BenchmarkCategory::Logic,
                    "scientific_reasoning_docs" | "complex_instruction_adherence" => {
                        BenchmarkCategory::Formatting
                    }
                    _ => BenchmarkCategory::Reasoning,
                };
                (t.id.as_str(), cat, t.prompt.as_str(), None)
            })
            .collect()
    } else {
        standard
            .iter()
            .map(|c| (c.id, c.category, c.prompt, Some(c.validator)))
            .collect()
    };
    let mut results = Vec::with_capacity(suite.len());
    let mut category_scores: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut peak_kv_vram = 0u64;

    for (idx, &(id, category, prompt, validator)) in suite.iter().enumerate() {
        service.reset_kv_cache();
        let req = ChatCompletionRequest {
            model: Some(model_id.clone()),
            messages: vec![ChatMessage::new("user", prompt)],
            system_prompt: scribe
                .as_ref()
                .map(|s| s.defaults.system_prompt.clone())
                .or_else(|| {
                    convergence
                        .as_ref()
                        .map(|c| c.defaults.system_prompt.clone())
                }),
            top_p: scribe
                .as_ref()
                .map(|s| s.defaults.top_p)
                .or_else(|| convergence.as_ref().map(|c| c.defaults.top_p)),
            top_k: scribe
                .as_ref()
                .and_then(|s| s.defaults.top_k)
                .or_else(|| convergence.as_ref().and_then(|c| c.defaults.top_k)),
            stop: scribe
                .as_ref()
                .map(|s| s.defaults.stop_sequences.clone())
                .or_else(|| {
                    convergence
                        .as_ref()
                        .map(|c| c.defaults.stop_sequences.clone())
                }),
            repeat_penalty: scribe
                .as_ref()
                .map(|s| s.defaults.repetition_penalty)
                .or_else(|| convergence.as_ref().map(|c| c.defaults.repetition_penalty)),
            max_tokens: Some(max_tokens),
            temperature: Some(temperature),
            seed: Some(scribe.as_ref().map_or_else(
                || {
                    convergence
                        .as_ref()
                        .map_or(42 + idx as u64, |c| c.defaults.seed)
                },
                |s| s.defaults.seed,
            )),
            ..Default::default()
        };
        let resp = match service.generate_chat(&req, |_| true) {
            Ok(r) => r,
            Err(err) => {
                eprintln!("benchmark case '{}' failed during generation: {err}", id);
                return ExitCode::FAILURE;
            }
        };
        peak_kv_vram = peak_kv_vram.max(service.kv_vram_bytes());

        let text = resp
            .choices
            .first()
            .map(|c| c.message.content.clone())
            .unwrap_or_default();
        let repeated_loop = has_repeated_3gram_loop(&text);
        let scribe_checks = match (&scribe, &raw) {
            (Some(s), Some(dir)) => match s.tasks[idx].persist_then_score(dir, &text) {
                Ok(c) => Some(c),
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            },
            _ => None,
        };
        let hit_cap = resp.qml_metrics.finish_reason == GenerationFinishReason::MaxTokens;
        let convergence_checks = match (&convergence, &raw) {
            (Some(c), Some(dir)) => match c.tasks[idx].persist_then_score(dir, &text, hit_cap) {
                Ok(score) => Some(score),
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            },
            _ => None,
        };
        let validation = match (validator, &scribe_checks, &convergence_checks) {
            (Some(v), _, _) => validate_response(v, &text),
            (None, Some(c), _) if c.all_checks_passed == Some(true) => Ok(()),
            (None, _, Some(c)) if c.complete_pass => Ok(()),
            (None, _, Some(c)) => {
                let first_err = c
                    .checks
                    .iter()
                    .find(|chk| !chk.passed)
                    .and_then(|chk| chk.detail.clone())
                    .unwrap_or_else(|| {
                        if c.repetition_failure {
                            "repetition loop detected".into()
                        } else if c.truncated {
                            "truncated or unclosed reasoning trace".into()
                        } else {
                            "automatic check failed".into()
                        }
                    });
                Err(first_err)
            }
            _ => Err(
                "one or more automatic checks failed or are unsupported (see per-check results)"
                    .into(),
            ),
        };
        let (passed, failure_reason) = match validation {
            Ok(()) => (true, None),
            Err(reason) => (false, Some(reason)),
        };

        let cat_key = if let Some(s) = &scribe {
            s.tasks[idx].category.clone()
        } else if let Some(c) = &convergence {
            c.tasks[idx].category.clone()
        } else {
            format!("{category:?}").to_ascii_lowercase()
        };
        let entry = category_scores.entry(cat_key).or_insert((0, 0));
        entry.1 += 1;
        if passed {
            entry.0 += 1;
        }

        let m = &resp.qml_metrics;
        if !print_json {
            eprintln!(
                "  [{:>2}/{}] {:<28} {:<4} | {:>5.2} tok/s | {} tok | {}",
                idx + 1,
                suite.len(),
                id,
                if passed { "PASS" } else { "FAIL" },
                m.decode_tokens_per_second,
                m.completion_tokens,
                failure_reason.as_deref().unwrap_or("ok"),
            );
        }

        results.push(BenchmarkPromptResult {
            generated_token_ids: (scribe.is_some() || convergence.is_some())
                .then_some(resp.generated_token_ids),
            scribe_checks,
            convergence_checks,
            id: id.to_owned(),
            category,
            prompt: prompt.to_owned(),
            response: text,
            passed,
            failure_reason,
            repeated_3gram_loop: repeated_loop,
            prompt_tokens: m.prompt_tokens,
            completion_tokens: m.completion_tokens,
            prefill_ms: m.prefill_micros as f64 / 1000.0,
            ttft_ms: m.time_to_first_token_micros.map(|us| us as f64 / 1000.0),
            decode_ms: m.decode_micros as f64 / 1000.0,
            decode_tokens_per_second: m.decode_tokens_per_second,
            end_to_end_ms: m.end_to_end_micros as f64 / 1000.0,
            end_to_end_tokens_per_second: m.end_to_end_tokens_per_second,
            finish_reason: m.finish_reason,
        });
    }

    let total_cases = results.len();
    let passed_cases = results.iter().filter(|r| r.passed).count();
    let repetition_failures = results.iter().filter(|r| r.repeated_3gram_loop).count();

    let mut decode_speeds: Vec<f64> = results
        .iter()
        .filter(|r| r.decode_tokens_per_second > 0.0)
        .map(|r| r.decode_tokens_per_second)
        .collect();
    decode_speeds.sort_by(|a, b| a.total_cmp(b));
    let median_decode = if decode_speeds.is_empty() {
        0.0
    } else if decode_speeds.len() % 2 == 1 {
        decode_speeds[decode_speeds.len() / 2]
    } else {
        let mid = decode_speeds.len() / 2;
        0.5 * (decode_speeds[mid - 1] + decode_speeds[mid])
    };
    let mean_decode = if decode_speeds.is_empty() {
        0.0
    } else {
        decode_speeds.iter().sum::<f64>() / decode_speeds.len() as f64
    };
    let ttft_vals: Vec<f64> = results.iter().filter_map(|r| r.ttft_ms).collect();
    let mean_ttft_ms = if ttft_vals.is_empty() {
        0.0
    } else {
        ttft_vals.iter().sum::<f64>() / ttft_vals.len() as f64
    };
    let mean_e2e = if results.is_empty() {
        0.0
    } else {
        results
            .iter()
            .map(|r| r.end_to_end_tokens_per_second)
            .sum::<f64>()
            / results.len() as f64
    };
    let total_prompt_tokens = results.iter().map(|r| r.prompt_tokens).sum();
    let total_completion_tokens = results.iter().map(|r| r.completion_tokens).sum();

    let stats = service.backend();
    let sparse_moe = service.sparse_telemetry();

    let runtime = BenchmarkRuntimeInfo {
        requested_backend: backend_label,
        active_backend: stats.backend.clone(),
        gpu_adapter: stats.gpu_adapter.clone(),
        kv_cache_mode: service.kv_cache_mode_label().to_owned(),
        context_limit: service.context_limit(),
        gpu_resident_operators: stats.gpu_resident_operators,
        cpu_fallback_operators: stats.cpu_fallback_operators,
        vram_weight_bytes: stats.vram_weight_bytes,
        vram_kv_bytes_peak: peak_kv_vram,
        fallback_reason: stats.fallback_reason.clone(),
        sparse_moe,
    };

    let timestamp_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let report = BenchmarkReport {
        scribe_protocol: scribe.as_ref().map(|s|serde_json::json!({"input_sha256":identities,"software_version":qml_core::release::VERSION,"host_os":std::env::consts::OS,"host_arch":std::env::consts::ARCH,"peak_process_memory":"not measured","generated_token_ids":"recorded per case","spec_sha256":qml_core::sha256_hex(crate::scribe_benchmark::SPEC.as_bytes()),"defaults":s.defaults,"actual_max_tokens":max_tokens,"actual_context":service.context_limit(),"by_check":crate::scribe_benchmark::by_check(results.iter().filter_map(|r|r.scribe_checks.as_ref())),"compilation":"not measured","mathematical_correctness":"not measured","content_preservation_semantics":"not measured","score_scope":"literal structural and instruction proxies only"})),
        convergence_protocol: convergence.as_ref().map(|c| {
            serde_json::json!({
                "input_sha256": identities,
                "software_version": qml_core::release::VERSION,
                "host_os": std::env::consts::OS,
                "host_arch": std::env::consts::ARCH,
                "spec_sha256": crate::convergence_benchmark::spec_sha256(),
                "defaults": c.defaults,
                "actual_max_tokens": max_tokens,
                "actual_context": service.context_limit(),
                "by_check": crate::convergence_benchmark::by_check(results.iter().filter_map(|r| r.convergence_checks.as_ref())),
                "structural_vs_semantic": "Deterministic exact numeric, tolerance, JSON schema, logical, and LaTeX AST checks on final answer; untrusted code execution disabled."
            })
        }),
        suite: suite_name,
        timestamp_unix,
        temperature,
        max_tokens,
        artifact,
        runtime,
        summary: BenchmarkSummaryStats {
            total_cases,
            passed_cases,
            pass_rate: if total_cases > 0 {
                passed_cases as f64 / total_cases as f64
            } else {
                0.0
            },
            repetition_failures,
            cold_load_ms,
            warmup_ms,
            mean_ttft_ms,
            mean_decode_tokens_per_second: mean_decode,
            median_decode_tokens_per_second: median_decode,
            mean_end_to_end_tokens_per_second: mean_e2e,
            total_prompt_tokens,
            total_completion_tokens,
            category_scores,
        },
        cases: results,
    };

    if let Some(path) = json_out {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
            && let Err(e) = fs::create_dir_all(parent)
        {
            eprintln!("failed creating parent dir for {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
        let body = serde_json::to_string_pretty(&report).unwrap_or_default();
        if let Err(e) = fs::write(&path, body) {
            eprintln!("failed writing JSON report {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
    }

    if let Some(path) = csv_out {
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty())
            && let Err(e) = fs::create_dir_all(parent)
        {
            eprintln!("failed creating parent dir for {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
        if let Err(e) = fs::write(&path, format_csv_report(&report)) {
            eprintln!("failed writing CSV report {}: {e}", path.display());
            return ExitCode::FAILURE;
        }
    }

    if print_json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!(
            "\n=== QML Benchmark Report ({}) : {} ===",
            report.suite, report.artifact.model_id
        );
        println!(
            "Artifact : {:.3} complete bpp | {:.2} GiB ({} tensors, {})",
            report.artifact.complete_effective_bpp,
            report.artifact.qmf_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            report.artifact.tensor_count,
            report.artifact.transformation
        );
        println!(
            "Runtime  : backend={} | adapter={} | kv={} | ctx={} | gpu_ops={} cpu_ops={}",
            report.runtime.active_backend,
            report
                .runtime
                .gpu_adapter
                .as_deref()
                .unwrap_or("<cpu-only>"),
            report.runtime.kv_cache_mode,
            report.runtime.context_limit,
            report.runtime.gpu_resident_operators,
            report.runtime.cpu_fallback_operators
        );
        println!(
            "{} : {}/{} ({:.1}%) | repetition loops: {}",
            if scribe.is_some() {
                "Structural proxy only (not mathematical accuracy)"
            } else {
                "Accuracy"
            },
            report.summary.passed_cases,
            report.summary.total_cases,
            report.summary.pass_rate * 100.0,
            report.summary.repetition_failures
        );
        println!(
            "Speed    : load={:.1} ms | warmup={:.1} ms | mean_ttft={:.1} ms | mean_decode={:.2} tok/s (median {:.2}) | mean_e2e={:.2} tok/s",
            report.summary.cold_load_ms,
            report.summary.warmup_ms,
            report.summary.mean_ttft_ms,
            report.summary.mean_decode_tokens_per_second,
            report.summary.median_decode_tokens_per_second,
            report.summary.mean_end_to_end_tokens_per_second
        );
    }

    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suite_has_12_unique_prompts_covering_required_categories() {
        let suite = titan_suite_v1();
        assert_eq!(suite.len(), 12);
        let ids: HashSet<&str> = suite.iter().map(|c| c.id).collect();
        assert_eq!(ids.len(), 12);

        let chimera = chimera_suite_v1();
        assert_eq!(chimera.len(), 12);
        let c_ids: HashSet<&str> = chimera.iter().map(|c| c.id).collect();
        assert_eq!(c_ids.len(), 12);
        assert!(validate_response(
            ValidatorKind::ChimeraOrderJsonExact,
            "<think>check</think>{\"final_gpus\": 13, \"final_cables\": 26, \"total_assets\": 39}"
        ).is_ok());
        assert!(
            validate_response(ValidatorKind::ThreeMonthsNoE, "1. March\n2. April\n3. May").is_ok()
        );
        assert!(
            validate_response(ValidatorKind::ThreeMonthsNoE, "1. June\n2. April\n3. May").is_err()
        );
        assert!(
            validate_response(
                ValidatorKind::SilverAndOttawa,
                "Silver is Ag; the capital is Ottawa."
            )
            .is_ok()
        );
        assert!(validate_response(ValidatorKind::Cistern40Minutes, "40 minutes").is_ok());
    }

    #[test]
    fn sarah_json_validator_accepts_fenced_exact_and_rejects_broken_arithmetic() {
        assert!(
            validate_response(
                ValidatorKind::SarahJsonExact,
                "```json\n{\"final_notebooks\": 9, \"final_pens\": 20, \"total_items\": 29}\n```"
            )
            .is_ok()
        );
        assert!(
            validate_response(
                ValidatorKind::SarahJsonExact,
                "{\"final_notebooks\": 9, \"final_pens\": 14, \"total_items\": 23}"
            )
            .is_err()
        );
    }

    #[test]
    fn repetition_detector_catches_three_gram_loops() {
        let looped = "Jupiter Saturn Mars Earth Jupiter Saturn Mars Earth Jupiter Saturn Mars Earth Jupiter Saturn Mars Earth";
        assert!(has_repeated_3gram_loop(looped));
        assert!(validate_response(ValidatorKind::FourDistinctPlanetsNoLoop, looped).is_err());
        assert!(
            validate_response(
                ValidatorKind::FourDistinctPlanetsNoLoop,
                "Mercury, Venus, Earth, Mars, Jupiter"
            )
            .is_ok()
        );
        // Coherent math prose repeating a unit phrase non-consecutively should NOT false-positive.
        let coherent = "The original throughput is 180 requests per minute. A 25% increase gives 225 requests per minute. Over 4 minutes the server handles 900 requests total, or 225 requests per minute times 4 minutes equals 900 requests.";
        assert!(!has_repeated_3gram_loop(coherent));
    }

    #[test]
    fn validators_enforce_negative_constraints_and_exact_math() {
        assert!(validate_response(ValidatorKind::ExactInteger(408), "408").is_ok());
        assert!(validate_response(ValidatorKind::ExactInteger(408), "409").is_err());

        assert!(
            validate_response(
                ValidatorKind::FourLanguagesNoX,
                "1. Rust\n2. Python\n3. Go\n4. Java"
            )
            .is_ok()
        );
        assert!(
            validate_response(
                ValidatorKind::FourLanguagesNoX,
                "1. Rust\n2. Elixir\n3. Go\n4. Java"
            )
            .is_err()
        );

        assert!(
            validate_response(
                ValidatorKind::StrictJsonRecords,
                "[{\"id\": 1, \"status\": \"ok\"}, {\"id\": 2, \"status\": \"ready\"}]"
            )
            .is_ok()
        );
        assert!(
            validate_response(
                ValidatorKind::StrictJsonRecords,
                "Here is the array: [{\"id\": 1, \"status\": \"ok\"}, {\"id\": 2, \"status\": \"ready\"}]"
            )
            .is_err()
        );

        assert!(
            validate_response(
                ValidatorKind::PythonIsPrime,
                "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for d in range(2, int(n**0.5) + 1):\n        if n % d == 0:\n            return False\n    return True\n```"
            )
            .is_ok()
        );
        assert!(validate_response(ValidatorKind::Server900Requests, "900 requests").is_ok());
    }
}
