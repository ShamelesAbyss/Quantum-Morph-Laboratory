//! Frozen, evaluation-only prompt data. No training/calibration inputs, TeX execution or repair.
use qml_core::{latex, sha256_hex};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const NAME: &str = "scribe-suite-v1";
pub const SPEC: &str = include_str!("../../../experiments/scribe-suite-v1.json");
const MAX_REPLAY_BYTES: u64 = 4 * 1024 * 1024;
const VECT_PATTERN: &str = r"^\\newcommand\{\\vect\}\[1\]\{.*\}$";

#[derive(Deserialize)]
pub struct Suite {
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
    pub prompt: String,
    automatic_checks: Vec<Check>,
    human_rubric: Vec<String>,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Check {
    ContainsAll { values: Vec<String> },
    NotContains { values: Vec<String> },
    StartsWith { value: String },
    NoMarkdownFence,
    SingleLineOnly,
    WordCountMax { value: usize },
    BalancedBraces,
    BalancedEnvironments,
    MatchesRegex { pattern: String },
}

impl Check {
    fn kind(&self) -> &'static str {
        match self {
            Self::ContainsAll { .. } => "contains_all",
            Self::NotContains { .. } => "not_contains",
            Self::StartsWith { .. } => "starts_with",
            Self::NoMarkdownFence => "no_markdown_fence",
            Self::SingleLineOnly => "single_line_only",
            Self::WordCountMax { .. } => "word_count_max",
            Self::BalancedBraces => "balanced_braces",
            Self::BalancedEnvironments => "balanced_environments",
            Self::MatchesRegex { .. } => "matches_regex",
        }
    }

    fn evaluate(
        &self,
        raw: &str,
        structure: &Result<latex::Structure, &'static str>,
    ) -> Result<bool, &'static str> {
        Ok(match self {
            Self::ContainsAll { values } => values.iter().all(|v| raw.contains(v)),
            Self::NotContains { values } => values.iter().all(|v| !raw.contains(v)),
            Self::StartsWith { value } => raw.starts_with(value),
            Self::NoMarkdownFence => !raw.contains("```"),
            Self::SingleLineOnly => raw.lines().count() == 1,
            Self::WordCountMax { value } => raw.split_whitespace().count() <= *value,
            Self::BalancedBraces => structure.as_ref().map_err(|e| *e)?.balanced_braces,
            Self::BalancedEnvironments => structure.as_ref().map_err(|e| *e)?.balanced_environments,
            // Exact language of the only frozen regex: absolute anchors, literal prefix
            // and suffix, and Rust-regex '.' matches any Unicode scalar except LF.
            Self::MatchesRegex { pattern } if pattern == VECT_PATTERN => raw
                .strip_prefix(r"\newcommand{\vect}[1]{")
                .and_then(|s| s.strip_suffix('}'))
                .is_some_and(|s| !s.contains('\n')),
            Self::MatchesRegex { .. } => return Err("unimplemented regex; no substitute used"),
        })
    }
}

pub fn load() -> Result<Suite, String> {
    serde_json::from_str(SPEC).map_err(|e| format!("invalid embedded SCRIBE specification: {e}"))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckResult {
    pub kind: String,
    pub passed: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub unsupported_reason: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Score {
    pub raw_file: PathBuf,
    pub response_bytes: usize,
    pub response_sha256: String,
    pub checks: Vec<CheckResult>,
    pub all_checks_passed: Option<bool>,
    pub blinded_human_rubric: Vec<String>,
}

impl Task {
    fn filename(&self) -> String {
        format!("{}.tex", self.id)
    }

    fn score(&self, path: PathBuf, raw: &str) -> Score {
        let structure = latex::structure(raw);
        let checks: Vec<_> = self
            .automatic_checks
            .iter()
            .map(|c| {
                let result = c.evaluate(raw, &structure);
                CheckResult {
                    kind: c.kind().into(),
                    passed: result.ok(),
                    unsupported_reason: result.err().map(str::to_owned),
                }
            })
            .collect();
        let all_checks_passed = checks
            .iter()
            .all(|c| c.passed.is_some())
            .then(|| checks.iter().all(|c| c.passed == Some(true)));
        Score {
            raw_file: path,
            response_bytes: raw.len(),
            response_sha256: sha256_hex(raw.as_bytes()),
            checks,
            all_checks_passed,
            blinded_human_rubric: self.human_rubric.clone(),
        }
    }

    /// Never replace or normalize evidence. An I/O error prevents scoring.
    pub fn persist_then_score(&self, dir: &Path, raw: &str) -> Result<Score, String> {
        let path = dir.join(self.filename());
        let mut f =
            File::create_new(&path).map_err(|e| format!("create {}: {e}", path.display()))?;
        f.write_all(raw.as_bytes())
            .and_then(|()| f.sync_all())
            .map_err(|e| format!("save {}: {e}", path.display()))?;
        Ok(self.score(path, raw))
    }

    fn replay(&self, dir: &Path) -> Result<Score, String> {
        let path = dir.join(self.filename());
        if !fs::symlink_metadata(&path).is_ok_and(|m| m.is_file() && m.len() <= MAX_REPLAY_BYTES) {
            return Err(format!(
                "expected a regular file of at most {MAX_REPLAY_BYTES} bytes: {}",
                path.display()
            ));
        }
        let mut raw = String::new();
        File::open(&path)
            .and_then(|f| f.take(MAX_REPLAY_BYTES + 1).read_to_string(&mut raw))
            .map_err(|e| format!("read UTF-8 response {}: {e}", path.display()))?;
        if raw.len() as u64 > MAX_REPLAY_BYTES {
            return Err(format!("response exceeds {MAX_REPLAY_BYTES} bytes"));
        }
        Ok(self.score(path, &raw))
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct Count {
    pub passed: usize,
    pub failed: usize,
    pub unsupported: usize,
}

impl Count {
    fn add(&mut self, pass: Option<bool>) {
        match pass {
            Some(true) => self.passed += 1,
            Some(false) => self.failed += 1,
            None => self.unsupported += 1,
        }
    }
}

pub fn by_check<'a>(scores: impl Iterator<Item = &'a Score>) -> BTreeMap<String, Count> {
    let mut counts = BTreeMap::<String, Count>::new();
    for score in scores {
        for c in &score.checks {
            counts.entry(c.kind.clone()).or_default().add(c.passed);
        }
    }
    counts
}

pub fn replay(dir: &Path) -> Result<serde_json::Value, String> {
    let suite = load()?;
    let scores = suite
        .tasks
        .iter()
        .map(|t| t.replay(dir))
        .collect::<Result<Vec<_>, _>>()?;
    let counts = by_check(scores.iter());
    let cases: Vec<_> = scores
        .iter()
        .zip(&suite.tasks)
        .map(|(score, t)| serde_json::json!({"id":t.id, "category":t.category, "automatic":score}))
        .collect();
    Ok(serde_json::json!({
        "suite": NAME, "mode":"offline_replay_no_inference", "spec_sha256":sha256_hex(SPEC.as_bytes()),
        "by_check":counts, "compilation":"not_measured", "human_semantics":"not_measured", "cases":cases
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn suite_identity_and_all_positive_controls() {
        assert_eq!(
            sha256_hex(SPEC.as_bytes()),
            "3bb9f39bceec23e0b6476f533286b8b1f21b2589ae21aaf2859c300150bef6e0"
        );
        let suite = load().unwrap();
        assert_eq!(suite.tasks.len(), 16);
        assert_eq!(
            suite
                .tasks
                .iter()
                .map(|t| t.automatic_checks.len())
                .sum::<usize>(),
            63
        );
        for (i, t) in suite.tasks.iter().enumerate() {
            assert_eq!(t.id, format!("SCRIBE-{:02}", i + 1));
            assert!(!t.prompt.is_empty() && !t.human_rubric.is_empty());
            assert_eq!(t.score(PathBuf::new(), "").all_checks_passed, Some(false));
        }
    }

    #[test]
    fn raw_bytes_trailing_lines_and_unsupported_are_not_hidden() {
        let dir = tempfile::tempdir().unwrap();
        let suite = load().unwrap();
        let task = &suite.tasks[15];
        let valid = r"\newcommand{\vect}[1]{\textbf{\textit{#1}}}";
        assert_eq!(
            task.score(PathBuf::new(), valid).all_checks_passed,
            Some(true)
        );
        let raw = format!("{valid}\r\n");
        let s = task.persist_then_score(dir.path(), &raw).unwrap();
        assert_eq!(fs::read(&s.raw_file).unwrap(), raw.as_bytes());
        assert_eq!(s.checks[0].passed, Some(false));
        assert_eq!(
            task.replay(dir.path()).unwrap().response_sha256,
            s.response_sha256
        );
        assert!(task.persist_then_score(dir.path(), "other").is_err());
        assert_eq!(s.checks[2].passed, Some(true)); // one LF-terminated physical line
        let multiline = valid.replace("#1", "#1\r\n");
        assert_eq!(
            task.score(PathBuf::new(), &multiline).checks[2].passed,
            Some(false)
        );
        let too_deep = "{".repeat(8192);
        let limited = suite.tasks[0].score(PathBuf::new(), &too_deep);
        assert!(limited.all_checks_passed.is_none());
        assert!(
            limited
                .checks
                .iter()
                .any(|c| c.unsupported_reason.is_some())
        );
    }

    #[test]
    fn audits_literal_false_positives_and_false_negatives() {
        let suite = load().unwrap();
        let repair = &suite.tasks[3];
        let ok = r"\begin{equation} a^2+b^2=c^2 \end{equation}";
        assert_eq!(
            repair.score(PathBuf::new(), ok).all_checks_passed,
            Some(true)
        );
        // The extra operand changes meaning. The literal checks are intentionally NOT semantics.
        assert_eq!(
            repair
                .score(PathBuf::new(), &ok.replace("c^2", "c^2+99"))
                .all_checks_passed,
            Some(true)
        );
        // Semantically harmless spaces violate the frozen literal check.
        assert_eq!(
            repair
                .score(PathBuf::new(), &ok.replace("a^2+", "a^2 + "))
                .all_checks_passed,
            Some(false)
        );
        assert_eq!(
            repair
                .score(PathBuf::new(), &format!("```latex\n{ok}\n```"))
                .all_checks_passed,
            Some(false)
        );
        let frac = &suite.tasks[4];
        assert_eq!(
            frac.score(PathBuf::new(), r"\frac{a+b}{c+d}")
                .all_checks_passed,
            Some(true)
        );
        assert_eq!(
            frac.score(PathBuf::new(), r" \frac{a+b}{c+d}")
                .all_checks_passed,
            Some(false)
        );
        let unsupported = Check::MatchesRegex {
            pattern: ".*".into(),
        };
        assert!(unsupported.evaluate("a", &latex::structure("a")).is_err());
    }
}
