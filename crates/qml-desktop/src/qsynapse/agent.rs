//! Experimental Controlled Agent Mode for Q-Synapse.
//!
//! Provides a native, 100% safe-Rust local tool registry with explicit per-tool permissions,
//! strict path confinement for read-only workspace inspection, validated JSON tool-call parsing,
//! and bounded multi-step execution. Shell / OS command execution is intentionally disabled.

use qml_serve::{ModelRegistry, ToolCall, ToolDefinition, ToolFunctionSpec};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::fs;
use std::path::{Path, PathBuf};

pub const MAX_AGENT_STEPS: usize = 4;
const MAX_READ_BYTES: usize = 32 * 1024;
const MAX_SEARCH_FILES: usize = 200;
const MAX_SEARCH_MATCHES: usize = 25;

/// Explicit per-tool permission switches controlled by the user in Agent Mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentPermissions {
    pub allow_calculator: bool,
    pub allow_workspace_list: bool,
    pub allow_workspace_read: bool,
    pub allow_workspace_search: bool,
    pub allow_qhub_inventory: bool,
    /// Optional local directory the user explicitly authorized for read-only inspection.
    pub authorized_workspace: Option<PathBuf>,
    pub max_steps: usize,
}

impl Default for AgentPermissions {
    fn default() -> Self {
        Self {
            allow_calculator: true,
            allow_workspace_list: true,
            allow_workspace_read: true,
            allow_workspace_search: true,
            allow_qhub_inventory: true,
            authorized_workspace: None,
            max_steps: MAX_AGENT_STEPS,
        }
    }
}

/// One recorded tool invocation & its real outcome (displayed in Agent activity cards).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentStepRecord {
    pub step_index: usize,
    pub tool_name: String,
    pub arguments_json: String,
    pub permitted: bool,
    pub succeeded: bool,
    pub output: String,
}

/// Build the OpenAI/Ollama-compatible tool schemas for every currently enabled tool.
pub fn enabled_tool_definitions(perms: &AgentPermissions) -> Vec<ToolDefinition> {
    let mut tools = Vec::new();
    if perms.allow_calculator {
        tools.push(ToolDefinition {
            kind: "function".into(),
            function: ToolFunctionSpec {
                name: "calculate".into(),
                description: Some(
                    "Evaluate a safe arithmetic expression (+, -, *, /, ^, parentheses, sqrt, abs)."
                        .into(),
                ),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "Math expression, e.g. '(14.7 * 2.0) / 8'"}
                    },
                    "required": ["expression"]
                })),
            },
        });
    }
    if perms.allow_workspace_list && perms.authorized_workspace.is_some() {
        tools.push(ToolDefinition {
            kind: "function".into(),
            function: ToolFunctionSpec {
                name: "workspace_list".into(),
                description: Some(
                    "List files and subdirectories inside the authorized read-only workspace."
                        .into(),
                ),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "subpath": {"type": "string", "description": "Optional relative subdirectory path"}
                    }
                })),
            },
        });
    }
    if perms.allow_workspace_read && perms.authorized_workspace.is_some() {
        tools.push(ToolDefinition {
            kind: "function".into(),
            function: ToolFunctionSpec {
                name: "workspace_read".into(),
                description: Some(
                    "Read a bounded UTF-8 text file (up to 32 KiB) inside the authorized workspace."
                        .into(),
                ),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path inside workspace"}
                    },
                    "required": ["path"]
                })),
            },
        });
    }
    if perms.allow_workspace_search && perms.authorized_workspace.is_some() {
        tools.push(ToolDefinition {
            kind: "function".into(),
            function: ToolFunctionSpec {
                name: "workspace_search".into(),
                description: Some(
                    "Search UTF-8 text files inside the authorized workspace for a case-insensitive substring."
                        .into(),
                ),
                parameters: Some(json!({
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Substring to search for"}
                    },
                    "required": ["query"]
                })),
            },
        });
    }
    if perms.allow_qhub_inventory {
        tools.push(ToolDefinition {
            kind: "function".into(),
            function: ToolFunctionSpec {
                name: "qhub_inventory".into(),
                description: Some(
                    "Inspect locally registered Q-Hub compressed models and host GPU/RAM telemetry."
                        .into(),
                ),
                parameters: Some(json!({"type": "object", "properties": {}})),
            },
        });
    }
    tools
}

/// Execute one validated [`ToolCall`] strictly enforcing [`AgentPermissions`] and path confinement.
pub fn execute_tool_call(
    step_index: usize,
    call: &ToolCall,
    perms: &AgentPermissions,
) -> AgentStepRecord {
    let name = call.function.name.as_str();
    let args: Value = serde_json::from_str(&call.function.arguments).unwrap_or_else(|_| json!({}));

    let (permitted, result) = match name {
        "calculate" => {
            if !perms.allow_calculator {
                (
                    false,
                    Err("tool 'calculate' is disabled by user permissions".into()),
                )
            } else {
                let expr = args.get("expression").and_then(Value::as_str).unwrap_or("");
                (
                    true,
                    evaluate_safe_math(expr).map(|v| format!("{expr} = {v}")),
                )
            }
        }
        "workspace_list" => {
            if !perms.allow_workspace_list {
                (false, Err("tool 'workspace_list' is disabled".into()))
            } else if let Some(root) = &perms.authorized_workspace {
                let sub = args.get("subpath").and_then(Value::as_str).unwrap_or("");
                (true, list_workspace_dir(root, sub))
            } else {
                (
                    false,
                    Err("no authorized local workspace folder is selected".into()),
                )
            }
        }
        "workspace_read" => {
            if !perms.allow_workspace_read {
                (false, Err("tool 'workspace_read' is disabled".into()))
            } else if let Some(root) = &perms.authorized_workspace {
                let rel = args.get("path").and_then(Value::as_str).unwrap_or("");
                (true, read_workspace_file(root, rel))
            } else {
                (
                    false,
                    Err("no authorized local workspace folder is selected".into()),
                )
            }
        }
        "workspace_search" => {
            if !perms.allow_workspace_search {
                (false, Err("tool 'workspace_search' is disabled".into()))
            } else if let Some(root) = &perms.authorized_workspace {
                let q = args.get("query").and_then(Value::as_str).unwrap_or("");
                (true, search_workspace_text(root, q))
            } else {
                (
                    false,
                    Err("no authorized local workspace folder is selected".into()),
                )
            }
        }
        "qhub_inventory" => {
            if !perms.allow_qhub_inventory {
                (false, Err("tool 'qhub_inventory' is disabled".into()))
            } else {
                (true, Ok(read_qhub_inventory_summary()))
            }
        }
        other => (
            false,
            Err(format!(
                "refused unknown or unauthorized tool '{other}'; shell execution is disabled"
            )),
        ),
    };

    match result {
        Ok(output) => AgentStepRecord {
            step_index,
            tool_name: call.function.name.clone(),
            arguments_json: call.function.arguments.clone(),
            permitted,
            succeeded: true,
            output,
        },
        Err(err) => AgentStepRecord {
            step_index,
            tool_name: call.function.name.clone(),
            arguments_json: call.function.arguments.clone(),
            permitted,
            succeeded: false,
            output: err,
        },
    }
}

fn confine_to_workspace(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let canon_root = root
        .canonicalize()
        .map_err(|e| format!("cannot resolve workspace root: {e}"))?;
    let trimmed = rel.trim().trim_start_matches(['/', '\\']);
    if trimmed.contains("..") {
        return Err("path traversal ('..') is rejected".into());
    }
    let joined = if trimmed.is_empty() {
        canon_root.clone()
    } else {
        canon_root.join(trimmed)
    };
    let canon_target = joined
        .canonicalize()
        .map_err(|e| format!("cannot resolve path '{rel}': {e}"))?;
    if !canon_target.starts_with(&canon_root) {
        return Err("target escapes authorized workspace boundary".into());
    }
    Ok(canon_target)
}

fn list_workspace_dir(root: &Path, subpath: &str) -> Result<String, String> {
    let dir = confine_to_workspace(root, subpath)?;
    if !dir.is_dir() {
        return Err("target path is not a directory".into());
    }
    let mut entries = Vec::new();
    for item in fs::read_dir(&dir)
        .map_err(|e| format!("cannot read directory: {e}"))?
        .flatten()
        .take(120)
    {
        let name = item.file_name().to_string_lossy().into_owned();
        let meta = item.metadata().ok();
        let tag = if meta.as_ref().is_some_and(|m| m.is_dir()) {
            "[dir]"
        } else {
            "[file]"
        };
        let bytes = meta.map_or(0, |m| m.len());
        entries.push(format!("{tag} {name} ({bytes} B)"));
    }
    entries.sort();
    if entries.is_empty() {
        Ok("(empty directory)".into())
    } else {
        Ok(entries.join("\n"))
    }
}

fn read_workspace_file(root: &Path, rel: &str) -> Result<String, String> {
    if rel.trim().is_empty() {
        return Err("file path must not be empty".into());
    }
    let path = confine_to_workspace(root, rel)?;
    let meta = fs::metadata(&path).map_err(|e| format!("cannot stat file: {e}"))?;
    if !meta.is_file() {
        return Err("target is not a regular file".into());
    }
    let bytes = fs::read(&path).map_err(|e| format!("cannot read file: {e}"))?;
    let truncated = bytes.len() > MAX_READ_BYTES;
    let slice = &bytes[..bytes.len().min(MAX_READ_BYTES)];
    let text = String::from_utf8(slice.to_vec())
        .map_err(|_| "file is not valid UTF-8 text (binary files are not read)".to_owned())?;
    if truncated {
        Ok(format!("{text}\n\n[truncated at {MAX_READ_BYTES} bytes]"))
    } else {
        Ok(text)
    }
}

fn search_workspace_text(root: &Path, query: &str) -> Result<String, String> {
    let needle = query.trim().to_ascii_lowercase();
    if needle.is_empty() || needle.len() > 128 {
        return Err("search query must be 1..=128 characters".into());
    }
    let canon_root = root
        .canonicalize()
        .map_err(|e| format!("cannot resolve workspace root: {e}"))?;
    let mut stack = vec![canon_root.clone()];
    let mut scanned = 0usize;
    let mut hits = Vec::new();
    while let Some(dir) = stack.pop() {
        if scanned >= MAX_SEARCH_FILES || hits.len() >= MAX_SEARCH_MATCHES {
            break;
        }
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let p = entry.path();
            if p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| matches!(n, ".git" | "target" | "node_modules"))
            {
                continue;
            }
            if p.is_dir() {
                stack.push(p);
                continue;
            }
            if !p.is_file() {
                continue;
            }
            let Ok(meta) = fs::metadata(&p) else {
                continue;
            };
            if meta.len() > 512 * 1024 {
                continue;
            }
            scanned += 1;
            if scanned > MAX_SEARCH_FILES {
                break;
            }
            let Ok(text) = fs::read_to_string(&p) else {
                continue;
            };
            let rel = p
                .strip_prefix(&canon_root)
                .unwrap_or(&p)
                .display()
                .to_string();
            for (line_no, line) in text.lines().enumerate() {
                if line.to_ascii_lowercase().contains(&needle) {
                    hits.push(format!("{rel}:{}: {}", line_no + 1, line.trim()));
                    if hits.len() >= MAX_SEARCH_MATCHES {
                        break;
                    }
                }
            }
        }
    }
    if hits.is_empty() {
        Ok(format!(
            "No matches for '{query}' across {scanned} text file(s)."
        ))
    } else {
        Ok(hits.join("\n"))
    }
}

fn read_qhub_inventory_summary() -> String {
    let reg = ModelRegistry::load_default();
    let hw = qml_hardware::probe_hardware();
    let mut out = format!(
        "Host: {} ({} cores, {:.1}/{:.1} GiB RAM avail)\nRecommended backend: {}\nRegistered Q-Hub models ({}):\n",
        hw.cpu_brand,
        hw.logical_cores,
        hw.available_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        hw.total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        hw.recommended_backend,
        reg.models.len()
    );
    for m in &reg.models {
        out.push_str(&format!(
            "- {} | {} | {:.2} GiB | {:.2} bpp | ctx={}\n",
            m.id,
            m.representation,
            m.qmf_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            m.bits_per_parameter,
            m.context_limit
        ));
    }
    out
}

/// Safe recursive-descent arithmetic evaluator (zero shell, zero eval, bounded depth).
pub fn evaluate_safe_math(input: &str) -> Result<f64, String> {
    if input.len() > 256 {
        return Err("expression exceeds 256-character safety limit".into());
    }
    let mut parser = MathParser {
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos < parser.bytes.len() {
        return Err(format!(
            "unexpected trailing token at position {}",
            parser.pos
        ));
    }
    if !val.is_finite() {
        return Err("expression produced a non-finite result".into());
    }
    Ok(val)
}

struct MathParser<'a> {
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> MathParser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_term()?;
        loop {
            match self.peek() {
                Some(b'+') => {
                    self.pos += 1;
                    lhs += self.parse_term()?;
                }
                Some(b'-') => {
                    self.pos += 1;
                    lhs -= self.parse_term()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_power()?;
        loop {
            match self.peek() {
                Some(b'*') => {
                    self.pos += 1;
                    lhs *= self.parse_power()?;
                }
                Some(b'/') => {
                    self.pos += 1;
                    let rhs = self.parse_power()?;
                    if rhs == 0.0 {
                        return Err("division by zero".into());
                    }
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<f64, String> {
        let base = self.parse_unary()?;
        if self.peek() == Some(b'^') {
            self.pos += 1;
            let exp = self.parse_unary()?;
            Ok(base.powf(exp))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                self.parse_unary()
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(-self.parse_unary()?)
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        self.depth += 1;
        if self.depth > 32 {
            return Err("expression nesting depth exceeded".into());
        }
        let res = match self.peek() {
            Some(b'(') => {
                self.pos += 1;
                let v = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    return Err("missing closing parenthesis".into());
                }
                self.pos += 1;
                Ok(v)
            }
            Some(c) if c.is_ascii_alphabetic() => {
                let start = self.pos;
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_alphabetic() {
                    self.pos += 1;
                }
                let ident = std::str::from_utf8(&self.bytes[start..self.pos])
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if self.peek() != Some(b'(') {
                    return Err(format!("unknown identifier '{ident}'"));
                }
                self.pos += 1;
                let arg = self.parse_expr()?;
                if self.peek() != Some(b')') {
                    return Err(format!("missing ')' after {ident}(...)"));
                }
                self.pos += 1;
                match ident.as_str() {
                    "sqrt" => Ok(arg.sqrt()),
                    "abs" => Ok(arg.abs()),
                    "round" => Ok(arg.round()),
                    "floor" => Ok(arg.floor()),
                    "ceil" => Ok(arg.ceil()),
                    _ => Err(format!("unsupported math function '{ident}'")),
                }
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => {
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && (self.bytes[self.pos].is_ascii_digit() || self.bytes[self.pos] == b'.')
                {
                    self.pos += 1;
                }
                let raw = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid number".to_owned())?;
                raw.parse::<f64>()
                    .map_err(|_| format!("invalid numeric literal '{raw}'"))
            }
            _ => Err("expected number or '('".into()),
        };
        self.depth -= 1;
        res
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qml_serve::ToolCallFunction;

    #[test]
    fn safe_math_evaluates_correctly_and_rejects_invalid_expressions() {
        assert!((evaluate_safe_math("(14.7 * 2.0) / 8").unwrap() - 3.675).abs() < 1e-9);
        assert!((evaluate_safe_math("sqrt(144) + 2^3").unwrap() - 20.0).abs() < 1e-9);
        assert!(evaluate_safe_math("1 / 0").is_err());
        assert!(evaluate_safe_math("system('ls')").is_err());
    }

    #[test]
    fn agent_workspace_confinement_blocks_traversal_and_disabled_tools() {
        let tmp = std::env::temp_dir().join(format!("qml-agent-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&tmp);
        fs::write(tmp.join("hello.txt"), "quantum morph laboratory").unwrap();
        let perms = AgentPermissions {
            authorized_workspace: Some(tmp.clone()),
            ..AgentPermissions::default()
        };
        let read_call = ToolCall {
            id: "c1".into(),
            kind: "function".into(),
            function: ToolCallFunction {
                name: "workspace_read".into(),
                arguments: r#"{"path":"hello.txt"}"#.into(),
            },
        };
        let rec = execute_tool_call(1, &read_call, &perms);
        assert!(rec.succeeded);
        assert!(rec.output.contains("quantum morph laboratory"));

        let escape_call = ToolCall {
            id: "c2".into(),
            kind: "function".into(),
            function: ToolCallFunction {
                name: "workspace_read".into(),
                arguments: r#"{"path":"../secret.txt"}"#.into(),
            },
        };
        let rec2 = execute_tool_call(2, &escape_call, &perms);
        assert!(!rec2.succeeded);

        let shell_call = ToolCall {
            id: "c3".into(),
            kind: "function".into(),
            function: ToolCallFunction {
                name: "shell".into(),
                arguments: r#"{"cmd":"whoami"}"#.into(),
            },
        };
        let rec3 = execute_tool_call(3, &shell_call, &perms);
        assert!(!rec3.permitted);
        assert!(!rec3.succeeded);
        let _ = fs::remove_dir_all(&tmp);
    }
}
