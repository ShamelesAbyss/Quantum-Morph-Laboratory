//! Bounded, literal LaTeX inspection. No expansion, file lookup, TeX, or shell.
use std::collections::{BTreeMap, BTreeSet};

pub const MAX_SOURCE_BYTES: usize = 256 * 1024;
const MAX_NESTING: usize = 4096;
const MAX_SYMBOLS: usize = 4096;
const MAX_DISPLAY: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub line: usize,
    pub message: String,
}

#[derive(Debug, Clone)]
pub struct Structure {
    pub balanced_braces: bool,
    pub balanced_environments: bool,
    pub finding_count: usize,
    pub findings: Vec<Finding>,
}

impl Structure {
    fn note(&mut self, line: usize, msg: impl FnOnce() -> String) {
        self.finding_count += 1;
        if self.findings.len() < MAX_DISPLAY {
            self.findings.push(Finding {
                line,
                message: msg(),
            });
        }
    }
}

/// A literal, flat argument on the same line. Never scan unbounded suffixes
/// repeatedly: argument lookahead is capped independently of source length.
fn argument(after: &str) -> Option<&str> {
    let tail = after.strip_prefix('{')?;
    for (i, b) in tail.bytes().take(513).enumerate() {
        match b {
            b'}' if i > 0 => return Some(&tail[..i]),
            b'{' | b'}' | b'\\' | b'%' => return None,
            _ => {}
        }
    }
    None
}

/// Performs the frozen suite's literal brace/environment checks and returns
/// additional, advisory editor diagnostics. Not a TeX parser or compiler.
pub fn structure(source: &str) -> Result<Structure, &'static str> {
    if source.len() > MAX_SOURCE_BYTES {
        return Err("LaTeX source exceeds 256 KiB.");
    }
    let mut result = Structure {
        balanced_braces: true,
        balanced_environments: true,
        finding_count: 0,
        findings: Vec::new(),
    };
    let mut braces = Vec::new();
    let mut environments = Vec::new();
    let mut definitions = BTreeMap::new();
    let mut references = Vec::new();
    let mut packages = BTreeSet::new();
    let mut needs_ams = None;
    let mut class = None;
    let mut document = None;
    let mut external_bib = false;
    let mut line_num = 0;
    let mut was_cr = false;
    for raw in source.split_inclusive(['\r', '\n']) {
        if was_cr && raw == "\n" {
            was_cr = false;
            continue;
        }
        was_cr = raw.ends_with('\r');
        line_num += 1;
        let line = raw.trim_end_matches(['\r', '\n']);
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'%' => break,
                b'{' => {
                    if braces.len() >= MAX_NESTING {
                        return Err("Brace nesting limit exceeded.");
                    }
                    braces.push(line_num);
                }
                b'}' if braces.pop().is_none() => {
                    result.balanced_braces = false;
                    result.note(line_num, || {
                        "Closing brace has no matching opening brace.".into()
                    });
                }
                b'\\' => {
                    i += 1;
                    let start = i;
                    while bytes.get(i).is_some_and(u8::is_ascii_alphabetic) {
                        i += 1;
                    }
                    if i == start {
                        // Consume a literal control symbol (including \\, \%, \{, or \}).
                        if let Some(ch) = line[i..].chars().next() {
                            i += ch.len_utf8();
                        }
                        continue;
                    }
                    let cmd = &line[start..i];
                    let arg = argument(&line[i..]);
                    match (cmd, arg) {
                        ("begin", Some(name)) => {
                            if environments.len() >= MAX_NESTING {
                                return Err("Environment nesting limit exceeded.");
                            }
                            environments.push((name, line_num));
                            if name == "document" {
                                document = Some(line_num);
                            }
                            if matches!(
                                name,
                                "align" | "align*" | "bmatrix" | "pmatrix" | "gather" | "gather*"
                            ) {
                                needs_ams.get_or_insert(line_num);
                            }
                        }
                        ("end", Some(name)) => {
                            match environments.pop() {
                                Some((open, _)) if open == name => {}
                                Some((open, at)) => {
                                    result.balanced_environments = false;
                                    result.note(line_num, || format!("End of {name} does not match {open} opened on line {at}."));
                                }
                                None => {
                                    result.balanced_environments = false;
                                    result.note(line_num, || {
                                        format!("End of {name} has no matching beginning.")
                                    });
                                }
                            }
                        }
                        ("documentclass", _) => {
                            class = Some(line_num);
                        }
                        ("usepackage", Some(names)) => {
                            packages.extend(names.split(',').map(str::trim));
                        }
                        ("bibliography" | "addbibresource", _) => {
                            external_bib = true;
                        }
                        ("label" | "bibitem", Some(name)) => {
                            if definitions
                                .insert((cmd == "bibitem", name), line_num)
                                .is_some()
                            {
                                result.note(line_num, || format!("Duplicate {cmd} key: {name}."));
                            }
                        }
                        ("ref" | "eqref" | "pageref" | "cite", Some(names)) => {
                            for name in names.split(',').map(str::trim) {
                                if references.len() >= MAX_SYMBOLS {
                                    return Err("Reference limit exceeded.");
                                }
                                references.push((cmd == "cite", name, line_num));
                            }
                        }
                        ("input" | "include" | "includegraphics", _) => {
                            result.note(line_num, || {
                                format!("External resource (\\{cmd}) was not inspected.")
                            });
                        }
                        _ => {}
                    }
                    if definitions.len() + packages.len() > MAX_SYMBOLS {
                        return Err("Symbol limit exceeded.");
                    }
                    continue;
                }
                _ => {}
            }
            i += 1;
        }
    }
    result.balanced_braces &= braces.is_empty();
    for line in braces {
        result.note(line, || {
            "Opening brace has no matching closing brace.".into()
        });
    }
    result.balanced_environments &= environments.is_empty();
    for (name, line) in environments {
        result.note(line, || format!("Environment {name} has no matching end."));
    }
    if let Some(line) = class
        && document.is_none()
    {
        result.note(line, || {
            "Document class present without a literal document environment.".into()
        });
    }
    if let Some(line) = needs_ams
        && class.is_some()
        && !packages.contains("amsmath")
        && !packages.contains("mathtools")
    {
        result.note(line, || "Check amsmath: this document uses an AMS environment but no literal amsmath/mathtools import was found.".into());
    }
    for (bib, name, line) in references {
        if !(definitions.contains_key(&(bib, name)) || bib && external_bib) {
            result.note(line, || {
                format!(
                    "{} key {name} is not defined in this source.",
                    if bib { "Citation" } else { "Reference" }
                )
            });
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn structural_contract_and_locations() {
        let s = structure("% discarded }\\begin{a}\r\n\\begin{a}\\{x\\} \\% \\\\% {\r\\end{b}}")
            .unwrap();
        assert!(!s.balanced_environments && !s.balanced_braces);
        assert_eq!(s.finding_count, 2);
        assert!(s.findings.iter().all(|d| d.line == 3));
        let s = structure(r"\begin{a}\\begin{b}\begin{x*}{é}\end{x*}\end{a}").unwrap();
        assert!(s.balanced_braces && s.balanced_environments);
    }
    #[test]
    fn advisory_checks_do_not_change_benchmark_flags() {
        let s = structure(r"\documentclass{article}\begin{document}\begin{align}x\end{align}\ref{x}\cite{y}\label{z}\label{z}\end{document}").unwrap();
        assert!(s.balanced_braces && s.balanced_environments);
        assert_eq!(s.finding_count, 4);
        assert!(
            structure(r"\ref{x}\label{x}\cite{y}\bibliography{external}")
                .unwrap()
                .findings
                .is_empty()
        );
    }
    #[test]
    fn diagnostics_and_inputs_have_budgets() {
        let s = structure(&"}".repeat(9000)).unwrap();
        assert_eq!(s.findings.len(), MAX_DISPLAY);
        assert_eq!(s.finding_count, 9000);
        assert!(structure(&"{".repeat(MAX_NESTING + 1)).is_err());
        assert!(structure(&"x".repeat(MAX_SOURCE_BYTES + 1)).is_err());
    }
}
