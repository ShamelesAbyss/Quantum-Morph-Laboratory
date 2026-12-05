//! Native Rust Markdown tables and LaTeX mathematical expression renderer for Q-Synapse.

use crate::theme;
use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MdBlock<'a> {
    Code {
        lang: &'a str,
        body: String,
    },
    MathBlock(String),
    Table {
        headers: Vec<String>,
        rows: Vec<Vec<String>>,
    },
    Heading {
        level: u8,
        text: &'a str,
    },
    Bullet(&'a str),
    Spacer,
    Paragraph(&'a str),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InlineRun {
    Text(String),
    Bold(String),
    Code(String),
    Math(String),
}

fn is_table_separator(line: &str) -> bool {
    let trimmed = line.trim();
    if !trimmed.contains('|') || !trimmed.contains('-') {
        return false;
    }
    trimmed.trim_matches('|').split('|').all(|cell| {
        let c = cell.trim();
        !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':')
    })
}

fn split_table_row(line: &str) -> Vec<String> {
    line.trim()
        .trim_start_matches('|')
        .trim_end_matches('|')
        .split('|')
        .map(|s| s.trim().to_owned())
        .collect()
}

pub fn parse_markdown_blocks(markdown: &str) -> Vec<MdBlock<'_>> {
    let lines: Vec<&str> = markdown.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0usize;

    while i < lines.len() {
        let line = lines[i];
        let trimmed = line.trim();

        // Fenced code blocks
        if let Some(fence) = trimmed.strip_prefix("```") {
            let lang = fence.trim();
            i += 1;
            let mut body = String::new();
            while i < lines.len() && !lines[i].trim_start().starts_with("```") {
                body.push_str(lines[i]);
                body.push('\n');
                i += 1;
            }
            if i < lines.len() {
                i += 1;
            }
            blocks.push(MdBlock::Code { lang, body });
            continue;
        }

        // Display math: $$ ... $$ (single-line or multi-line)
        if let Some(after_open) = trimmed.strip_prefix("$$") {
            if let Some(single) = after_open.strip_suffix("$$")
                && !after_open.is_empty()
                && !after_open.trim().is_empty()
                && after_open.len() >= 2
            {
                blocks.push(MdBlock::MathBlock(single.trim().to_owned()));
                i += 1;
                continue;
            }
            let mut tex = String::from(after_open.trim());
            i += 1;
            while i < lines.len() {
                let ltrim = lines[i].trim();
                if let Some(before_close) = ltrim.strip_suffix("$$") {
                    if !tex.is_empty() && !before_close.trim().is_empty() {
                        tex.push('\n');
                    }
                    tex.push_str(before_close.trim());
                    i += 1;
                    break;
                }
                if !tex.is_empty() {
                    tex.push('\n');
                }
                tex.push_str(ltrim);
                i += 1;
            }
            blocks.push(MdBlock::MathBlock(tex));
            continue;
        }

        // Display math: \[ ... \]
        if let Some(after_open) = trimmed.strip_prefix(r"\[") {
            if let Some(single) = after_open.strip_suffix(r"\]") {
                blocks.push(MdBlock::MathBlock(single.trim().to_owned()));
                i += 1;
                continue;
            }
            let mut tex = String::from(after_open.trim());
            i += 1;
            while i < lines.len() {
                let ltrim = lines[i].trim();
                if let Some(before_close) = ltrim.strip_suffix(r"\]") {
                    if !tex.is_empty() && !before_close.trim().is_empty() {
                        tex.push('\n');
                    }
                    tex.push_str(before_close.trim());
                    i += 1;
                    break;
                }
                if !tex.is_empty() {
                    tex.push('\n');
                }
                tex.push_str(ltrim);
                i += 1;
            }
            blocks.push(MdBlock::MathBlock(tex));
            continue;
        }

        // Markdown pipe table (header + separator + rows)
        if trimmed.contains('|') && i + 1 < lines.len() && is_table_separator(lines[i + 1]) {
            let headers = split_table_row(line);
            i += 2;
            let mut rows = Vec::new();
            while i < lines.len() {
                let rtrim = lines[i].trim();
                if rtrim.is_empty() || !rtrim.contains('|') || rtrim.starts_with('#') {
                    break;
                }
                let mut row = split_table_row(lines[i]);
                row.resize(headers.len(), String::new());
                rows.push(row);
                i += 1;
            }
            blocks.push(MdBlock::Table { headers, rows });
            continue;
        }

        if let Some(heading) = line.strip_prefix("### ") {
            blocks.push(MdBlock::Heading {
                level: 3,
                text: heading,
            });
        } else if let Some(heading) = line.strip_prefix("## ") {
            blocks.push(MdBlock::Heading {
                level: 2,
                text: heading,
            });
        } else if let Some(heading) = line.strip_prefix("# ") {
            blocks.push(MdBlock::Heading {
                level: 1,
                text: heading,
            });
        } else if let Some(item) = line.strip_prefix("- ").or_else(|| line.strip_prefix("* ")) {
            blocks.push(MdBlock::Bullet(item));
        } else if trimmed.is_empty() {
            blocks.push(MdBlock::Spacer);
        } else {
            blocks.push(MdBlock::Paragraph(line));
        }
        i += 1;
    }

    blocks
}

fn find_inline_math(text: &str) -> Option<(usize, usize, &str)> {
    // Check both \( ... \) and $ ... $ and pick the earliest valid match.
    let paren = text.find(r"\(").and_then(|start| {
        text[start + 2..].find(r"\)").map(|end_rel| {
            (
                start,
                start + 2 + end_rel + 2,
                &text[start + 2..start + 2 + end_rel],
            )
        })
    });

    let mut search_from = 0usize;
    let mut dollar = None;
    while let Some(rel) = text[search_from..].find('$') {
        let start = search_from + rel;
        // Skip escaped \$ or display $$
        if (start > 0 && text.as_bytes()[start - 1] == b'\\') || text[start..].starts_with("$$") {
            search_from = start + 1;
            continue;
        }
        if let Some(end_rel) = text[start + 1..].find('$') {
            let inner = &text[start + 1..start + 1 + end_rel];
            let valid_delims =
                !inner.is_empty() && !inner.starts_with(' ') && !inner.ends_with(' ');
            // Avoid mistaking prose currency like "$28 + $18" for math unless TeX/math tokens appear.
            let starts_digit = inner.chars().next().is_some_and(|c| c.is_ascii_digit());
            let has_math_cue = inner.contains('\\')
                || inner.contains('^')
                || inner.contains('_')
                || inner.contains('=')
                || inner.contains('{');
            if valid_delims && (!starts_digit || has_math_cue) && !inner.contains('\n') {
                dollar = Some((start, start + 1 + end_rel + 1, inner));
                break;
            }
        }
        search_from = start + 1;
    }

    match (paren, dollar) {
        (Some(p), Some(d)) => Some(if p.0 <= d.0 { p } else { d }),
        (Some(p), None) => Some(p),
        (None, Some(d)) => Some(d),
        (None, None) => None,
    }
}

pub fn split_inline_runs(line: &str) -> Vec<InlineRun> {
    let mut runs = Vec::new();
    let mut rest = line;
    while !rest.is_empty() {
        let bold_at = rest.find("**").map(|i| (i, 0usize, i + 2, ""));
        let code_at = rest.find('`').map(|i| (i, 1usize, i + 1, ""));
        let math_at = find_inline_math(rest).map(|(s, e, inner)| (s, 2usize, e, inner));

        let next = [bold_at, code_at, math_at]
            .into_iter()
            .flatten()
            .min_by_key(|t| (t.0, t.1));

        let Some((idx, kind, end_hint, math_inner)) = next else {
            runs.push(InlineRun::Text(rest.to_owned()));
            break;
        };
        if idx > 0 {
            runs.push(InlineRun::Text(rest[..idx].to_owned()));
        }
        if kind == 2 {
            runs.push(InlineRun::Math(latex_to_unicode(math_inner)));
            rest = &rest[end_hint..];
        } else {
            let delim = if kind == 0 { "**" } else { "`" };
            let content_start = idx + delim.len();
            if let Some(rel_end) = rest[content_start..].find(delim) {
                let end = content_start + rel_end;
                let inner = &rest[content_start..end];
                if kind == 0 {
                    runs.push(InlineRun::Bold(inner.to_owned()));
                } else {
                    runs.push(InlineRun::Code(inner.to_owned()));
                }
                rest = &rest[end + delim.len()..];
            } else {
                runs.push(InlineRun::Text(delim.to_owned()));
                rest = &rest[content_start..];
            }
        }
    }
    runs
}

fn read_braced_group(s: &str, start: usize) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    let mut i = start;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() {
        return None;
    }
    if bytes[i] == b'{' {
        let mut depth = 0usize;
        let content_start = i + 1;
        for (off, ch) in s[i..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some((s[content_start..i + off].to_owned(), i + off + 1));
                    }
                }
                _ => {}
            }
        }
        None
    } else {
        let mut chars = s[i..].chars();
        let ch = chars.next()?;
        Some((ch.to_string(), i + ch.len_utf8()))
    }
}

fn to_superscript_char(c: char) -> Option<char> {
    Some(match c {
        '0' => '⁰',
        '1' => '¹',
        '2' => '²',
        '3' => '³',
        '4' => '⁴',
        '5' => '⁵',
        '6' => '⁶',
        '7' => '⁷',
        '8' => '⁸',
        '9' => '⁹',
        '+' => '⁺',
        '-' => '⁻',
        '=' => '⁼',
        '(' => '⁽',
        ')' => '⁾',
        'n' => 'ⁿ',
        'i' => 'ⁱ',
        _ => return None,
    })
}

fn to_subscript_char(c: char) -> Option<char> {
    Some(match c {
        '0' => '₀',
        '1' => '₁',
        '2' => '₂',
        '3' => '₃',
        '4' => '₄',
        '5' => '₅',
        '6' => '₆',
        '7' => '₇',
        '8' => '₈',
        '9' => '₉',
        '+' => '₊',
        '-' => '₋',
        '=' => '₌',
        '(' => '₍',
        ')' => '₎',
        'a' => 'ₐ',
        'e' => 'ₑ',
        'h' => 'ₕ',
        'i' => 'ᵢ',
        'j' => 'ⱼ',
        'k' => 'ₖ',
        'l' => 'ₗ',
        'm' => 'ₘ',
        'n' => 'ₙ',
        'o' => 'ₒ',
        'p' => 'ₚ',
        'r' => 'ᵣ',
        's' => 'ₛ',
        't' => 'ₜ',
        'u' => 'ᵤ',
        'v' => 'ᵥ',
        'x' => 'ₓ',
        _ => return None,
    })
}

fn format_script(inner: &str, sup: bool) -> String {
    let converted = latex_to_unicode(inner);
    let mapped: Option<String> = converted
        .chars()
        .map(|c| {
            if c == ' ' {
                Some(' ')
            } else if sup {
                to_superscript_char(c)
            } else {
                to_subscript_char(c)
            }
        })
        .collect();
    match mapped {
        Some(s) => s,
        None => {
            let marker = if sup { '^' } else { '_' };
            if converted.chars().count() == 1 {
                format!("{marker}{converted}")
            } else {
                format!("{marker}({converted})")
            }
        }
    }
}

fn tex_command_symbol(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" | "varepsilon" => "ε",
        "zeta" => "ζ",
        "eta" => "η",
        "theta" | "vartheta" => "θ",
        "iota" => "ι",
        "kappa" => "κ",
        "lambda" => "λ",
        "mu" => "μ",
        "nu" => "ν",
        "xi" => "ξ",
        "pi" | "varpi" => "π",
        "rho" => "ρ",
        "sigma" | "varsigma" => "σ",
        "tau" => "τ",
        "upsilon" => "υ",
        "phi" | "varphi" => "φ",
        "chi" => "χ",
        "psi" => "ψ",
        "omega" => "ω",
        "Gamma" => "Γ",
        "Delta" => "Δ",
        "Theta" => "Θ",
        "Lambda" => "Λ",
        "Xi" => "Ξ",
        "Pi" => "Π",
        "Sigma" => "Σ",
        "Phi" => "Φ",
        "Psi" => "Ψ",
        "Omega" => "Ω",
        "times" => "×",
        "cdot" => "·",
        "div" => "÷",
        "pm" => "±",
        "mp" => "∓",
        "leq" | "le" => "≤",
        "geq" | "ge" => "≥",
        "neq" | "ne" => "≠",
        "approx" => "≈",
        "equiv" => "≡",
        "sim" => "∼",
        "propto" => "∝",
        "infty" => "∞",
        "partial" => "∂",
        "nabla" => "∇",
        "sum" => "∑",
        "prod" => "∏",
        "int" => "∫",
        "to" | "rightarrow" => "→",
        "leftarrow" => "←",
        "leftrightarrow" => "↔",
        "Rightarrow" | "implies" => "⇒",
        "Leftarrow" => "⇐",
        "Leftrightarrow" | "iff" => "⇔",
        "mapsto" => "↦",
        "in" => "∈",
        "notin" => "∉",
        "subset" => "⊂",
        "subseteq" => "⊆",
        "cup" => "∪",
        "cap" => "∩",
        "emptyset" | "varnothing" => "∅",
        "forall" => "∀",
        "exists" => "∃",
        "neg" | "lnot" => "¬",
        "land" | "wedge" => "∧",
        "lor" | "vee" => "∨",
        "oplus" => "⊕",
        "otimes" => "⊗",
        "dots" | "ldots" | "cdots" => "…",
        "ell" => "ℓ",
        "hbar" => "ℏ",
        "mathbb" | "mathbf" | "mathrm" | "mathit" | "mathcal" | "text" | "operatorname" => "",
        "left" | "right" | "big" | "Big" => "",
        "quad" => "  ",
        "qquad" => "    ",
        "," | ";" | ":" => " ",
        "!" => "",
        "{" => "{",
        "}" => "}",
        "|" => "‖",
        _ => return None,
    })
}

/// Convert TeX inline/display source into clean readable Unicode mathematics.
pub fn latex_to_unicode(expr: &str) -> String {
    let mut out = String::with_capacity(expr.len());
    let mut i = 0usize;
    let bytes = expr.as_bytes();

    while i < bytes.len() {
        let ch = expr[i..].chars().next().unwrap();
        if ch == '\\' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
                out.push_str(" ; ");
                i += 2;
                continue;
            }
            let rest = &expr[i + 1..];
            let cmd_len = rest
                .char_indices()
                .take_while(|(_, c)| c.is_ascii_alphabetic())
                .last()
                .map(|(idx, c)| idx + c.len_utf8())
                .unwrap_or_else(|| rest.chars().next().map_or(0, char::len_utf8));
            if cmd_len == 0 {
                i += 1;
                continue;
            }
            let cmd = &rest[..cmd_len];
            let after_cmd = i + 1 + cmd_len;

            if matches!(cmd, "frac" | "dfrac" | "tfrac")
                && let Some((num, after_num)) = read_braced_group(expr, after_cmd)
                && let Some((den, after_den)) = read_braced_group(expr, after_num)
            {
                let n = latex_to_unicode(&num);
                let d = latex_to_unicode(&den);
                let n_wrap = if n.contains(' ') { format!("({n})") } else { n };
                let d_wrap = if d.contains(' ') { format!("({d})") } else { d };
                out.push_str(&format!("{n_wrap}/{d_wrap}"));
                i = after_den;
                continue;
            }
            if cmd == "sqrt"
                && let Some((inner, after_inner)) = read_braced_group(expr, after_cmd)
            {
                let val = latex_to_unicode(&inner);
                out.push_str(&format!("√({val})"));
                i = after_inner;
                continue;
            }
            if matches!(cmd, "hat" | "tilde" | "bar" | "vec" | "dot" | "boxed")
                && let Some((inner, after_inner)) = read_braced_group(expr, after_cmd)
            {
                let val = latex_to_unicode(&inner);
                match cmd {
                    "hat" => out.push_str(&format!("{val}\u{0302}")),
                    "bar" => out.push_str(&format!("{val}\u{0304}")),
                    "tilde" => out.push_str(&format!("{val}\u{0303}")),
                    "vec" => out.push_str(&format!("{val}\u{20D7}")),
                    "dot" => out.push_str(&format!("{val}\u{0307}")),
                    _ => out.push_str(&format!("[{val}]")),
                }
                i = after_inner;
                continue;
            }
            if matches!(cmd, "begin" | "end")
                && let Some((env, after_env)) = read_braced_group(expr, after_cmd)
            {
                if env.contains("matrix") {
                    out.push(if cmd == "begin" { '[' } else { ']' });
                }
                i = after_env;
                continue;
            }
            if let Some(sym) = tex_command_symbol(cmd) {
                out.push_str(sym);
                i = after_cmd;
                continue;
            }
            out.push_str(cmd);
            i = after_cmd;
            continue;
        }

        if (ch == '^' || ch == '_')
            && let Some((group, after_group)) = read_braced_group(expr, i + 1)
        {
            out.push_str(&format_script(&group, ch == '^'));
            i = after_group;
            continue;
        }

        if ch == '&' {
            out.push_str("  ");
            i += 1;
            continue;
        }
        if ch != '{' && ch != '}' {
            out.push(ch);
        }
        i += ch.len_utf8();
    }

    // Collapse multiple spaces cleanly while preserving intended spacing.
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn top_level_fraction(tex: &str) -> Option<(String, String)> {
    let trimmed = tex.trim();
    for prefix in [r"\frac", r"\dfrac", r"\tfrac"] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let offset = trimmed.len() - rest.len();
            if let Some((num, after_num)) = read_braced_group(trimmed, offset)
                && let Some((den, after_den)) = read_braced_group(trimmed, after_num)
                && trimmed[after_den..].trim().is_empty()
            {
                return Some((latex_to_unicode(&num), latex_to_unicode(&den)));
            }
        }
    }
    None
}

/// Render a display math block (`$$ ... $$` or `\[ ... \]`) cleanly inside chat.
pub fn show_math_block(ui: &mut egui::Ui, tex: &str) {
    egui::Frame::new()
        .fill(Color32::from_rgb(13, 18, 34))
        .stroke(Stroke::new(1.0_f32, theme::BORDER_GLOW))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(14, 10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if let Some((num, den)) = top_level_fraction(tex) {
                    ui.vertical(|ui| {
                        ui.label(
                            RichText::new(num)
                                .monospace()
                                .size(16.0)
                                .color(Color32::from_rgb(152, 238, 252)),
                        );
                        ui.separator();
                        ui.label(
                            RichText::new(den)
                                .monospace()
                                .size(16.0)
                                .color(Color32::from_rgb(152, 238, 252)),
                        );
                    });
                } else {
                    ui.label(
                        RichText::new(latex_to_unicode(tex))
                            .monospace()
                            .size(16.0)
                            .color(Color32::from_rgb(152, 238, 252)),
                    );
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Copy TeX").clicked() {
                        ui.ctx().copy_text(tex.to_owned());
                    }
                });
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_tex_symbols_fractions_and_scripts() {
        let out = latex_to_unicode(r"\frac{\alpha_0^2 + \beta}{n_i} \approx \sum \nabla f(x)");
        assert!(out.contains("α₀²"), "unexpected output: {out}");
        assert!(out.contains("β"), "unexpected output: {out}");
        assert!(out.contains("nᵢ"), "unexpected output: {out}");
        assert!(out.contains("≈ ∑ ∇"), "unexpected output: {out}");
    }

    #[test]
    fn splits_inline_math_without_corrupting_currency() {
        let currency = split_inline_runs("Sarah spent $28 + $18 = $46 cleanly.");
        assert_eq!(
            currency,
            vec![InlineRun::Text(
                "Sarah spent $28 + $18 = $46 cleanly.".to_owned()
            )]
        );

        let math = split_inline_runs(r"Energy $E = mc^2$ and root \(\sqrt{x}\).");
        assert!(math.contains(&InlineRun::Math("E = mc²".to_owned())));
        assert!(math.contains(&InlineRun::Math("√(x)".to_owned())));
    }

    #[test]
    fn parses_markdown_tables_and_display_math_blocks() {
        let doc =
            "# Results\n| Model | BPP |\n| --- | --- |\n| QMR-200 | 2.00 |\n$$\n\\frac{a}{b}\n$$\n";
        let blocks = parse_markdown_blocks(doc);
        assert!(matches!(
            blocks[0],
            MdBlock::Heading {
                level: 1,
                text: "Results"
            }
        ));
        assert!(matches!(blocks[1], MdBlock::Table { .. }));
        assert!(matches!(blocks[2], MdBlock::MathBlock(ref m) if m == r"\frac{a}{b}"));
    }
}
