//! Bounded, original calibration samples. They are not benchmark cases or fine-tuning data.
use std::{io::Read, path::Path};
pub fn samples(name: &str, custom: Option<&Path>, general: &[&str]) -> Result<Vec<String>, String> {
    if name != "custom" && custom.is_some() {
        return Err("--calibration-file requires --calibration-corpus custom".into());
    }
    let rows = match name {
        "general" => general.to_vec(),
        "coding" => vec![
            "A borrow cannot outlive the memory it refers to.",
            "fn squared(x: i64) -> i64 { x * x }",
            "A stable sort preserves the relative order of equal keys.",
            "Result<T,E> distinguishes success from a typed error.",
        ],
        "scientific" => vec![
            "A length measurement has units and an uncertainty.",
            "Independent observations permit an estimate of sampling variance.",
            "Conservation of momentum constrains a closed system.",
            "Precision and accuracy describe different errors.",
        ],
        "latex" => vec![
            r"Use \emph{emphasis} for a short phrase.",
            r"Write $u_n = n^{-2}$ for a sequence.",
            r"\subsection{Observations} introduces a numbered subsection.",
            r"\begin{itemize}\item A bounded observation.\end{itemize}",
        ],
        "custom" => {
            let p =
                custom.ok_or("custom calibration needs --calibration-file PATH (UTF-8 lines)")?;
            if !std::fs::symlink_metadata(p).is_ok_and(|m| m.is_file() && m.len() <= 32768) {
                return Err("Expected a regular UTF-8 corpus file of at most 32 KiB.".into());
            }
            let mut s = String::new();
            std::fs::File::open(p)
                .and_then(|f| f.take(32769).read_to_string(&mut s))
                .map_err(|e| e.to_string())?;
            let v: Vec<_> = s
                .lines()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect();
            if s.len() > 32768
                || v.is_empty()
                || v.len() > 64
                || v.iter().any(|s| s.len() > 2048 || s.contains('\0'))
            {
                return Err(
                    "Custom corpus: 1–64 nonempty lines, max 2048 bytes/line and 32 KiB total."
                        .into(),
                );
            }
            return Ok(v);
        }
        _ => {
            return Err(
                "Expected general, coding, scientific, latex or custom calibration corpus.".into(),
            );
        }
    };
    Ok(rows.into_iter().map(str::to_owned).collect())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_accidental_fallback() {
        assert!(samples("invalid", None, &[]).is_err());
        assert!(samples("custom", None, &[]).is_err());
        assert!(samples("latex", Some(Path::new("x")), &[]).is_err());
        assert_eq!(
            samples("general", None, &["baseline"]).unwrap(),
            ["baseline"]
        );
    }
}
