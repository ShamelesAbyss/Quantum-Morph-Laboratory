//! Authoritative release identity shared by the CLI, desktop application and campaign records.
//!
//! The version comes from the workspace `Cargo.toml`. The project and release names are
//! maintained only here; a test keeps them consistent with `RELEASE_NOTES.md` and the
//! version-specific notes under `docs/releases/`.

/// Semantic version of this build (workspace `Cargo.toml`).
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
/// Program (milestone series) this release belongs to.
pub const PROJECT: &str = "PROJECT CONVERGENCE";
/// Release title as published in `RELEASE_NOTES.md` (`# v<VERSION> | <RELEASE_TITLE>`).
pub const RELEASE_TITLE: &str = "CONVERGENCE: Refinement";

/// Short identity label, e.g. `v0.10.1 PROJECT CONVERGENCE`.
pub fn identity_label() -> String {
    format!("v{VERSION} {PROJECT}")
}

/// Full release heading, e.g. `v0.10.1 | CONVERGENCE: Refinement`.
pub fn release_heading() -> String {
    format!("v{VERSION} | {RELEASE_TITLE}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn first_heading(path: &std::path::Path) -> String {
        let text =
            std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        text.lines()
            .find(|l| l.starts_with("# "))
            .unwrap_or_default()
            .trim_start_matches("# ")
            .trim()
            .to_owned()
    }

    #[test]
    fn release_identity_matches_release_notes() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        assert_eq!(
            first_heading(&root.join("RELEASE_NOTES.md")),
            release_heading()
        );
        assert_eq!(
            first_heading(&root.join("docs/releases").join(format!("v{VERSION}.md"))),
            release_heading()
        );
    }

    #[test]
    fn identity_label_has_version_and_project() {
        assert_eq!(identity_label(), format!("v{VERSION} PROJECT CONVERGENCE"));
    }
}
