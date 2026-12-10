//! Optional isolated, single-file pdfLaTeX compilation. Never invoke a host TeX
//! engine directly. A successful compilation is not a mathematical correctness score.

#[derive(Debug)]
pub struct CompiledDocument {
    pub pdf: Vec<u8>,
    pub diagnostics: String,
}

pub const MAX_SOURCE_BYTES: usize = 512 * 1024;
#[cfg(target_os = "linux")]
const MAX_PDF: usize = 8 * 1024 * 1024;

pub fn compile(source: &str) -> Result<CompiledDocument, String> {
    if source.is_empty() || source.len() > MAX_SOURCE_BYTES || source.contains('\0') {
        return Err("Compilation requires 1 to 524288 UTF-8 bytes without NUL characters.".into());
    }
    #[cfg(target_os = "linux")]
    {
        linux::compile(source)
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err("Isolated TeX compilation is unavailable on this platform. Source editing and structural diagnostics remain available.".into())
    }
}

#[cfg(target_os = "linux")]
mod linux {
    use super::*;
    use std::{
        io::{Read, Write},
        path::Path,
        process::{Command, Stdio},
        time::{Duration, Instant},
    };

    // Fixed script only: neither the document nor a user-controlled filename is interpolated.
    // Do not ingest a PDF as executable content, or automatically open it in a host viewer.
    const SCRIPT: &str = "/bin/pdftex -fmt=pdflatex -no-shell-escape -no-parse-first-line -interaction=nonstopmode -halt-on-error -file-line-error document.tex >&2 || exit 42; exec /bin/openssl enc -none -in document.pdf";
    fn drain(mut r: impl Read, max: usize) -> std::io::Result<(Vec<u8>, bool)> {
        let mut kept = Vec::new();
        let mut buf = [0; 8192];
        let mut truncated = false;
        loop {
            let n = r.read(&mut buf)?;
            if n == 0 {
                return Ok((kept, truncated));
            }
            let count = n.min(max - kept.len());
            kept.extend_from_slice(&buf[..count]);
            truncated |= count < n;
        }
    }
    fn command(input: &Path) -> Result<Command, String> {
        // Only admin-installed executables at fixed paths and system TeX trees. In particular
        // no PATH lookup, ambient LD_*, TEX*, HOME, config files, sockets, /proc, /sys, or /home.
        for path in [
            "/usr/bin/prlimit",
            "/usr/bin/bwrap",
            "/usr/bin/dash",
            "/usr/bin/openssl",
            "/usr/bin/pdftex",
        ] {
            if !Path::new(path).is_file() {
                return Err(format!(
                    "Isolated compiler unavailable: missing {path}. No host fallback was run."
                ));
            }
        }
        let mut c = Command::new("/usr/bin/prlimit");
        c.env_clear().args([
            "--as=536870912",
            "--cpu=12",
            "--fsize=8388608",
            "--nofile=64",
            "--core=0",
            "--",
            "/usr/bin/bwrap",
            "--unshare-all",
            "--unshare-user",
            "--unshare-net",
            "--unshare-pid",
            "--disable-userns",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            "--clearenv",
        ]);
        // Shared libraries (not /usr/bin), distro TeX formats/fonts/settings, and three
        // fixed executables only. All host mounts are read-only. Work files are private tmpfs.
        for path in [
            "/lib",
            "/lib64",
            "/usr/lib",
            "/usr/share/texlive",
            "/usr/share/texmf",
            "/usr/share/fonts",
            "/usr/share/tex-common",
            "/var/lib/texmf",
            "/etc/texmf",
            "/etc/fonts",
        ] {
            if Path::new(path).is_dir() {
                c.args(["--ro-bind", path, path]);
            }
        }
        c.args([
            "--ro-bind",
            "/usr/bin/dash",
            "/bin/sh",
            "--ro-bind",
            "/usr/bin/openssl",
            "/bin/openssl",
            "--ro-bind",
            "/usr/bin/pdftex",
            "/bin/pdftex",
            "--ro-bind",
            "/dev/null",
            "/dev/null",
            "--size",
            "33554432",
            "--tmpfs",
            "/work",
            "--ro-bind",
        ])
        .arg(input)
        .arg("/work/document.tex")
        .args([
            "--remount-ro",
            "/",
            "--chdir",
            "/work",
            "--setenv",
            "PATH",
            "/bin",
            "--setenv",
            "HOME",
            "/work",
            "--setenv",
            "TEXMFCNF",
            "/etc/texmf/web2c:/usr/share/texlive/texmf-dist/web2c",
            "--setenv",
            "openin_any",
            "p",
            "--setenv",
            "openout_any",
            "p",
            "--setenv",
            "shell_escape",
            "f",
            "--setenv",
            "MKTEXPK",
            "0",
            "--setenv",
            "MKTEXTFM",
            "0",
            "--setenv",
            "MKTEXFMT",
            "0",
            "--",
            "/bin/sh",
            "-c",
            SCRIPT,
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        Ok(c)
    }
    pub(super) fn compile(source: &str) -> Result<CompiledDocument, String> {
        let mut input = tempfile::NamedTempFile::new().map_err(|e| e.to_string())?;
        input
            .write_all(source.as_bytes())
            .map_err(|e| e.to_string())?;
        input.flush().map_err(|e| e.to_string())?;
        let mut child = command(input.path())?
            .spawn()
            .map_err(|e| format!("Cannot start isolated compiler: {e}"))?;
        let pdf = child.stdout.take().expect("piped stdout");
        let errors = child.stderr.take().expect("piped stderr");
        std::thread::scope(|s| {
            let pdf = s.spawn(|| drain(pdf, MAX_PDF));
            let errors = s.spawn(|| drain(errors, 32 * 1024));
            let start = Instant::now();
            let status = loop {
                match child.try_wait() {
                    Ok(Some(st)) => break st,
                    Ok(None) if start.elapsed() < Duration::from_secs(20) => {
                        std::thread::sleep(Duration::from_millis(25))
                    }
                    other => {
                        let _ = child.kill();
                        let _ = child.wait();
                        return Err(match other {
                            Err(e) => format!("Isolated compiler wait failed: {e}"),
                            _ => "Compilation stopped: 20-second wall-time limit.".into(),
                        });
                    }
                }
            };
            let (pdf, over) = pdf
                .join()
                .map_err(|_| "PDF reader stopped")?
                .map_err(|e| e.to_string())?;
            let (log, cut) = errors
                .join()
                .map_err(|_| "Diagnostic reader stopped")?
                .map_err(|e| e.to_string())?;
            let mut diagnostics = String::from_utf8_lossy(&log)
                .replace(input.path().to_string_lossy().as_ref(), "[document]");
            if cut {
                diagnostics.push_str("\n[diagnostics truncated]");
            }
            if status.code() == Some(42)
                && diagnostics
                    .lines()
                    .any(|l| l.starts_with("./document.tex:") || l.starts_with("document.tex:"))
            {
                return Err(format!("TeX reported:\n{diagnostics}"));
            }
            if !status.success() {
                return Err(format!("Isolated TeX failed ({status}):\n{diagnostics}"));
            }
            if over || !pdf.starts_with(b"%PDF-") {
                return Err("Compiler did not return a bounded PDF.".into());
            }
            Ok(CompiledDocument { pdf, diagnostics })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_invalid_input_before_tool_lookup() {
        for s in [
            "".to_owned(),
            "x\0y".into(),
            "a".repeat(MAX_SOURCE_BYTES + 1),
        ] {
            assert!(compile(&s).unwrap_err().contains("UTF-8"));
        }
    }
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "requires admin-installed Linux pdfLaTeX, bubblewrap and enabled unprivileged namespaces"]
    fn isolated_tex_live_check() {
        let ok = compile(r"\documentclass{article}\begin{document}Hello\end{document}").unwrap();
        assert!(ok.pdf.starts_with(b"%PDF-"));
        let err =
            compile(r"\documentclass{article}\begin{document}\undefinedqmlcommand\end{document}")
                .unwrap_err();
        assert!(err.contains("Undefined control sequence"), "{err}");
        let path = tempfile::NamedTempFile::new().unwrap();
        let guarded = format!(
            r"\documentclass{{article}}\begin{{document}}\ifnum\pdfshellescape=0 Safe\else\errmessage{{Shell escape enabled}}\fi\IfFileExists{{{}}}{{\errmessage{{Host file visible}}}}{{Private}}\end{{document}}",
            path.path().display()
        );
        assert!(compile(&guarded).unwrap().pdf.starts_with(b"%PDF-"));
    }
}
