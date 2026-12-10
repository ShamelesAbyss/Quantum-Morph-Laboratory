//! Discover a bundled CLI without consulting the working directory or PATH. Probe the
//! actual selected file before using it. This is a compatibility check for trusted
//! local software, not authentication: verify the package checksum before installation.

use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub const ENGINE_FILENAME: &str = if cfg!(windows) { "qml.exe" } else { "qml" };
const MAX_REPLY: usize = 2048;
const TIMEOUT: Duration = Duration::from_secs(3);

/// Wire format of `qml version --json`. Change the protocol when incompatible CLI
/// argument, event or result semantics change, even for an unpublished development build.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineIdentity<'a> {
    pub program: &'a str,
    pub version: &'a str,
    pub engine_protocol: u32,
}

pub const EXPECTED: EngineIdentity<'static> = EngineIdentity {
    program: "qml",
    version: qml_core::release::VERSION,
    engine_protocol: 1,
};

fn sibling_of(desktop: &Path) -> Option<PathBuf> {
    // Never implicitly execute a binary from a parent directory, PATH, or CWD.
    // Cargo builds place both runnable binaries alongside one another, just like packages.
    let path = desktop.parent()?.join(ENGINE_FILENAME);
    path.is_file().then_some(path)
}

pub fn locate_qml_executable() -> Option<PathBuf> {
    sibling_of(&std::env::current_exe().ok()?)
}

pub fn installation_hint() -> String {
    format!(
        "Use the {} from the same Windows Portable ZIP or Linux archive as the desktop (expected qml {}, engine protocol {}). Extract both together, or select that trusted executable in Q-Forge > Advanced Research Campaigns.",
        ENGINE_FILENAME, EXPECTED.version, EXPECTED.engine_protocol
    )
}

fn check_reply(bytes: &[u8]) -> Result<(), String> {
    let reply: EngineIdentity<'_> = serde_json::from_slice(bytes)
        .map_err(|_| "invalid identity response to `version --json`".to_string())?;
    if reply.program != EXPECTED.program {
        return Err("the selected program did not identify itself as the qml CLI".into());
    }
    if reply != EXPECTED {
        // Never echo arbitrary multi-line output or terminal escapes from a selected file.
        let version = if !reply.version.is_empty()
            && reply.version.len() <= 64
            && reply
                .version
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b".-+".contains(&b))
        {
            reply.version
        } else {
            "<invalid>"
        };
        return Err(format!(
            "found qml {version}, engine protocol {}",
            reply.engine_protocol
        ));
    }
    Ok(())
}

/// Build a command without a shell or a transient console window in a GUI release.
pub(crate) fn engine_command(absolute_exe: &Path) -> Command {
    #[allow(unused_mut)]
    let mut cmd = Command::new(absolute_exe);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

fn stop(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn probe(path: &Path, timeout: Duration) -> Result<(), String> {
    let mut child = engine_command(path)
        .args(["version", "--json"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("cannot execute version probe: {e}"))?;
    let deadline = Instant::now() + timeout;
    let stdout = child.stdout.take().expect("stdout configured as piped");
    let (send, receive) = std::sync::mpsc::sync_channel(1);
    let reader = std::thread::Builder::new()
        .name("qml-identity".into())
        .spawn(move || {
            let mut bytes = Vec::new();
            let result = stdout
                .take((MAX_REPLY + 1) as u64)
                .read_to_end(&mut bytes)
                .map(|_| bytes);
            let _ = send.send(result);
        });
    if let Err(e) = reader {
        stop(&mut child);
        return Err(format!("cannot start version probe reader: {e}"));
    }
    let result = (|| {
        let bytes = receive
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .map_err(|_| "version probe did not finish in time".to_string())?
            .map_err(|e| format!("cannot read version probe: {e}"))?;
        if bytes.len() > MAX_REPLY {
            return Err("oversized identity response to `version --json`".into());
        }
        loop {
            if let Some(status) = child
                .try_wait()
                .map_err(|e| format!("version probe failed: {e}"))?
            {
                if !status.success() {
                    return Err(format!(
                        "`version --json` exited with {status}; this may be an older CLI"
                    ));
                }
                return check_reply(&bytes);
            }
            if Instant::now() >= deadline {
                return Err("version probe did not finish in time".into());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    })();
    if result.is_err() {
        stop(&mut child);
    }
    result
}

/// Verify this specific file, returning its absolute canonical path for the real command.
/// A selection that fails is never replaced with a different executable.
pub fn verify_engine(selected: &Path) -> Result<PathBuf, String> {
    let verify = || {
        let path = selected
            .canonicalize()
            .map_err(|e| format!("file unavailable: {e}"))?;
        if !path.is_file() {
            return Err("not an executable file".to_owned());
        }
        #[cfg(windows)]
        if !path
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("exe"))
        {
            return Err("select a native .exe file, not a script or shortcut".into());
        }
        probe(&path, TIMEOUT)?;
        Ok(path)
    };
    verify().map_err(|e| {
        format!(
            "CLI compatibility check failed for {}: {e}. {}",
            selected.display(),
            installation_hint()
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_is_exact_and_well_formed() {
        assert!(check_reply(&serde_json::to_vec(&EXPECTED).unwrap()).is_ok());
        for reply in [
            serde_json::json!({"program":"other","version":EXPECTED.version,"engine_protocol":1}),
            serde_json::json!({"program":"qml","version":"0.0.0","engine_protocol":1}),
            serde_json::json!({"program":"qml","version":EXPECTED.version,"engine_protocol":2}),
            serde_json::json!({"program":"qml","version":EXPECTED.version}),
        ] {
            assert!(check_reply(reply.to_string().as_bytes()).is_err());
        }
        assert!(check_reply(b"qml 1.0.0\n").is_err());
    }

    #[test]
    fn discovery_only_uses_the_desktop_sibling() {
        let tmp = tempfile::tempdir().unwrap();
        let bin = tmp.path().join("portable folder");
        std::fs::create_dir(&bin).unwrap();
        std::fs::write(tmp.path().join(ENGINE_FILENAME), []).unwrap();
        let desktop = bin.join("qml-desktop");
        assert!(sibling_of(&desktop).is_none());
        let sibling = bin.join(ENGINE_FILENAME);
        std::fs::write(&sibling, []).unwrap();
        assert_eq!(sibling_of(&desktop), Some(sibling));
    }

    #[cfg(unix)]
    #[test]
    fn probe_enforces_exit_size_and_time_limits() {
        use std::os::unix::fs::PermissionsExt;
        let tmp = tempfile::tempdir().unwrap();
        let exe = tmp.path().join("selected engine");
        for (body, expected_error) in [
            ("exit 7", "older CLI"),
            ("printf '%03000d' 0", "oversized"),
            ("exec sleep 20", "in time"),
        ] {
            std::fs::write(&exe, format!("#!/bin/sh\n{body}\n")).unwrap();
            std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o700)).unwrap();
            let timeout = if body.contains("sleep") {
                Duration::from_millis(150)
            } else {
                TIMEOUT
            };
            assert!(probe(&exe, timeout).unwrap_err().contains(expected_error));
        }
    }
}
