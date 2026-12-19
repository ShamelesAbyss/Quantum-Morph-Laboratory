//! Real OS process-handoff end-to-end tests for `qml-updater`.
//!
//! Compiles tiny sacrificial host binaries via `rustc` inside an isolated temporary directory
//! whose install path contains spaces, verifies user-data preservation, real executable
//! replacement + relaunch + startup health marker confirmation, AND automatic rollback on
//! forced startup failure.

use qml_update::{
    MANAGED_FILES_FILENAME, ManagedFileEntry, ManagedFilesManifest, TransactionState,
    hash_file_sha256, prepare_transaction, read_journal,
};
use std::fs;
use std::path::Path;
use std::process::Command;
use tempfile::TempDir;

fn compile_dummy_app(
    src_dir: &Path,
    name: &str,
    version: &str,
    crash_on_boot: bool,
) -> std::path::PathBuf {
    let rs = src_dir.join(format!("{name}.rs"));
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let out = src_dir.join(&exe_name);
    let body = if crash_on_boot {
        r#"
fn main() {
    eprintln!("simulated fatal startup crash");
    std::process::exit(42);
}
"#
        .to_string()
    } else {
        format!(
            r#"
fn main() {{
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--version") {{
        println!("dummy {version}");
        return;
    }}
    if let (Ok(path), Ok(tx)) = (
        std::env::var("QML_UPDATE_HEALTH_FILE"),
        std::env::var("QML_UPDATE_TX_ID"),
    ) {{
        let json = format!(
            "{{{{ \"transaction_id\": \"{{tx}}\", \"version\": \"{version}\", \"pid\": {{}}, \"ok\": true }}}}",
            std::process::id()
        );
        std::fs::write(path, json).unwrap();
    }}
}}
"#
        )
    };
    fs::write(&rs, body).unwrap();
    let status = Command::new("rustc")
        .args(["--edition=2024", "-O"])
        .arg(&rs)
        .arg("-o")
        .arg(&out)
        .status()
        .expect("rustc must be available to compile sacrificial E2E fixture");
    assert!(status.success(), "dummy app compilation failed");
    out
}

#[test]
fn real_process_handoff_replace_restart_and_rollback() {
    let tmp = TempDir::new().unwrap();
    let build_dir = tmp.path().join("build");
    let install_dir = tmp.path().join("QML Portable Install (Spaces)");
    let staging_ok = tmp.path().join("staging-ok");
    let staging_bad = tmp.path().join("staging-bad");
    let backup_ok = tmp.path().join("backup-ok");
    let backup_bad = tmp.path().join("backup-bad");
    fs::create_dir_all(&build_dir).unwrap();
    fs::create_dir_all(install_dir.join("models")).unwrap();
    fs::create_dir_all(&staging_ok).unwrap();
    fs::create_dir_all(&staging_bad).unwrap();

    let exe_rel = if cfg!(windows) {
        "qml-desktop.exe"
    } else {
        "qml-desktop"
    };
    let old_bin = compile_dummy_app(&build_dir, "app_v124", "0.12.4", false);
    let new_ok = compile_dummy_app(&build_dir, "app_v130_ok", "0.13.0", false);
    let new_bad = compile_dummy_app(&build_dir, "app_v130_bad", "0.13.0", true);

    fs::copy(&old_bin, install_dir.join(exe_rel)).unwrap();
    // Seed user-owned files that Q-UPDATE must NEVER touch.
    fs::write(install_dir.join("models/user.qmf"), b"SACRED_USER_WEIGHTS").unwrap();
    fs::write(
        install_dir.join("conversations.json"),
        b"[{\"title\":\"keep\"}]",
    )
    .unwrap();
    let old_sha = hash_file_sha256(&install_dir.join(exe_rel)).unwrap().1;

    // --- Case 1: Bad v0.13.0 crashes on startup -> automatic rollback ---
    fs::copy(&new_bad, staging_bad.join(exe_rel)).unwrap();
    let (bad_sz, bad_sha) = hash_file_sha256(&staging_bad.join(exe_rel)).unwrap();
    fs::write(
        staging_bad.join(MANAGED_FILES_FILENAME),
        serde_json::to_vec_pretty(&ManagedFilesManifest {
            schema: "qml-managed-files-v1".into(),
            version: "0.13.0".into(),
            primary_executable: exe_rel.into(),
            files: vec![ManagedFileEntry {
                relative_path: exe_rel.into(),
                size_bytes: bad_sz,
                sha256: bad_sha,
            }],
        })
        .unwrap(),
    )
    .unwrap();
    let (_, bad_journal) = prepare_transaction(
        "0.12.4",
        "0.13.0",
        &install_dir,
        &staging_bad,
        &backup_bad,
        exe_rel,
        0,
    )
    .unwrap();

    let updater_bin = env!("CARGO_BIN_EXE_qml-updater");
    let rb_out = Command::new(updater_bin)
        .args(["--transaction"])
        .arg(&bad_journal)
        .output()
        .unwrap();
    assert_eq!(
        rb_out.status.code(),
        Some(4),
        "expected rollback exit code 4, got {:?} stderr={}",
        rb_out.status,
        String::from_utf8_lossy(&rb_out.stderr)
    );
    let rb_tx = read_journal(&bad_journal).unwrap();
    assert_eq!(rb_tx.state, TransactionState::RolledBack);
    assert_eq!(
        hash_file_sha256(&install_dir.join(exe_rel)).unwrap().1,
        old_sha
    );
    assert_eq!(
        fs::read(install_dir.join("models/user.qmf")).unwrap(),
        b"SACRED_USER_WEIGHTS"
    );
    assert_eq!(
        fs::read(install_dir.join("conversations.json")).unwrap(),
        b"[{\"title\":\"keep\"}]"
    );

    // --- Case 2: Valid v0.13.0 replaces running location, relaunches, verifies health ---
    fs::copy(&new_ok, staging_ok.join(exe_rel)).unwrap();
    let (ok_sz, ok_sha) = hash_file_sha256(&staging_ok.join(exe_rel)).unwrap();
    fs::write(
        staging_ok.join(MANAGED_FILES_FILENAME),
        serde_json::to_vec_pretty(&ManagedFilesManifest {
            schema: "qml-managed-files-v1".into(),
            version: "0.13.0".into(),
            primary_executable: exe_rel.into(),
            files: vec![ManagedFileEntry {
                relative_path: exe_rel.into(),
                size_bytes: ok_sz,
                sha256: ok_sha.clone(),
            }],
        })
        .unwrap(),
    )
    .unwrap();
    let (_, ok_journal) = prepare_transaction(
        "0.12.4",
        "0.13.0",
        &install_dir,
        &staging_ok,
        &backup_ok,
        exe_rel,
        0,
    )
    .unwrap();

    let ok_out = Command::new(updater_bin)
        .args(["--transaction"])
        .arg(&ok_journal)
        .output()
        .unwrap();
    assert!(
        ok_out.status.success(),
        "expected commit exit 0, got {:?} stderr={}",
        ok_out.status,
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let ok_tx = read_journal(&ok_journal).unwrap();
    assert_eq!(ok_tx.state, TransactionState::Committed);
    assert_eq!(
        hash_file_sha256(&install_dir.join(exe_rel)).unwrap().1,
        ok_sha
    );

    let ver_out = Command::new(install_dir.join(exe_rel))
        .arg("--version")
        .output()
        .unwrap();
    assert_eq!(
        String::from_utf8_lossy(&ver_out.stdout).trim(),
        "dummy 0.13.0"
    );
    assert_eq!(
        fs::read(install_dir.join("models/user.qmf")).unwrap(),
        b"SACRED_USER_WEIGHTS"
    );
    assert_eq!(
        fs::read(install_dir.join("conversations.json")).unwrap(),
        b"[{\"title\":\"keep\"}]"
    );
}
