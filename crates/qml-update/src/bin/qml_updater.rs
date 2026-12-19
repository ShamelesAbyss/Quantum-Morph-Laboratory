//! Minimal trusted Q-UPDATE helper binary (`qml-updater`).
//!
//! Security boundary: accepts ONLY `--transaction <path>` pointing to a validated JSON
//! transaction journal; never accepts arbitrary executable paths or shell commands via CLI.

use qml_update::{
    HEALTH_ENV_FILE, HEALTH_ENV_TX_ID, StartupHealthMarker, UpdateTransaction, execute_transaction,
    read_journal,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::thread;
use std::time::{Duration, Instant};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() == 1 && args[0] == "--version" {
        println!("qml-updater {}", qml_core::release::VERSION);
        return ExitCode::SUCCESS;
    }
    if args.len() != 2 || args[0] != "--transaction" {
        eprintln!("usage: qml-updater --transaction <journal.json>");
        return ExitCode::from(2);
    }
    let journal_path = PathBuf::from(&args[1]);
    if !journal_path.is_file() {
        eprintln!("transaction journal not found: {}", journal_path.display());
        return ExitCode::from(2);
    }

    let initial = match read_journal(&journal_path) {
        Ok(tx) => tx,
        Err(e) => {
            eprintln!("failed to read transaction journal: {e}");
            return ExitCode::from(3);
        }
    };
    if initial.schema != "qml-update-transaction-v1" {
        eprintln!("unsupported transaction schema: {}", initial.schema);
        return ExitCode::from(3);
    }

    // Wait boundedly for the parent QML process to exit so Windows unlocks binaries.
    if initial.parent_pid != 0 {
        wait_for_pid_exit(initial.parent_pid, Duration::from_secs(30));
    }

    match execute_transaction(&journal_path, launch_and_wait_health) {
        Ok(final_tx) => {
            println!(
                "Q-UPDATE transaction {} finished: {:?}",
                final_tx.transaction_id, final_tx.state
            );
            if matches!(final_tx.state, qml_update::TransactionState::Committed) {
                ExitCode::SUCCESS
            } else {
                eprintln!(
                    "Q-UPDATE rolled back: {}",
                    final_tx.error_message.as_deref().unwrap_or("unknown")
                );
                ExitCode::from(4)
            }
        }
        Err(e) => {
            eprintln!("Q-UPDATE fatal failure: {e}");
            ExitCode::from(5)
        }
    }
}

fn wait_for_pid_exit(pid: u32, max_wait: Duration) {
    let start = Instant::now();
    while start.elapsed() < max_wait {
        if !pid_alive(pid) {
            // Brief settle for OS handle release.
            thread::sleep(Duration::from_millis(250));
            return;
        }
        thread::sleep(Duration::from_millis(150));
    }
}

#[cfg(windows)]
fn pid_alive(pid: u32) -> bool {
    let Ok(out) = Command::new("tasklist")
        .args(["/FI", &format!("PID eq {pid}"), "/NH"])
        .output()
    else {
        return false;
    };
    let text = String::from_utf8_lossy(&out.stdout);
    text.contains(&pid.to_string())
}

#[cfg(unix)]
fn pid_alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

fn launch_and_wait_health(exe_path: &Path, tx: &UpdateTransaction) -> Result<(), String> {
    let mut child = Command::new(exe_path)
        .current_dir(&tx.install_dir)
        .env(HEALTH_ENV_FILE, &tx.health_marker_path)
        .env(HEALTH_ENV_TX_ID, &tx.transaction_id)
        .spawn()
        .map_err(|e| format!("spawn {} failed: {e}", exe_path.display()))?;

    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline {
        if tx.health_marker_path.exists() {
            let raw = fs::read_to_string(&tx.health_marker_path)
                .map_err(|e| format!("read health marker failed: {e}"))?;
            let marker: StartupHealthMarker = serde_json::from_str(&raw)
                .map_err(|e| format!("invalid health marker JSON: {e}"))?;
            if marker.ok
                && marker.transaction_id == tx.transaction_id
                && marker.version == tx.to_version
            {
                return Ok(());
            }
            let _ = child.kill();
            return Err(format!(
                "health marker mismatch (ok={}, tx={}, ver={})",
                marker.ok, marker.transaction_id, marker.version
            ));
        }
        if let Ok(Some(status)) = child.try_wait() {
            return Err(format!("updated process exited prematurely with {status}"));
        }
        thread::sleep(Duration::from_millis(150));
    }
    let _ = child.kill();
    Err("timed out waiting for updated application startup health marker".into())
}
