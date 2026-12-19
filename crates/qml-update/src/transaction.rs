//! Durable transactional updater journal, managed-file boundary, locking, and rollback engine.

use crate::security::{hash_file_sha256, validate_relative_safe_path};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MANAGED_FILES_FILENAME: &str = "qml-managed-files.json";
pub const HEALTH_ENV_FILE: &str = "QML_UPDATE_HEALTH_FILE";
pub const HEALTH_ENV_TX_ID: &str = "QML_UPDATE_TX_ID";
pub const LOCK_FILENAME: &str = ".qml-update.lock";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransactionState {
    Pending,
    BackingUp,
    Replacing,
    VerifyingStartup,
    Committed,
    RollingBack,
    RolledBack,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagedFileEntry {
    pub relative_path: String,
    pub size_bytes: u64,
    pub sha256: String,
}

/// Explicit manifest distinguishing replaceable application files from user-owned data.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManagedFilesManifest {
    pub schema: String,
    pub version: String,
    pub primary_executable: String,
    pub files: Vec<ManagedFileEntry>,
}

impl ManagedFilesManifest {
    pub fn validate(&self) -> Result<(), String> {
        if self.files.is_empty() {
            return Err("managed files manifest is empty".into());
        }
        validate_relative_safe_path(&self.primary_executable)?;
        for entry in &self.files {
            validate_relative_safe_path(&entry.relative_path)?;
            if entry.sha256.len() != 64 || !entry.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!(
                    "invalid sha256 in manifest: {}",
                    entry.relative_path
                ));
            }
        }
        Ok(())
    }
}

/// Durable update transaction journal read and updated by `qml-updater`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateTransaction {
    pub schema: String,
    pub transaction_id: String,
    pub from_version: String,
    pub to_version: String,
    pub install_dir: PathBuf,
    pub staging_dir: PathBuf,
    pub backup_dir: PathBuf,
    pub primary_exe_rel: String,
    pub health_marker_path: PathBuf,
    pub parent_pid: u32,
    pub managed_files: Vec<ManagedFileEntry>,
    #[serde(default)]
    pub pre_existing_files: Vec<String>,
    #[serde(default)]
    pub newly_added_files: Vec<String>,
    pub state: TransactionState,
    #[serde(default)]
    pub attempts: u32,
    #[serde(default = "default_max_attempts")]
    pub max_attempts: u32,
    #[serde(default)]
    pub error_message: Option<String>,
    pub created_unix: u64,
    pub updated_unix: u64,
}

fn default_max_attempts() -> u32 {
    2
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StartupHealthMarker {
    pub transaction_id: String,
    pub version: String,
    pub pid: u32,
    pub ok: bool,
}

/// Atomic lockfile preventing concurrent update checks/downloads/installs.
pub struct UpdateLock {
    path: PathBuf,
}

impl UpdateLock {
    pub fn acquire(dir: &Path) -> Result<Self, String> {
        fs::create_dir_all(dir).map_err(|e| format!("create lock dir failed: {e}"))?;
        let path = dir.join(LOCK_FILENAME);
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| {
                format!(
                    "another update operation holds lock {} ({e})",
                    path.display()
                )
            })?;
        let payload = format!(
            "{{\"pid\":{},\"created_unix\":{}}}",
            std::process::id(),
            unix_now()
        );
        let _ = f.write_all(payload.as_bytes());
        Ok(Self { path })
    }
}

impl Drop for UpdateLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Refuse update handoff when any active compute/serve workload is running.
pub fn check_no_active_workloads(
    inference_active: bool,
    compression_active: bool,
    benchmark_active: bool,
    serving_active: bool,
) -> Result<(), String> {
    let mut active = Vec::new();
    if inference_active {
        active.push("inference");
    }
    if compression_active {
        active.push("compression/Q-Forge");
    }
    if benchmark_active {
        active.push("benchmark/campaign");
    }
    if serving_active {
        active.push("QML Serve HTTP listener");
    }
    if active.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "Cannot install update while active workload(s) are running: {}. Cancel or stop them first.",
            active.join(", ")
        ))
    }
}

/// Verify install directory is writable without touching existing application files.
pub fn check_install_writable(install_dir: &Path) -> Result<(), String> {
    if !install_dir.exists() || !install_dir.is_dir() {
        return Err(format!(
            "install directory does not exist: {}",
            install_dir.display()
        ));
    }
    let probe = install_dir.join(format!(".qml-write-probe-{}", std::process::id()));
    let res = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&probe)
        .map(|_| ());
    let _ = fs::remove_file(&probe);
    res.map_err(|e| {
        format!(
            "installation directory is read-only or externally managed ({}): {e}",
            install_dir.display()
        )
    })
}

pub fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Atomically persist JSON transaction journal via temp file + rename.
pub fn write_journal_atomic(path: &Path, tx: &UpdateTransaction) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create journal parent failed: {e}"))?;
    }
    let tmp = path.with_extension("json.tmp");
    let data =
        serde_json::to_vec_pretty(tx).map_err(|e| format!("serialize journal failed: {e}"))?;
    {
        let mut f = File::create(&tmp).map_err(|e| format!("create temp journal failed: {e}"))?;
        f.write_all(&data)
            .map_err(|e| format!("write temp journal failed: {e}"))?;
        f.sync_all()
            .map_err(|e| format!("sync temp journal failed: {e}"))?;
    }
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).map_err(|e| format!("commit journal rename failed: {e}"))
}

pub fn read_journal(path: &Path) -> Result<UpdateTransaction, String> {
    let bytes =
        fs::read(path).map_err(|e| format!("read journal {} failed: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("parse journal failed: {e}"))
}

/// Called early by `qml-desktop` startup when launched by `qml-updater` for health verification.
pub fn emit_startup_health_marker_if_requested(running_version: &str) {
    let Ok(marker_path) = std::env::var(HEALTH_ENV_FILE) else {
        return;
    };
    let Ok(tx_id) = std::env::var(HEALTH_ENV_TX_ID) else {
        return;
    };
    if marker_path.trim().is_empty() || tx_id.trim().is_empty() {
        return;
    }
    let path = PathBuf::from(marker_path);
    let marker = StartupHealthMarker {
        transaction_id: tx_id,
        version: running_version.to_string(),
        pid: std::process::id(),
        ok: true,
    };
    if let Ok(data) = serde_json::to_vec_pretty(&marker) {
        let _ = fs::write(&path, data);
    }
}

/// Build a validated transaction manifest from an extracted staging directory.
pub fn prepare_transaction(
    from_version: &str,
    to_version: &str,
    install_dir: &Path,
    staging_dir: &Path,
    backup_dir: &Path,
    primary_exe_rel: &str,
    parent_pid: u32,
) -> Result<(UpdateTransaction, PathBuf), String> {
    validate_relative_safe_path(primary_exe_rel)?;
    check_install_writable(install_dir)?;
    let manifest_path = staging_dir.join(MANAGED_FILES_FILENAME);
    let manifest: ManagedFilesManifest = if manifest_path.exists() {
        let raw = fs::read_to_string(&manifest_path)
            .map_err(|e| format!("read {MANAGED_FILES_FILENAME} failed: {e}"))?;
        let m: ManagedFilesManifest = serde_json::from_str(&raw)
            .map_err(|e| format!("parse {MANAGED_FILES_FILENAME} failed: {e}"))?;
        m.validate()?;
        m
    } else {
        return Err(format!(
            "staged update missing explicit {MANAGED_FILES_FILENAME}; refusing unsafe replacement"
        ));
    };

    for entry in &manifest.files {
        let rel = validate_relative_safe_path(&entry.relative_path)?;
        let staged = staging_dir.join(&rel);
        let (bytes, sha) = hash_file_sha256(&staged)?;
        if bytes != entry.size_bytes || sha != entry.sha256.to_ascii_lowercase() {
            return Err(format!(
                "staged file integrity mismatch before handoff: {}",
                entry.relative_path
            ));
        }
    }

    let now = unix_now();
    let tx_id = format!("tx-{}-{now}", std::process::id());
    let health_marker_path = staging_dir.join(format!("{tx_id}-health.json"));
    let tx = UpdateTransaction {
        schema: "qml-update-transaction-v1".into(),
        transaction_id: tx_id,
        from_version: from_version.to_string(),
        to_version: to_version.to_string(),
        install_dir: install_dir.to_path_buf(),
        staging_dir: staging_dir.to_path_buf(),
        backup_dir: backup_dir.to_path_buf(),
        primary_exe_rel: primary_exe_rel.to_string(),
        health_marker_path,
        parent_pid,
        managed_files: manifest.files,
        pre_existing_files: Vec::new(),
        newly_added_files: Vec::new(),
        state: TransactionState::Pending,
        attempts: 0,
        max_attempts: 2,
        error_message: None,
        created_unix: now,
        updated_unix: now,
    };
    let journal_path = staging_dir.join("transaction.json");
    write_journal_atomic(&journal_path, &tx)?;
    Ok((tx, journal_path))
}

/// Core transactional apply + startup verification + automatic rollback engine.
/// `launch_and_verify` receives `(exe_path, tx)` and returns `Ok(())` iff the newly
/// spawned process launched and emitted a valid startup health marker.
pub fn execute_transaction<F>(
    journal_path: &Path,
    launch_and_verify: F,
) -> Result<UpdateTransaction, String>
where
    F: FnOnce(&Path, &UpdateTransaction) -> Result<(), String>,
{
    let _lock = {
        let lock_dir = journal_path.parent().unwrap_or_else(|| Path::new("."));
        UpdateLock::acquire(lock_dir)?
    };
    let mut tx = read_journal(journal_path)?;
    if tx.attempts >= tx.max_attempts {
        tx.state = TransactionState::Failed;
        tx.error_message =
            Some("maximum retry attempts reached; refusing endless restart loop".into());
        tx.updated_unix = unix_now();
        let _ = write_journal_atomic(journal_path, &tx);
        return Err("max update attempts reached".into());
    }
    tx.attempts += 1;
    tx.updated_unix = unix_now();
    write_journal_atomic(journal_path, &tx)?;

    // TOCTOU protection: re-verify every staged file SHA-256 immediately before touching install_dir.
    for entry in &tx.managed_files {
        let rel = validate_relative_safe_path(&entry.relative_path)?;
        let staged = tx.staging_dir.join(&rel);
        let (bytes, sha) = hash_file_sha256(&staged)?;
        if bytes != entry.size_bytes || sha != entry.sha256.to_ascii_lowercase() {
            tx.state = TransactionState::Failed;
            tx.error_message = Some(format!(
                "TOCTOU verification failed for staged file {}",
                entry.relative_path
            ));
            tx.updated_unix = unix_now();
            let _ = write_journal_atomic(journal_path, &tx);
            return Err(tx.error_message.clone().unwrap());
        }
    }

    // Phase 1: Backup existing managed files (never touch non-managed user data).
    tx.state = TransactionState::BackingUp;
    tx.updated_unix = unix_now();
    write_journal_atomic(journal_path, &tx)?;
    fs::create_dir_all(&tx.backup_dir).map_err(|e| format!("create backup dir failed: {e}"))?;
    tx.pre_existing_files.clear();
    tx.newly_added_files.clear();
    for entry in &tx.managed_files {
        let rel = validate_relative_safe_path(&entry.relative_path)?;
        let target = tx.install_dir.join(&rel);
        if target.exists() {
            let bak = tx.backup_dir.join(&rel);
            if let Some(parent) = bak.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create backup parent failed: {e}"))?;
            }
            fs::copy(&target, &bak)
                .map_err(|e| format!("backup {} failed: {e}", target.display()))?;
            tx.pre_existing_files.push(entry.relative_path.clone());
        } else {
            tx.newly_added_files.push(entry.relative_path.clone());
        }
    }
    tx.updated_unix = unix_now();
    write_journal_atomic(journal_path, &tx)?;

    // Phase 2: Replace managed files atomically per file (copy to .qml-new then rename).
    tx.state = TransactionState::Replacing;
    tx.updated_unix = unix_now();
    write_journal_atomic(journal_path, &tx)?;
    for entry in &tx.managed_files {
        let rel = validate_relative_safe_path(&entry.relative_path)?;
        let src = tx.staging_dir.join(&rel);
        let dst = tx.install_dir.join(&rel);
        if let Some(parent) = dst.parent()
            && let Err(e) = fs::create_dir_all(parent)
        {
            return rollback_tx(
                journal_path,
                &mut tx,
                format!("mkdir {} failed: {e}", parent.display()),
            );
        }
        let tmp = dst.with_extension("qml-new");
        if let Err(e) = fs::copy(&src, &tmp) {
            return rollback_tx(
                journal_path,
                &mut tx,
                format!("stage copy {} failed: {e}", dst.display()),
            );
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = fs::metadata(&src) {
                let _ =
                    fs::set_permissions(&tmp, PermissionsExt::from_mode(meta.permissions().mode()));
            }
        }
        if dst.exists()
            && let Err(e) = fs::remove_file(&dst)
        {
            let _ = fs::remove_file(&tmp);
            return rollback_tx(
                journal_path,
                &mut tx,
                format!("remove old {} failed: {e}", dst.display()),
            );
        }
        if let Err(e) = fs::rename(&tmp, &dst) {
            let _ = fs::remove_file(&tmp);
            return rollback_tx(
                journal_path,
                &mut tx,
                format!("rename {} failed: {e}", dst.display()),
            );
        }
    }

    // Phase 3: Launch new executable and verify startup health marker.
    tx.state = TransactionState::VerifyingStartup;
    tx.updated_unix = unix_now();
    write_journal_atomic(journal_path, &tx)?;
    let _ = fs::remove_file(&tx.health_marker_path);
    let exe_rel = validate_relative_safe_path(&tx.primary_exe_rel)?;
    let exe_path = tx.install_dir.join(&exe_rel);
    if let Err(e) = launch_and_verify(&exe_path, &tx) {
        return rollback_tx(
            journal_path,
            &mut tx,
            format!("startup health check failed: {e}"),
        );
    }

    // Phase 4: Commit!
    tx.state = TransactionState::Committed;
    tx.error_message = None;
    tx.updated_unix = unix_now();
    write_journal_atomic(journal_path, &tx)?;
    Ok(tx)
}

fn rollback_tx(
    journal_path: &Path,
    tx: &mut UpdateTransaction,
    reason: String,
) -> Result<UpdateTransaction, String> {
    tx.state = TransactionState::RollingBack;
    tx.error_message = Some(reason.clone());
    tx.updated_unix = unix_now();
    let _ = write_journal_atomic(journal_path, tx);

    let mut rollback_errs = Vec::new();
    for rel_str in &tx.pre_existing_files {
        if let Ok(rel) = validate_relative_safe_path(rel_str) {
            let bak = tx.backup_dir.join(&rel);
            let dst = tx.install_dir.join(&rel);
            if bak.exists()
                && let Err(e) = fs::copy(&bak, &dst)
            {
                rollback_errs.push(format!("restore {rel_str}: {e}"));
            }
        }
    }
    for rel_str in &tx.newly_added_files {
        if let Ok(rel) = validate_relative_safe_path(rel_str) {
            let dst = tx.install_dir.join(&rel);
            if dst.exists()
                && let Err(e) = fs::remove_file(&dst)
            {
                rollback_errs.push(format!("cleanup {rel_str}: {e}"));
            }
        }
    }

    if rollback_errs.is_empty() {
        tx.state = TransactionState::RolledBack;
        tx.updated_unix = unix_now();
        let _ = write_journal_atomic(journal_path, tx);
        Ok(tx.clone())
    } else {
        tx.state = TransactionState::Failed;
        tx.error_message = Some(format!(
            "{reason}; rollback errors: {}",
            rollback_errs.join("; ")
        ));
        tx.updated_unix = unix_now();
        let _ = write_journal_atomic(journal_path, tx);
        Err(tx.error_message.clone().unwrap())
    }
}
