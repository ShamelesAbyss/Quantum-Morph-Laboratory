//! Native Q-Update desktop lifecycle controller and integrated obsidian/violet UI.
//!
//! Consumes strictly official `ShamelesAbyss/Quantum-Morph-Laboratory` GitHub Releases via
//! `qml_update`, never blocks the UI thread or GPU inference, requires explicit consent for
//! automatic downloads and installation handoff, and displays honest unsigned/rollback states.

use crate::theme;
use eframe::egui::{self, Color32, CornerRadius, Margin, RichText, Stroke};
use qml_update::{
    AvailableRelease, DownloadProgressInfo, StagedUpdate, TransactionState, UpdateCheckOutcome,
    UpdatePreferences, check_install_writable, check_no_active_workloads,
    download_and_stage_release, fetch_latest_release, prepare_transaction, read_journal,
};
use semver::Version;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::Instant;

enum UpdateEvent {
    CheckDone(Result<UpdateCheckOutcome, String>),
    DownloadProgress(DownloadProgressInfo),
    DownloadDone(Box<Result<StagedUpdate, String>>),
}

#[derive(Debug, Clone)]
pub enum UpdateStatus {
    Idle,
    Checking,
    UpToDate(String),
    Available(Box<AvailableRelease>),
    Downloading {
        release: Box<AvailableRelease>,
        downloaded: u64,
        total: u64,
        started_at: Instant,
    },
    ReadyToInstall(Box<StagedUpdate>),
    Offline(String),
    Error(String),
}

pub struct QUpdateUi {
    pub panel_open: bool,
    pub prefs: UpdatePreferences,
    pub status: UpdateStatus,
    pub last_tx_diagnostic: Option<String>,
    startup_check_pending: bool,
    rx: Option<Receiver<UpdateEvent>>,
    cancel: Arc<AtomicBool>,
    prefs_path: PathBuf,
    staging_root: PathBuf,
}

impl Default for QUpdateUi {
    fn default() -> Self {
        let base = crate::state::app_data_dir().join("qupdate");
        let prefs_path = base.join("preferences.json");
        let staging_root = base.join("staging");
        let prefs = fs::read_to_string(&prefs_path)
            .ok()
            .and_then(|s| serde_json::from_str::<UpdatePreferences>(&s).ok())
            .unwrap_or_default();
        let last_tx_diagnostic = find_last_tx_diagnostic(&staging_root);
        let startup_check_pending = prefs.auto_check_on_startup;
        Self {
            panel_open: false,
            prefs,
            status: UpdateStatus::Idle,
            last_tx_diagnostic,
            startup_check_pending,
            rx: None,
            cancel: Arc::new(AtomicBool::new(false)),
            prefs_path,
            staging_root,
        }
    }
}

fn find_last_tx_diagnostic(staging_root: &Path) -> Option<String> {
    let entries = fs::read_dir(staging_root).ok()?;
    for entry in entries.flatten() {
        let journal = entry.path().join("extracted").join("transaction.json");
        if journal.is_file()
            && let Ok(tx) = read_journal(&journal)
            && (tx.state == TransactionState::RolledBack || tx.state == TransactionState::Failed)
        {
            return Some(format!(
                "Previous update {} -> {} ended in {:?}: {}",
                tx.from_version,
                tx.to_version,
                tx.state,
                tx.error_message.as_deref().unwrap_or("unknown error")
            ));
        }
    }
    None
}

impl QUpdateUi {
    pub fn has_attention_badge(&self) -> Option<(&'static str, Color32)> {
        match &self.status {
            UpdateStatus::ReadyToInstall(_) => Some(("UPDATE READY", theme::EMERALD)),
            UpdateStatus::Available(_) => Some(("UPDATE AVAILABLE", theme::ULTRAVIOLET)),
            UpdateStatus::Downloading { .. } => Some(("DOWNLOADING", theme::CYAN)),
            _ => None,
        }
    }

    pub fn save_prefs(&self) {
        if let Some(parent) = self.prefs_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(bytes) = serde_json::to_vec_pretty(&self.prefs) {
            let _ = fs::write(&self.prefs_path, bytes);
        }
    }

    pub fn start_check(&mut self, ctx: &egui::Context) {
        if matches!(
            self.status,
            UpdateStatus::Checking | UpdateStatus::Downloading { .. }
        ) {
            return;
        }
        self.status = UpdateStatus::Checking;
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let ctx = ctx.clone();
        let cur =
            Version::parse(qml_core::release::VERSION).unwrap_or_else(|_| Version::new(0, 0, 0));
        let os = std::env::consts::OS.to_owned();
        let arch = std::env::consts::ARCH.to_owned();
        thread::spawn(move || {
            let res = fetch_latest_release(&cur, &os, &arch);
            let _ = tx.send(UpdateEvent::CheckDone(res));
            ctx.request_repaint();
        });
    }

    pub fn start_download(&mut self, release: AvailableRelease, ctx: &egui::Context) {
        self.cancel = Arc::new(AtomicBool::new(false));
        let cancel = self.cancel.clone();
        let staging_root = self.staging_root.clone();
        let policy = self.prefs.signature_policy;
        self.status = UpdateStatus::Downloading {
            release: Box::new(release.clone()),
            downloaded: 0,
            total: release.package_asset.size,
            started_at: Instant::now(),
        };
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        let ctx = ctx.clone();
        thread::spawn(move || {
            let tx_p = tx.clone();
            let ctx_p = ctx.clone();
            let res = download_and_stage_release(&release, &staging_root, policy, &cancel, |p| {
                let _ = tx_p.send(UpdateEvent::DownloadProgress(p));
                ctx_p.request_repaint();
            });
            let _ = tx.send(UpdateEvent::DownloadDone(Box::new(res)));
            ctx.request_repaint();
        });
    }

    pub fn poll(&mut self, ctx: &egui::Context) {
        if self.startup_check_pending {
            self.startup_check_pending = false;
            self.start_check(ctx);
        }
        let mut events = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(ev) = rx.try_recv() {
                events.push(ev);
            }
        }
        for ev in events {
            match ev {
                UpdateEvent::CheckDone(Ok(outcome)) => {
                    self.rx = None;
                    match outcome {
                        UpdateCheckOutcome::UpToDate { latest, .. } => {
                            self.status = UpdateStatus::UpToDate(latest);
                        }
                        UpdateCheckOutcome::SkippedPrereleaseOrDraft { tag } => {
                            self.status = UpdateStatus::UpToDate(format!(
                                "{} (skipped prerelease/draft {tag})",
                                qml_core::release::VERSION
                            ));
                        }
                        UpdateCheckOutcome::Offline(msg) | UpdateCheckOutcome::RateLimited(msg) => {
                            self.status = UpdateStatus::Offline(msg);
                        }
                        UpdateCheckOutcome::Available(rel) => {
                            let postponed = self.prefs.postponed_version.as_deref()
                                == Some(rel.version.as_str());
                            if self.prefs.auto_download_when_available && !postponed {
                                self.start_download(*rel, ctx);
                            } else {
                                self.status = UpdateStatus::Available(rel);
                            }
                        }
                    }
                }
                UpdateEvent::CheckDone(Err(e)) => {
                    self.rx = None;
                    self.status = UpdateStatus::Error(e);
                }
                UpdateEvent::DownloadProgress(p) => {
                    if let UpdateStatus::Downloading {
                        downloaded, total, ..
                    } = &mut self.status
                    {
                        *downloaded = p.downloaded_bytes;
                        *total = p.total_bytes;
                    }
                }
                UpdateEvent::DownloadDone(boxed) => match *boxed {
                    Ok(staged) => {
                        self.rx = None;
                        self.status = UpdateStatus::ReadyToInstall(Box::new(staged));
                        self.panel_open = true;
                    }
                    Err(e) => {
                        self.rx = None;
                        self.status = UpdateStatus::Error(e);
                    }
                },
            }
        }
    }

    pub fn try_install_and_restart(
        &mut self,
        staged: &StagedUpdate,
        inference_active: bool,
        compression_active: bool,
        benchmark_active: bool,
        serving_active: bool,
    ) -> Result<(), String> {
        check_no_active_workloads(
            inference_active,
            compression_active,
            benchmark_active,
            serving_active,
        )?;
        let current_exe = std::env::current_exe()
            .map_err(|e| format!("cannot determine running executable path: {e}"))?;
        let install_dir = current_exe
            .parent()
            .ok_or_else(|| "cannot determine install directory".to_string())?;
        check_install_writable(install_dir)?;
        let primary_exe_rel = current_exe
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| "invalid executable filename".to_string())?;
        let helper_name = if cfg!(windows) {
            "qml-updater.exe"
        } else {
            "qml-updater"
        };
        let staged_helper = staged.extracted_dir.join(helper_name);
        if !staged_helper.is_file() {
            return Err(format!(
                "staged package missing trusted helper {helper_name}; cannot perform self-replacement"
            ));
        }
        let backup_dir = staged.staging_dir.join("backup");
        let (_tx, journal_path) = prepare_transaction(
            qml_core::release::VERSION,
            &staged.release.version,
            install_dir,
            &staged.extracted_dir,
            &backup_dir,
            primary_exe_rel,
            std::process::id(),
        )?;
        Command::new(&staged_helper)
            .arg("--transaction")
            .arg(&journal_path)
            .spawn()
            .map_err(|e| format!("failed to launch trusted updater helper: {e}"))?;
        Ok(())
    }

    /// Subtle inline notification bar when an update is available or ready.
    pub fn show_banner(&mut self, ctx: &egui::Context) {
        let should_show = match &self.status {
            UpdateStatus::Available(r) => {
                self.prefs.postponed_version.as_deref() != Some(r.version.as_str())
            }
            UpdateStatus::ReadyToInstall(_) => true,
            _ => false,
        };
        if !should_show {
            return;
        }
        egui::TopBottomPanel::top("qupdate_banner")
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(28, 21, 48))
                    .stroke(Stroke::new(1.0_f32, theme::ULTRAVIOLET))
                    .inner_margin(Margin::symmetric(14, 6)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| match &self.status {
                    UpdateStatus::ReadyToInstall(s) => {
                        theme::pill_badge(ui, "UPDATE READY", theme::EMERALD);
                        ui.label(
                            RichText::new(format!(
                                "v{} ({}) verified and staged.",
                                s.release.version, s.release.codename
                            ))
                            .color(theme::TEXT_PRIMARY),
                        );
                        if ui.button("Install and Restart…").clicked() {
                            self.panel_open = true;
                        }
                    }
                    UpdateStatus::Available(r) => {
                        theme::pill_badge(ui, "NEW RELEASE", theme::ULTRAVIOLET);
                        ui.label(
                            RichText::new(format!(
                                "QML v{} | {} is available (installed: v{}).",
                                r.version,
                                r.codename,
                                qml_core::release::VERSION
                            ))
                            .color(theme::TEXT_PRIMARY),
                        );
                        if ui.button("Inspect Update").clicked() {
                            self.panel_open = true;
                        }
                    }
                    _ => {}
                });
            });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn show_window(
        &mut self,
        ctx: &egui::Context,
        inference_active: bool,
        compression_active: bool,
        benchmark_active: bool,
        serving_active: bool,
    ) {
        if !self.panel_open {
            return;
        }
        let mut open = self.panel_open;
        let mut trigger_exit = false;
        let mut start_dl: Option<AvailableRelease> = None;
        let mut check_now = false;
        egui::Window::new("Q-Update · Application Lifecycle")
            .open(&mut open)
            .collapsible(false)
            .resizable(true)
            .default_width(540.0)
            .frame(
                egui::Frame::new()
                    .fill(Color32::from_rgb(17, 14, 28))
                    .stroke(Stroke::new(1.2_f32, theme::BORDER_GLOW))
                    .corner_radius(CornerRadius::same(12))
                    .inner_margin(Margin::same(16)),
            )
            .show(ctx, |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(format!(
                            "Installed: {}",
                            qml_core::release::release_heading()
                        ))
                        .strong()
                        .color(theme::TEXT_PRIMARY),
                    );
                    if ui
                        .add_enabled(
                            !matches!(
                                self.status,
                                UpdateStatus::Checking | UpdateStatus::Downloading { .. }
                            ),
                            egui::Button::new("Check for Updates"),
                        )
                        .clicked()
                    {
                        check_now = true;
                    }
                });
                ui.add_space(6.0);
                if let Some(diag) = &self.last_tx_diagnostic {
                    egui::Frame::new()
                        .fill(Color32::from_rgb(48, 22, 32))
                        .stroke(Stroke::new(1.0_f32, theme::CRIMSON))
                        .corner_radius(CornerRadius::same(8))
                        .inner_margin(Margin::same(8))
                        .show(ui, |ui| {
                            ui.label(RichText::new(diag).color(theme::TEXT_PRIMARY).size(12.0));
                        });
                    ui.add_space(6.0);
                }

                match &self.status.clone() {
                    UpdateStatus::Idle => {
                        ui.label("No update check completed yet.");
                    }
                    UpdateStatus::Checking => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label("Checking official GitHub Releases API…");
                        });
                    }
                    UpdateStatus::UpToDate(v) => {
                        theme::pill_badge(ui, "UP TO DATE", theme::EMERALD);
                        ui.label(format!("Current build matches latest stable ({v})."));
                    }
                    UpdateStatus::Offline(msg) => {
                        theme::pill_badge(ui, "OFFLINE / RATE LIMITED", theme::AMBER);
                        ui.label(msg);
                        ui.weak("Quantum Morph Laboratory remains fully functional offline.");
                    }
                    UpdateStatus::Error(msg) => {
                        theme::pill_badge(ui, "UPDATE ERROR", theme::CRIMSON);
                        ui.label(msg);
                    }
                    UpdateStatus::Available(rel) => {
                        ui.label(
                            RichText::new(format!(
                                "Available: v{} | {} ({:.2} MiB)",
                                rel.version,
                                rel.codename,
                                rel.package_asset.size as f64 / (1024.0 * 1024.0)
                            ))
                            .strong()
                            .color(theme::CYAN),
                        );
                        egui::ScrollArea::vertical()
                            .max_height(180.0)
                            .show(ui, |ui| {
                                ui.label(&rel.release_notes);
                            });
                        ui.add_space(6.0);
                        ui.horizontal(|ui| {
                            if ui.button("Download & Verify").clicked() {
                                start_dl = Some((**rel).clone());
                            }
                            if ui.button("Postpone").clicked() {
                                self.prefs.postponed_version = Some(rel.version.clone());
                                self.save_prefs();
                            }
                        });
                    }
                    UpdateStatus::Downloading {
                        release,
                        downloaded,
                        total,
                        started_at,
                    } => {
                        let frac = if *total > 0 {
                            (*downloaded as f32 / *total as f32).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let secs = started_at.elapsed().as_secs_f64().max(0.1);
                        let mb_s = (*downloaded as f64 / (1024.0 * 1024.0)) / secs;
                        ui.label(format!(
                            "Downloading v{} ({:.1} / {:.1} MiB · {:.2} MiB/s)…",
                            release.version,
                            *downloaded as f64 / (1024.0 * 1024.0),
                            *total as f64 / (1024.0 * 1024.0),
                            mb_s
                        ));
                        ui.add(egui::ProgressBar::new(frac).show_percentage());
                        if ui.button("Cancel Download").clicked() {
                            self.cancel.store(true, Ordering::Relaxed);
                        }
                    }
                    UpdateStatus::ReadyToInstall(staged) => {
                        theme::pill_badge(ui, "UPDATE READY", theme::EMERALD);
                        ui.label(
                            RichText::new(format!(
                                "v{} | {} verified & staged",
                                staged.release.version, staged.release.codename
                            ))
                            .strong()
                            .color(theme::TEXT_PRIMARY),
                        );
                        ui.weak(format!("SHA-256: {}", staged.verification.sha256));
                        ui.colored_label(theme::AMBER, &staged.verification.disclosure);
                        ui.add_space(6.0);
                        if ui
                            .button(
                                RichText::new("Update ready | Install and Restart")
                                    .strong()
                                    .color(theme::EMERALD),
                            )
                            .clicked()
                        {
                            match self.try_install_and_restart(
                                staged,
                                inference_active,
                                compression_active,
                                benchmark_active,
                                serving_active,
                            ) {
                                Ok(()) => trigger_exit = true,
                                Err(err) => self.status = UpdateStatus::Error(err),
                            }
                        }
                    }
                }

                ui.separator();
                let mut changed = ui
                    .checkbox(
                        &mut self.prefs.auto_check_on_startup,
                        "Check for official updates automatically on startup",
                    )
                    .changed();
                changed |= ui
                    .checkbox(
                        &mut self.prefs.auto_download_when_available,
                        "Automatically download & verify new releases (never installs silently)",
                    )
                    .changed();
                if changed {
                    self.save_prefs();
                }
            });
        self.panel_open = open;
        if check_now {
            self.start_check(ctx);
        }
        if let Some(rel) = start_dl {
            self.start_download(rel, ctx);
        }
        if trigger_exit {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }
}
