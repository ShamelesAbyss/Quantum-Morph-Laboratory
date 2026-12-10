//! Shared desktop entry for the CLI's frozen benchmark, independent of forge campaigns.
use eframe::egui;
use std::{
    path::PathBuf,
    process::{Child, Command, Stdio},
};
#[derive(Default)]
pub struct Run {
    child: Option<Child>,
    dir: Option<PathBuf>,
    message: String,
}
impl Drop for Run {
    fn drop(&mut self) {
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}
impl Run {
    fn start(&mut self, model: PathBuf, root: PathBuf) -> Result<(), String> {
        let exe = qml_campaign::locate_qml_executable()
            .ok_or_else(qml_campaign::engine::installation_hint)?;
        let exe = qml_campaign::engine::verify_engine(&exe)?;
        let dir = root.join(format!(
            "scribe-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|e| e.to_string())?
                .as_nanos()
        ));
        std::fs::create_dir(&dir).map_err(|e| e.to_string())?;
        self.dir = Some(dir.clone());
        let log =
            std::fs::File::create_new(dir.join("benchmark.log")).map_err(|e| e.to_string())?;
        let mut cmd = Command::new(exe);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x08000000);
        }
        self.child = Some(
            cmd.arg("benchmark")
                .arg(model)
                .args([
                    "--suite",
                    "scribe-suite-v1",
                    "--backend",
                    "cpu",
                    "--json-out",
                ])
                .arg(dir.join("report.json"))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(log)
                .spawn()
                .map_err(|e| e.to_string())?,
        );
        self.message = "Running 16 frozen prompts on CPU.".into();
        Ok(())
    }
    pub fn show(&mut self, ui: &mut egui::Ui) {
        if let Some(c) = self.child.as_mut() {
            match c.try_wait() {
                Ok(Some(s)) => {
                    self.child = None;
                    self.message = if s.success() {
                        "Complete: see report.json for checks and raw evidence.".into()
                    } else {
                        format!("Benchmark stopped ({s}); see benchmark.log for diagnostics.")
                    }
                }
                Ok(None) => {
                    ui.ctx()
                        .request_repaint_after(std::time::Duration::from_millis(300));
                }
                Err(e) => self.message = e.to_string(),
            }
        }
        ui.label("Frozen SCRIBE benchmark: select a local QMF with sibling config.json and tokenizer.json, then a results folder. This loads a separate CPU model. No compression or training.");
        if ui
            .add_enabled(
                self.child.is_none(),
                egui::Button::new("Run SCRIBE on existing QMF…"),
            )
            .clicked()
            && let Some(p) = rfd::FileDialog::new()
                .add_filter("QMF", &["qmf"])
                .pick_file()
            && let Some(root) = rfd::FileDialog::new()
                .set_title("Select evidence directory")
                .pick_folder()
            && let Err(e) = self.start(p, root)
        {
            self.message = e
        }
        if let Some(c) = self.child.as_mut()
            && ui.button("Stop benchmark").clicked()
        {
            let _ = c.kill();
        }
        ui.label(&self.message);
        if let Some(d) = &self.dir {
            ui.monospace(d.display().to_string());
        }
    }
}
