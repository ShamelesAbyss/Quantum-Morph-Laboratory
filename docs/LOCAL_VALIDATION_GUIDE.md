# Local Validation Guide

This guide covers the checks that can only be done on the owner's workstation: a Legion 7 with an i9-14900HX, RTX 4070 8 GB, 32 GB RAM and Windows 11, using volumes `C:` and `D:`. The desktop application is the main workflow. Each step also gives the equivalent CLI command so you can run the laboratory without further agent help.

Cloud CI validated formatting, Clippy, tests, `cargo deny` and the Windows and Linux builds. It did **not** run GPU workloads, touch local drives, render the desktop GUI on a display, or reproduce the 24B incident. Record every result (pass, fail, full error text) in `HANDOFF.md`.

The 24B CRC-32 incident (`docs/incidents/2026-12-24B-CRC32.md`) remains **awaiting local confirmation**.

## 1. Install the latest release

GUI:
1. Open the repository's GitHub Releases section and download the latest stable `Windows-x64-Portable.zip` and `SHA256SUMS.txt`.
2. Verify the ZIP against the checksum.
3. Extract it to `D:\QML\app` and launch `qml-desktop.exe`.
4. Confirm the version shown in the application.

The portable ZIP contains both `qml-desktop.exe` and the `qml.exe` engine. The desktop locates the engine next to itself. The standalone `.exe` asset contains only the desktop application, so with it you must set the engine path manually in the campaign view.

CLI:
```powershell
Get-FileHash .\Quantum-Morph-Laboratory-*-Windows-x64-Portable.zip -Algorithm SHA256   # compare with SHA256SUMS.txt
D:\QML\app\qml.exe version
D:\QML\app\qml.exe help
```

## 2. Host diagnostics

GUI: **System Observatory** shows CPU, SIMD, RAM and WGPU adapter telemetry. Confirm that the RTX 4070 appears as the WGPU adapter.

CLI:
```powershell
qml doctor
nvidia-smi
```

## 3. Container integrity on both volumes

Forge a small known-good model on each volume to exercise the verified copy path on real storage:
```powershell
qml morph D:\models\LFM2.5-350M\model.safetensors --method int3 --output D:\QML-TEST\int3.qmf --max-threads 10 --min-free-ram-gib 6
qml morph D:\models\LFM2.5-350M\model.safetensors --method int3 --output D:\QML-TEST\int3-cscratch.qmf --scratch-dir C:\QML-SCRATCH --max-threads 10
qml inspect-qmf D:\QML-TEST\int3.qmf
```
Expected: both forges publish without any `integrity` warning. Any `WARNING: ... integrity re-read(s) matched` line is a finding. Copy it into `HANDOFF.md`.

## 4. Advanced Research Campaign on LFM2.5-24B-A2B (primary workflow)

GUI: open **Q-Forge Studio** and switch the toggle from **SINGLE ARTIFACT FORGE** to **ADVANCED RESEARCH CAMPAIGNS**.

1. **Source.** Use **Sharded Folder...** to select `D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B`. The view inspects the checkpoint and runs architecture admission. Unsupported architectures are refused before any work starts.
2. **Output.** The default is `D:\QML-CHIMERA\research-campaigns` when `D:` exists. Each campaign gets its own subfolder (see section 9).
3. **Compression profiles.** **Defaults** pre-selects a small recommended set. Profiles are never all selected automatically. For incident confirmation, select **INT3** (Conventional baseline), **QMR-200-v2** and **QMR-175-v2** (Project Resonance), matching the original failing ladder.
4. **Evaluation.** Tick **Streaming reference (large models)** and **GPTQ calibration**.
5. **Backend / KV cache.** Choose `gpu-hybrid` and `int8`.
6. **Resources.** Set **threads** to `10` (lower to `8` if the host is unstable), **min free RAM GiB** to `6`, and **max temp GiB** to suit the free space on `D:`. Tick **Forge checkpoints**.
7. **Benchmarks.** Choose `titan-suite-v1`, `chimera-suite-v1`, or both.
8. **Integrity.** Keep **Re-verify artifact SHA-256 for archive** enabled.
9. Click **Estimate resources**. The tiles show source size, output-volume free space and host RAM. They are estimates, not measurements.
10. Click **BEGIN RESEARCH CAMPAIGN**, review the summary, then click **Confirm and start**.

While the campaign runs:
- **Monitoring.** The stage grid tracks 12 stages: source inspection, admission, reference evaluation, calibration, compression, integrity verification, numerical evaluation, model benchmarks, runtime performance, report, recovery bundle and archival. **Live engine telemetry** shows the current profile, forge progress, threads, free host RAM and scratch usage. **Engine log (tail)** shows the engine output. Watch VRAM separately in Task Manager or `nvidia-smi`. The desktop does not measure VRAM.
- **Cancel** stops the engine child process. **Pause is not supported and is not offered.**
- **Recovery after interruption.** Interrupted campaigns, including those cut off by a crash or power loss, are marked as such. Reopen the campaign from **Campaign history** and click **Resume**. Verified reference evaluations, calibration caches and published artifacts are reused. Unevaluated leftovers are moved to `recovery\superseded\`; they are never deleted.
- **Results.** The profile table shows status, KL, top-1 agreement, PPL ratio and benchmark pass rate. Values that were not measured are shown as `not measured`.
- **Q-Synapse.** **Register in Q-Hub** and **Open in Q-Synapse** load a successful artifact for interactive use.
- **Reports.** **Export report** writes the campaign report, and **Comparison (measured values only)** compares selected campaigns.

CLI equivalent. This runs the same engine the desktop drives. `--events` emits machine-readable `QML-EVENT` lines.
```powershell
$src24 = "D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B"
$out24 = "D:\QML-CHIMERA\compressed-qmf\LFM2.5-24B-A2B"
qml resonance-ladder `
  --model "$src24" --config "$src24\config.json" --tokenizer "$src24\tokenizer.json" `
  --streaming-ref --calibrate --profiles "int3,qmr-200-v2,qmr-175-v2" `
  --backend gpu-hybrid --kv-cache int8 --out-dir $out24 `
  --max-threads 10 --min-free-ram-gib 6 --checkpoint-dir "$out24\.ckpt" --progress --json |
  Out-File -Encoding utf8 "$out24\ladder-v0.10.0.json"
```
To recover from an interrupted run, re-run the same command. Verified checkpoints and the cached calibration under `_cal_profile.qcal.d\` are reused. A cache is rejected, and must be deleted manually, if the model, tokenizer, config or calibration set changed.

## 5. Interpreting a 24B failure

The `[resources]` line (CLI) and the resource tiles (GUI) must show scratch on `D:`. If the run fails, the error names the stage, tensor or blob, byte range and failure class:
- `scratch payload re-read failed ... persistent:` means the stored scratch bytes are wrong, either from the storage path or from memory corruption before the write.
  - Re-run with `--scratch-dir C:\QML-SCRATCH`.
  - Check free space.
  - Exclude the folder from antivirus real-time scanning.
  - Run `chkdsk D: /scan`.
- `... unstable:` at any stage points to host stability.
  - Reduce threads to `8`.
  - Run Windows Memory Diagnostic.
  - Check Event Viewer for WHEA or DPC events.
  - Confirm that BIOS and drivers are current.
- `staged artifact verification failed` with no blob named points to the header or manifest region. Report it as a format bug.

Change the incident status only after repeated clean 24B publications.

## 6. TITAN and CHIMERA benchmarks (GPU, not performed in cloud)

GUI: the campaign's **Model benchmarks** stage runs the selected suite (one suite per campaign) for each successful profile; run the other suite from the **Benchmarks** view or the CLI below. The **Benchmarks** view runs a single artifact on its own.

CLI:
```powershell
$p = "D:\QML-CHIMERA\research-campaigns\<campaign>\profiles\int3.qmf"
qml benchmark $p --config "$src24\config.json" --tokenizer "$src24\tokenizer.json" --suite titan-suite-v1 --backend gpu-hybrid --kv-cache int8 --json-out bench-titan.json --csv-out bench-titan.csv
qml benchmark $p --config "$src24\config.json" --tokenizer "$src24\tokenizer.json" --suite chimera-suite-v1 --backend gpu-hybrid --kv-cache int8 --json-out bench-chimera.json
```
Record tok/s, peak VRAM from `nvidia-smi`, and the capability score. Do not compare against cloud numbers, because no RTX 4070 numbers exist from the cloud.

## 7. Inspect results and verify artifacts

GUI: open the campaign folder with **Open folder**. `reports\campaign-report.md`, `reports\profiles.csv` and `reports\results.json` hold the numerical results. The QMF Explorer validates any `.qmf`.

CLI:
```powershell
cd D:\QML-CHIMERA\research-campaigns\<campaign>
qml inspect-qmf profiles\int3.qmf
Get-Content SHA256SUMS.txt | ForEach-Object { $h,$f = $_ -split '  ',2; if ((Get-FileHash $f -Algorithm SHA256).Hash.ToLower() -ne $h) { "MISMATCH $f" } }
```
No output from the loop means every archived file matches.

## 8. Recovery bundles and archival

The **Recovery bundle** stage re-verifies every published artifact's SHA-256. It then copies `config.json` and `tokenizer.json` into `recovery\`, together with `RECOVERY.md` and `recovery-manifest.json`. The **Research archival** stage writes `SHA256SUMS.txt` and `archival-manifest.json` at the campaign root, with attribution to ShamelesAbyss.

Both stages are local only. Nothing is uploaded. Publishing to Hugging Face requires separate authorization from the owner and is not done by the campaign controller.

## 9. Campaign directory layout

```
<campaign>\
  campaign.json            resumable state (12 stages, config, profile records)
  source-manifest.json     resolved source files, sizes, architecture admission
  environment.json         engine version, host CPU/RAM snapshot
  profiles\<label>.qmf     published artifacts (atomic publication)
  checkpoints\             forge checkpoints (when enabled)
  benchmarks\              ladder-results-run<N>.json, <label>.json/.csv
  reports\                 campaign-report.md, profiles.csv, results.json
  recovery\                RECOVERY.md, recovery-manifest.json, config/tokenizer, superseded\
  logs\                    ladder-run<N>.log
  SHA256SUMS.txt           archive checksums (excludes campaign.json and itself)
  archival-manifest.json   archive manifest
```

## 10. Reporting

Append the following to `HANDOFF.md`:
- date
- release tag
- GUI steps or CLI command used
- full output tail
- pass or fail for each section above

## 11. v0.10.1 desktop checks (not rendered in cloud)

Open **Q-Forge Studio → ADVANCED RESEARCH CAMPAIGNS** and check each item at three settings: a 2560×1440 window, a small window of about 1280×720, and Windows display scaling at 150% or more.
- Path fields fill the card width. A long path such as `D:\QML-CHIMERA\research-campaigns` is fully readable or shows in full on hover. No label, field or button is clipped or overlapping.
- Selecting the LFM2.5-24B-A2B folder fills in `config.json`, `tokenizer.json` and the campaign name. Editing one of them and then reselecting the source keeps your edit.
- The engine field shows `found` for the bundled `qml.exe` (portable ZIP).
- Clearing a required field disables **BEGIN RESEARCH CAMPAIGN** and lists the problem.
- **Estimate resources** shows **Storage needed (est.)**. The confirmation summary lists source, output, profiles and limits.
- Restarting the app after a started campaign restores the folders, engine and limits, but not the profile selection.
- **System Observatory** shows the version as `v0.10.1 PROJECT CONVERGENCE` and lists frame timing. **Copy diagnostics report** pastes without your user name or paths.

GPU timing (owner only; never substitute cloud numbers): run the same artifact twice, changing only the backend, and record tok/s and peak VRAM (`nvidia-smi`):
```powershell
qml benchmark $p --config "$src24\config.json" --tokenizer "$src24\tokenizer.json" --suite titan-suite-v1 --backend cpu --kv-cache int8 --json-out bench-cpu.json
qml benchmark $p --config "$src24\config.json" --tokenizer "$src24\tokenizer.json" --suite titan-suite-v1 --backend gpu-hybrid --kv-cache int8 --json-out bench-gpu.json
```
