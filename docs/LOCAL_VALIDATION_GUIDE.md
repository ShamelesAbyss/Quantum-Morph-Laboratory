# Local Validation Guide

This guide lists the checks that can only be completed on the owner's workstation (Legion 7, i9-14900HX, RTX 4070 8 GB, 32 GB RAM, Windows 11). Cloud CI validated formatting, Clippy, tests and Windows/Linux builds; it did **not** run GPU workloads, touch local drives, or reproduce the 24B incident. Record every result (pass, fail, full error text) in `HANDOFF.md`.

## 1. Install and smoke test
GUI: download the `v0.9.2` Windows portable package from the repository's GitHub Releases section, verify it against `SHA256SUMS.txt`, extract to `D:\QML\app`, launch `qml-desktop.exe`, and confirm the title bar/version shows `v0.9.2`.

CLI equivalent:
```powershell
Get-FileHash .\Quantum-Morph-Laboratory-*-windows-x64-portable.zip -Algorithm SHA256
D:\QML\app\qml.exe version
D:\QML\app\qml.exe help
```

## 2. Container integrity on the target volumes
Run a small known-good forge on each volume to exercise the verified copy path on real storage:
```powershell
qml morph D:\models\LFM2.5-350M\model.safetensors --method int3 --output D:\QML-TEST\int3.qmf --max-threads 10 --min-free-ram-gib 6
qml morph D:\models\LFM2.5-350M\model.safetensors --method int3 --output D:\QML-TEST\int3-cscratch.qmf --scratch-dir C:\QML-SCRATCH --max-threads 10
qml inspect-qmf D:\QML-TEST\int3.qmf
```
Expected: both publish without any `integrity` warning. Any `WARNING: ... integrity re-read(s) matched` line is a finding: copy it into HANDOFF.md.

## 3. Re-run the 24B Resonance ladder (incident confirmation)
GUI: not available for ladder runs in `v0.9.2` (the desktop Advanced Research Campaigns view is planned for `v0.10.0`). Use the CLI command below.

CLI equivalent (same paths as the `docs/CHIMERA_HANDOFF.md` continuation command, plus the new resource flags):
```powershell
$src24 = "D:\QML-CHIMERA\original-models\LFM2.5-24B-A2B"
$out24 = "D:\QML-CHIMERA\compressed-qmf\LFM2.5-24B-A2B"
qml resonance-ladder `
  --model "$src24" --config "$src24\config.json" --tokenizer "$src24\tokenizer.json" `
  --streaming-ref --calibrate --profiles "int3,qmr-200-v2,qmr-175-v2" `
  --backend gpu-hybrid --kv-cache int8 --out-dir $out24 `
  --max-threads 10 --min-free-ram-gib 6 --checkpoint-dir "$out24\.ckpt" --progress --json |
  Out-File -Encoding utf8 "$out24\ladder-v0.9.2.json"
```
The `[resources]` line must show scratch on `D:`. If it fails, the error now names the stage, tensor/blob, byte range and class:
- `scratch payload re-read failed ... persistent:` → the stored scratch bytes are wrong (storage path, or memory corruption before the write). Re-run with `--scratch-dir` on another volume (e.g. `C:\QML-SCRATCH`), check free space, exclude the folder from antivirus real-time scanning, and run `chkdsk D: /scan`.
- `... unstable:` (any stage) → host stability. Reduce `--max-threads` to `8`, run Windows Memory Diagnostic, check for WHEA/DPC events in Event Viewer, and confirm BIOS/driver currency.
- `staged artifact verification failed` with no blob named → header/manifest region; report it as a format bug.

A large calibration is cached under `_cal_profile.qcal.d\` and reused on the next run if it verifies; it is rejected (and must be deleted manually) if the model, tokenizer, config or calibration set changed.

## 4. GPU checks (not performed in cloud)
```powershell
qml benchmark D:\QML-CONVERGENCE\ladder-24b\<profile>.qmf --backend gpu-hybrid --json   # run `qml help` for the exact options of your build
```
Record tok/s, peak VRAM, and capability score. Do not compare against cloud numbers; none exist.

## 5. Reporting
Append to `HANDOFF.md`: date, build tag, command, full output tail, pass/fail per step. Update `docs/incidents/2026-12-24B-CRC32.md` status only on repeated clean 24B publication.
