# OPERATION LUMINA — Non-Destructive Incident & Crash Evidence Audit

**Audit Date:** 2026-12-19  
**Workstation:** Lenovo Legion 7 16IRX9 (`83FD`), Intel Core i9-14900HX, 31.78 GiB visible RAM, NVIDIA GeForce RTX 4070 Laptop GPU (`7.76 GiB` VRAM), Windows 11 Home `26H2` (`26300.10251`).  
**Scope:** Strictly read-only inspection of Windows Event Logs (`Application` and `System`), minidump metadata, and preserved PRISMATIC campaign logs. No invasive OS/driver/disk/firmware changes were performed, and no crash was intentionally reproduced.

---

## 1. Recorded User-Mode `0xc0000005` Application Errors (Last 10 Days)

| Timestamp (Local) | Process | Module / Stamp | Exception | Notes |
|---|---|---|---|---|
| `2026-12-13 09:20:34 AM` | `qml.exe` | `0x6b1dde68` | `0xc0000005` | Pre-`v0.12.4` binary |
| `2026-12-13 11:06:31 PM` | `MsMpEng.exe` (`4.18.26100.4`) | Windows Defender | `0xc0000005` | Unrelated OS security service |
| `2026-12-13 11:17:06 PM` | `MsMpEng.exe` (`4.18.26100.4`) | Windows Defender | `0xc0000005` | Unrelated OS security service |
| `2026-12-14 08:27:22 AM` | `MsMpEng.exe` (`4.18.26100.4`) | `unknown` | `0xc0000005` | Unrelated OS security service |
| `2026-12-14 04:31:11 PM` | `qml_runtime-81103a4eb5a85440.exe` | `0x6b208990` | `0xc0000005` | Debug test binary (`target/debug/build/qml-runtime/...`) |
| `2026-12-14 10:19:36 PM` | `qml.exe` (`v0.12.4`) | `0x6b20cb1d` / offset `0x90784e` | `0xc0000005` | `D:\QML-GENESIS\tools\v0.12.4\portable\qml.exe` |
| `2026-12-14 11:38:43 PM` | `qml.exe` (`v0.12.4`) | `0x6b20cb1d` / offset `0x90784e` | `0xc0000005` | Same fault offset (`0x90784e`) |
| `2026-12-14 11:39:42 PM` | `MsMpEng.exe` (`4.18.26110.10`) | `unknown` | `0xc0000005` | 59 seconds after `qml.exe` crash |
| `2026-12-15 12:23:24 AM` | `MsMpEng.exe` (`4.18.26110.10`) | `mpengine.dll` | `0xc0000005` | Unrelated OS security service |
| `2026-12-15 01:29:03 AM` | `qml.exe` (`v0.12.4`) | `0x6b20cb1d` / offset `0x90785c` | `0xc0000005` | Within 14 bytes of prior `qml.exe` fault offset |
| `2026-12-15 01:54:37 AM` | `qml.exe` (`v0.12.4`) | `0x6b20cb1d` | `0xc0000005` | PRISMATIC extended reasoning run (`qmr-300-general R01`) |
| `2026-12-18 03:46:24 AM` | `MsMpEng.exe` (`4.18.26110.10`) | Windows Defender | `0xc0000005` | Occurred 3 days after PRISMATIC stopped |
| `2026-12-18 11:49:47 AM` | `MsMpEng.exe` (`4.18.26110.10`) | Windows Defender | `0xc0000005` | Occurred 3 days after PRISMATIC stopped |
| `2026-12-18 11:41:58 PM` | `setup.tmp` (`51.1052.0.0`) | `0x506a75b5` | `0xc0000005` | Unrelated installer process |

## 2. Recorded Kernel BugChecks / Unexpected Shutdowns

- **`2026-12-15 02:19:55 AM`** — `Microsoft-Windows-Kernel-Power` Event ID `41` (unexpected reboot).
- **`2026-12-15 02:20:12 AM`** — `EventLog` Event ID `6008` (previous shutdown at `02:17:51 AM` was unexpected).
- **`2026-12-15 02:20:17 AM`** — `Microsoft-Windows-WER-SystemErrorReporting` Event ID `1001`:
  - `BugCheck 0x0000003b` (`SYSTEM_SERVICE_EXCEPTION`)
  - Parameters: `(0x00000000c0000005, 0xfffff801342b32a4, 0xfffffb82b173e630, 0x0000000000000000)`
  - Full dump present: `C:\WINDOWS\MEMORY.DMP`
  - Minidump present: `C:\WINDOWS\Minidump\121526-20750-01.dmp` (`8,645,660` B)
- **Prior separate minidump:** `C:\WINDOWS\Minidump\120526-24421-01.dmp` (`17,895,708` B, `2026-12-05 04:47:44 PM`, pre-PRISMATIC).

## 3. Factual Assessment (No Speculative Attribution)

1. **Two distinct observations must NOT be conflated:**
   - Repeated `qml.exe` (`v0.12.4`) `0xc0000005` faults clustered at offsets `0x90784e` / `0x90785c` warrant auditing WGPU/Vulkan resource teardown lifetimes inside `qml-hardware` / `qml-runtime` (performed in Milestone 4).
   - Simultaneously, **unrelated OS and installer processes (`MsMpEng.exe` 7 times, `setup.tmp` once) also faulted with `0xc0000005` across `12/13–12/18`**, including days after QML stopped running, alongside an earlier `12/05` BSOD minidump.
2. **Root cause status:** **UNRESOLVED.** Neither Vulkan, `qml.exe`, `Ntfs.sys`, nor specific hardware is established as the sole cause of the `0x3b` BSOD without privileged WinDbg symbol analysis of `121526-20750-01.dmp` and independent host stability diagnostics (e.g., RAM/CPU/storage checks). We recommend the owner run non-destructive host memory/microcode diagnostics separately from LUMINA.
3. **Mitigation in LUMINA:** Strict sequential GPU workloads, `>= 6.0 GiB` free host RAM admission floor, explicit WGPU resource drop-order review, durable JSON checkpointing for `Q-UPDATE`, and immediate halt on any unexpected crash.
