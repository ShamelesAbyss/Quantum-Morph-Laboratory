# PROJECT GENESIS research ledger

## Scope and baseline

Owner-authorized model campaigns and archival refinement on v0.11.0 ASCENSION,
source 787a3c85b8f33b99f8bfc3c8741bc19d0a2a90c9; initial main
0620d7b43d6fc1a6829795565e28b3b6abba201c. No application redesign, historical
campaign restart or software release merely for model publication.
The working clone is independent. The previous checkout is strictly off-limits.

Initial anonymous inventory: six model repositories and six collection members.
Anonymous metadata reconciliation confirmed 20 QMF artifacts totalling exactly
63,323,425,796 bytes, each with an authoritative LFS SHA-256. The pinned snapshot
is in `experiments/genesis/hf-inventory-before.json`.

## Active claim

Qwen/Qwen2.5-Coder-1.5B-Instruct, revision
2e1fd397ee46e1388853d2af2c993145b0f1098a. No overlapping local QML compression
process was observed. Only metadata for subsequent candidates has been acquired;
no subsequent model weights may be acquired before this campaign is completed.

Use the verified native v0.11.0 distribution, maximum ten compression workers,
six GiB RAM floor, initial context 2048, INT8 KV, streaming reference and durable
calibration/checkpoints. General and LaTeX activation calibration are experiments,
not training or evidence of a LaTeX specialist. Preserve the frozen SCRIBE suite.

## Evidence and current limits

Actual workstation: Windows 11, i9-14900HX, 32 logical processors, approximately
31.78 GiB installed RAM, NVIDIA RTX 4070 Laptop GPU with 8188 MiB usable VRAM.
NVML responds; antivirus and real-time protection are enabled. Initial measured
available RAM was approximately 16.3 GiB; free D: capacity exceeded 569 GB.
Bounded synthetic GPU/storage preflight passed: three repeated GPU runs, matching
storage rereads, and native WGPU Hybrid/Vulkan routing on the physical RTX 4070
with 15 resident operators and zero CPU fallback operators. This is a smoke test,
not a hardware stress certification or foundation-model quality measurement.
The original checkpoint is 3,087,467,144 bytes; SHA-256
`c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8`
matches the pinned upstream LFS digest and the source is read-only.
Native admission accepted Qwen2, 28 layers, hidden size 1536, vocabulary 151936.
The general INT3/QMR-275 campaign is running streaming reference evaluation.
A derived runtime configuration changes only maximum context to 2048; the
upstream configuration is preserved. All three suites use 1024 maximum generated
tokens, deterministic native suite decoding, INT8 KV and GPU-hybrid execution.
The planned LaTeX-calibrated QMR-275 comparison uses the same evaluation settings.
Built-in general and LaTeX corpora are not token-budget matched: any comparison
is descriptive and cannot isolate a causal domain-calibration benefit.
No foundation-model compression or benchmark result is claimed yet.

SCRIBE has sixteen tasks and 63 deterministic structural checks. These are not
mathematical correctness scores. Windows isolated TeX compilation is unavailable;
no unsandboxed compiler fallback is authorized. The historical Liquid 24B
integrity incident remains unresolved and untouched.
