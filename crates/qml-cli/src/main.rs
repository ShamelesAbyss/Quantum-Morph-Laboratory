mod benchmark_cli;
mod calibration_corpus;
mod convergence_benchmark;
mod scribe_benchmark;
mod serve_cli;

use qml_core::{DenseMatrix, DeterministicRng};
use qml_forge::{
    ForgeControl, ForgeModelScope, ForgeResourcePolicy, TransformStrategy,
    compare_safetensors_and_qmf, forge_path_to_file_atomic_with_options, forge_safetensors_to_qmf,
};
use qml_format::{QmfArchiveV1, QmfBudget, QmfFileReader, QmfRankOne, peek_qmf_version};
use qml_genesis::{GenesisConfig, run_genesis};
use qml_model::{
    PayloadBudget, SafetensorsFile, inspect_gguf as parse_gguf_metadata,
    inspect_safetensors as parse_safetensors_metadata,
};
use qml_quant::{
    BehaviorImportanceMap, FactorPrecision, ResonanceProfile, benchmark_conventional_baselines,
    compare_rmq_vs_baselines,
};
use qml_runtime::{
    QCoreModel, TransformerConfig, evaluate_inference_fidelity,
    generate_synthetic_llama_safetensors,
};
use qml_scope::{ScopeConfig, analyze_safetensors};
use qml_tokenizer::BpeTokenizer;
use serde::Serialize;
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Cursor};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const HELP: &str = r#"Quantum Morph Laboratory (qml)
Don't just compress intelligence. Transform its representation.

USAGE:
    qml <COMMAND> [OPTIONS]

COMMANDS (SERVE & Q-HUB ECOSYSTEM):
    serve [OPTIONS]                      Start standalone loopback QML Serve daemon (OpenAI + Ollama APIs, port 11435)
    status [--port P] [--json]           Show live QML Serve daemon status, GPU residency, and queue telemetry
    ps [--port P] [--json]               List resident loaded models in QML Serve
    stop [MODEL] [--daemon] [--port P]   Unload a model (or stop the QML Serve daemon with --daemon)
    pull REPO [--variant FILE.qmf]       Download, SHA-256 verify, and register a QMF bundle (or --checkpoint)
    import PATH [--name ID]              Validate and register a local QMF artifact/bundle into Q-Hub
    list [--scan] [--json]               List all models registered in the shared Q-Hub library
    show MODEL [--json]                  Show metadata, paths, architecture, and license for a registered model
    rm MODEL [--delete-files]            Remove a model from Q-Hub (optionally deleting managed files)
    run MODEL [--prompt TEXT] [OPTS]     Interactive chat or single-shot prompt (uses daemon if active, else GPU Q-Core)

COMMANDS (SCIENTIFIC LABORATORY):
    doctor                               Show host platform & CPU SIMD diagnostics
    inspect-safetensors [--json] PATH    Read Safetensors metadata only (16 MiB header cap)
    inspect-gguf [--json] PATH           Read GGUF v2/v3 metadata & tensor directory only
    inspect-qmf [--json] PATH            Validate an experimental QMF v0 or v1 file
    scope [OPTIONS] PATH                 Run Q-Scope neural tensor, spectral & cross-layer analysis
    baseline [--json] [--synthetic|PATH] Run conventional quantization baselines with full byte accounting
    rmq-ablate [--json]                  Run RMQ vs baseline ablation (correlated + Gaussian control)
    morph PATH --method M --output OUT   Transform a Safetensors file into an experimental QMF v1 artifact
    compare SOURCE.safetensors OUT.qmf   Verify a QMF v1 artifact directly against its source Safetensors
    infer-demo [--json]                  Run native Q-Core CPU inference & KL-divergence comparison
    generate QMF --config C --tokenizer T --prompt P [OPTS]
                                         Run real text generation with Q-Core + BPE tokenizer
    benchmark MODEL_OR_QMF [OPTS]        Run TITAN, CHIMERA or SCRIBE on a local model
    campaign run CONFIG.json             Run a desktop-compatible research campaign
    campaign resume DIR                  Verify identities and resume a preserved campaign
    prepare-publication MODEL.qmf        Verify artifact and print offline review manifest (never uploads)
    genesis [--json] [--synthetic|PATH]  Run Q-Genesis multi-objective evolutionary representation search
    resonance-ladder [OPTIONS]           Run Project Resonance sub-3-bit ladder (3.00 -> 1.50 bpp) & capability suite
    demo-rank1 [--output PATH]           Run the original synthetic rank-one QMF v0 demo
    help                                 Show this help text
    version [--json]                     Show the CLI version (JSON includes engine protocol)
    scribe-replay DIR                    Recheck saved SCRIBE responses without inference

MORPH METHODS (--method):
    fp16 | bf16 | int8 | int4 | int4-asym | int3 | int2 | int2-echo | ternary | vq |
    qmr-300 | qmr-275 | qmr-250 | qmr-225 | qmr-200 | qmr-175 | qmr-150 |
    qmr-200-v2 | qmr-190 | qmr-180 | qmr-175-v2 | qmr-165 | qmr-150-v2 |
    svd | rmq | rmq-core | rmq-gated | map

Imported model files are always opened read-only and never modified. QMF v0/v1,
RMQ, MAP, Q-Core, and Q-Genesis are active experimental research prototypes."#;

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    match args.next().as_deref() {
        Some("serve") => serve_cli::run_serve(args.collect()),
        Some("status") => serve_cli::run_status(args.collect()),
        Some("ps") => serve_cli::run_ps(args.collect()),
        Some("stop") => serve_cli::run_stop(args.collect()),
        Some("pull") => serve_cli::run_pull(args.collect()),
        Some("import") => serve_cli::run_import(args.collect()),
        Some("list") => serve_cli::run_list(args.collect()),
        Some("show") => serve_cli::run_show(args.collect()),
        Some("rm") => serve_cli::run_rm(args.collect()),
        Some("run") => serve_cli::run_chat_session(args.collect()),
        Some("benchmark") => benchmark_cli::run_benchmark(args.collect()),
        Some("campaign") => {
            let v: Vec<_> = args.collect();
            let result = (|| -> Result<(), String> {
                let [action, path] = v.as_slice() else {
                    return Err("usage: qml campaign run CONFIG.json | resume DIRECTORY".into());
                };
                let exe = std::env::current_exe().map_err(|e| e.to_string())?;
                let runner = match action.as_str() {
                    "run" => {
                        use std::io::Read;
                        let mut b = Vec::new();
                        File::open(path)
                            .and_then(|f| f.take(1024 * 1024 + 1).read_to_end(&mut b))
                            .map_err(|e| e.to_string())?;
                        if b.len() > 1024 * 1024 {
                            return Err("Configuration exceeds 1 MiB".into());
                        }
                        qml_campaign::CampaignRunner::start(
                            serde_json::from_slice(&b).map_err(|e| e.to_string())?,
                            exe,
                        )?
                    }
                    "resume" => qml_campaign::CampaignRunner::resume(Path::new(path), exe)?,
                    _ => return Err("Use run or resume".into()),
                };
                eprintln!(
                    "Campaign directory: {}",
                    runner.snapshot().directory.display()
                );
                let state = runner.wait();
                for stage in &state.stages {
                    eprintln!("{}: {:?}", stage.stage.title(), stage.status);
                }
                if !state.stages.iter().all(|s| s.status.is_satisfied()) {
                    return Err("Campaign did not complete; evidence preserved.".into());
                }
                Ok(())
            })();
            if let Err(e) = result {
                eprintln!("{e}");
                ExitCode::FAILURE
            } else {
                ExitCode::SUCCESS
            }
        }
        Some("prepare-publication") => {
            let v: Vec<_> = args.collect();
            let result = (|| -> Result<serde_json::Value, String> {
                let [p] = v.as_slice() else {
                    return Err("usage: qml prepare-publication MODEL.qmf".into());
                };
                let file = File::open(p).map_err(|e| e.to_string())?;
                let bytes = file.metadata().map_err(|e| e.to_string())?.len();
                let mut reader =
                    QmfFileReader::open(file, &QmfBudget::default()).map_err(|e| e.to_string())?;
                let digest = reader
                    .verify_integrity_streaming()
                    .map_err(|e| e.to_string())?;
                Ok(
                    serde_json::json!({"format":"qml-publication-review-v1","qml_version":qml_core::release::VERSION,"qmf_sha256":digest,"bytes":bytes,"whole_file_crc32":"verified","license_review":"required","source_revision":"operator must supply","quality_evidence":"not supplied","model_card":"operator must review limitations and provenance","upload":"not performed","operator_approval":"required before publication"}),
                )
            })();
            match result {
                Ok(report) => {
                    println!("{report}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("scribe-replay") => {
            let paths: Vec<_> = args.collect();
            if paths.len() != 1 {
                eprintln!("usage: qml scribe-replay RAW_RESPONSE_DIRECTORY");
                return ExitCode::from(2);
            }
            match scribe_benchmark::replay(std::path::Path::new(&paths[0])) {
                Ok(report) => {
                    println!("{report}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("doctor") if args.next().is_none() => doctor(),
        Some("demo-rank1") => demo_rank_one(args.collect()),
        Some("inspect-qmf") => inspect_qmf(args.collect()),
        Some("inspect-safetensors") => inspect_safetensors(args.collect()),
        Some("inspect-gguf") => inspect_gguf(args.collect()),
        Some("scope") => run_scope(args.collect()),
        Some("baseline") => run_baseline(args.collect()),
        Some("rmq-ablate") => run_rmq_ablate(args.collect()),
        Some("morph") => run_morph(args.collect()),
        Some("compare") => run_compare(args.collect()),
        Some("infer-demo") => run_infer_demo(args.collect()),
        Some("generate") => run_generate(args.collect()),
        Some("behavior") => run_behavior_cmd(args.collect()),
        Some("genesis") => run_genesis_cmd(args.collect()),
        Some("resonance-ladder") => run_resonance_ladder_cmd(args.collect()),
        Some("help" | "--help" | "-h") if args.next().is_none() => {
            println!("{HELP}");
            ExitCode::SUCCESS
        }
        Some("version" | "--version" | "-V") => {
            match (args.next().as_deref(), args.next()) {
                (None, None) => println!("qml {}", qml_core::release::VERSION),
                (Some("--json"), None) => {
                    println!("{}", serde_json::json!(qml_campaign::engine::EXPECTED))
                }
                _ => {
                    eprintln!("usage: qml version [--json]");
                    return ExitCode::from(2);
                }
            }
            ExitCode::SUCCESS
        }
        Some(command) => {
            eprintln!("unknown command or unexpected argument: {command}\n\n{HELP}");
            ExitCode::from(2)
        }
        None => {
            println!("{HELP}");
            ExitCode::SUCCESS
        }
    }
}

fn doctor() -> ExitCode {
    let hw = qml_hardware::probe_hardware();
    println!("QML host diagnostics");
    println!("  OS: {}", hw.os);
    println!("  Architecture: {}", hw.arch);
    println!("  CPU: {}", hw.cpu_brand);
    println!("  Available logical parallelism: {}", hw.logical_cores);
    let simd = if hw.simd_features.is_empty() {
        "platform baseline".to_owned()
    } else {
        hw.simd_features.join(", ")
    };
    println!("  CPU SIMD features: {simd}");
    println!(
        "  System RAM: {:.2} GiB available / {:.2} GiB total",
        hw.available_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        hw.total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    println!("  Recommended backend: {}", hw.recommended_backend);
    if hw.gpus.is_empty() {
        println!("  GPU/WGPU adapters: none detected (CPU fallback active)");
    } else {
        println!("  GPU/WGPU adapters ({}):", hw.gpus.len());
        for gpu in &hw.gpus {
            println!(
                "    - {} [{} / {}] max_buffer={:.0} MiB",
                gpu.name,
                gpu.device_type,
                gpu.backend,
                gpu.max_buffer_size as f64 / (1024.0 * 1024.0)
            );
        }
    }
    ExitCode::SUCCESS
}

fn demo_rank_one(args: Vec<String>) -> ExitCode {
    let output = match parse_output_path(&args) {
        Ok(path) => path.unwrap_or_else(|| PathBuf::from("experiments/rank1-demo.qmf")),
        Err(message) => {
            eprintln!("{message}\n\n{HELP}");
            return ExitCode::from(2);
        }
    };

    match run_rank_one_demo(&output) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("rank-one demo failed: {error}");
            ExitCode::FAILURE
        }
    }
}

fn parse_output_path(args: &[String]) -> Result<Option<PathBuf>, String> {
    if args.is_empty() {
        return Ok(None);
    }
    if args.len() == 2 && args[0] == "--output" {
        return Ok(Some(PathBuf::from(&args[1])));
    }
    Err("expected either no options or exactly `--output PATH`".to_owned())
}

fn run_rank_one_demo(output: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    let rows = 64;
    let cols = 48;
    let left: Vec<f64> = (0..rows).map(|row| (row as f64 + 1.0) / 64.0).collect();
    let right: Vec<f64> = (0..cols)
        .map(|col| ((col % 11) as f64 - 5.0) / 5.0)
        .collect();
    let data: Vec<f64> = left
        .iter()
        .flat_map(|left_value| {
            right
                .iter()
                .map(move |right_value| left_value * right_value)
        })
        .collect();
    let original = DenseMatrix::from_flat(rows, cols, data)?;

    let factors = original.rank_one_pivot_approximation();
    let reconstruction_error = original.approximation_error(&factors)?;
    let vector: Vec<f64> = (0..cols)
        .map(|index| ((index % 7) as f64 - 3.0) / 7.0)
        .collect();
    let dense_output = original.matvec(&vector)?;
    let factorized_output = factors.matvec(&vector)?;
    let max_matvec_error = dense_output
        .iter()
        .zip(&factorized_output)
        .map(|(dense, compressed)| (dense - compressed).abs())
        .fold(0.0_f64, f64::max);

    let archive = QmfRankOne::new(factors);
    if let Some(parent) = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    let file = File::create(output)?;
    archive.write_to(&mut BufWriter::new(file))?;

    let reloaded = QmfRankOne::read_from(File::open(output)?)?;
    let reloaded_output = reloaded.factors().matvec(&vector)?;
    let reload_matvec_error = factorized_output
        .iter()
        .zip(reloaded_output)
        .map(|(before, after)| (before - after).abs())
        .fold(0.0_f64, f64::max);

    let dense_bytes = rows * cols * std::mem::size_of::<f64>();
    let factor_bytes = reloaded.factors().parameter_bytes_f64();
    let archive_bytes = fs::metadata(output)?.len();

    println!("Synthetic rank-one matrix proof of concept");
    println!("  Matrix dimensions: {rows} x {cols}");
    println!("  Approximation: deterministic largest-pivot cross approximation (rank 1)");
    println!("  Dense f64 tensor bytes: {dense_bytes}");
    println!("  Factor f64 bytes: {factor_bytes}");
    println!("  QMF v0 container bytes: {archive_bytes}");
    println!(
        "  Dense-to-container size ratio: {:.2}x",
        dense_bytes as f64 / archive_bytes as f64
    );
    println!("  Frobenius reconstruction error: {reconstruction_error:.3e}");
    println!("  Dense-vs-factorized matvec max absolute error: {max_matvec_error:.3e}");
    println!("  Pre-save-vs-reload matvec max absolute error: {reload_matvec_error:.3e}");
    println!("  Output: {}", output.display());
    println!(
        "  Scope: generated synthetic fixture only; not a pretrained model or general benchmark"
    );
    println!("  Format status: QMF v0 is experimental and not compatibility-stable");
    Ok(())
}

fn inspect_qmf(args: Vec<String>) -> ExitCode {
    let (json, path) = match args.as_slice() {
        [path] => (false, PathBuf::from(path)),
        [flag, path] if flag == "--json" => (true, PathBuf::from(path)),
        _ => {
            eprintln!("usage: qml inspect-qmf [--json] PATH\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(error) => {
            eprintln!("could not read QMF file {}: {error}", path.display());
            return ExitCode::FAILURE;
        }
    };
    let version = match peek_qmf_version(&bytes) {
        Ok(v) => v,
        Err(error) => {
            eprintln!("could not parse QMF header {}: {error}", path.display());
            return ExitCode::FAILURE;
        }
    };
    match version {
        0 => match QmfRankOne::from_bytes(&bytes) {
            Ok(archive) if json => {
                let summary = serde_json::json!({
                    "version": 0,
                    "representation": "rank_one_f64",
                    "rows": archive.factors().rows(),
                    "cols": archive.factors().cols(),
                    "container_bytes": bytes.len(),
                });
                println!("{}", serde_json::to_string_pretty(&summary).unwrap());
                ExitCode::SUCCESS
            }
            Ok(archive) => {
                println!("Experimental QMF v0 file (not compatibility-stable)");
                println!("  Version: {}", archive.version());
                println!("  Representation: rank-one f64 matrix");
                println!(
                    "  Dimensions: {} x {}",
                    archive.factors().rows(),
                    archive.factors().cols()
                );
                println!(
                    "  Factor parameter bytes: {}",
                    archive.factors().parameter_bytes_f64()
                );
                println!("  Container bytes: {}", bytes.len());
                println!("  Integrity: CRC-32 valid (error detection only; not authentication)");
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("could not read QMF v0 file {}: {error}", path.display());
                ExitCode::FAILURE
            }
        },
        1 => match QmfArchiveV1::from_bytes(&bytes) {
            Ok(archive) if json => match serde_json::to_string_pretty(archive.manifest()) {
                Ok(text) => {
                    println!("{text}");
                    ExitCode::SUCCESS
                }
                Err(error) => {
                    eprintln!("failed to serialize QMF v1 manifest: {error}");
                    ExitCode::FAILURE
                }
            },
            Ok(archive) => {
                let m = archive.manifest();
                println!("Experimental QMF v1 container ({})", m.format_status);
                println!("  Model ID: {}", m.model_id);
                println!("  Architecture: {}", m.architecture);
                println!(
                    "  Source: {} (license: {})",
                    m.source_format, m.source_license
                );
                println!(
                    "  Transformation: {} (seed {})",
                    m.transformation, m.random_seed
                );
                println!(
                    "  Container bytes: {} (payload {} bytes)",
                    bytes.len(),
                    archive.payload_bytes()
                );
                println!("  Shared latent tables: {}", m.shared_latents.len());
                println!("  Tensors: {}", m.tensors.len());
                for t in m.tensors.iter().take(20) {
                    println!("    {} {:?}", t.name, t.shape);
                }
                if m.tensors.len() > 20 {
                    println!("    ... ({} additional tensors)", m.tensors.len() - 20);
                }
                println!("  Integrity: per-blob & whole-file CRC-32 valid");
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("could not read QMF v1 file {}: {error}", path.display());
                ExitCode::FAILURE
            }
        },
        other => {
            eprintln!("unsupported QMF version {other}");
            ExitCode::FAILURE
        }
    }
}

fn inspect_safetensors(args: Vec<String>) -> ExitCode {
    let (json, path) = match args.as_slice() {
        [path] => (false, PathBuf::from(path)),
        [flag, path] if flag == "--json" => (true, PathBuf::from(path)),
        _ => {
            eprintln!("usage: qml inspect-safetensors [--json] PATH\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(error) => {
            eprintln!(
                "could not open Safetensors file {}: {error}",
                path.display()
            );
            return ExitCode::FAILURE;
        }
    };
    match parse_safetensors_metadata(file) {
        Ok(metadata) if json => match serde_json::to_string_pretty(&metadata) {
            Ok(output) => {
                println!("{output}");
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("could not encode Safetensors metadata as JSON: {error}");
                ExitCode::FAILURE
            }
        },
        Ok(metadata) => {
            println!("Safetensors metadata (payload not read)");
            println!("  File bytes: {}", metadata.file_bytes);
            println!("  Header bytes: {}", metadata.header_bytes);
            println!("  Tensor payload bytes: {}", metadata.data_bytes);
            println!("  Tensor count: {}", metadata.tensors.len());
            for tensor in &metadata.tensors {
                println!(
                    "  {}: {} {:?}, bytes {}..{} ({} bytes)",
                    tensor.name,
                    tensor.dtype,
                    tensor.shape,
                    tensor.data_offsets[0],
                    tensor.data_offsets[1],
                    tensor.data_bytes
                );
            }
            if !metadata.metadata.is_empty() {
                println!("  File metadata: {:?}", metadata.metadata);
            }
            println!("  Scope: header validation only; tensor values were not inspected");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!(
                "could not inspect Safetensors file {}: {error}",
                path.display()
            );
            ExitCode::FAILURE
        }
    }
}

fn inspect_gguf(args: Vec<String>) -> ExitCode {
    let (json, path) = match args.as_slice() {
        [path] => (false, PathBuf::from(path)),
        [flag, path] if flag == "--json" => (true, PathBuf::from(path)),
        _ => {
            eprintln!("usage: qml inspect-gguf [--json] PATH\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(error) => {
            eprintln!("could not open GGUF file {}: {error}", path.display());
            return ExitCode::FAILURE;
        }
    };
    match parse_gguf_metadata(file) {
        Ok(metadata) if json => match serde_json::to_string_pretty(&metadata) {
            Ok(output) => {
                println!("{output}");
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("could not encode GGUF metadata as JSON: {error}");
                ExitCode::FAILURE
            }
        },
        Ok(metadata) => {
            println!("GGUF v{} metadata (payload not read)", metadata.version);
            println!("  File bytes: {}", metadata.file_bytes);
            println!("  KV pairs: {}", metadata.kv_count);
            println!("  Tensor count: {}", metadata.tensor_count);
            for (k, v) in metadata.metadata.iter().take(20) {
                println!("  meta {k}: {v:?}");
            }
            for tensor in metadata.tensors.iter().take(25) {
                println!(
                    "  tensor {}: {} {:?}, offset {}",
                    tensor.name, tensor.ggml_type, tensor.dimensions, tensor.offset
                );
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("could not inspect GGUF file {}: {error}", path.display());
            ExitCode::FAILURE
        }
    }
}

fn run_scope(args: Vec<String>) -> ExitCode {
    let mut json = false;
    let mut cfg = ScopeConfig::default();
    let mut path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json = true;
                i += 1;
            }
            "--no-svd" => {
                cfg.compute_svd = false;
                cfg.compute_cross_layer = false;
                i += 1;
            }
            "--max-tensor-mb" => {
                let Some(val) = args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) else {
                    eprintln!("--max-tensor-mb expects a positive integer\n\n{HELP}");
                    return ExitCode::from(2);
                };
                cfg.payload_budget = PayloadBudget {
                    max_tensor_bytes: val.saturating_mul(1024 * 1024),
                    ..cfg.payload_budget
                };
                i += 2;
            }
            "--svd-rank" => {
                let Some(val) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("--svd-rank expects a positive integer\n\n{HELP}");
                    return ExitCode::from(2);
                };
                if val == 0 {
                    eprintln!("--svd-rank must be >= 1\n\n{HELP}");
                    return ExitCode::from(2);
                }
                cfg.svd_max_rank = val;
                i += 2;
            }
            arg if arg.starts_with('-') => {
                eprintln!("unknown option for scope: {arg}\n\n{HELP}");
                return ExitCode::from(2);
            }
            arg => {
                if path.is_some() {
                    eprintln!("unexpected extra positional argument: {arg}\n\n{HELP}");
                    return ExitCode::from(2);
                }
                path = Some(PathBuf::from(arg));
                i += 1;
            }
        }
    }

    let Some(path) = path else {
        eprintln!(
            "usage: qml scope [--json] [--max-tensor-mb N] [--svd-rank K] [--no-svd] PATH\n\n{HELP}"
        );
        return ExitCode::from(2);
    };

    let file = match File::open(&path) {
        Ok(file) => file,
        Err(error) => {
            eprintln!(
                "could not open Safetensors file {}: {error}",
                path.display()
            );
            return ExitCode::FAILURE;
        }
    };

    match analyze_safetensors(file, &cfg) {
        Ok(report) if json => match serde_json::to_string_pretty(&report) {
            Ok(text) => {
                println!("{text}");
                ExitCode::SUCCESS
            }
            Err(error) => {
                eprintln!("could not serialize Q-Scope report as JSON: {error}");
                ExitCode::FAILURE
            }
        },
        Ok(report) => {
            println!("Q-Scope Neural Model Observatory Report");
            println!("  File: {}", path.display());
            println!(
                "  Size: {} bytes (header {}, payload {})",
                report.file_bytes, report.header_bytes, report.data_bytes
            );
            println!(
                "  Tensors: {} total, {} statistically analyzed, {} SVD-analyzed",
                report.summary.total_tensors,
                report.summary.analyzed_tensors,
                report.summary.svd_analyzed_matrices
            );
            println!("  Total parameters: {}", report.summary.total_parameters);
            if let Some(ref name) = report.summary.max_quantization_susceptibility_tensor {
                println!(
                    "  Peak quantization susceptibility: {name} (score {:.2})",
                    report
                        .summary
                        .max_quantization_susceptibility_score
                        .unwrap_or(0.0)
                );
            }
            if let Some(mean_aff) = report.summary.mean_cross_layer_shared_score {
                println!(
                    "  Mean cross-layer subspace affinity ({} pairs): {:.4}",
                    report.cross_layer_relations.len(),
                    mean_aff
                );
            }
            println!("\nTensors:");
            for t in &report.tensors {
                if let Some(ref s) = t.stats {
                    let svd_note = match &t.matrix_structure {
                        Some(m) => format!(
                            " | srank={:.2} erank={:.2} r90={} r99={}",
                            m.stable_rank, m.effective_rank, m.rank_90_energy, m.rank_99_energy
                        ),
                        None => String::new(),
                    };
                    println!(
                        "  {} [{} {:?}] rms={:.4} absmax={:.4} crest={:.2} out6σ={} ent={:.2}b susc={:.2}{}",
                        t.name,
                        t.dtype,
                        t.shape,
                        s.rms,
                        s.absmax,
                        s.crest_factor,
                        s.outlier_6sigma_count,
                        s.shannon_entropy_bits,
                        s.quantization_susceptibility_score,
                        svd_note
                    );
                }
            }
            if !report.cross_layer_relations.is_empty() {
                println!("\nCross-Layer Subspace Relationships (top 10 by shared score):");
                let mut sorted = report.cross_layer_relations.clone();
                sorted.sort_by(|a, b| {
                    b.shared_structure_score
                        .total_cmp(&a.shared_structure_score)
                });
                for rel in sorted.iter().take(10) {
                    println!(
                        "  {:?} {} <-> {}: shared={:.4} (left={:.4}, right={:.4}, cos={:.4})",
                        rel.role,
                        rel.tensor_a,
                        rel.tensor_b,
                        rel.shared_structure_score,
                        rel.left_subspace_affinity,
                        rel.right_subspace_affinity,
                        rel.weight_cosine_similarity
                    );
                }
            }
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("Q-Scope analysis failed for {}: {error}", path.display());
            ExitCode::FAILURE
        }
    }
}

fn run_baseline(args: Vec<String>) -> ExitCode {
    let mut json = false;
    let mut synthetic = false;
    let mut svd_rank = 16_usize;
    let mut tensor_name: Option<String> = None;
    let mut path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json = true;
                i += 1;
            }
            "--synthetic" => {
                synthetic = true;
                i += 1;
            }
            "--svd-rank" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("--svd-rank requires a positive integer");
                    return ExitCode::from(2);
                };
                svd_rank = v.max(1);
                i += 2;
            }
            "--tensor" => {
                let Some(t) = args.get(i + 1) else {
                    eprintln!("--tensor requires a tensor name");
                    return ExitCode::from(2);
                };
                tensor_name = Some(t.clone());
                i += 2;
            }
            arg if arg.starts_with('-') => {
                eprintln!("unknown baseline option: {arg}");
                return ExitCode::from(2);
            }
            arg => {
                path = Some(PathBuf::from(arg));
                i += 1;
            }
        }
    }

    let (label, matrix) = if synthetic {
        let mut rng = DeterministicRng::new(2026);
        let rows = 64;
        let cols = 64;
        let mut data: Vec<f64> = (0..rows * cols).map(|_| rng.next_normal() * 0.25).collect();
        data[0] = 3.5;
        data[17] = -3.2;
        (
            "synthetic_64x64_with_outliers".to_owned(),
            DenseMatrix::from_flat(rows, cols, data).unwrap(),
        )
    } else if let Some(path) = path {
        let file = match File::open(&path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("could not open {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        };
        let budget = PayloadBudget::default();
        let mut st = match SafetensorsFile::open(file, &budget) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("could not parse {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        };
        let target = if let Some(name) = tensor_name {
            name
        } else if let Some(t) = st
            .metadata()
            .tensors
            .iter()
            .find(|t| t.shape.len() == 2 && t.shape[0] > 0 && t.shape[1] > 0)
        {
            t.name.clone()
        } else {
            eprintln!("no non-empty 2D tensor found in {}", path.display());
            return ExitCode::FAILURE;
        };
        match st.read_tensor_matrix(&target, &budget) {
            Ok(m) => (target, m),
            Err(e) => {
                eprintln!("could not load tensor {target:?}: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        eprintln!(
            "usage: qml baseline [--json] [--svd-rank K] [--tensor NAME] [--synthetic | PATH]"
        );
        return ExitCode::from(2);
    };

    let results = match benchmark_conventional_baselines(&matrix, svd_rank, 42) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("baseline benchmark failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&results).unwrap());
    } else {
        println!(
            "Conventional Quantization Baselines ({label}, shape {}x{}, {} params)",
            matrix.rows(),
            matrix.cols(),
            matrix.rows() * matrix.cols()
        );
        println!(
            "{:<22} {:>9} {:>8} {:>10} {:>10} {:>8}",
            "Method", "Bytes", "Eff BPP", "Rel Frob", "MV Err", "SNR dB"
        );
        for r in &results {
            println!(
                "{:<22} {:>9} {:>8.3} {:>10.5} {:>10.5} {:>8.2}",
                r.method,
                r.total_bytes,
                r.effective_bpp,
                r.relative_frobenius_error,
                r.mean_matvec_rel_error,
                r.snr_db
            );
        }
    }
    ExitCode::SUCCESS
}

fn run_rmq_ablate(args: Vec<String>) -> ExitCode {
    let mut json = false;
    let mut rank = 6_usize;
    let mut num_layers = 8_usize;
    let mut dim = 64_usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json = true;
                i += 1;
            }
            "--rank" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    return ExitCode::from(2);
                };
                rank = v;
                i += 2;
            }
            "--layers" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    return ExitCode::from(2);
                };
                num_layers = v;
                i += 2;
            }
            "--dim" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    return ExitCode::from(2);
                };
                dim = v;
                i += 2;
            }
            other => {
                eprintln!("unknown rmq-ablate option: {other}");
                return ExitCode::from(2);
            }
        }
    }

    let mut rng = DeterministicRng::new(2026);
    let r = rank.max(1).min(dim);
    let u = DenseMatrix::from_flat(
        dim,
        r,
        (0..dim * r)
            .map(|_| rng.next_normal() / (dim as f64).sqrt())
            .collect(),
    )
    .unwrap();
    let vt = DenseMatrix::from_flat(
        r,
        dim,
        (0..r * dim)
            .map(|_| rng.next_normal() / (dim as f64).sqrt())
            .collect(),
    )
    .unwrap();

    let mut correlated = Vec::with_capacity(num_layers);
    for l in 0..num_layers {
        let core = DenseMatrix::from_flat(
            r,
            r,
            (0..r * r)
                .map(|_| rng.next_normal() * (1.0 + 0.1 * l as f64))
                .collect(),
        )
        .unwrap();
        let mut data = u
            .matmul(&core)
            .unwrap()
            .matmul(&vt)
            .unwrap()
            .as_slice()
            .to_vec();
        for v in &mut data {
            *v += rng.next_normal() * 0.008;
        }
        data[0] += 3.0;
        correlated.push(DenseMatrix::from_flat(dim, dim, data).unwrap());
    }

    let uncorrelated: Vec<DenseMatrix> = (0..num_layers)
        .map(|_| {
            DenseMatrix::from_flat(
                dim,
                dim,
                (0..dim * dim).map(|_| rng.next_normal() * 0.2).collect(),
            )
            .unwrap()
        })
        .collect();

    let corr_refs: Vec<&DenseMatrix> = correlated.iter().collect();
    let uncorr_refs: Vec<&DenseMatrix> = uncorrelated.iter().collect();
    let rep_corr = compare_rmq_vs_baselines("correlated_shared_subspace", &corr_refs, r, 42)
        .expect("correlated ablation");
    let rep_ctrl = compare_rmq_vs_baselines("uncorrelated_gaussian_control", &uncorr_refs, r, 42)
        .expect("control ablation");

    if json {
        let out = serde_json::json!({
            "correlated": rep_corr,
            "uncorrelated_control": rep_ctrl,
        });
        println!("{}", serde_json::to_string_pretty(&out).unwrap());
    } else {
        for rep in [&rep_corr, &rep_ctrl] {
            println!(
                "\nRMQ Ablation: {} ({} layers x {}x{}, {} params)",
                rep.cluster_label, rep.num_layers, rep.shape[0], rep.shape[1], rep.total_parameters
            );
            println!(
                "{:<28} {:>9} {:>8} {:>10} {:>10} {:>9}",
                "Method", "Bytes", "Eff BPP", "Rel Frob", "MV Err", "Enc (us)"
            );
            for row in &rep.rows {
                println!(
                    "{:<28} {:>9} {:>8.3} {:>10.5} {:>10.5} {:>9}",
                    row.method,
                    row.total_bytes_all_layers,
                    row.effective_bpp,
                    row.mean_rel_frobenius_error,
                    row.mean_matvec_rel_error,
                    row.total_encode_micros
                );
            }
        }
    }
    ExitCode::SUCCESS
}

fn run_morph(args: Vec<String>) -> ExitCode {
    let mut source: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut method = "int4".to_owned();
    let mut rank = 8_usize;
    let mut target_bpp = 5.5_f64;
    let mut sparse_pct = 1.0_f64;
    let mut protect_layers: Vec<usize> = Vec::new();
    let mut calibration_path: Option<PathBuf> = None;
    let mut seed = 42_u64;
    let mut json = false;
    let mut construction = qml_format::DiskBuildOptions::default();
    let mut scratch_explicit = false;
    let mut overwrite = false;
    let mut max_threads = ForgeResourcePolicy::safe_default_threads();
    let mut min_free_ram_bytes: Option<u64> = None;
    let mut checkpoint_dir: Option<PathBuf> = None;
    let mut model_scope = ForgeModelScope::Complete;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--scratch-dir" => {
                let Some(path) = args.get(i + 1) else {
                    return ExitCode::from(2);
                };
                construction.scratch_directory = PathBuf::from(path);
                scratch_explicit = true;
                i += 2;
            }
            "--overwrite" => {
                overwrite = true;
                i += 1;
            }
            "--max-artifact-bytes"
            | "--max-builder-memory-bytes"
            | "--max-temp-bytes"
            | "--max-tensor-bytes"
            | "--max-manifest-bytes" => {
                let Some(value) = args
                    .get(i + 1)
                    .and_then(|s| s.parse::<u64>().ok())
                    .filter(|&v| v > 0)
                else {
                    eprintln!("{} requires a positive byte count", args[i]);
                    return ExitCode::from(2);
                };
                match args[i].as_str() {
                    "--max-artifact-bytes" => construction.limits.max_artifact_bytes = value,
                    "--max-builder-memory-bytes" => construction.limits.max_resident_bytes = value,
                    "--max-temp-bytes" => construction.limits.max_temporary_bytes = value,
                    "--max-tensor-bytes" => construction.limits.max_tensor_bytes = value,
                    _ => {
                        let Ok(value) = usize::try_from(value) else {
                            return ExitCode::from(2);
                        };
                        construction.limits.max_manifest_bytes = value;
                    }
                }
                i += 2;
            }

            "--method" => {
                let Some(m) = args.get(i + 1) else {
                    return ExitCode::from(2);
                };
                method = m.clone();
                i += 2;
            }
            "--output" => {
                let Some(o) = args.get(i + 1) else {
                    return ExitCode::from(2);
                };
                output = Some(PathBuf::from(o));
                i += 2;
            }
            "--rank" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    return ExitCode::from(2);
                };
                rank = v;
                i += 2;
            }
            "--target-bpp" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    return ExitCode::from(2);
                };
                target_bpp = v;
                i += 2;
            }
            "--sparse-pct" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    return ExitCode::from(2);
                };
                sparse_pct = v;
                i += 2;
            }
            "--protect-layers" => {
                let Some(v) = args.get(i + 1) else {
                    return ExitCode::from(2);
                };
                for part in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    if let Ok(l) = part.parse::<usize>() {
                        protect_layers.push(l);
                    }
                }
                i += 2;
            }
            "--calibration" => {
                let Some(p) = args.get(i + 1) else {
                    return ExitCode::from(2);
                };
                calibration_path = Some(PathBuf::from(p));
                i += 2;
            }
            "--seed" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    return ExitCode::from(2);
                };
                seed = v;
                i += 2;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            "--max-threads" => {
                let Some(v) = args
                    .get(i + 1)
                    .and_then(|s| s.parse::<usize>().ok())
                    .filter(|&n| n > 0)
                else {
                    eprintln!("--max-threads requires a positive integer");
                    return ExitCode::from(2);
                };
                max_threads = v;
                i += 2;
            }
            "--min-free-ram-gib" => {
                let Some(v) = args
                    .get(i + 1)
                    .and_then(|s| s.parse::<f64>().ok())
                    .filter(|&g| g >= 0.0)
                else {
                    eprintln!("--min-free-ram-gib requires a non-negative number");
                    return ExitCode::from(2);
                };
                min_free_ram_bytes = Some((v * 1024.0 * 1024.0 * 1024.0) as u64);
                i += 2;
            }
            "--checkpoint-dir" => {
                let Some(p) = args.get(i + 1) else {
                    return ExitCode::from(2);
                };
                checkpoint_dir = Some(PathBuf::from(p));
                i += 2;
            }
            "--scope" => {
                let Some(s) = args.get(i + 1) else {
                    eprintln!("--scope requires 'complete' or 'text-only'");
                    return ExitCode::from(2);
                };
                model_scope = match s.as_str() {
                    "complete" => ForgeModelScope::Complete,
                    "text-only" | "text_only" => ForgeModelScope::TextOnly,
                    other => {
                        eprintln!(
                            "unsupported --scope {other:?} (expected 'complete' or 'text-only')"
                        );
                        return ExitCode::from(2);
                    }
                };
                i += 2;
            }
            arg if arg.starts_with('-') => {
                eprintln!("unknown morph option: {arg}");
                return ExitCode::from(2);
            }
            arg => {
                source = Some(PathBuf::from(arg));
                i += 1;
            }
        }
    }

    let (Some(source), Some(output)) = (source, output) else {
        eprintln!(
            "usage: qml morph SOURCE.safetensors --method <fp16|bf16|int8|int4|int4-asym|svd|rmq|map> --output OUT.qmf [--scope complete|text-only] [--scratch-dir DIR] [--max-artifact-bytes N] [--max-builder-memory-bytes N] [--max-temp-bytes N] [--max-tensor-bytes N] [--max-manifest-bytes N] [--overwrite]"
        );
        return ExitCode::from(2);
    };

    let strategy = match method.as_str() {
        "fp16" => TransformStrategy::Fp16,
        "bf16" => TransformStrategy::Bf16,
        "int8" => TransformStrategy::Int8Sym { group_size: 64 },
        "int4" => TransformStrategy::Int4Sym { group_size: 32 },
        "int4-asym" => TransformStrategy::Int4Asym { group_size: 32 },
        "svd" => TransformStrategy::LowRankSvd {
            rank,
            precision: FactorPrecision::Int8Sym,
        },
        "rmq" => TransformStrategy::RmqSharedBasis {
            rank,
            sparse_fraction: (sparse_pct / 100.0).clamp(0.0, 0.25),
            basis_precision: FactorPrecision::Int8Sym,
            core_precision: FactorPrecision::Fp16,
        },
        "rmq-core" => TransformStrategy::RmqSharedCore {
            rank,
            sparse_fraction: (sparse_pct / 100.0).clamp(0.0, 0.25),
            factor_precision: FactorPrecision::Int8Sym,
        },
        "rmq-gated" => TransformStrategy::RmqAffinityGated {
            rank,
            affinity_threshold: 0.25,
            sparse_fraction: (sparse_pct / 100.0).clamp(0.0, 0.25),
            fallback_group_size: 32,
        },
        "map" => TransformStrategy::MapAdaptive {
            target_avg_bpp: target_bpp,
            propagation_weight: 0.35,
            include_svd_rank: None,
        },
        "int3" => TransformStrategy::Int3Hadamard {
            group_size: 128,
            hadamard_block: 64,
        },
        "int2" => TransformStrategy::Int2Hadamard {
            group_size: 128,
            hadamard_block: 64,
        },
        "ternary" => TransformStrategy::TernaryHadamard {
            group_size: 128,
            hadamard_block: 64,
        },
        "vq" => TransformStrategy::VectorQuant {
            subvec_dim: 8,
            codebook_size: 256,
            num_stages: 1,
            group_size: 64,
            hadamard_block: 64,
        },
        "int2-echo" => TransformStrategy::Int2Echo {
            group_size: 128,
            hadamard_block: 64,
            echo_rank: rank.max(4),
            sparse_fraction: (sparse_pct / 100.0).clamp(0.0, 0.05),
        },
        "q4-protect" => TransformStrategy::BehaviorProtected {
            base_group_size: 32,
            protected_layers: protect_layers.clone(),
        },
        other if ResonanceProfile::from_code(other).is_some() => {
            let profile = ResonanceProfile::from_code(other).unwrap();
            let mut bw = BehaviorImportanceMap::default_priors();
            for &l in &protect_layers {
                bw.layer_multipliers.insert(l, 8.0);
            }
            TransformStrategy::ResonanceMapB {
                profile,
                include_vq: matches!(
                    profile,
                    ResonanceProfile::Qmr175
                        | ResonanceProfile::Qmr150
                        | ResonanceProfile::Qmr165
                        | ResonanceProfile::Qmr150V2
                ),
                include_echo: !profile.is_v2(),
                behavior_weights: bw,
            }
        }
        other => {
            eprintln!("unknown morph method {other:?}");
            return ExitCode::from(2);
        }
    };

    let model_id = source
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown");
    let budget = PayloadBudget {
        max_tensor_bytes: construction.limits.max_tensor_bytes,
        ..Default::default()
    };
    let loaded_cal = match calibration_path {
        Some(ref cal_p) => {
            let res = if cal_p.is_dir() {
                qml_quant::ModelCalibrationProfile::load_sharded_dir(cal_p)
            } else {
                qml_quant::ModelCalibrationProfile::load_self_verified(cal_p)
            };
            match res {
                Ok(cal) => {
                    if !json {
                        eprintln!(
                            "Loaded verified calibration profile from {} ({} layers, {} tokens)",
                            cal_p.display(),
                            cal.layers.len(),
                            cal.calibration_tokens
                        );
                    }
                    Some(cal)
                }
                Err(e) => {
                    eprintln!("failed loading calibration from {}: {e}", cal_p.display());
                    return ExitCode::FAILURE;
                }
            }
        }
        None => None,
    };
    let last_pct_bucket = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
    let last_pct_cb = std::sync::Arc::clone(&last_pct_bucket);
    let json_mode = json;
    let resources = ForgeResourcePolicy {
        max_threads,
        min_free_ram_bytes: min_free_ram_bytes
            .unwrap_or_else(|| ForgeResourcePolicy::default().min_free_ram_bytes),
        checkpoint_dir,
    };
    let control = ForgeControl {
        resources,
        model_scope,
        on_telemetry: Some(std::sync::Arc::new(move |t| {
            let bucket = (t.percent / 5.0) as usize;
            let prev = last_pct_cb.swap(bucket, std::sync::atomic::Ordering::Relaxed);
            if !json_mode && (prev != bucket || t.pressure_warning || t.paused) {
                let free_gib = t.host_free_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                let total_gib = t.host_total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
                eprintln!(
                    "  [{:.1}% | {}/{} | threads={} | RAM {:.2}/{:.2} GiB free | {}] {} ({})",
                    t.percent,
                    t.completed_tensors,
                    t.total_tensors,
                    t.max_threads,
                    free_gib,
                    total_gib,
                    t.checkpoint_status,
                    t.stage,
                    t.tensor_name,
                );
            }
        })),
        ..ForgeControl::default()
    };
    if !scratch_explicit {
        // Stage multi-GiB scratch payloads on the output volume, not the system temp volume.
        construction.scratch_directory =
            qml_format::DiskBuildOptions::for_output(&output).scratch_directory;
    }
    let report = match forge_path_to_file_atomic_with_options(
        &source,
        &output,
        model_id,
        "see-source-model-license",
        "unspecified",
        &strategy,
        &budget,
        seed,
        loaded_cal.as_ref(),
        &control,
        &construction,
        overwrite,
    ) {
        Ok(rep) => rep,
        Err(e) => {
            eprintln!("Q-Forge transformation failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&report).unwrap());
    } else {
        println!("Q-Forge Transformation Complete");
        println!(
            "  Strategy: {} ({})",
            report.descriptor.name, report.descriptor.maturity
        );
        println!("  Source bytes: {}", report.source_file_bytes);
        println!("  QMF v1 bytes: {}", report.qmf_serialized_bytes);
        println!(
            "  Complete QMF effective BPP: {:.3}",
            report.effective_qmf_bpp
        );
        println!(
            "  Compression vs source: {:.2}x",
            report.compression_ratio_vs_source
        );
        println!("  Shared latent structures: {}", report.shared_latent_count);
        println!(
            "  Mean relative Frobenius error: {:.5}",
            report.mean_rel_frobenius_error
        );
        println!(
            "  Mean direct matvec relative error: {:.5}",
            report.mean_matvec_rel_error
        );
        println!("  Output: {}", output.display());
    }
    ExitCode::SUCCESS
}

fn run_compare(args: Vec<String>) -> ExitCode {
    let (json, source_path, qmf_path) = match args.as_slice() {
        [s, q] => (false, PathBuf::from(s), PathBuf::from(q)),
        [flag, s, q] if flag == "--json" => (true, PathBuf::from(s), PathBuf::from(q)),
        _ => {
            eprintln!("usage: qml compare [--json] SOURCE.safetensors TARGET.qmf");
            return ExitCode::from(2);
        }
    };
    let source_file = match File::open(&source_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("could not open {}: {e}", source_path.display());
            return ExitCode::FAILURE;
        }
    };
    let qmf_bytes = match fs::read(&qmf_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("could not read {}: {e}", qmf_path.display());
            return ExitCode::FAILURE;
        }
    };
    match compare_safetensors_and_qmf(source_file, &qmf_bytes, &PayloadBudget::default(), 42) {
        Ok(rep) if json => {
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
            ExitCode::SUCCESS
        }
        Ok(rep) => {
            println!("QMF v1 vs Source Safetensors Verification");
            println!("  Model: {} ({})", rep.qmf_model_id, rep.transformation);
            println!("  Tensors verified: {}", rep.tensors_compared);
            println!(
                "  Size: {} -> {} bytes (complete QMF {:.3} bpp)",
                rep.source_file_bytes, rep.qmf_file_bytes, rep.effective_qmf_bpp
            );
            println!(
                "  Relative Frobenius error: mean {:.5}, max {:.5}",
                rep.mean_rel_frobenius_error, rep.max_rel_frobenius_error
            );
            println!(
                "  Direct matvec relative error: mean {:.5}, max {:.5}",
                rep.mean_matvec_rel_error, rep.max_matvec_rel_error
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("comparison failed: {e}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Serialize)]
struct InferDemoRow {
    variant: String,
    qmf_bytes: usize,
    effective_bpp: f64,
    generated_tokens: Vec<usize>,
    tokens_per_second: f64,
    mean_kl_divergence: f64,
    mean_logit_rmse: f64,
    top1_token_agreement: f64,
    perplexity: f64,
}

fn run_infer_demo(args: Vec<String>) -> ExitCode {
    let json = match args.as_slice() {
        [] => false,
        [flag] if flag == "--json" => true,
        _ => {
            eprintln!("usage: qml infer-demo [--json]");
            return ExitCode::from(2);
        }
    };

    let cfg = TransformerConfig {
        vocab_size: 48,
        hidden_size: 32,
        intermediate_size: 64,
        num_layers: 4,
        num_heads: 4,
        num_kv_heads: 2,
        head_dim: None,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        rope_scaling: None,
        max_seq_len: 32,
        tie_word_embeddings: false,
        eos_token_ids: vec![],
        hybrid: None,
    };
    let model_bytes = generate_synthetic_llama_safetensors(&cfg, 4, 2026).unwrap();
    let budget = PayloadBudget::default();
    let prompt = [1, 7, 13, 21];
    let eval_seq = [1, 7, 13, 21, 5, 19, 32, 9, 41, 14];

    let (ref_archive, ref_rep) = forge_safetensors_to_qmf(
        Cursor::new(&model_bytes),
        "synthetic-llama-4L",
        "generated-test",
        "llama",
        &TransformStrategy::Fp16,
        &budget,
        42,
    )
    .unwrap();
    let ref_model = QCoreModel::from_qmf(&ref_archive, cfg.clone()).unwrap();

    let variants: Vec<(&str, TransformStrategy)> = vec![
        ("FP16 (Reference)", TransformStrategy::Fp16),
        (
            "INT8_SYM (g64)",
            TransformStrategy::Int8Sym { group_size: 64 },
        ),
        (
            "INT4_SYM (Q4_0 g32)",
            TransformStrategy::Int4Sym { group_size: 32 },
        ),
        (
            "RMQ Shared-Basis + 1% Sparse",
            TransformStrategy::RmqSharedBasis {
                rank: 4,
                sparse_fraction: 0.01,
                basis_precision: FactorPrecision::Int8Sym,
                core_precision: FactorPrecision::Fp16,
            },
        ),
        (
            "MAP Adaptive (5.5 bpp)",
            TransformStrategy::MapAdaptive {
                target_avg_bpp: 5.5,
                propagation_weight: 0.35,
                include_svd_rank: Some(4),
            },
        ),
    ];

    let mut rows = Vec::new();
    for (label, strat) in variants {
        let (arch, rep) = forge_safetensors_to_qmf(
            Cursor::new(&model_bytes),
            "synthetic-llama-4L",
            "generated-test",
            "llama",
            &strat,
            &budget,
            42,
        )
        .unwrap();
        let model = QCoreModel::from_qmf(&arch, cfg.clone()).unwrap();
        let gen_out = model.generate(&prompt, 8, 0.0, 99).unwrap();
        let fid = evaluate_inference_fidelity(&ref_model, &model, &eval_seq).unwrap();
        rows.push(InferDemoRow {
            variant: label.to_owned(),
            qmf_bytes: rep.qmf_serialized_bytes,
            effective_bpp: rep.effective_qmf_bpp,
            generated_tokens: gen_out.generated_tokens,
            tokens_per_second: gen_out.tokens_per_second,
            mean_kl_divergence: fid.mean_kl_divergence,
            mean_logit_rmse: fid.mean_logit_rmse,
            top1_token_agreement: fid.top1_token_agreement,
            perplexity: fid.transformed_perplexity,
        });
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&rows).unwrap());
    } else {
        println!(
            "Q-Core Native Direct-Compressed Inference Benchmark (Synthetic 4L Llama, {} params, source {} B)",
            ref_rep.total_parameters, ref_rep.source_file_bytes
        );
        println!(
            "{:<30} {:>8} {:>7} {:>9} {:>9} {:>7} {:>8}",
            "Variant", "QMF B", "BPP", "Mean KL", "RMSE", "Top1%", "Tok/s"
        );
        for r in &rows {
            println!(
                "{:<30} {:>8} {:>7.2} {:>9.5} {:>9.5} {:>6.1}% {:>8.0}",
                r.variant,
                r.qmf_bytes,
                r.effective_bpp,
                r.mean_kl_divergence,
                r.mean_logit_rmse,
                r.top1_token_agreement * 100.0,
                r.tokens_per_second
            );
        }
        println!(
            "  Scope: synthetic mini-Llama CPU reference; direct compressed matvec (zero dense rebuild)"
        );
    }
    ExitCode::SUCCESS
}

fn run_genesis_cmd(args: Vec<String>) -> ExitCode {
    let mut json = false;
    let mut synthetic = false;
    let mut path: Option<PathBuf> = None;
    let mut archive_out: Option<PathBuf> = None;
    let mut export_qmf: Option<PathBuf> = None;
    let mut profile = qml_genesis::GenesisProfile::Balanced;
    let mut max_matrices: usize = 21;
    let mut cfg = GenesisConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json = true;
                i += 1;
            }
            "--synthetic" => {
                synthetic = true;
                i += 1;
            }
            "--population" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    return ExitCode::from(2);
                };
                cfg.population_size = v;
                i += 2;
            }
            "--generations" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    return ExitCode::from(2);
                };
                cfg.generations = v;
                i += 2;
            }
            "--max-matrices" => {
                let Some(v) = args.get(i + 1).and_then(|s| s.parse().ok()) else {
                    return ExitCode::from(2);
                };
                max_matrices = v;
                i += 2;
            }
            "--profile" => {
                profile = match args.get(i + 1).map(String::as_str) {
                    Some("balanced") => qml_genesis::GenesisProfile::Balanced,
                    Some("smallest") => qml_genesis::GenesisProfile::Smallest,
                    Some("quality") => qml_genesis::GenesisProfile::BestQuality,
                    Some("fastest") => qml_genesis::GenesisProfile::Fastest,
                    other => {
                        eprintln!("unknown genesis profile: {other:?}");
                        return ExitCode::from(2);
                    }
                };
                i += 2;
            }
            "--export-qmf" => {
                let Some(p) = args.get(i + 1) else {
                    return ExitCode::from(2);
                };
                export_qmf = Some(PathBuf::from(p));
                i += 2;
            }
            "--archive" => {
                let Some(p) = args.get(i + 1) else {
                    return ExitCode::from(2);
                };
                archive_out = Some(PathBuf::from(p));
                i += 2;
            }
            arg if arg.starts_with('-') => {
                eprintln!("unknown genesis option: {arg}");
                return ExitCode::from(2);
            }
            arg => {
                path = Some(PathBuf::from(arg));
                i += 1;
            }
        }
    }

    let owned_layers: Vec<(String, DenseMatrix)> = if synthetic {
        let mut rng = DeterministicRng::new(777);
        let u = DenseMatrix::from_flat(
            32,
            4,
            (0..128)
                .map(|_| rng.next_normal() / 32.0_f64.sqrt())
                .collect(),
        )
        .unwrap();
        let vt = DenseMatrix::from_flat(
            4,
            32,
            (0..128)
                .map(|_| rng.next_normal() / 32.0_f64.sqrt())
                .collect(),
        )
        .unwrap();
        (0..4)
            .map(|l| {
                let core =
                    DenseMatrix::from_flat(4, 4, (0..16).map(|_| rng.next_normal()).collect())
                        .unwrap();
                let mut data = u
                    .matmul(&core)
                    .unwrap()
                    .matmul(&vt)
                    .unwrap()
                    .as_slice()
                    .to_vec();
                for v in &mut data {
                    *v += rng.next_normal() * 0.02;
                }
                if l == 0 {
                    data[0] += 5.0;
                }
                (
                    format!("layer.{l}.q_proj"),
                    DenseMatrix::from_flat(32, 32, data).unwrap(),
                )
            })
            .collect()
    } else if let Some(ref path) = path {
        let file = match File::open(path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("could not open {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        };
        let budget = PayloadBudget::default();
        let mut st = match SafetensorsFile::open(file, &budget) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("could not parse {}: {e}", path.display());
                return ExitCode::FAILURE;
            }
        };
        let names = qml_genesis::select_stratified_tensor_names(st.metadata(), max_matrices);
        let mut loaded = Vec::new();
        for name in names {
            match st.read_tensor_matrix(&name, &budget) {
                Ok(m) => loaded.push((name, m)),
                Err(e) => {
                    eprintln!("failed loading {name:?}: {e}");
                    return ExitCode::FAILURE;
                }
            }
        }
        loaded
    } else {
        eprintln!(
            "usage: qml genesis [--json] [--population P] [--generations G] [--max-matrices M] [--profile balanced|smallest|quality|fastest] [--export-qmf OUT.qmf] [--archive OUT.json] [--synthetic | PATH]"
        );
        return ExitCode::from(2);
    };

    let refs: Vec<(&str, &DenseMatrix)> =
        owned_layers.iter().map(|(n, m)| (n.as_str(), m)).collect();

    let archive = match run_genesis(&refs, &cfg) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Q-Genesis failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let (Some(qmf_out), Some(src_path)) = (export_qmf, path.as_ref())
        && let Some(winner) = archive.select_best(profile)
    {
        let src_file = match File::open(src_path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("could not reopen {} for export: {e}", src_path.display());
                return ExitCode::FAILURE;
            }
        };
        let model_id = src_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("genesis-model");
        match qml_genesis::export_genome_to_qmf_v1(
            src_file,
            model_id,
            "see-source-model-license",
            "safetensors",
            &archive.layer_names,
            &winner.genes,
            &PayloadBudget::default(),
            cfg.seed,
        ) {
            Ok(qmf) => {
                if let Err(e) =
                    qmf.write_to_file_atomic(&qmf_out, Some(src_path), &QmfBudget::default())
                {
                    eprintln!("failed publishing Q-Genesis QMF artifact: {e}");
                    return ExitCode::FAILURE;
                }
                if !json {
                    println!(
                        "Exported {} winner (ID {}, {:.3} bpp) -> {}",
                        profile.label(),
                        winner.id,
                        winner.fitness.effective_bpp,
                        qmf_out.display()
                    );
                }
            }
            Err(e) => {
                eprintln!("failed exporting genome to QMF v1: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    if let Some(out_path) = archive_out {
        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            let _ = fs::create_dir_all(parent);
        }
        if let Err(e) = fs::write(&out_path, serde_json::to_string_pretty(&archive).unwrap()) {
            eprintln!("could not write archive {}: {e}", out_path.display());
            return ExitCode::FAILURE;
        }
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&archive).unwrap());
    } else {
        println!(
            "Q-Genesis Evolutionary Discovery ({} candidates evaluated across {} generations)",
            archive.total_candidates_evaluated, archive.config.generations
        );
        println!(
            "Discovered Pareto Frontier ({} non-dominated configurations):",
            archive.pareto_frontier.len()
        );
        println!(
            "{:<5} {:<4} {:>8} {:>10} {:>10}  Genome",
            "ID", "Gen", "Eff BPP", "MV Err", "FLOPs"
        );
        for c in &archive.pareto_frontier {
            let summary: Vec<String> = c.genes.iter().map(|g| format!("{g:?}")).collect();
            println!(
                "{:<5} {:<4} {:>8.3} {:>10.5} {:>10}  {}",
                c.id,
                c.generation,
                c.fitness.effective_bpp,
                c.fitness.mean_matvec_rel_error,
                c.fitness.estimated_matvec_flops,
                summary.join(", ")
            );
        }
    }
    ExitCode::SUCCESS
}

#[derive(Serialize)]
struct GenerateOutput {
    qmf_path: String,
    prompt: String,
    formatted_prompt: String,
    prompt_tokens: usize,
    generated_tokens: usize,
    generated_text: String,
    tokens_per_second: f64,
    elapsed_ms: f64,
    fidelity: Option<qml_runtime::InferenceComparison>,
    #[serde(flatten)]
    telemetry: GenerateTelemetry,
}

/// Additive observations copied from the actual generation result. Token arrays
/// include emitted EOS/control IDs, even when text decoding hides special tokens.
#[derive(Serialize)]
struct GenerateTelemetry {
    prompt_token_ids: Vec<usize>,
    generated_token_ids: Vec<usize>,
    prefill_ms: f64,
    time_to_first_token_ms: Option<f64>,
    decode_ms: f64,
    decode_tokens_per_second: f64,
    end_to_end_tokens_per_second: f64,
    finish_reason: qml_runtime::GenerationFinishReason,
}

impl From<&qml_runtime::GenerationResult> for GenerateTelemetry {
    fn from(generation: &qml_runtime::GenerationResult) -> Self {
        Self {
            prompt_token_ids: generation.prompt_tokens.clone(),
            generated_token_ids: generation.generated_tokens.clone(),
            prefill_ms: generation.prefill_micros as f64 / 1000.0,
            time_to_first_token_ms: generation
                .time_to_first_token_micros
                .map(|micros| micros as f64 / 1000.0),
            decode_ms: generation.decode_micros as f64 / 1000.0,
            decode_tokens_per_second: generation.decode_tokens_per_second,
            end_to_end_tokens_per_second: generation.tokens_per_second,
            finish_reason: generation.finish_reason,
        }
    }
}

#[test]
fn generate_telemetry_preserves_actual_ids_and_distinct_rates() {
    let generation = qml_runtime::GenerationResult {
        prompt_tokens: vec![151646, 12, 151648],
        generated_tokens: vec![31, 32, 151649, 42, 151643],
        elapsed_micros: 500_000,
        tokens_per_second: 10.0,
        prefill_micros: 250_000,
        time_to_first_token_micros: Some(250_500),
        decode_micros: 250_000,
        decode_tokens_per_second: 20.0,
        finish_reason: qml_runtime::GenerationFinishReason::EosToken,
    };
    let telemetry = GenerateTelemetry::from(&generation);
    let output = GenerateOutput {
        qmf_path: "model.qmf".into(),
        prompt: "prompt".into(),
        formatted_prompt: "formatted prompt".into(),
        prompt_tokens: generation.prompt_tokens.len(),
        generated_tokens: generation.generated_tokens.len(),
        generated_text: "decoded text hides EOS".into(),
        tokens_per_second: generation.tokens_per_second,
        elapsed_ms: generation.elapsed_micros as f64 / 1000.0,
        fidelity: None,
        telemetry,
    };
    let json = serde_json::to_value(output).unwrap();
    assert_eq!(json["prompt_tokens"], 3);
    assert_eq!(json["generated_tokens"], 5);
    assert_eq!(
        json["prompt_token_ids"],
        serde_json::json!([151646, 12, 151648])
    );
    assert_eq!(
        json["generated_token_ids"],
        serde_json::json!([31, 32, 151649, 42, 151643])
    );
    assert_eq!(json["prefill_ms"], 250.0);
    assert_eq!(json["time_to_first_token_ms"], 250.5);
    assert_eq!(json["decode_ms"], 250.0);
    assert_eq!(json["elapsed_ms"], 500.0);
    assert_eq!(json["tokens_per_second"], 10.0);
    assert_eq!(json["end_to_end_tokens_per_second"], 10.0);
    assert_eq!(json["decode_tokens_per_second"], 20.0);
    assert_eq!(json["finish_reason"], "eos_token");
}

#[test]
fn generate_telemetry_keeps_missing_first_token_time_and_empty_ids() {
    let generation = qml_runtime::GenerationResult {
        prompt_tokens: vec![10],
        generated_tokens: vec![],
        elapsed_micros: 0,
        tokens_per_second: 0.0,
        prefill_micros: 0,
        time_to_first_token_micros: None,
        decode_micros: 0,
        decode_tokens_per_second: 0.0,
        finish_reason: qml_runtime::GenerationFinishReason::ContextLimit,
    };
    let json = serde_json::to_value(GenerateTelemetry::from(&generation)).unwrap();
    assert_eq!(json["generated_token_ids"], serde_json::json!([]));
    assert!(json["time_to_first_token_ms"].is_null());
    assert_eq!(json["decode_ms"], 0.0);
    assert_eq!(json["finish_reason"], "context_limit");
}

fn run_generate(args: Vec<String>) -> ExitCode {
    use std::io::Write;
    let mut json = false;
    let mut qmf_path: Option<PathBuf> = None;
    let mut config_path: Option<PathBuf> = None;
    let mut tokenizer_path: Option<PathBuf> = None;
    let mut compare_qmf: Option<PathBuf> = None;
    let mut image_paths: Vec<PathBuf> = Vec::new();
    let mut prompt = String::from("The mathematical beauty of neural networks is");
    let mut max_tokens: usize = 32;
    let mut temperature: f64 = 0.0;
    let mut use_chat = false;
    let mut enable_thinking = false;
    let mut backend = qml_runtime::QCoreBackend::Auto;
    let mut kv_mode = qml_runtime::KvCacheMode::Int8;
    let mut text_only = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--chat" => use_chat = true,
            "--think" => enable_thinking = true,
            "--text-only" => text_only = true,
            "--kv-cache" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("int8") => kv_mode = qml_runtime::KvCacheMode::Int8,
                    Some("fp32") | Some("fp64") | Some("full") => {
                        kv_mode = qml_runtime::KvCacheMode::Fp64;
                    }
                    other => {
                        eprintln!("invalid --kv-cache value: {other:?} (expected fp32 or int8)");
                        return ExitCode::from(2);
                    }
                }
            }
            "--backend" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("cpu") => backend = qml_runtime::QCoreBackend::Cpu,
                    Some("gpu-hybrid") => backend = qml_runtime::QCoreBackend::GpuHybrid,
                    Some("gpu") | Some("gpu-full") | Some("auto") => {
                        backend = qml_runtime::QCoreBackend::GpuFull;
                    }
                    other => {
                        eprintln!(
                            "invalid --backend value: {other:?} (expected cpu, gpu-hybrid, or gpu)"
                        );
                        return ExitCode::from(2);
                    }
                }
            }
            "--config" => {
                i += 1;
                config_path = args.get(i).map(PathBuf::from);
            }
            "--tokenizer" => {
                i += 1;
                tokenizer_path = args.get(i).map(PathBuf::from);
            }
            "--prompt" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    prompt = p.clone();
                }
            }
            "--max-tokens" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    max_tokens = v;
                }
            }
            "--temperature" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    temperature = v;
                }
            }
            "--compare-qmf" => {
                i += 1;
                compare_qmf = args.get(i).map(PathBuf::from);
            }
            "--image" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    image_paths.push(PathBuf::from(p));
                }
            }
            s if !s.starts_with("--") && qmf_path.is_none() => qmf_path = Some(PathBuf::from(s)),
            other => {
                eprintln!("unknown option for generate: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let (Some(qmf_p), Some(cfg_p), Some(tok_p)) = (qmf_path, config_path, tokenizer_path) else {
        eprintln!(
            "usage: qml generate MODEL.qmf --config config.json --tokenizer tokenizer.json [--backend cpu|gpu] [--prompt TEXT] [--max-tokens N] [--temperature T] [--chat] [--think] [--text-only] [--compare-qmf REF.qmf] [--json]"
        );
        return ExitCode::from(2);
    };

    let cfg_bytes = match fs::read(&cfg_p) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("could not read {}: {e}", cfg_p.display());
            return ExitCode::FAILURE;
        }
    };
    let mut cfg = match TransformerConfig::from_hf_config_bytes(&cfg_bytes) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("invalid config.json: {e}");
            return ExitCode::FAILURE;
        }
    };
    let gen_cfg_p = cfg_p.with_file_name("generation_config.json");
    if gen_cfg_p.exists()
        && let Ok(gen_bytes) = fs::read(&gen_cfg_p)
        && let Ok(gen_eos) = TransformerConfig::parse_generation_config_eos_bytes(&gen_bytes)
    {
        for id in gen_eos {
            if !cfg.eos_token_ids.contains(&id) {
                cfg.eos_token_ids.push(id);
            }
        }
    }
    let mut tokenizer = match BpeTokenizer::from_file(&tok_p) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("could not load tokenizer {}: {e}", tok_p.display());
            return ExitCode::FAILURE;
        }
    };
    if !cfg.eos_token_ids.is_empty() {
        let mut merged_u32 = tokenizer.eos_token_ids().to_vec();
        for &id in &cfg.eos_token_ids {
            if let Ok(u) = u32::try_from(id)
                && !merged_u32.contains(&u)
            {
                merged_u32.push(u);
            }
        }
        tokenizer = tokenizer.with_eos_token_ids(merged_u32);
    }
    let qmf_file = match File::open(&qmf_p) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("could not open {}: {e}", qmf_p.display());
            return ExitCode::FAILURE;
        }
    };
    let mut qmf_reader = match QmfFileReader::open(qmf_file, &QmfBudget::default()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("could not open QMF v1 {}: {e}", qmf_p.display());
            return ExitCode::FAILURE;
        }
    };
    let model_id = qmf_reader.manifest().model_id.clone();
    let model = match QCoreModel::from_qmf_reader_with_options(
        &mut qmf_reader,
        cfg.clone(),
        backend,
        qml_runtime::QCoreLoadOptions {
            text_only,
            ..qml_runtime::QCoreLoadOptions::default()
        },
    ) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("could not initialize QCoreModel: {e}");
            return ExitCode::FAILURE;
        }
    };
    let stats = model.backend_stats();

    let formatted = if use_chat {
        tokenizer.format_chat_prompt_with_thinking(None, &prompt, enable_thinking)
    } else {
        prompt.clone()
    };
    let mut prompt_ids: Vec<usize> = tokenizer
        .encode(&formatted)
        .iter()
        .map(|&id| id as usize)
        .collect();
    if !image_paths.is_empty()
        && let Some(vt) = model.vision_tower()
    {
        let image_tok = vt.config.image_token_id;
        let existing_slots = prompt_ids.iter().filter(|&&id| id == image_tok).count();
        if existing_slots == 0 {
            let mut inserted = Vec::new();
            for p in &image_paths {
                let pre = match qml_runtime::preprocess_image_file(p, &vt.config) {
                    Ok(v) => v,
                    Err(e) => {
                        eprintln!("could not preprocess image {}: {e}", p.display());
                        return ExitCode::FAILURE;
                    }
                };
                let n_img = pre.num_projected_tokens(vt.config.downsample_factor);
                inserted.push(vt.config.vision_start_token_id);
                inserted.extend(std::iter::repeat_n(image_tok, n_img));
                inserted.push(vt.config.vision_end_token_id);
            }
            let user_marker: Vec<usize> = tokenizer
                .encode("<|im_start|>user\n")
                .into_iter()
                .map(|id| id as usize)
                .collect();
            if !user_marker.is_empty()
                && let Some(user_pos) = prompt_ids
                    .windows(user_marker.len())
                    .position(|w| w == user_marker.as_slice())
            {
                let insert_at = user_pos + user_marker.len();
                prompt_ids.splice(insert_at..insert_at, inserted);
            } else {
                let mut combined = Vec::with_capacity(inserted.len() + prompt_ids.len());
                combined.extend(inserted);
                combined.extend(prompt_ids);
                prompt_ids = combined;
            }
        }
    }
    let eos = tokenizer.eos_token_id().map(|id| id as usize);
    let mut stop_token_ids: Vec<usize> = tokenizer
        .eos_token_ids()
        .iter()
        .map(|&id| id as usize)
        .collect();
    for &id in &cfg.eos_token_ids {
        if !stop_token_ids.contains(&id) {
            stop_token_ids.push(id);
        }
    }

    if !json {
        println!("Q-Core Native Compressed Inference");
        println!(
            "  Model: {} ({} layers, hidden={}, vocab={})",
            model_id, cfg.num_layers, cfg.hidden_size, cfg.vocab_size
        );
        println!(
            "  Backend: {} (GPU ops={}, CPU ops={}, Compressed VRAM={:.2} MiB, KV={kv_mode:?})",
            stats.backend,
            stats.gpu_resident_operators,
            stats.cpu_fallback_operators,
            stats.vram_weight_bytes as f64 / (1024.0 * 1024.0)
        );
        if let Some(reason) = &stats.fallback_reason {
            println!("  Fallback diagnostic: {reason}");
        }
        println!(
            "  Prompt tokens: {} | Max new tokens: {} | Temp: {:.2}",
            prompt_ids.len(),
            max_tokens,
            temperature
        );
        print!("  Output: ");
        let _ = std::io::stdout().flush();
    }

    let mut stream_dec = tokenizer.streaming_decoder(true);
    let generation = if image_paths.is_empty() {
        let mut session = qml_runtime::SessionKvCache::new(cfg.num_layers, kv_mode);
        let sampling = qml_runtime::SamplingParams {
            temperature,
            seed: 42,
            stop_token_ids,
            ..qml_runtime::SamplingParams::default()
        };
        match model.generate_with_session(
            &prompt_ids,
            max_tokens,
            sampling,
            eos,
            &mut session,
            || false,
            |tok_id| {
                if !json {
                    let piece = stream_dec.push(tok_id as u32);
                    if !piece.is_empty() {
                        print!("{piece}");
                        let _ = std::io::stdout().flush();
                    }
                }
                true
            },
        ) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("\ngeneration failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        let refs: Vec<&std::path::Path> = image_paths.iter().map(|p| p.as_path()).collect();
        let sampling = qml_runtime::SamplingParams {
            temperature,
            seed: 42,
            stop_token_ids,
            ..qml_runtime::SamplingParams::default()
        };
        match model.generate_multimodal(
            (&prompt_ids, &refs),
            sampling,
            max_tokens,
            eos,
            kv_mode,
            |tok_id| {
                if !json {
                    let piece = stream_dec.push(tok_id as u32);
                    if !piece.is_empty() {
                        print!("{piece}");
                        let _ = std::io::stdout().flush();
                    }
                }
                true
            },
        ) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("\nmultimodal generation failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    };
    if !json {
        let tail = stream_dec.flush();
        if !tail.is_empty() {
            print!("{tail}");
        }
        println!();
    }

    let gen_u32: Vec<u32> = generation
        .generated_tokens
        .iter()
        .map(|&t| t as u32)
        .collect();
    let generated_text = tokenizer.decode(&gen_u32, true);

    let fidelity = if let Some(ref_path) = compare_qmf {
        let ref_file = match File::open(&ref_path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("could not open reference QMF {}: {e}", ref_path.display());
                return ExitCode::FAILURE;
            }
        };
        let mut ref_reader = match QmfFileReader::open(ref_file, &QmfBudget::default()) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("could not open reference QMF: {e}");
                return ExitCode::FAILURE;
            }
        };
        let ref_model = match QCoreModel::from_qmf_reader(&mut ref_reader, cfg) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("could not init reference QCoreModel: {e}");
                return ExitCode::FAILURE;
            }
        };
        let mut eval_seq = prompt_ids.clone();
        eval_seq.extend(generation.generated_tokens.iter().copied().take(16));
        match evaluate_inference_fidelity(&ref_model, &model, &eval_seq) {
            Ok(f) => Some(f),
            Err(e) => {
                eprintln!("fidelity evaluation failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    } else {
        None
    };

    let output = GenerateOutput {
        qmf_path: qmf_p.display().to_string(),
        prompt,
        formatted_prompt: formatted,
        prompt_tokens: prompt_ids.len(),
        generated_tokens: generation.generated_tokens.len(),
        generated_text,
        tokens_per_second: generation.tokens_per_second,
        elapsed_ms: generation.elapsed_micros as f64 / 1000.0,
        fidelity,
        telemetry: GenerateTelemetry::from(&generation),
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&output).unwrap());
    } else {
        println!(
            "  Speed: {:.2} tok/s E2E | {:.2} tok/s decode | prefill {:.1} ms ({} generated in {:.1} ms)",
            output.tokens_per_second,
            generation.decode_tokens_per_second,
            generation.prefill_micros as f64 / 1000.0,
            output.generated_tokens,
            output.elapsed_ms
        );
        if let Some(f) = &output.fidelity {
            println!(
                "  Fidelity vs reference: Mean KL={:.5} | Logit RMSE={:.5} | Top-1={:.1}% | PPL ref={:.3} vs tr={:.3}",
                f.mean_kl_divergence,
                f.mean_logit_rmse,
                f.top1_token_agreement * 100.0,
                f.reference_perplexity,
                f.transformed_perplexity
            );
        }
    }
    ExitCode::SUCCESS
}

fn run_behavior_cmd(args: Vec<String>) -> ExitCode {
    let mut json = false;
    let mut ref_qmf: Option<PathBuf> = None;
    let mut cand_qmf: Option<PathBuf> = None;
    let mut cfg_path: Option<PathBuf> = None;
    let mut tok_path: Option<PathBuf> = None;
    let mut prompt = String::from("Explain singular value decomposition in two sentences.");
    let mut intervention: Option<qml_runtime::LayerIntervention> = None;
    let mut backend = qml_runtime::QCoreBackend::Cpu;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--config" => {
                i += 1;
                cfg_path = args.get(i).map(PathBuf::from);
            }
            "--tokenizer" => {
                i += 1;
                tok_path = args.get(i).map(PathBuf::from);
            }
            "--prompt" => {
                i += 1;
                if let Some(p) = args.get(i) {
                    prompt = p.clone();
                }
            }
            "--backend" => {
                i += 1;
                if let Some("gpu") = args.get(i).map(String::as_str) {
                    backend = qml_runtime::QCoreBackend::GpuHybrid;
                }
            }
            "--ablate-mlp" => {
                i += 1;
                if let Some(l) = args.get(i).and_then(|s| s.parse().ok()) {
                    intervention = Some(qml_runtime::LayerIntervention::AblateMlp { layer: l });
                }
            }
            "--ablate-attn" => {
                i += 1;
                if let Some(l) = args.get(i).and_then(|s| s.parse().ok()) {
                    intervention =
                        Some(qml_runtime::LayerIntervention::AblateAttention { layer: l });
                }
            }
            s if !s.starts_with("--") && ref_qmf.is_none() => ref_qmf = Some(PathBuf::from(s)),
            s if !s.starts_with("--") && cand_qmf.is_none() => cand_qmf = Some(PathBuf::from(s)),
            other => {
                eprintln!("unknown option for behavior: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let (Some(ref_p), Some(cfg_p), Some(tok_p)) = (ref_qmf, cfg_path, tok_path) else {
        eprintln!(
            "usage: qml behavior REF.qmf [CAND.qmf] --config config.json --tokenizer tokenizer.json [--prompt TEXT] [--ablate-mlp L | --ablate-attn L] [--backend cpu|gpu] [--json]"
        );
        return ExitCode::from(2);
    };

    let cfg_bytes = match fs::read(&cfg_p) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("could not read {}: {e}", cfg_p.display());
            return ExitCode::FAILURE;
        }
    };
    let cfg = match TransformerConfig::from_hf_config_bytes(&cfg_bytes) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("invalid config.json: {e}");
            return ExitCode::FAILURE;
        }
    };
    let tokenizer = match BpeTokenizer::from_file(&tok_p) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("could not load tokenizer {}: {e}", tok_p.display());
            return ExitCode::FAILURE;
        }
    };
    let prompt_ids: Vec<usize> = tokenizer
        .encode(&prompt)
        .into_iter()
        .map(|id| id as usize)
        .collect();

    let load_model = |p: &PathBuf| -> Result<QCoreModel, String> {
        let f = File::open(p).map_err(|e| e.to_string())?;
        let mut r = QmfFileReader::open(f, &QmfBudget::default()).map_err(|e| e.to_string())?;
        QCoreModel::from_qmf_reader_with_backend(&mut r, cfg.clone(), backend)
            .map_err(|e| e.to_string())
    };
    let ref_model = match load_model(&ref_p) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("could not load reference model: {e}");
            return ExitCode::FAILURE;
        }
    };

    if let Some(intv) = intervention {
        match qml_behavior::run_intervention_study(&ref_model, &prompt_ids, intv) {
            Ok(rep) => {
                if json {
                    println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                } else {
                    println!("Q-Behavior Reversible Causal Intervention Study");
                    println!("  Intervention: {:?}", rep.intervention);
                    println!(
                        "  Tokens: {} | Mean Logit KL: {:.5} | Top-1 Flip Rate: {:.1}%",
                        rep.sequence_len,
                        rep.mean_logit_kl_divergence,
                        rep.top1_flip_rate * 100.0
                    );
                }
                return ExitCode::SUCCESS;
            }
            Err(e) => {
                eprintln!("Q-Behavior intervention failed: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let Some(cand_p) = cand_qmf else {
        eprintln!("provide CAND.qmf for comparison or --ablate-mlp/--ablate-attn for intervention");
        return ExitCode::from(2);
    };
    let cand_model = match load_model(&cand_p) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("could not load candidate model: {e}");
            return ExitCode::FAILURE;
        }
    };
    match qml_behavior::compare_model_behavior(&ref_model, &cand_model, &prompt_ids) {
        Ok(rep) => {
            if json {
                println!("{}", serde_json::to_string_pretty(&rep).unwrap());
            } else {
                println!("Q-Behavior Layer-by-Layer Activation & RSA Report");
                println!(
                    "  Tokens: {} | Layers: {} | Peak Drift Layer: {} (Rel L2={:.4}) | Final Cos={:.4} | Mean KL={:.5} | Top-1={:.1}%",
                    rep.sequence_len,
                    rep.num_layers,
                    rep.peak_divergence_layer,
                    rep.peak_rel_l2_divergence,
                    rep.final_layer_cosine,
                    rep.mean_logit_kl_divergence,
                    rep.top1_token_agreement * 100.0
                );
                for l in &rep.layers {
                    println!(
                        "  L{:02}: cos={:.4} (min {:.4}) | relL2={:.4} | RSA={:.4}",
                        l.layer_index,
                        l.mean_cosine_similarity,
                        l.min_cosine_similarity,
                        l.mean_rel_l2_divergence,
                        l.rsa_correlation
                    );
                }
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Q-Behavior comparison failed: {e}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Serialize)]
struct ResonanceLadderRow {
    label: String,
    target_bpp: Option<f64>,
    complete_qmf_bytes: usize,
    complete_qmf_bpp: f64,
    vram_weight_mib: f64,
    gpu_resident_ops: usize,
    cpu_fallback_ops: usize,
    eval_tok_per_sec: f64,
    /// End-to-end emitted-token rate including prefill; JSON null if unavailable.
    generation_tok_per_sec: Option<f64>,
    ref_perplexity: f64,
    cand_perplexity: f64,
    perplexity_ratio: f64,
    mean_logit_kl: f64,
    top1_agreement: f64,
    final_layer_cosine: f64,
    composite_numerical_fidelity_pct: f64,
    catastrophic_failure: bool,
    sample_output: String,
}

fn ladder_throughput(
    evaluation_tokens: usize,
    evaluation_seconds: f64,
    generation: Option<&qml_runtime::GenerationResult>,
) -> (f64, Option<f64>) {
    (
        evaluation_tokens as f64 / evaluation_seconds.max(1e-6),
        generation.map(|g| g.tokens_per_second),
    )
}

#[test]
fn ladder_keeps_evaluation_and_generation_rates_separate() {
    let generation = qml_runtime::GenerationResult {
        prompt_tokens: vec![1; 100],
        generated_tokens: vec![2; 10],
        elapsed_micros: 500_000,
        tokens_per_second: 20.0,
        prefill_micros: 250_000,
        time_to_first_token_micros: Some(250_000),
        decode_micros: 250_000,
        decode_tokens_per_second: 40.0,
        finish_reason: qml_runtime::GenerationFinishReason::MaxTokens,
    };
    assert_eq!(
        ladder_throughput(30, 6.0, Some(&generation)),
        (5.0, Some(20.0))
    );
    assert_eq!(ladder_throughput(30, 6.0, None), (5.0, None));
}

/// Resource governance shared by every heavyweight `resonance-ladder` stage (forge scratch,
/// worker threads, host-RAM floor, checkpoints, and construction limits).
#[derive(Default)]
struct LadderResources {
    scratch_dir: Option<PathBuf>,
    max_threads: Option<usize>,
    min_free_ram_bytes: Option<u64>,
    checkpoint_dir: Option<PathBuf>,
    limits: qml_format::ArtifactLimits,
    model_scope: ForgeModelScope,
    progress: bool,
    /// Emit machine-readable `QML-EVENT` lines on stderr (research-campaign protocol).
    events: bool,
}

impl LadderResources {
    /// Consume a resource option at `args[*i]` (advancing past its value). Returns `Ok(false)`
    /// when the argument is not a resource option.
    fn parse_option(&mut self, args: &[String], i: &mut usize) -> Result<bool, String> {
        let flag = args[*i].as_str();
        let value = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("{flag} requires a value"))
        };
        let bytes = |v: String| -> Result<u64, String> {
            v.parse::<u64>()
                .ok()
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("{flag} requires a positive byte count"))
        };
        let gib = |v: String| -> Result<u64, String> {
            v.parse::<f64>()
                .ok()
                .filter(|g| g.is_finite() && *g >= 0.0)
                .map(|g| (g * 1024.0 * 1024.0 * 1024.0) as u64)
                .ok_or_else(|| format!("{flag} requires a non-negative number of GiB"))
        };
        match flag {
            "--scratch-dir" => self.scratch_dir = Some(PathBuf::from(value(i)?)),
            "--checkpoint-dir" => self.checkpoint_dir = Some(PathBuf::from(value(i)?)),
            "--progress" => self.progress = true,
            "--events" => self.events = true,
            "--max-threads" => {
                self.max_threads = Some(
                    value(i)?
                        .parse::<usize>()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or("--max-threads requires a positive integer")?,
                );
            }
            "--min-free-ram-gib" => self.min_free_ram_bytes = Some(gib(value(i)?)?),
            "--max-temp-gib" => {
                self.limits.max_temporary_bytes = gib(value(i)?)?.max(1);
            }
            "--max-temp-bytes" => self.limits.max_temporary_bytes = bytes(value(i)?)?,
            "--max-builder-memory-bytes" => self.limits.max_resident_bytes = bytes(value(i)?)?,
            "--max-tensor-bytes" => self.limits.max_tensor_bytes = bytes(value(i)?)?,
            "--max-artifact-bytes" => self.limits.max_artifact_bytes = bytes(value(i)?)?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn threads(&self) -> usize {
        self.max_threads
            .unwrap_or_else(ForgeResourcePolicy::safe_default_threads)
    }

    /// Bound the process-wide Rayon pool used by streaming calibration, reference evaluation and
    /// benchmarks; forge stages additionally build their own bounded pools.
    fn install_global_thread_limit(&self) -> Result<(), String> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(self.threads())
            .build_global()
            .map_err(|e| format!("cannot bound worker threads: {e}"))
    }

    fn disk_options(&self, output: &std::path::Path) -> qml_format::DiskBuildOptions {
        let mut options = qml_format::DiskBuildOptions::for_output(output);
        if let Some(dir) = &self.scratch_dir {
            options.scratch_directory = dir.clone();
        }
        options.limits = self.limits.clone();
        options
    }

    fn emit(&self, event: &qml_campaign::LadderEvent) {
        if self.events {
            eprintln!("{}", event.encode());
        }
    }

    fn control(&self, source_bytes: u64, label: &str, json: bool) -> ForgeControl {
        let adaptive = ForgeResourcePolicy::adaptive_for_source(source_bytes);
        let resources = ForgeResourcePolicy {
            max_threads: self.threads(),
            min_free_ram_bytes: self
                .min_free_ram_bytes
                .unwrap_or(adaptive.min_free_ram_bytes),
            checkpoint_dir: self
                .checkpoint_dir
                .as_ref()
                .map(|d| d.join(label.to_lowercase())),
        };
        let show = self.progress || !json;
        let last = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
        let events = self.events;
        let last_event = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(usize::MAX));
        let label = label.to_owned();
        ForgeControl {
            resources,
            model_scope: self.model_scope,
            on_telemetry: Some(std::sync::Arc::new(move |t| {
                if events {
                    let fine = (t.percent * 2.0) as usize;
                    if last_event.swap(fine, std::sync::atomic::Ordering::Relaxed) != fine
                        || t.pressure_warning
                    {
                        let ev = qml_campaign::LadderEvent::ForgeProgress {
                            label: label.clone(),
                            percent: t.percent,
                            completed_tensors: t.completed_tensors,
                            total_tensors: t.total_tensors,
                            tensor: t.tensor_name.clone(),
                            operation: t.stage.to_string(),
                            threads: t.max_threads,
                            free_ram_bytes: t.host_free_ram_bytes,
                            total_ram_bytes: t.host_total_ram_bytes,
                            pressure_warning: t.pressure_warning,
                        };
                        eprintln!("{}", ev.encode());
                    }
                }
                let bucket = (t.percent / 5.0) as usize;
                let prev = last.swap(bucket, std::sync::atomic::Ordering::Relaxed);
                if show && (prev != bucket || t.pressure_warning || t.paused) {
                    eprintln!(
                        "  [forge {label} {:.1}% | {}/{} | threads={} | RAM {:.2}/{:.2} GiB free | {}] {} ({})",
                        t.percent,
                        t.completed_tensors,
                        t.total_tensors,
                        t.max_threads,
                        t.host_free_ram_bytes as f64 / 1_073_741_824.0,
                        t.host_total_ram_bytes as f64 / 1_073_741_824.0,
                        t.checkpoint_status,
                        t.stage,
                        t.tensor_name,
                    );
                }
            })),
            ..ForgeControl::default()
        }
    }

    fn describe(&self, out: &std::path::Path) -> String {
        let scratch = self
            .scratch_dir
            .clone()
            .unwrap_or_else(|| qml_format::DiskBuildOptions::for_output(out).scratch_directory);
        format!(
            "threads={} min_free_ram={} scratch={} checkpoints={} max_temp={:.1} GiB",
            self.threads(),
            self.min_free_ram_bytes
                .map_or("adaptive".to_owned(), |b| format!(
                    "{:.1} GiB",
                    b as f64 / 1_073_741_824.0
                )),
            scratch.display(),
            self.checkpoint_dir
                .as_ref()
                .map_or("disabled".to_owned(), |d| d.display().to_string()),
            self.limits.max_temporary_bytes as f64 / 1_073_741_824.0,
        )
    }
}

fn encode_scientific_sequence(tok: &BpeTokenizer, text: &str) -> Vec<usize> {
    let mut ids: Vec<usize> = tok.encode(text).into_iter().map(|id| id as usize).collect();
    // These declared protocols require an explicit BOS even for plain-text
    // calibration/reference sequences. Other families retain their existing policy.
    if (tok.supports_liquid_chat() || tok.supports_deepseek_chat())
        && let Some(bos) = tok.bos_token_id().map(|id| id as usize)
        && ids.first().copied() != Some(bos)
    {
        ids.insert(0, bos);
    }
    ids
}

#[test]
fn scientific_sequence_bos_is_protocol_specific_and_not_duplicated() {
    let tokenizer = |tokens: &[&str]| {
        let added: Vec<_> = tokens
            .iter()
            .enumerate()
            .map(|(i, token)| serde_json::json!({"id":i+1,"content":token,"special":true}))
            .collect();
        BpeTokenizer::from_json_bytes(
            &serde_json::to_vec(&serde_json::json!({
                "model":{"type":"BPE","vocab":{"x":0},"merges":[]},"added_tokens":added
            }))
            .unwrap(),
        )
        .unwrap()
    };
    let deepseek = tokenizer(&[
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "<think>",
        "</think>",
    ]);
    assert_eq!(encode_scientific_sequence(&deepseek, "x"), vec![1, 0]);
    assert_eq!(
        encode_scientific_sequence(&deepseek, "<｜begin▁of▁sentence｜>x"),
        vec![1, 0]
    );
    let liquid = tokenizer(&["<|startoftext|>", "<|im_start|>", "<|im_end|>"]);
    // Preserve the existing Liquid detected-BOS policy; this change adds
    // DeepSeek preprocessing without redefining another family's priority.
    assert_eq!(encode_scientific_sequence(&liquid, "x"), vec![2, 0]);
    let chatml = tokenizer(&["<|im_start|>", "<|im_end|>"]);
    assert_eq!(encode_scientific_sequence(&chatml, "x"), vec![0]);
    let llama = tokenizer(&["<s>", "</s>"]);
    assert_eq!(encode_scientific_sequence(&llama, "x"), vec![0]);
}

fn run_resonance_ladder_cmd(args: Vec<String>) -> ExitCode {
    let mut synthetic = false;
    let mut model_path: Option<PathBuf> = None;
    let mut cfg_path: Option<PathBuf> = None;
    let mut tok_path: Option<PathBuf> = None;
    let mut ref_qmf_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut backend = qml_runtime::QCoreBackend::GpuFull;
    let mut profiles_arg: Option<String> = None;
    let mut include_vq = false;
    let mut include_echo = true;
    let mut calibrate = false;
    let mut corpus_name = String::from("general");
    let mut corpus_file = None;
    let mut streaming_ref = false;
    let mut kv_mode = qml_runtime::KvCacheMode::Fp64;
    let mut json = false;
    let mut resources = LadderResources::default();

    let mut i = 0;
    while i < args.len() {
        match resources.parse_option(&args, &mut i) {
            Ok(true) => {
                i += 1;
                continue;
            }
            Ok(false) => {}
            Err(msg) => {
                eprintln!("{msg}");
                return ExitCode::from(2);
            }
        }
        match args[i].as_str() {
            "--synthetic" => synthetic = true,
            "--json" => json = true,
            "--with-vq" => include_vq = true,
            "--no-echo" => include_echo = false,
            "--calibrate" => calibrate = true,
            "--scope" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("complete") => resources.model_scope = ForgeModelScope::Complete,
                    Some("text-only" | "text_only") => {
                        resources.model_scope = ForgeModelScope::TextOnly;
                    }
                    other => {
                        eprintln!("--scope requires 'complete' or 'text-only' (got {other:?})");
                        return ExitCode::from(2);
                    }
                }
            }
            "--calibration-corpus" | "--calibration-file" => {
                let flag = &args[i];
                i += 1;
                let Some(value) = args.get(i) else {
                    eprintln!("Missing {flag} argument");
                    return ExitCode::from(2);
                };
                if flag == "--calibration-corpus" {
                    corpus_name = value.clone()
                } else {
                    corpus_file = Some(PathBuf::from(value));
                }
            }
            "--streaming-ref" => streaming_ref = true,
            "--kv-cache" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("int8") => kv_mode = qml_runtime::KvCacheMode::Int8,
                    Some("fp64") => kv_mode = qml_runtime::KvCacheMode::Fp64,
                    other => {
                        eprintln!("--kv-cache requires int8 or fp64 (got {other:?})");
                        return ExitCode::from(2);
                    }
                }
            }
            "--model" => {
                i += 1;
                model_path = args.get(i).map(PathBuf::from);
            }
            "--config" => {
                i += 1;
                cfg_path = args.get(i).map(PathBuf::from);
            }
            "--tokenizer" => {
                i += 1;
                tok_path = args.get(i).map(PathBuf::from);
            }
            "--ref-qmf" => {
                i += 1;
                ref_qmf_path = args.get(i).map(PathBuf::from);
            }
            "--out-dir" => {
                i += 1;
                out_dir = args.get(i).map(PathBuf::from);
            }
            "--profiles" => {
                i += 1;
                profiles_arg = args.get(i).cloned();
            }
            "--backend" => {
                i += 1;
                match args.get(i).map(String::as_str) {
                    Some("cpu") => backend = qml_runtime::QCoreBackend::Cpu,
                    Some("gpu-hybrid") => backend = qml_runtime::QCoreBackend::GpuHybrid,
                    Some("gpu" | "gpu-full") => backend = qml_runtime::QCoreBackend::GpuFull,
                    other => {
                        eprintln!(
                            "--backend requires cpu, gpu, gpu-full or gpu-hybrid (got {other:?})"
                        );
                        return ExitCode::from(2);
                    }
                }
            }
            other => {
                eprintln!("unknown resonance-ladder option: {other}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if let Err(e) = resources.install_global_thread_limit() {
        eprintln!("{e}");
        return ExitCode::FAILURE;
    }

    let ladder_specs: Vec<(String, Option<f64>, TransformStrategy)> =
        if let Some(list) = profiles_arg {
            let mut v = Vec::new();
            for item in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                let (lbl, tbpp, strat) = match item.to_lowercase().as_str() {
                    "int4" | "q4_0" => (
                        "INT4_Q4_0".to_owned(),
                        Some(4.51),
                        TransformStrategy::Int4Sym { group_size: 32 },
                    ),
                    "int3" => (
                        "INT3_HADAMARD".to_owned(),
                        Some(3.25),
                        TransformStrategy::Int3Hadamard {
                            group_size: 128,
                            hadamard_block: 64,
                        },
                    ),
                    "int2" => (
                        "INT2_HADAMARD".to_owned(),
                        Some(2.25),
                        TransformStrategy::Int2Hadamard {
                            group_size: 128,
                            hadamard_block: 64,
                        },
                    ),
                    "int2-plain" => (
                        "INT2_PLAIN".to_owned(),
                        Some(2.25),
                        TransformStrategy::Int2Hadamard {
                            group_size: 128,
                            hadamard_block: 0,
                        },
                    ),
                    "int2-echo" => (
                        "INT2_ECHO_R8".to_owned(),
                        Some(2.60),
                        TransformStrategy::Int2Echo {
                            group_size: 128,
                            hadamard_block: 64,
                            echo_rank: 8,
                            sparse_fraction: 0.0,
                        },
                    ),
                    "ternary" => (
                        "TERNARY_HADAMARD".to_owned(),
                        Some(1.73),
                        TransformStrategy::TernaryHadamard {
                            group_size: 128,
                            hadamard_block: 64,
                        },
                    ),
                    "vq" => (
                        "VQ_D8_HADAMARD".to_owned(),
                        Some(1.25),
                        TransformStrategy::VectorQuant {
                            subvec_dim: 8,
                            codebook_size: 256,
                            num_stages: 1,
                            group_size: 64,
                            hadamard_block: 64,
                        },
                    ),
                    "rvq-200" => (
                        "RVQ2_D8_G128".to_owned(),
                        Some(2.13),
                        TransformStrategy::VectorQuant {
                            subvec_dim: 8,
                            codebook_size: 256,
                            num_stages: 2,
                            group_size: 128,
                            hadamard_block: 64,
                        },
                    ),
                    "rvq-175" => (
                        "RVQ2_D10_G128".to_owned(),
                        Some(1.73),
                        TransformStrategy::VectorQuant {
                            subvec_dim: 10,
                            codebook_size: 256,
                            num_stages: 2,
                            group_size: 128,
                            hadamard_block: 64,
                        },
                    ),
                    "rvq-150" => (
                        "RVQ2_D12_G128".to_owned(),
                        Some(1.46),
                        TransformStrategy::VectorQuant {
                            subvec_dim: 12,
                            codebook_size: 256,
                            num_stages: 2,
                            group_size: 128,
                            hadamard_block: 64,
                        },
                    ),
                    code if ResonanceProfile::from_code(code).is_some() => {
                        let p = ResonanceProfile::from_code(code).unwrap();
                        (
                            p.code().to_owned(),
                            Some(p.target_bpp()),
                            TransformStrategy::ResonanceMapB {
                                profile: p,
                                include_vq: include_vq
                                    || matches!(
                                        p,
                                        ResonanceProfile::Qmr175
                                            | ResonanceProfile::Qmr150
                                            | ResonanceProfile::Qmr165
                                            | ResonanceProfile::Qmr150V2
                                    ),
                                include_echo: include_echo && !p.is_v2(),
                                behavior_weights: BehaviorImportanceMap::default_priors(),
                            },
                        )
                    }
                    other => {
                        eprintln!("unknown ladder item: {other}");
                        return ExitCode::from(2);
                    }
                };
                v.push((lbl, tbpp, strat));
            }
            v
        } else {
            let mut v = vec![
                (
                    "INT4_Q4_0".to_owned(),
                    Some(4.51),
                    TransformStrategy::Int4Sym { group_size: 32 },
                ),
                (
                    "INT3_HADAMARD".to_owned(),
                    Some(3.25),
                    TransformStrategy::Int3Hadamard {
                        group_size: 128,
                        hadamard_block: 64,
                    },
                ),
            ];
            for p in ResonanceProfile::ALL {
                v.push((
                    p.code().to_owned(),
                    Some(p.target_bpp()),
                    TransformStrategy::ResonanceMapB {
                        profile: p,
                        include_vq: include_vq
                            || matches!(p, ResonanceProfile::Qmr175 | ResonanceProfile::Qmr150),
                        include_echo,
                        behavior_weights: BehaviorImportanceMap::default_priors(),
                    },
                ));
            }
            v
        };

    if synthetic || model_path.is_none() {
        let cfg = TransformerConfig {
            vocab_size: 64,
            hidden_size: 64,
            intermediate_size: 128,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: None,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            rope_scaling: None,
            max_seq_len: 64,
            tie_word_embeddings: false,
            eos_token_ids: vec![],
            hybrid: None,
        };
        let bytes = generate_synthetic_llama_safetensors(&cfg, 6, 2026).unwrap();
        let budget = PayloadBudget::default();
        let (ref_qmf, _) = forge_safetensors_to_qmf(
            Cursor::new(&bytes),
            "synth",
            "MIT",
            "llama",
            &TransformStrategy::Fp16,
            &budget,
            42,
        )
        .unwrap();
        let ref_model = QCoreModel::from_qmf(&ref_qmf, cfg.clone()).unwrap();
        let examples = vec![
            qml_behavior::CapabilityExample {
                category: qml_behavior::CapabilityCategory::Reasoning,
                label: "synth-reasoning".to_owned(),
                tokens: vec![1, 5, 11, 19, 27, 33, 41, 49, 55, 61],
            },
            qml_behavior::CapabilityExample {
                category: qml_behavior::CapabilityCategory::Coding,
                label: "synth-coding".to_owned(),
                tokens: vec![2, 8, 14, 22, 30, 38, 46, 54, 60, 4],
            },
        ];
        let mut rows = Vec::new();
        for (label, target_bpp, strat) in ladder_specs {
            let (cand_qmf, rep) = forge_safetensors_to_qmf(
                Cursor::new(&bytes),
                "synth",
                "MIT",
                "llama",
                &strat,
                &budget,
                42,
            )
            .unwrap();
            let cand_model = QCoreModel::from_qmf(&cand_qmf, cfg.clone()).unwrap();
            let t0 = std::time::Instant::now();
            let suite = qml_behavior::evaluate_capability_suite(&ref_model, &cand_model, &examples)
                .unwrap();
            let dt = t0.elapsed().as_secs_f64().max(1e-6);
            let n_tok: usize = suite.categories.iter().map(|c| c.token_count).sum();
            rows.push(ResonanceLadderRow {
                label,
                target_bpp,
                complete_qmf_bytes: rep.qmf_serialized_bytes,
                complete_qmf_bpp: rep.effective_qmf_bpp,
                vram_weight_mib: cand_model.backend_stats().vram_weight_bytes as f64 / 1_048_576.0,
                gpu_resident_ops: cand_model.backend_stats().gpu_resident_operators,
                cpu_fallback_ops: cand_model.backend_stats().cpu_fallback_operators,
                eval_tok_per_sec: n_tok as f64 / dt,
                generation_tok_per_sec: None,
                ref_perplexity: suite.overall_ref_perplexity,
                cand_perplexity: suite.overall_cand_perplexity,
                perplexity_ratio: suite.overall_perplexity_ratio,
                mean_logit_kl: suite.overall_mean_kl,
                top1_agreement: suite.overall_top1_agreement,
                final_layer_cosine: suite.overall_final_cosine,
                composite_numerical_fidelity_pct: suite.composite_numerical_fidelity_pct,
                catastrophic_failure: suite.catastrophic_failure,
                sample_output: String::new(),
            });
        }
        if json {
            println!("{}", serde_json::to_string_pretty(&rows).unwrap());
        } else {
            print_resonance_ladder_table(&rows);
        }
        return ExitCode::SUCCESS;
    }

    let (Some(model_p), Some(cfg_p), Some(tok_p)) = (model_path, cfg_path, tok_path) else {
        eprintln!(
            "usage: qml resonance-ladder --model M.safetensors --config config.json --tokenizer tokenizer.json [--ref-qmf REF.qmf] [--out-dir DIR] [--profiles ...] [--backend cpu|gpu|gpu-hybrid] [--kv-cache fp64|int8] [--scope complete|text-only] [--calibrate] [--streaming-ref] [--scratch-dir DIR] [--checkpoint-dir DIR] [--max-threads N] [--min-free-ram-gib G] [--max-temp-gib G] [--max-builder-memory-bytes N] [--max-tensor-bytes N] [--max-artifact-bytes N] [--progress] [--events] [--json]"
        );
        return ExitCode::from(2);
    };
    let cfg = match fs::read(&cfg_p)
        .map_err(|e| e.to_string())
        .and_then(|b| TransformerConfig::from_hf_config_bytes(&b).map_err(|e| e.to_string()))
    {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let tok = match BpeTokenizer::from_file(&tok_p) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("tokenizer error: {e}");
            return ExitCode::FAILURE;
        }
    };

    // Held-out 4-category capability evaluation prompts (identical across every representation)
    let raw_prompts = [
        (
            qml_behavior::CapabilityCategory::Reasoning,
            "reasoning",
            "If a train travels 180 kilometers in 3 hours and then 120 kilometers in 2 hours, what is its average speed for the whole trip? Step by step: total distance is 300 km and total time is 5 hours, so average speed is 60 km/h.",
        ),
        (
            qml_behavior::CapabilityCategory::Coding,
            "coding",
            "fn fibonacci(n: u64) -> u64 { let (mut a, mut b) = (0, 1); for _ in 0..n { let next = a + b; a = b; b = next; } a }",
        ),
        (
            qml_behavior::CapabilityCategory::Knowledge,
            "knowledge",
            "Singular value decomposition factors any real matrix into orthogonal basis matrices and non-negative singular values ordered by descending magnitude.",
        ),
        (
            qml_behavior::CapabilityCategory::InstructionFollowing,
            "instruction",
            "List three benefits of running local neural models in Rust: 1. Complete data privacy. 2. Memory safety without garbage collection pauses. 3. Direct hardware efficiency.",
        ),
    ];
    let encode_eval_or_cal = |text: &str| encode_scientific_sequence(&tok, text);
    let examples: Vec<qml_behavior::CapabilityExample> = raw_prompts
        .iter()
        .map(|(cat, lbl, text)| qml_behavior::CapabilityExample {
            category: *cat,
            label: (*lbl).to_owned(),
            tokens: encode_eval_or_cal(text),
        })
        .collect();
    let sample_prompt = tok.format_chat_prompt(
        Some("You are a concise assistant."),
        "Explain binary search in one sentence.",
    );
    let sample_ids: Vec<usize> = tok
        .encode(&sample_prompt)
        .into_iter()
        .map(|id| id as usize)
        .collect();

    let budget = PayloadBudget::default();
    let work_dir = out_dir
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join("qml-resonance-ladder"));
    let _ = fs::create_dir_all(&work_dir);

    // Disjoint multi-domain calibration corpus (strictly separate from held-out eval prompts!)
    let cal_texts = [
        "Modern operating systems schedule threads across multiple processor cores while isolating virtual address spaces through hierarchical page tables.",
        "In numerical linear algebra, Cholesky factorization decomposes a symmetric positive-definite matrix into a lower triangular factor and its transpose.",
        "def quicksort(arr): return arr if len(arr) <= 1 else quicksort([x for x in arr[1:] if x <= arr[0]]) + [arr[0]] + quicksort([x for x in arr[1:] if x > arr[0]])",
        "Photosynthesis converts light energy into chemical energy inside chloroplasts, fixing atmospheric carbon dioxide into glucose molecules.",
        "When designing distributed databases, consensus algorithms such as Raft elect a leader to replicate a deterministic state-machine log across nodes.",
        "Calculate the area of a right triangle with legs of length 9 cm and 12 cm: area equals one-half times 9 times 12, which is 54 square centimeters.",
    ];
    let texts = match calibration_corpus::samples(&corpus_name, corpus_file.as_deref(), &cal_texts)
    {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    if corpus_name != "general" && !calibrate {
        eprintln!("A domain corpus requires --calibrate");
        return ExitCode::from(2);
    }
    let cal_seqs: Vec<Vec<usize>> = texts.iter().map(|t| encode_eval_or_cal(t)).collect();
    let eval_seqs: Vec<Vec<usize>> = examples.iter().map(|ex| ex.tokens.clone()).collect();
    if cal_seqs.iter().any(|c| eval_seqs.contains(c))
        || scribe_benchmark::load()
            .expect("tested suite")
            .tasks
            .iter()
            .any(|t| texts.iter().any(|s| s.contains(t.prompt.as_str())))
    {
        eprintln!("Calibration overlaps an exact held-out prompt; refused.");
        return ExitCode::from(2);
    }

    // Auto-enable layer-by-layer streaming calibration/reference when source exceeds 6.5 GiB (7B–32B on 8 GB GPUs!)
    let source_bytes = qml_model::SafetensorsSource::open(&model_p, &budget)
        .map(|s| s.metadata().file_bytes)
        .unwrap_or(0);
    let use_streaming_ref =
        streaming_ref || (ref_qmf_path.is_none() && source_bytes > 6_500_000_000);
    if !json || resources.progress {
        eprintln!(
            "  [resources] {}",
            resources.describe(&work_dir.join("profile.qmf"))
        );
    }
    resources.emit(&qml_campaign::LadderEvent::Resources {
        threads: resources.threads(),
        scratch_dir: resources
            .scratch_dir
            .clone()
            .unwrap_or_else(|| work_dir.clone())
            .display()
            .to_string(),
        checkpoint_dir: resources
            .checkpoint_dir
            .as_ref()
            .map(|d| d.display().to_string()),
        min_free_ram_bytes: resources.min_free_ram_bytes,
        max_temporary_bytes: resources.limits.max_temporary_bytes,
    });

    // Bind every weight byte, configuration, tokenizer, datasets and execution mode.
    let cache_identity = (|| -> std::io::Result<String> {
        let source =
            qml_model::SafetensorsSource::open(&model_p, &budget).map_err(std::io::Error::other)?;
        let mut sha = qml_core::Sha256::new();
        sha.update(b"RESONANCE-cache-v4-liquid-bos-hessian64-rope");
        sha.update(
            cfg.execution_identity()
                .map_err(std::io::Error::other)?
                .as_bytes(),
        );
        let mut files = source.source_paths();
        files.push(cfg_p.clone());
        files.push(tok_p.clone());
        if let Some(path) = &ref_qmf_path {
            files.push(path.clone());
        }
        for path in files {
            let digest = qml_core::sha256_reader(File::open(path)?)?;
            sha.update(digest.as_bytes());
        }
        sha.update(format!("{backend:?}:{use_streaming_ref}:{calibrate}").as_bytes());
        for seqs in [&cal_seqs, &eval_seqs] {
            sha.update(&(seqs.len() as u64).to_le_bytes());
            for seq in seqs {
                sha.update(&(seq.len() as u64).to_le_bytes());
                for &t in seq {
                    sha.update(&(t as u64).to_le_bytes());
                }
            }
        }
        Ok(sha.finalize_hex())
    })();
    let cache_identity = match cache_identity {
        Ok(id) => id,
        Err(e) => {
            eprintln!("cache identity failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    if calibrate {
        if corpus_name != "general"
            && let Some(base) = resources.checkpoint_dir.as_mut()
        {
            base.push(&cache_identity);
        }
        let content = serde_json::to_vec(&texts).expect("strings serialize");
        let record = serde_json::json!({"corpus":corpus_name,"documents":texts.len(),"tokens":cal_seqs.iter().map(Vec::len).sum::<usize>(),"normalized_text_sha256":qml_core::sha256_hex(&content),"execution_cache_identity":cache_identity,"origin":if corpus_name=="custom"{"operator-supplied local text; operator must verify rights"}else{"original QML fixtures under repository license"}});
        if let Err(e) = qml_campaign::layout::write_atomic(
            &work_dir.join("calibration-provenance.json"),
            record.to_string().as_bytes(),
        ) {
            eprintln!("Cannot record calibration provenance: {e}");
            return ExitCode::FAILURE;
        }
    }

    let ref_cache_file = work_dir.join("_ref_logits.qref");
    let cal_cache_file = work_dir.join("_cal_profile.qcal");
    let cal_cache_dir = work_dir.join("_cal_profile.qcal.d");
    let cal_cached = cal_cache_file.exists() || cal_cache_dir.exists();

    use qml_campaign::CampaignStage as CStage;
    use qml_campaign::events::EventStatus as EvStatus;
    let stage_ev = |stage: CStage, status: EvStatus, detail: &str| {
        resources.emit(&qml_campaign::LadderEvent::Stage {
            stage,
            status,
            detail: detail.to_owned(),
        });
    };
    let cal_skip = "calibration not requested (--calibrate not set)";
    let (ref_cache, cal_profile) = if out_dir.is_some()
        && ref_cache_file.exists()
        && (!calibrate || cal_cached)
    {
        if !json {
            eprintln!(
                "  [cache] Loading cached BF16 reference logits ({}) & calibration ({})...",
                ref_cache_file.display(),
                if calibrate {
                    cal_cache_file.display().to_string()
                } else {
                    "disabled".to_owned()
                }
            );
        }
        let rcache = match qml_behavior::ReferenceSuiteCache::load_verified(
            &ref_cache_file,
            examples.clone(),
            &cache_identity,
        ) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("failed loading cached reference logits: {e}");
                return ExitCode::FAILURE;
            }
        };
        let cal = if calibrate {
            let loaded = if cal_cache_file.exists() {
                qml_quant::ModelCalibrationProfile::load_verified(&cal_cache_file, &cache_identity)
            } else {
                qml_quant::ModelCalibrationProfile::load_sharded_verified(
                    &cal_cache_dir,
                    &cache_identity,
                )
            };
            match loaded {
                Ok(p) => Some(p),
                Err(e) => {
                    eprintln!("failed loading cached calibration profile: {e}");
                    return ExitCode::FAILURE;
                }
            }
        } else {
            None
        };
        stage_ev(
            CStage::ReferenceEvaluation,
            EvStatus::Reused,
            "_ref_logits.qref",
        );
        if calibrate {
            stage_ev(CStage::Calibration, EvStatus::Reused, "_cal_profile.qcal");
        } else {
            stage_ev(CStage::Calibration, EvStatus::Skipped, cal_skip);
        }
        (rcache, cal)
    } else if use_streaming_ref {
        stage_ev(
            CStage::ReferenceEvaluation,
            EvStatus::Started,
            "streaming BF16 reference evaluation",
        );
        if calibrate {
            stage_ev(
                CStage::Calibration,
                EvStatus::Started,
                "streaming calibration",
            );
        }
        if !json {
            eprintln!(
                "  [stream] Source is {:.2} GiB — running Layer-by-Layer Streaming BF16 Calibration & Reference Eval (<1 GiB VRAM)...",
                source_bytes as f64 / 1_073_741_824.0
            );
        }
        let use_gpu = backend != qml_runtime::QCoreBackend::Cpu;
        let streamed = match qml_runtime::stream_calibrate_and_reference(
            &model_p,
            "streaming-ref",
            &cfg,
            if calibrate { &cal_seqs } else { &[] },
            &eval_seqs,
            qml_quant::DEFAULT_HESSIAN_BLOCK_SIZE,
            use_gpu,
            &budget,
            |cur, tot, stage| {
                if !json && (cur == 1 || cur == tot || cur % 4 == 0) {
                    eprintln!("    [{cur:02}/{tot:02}] {stage}");
                }
            },
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("streaming BF16 calibration/reference failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        if !json {
            eprintln!(
                "  [stream] Done in {:.1}s | Peak layer VRAM={:.1} MiB ({}) | Cal tokens={} ({:.1} MiB Hessians)",
                streamed.elapsed_secs,
                streamed.peak_layer_vram_bytes as f64 / 1_048_576.0,
                if streamed.used_gpu {
                    "WGPU BF16"
                } else {
                    "Rayon CPU"
                },
                streamed.calibration.calibration_tokens,
                streamed.calibration.memory_bytes() as f64 / 1_048_576.0
            );
        }
        let rcache = qml_behavior::ReferenceSuiteCache::from_precomputed(
            examples.clone(),
            streamed.eval_logits,
        );
        if out_dir.is_some() {
            if let Err(e) = rcache.save_verified(&ref_cache_file, &cache_identity) {
                eprintln!("reference cache not published: {e}");
            }
            if calibrate
                && let Err(e) = streamed.calibration.save_auto_verified(
                    &cal_cache_file,
                    &cal_cache_dir,
                    &cache_identity,
                )
            {
                eprintln!("calibration cache not published: {e}");
            }
        }
        stage_ev(
            CStage::ReferenceEvaluation,
            EvStatus::Completed,
            "streaming BF16 reference logits (verified cache published)",
        );
        if calibrate {
            stage_ev(
                CStage::Calibration,
                EvStatus::Completed,
                "streaming GPTQ calibration",
            );
        } else {
            stage_ev(CStage::Calibration, EvStatus::Skipped, cal_skip);
        }
        (
            rcache,
            if calibrate {
                Some(streamed.calibration)
            } else {
                None
            },
        )
    } else {
        stage_ev(
            CStage::ReferenceEvaluation,
            EvStatus::Started,
            "in-memory BF16 reference evaluation",
        );
        let ref_model = if let Some(ref_p) = ref_qmf_path {
            let f = match File::open(&ref_p) {
                Ok(f) => f,
                Err(e) => {
                    eprintln!("failed opening ref QMF {}: {e}", ref_p.display());
                    return ExitCode::FAILURE;
                }
            };
            let mut r = match QmfFileReader::open(f, &QmfBudget::default()) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("invalid ref QMF: {e}");
                    return ExitCode::FAILURE;
                }
            };
            match QCoreModel::from_qmf_reader_with_backend(&mut r, cfg.clone(), backend) {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("failed loading ref model: {e}");
                    return ExitCode::FAILURE;
                }
            }
        } else {
            let ref_tmp = work_dir.join("_ref_bf16.qmf");
            if let Err(e) = forge_path_to_file_atomic_with_options(
                &model_p,
                &ref_tmp,
                "ref-bf16",
                "see-source",
                "transformer",
                &TransformStrategy::Bf16,
                &budget,
                42,
                None,
                &resources.control(source_bytes, "ref-bf16", json),
                &resources.disk_options(&ref_tmp),
                false,
            ) {
                eprintln!("failed forging BF16 reference QMF: {e}");
                return ExitCode::FAILURE;
            }
            let f = File::open(&ref_tmp).expect("open ref bf16");
            let mut r = QmfFileReader::open(f, &QmfBudget::default()).expect("open ref reader");
            let m = QCoreModel::from_qmf_reader_with_backend(&mut r, cfg.clone(), backend)
                .expect("load ref");
            if out_dir.is_none() {
                let _ = fs::remove_file(&ref_tmp);
            }
            m
        };

        if !json {
            eprintln!(
                "  [ref ] Backend: {} | VRAM={:.1} MiB — caching BF16 reference logits...",
                ref_model.backend_stats().backend,
                ref_model.backend_stats().vram_weight_bytes as f64 / 1_048_576.0
            );
        }
        let rcache = match qml_behavior::ReferenceSuiteCache::build(&ref_model, &examples) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("failed building reference suite cache: {e}");
                return ExitCode::FAILURE;
            }
        };

        stage_ev(
            CStage::ReferenceEvaluation,
            EvStatus::Completed,
            "BF16 reference logits",
        );
        if calibrate {
            stage_ev(CStage::Calibration, EvStatus::Started, "GPTQ calibration");
        }
        let cal = if calibrate {
            let t_cal = std::time::Instant::now();
            match ref_model.collect_calibration_profile("calibration", &cal_seqs) {
                Ok(p) => {
                    if !json {
                        eprintln!(
                            "  [cal ] Collected {} disjoint calibration tokens across {} tensors ({:.1} MiB Hessians, {:.1}s)",
                            p.calibration_tokens,
                            p.layers.len(),
                            p.memory_bytes() as f64 / 1_048_576.0,
                            t_cal.elapsed().as_secs_f64()
                        );
                    }
                    if out_dir.is_some()
                        && let Err(e) =
                            p.save_auto_verified(&cal_cache_file, &cal_cache_dir, &cache_identity)
                    {
                        eprintln!("calibration cache not published: {e}");
                    }
                    Some(p)
                }
                Err(e) => {
                    eprintln!("calibration collection failed: {e}");
                    return ExitCode::FAILURE;
                }
            }
        } else {
            None
        };
        if out_dir.is_some()
            && let Err(e) = rcache.save_verified(&ref_cache_file, &cache_identity)
        {
            eprintln!("reference cache not published: {e}");
        }
        if calibrate {
            stage_ev(CStage::Calibration, EvStatus::Completed, "GPTQ calibration");
        } else {
            stage_ev(CStage::Calibration, EvStatus::Skipped, cal_skip);
        }
        // `ref_model` drops right here, freeing 100% of VRAM before candidate runs!
        (rcache, cal)
    };

    let mut rows = Vec::new();
    for (label, target_bpp, strat) in ladder_specs {
        let out_file = work_dir.join(format!("{}.qmf", label.to_lowercase()));
        resources.emit(&qml_campaign::LadderEvent::ProfileStarted {
            label: label.clone(),
        });
        let fail = |error: String, integrity_failure: bool| {
            resources.emit(&qml_campaign::LadderEvent::ProfileFailed {
                label: label.clone(),
                error,
                integrity_failure,
            });
        };
        let rep = match forge_path_to_file_atomic_with_options(
            &model_p,
            &out_file,
            &label,
            "see-source-model-license",
            "transformer",
            &strat,
            &budget,
            42,
            cal_profile.as_ref(),
            &resources.control(source_bytes, &label, json),
            &resources.disk_options(&out_file),
            false,
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("forge {label} failed: {e}");
                fail(
                    e.to_string(),
                    matches!(
                        &e,
                        qml_forge::ForgeError::Qmf(qml_format::QmfError::IntegrityFailure(_))
                    ),
                );
                if matches!(
                    &e,
                    qml_forge::ForgeError::Qmf(qml_format::QmfError::IntegrityFailure(_))
                ) {
                    eprintln!(
                        "  integrity: the artifact was NOT published; earlier profiles and caches in {} are preserved. \
                         The message above names the failing stage, byte range and owner. A 'persistent' result \
                         points at the stored bytes (storage/scratch volume); an 'unstable' result points at host \
                         stability (RAM/CPU/driver). Re-run with --scratch-dir on another volume to separate the two.",
                        work_dir.display()
                    );
                }
                return ExitCode::FAILURE;
            }
        };
        if rep.integrity_recovered_reads > 0 {
            eprintln!(
                "  WARNING: {label} published only after {} integrity re-read(s) matched; the host read path \
                 returned inconsistent bytes at least once. Treat this host as unstable until diagnosed.",
                rep.integrity_recovered_reads
            );
        }
        resources.emit(&qml_campaign::LadderEvent::ProfilePublished {
            label: label.clone(),
            path: out_file.display().to_string(),
            bytes: rep.qmf_serialized_bytes as u64,
            sha256: rep.qmf_sha256.clone(),
            effective_bpp: rep.effective_qmf_bpp,
            total_parameters: rep.total_parameters,
            mean_rel_frobenius_error: rep.mean_rel_frobenius_error,
            compression_millis: rep.elapsed_millis,
            integrity_copy_attempts: rep.integrity_copy_attempts,
            integrity_recovered_reads: rep.integrity_recovered_reads,
            integrity_verified_blobs: rep.integrity_verified_blobs,
        });
        let cf = match File::open(&out_file) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("open {label} QMF failed: {e}");
                fail(format!("open failed: {e}"), false);
                return ExitCode::FAILURE;
            }
        };
        let mut cr = match QmfFileReader::open(cf, &QmfBudget::default()) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("read {label} QMF failed: {e}");
                fail(format!("read failed: {e}"), false);
                return ExitCode::FAILURE;
            }
        };
        let cand_opts = qml_runtime::QCoreLoadOptions {
            text_only: resources.model_scope == ForgeModelScope::TextOnly,
            ..qml_runtime::QCoreLoadOptions::default()
        };
        let cand_model = match QCoreModel::from_qmf_reader_with_options(
            &mut cr,
            cfg.clone(),
            backend,
            cand_opts,
        ) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("load {label} failed: {e}");
                fail(format!("load failed: {e}"), false);
                return ExitCode::FAILURE;
            }
        };
        let t0 = std::time::Instant::now();
        let suite =
            match qml_behavior::evaluate_capability_suite_with_cache(&ref_cache, &cand_model) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("eval {label} failed: {e}");
                    fail(format!("evaluation failed: {e}"), false);
                    return ExitCode::FAILURE;
                }
            };
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let n_tok: usize = suite.categories.iter().map(|c| c.token_count).sum();

        let gen_res = cand_model
            .generate_with_kv_mode(&sample_ids, 20, 0.0, None, kv_mode, 42, |_| true)
            .ok();
        let gen_new: Vec<u32> = gen_res
            .as_ref()
            .map(|res| res.generated_tokens.iter().map(|&id| id as u32).collect())
            .unwrap_or_default();
        let sample_text = tok.decode(&gen_new, true).replace(['\r', '\n'], " ");
        let (eval_tok_per_sec, generation_tok_per_sec) =
            ladder_throughput(n_tok, dt, gen_res.as_ref());

        let row = ResonanceLadderRow {
            label: if calibrate {
                format!("{label}_GPTQ")
            } else {
                label
            },
            target_bpp,
            complete_qmf_bytes: rep.qmf_serialized_bytes,
            complete_qmf_bpp: rep.effective_qmf_bpp,
            vram_weight_mib: cand_model.backend_stats().vram_weight_bytes as f64 / 1_048_576.0,
            gpu_resident_ops: cand_model.backend_stats().gpu_resident_operators,
            cpu_fallback_ops: cand_model.backend_stats().cpu_fallback_operators,
            eval_tok_per_sec,
            generation_tok_per_sec,
            ref_perplexity: suite.overall_ref_perplexity,
            cand_perplexity: suite.overall_cand_perplexity,
            perplexity_ratio: suite.overall_perplexity_ratio,
            mean_logit_kl: suite.overall_mean_kl,
            top1_agreement: suite.overall_top1_agreement,
            final_layer_cosine: suite.overall_final_cosine,
            composite_numerical_fidelity_pct: suite.composite_numerical_fidelity_pct,
            catastrophic_failure: suite.catastrophic_failure,
            sample_output: sample_text,
        };
        if out_dir.is_none() {
            let _ = fs::remove_file(&out_file);
        }
        if !json {
            eprintln!(
                "  [done] {:<20} | {:>5.2} bpp | {:>6.1} MiB VRAM | KL={:>6.3} | PPLx={:>6.2} | Top1={:>5.1}% | Fidelity={:>5.1}% | {:>5.1} eval tok/s | {:?}",
                row.label,
                row.complete_qmf_bpp,
                row.vram_weight_mib,
                row.mean_logit_kl,
                row.perplexity_ratio,
                row.top1_agreement * 100.0,
                row.composite_numerical_fidelity_pct,
                row.eval_tok_per_sec,
                row.sample_output
            );
        }
        if resources.events
            && let Ok(value) = serde_json::to_value(&row)
        {
            resources.emit(&qml_campaign::LadderEvent::ProfileResult {
                label: row.label.clone(),
                row: value,
            });
        }
        rows.push(row);
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&rows).unwrap());
    } else {
        print_resonance_ladder_table(&rows);
    }
    ExitCode::SUCCESS
}

fn print_resonance_ladder_table(rows: &[ResonanceLadderRow]) {
    println!("PROJECT RESONANCE — Sub-3-Bit Complete-Artifact Benchmark Ladder");
    println!(
        "{:<16} {:>7} {:>9} {:>7} {:>7} {:>7} {:>6} {:>6} {:>7} {:>6}",
        "Profile",
        "Eff BPP",
        "VRAM MiB",
        "Eval/s",
        "PPLx",
        "MeanKL",
        "Top-1",
        "Cos",
        "Fid%",
        "Status"
    );
    for r in rows {
        println!(
            "{:<16} {:>7.3} {:>9.1} {:>7.1} {:>7.2} {:>7.3} {:>5.1}% {:>6.3} {:>6.1}% {:>6}",
            r.label,
            r.complete_qmf_bpp,
            r.vram_weight_mib,
            r.eval_tok_per_sec,
            r.perplexity_ratio,
            r.mean_logit_kl,
            r.top1_agreement * 100.0,
            r.final_layer_cosine,
            r.composite_numerical_fidelity_pct,
            if r.catastrophic_failure {
                "CLIFF"
            } else {
                "OK"
            }
        );
    }
}
