//! Wall-clock timing harness for native Q-Core CPU inference.
//!
//! Ignored by default because timings are hardware-dependent and only meaningful in release mode:
//!
//! ```sh
//! cargo test --release -p qml-runtime --test qcore_perf -- --ignored --nocapture --test-threads=1
//! ```
//!
//! The harness uses only deterministic synthetic weights (no downloaded models). It reports the
//! median of `RUNS` measurements for (a) individual quantized matvec kernels at a realistic
//! small-model projection shape and (b) end-to-end greedy decode through `QCoreModel`.

use qml_core::{DenseMatrix, DeterministicRng};
use qml_forge::{TransformStrategy, forge_safetensors_to_qmf};
use qml_model::PayloadBudget;
use qml_quant::LinearOperator;
use qml_quant::baselines::{Fp16Matrix, Int4AsymGroupMatrix, Int4SymGroupMatrix, Int8SymMatrix};
use qml_quant::resonance::{HadamardSpec, Int3AsymGroupMatrix, VectorQuantMatrix};
use qml_runtime::{KvCache, QCoreModel, TransformerConfig, generate_synthetic_llama_safetensors};
use std::hint::black_box;
use std::io::Cursor;
use std::time::Instant;

const RUNS: usize = 15;

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn random_matrix(rows: usize, cols: usize, seed: u64) -> DenseMatrix {
    let mut rng = DeterministicRng::new(seed);
    let data = (0..rows * cols).map(|_| rng.next_normal() * 0.02).collect();
    DenseMatrix::from_flat(rows, cols, data).unwrap()
}

fn time_matvec(name: &str, op: &dyn LinearOperator, x: &[f64], inner: usize) {
    // Warm-up (also spins up the rayon pool).
    for _ in 0..3 {
        black_box(op.matvec(x).unwrap());
    }
    let samples: Vec<f64> = (0..RUNS)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..inner {
                black_box(op.matvec(black_box(x)).unwrap());
            }
            t.elapsed().as_secs_f64() * 1e6 / inner as f64
        })
        .collect();
    let min = samples.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "KERNEL {name:<28} {}x{}  median {:>9.1} us/matvec  (min {:>9.1})",
        op.rows(),
        op.cols(),
        median(samples),
        min
    );
}

#[test]
#[ignore = "timing harness; run explicitly in --release"]
fn qcore_kernel_matvec_timings() {
    let (rows, cols) = (2048, 1024);
    let m = random_matrix(rows, cols, 7);
    let mut rng = DeterministicRng::new(11);
    let x: Vec<f64> = (0..cols).map(|_| rng.next_normal()).collect();
    let inner = 20;

    let fp16 = Fp16Matrix::quantize(&m);
    time_matvec("FP16", &fp16, &x, inner);
    let i8s = Int8SymMatrix::quantize(&m, 128).unwrap();
    time_matvec("INT8_SYM_G128", &i8s, &x, inner);
    let i4s = Int4SymGroupMatrix::quantize(&m, 32).unwrap();
    time_matvec("INT4_SYM_G32", &i4s, &x, inner);
    let i4a = Int4AsymGroupMatrix::quantize(&m, 32).unwrap();
    time_matvec("INT4_ASYM_G32", &i4a, &x, inner);
    let i3 = Int3AsymGroupMatrix::quantize(&m, 128, HadamardSpec::new(128, 3)).unwrap();
    time_matvec("INT3_HADAMARD_G128", &i3, &x, inner);
    let i3p = Int3AsymGroupMatrix::quantize(&m, 64, HadamardSpec::NONE).unwrap();
    time_matvec("INT3_ASYM_G64", &i3p, &x, inner);
    let vq = VectorQuantMatrix::fit(&m, 8, 256, 2, 128, HadamardSpec::new(128, 3), 5).unwrap();
    time_matvec("RVQ_D8_2X256", &vq, &x, inner);
}

fn bench_config() -> TransformerConfig {
    TransformerConfig {
        vocab_size: 2048,
        hidden_size: 512,
        intermediate_size: 1536,
        num_layers: 4,
        num_heads: 8,
        num_kv_heads: 4,
        head_dim: None,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        rope_scaling: None,
        max_seq_len: 256,
        tie_word_embeddings: false,
        eos_token_ids: vec![],
        hybrid: None,
    }
}

fn time_decode(name: &str, strategy: &TransformStrategy, model_bytes: &[u8]) {
    let cfg = bench_config();
    let (archive, _) = forge_safetensors_to_qmf(
        Cursor::new(model_bytes),
        "perf-llama",
        "synthetic",
        "llama",
        strategy,
        &PayloadBudget::default(),
        42,
    )
    .unwrap();
    let t_init = Instant::now();
    let model = QCoreModel::from_qmf(&archive, cfg.clone()).unwrap();
    let init_ms = t_init.elapsed().as_secs_f64() * 1e3;

    let tokens = 32usize;
    let run = || {
        let mut cache = KvCache::new(cfg.num_layers);
        let mut tok = 1usize;
        let t = Instant::now();
        for pos in 0..tokens {
            let logits = model.forward_token(tok, pos, &mut cache).unwrap();
            tok = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i)
                .unwrap();
        }
        (t.elapsed().as_secs_f64() * 1e3 / tokens as f64, tok)
    };
    let _ = run();
    let samples: Vec<f64> = (0..RUNS.min(7)).map(|_| run().0).collect();
    let (_, last_tok) = run();
    println!(
        "DECODE {name:<20} median {:>8.3} ms/token over {tokens} tokens (init {init_ms:.1} ms, last token {last_tok})",
        median(samples)
    );
}

#[test]
#[ignore = "timing harness; run explicitly in --release"]
fn qcore_end_to_end_decode_timings() {
    let cfg = bench_config();
    let model_bytes = generate_synthetic_llama_safetensors(&cfg, 8, 2026).unwrap();
    time_decode("FP16", &TransformStrategy::Fp16, &model_bytes);
    time_decode(
        "INT8_SYM_G128",
        &TransformStrategy::Int8Sym { group_size: 128 },
        &model_bytes,
    );
    time_decode(
        "INT4_ASYM_G32",
        &TransformStrategy::Int4Asym { group_size: 32 },
        &model_bytes,
    );
    time_decode(
        "INT3_HADAMARD_G128",
        &TransformStrategy::Int3Hadamard {
            group_size: 128,
            hadamard_block: 128,
        },
        &model_bytes,
    );
}
