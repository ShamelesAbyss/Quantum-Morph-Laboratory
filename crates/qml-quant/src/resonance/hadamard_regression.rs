//! Pre-change arithmetic and paired timings for the CPU sign-handling paths.

use super::*;
use std::hint::black_box;
use std::time::Instant;

// Keep the pre-change sign stream independent of the production iterator.
fn reference_signs(cols: usize, seed: u64) -> Vec<f64> {
    let mut rng = DeterministicRng::new(seed ^ 0x5155_4950_5348_5250);
    (0..cols)
        .map(|_| if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 })
        .collect()
}

fn reference_transform(x: &mut [f64], block: usize, seed: u64, inverse: bool) {
    if block <= 1 || !block.is_power_of_two() {
        return;
    }
    let signs = reference_signs(x.len(), seed);
    let apply_signs = |x: &mut [f64]| {
        for (v, s) in x.iter_mut().zip(&signs) {
            *v *= s;
        }
    };
    if !inverse {
        apply_signs(x);
    }
    let end = (x.len() / block) * block;
    for row in x[..end].chunks_exact_mut(block) {
        fwht_in_place(row);
    }
    if inverse {
        apply_signs(x);
    }
}

fn reference_rows(matrix: &DenseMatrix, spec: HadamardSpec) -> Vec<f64> {
    let mut out = matrix.as_slice().to_vec();
    if spec.is_enabled() {
        out.par_chunks_mut(matrix.cols())
            .for_each(|row| reference_transform(row, spec.block_size, spec.seed, false));
    }
    out
}

fn signal(n: usize) -> Vec<f64> {
    let mut rng = DeterministicRng::new(73);
    (0..n)
        .map(|i| match i % 37 {
            0 => -0.0,
            1 => 0.0,
            2 => f64::from_bits(1),
            _ => rng.next_f64() * 2.0 - 1.0,
        })
        .collect()
}

fn assert_same_bits(expected: &[f64], actual: &[f64]) {
    assert_eq!(expected.len(), actual.len());
    for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "element {i}");
    }
}

#[test]
fn seeded_transforms_match_table_reference_including_sign_only_tails() {
    for n in [0, 1, 2, 15, 63, 64, 65, 77, 128, 4099] {
        let input = signal(n);
        for seed in [0, 1, u64::MAX, 0x5155_4950_5348_5250] {
            assert_same_bits(&reference_signs(n, seed), &hadamard_signs(n, seed));
            for block in [0, 1, 2, 3, 16, 64, 128] {
                for inverse in [false, true] {
                    let mut expected = input.clone();
                    let mut actual = input.clone();
                    reference_transform(&mut expected, block, seed, inverse);
                    if inverse {
                        apply_hadamard_inverse(&mut actual, block, seed);
                    } else {
                        apply_hadamard_forward(&mut actual, block, seed);
                    }
                    assert_same_bits(&expected, &actual);
                }
            }
        }
    }
}

#[test]
fn shared_row_signs_match_previous_gptq_rotation() {
    for (rows, cols) in [(1, 1), (7, 77), (31, 65), (32, 63), (64, 128)] {
        let m = DenseMatrix::from_flat(rows, cols, signal(rows * cols)).unwrap();
        for spec in [
            HadamardSpec::NONE,
            HadamardSpec::new(64, 0),
            HadamardSpec::new(16, u64::MAX),
        ] {
            assert_same_bits(&reference_rows(&m, spec), &rotate_rows_if_enabled(&m, spec));
        }
    }
}

// Alternating old/new order, identical input, equal repeat counts. No timing threshold in CI.
fn paired_timings(
    name: &str,
    repeats: usize,
    old: impl Fn() -> Vec<f64>,
    new: impl Fn() -> Vec<f64>,
) {
    assert_same_bits(&old(), &new());
    let sample = |f: &dyn Fn() -> Vec<f64>| {
        let start = Instant::now();
        for _ in 0..repeats {
            black_box(f());
        }
        start.elapsed().as_secs_f64() * 1e6 / repeats as f64
    };
    let (mut before, mut after) = (Vec::new(), Vec::new());
    for i in 0..12 {
        let pair = if i % 2 == 0 {
            (sample(&old), sample(&new))
        } else {
            let new_time = sample(&new);
            (sample(&old), new_time)
        };
        if i >= 2 {
            before.push(pair.0);
            after.push(pair.1);
        }
    }
    let median = |times: &[f64]| {
        let mut v = times.to_vec();
        v.sort_by(f64::total_cmp);
        (v[4] + v[5]) * 0.5
    };
    println!(
        "{name}: old={:.3} new={:.3} us; old samples={before:.3?}; new samples={after:.3?}",
        median(&before),
        median(&after)
    );
}

#[test]
#[ignore = "bounded wall-clock experiment; use --release --ignored --nocapture"]
fn paired_hadamard_cpu_timings() {
    let spec = HadamardSpec::new(64, 0xAD5C);
    for cols in [256, 4099] {
        let x = signal(cols);
        paired_timings(
            &format!("one forward, cols={cols}"),
            1000,
            || {
                let mut out = black_box(&x).clone();
                reference_transform(&mut out, spec.block_size, black_box(spec.seed), false);
                out
            },
            || rotate_input_if_enabled(black_box(&x), black_box(spec)),
        );
    }
    for (rows, cols, enabled) in [(128, 1024, true), (128, 1027, true), (128, 1024, false)] {
        let m = DenseMatrix::from_flat(rows, cols, signal(rows * cols)).unwrap();
        let spec = if enabled { spec } else { HadamardSpec::NONE };
        paired_timings(
            &format!("all rows, {rows}x{cols}, enabled={enabled}"),
            12,
            || reference_rows(black_box(&m), black_box(spec)),
            || rotate_rows_if_enabled(black_box(&m), black_box(spec)),
        );
    }
}
