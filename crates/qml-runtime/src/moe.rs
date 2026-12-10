//! Sparse Mixture-of-Experts routing, bounded LRU GPU expert slot cache,
//! and real sparse execution telemetry for `Lfm2Moe` architectures.

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Computes `Lfm2Moe` sigmoid top-k routing weights.
///
/// Upstream `modeling_lfm2_moe.py` adds `expert_bias` strictly to choose which `top_k`
/// experts fire, then gathers the **un-biased** sigmoid probabilities for weighting
/// (with optional top-k normalization and `routed_scaling_factor`).
pub fn compute_lfm2_moe_routing(
    gate_logits: &[f64],
    expert_bias: Option<&[f64]>,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scaling_factor: f64,
) -> Result<Vec<(usize, f64)>, String> {
    let num_experts = gate_logits.len();
    if num_experts == 0 || top_k == 0 || top_k > num_experts {
        return Err(format!(
            "invalid MoE routing config: num_experts={num_experts}, top_k={top_k}"
        ));
    }
    if !routed_scaling_factor.is_finite() || gate_logits.iter().any(|v| !v.is_finite()) {
        return Err("MoE routing requires finite gate logits and routed_scaling_factor".into());
    }
    if let Some(bias) = expert_bias
        && bias.len() != num_experts
    {
        return Err(format!(
            "expert_bias length mismatch: expected {num_experts}, got {}",
            bias.len()
        ));
    }
    if expert_bias.is_some_and(|bias| bias.iter().any(|v| !v.is_finite())) {
        return Err("MoE routing requires finite expert_bias values".into());
    }

    let scores: Vec<f64> = gate_logits.iter().copied().map(sigmoid).collect();
    let mut ranked: Vec<(usize, f64)> = scores
        .iter()
        .enumerate()
        .map(|(idx, &s)| {
            let biased = match expert_bias {
                Some(b) => s + b[idx],
                None => s,
            };
            (idx, biased)
        })
        .collect();

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let mut selected: Vec<(usize, f64)> = ranked
        .into_iter()
        .take(top_k)
        .map(|(idx, _)| (idx, scores[idx]))
        .collect();

    if norm_topk_prob {
        // Transformers' Lfm2MoeSparseMoeBlock.route_tokens_to_experts adds
        // epsilon even for nonzero sums. Tiny scores must not acquire unit mass.
        let denom = selected.iter().map(|(_, w)| *w).sum::<f64>() + 1e-6;
        for (_, w) in &mut selected {
            *w /= denom;
        }
    }

    for (_, w) in &mut selected {
        *w *= routed_scaling_factor;
    }

    Ok(selected)
}

/// Serializable snapshot of sparse MoE parameters and runtime execution counters.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SparseMoeTelemetrySnapshot {
    pub total_parameters: u64,
    pub active_parameters_per_token: u64,
    pub routing_steps: u64,
    pub token_forwards: u64,
    pub experts_evaluated: u64,
    pub experts_skipped: u64,
    pub expert_cache_hits: u64,
    pub expert_cache_misses: u64,
    pub expert_cache_hit_rate: f64,
    pub expert_cache_resident_bytes: u64,
    pub expert_cache_budget_bytes: u64,
    pub expert_bytes_transferred: u64,
    pub expert_bytes_transferred_per_token: f64,
}

/// Thread-safe sparse MoE telemetry accumulators updated during forward passes.
#[derive(Debug, Default)]
pub struct SparseMoeTelemetry {
    pub total_parameters: AtomicU64,
    pub active_parameters_per_token: AtomicU64,
    pub routing_steps: AtomicU64,
    pub token_forwards: AtomicU64,
    pub experts_evaluated: AtomicU64,
    pub experts_skipped: AtomicU64,
    pub expert_cache_hits: AtomicU64,
    pub expert_cache_misses: AtomicU64,
    pub expert_cache_resident_bytes: AtomicU64,
    pub expert_cache_budget_bytes: AtomicU64,
    pub expert_bytes_transferred: AtomicU64,
}

impl SparseMoeTelemetry {
    pub fn configure_model_params(
        &self,
        total_params: u64,
        active_params_per_token: u64,
        cache_budget_bytes: u64,
    ) {
        self.total_parameters.store(total_params, Ordering::Relaxed);
        self.active_parameters_per_token
            .store(active_params_per_token, Ordering::Relaxed);
        self.expert_cache_budget_bytes
            .store(cache_budget_bytes, Ordering::Relaxed);
    }

    pub fn record_token_forward(&self) {
        self.token_forwards.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_routing_step(&self, evaluated: usize, total_experts: usize) {
        self.routing_steps.fetch_add(1, Ordering::Relaxed);
        self.experts_evaluated
            .fetch_add(evaluated as u64, Ordering::Relaxed);
        self.experts_skipped.fetch_add(
            total_experts.saturating_sub(evaluated) as u64,
            Ordering::Relaxed,
        );
    }

    pub fn reset_counters(&self) {
        self.routing_steps.store(0, Ordering::Relaxed);
        self.token_forwards.store(0, Ordering::Relaxed);
        self.experts_evaluated.store(0, Ordering::Relaxed);
        self.experts_skipped.store(0, Ordering::Relaxed);
        self.expert_cache_hits.store(0, Ordering::Relaxed);
        self.expert_cache_misses.store(0, Ordering::Relaxed);
        self.expert_bytes_transferred.store(0, Ordering::Relaxed);
    }

    pub fn snapshot(&self) -> SparseMoeTelemetrySnapshot {
        let hits = self.expert_cache_hits.load(Ordering::Relaxed);
        let misses = self.expert_cache_misses.load(Ordering::Relaxed);
        let lookups = hits + misses;
        let tokens = self.token_forwards.load(Ordering::Relaxed);
        let bytes_xfer = self.expert_bytes_transferred.load(Ordering::Relaxed);
        SparseMoeTelemetrySnapshot {
            total_parameters: self.total_parameters.load(Ordering::Relaxed),
            active_parameters_per_token: self.active_parameters_per_token.load(Ordering::Relaxed),
            routing_steps: self.routing_steps.load(Ordering::Relaxed),
            token_forwards: tokens,
            experts_evaluated: self.experts_evaluated.load(Ordering::Relaxed),
            experts_skipped: self.experts_skipped.load(Ordering::Relaxed),
            expert_cache_hits: hits,
            expert_cache_misses: misses,
            expert_cache_hit_rate: if lookups > 0 {
                hits as f64 / lookups as f64
            } else {
                0.0
            },
            expert_cache_resident_bytes: self.expert_cache_resident_bytes.load(Ordering::Relaxed),
            expert_cache_budget_bytes: self.expert_cache_budget_bytes.load(Ordering::Relaxed),
            expert_bytes_transferred: bytes_xfer,
            expert_bytes_transferred_per_token: if tokens > 0 {
                bytes_xfer as f64 / tokens as f64
            } else {
                0.0
            },
        }
    }
}

/// Bounded LRU GPU residency cache for active MoE experts (`(layer_idx, expert_idx)` -> `G`).
///
/// Inactive experts remain strictly on host RAM until routed, avoiding excessive
/// VRAM allocation on large `24B-A2B` (7,610 tensor) models on 8 GiB consumer GPUs.
pub struct GpuExpertSlotCache<G: Clone> {
    budget_bytes: usize,
    inner: Mutex<GpuExpertSlotState<G>>,
}

struct CachedSlotEntry<G> {
    value: G,
    bytes: usize,
}

struct GpuExpertSlotState<G> {
    lru: VecDeque<(usize, usize)>,
    entries: HashMap<(usize, usize), CachedSlotEntry<G>>,
    resident_bytes: usize,
}

impl<G: Clone> GpuExpertSlotCache<G> {
    pub fn new(budget_bytes: usize) -> Self {
        Self {
            budget_bytes,
            inner: Mutex::new(GpuExpertSlotState {
                lru: VecDeque::new(),
                entries: HashMap::new(),
                resident_bytes: 0,
            }),
        }
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    pub fn resident_bytes(&self) -> usize {
        self.inner.lock().map(|g| g.resident_bytes).unwrap_or(0)
    }

    /// Look up an expert in VRAM, updating MRU position and cache-hit telemetry if present.
    pub fn get(&self, key: (usize, usize), telemetry: &SparseMoeTelemetry) -> Option<G> {
        let mut guard = self.inner.lock().ok()?;
        let val = guard.entries.get(&key)?.value.clone();
        if let Some(pos) = guard.lru.iter().position(|&k| k == key) {
            guard.lru.remove(pos);
        }
        guard.lru.push_back(key);
        telemetry.expert_cache_hits.fetch_add(1, Ordering::Relaxed);
        Some(val)
    }

    /// Insert a newly uploaded GPU expert into the bounded LRU cache, evicting oldest slots first.
    /// Returns `true` if resident in cache, `false` if `entry_bytes > budget_bytes`.
    pub fn insert_uploaded(
        &self,
        key: (usize, usize),
        value: G,
        entry_bytes: usize,
        telemetry: &SparseMoeTelemetry,
    ) -> bool {
        telemetry
            .expert_cache_misses
            .fetch_add(1, Ordering::Relaxed);
        telemetry
            .expert_bytes_transferred
            .fetch_add(entry_bytes as u64, Ordering::Relaxed);

        if self.budget_bytes == 0 || entry_bytes > self.budget_bytes {
            return false;
        }

        let Ok(mut guard) = self.inner.lock() else {
            return false;
        };

        if let Some(prev) = guard.entries.remove(&key) {
            guard.resident_bytes = guard.resident_bytes.saturating_sub(prev.bytes);
            if let Some(pos) = guard.lru.iter().position(|&k| k == key) {
                guard.lru.remove(pos);
            }
        }

        while guard.resident_bytes.saturating_add(entry_bytes) > self.budget_bytes {
            let Some(evict_key) = guard.lru.pop_front() else {
                break;
            };
            if let Some(old) = guard.entries.remove(&evict_key) {
                guard.resident_bytes = guard.resident_bytes.saturating_sub(old.bytes);
            }
        }

        if guard.resident_bytes.saturating_add(entry_bytes) <= self.budget_bytes {
            guard.resident_bytes += entry_bytes;
            guard.lru.push_back(key);
            guard.entries.insert(
                key,
                CachedSlotEntry {
                    value,
                    bytes: entry_bytes,
                },
            );
            telemetry
                .expert_cache_resident_bytes
                .store(guard.resident_bytes as u64, Ordering::Relaxed);
            true
        } else {
            telemetry
                .expert_cache_resident_bytes
                .store(guard.resident_bytes as u64, Ordering::Relaxed);
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sigmoid_router_bias_selection_uses_unbiased_scores() {
        // Without bias: expert 0 (logit 2.0) and expert 1 (logit 1.0) win over expert 2 (-0.5).
        // With large bias on expert 2 (+3.0), expert 2 wins top-2 selection with expert 0,
        // yet its routing weight must strictly use unbiased sigmoid(-0.5), NOT biased score!
        let logits = [2.0, 1.0, -0.5, -3.0];
        let bias = [0.0, 0.0, 3.0, 0.0];
        let selected = compute_lfm2_moe_routing(&logits, Some(&bias), 2, true, 1.5).unwrap();
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].0, 2);
        assert_eq!(selected[1].0, 0);

        let s0 = sigmoid(2.0);
        let s2 = sigmoid(-0.5);
        let norm_denom = s0 + s2 + 1e-6;
        assert!((selected[0].1 - (s2 / norm_denom) * 1.5).abs() < 1e-12);
        assert!((selected[1].1 - (s0 / norm_denom) * 1.5).abs() < 1e-12);
    }

    #[test]
    fn router_preserves_sub_epsilon_mass_and_scales_after_normalization() {
        // Reverse the sigmoid analytically: the two winning probabilities are
        // 2e-7 and 1e-7, so their mass is smaller than the 1e-6 stabilizer.
        let logits = [1e-7_f64, 2e-7, 1e-9].map(|p| (p / (1.0 - p)).ln());
        for (normalize, expected) in [(true, [4.0 / 13.0, 2.0 / 13.0]), (false, [4e-7, 2e-7])] {
            let selected = compute_lfm2_moe_routing(&logits, None, 2, normalize, 2.0).unwrap();
            assert_eq!([selected[0].0, selected[1].0], [1, 0]);
            for ((_, actual), reference) in selected.iter().zip(expected) {
                assert!((actual - reference).abs() <= 1e-13 * reference);
            }
        }
    }

    #[test]
    fn router_rejects_nonfinite_inputs_instead_of_ranking_them() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(compute_lfm2_moe_routing(&[value], None, 1, true, 1.0).is_err());
            assert!(compute_lfm2_moe_routing(&[0.0], Some(&[value]), 1, true, 1.0).is_err());
            assert!(compute_lfm2_moe_routing(&[0.0], None, 1, true, value).is_err());
        }
    }

    #[test]
    fn lru_expert_cache_evicts_strictly_within_byte_budget() {
        let tel = SparseMoeTelemetry::default();
        tel.configure_model_params(24_000_000_000, 2_000_000_000, 250);
        let cache = GpuExpertSlotCache::new(250);

        assert!(cache.insert_uploaded((2, 0), "e0", 100, &tel));
        assert!(cache.insert_uploaded((2, 1), "e1", 100, &tel));
        assert_eq!(cache.resident_bytes(), 200);

        // Hit (2, 0) to promote it to MRU before inserting (2, 2) -> (2, 1) must be evicted!
        assert_eq!(cache.get((2, 0), &tel), Some("e0"));
        assert!(cache.insert_uploaded((2, 2), "e2", 100, &tel));
        assert_eq!(cache.resident_bytes(), 200);

        assert_eq!(cache.get((2, 0), &tel), Some("e0"));
        assert_eq!(cache.get((2, 1), &tel), None);
        assert_eq!(cache.get((2, 2), &tel), Some("e2"));

        tel.record_token_forward();
        tel.record_routing_step(4, 64);
        let snap = tel.snapshot();
        assert_eq!(snap.experts_evaluated, 4);
        assert_eq!(snap.experts_skipped, 60);
        assert_eq!(snap.expert_cache_hits, 3);
        assert_eq!(snap.expert_cache_misses, 3);
        assert_eq!(snap.expert_bytes_transferred, 300);
        assert_eq!(snap.expert_cache_resident_bytes, 200);
    }
}
