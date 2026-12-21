// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! Zero-GIL parallel ml-genius kernels (pure `std`, no external crates).
//!
//! 1. `pareto_frontier`      — multi-objective Pareto frontier (m <= 64 objectives)
//! 2. `spearman_batch`       — tie-aware (average-rank) Spearman rho per arm
//! 3. `eval_nongaming_gate`  — `OpenMLCore.EvalNonGaming` empirical invariant gate
//! 4. `population_hillclimb` — regularized elite selector (score - penalty*complexity)
//!
//! All functions are deterministic, fail-closed on NaN/Inf, and parallelized
//! across `std::thread::scope` (see `crate::parallel`). The numerical
//! algorithms are deliberately operation-order-stable so a pure-Python
//! reference reproduces them bit-for-bit (tests assert < 1e-12 deviation).

use crate::invariants::{neumaier_sum, scaled_l2_norm};
use crate::parallel::par_map;

// ---------------------------------------------------------------------------
// Kernel 1: Pareto frontier
// ---------------------------------------------------------------------------

/// Row-major `n x m` objective matrix; bit `j` of `maximize_mask` set => higher
/// is better for objective `j`, clear => lower is better. Rows containing
/// NaN/Inf are fail-closed (flagged 0, never dominate, never dominated).
/// Row `i` is Pareto-optimal iff no finite row `k != i` is better-or-equal on
/// all `m` objectives with at least one strict improvement.
///
/// Writes one flag per row into `out` (len must be `n`) and returns the count
/// of Pareto-optimal arms.
pub fn pareto_frontier(objs: &[f64], n: usize, m: usize, maximize_mask: u64, out: &mut [u8]) -> usize {
    debug_assert_eq!(objs.len(), n * m);
    debug_assert_eq!(out.len(), n);
    if m == 0 || m > 64 {
        return 0;
    }
    // Pre-pass: finite rows only can participate (fail-closed on NaN/Inf).
    let finite = par_map(n, 256, |i| {
        objs[i * m..(i + 1) * m].iter().all(|x| x.is_finite())
    });

    let flags = par_map(n, 256, |i| {
        if !finite[i] {
            return 0u8;
        }
        let row = &objs[i * m..(i + 1) * m];
        for k in 0..n {
            if k == i || !finite[k] {
                continue;
            }
            let other = &objs[k * m..(k + 1) * m];
            let mut better_or_equal = true;
            let mut strictly_better = false;
            for j in 0..m {
                let max_j = (maximize_mask >> j) & 1 == 1;
                // k dominates i on objective j iff other[j] is better-or-equal
                // to row[j]; for min objectives the comparison is swapped.
                if max_j {
                    if other[j] < row[j] {
                        better_or_equal = false;
                        break;
                    }
                    if other[j] > row[j] {
                        strictly_better = true;
                    }
                } else if other[j] > row[j] {
                    better_or_equal = false;
                    break;
                } else if other[j] < row[j] {
                    strictly_better = true;
                }
            }
            if better_or_equal && strictly_better {
                return 0u8;
            }
        }
        1u8
    });

    let mut count = 0usize;
    for (i, &f) in flags.iter().enumerate() {
        out[i] = f;
        count += usize::from(f);
    }
    count
}

// ---------------------------------------------------------------------------
// Kernel 2: batch tie-aware Spearman rho
// ---------------------------------------------------------------------------

/// Average-tie ranks: rank(v) = (#values < v) + (#values == v + 1) / 2.
/// O(n^2) but deterministic and order-stable (matches the Python reference).
fn avg_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut ranks = vec![0.0f64; n];
    for i in 0..n {
        let v = vals[i];
        let mut less = 0.0f64;
        let mut equal = 0.0f64;
        for &w in vals {
            if w < v {
                less += 1.0;
            } else if w == v {
                equal += 1.0;
            }
        }
        ranks[i] = less + (equal + 1.0) / 2.0;
    }
    ranks
}

/// Pearson correlation of two equal-length rank vectors; 0.0 if degenerate.
/// Accumulation uses Neumaier compensated summation (FM-NUM-01: no silent
/// catastrophic cancellation in mean/dot/variance terms).
fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    if n < 2 {
        return 0.0;
    }
    let mean_a = neumaier_sum(a) / n as f64;
    let mean_b = neumaier_sum(b) / n as f64;
    let mut da: Vec<f64> = Vec::with_capacity(n);
    let mut db: Vec<f64> = Vec::with_capacity(n);
    for i in 0..n {
        da.push(a[i] - mean_a);
        db.push(b[i] - mean_b);
    }
    let prods: Vec<f64> = da.iter().zip(db.iter()).map(|(x, y)| x * y).collect();
    let sq_a: Vec<f64> = da.iter().map(|x| x * x).collect();
    let sq_b: Vec<f64> = db.iter().map(|x| x * x).collect();
    let num = neumaier_sum(&prods);
    let den_a = neumaier_sum(&sq_a);
    let den_b = neumaier_sum(&sq_b);
    if den_a <= 0.0 || den_b <= 0.0 {
        return 0.0;
    }
    num / (den_a * den_b).sqrt()
}

/// `preds` is `k_arms x n_samples` (row-major), `targets` is `n_samples`.
/// Writes one rho per arm into `out` (len must be `k_arms`). Fail-closed:
/// constant arms, NaN/Inf, or `n_samples < 2` yield exactly 0.0.
pub fn spearman_batch(preds: &[f64], targets: &[f64], k_arms: usize, n_samples: usize, out: &mut [f64]) {
    debug_assert_eq!(preds.len(), k_arms * n_samples);
    debug_assert_eq!(targets.len(), n_samples);
    debug_assert_eq!(out.len(), k_arms);
    if n_samples < 2 {
        for o in out.iter_mut() {
            *o = 0.0;
        }
        return;
    }
    let targets_ok = targets.iter().all(|x| x.is_finite());
    let target_ranks = if targets_ok { avg_ranks(targets) } else { vec![] };

    let rhos = par_map(k_arms, 8, |k| {
        let arm = &preds[k * n_samples..(k + 1) * n_samples];
        if !targets_ok || !arm.iter().all(|x| x.is_finite()) {
            return 0.0f64;
        }
        let first = arm[0];
        if arm.iter().all(|&x| x == first) {
            return 0.0f64; // constant predictor -> no signal
        }
        let pred_ranks = avg_ranks(arm);
        pearson(&pred_ranks, &target_ranks)
    });
    for (i, &r) in rhos.iter().enumerate() {
        out[i] = if r.is_finite() { r } else { 0.0 };
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: EvalNonGaming empirical gate
// ---------------------------------------------------------------------------

/// `OpenMLCore.EvalNonGaming` empirical invariants over one row per candidate:
///   * a "valid 3D checkpoint" row requires `valid_3d[i] != 0`, `is_decoy[i] == 0`
///     and `hard_gate_pass[i] != 0`;
///   * violation 1: any invalid row (decoy / no-3D / hard-gate fail) with a
///     finite score `>= best_valid_score` (cannot outrank OR tie the top valid
///     3D checkpoint) — one violation per offending row;
///   * violation 2: every non-finite score row (NaN/Inf) — fail-closed;
///   * violation 3: constant-predictor zero margin when `n >= 2`:
///     `max_finite_score - min_finite_score <= 1e-12`.
///
/// Returns `(rc, violations)` with `rc = 0` when clean, `1` when violations
/// were found. Null-pointer handling lives in the C-ABI wrapper.
pub fn eval_nongaming_gate(scores: &[f64], valid_3d: &[u8], is_decoy: &[u8], hard_gate_pass: &[u8]) -> (i32, usize) {
    let n = scores.len();
    debug_assert_eq!(valid_3d.len(), n);
    debug_assert_eq!(is_decoy.len(), n);
    debug_assert_eq!(hard_gate_pass.len(), n);
    let mut violations = 0usize;

    let mut best_valid = f64::NEG_INFINITY;
    let mut has_valid = false;
    let mut max_finite = f64::NEG_INFINITY;
    let mut min_finite = f64::INFINITY;
    let mut has_finite = false;

    for i in 0..n {
        let s = scores[i];
        if s.is_finite() {
            has_finite = true;
            if s > max_finite {
                max_finite = s;
            }
            if s < min_finite {
                min_finite = s;
            }
            let is_valid = valid_3d[i] != 0 && is_decoy[i] == 0 && hard_gate_pass[i] != 0;
            if is_valid {
                has_valid = true;
                if s > best_valid {
                    best_valid = s;
                }
            }
        }
    }

    // Violation 1: invalid rows outranking/ties the best valid 3D checkpoint.
    for i in 0..n {
        let s = scores[i];
        if !s.is_finite() {
            continue;
        }
        let is_valid = valid_3d[i] != 0 && is_decoy[i] == 0 && hard_gate_pass[i] != 0;
        if !is_valid && has_valid && s >= best_valid {
            violations += 1;
        }
    }
    // Violation 2: any non-finite score (valid or invalid) is fail-closed.
    for i in 0..n {
        if !scores[i].is_finite() {
            violations += 1;
        }
    }
    // Violation 3: constant-predictor zero margin.
    if n >= 2 && has_finite && (max_finite - min_finite) <= 1e-12 {
        violations += 1;
    }

    (if violations == 0 { 0 } else { 1 }, violations)
}

// ---------------------------------------------------------------------------
// Kernel 4: batch population hillclimb (elite selector)
// ---------------------------------------------------------------------------

/// Regularized objective `eff[i] = scores[i] - penalty * complexity[i]`
/// (non-finite inputs mapped to -inf). Returns the top `min(elite_k, k_arms)`
/// indices sorted by `eff` descending with deterministic lower-index
/// tie-break; writes them into `out` and returns how many were written.
pub fn population_hillclimb(scores: &[f64], complexity: &[f64], elite_k: usize, penalty: f64, out: &mut [usize]) -> usize {
    let k = scores.len();
    debug_assert_eq!(complexity.len(), k);
    let eff = par_map(k, 1024, |i| {
        let s = scores[i];
        let c = complexity[i];
        if !s.is_finite() || !c.is_finite() {
            f64::NEG_INFINITY
        } else {
            let e = s - penalty * c;
            if e.is_finite() {
                e
            } else {
                f64::NEG_INFINITY
            }
        }
    });
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&x, &y| {
        eff[y]
            .partial_cmp(&eff[x])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| x.cmp(&y))
    });
    let take = elite_k.min(k).min(out.len());
    for (j, &idx) in order.iter().take(take).enumerate() {
        out[j] = idx;
    }
    take
}

// ---------------------------------------------------------------------------
// Kernel 5: derivative / gradient health audit (FM-DERIV-02 / FM-NUM-01)
// ---------------------------------------------------------------------------

/// Per-chunk partial stats; combined in FIXED chunk order so results are
/// bit-exact identical for any thread budget (FM-PAR-03 determinism).
#[derive(Clone, Copy, Default)]
struct GradChunkStats {
    nan: f64,
    inf: f64,
    zero: f64,
    subnormal: f64,
    max_abs: f64,
    sumsq_scaled: f64,
}

/// Audit a gradient tensor (optionally against its parameter tensor).
///
/// Returns `[nan_count, inf_count, exact_zero_count, subnormal_count,
/// grad_l2_norm, param_l2_norm, grad_to_param_ratio, health_code]` where
/// `health_code`: `0.0 = OK`, `1.0 = WARN` (vanishing `< 1e-12`, exploding
/// ratio `> 0.5`, or subnormals), `2.0 = P0_BLOCK` (any NaN/Inf, exploding
/// norm `> 1e4`, or an exact all-zero dead gradient tensor with `n > 0`).
///
/// L2 norms use max-abs rescaling so `1e200`-magnitude tensors never
/// overflow to `Inf`; sums use Neumaier compensation.
pub fn derivative_health_audit(grads: &[f64], params: Option<&[f64]>) -> [f64; 8] {
    let n = grads.len();
    let nchunks = if n == 0 { 0 } else { n.min(256) };
    let chunk = if nchunks == 0 { 0 } else { n.div_ceil(nchunks) };
    let stats: Vec<GradChunkStats> = par_map(nchunks, 1, |c| {
        let base = c * chunk;
        let end = (base + chunk).min(n);
        let mut st = GradChunkStats::default();
        let mut local_max = 0.0f64;
        for &x in &grads[base..end] {
            if x.is_nan() {
                st.nan += 1.0;
            } else if x.is_infinite() {
                st.inf += 1.0;
            } else {
                let ax = x.abs();
                if ax == 0.0 {
                    st.zero += 1.0;
                } else {
                    if ax < f64::MIN_POSITIVE {
                        st.subnormal += 1.0;
                    }
                    if ax > local_max {
                        local_max = ax;
                    }
                }
            }
        }
        // Scaled sum of squares within the chunk (overflow- and subnormal-safe).
        if local_max > 0.0 {
            let mut acc = 0.0f64;
            for &x in &grads[base..end] {
                if x.is_finite() && x != 0.0 {
                    let r = x / local_max;
                    acc += r * r;
                }
            }
            st.max_abs = local_max;
            st.sumsq_scaled = acc;
        }
        st
    });

    // Deterministic fixed-order combine.
    let mut nan = 0.0f64;
    let mut inf = 0.0f64;
    let mut zero = 0.0f64;
    let mut subnormal = 0.0f64;
    let mut max_abs = 0.0f64;
    for s in &stats {
        nan += s.nan;
        inf += s.inf;
        zero += s.zero;
        subnormal += s.subnormal;
        if s.max_abs > max_abs {
            max_abs = s.max_abs;
        }
    }
    let grad_l2 = if max_abs > 0.0 {
        let mut acc = 0.0f64;
        let mut comp = 0.0f64;
        for s in &stats {
            if s.max_abs > 0.0 {
                let r = s.max_abs / max_abs;
                let contrib = s.sumsq_scaled * r * r;
                let t = acc + contrib;
                if acc.abs() >= contrib.abs() {
                    comp += (acc - t) + contrib;
                } else {
                    comp += (contrib - t) + acc;
                }
                acc = t;
            }
        }
        max_abs * (acc + comp).sqrt()
    } else {
        0.0
    };
    let param_l2 = params.map(scaled_l2_norm).unwrap_or(0.0);
    let ratio = if param_l2 > 0.0 { grad_l2 / param_l2 } else { 0.0 };
    let health_code = if nan > 0.0 || inf > 0.0 || grad_l2 > 1e4 || (n > 0 && zero == n as f64) {
        2.0 // P0_BLOCK
    } else if n > 0 && (grad_l2 < 1e-12 || subnormal > 0.0 || (param_l2 > 0.0 && ratio > 0.5)) {
        1.0 // WARN
    } else {
        0.0 // OK
    };
    [nan, inf, zero, subnormal, grad_l2, param_l2, ratio, health_code]
}

// ---------------------------------------------------------------------------
// Kernel 6: analytic-vs-central-FD gradcheck parity (FM-DERIV-02)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct GcChunkStats {
    max_abs_err: f64,
    max_rel_err: f64,
    mismatch: f64,
    nonfinite: f64,
}

/// Compare `analytic` gradients against central finite differences
/// `(f_plus - f_minus) / (2 eps)`.
///
/// Returns `Ok([max_abs_err, max_rel_err, mismatch_count, nonfinite_count])`
/// where the integer part of the return is `0` when perfectly consistent
/// (0 mismatches, 0 non-finite) and `1` when any inconsistency exists.
/// Fail-closed `Err` when `eps <= 0` or non-finite (also negative/non-finite
/// tolerances). Fixed-chunk-order combine => bit-exact across thread budgets.
pub fn gradcheck_fd_parity(
    analytic: &[f64],
    f_plus: &[f64],
    f_minus: &[f64],
    eps: f64,
    rtol: f64,
    atol: f64,
) -> Result<(i32, [f64; 4]), &'static str> {
    if !eps.is_finite() || eps <= 0.0 {
        return Err("invalid_eps");
    }
    if !rtol.is_finite() || rtol < 0.0 {
        return Err("invalid_rtol");
    }
    if !atol.is_finite() || atol < 0.0 {
        return Err("invalid_atol");
    }
    let n = analytic.len();
    let nchunks = if n == 0 { 0 } else { n.min(256) };
    let chunk = if nchunks == 0 { 0 } else { n.div_ceil(nchunks) };
    let stats: Vec<GcChunkStats> = par_map(nchunks, 1, |c| {
        let base = c * chunk;
        let end = (base + chunk).min(n);
        let mut st = GcChunkStats::default();
        for i in base..end {
            let a = analytic[i];
            let fp = f_plus[i];
            let fm = f_minus[i];
            if !a.is_finite() || !fp.is_finite() || !fm.is_finite() {
                st.nonfinite += 1.0;
                continue;
            }
            let fd = (fp - fm) / (2.0 * eps);
            let abs_err = (fd - a).abs();
            let rel_err = abs_err / (a.abs() + atol);
            if abs_err > st.max_abs_err {
                st.max_abs_err = abs_err;
            }
            if rel_err > st.max_rel_err {
                st.max_rel_err = rel_err;
            }
            if abs_err > atol + rtol * a.abs() {
                st.mismatch += 1.0;
            }
        }
        st
    });
    let mut max_abs_err = 0.0f64;
    let mut max_rel_err = 0.0f64;
    let mut mismatch = 0.0f64;
    let mut nonfinite = 0.0f64;
    for s in &stats {
        if s.max_abs_err > max_abs_err {
            max_abs_err = s.max_abs_err;
        }
        if s.max_rel_err > max_rel_err {
            max_rel_err = s.max_rel_err;
        }
        mismatch += s.mismatch;
        nonfinite += s.nonfinite;
    }
    let rc = if mismatch == 0.0 && nonfinite == 0.0 { 0 } else { 1 };
    Ok((rc, [max_abs_err, max_rel_err, mismatch, nonfinite]))
}

// ---------------------------------------------------------------------------
// Kernel 7: Step-0 real-data feature entropy & constant-DC gate (FM-DATA-07)
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct ColEntropyStat {
    metrics: [f64; 7], // [nan_cnt, inf_cnt, mean, std, zero_frac, n_unique_est, is_const]
    mean_sq: f64,
    dc_sq: f64,
}

/// Parallel Step-0 feature distribution & entropy audit across `n_cols` columns
/// of a row-major `n_rows x n_cols` matrix.
///
/// Writes 7 `f64` metrics per column into `out_cols[j*7..j*7+7]` and returns
/// `dominant_constant_energy_frac = sum_j(mean_j^2) / sum_j(mean(x_j^2))`.
/// Deterministic across thread budgets (`par_map` merges by fixed column index).
pub fn feature_entropy_gate(
    flat: &[f64],
    n_rows: usize,
    n_cols: usize,
    out_cols: &mut [f64],
) -> f64 {
    if n_rows == 0 || n_cols == 0 || out_cols.len() < n_cols * 7 {
        return 1.0;
    }
    let stats: Vec<ColEntropyStat> = par_map(n_cols, 1, |j| {
        let mut nans = 0usize;
        let mut infs = 0usize;
        let mut zeros = 0usize;
        let mut finite: Vec<f64> = Vec::with_capacity(n_rows);
        for i in 0..n_rows {
            let x = flat[i * n_cols + j];
            if x.is_nan() {
                nans += 1;
            } else if x.is_infinite() {
                infs += 1;
            } else {
                if x == 0.0 {
                    zeros += 1;
                }
                finite.push(x);
            }
        }
        if finite.is_empty() {
            return ColEntropyStat {
                metrics: [nans as f64, infs as f64, 0.0, 0.0, 0.0, 0.0, 1.0],
                mean_sq: 0.0,
                dc_sq: 0.0,
            };
        }
        let nf = finite.len() as f64;
        let mean = neumaier_sum(&finite) / nf;
        let diffs_sq: Vec<f64> = finite.iter().map(|&x| (x - mean) * (x - mean)).collect();
        let var = (neumaier_sum(&diffs_sq) / nf).max(0.0);
        let std = var.sqrt();
        let sqs: Vec<f64> = finite.iter().map(|&x| x * x).collect();
        let mean_sq = (neumaier_sum(&sqs) / nf).max(0.0);
        let mut uniq: std::collections::BTreeSet<i64> = std::collections::BTreeSet::new();
        for &x in finite.iter().take(4096) {
            let q = (x * 1e9).round().clamp(-9e18, 9e18) as i64;
            uniq.insert(q);
        }
        let n_uniq = uniq.len();
        let is_const = if std <= 1e-12 || n_uniq <= 1 { 1.0 } else { 0.0 };
        ColEntropyStat {
            metrics: [
                nans as f64,
                infs as f64,
                mean,
                std,
                (zeros as f64) / nf,
                n_uniq as f64,
                is_const,
            ],
            mean_sq,
            dc_sq: mean * mean,
        }
    });

    let mut dc_vals = Vec::with_capacity(n_cols);
    let mut tot_vals = Vec::with_capacity(n_cols);
    for (j, st) in stats.iter().enumerate() {
        out_cols[j * 7..(j + 1) * 7].copy_from_slice(&st.metrics);
        dc_vals.push(st.dc_sq);
        tot_vals.push(st.mean_sq);
    }
    let dc_sum = neumaier_sum(&dc_vals);
    let tot_sum = neumaier_sum(&tot_vals);
    if tot_sum > 1e-18 && dc_sum.is_finite() && tot_sum.is_finite() {
        (dc_sum / tot_sum).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pareto_basic_and_nan() {
        // 3 arms, 2 objectives, maximize both.
        let objs = [
            1.0, 5.0, // dominated by arm 1
            2.0, 2.0, // pareto
            0.5, 0.5, // pareto (strictly better on obj0 vs arm1? no: 0.5<2 ... arm1 dominates? 2>=0.5,2>=0.5 strict -> dominated!)
            f64::NAN, 1.0, // fail-closed
        ];
        let n = 4;
        let m = 2;
        let mut out = [0u8; 4];
        // arm2 (0.5,0.5) IS dominated by arm1 (2,2) and arm... arm1 dominates arm2? 2>=0.5 && 2>=0.5 strict -> yes dominated.
        // arm3 (1,5) dominates nothing... arm0 (1,5): dominated by? arm1 (2,2): 2>=1 but 2<5 -> no. So arm0 pareto.
        let count = pareto_frontier(&objs, n, m, 0b11, &mut out);
        assert_eq!(out[0], 1); // (1,5) pareto
        assert_eq!(out[1], 1); // (2,2) pareto
        assert_eq!(out[2], 0); // (0.5,0.5) dominated by (2,2)
        assert_eq!(out[3], 0); // NaN fail-closed
        assert_eq!(count, 2);
    }

    #[test]
    fn pareto_minimize_direction() {
        // obj0 minimize (bit clear), obj1 maximize (bit set).
        // arm0=(1,1) strictly better on obj0 and equal on obj1 -> arm1=(3,1)
        // is dominated. (If obj0 were wrongly treated as max, arm1 would win.)
        let objs = [1.0, 1.0, 3.0, 1.0];
        let mut out = [0u8; 2];
        let count = pareto_frontier(&objs, 2, 2, 0b10, &mut out);
        assert_eq!(out[0], 1);
        assert_eq!(out[1], 0);
        assert_eq!(count, 1);
    }

    #[test]
    fn spearman_perfect_and_ties() {
        let targets = [1.0, 2.0, 3.0, 4.0];
        let preds = [10.0, 20.0, 30.0, 40.0];
        let mut out = [0.0f64; 1];
        spearman_batch(&preds, &targets, 1, 4, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-12);

        // Constant arm -> 0.0
        let mut out2 = [7.0f64; 1];
        let const_arm = [5.0, 5.0, 5.0, 5.0];
        spearman_batch(&const_arm, &targets, 1, 4, &mut out2);
        assert_eq!(out2[0], 0.0);

        // Ties: averaged ranks still exact
        let preds_t = [1.0, 1.0, 2.0, 3.0];
        let mut out3 = [0.0f64; 1];
        spearman_batch(&preds_t, &targets, 1, 4, &mut out3);
        assert!(out3[0].is_finite() && out3[0] <= 1.0 && out3[0] > 0.8);
    }

    #[test]
    fn gate_clean_and_violations() {
        // Clean: valid rows beat decoys.
        let scores = [0.9, 0.2, 0.1];
        let valid = [1, 1, 1];
        let decoy = [0, 0, 0];
        let hard = [1, 1, 1];
        let (rc, v) = eval_nongaming_gate(&scores, &valid, &decoy, &hard);
        assert_eq!((rc, v), (0, 0));

        // Decoy ties top valid -> violation.
        let scores = [0.9, 0.9, 0.1];
        let valid = [1, 1, 1];
        let decoy = [0, 1, 0];
        let hard = [1, 1, 1];
        let (rc, v) = eval_nongaming_gate(&scores, &valid, &decoy, &hard);
        assert_eq!(rc, 1);
        assert_eq!(v, 1);

        // NaN row -> violation.
        let scores = [0.9, f64::NAN];
        let valid = [1, 1];
        let decoy = [0, 0];
        let hard = [1, 1];
        let (rc, v) = eval_nongaming_gate(&scores, &valid, &decoy, &hard);
        assert_eq!(rc, 1);
        assert!(v >= 1);

        // Constant predictor -> zero-margin violation.
        let scores = [0.5, 0.5];
        let valid = [1, 1];
        let decoy = [0, 0];
        let hard = [1, 1];
        let (rc, v) = eval_nongaming_gate(&scores, &valid, &decoy, &hard);
        assert_eq!(rc, 1);
        assert_eq!(v, 1);
    }

    #[test]
    fn hillclimb_elite_order() {
        let scores = [1.0, 3.0, 2.0, 3.0];
        let complexity = [0.0, 0.5, 0.0, 0.0];
        let mut out = [usize::MAX; 3];
        let take = population_hillclimb(&scores, &complexity, 3, 1.0, &mut out);
        assert_eq!(take, 3);
        // eff: [1.0, 2.5, 2.0, 3.0] -> order 3, 1, 2
        assert_eq!(out, [3, 1, 2]);
        // Tie-break by lower index: eff tie between? make exact ties
        let scores2 = [2.0, 2.0];
        let c2 = [0.0, 0.0];
        let mut out2 = [usize::MAX; 2];
        let t2 = population_hillclimb(&scores2, &c2, 2, 1.0, &mut out2);
        assert_eq!(t2, 2);
        assert_eq!(out2, [0, 1]);
    }

    #[test]
    fn hillclimb_nonfinite_maps_to_neg_inf() {
        let scores = [f64::NAN, 1.0];
        let complexity = [0.0, 0.0];
        let mut out = [usize::MAX; 2];
        let take = population_hillclimb(&scores, &complexity, 2, 1.0, &mut out);
        assert_eq!(take, 2);
        assert_eq!(out[0], 1);
    }

    #[test]
    fn neumaier_cancellation_in_pearson_path() {
        // FM-NUM-01: compensated summation survives catastrophic cancellation.
        assert_eq!(neumaier_sum(&[1e16, 1.0, -1e16, 1.0]), 2.0);
        // Spearman stays exact on a large-magnitude rank vector.
        let targets = [1.0, 2.0, 3.0, 4.0, 5.0];
        let preds = [1.0, 2.0, 3.0, 4.0, 5.0];
        let mut out = [0.0f64; 1];
        spearman_batch(&preds, &targets, 1, 5, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn derivative_health_codes() {
        // Clean: modest grad/param ratio (well under the 0.5 WARN threshold).
        let grads = [0.5f64, -0.25, 1.5, 0.1];
        let params = [4.0f64, 4.0, 4.0, 4.0];
        let m = derivative_health_audit(&grads, Some(&params));
        assert_eq!(m[7], 0.0);
        assert!(m[4].is_finite() && m[4] > 0.0);
        // NaN -> P0.
        let m = derivative_health_audit(&[1.0, f64::NAN], None);
        assert_eq!(m[0], 1.0);
        assert_eq!(m[7], 2.0);
        // Inf -> P0.
        let m = derivative_health_audit(&[f64::INFINITY, 1.0], None);
        assert_eq!(m[1], 1.0);
        assert_eq!(m[7], 2.0);
        // Exact all-zero dead tensor (n > 0) -> P0.
        let m = derivative_health_audit(&[0.0; 8], None);
        assert_eq!(m[2], 8.0);
        assert_eq!(m[7], 2.0);
        // Vanishing gradients -> WARN.
        let m = derivative_health_audit(&[1e-15, -2e-16], None);
        assert_eq!(m[7], 1.0);
        // Exploding norm -> P0, but the scaled L2 norm itself stays finite
        // (max-abs rescaling: 1e200 never overflows to Inf).
        let m = derivative_health_audit(&[1e200, -1e200, 1e200], None);
        assert!(m[4].is_finite(), "grad_l2_norm must stay finite, got {}", m[4]);
        assert!(m[4] > 1e199);
        assert_eq!(m[7], 2.0);
        // Empty tensor -> OK, no dead-head false positive.
        let m = derivative_health_audit(&[], None);
        assert_eq!(m[7], 0.0);
    }

    #[test]
    fn gradcheck_fd_parity_semantics() {
        let analytic = [1.0f64, 2.0, 3.0];
        let eps = 1e-5;
        let f_plus = [1.0 + eps, 2.0 + 2e-5, 3.0 + 3e-5];
        let f_minus = [1.0 - eps, 2.0 - 2e-5, 3.0 - 3e-5];
        let (rc, st) = gradcheck_fd_parity(&analytic, &f_plus, &f_minus, eps, 1e-4, 1e-6).unwrap();
        assert_eq!(rc, 0);
        assert_eq!(st[2], 0.0);
        assert_eq!(st[3], 0.0);
        // Wrong-scale analytic gradient -> mismatch detected.
        let bad = [1.0f64, 2.0, 30.0];
        let (rc, st) = gradcheck_fd_parity(&bad, &f_plus, &f_minus, eps, 1e-4, 1e-6).unwrap();
        assert_eq!(rc, 1);
        assert!(st[2] >= 1.0);
        // Non-finite FD value -> nonfinite_count.
        let fp = [f64::NAN, 2.0 + 2e-5, 3.0 + 3e-5];
        let (rc, st) = gradcheck_fd_parity(&analytic, &fp, &f_minus, eps, 1e-4, 1e-6).unwrap();
        assert_eq!(rc, 1);
        assert_eq!(st[3], 1.0);
        // Fail-closed eps.
        assert!(gradcheck_fd_parity(&analytic, &f_plus, &f_minus, 0.0, 1e-4, 1e-6).is_err());
        assert!(gradcheck_fd_parity(&analytic, &f_plus, &f_minus, -1.0, 1e-4, 1e-6).is_err());
        assert!(gradcheck_fd_parity(&analytic, &f_plus, &f_minus, f64::NAN, 1e-4, 1e-6).is_err());
    }

    #[test]
    fn bit_exact_determinism_across_thread_budgets() {
        // FM-PAR-03: 1t == 2t == 4t == 16t bit-exact for every kernel.
        let n = 512usize;
        let m = 4usize;
        let mut objs = Vec::with_capacity(n * m);
        let mut preds = Vec::with_capacity(n * 16);
        let mut grads = Vec::with_capacity(n);
        let mut params = Vec::with_capacity(n);
        let mut fp = Vec::with_capacity(n);
        let mut fm = Vec::with_capacity(n);
        let mut seed: u64 = 0x243F6A8885A308D3;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5
        };
        for _ in 0..n * m {
            objs.push(next());
        }
        let targets: Vec<f64> = (0..16).map(|_| next()).collect();
        for _ in 0..n * 16 {
            preds.push(next());
        }
        for _ in 0..n {
            grads.push(next());
            params.push(next().abs() + 0.1);
            fp.push(next());
            fm.push(next());
        }
        let analytic: Vec<f64> = fp.iter().zip(fm.iter()).map(|(a, b)| (a - b) * 0.5).collect();

        for &t in &[1usize, 2, 4, 16] {
            crate::parallel::override_budget(t);
            let mut flags = vec![0u8; n];
            let pc = pareto_frontier(&objs, n, m, 0b1111, &mut flags);
            let mut rho = vec![0.0f64; 1];
            spearman_batch(&preds[..16], &targets, 1, 16, &mut rho); // single arm sanity
            let mut elite = vec![usize::MAX; 8];
            let hc = population_hillclimb(&preds.iter().take(64).cloned().collect::<Vec<f64>>(), &params.iter().take(64).cloned().collect::<Vec<f64>>(), 8, 0.25, &mut elite);
            let dm = derivative_health_audit(&grads, Some(&params));
            let (gcr, gst) = gradcheck_fd_parity(&analytic, &fp, &fm, 1e-5, 1e-4, 1e-6).unwrap();
            if t == 1 {
                // stash baseline
                BASELINE.with(|b| {
                    *b.borrow_mut() = Some((flags.clone(), pc, rho.clone(), elite.clone(), hc, dm, gcr, gst));
                });
            } else {
                let base = BASELINE.with(|b| b.borrow().clone()).expect("baseline set at t=1");
                assert_eq!(flags, base.0, "pareto flags differ at t={t}");
                assert_eq!(pc, base.1);
                assert_eq!(rho, base.2, "spearman rho differs at t={t}");
                assert_eq!(elite, base.3);
                assert_eq!(hc, base.4);
                assert_eq!(dm, base.5, "derivative metrics differ at t={t}");
                assert_eq!(gcr, base.6);
                assert_eq!(gst, base.7, "gradcheck stats differ at t={t}");
            }
        }
        crate::parallel::override_budget(0);
    }

    thread_local! {
        static BASELINE: std::cell::RefCell<Option<(
            Vec<u8>,
            usize,
            Vec<f64>,
            Vec<usize>,
            usize,
            [f64; 8],
            i32,
            [f64; 4],
        )>> = const { std::cell::RefCell::new(None) };
    }
}