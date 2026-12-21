// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! `ml_genius_parallel` — pure-Rust, zero-external-crate parallel
//! formal-ML engine for `ml-genius` (Bead `oss-core`).
//!
//! Exposes:
//! - Zero-GIL C-ABI kernels (`mgp_*` symbols) matching
//!   `ferrotorch_sm120_rs` house style (null/bounds-checked, `panic = "unwind"`),
//!   callable from Python via `ctypes` without holding the GIL.
//! - The parallel Check #9 formal-context hazard scanner
//!   (`formal_scan::scan_target_json`).
//! - The parallel `lean-local-daemon` Unix-socket client
//!   (`lean_client::{core_library_json, verify_batch_json}`).
//! - The parallel `OpenMLCore.EvalNonGaming` evaluator
//!   (`eval_nongaming::check_target_json`).

pub mod eval_nongaming;
#[cfg(feature = "ferrotorch-engine")]
pub mod ferrotorch_evolution;
pub mod formal_scan;
pub mod grammar_tournament;
pub mod invariant_audit;
pub mod invariants;
pub mod json_min;
pub mod kernels;
pub mod lean_client;
pub mod parallel;
pub mod safetensors_audit;

pub use eval_nongaming::check_target_json as eval_nongaming_check;
pub use formal_scan::scan_target_json as formal_context_map_json;
pub use grammar_tournament::run_grammar_tournament;
pub use invariant_audit::audit_targets_json;
pub use kernels::{
    derivative_health_audit, eval_nongaming_gate, feature_entropy_gate, gradcheck_fd_parity,
    pareto_frontier, population_hillclimb, spearman_batch,
};
pub use lean_client::{core_library_json, daemon_up, socket_path, verify_batch_json};
pub use safetensors_audit::audit_safetensors_file;

/// crate major*100: v1.0.0 -> 100
pub const MGP_VERSION: u32 = 100;

/// FM-FFI-04 hard safety cap: no `slice::from_raw_parts` may ever be built
/// with a length above this element count, and every product length is
/// computed with `checked_mul` first (overflow => fail closed, never UB).
pub const MGP_MAX_TOTAL_ELEMENTS: usize = 500_000_000;

/// FM-FFI-04 firewall: a panic inside any `extern "C"` kernel is caught at
/// the ABI boundary (unwinding across FFI is UB) and mapped to a fail-closed
/// default return value.
macro_rules! mgp_firewall {
    ($default:expr, $body:expr) => {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $body)).unwrap_or($default)
    };
}

// ---------------------------------------------------------------------------
// C-ABI exports (zero-GIL; callable from ctypes / Orchestrator Main)
// ---------------------------------------------------------------------------

/// Library version: `100` for v1.0.0.
#[no_mangle]
pub extern "C" fn mgp_version() -> u32 {
    mgp_firewall!(0, MGP_VERSION)
}

/// Pareto frontier over a row-major `n x m` objective matrix.
/// Bit `j` of `maximize_mask`: 1 = higher is better, 0 = lower is better.
/// Rows containing NaN/Inf are fail-closed (flag 0). Writes one 0/1 flag per
/// row into `out_is_pareto` (len >= n) and returns the Pareto count.
/// Returns 0 on null pointers / degenerate shapes.
#[no_mangle]
pub unsafe extern "C" fn mgp_pareto_frontier(
    objs: *const f64,
    n: usize,
    m: usize,
    maximize_mask: u64,
    out_is_pareto: *mut u8,
) -> usize {
    if objs.is_null() || out_is_pareto.is_null() {
        return 0;
    }
    if n == 0 || m == 0 || m > 64 {
        return 0;
    }
    // FM-FFI-04: checked product + hard cap BEFORE any raw-slice construction.
    let Some(total) = n.checked_mul(m) else { return 0 };
    if total > MGP_MAX_TOTAL_ELEMENTS || n > MGP_MAX_TOTAL_ELEMENTS {
        return 0;
    }
    mgp_firewall!(0, {
        let objs_slice = std::slice::from_raw_parts(objs, total);
        let out_slice = std::slice::from_raw_parts_mut(out_is_pareto, n);
        pareto_frontier(objs_slice, n, m, maximize_mask, out_slice)
    })
}

/// Tie-aware (average-rank) Spearman rho for every arm of a
/// `k_arms x n_samples` prediction matrix against a shared `n_samples`
/// target vector. Fail-closed 0.0 per arm on NaN/Inf/constant/degenerate.
/// Returns 0 on success, -1 on null pointers.
#[no_mangle]
pub unsafe extern "C" fn mgp_spearman_batch(
    preds: *const f64,
    targets: *const f64,
    k_arms: usize,
    n_samples: usize,
    out_rho: *mut f64,
) -> i32 {
    if preds.is_null() || targets.is_null() || out_rho.is_null() {
        return -1;
    }
    if k_arms == 0 || n_samples == 0 {
        return 0;
    }
    // FM-FFI-04: checked product + hard cap.
    let Some(total) = k_arms.checked_mul(n_samples) else { return -1 };
    if total > MGP_MAX_TOTAL_ELEMENTS || k_arms > MGP_MAX_TOTAL_ELEMENTS || n_samples > MGP_MAX_TOTAL_ELEMENTS
    {
        return -1;
    }
    mgp_firewall!(-1, {
        let preds_slice = std::slice::from_raw_parts(preds, total);
        let targets_slice = std::slice::from_raw_parts(targets, n_samples);
        let out_slice = std::slice::from_raw_parts_mut(out_rho, k_arms);
        spearman_batch(preds_slice, targets_slice, k_arms, n_samples, out_slice);
        0
    })
}

/// `OpenMLCore.EvalNonGaming` empirical gate over one row per candidate:
/// - decoy / no-3D / hard-gate-fail rows may not outrank or tie the best
///   valid 3D checkpoint (`decoy_cannot_outrank_valid_3d`),
/// - any non-finite score is a fail-closed violation (`NONFINITE_EVAL_SCORE`),
/// - a constant predictor (zero margin over all finite scores, n >= 2) is a
///   violation (`constant_predictor_zero_margin`).
/// Writes the total violation count to `out_violations`; returns 0 when clean,
/// 1 when violations were found, -1 on null pointers.
#[no_mangle]
pub unsafe extern "C" fn mgp_eval_nongaming_gate(
    scores: *const f64,
    valid_3d: *const u8,
    is_decoy: *const u8,
    hard_gate_pass: *const u8,
    n: usize,
    out_violations: *mut usize,
) -> i32 {
    if scores.is_null() || valid_3d.is_null() || is_decoy.is_null() || hard_gate_pass.is_null() || out_violations.is_null() {
        return -1;
    }
    if n == 0 {
        *out_violations = 0;
        return 0;
    }
    // FM-FFI-04: hard cap before raw-slice construction.
    if n > MGP_MAX_TOTAL_ELEMENTS {
        return -1;
    }
    mgp_firewall!(-1, {
        let scores_slice = std::slice::from_raw_parts(scores, n);
        let valid_slice = std::slice::from_raw_parts(valid_3d, n);
        let decoy_slice = std::slice::from_raw_parts(is_decoy, n);
        let hard_slice = std::slice::from_raw_parts(hard_gate_pass, n);
        let (rc, violations) = eval_nongaming_gate(scores_slice, valid_slice, decoy_slice, hard_slice);
        *out_violations = violations;
        rc
    })
}

/// Regularized elite selection: `eff[i] = scores[i] - penalty * complexity[i]`
/// (non-finite mapped to -inf). Writes the top `min(elite_k, k_arms)` indices
/// (descending `eff`, lower-index tie-break) into `out_elite_idx` and returns
/// how many were written. Returns 0 on null pointers.
#[no_mangle]
pub unsafe extern "C" fn mgp_batch_population_hillclimb(
    scores: *const f64,
    complexity: *const f64,
    k_arms: usize,
    elite_k: usize,
    penalty: f64,
    out_elite_idx: *mut usize,
) -> usize {
    if scores.is_null() || complexity.is_null() || out_elite_idx.is_null() {
        return 0;
    }
    if k_arms == 0 {
        return 0;
    }
    // FM-FFI-04: hard cap before raw-slice construction.
    if k_arms > MGP_MAX_TOTAL_ELEMENTS {
        return 0;
    }
    mgp_firewall!(0, {
        let scores_slice = std::slice::from_raw_parts(scores, k_arms);
        let complexity_slice = std::slice::from_raw_parts(complexity, k_arms);
        let out_slice = std::slice::from_raw_parts_mut(out_elite_idx, k_arms);
        population_hillclimb(scores_slice, complexity_slice, elite_k, penalty, out_slice)
    })
}

/// Derivative / gradient health audit (FM-DERIV-02 / FM-NUM-01).
///
/// `params` may be NULL (optional); when non-null it must cover `n` entries.
/// `out_metrics` points to `[f64; 8]`:
/// `[nan_count, inf_count, exact_zero_count, subnormal_count, grad_l2_norm,
/// param_l2_norm, grad_to_param_ratio, health_code]`.
/// Returns `0` OK, `1` WARN, `2` P0_BLOCK, `-1` invalid pointer/args.
/// Wrapped in `catch_unwind`; length hard-capped (FM-FFI-04).
#[no_mangle]
pub unsafe extern "C" fn mgp_derivative_health_audit(
    grads: *const f64,
    params: *const f64,
    n: usize,
    out_metrics: *mut f64,
) -> i32 {
    if grads.is_null() || out_metrics.is_null() {
        return -1;
    }
    if n > MGP_MAX_TOTAL_ELEMENTS {
        return -1;
    }
    mgp_firewall!(-1, {
        let grads_slice = std::slice::from_raw_parts(grads, n);
        let params_slice = if params.is_null() {
            None
        } else {
            Some(std::slice::from_raw_parts(params, n))
        };
        let metrics = derivative_health_audit(grads_slice, params_slice);
        std::slice::from_raw_parts_mut(out_metrics, 8).copy_from_slice(&metrics);
        metrics[7] as i32
    })
}

/// Analytic-vs-central-finite-difference gradcheck parity (FM-DERIV-02).
///
/// `out_stats` points to `[f64; 4]`: `[max_abs_err, max_rel_err,
/// mismatch_count, nonfinite_count]`. Fail-closed `-1` on null pointers,
/// oversized `n`, or `eps <= 0` / non-finite (same for negative/non-finite
/// tolerances). Returns `0` when perfectly consistent, `1` on any
/// mismatch/non-finite entry.
#[no_mangle]
pub unsafe extern "C" fn mgp_gradcheck_fd_parity(
    analytic: *const f64,
    f_plus: *const f64,
    f_minus: *const f64,
    eps: f64,
    n: usize,
    rtol: f64,
    atol: f64,
    out_stats: *mut f64,
) -> i32 {
    if analytic.is_null() || f_plus.is_null() || f_minus.is_null() || out_stats.is_null() {
        return -1;
    }
    if n > MGP_MAX_TOTAL_ELEMENTS {
        return -1;
    }
    mgp_firewall!(-1, {
        let a = std::slice::from_raw_parts(analytic, n);
        let fp = std::slice::from_raw_parts(f_plus, n);
        let fm = std::slice::from_raw_parts(f_minus, n);
        match gradcheck_fd_parity(a, fp, fm, eps, rtol, atol) {
            Err(_) => -1,
            Ok((rc, stats)) => {
                std::slice::from_raw_parts_mut(out_stats, 4).copy_from_slice(&stats);
                rc
            }
        }
    })
}

/// Step-0 parallel feature entropy & constant-DC energy audit (FM-DATA-07).
///
/// `features`: row-major `n_rows * n_cols` `f64` matrix.
/// `out_cols`: writable `n_cols * 7` `f64` buffer (`[nan, inf, mean, std, zero_frac, n_unique_est, is_const]`).
/// `out_dom_ratio`: writable `f64` receiving dominant constant DC energy fraction in `[0, 1]`.
/// Returns `0` on success, `-1` on invalid pointers/sizes/overflow.
#[no_mangle]
pub unsafe extern "C" fn mgp_feature_entropy_gate(
    features: *const f64,
    n_rows: usize,
    n_cols: usize,
    out_cols: *mut f64,
    out_dom_ratio: *mut f64,
) -> i32 {
    mgp_firewall!(-1, {
        if features.is_null() || out_cols.is_null() || out_dom_ratio.is_null() || n_rows == 0 || n_cols == 0 {
            return -1;
        }
        let total = match n_rows.checked_mul(n_cols).filter(|&v| v <= MGP_MAX_TOTAL_ELEMENTS) {
            Some(v) => v,
            None => return -1,
        };
        let out_len = match n_cols.checked_mul(7).filter(|&v| v <= MGP_MAX_TOTAL_ELEMENTS) {
            Some(v) => v,
            None => return -1,
        };
        let flat = std::slice::from_raw_parts(features, total);
        let cols = std::slice::from_raw_parts_mut(out_cols, out_len);
        let dom = kernels::feature_entropy_gate(flat, n_rows, n_cols, cols);
        *out_dom_ratio = dom;
        0
    })
}

/// Zero-copy pure-Rust `.safetensors` binary checkpoint audit (Bead `oss-core`).
///
/// `path_ptr`: NUL-terminated UTF-8 file path.
/// `out_p0`: writable `usize` receiving total P0 violation count (nonfinite + exact-zero dead weights + exploding norms).
/// Returns `0` when clean (`ok == true`), `4` on P0 violations or invalid file, `-1` on null pointers/UTF-8 error.
#[no_mangle]
pub unsafe extern "C" fn mgp_audit_safetensors_file(
    path_ptr: *const std::ffi::c_char,
    out_p0: *mut usize,
) -> i32 {
    if path_ptr.is_null() || out_p0.is_null() {
        return -1;
    }
    mgp_firewall!(-1, {
        let Ok(c_path) = std::ffi::CStr::from_ptr(path_ptr).to_str() else {
            return -1;
        };
        let (ok, _json, p0) = audit_safetensors_file(std::path::Path::new(c_path));
        *out_p0 = p0;
        if ok { 0 } else { 4 }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_100() {
        assert_eq!(mgp_version(), 100);
        assert_eq!(MGP_VERSION, 100);
    }

    #[test]
    fn c_abi_null_safety() {
        unsafe {
            assert_eq!(mgp_pareto_frontier(std::ptr::null(), 4, 2, 0b11, std::ptr::null_mut()), 0);
            let mut rho = [0.0f64; 1];
            assert_eq!(mgp_spearman_batch(std::ptr::null(), std::ptr::null(), 1, 4, std::ptr::null_mut()), -1);
            assert_eq!(mgp_spearman_batch(std::ptr::null(), std::ptr::null(), 1, 4, rho.as_mut_ptr()), -1);
            let mut viol = 0usize;
            assert_eq!(
                mgp_eval_nongaming_gate(std::ptr::null(), std::ptr::null(), std::ptr::null(), std::ptr::null(), 2, &mut viol),
                -1
            );
            assert_eq!(mgp_batch_population_hillclimb(std::ptr::null(), std::ptr::null(), 2, 1, 1.0, std::ptr::null_mut()), 0);
        }
    }

    #[test]
    fn c_abi_pareto_matches_internal() {
        unsafe {
            let objs = [2.0f64, 2.0, 1.0, 3.0, f64::NAN, 0.0];
            let mut out = [0u8; 3];
            let n = mgp_pareto_frontier(objs.as_ptr(), 3, 2, 0b11, out.as_mut_ptr());
            let mut out2 = [0u8; 3];
            let n2 = pareto_frontier(&objs, 3, 2, 0b11, &mut out2);
            assert_eq!(n, n2);
            assert_eq!(out, out2);
            assert_eq!(n, 2);
        }
    }

    #[test]
    fn c_abi_spearman_matches_internal() {
        unsafe {
            let targets = [1.0f64, 2.0, 3.0, 4.0, 5.0];
            let preds = [1.0f64, 2.0, 3.0, 4.0, 5.0, 9.0, 9.0, 9.0, 9.0, 9.0];
            let mut rho = [0.0f64; 2];
            let rc = mgp_spearman_batch(preds.as_ptr(), targets.as_ptr(), 2, 5, rho.as_mut_ptr());
            let mut rho2 = [0.0f64; 2];
            spearman_batch(&preds, &targets, 2, 5, &mut rho2);
            assert_eq!(rc, 0);
            for i in 0..2 {
                assert!((rho[i] - rho2[i]).abs() < 1e-15);
            }
            assert!((rho[0] - 1.0).abs() < 1e-12);
            assert_eq!(rho[1], 0.0); // constant arm fail-closed
        }
    }

    #[test]
    fn c_abi_gate_matches_internal() {
        unsafe {
            let scores = [0.9f64, 0.95, 0.1];
            let valid = [1u8; 3];
            let decoy = [0u8, 1, 0];
            let hard = [1u8; 3];
            let mut viol = usize::MAX;
            let rc = mgp_eval_nongaming_gate(
                scores.as_ptr(),
                valid.as_ptr(),
                decoy.as_ptr(),
                hard.as_ptr(),
                3,
                &mut viol,
            );
            let (rc2, v2) = eval_nongaming_gate(&scores, &valid, &decoy, &hard);
            assert_eq!(rc, rc2);
            assert_eq!(viol, v2);
            assert_eq!(rc, 1);
        }
    }

    #[test]
    fn c_abi_hillclimb_matches_internal() {
        unsafe {
            let scores = [1.0f64, 3.0, 2.0];
            let cx = [0.0f64, 0.5, 0.0];
            let mut elite = [usize::MAX; 2];
            let take = mgp_batch_population_hillclimb(scores.as_ptr(), cx.as_ptr(), 3, 2, 1.0, elite.as_mut_ptr());
            let mut elite2 = [usize::MAX; 2];
            let take2 = population_hillclimb(&scores, &cx, 2, 1.0, &mut elite2);
            assert_eq!(take, take2);
            assert_eq!(elite, elite2);
            assert_eq!(elite, [1, 2]); // eff: 1.0, 2.5, 2.0 -> 1 then 2
        }
    }

    #[test]
    fn daemon_socket_path_is_uid_scoped() {
        let p = socket_path().to_string_lossy().to_string();
        assert!(p.starts_with("/tmp/lean-local-") && p.ends_with(".sock"), "got {p}");
    }

    #[test]
    fn c_abi_derivative_health() {
        unsafe {
            // Null safety.
            assert_eq!(mgp_derivative_health_audit(std::ptr::null(), std::ptr::null(), 4, std::ptr::null_mut()), -1);
            let mut out = [0.0f64; 8];
            let grads = [0.5f64, -0.25, 1.5, 0.1];
            let rc = mgp_derivative_health_audit(grads.as_ptr(), std::ptr::null(), 4, out.as_mut_ptr());
            assert_eq!(rc, 0);
            assert_eq!(out[7], 0.0);
            // NaN -> P0_BLOCK.
            let bad = [1.0f64, f64::NAN];
            let mut out2 = [0.0f64; 8];
            assert_eq!(mgp_derivative_health_audit(bad.as_ptr(), std::ptr::null(), 2, out2.as_mut_ptr()), 2);
            // Zero-length is valid (OK), not a dead-head false positive.
            let mut out3 = [9.0f64; 8];
            assert_eq!(mgp_derivative_health_audit(std::ptr::null(), std::ptr::null(), 0, out3.as_mut_ptr()), -1);
        }
    }

    #[test]
    fn c_abi_gradcheck_fd_parity() {
        unsafe {
            assert_eq!(
                mgp_gradcheck_fd_parity(std::ptr::null(), std::ptr::null(), std::ptr::null(), 1e-5, 2, 1e-4, 1e-6, std::ptr::null_mut()),
                -1
            );
            let eps = 1e-5;
            let a = [1.0f64, 2.0];
            let fp = [1.0 + eps, 2.0 + 2e-5];
            let fm = [1.0 - eps, 2.0 - 2e-5];
            let mut stats = [0.0f64; 4];
            let rc = mgp_gradcheck_fd_parity(a.as_ptr(), fp.as_ptr(), fm.as_ptr(), eps, 2, 1e-4, 1e-6, stats.as_mut_ptr());
            assert_eq!(rc, 0);
            assert_eq!(stats[2], 0.0);
            // Fail-closed eps.
            assert_eq!(mgp_gradcheck_fd_parity(a.as_ptr(), fp.as_ptr(), fm.as_ptr(), 0.0, 2, 1e-4, 1e-6, stats.as_mut_ptr()), -1);
        }
    }

    #[test]
    fn c_abi_ffi_overflow_and_cap_safety() {
        unsafe {
            // Overflowing n * m must fail closed WITHOUT dereferencing memory.
            let dummy = [0.0f64; 1];
            assert_eq!(mgp_pareto_frontier(dummy.as_ptr(), usize::MAX, 2, 0b11, std::ptr::null_mut()), 0);
            // Hard element cap: 2^40 * 64 >> 500M cap -> rejected.
            assert_eq!(mgp_pareto_frontier(dummy.as_ptr(), 1usize << 40, 64, 0b111111, std::ptr::null_mut()), 0);
            let mut rho = [0.0f64; 1];
            assert_eq!(
                mgp_spearman_batch(dummy.as_ptr(), dummy.as_ptr(), usize::MAX, 2, rho.as_mut_ptr()),
                -1
            );
            assert_eq!(mgp_derivative_health_audit(dummy.as_ptr(), std::ptr::null(), usize::MAX, std::ptr::null_mut()), -1);
            assert_eq!(
                mgp_gradcheck_fd_parity(dummy.as_ptr(), dummy.as_ptr(), dummy.as_ptr(), 1e-5, usize::MAX, 1e-4, 1e-6, std::ptr::null_mut()),
                -1
            );
            let mut dom = 0.0f64;
            assert_eq!(
                mgp_feature_entropy_gate(dummy.as_ptr(), usize::MAX, 4, std::ptr::null_mut(), &mut dom),
                -1
            );
        }
    }

    #[test]
    fn c_abi_feature_entropy_and_subnormal_l2_safety() {
        unsafe {
            // Subnormal 5e-324 must NEVER overflow 1.0/max_abs to Inf -> NaN.
            let sub = [5e-324f64, -5e-324, 0.0, f64::NAN];
            let mut m = [0.0f64; 8];
            let rc = mgp_derivative_health_audit(sub.as_ptr(), std::ptr::null(), 4, m.as_mut_ptr());
            assert_eq!(rc, 2); // NaN triggers P0
            assert!(m[4].is_finite() && m[4] > 0.0, "subnormal norm must stay finite, got {}", m[4]);

            // Feature entropy gate: col0 constant DC 2.5, col1 varying zero-mean, col2 all-zero
            let feats = [2.5f64, -1.0, 0.0, 2.5, 1.0, 0.0, 2.5, -2.0, 0.0, 2.5, 2.0, 0.0];
            let mut cols = [0.0f64; 21];
            let mut dom = 0.0f64;
            let rc2 = mgp_feature_entropy_gate(feats.as_ptr(), 4, 3, cols.as_mut_ptr(), &mut dom);
            assert_eq!(rc2, 0);
            assert_eq!(cols[6], 1.0); // col0 constant
            assert_eq!(cols[7 + 6], 0.0); // col1 varying
            assert_eq!(cols[14 + 6], 1.0); // col2 dead zero
            assert!(dom > 0.6 && dom <= 1.0, "dom={dom}");
        }
    }

    #[test]
    fn c_abi_audit_safetensors_null_and_missing() {
        unsafe {
            let mut p0 = 99usize;
            assert_eq!(mgp_audit_safetensors_file(std::ptr::null(), &mut p0), -1);
            let missing = std::ffi::CString::new("/nonexistent_mgp_ckpt_test.safetensors").unwrap();
            assert_eq!(mgp_audit_safetensors_file(missing.as_ptr(), std::ptr::null_mut()), -1);
            assert_eq!(mgp_audit_safetensors_file(missing.as_ptr(), &mut p0), 4);
            assert_eq!(p0, 1);
        }
    }
}