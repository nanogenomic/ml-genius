// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! Zero-GIL scoped-thread parallel helpers (std-only, no Rayon needed).
//!
//! Mirrors the `ferrotorch_sm120_rs` house style: work is chunked over
//! `std::thread::scope` using `available_parallelism()` as the default budget,
//! optionally narrowed by `ML_GENIUS_THREADS` / `RAYON_NUM_THREADS` (and the
//! in-process override used by the CLI `--workers` flag), and always capped at
//! 16 threads so we never oversubscribe the warm Lean daemon workers.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Hard cap on scoped worker threads (OMP oversubscription guard; FM-PAR-03).
pub const HARD_THREAD_CAP: usize = 16;

static THREAD_BUDGET_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Nesting depth of `par_for`/`par_map` on this thread. Any nested
    /// parallel region executes serially (FM-PAR-03: nested-parallelism
    /// thread explosion / deadlock prevention).
    static PAR_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// RAII guard: `PAR_DEPTH` always decrements on drop, even across a panic.
struct DepthGuard;

impl DepthGuard {
    fn enter() -> Self {
        PAR_DEPTH.with(|d| d.set(d.get().saturating_add(1)));
        DepthGuard
    }
}

impl Drop for DepthGuard {
    fn drop(&mut self) {
        PAR_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// True when the calling thread is already inside a parallel region
/// (nested `par_for`/`par_map` must then run serially).
pub fn in_parallel_region() -> bool {
    PAR_DEPTH.with(|d| d.get() > 0)
}

/// Pure, testable thread-budget resolution (FM-PAR-03).
///
/// Precedence: positive in-process override -> positive env value ->
/// `available_parallelism()`. `ovr == 0` / `env_n == None|Some(0)` mean "no
/// override" (never clamped to 1). The result is always within
/// `[1, hard_cap.max(1)]`.
pub fn resolve_thread_budget(ovr: usize, env_n: Option<usize>, avail: usize, hard_cap: usize) -> usize {
    let cap = hard_cap.max(1);
    let base = if ovr > 0 {
        Some(ovr)
    } else {
        env_n.filter(|&v| v > 0)
    }
    .unwrap_or_else(|| avail.max(1));
    base.clamp(1, cap)
}

/// In-process override (used by the CLI `--workers N` flag). 0 = no override.
pub fn override_budget(n: usize) {
    THREAD_BUDGET_OVERRIDE.store(n, Ordering::Relaxed);
}

/// Effective thread budget: override -> `ML_GENIUS_THREADS` -> `RAYON_NUM_THREADS`
/// -> `available_parallelism()`, clamped into `[1, HARD_THREAD_CAP]`.
pub fn thread_budget() -> usize {
    let ovr = THREAD_BUDGET_OVERRIDE.load(Ordering::Relaxed);
    let from_env = std::env::var("ML_GENIUS_THREADS")
        .ok()
        .or_else(|| std::env::var("RAYON_NUM_THREADS").ok())
        .and_then(|v| v.trim().parse::<usize>().ok());
    let avail = std::thread::available_parallelism()
        .map(|t| t.get())
        .unwrap_or(1);
    resolve_thread_budget(ovr, from_env, avail, HARD_THREAD_CAP)
}

/// Run `f(idx)` for `idx` in `[0, n)`, split across scoped threads.
/// Falls back to a serial loop for tiny workloads (chunks of `min_chunk`).
pub fn par_for<F>(n: usize, min_chunk: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if n == 0 {
        return;
    }
    let min_chunk = min_chunk.max(1);
    let nested = in_parallel_region();
    let t = thread_budget().min(n.div_ceil(min_chunk)).max(1);
    if nested || t <= 1 {
        let _guard = DepthGuard::enter();
        for i in 0..n {
            f(i);
        }
        return;
    }
    let chunk = n.div_ceil(t);
    let f = &f;
    let _guard = DepthGuard::enter();
    std::thread::scope(|s| {
        for base in (0..n).step_by(chunk) {
            let end = (base + chunk).min(n);
            s.spawn(move || {
                let _wguard = DepthGuard::enter();
                for i in base..end {
                    f(i);
                }
            });
        }
    });
}

/// Map `f(idx)` over `[0, n)` in parallel chunks, preserving index order.
/// Used where each element produces an owned result (no shared mutable state
/// in the hot loop); chunks are merged back in deterministic order.
pub fn par_map<T, F>(n: usize, min_chunk: usize, f: F) -> Vec<T>
where
    T: Send + Default,
    F: Fn(usize) -> T + Sync,
{
    let mut out: Vec<T> = (0..n).map(|_| T::default()).collect();
    if n == 0 {
        return out;
    }
    let min_chunk = min_chunk.max(1);
    let nested = in_parallel_region();
    let t = thread_budget().min(n.div_ceil(min_chunk)).max(1);
    if nested || t <= 1 {
        let _guard = DepthGuard::enter();
        for i in 0..n {
            out[i] = f(i);
        }
        return out;
    }
    let chunk = n.div_ceil(t);
    let f = &f;
    let _guard = DepthGuard::enter();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(t);
        for base in (0..n).step_by(chunk) {
            let end = (base + chunk).min(n);
            handles.push(s.spawn(move || {
                let _wguard = DepthGuard::enter();
                let mut local = Vec::with_capacity(end - base);
                for i in base..end {
                    local.push(f(i));
                }
                (base, local)
            }));
        }
        for h in handles {
            if let Ok((base, local)) = h.join() {
                for (j, v) in local.into_iter().enumerate() {
                    out[base + j] = v;
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_for_covers_all_indices() {
        let counter = std::sync::atomic::AtomicUsize::new(0);
        par_for(1000, 7, |i| {
            counter.fetch_add(i, Ordering::Relaxed);
        });
        let expect: usize = (0..1000).sum();
        assert_eq!(counter.load(Ordering::Relaxed), expect);
    }

    #[test]
    fn par_map_preserves_order() {
        let v = par_map(500, 13, |i| (i * 37) % 101);
        assert_eq!(v.len(), 500);
        for (i, x) in v.iter().enumerate() {
            assert_eq!(*x, (i * 37) % 101);
        }
    }

    #[test]
    fn budget_is_capped_at_16() {
        override_budget(10_000);
        assert!(thread_budget() <= 16);
        override_budget(0);
    }

    #[test]
    fn resolve_thread_budget_edge_cases() {
        // ovr = 0 means "no override": falls through to avail, never clamped to 1.
        assert_eq!(resolve_thread_budget(0, None, 8, 16), 8);
        assert_eq!(resolve_thread_budget(1, None, 8, 16), 1);
        assert_eq!(resolve_thread_budget(usize::MAX, None, 8, 16), 16);
        assert_eq!(resolve_thread_budget(0, Some(0), 8, 16), 8); // Some(0) ignored
        assert_eq!(resolve_thread_budget(0, Some(999), 8, 16), 16); // env over cap
        assert_eq!(resolve_thread_budget(3, Some(999), 8, 16), 3); // override beats env
        assert_eq!(resolve_thread_budget(0, Some(2), 8, 16), 2);
        assert_eq!(resolve_thread_budget(0, None, 0, 16), 1); // avail floored at 1
        assert_eq!(resolve_thread_budget(0, None, 4, 0), 1); // hard cap floored at 1
        assert_eq!(resolve_thread_budget(5, None, 4, 3), 3);
    }

    #[test]
    fn nested_par_for_serializes_without_deadlock() {
        // Inner par_for must detect PAR_DEPTH > 0 and run serially: no thread
        // explosion, no deadlock, exact coverage.
        let counter = std::sync::atomic::AtomicUsize::new(0);
        let inner_runs = std::sync::atomic::AtomicUsize::new(0);
        par_for(4, 1, |i| {
            counter.fetch_add(1, Ordering::Relaxed);
            inner_runs.fetch_add(1, Ordering::Relaxed);
            par_for(100, 1, |j| {
                counter.fetch_add(i, Ordering::Relaxed);
                let _ = j;
            });
        });
        assert_eq!(inner_runs.load(Ordering::Relaxed), 4);
        let expect: usize = (0..4).map(|i| 1 + 100 * i).sum();
        assert_eq!(counter.load(Ordering::Relaxed), expect);
        // Depth fully restored after completion.
        assert!(!in_parallel_region());
    }

    #[test]
    fn depth_guard_restores_after_panic() {
        let result = std::panic::catch_unwind(|| {
            par_for(4, 1, |_i| {
                panic!("boom");
            });
        });
        assert!(result.is_err());
        // Outer region completed (panic propagated through scope); depth clean.
        assert!(!in_parallel_region());
    }
}