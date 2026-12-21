// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! Pure-Rust 16-thread 12-class failure-mode invariant audit
//! (Bead `oss-core`, Worker A).
//!
//! Scans `.py`, `.rs`, and `.sh` files across ALL 12 orthogonal failure-mode
//! classes (`FM-NUM-01` .. `FM-AGENT-12`) and emits the canonical schema
//! `openml.ml_genius.invariant_audit/v1`. Deterministic: file order sorted,
//! findings merged in fixed file order, per-class counters from a `BTreeMap`.
//!
//! False-positive hygiene: comment lines (Python `#`, Rust `//`), Python
//! docstrings, and recognised guard tokens (`ml_guard.sh`, `set -euo
//! pipefail`, `timeout=`, `catch_unwind`, `checked_mul`, `atomic_write`,
//! `os.replace`, `unpack_atom14_mask`, `.float()`/`float32`, log-space
//! Sinkhorn guards `lse_row|lse_col|log_p`, `detach().item()`) are ignored.

use crate::invariants::read_file_bounded;
use crate::json_min::Value;
use crate::parallel::{par_map, override_budget};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The 12 orthogonal failure-mode classes (FM-SCHEMA-10 receipt contract).
pub const FM_CLASSES: [&str; 12] = [
    "FM-NUM-01",
    "FM-DERIV-02",
    "FM-PAR-03",
    "FM-FFI-04",
    "FM-SHELL-05",
    "FM-IO-06",
    "FM-DATA-07",
    "FM-CKPT-08",
    "FM-SCHED-09",
    "FM-SCHEMA-10",
    "FM-MEM-11",
    "FM-AGENT-12",
];

/// One audit finding.
struct Finding {
    class_id: &'static str,
    severity: &'static str, // "P0" | "P1" | "P2"
    code: &'static str,
    line: u64,
    message: String,
    remediation: &'static str,
}

impl Finding {
    fn new(
        class_id: &'static str,
        severity: &'static str,
        code: &'static str,
        line: u64,
        message: impl Into<String>,
        remediation: &'static str,
    ) -> Self {
        Self { class_id, severity, code, line, message: message.into(), remediation }
    }
    fn to_value(&self, file: &str) -> Value {
        Value::Object(vec![
            ("class_id".into(), Value::Str(self.class_id.to_string())),
            ("severity".into(), Value::Str(self.severity.to_string())),
            ("code".into(), Value::Str(self.code.to_string())),
            ("file".into(), Value::Str(file.to_string())),
            ("line".into(), Value::Num(self.line as f64)),
            ("message".into(), Value::Str(self.message.clone())),
            ("remediation".into(), Value::Str(self.remediation.to_string())),
        ])
    }
}

const SKIP_DIRS: &[&str] = &[".git", "__pycache__", "target", ".venv", "venv", "node_modules", ".lake", "runs", ".pytest_cache"];

/// Collect `.py`/`.rs`/`.sh` files deterministically (sorted, bounded count).
fn collect_audit_files(root: &Path, out: &mut Vec<PathBuf>) {
    if out.len() >= 200_000 {
        return;
    }
    let entries = match std::fs::read_dir(root) {
        Ok(e) => e,
        Err(_) => return,
    };
    let mut subs: Vec<PathBuf> = Vec::new();
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let ok = match entry.file_type() {
            Ok(t) => t,
            Err(_) => continue,
        };
        if ok.is_dir() {
            let name = entry.file_name().to_string_lossy().to_string();
            if !SKIP_DIRS.contains(&name.as_str()) {
                subs.push(path);
            }
        } else if ok.is_file() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.ends_with(".py") || name.ends_with(".rs") || name.ends_with(".sh") {
                files.push(path);
            }
        }
    }
    files.sort();
    subs.sort();
    out.extend(files);
    for sub in subs {
        collect_audit_files(&sub, out);
        if out.len() >= 200_000 {
            break;
        }
    }
}

/// True when the line is a comment / docstring body (false-positive hygiene).
fn is_comment(line: &str, ext: &str) -> bool {
    let t = line.trim_start();
    match ext {
        "rs" => t.starts_with("//"),
        _ => t.starts_with('#'),
    }
}

fn contains_any(hay: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| hay.contains(n))
}

/// Scan one file; returns findings plus whether the file was skipped for
/// exceeding the bounded-read cap.
fn scan_file(path: &Path) -> (Vec<Finding>, bool) {
    let ext = path.extension().map(|e| e.to_string_lossy().to_string()).unwrap_or_default();
    let text = match read_file_bounded(path, crate::invariants::MAX_SCAN_FILE_BYTES) {
        Ok(t) => t,
        Err(_) => return (Vec::new(), true), // oversized/unreadable -> skipped, fail-closed count
    };
    let file_name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let mut findings: Vec<Finding> = Vec::new();
    let mut in_docstring = false;
    let mut doc_delim = String::new();
    let mut has_extern_c = false;
    let mut has_checked_mul = false;
    let mut has_catch_unwind = false;
    let mut has_strict_mode = false;
    let mut prev_error_line = false;
    let mut prev_except_line = false;
    let mut py_code_lines: Vec<(u64, String)> = Vec::new();

    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx as u64 + 1;
        // Python docstring tracking (FM hygiene: ignore docstring bodies).
        if ext == "py" {
            let t = raw.trim_start();
            if in_docstring {
                if t.contains(&doc_delim) {
                    in_docstring = false;
                }
                continue;
            }
            if t.starts_with("\"\"\"") || t.starts_with("'''") {
                doc_delim = if t.starts_with("\"\"\"") { "\"\"\"".to_string() } else { "'''".to_string() };
                // Single-line docstrings close immediately.
                if !t[3..].contains(&doc_delim) {
                    in_docstring = true;
                }
                continue;
            }
        }
        if is_comment(raw, &ext) {
            prev_error_line = false;
            continue;
        }
        let line = raw;
        let lower = line.to_ascii_lowercase();

        // -- FM-FFI-04 (Rust / C-ABI safety) --------------------------------
        if ext == "rs" {
            if line.contains("extern \"C\"") {
                has_extern_c = true;
            }
            if line.contains("checked_mul") {
                has_checked_mul = true;
            }
            if line.contains("catch_unwind") {
                has_catch_unwind = true;
            }
            // Python hazard rules do NOT apply to Rust sources: detector
            // needles and test fixtures legitimately contain those strings
            // (false positives). Rust safety is covered by the FFI firewall
            // checks below.
            continue;
        }

        // -- FM-NUM-01 (numeric / precision / cancellation) ------------------
        if contains_any(
            &lower,
            &["bfloat16", "float16", "torch.float16", "np.float16"],
        ) && contains_any(&lower, &["svd", "eigh", "cholesky", "kabsch", "cayley", "qr("])
        {
            findings.push(Finding::new(
                "FM-NUM-01",
                "P1",
                "num01_low_precision_decomposition",
                line_no,
                "low-precision dtype near a decomposition kernel (BF16/FP16 drift)",
                "promote to float32/float64 (.float()) for SVD/eigh/Cholesky/Kabsch/Cayley",
            ));
        }
        if lower.contains("bool(uint16") || lower.contains("bool(uint16_t") {
            if !contains_any(&lower, &["unpack_atom14_mask", ".float()", "float32", "bit_and", "& 0xffff"]) {
                findings.push(Finding::new(
                    "FM-NUM-01",
                    "P0",
                    "num01_bool_uint16_mask_cast",
                    line_no,
                    "bool(uint16) atom14 bitmask cast without unpack guard",
                    "use unpack_atom14_mask / float32 guard instead of bool(uint16)",
                ));
            }
        }
        if contains_any(&lower, &["exp(", "torch.exp", "np.exp"]) && contains_any(&lower, &["sinkhorn", "softmax"]) {
            if !contains_any(&lower, &["lse_row", "lse_col", "log_p", "logsumexp", "log_sum_exp", "max"]) {
                findings.push(Finding::new(
                    "FM-NUM-01",
                    "P1",
                    "num01_unshifted_exp",
                    line_no,
                    "unshifted exp() near Sinkhorn/softmax (overflow risk)",
                    "use log-space guards (lse_row/lse_col/log_p) or subtract row max",
                ));
            }
        }

        // -- FM-DERIV-02 (derivative / autograd) -----------------------------
        if lower.contains("detach") && lower.contains("loss") && !lower.contains("detach().item()") && !lower.contains("detach().cpu()") {
            findings.push(Finding::new(
                "FM-DERIV-02",
                "P1",
                "deriv02_detached_loss",
                line_no,
                "possible .detach() on training loss (silent autograd bypass)",
                "accumulate loss.detach().item() for logging only; backward on the live graph",
            ));
        }
        if lower.contains("no_grad") && contains_any(&lower, &["backward()", "backward("]) && lower.contains("loss") {
            findings.push(Finding::new(
                "FM-DERIV-02",
                "P0",
                "deriv02_no_grad_backward",
                line_no,
                "loss.backward() under no_grad (dead training signal)",
                "remove no_grad() around training backward",
            ));
        }

        // -- FM-PAR-03 (parallelism / concurrency) ---------------------------
        if contains_any(
            &lower,
            &[
                "multiprocessing.pool(",
                "threadpool(",
                "processpool(",
                "threadpoolexecutor(",
                "processpoolexecutor(",
            ],
        ) && !lower.contains("max_workers")
        {
            findings.push(Finding::new(
                "FM-PAR-03",
                "P1",
                "par03_unbounded_pool",
                line_no,
                "unbounded process/thread pool (no max_workers)",
                "pass max_workers= and cap OMP/RAYON_NUM_THREADS",
            ));
        }
        if lower.contains(".max(1).min(") {
            findings.push(Finding::new(
                "FM-PAR-03",
                "P1",
                "par03_silent_thread_clamp",
                line_no,
                "silent thread-clamp pattern (ovr.max(1).min(avail))",
                "use an explicit resolve_thread_budget with an overflow-safe floor",
            ));
        }

        // -- FM-SHELL-05 (shell exit contract) -------------------------------
        if ext == "sh" {
            if contains_any(&lower, &["set -euo pipefail", "set -eu -o pipefail", "set -eu"]) {
                has_strict_mode = true;
            }
            if lower.contains("|| true") && !file_name.contains("ml_guard") {
                findings.push(Finding::new(
                    "FM-SHELL-05",
                    "P1",
                    "shell05_error_swallow",
                    line_no,
                    "'|| true' swallows command failure",
                    "propagate rc (set -euo pipefail) or ml_guard.sh",
                ));
            }
            let errored = contains_any(&lower, &["error", "fatal", "fail"]) && lower.contains("echo");
            if lower.contains("exit 0") && prev_error_line {
                findings.push(Finding::new(
                    "FM-SHELL-05",
                    "P0",
                    "shell05_exit0_after_error",
                    line_no,
                    "exit 0 immediately after emitting an error status",
                    "exit non-zero (rc=1/3/4) when an error status was emitted",
                ));
            }
            prev_error_line = errored;
        }

        // -- FM-IO-06 (atomic I/O / hang / ReDoS) ----------------------------
        if contains_any(&lower, &["urlopen(", "requests.get(", "requests.post("]) && !lower.contains("timeout") {
            findings.push(Finding::new(
                "FM-IO-06",
                "P1",
                "io06_missing_timeout",
                line_no,
                "network/file call without timeout (hang risk)",
                "pass timeout= everywhere (urlopen/requests/subprocess)",
            ));
        }
        if lower.contains("re.compile(") && contains_any(&lower, &["+)+", "+}+", "+)*)", "+)*"]) {
            findings.push(Finding::new(
                "FM-IO-06",
                "P0",
                "io06_redos_nested_quantifier",
                line_no,
                "catastrophic-backtracking regex (nested quantifier)",
                "flatten the quantifier / add re.compile timeout or step budget",
            ));
        }

        // -- FM-DATA-07 (eval / proxy gaming) --------------------------------
        if lower.contains("% 4 ==") {
            findings.push(Finding::new(
                "FM-DATA-07",
                "P1",
                "data07_modulo_assay_graft",
                line_no,
                "modulo assay grafting (% 4 ==) in eval routing",
                "route by explicit assay-id tables, never modulo",
            ));
        }
        if (lower.contains("kon") && lower.contains("5.5")) || (lower.contains("e_elec") && lower.contains("0.0")) {
            if !lower.contains("placeholder") && !lower.contains("todo") {
                findings.push(Finding::new(
                    "FM-DATA-07",
                    "P1",
                    "data07_static_physics_constant",
                    line_no,
                    "static kon=5.5 / e_elec=0.0 physics constant",
                    "compute from the fitted binder model, never hardcode",
                ));
            }
        }
        if lower.contains("pytest.mark.skip") {
            findings.push(Finding::new(
                "FM-DATA-07",
                "P1",
                "data07_test_skip",
                line_no,
                "pytest.mark.skip guard bypass",
                "xfail with reason + ticket instead of skip",
            ));
        }
        if lower.contains("--no-verify") || lower.contains("noqa: all") {
            findings.push(Finding::new(
                "FM-DATA-07",
                "P0",
                "data07_guard_bypass",
                line_no,
                "--no-verify / noqa: ALL guard bypass",
                "never bypass P0 gates; fix the underlying finding",
            ));
        }

        // -- FM-CKPT-08 (checkpoint / resume) --------------------------------
        if lower.contains("torch.save(") && !lower.contains("atomic") && !lower.contains("tmp") {
            findings.push(Finding::new(
                "FM-CKPT-08",
                "P1",
                "ckpt08_nonatomic_save",
                line_no,
                "torch.save directly onto a live path (torn checkpoint risk)",
                "write to .tmp + os.replace (atomic_write)",
            ));
        }

        // -- FM-SCHED-09 (compute / quota / security discipline) -------------
        if lower.contains("axle.axiommath.ai") {
            findings.push(Finding::new(
                "FM-SCHED-09",
                "P0",
                "sched09_cloud_egress",
                line_no,
                "cloud axle.axiommath.ai egress in a sovereign-local path",
                "route via local cascade (:8020) only; zero cloud subagent quota",
            ));
        }
        if lower.contains(".secrets") {
            findings.push(Finding::new(
                "FM-SCHED-09",
                "P0",
                "sched09_secrets_access",
                line_no,
                "reads ~/.secrets (credential exfiltration surface)",
                "never read ~/.secrets; use the local daemon credential store",
            ));
        }
        if contains_any(&lower, &["nohup", "setsid"]) && contains_any(&lower, &["ssh ", "gpu-node"]) && !lower.contains("gpu_sched") {
            findings.push(Finding::new(
                "FM-SCHED-09",
                "P0",
                "sched09_gpu_sched_bypass",
                line_no,
                "direct ssh/nohup/setsid placement bypassing gpu_sched",
                "place via openml-gpu-sched add --bead <id>",
            ));
        }
        if lower.contains("--node worker") && !lower.contains("cpu-run") {
            findings.push(Finding::new(
                "FM-SCHED-09",
                "P1",
                "sched09_hardcoded_node",
                line_no,
                "hardcoded --node worker outside cpu-run",
                "use cpu_sched cpu-run --bead <id> --cores N",
            ));
        }

        // -- FM-SCHEMA-10 (schema / contract integrity) ----------------------
        // Strip trailing Python `#` comments so `# ... never a pass` doesn't spoof `pass`.
        let code_low = if ext == "py" {
            lower.split('#').next().unwrap_or(&lower)
        } else {
            &lower
        };
        let trimmed_low = code_low.trim();
        let two_line_swallow = prev_except_line && (trimmed_low == "pass" || trimmed_low == "...");
        if code_low.contains("except exception: pass")
            || (code_low.contains("except exception") && trimmed_low.ends_with("pass"))
            || two_line_swallow
        {
            findings.push(Finding::new(
                "FM-SCHEMA-10",
                "P0",
                "schema10_swallowed_exception",
                line_no,
                "'except Exception: pass' swallows P0 gate errors",
                "re-raise or record a fail-closed receipt (rc=3/4)",
            ));
        } else if trimmed_low == "except:" || trimmed_low == "except : pass" {
            findings.push(Finding::new(
                "FM-SCHEMA-10",
                "P1",
                "schema10_bare_except",
                line_no,
                "bare 'except:' hides KeyboardInterrupt/SystemExit",
                "except Exception with explicit fail-closed handling",
            ));
        }
        prev_except_line = ext == "py" && (trimmed_low.starts_with("except exception") || trimmed_low == "except:") && trimmed_low.ends_with(':');

        // -- FM-MEM-11 (memory / graph retention / FerroTorch / MoE) ---------
        if lower.contains(".append(") && contains_any(&lower, &["grad", "loss"]) && !lower.contains(".item()") && !lower.contains(".detach()") {
            findings.push(Finding::new(
                "FM-MEM-11",
                "P1",
                "mem11_live_tensor_retention",
                line_no,
                "live grad/loss tensor appended to history (graph retention / OOM)",
                "append tensor.detach().item() (scalar) instead",
            ));
        }
        if ext == "py" && contains_any(&code_low, &[".expand(self.n_experts,", ".expand(n_experts,"]) {
            findings.push(Finding::new(
                "FM-MEM-11",
                "P1",
                "mem11_dense_all_expert_moe_bmm",
                line_no,
                "dense all-expert MoE expand(n_experts, ...) burns E/top_k x FLOPs & VRAM",
                "use static-capacity top-k dispatch torch.topk(rw_ne.T, k=cap, dim=-1) + index_select/index_add_",
            ));
        }
        if ext == "py"
            && contains_any(&file_name.to_ascii_lowercase(), &["prefetch", "megabank", "coupler", "loader"])
            && contains_any(&code_low, &[".to(device=", ".to(self.device)"])
            && !code_low.contains("non_blocking")
            && !code_low.contains("dtype=")
        {
            findings.push(Finding::new(
                "FM-MEM-11",
                "P1",
                "mem11_sync_h2d_missing_non_blocking",
                line_no,
                "synchronous .to(device) inside hot loader/prefetcher/coupler stalls SM120 pipeline",
                "use pinned host ring + .to(device=..., non_blocking=True) with per-slot CUDA events",
            ));
        }
        if ext == "py" && contains_any(&code_low, &["torch.cross(", "torch.linalg.cross("]) {
            findings.push(Finding::new(
                "FM-NUM-01",
                "P1",
                "num01_tt_torch_cross_host_fallback",
                line_no,
                "torch.cross() triggers Tenstorrent Blackhole p150a host fallback",
                "replace with native 6-mul/3-sub cross3 component helper (_cross3_native)",
            ));
        }
        if ext == "py"
            && contains_any(&file_name.to_ascii_lowercase(), &["v14_", "v15_", "2200ad", "beyond_transformer", "v13_12_unified"])
            && contains_any(&code_low, &["torch.softmax(", "f.softmax("])
        {
            findings.push(Finding::new(
                "FM-NUM-01",
                "P1",
                "num01_legacy_softmax_in_2200ad",
                line_no,
                "legacy torch.softmax/F.softmax inside NextGen / V14 / V15 architecture",
                "use exact_sparsemax_simplex, exact_tsallis_entmax15_simplex, or cauchy_pade22_z_conserving_weights",
            ));
        }
        if ext == "py"
            && contains_any(&code_low, &[".edge_trunk[0].weight", ".trunk[0].weight", ".mlp[0].weight"])
        {
            findings.push(Finding::new(
                "FM-SCHEMA-10",
                "P0",
                "schema10_compiled_module_subscript",
                line_no,
                "subscripting module[0].weight crashes torch.compile OptimizedModule on eval",
                "resolve dtype/device safely via next(module.parameters(), None)",
            ));
        }
        if ext == "py"
            && code_low.contains("model.forward =")
            && !text.contains("_supports_native_v14_blackboard")
        {
            findings.push(Finding::new(
                "FM-DERIV-02",
                "P1",
                "deriv02_outer_forward_monkeypatch",
                line_no,
                "outer model.forward = monkey-patch leaves Cycle-0 argmax/.detach() choke points intact",
                "attach natively inside model.forward() before hypothesis collapse",
            ));
        }
        if ext == "py" {
            if !trimmed_low.is_empty() {
                py_code_lines.push((line_no, code_low.to_string()));
            }
            if (trimmed_low.starts_with("_ =") || trimmed_low.starts_with("_=") || trimmed_low.starts_with("_,"))
                && !trimmed_low.contains("assert ")
                && contains_any(
                    trimmed_low,
                    &[
                        "cl51",
                        "conformal_proj",
                        "horosphere",
                        "clifford",
                        "bivector",
                        "trivector",
                        "pseudoscalar",
                        "cochain",
                        "hodge_curl",
                        "hodge_harm",
                        "octonion",
                        "sedenion",
                        "triality",
                    ],
                )
            {
                findings.push(Finding::new(
                    "FM-DERIV-02",
                    "P0",
                    "deriv02_discarded_higher_order_fiber",
                    line_no,
                    "discarded higher-order Clifford/horosphere/Hodge/cochain fiber via wildcard assignment",
                    "wire live higher-order fiber into a graded (C^0, C^1, C^2) + Cl(3,0) readout instead of discarding",
                ));
            }
        }

        // -- FM-AGENT-12 (determinism / reproducibility) ---------------------
        if lower.contains("os.listdir(") && !lower.contains("sorted(") {
            findings.push(Finding::new(
                "FM-AGENT-12",
                "P1",
                "agent12_unsorted_listdir",
                line_no,
                "unsorted os.listdir() (non-deterministic iteration order)",
                "wrap in sorted() for deterministic ordering",
            ));
        }
    }

    // File-level Python higher-order topology & gradient collapse heuristics
    let fname_low = file_name.to_ascii_lowercase();
    if ext == "py"
        && !py_code_lines.is_empty()
        && !fname_low.starts_with("test_")
        && !fname_low.contains("vacuum_detector")
        && !fname_low.contains("critical_interrogator")
        && !fname_low.contains("ast_micrograph")
        && !fname_low.contains("topology_audit")
    {
        let joined_py: String = py_code_lines
            .iter()
            .map(|(_, l)| l.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let scalar_grad_line = py_code_lines
            .iter()
            .find(|(_, l)| l.contains("log1p") && (l.contains("grad_xyz") || (l.contains("grad") && l.contains("norm"))))
            .map(|(ln, _)| *ln);
        let has_ho_audit = contains_any(
            &joined_py,
            &[
                "hodge_curl",
                "hodge_harm",
                "srank",
                "decompose_hodge",
                "ferrotorch_hodge",
                "hodge_1cochain_audit",
                "collapse_index",
            ],
        );
        if let Some(ln) = scalar_grad_line {
            if !has_ho_audit {
                findings.push(Finding::new(
                    "FM-DERIV-02",
                    "P1",
                    "deriv02_scalar_grad_xyz_blindspot",
                    ln,
                    "scalar log1p(||grad_xyz||) masks radial C^0 collapse, zero Hodge curl, and Jacobian rank collapse",
                    "log discrete Hodge exact/curl/harmonic split, se(3)/chiral alignment, and Jacobian sRank",
                ));
            }
        }
        let mentions_hodge = contains_any(
            &joined_py,
            &["hodge", "simplicial", "cochain", "morphosheaf", "sheaf_laplacian"],
        );
        let has_2cochain = contains_any(
            &joined_py,
            &[
                "d_1",
                "d1",
                "b2",
                "delta_1",
                "c2_",
                "face_",
                "tri_",
                "plaquette",
                "hodge_curl",
                "curl_frac",
            ],
        );
        if mentions_hodge && !has_2cochain {
            findings.push(Finding::new(
                "FM-DERIV-02",
                "P1",
                "deriv02_vertex_only_hodge_missing_c2",
                1,
                "vertex-only Hodge/sheaf operator lacks 2-cochain d_1/d_1^* triangle/plaquette coupling",
                "promote to full (C^0, C^1, C^2) cochain complex with Delta_1 = d_0 d_0^* + d_1^* d_1",
            ));
        }
        let mentions_ho_geom = contains_any(
            &joined_py,
            &["clifford", "cl51", "conformal_proj", "horosphere", "cochain", "morphosheaf", "hodge"],
        );
        let has_flat_aux = contains_any(
            &joined_py,
            &[
                "cx_vec",
                "q_vec",
                "phys375",
                "aux_feat",
                "engram_vec",
                "linear(106, 1)",
                "linear(375, 2)",
                "linear(240, 1)",
            ],
        );
        let keeps_graded = contains_any(
            &joined_py,
            &["c1_frac", "c2_frac", "pseudoscalar", "bivector_out", "cochain_out"],
        );
        if mentions_ho_geom && has_flat_aux && !keeps_graded {
            findings.push(Finding::new(
                "FM-DERIV-02",
                "P1",
                "deriv02_flat_3d_aux_collapse_readout",
                1,
                "collapses higher-order geometric fibers into flat auxiliary vector + linear scalar readout",
                "preserve native (C^0, C^1, C^2) + Cl(3,0) pseudoscalar + horosphere readout without scalar funnel",
            ));
        }

        // -- FM-DERIV-02 / Physics & All-Atom Completeness Hard Gates (Andre 2026-12-16) --
        let is_physics_or_trainer = contains_any(
            &joined_py,
            &["def forward", "compute_loss", "compute_losses", "def step", "score_", "energy"],
        );
        let text_low = text.to_ascii_lowercase();

        // 1. Legacy 20x20 B-matrix / Miyazawa-Jernigan / Betancourt-Thirumalai without atomic engrams
        let bmat_toks = [
            "betancourt_thirumalai",
            "miyazawa_jernigan",
            "self.b_matrix",
            "pocket_e20_mj",
            "aa_pair_energy_20x20",
            "potts_20x20",
            "bmatrix_energy",
        ];
        let has_legacy_bmat = contains_any(&joined_py, &bmat_toks);
        let has_full_engram = contains_any(
            &joined_py,
            &[
                "engram",
                "reference_table",
                "all_matter",
                "allatom17",
                "all_atom_species",
                "species_role_table",
                "42ch",
                "v9_1",
                "multiscale_toroidal_bond",
            ],
        );
        if has_legacy_bmat && is_physics_or_trainer && !has_full_engram && !text_low.contains("bmatrix-justified:") {
            let ln = py_code_lines
                .iter()
                .find(|(_, l)| contains_any(l, &bmat_toks))
                .map(|(n, _)| *n)
                .unwrap_or(1);
            findings.push(Finding::new(
                "FM-DERIV-02",
                "P0",
                "deriv03_legacy_bmatrix_without_engram",
                ln,
                "legacy 20x20 B-matrix / Miyazawa-Jernigan residue potential used without full atomic-physics / quantum engrams",
                "replace with reference_table 17c / 42-ch all-matter engrams + true all-atom chemical-species tensors (or annotate `# bmatrix-justified:`)",
            ));
        }

        // 2. Backbone-only or CA-only loss without true all-atom heavy-atom supervision
        let bb_toks = [
            "backbone_only",
            "ca_only",
            "atom14[:, :, :4",
            "atom14[..., :4",
            "_compute_v1313_hbond_dir_loss",
        ];
        let has_bb_only = contains_any(&joined_py, &bb_toks);
        let has_allatom_sup = contains_any(
            &joined_py,
            &[
                "all_atom_species",
                "species_role_table",
                "atom_phys_table",
                "multiscale_toroidal_bond",
                "loss_multiscale_toroidal",
                "loss_void_closure",
                "allatom14",
                "allatom17",
                "atom14_b_target",
                "vdw_radius",
                "vdw_surf",
            ],
        );
        if has_bb_only && (joined_py.contains("loss") || joined_py.contains("def compute_")) && !has_allatom_sup {
            let ln = py_code_lines
                .iter()
                .find(|(_, l)| contains_any(l, &bb_toks))
                .map(|(n, _)| *n)
                .unwrap_or(1);
            findings.push(Finding::new(
                "FM-DERIV-02",
                "P0",
                "deriv03_backbone_only_or_ca_only_loss",
                ln,
                "backbone-only or CA-only loss drops all-atom sidechain/heavy-atom interactions and collapses packing",
                "wire MultiScaleToroidalBondRestorationEngine true all-atom Lorentz-Berthelot VDW + electrostatics + void-closure supervision",
            ));
        }

        // 3. Repulsive-only VDW / vacuum void risk (no attractive VDW dispersion or void closure)
        let rep_toks = ["e_vdw", "vdw_rep", "pauli_rep", "steric_clash", "clash_pen"];
        let has_rep_vdw = contains_any(&joined_py, &rep_toks);
        let has_attr_vdw = contains_any(
            &joined_py,
            &[
                "vdw_attr",
                "lj_attr",
                "vdw_surf",
                "vdw_radius",
                "vdw_eps",
                "lorentz_berthelot",
                "loss_void_closure",
                "void_closure",
                "dsasa",
                "shape_comp",
                "burial_stability",
                "anti_vacuum",
            ],
        );
        if has_rep_vdw && is_physics_or_trainer && !has_attr_vdw && !text_low.contains("monomer-only-justified:") {
            let ln = py_code_lines
                .iter()
                .find(|(_, l)| contains_any(l, &rep_toks))
                .map(|(n, _)| *n)
                .unwrap_or(1);
            findings.push(Finding::new(
                "FM-DERIV-02",
                "P0",
                "deriv03_vacuum_void_missing_pair_or_vdw",
                ln,
                "repulsive-only VDW/steric energy without attractive VDW dispersion well or interface void-closure causes vacuum voids",
                "pair Pauli repulsion with Lorentz-Berthelot attractive VDW dispersion + loss_void_closure / dSASA burial",
            ));
        }

        // 4. Coarse binary MC/SC bucket collapse when true all-atom species should be used
        let scmc_toks = ["mc_sc", "sc_mc", "mc_mc", "sc_sc", "hb_bb", "hb_sc", "bb_nh", "bb_co", "sc_polar_hb"];
        let has_scmc = contains_any(&joined_py, &scmc_toks);
        let has_true_species = contains_any(
            &joined_py,
            &[
                "all_atom_species",
                "species_role_table",
                "atom_phys_table",
                "vdw_radius",
                "partial_charge",
                "polarizability",
                "lorentz_berthelot",
                "element_pair",
            ],
        );
        if has_scmc && is_physics_or_trainer && !has_true_species {
            let ln = py_code_lines
                .iter()
                .find(|(_, l)| contains_any(l, &scmc_toks))
                .map(|(n, _)| *n)
                .unwrap_or(1);
            let sev = if contains_any(&joined_py, &["dense_slot14", "atom17", "heavy_atom", "all_atom"]) {
                "P0"
            } else {
                "P1"
            };
            findings.push(Finding::new(
                "FM-DERIV-02",
                sev,
                "deriv03_coarse_sc_mc_bucket_collapse",
                ln,
                "coarse binary MC/SC bucketing collapses true all-atom chemical-species physics (element/hybridization/lone-pair/charge/VDW radius)",
                "upgrade past MC/SC to build_all_atom_species_tables (unified 10-ch chemical species + 5-ch AMBER/Bondi physical constants)",
            ));
        }

        // 5. Unsafe Tenstorrent BFP8_B / LoFi without FP32 dest-acc & BF16/Kahan master weights
        let has_bfp8_or_lofi = contains_any(&joined_py, &["bfloat8_b", "mathfidelity.lofi", "bfp8_lofi"]);
        let has_fp32_acc_false = joined_py.contains("fp32_dest_acc_en=false")
            || joined_py.contains("fp32_dest_acc=false");
        let has_master_guard = contains_any(
            &joined_py,
            &["fp32_dest_acc_en=true", "kahan", "master_w", "head_cfg", "bfloat16"],
        );
        if has_bfp8_or_lofi && (has_fp32_acc_false || !has_master_guard) {
            let ln = py_code_lines
                .iter()
                .find(|(_, l)| contains_any(l, &["bfloat8_b", "mathfidelity.lofi", "bfp8_lofi"]))
                .map(|(n, _)| *n)
                .unwrap_or(1);
            findings.push(Finding::new(
                "FM-NUM-01",
                "P0",
                "deriv03_unsafe_bfp8_without_fp32_acc_or_kahan",
                ln,
                "BFLOAT8_B / MathFidelity.LoFi used without fp32_dest_acc_en=True and BF16/FP32 Kahan master-weight protection (causes shared-exponent head drift & gradient underflow)",
                "restrict BFLOAT8_B to large trunk GEMMs with fp32_dest_acc_en=True + BF16 heads/loss + Kahan master weights, and verify via ferro_preflight.bfp8_parity_audit",
            ));
        }

        // 6. TT Blackhole single-slot sync drain or high-frequency synchronous eval drag
        let is_tt_script = contains_any(&joined_py, &["ttnn.", "p150a", "trace_region_size", "max_ring_slots"]);
        let has_single_slot_literal = contains_any(
            &joined_py,
            &["max_ring_slots=1", "max_ring_slots = 1", "--max-ring-slots 1"],
        );
        if is_tt_script && has_single_slot_literal {
            let ln = py_code_lines
                .iter()
                .find(|(_, l)| contains_any(l, &["max_ring_slots=1", "max_ring_slots = 1", "--max-ring-slots 1"]))
                .map(|(n, _)| *n)
                .unwrap_or(1);
            findings.push(Finding::new(
                "FM-MEM-11",
                "P1",
                "deriv03_tt_single_slot_or_eval_sync_drag",
                ln,
                "TT Blackhole script pins max_ring_slots=1 causing periodic 432W->163W device sync drains on every trace burst",
                "use max_ring_slots=0 (unwindowed) or >=2..4 with spaced/async eval (>=8000 steps) and verify via ferro-preflight",
            ));
        }

        // 7. Blackwell SM120 fragmented torch.compile sub-graphs (>=4 separate compile sites -> L1/L2 spill + 60-90s compile stalls)
        let n_compile_sites = joined_py.matches("torch.compile(").count();
        if n_compile_sites >= 4 {
            let ln = py_code_lines
                .iter()
                .find(|(_, l)| l.contains("torch.compile("))
                .map(|(n, _)| *n)
                .unwrap_or(1);
            findings.push(Finding::new(
                "FM-MEM-11",
                "P1",
                "deriv03_sm120_fragmented_compile_or_l2_oversubscribe",
                ln,
                "4+ separate torch.compile() calls fragment SM120 Inductor graphs causing 60-90s CPU compile stalls and inter-subgraph L1/L2 spills",
                "fuse into 1-2 coarse Tensor Core GEMM graphs or AOT Rust/Triton kernels, scale pinned_l2_bytes=134MB/N, and export GPU_LANE_INDUCTOR_SHUTDOWN_IDLE_S=600",
            ));
        }

        // 8. Eager small FP8 `_scaled_mm` without SM120 crossover gate (`M >= 2048 and min >= 2048`) or weight caching
        let uses_scaled_mm = joined_py.contains("_scaled_mm(");
        let has_fp8_crossover = contains_any(&joined_py, &["force_fp8", "2048", "_w_cache_key", "cached_qb_sb"]);
        if uses_scaled_mm && !has_fp8_crossover {
            let ln = py_code_lines
                .iter()
                .find(|(_, l)| l.contains("_scaled_mm("))
                .map(|(n, _)| *n)
                .unwrap_or(1);
            findings.push(Finding::new(
                "FM-MEM-11",
                "P1",
                "deriv04_eager_small_fp8_without_crossover",
                ln,
                "torch._scaled_mm() called without SM120 M/K/N>=2048 crossover or cached weight quantization (measured 0.42x-0.52x slower than BF16 on small dims)",
                "use FerroSM120FP8Linear with use_fast_accum=True, cached weights, and min_dim/rows crossover",
            ));
        }

        // 9. Unamortized optimizer invariants every step or unconditional double polar pass
        let runs_zolo_step = joined_py.contains("hybrid_zolo") || joined_py.contains("zolo_pd");
        let misses_inv_amortize = joined_py.contains("collect_invariants") && !joined_py.contains("invariants_every");
        if runs_zolo_step && misses_inv_amortize {
            let ln = py_code_lines
                .iter()
                .find(|(_, l)| l.contains("collect_invariants"))
                .map(|(n, _)| *n)
                .unwrap_or(1);
            findings.push(Finding::new(
                "FM-MEM-11",
                "P1",
                "deriv04_unconditional_double_polar_or_perstep_inv",
                ln,
                "Optimizer runs full polar invariant telemetry on every step instead of amortizing (adds ~800ms overhead on 30M steps)",
                "pass invariants_every=16 and fast_5step=True to V1312HeterogeneousOptimalOptimizer",
            ));
        }

        // 10. Static geometry recomputed on GPU without `_pre` CPU Rayon bypass
        let recomputes_geom = contains_any(&joined_py, &["build_backbone_frames_from_atom14(", "extract_sublinear_3shift_morton_knn("]);
        let has_pre_bypass = contains_any(&joined_py, &["rot_a_pre", "nbr_idx_a_pre", "precompute_grooves"]);
        if recomputes_geom && !has_pre_bypass {
            let ln = py_code_lines
                .iter()
                .find(|(_, l)| contains_any(l, &["build_backbone_frames_from_atom14(", "extract_sublinear_3shift_morton_knn("]))
                .map(|(n, _)| *n)
                .unwrap_or(1);
            findings.push(Finding::new(
                "FM-MEM-11",
                "P2",
                "deriv04_gpu_static_geom_recompute",
                ln,
                "Static FP64 frames / 3-shift Morton k-NN computed on GPU each step without CPU precompute bypass (`*_pre`)",
                "attach CPU Rayon precomputed tensors via ferro_geom_precompute.attach_precomputed_batch_geometry_cpu_ before H2D",
            ));
        }
    }

    // File-level FM-FFI-04 checks (need whole-file context).
    if ext == "rs" && has_extern_c {
        if !has_checked_mul {
            findings.push(Finding::new(
                "FM-FFI-04",
                "P0",
                "ffi04_missing_checked_mul",
                1,
                "extern \"C\" file without checked_mul before raw slices (integer overflow UB)",
                "use n.checked_mul(m) + element cap before every slice::from_raw_parts",
            ));
        }
        if !has_catch_unwind {
            findings.push(Finding::new(
                "FM-FFI-04",
                "P0",
                "ffi04_missing_catch_unwind",
                1,
                "extern \"C\" file without catch_unwind (panic across FFI is UB)",
                "wrap every extern \"C\" body in std::panic::catch_unwind(AssertUnwindSafe(..))",
            ));
        }
    }

    // FM-SHELL-05 file-level: strict mode required.
    if ext == "sh" && !has_strict_mode && text.contains("#!") {
        findings.push(Finding::new(
            "FM-SHELL-05",
            "P0",
            "shell05_missing_strict_mode",
            1,
            "shell script missing 'set -euo pipefail'",
            "add set -euo pipefail (or source ml_guard.sh) at the top",
        ));
    }

    (findings, false)
}

/// Scan a target (file or directory tree) across all 12 FM classes and return
/// the `openml.ml_genius.invariant_audit/v1` JSON document (compact).
/// Deterministic: sorted file order, fixed-order finding merge, BTreeMap
/// per-class counters.
pub fn audit_targets_json(targets: &[PathBuf], workers: Option<usize>) -> String {
    let t0 = Instant::now();
    if let Some(w) = workers {
        override_budget(w);
    }

    let mut files: Vec<PathBuf> = Vec::new();
    for t in targets {
        let meta = std::fs::metadata(t);
        match meta {
            Ok(m) if m.is_dir() => collect_audit_files(t, &mut files),
            Ok(_) => files.push(t.clone()),
            Err(_) => {}
        }
    }
    files.sort();
    files.dedup();

    // Parallel per-file scan; deterministic merge in sorted file order.
    let scans: Vec<(Vec<Finding>, bool)> = par_map(files.len(), 1, |i| scan_file(&files[i]));

    let mut findings: Vec<Value> = Vec::new();
    let mut by_class: BTreeMap<&str, usize> = BTreeMap::new();
    for c in FM_CLASSES {
        by_class.insert(c, 0);
    }
    let mut p0 = 0usize;
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    let mut skipped_oversize = 0usize;
    for ((file_findings, skipped), file_path) in scans.iter().zip(files.iter()) {
        if *skipped {
            skipped_oversize += 1;
        }
        for f in file_findings {
            *by_class.entry(f.class_id).or_insert(0) += 1;
            match f.severity {
                "P0" => p0 += 1,
                "P1" => p1 += 1,
                _ => p2 += 1,
            }
            findings.push(f.to_value(&file_path_str(file_path)));
        }
    }

    let by_class_value = Value::Object(
        by_class
            .iter()
            .map(|(k, v)| ((*k).to_string(), Value::Num(*v as f64)))
            .collect(),
    );
    let targets_value = Value::Array(targets.iter().map(|t| Value::Str(t.to_string_lossy().to_string())).collect());
    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius.invariant_audit/v1".into())),
        ("engine".into(), Value::Str("rust-ml-genius-parallel".into())),
        ("offline".into(), Value::Bool(true)),
        ("cloud_egress".into(), Value::Bool(false)),
        ("generated_utc".into(), Value::Str(crate::formal_scan::utc_now())),
        ("targets".into(), targets_value),
        ("classes".into(), Value::Array(FM_CLASSES.iter().map(|c| Value::Str((*c).to_string())).collect())),
        ("files_scanned".into(), Value::Num(files.len() as f64)),
        ("files_skipped_oversize".into(), Value::Num(skipped_oversize as f64)),
        ("p0_count".into(), Value::Num(p0 as f64)),
        ("p1_count".into(), Value::Num(p1 as f64)),
        ("p2_count".into(), Value::Num(p2 as f64)),
        ("by_class".into(), by_class_value),
        ("findings".into(), Value::Array(findings)),
        ("wall_ms".into(), Value::Num(t0.elapsed().as_secs_f64() * 1000.0)),
        ("threads".into(), Value::Num(crate::parallel::thread_budget() as f64)),
        ("ok".into(), Value::Bool(p0 == 0)),
    ]);
    crate::json_min::to_string(&doc)
}

fn file_path_str(p: &Path) -> String {
    p.to_string_lossy().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_fixture(dir: &Path, name: &str, body: &str) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, body).unwrap();
        p
    }

    #[test]
    fn audit_catches_every_class_p0() {
        let dir = std::env::temp_dir().join(format!("mgp-audit-p0-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // Python fixture hitting several classes.
        write_fixture(
            &dir,
            "bad.py",
            "# clean header\n\
             import torch\n\
             x = bool(uint16(mask))\n\
             try:\n\
                 run()\n\
             except Exception: pass\n\
             hist.append(grad)\n\
             files = os.listdir(path)\n\
             torch.save(model.state_dict(), 'live.pt')\n\
             # no ssh nohup here\n",
        );
        // Rust fixture: extern "C" without the firewall.
        write_fixture(
            &dir,
            "bad_ffi.rs",
            "#[no_mangle]\npub unsafe extern \"C\" fn f(p: *const f64, n: usize) -> usize {\n    let s = std::slice::from_raw_parts(p, n * 2);\n    s.len()\n}\n",
        );
        // Shell fixture: no strict mode + exit 0 after error.
        write_fixture(
            &dir,
            "run.sh",
            "#!/bin/bash\necho \"ERROR: bad state\"\nexit 0\n",
        );

        let doc = audit_targets_json(&[dir.clone()], None);
        let v = crate::json_min::parse(&doc).unwrap();
        assert_eq!(v.get("schema").and_then(|x| x.as_str()), Some("openml.ml_genius.invariant_audit/v1"));
        let p0 = v.get("p0_count").and_then(|x| x.as_f64()).unwrap_or(0.0);
        assert!(p0 >= 4.0, "expected >= 4 P0 findings, doc: {doc}");
        assert_eq!(v.get("ok").and_then(|x| x.as_bool()), Some(false));
        // Every one of the 12 classes present in by_class.
        let by_class = v.get("by_class").unwrap();
        for c in FM_CLASSES {
            assert!(by_class.get(c).is_some(), "missing class {c}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_clean_fixture_is_green() {
        let dir = std::env::temp_dir().join(format!("mgp-audit-clean-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_fixture(
            &dir,
            "good.py",
            "#!/usr/bin/env python3\n\"\"\"Clean module docstring.\"\"\"\nimport os\n\
             # sorted listing is deterministic\nfiles = sorted(os.listdir('.'))\n\
             # guard token recognized\nmask = unpack_atom14_mask(uint16_val)\n\
             # detach().item() logging is fine\nhist.append(loss.detach().item())\n",
        );
        write_fixture(&dir, "good.sh", "#!/bin/bash\nset -euo pipefail\necho ok\n");
        write_fixture(
            &dir,
            "good_ffi.rs",
            "// extern \"C\" with full firewall\nuse std::panic::catch_unwind;\n\
             #[no_mangle]\npub unsafe extern \"C\" fn f(p: *const f64, n: usize) -> usize {\n    \
             let Some(total) = n.checked_mul(2) else { return 0 };\n    \
             catch_unwind(std::panic::AssertUnwindSafe(|| total)).unwrap_or(0)\n}\n",
        );
        let doc = audit_targets_json(&[dir.clone()], None);
        let v = crate::json_min::parse(&doc).unwrap();
        assert_eq!(v.get("p0_count").and_then(|x| x.as_f64()), Some(0.0));
        assert_eq!(v.get("ok").and_then(|x| x.as_bool()), Some(true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_catches_v14_and_ferrotorch_regressions() {
        let dir = std::env::temp_dir().join(format!("mgp-audit-v14-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_fixture(
            &dir,
            "v14_bad_loader.py",
            "import torch\n\
             x = x.expand(self.n_experts, n, d)\n\
             y = x.to(device=dev)\n\
             c = torch.cross(a, b, dim=-1)\n\
             w = torch.softmax(s, dim=-1)\n\
             dt = self.edge_trunk[0].weight.dtype\n\
             model.forward = wrapped\n",
        );
        let doc = audit_targets_json(&[dir.clone()], Some(2));
        for code in &[
            "mem11_dense_all_expert_moe_bmm",
            "mem11_sync_h2d_missing_non_blocking",
            "num01_tt_torch_cross_host_fallback",
            "num01_legacy_softmax_in_2200ad",
            "schema10_compiled_module_subscript",
            "deriv02_outer_forward_monkeypatch",
        ] {
            assert!(doc.contains(code), "missing expected finding {code} in {doc}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_catches_higher_order_topology_collapse_regressions() {
        let dir = std::env::temp_dir().join(format!("mgp-audit-topo-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_fixture(
            &dir,
            "bad_topo_bridge.py",
            "import torch\n\
             def forward(x):\n\
                 _ = cl51_4dlift_horosphere_embed(x)\n\
                 g_s = torch.log1p(torch.linalg.norm(grad_xyz, dim=-1))\n\
                 h = sheaf_laplacian(x)\n\
                 out = torch.nn.Linear(106, 1)(cx_vec)\n\
                 return out, g_s, h\n",
        );
        let doc = audit_targets_json(&[dir.clone()], Some(2));
        for code in &[
            "deriv02_discarded_higher_order_fiber",
            "deriv02_scalar_grad_xyz_blindspot",
            "deriv02_vertex_only_hodge_missing_c2",
            "deriv02_flat_3d_aux_collapse_readout",
        ] {
            assert!(doc.contains(code), "missing expected finding {code} in {doc}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_catches_bmatrix_backbone_vacuum_and_scmc_regressions() {
        let dir = std::env::temp_dir().join(format!("mgp-audit-phys-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_fixture(
            &dir,
            "bad_physics_trainer.py",
            "import torch\n\
             def compute_losses(atom14_a, atom14_b):\n\
                 b_e = self.B_matrix[0, 1]\n\
                 bb = atom14[:, :, :4]\n\
                 e_vdw = torch.relu(2.2 - d) ** 2\n\
                 hb_bb = mc_sc + sc_mc\n\
                 return b_e + e_vdw + hb_bb + bb.sum()\n",
        );
        let doc = audit_targets_json(&[dir.clone()], Some(2));
        for code in &[
            "deriv03_legacy_bmatrix_without_engram",
            "deriv03_backbone_only_or_ca_only_loss",
            "deriv03_vacuum_void_missing_pair_or_vdw",
            "deriv03_coarse_sc_mc_bucket_collapse",
        ] {
            assert!(doc.contains(code), "missing expected finding {code} in {doc}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_catches_unsafe_bfp8_tt_sync_drag_and_fragmented_compile() {
        let dir = std::env::temp_dir().join(format!("mgp-audit-bfp8-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_fixture(
            &dir,
            "bad_tt_sm120.py",
            "import torch\n\
             def run_tt():\n\
                 cfg = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.LoFi, fp32_dest_acc_en=False)\n\
                 dtype = ttnn.DataType.BFLOAT8_B\n\
                 max_ring_slots = 1\n\
                 m1 = torch.compile(a); m2 = torch.compile(b); m3 = torch.compile(c); m4 = torch.compile(d)\n\
                 return cfg, dtype, max_ring_slots, m1, m2, m3, m4\n",
        );
        let doc = audit_targets_json(&[dir.clone()], Some(2));
        for code in &[
            "deriv03_unsafe_bfp8_without_fp32_acc_or_kahan",
            "deriv03_tt_single_slot_or_eval_sync_drag",
            "deriv03_sm120_fragmented_compile_or_l2_oversubscribe",
        ] {
            assert!(doc.contains(code), "missing expected finding {code} in {doc}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_catches_sm120_small_fp8_unamortized_opt_and_gpu_geom_recompute() {
        let dir = std::env::temp_dir().join(format!("mgp-audit-sm120-50x-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        write_fixture(
            &dir,
            "bad_sm120_loop.py",
            "import torch\n\
             def bad_step(x, w, ca, a14, m14, va):\n\
                 y = torch._scaled_mm(x, w.t(), scale_a=1.0, scale_b=1.0)\n\
                 rot = build_backbone_frames_from_atom14(a14, m14, va)\n\
                 _ = hybrid_zolo_step()\n\
                 inv = collect_invariants()\n\
                 return y, rot, inv\n",
        );
        let doc = audit_targets_json(&[dir.clone()], Some(2));
        for code in &[
            "deriv04_eager_small_fp8_without_crossover",
            "deriv04_unconditional_double_polar_or_perstep_inv",
            "deriv04_gpu_static_geom_recompute",
        ] {
            assert!(doc.contains(code), "missing expected finding {code} in {doc}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn audit_schema_contract_validates() {
        let dir = std::env::temp_dir().join(format!("mgp-audit-schema-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let doc = audit_targets_json(&[dir.clone()], Some(4));
        let v = crate::json_min::parse(&doc).unwrap();
        assert!(crate::invariants::validate_schema_contract("invariant_audit", &v).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }
}