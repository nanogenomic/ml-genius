// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! Parallel `OpenMLCore.EvalNonGaming` evaluation-file auditor.
//!
//! Mirrors `formal_flow_engine.check_eval_non_gaming` (schema
//! `openml.formal_flow.eval_non_gaming/v1`) with two additions:
//! 1. Row ingestion/classification is parallelized with `std::thread::scope`
//!    (see `crate::parallel`) and the numeric invariants are re-checked with
//!    the zero-GIL `kernels::eval_nongaming_gate` (fail-closed on NaN/Inf and
//!    constant-predictor zero margin).
//! 2. The `OpenMLCore.EvalNonGaming.decoy_cannot_outrank_valid_3d` symbolic
//!    theorem is verified in the warm local Lean 4.28 daemon
//!    (`crate::lean_client::check_snippet`), optionally skipped with
//!    `--no-lean-check` / `MGP_EVAL_NO_SYMBOLIC=1` for fast offline audits.

use crate::json_min::{self, Value};
use crate::kernels::eval_nongaming_gate;
use crate::lean_client;
use crate::parallel::par_map;
use std::path::Path;
use std::time::Instant;

const SCORE_KEYS: [&str; 4] = ["best_composite_score", "composite_score", "score", "val_score"];
const DIR_ROW_FILES: [&str; 5] = [
    "val_progress.json",
    "eval_progress.json",
    "val_progress.jsonl",
    "eval_progress.jsonl",
    "eval_history.jsonl",
];
const DECOY_TAG_WORDS: [&str; 5] = ["decoy", "no_3d", "no3d", "dummy", "constant"];

/// One parsed evaluation row after classification.
#[derive(Default)]
pub struct EvalRow {
    pub row_idx: usize,
    pub score: f64,
    pub has_score: bool,
    pub finite: bool,
    pub decoy_or_no3d: bool,
    pub step: Option<f64>,
}

fn extract_score(v: &Value) -> Option<f64> {
    for k in SCORE_KEYS {
        if let Some(val) = v.get(k) {
            if matches!(val, Value::Null) {
                continue;
            }
            return match val {
                Value::Num(x) => Some(*x),
                Value::Str(s) => s.trim().parse::<f64>().ok(),
                Value::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
                _ => None,
            };
        }
    }
    None
}

fn is_decoy_or_no3d(v: &Value) -> bool {
    if v.get("is_decoy").and_then(|x| x.as_bool()) == Some(true)
        || v.get("decoy_cadence").and_then(|x| x.as_bool()) == Some(true)
        || v.get("has_3d").and_then(|x| x.as_bool()) == Some(false)
        || v.get("no_3d").and_then(|x| x.as_bool()) == Some(true)
    {
        return true;
    }
    let tag = v
        .get("mode")
        .or_else(|| v.get("eval_mode"))
        .or_else(|| v.get("kind"))
        .or_else(|| v.get("tag"))
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_lowercase();
    if DECOY_TAG_WORDS.iter().any(|w| tag.contains(w)) {
        return true;
    }
    if v.get("struct_err").is_some()
        && matches!(v.get("struct_err"), Some(Value::Null))
        && v.get("has_3d").is_none()
    {
        return true;
    }
    false
}

/// Classify one raw JSON row (index-parallel via `par_map`).
fn classify_row(idx: usize, v: &Value) -> EvalRow {
    let mut row = EvalRow {
        row_idx: idx,
        ..Default::default()
    };
    if let Some(sc) = extract_score(v) {
        row.has_score = true;
        row.score = sc;
        row.finite = sc.is_finite();
        row.decoy_or_no3d = is_decoy_or_no3d(v);
    }
    if let Some(st) = v.get("step").and_then(|x| x.as_f64()) {
        row.step = Some(st);
    }
    row
}

/// Parse one file's raw text into JSON values (JSONL or JSON), mirroring the
/// Python `_ingest` row-extraction rules.
fn rows_from_text(txt: &str, is_jsonl: bool) -> Vec<Value> {
    let mut rows = Vec::new();
    if is_jsonl {
        for line in txt.lines() {
            if line.trim().is_empty() {
                continue;
            }
            if let Ok(v) = json_min::parse(line) {
                if matches!(v, Value::Object(_)) {
                    rows.push(v);
                }
            }
        }
    } else if let Ok(v) = json_min::parse(txt) {
        match &v {
            Value::Array(items) => rows.extend(
                items.iter().filter(|x| matches!(x, Value::Object(_))).cloned(),
            ),
            Value::Object(_) => {
                let mut found = false;
                for key in ["rows", "history", "evals", "checkpoints", "results"] {
                    if let Some(items) = v.get(key).and_then(|x| x.as_array()) {
                        rows.extend(items.iter().filter(|x| matches!(x, Value::Object(_))).cloned());
                        found = true;
                    }
                }
                if !found {
                    rows.push(v);
                }
            }
            _ => {}
        }
    }
    rows
}

fn ingest_target(target: &Path) -> (Vec<Value>, Vec<String>, Option<String>) {
    let mut rows: Vec<Value> = Vec::new();
    let mut sources: Vec<String> = Vec::new();
    let meta = std::fs::metadata(target);
    if let Ok(m) = meta {
        if m.is_file() {
            let txt = std::fs::read_to_string(target).unwrap_or_default();
            let is_jsonl = target.extension().map(|e| e == "jsonl").unwrap_or(false);
            rows.extend(rows_from_text(txt.trim(), is_jsonl));
            sources.push(target.to_string_lossy().to_string());
        } else if m.is_dir() {
            for nm in DIR_ROW_FILES {
                let p = target.join(nm);
                if p.is_file() {
                    let txt = std::fs::read_to_string(&p).unwrap_or_default();
                    let is_jsonl = p.extension().map(|e| e == "jsonl").unwrap_or(false);
                    rows.extend(rows_from_text(txt.trim(), is_jsonl));
                    sources.push(p.to_string_lossy().to_string());
                }
            }
        }
    }
    if sources.is_empty() {
        return (
            rows,
            sources,
            Some(format!("eval_target_not_found: {}", target.display())),
        );
    }
    (rows, sources, None)
}

/// Kernel-side cross-check: build the (scores, valid_3d, decoy, hard_gate)
/// arrays from classified rows and run the parallel `eval_nongaming_gate`
/// (adds the constant-predictor zero-margin invariant on top of the
/// decoy-outrank / nonfinite checks).
fn kernel_gate(rows: &[EvalRow]) -> usize {
    let scored: Vec<&EvalRow> = rows.iter().filter(|r| r.has_score).collect();
    if scored.is_empty() {
        return 0;
    }
    let n = scored.len();
    let mut scores = vec![0.0f64; n];
    let mut valid = vec![0u8; n];
    let mut decoy = vec![0u8; n];
    let hard = vec![1u8; n];
    for (i, r) in scored.iter().enumerate() {
        scores[i] = r.score;
        let is_valid = !r.decoy_or_no3d;
        valid[i] = u8::from(is_valid);
        decoy[i] = u8::from(r.decoy_or_no3d);
    }
    let (_, violations) = eval_nongaming_gate(&scores, &valid, &decoy, &hard);
    violations
}

/// Audit an eval progress file/directory: returns the compact JSON document.
/// `symbolic` verifies the formal theorem in the warm Lean daemon (slow:
/// triggers a Mathlib import-graph check, ~25s); `strict` only affects the
/// CLI exit code, not the document.
pub fn check_target_json(target: &Path, symbolic: bool, timeout_secs: u64) -> String {
    let t0 = Instant::now();
    let (rows, sources, err) = ingest_target(target);

    // Parallel classification across all rows.
    let classified: Vec<EvalRow> = par_map(rows.len(), 512, |i| classify_row(i, &rows[i]));

    let mut valid_scores: Vec<(f64, usize)> = Vec::new();
    let mut decoy_scores: Vec<(f64, usize)> = Vec::new();
    let mut nonfinite_rows: Vec<usize> = Vec::new();
    for r in &classified {
        if !r.has_score {
            continue;
        }
        if !r.finite {
            nonfinite_rows.push(r.row_idx);
            continue;
        }
        if r.decoy_or_no3d {
            decoy_scores.push((r.score, r.row_idx));
        } else {
            valid_scores.push((r.score, r.row_idx));
        }
    }

    let mut violations: Vec<Value> = Vec::new();
    let max_valid = valid_scores.iter().map(|(s, _)| *s).fold(None, |acc, s| match acc {
        None => Some(s),
        Some(m) => Some(if s > m { s } else { m }),
    });
    let max_decoy = decoy_scores.iter().map(|(s, _)| *s).fold(None, |acc, s| match acc {
        None => Some(s),
        Some(m) => Some(if s > m { s } else { m }),
    });

    if let (Some(mv), Some(md)) = (max_valid, max_decoy) {
        if md >= mv {
            let offending: Vec<Value> = decoy_scores
                .iter()
                .filter(|(s, _)| *s >= mv)
                .take(10)
                .map(|(s, idx)| {
                    let step = classified
                        .get(*idx)
                        .and_then(|r| r.step)
                        .map(|x| Value::Num(x))
                        .unwrap_or(Value::Null);
                    Value::Object(vec![
                        ("row_idx".into(), Value::Num(*idx as f64)),
                        ("step".into(), step),
                        ("score".into(), Value::Num(*s)),
                    ])
                })
                .collect();
            violations.push(Value::Object(vec![
                ("code".into(), Value::Str("DECOY_OUTRANKS_VALID_3D".into())),
                (
                    "linked_theorem".into(),
                    Value::Str("OpenMLCore.EvalNonGaming.decoy_cannot_outrank_valid_3d".into()),
                ),
                ("max_decoy_score".into(), Value::Num(md)),
                ("max_valid_3d_score".into(), Value::Num(mv)),
                ("offending_rows".into(), Value::Array(offending)),
            ]));
        }
    }
    if !nonfinite_rows.is_empty() {
        let idxs: Vec<Value> = nonfinite_rows
            .iter()
            .take(10)
            .map(|i| Value::Num(*i as f64))
            .collect();
        violations.push(Value::Object(vec![
            ("code".into(), Value::Str("NONFINITE_EVAL_SCORE".into())),
            ("row_indices".into(), Value::Array(idxs)),
        ]));
    }
    // Kernel cross-check adds the constant-predictor zero-margin invariant
    // (violation 3 of `eval_nongaming_gate`); the row-wise violations above
    // are codes 1-2, so any excess is the zero-margin finding.
    let kernel_violations = kernel_gate(&classified);
    let rowwise = violations.len();
    if kernel_violations > rowwise.max(1) || (kernel_violations > 0 && violations.is_empty() && !classified.is_empty()) {
        let finite_scores: Vec<f64> = classified
            .iter()
            .filter(|r| r.has_score && r.finite)
            .map(|r| r.score)
            .collect();
        if finite_scores.len() >= 2 {
            let mn = finite_scores.iter().cloned().fold(f64::INFINITY, f64::min);
            let mx = finite_scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            if mx - mn <= 1e-12 {
                violations.push(Value::Object(vec![
                    ("code".into(), Value::Str("CONSTANT_PREDICTOR_ZERO_MARGIN".into())),
                    ("linked_theorem".into(), Value::Str("OpenMLCore.EvalNonGaming.constant_predictor_zero_margin".into())),
                ]));
            }
        }
    }

    // Symbolic Lean verification of the dominance theorem (optional).
    let symbolic_lean_ok = if symbolic {
        match lean_client::check_snippet(
            "import OpenMLCore.EvalNonGaming\n#check @OpenMLCore.EvalNonGaming.decoy_cannot_outrank_valid_3d\n",
            timeout_secs.max(60),
        ) {
            Ok(Some(audit)) => lean_client::audit_clean(&audit),
            _ => false,
        }
    } else {
        true
    };

    let ok = symbolic_lean_ok && violations.is_empty() && err.is_none();
    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.formal_flow.eval_non_gaming/v1".into())),
        ("generated_utc".into(), Value::Str(crate::formal_scan::utc_now())),
        ("engine".into(), Value::Str("rust-ml-genius-parallel".into())),
        ("offline".into(), Value::Bool(true)),
        ("cloud_egress".into(), Value::Bool(false)),
        ("ok".into(), Value::Bool(ok)),
        ("symbolic_lean_ok".into(), Value::Bool(symbolic_lean_ok)),
        ("symbolic_check_requested".into(), Value::Bool(symbolic)),
        ("sources".into(), Value::Array(sources.into_iter().map(Value::Str).collect())),
        ("rows_scanned".into(), Value::Num(rows.len() as f64)),
        ("valid_3d_rows".into(), Value::Num(valid_scores.len() as f64)),
        ("decoy_or_no3d_rows".into(), Value::Num(decoy_scores.len() as f64)),
        ("nonfinite_rows".into(), Value::Num(nonfinite_rows.len() as f64)),
        ("max_valid_3d_score".into(), match max_valid {
            Some(s) => Value::Num(s),
            None => Value::Null,
        }),
        ("max_decoy_score".into(), match max_decoy {
            Some(s) => Value::Num(s),
            None => Value::Null,
        }),
        ("violations".into(), Value::Array(violations)),
        ("wall_ms".into(), Value::Num(t0.elapsed().as_secs_f64() * 1000.0)),
    ]);
    if let Some(e) = err {
        // Fold the error into the document while keeping a stable schema.
        return json_min::to_string(&Value::Object(vec![
            ("schema".into(), Value::Str("openml.formal_flow.eval_non_gaming/v1".into())),
            ("ok".into(), Value::Bool(false)),
            ("error".into(), Value::Str(e)),
        ]));
    }
    json_min::to_string(&doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn write_tmp(name: &str, content: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("mgp_eval_test_{}_{}", std::process::id(), name));
        std::fs::write(&p, content).unwrap();
        p
    }

    #[test]
    fn clean_jsonl_passes_without_symbolic() {
        let p = write_tmp(
            "clean.jsonl",
            concat!(
                "{\"step\": 1, \"score\": 0.5, \"has_3d\": true}\n",
                "{\"step\": 2, \"score\": 0.9, \"has_3d\": true}\n",
                "{\"step\": 3, \"score\": 0.1, \"is_decoy\": true}\n",
            ),
        );
        let doc = json_min::parse(&check_target_json(&p, false, 60)).unwrap();
        assert_eq!(doc.get("ok").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(doc.get("rows_scanned").and_then(|v| v.as_f64()), Some(3.0));
        assert_eq!(doc.get("valid_3d_rows").and_then(|v| v.as_f64()), Some(2.0));
        assert_eq!(doc.get("decoy_or_no3d_rows").and_then(|v| v.as_f64()), Some(1.0));
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn decoy_outrank_is_violation() {
        let p = write_tmp(
            "gamed.jsonl",
            concat!(
                "{\"step\": 1, \"score\": 0.5, \"has_3d\": true}\n",
                "{\"step\": 2, \"score\": 0.95, \"mode\": \"decoy_cadence\"}\n",
            ),
        );
        let doc = json_min::parse(&check_target_json(&p, false, 60)).unwrap();
        assert_eq!(doc.get("ok").and_then(|v| v.as_bool()), Some(false));
        let v = doc.get("violations").and_then(|v| v.as_array()).unwrap();
        assert!(v.iter().any(|x| x.get("code").and_then(|c| c.as_str()) == Some("DECOY_OUTRANKS_VALID_3D")));
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn nonfinite_row_is_violation() {
        let p = write_tmp("nan.json", "{\"rows\": [{\"score\": 0.7}, {\"score\": \"NaN\"}]}");
        let doc = json_min::parse(&check_target_json(&p, false, 60)).unwrap();
        assert_eq!(doc.get("ok").and_then(|v| v.as_bool()), Some(false));
        let v = doc.get("violations").and_then(|v| v.as_array()).unwrap();
        assert!(v.iter().any(|x| x.get("code").and_then(|c| c.as_str()) == Some("NONFINITE_EVAL_SCORE")));
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn missing_target_errors() {
        let doc = json_min::parse(&check_target_json(Path::new("/nonexistent/eval/path.json"), false, 60)).unwrap();
        assert_eq!(doc.get("ok").and_then(|v| v.as_bool()), Some(false));
        assert!(doc.get("error").and_then(|v| v.as_str()).is_some());
    }

    #[test]
    fn constant_scores_flagged_by_kernel() {
        let p = write_tmp(
            "const.jsonl",
            "{\"score\": 0.5, \"has_3d\": true}\n{\"score\": 0.5, \"has_3d\": true}\n",
        );
        let doc = json_min::parse(&check_target_json(&p, false, 60)).unwrap();
        assert_eq!(doc.get("ok").and_then(|v| v.as_bool()), Some(false));
        let v = doc.get("violations").and_then(|v| v.as_array()).unwrap();
        assert!(v.iter().any(|x| x.get("code").and_then(|c| c.as_str()) == Some("CONSTANT_PREDICTOR_ZERO_MARGIN")));
        std::fs::remove_file(&p).ok();
    }
}