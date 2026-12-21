// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! Parallel Unix-socket client for `lean-local-daemon.service` plus the
//! OpenMLCore `.olean`/theorem catalog introspection.
//!
//! Wire protocol (mirrors `lean_local_engine.py::_try_daemon_specs` /
//! `serve_daemon`): connect to the AF_UNIX socket, write N NDJSON spec lines,
//! `shutdown(SHUT_WR)`, then read until EOF; the daemon replies with one
//! NDJSON audit line per input line, each carrying a JSON payload after the
//! `__LEAN_LOCAL_AUDIT__:` prefix. Multiple simultaneous connections hit all
//! warm kernel workers (verified in the pytest parity suite).

use crate::json_min::{self, Value};
use crate::parallel::{par_map, thread_budget};
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub const AUDIT_PREFIX: &str = "__LEAN_LOCAL_AUDIT__:";
pub const DEFAULT_SOCKET: &str = "/tmp/lean-local-1000.sock";

/// Per-file verification prep record (see `verify_batch_json`).
pub struct Prepared {
    pub src_path: PathBuf,
    pub stmt_path: Option<PathBuf>,
    pub cand_path: PathBuf,
    pub src_sha: String,
}

/// Socket path: `LEAN_LOCAL_DAEMON_SOCK` -> `LEAN_LOCAL_SOCKET` ->
/// `/tmp/lean-local-<uid>.sock` (uid via `id -u`, matching
/// `lean_local_engine._default_socket_path` which uses `os.getuid()`).
pub fn socket_path() -> PathBuf {
    for var in ["LEAN_LOCAL_DAEMON_SOCK", "LEAN_LOCAL_SOCKET"] {
        if let Ok(v) = std::env::var(var) {
            if !v.trim().is_empty() {
                return PathBuf::from(v.trim());
            }
        }
    }
    let uid = std::process::Command::new("id")
        .arg("-u")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<u32>().ok());
    match uid {
        Some(uid) => PathBuf::from(format!("/tmp/lean-local-{uid}.sock")),
        None => PathBuf::from(DEFAULT_SOCKET),
    }
}

/// Cheap reachability probe (connect + immediate close).
pub fn daemon_up() -> bool {
    UnixStream::connect(socket_path()).is_ok()
}

/// Hard cap on daemon response bytes per connection (FM-IO-06: unbounded
/// reads are never tolerated, even over a trusted local socket).
const MAX_DAEMON_RESPONSE_BYTES: usize = 64 * 1024 * 1024;

/// Send one or more NDJSON spec lines over a single connection and collect
/// the audit payloads in order. Fail-closed `Err` on connect refusal, stale
/// sockets, write/read errors, or timeouts — callers must never report
/// `ok: true` from a failed exchange.
fn send_specs(sock: &Path, spec_lines: &[String], timeout_secs: u64) -> Result<Vec<Value>, String> {
    let mut stream = UnixStream::connect(sock).map_err(|e| format!("connect {}: {e}", sock.display()))?;
    // FM-IO-06: explicit read AND write timeouts (FM-PAR-03/FM-SCHED-09 hang
    // immunity); a stale/refused socket fails closed, never silently.
    stream
        .set_read_timeout(Some(Duration::from_secs(timeout_secs)))
        .map_err(|e| e.to_string())?;
    stream
        .set_write_timeout(Some(Duration::from_secs(timeout_secs)))
        .map_err(|e| e.to_string())?;
    let mut payload = String::new();
    for line in spec_lines {
        payload.push_str(line);
        payload.push('\n');
    }
    stream
        .write_all(payload.as_bytes())
        .map_err(|e| format!("write: {e}"))?;
    stream
        .shutdown(std::net::Shutdown::Write)
        .map_err(|e| format!("shutdown: {e}"))?;
    let mut buf = Vec::new();
    std::io::Read::by_ref(&mut stream)
        .take(MAX_DAEMON_RESPONSE_BYTES as u64 + 1)
        .read_to_end(&mut buf)
        .map_err(|e| format!("read: {e}"))?;
    if buf.len() > MAX_DAEMON_RESPONSE_BYTES {
        return Err(format!("daemon response exceeds {MAX_DAEMON_RESPONSE_BYTES} byte cap"));
    }
    let text = String::from_utf8_lossy(&buf).to_string();
    let mut audits = Vec::new();
    for raw in text.lines() {
        if let Some(idx) = raw.find(AUDIT_PREFIX) {
            let payload = raw[idx + AUDIT_PREFIX.len()..].trim();
            if let Ok(v) = json_min::parse(payload) {
                audits.push(v);
            }
        }
    }
    Ok(audits)
}

fn spec_to_json_line(spec: &Value) -> String {
    json_min::to_string(spec)
}

/// Send a raw Lean source snippet (already containing its own imports, e.g.
/// `import OpenMLCore.EvalNonGaming` + `#check ...`) through the daemon in
/// check-only mode and return the first audit record. `Ok(None)` when the
/// daemon returned no audit line.
pub fn check_snippet(source: &str, timeout_secs: u64) -> Result<Option<Value>, String> {
    let tmp_root = std::env::temp_dir().join(format!("ml_genius_rs_snippet_{}", std::process::id()));
    std::fs::create_dir_all(&tmp_root).map_err(|e| e.to_string())?;
    let cand = tmp_root.join(format!("sym_{}.lean", std::process::id()));
    std::fs::write(&cand, source).map_err(|e| e.to_string())?;
    let spec = Value::Object(vec![
        ("check_only".into(), Value::Bool(true)),
        ("forbid_sorry".into(), Value::Bool(false)),
        ("stmt_path".into(), Value::Str(String::new())),
        ("cand_path".into(), Value::Str(cand.to_string_lossy().to_string())),
        ("names".into(), Value::Array(Vec::new())),
    ]);
    let res = send_specs(&socket_path(), &[spec_to_json_line(&spec)], timeout_secs);
    let _ = std::fs::remove_file(&cand);
    let _ = std::fs::remove_dir_all(&tmp_root);
    Ok(res?.into_iter().next())
}

/// True when a `check_snippet` audit record shows zero errors of any kind.
pub fn audit_clean(audit: &Value) -> bool {
    for key in ["statement_errors", "candidate_errors", "failed_declarations", "tool_errors"] {
        if let Some(arr) = audit.get(key).and_then(|v| v.as_array()) {
            if !arr.is_empty() {
                return false;
            }
        }
    }
    true
}

/// Mirror of `lean_local_engine._normalize_imports(ignore_imports=True)`:
/// keep files that import OpenMLCore verbatim; otherwise replace the
/// leading import block with `import Mathlib`.
fn normalize_imports(src: &str) -> String {
    let lines: Vec<&str> = src.lines().collect();
    let head: Vec<&str> = lines.iter().take(30).copied().collect();
    if head.iter().any(|l| l.trim_start().starts_with("import OpenMLCore")) {
        return src.to_string();
    }
    let mut body: Vec<&str> = Vec::new();
    let mut in_header = true;
    for ln in &lines {
        let s = ln.trim();
        if in_header && (s.starts_with("import ") || s.is_empty()) {
            continue;
        }
        in_header = false;
        body.push(ln);
    }
    format!("import Mathlib\n\n{}\n", body.join("\n"))
}

pub fn sha256_hex(text: &str) -> String {
    // Minimal pure-std SHA-256 (FIPS 180-4) — used only for audit receipts.
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = text.as_bytes().to_vec();
    let bit_len = (msg.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks(64) {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().enumerate().take(16) {
            *slot = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let abcdefgh = h;
        for i in 0..64 {
            let s1 = h[4].rotate_right(6) ^ h[4].rotate_right(11) ^ h[4].rotate_right(25);
            let ch = (h[4] & h[5]) ^ ((!h[4]) & h[6]);
            let temp1 = h[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = h[0].rotate_right(2) ^ h[0].rotate_right(13) ^ h[0].rotate_right(22);
            let maj = (h[0] & h[1]) ^ (h[0] & h[2]) ^ (h[1] & h[2]);
            let temp2 = s0.wrapping_add(maj);
            h[7] = h[6];
            h[6] = h[5];
            h[5] = h[4];
            h[4] = h[3].wrapping_add(temp1);
            h[3] = h[2];
            h[2] = h[1];
            h[1] = h[0];
            h[0] = temp1.wrapping_add(temp2);
        }
        for i in 0..8 {
            h[i] = h[i].wrapping_add(abcdefgh[i]);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

const STANDARD_AXIOMS: &[&str] = &["propext", "Classical.choice", "Quot.sound"];

/// Per-file verification via the daemon. Returns one JSON object per input
/// file (mirrors `lean_local_engine.verify_batch` row schema).
pub fn verify_batch_json(files: &[PathBuf], workers: Option<usize>, strict: bool, timeout_secs: u64) -> String {
    let t0 = Instant::now();
    let sock = socket_path();
    let n_workers = workers.unwrap_or_else(thread_budget).clamp(1, 16).min(files.len().max(1));

    // Prepare (file, stmt_path_option, cand_path) per file. Standalone proof
    // files -> check-only + forbid_sorry; companion `_stmt.lean` files ->
    // real verify-proof mode (same rules as lean_local_engine.verify_batch).
    let mut prepared: Vec<Prepared> = Vec::with_capacity(files.len());
    let tmp_root = std::env::temp_dir().join(format!("ml_genius_rs_batch_{}", std::process::id()));
    for f in files {
        let src = std::fs::read_to_string(f).unwrap_or_default();
        let sha = sha256_hex(&src);
        let mut stmt_src: Option<(PathBuf, String)> = None;
        let stem = f.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(parent) = f.parent() {
            candidates.push(parent.join(format!("{stem}_stmt.lean")));
            candidates.push(parent.join(format!("{stem}_statement.lean")));
            candidates.push(parent.join(format!("{stem}_statements.lean")));
            candidates.push(parent.join(format!("{stem}.statement.lean")));
            if stem.ends_with("_proof") {
                let base = &stem[..stem.len() - "_proof".len()];
                candidates.push(parent.join(format!("{base}_stmt.lean")));
                candidates.push(parent.join(format!("{base}_statement.lean")));
            }
            if stem.ends_with("_proofs") {
                let base = &stem[..stem.len() - "_proofs".len()];
                candidates.push(parent.join(format!("{base}_statements.lean")));
                candidates.push(parent.join(format!("{base}_statement.lean")));
                candidates.push(parent.join(format!("{base}_stmt.lean")));
            }
        }
        for cand in candidates {
            if cand != *f && cand.is_file() {
                if let Ok(txt) = std::fs::read_to_string(&cand) {
                    stmt_src = Some((cand, txt));
                    break;
                }
            }
        }
        let _ = std::fs::create_dir_all(&tmp_root);
        let cand_tmp = tmp_root.join(format!("c_{}.lean", prepared.len()));
        std::fs::write(&cand_tmp, normalize_imports(&src)).ok();
        let stmt_tmp = stmt_src.as_ref().map(|(_p, txt)| {
            let sp = tmp_root.join(format!("s_{}.lean", prepared.len()));
            std::fs::write(&sp, normalize_imports(txt)).ok();
            sp
        });
        prepared.push(Prepared {
            src_path: f.clone(),
            stmt_path: stmt_tmp,
            cand_path: cand_tmp,
            src_sha: sha,
        });
    }

    // Round-robin into `n_workers` shards; each shard = ONE simultaneous
    // socket connection (true multi-connection parallelism across warm
    // daemon workers), executed with std::thread::scope.
    let n_shards = n_workers.min(prepared.len()).max(1);
    let mut shards: Vec<Vec<usize>> = vec![Vec::new(); n_shards];
    for (i, _) in prepared.iter().enumerate() {
        shards[i % n_shards].push(i);
    }

    let shard_results: Vec<Vec<Value>> = par_map(n_shards, 1, |sh| {
        let idxs = &shards[sh];
        if idxs.is_empty() {
            return Vec::new();
        }
        let mut specs: Vec<Value> = Vec::with_capacity(idxs.len());
        for &i in idxs {
            let p = &prepared[i];
            let spec = match &p.stmt_path {
                Some(sp) => Value::Object(vec![
                    ("check_only".into(), Value::Bool(false)),
                    ("stmt_path".into(), Value::Str(sp.to_string_lossy().to_string())),
                    ("cand_path".into(), Value::Str(p.cand_path.to_string_lossy().to_string())),
                    ("permitted_sorries".into(), Value::Array(Vec::new())),
                    ("allow_statement_axioms".into(), Value::Bool(false)),
                    ("allow_bv_decide".into(), Value::Bool(false)),
                    ("verify_negation".into(), Value::Bool(false)),
                    ("names".into(), Value::Array(Vec::new())),
                ]),
                None => Value::Object(vec![
                    ("check_only".into(), Value::Bool(true)),
                    ("forbid_sorry".into(), Value::Bool(true)),
                    ("stmt_path".into(), Value::Str(String::new())),
                    ("cand_path".into(), Value::Str(p.cand_path.to_string_lossy().to_string())),
                    ("names".into(), Value::Array(Vec::new())),
                ]),
            };
            specs.push(spec);
        }
        let lines: Vec<String> = specs.iter().map(spec_to_json_line).collect();
        match send_specs(&sock, &lines, timeout_secs) {
            Ok(audits) => idxs
                .iter()
                .enumerate()
                .map(|(pos, &i)| audit_to_row(&prepared[i], audits.get(pos), strict))
                .collect(),
            Err(e) => idxs
                .iter()
                .map(|&i| failed_row(&prepared[i], &format!("daemon-error: {e}")))
                .collect(),
        }
    });

    let mut results: Vec<Value> = Vec::with_capacity(prepared.len());
    for shard in shard_results {
        results.extend(shard);
    }
    results.sort_by(|a, b| {
        let fa = a.get("file").and_then(|v| v.as_str()).unwrap_or("");
        let fb = b.get("file").and_then(|v| v.as_str()).unwrap_or("");
        fa.cmp(fb)
    });

    let passed = results
        .iter()
        .filter(|r| r.get("okay").and_then(|v| v.as_bool()) == Some(true))
        .count();
    let theorems: usize = results
        .iter()
        .map(|r| r.get("theorem_count").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize)
        .sum();
    let failed = results.len().saturating_sub(passed);

    let _ = std::fs::remove_dir_all(&tmp_root);

    let doc = Value::Object(vec![
        ("ok".into(), Value::Bool(failed == 0 && !results.is_empty())),
        ("engine".into(), Value::Str("rust-ml-genius-parallel".into())),
        ("offline".into(), Value::Bool(true)),
        ("cloud_egress".into(), Value::Bool(false)),
        ("socket".into(), Value::Str(sock.to_string_lossy().to_string())),
        ("daemon_up".into(), Value::Bool(daemon_up())),
        ("strict".into(), Value::Bool(strict)),
        ("files_total".into(), Value::Num(results.len() as f64)),
        ("files_passed".into(), Value::Num(passed as f64)),
        ("files_failed".into(), Value::Num(failed as f64)),
        ("theorems_verified".into(), Value::Num(theorems as f64)),
        ("results".into(), Value::Array(results)),
        ("wall_ms".into(), Value::Num(t0.elapsed().as_secs_f64() * 1000.0)),
    ]);
    json_min::to_string(&doc)
}

fn failed_row(p: &Prepared, err: &str) -> Value {
    Value::Object(vec![
        ("file".into(), Value::Str(p.src_path.to_string_lossy().to_string())),
        ("mode".into(), Value::Str(if p.stmt_path.is_some() { "verify-proof" } else { "check-forbid-sorry" }.to_string())),
        ("sha256".into(), Value::Str(p.src_sha.clone())),
        ("okay".into(), Value::Bool(false)),
        ("theorem_count".into(), Value::Num(0.0)),
        ("axioms_used".into(), Value::Array(Vec::new())),
        ("failed_declarations".into(), Value::Array(vec![Value::Str("<shard-error>".into())])),
        ("errors".into(), Value::Array(vec![Value::Str(err.to_string())])),
        ("tool_errors".into(), Value::Array(Vec::new())),
        ("elapsed_ms".into(), Value::Num(0.0)),
    ])
}

fn audit_to_row(p: &Prepared, audit: Option<&Value>, strict: bool) -> Value {
    let file = p.src_path.to_string_lossy().to_string();
    let Some(a) = audit else {
        return failed_row(p, "daemon returned no audit record");
    };
    let mode = a.get("mode").and_then(|v| v.as_str()).unwrap_or("verify").to_string();
    let decls = a
        .get("declarations")
        .and_then(|v| v.as_array())
        .map(|arr| arr.to_vec())
        .unwrap_or_default();
    let stmt_errs = arr_strs(a.get("statement_errors"));
    let cand_errs = arr_strs(a.get("candidate_errors"));
    let failed_decls = arr_strs(a.get("failed_declarations"));
    let mut axioms: Vec<String> = Vec::new();
    let mut tool_errs: Vec<String> = Vec::new();

    let (thm_count, elapsed_ms) = if mode == "check" {
        let mut thm = 0usize;
        for d in &decls {
            if d.get("kind").and_then(|v| v.as_str()) == Some("theorem") {
                thm += 1;
            }
            collect_axioms(d, &mut axioms);
        }
        tool_errs.extend(arr_strs(a.get("tool_errors")));
        if thm == 0 && cand_errs.is_empty() {
            tool_errs.push("File contains 0 theorem declarations".to_string());
        }
        (thm, a.get("elapsed_ms").and_then(|v| v.as_f64()).unwrap_or(0.0))
    } else {
        let thm = a.get("theorem_count").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        for d in &decls {
            tool_errs.extend(arr_strs(d.get("reasons")));
            collect_axioms(d, &mut axioms);
        }
        if thm == 0 {
            tool_errs.push("Formal statement contains 0 theorem declarations".to_string());
        }
        let ms = a.get("formal_statement_ms").and_then(|v| v.as_f64()).unwrap_or(0.0)
            + a.get("candidate_ms").and_then(|v| v.as_f64()).unwrap_or(0.0)
            + a.get("declarations_ms").and_then(|v| v.as_f64()).unwrap_or(0.0);
        (thm, ms)
    };

    let mut okay = thm_count > 0 && stmt_errs.is_empty() && cand_errs.is_empty() && failed_decls.is_empty() && tool_errs.is_empty();
    if strict && okay {
        // Strict mode: no sorryAx and only standard Lean axioms anywhere.
        let bad = axioms.iter().any(|ax| ax == "sorryAx" || !STANDARD_AXIOMS.contains(&ax.as_str()));
        if bad {
            okay = false;
        }
    }
    axioms.sort();
    axioms.dedup();

    let errors: Vec<Value> = stmt_errs.iter().chain(cand_errs.iter()).map(|s| Value::Str(s.clone())).collect();
    Value::Object(vec![
        ("file".into(), Value::Str(file)),
        ("mode".into(), Value::Str(if p.stmt_path.is_some() { "verify-proof" } else { "check-forbid-sorry" }.to_string())),
        ("sha256".into(), Value::Str(p.src_sha.clone())),
        ("okay".into(), Value::Bool(okay)),
        ("theorem_count".into(), Value::Num(thm_count as f64)),
        ("axioms_used".into(), Value::Array(axioms.into_iter().map(Value::Str).collect())),
        ("failed_declarations".into(), Value::Array(failed_decls.into_iter().map(Value::Str).collect())),
        ("errors".into(), Value::Array(errors)),
        ("tool_errors".into(), Value::Array(tool_errs.into_iter().map(Value::Str).collect())),
        ("elapsed_ms".into(), Value::Num(elapsed_ms)),
    ])
}

fn collect_axioms(decl: &Value, out: &mut Vec<String>) {
    if let Some(axs) = decl.get("axioms").and_then(|v| v.as_array()) {
        for ax in axs {
            if let Some(s) = ax.as_str() {
                out.push(s.to_string());
            }
        }
    }
}

fn arr_strs(v: Option<&Value>) -> Vec<String> {
    v.and_then(|x| x.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// OpenMLCore catalog introspection
// ---------------------------------------------------------------------------

pub const CORE_ROOT: &str = "./lean/OpenMLCore";

fn scan_lean_dir(root: &Path, promoted: bool, modules: &mut Vec<String>, theorems: &mut Vec<String>) {
    let entries = match std::fs::read_dir(root) {
        Ok(e) => e,
        Err(_) => return,
    };
    let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
    paths.sort();
    for p in paths {
        let is_dir = p.is_dir();
        let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        if is_dir {
            if name == "Promoted" && !promoted {
                scan_lean_dir(&p, true, modules, theorems);
            }
            continue;
        }
        if !name.ends_with(".lean") {
            continue;
        }
        let rel = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().to_string();
        modules.push(rel.clone());
        if let Ok(src) = std::fs::read_to_string(&p) {
            for line in src.lines() {
                let t = line.trim_start();
                let rest = if let Some(r) = t.strip_prefix("theorem ") {
                    r
                } else if let Some(r) = t.strip_prefix("lemma ") {
                    r
                } else {
                    continue;
                };
                let thm: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '\'' || *c == '.')
                    .collect();
                if !thm.is_empty() {
                    theorems.push(if promoted { format!("Promoted/{thm}") } else { thm });
                }
            }
        }
    }
}

/// `ml-genius-rs core-library`: direct Rust scan of the OpenMLCore tree +
/// `.olean` presence + daemon reachability. Clean JSON:
/// `ready`, `daemon_up`, `modules`, `theorems`, `promoted`, `wall_ms`.
pub fn core_library_json() -> String {
    let t0 = Instant::now();
    let root = Path::new(CORE_ROOT);
    let core_dir = root.join("OpenMLCore");
    let mut modules: Vec<String> = Vec::new();
    let mut theorems: Vec<String> = Vec::new();
    scan_lean_dir(&core_dir, false, &mut modules, &mut theorems);
    let promoted_files: Vec<String> = modules.iter().filter(|m| m.starts_with("Promoted/")).cloned().collect();

    let olean_dir = root.join(".lake/build/lib/lean");
    let olean_root = olean_dir.join("OpenMLCore.olean").is_file();
    let olean_modules: usize = modules
        .iter()
        .filter(|m| olean_dir.join(format!("OpenMLCore/{}.olean", m.trim_start_matches("Promoted/").trim_end_matches(".lean"))).is_file()
            || olean_dir.join(format!("OpenMLCore/{m}.olean")).is_file())
        .count();

    let up = daemon_up();
    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.formal_flow.core_library/v1".into())),
        ("engine".into(), Value::Str("rust-ml-genius-parallel".into())),
        ("offline".into(), Value::Bool(true)),
        ("cloud_egress".into(), Value::Bool(false)),
        ("generated_utc".into(), Value::Str(crate::formal_scan::utc_now())),
        ("root".into(), Value::Str(root.to_string_lossy().to_string())),
        ("ready".into(), Value::Bool(up && olean_root)),
        ("all_compiled_ready".into(), Value::Bool(up && olean_root)),
        ("daemon_up".into(), Value::Bool(up)),
        ("socket".into(), Value::Str(socket_path().to_string_lossy().to_string())),
        ("olean_root_present".into(), Value::Bool(olean_root)),
        ("modules".into(), Value::Num(modules.len() as f64)),
        ("module_files".into(), Value::Array(modules.into_iter().map(Value::Str).collect())),
        ("modules_with_olean".into(), Value::Num(olean_modules as f64)),
        ("theorems".into(), Value::Num(theorems.len() as f64)),
        ("theorem_names".into(), Value::Array(theorems.into_iter().take(500).map(Value::Str).collect())),
        ("promoted".into(), Value::Array(promoted_files.into_iter().map(Value::Str).collect())),
        ("wall_ms".into(), Value::Num(t0.elapsed().as_secs_f64() * 1000.0)),
    ]);
    json_min::to_string(&doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_imports_keeps_openml_core() {
        let src = "import OpenMLCore.PhysicsDynamics\ntheorem t : (1 : Nat) + 1 = 2 := rfl\n";
        assert_eq!(normalize_imports(src), src);
        let src2 = "import SomethingElse\ntheorem t : (1 : Nat) + 1 = 2 := rfl\n";
        let n = normalize_imports(src2);
        assert!(n.starts_with("import Mathlib"));
        assert!(n.contains("theorem t"));
        assert!(!n.contains("SomethingElse"));
    }

    #[test]
    fn sha256_known_vector() {
        // FIPS 180-4 test vector.
        assert_eq!(sha256_hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(sha256_hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    }

    #[test]
    fn socket_path_default_has_uid_or_fallback() {
        let p = socket_path();
        let s = p.to_string_lossy().to_string();
        assert!(s.starts_with("/tmp/lean-local-") && s.ends_with(".sock"), "got {s}");
    }

    #[test]
    fn core_library_json_structure() {
        let j = core_library_json();
        let v = json_min::parse(&j).expect("core-library JSON parses");
        assert!(v.get("ready").and_then(|x| x.as_bool()).is_some());
        assert!(v.get("daemon_up").and_then(|x| x.as_bool()).is_some());
        assert!(v.get("wall_ms").and_then(|x| x.as_f64()).is_some());
        assert!(v.get("promoted").and_then(|x| x.as_array()).is_some());
    }
}