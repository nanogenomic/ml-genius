// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! Pure-Rust invariant / immunity primitives (Bead `oss-core`, FM-IO-06 /
//! FM-NUM-01 / FM-SCHEMA-10 hardening).
//!
//! - [`atomic_write_bytes`] — unique temp file in the destination directory +
//!   `write_all` + `sync_all` + atomic `rename` (torn-write immune).
//! - [`read_file_bounded`] — size-capped reader (16 MiB default cap) that
//!   fails closed on oversized / non-UTF-8 input (unbounded-read immunity).
//! - [`neumaier_sum`] — compensated (Neumaier) floating-point summation
//!   resisting catastrophic cancellation.
//! - [`scaled_l2_norm`] — overflow-safe L2 norm via max-abs rescaling, so
//!   `1e200`-magnitude vectors never overflow to `Inf`.
//! - [`validate_schema_contract`] — deterministic canonical-key validator for
//!   every `openml.*` schema this crate emits (Python parity contract).

use crate::json_min::Value;
use std::fs::{File, OpenOptions};
use std::io::{self, ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Hard cap for any file read by this crate (FM-IO-06: unbounded reads).
pub const MAX_SCAN_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Atomic directory fsync helper is best-effort (some filesystems reject it);
/// the rename itself is the durability boundary on Linux.
static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Write `data` to `path` atomically: a uniquely-named temp file in the
/// destination directory is written, fsynced, then `rename`d over the target.
/// Readers therefore never observe a torn/partial file (FM-IO-06).
pub fn atomic_write_bytes(path: &Path, data: &[u8]) -> io::Result<()> {
    let parent: PathBuf = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };
    std::fs::create_dir_all(&parent)?;
    let stem = path
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| "mgp".to_string());
    let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{stem}.{}.{seq}.tmp", std::process::id()));
    let tmp_alt = parent.join(format!(".{stem}.{}.{seq}.b.tmp", std::process::id()));
    let (mut file, tmp_used) = match OpenOptions::new().write(true).create_new(true).open(&tmp) {
        // Collision on the (astronomically unlikely) same pid+seq: retry once.
        Ok(f) => (f, tmp),
        Err(e) if e.kind() == ErrorKind::AlreadyExists => (
            OpenOptions::new().write(true).create_new(true).open(&tmp_alt)?,
            tmp_alt,
        ),
        Err(e) => return Err(e),
    };
    let tmp_final = match write_fsync(&mut file, data) {
        Ok(()) => tmp_used,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp_used);
            return Err(e);
        }
    };
    if let Err(e) = std::fs::rename(&tmp_final, path) {
        let _ = std::fs::remove_file(&tmp_final);
        return Err(e);
    }
    Ok(())
}

fn write_fsync(file: &mut File, data: &[u8]) -> io::Result<()> {
    file.write_all(data)?;
    file.sync_all()?;
    file.flush()?;
    Ok(())
}

/// Read a file with a hard size cap. Fails closed (Err) when the file is
/// missing, oversized (`len > max_bytes`), or not valid UTF-8. The cap is
/// enforced twice (metadata pre-check + bounded `take` read) so a TOCTOU
/// resize can never yield an unbounded read.
pub fn read_file_bounded(path: &Path, max_bytes: u64) -> io::Result<String> {
    let md = std::fs::metadata(path)?;
    if !md.is_file() {
        return Err(io::Error::new(ErrorKind::InvalidInput, format!("{} is not a file", path.display())));
    }
    if md.len() > max_bytes {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("{} exceeds bounded read cap of {max_bytes} bytes", path.display()),
        ));
    }
    let mut file = File::open(path)?;
    let mut buf: Vec<u8> = Vec::with_capacity(md.len().min(max_bytes) as usize);
    let mut limited = (&mut file).take(max_bytes.saturating_add(1));
    limited.read_to_end(&mut buf)?;
    if buf.len() as u64 > max_bytes {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            format!("{} exceeds bounded read cap of {max_bytes} bytes", path.display()),
        ));
    }
    String::from_utf8(buf).map_err(|e| io::Error::new(ErrorKind::InvalidData, e))
}

/// Neumaier (improved Kahan) compensated summation: resists catastrophic
/// cancellation, e.g. `[1e16, 1.0, -1e16, 1.0]` sums to exactly `2.0` where
/// plain left-to-right accumulation yields `0.0`.
pub fn neumaier_sum(vals: &[f64]) -> f64 {
    let mut s = 0.0f64;
    let mut c = 0.0f64; // running compensation
    for &v in vals {
        if !v.is_finite() || !s.is_finite() {
            // Non-finite inputs poison the sum; propagate deterministically.
            return f64::NAN;
        }
        let t = s + v;
        if s.abs() >= v.abs() {
            c += (s - t) + v;
        } else {
            c += (v - t) + s;
        }
        s = t;
    }
    s + c
}

/// Overflow-safe Euclidean norm via max-abs rescaling:
/// `||x|| = max|x| * sqrt(sum (x/max|x|)^2)`. A vector of `1e200` entries
/// yields a finite norm instead of `Inf`. Non-finite entries are excluded
/// from the norm (callers must fail-close on them separately).
pub fn scaled_l2_norm(vals: &[f64]) -> f64 {
    let mut max_abs = 0.0f64;
    for &x in vals {
        if x.is_finite() {
            let a = x.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let mut acc = 0.0f64;
    let mut comp = 0.0f64;
    for &x in vals {
        if !x.is_finite() {
            continue;
        }
        // Divide directly (never `x * (1.0 / max_abs)`): subnormals like 5e-324
        // overflow `1.0 / max_abs` to +Inf and poison the norm with NaN.
        let r = x / max_abs;
        let sq = r * r;
        // Neumaier accumulation for the scaled sum of squares.
        let t = acc + sq;
        if acc.abs() >= sq.abs() {
            comp += (acc - t) + sq;
        } else {
            comp += (sq - t) + acc;
        }
        acc = t;
    }
    max_abs * (acc + comp).sqrt()
}

/// Canonical required keys per schema family (FM-SCHEMA-10 contract).
fn required_keys(kind: &str) -> Option<&'static [&'static str]> {
    Some(match kind {
        "core_library" => &["ready", "all_compiled_ready", "modules", "daemon_up"],
        "formal_context" => &[
            "py_files_analyzed",
            "files_scanned",
            "components_indexed",
            "p0_count",
            "p1_count",
            "hazards",
        ],
        "eval_nongaming" => &["ok", "rows_scanned", "violations"],
        "rust_status" => &["offline", "version", "threads", "daemon", "libraries"],
        "bench_parallel" => &[
            "arms",
            "objectives",
            "samples",
            "pareto_count",
            "total_ms",
            "threads",
            "ok",
        ],
        "invariant_audit" => &[
            "files_scanned",
            "p0_count",
            "p1_count",
            "p2_count",
            "by_class",
            "findings",
            "wall_ms",
            "threads",
            "ok",
        ],
        _ => return None,
    })
}

/// Validate that `v` carries every canonical key of schema family `kind`.
/// Returns `Err(missing_keys)` — deterministic and fail-closed on unknown
/// kinds. Numeric keys must parse as finite floats; array/object keys must be
/// containers.
pub fn validate_schema_contract(kind: &str, v: &Value) -> Result<(), Vec<String>> {
    let Some(keys) = required_keys(kind) else {
        return Err(vec![format!("unknown schema kind '{kind}'")]);
    };
    let mut errors: Vec<String> = Vec::new();
    for key in keys {
        match v.get(key) {
            None => errors.push(format!("missing key '{key}'")),
            Some(val) => {
                // `ready`/`daemon_up` are booleans; container keys must be
                // arrays/objects; the rest must be finite JSON numbers.
                let ok = match *key {
                    "ready" | "daemon_up" | "all_compiled_ready" | "ok" | "offline" => val.as_bool().is_some(),
                    "hazards" | "violations" | "by_class" | "findings" => {
                        matches!(val, Value::Array(_) | Value::Object(_))
                    }
                    "daemon" | "libraries" => matches!(val, Value::Object(_)),
                    _ => val.as_f64().map(|x| x.is_finite()).unwrap_or(false),
                };
                if !ok {
                    errors.push(format!("key '{key}' has wrong type"));
                }
            }
        }
    }
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neumaier_resists_cancellation() {
        let vals = [1e16f64, 1.0, -1e16, 1.0];
        assert_eq!(neumaier_sum(&vals), 2.0);
        // Plain left-to-right summation drops BOTH trailing 1.0 terms here
        // (ulp(1e16) == 2.0), yielding 1.0 instead of the exact 2.0.
        let naive: f64 = vals.iter().fold(0.0, |a, &b| a + b);
        assert_eq!(naive, 1.0);
        assert_eq!(neumaier_sum(&[]), 0.0);
        assert_eq!(neumaier_sum(&[1.0, 2.0, 3.0]), 6.0);
        assert!(neumaier_sum(&[f64::NAN, 1.0]).is_nan());
    }

    #[test]
    fn scaled_l2_norm_is_overflow_safe() {
        let vals = [1e200f64, -1e200, 1e200];
        let n = scaled_l2_norm(&vals);
        assert!(n.is_finite(), "norm must stay finite, got {n}");
        assert!(n > 1e199);
        // Naive squares would overflow to Inf.
        let naive: f64 = vals.iter().map(|x| x * x).fold(0.0, |a, b| a + b);
        assert!(naive.is_infinite());
        assert_eq!(scaled_l2_norm(&[]), 0.0);
        assert_eq!(scaled_l2_norm(&[0.0, 0.0]), 0.0);
        assert_eq!(scaled_l2_norm(&[3.0, 4.0]), 5.0);
        // Non-finite entries excluded from norm.
        assert_eq!(scaled_l2_norm(&[f64::NAN, 3.0, 4.0]), 5.0);
    }

    #[test]
    fn atomic_write_roundtrip_is_atomic() {
        let dir = std::env::temp_dir().join(format!("mgp-atomic-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("out.json");
        let data = b"{\"ok\":true}\n";
        atomic_write_bytes(&p, data).unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), data);
        // Overwrite atomically again.
        atomic_write_bytes(&p, b"{}").unwrap();
        assert_eq!(std::fs::read(&p).unwrap(), b"{}");
        // No leftover temp files.
        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temp files leaked: {leftovers:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn bounded_read_fails_closed_on_oversize() {
        let dir = std::env::temp_dir().join(format!("mgp-bounded-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("big.txt");
        std::fs::write(&p, vec![b'x'; 1024]).unwrap();
        assert!(read_file_bounded(&p, 16).is_err());
        let ok = read_file_bounded(&p, 1024).unwrap();
        assert_eq!(ok.len(), 1024);
        assert!(read_file_bounded(&dir.join("missing.txt"), 1024).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn schema_contract_validates_required_keys() {
        let good = Value::Object(vec![
            ("ready".into(), Value::Bool(true)),
            ("all_compiled_ready".into(), Value::Bool(true)),
            ("modules".into(), Value::Num(0.0)),
            ("daemon_up".into(), Value::Bool(false)),
        ]);
        assert!(validate_schema_contract("core_library", &good).is_ok());
        let bad = Value::Object(vec![("ready".into(), Value::Bool(true))]);
        let errs = validate_schema_contract("core_library", &bad).unwrap_err();
        assert_eq!(errs.len(), 3);
        assert!(validate_schema_contract("no_such_kind", &good).is_err());
    }
}