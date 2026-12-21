// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! Pure-std zero-crate `.safetensors` binary checkpoint auditor (Bead `oss-core`).
//!
//! Reads the 8-byte little-endian header length + JSON metadata directly without
//! Python, PyTorch, or unsafe pickle deserialization. Decodes `F32`, `F64`, `F16`,
//! and `BF16` weight tensors in parallel across scoped threads using
//! `kernels::derivative_health_audit` (detecting NaN, Inf, exact-zero dead heads,
//! subnormals, and exploding norms in milliseconds).

use crate::json_min::{self, Value};
use crate::kernels::derivative_health_audit;
use crate::parallel::par_map;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::Instant;

const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;
const MAX_TENSOR_BYTES: usize = 512 * 1024 * 1024;

#[inline]
fn bf16_to_f64(bits: u16) -> f64 {
    f32::from_bits((bits as u32) << 16) as f64
}

#[inline]
fn f16_to_f64(bits: u16) -> f64 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            let f_exp = (e + 127) as u32;
            (sign << 31) | (f_exp << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xFF << 23) | (mant << 13)
    } else {
        let f_exp = exp + (127 - 15);
        (sign << 31) | (f_exp << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits) as f64
}

#[derive(Clone)]
struct TensorEntry {
    name: String,
    dtype: String,
    start: usize,
    end: usize,
}

#[derive(Clone, Default)]
struct TensorAuditRow {
    name: String,
    dtype: String,
    numel: usize,
    nan_count: u64,
    inf_count: u64,
    exact_zero_count: u64,
    l2_norm: f64,
    is_dead_zero: bool,
    has_nonfinite: bool,
    exploding: bool,
}

fn decode_tensor_f64(dtype: &str, bytes: &[u8]) -> Option<Vec<f64>> {
    match dtype {
        "F32" => {
            if bytes.len() % 4 != 0 {
                return None;
            }
            let n = bytes.len() / 4;
            let mut out = Vec::with_capacity(n);
            for ch in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as f64);
            }
            Some(out)
        }
        "F64" => {
            if bytes.len() % 8 != 0 {
                return None;
            }
            let n = bytes.len() / 8;
            let mut out = Vec::with_capacity(n);
            for ch in bytes.chunks_exact(8) {
                out.push(f64::from_le_bytes([
                    ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                ]));
            }
            Some(out)
        }
        "BF16" => {
            if bytes.len() % 2 != 0 {
                return None;
            }
            let n = bytes.len() / 2;
            let mut out = Vec::with_capacity(n);
            for ch in bytes.chunks_exact(2) {
                out.push(bf16_to_f64(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Some(out)
        }
        "F16" => {
            if bytes.len() % 2 != 0 {
                return None;
            }
            let n = bytes.len() / 2;
            let mut out = Vec::with_capacity(n);
            for ch in bytes.chunks_exact(2) {
                out.push(f16_to_f64(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Some(out)
        }
        _ => None, // integer/bool metadata tensors skipped cleanly
    }
}

/// Audit a `.safetensors` file in parallel; returns `(ok, json_string, p0_violations)`.
pub fn audit_safetensors_file(path: &Path) -> (bool, String, usize) {
    let t0 = Instant::now();
    let fail_doc = |code: &str, msg: String| {
        let doc = Value::Object(vec![
            ("schema".into(), Value::Str("openml.ml_genius.safetensors_audit/v1".into())),
            ("engine".into(), Value::Str("rust-ml-genius-parallel".into())),
            ("ok".into(), Value::Bool(false)),
            ("exit_code".into(), Value::Num(4.0)),
            ("path".into(), Value::Str(path.to_string_lossy().to_string())),
            ("error_code".into(), Value::Str(code.to_string())),
            ("error".into(), Value::Str(msg)),
            ("wall_ms".into(), Value::Num(t0.elapsed().as_secs_f64() * 1000.0)),
        ]);
        (false, json_min::to_string(&doc), 1usize)
    };

    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(e) => return fail_doc("OPEN_FAILED", format!("{e}")),
    };
    let file_len = match file.metadata() {
        Ok(m) => m.len(),
        Err(e) => return fail_doc("STAT_FAILED", format!("{e}")),
    };
    if file_len < 8 {
        return fail_doc("TRUNCATED_HEADER", "file shorter than 8-byte safetensors header length".into());
    }
    let mut len_buf = [0u8; 8];
    if let Err(e) = file.read_exact(&mut len_buf) {
        return fail_doc("READ_HEADER_LEN_FAILED", format!("{e}"));
    }
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES || 8u64.saturating_add(header_len) > file_len {
        return fail_doc("INVALID_HEADER_LEN", format!("header_len={header_len} exceeds bounds (file_len={file_len})"));
    }
    let mut hdr_bytes = vec![0u8; header_len as usize];
    if let Err(e) = file.read_exact(&mut hdr_bytes) {
        return fail_doc("READ_HEADER_FAILED", format!("{e}"));
    }
    let hdr_str = match String::from_utf8(hdr_bytes) {
        Ok(s) => s,
        Err(e) => return fail_doc("HEADER_UTF8_ERROR", format!("{e}")),
    };
    let hdr_val = match json_min::parse(&hdr_str) {
        Ok(v) => v,
        Err(e) => return fail_doc("HEADER_JSON_ERROR", e),
    };
    let obj = match hdr_val {
        Value::Object(entries) => entries,
        _ => return fail_doc("HEADER_NOT_OBJECT", "safetensors header must be a JSON object".into()),
    };

    let data_base = 8u64 + header_len;
    let data_len = (file_len - data_base) as usize;
    let mut entries: Vec<TensorEntry> = Vec::new();
    for (name, v) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = v.get("dtype").and_then(|x| x.as_str()).unwrap_or("").to_string();
        let offsets = match v.get("data_offsets") {
            Some(Value::Array(arr)) if arr.len() == 2 => {
                let s = arr[0].as_f64().unwrap_or(-1.0);
                let e = arr[1].as_f64().unwrap_or(-1.0);
                if s < 0.0 || e < s || (e as usize) > data_len {
                    return fail_doc("INVALID_DATA_OFFSETS", format!("tensor {name} offsets [{s}, {e}] out of bounds ({data_len})"));
                }
                (s as usize, e as usize)
            }
            _ => return fail_doc("MISSING_DATA_OFFSETS", format!("tensor {name} missing data_offsets")),
        };
        entries.push(TensorEntry {
            name,
            dtype,
            start: offsets.0,
            end: offsets.1,
        });
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));

    let mut payload = vec![0u8; data_len.min(MAX_TENSOR_BYTES)];
    if data_len <= MAX_TENSOR_BYTES {
        if let Err(e) = file.seek(SeekFrom::Start(data_base)).and_then(|_| file.read_exact(&mut payload)) {
            return fail_doc("READ_DATA_FAILED", format!("{e}"));
        }
    } else {
        return fail_doc("FILE_TOO_LARGE_FOR_INMEM", format!("data payload {data_len} > {MAX_TENSOR_BYTES} cap"));
    }

    let rows: Vec<TensorAuditRow> = par_map(entries.len(), 1, |idx| {
        let ent = &entries[idx];
        let slice = &payload[ent.start..ent.end];
        let Some(vals) = decode_tensor_f64(&ent.dtype, slice) else {
            return TensorAuditRow {
                name: ent.name.clone(),
                dtype: ent.dtype.clone(),
                numel: 0,
                ..TensorAuditRow::default()
            };
        };
        let n = vals.len();
        let m = derivative_health_audit(&vals, None);
        let nan_c = m[0] as u64;
        let inf_c = m[1] as u64;
        let zero_c = m[2] as u64;
        let l2 = m[4];
        let is_bias_or_norm = ent.name.ends_with(".bias") || ent.name.contains("norm") || ent.name.contains("gate");
        let is_dead = n >= 4 && zero_c == n as u64 && !is_bias_or_norm;
        TensorAuditRow {
            name: ent.name.clone(),
            dtype: ent.dtype.clone(),
            numel: n,
            nan_count: nan_c,
            inf_count: inf_c,
            exact_zero_count: zero_c,
            l2_norm: l2,
            is_dead_zero: is_dead,
            has_nonfinite: nan_c > 0 || inf_c > 0,
            exploding: l2 > 1e6,
        }
    });

    let mut nonfinite_tensors: Vec<Value> = Vec::new();
    let mut dead_zero_tensors: Vec<Value> = Vec::new();
    let mut exploding_tensors: Vec<Value> = Vec::new();
    let mut audited = 0usize;
    let mut total_params: u64 = 0;

    for r in &rows {
        if r.numel == 0 {
            continue;
        }
        audited += 1;
        total_params += r.numel as u64;
        if r.has_nonfinite {
            nonfinite_tensors.push(Value::Str(r.name.clone()));
        }
        if r.is_dead_zero {
            dead_zero_tensors.push(Value::Str(r.name.clone()));
        }
        if r.exploding {
            exploding_tensors.push(Value::Str(r.name.clone()));
        }
    }

    let p0 = nonfinite_tensors.len() + dead_zero_tensors.len() + exploding_tensors.len();
    let ok = p0 == 0 && audited > 0;
    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius.safetensors_audit/v1".into())),
        ("engine".into(), Value::Str("rust-ml-genius-parallel".into())),
        ("offline".into(), Value::Bool(true)),
        ("ok".into(), Value::Bool(ok)),
        ("exit_code".into(), Value::Num(if ok { 0.0 } else { 4.0 })),
        ("path".into(), Value::Str(path.to_string_lossy().to_string())),
        ("tensors_audited".into(), Value::Num(audited as f64)),
        ("total_params".into(), Value::Num(total_params as f64)),
        ("p0_violations".into(), Value::Num(p0 as f64)),
        ("nonfinite_tensors".into(), Value::Array(nonfinite_tensors)),
        ("exact_zero_weight_tensors".into(), Value::Array(dead_zero_tensors)),
        ("exploding_tensors".into(), Value::Array(exploding_tensors)),
        ("wall_ms".into(), Value::Num(t0.elapsed().as_secs_f64() * 1000.0)),
    ]);
    (ok, json_min::to_string(&doc), p0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_test_safetensors(path: &Path, tensors: &[(&str, &str, &[u8])]) {
        let mut offset = 0usize;
        let mut hdr_parts = Vec::new();
        for (name, dtype, bytes) in tensors {
            let end = offset + bytes.len();
            let elem_sz = match *dtype {
                "F64" => 8,
                "F32" => 4,
                _ => 2,
            };
            let n = bytes.len() / elem_sz;
            hdr_parts.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{n}],\"data_offsets\":[{offset},{end}]}}"
            ));
            offset = end;
        }
        let hdr = format!("{{{}}}", hdr_parts.join(","));
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        for (_, _, bytes) in tensors {
            f.write_all(bytes).unwrap();
        }
    }

    #[test]
    fn safetensors_clean_vs_dead_head_vs_nan() {
        let dir = std::env::temp_dir();
        let ok_p = dir.join(format!("mgp_st_ok_{}.safetensors", std::process::id()));
        let mut w_ok = Vec::new();
        for x in [0.25f32, -0.5, 0.75, 1.0, -0.1, 0.3, 0.8, -0.2] {
            w_ok.extend_from_slice(&x.to_le_bytes());
        }
        // BF16 encoding of 1.0 = 0x3F80, -0.5 = 0xBF00
        let mut w_bf16 = Vec::new();
        for b in [0x3F80u16, 0xBF00, 0x4000, 0x3F00] {
            w_bf16.extend_from_slice(&b.to_le_bytes());
        }
        write_test_safetensors(&ok_p, &[("coord_head.weight", "F32", &w_ok), ("proj.weight", "BF16", &w_bf16)]);
        let (ok, js, p0) = audit_safetensors_file(&ok_p);
        let _ = std::fs::remove_file(&ok_p);
        assert!(ok && p0 == 0, "expected clean safetensors: {js}");

        // Dead all-zero weight head + NaN tensor -> MUST fail closed!
        let bad_p = dir.join(format!("mgp_st_bad_{}.safetensors", std::process::id()));
        let zeros = vec![0u8; 32]; // 8 f32 zeros
        let mut nan_b = Vec::new();
        for x in [1.0f32, f32::NAN, 0.5, -0.5] {
            nan_b.extend_from_slice(&x.to_le_bytes());
        }
        write_test_safetensors(&bad_p, &[("dead_head.weight", "F32", &zeros), ("nan_head.weight", "F32", &nan_b)]);
        let (ok2, js2, p02) = audit_safetensors_file(&bad_p);
        let _ = std::fs::remove_file(&bad_p);
        assert!(!ok2 && p02 == 2, "expected 2 P0 violations: {js2}");
    }
}
