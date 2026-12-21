// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! Zero-dependency minimal JSON value model: parser + serializer.
//!
//! Supports the full JSON grammar we need for eval-progress files, daemon
//! audit records, and CLI output: objects (insertion-ordered), arrays,
//! strings (with `\uXXXX` escapes), numbers (f64), bools, null.

use std::fmt::Write as _;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Array(Vec<Value>),
    Object(Vec<(String, Value)>),
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        match self {
            Value::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Num(x) => Some(*x),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    /// Float -> JSON number: integers print without a decimal point,
    /// everything else uses Rust's shortest round-trip `Display`.
    pub fn num_to_string(x: f64) -> String {
        if x.is_finite() && x.fract() == 0.0 && x.abs() < 9.0e15 {
            format!("{}", x as i64)
        } else if x.is_finite() {
            format!("{}", x)
        } else if x.is_nan() {
            "null".to_string()
        } else {
            "null".to_string()
        }
    }
}

/// Serialize a `Value` to compact JSON.
pub fn to_string(v: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, v);
    out
}

/// Serialize a `Value` to indented (2-space) JSON, for receipt files and
/// human-facing CLI output.
pub fn to_string_pretty(v: &Value) -> String {
    let mut out = String::new();
    write_value_pretty(&mut out, v, 0);
    out
}

fn indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

fn write_value_pretty(out: &mut String, v: &Value, depth: usize) {
    match v {
        Value::Array(items) if !items.is_empty() => {
            out.push_str("[\n");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('\n');
                indent(out, depth + 1);
                write_value_pretty(out, item, depth + 1);
            }
            out.push('\n');
            indent(out, depth);
            out.push(']');
        }
        Value::Object(entries) if !entries.is_empty() => {
            out.push_str("{\n");
            for (i, (k, val)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('\n');
                indent(out, depth + 1);
                write_string(out, k);
                out.push_str(": ");
                write_value_pretty(out, val, depth + 1);
            }
            out.push('\n');
            indent(out, depth);
            out.push('}');
        }
        _ => write_value(out, v),
    }
}

fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_value(out: &mut String, v: &Value) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Num(x) => out.push_str(&Value::num_to_string(*x)),
        Value::Str(s) => write_string(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(out, item);
            }
            out.push(']');
        }
        Value::Object(entries) => {
            out.push('{');
            for (i, (k, val)) in entries.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_string(out, k);
                out.push(':');
                write_value(out, val);
            }
            out.push('}');
        }
    }
}

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------

pub fn parse(input: &str) -> Result<Value, String> {
    let bytes = input.as_bytes();
    let mut p = Parser { s: bytes, i: 0 };
    p.skip_ws();
    let v = p.parse_value()?;
    p.skip_ws();
    if p.i != bytes.len() {
        return Err(format!("trailing data at byte {}", p.i));
    }
    Ok(v)
}

/// Lenient JSONL: parse each non-empty line independently, skipping bad lines.
pub fn parse_jsonl(input: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for line in input.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(v) = parse(t) {
            out.push(v);
        }
    }
    out
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    fn parse_value(&mut self) -> Result<Value, String> {
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => Ok(Value::Str(self.parse_string()?)),
            Some(b't') => self.parse_lit("true", Value::Bool(true)),
            Some(b'f') => self.parse_lit("false", Value::Bool(false)),
            Some(b'n') => self.parse_lit("null", Value::Null),
            Some(c) if c == b'-' || c.is_ascii_digit() => self.parse_number(),
            _ => Err(format!("unexpected byte {:?} at {}", self.peek(), self.i)),
        }
    }

    fn parse_lit(&mut self, lit: &str, v: Value) -> Result<Value, String> {
        if self.s[self.i..].starts_with(lit.as_bytes()) {
            self.i += lit.len();
            Ok(v)
        } else {
            Err(format!("bad literal at {}", self.i))
        }
    }

    fn parse_number(&mut self) -> Result<Value, String> {
        let start = self.i;
        if self.peek() == Some(b'-') {
            self.i += 1;
        }
        while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
            self.i += 1;
        }
        if self.peek() == Some(b'.') {
            self.i += 1;
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        let txt = std::str::from_utf8(&self.s[start..self.i]).map_err(|e| e.to_string())?;
        txt.parse::<f64>()
            .map(Value::Num)
            .map_err(|e| format!("bad number {txt:?}: {e}"))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        debug_assert_eq!(self.peek(), Some(b'"'));
        self.i += 1;
        let mut out = String::new();
        loop {
            let c = self.peek().ok_or_else(|| "unterminated string".to_string())?;
            self.i += 1;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = self.peek().ok_or_else(|| "unterminated escape".to_string())?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'u' => {
                            let cp = self.parse_hex4()?;
                            // Combine surrogate pairs when present.
                            if (0xD800..0xDC00).contains(&cp) {
                                if self.peek() == Some(b'\\')
                                    && self.s.get(self.i + 1) == Some(&b'u')
                                {
                                    self.i += 2; // skip '\u' prefix of the low surrogate
                                    let lo = self.parse_hex4()?;
                                    if (0xDC00..0xE000).contains(&lo) {
                                        let combined =
                                            0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                                        out.push(
                                            char::from_u32(combined)
                                                .unwrap_or('\u{fffd}'),
                                        );
                                        continue;
                                    }
                                }
                                out.push('\u{fffd}');
                            } else {
                                out.push(char::from_u32(cp).unwrap_or('\u{fffd}'));
                            }
                        }
                        _ => return Err(format!("bad escape \\{} at {}", e, self.i)),
                    }
                }
                _ => {
                    // Re-assemble UTF-8 sequences manually.
                    self.i -= 1;
                    let start = self.i;
                    let len = utf8_len(c);
                    self.i = (start + len).min(self.s.len());
                    let chunk = std::str::from_utf8(&self.s[start..self.i])
                        .map_err(|e| e.to_string())?;
                    out.push_str(chunk);
                }
            }
        }
        Ok(out)
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.s.len() {
            return Err("truncated \\u escape".into());
        }
        let txt = std::str::from_utf8(&self.s[self.i..self.i + 4]).map_err(|e| e.to_string())?;
        let v = u32::from_str_radix(txt, 16).map_err(|e| format!("bad \\u{txt}: {e}"))?;
        self.i += 4;
        Ok(v)
    }

    fn parse_array(&mut self) -> Result<Value, String> {
        self.i += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Value::Array(items));
        }
        loop {
            self.skip_ws();
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                }
                Some(b']') => {
                    self.i += 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err(format!("expected , or ] at {}", self.i)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Value, String> {
        self.i += 1; // '{'
        let mut entries: Vec<(String, Value)> = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Value::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(format!("expected string key at {}", self.i));
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected : at {}", self.i));
            }
            self.i += 1;
            self.skip_ws();
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.i += 1;
                }
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Value::Object(entries));
                }
                _ => return Err(format!("expected , or }} at {}", self.i)),
            }
        }
    }
}

fn utf8_len(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first >> 5 == 0b110 {
        2
    } else if first >> 4 == 0b1110 {
        3
    } else if first >> 3 == 0b11110 {
        4
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_primitives() {
        let src = r#"{"a": [1, 2.5, -3e2, true, false, null], "s": "he\u006clo\n\u0022,", "b": {"c": 1}}"#;
        let v = parse(src).expect("parse");
        let s = to_string(&v);
        let v2 = parse(&s).expect("reparse");
        assert_eq!(v, v2);
        assert_eq!(v.get("a").and_then(|a| a.as_array()).map(|a| a.len()), Some(6));
        assert_eq!(v.get("s").and_then(|x| x.as_str()), Some("hello\n\","));
        assert_eq!(v.get("b").and_then(|b| b.get("c")).and_then(|c| c.as_f64()), Some(1.0));
    }

    #[test]
    fn number_formatting() {
        assert_eq!(Value::num_to_string(2.0), "2");
        assert_eq!(Value::num_to_string(-0.5), "-0.5");
        assert_eq!(Value::num_to_string(f64::NAN), "null");
        assert_eq!(Value::num_to_string(1.0e100), format!("{}", 1.0e100f64));
    }

    #[test]
    fn jsonl_lenient() {
        let vs = parse_jsonl("{bad}\n{\"ok\": 1}\nnot json\n");
        assert_eq!(vs.len(), 1);
        assert_eq!(vs[0].get("ok").and_then(|v| v.as_f64()), Some(1.0));
    }

    #[test]
    fn unicode_escape_pair() {
        let v = parse("\"\\ud83c\\udf3f\"").expect("parse");
        assert_eq!(v.as_str(), Some("\u{1f33f}"));
    }
}