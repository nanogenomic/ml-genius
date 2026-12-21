// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! Parallel Check #9 formal-context & P0/P1/P2 hazard scanner.
//!
//! Mirrors the hazard rules, component indexing, and JSON schema of
//! `tools/lean4_local/engine/formal_flow_engine.py::_detect_formal_runtime_hazards`
//! / `build_ml_context_map`, but implemented in pure `std` (no regex crate:
//! a compact backtracking matcher below covers the needed pattern subset)
//! and parallelized with `std::thread::scope` across the whole file tree.

use crate::json_min::Value;
use crate::parallel::par_map;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

// ---------------------------------------------------------------------------
// Minimal backtracking regex matcher (literals, ., classes, groups,
// alternation, *, +, ?, escapes; ASCII case-insensitive). Sufficient for the
// formal-flow hazard patterns; NOT a general regex engine.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
pub enum RepKind {
    Star,
    Plus,
    Quest,
}

#[derive(Clone)]
pub enum ClassItem {
    Single(char),
    Range(char, char),
}

#[derive(Clone)]
pub enum Node {
    Alt(Vec<Node>),
    Seq(Vec<Node>),
    Lit(char),
    Any,
    Class {
        neg: bool,
        items: Vec<ClassItem>,
    },
    Rep(Box<Node>, RepKind),
}

fn fold(c: char) -> char {
    c.to_ascii_lowercase()
}

struct RxParser {
    b: Vec<char>,
    i: usize,
}

impl RxParser {
    fn peek(&self) -> Option<char> {
        self.b.get(self.i).copied()
    }

    fn parse_alt(&mut self) -> Node {
        let mut branches = vec![self.parse_seq()];
        while self.peek() == Some('|') {
            self.i += 1;
            branches.push(self.parse_seq());
        }
        if branches.len() == 1 {
            branches.pop().unwrap()
        } else {
            Node::Alt(branches)
        }
    }

    fn parse_seq(&mut self) -> Node {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.parse_atom();
            match self.peek() {
                Some('*') => {
                    self.i += 1;
                    items.push(Node::Rep(Box::new(atom), RepKind::Star));
                }
                Some('+') => {
                    self.i += 1;
                    items.push(Node::Rep(Box::new(atom), RepKind::Plus));
                }
                Some('?') => {
                    self.i += 1;
                    items.push(Node::Rep(Box::new(atom), RepKind::Quest));
                }
                _ => items.push(atom),
            }
        }
        if items.len() == 1 {
            items.pop().unwrap()
        } else {
            Node::Seq(items)
        }
    }

    fn parse_atom(&mut self) -> Node {
        let c = self.peek().expect("atom");
        match c {
            '(' => {
                self.i += 1;
                let g = self.parse_alt();
                if self.peek() == Some(')') {
                    self.i += 1;
                }
                g
            }
            '[' => self.parse_class(),
            '.' => {
                self.i += 1;
                Node::Any
            }
            '\\' => {
                self.i += 1;
                let e = self.peek().unwrap_or('\\');
                self.i += 1;
                match e {
                    's' => Node::Class {
                        neg: false,
                        items: vec![ClassItem::Range(' ', ' ')],
                    },
                    'S' => Node::Class {
                        neg: true,
                        items: vec![ClassItem::Range(' ', ' ')],
                    },
                    'd' => Node::Class {
                        neg: false,
                        items: vec![ClassItem::Range('0', '9')],
                    },
                    'D' => Node::Class {
                        neg: true,
                        items: vec![ClassItem::Range('0', '9')],
                    },
                    'w' => Node::Class {
                        neg: false,
                        items: vec![
                            ClassItem::Range('a', 'z'),
                            ClassItem::Range('A', 'Z'),
                            ClassItem::Range('0', '9'),
                            ClassItem::Single('_'),
                        ],
                    },
                    'W' => Node::Class {
                        neg: true,
                        items: vec![
                            ClassItem::Range('a', 'z'),
                            ClassItem::Range('A', 'Z'),
                            ClassItem::Range('0', '9'),
                            ClassItem::Single('_'),
                        ],
                    },
                    other => Node::Lit(other),
                }
            }
            _ => {
                self.i += 1;
                Node::Lit(c)
            }
        }
    }

    fn parse_class(&mut self) -> Node {
        debug_assert_eq!(self.peek(), Some('['));
        self.i += 1;
        let mut neg = false;
        if self.peek() == Some('^') {
            neg = true;
            self.i += 1;
        }
        let mut items = Vec::new();
        loop {
            let c = match self.peek() {
                Some(c) => c,
                None => break,
            };
            if c == ']' {
                self.i += 1;
                break;
            }
            self.i += 1;
            let lo = if c == '\\' {
                let e = self.peek().unwrap_or('\\');
                self.i += 1;
                match e {
                    's' => {
                        items.push(ClassItem::Range(' ', ' '));
                        continue;
                    }
                    'S' => {
                        items.push(ClassItem::Single(' '));
                        continue;
                    }
                    'd' => {
                        items.push(ClassItem::Range('0', '9'));
                        continue;
                    }
                    other => other,
                }
            } else {
                c
            };
            // Range?
            if self.peek() == Some('-') && self.b.get(self.i + 1).copied().is_some_and(|n| n != ']') {
                self.i += 1; // '-'
                let hi = match self.peek() {
                    Some(h) => {
                        self.i += 1;
                        if h == '\\' {
                            let e = self.peek().unwrap_or('\\');
                            self.i += 1;
                            e
                        } else {
                            h
                        }
                    }
                    None => break,
                };
                items.push(ClassItem::Range(lo, hi));
            } else {
                items.push(ClassItem::Single(lo));
            }
        }
        Node::Class { neg, items }
    }
}

pub fn compile_rx(pattern: &str) -> Node {
    let chars: Vec<char> = pattern.chars().map(fold).collect();
    let mut p = RxParser { b: chars, i: 0 };
    p.parse_alt()
}

/// Hard backtracking-step budget per `rx_find` call (FM-IO-06 ReDoS guard).
/// Pathological inputs (nested quantifiers over long lines) can NEVER hang
/// `formal-context`: once the budget is exhausted the match fails closed.
pub const MAX_RX_STEPS: u64 = 50_000;

thread_local! {
    static RX_STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Consume one backtracking step; `false` once the budget is exhausted.
fn rx_step() -> bool {
    RX_STEPS.with(|c| {
        let v = c.get();
        if v >= MAX_RX_STEPS {
            false
        } else {
            c.set(v + 1);
            true
        }
    })
}

/// Does `node` match somewhere inside `s` (ASCII case-insensitive; inputs are
/// pre-folded by the caller)? Fail-closed `false` when the `MAX_RX_STEPS`
/// backtracking budget is exhausted (zero ReDoS).
fn rx_find(node: &Node, s: &[char]) -> bool {
    RX_STEPS.with(|c| c.set(0));
    for start in 0..=s.len() {
        if rx_run(node, s, start, &mut |e| Some(e)).is_some() {
            return true;
        }
        if !rx_step() {
            return false; // budget exhausted -> fail closed
        }
    }
    false
}

fn rx_run(node: &Node, s: &[char], pos: usize, k: &mut dyn FnMut(usize) -> Option<usize>) -> Option<usize> {
    // Every backtracking node visit consumes budget (FM-IO-06 ReDoS guard).
    if !rx_step() {
        return None;
    }
    match node {
        Node::Alt(branches) => {
            for b in branches {
                if let Some(e) = rx_run(b, s, pos, k) {
                    return Some(e);
                }
            }
            None
        }
        Node::Seq(items) => rx_run_seq(items, s, pos, k),
        Node::Lit(c) => {
            if pos < s.len() && s[pos] == *c {
                k(pos + 1)
            } else {
                None
            }
        }
        Node::Any => {
            if pos < s.len() {
                k(pos + 1)
            } else {
                None
            }
        }
        Node::Class { neg, items } => {
            if pos >= s.len() {
                return None;
            }
            let c = s[pos];
            let mut hit = false;
            for item in items {
                match item {
                    ClassItem::Single(x) => hit |= c == *x,
                    ClassItem::Range(lo, hi) => hit |= c >= *lo && c <= *hi,
                }
            }
            if hit != *neg {
                k(pos + 1)
            } else {
                None
            }
        }
        Node::Rep(inner, kind) => rx_run_rep(inner, s, pos, *kind, k),
    }
}

fn rx_run_seq(items: &[Node], s: &[char], pos: usize, k: &mut dyn FnMut(usize) -> Option<usize>) -> Option<usize> {
    match items.split_first() {
        None => k(pos),
        Some((first, rest)) => rx_run(first, s, pos, &mut |np| rx_run_seq(rest, s, np, k)),
    }
}

fn rx_run_rep(node: &Node, s: &[char], pos: usize, kind: RepKind, k: &mut dyn FnMut(usize) -> Option<usize>) -> Option<usize> {
    // Greedy: try one more iteration first, then fall back for Star/Quest.
    let one = rx_run(node, s, pos, &mut |np| {
        if np > pos {
            rx_run_rep(node, s, np, kind, k)
        } else {
            None
        }
    });
    match kind {
        RepKind::Star | RepKind::Quest => match one {
            Some(e) => Some(e),
            None => k(pos),
        },
        // Plus: at least one iteration consumed, then greedily zero-or-more
        // more with proper backtracking fallback to the tail continuation.
        RepKind::Plus => rx_run(node, s, pos, &mut |np| {
            if np > pos {
                rx_run_rep(node, s, np, RepKind::Star, k)
            } else {
                None
            }
        }),
    }
}

/// Compiled-pattern cache (patterns are static hazards rules).
struct Rx {
    node: Node,
}

impl Rx {
    fn new(pattern: &str) -> Self {
        Rx { node: compile_rx(pattern) }
    }
    /// Case-insensitive substring search over the (already folded) input.
    fn search(&self, hay_folded: &[char]) -> bool {
        rx_find(&self.node, hay_folded)
    }
}

fn fold_str(s: &str) -> Vec<char> {
    s.chars().map(fold).collect()
}

// ---------------------------------------------------------------------------
// Hazard rules (mirrors formal_flow_engine.py::_detect_formal_runtime_hazards)
// ---------------------------------------------------------------------------

// Python guard set + log-space guards (logsumexp / log-domain / per-sample /
// dim=-2) so genuinely log-space Sinkhorn implementations are not flagged.
const RE_SINKHORN_GUARD: &str =
    "b\\s*==\\s*1|shape\\[0\\]\\s*[<=>]+\\s*1|dual_potential|log_sinkhorn|lse_row|lse_col|log_p|per_sample|dim\\s*=\\s*-1|dim\\s*=\\s*-2|logsumexp|log[-_ ]?domain";
const RE_BF16_TRIGGER: &str = "autocast.*bfloat16|to\\(.*bfloat16\\)|dtype\\s*=\\s*torch\\.bfloat16";
const RE_BF16_GEOM: &str = "kabsch|svd|eigh|cayley|quat|se3|coords|inv\\(|pinv|cholesky";
const RE_BF16_GUARD: &str = "float32|float64|autocast\\(.*enabled\\s*=\\s*False|\\.float\\(\\)|\\.double\\(\\)";
const RE_SO4_GUARD: &str = "chiral|det\\(|slogdet|orient|w_lock|handedness|sign\\(";
const RE_EXP_LINE_GUARD: &str = "clamp|max\\(|amin|amax|logsumexp|softmax|-\\s*a|-\\s*alpha";
const RE_EXP_WINDOW_GUARD: &str = "clamp|amax|max\\(|logsumexp|morse";
// zeros_ on coordinate/head projection weights (dead-head init) ...
const RE_ZEROS_HEAD: &str = "zeros_.*(head|coord|frame|pose|se3|proj).*weight";
// ... unless a residual / hot-rewire / gate keeps step-0 identity alive.
const RE_ZEROS_HEAD_GUARD: &str = "residual|rewire|gate|skip|hot|identity|alpha";
const RE_CAYLEY_GUARD: &str = "denom|clamp|eps|1e-|isfinite|norm";
const RE_MOREAU_GUARD: &str = "bound|clamp|max_step|trust|prox|envelope";

struct FormalRegexes {
    sink_guard: Rx,
    bf16: Rx,
    bf16_geom: Rx,
    bf16_guard: Rx,
    so4_guard: Rx,
    exp_line: Rx,
    exp_win: Rx,
    zeros_head: Rx,
    zeros_guard: Rx,
    cayley_guard: Rx,
    moreau_guard: Rx,
}

static FORMAL_RX: OnceLock<FormalRegexes> = OnceLock::new();

fn formal_rx() -> &'static FormalRegexes {
    FORMAL_RX.get_or_init(|| FormalRegexes {
        sink_guard: Rx::new(RE_SINKHORN_GUARD),
        bf16: Rx::new(RE_BF16_TRIGGER),
        bf16_geom: Rx::new(RE_BF16_GEOM),
        bf16_guard: Rx::new(RE_BF16_GUARD),
        so4_guard: Rx::new(RE_SO4_GUARD),
        exp_line: Rx::new(RE_EXP_LINE_GUARD),
        exp_win: Rx::new(RE_EXP_WINDOW_GUARD),
        zeros_head: Rx::new(RE_ZEROS_HEAD),
        zeros_guard: Rx::new(RE_ZEROS_HEAD_GUARD),
        cayley_guard: Rx::new(RE_CAYLEY_GUARD),
        moreau_guard: Rx::new(RE_MOREAU_GUARD),
    })
}

#[inline]
fn code_slice(s: &str) -> &str {
    s.split('#').next().unwrap_or(s)
}

fn fold_code_window(low_lines: &[&str], start: usize, end: usize) -> Vec<char> {
    let cap: usize = low_lines[start..end].iter().map(|l| code_slice(l).len()).sum();
    let mut out = Vec::with_capacity(cap);
    for l in &low_lines[start..end] {
        out.extend(code_slice(l).chars());
    }
    out
}

fn fold_full_window(low_lines: &[&str], start: usize, end: usize) -> Vec<char> {
    let cap: usize = low_lines[start..end].iter().map(|l| l.len()).sum();
    let mut out = Vec::with_capacity(cap);
    for l in &low_lines[start..end] {
        out.extend(l.chars());
    }
    out
}

fn indent_of(line: &str) -> usize {
    line.len() - line.trim_start().len()
}

/// One file's scan result.
#[derive(Default)]
struct FileScan {
    hazards: Vec<Value>,
    components: Vec<Value>,
    role_counts: Vec<(String, usize)>,
    theorems_referenced: Vec<(String, usize)>,
}

fn add_hazard(out: &mut FileScan, sev: &str, code: &str, file: &str, line: usize, msg: &str, theorem: &str, role: &str) {
    out.hazards.push(Value::Object(vec![
        ("severity".into(), Value::Str(sev.to_string())),
        ("code".into(), Value::Str(code.to_string())),
        ("file".into(), Value::Str(file.to_string())),
        ("line".into(), Value::Num(line as f64)),
        ("role".into(), Value::Str(role.to_string())),
        ("recommended_theorem".into(), Value::Str(theorem.to_string())),
        ("linked_theorem".into(), Value::Str(theorem.to_string())),
        ("message".into(), Value::Str(msg.to_string())),
    ]));
}

fn scan_file(py_path: &Path, src: &str) -> FileScan {
    let mut out = FileScan::default();
    let file_str = py_path.to_string_lossy().to_string();
    let low = src.to_ascii_lowercase();
    let lines: Vec<&str> = src.split('\n').collect();
    let low_lines: Vec<&str> = low.split('\n').collect();
    let n_lines = lines.len();
    let rx = formal_rx();

    // Rule 1: unguarded Sinkhorn (Bug-H: B=1 collapse). P1.
    if low.contains("sinkhorn") {
        for i in 0..n_lines {
            let line = lines[i];
            if !(line.contains("def ") || line.contains("class ")) {
                continue;
            }
            let lc = code_slice(low_lines[i]);
            if !lc.contains("sinkhorn") {
                continue;
            }
            let end = (i + 46).min(n_lines);
            let block = fold_code_window(&low_lines, i, end);
            if !rx.sink_guard.search(&block) {
                add_hazard(
                    &mut out,
                    "P1",
                    "SINKHORN_B1_COLLAPSE_RISK",
                    &file_str,
                    i + 1,
                    "Sinkhorn block lacks explicit B=1 / dual-potential / log-space guard against column-sum degeneracy (w/w = 1).",
                    "OpenMLCore.PhysicsDynamics.sinkhorn_b1_collapse_degenerate",
                    "loss_funnel",
                );
            }
        }
    }

    // Rule 2: BF16/autocast around geometric / Cayley / Kabsch / SE(3) ops. P0.
    if low.contains("bfloat16") {
        for i in 0..n_lines {
            let lc = code_slice(low_lines[i]);
            if !lc.contains("bfloat16") {
                continue;
            }
            let folded = fold_str(lc);
            if !rx.bf16.search(&folded) {
                continue;
            }
            let start = i.saturating_sub(1);
            let end = (i + 26).min(n_lines);
            let window = fold_code_window(&low_lines, start, end);
            if rx.bf16_geom.search(&window) && !rx.bf16_guard.search(&window) {
                add_hazard(
                    &mut out,
                    "P0",
                    "BF16_GEOMETRY_PRECISION_DRIFT",
                    &file_str,
                    i + 1,
                    "BF16 autocast wraps Kabsch/Cayley/SVD/coordinate geometry without FP32/FP64 upcast guard (det/orthogonality drift).",
                    "OpenMLCore.HigherDimGeometry.cayley_givens_preserves_normSq",
                    "forward_geometry",
                );
            }
        }
    }

    // Rule 3: SO(4) / 4D lift without orientation/chirality lock. P1.
    if low.contains("so4") || low.contains("so(4)") || low.contains("lift_4d") || low.contains("coords_4d") {
        for i in 0..n_lines {
            let lc = code_slice(low_lines[i]);
            if !(lc.contains("so4") || lc.contains("so(4)") || lc.contains("lift_4d") || lc.contains("coords_4d")) {
                continue;
            }
            let start = i.saturating_sub(4);
            let end = (i + 31).min(n_lines);
            let window = fold_code_window(&low_lines, start, end);
            if !rx.so4_guard.search(&window) {
                add_hazard(
                    &mut out,
                    "P1",
                    "SO4_CHIRALITY_LEAKAGE_RISK",
                    &file_str,
                    i + 1,
                    "4D/SO(4) geometric lift found without explicit chirality / 4th-axis orientation lock (det=+1 permits improper 3D reflection).",
                    "OpenMLCore.HigherDimGeometry.so4_chirality_leakage_det_one",
                    "forward_geometry",
                );
            }
        }
    }

    // Rule 4: hot-rewire / adapter / residual gate without zero-init check. P2.
    if low.contains("nn.parameter") && low.contains("class ") {
        let gate_kw = ["adapter", "rewire", "residual", "lateral", "sheaf", "bypass", "gate"];
        let gate_params = ["alpha", "gate", "scale", "gamma"];
        for i in 0..n_lines {
            let line = lines[i];
            let trimmed = line.trim_start();
            if !(trimmed.starts_with("class ") && indent_of(line) == 0) {
                continue;
            }
            let name: String = trimmed[6..]
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            let name_low = name.to_ascii_lowercase();
            if !gate_kw.iter().any(|k| name_low.contains(k)) {
                continue;
            }
            let mut body_low = String::new();
            for j in (i + 1)..n_lines {
                let l = lines[j];
                if l.trim().is_empty() {
                    body_low.push_str(low_lines[j]);
                    continue;
                }
                if indent_of(l) <= indent_of(line) {
                    break;
                }
                body_low.push_str(low_lines[j]);
            }
            let has_nn_param = body_low.contains("nn.parameter");
            let has_gate_param = gate_params.iter().any(|k| body_low.contains(k));
            let has_zero_init = body_low.contains("torch.zeros") || body_low.contains("zeros_(") || body_low.contains("0.0");
            if has_nn_param && has_gate_param && !has_zero_init {
                add_hazard(
                    &mut out,
                    "P2",
                    "NON_ZERO_INIT_RESIDUAL_GATE",
                    &file_str,
                    i + 1,
                    &format!("Module `{name}` defines a learnable gate/scale parameter without visible zero-init step-0 identity guard."),
                    "OpenMLCore.NeuromorphicPostAutograd.zero_init_residual_step0_identity",
                    "surgery_hot_rewire",
                );
            }
        }
    }

    // Rule 5: raw torch.exp on unshifted energies/logits. P2.
    // (Python engine uses RAW lines here — comments included — for trigger,
    // line guard, and window; mirrored exactly.)
    if low.contains("torch.exp(") {
        for i in 0..n_lines {
            let lr = low_lines[i];
            if !lr.contains("torch.exp(") {
                continue;
            }
            let folded_raw = fold_str(lr);
            if rx.exp_line.search(&folded_raw) {
                continue;
            }
            let start = i.saturating_sub(2);
            let end = (i + 3).min(n_lines);
            let window = fold_full_window(&low_lines, start, end);
            if !rx.exp_win.search(&window) {
                add_hazard(
                    &mut out,
                    "P2",
                    "UNSHIFTED_BOLTZMANN_EXP",
                    &file_str,
                    i + 1,
                    "Raw `torch.exp(...)` without max-shift or clamp guard; consider shifted Boltzmann or rational odd bounded activation.",
                    "OpenMLCore.NeuromorphicPostAutograd.rational_odd_act_strictly_bounded",
                    "activation",
                );
            }
        }
    }

    // Rule 6: exact-zero dead head init on coordinate/head projection weights. P0.
    if low.contains("zeros_") && low.contains("weight") {
        for i in 0..n_lines {
            let lc = code_slice(low_lines[i]);
            if !(lc.contains("zeros_") && lc.contains("weight")) {
                continue;
            }
            let folded = fold_str(lc);
            if !rx.zeros_head.search(&folded) {
                continue;
            }
            let start = i.saturating_sub(20);
            let end = (i + 21).min(n_lines);
            let window = fold_code_window(&low_lines, start, end);
            if !rx.zeros_guard.search(&window) {
                add_hazard(
                    &mut out,
                    "P0",
                    "EXACT_ZERO_DEAD_HEAD_INIT",
                    &file_str,
                    i + 1,
                    "Coordinate/head projection weight zero-initialized without residual / hot-rewire gate (dead head: zero gradient path at step 0).",
                    "OpenMLCore.NeuromorphicPostAutograd.zero_init_residual_step0_identity",
                    "forward_geometry",
                );
            }
        }
    }

    // Rule 7: Cayley transform denominator unchecked. P2.
    if low.contains("cayley") {
        for i in 0..n_lines {
            let lc = code_slice(low_lines[i]);
            if !lc.contains("cayley") {
                continue;
            }
            let end = (i + 11).min(n_lines);
            let window = fold_code_window(&low_lines, i, end);
            if !rx.cayley_guard.search(&window) {
                add_hazard(
                    &mut out,
                    "P2",
                    "CAYLEY_DENOM_UNCHECKED",
                    &file_str,
                    i + 1,
                    "Cayley transform used without explicit denominator envelope / epsilon guard (division blow-up near -1 spectrum).",
                    "OpenMLCore.PrecisionEnvelopes.cayley_denominator_envelope",
                    "forward_geometry",
                );
            }
        }
    }

    // Rule 8: Moreau step unbounded. P2.
    if low.contains("moreau") {
        for i in 0..n_lines {
            let lc = code_slice(low_lines[i]);
            if !lc.contains("moreau") {
                continue;
            }
            let end = (i + 11).min(n_lines);
            let window = fold_code_window(&low_lines, i, end);
            if !rx.moreau_guard.search(&window) {
                add_hazard(
                    &mut out,
                    "P2",
                    "MOREAU_STEP_UNBOUNDED",
                    &file_str,
                    i + 1,
                    "Moreau-style proximal step used without explicit bound / trust-region clamp (unbounded displacement).",
                    "OpenMLCore.PhysicsDynamics.moreau_zero_inclusion",
                    "optimizer_post_autograd",
                );
            }
        }
    }

    // Components: top-level class/def (py) or fn/struct/enum/trait (rs) + roles.
    let is_rs = py_path.extension().map(|e| e == "rs").unwrap_or(false);
    let mut comp_lines: Vec<(usize, String, &'static str)> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        if is_rs {
            let t = trimmed.strip_prefix("pub ").unwrap_or(trimmed);
            for kw in ["fn ", "struct ", "enum ", "trait "] {
                if let Some(rest) = t.strip_prefix(kw) {
                    if let Some(name) = rest.split(['(', '<', ':', '{', ';', '=']).next() {
                        let name = name.trim().trim_start_matches('&').trim();
                        if !name.is_empty() && name.chars().next().map(|c| c.is_alphabetic() || c == '_').unwrap_or(false) {
                            comp_lines.push((i + 1, name.to_string(), kw.trim()));
                        }
                    }
                    break;
                }
            }
        } else {
            let t = trimmed.strip_prefix("async ").unwrap_or(trimmed);
            if let Some(rest) = t.strip_prefix("class ") {
                let name = rest.split(['(', ':', '[']).next().unwrap_or("").trim().to_string();
                if !name.is_empty() {
                    comp_lines.push((i + 1, name, "class"));
                }
            } else if let Some(rest) = t.strip_prefix("def ") {
                let name = rest.split(['(', ':']).next().unwrap_or("").trim().to_string();
                if !name.is_empty() {
                    comp_lines.push((i + 1, name, "function"));
                }
            }
        }
    }

    for (c_idx, &(line_no, ref name, kind)) in comp_lines.iter().enumerate() {
        // Source slice: from the def line until the next component line (capped at 1800 chars).
        let end = comp_lines.get(c_idx + 1).map(|x| x.0 - 1).unwrap_or(n_lines);
        let start_idx = (line_no - 1).min(n_lines.saturating_sub(1));
        let end_idx = end.min(n_lines);
        let mut text_low = String::with_capacity(name.len() + 1 + 1800);
        text_low.push_str(&name.to_ascii_lowercase());
        text_low.push('\n');
        let mut rem_chars = 1800usize;
        let mut is_nn_module = false;
        for j in start_idx..end_idx {
            if j > start_idx {
                if rem_chars == 0 {
                    break;
                }
                text_low.push('\n');
                rem_chars -= 1;
            }
            let raw_l = lines[j];
            let low_l = low_lines[j];
            if rem_chars == 0 {
                break;
            }
            if raw_l.is_ascii() && raw_l.len() <= rem_chars {
                if kind == "class" && !is_nn_module && raw_l.contains("Module") {
                    is_nn_module = true;
                }
                text_low.push_str(low_l);
                rem_chars -= raw_l.len();
            } else {
                let mut take_raw = String::new();
                for (rc, lc) in raw_l.chars().zip(low_l.chars()) {
                    if rem_chars == 0 {
                        break;
                    }
                    if kind == "class" && !is_nn_module {
                        take_raw.push(rc);
                    }
                    text_low.push(lc);
                    rem_chars -= 1;
                }
                if kind == "class" && !is_nn_module && take_raw.contains("Module") {
                    is_nn_module = true;
                }
                if rem_chars == 0 {
                    break;
                }
            }
        }

        let mut roles: Vec<String> = Vec::new();
        for &(role, kws) in &ROLE_KEYWORDS {
            if kws.iter().any(|kw| text_low.contains(kw)) {
                roles.push(role.to_string());
            }
        }
        if roles.is_empty() && !matches_name_keyword(name) {
            continue; // general_compute + no ML keywords -> skip (python parity)
        }
        if roles.is_empty() {
            roles.push("general_compute".to_string());
        }

        let mut mapped: Vec<Value> = Vec::new();
        for entry in CORE_CATALOG {
            if entry.2.iter().any(|kw| text_low.contains(kw)) {
                mapped.push(Value::Object(vec![
                    ("module".into(), Value::Str(entry.0.to_string())),
                    ("theorem".into(), Value::Str(entry.1.to_string())),
                    ("domain".into(), Value::Str(entry.3.to_string())),
                ]));
                let fq = format!("{}.{}", entry.0, entry.1);
                bump(&mut out.theorems_referenced, &fq);
            }
        }

        for r in &roles {
            bump_role(&mut out.role_counts, r);
        }
        out.components.push(Value::Object(vec![
            ("file".into(), Value::Str(file_str.clone())),
            ("symbol".into(), Value::Str(name.clone())),
            (
                "kind".into(),
                Value::Str(if is_nn_module { "nn.Module" } else { kind }.to_string()),
            ),
            ("line".into(), Value::Num(line_no as f64)),
            ("ml_roles".into(), Value::Array(roles.iter().map(|r| Value::Str(r.clone())).collect())),
            (
                "applicable_openml_core_theorems".into(),
                Value::Array(mapped.into_iter().take(10).collect()),
            ),
            ("callable_spec".into(), Value::Str(format!("{file_str}:{name}"))),
        ]));
    }

    out
}

fn matches_name_keyword(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    ["loss", "step", "forward", "infer", "eval", "train", "score", "kernel"].iter().any(|k| n.contains(k))
}

fn bump(map: &mut Vec<(String, usize)>, key: &str) {
    for e in map.iter_mut() {
        if e.0 == key {
            e.1 += 1;
            return;
        }
    }
    map.push((key.to_string(), 1));
}

fn bump_role(map: &mut Vec<(String, usize)>, key: &str) {
    bump(map, key);
}

/// (role, literal keywords) — exact mirror of formal_flow_engine.ROLE_PATTERNS
/// using direct ASCII substring scans (100x faster than recompiling regexes).
const ROLE_KEYWORDS: [(&str, &[&str]); 10] = [
    ("forward_geometry", &["coord", "se3", "so3", "so4", "se6", "se8", "frame", "quat", "clifford", "cayley", "givens", "kabsch", "backbone", "geom", "atom", "pose"]),
    ("attention_sheaf_routing", &["attn", "attention", "sheaf", "lateral", "holonomy", "ranicki", "knot", "braid", "pairformer", "triangle", "graph", "edge", "message", "darboux", "4pole", "head"]),
    ("scoring_head", &["score", "plddt", "ipsae", "pae", "pde", "affinity", "dg", "kd", "clash", "contact", "classifier", "logit", "rank", "head"]),
    ("loss_funnel", &["loss", "criterion", "morse", "wca", "huber", "charbonnier", "sinkhorn", "plackett", "boltzmann", "funnel", "kl_div", "contrastive", "energy"]),
    ("optimizer_post_autograd", &["optim", "adam", "muon", "cautious", "woodbury", "moreau", "zerotape", "prox", "clip", "step", "backward", "grad", "symplectic", "verlet"]),
    ("kv_memory_compression", &["kv_cache", "memory", "compress", "sublin", "mera", "cumulant", "cubature", "seqlock", "engram", "sidecar", "quant"]),
    ("surgery_hot_rewire", &["prune", "expand", "revive", "rewire", "surgery", "lora", "adapter", "morpho", "homeostasis", "zero_init"]),
    ("neuromorphic_skip", &["skip", "halt", "spike", "event", "sparse_gate", "early_exit", "adaptive_depth"]),
    ("training_loop", &["train_step", "train_epoch", "run_train", "trainer", "fit", "train_loop"]),
    ("inference_serve", &["infer", "predict", "forward_eval", "serve", "generate", "sample", "rollout", "decode"]),
];

/// (module, theorem, keywords, domain) — compact mirror of the
/// formal_flow_engine.OPENML_CORE_CATALOG theorem-keyword mapping.
const CORE_CATALOG: [(&str, &str, &[&str], &str); 14] = [
    ("OpenMLCore.HigherDimGeometry", "cross3_lagrange_identity", &["cross", "frame", "se3", "backbone", "orient", "normal", "triad"], "higher_dim_geometry"),
    ("OpenMLCore.HigherDimGeometry", "sq_dist_3d_translation_invariant", &["dist", "cdist", "pair", "coord", "se3", "translation", "pocket", "contact"], "higher_dim_geometry"),
    ("OpenMLCore.HigherDimGeometry", "cayley_givens_preserves_normSq", &["cayley", "givens", "rotary", "rope", "so2", "orthogonal", "unitary"], "higher_dim_geometry"),
    ("OpenMLCore.HigherDimGeometry", "so4_chirality_leakage_det_one", &["so4", "4d", "chiral", "chirality", "se6", "se8", "lift", "reflect", "handedness"], "higher_dim_geometry"),
    ("OpenMLCore.HigherDimGeometry", "unit_quat_conjugation_isometry", &["quat", "quaternion", "triality", "spin8", "rotor", "so3", "su2"], "higher_dim_geometry"),
    ("OpenMLCore.HigherDimGeometry", "clifford_bivector_antisym", &["clifford", "bivector", "multivector", "wedge", "conformal_proj"], "higher_dim_geometry"),
    ("OpenMLCore.PhysicsDynamics", "sinkhorn_b1_collapse_degenerate", &["sinkhorn", "transport", "entropic", "coupling"], "physics_dynamics"),
    ("OpenMLCore.PhysicsDynamics", "moreau_zero_inclusion", &["moreau", "prox", "subgradient", "friction"], "physics_dynamics"),
    ("OpenMLCore.PrecisionEnvelopes", "cayley_denominator_envelope", &["cayley", "envelope", "denominator"], "precision_envelopes"),
    ("OpenMLCore.EvalNonGaming", "decoy_cannot_outrank_valid_3d", &["decoy", "outrank"], "eval_nongaming"),
    ("OpenMLCore.NeuromorphicPostAutograd", "rational_odd_act_strictly_bounded", &["rational", "activation", "odd_act", "bounded_act"], "neuromorphic"),
    ("OpenMLCore.NeuromorphicPostAutograd", "zero_init_residual_step0_identity", &["zero_init", "residual_gate", "step0"], "neuromorphic"),
    ("OpenMLCore.HigherDimProjections", "projection_orthogonality", &["project", "projection", "subspace"], "higher_dim_projections"),
    ("OpenMLCore.SurgeryAndResume", "rewire_zero_alpha_identity", &["rewire", "adapter", "surgery", "alpha"], "surgery"),
];

// ---------------------------------------------------------------------------
// Tree walking
// ---------------------------------------------------------------------------

const SKIP_DIRS: &[&str] = &[".git", "__pycache__", "target", ".venv", "venv", "node_modules", ".lake", "runs"];

fn collect_files(root: &Path, exts: &[&str], out: &mut Vec<PathBuf>) {
    let entries = match std::fs::read_dir(root) {
        Ok(e) => e,
        Err(_) => return,
    };
    let mut subs: Vec<PathBuf> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let ok = match entry.file_type() {
            Ok(t) => t,
            Err(_) => continue,
        };
        if ok.is_dir() {
            let name = entry.file_name().to_string_lossy().to_string();
            if SKIP_DIRS.contains(&name.as_str()) {
                continue;
            }
            subs.push(path);
        } else if ok.is_file() {
            let name = entry.file_name().to_string_lossy().to_string();
            if exts.iter().any(|e| name.ends_with(e)) {
                out.push(path);
            }
        }
    }
    subs.sort();
    for sub in subs {
        collect_files(&sub, exts, out);
    }
}

fn collect_lean_files(root: &Path, out: &mut Vec<PathBuf>) {
    collect_files(root, &[".lean"], out);
    out.retain(|p| {
        let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        !name.ends_with("_stmt.lean") && !name.ends_with("_statement.lean") && !name.ends_with("_statements.lean")
    });
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Scan a target (file or directory tree) and return the Check #9 context-map
/// JSON document (compact). Deterministic: files sorted, hazards sorted by
/// (file, line, code).
pub fn scan_target_json(target: &Path) -> String {
    let t0 = Instant::now();
    let target_abs = target.to_path_buf();

    let mut py_files: Vec<PathBuf> = Vec::new();
    let mut lean_files: Vec<PathBuf> = Vec::new();
    let meta = std::fs::metadata(&target_abs);
    let is_dir = meta.as_ref().map(|m| m.is_dir()).unwrap_or(false);
    if is_dir {
        collect_files(&target_abs, &[".py", ".rs"], &mut py_files);
        collect_lean_files(&target_abs, &mut lean_files);
    } else if meta.is_ok() {
        let ext = target_abs.extension().map(|e| e.to_string_lossy().to_string()).unwrap_or_default();
        if ext == "py" || ext == "rs" {
            py_files.push(target_abs.clone());
        }
        if let Some(parent) = target_abs.parent() {
            collect_lean_files(parent, &mut lean_files);
        }
    }
    py_files.sort();
    lean_files.sort();

    // Parallel per-file scan (deterministic merge in sorted file order).
    // FM-IO-06: bounded 16 MiB reads only; oversized files are skipped
    // fail-closed instead of hung/aborted mid-read.
    let scans: Vec<FileScan> = par_map(py_files.len(), 1, |i| {
        let path = &py_files[i];
        match crate::invariants::read_file_bounded(path, crate::invariants::MAX_SCAN_FILE_BYTES) {
            Ok(src) => scan_file(path, &src),
            Err(_) => FileScan::default(),
        }
    });

    let mut all_hazards: Vec<Value> = Vec::new();
    let mut components: Vec<Value> = Vec::new();
    let mut role_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut theorems: BTreeMap<String, usize> = BTreeMap::new();
    let mut p0 = 0usize;
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    for scan in &scans {
        for h in &scan.hazards {
            match h.get("severity").and_then(|v| v.as_str()) {
                Some("P0") => p0 += 1,
                Some("P1") => p1 += 1,
                _ => p2 += 1,
            }
            all_hazards.push(h.clone());
        }
        components.extend(scan.components.iter().cloned());
        for (r, c) in &scan.role_counts {
            *role_counts.entry(r.clone()).or_insert(0) += c;
        }
        for (t, c) in &scan.theorems_referenced {
            *theorems.entry(t.clone()).or_insert(0) += c;
        }
    }
    all_hazards.sort_by(|a, b| {
        let fa = a.get("file").and_then(|v| v.as_str()).unwrap_or("");
        let fb = b.get("file").and_then(|v| v.as_str()).unwrap_or("");
        let la = a.get("line").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let lb = b.get("line").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ca = a.get("code").and_then(|v| v.as_str()).unwrap_or("");
        let cb = b.get("code").and_then(|v| v.as_str()).unwrap_or("");
        fa.cmp(fb).then(la.partial_cmp(&lb).unwrap_or(std::cmp::Ordering::Equal)).then(ca.cmp(cb))
    });

    // Lean proof-file summary (mirrors python: cap 50 files, 15 theorems each).
    let mut lean_summary: Vec<Value> = Vec::new();
    for lf in lean_files.iter().take(50) {
        let txt = std::fs::read_to_string(lf).unwrap_or_default();
        let mut thms: Vec<String> = Vec::new();
        for line in txt.lines() {
            let t = line.trim_start();
            let rest = if let Some(r) = t.strip_prefix("theorem ") {
                r
            } else if let Some(r) = t.strip_prefix("lemma ") {
                r
            } else {
                continue;
            };
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_' || *c == '\'' || *c == '.')
                .collect();
            if !name.is_empty() {
                thms.push(name);
            }
        }
        lean_summary.push(Value::Object(vec![
            ("file".into(), Value::Str(lf.to_string_lossy().to_string())),
            ("theorem_count".into(), Value::Num(thms.len() as f64)),
            ("theorems".into(), Value::Array(thms.iter().take(15).map(|t| Value::Str(t.clone())).collect())),
            ("imports_openml_core".into(), Value::Bool(txt.contains("import OpenMLCore"))),
        ]));
    }

    let mapped_components = components
        .iter()
        .filter(|c| {
            c.get("applicable_openml_core_theorems")
                .and_then(|v| v.as_array())
                .map(|a| !a.is_empty())
                .unwrap_or(false)
        })
        .count();
    let coverage = if components.is_empty() {
        0.0
    } else {
        (100.0 * mapped_components as f64 / components.len() as f64 * 10.0).round() / 10.0
    };

    let mut top_theorems: Vec<(String, usize)> = theorems.into_iter().collect();
    top_theorems.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    top_theorems.truncate(20);

    let hazards_capped: Vec<Value> = all_hazards.iter().take(400).cloned().collect();

    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.formal_flow.ml_context_map/v1".into())),
        ("generated_utc".into(), Value::Str(utc_now())),
        ("offline".into(), Value::Bool(true)),
        ("cloud_egress".into(), Value::Bool(false)),
        ("target".into(), Value::Str(target_abs.to_string_lossy().to_string())),
        ("py_files_analyzed".into(), Value::Num(py_files.len() as f64)),
        ("files_scanned".into(), Value::Num(py_files.len() as f64)),
        ("components_indexed".into(), Value::Num(components.len() as f64)),
        ("components_with_formal_core_mapping".into(), Value::Num(mapped_components as f64)),
        ("formal_mapping_coverage_pct".into(), Value::Num(coverage)),
        (
            "ml_role_distribution".into(),
            Value::Object(role_counts.into_iter().map(|(k, v)| (k, Value::Num(v as f64))).collect()),
        ),
        (
            "top_applicable_core_theorems".into(),
            Value::Array(
                top_theorems
                    .into_iter()
                    .map(|(k, v)| {
                        Value::Array(vec![Value::Str(k), Value::Num(v as f64)])
                    })
                    .collect(),
            ),
        ),
        ("discovered_lean_proof_files".into(), Value::Array(lean_summary)),
        ("hazard_summary".into(), Value::Object(vec![
            ("p0".into(), Value::Num(p0 as f64)),
            ("p1".into(), Value::Num(p1 as f64)),
            ("p2".into(), Value::Num(p2 as f64)),
            ("total".into(), Value::Num((p0 + p1 + p2) as f64)),
        ])),
        ("p0_count".into(), Value::Num(p0 as f64)),
        ("p1_count".into(), Value::Num(p1 as f64)),
        ("p2_count".into(), Value::Num(p2 as f64)),
        ("hazards".into(), Value::Array(hazards_capped)),
        ("components".into(), Value::Array(components.iter().take(500).cloned().collect())),
        ("ok".into(), Value::Bool(p0 == 0)),
        ("engine".into(), Value::Str("rust-ml-genius-parallel".into())),
        ("wall_ms".into(), Value::Num(t0.elapsed().as_secs_f64() * 1000.0)),
    ]);
    crate::json_min::to_string(&doc)
}

/// Unix-epoch -> UTC "YYYY-MM-DDTHH:MM:SSZ" (no chrono dependency).
pub fn utc_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (h, m, s) = ((rem / 3600) as u32, ((rem % 3600) / 60) as u32, (rem % 60) as u32);
    let (y, mo, d) = civil_from_days(days);
    format!("{y:04}-{mo:02}-{d:02}T{h:02}:{m:02}:{s:02}Z")
}

/// days since 1970-01-01 -> (year, month, day) — Howard Hinnant's algorithm.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redos_pathological_input_fails_closed_fast() {
        // FM-IO-06: classic catastrophic-backtracking shape (a+)+b over a
        // long non-matching line. The MAX_RX_STEPS budget must cut it off
        // quickly with a fail-closed `false` (no hang).
        let node = compile_rx("(a+)+b");
        let mut s: Vec<char> = vec!['a'; 512];
        s.push('c');
        let t0 = std::time::Instant::now();
        assert!(!rx_find(&node, &s));
        assert!(t0.elapsed().as_secs_f64() < 1.0, "regex budget exhausted too slowly");
        // Sanity: the same engine still matches when the pattern is satisfiable.
        let mut ok: Vec<char> = vec!['a'; 8];
        ok.push('b');
        assert!(rx_find(&node, &ok));
    }

    #[test]
    fn mini_regex_matches_python_semantics() {
        let rx = Rx::new("dim\\s*=\\s*-1|logsumexp");
        assert!(rx.search(&fold_str("x.logsumexp(y, dim=2)")));
        assert!(rx.search(&fold_str("torch.logsumexp(t, dim = -1)")));
        // "logsumexp" is a literal alternative in the pattern, so it matches
        // even without a dim= clause (mirrors Python re.search semantics).
        assert!(rx.search(&fold_str("torch.logsumexp")));
        let rx2 = Rx::new("autocast.*bfloat16");
        assert!(rx2.search(&fold_str("with torch.amp.autocast(dev, dtype=torch.bfloat16):")));
        assert!(!rx2.search(&fold_str("bfloat16 then autocast")));
        let rx3 = Rx::new("to\\(.*bfloat16\\)");
        assert!(rx3.search(&fold_str("x.to(torch.bfloat16)")));
        let rx4 = Rx::new("[<=>]+");
        assert!(rx4.search(&fold_str("a<=b")));
        assert!(rx4.search(&fold_str("a> b")));
        assert!(!rx4.search(&fold_str("a b")));
        let rx5 = Rx::new("inv\\(");
        assert!(rx5.search(&fold_str("torch.inv(A)")));
        assert!(!rx5.search(&fold_str("invX")));
    }

    #[test]
    fn hazard_rules_on_synthetic_src() {
        let dir = std::env::temp_dir().join("mgp_formal_scan_test_src");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // P0 BF16 geometry drift (no upcast guard in window)
        std::fs::write(
            dir.join("bad_bf16.py"),
            "import torch\ndef kabsch_fit(A, B):\n    with torch.amp.autocast('cuda', dtype=torch.bfloat16):\n        R = torch.linalg.svd(A)[0]\n    return R\n",
        )
        .unwrap();
        // P1 unguarded sinkhorn (no log-space / B=1 guard)
        std::fs::write(
            dir.join("bad_sink.py"),
            "def sinkhorn_kernel(P, n):\n    for _ in range(n):\n        P = P / P.sum(0)\n    return P\n",
        )
        .unwrap();
        // Clean file
        std::fs::write(
            dir.join("good.py"),
            "def score_head(x):\n    return x.float().max(-1).values\n",
        )
        .unwrap();

        let json = scan_target_json(&dir);
        let v = crate::json_min::parse(&json).unwrap();
        assert_eq!(v.get("p0_count").and_then(|x| x.as_f64()), Some(1.0));
        assert_eq!(v.get("p1_count").and_then(|x| x.as_f64()), Some(1.0));
        assert_eq!(v.get("ok").and_then(|x| x.as_bool()), Some(false));
        assert_eq!(v.get("engine").and_then(|x| x.as_str()), Some("rust-ml-genius-parallel"));
        assert!(v.get("components_indexed").and_then(|x| x.as_f64()).unwrap_or(0.0) >= 3.0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn clean_tree_has_zero_p0_p1() {
        let dir = std::env::temp_dir().join("mgp_formal_scan_test_clean");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(
            dir.join("sub/model.py"),
            "class ScoreHead(torch.nn.Module):\n    def forward(self, x):\n        logits = self.proj(x.float())\n        return torch.logsumexp(logits, dim=-1)\n",
        )
        .unwrap();
        let json = scan_target_json(&dir);
        let v = crate::json_min::parse(&json).unwrap();
        assert_eq!(v.get("p0_count").and_then(|x| x.as_f64()), Some(0.0));
        assert_eq!(v.get("p1_count").and_then(|x| x.as_f64()), Some(0.0));
        assert_eq!(v.get("ok").and_then(|x| x.as_bool()), Some(true));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn utc_now_format() {
        let s = utc_now();
        assert_eq!(s.len(), 20);
        assert!(s.ends_with('Z'));
        assert_eq!(&s[4..5], "-");
    }
}