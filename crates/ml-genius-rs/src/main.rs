// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! Native CLI `ml-genius-rs` — Rust fast-path for the Python `ml-genius` /
//! `lean-flow` conductor verbs (Bead `oss-core`).
//!
//! Subcommands (each accepts BOTH a positional `<target>` AND `--target` /
//! `--eval-file`):
//!   core-library | formal-context | context-map | verify-batch |
//!   check-eval-nongaming | pareto-rank | bench-parallel | rust-status

use ml_genius_parallel::json_min::{self, Value};
use ml_genius_parallel::invariants::{atomic_write_bytes, validate_schema_contract};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

/// EPIPE-immune stdout writer: piping into `head` or a closed reader exits cleanly
/// with code 0 instead of panicking with `Broken pipe (os error 32)`.
fn write_stdout_line(s: &str) {
    let stdout = std::io::stdout();
    let mut handle = stdout.lock();
    if let Err(e) = writeln!(handle, "{s}") {
        if e.kind() == std::io::ErrorKind::BrokenPipe {
            std::process::exit(0);
        }
    }
}

/// FM-IO-06: atomic `--out` write (temp + fsync + rename); fail-closed rc 3
/// when the receipt cannot be written (a missing/torn receipt is never OK).
fn write_out_atomic(doc: &str, out: &str) -> i32 {
    let p = PathBuf::from(out);
    if let Some(parent) = p.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("ml-genius-rs: cannot create --out dir {}: {e}", parent.display());
                return 3;
            }
        }
    }
    match atomic_write_bytes(&p, format!("{doc}\n").as_bytes()) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("ml-genius-rs: atomic --out write to {} failed: {e}", p.display());
            3
        }
    }
}

struct Args {
    verb: String,
    positional: Vec<String>,
    target: Option<String>,
    out: Option<String>,
    workers: Option<usize>,
    timeout_secs: u64,
    strict: bool,
    fail_on_p0: bool,
    json: bool,
    symbolic: bool,
    arms: usize,
    objs: usize,
    samples: usize,
    pop: usize,
    gens: usize,
    seed: u64,
    seed_explicit: bool,
    elite: usize,
    work_dir: Option<String>,
    n_candidates: usize,
    k_arms: usize,
    steps: usize,
    target_hw: String,
    bundle: Option<String>,
    confirm_lockbox: bool,
    no_lockbox: bool,
    rounds: usize,
    branches_per_level: usize,
    beam_width: usize,
    steps_per_level: usize,
    mode: String,
    host: String,
    count: usize,
    threads_per_sub: usize,
    base_seed: u64,
    out_root: Option<String>,
    scans: Vec<String>,
    live_procs: bool,
    min_severity: String,
    splits: usize,
    eta: usize,
    cmd: String,
    vram_gb: f64,
    payload_bytes: usize,
    seq_ms: f64,
    gpu_resident: bool,
    numa_node: i32,
    self_heal: bool,
    precision: String,
    sparse_2_4: bool,
    fp64_stage: bool,
    context_cached: bool,
    d_model: usize,
    d_ff: usize,
    param_m: f64,
    batch_size: usize,
    torus: String,
    hyper_dim: usize,
    bead: String,
    campaign: String,
}

fn parse_args(argv: Vec<String>) -> Option<Args> {
    let mut a = Args {
        verb: String::new(),
        positional: Vec::new(),
        target: None,
        out: None,
        workers: None,
        timeout_secs: 120,
        strict: false,
        fail_on_p0: false,
        json: false,
        symbolic: true,
        arms: 4096,
        objs: 6,
        samples: 256,
        pop: 1024,
        gens: 10,
        seed: 42,
        seed_explicit: false,
        elite: 16,
        work_dir: None,
        n_candidates: 128,
        k_arms: 64,
        steps: 40,
        target_hw: "gpu".to_string(),
        bundle: None,
        confirm_lockbox: false,
        no_lockbox: false,
        rounds: 3,
        branches_per_level: 16,
        beam_width: 2,
        steps_per_level: 20,
        mode: "grammar".to_string(),
        host: "widenode".to_string(),
        count: 1,
        threads_per_sub: 2,
        base_seed: 20261216,
        out_root: None,
        scans: Vec::new(),
        live_procs: false,
        min_severity: "p2".to_string(),
        splits: 4,
        eta: 2,
        cmd: String::new(),
        vram_gb: 24.0,
        payload_bytes: 1_048_576,
        seq_ms: 10.0,
        gpu_resident: false,
        numa_node: -1,
        self_heal: true,
        precision: "nvfp4".to_string(),
        sparse_2_4: false,
        fp64_stage: false,
        context_cached: false,
        d_model: 1024,
        d_ff: 3840,
        param_m: 30.0,
        batch_size: 32,
        torus: "quad_t4".to_string(),
        hyper_dim: 8,
        bead: "oss-core".to_string(),
        campaign: "ferrotorch_hetero_campaign".to_string(),
    };
    let mut it = argv.into_iter();
    // First non-flag token is the verb.
    for tok in it.by_ref() {
        if tok.starts_with("--") {
            continue;
        }
        a.verb = tok;
        break;
    }
    if a.verb.is_empty() {
        return None;
    }
    let mut pending_value: Option<String> = None;
    for tok in it {
        if let Some(key) = pending_value.take() {
            set_flag(&mut a, &key, &tok);
            continue;
        }
        if let Some(flag) = tok.strip_prefix("--") {
            match flag {
                "target" | "eval-file" | "out" | "workers" | "threads" | "timeout" | "arms"
                | "objs" | "samples" | "pop" | "gens" | "generations" | "seed" | "elite"
                | "work-dir" | "n-candidates" | "k-arms" | "steps" | "target-hw" | "bundle"
                | "device" | "backend" | "gate-mode" | "scorer-trust" | "min-effect"
                | "rounds" | "branches-per-level" | "beam-width" | "steps-per-level"
                | "mode" | "host" | "count" | "threads-per-sub" | "base-seed" | "out-root"
                | "scan" | "min-severity" | "splits" | "eta" | "cmd" | "vram-gb"
                | "payload-bytes" | "seq-ms" | "numa-node" | "precision" | "d-model"
                | "d-ff" | "param-m" | "batch-size" | "torus" | "hyper-dim" | "bead" | "campaign" => {
                    pending_value = Some(match flag {
                        "eval-file" => "target".to_string(),
                        "generations" => "gens".to_string(),
                        "threads" => "workers".to_string(),
                        other => other.to_string(),
                    });
                    continue;
                }
                "strict" => a.strict = true,
                "fail-on-p0" => a.fail_on_p0 = true,
                "json" => a.json = true,
                "confirm-lockbox" => a.confirm_lockbox = true,
                "no-lockbox" => a.no_lockbox = true,
                "live-procs" => a.live_procs = true,
                "gpu-resident" => a.gpu_resident = true,
                "no-self-heal" => a.self_heal = false,
                "sparse-2-4" => a.sparse_2_4 = true,
                "fp64-stage" => a.fp64_stage = true,
                "context-cached" => a.context_cached = true,
                "no-compute-guard" => {}
                "no-lean-check" | "no-symbolic" => a.symbolic = false,
                "help" | "h" => return None,
                _ => {}
            }
            continue;
        }
        a.positional.push(tok);
    }
    if let Some(key) = pending_value {
        eprintln!("ml-genius-rs: missing value for --{key}");
        return None;
    }
    if std::env::var("MGP_EVAL_NO_SYMBOLIC").map(|v| v == "1").unwrap_or(false) {
        a.symbolic = false;
    }
    Some(a)
}

fn set_flag(a: &mut Args, key: &str, val: &str) {
    match key {
        "target" => a.target = Some(val.to_string()),
        "out" => a.out = Some(val.to_string()),
        "workers" => {
            if let Ok(n) = val.parse() {
                a.workers = Some(n);
                ml_genius_parallel::parallel::override_budget(n);
            }
        }
        "timeout" => {
            if let Ok(s) = val.parse::<f64>() {
                a.timeout_secs = s.max(1.0) as u64;
            }
        }
        "arms" => {
            if let Ok(n) = val.parse() {
                a.arms = n;
            }
        }
        "objs" => {
            if let Ok(n) = val.parse() {
                a.objs = n;
            }
        }
        "samples" => {
            if let Ok(n) = val.parse() {
                a.samples = n;
            }
        }
        "pop" => {
            if let Ok(n) = val.parse() {
                a.pop = n;
            }
        }
        "gens" => {
            if let Ok(n) = val.parse() {
                a.gens = n;
            }
        }
        "seed" => {
            if let Ok(n) = val.parse() {
                a.seed = n;
                a.seed_explicit = true;
            }
        }
        "elite" => {
            if let Ok(n) = val.parse() {
                a.elite = n;
            }
        }
        "work-dir" => a.work_dir = Some(val.to_string()),
        "n-candidates" => {
            if let Ok(n) = val.parse() {
                a.n_candidates = n;
            }
        }
        "k-arms" => {
            if let Ok(n) = val.parse() {
                a.k_arms = n;
            }
        }
        "steps" => {
            if let Ok(n) = val.parse() {
                a.steps = n;
            }
        }
        "target-hw" => a.target_hw = val.to_string(),
        "bundle" => a.bundle = Some(val.to_string()),
        "rounds" => {
            if let Ok(n) = val.parse() {
                a.rounds = n;
            }
        }
        "branches-per-level" => {
            if let Ok(n) = val.parse() {
                a.branches_per_level = n;
            }
        }
        "beam-width" => {
            if let Ok(n) = val.parse() {
                a.beam_width = n;
            }
        }
        "steps-per-level" => {
            if let Ok(n) = val.parse() {
                a.steps_per_level = n;
            }
        }
        "mode" => a.mode = val.to_string(),
        "host" => a.host = val.to_string(),
        "count" => {
            if let Ok(n) = val.parse() {
                a.count = n;
            }
        }
        "threads-per-sub" => {
            if let Ok(n) = val.parse() {
                a.threads_per_sub = n;
            }
        }
        "base-seed" => {
            if let Ok(n) = val.parse() {
                a.base_seed = n;
            }
        }
        "out-root" => a.out_root = Some(val.to_string()),
        "scan" => a.scans.push(val.to_string()),
        "min-severity" => a.min_severity = val.to_string(),
        "splits" => {
            if let Ok(n) = val.parse() {
                a.splits = n;
            }
        }
        "eta" => {
            if let Ok(n) = val.parse() {
                a.eta = n;
            }
        }
        "cmd" => a.cmd = val.to_string(),
        "vram-gb" => {
            if let Ok(v) = val.parse() {
                a.vram_gb = v;
            }
        }
        "payload-bytes" => {
            if let Ok(n) = val.parse() {
                a.payload_bytes = n;
            }
        }
        "seq-ms" => {
            if let Ok(v) = val.parse() {
                a.seq_ms = v;
            }
        }
        "numa-node" => {
            if let Ok(n) = val.parse() {
                a.numa_node = n;
            }
        }
        "precision" => a.precision = val.to_string(),
        "d-model" => {
            if let Ok(n) = val.parse() {
                a.d_model = n;
            }
        }
        "d-ff" => {
            if let Ok(n) = val.parse() {
                a.d_ff = n;
            }
        }
        "param-m" => {
            if let Ok(v) = val.parse() {
                a.param_m = v;
            }
        }
        "batch-size" => {
            if let Ok(n) = val.parse() {
                a.batch_size = n;
            }
        }
        "torus" => a.torus = val.to_string(),
        "hyper-dim" => {
            if let Ok(n) = val.parse() {
                a.hyper_dim = n;
            }
        }
        "bead" => a.bead = val.to_string(),
        "campaign" => a.campaign = val.to_string(),
        _ => {}
    }
}

fn resolve_target(a: &Args) -> Option<PathBuf> {
    let raw = a.target.clone().or_else(|| a.positional.first().cloned())?;
    Some(PathBuf::from(raw))
}

fn print_doc(compact_json: &str, pretty: bool) {
    if pretty {
        match json_min::parse(compact_json) {
            Ok(v) => write_stdout_line(&json_min::to_string_pretty(&v)),
            Err(_) => write_stdout_line(compact_json),
        }
    } else {
        write_stdout_line(compact_json);
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(a) = parse_args(argv) else {
        eprint!("{}", usage());
        std::process::exit(2);
    };
    let rc = match a.verb.as_str() {
        "rust-status" => cmd_rust_status(),
        "core-library" => cmd_core_library(&a),
        "formal-context" | "context-map" => cmd_formal_context(&a),
        "verify-batch" => cmd_verify_batch(&a),
        "check-eval-nongaming" => cmd_check_eval(&a),
        "pareto-rank" => cmd_pareto_rank(&a),
        "bench-parallel" => cmd_bench(&a),
        "invariant-audit" => cmd_invariant_audit(&a),
        "contract-check" => cmd_contract_check(&a),
        "certify-safetensors" => cmd_certify_safetensors(&a),
        "grammar-tournament" => cmd_grammar_tournament(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "grammar-evolve" => cmd_grammar_evolve(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "rsi-tree" => cmd_rsi_tree(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "factorial-branch" => cmd_factorial_branch(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "pack-run" => cmd_pack_run(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "branch-sweep" => cmd_branch_sweep(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "progressive-branch" => cmd_progressive_branch(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "preflight" => cmd_preflight(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "offload-advise" => cmd_offload_advise(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "ferrotorch-status" => cmd_ferrotorch_status(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "port-advisor" | "suggest-rust-ports" => cmd_port_advisor(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "hetero-plan" => cmd_hetero_plan(&a),
        #[cfg(feature = "ferrotorch-engine")]
        "hetero-emit" => cmd_hetero_emit(&a),
        #[cfg(not(feature = "ferrotorch-engine"))]
        "grammar-evolve"
        | "rsi-tree"
        | "factorial-branch"
        | "pack-run"
        | "branch-sweep"
        | "progressive-branch"
        | "preflight"
        | "offload-advise"
        | "ferrotorch-status"
        | "port-advisor"
        | "suggest-rust-ports"
        | "hetero-plan"
        | "hetero-emit" => {
            eprintln!(
                "ml-genius-rs {}: optional FerroTorch(TM) backend not enabled (build with `--features ferrotorch-engine` + https://github.com/nanogenomic/ferrotorch)",
                a.verb
            );
            2
        }
        _ => {
            eprint!("{}", usage());
            2
        }
    };
    std::process::exit(rc);
}

fn usage() -> String {
    "ml-genius-rs <verb> [target] [flags]\n\
     verbs: core-library | formal-context | context-map | verify-batch |\n\
            check-eval-nongaming | pareto-rank | bench-parallel | rust-status |\n\
            invariant-audit | contract-check | certify-safetensors | grammar-tournament |\n\
            grammar-evolve | rsi-tree | factorial-branch | pack-run | branch-sweep |\n\
            progressive-branch | preflight | offload-advise | ferrotorch-status | port-advisor |\n\
            hetero-plan | hetero-emit\n\
     flags: --target/--eval-file <path> --work-dir <dir> --out <path> --workers N --timeout S\n\
            --strict --fail-on-p0 --json --no-lean-check --pop N --gens N --seed N --elite N\n"
        .to_string()
}

// ---------------------------------------------------------------------------

fn cmd_rust_status() -> i32 {
    let t0 = Instant::now();
    let exe = std::env::current_exe().ok();
    let so_dir = exe
        .as_deref()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| PathBuf::from("target/release"));
    let mgp_so = so_dir.join("libml_genius_parallel.so");
    let mgp_so = if mgp_so.is_file() {
        Some(mgp_so)
    } else {
        let alt = PathBuf::from("./target/release/libml_genius_parallel.so");
        alt.is_file().then_some(alt)
    };
    let ferro_so = {
        let p = PathBuf::from(
            "./target/release/libferrotorch.so",
        );
        p.is_file().then_some(p)
    };
    let sock = ml_genius_parallel::socket_path();
    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius.rust_status/v1".into())),
        ("engine".into(), Value::Str("rust-ml-genius-parallel".into())),
        ("version".into(), Value::Num(ml_genius_parallel::MGP_VERSION as f64)),
        ("offline".into(), Value::Bool(true)),
        ("generated_utc".into(), Value::Str(ml_genius_parallel::formal_scan::utc_now())),
        ("binary".into(), Value::Str(exe.map(|p| p.to_string_lossy().to_string()).unwrap_or_default())),
        ("threads".into(), Value::Num(ml_genius_parallel::parallel::thread_budget() as f64)),
        (
            "daemon".into(),
            Value::Object(vec![
                ("socket".into(), Value::Str(sock.to_string_lossy().to_string())),
                ("up".into(), Value::Bool(ml_genius_parallel::daemon_up())),
            ]),
        ),
        (
            "libraries".into(),
            Value::Object(vec![
                (
                    "libml_genius_parallel_so".into(),
                    mgp_so.map(|p| Value::Str(p.to_string_lossy().to_string())).unwrap_or(Value::Null),
                ),
                (
                    "libferrotorch_sm120_so".into(),
                    ferro_so.map(|p| Value::Str(p.to_string_lossy().to_string())).unwrap_or(Value::Null),
                ),
            ]),
        ),
        ("wall_ms".into(), Value::Num(t0.elapsed().as_secs_f64() * 1000.0)),
    ]);
    write_stdout_line(&json_min::to_string(&doc));
    0
}

fn cmd_core_library(a: &Args) -> i32 {
    let doc = ml_genius_parallel::core_library_json();
    print_doc(&doc, !a.json);
    0
}

fn cmd_formal_context(a: &Args) -> i32 {
    let Some(target) = resolve_target(a) else {
        eprintln!("ml-genius-rs formal-context: missing <target>");
        return 2;
    };
    let doc = ml_genius_parallel::formal_scan::scan_target_json(&target);
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&doc, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&doc, !a.json);
    if a.fail_on_p0 {
        let p0 = json_min::parse(&doc)
            .ok()
            .and_then(|v| v.get("p0_count").and_then(|x| x.as_f64()).map(|x| x as usize))
            .unwrap_or(0);
        if p0 > 0 {
            return 4;
        }
    }
    0
}

fn cmd_verify_batch(a: &Args) -> i32 {
    let files: Vec<PathBuf> = a.positional.iter().map(PathBuf::from).collect();
    if files.is_empty() {
        eprintln!("ml-genius-rs verify-batch: no .lean files given");
        return 2;
    }
    let doc = ml_genius_parallel::verify_batch_json(&files, a.workers, a.strict, a.timeout_secs);
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&doc, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&doc, !a.json);
    let ok = json_min::parse(&doc)
        .ok()
        .and_then(|v| v.get("ok").and_then(|x| x.as_bool()))
        .unwrap_or(false);
    if !ok && a.strict {
        return 4;
    }
    0
}

fn cmd_check_eval(a: &Args) -> i32 {
    let Some(target) = resolve_target(a) else {
        eprintln!("ml-genius-rs check-eval-nongaming: missing <target> (--eval-file)");
        return 2;
    };
    let doc = ml_genius_parallel::eval_nongaming_check(&target, a.symbolic, a.timeout_secs);
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&doc, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&doc, !a.json);
    let ok = json_min::parse(&doc)
        .ok()
        .and_then(|v| v.get("ok").and_then(|x| x.as_bool()))
        .unwrap_or(false);
    if !ok && a.strict {
        return 4;
    }
    0
}

// ---------------------------------------------------------------------------
// pareto-rank
// ---------------------------------------------------------------------------

const MINIMIZE_HINTS: [&str; 8] = ["loss", "err", "rmse", "mae", "mse", "wall", "latency", "mem"];

fn is_minimize_name(name: &str) -> bool {
    let n = name.to_lowercase();
    MINIMIZE_HINTS.iter().any(|h| n.contains(h)) || n.starts_with("lower") || n.starts_with("neg_")
}

fn cmd_pareto_rank(a: &Args) -> i32 {
    let Some(target) = resolve_target(a) else {
        eprintln!("ml-genius-rs pareto-rank: missing <jsonl_or_bench>");
        return 2;
    };
    let txt = match std::fs::read_to_string(&target) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("ml-genius-rs pareto-rank: cannot read {}: {e}", target.display());
            return 2;
        }
    };
    let t0 = Instant::now();
    let rows = json_min::parse_jsonl(txt.trim());

    struct Arm {
        name: String,
        objectives: Vec<f64>,
        minimize: Vec<bool>,
    }
    let mut arms: Vec<Arm> = Vec::new();
    for row in &rows {
        let name = row
            .get("name")
            .or_else(|| row.get("id"))
            .or_else(|| row.get("arm"))
            .or_else(|| row.get("label"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("arm_{}", arms.len()));
        let (names, values): (Vec<String>, Vec<f64>) = match row.get("objectives") {
            Some(Value::Object(obj_entries)) => obj_entries
                .iter()
                .filter_map(|(k, v)| v.as_f64().map(|x| (k.clone(), x)))
                .collect::<Vec<(String, f64)>>()
                .into_iter()
                .unzip(),
            Some(Value::Array(items)) => {
                let vals: Vec<f64> = items.iter().filter_map(|v| v.as_f64()).collect();
                let names: Vec<String> = (0..vals.len()).map(|i| format!("obj{i}")).collect();
                (names, vals)
            }
            _ => match row {
                Value::Object(entries) => entries
                    .iter()
                    .filter(|(k, _)| !matches!(k.as_str(), "name" | "id" | "arm" | "label" | "step" | "mode" | "kind" | "tag"))
                    .filter_map(|(k, v)| v.as_f64().map(|x| (k.clone(), x)))
                    .collect::<Vec<(String, f64)>>()
                    .into_iter()
                    .unzip(),
                _ => continue,
            },
        };
        if values.is_empty() {
            continue;
        }
        let minimize = names.iter().map(|n| is_minimize_name(n)).collect();
        arms.push(Arm { name, objectives: values, minimize });
    }

    if arms.is_empty() {
        eprintln!("ml-genius-rs pareto-rank: no numeric arms found in {}", target.display());
        return 2;
    }
    let n = arms.len();
    let m = arms[0].objectives.len().min(64);
    // Normalize each arm to a flat matrix (truncate/pad to common m).
    let mut flat = vec![0.0f64; n * m];
    let mut mask: u64 = 0;
    for j in 0..m {
        if !arms[0].minimize.get(j).copied().unwrap_or(false) {
            mask |= 1u64 << j;
        }
    }
    for (i, arm) in arms.iter().enumerate() {
        for j in 0..m {
            flat[i * m + j] = arm.objectives.get(j).copied().unwrap_or(f64::NAN);
        }
    }
    // Per-objective direction: recompute mask from first arm's names.
    let mut flags = vec![0u8; n];
    let count = ml_genius_parallel::pareto_frontier(&flat, n, m, mask, &mut flags);

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| flags[y].cmp(&flags[x]).then(x.cmp(&y)));

    let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if a.json {
        let arms_json: Vec<Value> = order
            .iter()
            .enumerate()
            .map(|(rank, &i)| {
                let arm = &arms[i];
                Value::Object(vec![
                    ("rank".into(), Value::Num(rank as f64)),
                    ("name".into(), Value::Str(arm.name.clone())),
                    ("pareto".into(), Value::Bool(flags[i] != 0)),
                    (
                        "objectives".into(),
                        Value::Object(
                            arm.objectives
                                .iter()
                                .enumerate()
                                .map(|(j, x)| (format!("obj{j}"), Value::Num(*x)))
                                .collect(),
                        ),
                    ),
                ])
            })
            .collect();
        let doc = Value::Object(vec![
            ("schema".into(), Value::Str("openml.ml_genius.pareto_rank/v1".into())),
            ("engine".into(), Value::Str("rust-ml-genius-parallel".into())),
            ("source".into(), Value::Str(target.to_string_lossy().to_string())),
            ("arms".into(), Value::Num(n as f64)),
            ("objectives".into(), Value::Num(m as f64)),
            ("pareto_count".into(), Value::Num(count as f64)),
            ("ranking".into(), Value::Array(arms_json)),
            ("wall_ms".into(), Value::Num(wall_ms)),
        ]);
        write_stdout_line(&json_min::to_string(&doc));
    } else {
        write_stdout_line("rank\tname\tpareto\tobjectives");
        for (rank, &i) in order.iter().enumerate() {
            let arm = &arms[i];
            let objs: Vec<String> = arm
                .objectives
                .iter()
                .map(|x| json_min::Value::num_to_string(*x))
                .collect();
            write_stdout_line(&format!(
                "{rank}\t{}\t{}\t{}",
                arm.name,
                if flags[i] != 0 { "PARETO" } else { "-" },
                objs.join(",")
            ));
        }
        write_stdout_line(&format!(
            "\n{count}/{n} arms on the Pareto frontier (Rust parallel kernel, {wall_ms:.2} ms)"
        ));
    }
    0
}

// ---------------------------------------------------------------------------
// bench-parallel
// ---------------------------------------------------------------------------

/// Deterministic LCG so bench results are reproducible run-to-run.
struct Lcg(u64);
impl Lcg {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn cmd_bench(a: &Args) -> i32 {
    let n = a.arms.max(1);
    let m = a.objs.clamp(1, 64);
    let s = a.samples.max(2);
    let mut rng = Lcg(0x9E3779B97F4A7C15);

    let mut objs = vec![0.0f64; n * m];
    for i in 0..n {
        for j in 0..m {
            objs[i * m + j] = rng.next_f64();
        }
    }
    // Sprinkle 1% NaN rows to prove fail-closed behavior in the hot path.
    let mut nan_rows = 0usize;
    let mut i = 7;
    while i < n {
        for j in 0..m {
            objs[i * m + j] = f64::NAN;
        }
        nan_rows += 1;
        i = i.wrapping_mul(31).wrapping_add(101);
        if i <= 7 {
            break;
        }
    }
    let mask = (1u64 << m) - 1; // all-maximize bench

    let mut flags = vec![0u8; n];
    let t0 = Instant::now();
    let pareto_count = ml_genius_parallel::pareto_frontier(&objs, n, m, mask, &mut flags);
    let pareto_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut preds = vec![0.0f64; n * s];
    for x in preds.iter_mut() {
        *x = rng.next_f64();
    }
    let targets: Vec<f64> = (0..s).map(|_| rng.next_f64()).collect();
    let mut rho = vec![0.0f64; n];
    let t1 = Instant::now();
    ml_genius_parallel::spearman_batch(&preds, &targets, n, s, &mut rho);
    let spearman_ms = t1.elapsed().as_secs_f64() * 1000.0;

    let cx: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
    let mut elite = vec![usize::MAX; 64];
    let t2 = Instant::now();
    let _elite_k = ml_genius_parallel::population_hillclimb(&preds.iter().take(n).map(|x| *x).collect::<Vec<f64>>(), &cx, 64, 0.25, &mut elite);
    let hillclimb_ms = t2.elapsed().as_secs_f64() * 1000.0;

    let total_ms = pareto_ms + spearman_ms + hillclimb_ms;
    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius.bench_parallel/v1".into())),
        ("engine".into(), Value::Str("rust-ml-genius-parallel".into())),
        ("offline".into(), Value::Bool(true)),
        ("generated_utc".into(), Value::Str(ml_genius_parallel::formal_scan::utc_now())),
        ("arms".into(), Value::Num(n as f64)),
        ("objectives".into(), Value::Num(m as f64)),
        ("samples".into(), Value::Num(s as f64)),
        ("nan_rows_injected".into(), Value::Num(nan_rows as f64)),
        ("pareto_count".into(), Value::Num(pareto_count as f64)),
        ("pareto_ms".into(), Value::Num(pareto_ms)),
        ("spearman_ms".into(), Value::Num(spearman_ms)),
        ("hillclimb_ms".into(), Value::Num(hillclimb_ms)),
        ("total_ms".into(), Value::Num(total_ms)),
        ("threads".into(), Value::Num(ml_genius_parallel::parallel::thread_budget() as f64)),
        ("ok".into(), Value::Bool(pareto_count > 0 && total_ms.is_finite())),
    ]);
    write_stdout_line(&json_min::to_string(&doc));
    0
}
// ---------------------------------------------------------------------------
// invariant-audit (12-class failure-mode scanner, FM-NUM-01 .. FM-AGENT-12)
// ---------------------------------------------------------------------------

fn cmd_invariant_audit(a: &Args) -> i32 {
    // Multiple targets: positional args and/or --target.
    let mut targets: Vec<PathBuf> = a.positional.iter().map(PathBuf::from).collect();
    if let Some(t) = &a.target {
        targets.push(PathBuf::from(t));
    }
    targets.sort();
    targets.dedup();
    if targets.is_empty() {
        eprintln!("ml-genius-rs invariant-audit: missing <target>");
        return 2;
    }
    let doc = ml_genius_parallel::audit_targets_json(&targets, a.workers);
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&doc, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&doc, !a.json);
    if a.fail_on_p0 {
        let p0 = json_min::parse(&doc)
            .ok()
            .and_then(|v| v.get("p0_count").and_then(|x| x.as_f64()).map(|x| x as usize))
            .unwrap_or(0);
        if p0 > 0 {
            return 4;
        }
    }
    0
}

// ---------------------------------------------------------------------------
// contract-check (self-verifying receipt: schemas + C-ABI + determinism)
// ---------------------------------------------------------------------------

/// Deterministic 1t-vs-Nt bit-exact smoke across every kernel (FM-PAR-03).
fn determinism_smoke() -> bool {
    use ml_genius_parallel::kernels as k;
    let n = 64usize;
    let m = 3usize;
    let mut objs = vec![0.0f64; n * m];
    let mut preds = vec![0.0f64; n * 8];
    let mut grads = vec![0.0f64; n];
    let mut params = vec![0.0f64; n];
    let mut fp = vec![0.0f64; n];
    let mut fm = vec![0.0f64; n];
    let mut seed: u64 = 0xD1B54A32D192ED03;
    for v in objs.iter_mut()
        .chain(preds.iter_mut())
        .chain(grads.iter_mut())
        .chain(params.iter_mut())
        .chain(fp.iter_mut())
        .chain(fm.iter_mut())
    {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = ((seed >> 11) as f64) / ((1u64 << 53) as f64) - 0.5;
    }
    for p in params.iter_mut() {
        *p = p.abs() + 0.1;
    }
    let targets8: Vec<f64> = (0..8).map(|i| ((i as f64) + 1.0) / 9.0).collect();
    let analytic: Vec<f64> = fp.iter().zip(fm.iter()).map(|(a, b)| (a - b) * 0.5).collect();

    let run = |t: usize| -> (Vec<u8>, Vec<f64>, Vec<usize>, [f64; 8], (i32, [f64; 4])) {
        ml_genius_parallel::parallel::override_budget(t);
        let mut flags = vec![0u8; n];
        k::pareto_frontier(&objs, n, m, 0b111, &mut flags);
        let mut rho = vec![0.0f64; 1];
        k::spearman_batch(&preds[..8], &targets8, 1, 8, &mut rho);
        let mut elite = vec![usize::MAX; 4];
        k::population_hillclimb(&preds[..4], &params[..4], 4, 0.25, &mut elite);
        let dm = k::derivative_health_audit(&grads, Some(&params));
        let gc = k::gradcheck_fd_parity(&analytic, &fp, &fm, 1e-5, 1e-4, 1e-6).unwrap();
        (flags, rho, elite, dm, gc)
    };
    let base = run(1);
    let wide = run(16);
    ml_genius_parallel::parallel::override_budget(0);
    base.0 == wide.0 && base.1 == wide.1 && base.2 == wide.2 && base.3 == wide.3 && base.4 == wide.4
}

fn cmd_contract_check(a: &Args) -> i32 {
    let t0 = Instant::now();

    // 1. Canonical schema self-validation (FM-SCHEMA-10).
    let mut schema_errors: Vec<String> = Vec::new();
    let core_doc = ml_genius_parallel::core_library_json();
    let core_check = json_min::parse(&core_doc)
        .map_err(|e| vec![format!("core_library: parse failed: {e}")])
        .and_then(|v| {
            validate_schema_contract("core_library", &v)
                .map_err(|errs| errs.into_iter().map(|e| format!("core_library: {e}")).collect())
        });
    match core_check {
        Ok(()) => {}
        Err(errs) => schema_errors.extend(errs),
    }
    // Synthetic canonical payloads for the remaining families (contract shape
    // only; real documents are validated end-to-end by their own subcommands).
    let synth: [(&str, Value); 5] = [
        (
            "formal_context",
            Value::Object(vec![
                ("py_files_analyzed".into(), Value::Num(0.0)),
                ("files_scanned".into(), Value::Num(0.0)),
                ("components_indexed".into(), Value::Num(0.0)),
                ("p0_count".into(), Value::Num(0.0)),
                ("p1_count".into(), Value::Num(0.0)),
                ("hazards".into(), Value::Array(vec![])),
            ]),
        ),
        (
            "eval_nongaming",
            Value::Object(vec![
                ("ok".into(), Value::Bool(true)),
                ("rows_scanned".into(), Value::Num(0.0)),
                ("violations".into(), Value::Array(vec![])),
            ]),
        ),
        (
            "rust_status",
            Value::Object(vec![
                ("offline".into(), Value::Bool(true)),
                ("version".into(), Value::Num(100.0)),
                ("threads".into(), Value::Num(1.0)),
                ("daemon".into(), Value::Object(vec![("up".into(), Value::Bool(false))])),
                ("libraries".into(), Value::Object(vec![])),
            ]),
        ),
        (
            "bench_parallel",
            Value::Object(vec![
                ("arms".into(), Value::Num(0.0)),
                ("objectives".into(), Value::Num(0.0)),
                ("samples".into(), Value::Num(0.0)),
                ("pareto_count".into(), Value::Num(0.0)),
                ("total_ms".into(), Value::Num(0.0)),
                ("threads".into(), Value::Num(1.0)),
                ("ok".into(), Value::Bool(true)),
            ]),
        ),
        (
            "invariant_audit",
            Value::Object(vec![
                ("files_scanned".into(), Value::Num(0.0)),
                ("p0_count".into(), Value::Num(0.0)),
                ("p1_count".into(), Value::Num(0.0)),
                ("p2_count".into(), Value::Num(0.0)),
                ("by_class".into(), Value::Object(vec![])),
                ("findings".into(), Value::Array(vec![])),
                ("wall_ms".into(), Value::Num(0.0)),
                ("threads".into(), Value::Num(1.0)),
                ("ok".into(), Value::Bool(true)),
            ]),
        ),
    ];
    for (kind, v) in &synth {
        if let Err(errs) = validate_schema_contract(kind, v) {
            schema_errors.extend(errs.iter().map(|e| format!("{kind}: {e}")));
        }
    }

    // 2. C-ABI version contract.
    let version_ok = ml_genius_parallel::MGP_VERSION == 100;

    // 3. 1t-vs-16t bit-exact determinism smoke.
    let determinism_ok = determinism_smoke();

    // 4. Daemon socket + ferrotorch discovery (informational; never gate on
    //    an optional local service, but always reported).
    let sock = ml_genius_parallel::socket_path();
    let daemon_up = ml_genius_parallel::daemon_up();
    let ferro = PathBuf::from(
        "./target/release/libferrotorch.so",
    );
    let ferrotorch_found = ferro.is_file();

    let ok = schema_errors.is_empty() && version_ok && determinism_ok;
    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius.contract_check/v1".into())),
        ("engine".into(), Value::Str("rust-ml-genius-parallel".into())),
        ("offline".into(), Value::Bool(true)),
        ("cloud_egress".into(), Value::Bool(false)),
        ("generated_utc".into(), Value::Str(ml_genius_parallel::formal_scan::utc_now())),
        ("version".into(), Value::Num(ml_genius_parallel::MGP_VERSION as f64)),
        ("version_ok".into(), Value::Bool(version_ok)),
        ("schema_errors".into(), Value::Array(schema_errors.iter().map(|s| Value::Str(s.clone())).collect())),
        ("schemas_valid".into(), Value::Bool(schema_errors.is_empty())),
        ("determinism_1t_vs_16t".into(), Value::Bool(determinism_ok)),
        ("determinism_ok".into(), Value::Bool(determinism_ok)),
        (
            "daemon".into(),
            Value::Object(vec![
                ("socket".into(), Value::Str(sock.to_string_lossy().to_string())),
                ("up".into(), Value::Bool(daemon_up)),
            ]),
        ),
        ("daemon_up".into(), Value::Bool(daemon_up)),
        (
            "ferrotorch_sm120".into(),
            Value::Object(vec![
                ("found".into(), Value::Bool(ferrotorch_found)),
                (
                    "path".into(),
                    if ferrotorch_found { Value::Str(ferro.to_string_lossy().to_string()) } else { Value::Null },
                ),
            ]),
        ),
        ("threads".into(), Value::Num(ml_genius_parallel::parallel::thread_budget() as f64)),
        (
            "openml_core_kernel_bindings".into(),
            Value::Object(vec![
                ("mgp_version".into(), Value::Str("OpenMLCore.Basic".into())),
                ("mgp_pareto_frontier".into(), Value::Str("OpenMLCore.EvalNonGaming".into())),
                ("mgp_spearman_batch".into(), Value::Str("OpenMLCore.EvalNonGaming".into())),
                ("mgp_eval_nongaming_gate".into(), Value::Str("OpenMLCore.EvalNonGaming".into())),
                ("mgp_batch_population_hillclimb".into(), Value::Str("OpenMLCore.PhysicsDynamics".into())),
                ("mgp_derivative_health_audit".into(), Value::Str("OpenMLCore.PrecisionEnvelopes".into())),
                ("mgp_gradcheck_fd_parity".into(), Value::Str("OpenMLCore.PrecisionEnvelopes".into())),
                ("mgp_feature_entropy_gate".into(), Value::Str("OpenMLCore.NeuromorphicPostAutograd".into())),
                ("mgp_audit_safetensors_file".into(), Value::Str("OpenMLCore.SurgeryAndResume".into())),
            ]),
        ),
        ("wall_ms".into(), Value::Num(t0.elapsed().as_secs_f64() * 1000.0)),
        ("ok".into(), Value::Bool(ok)),
    ]);
    if let Some(out) = &a.out {
        let s = json_min::to_string(&doc);
        let rc = write_out_atomic(&s, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&json_min::to_string(&doc), !a.json);
    if ok {
        0
    } else {
        3
    }
}

// ---------------------------------------------------------------------------
// certify-safetensors & grammar-tournament (Bead oss-core)
// ---------------------------------------------------------------------------

fn cmd_certify_safetensors(a: &Args) -> i32 {
    let Some(target) = resolve_target(a) else {
        eprintln!("ml-genius-rs certify-safetensors: missing <path.safetensors>");
        return 2;
    };
    let (ok, doc, _p0) = ml_genius_parallel::audit_safetensors_file(&target);
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&doc, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&doc, !a.json);
    if ok {
        0
    } else {
        4
    }
}

fn cmd_grammar_tournament(a: &Args) -> i32 {
    let doc = ml_genius_parallel::run_grammar_tournament(a.pop, a.gens, a.seed, a.elite);
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&doc, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&doc, !a.json);
    0
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_grammar_evolve(a: &Args) -> i32 {
    let Some(wd) = a.work_dir.clone().or_else(|| a.positional.first().cloned()).or_else(|| a.target.clone()) else {
        eprintln!("ml-genius-rs grammar-evolve: missing <work_dir>");
        return 2;
    };
    let thr = a.workers.unwrap_or_else(ml_genius_parallel::parallel::thread_budget);
    let opts = ml_genius_parallel::ferrotorch_evolution::GrammarEvolveOpts {
        work_dir: PathBuf::from(wd),
        n_candidates: a.n_candidates,
        k_arms: a.k_arms,
        steps: a.steps,
        target_hw: a.target_hw.clone(),
        bundle_path: a.bundle.clone(),
        seed: if a.seed_explicit { a.seed } else { 20261208 },
        confirm_lockbox: a.confirm_lockbox,
        threads: thr,
    };
    match ml_genius_parallel::ferrotorch_evolution::run_grammar_evolve(&opts) {
        Ok(val) => {
            let doc = json_min::to_string(&val);
            if let Some(out) = &a.out {
                let rc = write_out_atomic(&doc, out);
                if rc != 0 {
                    return rc;
                }
            }
            print_doc(&doc, !a.json);
            0
        }
        Err(e) => {
            eprintln!("ml-genius-rs grammar-evolve failed: {e}");
            3
        }
    }
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_rsi_tree(a: &Args) -> i32 {
    let Some(wd) = a.work_dir.clone().or_else(|| a.positional.first().cloned()).or_else(|| a.target.clone()) else {
        eprintln!("ml-genius-rs rsi-tree: missing --work-dir <dir>");
        return 2;
    };
    let thr = a.workers.unwrap_or_else(ml_genius_parallel::parallel::thread_budget);
    let opts = ml_genius_parallel::ferrotorch_evolution::RsiTreeOpts {
        work_dir: PathBuf::from(wd),
        rounds: a.rounds,
        branches_per_level: a.branches_per_level,
        beam_width: a.beam_width,
        steps_per_level: a.steps_per_level,
        bundle_path: a.bundle.clone(),
        seed: if a.seed_explicit { a.seed } else { 20261214 },
        confirm_lockbox: !a.no_lockbox,
        threads: thr,
    };
    match ml_genius_parallel::ferrotorch_evolution::run_rsi_tree(&opts) {
        Ok(val) => {
            let doc = json_min::to_string(&val);
            if let Some(out) = &a.out {
                let rc = write_out_atomic(&doc, out);
                if rc != 0 {
                    return rc;
                }
            }
            print_doc(&doc, !a.json);
            0
        }
        Err(e) => {
            eprintln!("ml-genius-rs rsi-tree failed: {e}");
            3
        }
    }
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_factorial_branch(a: &Args) -> i32 {
    let Some(wd) = a.work_dir.clone().or_else(|| a.positional.first().cloned()).or_else(|| a.target.clone()) else {
        eprintln!("ml-genius-rs factorial-branch: missing --work-dir <dir>");
        return 2;
    };
    let thr = a.workers.unwrap_or_else(ml_genius_parallel::parallel::thread_budget);
    let opts = ml_genius_parallel::ferrotorch_evolution::RsiTreeOpts {
        work_dir: PathBuf::from(wd),
        rounds: 1,
        branches_per_level: a.branches_per_level,
        beam_width: a.beam_width,
        steps_per_level: a.steps_per_level,
        bundle_path: a.bundle.clone(),
        seed: if a.seed_explicit { a.seed } else { 20261214 },
        confirm_lockbox: !a.no_lockbox,
        threads: thr,
    };
    match ml_genius_parallel::ferrotorch_evolution::run_factorial_branch(&opts) {
        Ok(val) => {
            let doc = json_min::to_string(&val);
            if let Some(out) = &a.out {
                let rc = write_out_atomic(&doc, out);
                if rc != 0 {
                    return rc;
                }
            }
            print_doc(&doc, !a.json);
            0
        }
        Err(e) => {
            eprintln!("ml-genius-rs factorial-branch failed: {e}");
            3
        }
    }
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_pack_run(a: &Args) -> i32 {
    let Some(out_root) = a.out_root.clone().or_else(|| a.work_dir.clone()).or_else(|| a.positional.first().cloned()) else {
        eprintln!("ml-genius-rs pack-run: missing --out-root <dir>");
        return 2;
    };
    let opts = ml_genius_parallel::ferrotorch_evolution::PackRunOpts {
        mode: a.mode.clone(),
        host: a.host.clone(),
        count: a.count,
        threads_per_sub: a.threads_per_sub,
        base_seed: a.base_seed,
        out_root: PathBuf::from(out_root),
        bundle_path: a.bundle.clone(),
        n_candidates: if a.n_candidates == 128 { 256 } else { a.n_candidates },
        k_arms: a.k_arms,
        steps: if a.steps == 40 { 45 } else { a.steps },
        rounds: if a.rounds == 3 { 4 } else { a.rounds },
        branches_per_level: if a.branches_per_level == 16 { 24 } else { a.branches_per_level },
        beam_width: if a.beam_width == 2 { 3 } else { a.beam_width },
        steps_per_level: if a.steps_per_level == 20 { 30 } else { a.steps_per_level },
        confirm_lockbox: a.confirm_lockbox || !a.no_lockbox,
    };
    match ml_genius_parallel::ferrotorch_evolution::run_pack(&opts) {
        Ok(val) => {
            let doc = json_min::to_string(&val);
            if let Some(out) = &a.out {
                let rc = write_out_atomic(&doc, out);
                if rc != 0 {
                    return rc;
                }
            }
            print_doc(&doc, !a.json);
            0
        }
        Err(e) => {
            eprintln!("ml-genius-rs pack-run failed: {e}");
            3
        }
    }
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_ferrotorch_status(a: &Args) -> i32 {
    let doc = ml_genius_parallel::ferrotorch_evolution::ferrotorch_status_json();
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&doc, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&doc, !a.json);
    0
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_port_advisor(a: &Args) -> i32 {
    let mut paths: Vec<PathBuf> = a.scans.iter().map(PathBuf::from).collect();
    if let Some(t) = &a.target {
        paths.push(PathBuf::from(t));
    }
    for p in &a.positional {
        paths.push(PathBuf::from(p));
    }
    let min_sev = ferrotorch::prelude::Severity::from_str_opt(&a.min_severity)
        .unwrap_or(ferrotorch::prelude::Severity::P2);
    let doc = ml_genius_parallel::ferrotorch_evolution::port_advisor_json(&paths, a.live_procs, min_sev);
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&doc, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&doc, !a.json);
    0
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_branch_sweep(a: &Args) -> i32 {
    let Some(wd) = a
        .work_dir
        .clone()
        .or_else(|| a.out_root.clone())
        .or_else(|| a.positional.first().cloned())
        .or_else(|| a.target.clone())
    else {
        eprintln!("ml-genius-rs branch-sweep: missing --work-dir <dir>");
        return 2;
    };
    let thr = a.workers.unwrap_or_else(ml_genius_parallel::parallel::thread_budget);
    let opts = ml_genius_parallel::ferrotorch_evolution::BranchSweepOpts {
        work_dir: PathBuf::from(wd),
        splits: a.splits,
        rounds: a.rounds,
        k_arms: a.k_arms,
        steps: a.steps,
        eta: a.eta,
        target_hw: a.target_hw.clone(),
        bundle_path: a.bundle.clone(),
        seed: if a.seed_explicit { a.seed } else { 20261216 },
        confirm_lockbox: a.confirm_lockbox || !a.no_lockbox,
        threads: thr,
        self_heal: ml_genius_parallel::ferrotorch_evolution::SelfHealConfig {
            enabled: a.self_heal,
            ..Default::default()
        },
    };
    match ml_genius_parallel::ferrotorch_evolution::run_branch_sweep(&opts) {
        Ok(val) => {
            let doc = json_min::to_string(&val);
            if let Some(out) = &a.out {
                let rc = write_out_atomic(&doc, out);
                if rc != 0 {
                    return rc;
                }
            }
            print_doc(&doc, !a.json);
            0
        }
        Err(e) => {
            eprintln!("ml-genius-rs branch-sweep failed: {e}");
            3
        }
    }
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_progressive_branch(a: &Args) -> i32 {
    let wd = a
        .work_dir
        .clone()
        .or_else(|| a.out_root.clone())
        .or_else(|| a.positional.first().cloned())
        .or_else(|| a.target.clone())
        .unwrap_or_else(|| std::env::temp_dir().join("ml_genius_progressive_branch").to_string_lossy().to_string());
    let thr = a.workers.unwrap_or_else(ml_genius_parallel::parallel::thread_budget);
    let opts = ml_genius_parallel::ferrotorch_evolution::ProgressiveBranchOpts {
        work_dir: PathBuf::from(wd),
        steps: a.steps,
        k_arms: a.k_arms,
        target_hw: a.target_hw.clone(),
        bundle_path: a.bundle.as_ref().map(PathBuf::from),
        seed: if a.seed_explicit { a.seed } else { 20261217 },
        threads: thr,
        confirm_lockbox: a.confirm_lockbox && !a.no_lockbox,
    };
    match ml_genius_parallel::ferrotorch_evolution::run_progressive_branch(&opts) {
        Ok(val) => {
            let doc = json_min::to_string(&val);
            if let Some(out) = &a.out {
                let rc = write_out_atomic(&doc, out);
                if rc != 0 {
                    return rc;
                }
            }
            print_doc(&doc, !a.json);
            0
        }
        Err(e) => {
            eprintln!("ml-genius-rs progressive-branch failed: {e}");
            3
        }
    }
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_preflight(a: &Args) -> i32 {
    let cmd = if !a.cmd.trim().is_empty() {
        a.cmd.clone()
    } else if !a.positional.is_empty() {
        a.positional.join(" ")
    } else {
        eprintln!("ml-genius-rs preflight: missing --cmd <command>");
        return 2;
    };
    let thr = a.workers.unwrap_or(4);
    let doc = ml_genius_parallel::ferrotorch_evolution::preflight_cmd_json(&cmd, a.vram_gb, thr);
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&doc, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&doc, !a.json);
    0
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_offload_advise(a: &Args) -> i32 {
    let thr = a.workers.unwrap_or(2);
    let doc = ml_genius_parallel::ferrotorch_evolution::offload_advise_json(
        a.payload_bytes,
        a.seq_ms,
        thr,
        a.gpu_resident,
        a.numa_node,
    );
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&doc, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&doc, !a.json);
    0
}

#[cfg(feature = "ferrotorch-engine")]
fn build_hetero_req_json(a: &Args) -> String {
    format!(
        "{{\"campaign_name\":\"{}\",\"param_count_m\":{:.2},\"d_model\":{},\"d_ff\":{},\"batch_size\":{},\"precision\":\"{}\",\"sparse_2_4\":{},\"needs_fp64_physics\":{},\"context_cached_screening\":{},\"torus_topology\":\"{}\",\"hyper_dim\":{},\"payload_bytes\":{},\"bead\":\"{}\"}}",
        a.campaign.replace('"', ""),
        a.param_m,
        a.d_model,
        a.d_ff,
        a.batch_size,
        a.precision.replace('"', ""),
        a.sparse_2_4,
        a.fp64_stage,
        a.context_cached,
        a.torus.replace('"', ""),
        a.hyper_dim,
        a.payload_bytes,
        a.bead.replace('"', "")
    )
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_hetero_plan(a: &Args) -> i32 {
    let req = build_hetero_req_json(a);
    let doc = ml_genius_parallel::ferrotorch_evolution::hetero_plan_json(&req);
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&doc, out);
        if rc != 0 {
            return rc;
        }
    }
    print_doc(&doc, !a.json);
    0
}

#[cfg(feature = "ferrotorch-engine")]
fn cmd_hetero_emit(a: &Args) -> i32 {
    let req = build_hetero_req_json(a);
    let script = ml_genius_parallel::ferrotorch_evolution::hetero_emit_script(&req);
    if let Some(out) = &a.out {
        let rc = write_out_atomic(&script, out);
        if rc != 0 {
            return rc;
        }
    }
    write_stdout_line(&script);
    0
}
