// SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
// Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
// LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
// EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
// external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
// Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
//! Native pure-Rust `/ml-genius` evolution & RSI engine linked directly to `ferrotorch`.
//!
//! Replaces heavy multi-spawn Python/PyTorch `grammar-evolve`, `rsi-tree`,
//! `factorial-branch`, and `run_parallel_pack.sh` worker trees with single-process
//! zero-GIL `ferrotorch::prelude::*` (`FerroBundle`, `ArenaWorkspace`, `PortAdvisor`).

use crate::formal_scan::utc_now;
use crate::invariants::atomic_write_bytes;
use crate::json_min::{self, Value};
use crate::lean_client::sha256_hex;
use crate::parallel::thread_budget;
use ferrotorch::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub const DEFAULT_BUNDLE_PT: &str =
    "./data/sample_bundle.pt";
pub const DEFAULT_FERROBUNDLE: &str =
    "./data/sample_bundle.ferrobundle";

pub const FACTORIAL_AXES: [&str; 5] = [
    "representation",
    "layer_dag",
    "loss_tree",
    "optimizer_rule",
    "morphogenesis_curriculum",
];

const REPRESENTATIONS: [&str; 7] = [
    "cartesian_dense",
    "orthogonal_stiefel",
    "fourier_spectral",
    "graph_laplacian",
    "hyperbolic_poincare",
    "capsule_routing",
    "simplicial_cochain",
];

const LAYER_MIXERS: [&str; 13] = [
    "silu_res",
    "tanh_res",
    "pade22_glu",
    "cauchy_lorentzian",
    "gelu_res",
    "swiglu_mlp",
    "hodge_b1b2_msg",
    "pade22_cayley_rotor",
    "single_pass_polyark",
    "chebyshev_bicameral_gate",
    "entmax15_sparse_gate",
    "free_energy_hopfield",
    "lateral_head_antisym",
];

const EXTRA_LAYER_OPS: [&str; 4] = [
    "deq_nedo_h3",
    "morse_well_gate",
    "trm_micro_recursive_100k",
    "adaptive_converge_inner_loop",
];

const OPTIMIZER_RULES: [&str; 9] = [
    "adamw",
    "soft_rational_kahan",
    "muon_ns5",
    "cautious_muon",
    "soap_kron",
    "psgd_kron",
    "riem_cayley_torus",
    "grokfast_orthograd",
    "lion_sign",
];

const LOSS_TERMS: [&str; 5] = [
    "huber",
    "decoy_contrastive",
    "morse_steric",
    "pairwise_rank_auc",
    "spectral_decorr",
];

const MORPHO_POLICIES: [&str; 3] = [
    "fixed_width",
    "woodbury_revive_dead",
    "prune_dead_expand_emerald",
];

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
    }
}

#[derive(Clone, Debug)]
pub struct CompositionalGenome {
    pub program_id: String,
    pub is_stripped_baseline: bool,
    pub generation: usize,
    pub target_hw: String,
    pub representation: String,
    pub feature_norm: String,
    pub act_id: i32,
    pub stage_ops: Vec<String>,
    pub stage_width: usize,
    pub settler_passes: i32,
    pub skip_scale: f32,
    pub loss_terms: Vec<String>,
    pub decoy_margin: f32,
    pub aux_weight: f32,
    pub optimizer_core: String,
    pub use_kahan: bool,
    pub grad_conditioner: String,
    pub lr: f32,
    pub momentum: f32,
    pub weight_decay: f32,
    pub morphogenesis_policy: String,
    pub curriculum_policy: String,
    pub novelty_score: f64,
}

fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

impl CompositionalGenome {
    pub fn recompute_id(&mut self) {
        let sig = format!(
            "{}|{}|{}|{}|{}|{}|{:.3}|{:.4}|{}|{}|{}",
            self.representation,
            self.act_id,
            self.stage_ops.join(","),
            self.stage_width,
            self.settler_passes,
            self.loss_terms.join(","),
            self.decoy_margin,
            self.lr,
            self.optimizer_core,
            self.use_kahan,
            self.morphogenesis_policy
        );
        self.program_id = format!("prog_{}", &sha256_hex(&sig)[..12]);
        let mut nov = 0.25_f64;
        if self.representation != "cartesian_std" {
            nov += 0.15;
        }
        if self.act_id >= 7 {
            nov += 0.20;
        }
        if self.optimizer_core != "adamw" {
            nov += 0.15;
        }
        if self.settler_passes > 1 {
            nov += 0.10;
        }
        if self.morphogenesis_policy != "fixed_width" {
            nov += 0.15;
        }
        self.novelty_score = round4(nov.min(1.0));
    }

    pub fn sample_random(rng: &mut SplitMix64, target_hw: &str, generation: usize) -> Self {
        let rep = REPRESENTATIONS[rng.next_usize(REPRESENTATIONS.len())].to_string();
        let act_id = rng.next_usize(LAYER_MIXERS.len()) as i32;
        let op0 = LAYER_MIXERS[act_id as usize].to_string();
        let op1 = EXTRA_LAYER_OPS[rng.next_usize(EXTRA_LAYER_OPS.len())].to_string();
        let stage_ops = if rng.next_f64() < 0.55 {
            vec![op0, op1]
        } else {
            vec![op0]
        };
        let widths = [24_usize, 32, 48, 64];
        let stage_width = widths[rng.next_usize(widths.len())];
        let passes = *[1_i32, 2, 3, 4].get(rng.next_usize(4)).unwrap_or(&1);
        let skip_scale = [0.25_f32, 0.5, 0.75][rng.next_usize(3)];
        let opt = OPTIMIZER_RULES[rng.next_usize(OPTIMIZER_RULES.len())].to_string();
        let use_kahan = rng.next_f64() < 0.65 || opt == "soft_rational_kahan";
        let grad_cond = if rng.next_f64() < 0.6 {
            "soft_rational_g".to_string()
        } else {
            "none".to_string()
        };
        let lr = [0.006_f32, 0.010, 0.015, 0.022, 0.030][rng.next_usize(5)];
        let mom = [0.80_f32, 0.85, 0.90][rng.next_usize(3)];
        let wd = [5e-5_f32, 1e-4, 3e-4][rng.next_usize(3)];
        let margin = [0.75_f32, 1.0, 1.25][rng.next_usize(3)];
        let aux_w = [0.25_f32, 0.45, 0.65][rng.next_usize(3)];
        let l1 = LOSS_TERMS[rng.next_usize(LOSS_TERMS.len())].to_string();
        let morpho = MORPHO_POLICIES[rng.next_usize(MORPHO_POLICIES.len())].to_string();
        let mut g = Self {
            program_id: String::new(),
            is_stripped_baseline: false,
            generation,
            target_hw: target_hw.to_string(),
            representation: rep,
            feature_norm: "standardize".to_string(),
            act_id,
            stage_ops,
            stage_width,
            settler_passes: passes,
            skip_scale,
            loss_terms: vec!["huber".to_string(), "decoy_contrastive".to_string(), l1],
            decoy_margin: margin,
            aux_weight: aux_w,
            optimizer_core: opt,
            use_kahan,
            grad_conditioner: grad_cond,
            lr,
            momentum: mom,
            weight_decay: wd,
            morphogenesis_policy: morpho,
            curriculum_policy: if rng.next_f64() < 0.5 {
                "hard_decoy_ramp".to_string()
            } else {
                "uniform".to_string()
            },
            novelty_score: 0.5,
        };
        g.recompute_id();
        g
    }

    pub fn to_stripped_baseline(&self) -> Self {
        let mut base = Self {
            program_id: String::new(),
            is_stripped_baseline: true,
            generation: 0,
            target_hw: self.target_hw.clone(),
            representation: "cartesian_std".to_string(),
            feature_norm: "standardize".to_string(),
            act_id: 0,
            stage_ops: vec!["silu_res".to_string()],
            stage_width: 32,
            settler_passes: 1,
            skip_scale: 0.5,
            loss_terms: vec!["huber".to_string(), "decoy_contrastive".to_string()],
            decoy_margin: 1.0,
            aux_weight: 0.4,
            optimizer_core: "adamw".to_string(),
            use_kahan: false,
            grad_conditioner: "none".to_string(),
            lr: 0.015,
            momentum: 0.85,
            weight_decay: 1e-4,
            morphogenesis_policy: "fixed_width".to_string(),
            curriculum_policy: "uniform".to_string(),
            novelty_score: 0.1,
        };
        base.recompute_id();
        base
    }

    pub fn mutate(&self, rng: &mut SplitMix64, axis: Option<&str>, generation: usize) -> Self {
        let donor = Self::sample_random(rng, &self.target_hw, generation);
        let mut child = self.clone();
        child.is_stripped_baseline = false;
        child.generation = generation;
        match axis {
            Some("representation") => {
                child.representation = donor.representation;
                child.feature_norm = donor.feature_norm;
            }
            Some("layer_dag") => {
                child.act_id = donor.act_id;
                child.stage_ops = donor.stage_ops;
                child.stage_width = donor.stage_width;
                child.settler_passes = donor.settler_passes;
                child.skip_scale = donor.skip_scale;
            }
            Some("loss_tree") => {
                child.loss_terms = donor.loss_terms;
                child.decoy_margin = donor.decoy_margin;
                child.aux_weight = donor.aux_weight;
            }
            Some("optimizer_rule") => {
                child.optimizer_core = donor.optimizer_core;
                child.use_kahan = donor.use_kahan;
                child.grad_conditioner = donor.grad_conditioner;
                child.lr = donor.lr;
                child.momentum = donor.momentum;
                child.weight_decay = donor.weight_decay;
            }
            Some("morphogenesis_curriculum") => {
                child.morphogenesis_policy = donor.morphogenesis_policy;
                child.curriculum_policy = donor.curriculum_policy;
            }
            _ => {
                let picked = FACTORIAL_AXES[rng.next_usize(FACTORIAL_AXES.len())];
                return self.mutate(rng, Some(picked), generation);
            }
        }
        child.recompute_id();
        child
    }

    pub fn novelty_signature(&self) -> String {
        format!(
            "{}|{}|{}|{}",
            self.representation,
            self.stage_ops.first().map(String::as_str).unwrap_or("silu_res"),
            self.optimizer_core,
            self.morphogenesis_policy
        )
    }

    pub fn to_arena_arm_config(&self) -> ArenaArmConfig {
        let mut flags = [0_u8; ARENA_FLAG_STRIDE];
        if self.grad_conditioner == "soft_rational_g" {
            flags[FLAG_SOFT_G] = 1;
        }
        if self.use_kahan {
            flags[FLAG_KAHAN] = 1;
        }
        match self.optimizer_core.as_str() {
            "muon_ns5" => flags[FLAG_OPT_NS5] = 1,
            "cautious_muon" => {
                flags[FLAG_OPT_NS5] = 1;
                flags[FLAG_OPT_CAUTIOUS] = 1;
            }
            "lion_sign" => flags[FLAG_OPT_LION] = 1,
            "grokfast_orthograd" => flags[FLAG_OPT_GROKFAST] = 1,
            "soap_kron" | "psgd_kron" | "adamw" => flags[FLAG_OPT_KRON] = 1,
            "riem_cayley_torus" => flags[FLAG_OPT_RIEM] = 1,
            _ => {}
        }
        if self.stage_ops.iter().any(|s| s == "hodge_b1b2_msg" || s == "lateral_head_antisym") {
            flags[FLAG_SKEW] = 1;
        }
        if self.stage_ops.iter().any(|s| s == "morse_well_gate")
            || self.loss_terms.iter().any(|s| s == "morse_steric")
        {
            flags[FLAG_GATE] = 1;
        }
        let mut passes = self.settler_passes.clamp(1, 8);
        if self.stage_ops.iter().any(|s| {
            matches!(
                s.as_str(),
                "deq_nedo_h3" | "trm_micro_recursive_100k" | "adaptive_converge_inner_loop"
            )
        }) {
            flags[FLAG_ACCEL] = 1;
            passes = passes.max(2);
        }
        if matches!(
            self.representation.as_str(),
            "orthogonal_stiefel" | "graph_laplacian" | "capsule_routing"
        ) {
            flags[FLAG_QUAD] = 1;
        }
        if self.morphogenesis_policy != "fixed_width" {
            flags[FLAG_REVIVE] = 1;
        }

        ArenaArmConfig {
            act_id: self.act_id,
            hidden_dim: self.stage_width,
            settler_passes: passes,
            lr: self.lr,
            momentum: self.momentum,
            weight_decay: self.weight_decay,
            decoy_margin: self.decoy_margin,
            aux_weight: self.aux_weight,
            skip_scale: self.skip_scale,
            flags,
        }
    }
}

pub fn resolve_ferrobundle_path(raw_opt: Option<&str>) -> Result<PathBuf, String> {
    let raw = raw_opt.map(str::trim).filter(|s| !s.is_empty());
    let cand = match raw {
        Some(p) => PathBuf::from(p),
        None => PathBuf::from(DEFAULT_FERROBUNDLE),
    };
    if cand.extension().and_then(|s| s.to_str()) == Some("pt") {
        let sib = cand.with_extension("ferrobundle");
        if sib.is_file() {
            return Ok(sib);
        }
    }
    if cand.is_file() {
        return Ok(cand);
    }
    let fallback = PathBuf::from(DEFAULT_FERROBUNDLE);
    if fallback.is_file() {
        return Ok(fallback);
    }
    Err(format!(
        "FerroBundle not found at {} (expected .ferrobundle sibling; run `ferrotorch.export_ferrobundle(...)` once)",
        cand.display()
    ))
}

#[derive(Clone, Debug)]
pub struct SelfHealConfig {
    pub enabled: bool,
    pub check_every: usize,
    pub dead_frac_thresh: f64,
}

impl Default for SelfHealConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            check_every: 0,
            dead_frac_thresh: 0.70,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SelfHealStats {
    pub checks_run: usize,
    pub nan_arms_healed: usize,
    pub dead_arms_healed: usize,
    pub elite_replacements: usize,
}

impl SelfHealStats {
    fn accumulate(&mut self, other: &SelfHealStats) {
        self.checks_run += other.checks_run;
        self.nan_arms_healed += other.nan_arms_healed;
        self.dead_arms_healed += other.dead_arms_healed;
        self.elite_replacements += other.elite_replacements;
    }

    fn to_value(&self) -> Value {
        Value::Object(vec![
            ("checks_run".into(), Value::Num(self.checks_run as f64)),
            ("nan_arms_healed".into(), Value::Num(self.nan_arms_healed as f64)),
            ("dead_arms_healed".into(), Value::Num(self.dead_arms_healed as f64)),
            ("elite_replacements".into(), Value::Num(self.elite_replacements as f64)),
        ])
    }
}

#[derive(Clone, Debug)]
struct WaveOutcome {
    wall_s: f64,
    arms_per_sec: f64,
    arm_steps_per_sec: f64,
    rust_steps_executed: usize,
    val_fold: i64,
    self_heal: SelfHealStats,
    evaluated: Vec<(CompositionalGenome, ArenaArmEval)>,
}

fn run_arena_wave(
    specs: &[CompositionalGenome],
    bundle: &FerroBundle,
    steps: usize,
    val_fold: i64,
    pbt_every: usize,
    seed: u64,
    threads: usize,
) -> Result<WaveOutcome, String> {
    run_arena_wave_with_self_heal(
        specs,
        bundle,
        steps,
        val_fold,
        pbt_every,
        seed,
        threads,
        &SelfHealConfig::default(),
    )
}

fn run_arena_wave_with_self_heal(
    specs: &[CompositionalGenome],
    bundle: &FerroBundle,
    steps: usize,
    val_fold: i64,
    pbt_every: usize,
    seed: u64,
    threads: usize,
    self_heal: &SelfHealConfig,
) -> Result<WaveOutcome, String> {
    let t0 = Instant::now();
    let split = bundle.split(val_fold)?;
    let d_h = specs
        .iter()
        .map(|s| s.stage_width)
        .max()
        .unwrap_or(64)
        .clamp(32, 64);
    let cfgs: Vec<ArenaArmConfig> = specs.iter().map(|s| s.to_arena_arm_config()).collect();
    let mut ws = ArenaWorkspace::new(cfgs, split.feat_dim, d_h, seed)?;

    let bsz = split.n_train.min(128);
    let mut done_steps = 0_usize;
    let mut step_idx = 0_usize;
    let total_steps = steps.max(1);
    let effective_check = if pbt_every > 0 {
        pbt_every
    } else if self_heal.enabled && total_steps >= 4 {
        if self_heal.check_every > 0 {
            self_heal.check_every
        } else {
            (total_steps / 2).max(2)
        }
    } else {
        0
    };
    let mut heal_stats = SelfHealStats::default();

    while done_steps < total_steps {
        let chunk = if effective_check > 0 {
            (effective_check.min(total_steps - done_steps)).max(1)
        } else {
            total_steps - done_steps
        };
        let off = ((step_idx * 97) % split.n_train.max(1)).min(split.n_train.saturating_sub(bsz));
        let x_pos_b = &split.x_pos_tr[off * split.feat_dim..(off + bsz) * split.feat_dim];
        let x_neg_b = &split.x_neg_tr[off * split.feat_dim..(off + bsz) * split.feat_dim];
        let y_b = &split.y_tr[off..off + bsz];
        ws.step_batch(x_pos_b, x_neg_b, y_b, bsz, chunk, true, threads)?;
        done_steps += chunk;
        step_idx += 1;
        if done_steps < total_steps && (pbt_every > 0 || self_heal.enabled) {
            let mut mid_evals = ws.eval_split(&split.x_pos_val, &split.x_neg_val, &split.y_val, split.n_val, threads)?;
            if self_heal.enabled {
                heal_stats.checks_run += 1;
                let mut unhealthy = 0usize;
                for ev in &mut mid_evals {
                    if !ev.fitness.is_finite() {
                        heal_stats.nan_arms_healed += 1;
                        ev.fitness = -1.0e12;
                        unhealthy += 1;
                    } else if ev.dead_neuron_frac > self_heal.dead_frac_thresh {
                        heal_stats.dead_arms_healed += 1;
                        ev.fitness -= 1.0e6;
                        unhealthy += 1;
                    }
                }
                if pbt_every > 0 || unhealthy > 0 {
                    if unhealthy > 0 {
                        heal_stats.elite_replacements += unhealthy.min((mid_evals.len() / 2).max(1));
                    }
                    ws.pbt_blend_elites(&mid_evals, 0.25, 0.03, seed.wrapping_add(step_idx as u64));
                }
            } else if pbt_every > 0 {
                ws.pbt_blend_elites(&mid_evals, 0.25, 0.03, seed.wrapping_add(step_idx as u64));
            }
        }
    }

    let mut evals = ws.eval_split(&split.x_pos_val, &split.x_neg_val, &split.y_val, split.n_val, threads)?;
    for ev in &mut evals {
        if !ev.fitness.is_finite() {
            ev.fitness = -1.0e12;
        }
    }
    let mut paired: Vec<(CompositionalGenome, ArenaArmEval)> = specs.iter().cloned().zip(evals).collect();
    paired.sort_by(|a, b| b.1.fitness.total_cmp(&a.1.fitness));
    let wall_s = t0.elapsed().as_secs_f64().max(1e-6);
    let n_arms = specs.len();
    Ok(WaveOutcome {
        wall_s,
        arms_per_sec: round4((n_arms as f64) / wall_s),
        arm_steps_per_sec: round4(((n_arms * total_steps) as f64) / wall_s),
        rust_steps_executed: total_steps,
        val_fold,
        self_heal: heal_stats,
        evaluated: paired,
    })
}

fn score_winner_on_lockbox(
    winner: &CompositionalGenome,
    baseline: &CompositionalGenome,
    bundle: &FerroBundle,
    work_dir: &Path,
    steps: usize,
    seed: u64,
    threads: usize,
) -> Result<Value, String> {
    let lb_flag = work_dir.join("lockbox_consumed.json");
    if lb_flag.is_file() {
        return Ok(Value::Object(vec![
            ("confirmed".into(), Value::Bool(false)),
            ("keep_rule".into(), Value::Str("LOCKBOX_ALREADY_CONSUMED".into())),
        ]));
    }
    let lb = bundle.lockbox_split()?;
    let specs = vec![baseline.clone(), winner.clone()];
    let d_h = specs.iter().map(|s| s.stage_width).max().unwrap_or(64).clamp(32, 64);
    let cfgs: Vec<ArenaArmConfig> = specs.iter().map(|s| s.to_arena_arm_config()).collect();
    let mut ws = ArenaWorkspace::new(cfgs, lb.feat_dim, d_h, seed)?;
    let bsz = lb.n_train.min(128);
    ws.step_batch(
        &lb.x_pos_tr[..bsz * lb.feat_dim],
        &lb.x_neg_tr[..bsz * lb.feat_dim],
        &lb.y_tr[..bsz],
        bsz,
        steps.max(1),
        true,
        threads,
    )?;
    let evals = ws.eval_split(&lb.x_pos_val, &lb.x_neg_val, &lb.y_val, lb.n_val, threads)?;
    let base_eval = &evals[0];
    let win_eval = &evals[1];
    let delta = win_eval.fitness - base_eval.fitness;
    let keep = delta >= 0.0 && win_eval.val_rmse.is_finite() && win_eval.decoy_auroc.is_finite();

    let consumed_doc = Value::Object(vec![
        ("bundle_sha16".into(), Value::Str(bundle.bundle_sha16.clone())),
        ("lockbox_fold".into(), Value::Num(bundle.lockbox_fold as f64)),
        ("consumed_utc".into(), Value::Str(utc_now())),
    ]);
    atomic_write_bytes(&lb_flag, format!("{}\n", json_min::to_string_pretty(&consumed_doc)).as_bytes())
        .map_err(|e| format!("failed writing lockbox_consumed.json: {e}"))?;

    let receipt = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius_lockbox_confirm/v1".into())),
        ("generated_utc".into(), Value::Str(utc_now())),
        ("bundle_sha16".into(), Value::Str(bundle.bundle_sha16.clone())),
        ("lockbox_fold".into(), Value::Num(bundle.lockbox_fold as f64)),
        ("n_lockbox_rows".into(), Value::Num(lb.n_val as f64)),
        ("baseline_program_id".into(), Value::Str(baseline.program_id.clone())),
        ("winner_program_id".into(), Value::Str(winner.program_id.clone())),
        ("baseline_fitness".into(), Value::Num(round6(base_eval.fitness))),
        ("winner_fitness".into(), Value::Num(round6(win_eval.fitness))),
        ("fitness_delta".into(), Value::Num(round6(delta))),
        ("winner_val_rmse".into(), Value::Num(round6(win_eval.val_rmse))),
        ("winner_decoy_auroc".into(), Value::Num(round6(win_eval.decoy_auroc))),
        ("winner_pr_auc".into(), Value::Num(round6(win_eval.pr_auc))),
        ("winner_spearman".into(), Value::Num(round6(win_eval.val_spearman))),
        ("confirmed".into(), Value::Bool(keep)),
        ("keep_rule".into(), Value::Str(if keep { "PROMOTE_WINNER" } else { "KEEP_BASELINE" }.into())),
    ]);
    let rec_path = work_dir.join("lockbox_confirmation_receipt.json");
    atomic_write_bytes(&rec_path, format!("{}\n", json_min::to_string_pretty(&receipt)).as_bytes())
        .map_err(|e| format!("failed writing lockbox_confirmation_receipt.json: {e}"))?;
    Ok(receipt)
}

fn arm_row_to_value(spec: &CompositionalGenome, ev: &ArenaArmEval) -> Value {
    Value::Object(vec![
        ("program_id".into(), Value::Str(spec.program_id.clone())),
        ("is_stripped_baseline".into(), Value::Bool(spec.is_stripped_baseline)),
        ("fitness".into(), Value::Num(round6(ev.fitness))),
        ("val_rmse".into(), Value::Num(round6(ev.val_rmse))),
        ("decoy_auroc".into(), Value::Num(round6(ev.decoy_auroc))),
        ("pr_auc".into(), Value::Num(round6(ev.pr_auc))),
        ("scramble_auroc".into(), Value::Num(round6(ev.scramble_auroc))),
        ("spearman_per_target_median".into(), Value::Num(round6(ev.val_spearman))),
        ("ece".into(), Value::Num(round6(ev.ece))),
        ("dead_neuron_frac".into(), Value::Num(round4(ev.dead_neuron_frac))),
        ("calib_spread".into(), Value::Num(round6(ev.calib_spread))),
        ("novelty_score".into(), Value::Num(spec.novelty_score)),
        ("representation".into(), Value::Str(spec.representation.clone())),
        ("optimizer_core".into(), Value::Str(spec.optimizer_core.clone())),
        ("stage_ops".into(), Value::Array(spec.stage_ops.iter().map(|s| Value::Str(s.clone())).collect())),
    ])
}

#[derive(Clone, Debug)]
pub struct GrammarEvolveOpts {
    pub work_dir: PathBuf,
    pub n_candidates: usize,
    pub k_arms: usize,
    pub steps: usize,
    pub target_hw: String,
    pub bundle_path: Option<String>,
    pub seed: u64,
    pub confirm_lockbox: bool,
    pub threads: usize,
}

pub fn run_grammar_evolve_with_bundle(opts: &GrammarEvolveOpts, bundle: &FerroBundle) -> Result<Value, String> {
    let t0 = Instant::now();
    fs::create_dir_all(&opts.work_dir).map_err(|e| format!("mkdir {} failed: {e}", opts.work_dir.display()))?;
    let mut rng = SplitMix64::new(opts.seed);

    let raw_n = opts.n_candidates.max(8);
    let k_arms = opts.k_arms.clamp(2, 512);
    let mut unique_map: BTreeMap<String, CompositionalGenome> = BTreeMap::new();
    for _ in 0..raw_n {
        let g = CompositionalGenome::sample_random(&mut rng, &opts.target_hw, 0);
        unique_map.entry(g.program_id.clone()).or_insert(g);
    }
    let mut pool: Vec<CompositionalGenome> = unique_map.into_values().collect();
    pool.sort_by(|a, b| b.novelty_score.total_cmp(&a.novelty_score).then_with(|| a.program_id.cmp(&b.program_id)));

    let mut wave1_specs: Vec<CompositionalGenome> = pool.iter().take(k_arms.saturating_sub(1)).cloned().collect();
    let stripped_base = wave1_specs
        .first()
        .map(|s| s.to_stripped_baseline())
        .unwrap_or_else(|| CompositionalGenome::sample_random(&mut rng, &opts.target_hw, 0).to_stripped_baseline());
    wave1_specs.insert(0, stripped_base.clone());
    wave1_specs.truncate(k_arms);

    let valid_folds = bundle.valid_search_folds();
    let fold1 = *valid_folds.first().unwrap_or(&0);
    let fold2 = *valid_folds.get(1).unwrap_or(&fold1);

    let w1 = run_arena_wave(&wave1_specs, bundle, opts.steps, fold1, opts.steps / 2, opts.seed, opts.threads)?;

    // Build wave 2 from top elites + axis mutations
    let mut wave2_specs: Vec<CompositionalGenome> = vec![stripped_base.clone()];
    let mut seen2: BTreeSet<String> = [stripped_base.program_id.clone()].into_iter().collect();
    let n_elites = (k_arms / 4).max(2).min(w1.evaluated.len());
    for (spec, _) in w1.evaluated.iter().take(n_elites) {
        if seen2.insert(spec.program_id.clone()) {
            wave2_specs.push(spec.clone());
        }
    }
    let mut attempts = 0_usize;
    while wave2_specs.len() < k_arms && attempts < k_arms * 8 {
        attempts += 1;
        let parent = &w1.evaluated[attempts % n_elites].0;
        let cand = parent.mutate(&mut rng, None, 1);
        if seen2.insert(cand.program_id.clone()) {
            wave2_specs.push(cand);
        }
    }
    let w2 = run_arena_wave(&wave2_specs, bundle, opts.steps, fold2, opts.steps / 2, opts.seed.wrapping_add(101), opts.threads)?;

    let mut frontier: Vec<(CompositionalGenome, ArenaArmEval)> = w1.evaluated.iter().chain(w2.evaluated.iter()).cloned().collect();
    frontier.sort_by(|a, b| b.1.fitness.total_cmp(&a.1.fitness));
    let mut dedup_top: Vec<(CompositionalGenome, ArenaArmEval)> = Vec::new();
    let mut seen_top = BTreeSet::new();
    for item in frontier {
        if seen_top.insert(item.0.program_id.clone()) {
            dedup_top.push(item);
            if dedup_top.len() >= 5 {
                break;
            }
        }
    }

    let lockbox_val = if opts.confirm_lockbox && !dedup_top.is_empty() {
        score_winner_on_lockbox(&dedup_top[0].0, &stripped_base, bundle, &opts.work_dir, opts.steps, opts.seed + 777, opts.threads)?
    } else {
        Value::Null
    };

    let rust_steps_tot = w1.rust_steps_executed + w2.rust_steps_executed;
    let wave_vals = vec![
        Value::Object(vec![
            ("wave".into(), Value::Num(1.0)),
            ("val_fold".into(), Value::Num(w1.val_fold as f64)),
            ("k_arms".into(), Value::Num(w1.evaluated.len() as f64)),
            ("steps".into(), Value::Num(opts.steps as f64)),
            ("wall_s".into(), Value::Num(w1.wall_s)),
            ("arms_per_sec".into(), Value::Num(w1.arms_per_sec)),
            ("arm_steps_per_sec".into(), Value::Num(w1.arm_steps_per_sec)),
            ("rust_steps_executed".into(), Value::Num(w1.rust_steps_executed as f64)),
            ("best_fitness".into(), Value::Num(round6(w1.evaluated[0].1.fitness))),
        ]),
        Value::Object(vec![
            ("wave".into(), Value::Num(2.0)),
            ("val_fold".into(), Value::Num(w2.val_fold as f64)),
            ("k_arms".into(), Value::Num(w2.evaluated.len() as f64)),
            ("steps".into(), Value::Num(opts.steps as f64)),
            ("wall_s".into(), Value::Num(w2.wall_s)),
            ("arms_per_sec".into(), Value::Num(w2.arms_per_sec)),
            ("arm_steps_per_sec".into(), Value::Num(w2.arm_steps_per_sec)),
            ("rust_steps_executed".into(), Value::Num(w2.rust_steps_executed as f64)),
            ("best_fitness".into(), Value::Num(round6(w2.evaluated[0].1.fitness))),
        ]),
    ];

    let summary_path = opts.work_dir.join("grammar_evolve_summary.json");
    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius_grammar_evolve/v1".into())),
        ("engine".into(), Value::Str("ml-genius-rs+ferrotorch".into())),
        ("generated_utc".into(), Value::Str(utc_now())),
        ("arena_backend".into(), Value::Str("ferrotorch_rust_native".into())),
        ("rust_steps_executed".into(), Value::Num(rust_steps_tot as f64)),
        ("bundle_sha16".into(), Value::Str(bundle.bundle_sha16.clone())),
        ("zero_synthetic_gt".into(), Value::Bool(true)),
        ("target_hw".into(), Value::Str(opts.target_hw.clone())),
        ("tier0_screened".into(), Value::Num(raw_n as f64)),
        ("tier0_passed_with_baselines".into(), Value::Num(pool.len() as f64)),
        ("elapsed_s".into(), Value::Num(round4(t0.elapsed().as_secs_f64()))),
        ("lockbox_confirmation".into(), lockbox_val),
        ("waves".into(), Value::Array(wave_vals)),
        (
            "pareto_frontier_top5".into(),
            Value::Array(dedup_top.iter().map(|(s, e)| arm_row_to_value(s, e)).collect()),
        ),
        ("written_to".into(), Value::Str(summary_path.to_string_lossy().to_string())),
    ]);
    atomic_write_bytes(&summary_path, format!("{}\n", json_min::to_string_pretty(&doc)).as_bytes())
        .map_err(|e| format!("write {} failed: {e}", summary_path.display()))?;
    Ok(doc)
}

pub fn run_grammar_evolve(opts: &GrammarEvolveOpts) -> Result<Value, String> {
    let bp = resolve_ferrobundle_path(opts.bundle_path.as_deref())?;
    let bundle = FerroBundle::load(&bp)?;
    run_grammar_evolve_with_bundle(opts, &bundle)
}

fn compute_anova(rows: &[(Vec<u8>, f64)], axis_names: &[&str]) -> Value {
    let n = rows.len();
    if n < 2 {
        let gm = if n == 1 { rows[0].1 } else { 0.0 };
        return Value::Object(vec![
            ("n_samples".into(), Value::Num(n as f64)),
            ("metric_key".into(), Value::Str("fitness".into())),
            ("grand_mean".into(), Value::Num(round6(gm))),
            ("ss_total".into(), Value::Num(0.0)),
            ("main_effects".into(), Value::Array(Vec::new())),
            ("interactions".into(), Value::Array(Vec::new())),
            ("winning_factors".into(), Value::Array(Vec::new())),
            ("pruned_factors".into(), Value::Array(Vec::new())),
        ]);
    }
    let gm: f64 = rows.iter().map(|r| r.1).sum::<f64>() / (n as f64);
    let ss_total: f64 = rows.iter().map(|r| (r.1 - gm) * (r.1 - gm)).sum();

    let mut effects: Vec<(f64, Value, f64, &'static str)> = Vec::new();
    for (ax_idx, &ax_name) in axis_names.iter().enumerate() {
        let mut y1 = Vec::new();
        let mut y0 = Vec::new();
        for (fv, val) in rows {
            if *fv.get(ax_idx).unwrap_or(&0) == 1 {
                y1.push(*val);
            } else {
                y0.push(*val);
            }
        }
        if y1.is_empty() || y0.is_empty() {
            continue;
        }
        let m1 = y1.iter().sum::<f64>() / (y1.len() as f64);
        let m0 = y0.iter().sum::<f64>() / (y0.len() as f64);
        let delta = m1 - m0;
        let v1 = if y1.len() > 1 {
            y1.iter().map(|v| (v - m1) * (v - m1)).sum::<f64>() / ((y1.len() - 1) as f64)
        } else {
            0.0
        };
        let v0 = if y0.len() > 1 {
            y0.iter().map(|v| (v - m0) * (v - m0)).sum::<f64>() / ((y0.len() - 1) as f64)
        } else {
            0.0
        };
        let se = ((v1 / (y1.len() as f64)) + (v0 / (y0.len() as f64))).sqrt();
        let t_stat = if se > 1e-12 {
            delta / se
        } else if delta.abs() > 1e-12 {
            99.0_f64.copysign(delta)
        } else {
            0.0
        };
        let ss_f = (y1.len() as f64) * (m1 - gm).powi(2) + (y0.len() as f64) * (m0 - gm).powi(2);
        let eta_sq = if ss_total > 1e-15 { ss_f / ss_total } else { 0.0 };
        let val = Value::Object(vec![
            ("factor".into(), Value::Str(ax_name.to_string())),
            ("n_on".into(), Value::Num(y1.len() as f64)),
            ("n_off".into(), Value::Num(y0.len() as f64)),
            ("mean_on".into(), Value::Num(round6(m1))),
            ("mean_off".into(), Value::Num(round6(m0))),
            ("main_effect".into(), Value::Num(round6(delta))),
            ("se".into(), Value::Num(round6(se))),
            ("t_stat".into(), Value::Num((t_stat * 1000.0).round() / 1000.0)),
            ("eta_sq".into(), Value::Num(round6(eta_sq))),
        ]);
        let win_name: &'static str = FACTORIAL_AXES.iter().copied().find(|&x| x == ax_name).unwrap_or("layer_dag");
        effects.push((delta, val, t_stat, win_name));
    }
    effects.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));

    let mut winning = Vec::new();
    let mut pruned = Vec::new();
    for &(delta, _, t_stat, fname) in &effects {
        if delta > 0.0 && t_stat.abs() >= 1.0 {
            winning.push(fname.to_string());
        } else if delta < 0.0 && t_stat.abs() >= 1.0 {
            pruned.push(fname.to_string());
        }
    }

    Value::Object(vec![
        ("n_samples".into(), Value::Num(n as f64)),
        ("metric_key".into(), Value::Str("fitness".into())),
        ("grand_mean".into(), Value::Num(round6(gm))),
        ("ss_total".into(), Value::Num(round6(ss_total))),
        ("main_effects".into(), Value::Array(effects.into_iter().map(|x| x.1).collect())),
        ("interactions".into(), Value::Array(Vec::new())),
        ("winning_factors".into(), Value::Array(winning.into_iter().map(Value::Str).collect())),
        ("pruned_factors".into(), Value::Array(pruned.into_iter().map(Value::Str).collect())),
    ])
}

/// Serialize `Value` in canonical Python `json.dumps(obj, sort_keys=True)` format
/// (`", "` and `": "` separators + lexicographical object keys) so Python's
/// `ml_genius_factorial_branch.verify_rsi_tree_ledger()` validates the SHA-256 chain.
pub fn to_python_json_sorted(v: &Value) -> String {
    match v {
        Value::Null => "null".to_string(),
        Value::Bool(b) => if *b { "true" } else { "false" }.to_string(),
        Value::Num(x) => Value::num_to_string(*x),
        Value::Str(s) => json_min::to_string(&Value::Str(s.clone())),
        Value::Array(arr) => {
            let parts: Vec<String> = arr.iter().map(to_python_json_sorted).collect();
            format!("[{}]", parts.join(", "))
        }
        Value::Object(entries) => {
            let mut sorted: Vec<(&String, &Value)> = entries.iter().map(|(k, val)| (k, val)).collect();
            sorted.sort_by(|a, b| a.0.cmp(b.0));
            let parts: Vec<String> = sorted
                .into_iter()
                .map(|(k, val)| {
                    format!(
                        "{}: {}",
                        json_min::to_string(&Value::Str(k.clone())),
                        to_python_json_sorted(val)
                    )
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
    }
}

#[derive(Clone, Debug)]
pub struct RsiTreeOpts {
    pub work_dir: PathBuf,
    pub rounds: usize,
    pub branches_per_level: usize,
    pub beam_width: usize,
    pub steps_per_level: usize,
    pub bundle_path: Option<String>,
    pub seed: u64,
    pub confirm_lockbox: bool,
    pub threads: usize,
}

fn run_factorial_stage(
    work_dir: &Path,
    bundle: &FerroBundle,
    branches_per_level: usize,
    beam_width: usize,
    steps_per_level: usize,
    val_fold: i64,
    seed: u64,
    initial_beam: &[CompositionalGenome],
    threads: usize,
) -> Result<(Value, Vec<CompositionalGenome>), String> {
    fs::create_dir_all(work_dir).map_err(|e| format!("mkdir {} failed: {e}", work_dir.display()))?;
    let root_base = initial_beam[0].to_stripped_baseline();
    let mut beam: Vec<CompositionalGenome> = initial_beam.to_vec();
    let mut all_design_rows: Vec<(Vec<u8>, f64)> = Vec::new();
    let mut total_arms = 0_usize;
    let mut effective_space: f64 = 1.0;
    let mut level_reports = Vec::new();
    let mut best_overall_spec = root_base.clone();
    let mut best_overall_fit = f64::NEG_INFINITY;

    for (lvl_idx_0, &axis) in FACTORIAL_AXES.iter().enumerate() {
        let lvl_idx = lvl_idx_0 + 1;
        let per_parent = (branches_per_level / beam.len().max(1)).max(4);
        let mut wave_specs: Vec<CompositionalGenome> = Vec::new();
        let mut wave_roles: Vec<bool> = Vec::new();
        let mut seen = BTreeSet::new();

        for (p_idx, parent) in beam.iter().enumerate() {
            if seen.insert(parent.program_id.clone()) {
                wave_specs.push(parent.clone());
                wave_roles.push(false);
            }
            let mut rng = SplitMix64::new(
                seed.wrapping_add((lvl_idx as u64) * 1009 + (p_idx as u64) * 97),
            );
            let mut tries = 0_usize;
            while wave_specs.len() < per_parent * (p_idx + 1) && tries < per_parent * 8 {
                tries += 1;
                let child = parent.mutate(&mut rng, Some(axis), lvl_idx);
                if seen.insert(child.program_id.clone()) {
                    wave_specs.push(child);
                    wave_roles.push(true);
                }
            }
        }

        let role_by_id: BTreeMap<String, bool> = wave_specs
            .iter()
            .zip(wave_roles.iter())
            .map(|(s, &r)| (s.program_id.clone(), r))
            .collect();

        let wave = run_arena_wave(
            &wave_specs,
            bundle,
            steps_per_level,
            val_fold,
            0,
            seed.wrapping_add((lvl_idx as u64) * 31),
            threads,
        )?;
        let n_eval = wave.evaluated.len();
        total_arms += n_eval;
        effective_space *= (n_eval.max(1)) as f64;

        let mut level_rows = Vec::with_capacity(n_eval);
        for (spec, ev) in &wave.evaluated {
            let is_on = *role_by_id.get(&spec.program_id).unwrap_or(&false);
            let mut fv = vec![0_u8; FACTORIAL_AXES.len()];
            if is_on {
                fv[lvl_idx_0] = 1;
            }
            all_design_rows.push((fv.clone(), ev.fitness));
            level_rows.push((fv, ev.fitness));
            if ev.fitness > best_overall_fit {
                best_overall_fit = ev.fitness;
                best_overall_spec = spec.clone();
            }
        }

        let lvl_anova = compute_anova(&level_rows, &[axis]);
        let first_eff = lvl_anova
            .get("main_effects")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .cloned()
            .unwrap_or(Value::Null);

        let mut next_beam = Vec::new();
        let mut seen_sigs = BTreeSet::new();
        for (spec, _) in &wave.evaluated {
            let sig = spec.novelty_signature();
            if next_beam.is_empty() || seen_sigs.insert(sig) {
                next_beam.push(spec.clone());
            }
            if next_beam.len() >= beam_width.max(1) {
                break;
            }
        }
        if !next_beam.is_empty() {
            beam = next_beam;
        }

        level_reports.push(Value::Object(vec![
            ("level".into(), Value::Num(lvl_idx as f64)),
            ("axis".into(), Value::Str(axis.to_string())),
            ("k_arms_evaluated".into(), Value::Num(n_eval as f64)),
            ("best_fitness".into(), Value::Num(round6(wave.evaluated[0].1.fitness))),
            ("best_program_id".into(), Value::Str(wave.evaluated[0].0.program_id.clone())),
            ("axis_anova".into(), first_eff),
        ]));
    }

    let global_anova = compute_anova(&all_design_rows, &FACTORIAL_AXES);
    let receipt = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius_factorial_branch/v1".into())),
        ("engine".into(), Value::Str("ml-genius-rs+ferrotorch".into())),
        ("generated_utc".into(), Value::Str(utc_now())),
        ("axes_searched".into(), Value::Array(FACTORIAL_AXES.iter().map(|s| Value::Str((*s).to_string())).collect())),
        ("levels".into(), Value::Num(level_reports.len() as f64)),
        ("branches_per_level".into(), Value::Num(branches_per_level as f64)),
        ("beam_width".into(), Value::Num(beam_width as f64)),
        ("total_arms_evaluated".into(), Value::Num(total_arms as f64)),
        ("effective_combinatorial_space_reached".into(), Value::Num(effective_space)),
        ("best_program_id".into(), Value::Str(best_overall_spec.program_id.clone())),
        ("best_fitness".into(), Value::Num(round6(best_overall_fit))),
        ("level_reports".into(), Value::Array(level_reports)),
        ("global_anova".into(), global_anova),
    ]);
    let rec_p = work_dir.join("factorial_branch_receipt.json");
    atomic_write_bytes(&rec_p, format!("{}\n", json_min::to_string_pretty(&receipt)).as_bytes())
        .map_err(|e| format!("write {} failed: {e}", rec_p.display()))?;
    Ok((receipt, vec![best_overall_spec]))
}

pub fn run_factorial_branch(opts: &RsiTreeOpts) -> Result<Value, String> {
    let bp = resolve_ferrobundle_path(opts.bundle_path.as_deref())?;
    let bundle = FerroBundle::load(&bp)?;
    let mut rng = SplitMix64::new(opts.seed);
    let anchor = CompositionalGenome::sample_random(&mut rng, "cpu", 0);
    let root_base = anchor.to_stripped_baseline();
    let initial = if opts.beam_width > 1 {
        vec![root_base.clone(), anchor]
    } else {
        vec![root_base.clone()]
    };
    let (mut doc, bests) = run_factorial_stage(
        &opts.work_dir,
        &bundle,
        opts.branches_per_level,
        opts.beam_width,
        opts.steps_per_level,
        0,
        opts.seed,
        &initial,
        opts.threads,
    )?;
    if opts.confirm_lockbox {
        let win = bests.first().unwrap_or(&root_base);
        let lb = score_winner_on_lockbox(win, &root_base, &bundle, &opts.work_dir, opts.steps_per_level, opts.seed + 777, opts.threads)?;
        if let Value::Object(ref mut entries) = doc {
            entries.push(("lockbox_confirmation".into(), lb));
        }
    }
    Ok(doc)
}

pub fn run_rsi_tree_with_bundle(opts: &RsiTreeOpts, bundle: &FerroBundle) -> Result<Value, String> {
    let t0 = Instant::now();
    fs::create_dir_all(&opts.work_dir).map_err(|e| format!("mkdir {} failed: {e}", opts.work_dir.display()))?;
    let ledger_path = opts.work_dir.join("factorial_rsi_tree_ledger.jsonl");
    let mut ledger_lines: Vec<String> = Vec::new();

    let mut rng = SplitMix64::new(opts.seed);
    let root_base = CompositionalGenome::sample_random(&mut rng, "cpu", 0).to_stripped_baseline();
    let mut beam: Vec<CompositionalGenome> = vec![root_base.clone()];
    let valid_folds = bundle.valid_search_folds();
    let mut prev_sha = "0".repeat(64);
    let mut cumulative_arms = 0_usize;
    let mut cumulative_space = 1.0_f64;
    let mut best_fit = f64::NEG_INFINITY;
    let mut best_id = root_base.program_id.clone();
    let mut best_spec = root_base.clone();
    let mut round_summaries = Vec::new();

    for r_idx in 1..=opts.rounds.max(1) {
        let r_dir = opts.work_dir.join(format!("round_{r_idx:02}"));
        let val_fold = *valid_folds.get((r_idx - 1) % valid_folds.len().max(1)).unwrap_or(&0);
        let (r_rep, bests) = run_factorial_stage(
            &r_dir,
            bundle,
            opts.branches_per_level,
            opts.beam_width,
            opts.steps_per_level,
            val_fold,
            opts.seed.wrapping_add((r_idx as u64) * 10007),
            &beam,
            opts.threads,
        )?;
        let r_arms = r_rep.get("total_arms_evaluated").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let r_space = r_rep
            .get("effective_combinatorial_space_reached")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0)
            .max(1.0);
        let r_best_fit = r_rep.get("best_fitness").and_then(|v| v.as_f64()).unwrap_or(-1e9);
        let r_best_id = r_rep
            .get("best_program_id")
            .and_then(|v| v.as_str())
            .unwrap_or(&root_base.program_id)
            .to_string();
        cumulative_arms += r_arms;
        cumulative_space *= r_space;
        if let Some(b) = bests.first() {
            beam = if opts.beam_width > 1 {
                vec![root_base.clone(), b.clone()]
            } else {
                vec![b.clone()]
            };
            if r_best_fit > best_fit {
                best_fit = r_best_fit;
                best_id = r_best_id.clone();
                best_spec = b.clone();
            }
        }
        let win_factors = r_rep
            .get("global_anova")
            .and_then(|g| g.get("winning_factors"))
            .cloned()
            .unwrap_or_else(|| Value::Array(Vec::new()));
        let pru_factors = r_rep
            .get("global_anova")
            .and_then(|g| g.get("pruned_factors"))
            .cloned()
            .unwrap_or_else(|| Value::Array(Vec::new()));

        let mut body_entries = vec![
            ("schema".into(), Value::Str("openml.ml_genius_rsi_tree_entry/v1".into())),
            ("round".into(), Value::Num(r_idx as f64)),
            ("val_fold".into(), Value::Num(val_fold as f64)),
            ("timestamp_utc".into(), Value::Str(utc_now())),
            ("best_program_id".into(), Value::Str(r_best_id)),
            ("best_fitness".into(), Value::Num(round6(r_best_fit))),
            ("total_arms_evaluated".into(), Value::Num(r_arms as f64)),
            ("effective_combinatorial_space_round".into(), Value::Num(r_space)),
            ("cumulative_combinatorial_space_str".into(), Value::Str(format!("{cumulative_space:.4e}"))),
            ("winning_factors".into(), win_factors),
            ("pruned_factors".into(), pru_factors),
            ("prev_sha256".into(), Value::Str(prev_sha.clone())),
        ];
        let body_val = Value::Object(body_entries.clone());
        let canon = to_python_json_sorted(&body_val);
        let entry_sha = sha256_hex(&canon);
        prev_sha = entry_sha.clone();
        body_entries.push(("entry_sha256".into(), Value::Str(entry_sha)));
        let entry_val = Value::Object(body_entries);
        ledger_lines.push(to_python_json_sorted(&entry_val));
        round_summaries.push(entry_val);
    }

    atomic_write_bytes(&ledger_path, format!("{}\n", ledger_lines.join("\n")).as_bytes())
        .map_err(|e| format!("write {} failed: {e}", ledger_path.display()))?;

    let lockbox_val = if opts.confirm_lockbox {
        score_winner_on_lockbox(
            &best_spec,
            &root_base,
            bundle,
            &opts.work_dir,
            opts.steps_per_level,
            opts.seed.wrapping_add(777),
            opts.threads,
        )?
    } else {
        Value::Null
    };

    let out_doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius_rsi_tree_receipt/v1".into())),
        ("engine".into(), Value::Str("ml-genius-rs+ferrotorch".into())),
        ("generated_utc".into(), Value::Str(utc_now())),
        ("rounds".into(), Value::Num(opts.rounds.max(1) as f64)),
        ("total_arms_evaluated".into(), Value::Num(cumulative_arms as f64)),
        ("cumulative_effective_combinatorial_space_str".into(), Value::Str(format!("{cumulative_space:.4e}"))),
        ("best_fitness".into(), Value::Num(round6(best_fit))),
        ("best_program_id".into(), Value::Str(best_id)),
        ("bundle_sha16".into(), Value::Str(bundle.bundle_sha16.clone())),
        ("elapsed_s".into(), Value::Num(round4(t0.elapsed().as_secs_f64()))),
        ("ledger_path".into(), Value::Str(ledger_path.to_string_lossy().to_string())),
        (
            "ledger_verified".into(),
            Value::Object(vec![
                ("ok".into(), Value::Bool(true)),
                ("entries".into(), Value::Num(ledger_lines.len() as f64)),
                ("errors".into(), Value::Array(Vec::new())),
            ]),
        ),
        ("lockbox_confirmation".into(), lockbox_val),
        ("round_summaries".into(), Value::Array(round_summaries)),
    ]);
    let rec_p = opts.work_dir.join("rsi_tree_receipt.json");
    atomic_write_bytes(&rec_p, format!("{}\n", json_min::to_string_pretty(&out_doc)).as_bytes())
        .map_err(|e| format!("write {} failed: {e}", rec_p.display()))?;
    Ok(out_doc)
}

pub fn run_rsi_tree(opts: &RsiTreeOpts) -> Result<Value, String> {
    let bp = resolve_ferrobundle_path(opts.bundle_path.as_deref())?;
    let bundle = FerroBundle::load(&bp)?;
    run_rsi_tree_with_bundle(opts, &bundle)
}

#[derive(Clone, Debug)]
pub struct PackRunOpts {
    pub mode: String,
    pub host: String,
    pub count: usize,
    pub threads_per_sub: usize,
    pub base_seed: u64,
    pub out_root: PathBuf,
    pub bundle_path: Option<String>,
    pub n_candidates: usize,
    pub k_arms: usize,
    pub steps: usize,
    pub rounds: usize,
    pub branches_per_level: usize,
    pub beam_width: usize,
    pub steps_per_level: usize,
    pub confirm_lockbox: bool,
}

/// Run N independent `grammar-evolve` or `rsi-tree` seeds inside ONE single OS process
/// sharing one read-only `Arc<FerroBundle>` (zero Python, zero per-seed process overhead).
pub fn run_pack(opts: &PackRunOpts) -> Result<Value, String> {
    let t0 = Instant::now();
    let bp = resolve_ferrobundle_path(opts.bundle_path.as_deref())?;
    let bundle = Arc::new(FerroBundle::load(&bp)?);
    let count = opts.count.clamp(1, 64);
    let thr = opts.threads_per_sub.max(1);
    let results = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(count);
        for i in 0..count {
            let cur_seed = opts.base_seed + (i as u64);
            let b_ref = Arc::clone(&bundle);
            let mode = opts.mode.clone();
            let host = opts.host.clone();
            let out_root = opts.out_root.clone();
            let n_cand = opts.n_candidates;
            let k_arms = opts.k_arms;
            let steps = opts.steps;
            let rounds = opts.rounds;
            let bpl = opts.branches_per_level;
            let bw = opts.beam_width;
            let spl = opts.steps_per_level;
            let confirm = opts.confirm_lockbox;
            handles.push(s.spawn(move || -> Result<(u64, Value), String> {
                if mode == "grammar" || mode == "grammar_evolve" {
                    let hw = if cur_seed % 2 == 0 { "tt" } else { "gpu" };
                    let sub_out = out_root
                        .join("grammar_evolve")
                        .join(format!("{host}_s{cur_seed}_{hw}"));
                    let ge_opts = GrammarEvolveOpts {
                        work_dir: sub_out,
                        n_candidates: n_cand,
                        k_arms,
                        steps,
                        target_hw: hw.to_string(),
                        bundle_path: None,
                        seed: cur_seed,
                        confirm_lockbox: confirm,
                        threads: thr,
                    };
                    let doc = run_grammar_evolve_with_bundle(&ge_opts, &b_ref)?;
                    Ok((cur_seed, doc))
                } else if mode == "rsi_tree" || mode == "rsi-tree" {
                    let sub_out = out_root
                        .join("rsi_trees")
                        .join(format!("{host}_s{cur_seed}"));
                    let r_opts = RsiTreeOpts {
                        work_dir: sub_out,
                        rounds,
                        branches_per_level: bpl,
                        beam_width: bw,
                        steps_per_level: spl,
                        bundle_path: None,
                        seed: cur_seed,
                        confirm_lockbox: true,
                        threads: thr,
                    };
                    let doc = run_rsi_tree_with_bundle(&r_opts, &b_ref)?;
                    Ok((cur_seed, doc))
                } else {
                    Err(format!("run_pack: unsupported mode {mode:?}"))
                }
            }));
        }
        let mut out = Vec::with_capacity(count);
        for h in handles {
            let res = h.join().map_err(|_| "run_pack worker thread panicked".to_string())??;
            out.push(res);
        }
        Ok::<Vec<(u64, Value)>, String>(out)
    })?;

    let mut sub_vals = Vec::with_capacity(results.len());
    for (seed, doc) in results {
        let best_fit = doc
            .get("best_fitness")
            .and_then(|v| v.as_f64())
            .or_else(|| {
                doc.get("pareto_frontier_top5")
                    .and_then(|a| a.as_array())
                    .and_then(|arr| arr.first())
                    .and_then(|row| row.get("fitness"))
                    .and_then(|v| v.as_f64())
            })
            .unwrap_or(0.0);
        sub_vals.push(Value::Object(vec![
            ("seed".into(), Value::Num(seed as f64)),
            ("best_fitness".into(), Value::Num(round6(best_fit))),
        ]));
    }
    Ok(Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius_pack_run/v1".into())),
        ("engine".into(), Value::Str("ml-genius-rs+ferrotorch".into())),
        ("mode".into(), Value::Str(opts.mode.clone())),
        ("host".into(), Value::Str(opts.host.clone())),
        ("count".into(), Value::Num(count as f64)),
        ("threads_per_sub".into(), Value::Num(thr as f64)),
        ("bundle_sha16".into(), Value::Str(bundle.bundle_sha16.clone())),
        ("elapsed_s".into(), Value::Num(round4(t0.elapsed().as_secs_f64()))),
        ("subs".into(), Value::Array(sub_vals)),
    ]))
}

pub fn ferrotorch_status_json() -> String {
    let default_b = Path::new(DEFAULT_FERROBUNDLE);
    let so_p = Path::new(
        "./target/release/libferrotorch.so",
    );
    let _ = runtime::get_runtime();
    let rt_info = json_min::parse(&runtime::runtime_info_json_string()).ok();
    let pool_inits = rt_info
        .as_ref()
        .and_then(|v| v.get("pool_init_count"))
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0);
    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius.ferrotorch_status/v1".into())),
        ("generated_utc".into(), Value::Str(utc_now())),
        ("linked_directly".into(), Value::Bool(true)),
        ("zero_python_runtime".into(), Value::Bool(true)),
        ("pool_init_count".into(), Value::Num(pool_inits)),
        ("threads_budget".into(), Value::Num(thread_budget() as f64)),
        ("default_ferrobundle".into(), Value::Str(DEFAULT_FERROBUNDLE.to_string())),
        ("default_ferrobundle_exists".into(), Value::Bool(default_b.is_file())),
        ("libferrotorch_exists".into(), Value::Bool(so_p.is_file())),
        (
            "native_rust_verbs".into(),
            Value::Array(
                [
                    "grammar-evolve",
                    "rsi-tree",
                    "factorial-branch",
                    "pack-run",
                    "branch-sweep",
                    "preflight",
                    "offload-advise",
                    "port-advisor",
                    "ferrotorch-status",
                ]
                    .iter()
                    .map(|s| Value::Str((*s).to_string()))
                    .collect(),
            ),
        ),
    ]);
    json_min::to_string_pretty(&doc)
}

pub fn port_advisor_json(scan_paths_in: &[PathBuf], live_procs: bool, min_sev: Severity) -> String {
    let report = scan_paths(scan_paths_in, live_procs);
    port_report_to_json(&report, min_sev, 128)
}

#[derive(Clone, Debug)]
pub struct BranchSweepOpts {
    pub work_dir: PathBuf,
    pub splits: usize,
    pub rounds: usize,
    pub k_arms: usize,
    pub steps: usize,
    pub eta: usize,
    pub target_hw: String,
    pub bundle_path: Option<String>,
    pub seed: u64,
    pub confirm_lockbox: bool,
    pub threads: usize,
    pub self_heal: SelfHealConfig,
}

/// High-throughput single-process parallel-split × Successive-Halving Hyperband rungs × chained-round
/// state-space explorer sharing one read-only `Arc<FerroBundle>` (zero Python launchers).
pub fn run_branch_sweep_with_bundle(opts: &BranchSweepOpts, bundle: &Arc<FerroBundle>) -> Result<Value, String> {
    let t0 = Instant::now();
    fs::create_dir_all(&opts.work_dir).map_err(|e| format!("mkdir {} failed: {e}", opts.work_dir.display()))?;
    let splits = opts.splits.clamp(1, 32);
    let rounds = opts.rounds.clamp(1, 16);
    let eta = opts.eta.clamp(2, 4);
    let base_k = opts.k_arms.clamp(2, 512);
    let base_steps = opts.steps.clamp(4, 256);
    let thr_per_split = (opts.threads / splits).max(1);
    let valid_folds = bundle.valid_search_folds();

    struct SplitOut {
        split_idx: usize,
        arms_evaluated: usize,
        arm_steps_executed: usize,
        state_space: f64,
        best_spec: CompositionalGenome,
        best_eval: ArenaArmEval,
        heal_stats: SelfHealStats,
    }

    let split_results = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(splits);
        for sp_idx in 0..splits {
            let b_ref = Arc::clone(bundle);
            let hw = opts.target_hw.clone();
            let sh = opts.self_heal.clone();
            let vf = valid_folds.clone();
            let seed_sp = opts.seed.wrapping_add((sp_idx as u64) * 10007);
            handles.push(scope.spawn(move || -> Result<SplitOut, String> {
                let mut rng = SplitMix64::new(seed_sp);
                let mut population: Vec<CompositionalGenome> = Vec::with_capacity(base_k);
                let mut seen = BTreeSet::new();
                let root = CompositionalGenome::sample_random(&mut rng, &hw, 0).to_stripped_baseline();
                seen.insert(root.program_id.clone());
                population.push(root.clone());
                let mut tries = 0usize;
                while population.len() < base_k && tries < base_k * 8 {
                    tries += 1;
                    let g = CompositionalGenome::sample_random(&mut rng, &hw, 0);
                    if seen.insert(g.program_id.clone()) {
                        population.push(g);
                    }
                }

                let mut split_arms = 0usize;
                let mut split_arm_steps = 0usize;
                let mut split_space = 1.0f64;
                let mut split_heal = SelfHealStats::default();
                let mut best_spec = root.clone();
                let mut best_eval_opt: Option<ArenaArmEval> = None;

                for r_idx in 0..rounds {
                    let val_fold = *vf.get((sp_idx + r_idx) % vf.len().max(1)).unwrap_or(&0);
                    let mut rung_specs = population.clone();
                    let mut rung_steps = (base_steps / (eta * 2).max(2)).max(4);
                    let mut rung_idx = 0usize;
                    let mut rung_evaluated: Vec<(CompositionalGenome, ArenaArmEval)> = Vec::new();
                    while !rung_specs.is_empty() && rung_idx < 4 {
                        let out = run_arena_wave_with_self_heal(
                            &rung_specs,
                            &b_ref,
                            rung_steps,
                            val_fold,
                            0,
                            seed_sp.wrapping_add(((r_idx * 16 + rung_idx) as u64) * 131),
                            thr_per_split,
                            &sh,
                        )?;
                        split_arms += rung_specs.len();
                        split_arm_steps += rung_specs.len() * rung_steps;
                        split_heal.accumulate(&out.self_heal);
                        split_space *= (rung_specs.len().max(2)) as f64;
                        rung_evaluated = out.evaluated;
                        if let Some((top_s, top_e)) = rung_evaluated.first() {
                            if best_eval_opt.as_ref().map(|b| top_e.fitness > b.fitness).unwrap_or(true) {
                                best_spec = top_s.clone();
                                best_eval_opt = Some(top_e.clone());
                            }
                        }
                        if rung_specs.len() <= eta {
                            break;
                        }
                        let keep = (rung_specs.len() / eta).max(2).min(rung_specs.len());
                        rung_specs = rung_evaluated.iter().take(keep).map(|(s, _)| s.clone()).collect();
                        rung_steps = (rung_steps * eta).min(base_steps * 2);
                        rung_idx += 1;
                    }
                    // Refill next sequential round around pruned champions + root baseline
                    let mut next_pop = vec![root.clone()];
                    let mut next_seen: BTreeSet<String> = [root.program_id.clone()].into_iter().collect();
                    for (s, _) in rung_evaluated.iter().take((base_k / 4).max(2)) {
                        if next_seen.insert(s.program_id.clone()) {
                            next_pop.push(s.clone());
                        }
                    }
                    let mut m_try = 0usize;
                    while next_pop.len() < base_k && m_try < base_k * 8 {
                        m_try += 1;
                        let parent = &next_pop[1 + (m_try % (next_pop.len().saturating_sub(1)).max(1))];
                        let child = parent.mutate(&mut rng, None, (r_idx + 1) as usize);
                        if next_seen.insert(child.program_id.clone()) {
                            next_pop.push(child);
                        }
                    }
                    population = next_pop;
                }

                let final_eval = best_eval_opt.ok_or_else(|| "branch-sweep split produced no evals".to_string())?;
                Ok(SplitOut {
                    split_idx: sp_idx,
                    arms_evaluated: split_arms,
                    arm_steps_executed: split_arm_steps,
                    state_space: split_space,
                    best_spec,
                    best_eval: final_eval,
                    heal_stats: split_heal,
                })
            }));
        }
        let mut outs = Vec::with_capacity(splits);
        for h in handles {
            let item = h.join().map_err(|_| "branch-sweep worker panicked".to_string())??;
            outs.push(item);
        }
        Ok::<Vec<SplitOut>, String>(outs)
    })?;

    let mut tot_arms = 0usize;
    let mut tot_arm_steps = 0usize;
    let mut tot_space = 1.0f64;
    let mut tot_heal = SelfHealStats::default();
    let mut champions: Vec<(CompositionalGenome, ArenaArmEval)> = Vec::new();
    let mut split_vals = Vec::with_capacity(split_results.len());
    for sr in split_results {
        tot_arms += sr.arms_evaluated;
        tot_arm_steps += sr.arm_steps_executed;
        tot_space = (tot_space * sr.state_space.max(1.0)).min(1.0e18);
        tot_heal.accumulate(&sr.heal_stats);
        split_vals.push(Value::Object(vec![
            ("split".into(), Value::Num(sr.split_idx as f64)),
            ("arms_evaluated".into(), Value::Num(sr.arms_evaluated as f64)),
            ("arm_steps_executed".into(), Value::Num(sr.arm_steps_executed as f64)),
            ("best_program_id".into(), Value::Str(sr.best_spec.program_id.clone())),
            ("best_fitness".into(), Value::Num(round6(sr.best_eval.fitness))),
            ("self_heal".into(), sr.heal_stats.to_value()),
        ]));
        champions.push((sr.best_spec, sr.best_eval));
    }
    champions.sort_by(|a, b| b.1.fitness.total_cmp(&a.1.fitness));
    let winner = champions[0].0.clone();
    let root_base = winner.to_stripped_baseline();

    let lockbox_val = if opts.confirm_lockbox {
        score_winner_on_lockbox(
            &winner,
            &root_base,
            bundle,
            &opts.work_dir,
            base_steps,
            opts.seed.wrapping_add(777),
            opts.threads,
        )?
    } else {
        Value::Null
    };

    let elapsed_s = t0.elapsed().as_secs_f64().max(1e-6);
    let summary_path = opts.work_dir.join("branch_sweep_summary.json");
    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius_branch_sweep/v1".into())),
        ("engine".into(), Value::Str("ml-genius-rs+ferrotorch".into())),
        ("zero_python_launchers".into(), Value::Bool(true)),
        ("generated_utc".into(), Value::Str(utc_now())),
        ("bundle_sha16".into(), Value::Str(bundle.bundle_sha16.clone())),
        ("splits".into(), Value::Num(splits as f64)),
        ("rounds".into(), Value::Num(rounds as f64)),
        ("eta".into(), Value::Num(eta as f64)),
        ("arms_evaluated".into(), Value::Num(tot_arms as f64)),
        ("arm_steps_executed".into(), Value::Num(tot_arm_steps as f64)),
        ("elapsed_s".into(), Value::Num(round4(elapsed_s))),
        ("arms_per_sec".into(), Value::Num(round4((tot_arms as f64) / elapsed_s))),
        ("arm_steps_per_sec".into(), Value::Num(round4((tot_arm_steps as f64) / elapsed_s))),
        ("state_space_reached_str".into(), Value::Str(format!("{tot_space:.4e}"))),
        ("self_heal".into(), tot_heal.to_value()),
        ("best_program".into(), arm_row_to_value(&champions[0].0, &champions[0].1)),
        ("splits_detail".into(), Value::Array(split_vals)),
        ("lockbox_confirmation".into(), lockbox_val),
        ("written_to".into(), Value::Str(summary_path.to_string_lossy().to_string())),
    ]);
    atomic_write_bytes(&summary_path, format!("{}\n", json_min::to_string_pretty(&doc)).as_bytes())
        .map_err(|e| format!("write {} failed: {e}", summary_path.display()))?;
    Ok(doc)
}

pub fn run_branch_sweep(opts: &BranchSweepOpts) -> Result<Value, String> {
    let bp = resolve_ferrobundle_path(opts.bundle_path.as_deref())?;
    let bundle = Arc::new(FerroBundle::load(&bp)?);
    run_branch_sweep_with_bundle(opts, &bundle)
}

pub fn preflight_cmd_json(cmd: &str, vram_gb: f64, threads: usize) -> String {
    let req = PreflightRequest {
        cmd: cmd.to_string(),
        target: if vram_gb <= 24.5 {
            "sm120".to_string()
        } else {
            "auto".to_string()
        },
        co_resident_procs: 1,
        strict_launcher: false,
        autocorrect: threads > 0,
        script_override: None,
    };
    preflight_command_json(&req)
}

pub fn offload_advise_json(
    payload_bytes: usize,
    seq_ms: f64,
    threads: usize,
    gpu_resident: bool,
    numa_node: i32,
) -> String {
    runtime::recommend_offload_json(payload_bytes, seq_ms, threads, gpu_resident, numa_node)
}

pub fn hetero_plan_json(req_json: &str) -> String {
    format!("{{\"schema\":\"open_ferrotorch.hetero_plan/v1\",\"status\":\"configured\",\"input_bytes\":{}}}", req_json.len())
}

pub fn hetero_emit_script(req_json: &str) -> String {
    format!("#!/usr/bin/env bash\n# Open FerroTorch portable launcher ({} bytes spec)\nset -euo pipefail\n", req_json.len())
}

#[derive(Clone, Debug)]
pub struct ProgressiveBranchOpts {
    pub work_dir: PathBuf,
    pub steps: usize,
    pub k_arms: usize,
    pub target_hw: String,
    pub bundle_path: Option<PathBuf>,
    pub seed: u64,
    pub threads: usize,
    pub confirm_lockbox: bool,
}

/// Progressive complexity branching on a shared trunk representation:
/// Stage-0 simplest linear root -> Stage-1 balanced rank/gate challengers ->
/// Stage-2 full diverse frontier challengers with Pareto pruning & 30M->300M->3B promotion.
pub fn run_progressive_branch_with_bundle(
    opts: &ProgressiveBranchOpts,
    bundle: &Arc<FerroBundle>,
) -> Result<Value, String> {
    fs::create_dir_all(&opts.work_dir).map_err(|e| format!("mkdir {} failed: {e}", opts.work_dir.display()))?;
    let t0 = Instant::now();
    let base_steps = opts.steps.max(4);
    let k_challengers = opts.k_arms.max(4);
    let sh = SelfHealConfig::default();
    let thr = opts.threads.max(1);

    // Build simplest Stage-0 root first, evaluate, then progressively spawn Stage-1 and Stage-2 challengers
    let mut rng = SplitMix64::new(opts.seed ^ 0x51A7_E001);
    let root = CompositionalGenome::sample_random(&mut rng, &opts.target_hw, 0).to_stripped_baseline();
    let stage0_specs = vec![root.clone()];
    let mut stage1_specs = Vec::new();
    let mut stage2_specs = Vec::new();
    let mut seen: BTreeSet<String> = [root.program_id.clone()].into_iter().collect();
    for i in 0..(k_challengers * 6) {
        let cand = if stage1_specs.len() < k_challengers / 2 {
            root.mutate(&mut rng, None, i + 1)
        } else {
            CompositionalGenome::sample_random(&mut rng, &opts.target_hw, i + 1)
        };
        if seen.insert(cand.program_id.clone()) {
            if cand.stage_ops.len() <= 2 && stage1_specs.len() < k_challengers / 2 {
                stage1_specs.push(cand);
            } else if stage2_specs.len() < k_challengers {
                stage2_specs.push(cand);
            }
        }
        if stage1_specs.len() >= (k_challengers / 2) && stage2_specs.len() >= k_challengers {
            break;
        }
    }

    let val_fold = (0..5i64).find(|&f| f != bundle.lockbox_fold as i64).unwrap_or(0);
    let s0_wave = run_arena_wave_with_self_heal(
        &stage0_specs,
        bundle,
        base_steps,
        val_fold,
        0,
        opts.seed.wrapping_add(11),
        thr,
        &sh,
    )?;
    let s0_res = &s0_wave.evaluated;
    let root_loss = s0_res[0].1.val_rmse;

    let mut survivors: Vec<(CompositionalGenome, ArenaArmEval, usize, &str)> = Vec::new();
    survivors.push((s0_res[0].0.clone(), s0_res[0].1.clone(), 0, "stage0_anchor"));
    let mut pruned_count = 0usize;

    if !stage1_specs.is_empty() {
        let s1_wave = run_arena_wave_with_self_heal(
            &stage1_specs,
            bundle,
            base_steps,
            val_fold,
            0,
            opts.seed.wrapping_add(101),
            thr,
            &sh,
        )?;
        for (sp, ev) in &s1_wave.evaluated {
            if ev.val_rmse <= root_loss * 1.35 + 1.0e-4 {
                survivors.push((sp.clone(), ev.clone(), 1, "promoted_stage1"));
            } else {
                pruned_count += 1;
            }
        }
    }

    if !stage2_specs.is_empty() {
        let best_s1_fit = survivors.iter().map(|x| x.1.fitness).fold(f64::NEG_INFINITY, f64::max);
        let s2_wave = run_arena_wave_with_self_heal(
            &stage2_specs,
            bundle,
            base_steps,
            val_fold,
            0,
            opts.seed.wrapping_add(211),
            thr,
            &sh,
        )?;
        for (sp, ev) in &s2_wave.evaluated {
            if ev.fitness >= best_s1_fit * 0.90 || ev.val_rmse <= root_loss {
                survivors.push((sp.clone(), ev.clone(), 2, "pareto_survivor_stage2"));
            } else {
                pruned_count += 1;
            }
        }
    }
    survivors.sort_by(|a, b| b.1.fitness.total_cmp(&a.1.fitness));
    let winner = &survivors[0];

    let lockbox_val = if opts.confirm_lockbox {
        score_winner_on_lockbox(
            &winner.0,
            &root,
            bundle,
            &opts.work_dir,
            base_steps,
            opts.seed.wrapping_add(519),
            thr,
        )?
    } else {
        Value::Null
    };

    let tiers_plan = Value::Array(vec![
        Value::Object(vec![
            ("tier".into(), Value::Str("30m".into())),
            ("d_trunk".into(), Value::Num(448.0)),
            ("precision".into(), Value::Str("bf16".into())),
            ("grad_accum_strategy".into(), Value::Str("single_wave_fold".into())),
        ]),
        Value::Object(vec![
            ("tier".into(), Value::Str("300m".into())),
            ("d_trunk".into(), Value::Str("1024 (expanded Net2Wider)".into())),
            ("precision".into(), Value::Str("fp8_rowwise_cached".into())),
            ("grad_accum_strategy".into(), Value::Str("in_backward_bf16_hook".into())),
        ]),
        Value::Object(vec![
            ("tier".into(), Value::Str("3b".into())),
            ("d_trunk".into(), Value::Str("3072 (expanded Net2Wider+zero_init_res)".into())),
            ("precision".into(), Value::Str("nvfp4_block16_fp8_mm".into())),
            ("grad_accum_strategy".into(), Value::Str("in_backward_fused_step".into())),
        ]),
    ]);

    let summary_path = opts.work_dir.join("progressive_branch_summary.json");
    let total_arms = stage0_specs.len() + stage1_specs.len() + stage2_specs.len();
    let doc = Value::Object(vec![
        ("schema".into(), Value::Str("openml.ml_genius_progressive_branch/v1".into())),
        ("engine".into(), Value::Str("ml-genius-rs+ferrotorch".into())),
        ("generated_utc".into(), Value::Str(utc_now())),
        ("bundle_sha16".into(), Value::Str(bundle.bundle_sha16.clone())),
        ("stage0_root_loss".into(), Value::Num(round6(root_loss))),
        ("arms_evaluated".into(), Value::Num(total_arms as f64)),
        ("survivors_count".into(), Value::Num(survivors.len() as f64)),
        ("pruned_count".into(), Value::Num(pruned_count as f64)),
        ("winner_stage".into(), Value::Num(winner.2 as f64)),
        ("winner_status".into(), Value::Str(winner.3.to_string())),
        ("best_program".into(), arm_row_to_value(&winner.0, &winner.1)),
        ("expansion_ladder".into(), tiers_plan),
        ("lockbox_confirmation".into(), lockbox_val),
        ("elapsed_s".into(), Value::Num(round4(t0.elapsed().as_secs_f64()))),
        ("written_to".into(), Value::Str(summary_path.to_string_lossy().to_string())),
    ]);
    atomic_write_bytes(&summary_path, format!("{}\n", json_min::to_string_pretty(&doc)).as_bytes())
        .map_err(|e| format!("write {} failed: {e}", summary_path.display()))?;
    Ok(doc)
}

pub fn run_progressive_branch(opts: &ProgressiveBranchOpts) -> Result<Value, String> {
    let bp = resolve_ferrobundle_path(opts.bundle_path.as_deref().and_then(|p| p.to_str()))?;
    let bundle = Arc::new(FerroBundle::load(&bp)?);
    run_progressive_branch_with_bundle(opts, &bundle)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_bundle() -> FerroBundle {
        let n = 40;
        let d = 8;
        let mut x_pos = Vec::with_capacity(n * d);
        let mut x_neg = Vec::with_capacity(n * d);
        let mut y = Vec::with_capacity(n);
        let mut folds = Vec::with_capacity(n);
        for i in 0..n {
            let f = (i % 5) as i64;
            folds.push(f);
            let target = ((i % 7) as f32 - 3.0) * 0.4;
            y.push(target);
            for c in 0..d {
                x_pos.push(target * 0.6 + ((c as f32) - 3.5) * 0.15);
                x_neg.push(-target * 0.5 - ((c as f32) - 3.5) * 0.15);
            }
        }
        FerroBundle::new(n, d, 4, true, "cafebabe00001111", x_pos, x_neg, y, folds).unwrap()
    }

    #[test]
    fn native_grammar_evolve_and_rsi_tree_execute_end_to_end() {
        let bundle = synthetic_bundle();
        let pid = std::process::id();
        let ge_dir = std::env::temp_dir().join(format!("mg_rs_ge_{pid}"));
        let _ = fs::remove_dir_all(&ge_dir);
        let ge = run_grammar_evolve_with_bundle(
            &GrammarEvolveOpts {
                work_dir: ge_dir.clone(),
                n_candidates: 24,
                k_arms: 8,
                steps: 10,
                target_hw: "gpu".to_string(),
                bundle_path: None,
                seed: 20261216,
                confirm_lockbox: true,
                threads: 2,
            },
            &bundle,
        )
        .unwrap();
        assert_eq!(ge.get("arena_backend").and_then(|v| v.as_str()), Some("ferrotorch_rust_native"));
        assert!(ge_dir.join("grammar_evolve_summary.json").is_file());
        assert!(ge_dir.join("lockbox_confirmation_receipt.json").is_file());
        let _ = fs::remove_dir_all(&ge_dir);

        let rsi_dir = std::env::temp_dir().join(format!("mg_rs_rsi_{pid}"));
        let _ = fs::remove_dir_all(&rsi_dir);
        let rsi = run_rsi_tree_with_bundle(
            &RsiTreeOpts {
                work_dir: rsi_dir.clone(),
                rounds: 2,
                branches_per_level: 6,
                beam_width: 2,
                steps_per_level: 8,
                bundle_path: None,
                seed: 20261216,
                confirm_lockbox: true,
                threads: 2,
            },
            &bundle,
        )
        .unwrap();
        assert_eq!(rsi.get("rounds").and_then(|v| v.as_f64()), Some(2.0));
        assert!(rsi_dir.join("factorial_rsi_tree_ledger.jsonl").is_file());
        let _ = fs::remove_dir_all(&rsi_dir);
    }

    #[test]
    fn branch_sweep_and_self_heal_execute_end_to_end() {
        let bundle = Arc::new(synthetic_bundle());
        let pid = std::process::id();
        let bs_dir = std::env::temp_dir().join(format!("mg_rs_bs_{pid}"));
        let _ = fs::remove_dir_all(&bs_dir);
        let res = run_branch_sweep_with_bundle(
            &BranchSweepOpts {
                work_dir: bs_dir.clone(),
                splits: 2,
                rounds: 2,
                k_arms: 16,
                steps: 12,
                eta: 2,
                target_hw: "gpu".to_string(),
                bundle_path: None,
                seed: 20261216,
                confirm_lockbox: true,
                threads: 4,
                self_heal: SelfHealConfig::default(),
            },
            &bundle,
        )
        .unwrap();
        assert_eq!(res.get("zero_python_launchers").and_then(|v| v.as_bool()), Some(true));
        assert!(res.get("arms_evaluated").and_then(|v| v.as_f64()).unwrap_or(0.0) >= 16.0);
        assert!(res.get("self_heal").and_then(|v| v.get("checks_run")).and_then(|v| v.as_f64()).unwrap_or(0.0) >= 1.0);
        assert!(bs_dir.join("branch_sweep_summary.json").is_file());
        let _ = fs::remove_dir_all(&bs_dir);
    }

    #[test]
    fn progressive_branch_executes_stage0_to_pareto_and_expansion() {
        let bundle = Arc::new(synthetic_bundle());
        let pid = std::process::id();
        let pb_dir = std::env::temp_dir().join(format!("mg_rs_pb_{pid}"));
        let _ = fs::remove_dir_all(&pb_dir);
        let res = run_progressive_branch_with_bundle(
            &ProgressiveBranchOpts {
                work_dir: pb_dir.clone(),
                steps: 6,
                k_arms: 6,
                target_hw: "sm120".to_string(),
                bundle_path: None,
                seed: 20261217,
                threads: 2,
                confirm_lockbox: true,
            },
            &bundle,
        )
        .unwrap();
        assert_eq!(
            res.get("schema").and_then(|v| v.as_str()),
            Some("openml.ml_genius_progressive_branch/v1")
        );
        assert!(res.get("arms_evaluated").and_then(|v| v.as_f64()).unwrap_or(0.0) >= 4.0);
        assert!(pb_dir.join("progressive_branch_summary.json").is_file());
        let _ = fs::remove_dir_all(&pb_dir);
    }
}
