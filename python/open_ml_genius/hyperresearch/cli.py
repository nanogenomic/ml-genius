# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Open `/ml-hyperresearch`: HyperGate (Anti-Incrementalism & Hardware-Truth Kernel) + Self-Discovery Catalyst."""
from __future__ import annotations

import argparse
import json
from typing import Any

# Domain-neutral 8-Gate Breakthrough & Hardware-Truth Kernel
HYPERGATE_RULES: list[dict[str, str]] = [
    {
        "gate": "HG-0-ANTI-INCREMENTALISM",
        "title": "Reject Cosmetic Delta Complacency",
        "rule": "Never label a <= +0.02 nudge far below target ceiling as a breakthrough; name the exact mathematical or data bottleneck blocking the North-Star target.",
    },
    {
        "gate": "HG-1-AXIOM-INVERSION",
        "title": "Challenge the Limiting Structural Axiom",
        "rule": "Attack at least one foundational assumption per cycle (uniform optimizer, smooth surrogate leakage, global backward tape, scalar-only objective, static width).",
    },
    {
        "gate": "HG-2-INHERITED-COMPONENT-AUDIT",
        "title": "Audit Every Inherited Crutch",
        "rule": "Audit every default component (optimizer, loss, norm, attention, dataloader) against verified open trajectories before sweeping hyperparameters.",
    },
    {
        "gate": "HG-3-DATA-COVERAGE-TRUTH",
        "title": "Exact Split & Coverage Accounting",
        "rule": "Report exact held-out group count, split-disjointness, and corpus coverage %; never conflate eval-only tags with training supervision.",
    },
    {
        "gate": "HG-4-MATCHED-CONTROLS",
        "title": "Mandatory Stripped & Shuffled Controls",
        "rule": "Every novel module MUST beat a compute-matched stripped/shuffled control using a non-invertible fixed evaluation probe.",
    },
    {
        "gate": "HG-5-SILICON-SATURATION-TRUTH",
        "title": "Zero Eager-Python Hardware Starvation",
        "rule": "Never accept <80% effective accelerator saturation or step CV > 5% without profiling per-stage ms (dataloader vs fwd vs bwd vs optimizer) and auditing L1/L2 cache residency.",
    },
    {
        "gate": "HG-6-CROSS-RUN-SYNTHESIS",
        "title": "Compound Verified Wins Across Runs",
        "rule": "Graft orthogonal verified wins across trajectories instead of re-deriving isolated patches in silos.",
    },
    {
        "gate": "HG-7-CRYSTALLIZE-LEARNINGS",
        "title": "Crystallize Verified Wins Into /ml-hypercurious",
        "rule": "Promote verified findings into Tier-1/2/3 `/ml-hypercurious` skills with SHA-256 receipts and record refuted hypotheses so dead ends never repeat.",
    },
]

# Six domain-neutral generative cognitive operators for self-discovery
GENERATIVE_OPERATORS: list[dict[str, Any]] = [
    {
        "id": "OP-1-AXIOM-INVERSION",
        "name": "Axiom Inversion",
        "question": "Which unspoken baseline assumption (uniform AdamW, smooth softplus leakage, static width, global backprop tape) caps this metric?",
        "required_control": "Compute-matched unmodified baseline on identical group-disjoint split.",
    },
    {
        "id": "OP-2-SUBCUBIC-OPERATOR-LIFT",
        "name": "Sub-Cubic & Associative Scan Lift",
        "question": "Where is an O(N^3) / O(N^2) dense einsum or serial Python loop replaceable by an O(N)/O(N log N) chunked scan or fused SMEM/L2 kernel?",
        "required_control": "Exact numerical parity check (max_abs_err <= 1e-4) + measured wall-clock speedup.",
    },
    {
        "id": "OP-3-BEYOND-GD-SETTLING",
        "name": "Beyond-GD / Tape-Free Settling",
        "question": "Can iterative SGD or global backward tapes be replaced by tape-free Resonance-Echo equilibrium, closed-form Woodbury/FP-Solve, exact Moreau prox, or Discrete Jump Calculus?",
        "required_control": "ZeroTapeTripwire (backward_calls == 0, tape_bytes == 0) + held-out loss parity.",
    },
    {
        "id": "OP-4-ADAPTIVE-MORPHOGENESIS",
        "name": "Zero-Shock Dynamic Topology",
        "question": "Where is fixed-width capacity starved or dead? Apply zero-shock widening + Woodbury null-space dead-channel pruning.",
        "required_control": "Fixed-width baseline matched on average active FLOPs.",
    },
    {
        "id": "OP-5-NONTRANSITIVE-DECOMPOSITION",
        "name": "Transitive + Non-Transitive Cycle Decomposition",
        "question": "Where do cyclic/asymmetric interactions collapse under scalar symmetric objectives? Add antisymmetric curl / Hodge 1-cochain channels.",
        "required_control": "Symmetric scalar-only objective with identical parameter count.",
    },
    {
        "id": "OP-6-ADVERSARIAL-FALSIFICATION",
        "name": "Adversarial Stripped & Non-Gaming Control",
        "question": "Could a trivial lookup, stride-0 broadcast, or decoy tie explain the metric? Run EvalNonGaming + placeholder_guard + 5-mutant kill.",
        "required_control": "Trivial baseline + shuffled-input control reported side-by-side.",
    },
]

SAFE_DEFAULT_TRAJECTORIES: dict[str, list[dict[str, str]]] = {
    "optimizers": [
        {"name": "PolarExpress-Muon", "why": "Quintic Newton-Schulz orthogonalized 2D matrix updates; shape-bucketed batched BF16 bmm"},
        {"name": "Cautious-Muon", "why": "Sign-agreement Lyapunov gate (g*u > 0) proven non-positive in OpenMLCore"},
        {"name": "Kahan-BF16/BFP8", "why": "Error-compensated master weights eliminating low-precision stagnation"},
        {"name": "SOAP-Amort", "why": "Amortized Kronecker Shampoo-in-Adam eigenbasis (precond_freq >= 16)"},
        {"name": "PSGD-Kron", "why": "Lie-group Kronecker preconditioned SGD with zero eigh stalls"},
        {"name": "ScheduleFree-Muon", "why": "Primal-dual iterate averaging removing brittle LR schedules"},
        {"name": "AdEMAMix", "why": "Dual fast+slow momentum preserving rare-subpopulation memory"},
        {"name": "Riemannian-Cayley-Stiefel", "why": "SVD-free Cayley retraction preserving W^T W = I"},
        {"name": "Grokfast-OrthoGrad", "why": "Low-pass gradient amplification + orthogonal projection (OpenMLCore.TangentProjection)"},
        {"name": "ASAM-Cautious", "why": "Scale-invariant sharpness-aware minimization with cautious masking"},
        {"name": "PerHeadOptimalOptimizerRouter", "why": "Heterogeneous per-head routing + zero-restart cos=1.0 momentum hot-swap"},
    ],
    "losses": [
        {"name": "ExactMoreauBarrierStep", "why": "Replaces F.softplus with 0.0 feasible-domain tail leakage & zero SFU exp()"},
        {"name": "ZeroExpHardSigmoidGate / RationalOddAct", "why": "Overflow-free rational bounded activation x/(1+|x|) in BF16/FP8"},
        {"name": "EpsFreeExactNorm", "why": "Exact 0.0 norm and subgradient at origin replacing sqrt(x^2 + eps)"},
        {"name": "DualPotentialSoftmaxLoss", "why": "Provably immune to B=1 Sinkhorn collapse (OpenMLCore.BatchNormStability)"},
        {"name": "ExactAuctionAssignment / ZeroBlurWasserstein", "why": "Exact 0.0-blur optimal transport with feasibility-first ObstructionCertificate"},
        {"name": "StrictFP32RationalLossWrapper", "why": "Prevents BF16 log(1-p) NaN collapse once AUROC > 0.98"},
        {"name": "EvalNonGamingMarginLoss + sRank", "why": "Prevents decoy ties and representation rank collapse"},
    ],
    "beyond_gradient_descent": [
        {"name": "ResonanceEchoLearner (Tape-Free)", "why": "O(1) activation depth, 0 moments, 0 backward tape verified by ZeroTapeTripwire"},
        {"name": "Closed-Form Woodbury / FP-Solve Heads", "why": "Exact algebraic ridge/nullspace updates preserving prior directions"},
        {"name": "DiscreteJumpDerivative (Walsh-Hadamard)", "why": "Exact combinatorial jump calculus replacing Gumbel-Softmax"},
        {"name": "SubtractiveChiselProjection (Dykstra)", "why": "Exact alternating halfspace projection replacing soft additive penalties"},
        {"name": "MeZO / SPSA + Rust grammar_tournament", "why": "Zero-order & bit-exact (1t==16t) evolutionary search over discrete operators"},
        {"name": "Contractive Event-Skipped Updates", "why": "Skip updates for |delta|<=eps with Lean-proven drift bound eps/(1-rho)"},
    ],
}


def evaluate_hypergate(
    current_metric: float,
    proposed_delta: float,
    target_ceiling: float = 0.95,
    sm_util_pct: float = 90.0,
    corpus_coverage_pct: float = 100.0,
) -> dict[str, Any]:
    """Fail-closed anti-incrementalism & hardware-truth evaluation (exit 4 on block)."""
    blocks: list[str] = []
    gap = target_ceiling - current_metric
    if gap > 0.15 and proposed_delta <= 0.03:
        blocks.append(
            f"HG-0-ANTI-INCREMENTALISM: +{proposed_delta:.3f} nudge at {current_metric:.3f} (gap {gap:.3f} to {target_ceiling:.2f}) is NOT a breakthrough; invoke OP-1..OP-6."
        )
    if sm_util_pct < 80.0:
        blocks.append(
            f"HG-5-SILICON-SATURATION-TRUTH: effective accelerator saturation {sm_util_pct:.1f}% < 80% — run ml-kernel-scan & ferro-probe-hw before sweeping hyperparameters."
        )
    if corpus_coverage_pct < 80.0:
        blocks.append(
            f"HG-3-DATA-COVERAGE-TRUTH: corpus coverage {corpus_coverage_pct:.1f}% < 80% — audit dataloader & split before claiming generality."
        )
    return {
        "schema": "openml.hypergate/v1",
        "passed": len(blocks) == 0,
        "exit_code": 0 if not blocks else 4,
        "blocks": blocks,
        "recommended_operators": [op["id"] for op in GENERATIVE_OPERATORS[:3]] if blocks else [],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ml-hyperresearch", description="Open /ml-hyperresearch self-discovery & trajectory CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_hg = sub.add_parser("hypergate", help="Run domain-neutral 8-Gate breakthrough & hardware-truth gate")
    p_hg.add_argument("--current-metric", type=float, required=True)
    p_hg.add_argument("--proposed-delta", type=float, required=True)
    p_hg.add_argument("--target-ceiling", type=float, default=0.95)
    p_hg.add_argument("--sm-util-pct", type=float, default=90.0)
    p_hg.add_argument("--corpus-coverage-pct", type=float, default=100.0)
    p_hg.add_argument("--json", action="store_true")

    p_traj = sub.add_parser("trajectories", help="List safe domain-neutral optimizer, loss, and beyond-GD exploration trajectories")
    p_traj.add_argument("--track", choices=["all", "optimizers", "losses", "beyond_gradient_descent"], default="all")
    p_traj.add_argument("--json", action="store_true")

    p_ops = sub.add_parser("operators", help="List the 6 domain-neutral generative self-discovery operators")
    p_ops.add_argument("--json", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "hypergate":
        res = evaluate_hypergate(
            current_metric=args.current_metric,
            proposed_delta=args.proposed_delta,
            target_ceiling=args.target_ceiling,
            sm_util_pct=args.sm_util_pct,
            corpus_coverage_pct=args.corpus_coverage_pct,
        )
        print(json.dumps(res, indent=2) if args.json else f"HyperGate passed={res['passed']} blocks={res['blocks']}")
        return int(res["exit_code"])
    if args.cmd == "trajectories":
        data = SAFE_DEFAULT_TRAJECTORIES if args.track == "all" else {args.track: SAFE_DEFAULT_TRAJECTORIES[args.track]}
        print(json.dumps(data, indent=2) if args.json else "\n".join(f"[{k}] {len(v)} arms" for k, v in data.items()))
        return 0
    if args.cmd == "operators":
        print(json.dumps(GENERATIVE_OPERATORS, indent=2) if args.json else "\n".join(f"{o['id']}: {o['name']}" for o in GENERATIVE_OPERATORS))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
