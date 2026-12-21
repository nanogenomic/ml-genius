# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Atomic Composable Discovery Engine, Parallel Branch/ASHA Pruner, and Anti-Collapse Guards.

Replaces rigid fixed tables in `/ml-hyperresearch` with modular, orthogonal atomic axes that
autonomous agents compose, mutate, parallel-branch, and prune while enforcing real-time
Information-Collapse and Dimensional-Collapse invariants:
  1. ActivationAxis        (smooth / rational Pade / exact non-smooth / adaptive gated)
  2. LossAxis              (exact Moreau barrier / exact auction / rank-contrastive / curvature-bounded)
  3. OptimizerAxis         (FerroKahan-Muon 1.58b|nvfp4|fp8|bfp8|bf16|fp64_collab / Polar / SOAP / PSGD)
  4. GradOrReplacementAxis (autograd / Resonance-Echo forward-only / Woodbury nullspace / Jump calculus)

Every candidate branch is scored by `CollapseAudit` (effective spectral rank `sRank`, normalized
Shannon entropy, dead-unit ratio, and finite gradient health) BEFORE promotion.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch


@dataclass(frozen=True)
class AtomicRecipe:
    recipe_id: str
    activation: str
    loss: str
    optimizer: str
    precision: str
    grad_mechanism: str
    parent_id: Optional[str] = None
    generation: int = 0


# Composable atomic search space (extensible by agents at runtime!)
ATOMIC_AXES: Dict[str, List[str]] = {
    "activation": [
        "silu",
        "pade22_rational_odd",
        "zero_exp_hard_sigmoid",
        "piecewise_rational_exact_gate",
        "eps_free_exact_norm_gate",
    ],
    "loss": [
        "fp32_promoted_huber",
        "exact_moreau_barrier",
        "exact_auction_transport",
        "siamese_antisymmetric_rank",
        "dual_potential_b1_safe_softmax",
    ],
    "optimizer": [
        "FerroKahan-Muon",
        "PolarExpress-Muon",
        "SOAP-Amort10",
        "PSGD-Kron",
        "PerHead-HotSwap-Router",
    ],
    "precision": [
        "1.58bit",
        "nvfp4",
        "fp8",
        "bfp8",
        "bf16",
        "fp64_collab",
    ],
    "grad_mechanism": [
        "exact_autograd",
        "tape_free_resonance_echo",
        "woodbury_nullspace_homeostasis",
        "discrete_jump_subgradient",
        "subtractive_chisel_projection",
    ],
}


@dataclass
class CollapseReport:
    effective_rank: float
    effective_rank_ratio: float
    shannon_entropy_norm: float
    dead_unit_frac: float
    nonfinite_count: int
    information_collapse: bool
    dimensional_collapse: bool
    healthy: bool
    remediations: List[str] = field(default_factory=list)


@torch.no_grad()
def audit_representation_collapse(
    activations: torch.Tensor,
    gradients: Optional[torch.Tensor] = None,
    *,
    min_rank_ratio: float = 0.15,
    min_entropy_norm: float = 0.25,
    max_dead_frac: float = 0.20,
) -> CollapseReport:
    """Measure real-time Dimensional Collapse (`sRank`) & Information Collapse (entropy + dead units)."""
    a = activations.detach().float()
    nonfinite = int((~torch.isfinite(a)).sum().item())
    if gradients is not None:
        nonfinite += int((~torch.isfinite(gradients.detach().float())).sum().item())

    # Flatten to [N_samples, D_features]
    if a.ndim == 1:
        mat = a.unsqueeze(1)
    elif a.ndim > 2:
        mat = a.reshape(-1, a.shape[-1])
    else:
        mat = a
    mat = torch.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    mat_centered = mat - mat.mean(dim=0, keepdim=True)
    d_min = max(1, min(mat_centered.shape[0], mat_centered.shape[1]))

    # Spectral effective rank (Roy & Vetterli 2007): exp(H(sigma / sum(sigma)))
    svals = torch.linalg.svdvals(mat_centered[: min(mat_centered.shape[0], 512), : min(mat_centered.shape[1], 512)])
    s_sum = float(svals.sum().item())
    if s_sum > 1e-12:
        p = (svals / s_sum).clamp_min(1e-12)
        h_sv = float(-(p * p.log()).sum().item())
        eff_rank = math.exp(h_sv)
        eff_rank_ratio = eff_rank / float(min(d_min, svals.numel()))
        entropy_norm = h_sv / max(math.log(max(2, svals.numel())), 1e-9)
    else:
        eff_rank, eff_rank_ratio, entropy_norm = 0.0, 0.0, 0.0

    # Per-unit dead fraction (activation RMS < 1e-4 or grad RMS < 1e-6)
    unit_rms = mat.pow(2).mean(dim=0).sqrt()
    dead_mask = unit_rms < 1e-4
    if gradients is not None:
        g = torch.nan_to_num(gradients.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
        g_mat = g.reshape(-1, g.shape[-1]) if g.ndim >= 2 else g.unsqueeze(1)
        if g_mat.shape[-1] == dead_mask.shape[0]:
            dead_mask = dead_mask | (g_mat.pow(2).mean(dim=0).sqrt() < 1e-6)
    dead_frac = float(dead_mask.float().mean().item())

    dim_collapse = (eff_rank_ratio < min_rank_ratio) or (nonfinite > 0)
    info_collapse = (entropy_norm < min_entropy_norm) or (dead_frac > max_dead_frac) or (nonfinite > 0)
    remeds: List[str] = []
    if dim_collapse:
        remeds.append("DIMENSIONAL_COLLAPSE: switch OptimizerAxis -> FerroKahan-Muon (polar orthogonalization) or apply FerroPolarDCTReanimator.")
    if info_collapse:
        remeds.append("INFORMATION_COLLAPSE: replace collapsing activation/loss with pade22_rational_odd + dual_potential_b1_safe_softmax or reanimate dead units.")
    if nonfinite > 0:
        remeds.append("NONFINITE_TENSOR: promote critical ops to fp64_collab / fp32_promoted_huber and check AR-06 log(1-p).")

    return CollapseReport(
        effective_rank=round(eff_rank, 3),
        effective_rank_ratio=round(eff_rank_ratio, 4),
        shannon_entropy_norm=round(entropy_norm, 4),
        dead_unit_frac=round(dead_frac, 4),
        nonfinite_count=nonfinite,
        information_collapse=info_collapse,
        dimensional_collapse=dim_collapse,
        healthy=(not dim_collapse and not info_collapse),
        remediations=remeds,
    )


@dataclass
class BranchRecord:
    recipe: AtomicRecipe
    step: int
    metric: float          # higher is better (e.g. Spearman rho or negative val loss)
    throughput_sps: float
    collapse: CollapseReport
    status: str = "active"  # active | pruned_asha | pruned_collapse | promoted


class ParallelBranchPruner:
    """ASHA + Pareto + Anti-Collapse parallel branch manager for upgraded `/ml-hyperresearch`."""

    def __init__(self, seed: int = 2026, reduction_factor: int = 2) -> None:
        self.rng = random.Random(seed)
        self.reduction_factor = max(2, reduction_factor)
        self.branches: Dict[str, BranchRecord] = {}
        self._seq = 0

    def sample_divergent_wave(self, count: int = 6, parent: Optional[AtomicRecipe] = None) -> List[AtomicRecipe]:
        """Generate `count` maximally diverse atomic recipes mutating orthogonal axes."""
        out: List[AtomicRecipe] = []
        axis_names = list(ATOMIC_AXES.keys())
        for i in range(count):
            self._seq += 1
            if parent is None:
                vals = {ax: ATOMIC_AXES[ax][(i + self.rng.randrange(len(ATOMIC_AXES[ax]))) % len(ATOMIC_AXES[ax])] for ax in axis_names}
                gen = 0
                pid = None
            else:
                vals = {
                    "activation": parent.activation,
                    "loss": parent.loss,
                    "optimizer": parent.optimizer,
                    "precision": parent.precision,
                    "grad_mechanism": parent.grad_mechanism,
                }
                # Mutate 2 distinct atomic axes per branch to escape local incrementalism!
                chosen = self.rng.sample(axis_names, k=2)
                for ax in chosen:
                    alts = [v for v in ATOMIC_AXES[ax] if v != vals[ax]]
                    vals[ax] = self.rng.choice(alts)
                gen = parent.generation + 1
                pid = parent.recipe_id
            out.append(
                AtomicRecipe(
                    recipe_id=f"br-{gen:02d}-{self._seq:04d}",
                    activation=vals["activation"],
                    loss=vals["loss"],
                    optimizer=vals["optimizer"],
                    precision=vals["precision"],
                    grad_mechanism=vals["grad_mechanism"],
                    parent_id=pid,
                    generation=gen,
                )
            )
        return out

    def record_rung(
        self,
        recipe: AtomicRecipe,
        step: int,
        metric: float,
        throughput_sps: float,
        collapse: CollapseReport,
    ) -> BranchRecord:
        status = "pruned_collapse" if not collapse.healthy else "active"
        rec = BranchRecord(
            recipe=recipe,
            step=step,
            metric=metric,
            throughput_sps=throughput_sps,
            collapse=collapse,
            status=status,
        )
        self.branches[recipe.recipe_id] = rec
        return rec

    def prune_and_select_pareto(self, keep_top_k: Optional[int] = None) -> List[BranchRecord]:
        """Prune collapsed + dominated branches via ASHA rung halving while keeping Pareto frontier."""
        healthy = [b for b in self.branches.values() if b.status in ("active", "promoted")]
        if not healthy:
            return []
        healthy.sort(key=lambda b: (b.metric, b.throughput_sps), reverse=True)
        k = keep_top_k if keep_top_k is not None else max(1, len(healthy) // self.reduction_factor)

        # Compute non-dominated Pareto set over (metric, throughput_sps)
        pareto_ids = set()
        for a in healthy:
            dominated = any(
                (b.metric >= a.metric and b.throughput_sps >= a.throughput_sps)
                and (b.metric > a.metric or b.throughput_sps > a.throughput_sps)
                for b in healthy
            )
            if not dominated:
                pareto_ids.add(a.recipe.recipe_id)

        survivors: List[BranchRecord] = []
        for idx, rec in enumerate(healthy):
            if idx < k or rec.recipe.recipe_id in pareto_ids:
                rec.status = "promoted"
                survivors.append(rec)
            else:
                rec.status = "pruned_asha"
        return survivors

    def summary(self) -> Dict[str, Any]:
        return {
            "total_branches": len(self.branches),
            "promoted": [b.recipe.recipe_id for b in self.branches.values() if b.status == "promoted"],
            "pruned_collapse": [b.recipe.recipe_id for b in self.branches.values() if b.status == "pruned_collapse"],
            "pruned_asha": [b.recipe.recipe_id for b in self.branches.values() if b.status == "pruned_asha"],
            "branches": [
                {
                    "recipe": asdict(b.recipe),
                    "metric": b.metric,
                    "throughput_sps": b.throughput_sps,
                    "status": b.status,
                    "effective_rank_ratio": b.collapse.effective_rank_ratio,
                    "shannon_entropy_norm": b.collapse.shannon_entropy_norm,
                }
                for b in self.branches.values()
            ],
        }
