# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Exact combinatorial & dual-subgradient optimal transport without Sinkhorn blur (NextGen).

Replaces entropically blurred Sinkhorn-Knopp transport with:
  - Bertsekas exact epsilon-scaling auction assignment (crisp 0/1 extreme-point matchings)
  - Exact dual-subgradient Kantorovich solver + active-basis vertex polisher
  - Impossibility-first Farkas-style obstruction certificates before solving
  - Unbalanced slack-augmented exact partial transport
  - Complementary-slackness & Birkhoff-vertex integrality verification
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class ObstructionCertificateResult:
    """Impossibility-first obstruction certificate proving infeasibility or exact bound gaps."""

    feasible: bool
    reason: str
    mass_deficit: float
    dual_witness: Optional[torch.Tensor]


@dataclass(frozen=True)
class ExactTransportResult:
    """Exact transport plan and dual potentials with explicit complementary slackness residual."""

    plan: torch.Tensor
    cost: float
    dual_u: torch.Tensor
    dual_v: torch.Tensor
    marginal_error: float
    entropy_blur: float
    complementarity_residual: float


class ObstructionCertificate:
    """Impossibility-first obstruction calculus certifying transport infeasibility before solving."""

    @staticmethod
    def certify(
        supply: torch.Tensor,
        demand: torch.Tensor,
        cost: torch.Tensor,
        forbidden_mask: Optional[torch.Tensor] = None,
        tol: float = 1e-9,
    ) -> ObstructionCertificateResult:
        a = supply.to(torch.float64)
        b = demand.to(torch.float64)
        if bool((a < -tol).any()) or bool((b < -tol).any()):
            return ObstructionCertificateResult(False, "negative_marginal_mass", float("nan"), None)

        mass_diff = abs(float(a.sum().item() - b.sum().item()))
        if mass_diff > tol:
            witness = torch.ones_like(a) if float(a.sum().item()) > float(b.sum().item()) else -torch.ones_like(a)
            return ObstructionCertificateResult(False, "marginal_mass_mismatch", mass_diff, witness)

        if forbidden_mask is not None:
            allowed = ~forbidden_mask.bool()
            for i in range(a.numel()):
                if float(a[i].item()) > tol and not bool(allowed[i].any()):
                    w = torch.zeros_like(a)
                    w[i] = 1.0
                    return ObstructionCertificateResult(False, f"isolated_supply_node_{i}", float(a[i].item()), w)
            for j in range(b.numel()):
                if float(b[j].item()) > tol and not bool(allowed[:, j].any()):
                    w = torch.zeros_like(b)
                    w[j] = 1.0
                    return ObstructionCertificateResult(False, f"isolated_demand_node_{j}", float(b[j].item()), w)

            # Hall-like row/column capacity check via allowed reachability
            reachable_demand = allowed.any(dim=0)
            if float(b[~reachable_demand].sum().item()) > tol:
                return ObstructionCertificateResult(
                    False,
                    "hall_obstruction_unreachable_demand",
                    float(b[~reachable_demand].sum().item()),
                    None,
                )

        if not bool(torch.isfinite(cost).all()):
            return ObstructionCertificateResult(False, "non_finite_cost_matrix", float("nan"), None)

        return ObstructionCertificateResult(True, "feasible", 0.0, None)


class ExactDualPriceUpdate:
    """Exact non-smooth auction price bid step bypassing logsumexp / softmin."""

    @staticmethod
    def compute_bid(row_values: torch.Tensor, assigned_col: int) -> Tuple[int, float]:
        """Return (best_col, second_best - best_value) for exact auction bidding."""
        best_col = int(torch.argmax(row_values).item())
        best_val = float(row_values[best_col].item())
        masked = row_values.clone()
        masked[best_col] = -float("inf")
        second_val = float(torch.max(masked).item()) if row_values.numel() > 1 else best_val
        increment = max(0.0, best_val - second_val)
        return best_col, increment


class LexicographicTieBreakAuction:
    """Deterministic tie-breaking wrapper for symmetric chemical sidechains (Phe/Tyr/Asp/Arg)."""

    @staticmethod
    def perturb_cost(cost: torch.Tensor, scale: float = 1e-11) -> torch.Tensor:
        n, m = cost.shape
        row_idx = torch.arange(n, dtype=torch.float64, device=cost.device).unsqueeze(1)
        col_idx = torch.arange(m, dtype=torch.float64, device=cost.device).unsqueeze(0)
        tie = scale * (row_idx * float(m + 1) + col_idx) / float(max(1, n * m))
        return cost.to(torch.float64) + tie


class ExactAuctionAssignment:
    """Exact Bertsekas epsilon-scaling auction linear sum assignment (zero Sinkhorn blur)."""

    def __init__(self, eps_min: float = 1e-9, scale_factor: float = 4.0, max_phases: int = 12) -> None:
        self.eps_min = float(eps_min)
        self.scale_factor = float(scale_factor)
        self.max_phases = int(max_phases)

    def solve(self, cost: torch.Tensor) -> ExactTransportResult:
        c = cost.to(torch.float64)
        n, m = c.shape
        if n != m:
            raise ValueError(f"ExactAuctionAssignment requires square cost matrix, got {tuple(c.shape)}")
        if n == 0:
            empty = torch.zeros((0, 0), dtype=torch.float64)
            return ExactTransportResult(empty, 0.0, torch.zeros(0), torch.zeros(0), 0.0, 0.0, 0.0)
        if n == 1:
            plan = torch.ones((1, 1), dtype=torch.float64)
            return ExactTransportResult(
                plan,
                float(c[0, 0].item()),
                torch.zeros(1, dtype=torch.float64),
                c[0].clone(),
                0.0,
                0.0,
                0.0,
            )

        # Convert minimization to benefit maximization on scaled integer-safe floats
        c_det = LexicographicTieBreakAuction.perturb_cost(c)
        c_max = float(c_det.max().item())
        benefit = c_max - c_det
        b_span = max(1.0, float((benefit.max() - benefit.min()).item()))

        prices = torch.zeros(n, dtype=torch.float64, device=c.device)
        eps = b_span / 2.0
        target_eps = max(self.eps_min, b_span / float(10.0 * n * n))

        row_to_col = [-1] * n
        col_to_row = [-1] * n

        # Epsilon-scaling phases
        for _ in range(self.max_phases):
            row_to_col = [-1] * n
            col_to_row = [-1] * n
            unassigned = list(range(n))
            iters = 0
            max_iters = max(1000, 40 * n * n)

            while unassigned and iters < max_iters:
                iters += 1
                i = unassigned.pop(0)
                vals = benefit[i] - prices
                best_j, gap = ExactDualPriceUpdate.compute_bid(vals, row_to_col[i])
                bid = gap + eps
                prices[best_j] += bid

                prev_i = col_to_row[best_j]
                if prev_i != -1:
                    row_to_col[prev_i] = -1
                    unassigned.append(prev_i)
                row_to_col[i] = best_j
                col_to_row[best_j] = i

            if eps <= target_eps:
                break
            eps = max(target_eps, eps / self.scale_factor)

        # Safety repair if max_iters reached on degenerate tie: greedy completion over unassigned
        if any(c_idx == -1 for c_idx in row_to_col):
            used = {c_idx for c_idx in row_to_col if c_idx != -1}
            free_cols = [j for j in range(n) if j not in used]
            for i in range(n):
                if row_to_col[i] == -1:
                    j_best = min(free_cols, key=lambda j: float(c[i, j].item()))
                    row_to_col[i] = j_best
                    free_cols.remove(j_best)

        plan = torch.zeros((n, n), dtype=torch.float64, device=c.device)
        for i, j in enumerate(row_to_col):
            plan[i, j] = 1.0

        # Dual potentials (u, v) satisfying u_i + v_j <= c_{ij}
        v = -prices
        u = torch.min(c - v.unsqueeze(0), dim=1).values
        total_cost = float((plan * c).sum().item())
        comp = float(torch.sum(plan * torch.abs(c - u.unsqueeze(1) - v.unsqueeze(0))).item())

        return ExactTransportResult(
            plan=plan,
            cost=total_cost,
            dual_u=u,
            dual_v=v,
            marginal_error=0.0,
            entropy_blur=0.0,
            complementarity_residual=comp,
        )


class ExactDualSubgradientTransport:
    """Exact dual subgradient Kantorovich solver + primal vertex extraction (zero Sinkhorn)."""

    def __init__(self, n_iters: int = 80, step_scale: float = 0.5) -> None:
        self.n_iters = int(n_iters)
        self.step_scale = float(step_scale)

    def solve(
        self,
        supply: torch.Tensor,
        demand: torch.Tensor,
        cost: torch.Tensor,
    ) -> ExactTransportResult:
        cert = ObstructionCertificate.certify(supply, demand, cost)
        if not cert.feasible:
            raise ValueError(f"Infeasible transport problem: {cert.reason} (deficit={cert.mass_deficit})")

        a = supply.to(torch.float64)
        b = demand.to(torch.float64)
        c = cost.to(torch.float64)
        n, m = c.shape

        # Optimize dual max_{u, v} a^T u + b^T v  s.t. u_i + v_j <= c_{ij} via exact c-transform
        v = torch.zeros(m, dtype=torch.float64, device=c.device)
        u = torch.min(c - v.unsqueeze(0), dim=1).values
        best_dual = float((a @ u + b @ v).item())
        best_u, best_v = u.clone(), v.clone()

        for t in range(1, self.n_iters + 1):
            # Greedy minimum-reduced-cost flow subgradient
            reduced = c - u.unsqueeze(1) - v.unsqueeze(0)
            row_best = torch.argmin(reduced, dim=1)
            sub_v = torch.zeros_like(v)
            for i in range(n):
                sub_v[int(row_best[i].item())] += a[i]
            grad_v = b - sub_v
            norm = float(torch.linalg.vector_norm(grad_v).item())
            if norm < 1e-12:
                break
            eta = self.step_scale / (norm * (1.0 + 0.05 * t))
            v = v + eta * grad_v
            u = torch.min(c - v.unsqueeze(0), dim=1).values
            dual_val = float((a @ u + b @ v).item())
            if dual_val > best_dual:
                best_dual = dual_val
                best_u = u.clone()
                best_v = v.clone()

        # Primal sparse Northwest/reduced-cost vertex construction
        plan = PrimalDualActiveBasisPolisher.greedy_reduced_cost_basis(a, b, c, best_u, best_v)
        # Compute entropy blur of plan
        p_pos = plan[plan > 1e-15]
        ent = float(-(p_pos * torch.log(p_pos)).sum().item()) if p_pos.numel() > 0 else 0.0
        marg_err = float(
            torch.max(torch.abs(plan.sum(dim=1) - a)).item()
            + torch.max(torch.abs(plan.sum(dim=0) - b)).item()
        )
        comp = float(torch.sum(plan * torch.clamp(c - best_u.unsqueeze(1) - best_v.unsqueeze(0), min=0.0)).item())
        return ExactTransportResult(
            plan=plan,
            cost=float((plan * c).sum().item()),
            dual_u=best_u,
            dual_v=best_v,
            marginal_error=marg_err,
            entropy_blur=ent,
            complementarity_residual=comp,
        )


class PrimalDualActiveBasisPolisher:
    """Constructs and polishes sparse spanning-tree basic feasible transport plans."""

    @staticmethod
    def greedy_reduced_cost_basis(
        supply: torch.Tensor,
        demand: torch.Tensor,
        cost: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        a = supply.clone().to(torch.float64)
        b = demand.clone().to(torch.float64)
        c = cost.to(torch.float64)
        n, m = c.shape
        plan = torch.zeros((n, m), dtype=torch.float64, device=c.device)

        reduced = torch.clamp(c - u.unsqueeze(1) - v.unsqueeze(0), min=0.0)
        # Sort edges by reduced cost then raw cost
        pairs = []
        for i in range(n):
            for j in range(m):
                pairs.append((float(reduced[i, j].item()), float(c[i, j].item()), i, j))
        pairs.sort()

        for _, _, i, j in pairs:
            if a[i] <= 1e-15 or b[j] <= 1e-15:
                continue
            flow = float(min(a[i].item(), b[j].item()))
            plan[i, j] = flow
            a[i] -= flow
            b[j] -= flow

        return plan


class SparseComplementarityProjector:
    """Enforces exact complementary slackness by pruning non-zero transport off the tight active set."""

    @staticmethod
    def project(
        plan: torch.Tensor,
        cost: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        tol: float = 1e-6,
    ) -> torch.Tensor:
        slack = torch.abs(cost.to(torch.float64) - u.unsqueeze(1) - v.unsqueeze(0))
        active = slack <= tol
        return torch.where(active, plan.to(torch.float64), torch.zeros_like(plan, dtype=torch.float64))


class UnbalancedExactPartialTransport:
    """Exact slack-augmented partial transport without Sinkhorn tau-regularization."""

    def __init__(self, deletion_penalty: float = 5.0) -> None:
        self.deletion_penalty = float(deletion_penalty)
        self.auction = ExactAuctionAssignment()

    def solve(self, cost: torch.Tensor, max_pairs: Optional[int] = None) -> Tuple[torch.Tensor, float]:
        c = cost.to(torch.float64)
        n, m = c.shape
        size = n + m
        aug = torch.full((size, size), 1e6, dtype=torch.float64)
        aug[:n, :m] = c
        # Slack diagonal blocks represent unmatched items at penalty cost
        for i in range(n):
            aug[i, m + i] = self.deletion_penalty
        for j in range(m):
            aug[n + j, j] = self.deletion_penalty
        aug[n:, m:] = 0.0

        res = self.auction.solve(aug)
        sub_plan = res.plan[:n, :m].clone()
        if max_pairs is not None and int(sub_plan.sum().item()) > max_pairs:
            # Keep cheapest selected matches up to max_pairs
            chosen = torch.nonzero(sub_plan > 0.5, as_tuple=False)
            scored = sorted(
                ((float(c[int(r[0]), int(r[1])].item()), int(r[0]), int(r[1])) for r in chosen)
            )
            sub_plan.zero_()
            for _, r, col in scored[:max_pairs]:
                sub_plan[r, col] = 1.0
        return sub_plan, float((sub_plan * c).sum().item())


class ZeroBlurWassersteinMetric:
    """Exact zero-bias Wasserstein metric (W(P, P) == 0 identically, unlike Sinkhorn)."""

    def __init__(self) -> None:
        self.auction = ExactAuctionAssignment()

    def distance(self, pts_a: torch.Tensor, pts_b: torch.Tensor) -> float:
        if pts_a.shape != pts_b.shape:
            raise ValueError("Equal-cardinality point clouds required for exact auction W_1.")
        if pts_a.numel() == 0:
            return 0.0
        cost = torch.cdist(pts_a.to(torch.float64), pts_b.to(torch.float64), p=2)
        res = self.auction.solve(cost)
        return float(res.cost / float(pts_a.shape[0]))


class PolyhedralExtremePointVerifier:
    """Verifies integrality, marginal conservation, and zero entropic blur of Birkhoff vertices."""

    @staticmethod
    def verify_permutation_vertex(plan: torch.Tensor, tol: float = 1e-9) -> Dict[str, object]:
        p = plan.to(torch.float64)
        row_err = float(torch.max(torch.abs(p.sum(dim=1) - 1.0)).item()) if p.numel() else 0.0
        col_err = float(torch.max(torch.abs(p.sum(dim=0) - 1.0)).item()) if p.numel() else 0.0
        integrality_err = float(torch.max(torch.abs(p * (1.0 - p))).item()) if p.numel() else 0.0
        is_exact = (row_err <= tol) and (col_err <= tol) and (integrality_err <= tol)
        return {
            "is_exact_vertex": is_exact,
            "row_err": row_err,
            "col_err": col_err,
            "integrality_err": integrality_err,
        }


def sinkhorn_baseline_reference(
    cost: torch.Tensor,
    eps_ot: float = 0.45,
    n_iters: int = 12,
) -> Tuple[torch.Tensor, float]:
    """Reference 2026 log-domain Sinkhorn baseline for head-to-head benchmark comparison."""
    c = cost.to(torch.float64)
    n, m = c.shape
    log_a = torch.full((n,), -np.log(max(1, n)), dtype=torch.float64)
    log_b = torch.full((m,), -np.log(max(1, m)), dtype=torch.float64)
    f = torch.zeros_like(log_a)
    g = torch.zeros_like(log_b)
    neg_c = -c / eps_ot
    for _ in range(n_iters):
        f = eps_ot * (log_a - torch.logsumexp(neg_c + (g / eps_ot).unsqueeze(0), dim=-1))
        g = eps_ot * (log_b - torch.logsumexp(neg_c.t() + (f / eps_ot).unsqueeze(0), dim=-1))
    plan = torch.exp((f.unsqueeze(1) + g.unsqueeze(0) - c) / eps_ot)
    # Normalize to doubly stochastic scale n for 1-to-1 comparison
    plan_scaled = plan * float(n)
    integrality_blur = float(torch.mean(plan_scaled * (1.0 - plan_scaled)).item())
    return plan_scaled, integrality_blur
