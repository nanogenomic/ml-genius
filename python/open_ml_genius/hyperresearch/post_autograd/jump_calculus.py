# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Limit-free discrete jump derivatives and irreducible k-body epistasis operators (NextGen).

Replaces smooth Gumbel-Softmax / finite-difference continuum approximations with exact
non-abelian discrete jump cocycles, Mobius-inverted k-body epistasis surprise, Walsh-Hadamard
bitmask spectra, and legal valence/steric chemical-graph rewrite operators.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class JumpCocycleResult:
    """Result of evaluating a discrete jump derivative and its path-ordered defect."""

    delta_ab: float
    delta_ba: float
    holonomy_defect: float
    legal: bool


class LegalRewriteMaskOperator:
    """Restricts discrete transitions strictly to chemically/physically legal rewrites.

    Rejects fractional-element relaxations (e.g., Gumbel-Softmax) by maintaining explicit
    allowed transition bitmasks per site (e.g., valence, steric, or discrete_state-chi legality).
    """

    def __init__(self, n_sites: int, n_states: int, allowed_mask: Optional[torch.Tensor] = None) -> None:
        self.n_sites = int(n_sites)
        self.n_states = int(n_states)
        if allowed_mask is None:
            self.allowed_mask = torch.ones((self.n_sites, self.n_states), dtype=torch.bool)
        else:
            if allowed_mask.shape != (self.n_sites, self.n_states):
                raise ValueError(f"Expected mask shape {(self.n_sites, self.n_states)}, got {tuple(allowed_mask.shape)}")
            self.allowed_mask = allowed_mask.bool().clone()

    def is_legal_state(self, state: Sequence[int]) -> bool:
        if len(state) != self.n_sites:
            return False
        for site, val in enumerate(state):
            if val < 0 or val >= self.n_states or not bool(self.allowed_mask[site, val]):
                return False
        return True

    def legal_neighbors(self, state: Sequence[int], site: int) -> List[int]:
        cur = int(state[site])
        return [
            s
            for s in range(self.n_states)
            if s != cur and bool(self.allowed_mask[site, s])
        ]

    def apply_jump(self, state: Sequence[int], site: int, new_val: int) -> Tuple[int, ...]:
        if not bool(self.allowed_mask[site, new_val]):
            raise ValueError(f"Illegal rewrite at site={site} -> state={new_val}")
        out = list(state)
        out[site] = int(new_val)
        return tuple(out)


class DiscreteJumpDerivative:
    """Limit-free discrete jump derivative Delta^{hook}_{a->b} F(x) = F(x[a:=b]) - F(x).

    Composes via path-ordered jump cocycles without embedding discrete graphs into R^n.
    """

    def __init__(
        self,
        energy_fn: Optional[Callable[[Sequence[int]], float]] = None,
        rewrite_mask: Optional[LegalRewriteMaskOperator] = None,
    ) -> None:
        self.energy_fn = energy_fn
        self.rewrite_mask = rewrite_mask

    def jump(
        self,
        state: Sequence[int],
        site: int,
        new_val: int,
        fn: Optional[Callable[[Sequence[int]], float]] = None,
    ) -> float:
        eval_fn = fn if fn is not None else self.energy_fn
        if eval_fn is None:
            raise ValueError("An energy/objective callable must be provided.")
        if self.rewrite_mask is not None and not bool(self.rewrite_mask.allowed_mask[site, new_val]):
            return float("inf")
        mutated = list(state)
        mutated[site] = int(new_val)
        return float(eval_fn(tuple(mutated))) - float(eval_fn(tuple(state)))

    def vector_gradient(
        self,
        state: Sequence[int],
        n_states: int,
        fn: Optional[Callable[[Sequence[int]], float]] = None,
    ) -> torch.Tensor:
        """Compute exact discrete jump tensor of shape [n_sites, n_states]."""
        eval_fn = fn if fn is not None else self.energy_fn
        if eval_fn is None:
            raise ValueError("An energy/objective callable must be provided.")
        base = float(eval_fn(tuple(state)))
        n_sites = len(state)
        out = torch.zeros((n_sites, n_states), dtype=torch.float64)
        for i in range(n_sites):
            for s in range(n_states):
                if s == state[i]:
                    continue
                if self.rewrite_mask is not None and not bool(self.rewrite_mask.allowed_mask[i, s]):
                    out[i, s] = float("nan")
                    continue
                mut = list(state)
                mut[i] = s
                out[i, s] = float(eval_fn(tuple(mut))) - base
        return out


class NonCommutativeJumpCommutator:
    """Computes the discrete jump commutator [Delta_i, Delta_j] F = F(x^{ij}) - F(x^i) - F(x^j) + F(x)."""

    def __init__(self, energy_fn: Callable[[Sequence[int]], float]) -> None:
        self.energy_fn = energy_fn

    def commutator(
        self,
        state: Sequence[int],
        site_i: int,
        val_i: int,
        site_j: int,
        val_j: int,
    ) -> float:
        x = list(state)
        xi = list(state)
        xi[site_i] = int(val_i)
        xj = list(state)
        xj[site_j] = int(val_j)
        xij = list(state)
        xij[site_i] = int(val_i)
        xij[site_j] = int(val_j)
        return (
            float(self.energy_fn(tuple(xij)))
            - float(self.energy_fn(tuple(xi)))
            - float(self.energy_fn(tuple(xj)))
            + float(self.energy_fn(tuple(x)))
        )


class PathOrderedJumpCocycle:
    """Measures non-abelian order-dependent path holonomy on sequence/discrete_state rewrites."""

    def __init__(
        self,
        path_eval_fn: Callable[[Tuple[int, ...], Tuple[Tuple[int, int], ...]], float],
    ) -> None:
        self.path_eval_fn = path_eval_fn

    def evaluate_order_defect(
        self,
        state: Sequence[int],
        step_a: Tuple[int, int],
        step_b: Tuple[int, int],
    ) -> JumpCocycleResult:
        s0 = tuple(int(v) for v in state)
        val_ab = float(self.path_eval_fn(s0, (step_a, step_b)))
        val_ba = float(self.path_eval_fn(s0, (step_b, step_a)))
        return JumpCocycleResult(
            delta_ab=val_ab,
            delta_ba=val_ba,
            holonomy_defect=val_ab - val_ba,
            legal=True,
        )


class IrreducibleEpistasisOperator:
    r"""Irreducible k-body epistasis surprise operator via exact Mobius inversion on the Boolean subset lattice.

    Upsilon_S(F) = sum_{T subseteq S} (-1)^{|S \ T|} F(x_T).
    For purely additive + (k-1)-body functions, Upsilon_S(F) == 0 identically!
    """

    def __init__(self, energy_fn: Callable[[Sequence[int]], float]) -> None:
        self.energy_fn = energy_fn

    def surprise(
        self,
        base_state: Sequence[int],
        mutated_state: Sequence[int],
        subset_sites: Sequence[int],
    ) -> float:
        sites = list(subset_sites)
        k = len(sites)
        total = 0.0
        for r in range(k + 1):
            sign = 1.0 if ((k - r) % 2 == 0) else -1.0
            for sub in combinations(sites, r):
                cfg = list(base_state)
                for idx in sub:
                    cfg[idx] = mutated_state[idx]
                total += sign * float(self.energy_fn(tuple(cfg)))
        return total

    def decompose_up_to_k(
        self,
        base_state: Sequence[int],
        mutated_state: Sequence[int],
        max_k: int = 3,
    ) -> Dict[Tuple[int, ...], float]:
        active = [i for i, (a, b) in enumerate(zip(base_state, mutated_state)) if a != b]
        out: Dict[Tuple[int, ...], float] = {}
        for k in range(1, min(max_k, len(active)) + 1):
            for sub in combinations(active, k):
                out[sub] = self.surprise(base_state, mutated_state, sub)
        return out


class BitmaskWalshEpistasisTransform:
    """Exact fast Walsh-Hadamard epistasis spectrum over binary bitmask states (2^n LUTs)."""

    @staticmethod
    def transform(values: torch.Tensor) -> torch.Tensor:
        """Compute normalized Walsh-Hadamard transform in-place-safe O(n 2^n) bitmask butterflies."""
        x = values.to(torch.float64).clone()
        n_total = x.numel()
        if n_total == 0 or (n_total & (n_total - 1)) != 0:
            raise ValueError(f"Length must be a power of 2, got {n_total}")
        h = 1
        while h < n_total:
            x_view = x.view(-1, 2 * h)
            a = x_view[:, :h].clone()
            b = x_view[:, h:].clone()
            x_view[:, :h] = a + b
            x_view[:, h:] = a - b
            h *= 2
        return x / float(n_total)

    @staticmethod
    def order_energy_spectrum(walsh_coeffs: torch.Tensor) -> Dict[int, float]:
        n_total = walsh_coeffs.numel()
        n_bits = n_total.bit_length() - 1
        spectrum: Dict[int, float] = {k: 0.0 for k in range(n_bits + 1)}
        for mask in range(n_total):
            order = int(mask).bit_count()
            spectrum[order] += float(walsh_coeffs[mask].item() ** 2)
        return spectrum


class SparseAllostericHypergraphJump:
    """Hyperedge-restricted k-body epistasis evaluator avoiding O(N^k) dense enumeration."""

    def __init__(
        self,
        energy_fn: Callable[[Sequence[int]], float],
        hyperedges: Sequence[Tuple[int, ...]],
    ) -> None:
        self.op = IrreducibleEpistasisOperator(energy_fn)
        self.hyperedges = [tuple(int(i) for i in e) for e in hyperedges]

    def evaluate_hypergraph_surprise(
        self,
        base_state: Sequence[int],
        mutated_state: Sequence[int],
    ) -> Dict[Tuple[int, ...], float]:
        return {
            edge: self.op.surprise(base_state, mutated_state, edge)
            for edge in self.hyperedges
        }


class DiscreteSteepestJumpAscent:
    """Taboo discrete 1-flip & 2-flip jump optimizer with zero Gumbel-Softmax relaxation."""

    def __init__(
        self,
        energy_fn: Callable[[Sequence[int]], float],
        n_states: int,
        rewrite_mask: Optional[LegalRewriteMaskOperator] = None,
    ) -> None:
        self.energy_fn = energy_fn
        self.n_states = int(n_states)
        self.rewrite_mask = rewrite_mask

    def minimize(
        self,
        init_state: Sequence[int],
        max_steps: int = 32,
        allow_two_flip_escape: bool = True,
    ) -> Tuple[Tuple[int, ...], float, List[float]]:
        cur = list(int(v) for v in init_state)
        cur_e = float(self.energy_fn(tuple(cur)))
        history = [cur_e]
        n_sites = len(cur)

        for _ in range(max_steps):
            best_e = cur_e
            best_state: Optional[List[int]] = None

            # 1-jump neighborhood
            for i in range(n_sites):
                for s in range(self.n_states):
                    if s == cur[i]:
                        continue
                    if self.rewrite_mask is not None and not bool(self.rewrite_mask.allowed_mask[i, s]):
                        continue
                    cand = list(cur)
                    cand[i] = s
                    e = float(self.energy_fn(tuple(cand)))
                    if e < best_e - 1e-12:
                        best_e = e
                        best_state = cand

            # Optional 2-body epistatic saddle escape when 1-jumps stagnate
            if best_state is None and allow_two_flip_escape and n_sites >= 2:
                for i, j in combinations(range(n_sites), 2):
                    for si in range(self.n_states):
                        if si == cur[i]:
                            continue
                        if self.rewrite_mask is not None and not bool(self.rewrite_mask.allowed_mask[i, si]):
                            continue
                        for sj in range(self.n_states):
                            if sj == cur[j]:
                                continue
                            if self.rewrite_mask is not None and not bool(self.rewrite_mask.allowed_mask[j, sj]):
                                continue
                            cand = list(cur)
                            cand[i] = si
                            cand[j] = sj
                            e = float(self.energy_fn(tuple(cand)))
                            if e < best_e - 1e-12:
                                best_e = e
                                best_state = cand

            if best_state is None:
                break
            cur = best_state
            cur_e = best_e
            history.append(cur_e)

        return tuple(cur), cur_e, history


class DiscreteMorseBarrierJump:
    """Identifies critical discrete saddles and minimal barrier jump paths between basins."""

    def __init__(self, energy_fn: Callable[[Sequence[int]], float], n_states: int) -> None:
        self.energy_fn = energy_fn
        self.n_states = int(n_states)

    def transition_barrier(self, state_a: Sequence[int], state_b: Sequence[int]) -> float:
        diffs = [i for i, (a, b) in enumerate(zip(state_a, state_b)) if a != b]
        if not diffs:
            return float(self.energy_fn(tuple(state_a)))
        cur = list(state_a)
        peak = float(self.energy_fn(tuple(cur)))
        remaining = set(diffs)
        while remaining:
            best_site = None
            best_e = float("inf")
            for site in sorted(remaining):
                cand = list(cur)
                cand[site] = state_b[site]
                e = float(self.energy_fn(tuple(cand)))
                if e < best_e:
                    best_e = e
                    best_site = site
            assert best_site is not None
            cur[best_site] = state_b[best_site]
            remaining.remove(best_site)
            if best_e > peak:
                peak = best_e
        return peak


class RotamerGraphHolonomyScorer:
    """Checks cycle closure of discrete jump evaluations across 3-cycles of discrete_state states."""

    def __init__(self, jump_deriv: DiscreteJumpDerivative) -> None:
        self.jump_deriv = jump_deriv

    def triangle_closure_error(
        self,
        state: Sequence[int],
        site: int,
        r0: int,
        r1: int,
        r2: int,
    ) -> float:
        s0 = list(state)
        s0[site] = r0
        d01 = self.jump_deriv.jump(s0, site, r1)
        s1 = list(state)
        s1[site] = r1
        d12 = self.jump_deriv.jump(s1, site, r2)
        s2 = list(state)
        s2[site] = r2
        d20 = self.jump_deriv.jump(s2, site, r0)
        return abs(d01 + d12 + d20)
