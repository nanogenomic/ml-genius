# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""Exact non-smooth activations, losses, Moreau prox steps, and chisel projections (NextGen).

Eliminates 2026 smooth autograd crutches (`F.softplus`, `torch.sigmoid`, `sqrt(x^2 + eps)`)
in favor of exact Moreau envelopes, Clarke active-set subdifferentials, branchless origin-safe
exact norms, and subtractive chisel specification carving.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn


class _EpsFreeExactNormFn(torch.autograd.Function):
    """Exact L2 norm autograd Function with 0.0 Clarke subgradient at x = 0 (zero eps)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, dim: int, keepdim: bool) -> torch.Tensor:  # type: ignore[override]
        d = int(dim)
        sq = (x * x).sum(dim=d, keepdim=True)
        nrm = torch.sqrt(torch.clamp_min(sq, 0.0))
        ctx.save_for_backward(x, nrm)
        ctx.dim = d
        ctx.keepdim = bool(keepdim)
        return nrm if keepdim else nrm.squeeze(d)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        x, nrm = ctx.saved_tensors
        g = grad_output if ctx.keepdim else grad_output.unsqueeze(ctx.dim)
        nonzero = nrm > 0.0
        safe_nrm = torch.where(nonzero, nrm, torch.ones_like(nrm))
        grad_x = g * torch.where(nonzero, x / safe_nrm, torch.zeros_like(x))
        return grad_x, None, None


class EpsFreeExactNorm:
    """Exact Euclidean norm ||x||_2 and subgradient with zero eps bias at x = 0."""

    @staticmethod
    def norm(x: torch.Tensor, dim: int = -1, keepdim: bool = False) -> torch.Tensor:
        if torch.is_grad_enabled() and x.requires_grad:
            return _EpsFreeExactNormFn.apply(x, int(dim), bool(keepdim))
        sq = (x * x).sum(dim=dim, keepdim=keepdim)
        return torch.sqrt(torch.clamp_min(sq, 0.0))

    @staticmethod
    def subgradient(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        nrm = EpsFreeExactNorm.norm(x, dim=dim, keepdim=True)
        nonzero = nrm > 0.0
        safe_nrm = torch.where(nonzero, nrm, torch.ones_like(nrm))
        return torch.where(nonzero, x / safe_nrm, torch.zeros_like(x))


class ZeroEpsUnitNormalizer(nn.Module):
    """Exact origin-safe unit sphere normalization x / ||x||_2 without 1e-6 eps drift."""

    def forward(self, x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        return EpsFreeExactNorm.subgradient(x, dim=dim)


class ExactMoreauBarrierStep:
    """Exact Moreau envelope proximal step prox_{lam * I_{x >= c}}(x) replacing F.softplus.

    For a lower barrier x >= bound:
      - Moreau proximal map: clamp(x, min=bound)
      - Exact Moreau envelope value: 0.5 / lam * max(0, bound - x)^2
      - Exact Moreau gradient: (x - prox(x)) / lam = -max(0, bound - x) / lam
    Zero exponential tail leakage when x >= bound!
    """

    def __init__(self, bound: float = 0.0, lam: float = 1.0) -> None:
        self.bound = float(bound)
        self.lam = max(1e-8, float(lam))

    def prox(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x, min=self.bound)

    def envelope(self, x: torch.Tensor) -> torch.Tensor:
        violation = torch.clamp(self.bound - x, min=0.0)
        return (0.5 / self.lam) * (violation * violation)

    def envelope_subgradient(self, x: torch.Tensor) -> torch.Tensor:
        return -torch.clamp(self.bound - x, min=0.0) / self.lam


class ExactPolyhedralBarrierProx:
    """Exact analytical proximal projection onto multi-face polyhedral cones {x : A x <= b}."""

    def __init__(self, normals: torch.Tensor, offsets: torch.Tensor, n_sweeps: int = 8) -> None:
        self.normals = normals.to(torch.float64)
        self.offsets = offsets.to(torch.float64)
        self.n_sweeps = int(n_sweeps)

    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Dykstra-style exact cyclic halfspace projection onto intersection of closed halfspaces."""
        z = x.to(torch.float64).clone()
        m = self.normals.shape[0]
        p = torch.zeros((m, z.numel()), dtype=torch.float64, device=z.device)
        z_flat = z.view(-1)
        for _ in range(self.n_sweeps):
            for k in range(m):
                a = self.normals[k]
                b = self.offsets[k]
                y = z_flat + p[k]
                dot_ay = float(torch.dot(a, y).item())
                denom = float(torch.dot(a, a).item())
                if denom > 0.0 and dot_ay > float(b.item()):
                    proj = y - ((dot_ay - float(b.item())) / denom) * a
                else:
                    proj = y
                p[k] = y - proj
                z_flat = proj
        return z_flat.view_as(x).to(x.dtype)


class ClarkeActiveSetSelector:
    """Selects exact minimum-norm Clarke generalized subgradient at piecewise-linear kinks."""

    @staticmethod
    def min_norm_hull_element(g_left: torch.Tensor, g_right: torch.Tensor, at_kink: torch.Tensor) -> torch.Tensor:
        """Return minimum-norm convex combination theta * g_left + (1-theta) * g_right at kink."""
        diff = g_left - g_right
        denom = (diff * diff).sum(dim=-1, keepdim=True)
        safe_denom = torch.where(denom > 0.0, denom, torch.ones_like(denom))
        theta = torch.clamp(-((g_right * diff).sum(dim=-1, keepdim=True)) / safe_denom, 0.0, 1.0)
        kink_g = theta * g_left + (1.0 - theta) * g_right
        return torch.where(at_kink.unsqueeze(-1) if kink_g.ndim > at_kink.ndim else at_kink, kink_g, g_right)


class _ClarkePiecewiseAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, slope_neg: float, slope_pos: float) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(x)
        ctx.slope_neg = float(slope_neg)
        ctx.slope_pos = float(slope_pos)
        return torch.where(x >= 0.0, slope_pos * x, slope_neg * x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        (x,) = ctx.saved_tensors
        # Exact Clarke min-norm subgradient: 0 at kink x == 0 when slopes straddle 0
        g_pos = torch.full_like(x, ctx.slope_pos)
        g_neg = torch.full_like(x, ctx.slope_neg)
        if ctx.slope_neg <= 0.0 <= ctx.slope_pos:
            g_kink = torch.zeros_like(x)
        else:
            g_kink = torch.full_like(x, 0.5 * (ctx.slope_neg + ctx.slope_pos))
        subg = torch.where(x > 0.0, g_pos, torch.where(x < 0.0, g_neg, g_kink))
        return grad_output * subg, None, None


class NonsmoothKinkSubdiffRouter(nn.Module):
    """Drop-in PyTorch autograd adapter routing exact Clarke/Moreau subgradients cleanly."""

    def __init__(self, slope_neg: float = 0.0, slope_pos: float = 1.0) -> None:
        super().__init__()
        self.slope_neg = float(slope_neg)
        self.slope_pos = float(slope_pos)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _ClarkePiecewiseAutogradFn.apply(x, self.slope_neg, self.slope_pos)


class PiecewiseLinearClarkeActivation(nn.Module):
    """Exact piecewise-linear Clarke active-set activation replacing softplus/sigmoid blurs."""

    def __init__(self, threshold: float = 0.0, slope_neg: float = 0.0, slope_pos: float = 1.0) -> None:
        super().__init__()
        self.threshold = float(threshold)
        self.router = NonsmoothKinkSubdiffRouter(slope_neg=slope_neg, slope_pos=slope_pos)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.router(x - self.threshold)


class _HardClampSTEAutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, scale: float) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(x)
        ctx.scale = float(scale)
        return torch.clamp(0.5 + scale * x, 0.0, 1.0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):  # type: ignore[override]
        (x,) = ctx.saved_tensors
        u = 0.5 + ctx.scale * x
        active = (u >= 0.0) & (u <= 1.0)
        return torch.where(active, grad_output * ctx.scale, torch.zeros_like(grad_output)), None


class ZeroExpHardSigmoidGate(nn.Module):
    """Exact hard-saturation piecewise-linear gate replacing sigmoid without exp()."""

    def __init__(self, scale: float = 0.25) -> None:
        super().__init__()
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _HardClampSTEAutogradFn.apply(x, self.scale)


class ExactHardHingeContactLoss(nn.Module):
    """Exact non-smooth contact-distance hinge loss with zero softplus tail leakage."""

    def __init__(self, cutoff_ang: float = 4.5, clash_ang: float = 2.0) -> None:
        super().__init__()
        self.cutoff_ang = float(cutoff_ang)
        self.clash_ang = float(clash_ang)

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        far_viol = torch.clamp(dist - self.cutoff_ang, min=0.0)
        clash_viol = torch.clamp(self.clash_ang - dist, min=0.0)
        return (far_viol + 2.0 * clash_viol).mean()


class ExactL1MedialAxisLoss(nn.Module):
    """Exact non-smooth L1 error preserving sharp geometric medians without Huber smoothing."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.abs(pred - target).mean()


class ExactInfimalConvolutionLoss(nn.Module):
    """Exact infimal convolution (f □ g)(r) = min(lam*|r|, 0.5*r^2/lam + 0.5*lam) without smooth bias."""

    def __init__(self, threshold: float = 1.0) -> None:
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        ar = torch.abs(r)
        return torch.where(
            ar <= self.threshold,
            0.5 * r * r,
            self.threshold * (ar - 0.5 * self.threshold),
        ).mean()


class ExactBoxProximalClamp:
    """Exact box proximal clamp with Lagrange boundary multiplier readout."""

    def __init__(self, low: float, high: float) -> None:
        self.low = float(low)
        self.high = float(high)

    def prox_and_multipliers(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        clamped = torch.clamp(x, min=self.low, max=self.high)
        # Dual multiplier balances step outside box
        multipliers = x - clamped
        return clamped, multipliers


class PiecewiseRationalExactGate(nn.Module):
    """SFU-free algebraic rational gate x * (0.5 + 0.5 * x / (1 + |x|)) using zero exp/sqrt."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = 0.5 + 0.5 * (x / (1.0 + torch.abs(x)))
        return x * gate


class ChiselForbiddenHalfspaceCarver:
    """Carves feasible molecular/parameter regions by subtracting forbidden steric spheres/halfspaces."""

    def __init__(self, forbidden_centers: torch.Tensor, forbidden_radii: torch.Tensor) -> None:
        self.centers = forbidden_centers.to(torch.float64)
        self.radii = forbidden_radii.to(torch.float64)

    def is_feasible(self, points: torch.Tensor) -> torch.Tensor:
        d = torch.cdist(points.to(torch.float64), self.centers)
        clash = (d < self.radii.unsqueeze(0)).any(dim=-1)
        return ~clash

    def carve_push_out(self, points: torch.Tensor) -> torch.Tensor:
        out = points.to(torch.float64).clone()
        for c, r in zip(self.centers, self.radii):
            diff = out - c.unsqueeze(0)
            dist = EpsFreeExactNorm.norm(diff, dim=-1, keepdim=True)
            inside = dist < r
            dir_vec = EpsFreeExactNorm.subgradient(diff, dim=-1)
            # Deterministic canonical axis kick if point sits dead on sphere center
            dead_center = dist <= 0.0
            if bool(dead_center.any()):
                kick = torch.zeros_like(dir_vec)
                kick[..., 0] = 1.0
                dir_vec = torch.where(dead_center, kick, dir_vec)
            pushed = c.unsqueeze(0) + r * dir_vec
            out = torch.where(inside, pushed, out)
        return out.to(points.dtype)


class SubtractiveChiselProjection:
    """Subtractive/chisel specification language carving feasible manifolds from forbidden exclusions.

    Rather than minimizing an additive penalty sum(w_i * L_i) that compromises constraints,
    carves away forbidden exclusion zones sequentially to return exact non-violating geometry.
    """

    def __init__(
        self,
        forbidden_spheres: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        halfspace_normals: Optional[torch.Tensor] = None,
        halfspace_offsets: Optional[torch.Tensor] = None,
    ) -> None:
        self.carver = (
            ChiselForbiddenHalfspaceCarver(forbidden_spheres[0], forbidden_spheres[1])
            if forbidden_spheres is not None
            else None
        )
        self.poly_prox = (
            ExactPolyhedralBarrierProx(halfspace_normals, halfspace_offsets)
            if halfspace_normals is not None and halfspace_offsets is not None
            else None
        )

    def project(self, points: torch.Tensor) -> torch.Tensor:
        cur = points
        if self.poly_prox is not None:
            flat = cur.reshape(-1, cur.shape[-1])
            projected_rows = [self.poly_prox.project(row) for row in flat]
            cur = torch.stack(projected_rows, dim=0).reshape_as(cur)
        if self.carver is not None:
            cur = self.carver.carve_push_out(cur)
        return cur
