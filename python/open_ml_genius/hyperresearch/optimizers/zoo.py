#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""
Track 146 (`oss-core`) — Frontier NextGen/NextGen Multi-Objective Optimizer Zoo (10 + 1 Arms).

First-principles, zero-external-dependency PyTorch implementations of 10 distinct frontier
optimizers plus the 11th arm (`PerHeadOptimalOptimizerRouterNextGen`), engineered for
cross-loss multi-objective training (SE(3) all-atom geometry, steep high-curvature
barriers, noisy noisy regression, imbalanced imbalanced ranking, discrete MDLM sequence
modeling, and sparse MoE routing / OOD generalization):

  1.  `AdamW`                      — Canonical decoupled AdamW control baseline.
  2.  `PolarExpress-Muon`          — 5-step Polar-Express / Newton-Schulz spectral
                                     orthogonalization on 2D/3D-expert matrices.
  3.  `Cautious-Muon`              — Muon spectral orthogonalization + cautious sign-agreement
                                     masking `mask = (g * u > 0)` preventing momentum overshoot
                                     across steep high-curvature walls.
  4.  `SOAP-Amort10`               — Kronecker-factored SOAP eigenbasis preconditioning with
                                     eigenbasis refresh amortized every 10 steps.
  5.  `PSGD-Kron`                  — Preconditioned SGD with Lie-group Kronecker whitening
                                     (`Q_L`, `Q_R` updated via matrix-multiply Lie algebra;
                                     zero `eigh` calls) for ill-conditioned ill-conditioned heads.
  6.  `ScheduleFree-Muon`          — Zero-LR-schedule Primal-Dual interpolation (`z, x, y`)
                                     paired with Muon NS-5 spectral orthogonalization.
  7.  `AdEMAMix`                   — Dual fast+slow EMA momentum retaining long-horizon
                                     gradient memory across noisy targets & sparse MoE steps.
  8.  `Riemannian-Cayley-Stiefel`— Exact Cayley retraction on `SO(3)` / Stiefel rigid
                                     frames (`W^T W = I` to machine precision, zero SVD) +
                                     exact periodic geodesic wrap on the `chi`-torus `T^4`.
  9.  `Grokfast-OrthoGrad`         — Low-pass EMA amplification of slow generalizing
                                     gradients + radial-component projection (`g_perp`) for
                                     OOD imbalanced grokking.
  10. `ASAM-Cautious`              — Adaptive Scale-Invariant Sharpness-Aware Minimization
                                     with cautious directional masking for flat OOD minima.
  11. `PerHeadOptimalOptimizerRouterNextGen`
                                   — Empirically-routed per-head hybrid assigning each
                                     parameter/loss group its optimal optimizer from the zoo,
                                     with zero-discontinuity live hot-swap & momentum transfer
                                     and strict `user_pinned_lr_groups` protection.
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer


FRONTIER_OPTIMIZER_NAMES: Tuple[str, ...] = (
    "AdamW",
    "PolarExpress-Muon",
    "Cautious-Muon",
    "SOAP-Amort10",
    "PSGD-Kron",
    "ScheduleFree-Muon",
    "AdEMAMix",
    "Riemannian-Cayley-Stiefel",
    "Grokfast-OrthoGrad",
    "ASAM-Cautious",
)


# ---------------------------------------------------------------------------
# Shared Mathematical Primitives (Pure PyTorch, Numerically Fail-Closed)
# ---------------------------------------------------------------------------

_POLAR_EXPRESS_QUINTIC: Tuple[Tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


def _sanitize_grad(g: torch.Tensor) -> torch.Tensor:
    g32 = g.detach().to(torch.float32)
    if not torch.isfinite(g32).all():
        g32 = torch.nan_to_num(g32, nan=0.0, posinf=0.0, neginf=0.0)
    return g32


def polar_express_ns5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step Polar-Express / Newton-Schulz quintic spectral orthogonalization on 2D matrices."""
    assert g.ndim == 2, f"Expected 2D matrix, got shape={tuple(g.shape)}"
    x = g.to(torch.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    nrm = x.norm()
    if (not torch.isfinite(nrm)) or float(nrm) < eps:
        return torch.zeros_like(g, dtype=torch.float32)
    x = x / (1.02 * nrm + eps)
    n_steps = min(max(int(steps), 1), len(_POLAR_EXPRESS_QUINTIC))
    for i in range(n_steps):
        a, b, c = _POLAR_EXPRESS_QUINTIC[i]
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x


def polar_express_ns5_batched3d(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Vectorized batched 5-step Polar-Express / NS-5 across active 3D MoE expert slices `(E, m, n)`."""
    assert g.ndim == 3, f"Expected 3D tensor, got shape={tuple(g.shape)}"
    e_norms = g.detach().float().flatten(1).abs().amax(dim=1)
    active = torch.nonzero(e_norms > eps, as_tuple=False).squeeze(-1)
    out = torch.zeros_like(g, dtype=torch.float32)
    if active.numel() == 0:
        return out
    x = g[active].to(torch.float32)
    transposed = x.shape[1] > x.shape[2]
    if transposed:
        x = x.transpose(1, 2)
    nrm = x.flatten(1).norm(dim=1).view(-1, 1, 1).clamp_min(eps) * 1.02
    x = x / nrm
    n_steps = min(max(int(steps), 1), len(_POLAR_EXPRESS_QUINTIC))
    for i in range(n_steps):
        a, b, c = _POLAR_EXPRESS_QUINTIC[i]
        aa = torch.bmm(x, x.transpose(1, 2))
        bb = b * aa + c * torch.bmm(aa, aa)
        x = a * x + torch.bmm(bb, x)
    if transposed:
        x = x.transpose(1, 2)
    out[active] = x
    return out


def _muon_rms_scale(shape: Tuple[int, ...]) -> float:
    """Aspect-ratio RMS calibration matching AdamW effective elementwise step magnitude."""
    if len(shape) == 2:
        return 0.22 * math.sqrt(float(max(shape[0], shape[1])))
    if len(shape) == 3:
        return 0.22 * math.sqrt(float(max(shape[1], shape[2])))
    return 1.0


def _apply_cautious_mask(upd: torch.Tensor, grad: torch.Tensor, min_keep_frac: float = 0.08) -> Tuple[torch.Tensor, float]:
    """Cautious directional mask: zero coordinates where update disagrees in sign with gradient.

    Guarantees monotonic descent alignment `grad . upd >= 0` across steep barrier walls,
    rescaling surviving entries conservatively so average step energy is preserved.
    """
    agree = (upd * grad) > 0.0
    mask = agree.to(dtype=upd.dtype)
    keep_frac = float(mask.mean().item())
    denom = max(keep_frac, float(min_keep_frac))
    # Cap rescaling factor so sparse agreement never amplifies noise
    scale = min(1.0 / denom, 3.0)
    return upd * mask * scale, 1.0 - keep_frac


def cayley_retract_stiefel(w: torch.Tensor, g_euc: torch.Tensor, step_size: float, eps: float = 1e-7) -> torch.Tensor:
    """Exact Cayley retraction on SO(n) / Stiefel manifold St(m, n) with ZERO SVD!

    - For square `m == n` (e.g., `SO(3)` rotation matrices):
      Forms exact skew-symmetric generator `A = U W^T - W U^T`, solving
      `(I + (eta/2) A) W_new = (I - (eta/2) A) W`, which preserves `W^T W = I` and `det=+1`
      to floating-point precision (`< 1e-6`).
    - For rectangular `m > n` (or transposed `m < n`):
      Uses Wen-Yin Woodbury-Cayley `2n x 2n` linear solve preserving `W^T W = I_n` exactly.
    """
    w32 = w.to(torch.float32)
    g32 = g_euc.to(torch.float32)
    transposed = w32.shape[0] < w32.shape[1]
    if transposed:
        w32 = w32.T
        g32 = g32.T
    m, n = w32.shape
    eye_n = torch.eye(n, device=w32.device, dtype=torch.float32)

    # Tangent direction M = G - W * sym(W^T G) -> strictly satisfies W^T M + M^T W = 0
    wtg = w32.T @ g32
    sym = 0.5 * (wtg + wtg.T)
    m_tan = g32 - w32 @ sym
    tnorm = m_tan.norm()
    if (not torch.isfinite(tnorm)) or float(tnorm) < eps:
        out = w32
    elif m == n:
        # Exact SO(n) Cayley transform: skew-symmetric A = m_tan @ W^T - W @ m_tan^T
        # For tangent m_tan with W^T m_tan skew, A = m_tan @ W^T is already skew; symmetrize explicitly
        a_skew = 0.5 * (m_tan @ w32.T - w32 @ m_tan.T)
        # Bound spectral norm of (eta/2)*A for unconditional numerical stability
        a_norm = a_skew.norm().clamp_min(eps)
        eff_tau = min(0.5 * float(step_size), 0.45 / float(a_norm))
        lhs = eye_n + eff_tau * a_skew
        rhs = (eye_n - eff_tau * a_skew) @ w32
        out = torch.linalg.solve(lhs, rhs)
    else:
        # Wen-Yin Woodbury-Cayley retraction on rectangular St(m, n):
        # Skew A = U V^T with U = [m_proj, W], V = [W, -m_proj], where m_proj = (I - 0.5 W W^T) G
        m_proj = g32 - 0.5 * w32 @ (w32.T @ g32)
        pnorm = m_proj.norm().clamp_min(eps)
        eff_tau = min(0.5 * float(step_size), 0.40 / float(pnorm))
        u_mat = torch.cat([m_proj, w32], dim=1)       # (m, 2n)
        v_mat = torch.cat([w32, -m_proj], dim=1)      # (m, 2n)
        eye_2n = torch.eye(2 * n, device=w32.device, dtype=torch.float32)
        vtu = v_mat.T @ u_mat                         # (2n, 2n)
        vtw = v_mat.T @ w32                           # (2n, n)
        rhs = torch.linalg.solve(eye_2n + eff_tau * vtu, vtw)
        out = w32 - (2.0 * eff_tau) * (u_mat @ rhs)

    if transposed:
        out = out.T
    return out.to(w.dtype)


def project_to_stiefel_init(w: torch.Tensor) -> torch.Tensor:
    """Initialize a Stiefel/SO(n) parameter cleanly onto `W^T W = I` (with `det = +1` if square)."""
    w32 = w.detach().to(torch.float32)
    transposed = w32.shape[0] < w32.shape[1]
    if transposed:
        w32 = w32.T
    u, _, vh = torch.linalg.svd(w32, full_matrices=False)
    q = u @ vh
    if q.shape[0] == q.shape[1] and float(torch.linalg.det(q).item()) < 0.0:
        q[:, -1] = -q[:, -1]
    if transposed:
        q = q.T
    return q.to(w.dtype)


def wrap_torus_geodesic(theta: torch.Tensor) -> torch.Tensor:
    """Exact periodic geodesic wrap onto the flat torus `T^k = (-pi, pi]`."""
    return torch.atan2(torch.sin(theta), torch.cos(theta))


def _adamw_fallback_update(
    p: torch.Tensor,
    g32: torch.Tensor,
    st: Dict[str, Any],
    *,
    lr: float,
    beta1: float,
    beta2: float,
    wd: float,
    eps: float,
    cautious: bool = False,
) -> float:
    """Decoupled AdamW helper for 1D biases / LayerNorms / embeddings."""
    if "exp_avg" not in st:
        st["exp_avg"] = torch.zeros_like(g32)
    if "exp_avg_sq" not in st:
        st["exp_avg_sq"] = torch.zeros_like(g32)
    t = int(st["step"])
    m = st["exp_avg"]
    v = st["exp_avg_sq"]
    m.mul_(beta1).add_(g32, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(g32, g32, value=1.0 - beta2)
    bc1 = 1.0 - beta1 ** t
    bc2 = 1.0 - beta2 ** t
    upd = (m / bc1) / ((v / bc2).sqrt().add_(eps))
    masked_frac = 0.0
    if cautious:
        upd, masked_frac = _apply_cautious_mask(upd, g32)
    if wd > 0.0:
        p.data.mul_(1.0 - lr * wd)
    p.data.add_(upd.to(p.dtype), alpha=-lr)
    return masked_frac


def _is_matrix_param(p: torch.Tensor) -> bool:
    if bool(getattr(p, "is_embedding", False)):
        return False
    if p.ndim == 2 and min(p.shape) >= 2:
        return True
    if p.ndim == 3 and min(p.shape[1], p.shape[2]) >= 2:
        return True
    return False


# ---------------------------------------------------------------------------
# 2. PolarExpress-Muon Optimizer
# ---------------------------------------------------------------------------


class PolarExpressMuonOptimizer(Optimizer):
    """5-step Polar-Express / Newton-Schulz spectral orthogonalization optimizer."""

    optimizer_name = "PolarExpress-Muon"

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 2e-3,
        momentum: float = 0.92,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 1e-2,
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            ns_steps=int(ns_steps),
            betas=betas,
            weight_decay=float(weight_decay),
            eps=float(eps),
        )
        super().__init__(params, defaults)
        self.updates_executed = 0

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            mu = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            b1, b2 = group["betas"]
            wd = float(group["weight_decay"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g32 = _sanitize_grad(p.grad)
                st = self.state[p]
                st["step"] = int(st.get("step", 0)) + 1

                if _is_matrix_param(p):
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g32)
                    buf = st["momentum_buffer"]
                    buf.mul_(mu).add_(g32)
                    g_eff = g32 + mu * buf if nesterov else buf
                    scale = _muon_rms_scale(tuple(p.shape))
                    if p.ndim == 2:
                        orth = polar_express_ns5(g_eff, steps=ns_steps)
                    else:
                        orth = polar_express_ns5_batched3d(g_eff, steps=ns_steps)
                    if wd > 0.0:
                        p.data.mul_(1.0 - lr * wd)
                    p.data.add_(orth.to(p.dtype), alpha=-lr * scale)
                else:
                    _adamw_fallback_update(p, g32, st, lr=lr, beta1=b1, beta2=b2, wd=wd, eps=eps)
                self.updates_executed += 1
        return loss


# ---------------------------------------------------------------------------
# 3. Cautious-Muon Optimizer
# ---------------------------------------------------------------------------


class CautiousMuonOptimizer(Optimizer):
    """Cautious-Muon: Polar-Express NS-5 orthogonalization + sign-agreement directional mask
    `mask = (g * u > 0)` preventing momentum overshoot across steep steric/BARRIER/chirality walls!
    """

    optimizer_name = "Cautious-Muon"

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 2e-3,
        momentum: float = 0.92,
        nesterov: bool = True,
        ns_steps: int = 5,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 1e-2,
        eps: float = 1e-8,
        min_keep_frac: float = 0.10,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            ns_steps=int(ns_steps),
            betas=betas,
            weight_decay=float(weight_decay),
            eps=float(eps),
            min_keep_frac=float(min_keep_frac),
        )
        super().__init__(params, defaults)
        self.updates_executed = 0
        self.last_masked_frac = 0.0

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        masked_vals: List[float] = []
        for group in self.param_groups:
            lr = float(group["lr"])
            mu = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])
            b1, b2 = group["betas"]
            wd = float(group["weight_decay"])
            eps = float(group["eps"])
            min_kf = float(group["min_keep_frac"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g32 = _sanitize_grad(p.grad)
                st = self.state[p]
                st["step"] = int(st.get("step", 0)) + 1

                if _is_matrix_param(p):
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g32)
                    buf = st["momentum_buffer"]
                    buf.mul_(mu).add_(g32)
                    g_eff = g32 + mu * buf if nesterov else buf
                    scale = _muon_rms_scale(tuple(p.shape))
                    if p.ndim == 2:
                        orth = polar_express_ns5(g_eff, steps=ns_steps)
                    else:
                        orth = polar_express_ns5_batched3d(g_eff, steps=ns_steps)
                    # Cautious sign-agreement mask guarantees monotonic energy descent g . u >= 0
                    upd, mfrac = _apply_cautious_mask(orth, g32, min_keep_frac=min_kf)
                    masked_vals.append(mfrac)
                    if wd > 0.0:
                        p.data.mul_(1.0 - lr * wd)
                    p.data.add_(upd.to(p.dtype), alpha=-lr * scale)
                else:
                    mfrac = _adamw_fallback_update(
                        p, g32, st, lr=lr, beta1=b1, beta2=b2, wd=wd, eps=eps, cautious=True
                    )
                    masked_vals.append(mfrac)
                self.updates_executed += 1

        if masked_vals:
            self.last_masked_frac = float(sum(masked_vals) / len(masked_vals))
        return loss


# ---------------------------------------------------------------------------
# 4. SOAP-Amort10 Optimizer (Kronecker Eigenbasis Refreshed Every 10 Steps)
# ---------------------------------------------------------------------------


class SOAPAmort10Optimizer(Optimizer):
    """Kronecker-factored SOAP optimizer with eigenbasis refresh amortized every 10 steps."""

    optimizer_name = "SOAP-Amort10"

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 2e-3,
        betas: Tuple[float, float] = (0.9, 0.98),
        shampoo_beta: float = 0.94,
        precond_freq: int = 10,
        max_precond_dim: int = 128,
        weight_decay: float = 1e-2,
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            betas=betas,
            shampoo_beta=float(shampoo_beta),
            precond_freq=max(1, int(precond_freq)),
            max_precond_dim=max(8, int(max_precond_dim)),
            weight_decay=float(weight_decay),
            eps=float(eps),
        )
        super().__init__(params, defaults)
        self.eigenbasis_refreshes = 0
        self.updates_executed = 0

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            b1, b2 = group["betas"]
            sb = float(group["shampoo_beta"])
            pfreq = int(group["precond_freq"])
            max_d = int(group["max_precond_dim"])
            wd = float(group["weight_decay"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g32 = _sanitize_grad(p.grad)
                st = self.state[p]
                t = int(st.get("step", 0)) + 1
                st["step"] = t

                # For 3D MoE tensors, flatten (E, out, in) -> 2D block or fallback if too large
                is_2d = (p.ndim == 2) and (not bool(getattr(p, "is_embedding", False))) and (min(p.shape) >= 2)
                if not is_2d:
                    _adamw_fallback_update(p, g32, st, lr=lr, beta1=b1, beta2=b2, wd=wd, eps=eps)
                    self.updates_executed += 1
                    continue

                m_dim, n_dim = g32.shape
                use_l = m_dim <= max_d
                use_r = n_dim <= max_d
                if not use_l and not use_r:
                    _adamw_fallback_update(p, g32, st, lr=lr, beta1=b1, beta2=b2, wd=wd, eps=eps)
                    self.updates_executed += 1
                    continue

                if "exp_avg" not in st:
                    st["exp_avg"] = torch.zeros_like(g32)
                    st["exp_avg_sq_rot"] = torch.zeros_like(g32)
                    if use_l:
                        st["L"] = torch.eye(m_dim, device=g32.device, dtype=torch.float32) * 1e-4
                        st["QL"] = torch.eye(m_dim, device=g32.device, dtype=torch.float32)
                    if use_r:
                        st["R"] = torch.eye(n_dim, device=g32.device, dtype=torch.float32) * 1e-4
                        st["QR"] = torch.eye(n_dim, device=g32.device, dtype=torch.float32)

                m_buf = st["exp_avg"]
                v_rot = st["exp_avg_sq_rot"]
                m_buf.mul_(b1).add_(g32, alpha=1.0 - b1)

                refresh = (t == 1) or (t % pfreq == 0)
                if use_l:
                    st["L"].mul_(sb).add_(g32 @ g32.T, alpha=1.0 - sb)
                    if refresh:
                        lsym = 0.5 * (st["L"] + st["L"].T) + 1e-6 * torch.eye(m_dim, device=g32.device)
                        _, st["QL"] = torch.linalg.eigh(lsym)
                        self.eigenbasis_refreshes += 1
                if use_r:
                    st["R"].mul_(sb).add_(g32.T @ g32, alpha=1.0 - sb)
                    if refresh:
                        rsym = 0.5 * (st["R"] + st["R"].T) + 1e-6 * torch.eye(n_dim, device=g32.device)
                        _, st["QR"] = torch.linalg.eigh(rsym)
                        self.eigenbasis_refreshes += 1

                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                if use_l and use_r:
                    ql, qr = st["QL"], st["QR"]
                    g_rot = ql.T @ g32 @ qr
                    m_rot = ql.T @ m_buf @ qr
                    v_rot.mul_(b2).addcmul_(g_rot, g_rot, value=1.0 - b2)
                    u_rot = (m_rot / bc1) / ((v_rot / bc2).sqrt().add_(eps))
                    upd = ql @ u_rot @ qr.T
                elif use_l:
                    ql = st["QL"]
                    g_rot = ql.T @ g32
                    m_rot = ql.T @ m_buf
                    v_rot.mul_(b2).addcmul_(g_rot, g_rot, value=1.0 - b2)
                    u_rot = (m_rot / bc1) / ((v_rot / bc2).sqrt().add_(eps))
                    upd = ql @ u_rot
                else:
                    qr = st["QR"]
                    g_rot = g32 @ qr
                    m_rot = m_buf @ qr
                    v_rot.mul_(b2).addcmul_(g_rot, g_rot, value=1.0 - b2)
                    u_rot = (m_rot / bc1) / ((v_rot / bc2).sqrt().add_(eps))
                    upd = u_rot @ qr.T

                if wd > 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(upd.to(p.dtype), alpha=-lr)
                self.updates_executed += 1
        return loss


# ---------------------------------------------------------------------------
# 5. PSGD-Kron Optimizer (Lie-Group Kronecker Hessian/Curvature Whitening)
# ---------------------------------------------------------------------------


class PSGDKronOptimizer(Optimizer):
    """Preconditioned SGD with Lie-Group Kronecker Whitening (Xi-Lin Li PSGD-Kron).

    Maintains invertible Kronecker factors `Q_L`, `Q_R` updated purely via matrix-multiply
    Lie-algebra steps minimizing the whitening criterion `0.5 E[||Q_L G Q_R^T||_F^2] - log|det|`
    (ZERO eigendecompositions!). Ideal for ill-conditioned ill-conditioned/bilinear heads.
    """

    optimizer_name = "PSGD-Kron"

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 2e-3,
        momentum: float = 0.90,
        precond_lr: float = 0.08,
        precond_update_freq: int = 3,
        damping: float = 1e-3,
        max_precond_dim: int = 128,
        weight_decay: float = 1e-2,
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            precond_lr=float(precond_lr),
            precond_update_freq=max(1, int(precond_update_freq)),
            damping=float(damping),
            max_precond_dim=max(8, int(max_precond_dim)),
            weight_decay=float(weight_decay),
            eps=float(eps),
        )
        super().__init__(params, defaults)
        self.lie_updates = 0
        self.updates_executed = 0

    @staticmethod
    def _lie_update_factor(q: torch.Tensor, gram: torch.Tensor, target_scale: float, precond_lr: float) -> torch.Tensor:
        """Trust-region bounded Lie-group update: Q <- (I - eta * E / (||E||_F + 1)) Q."""
        d = q.shape[0]
        eye = torch.eye(d, device=q.device, dtype=torch.float32)
        err = gram - float(target_scale) * eye
        # Use upper-triangular Lie algebra for fast invertible triangular Q (det > 0 guaranteed)
        err_triu = torch.triu(err)
        enorm = err_triu.norm().clamp_min(1e-6)
        step = (precond_lr / (float(enorm) + 1.0)) * err_triu
        # Cap Frobenius norm <= 0.15 so I - step is strictly invertible and smooth
        snorm = float(step.norm().item())
        if snorm > 0.15:
            step = step * (0.15 / snorm)
        q_new = q - step @ q
        # Keep factor Frobenius norm in a well-conditioned band [0.1*sqrt(d), 25*sqrt(d)]
        qnorm = float(q_new.norm().item())
        ref = math.sqrt(float(d))
        if not math.isfinite(qnorm) or qnorm < 1e-5:
            return eye
        if qnorm > 25.0 * ref:
            q_new = q_new * (25.0 * ref / qnorm)
        elif qnorm < 0.05 * ref:
            q_new = q_new * (0.05 * ref / qnorm)
        return q_new

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            mu = float(group["momentum"])
            plr = float(group["precond_lr"])
            pfreq = int(group["precond_update_freq"])
            damp = float(group["damping"])
            max_d = int(group["max_precond_dim"])
            wd = float(group["weight_decay"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g32 = _sanitize_grad(p.grad)
                st = self.state[p]
                t = int(st.get("step", 0)) + 1
                st["step"] = t

                is_2d = (p.ndim == 2) and (not bool(getattr(p, "is_embedding", False))) and (min(p.shape) >= 2)
                if not is_2d:
                    _adamw_fallback_update(p, g32, st, lr=lr, beta1=mu, beta2=0.99, wd=wd, eps=eps)
                    self.updates_executed += 1
                    continue

                m_dim, n_dim = g32.shape
                use_l = m_dim <= max_d
                use_r = n_dim <= max_d
                if not use_l and not use_r:
                    _adamw_fallback_update(p, g32, st, lr=lr, beta1=mu, beta2=0.99, wd=wd, eps=eps)
                    self.updates_executed += 1
                    continue

                if "exp_avg" not in st:
                    st["exp_avg"] = torch.zeros_like(g32)
                    g_rms0 = float(g32.pow(2).mean().sqrt().item()) + damp
                    init_s = min(max(1.0 / math.sqrt(g_rms0), 0.25), 4.0)
                    if use_l:
                        st["QL"] = torch.eye(m_dim, device=g32.device, dtype=torch.float32) * (init_s if not use_r else math.sqrt(init_s))
                    if use_r:
                        st["QR"] = torch.eye(n_dim, device=g32.device, dtype=torch.float32) * (init_s if not use_l else math.sqrt(init_s))

                m_buf = st["exp_avg"]
                m_buf.mul_(mu).add_(g32, alpha=1.0 - mu)
                bc1 = 1.0 - mu ** t
                m_hat = m_buf / bc1

                # Damped curvature signal for Lie-group whitening
                if (t == 1) or (t % pfreq == 0):
                    g_damped = g32 + damp * torch.sign(g32 + 1e-12)
                    if use_l and use_r:
                        a = st["QL"] @ g_damped @ st["QR"].T
                        st["QL"] = self._lie_update_factor(st["QL"], a @ a.T, float(n_dim), plr)
                        st["QR"] = self._lie_update_factor(st["QR"], a.T @ a, float(m_dim), plr)
                    elif use_l:
                        a = st["QL"] @ g_damped
                        st["QL"] = self._lie_update_factor(st["QL"], a @ a.T, float(n_dim), plr)
                    else:
                        a = g_damped @ st["QR"].T
                        st["QR"] = self._lie_update_factor(st["QR"], a.T @ a, float(m_dim), plr)
                    self.lie_updates += 1

                # Apply symmetric positive-definite Kronecker preconditioner P = (QL^T QL) x (QR^T QR)
                if use_l and use_r:
                    ql, qr = st["QL"], st["QR"]
                    upd = ql.T @ (ql @ m_hat @ qr.T) @ qr
                elif use_l:
                    ql = st["QL"]
                    upd = ql.T @ (ql @ m_hat)
                else:
                    qr = st["QR"]
                    upd = (m_hat @ qr.T) @ qr

                # RMS trust-region cap matching AdamW step envelope (~1.0 RMS max)
                u_rms = float(upd.pow(2).mean().sqrt().item())
                if not math.isfinite(u_rms) or u_rms < eps:
                    continue
                if u_rms > 1.0:
                    upd = upd / u_rms

                if wd > 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(upd.to(p.dtype), alpha=-lr)
                self.updates_executed += 1
        return loss


# ---------------------------------------------------------------------------
# 6. ScheduleFree-Muon Optimizer (Primal-Dual Zero-Schedule + Muon NS-5)
# ---------------------------------------------------------------------------


class ScheduleFreeMuonOptimizer(Optimizer):
    """Schedule-Free Primal-Dual Interpolation (`z, x, y`) + Polar-Express Muon NS-5.

    Requires ZERO LR decay schedule even when total horizon `T` is unknown (ideal for
    continuous live `.READY` shard streaming). Call `eval_mode()` before validation to
    expose the Polyak-averaged iterate `x_t`, and `train_mode()` before resuming training!
    """

    optimizer_name = "ScheduleFree-Muon"

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 2.5e-3,
        beta: float = 0.88,
        beta2: float = 0.99,
        warmup_steps: int = 6,
        ns_steps: int = 5,
        weight_decay: float = 1e-2,
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            beta=float(beta),
            beta2=float(beta2),
            warmup_steps=max(1, int(warmup_steps)),
            ns_steps=int(ns_steps),
            weight_decay=float(weight_decay),
            eps=float(eps),
        )
        super().__init__(params, defaults)
        self._in_eval_mode = False
        self.updates_executed = 0

    @torch.no_grad()
    def eval_mode(self) -> None:
        """Swap active parameters `p` from training iterate `y_t` to averaged `x_t`."""
        if self._in_eval_mode:
            return
        for group in self.param_groups:
            beta = float(group["beta"])
            for p in group["params"]:
                st = self.state[p]
                if "z" in st:
                    # Recover x from y = (1 - beta) z + beta x -> x = (y - (1 - beta) z) / beta
                    y = p.data.detach().to(torch.float32).clone()
                    z = st["z"]
                    x = (y - (1.0 - beta) * z) / max(beta, 1e-6)
                    st["y_cache"] = y
                    p.data.copy_(x.to(p.dtype))
        self._in_eval_mode = True

    @torch.no_grad()
    def train_mode(self) -> None:
        """Restore training iterate `y_t` before computing training gradients."""
        if not self._in_eval_mode:
            return
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state[p]
                if "y_cache" in st:
                    p.data.copy_(st["y_cache"].to(p.dtype))
                    del st["y_cache"]
        self._in_eval_mode = False

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        if self._in_eval_mode:
            self.train_mode()
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["beta"])
            b2 = float(group["beta2"])
            warmup = int(group["warmup_steps"])
            ns_steps = int(group["ns_steps"])
            wd = float(group["weight_decay"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g32 = _sanitize_grad(p.grad)
                st = self.state[p]
                t = int(st.get("step", 0)) + 1
                st["step"] = t
                if "z" not in st:
                    st["z"] = p.data.detach().to(torch.float32).clone()
                    st["weight_sum"] = 0.0
                    st["exp_avg_sq"] = torch.zeros_like(g32)
                    st["momentum_buffer"] = torch.zeros_like(g32)

                sched = min(1.0, float(t) / float(warmup))
                gamma = lr * sched
                w_cur = gamma * gamma
                st["weight_sum"] = float(st["weight_sum"]) + w_cur
                ck = w_cur / max(st["weight_sum"], 1e-18)

                y = p.data.detach().to(torch.float32)
                z = st["z"]

                if _is_matrix_param(p):
                    # Light EMA before NS-5 stabilizes stochastic schedule-free steps
                    mb = st["momentum_buffer"]
                    mb.mul_(0.5).add_(g32, alpha=0.5)
                    scale = _muon_rms_scale(tuple(p.shape))
                    if p.ndim == 2:
                        upd = polar_express_ns5(mb, steps=ns_steps) * scale
                    else:
                        upd = polar_express_ns5_batched3d(mb, steps=ns_steps) * scale
                else:
                    v = st["exp_avg_sq"]
                    v.mul_(b2).addcmul_(g32, g32, value=1.0 - b2)
                    bc2 = 1.0 - b2 ** t
                    upd = g32 / ((v / bc2).sqrt().add_(eps))
                    st["momentum_buffer"].mul_(0.9).add_(g32, alpha=0.1)

                # Recover current x_t before updating z and interpolating y_{t+1}
                x = (y - (1.0 - beta) * z) / max(beta, 1e-6)
                if wd > 0.0:
                    z.add_(y, alpha=-gamma * wd)
                z.add_(upd, alpha=-gamma)
                x_new = (1.0 - ck) * x + ck * z
                y_new = (1.0 - beta) * z + beta * x_new
                p.data.copy_(y_new.to(p.dtype))
                self.updates_executed += 1
        return loss


# ---------------------------------------------------------------------------
# 7. AdEMAMix Optimizer (Dual Fast + Slow EMA Long-Horizon Momentum)
# ---------------------------------------------------------------------------


class AdEMAMixOptimizer(Optimizer):
    """AdEMAMix: Dual fast (`beta1=0.9`) + slow (`beta3=0.996`) EMA momentum retaining
    long-horizon gradient memory across noisy sparse imbalanced Kd & sparse MoE batches."""

    optimizer_name = "AdEMAMix"

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 2e-3,
        betas: Tuple[float, float, float] = (0.9, 0.999, 0.996),
        alpha: float = 4.0,
        t_alpha_beta3: int = 80,
        weight_decay: float = 1e-2,
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            betas=betas,
            alpha=float(alpha),
            t_alpha_beta3=max(1, int(t_alpha_beta3)),
            weight_decay=float(weight_decay),
            eps=float(eps),
        )
        super().__init__(params, defaults)
        self.updates_executed = 0

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            b1, b2, b3_target = group["betas"]
            alpha_target = float(group["alpha"])
            t_ramp = int(group["t_alpha_beta3"])
            wd = float(group["weight_decay"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g32 = _sanitize_grad(p.grad)
                st = self.state[p]
                t = int(st.get("step", 0)) + 1
                st["step"] = t
                if "exp_avg" not in st:
                    st["exp_avg"] = torch.zeros_like(g32)
                    st["exp_avg_slow"] = torch.zeros_like(g32)
                    st["exp_avg_sq"] = torch.zeros_like(g32)

                # Smooth AdEMAMix warmup of alpha(t) and beta3(t)
                frac = min(1.0, float(t) / float(t_ramp))
                alpha_t = alpha_target * frac
                # Log-linear interpolation between b1 and b3_target
                if frac >= 1.0:
                    b3_t = b3_target
                else:
                    log_b1 = math.log(max(b1, 1e-6))
                    log_b3 = math.log(max(b3_target, 1e-6))
                    b3_t = math.exp((1.0 - frac) * log_b1 + frac * log_b3)

                m1 = st["exp_avg"]
                m2 = st["exp_avg_slow"]
                v = st["exp_avg_sq"]

                m1.mul_(b1).add_(g32, alpha=1.0 - b1)
                m2.mul_(b3_t).add_(g32, alpha=1.0 - b3_t)
                v.mul_(b2).addcmul_(g32, g32, value=1.0 - b2)

                bc1 = 1.0 - b1 ** t
                bc2 = 1.0 - b2 ** t
                m_comb = (m1 / bc1) + alpha_t * m2
                denom = (v / bc2).sqrt().add_(eps)

                if wd > 0.0:
                    p.data.mul_(1.0 - lr * wd)
                p.data.add_(m_comb.div(denom).to(p.dtype), alpha=-lr)
                self.updates_executed += 1
        return loss


# ---------------------------------------------------------------------------
# 8. Riemannian-Cayley-Stiefel Optimizer
# ---------------------------------------------------------------------------


class RiemannianCayleySO3TorusOptimizer(Optimizer):
    """Exact Riemannian Cayley retraction on `SO(3)` / Stiefel frames (`W^T W = I`, ZERO SVD)
    + exact periodic geodesic wrap on the auxiliary `chi`-torus `T^4 = (-pi, pi]`.

    Parameter tags honored:
      - `p.is_stiefel = True` or `p.is_so3 = True`: exact Cayley retraction on St(m, n) / SO(n).
      - `p.is_torus = True`: periodic geodesic tangent momentum + `atan2(sin, cos)` wrap.
      - General 2D geometry weights: radial-damped tangent projection + curvature scaling.
    """

    optimizer_name = "Riemannian-Cayley-Stiefel"

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 2e-3,
        momentum: float = 0.90,
        betas: Tuple[float, float] = (0.9, 0.98),
        weight_decay: float = 5e-3,
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            betas=betas,
            weight_decay=float(weight_decay),
            eps=float(eps),
        )
        super().__init__(params, defaults)
        self.cayley_retractions = 0
        self.torus_wraps = 0
        self.updates_executed = 0

        # Ensure Stiefel / SO(3) parameters start strictly on manifold and torus angles in (-pi, pi]
        with torch.no_grad():
            for group in self.param_groups:
                for p in group["params"]:
                    if (bool(getattr(p, "is_stiefel", False)) or bool(getattr(p, "is_so3", False))) and p.ndim == 2:
                        p.data.copy_(project_to_stiefel_init(p.data))
                    elif bool(getattr(p, "is_torus", False)):
                        p.data.copy_(wrap_torus_geodesic(p.data))

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            mu = float(group["momentum"])
            b1, b2 = group["betas"]
            wd = float(group["weight_decay"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g32 = _sanitize_grad(p.grad)
                st = self.state[p]
                t = int(st.get("step", 0)) + 1
                st["step"] = t

                is_manifold_frame = (
                    (bool(getattr(p, "is_stiefel", False)) or bool(getattr(p, "is_so3", False)))
                    and p.ndim == 2
                    and min(p.shape) >= 2
                )
                is_torus = bool(getattr(p, "is_torus", False))

                if is_manifold_frame:
                    if "exp_avg" not in st:
                        st["exp_avg"] = torch.zeros_like(g32)
                        st["exp_avg_sq"] = torch.zeros_like(g32)
                    # Curvature-preconditioned tangent direction fed into exact Cayley retraction
                    m = st["exp_avg"]
                    v = st["exp_avg_sq"]
                    m.mul_(b1).add_(g32, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g32, g32, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** t
                    bc2 = 1.0 - b2 ** t
                    g_prec = (m / bc1) / ((v / bc2).sqrt().add_(eps))
                    p.data.copy_(cayley_retract_stiefel(p.data, g_prec, step_size=lr * 1.5))
                    self.cayley_retractions += 1
                    self.updates_executed += 1
                    continue

                if is_torus:
                    if "exp_avg" not in st:
                        st["exp_avg"] = torch.zeros_like(g32)
                        st["exp_avg_sq"] = torch.zeros_like(g32)
                    m = st["exp_avg"]
                    v = st["exp_avg_sq"]
                    m.mul_(b1).add_(g32, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g32, g32, value=1.0 - b2)
                    bc1 = 1.0 - b1 ** t
                    bc2 = 1.0 - b2 ** t
                    step_ang = ((m / bc1) / ((v / bc2).sqrt().add_(eps))).clamp(-3.0, 3.0)
                    # Periodic geodesic wrap on T^k: zero branch-cut discontinuity at +/-pi
                    theta_new = wrap_torus_geodesic(p.data.to(torch.float32) - (lr * 2.0) * step_ang)
                    p.data.copy_(theta_new.to(p.dtype))
                    self.torus_wraps += 1
                    self.updates_executed += 1
                    continue

                # General 2D weights: soft Riemannian column-frame tangent damping + AdamW
                if p.ndim == 2 and min(p.shape) >= 2 and not bool(getattr(p, "is_embedding", False)):
                    w32 = p.data.to(torch.float32)
                    col_n = torch.linalg.vector_norm(w32, dim=0, keepdim=True).clamp_min(1e-6)
                    u = w32 / col_n
                    radial = (u * g32).sum(dim=0, keepdim=True) * u
                    g_riem = g32 - 0.5 * radial
                    _adamw_fallback_update(p, g_riem, st, lr=lr, beta1=b1, beta2=b2, wd=wd, eps=eps)
                else:
                    _adamw_fallback_update(p, g32, st, lr=lr, beta1=b1, beta2=b2, wd=wd, eps=eps)
                self.updates_executed += 1
        return loss


# ---------------------------------------------------------------------------
# 9. Grokfast-OrthoGrad Optimizer (Low-Pass EMA + Radial Orthogonalization)
# ---------------------------------------------------------------------------


class GrokfastOrthoGradOptimizer(Optimizer):
    """Grokfast-EMA + OrthoGrad: amplifies slow generalizing gradient components via a
    low-pass EMA filter (`g_gf = g + lam * ema`) and projects out the radial component
    parallel to current weights (`g_perp = g_gf - (<g_gf, w>/||w||^2) w`) to accelerate
    OOD generalization / grokking without weight-norm inflation."""

    optimizer_name = "Grokfast-OrthoGrad"

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 2e-3,
        gf_alpha: float = 0.95,
        gf_lambda: float = 1.5,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 1e-2,
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            gf_alpha=float(gf_alpha),
            gf_lambda=float(gf_lambda),
            betas=betas,
            weight_decay=float(weight_decay),
            eps=float(eps),
        )
        super().__init__(params, defaults)
        self.updates_executed = 0

    @staticmethod
    def _orthograd_project(w: torch.Tensor, g: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        """Remove radial component along `w` while preserving gradient L2 norm."""
        w_flat = w.reshape(-1)
        g_flat = g.reshape(-1)
        w_norm2 = torch.dot(w_flat, w_flat)
        g_norm = g_flat.norm()
        if float(w_norm2) < eps or float(g_norm) < eps:
            return g
        proj = torch.dot(w_flat, g_flat) / (w_norm2 + eps)
        g_perp = g_flat - proj * w_flat
        gp_norm = g_perp.norm()
        if float(gp_norm) < eps:
            return g
        g_perp = g_perp * (g_norm / (gp_norm + eps))
        return g_perp.reshape_as(g)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            gf_a = float(group["gf_alpha"])
            gf_l = float(group["gf_lambda"])
            b1, b2 = group["betas"]
            wd = float(group["weight_decay"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g32 = _sanitize_grad(p.grad)
                st = self.state[p]
                t = int(st.get("step", 0)) + 1
                st["step"] = t

                if "gf_ema" not in st:
                    st["gf_ema"] = g32.clone()
                else:
                    st["gf_ema"].mul_(gf_a).add_(g32, alpha=1.0 - gf_a)

                # Grokfast low-pass amplification of slow generalizing direction
                g_gf = g32 + gf_l * st["gf_ema"]
                # OrthoGrad radial projection (eliminates softmax-logit / weight-norm blowup)
                if p.ndim >= 2 and p.numel() >= 4:
                    g_eff = self._orthograd_project(p.data.to(torch.float32), g_gf)
                else:
                    g_eff = g_gf

                _adamw_fallback_update(p, g_eff, st, lr=lr, beta1=b1, beta2=b2, wd=wd, eps=eps)
                self.updates_executed += 1
        return loss


# ---------------------------------------------------------------------------
# 10. ASAM-Cautious Optimizer (Adaptive Scale-Invariant SAM + Cautious Mask)
# ---------------------------------------------------------------------------


class ASAMCautiousOptimizer(Optimizer):
    """Adaptive Scale-Invariant Sharpness-Aware Minimization (ASAM) + Cautious Masking.

    Finds flat, scale-invariant loss basins (`min_w max_{||T_w^{-1} e|| <= rho} L(w + e)`)
    for unseen-context OOD generalization. When called with `closure`, executes exact
    two-pass adversarial ascent + cautious descent; when called without `closure`, uses a
    curvature-extrapolated sharpness surrogate so drop-in single-step callers remain safe.
    """

    optimizer_name = "ASAM-Cautious"

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 2e-3,
        rho: float = 0.05,
        eta: float = 0.01,
        betas: Tuple[float, float] = (0.9, 0.99),
        weight_decay: float = 1e-2,
        eps: float = 1e-8,
    ) -> None:
        defaults = dict(
            lr=float(lr),
            rho=float(rho),
            eta=float(eta),
            betas=betas,
            weight_decay=float(weight_decay),
            eps=float(eps),
        )
        super().__init__(params, defaults)
        self.sam_two_pass_steps = 0
        self.updates_executed = 0

    def _compute_asam_norm(self, eta: float) -> torch.Tensor:
        sq_terms: List[torch.Tensor] = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g32 = _sanitize_grad(p.grad)
                tw = p.data.detach().to(torch.float32).abs() + eta
                sq_terms.append((tw * g32).pow(2).sum())
        if not sq_terms:
            return torch.tensor(1.0)
        return torch.stack(sq_terms).sum().sqrt().clamp_min(1e-12)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], torch.Tensor]] = None):
        rho = float(self.param_groups[0]["rho"]) if self.param_groups else 0.05
        eta = float(self.param_groups[0]["eta"]) if self.param_groups else 0.01

        loss = None
        if closure is not None:
            # Exact two-pass ASAM ascent -> recompute grad at w + e(w) -> restore w -> cautious step
            gnorm = self._compute_asam_norm(eta)
            scale = rho / gnorm
            e_map: Dict[int, torch.Tensor] = {}
            for group in self.param_groups:
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g32 = _sanitize_grad(p.grad)
                    tw = p.data.detach().to(torch.float32).abs() + eta
                    e_w = (tw * tw) * g32 * scale
                    # Safety clamp to prevent exploding ascent perturbation
                    e_norm = float(e_w.norm().item())
                    p_norm = float(p.data.detach().to(torch.float32).norm().item()) + 1.0
                    if e_norm > 0.25 * p_norm:
                        e_w = e_w * (0.25 * p_norm / max(e_norm, 1e-12))
                    e_map[id(p)] = e_w
                    p.data.add_(e_w.to(p.dtype))

            # Clear grads and evaluate closure at adversarial point w + e(w)
            self.zero_grad(set_to_none=True)
            with torch.enable_grad():
                loss = closure()

            # Restore exact original weights before taking cautious descent step with adv grad
            for group in self.param_groups:
                for p in group["params"]:
                    e_w = e_map.get(id(p))
                    if e_w is not None:
                        p.data.sub_(e_w.to(p.dtype))
            self.sam_two_pass_steps += 1

        for group in self.param_groups:
            lr = float(group["lr"])
            b1, b2 = group["betas"]
            wd = float(group["weight_decay"])
            eps = float(group["eps"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                g32 = _sanitize_grad(p.grad)
                st = self.state[p]
                st["step"] = int(st.get("step", 0)) + 1

                if closure is None:
                    # Single-step sharpness proxy: penalize high-curvature gradient diff (g - g_prev)
                    g_prev = st.get("prev_grad")
                    if g_prev is not None:
                        g_sharp = g32 + 0.15 * (g32 - g_prev)
                    else:
                        g_sharp = g32
                    st["prev_grad"] = g32.clone()
                    _adamw_fallback_update(
                        p, g_sharp, st, lr=lr, beta1=b1, beta2=b2, wd=wd, eps=eps, cautious=True
                    )
                else:
                    _adamw_fallback_update(
                        p, g32, st, lr=lr, beta1=b1, beta2=b2, wd=wd, eps=eps, cautious=True
                    )
                self.updates_executed += 1
        return loss


# ---------------------------------------------------------------------------
# Factory & Spectral BBP Diagnostics
# ---------------------------------------------------------------------------


def build_frontier_optimizer(
    opt_name: str,
    params_or_model: Any,
    *,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
    **kwargs: Any,
) -> Optimizer:
    """Instantiate any of the 10 frontier optimizers cleanly by canonical name."""
    params = params_or_model.parameters() if isinstance(params_or_model, nn.Module) else params_or_model
    name = str(opt_name)
    if name == "AdamW":
        from blackwell_async_ring_and_optimizer_lane.zero_adamw_foreach_optimizer_lane import (
            ForeachCautiousAdEMAMix1D,
        )
        return ForeachCautiousAdEMAMix1D(
            params, lr=lr, weight_decay=weight_decay, betas=kwargs.get("betas", (0.9, 0.99))
        )
    if name == "PolarExpress-Muon":
        return PolarExpressMuonOptimizer(params, lr=lr, weight_decay=weight_decay, **kwargs)
    if name == "Cautious-Muon":
        return CautiousMuonOptimizer(params, lr=lr, weight_decay=weight_decay, **kwargs)
    if name == "SOAP-Amort10":
        return SOAPAmort10Optimizer(params, lr=lr, weight_decay=weight_decay, precond_freq=kwargs.pop("precond_freq", 10), **kwargs)
    if name == "PSGD-Kron":
        return PSGDKronOptimizer(params, lr=lr, weight_decay=weight_decay, **kwargs)
    if name == "ScheduleFree-Muon":
        return ScheduleFreeMuonOptimizer(params, lr=lr, weight_decay=weight_decay, **kwargs)
    if name == "AdEMAMix":
        return AdEMAMixOptimizer(params, lr=lr, weight_decay=weight_decay, **kwargs)
    if name == "Riemannian-Cayley-Stiefel":
        return RiemannianCayleySO3TorusOptimizer(params, lr=lr, weight_decay=weight_decay, **kwargs)
    if name == "Grokfast-OrthoGrad":
        return GrokfastOrthoGradOptimizer(params, lr=lr, weight_decay=weight_decay, **kwargs)
    if name == "ASAM-Cautious":
        return ASAMCautiousOptimizer(params, lr=lr, weight_decay=weight_decay, **kwargs)
    raise ValueError(f"Unknown frontier optimizer: {opt_name!r}. Valid: {FRONTIER_OPTIMIZER_NAMES}")


@torch.no_grad()
def measure_qkv_bbp_spectral_metrics(model: nn.Module) -> Dict[str, float]:
    """Measure exact Marchenko-Pastur BBP spike ratio (`sigma_1 / MP_edge`), condition number
    `kappa = sigma_1 / sigma_min` over QKV/attention projection matrices (falling back to
    hidden 2D matrices if none are named `qkv`/`o_proj`/`cross_`), and Stiefel orthogonality
    error `||W^T W - I||_F`."""
    qkv_kappas: List[float] = []
    qkv_bbp: List[float] = []
    all_kappas: List[float] = []
    all_bbp: List[float] = []
    stiefel_errs: List[float] = []

    for name, p in model.named_parameters():
        if p.ndim != 2 or min(p.shape) < 2:
            continue
        w32 = p.detach().to(torch.float32)
        if bool(getattr(p, "is_stiefel", False)) or bool(getattr(p, "is_so3", False)):
            gram = w32.T @ w32 if w32.shape[0] >= w32.shape[1] else w32 @ w32.T
            eye = torch.eye(gram.shape[0], device=gram.device, dtype=torch.float32)
            stiefel_errs.append(float((gram - eye).norm().item()))
            continue
        if bool(getattr(p, "is_embedding", False)) or min(p.shape) < 4:
            continue
        sv = torch.linalg.svdvals(w32)
        if sv.numel() < 4:
            continue
        s_max = float(sv[0].item())
        s_min = max(float(sv[-1].item()), 1e-6)
        s_med = max(float(sv.median().item()), 1e-6)
        q_ar = float(min(w32.shape)) / float(max(w32.shape))
        mp_edge = s_med * (1.0 + math.sqrt(q_ar))
        kap = min(s_max / s_min, 1e6)
        bbp = s_max / max(mp_edge, 1e-6)
        all_kappas.append(kap)
        all_bbp.append(bbp)
        lname = name.lower()
        if any(tok in lname for tok in ("qkv", "o_proj", "cross_q", "cross_kv", "attn")):
            qkv_kappas.append(kap)
            qkv_bbp.append(bbp)

    kappas = qkv_kappas if qkv_kappas else all_kappas
    bbp_ratios = qkv_bbp if qkv_bbp else all_bbp
    return {
        "qkv_kappa_mean": float(sum(kappas) / len(kappas)) if kappas else 1.0,
        "qkv_kappa_max": float(max(kappas)) if kappas else 1.0,
        "qkv_bbp_ratio_mean": float(sum(bbp_ratios) / len(bbp_ratios)) if bbp_ratios else 1.0,
        "stiefel_ortho_err_max": float(max(stiefel_errs)) if stiefel_errs else 0.0,
    }


# ---------------------------------------------------------------------------
# Momentum Extraction / Injection Helpers (Zero-Discontinuity Hot-Swap)
# ---------------------------------------------------------------------------


def _extract_canonical_momentum(opt: Optimizer, p: nn.Parameter) -> Optional[torch.Tensor]:
    """Extract canonical FP32 first-moment velocity tensor from ANY of the 10 optimizers."""
    st = opt.state.get(p)
    if not st:
        return None
    for key in ("exp_avg", "momentum_buffer", "gf_ema"):
        val = st.get(key)
        if isinstance(val, torch.Tensor) and val.shape == p.shape:
            return val.detach().to(torch.float32).clone()
    return None


def _extract_canonical_second_moment(opt: Optimizer, p: nn.Parameter) -> Optional[torch.Tensor]:
    st = opt.state.get(p)
    if not st:
        return None
    for key in ("exp_avg_sq", "exp_avg_sq_rot"):
        val = st.get(key)
        if isinstance(val, torch.Tensor) and val.shape == p.shape:
            return val.detach().to(torch.float32).clone()
    return None


def _inject_canonical_momentum(
    opt: Optimizer,
    p: nn.Parameter,
    mom: Optional[torch.Tensor],
    sec: Optional[torch.Tensor] = None,
    prev_step: int = 1,
) -> bool:
    """Seed the newly swapped optimizer's state for parameter `p` with transferred momentum."""
    if mom is None:
        return False
    st = opt.state[p]
    m32 = mom.to(device=p.device, dtype=torch.float32).clone()
    st["step"] = max(1, int(prev_step))

    if isinstance(opt, (PolarExpressMuonOptimizer, CautiousMuonOptimizer)):
        if _is_matrix_param(p):
            st["momentum_buffer"] = m32
        else:
            st["exp_avg"] = m32
            st["exp_avg_sq"] = (
                sec.to(device=p.device, dtype=torch.float32).clone()
                if sec is not None
                else m32.pow(2).clamp_min(1e-8)
            )
        return True

    if isinstance(opt, ScheduleFreeMuonOptimizer):
        st["z"] = p.data.detach().to(torch.float32).clone()
        st["weight_sum"] = 0.0
        st["momentum_buffer"] = m32
        st["exp_avg_sq"] = (
            sec.to(device=p.device, dtype=torch.float32).clone()
            if sec is not None
            else m32.pow(2).clamp_min(1e-8)
        )
        return True

    if isinstance(opt, AdEMAMixOptimizer):
        st["exp_avg"] = m32
        st["exp_avg_slow"] = m32.clone()
        st["exp_avg_sq"] = (
            sec.to(device=p.device, dtype=torch.float32).clone()
            if sec is not None
            else m32.pow(2).clamp_min(1e-8)
        )
        return True

    if isinstance(opt, GrokfastOrthoGradOptimizer):
        st["gf_ema"] = m32.clone()
        st["exp_avg"] = m32
        st["exp_avg_sq"] = (
            sec.to(device=p.device, dtype=torch.float32).clone()
            if sec is not None
            else m32.pow(2).clamp_min(1e-8)
        )
        return True

    if isinstance(opt, SOAPAmort10Optimizer):
        st["exp_avg"] = m32
        sec_init = (
            sec.to(device=p.device, dtype=torch.float32).clone()
            if sec is not None
            else m32.pow(2).clamp_min(1e-8)
        )
        if p.ndim == 2 and not bool(getattr(p, "is_embedding", False)) and min(p.shape) >= 2:
            st["exp_avg_sq_rot"] = sec_init
            max_d = int(opt.defaults.get("max_precond_dim", 128))
            if p.shape[0] <= max_d:
                st["L"] = torch.eye(p.shape[0], device=p.device, dtype=torch.float32) * 1e-4
                st["QL"] = torch.eye(p.shape[0], device=p.device, dtype=torch.float32)
            if p.shape[1] <= max_d:
                st["R"] = torch.eye(p.shape[1], device=p.device, dtype=torch.float32) * 1e-4
                st["QR"] = torch.eye(p.shape[1], device=p.device, dtype=torch.float32)
        else:
            st["exp_avg_sq"] = sec_init
        return True

    if isinstance(opt, PSGDKronOptimizer):
        st["exp_avg"] = m32
        if p.ndim == 2 and not bool(getattr(p, "is_embedding", False)) and min(p.shape) >= 2:
            max_d = int(opt.defaults.get("max_precond_dim", 128))
            if p.shape[0] <= max_d:
                st["QL"] = torch.eye(p.shape[0], device=p.device, dtype=torch.float32)
            if p.shape[1] <= max_d:
                st["QR"] = torch.eye(p.shape[1], device=p.device, dtype=torch.float32)
        else:
            st["exp_avg_sq"] = (
                sec.to(device=p.device, dtype=torch.float32).clone()
                if sec is not None
                else m32.pow(2).clamp_min(1e-8)
            )
        return True

    # AdamW, Riemannian-Cayley-Stiefel, ASAM-Cautious
    st["exp_avg"] = m32
    st["exp_avg_sq"] = (
        sec.to(device=p.device, dtype=torch.float32).clone()
        if sec is not None
        else m32.pow(2).clamp_min(1e-8)
    )
    if isinstance(opt, torch.optim.AdamW):
        st["step"] = torch.tensor(float(max(1, int(prev_step))), dtype=torch.float32)
    return True


# ---------------------------------------------------------------------------
# 11. PerHeadOptimalOptimizerRouterNextGen (Empirically-Routed Per-Head Hybrid)
# ---------------------------------------------------------------------------


class PerHeadOptimalOptimizerRouterNextGen:
    """11th Verification Arm & Live Hot-Rewire Per-Head Optimizer Router.

    Routes each named parameter/head group to its empirically optimal optimizer from the
    10-optimizer frontier zoo, supporting:
      - Exact per-head LR multipliers + global `set_lr_scale(scale)`
      - `apply_hot_rewired_lr_mults(..., pin_user_override=True)` with strict
        `user_pinned_lr_groups` protection (automatic LR tuning NEVER overwrites pinned groups!)
      - `hot_swap_head_optimizer(head_group, new_opt_name, ...)` with exact momentum transfer
        and zero NaN discontinuity!
      - Seamless `eval_mode()` / `train_mode()` forwarding for `ScheduleFree-Muon` groups
        and optional closure forwarding for `ASAM-Cautious` groups!
    """

    def __init__(
        self,
        group_params: Mapping[str, Sequence[nn.Parameter]],
        group_optimizer_map: Mapping[str, str],
        *,
        group_lrs: Optional[Mapping[str, float]] = None,
        default_lr: float = 2e-3,
        weight_decay: float = 1e-2,
        group_weight_decays: Optional[Mapping[str, float]] = None,
        group_opt_kwargs: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> None:
        self.group_params: Dict[str, List[nn.Parameter]] = {
            g: [p for p in plist if p.requires_grad]
            for g, plist in group_params.items()
            if any(p.requires_grad for p in plist)
        }
        self.group_optimizer_names: Dict[str, str] = {}
        self.group_optimizers: Dict[str, Optimizer] = {}
        self.base_head_lrs: Dict[str, float] = {}
        self.head_lr_mults: Dict[str, float] = {}
        self.group_weight_decays: Dict[str, float] = {}
        self.user_pinned_lr_groups: Set[str] = set()
        self.lr_scale: float = 1.0
        self.hot_swap_history: List[Dict[str, Any]] = []
        self._prev_losses: Optional[Dict[str, float]] = None

        for gname, plist in self.group_params.items():
            opt_name = str(group_optimizer_map.get(gname, "PolarExpress-Muon"))
            lr_g = float((group_lrs or {}).get(gname, default_lr))
            wd_g = float((group_weight_decays or {}).get(gname, 0.0 if "emb" in gname or "norm" in gname else weight_decay))
            kw = dict((group_opt_kwargs or {}).get(gname, {}))
            self.group_optimizer_names[gname] = opt_name
            self.base_head_lrs[gname] = lr_g
            self.head_lr_mults[gname] = 1.0
            self.group_weight_decays[gname] = wd_g
            self.group_optimizers[gname] = build_frontier_optimizer(
                opt_name, plist, lr=lr_g, weight_decay=wd_g, **kw
            )

        self.group_param_counts: Dict[str, int] = {
            g: sum(int(p.numel()) for p in plist) for g, plist in self.group_params.items()
        }
        self._all_params: List[nn.Parameter] = [p for plist in self.group_params.values() for p in plist]

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.group_optimizers.values():
            opt.zero_grad(set_to_none=set_to_none)

    def eval_mode(self) -> None:
        for opt in self.group_optimizers.values():
            if hasattr(opt, "eval_mode"):
                opt.eval_mode()

    def train_mode(self) -> None:
        for opt in self.group_optimizers.values():
            if hasattr(opt, "train_mode"):
                opt.train_mode()

    def set_lr_scale(self, scale: float) -> None:
        self.lr_scale = float(scale)
        for gname, opt in self.group_optimizers.items():
            eff_lr = self.base_head_lrs[gname] * self.head_lr_mults[gname] * self.lr_scale
            for pg in opt.param_groups:
                pg["lr"] = eff_lr

    def apply_hot_rewired_lr_mults(
        self,
        mults: Mapping[str, float],
        *,
        pin_user_override: bool = True,
    ) -> Dict[str, float]:
        """Apply hot-rewired per-head LR multipliers and optionally pin them against auto-tuning."""
        applied: Dict[str, float] = {}
        for gname, mult in mults.items():
            val = float(mult)
            if gname in self.head_lr_mults and math.isfinite(val) and val > 0.0:
                self.head_lr_mults[gname] = val
                if pin_user_override:
                    self.user_pinned_lr_groups.add(gname)
                applied[gname] = val
        self.set_lr_scale(self.lr_scale)
        return applied

    def adapt_head_lrs_online(
        self,
        avg_comp: Mapping[str, float],
        grad_norm: float,
    ) -> Dict[str, float]:
        """Bounded online per-head LR adjustment strictly skipping all `user_pinned_lr_groups`."""
        def _maybe_set(gname: str, new_val: float) -> None:
            if gname in self.head_lr_mults and gname not in self.user_pinned_lr_groups:
                self.head_lr_mults[gname] = float(new_val)

        if grad_norm > 12.0:
            for g in ("geometry_se3_jacobian_safe", "geometry_se3_frames", "physics_barriers_head", "physics_NextGen_head"):
                if g in self.head_lr_mults:
                    _maybe_set(g, max(0.55, self.head_lr_mults[g] * 0.92))
        elif grad_norm < 5.0:
            for g in ("geometry_se3_jacobian_safe", "geometry_se3_frames"):
                if g in self.head_lr_mults:
                    _maybe_set(g, min(1.25, self.head_lr_mults[g] * 1.03))

        if self._prev_losses is not None:
            if avg_comp.get("l_kd", 0.0) >= self._prev_losses.get("l_kd", 0.0) - 0.005:
                for g in ("thermo_kd_head", "thermo_confidence_pcgrad_safe"):
                    if g in self.head_lr_mults:
                        _maybe_set(g, min(1.35, self.head_lr_mults[g] * 1.03))

        self._prev_losses = {k: float(v) for k, v in avg_comp.items()}
        self.set_lr_scale(self.lr_scale)
        return dict(self.head_lr_mults)

    def current_per_head_lrs(self) -> Dict[str, float]:
        return {
            g: round(float(opt.param_groups[0]["lr"]), 8)
            for g, opt in self.group_optimizers.items()
            if opt.param_groups
        }

    @torch.no_grad()
    def hot_swap_head_optimizer(
        self,
        head_group: str,
        new_opt_name: str,
        *,
        lr: Optional[float] = None,
        transfer_momentum: bool = True,
        pin_lr: bool = False,
        opt_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Atomically swap the optimizer for `head_group` mid-training with momentum transfer."""
        if head_group not in self.group_optimizers:
            raise KeyError(f"Unknown head_group {head_group!r}. Active groups: {sorted(self.group_optimizers)}")
        if new_opt_name not in FRONTIER_OPTIMIZER_NAMES:
            raise ValueError(f"Unknown optimizer {new_opt_name!r}. Valid: {FRONTIER_OPTIMIZER_NAMES}")

        old_opt = self.group_optimizers[head_group]
        old_name = self.group_optimizer_names[head_group]
        if hasattr(old_opt, "train_mode"):
            old_opt.train_mode()

        plist = self.group_params[head_group]
        saved_mom: Dict[int, Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int]] = {}
        transferred_params = 0
        cos_sims: List[float] = []

        if transfer_momentum:
            for p in plist:
                st_old = old_opt.state.get(p, {})
                raw_step = st_old.get("step", 1)
                prev_step = int(raw_step.item()) if isinstance(raw_step, torch.Tensor) else int(raw_step)
                mom = _extract_canonical_momentum(old_opt, p)
                sec = _extract_canonical_second_moment(old_opt, p)
                saved_mom[id(p)] = (mom, sec, max(1, prev_step))

        if lr is not None and math.isfinite(float(lr)) and float(lr) > 0.0:
            self.base_head_lrs[head_group] = float(lr)
            if pin_lr:
                self.user_pinned_lr_groups.add(head_group)

        eff_lr = self.base_head_lrs[head_group] * self.head_lr_mults[head_group] * self.lr_scale
        wd_g = self.group_weight_decays[head_group]
        new_opt = build_frontier_optimizer(
            new_opt_name,
            plist,
            lr=eff_lr,
            weight_decay=wd_g,
            **dict(opt_kwargs or {}),
        )

        if transfer_momentum:
            for p in plist:
                mom, sec, prev_step = saved_mom[id(p)]
                if _inject_canonical_momentum(new_opt, p, mom, sec=sec, prev_step=prev_step):
                    transferred_params += 1
                    new_mom = _extract_canonical_momentum(new_opt, p)
                    if mom is not None and new_mom is not None:
                        denom = float(mom.norm().item() * new_mom.norm().item())
                        if denom > 1e-12:
                            cos_sims.append(float((mom * new_mom).sum().item() / denom))

        self.group_optimizers[head_group] = new_opt
        self.group_optimizer_names[head_group] = new_opt_name

        rec = {
            "head_group": head_group,
            "old_optimizer": old_name,
            "new_optimizer": new_opt_name,
            "effective_lr": round(eff_lr, 8),
            "transfer_momentum": bool(transfer_momentum),
            "transferred_params": transferred_params,
            "total_group_params": len(plist),
            "momentum_transfer_cosine_mean": round(sum(cos_sims) / len(cos_sims), 6) if cos_sims else 1.0,
            "user_pinned_lr": head_group in self.user_pinned_lr_groups,
        }
        self.hot_swap_history.append(rec)
        return rec

    @torch.no_grad()
    def per_head_grad_norms(self) -> Tuple[Dict[str, float], int]:
        norms: Dict[str, float] = {}
        dead_heads = 0
        for gname, plist in self.group_params.items():
            sq = sum(
                float(p.grad.detach().float().pow(2).sum().item())
                for p in plist
                if p.grad is not None
            )
            gn = math.sqrt(max(sq, 0.0))
            norms[gname] = round(gn, 6)
            if plist and gn < 1e-8:
                dead_heads += 1
        return norms, dead_heads

    @torch.no_grad()
    def step(
        self,
        closure: Optional[Callable[[], torch.Tensor]] = None,
        group_closures: Optional[Mapping[str, Callable[[], torch.Tensor]]] = None,
    ):
        """Step all routed head optimizers cleanly.

        - Non-ASAM groups step immediately in one pass.
        - ASAM-Cautious groups with a head-local closure in `group_closures` run exact
          2-pass ascent strictly on their own head (avoiding redundant full-model recompute!).
        - Any remaining ASAM-Cautious groups sharing a global `closure` are batched into
          at most ONE single global closure pass (never `k` redundant passes!).
        """
        loss = None
        global_sam_groups: List[Tuple[str, ASAMCautiousOptimizer]] = []

        for gname, opt in self.group_optimizers.items():
            if isinstance(opt, ASAMCautiousOptimizer):
                if group_closures is not None and gname in group_closures:
                    loss = opt.step(group_closures[gname])
                elif closure is not None:
                    global_sam_groups.append((gname, opt))
                else:
                    opt.step(None)
            else:
                opt.step()

        if global_sam_groups and closure is not None:
            # Batched single-closure ASAM ascent across all global-closure ASAM groups simultaneously
            saved_e: List[Tuple[ASAMCautiousOptimizer, Dict[int, torch.Tensor]]] = []
            for _, sam_opt in global_sam_groups:
                rho = float(sam_opt.param_groups[0]["rho"]) if sam_opt.param_groups else 0.05
                eta = float(sam_opt.param_groups[0]["eta"]) if sam_opt.param_groups else 0.01
                gnorm = sam_opt._compute_asam_norm(eta)
                scale = rho / gnorm
                e_map: Dict[int, torch.Tensor] = {}
                for pg in sam_opt.param_groups:
                    for p in pg["params"]:
                        if p.grad is None:
                            continue
                        g32 = _sanitize_grad(p.grad)
                        tw = p.data.detach().to(torch.float32).abs() + eta
                        e_w = (tw * tw) * g32 * scale
                        e_norm = float(e_w.norm().item())
                        p_norm = float(p.data.detach().to(torch.float32).norm().item()) + 1.0
                        if e_norm > 0.25 * p_norm:
                            e_w = e_w * (0.25 * p_norm / max(e_norm, 1e-12))
                        e_map[id(p)] = e_w
                        p.data.add_(e_w.to(p.dtype))
                saved_e.append((sam_opt, e_map))
                sam_opt.zero_grad(set_to_none=True)

            with torch.enable_grad():
                loss = closure()

            for sam_opt, e_map in saved_e:
                for pg in sam_opt.param_groups:
                    for p in pg["params"]:
                        e_w = e_map.get(id(p))
                        if e_w is not None:
                            p.data.sub_(e_w.to(p.dtype))
                sam_opt.sam_two_pass_steps += 1
                # Apply cautious descent using the freshly recomputed adversarial gradients
                for pg in sam_opt.param_groups:
                    lr = float(pg["lr"])
                    b1, b2 = pg["betas"]
                    wd = float(pg["weight_decay"])
                    eps = float(pg["eps"])
                    for p in pg["params"]:
                        if p.grad is None:
                            continue
                        g32 = _sanitize_grad(p.grad)
                        st = sam_opt.state[p]
                        st["step"] = int(st.get("step", 0)) + 1
                        _adamw_fallback_update(
                            p, g32, st, lr=lr, beta1=b1, beta2=b2, wd=wd, eps=eps, cautious=True
                        )
                        sam_opt.updates_executed += 1
        return loss

    @torch.no_grad()
    def clip_and_step(
        self,
        *,
        max_norm: float = 1.0,
        collect_head_grads: bool = True,
        closure: Optional[Callable[[], torch.Tensor]] = None,
        group_closures: Optional[Mapping[str, Callable[[], torch.Tensor]]] = None,
    ) -> Tuple[float, bool, Dict[str, float], int]:
        head_norms: Dict[str, float] = {}
        dead_heads = 0
        if collect_head_grads:
            head_norms, dead_heads = self.per_head_grad_norms()
        if self._all_params:
            gn_t = torch.nn.utils.clip_grad_norm_(self._all_params, max_norm)
            total_gn = float(gn_t.item()) if isinstance(gn_t, torch.Tensor) else float(gn_t)
        else:
            total_gn = 0.0
        if not math.isfinite(total_gn):
            self.zero_grad(set_to_none=True)
            return float("inf"), False, head_norms, dead_heads
        self.step(closure=closure, group_closures=group_closures)
        self.zero_grad(set_to_none=True)
        return total_gn, True, head_norms, dead_heads

    def optimizer_telemetry(self) -> Dict[str, Any]:
        return {
            "optimizer_class": "PerHeadOptimalOptimizerRouterNextGen",
            "group_optimizer_map": dict(self.group_optimizer_names),
            "group_param_counts": dict(self.group_param_counts),
            "current_per_head_lrs": self.current_per_head_lrs(),
            "user_pinned_lr_groups": sorted(self.user_pinned_lr_groups),
            "hot_swap_count": len(self.hot_swap_history),
            "hot_swap_history": list(self.hot_swap_history),
        }
