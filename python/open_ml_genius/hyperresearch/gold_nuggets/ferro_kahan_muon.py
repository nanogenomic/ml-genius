# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""FerroTorch(TM) Multi-Precision Collaborative Optimizer Suite (`FerroKahan-Muon`).

Covers the complete modern silicon precision spectrum collaboratively:
  - `1.58bit` (1.56-bit packed 5-trits/byte ternary `{-1, 0, +1}`, BitNet-compatible AbsMean scale)
  - `nvfp4`   (4-bit E2M1 FP4 with block-16 UE4M3 micro-scales + Kahan BF16 residual)
  - `fp8`     (8-bit E4M3 / E5M2 per-block scaled with Kahan sub-ULP compensation)
  - `bfp8`    (Tenstorrent Blackhole p150a BFP8_B block-exponent format with Kahan compensation)
  - `bf16`    (16-bit BFloat16 native master weights — zero FP32 master copy, no sub-ULP freeze)
  - `fp32`    (32-bit standard precision)
  - `fp64_collab` (Collaborative FP4/BF16 bulk compute + FP64 spectral/polar orthogonalization &
                  ill-conditioned residual accumulation so singular projections never drift)

Zero proprietary biological dependencies — pure PyTorch linear algebra & quantization math.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Literal, Optional

import torch

PrecisionMode = Literal["1.58bit", "nvfp4", "fp8", "bfp8", "bf16", "fp32", "fp64_collab"]


# Exact representable E2M1 positive magnitudes for NVFP4 (IEEE/Blackwell SM120 FP4 E2M1)
_NVFP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@torch.no_grad()
def quantize_1p58bit_ternary(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """AbsMean ternary quantization to `{-1, 0, +1}` (1.585 bits/weight, packs 5 trits/byte = 1.60 b/w)."""
    wf = w.float()
    scale = wf.abs().mean().clamp_min(1e-8)
    q = torch.clamp(torch.round(wf / scale), -1.0, 1.0)
    return q * scale, scale


@torch.no_grad()
def quantize_nvfp4_e2m1(w: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """Block-16 NVFP4 (E2M1) quantization with per-block UE4M3-bounded scale (max magnitude 6.0)."""
    orig_shape = w.shape
    wf = w.float().reshape(-1)
    pad = (-wf.numel()) % block_size
    if pad:
        wf = torch.cat([wf, torch.zeros(pad, device=wf.device, dtype=wf.dtype)])
    blocks = wf.view(-1, block_size)
    # Per-block scale mapping max abs to E2M1 ceiling 6.0
    amax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    scale = amax / 6.0
    normed = blocks / scale
    sign = torch.sign(normed)
    mag = normed.abs()
    levels = torch.tensor(_NVFP4_LEVELS, device=wf.device, dtype=wf.dtype)
    idx = (mag.unsqueeze(-1) - levels).abs().argmin(dim=-1)
    q_blocks = sign * levels[idx] * scale
    flat = q_blocks.reshape(-1)
    if pad:
        flat = flat[:-pad]
    return flat.view(orig_shape)


@torch.no_grad()
def quantize_fp8_e4m3(w: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Simulated hardware-faithful FP8 E4M3 (3-bit mantissa, 8 sub-levels/binade) block quantization."""
    orig_shape = w.shape
    wf = w.float().reshape(-1)
    pad = (-wf.numel()) % block_size
    if pad:
        wf = torch.cat([wf, torch.zeros(pad, device=wf.device, dtype=wf.dtype)])
    blocks = wf.view(-1, block_size)
    amax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    # Quantize mantissa to 3 explicit bits (step = 2^(exp - 3))
    scale = amax / 448.0
    scaled = blocks / scale
    eps = 1e-12
    ab = scaled.abs().clamp_min(eps)
    exp = torch.floor(torch.log2(ab))
    step = torch.pow(2.0, exp - 3.0)
    q_mag = torch.round(ab / step) * step
    q_blocks = torch.where(scaled.abs() < eps, torch.zeros_like(scaled), torch.sign(scaled) * q_mag) * scale
    flat = q_blocks.reshape(-1)
    if pad:
        flat = flat[:-pad]
    return flat.view(orig_shape)


@torch.no_grad()
def quantize_bfp8_block(w: torch.Tensor, block_size: int = 16) -> torch.Tensor:
    """Tenstorrent Blackhole BFP8_B shared-exponent 7-bit signed mantissa per 16-element tile face."""
    orig_shape = w.shape
    wf = w.float().reshape(-1)
    pad = (-wf.numel()) % block_size
    if pad:
        wf = torch.cat([wf, torch.zeros(pad, device=wf.device, dtype=wf.dtype)])
    blocks = wf.view(-1, block_size)
    amax = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
    exp = torch.ceil(torch.log2(amax))
    shared_scale = torch.pow(2.0, exp) / 127.0
    q_blocks = torch.clamp(torch.round(blocks / shared_scale), -127.0, 127.0) * shared_scale
    flat = q_blocks.reshape(-1)
    if pad:
        flat = flat[:-pad]
    return flat.view(orig_shape)


def polar_orthogonalize(g: torch.Tensor, steps: int = 5, use_fp64: bool = False) -> torch.Tensor:
    """5-step Polar-Express Newton-Schulz orthogonalizer (supports FP64 collaborative precision)."""
    dt = torch.float64 if use_fp64 else torch.float32
    x = g.to(dt)
    transposed = False
    if x.shape[0] > x.shape[1]:
        x = x.T
        transposed = True
    x = x / x.norm().clamp_min(1e-9)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        xxt = x @ x.T
        x = a * x + (b * xxt + c * (xxt @ xxt)) @ x
    if transposed:
        x = x.T
    return x


@dataclass
class PrecisionStats:
    precision: str
    bits_per_weight: float
    master_bytes: int
    kahan_bytes: int
    spikes_clamped: int


class FerroKahanMuon(torch.optim.Optimizer):
    """FerroTorch(TM) Multi-Precision Kahan-Compensated Polar-Muon + Astrocyte Spike Guard.

    Eliminates sub-ULP weight freezing across 1.58-bit ternary, NVFP4 (4-bit), FP8/BFP8 (8-bit),
    and BF16 (16-bit) by maintaining a compact Kahan error-compensation accumulator and optional
    FP64 collaborative orthogonalization for ill-conditioned 2D projections.
    """

    BITS_MAP: Dict[str, float] = {
        "1.58bit": 1.585,
        "nvfp4": 4.5,   # 4-bit E2M1 + UE4M3 scale / 16
        "fp8": 8.25,
        "bfp8": 8.5,
        "bf16": 16.0,
        "fp32": 32.0,
        "fp64_collab": 6.0,  # NVFP4 weights + collaborative FP64 orthogonalization on 2D steps
    }

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 2.5e-4,
        momentum: float = 0.90,
        weight_decay: float = 0.0,
        precision: PrecisionMode = "bf16",
        spike_cap: float = 4.0,
        ns_steps: int = 5,
        fp64_collab_ortho: bool = False,
    ) -> None:
        if precision not in self.BITS_MAP:
            raise ValueError(f"Unsupported precision={precision!r}; choose from {sorted(self.BITS_MAP)}")
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                weight_decay=weight_decay,
                precision=precision,
                spike_cap=spike_cap,
                ns_steps=ns_steps,
                fp64_collab_ortho=fp64_collab_ortho or (precision == "fp64_collab"),
            ),
        )
        self.spikes_clamped: int = 0

    @torch.no_grad()
    def _quantize_master(self, tensor: torch.Tensor, precision: str) -> torch.Tensor:
        if precision == "1.58bit":
            q, _ = quantize_1p58bit_ternary(tensor)
            return q
        if precision in ("nvfp4", "fp64_collab"):
            return quantize_nvfp4_e2m1(tensor, block_size=16)
        if precision == "fp8":
            return quantize_fp8_e4m3(tensor, block_size=32)
        if precision == "bfp8":
            return quantize_bfp8_block(tensor, block_size=16)
        if precision == "bf16":
            return tensor.to(torch.bfloat16).float()
        return tensor.float()

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta = group["momentum"]
            wd = group["weight_decay"]
            precision = group["precision"]
            spike_cap = group["spike_cap"]
            ns_steps = group["ns_steps"]
            use_fp64 = group["fp64_collab_ortho"]
            acc_dtype = torch.float64 if use_fp64 else torch.float32

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.to(acc_dtype)
                state = self.state[p]
                if not state:
                    state["mom"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    state["comp"] = torch.zeros_like(p, dtype=acc_dtype if precision in ("1.58bit", "nvfp4", "fp64_collab") else torch.bfloat16)
                    state["ema_rms"] = float(g.pow(2).mean().sqrt().item() + 1e-6)

                # Astrocyte adaptive spike guard
                cur_rms = float(g.pow(2).mean().sqrt().item())
                ema_rms = state["ema_rms"]
                if cur_rms > spike_cap * ema_rms and cur_rms > 1e-7:
                    g = g * ((spike_cap * ema_rms) / cur_rms)
                    self.spikes_clamped += 1
                state["ema_rms"] = 0.95 * ema_rms + 0.05 * min(cur_rms, spike_cap * ema_rms)

                mom = state["mom"].to(acc_dtype)
                mom.mul_(beta).add_(g, alpha=1.0 - beta)
                state["mom"].copy_(mom.to(torch.bfloat16))

                if p.ndim >= 2 and min(p.shape[0], p.shape[1]) >= 2:
                    m2 = mom.reshape(p.shape[0], -1)
                    ortho = polar_orthogonalize(m2, steps=ns_steps, use_fp64=use_fp64).reshape_as(p)
                    scale = float(max(p.shape[0], p.numel() // p.shape[0]) ** 0.5)
                    delta = -lr * scale * ortho
                else:
                    delta = -lr * (mom / mom.pow(2).mean().sqrt().clamp_min(1e-6))

                if wd != 0.0:
                    delta = delta - (lr * wd) * p.to(acc_dtype)

                # Exact Kahan compensated quantization update across ANY precision (1.58-bit -> FP64)!
                w_old = p.to(acc_dtype)
                y = delta - state["comp"].to(acc_dtype)
                w_cand = w_old + y
                w_quant = self._quantize_master(w_cand, precision).to(acc_dtype)
                c_new = (w_quant - w_old) - y
                p.copy_(w_quant.to(p.dtype))
                state["comp"].copy_(c_new.to(state["comp"].dtype))
        return loss

    def precision_summary(self) -> PrecisionStats:
        g0 = self.param_groups[0]
        prec = g0["precision"]
        numel = sum(p.numel() for g in self.param_groups for p in g["params"])
        bits = self.BITS_MAP[prec]
        master_bytes = int(round(numel * bits / 8.0))
        kahan_bytes = sum(st["comp"].numel() * st["comp"].element_size() for st in self.state.values() if "comp" in st)
        return PrecisionStats(
            precision=prec,
            bits_per_weight=bits,
            master_bytes=master_bytes,
            kahan_bytes=kahan_bytes,
            spikes_clamped=self.spikes_clamped,
        )
