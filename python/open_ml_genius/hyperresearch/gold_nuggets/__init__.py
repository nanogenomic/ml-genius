# SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
# Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
# LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
# EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
# external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
# Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
"""FerroTorch(TM) / Open /ml-genius Novelty-Verified Gold Nuggets:
  - FerroPolar-DCT   (`FerroPolarDCTReanimator`)   — dead-module polar + 2D-DCT reanimation
  - FerroTheta-LoRA  (`FerroThetaManifoldLoRA`)    — zero-data weight-space manifold LoRA
  - FerroKahan-Muon  (`FerroKahanMuon`)            — 1.58-bit -> NVFP4 -> FP8/BFP8 -> BF16 -> FP64 collaborative optimizer
"""
from .ferro_polar_dct import FerroPolarDCTReanimator, dct2_compact_graft, polar_orthogonal_factor
from .ferro_theta_lora import (
    FerroFerroRiemannianLoRALinear,
    FerroThetaManifoldLoRA,
    LayerSelectionReport,
    WeightSpaceAutoencoder,
)
from .ferro_kahan_muon import (
    FerroKahanMuon,
    PrecisionStats,
    polar_orthogonalize,
    quantize_1p58bit_ternary,
    quantize_bfp8_block,
    quantize_fp8_e4m3,
    quantize_nvfp4_e2m1,
)

__all__ = [
    "FerroPolarDCTReanimator",
    "dct2_compact_graft",
    "polar_orthogonal_factor",
    "FerroThetaManifoldLoRA",
    "FerroFerroRiemannianLoRALinear",
    "WeightSpaceAutoencoder",
    "LayerSelectionReport",
    "FerroKahanMuon",
    "PrecisionStats",
    "polar_orthogonalize",
    "quantize_1p58bit_ternary",
    "quantize_nvfp4_e2m1",
    "quantize_fp8_e4m3",
    "quantize_bfp8_block",
]
