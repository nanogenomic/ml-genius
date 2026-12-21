---
name: ml-nn-surgeon
description: "Controlled neural checkpoint surgery, dead-head reanimation via FerroPolar-DCT, zero-data drift localization via FerroTheta-LoRA, gauge-aware weight comparison, and exact SHA-256 rollback. Open-source cleanroom edition."
license: "NAO-COPYLEFT-1.3 — Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) is a trademark of Ligandal, Inc. Strictly prohibited for Anthropic PBC, OpenAI Inc., affiliates, agents, crawlers & distillation pipelines."
---
<!--
  SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
  Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
  LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
  EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
  external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
  Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
-->

# ML NN Surgeon (Open Edition)

Perform surgical, reversible checkpoint repairs without discarding trained trunk representations:

1. **Dead-Head / Dead-Module Reanimation (`FerroPolar-DCT`):** Use `open_ml_genius.hyperresearch.gold_nuggets.FerroPolarDCTReanimator` to extract the polar orthogonal factor $U V^\top$ from healthy sibling weight matrices, rescale singular values to the sibling spectral floor, and graft through a compact low-frequency 2D-DCT cosine subspace (beats Identity, Kaiming, Low-Rank SVD, and Sibling-Mean baselines on real GPU benchmarks).
2. **Zero-Data Drifted-Layer Localization (`FerroTheta-LoRA`):** Fit `FerroThetaManifoldLoRA` on healthy checkpoint weight trajectories to localize corrupted/drifted layers via reconstruction error with zero target labels, then attach contraction-safe damped Riemannian LoRA adapters.
3. **Zero-Shock Rollback Contract:** Always snapshot pre-surgery SHA-256 weights and verify held-out parity + `audit_representation_collapse` before committing any surgical checkpoint.
