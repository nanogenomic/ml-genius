---
name: ml-loss-decompose
description: "Decompose composite ML losses by term, data subset, hardest outliers, and NaN/Inf failure slices to prevent single-term masking and multi-objective interference. Open-source cleanroom edition."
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

# ML Loss Decompose (Open Edition)

- Break total loss down by every loss term, subgroup/cluster, and top-1% outlier quantile.
- Check gradient cosine interference between competing loss heads; route conflicting loss families to dedicated atomic optimizers via `PerHead-HotSwap-Router` or exact Moreau / non-smooth barriers (`open_ml_genius.hyperresearch.post_autograd`).
- Flag any term contributing `NaN`, `Inf`, or `0.0000` dead weight immediately.
