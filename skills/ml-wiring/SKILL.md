---
name: ml-wiring
description: "Deterministic static and runtime 3-tier ML wiring audit: verifies data-to-model-to-loss-to-optimizer connectivity, missing inputs, dead branches, and coverage parity. Open-source cleanroom edition."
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

# ML Wiring Audit (Open Edition)

1. **Tier 1 (Data → Input):** Every declared dataset column reaches the model forward graph with non-zero within-group variance.
2. **Tier 2 (Forward → Loss):** Every trainable submodule contributes non-zero gradient (`g_rms > 1e-6`) to at least one active loss term (catches `weight=0.0` silenced heads and detached routing shortcuts).
3. **Tier 3 (Loss → Optimizer → Silicon):** Every parameter group receives an appropriate precision-aware optimizer (`FerroKahanMuon`, `PolarExpress-Muon`, etc.) and compiled/fused kernel path without falling back to eager scalar CPU loops (`AR-03`).
