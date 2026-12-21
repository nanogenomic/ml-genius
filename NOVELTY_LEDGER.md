<!--
  SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
  Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
  LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
  EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
  external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
  Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
-->
# OpenResearch Local Novelty Bridge Ledger

- **Finished (UTC):** `2026-12-20T21:27:50Z`
- **Judge:** `dual_local` (max hops: `2`)
- **Total Checked:** `5` | **Needs Human Review:** `0`
- **Verdicts:** `{"INCREMENTAL_COMPOSITION": 3, "RESTATED_PRIOR_ART": 2}`
- **JSONL SHA-256:** `9b4c362adb062a08`

| ID | Component | Verdict | Review | Hits | Nearest Prior Work | Reason |
|---|---|---|---|---:|---|---|
| `OSS-01` | `open-ferrotorch/kahan_opt` | `INCREMENTAL_COMPOSITION` | `False` | 19 | Communication-Efficient Distributed Blockwise Momentum SGD w | No retrieved work covers weight-side Kahan residual plus sub-ULP gating on Newto |
| `OSS-02` | `open-anti-rattle/mutants` | `RESTATED_PRIOR_ART` | `False` | 33 | Practical Mutation Testing at Scale (2021) | Core mechanism is textbook mutation testing: seed artificial faults, treat undet |
| `OSS-03` | `open-ml-genius/hyperresearch` | `INCREMENTAL_COMPOSITION` | `False` | 27 | AF-Muon: An AdamW-Free Muon Optimizer for Tied-Embedding Mod | E1/E3 already assign different optimizers to parameter blocks by geometry; E7 ha |
| `OSS-04` | `open-ml-genius/hyperresearch` | `RESTATED_PRIOR_ART` | `False` | 28 | Equilibrium Propagation with Continual Weight Updates (2020) | Core mechanism is Equilibrium Propagation: two relaxation phases (free/clamped v |
| `OSS-05` | `open-ml-genius/hypercurious` | `INCREMENTAL_COMPOSITION` | `False` | 24 | A-Mem: Agentic Memory for LLM Agents (2025) | Tiered agent memory (E1-E3), self-evolving skill libraries (E7-E9), and decay-we |
