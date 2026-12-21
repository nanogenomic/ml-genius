---
name: ml-forensics
description: "Read-only PyTorch training and checkpoint forensics for dead heads, gradient starvation, frozen layers, data starvation, and claimed post-fix recoveries. Open-source cleanroom edition."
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

# ML Forensics (Open Edition)

Read-only post-mortem and live health inspection for ML checkpoints and trainers:
- Certify `.safetensors` / `.pt` tensors for NaN/Inf, exact-zero dead weights, rank-1 spectral collapse (`sRank`), and frozen heads (`ml-genius-rs` zero-GIL C-ABI scanner).
- Verify whether a claimed "post-fix recovery" actually restored per-head gradient flow (`g_rms > 1e-6`), held-out Spearman/RMSE, and non-trivial routing entropy — never accept a training loss dip alone.
- Detect silent data starvation (CPU DataLoader stalls, tiny microbatch wave underfill, host-to-device sync storms).
