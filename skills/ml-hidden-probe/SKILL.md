---
name: ml-hidden-probe
description: "Universal model interrogation & Step-0 4-stage Preflight Gate: per-neuron activation health, sink-excluded head redundancy, random-weight CKA null bands, linear probes vs shuffled baselines, saliency randomization checks, Hessian spectra, and placeholder/type-lookup input guards. Open-source cleanroom edition (zero proprietary domain dependencies)."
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

# ML Hidden Probe (Open Edition)

Loss curves lie. A flat validation loss hides collapsing representations, dead heads, and memorization. This skill cracks any PyTorch / Transformer / ConvNet / MoE / GNN open and inspects real internal geometry.

## Core Trust Invariants
1. **`checkpoint_loaded=False` means RANDOM WEIGHTS:** Never emit a representation-quality claim from random init.
2. **`input_source="synthetic"` supports STRUCTURAL claims only:** Never accuracy or task quality.
3. **Every delta carries its MDE & finite count:** NaNs are counted and surfaced BEFORE any threshold test.
4. **Placeholder & Type-Lookup Guard:** Catch within-group zero-variance lookup tables, stride-0 `.expand()` broadcasts, bitwise-duplicate channels, and unmaterialized tensors at Step 0.
5. **Real-World Empirical Controls (Mandatory):**
   - Never prune layers on raw `CKA > 0.99` without comparing against a **random-weight CKA null band**.
   - Measure attention head redundancy **excluding the key-0 attention sink** (`head_similarity_excluding_sink`).
   - Measure dead units **per neuron / per head** (`act_rms < 1e-4` or `g_rms < 1e-6`), never averaged across whole modules.
   - Run the **weight-randomization sanity check** on saliency maps before claiming attribution fidelity.
   - Pair with `open_ml_genius.hyperresearch.atomic_discovery.audit_representation_collapse` (`sRank` + normalized Shannon entropy) to catch dimensional and information collapse in real time.

## 4-Stage Step-0 Preflight Gate
1. **Stage 1 (Pre-Data):** Verify non-zero loss weights, schema key coverage, grouped split independence, and non-collinear controls.
2. **Stage 2 (Pre-Step-0):** Check initialization signatures, constant buffers, placeholder features, and required invariances.
3. **Stage 3 (Step-0 Backward):** After ONE forward+backward pass, report every parameter with `.grad is None` or `||grad|| == 0` aggregated **per module** (separating `defect` vs `forced_by_construction`).
4. **Stage 4 (First Save):** Assert checkpoints serialize optimizer + scheduler + step + RNG states and verify round-trip reload.
