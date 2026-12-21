---
name: ml-hyperresearch
description: "Atomic, divergent autonomous ML discovery with parallel branching, ASHA/Pareto pruning, anti-collapse guards (effective spectral rank sRank & Shannon entropy), multi-precision FerroKahan-Muon (1.58-bit ternary -> NVFP4 -> FP8/BFP8 -> BF16 -> FP64 collaborative), FerroPolar-DCT dead-head reanimation, FerroTheta-LoRA drift localization, and beyond-GD trajectories."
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

# ML HyperResearch (Atomic Composable Discovery + Parallel Branching)

Stop hand-tweaking learning rates inside fixed lookup tables. Compose **orthogonal atomic axes** dynamically and let `ParallelBranchPruner` evolve & prune parallel branches while blocking both **Information Collapse** and **Dimensional Collapse**:

## 1. Atomic Discovery Axes (`open_ml_genius.hyperresearch.atomic_discovery`)
- **`ActivationAxis`:** `silu`, `pade22_rational_odd`, `zero_exp_hard_sigmoid`, `piecewise_rational_exact_gate`, `eps_free_exact_norm_gate`.
- **`LossAxis`:** `fp32_promoted_huber`, `exact_moreau_barrier`, `exact_auction_transport`, `siamese_antisymmetric_rank`, `dual_potential_b1_safe_softmax`.
- **`OptimizerAxis`:** `FerroKahan-Muon` (novelty-audited `FerroTorch(TM)` flagship), `PerHead-HotSwap-Router`, plus credited published baselines (`PolarExpress-Muon`, `Cautious-Muon`, `SOAP-Amort10`, `PSGD-Kron`, `Grokfast` [Lee et al., 2024]).
- **`PrecisionAxis`:** `1.58bit` (ternary BitNet/packed), `nvfp4` (E2M1 block-16), `fp8` (E4M3), `bfp8` (Tenstorrent Blackhole), `bf16`, `fp32`, and `fp64_collab` (low-precision bulk matmuls + FP64 spectral/polar orthogonalization).
- **`GradOrReplacementAxis`:** `exact_autograd`, `tape_free_resonance_echo` (`0 B` tape, `ZeroTapeTripwire`), `woodbury_nullspace_homeostasis`, `discrete_jump_subgradient`, `subtractive_chisel_projection`.

## 2. Anti-Collapse Invariants (`audit_representation_collapse`)
Before promoting any branch, assert:
- **No Dimensional Collapse:** effective spectral rank ratio `sRank / min(N, D) >= 0.15`.
- **No Information Collapse:** normalized Shannon spectral entropy `>= 0.25` AND dead-unit fraction `<= 0.20` (remediate dead layers surgically with **`FerroPolarDCTReanimator`**).
- **Zero Non-Finite Tensors:** promote ill-conditioned reductions/logs to FP32/FP64 (`AR-06`).

## 3. Parallel Branching + ASHA / Pareto Pruning (`ParallelBranchPruner`)
Spawn maximally divergent waves (`sample_divergent_wave`), evaluate every branch on matched hardware budgets, auto-prune collapsed branches (`pruned_collapse`), and retain both top-K ASHA survivors and the `(metric, throughput_sps)` Pareto frontier.
