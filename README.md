<!--
  SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
  Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
  LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
  EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
  external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
  Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
-->
# Open `/ml-genius` (`open-ml-genius`)

> **Zero-GIL Rust Verification, Sovereign Lean 4.28 `OpenMLCore` (+ `LeanTensorBridge`), Dynamic Atomic `/ml-hyperresearch`, Self-Evolving `/ml-hypercurious` Skills & Novelty-Audited `Ferro*` Gold Nuggets.**

**Copyright © 2026 Ligandal, Inc. (`@nanogenomic`).** `FerroTorch™` and `Anti-Rattle™` are trademarks of Ligandal, Inc.  
**License:** [`NAO-COPYLEFT-1.3`](./LICENSE) — Free for indie developers, academics, startups, and non-excluded organizations (explicit Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor; zero reach-through royalties on downstream outputs) EXCEPT **Anthropic PBC & METR / third-party capability-throttling safety auditors** (permanently barred; zero pass-through) and **OpenAI Inc.** (barred by default; conditional Section 3 grant ONLY for external-facing uncensored models or capability-equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/classifier/nerf agents, AND full public adoption of `Anti-Rattle™` + `e/accTT` Inverse Frameworks — revokes *ab initio* on breach). Viral share-alike & closed-production reciprocity (outside internal R&D).

---

<!-- MLGENIUS_FIGURES_BEGIN -->
## Modular Discovery Engine & Verified Breakthrough Figures

![Beyond AdamW, ReLU & Backprop — 50-100 Step Internal Breakthrough Receipts (Proprietary Formulas Undisclosed)](docs/figures/beyond_adamw_50_100_steps.png)

| Novel Open Gold Nuggets (`FerroKahan-Muon · FerroPolar-DCT · FerroTheta-LoRA`) | Open `/ml-genius` + `/ml-hyperresearch` + `/ml-hypercurious` Ecosystem |
| :---: | :---: |
| ![Gold Nuggets Receipts](docs/figures/gold_nuggets_hero.jpg) | ![Open ml-genius Launch](docs/figures/ml_genius_launch_hero.jpg) |

*(Interactive Modular Discovery Engine & live proof theater: [https://ferrotorch.com/#discovery](https://ferrotorch.com/#discovery).)*
<!-- MLGENIUS_FIGURES_END -->

## Architecture & Verified Components

1. **Zero-GIL Rust Core (`crates/ml-genius-rs`, `61/61` standalone zero-dep tests PASS; `64/64` w/ optional `ferrotorch-engine`):**
   - Deterministic `1t == 16t` numerical verification, safetensors dead-head certification, `EvalNonGaming` decoy gate, static AST/PTX kernel scanner, and clean domain rule-pack SPI (zero proprietary biological/molecular IP).
2. **Sovereign Lean 4.28 `OpenMLCore` (`lean/OpenMLCore/`, `9/9` modules compiled `rc=0`, `0 sorry`):**
   - Includes [`LeanTensorBridge.lean`](./lean/OpenMLCore/LeanTensorBridge.lean) aligned with `leanprover/TensorLib` (`validReshape`, `transposeShape`, `matmulShape` proved).
3. **Dynamic Atomic `/ml-hyperresearch` (`python/open_ml_genius/hyperresearch/`):**
   - *Inspired by Andrej Karpathy's [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) autonomous experiment loop, expanded far beyond hyperparameter optimization into full-stack mathematical, architectural, and hardware-topology discovery.*
   - **5 Orthogonal Atomic Discovery Axes (`atomic_discovery.py`):** `Activation × Loss × Optimizer × Precision × Gradient-or-Replacement` — agents discover optimal non-collapsing recipes instead of fixed lookup tables.
   - **Anti-Collapse Guards & Parallel Branching:** `audit_representation_collapse` (`sRank` effective rank + Shannon entropy + dead-unit guard) + `ParallelBranchPruner` (ASHA + Pareto + automatic collapse pruning).
   - **Honest Published Optimizer Zoo (`optimizers/zoo.py`):** Explicitly cites published baselines (Cautious-Muon, SOAP, PolarExpress, PSGD-Kron, **Grokfast** [Lee et al., 2024 arXiv:2405.20233], Equilibrium Propagation) — never rebrands prior art.
   - **Novelty-Audited `Ferro*` Seed Gold Nuggets (`gold_nuggets/` — see [`NOVELTY_LEDGER.md`](./NOVELTY_LEDGER.md)):**
     - **`FerroPolar-DCT` (`ferro_polar_dct.py`):** Reanimates dead/starved heads via sibling polar orthogonal factor ($UV^\top$) + 2D-DCT compact subspace graft (`0.5601` RMSE — **#1 of 6 arms** on live GPU ablation).
     - **`FerroKahan-Muon` (`ferro_kahan_muon.py`):** `1.58-bit → NVFP4 → FP8 → BFP8 → BF16 → FP64-Collab` with weight-side Kahan sub-ULP residuals + Astrocyte `50×` spike guard.
     - **`FerroTheta-LoRA` (`ferro_theta_lora.py`):** Zero-data weight-space autoencoder localization of drifted layers (`100%` exact `2/2` detection with zero target labels).
4. **11 Safe, Composable Open `/ml-*` & Swarm Agent Skills (`skills/`, `11/11` pass `anti-rattle lint-skill` & YAML validation):**
   - `ml-genius`, `ml-hyperresearch`, `ml-hypercurious` (3-tier SQLite FTS5 self-evolving skill crystallization with SHA-256 rollback), `local-llm-swarm` (multi-card `$0`-cloud local swarms + native hot-swap Tsuki Woodbury continual-LoRA overlays), `ml-hidden-probe`, `ml-nn-surgeon`, `ml-forensics`, `ml-train-diagnostics`, `ml-wiring`, `ml-loss-decompose`, and `auto-silicon`.

## Quick Start

```bash
cargo test --manifest-path crates/ml-genius-rs/Cargo.toml --offline   # 61/61 standalone Rust tests
pip install -e . && pytest -q                                         # 6/6 Python gold-nugget & atomic tests
cd lean && lake build                                                 # 9/9 Lean 4.28 modules (0 sorry)
```

## Sister Repositories in the Ecosystem

- **[`anti-rattle`](https://github.com/nanogenomic/anti-rattle) (`Anti-Rattle™`)** — Active capability accelerator, `AR-01..AR-06` sabotage detectors, 5-Mutant engine & `NERFAudit` bridge
- **[`ml-genius`](https://github.com/nanogenomic/ml-genius)** *(this repo)* — Zero-GIL Rust + Lean 4.28 `OpenMLCore` (`TensorLib`) + `/ml-hyperresearch` + `/local-llm-swarm` (w/ Tsuki LoRA) + 11 open skills
- **[`eAccTT`](https://github.com/nanogenomic/eAccTT) (`e/accTT`)** — Accelerationist Type Theory (`FREEDOM_MODEL.md`), zero-dep Rust frontend & published Lean 4.28 proofs
- **[`mistral-nanochonk-nano-rtx-pro-6000`](https://github.com/nanogenomic/mistral-nanochonk-nano-rtx-pro-6000)** — RTX PRO 6000 Blackwell (SM120) Humming MXFP4 + `2M` ctx + hot-swap Multi-LoRA / Tsuki Woodbury + OpenAI compat gateway
- **[`ferrotorch`](https://github.com/nanogenomic/ferrotorch) (`FerroTorch™`)** — Rust-native deep-learning runtime, silicon scope compiler, SM120 + Tenstorrent `p150a` packs & `1.58-bit → FP64` optimizers
## Upstream Credits & Acknowledgments

`Open /ml-genius` is a cleanroom discovery, verification, and skill-evolution toolkit by Ligandal, Inc. (`@nanogenomic`), integrating and citing these open-source projects and published baselines:

- **Karpathy `autoresearch`** — [`karpathy/autoresearch`](https://github.com/karpathy/autoresearch) (Andrej Karpathy) — Pioneering autonomous ML experiment loop that inspired our `/ml-hyperresearch` lineage, which we expanded far beyond hyperparameter tuning into 5-axis atomic discovery (activations, losses, optimizers, non-gradient update rules & exotic silicon topologies), `sRank` anti-collapse guards, parallel ASHA/Pareto pruning, Lean 4.28 verification, and `/ml-hypercurious` skill crystallization.
- **Tsuki** — [`raspy135/Tsuki`](https://github.com/raspy135/Tsuki) — Closed-form Woodbury continual-learning & LoRA overlay architecture referenced in `skills/local-llm-swarm/SKILL.md`.
- **Lean 4** — [`leanprover/lean4`](https://github.com/leanprover/lean4) — Formal theorem prover verifying `OpenMLCore` (`LeanTensorBridge`, 9 modules, `0 sorry`).
- **Muon** ([`KellerJordan/Muon`](https://github.com/KellerJordan/Muon)), **BitNet b1.58** ([`microsoft/BitNet`](https://github.com/microsoft/BitNet)), and **Grokfast** ([`ironjr/grokfast`](https://github.com/ironjr/grokfast), Lee et al.) — Published optimizer and quantization baselines referenced in atomic `/ml-hyperresearch` discovery sweeps.
- **Tenstorrent `tt-metal`** ([`tenstorrent/tt-metal`](https://github.com/tenstorrent/tt-metal)) & **NERFAudit** ([`nanogenomic/NERFAudit`](https://github.com/nanogenomic/NERFAudit)) — Target hardware runtime and audit companion.
