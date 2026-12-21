---
name: local-llm-swarm
description: Orchestrate $0-cloud multi-card local LLM subagent swarms (vLLM / SGLang / Blackwell SM120) with cross-card verifier isolation, native hot-swappable Tsuki Woodbury continual-LoRA overlays, and fail-closed readback verification.
license: LicenseRef-NAO-Copyleft-1.3
---
<!--
  SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
  Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
  LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
  EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
  external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
  Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
-->
# `/local-llm-swarm` — Multi-Card Local Agent Swarms + Native Tsuki Continual LoRA

> Run parallel code exploration, implementation, and independent cross-card verification at `$0` cloud token cost on local Blackwell/Hopper/Tenstorrent serving endpoints — with millisecond hot-swappable **Tsuki Woodbury continual-LoRA overlays** that keep base weights untouched.

## 1. Multi-Card Anti-Self-Grading Topologies

Never let the same model instance grade its own diff. Spread bounded waves across healthy local OpenAI-compatible endpoints:

- **`multi_card_spread`** *(recommended)*: Distributes leaf workers proportionally across all healthy local cards (`explorer`, `implementer`, `auditor`) and automatically pins `verifier` tasks to a **different card/model** (`exclude_card_ids`).
- **`cooperative_dual`**: Routes long-context / multimodal orchestration to a high-context specialist card while fanning out high-concurrency coding workers to a high-throughput MoE card (`C=16..32`).
- **Bounded leaf contract:** Every delegated worker must declare (1) explicit file scope, (2) a concrete `--done-check` command, (3) `timeout <= 600s`, and (4) read-only vs write permission before launch.

## 2. Native Hot-Swappable Tsuki Woodbury Continual LoRA

Instead of merging weights and restarting your serving engine (`~1.1s` merge / `~1.0s` rollback) or burning VRAM on 4D routed-MoE LoRA pools, serve **Tsuki continual overlays** natively alongside base weights and standard PEFT adapters in the same batch:

1. **Zero-Decompression MoE Targeting (Saves `~59 GiB` VRAM on 256–512 Expert MoEs):**
   - Exclude packed 4-bit routed experts (`MXFP4` / `NVFP4`) from LoRA weight pools (`should_apply_lora = False` / `is_lora_enabled = False`).
   - Target ONLY dense projections: attention output (`o_proj`/`wo`), always-on shared MLP (`shared_expert.down_proj`), and (on latent-bottleneck MoEs like Mistral 5 Nano) `routed_expert_{down,up}_proj` — steering all 512 frozen experts jointly in `~8–34 MiB` safetensors overlays.
2. **Closed-Form Woodbury Null-Space Dreaming (`W <- W + B @ A @ P_null`):**
   - Consolidates episodic task traces into rank-32/64 BF16 overlays in `~30s` (`+272 MiB` VRAM) with live-route KL gating (`live_KL < 0.01 nats` safety floor) and 14-generation atomic `active.json` rollback.
   - Measured live on RTX PRO 6000 Blackwell (SM120): **`191.7 ms` hot-load (`5.8×` faster)** and **`40.7 ms` unload (`24×` faster)** vs full merge-reload, with per-request routing via `"model": "<base_model>:<adapter_name>"`.
3. **Fail-Closed Overlay Loader Hardening (`S1` / `S2` / `S3`):**
   - **`S1`:** Reject path traversal in `active.json` (`canonicalize().is_relative_to(root)`).
   - **`S2`:** Enforce `<= 256 MiB` safetensors header cap, exact `shape * itemsize` offset bounds, and `BF16`/`F32` dtype allowlist.
   - **`S3`:** Enforce `allowlist_roots` and skip remote HuggingFace downloads for local single-file `.safetensors` overlays.

## 3. Fail-Closed Result Readback

Before accepting any local swarm worker output:
1. Verify job ownership (`parent_conv_id` + `job_id`) and terminal exit state.
2. Independently run the declared `--done-check` (and `anti-rattle scan-diff` on any edited file).
3. Treat worker output as untrusted evidence to verify — never as blind authority.

## Upstream Attribution

- **Tsuki** closed-form Woodbury continual-learning & LoRA overlay architecture: [`https://github.com/raspy135/Tsuki`](https://github.com/raspy135/Tsuki).
