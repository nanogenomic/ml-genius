---
name: auto-silicon
description: "Auto-hardware detection, kernel optimization & L1/L2 instruction/data caching skill (Open FerroTorch + ml-kernel-scan): probes CPU/NVIDIA/Tenstorrent/ROCm/Metal automatically, blocks L1 I-cache bloat & PTX register spills, pins hot tables in L2, and enforces zero-sputter 3-slot Mega-Bank pipelines."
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

# `auto-silicon` — Auto-Hardware Detection & L1/L2 Instruction/Data Caching

1. **Probe First, Never Guess:** Run `ferro-probe-hw --with-plan --co-runs <K> --json` to auto-detect CPU ISA/caches/NUMA, GPU SM count/L1/L2/MMA ISA, or Tenstorrent live harvested grid.
2. **L1 Instruction Cache & PTX Spill Gate:** Run `ml-kernel-scan --target <dir> --fail-on-p0` — hard-blocks `tl.static_range` L1 I-cache explosions (`>128 KiB`), `.local __local_depot` PTX spills, `tcgen05` on SM120, and BF16 `log(1-p)` NaN traps.
3. **L1/SMEM & L2 Persistence:** Keep hot MLP/attention blocks fused in XOR-swizzled SMEM; pin read-only tables in L2 within co-residency budget `B = min(maxPersistingL2, L2 / (K + 1))`; align `nn.Linear` to `%16` (BF16) / `%32` (FP8) / `%64` (NVFP4) and Tenstorrent `d_ff` to `lcm(cols * 32)`.
4. **Zero-Sputter Ring & CUDAGraph:** Use 3-slot lock-free Mega-Bank (`evict[t-1] | compute[t] | async_H2D[t+1]`), disable `expandable_segments:True` when capturing static bucketed CUDAGraphs (`max_split_size_mb:512`), eliminate hot-loop `.item()`/`.cpu()` syncs, and verify real `samples/s` + `step_s CV <= 5%`.
5. **Crystallize Measured Wins:** Record verified `measured_on_target=True` speedups into `/ml-hypercurious` as Tier-2 hardware profile cards.
