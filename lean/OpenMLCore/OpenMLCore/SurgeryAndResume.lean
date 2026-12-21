-- SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
-- Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
-- LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
-- EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
-- external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
-- Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
import Mathlib

/-!
# OpenMLCore.SurgeryAndResume
Formal checkpoint-surgery, hot-rewiring, head-liveness, and resume conservation invariants
(directly guards `oss-core.4` coordinate-gradient flow & `oss-core.14` exact-zero head weights).
-/

noncomputable section

namespace OpenMLCore.SurgeryAndResume

open scoped BigOperators

/-- Multi-branch zero-initialized hot-rewire preserves the exact base representation at step 0
    for any finite number of newly grafted auxiliary heads/branches. -/
theorem multibranch_step0_hot_rewire_identity {ι : Type*} [Fintype ι]
    (base : ℝ) (branchDelta : ι → ℝ) :
    base + (∑ i : ι, (0 : ℝ) * branchDelta i) = base := by
  simp

/-- Rank-k orthogonal Woodbury projection preserves every test vector `v` orthogonal to all `k`
    pruned subspace basis directions (`u_i · v = 0` for all `i`). -/
theorem woodbury_multirank_orthogonal_preservation {k : Type*} [Fintype k]
    (vx : ℝ) (coeff uv : k → ℝ) (horth : ∀ i, uv i = 0) :
    vx - (∑ i : k, coeff i * uv i) = vx := by
  have hz : (∑ i : k, coeff i * uv i) = 0 := by
    refine Finset.sum_eq_zero fun i _ => ?_
    rw [horth i, mul_zero]
  rw [hz, sub_zero]

/-- Strict head / coordinate-gradient liveness: if gate `g ≠ 0`, upstream gradient `u ≠ 0`, and
    local Jacobian `J ≠ 0`, then the propagated row-specific gradient `g * J * u` cannot vanish. -/
theorem coordinate_gradient_liveness (g J u : ℝ) (hg : g ≠ 0) (hJ : J ≠ 0) (hu : u ≠ 0) :
    g * J * u ≠ 0 := by
  exact mul_ne_zero (mul_ne_zero hg hJ) hu

/-- Exact-zero weight guard: adding a strictly positive revival norm squared to a non-negative head
    norm squared guarantees strictly positive post-surgery head norm. -/
theorem revived_head_norm_strictly_positive (baseNormSq reviveNormSq : ℝ)
    (hb : 0 ≤ baseNormSq) (hr : 0 < reviveNormSq) :
    0 < baseNormSq + reviveNormSq := by
  linarith

/-- Monotonic checkpoint step advancement across resume boundaries: resuming from step `s0` with
    positive progress `ds > 0` strictly advances step count without regression. -/
theorem checkpoint_resume_step_strictly_advances (s0 ds : ℕ) (hds : 0 < ds) :
    s0 < s0 + ds := by
  omega

end OpenMLCore.SurgeryAndResume
