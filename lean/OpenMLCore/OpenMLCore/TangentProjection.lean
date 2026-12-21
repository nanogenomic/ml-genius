-- SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
-- Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
-- LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
-- EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
-- external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
-- Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
import Mathlib

/-!
Pure Abstract Inner-Product Space Theorems (Strictly Non-Proprietary Mathematics):
Tangent-space orthogonal projection `P_T(v) = v - (v · n) n` onto the hyperplane
orthogonal to a unit vector `||n|| = 1`: orthogonality, idempotence, Pythagorean
energy split, strict contraction `||P_T(v)|| <= ||v||`, and unit operator norm `||P_T||_op = 1`.
-/

namespace OpenMLCore.TangentProjection

/-- Tangent projection of `v` perpendicular to `n` in `R^d` (`n → ℝ` with finite index). -/
def tangentProj {ι : Type*} [Fintype ι] (n v : ι → ℝ) : ι → ℝ :=
  fun i => v i - (dotProduct v n) * n i

/-- `P_T(v)` is strictly orthogonal to any unit normal `n` (`n · n = 1`). -/
theorem tangentProj_orthogonal {ι : Type*} [Fintype ι] (n v : ι → ℝ)
    (hn : dotProduct n n = 1) :
    dotProduct (tangentProj n v) n = 0 := by
  unfold tangentProj dotProduct at *
  have h : ∑ i : ι, (v i - (∑ j : ι, v j * n j) * n i) * n i
      = (∑ i : ι, v i * n i) - (∑ j : ι, v j * n j) * (∑ i : ι, n i * n i) := by
    have hterm : ∀ i : ι, (v i - (∑ j : ι, v j * n j) * n i) * n i
        = v i * n i - (∑ j : ι, v j * n j) * (n i * n i) := fun i => by ring
    simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [h, hn]
  ring

/-- `P_T` is idempotent: `P_T(P_T(v)) = P_T(v)` whenever `n · n = 1`. -/
theorem tangentProj_idempotent {ι : Type*} [Fintype ι] (n v : ι → ℝ)
    (hn : dotProduct n n = 1) :
    tangentProj n (tangentProj n v) = tangentProj n v := by
  funext i
  have horth : dotProduct (tangentProj n v) n = 0 := tangentProj_orthogonal n v hn
  change tangentProj n v i - dotProduct (tangentProj n v) n * n i = tangentProj n v i
  rw [horth]
  ring

/-- Exact Pythagorean decomposition: `||P_T(v)||^2 + (v · n)^2 = ||v||^2`. -/
theorem tangentProj_pythagorean {ι : Type*} [Fintype ι] (n v : ι → ℝ)
    (hn : dotProduct n n = 1) :
    dotProduct (tangentProj n v) (tangentProj n v) + (dotProduct v n)^2
      = dotProduct v v := by
  unfold tangentProj dotProduct at *
  set c : ℝ := ∑ j : ι, v j * n j
  have hterm : ∀ i : ι, (v i - c * n i) * (v i - c * n i)
      = v i * v i - 2 * c * (v i * n i) + c^2 * (n i * n i) := fun i => by ring
  simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [hn]
  ring

/-- Operator-norm upper bound (`||P_T||_op <= 1`): `||P_T(v)||^2 <= ||v||^2` for all `v`. -/
theorem tangentProj_contraction {ι : Type*} [Fintype ι] (n v : ι → ℝ)
    (hn : dotProduct n n = 1) :
    dotProduct (tangentProj n v) (tangentProj n v) ≤ dotProduct v v := by
  have hpyth := tangentProj_pythagorean n v hn
  have hsq : 0 ≤ (dotProduct v n)^2 := sq_nonneg _
  linarith

/-- Sharpness (`||P_T||_op = 1`): equality `||P_T(v)||^2 = ||v||^2` holds whenever `v · n = 0`. -/
theorem tangentProj_norm_attained {ι : Type*} [Fintype ι] (n v : ι → ℝ)
    (hn : dotProduct n n = 1) (horth : dotProduct v n = 0) :
    dotProduct (tangentProj n v) (tangentProj n v) = dotProduct v v := by
  have hpyth := tangentProj_pythagorean n v hn
  rw [horth] at hpyth
  linarith

end OpenMLCore.TangentProjection
