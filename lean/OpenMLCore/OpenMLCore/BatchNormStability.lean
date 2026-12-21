-- SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
-- Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
-- LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
-- EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
-- external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
-- Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
import Mathlib

/-!
# OpenMLCore.BatchNormStability
Formal proofs of batch-size-1 Sinkhorn column-scaling collapse (`1/K` constant output)
versus dual-potential per-sample softmax invariance and strict score-ordering preservation.
-/

open Finset

namespace OpenMLCore.BatchNormStability

/-- Batch-normalized Sinkhorn column scaling at B=1 collapses identically to constant 1/K. -/
theorem b1_batch_sinkhorn_collapse {K : ℕ} (hK : 0 < K)
    (w : Fin K → ℝ) (hw : ∀ k, 0 < w k) :
    ∀ k : Fin K,
      ((w k / w k) * (1 / (K : ℝ))) /
        (∑ j : Fin K, (w j / w j) * (1 / (K : ℝ))) = 1 / (K : ℝ) := by
  intro k
  have hK_ne : (K : ℝ) ≠ 0 := by positivity
  have h1 : ∀ j : Fin K, (w j / w j) * (1 / (K : ℝ)) = 1 / (K : ℝ) := by
    intro j
    rw [div_self (ne_of_gt (hw j)), one_mul]
  rw [h1 k]
  have hsum : (∑ j : Fin K, (w j / w j) * (1 / (K : ℝ))) = 1 := by
    simp_rw [h1]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp
  rw [hsum, div_one]

/-- Dual-potential per-sample softmax is strictly positive and sums to 1 for any batch size. -/
theorem dual_potential_softmax_simplex {K : ℕ} (hK : 0 < K)
    (s b : Fin K → ℝ) (tau : ℝ) :
    let Z := ∑ j : Fin K, Real.exp ((s j + b j) / tau)
    (0 < Z) ∧ (∑ k : Fin K, Real.exp ((s k + b k) / tau) / Z = 1) := by
  intro Z
  have hZ : 0 < Z := by
    apply Finset.sum_pos
    · intro j _
      exact Real.exp_pos _
    · exact Finset.univ_nonempty_iff.mpr ⟨⟨0, hK⟩⟩
  refine ⟨hZ, ?_⟩
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt hZ)

/-- Dual-potential softmax strictly preserves ranking at B=1 (zero collapse). -/
theorem dual_potential_softmax_strict_order {K : ℕ} (hK : 0 < K)
    (s b : Fin K → ℝ) (tau : ℝ) (htau : 0 < tau) (i j : Fin K)
    (hgt : s i + b i > s j + b j) :
    let Z := ∑ m : Fin K, Real.exp ((s m + b m) / tau)
    Real.exp ((s i + b i) / tau) / Z > Real.exp ((s j + b j) / tau) / Z := by
  intro Z
  have hZ : 0 < Z := by
    apply Finset.sum_pos
    · intro m _
      exact Real.exp_pos _
    · exact Finset.univ_nonempty_iff.mpr ⟨⟨0, hK⟩⟩
  apply div_lt_div_of_pos_right _ hZ
  apply Real.exp_lt_exp.mpr
  exact div_lt_div_of_pos_right hgt htau

end OpenMLCore.BatchNormStability
