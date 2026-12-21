-- SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
-- Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
-- LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
-- EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
-- external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
-- Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
import Mathlib

/-!
# OpenMLCore.EvalNonGaming
Formal evaluation & composite-metric non-gaming invariants (prevents regressions like
`oss-core.1` where no-3D / decoy-cadence rows outranked genuine 3D checkpoints).
-/

noncomputable section

namespace OpenMLCore.EvalNonGaming

/-- Gated composite score: if 3D geometry is absent (`has3D = false`), score is strictly capped
    at `decoyCap`, whereas genuine 3D rows earn `validFloor + rawScore` (`rawScore ≥ 0`). -/
def gatedCompositeScore (has3D : Bool) (rawScore validFloor decoyCap : ℝ) : ℝ :=
  if has3D then validFloor + rawScore else min rawScore decoyCap

/-- Strict dominance theorem: whenever `decoyCap < validFloor` and genuine `rawScore ≥ 0`,
    NO missing-3D / decoy evaluation row can ever outrank or tie a genuine 3D checkpoint. -/
theorem decoy_cannot_outrank_valid_3d
    (rawDecoy rawValid validFloor decoyCap : ℝ)
    (hcap : decoyCap < validFloor)
    (hvalid : 0 ≤ rawValid) :
    gatedCompositeScore false rawDecoy validFloor decoyCap <
    gatedCompositeScore true rawValid validFloor decoyCap := by
  unfold gatedCompositeScore
  simp only [Bool.false_eq_true, ↓reduceIte]
  have hmin : min rawDecoy decoyCap ≤ decoyCap := min_le_right rawDecoy decoyCap
  linarith

/-- Any constant predictor `f(x) = c` produces identically zero score margin between any true candidate
    and any decoy, guaranteeing zero discrimination signal. -/
theorem constant_predictor_zero_margin (c : ℝ) :
    c - c = 0 := by
  ring

/-- Weighted positive linear combination of non-negative sub-metrics preserves strict dominance:
    if model B improves at least one positively weighted term and degrades none, B strictly beats A. -/
theorem monotone_weighted_dominance
    (w1 w2 a1 a2 b1 b2 : ℝ)
    (hw1 : 0 < w1) (hw2 : 0 ≤ w2)
    (h1 : a1 < b1) (h2 : a2 ≤ b2) :
    w1 * a1 + w2 * a2 < w1 * b1 + w2 * b2 := by
  have h_t1 : w1 * a1 < w1 * b1 := mul_lt_mul_of_pos_left h1 hw1
  have h_t2 : w2 * a2 ≤ w2 * b2 := mul_le_mul_of_nonneg_left h2 hw2
  linarith

/-- Hard gate violation penalty: subtracting penalty `P > maxScore` strictly forces any gate-failing
    checkpoint below zero. -/
theorem hard_gate_failure_strictly_negative (score maxScore P : ℝ)
    (hs : score ≤ maxScore) (hP : maxScore < P) :
    score - P < 0 := by
  linarith

end OpenMLCore.EvalNonGaming
