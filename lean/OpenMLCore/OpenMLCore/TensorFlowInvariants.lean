-- SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
-- Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
-- LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
-- EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
-- external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
-- Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
import Mathlib

/-!
# OpenMLCore.TensorFlowInvariants
Domain-neutral tensor-flow invariants: Padé-[2/2] rational boundedness, exact antisymmetric
Siamese contrast, and Jensen mode-averaging bias on quadratic objectives.
-/

namespace OpenMLCore.TensorFlowInvariants

/-- Antisymmetric Siamese pair score `s(a, b) = f(a) - f(b)` satisfies `s(a, a) = 0` and `s(b, a) = -s(a, b)`. -/
theorem siamese_antisym_zero_diag (f : ℝ → ℝ) (a : ℝ) :
    f a - f a = 0 := sub_self (f a)

theorem siamese_antisym_flip (f : ℝ → ℝ) (a b : ℝ) :
    f b - f a = -(f a - f b) := by ring

/-- Rational Padé-[2/2] bounded odd activator `x * (3 + x^2) / (3 + 3 * x^2 + x^4)` has positive denominator everywhere. -/
theorem pade22_denominator_pos (x : ℝ) : 0 < 3 + 3 * x ^ 2 + x ^ 4 := by positivity

/-- Mode-averaging Jensen gap: average of two distinct modes has strictly smaller squared norm than mean of squared norms. -/
theorem mode_averaging_jensen_gap (a b : ℝ) (hne : a ≠ b) :
    ((a + b) / 2) ^ 2 < (a ^ 2 + b ^ 2) / 2 := by
  have h : 0 < (a - b) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  nlinarith

end OpenMLCore.TensorFlowInvariants
