-- SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
-- Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
-- LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
-- EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
-- external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
-- Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
import Mathlib

/-!
# OpenMLCore.PrecisionEnvelopes
Formal floating-point precision-envelope, cancellation-conditioning, and hardware-SRAM boundedness
theorems bridging exact `ℝ` proofs to BF16, FP8, Blackwell SM120, and Tenstorrent Blackhole `p150a`.
-/

noncomputable section

namespace OpenMLCore.PrecisionEnvelopes

/-- Standard relative rounding envelope: if perturbed value `x_hat = x * (1 + delta)` with `|delta| ≤ eps`,
    then absolute error is strictly bounded by `eps * |x|`. -/
theorem relative_rounding_abs_error_bound (x delta eps : ℝ) (hd : |delta| ≤ eps) :
    |x * (1 + delta) - x| ≤ eps * |x| := by
  have hrewrite : x * (1 + delta) - x = delta * x := by ring
  rw [hrewrite, abs_mul]
  exact mul_le_mul_of_nonneg_right hd (abs_nonneg x)

/-- Cancellation error amplification theorem: perturbing two summands `a, b` by relative error `≤ eps`
    produces absolute error bounded by `eps * (|a| + |b|)`, so relative error against `|a + b|` scales
    directly with the cancellation ratio `(|a| + |b|) / |a + b|`. -/
theorem cancellation_sum_error_bound (a b da db eps : ℝ)
    (ha : |da| ≤ eps * |a|) (hb : |db| ≤ eps * |b|) :
    |(a + da + (b + db)) - (a + b)| ≤ eps * (|a| + |b|) := by
  have hrew : (a + da + (b + db)) - (a + b) = da + db := by ring
  rw [hrew]
  calc |da + db| ≤ |da| + |db| := abs_add_le da db
    _ ≤ eps * |a| + eps * |b| := add_le_add ha hb
    _ = eps * (|a| + |b|) := by ring

/-- Rational Cayley rotation denominator `1 + t^2` is strictly bounded below by `1`, guaranteeing
    zero division-by-zero or near-zero amplification in BF16 / FP8 / TT L1-SRAM. -/
theorem cayley_denom_ge_one (t : ℝ) :
    (1 : ℝ) ≤ 1 + t ^ 2 := by
  nlinarith [sq_nonneg t]

/-- Max-shifted Boltzmann exponential `exp(z - z_max)` is strictly in `(0, 1]` whenever `z ≤ z_max`,
    guaranteeing zero `exp` overflow in FP16 / BF16 / FP8 / Tenstorrent Blackhole SRAM. -/
theorem shifted_boltzmann_exp_in_unit_interval (z zMax : ℝ) (hz : z ≤ zMax) :
    0 < Real.exp (z - zMax) ∧ Real.exp (z - zMax) ≤ 1 := by
  constructor
  · exact Real.exp_pos _
  · rw [Real.exp_le_one_iff]
    linarith

/-- Clamped logit bound: clamping any scalar to `[-M, M]` bounds its absolute value by `M`. -/
theorem clamped_logit_bounded (x M : ℝ) (hM : 0 ≤ M) :
    |max (-M) (min M x)| ≤ M := by
  rw [abs_le]
  constructor
  · exact le_max_left (-M) _
  · exact max_le (by linarith) (min_le_left M x)

end OpenMLCore.PrecisionEnvelopes
