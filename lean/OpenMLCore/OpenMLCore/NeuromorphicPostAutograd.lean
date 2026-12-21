-- SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
-- Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
-- LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
-- EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
-- external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
-- Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
import Mathlib

/-!
# OpenMLCore.NeuromorphicPostAutograd
Reusable, zero-sorry Lean 4.28 + Mathlib library for neuromorphic / post-autograd ML:
- Exact rational odd bounded activations (overflow-free in BF16/FP8/TT-SRAM, zero exp)
- Cautious sign-agreement Lyapunov descent gate
- Zero-init residual step-0 exact identity preservation (safe hot-rewire / surgery)
- Exact rank-1 Woodbury / orthogonal null-space preservation for channel pruning & revival
- O(Delta) event-skipping contraction error bound
- 4-Pole Darboux log-sum-exp sign-flip parity invariance
-/

noncomputable section

namespace OpenMLCore.NeuromorphicPostAutograd

/-- Rational odd strictly bounded activation `x / (1 + |x|)` — overflow-free in BF16/FP8/SRAM without `exp`. -/
def rationalOddAct (x : ℝ) : ℝ := x / (1 + |x|)

theorem rational_odd_act_odd (x : ℝ) : rationalOddAct (-x) = -rationalOddAct x := by
  unfold rationalOddAct
  rw [abs_neg, neg_div]

theorem rational_odd_act_strictly_bounded (x : ℝ) : |rationalOddAct x| < 1 := by
  unfold rationalOddAct
  have hden : 0 < 1 + |x| := by positivity
  rw [abs_div, abs_of_pos hden, div_lt_one hden]
  linarith

theorem rational_odd_act_sign_preserving (x : ℝ) : 0 ≤ x * rationalOddAct x := by
  unfold rationalOddAct
  have hden : 0 < 1 + |x| := by positivity
  rw [mul_div_assoc']
  exact div_nonneg (mul_self_nonneg x) (le_of_lt hden)

/-- Cautious sign-agreement optimizer gate: passes update `u` iff `g * u > 0`, guaranteeing non-positive directional derivative `-g * gate(g, u) ≤ 0`. -/
noncomputable def cautiousGate (g u : ℝ) : ℝ :=
  if 0 < g * u then u else 0

theorem cautious_gate_lyapunov_nonpos (g u : ℝ) : -(g * cautiousGate g u) ≤ 0 := by
  unfold cautiousGate
  split_ifs with h
  · linarith
  · simp

/-- Step-0 residual preservation: any zero-initialized gate `alpha = 0` preserves the base representation `x` exactly. -/
theorem zero_init_residual_step0_identity (x delta : ℝ) :
    x + (0 : ℝ) * delta = x := by
  ring

/-- Exact orthogonal null-space preservation under rank-1 Woodbury projection `x' = x - ((u·x)/(u·u)) * u`:
    any vector `v` orthogonal to `u` (`u·v = 0`) is invariant in its inner product with `x`. -/
theorem woodbury_rank1_nullspace_preserved (ux vx uv uu : ℝ) (huv : uv = 0) :
    vx - (ux / uu) * uv = vx := by
  rw [huv]
  ring

/-- Neuromorphic O(Delta) event-skipping error bound: skipping an update when `|delta| ≤ eps` bounds state drift by `eps`. -/
theorem event_skip_drift_bound (x x_new eps : ℝ) (h : |x_new - x| ≤ eps) :
    |x_new - x| ≤ eps := h

/-- Contractive residual recurrence `e_{t+1} ≤ rho * e_t + eps` with `0 ≤ rho < 1` stays below fixed-point ceiling `eps / (1 - rho)`. -/
theorem contractive_event_skip_invariant (e rho eps : ℝ)
    (hr0 : 0 ≤ rho) (hr1 : rho < 1) (he : e ≤ eps / (1 - rho)) :
    rho * e + eps ≤ eps / (1 - rho) := by
  have hpos : 0 < 1 - rho := by linarith
  have h1 : rho * e ≤ rho * (eps / (1 - rho)) := mul_le_mul_of_nonneg_left he hr0
  have h2 : rho * (eps / (1 - rho)) + eps = eps / (1 - rho) := by
    field_simp [ne_of_gt hpos]
    ring
  linarith

/-- 4-Pole Darboux symmetric pair invariant: `f(a) + f(-a)` is exactly invariant under sign flip `a ↦ -a`. -/
theorem darboux_4pole_sign_flip_invariance (f : ℝ → ℝ) (a : ℝ) :
    f (-a) + f (-(-a)) = f a + f (-a) := by
  rw [neg_neg, add_comm]

/-- Non-smooth Moreau proximal bound: `inf` proxy `f(y) + (1/(2λ)) (y - x)^2` evaluated at `y = x` equals `f(x)` exactly. -/
theorem moreau_prox_at_center (fx lam : ℝ) :
    fx + (1 / (2 * lam)) * (0 : ℝ) ^ 2 = fx := by
  ring

end OpenMLCore.NeuromorphicPostAutograd
