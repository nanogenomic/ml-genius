-- SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
-- Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
-- LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
-- EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
-- external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
-- Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
import Mathlib

/-!
# OpenMLCore.LeanTensorBridge
Domain-neutral tensor shape, transpose, stride, and count-preserving reshape invariants
aligned with `leanprover/TensorLib` (zero `sorry`, zero `admit`, compiles offline on Lean 4.28).
-/

namespace OpenMLCore.LeanTensorBridge

/-- Product of dimensions in a tensor shape list (mirrors `TensorLib.natProd`). -/
def shapeCount : List ℕ → ℕ
  | [] => 1
  | d :: ds => d * shapeCount ds

theorem shapeCount_nil : shapeCount [] = 1 := rfl

theorem shapeCount_singleton (n : ℕ) : shapeCount [n] = n := by
  simp [shapeCount]

/-- Matrix transpose `[m, n] -> [n, m]` strictly preserves total element count. -/
theorem shapeCount_transpose_invariant (m n : ℕ) :
    shapeCount [m, n] = shapeCount [n, m] := by
  simp [shapeCount, Nat.mul_comm]

/-- Batched multi-head reshape `[B, H, T, D]` equals `[B, T, H * D]`. -/
theorem shapeCount_multihead_merge (b h t d : ℕ) :
    shapeCount [b, h, t, d] = shapeCount [b, t, h * d] := by
  simp only [shapeCount, mul_one]
  ring

/-- Valid count-preserving reshape predicate (mirrors `TensorLib.Tensor.reshape` count guard). -/
def validReshape (s1 s2 : List ℕ) : Prop := shapeCount s1 = shapeCount s2

theorem reshape_rejects_count_mismatch : ¬ validReshape [6] [7] := by
  unfold validReshape
  decide

theorem reshape_accepts_2x3 : validReshape [6] [2, 3] := by
  unfold validReshape shapeCount
  rfl

/-- Row-major byte footprint of a contiguous tensor with element size `itemsize`. -/
def nbytes (itemsize : ℕ) (s : List ℕ) : ℕ := itemsize * shapeCount s

theorem nbytes_transpose_invariant (itemsize m n : ℕ) :
    nbytes itemsize [m, n] = nbytes itemsize [n, m] := by
  unfold nbytes
  rw [shapeCount_transpose_invariant]

end OpenMLCore.LeanTensorBridge
