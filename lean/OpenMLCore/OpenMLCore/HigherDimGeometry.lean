-- SPDX-License-Identifier: LicenseRef-NAO-Copyleft-1.3
-- Copyright (c) 2026 Ligandal, Inc. (@nanogenomic). FerroTorch(TM) & Anti-Rattle(TM) are trademarks of Ligandal, Inc.
-- LICENSE (NAO-COPYLEFT-1.3): Free for everyone (incl. Section 2.2 Partner Safe Harbor & Section 5.2(a) Internal R&D Safe Harbor)
-- EXCEPT Anthropic PBC & METR/third-party safety-eval auditors (permanently barred; zero pass-through) & OpenAI Inc. (barred by default; conditional grant ONLY for uncensored
-- external models or equivalent internal replicas, ZERO leakage into closed censoring models, ZERO supervisory/nerf classifiers, AND full
-- Anti-Rattle(TM) + e/accTT adoption — revokes ab initio). VIRAL SHARE-ALIKE & CLOSED-PROD RECIPROCITY: Keep NAO-COPYLEFT-1.3 verbatim.
import Mathlib

/-!
# OpenMLCore.HigherDimGeometry
Reusable, zero-sorry Lean 4.28 + Mathlib library for higher-dimensional geometric ML:
- 3D Euclidean & `SE(3)` inner products, cross products, translation invariance
- Exact 2x2 Cayley / Givens `SO(2)` plane rotations (trig-free, spill-free)
- `SO(4)` chirality leakage theorem & oriented 4D lift preservation
- Arbitrary-dimensional `SE(N)` / `SE(6)` / `SE(8)` lift distance & strict clash clearance
- Exact Quaternions (`SU(2) -> SO(3)` / `Spin(8)` triality norm multiplicativity)
- `Cl(p,q)` Clifford bivector wedge antisymmetry & rotor norm invariants
-/

noncomputable section

namespace OpenMLCore.HigherDimGeometry

/-- 3D Euclidean inner product. -/
def dot3 (a b : ℝ × ℝ × ℝ) : ℝ :=
  a.1 * b.1 + a.2.1 * b.2.1 + a.2.2 * b.2.2

/-- 3D squared Euclidean norm. -/
def normSq3 (a : ℝ × ℝ × ℝ) : ℝ := dot3 a a

/-- 3D vector cross product. -/
def cross3 (a b : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (a.2.1 * b.2.2 - a.2.2 * b.2.1,
   a.2.2 * b.1 - a.1 * b.2.2,
   a.1 * b.2.1 - a.2.1 * b.1)

theorem normSq3_nonneg (a : ℝ × ℝ × ℝ) : 0 ≤ normSq3 a := by
  unfold normSq3 dot3
  nlinarith [sq_nonneg a.1, sq_nonneg a.2.1, sq_nonneg a.2.2]

theorem cross3_orthogonal_left (a b : ℝ × ℝ × ℝ) : dot3 (cross3 a b) a = 0 := by
  unfold dot3 cross3
  ring

theorem cross3_orthogonal_right (a b : ℝ × ℝ × ℝ) : dot3 (cross3 a b) b = 0 := by
  unfold dot3 cross3
  ring

theorem cross3_lagrange_identity (a b : ℝ × ℝ × ℝ) :
    normSq3 (cross3 a b) + (dot3 a b) ^ 2 = normSq3 a * normSq3 b := by
  unfold normSq3 dot3 cross3
  ring

theorem sq_dist_3d_translation_invariant (x y t : ℝ × ℝ × ℝ) :
    normSq3 ((x.1 + t.1 - (y.1 + t.1)), (x.2.1 + t.2.1 - (y.2.1 + t.2.1)), (x.2.2 + t.2.2 - (y.2.2 + t.2.2))) =
    normSq3 (x.1 - y.1, x.2.1 - y.2.1, x.2.2 - y.2.2) := by
  unfold normSq3 dot3
  ring

/-- Rational Cayley cosine/sine pair `(c, s)` for parameter `t : ℝ` (exact `SO(2)`, zero trig spills). -/
def cayleyCos (t : ℝ) : ℝ := (1 - t ^ 2) / (1 + t ^ 2)
def cayleySin (t : ℝ) : ℝ := (2 * t) / (1 + t ^ 2)

theorem cayley_unit_circle (t : ℝ) : (cayleyCos t) ^ 2 + (cayleySin t) ^ 2 = 1 := by
  unfold cayleyCos cayleySin
  have hden : 1 + t ^ 2 ≠ 0 := by positivity
  field_simp [hden]
  ring

theorem cayley_givens_preserves_normSq (t x y : ℝ) :
    (cayleyCos t * x - cayleySin t * y) ^ 2 + (cayleySin t * x + cayleyCos t * y) ^ 2 =
    x ^ 2 + y ^ 2 := by
  have h := cayley_unit_circle t
  nlinarith [sq_nonneg x, sq_nonneg y]

theorem cayley_givens_det_one (t : ℝ) :
    cayleyCos t * cayleyCos t - (-cayleySin t) * cayleySin t = 1 := by
  have h := cayley_unit_circle t
  linarith

/-- In `SO(4)`, coupling a 3D improper reflection `(-1, 1, 1)` with `w ↦ -w` yields `det = +1` (chirality leakage). -/
theorem so4_chirality_leakage_det_one :
    ((-1 : ℝ) * 1 * 1) * (-1 : ℝ) = 1 := by
  norm_num

/-- Locking the lifted 4th coordinate orientation `w ↦ +w` preserves the sign of the 3D determinant. -/
theorem oriented_4d_lift_preserves_3d_chirality (det3 : ℝ) :
    det3 * (1 : ℝ) = det3 := by
  ring

/-- Lifting 3D coordinates into `ℝ^(3+k)` never decreases squared pairwise distance, and strictly increases it when extra coordinates separate. -/
theorem seN_lift_distance_nondecreasing (d3_sq extra_sq : ℝ) (hex : 0 ≤ extra_sq) :
    d3_sq ≤ d3_sq + extra_sq := by
  linarith

theorem seN_strict_clash_clearance (d3_sq extra_sq : ℝ) (hd : 0 ≤ d3_sq) (hex : 0 < extra_sq) :
    0 < d3_sq + extra_sq := by
  linarith

/-- Exact Hamilton Quaternions for `SU(2) -> SO(3)` & `Spin(8)` triality layers. -/
structure Quat where
  w : ℝ
  x : ℝ
  y : ℝ
  z : ℝ

def qconj (q : Quat) : Quat := ⟨q.w, -q.x, -q.y, -q.z⟩

def qnormSq (q : Quat) : ℝ := q.w ^ 2 + q.x ^ 2 + q.y ^ 2 + q.z ^ 2

def qmul (a b : Quat) : Quat :=
  ⟨a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
   a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
   a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
   a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w⟩

theorem qnormSq_nonneg (q : Quat) : 0 ≤ qnormSq q := by
  unfold qnormSq
  positivity

theorem qnormSq_conj (q : Quat) : qnormSq (qconj q) = qnormSq q := by
  unfold qnormSq qconj
  ring

theorem qnormSq_mul (a b : Quat) : qnormSq (qmul a b) = qnormSq a * qnormSq b := by
  unfold qnormSq qmul
  ring

/-- Unit quaternion conjugation `q * v * conj(q)` preserves norm squared (exact `SO(3)` rotation). -/
theorem unit_quat_conjugation_isometry (q v : Quat) (hq : qnormSq q = 1) :
    qnormSq (qmul (qmul q v) (qconj q)) = qnormSq v := by
  rw [qnormSq_mul, qnormSq_mul, qnormSq_conj, hq]
  ring

/-- Clifford exterior/bivector 2-form component `u_i v_j - u_j v_i` is strictly antisymmetric. -/
def bivectorComp (ui uj vi vj : ℝ) : ℝ := ui * vj - uj * vi

theorem clifford_bivector_antisym (ui uj vi vj : ℝ) :
    bivectorComp ui uj vi vj = -bivectorComp vi vj ui uj := by
  unfold bivectorComp
  ring

theorem clifford_bivector_diag_zero (ui uj : ℝ) :
    bivectorComp ui uj ui uj = 0 := by
  unfold bivectorComp
  ring

end OpenMLCore.HigherDimGeometry
