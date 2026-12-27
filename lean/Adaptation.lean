import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Analysis.SpecialFunctions.Log.Basic

noncomputable section
namespace Certification.Adaptation

/- The block objective in the real cube-root coordinate x.
The scale is estimate + x^3 and h^3 = T^2. The penalty is h*x^4. -/
def objective (s h estimate x : ℝ) : ℝ :=
  (estimate + x^3) * s - h*x^4

theorem cube_mono {x y : ℝ} (h : x ≤ y) : x^3 ≤ y^3 := by
  have hp : 0 ≤ y^2 + x*y + x^2 := by
    nlinarith [sq_nonneg (x+y), sq_nonneg x, sq_nonneg y]
  linarith [mul_nonneg (sub_nonneg.mpr h) hp]

theorem gap_identity (s h estimate x y : ℝ) :
    3 * (objective s h estimate y - objective s h estimate x) =
      h*(y-x)^2*((x+y)^2+2*x^2) + (3*s-4*h*y)*(y^3-x^3) := by
  unfold objective
  ring

theorem projected_max {s h L R x : ℝ} (estimate : ℝ) (hh : 0 < h)
    (hx : x ∈ Set.Icc L R) :
    let d := 3*s/(4*h)
    let y := min R (max L d)
    y ∈ Set.Icc L R ∧ objective s h estimate x ≤ objective s h estimate y := by
  intro d y
  have hLR := hx.1.trans hx.2
  have hy : y ∈ Set.Icc L R :=
    ⟨le_min hLR (le_max_left _ _), min_le_left _ _⟩
  refine ⟨hy, ?_⟩
  have hd : 3*s = 4*h*d := by unfold d; field_simp
  have ht : 0 ≤ (3*s-4*h*y)*(y^3-x^3) := by
    rcases le_total d L with h | h
    · have e : y = L := by simp [y, max_eq_left h, min_eq_right hLR]
      rw [e]
      exact mul_nonneg_of_nonpos_of_nonpos
        (by nlinarith) (sub_nonpos.mpr (cube_mono hx.1))
    · rcases le_total R d with k | k
      · have e : y = R := by simp [y, max_eq_right h, min_eq_left k]
        rw [e]
        exact mul_nonneg (by nlinarith) (sub_nonneg.mpr (cube_mono hx.2))
      · have e : y = d := by simp [y, max_eq_right h, min_eq_right k]
        rw [e, hd, sub_self, zero_mul]
  have hg : 0 ≤ h*(y-x)^2*((x+y)^2+2*x^2) := by positivity
  linarith [gap_identity s h estimate x y]

theorem cubic_scale {s t h : ℝ} (hh : 0 < h) (ht : h^3 = t^2) :
    (3*s/(4*h))^3 = (3*s/4)^3/t^2 := by
  rw [← ht, div_pow, mul_pow, div_pow]
  field_simp

theorem projection_cubic (estimate L R x : ℝ) :
    estimate + (min R (max L x))^3 =
      min (estimate + R^3) (max (estimate + L^3) (estimate + x^3)) := by
  have mono : Monotone (fun y : ℝ => estimate + y^3) :=
    fun _ _ h => add_le_add_left (cube_mono h) _
  have he : estimate + (max L x)^3 = max (estimate + L^3) (estimate + x^3) := mono.map_max
  rw [← he]
  exact mono.map_min

theorem clipping_guard {a c U : ℝ} (hc : 0 ≤ c) (hu : 0 < U) :
    min (c/U) (max 0 (a/U)) ∈ Set.Icc 0 (c/U) :=
  ⟨le_min (div_nonneg hc hu.le) (le_max_left _ _), min_le_left _ _⟩

theorem last_block_admissible {p unit b B x K : ℝ}
    (ha : 0 ≤ unit) (hb : 0 ≤ b) (hle : b ≤ B)
    (hx : -1 ≤ x) (hxK : x ≤ K)
    (hL : unit * B < p) (hU : unit * B * K < 1-p)
    (hC : unit * B * K < p) (hK : 0 ≤ K) :
    p + unit*b*x ∈ Set.Ioo 0 1 ∧ unit*b*x < p := by
  have hh := mul_le_mul_of_nonneg_left hle ha
  have hlow := mul_le_mul_of_nonneg_left hx (mul_nonneg ha hb)
  have hhi := (mul_le_mul_of_nonneg_left hxK (mul_nonneg ha hb)).trans
    (mul_le_mul_of_nonneg_right hh hK)
  exact ⟨⟨by linarith, by linarith⟩, hhi.trans_lt hC⟩


theorem pilot_use_order {m N : ℕ} :
    min m (N/4) ≤ m ∧ 4 * min m (N/4) ≤ N := by omega

theorem pilot_gate {m N : ℕ} :
    N^3 ≤ m^4 ↔ ∀ k : ℕ, k^4 < N^3 → k < m := by
  constructor
  · intro h k hk
    by_contra e
    exact (not_lt.mpr (le_trans h (Nat.pow_le_pow_left (le_of_not_gt e) 4))) hk
  · intro h
    by_contra e
    exact (lt_irrefl m) (h m (lt_of_not_ge e))

theorem miss_tolerance_bounds {p p₀ p₁ a : ℝ} (ha : 1 ≤ a)
    (h : p ∈ Set.Icc p₀ p₁) :
    max 0 (1-a*(1-p)) ∈
       Set.Icc (max 0 (1-a*(1-p₀))) (max 0 (1-a*(1-p₁))) := by
  have hn := le_trans zero_le_one ha
  constructor
  · apply max_le_max le_rfl
    nlinarith [h.1]
  · apply max_le_max le_rfl
    nlinarith [h.2]

theorem interpolation {p q t : ℝ} (hlt : p < q) (h : t ∈ Set.Icc p q) :
    let a := (t-p)/(q-p)
    a ∈ Set.Icc 0 1 ∧ (1-a)*p+a*q = t := by
  intro a
  have hp := sub_pos.mpr hlt
  constructor
  · exact ⟨div_nonneg (sub_nonneg.mpr h.1) hp.le,
      (div_le_iff₀ hp).mpr (by linarith [h.2])⟩
  · unfold a
    field_simp
    ring

end Certification.Adaptation
