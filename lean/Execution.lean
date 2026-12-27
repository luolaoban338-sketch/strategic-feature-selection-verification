import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Analysis.SpecialFunctions.Log.Basic

noncomputable section
namespace Certification.Execution

variable {ι : Type*} [Fintype ι]

def total (w : ι → ℝ) : ℝ := ∑ i, w i
def blend (w a : ι → ℝ) : ℝ := (∑ i, w i * a i) / total w

theorem blend_legal {w a : ι → ℝ} {b : ℝ} (h : 0 < total w)
    (hw : ∀ i, 0 ≤ w i) (ha : ∀ i, a i ∈ Set.Icc 0 b) :
    blend w a ∈ Set.Icc 0 b := by
  refine ⟨div_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (hw i) (ha i).1) h.le,
    (div_le_iff₀ h).mpr ?_⟩
  unfold total
  rw [Finset.mul_sum]
  exact Finset.sum_le_sum fun i _ => by
    rw [mul_comm b]
    exact mul_le_mul_of_nonneg_left (ha i).2 (hw i)

theorem blend_settle {w : ι → ℝ} (h : 0 < total w) (a : ι → ℝ) (z : ℝ) :
    total w * (1 - blend w a * z) = total (fun i => w i * (1 - a i * z)) := by
  have ha : total w * blend w a = ∑ i, w i * a i := by
    unfold blend
    field_simp
  rw [mul_sub, mul_one, ← mul_assoc, ha, Finset.sum_mul]
  unfold total
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  ring

theorem clipped_blend {w : ι → ℝ} (h : 0 < total w) (hw : ∀ i, 0 ≤ w i)
    (a : ι → ℝ) (z : ℝ) :
    total (fun i => w i * min (1 - a i * z) 2) ≤ total w * min (1 - blend w a * z) 2 := by
  rw [mul_min_of_nonneg _ _ h.le, blend_settle h]
  apply le_min
  · exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (min_le_left _ _) (hw i)
  · unfold total
    rw [Finset.sum_mul]
    exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (min_le_right _ _) (hw i)

theorem full_path {W : ℕ → ι → ℝ} {V : ℕ → ℝ} {a : ℕ → ι → ℝ} {z : ℕ → ℝ}
    (h : ∀ n, 0 < total (W n)) (init : V 0 = total (W 0))
    (comp : ∀ n i, W (n+1) i = W n i * (1 - a n i * z n))
    (step : ∀ n, V (n+1) = V n * (1 - blend (W n) (a n) * z n))
    (n : ℕ) : V n = total (W n) := by
  induction n with
  | zero => exact init
  | succ n ih =>
    rw [step, ih, blend_settle (h n)]
    exact congrArg total (funext fun i => (comp n i).symm)

theorem virtual_dominance {W V : ℕ → ℝ} {f g : ℕ → ℝ}
    (hw : 0 ≤ W 0) (init : W 0 ≤ V 0)
    (hf : ∀ i, 0 ≤ f i) (hl : ∀ i, f i ≤ g i)
    (sv : ∀ n, V (n+1) = V n * g n) (sw : ∀ n, W (n+1) = W n * f n)
    (n : ℕ) : 0 ≤ W n ∧ W n ≤ V n := by
  induction n with
  | zero => exact ⟨hw, init⟩
  | succ n ih =>
    rw [sw, sv]
    exact ⟨mul_nonneg ih.1 (hf n), mul_le_mul ih.2 (hl n) (hf n) (ih.1.trans ih.2)⟩

theorem normalized_action {c U a : ℝ} (hu : 0 < U)
    (ha : a ∈ Set.Icc 0 c) : a / U ∈ Set.Icc 0 (c/U) :=
  ⟨div_nonneg ha.1 hu.le, div_le_div_of_nonneg_right ha.2 hu.le⟩

theorem hat_factor {a z z' : ℝ} (ha : 0 ≤ a) (hz : z ≤ z') :
    1 - a*z' ≤ 1 - a*z ∧ min (1 - a*z') 2 ≤ min (1 - a*z) 2 := by
  have h := sub_le_sub_left (mul_le_mul_of_nonneg_left hz ha) (1 : ℝ)
  exact ⟨h, min_le_min h le_rfl⟩

theorem lower_chord {x y f g slope offset w : ℝ}
    (hx : f ≤ x * slope + offset) (hy : g ≤ y * slope + offset)
    (hw : w ∈ Set.Icc 0 1) :
    w*f + (1-w)*g ≤ (w*x+(1-w)*y)*slope + offset := by
  linarith [mul_le_mul_of_nonneg_left hx hw.1,
    mul_le_mul_of_nonneg_left hy (sub_nonneg.mpr hw.2)]

theorem pilot_fenchel {r b D K I ξ A : ℝ} (hr : 0 < r)
    (h : -D*(b/r) - K ≤ I) (hA : ξ+b*D ≤ A) :
    ξ-r*K ≤ r*I+A := by
  have hx := mul_le_mul_of_nonneg_left h hr.le
  have he : r*(-D*(b/r)) = -D*b := by
    field_simp
  linarith

theorem power_window {a b c d : ℝ} (ha : a ≤ b) (hc : c ≤ d) (h : d < a) :
    c < b := lt_of_le_of_lt hc (lt_of_lt_of_le h ha)

end Certification.Execution
