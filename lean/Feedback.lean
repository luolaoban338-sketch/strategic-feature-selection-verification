import Safety
noncomputable section
open MeasureTheory Filter Set
open scoped ProbabilityTheory
namespace Certification.Feedback

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {F : Filtration ℕ mΩ} {Z A : ℕ → Ω → ℝ} {α U c : ℝ}

/- The auxiliary bound in the raw identity only rewrites the multiplier.
Adaptedness of the actual multiplier is proved separately. -/
def aux (clip : Bool) (l z : ℝ) : ℝ :=
  if clip = true ∧ 0 < l then l⁻¹ else |z| + 1

def factor (clip : Bool) (l z : ℝ) : ℝ :=
  if clip then min (1-l*z) 2 else 1-l*z

theorem aux_pos (clip : Bool) (l z : ℝ) : 0 < aux clip l z := by
  unfold aux
  split
  · next h => exact inv_pos.mpr h.2
  · positivity

theorem factor_id (clip : Bool) (l z : ℝ) (hl : 0 ≤ l) :
    factor clip l z = 1-l*max z (-aux clip l z) := by
  have hh : -(|z| + 1) ≤ z := by linarith [neg_abs_le z]
  cases clip
  · simp [factor, aux]
    exact Or.inl (by linarith)
  · rcases hl.eq_or_lt with h|h
    · simp [factor, ← h]
    · have he : l*l⁻¹ = 1 := mul_inv_cancel₀ h.ne'
      simp only [factor, aux, if_true, true_and, if_pos h]
      rw [mul_max_of_nonneg _ _ hl, mul_neg, he]
      rcases le_total (l*z) (-1) with hz|hz
      · rw [max_eq_right hz, min_eq_right (by linarith)]
        norm_num
      · rw [max_eq_left hz, min_eq_left (by linarith)]

def book (clip : Bool) (Z L : ℕ → Ω → ℝ) : ℕ → Ω → ℝ
  | 0 => fun _ => 1
  | i+1 => fun w => book clip Z L i w * factor clip (L i w) (Z i w)

def limitStake (A : ℕ → Ω → ℝ) (c U : ℝ) (i : ℕ) (w : Ω) :=
  min (c/U) (max 0 (A i w))

theorem feedback_safe (clip : Bool)
    (ha : 0 < α) (hU : 0 < U) (hc : c ∈ Ico (0:ℝ) 1)
    (hz : ∀ i, Integrable (Z i) μ) (hm : ∀ i, Measurable[F (i+1)] (Z i))
    (hnull : ∀ i, ∀ᵐ w ∂μ, 0 ≤ (μ[Z i|F i]) w)
    (hu : ∀ i, ∀ᵐ w ∂μ, Z i w ≤ U)
    (hp : ∀ i, Measurable[F i] (A i)) (E : Set Ω)
    (pass : E ⊆ {w | ∃ i, 1 ≤ α * book clip Z (limitStake A c U) i w}) :
    μ.real E ≤ α := by
  let Y := fun i w => min (Z i w) U
  let L := limitStake A c U
  have he (i) : Y i =ᵐ[μ] Z i := (hu i).mono (fun w hw => min_eq_left hw)
  have hi i : Integrable (Y i) μ := (hz i).congr (he i).symm
  have hn i : ∀ᵐ w ∂μ, 0 ≤ (μ[Y i|F i]) w := by
    filter_upwards [condExp_congr_ae (m:=F i) (he i), hnull i] with w h1 h2
    rwa [h1]
  have hy i : Measurable[F (i+1)] (Y i) := (hm i).min measurable_const
  have hl i w : L i w ∈ Set.Icc 0 (c/U) :=
    ⟨le_min (div_nonneg hc.1 hU.le) (le_max_left _ _), min_le_left _ _⟩
  have hL i : Measurable[F i] (L i) :=
    measurable_const.min (measurable_const.max (hp i))
  have had i : Measurable[F i] (book clip Y L i) := by
    induction i with
    | zero => exact measurable_const
    | succ i ih =>
      have hf := F.mono (Nat.le_succ i)
      have hstep := measurable_const (a:= (1:ℝ)) |>.sub
        (((hL i).mono hf le_rfl).mul (hy i))
      apply (ih.mono hf le_rfl).mul
      cases clip
      · exact hstep
      · exact hstep.min measurable_const
  have hs := StrategicRisk.anytime (M:=book clip Y L) (B:=fun i w => aux clip (L i w) (Y i w))
    ha hU hc hi hn (fun _ _ => min_le_right _ _) (fun _ _ => aux_pos _ _ _) hl hL had
    (fun _ => rfl) (fun i w => by simp only [book, factor_id clip (L i w) (Y i w) (hl i w).1])
  have eq : {w | ∃ i, 1 ≤ α * book clip Z L i w} =ᵐ[μ]
      {w | ∃ i, 1 ≤ α * book clip Y L i w} := by
    have hall : ∀ᵐ w ∂μ, ∀ i, Y i w = Z i w := ae_all_iff.mpr he
    filter_upwards [hall] with w hw
    have id i : book clip Y L i w = book clip Z L i w := by
      induction i with
      | zero => rfl
      | succ j ih => simp only [book,ih,hw]
    apply propext
    change (∃ i, 1 ≤ α * book clip Z L i w) ↔ (∃ i, 1 ≤ α * book clip Y L i w)
    simp only [id]
  refine (measureReal_mono pass).trans ?_
  unfold Measure.real
  rw [measure_congr eq]
  exact hs

end Certification.Feedback
