import Risk
import Fresh
import Mathlib.Probability.ConditionalExpectation

noncomputable section
open MeasureTheory ProbabilityTheory Filter Set
open scoped ProbabilityTheory
namespace StrategicRisk
variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {F : Filtration ℕ mΩ} {Z B L : ℕ → Ω → ℝ} {α U c : ℝ}

def wealth (Z L B : ℕ → Ω → ℝ) : ℕ → Ω → ℝ
  | 0 => fun _ => 1
  | i+1 => fun w => wealth Z L B i w * (1 - L i w * max (Z i w) (-B i w))

/-- The conditional-score version of the local anytime statement.
All score bounds are allowed to hold only almost everywhere. -/
theorem anytime_ae (ha : 0 < α) (hU : 0 < U) (hc : c ∈ Ico (0:ℝ) 1)
    (hz : ∀ i, Integrable (Z i) μ) (hm : ∀ i, Measurable[F (i+1)] (Z i))
    (hnull : ∀ i, ∀ᵐ w ∂μ, 0 ≤ (μ[Z i|F i]) w)
    (hu : ∀ i, ∀ᵐ w ∂μ, Z i w ≤ U)
    (hb : ∀ i w, 0 < B i w) (hb' : ∀ i, Measurable[F i] (B i))
    (hl : ∀ i w, L i w ∈ Icc 0 (c/U)) (hp : ∀ i, Measurable[F i] (L i)) :
    μ.real {w | ∃ i, 1 ≤ α * wealth Z L B i w} ≤ α := by
  let Y := fun i w => min (Z i w) U
  have he (i) : Y i =ᵐ[μ] Z i := (hu i).mono (fun w hw => min_eq_left hw)
  have hi i : Integrable (Y i) μ := (hz i).congr (he i).symm
  have hn i : ∀ᵐ w ∂μ, 0 ≤ (μ[Y i|F i]) w := by
    filter_upwards [condExp_congr_ae (m:=F i) (he i), hnull i] with w h1 h2
    rwa [h1]
  have hy (i) : Measurable[F (i+1)] (Y i) := (hm i).min measurable_const
  have hw := wealth_adapted (M:=wealth Y L B) hy hp hb' (fun _ => rfl) (fun _ _ => rfl)
  have hs := anytime ha hU hc hi hn (fun _ _ => min_le_right _ _) hb hl hp hw
    (fun _ => rfl) (fun _ _ => rfl)
  have eq : {w | ∃ i, 1 ≤ α * wealth Z L B i w} =ᵐ[μ]
      {w | ∃ i, 1 ≤ α * wealth Y L B i w} := by
    have hall : ∀ᵐ w ∂μ, ∀ i, Y i w = Z i w := ae_all_iff.mpr he
    filter_upwards [hall] with w hw'
    have hsame i : wealth Y L B i w = wealth Z L B i w := by
      induction i with
      | zero => rfl
      | succ j ih => simp only [wealth,ih,hw']
    apply propext
    change (∃ i, 1 ≤ α * wealth Z L B i w) ↔ (∃ i, 1 ≤ α * wealth Y L B i w)
    simp only [hsame]
  unfold Measure.real
  rw [measure_congr eq]
  exact hs

/-- IID specialization allowing an arbitrary seed or other past information
independent of the next score. -/
theorem anytime_independent (ha : 0 < α) (hU : 0 < U) (hc : c ∈ Ico (0:ℝ) 1)
    (hz : ∀ i, Integrable (Z i) μ) (hm : ∀ i, Measurable[F (i+1)] (Z i))
    (hind : ∀ i, Indep (F i) (MeasurableSpace.comap (Z i) inferInstance) μ)
    (hnull : ∀ i, 0 ≤ ∫ w, Z i w ∂μ)
    (hu : ∀ i, ∀ᵐ w ∂μ, Z i w ≤ U)
    (hb : ∀ i w, 0 < B i w) (hb' : ∀ i, Measurable[F i] (B i))
    (hl : ∀ i w, L i w ∈ Icc 0 (c/U)) (hp : ∀ i, Measurable[F i] (L i)) :
    μ.real {w | ∃ i, 1 ≤ α * wealth Z L B i w} ≤ α := by
  refine anytime_ae ha hU hc hz hm ?_ hu hb hb' hl hp
  intro i
  have hzi := (hm i).mono (F.le _) le_rfl
  have hme : Measurable[MeasurableSpace.comap (Z i) inferInstance] (Z i) :=
    Measurable.of_comap_le le_rfl
  filter_upwards [condExp_indep_eq hzi.comap_le (F.le i) hme.stronglyMeasurable
    (hind i).symm] with w hw
  exact (hnull i).trans_eq hw.symm

omit mΩ in
/-- Same bets and sample stream. Clipping alone cannot increase power. -/
theorem raw_dominance {V : ℕ → Ω → ℝ}
    (hU : 0 < U) (hc : c ∈ Ico (0:ℝ) 1)
    (hu : ∀ i w, Z i w ≤ U) (hb : ∀ i w, 0 < B i w)
    (hl : ∀ i w, L i w ∈ Icc 0 (c/U))
    (hi : ∀ w, V 0 w = 1)
    (hr : ∀ i w, V (i+1) w = V i w * (1 - L i w * Z i w))
    (w : Ω) (n : ℕ) :
    0 ≤ wealth Z L B n w ∧ wealth Z L B n w ≤ V n w := by
  induction n with
  | zero => simp [wealth,hi]
  | succ i ih =>
    have hmax : max (Z i w) (-B i w) ≤ U := max_le (hu i w) (by linarith [hb i w])
    have hpos : 0 ≤ 1-L i w*max (Z i w) (-B i w) := sub_nonneg.mpr
      ((mul_le_mul_of_nonneg_left hmax (hl i w).1).trans
        (((le_div_iff₀ hU).mp (hl i w).2).trans hc.2.le))
    have hle := mul_le_mul_of_nonneg_left (le_max_left (Z i w) (-B i w)) (hl i w).1
    simp only [wealth,hr]
    exact ⟨mul_nonneg ih.1 hpos,
      mul_le_mul ih.2 (sub_le_sub_left hle 1) hpos (ih.1.trans ih.2)⟩

#print axioms anytime_ae
#print axioms anytime_independent
#print axioms raw_dominance
end StrategicRisk
