import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.Probability.Independence.Integration
import Mathlib.Probability.ConditionalExpectation
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.Linarith
import Mathlib.Analysis.SpecialFunctions.Log.Basic

noncomputable section
open MeasureTheory ProbabilityTheory Set Filter
open scoped ProbabilityTheory
namespace StrategicRisk.Fresh

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Fubini with an independent input, stated for an arbitrary observable past. -/
theorem factor {A : Type*} [MeasurableSpace A] {X : Ω → A} {Z : Ω → ℝ}
    (hx : Measurable X) (hz : Measurable Z) (hind : IndepFun X Z μ)
    {g : A × ℝ → ℝ} (hg : Measurable g)
    (hint : Integrable (fun w => g (X w,Z w)) μ) :
    Integrable (fun w => ∫ z, g (X w,z) ∂(μ.map Z)) μ ∧
    (∫ w, g (X w,Z w) ∂μ) = ∫ w, (∫ z, g (X w,z) ∂(μ.map Z)) ∂μ := by
  have hprod := (indepFun_iff_map_prod_eq_prod_map_map hx.aemeasurable hz.aemeasurable).mp hind
  have hp := hx.prodMk hz
  have hi : Integrable g ((μ.map X).prod (μ.map Z)) := by
    rw [← hprod,integrable_map_measure hg.aestronglyMeasurable hp.aemeasurable]
    exact hint
  have hm : StronglyMeasurable (fun x => ∫ z, g (x,z) ∂(μ.map Z)) :=
    hg.stronglyMeasurable.integral_prod_right'
  constructor
  · exact (integrable_map_measure hm.aestronglyMeasurable hx.aemeasurable).mp hi.integral_prod_left
  · rw [← integral_map hp.aemeasurable hg.aestronglyMeasurable, hprod, integral_prod g hi,
          integral_map hx.aemeasurable hm.aestronglyMeasurable]

/-- An independent next score is independent of any measurable statistic
of the past, in particular the stake and a past-event indicator. -/
theorem fresh_integral (F : Filtration ℕ mΩ) (i : ℕ)
    {L Z : Ω → ℝ} (hl : Measurable[F i] L) (hz : Measurable Z)
    (hind : Indep (F i) (MeasurableSpace.comap Z inferInstance) μ)
    {f : ℝ × ℝ → ℝ} (hf : Measurable f)
    (hi : Integrable (fun w => f (L w,Z w)) μ) :
    μ[(fun w => f (L w,Z w))|F i] =ᵐ[μ]
      (fun w => ∫ z, f (L w,z) ∂(μ.map Z)) := by
  have hm := F.le i
  have hl' := hl.mono hm le_rfl
  have hil : IndepFun L Z μ := indep_of_indep_of_le_left hind hl.comap_le
  have ha := (factor hl' hz hil hf hi).1
  have hg : StronglyMeasurable[F i] (fun w => ∫ z, f (L w,z) ∂(μ.map Z)) :=
    (hf.stronglyMeasurable.integral_prod_right').comp_measurable hl
  refine (ae_eq_condExp_of_forall_setIntegral_eq hm hi
    (fun s _ _ => ha.integrableOn) ?_ hg.aestronglyMeasurable).symm
  intro s hs _
  let Y : Ω → ℝ × ℝ := fun w => (s.indicator (1 : Ω → ℝ) w,L w)
  have hy : Measurable[F i] Y := (measurable_const.indicator hs).prodMk hl
  let g : (ℝ × ℝ) × ℝ → ℝ := fun p => p.1.1 * f (p.1.2,p.2)
  have hmg : Measurable g :=
    measurable_fst.fst.mul (hf.comp (measurable_fst.snd.prodMk measurable_snd))
  have hiy : IndepFun Y Z μ := indep_of_indep_of_le_left hind hy.comap_le
  have hig : Integrable (fun w => g (Y w,Z w)) μ := by
    convert hi.indicator (hm _ hs) using 1
    ext w
    by_cases hw : w ∈ s <;> simp [g,Y,hw]
  have he := (factor (hy.mono hm le_rfl) hz hiy hmg hig).2
  rw [← integral_indicator (hm _ hs),← integral_indicator (hm _ hs)]
  symm
  refine Eq.trans (integral_congr_ae ?_) (Eq.trans he (integral_congr_ae ?_))
  · filter_upwards with w
    by_cases hw : w ∈ s <;> simp [g,Y,hw]
  · filter_upwards with w
    by_cases hw : w ∈ s <;> simp [g,Y,hw]


/-- The expectation of a fixed score transform given the actual past. -/
theorem fresh_transform (F : Filtration ℕ mΩ) (i : ℕ) {Z : Ω → ℝ}
    (hz : Measurable Z) (hind : Indep (F i) (MeasurableSpace.comap Z inferInstance) μ)
    {f : ℝ → ℝ} (hf : Measurable f) :
    μ[(fun w => f (Z w)) | F i] =ᵐ[μ] fun _ => ∫ z, f z ∂(μ.map Z) := by
  rw [integral_map hz.aemeasurable hf.aestronglyMeasurable]
  exact condExp_indep_eq hz.comap_le (F.le i)
    (hf.comp (Measurable.of_comap_le le_rfl)).stronglyMeasurable hind.symm

#print axioms factor
#print axioms fresh_integral
#print axioms fresh_transform
end StrategicRisk.Fresh
