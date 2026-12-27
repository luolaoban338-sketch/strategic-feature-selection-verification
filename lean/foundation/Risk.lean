import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.MeasureTheory.Function.ConvergenceInMeasure
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum

noncomputable section
open MeasureTheory Filter Set
open scoped Topology ENNReal ProbabilityTheory
namespace StrategicRisk

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

theorem score_cap {r d ε D U : ℝ} (he : 0 < ε) (hd : |d| ≤ D)
    (hu : (1+ε)*D^2 ≤ ε*U) :
    (r+d)^2 - (1+ε)*r^2 ≤ U := by
  have h : d^2 ≤ D^2 := by nlinarith [sq_abs d, abs_nonneg d]
  apply le_of_mul_le_mul_left _ he
  nlinarith [mul_le_mul_of_nonneg_left h (show 0 ≤ 1+ε by linarith), sq_nonneg (ε*r-d)]

theorem reversal_interval {v h ε s S : ℝ}
    (hv : 0 < v) (hh : 0 < h) (he : 0 < ε) (hs : 0 ≤ s) (hS : 0 ≤ S) :
    (0 < v^2 - ε*s ∧ (v-h)^2 - h^2 - ε*S < 0) ↔
    (Real.sqrt (ε*s) < v ∧ v < h + Real.sqrt (h^2 + ε*S)) := by
  have A := Real.sq_sqrt (show 0 ≤ ε*s by positivity)
  have B := Real.sq_sqrt (show 0 ≤ h^2 + ε*S by positivity)
  have C := Real.sqrt_nonneg (ε*s)
  have D := Real.sqrt_nonneg (h^2 + ε*S)
  have E : h ≤ Real.sqrt (h^2 + ε*S) := by nlinarith [mul_nonneg he.le hS]
  constructor
  · rintro ⟨p,q⟩
    constructor
    · by_contra! hn
      nlinarith
    · by_contra! hn
      nlinarith [mul_nonneg (sub_nonneg.mpr hn) D]
  · rintro ⟨p,q⟩
    constructor
    · nlinarith [mul_pos (sub_pos.mpr p) (add_pos_of_pos_of_nonneg hv C)]
    · nlinarith [mul_pos (sub_pos.mpr q) (show 0 < v-h+Real.sqrt (h^2+ε*S) by linarith)]

/-- Pull out a bounded predictable multiplier before integrating. -/
theorem integral_predictable {m : MeasurableSpace Ω} (hm : m ≤ mΩ)
    {f Z : Ω → ℝ} (hf : Measurable[m] f) (hb : ∃ C, ∀ w, ‖f w‖ ≤ C)
    (hz : Integrable Z μ) :
    (∫ w, f w * Z w ∂μ) = ∫ w, f w * (μ[Z|m]) w ∂μ := by
  have hi : Integrable (f * Z) μ :=
    hz.bdd_mul (hf.mono hm le_rfl).aestronglyMeasurable hb
  calc
    _ = ∫ w, (μ[f * Z|m]) w ∂μ := (integral_condExp hm).symm
    _ = _ := integral_congr_ae
      (condExp_mul_of_stronglyMeasurable_left hf.stronglyMeasurable hi hz)



/-- Population shift with a conditional mean, without a finite-support restriction. -/
theorem population_shift {m : MeasurableSpace Ω} (hm : m ≤ mΩ)
    {d a Y T : Ω → ℝ} (hd : Measurable[m] d)
    (hb : ∃ D, ∀ w, ‖d w‖ ≤ D) (hy : Integrable Y μ)
    (hA : Integrable (fun w => d w ^ 2 + 2*d w*(a w - T w)) μ)
    (hT : Integrable (fun w => d w*(T w-(μ[Y|m]) w)) μ)
    (hs : Integrable (fun w => (a w - Y w)^2) μ) (ε S : ℝ) :
    (∫ w, (a w - Y w + d w)^2 - (1+ε)*(a w - Y w)^2 ∂μ) -
      ((∫ w, d w ^ 2 + 2*d w*(a w - T w) ∂μ) - ε*S) =
    2*(∫ w, d w*(T w-(μ[Y|m]) w) ∂μ) +
      ε*(S - ∫ w, (a w-Y w)^2 ∂μ) := by
  have hm' : AEStronglyMeasurable[mΩ] d μ := (hd.mono hm le_rfl).aestronglyMeasurable
  have h₁ := (integrable_condExp (μ:=μ) (m:=m) (f:=Y)).bdd_mul hm' hb
  have h₂ := hy.bdd_mul hm' hb
  have eq : (fun w => (a w-Y w+d w)^2-(1+ε)*(a w-Y w)^2) =
      (fun w => (d w^2+2*d w*(a w-T w)) + 2*(d w*(T w-(μ[Y|m]) w))
        + 2*(d w*(μ[Y|m]) w - d w*Y w) - ε*(a w-Y w)^2) := by
    funext w
    ring
  rw [eq, integral_sub ((hA.add'' (hT.const_mul 2)).add'' ((h₁.sub' h₂).const_mul 2))
        (hs.const_mul ε), integral_add (hA.add'' (hT.const_mul 2)) ((h₁.sub' h₂).const_mul 2),
      integral_add hA (hT.const_mul 2), integral_const_mul, integral_const_mul,
      integral_const_mul, integral_sub h₁ h₂, integral_predictable (mΩ:=mΩ) (μ:=μ) hm hd hb hy]
  ring



omit [IsProbabilityMeasure μ] in
theorem prob_error {X : ℕ → Ω → ℝ} {x : ℝ}
    (h : TendstoInMeasure μ X atTop (fun _ => x)) {b : ℝ} (hb : 0 < b) :
    Tendsto (fun n => μ.real {w | b ≤ |X n w - x|}) atTop (𝓝 0) := by
  have h' := (ENNReal.tendsto_toReal ENNReal.zero_ne_top).comp
    (tendstoInMeasure_iff_dist.mp h b hb)
  simpa only [Function.comp_def, Real.dist_eq, ENNReal.toReal_zero, Measure.real] using h'

theorem approval_limit {A S C : ℕ → Ω → ℝ} {x s θ B ε : ℝ}
    (he : 0 < ε) (hid : θ - B = x - ε*s) (hne : θ ≠ B)
    (hA : TendstoInMeasure μ A atTop (fun _ => x))
    (hS : TendstoInMeasure μ S atTop (fun _ => s))
    (hC : TendstoInMeasure μ C atTop (fun _ => 0))
    (hm : ∀ n, MeasurableSet {w | A n w - ε*S n w + C n w ≤ 0}) :
    Tendsto (fun n => μ.real {w | A n w - ε*S n w + C n w ≤ 0})
      atTop (𝓝 (if θ < B then 1 else 0)) := by
  let b := |θ-B| / (2+ε)
  have hb : 0 < b := div_pos (abs_pos.mpr (sub_ne_zero.mpr hne)) (by linarith)
  have hb' : b * (2+ε) = |θ-B| := div_mul_cancel₀ _ (by linarith)
  let EA := fun n => {w | b ≤ |A n w - x|}
  let ES := fun n => {w | b ≤ |S n w - s|}
  let EC := fun n => {w | b ≤ |C n w - 0|}
  let bad := fun n => (EA n ∪ ES n) ∪ EC n
  have hbad : Tendsto (fun n => μ.real (bad n)) atTop (𝓝 0) := by
    have ht := ((prob_error hA hb).add (prob_error hS hb)).add (prob_error hC hb)
    rw [zero_add, zero_add] at ht
    refine squeeze_zero (fun _ => measureReal_nonneg) (fun n => ?_) ht
    exact (measureReal_union_le _ _).trans (add_le_add_right (measureReal_union_le _ _) _)
  let app := fun n => {w | A n w - ε*S n w + C n w ≤ 0}
  have good (n : ℕ) (w : Ω) (hw : w ∉ bad n) : w ∈ app n ↔ θ < B := by
    simp only [bad,EA,ES,EC,mem_union,mem_setOf_eq,not_or,not_le,abs_lt] at hw
    change A n w - ε*S n w + C n w ≤ 0 ↔ θ < B
    rcases hw with ⟨⟨⟨u,v⟩,⟨r,t⟩⟩,⟨p,q⟩⟩
    rcases lt_or_gt_of_ne hne with h|h
    · rw [abs_of_neg (sub_neg.mpr h)] at hb'
      exact iff_of_true (by nlinarith [mul_lt_mul_of_pos_left r he]) h
    · rw [abs_of_pos (sub_pos.mpr h)] at hb'
      exact iff_of_false (by nlinarith [mul_lt_mul_of_pos_left t he]) (not_lt.mpr h.le)
  split_ifs with h
  · have hcomp : Tendsto (fun n => μ.real (app n)ᶜ) atTop (𝓝 0) := by
      refine squeeze_zero (fun _ => measureReal_nonneg) (fun n => measureReal_mono ?_) hbad
      intro w hw
      by_contra hg
      exact hw ((good n w hg).mpr h)
    have ht := (tendsto_const_nhds (x:=(1:ℝ))).sub hcomp
    simp only [sub_zero] at ht
    have hx (n : ℕ) : 1 - μ.real (app n)ᶜ = μ.real (app n) := by
      rw [measureReal_compl (hm n), measureReal_univ_eq_one]
      ring
    simp only [hx] at ht
    exact ht
  · refine squeeze_zero (fun _ => measureReal_nonneg) (fun n => measureReal_mono ?_) hbad
    intro w hw
    by_contra hg
    exact h ((good n w hg).mp hw)



/-- A hit includes equality. The index of an action is the time just before settlement. -/
def hit (M : ℕ → Ω → ℝ) (α : ℝ) (n : ℕ) : Set Ω :=
  {w | ∃ j ≤ n, 1 ≤ α * M j w}

omit mΩ in
theorem hit_mono (M : ℕ → Ω → ℝ) (α : ℝ) : Monotone (hit M α) := by
  rintro i j hij w ⟨t,ht,h⟩
  exact ⟨t,ht.trans hij,h⟩

theorem hit_adapted {M : ℕ → Ω → ℝ} {F : Filtration ℕ mΩ}
    (hm : ∀ i, Measurable[F i] (M i)) (α : ℝ) (n : ℕ) :
    MeasurableSet[F n] (hit M α n) := by
  have eq : hit M α n = ⋃ j : ℕ, ⋃ (_ : j ≤ n), {w | 1 ≤ α * M j w} := by
    ext w
    simp [hit]
  rw [eq]
  exact MeasurableSet.iUnion fun j => MeasurableSet.iUnion fun hj =>
    measurableSet_le measurable_const
      (measurable_const.mul ((hm j).mono (F.mono hj) le_rfl))

def exposure (M L : ℕ → Ω → ℝ) (α : ℝ) (n : ℕ) : Ω → ℝ :=
  (hit M α n)ᶜ.indicator (fun w => α * M n w * L n w)

omit mΩ in
theorem exposure_bound {M L : ℕ → Ω → ℝ} {α K : ℝ} (ha : 0 < α) (hK : 0 ≤ K)
    (hm : ∀ i w, 0 ≤ M i w) (hl : ∀ i w, L i w ∈ Set.Icc 0 K) (n : ℕ) (w : Ω) :
    exposure M L α n w ∈ Set.Icc 0 K := by
  unfold exposure
  by_cases h : w ∈ (hit M α n)ᶜ
  · rw [indicator_of_mem h]
    have hlt : α * M n w ≤ 1 := le_of_not_ge fun he => h ⟨n,le_rfl,he⟩
    exact ⟨mul_nonneg (mul_nonneg ha.le (hm n w)) (hl n w).1,
      (mul_le_of_le_one_left (hl n w).1 hlt).trans (hl n w).2⟩
  · rw [indicator_of_notMem h]
    exact ⟨le_rfl,hK⟩


omit mΩ in
/-- This pathwise bound stops the exposure at the first crossing. -/
theorem path_bound {M L Z B : ℕ → Ω → ℝ} {α : ℝ} (ha : 0 < α)
    (hm : ∀ i w, 0 ≤ M i w) (hl : ∀ i w, 0 ≤ L i w)
    (hi : ∀ w, M 0 w = 1)
    (hr : ∀ i w, M (i+1) w = M i w * (1 - L i w * max (Z i w) (-B i w)))
    (w : Ω) (n : ℕ) :
    (hit M α n).indicator (1 : Ω → ℝ) w ≤
      α - ∑ i ∈ Finset.range n, exposure M L α i w * Z i w := by
  classical
  let R := fun n => α - ∑ i ∈ Finset.range n, exposure M L α i w * Z i w
  have h (j : ℕ) :
      (w ∈ hit M α j → 1 ≤ R j) ∧ (w ∉ hit M α j → α*M j w ≤ R j) := by
    induction j with
    | zero =>
      constructor
      · rintro ⟨t, ht, hw⟩
        obtain rfl := Nat.eq_zero_of_le_zero ht
        simpa [R,hi] using hw
      · intro _
        simp [R,hi]
    | succ j ih =>
      have hR : R (j+1) = R j - exposure M L α j w * Z j w := by
        simp only [R, Finset.sum_range_succ]
        ring
      by_cases hh : w ∈ hit M α j
      · have hh' := hit_mono M α (Nat.le_succ j) hh
        have eq : exposure M L α j w = 0 := by
          simp [exposure,hh]
        rw [hR, eq, zero_mul, sub_zero]
        exact ⟨fun _ => ih.1 hh,fun hn => (hn hh').elim⟩
      · have eq : exposure M L α j w = α * M j w * L j w := by
          simp [exposure,hh]
        have hnext : α * M (j+1) w ≤ R (j+1) := by
          rw [hr, hR, eq]
          have hle := mul_le_mul_of_nonneg_left (le_max_left (Z j w) (-B j w))
            (mul_nonneg (mul_nonneg ha.le (hm j w)) (hl j w))
          linarith [ih.2 hh]
        refine ⟨?_,fun _ => hnext⟩
        rintro ⟨t, ht, hw⟩
        have ht' : t = j+1 := by
          by_contra hne
          exact hh ⟨t,Nat.le_of_lt_succ (lt_of_le_of_ne ht hne),hw⟩
        rw [ht'] at hw
        exact hw.trans hnext
  by_cases hw : w ∈ hit M α n
  · rw [indicator_of_mem hw]
    exact (h n).1 hw
  · rw [indicator_of_notMem hw]
    exact (mul_nonneg ha.le (hm n w)).trans ((h n).2 hw)



/-- Local anytime control under the verification law, conditional on selection.
The exposure, not the bet, vanishes after a hit in this proof. The supplied
wealth recursion is unchanged and may continue after the first hit. -/
theorem anytime {M L Z B : ℕ → Ω → ℝ} {F : Filtration ℕ mΩ} {α c U : ℝ}
    (ha : 0 < α) (hU : 0 < U) (hc : c ∈ Ico (0:ℝ) 1)
    (hz : ∀ i, Integrable (Z i) μ)
    (hnull : ∀ i, ∀ᵐ w ∂μ, 0 ≤ (μ[Z i|F i]) w)
    (hu : ∀ i w, Z i w ≤ U) (hb : ∀ i w, 0 < B i w)
    (hl : ∀ i w, L i w ∈ Icc 0 (c/U))
    (hp : ∀ i, Measurable[F i] (L i))
    (had : ∀ i, Measurable[F i] (M i))
    (hi : ∀ w, M 0 w = 1)
    (hr : ∀ i w, M (i+1) w = M i w * (1 - L i w * max (Z i w) (-B i w))) :
    μ.real {w | ∃ i, 1 ≤ α * M i w} ≤ α := by
  have hM (i : ℕ) (w : Ω) : 0 ≤ M i w := by
    induction i with
    | zero => rw [hi]; exact zero_le_one
    | succ i ih =>
      rw [hr]
      refine mul_nonneg ih (sub_nonneg.mpr ?_)
      have hmax : max (Z i w) (-B i w) ≤ U := max_le (hu i w) (by linarith [hb i w])
      exact (mul_le_mul_of_nonneg_left hmax (hl i w).1).trans
        (((le_div_iff₀ hU).mp (hl i w).2).trans hc.2.le)
  have hf (i : ℕ) : Measurable[F i] (exposure M L α i) :=
    ((measurable_const.mul (had i)).mul (hp i)).indicator (hit_adapted had α i).compl
  have hfin (i : ℕ) := exposure_bound ha (div_nonneg hc.1 hU.le) hM hl i
  have hfb (i : ℕ) : ∃ K, ∀ w, ‖exposure M L α i w‖ ≤ K :=
    ⟨c/U, fun w => by rw [Real.norm_eq_abs, abs_of_nonneg (hfin i w).1];exact (hfin i w).2⟩
  let X := fun i w => exposure M L α i w * Z i w
  have hx (i : ℕ) : Integrable (X i) μ :=
    (hz i).bdd_mul ((hf i).mono (F.le i) le_rfl).aestronglyMeasurable (hfb i)
  have hpos (i : ℕ) : 0 ≤ ∫ w, X i w ∂μ := by
    unfold X
    rw [integral_predictable (F.le i) (hf i) (hfb i) (hz i)]
    exact integral_nonneg_of_ae ((hnull i).mono fun w hw => mul_nonneg (hfin i w).1 hw)
  have hn (n : ℕ) : μ.real (hit M α n) ≤ α := by
    have hm := F.le n _ (hit_adapted had α n)
    have hsum := integrable_finset_sum (μ:=μ) (f:=X) (Finset.range n) (fun i _ => hx i)
    rw [← integral_indicator_one hm]
    refine (integral_mono ((integrable_const (1:ℝ)).indicator hm)
      ((integrable_const α).sub' hsum)
      (fun w => path_bound ha hM (fun i u => (hl i u).1) hi hr w n)).trans ?_
    rw [integral_sub (integrable_const α) hsum, integral_finset_sum _ (fun i _ => hx i)]
    simpa using (sub_le_self α (Finset.sum_nonneg
      (s:=Finset.range n) (f:=fun i => ∫ w, X i w ∂μ) (fun i _ => hpos i)))
  have eq : {w | ∃ i, 1 ≤ α * M i w} = ⋃ n, hit M α n := by
    ext w
    simp only [mem_setOf_eq,mem_iUnion]
    exact ⟨fun ⟨i,h⟩ => ⟨i,i,le_rfl,h⟩, fun ⟨_,i,_,h⟩ => ⟨i,h⟩⟩
  rw [eq]
  exact le_of_tendsto ((ENNReal.tendsto_toReal (measure_ne_top μ _)).comp
    (tendsto_measure_iUnion_atTop (μ:=μ) (hit_mono M α))) (Eventually.of_forall hn)


theorem wealth_adapted {M L Z B : ℕ → Ω → ℝ} {F : Filtration ℕ mΩ}
    (hz : ∀ i, Measurable[F (i+1)] (Z i))
    (hp : ∀ i, Measurable[F i] (L i))
    (hb : ∀ i, Measurable[F i] (B i))
    (hi : ∀ w, M 0 w = 1)
    (hr : ∀ i w, M (i+1) w = M i w * (1 - L i w * max (Z i w) (-B i w))) :
    ∀ i, Measurable[F i] (M i) := by
  intro i
  induction i with
  | zero =>
    rw [show M 0 = fun _ => 1 from funext hi]
    exact measurable_const
  | succ i ih =>
    rw [show M (i+1) = _ from funext (hr i)]
    have h := F.mono (Nat.le_succ i)
    exact (ih.mono h le_rfl).mul (measurable_const.sub
      (((hp i).mono h le_rfl).mul ((hz i).max ((hb i).mono h le_rfl).neg)))

theorem family_control {J : Type*} [Fintype J] {E : Set Ω} {A : J → Set Ω} {α : ℝ}
    (hE : E ⊆ ⋃ i, A i) (h : ∀ i, μ.real (A i) ≤ α / Fintype.card J)
    (ha : 0 ≤ α) : μ.real E ≤ α := by
  refine (measureReal_mono hE).trans ((measureReal_iUnion_fintype_le A).trans ?_)
  refine (Finset.sum_le_sum (s:=Finset.univ) (fun i _ => h i)).trans ?_
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  by_cases hn : Fintype.card J = 0
  · simpa [hn]
  · have hx : (Fintype.card J : ℝ) ≠ 0 := by exact_mod_cast hn
    exact le_of_eq (mul_div_cancel₀ α hx)

#print axioms score_cap
#print axioms reversal_interval
#print axioms integral_predictable
#print axioms population_shift
#print axioms prob_error
#print axioms approval_limit
#print axioms hit_mono
#print axioms hit_adapted
#print axioms exposure_bound
#print axioms path_bound
#print axioms anytime
#print axioms wealth_adapted
#print axioms family_control
end StrategicRisk
