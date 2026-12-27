import Fresh
import Inverse
import Detection
import Endpoints

/-! Combining the conditional law, the inverse moment and the exact historical test.
The verification law is fixed after selection. Z i is revealed between F i and F (i+1). -/

noncomputable section
open MeasureTheory ProbabilityTheory Filter Set
open scoped ENNReal ProbabilityTheory
open SFS.Detection SFS.Detection.Historical
namespace StrategicRisk

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {ν : Measure ℝ} [IsProbabilityMeasure ν]

def afterPilot (F : Filtration ℕ mΩ) (m : ℕ) : Filtration ℕ mΩ :=
  ⟨fun i => F (m+i),fun _ _ h => F.mono (Nat.add_le_add_left h m),fun i => F.le (m+i)⟩

/-- Give the inverse multiplier its actual predictable input, at any eligible time. -/
theorem conditional_inverse (F : Filtration ℕ mΩ) (i : ℕ) {Z L : Ω → ℝ}
    (hl : Measurable[F i] L) (hz : Measurable Z)
    (hind : Indep (F i) (MeasurableSpace.comap Z inferInstance) μ)
    (hlaw : μ.map Z = ν)
    {c U p Δ σ : ℝ} (hc : 0 < c) (hc' : c < 1) (hu : 0 < U)
    (hp : 1 < p) (hp' : p ≤ 2)
    (hcap : ∀ w, L w ∈ Icc 0 (c/U)) (hU : ∀ w, Z w ≤ U)
    (hbound : ∀ᵐ z ∂ν, z ≤ U)
    (hmem : MemLp (fun z : ℝ => z) (ENNReal.ofReal p) ν)
    (hmean : (∫ z : ℝ, z ∂ν) = -Δ)
    (hnorm : (∫ z : ℝ, |z| ^ p ∂ν) ^ (1/p) ≤ σ) :
    ∀ᵐ w ∂μ, μ[fun u => (1 - max (L u * Z u) (-1))⁻¹ | F i] w ≤
      1 - L w * (Δ - (1-c)⁻¹ * σ * (Endpoints.v ν (L w)) ^ (Radius.theta p)) := by
  let f := fun t : ℝ × ℝ => (Inverse.factor (t.1*t.2))⁻¹
  have hf : Measurable f := by unfold f Inverse.factor; fun_prop
  have hcap' (w : Ω) : L w * U ≤ c := (le_div_iff₀ hu).mp (hcap w).2
  have hi : Integrable (fun w => f (L w, Z w)) μ := by
    apply (integrable_const (μ:=μ) (1-c)⁻¹).mono'
      (hf.comp (((hl.mono (F.le i) le_rfl)).prodMk hz)).aestronglyMeasurable
    filter_upwards with w
    have hx := Inverse.factor_lower hc.le
      ((mul_le_mul_of_nonneg_left (hU w) (hcap w).1).trans (hcap' w))
    have hpos : 0 < 1-c := by linarith
    change ‖(Inverse.factor (L w * Z w))⁻¹‖ ≤ _
    rw [Real.norm_eq_abs, abs_of_pos (inv_pos.mpr (hpos.trans_le hx))]
    exact (inv_le_inv₀ (hpos.trans_le hx) hpos).mpr hx
  have hce := Fresh.fresh_integral F i hl hz hind hf hi
  rw [hlaw] at hce
  filter_upwards [hce] with w hw
  change μ[fun u => f (L u,Z u) | F i] w ≤ _
  rw [hw]
  have hzc : ∀ᵐ z ∂ν, L w*z ≤ c :=
    hbound.mono fun z hz' => (mul_le_mul_of_nonneg_left hz' (hcap w).1).trans (hcap' w)
  exact Inverse.inverse_uniform hp hp' (hcap w).1 hc.le hc' hmem hzc hmean hnorm


variable {F : Filtration ℕ mΩ} {Z : ℕ → Ω → ℝ} {m k : ℕ}
variable {α β L x ρ H U c Δ σ p : ℝ}

/-- Finite-budget bound, first for an everywhere bounded-above version. -/
theorem bounded_version
    (hα : α ∈ Ioo 0 1) (hβ : β ∈ Ioo 0 1)
    (hL : L = -Real.log (α*(β/3))) (hx : 0 < x)
    (hxL : ((m+k : ℕ) : ℝ)*x = L) (hρ : 0 < ρ)
    (split₀ : ρ*((m+k : ℕ) : ℝ) ≤ (m : ℝ))
    (splitw : ρ*((m+k : ℕ) : ℝ) ≤ (k : ℝ))
    (hH : 1 ≤ H) (design : ρ*(1-Real.exp (-1))*H = Real.exp 1+1)
    (hp : 1 < p) (hp' : p ≤ 2) (hs : 0 < σ) (hu : 0 < U) (hc : c ∈ Ioo 0 1)
    (hz : ∀ j w, Z j w ≤ U)
    (hm : ∀ j < m+k, Measurable[F (j+1)] (Z j))
    (hind : ∀ j < m+k, Indep (F j) (MeasurableSpace.comap (Z j) inferInstance) μ)
    (hlaw : ∀ j < m+k, μ.map (Z j) = ν)
    (hbound : ∀ᵐ z ∂ν, z ≤ U)
    (hmem : MemLp (fun z : ℝ => z) (ENNReal.ofReal p) ν)
    (hmean : (∫ z : ℝ, z ∂ν) = -Δ)
    (hnorm : (∫ z : ℝ, |z| ^ p ∂ν) ^ (1/p) ≤ σ)
    (hΔ : Radius.constant p H (1-c)⁻¹ ρ⁻¹ * Radius.radius p x σ (c/U) ≤ Δ) :
    1-β ≤ μ.real (hit (logBook Z (c/U) (Real.exp 1*L) m) k (-Real.log α)) := by
  have hpL : 0 < L := by
    rw [hL]
    have hsh : 0 < β/3 := by linarith [hβ.1]
    exact neg_pos.mpr (Real.log_neg (mul_pos hα.1 hsh)
      ((mul_le_of_le_one_left hsh.le hα.2.le).trans_lt (by linarith [hβ.2])))
  have hcap := div_pos hc.1 hu
  have hr := mul_pos (Real.exp_pos 1) hpL
  have hseen (i : ℕ) (hi : i ≤ m+k) (j : ℕ) (hj : j < i) : Measurable[F i] (Z j) :=
    (hm j (lt_of_lt_of_le hj hi)).mono (F.mono hj) le_rfl
  have hm' (i : ℕ) (hi : i < m+k) : Measurable (Z i) := (hm i hi).mono (F.le _) le_rfl
  obtain ⟨hi,hhi,hv,hsat⟩ := Endpoints.upper_endpoint_spec ν hx
      (lt_of_lt_of_le zero_lt_one hH) hcap
  have he (i : ℕ) (hai : i < m+k) (l : ℝ) :
      ∀ᵐ w ∂μ, μ[fun u => trunc l (Z i u) | F i] w = Endpoints.v ν l := by
    have hq := Fresh.fresh_transform F i (hm' i hai) (hind i hai)
      (Endpoints.cutoff_continuous_z l).measurable
    rw [hlaw i hai] at hq
    exact hq
  have hseen' (i : ℕ) (hi' : i ≤ k) (j : ℕ) (hj : j < m+i) :
      Measurable[afterPilot F m i] (Z j) :=
    hseen (m+i) (Nat.add_le_add_left hi' m) j hj
  refine historical_power (μ:=μ) (ℱ₀:=F) (ℱw:=afterPilot F m) (Z:=Z)
    (v:=Endpoints.v ν) (share:=β/3) (lo:=lowerStake p x σ (c/U))
    hα (by linarith [hβ.1]) (by ring) hL hpL hx hxL hρ split₀ splitw hH design
    rfl hp hs hu hcap (div_mul_cancel₀ _ hu.ne') hc.2 hz hseen hseen'
    rfl hhi hv hsat ?_ ?_ (fun i hi' => he i hi' _)
    (fun _ i hi' => he i (by omega) _) ?_ hΔ
  · intro a ha b hb hab
    exact Endpoints.v_monotone ν ha.1 hb.1 hab
  · intro t ht
    exact ⟨Endpoints.v_nonneg ν _, Inverse.charge_moment hp hp' ht.1 hmem hnorm⟩
  · intro i hi'
    have hj : m+i < m+k := by omega
    have hpred : Measurable[F (m+i)] (chosen Z (c/U) (Real.exp 1*L) m i) :=
      chosen_meas hcap hr m i (hseen (m+i) hj.le)
    have hh := conditional_inverse F (m+i) hpred (hm' _ hj) (hind _ hj) (hlaw _ hj)
      hc.1 hc.2 hu hp hp' (fun w => (chosen_max Z hcap hr m i w).1.1)
      (hz _) hbound hmem hmean hnorm
    filter_upwards [hh] with w hw
    exact fun _ => hw


omit mΩ in
/-- A history outside a null set produces exactly the same log book.
Only equality through the chosen horizon is needed. -/
theorem book_congr {Y : ℕ → Ω → ℝ} {w : Ω} {cap R : ℝ}
    (heq : ∀ j < m+k, Z j w = Y j w) :
    ∀ i ≤ k, logBook Z cap R m i w = logBook Y cap R m i w := by
  intro i
  induction i with
  | zero => intro; rfl
  | succ i ih =>
    intro hi
    have hx (t : ℝ) : squares Z (m+i) t w = squares Y (m+i) t w := by
      unfold squares
      apply Finset.sum_congr rfl
      intro j hj
      have hji := Finset.mem_range.mp hj
      rw [heq j (by omega)]
    have hs : feasible Z cap R (m+i) w = feasible Y cap R (m+i) w := by
      ext t
      simp only [feasible,mem_inter_iff,mem_setOf_eq,hx]
    have hc : chosen Z cap R m i w = chosen Y cap R m i w := by
      unfold chosen
      rw [hs]
    change logBook Z cap R m i w + Real.log (multiplier Z cap R m i w) =
      logBook Y cap R m i w + Real.log (multiplier Y cap R m i w)
    rw [ih (by omega)]
    unfold multiplier
    rw [hc, heq (m+i) (by omega)]

theorem finite_detection
    (hα : α ∈ Ioo 0 1) (hβ : β ∈ Ioo 0 1)
    (hL : L = -Real.log (α*(β/3))) (hn : 0 < m+k)
    (hxdef : x = L / ((m+k : ℕ) : ℝ)) (hρ : 0 < ρ)
    (split₀ : ρ*((m+k : ℕ) : ℝ) ≤ (m : ℝ))
    (splitw : ρ*((m+k : ℕ) : ℝ) ≤ (k : ℝ))
    (hdesign : H = (Real.exp 1+1)/(ρ*(1-Real.exp (-1))))
    (hp : 1 < p) (hp' : p ≤ 2) (hs : 0 < σ) (hu : 0 < U) (hc : c ∈ Ioo 0 1)
    (hm : ∀ j < m+k, Measurable[F (j+1)] (Z j))
    (hind : ∀ j < m+k, Indep (F j) (MeasurableSpace.comap (Z j) inferInstance) μ)
    (hlaw : ∀ j < m+k, μ.map (Z j) = ν)
    (hbound : ∀ᵐ z ∂ν, z ≤ U)
    (hmem : MemLp (fun z : ℝ => z) (ENNReal.ofReal p) ν)
    (hmean : (∫ z : ℝ, z ∂ν) = -Δ)
    (hnorm : (∫ z : ℝ, |z| ^ p ∂ν) ^ (1/p) ≤ σ)
    (hΔ : Radius.constant p H (1-c)⁻¹ ρ⁻¹ * Radius.radius p x σ (c/U) ≤ Δ) :
    1-β ≤ μ.real (hit (logBook Z (c/U) (Real.exp 1*L) m) k (-Real.log α)) := by

  have hn' : (0:ℝ) < ((m+k:ℕ):ℝ) := by exact_mod_cast hn
  have hpL : 0 < L := by
    rw [hL]
    have hsh : 0 < β/3 := by linarith [hβ.1]
    exact neg_pos.mpr (Real.log_neg (mul_pos hα.1 hsh)
      ((mul_le_of_le_one_left hsh.le hα.2.le).trans_lt (by linarith [hβ.2])))
  have hx : 0 < x := hxdef.symm ▸ div_pos hpL hn'
  have hxL : ((m+k:ℕ):ℝ)*x = L := by
    rw [hxdef,mul_div_cancel₀ _ hn'.ne']
  have hr : ρ ≤ 1 := by
    apply le_of_mul_le_mul_right _ hn'
    rw [one_mul]
    exact split₀.trans (by exact_mod_cast Nat.le_add_right m k)
  have hed : 0 < ρ * (1 - Real.exp (-1)) :=
    mul_pos hρ (sub_pos.mpr (Real.exp_lt_one_iff.mpr (by norm_num)))
  have hcst : 1 ≤ H := by
    rw [hdesign,le_div_iff₀ hed,one_mul]
    nlinarith [Real.exp_pos (-1),Real.exp_pos 1]
  have hdes : ρ*(1-Real.exp (-1))*H = Real.exp 1+1 := by
    rw [hdesign,mul_div_cancel₀ _ hed.ne']
  let Y := fun i w => min (Z i w) U
  have hmY (j) (hj : j < m+k) : Measurable[F (j+1)] (Y j) :=
    (hm j hj).min measurable_const
  have hiy (j) (hj : j < m+k) :
      Indep (F j) (MeasurableSpace.comap (Y j) inferInstance) μ := by
    apply indep_of_indep_of_le_right (hind j hj)
    have hmz : Measurable[MeasurableSpace.comap (Z j) inferInstance] (Z j) :=
      Measurable.of_comap_le le_rfl
    exact (hmz.min measurable_const).comap_le
  have ha (j) (hj : j < m+k) : Y j =ᵐ[μ] Z j := by
    have hb : ∀ᵐ z ∂(μ.map (Z j)), z ≤ U := by rw [hlaw j hj]; exact hbound
    have hmz := ((hm j hj).mono (F.le _) le_rfl).aemeasurable (μ:=μ)
    have hu' := (ae_map_iff hmz (p:=fun z => z ≤ U)
      (measurableSet_le measurable_id measurable_const)).mp hb
    exact hu'.mono (fun w hw => min_eq_left hw)
  have hy j hj : μ.map (Y j) = ν := (Measure.map_congr (ha j hj)).trans (hlaw j hj)
  have power := bounded_version hα hβ hL hx hxL hρ split₀ splitw hcst hdes hp hp' hs hu hc
    (fun i w => min_le_right (Z i w) U) hmY hiy hy hbound hmem hmean hnorm hΔ
  have heq : ∀ᵐ w ∂μ, ∀ j < m+k, Y j w = Z j w :=
    ae_all_iff.mpr (fun j => ae_all_iff.mpr (ha j))
  have events : hit (logBook Y (c/U) (Real.exp 1*L) m) k (-Real.log α) =ᵐ[μ]
      hit (logBook Z (c/U) (Real.exp 1*L) m) k (-Real.log α) := by
    filter_upwards [heq] with w hw
    apply propext
    constructor
    · rintro ⟨i,hi,h⟩
      refine ⟨i,hi,?_⟩
      rw [← book_congr hw i hi]
      exact h
    · rintro ⟨i,hi,h⟩
      refine ⟨i,hi,?_⟩
      rw [book_congr hw i hi]
      exact h
  unfold Measure.real at power ⊢
  rwa [← measure_congr events]

#print axioms conditional_inverse
#print axioms bounded_version
#print axioms book_congr
#print axioms finite_detection


end StrategicRisk
