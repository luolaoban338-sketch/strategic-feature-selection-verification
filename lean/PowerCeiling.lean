import Risk

/- Finite-budget upper bounds for the fixed witness cost.
   The probability law is the one after the selection history is fixed. -/

noncomputable section
open MeasureTheory Filter Set StrategicRisk
open scoped ProbabilityTheory Classical

namespace Certification.Power

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {M Z L : ℕ → Ω → ℝ} {α Δ U c : ℝ}

/-- Lock in one unit at the first hit. Before that time this is scaled capital. -/
def paid (M : ℕ → Ω → ℝ) (α : ℝ) (i : ℕ) (w : Ω) : ℝ :=
  if w ∈ hit M α i then 1 else α * M i w

omit mΩ in
theorem paid_bounds (ha : 0 ≤ α) {i : ℕ} {w : Ω} (hm : 0 ≤ M i w) :
    paid M α i w ∈ Icc (0:ℝ) 1 := by
  unfold paid
  split
  · exact ⟨zero_le_one,le_rfl⟩
  · next h => exact ⟨mul_nonneg ha hm,le_of_not_ge fun he => h ⟨i,le_rfl,he⟩⟩

omit mΩ in
theorem pay_step {i : ℕ} {w : Ω} (ha : 0 ≤ α)
    (step : M (i+1) w ≤ M i w * (1 - L i w * Z i w)) :
    paid M α (i+1) w ≤ paid M α i w - exposure M L α i w * Z i w := by
  by_cases h : w ∈ hit M α i
  · have h' := hit_mono M α (Nat.le_succ i) h
    simp [paid,exposure,h,h']
  · have hs := mul_le_mul_of_nonneg_left step ha
    by_cases hh : w ∈ hit M α (i+1)
    · obtain ⟨j,hj,hj'⟩ := hh
      have he : j = i+1 := by
        by_contra hn
        exact h ⟨j,Nat.le_of_lt_succ (lt_of_le_of_ne hj hn),hj'⟩
      rw [he] at hj'
      have hx : w ∈ hit M α (i+1) := ⟨i+1,le_rfl,hj'⟩
      simp [paid,exposure,h,hx]
      linarith
    · simp [paid,exposure,h,hh]
      linarith

omit mΩ in
theorem stake_exposure {i : ℕ} {w : Ω} {K : ℝ} (ha : 0 ≤ α) (hk : 0 ≤ K)
    (hm : 0 ≤ M i w) (hl : L i w ∈ Icc 0 K) :
    exposure M L α i w ∈ Icc 0 (paid M α i w * K) := by
  by_cases h : w ∈ hit M α i
  · simp [exposure,paid,h,hk]
  · have hp := mul_nonneg ha hm
    simpa [exposure,paid,h] using
      And.intro (mul_nonneg hp hl.1) (mul_le_mul_of_nonneg_left hl.2 hp)

variable {F : Filtration ℕ mΩ}

theorem paid_integrable (ha : 0 ≤ α) (hm : ∀ i w, 0 ≤ M i w)
    (had : ∀ i, Measurable[F i] (M i)) (i : ℕ) : Integrable (paid M α i) μ := by
  have hs : MeasurableSet (hit M α i) := F.le i _ (hit_adapted had α i)
  have hp : Measurable (paid M α i) := by
    exact Measurable.ite hs measurable_const (measurable_const.mul ((had i).mono (F.le i) le_rfl))
  refine (integrable_const (1:ℝ)).mono' hp.aestronglyMeasurable (Eventually.of_forall fun w => ?_)
  have hw := paid_bounds ha (hm i w)
  rw [Real.norm_eq_abs,abs_of_nonneg hw.1]
  exact hw.2

/-- The stopped exposure is bounded even when gains have no finite variance. -/
theorem paid_growth {K : ℝ} {i : ℕ} (ha : 0 < α) (hk : 0 ≤ K) (hd : 0 ≤ Δ)
    (hm : ∀ j w, 0 ≤ M j w) (had : ∀ j, Measurable[F j] (M j))
    (hl : ∀ w, L i w ∈ Icc 0 K) (hp : Measurable[F i] (L i))
    (hz : Integrable (Z i) μ) (hmean : ∀ᵐ w ∂μ, -Δ ≤ (μ[Z i|F i]) w)
    (step : ∀ w, M (i+1) w ≤ M i w * (1 - L i w * Z i w)) :
    (∫ w, paid M α (i+1) w ∂μ) ≤ (∫ w, paid M α i w ∂μ) * (1 + K*Δ) := by
  have hf : Measurable[F i] (exposure M L α i) :=
    ((measurable_const.mul (had i)).mul hp).indicator (hit_adapted had α i).compl
  have he (w : Ω) := stake_exposure ha.le hk (hm i w) (hl w)
  have hb : ∃ C, ∀ w, ‖exposure M L α i w‖ ≤ C := by
    refine ⟨K,fun w => ?_⟩
    rw [Real.norm_eq_abs,abs_of_nonneg (he w).1]
    exact (he w).2.trans (mul_le_of_le_one_left hk (paid_bounds ha.le (hm i w)).2)
  have hfa := (hf.mono (F.le i) le_rfl).aestronglyMeasurable (μ:=μ)
  have hi := paid_integrable (μ:=μ) ha.le hm had
  have hcomp : (∫ w, paid M α i w * (-(K*Δ)) ∂μ) ≤
      ∫ w, exposure M L α i w * Z i w ∂μ := by
    rw [integral_predictable (F.le i) hf hb hz]
    refine integral_mono_ae ((hi i).mul_const _)
      ((integrable_condExp (μ:=μ) (m:=F i) (f:=Z i)).bdd_mul hfa hb) ?_
    filter_upwards [hmean] with w hw
    change paid M α i w * (-(K*Δ)) ≤ exposure M L α i w * (μ[Z i|F i]) w
    have h₁ := mul_le_mul_of_nonneg_right (he w).2 hd
    have h₂ := mul_le_mul_of_nonneg_left hw (he w).1
    linarith
  rw [integral_mul_const] at hcomp
  have hx := hz.bdd_mul hfa hb
  refine (integral_mono (hi (i+1)) ((hi i).sub' hx)
    (fun w => pay_step ha.le (step w))).trans ?_
  rw [integral_sub (hi i) hx]
  linarith

variable {m n : ℕ}

/-- Every nonnegative adapted capital dominated stepwise by the raw multiplier
has this finite-horizon upper bound. The drift hypothesis ends at the deadline. -/
theorem capital_ceiling (ha : 0 < α) (hu : 0 < U) (hc : 0 ≤ c) (hd : 0 ≤ Δ)
    (hm : ∀ i w, 0 ≤ M i w) (had : ∀ i, Measurable[F i] (M i))
    (hi : ∀ w, M 0 w = 1)
    (hl : ∀ i < n, ∀ w, L i w ∈ Icc 0 (c/U)) (hp : ∀ i < n, Measurable[F i] (L i))
    (pilot : ∀ i < m, ∀ w, L i w = 0)
    (hz : ∀ i < n, Integrable (Z i) μ)
    (hmean : ∀ i < n, ∀ᵐ w ∂μ, -Δ ≤ (μ[Z i|F i]) w)
    (step : ∀ i < n, ∀ w, M (i+1) w ≤ M i w * (1 - L i w * Z i w)) :
    μ.real (hit M α n) ≤ min 1 (α * (1+c*Δ/U)^(n-m)) := by
  let G := 1+c*Δ/U
  have hG : 0 ≤ G := by unfold G; positivity
  have h (j : ℕ) (hj : j ≤ n) : (∫ w, paid M α j w ∂μ) ≤ α * G^(j-m) := by
    induction j with
    | zero =>
      have h₀ (w : Ω) : paid M α 0 w ≤ α := by
        unfold paid
        split
        · next h =>
          obtain ⟨t,ht,hx⟩ := h
          obtain rfl := Nat.eq_zero_of_le_zero ht
          simpa [hi] using hx
        · simp [hi]
      simpa using integral_mono (paid_integrable ha.le hm had 0)
        (integrable_const (μ:=μ) α) h₀
    | succ j ih =>
      have hj' : j < n := hj
      have hprev := ih hj'.le
      by_cases hwait : j < m
      · have hzero (w : Ω) : L j w ∈ Icc 0 (0:ℝ) := by simp [pilot j hwait w]
        have hnow := paid_growth ha (le_refl 0) hd hm had hzero (hp j hj')
          (hz j hj') (hmean j hj') (step j hj')
        simp only [zero_mul, add_zero, mul_one] at hnow
        rw [Nat.sub_eq_zero_of_le (Nat.succ_le_of_lt hwait)]
        rw [Nat.sub_eq_zero_of_le hwait.le] at hprev
        exact hnow.trans hprev
      · have hnow := paid_growth ha (div_nonneg hc hu.le) hd hm had (hl j hj') (hp j hj')
          (hz j hj') (hmean j hj') (step j hj')
        rw [show 1+c/U*Δ = G by unfold G; ring] at hnow
        rw [show j+1-m = (j-m)+1 by omega, pow_succ, ← mul_assoc]
        exact hnow.trans (mul_le_mul_of_nonneg_right hprev hG)
  refine le_min measureReal_le_one ?_
  have hs : MeasurableSet (hit M α n) := F.le n _ (hit_adapted had α n)
  rw [← integral_indicator_one hs]
  refine (integral_mono ((integrable_const (1:ℝ)).indicator hs)
    (paid_integrable ha.le hm had n) ?_).trans (h n le_rfl)
  intro w
  by_cases hh : w ∈ hit M α n
  · simp [paid,hh]
  · rw [indicator_of_notMem hh]
    exact (paid_bounds ha.le (hm n w)).1

/-- Product account in score units. Use the actual score for raw betting,
or its lower-clipped value for one-sided clipping. -/
def account (Y L : ℕ → Ω → ℝ) : ℕ → Ω → ℝ
  | 0 => fun _ => 1
  | j+1 => fun w => account Y L j w * (1 - L j w * Y j w)

theorem account_adapted (hz : ∀ i, Measurable[F (i+1)] (Z i))
    (hp : ∀ i, Measurable[F i] (L i)) (i : ℕ) :
    Measurable[F i] (account Z L i) := by
  induction i with
  | zero => exact measurable_const
  | succ i ih =>
    have h := F.mono (Nat.le_succ i)
    exact (ih.mono h le_rfl).mul
      (measurable_const.sub (((hp i).mono h le_rfl).mul (hz i)))

omit mΩ in
theorem account_nonneg (hu : 0 < U) (hc : c ≤ 1)
    (hl : ∀ i w, L i w ∈ Icc 0 (c/U)) (hz : ∀ i w, Z i w ≤ U)
    (i : ℕ) (w : Ω) : 0 ≤ account Z L i w := by
  induction i with
  | zero => exact zero_le_one
  | succ i ih =>
    exact mul_nonneg ih (sub_nonneg.mpr
      ((mul_le_mul_of_nonneg_left (hz i w) (hl i w).1).trans
      (((le_div_iff₀ hu).mp (hl i w).2).trans hc)))

omit mΩ in
theorem account_domination {Y : ℕ → Ω → ℝ} {w : Ω} (hu : 0 < U) (hc : c ≤ 1)
    (hl : ∀ i w, L i w ∈ Icc 0 (c/U))
    (hy : ∀ i < n, Z i w ≤ Y i w ∧ Y i w ≤ U) :
    ∀ j ≤ n, 0 ≤ account Y L j w ∧ account Y L j w ≤ account Z L j w := by
  intro j hj
  induction j with
  | zero => exact ⟨zero_le_one,le_rfl⟩
  | succ i ih =>
    have h := ih (Nat.le_of_succ_le hj)
    have hs := hy i hj
    have hy' : 0 ≤ 1 - L i w * Y i w := sub_nonneg.mpr
      ((mul_le_mul_of_nonneg_left hs.2 (hl i w).1).trans
      (((le_div_iff₀ hu).mp (hl i w).2).trans hc))
    have hf := sub_le_sub_left (mul_le_mul_of_nonneg_left hs.1 (hl i w).1) (1:ℝ)
    exact ⟨mul_nonneg h.1 hy',mul_le_mul h.2 hf hy' (h.1.trans h.2)⟩

/-- Finite-budget ceiling for a fixed witness under the conditional verification
law. The score has conditional mean at least -Δ and is bounded above by U.
The stake L is in score units. The first m stakes vanish, and m may be zero.
Y can be Z itself or any lower clipping between Z and U. -/
theorem betting_power_ceiling {Y : ℕ → Ω → ℝ}
    (ha : 0 < α) (hu : 0 < U) (hc : c ∈ Ico (0:ℝ) 1) (hd : 0 ≤ Δ)
    (hl : ∀ i w, L i w ∈ Icc 0 (c/U)) (hp : ∀ i, Measurable[F i] (L i))
    (pilot : ∀ i < m, ∀ w, L i w = 0)
    (hz : ∀ i < n, Integrable (Z i) μ) (had : ∀ i, Measurable[F (i+1)] (Z i))
    (hmean : ∀ i < n, ∀ᵐ w ∂μ, -Δ ≤ (μ[Z i|F i]) w)
    (hy : ∀ i < n, ∀ᵐ w ∂μ, Z i w ≤ Y i w ∧ Y i w ≤ U) :
    μ.real (hit (account Y L) α n) ≤ min 1 (α * (1+c*Δ/U)^(n-m)) := by
  let X := fun (i : ℕ) (w : Ω) => min (Z i w) U
  have hx (i) (hi : i < n) : X i =ᵐ[μ] Z i :=
    (hy i hi).mono fun _ h => min_eq_left (h.1.trans h.2)
  have hx' (i) (hi : i < n) : Integrable (X i) μ := (hz i hi).congr (hx i hi).symm
  have hxmean i (hi : i < n) : ∀ᵐ w ∂μ, -Δ ≤ (μ[X i|F i]) w := by
    filter_upwards [condExp_congr_ae (m:=F i) (hx i hi), hmean i hi] with w h₁ h₂
    rwa [h₁]
  have hxadapt (i) : Measurable[F (i+1)] (X i) := (had i).min measurable_const
  have hxupper (i) (w) : X i w ≤ U := min_le_right _ _
  have hraw := capital_ceiling ha hu hc.1 hd (account_nonneg hu hc.2.le hl hxupper)
    (account_adapted hxadapt hp) (fun _ => rfl) (fun i _ => hl i) (fun i _ => hp i)
    pilot hx' hxmean (fun _ _ _ => le_rfl)
  have hdom : hit (account Y L) α n ≤ᵐ[μ] hit (account X L) α n := by
    have hgood : ∀ᵐ w ∂μ, ∀ i < n, X i w ≤ Y i w ∧ Y i w ≤ U := by
      refine ae_all_iff.mpr fun i => ae_all_iff.mpr fun hi => ?_
      filter_upwards [hy i hi, hx i hi] with w h₁ h₂
      rwa [h₂]
    filter_upwards [hgood] with w hw
    rintro ⟨j,hj,h⟩
    exact ⟨j,hj,h.trans (mul_le_mul_of_nonneg_left
      (account_domination hu hc.2.le hl hw j hj).2 ha.le)⟩
  exact (ENNReal.toReal_mono (measure_ne_top μ _) (measure_mono_ae hdom)).trans hraw

/-- A stochastic cost set may miss its target. Conditional control on coverage
is written in mass form so that zero coverage has a well-defined meaning. -/
theorem covered_cost_error {A C : Set Ω} {η : ℝ} (ha : α ≤ 1)
    (hc : MeasurableSet C) (hmiss : μ.real Cᶜ ≤ η)
    (hcond : μ.real (A ∩ C) ≤ α * μ.real C) :
    μ.real A ≤ η + (1-η)*α := by
  have hs : A ⊆ (A ∩ C) ∪ Cᶜ := by
    intro w hw
    by_cases h : w ∈ C
    · exact Or.inl ⟨hw,h⟩
    · exact Or.inr h
  refine (measureReal_mono hs).trans ((measureReal_union_le _ _).trans ?_)
  have h := mul_le_mul_of_nonneg_left hmiss (sub_nonneg.mpr ha)
  rw [measureReal_compl hc,measureReal_univ_eq_one] at h ⊢
  linarith

/- The exponentiation loop uses one upward map for conversions and multiplications.
   No error-size estimate or monotonicity of the map is needed. -/

def capped (v f : ℝ) (k : ℕ) : ℝ := min 1 (v * f^k)

theorem capped_mono {v v' f f' : ℝ} (k : ℕ)
    (hv : 0 ≤ v) (hf : 0 ≤ f) (hv' : v ≤ v') (hf' : f ≤ f') :
    capped v f k ≤ capped v' f' k :=
  min_le_min le_rfl (mul_le_mul hv' (pow_le_pow_left₀ hf hf' k)
    (pow_nonneg hf k) (hv.trans hv'))

theorem cap_accumulator {v f : ℝ} (k : ℕ) (hf : 1 ≤ f) :
    capped (min 1 v) f k = capped v f k := by
  rcases le_total v 1 with hv | hv
  · rw [min_eq_right hv]
  · have hpow : 1 ≤ f^k := one_le_pow₀ hf
    unfold capped
    rw [min_eq_left hv,one_mul,min_eq_left hpow,
      min_eq_left (one_le_mul_of_one_le_of_one_le hv hpow)]

theorem cap_factor {v f b : ℝ} (k : ℕ) (ha : α ∈ Ioc (0:ℝ) 1)
    (hv : α ≤ v) (hb : 1/α ≤ b) :
    capped v (min b f) k = capped v f k := by
  rcases le_total f b with hf | hf
  · rw [min_eq_right hf]
  rw [min_eq_left hf]
  cases k with
  | zero => simp [capped]
  | succ k =>
    have hb' : 1 ≤ b := by
      refine le_trans ?_ hb
      rw [le_div_iff₀ ha.1,one_mul]
      exact ha.2
    have hprod : 1 ≤ v * b := by
      have h := (div_le_iff₀ ha.1).mp hb
      rw [mul_comm] at h
      exact h.trans (mul_le_mul_of_nonneg_right hv (zero_le_one.trans hb'))
    have hpow : 1 ≤ v*b^(k+1) := by
      rw [pow_succ',← mul_assoc]
      exact one_le_mul_of_one_le_of_one_le hprod (one_le_pow₀ hb')
    have hpow' : 1 ≤ v*f^(k+1) :=
      hpow.trans (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (zero_le_one.trans hb') hf _) (ha.1.le.trans hv))
    unfold capped
    rw [min_eq_left hpow,min_eq_left hpow']

/-- At an odd exponent one extra factor is included in the accumulator. -/
def oddProduct (v f : ℝ) (k : ℕ) := if k % 2 = 1 then v*f else v

theorem halve_exponent (v f : ℝ) (k : ℕ) :
    capped v f k = capped (oddProduct v f k) (f*f) (k/2) := by
  unfold capped oddProduct
  rw [← sq,← pow_mul]
  split
  · next h =>
    rw [mul_assoc,← pow_succ',show 2*(k/2)+1 = k by omega]
  · next h =>
    rw [show 2*(k/2) = k by omega]

def nextValue (up : ℝ → ℝ) (v f : ℝ) (k : ℕ) :=
  if k % 2 = 1 then min 1 (up (v*f)) else v

def squareLoop (up : ℝ → ℝ) (b : ℝ) (k : ℕ) (v f : ℝ) : ℝ :=
  if k = 0 then min 1 v else
    squareLoop up b (k/2) (nextValue up v f k) (min b (up (f*f)))
termination_by k
decreasing_by omega

theorem squareLoop_bounds {up : ℝ → ℝ} (hr : ∀ x ≥ 0, x ≤ up x)
    (ha : α ∈ Ioc (0:ℝ) 1) {b : ℝ} (hb : 1/α ≤ b) (k : ℕ)
    (v f : ℝ) (hv : α ≤ v) (hf : 1 ≤ f) :
    capped v f k ≤ squareLoop up b k v f ∧ squareLoop up b k v f ≤ 1 := by
  induction k using Nat.strong_induction_on generalizing v f with
  | h k ih =>
    rw [squareLoop]
    split
    · next h => simp [h,capped]
    · next h =>
      have hv₀ := ha.1.le.trans hv
      have hf₀ := zero_le_one.trans hf
      have hmul : v ≤ v*f := le_mul_of_one_le_right hv₀ hf
      have hv' : α ≤ nextValue up v f k := by
        unfold nextValue
        split
        · exact le_min ha.2 (hv.trans (hmul.trans (hr _ (hv₀.trans hmul))))
        · exact hv
      have hb' : 1 ≤ b := by
        refine le_trans ?_ hb
        rw [le_div_iff₀ ha.1,one_mul]
        exact ha.2
      have hsq : 1 ≤ f*f := one_le_mul_of_one_le_of_one_le hf hf
      have hround := hr _ (zero_le_one.trans hsq)
      have hf' := le_min hb' (hsq.trans hround)
      have ih' := ih (k/2) (by omega) _ _ hv' hf'
      refine ⟨le_trans ?_ ih'.1, ih'.2⟩
      rw [halve_exponent v f k,cap_factor _ ha hv' hb]
      unfold nextValue oddProduct
      split
      · rw [cap_accumulator _ (hsq.trans hround)]
        exact capped_mono _ (hv₀.trans hmul) (zero_le_one.trans hsq)
          (hr _ (hv₀.trans hmul)) hround
      · exact capped_mono _ hv₀ (zero_le_one.trans hsq) le_rfl hround

/-- No further squaring is needed when the final bit has been consumed. -/
theorem squareLoop_last (up : ℝ → ℝ) (b v f : ℝ) :
    squareLoop up b 1 v f = min 1 (up (v*f)) := by
  rw [squareLoop,if_neg (by decide : 1 ≠ (0:ℕ))]
  rw [show 1/2 = (0:ℕ) by decide,squareLoop,if_pos rfl]
  simp [nextValue]

def roundedCeiling (up : ℝ → ℝ) (α U c Δ : ℝ) (n m : ℕ) : ℝ :=
  if n-m = 0 ∨ Δ = 0 ∨ c = 0 then min 1 (up α) else
    let b := up (1/α)
    squareLoop up b (n-m) (up α) (min b (up (1+c*Δ/U)))

/-- Real-arithmetic contract of the capped, upward-rounded calculator. -/
theorem rounded_ceiling_bounds {up : ℝ → ℝ} (hr : ∀ x ≥ 0, x ≤ up x)
    (ha : α ∈ Ioc (0:ℝ) 1) (hu : 0 < U) (hc : 0 ≤ c) (hd : 0 ≤ Δ) (n m : ℕ) :
    min 1 (α * (1+c*Δ/U)^(n-m)) ≤ roundedCeiling up α U c Δ n m ∧
      roundedCeiling up α U c Δ n m ≤ 1 := by
  have hv := hr α ha.1.le
  unfold roundedCeiling
  split
  · next h =>
    have hx : (1+c*Δ/U)^(n-m) = 1 := by
      rcases h with h | h | h <;> simp [h]
    rw [hx,mul_one]
    exact ⟨min_le_min le_rfl hv,min_le_left _ _⟩
  · have hb := hr (1/α) (one_div_nonneg.mpr ha.1.le)
    have hb' : 1 ≤ up (1/α) := by
      refine le_trans ?_ hb
      rw [le_div_iff₀ ha.1,one_mul]
      exact ha.2
    have hf : 1 ≤ 1+c*Δ/U := le_add_of_nonneg_right (by positivity)
    have hf' := hr _ (zero_le_one.trans hf)
    have hh := squareLoop_bounds hr ha hb (n-m) _ _ hv (le_min hb' (hf.trans hf'))
    rw [cap_factor _ ha hv hb] at hh
    exact ⟨(capped_mono _ ha.1.le (zero_le_one.trans hf) hv hf').trans hh.1,hh.2⟩

/-- Raw settlement uses Y = Z. Any nonnegative clipping magnitude also fits. -/
theorem clipped_score_bound {z B : ℝ} (hu : 0 ≤ U) (hz : z ≤ U) (hb : 0 ≤ B) :
    z ≤ max z (-B) ∧ max z (-B) ≤ U :=
  ⟨le_max_left _ _, max_le hz ((neg_nonpos.mpr hb).trans hu)⟩

/-- An approval must imply passage at the chosen witness cost. The bound
holds for a conservative certificate and for the crossing event itself. -/
theorem certified_power_upper {Y : ℕ → Ω → ℝ} {up : ℝ → ℝ} {E : Set Ω}
    (hr : ∀ x ≥ 0, x ≤ up x)
    (ha : α ∈ Ioc (0:ℝ) 1) (hu : 0 < U) (hc : c ∈ Ico (0:ℝ) 1) (hd : 0 ≤ Δ)
    (hl : ∀ i w, L i w ∈ Icc 0 (c/U)) (hp : ∀ i, Measurable[F i] (L i))
    (pilot : ∀ i < m, ∀ w, L i w = 0)
    (hz : ∀ i < n, Integrable (Z i) μ) (had : ∀ i, Measurable[F (i+1)] (Z i))
    (hmean : ∀ i < n, ∀ᵐ w ∂μ, -Δ ≤ (μ[Z i|F i]) w)
    (hy : ∀ i < n, ∀ᵐ w ∂μ, Z i w ≤ Y i w ∧ Y i w ≤ U)
    (hE : E ⊆ hit (account Y L) α n) :
    μ.real E ≤ roundedCeiling up α U c Δ n m ∧ roundedCeiling up α U c Δ n m ≤ 1 := by
  have h := betting_power_ceiling ha.1 hu hc hd hl hp pilot hz had hmean hy
  have h' := rounded_ceiling_bounds hr ha hu hc.1 hd n m
  exact ⟨(measureReal_mono hE).trans (h.trans h'.1),h'.2⟩

end Certification.Power
