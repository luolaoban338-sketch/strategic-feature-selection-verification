import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Probability.Martingale.OptionalStopping
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum

open MeasureTheory Set Filter
open scoped MeasureTheory ENNReal
noncomputable section
namespace SFS.Detection

/-! # Exponential control with predictable gates

The gate at i is decided before increment i. Its value can depend on the
entire observed history. The statement allows a different filtration for
each of the two scale sums and for the verification account.
-/
variable {Ω : Type*} {𝓐 : MeasurableSpace Ω} {μ : Measure Ω}
variable {ℱ : Filtration ℕ 𝓐} {X : ℕ → Ω → ℝ} {G : ℕ → Set Ω}
variable {N : ℕ} {r : ℝ}

def through (G : ℕ → Set Ω) (j : ℕ) : Set Ω := {ω | ∀ i < j, ω ∈ G i}

lemma through_succ (G : ℕ → Set Ω) (j : ℕ) :
    through G (j+1) = through G j ∩ G j := by
  ext ω
  simp [through, Nat.forall_lt_succ_right]

def step (X : ℕ → Ω → ℝ) (j : ℕ) (ω : Ω) : ℝ :=
  Real.exp (X (j+1) ω - X j ω)

def mass (X : ℕ → Ω → ℝ) (G : ℕ → Set Ω) (j : ℕ) : Ω → ℝ :=
  (through G j).indicator (fun ω => Real.exp (X j ω))

structure LogControl (μ : Measure Ω) (ℱ : Filtration ℕ 𝓐)
    (X : ℕ → Ω → ℝ) (G : ℕ → Set Ω) (N : ℕ) (r : ℝ) : Prop where
  start : ∀ ω, X 0 ω = 0
  adapted : ∀ i ≤ N, Measurable[ℱ i] (X i)
  predictable : ∀ i < N, MeasurableSet[ℱ i] (G i)
  bounded : ∃ B : ℝ, ∀ i < N, ∀ ω, X (i+1) ω - X i ω ≤ B
  cond : ∀ i < N, ∀ᵐ ω ∂μ, ω ∈ G i → μ[step X i | ℱ i] ω ≤ Real.exp r

namespace LogControl
variable (h : LogControl μ ℱ X G N r)
include h

lemma measurable_X {i : ℕ} (hi : i ≤ N) : Measurable (X i) :=
  (h.adapted i hi).mono (ℱ.le i) le_rfl

lemma through_meas {i : ℕ} (hi : i ≤ N) : MeasurableSet[ℱ i] (through G i) := by
  induction i with
  | zero =>
    have hz : through G 0 = Set.univ := by ext; simp [through]
    rw [hz]
    exact MeasurableSet.univ
  | succ i ih =>
    rw [through_succ]
    exact ℱ.mono (Nat.le_succ i) _ ((ih (Nat.le_of_succ_le hi)).inter (h.predictable i hi))

variable [IsProbabilityMeasure μ]

lemma step_int {i : ℕ} (hi : i < N) : Integrable (step X i) μ := by
  obtain ⟨B, hB⟩ := h.bounded
  apply (integrable_const (μ := μ) (Real.exp B)).mono'
  · exact (((h.measurable_X hi).sub (h.measurable_X hi.le)).exp).aestronglyMeasurable
  · exact ae_of_all μ fun ω => by
      rw [Real.norm_eq_abs, step, abs_of_pos (Real.exp_pos _)]
      exact Real.exp_monotone (hB i hi ω)

lemma mass_int {i : ℕ} (hi : i ≤ N) : Integrable (mass X G i) μ := by
  obtain ⟨B, hB⟩ := h.bounded
  have hx : ∀ j ≤ N, ∀ ω, X j ω ≤ (j : ℝ)*B := by
    intro j hj ω
    induction j with
    | zero => simp [h.start]
    | succ j ih =>
      rw [Nat.cast_succ]
      linarith [ih (Nat.le_of_succ_le hj), hB j hj ω]
  apply Integrable.indicator _ (ℱ.le i _ (h.through_meas hi))
  apply (integrable_const (μ := μ) (Real.exp ((i : ℝ)*B))).mono'
  · exact (h.measurable_X hi).exp.aestronglyMeasurable
  · exact ae_of_all μ fun ω => by
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
      exact Real.exp_monotone (hx i hi ω)

lemma integral_step {i : ℕ} (hi : i < N) :
    (∫ ω, mass X G (i+1) ω ∂μ) ≤ (∫ ω, mass X G i ω ∂μ) * Real.exp r := by
  let f := (through G (i+1)).indicator (fun ω => Real.exp (X i ω))
  have hm : StronglyMeasurable[ℱ i] f := by
    unfold f
    rw [through_succ]
    exact (h.adapted i hi.le).exp.stronglyMeasurable.indicator
      ((h.through_meas hi.le).inter (h.predictable i hi))
  have heq : f * step X i = mass X G (i+1) := by
    ext ω
    by_cases hw : ω ∈ through G (i+1)
    · simp only [Pi.mul_apply, f, step, mass, Set.indicator_of_mem hw]
      rw [← Real.exp_add]
      congr 1
      ring
    · simp [f, mass, hw]
  have hfg : Integrable (f * step X i) μ := heq.symm ▸ h.mass_int hi
  calc
    _ = ∫ ω, μ[f * step X i | ℱ i] ω ∂μ := by
      rw [integral_condExp (ℱ.le i), heq]
    _ ≤ ∫ ω, mass X G i ω * Real.exp r ∂μ := by
      refine integral_mono_ae integrable_condExp ((h.mass_int hi.le).mul_const _) ?_
      filter_upwards [condExp_mul_of_stronglyMeasurable_left hm hfg (h.step_int hi),
        h.cond i hi] with ω hω hcond
      rw [hω, Pi.mul_apply]
      unfold f mass
      rw [through_succ]
      by_cases hp : ω ∈ through G i
      · by_cases hg : ω ∈ G i
        · simp only [Set.indicator_of_mem hp,
            Set.indicator_of_mem (show ω ∈ through G i ∩ G i from ⟨hp,hg⟩)]
          exact mul_le_mul_of_nonneg_left (hcond hg) (Real.exp_pos _).le
        · simp [hp, hg]
          positivity
      · simp [hp]
    _ = _ := integral_mul_const _ _

theorem prefix_moment {i : ℕ} (hi : i ≤ N) :
    (∫ ω, mass X G i ω ∂μ) ≤ Real.exp ((i : ℝ) * r) := by
  induction i with
  | zero =>
    have hz : mass X G 0 = (fun _ => (1 : ℝ)) := by
      ext ω
      simp [mass, through, h.start]
    simp [hz]
  | succ i ih =>
    calc
      _ ≤ _ := h.integral_step hi
      _ ≤ Real.exp ((i : ℝ)*r) * Real.exp r :=
        mul_le_mul_of_nonneg_right (ih (Nat.le_of_succ_le hi)) (Real.exp_pos _).le
      _ = _ := by rw [← Real.exp_add, Nat.cast_succ, add_mul, one_mul]

theorem prefix_tail {i : ℕ} (hi : i ≤ N) {A : Set Ω}
    (hA : MeasurableSet A) (d : ℝ)
    (hs : ∀ ω ∈ A, ω ∈ through G i ∧ d ≤ X i ω) :
    μ.real A ≤ Real.exp ((i : ℝ)*r - d) := by
  rw [Real.exp_sub, le_div_iff₀ (Real.exp_pos d)]
  calc
    _ = ∫ ω, A.indicator (fun _ => Real.exp d) ω ∂μ := by
      rw [integral_indicator hA, setIntegral_const, smul_eq_mul]
    _ ≤ ∫ ω, mass X G i ω ∂μ := by
      refine integral_mono ((integrable_const _).indicator hA) (h.mass_int hi) ?_
      intro ω
      by_cases ha : ω ∈ A
      · obtain ⟨hg,hx⟩ := hs ω ha
        simp only [Set.indicator_of_mem ha, mass, Set.indicator_of_mem hg]
        exact Real.exp_monotone hx
      · rw [Set.indicator_of_notMem ha]
        exact Set.indicator_nonneg (fun _ _ => (Real.exp_pos _).le) ω
    _ ≤ _ := h.prefix_moment hi
end LogControl

/-! The pathwise bracket uses the actual selection cut, including equality. -/
def bracket (stake : ℕ → Ω → ℝ) (lo hi : ℝ) (j : ℕ) : Set Ω :=
  {ω | lo ≤ stake j ω ∧ stake j ω ≤ hi}

structure History (S : ℕ → ℝ → Ω → ℝ) (stake : ℕ → Ω → ℝ)
    (m k : ℕ) (cap R : ℝ) : Prop where
  time : ∀ t ω, Monotone (fun i => S i t ω)
  limit : ∀ i < k, ∀ ω, stake i ω ≤ cap
  cut : ∀ i < k, ∀ ω t, 0 ≤ t → t ≤ cap → (t ≤ stake i ω ↔ S (m+i) t ω ≤ R)

variable {S : ℕ → ℝ → Ω → ℝ} {stake : ℕ → Ω → ℝ}
variable {m k : ℕ} {lo hi cap R : ℝ}

theorem History.bracket_all (hist : History S stake m k cap R)
    (hlo : lo ∈ Set.Icc 0 cap) (hhi : hi ∈ Set.Icc 0 cap) {ω : Ω}
    (ha : S (m+k) lo ω ≤ R) (hb : hi = cap ∨ R < S m hi ω) :
    ω ∈ through (bracket stake lo hi) k := by
  intro i hi'
  constructor
  · apply (hist.cut i hi' ω lo hlo.1 hlo.2).mpr
    exact le_trans (hist.time lo ω (Nat.add_le_add_left hi'.le m)) ha
  · rcases hb with heq | hgt
    · rw [heq]
      exact hist.limit i hi' ω
    · have hlt := lt_of_lt_of_le hgt (hist.time hi ω (Nat.le_add_right m i))
      have hn : ¬ hi ≤ stake i ω :=
        fun h => hlt.not_ge ((hist.cut i hi' ω hi hhi.1 hhi.2).mp h)
      exact (lt_of_not_ge hn).le

def noGate (_i : ℕ) : Set Ω := Set.univ

def lowerFailure (S : ℕ → ℝ → Ω → ℝ) (lo R : ℝ) (n : ℕ) : Set Ω :=
  {ω | R < S n lo ω}

def upperFailure (S : ℕ → ℝ → Ω → ℝ) (hi cap R : ℝ) (m : ℕ) : Set Ω :=
  {ω | hi ≠ cap ∧ S m hi ω ≤ R}

variable [IsProbabilityMeasure μ]

theorem lower_scale_bound {n : ℕ} {a v L : ℝ}
    (ha : 1 ≤ a) (hv : (n : ℝ)*v ≤ L)
    (ctl : LogControl μ ℱ (fun j => S j lo) noGate n ((a-1)*v)) :
    μ.real (lowerFailure S lo (a*L) n) ≤ Real.exp (-L) := by
  have hset : MeasurableSet (lowerFailure S lo (a*L) n) :=
    measurableSet_lt measurable_const (ctl.measurable_X le_rfl)
  apply (ctl.prefix_tail le_rfl hset (a*L) (fun ω h => ⟨fun _ _ => trivial, h.le⟩)).trans
  apply Real.exp_monotone
  linarith [mul_le_mul_of_nonneg_left hv (sub_nonneg.mpr ha)]

theorem upper_scale_bound {a b v L : ℝ}
    (ctl : hi ≠ cap → LogControl μ ℱ (fun j ω => -S j hi ω) noGate m (-b*v))
    (price : hi ≠ cap → (a+1)*L ≤ (m : ℝ)*b*v) :
    μ.real (upperFailure S hi cap (a*L) m) ≤ Real.exp (-L) := by
  by_cases hc : hi = cap
  · have he : upperFailure S hi cap (a*L) m = ∅ := by
      ext ω
      simp [upperFailure, hc]
    rw [he, measureReal_empty]
    exact (Real.exp_pos _).le
  · have hset : MeasurableSet (upperFailure S hi cap (a*L) m) := by
      have he : upperFailure S hi cap (a*L) m = {ω | -(a*L) ≤ -S m hi ω} := by
        ext ω
        simp [upperFailure, hc]
      rw [he]
      exact measurableSet_le measurable_const ((ctl hc).measurable_X le_rfl)
    apply ((ctl hc).prefix_tail le_rfl hset (-(a*L))
      (fun ω h => ⟨fun _ _ => trivial, neg_le_neg h.2⟩)).trans
    apply Real.exp_monotone
    linarith [price hc]

theorem upper_price {a b H L ρ v : ℝ}
    (hb : 0 ≤ b) (hv : 0 ≤ v)
    (split : ρ*((m+k : ℕ) : ℝ) ≤ (m : ℝ))
    (design : ρ*b*H = a+1) (sat : ((m+k : ℕ) : ℝ)*v = H*L) :
    (a+1)*L ≤ (m : ℝ)*b*v := by
  calc
    _ = ρ*b*(H*L) := by rw [← design]; ring
    _ = ρ*((m+k : ℕ) : ℝ)*b*v := by rw [← sat]; ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right split hb) hv

theorem inverse_wealth_bound {W : ℕ → Ω → ℝ} {s D price share : ℝ}
    (hs : 0 < s) (hb : 0 < share)
    (ctl : LogControl μ ℱ (fun j ω => -s*W j ω) G k (-price))
    (cost : s*D-Real.log share ≤ (k : ℝ)*price) :
    μ.real (through G k ∩ {ω | W k ω < D}) ≤ share := by
  have hset : MeasurableSet {ω | W k ω < D} := by
    have he : {ω | W k ω < D} = {ω | -s*D < -s*W k ω} := by
      ext ω
      simp only [Set.mem_setOf_eq, neg_mul, neg_lt_neg_iff, mul_lt_mul_iff_right₀ hs]
    rw [he]
    exact measurableSet_lt measurable_const (ctl.measurable_X le_rfl)
  have hg := ℱ.le k _ (ctl.through_meas le_rfl)
  apply (ctl.prefix_tail le_rfl (hg.inter hset) (-s*D)
    (fun ω h => ⟨h.1, mul_le_mul_of_nonpos_left (le_of_lt h.2) (neg_nonpos.mpr hs.le)⟩)).trans
  exact (Real.exp_monotone (show (k : ℝ)* -price - -s*D ≤ Real.log share by
    linarith)).trans (Real.exp_log hb).le

/-! The moment estimates for the two scale events start from bounded summands
with constant conditional means. No exponential-moment inequality is assumed. -/
def inc (T : ℕ → Ω → ℝ) (i : ℕ) (ω : Ω) : ℝ := T (i+1) ω - T i ω

structure Scale (μ : Measure Ω) (ℱ : Filtration ℕ 𝓐)
    (T : ℕ → Ω → ℝ) (N : ℕ) (v : ℝ) : Prop where
  start : ∀ ω, T 0 ω = 0
  adapted : ∀ i ≤ N, Measurable[ℱ i] (T i)
  unit : ∀ i < N, ∀ ω, inc T i ω ∈ Set.Icc 0 1
  mean : ∀ i < N, ∀ᵐ ω ∂μ, μ[inc T i | ℱ i] ω = v

lemma chord (q : ℝ) {y : ℝ} (hy : y ∈ Set.Icc 0 1) :
    Real.exp (q*y) ≤ 1+(Real.exp q-1)*y := by
  have tangent (v : ℝ) : Real.exp (q*y) * (v-q*y+1) ≤ Real.exp v := by
    apply (mul_le_mul_of_nonneg_left (Real.add_one_le_exp (v-q*y))
      (Real.exp_pos (q*y)).le).trans
    rw [← Real.exp_add, add_sub_cancel]
  have h0 := tangent 0
  rw [Real.exp_zero] at h0
  linarith [mul_le_mul_of_nonneg_left h0 (sub_nonneg.mpr hy.2),
    mul_le_mul_of_nonneg_left (tangent q) hy.1]

theorem Scale.tilt {T : ℕ → Ω → ℝ} {q v : ℝ} (h : Scale μ ℱ T N v)
    (hq : q ≤ 1) :
    LogControl μ ℱ (fun i ω => q*T i ω) noGate N ((Real.exp q-1)*v) := by
  let X := fun i ω => q*T i ω
  have hm (i : ℕ) (hi : i ≤ N) : Measurable (T i) := (h.adapted i hi).mono (ℱ.le i) le_rfl
  have hinc (i : ℕ) (ω : Ω) : X (i+1) ω - X i ω = q*inc T i ω := by
    simp only [X, inc, mul_sub]
  have bound (i : ℕ) (hi : i < N) (ω : Ω) : X (i+1) ω - X i ω ≤ 1 := by
    rw [hinc]
    exact (mul_le_of_le_one_left (h.unit i hi ω).1 hq).trans (h.unit i hi ω).2
  refine ⟨fun ω => by simp [h.start], fun i hi => measurable_const.mul (h.adapted i hi),
    fun _ _ => MeasurableSet.univ, ⟨1, bound⟩, ?_⟩
  intro i hi
  let c := Real.exp q-1
  have hmg : Measurable (inc T i) := (hm _ hi).sub (hm _ hi.le)
  have hg : Integrable (inc T i) μ := by
    apply (integrable_const (μ := μ) (1 : ℝ)).mono' hmg.aestronglyMeasurable
    exact ae_of_all μ fun ω => by
      rw [Real.norm_eq_abs, abs_of_nonneg (h.unit i hi ω).1]
      exact (h.unit i hi ω).2
  have hf : Integrable (step X i) μ := by
    apply (integrable_const (μ := μ) (Real.exp 1)).mono'
    · have he : step X i = (fun ω => Real.exp (q*inc T i ω)) := by ext; simp [step, hinc]
      rw [he]
      exact (measurable_const.mul hmg).exp.aestronglyMeasurable
    · exact ae_of_all μ fun ω => by
        rw [Real.norm_eq_abs, step, abs_of_pos (Real.exp_pos _)]
        exact Real.exp_monotone (bound i hi ω)
  have hc : Integrable (c • inc T i) μ := hg.const_mul c
  have hone : Integrable (fun _ : Ω => (1 : ℝ)) μ := integrable_const _
  have hdom : step X i ≤ᵐ[μ] (fun _ : Ω => (1 : ℝ)) + c • inc T i := by
    apply ae_of_all
    intro ω
    rw [step, hinc]
    exact chord q (h.unit i hi ω)
  filter_upwards [condExp_mono (m := ℱ i) hf (hone.add hc) hdom, condExp_add hone hc (ℱ i),
    condExp_smul (μ := μ) c (inc T i) (ℱ i), h.mean i hi] with ω hle heq hmul hmean
  intro _
  apply hle.trans
  rw [heq, Pi.add_apply, condExp_const (ℱ.le i), hmul, Pi.smul_apply, hmean, smul_eq_mul]
  simpa [add_comm, c] using Real.add_one_le_exp (c*v)

theorem Scale.pos {T : ℕ → Ω → ℝ} {v : ℝ} (h : Scale μ ℱ T N v) :
    LogControl μ ℱ T noGate N ((Real.exp 1-1)*v) := by
  simpa using h.tilt (le_refl (1 : ℝ))

theorem Scale.neg {T : ℕ → Ω → ℝ} {v : ℝ} (h : Scale μ ℱ T N v) :
    LogControl μ ℱ (fun i ω => -T i ω) noGate N (-(1-Real.exp (-1))*v) := by
  simpa [neg_sub] using h.tilt (q := -1) (by norm_num)

/-! W denotes cumulative log wealth, measured on the active clock.
J is the per-step error charge (K_s times the moment scale times the
appropriate power of v at the current stake). The one-step distributional
inequality and its deterministic price enter separately. -/
structure Account (μ : Measure Ω) (ℱ : Filtration ℕ 𝓐)
    (W stake J : ℕ → Ω → ℝ) (k : ℕ) (lo hi s Δ : ℝ) : Prop where
  start : ∀ ω, W 0 ω = 0
  adapted : ∀ i ≤ k, Measurable[ℱ i] (W i)
  stake_past : ∀ i < k, Measurable[ℱ i] (stake i)
  floor : ∃ b : ℝ, ∀ i < k, ∀ ω, b ≤ W (i+1) ω - W i ω
  inverse : ∀ i < k, ∀ᵐ ω ∂μ, ω ∈ bracket stake lo hi i →
    μ[step (fun j u => -s*W j u) i | ℱ i] ω ≤ 1-s*stake i ω*(Δ-J i ω)

variable {W J : ℕ → Ω → ℝ} {s Δ price : ℝ}

omit [IsProbabilityMeasure μ] in
theorem Account.control (h : Account μ ℱ W stake J k lo hi s Δ) (hs : 0 < s)
    (hgap : ∀ i < k, ∀ ω, ω ∈ bracket stake lo hi i → price ≤ s*stake i ω*(Δ-J i ω)) :
    LogControl μ ℱ (fun j ω => -s*W j ω) (bracket stake lo hi) k (-price) := by
  refine ⟨fun ω => by simp [h.start], fun i hi' => measurable_const.mul (h.adapted i hi'),
    ?_, ?_, ?_⟩
  · intro i hit
    exact (measurableSet_le measurable_const (h.stake_past i hit)).inter
      (measurableSet_le (h.stake_past i hit) measurable_const)
  · obtain ⟨b, hb⟩ := h.floor
    refine ⟨-s*b, fun i hit ω => ?_⟩
    rw [← mul_sub]
    exact mul_le_mul_of_nonpos_left (hb i hit ω) (neg_nonpos.mpr hs.le)
  · intro i hit
    filter_upwards [h.inverse i hit] with ω hω
    intro hg
    linarith [hω hg, hgap i hit ω hg, Real.add_one_le_exp (-price)]

def hit (W : ℕ → Ω → ℝ) (k : ℕ) (D : ℝ) : Set Ω :=
  {ω | ∃ i ≤ k, D ≤ W i ω}

omit [IsProbabilityMeasure μ] in
theorem Account.hit_meas (h : Account μ ℱ W stake J k lo hi s Δ) (D : ℝ) :
    MeasurableSet (hit W k D) := by
  have he : hit W k D = ⋃ i : Fin (k+1), {ω | D ≤ W i ω} := by
    ext ω
    simp only [hit, Set.mem_setOf_eq, Set.mem_iUnion]
    constructor
    · rintro ⟨i,hi',hw⟩
      exact ⟨⟨i, Nat.lt_succ_of_le hi'⟩, hw⟩
    · rintro ⟨i,hw⟩
      exact ⟨i, Nat.le_of_lt_succ i.isLt, hw⟩
  rw [he]
  exact MeasurableSet.iUnion fun i =>
    measurableSet_le measurable_const ((h.adapted i (Nat.le_of_lt_succ i.isLt)).mono
      (ℱ.le i) le_rfl)

theorem History.miss_subset {D : ℝ}
    (hist : History S stake m k cap R) (hlo : lo ∈ Set.Icc 0 cap)
    (hhi : hi ∈ Set.Icc 0 cap) :
    (hit W k D)ᶜ ⊆ lowerFailure S lo R (m+k) ∪ upperFailure S hi cap R m ∪
      (through (bracket stake lo hi) k ∩ {ω | W k ω < D}) := by
  intro ω hmiss
  by_cases hl : R < S (m+k) lo ω
  · exact Or.inl (Or.inl hl)
  by_cases hu : hi = cap ∨ R < S m hi ω
  · exact Or.inr ⟨hist.bracket_all hlo hhi (le_of_not_gt hl) hu,
      lt_of_not_ge (fun he => hmiss ⟨k, le_rfl, he⟩)⟩
  · exact Or.inl (Or.inr ⟨fun he => hu (Or.inl he),
      le_of_not_gt (fun hgt => hu (Or.inr hgt))⟩)

/-- Detection at the specified deadline on an arbitrary probability space.
The two endpoint processes are S at the two deterministic stakes. The
account's filtration may already contain the complete pilot at time zero.
The upper-scale constraints disappear when the endpoint is the cap. -/
theorem deadline_power {ℱₗ ℱₕ ℱw : Filtration ℕ 𝓐}
    {α β share L ρ H vl vh : ℝ}
    (hα : α ∈ Set.Ioo 0 1) (hshare : 0 < share) (hβ : β = share+share+share)
    (hL : L = -Real.log (α*share))
    (hs : 0 < s)
    (hlo : lo ∈ Set.Icc 0 cap) (hhi : hi ∈ Set.Icc 0 cap)
    (hist : History S stake m k cap (Real.exp 1*L))
    (cl : Scale μ ℱₗ (fun i => S i lo) (m+k) vl)
    (pl : ((m+k : ℕ) : ℝ)*vl ≤ L)
    (ch : hi ≠ cap → Scale μ ℱₕ (fun i => S i hi) m vh)
    (ph : hi ≠ cap → 0 ≤ vh ∧ ((m+k : ℕ) : ℝ)*vh = H*L)
    (split : ρ*((m+k : ℕ) : ℝ) ≤ (m : ℝ))
    (design : ρ*(1-Real.exp (-1))*H = Real.exp 1+1)
    (ac : Account μ ℱw W stake J k lo hi s Δ)
    (gap : ∀ i < k, ∀ ω, ω ∈ bracket stake lo hi i → price ≤ s*stake i ω*(Δ-J i ω))
    (cost : s*(-Real.log α)-Real.log share ≤ (k : ℝ)*price) :
    1-β ≤ μ.real (hit W k (-Real.log α)) := by
  have ha : 1 ≤ Real.exp 1 := by linarith [Real.add_one_le_exp 1]
  have hb : 0 ≤ 1-Real.exp (-1) :=
    sub_nonneg.mpr (Real.exp_le_one_iff.mpr (by norm_num))
  have low := lower_scale_bound ha pl cl.pos
  have high := upper_scale_bound (S := S) (hi := hi) (cap := cap)
    (fun hne => (ch hne).neg)
    (fun hne => upper_price hb (ph hne).1 split design (ph hne).2)
  have inv := inverse_wealth_bound hs hshare (ac.control hs gap) cost
  have share_bound : Real.exp (-L) ≤ share := by
    rw [hL, neg_neg, Real.exp_log (mul_pos hα.1 hshare)]
    exact mul_le_of_le_one_left hshare.le hα.2.le
  let A := lowerFailure S lo (Real.exp 1*L) (m+k)
  let B := upperFailure S hi cap (Real.exp 1*L) m
  let C := through (bracket stake lo hi) k ∩ {ω | W k ω < -Real.log α}
  have hm : μ.real (hit W k (-Real.log α))ᶜ ≤ β := by
    calc
      _ ≤ μ.real (A ∪ B ∪ C) := measureReal_mono (hist.miss_subset hlo hhi)
      _ ≤ μ.real (A ∪ B) + μ.real C := measureReal_union_le _ _
      _ ≤ μ.real A + μ.real B + μ.real C :=
        add_le_add_right (measureReal_union_le _ _) _
      _ ≤ share+share+share :=
        add_le_add (add_le_add (low.trans share_bound) (high.trans share_bound)) inv
      _ = β := hβ.symm
  rw [measureReal_compl (ac.hit_meas _)] at hm
  have hprob : μ.real univ = 1 := by simp
  linarith



/-! ## Constructing the historical stake

The score stream starts at index zero. The active index i sees exactly
the first m+i scores. The construction does not assume that a maximizing
selector is given.
-/
namespace Historical

def trunc (t z : ℝ) : ℝ := min ((t*z)^2) 1

def squares (Z : ℕ → Ω → ℝ) (j : ℕ) (t : ℝ) (ω : Ω) : ℝ :=
  ∑ i ∈ Finset.range j, trunc t (Z i ω)

def feasible (Z : ℕ → Ω → ℝ) (cap R : ℝ) (j : ℕ) (ω : Ω) : Set ℝ :=
  Set.Icc 0 cap ∩ {t | squares Z j t ω ≤ R}

def chosen (Z : ℕ → Ω → ℝ) (cap R : ℝ) (m i : ℕ) (ω : Ω) : ℝ :=
  sSup (feasible Z cap R (m+i) ω)

lemma trunc_unit (t z : ℝ) : trunc t z ∈ Set.Icc 0 1 :=
  ⟨le_min (sq_nonneg _) zero_le_one, min_le_right _ _⟩

lemma squares_mono (Z : ℕ → Ω → ℝ) (j : ℕ) (ω : Ω)
    {u v : ℝ} (hu : 0 ≤ u) (huv : u ≤ v) :
    squares Z j u ω ≤ squares Z j v ω := by
  apply Finset.sum_le_sum
  intro i _
  apply min_le_min _ le_rfl
  rw [mul_pow, mul_pow]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hu huv _) (sq_nonneg _)

lemma sq_time (Z : ℕ → Ω → ℝ) (t : ℝ) (ω : Ω) :
    Monotone (fun j => squares Z j t ω) := by
  apply monotone_nat_of_le_succ
  intro j
  simp only [squares, Finset.sum_range_succ]
  exact le_add_of_nonneg_right (trunc_unit _ _).1

lemma sq_cont (Z : ℕ → Ω → ℝ) (j : ℕ) (ω : Ω) :
    Continuous (fun t => squares Z j t ω) := by
  unfold squares trunc
  fun_prop

lemma sq_meas {Z : ℕ → Ω → ℝ} (j : ℕ) (t : ℝ)
    (hz : ∀ i < j, Measurable (Z i)) : Measurable (squares Z j t) := by
  unfold squares trunc
  apply Finset.measurable_fun_sum
  intro i hi
  exact ((measurable_const.mul (hz i (Finset.mem_range.mp hi))).pow_const
    (2 : ℕ)).min measurable_const

theorem chosen_max (Z : ℕ → Ω → ℝ) (hc : 0 < cap) (hr : 0 < R)
    (m i : ℕ) (ω : Ω) :
    IsGreatest (feasible Z cap R (m+i) ω) (chosen Z cap R m i ω) := by
  have hk : IsCompact (feasible Z cap R (m+i) ω) :=
    isCompact_Icc.inter_right (isClosed_le (sq_cont Z (m+i) ω) continuous_const)
  have hz : (0 : ℝ) ∈ feasible Z cap R (m+i) ω := by
    refine ⟨⟨le_rfl, hc.le⟩, ?_⟩
    simpa [squares,trunc] using hr.le
  obtain ⟨b,hb⟩ := hk.exists_isGreatest ⟨0,hz⟩
  unfold chosen
  rw [hb.csSup_eq]
  exact hb

theorem chosen_pos (Z : ℕ → Ω → ℝ) (hc : 0 < cap) (hr : 0 < R)
    (m i : ℕ) (ω : Ω) : 0 < chosen Z cap R m i ω := by
  have hz : squares Z (m+i) 0 ω < R := by simpa [squares,trunc] using hr
  have hs : ∀ᶠ t in nhdsWithin (0:ℝ) (Set.Ioi 0), squares Z (m+i) t ω < R :=
    ((sq_cont Z (m+i) ω).continuousWithinAt).eventually (gt_mem_nhds hz)
  have hb : ∀ᶠ t in nhdsWithin (0:ℝ) (Set.Ioi 0), t < cap :=
    mem_nhdsWithin_of_mem_nhds (gt_mem_nhds hc)
  have hp : ∀ᶠ t in nhdsWithin (0:ℝ) (Set.Ioi 0), (0:ℝ) < t := self_mem_nhdsWithin
  obtain ⟨t,ht,htc,hts⟩ := (hp.and (hb.and hs)).exists
  exact lt_of_lt_of_le ht ((chosen_max Z hc hr m i ω).2 ⟨⟨ht.le,htc.le⟩,hts.le⟩)

theorem history (Z : ℕ → Ω → ℝ) (hc : 0 < cap) (hr : 0 < R) (m k : ℕ) :
    History (squares Z) (chosen Z cap R m) m k cap R := by
  refine ⟨sq_time Z, fun i _ ω => (chosen_max Z hc hr m i ω).1.1.2, ?_⟩
  intro i _ ω t ht htc
  have hm := chosen_max Z hc hr m i ω
  exact ⟨fun ht' => (squares_mono Z (m+i) ω ht ht').trans hm.1.2,
    fun hs => hm.2 ⟨⟨ht,htc⟩,hs⟩⟩

theorem chosen_meas {Z : ℕ → Ω → ℝ} (hc : 0 < cap) (hr : 0 < R)
    (m i : ℕ) (hz : ∀ j < m+i, Measurable (Z j)) :
    Measurable (chosen Z cap R m i) := by
  apply measurable_of_Ici
  intro t
  by_cases ht : t < 0
  · have he : chosen Z cap R m i ⁻¹' Set.Ici t = Set.univ := by
      ext ω
      simp [le_trans ht.le (chosen_max Z hc hr m i ω).1.1.1]
    rw [he]
    exact MeasurableSet.univ
  by_cases hct : cap < t
  · have he : chosen Z cap R m i ⁻¹' Set.Ici t = ∅ := by
      ext ω
      simp [not_le.mpr (lt_of_le_of_lt (chosen_max Z hc hr m i ω).1.1.2 hct)]
    rw [he]
    exact MeasurableSet.empty
  have he : chosen Z cap R m i ⁻¹' Set.Ici t = {ω | squares Z (m+i) t ω ≤ R} := by
    ext ω
    exact (history Z hc hr m (i+1)).cut i (Nat.lt_succ_self _) ω t
      (le_of_not_gt ht) (le_of_not_gt hct)
  rw [he]
  exact measurableSet_le (sq_meas (m+i) t hz) measurable_const

theorem predictable {Z : ℕ → Ω → ℝ} (hc : 0 < cap) (hr : 0 < R) (m k : ℕ)
    (hz : ∀ i < k, ∀ j < m+i, Measurable[ℱ i] (Z j)) :
    ∀ i < k, Measurable[ℱ i] (chosen Z cap R m i) :=
  fun i hi => chosen_meas hc hr m i (hz i hi)

end Historical


/-! ## Exact deterministic substitution for the historical rule

Here p is the moment order and θ=(p-1)/p. Writing w=1/ρ, K=1/(1-c)
and cap=c/U recovers the coarse sufficient constant in the note. -/
namespace Radius

def theta (p : ℝ) := 1-p⁻¹

def constant (p H K w : ℝ) :=
  max (K+w) (K*H^(theta p)+w/H^(p⁻¹))

def radius (p x σ cap : ℝ) := max (σ*x^(theta p)) (x/cap)

lemma theta_eq {p : ℝ} (hp : 1 ≤ p) : theta p = (p-1)/p := by
  have hp' : 0 < p := by linarith
  unfold theta
  field_simp

lemma theta_nonneg {p : ℝ} (hp : 1 ≤ p) : 0 ≤ theta p := by
  rw [theta_eq hp]
  exact div_nonneg (sub_nonneg.mpr hp) (by linarith)

lemma times_power {p x : ℝ} (hx : 0 < x) :
    x^(p⁻¹)*x^(theta p) = x := by
  rw [← Real.rpow_add hx, theta, show p⁻¹ + (1-p⁻¹) = 1 by ring, Real.rpow_one]

lemma shrink {p t : ℝ} (ht : 0 < t) (hp : 1 ≤ p) :
    t*(t^p)^(theta p) = t^p := by
  rw [← Real.rpow_mul ht.le]
  have he : p*theta p = p-1 := by
    rw [theta_eq hp, mul_div_cancel₀ _ (show p ≠ 0 by linarith)]
  rw [he]
  calc
    _ = t^(1:ℝ)*t^(p-1) := by rw [Real.rpow_one]
    _ = _ := by rw [← Real.rpow_add ht, show 1+(p-1) = p by ring]

lemma convex_bridge {p K a b t Y C : ℝ} (hp : 1 ≤ p) (hK : 0 ≤ K)
    (ha : 0 ≤ a) (hat : a ≤ t) (htb : t ≤ b)
    (hl : K*a^p+Y ≤ C*a) (hr : K*b^p+Y ≤ C*b) :
    K*t^p+Y ≤ C*t := by
  by_cases heq : a = b
  · have he : t = a := le_antisymm (htb.trans_eq heq.symm) hat
    rwa [he]
  have hba : 0 < b-a := sub_pos.mpr (lt_of_le_of_ne (hat.trans htb) heq)
  let u := (t-a)/(b-a)
  have hu : 0 ≤ u := div_nonneg (sub_nonneg.mpr hat) hba.le
  have hv : 0 ≤ 1-u := sub_nonneg.mpr ((div_le_iff₀ hba).mpr (by linarith))
  have hh : (1-u)*a+u*b=t := by
    have hh' : u*(b-a) = t-a := div_mul_cancel₀ _ hba.ne'
    linarith
  have hc := (convexOn_rpow hp).2 (show a ∈ Set.Ici 0 from ha)
    (show b ∈ Set.Ici 0 from (ha.trans hat).trans htb) hv hu (by ring)
  simp only [smul_eq_mul, hh] at hc
  linarith only [mul_le_mul_of_nonneg_left hc hK,
    mul_le_mul_of_nonneg_left hl hv, mul_le_mul_of_nonneg_left hr hu,
    congrArg (fun z : ℝ => C*z) hh]


lemma interior {p K w H x t v : ℝ} (hp : 1 ≤ p) (hK : 0 ≤ K)
    (hw : 0 ≤ w) (hH : 1 ≤ H) (hx : 0 < x) (hv : 0 ≤ v)
    (ht : x^(p⁻¹) ≤ t) (hsmall : v ≤ t^p) (hbig : v ≤ H*x) :
    K*t*v^(theta p)+w*x ≤ constant p H K w*x^(theta p)*t := by
  have hh : 0 < H := by linarith
  have hp' : 0 < p := by linarith
  have he := theta_nonneg hp
  have ha : 0 < x^(p⁻¹) := by positivity
  have hroot : 0 < H^(p⁻¹) := by positivity
  have ht' := ha.trans_le ht
  have heq (u : ℝ) (hu : 0 < u) : (u^(p⁻¹))^p = u :=
    Real.rpow_inv_rpow hu.le hp'.ne'
  have hC₀ : K+w ≤ constant p H K w := le_max_left _ _
  have hC₁ : K*H^(theta p)+w/H^(p⁻¹) ≤ constant p H K w := le_max_right _ _
  have hcz : K*(H*x)^(theta p)+(w/H^(p⁻¹))*x^(theta p) ≤
      constant p H K w*x^(theta p) := by
    rw [Real.mul_rpow hh.le hx.le, ← mul_assoc, ← add_mul]
    exact mul_le_mul_of_nonneg_right hC₁ (Real.rpow_nonneg hx.le _)
  have hcq : (w/H^(p⁻¹))*x^(theta p)*(H*x)^(p⁻¹) = w*x := by
    rw [Real.mul_rpow hh.le hx.le]
    calc
      _ = (w/H^(p⁻¹)*H^(p⁻¹))*(x^(p⁻¹)*x^(theta p)) := by ring
      _ = _ := by rw [div_mul_cancel₀ _ hroot.ne', times_power hx]
  by_cases hi : t ≤ (H*x)^(p⁻¹)
  · have hl : K*(x^(p⁻¹))^p+w*x ≤ constant p H K w*x^(theta p)*x^(p⁻¹) := by
      rw [heq x hx, ← add_mul, mul_assoc, mul_comm (x^theta p), times_power hx]
      exact mul_le_mul_of_nonneg_right hC₀ hx.le
    have hr : K*((H*x)^(p⁻¹))^p+w*x ≤ constant p H K w*x^(theta p)*(H*x)^(p⁻¹) := by
      have hcx := mul_le_mul_of_nonneg_right hcz (Real.rpow_nonneg (mul_pos hh hx).le (p⁻¹))
      rw [add_mul, hcq, mul_assoc, mul_comm ((H*x)^theta p), times_power (mul_pos hh hx)] at hcx
      rw [heq _ (mul_pos hh hx)]
      exact hcx
    apply le_trans _ (convex_bridge hp hK ha.le ht hi hl hr)
    have htq := mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hv hsmall he) ht'.le
    rw [shrink ht' hp] at htq
    rw [mul_assoc]
    exact add_le_add_right (mul_le_mul_of_nonneg_left htq hK) _
  · apply le_trans _ (mul_le_mul_of_nonneg_right hcz ht'.le)
    rw [add_mul]
    apply add_le_add
    · rw [mul_right_comm K t]
      exact mul_le_mul_of_nonneg_right
        (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow hv hbig he) hK) ht'.le
    · rw [← hcq]
      exact mul_le_mul_of_nonneg_left (le_of_not_ge hi) (by positivity)

theorem gap {p K w H x σ cap stake₀ v Δ : ℝ} (hp : 1 ≤ p) (hK : 0 ≤ K)
    (hw : 0 ≤ w) (hH : 1 ≤ H) (hx : 0 < x) (hσ : 0 < σ) (hc : 0 < cap)
    (hlo : min cap (x^(p⁻¹)/σ) ≤ stake₀) (hhi : stake₀ ≤ cap)
    (hv : 0 ≤ v) (hsmall : v ≤ (stake₀*σ)^p) (hbig : v ≤ H*x)
    (hΔ : constant p H K w * radius p x σ cap ≤ Δ) :
    w*x ≤ stake₀*(Δ - K*σ*v^(theta p)) := by
  have hm : 0 < x^(p⁻¹)/σ := by positivity
  have hs := (lt_min hc hm).trans_le hlo
  have hlow : K+w ≤ constant p H K w := le_max_left _ _
  have hn := (add_nonneg hK hw).trans hlow
  have hr : σ*x^(theta p) ≤ radius p x σ cap := le_max_left _ _
  have hr' : x/cap ≤ radius p x σ cap := le_max_right _ _
  by_cases hb : x^(p⁻¹) ≤ stake₀*σ
  · have h1 := interior hp hK hw hH hx hv hb hsmall hbig
    have h2 := mul_le_mul_of_nonneg_left
      ((mul_le_mul_of_nonneg_left hr hn).trans hΔ) hs.le
    linarith only [h1,h2]
  · have hlt : stake₀ < x^(p⁻¹)/σ := (lt_div_iff₀ hσ).mpr (lt_of_not_ge hb)
    have hs₀ : stake₀ = cap :=
      le_antisymm hhi ((min_le_iff.mp hlo).resolve_right (not_le_of_gt hlt))
    have hp' : 0 < p := by linarith
    have hs' : v ≤ x := by
      have ht := Real.rpow_le_rpow (mul_pos hs hσ).le (le_of_not_ge hb) hp'.le
      rw [Real.rpow_inv_rpow hx.le hp'.ne'] at ht
      exact hsmall.trans ht
    have hq := Real.rpow_le_rpow hv hs' (theta_nonneg hp)
    have hk := mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_left hq hσ.le).trans hr) hK
    have hwd := mul_le_mul_of_nonneg_left hr' hw
    have hr0 := (div_pos hx hc).le.trans hr'
    have hD := (mul_le_mul_of_nonneg_right hlow hr0).trans hΔ
    rw [hs₀]
    have hw' : w*x/cap ≤ Δ-K*σ*v^(theta p) := by
      rw [mul_div_assoc]
      linarith only [hk, hwd, hD]
    rw [mul_comm cap]
    exact (div_le_iff₀ hc).mp hw'

end Radius


/-! ## The realized log account and its filtration -/
namespace Historical

def multiplier (Z : ℕ → Ω → ℝ) (cap R : ℝ) (m i : ℕ) (ω : Ω) : ℝ :=
  1-max (chosen Z cap R m i ω * Z (m+i) ω) (-1)

def logBook (Z : ℕ → Ω → ℝ) (cap R : ℝ) (m : ℕ) : ℕ → Ω → ℝ
  | 0 => fun _ => 0
  | i+1 => fun ω => logBook Z cap R m i ω + Real.log (multiplier Z cap R m i ω)

lemma multiplier_floor {Z : ℕ → Ω → ℝ} {U c : ℝ}
    (hc : 0 < cap) (hr : 0 < R) (hu : 0 < U) (hcu : cap*U = c)
    (hz : ∀ j ω, Z j ω ≤ U) (m i : ℕ) (ω : Ω) :
    1-c ≤ multiplier Z cap R m i ω := by
  have hs := (chosen_max Z hc hr m i ω).1.1
  apply sub_le_sub_left
  exact max_le ((mul_le_mul_of_nonneg_left (hz _ ω) hs.1).trans
    ((mul_le_mul_of_nonneg_right hs.2 hu.le).trans_eq hcu))
    (by linarith [mul_pos hc hu])

lemma book_meas {Z : ℕ → Ω → ℝ} (hc : 0 < cap) (hr : 0 < R) (m : ℕ)
    (hz : ∀ i ≤ k, ∀ j < m+i, Measurable[ℱ i] (Z j)) :
    ∀ i ≤ k, Measurable[ℱ i] (logBook Z cap R m i) := by
  intro i hi'
  induction i with
  | zero => exact measurable_const
  | succ j ih =>
    have hj := Nat.le_of_succ_le hi'
    have hst := (chosen_meas hc hr m j (hz j hj)).mono (ℱ.mono (Nat.le_succ j)) le_rfl
    have hx : Measurable[ℱ (j+1)] (Z (m+j)) := hz _ hi' _ (by omega)
    have hm : Measurable[ℱ (j+1)] (multiplier Z cap R m j) :=
      measurable_const.sub ((hst.mul hx).max measurable_const)
    exact ((ih hj).mono (ℱ.mono (Nat.le_succ j)) le_rfl).add hm.log

omit [IsProbabilityMeasure μ] in
lemma scale_of_squares {Z : ℕ → Ω → ℝ} {v t : ℝ}
    (hz : ∀ i ≤ N, ∀ j < i, Measurable[ℱ i] (Z j))
    (hv : ∀ i < N, ∀ᵐ ω ∂μ, μ[fun u => trunc t (Z i u) | ℱ i] ω = v) :
    Scale μ ℱ (fun j => squares Z j t) N v := by
  have he (i : ℕ) : inc (fun j => squares Z j t) i = fun ω => trunc t (Z i ω) := by
    ext ω
    simp [inc, squares, Finset.sum_range_succ]
  refine ⟨fun ω => by simp [squares], fun i hi' => sq_meas i t (hz i hi'), ?_, ?_⟩
  · intro i _ ω
    rw [he]
    exact trunc_unit _ _
  · intro i hi'
    rw [he]
    exact hv i hi'

omit [IsProbabilityMeasure μ] in
theorem account_of_inverse {Z : ℕ → Ω → ℝ} {U c : ℝ}
    (hc : 0 < cap) (hr : 0 < R) (hu : 0 < U) (hcu : cap*U = c) (hc1 : c < 1)
    (hz : ∀ j ω, Z j ω ≤ U)
    (hseen : ∀ i ≤ k, ∀ j < m+i, Measurable[ℱ i] (Z j))
    (hinv : ∀ i < k, ∀ᵐ ω ∂μ, ω ∈ bracket (chosen Z cap R m) lo hi i →
      μ[fun u => (multiplier Z cap R m i u)⁻¹ | ℱ i] ω ≤
        1-chosen Z cap R m i ω*(Δ-J i ω)) :
    Account μ ℱ (logBook Z cap R m) (chosen Z cap R m) J k lo hi 1 Δ := by
  have hf := multiplier_floor hc hr hu hcu hz m
  have hpos : 0 < 1-c := sub_pos.mpr hc1
  refine ⟨fun _ => rfl, book_meas hc hr m hseen,
    predictable hc hr m k (fun i hit => hseen i hit.le), ⟨Real.log (1-c), ?_⟩, ?_⟩
  · intro i _ ω
    rw [logBook, add_sub_cancel_left]
    exact Real.log_le_log hpos (hf i ω)
  · intro i hit
    have he : step (fun j u => -(1:ℝ)*logBook Z cap R m j u) i =
        (fun u => (multiplier Z cap R m i u)⁻¹) := by
      ext ω
      rw [step, logBook, show -(1:ℝ)*(logBook Z cap R m i ω +
        Real.log (multiplier Z cap R m i ω)) - -1*logBook Z cap R m i ω =
        -Real.log (multiplier Z cap R m i ω) by ring, Real.exp_neg,
        Real.exp_log (hpos.trans_le (hf i ω))]
    rw [he]
    simpa only [one_mul] using hinv i hit
end Historical


/-! ## From the sufficient radius to an actual crossing -/

open Historical

def lowerStake (p x σ cap : ℝ) := min cap (x^(p⁻¹)/σ)

def charge (p σ c : ℝ) (v : ℝ → ℝ) (stake : ℕ → Ω → ℝ) (i : ℕ) (ω : Ω) :=
  (1-c)⁻¹*σ*(v (stake i ω))^(Radius.theta p)

/-- The bracket's upper endpoint is specified through population conditions.
The only distributional inputs beyond the score bound are its two endpoint
conditional means, the scalar moment envelope, and the one-step reciprocal
expectation bound. The two filtrations use the total and active clocks. -/
theorem historical_power
    {ℱ₀ ℱw : Filtration ℕ 𝓐} {Z : ℕ → Ω → ℝ}
    {α β share L x ρ H p σ U c : ℝ} {v : ℝ → ℝ}
    (hα : α ∈ Set.Ioo 0 1) (hshare : 0 < share) (hβ : β = share+share+share)
    (hL : L = -Real.log (α*share)) (hpL : 0 < L)
    (hx : 0 < x) (hxL : ((m+k : ℕ) : ℝ)*x = L)
    (hρ : 0 < ρ) (split₀ : ρ*((m+k : ℕ) : ℝ) ≤ (m : ℝ))
    (splitw : ρ*((m+k : ℕ) : ℝ) ≤ (k : ℝ))
    (hH : 1 ≤ H) (design : ρ*(1-Real.exp (-1))*H = Real.exp 1+1)
    (hR : R = Real.exp 1*L)
    (hp : 1 < p) (hσ : 0 < σ) (hu : 0 < U) (hc : 0 < cap)
    (hcu : cap*U = c) (hc1 : c < 1)
    (hz : ∀ j ω, Z j ω ≤ U)
    (hseen₀ : ∀ i ≤ m+k, ∀ j < i, Measurable[ℱ₀ i] (Z j))
    (hseenw : ∀ i ≤ k, ∀ j < m+i, Measurable[ℱw i] (Z j))
    (hlo : lo = lowerStake p x σ cap)
    (hhi : hi ∈ Set.Icc 0 cap)
    (vh : v hi ≤ H*x) (vsat : hi ≠ cap → v hi = H*x)
    (vm : MonotoneOn v (Set.Icc 0 cap))
    (venv : ∀ t ∈ Set.Icc 0 cap, 0 ≤ v t ∧ v t ≤ (t*σ)^p)
    (vlaw : ∀ i < m+k, ∀ᵐ ω ∂μ, μ[fun u => trunc lo (Z i u) | ℱ₀ i] ω = v lo)
    (vhaw : hi ≠ cap → ∀ i < m, ∀ᵐ ω ∂μ, μ[fun u => trunc hi (Z i u) | ℱ₀ i] ω = v hi)
    (hinv : ∀ i < k, ∀ᵐ ω ∂μ, ω ∈ bracket (chosen Z cap R m) lo hi i →
      μ[fun u => (multiplier Z cap R m i u)⁻¹ | ℱw i] ω ≤
        1-chosen Z cap R m i ω*(Δ-charge p σ c v (chosen Z cap R m) i ω))
    (hΔ : Radius.constant p H (1-c)⁻¹ ρ⁻¹ * Radius.radius p x σ cap ≤ Δ) :
    1-β ≤ μ.real (hit (logBook Z cap R m) k (-Real.log α)) := by
  have hr : 0 < R := hR.symm ▸ mul_pos (Real.exp_pos _) hpL
  have hlow : lo ∈ Set.Icc 0 cap := by
    rw [hlo,lowerStake]
    exact ⟨le_min hc.le (by positivity), min_le_left _ _⟩
  have hlv : v lo ≤ x := by
    have hle : lo*σ ≤ x^(p⁻¹) := (le_div_iff₀ hσ).mp
      (by rw [hlo,lowerStake]; exact min_le_right _ _)
    have hp' : 0 < p := by linarith
    have hlp := Real.rpow_le_rpow (mul_nonneg hlow.1 hσ.le) hle hp'.le
    rw [Real.rpow_inv_rpow hx.le hp'.ne'] at hlp
    exact (venv lo hlow).2.trans hlp
  have hvn := (mul_le_mul_of_nonneg_left hlv (Nat.cast_nonneg (α := ℝ) (m+k))).trans_eq hxL
  have hsat (hne : hi ≠ cap) :
      0 ≤ v hi ∧ ((m+k : ℕ) : ℝ)*v hi = H*L := by
    refine ⟨(venv hi hhi).1, ?_⟩
    rw [vsat hne, mul_left_comm, hxL]
  have hs := history Z hc hr m k
  have hcHist : History (squares Z) (chosen Z cap R m) m k cap (Real.exp 1*L) := by
    rw [← hR]
    exact hs
  have hl := scale_of_squares hseen₀ vlaw
  have hh (hne : hi ≠ cap) := scale_of_squares (N := m)
    (fun i hit => hseen₀ i (hit.trans (Nat.le_add_right m k))) (vhaw hne)
  have ac := account_of_inverse hc hr hu hcu hc1 hz hseenw hinv
  refine deadline_power (price := ρ⁻¹*x) hα hshare hβ hL zero_lt_one hlow hhi
    hcHist hl hvn hh hsat split₀ design ac ?_ ?_
  · intro i hit ω hg
    have ht : chosen Z cap R m i ω ∈ Set.Icc 0 cap := (chosen_max Z hc hr m i ω).1.1
    have hlo' : min cap (x^(p⁻¹)/σ) ≤ chosen Z cap R m i ω := by
      rw [show min cap (x^(p⁻¹)/σ) = lo from hlo.symm]
      exact hg.1
    have hupp := (vm ht hhi hg.2).trans vh
    have hK : 0 ≤ (1-c)⁻¹ := inv_nonneg.mpr (sub_nonneg.mpr hc1.le)
    rw [one_mul]
    exact Radius.gap hp.le hK (inv_pos.mpr hρ).le hH hx hσ hc hlo' ht.2
      (venv _ ht).1 (venv _ ht).2 hupp hΔ
  · rw [one_mul, show -Real.log α - Real.log share = L by
        rw [hL,Real.log_mul hα.1.ne' hshare.ne']; ring, ← hxL]
    have hkm : ((m+k : ℕ) : ℝ) ≤ (k:ℝ)/ρ := by
      exact (le_div_iff₀ hρ).mpr (by rw [mul_comm]; exact splitw)
    rw [← mul_assoc, ← div_eq_mul_inv]
    exact mul_le_mul_of_nonneg_right hkm hx.le
#print axioms SFS.Detection.LogControl.prefix_moment
#print axioms SFS.Detection.LogControl.prefix_tail
#print axioms SFS.Detection.Scale.tilt
#print axioms SFS.Detection.deadline_power
#print axioms SFS.Detection.Historical.chosen_max
#print axioms SFS.Detection.Historical.chosen_pos
#print axioms SFS.Detection.Historical.predictable
#print axioms SFS.Detection.Radius.gap
#print axioms SFS.Detection.historical_power
end SFS.Detection
