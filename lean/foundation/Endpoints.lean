import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.MeasureTheory.Integral.DominatedConvergence
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

noncomputable section
open MeasureTheory Set Filter
open scoped Topology
namespace StrategicRisk.Endpoints

/-!
The analysis endpoints of the historical stake, companion pp. 37–38.
The moment input explicitly includes integrability. A Bochner integral alone
would be assigned zero in mathlib for a nonintegrable function.
-/

def cutoff (l z : ℝ) : ℝ := min ((l*z)^2) 1

def v (ν : Measure ℝ) (l : ℝ) : ℝ := ∫ z, cutoff l z ∂ν

def lambdaMin (cap x p σ : ℝ) : ℝ := min cap (x ^ (p⁻¹) / σ)

theorem cutoff_nonneg (l z : ℝ) : 0 ≤ cutoff l z :=
  le_min (sq_nonneg _) zero_le_one

theorem cutoff_bound (l z : ℝ) : ‖cutoff l z‖ ≤ 1 := by
  rw [Real.norm_eq_abs, abs_of_nonneg (cutoff_nonneg l z)]
  exact min_le_right _ _

theorem cutoff_monotone (z : ℝ) : MonotoneOn (fun l => cutoff l z) (Ici 0) := by
  intro l hl k _ hk
  have h : l^2 ≤ k^2 := pow_le_pow_left₀ (show 0 ≤ l from hl) hk 2
  simp only [cutoff, mul_pow]
  exact min_le_min (mul_le_mul_of_nonneg_right h (sq_nonneg z)) le_rfl

theorem cutoff_continuous_z (l : ℝ) : Continuous (cutoff l) :=
  ((continuous_const.mul continuous_id).pow 2).min continuous_const

theorem cutoff_continuous_l (z : ℝ) : Continuous (fun l => cutoff l z) :=
  ((continuous_id.mul continuous_const).pow 2).min continuous_const

variable (ν : Measure ℝ)

theorem v_zero : v ν 0 = 0 := by
  simp [v, cutoff]

theorem v_nonneg (l : ℝ) : 0 ≤ v ν l :=
  integral_nonneg (fun z => cutoff_nonneg l z)

variable [IsProbabilityMeasure ν]

theorem cutoff_integrable (l : ℝ) : Integrable (cutoff l) ν :=
  (integrable_const (μ := ν) (1:ℝ)).mono'
    (cutoff_continuous_z l).aestronglyMeasurable (ae_of_all ν (cutoff_bound l))

theorem v_monotone : MonotoneOn (v ν) (Ici 0) := by
  intro l hl k hk h
  exact integral_mono (cutoff_integrable ν l) (cutoff_integrable ν k)
    (fun z => cutoff_monotone z hl hk h)

theorem v_continuous : Continuous (v ν) :=
  continuous_of_dominated (F := cutoff) (bound := fun _ => (1:ℝ))
    (fun l => (cutoff_integrable ν l).aestronglyMeasurable)
    (fun l => ae_of_all ν (cutoff_bound l)) (integrable_const (1:ℝ))
    (ae_of_all ν cutoff_continuous_l)

theorem v_le_one (l : ℝ) : v ν l ≤ 1 := by
  have h : v ν l ≤ ∫ _ : ℝ, (1:ℝ) ∂ν :=
    integral_mono (cutoff_integrable ν l) (integrable_const (1:ℝ))
      (fun _ => min_le_right _ _)
  simpa using h

/-- The largest feasible point either reaches the cap or spends its entire
    budget. The argument allows flat portions of the objective. -/
theorem greatest_feasible {g : ℝ → ℝ} (hg : Continuous g) (hg0 : g 0 = 0)
    {cap b : ℝ} (hc : 0 < cap) (hb : 0 < b) :
    ∃ hi, IsGreatest (Icc 0 cap ∩ {l | g l ≤ b}) hi ∧
      0 < hi ∧ (hi ≠ cap → g hi = b) := by
  have hset : IsCompact (Icc 0 cap ∩ {l | g l ≤ b}) :=
    isCompact_Icc.inter_right (isClosed_le hg continuous_const)
  obtain ⟨hi,hhi⟩ := hset.exists_isGreatest
    ⟨0, ⟨le_rfl,hc.le⟩, by simpa [hg0] using hb.le⟩
  have hh0 : 0 ≤ hi := hhi.1.1.1
  have hhc : hi ≤ cap := hhi.1.1.2
  have budget : g hi ≤ b := hhi.1.2
  have sat : hi ≠ cap → g hi = b := by
    intro hne
    have hcap : b < g cap := by
      by_contra! h
      exact hne (le_antisymm hhc (hhi.2 ⟨⟨hc.le,le_rfl⟩, h⟩))
    obtain ⟨y,hy,hgy⟩ := intermediate_value_Icc hhc hg.continuousOn
      (show b ∈ Icc (g hi) (g cap) from ⟨budget,hcap.le⟩)
    have hle : y ≤ hi :=
      hhi.2 ⟨⟨hh0.trans hy.1, hy.2⟩, hgy.le⟩
    exact (congrArg g (le_antisymm hy.1 hle)).trans hgy
  refine ⟨hi,hhi,lt_of_le_of_ne hh0 ?_,sat⟩
  intro heq
  subst hi
  exact hb.ne (hg0.symm.trans (sat hc.ne))

theorem upper_endpoint {x H cap : ℝ} (hx : 0 < x) (hH : 0 < H) (hc : 0 < cap) :
    ∃ hi, IsGreatest (Icc 0 cap ∩ {l | v ν l ≤ H*x}) hi ∧
      0 < hi ∧ (hi ≠ cap → v ν hi = H*x) :=
  greatest_feasible (v_continuous ν) (v_zero ν) hc (mul_pos hH hx)

theorem upper_endpoint_spec {x H cap : ℝ} (hx : 0 < x) (hH : 0 < H) (hc : 0 < cap) :
    ∃ hi ∈ Icc 0 cap, v ν hi ≤ H*x ∧ (hi ≠ cap → v ν hi = H*x) := by
  obtain ⟨hi,greatest,_,sat⟩ := upper_endpoint ν hx hH hc
  exact ⟨hi,greatest.1.1,greatest.1.2,sat⟩

/-- Domination holds on the entire score line, including zero. -/
theorem cutoff_le_rpow_abs {p : ℝ} (hp : 1 < p) (hp2 : p ≤ 2)
    (l z : ℝ) : cutoff l z ≤ |l*z| ^ p := by
  rcases le_total |l*z| 1 with small | large
  · apply (min_le_left ((l*z)^2) 1).trans
    calc
      _ = |l*z| ^ (2:ℝ) := by rw [Real.rpow_two, sq_abs]
      _ ≤ _ := Real.rpow_le_rpow_of_exponent_ge_of_imp
        (abs_nonneg _) small hp2 (by intro _ h; norm_num at h)
  · exact (min_le_right _ _).trans (Real.one_le_rpow large (by linarith))

theorem v_moment {l p σ : ℝ} (hl : 0 ≤ l) (hp : 1 < p) (hp2 : p ≤ 2)
    (hσ : 0 ≤ σ) (hint : Integrable (fun z : ℝ => |z| ^ p) ν)
    (hm : (∫ z : ℝ, |z| ^ p ∂ν) ≤ σ ^ p) :
    v ν l ≤ (l * σ) ^ p := by
  calc
    v ν l ≤ ∫ z : ℝ, (l ^ p) * |z| ^ p ∂ν := by
      refine integral_mono (cutoff_integrable ν l) (hint.const_mul (l ^ p)) ?_
      intro z
      have h := cutoff_le_rpow_abs hp hp2 l z
      rw [abs_mul, abs_of_nonneg hl, Real.mul_rpow hl (abs_nonneg _)] at h
      exact h
    _ = l ^ p * (∫ z : ℝ, |z| ^ p ∂ν) := integral_const_mul _ _
    _ ≤ l ^ p * σ ^ p := mul_le_mul_of_nonneg_left hm (Real.rpow_nonneg hl p)
    _ = (l * σ) ^ p := (Real.mul_rpow hl hσ).symm

theorem lambdaMin_pos {cap x p σ : ℝ} (hc : 0 < cap) (hx : 0 < x) (hσ : 0 < σ) :
    0 < lambdaMin cap x p σ :=
  lt_min hc (div_pos (Real.rpow_pos_of_pos hx _) hσ)

theorem lambdaMin_le {cap x p σ : ℝ} :
    lambdaMin cap x p σ ≤ cap := min_le_left _ _

theorem lower_endpoint {x cap p σ : ℝ} (hx : 0 < x) (hc : 0 < cap)
    (hp : 1 < p) (hp2 : p ≤ 2) (hσ : 0 < σ)
    (hint : Integrable (fun z : ℝ => |z| ^ p) ν)
    (hm : (∫ z : ℝ, |z| ^ p ∂ν) ≤ σ ^ p) :
    v ν (lambdaMin cap x p σ) ≤ x := by
  have hl := lambdaMin_pos (p := p) hc hx hσ
  have hu : lambdaMin cap x p σ * σ ≤ x ^ (p⁻¹) :=
    (le_div_iff₀ hσ).mp (min_le_right _ _)
  have hp0 : 0 < p := by linarith
  calc
    _ ≤ (lambdaMin cap x p σ * σ) ^ p := v_moment ν hl.le hp hp2 hσ.le hint hm
    _ ≤ (x ^ (p⁻¹)) ^ p := Real.rpow_le_rpow (mul_pos hl hσ).le hu hp0.le
    _ = x := Real.rpow_inv_rpow hx.le hp0.ne'

/-- The paper uses H at least one. This comparison of the endpoints and
    the pointwise bound in their closed interval then hold simultaneously. -/
theorem endpoints {x H cap p σ : ℝ} (hx : 0 < x) (hH : 1 ≤ H) (hc : 0 < cap)
    (hp : 1 < p) (hp2 : p ≤ 2) (hσ : 0 < σ)
    (hint : Integrable (fun z : ℝ => |z| ^ p) ν)
    (hm : (∫ z : ℝ, |z| ^ p ∂ν) ≤ σ ^ p) :
    ∃ hi, IsGreatest (Icc 0 cap ∩ {l | v ν l ≤ H*x}) hi ∧
      0 < lambdaMin cap x p σ ∧ lambdaMin cap x p σ ≤ hi ∧ hi ≤ cap ∧
      v ν (lambdaMin cap x p σ) ≤ x ∧ (hi ≠ cap → v ν hi = H*x) ∧
      ∀ l ∈ Icc (lambdaMin cap x p σ) hi, v ν l ≤ min (H*x) ((l*σ)^p) := by
  have hHp : 0 < H := lt_of_lt_of_le zero_lt_one hH
  obtain ⟨hi,hg,hh,sat⟩ := upper_endpoint ν hx hHp hc
  have hlo := lower_endpoint ν hx hc hp hp2 hσ hint hm
  have hpos := lambdaMin_pos (p := p) hc hx hσ
  have hle : lambdaMin cap x p σ ≤ hi := hg.2
    ⟨⟨hpos.le,lambdaMin_le⟩,hlo.trans (le_mul_of_one_le_left hx.le hH)⟩
  refine ⟨hi,hg,hpos,hle,hg.1.1.2,hlo,sat,?_⟩
  intro l hl
  have hln := hpos.le.trans hl.1
  exact le_min ((v_monotone ν hln hh.le hl.2).trans hg.1.2)
    (v_moment ν hln hp hp2 hσ.le hint hm)


/-- Directly supplies hhi, vh, vsat, vm and venv in historical_power.
    The lowerStake and trunc definitions there agree by reduction with
    lambdaMin (after reordering the parameters) and cutoff here. -/
theorem historical_inputs {x H cap p σ : ℝ} (hx : 0 < x) (hH : 1 ≤ H)
    (hc : 0 < cap) (hp : 1 < p) (hp2 : p ≤ 2) (hσ : 0 < σ)
    (hint : Integrable (fun z : ℝ => |z| ^ p) ν)
    (hm : (∫ z : ℝ, |z| ^ p ∂ν) ≤ σ ^ p) :
    ∃ hi, hi ∈ Icc 0 cap ∧ v ν hi ≤ H*x ∧ (hi ≠ cap → v ν hi = H*x) ∧
      MonotoneOn (v ν) (Icc 0 cap) ∧
      ∀ t ∈ Icc 0 cap, 0 ≤ v ν t ∧ v ν t ≤ (t*σ)^p := by
  obtain ⟨hi,hhi,vh,vsat⟩ := upper_endpoint_spec ν hx (zero_lt_one.trans_le hH) hc
  refine ⟨hi,hhi,vh,vsat,?_,?_⟩
  · intro l hl r hr h
    exact v_monotone ν hl.1 hr.1 h
  · intro l hl
    exact ⟨v_nonneg ν l,v_moment ν hl.1 hp hp2 hσ.le hint hm⟩

end StrategicRisk.Endpoints

#print axioms StrategicRisk.Endpoints.v_nonneg
#print axioms StrategicRisk.Endpoints.v_monotone
#print axioms StrategicRisk.Endpoints.v_continuous
#print axioms StrategicRisk.Endpoints.greatest_feasible
#print axioms StrategicRisk.Endpoints.upper_endpoint
#print axioms StrategicRisk.Endpoints.upper_endpoint_spec
#print axioms StrategicRisk.Endpoints.v_moment
#print axioms StrategicRisk.Endpoints.lower_endpoint
#print axioms StrategicRisk.Endpoints.endpoints

#print axioms StrategicRisk.Endpoints.historical_inputs
