import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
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
namespace StrategicRisk.Inverse

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- Past-square charge at the scaled score. -/
def charge (y : ℝ) : ℝ := min (y^2) 1

/-- Actual wealth factor at a scaled score, including the zero stake. -/
def factor (y : ℝ) : ℝ := 1 - max y (-1)

/-- Joint one-step coefficient at inverse power one. -/
def coeff (c v : ℝ) : ℝ := max 1 ((1-c)⁻¹ * c ^ (1-2*v))

theorem charge_nonneg (y : ℝ) : 0 ≤ charge y :=
  le_min (sq_nonneg _) zero_le_one

theorem charge_le_one (y : ℝ) : charge y ≤ 1 :=
  min_le_right _ _

theorem charge_pow_bounds (y : ℝ) {v : ℝ} (hv : 0 ≤ v) :
    0 ≤ charge y ^ v ∧ charge y ^ v ≤ 1 :=
  ⟨Real.rpow_nonneg (charge_nonneg _) _,
   Real.rpow_le_one (charge_nonneg _) (charge_le_one _) hv⟩

theorem factor_lower {y c : ℝ} (hc : 0 ≤ c) (hy : y ≤ c) :
    1-c ≤ factor y := by
  unfold factor
  exact sub_le_sub_left (max_le hy (by linarith)) 1

theorem coeff_ge (c v : ℝ) : 1 ≤ coeff c v := le_max_left _ _

theorem split_sq (y : ℝ) {v : ℝ} (hv : 0 ≤ v) (hv' : 2*v ≤ 1) :
    y^2 = |y| ^ (1-2*v) * (|y| * (y^2) ^ v) := by
  have ha := abs_nonneg y
  have hs : (y^2) ^ v = |y| ^ (2*v) := by
    rw [← sq_abs y]
    simpa using (Real.rpow_natCast_mul ha 2 v).symm
  rw [hs]
  calc
    y^2 = |y| * |y| ^ ((1-2*v)+(2*v)) := by
        rw [show (1-2*v)+(2*v) = 1 by ring, Real.rpow_one, ← sq, sq_abs]
    _ = _ := by
        rw [Real.rpow_add_of_nonneg ha (by linarith : 0 ≤ 1-2*v) (by linarith : 0 ≤ 2*v)]
        ring

theorem coeff_bound {c v : ℝ} (hc : 0 ≤ c) (hc' : c < 1) (hv' : 2*v ≤ 1) :
    coeff c v ≤ (1-c)⁻¹ := by
  apply max_le
  · exact (one_le_inv₀ (by linarith : 0 < 1-c)).mpr (by linarith)
  · exact mul_le_of_le_one_right (inv_nonneg.mpr (by linarith))
      (Real.rpow_le_one hc hc'.le (by linarith))

theorem reciprocal_remainder {y : ℝ} (hy : y < 1) :
    (1-y)⁻¹ = 1 + y + (1-y)⁻¹ * y^2 := by
  have h : 1-y ≠ 0 := by linarith
  field_simp
  ring

/-- The same multiplier prices the clipping and curvature losses jointly. -/
theorem pointwise {c v y : ℝ} (hc' : c < 1)
    (hv : 0 ≤ v) (hv' : 2*v ≤ 1) (hy : y ≤ c) :
    (factor y)⁻¹ ≤ 1 + y + coeff c v * (|y| * charge y ^ v) := by
  have hym : y < 1 := hy.trans_lt hc'
  have hk := coeff_ge c v
  rcases le_or_gt (-1) y with hm | hm
  · have H : charge y = y^2 := min_eq_left (by nlinarith)
    have hcoef : (1-y)⁻¹ * |y| ^ (1-2*v) ≤ coeff c v := by
      rcases le_or_gt y 0 with h | h
      · apply le_trans _ hk
        exact (mul_le_of_le_one_right (inv_nonneg.mpr (by linarith : 0 ≤ 1-y))
          (Real.rpow_le_one (abs_nonneg y) (abs_le.mpr ⟨hm,hym.le⟩) (by linarith : 0 ≤ 1-2*v))).trans
          (inv_le_one_of_one_le₀ (by linarith))
      · apply le_trans _ (le_max_right _ _)
        exact mul_le_mul (inv_anti₀ (by linarith) (by linarith))
          (Real.rpow_le_rpow (abs_nonneg y) (by rwa [abs_of_pos h]) (by linarith))
          (Real.rpow_nonneg (abs_nonneg y) _) (inv_nonneg.mpr (by linarith))
    unfold factor
    rw [max_eq_left hm, reciprocal_remainder hym, H]
    apply add_le_add_left
    calc
      (1-y)⁻¹ * y^2 = (1-y)⁻¹ * |y| ^ (1-2*v) * (|y| * (y^2)^v) :=
        (congrArg ((1-y)⁻¹ * ·) (split_sq y hv hv')).trans (mul_assoc ..).symm
      _ ≤ _ := mul_le_mul_of_nonneg_right hcoef
        (mul_nonneg (abs_nonneg y) (Real.rpow_nonneg (sq_nonneg y) _))
  · have H : charge y = 1 := min_eq_right (by nlinarith)
    unfold factor
    rw [max_eq_right hm.le, H, Real.one_rpow, mul_one, abs_of_neg (by linarith : y < 0)]
    norm_num
    nlinarith [mul_nonneg (sub_nonneg.mpr hk) (by linarith : 0 ≤ -y)]

/-- The exponent on the expected charge. -/
def power (p : ℝ) : ℝ := (p-1)/p

theorem power_pos {p : ℝ} (hp : 1 < p) : 0 < power p :=
  div_pos (sub_pos.mpr hp) (by linarith)

theorem power_le {p : ℝ} (hp : 1 < p) (hp' : p ≤ 2) : 2 * power p ≤ 1 := by
  unfold power
  rw [← mul_div_assoc, div_le_iff₀ (by linarith : 0 < p)]
  linarith

theorem power_conjugate {p : ℝ} (hp : 1 < p) :
    p.HolderConjugate (power p)⁻¹ := by
  have H : 0 < p := by linarith
  refine Real.holderConjugate_iff.mpr ⟨hp, ?_⟩
  rw [inv_inv]
  unfold power
  field_simp
  ring

omit [IsProbabilityMeasure μ] in
theorem measurable_charge {Z : Ω → ℝ} (hz : AEMeasurable Z μ) (l : ℝ) :
    AEMeasurable (fun w => charge (l*Z w)) μ :=
  ((hz.const_mul l).pow_const (2 : ℕ)).min aemeasurable_const

theorem integrable_charge {Z : Ω → ℝ} (hz : AEMeasurable Z μ) (l : ℝ) :
    Integrable (fun w => charge (l*Z w)) μ := by
  apply (integrable_const (μ := μ) (1 : ℝ)).mono'
    (measurable_charge hz l).aestronglyMeasurable
  exact ae_of_all _ fun w => by
    rw [Real.norm_eq_abs, abs_of_nonneg (charge_nonneg _)]
    exact charge_le_one _

theorem integrable_inverse {Z : Ω → ℝ} (hz : AEMeasurable Z μ)
    {l c : ℝ} (hc : 0 ≤ c) (hc' : c < 1) (hcap : ∀ᵐ w ∂μ, l*Z w ≤ c) :
    Integrable (fun w => (factor (l*Z w))⁻¹) μ := by
  have hf : AEMeasurable (fun w => (factor (l*Z w))⁻¹) μ :=
    (aemeasurable_const.sub ((hz.const_mul l).max aemeasurable_const)).inv
  apply (integrable_const (μ := μ) (1-c)⁻¹).mono' hf.aestronglyMeasurable
  filter_upwards [hcap] with w hw
  have h := factor_lower hc hw
  have hc0 : 0 < 1-c := by linarith
  rw [Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (hc0.le.trans h))]
  exact inv_anti₀ hc0 h

theorem charge_product {p : ℝ} (hp : 1 < p) {Z : Ω → ℝ}
    (hz : MemLp Z (ENNReal.ofReal p) μ) (l : ℝ) :
    Integrable (fun w => |Z w| * charge (l*Z w) ^ power p) μ := by
  have hi := hz.integrable (ENNReal.one_le_ofReal.mpr hp.le)
  apply hi.abs.mono'
  · exact (hi.abs.aemeasurable.mul
      ((measurable_charge hz.aemeasurable l).pow_const (power p))).aestronglyMeasurable
  · exact ae_of_all _ fun w => by
      obtain ⟨a,b⟩ := charge_pow_bounds (l*Z w) (power_pos hp).le
      rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (abs_nonneg (Z w)) a)]
      exact mul_le_of_le_one_right (abs_nonneg _) b

/-- Hölder at the conjugate exponent, with no additional moment for the score. -/
theorem holder_charge {p : ℝ} (hp : 1 < p) {Z : Ω → ℝ}
    (hz : MemLp Z (ENNReal.ofReal p) μ) (l : ℝ) :
    (∫ w, |Z w| * charge (l*Z w) ^ power p ∂μ) ≤
      (∫ w, |Z w| ^ p ∂μ) ^ (1/p) *
      (∫ w, charge (l*Z w) ∂μ) ^ power p := by
  have hv := power_pos hp
  let f := fun w => |Z w|
  let g := fun w => charge (l*Z w) ^ power p
  have hf : MemLp f (ENNReal.ofReal p) μ := hz.abs
  have hg : MemLp g (ENNReal.ofReal (power p)⁻¹) μ := by
    apply MemLp.of_bound ((measurable_charge hz.aemeasurable l).pow_const
      (power p)).aestronglyMeasurable 1
    exact ae_of_all _ fun w => by
      obtain ⟨a,b⟩ := charge_pow_bounds (l*Z w) hv.le
      rw [Real.norm_eq_abs, abs_of_nonneg a]
      exact b
  have h := integral_mul_le_Lp_mul_Lq_of_nonneg (power_conjugate hp)
    (ae_of_all μ (fun w => abs_nonneg (Z w)))
    (ae_of_all μ (fun w => (charge_pow_bounds (l*Z w) hv.le).1)) hf hg
  have he : (fun w => (g w) ^ (power p)⁻¹) = fun w => charge (l*Z w) :=
    funext fun w => Real.rpow_rpow_inv (charge_nonneg _) hv.ne'
  rw [he, one_div (power p)⁻¹, inv_inv] at h
  exact h

/-- Deterministic single-draw bound for the historic clipped multiplier.
The charge is integrated at the very same stake as the inverse wealth. -/
theorem inverse_moment {p l c Δ σ : ℝ} {Z : Ω → ℝ}
    (hp : 1 < p) (hp' : p ≤ 2) (hl : 0 ≤ l) (hc : 0 ≤ c) (hc' : c < 1)
    (hz : MemLp Z (ENNReal.ofReal p) μ)
    (hcap : ∀ᵐ w ∂μ, l*Z w ≤ c)
    (hmean : (∫ w, Z w ∂μ) = -Δ)
    (hnorm : (∫ w, |Z w| ^ p ∂μ) ^ (1/p) ≤ σ) :
    (∫ w, (factor (l*Z w))⁻¹ ∂μ) ≤
      1 - l * (Δ - coeff c (power p) * σ *
        (∫ w, charge (l*Z w) ∂μ) ^ power p) := by
  let K := coeff c (power p)
  have hk : 0 ≤ K := zero_le_one.trans (coeff_ge _ _)
  have hnonneg : 0 ≤ (∫ w, charge (l*Z w) ∂μ) ^ power p :=
    Real.rpow_nonneg (integral_nonneg (fun w => charge_nonneg _)) _
  have hi := hz.integrable (ENNReal.one_le_ofReal.mpr hp.le)
  have hj := charge_product hp hz l
  have ha : Integrable (fun w => 1+l*Z w) μ := (integrable_const (μ := μ) (1 : ℝ)).add (hi.const_mul l)
  have hb := hj.const_mul (l*K)
  have hh := (holder_charge hp hz l).trans (mul_le_mul_of_nonneg_right hnorm hnonneg)
  calc
    _ ≤ ∫ w, 1 + l*Z w + l*K * (|Z w| * charge (l*Z w) ^ power p) ∂μ := by
      apply integral_mono_ae (integrable_inverse hz.aemeasurable hc hc' hcap) (ha.add hb)
      filter_upwards [hcap] with w hw
      have h := pointwise hc' (power_pos hp).le (power_le hp hp') hw
      rw [abs_mul, abs_of_nonneg hl] at h
      exact h.trans_eq (by dsimp [K]; ring)
    _ = 1 + l*(-Δ) + l*K * (∫ w, |Z w| * charge (l*Z w) ^ power p ∂μ) := by
      rw [integral_add ha hb, integral_add (integrable_const _) (hi.const_mul l),
        integral_const_mul, integral_const_mul, hmean]
      simp
    _ ≤ 1 + l*(-Δ) + l*K * (σ * (∫ w, charge (l*Z w) ∂μ) ^ power p) :=
      add_le_add_left (mul_le_mul_of_nonneg_left hh (mul_nonneg hl hk)) _
    _ = _ := by dsimp [K]; ring

theorem charge_moment_pointwise {p : ℝ} (hp : 0 ≤ p) (hp' : p ≤ 2) (y : ℝ) :
    charge y ≤ |y| ^ p := by
  rcases le_total |y| 1 with h | h
  · apply le_trans (min_le_left _ _)
    rw [← sq_abs y, ← Real.rpow_two]
    exact Real.rpow_le_rpow_of_exponent_ge' (abs_nonneg y) h hp hp'
  · exact (charge_le_one y).trans (Real.one_le_rpow h hp)

/-- Same-stake moment bound, including l = 0. -/
theorem charge_moment {p l σ : ℝ} {Z : Ω → ℝ}
    (hp : 1 < p) (hp' : p ≤ 2) (hl : 0 ≤ l)
    (hz : MemLp Z (ENNReal.ofReal p) μ)
    (hnorm : (∫ w, |Z w| ^ p ∂μ) ^ (1/p) ≤ σ) :
    (∫ w, charge (l*Z w) ∂μ) ≤ (l*σ) ^ p := by
  have hp0 : 0 < p := by linarith
  have hn : 0 ≤ ∫ w, |Z w| ^ p ∂μ :=
    integral_nonneg fun w => Real.rpow_nonneg (abs_nonneg _) _
  have hs : 0 ≤ σ := (Real.rpow_nonneg hn _).trans hnorm
  have hm := Real.rpow_le_rpow (Real.rpow_nonneg hn _) hnorm hp0.le
  rw [one_div, Real.rpow_inv_rpow hn hp0.ne'] at hm
  have hi : Integrable (fun w => |Z w| ^ p) μ := by
    simpa only [Real.norm_eq_abs, ENNReal.toReal_ofReal hp0.le] using
      hz.integrable_norm_rpow'
  calc
    _ ≤ ∫ w, l^p * |Z w| ^ p ∂μ := by
      apply integral_mono (integrable_charge hz.aemeasurable l) (hi.const_mul _)
      intro w
      have hh := charge_moment_pointwise hp0.le hp' (l*Z w)
      rwa [abs_mul, abs_of_nonneg hl, Real.mul_rpow hl (abs_nonneg _)] at hh
    _ ≤ _ := by
      rw [integral_const_mul, Real.mul_rpow hl hs]
      exact mul_le_mul_of_nonneg_left hm (Real.rpow_nonneg hl _)

/-- Inverse-moment estimate with the uniform coefficient in the finite-sample
statement, using both deterministic bounds on the expected charge. -/
theorem inverse_exponential {p l c Δ σ V W : ℝ} {Z : Ω → ℝ}
    (hp : 1 < p) (hp' : p ≤ 2) (hl : 0 ≤ l) (hc : 0 ≤ c) (hc' : c < 1)
    (hz : MemLp Z (ENNReal.ofReal p) μ)
    (hcap : ∀ᵐ w ∂μ, l*Z w ≤ c)
    (hmean : (∫ w, Z w ∂μ) = -Δ)
    (hnorm : (∫ w, |Z w| ^ p ∂μ) ^ (1/p) ≤ σ)
    (hv : (∫ w, charge (l*Z w) ∂μ) ≤ V)
    (hgap : W ≤ l * (Δ - (1-c)⁻¹ * σ *
      (min ((l*σ)^p) V) ^ power p)) :
    (∫ w, (factor (l*Z w))⁻¹ ∂μ) ≤ Real.exp (-W) := by
  have hs : 0 ≤ σ :=
    (Real.rpow_nonneg (integral_nonneg fun w => Real.rpow_nonneg (abs_nonneg _) _) _).trans hnorm
  have hn : 0 ≤ ∫ w, charge (l*Z w) ∂μ := integral_nonneg fun _ => charge_nonneg _
  have hq := Real.rpow_le_rpow hn (le_min (charge_moment hp hp' hl hz hnorm) hv)
    (power_pos hp).le
  have hb := mul_le_mul
    (mul_le_mul_of_nonneg_right (coeff_bound hc hc' (power_le hp hp')) hs)
    hq (Real.rpow_nonneg hn _) (mul_nonneg (inv_nonneg.mpr (by linarith)) hs)
  apply (inverse_moment hp hp' hl hc hc' hz hcap hmean hnorm).trans
  apply le_trans _ (Real.add_one_le_exp (-W))
  linarith [mul_le_mul_of_nonneg_left hb hl]

theorem scale_identity {p : ℝ} (hp : 1 < p) {t : ℝ} (ht : 0 < t) :
    t * (t^p)^power p = t^p := by
  have hp0 : 0 < p := by linarith
  rw [← Real.rpow_mul ht.le, show p * power p = p-1 by
    unfold power; field_simp, Real.rpow_sub_one ht.ne']
  field_simp

theorem scale_root {p x : ℝ} (hp : 1 < p) (hx : 0 < x) :
    x^(1/p) * x^power p = x := by
  have hp0 : 0 < p := by linarith
  rw [← Real.rpow_add hx, show 1/p + power p = 1 by
    unfold power; field_simp; ring, Real.rpow_one]

/-- Convex interpolation handles the entire interior range of stakes. -/
theorem interpolate {p t a b K d W : ℝ}
    (hp : 1 < p) (ha : 0 ≤ a) (ht : a ≤ t) (ht' : t ≤ b)
    (hk : 0 ≤ K) (hd : 0 ≤ d)
    (hleft : K*a^p - d*a ≤ -W)
    (hright : K*b^p - d*b ≤ -W) :
    K*t^p - d*t ≤ -W := by
  have hf : ConvexOn ℝ (Ici (0:ℝ)) (fun y : ℝ => K*y^p - d*y) :=
    ((convexOn_rpow hp.le).smul hk).sub ((concaveOn_id (convex_Ici (0:ℝ))).smul hd)
  have hseg : t ∈ segment ℝ a b := by
    rw [segment_eq_Icc (ht.trans ht')]
    exact ⟨ht,ht'⟩
  exact (hf.le_on_segment ha ((ha.trans ht).trans ht') hseg).trans (max_le hleft hright)

/-- The capped moment envelope is convex up to its switch in the
scale-multiplied inequality and then has a linear lower bound. -/
theorem two_endpoints {p t a b K d W : ℝ}
    (hp : 1 < p) (ha : 0 < a) (hab : a ≤ b) (hat : a ≤ t)
    (hk : 0 ≤ K) (hd : 0 ≤ d) (hw : 0 ≤ W)
    (hleft : K*a^p - d*a ≤ -W)
    (hright : K*b^p - d*b ≤ -W) :
    W ≤ t * (d - K * (min (t^p) (b^p)) ^ power p) := by
  have htp := ha.trans_le hat
  have hbp := ha.trans_le hab
  have hp0 : 0 ≤ p := by linarith
  rcases le_total t b with h | h
  · rw [min_eq_left (Real.rpow_le_rpow htp.le h hp0)]
    have he := interpolate hp ha.le hat h hk hd hleft hright
    linarith [congrArg (K*·) (scale_identity hp htp)]
  · rw [min_eq_right (Real.rpow_le_rpow hbp.le h hp0)]
    have he : W ≤ b * (d - K * (b^p) ^ power p) := by
      linarith [congrArg (K*·) (scale_identity hp hbp)]
    have hs : 0 ≤ d - K * (b^p) ^ power p :=
      nonneg_of_mul_nonneg_right (hw.trans he) hbp
    exact he.trans (mul_le_mul_of_nonneg_right h hs)

theorem bracket_rate {p l U c x σ H w Δ K : ℝ}
    (hp : 1 < p) (hc : 0 < c) (hU : 0 < U)
    (hx : 0 < x) (hs : 0 < σ) (hH : 1 ≤ H)
    (hw : 0 ≤ w) (hk : 0 ≤ K)
    (hmin : min (c/U) (x^(1/p)/σ) ≤ l)
    (hmax : l ≤ c/U)
    (hleft : (K+w)*σ*x^power p ≤ Δ)
    (hright : (K*H^power p+w*H^(-(1/p)))*σ*x^power p ≤ Δ)
    (hsmall : K*σ*x^power p + w*U*x/c ≤ Δ) :
    w*x ≤ l * (Δ - K*σ*(min ((l*σ)^p) (H*x)) ^ power p) := by
  have hp0 : 0 < p := by linarith
  have hH0 : 0 < H := zero_lt_one.trans_le hH
  have hpow := (power_pos hp).le
  have hX := Real.rpow_pos_of_pos hx (1/p)
  have hXv := Real.rpow_pos_of_pos hx (power p)
  have hHX := mul_pos hH0 hx
  have hHXp := Real.rpow_pos_of_pos hHX (1/p)
  have hab := Real.rpow_le_rpow hx.le (le_mul_of_one_le_left hx.le hH) (by positivity : 0 ≤ 1/p)
  have hA : (x^(1/p))^p = x := by
    rw [one_div, Real.rpow_inv_rpow hx.le hp0.ne']
  have hB : ((H*x)^(1/p))^p = H*x := by
    rw [one_div, Real.rpow_inv_rpow hHX.le hp0.ne']
  have hl : 0 < l := (lt_min (div_pos hc hU) (div_pos hX hs)).trans_le hmin
  rcases le_total (x^(1/p)) (l*σ) with h | h
  · have hD : 0 ≤ Δ := le_trans (by positivity) hleft
    have ha : (K*σ) * (x^(1/p))^p - Δ * x^(1/p) ≤ -(σ*(w*x)) := by
      rw [hA]
      have hz := mul_le_mul_of_nonneg_left hleft hX.le
      have hid := congrArg (fun u : ℝ => (K+w)*σ*u) (scale_root hp hx)
      linarith
    have hb : (K*σ) * ((H*x)^(1/p))^p - Δ * (H*x)^(1/p) ≤ -(σ*(w*x)) := by
      rw [hB]
      have hv : (H*x)^(1/p) * (H^power p * x^power p) = H*x := by
        rw [← Real.mul_rpow hH0.le hx.le, scale_root hp hHX]
      have hw' : (H*x)^(1/p) * (H^(-(1/p)) * x^power p) = x := by
        rw [Real.mul_rpow hH0.le hx.le, Real.rpow_neg hH0.le]
        have hr := Real.rpow_pos_of_pos hH0 (1/p)
        calc
          _ = (H^(1/p) * (H^(1/p))⁻¹) * (x^(1/p) * x^power p) := by ring
          _ = x := by rw [mul_inv_cancel₀ hr.ne', one_mul, scale_root hp hx]
      have hz := mul_le_mul_of_nonneg_left hright hHXp.le
      have h₁ := congrArg (fun u : ℝ => K*σ*u) hv
      have h₂ := congrArg (fun u : ℝ => w*σ*u) hw'
      linarith
    have hrate := two_endpoints hp hX hab h (mul_nonneg hk hs.le) hD
      (mul_nonneg hs.le (mul_nonneg hw hx.le)) ha hb
    rw [hB] at hrate
    apply le_of_mul_le_mul_left _ hs
    linarith
  · have he : l = c/U ∨ l = x^(1/p)/σ := by
      have ht := (le_div_iff₀ hs).mpr h
      rcases le_total (c/U) (x^(1/p)/σ) with h₁ | h₁
      · left
        exact le_antisymm hmax (by rwa [min_eq_left h₁] at hmin)
      · right
        exact le_antisymm ht (by rwa [min_eq_right h₁] at hmin)
    have hz : min ((l*σ)^p) (H*x) ≤ x :=
      (min_le_left _ _).trans ((Real.rpow_le_rpow (mul_pos hl hs).le h hp0.le).trans_eq hA)
    have hb := Real.rpow_le_rpow
      (le_min (Real.rpow_nonneg (mul_pos hl hs).le p) hHX.le) hz hpow
    have hj := mul_le_mul_of_nonneg_left hb (mul_nonneg hk hs.le)
    apply le_trans _ (mul_le_mul_of_nonneg_left (sub_le_sub_left hj Δ) hl.le)
    rcases he with he | he
    · rw [he]
      have ht : w*x = (c/U)*(w*U*x/c) := by field_simp
      rw [ht]
      exact mul_le_mul_of_nonneg_left (by linarith) (div_pos hc hU).le
    · have ht : l*σ=x^(1/p) := (eq_div_iff hs.ne').mp he
      have h1 := congrArg (fun u : ℝ => w*u) (scale_root hp hx)
      rw [← ht] at h1
      linarith [mul_le_mul_of_nonneg_left hleft hl.le]

/-- Sufficient coefficient from the main manuscript at inverse power one. -/
def detectionConstant (p c H ρ : ℝ) : ℝ :=
  max ((1-c)⁻¹ + ρ⁻¹)
    ((1-c)⁻¹ * H^power p + ρ⁻¹ * H^(-(1/p)))

def radius (p c U σ x : ℝ) : ℝ := max (σ*x^power p) (U*x/c)

/-- Full deterministic one-step implication on the active bracket.  Here x
is L/n and w is n/k; the only population bracket restriction is the
expected truncated square. No sampling or time iteration occurs here. -/
theorem finite_one_step {p l U c x σ H w Δ ρ : ℝ} {Z : Ω → ℝ}
    (hp : 1 < p) (hp' : p ≤ 2) (hc : 0 < c) (hc' : c < 1) (hU : 0 < U)
    (hx : 0 < x) (hs : 0 < σ) (hH : 1 ≤ H)
    (hρ : 0 < ρ) (hw : 0 ≤ w) (hw' : w ≤ ρ⁻¹)
    (hz : MemLp Z (ENNReal.ofReal p) μ)
    (hu : ∀ᵐ ω ∂μ, Z ω ≤ U)
    (hmean : (∫ ω, Z ω ∂μ) = -Δ)
    (hnorm : (∫ ω, |Z ω| ^ p ∂μ) ^ (1/p) ≤ σ)
    (hmin : min (c/U) (x^(1/p)/σ) ≤ l)
    (hmax : l ≤ c/U)
    (hv : (∫ ω, charge (l*Z ω) ∂μ) ≤ H*x)
    (hgap : detectionConstant p c H ρ * radius p c U σ x ≤ Δ) :
    (∫ ω, (factor (l*Z ω))⁻¹ ∂μ) ≤ Real.exp (-(w*x)) := by
  let K := (1-c)⁻¹
  have hk : 0 ≤ K := inv_nonneg.mpr (by linarith)
  have hH0 := zero_lt_one.trans_le hH
  have hvx := Real.rpow_nonneg hx.le (power p)
  have hlow : 0 ≤ σ*x^power p := mul_nonneg hs.le hvx
  have h1 : σ*x^power p ≤ radius p c U σ x := le_max_left _ _
  have h2 : U*x/c ≤ radius p c U σ x := le_max_right _ _
  have hC : K+ρ⁻¹ ≤ detectionConstant p c H ρ := le_max_left _ _
  have hC0 : 0 ≤ detectionConstant p c H ρ :=
    (add_nonneg hk (inv_nonneg.mpr hρ.le)).trans hC
  have hmid : (K+w)*radius p c U σ x ≤ Δ :=
    (mul_le_mul_of_nonneg_right ((add_le_add_left hw' K).trans hC)
      (hlow.trans h1)).trans hgap
  have hleft : (K+w)*σ*x^power p ≤ Δ := by
    rw [mul_assoc]
    exact (mul_le_mul_of_nonneg_left h1 (add_nonneg hk hw)).trans hmid
  have hright : (K*H^power p+w*H^(-(1/p)))*σ*x^power p ≤ Δ := by
    have hh : K*H^power p+w*H^(-(1/p)) ≤ detectionConstant p c H ρ :=
      (add_le_add_left (mul_le_mul_of_nonneg_right hw'
        (Real.rpow_nonneg hH0.le (-(1/p)))) (K*H^power p)).trans (le_max_right _ _)
    rw [mul_assoc]
    exact (mul_le_mul hh h1 hlow hC0).trans hgap
  have hsmall : K*σ*x^power p + w*U*x/c ≤ Δ := by
    calc
      _ = K*(σ*x^power p) + w*(U*x/c) := by ring
      _ ≤ K*radius p c U σ x + w*radius p c U σ x :=
        add_le_add (mul_le_mul_of_nonneg_left h1 hk) (mul_le_mul_of_nonneg_left h2 hw)
      _ ≤ _ := by rw [← add_mul]; exact hmid
  have hl : 0 ≤ l := (le_min (div_nonneg hc.le hU.le)
    (div_nonneg (Real.rpow_nonneg hx.le _) hs.le)).trans hmin
  have hcap : ∀ᵐ ω ∂μ, l*Z ω ≤ c := by
    filter_upwards [hu] with ω hw0
    exact (mul_le_mul_of_nonneg_left hw0 hl).trans ((le_div_iff₀ hU).mp hmax)
  exact inverse_exponential hp hp' hl hc.le hc' hz hcap hmean hnorm hv
    (bracket_rate hp hc hU hx hs hH hw hk hmin hmax hleft hright hsmall)

/-- The definition on scaled scores agrees with the actual lower clip. -/
theorem clipping_equivalence {l : ℝ} (hl : 0 < l) (z : ℝ) :
    factor (l*z) = 1 - l * max z (-(1/l)) := by
  unfold factor
  rw [mul_max_of_nonneg _ _ hl.le]
  have he : l * -(1/l) = -1 := by field_simp
  rw [he]

theorem zero_stake (z : ℝ) : factor (0*z) = 1 := by
  norm_num [factor]

/-- Lower endpoint of the active bracket. -/
theorem lower_charge {p U c σ x : ℝ} {Z : Ω → ℝ}
    (hp : 1 < p) (hp' : p ≤ 2) (hc : 0 < c) (hU : 0 < U)
    (hx : 0 < x) (hs : 0 < σ)
    (hz : MemLp Z (ENNReal.ofReal p) μ)
    (hnorm : (∫ w, |Z w| ^ p ∂μ) ^ (1/p) ≤ σ) :
    (∫ w, charge (min (c/U) (x^(1/p)/σ) * Z w) ∂μ) ≤ x := by
  have hp0 : 0 < p := by linarith
  have hl := le_min (div_nonneg hc.le hU.le)
      (div_nonneg (Real.rpow_nonneg hx.le (1/p)) hs.le)
  apply (charge_moment hp hp' hl hz hnorm).trans
  have hu := (le_div_iff₀ hs).mp (min_le_right (c/U) (x^(1/p)/σ))
  apply (Real.rpow_le_rpow (mul_nonneg hl hs.le) hu hp0.le).trans
  rw [one_div, Real.rpow_inv_rpow hx.le hp0.ne']

/-- Uniform price in the coordinates used by the historical account. -/
theorem inverse_uniform {p l c Δ σ : ℝ} {Z : Ω → ℝ}
    (hp : 1 < p) (hp' : p ≤ 2) (hl : 0 ≤ l) (hc : 0 ≤ c) (hc' : c < 1)
    (hz : MemLp Z (ENNReal.ofReal p) μ)
    (hcap : ∀ᵐ w ∂μ, l*Z w ≤ c)
    (hmean : (∫ w, Z w ∂μ) = -Δ)
    (hnorm : (∫ w, |Z w| ^ p ∂μ) ^ (1/p) ≤ σ) :
    (∫ w, (1-max (l*Z w) (-1))⁻¹ ∂μ) ≤
      1 - l * (Δ - (1-c)⁻¹ * σ *
        (∫ w, min ((l*Z w)^2) 1 ∂μ) ^ (1-p⁻¹)) := by
  have h0 : 0 < p := by linarith
  have he : 1-p⁻¹ = power p := by unfold power; field_simp
  rw [he]
  apply (inverse_moment hp hp' hl hc hc' hz hcap hmean hnorm).trans
  have hs : 0 ≤ σ :=
    (Real.rpow_nonneg (integral_nonneg fun w => Real.rpow_nonneg (abs_nonneg _) _) _).trans hnorm
  have hv : 0 ≤ (∫ w, charge (l*Z w) ∂μ) ^ power p :=
    Real.rpow_nonneg (integral_nonneg fun w => charge_nonneg _) _
  exact sub_le_sub_left (mul_le_mul_of_nonneg_left (sub_le_sub_left
    (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
      (coeff_bound hc hc' (power_le hp hp')) hs) hv) Δ) hl) 1

/-- The law-level bracket statistic is increasing in nonnegative stakes. -/
theorem mean_charge_monotone {Z : Ω → ℝ} (hz : AEMeasurable Z μ) :
    MonotoneOn (fun l : ℝ => ∫ w, charge (l*Z w) ∂μ) (Ici 0) := by
  intro a ha b _ hab
  have h0 : 0 ≤ a := ha
  have hs : a^2 ≤ b^2 := by nlinarith
  apply integral_mono (integrable_charge hz a) (integrable_charge hz b)
  intro w
  change min ((a*Z w)^2) 1 ≤ min ((b*Z w)^2) 1
  rw [mul_pow, mul_pow]
  exact min_le_min (mul_le_mul_of_nonneg_right hs (sq_nonneg _)) le_rfl

#print axioms pointwise
#print axioms holder_charge
#print axioms inverse_moment
#print axioms charge_moment
#print axioms inverse_exponential
#print axioms bracket_rate
#print axioms clipping_equivalence
#print axioms lower_charge
#print axioms inverse_uniform
#print axioms mean_charge_monotone
#print axioms finite_one_step
end StrategicRisk.Inverse
