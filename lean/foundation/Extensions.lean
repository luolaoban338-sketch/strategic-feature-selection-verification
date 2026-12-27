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
namespace StrategicRisk.Extensions



/- Proof volume, pp. 193-195. Measure time including the current draw.
A wing has exponent k, with lengths M, 2M, ... before the middle. -/
def dyad (M k : ℕ) := M * 2^k

def wing (M : ℕ) : ℕ → ℕ
  | 0 => 0
  | k+1 => wing M k + dyad M k

theorem double_length (M k : ℕ) : dyad M (k+1) = 2 * dyad M k := by
  simp only [dyad, pow_succ]
  ring

theorem wing_sum (M k : ℕ) : wing M k + M = dyad M k := by
  induction k with
  | zero => simp [dyad, wing]
  | succ k ih => rw [wing,double_length]; omega

theorem dyad_step {a b M : ℕ} (hlt : a < b) :
    2 * dyad M a ≤ dyad M b := by
  rw [← double_length]
  exact Nat.mul_le_mul_left M (Nat.pow_le_pow_right (by decide) hlt)

def Fits (N M k : ℕ) : Prop := 3 * dyad M k ≤ N + 2*M
def Final (N M k : ℕ) : Prop := Fits N M k ∧ ¬ Fits N M (k+1)

theorem exists_final {N M : ℕ} (hM : 0 < M) (hN : 4*M ≤ N) :
    ∃ k, Final N M k := by
  classical
  have h : ∃ k, ¬ Fits N M k := by
    refine ⟨N+2*M, ?_⟩
    have hh := Nat.lt_two_pow_self (n:=N+2*M)
    have hb : 2^(N+2*M) ≤ dyad M (N+2*M) := Nat.le_mul_of_pos_left _ hM
    unfold Fits
    omega
  have hpos : Nat.find h ≠ 0 := by
    intro he
    have hbad := Nat.find_spec h
    rw [he] at hbad
    simp [Fits,dyad] at hbad
    omega
  refine ⟨Nat.find h - 1, ?_, ?_⟩
  · exact of_not_not (Nat.find_min h (by omega))
  · rw [Nat.sub_add_cancel (by omega : 1 ≤ Nat.find h)]
    exact Nat.find_spec h

theorem final_maximal {N M k i : ℕ} (hk : Final N M k) (hi : Fits N M i) : i ≤ k := by
  by_contra! hlt
  have hn := hk.2
  unfold Fits at *
  rw [double_length] at hn
  have := dyad_step (M:=M) hlt
  omega

def middle (N M k : ℕ) := N - 2 * wing M k

/-- All steps before the last block. The three cases correspond to the
ascending wing, central block and descending wing, with t draws left in b. -/
def BeforeLast (N M k b j t : ℕ) : Prop :=
  0 < t ∧ t ≤ b ∧ (
   (∃ i < k, b = dyad M i ∧ j = N - wing M i - b + t) ∨
   (b = middle N M k ∧ j = wing M k + t) ∨
   (∃ i < k, 0 < i ∧ b = dyad M i ∧ j = wing M i + t))

theorem prefix_bound {N M k b j t : ℕ}
    (hn : 4*M ≤ N) (hk : Final N M k) (hd : BeforeLast N M k b j t) :
    M < j ∧ b < 8*j := by
  have fit1 : Fits N M 1 := by unfold Fits dyad; norm_num; omega
  have h0 := final_maximal hk fit1
  have hr := dyad_step (M:=M) (show 0 < k from h0)
  have hw := wing_sum M k
  have ha := hk.1
  have hb := hk.2
  unfold Fits at ha hb
  rw [double_length] at hb
  simp only [dyad, pow_zero, mul_one] at hr
  change 2*M ≤ dyad M k at hr
  rcases hd with ⟨ht,htb,(⟨i,hi,he,hj⟩|⟨he,hj⟩|⟨i,hi,h0i,he,hj⟩)⟩
  · have := wing_sum M i
    have := dyad_step (M:=M) hi
    omega
  · unfold middle at he
    omega
  · have := wing_sum M i
    have hle := dyad_step (M:=M) h0i
    rw [show dyad M 0 = M by simp [dyad]] at hle
    omega

/-- A witness for every integer pilot length from the indicated cutoff on. -/
theorem sharp_family (M : ℕ) (hm : 1000 ≤ M) :
    let N := 10*M-1
    let b := 8*M-1
    4*M ≤ N ∧ N^3 < M^4 ∧ Final N M 1 ∧
    BeforeLast N M 1 b (M+1) 1 ∧ 4*(M+1) < b ∧ b+9 = 8*(M+1) := by
  dsimp only
  have hn : (10*M-1)^3 < M^4 := calc
    _ < (10*M)^3 := Nat.pow_lt_pow_left (by omega) (by decide)
    _ = M^3*1000 := by ring
    _ ≤ M^3*M := Nat.mul_le_mul_left _ hm
    _ = _ := by ring
  refine ⟨by omega,hn,?_,?_,by omega,by omega⟩
  · unfold Final Fits dyad
    norm_num
    omega
  · refine ⟨by omega,by omega,Or.inr (Or.inl ?_)⟩
    simp [middle,wing,dyad]
    omega

/-- Every proposed smaller real multiplier fails for arbitrarily large pilots. -/
theorem sharp_real (C : ℝ) (hC : C < 8) (K : ℕ) :
    ∃ M : ℕ, K ≤ M ∧ 1000 ≤ M ∧ C * (↑(M+1 : ℕ) : ℝ) < ↑(8*M-1 : ℕ) := by
  obtain ⟨m,hm⟩ := exists_nat_gt (9/(8-C))
  let M := m+K+1000
  have h : (m:ℝ) ≤ (M:ℝ) := by exact_mod_cast (by unfold M; omega : m ≤ M)
  have he := (div_lt_iff₀ (by linarith : 0 < 8-C)).mp (hm.trans_le h)
  refine ⟨M,by unfold M;omega,by unfold M;omega,?_⟩
  rw [Nat.cast_sub (by unfold M;omega)]
  push_cast
  nlinarith


/-- Proof volume, p. 173. Bounds are simultaneous in the law and the two edges.
F and G include the normalization by s times the edge width times the square root
of the remaining time. The signed term R need not be nonnegative. -/
theorem uniform_absorption {ι : Type*} {F G R : ℕ → ι → ℝ} {δ : ℝ}
    (hd : 0 < δ)
    (hgap : ∀ᶠ n in atTop, ∀ i, F n i ≤ G n i - δ)
    (hsmall : ∀ ε : ℝ, 0 < ε → ∀ᶠ n in atTop, ∀ i, |R n i| ≤ ε) :
    ∀ᶠ n in atTop, ∀ i, F n i ≤ G n i + R n i := by
  filter_upwards [hgap,hsmall δ hd] with n hn hr i
  linarith [(abs_le.mp (hr i)).1,hn i]

theorem edge_margins (v : ℝ) (hv : 1 ≤ v) (hv' : v ≤ 2) :
    let η : ℝ := 1/32
    (v + 1/v)/2 ≤ (2-2*η)-1/8 ∧
    max (η/(1-η)-(1-η)/4) (-(1/2-η)/(1+η)) ≤ (-2*η)-1/8 := by
  dsimp
  constructor
  · have hu : 1/v ≤ 5/2-v := by
      rw [div_le_iff₀ (by linarith : 0 < v)]
      nlinarith
    linarith
  · norm_num

/-- Proof volume, p. 273. Only a zero singleton certifies equality from the interval alone. -/
theorem zero_enclosure {x δ : ℝ} (hd : 0 ≤ δ) :
    (∀ y : ℝ, |x-y| ≤ δ → y = 0) ↔ (x = 0 ∧ δ = 0) := by
  constructor
  · intro h
    have hx := h x (by simpa using hd)
    have he := h (x+δ) (by simp [abs_of_nonneg hd])
    exact ⟨hx,by linarith⟩
  · rintro ⟨rfl,rfl⟩ y hy
    simpa using hy


/-- The cost domain can be arbitrary. Each representative must be feasible.
The uniform approximation bound is only used within the matching stratum. -/
theorem certificate {X R : Type*} [Nonempty X] [Nonempty R]
    (D : X → ℝ) (rep : R → X) (eval : R → ℝ) (rmin : R)
    {E K : ℝ} 
    (hD : ∀ x, 0 ≤ D x)
    (hnet : ∀ x, ∃ r, D (rep r) ≤ D x + K)
    (hmin : ∀ r, eval rmin ≤ eval r)
    (herr : ∀ r, |eval r-D (rep r)| ≤ E) :
    (⨅ x, D x) - K - 2*E ≤ eval rmin - K - E ∧
    eval rmin - K - E ≤ (⨅ x, D x) := by
  have hbb : BddBelow (Set.range D) := ⟨0,by rintro _ ⟨x,rfl⟩; exact hD x⟩
  constructor
  · linarith [(abs_le.mp (herr rmin)).1, ciInf_le hbb (rep rmin)]
  · apply le_ciInf
    intro x
    obtain ⟨r,hr⟩ := hnet x
    linarith [(abs_le.mp (herr r)).2,hmin r]

/-- The historical fractions can depend on every earlier observation. -/
theorem copy_path (L Z W V : ℕ → ℝ)
    (hi : W 0 = V 0)
    (hw : ∀ i, W (i+1) = W i * (1-L i*Z i))
    (hv : ∀ i, V (i+1) = V i * (1-max (L i*Z i) (-1)))
    {n : ℕ} (hc : ∀ i < n, -(L i*Z i) ≤ 1) :
    ∀ i ≤ n, W i = V i := by
  intro i
  induction i with
  | zero => exact fun _ => hi
  | succ i ih =>
    intro h
    have hl : i < n := h
    rw [hw,hv,ih hl.le,max_eq_left (by linarith [hc i hl])]


variable {Ω : Type*} [MeasurableSpace Ω]

/-- Proof volume, p. 91. No gain clip on any eligible step. -/
def noClip (L Z : ℕ → Ω → ℝ) (k : ℕ) : Set Ω :=
  {w | ∀ j < k, -(L j w * Z j w) ≤ 1}

theorem no_clip_probability (Q : ℕ → Measure Ω) [∀ n, IsProbabilityMeasure (Q n)]
    (L Z : ℕ → ℕ → Ω → ℝ) (k : ℕ → ℕ) (scale : ℕ → ℝ)
    (hs : ∀ n, 0 < scale n)
    (htight : ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 < C ∧ ∀ᶠ n in atTop,
      (Q n).real {w | ∃ j < k n, C < scale n * |L n j w|} ≤ ε)
    (htail : ∀ η ε : ℝ, 0 < η → 0 < ε → ∀ᶠ n in atTop,
      (Q n).real {w | ∃ j < k n, η * scale n < |Z n j w|} ≤ ε)
    {ε : ℝ} (he : 0 < ε) :
    ∀ᶠ n in atTop, (Q n).real (noClip (L n) (Z n) (k n))ᶜ ≤ ε := by
  obtain ⟨C,hc,hf⟩ := htight (ε/2) (by linarith)
  filter_upwards [hf,htail (1/C) (ε/2) (by positivity) (by linarith)] with n h1 h2
  have hsum := (measureReal_union_le (μ:=Q n) _ _).trans (add_le_add h1 h2)
  refine (measureReal_mono ?_).trans (hsum.trans (by linarith))
  intro w hw
  by_contra hh
  apply hw
  intro j hj
  have hl : scale n * |L n j w| ≤ C := le_of_not_gt fun h => hh (Or.inl ⟨j,hj,h⟩)
  have hz : |Z n j w| ≤ 1/C * scale n := le_of_not_gt fun h => hh (Or.inr ⟨j,hj,h⟩)
  refine (neg_le_abs _).trans ?_
  rw [abs_mul]
  apply le_of_mul_le_mul_left _ (hs n)
  rw [← mul_assoc]
  refine (mul_le_mul hl hz (abs_nonneg _) hc.le).trans ?_
  rw [← mul_assoc,mul_one_div_cancel hc.ne',one_mul,mul_one]

/-- Transfer the historical miss to the original law. The density is dQ/dP.
Neither independence of the miss and the good events nor a positive lower
bound on the stake is used. -/
theorem transfer_mass {P Q : Measure Ω} [IsProbabilityMeasure P] [IsProbabilityMeasure Q]
    {D : Ω → ℝ} (hd : Integrable D P)
    (hD : ∀ s, MeasurableSet s → Q.real s = ∫ w in s, D w ∂P)
    {hist raw clean : Set Ω} {y : ℝ} (hm : MeasurableSet raw)
    (hcut : MeasurableSet {w | D w ≤ Real.exp y})
    (hcopy : hist ∩ clean ⊆ raw) :
    Q.real hist - Q.real cleanᶜ - Q.real {w | Real.exp y < D w} ≤
      P.real raw * Real.exp y := by
  let A := raw ∩ {w | D w ≤ Real.exp y}
  have ha : MeasurableSet A := hm.inter hcut
  have hmass : Q.real A ≤ P.real raw * Real.exp y := by
    rw [hD A ha]
    have hin : IntegrableOn (fun _ => Real.exp y) A P := (integrable_const _).integrableOn
    refine (setIntegral_mono_on hd.integrableOn hin ha (fun w hw => hw.2)).trans ?_
    rw [setIntegral_const,smul_eq_mul]
    exact mul_le_mul_of_nonneg_right (measureReal_mono inter_subset_left) (Real.exp_pos y).le
  have hsub : hist ⊆ A ∪ cleanᶜ ∪ {w | Real.exp y < D w} := by
    intro w hw
    by_cases h : w ∈ clean
    · rcases le_or_gt (D w) (Real.exp y) with ht|ht
      · exact Or.inl (Or.inl ⟨hcopy ⟨hw,h⟩,ht⟩)
      · exact Or.inr ht
    · exact Or.inl (Or.inr h)
  have hu := (measureReal_mono (μ:=Q) hsub).trans (measureReal_union_le _ _)
  linarith [measureReal_union_le (μ:=Q) A cleanᶜ]

/-- An eventual bound strictly below I suffices even when the exponent
has no limit. H already includes a positive likelihood tolerance. -/
theorem strict_rate {k p : ℕ → ℝ} {a H I : ℝ}
    (ha : 0 < a) (hh : H < I) (hk : Tendsto k atTop atTop)
    (hb : ∀ᶠ n in atTop, a ≤ p n * Real.exp (k n * H)) :
    ∃ J : ℝ, J < I ∧ ∀ᶠ n in atTop, 0 < p n ∧ -Real.log (p n) / k n ≤ J := by
  refine ⟨(I+H)/2, by linarith, ?_⟩
  have hd : 0 < (I-H)/2 := by linarith
  filter_upwards [hb,hk.eventually (eventually_gt_atTop 0),
      hk.eventually (eventually_ge_atTop (-Real.log a / ((I-H)/2)))] with n hn hkn hln
  have hp : 0 < p n := pos_of_mul_pos_left (ha.trans_le hn) (Real.exp_pos _).le
  have hl := Real.log_le_log ha hn
  rw [Real.log_mul hp.ne' (Real.exp_pos _).ne',Real.log_exp] at hl
  exact ⟨hp, (div_le_iff₀ hkn).mpr (by nlinarith [(div_le_iff₀ hd).mp hln])⟩



/-- The finite-square-exponential-moment branch on p. 91 of the proof volume, starting from the
probabilistic estimates on pp. 64-65. Q may depend on n. The time scale
can be sqrt(k), and the stake may depend on the full observed history. -/
theorem matched_raw_rate
    (P Q : ℕ → Measure Ω) [∀ n, IsProbabilityMeasure (P n)]
    [∀ n, IsProbabilityMeasure (Q n)] (D : ℕ → Ω → ℝ)
    (hd : ∀ n, Integrable (D n) (P n))
    (hD : ∀ n s, MeasurableSet s → (Q n).real s = ∫ w in s, D n w ∂(P n))
    (L Z W V : ℕ → ℕ → Ω → ℝ) (k : ℕ → ℕ) (scale : ℕ → ℝ)
    (hi : ∀ n w, W n 0 w = V n 0 w)
    (hw : ∀ n i w, W n (i+1) w = W n i w * (1-L n i w*Z n i w))
    (hv : ∀ n i w, V n (i+1) w = V n i w * (1-max (L n i w*Z n i w) (-1)))
    (ss : ∀ n, 0 < scale n)
    (htight : ∀ ε : ℝ, 0 < ε → ∃ C : ℝ, 0 < C ∧ ∀ᶠ n in atTop,
      (Q n).real {w | ∃ j < k n, C < scale n * |L n j w|} ≤ ε)
    (htail : ∀ η ε : ℝ, 0 < η → 0 < ε → ∀ᶠ n in atTop,
      (Q n).real {w | ∃ j < k n, η * scale n < |Z n j w|} ≤ ε)
    (level H I γ : ℝ) (hγ : 0 < γ) (hh : H < I)
    (hk : Tendsto (fun n => (k n : ℝ)) atTop atTop)
    (hm : ∀ n, MeasurableSet {w | ∀ j ≤ k n, W n j w < level})
    (hmD : ∀ n, MeasurableSet {w | D n w ≤ Real.exp (k n * H)})
    (hmiss : ∀ᶠ n in atTop, γ ≤ (Q n).real {w | ∀ j ≤ k n, V n j w < level})
    (hlike : ∀ᶠ n in atTop,
      (Q n).real {w | Real.exp (k n * H) < D n w} ≤ γ/4) :
    let p := fun n => (P n).real {w | ∀ j ≤ k n, W n j w < level}
    ∃ J : ℝ, J < I ∧ ∀ᶠ n in atTop, 0 < p n ∧ -Real.log (p n) / k n ≤ J := by
  refine strict_rate (a:=γ/2) (by linarith) hh hk ?_
  have hclean := no_clip_probability Q L Z k scale ss htight htail
    (ε:=γ/4) (by linarith)
  filter_upwards [hmiss,hlike,hclean] with n h1 h2 h3
  have hcopy : {w | ∀ j ≤ k n, V n j w < level} ∩ noClip (L n) (Z n) (k n) ⊆
      {w | ∀ j ≤ k n, W n j w < level} := by
    rintro w ⟨hwi,hci⟩ j hj
    have eq := copy_path (fun i => L n i w) (fun i => Z n i w)
      (fun i => W n i w) (fun i => V n i w) (hi n w) (fun i => hw n i w)
      (fun i => hv n i w) (n:=k n) hci j hj
    exact lt_of_eq_of_lt eq (hwi j hj)
  exact le_trans (by linarith only [h1,h2,h3]) (transfer_mass (hd n) (hD n) (hm n) (hmD n) hcopy)

/-- The other branch uses an event of arbitrarily small exponential cost
forcing every prefix to miss. No change of probability law is needed. -/
theorem arbitrarily_cheap_miss {p k : ℕ → ℝ}
    (hk : Tendsto k atTop atTop)
    (hu : ∀ n, p n ≤ 1)
    (hl : ∀ ε : ℝ, 0 < ε → ∀ᶠ n in atTop, Real.exp (-(k n * ε)) ≤ p n) :
    Tendsto (fun n => -Real.log (p n) / k n) atTop (𝓝 0) := by
  apply Metric.tendsto_nhds.mpr
  intro ε he
  filter_upwards [hk.eventually (eventually_gt_atTop 0),hl (ε/2) (by linarith)] with n hn hp
  have hp' := lt_of_lt_of_le (Real.exp_pos _) hp
  have ha := Real.log_le_log (Real.exp_pos _) hp
  have hb := Real.log_nonpos hp'.le (hu n)
  rw [Real.log_exp] at ha
  rw [Real.dist_eq,sub_zero,abs_of_nonneg (div_nonneg (neg_nonneg.mpr hb) hn.le)]
  exact (div_lt_iff₀ hn).mpr (by nlinarith [mul_pos he hn])

#print axioms double_length
#print axioms wing_sum
#print axioms dyad_step
#print axioms exists_final
#print axioms final_maximal
#print axioms prefix_bound
#print axioms sharp_family
#print axioms sharp_real
#print axioms uniform_absorption
#print axioms edge_margins
#print axioms zero_enclosure
#print axioms certificate
#print axioms copy_path
#print axioms no_clip_probability
#print axioms transfer_mass
#print axioms strict_rate
#print axioms matched_raw_rate
#print axioms arbitrarily_cheap_miss
end StrategicRisk.Extensions
