import Feedback

/- Mathematical contracts for the score, support and numeric interfaces.
No floating-point implementation is presumed to satisfy an interval bound. -/
noncomputable section
open MeasureTheory Set
open scoped ProbabilityTheory
open Certification.Feedback
namespace Certification.Revision

/- Strategic score conversion. The scale is the one used by the source
curve, even when a family uses a different upper bound for its bets. -/
theorem decode_gain (ε r d : ℝ) {U : ℝ} (hu : 0 < U) :
    -U * ((ε*r^2 - 2*d*r - d^2)/U) = (r+d)^2 - (1+ε)*r^2 := by
  field_simp
  ring

theorem decode_cell {U s lo hi : ℝ} (hu : 0 < U) (hs : s ∈ Icc lo hi) :
    -U*s ∈ Icc (-U*hi) (-U*lo) :=
  ⟨mul_le_mul_of_nonpos_left hs.2 (neg_nonpos.mpr hu.le),
   mul_le_mul_of_nonpos_left hs.1 (neg_nonpos.mpr hu.le)⟩

/- One may relax a common-cost image to a rectangle for an upper bound.
A lower bound needs a feasible witness or a separate argument. -/
theorem outer_approval {G : Type*} {K B : Set G} {p : G → ℝ} {u : ℝ}
    (hne : K.Nonempty) (hsub : K ⊆ B)
    (hu : ∀ g ∈ B, p g ≤ u) :
    sSup (p '' K) ≤ sSup (p '' B) ∧ sSup (p '' B) ≤ u := by
  have hb : ∀ t ∈ p '' B, t ≤ u := by
    rintro _ ⟨g,hg,rfl⟩
    exact hu g hg
  exact ⟨csSup_le_csSup ⟨u,hb⟩ (hne.image _) (image_mono hsub),
    csSup_le ((hne.mono hsub).image _) hb⟩

theorem feasible_lower {G : Type*} {K : Set G} {p : G → ℝ} {g : G} {l : ℝ}
    (h : g ∈ K) (hb : ∀ i ∈ K, p i ≤ 1) (hl : l ≤ p g) :
    l ≤ sSup (p '' K) := by
  refine hl.trans (le_csSup ⟨1, ?_⟩ (mem_image_of_mem _ h))
  rintro _ ⟨i,hi,rfl⟩
  exact hb i hi

/- An inclusion test at a closed cap must accept equality. -/
theorem feasible_interval {l x r c : ℝ} (hx : x ∈ Icc l r)
    (hl : 0 ≤ l) (hr : r ≤ c) : x ∈ Icc 0 c :=
  ⟨hl.trans hx.1, hx.2.trans hr⟩

theorem outside_interval {l x r c : ℝ} (hx : x ∈ Icc l r)
    (h : r < 0 ∨ c < l) : x ∉ Icc 0 c := by
  intro hy
  rcases h with h | h
  · exact (not_lt.mpr (hy.1.trans hx.2)) h
  · exact (not_lt.mpr (hx.1.trans hy.2)) h

/-- The centered first action has x²π = d. Rational brackets on π can
separate the two outcomes without taking a numerical square root. -/
theorem centered_cap {x c d l r : ℝ} (hx : 0 ≤ x) (hc : 0 ≤ c)
    (he : x^2 * Real.pi = d) (hl : l ≤ Real.pi) (hr : Real.pi ≤ r) :
    (d ≤ c^2*l → x ≤ c) ∧ (c^2*r < d → c < x) := by
  constructor
  · intro hd
    have t : x^2 ≤ c^2 := le_of_mul_le_mul_right
      (he.le.trans (hd.trans (mul_le_mul_of_nonneg_left hl (sq_nonneg c)))) Real.pi_pos
    nlinarith
  · intro hd
    have t : c^2 < x^2 := lt_of_mul_lt_mul_right
      (((mul_le_mul_of_nonneg_left hr (sq_nonneg c)).trans_lt hd).trans_eq he.symm)
      Real.pi_pos.le
    nlinarith

/- Center before summing and before taking within-cell maxima. -/
theorem centered_cell {ι : Type*} {s : Finset ι} (hs : s.Nonempty)
    (b g : ι → ℝ) (L H : ℝ) :
    s.sup' hs (fun i => b i - H + g i*L) =
       s.sup' hs (fun i => b i + g i*L) - H := by
  apply le_antisymm
  · refine Finset.sup'_le hs _ ?_
    intro i hi
    have e := Finset.le_sup' (fun j => b j + g j*L) hi
    linarith
  · obtain ⟨i,hi,he⟩ := Finset.exists_mem_eq_sup' hs (fun j => b j + g j*L)
    rw [he]
    have e := Finset.le_sup' (fun j => b j - H + g j*L) hi
    linarith

theorem centered_log_sum {ι : Type*} {s : Finset ι} (hs : s.Nonempty)
    (v : ι → ℝ) (H : ℝ) :
    Real.log (∑ i ∈ s, Real.exp (v i - H)) =
        Real.log (∑ i ∈ s, Real.exp (v i)) - H := by
  have hp : 0 < ∑ i ∈ s, Real.exp (v i) :=
    Finset.sum_pos (fun _ _ => Real.exp_pos _) hs
  simp only [Real.exp_sub, ← Finset.sum_div]
  rw [Real.log_div hp.ne' (Real.exp_pos _).ne', Real.log_exp]

theorem singleton_term (b g : ℝ) {N : ℝ} (hn : 1 < N) :
    Real.log (Real.exp (b - b + g*Real.log N)) / Real.log N = g := by
  rw [Real.log_exp, sub_self, zero_add, mul_div_cancel_right₀ _ (Real.log_pos hn).ne']

/- Nonnegative tilt parameters can absorb any strictly positive rescaling.
This applies to the entire transformed score, including a deadline shift. -/
theorem tilt_range {ι : Type*} (s : Finset ι) (p v : ι → ℝ) {a : ℝ} (ha : 0 < a) :
    (fun t : ℝ => ∑ i ∈ s, p i * Real.exp (t * (v i / a))) '' Ici 0 =
      (fun t : ℝ => ∑ i ∈ s, p i * Real.exp (t * v i)) '' Ici 0 := by
  ext z
  constructor
  · rintro ⟨t,ht,rfl⟩
    refine ⟨t/a, div_nonneg ht ha.le, ?_⟩
    refine Finset.sum_congr rfl ?_
    intro i _
    rw [div_mul_eq_mul_div, mul_div_assoc]
  · rintro ⟨t,ht,rfl⟩
    refine ⟨t*a, mul_nonneg ht ha.le, ?_⟩
    refine Finset.sum_congr rfl ?_
    intro i _
    rw [mul_assoc, mul_div_cancel₀ _ ha.ne']

theorem loss_split {p q r : ℝ} (hp : 0 < p) (hq : 0 < q) (hr : 0 < r) :
    Real.log (p / q) + Real.log (q / r) = Real.log (p / r) := by
  rw [Real.log_div hp.ne' hq.ne', Real.log_div hq.ne' hr.ne',
    Real.log_div hp.ne' hr.ne']
  ring

/- The optional proposals use normalized x = Z / U and fractions a = λU.
All bounds below hold for every observed value x ≤ 1, with no lower bound. -/
def project (c y : ℝ) := min c (max 0 y)

theorem project_legal {c : ℝ} (hc : 0 ≤ c) (y : ℝ) :
    project c y ∈ Icc 0 c :=
  ⟨le_min hc (le_max_left _ _), min_le_left _ _⟩

theorem ons_denominator {a c x : ℝ} (ha : a ∈ Icc 0 c) (hc : c < 1) (hx : x ≤ 1) :
    0 < 1 - a*x := by
  have h := mul_le_of_le_one_right ha.1 hx
  linarith [ha.2]

def gradient (clip : Bool) (a x : ℝ) : ℝ :=
  if clip then (if a*x < -1 then 0 else -x/(1-a*x)) else -x/(1-a*x)

def ons (clip : Bool) (c η : ℝ) (up down : ℝ → ℝ) (s : ℝ × ℝ) (x : ℝ) : ℝ × ℝ :=
  let g := gradient clip s.1 x
  let A := up (s.2 + g^2)
  (down (project c (s.1 + η*g/A)), A)

theorem ons_update {s : ℝ × ℝ} {c : ℝ} (hc : 0 ≤ c) (hs : 0 < s.2)
    {up down : ℝ → ℝ} (hu : ∀ v > 0, v ≤ up v)
    (hd : ∀ v ∈ Icc 0 c, down v ∈ Icc 0 v) (clip : Bool) (η x : ℝ) :
    (ons clip c η up down s x).1 ∈ Icc 0 c ∧ 0 < (ons clip c η up down s x).2 := by
  have h (y) : down (project c y) ∈ Icc 0 c := by
    have hy := project_legal hc y
    exact ⟨(hd _ hy).1, (hd _ hy).2.trans hy.2⟩
  refine ⟨h _, ?_⟩
  have hp : 0 < s.2 + (gradient clip s.1 x)^2 :=
    add_pos_of_pos_of_nonneg hs (sq_nonneg _)
  exact hp.trans_le (hu _ hp)

theorem ons_measurable (clip : Bool) (c η : ℝ) {up down : ℝ → ℝ}
    (hu : Measurable up) (hd : Measurable down) :
    Measurable (fun z : (ℝ × ℝ) × ℝ => ons clip c η up down z.1 z.2) := by
  have hg : Measurable (fun z : (ℝ × ℝ) × ℝ => gradient clip z.1.1 z.2) := by
    cases clip
    · simp only [gradient, Bool.false_eq_true, if_false]
      fun_prop
    · simp only [gradient, if_true]
      exact Measurable.ite (measurableSet_lt
        ((measurable_fst.fst).mul measurable_snd) measurable_const) measurable_const
        (measurable_snd.neg.div (measurable_const.sub
          (measurable_fst.fst.mul measurable_snd)))
  have hA := hu.comp (measurable_fst.snd.add (hg.pow_const (2:ℕ)))
  exact (hd.comp (measurable_const.min (measurable_const.max
    (measurable_fst.fst.add ((measurable_const.mul hg).div hA))))).prodMk hA

/-- The rounded root can be an arbitrary nonnegative lower approximation.
The update uses the same closed cap as the historical account. -/
theorem rounded_eb {D k V q c : ℝ} (hc : 0 ≤ c) (hq : 0 ≤ q)
    (h : q^2 ≤ 2*D/(k*V)) :
    project c q ∈ Icc 0 c ∧ project c q ≤ project c (Real.sqrt (2*D/(k*V))) := by
  have h1 := Real.sqrt_le_sqrt h
  rw [Real.sqrt_sq hq] at h1
  exact ⟨project_legal hc _, min_le_min le_rfl (max_le_max le_rfl h1)⟩

/-- The denominator is positive even when all past residuals vanish. -/
theorem eb_variance_positive {ι : Type*} (s : Finset ι) (res : ι → ℝ)
    {A₀ : ℝ} (hA : 0 < A₀) :
    0 < (A₀ + ∑ i ∈ s, (res i)^2) / ((s.card:ℝ)+1) := by
  have h : 0 ≤ ∑ i ∈ s, (res i)^2 := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  positivity

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {F : Filtration ℕ mΩ} {Z : ℕ → Ω → ℝ} {α U c : ℝ}

/-- Any implementation using a measurable state update can make its next
decision from this state. The pair at that next time is still unseen. -/
def state {S : Type*} (init : S) (step : ℕ → S × ℝ → S) (X : ℕ → Ω → ℝ) :
    ℕ → Ω → S
  | 0 => fun _ => init
  | i+1 => fun w => step i (state init step X i w, X i w)

theorem state_past {S : Type*} [MeasurableSpace S] (init : S) (step : ℕ → S × ℝ → S)
    (hs : ∀ i, Measurable (step i)) (hm : ∀ i, Measurable[F (i+1)] (Z i)) :
    ∀ i, Measurable[F i] (state init step Z i) := by
  intro i
  induction i with
  | zero => exact measurable_const
  | succ i ih =>
    exact (hs i).comp (((ih.mono (F.mono (Nat.le_succ i)) le_rfl)).prodMk (hm i))

def wager (a : ℕ → Ω → ℝ) (m : ℕ) (c U : ℝ) (i : ℕ) (w : Ω) :=
  if i < m then (0:ℝ) else project c (a i w) / U

/-- Pilot observations may update the state, but the pilot costs no capital. -/
theorem normalized_safe (clip : Bool) (m : ℕ) (a : ℕ → Ω → ℝ)
    (ha : 0 < α) (hU : 0 < U) (hc : c ∈ Ico (0:ℝ) 1)
    (hz : ∀ i, Integrable (Z i) μ) (hm : ∀ i, Measurable[F (i+1)] (Z i))
    (hnull : ∀ i, ∀ᵐ w ∂μ, 0 ≤ (μ[Z i|F i]) w)
    (hu : ∀ i, ∀ᵐ w ∂μ, Z i w ≤ U)
    (hp : ∀ i, Measurable[F i] (a i)) (E : Set Ω)
    (pass : E ⊆ {w | ∃ i, 1 ≤ α * book clip Z (wager a m c U) i w}) :
    μ.real E ≤ α := by
  have hw (i) : Measurable[F i] (wager a m c U i) := by
    change Measurable[F i] (fun w => if i < m then (0:ℝ) else project c (a i w)/U)
    by_cases hi : i < m
    · simp only [if_pos hi]
      exact measurable_const
    · simp only [if_neg hi, project]
      exact (measurable_const.min (measurable_const.max (hp i))).div measurable_const
  have he : limitStake (wager a m c U) c U = wager a m c U := by
    funext i w
    have hl : wager a m c U i w ∈ Icc 0 (c/U) := by
      unfold wager
      split
      · exact ⟨le_rfl, div_nonneg hc.1 hU.le⟩
      · exact ⟨div_nonneg (project_legal hc.1 _).1 hU.le,
          div_le_div_of_nonneg_right (project_legal hc.1 _).2 hU.le⟩
    unfold limitStake
    rw [max_eq_right hl.1, min_eq_right hl.2]
  apply feedback_safe clip ha hU hc hz hm hnull hu hw E
  rw [he]
  exact pass

/- The learner may use the clipped gradient on a raw path. The settlement
choice and gradient choice are therefore two different parameters. -/
def onsFraction (learn : Bool) (c η U a₀ A₀ : ℝ) (up down : ℝ → ℝ)
    (Z : ℕ → Ω → ℝ) (i : ℕ) (w : Ω) :=
  (state (a₀, A₀)
    (fun _ z => ons learn c η up down z.1 z.2)
    (fun j v => Z j v / U) i w).1

theorem ons_safe (clip learn : Bool) (m : ℕ) (η : ℝ) {up down : ℝ → ℝ}
    (a₀ : Icc (0:ℝ) c) (A₀ : Ioi (0:ℝ))
    (hup : Measurable up) (hd : Measurable down)
    (ha : 0 < α) (hU : 0 < U) (hc : c ∈ Ico (0:ℝ) 1)
    (hz : ∀ i, Integrable (Z i) μ) (hm : ∀ i, Measurable[F (i+1)] (Z i))
    (hnull : ∀ i, ∀ᵐ w ∂μ, 0 ≤ (μ[Z i|F i]) w)
    (hu : ∀ i, ∀ᵐ w ∂μ, Z i w ≤ U) (E : Set Ω)
    (pass : E ⊆ {w | ∃ i, 1 ≤ α * book clip Z
      (wager (onsFraction learn c η U a₀.val A₀.val up down Z) m c U) i w}) :
    μ.real E ≤ α := by
  apply normalized_safe clip m _ ha hU hc hz hm hnull hu _ E pass
  intro i
  have hx (j) : Measurable[F (j+1)] (fun v => Z j v / U) :=
    (hm j).div measurable_const
  exact (state_past (a₀.val, A₀.val)
    (fun _ z => ons learn c η up down z.1 z.2)
    (fun _ => ons_measurable learn c η hup hd) hx i).fst

/- Division by zero is zero in ℝ in Lean. This gives the initial
prediction zero when i = 0, matching the explicit initial branch. -/
def ebStep (i : ℕ) (z : (ℝ × ℝ) × ℝ) : ℝ × ℝ :=
  (z.1.1 + z.2, z.1.2 + (z.2 - z.1.1 / (i:ℝ))^2)

theorem eb_residuals (i : ℕ) (z : (ℝ × ℝ) × ℝ) {A₀ : ℝ} (hz : A₀ ≤ z.1.2) :
    A₀ ≤ (ebStep i z).2 :=
  hz.trans (le_add_of_nonneg_right (sq_nonneg _))

/-- A locked first action allows the same rounded starting stake as ONS. -/
def ebFraction (D k U a₀ A₀ : ℝ) (root : ℝ → ℝ)
    (Z : ℕ → Ω → ℝ) (i : ℕ) (w : Ω) :=
  let s := state ((0:ℝ), A₀) ebStep (fun j v => Z j v / U) i w
  if i = 0 then a₀ else root (2*D/(k*(s.2/(1+(i:ℝ)))))

theorem eb_safe (clip : Bool) (m : ℕ) (D k : ℝ) {root : ℝ → ℝ}
    (a₀ : Icc (0:ℝ) c) (A₀ : Ioi (0:ℝ))
    (hr : Measurable root) (ha : 0 < α) (hU : 0 < U) (hc : c ∈ Ico (0:ℝ) 1)
    (hz : ∀ i, Integrable (Z i) μ) (hm : ∀ i, Measurable[F (i+1)] (Z i))
    (hnull : ∀ i, ∀ᵐ w ∂μ, 0 ≤ (μ[Z i|F i]) w)
    (hu : ∀ i, ∀ᵐ w ∂μ, Z i w ≤ U) (E : Set Ω)
    (pass : E ⊆ {w | ∃ i, 1 ≤ α * book clip Z
      (wager (ebFraction D k U a₀.val A₀.val root Z) m c U) i w}) :
    μ.real E ≤ α := by
  apply normalized_safe clip m _ ha hU hc hz hm hnull hu _ E pass
  intro i
  have hx (j) : Measurable[F (j+1)] (fun v => Z j v / U) :=
    (hm j).div measurable_const
  have he (j) : Measurable (ebStep j) := by
    unfold ebStep
    fun_prop
  have hs := (state_past ((0:ℝ),A₀.val) ebStep he hx i).snd
  change Measurable[F i] (fun w => ebFraction D k U a₀.val A₀.val root Z i w)
  by_cases hi : i = 0
  · simp only [ebFraction, if_pos hi]
    exact measurable_const
  · simp only [ebFraction, if_neg hi]
    exact hr.comp (measurable_const.div (measurable_const.mul (hs.div measurable_const)))

/- Each look may use its own order. A true null can pass in a step-down
procedure only after every threshold test before it has passed. -/
variable {J : Type*} [DecidableEq J]

def holmError (T : Finset J) (p : J → ℝ) (a : ℝ) : List J → Prop
  | [] => False
  | j::r => p j ≤ a / ((j::r).length:ℝ) ∧ (j ∈ T ∨ holmError T p a r)

theorem holm_witness (T : Finset J) (p : J → ℝ) (ha : 0 ≤ α)
    (r : List J) (hc : ∀ i ∈ T, i ∈ r) (h : holmError T p α r) :
    ∃ i ∈ T, p i ≤ α / (T.card:ℝ) := by
  induction r with
  | nil => exact False.elim h
  | cons j r ih =>
    by_cases hj : j ∈ T
    · have hs : T ⊆ (j::r).toFinset := by
        intro i hi
        exact List.mem_toFinset.mpr (hc i hi)
      have hl := (Finset.card_le_card hs).trans (List.toFinset_card_le _)
      have hp : 0 < T.card := Finset.card_pos.mpr ⟨j,hj⟩
      exact ⟨j, hj, h.1.trans
        (div_le_div_of_nonneg_left ha (by exact_mod_cast hp) (by exact_mod_cast hl))⟩
    · refine ih ?_ (h.2.resolve_left hj)
      intro i hi
      exact (List.mem_cons.mp (hc i hi)).resolve_left (fun hij => hj (hij ▸ hi))

theorem holm_anytime (T : Finset J) (p : ℕ → Ω → J → ℝ)
    (order : ℕ → Ω → List J) (ha : 0 ≤ α)
    (hc : ∀ t w i, i ∈ T → i ∈ order t w)
    (hp : ∀ i ∈ T, μ.real {w | ∃ t, p t w i ≤ α / (T.card:ℝ)} ≤ α / (T.card:ℝ)) :
    μ.real {w | ∃ t, holmError T (p t w) α (order t w)} ≤ α := by
  let A := fun i : ↥T => {w | ∃ t, p t w i ≤ α / (T.card:ℝ)}
  refine StrategicRisk.family_control (A:=A) ?_ ?_ ha
  · rintro w ⟨t,ht⟩
    obtain ⟨i,hi,hw⟩ := holm_witness T (p t w) ha (order t w) (hc t w) ht
    exact mem_iUnion.mpr ⟨⟨i,hi⟩,t,hw⟩
  · intro i
    rw [Fintype.card_coe]
    exact hp i i.property

/- A shared-cost image need only be a nonempty subset of the outer
rectangle. The initial wealth is included in every peak. -/
theorem outer_lower {G C : Type*} {K : Set G} (hne : K.Nonempty)
    (peak : G → ℝ) (ceiling : C → ℝ) (cells : Finset C) (hc : cells.Nonempty)
    (init : ∀ g ∈ K, 1 ≤ peak g)
    (cover : ∀ g ∈ K, ∃ j ∈ cells, peak g ≤ ceiling j) :
    1 / cells.sup' hc ceiling ≤ sSup ((fun g => 1 / peak g) '' K) := by
  obtain ⟨g,hg⟩ := hne
  obtain ⟨j,hj,hb⟩ := cover g hg
  refine feasible_lower (p := fun x => 1 / peak x) hg ?_ ?_
  · intro x hx
    simpa using div_le_div_of_nonneg_left (show (0:ℝ) ≤ 1 from zero_le_one)
      zero_lt_one (init x hx)
  · exact div_le_div_of_nonneg_left zero_le_one
      (zero_lt_one.trans_le (init g hg)) (hb.trans (Finset.le_sup' ceiling hj))

/- At a common look, e-Holm tests each intersection by its arithmetic mean.
The maximizing set of deficits consists of the target and all entries
strictly below the cutoff. These statements do not use running maxima. -/
omit [DecidableEq J] in
theorem mean_deficit (T : Finset J) (e : J → ℝ) (u : ℝ) :
    (T.card:ℝ)*u ≤ ∑ j ∈ T, e j ↔ (∑ j ∈ T, (u - e j)) ≤ 0 := by
  rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul, sub_nonpos]

theorem eholm_closure (s : Finset J) {i : J} (hi : i ∈ s) (e : J → ℝ) (u : ℝ) :
    u + (∑ j ∈ s, max 0 (u - e j)) ≤ e i ↔
    ∀ T ⊆ s, i ∈ T → (T.card:ℝ)*u ≤ ∑ j ∈ T, e j := by
  constructor
  · intro h T ht hit
    rw [mean_deficit, ← Finset.add_sum_erase T _ hit]
    have h₁ : (∑ j ∈ T.erase i, (u - e j)) ≤ ∑ j ∈ T.erase i, max 0 (u - e j) :=
      Finset.sum_le_sum (fun j _ => le_max_right _ _)
    have h₂ : (∑ j ∈ T.erase i, max 0 (u - e j)) ≤ ∑ j ∈ s, max 0 (u - e j) :=
      Finset.sum_le_sum_of_subset_of_nonneg ((Finset.erase_subset i T).trans ht)
        (fun _ _ _ => le_max_left _ _)
    linarith
  · intro h
    have hsingle : u ≤ e i := by
      simpa using h {i} (Finset.singleton_subset_iff.mpr hi) (Finset.mem_singleton_self i)
    let L := s.filter (fun j => e j < u)
    have hL : L ⊆ s := Finset.filter_subset _ _
    have hni : i ∉ L := fun h' => (not_lt.mpr hsingle) (Finset.mem_filter.mp h').2
    have hd : (∑ j ∈ s, max 0 (u - e j)) = ∑ j ∈ L, (u - e j) := by
      unfold L
      rw [Finset.sum_filter]
      apply Finset.sum_congr rfl
      intro j _
      by_cases hj : e j < u
      · rw [if_pos hj, max_eq_right (sub_nonneg.mpr hj.le)]
      · rw [if_neg hj, max_eq_left (sub_nonpos.mpr (le_of_not_gt hj))]
    have hp := (mean_deficit _ _ _).mp
      (h (insert i L) (Finset.insert_subset hi hL) (Finset.mem_insert_self _ _))
    rw [Finset.sum_insert hni] at hp
    rw [hd]
    linarith

/-- Conditional on the local anytime bound for the true intersection,
the shortcut controls false approvals across all looks. -/
theorem eholm_anytime {s T : Finset J} (hT : T ⊆ s)
    (e : ℕ → Ω → J → ℝ) (u : ℝ)
    (bound : μ.real {w | ∃ t, u ≤ (∑ j ∈ T, e t w j) / (T.card:ℝ)} ≤ α) :
    μ.real {w | ∃ t, ∃ i ∈ T,
      u + (∑ j ∈ s, max 0 (u - e t w j)) ≤ e t w i} ≤ α := by
  refine (measureReal_mono ?_).trans bound
  rintro w ⟨t,i,hit,h⟩
  have hp : 0 < T.card := Finset.card_pos.mpr ⟨i,hit⟩
  have hr : (0:ℝ) < T.card := by exact_mod_cast hp
  refine ⟨t, (le_div_iff₀ hr).mpr ?_⟩
  rw [mul_comm]
  exact (eholm_closure s (hT hit) (e t w) u).mp h T hT hit

end Certification.Revision
