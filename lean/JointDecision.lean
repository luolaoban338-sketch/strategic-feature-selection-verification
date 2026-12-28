import Revision

/- Set-valued decision rules for a common observation time.
   The upper pass is used for screening only. -/
noncomputable section
open scoped Classical
namespace Certification.JointDecision

variable {J : Type*}

/-- Decision on the complete vector. The computational shortcut tests equality
of sets, including secondary discoveries at the first nonempty look. -/
def screened (D : (J → ℝ) → Set J) (lo hi extra : J → ℝ) : Set J :=
  if D lo = D hi then D lo else D (fun i => max (lo i) (extra i))

theorem screened_eq (D : (J → ℝ) → Set J) {lo hi extra : J → ℝ}
    (middle : D lo ⊆ D (fun i => max (lo i) (extra i)))
    (upper : D (fun i => max (lo i) (extra i)) ⊆ D hi) :
    screened D lo hi extra = D (fun i => max (lo i) (extra i)) := by
  unfold screened
  split
  · next h => exact Set.Subset.antisymm middle (upper.trans h.ge)
  · rfl

theorem screened_mono {D : (J → ℝ) → Set J} (hD : Monotone D)
    {lo hi extra exactValue : J → ℝ} (hl : lo ≤ exactValue)
    (he : extra ≤ exactValue) (hu : exactValue ≤ hi) :
    screened D lo hi extra = D (fun i => max (lo i) (extra i)) ∧
    screened D lo hi extra ⊆ D exactValue := by
  have hb : (fun i => max (lo i) (extra i)) ≤ exactValue :=
    fun i => max_le (hl i) (he i)
  have h := screened_eq D (lo := lo) (hi := hi) (extra := extra)
    (hD (fun i => le_max_left _ _)) (hD (hb.trans hu))
  exact ⟨h, h ▸ hD hb⟩

/-- A correction that is a lower bound need not find every possible crossing.
Exact re-evaluation on disputed looks is sufficient for equality. -/
theorem screened_exact {D : (J → ℝ) → Set J} (hD : Monotone D)
    {lo hi x : J → ℝ} (hl : lo ≤ x) (hu : x ≤ hi) :
    screened D lo hi x = D x := by
  rw [(screened_mono hD hl le_rfl hu).1]
  have e : (fun i => max (lo i) (x i)) = x := funext fun i => max_eq_right (hl i)
  rw [e]

/-- Each decision uses a single vector, with one coordinate per candidate. -/
def rejects (s : Finset J) (u : ℝ) (e : J → ℝ) : Set J :=
  {i | i ∈ s ∧ u + (∑ j ∈ s, max 0 (u - e j)) ≤ e i}

theorem rejects_mono (s : Finset J) (u : ℝ) : Monotone (rejects s u) := by
  intro x y h i hi
  exact ⟨hi.1, le_trans (add_le_add_left
    (Finset.sum_le_sum (s := s) (fun j _ =>
      max_le_max le_rfl (sub_le_sub_left (h j) u))) u) (hi.2.trans (h i))⟩

theorem screen_no_skip {s : Finset J} {u : ℝ} {e hi : J → ℝ}
    (hu : e ≤ hi) (pass : (rejects s u e).Nonempty) : ∃ i ∈ s, u ≤ hi i := by
  obtain ⟨i,hs,h⟩ := pass
  exact ⟨i,hs,le_trans (le_add_of_nonneg_right
    (Finset.sum_nonneg fun _ _ => le_max_left _ _)) (h.trans (hu i))⟩

/-- Clipping an upper screen at a sufficiently large finite value preserves
every closed-mean comparison, including an equality. -/
theorem cap_rejects (s : Finset J) {u cap : ℝ} (hu : 0 ≤ u)
    (hc : (s.card:ℝ)*u ≤ cap) (e : J → ℝ) (he : ∀ j ∈ s, 0 ≤ e j) :
    rejects s u (fun j => min cap (e j)) = rejects s u e := by
  apply Set.Subset.antisymm (rejects_mono s u (fun j => min_le_right cap (e j)))
  rintro i ⟨his,hit⟩
  refine ⟨his, (Certification.Revision.eholm_closure s his _ u).mpr ?_⟩
  intro T hT hi
  by_cases h : ∀ j ∈ T, e j ≤ cap
  · rw [Finset.sum_congr (rfl : T = T) (fun j hj => min_eq_right (h j hj))]
    exact (Certification.Revision.eholm_closure s his e u).mp hit T hT hi
  push_neg at h
  obtain ⟨j,hj,hj'⟩ := h
  have ht : (T.card:ℝ) ≤ s.card := by exact_mod_cast Finset.card_le_card hT
  have hcap : 0 ≤ cap := (mul_nonneg (Nat.cast_nonneg _) hu).trans hc
  refine (mul_le_mul_of_nonneg_right ht hu).trans (hc.trans ?_)
  conv_lhs => rw [← min_eq_left hj'.le]
  exact Finset.single_le_sum (f := fun k => min cap (e k))
    (fun k hk => le_min hcap (he k (hT hk))) hj

/-- With conservative simultaneous cell minima, a rejected index passes
every containing intersection of actual witness processes at that time. -/
theorem common_look {s : Finset J} {u : ℝ} {i : J} {lo hi extra e : J → ℝ}
    (hl : lo ≤ e) (he : extra ≤ e)
    (h : i ∈ screened (rejects s u) lo hi extra) :
    ∀ T ⊆ s, i ∈ T → (T.card:ℝ)*u ≤ ∑ j ∈ T, e j := by
  have hh : i ∈ rejects s u e := by
    unfold screened at h
    split at h
    · exact rejects_mono s u hl h
    · exact rejects_mono s u (fun j => max_le (hl j) (he j)) h
  exact (Certification.Revision.eholm_closure s hh.1 e u).mp hh.2

/-- Empty means no decision by the deadline, with the full deadline charged. -/
def first (D : ℕ → Set J) : ℕ → ℕ × Set J
  | 0 => (0, ∅)
  | n+1 => if (first D n).2 = ∅ then (n+1, D n) else first D n

theorem no_pass (D : ℕ → Set J) (n : ℕ) :
    (first D n).2 = ∅ ↔ ∀ t < n, D t = ∅ := by
  induction n with
  | zero => simp [first]
  | succ n ih =>
    rw [first, Nat.forall_lt_succ_right, ← ih]
    split <;> simp_all

theorem deadline_charge (D : ℕ → Set J) {n : ℕ} (none : ∀ t < n, D t = ∅) :
    first D n = (n,∅) := by
  cases n with
  | zero => rfl
  | succ n =>
    have hn := (no_pass D n).mpr (fun i hi => none i (Nat.lt_succ_of_lt hi))
    rw [first, if_pos hn, none n (Nat.lt_succ_self n)]

theorem first_set (D : ℕ → Set J) {n t : ℕ} (before : ∀ i < t, D i = ∅)
    (pass : D t ≠ ∅) (within : t < n) :
    first D n = (t+1,D t) := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [first]
    rcases Nat.eq_or_lt_of_le (Nat.le_of_lt_succ within) with h|h
    · subst n
      rw [if_pos ((no_pass D t).mpr before)]
    · rw [if_neg (by rw [ih h]; exact pass), ih h]

/-- The full first-passage pair is unchanged if every look is bracketed
and disputed looks are resolved exactly. No monotonicity in time is needed. -/
theorem same_first {D : (J → ℝ) → Set J} (hD : Monotone D)
    {lo hi x : ℕ → J → ℝ} (hl : ∀ t, lo t ≤ x t) (hu : ∀ t, x t ≤ hi t)
    (n : ℕ) :
    first (fun t => screened D (lo t) (hi t) (x t)) n = first (fun t => D (x t)) n := by
  exact congrArg (fun d => first d n) (funext fun t => screened_exact hD (hl t) (hu t))

open MeasureTheory Filter Set StrategicRisk

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
variable {F : Filtration ℕ mΩ}

/-- Ville's bound for an arbitrary nonnegative process satisfying the
integrated supermartingale inequality on every past event. -/
theorem cumulative {M : ℕ → Ω → ℝ} {a b : ℝ}
    (ha : 0 < a) (h0 : ∀ w, M 0 w ≤ b)
    (nn : ∀ i w, 0 ≤ M i w) (ad : ∀ i, Measurable[F i] (M i))
    (int : ∀ i, Integrable (M i) μ)
    (drift : ∀ i A, MeasurableSet[F i] A → (∫ w in A, M (i+1) w ∂μ) ≤ ∫ w in A, M i w ∂μ) :
    μ.real {w | ∃ t, 1 ≤ a * M t w} ≤ a*b := by
  let X := fun i => (hit M a i)ᶜ.indicator (fun w => a * (M (i+1) w - M i w))
  have hx (i) : Integrable (X i) μ :=
    (((int (i+1)).sub' (int i)).const_mul a).indicator (F.le i _ (hit_adapted ad a i).compl)
  have hd (i) : (∫ w, X i w ∂μ) ≤ 0 := by
    unfold X
    rw [integral_indicator (F.le i _ (hit_adapted ad a i).compl), integral_const_mul,
      integral_sub (int (i+1)).integrableOn (int i).integrableOn]
    exact mul_nonpos_of_nonneg_of_nonpos ha.le
      (sub_nonpos.mpr (drift i _ (hit_adapted ad a i).compl))
  have path (n : ℕ) (w : Ω) :
      (hit M a n).indicator (1 : Ω → ℝ) w ≤ a*b + ∑ i ∈ Finset.range n, X i w := by
    let R := fun j => a*b + ∑ i ∈ Finset.range j, X i w
    have inv (j : ℕ) : (w ∈ hit M a j → 1 ≤ R j) ∧
        (w ∉ hit M a j → a*M j w ≤ R j) := by
      induction j with
      | zero =>
        have h : a*M 0 w ≤ R 0 := by simpa [R] using mul_le_mul_of_nonneg_left (h0 w) ha.le
        refine ⟨?_,fun _ => h⟩
        rintro ⟨t,ht,hw⟩
        obtain rfl := Nat.eq_zero_of_le_zero ht
        exact hw.trans h
      | succ j ih =>
        have hr : R (j+1) = R j + X j w := by simp only [R,Finset.sum_range_succ,add_assoc]
        by_cases h : w ∈ hit M a j
        · rw [hr,show X j w = 0 from indicator_of_notMem (notMem_compl_iff.mpr h) _, add_zero]
          exact ⟨fun _ => ih.1 h,fun q => (q (hit_mono M a (Nat.le_succ j) h)).elim⟩
        have hxw : X j w = a * (M (j+1) w - M j w) := indicator_of_mem h _
        have next : a*M (j+1) w ≤ R (j+1) := by
          rw [hr, hxw]
          linarith [ih.2 h]
        refine ⟨?_,fun _ => next⟩
        rintro ⟨t,ht,hw⟩
        rcases eq_or_lt_of_le ht with rfl | hlt
        · exact hw.trans next
        · exact (h ⟨t,Nat.le_of_lt_succ hlt,hw⟩).elim
    by_cases h : w ∈ hit M a n
    · rw [indicator_of_mem h]
      exact (inv n).1 h
    rw [indicator_of_notMem h]
    exact (mul_nonneg ha.le (nn n w)).trans ((inv n).2 h)
  have hn (n : ℕ) : μ.real (hit M a n) ≤ a*b := by
    have hm := F.le n _ (hit_adapted ad a n)
    have hs := integrable_finset_sum (μ:=μ) (f:=X) (Finset.range n) (fun i _ => hx i)
    rw [← integral_indicator_one hm]
    refine (integral_mono ((integrable_const (1:ℝ)).indicator hm)
      ((integrable_const (a*b)).add hs) (path n)).trans ?_
    simp only [Pi.add_apply]
    rw [integral_add (integrable_const (a*b)) hs,integral_finset_sum _ (fun i _ => hx i)]
    simpa using add_le_of_nonpos_right (a:=a*b) (Finset.sum_nonpos
      (s:=Finset.range n) (f:=fun i => ∫ w, X i w ∂μ) (fun i _ => hd i))
  have eq : {w | ∃ t, 1 ≤ a * M t w} = ⋃ n, hit M a n := by
    ext w
    simp only [mem_setOf_eq,mem_iUnion]
    exact ⟨fun ⟨i,h⟩ => ⟨i,i,le_rfl,h⟩, fun ⟨_,i,_,h⟩ => ⟨i,h⟩⟩
  rw [eq]
  exact le_of_tendsto ((ENNReal.tendsto_toReal (measure_ne_top μ _)).comp
    (tendsto_measure_iUnion_atTop (μ:=μ) (hit_mono M a))) (Eventually.of_forall hn)

/-- A common filtration allows arbitrary dependence among candidates. -/
theorem eholm_fwer {s T : Finset J} (hT : T ⊆ s)
    {a : ℝ} (ha : 0 < a)
    (lo hi extra : ℕ → Ω → J → ℝ) (M : J → ℕ → Ω → ℝ)
    (initial : ∀ j ∈ T, ∀ w, M j 0 w ≤ 1)
    (nn : ∀ j ∈ T, ∀ i w, 0 ≤ M j i w)
    (ad : ∀ j ∈ T, ∀ i, Measurable[F i] (M j i))
    (int : ∀ j ∈ T, ∀ i, Integrable (M j i) μ)
    (drift : ∀ j ∈ T, ∀ i A, MeasurableSet[F i] A →
      (∫ w in A, M j (i+1) w ∂μ) ≤ ∫ w in A, M j i w ∂μ)
    (bounds : ∀ j ∈ T, ∀ i w, max (lo i w j) (extra i w j) ≤ M j i w) :
    μ.real {w | ∃ i, ∃ j ∈ T,
        j ∈ screened (rejects s (1/a)) (lo i w) (hi i w) (extra i w)} ≤ a := by
  by_cases h : T.Nonempty
  case neg =>
    rw [Finset.not_nonempty_iff_eq_empty.mp h]
    simpa using ha.le
  have ht : 0 < (T.card:ℝ) := by exact_mod_cast Finset.card_pos.mpr h
  let V := fun i w => ∑ j ∈ T, M j i w
  have h0 (w) : V 0 w ≤ T.card := by
    simpa using Finset.sum_le_sum (s:=T) (fun j hj => initial j hj w)
  have hp (i w) : 0 ≤ V i w := Finset.sum_nonneg fun j hj => nn j hj i w
  have hm (i) : Measurable[F i] (V i) :=
    Finset.measurable_sum T (fun j hj => ad j hj i)
  have hv (i) : Integrable (V i) μ :=
    integrable_finset_sum (f:=fun j => M j i) T (fun j hj => int j hj i)
  have hd (i) (A : Set Ω) (hA : MeasurableSet[F i] A) :
      (∫ w in A, V (i+1) w ∂μ) ≤ ∫ w in A, V i w ∂μ := by
    unfold V
    rw [integral_finset_sum T (f:=fun j => M j (i+1))
         (fun j hj => (int j hj (i+1)).integrableOn),
        integral_finset_sum T (f:=fun j => M j i) (fun j hj => (int j hj i).integrableOn)]
    exact Finset.sum_le_sum fun j hj => drift j hj i A hA
  have ville := cumulative (div_pos ha ht) h0 hp hm hv hd
  rw [div_mul_cancel₀ _ ht.ne'] at ville
  refine (measureReal_mono ?_).trans ville
  rintro w ⟨i,j,hj,pass⟩
  have test : (T.card:ℝ)*(1/a) ≤ ∑ k ∈ T, max (lo i w k) (extra i w k) :=
    common_look (e:=fun k => max (lo i w k) (extra i w k))
      (fun _ => le_max_left _ _) (fun _ => le_max_right _ _) pass T hT hj
  have hv' : (T.card:ℝ)*(1/a) ≤ V i w :=
    test.trans (Finset.sum_le_sum fun k hk => bounds k hk i w)
  refine ⟨i, ?_⟩
  calc
    1 = a / T.card * ((T.card:ℝ)*(1/a)) := by field_simp
    _ ≤ _ := mul_le_mul_of_nonneg_left hv' (div_pos ha ht).le

end Certification.JointDecision
