import Risk

/- Forward Fallback. The list is in locked processing order. Only budgets of
   remaining nodes are read, so a transfer is used only on forward edges. -/
noncomputable section
open MeasureTheory Set
namespace Certification.Fallback

abbrev Vector := ℕ → ℝ
abbrev Graph := ℕ → ℕ → ℝ

def send (g : Graph) (i : ℕ) (b : Vector) : Vector :=
  fun j => b j + b i * g i j

def decisions (g : Graph) (p b : Vector) : List ℕ → List ℕ
  | [] => []
  | i :: tail =>
      if 0 < b i ∧ p i ≤ b i then i :: decisions g p (send g i b) tail
      else decisions g p b tail

variable {g : Graph} {b B p q x y : Vector} {i : ℕ} {r : List ℕ}

theorem zero_skipped (h : b i = 0) :
    decisions g p b (i :: r) = decisions g p b r := by
  simp [decisions, h]

theorem tie_rejected (hb : 0 < b i) (he : p i = b i) :
    decisions g p b (i :: r) = i :: decisions g p (send g i b) r := by
  simp [decisions, hb, he]

theorem send_ge (hg : ∀ i j, 0 ≤ g i j) (hi : 0 ≤ b i) :
    b ≤ send g i b := fun j => le_add_of_nonneg_right (mul_nonneg hi (hg i j))

theorem send_mono (hg : ∀ i j, 0 ≤ g i j) (hb : b ≤ B) :
    send g i b ≤ send g i B :=
  fun j => add_le_add (hb j) (mul_le_mul_of_nonneg_right (hb i) (hg i j))

/-- This compares the entire rejection list by inclusion at one common look. -/
theorem decisions_mono (hg : ∀ i j, 0 ≤ g i j) (hp : q ≤ p) (hb : b ≤ B) :
    decisions g p b r ⊆ decisions g q B r := by
  induction r generalizing b B with
  | nil => exact List.Subset.refl _
  | cons i r ih =>
    rw [decisions, decisions]
    by_cases h : 0 < b i ∧ p i ≤ b i
    · have h' : 0 < B i ∧ q i ≤ B i :=
        ⟨h.1.trans_le (hb i), (hp i).trans (h.2.trans (hb i))⟩
      rw [if_pos h, if_pos h']
      exact List.cons_subset_cons i (ih (send_mono hg hb))
    · rw [if_neg h]
      split
      next h' =>
        intro j hj
        exact List.mem_cons_of_mem _ (ih (hb.trans (send_ge hg h'.1.le)) hj)
      next => exact ih hb

def reciprocal (x : Vector) : Vector := fun i => 1 / x i

theorem peaks_mono (hg : ∀ i j, 0 ≤ g i j) (hx : ∀ i, 0 < x i) (hxy : x ≤ y) :
    decisions g (reciprocal x) b r ⊆ decisions g (reciprocal y) b r :=
  decisions_mono hg (fun j => div_le_div_of_nonneg_left zero_le_one (hx j) (hxy j)) le_rfl

/-- The first rejection has received no transfers. This screening test is exact. -/
theorem first_screen :
    decisions g p b r ≠ [] ↔ ∃ i ∈ r, 0 < b i ∧ p i ≤ b i := by
  induction r with
  | nil => simp [decisions]
  | cons i r ih =>
    rw [decisions]
    by_cases h : 0 < b i ∧ p i ≤ b i
    · rw [if_pos h]
      exact ⟨fun _ => ⟨i,List.mem_cons_self,h⟩, fun _ => List.cons_ne_nil _ _⟩
    · rw [if_neg h, ih]
      constructor
      · rintro ⟨j,hj,ha⟩
        exact ⟨j,List.mem_cons_of_mem _ hj,ha⟩
      · rintro ⟨j,hj,ha⟩
        rcases List.mem_cons.mp hj with rfl | ht
        · exact (h ha).elim
        · exact ⟨j,ht,ha⟩

theorem peak_screen (hx : ∀ i ∈ r, 0 < x i) (hb : ∀ i ∈ r, 0 < b i) :
    decisions g (reciprocal x) b r ≠ [] ↔ ∃ i ∈ r, 1 / b i ≤ x i := by
  rw [first_screen]
  constructor
  · rintro ⟨j,hj,hbj,h⟩
    refine ⟨j,hj,?_⟩
    rw [div_le_iff₀ hbj, mul_comm]
    exact (div_le_iff₀ (hx j hj)).mp h
  · rintro ⟨j,hj,h⟩
    refine ⟨j,hj,hb j hj,(div_le_iff₀ (hx j hj)).mpr ?_⟩
    rw [mul_comm]
    exact (div_le_iff₀ (hb j hj)).mp h

/-- A sufficiently high screen cap leaves every decision unchanged, including
    every downstream transfer after the first rejection. -/
theorem capped_peaks {K : ℝ} (hg : ∀ i j, 0 ≤ g i j) (hK : 0 < K)
    (hb : ∀ i ∈ r, 1/K ≤ b i) :
    decisions g (reciprocal (fun j => min K (x j))) b r =
    decisions g (reciprocal x) b r := by
  induction r generalizing b with
  | nil => rfl
  | cons i r ih =>
    have hbi := hb i List.mem_cons_self
    have hb' : ∀ j ∈ r, 1/K ≤ b j := fun j hj => hb j (List.mem_cons_of_mem _ hj)
    have he : reciprocal (fun j => min K (x j)) i ≤ b i ↔ reciprocal x i ≤ b i := by
      by_cases hl : x i ≤ K
      · simp [reciprocal, min_eq_right hl]
      · have hk := le_of_not_ge hl
        simp only [reciprocal, min_eq_left hk]
        exact iff_of_true hbi ((div_le_div_of_nonneg_left zero_le_one hK hk).trans hbi)
    rw [decisions, decisions]
    simp only [he]
    split
    next h =>
      rw [ih (b := send g i b) (fun j hj => (hb' j hj).trans (send_ge hg h.1.le j))]
    next => exact ih hb'

/-- Route every false-null budget forward and freeze every true-null budget.
    This list depends only on the lock and the truth configuration. -/
def barrier (g : Graph) (T : Finset ℕ) (b : Vector) : List ℕ → List (ℕ × ℝ)
  | [] => []
  | i :: r => if i ∈ T then (i,b i) :: barrier g T b r
              else barrier g T (send g i b) r

def mass : List (ℕ × ℝ) → ℝ
  | [] => 0
  | a :: tail => a.2 + mass tail

variable {T : Finset ℕ}

/-- Induct until the first true-null rejection, so that an earlier true node
    never transfers its level in the actual procedure along this prefix. -/
theorem witness (hg : ∀ i j, 0 ≤ g i j) (hb : b ≤ B) (hn : ∀ j, 0 ≤ B j)
    (he : ∃ j ∈ decisions g p b r, j ∈ T) :
    ∃ a ∈ barrier g T B r, 0 < a.2 ∧ p a.1 ≤ a.2 := by
  induction r generalizing b B with
  | nil => simp [decisions] at he
  | cons i r ih =>
    rw [barrier]
    simp only [decisions] at he
    by_cases ht : i ∈ T
    · rw [if_pos ht]
      by_cases h : 0 < b i ∧ p i ≤ b i
      · exact ⟨(i,B i),List.mem_cons_self,h.1.trans_le (hb i),h.2.trans (hb i)⟩
      · rw [if_neg h] at he
        obtain ⟨a,ha,hw⟩ := ih hb hn he
        exact ⟨a,List.mem_cons_of_mem _ ha,hw⟩
    · rw [if_neg ht]
      have hs := send_ge hg (hn i)
      have hs' : ∀ j, 0 ≤ send g i B j := fun j => (hn j).trans (hs j)
      by_cases h : 0 < b i ∧ p i ≤ b i
      · rw [if_pos h] at he
        obtain ⟨j,hj,hjt⟩ := he
        have hr := (List.mem_cons.mp hj).resolve_left (fun eq => ht (eq ▸ hjt))
        exact ih (send_mono hg hb) hs' ⟨j,hr,hjt⟩
      · rw [if_neg h] at he
        exact ih (hb.trans hs) hs' he

theorem barrier_valid (hg : ∀ i j, 0 ≤ g i j) (hb : ∀ j, 0 ≤ b j) :
    ∀ a ∈ barrier g T b r, a.1 ∈ T ∧ 0 ≤ a.2 := by
  induction r generalizing b with
  | nil => simp [barrier]
  | cons i r ih =>
    rw [barrier]
    split
    next ht =>
      intro a ha
      rcases List.mem_cons.mp ha with rfl | ha
      · exact ⟨ht,hb i⟩
      · exact ih hb a ha
    next => exact ih (b := send g i b) (fun j => (hb j).trans (send_ge hg (hb i) j))

/-- The row sum can be strictly less than one. Untransferred level expires. -/
theorem barrier_mass (hg : ∀ i j, 0 ≤ g i j) (hb : ∀ j, 0 ≤ b j)
    (hr : r.Nodup) (hs : ∀ i ∈ r, ∑ j ∈ r.toFinset, g i j ≤ 1) :
    mass (barrier g T b r) ≤ ∑ j ∈ r.toFinset, b j := by
  induction r generalizing b with
  | nil => simp [barrier, mass]
  | cons i r ih =>
    obtain ⟨hi,hr⟩ := List.nodup_cons.mp hr
    have hi' : i ∉ r.toFinset := by simpa
    have hs' (k) (hk : k ∈ i :: r) : ∑ j ∈ r.toFinset, g k j ≤ 1 := by
      have h := hs k hk
      rw [List.toFinset_cons, Finset.sum_insert hi'] at h
      exact (le_add_of_nonneg_left (hg k i)).trans h
    have ht (k) (hk : k ∈ r) := hs' k (List.mem_cons_of_mem _ hk)
    rw [List.toFinset_cons, Finset.sum_insert hi', barrier]
    split
    · exact add_le_add le_rfl (ih hb hr ht)
    · have hB : ∀ j, 0 ≤ send g i b j :=
        fun j => (hb j).trans (send_ge hg (hb i) j)
      refine (ih hB hr ht).trans ?_
      simp only [send, Finset.sum_add_distrib, ← Finset.mul_sum]
      rw [add_comm]
      exact add_le_add (mul_le_of_le_one_right (hb i) (hs' i List.mem_cons_self)) le_rfl

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {P : ℕ → Ω → Vector} {α : ℝ}

def crossing (P : ℕ → Ω → Vector) (l : List (ℕ × ℝ)) : Set Ω :=
  {w | ∃ t, ∃ a ∈ l, 0 < a.2 ∧ P t w a.1 ≤ a.2}

theorem crossing_bound {l : List (ℕ × ℝ)}
    (hp : ∀ i ∈ T, ∀ u ∈ Ioc (0:ℝ) 1, μ.real {w | ∃ t, P t w i ≤ u} ≤ u)
    (hl : ∀ a ∈ l, a.1 ∈ T ∧ 0 ≤ a.2) :
    μ.real (crossing P l) ≤ mass l := by
  induction l with
  | nil => simp [crossing, mass]
  | cons a r ih =>
    obtain ⟨ht,hn⟩ := hl a List.mem_cons_self
    have hr := ih (fun v hv => hl v (List.mem_cons_of_mem _ hv))
    let E := {w | 0 < a.2 ∧ ∃ t, P t w a.1 ≤ a.2}
    have he : μ.real E ≤ a.2 := by
      by_cases h : 0 < a.2
      · by_cases h' : a.2 ≤ 1
        · exact (measureReal_mono (fun _ hw => hw.2 : E ⊆ {w | ∃ t, P t w a.1 ≤ a.2})).trans
            (hp a.1 ht a.2 ⟨h,h'⟩)
        · exact measureReal_le_one.trans (le_of_not_ge h')
      · simpa [E,h] using hn
    refine (measureReal_mono (s₂ := E ∪ crossing P r) ?_).trans
      ((measureReal_union_le _ _).trans (add_le_add he hr))
    rintro w ⟨t,v,hv,hpos,hpass⟩
    rcases List.mem_cons.mp hv with rfl | hvr
    · exact Or.inl ⟨hpos,t,hpass⟩
    · exact Or.inr ⟨t,v,hvr,hpos,hpass⟩

/-- The local assumption is at fixed levels, with no independence across
    hypotheses. It covers all looks. Zero levels never consume a bound. -/
theorem anytime (hg : ∀ i j, 0 ≤ g i j) (hb : ∀ j, 0 ≤ b j)
    (hr : r.Nodup) (hs : ∀ i ∈ r, ∑ j ∈ r.toFinset, g i j ≤ 1)
    (ha : ∑ j ∈ r.toFinset, b j ≤ α)
    (hp : ∀ i ∈ T, ∀ u ∈ Ioc (0:ℝ) 1, μ.real {w | ∃ t, P t w i ≤ u} ≤ u) :
    μ.real {w | ∃ t, ∃ i ∈ decisions g (P t w) b r, i ∈ T} ≤ α := by
  have hl := barrier_valid (r:=r) (T:=T) hg hb
  refine (measureReal_mono (s₂ := crossing P (barrier g T b r)) ?_).trans
    ((crossing_bound hp hl).trans ((barrier_mass hg hb hr hs).trans ha))
  rintro w ⟨t,he⟩
  exact ⟨t,witness hg le_rfl hb he⟩

/-- Each available edge goes to the next candidate. At the last node the
    remaining level expires because the target lies outside the family. -/
def chain : Graph := fun i j => if j = i+1 then 1 else 0

theorem chain_nonneg (i j : ℕ) : 0 ≤ chain i j := by
  unfold chain
  split <;> norm_num

theorem chain_budget (s : Finset ℕ) (i : ℕ) : ∑ j ∈ s, chain i j ≤ 1 := by
  simp only [chain, Finset.sum_ite_eq']
  split <;> norm_num

/-- Budget, including the factor α, for the locked one-half head weighting. -/
def allocation (α : ℝ) (m : ℕ) : Vector :=
  fun i => if m = 1 then α else if i = 0 then α / 2 else α / (2 * ((m-1:ℕ):ℝ))

theorem allocation_nonneg (hα : 0 ≤ α) (m i : ℕ) : 0 ≤ allocation α m i := by
  unfold allocation
  split_ifs <;> positivity

theorem allocation_total {m : ℕ} (hm : 0 < m) :
    ∑ j ∈ (List.range m).toFinset, allocation α m j = α := by
  rw [List.toFinset_range]
  by_cases he : m = 1
  · simp [he,allocation]
  let u := α / (2 * ((m-1:ℕ):ℝ))
  have hrep (j : ℕ) : allocation α m j = u + (if j = 0 then α / 2 - u else 0) := by
    unfold allocation
    split_ifs <;> first | contradiction | (unfold u; ring)
  have h0 : 0 ∈ Finset.range m := Finset.mem_range.mpr hm
  have hne : (m:ℝ)-1 ≠ 0 := sub_ne_zero.mpr (by exact_mod_cast he)
  simp only [hrep, Finset.sum_add_distrib, Finset.sum_const, Finset.card_range,
    nsmul_eq_mul, Finset.sum_ite_eq', if_pos h0]
  unfold u
  rw [Nat.cast_sub hm, Nat.cast_one]
  field_simp
  ring

theorem chain_anytime {m : ℕ} (hm : 0 < m) (hα : 0 ≤ α)
    (hp : ∀ i ∈ T, ∀ u ∈ Ioc (0:ℝ) 1, μ.real {w | ∃ t, P t w i ≤ u} ≤ u) :
    μ.real {w | ∃ t, ∃ i ∈ decisions chain (P t w) (allocation α m) (List.range m), i ∈ T}
      ≤ α :=
  anytime chain_nonneg (allocation_nonneg hα m) List.nodup_range
    (fun i _ => chain_budget _ i) (allocation_total hm).le hp

/-- For the benchmark level 1/20 and every nonempty family, each
    initial node can pass at a peak of 40m, even before recycling. -/
theorem allocation_min {m : ℕ} (hm : 0 < m) (i : ℕ) :
    1 / (40 * (m:ℝ)) ≤ allocation (1/20) m i := by
  by_cases h : m = 1
  · norm_num [allocation,h]
  have hm' : 1 < m := by omega
  have hr : (1:ℝ) < m := by exact_mod_cast hm'
  have hd : 0 < (m:ℝ)-1 := sub_pos.mpr hr
  simp only [allocation, if_neg h, Nat.cast_sub hm, Nat.cast_one]
  split
  · field_simp
    linarith
  · field_simp
    linarith

theorem benchmark_cap {m : ℕ} (hm : 0 < m) :
    decisions chain (reciprocal (fun j => min (40 * (m:ℝ)) (x j)))
      (allocation (1/20) m) (List.range m) =
    decisions chain (reciprocal x) (allocation (1/20) m) (List.range m) :=
  capped_peaks chain_nonneg (by positivity) (fun j _ => allocation_min hm j)

theorem benchmark_screen {m : ℕ} (hm : 0 < m)
    (hx : ∀ i ∈ List.range m, 0 < x i) :
    decisions chain (reciprocal x) (allocation (1/20) m) (List.range m) ≠ [] ↔
      ∃ i ∈ List.range m, 1 / allocation (1/20) m i ≤ x i :=
  peak_screen hx (fun i _ => lt_of_lt_of_le (by positivity) (allocation_min hm i))

/-- Crossing 40 at the head transfers 1/40 onto 1/80 at the second node.
    The first nonempty set changes when the second peak reaches 80/3. -/
theorem three_node_boundary {z : ℝ} (hz : 0 < z) :
    decisions chain (reciprocal (fun j => if j = 0 then 40 else if j = 1 then z else 1))
      (allocation (1/20) 3) [0,1,2] =
    if 80 / 3 ≤ z then [0,1] else [0] := by
  have he : 1 / z ≤ 3 / 80 ↔ 80 / 3 ≤ z := by
    rw [div_le_iff₀ hz, div_le_iff₀ (show (0:ℝ) < 3 by norm_num)]
    constructor <;> intro h <;> linarith
  norm_num [decisions, reciprocal, send, chain, allocation]
  simp only [one_div] at he
  simp only [he]
  split <;> rfl

/-- The second candidate's final gain in the regression test is exactly
    this dyadic capital. An extra factor of 1 + 2⁻⁵³ changes the decision,
    even though rounding the product down to binary64 loses that factor. -/
def secondCapital : ℝ := 3752999689475413 / 140737488355328

theorem dyadic_straddle :
    secondCapital < 80 / 3 ∧ 80 / 3 < (1 + 1 / 2^53) * secondCapital ∧
      (1 + 1 / 2^53) * secondCapital < secondCapital + 1 / 2^48 := by
  norm_num [secondCapital]

theorem dyadic_joint_result :
    let choose := fun z => decisions chain
      (reciprocal (fun j => if j = 0 then 40 else if j = 1 then z else 1))
      (allocation (1/20) 3) [0,1,2]
    choose secondCapital = [0] ∧ choose ((1 + 1 / 2^53) * secondCapital) = [0,1] := by
  dsimp only
  have h : 0 < secondCapital := by norm_num [secondCapital]
  have h' : 0 < (1 + 1 / 2^53) * secondCapital := by positivity
  rw [three_node_boundary h, three_node_boundary h', if_neg (not_le.mpr dyadic_straddle.1),
      if_pos dyadic_straddle.2.1.le]
  exact ⟨rfl, rfl⟩

end Certification.Fallback
