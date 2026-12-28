import Risk

/- A finite registry of decision levels. searchsorted(side="right")
   asks for the least registered level strictly above the lower pass. -/
noncomputable section
open scoped Classical
namespace Certification.Threshold

def pending (s : Finset ℝ) (l : ℝ) := s.filter (fun t => l < t)

def request (s : Finset ℝ) (l h : ℝ) : Prop :=
  ∃ p : (pending s l).Nonempty, (pending s l).min' p ≤ h

theorem search_iff (s : Finset ℝ) (l h : ℝ) :
    request s l h ↔ ∃ t ∈ s, l < t ∧ t ≤ h := by
  constructor
  · rintro ⟨p,hp⟩
    obtain ⟨hs,ht⟩ := Finset.mem_filter.mp (Finset.min'_mem (pending s l) p)
    exact ⟨_,hs,ht,hp⟩
  · rintro ⟨t,hs,ht,hh⟩
    have e : t ∈ pending s l := Finset.mem_filter.mpr ⟨hs,ht⟩
    exact ⟨⟨t,e⟩,(Finset.min'_le _ _ e).trans hh⟩

def refineLower (s : Finset ℝ) (floorValue : ℝ → ℝ) (l h recheck : ℝ) :=
  if request s l h then max l (floorValue recheck) else l

theorem safe (s : Finset ℝ) {floorValue : ℝ → ℝ} (down : ∀ x, floorValue x ≤ x)
    {l h q w : ℝ} (hl : l ≤ w) (hq : q ≤ w) :
    l ≤ refineLower s floorValue l h q ∧ refineLower s floorValue l h q ≤ w := by
  unfold refineLower
  split
  · exact ⟨le_max_left _ _,max_le hl ((down _).trans hq)⟩
  · exact ⟨le_rfl,hl⟩

/-- Exact agreement with the better of the two lower certificates at every
representable decision level, even if the lower pass has underflowed. -/
theorem registered {s : Finset ℝ} {t : ℝ} (ht : t ∈ s)
    {floorValue : ℝ → ℝ} (down : ∀ x, floorValue x ≤ x)
    (representable : ∀ x, t ≤ x → t ≤ floorValue x)
    {l h q : ℝ} (hu : q ≤ h) :
    t ≤ refineLower s floorValue l h q ↔ t ≤ max l q := by
  constructor
  · exact fun hv => hv.trans (safe s down (le_max_left _ _) (le_max_right _ _)).2
  intro pass
  by_cases htl : t ≤ l
  · exact htl.trans (safe s down (le_max_left l q) (le_max_right l q)).1
  have htq := (le_max_iff.mp pass).resolve_left htl
  have need := (search_iff s l h).mpr ⟨t,ht,lt_of_not_ge htl,htq.trans hu⟩
  rw [refineLower,if_pos need]
  exact le_max_of_le_right (representable q htq)

/-- Exact fallback plus a valid bracket gives both directions. -/
theorem exact_pass {s : Finset ℝ} {t : ℝ} (ht : t ∈ s)
    {floorValue : ℝ → ℝ} (down : ∀ x, floorValue x ≤ x)
    (representable : ∀ x, t ≤ x → t ≤ floorValue x)
    {l h w : ℝ} (hl : l ≤ w) (hu : w ≤ h) :
    t ≤ refineLower s floorValue l h w ↔ t ≤ w := by
  rw [registered ht down representable hu, max_eq_right hl]

/-- Different cells may pass at different times. No interchange of
the universal cell quantifier and existential time quantifier is needed. -/
def allCells {C : Type*} (x : C → ℕ → ℝ) (t : ℝ) (n : ℕ) : Prop :=
  ∀ j, ∃ i ≤ n, t ≤ x j i

theorem entire_prefix {C : Type*} {s : Finset ℝ} {t : ℝ} (ht : t ∈ s)
    {floorValue : ℝ → ℝ} (down : ∀ x, floorValue x ≤ x)
    (representable : ∀ x, t ≤ x → t ≤ floorValue x)
    (l h w : C → ℕ → ℝ) (hl : ∀ j i, l j i ≤ w j i)
    (hu : ∀ j i, w j i ≤ h j i) (n : ℕ) :
    allCells (fun j i => refineLower s floorValue (l j i) (h j i) (w j i)) t n ↔
      allCells w t n := by
  unfold allCells
  exact forall_congr' fun j => exists_congr fun i =>
    and_congr_right fun _ => exact_pass ht down representable (hl j i) (hu j i)

/-- A common endpoint can carry distinct history-dependent processes.
Only the process of the chosen containing cell is needed for a witness. -/
theorem witness {C G : Type*} (cost : G) (owner : G → C)
    (l h q : C → ℕ → ℝ) (W : G → C → ℕ → ℝ)
    (s : Finset ℝ) {floorValue : ℝ → ℝ} (down : ∀ x, floorValue x ≤ x)
    (hl : ∀ i, l (owner cost) i ≤ W cost (owner cost) i)
    (hq : ∀ i, q (owner cost) i ≤ W cost (owner cost) i)
    {t : ℝ} {n : ℕ}
    (pass : allCells (fun j i => refineLower s floorValue (l j i) (h j i) (q j i)) t n) :
    ∃ i ≤ n, t ≤ W cost (owner cost) i := by
  obtain ⟨i,hi,hb⟩ := pass (owner cost)
  exact ⟨i,hi,hb.trans (safe s down (hl i) (hq i)).2⟩

/-- A nonrepresentable decision level between consecutive values can
still be missed after a perfect recheck if its result is rounded back. -/
theorem floor_gap {l t q h : ℝ} (ht : l < t) (tq : t ≤ q)
    (s : Finset ℝ) {floorValue : ℝ → ℝ} (hf : floorValue q = l) :
    t ≤ q ∧ refineLower s floorValue l h q < t := by
  unfold refineLower
  split <;> simp [hf,ht,tq]

/-- Equality in the null is separate from a strict excess in a shift plot. -/
theorem diagnostic_boundary {θ : ℝ} (approved : Prop) :
    (approved ∧ 0 ≤ θ) ↔ (approved ∧ 0 < θ) ∨ (approved ∧ θ = 0) := by
  rw [← and_or_left, le_iff_lt_or_eq, eq_comm (a:=θ)]

/-- Validation-gated minimax has a feasible fit exactly when the
unconstrained minimizer is strictly feasible for this common threshold. -/
theorem validation_gate {B : Type*} (pool : Set B) (risk : B → ℝ) (b : B)
    (hb : b ∈ pool) (minimal : ∀ x ∈ pool, risk b ≤ risk x) (τ : ℝ) :
    (∃ x ∈ pool, risk x < τ) ↔ risk b < τ := by
  exact ⟨fun ⟨x,hx,h⟩ => (minimal x hx).trans_lt h, fun h => ⟨b,hb,h⟩⟩

end Certification.Threshold
