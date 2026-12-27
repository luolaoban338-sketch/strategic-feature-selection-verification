import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Analysis.SpecialFunctions.Log.Basic

noncomputable section
namespace Certification.Price

/- All requirements and exposures are in units of the crossing threshold. -/
variable {ι : Type*} {z r : ι → ℝ} {w b : ℝ}

def Backward (clip : Bool) (b w : ℝ) (z r : ι → ℝ) : Prop :=
  0 ≤ w ∧ (clip = true → ∀ i, r i ≤ 2 * w) ∧
  (∀ i, 0 ≤ z i → r i ≤ w) ∧
  (∀ i, z i < 0 → r i ≤ (1 - b * z i) * w) ∧
  (∀ i j, z i < 0 → 0 < z j →
    z j * r i - z i * r j ≤ (z j - z i) * w)

def Finance (clip : Bool) (b w : ℝ) (z r : ι → ℝ) : Prop :=
  0 ≤ w ∧ ∃ x : ℝ, 0 ≤ x ∧ x ≤ b * w ∧
    ∀ i, r i ≤ if clip then min (w - x * z i) (2 * w) else w - x * z i

def demand (z r w : ℝ) : ℝ :=
  if z < 0 then max 0 ((r - w) / (-z)) else 0

theorem cash_split {clip : Bool} {a d q : ℝ} :
    (q ≤ if clip then min a d else a) ↔ q ≤ a ∧ (clip = true → q ≤ d) := by
  cases clip <;> simp

theorem necessity {clip : Bool} (h : Finance clip b w z r) :
    Backward clip b w z r := by
  obtain ⟨hw, x, hx, hcap, hv⟩ := h
  have hr (i : ι) := (cash_split.mp (hv i)).1
  refine ⟨hw, fun hc i => (cash_split.mp (hv i)).2 hc, ?_, ?_, ?_⟩
  · intro i hi
    linarith [hr i, mul_nonneg hx hi]
  · intro i hi
    nlinarith [hr i, mul_le_mul_of_nonpos_right hcap hi.le]
  · intro i j hi hj
    nlinarith [mul_le_mul_of_nonneg_left (hr i) hj.le,
      mul_le_mul_of_nonpos_left (hr j) hi.le]

theorem demand_nonnegative (a d q : ℝ) : 0 ≤ demand a d q := by
  unfold demand
  split
  · exact le_max_left _ _
  · exact le_rfl

theorem demand_upper {clip : Bool} (hb : 0 ≤ b)
    (h : Backward clip b w z r) (i : ι) :
    demand (z i) (r i) w ≤ b * w := by
  have hbw := mul_nonneg hb h.1
  unfold demand
  split
  · next hi =>
      refine max_le hbw ((div_le_iff₀ (neg_pos.mpr hi)).mpr ?_)
      linarith [h.2.2.2.1 i hi]
  · exact hbw

theorem demand_pair {clip : Bool} (h : Backward clip b w z r)
    (i j : ι) (hj : 0 < z j) :
    demand (z i) (r i) w ≤ (w - r j) / z j := by
  have hzero := div_nonneg (sub_nonneg.mpr (h.2.2.1 j hj.le)) hj.le
  unfold demand
  split
  · next hi =>
      refine max_le hzero ((div_le_div_iff₀ (neg_pos.mpr hi) hj).mpr ?_)
      linarith [h.2.2.2.2 i j hi hj]
  · exact hzero

theorem sufficiency [Finite ι] [Nonempty ι] {clip : Bool} (hb : 0 ≤ b)
    (h : Backward clip b w z r) : Finance clip b w z r := by
  obtain ⟨m, hm⟩ := Finite.exists_max (fun i => demand (z i) (r i) w)
  refine ⟨h.1, demand (z m) (r m) w, demand_nonnegative _ _ _,
    demand_upper hb h m, fun i => cash_split.mpr ⟨?_, fun hc => h.2.1 hc i⟩⟩
  rcases lt_trichotomy (z i) 0 with hi | hi | hi
  · have hl : (r i - w) / (-z i) ≤ demand (z m) (r m) w := by
      apply le_trans _ (hm i)
      simp [demand, hi]
    linarith [(div_le_iff₀ (neg_pos.mpr hi)).mp hl]
  · simpa [hi] using h.2.2.1 i hi.ge
  · linarith [(le_div_iff₀ hi).mp (demand_pair h m i hi)]

theorem price_iff [Finite ι] [Nonempty ι] {clip : Bool} (hb : 0 ≤ b) :
    Finance clip b w z r ↔ Backward clip b w z r :=
  ⟨necessity, sufficiency hb⟩

theorem fractional_realization {x : ℝ} (hb : 0 ≤ b)
    (hw : 0 ≤ w) (hx : 0 ≤ x) (hu : x ≤ b * w) :
    ∃ l : ℝ, 0 ≤ l ∧ l ≤ b ∧ ∀ y : ℝ, w - x * y = w * (1 - l * y) := by
  rcases hw.eq_or_lt with h | h
  · have ex : x = 0 := by linarith [show b * w = 0 by rw [← h, mul_zero]]
    exact ⟨0, le_rfl, hb, fun y => by simp [ex]⟩
  · refine ⟨x / w, div_nonneg hx hw, (div_le_iff₀ h).mpr hu, fun y => ?_⟩
    field_simp



/- A leaf labelled one requires passage by that node. Taking zero
exposure after passage allows any earlier hit to meet the requirement. -/
inductive DemandTree (ι : Type*) where
  | leaf (target : ℝ)
  | node (z : ι → ℝ) (next : ι → DemandTree ι)

def paid (clip : Bool) (w x z : ℝ) :=
  if clip then min (w - x * z) (2 * w) else w - x * z

def viable (clip : Bool) (b : ℝ) : DemandTree ι → ℝ → Prop
  | .leaf t, v => 0 ≤ v ∧ t ≤ v
  | .node a T, v => 0 ≤ v ∧ ∃ x : ℝ, 0 ≤ x ∧ x ≤ b * v ∧
      ∀ i, viable clip b (T i) (paid clip v x (a i))

def quoted (clip : Bool) (b : ℝ) : DemandTree ι → ℝ → Prop
  | .leaf t, v => 0 ≤ v ∧ t ≤ v
  | .node a T, v => ∃ q, Backward clip b v a q ∧ ∀ i, quoted clip b (T i) (q i)

theorem viable_mono {clip : Bool} (hb : 0 ≤ b) (T : DemandTree ι)
    {u v : ℝ} (huv : u ≤ v) (h : viable clip b T u) : viable clip b T v := by
  induction T generalizing u v with
  | leaf t =>
    rw [viable] at h ⊢
    exact ⟨h.1.trans huv, h.2.trans huv⟩
  | node a S ih =>
    rw [viable] at h ⊢
    obtain ⟨hu, x, hx, hx', hed⟩ := h
    refine ⟨hu.trans huv, x, hx, hx'.trans (mul_le_mul_of_nonneg_left huv hb),
      fun i => ih i ?_ (hed i)⟩
    unfold paid
    split
    · exact min_le_min (by linarith) (by linarith)
    · linarith

theorem tree_iff [Finite ι] [Nonempty ι] {clip : Bool} (hb : 0 ≤ b)
    (T : DemandTree ι) (u : ℝ) :
    viable clip b T u ↔ quoted clip b T u := by
  induction T generalizing u with
  | leaf t => rw [viable, quoted]
  | node a S ih =>
    rw [viable, quoted]
    constructor
    · rintro ⟨hu, x, hx, hx', hs⟩
      exact ⟨fun i => paid clip u x (a i),
        necessity ⟨hu, x, hx, hx', fun _ => le_rfl⟩, fun i => (ih i _).mp (hs i)⟩
    · rintro ⟨q, hq, hs⟩
      obtain ⟨hu, x, hx, hx', hnext⟩ := sufficiency hb hq
      exact ⟨hu, x, hx, hx', fun i =>
        viable_mono hb (S i) (hnext i) ((ih i _).mpr (hs i))⟩

end Certification.Price

/- Executable certificate over rationals. A successful result means feasibility
even among arbitrary REAL exposures. A negative result excludes every one. -/
end
namespace Certification.Price

def check {n : ℕ} (clip : Bool) (b w : ℚ) (z r : Fin n → ℚ) : Bool :=
  decide (0 ≤ w ∧ (clip = true → ∀ i, r i ≤ 2 * w) ∧
    (∀ i, 0 ≤ z i → r i ≤ w) ∧
    (∀ i, z i < 0 → r i ≤ (1 - b * z i) * w) ∧
    (∀ i j, z i < 0 → 0 < z j → z j * r i - z i * r j ≤ (z j - z i) * w))

theorem check_iff {n : ℕ} [NeZero n] {clip : Bool} {b w : ℚ} {z r : Fin n → ℚ}
    (hb : 0 ≤ b) :
    check clip b w z r = true ↔ Finance clip (b : ℝ) (w : ℝ)
      (fun i => (z i : ℝ)) (fun i => (r i : ℝ)) := by
  rw [price_iff (by exact_mod_cast hb : (0 : ℝ) ≤ b)]
  simp only [check, decide_eq_true_eq, Backward]
  norm_cast


def tight {n : ℕ} (clip : Bool) (b w : ℚ) (z r : Fin n → ℚ) : Bool :=
  decide (w = 0 ∨ (clip = true ∧ ∃ i, r i = 2 * w) ∨
    (∃ i, 0 ≤ z i ∧ r i = w) ∨
    (∃ i, z i < 0 ∧ r i = (1 - b * z i) * w) ∨
    (∃ i j, z i < 0 ∧ 0 < z j ∧ z j * r i - z i * r j = (z j - z i) * w))

theorem tight_lower {n : ℕ} {clip : Bool} {b w : ℚ} {z r : Fin n → ℚ}
    (hb : 0 ≤ b) (ht : tight clip b w z r = true) {v : ℝ}
    (h : Finance clip (b : ℝ) v (fun i => (z i : ℝ)) (fun i => (r i : ℝ))) :
    (w : ℝ) ≤ v := by
  have H := necessity h
  simp only [tight, decide_eq_true_eq] at ht
  rcases ht with hw | ⟨hc,i,hi⟩ | ⟨i,hi,he⟩ | ⟨i,hi,he⟩ | ⟨i,j,hi,hj,he⟩
  · simpa [hw] using H.1
  · have hr : (r i : ℝ) = 2*w := by exact_mod_cast hi
    linarith [H.2.1 hc i]
  · rw [← he]
    exact H.2.2.1 i (show (0:ℝ) ≤ (z i : ℝ) by exact_mod_cast hi)
  · have hz : (z i : ℝ) < 0 := by exact_mod_cast hi
    have hr : (r i : ℝ) = (1 - b*z i)*w := by exact_mod_cast he
    have hpos : (0:ℝ) < 1 - b*z i := by
      have hb' : (0:ℝ) ≤ b := by exact_mod_cast hb
      linarith [mul_nonpos_of_nonneg_of_nonpos hb' hz.le]
    exact le_of_mul_le_mul_left (hr.ge.trans (H.2.2.2.1 i hz)) hpos
  · have hz : (z i : ℝ) < 0 := by exact_mod_cast hi
    have hv : 0 < (z j : ℝ) := by exact_mod_cast hj
    have hr : (z j : ℝ) * r i - z i * r j = ((z j : ℝ) - z i)*w := by exact_mod_cast he
    exact le_of_mul_le_mul_left (hr.ge.trans (H.2.2.2.2 i j hz hv))
      (sub_pos.mpr (hz.trans hv))

def certificate {n : ℕ} (clip : Bool) (b w stake : ℚ) (z r : Fin n → ℚ) : Bool :=
  check clip b w z r && tight clip b w z r &&
    decide (0 ≤ stake ∧ stake ≤ b ∧ ∀ i, r i ≤ w - w * stake * z i)

theorem certificate_sound {n : ℕ} [NeZero n] {clip : Bool} {b w a : ℚ} {z r : Fin n → ℚ}
    (h : certificate clip b w a z r = true) :
    IsLeast {v | Finance clip (b : ℝ) v (fun i => (z i : ℝ)) (fun i => (r i : ℝ))}
      (w : ℝ) ∧ (a : ℝ) ∈ Set.Icc 0 (b : ℝ) ∧
    ∀ i, (r i : ℝ) ≤ paid clip w (w * (a : ℝ)) (z i) := by
  simp only [certificate, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hc,ht⟩,ha,hab,hr⟩ := h
  have hb := ha.trans hab
  have hf := (check_iff hb).mp hc
  refine ⟨⟨hf, fun _ hh => tight_lower hb ht hh⟩,
    ⟨by exact_mod_cast ha, by exact_mod_cast hab⟩, fun i => ?_⟩
  unfold paid
  exact cash_split.mpr ⟨by exact_mod_cast hr i, fun hp => (necessity hf).2.1 hp i⟩

end Certification.Price
