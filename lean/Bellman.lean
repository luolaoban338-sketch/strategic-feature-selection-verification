import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Analysis.SpecialFunctions.Log.Basic

noncomputable section
namespace Certification.Bellman

/- Finite outcome labels are shared within each one-step coupling.
All wealths start in level-normalized units with target 1. -/
variable {ι : Type*} [Fintype ι]

def payoff (clip : Bool) (z a : ℝ) : ℝ :=
  if clip then min (1 - a * z) 2 else 1 - a * z

theorem payoff_nonneg {b a z : ℝ} (c : Bool) (ha : a ∈ Set.Icc 0 b)
    (h : b * z ≤ 1) : 0 ≤ payoff c z a := by
  have hz : a * z ≤ 1 := by
    rcases le_total 0 z with h0 | h0
    · exact (mul_le_mul_of_nonneg_right ha.2 h0).trans h
    · exact (mul_nonpos_of_nonneg_of_nonpos ha.1 h0).trans zero_le_one
  have h1 := sub_nonneg.mpr hz
  cases c <;> simp [payoff, h1]

theorem payoff_antitone {z v a : ℝ} (c : Bool) (ha : 0 ≤ a) (h : z ≤ v) :
    payoff c v a ≤ payoff c z a := by
  have h1 := sub_le_sub_left (mul_le_mul_of_nonneg_left h ha) (1 : ℝ)
  cases c
  · exact h1
  · exact min_le_min h1 le_rfl

def step (p z : ι → ℝ) (c : Bool) (V : ℝ → ℝ) (w a : ℝ) : ℝ :=
  ∑ i, p i * V (w * payoff c (z i) a)

def value (p z : ι → ℝ) (b : ℝ) (c : Bool) : ℕ → ℝ → ℝ
  | 0, w => if 1 ≤ w then 1 else 0
  | n+1, w => if 1 ≤ w then 1 else
      sSup (step p z c (value p z b c n) w '' Set.Icc 0 b)

variable {p z y : ι → ℝ} {b : ℝ} {c : Bool}

theorem offer_bounds {V : ℝ → ℝ} (hp : ∀ i, 0 ≤ p i)
    (hp1 : ∑ i, p i = 1) (hV : ∀ w, V w ∈ Set.Icc 0 1)
    (z : ι → ℝ) (c : Bool) (w a : ℝ) : step p z c V w a ∈ Set.Icc 0 1 := by
  constructor
  · exact Finset.sum_nonneg fun i _ => mul_nonneg (hp i) (hV _).1
  · unfold step
    refine le_trans (b := ∑ i, p i) (Finset.sum_le_sum ?_) hp1.le
    intro i _
    exact mul_le_of_le_one_right (hp i) (hV _).2

theorem value_bounds (hp : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i = 1) (hb : 0 ≤ b)
    (z : ι → ℝ) (c : Bool) (n : ℕ) (w : ℝ) :
    value p z b c n w ∈ Set.Icc 0 1 := by
  induction n generalizing w with
  | zero => simp only [value]; split <;> simp
  | succ n ih =>
    rw [value]
    split
    · simp
    · have hsub : step p z c (value p z b c n) w '' Set.Icc 0 b ⊆ Set.Icc 0 1 := by
        rintro _ ⟨a, _, rfl⟩
        exact offer_bounds hp hp1 ih z c w a
      have he := Set.Nonempty.image (step p z c (value p z b c n) w)
        (Set.nonempty_Icc.mpr hb)
      exact ⟨(offer_bounds hp hp1 ih z c w 0).1.trans
        (le_csSup (bddAbove_Icc.mono hsub) (Set.mem_image_of_mem _ ⟨le_rfl, hb⟩)),
        csSup_le he fun _ h => (hsub h).2⟩

theorem offer_le_value (hp : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i = 1) (hb : 0 ≤ b)
    (z : ι → ℝ) (c : Bool) (n : ℕ) (w : ℝ) {a : ℝ} (ha : a ∈ Set.Icc 0 b) :
    step p z c (value p z b c n) w a ≤ value p z b c (n+1) w := by
  have h := offer_bounds hp hp1 (value_bounds hp hp1 hb z c n) z c w
  rw [value]
  split
  · exact (h a).2
  · apply le_csSup _ (Set.mem_image_of_mem _ ha)
    refine ⟨1, ?_⟩
    rintro _ ⟨x, _, rfl⟩
    exact (h x).2

theorem dominated_scores (hp : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i = 1)
    (hb : 0 ≤ b) (hz : ∀ i, b * z i ≤ 1) (hy : ∀ i, y i ≤ z i)
    (n : ℕ) {v w : ℝ} (hv : 0 ≤ v) (hw : v ≤ w) :
    value p z b c n v ≤ value p y b c n w := by
  induction n generalizing v w with
  | zero =>
    rw [value, value]
    split
    · next h => rw [if_pos (h.trans hw)]
    · split <;> norm_num
  | succ n ih =>
    by_cases h : 1 ≤ v
    · rw [value, value, if_pos h, if_pos (h.trans hw)]
    rw [value, if_neg h]
    apply csSup_le ((Set.nonempty_Icc.mpr hb).image _)
    rintro _ ⟨a, ha, rfl⟩
    apply le_trans _ (offer_le_value hp hp1 hb y c n w ha)
    unfold step
    apply Finset.sum_le_sum
    intro i _
    apply mul_le_mul_of_nonneg_left _ (hp i)
    have hf := payoff_nonneg c ha (hz i)
    exact ih (mul_nonneg hv hf)
      (mul_le_mul hw (payoff_antitone c ha.1 (hy i)) hf (hv.trans hw))

theorem interval_power {lo mid hi : ι → ℝ}
    (hp : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i = 1) (hb : 0 ≤ b)
    (hcap : ∀ i, b * hi i ≤ 1)
    (hl : ∀ i, lo i ≤ mid i) (hh : ∀ i, mid i ≤ hi i)
    (n : ℕ) {w : ℝ} (hw : 0 ≤ w) :
    value p mid b c n w ∈ Set.Icc (value p hi b c n w) (value p lo b c n w) :=
  ⟨dominated_scores hp hp1 hb hcap hh n hw le_rfl,
    dominated_scores hp hp1 hb
      (fun i => (mul_le_mul_of_nonneg_left (hh i) hb).trans (hcap i)) hl n hw le_rfl⟩

theorem omitted_probability {q a a₀ a₁ d : ℝ} (hq : 0 ≤ q)
    (ha : a ∈ Set.Icc a₀ a₁) (hd : d ∈ Set.Icc 0 (1-q)) :
    q*a + d ∈ Set.Icc (q*a₀) (q*a₁+(1-q)) :=
  ⟨(mul_le_mul_of_nonneg_left ha.1 hq).trans (le_add_of_nonneg_right hd.1),
    add_le_add (mul_le_mul_of_nonneg_left ha.2 hq) hd.2⟩

end Certification.Bellman
