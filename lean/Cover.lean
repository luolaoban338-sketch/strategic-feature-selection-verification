import Detection
open SFS.Detection.Historical
noncomputable section
namespace Certification.Cover

variable {Ω : Type*} {X Y : ℕ → Ω → ℝ} {cap R : ℝ}

theorem history_order (hc : 0 < cap) (hr : 0 < R) (m i : ℕ) (ω : Ω)
    (h : ∀ j < m+i, |X j ω| ≤ |Y j ω|) :
    chosen Y cap R m i ω ≤ chosen X cap R m i ω := by
  have hy := (chosen_max Y hc hr m i ω).1
  apply (chosen_max X hc hr m i ω).2
  refine ⟨hy.1, ?_⟩
  change squares X (m+i) (chosen Y cap R m i ω) ω ≤ R
  have hh : squares Y (m+i) (chosen Y cap R m i ω) ω ≤ R := hy.2
  refine le_trans ?_ hh
  unfold squares
  apply Finset.sum_le_sum
  intro j hj
  apply min_le_min _ le_rfl
  rw [mul_pow, mul_pow]
  apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
  simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (h j (Finset.mem_range.mp hj)) 2

def low (a b l : ℝ) := (if l < 0 then b else a) * l
def high (a b r : ℝ) := (if 0 < r then b else a) * r

theorem corners {a b s l r z : ℝ} (ha : 0 ≤ a) (hs : s ∈ Set.Icc a b)
    (hz : z ∈ Set.Icc l r) : s*z ∈ Set.Icc (low a b l) (high a b r) := by
  have h := ha.trans hs.1
  constructor
  · apply le_trans _ (mul_le_mul_of_nonneg_left hz.1 h)
    unfold low
    split
    · next e => exact mul_le_mul_of_nonpos_right hs.2 e.le
    · next e => exact mul_le_mul_of_nonneg_right hs.1 (le_of_not_gt e)
  · apply le_trans (mul_le_mul_of_nonneg_left hz.2 h)
    unfold high
    split
    · next e => exact mul_le_mul_of_nonneg_right hs.2 e.le
    · next e => exact mul_le_mul_of_nonpos_right hs.1 (le_of_not_gt e)

def factor (raw : Bool) (x : ℝ) := if raw then 1 - x else min (1-x) 2

theorem factor_interval {a b s l r z : ℝ} (ha : 0 ≤ a) (hs : s ∈ Set.Icc a b)
    (hz : z ∈ Set.Icc l r) (raw : Bool) :
    factor raw (s*z) ∈ Set.Icc (factor raw (high a b r)) (factor raw (low a b l)) := by
  obtain ⟨hl,hu⟩ := corners ha hs hz
  have hm : Antitone (factor raw) := by
    intro x y h
    unfold factor
    split
    · exact sub_le_sub_left h _
    · exact min_le_min (sub_le_sub_left h _) le_rfl
  exact ⟨hm hu, hm hl⟩

theorem rounded_path {L W H l f u : ℕ → ℝ}
    (init : W 0 ∈ Set.Icc (L 0) (H 0))
    (pos : ∀ i, 0 ≤ L i ∧ 0 ≤ l i)
    (step : ∀ i, W (i+1) = W i * f i)
    (br : ∀ i, f i ∈ Set.Icc (l i) (u i))
    (down : ∀ i, L (i+1) ≤ L i * l i)
    (up : ∀ i, H i * u i ≤ H (i+1)) (n : ℕ) : W n ∈ Set.Icc (L n) (H n) := by
  induction n with
  | zero => exact init
  | succ n ih =>
    have hw := (pos n).1.trans ih.1
    rw [step]
    constructor
    · exact (down n).trans (mul_le_mul ih.1 (br n).1 (pos n).2 hw)
    · exact (mul_le_mul ih.2 (br n).2 ((pos n).2.trans (br n).1) (hw.trans ih.2)).trans (up n)

theorem joint_hit {G C : Type*} {A : G → C → Prop} {L : C → ℕ → ℝ} {W : G → ℕ → ℝ}
    {D : ℝ} {n : ℕ} (cover : ∀ g, ∃ c, A g c)
    (bound : ∀ g c, A g c → ∀ i ≤ n, L c i ≤ W g i)
    (passed : ∀ c, ∃ i ≤ n, D ≤ L c i) : ∀ g, ∃ i ≤ n, D ≤ W g i := by
  intro g
  obtain ⟨c,hc⟩ := cover g
  obtain ⟨i,hi,hd⟩ := passed c
  exact ⟨i,hi,hd.trans (bound g c hc i hi)⟩

end Certification.Cover
