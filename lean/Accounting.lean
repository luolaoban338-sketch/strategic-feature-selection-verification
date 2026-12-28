import Risk

/- Deterministic identities behind the Stage II reporting code. -/
noncomputable section
open scoped Classical
namespace Certification.Accounting

variable {I S : Type*}

def mean (s : Finset I) (x : I → ℝ) : ℝ := (∑ i ∈ s, x i) / s.card

theorem paired_difference (s : Finset I) (x y : I → ℝ) :
    mean s (fun i => x i-y i) = mean s x - mean s y := by
  rw [mean,mean,mean,Finset.sum_sub_distrib,sub_div]

/-- Means are taken within identical eligible pairs first. The outer
average gives each stratum one vote, even for unequal numbers of pairs. -/
theorem equal_strata (s : Finset S) (eligible : S → Finset I) (x y : S → I → ℝ)
    (nonempty : ∀ j ∈ s, (eligible j).Nonempty) :
    (∀ j ∈ s, 0 < (eligible j).card) ∧
    mean s (fun j => mean (eligible j) (fun i => x j i - y j i)) =
      mean s (fun j => mean (eligible j) (x j)) - mean s (fun j => mean (eligible j) (y j)) := by
  refine ⟨fun j hj => Finset.card_pos.mpr (nonempty j hj), ?_⟩
  simp only [paired_difference]

def flag (p : Prop) : ℝ := if p then 1 else 0

theorem discordant_only (s : Finset I) (a b : I → Prop) :
    (∑ i ∈ s, (flag (a i)-flag (b i))) =
      (∑ i ∈ s, flag (a i ∧ ¬b i)) - ∑ i ∈ s, flag (b i ∧ ¬a i) := by
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro i _
  by_cases ha : a i <;> by_cases hb : b i <;> simp [flag,ha,hb]

/-- A safe deployed model cannot cancel another candidate's false rejection. -/
def anyError (approved nulls : Finset I) : Prop := ∃ i ∈ approved, i ∈ nulls

theorem joint_error (approved nulls : Finset I) (deployed : I)
    (accepted : deployed ∈ approved) (bad : deployed ∈ nulls) :
    anyError approved nulls := ⟨deployed,accepted,bad⟩

theorem any_error_iff (approved nulls : Finset I) :
    anyError approved nulls ↔ (approved ∩ nulls).Nonempty := by
  simp [anyError, Finset.Nonempty]

def recovery (reference best loss : ℝ) := 100*(reference-loss)/(reference-best)

theorem gain_sign {reference best x y δ : ℝ} (hd : 0 ≤ δ) (use : δ < reference-best) :
    (recovery reference best x < recovery reference best y ↔ y < x) ∧
    (recovery reference best x < 0 ↔ reference < x) := by
  have hp := hd.trans_lt use
  unfold recovery
  rw [div_lt_div_iff_of_pos_right hp, div_lt_iff₀ hp]
  constructor <;> constructor <;> intro h <;> linarith

/-- A fixed total allocation counts the pilot among paid verification labels. -/
theorem budget_split {total validation consumed pilot : ℕ}
    (hv : validation ≤ total) (hc : consumed ≤ total-validation) (hp : pilot ≤ consumed) :
    validation + consumed ≤ total ∧
      total - (validation+consumed) = (total-validation-pilot) - (consumed-pilot) := by
  omega

end Certification.Accounting
