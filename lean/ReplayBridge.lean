import Threshold
import WealthBounds
import Fallback
import PowerCeiling
import JointDecision

/- Compose the numerical and statistical statements for the release. -/
noncomputable section
open MeasureTheory Set StrategicRisk
open scoped ProbabilityTheory Classical
open Certification.Cover Certification.WealthBounds
open Certification.JointDecision Certification.Threshold
open Certification.Fallback Certification.Power

namespace Certification.ReplayBridge

/-- Two directed passes and an exact recheck suffice even when the old
lower accumulator is zero. The two passes bracket the same product. -/
theorem passage_iff (D : Directed) {a s b l z r L W H : ℕ → ℝ} (raw : Bool)
    (ha : ∀ i, 0 ≤ a i) (hs : ∀ i, s i ∈ Icc (a i) (b i))
    (hz : ∀ i, z i ∈ Icc (l i) (r i))
    (cap : ∀ i, s i ≤ 1) (score : ∀ i, z i ≤ 1)
    (initL : L 0 = 1) (initW : W 0 = 1) (initH : H 0 = 1)
    (down : ∀ i, L (i+1) = grow D.up D.dn raw (L i) (high (a i) (b i) (r i)))
    (path : ∀ i, W (i+1) = W i * factor raw (s i*z i))
    (up : ∀ i, H (i+1) = grow D.dn D.up raw (H i) (low (a i) (b i) (l i)))
    {levels : Finset ℝ} {t : ℝ} (ht : t ∈ levels) {floorValue : ℝ → ℝ}
    (hf : ∀ x, floorValue x ≤ x) (repr : ∀ x, t ≤ x → t ≤ floorValue x)
    (n : ℕ) :
    (∃ i ≤ n, t ≤ refineLower levels floorValue (L i) (H i) (W i)) ↔
      ∃ i ≤ n, t ≤ W i := by
  refine exists_congr fun i => and_congr_right fun _ => ?_
  have h := (prefix_bounds D raw ha hs hz cap score initL initW initH down path up i).2
  exact exact_pass ht hf repr h.1 h.2

/-- Finite-family Fallback takes reciprocal positive peaks. The floor at
one represents the initial wealth and makes this rule monotone on all inputs. -/
def forward (m : ℕ) (v : ℕ → ℝ) : Set ℕ :=
  {i | i ∈ decisions chain (reciprocal (fun j => max 1 (v j)))
    (allocation (1/20) m) (List.range m)}

theorem forward_mono (m : ℕ) : Monotone (forward m) := by
  intro x y h i hi
  exact peaks_mono (x:=fun j => max 1 (x j)) (y:=fun j => max 1 (y j))
    chain_nonneg (fun j => zero_lt_one.trans_le (le_max_left _ _))
    (fun j => max_le_max le_rfl (h j)) hi

theorem saturated_screen {m : ℕ} (hm : 0 < m) (x : ℕ → ℝ) :
    forward m (fun j => min (40*(m:ℝ)) (max 1 (x j))) = forward m x := by
  have hu : (1:ℝ) ≤ m := by exact_mod_cast hm
  have hx : (fun j => max (1:ℝ) (min (40*(m:ℝ)) (max 1 (x j)))) =
      fun j => min (40*(m:ℝ)) (max 1 (x j)) :=
    funext fun _ => max_eq_right (le_min (by linarith) (le_max_left _ _))
  unfold forward
  rw [hx, benchmark_cap (x:=fun j => max 1 (x j)) hm]

theorem forward_first (m : ℕ) (lo hi exactPeak : ℕ → ℕ → ℝ)
    (hl : ∀ i, lo i ≤ exactPeak i) (hu : ∀ i, exactPeak i ≤ hi i) (n : ℕ) :
    first (fun i => screened (forward m) (lo i) (hi i) (exactPeak i)) n =
      first (fun i => forward m (exactPeak i)) n :=
  same_first (forward_mono m) hl hu n

variable {Ω : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

/-- A conservative recheck can alter the honest stopping time. Its decisions
are still contained in the simultaneous witness decisions at that look. -/
theorem screened_chain_fwer {m : ℕ} (hm : 0 < m) (T : Finset ℕ)
    (lo hi extra peak : ℕ → Ω → ℕ → ℝ)
    (hl : ∀ i w, lo i w ≤ peak i w) (he : ∀ i w, extra i w ≤ peak i w)
    (hp : ∀ j ∈ T, ∀ u ∈ Ioc (0:ℝ) 1,
      μ.real {w | ∃ i, 1 / max 1 (peak i w j) ≤ u} ≤ u) :
    μ.real {w | ∃ i, ∃ j ∈ T, j ∈ screened (forward m)
      (lo i w) (hi i w) (extra i w)} ≤ 1/20 := by
  let p := fun i w => reciprocal (fun j => max 1 (peak i w j))
  have b := chain_anytime (μ:=μ) (P:=p) (T:=T) hm
    (by norm_num : (0:ℝ) ≤ 1/20) hp
  refine (measureReal_mono ?_).trans b
  rintro w ⟨i,j,hj,h⟩
  refine ⟨i,j,?_,hj⟩
  change j ∈ forward m (peak i w)
  unfold screened at h
  split at h
  · exact forward_mono m (hl i w) h
  · exact forward_mono m (fun k => max_le (hl i w k) (he i w k)) h

/-- An approval over an arbitrary collection of cells is limited by one
fixed witness. Both lower bounds need hold only almost everywhere and
only in this cell. No independence among cells or passage times is needed. -/
theorem covered_power {C : Type*} (owner : C)
    {F : Filtration ℕ mΩ} {Z Y L : ℕ → Ω → ℝ}
    {α U c Δ : ℝ} {n m : ℕ} {roundUp floorValue : ℝ → ℝ}
    (hupr : ∀ x ≥ 0, x ≤ roundUp x) (hdn : ∀ x, floorValue x ≤ x)
    (ha : α ∈ Ioc (0:ℝ) 1) (hu : 0 < U) (hc : c ∈ Ico (0:ℝ) 1) (hd : 0 ≤ Δ)
    (hl : ∀ i w, L i w ∈ Icc 0 (c/U)) (hp : ∀ i, Measurable[F i] (L i))
    (pilot : ∀ i < m, ∀ w, L i w = 0)
    (hz : ∀ i < n, Integrable (Z i) μ) (had : ∀ i, Measurable[F (i+1)] (Z i))
    (hmean : ∀ i < n, ∀ᵐ w ∂μ, -Δ ≤ (μ[Z i|F i]) w)
    (hy : ∀ i < n, ∀ᵐ w ∂μ, Z i w ≤ Y i w ∧ Y i w ≤ U)
    (levels : Finset ℝ) (lo hi extra : Ω → C → ℕ → ℝ)
    (bounds : ∀ i ≤ n, ∀ᵐ w ∂μ,
      max (lo w owner i) (extra w owner i) ≤ account Y L i w) :
    μ.real {w | allCells (fun j t => refineLower levels floorValue (lo w j t)
      (hi w j t) (extra w j t)) (1/α) n} ≤ roundedCeiling roundUp α U c Δ n m := by
  let A := {w | allCells (fun j t => refineLower levels floorValue (lo w j t)
    (hi w j t) (extra w j t)) (1/α) n}
  have sub : A ≤ᵐ[μ] hit (account Y L) α n := by
    have good : ∀ᵐ w ∂μ, ∀ i ≤ n,
        max (lo w owner i) (extra w owner i) ≤ account Y L i w :=
      ae_all_iff.mpr fun i => ae_all_iff.mpr fun hi' => bounds i hi'
    filter_upwards [good] with w hw
    intro h
    obtain ⟨i,hi',pass⟩ := h owner
    obtain ⟨lq,rq⟩ := max_le_iff.mp (hw i hi')
    have he := pass.trans (safe levels hdn lq rq).2
    exact ⟨i,hi',by rw [mul_comm]; exact (div_le_iff₀ ha.1).mp he⟩
  have localBound := betting_power_ceiling ha.1 hu hc hd hl hp pilot hz had hmean hy
  exact (ENNReal.toReal_mono (measure_ne_top μ _) (measure_mono_ae sub)).trans
    (localBound.trans (rounded_ceiling_bounds hupr ha hu hc.1 hd n m).1)

end Certification.ReplayBridge
