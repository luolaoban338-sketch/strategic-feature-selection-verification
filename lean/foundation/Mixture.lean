import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
The countable comparison on pp. 171–173 of the companion.
Histories list the most recent observation first. The fold stops before
taking another observation if the band is reached or time has run out.
No inequalities are requested at descendants of a stopped history.
-/

noncomputable section
open scoped BigOperators
open Real
namespace StrategicRisk.Mixture

variable {X Θ : Type*}

/-- No proper ancestor of this history has stopped. -/
def prior (stop : ℕ → List X → Bool) : ℕ → List X → Prop
  | _, [] => True
  | n, _ :: h => prior stop (n+1) h ∧ stop (n+1) h = false

def valid (stop : ℕ → List X → Bool) (N n : ℕ) (h : List X) : Prop :=
  h.length + n = N ∧ prior stop n h

def terminal (stop : ℕ → List X → Bool) (n : ℕ) (h : List X) : Prop :=
  n = 0 ∨ stop n h = true

theorem child {stop : ℕ → List X → Bool} {N n : ℕ} {h : List X}
    (hv : valid stop N (n+1) h) (hs : stop (n+1) h = false) (x : X) :
    valid stop N n (x::h) := by
  refine ⟨?_, ?_⟩
  · have hlen := hv.1
    simp only [List.length_cons]
    omega
  · rw [prior]
    exact ⟨hv.2, hs⟩

section FiniteAlphabet
variable [Fintype X]

/-- Counting measure on stopped histories, with each leaf counted once. -/
def stoppedSum (stop : ℕ → List X → Bool) (f : ℕ → List X → ℝ) : ℕ → List X → ℝ
  | 0, h => f 0 h
  | n+1, h => if stop (n+1) h then f (n+1) h
              else ∑ x : X, stoppedSum stop f n (x::h)

/-- The probability recursion with a given conditional miss at every leaf. -/
def miss (stop : ℕ → List X → Bool) (p : X → ℝ) (A : ℕ → List X → ℝ) :
    ℕ → List X → ℝ
  | 0, h => A 0 h
  | n+1, h => if stop (n+1) h then A (n+1) h
              else ∑ x : X, p x * miss stop p A n (x::h)

def reach (p : X → ℝ) (h : List X) : ℝ := (h.map p).prod

theorem miss_is_stopped_sum (stop : ℕ → List X → Bool) (p : X → ℝ)
    (A : ℕ → List X → ℝ) (n : ℕ) (h : List X) :
    reach p h * miss stop p A n h =
      stoppedSum stop (fun j s => reach p s * A j s) n h := by
  induction n generalizing h with
  | zero => rw [miss, stoppedSum]
  | succ n ih =>
    rw [miss, stoppedSum]
    by_cases hs : stop (n+1) h = true
    · rw [if_pos hs, if_pos hs]
    · rw [if_neg hs, if_neg hs, Finset.mul_sum]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [← ih (x::h)]
      simp only [reach, List.map_cons, List.prod_cons]
      ring

/-- Single-step input, indexed by the number of observations remaining after
    the step. It concerns precisely the histories at which the rule acts. -/
def oneStep (stop : ℕ → List X → Bool) (N : ℕ)
    (W : ℕ → List X → ℝ) (e : ℕ → ℝ) : Prop :=
  ∀ n h, valid stop N (n+1) h → stop (n+1) h = false →
    (∑ x : X, W n (x::h)) ≤ W (n+1) h * exp (e n)

/-- Backward induction propagates an upper bound on arbitrary stopped
    leaf contributions. No deterministic stopping level is required. -/
theorem tree_comparison {stop : ℕ → List X → Bool} {N : ℕ}
    {W f : ℕ → List X → ℝ} {e : ℕ → ℝ} {B : ℝ}
    (hW : ∀ n h, 0 ≤ W n h) (he : ∀ n, 0 ≤ e n) (hB : 0 ≤ B)
    (step : oneStep stop N W e)
    (leaf : ∀ n h, valid stop N n h → terminal stop n h → f n h ≤ B * W n h)
    (n : ℕ) (h : List X) (hv : valid stop N n h) :
    stoppedSum stop f n h ≤ B * W n h * exp (∑ i ∈ Finset.range n, e i) := by
  induction n generalizing h with
  | zero =>
    rw [stoppedSum]
    simpa using leaf 0 h hv (Or.inl rfl)
  | succ n ih =>
    rw [stoppedSum]
    cases hs : stop (n+1) h with
    | true =>
      rw [if_pos rfl]
      exact (leaf _ _ hv (Or.inr hs)).trans (le_mul_of_one_le_right
        (mul_nonneg hB (hW _ _)) (Real.one_le_exp (Finset.sum_nonneg fun i _ => he i)))
    | false =>
      rw [if_neg (by decide : false ≠ true)]
      calc
        _ ≤ ∑ x : X, B * W n (x::h) * exp (∑ i ∈ Finset.range n, e i) :=
          Finset.sum_le_sum fun x _ => ih (x::h) (child hv hs x)
        _ = B * (∑ x : X, W n (x::h)) * exp (∑ i ∈ Finset.range n, e i) := by
          rw [← Finset.sum_mul, ← Finset.mul_sum]
        _ ≤ B * (W (n+1) h * exp (e n)) * exp (∑ i ∈ Finset.range n, e i) :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (step n h hv hs) hB)
            (Real.exp_pos _).le
        _ = _ := by rw [Finset.sum_range_succ, Real.exp_add]; ring

/-- Stopping itself introduces no multiplicative factor depending on N. -/
theorem stopped_mass {stop : ℕ → List X → Bool} {N : ℕ}
    {W : ℕ → List X → ℝ} {e : ℕ → ℝ}
    (hW : ∀ n h, 0 ≤ W n h) (hr : W N [] = 1)
    (he : ∀ n, 0 ≤ e n) (hs : Summable e)
    (step : oneStep stop N W e) :
    stoppedSum stop W N [] ≤ exp (∑' n, e n) := by
  have h := tree_comparison (f := W) hW he (by norm_num : (0:ℝ) ≤ 1)
    step (fun _ _ _ _ => by simp) N [] (by simp [valid, prior])
  rw [hr, one_mul, one_mul] at h
  exact h.trans (Real.exp_le_exp_of_le
    (hs.sum_le_tsum _ fun i _ => he i))

end FiniteAlphabet

/-- For each history use the full countable sum, without a finite truncation. -/
def weight (w : Θ → ℝ) (a : ℝ) (G : ℕ → List X → Θ → ℝ)
    (n : ℕ) (h : List X) : ℝ :=
  (∑' θ, w θ * exp (a * G n h θ)) ^ (a⁻¹)

theorem weight_nonneg {w : Θ → ℝ} (hw : ∀ θ, 0 < w θ)
    (a : ℝ) (G : ℕ → List X → Θ → ℝ) (n : ℕ) (h : List X) :
    0 ≤ weight w a G n h :=
  Real.rpow_nonneg
    (tsum_nonneg fun θ => mul_nonneg (hw θ).le (Real.exp_pos _).le) _

theorem weight_root {w : Θ → ℝ} (hs : HasSum w 1)
    {a : ℝ} {G : ℕ → List X → Θ → ℝ} {N : ℕ} (hr : ∀ θ, G N [] θ = 0) :
    weight w a G N [] = 1 := by
  simp [weight, hr, hs.tsum_eq]

/-- A bound on G at this single history suffices for summability. The
    upper bound may depend on n and h, and the weights may tend to zero. -/
theorem recover {w : Θ → ℝ} (hw : ∀ θ, 0 < w θ) (hs : HasSum w 1)
    {a : ℝ} (ha : 0 < a) {G : ℕ → List X → Θ → ℝ}
    {n : ℕ} {h : List X} (hG : ∃ K : ℝ, ∀ θ, G n h θ ≤ K) (θ : Θ) :
    exp (G n h θ) ≤ (w θ) ^ (-(a⁻¹)) * weight w a G n h := by
  obtain ⟨K,hK⟩ := hG
  have hn (t : Θ) : 0 ≤ w t * exp (a * G n h t) :=
    mul_nonneg (hw t).le (Real.exp_pos _).le
  have hs' : Summable (fun t => w t * exp (a * G n h t)) :=
    Summable.of_nonneg_of_le hn (fun t => mul_le_mul_of_nonneg_left
      (Real.exp_le_exp_of_le (mul_le_mul_of_nonneg_left (hK t) ha.le)) (hw t).le)
      (hs.summable.mul_right (Real.exp (a*K)))
  have hterm := hs'.le_tsum θ (fun t _ => hn t)
  have hp := Real.rpow_le_rpow (hn θ) hterm (inv_nonneg.mpr ha.le)
  rw [Real.mul_rpow (hw θ).le (Real.exp_pos _).le, ← Real.exp_mul,
    mul_comm a (G n h θ), mul_assoc, mul_inv_cancel₀ ha.ne', mul_one] at hp
  rw [Real.rpow_neg (hw θ).le, le_inv_mul_iff₀ (Real.rpow_pos_of_pos (hw θ) _)]
  exact hp

/-- ell(theta,x) is log q_theta(x) + r(theta)*x from p. 171. -/
def potential (F : ℕ → List X → Θ → ℝ) (ell : Θ → X → ℝ)
    (N n : ℕ) (h : List X) (θ : Θ) : ℝ :=
  F n h θ - F N [] θ + (h.map (ell θ)).sum

def law (ell : Θ → X → ℝ) (I : Θ → ℝ) (θ : Θ) (x : X) : ℝ :=
  Real.exp (ell θ x - I θ)

theorem likelihood (ell : Θ → X → ℝ) (I : Θ → ℝ) (θ : Θ) (h : List X) :
    reach (law ell I θ) h =
      exp ((h.map (ell θ)).sum - (h.length:ℝ) * I θ) := by
  induction h with
  | nil => simp [reach]
  | cons x h ih =>
    rw [show reach (law ell I θ) (x::h) =
      law ell I θ x * reach (law ell I θ) h from rfl, ih, law, ← Real.exp_add]
    simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
    congr 1
    ring

/-- Exact cancellation of the prefix likelihood with the remaining-horizon
    exponent. This also handles zero conditional miss without taking its log. -/
theorem prefix_identity (ell : Θ → X → ℝ) (I : Θ → ℝ)
    (F : ℕ → List X → Θ → ℝ) {n N : ℕ}
    (h : List X) (hlen : h.length + n = N) (θ : Θ) :
    reach (law ell I θ) h * exp (-(n:ℝ)*I θ + F n h θ) =
      exp (-(N:ℝ)*I θ + F N [] θ) * exp (potential F ell N n h θ) := by
  rw [likelihood, ← Real.exp_add, ← Real.exp_add, potential]
  have hk : (h.length:ℝ) + (n:ℝ) = (N:ℝ) := by rw [← Nat.cast_add, hlen]
  congr 1
  rw [← hk]
  ring


/-- Only upper bounds on individual score terms and the leaf shape and a
    lower bound on the root shape are needed to bound a prefix potential. -/
theorem bounded_potential {F : ℕ → List X → Θ → ℝ} {ell : Θ → X → ℝ} {N n : ℕ}
    {h : List X} (hF : ∃ U : ℝ, ∀ t, F n h t ≤ U)
    (hr : ∃ L : ℝ, ∀ t, L ≤ F N [] t)
    (hEll : ∀ x, ∃ K : ℝ, ∀ t, ell t x ≤ K) :
    ∃ K : ℝ, ∀ t, potential F ell N n h t ≤ K := by
  have hS (s : List X) : ∃ K : ℝ, ∀ t, (s.map (ell t)).sum ≤ K := by
    induction s with
    | nil => exact ⟨0, fun _ => le_rfl⟩
    | cons x s ih =>
      obtain ⟨K,hK⟩ := ih
      obtain ⟨B,hB⟩ := hEll x
      exact ⟨B + K, fun t => add_le_add (hB t) (hK t)⟩
  obtain ⟨K,hK⟩ := hS h
  obtain ⟨U,hU⟩ := hF
  obtain ⟨L,hL⟩ := hr
  exact ⟨U - L + K, fun t => add_le_add (sub_le_sub (hU t) (hL t)) (hK t)⟩

theorem weight_pos {w : Θ → ℝ} (hw : ∀ θ, 0 < w θ) (hs : HasSum w 1)
    {a : ℝ} (ha : 0 < a) {G : ℕ → List X → Θ → ℝ}
    {n : ℕ} {h : List X} (hG : ∃ K : ℝ, ∀ θ, G n h θ ≤ K) (θ : Θ) :
    0 < weight w a G n h := by
  have hp := (Real.exp_pos _).trans_le (recover hw hs ha hG θ)
  exact pos_of_mul_pos_right hp (Real.rpow_nonneg (hw θ).le _)

variable [Fintype X]

/-- From the local bound on log weight ratios and the single-law upper
    comparison to the one-step estimate on the whole alphabet. -/
theorem step_of_log {stop : ℕ → List X → Bool} {N : ℕ}
    {W : ℕ → List X → ℝ} {e : ℕ → ℝ} {D : ℕ → List X → X → ℝ}
    (hW : ∀ n h, valid stop N n h → 0 < W n h)
    (hlog : ∀ n h, valid stop N (n+1) h → stop (n+1) h = false →
      ∀ x, Real.log (W n (x::h) / W (n+1) h) ≤ D n h x)
    (hlocal : ∀ n h, valid stop N (n+1) h → stop (n+1) h = false →
       (∑ x : X, exp (D n h x)) ≤ exp (e n)) :
    oneStep stop N W e := by
  intro n h hv hs
  have h0 := hW _ _ hv
  calc
    _ ≤ ∑ x : X, W (n+1) h * exp (D n h x) := by
      refine Finset.sum_le_sum fun x _ => ?_
      have hc := hW _ _ (child hv hs x)
      have hl := Real.exp_le_exp_of_le (hlog n h hv hs x)
      rw [Real.exp_log (div_pos hc h0)] at hl
      rw [mul_comm]
      exact (div_le_iff₀ h0).mp hl
    _ ≤ _ := by
      rw [← Finset.mul_sum]
      exact mul_le_mul_of_nonneg_left (hlocal n h hv hs) h0.le


/-- The stopped comparison from the one-step inequality. A positive
    normalized family of weights on an arbitrary index type suffices, so
    finite lists and arbitrary countable lists use the same theorem.
    The summable error and the conditional estimates are the analytic inputs.
    The upper bound on the potential is required only at reached leaves. -/
theorem countable_miss
    {N : ℕ} {stop : ℕ → List X → Bool} {w : Θ → ℝ} {a : ℝ}
    {F : ℕ → List X → Θ → ℝ} {ell : Θ → X → ℝ} {I : Θ → ℝ}
    {A : ℕ → List X → ℝ} {e : ℕ → ℝ} {C : ℝ}
    (hw : ∀ t, 0 < w t) (hwSum : HasSum w 1) (ha : 0 < a)
    (he : ∀ n, 0 ≤ e n) (hs : Summable e)
    (step : oneStep stop N (weight w a (potential F ell N)) e)
    (hG : ∀ n h, valid stop N n h → terminal stop n h →
      ∃ K : ℝ, ∀ t, potential F ell N n h t ≤ K)
    (θ : Θ) (hC : 0 ≤ C)
    (edge : ∀ n h, valid stop N n h → terminal stop n h →
      A n h ≤ C * exp (-(n:ℝ)*I θ + F n h θ)) :
    miss stop (law ell I θ) A N [] ≤
      (C * exp (∑' j, e j)) * w θ ^ (-(a⁻¹)) * exp (-(N:ℝ)*I θ + F N [] θ) := by
  let G := potential F ell N
  let W := weight w a G
  let D := exp (-(N:ℝ)*I θ + F N [] θ)
  let B := C * D * w θ ^ (-(a⁻¹))
  let f := fun (n : ℕ) (h : List X) => reach (law ell I θ) h * A n h
  have hW : ∀ n h, 0 ≤ W n h := weight_nonneg hw a G
  have hroot : W N [] = 1 :=
    weight_root hwSum (fun t => by simp [G, potential])
  have hD : 0 < D := Real.exp_pos _
  have hB : 0 ≤ B := mul_nonneg (mul_nonneg hC hD.le)
    (Real.rpow_nonneg (hw θ).le _)
  have leaf : ∀ n h, valid stop N n h → terminal stop n h → f n h ≤ B * W n h := by
    intro n h hv ht
    have hr : 0 ≤ reach (law ell I θ) h := by rw [likelihood]; exact (Real.exp_pos _).le
    have ht' : exp (G n h θ) ≤ w θ ^ (-(a⁻¹)) * W n h :=
      recover hw hwSum ha (hG n h hv ht) θ
    calc
      f n h ≤ reach (law ell I θ) h * (C * exp (-(n:ℝ)*I θ + F n h θ)) :=
        mul_le_mul_of_nonneg_left (edge n h hv ht) hr
      _ = C * (reach (law ell I θ) h * exp (-(n:ℝ)*I θ + F n h θ)) := by ring
      _ = C * D * exp (G n h θ) := by
        rw [prefix_identity ell I F h hv.1 θ, ← mul_assoc]
      _ ≤ C * D * (w θ ^ (-(a⁻¹)) * W n h) :=
        mul_le_mul_of_nonneg_left ht' (mul_nonneg hC hD.le)
      _ = B * W n h := by rw [← mul_assoc]
  have htree := tree_comparison hW he hB step leaf N [] (by simp [valid, prior])
  have his := miss_is_stopped_sum stop (law ell I θ) A N []
  have hreach : reach (law ell I θ) [] = 1 := rfl
  rw [hreach, one_mul] at his
  rw [his]
  rw [hroot, mul_one] at htree
  calc
    stoppedSum stop f N [] ≤ B * exp (∑ j ∈ Finset.range N, e j) := htree
    _ ≤ B * exp (∑' j, e j) := mul_le_mul_of_nonneg_left
      (Real.exp_le_exp_of_le (hs.sum_le_tsum _ fun j _ => he j)) hB
    _ = _ := by dsimp [B, D]; ring

end StrategicRisk.Mixture

namespace StrategicRisk.Mixture

/-- The common exponential factor cancels from log loss. Here D is the
    terminal exponent and c is the law-specific lower comparison constant. -/
theorem bounded_log_loss {m V D U c : ℝ} (hc : 0 < c) (hU : 0 ≤ U)
    (hopt : c * exp D ≤ V) (hfeas : V ≤ m) (hmiss : m ≤ U * exp D) :
    0 ≤ Real.log (m / V) ∧ Real.log (m / V) ≤ Real.log (U / c) := by
  have hV := (mul_pos hc (Real.exp_pos D)).trans_le hopt
  have hm := hV.trans_le hfeas
  have hratio : m / V ≤ U / c := by
    rw [div_le_div_iff₀ hV hc]
    calc
      m * c ≤ U * exp D * c := mul_le_mul_of_nonneg_right hmiss hc.le
      _ = U * (c * exp D) := by ring
      _ ≤ U * V := mul_le_mul_of_nonneg_left hopt hU
  exact ⟨Real.log_nonneg ((one_le_div hV).mpr hfeas),
    Real.log_le_log (div_pos hm hV) hratio⟩

end StrategicRisk.Mixture

#print axioms StrategicRisk.Mixture.miss_is_stopped_sum
#print axioms StrategicRisk.Mixture.stopped_mass
#print axioms StrategicRisk.Mixture.recover
#print axioms StrategicRisk.Mixture.prefix_identity
#print axioms StrategicRisk.Mixture.countable_miss

#print axioms StrategicRisk.Mixture.bounded_potential
#print axioms StrategicRisk.Mixture.weight_pos
#print axioms StrategicRisk.Mixture.step_of_log
#print axioms StrategicRisk.Mixture.bounded_log_loss
