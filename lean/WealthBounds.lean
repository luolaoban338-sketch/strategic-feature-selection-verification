import Cover

/- Finite-real contract for the two directed passes of stream_batch.py.
The elementary roundings may depend on the operation. There is no relative
error hypothesis. Saturation to a nonfinite machine value is outside this
model. Lower and upper screens here refer to one and the same path. -/
noncomputable section
open Set
open Certification.Cover
namespace Certification.WealthBounds

structure Directed where
  dn : ℝ → ℝ
  up : ℝ → ℝ
  lower : ∀ x, dn x ≤ x
  upper : ∀ x, x ≤ up x

variable (D : Directed)

/- Formation of a score enclosure. -/

theorem residual_step {a v b l q h : ℝ} (hv : v ∈ Icc a b) (hq : q ∈ Icc l h) (x : ℝ) :
    v + x*q ∈ Icc (D.dn (a + D.dn (min (x*l) (x*h))))
      (D.up (b + D.up (max (x*l) (x*h)))) := by
  have hy : x*q ∈ Icc (min (x*l) (x*h)) (max (x*l) (x*h)) := by
    rcases le_total 0 x with hx|hx
    · exact ⟨(min_le_left _ _).trans (mul_le_mul_of_nonneg_left hq.1 hx),
        (mul_le_mul_of_nonneg_left hq.2 hx).trans (le_max_right _ _)⟩
    · exact ⟨(min_le_right _ _).trans (mul_le_mul_of_nonpos_left hq.2 hx),
        (mul_le_mul_of_nonpos_left hq.1 hx).trans (le_max_left _ _)⟩
  exact ⟨(D.lower _).trans (add_le_add hv.1 ((D.lower _).trans hy.1)),
    (add_le_add hv.2 (hy.2.trans (D.upper _))).trans (D.upper _)⟩

theorem square_cell {a x b : ℝ} (hx : x ∈ Icc a b) :
    x^2 ∈ Icc (max 0 (D.dn (if a ≤ 0 ∧ 0 ≤ b then 0 else min (a^2) (b^2))))
      (D.up (max (a^2) (b^2))) := by
  obtain ⟨hl,hu⟩ := hx
  constructor
  · refine max_le (sq_nonneg _) ((D.lower _).trans ?_)
    split
    · exact sq_nonneg _
    · next h =>
      by_cases ha : a ≤ 0
      · have hb : b < 0 := lt_of_not_ge (fun hb => h ⟨ha,hb⟩)
        exact (min_le_right _ _).trans (by nlinarith)
      · exact (min_le_left _ _).trans (by nlinarith)
  · refine le_trans ?_ (D.upper _)
    rcases le_total 0 x with h|h
    · exact le_trans (by nlinarith : x^2 ≤ b^2) (le_max_right _ _)
    · exact le_trans (by nlinarith : x^2 ≤ a^2) (le_max_left _ _)

theorem paired_contrast {a x b l y h g γ G : ℝ} (hx : x ∈ Icc a b)
    (hy : y ∈ Icc l h) (hg : γ ∈ Icc g G) (hl : 0 ≤ l) (hp : 0 ≤ γ) :
    x - γ*y ∈ Icc (D.dn (a - D.up (G*h))) (D.up (b - D.dn (g*l))) := by
  have lo := mul_le_mul hg.1 hy.1 hl hp
  have hi := mul_le_mul hg.2 hy.2 (hl.trans hy.1) (hp.trans hg.2)
  exact ⟨(D.lower _).trans (sub_le_sub hx.1 (hi.trans (D.upper _))),
    (sub_le_sub hx.2 ((D.lower _).trans lo)).trans (D.upper _)⟩

theorem neg_div_order {x a b : ℝ} (hx : x ≤ 0) (ha : 0 < a) (hab : a ≤ b) :
    x / a ≤ x / b := by
  have h := div_le_div_of_nonneg_left (neg_nonneg.mpr hx) ha hab
  simpa only [neg_div, neg_le_neg_iff] using h

theorem normalize {l z h a u b : ℝ} (hz : z ∈ Icc l h) (hu : u ∈ Icc a b)
    (ha : 0 < a) (cap : z ≤ u) :
    z/u ∈ Icc (D.dn (l / (if 0 < l then b else a)))
      (min 1 (D.up (h / (if 0 < h then a else b)))) := by
  have hp := ha.trans_le hu.1
  constructor
  · refine (D.lower _).trans (le_trans ?_ (div_le_div_of_nonneg_right hz.1 hp.le))
    split
    · next hl => exact div_le_div_of_nonneg_left hl.le hp hu.2
    · next hl => exact neg_div_order (le_of_not_gt hl) ha hu.1
  · refine le_min ((div_le_one hp).mpr cap)
      ((div_le_div_of_nonneg_right hz.2 hp.le).trans (le_trans ?_ (D.upper _)))
    split
    · next hh => exact div_le_div_of_nonneg_left hh.le ha hu.1
    · next hh => exact neg_div_order (le_of_not_gt hh) hp hu.2

/- Settlement at one step. The neutral branch bypasses both roundings. -/

def grow (mulR amtR : ℝ → ℝ) (raw : Bool) (w p : ℝ) : ℝ :=
  if p = 0 then w else max 0 (amtR (w * amtR (factor raw (mulR p))))

theorem factor_decreasing (raw : Bool) : Antitone (factor raw) := by
  intro x y h
  cases raw
  · exact min_le_min (sub_le_sub_left h _) le_rfl
  · exact sub_le_sub_left h _

theorem factor_pos {p : ℝ} (hp : p ≤ 1) (raw : Bool) : 0 ≤ factor raw p := by
  cases raw
  · exact le_min (sub_nonneg.mpr hp) (by norm_num)
  · exact sub_nonneg.mpr hp

theorem grow_lower {l w p s : ℝ} (hl : 0 ≤ l) (hw : l ≤ w) (hp : p ≤ 1)
    (hs : p ≤ s) (raw : Bool) :
    grow D.up D.dn raw l s ∈ Icc 0 (w * factor raw p) := by
  have h := mul_le_mul_of_nonneg_right hw (factor_pos hp raw)
  unfold grow
  split
  · next he =>
    have q := factor_decreasing raw (hs.trans_eq he)
    have o : factor raw 0 = 1 := by cases raw <;> norm_num [factor]
    rw [o] at q
    exact ⟨hl,(le_mul_of_one_le_right hl q).trans h⟩
  · refine ⟨le_max_left _ _,max_le (mul_nonneg (hl.trans hw) (factor_pos hp raw)) ?_⟩
    exact (D.lower _).trans ((mul_le_mul_of_nonneg_left
      ((D.lower _).trans (factor_decreasing raw (hs.trans (D.upper _)))) hl).trans h)

theorem grow_upper {u w p s : ℝ} (hw : 0 ≤ w) (hu : w ≤ u) (hp : p ≤ 1)
    (hs : s ≤ p) (raw : Bool) :
    w * factor raw p ≤ grow D.dn D.up raw u s := by
  have h := mul_le_mul_of_nonneg_right hu (factor_pos hp raw)
  have hpos := hw.trans hu
  unfold grow
  split
  · next he =>
    have q := factor_decreasing raw (he.symm.le.trans hs)
    have o : factor raw 0 = 1 := by cases raw <;> norm_num [factor]
    rw [o] at q
    exact h.trans (mul_le_of_le_one_right hpos q)
  · exact le_trans (h.trans ((mul_le_mul_of_nonneg_left
      ((factor_decreasing raw ((D.lower _).trans hs)).trans (D.upper _)) hpos).trans
      (D.upper _))) (le_max_right _ _)

/-- Each draw provides intervals for both stake and normalized score.
For two passes on a fixed conservative path, set both score endpoints
to the cell's upper score. For actual cost bounds allow distinct endpoints. -/
theorem prefix_bounds {a s b l z r L W H : ℕ → ℝ} (raw : Bool)
    (ha : ∀ i, 0 ≤ a i) (hs : ∀ i, s i ∈ Icc (a i) (b i))
    (hz : ∀ i, z i ∈ Icc (l i) (r i))
    (cap : ∀ i, s i ≤ 1) (score : ∀ i, z i ≤ 1)
    (initL : L 0 = 1) (initW : W 0 = 1) (initH : H 0 = 1)
    (down : ∀ i, L (i+1) = grow D.up D.dn raw (L i) (high (a i) (b i) (r i)))
    (path : ∀ i, W (i+1) = W i * factor raw (s i*z i))
    (up : ∀ i, H (i+1) = grow D.dn D.up raw (H i) (low (a i) (b i) (l i)))
    (n : ℕ) : 0 ≤ L n ∧ W n ∈ Icc (L n) (H n) := by
  induction n with
  | zero => simp [initL,initW,initH]
  | succ n ih =>
    have hp : s n * z n ≤ 1 :=
      (mul_le_of_le_one_right ((ha n).trans (hs n).1) (score n)).trans (cap n)
    obtain ⟨q,t⟩ := corners (ha n) (hs n) (hz n)
    rw [down,path,up]
    have h := grow_lower D ih.1 ih.2.1 hp t raw
    exact ⟨h.1,h.2,grow_upper D (ih.1.trans ih.2.1) ih.2.2 hp q raw⟩

/- The insertion in _update written as a descending compare/exchange pass.
The final carry is the sole contribution to the tail. Equal entries are
interchangeable. No estimate ever subtracts a large square from a total. -/

def insertTop (x : ℝ) : List ℝ → List ℝ
  | [] => []
  | y :: ys => max x y :: insertTop (min x y) ys

def spill (x : ℝ) : List ℝ → ℝ
  | [] => x
  | y :: ys => spill (min x y) ys

theorem insert_length (x : ℝ) (xs : List ℝ) : (insertTop x xs).length = xs.length := by
  induction xs generalizing x with
  | nil => rfl
  | cons y ys ih => simp [insertTop,ih]

theorem split_perm (x : ℝ) (xs : List ℝ) :
    (insertTop x xs ++ [spill x xs]).Perm (x :: xs) := by
  induction xs generalizing x with
  | nil => exact List.Perm.refl _
  | cons y ys ih =>
    rw [insertTop,List.cons_append,spill]
    apply (List.Perm.cons (max x y) (ih (min x y))).trans
    rcases le_total x y with h|h
    · rw [max_eq_right h,min_eq_left h]
      exact List.Perm.swap _ _ _
    · rw [max_eq_left h,min_eq_right h]

theorem split_sorted (x : ℝ) {xs : List ℝ} (hs : xs.Pairwise (· ≥ ·)) :
    (insertTop x xs ++ [spill x xs]).Pairwise (· ≥ ·) := by
  induction xs generalizing x with
  | nil => simp [insertTop,spill]
  | cons y ys ih =>
    obtain ⟨first,rest⟩ := List.pairwise_cons.mp hs
    rw [insertTop,List.cons_append,spill]
    refine List.pairwise_cons.mpr ⟨?_,ih (min x y) rest⟩
    intro z hz
    rcases List.mem_cons.mp ((split_perm _ _).mem_iff.mp hz) with he|he
    · exact he.le.trans ((min_le_left _ _).trans (le_max_left _ _))
    · exact (first z he).trans (le_max_right _ _)

theorem retained_floor {xs : List ℝ} {a : ℝ} (x : ℝ)
    (h : ∀ y ∈ xs, a ≤ y) : ∀ y ∈ insertTop x xs, a ≤ y := by
  induction xs generalizing x with
  | nil => simp [insertTop]
  | cons y ys ih =>
    rw [insertTop]
    intro z hz
    rcases List.mem_cons.mp hz with h'|h'
    · rw [h']
      exact (h y List.mem_cons_self).trans (le_max_right _ _)
    · exact ih (min x y) (fun z hz => h z (List.mem_cons_of_mem y hz)) z h'

/-- One update preserves both the order of the retained entries and
their dominance over every value ever sent to the tail. -/
theorem top_invariant {xs ys : List ℝ} (hs : xs.Pairwise (· ≥ ·))
    (h : ∀ z ∈ ys, ∀ y ∈ xs, z ≤ y) (x : ℝ) :
    (insertTop x xs).Pairwise (· ≥ ·) ∧
    ∀ z ∈ spill x xs :: ys, ∀ y ∈ insertTop x xs, z ≤ y := by
  obtain ⟨head,_,tail⟩ := List.pairwise_append.mp (split_sorted x hs)
  refine ⟨head,?_⟩
  intro z hz y hy
  rcases List.mem_cons.mp hz with he|he
  · rw [he]
    exact tail y hy _ List.mem_cons_self
  · exact retained_floor x (h z he) y hy

theorem mass_split (x t : ℝ) (xs : List ℝ) :
    (insertTop x xs).sum + (t + spill x xs) = xs.sum + t + x := by
  have h := (split_perm x xs).sum_eq
  rw [List.sum_append,List.sum_singleton,List.sum_cons] at h
  linarith

def LeSlots := List.Forall₂ ((· ≤ ·) : ℝ → ℝ → Prop)

theorem split_mono {xs ys : List ℝ} {x y : ℝ} (he : x ≤ y) (hs : LeSlots xs ys) :
    LeSlots (insertTop x xs) (insertTop y ys) ∧ spill x xs ≤ spill y ys := by
  unfold LeSlots at *
  induction hs generalizing x y with
  | nil => exact ⟨List.Forall₂.nil,he⟩
  | cons h _ ih =>
    obtain ⟨a,b⟩ := ih (min_le_min he h)
    exact ⟨List.Forall₂.cons (max_le_max he h) a,b⟩

theorem drop_mono {xs ys : List ℝ} (hs : LeSlots xs ys) (j : ℕ) :
    LeSlots (xs.drop j) (ys.drop j) := by
  unfold LeSlots at *
  induction hs generalizing j with
  | nil => simp
  | cons h t ih =>
    cases j with
    | zero => exact List.Forall₂.cons h t
    | succ k => exact ih k

def acc (r : ℝ → ℝ) (t x : ℝ) := if 0 < x then max 0 (r (t+x)) else t

theorem acc_lower {l t x a : ℝ} (ht : l ≤ t) (hp : 0 ≤ t) (hx : 0 ≤ x) (ha : a ≤ x) :
    acc D.dn l a ≤ t+x := by
  unfold acc
  split
  · exact max_le (add_nonneg hp hx) ((D.lower _).trans (add_le_add ht ha))
  · exact ht.trans (le_add_of_nonneg_right hx)

theorem acc_upper {u t x b : ℝ} (ht : t ≤ u) (hb : x ≤ b) :
    t+x ≤ acc D.up u b := by
  unfold acc
  split
  · exact ((add_le_add ht hb).trans (D.upper _)).trans (le_max_right _ _)
  · next e => exact (add_le_of_nonpos_right (hb.trans (le_of_not_gt e))).trans ht

theorem positive_split {xs : List ℝ} {x : ℝ} (hx : 0 ≤ x)
    (hn : ∀ y ∈ xs, 0 ≤ y) :
    (∀ z ∈ insertTop x xs, 0 ≤ z) ∧ 0 ≤ spill x xs := by
  refine ⟨retained_floor x hn,?_⟩
  have hm : spill x xs ∈ x :: xs :=
    (split_perm x xs).mem_iff.mp (List.mem_append_right _ List.mem_cons_self)
  rcases List.mem_cons.mp hm with e|e
  · exact hx.trans_eq e.symm
  · exact hn _ e

structure Band where
  slots : List ℝ
  tail : ℝ

def Band.insert (b : Band) (r : ℝ → ℝ) (x : ℝ) : Band :=
  ⟨insertTop x b.slots,acc r b.tail (spill x b.slots)⟩

def Band.exact (b : Band) (x : ℝ) : Band :=
  ⟨insertTop x b.slots,b.tail + spill x b.slots⟩

def Band.le (a b : Band) := LeSlots a.slots b.slots ∧ a.tail ≤ b.tail

def Band.nonneg (b : Band) := (∀ y ∈ b.slots, 0 ≤ y) ∧ 0 ≤ b.tail

theorem directed_update {l t u : Band} {a x b : ℝ} (hl : l.le t) (hu : t.le u)
    (ht : t.nonneg) (hx : 0 ≤ x) (ha : a ≤ x) (hb : x ≤ b) :
    (l.insert D.dn a).le (t.exact x) ∧
    (t.exact x).le (u.insert D.up b) ∧ (t.exact x).nonneg := by
  obtain ⟨p,q⟩ := positive_split hx ht.1
  obtain ⟨f,g⟩ := split_mono ha hl.1
  obtain ⟨k,j⟩ := split_mono hb hu.1
  exact ⟨⟨f,acc_lower D hl.2 ht.2 q g⟩,⟨k,acc_upper D hu.2 j⟩,p,add_nonneg ht.2 q⟩

/- _stake folds the suffix from the smallest retained entry towards the
largest. This part proves the residual bound for every discarded count. -/
def rebuild (r : ℝ → ℝ) (t : ℝ) : List ℝ → ℝ
  | [] => t
  | y :: ys => acc r (rebuild r t ys) y

theorem rebuild_lower {xs ys : List ℝ} {l t : ℝ} (hs : LeSlots xs ys)
    (ht : l ≤ t) (hp : 0 ≤ t) (hn : ∀ y ∈ ys, 0 ≤ y) :
    rebuild D.dn l xs ≤ t + ys.sum := by
  unfold LeSlots at hs
  induction hs with
  | nil => simp [rebuild,ht]
  | @cons a b xs ys h _ ih =>
    have h' : ∀ y ∈ ys, 0 ≤ y := fun y hy => hn y (List.mem_cons_of_mem b hy)
    rw [rebuild,List.sum_cons,← add_assoc,add_right_comm]
    exact acc_lower D (ih h') (add_nonneg hp (List.sum_nonneg h')) (hn _ List.mem_cons_self) h

theorem rebuild_upper {xs ys : List ℝ} {t u : ℝ} (hs : LeSlots xs ys)
    (ht : t ≤ u) : t + xs.sum ≤ rebuild D.up u ys := by
  unfold LeSlots at hs
  induction hs with
  | nil => simp [rebuild,ht]
  | cons h _ ih =>
    rw [rebuild,List.sum_cons,← add_assoc,add_right_comm]
    exact acc_upper D ih h

theorem residual_bounds {l t u : Band} (hl : l.le t) (hu : t.le u)
    (ht : t.nonneg) (j : ℕ) :
    t.tail + (t.slots.drop j).sum ∈ Icc
      (rebuild D.dn l.tail (l.slots.drop j)) (rebuild D.up u.tail (u.slots.drop j)) :=
  ⟨rebuild_lower D (drop_mono hl.1 j) hl.2 ht.2 (fun y hy => ht.1 y (List.mem_of_mem_drop hy)),
   rebuild_upper D (drop_mono hu.1 j) hu.2⟩

/- The stake calculation uses p = stake² and a list of score squares.
Zero padding fills unused slots. The tail need not be sorted. -/
def clippedMass (p : ℝ) : List ℝ → ℝ
  | [] => 0
  | x :: xs => min (p*x) 1 + clippedMass p xs

theorem clippedMass_linear (p : ℝ) (xs : List ℝ) (h : ∀ y ∈ xs, p*y ≤ 1) :
    clippedMass p xs = p * xs.sum := by
  induction xs with
  | nil => simp [clippedMass]
  | cons x xs ih =>
    rw [clippedMass,min_eq_left (h x List.mem_cons_self),
      ih (fun y hy => h y (List.mem_cons_of_mem x hy)),List.sum_cons,mul_add]

theorem clippedMass_le (p : ℝ) (xs : List ℝ) :
    clippedMass p xs ≤ p * xs.sum := by
  induction xs with
  | nil => simp [clippedMass]
  | cons x xs ih =>
    rw [clippedMass,List.sum_cons,mul_add]
    exact add_le_add (min_le_left _ _) ih

theorem clippedMass_nonneg {p : ℝ} (hp : 0 ≤ p) {xs : List ℝ}
    (hn : ∀ y ∈ xs, 0 ≤ y) : 0 ≤ clippedMass p xs := by
  induction xs with
  | nil => exact le_rfl
  | cons x xs ih =>
    exact add_nonneg (le_min (mul_nonneg hp (hn x List.mem_cons_self)) zero_le_one)
      (ih (fun y hy => hn y (List.mem_cons_of_mem x hy)))

theorem discard_bound (p : ℝ) (xs ys : List ℝ) {j : ℕ} (hj : j ≤ xs.length) :
    clippedMass p (xs ++ ys) ≤ (j : ℝ) + p * (ys.sum + (xs.drop j).sum) := by
  induction j generalizing xs with
  | zero =>
    simpa [List.sum_append,add_comm] using clippedMass_le p (xs ++ ys)
  | succ j ih =>
    cases xs with
    | nil => simp at hj
    | cons x xs =>
      have h := ih xs (Nat.le_of_succ_le_succ hj)
      rw [List.cons_append,clippedMass,List.drop_succ_cons,Nat.cast_succ]
      linarith [min_le_right (p*x) 1]

/-- Exact characterization of accepted stakes. Only the top K squares
and one scalar tail are needed when K strictly exceeds the radius. -/
theorem residual_characterization {p R : ℝ} {xs ys : List ℝ}
    (hp : 0 ≤ p) (hs : xs.Pairwise (· ≥ ·))
    (hd : ∀ z ∈ ys, ∀ y ∈ xs, z ≤ y) (hn : ∀ y ∈ xs ++ ys, 0 ≤ y)
    (hk : R < xs.length) :
    clippedMass p (xs ++ ys) ≤ R ↔
    ∃ j : ℕ, j < xs.length ∧ (j : ℝ) + p * (ys.sum + (xs.drop j).sum) ≤ R := by
  constructor
  · induction xs generalizing R with
    | nil =>
      intro h
      have hz := clippedMass_nonneg hp hn
      simp only [List.length_nil,Nat.cast_zero] at hk
      exact False.elim ((not_lt.mpr (hz.trans h)) hk)
    | cons x xs ih =>
      intro h
      obtain ⟨first,rest⟩ := List.pairwise_cons.mp hs
      by_cases hx : p*x ≤ 1
      · have he : ∀ y ∈ (x::xs) ++ ys, p*y ≤ 1 := by
          intro y hy
          refine (mul_le_mul_of_nonneg_left ?_ hp).trans hx
          rcases List.mem_append.mp hy with hy|hy
          · rcases List.mem_cons.mp hy with rfl|hy
            · exact le_rfl
            · exact first y hy
          · exact hd y hy x List.mem_cons_self
        rw [clippedMass_linear p _ he,List.sum_append] at h
        refine ⟨0,Nat.zero_lt_succ _,?_⟩
        rw [Nat.cast_zero,zero_add,List.drop_zero,add_comm ys.sum]
        exact h
      · rw [List.cons_append,clippedMass,min_eq_right (le_of_not_ge hx)] at h
        rw [List.length_cons,Nat.cast_succ] at hk
        have h0 : ∀ y ∈ xs ++ ys, 0 ≤ y :=
          fun y hy => hn y (List.mem_cons_of_mem x hy)
        obtain ⟨j,hj,hq⟩ := ih (R:=R-1) rest
          (fun z hz y hy => hd z hz y (List.mem_cons_of_mem x hy)) h0 (by linarith) (by linarith)
        refine ⟨j+1,Nat.succ_lt_succ hj,?_⟩
        rw [Nat.cast_succ,List.drop_succ_cons]
        linarith
  · rintro ⟨j,hj,h⟩
    exact (discard_bound p xs ys hj.le).trans h

theorem zero_residual {R t : ℝ} (j : ℕ) (hj : (j : ℝ) ≤ R) (ht : t = 0) (p : ℝ) :
    (j : ℝ) + p*t ≤ R := by simpa [ht] using hj

theorem positive_residual {p R t : ℝ} (j : ℕ) (ht : 0 < t) :
    (j : ℝ) + p*t ≤ R ↔ p ≤ (R-j)/t := by
  rw [le_div_iff₀ ht]
  constructor <;> intro h <;> linarith

theorem ratio_bounds {a t b l R h : ℝ} (j : ℕ) (ht : t ∈ Icc a b)
    (ha : 0 < a) (hr : R ∈ Icc l h) (hj : (j : ℝ) ≤ R) :
    (R-j)/t ∈ Icc (D.dn (D.dn (l-j)/b)) (D.up (D.up (h-j)/a)) := by
  have hp := ha.trans_le ht.1
  have hn := sub_nonneg.mpr hj
  constructor
  · refine (D.lower _).trans (le_trans ?_ (div_le_div_of_nonneg_left hn hp ht.2))
    exact div_le_div_of_nonneg_right ((D.lower _).trans (sub_le_sub_right hr.1 _))
      (hp.le.trans ht.2)
  · exact (div_le_div_of_nonneg_left hn ha ht.1).trans
      ((div_le_div_of_nonneg_right ((sub_le_sub_right hr.2 _).trans (D.upper _)) ha.le).trans
        (D.upper _))

theorem stake_bounds {a t b l c h : ℝ} (ht : t ∈ Icc a b)
    (hc : c ∈ Icc l h) :
    min c (Real.sqrt t) ∈ Icc (min l (max 0 (D.dn (Real.sqrt a))))
      (min h (max 0 (D.up (Real.sqrt b)))) :=
  ⟨min_le_min hc.1 (max_le (Real.sqrt_nonneg _) ((D.lower _).trans (Real.sqrt_le_sqrt ht.1))),
   min_le_min hc.2 (((Real.sqrt_le_sqrt ht.2).trans (D.upper _)).trans (le_max_right _ _))⟩

end Certification.WealthBounds
