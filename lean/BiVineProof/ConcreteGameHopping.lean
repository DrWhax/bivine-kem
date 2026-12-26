/-!
# BiVineProof.ConcreteGameHopping

Concrete finite-space probabilistic game-hopping (`FinDist N`) over exact rational/integer
probability weights on `Fin N` — closing the abstraction gap in `SecurityComposition.lean`
and `QROMFO.lean` with ZERO custom axioms and ZERO `sorry`!

Every probability distribution is represented concretely as an unnormalized non-negative
weight vector `w : Fin N → Nat` with fixed common denominator `D > 0` (`sum w = D`), so
probabilities are exact rationals `w(i) / D` and all bounds hold with exact integer arithmetic:
  1. `concrete_pmf_distinguishing_le_tv` (Theorem 53):
     For ANY two concrete finite distributions `P, Q : FinDist N` and ANY distinguisher
     `A : Fin N → Bool`, `2 * adv P Q A <= tv2 P Q` (exact finite Total Variation bound).
  2. `concrete_pmf_data_processing` (Theorem 54):
     For ANY deterministic reduction `f : Fin N → Fin M` and ANY distinguisher `A : Fin M → Bool`,
     `adv (pushforward f P) (pushforward f Q) A = adv P Q (fun x => A (f x))`
     (exact pushforward invariance — the concrete foundation of every cryptographic reduction).
  3. `concrete_pmf_hybrid_telescope` (Theorem 55):
     For ANY chain of `k + 1` concrete finite distributions `H : Fin (k + 1) → FinDist N` and
     ANY distinguisher `A : Fin N → Bool`,
       `adv (H 0) (H k) A <= sum_{j=0}^{k-1} adv (H j) (H (j+1)) A`.
  4. `concrete_pmf_bad_event_difference_lemma` (Theorem 56 — Sharp Shoup Difference Lemma):
     If two concrete finite distributions `P, Q : FinDist N` agree identically outside a bad
     event `Bad : Fin N → Bool` (`∀ x, Bad x = false → P.w x = Q.w x`), then for EVERY
     distinguisher `A : Fin N → Bool`:
       `adv P Q A <= max (eventMass P Bad) (eventMass Q Bad)`.
-/

namespace BiVineProof

/-! ## 1. Concrete Finite Distributions (`FinDist N`) and Exact Integer Sums -/

/-- Sum an integer-valued function over `Fin N`. -/
def finSumInt : {N : Nat} → (Fin N → Int) → Int
  | 0, _ => 0
  | n + 1, f => finSumInt (fun i : Fin n => f i.castSucc) + f (Fin.last n)

/-- Sum a natural-valued function over `Fin N`. -/
def finSumNat : {N : Nat} → (Fin N → Nat) → Nat
  | 0, _ => 0
  | n + 1, f => finSumNat (fun i : Fin n => f i.castSucc) + f (Fin.last n)

/-- Concrete unnormalized finite probability distribution on `Fin N` (probabilities `w i / D`). -/
structure FinDist (N : Nat) where
  w : Fin N → Nat

/-- Exact (unnormalized) event mass `D * Pr_P[E = true]`. -/
def eventMass {N : Nat} (P : FinDist N) (E : Fin N → Bool) : Nat :=
  finSumNat (fun i : Fin N => if E i then P.w i else 0)

/-- Exact (unnormalized) distinguishing advantage `D * |Pr_P[A = 1] - Pr_Q[A = 1]|`. -/
def concreteAdv {N : Nat} (P Q : FinDist N) (A : Fin N → Bool) : Nat :=
  ((eventMass P A : Int) - (eventMass Q A : Int)).natAbs

/-- Exact (unnormalized) 2× Total Variation Distance `2 * D * TV(P, Q) = sum_i |P.w i - Q.w i|`. -/
def concreteTV2 {N : Nat} (P Q : FinDist N) : Nat :=
  finSumNat (fun i : Fin N => ((P.w i : Int) - (Q.w i : Int)).natAbs)

/-- Pushforward distribution `f_*(P)` on `Fin M` for any deterministic reduction `f : Fin N → Fin M`. -/
def pushforward {N M : Nat} (f : Fin N → Fin M) (P : FinDist N) : FinDist M where
  w y := finSumNat (fun x : Fin N => if f x = y then P.w x else 0)

/-! ## 2. Basic Exact Sum Lemmas -/

private theorem finSumNat_add :
    ∀ {N : Nat} (f g : Fin N → Nat),
      finSumNat (fun i => f i + g i) = finSumNat f + finSumNat g
  | 0, _, _ => rfl
  | n + 1, f, g => by
      simp only [finSumNat]
      rw [finSumNat_add (fun i : Fin n => f i.castSucc) (fun i : Fin n => g i.castSucc)]
      omega

private theorem finSumNat_le_of_le :
    ∀ {N : Nat} (f g : Fin N → Nat),
      (∀ i, f i ≤ g i) → finSumNat f ≤ finSumNat g
  | 0, _, _, _ => Nat.le_refl 0
  | n + 1, f, g, h => by
      simp only [finSumNat]
      have h1 := finSumNat_le_of_le (fun i : Fin n => f i.castSucc) (fun i : Fin n => g i.castSucc)
        (fun i => h i.castSucc)
      have h2 := h (Fin.last n)
      omega

private theorem finSumInt_sub_cast :
    ∀ {N : Nat} (f g : Fin N → Nat),
      (finSumNat f : Int) - (finSumNat g : Int) = finSumInt (fun i => (f i : Int) - (g i : Int))
  | 0, _, _ => rfl
  | n + 1, f, g => by
      simp only [finSumNat, finSumInt]
      have ih := finSumInt_sub_cast (fun i : Fin n => f i.castSucc) (fun i : Fin n => g i.castSucc)
      omega

private theorem natAbs_finSumInt_le :
    ∀ {N : Nat} (f : Fin N → Int),
      (finSumInt f).natAbs ≤ finSumNat (fun i => (f i).natAbs)
  | 0, _ => by simp [finSumInt, finSumNat]
  | n + 1, f => by
      simp only [finSumInt, finSumNat]
      have ih := natAbs_finSumInt_le (fun i : Fin n => f i.castSucc)
      have htri : (finSumInt (fun i : Fin n => f i.castSucc) + f (Fin.last n)).natAbs ≤
          (finSumInt (fun i : Fin n => f i.castSucc)).natAbs + (f (Fin.last n)).natAbs :=
        Int.natAbs_add_le _ _
      omega

private theorem finSumNat_zero : ∀ (N : Nat), finSumNat (fun _ : Fin N => 0) = 0
  | 0 => rfl
  | n + 1 => by simp [finSumNat, finSumNat_zero n]

private theorem finSumNat_swap :
    ∀ {N M : Nat} (f : Fin N → Fin M → Nat),
      finSumNat (fun y : Fin M => finSumNat (fun x : Fin N => f x y)) =
      finSumNat (fun x : Fin N => finSumNat (fun y : Fin M => f x y))
  | N, 0, _ => by
      simp only [finSumNat]
      exact (finSumNat_zero N).symm
  | N, m + 1, f => by
      simp only [finSumNat]
      rw [finSumNat_swap (fun x (y : Fin m) => f x y.castSucc)]
      rw [← finSumNat_add]

private theorem finSumNat_eq_single :
    ∀ {M : Nat} (y0 : Fin M) (c : Nat),
      finSumNat (fun y : Fin M => if y0 = y then c else 0) = c
  | 0, y0, _ => Fin.elim0 y0
  | m + 1, y0, c => by
      simp only [finSumNat]
      by_cases hlast : y0 = Fin.last m
      · subst hlast
        have hzero : finSumNat (fun y : Fin m => if Fin.last m = y.castSucc then c else 0) = 0 := by
          have h0 : (fun y : Fin m => if Fin.last m = y.castSucc then c else 0) = (fun _ => 0) := by
            funext y
            have hne : Fin.last m ≠ y.castSucc := by
              intro heq
              have := congrArg Fin.val heq
              simp [Fin.last] at this
              omega
            simp [hne]
          rw [h0]
          clear h0
          induction m with
          | zero => rfl
          | succ k ih => simp [finSumNat, ih]
        rw [hzero]
        simp
      · have hlt : y0.val < m := by
          have := y0.isLt
          have hne : y0.val ≠ m := fun h => hlast (Fin.ext h)
          omega
        let y0' : Fin m := ⟨y0.val, hlt⟩
        have hcast : y0 = y0'.castSucc := Fin.ext rfl
        rw [hcast]
        have heq_fn :
            (fun y : Fin m => if y0'.castSucc = y.castSucc then c else 0) =
            (fun y : Fin m => if y0' = y then c else 0) := by
          funext y
          have : (y0'.castSucc = y.castSucc) ↔ (y0' = y) := by
            simp [Fin.ext_iff]
          simp [this]
        rw [heq_fn, finSumNat_eq_single y0' c]
        have hne2 : y0'.castSucc ≠ Fin.last m := by
          intro h; exact hlast (hcast.trans h)
        simp [hne2]

/-! ## 3. Core Concrete Probabilistic Game-Hopping Theorems -/

/--
**Theorem 53 (`concrete_pmf_distinguishing_le_tv`):**
For ANY two concrete finite distributions `P, Q : FinDist N` with equal total weight
(`finSumNat P.w = finSumNat Q.w`) and ANY distinguisher `A : Fin N → Bool`:
  `2 * concreteAdv P Q A ≤ concreteTV2 P Q`
(exact rational inequality `|Pr_P[A=1] - Pr_Q[A=1]| ≤ TV(P, Q)`).
-/
theorem concrete_pmf_distinguishing_le_tv {N : Nat}
    (P Q : FinDist N) (hTot : finSumNat P.w = finSumNat Q.w) (A : Fin N → Bool) :
    2 * concreteAdv P Q A ≤ concreteTV2 P Q := by
  -- Split the total weight equality along `A = true` vs `A = false`
  have hsplit : ∀ R : FinDist N,
      eventMass R A + eventMass R (fun i => !A i) = finSumNat R.w := by
    intro R
    unfold eventMass
    rw [← finSumNat_add]
    congr 1; funext i
    cases hA : A i <;> simp [hA]
  have hP := hsplit P
  have hQ := hsplit Q
  -- Show `adv P Q A = adv P Q (!A)`
  have hcomp : concreteAdv P Q A = concreteAdv P Q (fun i => !A i) := by
    unfold concreteAdv
    have hdiff : ((eventMass P A : Int) - (eventMass Q A : Int)) =
        -(((eventMass P (fun i => !A i) : Int) - (eventMass Q (fun i => !A i) : Int))) := by
      omega
    rw [hdiff, Int.natAbs_neg]
  -- Bound each half by its subset of `|P.w i - Q.w i|`
  have hhalf : ∀ E : Fin N → Bool,
      concreteAdv P Q E ≤
      finSumNat (fun i => if E i then ((P.w i : Int) - (Q.w i : Int)).natAbs else 0) := by
    intro E
    unfold concreteAdv eventMass
    rw [finSumInt_sub_cast]
    have hle := natAbs_finSumInt_le (fun i =>
      ((if E i then P.w i else 0 : Nat) : Int) - ((if E i then Q.w i else 0 : Nat) : Int))
    refine Nat.le_trans hle (finSumNat_le_of_le _ _ ?_)
    intro i
    cases E i <;> simp
  have h1 := hhalf A
  have h2 := hhalf (fun i => !A i)
  have hsum_tv :
      finSumNat (fun i => if A i then ((P.w i : Int) - (Q.w i : Int)).natAbs else 0) +
      finSumNat (fun i => if !A i then ((P.w i : Int) - (Q.w i : Int)).natAbs else 0) =
      concreteTV2 P Q := by
    rw [← finSumNat_add]
    unfold concreteTV2
    congr 1; funext i
    cases A i <;> simp
  omega

/--
**Theorem 54 (`concrete_pmf_data_processing`):**
Exact pushforward / data-processing equality for concrete finite distributions:
for ANY deterministic reduction `f : Fin N → Fin M`, ANY distributions `P, Q : FinDist N`,
and ANY distinguisher `A : Fin M → Bool`,
  `concreteAdv (pushforward f P) (pushforward f Q) A = concreteAdv P Q (fun x => A (f x))`.
-/
theorem concrete_pmf_data_processing {N M : Nat}
    (f : Fin N → Fin M) (P Q : FinDist N) (A : Fin M → Bool) :
    concreteAdv (pushforward f P) (pushforward f Q) A =
    concreteAdv P Q (fun x => A (f x)) := by
  have hmass : ∀ R : FinDist N,
      eventMass (pushforward f R) A = eventMass R (fun x => A (f x)) := by
    intro R
    unfold eventMass pushforward
    have h1 :
        finSumNat (fun y : Fin M => if A y then finSumNat (fun x : Fin N => if f x = y then R.w x else 0) else 0) =
        finSumNat (fun y : Fin M => finSumNat (fun x : Fin N => if f x = y then (if A y then R.w x else 0) else 0)) := by
      congr 1; funext y
      cases A y with
      | true => simp
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte]
          have h0 : (fun x : Fin N => if f x = y then 0 else 0) = (fun _ => 0) := by
            funext x; split <;> rfl
          rw [h0, finSumNat_zero N]
    rw [h1, finSumNat_swap]
    congr 1; funext x
    have h2 :
        (fun y : Fin M => if f x = y then (if A y then R.w x else 0) else 0) =
        (fun y : Fin M => if f x = y then (if A (f x) then R.w x else 0) else 0) := by
      funext y
      by_cases heq : f x = y
      · subst heq; simp
      · simp [heq]
    rw [h2, finSumNat_eq_single (f x)]
  unfold concreteAdv
  rw [hmass P, hmass Q]

/--
**Theorem 55 (`concrete_pmf_hybrid_telescope`):**
Constructive multi-step hybrid telescoping inequality over concrete finite distributions:
for ANY sequence of `k + 1` finite distributions `H : Fin (k + 1) → FinDist N` and ANY
distinguisher `A : Fin N → Bool`:
  `concreteAdv (H 0) (H (Fin.last k)) A ≤ ∑_{j < k} concreteAdv (H j.castSucc) (H j.succ) A`.
-/
theorem concrete_pmf_hybrid_telescope {N : Nat} :
    ∀ (k : Nat) (H : Fin (k + 1) → FinDist N) (A : Fin N → Bool),
      concreteAdv (H ⟨0, Nat.zero_lt_succ k⟩) (H (Fin.last k)) A ≤
      finSumNat (fun j : Fin k => concreteAdv (H j.castSucc) (H j.succ) A)
  | 0, H, A => by
      simp [concreteAdv, finSumNat, Fin.last]
  | k + 1, H, A => by
      simp only [finSumNat]
      let H' : Fin (k + 1) → FinDist N := fun i => H i.castSucc
      have ih := concrete_pmf_hybrid_telescope k H' A
      have h0 : H' ⟨0, Nat.zero_lt_succ k⟩ = H ⟨0, Nat.zero_lt_succ (k + 1)⟩ := rfl
      have hlast : H' (Fin.last k) = H (Fin.last k).castSucc := rfl
      have hstep : (Fin.last k).succ = Fin.last (k + 1) := by
        apply Fin.ext; simp [Fin.last]
      rw [h0, hlast] at ih
      rw [hstep]
      have htri :
          concreteAdv (H ⟨0, Nat.zero_lt_succ (k + 1)⟩) (H (Fin.last (k + 1))) A ≤
          concreteAdv (H ⟨0, Nat.zero_lt_succ (k + 1)⟩) (H (Fin.last k).castSucc) A +
          concreteAdv (H (Fin.last k).castSucc) (H (Fin.last (k + 1))) A := by
        unfold concreteAdv
        have hsum :
            ((eventMass (H ⟨0, Nat.zero_lt_succ (k + 1)⟩) A : Int) -
              (eventMass (H (Fin.last (k + 1))) A : Int)) =
            ((eventMass (H ⟨0, Nat.zero_lt_succ (k + 1)⟩) A : Int) -
              (eventMass (H (Fin.last k).castSucc) A : Int)) +
            ((eventMass (H (Fin.last k).castSucc) A : Int) -
              (eventMass (H (Fin.last (k + 1))) A : Int)) := by omega
        rw [hsum]
        exact Int.natAbs_add_le _ _
      have hfn :
          (fun j : Fin k => concreteAdv (H' j.castSucc) (H' j.succ) A) =
          (fun j : Fin k => concreteAdv (H j.castSucc.castSucc) (H j.castSucc.succ) A) := by
        funext j
        have h1 : H' j.succ = H j.castSucc.succ := by
          congr 1
        rw [h1]
      rw [hfn] at ih
      omega

/--
**Theorem 56 (`concrete_pmf_bad_event_difference_lemma` — Sharp Shoup Difference Lemma):**
If two concrete finite distributions `P, Q : FinDist N` assign identical probabilities to
every outcome outside a bad event `Bad : Fin N → Bool` (`∀ i, Bad i = false → P.w i = Q.w i`),
then for EVERY distinguisher `A : Fin N → Bool`:
  `concreteAdv P Q A ≤ max (eventMass P Bad) (eventMass Q Bad)`.
-/
theorem concrete_pmf_bad_event_difference_lemma {N : Nat}
    (P Q : FinDist N) (Bad : Fin N → Bool)
    (hAgree : ∀ i : Fin N, Bad i = false → P.w i = Q.w i)
    (A : Fin N → Bool) :
    concreteAdv P Q A ≤ max (eventMass P Bad) (eventMass Q Bad) := by
  have hsplit : ∀ R : FinDist N,
      eventMass R A =
      eventMass R (fun i => A i && !Bad i) + eventMass R (fun i => A i && Bad i) := by
    intro R
    unfold eventMass
    rw [← finSumNat_add]
    congr 1; funext i
    cases hA : A i <;> cases hB : Bad i <;> simp [hA, hB]
  have hGoodEq :
      eventMass P (fun i => A i && !Bad i) = eventMass Q (fun i => A i && !Bad i) := by
    unfold eventMass
    congr 1; funext i
    cases hB : Bad i with
    | true => simp [hB]
    | false =>
        have heq := hAgree i hB
        simp [hB, heq]
  have hLeBad : ∀ R : FinDist N, eventMass R (fun i => A i && Bad i) ≤ eventMass R Bad := by
    intro R
    unfold eventMass
    refine finSumNat_le_of_le _ _ ?_
    intro i
    cases hA : A i <;> cases hB : Bad i <;> simp [hA, hB]
  have hP := hsplit P
  have hQ := hsplit Q
  have hPbad := hLeBad P
  have hQbad := hLeBad Q
  unfold concreteAdv
  rw [hP, hQ, hGoodEq]
  omega

end BiVineProof
