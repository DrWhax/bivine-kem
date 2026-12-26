import BiVineProof.MatrixAlg

/-!
# BiVineProof.CTGJCorrectness

Machine-checked correctness proofs for the branchless constant-time Gauss–Jordan
algorithms implemented in `crates/bivine-kem/src/linalg.rs` (`ct_right_nullspace_fixed`
and `ct_solve_unique`), over any commutative ring with invertibility (field):

  1. `row_elim_preserves_kernel`: Subtracting `factor * row_p` from every row `i ≠ p`
     preserves the exact right nullspace `{ x : A * x = 0 }`.
  2. `row_swap_preserves_kernel`: Swapping two rows preserves `{ x : A * x = 0 }`.
  3. `row_elim_preserves_linear_sys`: Elementary row elimination preserves the exact
     solution set `{ x : A * x = b }` of an augmented linear system.
  4. `onehot_rref_kernel_sound`: Any vector `v_fc` extracted from a one-hot RREF
     pivot table (matching `ct_right_nullspace_fixed`) satisfies `A * v_fc = 0` identically.
  5. `reduced_sys_unique_solution`: If elementary row operations reduce `[A | b]`
     to `[I_k | x_sol ; 0 | 0]`, then `x_sol` is the UNIQUE solution to `A * x = b`.
-/

namespace BiVineProof

open Mat

section CTGJ

variable {R : Type} [CommRing R]

/-- Elementary row elimination matrix operation: replace row `i` (for `i ≠ p`) by
    `row_i - factor(i) * row_p`, leaving row `p` unchanged. -/
def rowElim {m n : Nat} (A : Mat R m n) (p : Fin m) (factor : Fin m → R) : Mat R m n :=
  fun i j =>
    if i = p then A p j
    else CommRing.sub (A i j) (CommRing.mul (factor i) (A p j))

/-- Vector analogue of `rowElim` for the RHS `b : Mat R m 1`. -/
def vecElim {m : Nat} (b : Mat R m 1) (p : Fin m) (factor : Fin m → R) : Mat R m 1 :=
  rowElim b p factor

/-- Swap rows `r1` and `r2` of a matrix. -/
def rowSwap {m n : Nat} (A : Mat R m n) (r1 r2 : Fin m) : Mat R m n :=
  fun i j =>
    if i = r1 then A r2 j
    else if i = r2 then A r1 j
    else A i j

private theorem rowElim_mul_entry {m n : Nat} (A : Mat R m n) (p : Fin m)
    (factor : Fin m → R) (x : Mat R n 1) (i : Fin m) (c : Fin 1) :
    mul (rowElim A p factor) x i c =
      if i = p then mul A x p c
      else CommRing.sub (mul A x i c) (CommRing.mul (factor i) (mul A x p c)) := by
  by_cases hip : i = p
  · subst hip
    simp only [↓reduceIte, mul, rowElim]
  · simp only [hip, ↓reduceIte, mul, rowElim]
    -- sum_t (A i t - f * A p t) * x t c = sum_t A i t * x t c - f * sum_t A p t * x t c
    calc finSum (fun t => CommRing.mul (CommRing.sub (A i t) (CommRing.mul (factor i) (A p t))) (x t c))
        = finSum (fun t => CommRing.add (CommRing.mul (A i t) (x t c))
                                        (CommRing.neg (CommRing.mul (factor i) (CommRing.mul (A p t) (x t c))))) := by
          apply FinSum.ext; intro t
          unfold CommRing.sub
          rw [CommRing.right_distrib, CommRing.neg_mul, CommRing.mul_assoc]
      _ = CommRing.add (finSum (fun t => CommRing.mul (A i t) (x t c)))
                       (finSum (fun t => CommRing.neg (CommRing.mul (factor i) (CommRing.mul (A p t) (x t c))))) :=
          FinSum.add_fn _ _
      _ = CommRing.sub (finSum (fun t => CommRing.mul (A i t) (x t c)))
                       (CommRing.mul (factor i) (finSum (fun t => CommRing.mul (A p t) (x t c)))) := by
          unfold CommRing.sub
          congr 1
          apply CommRing.neg_unique
          rw [FinSum.mul_left, ← FinSum.add_fn]
          calc finSum (fun t => CommRing.add (CommRing.mul (factor i) (CommRing.mul (A p t) (x t c)))
                                             (CommRing.neg (CommRing.mul (factor i) (CommRing.mul (A p t) (x t c)))))
              = finSum (fun _ : Fin n => (CommRing.zero : R)) :=
                FinSum.ext (fun t => CommRing.add_neg _)
            _ = CommRing.zero := FinSum.zero_fn n

/--
**Theorem (`row_elim_preserves_kernel`):**
Row elimination preserves the exact right nullspace:
  `(rowElim A p factor) * x = 0 ↔ A * x = 0`.
-/
theorem row_elim_preserves_kernel {m n : Nat} (A : Mat R m n) (p : Fin m)
    (factor : Fin m → R) (x : Mat R n 1) :
    mul (rowElim A p factor) x = zero m 1 ↔ mul A x = zero m 1 := by
  constructor
  · intro h
    apply ext; intro i c
    have hp : mul A x p c = CommRing.zero := by
      have h0 := congrArg (fun M => M p c) h
      rw [rowElim_mul_entry] at h0
      simpa [zero] using h0
    by_cases hip : i = p
    · subst hip; exact hp
    · have hi := congrArg (fun M => M i c) h
      rw [rowElim_mul_entry] at hi
      simp only [hip, ↓reduceIte, hp, CommRing.mul_zero, zero] at hi
      unfold CommRing.sub at hi
      have hneg0 : CommRing.neg (CommRing.zero : R) = CommRing.zero := by
        symm; apply CommRing.neg_unique; exact CommRing.zero_add _
      rw [hneg0, CommRing.add_zero] at hi
      exact hi
  · intro h
    apply ext; intro i c
    rw [rowElim_mul_entry]
    have hi : mul A x i c = CommRing.zero := congrArg (fun M => M i c) h
    have hp : mul A x p c = CommRing.zero := congrArg (fun M => M p c) h
    by_cases hip : i = p
    · simp [hip, hp, zero]
    · simp only [hip, ↓reduceIte, hi, hp, CommRing.mul_zero, zero]
      exact CommRing.sub_self _

/--
**Theorem (`row_swap_preserves_kernel`):**
Swapping any two rows preserves the exact right nullspace:
  `(rowSwap A r1 r2) * x = 0 ↔ A * x = 0`.
-/
theorem row_swap_preserves_kernel {m n : Nat} (A : Mat R m n) (r1 r2 : Fin m) (x : Mat R n 1) :
    mul (rowSwap A r1 r2) x = zero m 1 ↔ mul A x = zero m 1 := by
  have hEntry : ∀ i c, mul (rowSwap A r1 r2) x i c =
      if i = r1 then mul A x r2 c else if i = r2 then mul A x r1 c else mul A x i c := by
    intro i c
    by_cases h1 : i = r1
    · simp only [h1, ↓reduceIte, mul, rowSwap]
    · by_cases h2 : i = r2
      · simp only [h2, ↓reduceIte, mul, rowSwap]
        have hne : ¬ (r2 = r1) := fun e => h1 (h2.trans e)
        simp only [hne, ↓reduceIte]
      · simp only [h1, h2, ↓reduceIte, mul, rowSwap]
  constructor
  · intro h
    apply ext; intro i c
    simp only [zero]
    by_cases h1 : i = r1
    · have h2 := congrArg (fun M => M r2 c) h
      rw [hEntry] at h2
      simp only [zero] at h2
      by_cases h21 : r2 = r1
      · rw [h1, ← h21]
        simpa [h21] using h2
      · rw [h1]
        simpa [h21] using h2
    · by_cases h2 : i = r2
      · have h1' := congrArg (fun M => M r1 c) h
        rw [hEntry] at h1'
        simp only [zero, ↓reduceIte] at h1'
        rw [h2]; exact h1'
      · have hi := congrArg (fun M => M i c) h
        rw [hEntry] at hi
        simpa [h1, h2, zero] using hi
  · intro h
    apply ext; intro i c
    rw [hEntry]
    have h1 : mul A x r1 c = CommRing.zero := congrArg (fun M => M r1 c) h
    have h2 : mul A x r2 c = CommRing.zero := congrArg (fun M => M r2 c) h
    have hi : mul A x i c = CommRing.zero := congrArg (fun M => M i c) h
    simp only [zero]
    by_cases e1 : i = r1
    · simp only [e1, ↓reduceIte, h2]
    · by_cases e2 : i = r2
      · have hne : ¬ (r2 = r1) := fun e => e1 (e2.trans e)
        simp only [e2, hne, ↓reduceIte, h1]
      · simp only [e1, e2, ↓reduceIte, hi]

/--
**Theorem (`row_elim_preserves_linear_sys`):**
Elementary row elimination on the augmented system `[A | b]` preserves the exact
solution set: `(rowElim A p factor) * x = vecElim b p factor ↔ A * x = b`.
-/
theorem row_elim_preserves_linear_sys {m n : Nat} (A : Mat R m n) (b : Mat R m 1)
    (p : Fin m) (factor : Fin m → R) (x : Mat R n 1) :
    mul (rowElim A p factor) x = vecElim b p factor ↔ mul A x = b := by
  constructor
  · intro h
    apply ext; intro i c
    have hp : mul A x p c = b p c := by
      have h0 := congrArg (fun M => M p c) h
      rw [rowElim_mul_entry] at h0
      simpa [vecElim, rowElim] using h0
    by_cases hip : i = p
    · subst hip; exact hp
    · have hi := congrArg (fun M => M i c) h
      rw [rowElim_mul_entry] at hi
      simp only [hip, ↓reduceIte, vecElim, rowElim, hp] at hi
      have hadd := congrArg (fun v => CommRing.add v (CommRing.mul (factor i) (b p c))) hi
      rw [CommRing.sub_add_cancel, CommRing.sub_add_cancel] at hadd
      exact hadd
  · intro h
    apply ext; intro i c
    rw [rowElim_mul_entry]
    have hi : mul A x i c = b i c := congrArg (fun M => M i c) h
    have hp : mul A x p c = b p c := congrArg (fun M => M p c) h
    by_cases hip : i = p
    · simp [hip, hp, vecElim, rowElim]
    · simp [hip, hi, hp, vecElim, rowElim]

/--
**Theorem (`onehot_rref_kernel_sound`):**
Exact soundness of the one-hot RREF nullspace extraction in `ct_right_nullspace_fixed`:
Suppose `R_mat` is in one-hot RREF with pivot columns `isPiv : Fin n -> Bool` and
pivot-row assignment `pivRow : Fin n -> Fin m` such that:
  - Every nonzero row `i` is the pivot row of some pivot column `pc` (with `R_mat[i, pc] = 1`
    and `R_mat[i, pc'] = 0` for all other pivot columns `pc' ≠ pc`),
  - Every non-pivot row `i` is identically zero.
Then for ANY free column `fc` (`isPiv fc = false`), the extracted vector
  `v_fc[j] = if j = fc then 1 else if isPiv j then -R_mat[pivRow j, fc] else 0`
satisfies `R_mat * v_fc = 0` identically!
-/
theorem onehot_rref_kernel_sound {m n : Nat}
    (R_mat : Mat R m n)
    (isPiv : Fin n → Bool)
    (pivRow : Fin n → Fin m)
    -- Every row i is either zero, or equals pivRow pc for a unique pivot column pc
    (hRows : ∀ i : Fin m,
      (∀ j : Fin n, R_mat i j = CommRing.zero) ∨
      ∃ pc : Fin n, isPiv pc = true ∧ pivRow pc = i ∧
        R_mat i pc = CommRing.one ∧
        ∀ pc' : Fin n, isPiv pc' = true → pc' ≠ pc → R_mat i pc' = CommRing.zero)
    (fc : Fin n)
    (hFree : isPiv fc = false) :
    let v_fc : Mat R n 1 := fun j _ =>
      if j = fc then CommRing.one
      else if isPiv j then CommRing.neg (R_mat (pivRow j) fc)
      else CommRing.zero
    mul R_mat v_fc = zero m 1 := by
  intro v_fc
  apply ext; intro i c
  simp only [mul, zero]
  rcases hRows i with hZero | ⟨pc, hpcPiv, hpcRow, hpcOne, hpcOther⟩
  · calc finSum (fun t => CommRing.mul (R_mat i t) (v_fc t c))
        = finSum (fun _ : Fin n => (CommRing.zero : R)) :=
          FinSum.ext (fun t => by rw [hZero t, CommRing.zero_mul])
      _ = CommRing.zero := FinSum.zero_fn n
  · -- Only t = pc and t = fc can contribute nonzero terms to the dot product!
    have hNe : pc ≠ fc := by
      intro heq; subst heq; rw [hFree] at hpcPiv; cases hpcPiv
    -- Split each term: R_mat i t * v_fc t c = (if t = pc then -R_mat i fc else 0) + (if t = fc then R_mat i fc else 0)
    have hTerm : ∀ t : Fin n,
        CommRing.mul (R_mat i t) (v_fc t c) =
        CommRing.add (if t = pc then CommRing.neg (R_mat i fc) else CommRing.zero)
                     (if t = fc then R_mat i fc else CommRing.zero) := by
      intro t
      by_cases htfc : t = fc
      · simp only [htfc, Ne.symm hNe, ↓reduceIte, v_fc, CommRing.zero_add, CommRing.mul_one]
      · by_cases htpc : t = pc
        · simp only [htpc, hNe, ↓reduceIte, v_fc, hpcPiv, hpcRow, hpcOne, CommRing.one_mul, CommRing.add_zero]
        · simp only [htpc, htfc, ↓reduceIte, CommRing.add_zero]
          cases hp : isPiv t with
          | false =>
              simp only [v_fc, htfc, hp, Bool.false_eq_true, ↓reduceIte, CommRing.mul_zero]
          | true =>
              rw [hpcOther t hp htpc, CommRing.zero_mul]
    rw [FinSum.ext hTerm, FinSum.add_fn]
    have hS1 := FinSum.single pc (fun t => if t = pc then CommRing.neg (R_mat i fc) else CommRing.zero)
      (fun t ht => by simp [ht])
    have hS2 := FinSum.single fc (fun t => if t = fc then R_mat i fc else CommRing.zero)
      (fun t ht => by simp [ht])
    rw [hS1, hS2]
    simp only [↓reduceIte]
    exact CommRing.neg_add (R_mat i fc)

/--
**Theorem (`reduced_sys_unique_solution`):**
If `ct_solve_unique` reduces `[A | b]` (via kernel-preserving row operations) to an
equivalent system `[I_k ; 0] * x = [x_sol ; 0]`, then `x_sol` is the UNIQUE solution:
  `∀ x, A * x = b ↔ x = x_sol`.
-/
theorem reduced_sys_unique_solution {k r : Nat}
    (A : Mat R (k + r) k) (b : Mat R (k + r) 1) (x_sol : Mat R k 1)
    (hEquiv : ∀ x : Mat R k 1,
      mul A x = b ↔ mul (vstack (Mat.id k) (zero r k)) x = vstack x_sol (zero r 1)) :
    ∀ x : Mat R k 1, mul A x = b ↔ x = x_sol := by
  intro x
  rw [hEquiv x]
  constructor
  · intro h
    apply ext; intro i c
    have hi := congrArg (fun M => M ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right k r)⟩ c) h
    simp only [mul, vstack, i.isLt, ↓reduceDIte] at hi
    have hsingle := FinSum.single i
      (fun t : Fin k => CommRing.mul (Mat.id k i t) (x t c))
      (fun t ht => by
        have hne : i ≠ t := Ne.symm ht
        simp [Mat.id, hne, CommRing.zero_mul])
    rw [hsingle] at hi
    simpa [Mat.id, CommRing.one_mul] using hi
  · intro hx
    subst hx
    apply ext; intro i c
    simp only [mul, vstack]
    by_cases hi : i.val < k
    · simp only [hi, ↓reduceDIte]
      let i' : Fin k := ⟨i.val, hi⟩
      have hsingle := FinSum.single i'
        (fun t : Fin k => CommRing.mul (Mat.id k i' t) (x t c))
        (fun t ht => by
          have hne : i' ≠ t := Ne.symm ht
          simp [Mat.id, hne, CommRing.zero_mul])
      rw [hsingle]
      simp only [Mat.id, ↓reduceIte, CommRing.one_mul]
      rfl
    · simp only [hi, ↓reduceDIte, zero]
      calc finSum (fun t : Fin k => CommRing.mul (CommRing.zero : R) (x t c))
          = finSum (fun _ : Fin k => (CommRing.zero : R)) :=
            FinSum.ext (fun t => CommRing.zero_mul _)
        _ = CommRing.zero := FinSum.zero_fn k

end CTGJ
end BiVineProof
