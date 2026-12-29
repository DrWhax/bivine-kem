import BiVineProof.EndToEndComposition
import BiVineProof.Field251Barrett
import BiVineProof.CTGJCorrectness
import BiVineProof.MaskedProbingSecurity
import BiVineProof.GF256

/-!
# BiVineProof.GF256Composition

The `GF(2^8)` instantiation of the `BiVine-KEM` correctness development, next to the existing
`F_251` one:

  1. `Field`: a minimal field class over `MatrixAlg`'s `CommRing` (`0 ≠ 1`, inverse of every
     nonzero element), with instances for `F251` (the Fermat chain `a^249` of
     `Field251Barrett`) and `GF256` (the chain `a^254` of `GF256`).
  2. `field_pivot_step`: the field-dependent step of the constant-time Gauss–Jordan routines
     (`ct_solve_unique`, `ct_right_nullspace_fixed`): for a nonzero pivot, normalizing the
     pivot row by the inverse and eliminating the pivot column with `rowElim` turns the pivot
     column into the unit vector `e_p` and preserves both the solution set of `A x = b` and the
     right kernel. Stated for every `Field`, instantiated for `F251` and `GF256`.
  3. `GF256` corollaries of the headline correctness theorems (all proved generically over
     `CommRing` elsewhere): end-to-end correctness (Theorem 14), pure single-matrix FO
     correctness (Theorem 52), branchless FO check soundness (Theorem 20), one-hot RREF
     nullspace soundness and unique-solution correctness of the Gauss–Jordan output.
-/

namespace BiVineProof

open Mat

/-! ## 1. Fields -/

/-- A field: a `CommRing` with `0 ≠ 1` and a multiplicative inverse of every nonzero element
    (the value of `inv 0` is unconstrained; both instances below have `inv 0 = 0`). -/
class Field (R : Type) extends CommRing R where
  inv : R → R
  mul_inv_cancel : ∀ a : R, a ≠ zero → mul a (inv a) = one
  zero_ne_one : zero ≠ one

namespace Field

variable {R : Type} [Field R]

theorem inv_mul_cancel (a : R) (ha : a ≠ CommRing.zero) :
    CommRing.mul (inv a) a = CommRing.one := by
  rw [CommRing.mul_comm]; exact mul_inv_cancel a ha

theorem inv_ne_zero {a : R} (ha : a ≠ CommRing.zero) : inv a ≠ CommRing.zero := by
  intro h
  have h1 := mul_inv_cancel a ha
  rw [h, CommRing.mul_zero] at h1
  exact zero_ne_one h1

/-- Cancellation by a nonzero factor. -/
theorem mul_left_cancel {s u v : R} (hs : s ≠ CommRing.zero)
    (h : CommRing.mul s u = CommRing.mul s v) : u = v := by
  calc u = CommRing.mul (CommRing.mul (inv s) s) u := by rw [inv_mul_cancel s hs, CommRing.one_mul]
    _ = CommRing.mul (inv s) (CommRing.mul s u) := CommRing.mul_assoc _ _ _
    _ = CommRing.mul (inv s) (CommRing.mul s v) := by rw [h]
    _ = CommRing.mul (CommRing.mul (inv s) s) v := (CommRing.mul_assoc _ _ _).symm
    _ = v := by rw [inv_mul_cancel s hs, CommRing.one_mul]

/-- No zero divisors. -/
theorem mul_eq_zero {a b : R} (h : CommRing.mul a b = CommRing.zero) :
    a = CommRing.zero ∨ b = CommRing.zero := by
  by_cases ha : a = CommRing.zero
  · exact Or.inl ha
  · right
    apply mul_left_cancel ha
    rw [h, CommRing.mul_zero]

end Field

/-- `F_251` is a field, with the exact Rust inversion chain `Fp::inv` (`a^249`). -/
instance : Field F251 where
  inv := F251.invChain
  mul_inv_cancel := fun a ha => f251_inv_chain_correct.1 a ha
  zero_ne_one := by decide

/-- `GF(2^8)` is a field, with the constant-time chain `a^254`. -/
instance : Field GF256 where
  inv := GF256.inv
  mul_inv_cancel := fun a ha => GF256.inv_correct.1 a ha
  zero_ne_one := GF256.zero_ne_one

/-! ## 2. The field step of Gauss–Jordan: pivot normalization and column elimination -/

section PivotStep

variable {R : Type} [Field R]

/-- Multiply row `p` by the scalar `s` (pivot-row normalization in `ct_solve_unique`). -/
def rowScale {m n : Nat} (A : Mat R m n) (p : Fin m) (s : R) : Mat R m n :=
  fun i j => if i = p then CommRing.mul s (A i j) else A i j

private theorem rowScale_mul_entry {m n : Nat} (A : Mat R m n) (p : Fin m) (s : R)
    (x : Mat R n 1) (i : Fin m) (c : Fin 1) :
    mul (rowScale A p s) x i c = if i = p then CommRing.mul s (mul A x i c) else mul A x i c := by
  by_cases hip : i = p
  · simp only [hip, ↓reduceIte, mul, rowScale]
    rw [FinSum.mul_left]
    apply FinSum.ext; intro t
    exact CommRing.mul_assoc _ _ _
  · simp only [hip, ↓reduceIte, mul, rowScale]

/-- Scaling a row by a nonzero scalar preserves the solution set of `A x = b`. -/
theorem row_scale_preserves_linear_sys {m n : Nat} (A : Mat R m n) (b : Mat R m 1)
    (p : Fin m) {s : R} (hs : s ≠ CommRing.zero) (x : Mat R n 1) :
    mul (rowScale A p s) x = rowScale b p s ↔ mul A x = b := by
  constructor
  · intro h
    apply ext; intro i c
    have hi := congrArg (fun M => M i c) h
    simp only [rowScale_mul_entry] at hi
    by_cases hip : i = p
    · simp only [hip, ↓reduceIte, rowScale] at hi
      subst hip
      exact Field.mul_left_cancel hs hi
    · simpa [hip, rowScale] using hi
  · intro h
    apply ext; intro i c
    rw [rowScale_mul_entry]
    have hi : mul A x i c = b i c := congrArg (fun M => M i c) h
    by_cases hip : i = p
    · subst hip; simp only [↓reduceIte, rowScale]; rw [hi]
    · simp [hip, rowScale, hi]

/--
**Theorem (`field_pivot_step`):** over any field, let `A p c ≠ 0` be the pivot. Normalize row
`p` by `s = (A p c)⁻¹` (giving `A1`, `b1`), then eliminate column `c` from every other row with
the factors `A1 i c` (`rowElim`, giving `A2`, `b2`). Then:
  1. column `c` of `A2` is the unit vector `e_p` (`A2 p c = 1`, `A2 i c = 0` for `i ≠ p`);
  2. `A2 x = b2 ↔ A x = b` for every `x` (the solution set is unchanged);
  3. `A2 x = 0 ↔ A x = 0` for every `x` (the right kernel is unchanged).
This is the field-dependent part of `ct_solve_unique` / `ct_right_nullspace_fixed`; together
with `row_swap_preserves_kernel`, `onehot_rref_kernel_sound` and `reduced_sys_unique_solution`
it gives Gauss–Jordan soundness over `F_251` and over `GF(2^8)` alike.
-/
theorem field_pivot_step {m n : Nat} (A : Mat R m n) (b : Mat R m 1) (p : Fin m) (c : Fin n)
    (hpiv : A p c ≠ CommRing.zero) :
    let s := Field.inv (A p c)
    let A1 := rowScale A p s
    let b1 := rowScale b p s
    let A2 := rowElim A1 p (fun i => A1 i c)
    let b2 := vecElim b1 p (fun i => A1 i c)
    (∀ i : Fin m, A2 i c = if i = p then CommRing.one else CommRing.zero) ∧
    (∀ x : Mat R n 1, mul A2 x = b2 ↔ mul A x = b) ∧
    (∀ x : Mat R n 1, mul A2 x = zero m 1 ↔ mul A x = zero m 1) := by
  intro s A1 b1 A2 b2
  have hs : s ≠ CommRing.zero := Field.inv_ne_zero hpiv
  have hA1p : A1 p c = CommRing.one := by
    show (if p = p then CommRing.mul s (A p c) else A p c) = CommRing.one
    simp only [↓reduceIte]
    exact Field.inv_mul_cancel (A p c) hpiv
  refine ⟨?_, ?_, ?_⟩
  · intro i
    by_cases hip : i = p
    · subst hip
      show (if i = i then A1 i c else _) = _
      simp only [↓reduceIte]
      exact hA1p
    · show (if i = p then A1 p c else CommRing.sub (A1 i c) (CommRing.mul (A1 i c) (A1 p c))) = _
      simp only [hip, ↓reduceIte]
      rw [hA1p, CommRing.mul_one]
      exact CommRing.sub_self _
  · intro x
    exact (row_elim_preserves_linear_sys A1 b1 p (fun i => A1 i c) x).trans
      (row_scale_preserves_linear_sys A b p hs x)
  · intro x
    have hz1 : rowScale (zero m 1 : Mat R m 1) p s = zero m 1 := by
      apply ext; intro i j
      simp only [rowScale, zero]
      split <;> simp [CommRing.mul_zero]
    have hz2 : vecElim (zero m 1 : Mat R m 1) p (fun i => A1 i c) = zero m 1 := by
      apply ext; intro i j
      simp only [vecElim, rowElim, zero]
      split
      · rfl
      · rw [CommRing.mul_zero]; exact CommRing.sub_self _
    have h := (row_elim_preserves_linear_sys A1 (rowScale (zero m 1) p s) p (fun i => A1 i c) x).trans
      (row_scale_preserves_linear_sys A (zero m 1) p hs x)
    rw [hz1, hz2] at h
    exact h

end PivotStep

/-- `field_pivot_step` over `F_251`. -/
theorem f251_pivot_step {m n : Nat} (A : Mat F251 m n) (b : Mat F251 m 1) (p : Fin m) (c : Fin n)
    (hpiv : A p c ≠ CommRing.zero) :
    let s := F251.invChain (A p c)
    let A1 := rowScale A p s
    let b1 := rowScale b p s
    let A2 := rowElim A1 p (fun i => A1 i c)
    let b2 := vecElim b1 p (fun i => A1 i c)
    (∀ i : Fin m, A2 i c = if i = p then CommRing.one else CommRing.zero) ∧
    (∀ x : Mat F251 n 1, mul A2 x = b2 ↔ mul A x = b) ∧
    (∀ x : Mat F251 n 1, mul A2 x = zero m 1 ↔ mul A x = zero m 1) :=
  field_pivot_step A b p c hpiv

/-- `field_pivot_step` over `GF(2^8)` (pivot inverse by the chain `a^254`). -/
theorem gf256_pivot_step {m n : Nat} (A : Mat GF256 m n) (b : Mat GF256 m 1) (p : Fin m) (c : Fin n)
    (hpiv : A p c ≠ CommRing.zero) :
    let s := GF256.inv (A p c)
    let A1 := rowScale A p s
    let b1 := rowScale b p s
    let A2 := rowElim A1 p (fun i => A1 i c)
    let b2 := vecElim b1 p (fun i => A1 i c)
    (∀ i : Fin m, A2 i c = if i = p then CommRing.one else CommRing.zero) ∧
    (∀ x : Mat GF256 n 1, mul A2 x = b2 ↔ mul A x = b) ∧
    (∀ x : Mat GF256 n 1, mul A2 x = zero m 1 ↔ mul A x = zero m 1) :=
  field_pivot_step A b p c hpiv

/-! ## 3. Headline correctness theorems over `GF(2^8)` -/

/--
**Theorem (`gf256_end_to_end_correctness`):** Theorem 14 (`bivine_end_to_end_correctness`) over
`GF(2^8)`: KeyGen orthogonality, signal cancellation on `Y = O_L^T C O_R`, exact noise-free
equations from the right and left kernels, and FO re-encryption equivalence.
-/
theorem gf256_end_to_end_correctness {v o K rE : Nat}
    (S_L S_R : Mat GF256 v o)
    (Ls : Fin K → Mat GF256 v v)
    (Ps : Fin K → Mat GF256 v o)
    (Qs : Fin K → Mat GF256 o v)
    (r : Fin K → GF256)
    (U V : Mat GF256 (v + o) rE) :
    let O_L := vstack S_L (Mat.id o)
    let O_R := vstack S_R (Mat.id o)
    let Ms : Fin K → Mat GF256 (v + o) (v + o) := fun idx =>
      let Rm := neg (add (mul (add (mul (trans S_L) (Ls idx)) (Qs idx)) S_R)
                         (mul (trans S_L) (Ps idx)))
      block2x2 (Ls idx) (Ps idx) (Qs idx) Rm
    let E := mul U (trans V)
    let C := add (linComb r Ms) E
    let Y := mul (mul (trans O_L) C) O_R
    (Y = mul (mul (trans O_L) E) O_R) ∧
    (LeftInjective (mul (trans O_L) U) →
      ∀ w : Mat GF256 o 1, mul Y w = zero o 1 →
        mul C (mul O_R w) = linComb r (fun idx => mul (Ms idx) (mul O_R w))) ∧
    (LeftInjective (mul (trans O_R) V) →
      ∀ z : Mat GF256 o 1, mul (trans Y) z = zero o 1 →
        mul (trans (mul O_L z)) C = linComb r (fun idx => mul (trans (mul O_L z)) (Ms idx))) ∧
    (sub C (linComb r Ms) = E ∧ (add (linComb r Ms) E = C)) :=
  bivine_end_to_end_correctness S_L S_R Ls Ps Qs r U V

/-- Theorem 52 (`bivine_pure_matrix_fo_correctness`) over `GF(2^8)`. -/
theorem gf256_pure_matrix_fo_correctness {K n : Nat}
    (M : Fin K → Mat GF256 n n)
    (deriveE : (Fin K → GF256) → Mat GF256 n n)
    (r r_hat : Fin K → GF256)
    (h_rec : r_hat = r) :
    let C := Mat.add (Mat.linComb r M) (deriveE r)
    let E_hat := Mat.sub C (Mat.linComb r_hat M)
    r_hat = r ∧ E_hat = deriveE r_hat :=
  bivine_pure_matrix_fo_correctness M deriveE r r_hat h_rec

/-- Theorem 20 (`fo_branchless_check_soundness`) over `GF(2^8)`. -/
theorem gf256_fo_branchless_check_soundness {n K : Nat}
    (Ms : Fin K → Mat GF256 n n)
    (C E' : Mat GF256 n n)
    (r_hat r' : Fin K → GF256)
    (hr : r' = r_hat)
    (hE : E' = Mat.sub C (Mat.linComb r_hat Ms)) :
    Mat.add (Mat.linComb r' Ms) E' = C :=
  fo_branchless_check_soundness Ms C E' r_hat r' hr hE

/-- `onehot_rref_kernel_sound` over `GF(2^8)`: every free-column vector extracted from a one-hot
    RREF (`ct_right_nullspace_fixed`) is in the right kernel. In characteristic 2 the entries
    `-R[pivRow j, fc]` are just `R[pivRow j, fc]` (`GF256.neg_eq`). -/
theorem gf256_onehot_rref_kernel_sound {m n : Nat}
    (R_mat : Mat GF256 m n)
    (isPiv : Fin n → Bool)
    (pivRow : Fin n → Fin m)
    (hRows : ∀ i : Fin m,
      (∀ j : Fin n, R_mat i j = CommRing.zero) ∨
      ∃ pc : Fin n, isPiv pc = true ∧ pivRow pc = i ∧
        R_mat i pc = CommRing.one ∧
        ∀ pc' : Fin n, isPiv pc' = true → pc' ≠ pc → R_mat i pc' = CommRing.zero)
    (fc : Fin n)
    (hFree : isPiv fc = false) :
    let v_fc : Mat GF256 n 1 := fun j _ =>
      if j = fc then CommRing.one
      else if isPiv j then R_mat (pivRow j) fc
      else CommRing.zero
    mul R_mat v_fc = zero m 1 :=
  onehot_rref_kernel_sound R_mat isPiv pivRow hRows fc hFree

/-- `reduced_sys_unique_solution` over `GF(2^8)`. -/
theorem gf256_reduced_sys_unique_solution {k r : Nat}
    (A : Mat GF256 (k + r) k) (b : Mat GF256 (k + r) 1) (x_sol : Mat GF256 k 1)
    (hEquiv : ∀ x : Mat GF256 k 1,
      mul A x = b ↔ mul (vstack (Mat.id k) (zero r k)) x = vstack x_sol (zero r 1)) :
    ∀ x : Mat GF256 k 1, mul A x = b ↔ x = x_sol :=
  reduced_sys_unique_solution A b x_sol hEquiv

end BiVineProof
