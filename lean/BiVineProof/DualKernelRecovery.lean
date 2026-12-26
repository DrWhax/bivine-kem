import BiVineProof.MatrixAlg

/-!
# BiVineProof.DualKernelRecovery

Machine-checked proof of BiVine-KEM dual-branch kernel recovery, uniqueness of
recovered `(r, E)`, and algebraic equivalence of the FO^{⊥/} re-encryption check.
-/

namespace BiVineProof

open Mat

section DualKernel

variable {R : Type} [CommRing R]

/-- A matrix `A : Mat R m k` is left-injective (full column rank) if `A * x = 0 -> x = 0`
    for every column vector `x : Mat R k 1`. -/
def LeftInjective {m k : Nat} (A : Mat R m k) : Prop :=
  ∀ x : Mat R k 1, mul A x = zero m 1 → x = zero k 1

/--
**Theorem 3 (`right_kernel_exact_recovery`):**
Suppose `O_L^T * M_i * O_R = 0` for all `i`, `E = U * V^T`, `C = sum_i r_i M_i + E`,
and `O_L^T * U` is left-injective (full column rank `r_E`).
Then for ANY vector `w` in the right kernel of `Y = O_L^T * C * O_R`:
  1. `E * (O_R * w) = 0` (the lifted vector `x = O_R * w` lies EXACTLY in `ker(E)`), and
  2. `C * (O_R * w) = sum_i r_i (M_i * (O_R * w))` (exact noise-free linear equation in `r`).
-/
theorem right_kernel_exact_recovery {n o K rE : Nat}
    (O_L O_R : Mat R n o)
    (Ms : Fin K → Mat R n n)
    (hOrtho : ∀ idx, mul (mul (trans O_L) (Ms idx)) O_R = zero o o)
    (r : Fin K → R)
    (U V : Mat R n rE)
    (hInj : LeftInjective (mul (trans O_L) U))
    (w : Mat R o 1)
    (hKer : mul (mul (mul (trans O_L) (add (linComb r Ms) (mul U (trans V)))) O_R) w = zero o 1) :
    let E := mul U (trans V)
    let C := add (linComb r Ms) E
    let x := mul O_R w
    mul E x = zero n 1 ∧ mul C x = linComb r (fun idx => mul (Ms idx) x) := by
  intro E C x
  -- Step 1: Signal cancellation gives (O_L^T * E * O_R) * w = 0
  have hY : mul (mul (mul (trans O_L) E) O_R) w = zero o 1 := by
    have hCancel := bivine_projection_cancels_signal O_L O_R Ms hOrtho r E
    rw [hCancel] at hKer
    exact hKer
  -- Step 2: Factor as (O_L^T * U) * ((V^T * O_R) * w) = 0
  have hFact : mul (mul (trans O_L) U) (mul (trans V) x) = zero o 1 := by
    calc mul (mul (trans O_L) U) (mul (trans V) x)
        = mul (mul (mul (trans O_L) U) (trans V)) x := (mul_assoc _ _ _).symm
      _ = mul (mul (trans O_L) (mul U (trans V))) x := by rw [mul_assoc (trans O_L) U (trans V)]
      _ = mul (mul (mul (trans O_L) E) O_R) w := (mul_assoc _ _ _).symm
      _ = zero o 1 := hY
  -- Step 3: Left-injectivity of O_L^T * U forces V^T * x = 0, hence E * x = U * (V^T * x) = 0
  have hVx : mul (trans V) x = zero rE 1 := hInj _ hFact
  have hEx : mul E x = zero n 1 := by
    show mul (mul U (trans V)) x = zero n 1
    rw [mul_assoc, hVx, mul_zero]
  -- Step 4: Therefore C * x = (sum_i r_i M_i) * x + E * x = sum_i r_i (M_i * x)
  have hCx : mul C x = linComb r (fun idx => mul (Ms idx) x) := by
    show mul (add (linComb r Ms) E) x = _
    rw [add_mul, hEx, add_zero]
    unfold linComb
    rw [sumMat_mul]
    apply ext; intro i j; apply FinSum.ext; intro idx
    dsimp only; rw [smul_mul]
  exact ⟨hEx, hCx⟩

/--
**Theorem 4 (`left_kernel_exact_recovery`):**
Dual fallback branch! Suppose `O_R^T * V` is left-injective (full column rank `r_E`).
Then for ANY vector `z` in the right kernel of `Y^T = (O_L^T * C * O_R)^T`:
  1. `(O_L * z)^T * E = 0`, and
  2. `(O_L * z)^T * C = sum_i r_i ((O_L * z)^T * M_i)`.
-/
theorem left_kernel_exact_recovery {n o K rE : Nat}
    (O_L O_R : Mat R n o)
    (Ms : Fin K → Mat R n n)
    (hOrtho : ∀ idx, mul (mul (trans O_L) (Ms idx)) O_R = zero o o)
    (r : Fin K → R)
    (U V : Mat R n rE)
    (hInj : LeftInjective (mul (trans O_R) V))
    (z : Mat R o 1)
    (hKer : mul (trans (mul (mul (trans O_L) (add (linComb r Ms) (mul U (trans V)))) O_R)) z = zero o 1) :
    let E := mul U (trans V)
    let C := add (linComb r Ms) E
    let y := mul O_L z
    mul (trans y) E = zero 1 n ∧ mul (trans y) C = linComb r (fun idx => mul (trans y) (Ms idx)) := by
  intro E C y
  -- Apply Theorem 3 to the transposed system (O_R, O_L, Ms^T, V, U)!
  have hOrthoT : ∀ idx, mul (mul (trans O_R) (trans (Ms idx))) O_L = zero o o := by
    intro idx
    have ht := congrArg trans (hOrtho idx)
    rw [trans_mul, trans_mul, trans_trans] at ht
    -- ht : O_R^T * (M_i^T * O_L) = zero^T = zero
    rw [mul_assoc]
    exact ht
  have hKerT : mul (mul (mul (trans O_R) (add (linComb r (fun idx => trans (Ms idx))) (mul V (trans U)))) O_L) z = zero o 1 := by
    have hMatT : trans (add (linComb r Ms) (mul U (trans V))) =
        add (linComb r (fun idx => trans (Ms idx))) (mul V (trans U)) := by
      apply ext; intro i j
      simp only [Mat.trans, add, linComb, sumMat, smul, mul]
      congr 1
      apply FinSum.ext; intro t; exact CommRing.mul_comm _ _
    have hEq : trans (mul (mul (trans O_L) (add (linComb r Ms) (mul U (trans V)))) O_R) =
        mul (mul (trans O_R) (add (linComb r (fun idx => trans (Ms idx))) (mul V (trans U)))) O_L := by
      rw [trans_mul, trans_mul, trans_trans, hMatT, mul_assoc]
    rw [← hEq]
    exact hKer
  have ⟨hEt, _hCt⟩ := right_kernel_exact_recovery O_R O_L (fun idx => trans (Ms idx)) hOrthoT r V U hInj z hKerT
  -- Transpose both conclusions back
  have h1 : mul (trans y) E = zero 1 n := by
    have ht := congrArg Mat.trans hEt
    rw [trans_mul, trans_mul V (trans U), trans_trans] at ht
    exact ht
  have h2 : mul (trans y) C = linComb r (fun idx => mul (trans y) (Ms idx)) := by
    show mul (trans y) (add (linComb r Ms) E) = _
    rw [mul_add, h1, add_zero]
    unfold linComb
    rw [mul_sumMat]
    apply ext; intro i j; apply FinSum.ext; intro idx
    dsimp only; rw [mul_smul]
  exact ⟨h1, h2⟩

/--
**Theorem 5 (`dual_branch_unique_recovery`):**
If `r_hat` satisfies the linear equations `C * x_j = sum_i r_hat_i (M_i * x_j)` for a
collection of kernel vectors `{x_j}` (from either the right-kernel branch OR left-kernel branch)
whose equation map `phi(r') = (sum_i r'_i M_i x_j)_j` is injective, then `r_hat = r`
and `C - sum_i r_hat_i M_i = E`.
-/
theorem dual_branch_unique_recovery {n K T : Nat}
    (Ms : Fin K → Mat R n n)
    (r r_hat : Fin K → R)
    (E : Mat R n n)
    (evalEq : (Fin K → R) → (Fin T → Mat R n 1))
    (hLinInj : ∀ r1 r2, evalEq r1 = evalEq r2 → r1 = r2)
    (hMatch : evalEq r_hat = evalEq r) :
    r_hat = r ∧ sub (add (linComb r Ms) E) (linComb r_hat Ms) = E := by
  have hr : r_hat = r := hLinInj r_hat r hMatch
  subst hr
  exact ⟨rfl, add_sub_cancel (linComb r_hat Ms) E⟩

/--
**Theorem 6 (`fo_reencryption_equivalence`):**
Exact algebraic justification of the fast FO^{⊥/} re-encryption verification in `kem.rs`:
Let `E_hat = C - sum_i r_hat_i M_i`. Whenever the re-derived vector `r' = r_hat`,
the full ciphertext equality `sum_i r'_i M_i + E' = C` holds if and only if `E' = E_hat`.
-/
theorem fo_reencryption_equivalence {n K : Nat}
    (Ms : Fin K → Mat R n n)
    (C E' : Mat R n n)
    (r_hat r' : Fin K → R)
    (hr : r' = r_hat) :
    let E_hat := sub C (linComb r_hat Ms)
    (add (linComb r' Ms) E' = C ↔ E' = E_hat) := by
  intro E_hat
  subst hr
  constructor
  · intro hC
    -- E' = (linComb + E') - linComb = C - linComb = E_hat
    have hsub := congrArg (fun X => sub X (linComb r' Ms)) hC
    have hL : sub (add (linComb r' Ms) E') (linComb r' Ms) = E' := add_sub_cancel _ _
    rw [hL] at hsub
    exact hsub
  · intro hE
    rw [hE]
    show add (linComb r' Ms) (sub C (linComb r' Ms)) = C
    rw [add_comm]
    exact sub_add_cancel C (linComb r' Ms)

end DualKernel
end BiVineProof
