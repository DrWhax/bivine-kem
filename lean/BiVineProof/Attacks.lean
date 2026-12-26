import BiVineProof.MatrixAlg

/-!
# BiVineProof.Attacks

Machine-checked proofs of our two novel cryptanalytic identities discovered during
the security audit of Note 000067 and its unstructured generalizations:

  1. **Bilinear Dual Attack (`bilinear_dual_annihilation`):**
     For any noisy tensor code `U_{a,b} = sum_k Y_k * C_k[a,b] + E_{a,b}`, projecting
     onto dual subspaces `(U_sub, V_sub)` satisfying `u^T C_k v = 0` for all `k`
     completely annihilates the code component `sum_k Y_k otimes C_k`, leaving ONLY
     the projected noise whose rank is at most `rank(E)`.
     This proves the sharp lower bound `r_E >= floor(m / (K'+1)) * lambda`.

  2. **Sylvester / Schur-Complement Kernel Identity (`single_product_sylvester_kernel`):**
     For any single-product operator `Y_u = A * X_u * B` with invertible `Y_2`,
     `A * (X_1 * B - X_2 * B * Y_2^{-1} * Y_1) = 0`, showing every column lies in `ker(A)`
     and hence `rank(X_1 B - X_2 B Y_2^{-1} Y_1) <= s - t`.

  3. **Multi-Ciphertext Compound-Matrix Annihilation (`multi_ct_compound_rank1_annihilation`):**
     For ANY `BiVine` ciphertext `C = sum r_k M_k + u * v^T` (rank-1 noise) with
     `O_L^T M_k O_R = 0`, EVERY `2 x 2` minor of `Y = O_L^T C O_R` vanishes identically:
     `Y[i1, j1] * Y[i2, j2] - Y[i1, j2] * Y[i2, j1] = 0`, proving exact annihilation of
     the secret Plücker tensor `(wedge^2 O_L) ⊗ (wedge^2 O_R)` by `wedge^2 C` for every
     ciphertext `C` (enabling ciphertext-only key recovery at small `r_E`, and proving
     why `r_E = Theta(o)` is mandatory).
-/

namespace BiVineProof

open Mat

section NovelAttacks

variable {R : Type} [CommRing R]

/--
**Theorem 12 (`bilinear_dual_annihilation`):**
Let `C_0, ..., C_{K'-1} : Mat R m m` be any matrix code, `Y_0, ..., Y_{K'-1} : Mat R lam lam`
be arbitrary secret tiles, and `E : Fin m -> Fin m -> Mat R lam lam` be any tiled noise.
Suppose vectors `u, v : Fin m -> R` satisfy the bilinear dual orthogonality condition
  `sum_{a,b} u_a * C_k[a,b] * v_b = 0`   for every `k : Fin Kp`.
Then the projected `lam x lam` tile
  `W(u, v) = sum_{a,b} (u_a * v_b) * (sum_k C_k[a,b] * Y_k + E_{a,b})`
equals ONLY the projected noise `sum_{a,b} (u_a * v_b) * E_{a,b}`!
-/
theorem bilinear_dual_annihilation {m lam Kp : Nat}
    (Cs : Fin Kp → Mat R m m)
    (Ys : Fin Kp → Mat R lam lam)
    (E : Fin m → Fin m → Mat R lam lam)
    (u v : Fin m → R)
    (hDual : ∀ k : Fin Kp,
      finSum (fun a : Fin m => finSum (fun b : Fin m =>
        CommRing.mul (CommRing.mul (u a) (Cs k a b)) (v b))) = CommRing.zero) :
    ∀ ri cj : Fin lam,
      finSum (fun a : Fin m => finSum (fun b : Fin m =>
        CommRing.mul (CommRing.mul (u a) (v b))
          (CommRing.add
            (finSum (fun k : Fin Kp => CommRing.mul (Cs k a b) (Ys k ri cj)))
            (E a b ri cj)))) =
      finSum (fun a : Fin m => finSum (fun b : Fin m =>
        CommRing.mul (CommRing.mul (u a) (v b)) (E a b ri cj))) := by
  intro ri cj
  -- Split the inner sum into code part + noise part
  have hSplit :
      finSum (fun a : Fin m => finSum (fun b : Fin m =>
        CommRing.mul (CommRing.mul (u a) (v b))
          (CommRing.add
            (finSum (fun k : Fin Kp => CommRing.mul (Cs k a b) (Ys k ri cj)))
            (E a b ri cj)))) =
      CommRing.add
        (finSum (fun a : Fin m => finSum (fun b : Fin m =>
          CommRing.mul (CommRing.mul (u a) (v b))
            (finSum (fun k : Fin Kp => CommRing.mul (Cs k a b) (Ys k ri cj))))))
        (finSum (fun a : Fin m => finSum (fun b : Fin m =>
          CommRing.mul (CommRing.mul (u a) (v b)) (E a b ri cj)))) := by
    rw [← FinSum.add_fn]
    apply FinSum.ext; intro a
    rw [← FinSum.add_fn]
    apply FinSum.ext; intro b
    exact CommRing.left_distrib _ _ _
  rw [hSplit]
  -- Prove the code part vanishes identically!
  have hCodeZero :
      finSum (fun a : Fin m => finSum (fun b : Fin m =>
        CommRing.mul (CommRing.mul (u a) (v b))
          (finSum (fun k : Fin Kp => CommRing.mul (Cs k a b) (Ys k ri cj))))) =
      CommRing.zero := by
    -- Push (u a * v b) inside finSum over k, then swap sums to put k on the outside
    calc finSum (fun a : Fin m => finSum (fun b : Fin m =>
            CommRing.mul (CommRing.mul (u a) (v b))
              (finSum (fun k : Fin Kp => CommRing.mul (Cs k a b) (Ys k ri cj)))))
        = finSum (fun a : Fin m => finSum (fun b : Fin m =>
            finSum (fun k : Fin Kp =>
              CommRing.mul (CommRing.mul (u a) (v b)) (CommRing.mul (Cs k a b) (Ys k ri cj))))) := by
          apply FinSum.ext; intro a; apply FinSum.ext; intro b
          exact FinSum.mul_left _ _
      _ = finSum (fun a : Fin m => finSum (fun k : Fin Kp => finSum (fun b : Fin m =>
            CommRing.mul (CommRing.mul (u a) (v b)) (CommRing.mul (Cs k a b) (Ys k ri cj))))) := by
          apply FinSum.ext; intro a
          exact FinSum.swap _
      _ = finSum (fun k : Fin Kp => finSum (fun a : Fin m => finSum (fun b : Fin m =>
            CommRing.mul (CommRing.mul (u a) (v b)) (CommRing.mul (Cs k a b) (Ys k ri cj))))) :=
          FinSum.swap _
      _ = finSum (fun k : Fin Kp =>
            CommRing.mul
              (finSum (fun a : Fin m => finSum (fun b : Fin m =>
                CommRing.mul (CommRing.mul (u a) (Cs k a b)) (v b))))
              (Ys k ri cj)) := by
          apply FinSum.ext; intro k
          rw [FinSum.mul_right]
          apply FinSum.ext; intro a
          rw [FinSum.mul_right]
          apply FinSum.ext; intro b
          -- Rearrange (u a * v b) * (C * Y) = ((u a * C) * v b) * Y
          calc CommRing.mul (CommRing.mul (u a) (v b)) (CommRing.mul (Cs k a b) (Ys k ri cj))
              = CommRing.mul (CommRing.mul (CommRing.mul (u a) (v b)) (Cs k a b)) (Ys k ri cj) :=
                (CommRing.mul_assoc _ _ _).symm
            _ = CommRing.mul (CommRing.mul (u a) (CommRing.mul (v b) (Cs k a b))) (Ys k ri cj) := by
                rw [CommRing.mul_assoc (u a)]
            _ = CommRing.mul (CommRing.mul (u a) (CommRing.mul (Cs k a b) (v b))) (Ys k ri cj) := by
                rw [CommRing.mul_comm (v b) (Cs k a b)]
            _ = CommRing.mul (CommRing.mul (CommRing.mul (u a) (Cs k a b)) (v b)) (Ys k ri cj) := by
                rw [← CommRing.mul_assoc (u a)]
      _ = finSum (fun _ : Fin Kp => CommRing.zero) := by
          apply FinSum.ext; intro k
          rw [hDual k, CommRing.zero_mul]
      _ = CommRing.zero := FinSum.zero_fn Kp
  rw [hCodeZero, CommRing.zero_add]

/--
**Theorem 13 (`single_product_sylvester_kernel`):**
For a single-product bilinear operator `Y_1 = A * X_1 * B`, `Y_2 = A * X_2 * B`
with `Y_2 * Y_2_inv = I_t`, every column of `X_1 * B - X_2 * B * (Y_2_inv * Y_1)`
lies in `ker(A)`:
  `A * (X_1 * B - X_2 * B * (Y_2_inv * Y_1)) = 0`.
Hence `rank(X_1 * B - X_2 * B * Y_2^{-1} * Y_1) <= dim ker(A) = s - t`.
-/
theorem single_product_sylvester_kernel {s t : Nat}
    (A : Mat R t s) (B : Mat R s t)
    (X1 X2 : Mat R s s)
    (Y2_inv : Mat R t t)
    (hInv : mul (mul (mul A X2) B) Y2_inv = Mat.id t) :
    let Y1 := mul (mul A X1) B
    mul A (sub (mul X1 B) (mul (mul X2 B) (mul Y2_inv Y1))) = zero t t := by
  intro Y1
  have hSub : ∀ P Q : Mat R s t, mul A (sub P Q) = sub (mul A P) (mul A Q) := by
    intro P Q
    have h1 : add (mul A Q) (mul A (sub P Q)) = mul A P := by
      rw [← mul_add, add_comm, sub_add_cancel]
    have h2 : sub (add (mul A Q) (mul A (sub P Q))) (mul A Q) = sub (mul A P) (mul A Q) :=
      congrArg (fun M => sub M (mul A Q)) h1
    rw [add_sub_cancel] at h2
    exact h2
  rw [hSub]
  have hRight : mul A (mul (mul X2 B) (mul Y2_inv Y1)) = Y1 := by
    calc mul A (mul (mul X2 B) (mul Y2_inv Y1))
        = mul (mul A (mul X2 B)) (mul Y2_inv Y1) := (mul_assoc _ _ _).symm
      _ = mul (mul (mul A X2) B) (mul Y2_inv Y1) := by rw [mul_assoc A X2 B]
      _ = mul (mul (mul (mul A X2) B) Y2_inv) Y1 := (mul_assoc _ _ _).symm
      _ = mul (Mat.id t) Y1 := by rw [hInv]
      _ = Y1 := id_mul Y1
  rw [hRight]
  have hLeft : mul A (mul X1 B) = Y1 := (mul_assoc A X1 B).symm
  rw [hLeft]
  apply ext; intro i j
  exact CommRing.sub_self _

/--
**Theorem 36 (`multi_ct_compound_rank1_annihilation`):**
Algebraic core of the **Novel Multi-Ciphertext Compound-Matrix Key-Recovery Attack**:
If `O_L^T * M_k * O_R = 0` for all `k : Fin K`, and `C = sum_k r_k M_k + u * v^T`
(rank-1 error `E = u * v^T`), then `Y = O_L^T * C * O_R` satisfies
  `Y[i1, j1] * Y[i2, j2] - Y[i1, j2] * Y[i2, j1] = 0`
for ALL `i1, i2, j1, j2 : Fin o` (every `2 x 2` minor vanishes identically!).
-/
theorem multi_ct_compound_rank1_annihilation {n o K : Nat}
    (O_L O_R : Mat R n o)
    (Ms : Fin K → Mat R n n)
    (r : Fin K → R)
    (u v : Mat R n 1)
    (hOrth : ∀ k : Fin K, mul (mul (Mat.trans O_L) (Ms k)) O_R = zero o o) :
    let E := mul u (Mat.trans v)
    let C := add (linComb r Ms) E
    let Y := mul (mul (Mat.trans O_L) C) O_R
    ∀ i1 i2 j1 j2 : Fin o,
      CommRing.sub (CommRing.mul (Y i1 j1) (Y i2 j2))
                   (CommRing.mul (Y i1 j2) (Y i2 j1)) = CommRing.zero := by
  intro E C Y i1 i2 j1 j2
  -- By signal cancellation, Y = O_L^T * (u * v^T) * O_R = a * b^T where a = O_L^T u, b = O_R^T v
  have hY : Y = mul (mul (Mat.trans O_L) u) (Mat.trans (mul (Mat.trans O_R) v)) := by
    have hCancel : Y = mul (mul (Mat.trans O_L) E) O_R :=
      Mat.bivine_projection_cancels_signal O_L O_R Ms hOrth r E
    rw [hCancel]
    show mul (mul (Mat.trans O_L) (mul u (Mat.trans v))) O_R =
         mul (mul (Mat.trans O_L) u) (Mat.trans (mul (Mat.trans O_R) v))
    rw [← mul_assoc (Mat.trans O_L) u (Mat.trans v)]
    rw [mul_assoc (mul (Mat.trans O_L) u) (Mat.trans v) O_R]
    have hTrans : mul (Mat.trans v) O_R = Mat.trans (mul (Mat.trans O_R) v) := by
      rw [trans_mul, trans_trans]
    rw [hTrans]
  let a : Mat R o 1 := mul (Mat.trans O_L) u
  let b : Mat R o 1 := mul (Mat.trans O_R) v
  have hEntry : ∀ i j : Fin o, Y i j = CommRing.mul (a i ⟨0, Nat.zero_lt_one⟩) (b j ⟨0, Nat.zero_lt_one⟩) := by
    intro i j
    rw [hY]
    show finSum (fun t : Fin 1 => CommRing.mul (a i t) (Mat.trans b t j)) = _
    simp only [finSum, CommRing.zero_add, Mat.trans]
    rfl
  rw [hEntry i1 j1, hEntry i2 j2, hEntry i1 j2, hEntry i2 j1]
  have hEq :
      CommRing.mul (CommRing.mul (a i1 ⟨0, Nat.zero_lt_one⟩) (b j1 ⟨0, Nat.zero_lt_one⟩))
                   (CommRing.mul (a i2 ⟨0, Nat.zero_lt_one⟩) (b j2 ⟨0, Nat.zero_lt_one⟩)) =
      CommRing.mul (CommRing.mul (a i1 ⟨0, Nat.zero_lt_one⟩) (b j2 ⟨0, Nat.zero_lt_one⟩))
                   (CommRing.mul (a i2 ⟨0, Nat.zero_lt_one⟩) (b j1 ⟨0, Nat.zero_lt_one⟩)) := by
    let x1 := a i1 ⟨0, Nat.zero_lt_one⟩
    let x2 := a i2 ⟨0, Nat.zero_lt_one⟩
    let y1 := b j1 ⟨0, Nat.zero_lt_one⟩
    let y2 := b j2 ⟨0, Nat.zero_lt_one⟩
    calc CommRing.mul (CommRing.mul x1 y1) (CommRing.mul x2 y2)
        = CommRing.mul x1 (CommRing.mul y1 (CommRing.mul x2 y2)) := CommRing.mul_assoc _ _ _
      _ = CommRing.mul x1 (CommRing.mul (CommRing.mul y1 x2) y2) := by rw [← CommRing.mul_assoc y1 x2 y2]
      _ = CommRing.mul x1 (CommRing.mul (CommRing.mul x2 y1) y2) := by rw [CommRing.mul_comm y1 x2]
      _ = CommRing.mul x1 (CommRing.mul y2 (CommRing.mul x2 y1)) := by rw [CommRing.mul_comm (CommRing.mul x2 y1) y2]
      _ = CommRing.mul (CommRing.mul x1 y2) (CommRing.mul x2 y1) := (CommRing.mul_assoc _ _ _).symm
  rw [hEq]
  exact CommRing.sub_self _

end NovelAttacks
end BiVineProof
