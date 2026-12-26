import BiVineProof.MatrixAlg

/-!
# BiVineProof.MaskedDecaps

Machine-checked algebraic correctness of our first-order DPA-masked & multiplicatively
blinded decapsulation (`crates/bivine-kem/src/masked.rs`):

  1. `masked_isw_projection_exact` (Theorem 37):
     For ANY additive secret shares `S_L = S_L0 + S_L1`, `S_R = S_R0 + S_R1` and ANY
     fresh masks `Gamma_T`, `R_1`, the two-share ISW-masked projection `Y0 + Y1` equals
     the exact unmasked projection
       `(S_L^T * C_top + C_bot) * [S_R ; I_o] = (S_L^T * C_top_L + C_bot_L) * S_R + (S_L^T * C_top_R + C_bot_R)`
     identically over ANY `CommRing`!
  2. `blinded_kernel_exact_correspondence` (Theorem 38):
     For ANY invertible blinding matrices `P_Y, Q_Y` (`P_inv * P_Y = I_o`, `Q_inv * Q_Y^T = I_o`),
     every right kernel vector `w_tilde` of `P_Y * Y * Q_Y` unblinds to an exact right kernel
     vector `Q_Y * w_tilde` of `Y`, and every right kernel vector `z_tilde` of `(P_Y * Y * Q_Y)^T`
     unblinds to an exact right kernel vector `P_Y^T * z_tilde` of `Y^T`!
-/

namespace BiVineProof

open Mat

variable {R : Type} [CommRing R]

/--
**Theorem 37 (`masked_isw_projection_exact`):**
Exact correctness of the ISW first-order probing-secure 2-share projection
in `crates/bivine-kem/src/masked.rs`:
Given `S_L = S_L0 + S_L1`, `S_R = S_R0 + S_R1`, ciphertext blocks `(C_TL, C_TR, C_BL, C_BR)`,
and arbitrary masks `G_L : Mat R o v`, `G_R : Mat R o o`, `R1 : Mat R o o`:
  `T_L0 = S_L0^T * C_TL + G_L`,   `T_L1 = S_L1^T * C_TL + C_BL - G_L`,
  `T_R0 = S_L0^T * C_TR + G_R`,   `T_R1 = S_L1^T * C_TR + C_BR - G_R`,
  `Y0 = ((T_L0 * S_R0 + R1) + T_L0 * S_R1) + T_R0`,
  `Y1 = ((T_L1 * S_R1 - R1) + T_L1 * S_R0) + T_R1`,
we have `Y0 + Y1 = ((S_L^T * C_TL + C_BL) * S_R) + (S_L^T * C_TR + C_BR)` identically!
-/
theorem masked_isw_projection_exact {v o : Nat}
    (S_L0 S_L1 S_R0 S_R1 : Mat R v o)
    (C_TL : Mat R v v) (C_TR : Mat R v o)
    (C_BL : Mat R o v) (C_BR : Mat R o o)
    (G_L : Mat R o v) (G_R R1 : Mat R o o) :
    let S_L := add S_L0 S_L1
    let S_R := add S_R0 S_R1
    let T_L0 := add (mul (Mat.trans S_L0) C_TL) G_L
    let T_L1 := sub (add (mul (Mat.trans S_L1) C_TL) C_BL) G_L
    let T_R0 := add (mul (Mat.trans S_L0) C_TR) G_R
    let T_R1 := sub (add (mul (Mat.trans S_L1) C_TR) C_BR) G_R
    let Y0 := add (add (add (mul T_L0 S_R0) R1) (mul T_L0 S_R1)) T_R0
    let Y1 := add (add (sub (mul T_L1 S_R1) R1) (mul T_L1 S_R0)) T_R1
    add Y0 Y1 = add (mul (add (mul (Mat.trans S_L) C_TL) C_BL) S_R)
                    (add (mul (Mat.trans S_L) C_TR) C_BR) := by
  intro S_L S_R T_L0 T_L1 T_R0 T_R1 Y0 Y1
  -- First prove share sums recover exact T_L and T_R (masks G_L, G_R cancel!)
  have hSubAdd : ∀ {a b : Nat} (A B G : Mat R a b), add (add A G) (sub B G) = add A B := by
    intro a b A B G
    apply ext; intro i j
    unfold add sub CommRing.sub
    calc CommRing.add (CommRing.add (A i j) (G i j)) (CommRing.add (B i j) (CommRing.neg (G i j)))
        = CommRing.add (A i j) (CommRing.add (G i j) (CommRing.add (B i j) (CommRing.neg (G i j)))) :=
          CommRing.add_assoc _ _ _
      _ = CommRing.add (A i j) (CommRing.add (G i j) (CommRing.add (CommRing.neg (G i j)) (B i j))) := by
          rw [CommRing.add_comm (B i j) (CommRing.neg (G i j))]
      _ = CommRing.add (A i j) (CommRing.add (CommRing.add (G i j) (CommRing.neg (G i j))) (B i j)) := by
          rw [← CommRing.add_assoc (G i j)]
      _ = CommRing.add (A i j) (CommRing.add CommRing.zero (B i j)) := by rw [CommRing.add_neg]
      _ = CommRing.add (A i j) (B i j) := by rw [CommRing.zero_add]
  have hTransAdd : ∀ {a b : Nat} (A B : Mat R a b),
      Mat.trans (add A B) = add (Mat.trans A) (Mat.trans B) := by
    intro a b A B; rfl
  have hTL : add T_L0 T_L1 = add (mul (Mat.trans S_L) C_TL) C_BL := by
    show add (add (mul (Mat.trans S_L0) C_TL) G_L) (sub (add (mul (Mat.trans S_L1) C_TL) C_BL) G_L) = _
    rw [hSubAdd, ← add_assoc, ← add_mul, ← hTransAdd]
  have hTR : add T_R0 T_R1 = add (mul (Mat.trans S_L) C_TR) C_BR := by
    show add (add (mul (Mat.trans S_L0) C_TR) G_R) (sub (add (mul (Mat.trans S_L1) C_TR) C_BR) G_R) = _
    rw [hSubAdd, ← add_assoc, ← add_mul, ← hTransAdd]
  -- Now cancel mask R1 across Y0 + Y1 and factor (T_L0 + T_L1) * (S_R0 + S_R1) + (T_R0 + T_R1)
  have hY : add Y0 Y1 = add (mul (add T_L0 T_L1) S_R) (add T_R0 T_R1) := by
    have hPair : add (add (add (mul T_L0 S_R0) R1) (mul T_L0 S_R1))
                     (add (sub (mul T_L1 S_R1) R1) (mul T_L1 S_R0)) =
                 mul (add T_L0 T_L1) S_R := by
      have h0 : add (add (mul T_L0 S_R0) R1) (mul T_L0 S_R1) = add (mul T_L0 S_R) R1 := by
        rw [add_assoc, add_comm R1 (mul T_L0 S_R1), ← add_assoc, ← mul_add]
      have h1 : add (sub (mul T_L1 S_R1) R1) (mul T_L1 S_R0) = sub (mul T_L1 S_R) R1 := by
        apply ext; intro i j
        show CommRing.add (CommRing.add (mul T_L1 S_R1 i j) (CommRing.neg (R1 i j))) (mul T_L1 S_R0 i j) =
             CommRing.add (mul T_L1 (add S_R0 S_R1) i j) (CommRing.neg (R1 i j))
        rw [mul_add]
        show CommRing.add (CommRing.add (mul T_L1 S_R1 i j) (CommRing.neg (R1 i j))) (mul T_L1 S_R0 i j) =
             CommRing.add (CommRing.add (mul T_L1 S_R0 i j) (mul T_L1 S_R1 i j)) (CommRing.neg (R1 i j))
        calc CommRing.add (CommRing.add (mul T_L1 S_R1 i j) (CommRing.neg (R1 i j))) (mul T_L1 S_R0 i j)
            = CommRing.add (mul T_L1 S_R1 i j) (CommRing.add (CommRing.neg (R1 i j)) (mul T_L1 S_R0 i j)) :=
              CommRing.add_assoc _ _ _
          _ = CommRing.add (mul T_L1 S_R1 i j) (CommRing.add (mul T_L1 S_R0 i j) (CommRing.neg (R1 i j))) := by
              rw [CommRing.add_comm (CommRing.neg (R1 i j))]
          _ = CommRing.add (CommRing.add (mul T_L1 S_R1 i j) (mul T_L1 S_R0 i j)) (CommRing.neg (R1 i j)) :=
              (CommRing.add_assoc _ _ _).symm
          _ = CommRing.add (CommRing.add (mul T_L1 S_R0 i j) (mul T_L1 S_R1 i j)) (CommRing.neg (R1 i j)) := by
              rw [CommRing.add_comm (mul T_L1 S_R1 i j)]
      rw [h0, h1, hSubAdd, ← add_mul]
    calc add Y0 Y1
        = add (add (add (add (mul T_L0 S_R0) R1) (mul T_L0 S_R1))
                   (add (sub (mul T_L1 S_R1) R1) (mul T_L1 S_R0)))
              (add T_R0 T_R1) := by
          apply ext; intro i j
          unfold Y0 Y1 add
          let a := CommRing.add (CommRing.add (mul T_L0 S_R0 i j) (R1 i j)) (mul T_L0 S_R1 i j)
          let b := T_R0 i j
          let c := CommRing.add (sub (mul T_L1 S_R1) R1 i j) (mul T_L1 S_R0 i j)
          let d := T_R1 i j
          calc CommRing.add (CommRing.add a b) (CommRing.add c d)
              = CommRing.add a (CommRing.add b (CommRing.add c d)) := CommRing.add_assoc _ _ _
            _ = CommRing.add a (CommRing.add (CommRing.add b c) d) := by rw [← CommRing.add_assoc b c d]
            _ = CommRing.add a (CommRing.add (CommRing.add c b) d) := by rw [CommRing.add_comm b c]
            _ = CommRing.add a (CommRing.add c (CommRing.add b d)) := by rw [CommRing.add_assoc c b d]
            _ = CommRing.add (CommRing.add a c) (CommRing.add b d) := (CommRing.add_assoc a c _).symm
      _ = add (mul (add T_L0 T_L1) S_R) (add T_R0 T_R1) := by rw [hPair]
  rw [hY, hTL, hTR]

/--
**Theorem 38 (`blinded_kernel_exact_correspondence`):**
Exact correctness of `GL_o x GL_o` multiplicative blinding (`Y_blind = P_Y * Y * Q_Y`)
prior to branchless Gauss–Jordan in `crates/bivine-kem/src/masked.rs`:
  1. If `P_inv * P_Y = I_o` and `(P_Y * Y * Q_Y) * w_tilde = 0`, then `Y * (Q_Y * w_tilde) = 0`.
  2. If `Q_inv * Q_Y^T = I_o` and `(P_Y * Y * Q_Y)^T * z_tilde = 0`, then `Y^T * (P_Y^T * z_tilde) = 0`.
-/
theorem blinded_kernel_exact_correspondence {o : Nat}
    (Y P_Y Q_Y P_inv Q_inv : Mat R o o)
    (w_tilde z_tilde : Mat R o 1)
    (hP : mul P_inv P_Y = Mat.id o)
    (hQ : mul Q_inv (Mat.trans Q_Y) = Mat.id o) :
    (mul (mul (mul P_Y Y) Q_Y) w_tilde = zero o 1 →
      mul Y (mul Q_Y w_tilde) = zero o 1) ∧
    (mul (Mat.trans (mul (mul P_Y Y) Q_Y)) z_tilde = zero o 1 →
      mul (Mat.trans Y) (mul (Mat.trans P_Y) z_tilde) = zero o 1) := by
  constructor
  · intro hw
    have h1 : mul P_inv (mul (mul (mul P_Y Y) Q_Y) w_tilde) = zero o 1 := by
      rw [hw, mul_zero]
    rw [← h1]
    calc mul Y (mul Q_Y w_tilde)
        = mul (Mat.id o) (mul Y (mul Q_Y w_tilde)) := (id_mul _).symm
      _ = mul (mul P_inv P_Y) (mul Y (mul Q_Y w_tilde)) := by rw [hP]
      _ = mul P_inv (mul P_Y (mul Y (mul Q_Y w_tilde))) := mul_assoc _ _ _
      _ = mul P_inv (mul (mul P_Y Y) (mul Q_Y w_tilde)) := by rw [← mul_assoc P_Y Y]
      _ = mul P_inv (mul (mul (mul P_Y Y) Q_Y) w_tilde) := by rw [← mul_assoc (mul P_Y Y) Q_Y w_tilde]
  · intro hz
    have hT : Mat.trans (mul (mul P_Y Y) Q_Y) = mul (mul (Mat.trans Q_Y) (Mat.trans Y)) (Mat.trans P_Y) := by
      rw [trans_mul, trans_mul, mul_assoc]
    rw [hT] at hz
    have h1 : mul Q_inv (mul (mul (mul (Mat.trans Q_Y) (Mat.trans Y)) (Mat.trans P_Y)) z_tilde) = zero o 1 := by
      rw [hz, mul_zero]
    rw [← h1]
    calc mul (Mat.trans Y) (mul (Mat.trans P_Y) z_tilde)
        = mul (Mat.id o) (mul (Mat.trans Y) (mul (Mat.trans P_Y) z_tilde)) := (id_mul _).symm
      _ = mul (mul Q_inv (Mat.trans Q_Y)) (mul (Mat.trans Y) (mul (Mat.trans P_Y) z_tilde)) := by rw [hQ]
      _ = mul Q_inv (mul (Mat.trans Q_Y) (mul (Mat.trans Y) (mul (Mat.trans P_Y) z_tilde))) := mul_assoc _ _ _
      _ = mul Q_inv (mul (mul (Mat.trans Q_Y) (Mat.trans Y)) (mul (Mat.trans P_Y) z_tilde)) := by
          rw [← mul_assoc (Mat.trans Q_Y) (Mat.trans Y)]
      _ = mul Q_inv (mul (mul (mul (Mat.trans Q_Y) (Mat.trans Y)) (Mat.trans P_Y)) z_tilde) := by
          rw [← mul_assoc (mul (Mat.trans Q_Y) (Mat.trans Y)) (Mat.trans P_Y) z_tilde]

/--
**Theorem 39 (`homomorphic_share_mac_invariance`):**
Exact invariance of Layer 1 DFA homomorphic linear share-MAC (`crates/bivine-kem/src/masked.rs`):
For ANY linear MAC matrix `A : Mat R k v`, ANY additive secret shares `S0, S1 : Mat R v o`
satisfying `A * S0 + A * S1 = T`, and ANY fresh share-refresh mask `Delta : Mat R v o`,
the refreshed shares `S0' = S0 + Delta` and `S1' = S1 - Delta` satisfy
  `A * S0' + A * S1' = T`
identically over ANY `CommRing` (never needing to reconstruct `S0 + S1`!).
-/
theorem homomorphic_share_mac_invariance {k v o : Nat}
    (A : Mat R k v) (S0 S1 Delta : Mat R v o) (T : Mat R k o)
    (hMac : add (mul A S0) (mul A S1) = T) :
    add (mul A (add S0 Delta)) (mul A (sub S1 Delta)) = T := by
  have hSubAdd : ∀ (X Y D : Mat R v o), add (add X D) (sub Y D) = add X Y := by
    intro X Y D
    apply ext; intro i j
    unfold add sub CommRing.sub
    calc CommRing.add (CommRing.add (X i j) (D i j)) (CommRing.add (Y i j) (CommRing.neg (D i j)))
        = CommRing.add (X i j) (CommRing.add (D i j) (CommRing.add (Y i j) (CommRing.neg (D i j)))) :=
          CommRing.add_assoc _ _ _
      _ = CommRing.add (X i j) (CommRing.add (D i j) (CommRing.add (CommRing.neg (D i j)) (Y i j))) := by
          rw [CommRing.add_comm (Y i j) (CommRing.neg (D i j))]
      _ = CommRing.add (X i j) (CommRing.add (CommRing.add (D i j) (CommRing.neg (D i j))) (Y i j)) := by
          rw [← CommRing.add_assoc (D i j)]
      _ = CommRing.add (X i j) (CommRing.add CommRing.zero (Y i j)) := by rw [CommRing.add_neg]
      _ = CommRing.add (X i j) (Y i j) := by rw [CommRing.zero_add]
  rw [← mul_add, hSubAdd, mul_add, hMac]

/--
**Theorem 40 (`masked_freivalds_identity`):**
Exact zero-false-positive soundness of Layer 2 DFA Masked Freivalds Check
(`crates/bivine-kem/src/masked.rs::masked_freivalds_check_ct`):
For ANY matrices `O_L, O_R : Mat R n o`, `C : Mat R n n`, `P_Y, Q_Y : Mat R o o`,
and ANY challenge vectors `u, v : Mat R o 1`, setting `Y_blind = P_Y * (O_L^T * C * O_R) * Q_Y`,
we have:
  `u^T * Y_blind * v = (O_L * (P_Y^T * u))^T * C * (O_R * (Q_Y * v))`
identically over ANY `CommRing`!
-/
theorem masked_freivalds_identity {n o : Nat}
    (O_L O_R : Mat R n o) (C : Mat R n n) (P_Y Q_Y : Mat R o o)
    (u v : Mat R o 1) :
    let Y := mul (mul (Mat.trans O_L) C) O_R
    let Y_blind := mul (mul P_Y Y) Q_Y
    mul (mul (Mat.trans u) Y_blind) v =
    mul (mul (Mat.trans (mul O_L (mul (Mat.trans P_Y) u))) C) (mul O_R (mul Q_Y v)) := by
  intro Y Y_blind
  have hLeft : Mat.trans (mul O_L (mul (Mat.trans P_Y) u)) =
               mul (mul (Mat.trans u) P_Y) (Mat.trans O_L) := by
    rw [trans_mul, trans_mul, trans_trans]
  rw [hLeft]
  show mul (mul (Mat.trans u) (mul (mul P_Y (mul (mul (Mat.trans O_L) C) O_R)) Q_Y)) v =
       mul (mul (mul (mul (Mat.trans u) P_Y) (Mat.trans O_L)) C) (mul O_R (mul Q_Y v))
  calc mul (mul (Mat.trans u) (mul (mul P_Y (mul (mul (Mat.trans O_L) C) O_R)) Q_Y)) v
      = mul (mul (mul (Mat.trans u) (mul P_Y (mul (mul (Mat.trans O_L) C) O_R))) Q_Y) v := by
        rw [← mul_assoc (Mat.trans u)]
    _ = mul (mul (Mat.trans u) (mul P_Y (mul (mul (Mat.trans O_L) C) O_R))) (mul Q_Y v) :=
        mul_assoc _ Q_Y v
    _ = mul (mul (mul (Mat.trans u) P_Y) (mul (mul (Mat.trans O_L) C) O_R)) (mul Q_Y v) := by
        rw [← mul_assoc (Mat.trans u) P_Y]
    _ = mul (mul (mul (mul (Mat.trans u) P_Y) (mul (Mat.trans O_L) C)) O_R) (mul Q_Y v) := by
        rw [← mul_assoc (mul (Mat.trans u) P_Y) (mul (Mat.trans O_L) C) O_R]
    _ = mul (mul (mul (Mat.trans u) P_Y) (mul (Mat.trans O_L) C)) (mul O_R (mul Q_Y v)) :=
        mul_assoc _ O_R (mul Q_Y v)
    _ = mul (mul (mul (mul (Mat.trans u) P_Y) (Mat.trans O_L)) C) (mul O_R (mul Q_Y v)) := by
        rw [← mul_assoc (mul (Mat.trans u) P_Y) (Mat.trans O_L) C]

/--
**Theorem 41 (`masked_isw_freivalds_2share_exact`):**
Exact algebraic correctness of the true 2-share ISW Masked Freivalds Check in
`crates/bivine-kem/src/masked.rs::masked_freivalds_check_ct` (never reconstructing
`u = u0 + u1 ∈ O_L` or `v = v0 + v1 ∈ O_R` in plaintext!):
For ANY additive vector shares `u0, u1, v0, v1 : Mat R n 1`, ANY ciphertext `C : Mat R n n`,
and ANY fresh ISW scalar mask `rf : Mat R 1 1`, setting `cv0 = C * v0` and `cv1 = C * v1`:
  `((u0^T * cv0 + rf) + u0^T * cv1) + ((u1^T * cv1 - rf) + u1^T * cv0)
    = (u0 + u1)^T * C * (v0 + v1)`
identically over ANY `CommRing`!
-/
theorem masked_isw_freivalds_2share_exact {n : Nat}
    (u0 u1 v0 v1 : Mat R n 1) (C : Mat R n n) (rf : Mat R 1 1) :
    let cv0 := mul C v0
    let cv1 := mul C v1
    let p0 := add (add (mul (Mat.trans u0) cv0) rf) (mul (Mat.trans u0) cv1)
    let p1 := add (sub (mul (Mat.trans u1) cv1) rf) (mul (Mat.trans u1) cv0)
    add p0 p1 = mul (mul (Mat.trans (add u0 u1)) C) (add v0 v1) := by
  intro cv0 cv1 p0 p1
  have hSubAdd : ∀ (X Y G : Mat R 1 1), add (add X G) (sub Y G) = add X Y := by
    intro X Y G
    apply ext; intro i j
    unfold add sub CommRing.sub
    calc CommRing.add (CommRing.add (X i j) (G i j)) (CommRing.add (Y i j) (CommRing.neg (G i j)))
        = CommRing.add (X i j) (CommRing.add (G i j) (CommRing.add (Y i j) (CommRing.neg (G i j)))) :=
          CommRing.add_assoc _ _ _
      _ = CommRing.add (X i j) (CommRing.add (G i j) (CommRing.add (CommRing.neg (G i j)) (Y i j))) := by
          rw [CommRing.add_comm (Y i j) (CommRing.neg (G i j))]
      _ = CommRing.add (X i j) (CommRing.add (CommRing.add (G i j) (CommRing.neg (G i j))) (Y i j)) := by
          rw [← CommRing.add_assoc (G i j)]
      _ = CommRing.add (X i j) (CommRing.add CommRing.zero (Y i j)) := by rw [CommRing.add_neg]
      _ = CommRing.add (X i j) (Y i j) := by rw [CommRing.zero_add]
  have hp0 : p0 = add (mul (Mat.trans u0) (add cv0 cv1)) rf := by
    show add (add (mul (Mat.trans u0) cv0) rf) (mul (Mat.trans u0) cv1) = _
    rw [add_assoc, add_comm rf (mul (Mat.trans u0) cv1), ← add_assoc, ← mul_add]
  have hp1 : p1 = sub (mul (Mat.trans u1) (add cv0 cv1)) rf := by
    apply ext; intro i j
    show CommRing.add (CommRing.add (mul (Mat.trans u1) cv1 i j) (CommRing.neg (rf i j)))
                      (mul (Mat.trans u1) cv0 i j) =
         CommRing.add (mul (Mat.trans u1) (add cv0 cv1) i j) (CommRing.neg (rf i j))
    rw [mul_add]
    show CommRing.add (CommRing.add (mul (Mat.trans u1) cv1 i j) (CommRing.neg (rf i j)))
                      (mul (Mat.trans u1) cv0 i j) =
         CommRing.add (CommRing.add (mul (Mat.trans u1) cv0 i j) (mul (Mat.trans u1) cv1 i j))
                      (CommRing.neg (rf i j))
    calc CommRing.add (CommRing.add (mul (Mat.trans u1) cv1 i j) (CommRing.neg (rf i j)))
                      (mul (Mat.trans u1) cv0 i j)
        = CommRing.add (mul (Mat.trans u1) cv1 i j)
                       (CommRing.add (CommRing.neg (rf i j)) (mul (Mat.trans u1) cv0 i j)) :=
          CommRing.add_assoc _ _ _
      _ = CommRing.add (mul (Mat.trans u1) cv1 i j)
                       (CommRing.add (mul (Mat.trans u1) cv0 i j) (CommRing.neg (rf i j))) := by
          rw [CommRing.add_comm (CommRing.neg (rf i j))]
      _ = CommRing.add (CommRing.add (mul (Mat.trans u1) cv1 i j) (mul (Mat.trans u1) cv0 i j))
                       (CommRing.neg (rf i j)) := (CommRing.add_assoc _ _ _).symm
      _ = CommRing.add (CommRing.add (mul (Mat.trans u1) cv0 i j) (mul (Mat.trans u1) cv1 i j))
                       (CommRing.neg (rf i j)) := by
          rw [CommRing.add_comm (mul (Mat.trans u1) cv1 i j)]
  have hTransAdd : Mat.trans (add u0 u1) = add (Mat.trans u0) (Mat.trans u1) := rfl
  rw [hp0, hp1, hSubAdd, ← add_mul, ← hTransAdd]
  show mul (Mat.trans (add u0 u1)) (add (mul C v0) (mul C v1)) = _
  rw [← mul_add, ← mul_assoc]

/--
**Theorem 42 (`masked_proj_linear_solve_exact`):**
Exact algebraic correctness of the 2-share secret-projected & shift-blinded linear solve
in `crates/bivine-kem/src/masked.rs` (Steps 5–6):
For ANY 2-share linear system `A0 + A1 = A`, `b0 + b1 = b` satisfying `A * r = b`,
ANY secret random projection matrix `Pi : Mat R mp m`, ANY additive masks `Ma, Mb`,
and ANY secret solution shift `r_shift : Mat R k 1`:
  `A_proj = (Pi * A0 + Ma) + (Pi * A1 - Ma)`,
  `b_proj = ((Pi * b0 + Mb) + (Pi * b1 - Mb)) + A_proj * r_shift`
satisfies `A_proj * (r + r_shift) = b_proj` identically over ANY `CommRing`!
-/
theorem masked_proj_linear_solve_exact {mp m k : Nat}
    (Pi : Mat R mp m) (A0 A1 : Mat R m k) (b0 b1 : Mat R m 1)
    (Ma : Mat R mp k) (Mb : Mat R mp 1) (r r_shift : Mat R k 1)
    (hSol : mul (add A0 A1) r = add b0 b1) :
    let A_proj := add (add (mul Pi A0) Ma) (sub (mul Pi A1) Ma)
    let b_proj := add (add (add (mul Pi b0) Mb) (sub (mul Pi b1) Mb)) (mul A_proj r_shift)
    mul A_proj (add r r_shift) = b_proj := by
  intro A_proj b_proj
  have hSubAdd : ∀ {a b : Nat} (X Y G : Mat R a b), add (add X G) (sub Y G) = add X Y := by
    intro a b X Y G
    apply ext; intro i j
    unfold add sub CommRing.sub
    calc CommRing.add (CommRing.add (X i j) (G i j)) (CommRing.add (Y i j) (CommRing.neg (G i j)))
        = CommRing.add (X i j) (CommRing.add (G i j) (CommRing.add (Y i j) (CommRing.neg (G i j)))) :=
          CommRing.add_assoc _ _ _
      _ = CommRing.add (X i j) (CommRing.add (G i j) (CommRing.add (CommRing.neg (G i j)) (Y i j))) := by
          rw [CommRing.add_comm (Y i j) (CommRing.neg (G i j))]
      _ = CommRing.add (X i j) (CommRing.add (CommRing.add (G i j) (CommRing.neg (G i j))) (Y i j)) := by
          rw [← CommRing.add_assoc (G i j)]
      _ = CommRing.add (X i j) (CommRing.add CommRing.zero (Y i j)) := by rw [CommRing.add_neg]
      _ = CommRing.add (X i j) (Y i j) := by rw [CommRing.zero_add]
  have hA : A_proj = mul Pi (add A0 A1) := by
    show add (add (mul Pi A0) Ma) (sub (mul Pi A1) Ma) = _
    rw [hSubAdd, ← mul_add]
  have hB : add (add (mul Pi b0) Mb) (sub (mul Pi b1) Mb) = mul Pi (add b0 b1) := by
    rw [hSubAdd, ← mul_add]
  rw [mul_add]
  show add (mul A_proj r) (mul A_proj r_shift) =
       add (add (add (mul Pi b0) Mb) (sub (mul Pi b1) Mb)) (mul A_proj r_shift)
  rw [hB, hA, mul_assoc, hSol]

/--
**Theorem 43 (`masked_rref_row_update_exact`):**
Exact algebraic correctness of the SIMD-accelerated 2-share ISW masked RREF row update
in `crates/bivine-kem/src/masked.rs::ct_masked_right_nullspace_fixed`:
For ANY scalars `alpha0, alpha1, beta0, beta1, r, a0, a1, p0, p1 : R` over ANY `CommRing`,
setting:
  `new0 = (((r + alpha0 * a0) + alpha0 * a1) + beta0 * p0) + beta0 * p1`,
  `new1 = (((-r + alpha1 * a1) + alpha1 * a0) + beta1 * p1) + beta1 * p0`,
we have:
  `new0 + new1 = (alpha0 + alpha1) * (a0 + a1) + (beta0 + beta1) * (p0 + p1)`.
In particular, when `alpha = 1 - pm` and `beta = pm - ef`:
  - if `pm = 1` and `ef = 0`, then `new0 + new1 = p0 + p1` (exact pivot writeback);
  - if `pm = 0`, then `new0 + new1 = (a0 + a1) - ef * (p0 + p1)` (exact row elimination).
-/
theorem masked_rref_row_update_exact
    (alpha0 alpha1 beta0 beta1 r a0 a1 p0 p1 : R) :
    let new0 := CommRing.add (CommRing.add (CommRing.add (CommRing.add r (CommRing.mul alpha0 a0))
                  (CommRing.mul alpha0 a1)) (CommRing.mul beta0 p0)) (CommRing.mul beta0 p1)
    let new1 := CommRing.add (CommRing.add (CommRing.add (CommRing.add (CommRing.neg r) (CommRing.mul alpha1 a1))
                  (CommRing.mul alpha1 a0)) (CommRing.mul beta1 p1)) (CommRing.mul beta1 p0)
    CommRing.add new0 new1 =
      CommRing.add (CommRing.mul (CommRing.add alpha0 alpha1) (CommRing.add a0 a1))
                   (CommRing.mul (CommRing.add beta0 beta1) (CommRing.add p0 p1)) := by
  intro new0 new1
  have hDistA0 : CommRing.add (CommRing.mul alpha0 a0) (CommRing.mul alpha0 a1) =
                 CommRing.mul alpha0 (CommRing.add a0 a1) :=
    (CommRing.left_distrib alpha0 a0 a1).symm
  have hDistA1 : CommRing.add (CommRing.mul alpha1 a1) (CommRing.mul alpha1 a0) =
                 CommRing.mul alpha1 (CommRing.add a0 a1) := by
    rw [CommRing.add_comm (CommRing.mul alpha1 a1), ← CommRing.left_distrib]
  have hDistB0 : CommRing.add (CommRing.mul beta0 p0) (CommRing.mul beta0 p1) =
                 CommRing.mul beta0 (CommRing.add p0 p1) :=
    (CommRing.left_distrib beta0 p0 p1).symm
  have hDistB1 : CommRing.add (CommRing.mul beta1 p1) (CommRing.mul beta1 p0) =
                 CommRing.mul beta1 (CommRing.add p0 p1) := by
    rw [CommRing.add_comm (CommRing.mul beta1 p1), ← CommRing.left_distrib]
  have hN0 : new0 = CommRing.add r (CommRing.add (CommRing.mul alpha0 (CommRing.add a0 a1))
                                                 (CommRing.mul beta0 (CommRing.add p0 p1))) := by
    unfold new0
    rw [CommRing.add_assoc r (CommRing.mul alpha0 a0) (CommRing.mul alpha0 a1), hDistA0]
    rw [CommRing.add_assoc (CommRing.add r (CommRing.mul alpha0 (CommRing.add a0 a1)))
                           (CommRing.mul beta0 p0) (CommRing.mul beta0 p1), hDistB0]
    exact CommRing.add_assoc r (CommRing.mul alpha0 (CommRing.add a0 a1))
                               (CommRing.mul beta0 (CommRing.add p0 p1))
  have hN1 : new1 = CommRing.add (CommRing.neg r)
                      (CommRing.add (CommRing.mul alpha1 (CommRing.add a0 a1))
                                    (CommRing.mul beta1 (CommRing.add p0 p1))) := by
    unfold new1
    rw [CommRing.add_assoc (CommRing.neg r) (CommRing.mul alpha1 a1) (CommRing.mul alpha1 a0), hDistA1]
    rw [CommRing.add_assoc (CommRing.add (CommRing.neg r) (CommRing.mul alpha1 (CommRing.add a0 a1)))
                           (CommRing.mul beta1 p1) (CommRing.mul beta1 p0), hDistB1]
    exact CommRing.add_assoc (CommRing.neg r) (CommRing.mul alpha1 (CommRing.add a0 a1))
                                              (CommRing.mul beta1 (CommRing.add p0 p1))
  rw [hN0, hN1]
  let X0 := CommRing.mul alpha0 (CommRing.add a0 a1)
  let Y0 := CommRing.mul beta0 (CommRing.add p0 p1)
  let X1 := CommRing.mul alpha1 (CommRing.add a0 a1)
  let Y1 := CommRing.mul beta1 (CommRing.add p0 p1)
  have hCancel : CommRing.add (CommRing.add r (CommRing.add X0 Y0))
                              (CommRing.add (CommRing.neg r) (CommRing.add X1 Y1)) =
                 CommRing.add (CommRing.add X0 X1) (CommRing.add Y0 Y1) := by
    calc CommRing.add (CommRing.add r (CommRing.add X0 Y0))
                      (CommRing.add (CommRing.neg r) (CommRing.add X1 Y1))
        = CommRing.add r (CommRing.add (CommRing.add X0 Y0)
                                       (CommRing.add (CommRing.neg r) (CommRing.add X1 Y1))) :=
          CommRing.add_assoc _ _ _
      _ = CommRing.add r (CommRing.add (CommRing.add (CommRing.add X0 Y0) (CommRing.neg r))
                                       (CommRing.add X1 Y1)) := by
          rw [← CommRing.add_assoc (CommRing.add X0 Y0)]
      _ = CommRing.add r (CommRing.add (CommRing.add (CommRing.neg r) (CommRing.add X0 Y0))
                                       (CommRing.add X1 Y1)) := by
          rw [CommRing.add_comm (CommRing.add X0 Y0) (CommRing.neg r)]
      _ = CommRing.add r (CommRing.add (CommRing.neg r)
                                       (CommRing.add (CommRing.add X0 Y0) (CommRing.add X1 Y1))) := by
          rw [CommRing.add_assoc (CommRing.neg r)]
      _ = CommRing.add (CommRing.add r (CommRing.neg r))
                       (CommRing.add (CommRing.add X0 Y0) (CommRing.add X1 Y1)) :=
          (CommRing.add_assoc r (CommRing.neg r) _).symm
      _ = CommRing.add CommRing.zero (CommRing.add (CommRing.add X0 Y0) (CommRing.add X1 Y1)) := by
          rw [CommRing.add_neg]
      _ = CommRing.add (CommRing.add X0 Y0) (CommRing.add X1 Y1) := CommRing.zero_add _
      _ = CommRing.add X0 (CommRing.add Y0 (CommRing.add X1 Y1)) := CommRing.add_assoc _ _ _
      _ = CommRing.add X0 (CommRing.add (CommRing.add Y0 X1) Y1) := by rw [← CommRing.add_assoc Y0 X1 Y1]
      _ = CommRing.add X0 (CommRing.add (CommRing.add X1 Y0) Y1) := by rw [CommRing.add_comm Y0 X1]
      _ = CommRing.add X0 (CommRing.add X1 (CommRing.add Y0 Y1)) := by rw [CommRing.add_assoc X1 Y0 Y1]
      _ = CommRing.add (CommRing.add X0 X1) (CommRing.add Y0 Y1) := (CommRing.add_assoc X0 X1 _).symm
  rw [hCancel]
  have hSX : CommRing.add X0 X1 = CommRing.mul (CommRing.add alpha0 alpha1) (CommRing.add a0 a1) :=
    (CommRing.right_distrib alpha0 alpha1 _).symm
  have hSY : CommRing.add Y0 Y1 = CommRing.mul (CommRing.add beta0 beta1) (CommRing.add p0 p1) :=
    (CommRing.right_distrib beta0 beta1 _).symm
  rw [hSX, hSY]

/--
**Theorem 44 (`masked_dummy_blended_solve_exact`):**
Exact algebraic correctness of the 2-share dummy-blended secret linear-system blend
in `crates/bivine-kem/src/masked.rs` (Step 6B, closing the chosen-ciphertext Rank-Drop Oracle
even at `ct_solve_unique`):
For ANY scalar shares `hk0, hk1 : R` with `hk = hk0 + hk1`, `nhk0 = 1 - hk0`, `nhk1 = -hk1`,
ANY entry shares `a0, a1 : R` with `a = a0 + a1`, ANY dummy entry `d : R`, and ANY fresh mask `m : R`:
  `s0 = ((hk0 * a0 + m) + hk0 * a1) + nhk0 * d`,
  `s1 = ((hk1 * a1 - m) + hk1 * a0) + nhk1 * d`,
satisfies:
  `s0 + s1 = hk * a + (1 - hk) * d`.
Hence:
  - When `hk = 1` (`rank(Y) < o`): `s0 + s1 = a` (exact secret-projected system `Pi * A`),
  - When `hk = 0` (`rank(Y) = o`): `s0 + s1 = d` (uniform random dummy matrix `D_A`, hiding `rank(Y) == o`!).
-/
theorem masked_dummy_blended_solve_exact
    (hk0 hk1 a0 a1 d m : R) :
    let nhk0 := CommRing.sub CommRing.one hk0
    let nhk1 := CommRing.neg hk1
    let s0 := CommRing.add (CommRing.add (CommRing.add (CommRing.mul hk0 a0) m) (CommRing.mul hk0 a1))
                           (CommRing.mul nhk0 d)
    let s1 := CommRing.add (CommRing.add (CommRing.sub (CommRing.mul hk1 a1) m) (CommRing.mul hk1 a0))
                           (CommRing.mul nhk1 d)
    CommRing.add s0 s1 =
      CommRing.add (CommRing.mul (CommRing.add hk0 hk1) (CommRing.add a0 a1))
                   (CommRing.mul (CommRing.sub CommRing.one (CommRing.add hk0 hk1)) d) := by
  intro nhk0 nhk1 s0 s1
  have hA0 : CommRing.add (CommRing.add (CommRing.mul hk0 a0) m) (CommRing.mul hk0 a1) =
             CommRing.add (CommRing.mul hk0 (CommRing.add a0 a1)) m := by
    rw [CommRing.add_assoc, CommRing.add_comm m (CommRing.mul hk0 a1), ← CommRing.add_assoc,
        ← CommRing.left_distrib]
  have hA1 : CommRing.add (CommRing.sub (CommRing.mul hk1 a1) m) (CommRing.mul hk1 a0) =
             CommRing.add (CommRing.mul hk1 (CommRing.add a0 a1)) (CommRing.neg m) := by
    unfold CommRing.sub
    rw [CommRing.add_assoc, CommRing.add_comm (CommRing.neg m) (CommRing.mul hk1 a0), ← CommRing.add_assoc,
        CommRing.add_comm (CommRing.mul hk1 a1) (CommRing.mul hk1 a0), ← CommRing.left_distrib]
  have hSumA : CommRing.add (CommRing.add (CommRing.mul hk0 (CommRing.add a0 a1)) m)
                            (CommRing.add (CommRing.mul hk1 (CommRing.add a0 a1)) (CommRing.neg m)) =
               CommRing.mul (CommRing.add hk0 hk1) (CommRing.add a0 a1) := by
    let P0 := CommRing.mul hk0 (CommRing.add a0 a1)
    let P1 := CommRing.mul hk1 (CommRing.add a0 a1)
    calc CommRing.add (CommRing.add P0 m) (CommRing.add P1 (CommRing.neg m))
        = CommRing.add P0 (CommRing.add m (CommRing.add P1 (CommRing.neg m))) := CommRing.add_assoc _ _ _
      _ = CommRing.add P0 (CommRing.add m (CommRing.add (CommRing.neg m) P1)) := by
          rw [CommRing.add_comm P1 (CommRing.neg m)]
      _ = CommRing.add P0 (CommRing.add (CommRing.add m (CommRing.neg m)) P1) := by
          rw [← CommRing.add_assoc m (CommRing.neg m)]
      _ = CommRing.add P0 (CommRing.add CommRing.zero P1) := by rw [CommRing.add_neg]
      _ = CommRing.add P0 P1 := by rw [CommRing.zero_add]
      _ = CommRing.mul (CommRing.add hk0 hk1) (CommRing.add a0 a1) :=
          (CommRing.right_distrib hk0 hk1 _).symm
  have hNhk : CommRing.add nhk0 nhk1 = CommRing.sub CommRing.one (CommRing.add hk0 hk1) := by
    unfold nhk0 nhk1 CommRing.sub
    have hNegAdd : CommRing.neg (CommRing.add hk0 hk1) =
                   CommRing.add (CommRing.neg hk0) (CommRing.neg hk1) := by
      have hZ : CommRing.add (CommRing.add hk0 hk1) (CommRing.add (CommRing.neg hk0) (CommRing.neg hk1)) =
                CommRing.zero := by
        calc CommRing.add (CommRing.add hk0 hk1) (CommRing.add (CommRing.neg hk0) (CommRing.neg hk1))
            = CommRing.add hk0 (CommRing.add hk1 (CommRing.add (CommRing.neg hk0) (CommRing.neg hk1))) :=
              CommRing.add_assoc _ _ _
          _ = CommRing.add hk0 (CommRing.add (CommRing.add hk1 (CommRing.neg hk0)) (CommRing.neg hk1)) := by
              rw [← CommRing.add_assoc hk1]
          _ = CommRing.add hk0 (CommRing.add (CommRing.add (CommRing.neg hk0) hk1) (CommRing.neg hk1)) := by
              rw [CommRing.add_comm hk1 (CommRing.neg hk0)]
          _ = CommRing.add hk0 (CommRing.add (CommRing.neg hk0) (CommRing.add hk1 (CommRing.neg hk1))) := by
              rw [CommRing.add_assoc (CommRing.neg hk0)]
          _ = CommRing.add (CommRing.add hk0 (CommRing.neg hk0)) (CommRing.add hk1 (CommRing.neg hk1)) :=
              (CommRing.add_assoc hk0 (CommRing.neg hk0) _).symm
          _ = CommRing.add CommRing.zero CommRing.zero := by rw [CommRing.add_neg, CommRing.add_neg]
          _ = CommRing.zero := CommRing.zero_add _
      calc CommRing.neg (CommRing.add hk0 hk1)
          = CommRing.add (CommRing.neg (CommRing.add hk0 hk1)) CommRing.zero := (CommRing.add_zero _).symm
        _ = CommRing.add (CommRing.neg (CommRing.add hk0 hk1))
                         (CommRing.add (CommRing.add hk0 hk1) (CommRing.add (CommRing.neg hk0) (CommRing.neg hk1))) := by
            rw [← hZ]
        _ = CommRing.add (CommRing.add (CommRing.neg (CommRing.add hk0 hk1)) (CommRing.add hk0 hk1))
                         (CommRing.add (CommRing.neg hk0) (CommRing.neg hk1)) := (CommRing.add_assoc _ _ _).symm
        _ = CommRing.add (CommRing.add (CommRing.add hk0 hk1) (CommRing.neg (CommRing.add hk0 hk1)))
                         (CommRing.add (CommRing.neg hk0) (CommRing.neg hk1)) := by
            rw [CommRing.add_comm (CommRing.neg (CommRing.add hk0 hk1))]
        _ = CommRing.add CommRing.zero (CommRing.add (CommRing.neg hk0) (CommRing.neg hk1)) := by
            rw [CommRing.add_neg]
        _ = CommRing.add (CommRing.neg hk0) (CommRing.neg hk1) := CommRing.zero_add _
    rw [hNegAdd, ← CommRing.add_assoc]
  unfold s0 s1
  rw [hA0, hA1]
  let Q0 := CommRing.add (CommRing.mul hk0 (CommRing.add a0 a1)) m
  let Q1 := CommRing.add (CommRing.mul hk1 (CommRing.add a0 a1)) (CommRing.neg m)
  let D0 := CommRing.mul nhk0 d
  let D1 := CommRing.mul nhk1 d
  have hReord : CommRing.add (CommRing.add Q0 D0) (CommRing.add Q1 D1) =
                CommRing.add (CommRing.add Q0 Q1) (CommRing.add D0 D1) := by
    calc CommRing.add (CommRing.add Q0 D0) (CommRing.add Q1 D1)
        = CommRing.add Q0 (CommRing.add D0 (CommRing.add Q1 D1)) := CommRing.add_assoc _ _ _
      _ = CommRing.add Q0 (CommRing.add (CommRing.add D0 Q1) D1) := by rw [← CommRing.add_assoc D0 Q1 D1]
      _ = CommRing.add Q0 (CommRing.add (CommRing.add Q1 D0) D1) := by rw [CommRing.add_comm D0 Q1]
      _ = CommRing.add Q0 (CommRing.add Q1 (CommRing.add D0 D1)) := by rw [CommRing.add_assoc Q1 D0 D1]
      _ = CommRing.add (CommRing.add Q0 Q1) (CommRing.add D0 D1) := (CommRing.add_assoc Q0 Q1 _).symm
  rw [hReord, hSumA]
  show CommRing.add (CommRing.mul (CommRing.add hk0 hk1) (CommRing.add a0 a1))
                    (CommRing.add (CommRing.mul nhk0 d) (CommRing.mul nhk1 d)) = _
  rw [← CommRing.right_distrib nhk0 nhk1 d, hNhk]

end BiVineProof
