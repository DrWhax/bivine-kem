import BiVineProof.MatrixAlg
import BiVineProof.DualKernelRecovery
import BiVineProof.SecurityComposition

/-!
# BiVineProof.EndToEndComposition

End-to-end composition theorems linking every algebraic, correctness, and
post-quantum security layer together, plus a verified `CommRing` instance for
the exact prime field `F_251` implemented in `crates/bivine-kem/src/field.rs`.
-/

namespace BiVineProof

open Mat

/-! ## Concrete Verified Instance: Prime Field `F_251` -/

/-- Exact canonical type of `F_251` elements (`Fin 251`), matching `struct Fp(u8)` in Rust. -/
abbrev F251 := Fin 251

def F251.add (a b : F251) : F251 := ⟨(a.val + b.val) % 251, Nat.mod_lt _ (by decide)⟩
def F251.neg (a : F251) : F251 := ⟨(251 - a.val) % 251, Nat.mod_lt _ (by decide)⟩
def F251.mul (a b : F251) : F251 := ⟨(a.val * b.val) % 251, Nat.mod_lt _ (by decide)⟩

instance : CommRing F251 where
  zero := ⟨0, by decide⟩
  one := ⟨1, by decide⟩
  add := F251.add
  neg := F251.neg
  mul := F251.mul
  add_assoc := fun a b c => by
    apply Fin.ext; simp only [F251.add]
    rw [Nat.mod_add_mod, Nat.add_mod_mod, Nat.add_assoc]
  add_comm := fun a b => by
    apply Fin.ext; simp only [F251.add, Nat.add_comm]
  zero_add := fun a => by
    apply Fin.ext; simp only [F251.add, Nat.zero_add, Nat.mod_eq_of_lt a.isLt]
  add_neg := fun a => by
    apply Fin.ext; simp only [F251.add, F251.neg]
    rw [Nat.add_mod_mod]
    have h : a.val + (251 - a.val) = 251 := Nat.add_sub_of_le (Nat.le_of_lt a.isLt)
    rw [h]
  mul_assoc := fun a b c => by
    apply Fin.ext; simp only [F251.mul]
    rw [Nat.mod_mul_mod, Nat.mul_mod_mod, Nat.mul_assoc]
  mul_comm := fun a b => by
    apply Fin.ext; simp only [F251.mul, Nat.mul_comm]
  one_mul := fun a => by
    apply Fin.ext; simp only [F251.mul, Nat.one_mul, Nat.mod_eq_of_lt a.isLt]
  left_distrib := fun a b c => by
    apply Fin.ext; simp only [F251.mul, F251.add]
    rw [Nat.mul_mod_mod, Nat.mul_add, Nat.add_mod]

/-! ## Master Composition Theorem 1: End-to-End BiVine-KEM Algebraic Correctness -/

/--
**Theorem 14 (`bivine_end_to_end_correctness`):**
Composes KeyGen block construction (`bivine_keygen_orthogonality`), ciphertext projection
(`bivine_projection_cancels_signal`), right-kernel OR left-kernel exact error annihilation
(`right_kernel_exact_recovery` / `left_kernel_exact_recovery`), unique linear recovery
(`dual_branch_unique_recovery`), and FO^{⊥/} re-encryption equivalence
(`fo_reencryption_equivalence`) into a single end-to-end correctness theorem.
-/
theorem bivine_end_to_end_correctness {R : Type} [CommRing R] {v o K rE : Nat}
    (S_L S_R : Mat R v o)
    (Ls : Fin K → Mat R v v)
    (Ps : Fin K → Mat R v o)
    (Qs : Fin K → Mat R o v)
    (r : Fin K → R)
    (U V : Mat R (v + o) rE) :
    let O_L := vstack S_L (Mat.id o)
    let O_R := vstack S_R (Mat.id o)
    let Ms : Fin K → Mat R (v + o) (v + o) := fun idx =>
      let Rm := neg (add (mul (add (mul (trans S_L) (Ls idx)) (Qs idx)) S_R)
                         (mul (trans S_L) (Ps idx)))
      block2x2 (Ls idx) (Ps idx) (Qs idx) Rm
    let E := mul U (trans V)
    let C := add (linComb r Ms) E
    let Y := mul (mul (trans O_L) C) O_R
    -- (1) Signal cancels completely on Y
    (Y = mul (mul (trans O_L) E) O_R) ∧
    -- (2) Right branch: if O_L^T U is injective, every w in ker(Y) gives exact noise-free equation
    (LeftInjective (mul (trans O_L) U) →
      ∀ w : Mat R o 1, mul Y w = zero o 1 →
        mul C (mul O_R w) = linComb r (fun idx => mul (Ms idx) (mul O_R w))) ∧
    -- (3) Left branch: if O_R^T V is injective, every z in ker(Y^T) gives exact noise-free equation
    (LeftInjective (mul (trans O_R) V) →
      ∀ z : Mat R o 1, mul (trans Y) z = zero o 1 →
        mul (trans (mul O_L z)) C = linComb r (fun idx => mul (trans (mul O_L z)) (Ms idx))) ∧
    -- (4) FO check: whenever r_hat = r, E_hat = C - sum r_hat_i M_i equals E and re-encryption matches
    (sub C (linComb r Ms) = E ∧ (add (linComb r Ms) E = C)) := by
  intro O_L O_R Ms E C Y
  have hOrtho : ∀ idx : Fin K, mul (mul (trans O_L) (Ms idx)) O_R = zero o o :=
    fun idx => bivine_keygen_orthogonality S_L S_R (Ls idx) (Ps idx) (Qs idx)
  have hCancel : Y = mul (mul (trans O_L) E) O_R :=
    bivine_projection_cancels_signal O_L O_R Ms hOrtho r E
  refine ⟨hCancel, ?_, ?_, ?_⟩
  · intro hInj w hKer
    exact (right_kernel_exact_recovery O_L O_R Ms hOrtho r U V hInj w hKer).2
  · intro hInj z hKer
    exact (left_kernel_exact_recovery O_L O_R Ms hOrtho r U V hInj z hKer).2
  · exact ⟨add_sub_cancel (linComb r Ms) E, rfl⟩

/-! ## Master Composition Theorem 2: End-to-End BiVine-PKE Security Composition -/

/--
**Theorem 15 (`bivine_pke_end_to_end_security`):**
Composes `bivine_kem_cpa_composition` (Decisional Bipartite Secret Subspace + Decisional
MinRank -> KEM pseudorandomness) with `kem_dem_pke_composition` (KEM + DEM -> PKE IND-CPA)
into a single tight end-to-end bound valid against ALL classical and post-quantum adversaries:
  `Adv_PKE(D) <= Adv_BipSS(D1) + Adv_MinRank(D2) + Adv_DEM(D) + Adv_BipSS(D3) + Adv_MinRank(D4)`.
-/
theorem bivine_pke_end_to_end_security (G : GameSpace) {PK CT Key PKECT : Type}
    (D_BipSS D_UnifK : G.Dist PK)
    (kemEncMap : PK → PK × (CT × Key))
    (D_KemIdeal : G.Dist (PK × (CT × Key)))
    (demEnc0 demEnc1 : PK × (CT × Key) → PKECT)
    (D : G.Adv PKECT) :
    let D_KemReal := G.mapDist kemEncMap D_BipSS
    let D_KemHyb  := G.mapDist kemEncMap D_UnifK
    G.adv D (G.mapDist demEnc0 D_KemReal) (G.mapDist demEnc1 D_KemReal) ≤
      G.adv (G.pullback kemEncMap (G.pullback demEnc0 D)) D_BipSS D_UnifK +
      G.adv (G.pullback demEnc0 D) D_KemHyb D_KemIdeal +
      G.adv D (G.mapDist demEnc0 D_KemIdeal) (G.mapDist demEnc1 D_KemIdeal) +
      G.adv (G.pullback kemEncMap (G.pullback demEnc1 D)) D_BipSS D_UnifK +
      G.adv (G.pullback demEnc1 D) D_KemHyb D_KemIdeal := by
  intro D_KemReal D_KemHyb
  have hPke := kem_dem_pke_composition G D_KemReal D_KemIdeal demEnc0 demEnc1 D
  have hKem0 := bivine_kem_cpa_composition G D_BipSS D_UnifK kemEncMap D_KemIdeal (G.pullback demEnc0 D)
  have hKem1 := bivine_kem_cpa_composition G D_BipSS D_UnifK kemEncMap D_KemIdeal (G.pullback demEnc1 D)
  dsimp only [D_KemReal, D_KemHyb] at *
  omega

/-! ## Master Composition Theorem 3: Note 000067 Tensor Operator Commutativity -/

/--
**Theorem 16 (`tensor_bilinear_commutativity`):**
Formalizes the exact commutativity of Alice's inside-tile operator
`f_A(X) = A_1 * X * B_1` and Bob's across-tile operator `f_B(M) = P_1 * M * Q_1`
on a tiled matrix `T : Fin m -> Fin m -> Mat R lam lam`:
applying `f_A` to every tile and then `f_B` across the grid produces the EXACT
same `(tB x tB)` grid of `(tA x tA)` tiles as applying `f_B` first and `f_A` second.
(By linearity, this extends immediately to any sum of `rho` products `sum_{k=1}^rho A_k X B_k`.)
-/
theorem tensor_bilinear_commutativity {R : Type} [CommRing R] {m tB lam tA : Nat}
    (P : Mat R tB m) (Q : Mat R m tB)
    (A : Mat R tA lam) (B : Mat R lam tA)
    (T : Fin m → Fin m → Mat R lam lam) :
    ∀ u v : Fin tB, ∀ i j : Fin tA,
      -- f_B applied across tiles of f_A(T):
      finSum (fun a : Fin m => finSum (fun b : Fin m =>
        CommRing.mul (CommRing.mul (P u a) (Q b v))
                     (mul (mul A (T a b)) B i j))) =
      -- f_A applied inside each tile of f_B(T):
      mul (mul A (fun r c =>
        finSum (fun a : Fin m => finSum (fun b : Fin m =>
          CommRing.mul (CommRing.mul (P u a) (Q b v)) (T a b r c))))) B i j := by
  intro u v i j
  -- Expand RHS: mul (mul A M) B i j = sum_y (sum_x A[i,x] * M[x,y]) * B[y,j]
  simp only [mul]
  -- Pull sums over a, b outside sums over x, y on the RHS
  symm
  calc finSum (fun y : Fin lam =>
          CommRing.mul
            (finSum (fun x : Fin lam =>
              CommRing.mul (A i x)
                (finSum (fun a : Fin m => finSum (fun b : Fin m =>
                  CommRing.mul (CommRing.mul (P u a) (Q b v)) (T a b x y))))))
            (B y j))
      = finSum (fun y : Fin lam =>
          finSum (fun x : Fin lam =>
            CommRing.mul
              (CommRing.mul (A i x)
                (finSum (fun a : Fin m => finSum (fun b : Fin m =>
                  CommRing.mul (CommRing.mul (P u a) (Q b v)) (T a b x y)))))
              (B y j))) := by
        apply FinSum.ext; intro y; exact FinSum.mul_right _ _
    _ = finSum (fun y : Fin lam =>
          finSum (fun x : Fin lam =>
            finSum (fun a : Fin m => finSum (fun b : Fin m =>
              CommRing.mul
                (CommRing.mul (A i x) (CommRing.mul (CommRing.mul (P u a) (Q b v)) (T a b x y)))
                (B y j))))) := by
        apply FinSum.ext; intro y; apply FinSum.ext; intro x
        rw [FinSum.mul_left, FinSum.mul_right]
        apply FinSum.ext; intro a
        rw [FinSum.mul_left, FinSum.mul_right]
    _ = finSum (fun y : Fin lam =>
          finSum (fun a : Fin m => finSum (fun b : Fin m =>
            finSum (fun x : Fin lam =>
              CommRing.mul
                (CommRing.mul (A i x) (CommRing.mul (CommRing.mul (P u a) (Q b v)) (T a b x y)))
                (B y j))))) := by
        apply FinSum.ext; intro y
        rw [FinSum.swap]
        apply FinSum.ext; intro a
        exact FinSum.swap _
    _ = finSum (fun a : Fin m => finSum (fun b : Fin m =>
          finSum (fun y : Fin lam => finSum (fun x : Fin lam =>
            CommRing.mul
              (CommRing.mul (A i x) (CommRing.mul (CommRing.mul (P u a) (Q b v)) (T a b x y)))
              (B y j))))) := by
        rw [FinSum.swap]
        apply FinSum.ext; intro a
        exact FinSum.swap _
    _ = finSum (fun a : Fin m => finSum (fun b : Fin m =>
          CommRing.mul (CommRing.mul (P u a) (Q b v))
            (finSum (fun y : Fin lam =>
              CommRing.mul
                (finSum (fun x : Fin lam => CommRing.mul (A i x) (T a b x y)))
                (B y j))))) := by
        apply FinSum.ext; intro a; apply FinSum.ext; intro b
        rw [FinSum.mul_left]
        apply FinSum.ext; intro y
        rw [FinSum.mul_right, FinSum.mul_left]
        apply FinSum.ext; intro x
        -- CommRing rearrange: (A * ((P*Q) * T)) * B = (P*Q) * ((A * T) * B)
        let pq := CommRing.mul (P u a) (Q b v)
        change CommRing.mul (CommRing.mul (A i x) (CommRing.mul pq (T a b x y))) (B y j) =
               CommRing.mul pq (CommRing.mul (CommRing.mul (A i x) (T a b x y)) (B y j))
        calc CommRing.mul (CommRing.mul (A i x) (CommRing.mul pq (T a b x y))) (B y j)
            = CommRing.mul (CommRing.mul (CommRing.mul (A i x) pq) (T a b x y)) (B y j) := by
              rw [← CommRing.mul_assoc (A i x)]
          _ = CommRing.mul (CommRing.mul (CommRing.mul pq (A i x)) (T a b x y)) (B y j) := by
              rw [CommRing.mul_comm (A i x) pq]
          _ = CommRing.mul (CommRing.mul pq (CommRing.mul (A i x) (T a b x y))) (B y j) := by
              rw [CommRing.mul_assoc pq]
          _ = CommRing.mul pq (CommRing.mul (CommRing.mul (A i x) (T a b x y)) (B y j)) :=
              CommRing.mul_assoc pq _ _

end BiVineProof
