import BiVineProof.MatrixAlg
import BiVineProof.SecurityComposition

/-!
# BiVineProof.Rank1S2D

Machine-checked algebraic core of the **Un-Enlarged ($v = 0$) Exact Rank-1 Hybrid
Transition Theorem** for Bipartite Secret Subspace $\mathcal{Z}_{\text{bip}}(o; n, K)$:

  1. `rank1_perturbation_preserves_subspace`:
     If a probe vector $b \in R^n$ annihilates $O_R$ ($b^T O_R = 0$), then for ANY
     $a \in R^n$ and ANY $M \in R^{n \times n}$, the un-enlarged rank-1 perturbation
     $M' = M + a b^T$ satisfies $O_L^T M' O_R = O_L^T M O_R$ (preserving $\mathcal{H}_d$
     with ZERO statistical error).
  2. `rank1_perturbation_drops_dim_exact`:
     If $b^T O_R' = 0$ on a $(d-1)$-dimensional subspace $O_R'$ and $b^T e_d = 1$ on the
     complementary direction $e_d$, while $O_L^T M O_R' = 0$ and $O_L^T M e_d = 0$, then
     $M' = M + a b^T$ satisfies:
       - $O_L^T M' O_R' = 0$ (preserves exact $(d-1)$-dimensional subspace $O_R' = O_R \cap b^\perp$), AND
       - $O_L^T M' e_d = O_L^T a$ (replaces the $d$-th zero column with the uniform mask $O_L^T a$,
         transitioning $\mathcal{H}_d \to \mathcal{H}_{d-1}$ identically with ZERO statistical error).
  3. `rank1_hybrid_adjacent_gap`:
     Exact hybrid-existence lemma: any distinguisher with advantage $> o \cdot \varepsilon$
     between $\mathcal{H}_0$ and $\mathcal{H}_o$ must have advantage $> \varepsilon$ on
     some adjacent pair $(\mathcal{H}_{d-1}, \mathcal{H}_d)$.
-/

namespace BiVineProof

variable {R : Type} [CommRing R]

/-- Rank-1 outer product `a * b^T` of column vectors `a, b : Mat R n 1`. -/
def Mat.rank1 {n : Nat} (a b : Mat R n 1) : Mat R n n :=
  Mat.mul a (Mat.trans b)

/--
**Theorem 33 (`rank1_perturbation_preserves_subspace`):**
For ANY `M : Mat R n n`, `O_L : Mat R n o`, `O_R : Mat R n d`, and column vectors
`a, b : Mat R n 1`: if `b^T * O_R = 0` (`b ∈ O_R^⊥`), then
  `O_L^T * (M + a * b^T) * O_R = O_L^T * M * O_R`.
In particular, if `O_L^T * M * O_R = 0`, the un-enlarged (`v = 0`) rank-1 perturbation
`M + a * b^T` preserves the hidden subspace identically!
-/
theorem rank1_perturbation_preserves_subspace {n o d : Nat}
    (M : Mat R n n) (O_L : Mat R n o) (O_R : Mat R n d)
    (a b : Mat R n 1)
    (hb : Mat.mul (Mat.trans b) O_R = Mat.zero 1 d) :
    Mat.mul (Mat.mul (Mat.trans O_L) (Mat.add M (Mat.rank1 a b))) O_R =
    Mat.mul (Mat.mul (Mat.trans O_L) M) O_R := by
  unfold Mat.rank1
  rw [Mat.mul_add, Mat.add_mul]
  have hzero : Mat.mul (Mat.mul (Mat.trans O_L) (Mat.mul a (Mat.trans b))) O_R = Mat.zero o d := by
    rw [← Mat.mul_assoc (Mat.trans O_L) a (Mat.trans b)]
    rw [Mat.mul_assoc (Mat.mul (Mat.trans O_L) a) (Mat.trans b) O_R]
    rw [hb, Mat.mul_zero]
  rw [hzero, Mat.add_zero]

/--
**Theorem 34 (`rank1_perturbation_drops_dim_exact`):**
Exact `v = 0` dimension-drop identity (`H_d -> H_{d-1}`):
Let `O_R' : Mat R n dm1` be a basis of `O_R ∩ b^⊥` (`b^T * O_R' = 0`) and let
`e_d : Mat R n 1` satisfy `b^T * e_d = I_1` (`1`). If `O_L^T * M * O_R' = 0` and
`O_L^T * M * e_d = 0`, then for `M' = M + a * b^T`:
  1. `O_L^T * M' * O_R' = 0` (the `(d-1)`-dimensional subspace is preserved), AND
  2. `O_L^T * M' * e_d = O_L^T * a` (the `d`-th column becomes exact `O_L^T * a`).
-/
theorem rank1_perturbation_drops_dim_exact {n o dm1 : Nat}
    (M : Mat R n n) (O_L : Mat R n o) (O_R' : Mat R n dm1)
    (e_d a b : Mat R n 1)
    (hM_sub : Mat.mul (Mat.mul (Mat.trans O_L) M) O_R' = Mat.zero o dm1)
    (hM_ed : Mat.mul (Mat.mul (Mat.trans O_L) M) e_d = Mat.zero o 1)
    (hb_sub : Mat.mul (Mat.trans b) O_R' = Mat.zero 1 dm1)
    (hb_ed : Mat.mul (Mat.trans b) e_d = Mat.id 1) :
    Mat.mul (Mat.mul (Mat.trans O_L) (Mat.add M (Mat.rank1 a b))) O_R' = Mat.zero o dm1 ∧
    Mat.mul (Mat.mul (Mat.trans O_L) (Mat.add M (Mat.rank1 a b))) e_d =
      Mat.mul (Mat.trans O_L) a := by
  constructor
  · rw [rank1_perturbation_preserves_subspace M O_L O_R' a b hb_sub, hM_sub]
  · unfold Mat.rank1
    rw [Mat.mul_add, Mat.add_mul, hM_ed, Mat.zero_add]
    rw [← Mat.mul_assoc (Mat.trans O_L) a (Mat.trans b)]
    rw [Mat.mul_assoc (Mat.mul (Mat.trans O_L) a) (Mat.trans b) e_d]
    rw [hb_ed, Mat.mul_id]

/--
**Theorem 35 (`rank1_hybrid_adjacent_gap`):**
If a distinguisher `D` has advantage strictly exceeding `o * eps` between `H_0` and `H_o`,
then it CANNOT have advantage `≤ eps` on every adjacent pair `(H_d, H_{d+1})`:
there exists a hybrid index `d : Fin o` with `G.adv D (H d.castSucc) (H d.succ) > eps`.
-/
theorem rank1_hybrid_adjacent_gap (G : GameSpace) {X : Type} (D : G.Adv X)
    (o : Nat) (H : Fin (o + 1) → G.Dist X) (eps : Nat)
    (hAdv : o * eps < G.adv D (H ⟨0, Nat.zero_lt_succ o⟩) (H (Fin.last o))) :
    ¬ (∀ d : Fin o, G.adv D (H d.castSucc) (H d.succ) ≤ eps) := by
  intro hAll
  have hBound := G.adv_hybrid_chain D o H eps hAll
  omega

end BiVineProof
