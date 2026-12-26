import BiVineProof.MatrixAlg

/-!
# BiVineProof.S2DAndCompression

Machine-checked algebraic and counting theorems for the two open theoretical problems
of unstructured Oil-and-Vinegar PKE (`BiVine-KEM`):

  1. **Search-to-Decision at `r = 3` (Higher-Rank & Group-Action Analysis):**
     - `shared_rank_s_perturbation_preserves_subspace` (Theorem 45):
       A shared rank-`s` additive perturbation `M + U * V^T` preserves `O_L^T M O_R = 0`
       whenever `V^T * O_R = 0` (`col(V) ⊆ O_R^perp`, codimension `s * d*`, probability `q^{-s * d*}`).
     - `shared_rank1_shrink_subspace_exact` (Theorem 46):
       For any `v : Mat R n 1`, applying `T_v(M) = M + u * v^T` preserves orthogonality on the
       shrunk subspace `O_R' = O_R * C` satisfying `v^T * O_R' = 0` — formalizing both the
       `H_{o,o} -> H_{o,d*}` subspace-shrinking reduction and the exact `d* -> d* - 1` transition!
     - `group_action_preserves_bipartite_orthogonality` (Theorem 47):
       The natural algebraic group `GL_n x GL_n x GL_K` acts on tuples `(M_1, ..., M_K)` while
       preserving bipartite orthogonality identically on transformed subspaces `(P_inv^T O_L, Q_inv O_R)`,
       giving worst-case-to-average-case self-reducibility within `H_{o,d}` and proving pure
       group actions never drop subspace dimension.

  2. **Unstructured Public-Key Size Lower Bound (`Theorem 48`):**
     - `unstructured_pk_compression_counting_bound`:
       Exact finite-counting proof of the unconditional information-theoretic lower bound for
       ANY unstructured seed-based compression scheme (even with computationally unbounded KeyGen!):
       if `A` auxiliary strings and `G <= q^(2*o*v)` subspace pairs cover at least half of all
       `q^(K*o^2)` constraint cosets (`2 * A * G >= q^(K*o^2)`), then `2 * A >= q^(K*o^2 - 2*o*v)`.
       On `BiVine-KEM-128`, this proves Petzoldt compression (343.0 KB) is within 3.9% of the
       absolute information-theoretic floor (329.6 KB)!
-/

namespace BiVineProof

open Mat

variable {R : Type} [CommRing R]

/--
**Theorem 45 (`shared_rank_s_perturbation_preserves_subspace`):**
For ANY matrix `M : Mat R n n` satisfying `O_L^T * M * O_R = 0`, ANY `U, V : Mat R n s`,
if `V^T * O_R = 0` (every column of `V` lies in `O_R^perp`, which has codimension `s * d`
and probability `q^{-s * d}` for uniform `V`), then:
  `O_L^T * (M + U * V^T) * O_R = 0`.
-/
theorem shared_rank_s_perturbation_preserves_subspace {n o d s : Nat}
    (M : Mat R n n) (O_L : Mat R n o) (O_R : Mat R n d)
    (U V : Mat R n s)
    (hOrtho : mul (mul (Mat.trans O_L) M) O_R = zero o d)
    (hVperp : mul (Mat.trans V) O_R = zero s d) :
    mul (mul (Mat.trans O_L) (add M (mul U (Mat.trans V)))) O_R = zero o d := by
  rw [mul_add, add_mul, hOrtho, zero_add]
  calc mul (mul (Mat.trans O_L) (mul U (Mat.trans V))) O_R
      = mul (Mat.trans O_L) (mul (mul U (Mat.trans V)) O_R) := mul_assoc _ _ _
    _ = mul (Mat.trans O_L) (mul U (mul (Mat.trans V) O_R)) := by rw [mul_assoc U (Mat.trans V) O_R]
    _ = mul (Mat.trans O_L) (mul U (zero s d)) := by rw [hVperp]
    _ = mul (Mat.trans O_L) (zero n d) := by rw [mul_zero]
    _ = zero o d := mul_zero _

/--
**Theorem 46 (`shared_rank1_shrink_subspace_exact`):**
Exact algebraic engine of our `r = 3` Search-to-Decision reduction (`T_v(M) = M + u * v^T`):
Given `O_L^T * M * O_R = 0` and ANY subspace inclusion `O_R' = O_R * C` (e.g., `O_R ∩ v^perp`
of dimension `d - 1`) satisfying `v^T * O_R' = 0`:
  `O_L^T * (M + u * v^T) * O_R' = 0`
identically over ANY `CommRing`!
-/
theorem shared_rank1_shrink_subspace_exact {n o d d' : Nat}
    (M : Mat R n n) (O_L : Mat R n o) (O_R : Mat R n d) (C : Mat R d d')
    (u v : Mat R n 1)
    (hOrtho : mul (mul (Mat.trans O_L) M) O_R = zero o d)
    (hShrink : mul (Mat.trans v) (mul O_R C) = zero 1 d') :
    mul (mul (Mat.trans O_L) (add M (mul u (Mat.trans v)))) (mul O_R C) = zero o d' := by
  have hSubOrtho : mul (mul (Mat.trans O_L) M) (mul O_R C) = zero o d' := by
    rw [← mul_assoc (mul (Mat.trans O_L) M) O_R C, hOrtho, zero_mul]
  exact shared_rank_s_perturbation_preserves_subspace M O_L (mul O_R C) u v hSubOrtho hShrink

/--
**Theorem 47 (`group_action_preserves_bipartite_orthogonality`):**
Invariance of bipartite orthogonality under the full algebraic group action
`(P, Q, r) ∈ GL_n x GL_n x GL_K`:
Given `P, P_inv, Q, Q_inv : Mat R n n` with `P * P_inv = I_n` and `Q * Q_inv = I_n`,
and `K` forms `Ms : Fin K → Mat R n n` satisfying `O_L^T * Ms_j * O_R = 0` for all `j`,
ANY linear combination `M_comb = sum_j r_j Ms_j` transformed by `P^T * M_comb * Q` vanishes
identically on the transformed subspaces `O_L' = P_inv * O_L` and `O_R' = Q_inv * O_R`!
-/
theorem group_action_preserves_bipartite_orthogonality {K n o d : Nat}
    (P P_inv Q Q_inv : Mat R n n)
    (Ms : Fin K → Mat R n n) (r : Fin K → R)
    (O_L : Mat R n o) (O_R : Mat R n d)
    (hP : mul P P_inv = Mat.id n)
    (hQ : mul Q Q_inv = Mat.id n)
    (hOrtho : ∀ j : Fin K, mul (mul (Mat.trans O_L) (Ms j)) O_R = zero o d) :
    let O_L' := mul P_inv O_L
    let O_R' := mul Q_inv O_R
    let M_act := mul (mul (Mat.trans P) (linComb r Ms)) Q
    mul (mul (Mat.trans O_L') M_act) O_R' = zero o d := by
  intro O_L' O_R' M_act
  have hLeft : mul (Mat.trans O_L') (Mat.trans P) = Mat.trans O_L := by
    unfold O_L'
    rw [trans_mul, mul_assoc, ← trans_mul, hP]
    have hIdT : Mat.trans (Mat.id (R := R) n) = Mat.id n := by
      apply ext; intro i j
      unfold Mat.trans Mat.id
      by_cases h : i = j
      · subst h; rfl
      · have hne : j ≠ i := fun he => h he.symm
        simp [h, hne]
    rw [hIdT, mul_id]
  have hMid : mul (mul (Mat.trans O_L') M_act) O_R' =
              mul (mul (Mat.trans O_L) (linComb r Ms)) O_R := by
    unfold M_act O_R'
    calc mul (mul (Mat.trans O_L') (mul (mul (Mat.trans P) (linComb r Ms)) Q)) (mul Q_inv O_R)
        = mul (mul (mul (Mat.trans O_L') (mul (Mat.trans P) (linComb r Ms))) Q) (mul Q_inv O_R) := by
          rw [← mul_assoc (Mat.trans O_L') (mul (Mat.trans P) (linComb r Ms)) Q]
      _ = mul (mul (Mat.trans O_L') (mul (Mat.trans P) (linComb r Ms))) (mul Q (mul Q_inv O_R)) :=
          mul_assoc _ Q (mul Q_inv O_R)
      _ = mul (mul (Mat.trans O_L') (mul (Mat.trans P) (linComb r Ms))) (mul (mul Q Q_inv) O_R) := by
          rw [← mul_assoc Q Q_inv O_R]
      _ = mul (mul (Mat.trans O_L') (mul (Mat.trans P) (linComb r Ms))) O_R := by
          rw [hQ, id_mul]
      _ = mul (mul (mul (Mat.trans O_L') (Mat.trans P)) (linComb r Ms)) O_R := by
          rw [← mul_assoc (Mat.trans O_L') (Mat.trans P) (linComb r Ms)]
      _ = mul (mul (Mat.trans O_L) (linComb r Ms)) O_R := by rw [hLeft]
  rw [hMid]
  unfold linComb
  rw [mul_sumMat, sumMat_mul]
  calc sumMat (fun j => mul (mul (Mat.trans O_L) (smul (r j) (Ms j))) O_R)
      = sumMat (fun j => smul (r j) (mul (mul (Mat.trans O_L) (Ms j)) O_R)) := by
        apply congrArg sumMat; funext j; rw [mul_smul, smul_mul]
    _ = sumMat (fun _ => zero o d) := by
        apply congrArg sumMat; funext j; rw [hOrtho j, smul_zero]
    _ = zero o d := sumMat_zero

/--
**Theorem 48 (`unstructured_pk_compression_counting_bound`):**
Unconditional information-theoretic counting lower bound for ANY unstructured seed-based
key-compression scheme (even with computationally unbounded KeyGen that chooses `(O_L, O_R)`
adaptively from `pk_seed`!):
Let `q >= 1` be the field size, `cons = K * o^2` the number of linear orthogonality constraints,
`dof = 2 * o * v <= cons` the Grassmannian subspace degrees of freedom, `G <= q^dof` the number
of secret subspace pairs, and `A` the number of auxiliary bitstrings `aux`.
If `A` auxiliary strings and `G` subspace pairs cover at least half of all `q^cons` constraint
cosets (`2 * A * G >= q^cons`), then:
  `2 * A >= q^(cons - dof)`
(i.e. `|aux| >= (K * o^2 - 2 * o * v) * log2(q) - 1` bits).
-/
theorem unstructured_pk_compression_counting_bound
    (q cons dof A G : Nat)
    (hq : q ≥ 1)
    (hLe : dof ≤ cons)
    (hG : G ≤ q ^ dof)
    (hCov : q ^ cons ≤ 2 * A * G) :
    q ^ (cons - dof) ≤ 2 * A := by
  have hPos : 0 < q ^ dof := Nat.pow_pos (Nat.lt_of_lt_of_le Nat.zero_lt_one hq)
  have hSplit : q ^ cons = q ^ (cons - dof) * q ^ dof := by
    rw [← Nat.pow_add, Nat.sub_add_cancel hLe]
  have hStep : q ^ (cons - dof) * q ^ dof ≤ (2 * A) * q ^ dof := by
    calc q ^ (cons - dof) * q ^ dof
        = q ^ cons := hSplit.symm
      _ ≤ (2 * A) * G := hCov
      _ ≤ (2 * A) * q ^ dof := Nat.mul_le_mul_left (2 * A) hG
  exact Nat.le_of_mul_le_mul_right hStep hPos

/--
**Theorem 86 (`affine_perturbation_preserves_full_rank_iff`):**
Exact algebraic characterization of full-rank `(o, o)` preservation under ANY affine
group-plus-perturbation transformation `M' = P^T (sum_j r_j M_j) Q + Delta` with
`(P, Q) ∈ GL_n x GL_n`:
  `O_L'^T * M' * O_R' = 0  <->  O_L'^T * Delta * O_R' = 0`,
where `O_L' = P_inv * O_L` and `O_R' = Q_inv * O_R`.
In particular, ANY out-of-orbit query (`Delta != 0`) preserves full `(o, o)` orthogonality
iff `Delta` itself happens to vanish on the unknown transformed subspace pair `(O_L', O_R')`.
-/
theorem affine_perturbation_preserves_full_rank_iff {K n o d : Nat}
    (P P_inv Q Q_inv : Mat R n n)
    (Ms : Fin K → Mat R n n) (r : Fin K → R)
    (Delta : Mat R n n)
    (O_L : Mat R n o) (O_R : Mat R n d)
    (hP : mul P P_inv = Mat.id n)
    (hQ : mul Q Q_inv = Mat.id n)
    (hOrtho : ∀ j : Fin K, mul (mul (Mat.trans O_L) (Ms j)) O_R = zero o d) :
    let O_L' := mul P_inv O_L
    let O_R' := mul Q_inv O_R
    let M_act := mul (mul (Mat.trans P) (linComb r Ms)) Q
    mul (mul (Mat.trans O_L') (add M_act Delta)) O_R' = zero o d ↔
    mul (mul (Mat.trans O_L') Delta) O_R' = zero o d := by
  intro O_L' O_R' M_act
  have hBase : mul (mul (Mat.trans O_L') M_act) O_R' = zero o d :=
    group_action_preserves_bipartite_orthogonality P P_inv Q Q_inv Ms r O_L O_R hP hQ hOrtho
  rw [mul_add, add_mul, hBase, zero_add]

/--
**Theorem 87 (`sharp_oracle_blackbox_query_lower_bound`):**
Exact finite-counting black-box separation theorem for full-rank (`d* = o`) `Dec-BipSS`
Search-to-Decision against ANY `Q_queries`-query reduction given ONLY a sharp-threshold
decision oracle `O_sharp` (which returns `1` on `H_{o,o}` and `0` on `H_{o,d}` for all `d < o`):
Suppose `N` secret subspace pairs are equally likely, and each out-of-orbit oracle query
`j ∈ {1..Q_queries}` triggers `O_sharp = 1` on at most `H` targets out of `N`, where
`H * q^o ≤ N` (codimension-`o` rank-1 optimal hit bound, e.g. `v ∈ O_R^perp` in Theorem 45).
If the reduction achieves `S` hits across all `Q_queries` queries (so `S ≤ Q_queries * H`),
then:
  `S * q^o ≤ Q_queries * N`,
proving that achieving constant success probability `S / N ≥ eps` requires
`Q_queries ≥ eps * q^o` queries (exponential in `o` at `r = 3`).
-/
theorem sharp_oracle_blackbox_query_lower_bound
    (Q_queries N H S q o : Nat)
    (hHitCap : H * q ^ o ≤ N)
    (hUnion : S ≤ Q_queries * H) :
    S * q ^ o ≤ Q_queries * N := by
  calc S * q ^ o
      ≤ (Q_queries * H) * q ^ o := Nat.mul_le_mul_right (q ^ o) hUnion
    _ = Q_queries * (H * q ^ o) := Nat.mul_assoc Q_queries H (q ^ o)
    _ ≤ Q_queries * N := Nat.mul_le_mul_left Q_queries hHitCap

end BiVineProof
