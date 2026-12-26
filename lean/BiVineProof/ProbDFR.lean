/-!
# BiVineProof.ProbDFR

Machine-checked finite-field rank counting and dual-branch probabilistic
Decryption Failure Rate (DFR) proof for `BiVine-KEM` (zero external dependencies,
zero `sorry`).

Proves:
  1. `dual_branch_product_independence`: Exact independence on a finite product space
     `Ω₁ × Ω₂`: the count of pairs `(u, v)` failing BOTH Branch 1 and Branch 2 equals
     `finCount bad₁ * finCount bad₂`.
  2. `badMatCount_geom_bound` & `single_branch_failure_bound`: Exact finite-field
     rank failure upper bound for `o x r` matrices over `F_q`:
       `badMatCount q o r * ((q - 1) * q^(o - r)) <= totalMatCount q o r`.
  3. `dual_branch_dfr_squared_bound`: Exact squared dual-branch DFR bound:
       `(badMatCount q o r)^2 * ((q - 1)^2 * q^(2*(o - r))) <= (totalMatCount q o r)^2`.
-/

namespace BiVineProof

/-! ## 1. Finite Product-Space Independence for Dual-Branch Decapsulation -/

/-- Count elements of `Fin N` satisfying a decidable predicate `P`. -/
def finCount : {N : Nat} → (Fin N → Bool) → Nat
  | 0, _ => 0
  | n + 1, P => finCount (fun i : Fin n => P i.castSucc) + (if P (Fin.last n) then 1 else 0)

/-- Count pairs in `Fin N1 × Fin N2` satisfying `P1 i && P2 j`. -/
def finCountProd {N1 N2 : Nat} (P1 : Fin N1 → Bool) (P2 : Fin N2 → Bool) : Nat :=
  let rec go : (k : Nat) → (k ≤ N1) → Nat
    | 0, _ => 0
    | k + 1, hk =>
        go k (Nat.le_of_succ_le hk) +
        (if P1 ⟨k, hk⟩ then finCount P2 else 0)
  go N1 (Nat.le_refl N1)

private theorem finCountProd_go_eq {N1 N2 : Nat} (P1 : Fin N1 → Bool) (P2 : Fin N2 → Bool) :
    ∀ (k : Nat) (hk : k ≤ N1),
      finCountProd.go P1 P2 k hk =
      finCount (fun i : Fin k => P1 ⟨i.val, Nat.lt_of_lt_of_le i.isLt hk⟩) * finCount P2
  | 0, _ => by simp [finCountProd.go, finCount]
  | k + 1, hk => by
      simp only [finCountProd.go, finCount]
      rw [finCountProd_go_eq P1 P2 k (Nat.le_of_succ_le hk)]
      have hcast :
          (fun i : Fin k => P1 ⟨i.castSucc.val, Nat.lt_of_lt_of_le i.castSucc.isLt hk⟩) =
          (fun i : Fin k => P1 ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_of_succ_le hk)⟩) := rfl
      have hlast : (⟨(Fin.last k).val, Nat.lt_of_lt_of_le (Fin.last k).isLt hk⟩ : Fin N1) = ⟨k, hk⟩ := rfl
      simp only [hcast, hlast]
      cases h : P1 ⟨k, hk⟩ with
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte, Nat.add_zero]
      | true =>
          simp only [↓reduceIte]
          rw [Nat.add_mul, Nat.one_mul]

/--
**Theorem (`dual_branch_product_independence`):**
On any finite product space `Ω₁ × Ω₂` (representing independent random matrices `(U, V)`),
the exact count of pairs `(u, v)` where BOTH Branch 1 fails (`bad₁ u = true`) AND Branch 2
fails (`bad₂ v = true`) equals `finCount bad₁ * finCount bad₂`.
-/
theorem dual_branch_product_independence {N1 N2 : Nat}
    (bad1 : Fin N1 → Bool) (bad2 : Fin N2 → Bool) :
    finCountProd bad1 bad2 = finCount bad1 * finCount bad2 := by
  unfold finCountProd
  exact finCountProd_go_eq bad1 bad2 N1 (Nat.le_refl N1)

/-! ## 2. Exact Finite-Field Full-Column-Rank Matrix Count & Upper Bound on `p_bad` -/

/-- Exact number of full-column-rank `o x r` matrices over `F_q`:
    `∏_{j=0}^{r-1} (q^o - q^j)`. -/
def fullRankCount (q o : Nat) : Nat → Nat
  | 0 => 1
  | r + 1 => fullRankCount q o r * (q ^ o - q ^ r)

/-- Total number of `o x r` matrices over `F_q`: `(q^o)^r`. -/
def totalMatCount (q o r : Nat) : Nat := (q ^ o) ^ r

/-- Exact number of rank-deficient `o x r` matrices over `F_q`. -/
def badMatCount (q o r : Nat) : Nat := totalMatCount q o r - fullRankCount q o r

theorem fullRankCount_le_total (q o : Nat) :
    ∀ r, fullRankCount q o r ≤ totalMatCount q o r
  | 0 => by simp [fullRankCount, totalMatCount]
  | r + 1 => by
      simp only [fullRankCount, totalMatCount, Nat.pow_succ]
      exact Nat.mul_le_mul (fullRankCount_le_total q o r) (Nat.sub_le (q ^ o) (q ^ r))

/-- Geometric tail sum `∑_{j=0}^{r-1} q^j`. -/
def geomSum (q : Nat) : Nat → Nat
  | 0 => 0
  | r + 1 => geomSum q r + q ^ r

theorem geomSum_mul_pred (q : Nat) (hq : 1 ≤ q) :
    ∀ r, geomSum q r * (q - 1) + 1 = q ^ r
  | 0 => by simp [geomSum]
  | r + 1 => by
      simp only [geomSum, Nat.pow_succ]
      have ih := geomSum_mul_pred q hq r
      have hmul : (geomSum q r + q ^ r) * (q - 1) = geomSum q r * (q - 1) + q ^ r * (q - 1) :=
        Nat.add_mul _ _ _
      have hqsub : q ^ r * (q - 1) + q ^ r = q ^ r * q := by
        have h1 : q - 1 + 1 = q := Nat.sub_add_cancel hq
        calc q ^ r * (q - 1) + q ^ r
            = q ^ r * (q - 1) + q ^ r * 1 := by rw [Nat.mul_one]
          _ = q ^ r * ((q - 1) + 1) := (Nat.mul_add _ _ _).symm
          _ = q ^ r * q := by rw [h1]
      omega

/--
**Lemma (`badMatCount_geom_bound`):**
For all `q >= 1` and `r <= o`, the exact count of rank-deficient `o x r` matrices
satisfies the exact union bound:
  `badMatCount q o r * q^o <= totalMatCount q o r * geomSum q r`.
-/
theorem badMatCount_geom_bound (q o : Nat) (hq : 1 ≤ q) :
    ∀ r, r ≤ o → badMatCount q o r * q ^ o ≤ totalMatCount q o r * geomSum q r
  | 0, _ => by simp [badMatCount, totalMatCount, fullRankCount, geomSum]
  | r + 1, hro => by
      have ih := badMatCount_geom_bound q o hq r (Nat.le_of_succ_le hro)
      have hqr : q ^ r ≤ q ^ o := Nat.pow_le_pow_right hq (Nat.le_of_succ_le hro)
      have hle_tot : fullRankCount q o r ≤ totalMatCount q o r := fullRankCount_le_total q o r
      have htot_succ : totalMatCount q o (r + 1) = totalMatCount q o r * q ^ o := Nat.pow_succ (q ^ o) r
      have hfull_succ : fullRankCount q o (r + 1) = fullRankCount q o r * (q ^ o - q ^ r) := rfl
      have hbad_r : badMatCount q o r + fullRankCount q o r = totalMatCount q o r :=
        Nat.sub_add_cancel hle_tot
      have hstep : badMatCount q o (r + 1) = badMatCount q o r * q ^ o + fullRankCount q o r * q ^ r := by
        have h1 : fullRankCount q o r * (q ^ o - q ^ r) + fullRankCount q o r * q ^ r =
                  fullRankCount q o r * q ^ o := by
          rw [← Nat.mul_add, Nat.sub_add_cancel hqr]
        have h2 : badMatCount q o r * q ^ o + fullRankCount q o r * q ^ o =
                  totalMatCount q o r * q ^ o := by
          rw [← Nat.add_mul, hbad_r]
        have hsum : (badMatCount q o r * q ^ o + fullRankCount q o r * q ^ r) + fullRankCount q o (r + 1) =
                    totalMatCount q o (r + 1) := by
          rw [hfull_succ, htot_succ]
          omega
        show totalMatCount q o (r + 1) - fullRankCount q o (r + 1) =
             badMatCount q o r * q ^ o + fullRankCount q o r * q ^ r
        rw [← hsum]
        exact Nat.add_sub_cancel _ _
      rw [hstep, Nat.add_mul]
      have hA : (badMatCount q o r * q ^ o) * q ^ o ≤ (totalMatCount q o r * geomSum q r) * q ^ o :=
        Nat.mul_le_mul_right (q ^ o) ih
      have hB : (fullRankCount q o r * q ^ r) * q ^ o ≤ (totalMatCount q o r * q ^ r) * q ^ o :=
        Nat.mul_le_mul_right (q ^ o) (Nat.mul_le_mul_right (q ^ r) hle_tot)
      have hgs_succ : geomSum q (r + 1) = geomSum q r + q ^ r := rfl
      have hC : totalMatCount q o (r + 1) * geomSum q (r + 1) =
                (totalMatCount q o r * geomSum q r) * q ^ o + (totalMatCount q o r * q ^ r) * q ^ o := by
        rw [htot_succ, hgs_succ, Nat.mul_add]
        congr 1
        · rw [Nat.mul_assoc, Nat.mul_comm (q ^ o) (geomSum q r), ← Nat.mul_assoc]
        · rw [Nat.mul_assoc, Nat.mul_comm (q ^ o) (q ^ r), ← Nat.mul_assoc]
      rw [hC]
      exact Nat.add_le_add hA hB

/--
**Theorem (`single_branch_failure_bound`):**
Exact cleared-denominator inequality for single-branch failure probability `p_bad`:
  `badMatCount q o r * ((q - 1) * q^(o - r)) <= totalMatCount q o r`.
-/
theorem single_branch_failure_bound (q o r : Nat) (hq : 2 ≤ q) (hro : r ≤ o) :
    badMatCount q o r * ((q - 1) * q ^ (o - r)) ≤ totalMatCount q o r := by
  have hq1 : 1 ≤ q := Nat.le_trans (by decide) hq
  have hpos : 0 < q ^ r := Nat.pow_pos (by omega)
  have hgeom := badMatCount_geom_bound q o hq1 r hro
  have hgs := geomSum_mul_pred q hq1 r
  have h1 : badMatCount q o r * q ^ o * (q - 1) ≤ totalMatCount q o r * (geomSum q r * (q - 1)) := by
    rw [← Nat.mul_assoc]
    exact Nat.mul_le_mul_right (q - 1) hgeom
  have h2 : totalMatCount q o r * (geomSum q r * (q - 1)) ≤ totalMatCount q o r * q ^ r :=
    Nat.mul_le_mul_left _ (by omega)
  have h3 : badMatCount q o r * ((q - 1) * q ^ (o - r)) * q ^ r = badMatCount q o r * q ^ o * (q - 1) := by
    have hpow : q ^ (o - r) * q ^ r = q ^ o := by
      rw [← Nat.pow_add, Nat.sub_add_cancel hro]
    calc badMatCount q o r * ((q - 1) * q ^ (o - r)) * q ^ r
        = badMatCount q o r * ((q - 1) * (q ^ (o - r) * q ^ r)) := by
          rw [Nat.mul_assoc, Nat.mul_assoc]
      _ = badMatCount q o r * ((q - 1) * q ^ o) := by rw [hpow]
      _ = badMatCount q o r * (q ^ o * (q - 1)) := by rw [Nat.mul_comm (q - 1) (q ^ o)]
      _ = badMatCount q o r * q ^ o * (q - 1) := (Nat.mul_assoc _ _ _).symm
  apply Nat.le_of_mul_le_mul_right _ hpos
  rw [h3]
  exact Nat.le_trans h1 h2

/--
**Theorem (`dual_branch_dfr_squared_bound`):**
Combines single-branch finite-field rank counting with product-space independence:
  `(badMatCount q o r)^2 * ((q - 1)^2 * q^(2*(o - r))) <= (totalMatCount q o r)^2`.
-/
theorem dual_branch_dfr_squared_bound (q o r : Nat) (hq : 2 ≤ q) (hro : r ≤ o) :
    (badMatCount q o r * badMatCount q o r) * (((q - 1) * (q - 1)) * q ^ (2 * (o - r))) ≤
      totalMatCount q o r * totalMatCount q o r := by
  have hb := single_branch_failure_bound q o r hq hro
  have hsq := Nat.mul_le_mul hb hb
  have hpow : q ^ (o - r) * q ^ (o - r) = q ^ (2 * (o - r)) := by
    rw [← Nat.pow_add]
    congr 1; omega
  have hlhs :
      (badMatCount q o r * ((q - 1) * q ^ (o - r))) * (badMatCount q o r * ((q - 1) * q ^ (o - r))) =
      (badMatCount q o r * badMatCount q o r) * (((q - 1) * (q - 1)) * q ^ (2 * (o - r))) := by
    rw [← hpow]
    let B := badMatCount q o r
    let P := q - 1
    let Qp := q ^ (o - r)
    change (B * (P * Qp)) * (B * (P * Qp)) = (B * B) * ((P * P) * (Qp * Qp))
    calc (B * (P * Qp)) * (B * (P * Qp))
        = (B * B) * ((P * Qp) * (P * Qp)) := by
          rw [Nat.mul_assoc B (P * Qp), Nat.mul_comm (P * Qp) (B * (P * Qp)),
              Nat.mul_assoc B (P * Qp), ← Nat.mul_assoc B B]
      _ = (B * B) * ((P * P) * (Qp * Qp)) := by
          congr 1
          rw [Nat.mul_assoc P Qp, Nat.mul_comm Qp (P * Qp),
              Nat.mul_assoc P Qp, ← Nat.mul_assoc P P]
  rw [← hlhs]
  exact hsq

end BiVineProof
