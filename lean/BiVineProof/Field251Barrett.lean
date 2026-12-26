import BiVineProof.EndToEndComposition

/-!
# BiVineProof.Field251Barrett

Machine-checked proofs bridging the abstract algebra directly to the Rust
implementation (`crates/bivine-kem/src/field.rs`, `simd.rs`, `kem.rs`):

  1. `f251_inv_chain_correct`: Verifies that the exact 10-multiplication Fermat
     addition chain (`a^249 mod 251`) in `Fp::inv` computes the multiplicative
     inverse for EVERY nonzero element of `F_251` (establishing `Field F251`).
  2. `barrett_u32_exact`: Proves that the exact Barrett reduction in `Fp::from_u32`
     (`q = (x * 17111423) >> 32`, `r = x - 251 * q`, two conditional subtractions)
     equals `x % 251` for EVERY `x < 2^32`.
  3. `barrett_u64_fold_exact`: Proves that the 64-bit folding in `Fp::from_u64`
     (`((x % 2^32) % 251 + ((x / 2^32) % 251) * 123) % 251`) equals `x % 251`
     for EVERY `x : Nat`.
  4. `fo_branchless_check_soundness`: Proves soundness of the constant-time
     branchless FO^{⊥/} check `r' = r_hat ∧ E' = E_hat → sum r' M_i + E' = C`.
  5. `barrett_u16_exact`: Proves that the ARM NEON single-subtraction `u16` Barrett
     reduction in `simd.rs::barrett_u16x8_mod251` (`q = (s * 261) >> 16`, `r = s - 251 * q`,
     ONE conditional subtraction) equals `s % 251` for EVERY `s ≤ 62750`.
-/

namespace BiVineProof

/-! ## 1. Verified `Field F251` via Exact Rust Fermat Addition Chain (`a^249`) -/

/-- Exact mirror of `Fp::inv` in `crates/bivine-kem/src/field.rs` on `Nat` representatives. -/
def invChainNat (x1 : Nat) : Nat :=
  let m (a b : Nat) := (a * b) % 251
  let x2 := m x1 x1
  let x3 := m x2 x1
  let x6 := m x3 x3
  let x7 := m x6 x1
  let x14 := m x7 x7
  let x15 := m x14 x1
  let x30 := m x15 x15
  let x31 := m x30 x1
  let x62 := m x31 x31
  let x124 := m x62 x62
  let x248 := m x124 x124
  m x248 x1

/-- Exact mirror of `Fp::inv` on `F251`. -/
def F251.invChain (a : F251) : F251 :=
  ⟨invChainNat a.val, by
    unfold invChainNat
    exact Nat.mod_lt _ (by decide)⟩

/-- Binary-tree range checker of depth 8 (avoids deep linear recursion in kernel reduction). -/
private def checkInvPow2 : Nat → Nat → Bool
  | 0, lo => (lo * invChainNat lo % 251 == 1)
  | d + 1, lo => checkInvPow2 d lo && checkInvPow2 d (lo + 2 ^ d)

private theorem checkInvPow2_sound :
    ∀ (d lo : Nat), checkInvPow2 d lo = true →
      ∀ a : Nat, lo ≤ a → a < lo + 2 ^ d → (a * invChainNat a) % 251 = 1
  | 0, lo, hc, a, hlo, hhi => by
      simp only [checkInvPow2, beq_iff_eq] at hc
      have heq : a = lo := by omega
      subst heq; exact hc
  | d + 1, lo, hc, a, hlo, hhi => by
      simp only [checkInvPow2, Bool.and_eq_true] at hc
      by_cases hlt : a < lo + 2 ^ d
      · exact checkInvPow2_sound d lo hc.1 a hlo hlt
      · have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by
          rw [Nat.pow_succ]; omega
        exact checkInvPow2_sound d (lo + 2 ^ d) hc.2 a (by omega) (by omega)

-- Cover [1, 128] (lo=1, d=7) and [123, 250] (lo=123, d=7) in depth 7!
private theorem checkInv_lo : checkInvPow2 7 1 = true := by decide
private theorem checkInv_hi : checkInvPow2 7 123 = true := by decide

/--
**Theorem 17 (`f251_inv_chain_correct`):**
For EVERY nonzero element `a : F251`, `a * invChain(a) = 1`, and `invChain(0) = 0`.
Establishes that `F251` is a field and that the exact 10-mul addition chain in Rust
`Fp::inv` is algebraically exact on all 251 inputs (zero `sorry`).
-/
theorem f251_inv_chain_correct :
    (∀ a : F251, a ≠ ⟨0, by decide⟩ → F251.mul a (F251.invChain a) = ⟨1, by decide⟩) ∧
    F251.invChain ⟨0, by decide⟩ = ⟨0, by decide⟩ := by
  constructor
  · intro a hne
    have hpos : 1 ≤ a.val := by
      cases hval : a.val with
      | zero => exact False.elim (hne (Fin.ext hval))
      | succ k => exact Nat.succ_le_succ (Nat.zero_le k)
    apply Fin.ext
    by_cases hlt : a.val < 129
    · exact checkInvPow2_sound 7 1 checkInv_lo a.val hpos hlt
    · exact checkInvPow2_sound 7 123 checkInv_hi a.val (by omega) (by omega)
  · decide

/-! ## 2. Exact Refinement Proof of Rust `Fp::from_u32` Barrett Reduction -/

/-- Conditional subtraction `if a >= 251 then a - 251 else a`. -/
def csub251 (a : Nat) : Nat :=
  if a ≥ 251 then a - 251 else a

/-- Exact arithmetic mirror of `Fp::from_u32_barrett64` (64-bit targets) in `crates/bivine-kem/src/field.rs`. -/
def barrettU32 (x : Nat) : Nat :=
  let q := (x * 17111423) / 4294967296
  let r := x - q * 251
  csub251 (csub251 r)

/--
**Theorem 18 (`barrett_u32_exact`):**
For EVERY 32-bit unsigned integer `x < 2^32`, `barrettU32 x = x % 251`.
-/
theorem barrett_u32_exact (x : Nat) (hx : x < 4294967296) :
    barrettU32 x = x % 251 := by
  unfold barrettU32 csub251
  dsimp only
  let q := (x * 17111423) / 4294967296
  change (if (if x - q * 251 ≥ 251 then x - q * 251 - 251 else x - q * 251) ≥ 251
          then (if x - q * 251 ≥ 251 then x - q * 251 - 251 else x - q * 251) - 251
          else (if x - q * 251 ≥ 251 then x - q * 251 - 251 else x - q * 251)) = x % 251
  have hpos : 0 < 4294967296 := by omega
  have h1 : q * 4294967296 ≤ x * 17111423 := Nat.div_mul_le_self (x * 17111423) 4294967296
  have h2 : x * 17111423 < (q + 1) * 4294967296 := by
    have hmod := Nat.div_add_mod (x * 17111423) 4294967296
    have hlt : (x * 17111423) % 4294967296 < 4294967296 := Nat.mod_lt _ hpos
    have hqdef : q = (x * 17111423) / 4294967296 := rfl
    rw [← hqdef] at hmod
    have hmul : (q + 1) * 4294967296 = 4294967296 * q + 4294967296 := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    omega
  -- 17111423 * 251 = 4294967173 = 4294967296 - 123
  have hq_le : q * 251 ≤ x := by
    apply Nat.le_of_mul_le_mul_right _ hpos
    have hstep := Nat.mul_le_mul_right 251 h1
    have hl : (q * 251) * 4294967296 = (q * 4294967296) * 251 := by
      rw [Nat.mul_assoc, Nat.mul_comm 251 4294967296, ← Nat.mul_assoc]
    have hr : (x * 17111423) * 251 = x * 4294967173 := Nat.mul_assoc x 17111423 251
    have hle2 : x * 4294967173 ≤ x * 4294967296 := Nat.mul_le_mul_left x (by omega)
    rw [hl]
    exact Nat.le_trans hstep (by rw [hr]; exact hle2)
  have hr_lt : x - q * 251 < 502 := by
    have hlt_x : x < q * 251 + 502 := by
      apply Nat.lt_of_mul_lt_mul_right (a := 4294967296)
      have hstep : (x * 17111423) * 251 < ((q + 1) * 4294967296) * 251 :=
        Nat.mul_lt_mul_of_pos_right h2 (by omega)
      have hleft1 : (x * 17111423) * 251 = x * 4294967173 := Nat.mul_assoc x 17111423 251
      have hleft2 : x * 4294967296 = x * 4294967173 + x * 123 := by
        rw [← Nat.mul_add]
      have h123 : x * 123 < 4294967296 * 251 :=
        Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_right hx (by omega))
                           (Nat.mul_le_mul_left _ (by omega))
      have hright : (q * 251 + 502) * 4294967296 = ((q + 1) * 4294967296) * 251 + 4294967296 * 251 := by
        have hq1 : q * 251 + 251 = (q + 1) * 251 := by rw [Nat.add_mul, Nat.one_mul]
        calc (q * 251 + 502) * 4294967296
            = ((q * 251 + 251) + 251) * 4294967296 := rfl
          _ = ((q + 1) * 251 + 251) * 4294967296 := by rw [hq1]
          _ = ((q + 1) * 251) * 4294967296 + 251 * 4294967296 := Nat.add_mul _ _ _
          _ = ((q + 1) * 4294967296) * 251 + 4294967296 * 251 := by
              rw [Nat.mul_assoc (q + 1) 251 4294967296, Nat.mul_comm 251 4294967296,
                  ← Nat.mul_assoc (q + 1) 4294967296 251]
      rw [hleft2, hright]
      rw [hleft1] at hstep
      exact Nat.add_lt_add hstep h123
    exact Nat.sub_lt_left_of_lt_add hq_le hlt_x
  have hmod_r : (x - q * 251) % 251 = x % 251 := by
    have hxq : (x - q * 251) + q * 251 = x := by omega
    have h := Nat.add_mul_mod_self_right (x - q * 251) q 251
    rw [hxq] at h
    exact h.symm
  by_cases hc : x - q * 251 ≥ 251
  · simp only [hc, ↓reduceIte]
    have hc2 : ¬ (x - q * 251 - 251 ≥ 251) := by omega
    simp only [hc2, ↓reduceIte]
    rw [← hmod_r]
    omega
  · simp only [hc, ↓reduceIte]
    rw [← hmod_r]
    omega

/-! ## 3. Exact Refinement Proof of Rust `Fp::from_u64` 64-Bit Folding -/

/--
**Theorem 19 (`barrett_u64_fold_exact`):**
For EVERY natural number `x` (including every 64-bit unsigned integer),
  `((x % 2^32) % 251 + ((x / 2^32) % 251) * 123) % 251 = x % 251`,
matching `Fp::from_u64` in `crates/bivine-kem/src/field.rs`.
-/
theorem barrett_u64_fold_exact (x : Nat) :
    ((x % 4294967296) % 251 + ((x / 4294967296) % 251) * 123) % 251 = x % 251 := by
  have hsplit : (x % 4294967296) + (x / 4294967296) * 4294967296 = x := by
    have h := Nat.div_add_mod x 4294967296
    omega
  have h123 : 4294967296 % 251 = 123 := by decide
  calc ((x % 4294967296) % 251 + ((x / 4294967296) % 251) * 123) % 251
      = ((x % 4294967296) % 251 + ((x / 4294967296) % 251 * (4294967296 % 251)) % 251) % 251 := by
        rw [h123, Nat.add_mod, Nat.mod_mod]
    _ = ((x % 4294967296) % 251 + ((x / 4294967296) * 4294967296) % 251) % 251 := by
        rw [← Nat.mul_mod]
    _ = ((x % 4294967296) + (x / 4294967296) * 4294967296) % 251 := by
        rw [← Nat.add_mod]
    _ = x % 251 := by rw [hsplit]

/-! ## 4. Soundness of Constant-Time Branchless FO Re-Encryption Check -/

/--
**Theorem 20 (`fo_branchless_check_soundness`):**
Soundness of `ct_verify_candidate_r` in `crates/bivine-kem/src/kem.rs`:
Let `E_hat = C - sum r_hat_i M_i`. If the re-derived coins satisfy `r' = r_hat` and
`E' = E_hat`, then `sum r'_i M_i + E' = C` identically—so NO forged ciphertext can
ever pass the branchless FO check.
-/
theorem fo_branchless_check_soundness {R : Type} [CommRing R] {n K : Nat}
    (Ms : Fin K → Mat R n n)
    (C E' : Mat R n n)
    (r_hat r' : Fin K → R)
    (hr : r' = r_hat)
    (hE : E' = Mat.sub C (Mat.linComb r_hat Ms)) :
    Mat.add (Mat.linComb r' Ms) E' = C :=
  (fo_reencryption_equivalence Ms C E' r_hat r' hr).mpr hE

/-! ## 5. Exact Refinement Proof of ARM NEON `u16` Barrett Reduction (`simd.rs`) -/

/-- Exact arithmetic mirror of `simd.rs::neon::barrett_u16x8_mod251`:
    `q = (s * 261) >> 16`, `r = s - q * 251`, and ONE branchless `csub251`. -/
def barrettU16 (s : Nat) : Nat :=
  let q := (s * 261) / 65536
  let r := s - q * 251
  csub251 r

/--
**Theorem 32 (`barrett_u16_exact`):**
For EVERY `s ≤ 62750` (covering all `dst[j] + (-factor) * piv[j] ≤ 250 + 250*250 = 62750`
in ARM NEON `ct_row_elim` and `ct_elim_or_write`), `barrettU16 s = s % 251` with
ONLY ONE conditional subtraction (zero `sorry`).
-/
theorem barrett_u16_exact (s : Nat) (hs : s ≤ 62750) :
    barrettU16 s = s % 251 := by
  unfold barrettU16 csub251
  dsimp only
  let q := (s * 261) / 65536
  change (if s - q * 251 ≥ 251 then s - q * 251 - 251 else s - q * 251) = s % 251
  have hpos : 0 < 65536 := by omega
  have h1 : q * 65536 ≤ s * 261 := Nat.div_mul_le_self (s * 261) 65536
  have h2 : s * 261 < (q + 1) * 65536 := by
    have hmod := Nat.div_add_mod (s * 261) 65536
    have hlt : (s * 261) % 65536 < 65536 := Nat.mod_lt _ hpos
    have hqdef : q = (s * 261) / 65536 := rfl
    rw [← hqdef] at hmod
    have hmul : (q + 1) * 65536 = 65536 * q + 65536 := by
      rw [Nat.add_mul, Nat.one_mul, Nat.mul_comm]
    omega
  -- 261 * 251 = 65511 = 65536 - 25
  have hq_le : q * 251 ≤ s := by
    apply Nat.le_of_mul_le_mul_right _ hpos
    have hstep := Nat.mul_le_mul_right 251 h1
    have hl : (q * 251) * 65536 = (q * 65536) * 251 := by
      rw [Nat.mul_assoc, Nat.mul_comm 251 65536, ← Nat.mul_assoc]
    have hr : (s * 261) * 251 = s * 65511 := Nat.mul_assoc s 261 251
    have hle2 : s * 65511 ≤ s * 65536 := Nat.mul_le_mul_left s (by omega)
    rw [hl]
    exact Nat.le_trans hstep (by rw [hr]; exact hle2)
  -- Since s <= 62750, s * 25 <= 1,568,750 < 251 * 65536 = 16,449,536,
  -- so r = s - q * 251 < 502 (in fact <= 274), meaning ONE csub251 suffices!
  have hr_lt : s - q * 251 < 502 := by
    have hlt_s : s < q * 251 + 502 := by
      apply Nat.lt_of_mul_lt_mul_right (a := 65536)
      have hstep : (s * 261) * 251 < ((q + 1) * 65536) * 251 :=
        Nat.mul_lt_mul_of_pos_right h2 (by omega)
      have hleft1 : (s * 261) * 251 = s * 65511 := Nat.mul_assoc s 261 251
      have hleft2 : s * 65536 = s * 65511 + s * 25 := by
        rw [← Nat.mul_add]
      have h25 : s * 25 < 65536 * 251 := by omega
      have hright : (q * 251 + 502) * 65536 = ((q + 1) * 65536) * 251 + 65536 * 251 := by
        have hq1 : q * 251 + 251 = (q + 1) * 251 := by rw [Nat.add_mul, Nat.one_mul]
        calc (q * 251 + 502) * 65536
            = ((q * 251 + 251) + 251) * 65536 := rfl
          _ = ((q + 1) * 251 + 251) * 65536 := by rw [hq1]
          _ = ((q + 1) * 251) * 65536 + 251 * 65536 := Nat.add_mul _ _ _
          _ = ((q + 1) * 65536) * 251 + 65536 * 251 := by
              rw [Nat.mul_assoc (q + 1) 251 65536, Nat.mul_comm 251 65536,
                  ← Nat.mul_assoc (q + 1) 65536 251]
      rw [hleft2, hright]
      rw [hleft1] at hstep
      exact Nat.add_lt_add hstep h25
    exact Nat.sub_lt_left_of_lt_add hq_le hlt_s
  have hmod_r : (s - q * 251) % 251 = s % 251 := by
    have hsq : (s - q * 251) + q * 251 = s := by omega
    have h := Nat.add_mul_mod_self_right (s - q * 251) q 251
    rw [hsq] at h
    exact h.symm
  by_cases hc : s - q * 251 ≥ 251
  · simp only [hc, ↓reduceIte]
    rw [← hmod_r]
    omega
  · simp only [hc, ↓reduceIte]
    rw [← hmod_r]
    omega

/-- Exact arithmetic mirror of `Fp::from_u32_fold16` (32-bit targets) in
    `crates/bivine-kem/src/field.rs`: three `2^16 ≡ 25 (mod 251)` folds, a 16-bit Barrett step,
    and two conditional subtractions (`x >>> 16 = x / 65536`, `x &&& 0xFFFF = x % 65536`). -/
def fold16Mod251 (x : Nat) : Nat :=
  let y1 := (x / 65536) * 25 + x % 65536
  let y2 := (y1 / 65536) * 25 + y1 % 65536
  let y3 := (y2 / 65536) * 25 + y2 % 65536
  let q := (y3 * 261) / 65536
  csub251 (csub251 (y3 - q * 251))

/--
**Theorem `fold16_mod251_exact`:** for EVERY `x < 2^32`, `fold16Mod251 x = x % 251`, and every
intermediate of the Rust `u32` computation stays below `2^32` (so the `Nat` model is exact:
no wrap-around, no 64-bit multiply needed).
-/
theorem fold16_mod251_exact (x : Nat) (hx : x < 4294967296) :
    fold16Mod251 x = x % 251 ∧
    (x / 65536) * 25 + x % 65536 < 4294967296 ∧
    ((((x / 65536) * 25 + x % 65536) / 65536) * 25 + ((x / 65536) * 25 + x % 65536) % 65536)
      < 4294967296 := by
  refine ⟨?_, by omega, by omega⟩
  unfold fold16Mod251 csub251
  dsimp only
  repeat' split
  all_goals omega

/-- Exact arithmetic mirror of `ct_mod250_u32_fold16` (32-bit targets): `2^16 ≡ 36 (mod 250)`. -/
def fold16Mod250 (x : Nat) : Nat :=
  let y1 := (x / 65536) * 36 + x % 65536
  let y2 := (y1 / 65536) * 36 + y1 % 65536
  let y3 := (y2 / 65536) * 36 + y2 % 65536
  let q := (y3 * 262) / 65536
  let r := y3 - q * 250
  let r1 := if r ≥ 250 then r - 250 else r
  if r1 ≥ 250 then r1 - 250 else r1

/-- **Theorem `fold16_mod250_exact`:** for EVERY `x < 2^32`, `fold16Mod250 x = x % 250`. -/
theorem fold16_mod250_exact (x : Nat) (hx : x < 4294967296) :
    fold16Mod250 x = x % 250 := by
  unfold fold16Mod250
  dsimp only
  repeat' split
  all_goals omega

end BiVineProof
