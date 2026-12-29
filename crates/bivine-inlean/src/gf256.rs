//! Rust <-> Lean 4.36.0 verified `GF(2^8)` primitives (`inlean::lean!`) for the evaluation of a
//! binary-field BiVine-KEM: `GF(2^8) = F_2[x] / (x^8 + x^4 + x^3 + x + 1)` (AES polynomial
//! `0x11B`), a byte holding the polynomial whose `x^i` coefficient is bit `i`.
//!
//! Nine exported functions (46 verified functions in this crate in total), all constant time:
//! no table, no secret-dependent branch or index.
//!
//! * [`gf_add_verified`]: addition (= subtraction), XOR.
//! * [`gf_xtime_verified`]: multiplication by `x`, `(a << 1) ^ (0x1B & (0 - (a >> 7)))`.
//! * [`gf_mul_verified`]: multiplication, eight unrolled shift-and-XOR steps under the masks
//!   `0 - ((b >> i) & 1)`.
//! * [`gf_inv_verified`]: inversion `a^254` by an 11-multiplication chain (`0 -> 0`).
//! * [`gf_row_elim_verified`]: the Gauss–Jordan row-elimination kernel
//!   `dst[j] ^= f * piv[j]` over a whole row (`piv[j]` read as 0 past its end).
//! * [`gf_dot_slice_verified`]: whole-slice inner product `Σ a[i] * b[i]` (the `GF(2^8)` form
//!   of `ct_dot_slice_verified`).
//! * [`gf_isw_mul_verified`], [`gf_isw_mul3_verified`]: 2- and 3-share ISW multiplication with
//!   XOR shares, [`gf_isw_refresh_verified`]: 2-share refresh.
//!
//! Proved in Lean (checked whenever the block is compiled; no `sorry`, no custom axiom, no
//! `native_decide` or `bv_decide`):
//!
//! * `gfMul_exact`: `gfMul a b` equals the carry-less product of `a` and `b` reduced modulo
//!   `0x11B` (`gfMulSpec`, the definition of `lean/BiVineProof/GF256.lean`) for all bytes;
//!   `gfXtime_exact`, `gfAdd_exact`; `gfMul_fips197` (FIPS-197 Section 4.2 vectors).
//! * `gfMulSpec_comm`, `gfMulSpec_assoc`, `gfMulSpec_one`, `gfMulSpec_xor_left/right`,
//!   `gfMulSpec_lt` and the byte forms `gfMul_comm`, `gfMul_assoc`, `gfMul_one`, `gfMul_zero`,
//!   `gfMul_xor_left/right`. The spec product is F_2-bilinear on all naturals, so each identity
//!   is reduced to the basis bytes `2^i` (64 pairs, 512 triples for associativity, checked by
//!   `decide +kernel`).
//! * `gfInv_exact`: `gfInv 0 = 0` and `a ≠ 0 → gfMul a (gfInv a) = 1`; `gfMul_inv_cancel`.
//! * `gfRowElim_exact`: the result has the length of `dst` and entry `j` is
//!   `dst[j] ^ gfMulSpec f piv[j]`; `gfRowElim_clears`: with `f = dst[c] * piv[c]⁻¹` and
//!   `piv[c] ≠ 0` the result is zero in column `c`. `gfDotSlice_exact`: the XOR of the
//!   `gfMulSpec` products.
//! * `gfIswMul_exact`, `gfIswMul3_exact`, `gfIswRefresh_exact`: the XOR of the output shares is
//!   the product (the input) of the XOR of the input shares, for every value of the masks.
//!
//! `tests/gf256.rs` checks every function against an independent reference written in the
//! test (long-division reduction): FIPS-197 vectors, all 65,536 products, the inverse of every
//! nonzero byte, random rows, dot products and sharings. The masking security statements (uniformity
//! of XOR sharings, probing security of the ISW gadgets) are proved in
//! `lean/BiVineProof/GF256Masking.lean`.

inlean::lean!(r#"
-- ============================================================================
-- Specification: GF(2^8) = F_2[x] / (x^8 + x^4 + x^3 + x + 1) (AES polynomial 0x11B), a byte
-- holding the polynomial whose x^i coefficient is bit i. Product = carry-less product of the
-- two bytes, then reduction modulo 0x11B by clearing bits 14..8 from the top. The same
-- definitions as `clmul` / `reduce` in `lean/BiVineProof/GF256.lean`.
-- ============================================================================
def gfPoly : Nat := 0x11B

def gfXorSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => gfXorSum f n ^^^ f n

def gfClmulSpec (a b : Nat) : Nat :=
  gfXorSum (fun i => if b.testBit i then a <<< i else 0) 8

def gfReduceAux : Nat → Nat → Nat
  | 0, p => p
  | k + 1, p => gfReduceAux k (p ^^^ (if p.testBit (8 + k) then gfPoly <<< k else 0))

def gfReduceSpec (p : Nat) : Nat := gfReduceAux 7 p

/-- Specification of the field product on byte values. -/
def gfMulSpec (a b : Nat) : Nat := gfReduceSpec (gfClmulSpec a b)

-- ============================================================================
-- Constant-time kernels (no table, no secret-dependent branch or index)
-- ============================================================================
/-- Field addition (and subtraction): XOR. -/
@[export gf_add_verified]
def gfAdd (a b : UInt8) : UInt8 := a ^^^ b

/-- Multiplication by `x`: shift left, then XOR `0x1B` under the mask `0 - (a >> 7)`. -/
@[export gf_xtime_verified]
def gfXtime (a : UInt8) : UInt8 := (a <<< 1) ^^^ ((0x1B : UInt8) &&& ((0 : UInt8) - (a >>> 7)))

/-- `0xFF` if bit `i` of `b` is set, else `0x00` (arithmetic, no branch). -/
private def gfMask (b : UInt8) (i : UInt8) : UInt8 := (0 : UInt8) - ((b >>> i) &&& 1)

/-- Branch-free field multiplication: eight shift-and-XOR steps, accumulating `x^i · a` under
    the mask of bit `i` of `b`. -/
@[export gf_mul_verified]
def gfMul (a b : UInt8) : UInt8 :=
  let a1 := gfXtime a
  let a2 := gfXtime a1
  let a3 := gfXtime a2
  let a4 := gfXtime a3
  let a5 := gfXtime a4
  let a6 := gfXtime a5
  let a7 := gfXtime a6
  (a &&& gfMask b 0) ^^^ (a1 &&& gfMask b 1) ^^^ (a2 &&& gfMask b 2) ^^^ (a3 &&& gfMask b 3) ^^^
    (a4 &&& gfMask b 4) ^^^ (a5 &&& gfMask b 5) ^^^ (a6 &&& gfMask b 6) ^^^ (a7 &&& gfMask b 7)

/-- Constant-time inversion `a^254` (7 squarings, 4 multiplications; `gfInv 0 = 0`). -/
@[export gf_inv_verified]
def gfInv (a : UInt8) : UInt8 :=
  let a2 := gfMul a a
  let a3 := gfMul a2 a
  let a6 := gfMul a3 a3
  let a12 := gfMul a6 a6
  let a15 := gfMul a12 a3
  let a30 := gfMul a15 a15
  let a60 := gfMul a30 a30
  let a120 := gfMul a60 a60
  let a240 := gfMul a120 a120
  let a252 := gfMul a240 a12
  gfMul a252 a2

-- ############################################################################
-- Proofs. The spec product is F_2-bilinear on all naturals, so each ring identity on bytes
-- follows from its instances on the basis bytes 2^i (64 pairs or 512 triples, checked by
-- `decide +kernel`) instead of from 2^16 or 2^24 cases.
-- ############################################################################
-- ============================================================================
-- F_2-additive maps on Nat and the basis extension principle
-- ============================================================================
private theorem gf_xor4 (a b c d : Nat) : (a ^^^ b) ^^^ (c ^^^ d) = (a ^^^ c) ^^^ (b ^^^ d) := by
  rw [Nat.xor_assoc, ← Nat.xor_assoc b, Nat.xor_comm b c, Nat.xor_assoc c, ← Nat.xor_assoc]
private theorem gf_ite_xor (p q : Bool) (a : Nat) :
    (if (p ^^ q) = true then a else 0) = (if p = true then a else 0) ^^^ (if q = true then a else 0) := by
  cases p <;> cases q <;> simp
private theorem gf_ite_of_xor (p : Bool) (a b : Nat) :
    (if p = true then a ^^^ b else 0) = (if p = true then a else 0) ^^^ (if p = true then b else 0) := by
  cases p <;> simp
private theorem gfXorSum_xor (f g : Nat → Nat) :
    ∀ n, gfXorSum (fun i => f i ^^^ g i) n = gfXorSum f n ^^^ gfXorSum g n
  | 0 => by simp [gfXorSum]
  | n + 1 => by simp only [gfXorSum]; rw [gfXorSum_xor f g n, gf_xor4]
private theorem gfXorSum_congr {f g : Nat → Nat} :
    ∀ n, (∀ k, k < n → f k = g k) → gfXorSum f n = gfXorSum g n
  | 0, _ => rfl
  | n + 1, h => by
      simp only [gfXorSum]
      rw [gfXorSum_congr n (fun k hk => h k (by omega)), h n (by omega)]
private theorem gfXorSum_lt {f : Nat → Nat} {m : Nat} :
    ∀ n, (∀ k, k < n → f k < 2 ^ m) → gfXorSum f n < 2 ^ m
  | 0, _ => Nat.two_pow_pos m
  | n + 1, h => by
      simp only [gfXorSum]
      exact Nat.xor_lt_two_pow (gfXorSum_lt n (fun k hk => h k (by omega))) (h n (by omega))

private def GfAdditive (f : Nat → Nat) : Prop := ∀ x y, f (x ^^^ y) = f x ^^^ f y
private theorem GfAdditive.map_zero {f : Nat → Nat} (hf : GfAdditive f) : f 0 = 0 := by
  have h := hf 0 0
  simp only [Nat.xor_self] at h
  exact h
private theorem GfAdditive.map_xorSum {f : Nat → Nat} (hf : GfAdditive f) (g : Nat → Nat) :
    ∀ n, f (gfXorSum g n) = gfXorSum (fun k => f (g k)) n
  | 0 => hf.map_zero
  | n + 1 => by simp only [gfXorSum]; rw [hf, hf.map_xorSum g n]
private theorem GfAdditive.comp {f g : Nat → Nat} (hf : GfAdditive f) (hg : GfAdditive g) :
    GfAdditive (fun x => f (g x)) := by
  intro x y; simp only [hg x y]; exact hf _ _
private theorem gf_and_two_pow (x k : Nat) : x &&& 2 ^ k = if x.testBit k then 2 ^ k else 0 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and, Nat.testBit_two_pow]
  by_cases h : k = i
  · subst h; cases x.testBit k <;> simp [Nat.testBit_two_pow_self]
  · cases hx : x.testBit k <;> simp [h]
private theorem gf_testBit_xorSum_bits (x i : Nat) :
    ∀ n, (gfXorSum (fun k => x &&& 2 ^ k) n).testBit i = (x.testBit i && decide (i < n))
  | 0 => by simp [gfXorSum]
  | n + 1 => by
      simp only [gfXorSum, Nat.testBit_xor, gf_testBit_xorSum_bits x i n, Nat.testBit_and,
        Nat.testBit_two_pow]
      by_cases hin : i < n
      · have h1 : ¬ (n = i) := by omega
        have h2 : i < n + 1 := by omega
        simp [hin, h1, h2]
      · by_cases hni : n = i
        · subst hni; simp
        · have h2 : ¬ (i < n + 1) := by omega
          simp [hin, hni, h2]
private theorem gf_decomp_bits {n x : Nat} (hx : x < 2 ^ n) : x = gfXorSum (fun k => x &&& 2 ^ k) n := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [gf_testBit_xorSum_bits]
  by_cases hi : i < n
  · simp [hi]
  · have hle : 2 ^ n ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
    simp [hi, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx hle)]
private theorem gf_additive_ext (n : Nat) {f g : Nat → Nat} (hf : GfAdditive f) (hg : GfAdditive g)
    (h : ∀ k, k < n → f (2 ^ k) = g (2 ^ k)) : ∀ x, x < 2 ^ n → f x = g x := by
  intro x hx
  rw [gf_decomp_bits hx, hf.map_xorSum, hg.map_xorSum]
  apply gfXorSum_congr; intro k hk
  rw [gf_and_two_pow]
  cases x.testBit k
  · simp [hf.map_zero, hg.map_zero]
  · simpa using h k hk
private theorem gf_additive_lt (n m : Nat) {f : Nat → Nat} (hf : GfAdditive f)
    (h : ∀ k, k < n → f (2 ^ k) < 2 ^ m) : ∀ x, x < 2 ^ n → f x < 2 ^ m := by
  intro x hx
  rw [gf_decomp_bits hx, hf.map_xorSum]
  apply gfXorSum_lt; intro k hk
  rw [gf_and_two_pow]
  cases x.testBit k
  · simp [hf.map_zero]; exact Nat.two_pow_pos m
  · simpa using h k hk
private theorem gf_additive_ext2 {F G : Nat → Nat → Nat}
    (hF1 : ∀ b, GfAdditive (fun a => F a b)) (hF2 : ∀ a, GfAdditive (F a))
    (hG1 : ∀ b, GfAdditive (fun a => G a b)) (hG2 : ∀ a, GfAdditive (G a))
    (h : ∀ i, i < 8 → ∀ j, j < 8 → F (2 ^ i) (2 ^ j) = G (2 ^ i) (2 ^ j)) :
    ∀ a, a < 256 → ∀ b, b < 256 → F a b = G a b := by
  intro a ha b hb
  have hrow : ∀ i, i < 8 → F (2 ^ i) b = G (2 ^ i) b := fun i hi =>
    gf_additive_ext 8 (hF2 _) (hG2 _) (fun j hj => h i hi j hj) b hb
  exact gf_additive_ext 8 (f := fun a => F a b) (g := fun a => G a b) (hF1 b) (hG1 b) hrow a ha
private theorem gf_additive_ext3 {F G : Nat → Nat → Nat → Nat}
    (hF1 : ∀ b c, GfAdditive (fun a => F a b c)) (hF2 : ∀ a c, GfAdditive (fun b => F a b c))
    (hF3 : ∀ a b, GfAdditive (F a b))
    (hG1 : ∀ b c, GfAdditive (fun a => G a b c)) (hG2 : ∀ a c, GfAdditive (fun b => G a b c))
    (hG3 : ∀ a b, GfAdditive (G a b))
    (h : ∀ i, i < 8 → ∀ j, j < 8 → ∀ k, k < 8 →
      F (2 ^ i) (2 ^ j) (2 ^ k) = G (2 ^ i) (2 ^ j) (2 ^ k)) :
    ∀ a, a < 256 → ∀ b, b < 256 → ∀ c, c < 256 → F a b c = G a b c := by
  intro a ha b hb c hc
  have hrow : ∀ i, i < 8 → F (2 ^ i) b c = G (2 ^ i) b c := fun i hi =>
    gf_additive_ext2 (F := F (2 ^ i)) (G := G (2 ^ i)) (fun c => hF2 _ c) (hF3 _) (fun c => hG2 _ c)
      (hG3 _) (fun j hj k hk => h i hi j hj k hk) b hb c hc
  exact gf_additive_ext 8 (f := fun a => F a b c) (g := fun a => G a b c) (hF1 b c) (hG1 b c)
    hrow a ha

private theorem gfReduceAux_xor : ∀ (k p q : Nat),
    gfReduceAux k (p ^^^ q) = gfReduceAux k p ^^^ gfReduceAux k q
  | 0, _, _ => rfl
  | k + 1, p, q => by
      simp only [gfReduceAux]
      rw [Nat.testBit_xor, gf_ite_xor, gf_xor4, gfReduceAux_xor k]

/-- `gfMulSpec` distributes over XOR in its first argument (for all naturals). -/
theorem gfMulSpec_xor_left (a a' b : Nat) :
    gfMulSpec (a ^^^ a') b = gfMulSpec a b ^^^ gfMulSpec a' b := by
  have hc : gfClmulSpec (a ^^^ a') b = gfClmulSpec a b ^^^ gfClmulSpec a' b := by
    unfold gfClmulSpec; rw [← gfXorSum_xor]
    apply gfXorSum_congr; intro k _
    rw [Nat.shiftLeft_xor_distrib, gf_ite_of_xor]
  unfold gfMulSpec gfReduceSpec; rw [hc, gfReduceAux_xor]

/-- `gfMulSpec` distributes over XOR in its second argument (for all naturals). -/
theorem gfMulSpec_xor_right (a b b' : Nat) :
    gfMulSpec a (b ^^^ b') = gfMulSpec a b ^^^ gfMulSpec a b' := by
  have hc : gfClmulSpec a (b ^^^ b') = gfClmulSpec a b ^^^ gfClmulSpec a b' := by
    unfold gfClmulSpec; rw [← gfXorSum_xor]
    apply gfXorSum_congr; intro k _
    rw [Nat.testBit_xor, gf_ite_xor]
  unfold gfMulSpec gfReduceSpec; rw [hc, gfReduceAux_xor]

private theorem gf_add_mul_left (b : Nat) : GfAdditive (fun a => gfMulSpec a b) :=
  fun a a' => gfMulSpec_xor_left a a' b
private theorem gf_add_mul_right (a : Nat) : GfAdditive (gfMulSpec a) :=
  fun b b' => gfMulSpec_xor_right a b b'

private theorem gf_basis_lt : ∀ i, i < 8 → ∀ j, j < 8 → gfMulSpec (2 ^ i) (2 ^ j) < 2 ^ 8 := by
  decide +kernel
private theorem gf_basis_comm : ∀ i, i < 8 → ∀ j, j < 8 →
    gfMulSpec (2 ^ i) (2 ^ j) = gfMulSpec (2 ^ j) (2 ^ i) := by
  decide +kernel
private theorem gf_basis_assoc : ∀ i, i < 8 → ∀ j, j < 8 → ∀ k, k < 8 →
    gfMulSpec (gfMulSpec (2 ^ i) (2 ^ j)) (2 ^ k) = gfMulSpec (2 ^ i) (gfMulSpec (2 ^ j) (2 ^ k)) := by
  decide +kernel
private theorem gf_basis_one : ∀ k, k < 8 → gfMulSpec 1 (2 ^ k) = 2 ^ k := by
  decide +kernel

/-- The product of two bytes is a byte. -/
theorem gfMulSpec_lt {a b : Nat} (ha : a < 256) (hb : b < 256) : gfMulSpec a b < 256 := by
  have hcol : ∀ i, i < 8 → gfMulSpec (2 ^ i) b < 2 ^ 8 := fun i hi =>
    gf_additive_lt 8 8 (gf_add_mul_right _) (fun j hj => gf_basis_lt i hi j hj) b hb
  exact gf_additive_lt 8 8 (gf_add_mul_left b) hcol a ha

theorem gfMulSpec_comm {a b : Nat} (ha : a < 256) (hb : b < 256) : gfMulSpec a b = gfMulSpec b a :=
  gf_additive_ext2 (F := gfMulSpec) (G := fun a b => gfMulSpec b a)
    gf_add_mul_left gf_add_mul_right (fun b => gf_add_mul_right b) (fun a => gf_add_mul_left a)
    gf_basis_comm a ha b hb

theorem gfMulSpec_assoc {a b c : Nat} (ha : a < 256) (hb : b < 256) (hc : c < 256) :
    gfMulSpec (gfMulSpec a b) c = gfMulSpec a (gfMulSpec b c) :=
  gf_additive_ext3 (F := fun a b c => gfMulSpec (gfMulSpec a b) c)
    (G := fun a b c => gfMulSpec a (gfMulSpec b c))
    (fun b c => (gf_add_mul_left c).comp (gf_add_mul_left b))
    (fun a c => (gf_add_mul_left c).comp (gf_add_mul_right a))
    (fun a b => gf_add_mul_right (gfMulSpec a b))
    (fun b c => gf_add_mul_left (gfMulSpec b c))
    (fun a c => (gf_add_mul_right a).comp (gf_add_mul_left c))
    (fun a b => (gf_add_mul_right a).comp (gf_add_mul_right b))
    gf_basis_assoc a ha b hb c hc

theorem gfMulSpec_one {a : Nat} (ha : a < 256) : gfMulSpec 1 a = a :=
  gf_additive_ext 8 (f := gfMulSpec 1) (g := fun x => x) (gf_add_mul_right 1) (fun _ _ => rfl)
    gf_basis_one a ha

-- ============================================================================
-- The kernel `gfMul` refines the specification
-- ============================================================================
/-- `xtime` on naturals: `x · a mod 0x11B` for `a < 256`. -/
def gfXtimeSpec (a : Nat) : Nat := (a <<< 1) ^^^ (if a.testBit 7 then gfPoly else 0)

def gfXtimeN : Nat → Nat → Nat
  | 0, a => a
  | i + 1, a => gfXtimeSpec (gfXtimeN i a)

/-- Shift-and-add product on naturals (the dataflow of `gfMul`). -/
def gfMulXt (a b : Nat) : Nat :=
  gfXorSum (fun i => if b.testBit i then gfXtimeN i a else 0) 8

private theorem gfXtimeN_xor : ∀ (i a b : Nat), gfXtimeN i (a ^^^ b) = gfXtimeN i a ^^^ gfXtimeN i b
  | 0, _, _ => rfl
  | i + 1, a, b => by
      simp only [gfXtimeN]
      rw [gfXtimeN_xor i]
      unfold gfXtimeSpec
      rw [Nat.shiftLeft_xor_distrib, Nat.testBit_xor, gf_ite_xor, gf_xor4]

private theorem gf_basis_xt : ∀ i, i < 8 → ∀ j, j < 8 →
    gfMulXt (2 ^ i) (2 ^ j) = gfMulSpec (2 ^ i) (2 ^ j) := by
  decide +kernel

private theorem gfMulXt_eq {a b : Nat} (ha : a < 256) (hb : b < 256) : gfMulXt a b = gfMulSpec a b :=
  gf_additive_ext2 (F := gfMulXt) (G := gfMulSpec)
    (fun b a a' => by
      unfold gfMulXt; rw [← gfXorSum_xor]
      apply gfXorSum_congr; intro k _
      rw [gfXtimeN_xor, gf_ite_of_xor])
    (fun a b b' => by
      unfold gfMulXt; rw [← gfXorSum_xor]
      apply gfXorSum_congr; intro k _
      rw [Nat.testBit_xor, gf_ite_xor])
    gf_add_mul_left gf_add_mul_right gf_basis_xt a ha b hb

private theorem gfXtime_toNat : ∀ a : UInt8, (gfXtime a).toNat = gfXtimeSpec a.toNat := by
  decide +kernel

private theorem gfMask_toNat : ∀ b : UInt8, ∀ i : Nat, i < 8 →
    (gfMask b (UInt8.ofNat i)).toNat = if b.toNat.testBit i then 255 else 0 := by
  decide +kernel

private theorem gf_and_mask (x m : UInt8) (c : Bool) (hm : m.toNat = if c then 255 else 0) :
    (x &&& m).toNat = if c then x.toNat else 0 := by
  rw [UInt8.toNat_and, hm]
  cases c
  · simp
  · have hx : x.toNat < 2 ^ 8 := x.toNat_lt
    simp only [↓reduceIte]
    rw [show (255 : Nat) = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hx]

private theorem gfXtime_iter (a : UInt8) :
    (gfXtime a).toNat = gfXtimeN 1 a.toNat ∧
    (gfXtime (gfXtime a)).toNat = gfXtimeN 2 a.toNat := by
  simp [gfXtimeN, gfXtime_toNat]

/-- **Exactness of `gfMul`:** the branch-free kernel computes the carry-less product reduced
    modulo `0x11B`, for every pair of bytes. -/
theorem gfMul_exact (a b : UInt8) : (gfMul a b).toNat = gfMulSpec a.toNat b.toNat := by
  rw [← gfMulXt_eq a.toNat_lt b.toNat_lt]
  have h0 : (gfMask b 0).toNat = if b.toNat.testBit 0 then 255 else 0 := gfMask_toNat b 0 (by decide)
  have h1 : (gfMask b 1).toNat = if b.toNat.testBit 1 then 255 else 0 := gfMask_toNat b 1 (by decide)
  have h2 : (gfMask b 2).toNat = if b.toNat.testBit 2 then 255 else 0 := gfMask_toNat b 2 (by decide)
  have h3 : (gfMask b 3).toNat = if b.toNat.testBit 3 then 255 else 0 := gfMask_toNat b 3 (by decide)
  have h4 : (gfMask b 4).toNat = if b.toNat.testBit 4 then 255 else 0 := gfMask_toNat b 4 (by decide)
  have h5 : (gfMask b 5).toNat = if b.toNat.testBit 5 then 255 else 0 := gfMask_toNat b 5 (by decide)
  have h6 : (gfMask b 6).toNat = if b.toNat.testBit 6 then 255 else 0 := gfMask_toNat b 6 (by decide)
  have h7 : (gfMask b 7).toNat = if b.toNat.testBit 7 then 255 else 0 := gfMask_toNat b 7 (by decide)
  unfold gfMul gfMulXt
  simp only [gfXorSum, UInt8.toNat_xor, Nat.zero_xor]
  rw [gf_and_mask _ _ _ h0, gf_and_mask _ _ _ h1, gf_and_mask _ _ _ h2, gf_and_mask _ _ _ h3,
    gf_and_mask _ _ _ h4, gf_and_mask _ _ _ h5, gf_and_mask _ _ _ h6, gf_and_mask _ _ _ h7]
  simp only [gfXtime_toNat, gfXtimeN]

/-- `gfAdd` is XOR of the byte values (field addition, also field subtraction). -/
theorem gfAdd_exact (a b : UInt8) : (gfAdd a b).toNat = a.toNat ^^^ b.toNat := UInt8.toNat_xor a b

-- ============================================================================
-- Field laws on bytes
-- ============================================================================
private theorem gf_u8_ext {x y : UInt8} (h : x.toNat = y.toNat) : x = y := UInt8.toNat_inj.mp h

theorem gfMul_comm (a b : UInt8) : gfMul a b = gfMul b a :=
  gf_u8_ext (by rw [gfMul_exact, gfMul_exact, gfMulSpec_comm a.toNat_lt b.toNat_lt])

theorem gfMul_assoc (a b c : UInt8) : gfMul (gfMul a b) c = gfMul a (gfMul b c) :=
  gf_u8_ext (by
    rw [gfMul_exact, gfMul_exact, gfMul_exact, gfMul_exact,
      gfMulSpec_assoc a.toNat_lt b.toNat_lt c.toNat_lt])

theorem gfMul_xor_right (a b c : UInt8) : gfMul a (b ^^^ c) = gfMul a b ^^^ gfMul a c :=
  gf_u8_ext (by
    rw [gfMul_exact, UInt8.toNat_xor, UInt8.toNat_xor, gfMul_exact, gfMul_exact,
      gfMulSpec_xor_right])

theorem gfMul_xor_left (a b c : UInt8) : gfMul (a ^^^ b) c = gfMul a c ^^^ gfMul b c := by
  rw [gfMul_comm, gfMul_xor_right, gfMul_comm c a, gfMul_comm c b]

theorem gfMul_one (a : UInt8) : gfMul 1 a = a :=
  gf_u8_ext (by rw [gfMul_exact]; exact gfMulSpec_one a.toNat_lt)

theorem gfMul_zero (a : UInt8) : gfMul a 0 = 0 := by
  have h := gfMul_xor_right a 0 0
  rw [UInt8.xor_self, UInt8.xor_self] at h
  exact h

-- ============================================================================
-- Inversion
-- ============================================================================
private def gfInvSpec (a : Nat) : Nat :=
  let a2 := gfMulSpec a a
  let a3 := gfMulSpec a2 a
  let a6 := gfMulSpec a3 a3
  let a12 := gfMulSpec a6 a6
  let a15 := gfMulSpec a12 a3
  let a30 := gfMulSpec a15 a15
  let a60 := gfMulSpec a30 a30
  let a120 := gfMulSpec a60 a60
  let a240 := gfMulSpec a120 a120
  let a252 := gfMulSpec a240 a12
  gfMulSpec a252 a2

private theorem gfInv_toNat (a : UInt8) : (gfInv a).toNat = gfInvSpec a.toNat := by
  simp only [gfInv, gfInvSpec, gfMul_exact]

private theorem gfInvSpec_check : ∀ a, a < 256 →
    (a = 0 → gfInvSpec a = 0) ∧ (a ≠ 0 → gfMulSpec a (gfInvSpec a) = 1) := by
  decide +kernel

/-- **Exactness of `gfInv`:** `a^254` inverts every nonzero byte; `gfInv 0 = 0`. -/
theorem gfInv_exact (a : UInt8) :
    (a = 0 → gfInv a = 0) ∧ (a ≠ 0 → gfMul a (gfInv a) = 1) := by
  have hc := gfInvSpec_check a.toNat a.toNat_lt
  constructor
  · intro h; subst h
    exact gf_u8_ext (by rw [gfInv_toNat]; exact hc.1 rfl)
  · intro h
    have hne : a.toNat ≠ 0 := fun h0 => h (gf_u8_ext h0)
    exact gf_u8_ext (by rw [gfMul_exact, gfInv_toNat]; exact hc.2 hne)

theorem gfMul_inv_cancel (d p : UInt8) (hp : p ≠ 0) : gfMul (gfMul d (gfInv p)) p = d := by
  rw [gfMul_assoc, gfMul_comm (gfInv p) p, (gfInv_exact p).2 hp, gfMul_comm, gfMul_one]

-- ============================================================================
-- Row elimination `dst[j] ^= f * piv[j]`
-- ============================================================================
@[specialize] private def gfMapRange (g : Nat → UInt8 → UInt8) (a : Array UInt8) (j hi : Nat) :
    Array UInt8 :=
  if _ : j < hi then
    gfMapRange g (a.setIfInBounds j (g j (a.getD j 0))) (j + 1) hi
  else
    a
termination_by hi - j

/-- Row-elimination kernel over `GF(2^8)`: `dst[j] ^= f * piv[j]` for every `j < dst.len()`
    (`piv[j]` read as 0 past its end). Subtraction is XOR, so this is also `dst - f * piv`. -/
@[export gf_row_elim_verified]
def gfRowElim (dst : Array UInt8) (f : UInt8) (piv : Array UInt8) : Array UInt8 :=
  gfMapRange (fun j d => gfAdd d (gfMul f (piv.getD j 0))) dst 0 dst.size

private theorem gf_getD_set {α : Type} (a : Array α) (i j : Nat) (v d : α) (hi : i < a.size) :
    (a.setIfInBounds i v).getD j d = if j = i then v else a.getD j d := by
  unfold Array.getD
  simp only [Array.size_setIfInBounds]
  by_cases hj : j < a.size
  · simp only [hj, ↓reduceDIte, Array.getInternal_eq_getElem, Array.getElem_setIfInBounds]
    by_cases hji : j = i
    · subst hji; simp
    · simp [hji, Ne.symm hji]
  · have hji : j ≠ i := by omega
    simp [hj, hji]

private theorem gfMapRange_size (g : Nat → UInt8 → UInt8) (a : Array UInt8) (j hi : Nat) :
    (gfMapRange g a j hi).size = a.size := by
  unfold gfMapRange
  split
  · rw [gfMapRange_size]; simp
  · rfl
termination_by hi - j

private theorem gfMapRange_getD (g : Nat → UInt8 → UInt8) (a : Array UInt8) (j hi k : Nat)
    (hhi : hi ≤ a.size) :
    (gfMapRange g a j hi).getD k 0 = if j ≤ k ∧ k < hi then g k (a.getD k 0) else a.getD k 0 := by
  unfold gfMapRange
  split
  · rename_i hj
    rw [gfMapRange_getD g _ (j + 1) hi k (by rw [Array.size_setIfInBounds]; exact hhi),
      gf_getD_set _ _ _ _ _ (by omega)]
    by_cases hkj : k = j
    · subst hkj
      rw [ite_eq_right (by omega), ite_eq_left rfl, ite_eq_left (by omega)]
    · have : (j + 1 ≤ k ∧ k < hi) ↔ (j ≤ k ∧ k < hi) := by omega
      simp [hkj, this]
  · rename_i hj
    have : ¬ (j ≤ k ∧ k < hi) := by omega
    simp [this]
termination_by hi - j

/-- **Exactness of `gfRowElim`:** same length as `dst`, and every entry is
    `dst[j] ^^^ gfMulSpec f piv[j]` (byte values). -/
theorem gfRowElim_exact (dst : Array UInt8) (f : UInt8) (piv : Array UInt8) :
    (gfRowElim dst f piv).size = dst.size ∧
    ∀ j, j < dst.size → ((gfRowElim dst f piv).getD j 0).toNat =
      (dst.getD j 0).toNat ^^^ gfMulSpec f.toNat (piv.getD j 0).toNat := by
  refine ⟨gfMapRange_size _ _ _ _, fun j hj => ?_⟩
  unfold gfRowElim
  rw [gfMapRange_getD _ _ _ _ _ (Nat.le_refl _), ite_eq_left ⟨Nat.zero_le _, hj⟩, gfAdd_exact, gfMul_exact]

/-- With the Gauss–Jordan factor `f = dst[c] * piv[c]⁻¹` (nonzero pivot), the elimination clears
    column `c`. -/
theorem gfRowElim_clears (dst piv : Array UInt8) (c : Nat) (hc : c < dst.size)
    (hp : piv.getD c 0 ≠ 0) :
    (gfRowElim dst (gfMul (dst.getD c 0) (gfInv (piv.getD c 0))) piv).getD c 0 = 0 := by
  unfold gfRowElim
  rw [gfMapRange_getD _ _ _ _ _ (Nat.le_refl _), ite_eq_left ⟨Nat.zero_le _, hc⟩]
  show gfAdd (dst.getD c 0) (gfMul (gfMul (dst.getD c 0) (gfInv (piv.getD c 0))) (piv.getD c 0)) = 0
  rw [gfMul_inv_cancel _ _ hp]
  exact UInt8.xor_self

-- ============================================================================
-- Whole-slice inner product (the `GF(2^8)` form of `ct_dot_slice_verified`)
-- ============================================================================
private def gfDotAux (a b : Array UInt8) (i n : Nat) (acc : UInt8) : UInt8 :=
  if _ : i < n then
    gfDotAux a b (i + 1) n (gfAdd acc (gfMul (a.getD i 0) (b.getD i 0)))
  else
    acc
termination_by n - i

/-- Whole-slice inner product `Σ a[i] * b[i]` over the first `min(len a, len b)` entries. -/
@[export gf_dot_slice_verified]
def gfDotSlice (a b : Array UInt8) : UInt8 :=
  gfDotAux a b 0 (min a.size b.size) 0

/-- Specification: `acc` XOR the products `gfMulSpec a[j] b[j]` for `i ≤ j < n`. -/
def gfDotSpec (a b : Array UInt8) (i n : Nat) (acc : Nat) : Nat :=
  if _ : i < n then
    gfDotSpec a b (i + 1) n (acc ^^^ gfMulSpec (a.getD i 0).toNat (b.getD i 0).toNat)
  else
    acc
termination_by n - i

private theorem gfDotAux_exact (a b : Array UInt8) (i n : Nat) (acc : UInt8) :
    (gfDotAux a b i n acc).toNat = gfDotSpec a b i n acc.toNat := by
  unfold gfDotAux gfDotSpec
  by_cases h : i < n
  · rw [dite_eq_left h, dite_eq_left h, gfDotAux_exact a b (i + 1) n, gfAdd_exact, gfMul_exact]
  · rw [dite_eq_right h, dite_eq_right h]
termination_by n - i

/-- **Exactness of `gfDotSlice`.** -/
theorem gfDotSlice_exact (a b : Array UInt8) :
    (gfDotSlice a b).toNat = gfDotSpec a b 0 (min a.size b.size) 0 :=
  gfDotAux_exact a b 0 _ 0

-- ============================================================================
-- ISW multiplication over GF(2^8) (every `+` and `-` is XOR)
-- ============================================================================
/-- First-order 2-share ISW multiplication: `c0 = (a0 b0 ^ z) ^ a0 b1`, `c1 = (a1 b1 ^ z) ^ a1 b0`. -/
@[export gf_isw_mul_verified]
def gfIswMul (a0 a1 b0 b1 z : UInt8) : UInt8 × UInt8 :=
  let c0 := gfAdd (gfAdd (gfMul a0 b0) z) (gfMul a0 b1)
  let c1 := gfAdd (gfAdd (gfMul a1 b1) z) (gfMul a1 b0)
  (c0, c1)

/-- Second-order 3-share ISW multiplication (the `GF(2^8)` form of `isw_mul3_ref`). -/
@[export gf_isw_mul3_verified]
def gfIswMul3 (a0 a1 a2 b0 b1 b2 r01 r02 r12 : UInt8) : UInt8 × UInt8 × UInt8 :=
  let z01 := gfAdd (gfAdd r01 (gfMul a0 b1)) (gfMul a1 b0)
  let z02 := gfAdd (gfAdd r02 (gfMul a0 b2)) (gfMul a2 b0)
  let z12 := gfAdd (gfAdd r12 (gfMul a1 b2)) (gfMul a2 b1)
  let c0 := gfAdd (gfAdd (gfMul a0 b0) r01) r02
  let c1 := gfAdd (gfAdd (gfMul a1 b1) z01) r12
  let c2 := gfAdd (gfAdd (gfMul a2 b2) z02) z12
  (c0, c1, c2)

private theorem gf_u8_xor_left_comm (a b c : UInt8) : a ^^^ (b ^^^ c) = b ^^^ (a ^^^ c) := by
  rw [← UInt8.xor_assoc, UInt8.xor_comm a b, UInt8.xor_assoc]

private theorem gf_u8_xor_cancel_left (a b : UInt8) : a ^^^ (a ^^^ b) = b := by
  rw [← UInt8.xor_assoc, UInt8.xor_self, UInt8.zero_xor]

set_option linter.unusedSimpArgs false in
/-- **Exactness of `gfIswMul`:** `c0 ^ c1 = (a0 ^ a1) * (b0 ^ b1)` for every mask `z`. -/
theorem gfIswMul_exact (a0 a1 b0 b1 z : UInt8) :
    (gfIswMul a0 a1 b0 b1 z).1 ^^^ (gfIswMul a0 a1 b0 b1 z).2 = gfMul (a0 ^^^ a1) (b0 ^^^ b1) := by
  simp only [gfIswMul, gfAdd, gfMul_xor_left, gfMul_xor_right, UInt8.xor_assoc, UInt8.xor_comm,
    gf_u8_xor_left_comm, UInt8.xor_self, gf_u8_xor_cancel_left, UInt8.xor_zero, UInt8.zero_xor]

set_option linter.unusedSimpArgs false in
/-- **Exactness of `gfIswMul3`:** `c0 ^ c1 ^ c2 = (a0 ^ a1 ^ a2) * (b0 ^ b1 ^ b2)` for all masks. -/
theorem gfIswMul3_exact (a0 a1 a2 b0 b1 b2 r01 r02 r12 : UInt8) :
    let out := gfIswMul3 a0 a1 a2 b0 b1 b2 r01 r02 r12
    out.1 ^^^ out.2.1 ^^^ out.2.2 = gfMul (a0 ^^^ a1 ^^^ a2) (b0 ^^^ b1 ^^^ b2) := by
  simp only [gfIswMul3, gfAdd, gfMul_xor_left, gfMul_xor_right, UInt8.xor_assoc, UInt8.xor_comm,
    gf_u8_xor_left_comm, UInt8.xor_self, gf_u8_xor_cancel_left, UInt8.xor_zero, UInt8.zero_xor]

/-- First-order 2-share refresh `(s0 ^ ρ, s1 ^ ρ)`. -/
@[export gf_isw_refresh_verified]
def gfIswRefresh (s0 s1 rho : UInt8) : UInt8 × UInt8 := (gfAdd s0 rho, gfAdd s1 rho)

set_option linter.unusedSimpArgs false in
theorem gfIswRefresh_exact (s0 s1 rho : UInt8) :
    (gfIswRefresh s0 s1 rho).1 ^^^ (gfIswRefresh s0 s1 rho).2 = s0 ^^^ s1 := by
  simp only [gfIswRefresh, gfAdd, UInt8.xor_assoc, UInt8.xor_comm, gf_u8_xor_left_comm,
    UInt8.xor_self, gf_u8_xor_cancel_left, UInt8.xor_zero, UInt8.zero_xor]

/-- **Exactness of `gfXtime`:** multiplication by `x` (the byte `0x02`). -/
theorem gfXtime_exact : ∀ a : UInt8, (gfXtime a).toNat = gfMulSpec 2 a.toNat := by
  decide +kernel

/-- FIPS-197 Section 4.2 vectors: `{57} • {83} = {c1}`, `{57} • {13} = {fe}`, `xtime({57}) = {ae}`. -/
theorem gfMul_fips197 : gfMul 0x57 0x83 = 0xC1 ∧ gfMul 0x57 0x13 = 0xFE ∧ gfXtime 0x57 = 0xAE := by
  decide
"#);
