//! Rust <-> Lean 4.36.0 verified `GF(2^8)` primitives (`inlean::lean!`) refining
//! `bivine_kem::field`, `bivine_kem::simd` and the 3-share gadgets of `bivine_kem::masked` /
//! `bivine_kem::baremetal`: `GF(2^8) = F_2[x] / (x^8 + x^4 + x^3 + x + 1)` (AES polynomial
//! `0x11B`), a byte holding the polynomial whose `x^i` coefficient is bit `i`.
//!
//! Twelve exported functions, all constant time (no table, no secret-dependent branch or index):
//!
//! * [`gf_add_verified`]: addition (= subtraction), XOR (`Fp::add` / `Fp::sub`).
//! * [`gf_xtime_verified`]: multiplication by `x`, `(a << 1) ^ (0x1B & (0 - (a >> 7)))`
//!   (`simd::xtime`, which builds the `MulTab` nibble tables).
//! * [`gf_clmul8_verified`]: `field::clmul8`, the carry-less product computed with sixteen
//!   32-bit integer multiplies of the bit classes `x & 0x11`, `x & 0x22`, `x & 0x44`,
//!   `x & 0x88` and the masks `0x1111`, `0x2222`, `0x4444`, `0x8888`.
//! * [`gf_reduce15_verified`]: `field::reduce15`, two folds of the high byte
//!   (`x^8 = x^4 + x^3 + x + 1`).
//! * [`gf_mul_verified`]: `Fp::mul` = `reduce15(clmul8(a, b))`.
//! * [`gf_inv_verified`]: `Fp::inv`, `a^254` by the same 13-multiplication chain (`x^2`, then six
//!   times square-and-accumulate; `0 -> 0`).
//! * [`gf_row_elim_verified`]: `simd::ct_row_elim` / `simd::axpy`, `dst[j] ^= f * piv[j]` over a
//!   whole row (`piv[j]` read as 0 past its end).
//! * [`gf_dot_slice_verified`]: `simd::dot_fp`, the whole-slice inner product `Σ a[i] * b[i]`.
//! * [`gf_isw_mul3_verified`]: the share computation of `masked::isw_mul3_ref` (2nd-order,
//!   3-share ISW multiplication with XOR shares; the refresh of `b` is
//!   [`gf_isw_refresh3_verified`]).
//! * [`gf_isw_refresh3_verified`]: `baremetal::isw_refresh3_fp_nostd` /
//!   `masked::isw_refresh3_fp`, the 3-mask 3-share refresh.
//! * [`gf_isw_inv_and_nz3_verified`]: `masked::isw_inv_and_nz3`, the 3-share `x^254` and
//!   `x^255` chain (share-wise squarings, five refreshed ISW multiplications).
//! * [`gf_nonzero_from_u64_verified`]: `field::ct_nonzero_fp_from_u64`, the uniform nonzero
//!   sampler `(x mod 255) + 1` (byte sum, two folds, constant-time map of 255 to 0).
//!
//! Proved in Lean (checked whenever the block is compiled; no `sorry`, no custom axiom, no
//! `native_decide` or `bv_decide`):
//!
//! * `gfClmul8_exact`: `clmul8 a b` is the carry-less product `gfClmulSpec a b` for all bytes
//!   (each class product `(a & m_i) * (b & m_j)` masked with the class of `i + j` is the
//!   carry-less product of the two classes, checked on the 16 values per class pair; the four
//!   masked sums are disjoint, so their OR is their XOR; the spec product is bilinear).
//! * `gfReduce15_exact`: for `x < 2^15`, `reduce15 x` is the remainder `gfReduceSpec x` of the
//!   long division by `0x11B` (both are F_2-linear and agree on the 15 basis bits).
//! * `gfMul_exact`: `gfMul a b = gfMulSpec a b` (the carry-less product reduced modulo `0x11B`,
//!   the definition of `lean/BiVineProof/GF256.lean`) for all bytes; `gfXtime_exact`,
//!   `gfAdd_exact`; `gfMul_fips197` (FIPS-197 Section 4.2 vectors).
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
//! * `gfIswMul3_exact`, `gfIswRefresh3_exact`: the XOR of the output shares is the product (the
//!   input) of the XOR of the input shares, for every value of the masks.
//!   `gfIswInvNz3_exact`: for every value of the 30 mask bytes, the output shares XOR to
//!   `gfInv x` and to `x^255` (`1` if `x ≠ 0`, `0` if `x = 0`), `x` the XOR of the input shares.
//! * `gfNonzeroFromU64_exact`: `gfNonzeroFromU64 x = (x mod 255) + 1` for every `u64`.
//!
//! `tests/gf256.rs` checks every function against an independent reference written in the
//! test (long-division reduction) and `tests/equivalence.rs` against `bivine-kem`: all 65,536
//! products and carry-less products, all 32,768 reductions, the inverse of every byte, random
//! rows, dot products, sharings and sampler inputs. The masking security statements
//! (uniformity of XOR sharings, probing security of the ISW gadgets) are proved in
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

/-- Multiplication by `x`: shift left, then XOR `0x1B` under the mask `0 - (a >> 7)`
    (`bivine_kem::simd::xtime`). -/
@[export gf_xtime_verified]
def gfXtime (a : UInt8) : UInt8 := (a <<< 1) ^^^ ((0x1B : UInt8) &&& ((0 : UInt8) - (a >>> 7)))

/-- `bivine_kem::field::clmul8`: carry-less product of two bytes (degree ≤ 14) from sixteen
    32-bit integer products of the bit classes `x & 0x11`, `x & 0x22`, `x & 0x44`, `x & 0x88`. -/
@[export gf_clmul8_verified]
def gfClmul8 (a b : UInt8) : UInt16 :=
  let a : UInt32 := a.toUInt32
  let b : UInt32 := b.toUInt32
  let a0 := a &&& 0x11
  let a1 := a &&& 0x22
  let a2 := a &&& 0x44
  let a3 := a &&& 0x88
  let b0 := b &&& 0x11
  let b1 := b &&& 0x22
  let b2 := b &&& 0x44
  let b3 := b &&& 0x88
  let z0 := (a0 * b0) ^^^ (a1 * b3) ^^^ (a2 * b2) ^^^ (a3 * b1)
  let z1 := (a0 * b1) ^^^ (a1 * b0) ^^^ (a2 * b3) ^^^ (a3 * b2)
  let z2 := (a0 * b2) ^^^ (a1 * b1) ^^^ (a2 * b0) ^^^ (a3 * b3)
  let z3 := (a0 * b3) ^^^ (a1 * b2) ^^^ (a2 * b1) ^^^ (a3 * b0)
  ((z0 &&& 0x1111) ||| (z1 &&& 0x2222) ||| (z2 &&& 0x4444) ||| (z3 &&& 0x8888)).toUInt16

/-- `bivine_kem::field::reduce15`: reduction of a polynomial of degree ≤ 14 modulo `0x11B` by
    two folds of the high byte (`x^8 = x^4 + x^3 + x + 1`), shifts and XORs only. -/
@[export gf_reduce15_verified]
def gfReduce15 (x : UInt16) : UInt8 :=
  let x : UInt32 := x.toUInt32
  let h : UInt32 := x >>> 8
  let x : UInt32 := (x &&& (0xFF : UInt32)) ^^^ h ^^^ (h <<< 1) ^^^ (h <<< 3) ^^^ (h <<< 4)
  let h : UInt32 := x >>> 8
  ((x &&& (0xFF : UInt32)) ^^^ h ^^^ (h <<< 1) ^^^ (h <<< 3) ^^^ (h <<< 4)).toUInt8

/-- Field multiplication `bivine_kem::field::Fp::mul` = `reduce15(clmul8(a, b))`. -/
@[export gf_mul_verified]
def gfMul (a b : UInt8) : UInt8 := gfReduce15 (gfClmul8 a b)

/-- Constant-time inversion `a^254` with the chain of `bivine_kem::field::Fp::inv`: `x^2`, then
    six times `sq = sq^2; acc = acc * sq` (13 multiplications; `gfInv 0 = 0`). -/
@[export gf_inv_verified]
def gfInv (a : UInt8) : UInt8 :=
  let s1 := gfMul a a
  let s2 := gfMul s1 s1
  let c2 := gfMul s1 s2
  let s3 := gfMul s2 s2
  let c3 := gfMul c2 s3
  let s4 := gfMul s3 s3
  let c4 := gfMul c3 s4
  let s5 := gfMul s4 s4
  let c5 := gfMul c4 s5
  let s6 := gfMul s5 s5
  let c6 := gfMul c5 s6
  let s7 := gfMul s6 s6
  gfMul c6 s7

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

/-- The carry-less product distributes over XOR in its first argument (for all naturals). -/
theorem gfClmulSpec_xor_left (a a' b : Nat) :
    gfClmulSpec (a ^^^ a') b = gfClmulSpec a b ^^^ gfClmulSpec a' b := by
  unfold gfClmulSpec; rw [← gfXorSum_xor]
  apply gfXorSum_congr; intro k _
  rw [Nat.shiftLeft_xor_distrib, gf_ite_of_xor]

/-- The carry-less product distributes over XOR in its second argument (for all naturals). -/
theorem gfClmulSpec_xor_right (a b b' : Nat) :
    gfClmulSpec a (b ^^^ b') = gfClmulSpec a b ^^^ gfClmulSpec a b' := by
  unfold gfClmulSpec; rw [← gfXorSum_xor]
  apply gfXorSum_congr; intro k _
  rw [Nat.testBit_xor, gf_ite_xor]

/-- `gfMulSpec` distributes over XOR in its first argument (for all naturals). -/
theorem gfMulSpec_xor_left (a a' b : Nat) :
    gfMulSpec (a ^^^ a') b = gfMulSpec a b ^^^ gfMulSpec a' b := by
  unfold gfMulSpec gfReduceSpec; rw [gfClmulSpec_xor_left, gfReduceAux_xor]

/-- `gfMulSpec` distributes over XOR in its second argument (for all naturals). -/
theorem gfMulSpec_xor_right (a b b' : Nat) :
    gfMulSpec a (b ^^^ b') = gfMulSpec a b ^^^ gfMulSpec a b' := by
  unfold gfMulSpec gfReduceSpec; rw [gfClmulSpec_xor_right, gfReduceAux_xor]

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
-- `clmul8` is the carry-less product
-- ============================================================================
/-- `clmul8` on naturals (the products of the bit classes cannot overflow 32 bits). -/
private def gfClmulNat (a b : Nat) : Nat :=
  let a0 := a &&& 0x11
  let a1 := a &&& 0x22
  let a2 := a &&& 0x44
  let a3 := a &&& 0x88
  let b0 := b &&& 0x11
  let b1 := b &&& 0x22
  let b2 := b &&& 0x44
  let b3 := b &&& 0x88
  let z0 := (a0 * b0) ^^^ (a1 * b3) ^^^ (a2 * b2) ^^^ (a3 * b1)
  let z1 := (a0 * b1) ^^^ (a1 * b0) ^^^ (a2 * b3) ^^^ (a3 * b2)
  let z2 := (a0 * b2) ^^^ (a1 * b1) ^^^ (a2 * b0) ^^^ (a3 * b3)
  let z3 := (a0 * b3) ^^^ (a1 * b2) ^^^ (a2 * b1) ^^^ (a3 * b0)
  (z0 &&& 0x1111) ||| (z1 &&& 0x2222) ||| (z2 &&& 0x4444) ||| (z3 &&& 0x8888)

private theorem gf_mulmod (x y m m' : Nat) (hm : m ≤ 255) (hm' : m' ≤ 255) :
    (x &&& m) * (y &&& m') % 2 ^ 32 = (x &&& m) * (y &&& m') := by
  have h1 : x &&& m ≤ m := Nat.and_le_right
  have h2 : y &&& m' ≤ m' := Nat.and_le_right
  have h3 : (x &&& m) * (y &&& m') ≤ 255 * 255 := Nat.mul_le_mul (by omega) (by omega)
  exact Nat.mod_eq_of_lt (by omega)

private theorem gfClmul8_toNat (a b : UInt8) : (gfClmul8 a b).toNat = gfClmulNat a.toNat b.toNat := by
  unfold gfClmul8 gfClmulNat
  simp only [UInt32.toNat_toUInt16, UInt32.toNat_or, UInt32.toNat_and, UInt32.toNat_xor,
    UInt32.toNat_mul, UInt8.toNat_toUInt32, UInt32.reduceToNat]
  simp (disch := decide) only [gf_mulmod]
  apply Nat.mod_eq_of_lt
  exact Nat.or_lt_two_pow (Nat.or_lt_two_pow (Nat.or_lt_two_pow (Nat.and_lt_two_pow _ (by decide))
    (Nat.and_lt_two_pow _ (by decide))) (Nat.and_lt_two_pow _ (by decide))) (Nat.and_lt_two_pow _ (by decide))

/-- The four values of the bit class `i` (bits `i` and `i + 4`). -/
private def gfCls : Nat → List Nat
  | 0 => [0, 1, 16, 17]
  | 1 => [0, 2, 32, 34]
  | 2 => [0, 4, 64, 68]
  | _ => [0, 8, 128, 136]

private def gfClsMask : Nat → Nat
  | 0 => 0x1111
  | 1 => 0x2222
  | 2 => 0x4444
  | _ => 0x8888

/-- The integer product of a class-`i` and a class-`j` value, masked with the class of `i + j`,
    is their carry-less product (the at most two colliding bit pairs carry into other classes). -/
private theorem gf_cls_pair : ∀ i, i < 4 → ∀ j, j < 4 → ∀ x ∈ gfCls i, ∀ y ∈ gfCls j,
    x * y &&& gfClsMask ((i + j) % 4) = gfClmulSpec x y := by
  decide +kernel

private theorem gf_cls_mem : ∀ a, a < 256 →
    a &&& 0x11 ∈ gfCls 0 ∧ a &&& 0x22 ∈ gfCls 1 ∧ a &&& 0x44 ∈ gfCls 2 ∧ a &&& 0x88 ∈ gfCls 3 := by
  decide +kernel

private theorem gf_cls_split : ∀ a, a < 256 →
    a = (a &&& 0x11) ^^^ (a &&& 0x22) ^^^ (a &&& 0x44) ^^^ (a &&& 0x88) := by
  decide +kernel

/-- The OR of the four masked class sums is their XOR (the masks are disjoint). -/
private theorem gf_or4 (z0 z1 z2 z3 : Nat) :
    (z0 &&& 0x1111) ||| (z1 &&& 0x2222) ||| (z2 &&& 0x4444) ||| (z3 &&& 0x8888) =
      (z0 &&& 0x1111) ^^^ (z1 &&& 0x2222) ^^^ (z2 &&& 0x4444) ^^^ (z3 &&& 0x8888) := by
  apply Nat.eq_of_testBit_eq; intro i
  have hd : ∀ m m' : Nat, m &&& m' = 0 → (m.testBit i && m'.testBit i) = false := by
    intro m m' h; rw [← Nat.testBit_and, h, Nat.zero_testBit]
  have h01 := hd 0x1111 0x2222 (by decide)
  have h02 := hd 0x1111 0x4444 (by decide)
  have h03 := hd 0x1111 0x8888 (by decide)
  have h12 := hd 0x2222 0x4444 (by decide)
  have h13 := hd 0x2222 0x8888 (by decide)
  have h23 := hd 0x4444 0x8888 (by decide)
  simp only [Nat.testBit_or, Nat.testBit_xor, Nat.testBit_and]
  revert h01 h02 h03 h12 h13 h23
  generalize (0x1111 : Nat).testBit i = m0
  generalize (0x2222 : Nat).testBit i = m1
  generalize (0x4444 : Nat).testBit i = m2
  generalize (0x8888 : Nat).testBit i = m3
  generalize z0.testBit i = x0
  generalize z1.testBit i = x1
  generalize z2.testBit i = x2
  generalize z3.testBit i = x3
  revert m0 m1 m2 m3 x0 x1 x2 x3
  decide

private theorem gfClmulNat_eq (a b : Nat) (ha : a < 256) (hb : b < 256) :
    gfClmulNat a b = gfClmulSpec a b := by
  obtain ⟨a0, a1, a2, a3⟩ := gf_cls_mem a ha
  obtain ⟨b0, b1, b2, b3⟩ := gf_cls_mem b hb
  have p : ∀ i j, i < 4 → j < 4 → ∀ x ∈ gfCls i, ∀ y ∈ gfCls j,
      x * y &&& gfClsMask ((i + j) % 4) = gfClmulSpec x y := fun i j hi hj => gf_cls_pair i hi j hj
  unfold gfClmulNat
  rw [gf_or4]
  simp only [Nat.and_xor_distrib_right]
  have e00 : (a &&& 0x11) * (b &&& 0x11) &&& 0x1111 = gfClmulSpec (a &&& 0x11) (b &&& 0x11) :=
    p 0 0 (by decide) (by decide) _ a0 _ b0
  have e01 : (a &&& 0x11) * (b &&& 0x22) &&& 0x2222 = gfClmulSpec (a &&& 0x11) (b &&& 0x22) :=
    p 0 1 (by decide) (by decide) _ a0 _ b1
  have e02 : (a &&& 0x11) * (b &&& 0x44) &&& 0x4444 = gfClmulSpec (a &&& 0x11) (b &&& 0x44) :=
    p 0 2 (by decide) (by decide) _ a0 _ b2
  have e03 : (a &&& 0x11) * (b &&& 0x88) &&& 0x8888 = gfClmulSpec (a &&& 0x11) (b &&& 0x88) :=
    p 0 3 (by decide) (by decide) _ a0 _ b3
  have e10 : (a &&& 0x22) * (b &&& 0x11) &&& 0x2222 = gfClmulSpec (a &&& 0x22) (b &&& 0x11) :=
    p 1 0 (by decide) (by decide) _ a1 _ b0
  have e11 : (a &&& 0x22) * (b &&& 0x22) &&& 0x4444 = gfClmulSpec (a &&& 0x22) (b &&& 0x22) :=
    p 1 1 (by decide) (by decide) _ a1 _ b1
  have e12 : (a &&& 0x22) * (b &&& 0x44) &&& 0x8888 = gfClmulSpec (a &&& 0x22) (b &&& 0x44) :=
    p 1 2 (by decide) (by decide) _ a1 _ b2
  have e13 : (a &&& 0x22) * (b &&& 0x88) &&& 0x1111 = gfClmulSpec (a &&& 0x22) (b &&& 0x88) :=
    p 1 3 (by decide) (by decide) _ a1 _ b3
  have e20 : (a &&& 0x44) * (b &&& 0x11) &&& 0x4444 = gfClmulSpec (a &&& 0x44) (b &&& 0x11) :=
    p 2 0 (by decide) (by decide) _ a2 _ b0
  have e21 : (a &&& 0x44) * (b &&& 0x22) &&& 0x8888 = gfClmulSpec (a &&& 0x44) (b &&& 0x22) :=
    p 2 1 (by decide) (by decide) _ a2 _ b1
  have e22 : (a &&& 0x44) * (b &&& 0x44) &&& 0x1111 = gfClmulSpec (a &&& 0x44) (b &&& 0x44) :=
    p 2 2 (by decide) (by decide) _ a2 _ b2
  have e23 : (a &&& 0x44) * (b &&& 0x88) &&& 0x2222 = gfClmulSpec (a &&& 0x44) (b &&& 0x88) :=
    p 2 3 (by decide) (by decide) _ a2 _ b3
  have e30 : (a &&& 0x88) * (b &&& 0x11) &&& 0x8888 = gfClmulSpec (a &&& 0x88) (b &&& 0x11) :=
    p 3 0 (by decide) (by decide) _ a3 _ b0
  have e31 : (a &&& 0x88) * (b &&& 0x22) &&& 0x1111 = gfClmulSpec (a &&& 0x88) (b &&& 0x22) :=
    p 3 1 (by decide) (by decide) _ a3 _ b1
  have e32 : (a &&& 0x88) * (b &&& 0x44) &&& 0x2222 = gfClmulSpec (a &&& 0x88) (b &&& 0x44) :=
    p 3 2 (by decide) (by decide) _ a3 _ b2
  have e33 : (a &&& 0x88) * (b &&& 0x88) &&& 0x4444 = gfClmulSpec (a &&& 0x88) (b &&& 0x88) :=
    p 3 3 (by decide) (by decide) _ a3 _ b3
  rw [e00, e01, e02, e03, e10, e11, e12, e13, e20, e21, e22, e23, e30, e31, e32, e33]
  conv => rhs; rw [gf_cls_split a ha, gf_cls_split b hb]
  simp only [gfClmulSpec_xor_left, gfClmulSpec_xor_right]
  ac_rfl

/-- **Exactness of `clmul8`:** the sixteen-multiply kernel of `bivine_kem::field::clmul8`
    computes the carry-less product of every pair of bytes. -/
theorem gfClmul8_exact (a b : UInt8) : (gfClmul8 a b).toNat = gfClmulSpec a.toNat b.toNat := by
  rw [gfClmul8_toNat, gfClmulNat_eq _ _ a.toNat_lt b.toNat_lt]

/-- A carry-less product of two bytes has degree at most 14. -/
theorem gfClmulSpec_lt {a b : Nat} (ha : a < 256) (_hb : b < 256) : gfClmulSpec a b < 2 ^ 15 := by
  unfold gfClmulSpec
  apply gfXorSum_lt; intro k hk
  split
  · rw [Nat.shiftLeft_eq]
    have : 2 ^ k ≤ 2 ^ 7 := Nat.pow_le_pow_right (by decide) (by omega)
    have : a * 2 ^ k ≤ a * 2 ^ 7 := Nat.mul_le_mul_left _ this
    omega
  · exact Nat.two_pow_pos _

-- ============================================================================
-- `reduce15` is the remainder modulo 0x11B
-- ============================================================================
/-- `reduce15` on naturals. -/
private def gfReduceNat (x : Nat) : Nat :=
  let h := x >>> 8
  let y := (x &&& 0xFF) ^^^ h ^^^ (h <<< 1) ^^^ (h <<< 3) ^^^ (h <<< 4)
  let h2 := y >>> 8
  (y &&& 0xFF) ^^^ h2 ^^^ (h2 <<< 1) ^^^ (h2 <<< 3) ^^^ (h2 <<< 4)

private theorem gf_shl_mod (h k : Nat) (hh : h < 2 ^ 12) (hk : k ≤ 4) : h <<< k % 2 ^ 32 = h <<< k := by
  apply Nat.mod_eq_of_lt
  rw [Nat.shiftLeft_eq]
  have : 2 ^ k ≤ 2 ^ 4 := Nat.pow_le_pow_right (by decide) hk
  have : h * 2 ^ k ≤ h * 2 ^ 4 := Nat.mul_le_mul_left _ this
  omega

private theorem gf_shr8_lt (x : Nat) (hx : x < 2 ^ 16) : x >>> 8 < 2 ^ 8 := by
  rw [Nat.shiftRight_eq_div_pow]; omega

private theorem gfReduce15_toNat (x : UInt16) : (gfReduce15 x).toNat = gfReduceNat x.toNat := by
  have hx : x.toNat < 2 ^ 16 := x.toNat_lt
  unfold gfReduce15 gfReduceNat
  simp only [UInt32.toNat_toUInt8, UInt32.toNat_xor, UInt32.toNat_and, UInt32.toNat_shiftRight,
    UInt32.toNat_shiftLeft, UInt16.toNat_toUInt32, UInt32.reduceToNat, Nat.reduceMod]
  generalize x.toNat = X at hx ⊢
  have h1 : X >>> 8 < 2 ^ 12 := by have := gf_shr8_lt X hx; omega
  rw [gf_shl_mod _ _ h1 (by decide), gf_shl_mod _ _ h1 (by decide), gf_shl_mod _ _ h1 (by decide)]
  have hs : ∀ (Z B : Nat), Z < 2 ^ B → ∀ k, k ≤ 4 → Z <<< k < 2 ^ (B + 4) := by
    intro Z B hZ k hk; rw [Nat.shiftLeft_eq, Nat.pow_add]
    have : 2 ^ k ≤ 2 ^ 4 := Nat.pow_le_pow_right (by decide) hk
    exact Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_lt_of_le hZ this (Nat.two_pow_pos _))
      (Nat.le_refl _)
  have h8 := gf_shr8_lt X hx
  have hy : (X &&& 255 ^^^ X >>> 8 ^^^ X >>> 8 <<< 1 ^^^ X >>> 8 <<< 3 ^^^ X >>> 8 <<< 4) < 2 ^ 12 :=
    Nat.xor_lt_two_pow (Nat.xor_lt_two_pow (Nat.xor_lt_two_pow (Nat.xor_lt_two_pow
      (Nat.and_lt_two_pow _ (by decide)) (by omega)) (hs _ 8 h8 1 (by decide))) (hs _ 8 h8 3 (by decide)))
      (hs _ 8 h8 4 (by decide))
  generalize (X &&& 255 ^^^ X >>> 8 ^^^ X >>> 8 <<< 1 ^^^ X >>> 8 <<< 3 ^^^ X >>> 8 <<< 4) = Y at hy ⊢
  have h4 : Y >>> 8 < 2 ^ 4 := by rw [Nat.shiftRight_eq_div_pow]; omega
  rw [gf_shl_mod _ _ (by omega) (by decide), gf_shl_mod _ _ (by omega) (by decide),
    gf_shl_mod _ _ (by omega) (by decide)]
  apply Nat.mod_eq_of_lt
  exact Nat.xor_lt_two_pow (Nat.xor_lt_two_pow (Nat.xor_lt_two_pow (Nat.xor_lt_two_pow
      (Nat.and_lt_two_pow _ (by decide)) (by omega)) (hs _ 4 h4 1 (by decide))) (hs _ 4 h4 3 (by decide)))
      (hs _ 4 h4 4 (by decide))

private theorem gfReduceNat_additive : GfAdditive gfReduceNat := by
  intro x y
  unfold gfReduceNat
  simp only [Nat.shiftRight_xor_distrib, Nat.and_xor_distrib_right, Nat.shiftLeft_xor_distrib]
  ac_rfl

private theorem gf_reduce_basis : ∀ k, k < 15 → gfReduceNat (2 ^ k) = gfReduceSpec (2 ^ k) := by
  decide +kernel

/-- **Exactness of `reduce15`:** for every polynomial of degree at most 14, the two-fold kernel
    of `bivine_kem::field::reduce15` computes the remainder modulo `0x11B`. -/
theorem gfReduce15_exact (x : UInt16) (hx : x.toNat < 2 ^ 15) :
    (gfReduce15 x).toNat = gfReduceSpec x.toNat := by
  rw [gfReduce15_toNat]
  exact gf_additive_ext 15 gfReduceNat_additive (fun p q => gfReduceAux_xor 7 p q) gf_reduce_basis
    _ hx

private theorem gf_clmul8_lt (a b : UInt8) : (gfClmul8 a b).toNat < 2 ^ 15 := by
  rw [gfClmul8_exact]; exact gfClmulSpec_lt a.toNat_lt b.toNat_lt

/-- **Exactness of `gfMul`** (`Fp::mul` = `reduce15 ∘ clmul8`): the carry-less product reduced
    modulo `0x11B`, for every pair of bytes. -/
theorem gfMul_exact (a b : UInt8) : (gfMul a b).toNat = gfMulSpec a.toNat b.toNat := by
  unfold gfMul gfMulSpec
  rw [gfReduce15_exact _ (gf_clmul8_lt a b), gfClmul8_exact]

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
  let s1 := gfMulSpec a a
  let s2 := gfMulSpec s1 s1
  let c2 := gfMulSpec s1 s2
  let s3 := gfMulSpec s2 s2
  let c3 := gfMulSpec c2 s3
  let s4 := gfMulSpec s3 s3
  let c4 := gfMulSpec c3 s4
  let s5 := gfMulSpec s4 s4
  let c5 := gfMulSpec c4 s5
  let s6 := gfMulSpec s5 s5
  let c6 := gfMulSpec c5 s6
  let s7 := gfMulSpec s6 s6
  gfMulSpec c6 s7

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

/-- Row-elimination kernel `bivine_kem::simd::ct_row_elim` (= `simd::axpy` in characteristic 2):
    `dst[j] ^= f * piv[j]` for every `j < dst.len()` (`piv[j]` read as 0 past its end). -/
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
-- Whole-slice inner product (`bivine_kem::simd::dot_fp`)
-- ============================================================================
private def gfDotAux (a b : Array UInt8) (i n : Nat) (acc : UInt8) : UInt8 :=
  if _ : i < n then
    gfDotAux a b (i + 1) n (gfAdd acc (gfMul (a.getD i 0) (b.getD i 0)))
  else
    acc
termination_by n - i

/-- Whole-slice inner product `Σ a[i] * b[i]` over the first `min(len a, len b)` entries
    (`bivine_kem::simd::dot_fp`, which requires equal lengths). -/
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
-- 3-share ISW gadgets over GF(2^8) (every `+` and `-` is XOR)
-- ============================================================================
/-- Second-order 3-share ISW multiplication: the share computation of
    `bivine_kem::masked::isw_mul3_ref` on `a` and the refreshed `b`. -/
@[export gf_isw_mul3_verified]
def gfIswMul3 (a0 a1 a2 b0 b1 b2 r01 r02 r12 : UInt8) : UInt8 × UInt8 × UInt8 :=
  let z01 := gfAdd (gfAdd r01 (gfMul a0 b1)) (gfMul a1 b0)
  let z02 := gfAdd (gfAdd r02 (gfMul a0 b2)) (gfMul a2 b0)
  let z12 := gfAdd (gfAdd r12 (gfMul a1 b2)) (gfMul a2 b1)
  let c0 := gfAdd (gfAdd (gfMul a0 b0) r01) r02
  let c1 := gfAdd (gfAdd (gfMul a1 b1) z01) r12
  let c2 := gfAdd (gfAdd (gfMul a2 b2) z02) z12
  (c0, c1, c2)

/-- Barthe et al. 3-mask 3-share refresh `bivine_kem::baremetal::isw_refresh3_fp_nostd`
    (= `masked::isw_refresh3_fp` with the masks drawn in the order `r01, r02, r12`). -/
@[export gf_isw_refresh3_verified]
def gfIswRefresh3 (a0 a1 a2 r01 r02 r12 : UInt8) : UInt8 × UInt8 × UInt8 :=
  (gfAdd (gfAdd a0 r01) r02, gfAdd (gfAdd a1 r12) r01, gfAdd (gfAdd a2 r02) r12)

private theorem gf_u8_xor_left_comm (a b c : UInt8) : a ^^^ (b ^^^ c) = b ^^^ (a ^^^ c) := by
  rw [← UInt8.xor_assoc, UInt8.xor_comm a b, UInt8.xor_assoc]

private theorem gf_u8_xor_cancel_left (a b : UInt8) : a ^^^ (a ^^^ b) = b := by
  rw [← UInt8.xor_assoc, UInt8.xor_self, UInt8.zero_xor]

set_option linter.unusedSimpArgs false in
/-- **Exactness of `gfIswMul3`:** `c0 ^ c1 ^ c2 = (a0 ^ a1 ^ a2) * (b0 ^ b1 ^ b2)` for all masks. -/
theorem gfIswMul3_exact (a0 a1 a2 b0 b1 b2 r01 r02 r12 : UInt8) :
    let out := gfIswMul3 a0 a1 a2 b0 b1 b2 r01 r02 r12
    out.1 ^^^ out.2.1 ^^^ out.2.2 = gfMul (a0 ^^^ a1 ^^^ a2) (b0 ^^^ b1 ^^^ b2) := by
  simp only [gfIswMul3, gfAdd, gfMul_xor_left, gfMul_xor_right, UInt8.xor_assoc, UInt8.xor_comm,
    gf_u8_xor_left_comm, UInt8.xor_self, gf_u8_xor_cancel_left, UInt8.xor_zero, UInt8.zero_xor]

set_option linter.unusedSimpArgs false in
/-- **Exactness of `gfIswRefresh3`:** the refresh preserves the XOR of the shares for all masks. -/
theorem gfIswRefresh3_exact (a0 a1 a2 r01 r02 r12 : UInt8) :
    let out := gfIswRefresh3 a0 a1 a2 r01 r02 r12
    out.1 ^^^ out.2.1 ^^^ out.2.2 = a0 ^^^ a1 ^^^ a2 := by
  simp only [gfIswRefresh3, gfAdd, UInt8.xor_assoc, UInt8.xor_comm, gf_u8_xor_left_comm,
    UInt8.xor_self, gf_u8_xor_cancel_left, UInt8.xor_zero, UInt8.zero_xor]

-- ============================================================================
-- 3-share inverse and nonzero indicator (`bivine_kem::masked::isw_inv_and_nz3`)
-- ============================================================================
/-- Share-wise squaring (`isw_pow2k3` with `e = 1`). -/
private def gfSq3 (x : UInt8 × UInt8 × UInt8) : UInt8 × UInt8 × UInt8 :=
  (gfMul x.1 x.1, gfMul x.2.1 x.2.1, gfMul x.2.2 x.2.2)

/-- `isw_mul3_ref(a, b)` with the six mask bytes at `r[o..o+6]`: refresh of `b` with
    `r01, r02, r12`, then the ISW product with the next three. -/
private def gfIswMul3Ref (a b : UInt8 × UInt8 × UInt8) (r : Array UInt8) (o : Nat) :
    UInt8 × UInt8 × UInt8 :=
  let br := gfIswRefresh3 b.1 b.2.1 b.2.2 (r.getD o 0) (r.getD (o + 1) 0) (r.getD (o + 2) 0)
  gfIswMul3 a.1 a.2.1 a.2.2 br.1 br.2.1 br.2.2 (r.getD (o + 3) 0) (r.getD (o + 4) 0)
    (r.getD (o + 5) 0)

/-- `bivine_kem::masked::isw_inv_and_nz3` on the shares `(x0, x1, x2)`, the 30 mask bytes in
    the order the mask RNG yields them: returns the shares of `x^254` and of `x^255`. -/
@[export gf_isw_inv_and_nz3_verified]
def gfIswInvNz3 (x0 x1 x2 : UInt8) (r : Array UInt8) :
    (UInt8 × UInt8 × UInt8) × (UInt8 × UInt8 × UInt8) :=
  let x1s := (x0, x1, x2)
  let x2s := gfSq3 x1s
  let x3s := gfIswMul3Ref x2s x1s r 0
  let x12 := gfSq3 (gfSq3 x3s)
  let x15 := gfIswMul3Ref x12 x3s r 6
  let x240 := gfSq3 (gfSq3 (gfSq3 (gfSq3 x15)))
  let x252 := gfIswMul3Ref x240 x12 r 12
  let x254 := gfIswMul3Ref x252 x2s r 18
  let x255 := gfIswMul3Ref x254 x1s r 24
  (x254, x255)

private def gfSum3 (x : UInt8 × UInt8 × UInt8) : UInt8 := x.1 ^^^ x.2.1 ^^^ x.2.2

set_option linter.unusedSimpArgs false in
private theorem gfSq3_sum (x : UInt8 × UInt8 × UInt8) : gfSum3 (gfSq3 x) = gfMul (gfSum3 x) (gfSum3 x) := by
  obtain ⟨a, b, c⟩ := x
  simp only [gfSum3, gfSq3, gfMul_xor_left, gfMul_xor_right, gfMul_comm b a, gfMul_comm c a,
    gfMul_comm c b, UInt8.xor_assoc, gf_u8_xor_left_comm, gf_u8_xor_cancel_left, UInt8.xor_self,
    UInt8.xor_zero, UInt8.zero_xor]

private theorem gfIswMul3Ref_sum (a b : UInt8 × UInt8 × UInt8) (r : Array UInt8) (o : Nat) :
    gfSum3 (gfIswMul3Ref a b r o) = gfMul (gfSum3 a) (gfSum3 b) := by
  unfold gfIswMul3Ref gfSum3
  rw [gfIswMul3_exact, gfIswRefresh3_exact]

private def gfPowChain (x : UInt8) : UInt8 × UInt8 :=
  let x2 := gfMul x x
  let x3 := gfMul x2 x
  let x12 := gfMul (gfMul x3 x3) (gfMul x3 x3)
  let x15 := gfMul x12 x3
  let x30 := gfMul x15 x15
  let x60 := gfMul x30 x30
  let x120 := gfMul x60 x60
  let x240 := gfMul x120 x120
  let x252 := gfMul x240 x12
  let x254 := gfMul x252 x2
  (x254, gfMul x254 x)

private def gfPowChainSpec (x : Nat) : Nat × Nat :=
  let x2 := gfMulSpec x x
  let x3 := gfMulSpec x2 x
  let x12 := gfMulSpec (gfMulSpec x3 x3) (gfMulSpec x3 x3)
  let x15 := gfMulSpec x12 x3
  let x30 := gfMulSpec x15 x15
  let x60 := gfMulSpec x30 x30
  let x120 := gfMulSpec x60 x60
  let x240 := gfMulSpec x120 x120
  let x252 := gfMulSpec x240 x12
  let x254 := gfMulSpec x252 x2
  (x254, gfMulSpec x254 x)

private theorem gfPowChainSpec_check : ∀ a, a < 256 →
    (gfPowChainSpec a).1 = gfInvSpec a ∧ (gfPowChainSpec a).2 = (if a = 0 then 0 else 1) := by
  decide +kernel

private theorem gfPowChain_check (x : UInt8) :
    (gfPowChain x).1 = gfInv x ∧ (gfPowChain x).2 = (if x = 0 then 0 else 1) := by
  have h := gfPowChainSpec_check x.toNat x.toNat_lt
  have e1 : (gfPowChain x).1.toNat = (gfPowChainSpec x.toNat).1 := by
    simp only [gfPowChain, gfPowChainSpec, gfMul_exact]
  have e2 : (gfPowChain x).2.toNat = (gfPowChainSpec x.toNat).2 := by
    simp only [gfPowChain, gfPowChainSpec, gfMul_exact]
  refine ⟨gf_u8_ext (by rw [e1, gfInv_toNat]; exact h.1), gf_u8_ext ?_⟩
  rw [e2, h.2]
  by_cases hx : x = 0
  · subst hx; rfl
  · have hn : x.toNat ≠ 0 := fun h0 => hx (gf_u8_ext h0)
    simp only [hn, hx, ↓reduceIte]; rfl

/-- **Exactness of `gfIswInvNz3`:** for every value of the 30 mask bytes, the first output shares
    XOR to `gfInv x` and the second to `x^255` (`0` for `x = 0`, else `1`), where `x` is the XOR of
    the input shares. -/
theorem gfIswInvNz3_exact (x0 x1 x2 : UInt8) (r : Array UInt8) :
    let out := gfIswInvNz3 x0 x1 x2 r
    out.1.1 ^^^ out.1.2.1 ^^^ out.1.2.2 = gfInv (x0 ^^^ x1 ^^^ x2) ∧
    out.2.1 ^^^ out.2.2.1 ^^^ out.2.2.2 = (if x0 ^^^ x1 ^^^ x2 = 0 then 0 else 1) := by
  have h := gfPowChain_check (x0 ^^^ x1 ^^^ x2)
  unfold gfPowChain at h
  show gfSum3 (gfIswInvNz3 x0 x1 x2 r).1 = _ ∧ gfSum3 (gfIswInvNz3 x0 x1 x2 r).2 = _
  unfold gfIswInvNz3
  simp only [gfIswMul3Ref_sum, gfSq3_sum]
  exact h

-- ============================================================================
-- Uniform nonzero sampler (`bivine_kem::field::ct_nonzero_fp_from_u64`)
-- ============================================================================
/-- The byte-sum loop of `ct_nonzero_fp_from_u64`: `s += ((x >> (8 * i)) & 0xFF) as u32` for
    `i = i0..8`. -/
private def gfByteSum (x : UInt64) (i : Nat) (s : UInt32) : UInt32 :=
  if _ : i < 8 then
    gfByteSum x (i + 1) (s + ((x >>> (8 * UInt64.ofNat i)) &&& 0xFF).toUInt32)
  else
    s
termination_by 8 - i

/-- One fold `(s & 0xFF) + (s >> 8)` (`256 = 1 mod 255`). -/
private def gfFold255 (s : UInt32) : UInt32 := (s &&& (0xFF : UInt32)) + (s >>> (8 : UInt32))

/-- Constant-time `s ↦ (s mod 255) + 1` for `s ≤ 255` (maps 255 to 0, then adds 1). -/
private def gfMap255 (s : UInt32) : UInt8 :=
  let d := s - 255
  let keep := (0 : UInt32) - (d >>> 31)
  let r := (s &&& keep) ||| (d &&& ~~~keep)
  r.toUInt8 + 1

/-- `bivine_kem::field::ct_nonzero_fp_from_u64`: `(x mod 255) + 1` without division, the byte
    sum of `x` folded twice. -/
@[export gf_nonzero_from_u64_verified]
def gfNonzeroFromU64 (x : UInt64) : UInt8 :=
  gfMap255 (gfFold255 (gfFold255 (gfByteSum x 0 0)))

private theorem gf_byte_toNat (x : UInt64) (i : Nat) (hi : i < 8) :
    ((x >>> (8 * UInt64.ofNat i)) &&& 0xFF).toUInt32.toNat = x.toNat / 2 ^ (8 * i) % 256 := by
  have hm : (8 * UInt64.ofNat i).toNat = 8 * i := by
    have hi' : (UInt64.ofNat i).toNat = i := UInt64.toNat_ofNat_of_lt' (by
      show i < 2 ^ 64; omega)
    have h8 : (8 : UInt64).toNat = 8 := rfl
    rw [UInt64.toNat_mul, hi', h8]
    exact Nat.mod_eq_of_lt (by omega)
  rw [UInt64.toNat_toUInt32, UInt64.toNat_and, UInt64.toNat_shiftRight, hm,
    Nat.mod_eq_of_lt (a := 8 * i) (by omega), show (255 : UInt64).toNat = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]
  exact Nat.mod_eq_of_lt (Nat.lt_of_lt_of_le (Nat.mod_lt _ (by decide)) (by decide))

private theorem gf_digit_step (s y : Nat) : (s + y % 256 + y / 256) % 255 = (s + y) % 255 := by
  omega

/-- Loop invariant: the byte sum so far plus the bytes not yet added (as the number
    `x / 2^(8 i)`) is `x` modulo 255, and the sum is at most `255 i`. -/
private theorem gfByteSum_spec (x : UInt64) (i : Nat) (s : UInt32) (hi : i ≤ 8)
    (hs : s.toNat ≤ 255 * i) :
    (gfByteSum x i s).toNat ≤ 2040 ∧
    (gfByteSum x i s).toNat % 255 = (s.toNat + x.toNat / 2 ^ (8 * i)) % 255 := by
  unfold gfByteSum
  by_cases h : i < 8
  · rw [dite_eq_left h]
    have hb := gf_byte_toNat x i h
    have hb' : x.toNat / 2 ^ (8 * i) % 256 < 256 := Nat.mod_lt _ (by decide)
    have hadd : (s + ((x >>> (8 * UInt64.ofNat i)) &&& 0xFF).toUInt32).toNat =
        s.toNat + x.toNat / 2 ^ (8 * i) % 256 := by
      rw [UInt32.toNat_add, hb]; exact Nat.mod_eq_of_lt (by omega)
    have ih := gfByteSum_spec x (i + 1) _ (by omega) (by rw [hadd]; omega)
    refine ⟨ih.1, ?_⟩
    rw [ih.2, hadd, show 8 * (i + 1) = 8 * i + 8 by omega, Nat.pow_add, ← Nat.div_div_eq_div_mul,
      show (2 : Nat) ^ 8 = 256 from rfl, gf_digit_step]
  · rw [dite_eq_right h]
    have hi8 : i = 8 := by omega
    subst hi8
    have hx : x.toNat / 2 ^ (8 * 8) = 0 := Nat.div_eq_of_lt x.toNat_lt
    rw [hx, Nat.add_zero]
    exact ⟨by omega, rfl⟩
termination_by 8 - i

private theorem gfFold255_toNat (s : UInt32) (hs : s.toNat < 2 ^ 16) :
    (gfFold255 s).toNat = s.toNat % 256 + s.toNat / 256 := by
  unfold gfFold255
  rw [UInt32.toNat_add, UInt32.toNat_and, UInt32.toNat_shiftRight]
  simp only [UInt32.reduceToNat, Nat.reduceMod]
  rw [show (255 : Nat) = 2 ^ 8 - 1 from rfl, Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]
  exact Nat.mod_eq_of_lt (by omega)

private theorem gfMap255_check : ∀ n, n < 256 → (gfMap255 (UInt32.ofNat n)).toNat = n % 255 + 1 := by
  decide +kernel

/-- **Exactness of `gfNonzeroFromU64`:** `(x mod 255) + 1` for every `u64` `x`. -/
theorem gfNonzeroFromU64_exact (x : UInt64) : (gfNonzeroFromU64 x).toNat = x.toNat % 255 + 1 := by
  unfold gfNonzeroFromU64
  have hsum := gfByteSum_spec x 0 0 (by decide) (by decide)
  rw [UInt32.toNat_zero, Nat.zero_add, Nat.mul_zero, Nat.pow_zero, Nat.div_one] at hsum
  generalize gfByteSum x 0 0 = s at hsum
  obtain ⟨hle, hmod⟩ := hsum
  have hf1 := gfFold255_toNat s (by omega)
  have hf2 := gfFold255_toNat (gfFold255 s) (by omega)
  have hle2 : (gfFold255 (gfFold255 s)).toNat < 256 := by omega
  have hm2 : (gfFold255 (gfFold255 s)).toNat % 255 = x.toNat % 255 := by omega
  rw [← UInt32.ofNat_toNat (x := gfFold255 (gfFold255 s)), gfMap255_check _ hle2, hm2]

-- ============================================================================
-- Exactness of `xtime` and the FIPS-197 vectors
-- ============================================================================
/-- **Exactness of `gfXtime`:** multiplication by `x` (the byte `0x02`). -/
theorem gfXtime_exact : ∀ a : UInt8, (gfXtime a).toNat = gfMulSpec 2 a.toNat := by
  decide +kernel

/-- FIPS-197 Section 4.2 vectors: `{57} • {83} = {c1}`, `{57} • {13} = {fe}`, `xtime({57}) = {ae}`. -/
theorem gfMul_fips197 : gfMul 0x57 0x83 = 0xC1 ∧ gfMul 0x57 0x13 = 0xFE ∧ gfXtime 0x57 = 0xAE := by
  decide
"#);
