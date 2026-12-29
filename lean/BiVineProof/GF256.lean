import BiVineProof.MatrixAlg

/-!
# BiVineProof.GF256

The binary field `GF(2^8) = F_2[x] / (x^8 + x^4 + x^3 + x + 1)` (the AES polynomial `0x11B`,
FIPS-197 §4.2) as a `CommRing` instance of `MatrixAlg`, with a verified inverse. No Mathlib,
no `sorry`, no custom axiom, no `native_decide` (only `decide +kernel` on small finite checks).

**Encoding.** An element is a byte `a : Fin 256`; bit `i` of `a.val` is the coefficient of `x^i`.
This is the byte encoding of FIPS-197 and of the Rust kernels in `bench/f256_kernels/`
(`gf_mul_ref`, the Cortex-M3 `gf256::mul`). Field addition is XOR, negation is the identity,
multiplication is the carry-less product reduced modulo `0x11B` (`GF256.mul`). Note that the
`+`/`*` notation of core `Fin 256` (arithmetic mod 256) is *not* the field structure and is never
used here: all field operations go through `GF256.add`/`GF256.mul` (the `CommRing` fields).

**How associativity and distributivity are proved (no `256^3` case split).**
  1. Every map involved is *additive* on all of `Nat` (`f (x ^^^ y) = f x ^^^ f y`), by
     structural proofs from `Nat.testBit_xor`: the carry-less product in each argument
     (`clmul_xor_left`, `clmul_xor_right`) and the long-division reduction (`reduce_xor`).
     Left distributivity is then immediate (`mulNat_xor_right`).
  2. `additive_ext_bits`: two additive maps that agree on the basis `2^k` (`k < n`) agree on
     every `x < 2^n`, because `x = ⊕_{k<n} (x &&& 2^k)` (`decomp_bits`, proved via `testBit`).
     `additive_lt_bits` does the same for upper bounds.
  3. Identities that are additive in each argument therefore reduce to basis checks, done by
     `decide +kernel`: commutativity on 64 pairs, associativity on 512 triples, `1 * a = a` on 8
     values, and the bound `a * b < 256` on 64 pairs.
  The inverse `a^254` (an 11-multiplication addition chain) is checked on all 256 bytes.

Main results: `instance : CommRing GF256`, `GF256.inv_correct` (`a ≠ 0 → a * inv a = 1`,
`inv 0 = 0`), `GF256.mul_eq_zero` (no zero divisors), the characteristic-2 facts
`GF256.add_self`, `GF256.neg_eq`, `GF256.sub_eq_add`, `GF256.sq_add` (Frobenius), and the
FIPS-197 vectors `{57}·{83} = {c1}`, `{57}·{13} = {fe}`.
-/

namespace BiVineProof

namespace GF2p8

/-! ## 1. Polynomials over `F_2` as natural numbers (bit `i` = coefficient of `x^i`) -/

/-- The AES reduction polynomial `x^8 + x^4 + x^3 + x + 1`. -/
def poly : Nat := 0x11B

/-- `xorSum f n = f 0 ^^^ f 1 ^^^ ... ^^^ f (n - 1)`. -/
def xorSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => xorSum f n ^^^ f n

/-- Carry-less (polynomial) product of `a` with the low 8 bits of `b`:
    `⊕_{i<8, bit i of b set} (a <<< i)`. -/
def clmul (a b : Nat) : Nat :=
  xorSum (fun i => if b.testBit i then a <<< i else 0) 8

/-- Long division by `poly`, from bit `8 + k - 1` down to bit `8`: whenever bit `8 + j` is
    set, XOR `poly <<< j` into the remainder. -/
def reduceAux : Nat → Nat → Nat
  | 0, p => p
  | k + 1, p => reduceAux k (p ^^^ (if p.testBit (8 + k) then poly <<< k else 0))

/-- Remainder modulo `poly` of a polynomial of degree at most 14 (bits 14 down to 8). -/
def reduce (p : Nat) : Nat := reduceAux 7 p

/-- `GF(2^8)` product on byte representatives: carry-less product, then reduction mod `0x11B`. -/
def mulNat (a b : Nat) : Nat := reduce (clmul a b)

/-! ## 2. XOR bookkeeping -/

theorem xor_xor_xor_comm (a b c d : Nat) : (a ^^^ b) ^^^ (c ^^^ d) = (a ^^^ c) ^^^ (b ^^^ d) := by
  rw [Nat.xor_assoc, ← Nat.xor_assoc b, Nat.xor_comm b c, Nat.xor_assoc c, ← Nat.xor_assoc]

theorem ite_xor_ite (p q : Bool) (a : Nat) :
    (if (p ^^ q) = true then a else 0) = (if p = true then a else 0) ^^^ (if q = true then a else 0) := by
  cases p <;> cases q <;> simp

theorem ite_of_xor (p : Bool) (a b : Nat) :
    (if p = true then a ^^^ b else 0) = (if p = true then a else 0) ^^^ (if p = true then b else 0) := by
  cases p <;> simp

theorem xorSum_xor (f g : Nat → Nat) :
    ∀ n, xorSum (fun i => f i ^^^ g i) n = xorSum f n ^^^ xorSum g n
  | 0 => by simp [xorSum]
  | n + 1 => by
      simp only [xorSum]
      rw [xorSum_xor f g n, xor_xor_xor_comm]

theorem xorSum_congr {f g : Nat → Nat} :
    ∀ n, (∀ k, k < n → f k = g k) → xorSum f n = xorSum g n
  | 0, _ => rfl
  | n + 1, h => by
      simp only [xorSum]
      rw [xorSum_congr n (fun k hk => h k (by omega)), h n (by omega)]

theorem xorSum_lt {f : Nat → Nat} {m : Nat} :
    ∀ n, (∀ k, k < n → f k < 2 ^ m) → xorSum f n < 2 ^ m
  | 0, _ => Nat.two_pow_pos m
  | n + 1, h => by
      simp only [xorSum]
      exact Nat.xor_lt_two_pow (xorSum_lt n (fun k hk => h k (by omega))) (h n (by omega))

/-! ## 3. Additive maps and the basis-extension lemmas -/

/-- `f` is additive over `F_2`: `f (x ^^^ y) = f x ^^^ f y` for all `x y : Nat`. -/
def Additive (f : Nat → Nat) : Prop := ∀ x y, f (x ^^^ y) = f x ^^^ f y

theorem Additive.map_zero {f : Nat → Nat} (hf : Additive f) : f 0 = 0 := by
  have h := hf 0 0
  simp only [Nat.xor_self] at h
  exact h

theorem Additive.map_xorSum {f : Nat → Nat} (hf : Additive f) (g : Nat → Nat) :
    ∀ n, f (xorSum g n) = xorSum (fun k => f (g k)) n
  | 0 => hf.map_zero
  | n + 1 => by
      simp only [xorSum]
      rw [hf, hf.map_xorSum g n]

theorem Additive.comp {f g : Nat → Nat} (hf : Additive f) (hg : Additive g) :
    Additive (fun x => f (g x)) := by
  intro x y
  simp only [hg x y]
  exact hf _ _

theorem and_two_pow_eq (x k : Nat) : x &&& 2 ^ k = if x.testBit k then 2 ^ k else 0 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and, Nat.testBit_two_pow]
  by_cases h : k = i
  · subst h; cases x.testBit k <;> simp [Nat.testBit_two_pow_self]
  · cases hx : x.testBit k <;> simp [h]

theorem testBit_xorSum_bits (x i : Nat) :
    ∀ n, (xorSum (fun k => x &&& 2 ^ k) n).testBit i = (x.testBit i && decide (i < n))
  | 0 => by simp [xorSum]
  | n + 1 => by
      simp only [xorSum, Nat.testBit_xor, testBit_xorSum_bits x i n, Nat.testBit_and,
        Nat.testBit_two_pow]
      by_cases hin : i < n
      · have h1 : ¬ (n = i) := by omega
        have h2 : i < n + 1 := by omega
        simp [hin, h1, h2]
      · by_cases hni : n = i
        · subst hni; simp
        · have h2 : ¬ (i < n + 1) := by omega
          simp [hin, hni, h2]

/-- Bit decomposition: `x = ⊕_{k<n} (x &&& 2^k)` for every `x < 2^n`. -/
theorem decomp_bits {n x : Nat} (hx : x < 2 ^ n) : x = xorSum (fun k => x &&& 2 ^ k) n := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [testBit_xorSum_bits]
  by_cases hi : i < n
  · simp [hi]
  · have hle : 2 ^ n ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
    simp [hi, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hx hle)]

/-- Two additive maps that agree on the `n` basis vectors `2^k` agree on every `x < 2^n`. -/
theorem additive_ext_bits (n : Nat) {f g : Nat → Nat} (hf : Additive f) (hg : Additive g)
    (h : ∀ k, k < n → f (2 ^ k) = g (2 ^ k)) : ∀ x, x < 2 ^ n → f x = g x := by
  intro x hx
  rw [decomp_bits hx, hf.map_xorSum, hg.map_xorSum]
  apply xorSum_congr; intro k hk
  rw [and_two_pow_eq]
  cases x.testBit k
  · simp [hf.map_zero, hg.map_zero]
  · simpa using h k hk

/-- An additive map that sends the `n` basis vectors below `2^m` sends every `x < 2^n` below `2^m`. -/
theorem additive_lt_bits (n m : Nat) {f : Nat → Nat} (hf : Additive f)
    (h : ∀ k, k < n → f (2 ^ k) < 2 ^ m) : ∀ x, x < 2 ^ n → f x < 2 ^ m := by
  intro x hx
  rw [decomp_bits hx, hf.map_xorSum]
  apply xorSum_lt; intro k hk
  rw [and_two_pow_eq]
  cases x.testBit k
  · simp [hf.map_zero]; exact Nat.two_pow_pos m
  · simpa using h k hk

/-- Byte version of `additive_ext_bits` for maps of two arguments, additive in each. -/
theorem additive_ext2 {F G : Nat → Nat → Nat}
    (hF1 : ∀ b, Additive (fun a => F a b)) (hF2 : ∀ a, Additive (F a))
    (hG1 : ∀ b, Additive (fun a => G a b)) (hG2 : ∀ a, Additive (G a))
    (h : ∀ i, i < 8 → ∀ j, j < 8 → F (2 ^ i) (2 ^ j) = G (2 ^ i) (2 ^ j)) :
    ∀ a, a < 256 → ∀ b, b < 256 → F a b = G a b := by
  intro a ha b hb
  have hrow : ∀ i, i < 8 → F (2 ^ i) b = G (2 ^ i) b := fun i hi =>
    additive_ext_bits 8 (hF2 _) (hG2 _) (fun j hj => h i hi j hj) b hb
  exact additive_ext_bits 8 (f := fun a => F a b) (g := fun a => G a b) (hF1 b) (hG1 b) hrow a ha

/-- Byte version of `additive_ext_bits` for maps of three arguments, additive in each. -/
theorem additive_ext3 {F G : Nat → Nat → Nat → Nat}
    (hF1 : ∀ b c, Additive (fun a => F a b c)) (hF2 : ∀ a c, Additive (fun b => F a b c))
    (hF3 : ∀ a b, Additive (F a b))
    (hG1 : ∀ b c, Additive (fun a => G a b c)) (hG2 : ∀ a c, Additive (fun b => G a b c))
    (hG3 : ∀ a b, Additive (G a b))
    (h : ∀ i, i < 8 → ∀ j, j < 8 → ∀ k, k < 8 →
      F (2 ^ i) (2 ^ j) (2 ^ k) = G (2 ^ i) (2 ^ j) (2 ^ k)) :
    ∀ a, a < 256 → ∀ b, b < 256 → ∀ c, c < 256 → F a b c = G a b c := by
  intro a ha b hb c hc
  have hrow : ∀ i, i < 8 → F (2 ^ i) b c = G (2 ^ i) b c := fun i hi =>
    additive_ext2 (F := F (2 ^ i)) (G := G (2 ^ i)) (fun c => hF2 _ c) (hF3 _) (fun c => hG2 _ c)
      (hG3 _) (fun j hj k hk => h i hi j hj k hk) b hb c hc
  exact additive_ext_bits 8 (f := fun a => F a b c) (g := fun a => G a b c) (hF1 b c) (hG1 b c)
    hrow a ha

/-! ## 4. Additivity of the carry-less product and of the reduction -/

theorem clmul_xor_left (a a' b : Nat) : clmul (a ^^^ a') b = clmul a b ^^^ clmul a' b := by
  unfold clmul
  rw [← xorSum_xor]
  apply xorSum_congr; intro k _
  rw [Nat.shiftLeft_xor_distrib, ite_of_xor]

theorem clmul_xor_right (a b b' : Nat) : clmul a (b ^^^ b') = clmul a b ^^^ clmul a b' := by
  unfold clmul
  rw [← xorSum_xor]
  apply xorSum_congr; intro k _
  rw [Nat.testBit_xor, ite_xor_ite]

theorem reduceAux_xor : ∀ (k p q : Nat), reduceAux k (p ^^^ q) = reduceAux k p ^^^ reduceAux k q
  | 0, _, _ => rfl
  | k + 1, p, q => by
      simp only [reduceAux]
      rw [Nat.testBit_xor, ite_xor_ite, xor_xor_xor_comm, reduceAux_xor k]

theorem reduce_xor (p q : Nat) : reduce (p ^^^ q) = reduce p ^^^ reduce q := reduceAux_xor 7 p q

theorem mulNat_xor_left (a a' b : Nat) : mulNat (a ^^^ a') b = mulNat a b ^^^ mulNat a' b := by
  unfold mulNat; rw [clmul_xor_left, reduce_xor]

theorem mulNat_xor_right (a b b' : Nat) : mulNat a (b ^^^ b') = mulNat a b ^^^ mulNat a b' := by
  unfold mulNat; rw [clmul_xor_right, reduce_xor]

theorem additive_mul_left (b : Nat) : Additive (fun a => mulNat a b) :=
  fun a a' => mulNat_xor_left a a' b

theorem additive_mul_right (a : Nat) : Additive (mulNat a) :=
  fun b b' => mulNat_xor_right a b b'

/-! ## 5. Basis checks (`decide +kernel`) and the ring identities on bytes -/

theorem basis_lt : ∀ i, i < 8 → ∀ j, j < 8 → mulNat (2 ^ i) (2 ^ j) < 2 ^ 8 := by
  decide +kernel

theorem basis_comm : ∀ i, i < 8 → ∀ j, j < 8 → mulNat (2 ^ i) (2 ^ j) = mulNat (2 ^ j) (2 ^ i) := by
  decide +kernel

theorem basis_assoc : ∀ i, i < 8 → ∀ j, j < 8 → ∀ k, k < 8 →
    mulNat (mulNat (2 ^ i) (2 ^ j)) (2 ^ k) = mulNat (2 ^ i) (mulNat (2 ^ j) (2 ^ k)) := by
  decide +kernel

theorem basis_one_mul : ∀ k, k < 8 → mulNat 1 (2 ^ k) = 2 ^ k := by
  decide +kernel

/-- The product of two bytes is a byte. -/
theorem mulNat_lt {a b : Nat} (ha : a < 256) (hb : b < 256) : mulNat a b < 256 := by
  have hcol : ∀ i, i < 8 → mulNat (2 ^ i) b < 2 ^ 8 := fun i hi =>
    additive_lt_bits 8 8 (additive_mul_right _) (fun j hj => basis_lt i hi j hj) b hb
  exact additive_lt_bits 8 8 (additive_mul_left b) hcol a ha

theorem mulNat_comm {a b : Nat} (ha : a < 256) (hb : b < 256) : mulNat a b = mulNat b a :=
  additive_ext2 (F := mulNat) (G := fun a b => mulNat b a)
    additive_mul_left additive_mul_right
    (fun b => additive_mul_right b) (fun a => additive_mul_left a)
    basis_comm a ha b hb

theorem mulNat_assoc {a b c : Nat} (ha : a < 256) (hb : b < 256) (hc : c < 256) :
    mulNat (mulNat a b) c = mulNat a (mulNat b c) :=
  additive_ext3 (F := fun a b c => mulNat (mulNat a b) c) (G := fun a b c => mulNat a (mulNat b c))
    (fun b c => (additive_mul_left c).comp (additive_mul_left b))
    (fun a c => (additive_mul_left c).comp (additive_mul_right a))
    (fun a b => additive_mul_right (mulNat a b))
    (fun b c => additive_mul_left (mulNat b c))
    (fun a c => (additive_mul_right a).comp (additive_mul_left c))
    (fun a b => (additive_mul_right a).comp (additive_mul_right b))
    basis_assoc a ha b hb c hc

theorem mulNat_one_left {a : Nat} (ha : a < 256) : mulNat 1 a = a :=
  additive_ext_bits 8 (f := mulNat 1) (g := fun x => x) (additive_mul_right 1) (fun _ _ => rfl)
    basis_one_mul a ha

/-! ## 6. The shift-and-add (`xtime`) product of FIPS-197 §4.2.1 and the constant-time kernels -/

/-- `xtime a = x · a mod 0x11B` for `a < 256`: shift left, XOR `0x11B` when bit 7 was set
    (the Rust kernels compute the same byte as `(a << 1) ^ (0x1B & 0u8.wrapping_sub(a >> 7))`). -/
def xtime (a : Nat) : Nat := (a <<< 1) ^^^ (if a.testBit 7 then poly else 0)

/-- `xtimeN i a = x^i · a mod 0x11B`. -/
def xtimeN : Nat → Nat → Nat
  | 0, a => a
  | i + 1, a => xtime (xtimeN i a)

/-- Shift-and-add product: `⊕_{i<8, bit i of b set} x^i · a`, the 8 masked steps
    `r ^= a_i & mask(b, i)`, `a_{i+1} = xtime a_i` of the constant-time kernels. -/
def mulXt (a b : Nat) : Nat :=
  xorSum (fun i => if b.testBit i then xtimeN i a else 0) 8

theorem xtime_xor (a b : Nat) : xtime (a ^^^ b) = xtime a ^^^ xtime b := by
  unfold xtime
  rw [Nat.shiftLeft_xor_distrib, Nat.testBit_xor, ite_xor_ite, xor_xor_xor_comm]

theorem xtimeN_xor : ∀ (i a b : Nat), xtimeN i (a ^^^ b) = xtimeN i a ^^^ xtimeN i b
  | 0, _, _ => rfl
  | i + 1, a, b => by simp only [xtimeN]; rw [xtimeN_xor i, xtime_xor]

theorem mulXt_xor_left (a a' b : Nat) : mulXt (a ^^^ a') b = mulXt a b ^^^ mulXt a' b := by
  unfold mulXt
  rw [← xorSum_xor]
  apply xorSum_congr; intro k _
  rw [xtimeN_xor, ite_of_xor]

theorem mulXt_xor_right (a b b' : Nat) : mulXt a (b ^^^ b') = mulXt a b ^^^ mulXt a b' := by
  unfold mulXt
  rw [← xorSum_xor]
  apply xorSum_congr; intro k _
  rw [Nat.testBit_xor, ite_xor_ite]

theorem basis_xt : ∀ i, i < 8 → ∀ j, j < 8 → mulXt (2 ^ i) (2 ^ j) = mulNat (2 ^ i) (2 ^ j) := by
  decide +kernel

/-- The shift-and-add (`xtime`) product equals the carry-less product reduced mod `0x11B`. -/
theorem mulXt_eq_mulNat {a b : Nat} (ha : a < 256) (hb : b < 256) : mulXt a b = mulNat a b :=
  additive_ext2 (F := mulXt) (G := mulNat)
    (fun b a a' => mulXt_xor_left a a' b) (fun a b b' => mulXt_xor_right a b b')
    additive_mul_left additive_mul_right basis_xt a ha b hb

end GF2p8

/-! ## 7. The field `GF(2^8)` -/

/-- Elements of `GF(2^8)`: bytes, bit `i` = coefficient of `x^i` (FIPS-197 encoding). -/
abbrev GF256 := Fin 256

namespace GF256

open GF2p8

/-- Field addition: XOR. -/
def add (a b : GF256) : GF256 := ⟨a.val ^^^ b.val, Nat.xor_lt_two_pow (n := 8) a.isLt b.isLt⟩

/-- Negation is the identity (characteristic 2). -/
def neg (a : GF256) : GF256 := a

/-- Field multiplication: carry-less product reduced modulo `0x11B`. -/
def mul (a b : GF256) : GF256 := ⟨mulNat a.val b.val, mulNat_lt a.isLt b.isLt⟩

instance : CommRing GF256 where
  zero := ⟨0, by decide⟩
  one := ⟨1, by decide⟩
  add := GF256.add
  neg := GF256.neg
  mul := GF256.mul
  add_assoc := fun a b c => Fin.ext (Nat.xor_assoc a.val b.val c.val)
  add_comm := fun a b => Fin.ext (Nat.xor_comm a.val b.val)
  zero_add := fun a => Fin.ext (Nat.zero_xor a.val)
  add_neg := fun a => Fin.ext (Nat.xor_self a.val)
  mul_assoc := fun a b c => Fin.ext (mulNat_assoc a.isLt b.isLt c.isLt)
  mul_comm := fun a b => Fin.ext (mulNat_comm a.isLt b.isLt)
  one_mul := fun a => Fin.ext (mulNat_one_left a.isLt)
  left_distrib := fun a b c => Fin.ext (mulNat_xor_right a.val b.val c.val)

theorem zero_def : (CommRing.zero : GF256) = ⟨0, by decide⟩ := rfl
theorem one_def : (CommRing.one : GF256) = ⟨1, by decide⟩ := rfl
theorem add_def (a b : GF256) : CommRing.add a b = GF256.add a b := rfl
theorem mul_def (a b : GF256) : CommRing.mul a b = GF256.mul a b := rfl

/-! ### Characteristic 2 -/

/-- `a + a = 0`. -/
theorem add_self (a : GF256) : CommRing.add a a = CommRing.zero := Fin.ext (Nat.xor_self a.val)

/-- `-a = a`. -/
theorem neg_eq (a : GF256) : CommRing.neg a = a := rfl

/-- `a - b = a + b`. -/
theorem sub_eq_add (a b : GF256) : CommRing.sub a b = CommRing.add a b := rfl

/-- The Frobenius map is additive: `(a + b)^2 = a^2 + b^2`. -/
theorem sq_add (a b : GF256) :
    CommRing.mul (CommRing.add a b) (CommRing.add a b) =
      CommRing.add (CommRing.mul a a) (CommRing.mul b b) := by
  rw [CommRing.left_distrib, CommRing.right_distrib, CommRing.right_distrib,
    CommRing.mul_comm b a]
  -- (aa + ab) + (ab + bb) = aa + bb
  rw [CommRing.add_assoc, ← CommRing.add_assoc (CommRing.mul a b) (CommRing.mul a b),
    add_self, CommRing.zero_add]

/-! ### FIPS-197 §4.2 test vectors -/

theorem fips197_mul_57_83 : GF256.mul ⟨0x57, by decide⟩ ⟨0x83, by decide⟩ = ⟨0xc1, by decide⟩ := by
  decide +kernel

theorem fips197_mul_57_13 : GF256.mul ⟨0x57, by decide⟩ ⟨0x13, by decide⟩ = ⟨0xfe, by decide⟩ := by
  decide +kernel

/-! ## 8. Inversion `a^254` (constant-time addition chain) -/

/-- `a^254` by the addition chain `1 → 2 → 3 → 6 → 12 → 15 → 30 → 60 → 120 → 240 → 252 → 254`
    (7 squarings, 4 multiplications, no data-dependent branch). `inv 0 = 0`. -/
def inv (a : GF256) : GF256 :=
  let a2 := mul a a
  let a3 := mul a2 a
  let a6 := mul a3 a3
  let a12 := mul a6 a6
  let a15 := mul a12 a3
  let a30 := mul a15 a15
  let a60 := mul a30 a30
  let a120 := mul a60 a60
  let a240 := mul a120 a120
  let a252 := mul a240 a12
  mul a252 a2

private theorem inv_check : ∀ a : GF256, a.val ≠ 0 → (mul a (inv a)).val = 1 := by
  decide +kernel

/--
**Theorem (`gf256_inv_correct`):** for every nonzero `a : GF256`, `a * inv a = 1`, and
`inv 0 = 0`. Together with `instance : CommRing GF256` this makes `GF256` a field.
-/
theorem inv_correct :
    (∀ a : GF256, a ≠ CommRing.zero → CommRing.mul a (inv a) = CommRing.one) ∧
    inv CommRing.zero = CommRing.zero := by
  constructor
  · intro a ha
    apply Fin.ext
    exact inv_check a (fun h => ha (Fin.ext h))
  · decide +kernel

theorem inv_mul_cancel (a : GF256) (ha : a ≠ CommRing.zero) :
    CommRing.mul (inv a) a = CommRing.one := by
  rw [CommRing.mul_comm]; exact inv_correct.1 a ha

/-- No zero divisors: `a * b = 0 → a = 0 ∨ b = 0`. -/
theorem mul_eq_zero {a b : GF256} (h : CommRing.mul a b = CommRing.zero) :
    a = CommRing.zero ∨ b = CommRing.zero := by
  by_cases ha : a = CommRing.zero
  · exact Or.inl ha
  · right
    calc b = CommRing.mul (CommRing.mul (inv a) a) b := by
            rw [inv_mul_cancel a ha, CommRing.one_mul]
      _ = CommRing.mul (inv a) (CommRing.mul a b) := CommRing.mul_assoc _ _ _
      _ = CommRing.zero := by rw [h, CommRing.mul_zero]

theorem zero_ne_one : (CommRing.zero : GF256) ≠ CommRing.one := by decide

end GF256

/-! ## 9. Headline statements -/

open GF2p8 in
/--
**Theorem (`gf256_ring_laws`):** `GF(2^8)` multiplication (carry-less product reduced mod
`0x11B`) is associative, commutative, distributes over XOR and has unit `1`. Associativity is
reduced to 512 basis triples and commutativity to 64 basis pairs by additivity
(`additive_ext2`, `additive_ext3`); distributivity is structural.
-/
theorem gf256_ring_laws (a b c : GF256) :
    CommRing.mul (CommRing.mul a b) c = CommRing.mul a (CommRing.mul b c) ∧
    CommRing.mul a b = CommRing.mul b a ∧
    CommRing.mul a (CommRing.add b c) = CommRing.add (CommRing.mul a b) (CommRing.mul a c) ∧
    CommRing.mul CommRing.one a = a :=
  ⟨CommRing.mul_assoc a b c, CommRing.mul_comm a b, CommRing.left_distrib a b c,
   CommRing.one_mul a⟩

/--
**Theorem (`gf256_inv_chain_correct`):** the `GF(2^8)` analog of `f251_inv_chain_correct`: the
11-multiplication chain `a^254` (`GF256.inv`) inverts every nonzero byte, and `inv 0 = 0`.
-/
theorem gf256_inv_chain_correct :
    (∀ a : GF256, a ≠ CommRing.zero → CommRing.mul a (GF256.inv a) = CommRing.one) ∧
    GF256.inv CommRing.zero = CommRing.zero :=
  GF256.inv_correct

open GF2p8 in
/--
**Theorem (`gf256_xtime_mul_exact`):** the shift-and-add product of FIPS-197 §4.2.1 (the
8 masked steps with `xtime` of the constant-time kernels) equals the carry-less product
reduced mod `0x11B` on all bytes, and the FIPS-197 vectors hold:
`{57}·{83} = {c1}`, `{57}·{13} = {fe}`.
-/
theorem gf256_xtime_mul_exact :
    (∀ a b : Nat, a < 256 → b < 256 → mulXt a b = reduce (clmul a b)) ∧
    mulNat 0x57 0x83 = 0xc1 ∧ mulNat 0x57 0x13 = 0xfe :=
  ⟨fun _ _ ha hb => mulXt_eq_mulNat ha hb, by decide +kernel, by decide +kernel⟩

/-- **Theorem (`gf256_frobenius_additive`):** `(a + b)^2 = a^2 + b^2` in `GF(2^8)`. -/
theorem gf256_frobenius_additive (a b : GF256) :
    CommRing.mul (CommRing.add a b) (CommRing.add a b) =
      CommRing.add (CommRing.mul a a) (CommRing.mul b b) :=
  GF256.sq_add a b

end BiVineProof
