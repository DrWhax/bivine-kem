//! Field-independent byte routines of `bivine-kem` decapsulation (`inlean::lean!`): the
//! 3-share keyed poison, whole-slice constant-time equality and selection, and the 3-share
//! Boolean-masked `SecMux` shared-secret selection. None of them does field arithmetic, so they
//! carried over from the `F_251` version unchanged.
//!
//! Four exported functions (27 verified functions in this crate in total):
//!
//! * [`keyed_poison3_verified`]: `poison_s = diff_s ^ key_s` (`masked.rs`); proved: the shares
//!   XOR to `(d0 ^ d1 ^ d2) ^ (k0 ^ k1 ^ k2)` (`keyedPoison3_exact`).
//! * [`ct_eq_slice_verified`]: `bivine_kem::field::ct_eq_bytes` as a mask; proved: `0xFF` iff
//!   the slices are equal, and the result is a mask (`ctEqSlice_iff`).
//! * [`ct_select_slice_verified`]: `bivine_kem::field::ct_select_32_mask`; proved: mask `0xFF`
//!   gives `a`, mask `0x00` gives `b` (`ctSelectSlice_true`, `ctSelectSlice_false`).
//! * [`ct_decaps_masked3_select_ss_verified`]: the 3-share `SecMux` of the masked decapsulation
//!   (`masked.rs`), a 3-share AND with fresh masks `r01, r02, r12` per byte; proved: output byte
//!   `i = rej ^ ((ok ^ rej) & m)` on the recombined shares (`ctDecapsMasked3SelectSs_exact`).

#![allow(clippy::too_many_arguments)]

inlean::lean!(r#"
private def ctIsZeroMaskLocal (x : UInt8) : UInt8 :=
  if x == 0 then 255 else 0

private theorem u8_zero_bit (k : Nat) (hk : k < 8) : (0 : UInt8).toBitVec[k] = false := by
  revert k; decide

private theorem u8_ff_bit (k : Nat) (hk : k < 8) : (255 : UInt8).toBitVec[k] = true := by
  revert k; decide

private theorem u8_or_eq_zero (x y : UInt8) : (x ||| y) = 0 ↔ x = 0 ∧ y = 0 := by
  constructor
  · intro hxy
    constructor
    · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
      have h := congrArg (fun z : UInt8 => z.toBitVec[k]) hxy
      simp only [UInt8.toBitVec_or, BitVec.getElem_or] at h
      rw [u8_zero_bit k hk] at h ⊢
      revert h; cases x.toBitVec[k] <;> cases y.toBitVec[k] <;> decide
    · apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
      have h := congrArg (fun z : UInt8 => z.toBitVec[k]) hxy
      simp only [UInt8.toBitVec_or, BitVec.getElem_or] at h
      rw [u8_zero_bit k hk] at h ⊢
      revert h; cases x.toBitVec[k] <;> cases y.toBitVec[k] <;> decide
  · rintro ⟨rfl, rfl⟩; decide

private theorem u8_xor_eq_zero (x y : UInt8) : (x ^^^ y) = 0 ↔ x = y := by
  constructor
  · intro hxy
    apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
    have h := congrArg (fun z : UInt8 => z.toBitVec[k]) hxy
    simp only [UInt8.toBitVec_xor, BitVec.getElem_xor] at h
    rw [u8_zero_bit k hk] at h
    revert h; cases x.toBitVec[k] <;> cases y.toBitVec[k] <;> decide
  · rintro rfl
    apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
    simp only [UInt8.toBitVec_xor, BitVec.getElem_xor]
    rw [u8_zero_bit k hk]; cases x.toBitVec[k] <;> rfl

-- ============================================================================
-- 1. 3-Share Keyed Poison (`masked.rs`)
-- ============================================================================
/-- Exact 3-share keyed poison matching `bivine_kem::masked` (`poison_s = diff_s ^ key_s`). -/
@[export keyed_poison3_verified]
def keyedPoison3 (d0 d1 d2 k0 k1 k2 : UInt64) : UInt64 × UInt64 × UInt64 :=
  (d0 ^^^ k0, d1 ^^^ k1, d2 ^^^ k2)

theorem keyedPoison3_exact (d0 d1 d2 k0 k1 k2 : UInt64) :
    let p := keyedPoison3 d0 d1 d2 k0 k1 k2
    (p.1 ^^^ p.2.1 ^^^ p.2.2) = ((d0 ^^^ d1 ^^^ d2) ^^^ (k0 ^^^ k1 ^^^ k2)) := by
  unfold keyedPoison3; dsimp only
  apply UInt64.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro i hi
  simp only [UInt64.toBitVec_xor, BitVec.getElem_xor]
  cases d0.toBitVec[i] <;> cases d1.toBitVec[i] <;> cases d2.toBitVec[i] <;>
    cases k0.toBitVec[i] <;> cases k1.toBitVec[i] <;> cases k2.toBitVec[i] <;> rfl

-- ============================================================================
-- ============================================================================
-- 2. Whole-Slice Constant-Time Equality (`bivine_kem::field::ct_eq_bytes`)
-- ============================================================================
private def ctEqAux (a b : Array UInt8) (i n : Nat) (diff : UInt8) : UInt8 :=
  if _ : i < n then
    ctEqAux a b (i + 1) n (diff ||| ((a.getD i 0) ^^^ (b.getD i 0)))
  else
    diff
termination_by n - i

/-- Whole-slice constant-time equality returning `0xFF` iff `a == b`, else `0x00`. -/
@[export ct_eq_slice_verified]
def ctEqSlice (a b : Array UInt8) : UInt8 :=
  if a.size == b.size then
    ctIsZeroMaskLocal (ctEqAux a b 0 a.size 0)
  else
    0

private theorem ctEqAux_zero_iff (a b : Array UInt8) (i n : Nat) (diff : UInt8) :
    ctEqAux a b i n diff = 0 ↔
    diff = 0 ∧ ∀ j, i ≤ j → j < n → a.getD j 0 = b.getD j 0 := by
  unfold ctEqAux
  split
  · rename_i h
    rw [ctEqAux_zero_iff a b (i + 1) n, u8_or_eq_zero, u8_xor_eq_zero]
    constructor
    · rintro ⟨⟨hd, hi⟩, hrest⟩
      refine ⟨hd, fun j hj1 hj2 => ?_⟩
      by_cases heq : j = i
      · subst heq; exact hi
      · exact hrest j (by omega) hj2
    · rintro ⟨hd, hall⟩
      exact ⟨⟨hd, hall i (Nat.le_refl _) h⟩, fun j hj1 hj2 => hall j (by omega) hj2⟩
  · rename_i h
    constructor
    · intro hd; exact ⟨hd, fun j hj1 hj2 => by omega⟩
    · rintro ⟨hd, _⟩; exact hd
termination_by n - i

theorem ctEqSlice_iff (a b : Array UInt8) :
    (ctEqSlice a b = 255 ↔ a = b) ∧ (ctEqSlice a b = 0 ∨ ctEqSlice a b = 255) := by
  unfold ctEqSlice ctIsZeroMaskLocal
  by_cases hsz : a.size = b.size
  · have hbeq : (a.size == b.size) = true := beq_iff_eq.mpr hsz
    rw [hbeq]
    by_cases hd : ctEqAux a b 0 a.size 0 = 0
    · have hdb : (ctEqAux a b 0 a.size 0 == 0) = true := beq_iff_eq.mpr hd
      rw [ite_eq_left rfl, hdb, ite_eq_left rfl]
      refine ⟨⟨fun _ => ?_, fun _ => rfl⟩, Or.inr rfl⟩
      have hall := ((ctEqAux_zero_iff a b 0 a.size 0).mp hd).2
      apply Array.ext
      · exact hsz
      · intro i hi1 hi2
        have hg := hall i (Nat.zero_le _) hi1
        simp only [Array.getD, hi1, hi2, ↓reduceDIte] at hg
        exact hg
    · have hdb : (ctEqAux a b 0 a.size 0 == 0) = false := beq_false_of_ne hd
      rw [ite_eq_left rfl, hdb, ite_eq_right (fun h => absurd h (by decide))]
      refine ⟨⟨fun h => absurd h (by decide), fun heq => ?_⟩, Or.inl rfl⟩
      subst heq
      have hz : ctEqAux a a 0 a.size 0 = 0 :=
        (ctEqAux_zero_iff a a 0 a.size 0).mpr ⟨rfl, fun _ _ _ => rfl⟩
      exact absurd hz hd
  · have hbeq : (a.size == b.size) = false := beq_false_of_ne hsz
    rw [hbeq, ite_eq_right (fun h => absurd h (by decide))]
    exact ⟨⟨fun h => absurd h (by decide), fun heq => absurd (congrArg Array.size heq) hsz⟩, Or.inl rfl⟩

-- ============================================================================
-- 3. Whole-Slice Constant-Time Selection (`ct_select_32_mask`)
-- ============================================================================
private def ctSelectAux (a b : Array UInt8) (mask : UInt8) (i n : Nat) (out : Array UInt8) : Array UInt8 :=
  if _ : i < n then
    let byte := ((a.getD i 0) &&& mask) ||| ((b.getD i 0) &&& (~~~mask))
    ctSelectAux a b mask (i + 1) n (out.push byte)
  else
    out
termination_by n - i

/-- Whole-slice constant-time bytewise selection (`mask = 0xFF => a`, `mask = 0x00 => b`). -/
@[export ct_select_slice_verified]
def ctSelectSlice (a b : Array UInt8) (mask : UInt8) : Array UInt8 :=
  let n := min a.size b.size
  ctSelectAux a b mask 0 n #[]

private theorem ctSelectAux_size (a b : Array UInt8) (mask : UInt8) (i n : Nat) (out : Array UInt8) :
    (ctSelectAux a b mask i n out).size = out.size + (n - i) := by
  unfold ctSelectAux
  split
  · rename_i h
    rw [ctSelectAux_size a b mask (i + 1) n, Array.size_push]
    omega
  · rename_i h; omega
termination_by n - i

private theorem ctSelectAux_get (a b : Array UInt8) (mask : UInt8) (i n : Nat) (out : Array UInt8)
    (j : Nat) (hj : j < out.size + (n - i)) :
    (ctSelectAux a b mask i n out)[j]'(by rw [ctSelectAux_size]; exact hj) =
      if h0 : j < out.size then out[j]
      else ((a.getD (i + (j - out.size)) 0) &&& mask) |||
           ((b.getD (i + (j - out.size)) 0) &&& (~~~mask)) := by
  unfold ctSelectAux
  split
  · rename_i h
    have ih := ctSelectAux_get a b mask (i + 1) n
      (out.push (((a.getD i 0) &&& mask) ||| ((b.getD i 0) &&& (~~~mask)))) j
      (by rw [Array.size_push]; omega)
    rw [ih]
    by_cases hlt : j < out.size
    · have hlt2 : j < (out.push (((a.getD i 0) &&& mask) ||| ((b.getD i 0) &&& (~~~mask)))).size := by
        rw [Array.size_push]; omega
      simp only [hlt, hlt2, ↓reduceDIte, Array.getElem_push_lt hlt]
    · by_cases heq : j = out.size
      · subst heq
        have hlt2 : out.size < (out.push (((a.getD i 0) &&& mask) ||| ((b.getD i 0) &&& (~~~mask)))).size := by
          rw [Array.size_push]; omega
        simp only [Nat.lt_irrefl, hlt2, ↓reduceDIte, Array.getElem_push_eq, Nat.sub_self, Nat.add_zero]
      · have hgt : ¬ (j < out.size + 1) := by omega
        simp only [hlt, ↓reduceDIte, Array.size_push]
        rw [dite_eq_right (fun h => absurd h hgt)]
        have hidx : i + 1 + (j - (out.size + 1)) = i + (j - out.size) := by omega
        rw [hidx]
  · rename_i h
    have hlt : j < out.size := by omega
    rw [dite_eq_left hlt]
termination_by n - i

theorem ctSelectSlice_true (a b : Array UInt8) (hsz : a.size = b.size) :
    ctSelectSlice a b 255 = a := by
  unfold ctSelectSlice
  have hmin : min a.size b.size = a.size := by omega
  rw [hmin]
  apply Array.ext
  · rw [ctSelectAux_size]; simp
  · intro i hi1 hi2
    rw [ctSelectAux_get a b 255 0 a.size #[] i (by simp; omega)]
    have hbi : i < b.size := by omega
    simp only [Array.size_empty, Nat.not_lt_zero, ↓reduceDIte, Nat.sub_zero, Nat.zero_add,
      Array.getD, hi2, hbi]
    have hbyte : ∀ x y : UInt8, (x &&& 255) ||| (y &&& ~~~(255 : UInt8)) = x := by
      intro x y; apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
      simp only [UInt8.toBitVec_or, UInt8.toBitVec_and, UInt8.toBitVec_not,
        BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_not]
      rw [u8_ff_bit k hk]; cases x.toBitVec[k] <;> cases y.toBitVec[k] <;> rfl
    exact hbyte _ _

theorem ctSelectSlice_false (a b : Array UInt8) (hsz : a.size = b.size) :
    ctSelectSlice a b 0 = b := by
  unfold ctSelectSlice
  have hmin : min a.size b.size = b.size := by omega
  rw [hmin]
  apply Array.ext
  · rw [ctSelectAux_size]; simp
  · intro i hi1 hi2
    rw [ctSelectAux_get a b 0 0 b.size #[] i (by simp; omega)]
    have hai : i < a.size := by omega
    simp only [Array.size_empty, Nat.not_lt_zero, ↓reduceDIte, Nat.sub_zero, Nat.zero_add,
      Array.getD, hi2, hai]
    have hbyte : ∀ x y : UInt8, (x &&& 0) ||| (y &&& ~~~(0 : UInt8)) = y := by
      intro x y; apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
      simp only [UInt8.toBitVec_or, UInt8.toBitVec_and, UInt8.toBitVec_not,
        BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_not]
      rw [u8_zero_bit k hk]; cases x.toBitVec[k] <;> cases y.toBitVec[k] <;> rfl
    exact hbyte _ _

-- ============================================================================

-- ============================================================================
-- 4. Whole-Slice 3-Share Boolean-Masked `SecMux` Shared-Secret Recombination
-- ============================================================================
private def secAnd3U8 (a0 a1 a2 b0 b1 b2 r01 r02 r12 : UInt8) : UInt8 × UInt8 × UInt8 :=
  let z01 := (r01 ^^^ (a0 &&& b1)) ^^^ (a1 &&& b0)
  let z02 := (r02 ^^^ (a0 &&& b2)) ^^^ (a2 &&& b0)
  let z12 := (r12 ^^^ (a1 &&& b2)) ^^^ (a2 &&& b1)
  let c0  := ((a0 &&& b0) ^^^ r01) ^^^ r02
  let c1  := ((a1 &&& b1) ^^^ z01) ^^^ r12
  let c2  := ((a2 &&& b2) ^^^ z02) ^^^ z12
  (c0, c1, c2)

private theorem secAnd3U8_exact (a0 a1 a2 b0 b1 b2 r01 r02 r12 : UInt8) :
    let out := secAnd3U8 a0 a1 a2 b0 b1 b2 r01 r02 r12
    (out.1 ^^^ out.2.1 ^^^ out.2.2) = ((a0 ^^^ a1 ^^^ a2) &&& (b0 ^^^ b1 ^^^ b2)) := by
  unfold secAnd3U8; dsimp only
  apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
  simp only [UInt8.toBitVec_xor, UInt8.toBitVec_and, BitVec.getElem_xor, BitVec.getElem_and]
  have hbool : ∀ x0 x1 x2 y0 y1 y2 u01 u02 u12 : Bool,
      xor (xor (xor (xor (x0 && y0) u01) u02)
               (xor (xor (x1 && y1) (xor (xor u01 (x0 && y1)) (x1 && y0))) u12))
          (xor (xor (x2 && y2) (xor (xor u02 (x0 && y2)) (x2 && y0)))
               (xor (xor u12 (x1 && y2)) (x2 && y1))) =
      ((xor (xor x0 x1) x2) && (xor (xor y0 y1) y2)) := by
    intro x0 x1 x2 y0 y1 y2 u01 u02 u12
    have h1 : ∀ p q r : Bool, xor (xor p q) r = xor p (xor q r) := Bool.xor_assoc
    have h2 : ∀ p q r s : Bool, xor (xor p q) (xor r s) = xor (xor p r) (xor q s) := by
      intro p q r s; cases p <;> cases q <;> cases r <;> cases s <;> rfl
    have h3 : ∀ p q r s : Bool, xor (xor p s) (xor q (xor s r)) = xor (xor p q) r := by
      intro p q r s; cases p <;> cases q <;> cases r <;> cases s <;> rfl
    have h4 : ∀ p q r : Bool, xor (xor p r) (xor r q) = xor p q := by
      intro p q r; cases p <;> cases q <;> cases r <;> rfl
    have h5 : ∀ a b c d e f : Bool,
        xor (xor (xor a b) (xor c (xor f d))) (xor f e) = xor (xor a c) (xor (xor b d) e) := by
      intro a b c d e f; cases a <;> cases b <;> cases c <;> cases d <;> cases e <;> cases f <;> rfl
    rw [h1 u01 (x0 && y1) (x1 && y0), h1 u02 (x0 && y2) (x2 && y0), h1 u12 (x1 && y2) (x2 && y1)]
    rw [h2 (xor (x0 && y0) u01) u02 (xor (x1 && y1) (xor u01 (xor (x0 && y1) (x1 && y0)))) u12]
    rw [h3 (x0 && y0) (x1 && y1) (xor (x0 && y1) (x1 && y0)) u01]
    rw [h2 (xor (xor (x0 && y0) (x1 && y1)) (xor (x0 && y1) (x1 && y0))) (xor u02 u12)
           (xor (x2 && y2) (xor u02 (xor (x0 && y2) (x2 && y0))))
           (xor u12 (xor (x1 && y2) (x2 && y1)))]
    rw [h4 u02 (xor (x1 && y2) (x2 && y1)) u12]
    rw [h5 (xor (x0 && y0) (x1 && y1)) (xor (x0 && y1) (x1 && y0)) (x2 && y2)
           (xor (x0 && y2) (x2 && y0)) (xor (x1 && y2) (x2 && y1)) u02]
    cases x0 <;> cases x1 <;> cases x2 <;> cases y0 <;> cases y1 <;> cases y2 <;> rfl
  exact hbool _ _ _ _ _ _ _ _ _

private def masked3MuxByte
    (ok0 ok1 ok2 rej0 rej1 rej2 : Array UInt8)
    (m0 m1 m2 : UInt8) (r01 r02 r12 : Array UInt8) (i : Nat) : UInt8 :=
  let d0 := (ok0.getD i 0) ^^^ (rej0.getD i 0)
  let d1 := (ok1.getD i 0) ^^^ (rej1.getD i 0)
  let d2 := (ok2.getD i 0) ^^^ (rej2.getD i 0)
  let p := secAnd3U8 d0 d1 d2 m0 m1 m2 (r01.getD i 0) (r02.getD i 0) (r12.getD i 0)
  ((rej0.getD i 0) ^^^ p.1) ^^^ ((rej1.getD i 0) ^^^ p.2.1) ^^^ ((rej2.getD i 0) ^^^ p.2.2)

private theorem masked3MuxByte_exact
    (ok0 ok1 ok2 rej0 rej1 rej2 : Array UInt8)
    (m0 m1 m2 : UInt8) (r01 r02 r12 : Array UInt8) (i : Nat) :
    masked3MuxByte ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12 i =
      let okV  := (ok0.getD i 0) ^^^ (ok1.getD i 0) ^^^ (ok2.getD i 0)
      let rejV := (rej0.getD i 0) ^^^ (rej1.getD i 0) ^^^ (rej2.getD i 0)
      let mV   := m0 ^^^ m1 ^^^ m2
      rejV ^^^ ((okV ^^^ rejV) &&& mV) := by
  unfold masked3MuxByte
  dsimp only
  have hrearr : ∀ a0 a1 a2 b0 b1 b2 : UInt8,
      ((a0 ^^^ b0) ^^^ (a1 ^^^ b1) ^^^ (a2 ^^^ b2)) = ((a0 ^^^ a1 ^^^ a2) ^^^ (b0 ^^^ b1 ^^^ b2)) := by
    intro a0 a1 a2 b0 b1 b2
    apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
    simp only [UInt8.toBitVec_xor, BitVec.getElem_xor]
    cases a0.toBitVec[k] <;> cases a1.toBitVec[k] <;> cases a2.toBitVec[k] <;>
      cases b0.toBitVec[k] <;> cases b1.toBitVec[k] <;> cases b2.toBitVec[k] <;> rfl
  rw [hrearr]
  rw [secAnd3U8_exact]
  rw [hrearr]

private def masked3MuxAux
    (ok0 ok1 ok2 rej0 rej1 rej2 : Array UInt8)
    (m0 m1 m2 : UInt8)
    (r01 r02 r12 : Array UInt8)
    (i n : Nat) (out : Array UInt8) : Array UInt8 :=
  if _ : i < n then
    let b := masked3MuxByte ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12 i
    masked3MuxAux ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12 (i + 1) n (out.push b)
  else
    out
termination_by n - i

/-- Whole-slice 3-share Boolean-masked `SecMux` (`ss_out = rej ^ (m & (ok ^ rej))`)
    matching the final shared-secret selection of `bivine_kem::masked::decaps_masked_dfa`. -/
@[export ct_decaps_masked3_select_ss_verified]
def ctDecapsMasked3SelectSs
    (ok0 ok1 ok2 rej0 rej1 rej2 : Array UInt8)
    (m0 m1 m2 : UInt8)
    (r01 r02 r12 : Array UInt8) : Array UInt8 :=
  let n := ok0.size
  masked3MuxAux ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12 0 n #[]

private theorem masked3MuxAux_size
    (ok0 ok1 ok2 rej0 rej1 rej2 : Array UInt8) (m0 m1 m2 : UInt8)
    (r01 r02 r12 : Array UInt8) (i n : Nat) (out : Array UInt8) :
    (masked3MuxAux ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12 i n out).size =
      out.size + (n - i) := by
  unfold masked3MuxAux
  split
  · rw [masked3MuxAux_size, Array.size_push]; omega
  · omega
termination_by n - i

private theorem masked3MuxAux_get
    (ok0 ok1 ok2 rej0 rej1 rej2 : Array UInt8) (m0 m1 m2 : UInt8)
    (r01 r02 r12 : Array UInt8) (i n : Nat) (out : Array UInt8)
    (j : Nat) (hj : j < out.size + (n - i)) :
    (masked3MuxAux ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12 i n out)[j]'(by rw [masked3MuxAux_size]; exact hj) =
      if h0 : j < out.size then out[j]
      else
        let idx := i + (j - out.size)
        let okV  := (ok0.getD idx 0) ^^^ (ok1.getD idx 0) ^^^ (ok2.getD idx 0)
        let rejV := (rej0.getD idx 0) ^^^ (rej1.getD idx 0) ^^^ (rej2.getD idx 0)
        let mV   := m0 ^^^ m1 ^^^ m2
        rejV ^^^ ((okV ^^^ rejV) &&& mV) := by
  unfold masked3MuxAux
  split
  · rename_i h
    let b := masked3MuxByte ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12 i
    have ih := masked3MuxAux_get ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12 (i + 1) n (out.push b) j
      (by rw [Array.size_push]; omega)
    rw [ih]
    by_cases hlt : j < out.size
    · have hlt2 : j < (out.push b).size := by rw [Array.size_push]; omega
      simp only [hlt, hlt2, ↓reduceDIte, Array.getElem_push_lt hlt]
    · by_cases heq : j = out.size
      · subst heq
        have hlt2 : out.size < (out.push b).size := by rw [Array.size_push]; omega
        simp only [Nat.lt_irrefl, hlt2, ↓reduceDIte, Array.getElem_push_eq, Nat.sub_self, Nat.add_zero]
        exact masked3MuxByte_exact ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12 i
      · have hgt : ¬ (j < out.size + 1) := by omega
        simp only [hlt, ↓reduceDIte, Array.size_push]
        rw [dite_eq_right (fun h => absurd h hgt)]
        have hidx : i + 1 + (j - (out.size + 1)) = i + (j - out.size) := by omega
        rw [hidx]
  · rename_i h
    have hlt : j < out.size := by omega
    rw [dite_eq_left hlt]
termination_by n - i

theorem ctDecapsMasked3SelectSs_exact
    (ok0 ok1 ok2 rej0 rej1 rej2 : Array UInt8)
    (m0 m1 m2 : UInt8) (r01 r02 r12 : Array UInt8) :
    (ctDecapsMasked3SelectSs ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12).size = ok0.size ∧
    ∀ i, (hi : i < ok0.size) →
      (ctDecapsMasked3SelectSs ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12)[i]'(by
          unfold ctDecapsMasked3SelectSs; rw [masked3MuxAux_size]; simp; exact hi) =
        let okV  := (ok0.getD i 0) ^^^ (ok1.getD i 0) ^^^ (ok2.getD i 0)
        let rejV := (rej0.getD i 0) ^^^ (rej1.getD i 0) ^^^ (rej2.getD i 0)
        let mV   := m0 ^^^ m1 ^^^ m2
        rejV ^^^ ((okV ^^^ rejV) &&& mV) := by
  unfold ctDecapsMasked3SelectSs
  refine ⟨by rw [masked3MuxAux_size]; simp, ?_⟩
  intro i hi
  rw [masked3MuxAux_get ok0 ok1 ok2 rej0 rej1 rej2 m0 m1 m2 r01 r02 r12 0 ok0.size
    #[] i (by simp; exact hi)]
  simp only [Array.size_empty, Nat.not_lt_zero, ↓reduceDIte, Nat.sub_zero, Nat.zero_add]
"#);
