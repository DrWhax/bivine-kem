//! Whole-function Rust <-> Lean 4.36.0 refinement module for `bivine-kem` (`inlean::lean!`).
//!
//! Extends the 21 scalar primitives in `lib.rs` with 10 compile-time verified functions
//! (31 total; `gauss_jordan_refinement` adds 4, `gf256` 8 and `gf256_gauss_jordan` 2, for 45)
//! covering:
//!   - Cortex-M3 32-bit-only `fold16` modular reductions (`mod 251` and `mod 250`);
//!   - Independent accept/reject fault-checked FO selectors & 3-share keyed poison;
//!   - Whole-buffer `Array UInt8` (`&[u8]` / `Vec<u8>`) F_251 dot product, constant-time
//!     equality, and constant-time selection;
//!   - Whole-function Step 2 of `KEM.Decaps`: secret-subspace projection `Y = O_L^T C O_R`;
//!   - Whole-function dual-branch FO re-encryption finalization with redundant fault detection;
//!   - Whole-function 3-share Boolean-masked `SecMux` shared-secret selection & recombination.

#![allow(clippy::too_many_arguments)]

inlean::lean!(r#"
private def fpAddLocal (a b : UInt8) : UInt8 :=
  let s : UInt16 := a.toUInt16 + b.toUInt16
  (if s >= 251 then s - 251 else s).toUInt8

private def fpMulLocal (a b : UInt8) : UInt8 :=
  let x : UInt32 := a.toUInt32 * b.toUInt32
  let q : UInt32 := (x * 261) >>> 16
  let r : UInt32 := x - q * 251
  (if r >= 251 then r - 251 else r).toUInt8

private def ctIsZeroMaskLocal (x : UInt8) : UInt8 :=
  if x == 0 then 255 else 0

private def csub32 (a b : UInt32) : UInt32 :=
  if a >= b then a - b else a

private theorem u32_shr16 (u : UInt32) : (u >>> (16 : UInt32)).toNat = u.toNat / 65536 := by
  rw [UInt32.toNat_shiftRight]
  have h16 : (16 : UInt32).toNat % 32 = 16 := by decide
  rw [h16, Nat.shiftRight_eq_div_pow]

private theorem u8_zero_bit (k : Nat) (hk : k < 8) : (0 : UInt8).toBitVec[k] = false := by
  revert k; decide

private theorem u8_ff_bit (k : Nat) (hk : k < 8) : (255 : UInt8).toBitVec[k] = true := by
  revert k; decide

private theorem u32_and_ffff (u : UInt32) : (u &&& (65535 : UInt32)).toNat = u.toNat % 65536 := by
  have : (u &&& (65535 : UInt32)).toNat = u.toNat &&& 65535 := by simp [UInt32.toNat_and]
  rw [this]
  have hmask : (65535 : Nat) = 2 ^ 16 - 1 := rfl
  rw [hmask, Nat.and_two_pow_sub_one_eq_mod]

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

private theorem fpAddLocal_lt (a b : UInt8) (ha : a.toNat < 251) (hb : b.toNat < 251) :
    (fpAddLocal a b).toNat < 251 := by
  unfold fpAddLocal
  dsimp only
  have hs : (a.toUInt16 + b.toUInt16).toNat = a.toNat + b.toNat := by
    rw [UInt16.toNat_add, UInt8.toNat_toUInt16, UInt8.toNat_toUInt16]
    exact Nat.mod_eq_of_lt (by omega)
  split
  · rename_i hge
    have hge_n : 251 ≤ a.toNat + b.toNat := by
      have := UInt16.le_iff_toNat_le.mp hge
      rw [hs] at this; exact this
    have hsub : ((a.toUInt16 + b.toUInt16) - (251 : UInt16)).toNat = a.toNat + b.toNat - 251 := by
      rw [UInt16.toNat_sub_of_le _ _ hge, hs]; rfl
    rw [UInt16.toNat_toUInt8, hsub]; omega
  · rename_i hlt
    have hlt_n : a.toNat + b.toNat < 251 := by
      have hnot : ¬ ((251 : UInt16) ≤ a.toUInt16 + b.toUInt16) := hlt
      rw [UInt16.le_iff_toNat_le, hs] at hnot
      change ¬ (251 ≤ a.toNat + b.toNat) at hnot; omega
    rw [UInt16.toNat_toUInt8, hs]; omega

private theorem fpAddLocal_exact (a b : UInt8) (ha : a.toNat < 251) (hb : b.toNat < 251) :
    (fpAddLocal a b).toNat = (a.toNat + b.toNat) % 251 := by
  unfold fpAddLocal
  dsimp only
  have hs : (a.toUInt16 + b.toUInt16).toNat = a.toNat + b.toNat := by
    rw [UInt16.toNat_add, UInt8.toNat_toUInt16, UInt8.toNat_toUInt16]
    exact Nat.mod_eq_of_lt (by omega)
  split
  · rename_i hge
    have hge_n : 251 ≤ a.toNat + b.toNat := by
      have := UInt16.le_iff_toNat_le.mp hge
      rw [hs] at this; exact this
    have hsub : ((a.toUInt16 + b.toUInt16) - (251 : UInt16)).toNat = a.toNat + b.toNat - 251 := by
      rw [UInt16.toNat_sub_of_le _ _ hge, hs]; rfl
    rw [UInt16.toNat_toUInt8, hsub]; omega
  · rename_i hlt
    have hlt_n : a.toNat + b.toNat < 251 := by
      have hnot : ¬ ((251 : UInt16) ≤ a.toUInt16 + b.toUInt16) := hlt
      rw [UInt16.le_iff_toNat_le, hs] at hnot
      change ¬ (251 ≤ a.toNat + b.toNat) at hnot; omega
    rw [UInt16.toNat_toUInt8, hs]; omega

private theorem fpMulLocal_exact (a b : UInt8) :
    (fpMulLocal a b).toNat = (a.toNat * b.toNat) % 251 := by
  unfold fpMulLocal
  dsimp only
  have ha : a.toNat < 256 := a.toBitVec.isLt
  have hb : b.toNat < 256 := b.toBitVec.isLt
  have hxBound : a.toNat * b.toNat ≤ 65025 :=
    Nat.mul_le_mul (Nat.le_of_lt_succ ha) (Nat.le_of_lt_succ hb)
  have hx : (a.toUInt32 * b.toUInt32).toNat = a.toNat * b.toNat := by
    rw [UInt32.toNat_mul, UInt8.toNat_toUInt32, UInt8.toNat_toUInt32]
    exact Nat.mod_eq_of_lt (by omega)
  have hprod : ((a.toUInt32 * b.toUInt32) * (261 : UInt32)).toNat = (a.toNat * b.toNat) * 261 := by
    rw [UInt32.toNat_mul, hx]; change ((a.toNat * b.toNat) * 261) % 4294967296 = _
    exact Nat.mod_eq_of_lt (by omega)
  have hq : (((a.toUInt32 * b.toUInt32) * (261 : UInt32)) >>> (16 : UInt32)).toNat =
      ((a.toNat * b.toNat) * 261) / 65536 := by
    rw [u32_shr16, hprod]
  let xNat := a.toNat * b.toNat
  let qNat := (xNat * 261) / 65536
  have hqBound : qNat * 251 ≤ xNat := by omega
  have hrBound : xNat - qNat * 251 < 502 := by omega
  have hq251 : ((((a.toUInt32 * b.toUInt32) * 261) >>> 16) * (251 : UInt32)).toNat = qNat * 251 := by
    rw [UInt32.toNat_mul, hq]; change (qNat * 251) % 4294967296 = qNat * 251
    exact Nat.mod_eq_of_lt (by omega)
  have hle : (((a.toUInt32 * b.toUInt32) * 261) >>> 16) * (251 : UInt32) ≤ a.toUInt32 * b.toUInt32 := by
    rw [UInt32.le_iff_toNat_le, hq251, hx]; exact hqBound
  have hr : ((a.toUInt32 * b.toUInt32) - (((a.toUInt32 * b.toUInt32) * 261) >>> 16) * 251).toNat =
      xNat - qNat * 251 := by
    rw [UInt32.toNat_sub_of_le _ _ hle, hx, hq251]
  split
  · rename_i hge
    have hge_n : 251 ≤ xNat - qNat * 251 := by
      have := UInt32.le_iff_toNat_le.mp hge; rw [hr] at this; exact this
    have hsub : (((a.toUInt32 * b.toUInt32) - (((a.toUInt32 * b.toUInt32) * 261) >>> 16) * 251) - 251).toNat =
        xNat - qNat * 251 - 251 := by
      rw [UInt32.toNat_sub_of_le _ _ hge, hr]; rfl
    rw [UInt32.toNat_toUInt8, hsub, Nat.mod_eq_of_lt (by omega)]; omega
  · rename_i hlt
    have hlt_n : xNat - qNat * 251 < 251 := by
      have hnot : ¬ ((251 : UInt32) ≤ (a.toUInt32 * b.toUInt32) - (((a.toUInt32 * b.toUInt32) * 261) >>> 16) * 251) := hlt
      rw [UInt32.le_iff_toNat_le, hr] at hnot; change ¬ (251 ≤ xNat - qNat * 251) at hnot; omega
    rw [UInt32.toNat_toUInt8, hr, Nat.mod_eq_of_lt (by omega)]; omega

private theorem fpMulLocal_lt (a b : UInt8) : (fpMulLocal a b).toNat < 251 := by
  rw [fpMulLocal_exact]; exact Nat.mod_lt _ (by omega)

-- ============================================================================
-- 22. Cortex-M3 32-bit-only `fold16_mod251` (`bivine_kem::field::Fp::from_u32_fold16`)
-- ============================================================================
private def fold16Step251 (u : UInt32) : UInt32 :=
  (u >>> 16) * 25 + (u &&& 65535)

private theorem fold16Step251_toNat (u : UInt32) :
    (fold16Step251 u).toNat = (u.toNat / 65536) * 25 + u.toNat % 65536 := by
  unfold fold16Step251
  have hu : u.toNat < 4294967296 := u.toBitVec.isLt
  have hhi := u32_shr16 u
  have hlo := u32_and_ffff u
  have hmul : ((u >>> (16 : UInt32)) * (25 : UInt32)).toNat = (u.toNat / 65536) * 25 := by
    rw [UInt32.toNat_mul, hhi]; change ((u.toNat / 65536) * 25) % 4294967296 = _
    exact Nat.mod_eq_of_lt (by omega)
  rw [UInt32.toNat_add, hmul, hlo]
  exact Nat.mod_eq_of_lt (by omega)

/-- Exact 32-bit-only constant-time reduction mod 251 (`2^16 ≡ 25 mod 251`). -/
@[export fold16_mod251_verified]
def fold16Mod251 (x : UInt32) : UInt8 :=
  let y1 := fold16Step251 x
  let y2 := fold16Step251 y1
  let y3 := fold16Step251 y2
  let q  : UInt32 := (y3 * 261) >>> 16
  let r  : UInt32 := y3 - q * 251
  let r1 : UInt32 := csub32 r 251
  (csub32 r1 251).toUInt8

theorem fold16Mod251_exact (x : UInt32) :
    (fold16Mod251 x).toNat = x.toNat % 251 := by
  unfold fold16Mod251 csub32
  dsimp only
  have hx : x.toNat < 4294967296 := x.toBitVec.isLt
  let y1 := fold16Step251 x
  let y2 := fold16Step251 y1
  let y3 := fold16Step251 y2
  have hy1 : y1.toNat = (x.toNat / 65536) * 25 + x.toNat % 65536 := fold16Step251_toNat x
  have hy2 : y2.toNat = (y1.toNat / 65536) * 25 + y1.toNat % 65536 := fold16Step251_toNat y1
  have hy3 : y3.toNat = (y2.toNat / 65536) * 25 + y2.toNat % 65536 := fold16Step251_toNat y2
  have hy3_lt : y3.toNat < 65600 := by omega
  let q : UInt32 := (y3 * 261) >>> 16
  have hq : q.toNat = (y3.toNat * 261) / 65536 := by
    show ((y3 * (261 : UInt32)) >>> (16 : UInt32)).toNat = _
    rw [u32_shr16, UInt32.toNat_mul]
    change ((y3.toNat * 261) % 4294967296) / 65536 = _
    rw [Nat.mod_eq_of_lt (by omega)]
  have hq251 : (q * (251 : UInt32)).toNat = q.toNat * 251 := by
    rw [UInt32.toNat_mul]; change (q.toNat * 251) % 4294967296 = _; exact Nat.mod_eq_of_lt (by omega)
  have hle : q * 251 ≤ y3 := by rw [UInt32.le_iff_toNat_le, hq251]; omega
  let r : UInt32 := y3 - q * 251
  have hr : r.toNat = y3.toNat - q.toNat * 251 := by
    show (y3 - q * 251).toNat = _; rw [UInt32.toNat_sub_of_le _ _ hle, hq251]
  change (if (if r ≥ 251 then r - 251 else r) ≥ 251
          then (if r ≥ 251 then r - 251 else r) - 251
          else (if r ≥ 251 then r - 251 else r)).toUInt8.toNat = x.toNat % 251
  by_cases h1 : (251 : UInt32) ≤ r
  · have h1g : r ≥ 251 := h1
    simp only [h1g, ↓reduceIte]
    have h1_n : 251 ≤ r.toNat := UInt32.le_iff_toNat_le.mp h1
    have hr1 : (r - 251).toNat = r.toNat - 251 := by rw [UInt32.toNat_sub_of_le _ _ h1]; rfl
    have hnot2 : ¬ (r - 251 ≥ 251) := by
      intro h2
      have h2_n : 251 ≤ (r - 251).toNat := UInt32.le_iff_toNat_le.mp h2
      omega
    simp only [hnot2, ↓reduceIte, UInt32.toNat_toUInt8, hr1]
    rw [Nat.mod_eq_of_lt (by omega)]; omega
  · have h1g : ¬ (r ≥ 251) := h1
    simp only [h1g, ↓reduceIte, UInt32.toNat_toUInt8]
    have h1_n : r.toNat < 251 := by
      rw [UInt32.le_iff_toNat_le] at h1; change ¬ (251 ≤ r.toNat) at h1; omega
    rw [Nat.mod_eq_of_lt (by omega)]; omega

-- ============================================================================
-- 23. Cortex-M3 32-bit-only `fold16_mod250` (`bivine_kem::field::ct_mod250_u32_fold16`)
-- ============================================================================
private def fold16Step250 (u : UInt32) : UInt32 :=
  (u >>> 16) * 36 + (u &&& 65535)

private theorem fold16Step250_toNat (u : UInt32) :
    (fold16Step250 u).toNat = (u.toNat / 65536) * 36 + u.toNat % 65536 := by
  unfold fold16Step250
  have hu : u.toNat < 4294967296 := u.toBitVec.isLt
  have hhi := u32_shr16 u
  have hlo := u32_and_ffff u
  have hmul : ((u >>> (16 : UInt32)) * (36 : UInt32)).toNat = (u.toNat / 65536) * 36 := by
    rw [UInt32.toNat_mul, hhi]; change ((u.toNat / 65536) * 36) % 4294967296 = _
    exact Nat.mod_eq_of_lt (by omega)
  rw [UInt32.toNat_add, hmul, hlo]
  exact Nat.mod_eq_of_lt (by omega)

/-- Exact 32-bit-only constant-time reduction mod 250 (`2^16 ≡ 36 mod 250`). -/
@[export fold16_mod250_verified]
def fold16Mod250 (x : UInt32) : UInt32 :=
  let y1 := fold16Step250 x
  let y2 := fold16Step250 y1
  let y3 := fold16Step250 y2
  let q  : UInt32 := (y3 * 262) >>> 16
  let r  : UInt32 := y3 - q * 250
  let r1 : UInt32 := csub32 r 250
  csub32 r1 250

theorem fold16Mod250_exact (x : UInt32) :
    (fold16Mod250 x).toNat = x.toNat % 250 := by
  unfold fold16Mod250 csub32
  dsimp only
  have hx : x.toNat < 4294967296 := x.toBitVec.isLt
  let y1 := fold16Step250 x
  let y2 := fold16Step250 y1
  let y3 := fold16Step250 y2
  have hy1 : y1.toNat = (x.toNat / 65536) * 36 + x.toNat % 65536 := fold16Step250_toNat x
  have hy2 : y2.toNat = (y1.toNat / 65536) * 36 + y1.toNat % 65536 := fold16Step250_toNat y1
  have hy3 : y3.toNat = (y2.toNat / 65536) * 36 + y2.toNat % 65536 := fold16Step250_toNat y2
  have hy3_lt : y3.toNat < 65600 := by omega
  let q : UInt32 := (y3 * 262) >>> 16
  have hq : q.toNat = (y3.toNat * 262) / 65536 := by
    show ((y3 * (262 : UInt32)) >>> (16 : UInt32)).toNat = _
    rw [u32_shr16, UInt32.toNat_mul]
    change ((y3.toNat * 262) % 4294967296) / 65536 = _
    rw [Nat.mod_eq_of_lt (by omega)]
  have hq250 : (q * (250 : UInt32)).toNat = q.toNat * 250 := by
    rw [UInt32.toNat_mul]; change (q.toNat * 250) % 4294967296 = _; exact Nat.mod_eq_of_lt (by omega)
  have hle : q * 250 ≤ y3 := by rw [UInt32.le_iff_toNat_le, hq250]; omega
  let r : UInt32 := y3 - q * 250
  have hr : r.toNat = y3.toNat - q.toNat * 250 := by
    show (y3 - q * 250).toNat = _; rw [UInt32.toNat_sub_of_le _ _ hle, hq250]
  change (if (if r ≥ 250 then r - 250 else r) ≥ 250
          then (if r ≥ 250 then r - 250 else r) - 250
          else (if r ≥ 250 then r - 250 else r)).toNat = x.toNat % 250
  by_cases h1 : (250 : UInt32) ≤ r
  · have h1g : r ≥ 250 := h1
    simp only [h1g, ↓reduceIte]
    have h1_n : 250 ≤ r.toNat := UInt32.le_iff_toNat_le.mp h1
    have hr1 : (r - 250).toNat = r.toNat - 250 := by rw [UInt32.toNat_sub_of_le _ _ h1]; rfl
    have hnot2 : ¬ (r - 250 ≥ 250) := by
      intro h2
      have h2_n : 250 ≤ (r - 250).toNat := UInt32.le_iff_toNat_le.mp h2
      omega
    simp only [hnot2, ↓reduceIte, hr1]; omega
  · have h1g : ¬ (r ≥ 250) := h1
    simp only [h1g, ↓reduceIte]
    have h1_n : r.toNat < 250 := by
      rw [UInt32.le_iff_toNat_le] at h1; change ¬ (250 ≤ r.toNat) at h1; omega
    omega

-- ============================================================================
-- 24. Independent Accept/Reject Selectors + Fault Mask (`baremetal.rs` / `masked.rs`)
-- ============================================================================
/-- Independent accept selector (`any_ok`), independent reject selector (`nany`, NOT `~any_ok`),
    and fault syndrome mask (`0x00` iff consistent, `0xFF` iff any duplicated check disagrees). -/
@[export independent_selector_fault_check_verified]
def independentSelectorFaultCheck
    (pre1a pre1b pre2a pre2b fo1a fo1b fo2a fo2b : UInt8) : UInt8 × UInt8 × UInt8 :=
  let anyOk := (pre1a &&& fo1a) ||| (pre2a &&& fo2a)
  let nany  := (~~~(pre1b &&& fo1b)) &&& (~~~(pre2b &&& fo2b))
  let dupDiff := (fo1a ^^^ fo1b) ||| (fo2a ^^^ fo2b) ||| (pre1a ^^^ pre1b) ||| (pre2a ^^^ pre2b)
  let fault := (~~~(anyOk ^^^ nany)) ||| dupDiff
  let faultMask := ~~~(ctIsZeroMaskLocal fault)
  (anyOk, nany, faultMask)

theorem independentSelectorFaultCheck_consistent
    (p1 p2 f1 f2 : UInt8)
    (hp1 : p1 = 0 ∨ p1 = 255) (hp2 : p2 = 0 ∨ p2 = 255)
    (hf1 : f1 = 0 ∨ f1 = 255) (hf2 : f2 = 0 ∨ f2 = 255) :
    let res := independentSelectorFaultCheck p1 p1 p2 p2 f1 f1 f2 f2
    res.2.2 = 0 ∧ res.1 = ((p1 &&& f1) ||| (p2 &&& f2)) ∧ res.2.1 = ~~~res.1 := by
  rcases hp1 with rfl | rfl <;> rcases hp2 with rfl | rfl <;>
    rcases hf1 with rfl | rfl <;> rcases hf2 with rfl | rfl <;> decide

theorem independentSelectorFaultCheck_detects_mismatch
    (pre1a pre1b pre2a pre2b fo1a fo1b fo2a fo2b : UInt8)
    (hdiff : pre1a ≠ pre1b ∨ pre2a ≠ pre2b ∨ fo1a ≠ fo1b ∨ fo2a ≠ fo2b) :
    (independentSelectorFaultCheck pre1a pre1b pre2a pre2b fo1a fo1b fo2a fo2b).2.2 = 255 := by
  unfold independentSelectorFaultCheck ctIsZeroMaskLocal
  dsimp only
  have hnz : (~~~(((pre1a &&& fo1a) ||| (pre2a &&& fo2a)) ^^^
      (~~~(pre1b &&& fo1b) &&& ~~~(pre2b &&& fo2b))) |||
      (((fo1a ^^^ fo1b) ||| (fo2a ^^^ fo2b)) ||| (pre1a ^^^ pre1b) ||| (pre2a ^^^ pre2b))) ≠ 0 := by
    intro hz
    have h1 := ((u8_or_eq_zero _ _).mp hz).2
    have h2 := (u8_or_eq_zero _ _).mp h1
    have h3 := (u8_or_eq_zero _ _).mp h2.1
    have h4 := (u8_or_eq_zero _ _).mp h3.1
    rcases hdiff with h | h | h | h
    · exact h ((u8_xor_eq_zero _ _).mp h3.2)
    · exact h ((u8_xor_eq_zero _ _).mp h2.2)
    · exact h ((u8_xor_eq_zero _ _).mp h4.1)
    · exact h ((u8_xor_eq_zero _ _).mp h4.2)
  have hbeq : ((~~~(((pre1a &&& fo1a) ||| (pre2a &&& fo2a)) ^^^
      (~~~(pre1b &&& fo1b) &&& ~~~(pre2b &&& fo2b))) |||
      (((fo1a ^^^ fo1b) ||| (fo2a ^^^ fo2b)) ||| (pre1a ^^^ pre1b) ||| (pre2a ^^^ pre2b))) == 0) = false :=
    beq_false_of_ne hnz
  rw [hbeq]; decide

-- ============================================================================
-- 25. 3-Share Keyed Poison (`masked.rs`)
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
-- 26. Whole-Slice F_251 Dot Product (`bivine_kem::simd::dot_fp`)
-- ============================================================================
private def ctDotAux (a b : Array UInt8) (i n : Nat) (acc : UInt8) : UInt8 :=
  if _ : i < n then
    let av := a.getD i 0
    let bv := b.getD i 0
    ctDotAux a b (i + 1) n (fpAddLocal acc (fpMulLocal av bv))
  else
    acc
termination_by n - i

/-- Whole-slice F_251 inner product over `&[u8]` / `Vec<u8>` matching `bivine_kem::simd::dot_fp`. -/
@[export ct_dot_slice_verified]
def ctDotSlice (a b : Array UInt8) : UInt8 :=
  let n := min a.size b.size
  ctDotAux a b 0 n 0

private def specDotAux (a b : Array UInt8) (i n : Nat) (acc : Nat) : Nat :=
  if _ : i < n then
    specDotAux a b (i + 1) n ((acc + (a.getD i 0).toNat * (b.getD i 0).toNat) % 251)
  else
    acc % 251
termination_by n - i

private theorem ctDotAux_exact (a b : Array UInt8) (i n : Nat) (acc : UInt8) (hacc : acc.toNat < 251) :
    (ctDotAux a b i n acc).toNat = specDotAux a b i n acc.toNat ∧
    (ctDotAux a b i n acc).toNat < 251 := by
  unfold ctDotAux specDotAux
  split
  · rename_i h
    have hm := fpMulLocal_exact (a.getD i 0) (b.getD i 0)
    have hmlt := fpMulLocal_lt (a.getD i 0) (b.getD i 0)
    have ha := fpAddLocal_exact acc (fpMulLocal (a.getD i 0) (b.getD i 0)) hacc hmlt
    have halt := fpAddLocal_lt acc (fpMulLocal (a.getD i 0) (b.getD i 0)) hacc hmlt
    have ih := ctDotAux_exact a b (i + 1) n (fpAddLocal acc (fpMulLocal (a.getD i 0) (b.getD i 0))) halt
    have hmod : (acc.toNat + (a.getD i 0).toNat * (b.getD i 0).toNat % 251) % 251 =
        (acc.toNat + (a.getD i 0).toNat * (b.getD i 0).toNat) % 251 := by
      simp only [Nat.add_mod, Nat.mod_mod]
    rw [ha, hm, hmod] at ih
    exact ih
  · exact ⟨(Nat.mod_eq_of_lt hacc).symm, hacc⟩
termination_by n - i

theorem ctDotSlice_exact (a b : Array UInt8) :
    (ctDotSlice a b).toNat = specDotAux a b 0 (min a.size b.size) 0 ∧
    (ctDotSlice a b).toNat < 251 :=
  ctDotAux_exact a b 0 (min a.size b.size) 0 (by decide)

-- ============================================================================
-- 27. Whole-Slice Constant-Time Equality (`bivine_kem::field::ct_eq_bytes`)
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
-- 28. Whole-Slice Constant-Time Selection (`ct_select_32_mask`)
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
-- 29. Whole-Function Step 2 of `KEM.Decaps`: Secret Projection `Y = O_L^T C O_R`
-- ============================================================================
private def projRowColSum (s_l_t c_mat : Array UInt8) (i j v n p : Nat) (acc : UInt8) : UInt8 :=
  if _ : p < v then
    let term := fpMulLocal (s_l_t.getD (i * v + p) 0) (c_mat.getD (p * n + j) 0)
    projRowColSum s_l_t c_mat i j v n (p + 1) (fpAddLocal acc term)
  else
    acc
termination_by v - p

private def projTmpBuild (s_l_t c_mat : Array UInt8) (o v n idx : Nat) (out : Array UInt8) : Array UInt8 :=
  if _ : idx < o * n then
    let i := idx / n
    let j := idx % n
    let base := fpMulLocal (c_mat.getD ((v + i) * n + j) 0) 1
    let val := projRowColSum s_l_t c_mat i j v n 0 base
    projTmpBuild s_l_t c_mat o v n (idx + 1) (out.push val)
  else
    out
termination_by o * n - idx

private def projYEntrySum (tmp s_r : Array UInt8) (i col o v n j : Nat) (acc : UInt8) : UInt8 :=
  if _ : j < v then
    let term := fpMulLocal (tmp.getD (i * n + j) 0) (s_r.getD (j * o + col) 0)
    projYEntrySum tmp s_r i col o v n (j + 1) (fpAddLocal acc term)
  else
    acc
termination_by v - j

private theorem projYEntrySum_lt (tmp s_r : Array UInt8) (i col o v n j : Nat)
    (acc : UInt8) (hacc : acc.toNat < 251) :
    (projYEntrySum tmp s_r i col o v n j acc).toNat < 251 := by
  unfold projYEntrySum
  split
  · exact projYEntrySum_lt tmp s_r i col o v n (j + 1) _ (fpAddLocal_lt _ _ hacc (fpMulLocal_lt _ _))
  · exact hacc
termination_by v - j

private def projYBuild (tmp s_r : Array UInt8) (o v n idx : Nat) (out : Array UInt8) : Array UInt8 :=
  if _ : idx < o * o then
    let i := idx / o
    let col := idx % o
    let base := fpMulLocal (tmp.getD (i * n + v + col) 0) 1
    let val := projYEntrySum tmp s_r i col o v n 0 base
    projYBuild tmp s_r o v n (idx + 1) (out.push val)
  else
    out
termination_by o * o - idx

private theorem projYBuild_size_and_lt (tmp s_r : Array UInt8) (o v n idx : Nat) (out : Array UInt8)
    (hout : ∀ k, (hk : k < out.size) → out[k].toNat < 251) :
    (projYBuild tmp s_r o v n idx out).size = out.size + (o * o - idx) ∧
    ∀ k, (hk : k < (projYBuild tmp s_r o v n idx out).size) →
      (projYBuild tmp s_r o v n idx out)[k].toNat < 251 := by
  unfold projYBuild
  split
  · rename_i h
    let val := projYEntrySum tmp s_r (idx / o) (idx % o) o v n 0
        (fpMulLocal (tmp.getD ((idx / o) * n + v + idx % o) 0) 1)
    have hval : val.toNat < 251 := projYEntrySum_lt _ _ _ _ _ _ _ _ _ (fpMulLocal_lt _ _)
    have hout' : ∀ k, (hk : k < (out.push val).size) → (out.push val)[k].toNat < 251 := by
      intro k hk
      rw [Array.size_push] at hk
      by_cases hlt : k < out.size
      · rw [Array.getElem_push_lt hlt]; exact hout k hlt
      · have heq : k = out.size := by omega
        subst heq; rw [Array.getElem_push_eq]; exact hval
    have ih := projYBuild_size_and_lt tmp s_r o v n (idx + 1) (out.push val) hout'
    refine ⟨?_, ih.2⟩
    rw [ih.1, Array.size_push]; omega
  · rename_i h
    refine ⟨by omega, hout⟩
termination_by o * o - idx

/-- Whole-function Step 2 of `KEM.Decaps`: computes `Y = (S_L^T C_top + C_bot) * [S_R; I_o]`
    over `F_251`, returning the flat `o x o` canonical byte matrix. -/
@[export ct_project_y_verified]
def ctProjectY (s_l_t c_mat s_r : Array UInt8) (o v : UInt64) : Array UInt8 :=
  let oN := o.toNat
  let vN := v.toNat
  let nN := vN + oN
  let tmp := projTmpBuild s_l_t c_mat oN vN nN 0 #[]
  projYBuild tmp s_r oN vN nN 0 #[]

theorem ctProjectY_size_and_canonical (s_l_t c_mat s_r : Array UInt8) (o v : UInt64) :
    (ctProjectY s_l_t c_mat s_r o v).size = o.toNat * o.toNat ∧
    ∀ k, (hk : k < (ctProjectY s_l_t c_mat s_r o v).size) →
      (ctProjectY s_l_t c_mat s_r o v)[k].toNat < 251 := by
  unfold ctProjectY
  dsimp only
  have h := projYBuild_size_and_lt
    (projTmpBuild s_l_t c_mat o.toNat v.toNat (v.toNat + o.toNat) 0 #[])
    s_r o.toNat v.toNat (v.toNat + o.toNat) 0 #[]
    (fun k hk => by simp at hk)
  refine ⟨?_, h.2⟩
  rw [h.1]; simp

-- ============================================================================
-- 30. Whole-Function Dual-Branch FO Finalization + Redundant Fault Decision
-- ============================================================================
/-- Whole-function FO re-encryption check + dual-branch independent selector + fault detection +
    implicit rejection on full ciphertext arrays and 32-byte shared secrets.
    Returns `(fault_mask, ss_out)` where `fault_mask = 0xFF` iff a fault was detected
    (in which case `ss_out` is forced to `ss_rej`, NEVER releasing `ss_ok`). -/
@[export ct_decaps_fo_finalize_verified]
def ctDecapsFoFinalize
    (e_hat1 e_prime1 e_hat2 e_prime2 ss_ok ss_rej : Array UInt8)
    (pre1a pre1b pre2a pre2b : UInt8) : UInt8 × Array UInt8 :=
  let fo1a := ctEqSlice e_hat1 e_prime1
  let fo1b := ctEqSlice e_hat1 e_prime1
  let fo2a := ctEqSlice e_hat2 e_prime2
  let fo2b := ctEqSlice e_hat2 e_prime2
  let sel := independentSelectorFaultCheck pre1a pre1b pre2a pre2b fo1a fo1b fo2a fo2b
  let anyOk := sel.1
  let faultMask := sel.2.2
  let safeMask := anyOk &&& (~~~faultMask)
  (faultMask, ctSelectSlice ss_ok ss_rej safeMask)

theorem ctDecapsFoFinalize_valid
    (e_hat1 e_prime1 e_hat2 e_prime2 ss_ok ss_rej : Array UInt8)
    (p1 p2 : UInt8)
    (hsz : ss_ok.size = ss_rej.size)
    (hp1 : p1 = 0 ∨ p1 = 255) (hp2 : p2 = 0 ∨ p2 = 255)
    (hvalid : (p1 = 255 ∧ e_hat1 = e_prime1) ∨ (p2 = 255 ∧ e_hat2 = e_prime2)) :
    ctDecapsFoFinalize e_hat1 e_prime1 e_hat2 e_prime2 ss_ok ss_rej p1 p1 p2 p2 = (0, ss_ok) := by
  unfold ctDecapsFoFinalize
  dsimp only
  have hf1 := (ctEqSlice_iff e_hat1 e_prime1).2
  have hf2 := (ctEqSlice_iff e_hat2 e_prime2).2
  have hcons := independentSelectorFaultCheck_consistent p1 p2
    (ctEqSlice e_hat1 e_prime1) (ctEqSlice e_hat2 e_prime2) hp1 hp2 hf1 hf2
  rw [hcons.1, hcons.2.1]
  have hany : ((p1 &&& ctEqSlice e_hat1 e_prime1) ||| (p2 &&& ctEqSlice e_hat2 e_prime2)) = 255 := by
    rcases hvalid with ⟨rfl, heq⟩ | ⟨rfl, heq⟩
    · have h1 : ctEqSlice e_hat1 e_prime1 = 255 := (ctEqSlice_iff _ _).1.mpr heq
      rw [h1]; rcases hp2 with rfl | rfl <;> rcases hf2 with h2 | h2 <;> rw [h2] <;> decide
    · have h2 : ctEqSlice e_hat2 e_prime2 = 255 := (ctEqSlice_iff _ _).1.mpr heq
      rw [h2]; rcases hp1 with rfl | rfl <;> rcases hf1 with h1 | h1 <;> rw [h1] <;> decide
  rw [hany]
  have hmask : ((255 : UInt8) &&& ~~~(0 : UInt8)) = 255 := by decide
  rw [hmask, ctSelectSlice_true ss_ok ss_rej hsz]

theorem ctDecapsFoFinalize_reject
    (e_hat1 e_prime1 e_hat2 e_prime2 ss_ok ss_rej : Array UInt8)
    (p1 p2 : UInt8)
    (hsz : ss_ok.size = ss_rej.size)
    (hp1 : p1 = 0 ∨ p1 = 255) (hp2 : p2 = 0 ∨ p2 = 255)
    (hbad1 : p1 = 0 ∨ e_hat1 ≠ e_prime1)
    (hbad2 : p2 = 0 ∨ e_hat2 ≠ e_prime2) :
    ctDecapsFoFinalize e_hat1 e_prime1 e_hat2 e_prime2 ss_ok ss_rej p1 p1 p2 p2 = (0, ss_rej) := by
  unfold ctDecapsFoFinalize
  dsimp only
  have hf1 := (ctEqSlice_iff e_hat1 e_prime1).2
  have hf2 := (ctEqSlice_iff e_hat2 e_prime2).2
  have hcons := independentSelectorFaultCheck_consistent p1 p2
    (ctEqSlice e_hat1 e_prime1) (ctEqSlice e_hat2 e_prime2) hp1 hp2 hf1 hf2
  rw [hcons.1, hcons.2.1]
  have hb1 : (p1 &&& ctEqSlice e_hat1 e_prime1) = 0 := by
    rcases hbad1 with rfl | hne
    · rcases hf1 with h | h <;> rw [h] <;> decide
    · have h0 : ctEqSlice e_hat1 e_prime1 = 0 := by
        rcases hf1 with h | h
        · exact h
        · exact absurd ((ctEqSlice_iff _ _).1.mp h) hne
      rw [h0]; rcases hp1 with rfl | rfl <;> decide
  have hb2 : (p2 &&& ctEqSlice e_hat2 e_prime2) = 0 := by
    rcases hbad2 with rfl | hne
    · rcases hf2 with h | h <;> rw [h] <;> decide
    · have h0 : ctEqSlice e_hat2 e_prime2 = 0 := by
        rcases hf2 with h | h
        · exact h
        · exact absurd ((ctEqSlice_iff _ _).1.mp h) hne
      rw [h0]; rcases hp2 with rfl | rfl <;> decide
  rw [hb1, hb2]
  have hmask : (((0 : UInt8) ||| (0 : UInt8)) &&& ~~~(0 : UInt8)) = 0 := by decide
  rw [hmask, ctSelectSlice_false ss_ok ss_rej hsz]

theorem ctDecapsFoFinalize_fault_never_releases_ok
    (e_hat1 e_prime1 e_hat2 e_prime2 ss_ok ss_rej : Array UInt8)
    (pre1a pre1b pre2a pre2b : UInt8)
    (hsz : ss_ok.size = ss_rej.size)
    (hfault : pre1a ≠ pre1b ∨ pre2a ≠ pre2b) :
    ctDecapsFoFinalize e_hat1 e_prime1 e_hat2 e_prime2 ss_ok ss_rej pre1a pre1b pre2a pre2b =
      (255, ss_rej) := by
  unfold ctDecapsFoFinalize
  dsimp only
  have hfm : (independentSelectorFaultCheck pre1a pre1b pre2a pre2b
      (ctEqSlice e_hat1 e_prime1) (ctEqSlice e_hat1 e_prime1)
      (ctEqSlice e_hat2 e_prime2) (ctEqSlice e_hat2 e_prime2)).2.2 = 255 := by
    apply independentSelectorFaultCheck_detects_mismatch
    rcases hfault with h | h
    · exact Or.inl h
    · exact Or.inr (Or.inl h)
  rw [hfm]
  have hzero : ∀ x : UInt8, (x &&& ~~~(255 : UInt8)) = 0 := by
    intro x; apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro k hk
    simp only [UInt8.toBitVec_and, UInt8.toBitVec_not, BitVec.getElem_and, BitVec.getElem_not]
    have h1 : (255 : UInt8).toBitVec[k] = true := by
      have hk8 : k < 8 := hk; revert k; decide
    have h0 : (0 : UInt8).toBitVec[k] = false := by
      have hk8 : k < 8 := hk; revert k; decide
    rw [h1, h0]; cases x.toBitVec[k] <;> decide
  rw [hzero, ctSelectSlice_false ss_ok ss_rej hsz]

-- ============================================================================
-- 31. Whole-Slice 3-Share Boolean-Masked `SecMux` Shared-Secret Recombination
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
