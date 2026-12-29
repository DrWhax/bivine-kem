//! Compile-time Lean 4 verified Rust primitives via `inlean::lean!` for BiVine-KEM.
//!
//! During `cargo build`, the real Lean 4.36.0 kernel checks every theorem below (rejecting
//! any failing proof, `sorry`, custom axiom, or `native_decide` as a Rust compile error),
//! and translates the `@[export ...]` functions directly into plain safe Rust.
//!
//! Keeping `bivine-inlean` as a companion verification crate preserves 100% zero external
//! dependencies on the core `#![no_std]` `bivine-kem` crate while closing the Rust <-> Lean
//! code-equivalence gap for all F_251 arithmetic, Barrett reductions, Fermat inversion,
//! constant-time selection, ISW 2-share masked multiplication, and parameter validation.
//! `decaps_refinement` and `gauss_jordan_refinement` add whole-function refinements of the
//! decapsulation steps, of the constant-time Gauss–Jordan nullspace / unique-solve kernels and
//! of the fault-checked FO accept/reject decision of `decaps_core`. `gf256` adds constant-time
//! `GF(2^8)` (AES polynomial `0x11B`) addition, multiplication, inversion, row elimination and
//! 2-/3-share ISW multiplication for the binary-field evaluation, and `gf256_gauss_jordan` the
//! constant-time nullspace / unique-solve kernels over `GF(2^8)` with the refinement proofs of
//! `gauss_jordan_refinement` carried over (46 verified functions in total).

#![allow(clippy::too_many_arguments)]

pub mod decaps_refinement;
pub mod gauss_jordan_refinement;
pub mod gf256;
pub mod gf256_gauss_jordan;
pub use decaps_refinement::{
    ct_decaps_fo_finalize_verified, ct_decaps_masked3_select_ss_verified, ct_dot_slice_verified,
    ct_eq_slice_verified, ct_project_y_verified, ct_select_slice_verified, fold16_mod250_verified,
    fold16_mod251_verified, independent_selector_fault_check_verified, keyed_poison3_verified,
};
pub use gauss_jordan_refinement::{
    ct_right_nullspace_fixed_verified, ct_solve_unique_verified, fo_decide_verified, fo_output_verified,
};
pub use gf256::{
    gf_add_verified, gf_dot_slice_verified, gf_inv_verified, gf_isw_mul_verified,
    gf_isw_mul3_verified, gf_isw_refresh_verified, gf_mul_verified, gf_row_elim_verified,
    gf_xtime_verified,
};
pub use gf256_gauss_jordan::{gf_ct_right_nullspace_fixed_verified, gf_ct_solve_unique_verified};

inlean::lean!(r#"
/-- Constant-time canonical F_251 addition matching `bivine_kem::field::Fp::add`. -/
@[export fp_add_verified]
def fpAdd (a b : UInt8) : UInt8 :=
  let s : UInt16 := a.toUInt16 + b.toUInt16
  let r : UInt16 := if s >= 251 then s - 251 else s
  r.toUInt8

/-- Constant-time canonical F_251 subtraction matching `bivine_kem::field::Fp::sub`. -/
@[export fp_sub_verified]
def fpSub (a b : UInt8) : UInt8 :=
  let s : UInt16 := a.toUInt16 + 251 - b.toUInt16
  let r : UInt16 := if s >= 251 then s - 251 else s
  r.toUInt8

/-- Exact ARM64 NEON / x86_64 AVX2 single-subtraction `u16` Barrett reduction mod 251
    matching `crates/bivine-kem/src/simd.rs` (`barrett_u16x8_mod251` / `barrett_u16x16_mod251`). -/
@[export barrett_u16_verified]
def barrettU16 (x : UInt16) : UInt8 :=
  let q : UInt32 := (x.toUInt32 * 261) >>> 16
  let r : UInt32 := x.toUInt32 - q * 251
  let out : UInt32 := if r >= 251 then r - 251 else r
  out.toUInt8

/-- Exact `u32` Barrett reduction mod 251 matching `bivine_kem::field::Fp::from_u32`. -/
@[export barrett_u32_verified]
def barrettU32 (x : UInt32) : UInt8 :=
  let q : UInt64 := (x.toUInt64 * 17111423) >>> 32
  let r : UInt64 := x.toUInt64 - q * 251
  let r1 : UInt64 := if r >= 251 then r - 251 else r
  let r2 : UInt64 := if r1 >= 251 then r1 - 251 else r1
  r2.toUInt8

/-- Constant-time F_251 multiplication via verified `u16` Barrett reduction. -/
@[export fp_mul_verified]
def fpMul (a b : UInt8) : UInt8 :=
  barrettU16 (a.toUInt16 * b.toUInt16)

/-- Exact 12-multiply Fermat inversion addition chain `a^249 mod 251`
    matching `bivine_kem::field::Fp::inv` (`0.inv() == 0`, `a != 0 => a * a.inv() == 1`). -/
@[export fp_inv_verified]
def fpInv (a : UInt8) : UInt8 :=
  let a2   := fpMul a a
  let a3   := fpMul a2 a
  let a6   := fpMul a3 a3
  let a7   := fpMul a6 a
  let a14  := fpMul a7 a7
  let a15  := fpMul a14 a
  let a30  := fpMul a15 a15
  let a31  := fpMul a30 a
  let a62  := fpMul a31 a31
  let a124 := fpMul a62 a62
  let a248 := fpMul a124 a124
  fpMul a248 a

/-- Constant-time branchless byte select matching `bivine_kem::field::Fp::ct_select`. -/
@[export ct_select_verified]
def ctSelect (a b mask : UInt8) : UInt8 :=
  (a &&& mask) ||| (b &&& (~~~mask))

/-- Rivain–Prouff / ISW first-order probing-secure 2-share multiplication over F_251
    matching `crates/bivine-kem/src/masked.rs::isw_mul_ref`. -/
@[export isw_mul_verified]
def iswMul (a0 a1 b0 b1 rho r : UInt8) : UInt8 × UInt8 :=
  let rb0 := fpAdd b0 rho
  let rb1 := fpSub b1 rho
  let c0  := fpAdd (fpAdd (fpMul a0 rb0) r) (fpMul a0 rb1)
  let c1  := fpAdd (fpSub (fpMul a1 rb1) r) (fpMul a1 rb0)
  (c0, c1)

/-- Core parameter-set structural invariant guard matching `bivine_kem::params::Params::validate`. -/
@[export params_validate_verified]
def paramsValidate (o n k r_e : UInt64) : Bool :=
  (o >= 1) && (n > o) && (k >= 1) && (r_e >= 1) && (r_e < o) && (o <= 1024) && (r_e + 3 <= o) && (n - o >= 4) && (k <= n - o) && (n <= 4096) && (k <= 4096)

/-- Exact full-`u64` constant-time fold mod 251 matching `bivine_kem::field::Fp::from_u64`
    (`2^32 mod 251 = 123`). -/
@[export barrett_u64_fold_verified]
def barrettU64Fold (x : UInt64) : UInt8 :=
  let lo : UInt32 := (x &&& 4294967295).toUInt32
  let hi : UInt32 := (x >>> 32).toUInt32
  let loR : UInt32 := (barrettU32 lo).toUInt32
  let hiR : UInt32 := (barrettU32 hi).toUInt32
  barrettU32 (loR + hiR * 123)

/-- Constant-time nonzero mask (`0xFF` iff `x != 0`, `0x00` iff `x == 0`)
    matching `bivine_kem::field::Fp::ct_is_nonzero_mask`. -/
@[export ct_nonzero_mask_verified]
def ctNonzeroMask (x : UInt8) : UInt8 :=
  let v : UInt16 := x.toUInt16
  let isZero : UInt8 := ((v - 1) >>> 8).toUInt8
  ~~~isZero

/-- First-order 1-SNI 2-share additive refresh matching `crates/bivine-kem/src/masked.rs`. -/
@[export isw_refresh_verified]
def iswRefresh (s0 s1 rho : UInt8) : UInt8 × UInt8 :=
  (fpAdd s0 rho, fpSub s1 rho)

/-- First-order 2-share ISW masked Gauss–Jordan row-elimination update `row' = row - factor * piv`
    matching `crates/bivine-kem/src/masked.rs` masked RREF loop. -/
@[export isw_rref_row_update_verified]
def iswRrefRowUpdate (r0 r1 f0 f1 p0 p1 rho r : UInt8) : UInt8 × UInt8 :=
  let prod := iswMul f0 f1 p0 p1 rho r
  (fpSub r0 prod.1, fpSub r1 prod.2)

/-- Dual-complementary constant-time FO byte selection matching DFA Layer 3C/5 in `masked.rs`.
    Returns `(selA, selB)` computed by two independent constant-time bitwise encodings so
    callers verify `selA == selB` for fault-injection detection. -/
@[export fo_ct_select_byte_verified]
def foCtSelectByte (real rej okMask : UInt8) : UInt8 × UInt8 :=
  let selA := (real &&& okMask) ||| (rej &&& (~~~okMask))
  let selB := rej ^^^ ((real ^^^ rej) &&& okMask)
  (selA, selB)

/-- Constant-time row-elimination inner kernel `dst - factor * piv (mod 251)`
    matching `bivine_kem::simd::ct_row_elim`. -/
@[export ct_row_elim_step_verified]
def ctRowElimStep (dst factor piv : UInt8) : UInt8 :=
  fpSub dst (fpMul factor piv)

/-- Branchless one-hot Gauss–Jordan pivot-selection step matching `bivine_kem::linalg::Matrix`.
    Given `found ∈ {0, 255}`, current `piv`, and row candidate `cand`, returns `(newFound, newPiv)`. -/
@[export onehot_pivot_update_verified]
def onehotPivotUpdate (found piv cand : UInt8) : UInt8 × UInt8 :=
  let isNz := ctNonzeroMask cand
  let take := (~~~found) &&& isNz
  (found ||| take, ctSelect cand piv take)

/-- Step-6B dummy-blended 2-share projection `has_ker * ap + (1 - has_ker) * d`
    matching `crates/bivine-kem/src/masked.rs` & `Lean Theorem 72`. -/
@[export isw_dummy_blend_verified]
def iswDummyBlend (hk0 hk1 ap0 ap1 d m : UInt8) : UInt8 × UInt8 :=
  let nhk0 := fpSub 1 hk0
  let nhk1 := fpSub 0 hk1
  let s0 := fpAdd (fpAdd (fpAdd (fpMul hk0 ap0) m) (fpMul hk0 ap1)) (fpMul nhk0 d)
  let s1 := fpAdd (fpAdd (fpSub (fpMul hk1 ap1) m) (fpMul hk1 ap0)) (fpMul nhk1 d)
  (s0, s1)

/-- EAL5/6 Barthe-et-al. 2nd-order (3-share, 2-SNI) additive refresh over F_251
    matching `crates/bivine-kem/src/masked.rs::isw_refresh3_fp`. -/
@[export isw_refresh3_verified]
def iswRefresh3 (a0 a1 a2 r01 r02 r12 : UInt8) : UInt8 × UInt8 × UInt8 :=
  let y0 := fpAdd (fpAdd a0 r01) r02
  let y1 := fpSub (fpAdd a1 r12) r01
  let y2 := fpSub (fpSub a2 r02) r12
  (y0, y1, y2)

/-- EAL5/6 2nd-order (3-share, 2-SNI) ISW multiplication over F_251
    matching `crates/bivine-kem/src/masked.rs::isw_mul3_ref`. -/
@[export isw_mul3_verified]
def iswMul3 (a0 a1 a2 b0 b1 b2 r01 r02 r12 : UInt8) : UInt8 × UInt8 × UInt8 :=
  let z01 := fpAdd (fpAdd r01 (fpMul a0 b1)) (fpMul a1 b0)
  let z02 := fpAdd (fpAdd r02 (fpMul a0 b2)) (fpMul a2 b0)
  let z12 := fpAdd (fpAdd r12 (fpMul a1 b2)) (fpMul a2 b1)
  let c0 := fpSub (fpSub (fpMul a0 b0) r01) r02
  let c1 := fpSub (fpAdd (fpMul a1 b1) z01) r12
  let c2 := fpAdd (fpAdd (fpMul a2 b2) z02) z12
  (c0, c1, c2)

/-- EAL5/6 2nd-order (3-share, 2-SNI) ISW Boolean AND on `UInt64`
    matching `crates/bivine-kem/src/masked.rs::sec_and3_u64` & `Lean Theorem 76`. -/
@[export sec_and3_u64_verified]
def secAnd3U64 (a0 a1 a2 b0 b1 b2 r01 r02 r12 : UInt64) : UInt64 × UInt64 × UInt64 :=
  let z01 := (r01 ^^^ (a0 &&& b1)) ^^^ (a1 &&& b0)
  let z02 := (r02 ^^^ (a0 &&& b2)) ^^^ (a2 &&& b0)
  let z12 := (r12 ^^^ (a1 &&& b2)) ^^^ (a2 &&& b1)
  let c0 := ((a0 &&& b0) ^^^ r01) ^^^ r02
  let c1 := ((a1 &&& b1) ^^^ z01) ^^^ r12
  let c2 := ((a2 &&& b2) ^^^ z02) ^^^ z12
  (c0, c1, c2)

/-- EAL5/6 2-step branchless `+5` MUX mod-251 3-share A2B arithmetic step
    matching `crates/bivine-kem/src/masked.rs::a2b_fp251_x64_planes3` & `Lean Theorem 78`. -/
@[export a2b_3share_add5_verified]
def a2b3ShareAdd5 (a0 a1 a2 : UInt8) : UInt8 :=
  let step (s : UInt16) : UInt16 := if s + 5 >= 256 then (s + 5) &&& 255 else s
  let y01 := step (a0.toUInt16 + a1.toUInt16)
  (step (y01 + a2.toUInt16)).toUInt8

-- ============================================================================
-- Machine-Checked Compile-Time Proofs (Checked by Lean 4.36.0 Kernel!)
-- ============================================================================

theorem fpAdd_exact (a b : UInt8) (ha : a.toNat < 251) (hb : b.toNat < 251) :
    (fpAdd a b).toNat = (a.toNat + b.toNat) % 251 := by
  grind [fpAdd]

theorem fpSub_exact (a b : UInt8) (ha : a.toNat < 251) (hb : b.toNat < 251) :
    (fpSub a b).toNat = (a.toNat + 251 - b.toNat) % 251 := by
  grind [fpSub]

theorem barrettU16_exact (x : UInt16) :
    (barrettU16 x).toNat = x.toNat % 251 := by
  have hx : x.toNat < 65536 := x.toBitVec.isLt
  have hq : ((x.toUInt32 * 261) >>> 16).toNat = (x.toNat * 261) / 65536 := by
    have hmul : (x.toUInt32 * 261).toNat = x.toNat * 261 := by
      simp [UInt32.toNat_mul, UInt16.toNat_toUInt32]; omega
    simp [UInt32.toNat_shiftRight, hmul, Nat.shiftRight_eq_div_pow]
  have hq251 : ((x.toUInt32 * 261) >>> 16 * 251).toNat = ((x.toNat * 261) / 65536) * 251 := by
    simp [UInt32.toNat_mul, hq]; omega
  have hle : ((x.toNat * 261) / 65536) * 251 ≤ x.toNat := by omega
  have hr : (x.toUInt32 - ((x.toUInt32 * 261) >>> 16) * 251).toNat =
      x.toNat - ((x.toNat * 261) / 65536) * 251 := by
    rw [UInt32.toNat_sub_of_le]
    · simp [UInt16.toNat_toUInt32, hq251]
    · simp [UInt32.le_iff_toNat_le, UInt16.toNat_toUInt32, hq251, hle]
  have hr_lt : x.toNat - ((x.toNat * 261) / 65536) * 251 < 502 := by omega
  unfold barrettU16
  dsimp only
  let r := x.toUInt32 - ((x.toUInt32 * 261) >>> 16) * 251
  change (if r >= 251 then r - 251 else r).toUInt8.toNat = x.toNat % 251
  have hr_val : r.toNat = x.toNat - ((x.toNat * 261) / 65536) * 251 := hr
  split
  · rename_i hge
    have hge_le : (251 : UInt32) ≤ r := hge
    have hge_nat : 251 ≤ r.toNat := UInt32.le_iff_toNat_le.mp hge_le
    rw [hr_val] at hge_nat
    rw [UInt32.toNat_toUInt8, UInt32.toNat_sub_of_le _ _ hge_le]
    have h251 : (251 : UInt32).toNat = 251 := rfl
    rw [h251, hr_val]
    rw [Nat.mod_eq_of_lt (by omega)]
    omega
  · rename_i hlt
    have hlt_nat : r.toNat < 251 := by
      have hnot : ¬ ((251 : UInt32) ≤ r) := hlt
      rw [UInt32.le_iff_toNat_le] at hnot
      exact Nat.lt_of_not_ge hnot
    rw [hr_val] at hlt_nat
    rw [UInt32.toNat_toUInt8, hr_val]
    rw [Nat.mod_eq_of_lt (by omega)]
    omega

theorem barrettU32_exact (x : UInt32) :
    (barrettU32 x).toNat = x.toNat % 251 := by
  have hx : x.toNat < 4294967296 := x.toBitVec.isLt
  have hq : ((x.toUInt64 * 17111423) >>> 32).toNat = (x.toNat * 17111423) / 4294967296 := by
    have hmul : (x.toUInt64 * 17111423).toNat = x.toNat * 17111423 := by
      simp [UInt64.toNat_mul, UInt32.toNat_toUInt64]; omega
    simp [UInt64.toNat_shiftRight, hmul, Nat.shiftRight_eq_div_pow]
  have hq251 : ((x.toUInt64 * 17111423) >>> 32 * 251).toNat =
      ((x.toNat * 17111423) / 4294967296) * 251 := by
    simp [UInt64.toNat_mul, hq]; omega
  have hle : ((x.toNat * 17111423) / 4294967296) * 251 ≤ x.toNat := by omega
  have hr : (x.toUInt64 - ((x.toUInt64 * 17111423) >>> 32) * 251).toNat =
      x.toNat - ((x.toNat * 17111423) / 4294967296) * 251 := by
    rw [UInt64.toNat_sub_of_le]
    · simp [UInt32.toNat_toUInt64, hq251]
    · simp [UInt64.le_iff_toNat_le, UInt32.toNat_toUInt64, hq251, hle]
  have hr_lt : x.toNat - ((x.toNat * 17111423) / 4294967296) * 251 < 753 := by omega
  have hsub251 : ∀ u : UInt64,
      (if u >= 251 then u - 251 else u).toNat = if u.toNat ≥ 251 then u.toNat - 251 else u.toNat := by
    intro u
    split
    · rename_i hge
      have hge_le : (251 : UInt64) ≤ u := hge
      have hge_nat : 251 ≤ u.toNat := UInt64.le_iff_toNat_le.mp hge_le
      rw [ite_eq_left hge_nat, UInt64.toNat_sub_of_le _ _ hge_le]; rfl
    · rename_i hlt
      have hlt_nat : ¬ (251 ≤ u.toNat) := by
        intro h; exact hlt (UInt64.le_iff_toNat_le.mpr h)
      rw [ite_eq_right hlt_nat]
  unfold barrettU32
  dsimp only
  let r := x.toUInt64 - ((x.toUInt64 * 17111423) >>> 32) * 251
  let r1 := if r >= 251 then r - 251 else r
  change (if r1 >= 251 then r1 - 251 else r1).toUInt8.toNat = x.toNat % 251
  rw [UInt64.toNat_toUInt8, hsub251 r1]
  have hr1_eq : r1.toNat = if r.toNat ≥ 251 then r.toNat - 251 else r.toNat := hsub251 r
  rw [hr1_eq]
  have hr_val : r.toNat = x.toNat - ((x.toNat * 17111423) / 4294967296) * 251 := hr
  rw [hr_val]
  split
  · split
    · rw [Nat.mod_eq_of_lt (by omega)]; omega
    · rw [Nat.mod_eq_of_lt (by omega)]; omega
  · rw [Nat.mod_eq_of_lt (by omega)]; omega

theorem fpMul_exact (a b : UInt8) (ha : a.toNat < 251) (hb : b.toNat < 251) :
    (fpMul a b).toNat = (a.toNat * b.toNat) % 251 := by
  unfold fpMul
  rw [barrettU16_exact]
  have hmul : (a.toUInt16 * b.toUInt16).toNat = a.toNat * b.toNat := by
    simp [UInt16.toNat_mul, UInt8.toNat_toUInt16]
    have h1 : a.toNat * b.toNat ≤ 250 * 250 := Nat.mul_le_mul (by omega) (by omega)
    omega
  rw [hmul]

theorem ctSelect_true (a b : UInt8) : ctSelect a b 0xFF = a := by
  grind [ctSelect]

theorem ctSelect_false (a b : UInt8) : ctSelect a b 0x00 = b := by
  grind [ctSelect]

private theorem isw_mod251_alg (a0 a1 x0 x1 r : Nat) (hr : r < 251) :
    (((a0 * x0 % 251 + r) % 251 + a0 * x1 % 251) % 251 +
     ((a1 * x1 % 251 + 251 - r) % 251 + a1 * x0 % 251) % 251) % 251 =
    ((a0 + a1) * (x0 + x1)) % 251 := by
  have hL : ((a0 * x0 % 251 + r) % 251 + a0 * x1 % 251) % 251 = (a0 * x0 + a0 * x1 + r) % 251 := by
    rw [← Nat.add_mod, Nat.add_assoc, Nat.mod_add_mod]
    congr 1; omega
  have hR : ((a1 * x1 % 251 + 251 - r) % 251 + a1 * x0 % 251) % 251 =
      (a1 * x1 + a1 * x0 + 251 - r) % 251 := by
    have hdiv := Nat.div_add_mod (a1 * x1) 251
    have hrew : a1 * x1 + 251 - r = 251 * (a1 * x1 / 251) + (a1 * x1 % 251 + 251 - r) := by omega
    have hsubm : (a1 * x1 % 251 + 251 - r) % 251 = (a1 * x1 + 251 - r) % 251 := by
      rw [hrew, Nat.mul_add_mod]
    rw [hsubm, ← Nat.add_mod]
    congr 1; omega
  rw [hL, hR, ← Nat.add_mod]
  have hcancel : (a0 * x0 + a0 * x1 + r) + (a1 * x1 + a1 * x0 + 251 - r) =
      (a0 + a1) * (x0 + x1) + 251 := by
    rw [Nat.add_mul, Nat.mul_add, Nat.mul_add]; omega
  rw [hcancel, Nat.add_mod_right]

theorem iswMul_exact (a0 a1 b0 b1 rho r : UInt8)
    (ha0 : a0.toNat < 251) (ha1 : a1.toNat < 251)
    (hb0 : b0.toNat < 251) (hb1 : b1.toNat < 251)
    (hrho : rho.toNat < 251) (hr : r.toNat < 251) :
    let res := iswMul a0 a1 b0 b1 rho r
    (res.1.toNat + res.2.toNat) % 251 = ((a0.toNat + a1.toNat) * (b0.toNat + b1.toNat)) % 251 := by
  dsimp only [iswMul]
  have hrb0 : (fpAdd b0 rho).toNat = (b0.toNat + rho.toNat) % 251 := fpAdd_exact b0 rho hb0 hrho
  have hrb1 : (fpSub b1 rho).toNat = (b1.toNat + 251 - rho.toNat) % 251 := fpSub_exact b1 rho hb1 hrho
  have hlt_rb0 : (fpAdd b0 rho).toNat < 251 := by rw [hrb0]; exact Nat.mod_lt _ (by omega)
  have hlt_rb1 : (fpSub b1 rho).toNat < 251 := by rw [hrb1]; exact Nat.mod_lt _ (by omega)
  have hm00 : (fpMul a0 (fpAdd b0 rho)).toNat = (a0.toNat * (fpAdd b0 rho).toNat) % 251 :=
    fpMul_exact a0 _ ha0 hlt_rb0
  have hm01 : (fpMul a0 (fpSub b1 rho)).toNat = (a0.toNat * (fpSub b1 rho).toNat) % 251 :=
    fpMul_exact a0 _ ha0 hlt_rb1
  have hm11 : (fpMul a1 (fpSub b1 rho)).toNat = (a1.toNat * (fpSub b1 rho).toNat) % 251 :=
    fpMul_exact a1 _ ha1 hlt_rb1
  have hm10 : (fpMul a1 (fpAdd b0 rho)).toNat = (a1.toNat * (fpAdd b0 rho).toNat) % 251 :=
    fpMul_exact a1 _ ha1 hlt_rb0
  have hlt_m00 : (fpMul a0 (fpAdd b0 rho)).toNat < 251 := by rw [hm00]; exact Nat.mod_lt _ (by omega)
  have hlt_m01 : (fpMul a0 (fpSub b1 rho)).toNat < 251 := by rw [hm01]; exact Nat.mod_lt _ (by omega)
  have hlt_m11 : (fpMul a1 (fpSub b1 rho)).toNat < 251 := by rw [hm11]; exact Nat.mod_lt _ (by omega)
  have hlt_m10 : (fpMul a1 (fpAdd b0 rho)).toNat < 251 := by rw [hm10]; exact Nat.mod_lt _ (by omega)
  have h0_1 : (fpAdd (fpMul a0 (fpAdd b0 rho)) r).toNat = ((fpMul a0 (fpAdd b0 rho)).toNat + r.toNat) % 251 :=
    fpAdd_exact _ r hlt_m00 hr
  have h1_1 : (fpSub (fpMul a1 (fpSub b1 rho)) r).toNat = ((fpMul a1 (fpSub b1 rho)).toNat + 251 - r.toNat) % 251 :=
    fpSub_exact _ r hlt_m11 hr
  have hlt_0_1 : (fpAdd (fpMul a0 (fpAdd b0 rho)) r).toNat < 251 := by rw [h0_1]; exact Nat.mod_lt _ (by omega)
  have hlt_1_1 : (fpSub (fpMul a1 (fpSub b1 rho)) r).toNat < 251 := by rw [h1_1]; exact Nat.mod_lt _ (by omega)
  rw [fpAdd_exact _ _ hlt_0_1 hlt_m01, fpAdd_exact _ _ hlt_1_1 hlt_m10]
  rw [h0_1, h1_1, hm00, hm01, hm11, hm10, hrb0, hrb1]
  rw [isw_mod251_alg a0.toNat a1.toNat ((b0.toNat + rho.toNat) % 251) ((b1.toNat + 251 - rho.toNat) % 251) r.toNat hr]
  have hsum_rb : ((b0.toNat + rho.toNat) % 251 + (b1.toNat + 251 - rho.toNat) % 251) % 251 =
      (b0.toNat + b1.toNat) % 251 := by
    rw [← Nat.add_mod]
    have : b0.toNat + rho.toNat + (b1.toNat + 251 - rho.toNat) = (b0.toNat + b1.toNat) + 251 := by omega
    rw [this, Nat.add_mod_right]
  rw [Nat.mul_mod, hsum_rb, ← Nat.mul_mod]

theorem paramsValidate_sound (o n k r_e : UInt64)
    (h : paramsValidate o n k r_e = true) :
    o.toNat < n.toNat ∧ r_e.toNat + 3 ≤ o.toNat ∧ 4 ≤ n.toNat - o.toNat := by
  grind [paramsValidate]

private def natInvChain (a : Nat) : Nat :=
  let a2   := (a * a) % 251
  let a3   := (a2 * a) % 251
  let a6   := (a3 * a3) % 251
  let a7   := (a6 * a) % 251
  let a14  := (a7 * a7) % 251
  let a15  := (a14 * a) % 251
  let a30  := (a15 * a15) % 251
  let a31  := (a30 * a) % 251
  let a62  := (a31 * a31) % 251
  let a124 := (a62 * a62) % 251
  let a248 := (a124 * a124) % 251
  (a248 * a) % 251

private theorem fpInv_eq_natInvChain (a : UInt8) (ha : a.toNat < 251) :
    (fpInv a).toNat = natInvChain a.toNat := by
  have hmul : ∀ (x y : UInt8) (nx ny : Nat),
      x.toNat = nx → y.toNat = ny → nx < 251 → ny < 251 →
      (fpMul x y).toNat = (nx * ny) % 251 := by
    intro x y nx ny hx hy hnx hny
    rw [fpMul_exact x y (hx ▸ hnx) (hy ▸ hny), hx, hy]
  have hlt : ∀ n, n % 251 < 251 := fun n => Nat.mod_lt n (by omega)
  unfold fpInv natInvChain
  dsimp only
  have h2   := hmul a a a.toNat a.toNat rfl rfl ha ha
  have h3   := hmul _ a _ a.toNat h2 rfl (hlt _) ha
  have h6   := hmul _ _ _ _ h3 h3 (hlt _) (hlt _)
  have h7   := hmul _ a _ a.toNat h6 rfl (hlt _) ha
  have h14  := hmul _ _ _ _ h7 h7 (hlt _) (hlt _)
  have h15  := hmul _ a _ a.toNat h14 rfl (hlt _) ha
  have h30  := hmul _ _ _ _ h15 h15 (hlt _) (hlt _)
  have h31  := hmul _ a _ a.toNat h30 rfl (hlt _) ha
  have h62  := hmul _ _ _ _ h31 h31 (hlt _) (hlt _)
  have h124 := hmul _ _ _ _ h62 h62 (hlt _) (hlt _)
  have h248 := hmul _ _ _ _ h124 h124 (hlt _) (hlt _)
  exact hmul _ a _ a.toNat h248 rfl (hlt _) ha

private def checkInvOne (i : Nat) : Bool :=
  if i == 0 then natInvChain 0 == 0 else (i * natInvChain i % 251 == 1)

/-- Balanced binary tree check over `[lo, lo + 2^depth)` (recursion depth = 8 for 0..250!). -/
private def checkInvTree (depth lo : Nat) : Bool :=
  match depth with
  | 0 => if lo < 251 then checkInvOne lo else true
  | d + 1 => checkInvTree d lo && checkInvTree d (lo + 2 ^ d)

private theorem checkInvTree_sound : ∀ depth lo, checkInvTree depth lo = true →
    ∀ i : Nat, lo ≤ i → i < lo + 2 ^ depth → i < 251 → checkInvOne i = true
  | 0, lo, h, i, hlo, hhi, hlt => by
      have heq : i = lo := by omega
      subst heq
      simp only [checkInvTree, hlt, ↓reduceIte] at h
      exact h
  | d + 1, lo, h, i, hlo, hhi, hlt => by
      simp only [checkInvTree, Bool.and_eq_true] at h
      by_cases hmid : i < lo + 2 ^ d
      · exact checkInvTree_sound d lo h.1 i hlo hmid hlt
      · have hpow : 2 ^ (d + 1) = 2 ^ d + 2 ^ d := by omega
        exact checkInvTree_sound d (lo + 2 ^ d) h.2 i (by omega) (by omega) hlt

theorem fpInv_exact (a : UInt8) (ha : a.toNat < 251) :
    (a = 0 → fpInv a = 0) ∧ (a ≠ 0 → fpMul a (fpInv a) = 1) := by
  have hall : checkInvTree 8 0 = true := by decide
  have hone := checkInvTree_sound 8 0 hall a.toNat (Nat.zero_le _) (by omega) ha
  have hpow := fpInv_eq_natInvChain a ha
  have hlt_inv : (fpInv a).toNat < 251 := by rw [hpow]; unfold natInvChain; exact Nat.mod_lt _ (by omega)
  constructor
  · intro h0
    subst h0
    simp only [checkInvOne, UInt8.toNat_zero, beq_self_eq_true, ↓reduceIte, beq_iff_eq] at hone
    have hval : (fpInv 0).toNat = 0 := by rw [hpow]; exact hone
    grind
  · intro hne
    have hpos : a.toNat ≠ 0 := by grind
    have hbeq : (a.toNat == 0) = false := beq_false_of_ne hpos
    simp only [checkInvOne, hbeq, Bool.false_eq_true, ↓reduceIte, beq_iff_eq] at hone
    have hmul : (fpMul a (fpInv a)).toNat = 1 := by
      rw [fpMul_exact a (fpInv a) ha hlt_inv, hpow]
      exact hone
    grind

theorem barrettU64Fold_exact (x : UInt64) :
    (barrettU64Fold x).toNat = x.toNat % 251 := by
  unfold barrettU64Fold
  dsimp only
  have hlo_nat : ((x &&& 4294967295).toUInt32).toNat = x.toNat % 4294967296 := by
    have h1 : (x &&& 4294967295).toNat = x.toNat % 4294967296 := by
      rw [UInt64.toNat_and]
      have hmask : (4294967295 : UInt64).toNat = 2 ^ 32 - 1 := by decide
      rw [hmask, Nat.and_two_pow_sub_one_eq_mod]
    rw [UInt64.toNat_toUInt32, h1, Nat.mod_mod]
  have hhi_nat : ((x >>> 32).toUInt32).toNat = x.toNat / 4294967296 := by
    have hlt : x.toNat < 18446744073709551616 := x.toBitVec.isLt
    have hshift : (x >>> 32).toNat = x.toNat / 4294967296 := by
      rw [UInt64.toNat_shiftRight]
      have h32 : (32 : UInt64).toNat % 64 = 32 := by decide
      rw [h32, Nat.shiftRight_eq_div_pow]
    rw [UInt64.toNat_toUInt32, hshift, Nat.mod_eq_of_lt (by omega)]
  have hlo_r : (barrettU32 ((x &&& 4294967295).toUInt32)).toNat = (x.toNat % 4294967296) % 251 := by
    rw [barrettU32_exact, hlo_nat]
  have hhi_r : (barrettU32 ((x >>> 32).toUInt32)).toNat = (x.toNat / 4294967296) % 251 := by
    rw [barrettU32_exact, hhi_nat]
  have hlo_lt : (barrettU32 ((x &&& 4294967295).toUInt32)).toNat < 251 := by
    rw [hlo_r]; exact Nat.mod_lt _ (by omega)
  have hhi_lt : (barrettU32 ((x >>> 32).toUInt32)).toNat < 251 := by
    rw [hhi_r]; exact Nat.mod_lt _ (by omega)
  have hsum_nat :
      ((barrettU32 ((x &&& 4294967295).toUInt32)).toUInt32 +
       (barrettU32 ((x >>> 32).toUInt32)).toUInt32 * 123).toNat =
      (x.toNat % 4294967296) % 251 + ((x.toNat / 4294967296) % 251) * 123 := by
    have hmul : ((barrettU32 ((x >>> 32).toUInt32)).toUInt32 * 123).toNat =
        ((x.toNat / 4294967296) % 251) * 123 := by
      rw [UInt32.toNat_mul, UInt8.toNat_toUInt32, hhi_r]
      have h123 : (123 : UInt32).toNat = 123 := rfl
      rw [h123, Nat.mod_eq_of_lt (by omega)]
    rw [UInt32.toNat_add, UInt8.toNat_toUInt32, hlo_r, hmul, Nat.mod_eq_of_lt (by omega)]
  rw [barrettU32_exact, hsum_nat]
  have hdecomp : x.toNat = x.toNat % 4294967296 + (x.toNat / 4294967296) * 4294967296 := by omega
  conv => rhs; rw [hdecomp]
  have h429 : 4294967296 % 251 = 123 := by decide
  rw [Nat.add_mod (x.toNat % 4294967296), Nat.mul_mod (x.toNat / 4294967296) 4294967296, h429]
  rw [Nat.add_mod ((x.toNat % 4294967296) % 251), Nat.mod_mod]

theorem ctNonzeroMask_exact (x : UInt8) :
    (x = 0 → ctNonzeroMask x = 0) ∧ (x ≠ 0 → ctNonzeroMask x = 255) := by
  constructor
  · intro h; subst h; decide
  · intro h
    unfold ctNonzeroMask
    dsimp only
    have hx_pos : 1 ≤ x.toNat := by
      have : x.toNat ≠ 0 := fun hz => h (UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq hz))
      omega
    have hx_lt : x.toNat < 256 := x.toBitVec.isLt
    have hsub : (x.toUInt16 - 1).toNat = x.toNat - 1 := by
      rw [UInt16.toNat_sub_of_le]
      · simp [UInt8.toNat_toUInt16]
      · rw [UInt16.le_iff_toNat_le, UInt8.toNat_toUInt16]; exact hx_pos
    have hsh : ((x.toUInt16 - 1) >>> 8).toNat = 0 := by
      rw [UInt16.toNat_shiftRight, hsub]
      have h8 : (8 : UInt16).toNat % 16 = 8 := by decide
      rw [h8, Nat.shiftRight_eq_div_pow]
      exact Nat.div_eq_of_lt (by omega)
    have hzero : (((x.toUInt16 - 1) >>> 8).toUInt8) = 0 := by
      apply UInt8.eq_of_toBitVec_eq
      apply BitVec.eq_of_toNat_eq
      change (((x.toUInt16 - 1) >>> 8).toUInt8).toNat = 0
      rw [UInt16.toNat_toUInt8, hsh]
    rw [hzero]
    decide

theorem iswRefresh_exact (s0 s1 rho : UInt8)
    (hs0 : s0.toNat < 251) (hs1 : s1.toNat < 251) (hrho : rho.toNat < 251) :
    let res := iswRefresh s0 s1 rho
    res.1.toNat < 251 ∧ res.2.toNat < 251 ∧
    (res.1.toNat + res.2.toNat) % 251 = (s0.toNat + s1.toNat) % 251 := by
  unfold iswRefresh
  dsimp only
  rw [fpAdd_exact s0 rho hs0 hrho, fpSub_exact s1 rho hs1 hrho]
  refine ⟨Nat.mod_lt _ (by omega), Nat.mod_lt _ (by omega), ?_⟩
  rw [← Nat.add_mod]
  have h1 : s0.toNat + rho.toNat + (s1.toNat + 251 - rho.toNat) = (s0.toNat + s1.toNat) + 251 := by omega
  rw [h1, Nat.add_mod_right]

theorem iswRrefRowUpdate_exact (r0 r1 f0 f1 p0 p1 rho r : UInt8)
    (hr0 : r0.toNat < 251) (hr1 : r1.toNat < 251)
    (hf0 : f0.toNat < 251) (hf1 : f1.toNat < 251)
    (hp0 : p0.toNat < 251) (hp1 : p1.toNat < 251)
    (hrho : rho.toNat < 251) (hr : r.toNat < 251) :
    let out := iswRrefRowUpdate r0 r1 f0 f1 p0 p1 rho r
    (out.1.toNat + out.2.toNat) % 251 =
    ((r0.toNat + r1.toNat) % 251 + 251 - ((f0.toNat + f1.toNat) * (p0.toNat + p1.toNat)) % 251) % 251 := by
  unfold iswRrefRowUpdate
  dsimp only
  have hmul := iswMul_exact f0 f1 p0 p1 rho r hf0 hf1 hp0 hp1 hrho hr
  dsimp only at hmul
  have hprod0_lt : (iswMul f0 f1 p0 p1 rho r).1.toNat < 251 := by
    unfold iswMul; dsimp only
    have hrb0 : (fpAdd p0 rho).toNat < 251 := by rw [fpAdd_exact p0 rho hp0 hrho]; exact Nat.mod_lt _ (by omega)
    have hrb1 : (fpSub p1 rho).toNat < 251 := by rw [fpSub_exact p1 rho hp1 hrho]; exact Nat.mod_lt _ (by omega)
    have hm0 : (fpMul f0 (fpAdd p0 rho)).toNat < 251 := by rw [fpMul_exact f0 _ hf0 hrb0]; exact Nat.mod_lt _ (by omega)
    have hm1 : (fpMul f0 (fpSub p1 rho)).toNat < 251 := by rw [fpMul_exact f0 _ hf0 hrb1]; exact Nat.mod_lt _ (by omega)
    have ha0 : (fpAdd (fpMul f0 (fpAdd p0 rho)) r).toNat < 251 := by rw [fpAdd_exact _ r hm0 hr]; exact Nat.mod_lt _ (by omega)
    rw [fpAdd_exact _ _ ha0 hm1]; exact Nat.mod_lt _ (by omega)
  have hprod1_lt : (iswMul f0 f1 p0 p1 rho r).2.toNat < 251 := by
    unfold iswMul; dsimp only
    have hrb0 : (fpAdd p0 rho).toNat < 251 := by rw [fpAdd_exact p0 rho hp0 hrho]; exact Nat.mod_lt _ (by omega)
    have hrb1 : (fpSub p1 rho).toNat < 251 := by rw [fpSub_exact p1 rho hp1 hrho]; exact Nat.mod_lt _ (by omega)
    have hm0 : (fpMul f1 (fpSub p1 rho)).toNat < 251 := by rw [fpMul_exact f1 _ hf1 hrb1]; exact Nat.mod_lt _ (by omega)
    have hm1 : (fpMul f1 (fpAdd p0 rho)).toNat < 251 := by rw [fpMul_exact f1 _ hf1 hrb0]; exact Nat.mod_lt _ (by omega)
    have ha1 : (fpSub (fpMul f1 (fpSub p1 rho)) r).toNat < 251 := by rw [fpSub_exact _ r hm0 hr]; exact Nat.mod_lt _ (by omega)
    rw [fpAdd_exact _ _ ha1 hm1]; exact Nat.mod_lt _ (by omega)
  rw [fpSub_exact r0 _ hr0 hprod0_lt, fpSub_exact r1 _ hr1 hprod1_lt]
  have halg : ∀ (a0 a1 b0 b1 : Nat), b0 < 251 → b1 < 251 →
      ((a0 + 251 - b0) % 251 + (a1 + 251 - b1) % 251) % 251 =
      ((a0 + a1) % 251 + 251 - (b0 + b1) % 251) % 251 := by
    intro a0 a1 b0 b1 hb0 hb1
    rw [← Nat.add_mod]
    have hsub : (a0 + 251 - b0) + (a1 + 251 - b1) = a0 + a1 + 502 - (b0 + b1) := by omega
    rw [hsub]
    have hdivA := Nat.div_add_mod (a0 + a1) 251
    have hdivB := Nat.div_add_mod (b0 + b1) 251
    have hqB : (b0 + b1) / 251 ≤ 1 := by omega
    have hrew : a0 + a1 + 502 - (b0 + b1) =
        251 * ((a0 + a1) / 251 + (1 - (b0 + b1) / 251)) +
        ((a0 + a1) % 251 + 251 - (b0 + b1) % 251) := by omega
    rw [hrew, Nat.mul_add_mod]
  rw [halg r0.toNat r1.toNat _ _ hprod0_lt hprod1_lt, hmul]

theorem foCtSelectByte_sound (real rej okMask : UInt8) :
    (foCtSelectByte real rej okMask).1 = (foCtSelectByte real rej okMask).2 ∧
    foCtSelectByte real rej 255 = (real, real) ∧
    foCtSelectByte real rej 0 = (rej, rej) := by
  have heq : ∀ m : UInt8,
      ((real &&& m) ||| (rej &&& (~~~m))) = (rej ^^^ ((real ^^^ rej) &&& m)) := by
    intro m
    apply UInt8.eq_of_toBitVec_eq
    apply BitVec.eq_of_getElem_eq
    intro i hi
    simp only [UInt8.toBitVec_or, UInt8.toBitVec_and, UInt8.toBitVec_not, UInt8.toBitVec_xor,
               BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_not, BitVec.getElem_xor]
    cases real.toBitVec[i] <;> cases rej.toBitVec[i] <;> cases m.toBitVec[i] <;> rfl
  refine ⟨heq okMask, ?_, ?_⟩
  · unfold foCtSelectByte
    dsimp only
    have hsel : ((real &&& (255 : UInt8)) ||| (rej &&& (~~~(255 : UInt8)))) = real := by
      apply UInt8.eq_of_toBitVec_eq
      apply BitVec.eq_of_getElem_eq
      intro i hi
      simp only [UInt8.toBitVec_or, UInt8.toBitVec_and, UInt8.toBitVec_not,
                 BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_not]
      have h255 : (255 : UInt8).toBitVec[i] = true := by
        have : (255 : UInt8).toBitVec = BitVec.allOnes 8 := rfl
        rw [this, BitVec.getElem_allOnes]
      rw [h255]
      cases real.toBitVec[i] <;> cases rej.toBitVec[i] <;> rfl
    rw [← heq 255, hsel]
  · unfold foCtSelectByte
    dsimp only
    have hsel : ((real &&& (0 : UInt8)) ||| (rej &&& (~~~(0 : UInt8)))) = rej := by
      apply UInt8.eq_of_toBitVec_eq
      apply BitVec.eq_of_getElem_eq
      intro i hi
      simp only [UInt8.toBitVec_or, UInt8.toBitVec_and, UInt8.toBitVec_not,
                 BitVec.getElem_or, BitVec.getElem_and, BitVec.getElem_not]
      have h0 : (0 : UInt8).toBitVec[i] = false := by
        have : (0 : UInt8).toBitVec = 0#8 := rfl
        rw [this, BitVec.getElem_zero]
      rw [h0]
      cases real.toBitVec[i] <;> cases rej.toBitVec[i] <;> rfl
    rw [← heq 0, hsel]

theorem ctRowElimStep_exact (dst factor piv : UInt8)
    (hd : dst.toNat < 251) (hf : factor.toNat < 251) (hp : piv.toNat < 251) :
    (ctRowElimStep dst factor piv).toNat =
      (dst.toNat + 251 - (factor.toNat * piv.toNat) % 251) % 251 ∧
    (piv ≠ 0 → ctRowElimStep dst (fpMul dst (fpInv piv)) piv = 0) := by
  have hm := fpMul_exact factor piv hf hp
  have hm_lt : (fpMul factor piv).toNat < 251 := by rw [hm]; exact Nat.mod_lt _ (by omega)
  constructor
  · unfold ctRowElimStep
    rw [fpSub_exact dst (fpMul factor piv) hd hm_lt, hm]
  · intro hpne
    unfold ctRowElimStep
    have hinv := (fpInv_exact piv hp).2 hpne
    have hinv_nat : (fpMul piv (fpInv piv)).toNat = 1 := by rw [hinv]; rfl
    have hinv_lt : (fpInv piv).toNat < 251 := by
      have h1 := fpInv_eq_natInvChain piv hp
      rw [h1]; unfold natInvChain; exact Nat.mod_lt _ (by omega)
    have hf1 : (fpMul dst (fpInv piv)).toNat = (dst.toNat * (fpInv piv).toNat) % 251 :=
      fpMul_exact dst (fpInv piv) hd hinv_lt
    have hf1_lt : (fpMul dst (fpInv piv)).toNat < 251 := by rw [hf1]; exact Nat.mod_lt _ (by omega)
    have hfp : (fpMul (fpMul dst (fpInv piv)) piv).toNat = dst.toNat := by
      rw [fpMul_exact _ piv hf1_lt hp, hf1, Nat.mod_mul_mod, Nat.mul_assoc]
      have hcomm : (fpInv piv).toNat * piv.toNat = piv.toNat * (fpInv piv).toNat := Nat.mul_comm _ _
      rw [hcomm, Nat.mul_mod, ← fpMul_exact piv (fpInv piv) hp hinv_lt, hinv_nat]
      have h1 : (dst.toNat % 251 * (1 % 251)) % 251 = dst.toNat := by
        simp [Nat.mod_eq_of_lt hd]
      exact h1
    have hfp_lt : (fpMul (fpMul dst (fpInv piv)) piv).toNat < 251 := by rw [hfp]; exact hd
    have hsub : (fpSub dst (fpMul (fpMul dst (fpInv piv)) piv)).toNat = 0 := by
      rw [fpSub_exact dst _ hd hfp_lt, hfp]
      have : dst.toNat + 251 - dst.toNat = 251 := by omega
      rw [this]
    apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq; exact hsub

theorem onehotPivotUpdate_sound (piv cand : UInt8) :
    onehotPivotUpdate 255 piv cand = (255, piv) ∧
    (cand = 0 → onehotPivotUpdate 0 piv cand = (0, piv)) ∧
    (cand ≠ 0 → onehotPivotUpdate 0 piv cand = (255, cand)) := by
  refine ⟨?_, ?_, ?_⟩
  · unfold onehotPivotUpdate
    dsimp only
    have hnot : (~~~(255 : UInt8)) = 0 := by decide
    have hand : (0 : UInt8) &&& ctNonzeroMask cand = 0 := by
      apply UInt8.eq_of_toBitVec_eq; apply BitVec.eq_of_getElem_eq; intro i hi
      simp only [UInt8.toBitVec_and, BitVec.getElem_and]
      have h0 : (0 : UInt8).toBitVec[i] = false := by
        have : (0 : UInt8).toBitVec = 0#8 := rfl
        rw [this, BitVec.getElem_zero]
      rw [h0]; rfl
    have hor : (255 : UInt8) ||| (0 : UInt8) = 255 := by decide
    rw [hnot, hand, hor, ctSelect_false cand piv]
  · intro hc0; subst hc0
    unfold onehotPivotUpdate
    dsimp only
    rw [(ctNonzeroMask_exact 0).1 rfl]
    have h1 : (~~~(0 : UInt8)) &&& (0 : UInt8) = 0 := by decide
    have h2 : (0 : UInt8) ||| (0 : UInt8) = 0 := by decide
    rw [h1, h2, ctSelect_false 0 piv]
  · intro hcne
    unfold onehotPivotUpdate
    dsimp only
    rw [(ctNonzeroMask_exact cand).2 hcne]
    have h1 : (~~~(0 : UInt8)) &&& (255 : UInt8) = 255 := by decide
    have h2 : (0 : UInt8) ||| (255 : UInt8) = 255 := by decide
    rw [h1, h2, ctSelect_true cand piv]

theorem iswDummyBlend_exact (hk0 hk1 ap0 ap1 d m : UInt8)
    (hhk0 : hk0.toNat < 251) (hhk1 : hk1.toNat < 251)
    (hap0 : ap0.toNat < 251) (hap1 : ap1.toNat < 251)
    (hd : d.toNat < 251) (hm : m.toNat < 251) :
    let out := iswDummyBlend hk0 hk1 ap0 ap1 d m
    (out.1.toNat + out.2.toNat) % 251 =
    (((hk0.toNat + hk1.toNat) * (ap0.toNat + ap1.toNat)) % 251 +
     ((1 + 251 - (hk0.toNat + hk1.toNat) % 251) * d.toNat) % 251) % 251 := by
  unfold iswDummyBlend
  dsimp only
  have h1lt : (1 : UInt8).toNat < 251 := by decide
  have h0lt : (0 : UInt8).toNat < 251 := by decide
  have hnhk0 : (fpSub 1 hk0).toNat = (1 + 251 - hk0.toNat) % 251 := fpSub_exact 1 hk0 h1lt hhk0
  have hnhk1 : (fpSub 0 hk1).toNat = (0 + 251 - hk1.toNat) % 251 := fpSub_exact 0 hk1 h0lt hhk1
  have hnhk0_lt : (fpSub 1 hk0).toNat < 251 := by rw [hnhk0]; exact Nat.mod_lt _ (by omega)
  have hnhk1_lt : (fpSub 0 hk1).toNat < 251 := by rw [hnhk1]; exact Nat.mod_lt _ (by omega)
  have hm00 : (fpMul hk0 ap0).toNat = (hk0.toNat * ap0.toNat) % 251 := fpMul_exact hk0 ap0 hhk0 hap0
  have hm01 : (fpMul hk0 ap1).toNat = (hk0.toNat * ap1.toNat) % 251 := fpMul_exact hk0 ap1 hhk0 hap1
  have hm11 : (fpMul hk1 ap1).toNat = (hk1.toNat * ap1.toNat) % 251 := fpMul_exact hk1 ap1 hhk1 hap1
  have hm10 : (fpMul hk1 ap0).toNat = (hk1.toNat * ap0.toNat) % 251 := fpMul_exact hk1 ap0 hhk1 hap0
  have hmd0 : (fpMul (fpSub 1 hk0) d).toNat = ((fpSub 1 hk0).toNat * d.toNat) % 251 := fpMul_exact _ d hnhk0_lt hd
  have hmd1 : (fpMul (fpSub 0 hk1) d).toNat = ((fpSub 0 hk1).toNat * d.toNat) % 251 := fpMul_exact _ d hnhk1_lt hd
  have hlt00 : (fpMul hk0 ap0).toNat < 251 := by rw [hm00]; exact Nat.mod_lt _ (by omega)
  have hlt01 : (fpMul hk0 ap1).toNat < 251 := by rw [hm01]; exact Nat.mod_lt _ (by omega)
  have hlt11 : (fpMul hk1 ap1).toNat < 251 := by rw [hm11]; exact Nat.mod_lt _ (by omega)
  have hlt10 : (fpMul hk1 ap0).toNat < 251 := by rw [hm10]; exact Nat.mod_lt _ (by omega)
  have hltd0 : (fpMul (fpSub 1 hk0) d).toNat < 251 := by rw [hmd0]; exact Nat.mod_lt _ (by omega)
  have hltd1 : (fpMul (fpSub 0 hk1) d).toNat < 251 := by rw [hmd1]; exact Nat.mod_lt _ (by omega)
  have h0a : (fpAdd (fpMul hk0 ap0) m).toNat = ((fpMul hk0 ap0).toNat + m.toNat) % 251 := fpAdd_exact _ m hlt00 hm
  have h1a : (fpSub (fpMul hk1 ap1) m).toNat = ((fpMul hk1 ap1).toNat + 251 - m.toNat) % 251 := fpSub_exact _ m hlt11 hm
  have h0a_lt : (fpAdd (fpMul hk0 ap0) m).toNat < 251 := by rw [h0a]; exact Nat.mod_lt _ (by omega)
  have h1a_lt : (fpSub (fpMul hk1 ap1) m).toNat < 251 := by rw [h1a]; exact Nat.mod_lt _ (by omega)
  have h0b : (fpAdd (fpAdd (fpMul hk0 ap0) m) (fpMul hk0 ap1)).toNat =
      ((fpAdd (fpMul hk0 ap0) m).toNat + (fpMul hk0 ap1).toNat) % 251 := fpAdd_exact _ _ h0a_lt hlt01
  have h1b : (fpAdd (fpSub (fpMul hk1 ap1) m) (fpMul hk1 ap0)).toNat =
      ((fpSub (fpMul hk1 ap1) m).toNat + (fpMul hk1 ap0).toNat) % 251 := fpAdd_exact _ _ h1a_lt hlt10
  have h0b_lt : (fpAdd (fpAdd (fpMul hk0 ap0) m) (fpMul hk0 ap1)).toNat < 251 := by rw [h0b]; exact Nat.mod_lt _ (by omega)
  have h1b_lt : (fpAdd (fpSub (fpMul hk1 ap1) m) (fpMul hk1 ap0)).toNat < 251 := by rw [h1b]; exact Nat.mod_lt _ (by omega)
  rw [fpAdd_exact _ _ h0b_lt hltd0, fpAdd_exact _ _ h1b_lt hltd1]
  rw [← Nat.add_mod]
  have hrearr :
      ((fpAdd (fpAdd (fpMul hk0 ap0) m) (fpMul hk0 ap1)).toNat + (fpMul (fpSub 1 hk0) d).toNat) +
      ((fpAdd (fpSub (fpMul hk1 ap1) m) (fpMul hk1 ap0)).toNat + (fpMul (fpSub 0 hk1) d).toNat) =
      ((fpAdd (fpAdd (fpMul hk0 ap0) m) (fpMul hk0 ap1)).toNat +
       (fpAdd (fpSub (fpMul hk1 ap1) m) (fpMul hk1 ap0)).toNat) +
      ((fpMul (fpSub 1 hk0) d).toNat + (fpMul (fpSub 0 hk1) d).toNat) := by omega
  rw [hrearr, Nat.add_mod]
  have hpart1 :
      ((fpAdd (fpAdd (fpMul hk0 ap0) m) (fpMul hk0 ap1)).toNat +
       (fpAdd (fpSub (fpMul hk1 ap1) m) (fpMul hk1 ap0)).toNat) % 251 =
      ((hk0.toNat + hk1.toNat) * (ap0.toNat + ap1.toNat)) % 251 := by
    rw [h0b, h1b, h0a, h1a, hm00, hm01, hm11, hm10]
    exact isw_mod251_alg hk0.toNat hk1.toNat ap0.toNat ap1.toNat m.toNat hm
  have hpart2 :
      ((fpMul (fpSub 1 hk0) d).toNat + (fpMul (fpSub 0 hk1) d).toNat) % 251 =
      ((1 + 251 - (hk0.toNat + hk1.toNat) % 251) * d.toNat) % 251 := by
    rw [hmd0, hmd1, hnhk0, hnhk1, ← Nat.add_mod, ← Nat.add_mul, Nat.mul_mod]
    have hsum_nhk :
        ((1 + 251 - hk0.toNat) % 251 + (0 + 251 - hk1.toNat) % 251) % 251 =
        (1 + 251 - (hk0.toNat + hk1.toNat) % 251) % 251 := by
      rw [← Nat.add_mod]
      have hdiv := Nat.div_add_mod (hk0.toNat + hk1.toNat) 251
      have hqle : (hk0.toNat + hk1.toNat) / 251 ≤ 1 := by omega
      have hrew : (1 + 251 - hk0.toNat) + (0 + 251 - hk1.toNat) =
          251 * (1 - (hk0.toNat + hk1.toNat) / 251) + (1 + 251 - (hk0.toNat + hk1.toNat) % 251) := by omega
      rw [hrew, Nat.mul_add_mod]
    rw [hsum_nhk, ← Nat.mul_mod]
  rw [hpart1, hpart2]

theorem iswRefresh3_exact (a0 a1 a2 r01 r02 r12 : UInt8)
    (ha0 : a0.toNat < 251) (ha1 : a1.toNat < 251) (ha2 : a2.toNat < 251)
    (hr01 : r01.toNat < 251) (hr02 : r02.toNat < 251) (hr12 : r12.toNat < 251) :
    let out := iswRefresh3 a0 a1 a2 r01 r02 r12
    (out.1.toNat + out.2.1.toNat + out.2.2.toNat) % 251 =
    (a0.toNat + a1.toNat + a2.toNat) % 251 := by
  unfold iswRefresh3
  dsimp only
  have l0 : (fpAdd a0 r01).toNat < 251 := by rw [fpAdd_exact _ _ ha0 hr01]; exact Nat.mod_lt _ (by omega)
  have l1 : (fpAdd a1 r12).toNat < 251 := by rw [fpAdd_exact _ _ ha1 hr12]; exact Nat.mod_lt _ (by omega)
  have l2 : (fpSub a2 r02).toNat < 251 := by rw [fpSub_exact _ _ ha2 hr02]; exact Nat.mod_lt _ (by omega)
  rw [fpAdd_exact _ _ l0 hr02, fpAdd_exact _ _ ha0 hr01,
      fpSub_exact _ _ l1 hr01, fpAdd_exact _ _ ha1 hr12,
      fpSub_exact _ _ l2 hr12, fpSub_exact _ _ ha2 hr02]
  have hsub_eq : ∀ x r : Nat, r < 251 → x + 251 - r = x + (251 - r) := fun x r hr => by omega
  rw [hsub_eq ((a1.toNat + r12.toNat) % 251) r01.toNat hr01,
      hsub_eq a2.toNat r02.toNat hr02,
      hsub_eq ((a2.toNat + (251 - r02.toNat)) % 251) r12.toNat hr12]
  generalize hnr01 : 251 - r01.toNat = nr01
  generalize hnr02 : 251 - r02.toNat = nr02
  generalize hnr12 : 251 - r12.toNat = nr12
  have hs01 : r01.toNat + nr01 = 251 := by omega
  have hs02 : r02.toNat + nr02 = 251 := by omega
  have hs12 : r12.toNat + nr12 = 251 := by omega
  clear hnr01 hnr02 hnr12 l0 l1 l2
  rw [Nat.mod_add_mod, Nat.mod_add_mod, Nat.mod_add_mod]
  have hstrip3 : ∀ x y z : Nat, (x % 251 + y % 251 + z % 251) % 251 = (x + y + z) % 251 := by
    intro x y z; simp only [Nat.add_mod, Nat.mod_mod]
  rw [hstrip3]
  have hsum :
      (a0.toNat + r01.toNat + r02.toNat) + (a1.toNat + r12.toNat + nr01) + (a2.toNat + nr02 + nr12) =
      (a0.toNat + a1.toNat + a2.toNat) + 3 * 251 := by omega
  rw [hsum, Nat.add_mul_mod_self_right]

private theorem isw3_mod251_alg (a0 a1 a2 b0 b1 b2 r01 r02 r12 : Nat)
    (hr01 : r01 < 251) (hr02 : r02 < 251) (hr12 : r12 < 251) :
    let m00 := (a0 * b0) % 251
    let m11 := (a1 * b1) % 251
    let m22 := (a2 * b2) % 251
    let z01 := (r01 + a0 * b1 + a1 * b0) % 251
    let z02 := (r02 + a0 * b2 + a2 * b0) % 251
    let z12 := (r12 + a1 * b2 + a2 * b1) % 251
    let c0 := ((m00 + 251 - r01) % 251 + 251 - r02) % 251
    let c1 := ((m11 + z01) % 251 + 251 - r12) % 251
    let c2 := ((m22 + z02) % 251 + z12) % 251
    (c0 + c1 + c2) % 251 = ((a0 + a1 + a2) * (b0 + b1 + b2)) % 251 := by
  dsimp only
  have hsub_eq : ∀ x r : Nat, r < 251 → x + 251 - r = x + (251 - r) := fun x r hr => by omega
  rw [hsub_eq ((a0 * b0) % 251) r01 hr01,
      hsub_eq (((a0 * b0) % 251 + (251 - r01)) % 251) r02 hr02,
      hsub_eq (((a1 * b1) % 251 + (r01 + a0 * b1 + a1 * b0) % 251) % 251) r12 hr12]
  generalize hnr01 : 251 - r01 = nr01
  generalize hnr02 : 251 - r02 = nr02
  generalize hnr12 : 251 - r12 = nr12
  have hs01 : r01 + nr01 = 251 := by omega
  have hs02 : r02 + nr02 = 251 := by omega
  have hs12 : r12 + nr12 = 251 := by omega
  clear hnr01 hnr02 hnr12 hr01 hr02 hr12
  rw [Nat.mod_add_mod, Nat.mod_add_mod, Nat.mod_add_mod]
  have h0 : ((a0 * b0) % 251 + nr01 + nr02) % 251 = (a0 * b0 + nr01 + nr02) % 251 := by
    simp only [Nat.add_mod, Nat.mod_mod]
  have h1 : ((a1 * b1) % 251 + (r01 + a0 * b1 + a1 * b0) % 251 + nr12) % 251 =
            (a1 * b1 + (r01 + a0 * b1 + a1 * b0) + nr12) % 251 := by
    simp only [Nat.add_mod, Nat.mod_mod]
  have h2 : ((a2 * b2) % 251 + (r02 + a0 * b2 + a2 * b0) % 251 + (r12 + a1 * b2 + a2 * b1) % 251) % 251 =
            (a2 * b2 + (r02 + a0 * b2 + a2 * b0) + (r12 + a1 * b2 + a2 * b1)) % 251 := by
    simp only [Nat.add_mod, Nat.mod_mod]
  have hstrip3 : ∀ x y z : Nat, (x % 251 + y % 251 + z % 251) % 251 = (x + y + z) % 251 := by
    intro x y z; simp only [Nat.add_mod, Nat.mod_mod]
  rw [h0, h1, h2, hstrip3]
  have hexpand :
      (a0 * b0 + nr01 + nr02) +
      (a1 * b1 + (r01 + a0 * b1 + a1 * b0) + nr12) +
      (a2 * b2 + (r02 + a0 * b2 + a2 * b0) + (r12 + a1 * b2 + a2 * b1)) =
      (a0 + a1 + a2) * (b0 + b1 + b2) + 3 * 251 := by
    have hmul : (a0 + a1 + a2) * (b0 + b1 + b2) =
        a0 * b0 + a0 * b1 + a0 * b2 + a1 * b0 + a1 * b1 + a1 * b2 + a2 * b0 + a2 * b1 + a2 * b2 := by
      simp only [Nat.add_mul, Nat.mul_add]; omega
    omega
  rw [hexpand, Nat.add_mul_mod_self_right]

theorem iswMul3_exact (a0 a1 a2 b0 b1 b2 r01 r02 r12 : UInt8)
    (ha0 : a0.toNat < 251) (ha1 : a1.toNat < 251) (ha2 : a2.toNat < 251)
    (hb0 : b0.toNat < 251) (hb1 : b1.toNat < 251) (hb2 : b2.toNat < 251)
    (hr01 : r01.toNat < 251) (hr02 : r02.toNat < 251) (hr12 : r12.toNat < 251) :
    let out := iswMul3 a0 a1 a2 b0 b1 b2 r01 r02 r12
    (out.1.toNat + out.2.1.toNat + out.2.2.toNat) % 251 =
    ((a0.toNat + a1.toNat + a2.toNat) * (b0.toNat + b1.toNat + b2.toNat)) % 251 := by
  unfold iswMul3
  dsimp only
  have hm := fun x y hx hy => fpMul_exact x y hx hy
  have hlt := fun x y hx hy => (by rw [hm x y hx hy]; exact Nat.mod_lt _ (by omega) : (fpMul x y).toNat < 251)
  have hlt_add := fun x y hx hy => (by rw [fpAdd_exact x y hx hy]; exact Nat.mod_lt _ (by omega) : (fpAdd x y).toNat < 251)
  have hlt_sub := fun x y hx hy => (by rw [fpSub_exact x y hx hy]; exact Nat.mod_lt _ (by omega) : (fpSub x y).toNat < 251)
  have h00 := hm a0 b0 ha0 hb0; have h01 := hm a0 b1 ha0 hb1; have h02 := hm a0 b2 ha0 hb2
  have h10 := hm a1 b0 ha1 hb0; have h11 := hm a1 b1 ha1 hb1; have h12 := hm a1 b2 ha1 hb2
  have h20 := hm a2 b0 ha2 hb0; have h21 := hm a2 b1 ha2 hb1; have h22 := hm a2 b2 ha2 hb2
  have l00 := hlt a0 b0 ha0 hb0; have l01 := hlt a0 b1 ha0 hb1; have l02 := hlt a0 b2 ha0 hb2
  have l10 := hlt a1 b0 ha1 hb0; have l11 := hlt a1 b1 ha1 hb1; have l12 := hlt a1 b2 ha1 hb2
  have l20 := hlt a2 b0 ha2 hb0; have l21 := hlt a2 b1 ha2 hb1; have l22 := hlt a2 b2 ha2 hb2
  have hz01 : (fpAdd (fpAdd r01 (fpMul a0 b1)) (fpMul a1 b0)).toNat =
      (r01.toNat + a0.toNat * b1.toNat + a1.toNat * b0.toNat) % 251 := by
    rw [fpAdd_exact _ _ (hlt_add _ _ hr01 l01) l10, fpAdd_exact _ _ hr01 l01, h01, h10]
    simp only [Nat.add_mod, Nat.mod_mod]
  have hz02 : (fpAdd (fpAdd r02 (fpMul a0 b2)) (fpMul a2 b0)).toNat =
      (r02.toNat + a0.toNat * b2.toNat + a2.toNat * b0.toNat) % 251 := by
    rw [fpAdd_exact _ _ (hlt_add _ _ hr02 l02) l20, fpAdd_exact _ _ hr02 l02, h02, h20]
    simp only [Nat.add_mod, Nat.mod_mod]
  have hz12 : (fpAdd (fpAdd r12 (fpMul a1 b2)) (fpMul a2 b1)).toNat =
      (r12.toNat + a1.toNat * b2.toNat + a2.toNat * b1.toNat) % 251 := by
    rw [fpAdd_exact _ _ (hlt_add _ _ hr12 l12) l21, fpAdd_exact _ _ hr12 l12, h12, h21]
    simp only [Nat.add_mod, Nat.mod_mod]
  have lz01 : (fpAdd (fpAdd r01 (fpMul a0 b1)) (fpMul a1 b0)).toNat < 251 := by rw [hz01]; exact Nat.mod_lt _ (by omega)
  have lz02 : (fpAdd (fpAdd r02 (fpMul a0 b2)) (fpMul a2 b0)).toNat < 251 := by rw [hz02]; exact Nat.mod_lt _ (by omega)
  have lz12 : (fpAdd (fpAdd r12 (fpMul a1 b2)) (fpMul a2 b1)).toNat < 251 := by rw [hz12]; exact Nat.mod_lt _ (by omega)
  rw [fpSub_exact _ _ (hlt_sub _ _ l00 hr01) hr02, fpSub_exact _ _ l00 hr01,
      fpSub_exact _ _ (hlt_add _ _ l11 lz01) hr12, fpAdd_exact _ _ l11 lz01,
      fpAdd_exact _ _ (hlt_add _ _ l22 lz02) lz12, fpAdd_exact _ _ l22 lz02,
      h00, h11, h22, hz01, hz02, hz12]
  exact isw3_mod251_alg a0.toNat a1.toNat a2.toNat b0.toNat b1.toNat b2.toNat r01.toNat r02.toNat r12.toNat hr01 hr02 hr12

private theorem bool_xor_cancel_3 (p0 p1 p2 d01 d02 d12 r01 r02 r12 : Bool) :
    xor (xor (xor (xor p0 r01) r02) (xor (xor p1 (xor r01 d01)) r12))
        (xor (xor p2 (xor r02 d02)) (xor r12 d12)) =
    xor (xor (xor p0 p1) p2) (xor (xor d01 d02) d12) := by
  have hswap4 : ∀ a b c d : Bool, xor (xor a b) (xor c d) = xor (xor a c) (xor b d) := by
    intro a b c d; cases a <;> cases b <;> cases c <;> cases d <;> rfl
  have hcancel4 : ∀ a b c r : Bool, xor (xor a r) (xor b (xor r c)) = xor (xor a b) c := by
    intro a b c r; cases a <;> cases b <;> cases c <;> cases r <;> rfl
  have hcancel3 : ∀ a b r : Bool, xor (xor a r) (xor r b) = xor a b := by
    intro a b r; cases a <;> cases b <;> cases r <;> rfl
  have hfinish : ∀ x y z w u r : Bool,
      xor (xor (xor x y) (xor z (xor r w))) (xor r u) = xor (xor x z) (xor (xor y w) u) := by
    intro x y z w u r
    cases x <;> cases y <;> cases z <;> cases w <;> cases u <;> cases r <;> rfl
  rw [hswap4 (xor p0 r01) r02 (xor p1 (xor r01 d01)) r12,
      hcancel4 p0 p1 d01 r01,
      hswap4 (xor (xor p0 p1) d01) (xor r02 r12) (xor p2 (xor r02 d02)) (xor r12 d12),
      hcancel3 r02 d12 r12,
      hfinish (xor p0 p1) d01 p2 d02 d12 r02]

private theorem bool_secAnd3_exact
    (a0 a1 a2 b0 b1 b2 r01 r02 r12 : Bool) :
    let z01 := xor (xor r01 (a0 && b1)) (a1 && b0)
    let z02 := xor (xor r02 (a0 && b2)) (a2 && b0)
    let z12 := xor (xor r12 (a1 && b2)) (a2 && b1)
    let c0 := xor (xor (a0 && b0) r01) r02
    let c1 := xor (xor (a1 && b1) z01) r12
    let c2 := xor (xor (a2 && b2) z02) z12
    xor (xor c0 c1) c2 = ((xor (xor a0 a1) a2) && (xor (xor b0 b1) b2)) := by
  dsimp only
  have ha : ∀ x y z : Bool, xor (xor x y) z = xor x (xor y z) := Bool.xor_assoc
  rw [ha r01 (a0 && b1) (a1 && b0), ha r02 (a0 && b2) (a2 && b0), ha r12 (a1 && b2) (a2 && b1)]
  rw [bool_xor_cancel_3]
  cases a0 <;> cases a1 <;> cases a2 <;> cases b0 <;> cases b1 <;> cases b2 <;> rfl

theorem secAnd3U64_exact (a0 a1 a2 b0 b1 b2 r01 r02 r12 : UInt64) :
    let out := secAnd3U64 a0 a1 a2 b0 b1 b2 r01 r02 r12
    (out.1 ^^^ out.2.1 ^^^ out.2.2) = ((a0 ^^^ a1 ^^^ a2) &&& (b0 ^^^ b1 ^^^ b2)) := by
  unfold secAnd3U64
  dsimp only
  apply UInt64.eq_of_toBitVec_eq
  apply BitVec.eq_of_getElem_eq
  intro i hi
  simp only [UInt64.toBitVec_xor, UInt64.toBitVec_and, BitVec.getElem_xor, BitVec.getElem_and]
  exact bool_secAnd3_exact
    a0.toBitVec[i] a1.toBitVec[i] a2.toBitVec[i]
    b0.toBitVec[i] b1.toBitVec[i] b2.toBitVec[i]
    r01.toBitVec[i] r02.toBitVec[i] r12.toBitVec[i]

theorem a2b3ShareAdd5_exact (a0 a1 a2 : UInt8)
    (h0 : a0.toNat < 251) (h1 : a1.toNat < 251) (h2 : a2.toNat < 251) :
    (a2b3ShareAdd5 a0 a1 a2).toNat = (a0.toNat + a1.toNat + a2.toNat) % 251 := by
  have hstep : ∀ s : UInt16, s.toNat < 501 →
      (if s + 5 >= 256 then (s + 5) &&& 255 else s).toNat = s.toNat % 251 := by
    intro s hs
    have hs5 : (s + 5).toNat = s.toNat + 5 := by
      rw [UInt16.toNat_add]; change (s.toNat + 5) % 65536 = s.toNat + 5; omega
    have h256 : (256 : UInt16).toNat = 256 := rfl
    split
    · rename_i hge
      have hge_nat : 256 ≤ s.toNat + 5 := by
        have := UInt16.le_iff_toNat_le.mp hge; rw [h256, hs5] at this; exact this
      have hand : ((s + 5) &&& (255 : UInt16)).toNat = (s + 5).toNat % 256 := by
        have hmod : ((s + 5) &&& (255 : UInt16)).toNat = (s + 5).toNat &&& 255 := by
          simp [UInt16.toNat_and]
        rw [hmod]
        have : (255 : Nat) = 2 ^ 8 - 1 := rfl
        rw [this, Nat.and_two_pow_sub_one_eq_mod]
      rw [hand, hs5]; omega
    · rename_i hlt
      have hlt_nat : s.toNat + 5 < 256 := by
        have hnot : ¬ ((256 : UInt16) ≤ s + 5) := hlt
        rw [UInt16.le_iff_toNat_le, h256, hs5] at hnot; omega
      omega
  unfold a2b3ShareAdd5
  dsimp only
  have h01_val : (a0.toUInt16 + a1.toUInt16).toNat = a0.toNat + a1.toNat := by
    rw [UInt16.toNat_add, UInt8.toNat_toUInt16, UInt8.toNat_toUInt16]
    exact Nat.mod_eq_of_lt (by omega)
  have hy01 : (if a0.toUInt16 + a1.toUInt16 + 5 >= 256
      then a0.toUInt16 + a1.toUInt16 + 5 &&& 255
      else a0.toUInt16 + a1.toUInt16).toNat = (a0.toNat + a1.toNat) % 251 := by
    rw [hstep (a0.toUInt16 + a1.toUInt16) (by omega), h01_val]
  let y01 : UInt16 := if a0.toUInt16 + a1.toUInt16 + 5 >= 256
      then a0.toUInt16 + a1.toUInt16 + 5 &&& 255
      else a0.toUInt16 + a1.toUInt16
  have hy01_lt : y01.toNat < 251 := by rw [hy01]; exact Nat.mod_lt _ (by omega)
  have h012_val : (y01 + a2.toUInt16).toNat = (a0.toNat + a1.toNat) % 251 + a2.toNat := by
    rw [UInt16.toNat_add, UInt8.toNat_toUInt16, hy01]
    exact Nat.mod_eq_of_lt (by omega)
  change (if y01 + a2.toUInt16 + 5 >= 256
      then y01 + a2.toUInt16 + 5 &&& 255
      else y01 + a2.toUInt16).toUInt8.toNat = (a0.toNat + a1.toNat + a2.toNat) % 251
  rw [UInt16.toNat_toUInt8, hstep (y01 + a2.toUInt16) (by omega), h012_val, Nat.mod_add_mod]
  exact Nat.mod_eq_of_lt (by have := Nat.mod_lt (a0.toNat + a1.toNat + a2.toNat) (by omega : 0 < 251); omega)
"#);
