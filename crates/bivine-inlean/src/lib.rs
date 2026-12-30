//! Compile-time Lean 4 verified Rust primitives via `inlean::lean!` for BiVine-KEM over
//! `GF(2^8)`.
//!
//! During `cargo build`, the real Lean 4.36.0 kernel checks every theorem below (rejecting
//! any failing proof, `sorry`, custom axiom, or `native_decide` as a Rust compile error),
//! and translates the `@[export ...]` functions directly into plain safe Rust.
//!
//! Keeping `bivine-inlean` as a companion verification crate keeps the core `#![no_std]`
//! `bivine-kem` crate free of external dependencies. Each exported function is a Lean model of
//! a `bivine-kem` function; `tests/equivalence.rs` runs both on the same inputs (exhaustively
//! over all byte pairs where that is cheap, randomized otherwise) and `tests/gf256.rs` checks
//! the field kernels against an independent long-division reference. 27 verified functions:
//!
//! * this module (5): byte select `Fp::ct_select`, the masks `Fp::ct_is_zero_mask` /
//!   `Fp::ct_is_nonzero_mask`, the structural part of `Params::validate` (`K <= 254`) and the
//!   3-share Boolean AND `baremetal::sec_and3_u64_nostd`;
//! * [`gf256`] (12): the `GF(2^8)` (AES polynomial `0x11B`) arithmetic of `field` and `simd`:
//!   `clmul8`, `reduce15`, `Fp::mul`, `Fp::inv`, `xtime`, addition, `ct_row_elim` / `axpy`,
//!   `dot_fp`, the 3-share ISW multiplication / refresh / inverse-and-nonzero chain, and the
//!   nonzero sampler `ct_nonzero_fp_from_u64`, each proved equal to the specification;
//! * [`gf256_gauss_jordan`] (6): the constant-time kernels of `decaps_core` and `linalg`:
//!   `ct_right_nullspace` (`Matrix::ct_right_nullspace_fixed`), `ct_solve_colmajor` and
//!   `ct_solve_unique` (`Matrix::ct_solve_unique`) with soundness and completeness theorems, the
//!   Step-1 projection `Y = (S_L^T C_top + C_bot) [S_R; I]`, the fault-checked FO decision
//!   `fo_decide` / `fo_output`, and a decapsulation composition theorem;
//! * [`decaps_refinement`] (4): field-independent decapsulation steps: constant-time slice
//!   comparison and selection, and the keyed poisoning and 3-share output selection of the
//!   masked decapsulation.

#![allow(clippy::too_many_arguments)]

pub mod decaps_refinement;
pub mod gf256;
pub mod gf256_gauss_jordan;
pub use decaps_refinement::{
    ct_decaps_masked3_select_ss_verified, ct_eq_slice_verified, ct_select_slice_verified,
    keyed_poison3_verified,
};
pub use gf256::{
    gf_add_verified, gf_clmul8_verified, gf_dot_slice_verified, gf_inv_verified,
    gf_isw_inv_and_nz3_verified, gf_isw_mul3_verified, gf_isw_refresh3_verified, gf_mul_verified,
    gf_nonzero_from_u64_verified, gf_reduce15_verified, gf_row_elim_verified, gf_xtime_verified,
};
pub use gf256_gauss_jordan::{
    ct_project_y_verified, fo_decide_verified, fo_output_verified,
    gf_ct_right_nullspace_fixed_verified, gf_ct_solve_colmajor_verified,
    gf_ct_solve_unique_verified,
};

inlean::lean!(r#"
-- ============================================================================
-- Constant-time masks, selection, parameter guard, Boolean 3-share AND
-- ============================================================================
/-- Constant-time branchless byte select matching `bivine_kem::field::Fp::ct_select`. -/
@[export ct_select_verified]
def ctSelect (a b mask : UInt8) : UInt8 :=
  (a &&& mask) ||| (b &&& (~~~mask))

/-- Constant-time zero mask (`0xFF` iff `x == 0`) matching `bivine_kem::field::Fp::ct_is_zero_mask`:
    `((x as u16 - 1) >> 8) as u8`. -/
@[export ct_zero_mask_verified]
def ctZeroMask (x : UInt8) : UInt8 :=
  ((x.toUInt16 - 1) >>> 8).toUInt8

/-- Constant-time nonzero mask (`0xFF` iff `x != 0`, `0x00` iff `x == 0`)
    matching `bivine_kem::field::Fp::ct_is_nonzero_mask`. -/
@[export ct_nonzero_mask_verified]
def ctNonzeroMask (x : UInt8) : UInt8 :=
  let v : UInt16 := x.toUInt16
  let isZero : UInt8 := ((v - 1) >>> 8).toUInt8
  ~~~isZero

/-- Structural part of `bivine_kem::params::Params::validate` (`t = kernel_vecs_for_solve() = 3`;
    `K <= 254` for the one-byte row labels of `ct_solve_colmajor`). The `usize` overflow guards
    that follow it in Rust cannot fail for parameters that pass these bounds on 64-bit targets. -/
@[export params_validate_verified]
def paramsValidate (o n k r_e : UInt64) : Bool :=
  (o >= 1) && (n > o) && (k >= 1) && (r_e >= 1) && (r_e < o) && (o <= 1024) && (r_e + 3 <= o) && (n - o >= 4) && (k <= n - o) && (n <= 4096) && (k <= 254)

/-- 2nd-order (3-share, 2-SNI) ISW Boolean AND on `UInt64`
    matching `bivine_kem::baremetal::sec_and3_u64_nostd` (= `masked::sec_and3_u64` with the masks
    drawn in the order `r01, r02, r12`). -/
@[export sec_and3_u64_verified]
def secAnd3U64 (a0 a1 a2 b0 b1 b2 r01 r02 r12 : UInt64) : UInt64 × UInt64 × UInt64 :=
  let z01 := (r01 ^^^ (a0 &&& b1)) ^^^ (a1 &&& b0)
  let z02 := (r02 ^^^ (a0 &&& b2)) ^^^ (a2 &&& b0)
  let z12 := (r12 ^^^ (a1 &&& b2)) ^^^ (a2 &&& b1)
  let c0 := ((a0 &&& b0) ^^^ r01) ^^^ r02
  let c1 := ((a1 &&& b1) ^^^ z01) ^^^ r12
  let c2 := ((a2 &&& b2) ^^^ z02) ^^^ z12
  (c0, c1, c2)

-- ============================================================================
-- Machine-checked proofs (Lean 4.36.0 kernel)
-- ============================================================================

theorem ctSelect_true (a b : UInt8) : ctSelect a b 0xFF = a := by
  grind [ctSelect]

theorem ctSelect_false (a b : UInt8) : ctSelect a b 0x00 = b := by
  grind [ctSelect]

theorem ctZeroMask_exact : ∀ x : UInt8, ctZeroMask x = if x = 0 then 255 else 0 := by
  decide

theorem ctNonzeroMask_eq_not_zero : ∀ x : UInt8, ctNonzeroMask x = ~~~(ctZeroMask x) := by
  decide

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

theorem paramsValidate_sound (o n k r_e : UInt64)
    (h : paramsValidate o n k r_e = true) :
    o.toNat < n.toNat ∧ r_e.toNat + 3 ≤ o.toNat ∧ 4 ≤ n.toNat - o.toNat ∧ 1 ≤ k.toNat ∧
    k.toNat ≤ n.toNat - o.toNat ∧ k.toNat ≤ 254 := by
  grind [paramsValidate]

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
"#);
