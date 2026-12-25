//! Full End-to-End First-Order DPA-Masked & 4-Layer DFA-Hardened Decapsulation
//! (`MaskedSecretKey`, `decaps_masked`, `decaps_masked_dfa`, `decaps_masked_os`).
//!
//! Avenue 5C showed that leaking even a single vector of `O_L` (or `O_R`) recovers the entire
//! secret key via linear algebra, and Pass-2 adversarial review identified two CHES-grade
//! chosen-ciphertext DPA attacks against partial masking:
//!   - Active chosen-ciphertext Rank-Drop DPA Oracle on unmasked `y_blind` (`C = [U_{o-1}|u_o] V_a^T`),
//!   - Active chosen-ciphertext unblinded kernel-vector leak (`w = Q_Y * wb` on `C = e_i e_k^T`).
//!
//! This module defeats BOTH passive and active chosen-ciphertext **first-order power/EM DPA**
//! AND **Differential Fault Analysis (DFA / laser glitch / instruction skip / RAM bit-flip)**
//! across the ENTIRE decapsulation pipeline — NEVER reconstructing `S_L`, `S_R`, `T_L`, `T_R`,
//! `Y`, `Y_blind`, `rank(Y)`, `has_ker`, `w`, `z`, `O_R * w`, `O_L * z`, `M_i x`, or `r`
//! in plaintext:
//!
//!   **End-to-End First-Order DPA Defenses:**
//!   1. **2-Share Additive Masking over F_251:** Stores `S_L = S_L^(0) + S_L^(1)`,
//!      `S_R = S_R^(0) + S_R^(1)`, additively shared MAC tags `T_L = T_L^(0) + T_L^(1)`,
//!      `T_R = T_R^(0) + T_R^(1)`, and Boolean-split `s_rej = s_rej^(0) ^ s_rej^(1)`
//!      (never recombined — fed directly into `MaskedShake256("BipOV2-REJ")`).
//!   2. **ISW 2-Share Projection & Full-Coverage `GL_o x GL_o` Blinding (`by0, by1`):**
//!      Computes `(by0, by1)` with `by0 + by1 == P_Y * O_L^T C O_R * Q_Y` via ISW 2-share
//!      multiply and unbiased full-coverage `LDU * UDL` matrices `P_Y, Q_Y in GL_o(F_251)` —
//!      **never recombining `y_blind`**.
//!   3. **Full 2-Share ISW Masked Gauss–Jordan RREF (`ct_masked_right_nullspace_fixed`):**
//!      Computes right/left nullspace shares `(ns0, ns1)` and masked `has_ker = (hk0, hk1) ∈ {0,1}`
//!      entirely in 2-share arithmetic over F_251 using Rivain–Prouff refresh-before-multiply
//!      Fermat chains (`a^249` inverse, `a^250 ∈ {0,1}` nonzero bit) and SIMD-accelerated ISW
//!      row updates (`Lean Theorem 43`), completely closing the chosen-ciphertext Rank-Drop Oracle.
//!   4. **2-Share Masked Unblinding & ISW Kernel Lifting:** Unblinds `(wb0, wb1)` separately
//!      via `Q_Y` (never forming plaintext `w` or `z`) and lifts via ISW matvec directly into
//!      uniform 2-share `(x0, x1)` and `(y0, y1)`.
//!   5. **2-Share Assembly + Consistent Dummy Projection + 2-Share-RHS Solve + Full Masked FO Pass 2 (Attack-41 Patch):**
//!      Assembles `(A_r0, A_r1)` and `(rhs_r0, rhs_r1)` separately, projects by fresh secret
//!      `Pi in F_251^{(K+28) x (3n)}`, blends with a **consistent** random dummy system
//!      `(D_A, D_A * r_dummy)` in 2-share ISW form (`Lean Theorem 44`), solves via
//!      `Matrix::ct_solve_masked_rhs` (never recombining `b_eff` or leaking `solve_ok` consistency!),
//!      computes Pass-2 `sum r_hat_k M_k` in 2 additive shares, runs 64-way bitsliced mod-251 A2B,
//!      1st-order Boolean-masked `Keccak-f[1600]` (`MaskedShake256("BipOV2-E")`), Goubin+Kogge-Stone
//!      `b2a_u64_mod251`, ISW `U' V'^T - E_hat`, bitsliced masked zero+poison check, and
//!      `MaskedShake256("BipOV2-SS")` + masked dual `SecMux_32` — **never unmasking `r_hat`,
//!      `solve_ok`, `U'`, `V'`, `E'`, `fo_ok`, `ok1/ok2`, `poison`, or `ss_ok`**!
//!
//!   **4-Layer DFA Defenses:**
//!   6. **Layer 1 — Dense Full-Rank Shared Homomorphic Share-MAC (`L_4 * U_4`):** 4 dense
//!      full-rank rows `A_L, A_R` committed by `mac_a_commit` + rank-4 checked on load +
//!      shared tags `T_L^(0..1), T_R^(0..1)` verified via `(A S^(0) - T^(0)) + (A S^(1) - T^(1)) == 0`.
//!   7. **Layer 2 — Zero-Syndrome 2-Share ISW Masked Freivalds Check (4 rounds):** Verifies
//!      `(u^T by0 v - p0) + (u^T by1 v - p1) == 0` without reconstructing `y_blind`, `lhs`,
//!      `u_hat ∈ O_L`, or `v_hat ∈ O_R` (`Lean Theorem 41`).
//!   8. **Layer 3 — Infective FO Finalization + Dual Complementary `u8`-Mask Selection.**
//!   9. **Layer 4 — Per-Call Share Refreshing & Complete Volatile Scrubbing.**

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::field::{
    Fp, SharedSecret, ZeroizingBytes, ct_eq_bytes, ct_nonzero_fp_from_u64, zeroize_bytes,
    zeroize_fp, zeroize_u32, zeroize_u64,
};
#[cfg(feature = "parallel")]
use crate::kem::{chunk_4aligned, effective_threads};
#[cfg(feature = "std")]
use crate::kem::keygen;
use crate::kem::{
    Ciphertext, ExpandedPublicKey, PublicKey, SecretKey, compute_four_linear_combinations,
    expand_public_blocks, expand_public_blocks_x4,
};
use crate::linalg::Matrix;
use crate::params::Params;
#[cfg(feature = "std")]
use crate::rng::{RngError, os_random_32};
use crate::simd::{axpy_u32, ct_row_elim, dot_fp};
use crate::xof::{Shake256, Shake256x2, shake256_32};

/// Number of independent homomorphic linear MAC rows and Freivalds verification rounds.
/// Over F_251, `k = 4` yields false-negative fault-escape probability `<= 251^{-4} < 2^{-31.8}`.
pub const DFA_CHECK_ROUNDS: usize = 4;

/// Extra rows in the secret random linear-system projection `Pi in F_251^{(K + 28) x (3n)}`.
/// Probability of rank loss is `< 251^{-29} < 2^{-231}` (strictly smaller than KEM DFR).
const PROJ_EXTRA_ROWS: usize = 28;

/// Explicit error returned by `decaps_masked_dfa` / `decaps_masked_os` if a hardware glitch,
/// RAM bit-flip, instruction skip, or OS CSPRNG failure is detected.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FaultError {
    /// Persistent or transient corruption detected in secret shares or MAC matrices
    /// by the homomorphic linear share-MAC.
    ShareIntegrityFault,
    /// Computation glitch detected in ISW projection or `GL_o x GL_o` blinding by the
    /// 2-share masked Freivalds check.
    ProjectionFault,
    /// Control-flow / selection glitch detected in redundant dual FO finalization.
    FinalizationFault,
    /// Operating system CSPRNG failed to supply fresh masking/blinding entropy.
    RngFailure,
}

/// High-throughput buffered constant-time F_251 mask PRNG backed by 2-way hardware SHA3
/// (`Shake256x2`), squeezing 64-bit words reduced mod 251 (`TV < 2^{-56}` per mask, zero branches).
/// Automatically zeroizes all buffers on `Drop`.
struct MaskRng {
    x2: Shake256x2,
    buf: [u8; 512],
    pos: usize,
}

impl MaskRng {
    fn new(params_id: u8, fresh_entropy: &[u8; 32]) -> Self {
        let mut in0 = [0u8; 49];
        let mut in1 = [0u8; 49];
        in0[..15].copy_from_slice(b"BipOV-ISW-MASK0");
        in0[15] = params_id;
        in0[16..48].copy_from_slice(fresh_entropy);
        in0[48] = 0;

        in1[..15].copy_from_slice(b"BipOV-ISW-MASK1");
        in1[15] = params_id;
        in1[16..48].copy_from_slice(fresh_entropy);
        in1[48] = 1;

        let x2 = Shake256x2::new_absorbed_short(&in0, &in1);
        zeroize_bytes(&mut in0);
        zeroize_bytes(&mut in1);
        Self {
            x2,
            buf: [0u8; 512],
            pos: 512,
        }
    }

    #[inline]
    fn refill(&mut self) {
        let (lo, hi) = self.buf.split_at_mut(256);
        self.x2.squeeze_both(lo, hi);
        self.pos = 0;
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        if self.pos + 8 > self.buf.len() {
            self.refill();
        }
        let w = u64::from_le_bytes([
            self.buf[self.pos],
            self.buf[self.pos + 1],
            self.buf[self.pos + 2],
            self.buf[self.pos + 3],
            self.buf[self.pos + 4],
            self.buf[self.pos + 5],
            self.buf[self.pos + 6],
            self.buf[self.pos + 7],
        ]);
        self.pos += 8;
        w
    }

    #[inline]
    fn next_fp(&mut self) -> Fp {
        let w = self.next_u64();
        Fp::from_u64(w)
    }

    #[inline]
    fn fill_fp(&mut self, out: &mut [Fp]) {
        for slot in out.iter_mut() {
            *slot = self.next_fp();
        }
    }
}

impl Drop for MaskRng {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.buf);
    }
}

// ============================================================================
// First-Order Probing-Secure Boolean Masking, Mod-251 A2B/B2A & Masked SHAKE256
// ============================================================================

/// Compiler barrier for `u64` Boolean shares.
#[inline(never)]
fn share_barrier_u64(x: u64) -> u64 {
    core::hint::black_box(x)
}

/// Compiler barrier for `u8` Boolean shares.
#[inline(never)]
fn share_barrier_u8(x: u8) -> u8 {
    core::hint::black_box(x)
}

/// First-order probing-secure ISW 2-share Boolean AND on `u64` (`z0 ^ z1 == (a0 ^ a1) & (b0 ^ b1)`).
#[inline]
fn sec_and_u64(a0: u64, a1: u64, b0: u64, b1: u64, r: u64) -> (u64, u64) {
    let t0 = share_barrier_u64((a0 & b0) ^ r);
    let z0 = share_barrier_u64(t0 ^ (a0 & b1));
    let t1 = share_barrier_u64((a1 & b1) ^ r);
    let z1 = share_barrier_u64(t1 ^ (a1 & b0));
    (z0, z1)
}

/// First-order probing-secure ISW 2-share Boolean OR on `u64` (`!((!a) & (!b))`).
#[inline]
fn sec_or_u64(a0: u64, a1: u64, b0: u64, b1: u64, r: u64) -> (u64, u64) {
    let (p0, p1) = sec_and_u64(!a0, a1, !b0, b1, r);
    (share_barrier_u64(!p0), share_barrier_u64(p1))
}

/// First-order probing-secure 2-share Boolean MUX on `u64`:
/// selects `(a0, a1)` where `(sel0 ^ sel1) == 1`, else `(b0, b1)`.
#[inline]
fn sec_mux_u64(
    sel0: u64,
    sel1: u64,
    a0: u64,
    a1: u64,
    b0: u64,
    b1: u64,
    rng: &mut MaskRng,
) -> (u64, u64) {
    let d0 = share_barrier_u64(a0 ^ b0);
    let d1 = share_barrier_u64(a1 ^ b1);
    let (p0, p1) = sec_and_u64(sel0, sel1, d0, d1, rng.next_u64());
    (share_barrier_u64(b0 ^ p0), share_barrier_u64(b1 ^ p1))
}

/// First-order probing-secure 2-share Boolean MUX on byte slices:
/// `(sel0 ^ sel1)` MUST be `0xFF` (select `a`) or `0x00` (select `b`).
fn sec_mux_bytes(
    sel0: u8,
    sel1: u8,
    a0: &[u8],
    a1: &[u8],
    b0: &[u8],
    b1: &[u8],
    rng: &mut MaskRng,
) -> (Vec<u8>, Vec<u8>) {
    let len = a0.len();
    assert_eq!(len, a1.len());
    assert_eq!(len, b0.len());
    assert_eq!(len, b1.len());
    let s0 = u64::from_le_bytes([sel0; 8]);
    let s1 = u64::from_le_bytes([sel1; 8]);
    let mut out0 = vec![0u8; len];
    let mut out1 = vec![0u8; len];
    let mut i = 0;
    while i < len {
        let take = core::cmp::min(8, len - i);
        let mut ba0 = [0u8; 8];
        let mut ba1 = [0u8; 8];
        let mut bb0 = [0u8; 8];
        let mut bb1 = [0u8; 8];
        ba0[..take].copy_from_slice(&a0[i..i + take]);
        ba1[..take].copy_from_slice(&a1[i..i + take]);
        bb0[..take].copy_from_slice(&b0[i..i + take]);
        bb1[..take].copy_from_slice(&b1[i..i + take]);
        let (r0, r1) = sec_mux_u64(
            s0,
            s1,
            u64::from_le_bytes(ba0),
            u64::from_le_bytes(ba1),
            u64::from_le_bytes(bb0),
            u64::from_le_bytes(bb1),
            rng,
        );
        out0[i..i + take].copy_from_slice(&r0.to_le_bytes()[..take]);
        out1[i..i + take].copy_from_slice(&r1.to_le_bytes()[..take]);
        i += take;
    }
    (out0, out1)
}

/// First-order probing-secure 2-share Boolean MUX on fixed 32-byte arrays.
fn sec_mux_32(
    sel0: u8,
    sel1: u8,
    a0: &[u8; 32],
    a1: &[u8; 32],
    b0: &[u8; 32],
    b1: &[u8; 32],
    rng: &mut MaskRng,
) -> ([u8; 32], [u8; 32]) {
    let s0 = u64::from_le_bytes([sel0; 8]);
    let s1 = u64::from_le_bytes([sel1; 8]);
    let mut out0 = [0u8; 32];
    let mut out1 = [0u8; 32];
    for w in 0..4 {
        let off = w * 8;
        let va0 = u64::from_le_bytes(a0[off..off + 8].try_into().unwrap());
        let va1 = u64::from_le_bytes(a1[off..off + 8].try_into().unwrap());
        let vb0 = u64::from_le_bytes(b0[off..off + 8].try_into().unwrap());
        let vb1 = u64::from_le_bytes(b1[off..off + 8].try_into().unwrap());
        let (r0, r1) = sec_mux_u64(s0, s1, va0, va1, vb0, vb1, rng);
        out0[off..off + 8].copy_from_slice(&r0.to_le_bytes());
        out1[off..off + 8].copy_from_slice(&r1.to_le_bytes());
    }
    (out0, out1)
}

/// 64-way bitsliced exact mod-251 Arithmetic-to-Boolean conversion (`a2b_fp251_x64`):
/// given up to 64 pairs `(s0[j], s1[j]) ∈ F_251 × F_251`, returns 8 bit-planes
/// `(out0[0..8], out1[0..8])` whose `j`-th bit equals `(s0[j] + s1[j]).value()` (mod 251).
///
/// Uses 9-bit ripple-carry `SecAdd(s0, s1)` followed by `+5` (`256 - 251 = 5`) and masked MUX
/// on bit 8 (`s0 + s1 >= 251`). Every intermediate is 1st-order probing secure.
fn a2b_fp251_x64_planes(
    s0: &[Fp],
    s1: &[Fp],
    rng: &mut MaskRng,
) -> ([u64; 8], [u64; 8]) {
    let count = s0.len();
    debug_assert!(count <= 64 && count == s1.len());

    // Pack share 0 and share 1 separately into 8 bit-planes, then re-mask into Boolean shares
    let mut u0 = [0u64; 8];
    let mut u1 = [0u64; 8];
    let mut v0 = [0u64; 8];
    let mut v1 = [0u64; 8];

    for (j, &x) in s0.iter().enumerate() {
        let val = x.value() as u64;
        for b in 0..8 {
            u0[b] |= ((val >> b) & 1) << j;
        }
    }
    for b in 0..8 {
        let m = rng.next_u64();
        u0[b] = share_barrier_u64(u0[b] ^ m);
        u1[b] = share_barrier_u64(m);
    }
    for (j, &y) in s1.iter().enumerate() {
        let val = y.value() as u64;
        for b in 0..8 {
            v1[b] |= ((val >> b) & 1) << j;
        }
    }
    for b in 0..8 {
        let m = rng.next_u64();
        v0[b] = share_barrier_u64(m);
        v1[b] = share_barrier_u64(v1[b] ^ m);
    }

    // 1) 8-bit + 8-bit -> 9-bit SecAdd: sum = s0 + s1 ∈ [0, 500]
    let mut sum0 = [0u64; 9];
    let mut sum1 = [0u64; 9];
    let mut c0 = 0u64;
    let mut c1 = 0u64;
    for b in 0..8 {
        let p0 = share_barrier_u64(u0[b] ^ v0[b]);
        let p1 = share_barrier_u64(u1[b] ^ v1[b]);
        sum0[b] = share_barrier_u64(p0 ^ c0);
        sum1[b] = share_barrier_u64(p1 ^ c1);
        let (g0, g1) = sec_and_u64(u0[b], u1[b], v0[b], v1[b], rng.next_u64());
        if b == 0 {
            c0 = g0;
            c1 = g1;
        } else {
            let (pc0, pc1) = sec_and_u64(p0, p1, c0, c1, rng.next_u64());
            c0 = share_barrier_u64(g0 ^ pc0);
            c1 = share_barrier_u64(g1 ^ pc1);
        }
    }
    sum0[8] = c0;
    sum1[8] = c1;

    // 2) Add public constant 5 (0b0000_0101): t = sum + 5 ∈ [5, 505]
    //    Bit 8 of (sum + 5) is 1 iff sum >= 251 (and sum[8] and carry_out_7 are mutually exclusive!).
    let mut t0 = [0u64; 8];
    let mut t1 = [0u64; 8];
    // bit 0: +1
    t0[0] = share_barrier_u64(!sum0[0]);
    t1[0] = share_barrier_u64(sum1[0]);
    let mut k0 = sum0[0];
    let mut k1 = sum1[0];
    // bit 1: +0 + k
    t0[1] = share_barrier_u64(sum0[1] ^ k0);
    t1[1] = share_barrier_u64(sum1[1] ^ k1);
    (k0, k1) = sec_and_u64(sum0[1], sum1[1], k0, k1, rng.next_u64());
    // bit 2: +1 + k -> sum_bit = !(sum[2] ^ k), carry = sum[2] | k
    t0[2] = share_barrier_u64(!(sum0[2] ^ k0));
    t1[2] = share_barrier_u64(sum1[2] ^ k1);
    (k0, k1) = sec_or_u64(sum0[2], sum1[2], k0, k1, rng.next_u64());
    // bits 3..7: +0 + k
    for b in 3..8 {
        t0[b] = share_barrier_u64(sum0[b] ^ k0);
        t1[b] = share_barrier_u64(sum1[b] ^ k1);
        (k0, k1) = sec_and_u64(sum0[b], sum1[b], k0, k1, rng.next_u64());
    }
    let ge0 = share_barrier_u64(sum0[8] ^ k0);
    let ge1 = share_barrier_u64(sum1[8] ^ k1);

    // 3) Masked MUX: out = ge ? t : sum_lo
    let mut out0 = [0u64; 8];
    let mut out1 = [0u64; 8];
    for b in 0..8 {
        let (r0, r1) = sec_mux_u64(ge0, ge1, t0[b], t1[b], sum0[b], sum1[b], rng);
        out0[b] = r0;
        out1[b] = r1;
    }
    (out0, out1)
}

/// Convert a slice of 2-share additive F_251 elements `(s0, s1)` into exact 2-share Boolean
/// byte shares `(b0, b1)` with `b0[i] ^ b1[i] == (s0[i] + s1[i]).value()`.
fn a2b_fp251_slice(s0: &[Fp], s1: &[Fp], rng: &mut MaskRng) -> (Vec<u8>, Vec<u8>) {
    let len = s0.len();
    assert_eq!(len, s1.len());
    let mut out0 = vec![0u8; len];
    let mut out1 = vec![0u8; len];
    let mut idx = 0;
    while idx < len {
        let take = core::cmp::min(64, len - idx);
        let (p0, p1) = a2b_fp251_x64_planes(&s0[idx..idx + take], &s1[idx..idx + take], rng);
        for j in 0..take {
            let mut v0 = 0u8;
            for b in 0..8 {
                v0 |= (((p0[b] >> j) & 1) as u8) << b;
            }
            out0[idx + j] = share_barrier_u8(v0);
        }
        for j in 0..take {
            let mut v1 = 0u8;
            for b in 0..8 {
                v1 |= (((p1[b] >> j) & 1) as u8) << b;
            }
            out1[idx + j] = share_barrier_u8(v1);
        }
        idx += take;
    }
    (out0, out1)
}

/// Convert a single 2-share additive F_251 bit `(a0, a1)` (where `a0 + a1 ∈ {0, 1}`) into
/// a 1-bit Boolean share `(b0, b1) ∈ {0, 1}^2` with `b0 ^ b1 == (a0 + a1).value()`.
#[inline]
fn a2b_fp251_bit(a0: Fp, a1: Fp, rng: &mut MaskRng) -> (u8, u8) {
    let (p0, p1) = a2b_fp251_x64_planes(&[a0], &[a1], rng);
    (
        share_barrier_u8((p0[0] & 1) as u8),
        share_barrier_u8((p1[0] & 1) as u8),
    )
}

/// Exact 64-way bitsliced 1st-order masked zero-check (with independent redundant duplicate
/// accumulator closing Attack-69 single-bit `fo_ok` laser-glitch oracles) AND infective 32-byte
/// XOR poison on 2-share additive difference `(d0, d1)` (`d = d0 + d1 mod 251`):
/// - Returns `((is_zero0, is_zero1), (dup_zero0, dup_zero1), (poison0, poison1))` where BOTH
///   `is_zero0 ^ is_zero1` and `dup_zero0 ^ dup_zero1` equal `1` iff ALL `d0[i] + d1[i] == 0`.
#[allow(clippy::type_complexity)]
fn a2b_fp251_zero_and_poison(
    d0: &[Fp],
    d1: &[Fp],
    rng: &mut MaskRng,
) -> ((u8, u8), (u8, u8), ([u8; 32], [u8; 32])) {
    let len = d0.len();
    assert_eq!(len, d1.len());
    let mut any_nz0 = rng.next_u64();
    let mut any_nz1 = any_nz0; // (any_nz0 ^ any_nz1) == 0, freshly masked
    let mut dup_nz0 = rng.next_u64();
    let mut dup_nz1 = dup_nz0; // Independent duplicate accumulator for Attack-69 DFA defense
    let mut poison0 = [0u8; 32];
    let mut poison1 = [0u8; 32];
    for w in 0..4 {
        let m = rng.next_u64().to_le_bytes();
        poison0[w * 8..(w + 1) * 8].copy_from_slice(&m);
        poison1[w * 8..(w + 1) * 8].copy_from_slice(&m);
    }

    let mut idx = 0;
    while idx < len {
        let take = core::cmp::min(64, len - idx);
        let valid_mask: u64 = if take == 64 { u64::MAX } else { (1u64 << take) - 1 };
        let (p0, p1) = a2b_fp251_x64_planes(&d0[idx..idx + take], &d1[idx..idx + take], rng);

        // OR all 8 bit-planes into BOTH independent accumulators (freshly re-masked for duplicate!)
        for b in 0..8 {
            let b0 = share_barrier_u64(p0[b] & valid_mask);
            let b1 = share_barrier_u64(p1[b] & valid_mask);
            (any_nz0, any_nz1) = sec_or_u64(any_nz0, any_nz1, b0, b1, rng.next_u64());
            let rm = rng.next_u64();
            let d_b0 = share_barrier_u64(b0 ^ rm);
            let d_b1 = share_barrier_u64(b1 ^ rm);
            (dup_nz0, dup_nz1) = sec_or_u64(dup_nz0, dup_nz1, d_b0, d_b1, rng.next_u64());
        }

        // Accumulate 2-share Boolean infective poison (32-byte folded XOR of d[i])
        for j in 0..take {
            let mut v0 = 0u8;
            for b in 0..8 {
                v0 |= (((p0[b] >> j) & 1) as u8) << b;
            }
            poison0[(idx + j) & 31] ^= share_barrier_u8(v0);
        }
        for j in 0..take {
            let mut v1 = 0u8;
            for b in 0..8 {
                v1 |= (((p1[b] >> j) & 1) as u8) << b;
            }
            poison1[(idx + j) & 31] ^= share_barrier_u8(v1);
        }
        idx += take;
    }

    // Fold 64 bits of both independent accumulators down to bit 0 via 6 masked OR rounds
    for shift in [32u32, 16, 8, 4, 2, 1] {
        let hi0 = share_barrier_u64(any_nz0 >> shift);
        let hi1 = share_barrier_u64(any_nz1 >> shift);
        (any_nz0, any_nz1) = sec_or_u64(any_nz0, any_nz1, hi0, hi1, rng.next_u64());
        let dhi0 = share_barrier_u64(dup_nz0 >> shift);
        let dhi1 = share_barrier_u64(dup_nz1 >> shift);
        (dup_nz0, dup_nz1) = sec_or_u64(dup_nz0, dup_nz1, dhi0, dhi1, rng.next_u64());
    }
    let nz0 = share_barrier_u8((any_nz0 & 1) as u8);
    let nz1 = share_barrier_u8((any_nz1 & 1) as u8);
    let dnz0 = share_barrier_u8((dup_nz0 & 1) as u8);
    let dnz1 = share_barrier_u8((dup_nz1 & 1) as u8);
    (
        (share_barrier_u8(nz0 ^ 1), share_barrier_u8(nz1)),
        (share_barrier_u8(dnz0 ^ 1), share_barrier_u8(dnz1)),
        (poison0, poison1),
    )
}

/// First-order probing-secure exact Boolean-to-Arithmetic mod-251 conversion (`b2a_u64_mod251`):
/// given 2 Boolean shares `(w0, w1): (u64, u64)`, returns 2 additive shares `(a0, a1) ∈ F_251^2`
/// with `a0 + a1 == Fp::from_u64(w0 ^ w1)` — 100% bit-exact for all `2^64` inputs!
///
/// Construction:
///   1. Goubin (CHES 2001) 7-op 1st-order B2A mod `2^64`: `(a, r)` with `a + r ≡ w (mod 2^64)`.
///   2. 6-round Kogge-Stone masked carry (`SecCarry`): 2-share Boolean `c = 1[a + r >= 2^64]`.
///   3. 1-bit B2A mod 251 of `c` into `(cf0, cf1)`, then subtract `c * (2^64 mod 251 = 69)`.
#[inline]
fn b2a_u64_mod251(w0: u64, w1: u64, rng: &mut MaskRng) -> (Fp, Fp) {
    // 1. Goubin (CHES 2001) B2A mod 2^64: a.wrapping_add(w1) == w0 ^ w1
    let gamma = rng.next_u64();
    let t = share_barrier_u64((w0 ^ gamma).wrapping_sub(gamma) ^ w0);
    let g = share_barrier_u64(gamma ^ w1);
    let a = share_barrier_u64((w0 ^ g).wrapping_sub(g) ^ t);
    let r = share_barrier_u64(w1);

    // 2. 6-round Kogge-Stone masked carry bit c = 1[a + r >= 2^64]
    let ma = rng.next_u64();
    let mr = rng.next_u64();
    let a0 = share_barrier_u64(a ^ ma);
    let a1 = share_barrier_u64(ma);
    let r0 = share_barrier_u64(mr);
    let r1 = share_barrier_u64(r ^ mr);

    let mut p0 = share_barrier_u64(a0 ^ r0);
    let mut p1 = share_barrier_u64(a1 ^ r1);
    let (mut g0, mut g1) = sec_and_u64(a0, a1, r0, r1, rng.next_u64());

    for &d in &[1u32, 2, 4, 8, 16, 32] {
        let gsh0 = share_barrier_u64(g0 << d);
        let gsh1 = share_barrier_u64(g1 << d);
        let (pg0, pg1) = sec_and_u64(p0, p1, gsh0, gsh1, rng.next_u64());
        g0 = share_barrier_u64(g0 ^ pg0);
        g1 = share_barrier_u64(g1 ^ pg1);
        if d < 32 {
            let ref_m = rng.next_u64();
            let psh0 = share_barrier_u64((p0 << d) ^ ref_m);
            let psh1 = share_barrier_u64((p1 << d) ^ ref_m);
            (p0, p1) = sec_and_u64(p0, p1, psh0, psh1, rng.next_u64());
        }
    }
    let c0 = share_barrier_u8(((g0 >> 63) & 1) as u8);
    let c1 = share_barrier_u8(((g1 >> 63) & 1) as u8);

    // 3. 1-bit B2A mod 251: cf0 + cf1 == (c0 ^ c1) mod 251
    let rb = rng.next_fp();
    let c0_fp = Fp::new_checked(c0);
    let m0 = share_barrier_fp(rb + c0_fp);
    let m1 = share_barrier_fp(rb + (Fp::ONE - c0_fp));
    let c1_fp = Fp::new_checked(c1);
    let nc1_fp = Fp::new_checked(1 - c1);
    let pa = share_barrier_fp(nc1_fp * m0);
    let pb = share_barrier_fp(c1_fp * m1);
    let cf1 = share_barrier_fp(pa + pb);
    let cf0 = share_barrier_fp(-rb);

    // 4. Reduce (a, r) mod 251 and subtract c * (2^64 mod 251 = 69), with fresh additive refresh
    const C64_MOD_251: Fp = Fp::new_checked(69);
    let ref_fp = rng.next_fp();
    let out0 = share_barrier_fp(Fp::from_u64(a) - C64_MOD_251 * cf0 + ref_fp);
    let out1 = share_barrier_fp(Fp::from_u64(r) - C64_MOD_251 * cf1 - ref_fp);
    (out0, out1)
}

const KECCAK_RATE_BYTES: usize = 136;
const KECCAK_RATE_WORDS: usize = 17;
const KECCAK_RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808A,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808B,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008A,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000A,
    0x0000_0000_8000_808B,
    0x8000_0000_0000_008B,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800A,
    0x8000_0000_8000_000A,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Linear Keccak-f[1600] layers (Theta + Rho + Pi) applied to a single share.
#[inline(never)]
fn keccak_theta_rho_pi_share(a: &[u64; 25]) -> [u64; 25] {
    let c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
    let c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
    let c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
    let c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
    let c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];

    let d0 = c4 ^ c1.rotate_left(1);
    let d1 = c0 ^ c2.rotate_left(1);
    let d2 = c1 ^ c3.rotate_left(1);
    let d3 = c2 ^ c4.rotate_left(1);
    let d4 = c3 ^ c0.rotate_left(1);

    let mut b = [0u64; 25];
    b[0] = a[0] ^ d0;
    b[10] = (a[1] ^ d1).rotate_left(1);
    b[20] = (a[2] ^ d2).rotate_left(62);
    b[5] = (a[3] ^ d3).rotate_left(28);
    b[15] = (a[4] ^ d4).rotate_left(27);

    b[16] = (a[5] ^ d0).rotate_left(36);
    b[1] = (a[6] ^ d1).rotate_left(44);
    b[11] = (a[7] ^ d2).rotate_left(6);
    b[21] = (a[8] ^ d3).rotate_left(55);
    b[6] = (a[9] ^ d4).rotate_left(20);

    b[7] = (a[10] ^ d0).rotate_left(3);
    b[17] = (a[11] ^ d1).rotate_left(10);
    b[2] = (a[12] ^ d2).rotate_left(43);
    b[12] = (a[13] ^ d3).rotate_left(25);
    b[22] = (a[14] ^ d4).rotate_left(39);

    b[23] = (a[15] ^ d0).rotate_left(41);
    b[8] = (a[16] ^ d1).rotate_left(45);
    b[18] = (a[17] ^ d2).rotate_left(15);
    b[3] = (a[18] ^ d3).rotate_left(21);
    b[13] = (a[19] ^ d4).rotate_left(8);

    b[14] = (a[20] ^ d0).rotate_left(18);
    b[24] = (a[21] ^ d1).rotate_left(2);
    b[9] = (a[22] ^ d2).rotate_left(61);
    b[19] = (a[23] ^ d3).rotate_left(56);
    b[4] = (a[24] ^ d4).rotate_left(14);
    b
}

/// First-order Boolean-masked FIPS-202 `Keccak-f[1600]` permutation:
/// maintains `s0[i] ^ s1[i] == Keccak-f(s0_in ^ s1_in)[i]` using linear Theta/Rho/Pi
/// per share and ISW 2-share `SecAnd` in the degree-2 Chi layer.
#[inline(never)]
fn keccak_f1600_masked(s0: &mut [u64; 25], s1: &mut [u64; 25], rng: &mut MaskRng) {
    let mut a0 = *s0;
    let mut a1 = *s1;
    for &rc in &KECCAK_RC {
        let b0 = keccak_theta_rho_pi_share(&a0);
        let b1 = keccak_theta_rho_pi_share(&a1);
        for row in 0..5 {
            let base = row * 5;
            for x in 0..5 {
                let i = base + x;
                let i1 = base + ((x + 1) % 5);
                let i2 = base + ((x + 2) % 5);
                let (p0, p1) = sec_and_u64(!b0[i1], b1[i1], b0[i2], b1[i2], rng.next_u64());
                a0[i] = share_barrier_u64(b0[i] ^ p0);
                a1[i] = share_barrier_u64(b1[i] ^ p1);
            }
        }
        a0[0] = share_barrier_u64(a0[0] ^ rc);
    }
    *s0 = a0;
    *s1 = a1;
    zeroize_u64(&mut a0);
    zeroize_u64(&mut a1);
}

/// First-order Boolean-masked FIPS-202 SHAKE256 sponge (100% bit-exact to `Shake256`).
/// Initialized with uniformly random zero-sharing `(m, m)` so every lane is masked from round 0,
/// and automatically zeroizes all shares and buffers on `Drop`.
struct MaskedShake256 {
    s0: [u64; 25],
    s1: [u64; 25],
    buf0: [u8; KECCAK_RATE_BYTES],
    buf1: [u8; KECCAK_RATE_BYTES],
    pos: usize,
    squeezing: bool,
}

impl Drop for MaskedShake256 {
    fn drop(&mut self) {
        zeroize_u64(&mut self.s0);
        zeroize_u64(&mut self.s1);
        zeroize_bytes(&mut self.buf0);
        zeroize_bytes(&mut self.buf1);
    }
}

impl MaskedShake256 {
    fn new(rng: &mut MaskRng) -> Self {
        let mut s0 = [0u64; 25];
        let mut s1 = [0u64; 25];
        for i in 0..25 {
            let m = rng.next_u64();
            s0[i] = m;
            s1[i] = m;
        }
        Self {
            s0,
            s1,
            buf0: [0u8; KECCAK_RATE_BYTES],
            buf1: [0u8; KECCAK_RATE_BYTES],
            pos: 0,
            squeezing: false,
        }
    }

    fn absorb_block(&mut self, rng: &mut MaskRng) {
        for i in 0..KECCAK_RATE_WORDS {
            let w0 = u64::from_le_bytes(self.buf0[i * 8..(i + 1) * 8].try_into().unwrap());
            self.s0[i] = share_barrier_u64(self.s0[i] ^ w0);
        }
        for i in 0..KECCAK_RATE_WORDS {
            let w1 = u64::from_le_bytes(self.buf1[i * 8..(i + 1) * 8].try_into().unwrap());
            self.s1[i] = share_barrier_u64(self.s1[i] ^ w1);
        }
        keccak_f1600_masked(&mut self.s0, &mut self.s1, rng);
    }

    fn update_public(&mut self, mut data: &[u8], rng: &mut MaskRng) {
        assert!(!self.squeezing, "cannot absorb after squeezing");
        while !data.is_empty() {
            let take = core::cmp::min(KECCAK_RATE_BYTES - self.pos, data.len());
            self.buf0[self.pos..self.pos + take].copy_from_slice(&data[..take]);
            self.buf1[self.pos..self.pos + take].fill(0);
            self.pos += take;
            data = &data[take..];
            if self.pos == KECCAK_RATE_BYTES {
                self.absorb_block(rng);
                self.pos = 0;
            }
        }
    }

    fn update_masked(&mut self, mut d0: &[u8], mut d1: &[u8], rng: &mut MaskRng) {
        assert!(!self.squeezing, "cannot absorb after squeezing");
        assert_eq!(d0.len(), d1.len());
        while !d0.is_empty() {
            let take = core::cmp::min(KECCAK_RATE_BYTES - self.pos, d0.len());
            self.buf0[self.pos..self.pos + take].copy_from_slice(&d0[..take]);
            self.buf1[self.pos..self.pos + take].copy_from_slice(&d1[..take]);
            self.pos += take;
            d0 = &d0[take..];
            d1 = &d1[take..];
            if self.pos == KECCAK_RATE_BYTES {
                self.absorb_block(rng);
                self.pos = 0;
            }
        }
    }

    fn dump_state_to_buf(&mut self) {
        for i in 0..KECCAK_RATE_WORDS {
            self.buf0[i * 8..(i + 1) * 8].copy_from_slice(&self.s0[i].to_le_bytes());
        }
        for i in 0..KECCAK_RATE_WORDS {
            self.buf1[i * 8..(i + 1) * 8].copy_from_slice(&self.s1[i].to_le_bytes());
        }
    }

    fn finalize_if_needed(&mut self, rng: &mut MaskRng) {
        if self.squeezing {
            return;
        }
        self.buf0[self.pos..KECCAK_RATE_BYTES].fill(0);
        self.buf1[self.pos..KECCAK_RATE_BYTES].fill(0);
        self.buf0[self.pos] ^= 0x1F;
        self.buf0[KECCAK_RATE_BYTES - 1] ^= 0x80;
        self.absorb_block(rng);
        self.dump_state_to_buf();
        self.pos = 0;
        self.squeezing = true;
    }

    fn squeeze(&mut self, mut out0: &mut [u8], mut out1: &mut [u8], rng: &mut MaskRng) {
        assert_eq!(out0.len(), out1.len());
        self.finalize_if_needed(rng);
        while !out0.is_empty() {
            if self.pos == KECCAK_RATE_BYTES {
                keccak_f1600_masked(&mut self.s0, &mut self.s1, rng);
                self.dump_state_to_buf();
                self.pos = 0;
            }
            let take = core::cmp::min(KECCAK_RATE_BYTES - self.pos, out0.len());
            out0[..take].copy_from_slice(&self.buf0[self.pos..self.pos + take]);
            out1[..take].copy_from_slice(&self.buf1[self.pos..self.pos + take]);
            self.pos += take;
            out0 = &mut out0[take..];
            out1 = &mut out1[take..];
        }
    }

    fn squeeze_32(&mut self, rng: &mut MaskRng) -> ([u8; 32], [u8; 32]) {
        let mut o0 = [0u8; 32];
        let mut o1 = [0u8; 32];
        self.squeeze(&mut o0, &mut o1, rng);
        (o0, o1)
    }

    /// 1st-order masked counterpart to `Shake256::squeeze_fp_secret_ct`:
    /// squeezes 8-byte Boolean shares `(w0, w1)` and converts via exact `b2a_u64_mod251`
    /// into 2-share additive `(out0[i], out1[i])` mod 251 (100% bit-exact!).
    fn squeeze_fp_secret_masked(&mut self, out0: &mut [Fp], out1: &mut [Fp], rng: &mut MaskRng) {
        assert_eq!(out0.len(), out1.len());
        let mut b0 = [0u8; 8];
        let mut b1 = [0u8; 8];
        for i in 0..out0.len() {
            self.squeeze(&mut b0, &mut b1, rng);
            let w0 = u64::from_le_bytes(b0);
            let w1 = u64::from_le_bytes(b1);
            let (a0, a1) = b2a_u64_mod251(w0, w1, rng);
            out0[i] = a0;
            out1[i] = a1;
        }
        zeroize_bytes(&mut b0);
        zeroize_bytes(&mut b1);
    }
}

// ============================================================================
// Rivain-Prouff / ISW First-Order Probing-Secure 2-Share Gadgets over F_251
// ============================================================================

/// Compiler scheduling fence preventing LLVM from coalescing `share0` and `share1`
/// across register/ALU pipelines or algebraically cancelling `(x + r)` with `(y - r)`.
#[inline(never)]
fn share_barrier_fp(x: Fp) -> Fp {
    core::hint::black_box(x)
}

/// Compiler scheduling fence for slice-level share separation between share0 and share1 passes.
#[inline(never)]
fn share_barrier_slice(s: &[Fp]) {
    core::hint::black_box(s);
}

/// First-order probing-secure 2-share field multiplication `a * b` with fresh refresh on `b`
/// (Rivain-Prouff 2010: safe even when `a` and `b` are correlated or equal!).
#[inline]
fn isw_mul_ref(a: (Fp, Fp), b: (Fp, Fp), rng: &mut MaskRng) -> (Fp, Fp) {
    let rho = rng.next_fp();
    let b0 = share_barrier_fp(b.0 + rho);
    let b1 = share_barrier_fp(b.1 - rho);
    let r = rng.next_fp();
    let c0 = share_barrier_fp((a.0 * b0 + r) + a.0 * b1);
    let c1 = share_barrier_fp((a.1 * b1 - r) + a.1 * b0);
    (c0, c1)
}

/// First-order probing-secure 2-share squaring `a^2` (refreshes second copy before multiplying).
#[inline]
fn isw_sq(a: (Fp, Fp), rng: &mut MaskRng) -> (Fp, Fp) {
    isw_mul_ref(a, a, rng)
}

/// First-order probing-secure 2-share Fermat inverse `a^249` AND nonzero indicator `a^250 ∈ {0,1}`:
/// - `inv = (inv0, inv1)` satisfies `inv0 + inv1 == a^{-1}` if `a != 0`, else `0`,
/// - `nz  = (nz0, nz1)`   satisfies `nz0  + nz1  == 1`      if `a != 0`, else `0`.
///
/// Uses a fixed 13-multiply Rivain-Prouff addition chain with ZERO branches and ZERO A2B!
#[inline]
fn isw_inv_and_nz(x1: (Fp, Fp), rng: &mut MaskRng) -> ((Fp, Fp), (Fp, Fp)) {
    let x2 = isw_sq(x1, rng); // 2
    let x3 = isw_mul_ref(x2, x1, rng); // 3
    let x6 = isw_sq(x3, rng); // 6
    let x7 = isw_mul_ref(x6, x1, rng); // 7
    let x14 = isw_sq(x7, rng); // 14
    let x15 = isw_mul_ref(x14, x1, rng); // 15
    let x30 = isw_sq(x15, rng); // 30
    let x31 = isw_mul_ref(x30, x1, rng); // 31
    let x62 = isw_sq(x31, rng); // 62
    let x124 = isw_sq(x62, rng); // 124
    let x248 = isw_sq(x124, rng); // 248
    let x249 = isw_mul_ref(x248, x1, rng); // 249 = inv(x1)
    let x250 = isw_mul_ref(x249, x1, rng); // 250 = nz(x1) in {0, 1}
    (x249, x250)
}

/// First-order probing-secure 2-share dot product `(a0 + a1) · (b0 + b1)` using SIMD `dot_fp`
/// with a fresh refresh on `b` and fresh ISW scalar mask `r`.
#[inline]
fn isw_dot_ref(a0: &[Fp], a1: &[Fp], b0: &[Fp], b1: &[Fp], b0_tmp: &mut [Fp], b1_tmp: &mut [Fp], rng: &mut MaskRng) -> (Fp, Fp) {
    let len = a0.len();
    for i in 0..len {
        let rho = rng.next_fp();
        b0_tmp[i] = share_barrier_fp(b0[i] + rho);
        b1_tmp[i] = share_barrier_fp(b1[i] - rho);
    }
    share_barrier_slice(b0_tmp);
    let r = rng.next_fp();
    let c0 = share_barrier_fp((dot_fp(a0, b0_tmp) + r) + dot_fp(a0, b1_tmp));
    let c1 = share_barrier_fp((dot_fp(a1, b1_tmp) - r) + dot_fp(a1, b0_tmp));
    (c0, c1)
}

/// Full 2-Share First-Order Probing-Secure Masked Gauss–Jordan Right-Nullspace Extractor over F_251!
///
/// Given additive matrix shares `(a_in0, a_in1)` (`m x n`) representing `A = a_in0 + a_in1`,
/// computes RREF and extracts `t` right-nullspace vector shares `(out0, out1)` plus the masked
/// 1-bit indicator `(has_t0, has_t1)` (`has_t0 + has_t1 ∈ {0, 1}` = 1 iff **nullity >= t**)
/// WITHOUT EVER RECONSTRUCTING `A`, `rank(A)`, pivot rows, `has_t`, or any kernel vector!
///
/// Requiring `nullity >= t` (`slot_filled[t - 1]`, with `t = 3 <= o - r_E` for all valid CTs)
/// closes the Pass-3 `nullity == 1` consistency oracle (`K = v` -> `C x_0 ∈ O_L^perp` making
/// `solve_ok1 == 0xFF` on invalid chosen rank-`o` ciphertexts): all `nullity ∈ {0, 1, 2}`
/// blend to the inconsistent dummy system (`solve_ok1 == 0x00`), and any invalid CT with
/// `nullity >= 3` has `3v` equations on `K = v` unknowns (inconsistent w.p. `1 - 251^{-2v}`).
///
/// Algebraically verified in Lean 4 (`Lean Theorem 43: masked_rref_row_update_exact`).
fn ct_masked_right_nullspace_fixed(
    a_in0: &Matrix,
    a_in1: &Matrix,
    t: usize,
    rng: &mut MaskRng,
) -> (Vec<Vec<Fp>>, Vec<Vec<Fp>>, Fp, Fp) {
    let m = a_in0.rows;
    let n = a_in0.cols;
    debug_assert_eq!(a_in1.rows, m);
    debug_assert_eq!(a_in1.cols, n);

    let mut a0 = a_in0.clone();
    let mut a1 = a_in1.clone();

    let mut row_used0 = vec![Fp::ZERO; m];
    let mut row_used1 = vec![Fp::ZERO; m];
    let mut is_piv_col0 = vec![Fp::ZERO; n];
    let mut is_piv_col1 = vec![Fp::ZERO; n];
    // piv_onehot[c * m + i] is a 2-share bit in {0, 1} == 1 iff row i is pivot for col c
    let mut piv_oh0 = vec![Fp::ZERO; n * m];
    let mut piv_oh1 = vec![Fp::ZERO; n * m];

    let mut piv_row0 = vec![Fp::ZERO; n];
    let mut piv_row1 = vec![Fp::ZERO; n];
    let mut new_row0 = vec![Fp::ZERO; n];
    let mut new_row1 = vec![Fp::ZERO; n];
    let mut col_tmp0 = vec![Fp::ZERO; m];
    let mut col_tmp1 = vec![Fp::ZERO; m];
    let mut ref_tmp0 = vec![Fp::ZERO; m];
    let mut ref_tmp1 = vec![Fp::ZERO; m];
    let mut r_vec = vec![Fp::ZERO; n];

    for c in 0..n {
        // 1. Find first unused row i with A[i, c] != 0 entirely in 2-share arithmetic!
        let mut found = (Fp::ZERO, Fp::ZERO);
        for i in 0..m {
            let (_, nz) = isw_inv_and_nz((a0.get(i, c), a1.get(i, c)), rng);
            let not_found = (Fp::ONE - found.0, -found.1);
            let avail = (Fp::ONE - row_used0[i], -row_used1[i]);
            let t1 = isw_mul_ref(not_found, avail, rng);
            let pick = isw_mul_ref(t1, nz, rng);
            piv_oh0[c * m + i] = pick.0;
            piv_oh1[c * m + i] = pick.1;
            // Mutually exclusive OR -> exact addition in F_251!
            row_used0[i] += pick.0;
            row_used1[i] += pick.1;
            found.0 += pick.0;
            found.1 += pick.1;
        }
        is_piv_col0[c] = found.0;
        is_piv_col1[c] = found.1;

        // 2. Gather pivot row `piv_row[j] = sum_i piv_oh[c, i] * A[i, j]` via ISW dot products
        let oh_c0 = &piv_oh0[c * m..(c + 1) * m];
        let oh_c1 = &piv_oh1[c * m..(c + 1) * m];
        for j in 0..n {
            for i in 0..m {
                col_tmp0[i] = a0.get(i, j);
                col_tmp1[i] = a1.get(i, j);
            }
            let (v0, v1) = isw_dot_ref(oh_c0, oh_c1, &col_tmp0, &col_tmp1, &mut ref_tmp0, &mut ref_tmp1, rng);
            piv_row0[j] = v0;
            piv_row1[j] = v1;
        }

        // 3. Normalize pivot row by `inv(piv_row[c])` in 2-share arithmetic
        let (inv, _) = isw_inv_and_nz((piv_row0[c], piv_row1[c]), rng);
        for j in 0..n {
            let (nv0, nv1) = isw_mul_ref((piv_row0[j], piv_row1[j]), inv, rng);
            piv_row0[j] = nv0;
            piv_row1[j] = nv1;
        }

        // 4. Eliminate col c from all non-pivot rows AND write back normalized pivot row
        //    simultaneously using:
        //      A_new[i] = (1 - pm) * A[i] + (pm - eff_factor) * piv_row
        //    computed with SIMD `ct_row_elim` on fresh-masked buffers (`Lean Theorem 43`)!
        for i in 0..m {
            let pm = (piv_oh0[c * m + i], piv_oh1[c * m + i]);
            let not_pm = (Fp::ONE - pm.0, -pm.1);
            let factor = isw_mul_ref(not_pm, (a0.get(i, c), a1.get(i, c)), rng);
            let eff_f = isw_mul_ref(factor, found, rng);

            // Refresh scalar shares `alpha = 1 - pm` and `beta = pm - eff_f`
            let ra = rng.next_fp();
            let alpha0 = share_barrier_fp(not_pm.0 + ra);
            let alpha1 = share_barrier_fp(not_pm.1 - ra);
            let rb = rng.next_fp();
            let beta0 = share_barrier_fp((pm.0 - eff_f.0) + rb);
            let beta1 = share_barrier_fp((pm.1 - eff_f.1) - rb);

            // Fresh vector mask `r_vec` seeded BEFORE any cross-share accumulation
            rng.fill_fp(&mut r_vec);
            for j in 0..n {
                new_row0[j] = r_vec[j];
                new_row1[j] = -r_vec[j];
            }

            let row_a0 = a0.row(i);
            let row_a1 = a1.row(i);
            // ct_row_elim(dst, -coeff, src) computes `dst += coeff * src` in 16-lane SIMD!
            ct_row_elim(&mut new_row0, -alpha0, row_a0);
            ct_row_elim(&mut new_row0, -alpha0, row_a1);
            ct_row_elim(&mut new_row0, -beta0, &piv_row0);
            ct_row_elim(&mut new_row0, -beta0, &piv_row1);
            share_barrier_slice(&new_row0);

            ct_row_elim(&mut new_row1, -alpha1, row_a1);
            ct_row_elim(&mut new_row1, -alpha1, row_a0);
            ct_row_elim(&mut new_row1, -beta1, &piv_row1);
            ct_row_elim(&mut new_row1, -beta1, &piv_row0);
            share_barrier_slice(&new_row1);

            a0.row_mut(i).copy_from_slice(&new_row0);
            a1.row_mut(i).copy_from_slice(&new_row1);
        }
    }

    // 5. Extract `t` masked right-nullspace vectors in 2-share arithmetic!
    // Transpose `a0, a1` once so column `fc` of A is contiguous row `at0.row(fc)` for SIMD `dot_fp`!
    let mut at0 = a0.transpose();
    let mut at1 = a1.transpose();

    let mut out0 = vec![vec![Fp::ZERO; n]; t];
    let mut out1 = vec![vec![Fp::ZERO; n]; t];
    let mut slot_filled0 = vec![Fp::ZERO; t];
    let mut slot_filled1 = vec![Fp::ZERO; t];
    let mut cur0 = vec![Fp::ZERO; n];
    let mut cur1 = vec![Fp::ZERO; n];

    for fc in 0..n {
        let is_free = (Fp::ONE - is_piv_col0[fc], -is_piv_col1[fc]);
        let col_fc0 = at0.row(fc);
        let col_fc1 = at1.row(fc);

        for pc in 0..n {
            if pc == fc {
                let rho = rng.next_fp();
                cur0[pc] = is_free.0 + rho;
                cur1[pc] = is_free.1 - rho;
            } else {
                let oh_pc0 = &piv_oh0[pc * m..(pc + 1) * m];
                let oh_pc1 = &piv_oh1[pc * m..(pc + 1) * m];
                let (val0, val1) = isw_dot_ref(oh_pc0, oh_pc1, col_fc0, col_fc1, &mut ref_tmp0, &mut ref_tmp1, rng);
                let write_bit = isw_mul_ref(is_free, (is_piv_col0[pc], is_piv_col1[pc]), rng);
                let (e0, e1) = isw_mul_ref(write_bit, (-val0, -val1), rng);
                cur0[pc] = e0;
                cur1[pc] = e1;
            }
        }

        // Place `cur` into the first unfilled output slot `0..t` (mutually exclusive OR -> add!)
        let mut placed = (Fp::ZERO, Fp::ZERO);
        for s in 0..t {
            let not_placed = (Fp::ONE - placed.0, -placed.1);
            let not_filled = (Fp::ONE - slot_filled0[s], -slot_filled1[s]);
            let t1 = isw_mul_ref(is_free, not_placed, rng);
            let take = isw_mul_ref(t1, not_filled, rng);

            let rt = rng.next_fp();
            let tk0 = share_barrier_fp(take.0 + rt);
            let tk1 = share_barrier_fp(take.1 - rt);
            rng.fill_fp(&mut r_vec);
            for j in 0..n {
                out0[s][j] += r_vec[j];
                out1[s][j] -= r_vec[j];
            }
            ct_row_elim(&mut out0[s], -tk0, &cur0);
            ct_row_elim(&mut out0[s], -tk0, &cur1);
            share_barrier_slice(&out0[s]);
            ct_row_elim(&mut out1[s], -tk1, &cur1);
            ct_row_elim(&mut out1[s], -tk1, &cur0);
            share_barrier_slice(&out1[s]);

            slot_filled0[s] += take.0;
            slot_filled1[s] += take.1;
            placed.0 += take.0;
            placed.1 += take.1;
        }
    }

    // Return `slot_filled[t - 1]` (`nullity >= t`): holds w.p. 1 on valid CTs (`o - r_E >= 12 >= 3`),
    // while routing `nullity ∈ {0, 1, 2}` (including chosen rank-o CTs!) to the inconsistent dummy
    // system so `solve_ok1 == 0x00` uniformly across all invalid chosen ciphertexts!
    let (has_t0, has_t1) = if t > 0 {
        (slot_filled0[t - 1], slot_filled1[t - 1])
    } else {
        (Fp::ZERO, Fp::ZERO)
    };

    // Scrub every RREF working buffer
    a0.zeroize();
    a1.zeroize();
    at0.zeroize();
    at1.zeroize();
    zeroize_fp(&mut row_used0);
    zeroize_fp(&mut row_used1);
    zeroize_fp(&mut is_piv_col0);
    zeroize_fp(&mut is_piv_col1);
    zeroize_fp(&mut piv_oh0);
    zeroize_fp(&mut piv_oh1);
    zeroize_fp(&mut piv_row0);
    zeroize_fp(&mut piv_row1);
    zeroize_fp(&mut new_row0);
    zeroize_fp(&mut new_row1);
    zeroize_fp(&mut col_tmp0);
    zeroize_fp(&mut col_tmp1);
    zeroize_fp(&mut ref_tmp0);
    zeroize_fp(&mut ref_tmp1);
    zeroize_fp(&mut r_vec);
    zeroize_fp(&mut slot_filled0);
    zeroize_fp(&mut slot_filled1);
    zeroize_fp(&mut cur0);
    zeroize_fp(&mut cur1);

    (out0, out1, has_t0, has_t1)
}

/// First-order additively masked & DFA-authenticated `SecretKey` over F_251
/// (zero plaintext secret or MAC-tag storage). Intentionally NOT `Clone` to prevent
/// accidental duplication or reuse of unrefreshed shares across invocations.
#[must_use]
pub struct MaskedSecretKey {
    pub params: Params,
    pub s_l0: Matrix,     // v x o
    pub s_l1: Matrix,     // v x o
    pub s_r0: Matrix,     // v x o
    pub s_r1: Matrix,     // v x o
    pub s_rej0: [u8; 32],
    pub s_rej1: [u8; 32],
    /// Dense full-rank linear MAC matrices `A_L, A_R in F_251^{4 x v}` and additively shared tags
    pub mac_a_l: Matrix,  // 4 x v
    pub mac_a_r: Matrix,  // 4 x v
    pub mac_t_l0: Matrix, // 4 x o
    pub mac_t_l1: Matrix, // 4 x o
    pub mac_t_r0: Matrix, // 4 x o
    pub mac_t_r1: Matrix, // 4 x o
    /// Commitment authenticating `(mac_a_l, mac_a_r)` against bit-flips and zero-MAC tampering
    pub mac_a_commit: [u8; 32],
    /// Commitment authenticating `s_rej = s_rej0 ^ s_rej1` against persistent RAM flips
    pub s_rej_commit: [u8; 32],
    pub pk: PublicKey,
    pub pk_hash: [u8; 32],
}

impl fmt::Debug for MaskedSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaskedSecretKey")
            .field("params", &self.params.name)
            .field("shares", &"[REDACTED]")
            .field("pk_hash", &self.pk_hash)
            .finish()
    }
}

impl Drop for MaskedSecretKey {
    fn drop(&mut self) {
        self.s_l0.zeroize();
        self.s_l1.zeroize();
        self.s_r0.zeroize();
        self.s_r1.zeroize();
        self.mac_a_l.zeroize();
        self.mac_a_r.zeroize();
        self.mac_t_l0.zeroize();
        self.mac_t_l1.zeroize();
        self.mac_t_r0.zeroize();
        self.mac_t_r1.zeroize();
        zeroize_bytes(&mut self.s_rej0);
        zeroize_bytes(&mut self.s_rej1);
        zeroize_bytes(&mut self.mac_a_commit);
        zeroize_bytes(&mut self.s_rej_commit);
    }
}

/// Compute `A * S` (`k x o`) using zero-transpose SIMD `axpy_u32`.
fn mul_mac_rows(a: &Matrix, s: &Matrix) -> Matrix {
    let k = a.rows;
    let v = a.cols;
    let o = s.cols;
    debug_assert_eq!(s.rows, v);
    let mut out = Matrix::zeros(k, o);
    let mut acc = vec![0u32; o];
    for r in 0..k {
        let a_row = a.row(r);
        acc.fill(0);
        for t in 0..v {
            axpy_u32(&mut acc, a_row[t].value(), s.row(t));
        }
        let dst = out.row_mut(r);
        for j in 0..o {
            dst[j] = Fp::from_u32(acc[j]);
        }
    }
    zeroize_u32(&mut acc);
    out
}

/// Sample a **dense** guaranteed full-rank `4 x v` MAC matrix `L_4 * U_{4 x v}` so EVERY column
/// (including columns `0..3`) is covered by all 4 MAC rows with zero retry loops!
fn sample_full_rank_mac_a(v: usize, xof: &mut Shake256) -> Matrix {
    assert!(v >= DFA_CHECK_ROUNDS);
    let mut u_data = vec![Fp::ZERO; DFA_CHECK_ROUNDS * v];
    xof.squeeze_fp_secret_ct(&mut u_data);
    let mut buf = [0u8; 8];
    for r in 0..DFA_CHECK_ROUNDS {
        for c in 0..r {
            u_data[r * v + c] = Fp::ZERO;
        }
        xof.squeeze(&mut buf);
        u_data[r * v + r] = ct_nonzero_fp_from_u64(u64::from_le_bytes(buf));
    }
    let mut u_mat = Matrix::from_vec(DFA_CHECK_ROUNDS, v, u_data);

    // Multiply on the left by a random invertible unit lower-triangular 4x4 matrix `L_4`
    // with nonzero off-diagonals so columns `0..3` are fully mixed into ALL 4 rows!
    let mut l4 = Matrix::zeros(DFA_CHECK_ROUNDS, DFA_CHECK_ROUNDS);
    for r in 0..DFA_CHECK_ROUNDS {
        l4.set(r, r, Fp::ONE);
        for c in 0..r {
            xof.squeeze(&mut buf);
            l4.set(r, c, ct_nonzero_fp_from_u64(u64::from_le_bytes(buf)));
        }
    }
    let out = l4.mul(&u_mat);
    l4.zeroize();
    u_mat.zeroize();
    zeroize_bytes(&mut buf);
    out
}

fn compute_mac_a_commit(pk_hash: &[u8; 32], mac_a_l: &Matrix, mac_a_r: &Matrix) -> [u8; 32] {
    let al_b = mac_a_l.to_bytes();
    let ar_b = mac_a_r.to_bytes();
    shake256_32(b"BipOV-MACA-COMMIT", &[pk_hash, &al_b, &ar_b])
}

impl MaskedSecretKey {
    /// Convert an unmasked `SecretKey` into a first-order DPA-masked & DFA-authenticated
    /// `MaskedSecretKey` using fresh uniform randomness derived from `mask_seed`.
    pub fn from_secret_key(sk: &SecretKey, mask_seed: &[u8; 32]) -> Self {
        assert!(sk.params.validate(), "invalid BipOV-KEM parameter set");
        let v = sk.params.v();
        let o = sk.params.o;
        let mut xof = Shake256::new();
        xof.update(b"BipOV-MASK-INIT");
        xof.update(&[sk.params.id]);
        xof.update(mask_seed);

        let mut sl0_data = vec![Fp::ZERO; v * o];
        let mut sr0_data = vec![Fp::ZERO; v * o];
        let mut tl0_data = vec![Fp::ZERO; DFA_CHECK_ROUNDS * o];
        let mut tr0_data = vec![Fp::ZERO; DFA_CHECK_ROUNDS * o];
        xof.squeeze_fp_secret_ct(&mut sl0_data);
        xof.squeeze_fp_secret_ct(&mut sr0_data);
        let mac_a_l = sample_full_rank_mac_a(v, &mut xof);
        let mac_a_r = sample_full_rank_mac_a(v, &mut xof);
        xof.squeeze_fp_secret_ct(&mut tl0_data);
        xof.squeeze_fp_secret_ct(&mut tr0_data);
        let s_rej0 = xof.squeeze_32();

        let sl1_data: Vec<Fp> = sk
            .s_l
            .data
            .iter()
            .zip(&sl0_data)
            .map(|(&s, &m)| s - m)
            .collect();
        let sr1_data: Vec<Fp> = sk
            .s_r
            .data
            .iter()
            .zip(&sr0_data)
            .map(|(&s, &m)| s - m)
            .collect();
        let mut s_rej1 = [0u8; 32];
        for i in 0..32 {
            s_rej1[i] = sk.s_rej[i] ^ s_rej0[i];
        }

        let mut full_tl = mul_mac_rows(&mac_a_l, &sk.s_l);
        let mut full_tr = mul_mac_rows(&mac_a_r, &sk.s_r);
        let tl1_data: Vec<Fp> = full_tl
            .data
            .iter()
            .zip(&tl0_data)
            .map(|(&t, &m)| t - m)
            .collect();
        let tr1_data: Vec<Fp> = full_tr
            .data
            .iter()
            .zip(&tr0_data)
            .map(|(&t, &m)| t - m)
            .collect();
        full_tl.zeroize();
        full_tr.zeroize();

        let mac_a_commit = compute_mac_a_commit(&sk.pk_hash, &mac_a_l, &mac_a_r);
        let s_rej_commit = shake256_32(b"BipOV-SREJ-MAC", &[&sk.pk_hash, &sk.s_rej]);

        Self {
            params: sk.params,
            s_l0: Matrix::from_vec(v, o, sl0_data),
            s_l1: Matrix::from_vec(v, o, sl1_data),
            s_r0: Matrix::from_vec(v, o, sr0_data),
            s_r1: Matrix::from_vec(v, o, sr1_data),
            s_rej0,
            s_rej1,
            mac_a_l,
            mac_a_r,
            mac_t_l0: Matrix::from_vec(DFA_CHECK_ROUNDS, o, tl0_data),
            mac_t_l1: Matrix::from_vec(DFA_CHECK_ROUNDS, o, tl1_data),
            mac_t_r0: Matrix::from_vec(DFA_CHECK_ROUNDS, o, tr0_data),
            mac_t_r1: Matrix::from_vec(DFA_CHECK_ROUNDS, o, tr1_data),
            mac_a_commit,
            s_rej_commit,
            pk: sk.pk.clone(),
            pk_hash: sk.pk_hash,
        }
    }

    /// Constant-time homomorphic share-integrity check (Layer 1 DFA defense):
    /// verifies `(A_L * S_L^(0) - T_L^(0)) + (A_L * S_L^(1) - T_L^(1)) == 0` and
    /// `(A_R * S_R^(0) - T_R^(0)) + (A_R * S_R^(1) - T_R^(1)) == 0` WITHOUT EVER
    /// reconstructing `S_L`, `S_R`, `T_L`, or `T_R`!
    pub fn verify_share_mac_ct(&self) -> u8 {
        let mut tl0 = mul_mac_rows(&self.mac_a_l, &self.s_l0);
        let mut tl1 = mul_mac_rows(&self.mac_a_l, &self.s_l1);
        let mut tr0 = mul_mac_rows(&self.mac_a_r, &self.s_r0);
        let mut tr1 = mul_mac_rows(&self.mac_a_r, &self.s_r1);

        let mut diff_acc: u8 = 0;
        for i in 0..self.mac_t_l0.data.len() {
            let dl0 = tl0.data[i] - self.mac_t_l0.data[i];
            let dl1 = tl1.data[i] - self.mac_t_l1.data[i];
            let dr0 = tr0.data[i] - self.mac_t_r0.data[i];
            let dr1 = tr1.data[i] - self.mac_t_r1.data[i];
            diff_acc |= (dl0 + dl1).value();
            diff_acc |= (dr0 + dr1).value();
        }

        let mut mac_com = compute_mac_a_commit(&self.pk_hash, &self.mac_a_l, &self.mac_a_r);
        for i in 0..32 {
            diff_acc |= mac_com[i] ^ self.mac_a_commit[i];
        }

        let mut s_rej_tmp = [0u8; 32];
        for i in 0..32 {
            s_rej_tmp[i] = self.s_rej0[i] ^ self.s_rej1[i];
        }
        let mut com = shake256_32(b"BipOV-SREJ-MAC", &[&self.pk_hash, &s_rej_tmp]);
        for i in 0..32 {
            diff_acc |= com[i] ^ self.s_rej_commit[i];
        }

        tl0.zeroize();
        tl1.zeroize();
        tr0.zeroize();
        tr1.zeroize();
        zeroize_bytes(&mut mac_com);
        zeroize_bytes(&mut s_rej_tmp);
        zeroize_bytes(&mut com);
        diff_acc
    }

    /// First-order DPA-masked homomorphic share-integrity check used inside `decaps_masked_dfa`:
    /// identical to `verify_share_mac_ct`, except `s_rej` is NEVER reconstructed in plaintext —
    /// `(s_rej0, s_rej1)` is hashed directly via `MaskedShake256("BipOV-SREJ-MAC")` and checked
    /// as a zero-syndrome `(com0 ^ s_rej_commit) ^ com1 == 0` (Wave-14 Attack-87 patch!).
    fn verify_share_mac_masked(&self, mask_rng: &mut MaskRng) -> u8 {
        let mut tl0 = mul_mac_rows(&self.mac_a_l, &self.s_l0);
        share_barrier_slice(&tl0.data);
        let mut tl1 = mul_mac_rows(&self.mac_a_l, &self.s_l1);
        share_barrier_slice(&tl1.data);
        let mut tr0 = mul_mac_rows(&self.mac_a_r, &self.s_r0);
        share_barrier_slice(&tr0.data);
        let mut tr1 = mul_mac_rows(&self.mac_a_r, &self.s_r1);
        share_barrier_slice(&tr1.data);

        let mut diff_acc: u8 = 0;
        for i in 0..self.mac_t_l0.data.len() {
            let g_l = mask_rng.next_fp();
            let dl0 = share_barrier_fp(tl0.data[i] - self.mac_t_l0.data[i] + g_l);
            let dl1 = share_barrier_fp(tl1.data[i] - self.mac_t_l1.data[i] - g_l);
            let g_r = mask_rng.next_fp();
            let dr0 = share_barrier_fp(tr0.data[i] - self.mac_t_r0.data[i] + g_r);
            let dr1 = share_barrier_fp(tr1.data[i] - self.mac_t_r1.data[i] - g_r);
            diff_acc |= (dl0 + dl1).value();
            diff_acc |= (dr0 + dr1).value();
        }

        let mut mac_com = compute_mac_a_commit(&self.pk_hash, &self.mac_a_l, &self.mac_a_r);
        for i in 0..32 {
            diff_acc |= mac_com[i] ^ self.mac_a_commit[i];
        }

        let (mut com0, mut com1) = {
            let mut xof = MaskedShake256::new(mask_rng);
            xof.update_public(b"BipOV-SREJ-MAC", mask_rng);
            xof.update_public(&self.pk_hash, mask_rng);
            xof.update_masked(&self.s_rej0, &self.s_rej1, mask_rng);
            xof.squeeze_32(mask_rng)
        };
        for i in 0..32 {
            let m = (mask_rng.next_u64() & 0xFF) as u8;
            let c0 = share_barrier_u8(com0[i] ^ self.s_rej_commit[i] ^ m);
            let c1 = share_barrier_u8(com1[i] ^ m);
            diff_acc |= c0 ^ c1;
        }

        tl0.zeroize();
        tl1.zeroize();
        tr0.zeroize();
        tr1.zeroize();
        zeroize_bytes(&mut mac_com);
        zeroize_bytes(&mut com0);
        zeroize_bytes(&mut com1);
        diff_acc
    }

    /// Re-randomize all additive/Boolean shares (including shared MAC tags!) in place
    /// using fresh entropy `refresh_seed`. Preserves all homomorphic MAC invariants (`Lean Theorem 39`).
    pub fn refresh_shares(&mut self, refresh_seed: &[u8; 32]) {
        let len = self.s_l0.data.len();
        let tlen = self.mac_t_l0.data.len();
        let mut xof = Shake256::new();
        xof.update(b"BipOV-MASK-REFRESH");
        xof.update(&[self.params.id]);
        xof.update(refresh_seed);

        let mut d_l = vec![Fp::ZERO; len];
        let mut d_r = vec![Fp::ZERO; len];
        let mut d_tl = vec![Fp::ZERO; tlen];
        let mut d_tr = vec![Fp::ZERO; tlen];
        xof.squeeze_fp_secret_ct(&mut d_l);
        xof.squeeze_fp_secret_ct(&mut d_r);
        xof.squeeze_fp_secret_ct(&mut d_tl);
        xof.squeeze_fp_secret_ct(&mut d_tr);
        let mut d_rej = xof.squeeze_32();

        for i in 0..len {
            self.s_l0.data[i] = share_barrier_fp(self.s_l0.data[i] + d_l[i]);
            self.s_r0.data[i] = share_barrier_fp(self.s_r0.data[i] + d_r[i]);
        }
        share_barrier_slice(&self.s_l0.data);
        share_barrier_slice(&self.s_r0.data);
        for i in 0..len {
            self.s_l1.data[i] = share_barrier_fp(self.s_l1.data[i] - d_l[i]);
            self.s_r1.data[i] = share_barrier_fp(self.s_r1.data[i] - d_r[i]);
        }
        for i in 0..tlen {
            self.mac_t_l0.data[i] = share_barrier_fp(self.mac_t_l0.data[i] + d_tl[i]);
            self.mac_t_r0.data[i] = share_barrier_fp(self.mac_t_r0.data[i] + d_tr[i]);
        }
        share_barrier_slice(&self.mac_t_l0.data);
        share_barrier_slice(&self.mac_t_r0.data);
        for i in 0..tlen {
            self.mac_t_l1.data[i] = share_barrier_fp(self.mac_t_l1.data[i] - d_tl[i]);
            self.mac_t_r1.data[i] = share_barrier_fp(self.mac_t_r1.data[i] - d_tr[i]);
        }
        for i in 0..32 {
            self.s_rej0[i] = share_barrier_u8(self.s_rej0[i] ^ d_rej[i]);
        }
        for i in 0..32 {
            self.s_rej1[i] = share_barrier_u8(self.s_rej1[i] ^ d_rej[i]);
        }

        zeroize_fp(&mut d_l);
        zeroize_fp(&mut d_r);
        zeroize_fp(&mut d_tl);
        zeroize_fp(&mut d_tr);
        zeroize_bytes(&mut d_rej);
    }

    /// Serialize the DPA-masked & DFA-authenticated secret key (`params.masked_sk_bytes()`),
    /// wrapped in `ZeroizingBytes` so serialized shares are scrubbed on `Drop`.
    pub fn to_bytes(&self) -> ZeroizingBytes {
        let mut out = Vec::with_capacity(self.params.masked_sk_bytes());
        out.push(self.params.id);
        out.extend(self.s_l0.data.iter().map(|x| x.value()));
        out.extend(self.s_l1.data.iter().map(|x| x.value()));
        out.extend(self.s_r0.data.iter().map(|x| x.value()));
        out.extend(self.s_r1.data.iter().map(|x| x.value()));
        out.extend_from_slice(&self.s_rej0);
        out.extend_from_slice(&self.s_rej1);
        out.extend(self.mac_a_l.data.iter().map(|x| x.value()));
        out.extend(self.mac_a_r.data.iter().map(|x| x.value()));
        out.extend(self.mac_t_l0.data.iter().map(|x| x.value()));
        out.extend(self.mac_t_l1.data.iter().map(|x| x.value()));
        out.extend(self.mac_t_r0.data.iter().map(|x| x.value()));
        out.extend(self.mac_t_r1.data.iter().map(|x| x.value()));
        out.extend_from_slice(&self.mac_a_commit);
        out.extend_from_slice(&self.s_rej_commit);
        out.extend_from_slice(&self.pk.to_bytes());
        ZeroizingBytes::new(out)
    }

    /// Deserialize a `MaskedSecretKey`, rejecting invalid parameters, malformed lengths,
    /// non-canonical F_251 bytes, rank-deficient/zeroed MAC matrices (`rank < 4`), OR any
    /// key failing Layer 1 Share-MAC verification. Automatically zeroizes all parsed shares
    /// on every error path via `Drop`.
    pub fn from_bytes(params: Params, bytes: &[u8]) -> Option<Self> {
        if !params.validate() || bytes.len() != params.masked_sk_bytes() || bytes[0] != params.id {
            return None;
        }
        let v = params.v();
        let o = params.o;
        let vo = v * o;
        let kv = DFA_CHECK_ROUNDS * v;
        let ko = DFA_CHECK_ROUNDS * o;
        let mut pos = 1usize;

        // Parse public key first so invalid pk never even allocates secret share matrices!
        let pk_off = 1 + 4 * vo + 64 + 2 * kv + 4 * ko + 64;
        let pk = PublicKey::from_bytes(params, &bytes[pk_off..])?;
        let pk_hash = pk.hash();

        let s_l0 = Matrix::from_bytes(v, o, &bytes[pos..pos + vo])?;
        pos += vo;
        let mut msk = Self {
            params,
            s_l0,
            s_l1: Matrix::zeros(v, o),
            s_r0: Matrix::zeros(v, o),
            s_r1: Matrix::zeros(v, o),
            s_rej0: [0u8; 32],
            s_rej1: [0u8; 32],
            mac_a_l: Matrix::zeros(DFA_CHECK_ROUNDS, v),
            mac_a_r: Matrix::zeros(DFA_CHECK_ROUNDS, v),
            mac_t_l0: Matrix::zeros(DFA_CHECK_ROUNDS, o),
            mac_t_l1: Matrix::zeros(DFA_CHECK_ROUNDS, o),
            mac_t_r0: Matrix::zeros(DFA_CHECK_ROUNDS, o),
            mac_t_r1: Matrix::zeros(DFA_CHECK_ROUNDS, o),
            mac_a_commit: [0u8; 32],
            s_rej_commit: [0u8; 32],
            pk,
            pk_hash,
        };

        // From here on, ANY early `?` return invokes `Drop for MaskedSecretKey` and wipes everything!
        msk.s_l1 = Matrix::from_bytes(v, o, &bytes[pos..pos + vo])?;
        pos += vo;
        msk.s_r0 = Matrix::from_bytes(v, o, &bytes[pos..pos + vo])?;
        pos += vo;
        msk.s_r1 = Matrix::from_bytes(v, o, &bytes[pos..pos + vo])?;
        pos += vo;
        msk.s_rej0.copy_from_slice(&bytes[pos..pos + 32]);
        pos += 32;
        msk.s_rej1.copy_from_slice(&bytes[pos..pos + 32]);
        pos += 32;
        msk.mac_a_l = Matrix::from_bytes(DFA_CHECK_ROUNDS, v, &bytes[pos..pos + kv])?;
        pos += kv;
        msk.mac_a_r = Matrix::from_bytes(DFA_CHECK_ROUNDS, v, &bytes[pos..pos + kv])?;
        pos += kv;
        msk.mac_t_l0 = Matrix::from_bytes(DFA_CHECK_ROUNDS, o, &bytes[pos..pos + ko])?;
        pos += ko;
        msk.mac_t_l1 = Matrix::from_bytes(DFA_CHECK_ROUNDS, o, &bytes[pos..pos + ko])?;
        pos += ko;
        msk.mac_t_r0 = Matrix::from_bytes(DFA_CHECK_ROUNDS, o, &bytes[pos..pos + ko])?;
        pos += ko;
        msk.mac_t_r1 = Matrix::from_bytes(DFA_CHECK_ROUNDS, o, &bytes[pos..pos + ko])?;
        pos += ko;
        msk.mac_a_commit.copy_from_slice(&bytes[pos..pos + 32]);
        pos += 32;
        msk.s_rej_commit.copy_from_slice(&bytes[pos..pos + 32]);

        // Block zero-MAC / rank-deficient MAC downgrade attacks (Drop wipes msk on failure!)
        if msk.mac_a_l.rank() != DFA_CHECK_ROUNDS
            || msk.mac_a_r.rank() != DFA_CHECK_ROUNDS
            || msk.verify_share_mac_ct() != 0
        {
            return None;
        }
        Some(msk)
    }
}

/// Optional pre-expanded DPA-masked & DFA-authenticated Secret Key pairing `MaskedSecretKey`
/// with its pre-expanded public matrices `M_0..M_{K-1}` for zero-XOF `decaps_masked_expanded_dfa`.
/// Intentionally NOT `Clone`; internal fields are private so `msk` and `epk` cannot be desynchronized.
#[must_use]
pub struct ExpandedMaskedSecretKey {
    msk: MaskedSecretKey,
    epk: ExpandedPublicKey,
}

impl fmt::Debug for ExpandedMaskedSecretKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExpandedMaskedSecretKey")
            .field("msk", &self.msk)
            .field("ms_count", &self.epk.ms_len())
            .finish()
    }
}

impl ExpandedMaskedSecretKey {
    /// Pre-expand the public matrices `M_0..M_{K-1}` once for zero-XOF masked decapsulation.
    pub fn from_masked_secret_key(msk: MaskedSecretKey) -> Self {
        let epk = ExpandedPublicKey::from_pk(&msk.pk);
        Self { msk, epk }
    }

    #[inline]
    pub fn params(&self) -> Params {
        self.msk.params
    }

    #[inline]
    pub fn pk_hash(&self) -> &[u8; 32] {
        &self.msk.pk_hash
    }

    #[inline]
    pub fn msk(&self) -> &MaskedSecretKey {
        &self.msk
    }
}

/// Generate a fresh randomized DPA-masked & DFA-authenticated keypair using OS CSPRNG entropy.
#[cfg(feature = "std")]
pub fn keygen_masked(params: Params) -> Result<(PublicKey, MaskedSecretKey), RngError> {
    let (pk, sk) = keygen(params)?;
    let mut mask_seed = os_random_32()?;
    let msk = MaskedSecretKey::from_secret_key(&sk, &mask_seed);
    zeroize_bytes(&mut mask_seed);
    drop(sk);
    Ok((pk, msk))
}

/// Randomized first-order DPA-masked & 4-layer DFA-hardened decapsulation drawing fresh
/// blinding/masking entropy from the OS CSPRNG.
#[cfg(feature = "std")]
pub fn decaps_masked_os(
    msk: &mut MaskedSecretKey,
    ct: &Ciphertext,
) -> Result<SharedSecret, FaultError> {
    let mut ent = os_random_32().map_err(|_| FaultError::RngFailure)?;
    let res = decaps_masked_dfa(msk, ct, &ent);
    zeroize_bytes(&mut ent);
    res
}

/// Zero-XOF randomized first-order DPA-masked & 4-layer DFA-hardened decapsulation
/// using a pre-expanded `ExpandedMaskedSecretKey` + OS CSPRNG entropy.
#[cfg(feature = "std")]
pub fn decaps_masked_expanded_os(
    emsk: &mut ExpandedMaskedSecretKey,
    ct: &Ciphertext,
) -> Result<SharedSecret, FaultError> {
    let mut ent = os_random_32().map_err(|_| FaultError::RngFailure)?;
    let res = decaps_masked_expanded_dfa(emsk, ct, &ent);
    zeroize_bytes(&mut ent);
    res
}

/// Constant-time full-coverage invertible `o x o` matrix sampler in `GL_o(F_251)`:
/// computes `M = (L1 * D1 * U1) * (U2 * D2 * L2)` with unbiased nonzero diagonals in `1..=250`
/// (`ct_nonzero_fp_from_u64`), covering 100% of `GL_o(F_251)` including all Bruhat cells.
fn ct_sample_gl_o(o: usize, xof: &mut Shake256) -> Matrix {
    let sample_ldu = |xof: &mut Shake256, upper_first: bool| -> Matrix {
        let mut a = Matrix::zeros(o, o);
        let mut b = Matrix::zeros(o, o);
        let mut raw = vec![Fp::ZERO; o * o];
        xof.squeeze_fp_secret_ct(&mut raw);
        let mut buf = [0u8; 8];
        for r in 0..o {
            xof.squeeze(&mut buf);
            let d = ct_nonzero_fp_from_u64(u64::from_le_bytes(buf));
            if !upper_first {
                a.set(r, r, Fp::ONE);
                b.set(r, r, d);
                for c in 0..r {
                    a.set(r, c, raw[r * o + c]);
                }
                for c in (r + 1)..o {
                    b.set(r, c, raw[r * o + c]);
                }
            } else {
                a.set(r, r, Fp::ONE);
                b.set(r, r, d);
                for c in (r + 1)..o {
                    a.set(r, c, raw[r * o + c]);
                }
                for c in 0..r {
                    b.set(r, c, raw[r * o + c]);
                }
            }
        }
        let prod = a.mul(&b);
        a.zeroize();
        b.zeroize();
        zeroize_fp(&mut raw);
        zeroize_bytes(&mut buf);
        prod
    };

    let mut m1 = sample_ldu(xof, false);
    let mut m2 = sample_ldu(xof, true);
    let out = m1.mul(&m2);
    m1.zeroize();
    m2.zeroize();
    out
}

/// Helper: compute `S^T * C_top` (`o x n`) with zero-transpose SIMD `axpy_u32`.
fn mul_st_ctop(s_t: &Matrix, c: &Matrix, o: usize, v: usize, n: usize) -> Matrix {
    let mut out = Matrix::zeros(o, n);
    let mut acc = vec![0u32; n];
    for i in 0..o {
        let s_row = s_t.row(i);
        acc.fill(0);
        for k_idx in 0..v {
            axpy_u32(&mut acc, s_row[k_idx].value(), c.row(k_idx));
        }
        let dst = out.row_mut(i);
        for j in 0..n {
            dst[j] = Fp::from_u32(acc[j]);
        }
    }
    zeroize_u32(&mut acc);
    out
}

/// Helper: compute `T_left * S_R` (`o x o`) using transposed `sr_t` (`o x v`) and SIMD `dot_fp`.
fn mul_tleft_sr(t_mat: &Matrix, sr_t: &Matrix, o: usize, v: usize) -> Matrix {
    let mut out = Matrix::zeros(o, o);
    for i in 0..o {
        let t_left = &t_mat.row(i)[..v];
        let y_row = out.row_mut(i);
        for j in 0..o {
            y_row[j] = dot_fp(t_left, sr_t.row(j));
        }
    }
    out
}

/// Helper: compute `Pi * A` (`m_proj x k`) using SIMD `axpy_u32` (zero transpose).
fn mul_proj_mat(pi: &Matrix, a: &Matrix) -> Matrix {
    let mp = pi.rows;
    let m = pi.cols;
    let k = a.cols;
    debug_assert_eq!(a.rows, m);
    let mut out = Matrix::zeros(mp, k);
    let mut acc = vec![0u32; k];
    for r in 0..mp {
        let p_row = pi.row(r);
        acc.fill(0);
        for t in 0..m {
            axpy_u32(&mut acc, p_row[t].value(), a.row(t));
        }
        let dst = out.row_mut(r);
        for j in 0..k {
            dst[j] = Fp::from_u32(acc[j]);
        }
    }
    zeroize_u32(&mut acc);
    out
}

/// Helper: compute `Pi * vec` (`m_proj`).
fn mul_proj_vec(pi: &Matrix, vec_in: &[Fp]) -> Vec<Fp> {
    let mp = pi.rows;
    let mut out = vec![Fp::ZERO; mp];
    for r in 0..mp {
        out[r] = dot_fp(pi.row(r), vec_in);
    }
    out
}

/// Layer 2 DFA Defense: Zero-Syndrome 2-Share ISW Masked Freivalds Check (`DFA_CHECK_ROUNDS = 4`).
///
/// Verifies `(u_j^T * by0 * v_j - p0) + (u_j^T * by1 * v_j - p1) == 0` directly from the
/// 2-share blinded projection `(by0, by1)` and 2-share masked vectors `u0+u1`, `v0+v1`
/// (`Lean Theorem 41: masked_isw_freivalds_2share_exact`).
/// NEVER reconstructs `y_blind`, `lhs`, `rhs`, `u_hat ∈ O_L`, or `v_hat ∈ O_R` in plaintext!
#[allow(clippy::too_many_arguments)]
fn masked_freivalds_check_ct(
    msk: &MaskedSecretKey,
    ct: &Ciphertext,
    p_y_t: &Matrix,
    q_y: &Matrix,
    by0: &Matrix,
    by1: &Matrix,
    rng: &mut Shake256,
) -> u8 {
    let n = msk.params.n;
    let v = msk.params.v();
    let o = msk.params.o;

    let mut u_vec = vec![Fp::ZERO; o];
    let mut v_vec = vec![Fp::ZERO; o];
    let mut u_tilde = vec![Fp::ZERO; o];
    let mut v_tilde = vec![Fp::ZERO; o];
    let mut yv0 = vec![Fp::ZERO; o];
    let mut yv1 = vec![Fp::ZERO; o];
    let mut u0 = vec![Fp::ZERO; n];
    let mut u1 = vec![Fp::ZERO; n];
    let mut v0 = vec![Fp::ZERO; n];
    let mut v1 = vec![Fp::ZERO; n];
    let mut cv0 = vec![Fp::ZERO; n];
    let mut cv1 = vec![Fp::ZERO; n];
    let mut g_u = vec![Fp::ZERO; n];
    let mut g_v = vec![Fp::ZERO; n];
    let mut scalars = [Fp::ZERO; 2];

    let mut diff_acc: u8 = 0;
    for _ in 0..DFA_CHECK_ROUNDS {
        rng.squeeze_fp_secret_ct(&mut u_vec);
        rng.squeeze_fp_secret_ct(&mut v_vec);
        rng.squeeze_fp_secret_ct(&mut g_u);
        rng.squeeze_fp_secret_ct(&mut g_v);
        rng.squeeze_fp_secret_ct(&mut scalars);
        let r_f = scalars[0];
        let r_lhs = scalars[1];

        // 2-share LHS: lhs0 + lhs1 == u^T * (by0 + by1) * v (never reconstructs y_blind or lhs!)
        for r in 0..o {
            yv0[r] = dot_fp(by0.row(r), &v_vec);
            yv1[r] = dot_fp(by1.row(r), &v_vec);
        }
        let lhs0 = dot_fp(&u_vec, &yv0) + r_lhs;
        let lhs1 = dot_fp(&u_vec, &yv1) - r_lhs;

        // u_tilde = P_Y^T * u,  v_tilde = Q_Y * v (independent of C and secret keys!)
        for r in 0..o {
            u_tilde[r] = dot_fp(p_y_t.row(r), &u_vec);
            v_tilde[r] = dot_fp(q_y.row(r), &v_vec);
        }

        // True 2-share masked lifts: u0 + u1 = O_L * u_tilde, v0 + v1 = O_R * v_tilde
        for row in 0..v {
            u0[row] = dot_fp(msk.s_l0.row(row), &u_tilde) + g_u[row];
            u1[row] = dot_fp(msk.s_l1.row(row), &u_tilde) - g_u[row];
            v0[row] = dot_fp(msk.s_r0.row(row), &v_tilde) + g_v[row];
            v1[row] = dot_fp(msk.s_r1.row(row), &v_tilde) - g_v[row];
        }
        for row in 0..o {
            u0[v + row] = u_tilde[row] + g_u[v + row];
            u1[v + row] = -g_u[v + row];
            v0[v + row] = v_tilde[row] + g_v[v + row];
            v1[v + row] = -g_v[v + row];
        }

        // Multiply C by each share SEPARATELY
        for row in 0..n {
            let c_row = ct.c.row(row);
            cv0[row] = dot_fp(c_row, &v0);
            cv1[row] = dot_fp(c_row, &v1);
        }

        // ISW 2-share inner product -> zero-syndrome comparison `(lhs0 - p0) + (lhs1 - p1) == 0`
        let p0 = (dot_fp(&u0, &cv0) + r_f) + dot_fp(&u0, &cv1);
        let p1 = (dot_fp(&u1, &cv1) - r_f) + dot_fp(&u1, &cv0);
        let d0 = lhs0 - p0;
        let d1 = lhs1 - p1;

        diff_acc |= (d0 + d1).value();
    }

    zeroize_fp(&mut u_vec);
    zeroize_fp(&mut v_vec);
    zeroize_fp(&mut u_tilde);
    zeroize_fp(&mut v_tilde);
    zeroize_fp(&mut yv0);
    zeroize_fp(&mut yv1);
    zeroize_fp(&mut u0);
    zeroize_fp(&mut u1);
    zeroize_fp(&mut v0);
    zeroize_fp(&mut v1);
    zeroize_fp(&mut cv0);
    zeroize_fp(&mut cv1);
    zeroize_fp(&mut g_u);
    zeroize_fp(&mut g_v);
    zeroize_fp(&mut scalars);
    diff_acc
}

/// Internal core implementing full end-to-end 2-share DPA masking (including 2-share ISW RREF,
/// 2-share unblinding/lifting, dummy-blended secret projection) + all 4 DFA defense layers.
fn decaps_masked_dfa_inner(
    msk: &mut MaskedSecretKey,
    expanded_ms: Option<&[Matrix]>,
    ct: &Ciphertext,
    fresh_entropy: &[u8; 32],
    inject_proj_glitch: bool,
    inject_fo_skip_glitch: bool,
    inject_fo1_glitch: bool,
) -> Result<SharedSecret, FaultError> {
    let params = msk.params;
    let n = params.n;
    let v = params.v();
    let o = params.o;
    let t = params.kernel_vecs_for_solve();

    let mut mask_rng = MaskRng::new(params.id, fresh_entropy);

    // DFA Layer 1: Constant-time DPA-masked homomorphic share-MAC check BEFORE touching secrets!
    // Uses `MaskedShake256("BipOV-SREJ-MAC")` so `s_rej` is NEVER reconstructed in plaintext!
    let mac_syndrome = msk.verify_share_mac_masked(&mut mask_rng);
    if mac_syndrome != 0 {
        return Err(FaultError::ShareIntegrityFault);
    }

    let c_bytes = ct.c.to_bytes();

    // Derive fresh ephemeral masking & GL_o blinding randomness for this invocation
    let mut rng = Shake256::new();
    rng.update(b"BipOV-MASK-DECAPS");
    rng.update(&[params.id]);
    rng.update(fresh_entropy);

    // Compute implicit rejection key `(ss_rej0, ss_rej1)` via MaskedShake256 — NEVER unmask `s_rej`!
    let (mut ss_rej0, mut ss_rej1) = {
        let mut xof = MaskedShake256::new(&mut mask_rng);
        xof.update_public(b"BipOV2-REJ", &mut mask_rng);
        xof.update_public(&[params.id], &mut mask_rng);
        xof.update_public(&msk.pk_hash, &mut mask_rng);
        xof.update_masked(&msk.s_rej0, &msk.s_rej1, &mut mask_rng);
        xof.update_public(&c_bytes, &mut mask_rng);
        xof.squeeze_32(&mut mask_rng)
    };

    if ct.c.rows != n || ct.c.cols != n || ct.c.data.len() != n * n {
        let mut next_refresh = rng.squeeze_32();
        msk.refresh_shares(&next_refresh);
        zeroize_bytes(&mut next_refresh);
        let mut ss_rej_out = [0u8; 32];
        for i in 0..32 {
            ss_rej_out[i] = ss_rej0[i] ^ ss_rej1[i];
        }
        zeroize_bytes(&mut ss_rej0);
        zeroize_bytes(&mut ss_rej1);
        return Ok(SharedSecret::new(ss_rej_out));
    }

    let mut gamma_t_data = vec![Fp::ZERO; o * n];
    let mut r1_data = vec![Fp::ZERO; o * o];
    rng.squeeze_fp_secret_ct(&mut gamma_t_data);
    rng.squeeze_fp_secret_ct(&mut r1_data);
    let mut p_y = ct_sample_gl_o(o, &mut rng);
    let mut q_y = ct_sample_gl_o(o, &mut rng);
    let mut py_t = p_y.transpose();

    // Step 1 (Masked Left Projection): T^(0) + T^(1) = S_L^T C_top + C_bot
    let mut sl0_t = msk.s_l0.transpose();
    let mut sl1_t = msk.s_l1.transpose();
    let mut t0 = mul_st_ctop(&sl0_t, &ct.c, o, v, n);
    share_barrier_slice(&t0.data);
    let mut t1 = mul_st_ctop(&sl1_t, &ct.c, o, v, n);
    share_barrier_slice(&t1.data);
    for i in 0..o {
        let c_bot = ct.c.row(v + i);
        for j in 0..n {
            let g = gamma_t_data[i * n + j];
            t0.data[i * n + j] = share_barrier_fp(t0.data[i * n + j] + g);
            t1.data[i * n + j] = share_barrier_fp(t1.data[i * n + j] + c_bot[j] - g);
        }
    }
    share_barrier_slice(&t0.data);
    share_barrier_slice(&t1.data);

    // Step 2 (ISW First-Order Probing-Secure 2-Share Matrix Multiply):
    let mut sr0_t = msk.s_r0.transpose();
    let mut sr1_t = msk.s_r1.transpose();
    let mut p00 = mul_tleft_sr(&t0, &sr0_t, o, v);
    let mut p01 = mul_tleft_sr(&t0, &sr1_t, o, v);
    let mut p10 = mul_tleft_sr(&t1, &sr0_t, o, v);
    let mut p11 = mul_tleft_sr(&t1, &sr1_t, o, v);

    let mut y0 = Matrix::zeros(o, o);
    let mut y1 = Matrix::zeros(o, o);
    for i in 0..o {
        for j in 0..o {
            let idx = i * o + j;
            let r1 = r1_data[idx];
            let masked_00 = share_barrier_fp(p00.data[idx] + r1);
            let masked_11 = share_barrier_fp(p11.data[idx] - r1);
            y0.data[idx] = share_barrier_fp(masked_00 + p01.data[idx] + t0.get(i, v + j));
            y1.data[idx] = share_barrier_fp(masked_11 + p10.data[idx] + t1.get(i, v + j));
        }
    }

    // Step 3 (Full-Coverage GL_o x GL_o Multiplicative Blinding — KEPT IN 2 SHARES `(by0, by1)`!):
    let mut by0 = p_y.mul(&y0).mul(&q_y);
    share_barrier_slice(&by0.data);
    let mut by1 = p_y.mul(&y1).mul(&q_y);
    share_barrier_slice(&by1.data);
    // Refresh `(by0, by1)` with fresh matrix mask so shares are freshly independent before RREF
    for idx in 0..(o * o) {
        let r = mask_rng.next_fp();
        by0.data[idx] = share_barrier_fp(by0.data[idx] + r);
        by1.data[idx] = share_barrier_fp(by1.data[idx] - r);
    }

    // Simulated laser glitch hook (only active when explicitly requested by DFA unit tests)
    if inject_proj_glitch {
        by0.data[0] += Fp::ONE;
    }

    // DFA Layer 2: Zero-Syndrome 2-Share ISW Masked Freivalds Check on `(by0, by1)`!
    let freivalds_syndrome = masked_freivalds_check_ct(msk, ct, &py_t, &q_y, &by0, &by1, &mut rng);
    if freivalds_syndrome != 0 {
        sl0_t.zeroize(); sl1_t.zeroize(); sr0_t.zeroize(); sr1_t.zeroize();
        t0.zeroize(); t1.zeroize(); p00.zeroize(); p01.zeroize(); p10.zeroize(); p11.zeroize();
        y0.zeroize(); y1.zeroize(); by0.zeroize(); by1.zeroize();
        p_y.zeroize(); q_y.zeroize(); py_t.zeroize();
        zeroize_fp(&mut gamma_t_data); zeroize_fp(&mut r1_data);
        zeroize_bytes(&mut ss_rej0); zeroize_bytes(&mut ss_rej1);
        return Err(FaultError::ProjectionFault);
    }

    // Step 4 (FULL 2-SHARE ISW MASKED RREF — NEVER exposes `y_blind`, `rank(Y)`, or `has_ker`!):
    let (mut ns_r_b0, mut ns_r_b1, hk_r0, hk_r1) =
        ct_masked_right_nullspace_fixed(&by0, &by1, t, &mut mask_rng);
    let mut by0_t = by0.transpose();
    let mut by1_t = by1.transpose();
    let (mut ns_l_b0, mut ns_l_b1, hk_l0, hk_l1) =
        ct_masked_right_nullspace_fixed(&by0_t, &by1_t, t, &mut mask_rng);

    // Step 4B + Step 5 (2-Share Masked Unblinding & ISW Kernel Lifting):
    //   NEVER forms plaintext `w = Q_Y * wb`, `z = P_Y^T * zb`, `x = O_R * w`, or `y = O_L * z`!
    let mut xs0: Vec<Vec<Fp>> = Vec::with_capacity(t);
    let mut xs1: Vec<Vec<Fp>> = Vec::with_capacity(t);
    let mut w0 = vec![Fp::ZERO; o];
    let mut w1 = vec![Fp::ZERO; o];
    let mut w0_ref = vec![Fp::ZERO; o];
    let mut w1_ref = vec![Fp::ZERO; o];
    let mut gamma_n = vec![Fp::ZERO; n];

    for j in 0..t {
        // 2-share unblinding: w0 = Q_Y * wb0 + g_w, w1 = Q_Y * wb1 - g_w
        for r in 0..o {
            let gw = mask_rng.next_fp();
            w0[r] = dot_fp(q_y.row(r), &ns_r_b0[j]) + gw;
            w1[r] = dot_fp(q_y.row(r), &ns_r_b1[j]) - gw;
        }
        // 2-share ISW lift: x = [S_R; I_o] * (w0 + w1)
        mask_rng.fill_fp(&mut gamma_n);
        let mut x0 = vec![Fp::ZERO; n];
        let mut x1 = vec![Fp::ZERO; n];
        for row in 0..v {
            let (v0, v1) = isw_dot_ref(
                msk.s_r0.row(row),
                msk.s_r1.row(row),
                &w0,
                &w1,
                &mut w0_ref,
                &mut w1_ref,
                &mut mask_rng,
            );
            x0[row] = v0 + gamma_n[row];
            x1[row] = v1 - gamma_n[row];
        }
        for row in 0..o {
            x0[v + row] = w0[row] + gamma_n[v + row];
            x1[v + row] = w1[row] - gamma_n[v + row];
        }
        xs0.push(x0);
        xs1.push(x1);
    }

    let mut ys0: Vec<Vec<Fp>> = Vec::with_capacity(t);
    let mut ys1: Vec<Vec<Fp>> = Vec::with_capacity(t);
    for j in 0..t {
        for r in 0..o {
            let gz = mask_rng.next_fp();
            w0[r] = dot_fp(py_t.row(r), &ns_l_b0[j]) + gz;
            w1[r] = dot_fp(py_t.row(r), &ns_l_b1[j]) - gz;
        }
        mask_rng.fill_fp(&mut gamma_n);
        let mut yv0 = vec![Fp::ZERO; n];
        let mut yv1 = vec![Fp::ZERO; n];
        for row in 0..v {
            let (v0, v1) = isw_dot_ref(
                msk.s_l0.row(row),
                msk.s_l1.row(row),
                &w0,
                &w1,
                &mut w0_ref,
                &mut w1_ref,
                &mut mask_rng,
            );
            yv0[row] = v0 + gamma_n[row];
            yv1[row] = v1 - gamma_n[row];
        }
        for row in 0..o {
            yv0[v + row] = w0[row] + gamma_n[v + row];
            yv1[v + row] = w1[row] - gamma_n[v + row];
        }
        ys0.push(yv0);
        ys1.push(yv1);
    }
    zeroize_fp(&mut w0);
    zeroize_fp(&mut w1);
    zeroize_fp(&mut w0_ref);
    zeroize_fp(&mut w1_ref);

    // Step 6A (2-Share Linear System Assembly — NEVER multiplies plaintext x or y by M_i or C!):
    let tn = t * n;
    let mut acc_n = vec![0u32; n];
    let mut rhs_r0 = vec![Fp::ZERO; tn];
    let mut rhs_r1 = vec![Fp::ZERO; tn];
    for j in 0..t {
        for row in 0..n {
            let c_row = ct.c.row(row);
            rhs_r0[j * n + row] = dot_fp(c_row, &xs0[j]);
            rhs_r1[j * n + row] = dot_fp(c_row, &xs1[j]);
        }
    }
    let mut rhs_l0 = vec![Fp::ZERO; tn];
    let mut rhs_l1 = vec![Fp::ZERO; tn];
    for j in 0..t {
        acc_n.fill(0);
        for row in 0..n {
            axpy_u32(&mut acc_n, ys0[j][row].value(), ct.c.row(row));
        }
        for col in 0..n {
            rhs_l0[j * n + col] = Fp::from_u32(acc_n[col]);
        }
        acc_n.fill(0);
        for row in 0..n {
            axpy_u32(&mut acc_n, ys1[j][row].value(), ct.c.row(row));
        }
        for col in 0..n {
            rhs_l1[j * n + col] = Fp::from_u32(acc_n[col]);
        }
    }

    let mut a_r0 = Matrix::zeros(tn, params.k);
    let mut a_r1 = Matrix::zeros(tn, params.k);
    let mut a_l0 = Matrix::zeros(tn, params.k);
    let mut a_l1 = Matrix::zeros(tn, params.k);

    if let Some(ms) = expanded_ms {
        let fill_col_mat = |idx: usize,
                            m_mat: &Matrix,
                            xs_share: &[Vec<Fp>],
                            ys_share: &[Vec<Fp>],
                            a_right: &mut Matrix,
                            a_left: &mut Matrix,
                            acc_n: &mut [u32]| {
            for (j, x) in xs_share.iter().enumerate() {
                for row in 0..n {
                    a_right.set(j * n + row, idx, dot_fp(m_mat.row(row), x));
                }
            }
            for (j, yv) in ys_share.iter().enumerate() {
                acc_n.fill(0);
                for row in 0..n {
                    axpy_u32(acc_n, yv[row].value(), m_mat.row(row));
                }
                for col in 0..n {
                    a_left.set(j * n + col, idx, Fp::from_u32(acc_n[col]));
                }
            }
        };
        for idx in 0..params.k {
            fill_col_mat(idx, &ms[idx], &xs0, &ys0, &mut a_r0, &mut a_l0, &mut acc_n);
            share_barrier_slice(&a_r0.data);
            fill_col_mat(idx, &ms[idx], &xs1, &ys1, &mut a_r1, &mut a_l1, &mut acc_n);
        }
    } else {
        // Streaming Pass 1: build share-0 and share-1 columns in parallel via `std::thread::scope`
        // (preserving strict `share_barrier_slice` separation between share 0 and share 1 per worker).
        let build_masked_cols = |start: usize, end: usize| -> (usize, usize, Vec<Fp>, Vec<Fp>, Vec<Fp>, Vec<Fp>) {
            let count = end - start;
            let mut cr0 = vec![Fp::ZERO; count * tn];
            let mut cl0 = vec![Fp::ZERO; count * tn];
            let mut cr1 = vec![Fp::ZERO; count * tn];
            let mut cl1 = vec![Fp::ZERO; count * tn];
            let mut l_b = [
                vec![Fp::ZERO; v * v],
                vec![Fp::ZERO; v * v],
                vec![Fp::ZERO; v * v],
                vec![Fp::ZERO; v * v],
            ];
            let mut p_b = [
                vec![Fp::ZERO; v * o],
                vec![Fp::ZERO; v * o],
                vec![Fp::ZERO; v * o],
                vec![Fp::ZERO; v * o],
            ];
            let mut q_b = [
                vec![Fp::ZERO; o * v],
                vec![Fp::ZERO; o * v],
                vec![Fp::ZERO; o * v],
                vec![Fp::ZERO; o * v],
            ];
            let mut local_acc_n = vec![0u32; n];

            let fill_local_share = |local_idx: usize,
                                    l_buf: &[Fp],
                                    p_buf: &[Fp],
                                    q_buf: &[Fp],
                                    r_blk: &[Fp],
                                    xs_share: &[Vec<Fp>],
                                    ys_share: &[Vec<Fp>],
                                    cr: &mut [Fp],
                                    cl: &mut [Fp],
                                    local_acc_n: &mut [u32]| {
                let dst_r = &mut cr[local_idx * tn..(local_idx + 1) * tn];
                let dst_l = &mut cl[local_idx * tn..(local_idx + 1) * tn];
                for (j, x) in xs_share.iter().enumerate() {
                    let x_top = &x[..v];
                    let x_bot = &x[v..];
                    for row in 0..v {
                        let d1 = dot_fp(&l_buf[row * v..(row + 1) * v], x_top);
                        let d2 = dot_fp(&p_buf[row * o..(row + 1) * o], x_bot);
                        dst_r[j * n + row] = d1 + d2;
                    }
                    for row in 0..o {
                        let d1 = dot_fp(&q_buf[row * v..(row + 1) * v], x_top);
                        let d2 = dot_fp(&r_blk[row * o..(row + 1) * o], x_bot);
                        dst_r[j * n + v + row] = d1 + d2;
                    }
                }
                for (j, yv) in ys_share.iter().enumerate() {
                    local_acc_n.fill(0);
                    for row in 0..v {
                        let coeff = yv[row].value();
                        axpy_u32(&mut local_acc_n[..v], coeff, &l_buf[row * v..(row + 1) * v]);
                        axpy_u32(&mut local_acc_n[v..], coeff, &p_buf[row * o..(row + 1) * o]);
                    }
                    for row in 0..o {
                        let coeff = yv[v + row].value();
                        axpy_u32(&mut local_acc_n[..v], coeff, &q_buf[row * v..(row + 1) * v]);
                        axpy_u32(&mut local_acc_n[v..], coeff, &r_blk[row * o..(row + 1) * o]);
                    }
                    for col in 0..n {
                        dst_l[j * n + col] = Fp::from_u32(local_acc_n[col]);
                    }
                }
            };

            let mut idx = start;
            while idx + 3 < end {
                expand_public_blocks_x4(
                    params,
                    &msk.pk.pk_seed,
                    [idx, idx + 1, idx + 2, idx + 3],
                    &mut l_b,
                    &mut p_b,
                    &mut q_b,
                );
                for lane in 0..4 {
                    let k_i = idx + lane;
                    let r_blk = msk.pk.r_block_slice(k_i);
                    fill_local_share(k_i - start, &l_b[lane], &p_b[lane], &q_b[lane], r_blk, &xs0, &ys0, &mut cr0, &mut cl0, &mut local_acc_n);
                    share_barrier_slice(&cr0);
                    share_barrier_slice(&cl0);
                    fill_local_share(k_i - start, &l_b[lane], &p_b[lane], &q_b[lane], r_blk, &xs1, &ys1, &mut cr1, &mut cl1, &mut local_acc_n);
                }
                idx += 4;
            }
            while idx < end {
                expand_public_blocks(params, &msk.pk.pk_seed, idx, &mut l_b[0], &mut p_b[0], &mut q_b[0]);
                let r_blk = msk.pk.r_block_slice(idx);
                fill_local_share(idx - start, &l_b[0], &p_b[0], &q_b[0], r_blk, &xs0, &ys0, &mut cr0, &mut cl0, &mut local_acc_n);
                share_barrier_slice(&cr0);
                share_barrier_slice(&cl0);
                fill_local_share(idx - start, &l_b[0], &p_b[0], &q_b[0], r_blk, &xs1, &ys1, &mut cr1, &mut cl1, &mut local_acc_n);
                idx += 1;
            }
            zeroize_u32(&mut local_acc_n);
            (start, count, cr0, cl0, cr1, cl1)
        };

        let scatter_masked = |start: usize,
                              count: usize,
                              cr0: &[Fp],
                              cl0: &[Fp],
                              cr1: &[Fp],
                              cl1: &[Fp],
                              a_r0: &mut Matrix,
                              a_l0: &mut Matrix,
                              a_r1: &mut Matrix,
                              a_l1: &mut Matrix| {
            for local in 0..count {
                let col = start + local;
                let s_r0 = &cr0[local * tn..(local + 1) * tn];
                let s_l0 = &cl0[local * tn..(local + 1) * tn];
                for row in 0..tn {
                    a_r0.set(row, col, s_r0[row]);
                    a_l0.set(row, col, s_l0[row]);
                }
            }
            share_barrier_slice(&a_r0.data);
            share_barrier_slice(&a_l0.data);
            for local in 0..count {
                let col = start + local;
                let s_r1 = &cr1[local * tn..(local + 1) * tn];
                let s_l1 = &cl1[local * tn..(local + 1) * tn];
                for row in 0..tn {
                    a_r1.set(row, col, s_r1[row]);
                    a_l1.set(row, col, s_l1[row]);
                }
            }
        };

        #[cfg(feature = "parallel")]
        {
            let nthreads = effective_threads(params.k);
            if nthreads > 1 {
                let chunk = chunk_4aligned(params.k, nthreads);
                let f = &build_masked_cols;
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(nthreads);
                    let mut start = 0;
                    while start < params.k {
                        let end = core::cmp::min(start + chunk, params.k);
                        handles.push(s.spawn(move || f(start, end)));
                        start = end;
                    }
                    for h in handles {
                        let (st, cnt, mut cr0, mut cl0, mut cr1, mut cl1) =
                            h.join().expect("MaskedDecaps Pass1 worker panicked");
                        scatter_masked(st, cnt, &cr0, &cl0, &cr1, &cl1, &mut a_r0, &mut a_l0, &mut a_r1, &mut a_l1);
                        zeroize_fp(&mut cr0);
                        zeroize_fp(&mut cl0);
                        zeroize_fp(&mut cr1);
                        zeroize_fp(&mut cl1);
                    }
                });
            } else {
                let (st, cnt, mut cr0, mut cl0, mut cr1, mut cl1) = build_masked_cols(0, params.k);
                scatter_masked(st, cnt, &cr0, &cl0, &cr1, &cl1, &mut a_r0, &mut a_l0, &mut a_r1, &mut a_l1);
                zeroize_fp(&mut cr0);
                zeroize_fp(&mut cl0);
                zeroize_fp(&mut cr1);
                zeroize_fp(&mut cl1);
            }
        }

        #[cfg(not(feature = "parallel"))]
        {
            let (st, cnt, mut cr0, mut cl0, mut cr1, mut cl1) = build_masked_cols(0, params.k);
            scatter_masked(st, cnt, &cr0, &cl0, &cr1, &cl1, &mut a_r0, &mut a_l0, &mut a_r1, &mut a_l1);
            zeroize_fp(&mut cr0);
            zeroize_fp(&mut cl0);
            zeroize_fp(&mut cr1);
            zeroize_fp(&mut cl1);
        }
    }

    // Step 6B (Attack-41 Patch — Consistent Dummy Projection + Unrecombined 2-Share-RHS Solve):
    //   Computes:
    //     A_eff      = has_ker * (Pi * A)   + (1 - has_ker) * D_A   (uniform full-rank on ALL CTs!),
    //     (b0, b1)   = has_ker * (Pi * rhs) + (1 - has_ker) * (D_A * r_dummy)  (NEVER recombined!).
    //   `Matrix::ct_solve_masked_rhs` pivots ONLY on `A_eff`, applies row ops separately to `b0`
    //   and `b1`, never inspects consistency of rows `K..m_proj`, and returns refreshed uniform
    //   2-share `(r_hat0, r_hat1)` directly — closing BOTH the `solve_ok` consistency oracle AND
    //   the unmasked `r_hat1` DPA oracle (Attack 41)!
    let m_proj = core::cmp::min(tn, params.k + PROJ_EXTRA_ROWS);
    let mut pi_r_data = vec![Fp::ZERO; m_proj * tn];
    let mut pi_l_data = vec![Fp::ZERO; m_proj * tn];
    let mut d_a_r = vec![Fp::ZERO; m_proj * params.k];
    let mut d_a_l = vec![Fp::ZERO; m_proj * params.k];
    let mut r_dummy_r = vec![Fp::ZERO; params.k];
    let mut r_dummy_l = vec![Fp::ZERO; params.k];
    let mut mask_a_r = vec![Fp::ZERO; m_proj * params.k];
    let mut mask_a_l = vec![Fp::ZERO; m_proj * params.k];
    let mut mask_b_r = vec![Fp::ZERO; m_proj];
    let mut mask_b_l = vec![Fp::ZERO; m_proj];
    mask_rng.fill_fp(&mut pi_r_data);
    mask_rng.fill_fp(&mut pi_l_data);
    mask_rng.fill_fp(&mut d_a_r);
    mask_rng.fill_fp(&mut d_a_l);
    mask_rng.fill_fp(&mut r_dummy_r);
    mask_rng.fill_fp(&mut r_dummy_l);
    mask_rng.fill_fp(&mut mask_a_r);
    mask_rng.fill_fp(&mut mask_a_l);
    mask_rng.fill_fp(&mut mask_b_r);
    mask_rng.fill_fp(&mut mask_b_l);

    // Consistent dummy RHS: d_b = D_A * r_dummy
    let mut d_b_r = vec![Fp::ZERO; m_proj];
    let mut d_b_l = vec![Fp::ZERO; m_proj];
    for r in 0..m_proj {
        let row_r = &d_a_r[r * params.k..(r + 1) * params.k];
        let row_l = &d_a_l[r * params.k..(r + 1) * params.k];
        d_b_r[r] = dot_fp(row_r, &r_dummy_r);
        d_b_l[r] = dot_fp(row_l, &r_dummy_l);
    }
    let mut pi_r = Matrix::from_vec(m_proj, tn, pi_r_data);
    let mut pi_l = Matrix::from_vec(m_proj, tn, pi_l_data);

    let mut ap_r0 = mul_proj_mat(&pi_r, &a_r0);
    let mut ap_r1 = mul_proj_mat(&pi_r, &a_r1);
    let mut bp_r0 = mul_proj_vec(&pi_r, &rhs_r0);
    let mut bp_r1 = mul_proj_vec(&pi_r, &rhs_r1);

    let mut ap_l0 = mul_proj_mat(&pi_l, &a_l0);
    let mut ap_l1 = mul_proj_mat(&pi_l, &a_l1);
    let mut bp_l0 = mul_proj_vec(&pi_l, &rhs_l0);
    let mut bp_l1 = mul_proj_vec(&pi_l, &rhs_l1);

    // Refresh `hk_r` and `hk_l` shares before multiplying by `(ap, bp)` and `(1 - hk) * D`
    let r_hr = mask_rng.next_fp();
    let hkr0 = share_barrier_fp(hk_r0 + r_hr);
    let hkr1 = share_barrier_fp(hk_r1 - r_hr);
    let nhkr0 = share_barrier_fp(Fp::ONE - hkr0);
    let nhkr1 = share_barrier_fp(-hkr1);

    let r_hl = mask_rng.next_fp();
    let hkl0 = share_barrier_fp(hk_l0 + r_hl);
    let hkl1 = share_barrier_fp(hk_l1 - r_hl);
    let nhkl0 = share_barrier_fp(Fp::ONE - hkl0);
    let nhkl1 = share_barrier_fp(-hkl1);

    let mut ap_r = Matrix::zeros(m_proj, params.k);
    let mut ap_l = Matrix::zeros(m_proj, params.k);
    for i in 0..(m_proj * params.k) {
        let s0r = share_barrier_fp((hkr0 * ap_r0.data[i] + mask_a_r[i]) + hkr0 * ap_r1.data[i] + nhkr0 * d_a_r[i]);
        let s1r = share_barrier_fp((hkr1 * ap_r1.data[i] - mask_a_r[i]) + hkr1 * ap_r0.data[i] + nhkr1 * d_a_r[i]);
        ap_r.data[i] = s0r + s1r;

        let s0l = share_barrier_fp((hkl0 * ap_l0.data[i] + mask_a_l[i]) + hkl0 * ap_l1.data[i] + nhkl0 * d_a_l[i]);
        let s1l = share_barrier_fp((hkl1 * ap_l1.data[i] - mask_a_l[i]) + hkl1 * ap_l0.data[i] + nhkl1 * d_a_l[i]);
        ap_l.data[i] = s0l + s1l;
    }

    // Keep `(bp_eff_r0, bp_eff_r1)` and `(bp_eff_l0, bp_eff_l1)` in 2 additive shares — NEVER recombine!
    let mut bp_eff_r0 = vec![Fp::ZERO; m_proj];
    let mut bp_eff_r1 = vec![Fp::ZERO; m_proj];
    let mut bp_eff_l0 = vec![Fp::ZERO; m_proj];
    let mut bp_eff_l1 = vec![Fp::ZERO; m_proj];
    for r in 0..m_proj {
        bp_eff_r0[r] = share_barrier_fp((hkr0 * bp_r0[r] + mask_b_r[r]) + hkr0 * bp_r1[r] + nhkr0 * d_b_r[r]);
        bp_eff_r1[r] = share_barrier_fp((hkr1 * bp_r1[r] - mask_b_r[r]) + hkr1 * bp_r0[r] + nhkr1 * d_b_r[r]);

        bp_eff_l0[r] = share_barrier_fp((hkl0 * bp_l0[r] + mask_b_l[r]) + hkl0 * bp_l1[r] + nhkl0 * d_b_l[r]);
        bp_eff_l1[r] = share_barrier_fp((hkl1 * bp_l1[r] - mask_b_l[r]) + hkl1 * bp_l0[r] + nhkl1 * d_b_l[r]);
    }

    // Solve directly into 2-share `(r_hat1_0, r_hat1_1)` and `(r_hat2_0, r_hat2_1)` without consistency check!
    let (mut r_hat1_0, mut r_hat1_1, rank_ok1) =
        Matrix::ct_solve_masked_rhs(&ap_r, &bp_eff_r0, &bp_eff_r1);
    let (mut r_hat2_0, mut r_hat2_1, rank_ok2) =
        Matrix::ct_solve_masked_rhs(&ap_l, &bp_eff_l0, &bp_eff_l1);
    // Fresh additive share refresh on `(r_hat1, r_hat2)`
    for i in 0..params.k {
        let g1 = mask_rng.next_fp();
        r_hat1_0[i] = share_barrier_fp(r_hat1_0[i] + g1);
        r_hat1_1[i] = share_barrier_fp(r_hat1_1[i] - g1);
        let g2 = mask_rng.next_fp();
        r_hat2_0[i] = share_barrier_fp(r_hat2_0[i] + g2);
        r_hat2_1[i] = share_barrier_fp(r_hat2_1[i] - g2);
    }

    // Fused 2-Share XOF Pass 2 for both FO re-encryption checks (share 0 and share 1 separated by barriers!)
    let (mut sum1_0, mut sum1_1, mut sum2_0, mut sum2_1) = if let Some(ms) = expanded_ms {
        assert_eq!(ms.len(), params.k, "expanded public key matrix count mismatch");
        let mut a10 = vec![0u32; n * n];
        let mut a11 = vec![0u32; n * n];
        let mut a20 = vec![0u32; n * n];
        let mut a21 = vec![0u32; n * n];
        for idx in 0..params.k {
            axpy_u32(&mut a10, r_hat1_0[idx].value(), &ms[idx].data);
            axpy_u32(&mut a20, r_hat2_0[idx].value(), &ms[idx].data);
            core::hint::black_box(&a10);
            core::hint::black_box(&a20);
            axpy_u32(&mut a11, r_hat1_1[idx].value(), &ms[idx].data);
            axpy_u32(&mut a21, r_hat2_1[idx].value(), &ms[idx].data);
            core::hint::black_box(&a11);
            core::hint::black_box(&a21);
        }
        let m10 = Matrix::from_vec(n, n, a10.iter().map(|&x| Fp::from_u32(x)).collect());
        let m20 = Matrix::from_vec(n, n, a20.iter().map(|&x| Fp::from_u32(x)).collect());
        share_barrier_slice(&m10.data);
        share_barrier_slice(&m20.data);
        let m11 = Matrix::from_vec(n, n, a11.iter().map(|&x| Fp::from_u32(x)).collect());
        let m21 = Matrix::from_vec(n, n, a21.iter().map(|&x| Fp::from_u32(x)).collect());
        zeroize_u32(&mut a10);
        zeroize_u32(&mut a11);
        zeroize_u32(&mut a20);
        zeroize_u32(&mut a21);
        (m10, m11, m20, m21)
    } else {
        compute_four_linear_combinations(&msk.pk, &r_hat1_0, &r_hat1_1, &r_hat2_0, &r_hat2_1)
    };

    // Full 1st-Order Masked FO Pass-2 Verification:
    //   1. Exact 64-way bitsliced A2B: `(r_hat0, r_hat1) -> (r_b0, r_b1)`
    //   2. `MaskedShake256("BipOV2-E" || id || pk_hash || r_b)` + exact `b2a_u64_mod251` -> `(U0, U1), (V0, V1)`
    //   3. 2-Share ISW matrix multiply `D = U' * V'^T - (C - sum_rm)` -> `(d0, d1)`
    //   4. Exact 64-way bitsliced zero-check + 32-byte XOR poison -> `((fo_ok0, fo_ok1), (poison0, poison1))`
    #[allow(clippy::type_complexity)]
    let verify_one_masked = |r0: &[Fp],
                             r1: &[Fp],
                             sum0: &Matrix,
                             sum1: &Matrix,
                             mrng: &mut MaskRng|
     -> (Vec<u8>, Vec<u8>, u8, u8, u8, u8, [u8; 32], [u8; 32]) {
        let (r_b0, r_b1) = a2b_fp251_slice(r0, r1, mrng);

        // Derive 2-share `(U0, U1)` and `(V0, V1)` via MaskedShake256("BipOV2-E") + b2a_u64_mod251
        let mut xof = MaskedShake256::new(mrng);
        xof.update_public(b"BipOV2-E", mrng);
        xof.update_public(&[params.id], mrng);
        xof.update_public(&msk.pk_hash, mrng);
        xof.update_masked(&r_b0, &r_b1, mrng);

        let mut u0_data = vec![Fp::ZERO; n * params.r_e];
        let mut u1_data = vec![Fp::ZERO; n * params.r_e];
        xof.squeeze_fp_secret_masked(&mut u0_data, &mut u1_data, mrng);
        let mut u0 = Matrix::from_vec(n, params.r_e, u0_data);
        let mut u1 = Matrix::from_vec(n, params.r_e, u1_data);

        let mut v0_data = vec![Fp::ZERO; n * params.r_e];
        let mut v1_data = vec![Fp::ZERO; n * params.r_e];
        xof.squeeze_fp_secret_masked(&mut v0_data, &mut v1_data, mrng);
        let mut v0 = Matrix::from_vec(n, params.r_e, v0_data);
        let mut v1 = Matrix::from_vec(n, params.r_e, v1_data);

        // 2-Share `E_hat = C - (sum0 + sum1)` with fresh additive refresh
        let mut e_hat0 = vec![Fp::ZERO; n * n];
        let mut e_hat1 = vec![Fp::ZERO; n * n];
        for i in 0..(n * n) {
            let g = mrng.next_fp();
            e_hat0[i] = share_barrier_fp(ct.c.data[i] - sum0.data[i] + g);
            e_hat1[i] = share_barrier_fp(-sum1.data[i] - g);
        }

        // 2-Share ISW `D = (U0 + U1)(V0 + V1)^T - (e_hat0 + e_hat1)`
        let mut q00 = u0.mul_rhs_transpose(&v0);
        share_barrier_slice(&q00.data);
        let mut q01 = u0.mul_rhs_transpose(&v1);
        share_barrier_slice(&q01.data);
        let mut q10 = u1.mul_rhs_transpose(&v0);
        share_barrier_slice(&q10.data);
        let mut q11 = u1.mul_rhs_transpose(&v1);
        share_barrier_slice(&q11.data);

        let mut d0 = vec![Fp::ZERO; n * n];
        let mut d1 = vec![Fp::ZERO; n * n];
        for i in 0..(n * n) {
            let r_e = mrng.next_fp();
            d0[i] = share_barrier_fp(((q00.data[i] + r_e) + q01.data[i]) - e_hat0[i]);
            d1[i] = share_barrier_fp(((q11.data[i] - r_e) + q10.data[i]) - e_hat1[i]);
        }

        // Exact bitsliced zero-check (with independent redundant duplicate) and 2-share Boolean poison
        let ((fo0, fo1), (fod0, fod1), (p0, p1)) = a2b_fp251_zero_and_poison(&d0, &d1, mrng);

        u0.zeroize(); u1.zeroize(); v0.zeroize(); v1.zeroize();
        q00.zeroize(); q01.zeroize(); q10.zeroize(); q11.zeroize();
        zeroize_fp(&mut e_hat0); zeroize_fp(&mut e_hat1);
        zeroize_fp(&mut d0); zeroize_fp(&mut d1);
        (r_b0, r_b1, fo0, fo1, fod0, fod1, p0, p1)
    };

    let (mut rb1_0, mut rb1_1, fo1_0_raw, fo1_1, fo1_d0, fo1_d1, mut p1_0, mut p1_1) =
        verify_one_masked(&r_hat1_0, &r_hat1_1, &sum1_0, &sum1_1, &mut mask_rng);
    let (mut rb2_0, mut rb2_1, fo2_0, fo2_1, fo2_d0, fo2_d1, mut p2_0, mut p2_1) =
        verify_one_masked(&r_hat2_0, &r_hat2_1, &sum2_0, &sum2_1, &mut mask_rng);
    sum1_0.zeroize(); sum1_1.zeroize();
    sum2_0.zeroize(); sum2_1.zeroize();

    // Attack-69 DFA Layer 3A — Zero-syndrome redundant FO-check consistency BEFORE multiplying by `hkr/hkl`!
    // Unfaulted execution ALWAYS yields `fo_glitch_syn == 0` (zero 1st-order leak); a single-bit laser
    // glitch flipping `fo1_0` yields `fo_glitch_syn == 1` identically on BOTH HIT and MISS!
    let fo1_0 = if inject_fo1_glitch { fo1_0_raw ^ 1 } else { fo1_0_raw };
    let fm1 = (mask_rng.next_u64() & 1) as u8;
    let fs1_0 = share_barrier_u8(fo1_0 ^ fo1_d0 ^ fm1);
    let fs1_1 = share_barrier_u8(fo1_1 ^ fo1_d1 ^ fm1);
    let fm2 = (mask_rng.next_u64() & 1) as u8;
    let fs2_0 = share_barrier_u8(fo2_0 ^ fo2_d0 ^ fm2);
    let fs2_1 = share_barrier_u8(fo2_1 ^ fo2_d1 ^ fm2);
    let fo_glitch_syn = ((fs1_0 ^ fs1_1) | (fs2_0 ^ fs2_1)) & 1;

    // Fully masked 1-bit Boolean combination:
    //   ok1 = hkr & fo1 & (rank_ok1 & 1), ok2 = hkl & fo2 & (rank_ok2 & 1), any_ok = ok1 | ok2
    //   NEVER unmasks `hkr`, `hkl`, `fo1`, `fo2`, `ok1`, `ok2`, or `any_ok`!
    let (hkr_b0, hkr_b1) = a2b_fp251_bit(hkr0, hkr1, &mut mask_rng);
    let (hkl_b0, hkl_b1) = a2b_fp251_bit(hkl0, hkl1, &mut mask_rng);
    let r1_bit = (rank_ok1 & 1) as u64;
    let r2_bit = (rank_ok2 & 1) as u64;

    let (ok1_u0, ok1_u1) = sec_and_u64(
        (hkr_b0 as u64) & r1_bit,
        (hkr_b1 as u64) & r1_bit,
        fo1_0 as u64,
        fo1_1 as u64,
        mask_rng.next_u64(),
    );
    let (ok2_u0, ok2_u1) = sec_and_u64(
        (hkl_b0 as u64) & r2_bit,
        (hkl_b1 as u64) & r2_bit,
        fo2_0 as u64,
        fo2_1 as u64,
        mask_rng.next_u64(),
    );
    let (any_u0, any_u1) = sec_or_u64(ok1_u0, ok1_u1, ok2_u0, ok2_u1, mask_rng.next_u64());

    let ok1_m0 = share_barrier_u8(0u8.wrapping_sub((ok1_u0 & 1) as u8));
    let ok1_m1 = share_barrier_u8(0u8.wrapping_sub((ok1_u1 & 1) as u8));
    let any_m0 = share_barrier_u8(0u8.wrapping_sub((any_u0 & 1) as u8));
    let any_m1 = share_barrier_u8(0u8.wrapping_sub((any_u1 & 1) as u8));
    let not_any_m0 = share_barrier_u8(!any_m0);
    let not_any_m1 = share_barrier_u8(any_m1);

    // DFA Layer 3B — Masked Infective binding of `r_infected = (r_inf0, r_inf1)`
    let (mut r_sel0, mut r_sel1) =
        sec_mux_bytes(ok1_m0, ok1_m1, &rb1_0, &rb1_1, &rb2_0, &rb2_1, &mut mask_rng);
    let (mut psel0, mut psel1) =
        sec_mux_32(ok1_m0, ok1_m1, &p1_0, &p1_1, &p2_0, &p2_1, &mut mask_rng);
    let syn_pub = mac_syndrome | freivalds_syndrome | 0u8.wrapping_sub(fo_glitch_syn);
    let mut r_inf0 = vec![0u8; params.k];
    let mut r_inf1 = vec![0u8; params.k];
    for i in 0..params.k {
        r_inf0[i] = share_barrier_u8(r_sel0[i] ^ psel0[i & 31] ^ not_any_m0 ^ syn_pub);
        r_inf1[i] = share_barrier_u8(r_sel1[i] ^ psel1[i & 31] ^ not_any_m1);
    }

    // Masked `SHAKE256("BipOV2-SS" || id || pk_hash || r_infected || c_bytes)` -> `(ss_ok0, ss_ok1)`
    let (mut ss_ok0, mut ss_ok1) = {
        let mut xof = MaskedShake256::new(&mut mask_rng);
        xof.update_public(b"BipOV2-SS", &mut mask_rng);
        xof.update_public(&[params.id], &mut mask_rng);
        xof.update_public(&msk.pk_hash, &mut mask_rng);
        xof.update_masked(&r_inf0, &r_inf1, &mut mask_rng);
        xof.update_public(&c_bytes, &mut mask_rng);
        xof.squeeze_32(&mut mask_rng)
    };

    // DFA Layer 3C — Redundant Dual Complementary Masked `SecMux_32` Selection
    let (any_a0, any_a1) = if inject_fo_skip_glitch {
        (0xFFu8, 0x00u8)
    } else {
        (any_m0, any_m1)
    };
    let (mut out_a0, mut out_a1) =
        sec_mux_32(any_a0, any_a1, &ss_ok0, &ss_ok1, &ss_rej0, &ss_rej1, &mut mask_rng);
    let (mut out_b0, mut out_b1) =
        sec_mux_32(not_any_m0, not_any_m1, &ss_rej0, &ss_rej1, &ss_ok0, &ss_ok1, &mut mask_rng);

    // Recombine ONLY the final 32-byte public return value at the exit boundary!
    let mut out_a = [0u8; 32];
    let mut out_b = [0u8; 32];
    for i in 0..32 {
        out_a[i] = out_a0[i] ^ out_a1[i];
        out_b[i] = out_b0[i] ^ out_b1[i];
    }

    // Re-verify homomorphic share MAC (masked!) before refreshing (catches late faults without unmasking s_rej!)
    let late_mac = msk.verify_share_mac_masked(&mut mask_rng);
    let sel_mismatch = !ct_eq_bytes(&out_a, &out_b) || fo_glitch_syn != 0;

    // Refresh persistent secret shares (and shared MAC tags) before returning!
    let mut next_refresh = rng.squeeze_32();
    if late_mac == 0 && !sel_mismatch {
        msk.refresh_shares(&next_refresh);
    }

    // Complete volatile scrubbing of every ephemeral secret, share, projection, and accumulator
    sl0_t.zeroize(); sl1_t.zeroize(); sr0_t.zeroize(); sr1_t.zeroize();
    t0.zeroize(); t1.zeroize(); p00.zeroize(); p01.zeroize(); p10.zeroize(); p11.zeroize();
    y0.zeroize(); y1.zeroize(); by0.zeroize(); by1.zeroize(); by0_t.zeroize(); by1_t.zeroize();
    p_y.zeroize(); q_y.zeroize(); py_t.zeroize();
    a_r0.zeroize(); a_r1.zeroize(); a_l0.zeroize(); a_l1.zeroize();
    pi_r.zeroize(); pi_l.zeroize();
    ap_r0.zeroize(); ap_r1.zeroize(); ap_l0.zeroize(); ap_l1.zeroize();
    ap_r.zeroize(); ap_l.zeroize();
    zeroize_fp(&mut gamma_t_data); zeroize_fp(&mut r1_data); zeroize_fp(&mut gamma_n);
    zeroize_fp(&mut d_a_r); zeroize_fp(&mut d_a_l);
    zeroize_fp(&mut d_b_r); zeroize_fp(&mut d_b_l);
    zeroize_fp(&mut r_dummy_r); zeroize_fp(&mut r_dummy_l);
    zeroize_fp(&mut mask_a_r); zeroize_fp(&mut mask_a_l);
    zeroize_fp(&mut mask_b_r); zeroize_fp(&mut mask_b_l);
    zeroize_fp(&mut r_hat1_0); zeroize_fp(&mut r_hat1_1);
    zeroize_fp(&mut r_hat2_0); zeroize_fp(&mut r_hat2_1);
    zeroize_fp(&mut rhs_r0); zeroize_fp(&mut rhs_r1);
    zeroize_fp(&mut rhs_l0); zeroize_fp(&mut rhs_l1);
    zeroize_fp(&mut bp_r0); zeroize_fp(&mut bp_r1);
    zeroize_fp(&mut bp_eff_r0); zeroize_fp(&mut bp_eff_r1);
    zeroize_fp(&mut bp_l0); zeroize_fp(&mut bp_l1);
    zeroize_fp(&mut bp_eff_l0); zeroize_fp(&mut bp_eff_l1);
    zeroize_u32(&mut acc_n);
    for mut x in xs0 { zeroize_fp(&mut x); }
    for mut x in xs1 { zeroize_fp(&mut x); }
    for mut yv in ys0 { zeroize_fp(&mut yv); }
    for mut yv in ys1 { zeroize_fp(&mut yv); }
    for mut w in ns_r_b0.drain(..) { zeroize_fp(&mut w); }
    for mut w in ns_r_b1.drain(..) { zeroize_fp(&mut w); }
    for mut z in ns_l_b0.drain(..) { zeroize_fp(&mut z); }
    for mut z in ns_l_b1.drain(..) { zeroize_fp(&mut z); }
    zeroize_bytes(&mut rb1_0); zeroize_bytes(&mut rb1_1);
    zeroize_bytes(&mut rb2_0); zeroize_bytes(&mut rb2_1);
    zeroize_bytes(&mut r_sel0); zeroize_bytes(&mut r_sel1);
    zeroize_bytes(&mut r_inf0); zeroize_bytes(&mut r_inf1);
    zeroize_bytes(&mut p1_0); zeroize_bytes(&mut p1_1);
    zeroize_bytes(&mut p2_0); zeroize_bytes(&mut p2_1);
    zeroize_bytes(&mut psel0); zeroize_bytes(&mut psel1);
    zeroize_bytes(&mut ss_ok0); zeroize_bytes(&mut ss_ok1);
    zeroize_bytes(&mut ss_rej0); zeroize_bytes(&mut ss_rej1);
    zeroize_bytes(&mut out_a0); zeroize_bytes(&mut out_a1);
    zeroize_bytes(&mut out_b0); zeroize_bytes(&mut out_b1);
    zeroize_bytes(&mut out_b); zeroize_bytes(&mut next_refresh);

    if late_mac != 0 {
        return Err(FaultError::ShareIntegrityFault);
    }
    if sel_mismatch {
        return Err(FaultError::FinalizationFault);
    }
    Ok(SharedSecret::new(out_a))
}

/// First-order DPA-masked & 4-layer DFA-hardened decapsulation returning
/// `Result<SharedSecret, FaultError>` (surfaces hardware/RAM/control-flow faults explicitly).
pub fn decaps_masked_dfa(
    msk: &mut MaskedSecretKey,
    ct: &Ciphertext,
    fresh_entropy: &[u8; 32],
) -> Result<SharedSecret, FaultError> {
    decaps_masked_dfa_inner(msk, None, ct, fresh_entropy, false, false, false)
}

/// Zero-XOF first-order DPA-masked & 4-layer DFA-hardened decapsulation using a
/// pre-expanded `ExpandedMaskedSecretKey` (100% bit-exact to `decaps_masked_dfa`).
pub fn decaps_masked_expanded_dfa(
    emsk: &mut ExpandedMaskedSecretKey,
    ct: &Ciphertext,
    fresh_entropy: &[u8; 32],
) -> Result<SharedSecret, FaultError> {
    decaps_masked_dfa_inner(&mut emsk.msk, Some(emsk.epk.ms_slice()), ct, fresh_entropy, false, false, false)
}

/// Convenience infallible wrapper matching `kem::decaps` signature: returns the bit-exact
/// shared secret when unfaulted, or a freshly domain-separated rejection key on fault.
pub fn decaps_masked(
    msk: &mut MaskedSecretKey,
    ct: &Ciphertext,
    fresh_entropy: &[u8; 32],
) -> SharedSecret {
    match decaps_masked_dfa(msk, ct, fresh_entropy) {
        Ok(ss) => ss,
        Err(_) => {
            let c_bytes = ct.c.to_bytes();
            SharedSecret::new(shake256_32(
                b"BipOV2-FAULT-REJ",
                &[&[msk.params.id], &msk.pk_hash, fresh_entropy, &c_bytes],
            ))
        }
    }
}

/// Convenience infallible wrapper for zero-XOF `ExpandedMaskedSecretKey` decapsulation.
pub fn decaps_masked_expanded(
    emsk: &mut ExpandedMaskedSecretKey,
    ct: &Ciphertext,
    fresh_entropy: &[u8; 32],
) -> SharedSecret {
    match decaps_masked_expanded_dfa(emsk, ct, fresh_entropy) {
        Ok(ss) => ss,
        Err(_) => {
            let c_bytes = ct.c.to_bytes();
            SharedSecret::new(shake256_32(
                b"BipOV2-FAULT-REJ",
                &[&[emsk.msk.params.id], &emsk.msk.pk_hash, fresh_entropy, &c_bytes],
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kem::{decaps, encaps_deterministic, keygen_deterministic};

    #[test]
    fn test_masked_rref_matches_unmasked_reference() {
        let mut xof = Shake256::new();
        xof.update(b"masked-rref-unit-test");
        let mut mask_rng = MaskRng::new(0, &[0x42u8; 32]);

        // 1. Rank-deficient 12 x 12 matrix of rank 8 -> nullity 4 -> has_any == 1, 3 indep kernel vecs
        let mut u_d = vec![Fp::ZERO; 12 * 8];
        let mut v_d = vec![Fp::ZERO; 8 * 12];
        xof.squeeze_fp_public(&mut u_d);
        xof.squeeze_fp_public(&mut v_d);
        let y = Matrix::from_vec(12, 8, u_d).mul(&Matrix::from_vec(8, 12, v_d));
        let mut r_d = vec![Fp::ZERO; 12 * 12];
        mask_rng.fill_fp(&mut r_d);
        let y0 = Matrix::from_vec(12, 12, r_d);
        let y1 = Matrix::from_vec(
            12,
            12,
            y.data.iter().zip(&y0.data).map(|(&a, &b)| a - b).collect(),
        );
        let (ns0, ns1, hk0, hk1) = ct_masked_right_nullspace_fixed(&y0, &y1, 3, &mut mask_rng);
        assert_eq!(hk0 + hk1, Fp::ONE);
        let mut ns_mat = Matrix::zeros(3, 12);
        for s in 0..3 {
            let w: Vec<Fp> = ns0[s].iter().zip(&ns1[s]).map(|(&a, &b)| a + b).collect();
            let prod = y.mul(&Matrix::from_vec(12, 1, w.clone()));
            assert!(prod.data.iter().all(|e| e.value() == 0), "masked kernel vec failed Y*w==0!");
            for c in 0..12 {
                ns_mat.set(s, c, w[c]);
            }
        }
        assert_eq!(ns_mat.rank(), 3);

        // 2. Full-rank 10 x 10 matrix -> nullity 0 -> has_any == 0, all zero vectors
        let mut full_d = vec![Fp::ZERO; 10 * 10];
        let full = loop {
            xof.squeeze_fp_public(&mut full_d);
            let m = Matrix::from_vec(10, 10, full_d.clone());
            if m.rank() == 10 {
                break m;
            }
        };
        let mut rf_d = vec![Fp::ZERO; 10 * 10];
        mask_rng.fill_fp(&mut rf_d);
        let f0 = Matrix::from_vec(10, 10, rf_d);
        let f1 = Matrix::from_vec(
            10,
            10,
            full.data.iter().zip(&f0.data).map(|(&a, &b)| a - b).collect(),
        );
        let (fns0, fns1, fhk0, fhk1) = ct_masked_right_nullspace_fixed(&f0, &f1, 3, &mut mask_rng);
        assert_eq!(fhk0 + fhk1, Fp::ZERO);
        for s in 0..3 {
            for c in 0..10 {
                assert_eq!(fns0[s][c] + fns1[s][c], Fp::ZERO);
            }
        }

        // 3. Pass-3 Regression: Rank-(n-1) matrix (nullity == 1 < t=3) -> has_t MUST be 0!
        //    This proves chosen rank-o ciphertexts hitting nullity == 1 blend to the dummy
        //    inconsistent system (`solve_ok1 == 0x00`), closing the K = v consistency oracle!
        let mut u9 = vec![Fp::ZERO; 10 * 9];
        let mut v9 = vec![Fp::ZERO; 9 * 10];
        let r9 = loop {
            xof.squeeze_fp_public(&mut u9);
            xof.squeeze_fp_public(&mut v9);
            let m = Matrix::from_vec(10, 9, u9.clone()).mul(&Matrix::from_vec(9, 10, v9.clone()));
            if m.rank() == 9 {
                break m;
            }
        };
        let mut r9_d = vec![Fp::ZERO; 10 * 10];
        mask_rng.fill_fp(&mut r9_d);
        let m9_0 = Matrix::from_vec(10, 10, r9_d);
        let m9_1 = Matrix::from_vec(
            10,
            10,
            r9.data.iter().zip(&m9_0.data).map(|(&a, &b)| a - b).collect(),
        );
        let (_ns9_0, _ns9_1, hk9_0, hk9_1) =
            ct_masked_right_nullspace_fixed(&m9_0, &m9_1, 3, &mut mask_rng);
        assert_eq!(
            hk9_0 + hk9_1,
            Fp::ZERO,
            "nullity == 1 < t=3 MUST yield has_t == 0 to close Pass-3 consistency oracle!"
        );
    }

    #[test]
    fn test_masked_decaps_bit_exact_and_share_refresh() {
        for &params in &[Params::TOY, Params::BIPOV_128] {
            let seed = shake256_32(b"masked-test-key", &[&[params.id]]);
            let (pk, sk) = keygen_deterministic(params, &seed);
            let init_mask = shake256_32(b"masked-init", &[&[params.id]]);
            let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);

            assert_ne!(msk.s_l0.data, sk.s_l.data);
            assert_ne!(msk.s_r0.data, sk.s_r.data);
            assert_eq!(msk.verify_share_mac_ct(), 0);
            // Verify dense L4 * U4 MAC matrix covers row 0 across ALL 4 MAC rows!
            for r in 0..DFA_CHECK_ROUNDS {
                assert_ne!(msk.mac_a_l.get(r, 0), Fp::ZERO, "MAC col 0 must be dense!");
                assert_ne!(msk.mac_a_r.get(r, 0), Fp::ZERO, "MAC col 0 must be dense!");
            }

            let prev_sl0 = msk.s_l0.data.clone();
            let prev_tl0 = msk.mac_t_l0.data.clone();

            // 1. Valid ciphertext: bit-exact match with unmasked decaps!
            let m = shake256_32(b"masked-msg", &[&[params.id]]);
            let (ct, ss_enc) = encaps_deterministic(&pk, &m);
            let ent1 = shake256_32(b"ent-1", &[&[params.id]]);
            let ss_masked = decaps_masked_dfa(&mut msk, &ct, &ent1).expect("unfaulted must succeed");
            assert_eq!(ss_masked, ss_enc);
            assert_eq!(ss_masked, decaps(&sk, &ct));

            // Verify both secret shares AND MAC tag shares refreshed and MAC still passes!
            assert_ne!(msk.s_l0.data, prev_sl0);
            assert_ne!(msk.mac_t_l0.data, prev_tl0);
            assert_eq!(msk.verify_share_mac_ct(), 0);

            // 2. Tampered ciphertext: bit-exact implicit rejection match with unmasked decaps!
            let mut bad_ct = ct.clone();
            bad_ct.c.data[0] += Fp::ONE;
            let ent2 = shake256_32(b"ent-2", &[&[params.id]]);
            let ss_bad_masked =
                decaps_masked_dfa(&mut msk, &bad_ct, &ent2).expect("tampered CT uses implicit rejection");
            assert_eq!(ss_bad_masked, decaps(&sk, &bad_ct));
            assert_ne!(ss_bad_masked, ss_enc);
        }
    }

    #[test]
    fn test_dfa_fault_injection_detection_suite() {
        let params = Params::TOY;
        let seed = shake256_32(b"dfa-test-key", &[b"v1"]);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let init_mask = shake256_32(b"dfa-init", &[b"v1"]);
        let m = shake256_32(b"dfa-msg", &[b"v1"]);
        let (ct, _ss_enc) = encaps_deterministic(&pk, &m);
        let ent = shake256_32(b"dfa-ent", &[b"v1"]);

        // Fault 1: Single-entry RAM bit-flip in additive share S_L^(0) -> Layer 1 Share-MAC catches it!
        {
            let mut msk_fault = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            msk_fault.s_l0.data[7] += Fp::ONE;
            assert_eq!(
                decaps_masked_dfa(&mut msk_fault, &ct, &ent),
                Err(FaultError::ShareIntegrityFault)
            );
        }

        // Fault 2: Single-entry RAM bit-flip in additive share S_R^(1) -> Layer 1 Share-MAC catches it!
        {
            let mut msk_fault = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            msk_fault.s_r1.data[13] += Fp::ONE;
            assert_eq!(
                decaps_masked_dfa(&mut msk_fault, &ct, &ent),
                Err(FaultError::ShareIntegrityFault)
            );
        }

        // Fault 3: Single-bit flip in Boolean share s_rej0 -> Layer 1 s_rej commitment catches it!
        {
            let mut msk_fault = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            msk_fault.s_rej0[3] ^= 0x01;
            assert_eq!(
                decaps_masked_dfa(&mut msk_fault, &ct, &ent),
                Err(FaultError::ShareIntegrityFault)
            );
        }

        // Fault 4: Single-entry corruption in MAC matrix mac_a_l -> Layer 1 mac_a_commit catches it!
        {
            let mut msk_fault = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            msk_fault.mac_a_l.data[0] += Fp::ONE;
            assert_eq!(
                decaps_masked_dfa(&mut msk_fault, &ct, &ent),
                Err(FaultError::ShareIntegrityFault)
            );
        }

        // Fault 5: Transient laser glitch corrupting 1 entry of by0 -> Layer 2 zero-syndrome Freivalds catches it!
        {
            let mut msk_ok = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            assert_eq!(
                decaps_masked_dfa_inner(&mut msk_ok, None, &ct, &ent, true, false, false),
                Err(FaultError::ProjectionFault)
            );
        }

        // Fault 6: Single instruction-skip forcing `any_ok_mask_a = 0xFF` on a tampered ciphertext ->
        // Layer 3 dual complementary selection catches it!
        {
            let mut msk_ok = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            let mut bad_ct = ct.clone();
            bad_ct.c.data[0] += Fp::ONE;
            assert_eq!(
                decaps_masked_dfa_inner(&mut msk_ok, None, &bad_ct, &ent, false, true, false),
                Err(FaultError::FinalizationFault)
            );
        }

        // Fault 8 (Attack-69 Regression): Single-bit laser glitch flipping `fo1_0 ^= 1` on an invalid CT
        // MUST abort identically on BOTH a HIT (`nullity(Y) >= 3`) AND a MISS (`nullity(Y) == 0`)!
        {
            let mut xof = Shake256::new();
            xof.update(b"attack69-dfa-regression");
            let r_hit = params.o - params.kernel_vecs_for_solve();
            let mut u_d = vec![Fp::ZERO; params.n * r_hit];
            let mut v_d = vec![Fp::ZERO; params.n * r_hit];
            xof.squeeze_fp_public(&mut u_d);
            xof.squeeze_fp_public(&mut v_d);
            let ct_hit = Ciphertext {
                c: Matrix::from_vec(params.n, r_hit, u_d)
                    .mul_rhs_transpose(&Matrix::from_vec(params.n, r_hit, v_d)),
            };
            let mut miss_d = vec![Fp::ZERO; params.n * params.n];
            xof.squeeze_fp_public(&mut miss_d);
            let ct_miss = Ciphertext {
                c: Matrix::from_vec(params.n, params.n, miss_d),
            };
            let mut msk_h = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            let mut msk_m = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            assert_eq!(
                decaps_masked_dfa_inner(&mut msk_h, None, &ct_hit, &ent, false, false, true),
                Err(FaultError::FinalizationFault),
                "Attack-69 fo1 glitch on HIT must abort with FinalizationFault!"
            );
            assert_eq!(
                decaps_masked_dfa_inner(&mut msk_m, None, &ct_miss, &ent, false, false, true),
                Err(FaultError::FinalizationFault),
                "Attack-69 fo1 glitch on MISS must abort identically with FinalizationFault!"
            );
        }

        // Fault 7: Adversarial zero-MAC downgrade in serialized MaskedSecretKey -> REJECTED on load!
        {
            let mut msk_zero = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            msk_zero.mac_a_l.zeroize();
            msk_zero.mac_a_r.zeroize();
            msk_zero.mac_t_l0.zeroize();
            msk_zero.mac_t_l1.zeroize();
            msk_zero.mac_t_r0.zeroize();
            msk_zero.mac_t_r1.zeroize();
            msk_zero.mac_a_commit =
                compute_mac_a_commit(&msk_zero.pk_hash, &msk_zero.mac_a_l, &msk_zero.mac_a_r);
            let raw = msk_zero.to_bytes();
            assert!(
                MaskedSecretKey::from_bytes(params, &raw).is_none(),
                "zero-MAC downgrade MUST be rejected by from_bytes!"
            );
        }
    }

    #[test]
    fn test_a2b_fp251_exhaustive_and_zero_poison() {
        let mut rng = MaskRng::new(0, &[0x11u8; 32]);
        // Exhaustively verify all 251 * 251 = 63,001 additive pairs (a0, a1) mod 251!
        let mut s0 = Vec::with_capacity(251);
        let mut s1 = Vec::with_capacity(251);
        for a in 0u8..251 {
            s0.clear();
            s1.clear();
            for b in 0u8..251 {
                s0.push(Fp::new_checked(a));
                s1.push(Fp::new_checked(b));
            }
            let (b0, b1) = a2b_fp251_slice(&s0, &s1, &mut rng);
            for b in 0u8..251 {
                let expected = (Fp::new_checked(a) + Fp::new_checked(b)).value();
                assert_eq!(b0[b as usize] ^ b1[b as usize], expected);
            }
        }

        // Verify a2b_fp251_zero_and_poison on all-zero and single-nonzero slices (non-multiple of 64)
        let len = 137;
        let mut d0 = vec![Fp::ZERO; len];
        let mut d1 = vec![Fp::ZERO; len];
        for i in 0..len {
            let m = rng.next_fp();
            d0[i] = m;
            d1[i] = -m;
        }
        let ((z0, z1), (dz0, dz1), (p0, p1)) = a2b_fp251_zero_and_poison(&d0, &d1, &mut rng);
        assert_eq!(z0 ^ z1, 1, "all-zero slice must return is_zero == 1");
        assert_eq!(dz0 ^ dz1, 1, "duplicate zero check must match");
        for i in 0..32 {
            assert_eq!(p0[i] ^ p1[i], 0, "all-zero slice must have zero poison");
        }

        // Flip 1 entry at position 136 (last lane in partial chunk)
        d0[136] += Fp::new_checked(42);
        let ((nz0, nz1), (dnz0, dnz1), (np0, np1)) = a2b_fp251_zero_and_poison(&d0, &d1, &mut rng);
        assert_eq!(nz0 ^ nz1, 0, "single nonzero entry must return is_zero == 0");
        assert_eq!(dnz0 ^ dnz1, 0, "duplicate nonzero check must match");
        assert_eq!(np0[136 & 31] ^ np1[136 & 31], 42);
    }

    #[test]
    fn test_b2a_u64_mod251_exact() {
        let mut rng = MaskRng::new(0, &[0x22u8; 32]);
        let edge_vals = [
            0u64,
            1,
            250,
            251,
            252,
            501,
            502,
            (1u64 << 63) - 1,
            1u64 << 63,
            u64::MAX - 1,
            u64::MAX,
        ];
        for &w in &edge_vals {
            for _ in 0..8 {
                let w1 = rng.next_u64();
                let w0 = w ^ w1;
                let (a0, a1) = b2a_u64_mod251(w0, w1, &mut rng);
                assert_eq!(a0 + a1, Fp::from_u64(w), "b2a mismatch on edge val {w}");
            }
        }
        for _ in 0..4000 {
            let w0 = rng.next_u64();
            let w1 = rng.next_u64();
            let (a0, a1) = b2a_u64_mod251(w0, w1, &mut rng);
            assert_eq!(a0 + a1, Fp::from_u64(w0 ^ w1));
        }
    }

    #[test]
    fn test_masked_shake256_matches_fips202() {
        let mut rng = MaskRng::new(0, &[0x33u8; 32]);
        let pub_prefix = b"BipOV2-E-TEST-DOMAIN-PREFIX";
        let secret: Vec<u8> = (0..211u16).map(|i| (i % 251) as u8).collect();
        let pub_suffix: Vec<u8> = (0..300u16).map(|i| ((i * 37) & 0xFF) as u8).collect();

        let mut s0 = vec![0u8; secret.len()];
        let mut s1 = vec![0u8; secret.len()];
        for i in 0..secret.len() {
            let m = (rng.next_u64() & 0xFF) as u8;
            s0[i] = secret[i] ^ m;
            s1[i] = m;
        }

        let mut ref_xof = Shake256::new();
        ref_xof.update(pub_prefix);
        ref_xof.update(&secret);
        ref_xof.update(&pub_suffix);

        let mut m_xof = MaskedShake256::new(&mut rng);
        m_xof.update_public(pub_prefix, &mut rng);
        m_xof.update_masked(&s0, &s1, &mut rng);
        m_xof.update_public(&pub_suffix, &mut rng);

        // Compare 300 squeezed bytes (crosses multiple 136-byte SHAKE256 blocks)
        let mut r_bytes = [0u8; 300];
        let mut m_b0 = [0u8; 300];
        let mut m_b1 = [0u8; 300];
        ref_xof.squeeze(&mut r_bytes);
        m_xof.squeeze(&mut m_b0, &mut m_b1, &mut rng);
        for i in 0..300 {
            assert_eq!(m_b0[i] ^ m_b1[i], r_bytes[i], "MaskedShake256 byte mismatch at {i}");
        }

        // Compare squeeze_fp_secret_masked vs squeeze_fp_secret_ct
        let mut r_fp = vec![Fp::ZERO; 40];
        let mut m_fp0 = vec![Fp::ZERO; 40];
        let mut m_fp1 = vec![Fp::ZERO; 40];
        ref_xof.squeeze_fp_secret_ct(&mut r_fp);
        m_xof.squeeze_fp_secret_masked(&mut m_fp0, &mut m_fp1, &mut rng);
        for i in 0..40 {
            assert_eq!(m_fp0[i] + m_fp1[i], r_fp[i], "MaskedShake256 Fp mismatch at {i}");
        }
    }

    #[test]
    fn test_ct_solve_masked_rhs_matches_unique_and_hides_inconsistency() {
        let mut rng = MaskRng::new(0, &[0x44u8; 32]);
        let m = 28;
        let k = 12;
        let mut a_data = vec![Fp::ZERO; m * k];
        rng.fill_fp(&mut a_data);
        let a = Matrix::from_vec(m, k, a_data);
        let mut x_true = vec![Fp::ZERO; k];
        rng.fill_fp(&mut x_true);

        // 1. Consistent system: x0 + x1 == x_true, rank_ok == 0xFF
        let mut b0 = vec![Fp::ZERO; m];
        let mut b1 = vec![Fp::ZERO; m];
        for r in 0..m {
            let b = dot_fp(a.row(r), &x_true);
            let g = rng.next_fp();
            b0[r] = b + g;
            b1[r] = -g;
        }
        let (x0, x1, rank_ok_cons) = Matrix::ct_solve_masked_rhs(&a, &b0, &b1);
        assert_eq!(rank_ok_cons, 0xFF);
        for i in 0..k {
            assert_eq!(x0[i] + x1[i], x_true[i]);
        }

        // 2. Inconsistent system: rank_ok MUST STILL be 0xFF (zero Attack-41 consistency oracle!)
        b0[m - 1] += Fp::ONE;
        let (_ix0, _ix1, rank_ok_incons) = Matrix::ct_solve_masked_rhs(&a, &b0, &b1);
        assert_eq!(
            rank_ok_incons, 0xFF,
            "ct_solve_masked_rhs must NOT expose inconsistency on redundant rows!"
        );
    }

    #[test]
    fn test_attack41_chosen_ct_regression_and_expanded_exactness() {
        let params = Params::TOY;
        let seed = shake256_32(b"attack41-regression-key", &[b"v2"]);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let init_mask = shake256_32(b"attack41-init", &[b"v2"]);
        let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);
        let mut emsk = ExpandedMaskedSecretKey::from_masked_secret_key(
            MaskedSecretKey::from_secret_key(&sk, &init_mask),
        );

        // 1. Expanded masked decaps matches unmasked decaps bit-for-bit on valid AND tampered CT
        let msg = shake256_32(b"attack41-msg", &[b"v2"]);
        let (ct, ss_enc) = encaps_deterministic(&pk, &msg);
        let ent = shake256_32(b"attack41-ent", &[b"v2"]);
        let ss_exp = decaps_masked_expanded_dfa(&mut emsk, &ct, &ent).expect("valid CT");
        assert_eq!(ss_exp, ss_enc);
        assert_eq!(ss_exp, decaps(&sk, &ct));

        // 2. Attack-41 chosen-CT HIT (rank(Y) == o - 3, consistent with r = 0) vs MISS (full rank):
        //    Both MUST return exact implicit rejection with zero errors and bit-exact match!
        let mut xof = Shake256::new();
        xof.update(b"attack41-probe-ct");
        let r_hit = params.o - params.kernel_vecs_for_solve(); // rank(Y) = o - 3 -> has_t == 1, r_hat = 0!
        let mut u_d = vec![Fp::ZERO; params.n * r_hit];
        let mut v_d = vec![Fp::ZERO; params.n * r_hit];
        xof.squeeze_fp_public(&mut u_d);
        xof.squeeze_fp_public(&mut v_d);
        let ct_hit = Ciphertext {
            c: Matrix::from_vec(params.n, r_hit, u_d)
                .mul_rhs_transpose(&Matrix::from_vec(params.n, r_hit, v_d)),
        };
        let mut miss_d = vec![Fp::ZERO; params.n * params.n];
        xof.squeeze_fp_public(&mut miss_d);
        let ct_miss = Ciphertext {
            c: Matrix::from_vec(params.n, params.n, miss_d),
        };
        let ent_h = shake256_32(b"attack41-ent-h", &[b"v2"]);
        let ent_m = shake256_32(b"attack41-ent-m", &[b"v2"]);
        let ss_hit = decaps_masked_dfa(&mut msk, &ct_hit, &ent_h).expect("Attack-41 HIT must reject cleanly");
        let ss_miss = decaps_masked_dfa(&mut msk, &ct_miss, &ent_m).expect("Attack-41 MISS must reject cleanly");
        assert_eq!(ss_hit, decaps(&sk, &ct_hit));
        assert_eq!(ss_miss, decaps(&sk, &ct_miss));
    }
}
