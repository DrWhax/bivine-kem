//! EAL5/6-Ready (`AVA_VAN.5` Software Layer) End-to-End `D`-Share (`D = 3` or `5`) DPA-Masked,
//! Loop-Shuffled, Infective-CFI & Multi-Fault DFA-Hardened Decapsulation
//! (`MaskedSecretKey`, `MaskedSecretKey5`, `decaps_masked`, `decaps_masked_dfa`, `decaps_masked_os`).
//!
//! Hardware boundary note: Common Criteria EAL5+/EAL6+ certification requires certified security
//! silicon (active shield mesh, dual-rail logic, optical/voltage/clock/EM glitch detectors,
//! AIS-31 hardware TRNG) plus accredited physical lab testing. This module implements the full
//! **software-layer `AVA_VAN.5` countermeasure stack** over `#![no_std] + alloc` with zero
//! external dependencies and zero hardware division instructions.
//!
//! **Share count.** Every masked type and gadget is generic over the number of shares `D`
//! ([`MaskedSecretKeyN`]); the gadgets are `(D - 1)`-SNI ISW constructions with `D (D - 1) / 2`
//! fresh pair masks.
//!   - [`MaskedSecretKey`] (`D = 3`) is second-order secure when every leakage sample depends on
//!     one intermediate value. On real cores a sample often depends on two: the old and new
//!     contents of a register, a bus or a memory cell (transition leakage). Which shares meet in
//!     a register is decided by the compiler, so with 3 shares such a sample can combine two of
//!     them and a second-order attack needs only the third.
//!   - [`MaskedSecretKey5`] (`D = 5`) keeps second-order security under transition leakage: two
//!     samples that each combine two values see at most 4 of the 5 shares (the "lazy
//!     engineering" bound `D >= 2t + 1`, Balasch et al., CARDIS 2014). It takes about 2.7 times
//!     as long as `D = 3` (95 ms against 35 ms at level 1 on an Apple M5 Pro).
//!
//!   `scripts/leakage_sim.py` checks both on the compiled Cortex-M3 code with a cycle-level
//!   transition model. The 3-share code is unchanged from earlier versions (same keys, outputs,
//!   mask order and probing tests).
//!
//!   **End-to-End `D`-Share DPA + Hiding Defenses:**
//!   1. **`D`-Share XOR Masking over GF(2^8):** Stores `S_L = S_L^(0) + ... + S_L^(D-1)` (field
//!      addition is XOR, so arithmetic and Boolean shares coincide), the same for `S_R`, `D`-share
//!      MAC tags `T_L`, `T_R`, and `D`-share Boolean `s_rej` (never recombined — hashed directly
//!      by the ISW `MaskedShake256`).
//!   2. **`D`-Share ISW Projection & Full-Coverage `GL_o x GL_o` Blinding (`by[0..D]`):**
//!      Computes `by[0] + ... + by[D-1] == P_Y * O_L^T C O_R * Q_Y` with `D^2` cross-products,
//!      `D (D - 1) / 2` pairwise fresh masks (`Lean Theorem 76` for `D = 3`), and `LDU * UDL`
//!      `GL_o` blinding.
//!   3. **Full `D`-Share ISW Masked Gauss–Jordan RREF (`ct_masked_right_nullspace_fixed`):**
//!      Computes right/left nullspace shares `(ns[0..D])` and masked `has_t ∈ {0, 1}` via the
//!      Rivain–Prouff `x^254` chain (share-wise squarings, 5 ISW multiplications with a refresh
//!      of the second operand) (`Lean Theorem 43` + `Lean Theorem 76`).
//!   4. **Division-Free Fisher–Yates Loop Shuffling (Hiding Against Horizontal/Template DPA & Laser Timing):**
//!      Permutes public-matrix Pass-1/Pass-2 order (`0..K`), MAC row checks, and Freivalds rounds
//!      per invocation using Lemire's division-free `u128` multiply-high sampler.
//!   5. **`D`-Share Masked FO Pass 2 (Zero Unmasked Intermediates):**
//!      Uses `Matrix::ct_solve_masked_rhs_shares`, shuffled 6-way `compute_six_linear_combinations_shuffled`,
//!      64-way bitsliced share planes (no conversion is needed: XOR shares of a field element are
//!      Boolean shares of its byte), the ISW `MaskedShake256` whose output bytes are the field
//!      shares directly, ISW `U' V'^T - E_hat`, and `SecMux_32`.
//!
//!   **5-Layer Multi-Fault / Infective-CFI DFA Defenses:**
//!   6. **Layer 1 — Dense Full-Rank `D`-Share Homomorphic Share-MAC (`L_4 * U_4`)** verified via
//!      `MaskedShake256("BiVine-SREJ-MAC")` with shuffled MAC rows.
//!   7. **Layer 2 — Zero-Syndrome `D`-Share ISW Masked Freivalds Check (4 shuffled rounds).**
//!   8. **Layer 3 — Triple-Encoded FO Zero Check (`primary OR`, `duplicate OR`, De Morgan
//!      complemented `AND` of inverted bits)** closing uniform all-0/all-1 laser glitches (`Lean Theorem 79`).
//!      The primary encoding and the duplicate/complemented pair come from two independent A2B
//!      passes (pass B over a freshly re-shared copy of `D`) with public lane counters, so a
//!      single loop abort cannot make all encodings agree. The reject selector of the final dual
//!      `SecMux_32` is recomputed independently from pass B, not taken as the complement of the
//!      accept selector (`Lean Theorem 80`), and the infective poison is keyed with fresh mask
//!      randomness (`Lean Theorem 81`).
//!   9. **Layer 4 — `D`-Share Masked Infective Control-Flow Integrity (CFI) Rolling State Sponge:**
//!      Absorbs 5 stage tokens across the pipeline; any skipped stage XOR-infects `r_inf`
//!      unpredictably AND triggers `FaultError::ControlFlowFault`.
//!  10. **Layer 5 — Dual Complementary `D`-Share `SecMux_32` + Per-Call Refresh + Volatile Scrub.**
//!
//! The Lean models (`bivine-inlean`) cover the 3-share instances of the gadgets.

use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use crate::field::{
    Fp, SharedSecret, ZeroizingBytes, ct_eq_bytes, ct_nonzero_fp_from_u64, zeroize_bytes,
    zeroize_fp, zeroize_u64,
};
#[cfg(feature = "parallel")]
use crate::kem::{chunk_4aligned, effective_threads};
#[cfg(feature = "std")]
use crate::kem::keygen;
use crate::kem::{
    Ciphertext, PublicKey, SecretKey, compute_six_linear_combinations_shuffled,
    expand_public_blocks, expand_public_blocks_x4,
};
use crate::linalg::Matrix;
use crate::params::{Params, REJ_SEED_BYTES};
#[cfg(feature = "std")]
use crate::rng::{RngError, os_random_32};
use crate::simd::{MulTab, axpy, axpy_tab, ct_row_elim, dot_fp};
use crate::domain;
use crate::xof::{Shake256, Shake256x2, shake256_32};

/// Number of independent homomorphic linear MAC rows and Freivalds verification rounds.
/// Over GF(2^8), a corrupted share escapes all 4 share-MAC rows with probability
/// `<= 256^{-4} = 2^{-32}`. A Freivalds round tests the bilinear form `u^T X v`, which a nonzero
/// fault `X` passes with probability `<= 2/256 - 1/256^2 = 511/65536 ~ 2^{-7.0}` (a single-entry
/// fault passes exactly when `u_r = 0` or `v_c = 0`), so the 4 rounds give `~ 2^{-28.0}`.
pub const DFA_CHECK_ROUNDS: usize = 4;

/// Number of independent random linear combinations `(c_r, v_{r,a}, v_{r,b})` checked in
/// `MaskedSecretKey::from_bytes` to verify bipartite trapdoor consistency `O_L^T M_i O_R == 0`
/// in 3-share masked form without ever reconstructing `S_L` or `S_R`.
///
/// One round misses an inconsistent key with probability `<= 1/256 + 1/256^2 < 2^{-7.99}`:
/// `c_r` cancels the non-zero `O_L^T M_i O_R` with probability `<= 1/256`, and each of the two
/// probes misses a non-zero combination with probability `<= 1/256`. More probes do not help,
/// because the `1/256` term comes from `c_r`. Rounds per level make the total `< 2^{-lambda}`:
/// 17 rounds `< 2^{-135.9}` (L1, Toy), 25 rounds `< 2^{-199.8}` (L3), 33 rounds `< 2^{-263.8}` (L5).
/// An unknown parameter id gets the L5 count.
const fn trapdoor_check_rounds(params: Params) -> usize {
    match params.id {
        0 | 1 => 17,
        3 => 25,
        _ => 33,
    }
}

/// Extra rows in the secret random linear-system projection `Pi in GF(2^8)^{(K + 28) x (3n)}`.
/// Probability of rank loss is `<= 256^{-28} / 255 ~ 2^{-232.0}` (far below the KEM DFR).
const PROJ_EXTRA_ROWS: usize = 28;

/// Control-Flow Integrity (CFI) stage domain tags absorbed in strict order into the 3-share CFI sponge.
/// These are stage labels inside one sponge, compared against a recomputed expected state; they are
/// not XOF headers, so they are absorbed as is.
const CFI_S1_MAC: &[u8] = domain::CFI_S1;
const CFI_S2_FREIV: &[u8] = domain::CFI_S2;
const CFI_S3_RREF: &[u8] = domain::CFI_S3;
const CFI_S4_FO: &[u8] = domain::CFI_S4;
const CFI_S5_DUAL: &[u8] = domain::CFI_S5;

/// Explicit error returned by `decaps_masked_dfa` / `decaps_masked_os` if a hardware glitch,
/// RAM bit-flip, instruction skip, CFI stage skip, or OS CSPRNG failure is detected.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FaultError {
    /// Persistent or transient corruption detected in secret shares or MAC matrices
    /// by the homomorphic linear share-MAC.
    ShareIntegrityFault,
    /// Computation glitch detected in ISW projection or `GL_o x GL_o` blinding by the
    /// 3-share masked Freivalds check.
    ProjectionFault,
    /// Control-flow / selection / triple-encoded check glitch detected in FO finalization.
    FinalizationFault,
    /// Skipped or out-of-order pipeline stage detected by the 3-share masked CFI sponge.
    ControlFlowFault,
    /// Operating system CSPRNG failed to supply fresh masking/blinding entropy.
    RngFailure,
}

/// Fault-injection hook configuration (all `false` in production; exercised by single-,
/// double-, and stage-skip fault tests).
#[derive(Copy, Clone, Default)]
struct FaultHooks {
    proj_glitch: bool,
    fo_skip_glitch: bool,
    fo1_primary_glitch: bool,
    fo1_dup_glitch: bool,
    fo1_comp_glitch: bool,
    skip_cfi_stage: u8, // 0 = none, 1..=5 = skip absorbing stage s
    /// Flip one share of the accept selector `any_u` after it is computed.
    any_glitch: bool,
    /// Abort a zero-check loop in branch 1 before its first lane (1 = pass A, 2 = pass B).
    zero_loop_abort: u8,
    /// Abort branch 1's `D = U' V'^T - E_hat` share loop before its first lane.
    dsh_loop_abort: bool,
    /// Flip one share of `fo1_cmp` AFTER the Layer-3 triple check (safe-error probe).
    fo1_cmp_post_glitch: bool,
    /// Flip one share of the reject-path `hkr_b2` after its A2B conversion (safe-error probe).
    hkr_b2_glitch: bool,
    /// Test-only: force `has_kernel = 0` for branch 1 or 2 at its source, so the other branch
    /// alone must decrypt (exercises each branch's solve/unblind pipeline independently).
    disable_branch: u8,
}

/// Per-call mask seed `SHAKE256(H(MASK_CALL_SEED) || LE64(counter) || entropy)`.
fn call_seed_for(params_id: u8, counter: u64, fresh_entropy: &[u8; 32]) -> [u8; 32] {
    domain::shake256_32(domain::MASK_CALL_SEED, params_id, &[&counter.to_le_bytes(), fresh_entropy],
    )
}

/// Little-endian encoding of public loop/progress counters absorbed into the CFI sponge, so
/// the CFI tag attests loop completion and stage output shapes, not only stage order.
/// 32-byte secret buffer wiped on drop (covers every early-return path).
struct Scrub32([u8; 32]);

impl Drop for Scrub32 {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

/// Volatile-wipe a `Copy` secret scalar/array (selector bits, masks) in place.
#[inline]
fn scrub<T: Copy + Default>(x: &mut T) {
    // SAFETY: `x` is a valid, aligned, exclusive reference.
    unsafe { core::ptr::write_volatile(x, T::default()) };
}

/// [`scrub`] every element of an array (share arrays of any length).
fn scrub_arr<T: Copy + Default, const N: usize>(x: &mut [T; N]) {
    for e in x.iter_mut() {
        scrub(e);
    }
}

/// `core::array::from_fn` that is always inlined. Every share array of the masked code is built
/// with it. The `core` version (and `<[T; N]>::map`) can stay an out-of-line call, and for a
/// small share array (`[Fp; D]`, `[u8; D]`) the calling convention then passes or returns all
/// shares packed into one register; `scripts/audit_asm.py` fails on such calls.
#[inline(always)]
fn sh<T, const N: usize>(mut f: impl FnMut(usize) -> T) -> [T; N] {
    let mut out = [const { core::mem::MaybeUninit::<T>::uninit() }; N];
    let mut i = 0;
    while i < N {
        out[i].write(f(i));
        i += 1;
    }
    // SAFETY: all `N` elements were written above, and `MaybeUninit<T>` has the layout of `T`.
    // `out` is never dropped (it is `MaybeUninit`), so ownership moves to the result.
    unsafe { core::mem::transmute_copy::<[core::mem::MaybeUninit<T>; N], [T; N]>(&out) }
}

fn cfi_progress_bytes<const N: usize>(counts: [usize; N]) -> [[u8; 8]; N] {
    counts.map(|c| (c as u64).to_le_bytes())
}

/// [`cfi_progress_bytes`] for a count list whose length depends on the share count.
fn cfi_progress_vec(counts: &[usize]) -> Vec<[u8; 8]> {
    counts.iter().map(|&c| (c as u64).to_le_bytes()).collect()
}

/// High-throughput buffered constant-time mask PRNG backed by 2-way hardware SHA3
/// (`Shake256x2`): one squeezed byte per uniform field mask, zero branches on data.
/// Automatically zeroizes all buffers on `Drop`.
struct MaskRng {
    #[cfg_attr(feature = "leakage-harness", allow(dead_code))]
    x2: Shake256x2,
    buf: [u8; 512],
    pos: usize,
}

impl MaskRng {
    fn new(params_id: u8, fresh_entropy: &[u8; 32]) -> Self {
        // header(ISW_MASK, id) || entropy || lane
        const ISW_IN_LEN: usize = domain::header_len(domain::ISW_MASK) + 33;
        let h = domain::Header::new(domain::ISW_MASK, params_id);
        let hl = h.len();
        let mut in0 = [0u8; ISW_IN_LEN];
        in0[..hl].copy_from_slice(h.as_bytes());
        in0[hl..hl + 32].copy_from_slice(fresh_entropy);
        let mut in1 = in0;
        in0[hl + 32] = 0;
        in1[hl + 32] = 1;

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
        // The leakage simulator supplies the mask randomness (see `leakage_harness`).
        #[cfg(feature = "leakage-harness")]
        {
            leakage_harness::pool_fill(&mut self.buf);
        }
        #[cfg(not(feature = "leakage-harness"))]
        {
            let (lo, hi) = self.buf.split_at_mut(256);
            self.x2.squeeze_both(lo, hi);
        }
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
        if self.pos >= self.buf.len() {
            self.refill();
        }
        let x = Fp::new(self.buf[self.pos]);
        self.pos += 1;
        x
    }

    #[inline]
    fn fill_fp(&mut self, out: &mut [Fp]) {
        for slot in out.iter_mut() {
            *slot = self.next_fp();
        }
    }

    /// A uniformly random permutation of `0..len` with no memory access, branch or multiply
    /// that depends on it (see [`ObliviousShuffle`]).
    fn oblivious_shuffle(&mut self, len: usize) -> ObliviousShuffle {
        ObliviousShuffle::new(len, self)
    }
}

/// A secret random permutation that never acts through a memory index.
///
/// Every position `i < len` gets a random 63-bit key, and a bitonic sorting network (a fixed,
/// public sequence of compare-exchanges over `len` rounded up to a power of two; padding keys are
/// `u64::MAX`, so the padding stays at the end) sorts the keys with constant-time comparisons and
/// masked swaps. `perm[p]` is the index sorted to position `p`. Each comparator's swap decision is
/// kept as a byte mask, so any per-index data can be put into processing order by replaying the
/// same swaps ([`Self::apply`]) and back into natural order by replaying them in reverse
/// ([`Self::unapply`]): no address ever depends on the permutation. Equal keys (probability below
/// `len^2 / 2^64`) keep their order, a negligible bias. This replaces Fisher-Yates, which swapped
/// at a secret index and drew its bound with a `u128` multiply (`UMULL`/`UMLAL` on Cortex-M3).
struct ObliviousShuffle {
    /// `perm[p]`: the index processed at position `p`.
    perm: Vec<usize>,
    /// One mask per comparator of the network, in network order (`0xFF` = swapped).
    swaps: Vec<u8>,
    /// Network size: `len` rounded up to a power of two.
    n_pad: usize,
}

/// The comparators `(i, l, ascending)` of the bitonic network on `n` (a power of two) elements,
/// in order. The sequence depends only on `n`.
fn bitonic_comparators(n: usize, mut f: impl FnMut(usize, usize, bool)) {
    let mut k = 2;
    while k <= n {
        let mut j = k / 2;
        while j > 0 {
            for i in 0..n {
                let l = i ^ j;
                if l > i {
                    f(i, l, i & k == 0);
                }
            }
            j /= 2;
        }
        k *= 2;
    }
}

/// `u64::MAX` if `a < b` (unsigned), else 0, without a branch (the borrow of `a - b`).
#[inline(always)]
fn ct_lt_mask_u64(a: u64, b: u64) -> u64 {
    let borrow = ((!a & b) | (!(a ^ b) & a.wrapping_sub(b))) >> 63;
    share_barrier_u64(0u64.wrapping_sub(borrow))
}

impl ObliviousShuffle {
    fn new(len: usize, rng: &mut MaskRng) -> Self {
        let n_pad = len.max(1).next_power_of_two();
        let mut keys: Vec<u64> = (0..n_pad).map(|i| if i < len { rng.next_u64() >> 1 } else { u64::MAX }).collect();
        let mut idx: Vec<u64> = (0..n_pad as u64).collect();
        let mut swaps = Vec::new();
        bitonic_comparators(n_pad, |i, l, asc| {
            let (a, b) = (keys[i], keys[l]);
            // Ascending: swap if keys[i] > keys[l]; descending: if keys[i] < keys[l].
            let m = if asc { ct_lt_mask_u64(b, a) } else { ct_lt_mask_u64(a, b) };
            let t = (a ^ b) & m;
            keys[i] = a ^ t;
            keys[l] = b ^ t;
            let t = (idx[i] ^ idx[l]) & m;
            idx[i] ^= t;
            idx[l] ^= t;
            swaps.push(m as u8);
        });
        let perm = idx[..len].iter().map(|&x| x as usize).collect();
        for k in keys.iter_mut().chain(idx.iter_mut()) {
            scrub(k);
        }
        Self { perm, swaps, n_pad }
    }

    fn len(&self) -> usize {
        self.perm.len()
    }

    /// Natural order to processing order, in place: block `p` of the result is block `perm[p]`
    /// of the input. `data` holds `len` blocks of `block` elements.
    fn apply(&self, data: &mut [Fp], block: usize) {
        self.replay(data, block, false);
    }

    /// Processing order back to natural order (the inverse of [`Self::apply`]).
    fn unapply(&self, data: &mut [Fp], block: usize) {
        self.replay(data, block, true);
    }

    fn replay(&self, data: &mut [Fp], block: usize, reverse: bool) {
        let len = self.len();
        assert_eq!(data.len(), len * block);
        let mut buf = vec![Fp::ZERO; self.n_pad * block];
        buf[..len * block].copy_from_slice(data);
        let mut comps = Vec::with_capacity(self.swaps.len());
        bitonic_comparators(self.n_pad, |i, l, _| comps.push((i, l)));
        let mut step = |c: usize| {
            let (i, l) = comps[c];
            let m = crate::ct::opaque(self.swaps[c]);
            let (lo, hi) = buf.split_at_mut(l * block);
            for (x, y) in lo[i * block..(i + 1) * block].iter_mut().zip(hi[..block].iter_mut()) {
                let t = (x.value() ^ y.value()) & m;
                *x = Fp::new(x.value() ^ t);
                *y = Fp::new(y.value() ^ t);
            }
        };
        if reverse {
            (0..comps.len()).rev().for_each(&mut step);
        } else {
            (0..comps.len()).for_each(&mut step);
        }
        data.copy_from_slice(&buf[..len * block]);
        zeroize_fp(&mut buf);
    }
}

impl Drop for ObliviousShuffle {
    fn drop(&mut self) {
        for x in self.perm.iter_mut() {
            scrub(x);
        }
        zeroize_bytes(&mut self.swaps);
    }
}

impl Drop for MaskRng {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.buf);
    }
}

// ============================================================================
// D-Share Boolean Masking, Share Bit-Slicing & Masked SHAKE256
// ============================================================================
//
// Every gadget takes its share count `D` as a const parameter. `D = 3` (the default of
// `MaskedSecretKey`) is second-order secure when each leakage sample depends on one
// intermediate value. A leakage sample can also depend on two values at once: the old and new
// contents of a register, or consecutive words on a bus. Then `D = 3` keeps only first-order
// security, whatever the source code does, because the compiler decides which values meet in
// a register. `D = 5` is second-order secure in that model too: two samples see at most four
// values, and the gadgets are `(D - 1)`-SNI (Balasch et al., "On the cost of lazy engineering
// for masked software implementations", CARDIS 2014). `scripts/leakage_sim.py` measures both
// on Cortex-M3 code.
//
// The gadgets are the textbook ISW gadgets for `D` shares. Pair masks `r_ij` (`i < j`) are
// drawn in lexicographic order, the cross terms are `z_ij = (r_ij + a_i b_j) + a_j b_i`, and
// share `i` sums its terms by increasing partner `j`. For `D = 3` this is exactly the wire
// order and randomness order of the earlier hand-written 3-share gadgets.

/// Exact constant-time nonzero mask for arbitrary `u8` (`0x00` iff `x == 0`, `0xFF` iff `x != 0`).
#[inline]
fn ct_u8_nonzero_mask(x: u8) -> u8 {
    let v = x as u16;
    let is_zero = (v.wrapping_sub(1) >> 8) as u8;
    !is_zero
}

/// Compiler barrier for `u64` Boolean shares (see `ct::opaque`).
#[inline(always)]
fn share_barrier_u64(x: u64) -> u64 {
    crate::ct::opaque(x)
}

/// Compiler barrier for `u8` Boolean shares (see `ct::opaque`).
#[inline(always)]
fn share_barrier_u8(x: u8) -> u8 {
    crate::ct::opaque(x)
}

/// Compiler barrier for `Fp` arithmetic shares (see `ct::opaque`).
#[inline(always)]
fn share_barrier_fp(x: Fp) -> Fp {
    crate::ct::opaque(x)
}

/// Compiler barrier for slice-level share separation between share passes: the slice must be
/// in memory before the barrier and is re-read after it (see `ct::opaque`).
#[inline(always)]
fn share_barrier_slice(s: &[Fp]) {
    crate::ct::opaque(s);
}

/// The share counts the masked code supports (`D = 3` and `D = 5` are the tested ones).
const fn assert_share_count<const D: usize>() {
    assert!(D >= 3 && D <= 8, "masked code supports 3 to 8 shares");
}

/// Number of pair masks `r_ij`, `i < j`.
#[inline(always)]
const fn pair_count<const D: usize>() -> usize {
    D * (D - 1) / 2
}

/// Index of the pair mask `r_ij` (`i != j`) in the lexicographic list of pairs `i < j`.
#[inline(always)]
const fn pair_index<const D: usize>(i: usize, j: usize) -> usize {
    let (a, b) = if i < j { (i, j) } else { (j, i) };
    a * D - a * (a + 1) / 2 + (b - a - 1)
}

/// The order in which share `i` of a refresh adds its pair masks: first the mask it shares with
/// its ring successor `(i + 1) mod D`, then the others by increasing partner. Every share starts
/// with a different mask, so no two first-step wires of a refresh cancel a mask, even when the
/// input is a one-share encoding `[x, 0, ..., 0]`. For `D = 3`: `(01, 02)`, `(12, 01)`, `(02, 12)`.
#[inline(always)]
fn refresh_order<const D: usize>(i: usize) -> impl Iterator<Item = usize> {
    // A plain range with a closed-form partner (not a filtered chain): it unrolls to straight-line
    // code with constant indices, as the hand-written 3-share gadgets were.
    (0..D - 1).map(move |k| refresh_partner::<D>(i, k))
}

/// The `k`-th partner of share `i` in [`refresh_order`].
#[inline(always)]
const fn refresh_partner<const D: usize>(i: usize, k: usize) -> usize {
    let first = (i + 1) % D;
    if k == 0 {
        return first;
    }
    let (lo, hi) = if i < first { (i, first) } else { (first, i) };
    let mut j = k - 1;
    if j >= lo {
        j += 1;
    }
    if j >= hi {
        j += 1;
    }
    j
}

/// Pair masks `r[i][j] = r[j][i]` for `i < j`, drawn in lexicographic order.
#[inline(always)]
fn pair_masks_u64<const D: usize>(rng: &mut MaskRng) -> [[u64; D]; D] {
    let mut r = [[0u64; D]; D];
    for i in 0..D {
        for j in i + 1..D {
            let x = rng.next_u64();
            r[i][j] = x;
            r[j][i] = x;
        }
    }
    r
}

/// [`pair_masks_u64`] over GF(2^8).
#[inline(always)]
fn pair_masks_fp<const D: usize>(rng: &mut MaskRng) -> [[Fp; D]; D] {
    let mut r = [[Fp::ZERO; D]; D];
    for i in 0..D {
        for j in i + 1..D {
            let x = rng.next_fp();
            r[i][j] = x;
            r[j][i] = x;
        }
    }
    r
}

/// The three pair masks `(r01, r02, r12)` of a 3-share gadget, for the wire recorder.
#[cfg(test)]
#[inline(always)]
fn pairs3<T: Copy, const D: usize>(r: &[[T; D]; D]) -> [T; 3] {
    [r[0][1], r[0][2], r[1][2]]
}

/// The first three entries, for the wire recorder (only called when `D == 3`).
#[cfg(test)]
#[inline(always)]
fn three<T: Copy>(x: &[T]) -> [T; 3] {
    [x[0], x[1], x[2]]
}

/// One-share encoding `[x, 0, ..., 0]` of a public value (refresh it before use).
#[inline(always)]
fn lift_fp<const D: usize>(x: Fp) -> [Fp; D] {
    let mut a = [Fp::ZERO; D];
    a[0] = x;
    a
}

/// `1 - a` in shares (the constant goes into share 0).
#[inline(always)]
fn one_minus<const D: usize>(a: [Fp; D]) -> [Fp; D] {
    let mut out: [Fp; D] = sh(|i| -a[i]);
    out[0] += Fp::ONE;
    out
}

/// Element `i` of each share array.
#[inline(always)]
fn at_fp<const D: usize, V: AsRef<[Fp]>>(v: &[V; D], i: usize) -> [Fp; D] {
    sh(|s| v[s].as_ref()[i])
}

/// Write the shares `x` to element `i` of each share array.
#[inline(always)]
fn put_fp<const D: usize, V: AsMut<[Fp]>>(v: &mut [V; D], i: usize, x: [Fp; D]) {
    for (s, vs) in v.iter_mut().enumerate() {
        vs.as_mut()[i] = x[s];
    }
}

/// Entry `(i, j)` of each share matrix.
#[inline(always)]
fn get_sh<const D: usize>(m: &[Matrix; D], i: usize, j: usize) -> [Fp; D] {
    sh(|s| m[s].get(i, j))
}

/// `D` vectors of `len` zeros.
#[inline(always)]
fn zeros_sh<const D: usize>(len: usize) -> [Vec<Fp>; D] {
    sh(|_| vec![Fp::ZERO; len])
}

/// `D` byte vectors of `len` zeros.
#[inline(always)]
fn zeros_bytes_sh<const D: usize>(len: usize) -> [Vec<u8>; D] {
    sh(|_| vec![0u8; len])
}

/// Slices of each share array.
#[inline(always)]
fn slices<const D: usize, V: AsRef<[Fp]>>(v: &[V; D]) -> [&[Fp]; D] {
    sh(|s| v[s].as_ref())
}

/// The recombined value `a[0] + ... + a[D-1]`. Only for values that are public by design (the
/// zero syndromes of the fault checks, after a refresh).
#[inline(always)]
fn recombine_fp<const D: usize>(a: [Fp; D]) -> Fp {
    a.iter().fold(Fp::ZERO, |acc, &x| acc + x)
}

/// Masked comparison of `D` Boolean byte shares `a` against the public byte `pub_b`: returns
/// `(a[0] ^ ... ^ a[D-1]) ^ pub_b` after a refresh (the value is public by design: it must be
/// zero unless a fault happened).
#[inline(always)]
fn masked_diff_u8<const D: usize>(a: [u8; D], pub_b: u8, rng: &mut MaskRng) -> u8 {
    let mut m = [[0u8; D]; D];
    for i in 0..D {
        for j in i + 1..D {
            let x = (rng.next_u64() & 0xFF) as u8;
            m[i][j] = x;
            m[j][i] = x;
        }
    }
    let mut acc = 0u8;
    for i in 0..D {
        let mut c = if i == 0 { a[0] ^ pub_b } else { a[i] };
        for j in refresh_order::<D>(i) {
            c = share_barrier_u8(c ^ m[i][j]);
        }
        acc ^= c;
    }
    acc
}

/// ISW refresh of `D` Boolean `u64` shares with the `D (D - 1) / 2` pair masks
/// ([`refresh_order`]); `(D - 1)`-SNI. For `D = 3` these are the masks `(r01, r02, r12)`.
#[inline]
fn sec_refresh_u64<const D: usize>(a: [u64; D], rng: &mut MaskRng) -> [u64; D] {
    #[cfg(test)]
    let _probe = tests::probe::Scope::new("sec_refresh3_u64");
    let r = pair_masks_u64::<D>(rng);
    let mut y = a;
    for i in 0..D {
        for j in refresh_order::<D>(i) {
            y[i] = share_barrier_u64(y[i] ^ r[i][j]);
        }
    }
    #[cfg(test)]
    if D == 3 {
        tests::probe::sec_refresh3_u64(three(&a), pairs3(&r), three(&y));
    }
    y
}

/// ISW Boolean AND of `D` shares on `u64`: `c[0] ^ ... ^ c[D-1] == a & b` (all shares XORed)
/// with `D (D - 1) / 2` fresh masks; `(D - 1)`-SNI (`Lean Theorem 76` for `D = 3`).
#[inline]
fn sec_and_u64<const D: usize>(a: [u64; D], b: [u64; D], rng: &mut MaskRng) -> [u64; D] {
    #[cfg(test)]
    let _probe = tests::probe::Scope::new("sec_and3_u64");
    let r = pair_masks_u64::<D>(rng);
    let mut z = [[0u64; D]; D];
    for i in 0..D {
        for j in i + 1..D {
            z[i][j] = share_barrier_u64(share_barrier_u64(r[i][j] ^ (a[i] & b[j])) ^ (a[j] & b[i]));
        }
    }
    let mut c = [0u64; D];
    for i in 0..D {
        let mut acc = a[i] & b[i];
        for j in 0..D {
            if j < i {
                acc = share_barrier_u64(acc ^ z[j][i]);
            } else if j > i {
                acc = share_barrier_u64(acc ^ r[i][j]);
            }
        }
        c[i] = acc;
    }
    #[cfg(test)]
    if D == 3 {
        tests::probe::sec_and3_u64(three(&a), three(&b), pairs3(&r), [z[0][1], z[0][2], z[1][2]], three(&c));
    }
    c
}

#[inline]
fn sec_not_u64<const D: usize>(a: [u64; D]) -> [u64; D] {
    #[cfg(test)]
    let _probe = tests::probe::Scope::new("sec_not3_u64");
    #[cfg(test)]
    if D == 3 {
        tests::probe::sec_not3_u64(three(&a));
    }
    sh(|s| share_barrier_u64(if s == 0 { !a[0] } else { a[s] }))
}

#[inline]
fn sec_xor_u64<const D: usize>(a: [u64; D], b: [u64; D]) -> [u64; D] {
    sh(|s| share_barrier_u64(a[s] ^ b[s]))
}

/// Boolean OR of `D` shares on `u64` (`!((!a) & (!b))`).
#[inline]
fn sec_or_u64<const D: usize>(a: [u64; D], b: [u64; D], rng: &mut MaskRng) -> [u64; D] {
    #[cfg(test)]
    let _probe = tests::probe::Scope::new("sec_or3_u64");
    #[cfg(test)]
    if D == 3 {
        tests::probe::sec_or3_u64(three(&a), three(&b));
    }
    sec_not_u64(sec_and_u64(sec_not_u64(a), sec_not_u64(b), rng))
}

/// Boolean MUX of `D` shares on `u64`: selects `a` where the shares of `sel` XOR to 1, else `b`.
#[inline]
fn sec_mux_u64<const D: usize>(sel: [u64; D], a: [u64; D], b: [u64; D], rng: &mut MaskRng) -> [u64; D] {
    let d = sec_xor_u64(a, b);
    let p = sec_and_u64(sel, d, rng);
    sec_xor_u64(b, p)
}

/// Boolean MUX of `D` shares on byte slices: the shares of `sel` MUST XOR to `0xFF` (select
/// `a`) or `0x00` (select `b`).
#[inline(always)] // `sel: [u8; D]` by value would be packed into one register
fn sec_mux_bytes<const D: usize>(sel: [u8; D], a: [&[u8]; D], b: [&[u8]; D], rng: &mut MaskRng) -> [Vec<u8>; D] {
    let len = a[0].len();
    for s in 0..D {
        assert_eq!(a[s].len(), len);
        assert_eq!(b[s].len(), len);
    }
    let sel_w: [u64; D] = sh(|s| u64::from_le_bytes([sel[s]; 8]));
    let mut out: [Vec<u8>; D] = zeros_bytes_sh(len);
    let mut i = 0;
    while i < len {
        let take = core::cmp::min(8, len - i);
        let mut wa = [0u64; D];
        let mut wb = [0u64; D];
        for s in 0..D {
            let mut ba = [0u8; 8];
            let mut bb = [0u8; 8];
            ba[..take].copy_from_slice(&a[s][i..i + take]);
            bb[..take].copy_from_slice(&b[s][i..i + take]);
            wa[s] = u64::from_le_bytes(ba);
            wb[s] = u64::from_le_bytes(bb);
        }
        let r = sec_mux_u64(sel_w, wa, wb, rng);
        for s in 0..D {
            out[s][i..i + take].copy_from_slice(&r[s].to_le_bytes()[..take]);
        }
        i += take;
    }
    out
}

/// Boolean MUX of `D` shares on fixed 32-byte arrays.
#[inline(always)] // `sel: [u8; D]` by value would be packed into one register
fn sec_mux_32<const D: usize>(sel: [u8; D], a: &[[u8; 32]; D], b: &[[u8; 32]; D], rng: &mut MaskRng) -> [[u8; 32]; D] {
    let sel_w: [u64; D] = sh(|s| u64::from_le_bytes([sel[s]; 8]));
    let mut out = [[0u8; 32]; D];
    for w in 0..4 {
        let off = w * 8;
        let wa: [u64; D] = sh(|s| u64::from_le_bytes(a[s][off..off + 8].try_into().unwrap()));
        let wb: [u64; D] = sh(|s| u64::from_le_bytes(b[s][off..off + 8].try_into().unwrap()));
        let r = sec_mux_u64(sel_w, wa, wb, rng);
        for s in 0..D {
            out[s][off..off + 8].copy_from_slice(&r[s].to_le_bytes());
        }
    }
    out
}

/// 64-way bit-slicing of up to 64 field elements in `D` XOR shares: returns 8 bit-planes
/// `out[b][0..D]` whose `j`-th bits XOR to bit `b` of `s[0][j] + ... + s[D-1][j]`
/// (`Lean Theorem 78`).
///
/// In GF(2^8) the XOR shares of an element are Boolean shares of its byte, so no arithmetic
/// conversion is needed: each share is bit-sliced on its own (no instruction touches two shares
/// of the same element) and every plane is then refreshed with fresh masks.
fn bitslice_shares_x64<const D: usize>(src: [&[Fp]; D], rng: &mut MaskRng) -> [[u64; D]; 8] {
    let count = src[0].len();
    debug_assert!(count <= 64 && src.iter().all(|s| s.len() == count));
    // Share-major scratch: the raw planes of one share are adjacent to each other, never to the
    // same plane of another share, so a paired load or store cannot join two raw shares.
    let mut planes = [[0u64; 8]; D];
    for (sh, s) in src.into_iter().enumerate() {
        for (j, &x) in s.iter().enumerate() {
            let val = x.value() as u64;
            for (b, pb) in planes[sh].iter_mut().enumerate() {
                *pb |= ((val >> b) & 1) << j;
            }
        }
        for pb in planes[sh].iter_mut() {
            *pb = share_barrier_u64(*pb);
        }
    }
    // Refresh of every plane (as `sec_refresh_u64`), one share at a time. The pair masks are
    // drawn pair by pair, eight planes each.
    let mut m = [[[0u64; 8]; D]; D];
    for i in 0..D {
        for j in i + 1..D {
            for b in 0..8 {
                let x = rng.next_u64();
                m[i][j][b] = x;
                m[j][i][b] = x;
            }
        }
    }
    let mut u = [[0u64; D]; 8];
    for sh in 0..D {
        for b in 0..8 {
            let mut acc = planes[sh][b];
            for j in refresh_order::<D>(sh) {
                acc = share_barrier_u64(acc ^ m[sh][j][b]);
            }
            u[b][sh] = acc;
        }
    }
    for x in planes.iter_mut().flatten() {
        scrub(x);
    }
    for x in m.iter_mut().flatten().flatten() {
        scrub(x);
    }
    u
}

/// Convert a slice of `D`-share field elements into `D`-share Boolean byte shares `b` with
/// `b[0][i] ^ ... ^ b[D-1][i] == (s[0][i] + ... + s[D-1][i]).value()`: a fresh refresh of each
/// element, then its share bytes.
fn shares_to_bytes<const D: usize>(src: [&[Fp]; D], rng: &mut MaskRng) -> [Vec<u8>; D] {
    let len = src[0].len();
    for s in src.iter() {
        assert_eq!(len, s.len());
    }
    // Refresh (as `isw_refresh_fp`), one share array at a time: consecutive stores hold
    // shares of different elements, never two shares of one element.
    let mut m: Vec<Vec<Fp>> = (0..pair_count::<D>()).map(|_| vec![Fp::ZERO; len]).collect();
    for mk in m.iter_mut() {
        rng.fill_fp(mk);
    }
    let mut out: [Vec<u8>; D] = zeros_bytes_sh(len);
    for sh in 0..D {
        for i in 0..len {
            let mut acc = src[sh][i];
            for j in refresh_order::<D>(sh) {
                acc = share_barrier_fp(acc + m[pair_index::<D>(sh, j)][i]);
            }
            out[sh][i] = share_barrier_u8(acc.value());
        }
    }
    for mk in m.iter_mut() {
        zeroize_fp(mk);
    }
    out
}

/// Convert a single `D`-share field bit `a` (`a[0] + ... + a[D-1] ∈ {0, 1}`) into a 1-bit
/// `D`-share Boolean encoding `b ∈ {0, 1}^D`: after a refresh, bit 0 of the shares XORs to the
/// value (the other bits XOR to 0).
#[inline(always)] // never an out-of-line call: the ABI would pack the share bytes into one register
fn share_bit<const D: usize>(a: [Fp; D], rng: &mut MaskRng) -> [u8; D] {
    let r = isw_refresh_fp(a, rng);
    sh(|s| share_barrier_u8(r[s].value() & 1))
}

/// Output of [`zero_and_poison`].
struct ZeroCheck<const D: usize> {
    /// Pass A (primary OR-tree): `D`-share Boolean `d == 0`.
    is_zero: [u8; D],
    /// Pass B (independent re-shared A2B, OR-tree): `D`-share Boolean `d == 0`.
    dup_zero: [u8; D],
    /// Pass B (De Morgan complemented AND-tree): `D`-share Boolean `d == 0`.
    cmp_zero: [u8; D],
    /// `D`-share keyed infective poison: `fold(d) ^ (R & nonzero_B(d))` with fresh secret `R`.
    poison: [[u8; 32]; D],
    /// Public count of lanes pass A actually processed (must equal `expected_len`).
    lanes_a: usize,
    /// Public count of lanes pass B actually processed (must equal `expected_len`).
    lanes_b: usize,
}

/// Exact 64-way bitsliced, triple-encoded zero check AND keyed infective 32-byte poison on the
/// `D`-share difference `d` (all shares XORed), from `(D - 1)`-SNI gadgets.
///
/// The encodings are computed by **two independent passes** so that no single fault (one
/// loop abort, one skipped A2B, one corrupted loop bound) can force all of them to agree:
///   - pass A: A2B of `d` -> primary OR-tree (`is_zero`) and the XOR fold of `d`;
///   - pass B: A2B of a freshly re-shared copy of `d`, with its own loop bound
///     (`expected_len`, supplied by the caller) -> duplicate OR-tree (`dup_zero`) and
///     De Morgan complemented AND-tree (`cmp_zero`).
///
/// Each pass returns a public lane counter; the caller must treat
/// `lanes_a != expected_len || lanes_b != expected_len` as a fault, which catches an aborted
/// loop even if it left its accumulators in their initial "zero" state.
///
/// The poison is keyed: `poison = fold(d) ^ (R & nonzero_B(d))` with `R` a fresh `D`-share
/// uniformly random 32-byte value from the mask RNG. For `d != 0` the infected value is
/// uniform and unknown to the attacker, and it cannot cancel to zero (the unkeyed fold alone
/// is attacker-computable and vanishes whenever `d[i] == d[i+32]`) (`Lean Theorem 81`).
///
/// `abort_pass` is a test-only fault hook (0 in production): 1 aborts pass A's loop, 2 aborts
/// pass B's loop, both before the first lane.
fn zero_and_poison<const D: usize>(d: [&[Fp]; D], expected_len: usize, abort_pass: u8, rng: &mut MaskRng) -> ZeroCheck<D> {
    let len = d[0].len();
    for ds in d.iter() {
        assert_eq!(len, ds.len());
    }
    assert_eq!(len, expected_len);

    let mut any_nz = sec_refresh_u64([0u64; D], rng);
    let mut dup_nz = sec_refresh_u64([0u64; D], rng);
    let mut ones = [0u64; D];
    ones[0] = u64::MAX;
    let mut comp_zero = sec_refresh_u64(ones, rng);

    let mut poison = [[0u8; 32]; D];
    for w in 0..4 {
        let z = sec_refresh_u64([0u64; D], rng);
        for s in 0..D {
            poison[s][w * 8..(w + 1) * 8].copy_from_slice(&z[s].to_le_bytes());
        }
    }

    // ---- Pass A: primary OR-tree + XOR fold of `d` ----
    let len_a = if abort_pass == 1 { 0 } else { len };
    let mut lanes_a = 0usize;
    let mut idx = 0;
    while idx < len_a {
        let take = core::cmp::min(64, len_a - idx);
        let valid_mask: u64 = if take == 64 { u64::MAX } else { (1u64 << take) - 1 };
        let planes = bitslice_shares_x64::<D>(sh(|s| &d[s][idx..idx + take]), rng);
        for b in 0..8 {
            let bp: [u64; D] = sh(|s| share_barrier_u64(planes[b][s] & valid_mask));
            any_nz = sec_or_u64(any_nz, bp, rng);
        }
        for s in 0..D {
            for j in 0..take {
                let mut v = 0u8;
                for b in 0..8 {
                    v |= (((planes[b][s] >> j) & 1) as u8) << b;
                }
                poison[s][(idx + j) & 31] ^= share_barrier_u8(v);
            }
        }
        lanes_a = crate::ct::opaque(lanes_a + take);
        idx += take;
    }

    // ---- Pass B: independent A2B over a freshly re-shared copy of `d` ----
    let mut e: [Vec<Fp>; D] = zeros_sh(len);
    for i in 0..len {
        let r = isw_refresh_fp::<D>(sh(|s| d[s][i]), rng);
        put_fp(&mut e, i, r);
    }
    let len_b = if abort_pass == 2 { 0 } else { crate::ct::opaque(expected_len) };
    let mut lanes_b = 0usize;
    let mut idx = 0;
    while idx < len_b {
        let take = core::cmp::min(64, len_b - idx);
        let valid_mask: u64 = if take == 64 { u64::MAX } else { (1u64 << take) - 1 };
        let planes = bitslice_shares_x64::<D>(sh(|s| &e[s][idx..idx + take]), rng);
        for b in 0..8 {
            let bp: [u64; D] = sh(|s| share_barrier_u64(planes[b][s] & valid_mask));
            dup_nz = sec_or_u64(dup_nz, bp, rng);
            // De Morgan complemented AND accumulator: comp_zero &= !bp
            let bp_inv = sec_not_u64(sec_refresh_u64(bp, rng));
            comp_zero = sec_and_u64(comp_zero, bp_inv, rng);
        }
        lanes_b = crate::ct::opaque(lanes_b + take);
        idx += take;
    }
    for es in e.iter_mut() {
        zeroize_fp(es);
    }

    // Fold 64 bits down to bit 0: OR-fold for any_nz/dup_nz, AND-fold for comp_zero
    for shift in [32u32, 16, 8, 4, 2, 1] {
        #[cfg(test)]
        let probe_hi_any = tests::probe::Scope::tagged("zero_and_poison3.fold", u64::from(shift));
        // The shifted copy is refreshed: without it, two ISW partial products of the OR/AND
        // gadget hold all the shares of one lane bit (a leak of fo_ok).
        let hi_any = sec_refresh_u64(sh(|s| share_barrier_u64(any_nz[s] >> shift)), rng);
        any_nz = sec_or_u64(any_nz, hi_any, rng);
        #[cfg(test)]
        drop(probe_hi_any);

        #[cfg(test)]
        let probe_hi_dup = tests::probe::Scope::tagged("zero_and_poison3.fold", u64::from(shift));
        // The shifted copy is refreshed (as above).
        let hi_dup = sec_refresh_u64(sh(|s| share_barrier_u64(dup_nz[s] >> shift)), rng);
        dup_nz = sec_or_u64(dup_nz, hi_dup, rng);
        #[cfg(test)]
        drop(probe_hi_dup);

        #[cfg(test)]
        let probe_hi_cmp = tests::probe::Scope::tagged("zero_and_poison3.fold", u64::from(shift));
        // The shifted copy is refreshed (as above).
        let hi_cmp = sec_refresh_u64(sh(|s| share_barrier_u64(comp_zero[s] >> shift)), rng);
        comp_zero = sec_and_u64(comp_zero, hi_cmp, rng);
        #[cfg(test)]
        drop(probe_hi_cmp);
    }

    // Keyed poison: poison ^= R & broadcast(nonzero_B). `R` (all shares XORed) is fresh, uniform
    // and never recombined, so for d != 0 the poison is uniform and secret.
    let mut nz_sel: [u64; D] = sh(|s| share_barrier_u64(0u64.wrapping_sub(dup_nz[s] & 1)));
    for w in 0..4 {
        let r_w: [u64; D] = sh(|_| rng.next_u64());
        let key = sec_and_u64(nz_sel, r_w, rng);
        for s in 0..D {
            let off = w * 8;
            let cur = u64::from_le_bytes(poison[s][off..off + 8].try_into().unwrap());
            poison[s][off..off + 8].copy_from_slice(&share_barrier_u64(cur ^ key[s]).to_le_bytes());
        }
    }

    let is_zero: [u8; D] = sh(|s| share_barrier_u8(((any_nz[s] & 1) as u8) ^ (s == 0) as u8));
    let dup_zero: [u8; D] = sh(|s| share_barrier_u8(((dup_nz[s] & 1) as u8) ^ (s == 0) as u8));
    let cmp_zero: [u8; D] = sh(|s| share_barrier_u8((comp_zero[s] & 1) as u8));
    // Wipe the share accumulators and the poison selector (they encode the zero-check result).
    scrub_arr(&mut any_nz);
    scrub_arr(&mut dup_nz);
    scrub_arr(&mut comp_zero);
    scrub_arr(&mut nz_sel);
    ZeroCheck { is_zero, dup_zero, cmp_zero, poison, lanes_a, lanes_b }
}

// ============================================================================
// D-Share Rivain-Prouff / ISW Arithmetic Gadgets over GF(2^8)
// ============================================================================

/// ISW refresh of `D` shares over GF(2^8) with the `D (D - 1) / 2` pair masks, each added to
/// two shares in [`refresh_order`]; `(D - 1)`-SNI. Each share adds a distinct first mask, so no
/// pair of first-step intermediates cancels a mask even when lifting a 1-share input.
#[inline(always)] // never an out-of-line call: the ABI would pack the share bytes into one register
fn isw_refresh_fp<const D: usize>(a: [Fp; D], rng: &mut MaskRng) -> [Fp; D] {
    #[cfg(test)]
    let _probe = tests::probe::Scope::new("isw_refresh3_fp");
    let r = pair_masks_fp::<D>(rng);
    let mut y = a;
    for i in 0..D {
        for j in refresh_order::<D>(i) {
            y[i] = share_barrier_fp(y[i] + r[i][j]);
        }
    }
    #[cfg(test)]
    if D == 3 {
        tests::probe::isw_refresh3_fp(three(&a), pairs3(&r), three(&y));
    }
    y
}

/// ISW field multiplication `a * b` of `D` shares over GF(2^8), with a fresh refresh of `b`
/// (safe even when `a` and `b` are correlated or identical); `(D - 1)`-SNI.
#[inline(always)] // never an out-of-line call: the ABI would pack the share bytes into one register
fn isw_mul_ref<const D: usize>(a: [Fp; D], b: [Fp; D], rng: &mut MaskRng) -> [Fp; D] {
    #[cfg(test)]
    let _probe = tests::probe::Scope::new("isw_mul3_ref");
    let br = isw_refresh_fp(b, rng);
    let r = pair_masks_fp::<D>(rng);
    let mut z = [[Fp::ZERO; D]; D];
    for i in 0..D {
        for j in i + 1..D {
            z[i][j] = share_barrier_fp(share_barrier_fp(r[i][j] + a[i] * br[j]) + a[j] * br[i]);
        }
    }
    let mut c = [Fp::ZERO; D];
    for i in 0..D {
        let mut acc = a[i] * br[i];
        for j in 0..D {
            if j < i {
                acc = share_barrier_fp(acc + z[j][i]);
            } else if j > i {
                acc = share_barrier_fp(acc + r[i][j]);
            }
        }
        c[i] = acc;
    }
    #[cfg(test)]
    if D == 3 {
        tests::probe::isw_mul3_ref(three(&a), three(&b), three(&br), pairs3(&r), [z[0][1], z[0][2], z[1][2]], three(&c));
    }
    c
}

/// `a^(2^e)` share by share. Squaring is GF(2)-linear in characteristic 2
/// (`(a0 + ... + a_{D-1})^2 = a0^2 + ... + a_{D-1}^2`), so it needs no masks and never combines
/// shares.
#[inline(always)] // never an out-of-line call: the ABI would pack the share bytes into one register
fn isw_pow2k<const D: usize>(a: [Fp; D], e: u32) -> [Fp; D] {
    #[cfg(test)]
    let _probe = tests::probe::Scope::new("isw_pow2k3");
    let mut out = a;
    for _ in 0..e {
        out = sh(|s| share_barrier_fp(out[s] * out[s]));
    }
    #[cfg(test)]
    if D == 3 {
        tests::probe::isw_pow2k3(three(&a), e, three(&out));
    }
    out
}

/// Inverse `a^254` AND nonzero indicator `a^255 ∈ {0, 1}` of `D` shares (Rivain-Prouff chain:
/// share-wise squarings and 5 ISW multiplications, each of which refreshes its second operand,
/// so correlated operands such as `x^2` and `x` are safe).
#[inline(always)] // never an out-of-line call: the ABI would pack the share bytes into one register
fn isw_inv_and_nz<const D: usize>(x1: [Fp; D], rng: &mut MaskRng) -> ([Fp; D], [Fp; D]) {
    #[cfg(test)]
    let _probe = tests::probe::Scope::new("isw_inv_and_nz3");
    let x2 = isw_pow2k(x1, 1);
    let x3 = isw_mul_ref(x2, x1, rng);
    let x12 = isw_pow2k(x3, 2);
    let x15 = isw_mul_ref(x12, x3, rng);
    let x240 = isw_pow2k(x15, 4);
    let x252 = isw_mul_ref(x240, x12, rng);
    let x254 = isw_mul_ref(x252, x2, rng);
    let x255 = isw_mul_ref(x254, x1, rng);
    #[cfg(test)]
    if D == 3 {
        tests::probe::isw_inv_and_nz3(three(&x1), three(&x254), three(&x255));
    }
    (x254, x255)
}

/// ISW dot product of `D`-share vectors `a · b` over GF(2^8), with a fresh refresh of every
/// element of `b` (into `b_tmp`).
#[inline(always)] // never an out-of-line call: the ABI would pack the share bytes into one register
fn isw_dot_ref<const D: usize>(a: [&[Fp]; D], b: [&[Fp]; D], b_tmp: &mut [Vec<Fp>; D], rng: &mut MaskRng) -> [Fp; D] {
    let len = a[0].len();
    for i in 0..len {
        let r = isw_refresh_fp::<D>(sh(|s| b[s][i]), rng);
        put_fp(b_tmp, i, r);
    }
    for bt in b_tmp.iter() {
        share_barrier_slice(bt);
    }

    let r = pair_masks_fp::<D>(rng);
    let mut z = [[Fp::ZERO; D]; D];
    for i in 0..D {
        for j in i + 1..D {
            z[i][j] = share_barrier_fp(
                share_barrier_fp(r[i][j] + dot_fp(a[i], &b_tmp[j][..len])) + dot_fp(a[j], &b_tmp[i][..len]),
            );
        }
    }
    let mut c = [Fp::ZERO; D];
    for i in 0..D {
        let mut acc = dot_fp(a[i], &b_tmp[i][..len]);
        for j in 0..D {
            if j < i {
                acc = share_barrier_fp(acc + z[j][i]);
            } else if j > i {
                acc = share_barrier_fp(acc + r[i][j]);
            }
        }
        c[i] = acc;
    }
    c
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

/// Boolean-masked FIPS-202 `Keccak-f[1600]` permutation on `D` shares (`(D - 1)`-SNI chi).
#[inline(never)]
fn keccak_f1600_masked<const D: usize>(st: &mut [[u64; 25]; D], rng: &mut MaskRng) {
    let mut a = *st;
    // All post-theta/rho/pi shares live side by side here; wipe them after the last round.
    let mut b = [[0u64; 25]; D];
    for &rc in &KECCAK_RC {
        for s in 0..D {
            b[s] = keccak_theta_rho_pi_share(&a[s]);
        }
        for row in 0..5 {
            let base = row * 5;
            for x in 0..5 {
                let i = base + x;
                let i1 = base + ((x + 1) % 5);
                let i2 = base + ((x + 2) % 5);
                let mut x1: [u64; D] = sh(|s| b[s][i1]);
                x1[0] = !x1[0];
                let x2: [u64; D] = sh(|s| b[s][i2]);
                let p = sec_and_u64(x1, x2, rng);
                for s in 0..D {
                    a[s][i] = share_barrier_u64(b[s][i] ^ p[s]);
                }
            }
        }
        a[0][0] = share_barrier_u64(a[0][0] ^ rc);
    }
    *st = a;
    for s in 0..D {
        zeroize_u64(&mut a[s]);
        zeroize_u64(&mut b[s]);
    }
}

/// Boolean-masked FIPS-202 SHAKE256 sponge on `D` shares (bit-exact to `Shake256`).
struct MaskedShake256<const D: usize> {
    st: [[u64; 25]; D],
    buf: [[u8; KECCAK_RATE_BYTES]; D],
    pos: usize,
    squeezing: bool,
}

impl<const D: usize> Drop for MaskedShake256<D> {
    fn drop(&mut self) {
        for s in 0..D {
            zeroize_u64(&mut self.st[s]);
            zeroize_bytes(&mut self.buf[s]);
        }
    }
}

impl<const D: usize> MaskedShake256<D> {
    fn new(rng: &mut MaskRng) -> Self {
        let mut st = [[0u64; 25]; D];
        for i in 0..25 {
            let z = sec_refresh_u64([0u64; D], rng);
            for s in 0..D {
                st[s][i] = z[s];
            }
        }
        Self {
            st,
            buf: [[0u8; KECCAK_RATE_BYTES]; D],
            pos: 0,
            squeezing: false,
        }
    }

    fn absorb_block(&mut self, rng: &mut MaskRng) {
        for s in 0..D {
            for i in 0..KECCAK_RATE_WORDS {
                let w = u64::from_le_bytes(self.buf[s][i * 8..(i + 1) * 8].try_into().unwrap());
                self.st[s][i] = share_barrier_u64(self.st[s][i] ^ w);
            }
        }
        keccak_f1600_masked(&mut self.st, rng);
    }

    fn update_public(&mut self, mut data: &[u8], rng: &mut MaskRng) {
        assert!(!self.squeezing, "cannot absorb after squeezing");
        while !data.is_empty() {
            let take = core::cmp::min(KECCAK_RATE_BYTES - self.pos, data.len());
            self.buf[0][self.pos..self.pos + take].copy_from_slice(&data[..take]);
            for s in 1..D {
                self.buf[s][self.pos..self.pos + take].fill(0);
            }
            self.pos += take;
            data = &data[take..];
            if self.pos == KECCAK_RATE_BYTES {
                self.absorb_block(rng);
                self.pos = 0;
            }
        }
    }

    fn update_masked(&mut self, d: [&[u8]; D], rng: &mut MaskRng) {
        assert!(!self.squeezing, "cannot absorb after squeezing");
        let len = d[0].len();
        for ds in d.iter() {
            assert_eq!(len, ds.len());
        }
        let mut off = 0;
        while off < len {
            let take = core::cmp::min(KECCAK_RATE_BYTES - self.pos, len - off);
            for s in 0..D {
                self.buf[s][self.pos..self.pos + take].copy_from_slice(&d[s][off..off + take]);
            }
            self.pos += take;
            off += take;
            if self.pos == KECCAK_RATE_BYTES {
                self.absorb_block(rng);
                self.pos = 0;
            }
        }
    }

    fn dump_state_to_buf(&mut self) {
        for s in 0..D {
            for i in 0..KECCAK_RATE_WORDS {
                self.buf[s][i * 8..(i + 1) * 8].copy_from_slice(&self.st[s][i].to_le_bytes());
            }
        }
    }

    fn finalize_if_needed(&mut self, rng: &mut MaskRng) {
        if self.squeezing {
            return;
        }
        for s in 0..D {
            self.buf[s][self.pos..KECCAK_RATE_BYTES].fill(0);
        }
        self.buf[0][self.pos] ^= 0x1F;
        self.buf[0][KECCAK_RATE_BYTES - 1] ^= 0x80;
        self.absorb_block(rng);
        self.dump_state_to_buf();
        self.pos = 0;
        self.squeezing = true;
    }

    fn squeeze(&mut self, out: [&mut [u8]; D], rng: &mut MaskRng) {
        let len = out[0].len();
        for o in out.iter() {
            assert_eq!(len, o.len());
        }
        self.finalize_if_needed(rng);
        let mut off = 0;
        while off < len {
            if self.pos == KECCAK_RATE_BYTES {
                keccak_f1600_masked(&mut self.st, rng);
                self.dump_state_to_buf();
                self.pos = 0;
            }
            let take = core::cmp::min(KECCAK_RATE_BYTES - self.pos, len - off);
            for s in 0..D {
                out[s][off..off + take].copy_from_slice(&self.buf[s][self.pos..self.pos + take]);
            }
            self.pos += take;
            off += take;
        }
    }

    fn squeeze_32(&mut self, rng: &mut MaskRng) -> [[u8; 32]; D] {
        let mut o = [[0u8; 32]; D];
        {
            let refs: [&mut [u8]; D] = {
                let mut it = o.iter_mut();
                sh(|_| &mut it.next().unwrap()[..])
            };
            self.squeeze(refs, rng);
        }
        o
    }

    /// Masked counterpart to `Shake256::squeeze_fp`: one output byte per element, and the
    /// Boolean byte shares of the sponge output are the field shares.
    fn squeeze_fp_secret_masked(&mut self, out: &mut [Vec<Fp>; D], rng: &mut MaskRng) {
        let refs: [&mut [u8]; D] = {
            let mut it = out.iter_mut();
            sh(|_| Fp::slice_as_bytes_mut(it.next().unwrap()))
        };
        self.squeeze(refs, rng);
    }
}

// ============================================================================
// D-Share Masked Gauss-Jordan Nullspace Extractor
// ============================================================================

/// `D`-share probing-secure masked Gauss–Jordan right-nullspace extractor over GF(2^8)
/// (`Lean Theorem 43` + `Lean Theorem 76`).
#[allow(clippy::type_complexity)]
fn ct_masked_right_nullspace_fixed<const D: usize>(
    a_in: &[Matrix; D],
    t: usize,
    rng: &mut MaskRng,
) -> ([Vec<Vec<Fp>>; D], [Fp; D]) {
    let m = a_in[0].rows;
    let n = a_in[0].cols;
    debug_assert!(a_in.iter().all(|x| x.rows == m));
    let npairs = pair_count::<D>();

    let mut a: [Matrix; D] = a_in.clone();

    let mut row_used: [Vec<Fp>; D] = zeros_sh(m);
    let mut is_piv_col: [Vec<Fp>; D] = zeros_sh(n);
    let mut piv_oh: [Vec<Fp>; D] = zeros_sh(n * m);

    let mut piv_row: [Vec<Fp>; D] = zeros_sh(n);
    let mut new_row: [Vec<Fp>; D] = zeros_sh(n);
    let mut col_tmp: [Vec<Fp>; D] = zeros_sh(m);
    let mut ref_tmp: [Vec<Fp>; D] = zeros_sh(m);
    let mut r_vec: Vec<Vec<Fp>> = (0..npairs).map(|_| vec![Fp::ZERO; n]).collect();
    let mut z_vec: Vec<Vec<Fp>> = (0..npairs).map(|_| vec![Fp::ZERO; n]).collect();

    // ISW SIMD scalar-by-vector multiply-accumulate `dst += sc * vec` on `D` shares. Each cross
    // term `z_ij` touches only shares `i` and `j`, never all shares of `vec` (which would close
    // the 2-probe difference leak `w1 - w0 = sc[0] * vec_plain`). The shares of `sc` arrive by
    // reference: a share array by value would be packed into one register when this closure is
    // called out of line.
    let isw_simd_mac = |dst: &mut [Vec<Fp>; D],
                        sc: &[Fp; D],
                        v: [&[Fp]; D],
                        r: &mut [Vec<Fp>],
                        z: &mut [Vec<Fp>],
                        mrng: &mut MaskRng| {
        for rp in r.iter_mut() {
            mrng.fill_fp(rp);
        }
        for (zp, rp) in z.iter_mut().zip(r.iter()) {
            zp.copy_from_slice(rp);
        }
        // z_ij = r_ij + sc_i * v_j + sc_j * v_i (shares i and j only)
        for i in 0..D {
            for j in i + 1..D {
                let zp = &mut z[pair_index::<D>(i, j)];
                ct_row_elim(zp, -sc[i], v[j]);
                share_barrier_slice(zp);
                ct_row_elim(zp, -sc[j], v[i]);
                share_barrier_slice(zp);
            }
        }
        // dst_i += sc_i * v_i + sum_{j < i} z_ji + sum_{j > i} r_ij
        for i in 0..D {
            ct_row_elim(&mut dst[i], -sc[i], v[i]);
            for j in 0..D {
                if j < i {
                    ct_row_elim(&mut dst[i], -Fp::ONE, &z[pair_index::<D>(j, i)]);
                } else if j > i {
                    ct_row_elim(&mut dst[i], Fp::ONE, &r[pair_index::<D>(i, j)]);
                }
            }
            share_barrier_slice(&dst[i]);
        }
    };

    for c in 0..n {
        // 1. Find first unused row i with A[i, c] != 0 in D-share arithmetic
        let mut found = [Fp::ZERO; D];
        for i in 0..m {
            let (_, nz) = isw_inv_and_nz(get_sh(&a, i, c), rng);
            let not_found = one_minus(found);
            let avail = one_minus(at_fp(&row_used, i));
            let t1 = isw_mul_ref(not_found, avail, rng);
            let pick = isw_mul_ref(t1, nz, rng);
            for s in 0..D {
                piv_oh[s][c * m + i] = pick[s];
                row_used[s][i] += pick[s];
                found[s] += pick[s];
            }
        }
        put_fp(&mut is_piv_col, c, found);

        // 2. Gather pivot row via D-share ISW dot products
        let oh_c: [&[Fp]; D] = sh(|s| &piv_oh[s][c * m..(c + 1) * m]);
        for j in 0..n {
            for s in 0..D {
                for i in 0..m {
                    col_tmp[s][i] = a[s].get(i, j);
                }
            }
            let v = isw_dot_ref(oh_c, slices(&col_tmp), &mut ref_tmp, rng);
            put_fp(&mut piv_row, j, v);
        }

        // 3. Normalize pivot row in D-share arithmetic
        let (inv, _) = isw_inv_and_nz(at_fp(&piv_row, c), rng);
        for j in 0..n {
            let nv = isw_mul_ref(at_fp(&piv_row, j), inv, rng);
            put_fp(&mut piv_row, j, nv);
        }

        // 4. Simultaneous row update: A_new[i] = (1 - pm) * A[i] + (pm - eff_f) * piv_row
        //    with a vector refresh before the cross-share SIMD `ct_row_elim`
        for i in 0..m {
            let pm = at_fp(&piv_oh, c * m + i);
            let not_pm = one_minus(pm);
            let factor = isw_mul_ref(not_pm, get_sh(&a, i, c), rng);
            let eff_f = isw_mul_ref(factor, found, rng);

            let alpha = isw_refresh_fp(not_pm, rng);
            let beta = isw_refresh_fp::<D>(sh(|s| pm[s] - eff_f[s]), rng);

            for nr in new_row.iter_mut() {
                nr.fill(Fp::ZERO);
            }
            let a_rows: [&[Fp]; D] = sh(|s| a[s].row(i));
            isw_simd_mac(&mut new_row, &alpha, a_rows, &mut r_vec, &mut z_vec, rng);
            isw_simd_mac(&mut new_row, &beta, slices(&piv_row), &mut r_vec, &mut z_vec, rng);

            for s in 0..D {
                a[s].row_mut(i).copy_from_slice(&new_row[s]);
            }
        }
    }

    // 5. Extract `t` masked right-nullspace vectors in D-share arithmetic
    let mut at: [Matrix; D] = sh(|s| a[s].transpose());
    let mut out: [Vec<Vec<Fp>>; D] = sh(|_| vec![vec![Fp::ZERO; n]; t]);
    let mut slot_filled: [Vec<Fp>; D] = zeros_sh(t);
    let mut cur: [Vec<Fp>; D] = zeros_sh(n);

    for fc in 0..n {
        let is_free = one_minus(at_fp(&is_piv_col, fc));
        let col_fc: [&[Fp]; D] = sh(|s| at[s].row(fc));

        for pc in 0..n {
            if pc == fc {
                let fr = isw_refresh_fp(is_free, rng);
                put_fp(&mut cur, pc, fr);
            } else {
                let oh_pc: [&[Fp]; D] = sh(|s| &piv_oh[s][pc * m..(pc + 1) * m]);
                let val = isw_dot_ref(oh_pc, col_fc, &mut ref_tmp, rng);
                let write_bit = isw_mul_ref(is_free, at_fp(&is_piv_col, pc), rng);
                let e = isw_mul_ref(write_bit, sh(|s| -val[s]), rng);
                put_fp(&mut cur, pc, e);
            }
        }

        let mut placed = [Fp::ZERO; D];
        for slot in 0..t {
            let not_placed = one_minus(placed);
            let not_filled = one_minus(at_fp(&slot_filled, slot));
            let t1 = isw_mul_ref(is_free, not_placed, rng);
            let take = isw_mul_ref(t1, not_filled, rng);
            let tk = isw_refresh_fp(take, rng);
            let mut slot_dst: [Vec<Fp>; D] = sh(|s| core::mem::take(&mut out[s][slot]));
            isw_simd_mac(&mut slot_dst, &tk, slices(&cur), &mut r_vec, &mut z_vec, rng);
            for (s, d) in slot_dst.into_iter().enumerate() {
                out[s][slot] = d;
            }
            for s in 0..D {
                slot_filled[s][slot] += take[s];
                placed[s] += take[s];
            }
        }
    }

    let has_t = if t > 0 { at_fp(&slot_filled, t - 1) } else { [Fp::ZERO; D] };

    for s in 0..D {
        a[s].zeroize();
        at[s].zeroize();
        zeroize_fp(&mut row_used[s]);
        zeroize_fp(&mut is_piv_col[s]);
        zeroize_fp(&mut piv_oh[s]);
        zeroize_fp(&mut piv_row[s]);
        zeroize_fp(&mut new_row[s]);
        zeroize_fp(&mut col_tmp[s]);
        zeroize_fp(&mut ref_tmp[s]);
        zeroize_fp(&mut slot_filled[s]);
        zeroize_fp(&mut cur[s]);
    }
    for v in r_vec.iter_mut().chain(z_vec.iter_mut()) {
        zeroize_fp(v);
    }

    (out, has_t)
}

// ============================================================================
// D-Share MaskedSecretKey & Persistent DFA MAC
// ============================================================================

/// XOR-masked & DFA-authenticated `SecretKey` over GF(2^8) in `D` shares, with no plaintext
/// secret or MAC-tag storage. Use it through the aliases [`MaskedSecretKey`] (3 shares) and
/// [`MaskedSecretKey5`] (5 shares).
///
/// `D = 3` is second-order secure when every leakage sample depends on one intermediate value.
/// `D = 5` stays second-order secure when a sample depends on two values at once (the old and
/// new contents of a register or a bus), which is how in-order cores such as the Cortex-M leak
/// and which the compiler, not the source code, controls (see `scripts/leakage_sim.py`). It
/// takes about 2.7 times as long as `D = 3`. Intentionally NOT `Clone` to prevent accidental
/// duplication or reuse of unrefreshed shares across invocations; fields are crate-private so
/// callers cannot copy, recombine, or reshape individual shares.
#[must_use]
pub struct MaskedSecretKeyN<const D: usize> {
    pub(crate) params: Params,
    /// Shares of `S_L` (`v x o` each).
    pub(crate) s_l: [Matrix; D],
    /// Shares of `S_R` (`v x o` each).
    pub(crate) s_r: [Matrix; D],
    /// Boolean shares of the implicit-rejection seed.
    pub(crate) s_rej: [[u8; REJ_SEED_BYTES]; D],
    /// Dense full-rank linear MAC matrices `A_L, A_R in GF(2^8)^{4 x v}` and the shares of the tags
    pub(crate) mac_a_l: Matrix,      // 4 x v
    pub(crate) mac_a_r: Matrix,      // 4 x v
    pub(crate) mac_t_l: [Matrix; D], // 4 x o each
    pub(crate) mac_t_r: [Matrix; D], // 4 x o each
    /// Commitment authenticating `(mac_a_l, mac_a_r)` against bit-flips and zero-MAC tampering
    pub(crate) mac_a_commit: [u8; 32],
    /// Commitment authenticating `s_rej` (all shares XORed) against persistent RAM flips
    pub(crate) s_rej_commit: [u8; 32],
    pub(crate) pk: PublicKey,
    pub(crate) pk_hash: [u8; 32],
    /// Per-key decapsulation counter mixed into every call's mask seed (with the caller's
    /// `fresh_entropy`), so reusing an entropy value never repeats the mask stream within the
    /// lifetime of this in-memory key. Not serialized: it restarts at 0 after
    /// `from_bytes` unless restored with `advance_call_counter`.
    pub(crate) call_counter: u64,
}

/// The masked secret key with 3 shares: second order when each leakage sample depends on one
/// intermediate value (see [`MaskedSecretKeyN`]).
pub type MaskedSecretKey = MaskedSecretKeyN<3>;

/// The masked secret key with 5 shares: second order also under transition leakage (see
/// [`MaskedSecretKeyN`]).
pub type MaskedSecretKey5 = MaskedSecretKeyN<5>;

impl<const D: usize> fmt::Debug for MaskedSecretKeyN<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MaskedSecretKey")
            .field("params", &self.params.name)
            .field("shares", &D)
            .field("share_values", &"[REDACTED]")
            .field("pk_hash", &self.pk_hash)
            .finish()
    }
}

impl<const D: usize> Drop for MaskedSecretKeyN<D> {
    fn drop(&mut self) {
        for s in 0..D {
            self.s_l[s].zeroize();
            self.s_r[s].zeroize();
            self.mac_t_l[s].zeroize();
            self.mac_t_r[s].zeroize();
            zeroize_bytes(&mut self.s_rej[s]);
        }
        self.mac_a_l.zeroize();
        self.mac_a_r.zeroize();
        zeroize_bytes(&mut self.mac_a_commit);
        zeroize_bytes(&mut self.s_rej_commit);
    }
}

/// Compute `A * S` (`k x o`) as scalar-times-row updates (`Matrix::mul`).
fn mul_mac_rows(a: &Matrix, s: &Matrix) -> Matrix {
    debug_assert_eq!(s.rows, a.cols);
    a.mul(s)
}

fn sample_full_rank_mac_a(v: usize, xof: &mut Shake256) -> Matrix {
    assert!(v >= DFA_CHECK_ROUNDS);
    let mut u_data = vec![Fp::ZERO; DFA_CHECK_ROUNDS * v];
    xof.squeeze_fp(&mut u_data);
    let mut buf = [0u8; 8];
    for r in 0..DFA_CHECK_ROUNDS {
        for c in 0..r {
            u_data[r * v + c] = Fp::ZERO;
        }
        xof.squeeze(&mut buf);
        u_data[r * v + r] = ct_nonzero_fp_from_u64(u64::from_le_bytes(buf));
    }
    let mut u_mat = Matrix::from_vec(DFA_CHECK_ROUNDS, v, u_data);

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

/// Constant-time full-row-rank test of a secret `r x c` matrix (`r <= c`, `r <= 254`): returns
/// `0xFF` iff its rank is `r`. The column-major solver flags full column rank of the transpose;
/// with `b = 0` the system is always consistent, so the flag is exactly the rank condition.
/// Replaces `Matrix::rank`, whose pivot search branches on the data.
fn ct_full_row_rank(m: &Matrix) -> u8 {
    let (r, c) = (m.rows, m.cols);
    assert!(r <= c && r <= 254);
    let mut at = m.transpose(); // c x r
    let b = vec![Fp::ZERO; c];
    let mut x = vec![Fp::ZERO; r];
    let mut wf = vec![Fp::ZERO; crate::decaps_core::solve_unique_scratch_fp_len(c, r)];
    let mut wu = vec![0u8; 2 * crate::decaps_core::pad32(c)];
    let ok = crate::decaps_core::ct_solve_unique(&at.data, &b, c, r, &mut x, &mut wf, &mut wu);
    at.zeroize();
    zeroize_fp(&mut x);
    zeroize_fp(&mut wf);
    zeroize_bytes(&mut wu);
    ok
}

fn compute_mac_a_commit(params_id: u8, pk_hash: &[u8; 32], mac_a_l: &Matrix, mac_a_r: &Matrix) -> [u8; 32] {
    let al_b = mac_a_l.to_bytes();
    let ar_b = mac_a_r.to_bytes();
    domain::shake256_32(domain::MACA_COMMIT, params_id, &[pk_hash, &al_b, &ar_b])
}

/// Length of a serialized [`MaskedSecretKey`] with `d` shares
/// (`params.masked_sk_bytes()` for `d = 3`).
pub const fn masked_sk_bytes_with_shares(params: &Params, d: usize) -> usize {
    params.masked_sk_bytes() + (d - 3) * (2 * params.v() * params.o + REJ_SEED_BYTES + 2 * DFA_CHECK_ROUNDS * params.o)
}

/// Start the XOF that derives the shares of a fresh or refreshed key. For `D = 3` it is the
/// original stream, so 3-share keys are unchanged; other share counts also absorb `D`.
fn share_xof<const D: usize>(tag: &[u8], params_id: u8, seed: &[u8; 32]) -> Shake256 {
    let mut xof = domain::shake256(tag, params_id);
    xof.update(seed);
    if D != 3 {
        xof.update(&[D as u8]);
    }
    xof
}

impl<const D: usize> MaskedSecretKeyN<D> {
    /// Number of shares.
    pub const SHARES: usize = D;

    #[inline]
    pub fn params(&self) -> Params {
        self.params
    }

    #[inline]
    pub fn pk(&self) -> &PublicKey {
        &self.pk
    }

    #[inline]
    pub fn pk_hash(&self) -> &[u8; 32] {
        &self.pk_hash
    }

    /// Number of masked decapsulations run on this in-memory key (mixed into every per-call mask
    /// seed). It is not part of the serialized key: persist it next to the key, and restore it
    /// with [`Self::advance_call_counter`] after `from_bytes`, to keep the entropy-reuse guard
    /// across reloads.
    #[inline]
    pub fn call_counter(&self) -> u64 {
        self.call_counter
    }

    /// Raises the call counter to at least `floor` and never lowers it. Pass a persisted
    /// [`Self::call_counter`] value or a hardware monotonic counter after reloading a key, so
    /// per-call mask seeds do not repeat values used before the reload even if `fresh_entropy`
    /// repeats (e.g. a weak RNG after a cold boot). Persist the counter BEFORE using a call's
    /// result (or reserve ahead, e.g. persist `counter + 1024` and restore that), so a crash
    /// cannot roll it back. This does not replace fresh, unpredictable entropy.
    pub fn advance_call_counter(&mut self, floor: u64) {
        self.call_counter = core::cmp::max(self.call_counter, floor);
    }

    /// Test/fault-injection-harness hook: adds 1 to one entry of the first `S_L` share, which
    /// the Layer 1 share-MAC must then reject. Used by `examples/fi_target.rs`.
    #[doc(hidden)]
    pub fn fi_corrupt_share_for_testing(&mut self) {
        self.s_l[0].data[0] += Fp::ONE;
    }

    /// Serialized length for these parameters (`params.masked_sk_bytes()` for 3 shares).
    pub const fn serialized_len(params: &Params) -> usize {
        masked_sk_bytes_with_shares(params, D)
    }

    /// Convert an unmasked `SecretKey` into a `D`-share DPA-masked & DFA-authenticated
    /// `MaskedSecretKey` using fresh uniform randomness from `mask_seed`.
    pub fn from_secret_key(sk: &SecretKey, mask_seed: &[u8; 32]) -> Self {
        const { assert_share_count::<D>() };
        let _dit = crate::ct::DitGuard::new();
        assert!(sk.params.validate(), "invalid BiVine-KEM parameter set");
        let v = sk.params.v();
        let o = sk.params.o;
        let ko = DFA_CHECK_ROUNDS * o;
        let mut xof = share_xof::<D>(domain::MASK3_INIT, sk.params.id, mask_seed);

        // Shares 0..D-1 are uniform; the last share completes the sum.
        let mut sl: [Vec<Fp>; D] = zeros_sh(v * o);
        let mut sr: [Vec<Fp>; D] = zeros_sh(v * o);
        let mut tl: [Vec<Fp>; D] = zeros_sh(ko);
        let mut tr: [Vec<Fp>; D] = zeros_sh(ko);
        for x in sl.iter_mut().take(D - 1) {
            xof.squeeze_fp(x);
        }
        for x in sr.iter_mut().take(D - 1) {
            xof.squeeze_fp(x);
        }
        let mac_a_l = sample_full_rank_mac_a(v, &mut xof);
        let mac_a_r = sample_full_rank_mac_a(v, &mut xof);
        for x in tl.iter_mut().take(D - 1) {
            xof.squeeze_fp(x);
        }
        for x in tr.iter_mut().take(D - 1) {
            xof.squeeze_fp(x);
        }
        let mut s_rej = [[0u8; REJ_SEED_BYTES]; D];
        for x in s_rej.iter_mut().take(D - 1) {
            *x = xof.squeeze_96();
        }

        let mut full_tl = mul_mac_rows(&mac_a_l, &sk.s_l);
        let mut full_tr = mul_mac_rows(&mac_a_r, &sk.s_r);
        let complete = |shares: &mut [Vec<Fp>; D], full: &[Fp]| {
            for i in 0..full.len() {
                let mut x = full[i];
                for sh in shares.iter().take(D - 1) {
                    x -= sh[i];
                }
                shares[D - 1][i] = x;
            }
        };
        complete(&mut sl, &sk.s_l.data);
        complete(&mut sr, &sk.s_r.data);
        complete(&mut tl, &full_tl.data);
        complete(&mut tr, &full_tr.data);
        for i in 0..REJ_SEED_BYTES {
            let mut x = sk.s_rej[i];
            for sh in s_rej.iter().take(D - 1) {
                x ^= sh[i];
            }
            s_rej[D - 1][i] = x;
        }
        full_tl.zeroize();
        full_tr.zeroize();

        let mac_a_commit = compute_mac_a_commit(sk.params.id, &sk.pk_hash, &mac_a_l, &mac_a_r);
        let s_rej_commit = domain::shake256_32(domain::SREJ_COMMIT, sk.params.id, &[&sk.pk_hash, &sk.s_rej]);

        let take = |x: &mut [Vec<Fp>; D], rows: usize| -> [Matrix; D] {
            sh(|s| Matrix::from_vec(rows, o, core::mem::take(&mut x[s])))
        };
        let msk = Self {
            params: sk.params,
            s_l: take(&mut sl, v),
            s_r: take(&mut sr, v),
            s_rej,
            mac_a_l,
            mac_a_r,
            mac_t_l: take(&mut tl, DFA_CHECK_ROUNDS),
            mac_t_r: take(&mut tr, DFA_CHECK_ROUNDS),
            mac_a_commit,
            s_rej_commit,
            pk: sk.pk.clone(),
            pk_hash: sk.pk_hash,
            call_counter: 0,
        };
        // `s_rej` is a `Copy` array: scrub the stack original now that it is moved in.
        for x in s_rej.iter_mut() {
            zeroize_bytes(x);
        }
        msk
    }

    /// Constant-time homomorphic share-integrity check (for load/unit verification). Inside
    /// decapsulation, `verify_share_mac_masked` is used so `s_rej` is NEVER unmasked!
    pub fn verify_share_mac_ct(&self) -> u8 {
        let mut tl: [Matrix; D] = sh(|s| mul_mac_rows(&self.mac_a_l, &self.s_l[s]));
        let mut tr: [Matrix; D] = sh(|s| mul_mac_rows(&self.mac_a_r, &self.s_r[s]));

        let mut diff_acc: u8 = 0;
        for i in 0..self.mac_t_l[0].data.len() {
            let mut dl = Fp::ZERO;
            let mut dr = Fp::ZERO;
            for s in 0..D {
                dl += tl[s].data[i] - self.mac_t_l[s].data[i];
                dr += tr[s].data[i] - self.mac_t_r[s].data[i];
            }
            diff_acc |= dl.value();
            diff_acc |= dr.value();
        }

        let mut mac_com = compute_mac_a_commit(self.params.id, &self.pk_hash, &self.mac_a_l, &self.mac_a_r);
        for i in 0..32 {
            diff_acc |= mac_com[i] ^ self.mac_a_commit[i];
        }

        let mut s_rej_tmp = [0u8; REJ_SEED_BYTES];
        for i in 0..REJ_SEED_BYTES {
            s_rej_tmp[i] = self.s_rej.iter().fold(0u8, |acc, sh| acc ^ sh[i]);
        }
        let mut com = domain::shake256_32(domain::SREJ_COMMIT, self.params.id, &[&self.pk_hash, &s_rej_tmp]);
        for i in 0..32 {
            diff_acc |= com[i] ^ self.s_rej_commit[i];
        }

        for s in 0..D {
            tl[s].zeroize();
            tr[s].zeroize();
        }
        zeroize_bytes(&mut mac_com);
        zeroize_bytes(&mut s_rej_tmp);
        zeroize_bytes(&mut com);
        diff_acc
    }

    /// DPA-masked homomorphic share-integrity check with shuffled MAC row order: NEVER
    /// reconstructs `S_L`, `S_R`, `T_L`, `T_R`, or `s_rej` in plaintext!
    fn verify_share_mac_masked(&self, mask_rng: &mut MaskRng) -> u8 {
        let mut tl: [Matrix; D] = sh(|s| {
            let m = mul_mac_rows(&self.mac_a_l, &self.s_l[s]);
            share_barrier_slice(&m.data);
            m
        });
        let mut tr: [Matrix; D] = sh(|s| {
            let m = mul_mac_rows(&self.mac_a_r, &self.s_r[s]);
            share_barrier_slice(&m.data);
            m
        });

        let o = self.params.o;
        // Rows are checked in a random order. The rows of every operand are first put into that
        // order obliviously (one share array at a time), so the loop below reads at public
        // positions only.
        let row_shuffle = mask_rng.oblivious_shuffle(DFA_CHECK_ROUNDS);
        let mut mtl: [Vec<Fp>; D] = sh(|s| self.mac_t_l[s].data.clone());
        let mut mtr: [Vec<Fp>; D] = sh(|s| self.mac_t_r[s].data.clone());
        for m in tl.iter_mut().chain(tr.iter_mut()) {
            row_shuffle.apply(&mut m.data, o);
        }
        for m in mtl.iter_mut().chain(mtr.iter_mut()) {
            row_shuffle.apply(m, o);
        }
        let mut diff_acc: u8 = 0;
        for p in 0..DFA_CHECK_ROUNDS {
            for j in 0..o {
                let i = p * o + j;
                let dl = isw_refresh_fp::<D>(sh(|s| tl[s].data[i] - mtl[s][i]), mask_rng);
                let dr = isw_refresh_fp::<D>(sh(|s| tr[s].data[i] - mtr[s][i]), mask_rng);
                diff_acc |= recombine_fp(dl).value();
                diff_acc |= recombine_fp(dr).value();
            }
        }
        for m in mtl.iter_mut().chain(mtr.iter_mut()) {
            zeroize_fp(m);
        }
        drop(row_shuffle);

        let mut mac_com = compute_mac_a_commit(self.params.id, &self.pk_hash, &self.mac_a_l, &self.mac_a_r);
        for i in 0..32 {
            diff_acc |= mac_com[i] ^ self.mac_a_commit[i];
        }

        let mut com = {
            let mut xof = MaskedShake256::<D>::new(mask_rng);
            xof.update_public(domain::Header::new(domain::SREJ_COMMIT, self.params.id).as_bytes(), mask_rng);
            xof.update_public(&self.pk_hash, mask_rng);
            xof.update_masked(sh(|s| &self.s_rej[s][..]), mask_rng);
            xof.squeeze_32(mask_rng)
        };
        for i in 0..32 {
            diff_acc |= masked_diff_u8::<D>(sh(|s| com[s][i]), self.s_rej_commit[i], mask_rng);
        }

        for s in 0..D {
            tl[s].zeroize();
            tr[s].zeroize();
            zeroize_bytes(&mut com[s]);
        }
        zeroize_bytes(&mut mac_com);
        diff_acc
    }

    /// Re-randomize all shares (including the shared MAC tags) in place with an ISW refresh
    /// (`D (D - 1) / 2` pair masks per element; each share first adds the mask it shares with its
    /// ring successor) derived from `refresh_seed`, one share array at a time.
    pub fn refresh_shares(&mut self, refresh_seed: &[u8; 32]) {
        let len = self.s_l[0].data.len();
        let tlen = self.mac_t_l[0].data.len();
        let np = pair_count::<D>();
        let mut xof = share_xof::<D>(domain::MASK3_REFRESH, self.params.id, refresh_seed);

        let draw = |xof: &mut Shake256, n: usize| -> Vec<Vec<Fp>> {
            (0..np)
                .map(|_| {
                    let mut v = vec![Fp::ZERO; n];
                    xof.squeeze_fp(&mut v);
                    v
                })
                .collect()
        };
        let mut ml = draw(&mut xof, len);
        let mut mr = draw(&mut xof, len);
        let mut mtl = draw(&mut xof, tlen);
        let mut mtr = draw(&mut xof, tlen);
        let mut mrej: Vec<[u8; REJ_SEED_BYTES]> = (0..np).map(|_| xof.squeeze_96()).collect();

        for s in 0..D {
            for j in refresh_order::<D>(s) {
                let p = pair_index::<D>(s, j);
                for i in 0..len {
                    self.s_l[s].data[i] = share_barrier_fp(self.s_l[s].data[i] + ml[p][i]);
                    self.s_r[s].data[i] = share_barrier_fp(self.s_r[s].data[i] + mr[p][i]);
                }
            }
            share_barrier_slice(&self.s_l[s].data);
            share_barrier_slice(&self.s_r[s].data);
        }
        for s in 0..D {
            for j in refresh_order::<D>(s) {
                let p = pair_index::<D>(s, j);
                for i in 0..tlen {
                    self.mac_t_l[s].data[i] = share_barrier_fp(self.mac_t_l[s].data[i] + mtl[p][i]);
                    self.mac_t_r[s].data[i] = share_barrier_fp(self.mac_t_r[s].data[i] + mtr[p][i]);
                }
            }
            share_barrier_slice(&self.mac_t_l[s].data);
            share_barrier_slice(&self.mac_t_r[s].data);
        }
        for s in 0..D {
            for j in refresh_order::<D>(s) {
                let p = pair_index::<D>(s, j);
                for i in 0..REJ_SEED_BYTES {
                    self.s_rej[s][i] = share_barrier_u8(self.s_rej[s][i] ^ mrej[p][i]);
                }
            }
        }

        for v in ml.iter_mut().chain(mr.iter_mut()).chain(mtl.iter_mut()).chain(mtr.iter_mut()) {
            zeroize_fp(v);
        }
        for r in mrej.iter_mut() {
            zeroize_bytes(r);
        }
    }

    /// Serialize the `D`-share DPA-masked & DFA-authenticated secret key
    /// ([`Self::serialized_len`] bytes: `params.masked_sk_bytes()` for 3 shares).
    pub fn to_bytes(&self) -> ZeroizingBytes {
        let mut out = Vec::with_capacity(Self::serialized_len(&self.params));
        out.push(self.params.id);
        for m in self.s_l.iter().chain(self.s_r.iter()) {
            out.extend(m.data.iter().map(|x| x.value()));
        }
        for r in self.s_rej.iter() {
            out.extend_from_slice(r);
        }
        out.extend(self.mac_a_l.data.iter().map(|x| x.value()));
        out.extend(self.mac_a_r.data.iter().map(|x| x.value()));
        for m in self.mac_t_l.iter().chain(self.mac_t_r.iter()) {
            out.extend(m.data.iter().map(|x| x.value()));
        }
        out.extend_from_slice(&self.mac_a_commit);
        out.extend_from_slice(&self.s_rej_commit);
        out.extend_from_slice(&self.pk.to_bytes());
        ZeroizingBytes::new(out)
    }

    /// Internal structural parser shared by `from_bytes` and `from_bytes_unmasked_check`.
    fn parse_bytes_unverified(params: Params, bytes: &[u8]) -> Option<Self> {
        const { assert_share_count::<D>() };
        let _dit = crate::ct::DitGuard::new();
        if !params.validate() || bytes.len() != Self::serialized_len(&params) || bytes[0] != params.id {
            return None;
        }
        let v = params.v();
        let o = params.o;
        let vo = v * o;
        let kv = DFA_CHECK_ROUNDS * v;
        let ko = DFA_CHECK_ROUNDS * o;

        let pk_off = 1 + 2 * D * vo + D * REJ_SEED_BYTES + 2 * kv + 2 * D * ko + 64;
        let pk = PublicKey::from_bytes(params, &bytes[pk_off..])?;
        let pk_hash = pk.hash();

        let mut pos = 1usize;
        let mut mat = |rows: usize, cols: usize| -> Option<Matrix> {
            let m = Matrix::from_bytes(rows, cols, &bytes[pos..pos + rows * cols]);
            pos += rows * cols;
            m
        };
        let mut msk = Self {
            params,
            s_l: sh(|_| Matrix::zeros(v, o)),
            s_r: sh(|_| Matrix::zeros(v, o)),
            s_rej: [[0u8; REJ_SEED_BYTES]; D],
            mac_a_l: Matrix::zeros(DFA_CHECK_ROUNDS, v),
            mac_a_r: Matrix::zeros(DFA_CHECK_ROUNDS, v),
            mac_t_l: sh(|_| Matrix::zeros(DFA_CHECK_ROUNDS, o)),
            mac_t_r: sh(|_| Matrix::zeros(DFA_CHECK_ROUNDS, o)),
            mac_a_commit: [0u8; 32],
            s_rej_commit: [0u8; 32],
            call_counter: 0,
            pk,
            pk_hash,
        };
        for s in 0..D {
            msk.s_l[s] = mat(v, o)?;
        }
        for s in 0..D {
            msk.s_r[s] = mat(v, o)?;
        }
        for s in 0..D {
            msk.s_rej[s].copy_from_slice(&bytes[pos..pos + REJ_SEED_BYTES]);
            pos += REJ_SEED_BYTES;
        }
        let mut mat = |rows: usize, cols: usize| -> Option<Matrix> {
            let m = Matrix::from_bytes(rows, cols, &bytes[pos..pos + rows * cols]);
            pos += rows * cols;
            m
        };
        msk.mac_a_l = mat(DFA_CHECK_ROUNDS, v)?;
        msk.mac_a_r = mat(DFA_CHECK_ROUNDS, v)?;
        for s in 0..D {
            msk.mac_t_l[s] = mat(DFA_CHECK_ROUNDS, o)?;
        }
        for s in 0..D {
            msk.mac_t_r[s] = mat(DFA_CHECK_ROUNDS, o)?;
        }
        msk.mac_a_commit.copy_from_slice(&bytes[pos..pos + 32]);
        pos += 32;
        msk.s_rej_commit.copy_from_slice(&bytes[pos..pos + 32]);

        // The MAC key is secret: its rank is checked in constant time (only the verdict is public).
        if ct_full_row_rank(&msk.mac_a_l) & ct_full_row_rank(&msk.mac_a_r) != 0xFF {
            return None;
        }
        Some(msk)
    }

    /// DPA-safe zero-syndrome Freivalds check of bipartite trapdoor consistency
    /// `O_L^T * M_i * O_R == 0` across all `K` public matrices, in `D` shares, without ever
    /// reconstructing `S_L` or `S_R`.
    ///
    /// Samples `trapdoor_check_rounds(params)` (17 / 25 / 33) independent random linear combinations
    /// `M_comb^{(r)} = sum_{i=0}^{K-1} c_{r,i} M_i` in a single 4-way streaming pass over `0..K`,
    /// then checks `O_L^T * M_comb^{(r)} * O_R * v == 0` for two independent random vectors `v`
    /// per combination in ISW arithmetic. Any inconsistent key escapes with probability
    /// `< 2^{-lambda}` (see `trapdoor_check_rounds`).
    fn verify_trapdoor_consistency_masked(&self, mask_rng: &mut MaskRng) -> u8 {
        let params = self.params;
        let n = params.n;
        let v = params.v();
        let o = params.o;
        let rounds = trapdoor_check_rounds(params);

        let mut coeffs: Vec<Vec<Fp>> = (0..rounds)
            .map(|_| {
                let mut c = vec![Fp::ZERO; params.k];
                mask_rng.fill_fp(&mut c);
                c
            })
            .collect();
        let mut accs: Vec<Vec<Fp>> = (0..rounds).map(|_| vec![Fp::ZERO; n * n]).collect();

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

        let mut accum_form = |k_i: usize, l_buf: &[Fp], p_buf: &[Fp], q_buf: &[Fp]| {
            let r_blk = self.pk.r_block_slice(k_i);
            for rd in 0..rounds {
                let mut tab = MulTab::new(coeffs[rd][k_i]);
                crate::decaps_core::accumulate_blocks_one(params, l_buf, p_buf, q_buf, r_blk, &tab, &mut accs[rd]);
                tab.zeroize();
            }
        };

        let mut idx = 0;
        while idx + 3 < params.k {
            expand_public_blocks_x4(
                params,
                &self.pk.pk_seed,
                [idx, idx + 1, idx + 2, idx + 3],
                &mut l_b,
                &mut p_b,
                &mut q_b,
            );
            for lane in 0..4 {
                accum_form(idx + lane, &l_b[lane], &p_b[lane], &q_b[lane]);
            }
            idx += 4;
        }
        while idx < params.k {
            expand_public_blocks(params, &self.pk.pk_seed, idx, &mut l_b[0], &mut p_b[0], &mut q_b[0]);
            accum_form(idx, &l_b[0], &p_b[0], &q_b[0]);
            idx += 1;
        }

        let mut sl_t: [Matrix; D] = sh(|s| self.s_l[s].transpose());
        let mut v_vec = vec![Fp::ZERO; o];
        let mut v_sh: [Vec<Fp>; D] = zeros_sh(n);
        let mut mv_sh: [Vec<Fp>; D] = zeros_sh(n);
        let mut mv_tmp: [Vec<Fp>; D] = zeros_sh(v);
        let mut m_comb = vec![Fp::ZERO; n * n];
        let mut diff_acc: u8 = 0;

        for rd in 0..rounds {
            m_comb.copy_from_slice(&accs[rd]);
            for _probe in 0..2 {
                mask_rng.fill_fp(&mut v_vec);
                for row in 0..v {
                    let vr = isw_refresh_fp::<D>(sh(|s| dot_fp(self.s_r[s].row(row), &v_vec)), mask_rng);
                    put_fp(&mut v_sh, row, vr);
                }
                for row in 0..o {
                    let vr = isw_refresh_fp(lift_fp(v_vec[row]), mask_rng);
                    put_fp(&mut v_sh, v + row, vr);
                }
                for s in 0..D {
                    for row in 0..n {
                        mv_sh[s][row] = dot_fp(&m_comb[row * n..(row + 1) * n], &v_sh[s]);
                    }
                    share_barrier_slice(&mv_sh[s]);
                }
                for i in 0..o {
                    let dot = isw_dot_ref::<D>(
                        sh(|s| sl_t[s].row(i)),
                        sh(|s| &mv_sh[s][..v]),
                        &mut mv_tmp,
                        mask_rng,
                    );
                    let d = isw_refresh_fp::<D>(sh(|s| dot[s] + mv_sh[s][v + i]), mask_rng);
                    diff_acc |= recombine_fp(d).value();
                }
            }
        }

        for c in &mut coeffs {
            zeroize_fp(c);
        }
        for a in &mut accs {
            zeroize_fp(a);
        }
        zeroize_fp(&mut v_vec);
        zeroize_fp(&mut m_comb);
        for s in 0..D {
            sl_t[s].zeroize();
            zeroize_fp(&mut v_sh[s]);
            zeroize_fp(&mut mv_sh[s]);
            zeroize_fp(&mut mv_tmp[s]);
        }
        diff_acc
    }

    /// Exact unmasked trapdoor consistency check `R_idx == -((S_L^T L_idx + Q_idx) S_R + S_L^T P_idx)`
    /// across all `K` forms (used ONLY by `from_bytes_unmasked_check`).
    fn verify_trapdoor_consistency_unmasked(&self) -> u8 {
        let params = self.params;
        let v = params.v();
        let o = params.o;
        let mut s_l = Matrix::zeros(v, o);
        let mut s_r = Matrix::zeros(v, o);
        for i in 0..(v * o) {
            for s in 0..D {
                s_l.data[i] += self.s_l[s].data[i];
                s_r.data[i] += self.s_r[s].data[i];
            }
        }
        let mut sl_t = s_l.transpose();
        let mut l = [
            vec![Fp::ZERO; v * v],
            vec![Fp::ZERO; v * v],
            vec![Fp::ZERO; v * v],
            vec![Fp::ZERO; v * v],
        ];
        let mut p = [
            vec![Fp::ZERO; v * o],
            vec![Fp::ZERO; v * o],
            vec![Fp::ZERO; v * o],
            vec![Fp::ZERO; v * o],
        ];
        let mut q = [
            vec![Fp::ZERO; o * v],
            vec![Fp::ZERO; o * v],
            vec![Fp::ZERO; o * v],
            vec![Fp::ZERO; o * v],
        ];
        let mut tmp_ov = vec![Fp::ZERO; o * v];
        let mut r_calc = vec![Fp::ZERO; o * o];
        let mut diff_acc: u8 = 0;

        // R_i = (S_L^T L_i + Q_i) S_R + S_L^T P_i, as scalar-times-row updates (as in KeyGen).
        let mut check_one = |idx: usize, lb: &[Fp], pb: &[Fp], qb: &[Fp]| {
            for i in 0..o {
                let sl_row = sl_t.row(i);
                let tmp_row = &mut tmp_ov[i * v..(i + 1) * v];
                tmp_row.copy_from_slice(&qb[i * v..(i + 1) * v]);
                let r_row = &mut r_calc[i * o..(i + 1) * o];
                r_row.fill(Fp::ZERO);
                for t in 0..v {
                    let mut tab = MulTab::new(sl_row[t]);
                    axpy_tab(tmp_row, &tab, &lb[t * v..(t + 1) * v]);
                    axpy_tab(r_row, &tab, &pb[t * o..(t + 1) * o]);
                    tab.zeroize();
                }
                for t in 0..v {
                    axpy(r_row, tmp_row[t], s_r.row(t));
                }
            }
            let r_exp = self.pk.r_block_slice(idx);
            for c in 0..(o * o) {
                diff_acc |= r_calc[c].value() ^ r_exp[c].value();
            }
        };

        let mut idx = 0;
        while idx + 3 < params.k {
            expand_public_blocks_x4(
                params,
                &self.pk.pk_seed,
                [idx, idx + 1, idx + 2, idx + 3],
                &mut l,
                &mut p,
                &mut q,
            );
            for lane in 0..4 {
                check_one(idx + lane, &l[lane], &p[lane], &q[lane]);
            }
            idx += 4;
        }
        while idx < params.k {
            expand_public_blocks(params, &self.pk.pk_seed, idx, &mut l[0], &mut p[0], &mut q[0]);
            check_one(idx, &l[0], &p[0], &q[0]);
            idx += 1;
        }

        s_l.zeroize();
        s_r.zeroize();
        sl_t.zeroize();
        zeroize_fp(&mut tmp_ov);
        zeroize_fp(&mut r_calc);
        diff_acc
    }

    /// DPA-safe deserialization of a `D`-share `MaskedSecretKey`: verifies lengths, full-rank
    /// MAC matrices, Layer 1 Share-MAC via `verify_share_mac_masked`, AND bipartite trapdoor
    /// consistency `O_L^T M_i O_R == 0` via masked Freivalds with 17 / 25 / 33 rounds
    /// (`verify_trapdoor_consistency_masked`, escape `< 2^{-lambda}`) without ever
    /// reconstructing `S_L`, `S_R`, `T_L`, `T_R`, or `s_rej` in plaintext on load.
    /// `fresh_entropy` must be fresh, unpredictable randomness: it seeds the masking and
    /// Freivalds challenges of the load-time check. See also `from_bytes_os`.
    ///
    /// The per-key decapsulation call counter is not serialized: a reloaded key starts again at
    /// counter 0, so the counter's protection against reused `fresh_entropy` does not span
    /// reloads (e.g. a cold reboot) unless the caller persists it: save `call_counter()` with
    /// the key and call `advance_call_counter(saved)` after loading (or feed a hardware
    /// monotonic counter). Callers must still supply fresh, unpredictable entropy to every
    /// `decaps_masked*` call.
    pub fn from_bytes(
        params: Params,
        bytes: &[u8],
        fresh_entropy: &[u8; 32],
    ) -> Option<Self> {
        let _dit = crate::ct::DitGuard::new();
        let msk = Self::parse_bytes_unverified(params, bytes)?;
        let mut mask_rng = MaskRng::new(params.id, fresh_entropy);
        if msk.verify_share_mac_masked(&mut mask_rng) != 0 {
            return None;
        }
        if msk.verify_trapdoor_consistency_masked(&mut mask_rng) != 0 {
            return None;
        }
        Some(msk)
    }

    /// [`Self::from_bytes`] with masking entropy drawn from the OS CSPRNG.
    #[cfg(feature = "std")]
    pub fn from_bytes_os(params: Params, bytes: &[u8]) -> Option<Self> {
        let mut ent = os_random_32().ok()?;
        let msk = Self::from_bytes(params, bytes, &ent);
        zeroize_bytes(&mut ent);
        msk
    }

    /// **Not DPA-safe.** Deserialization whose integrity check uses the unmasked
    /// `verify_share_mac_ct` and exact unmasked trapdoor check, which recombine `S_L`, `S_R`, and
    /// `s_rej` in plaintext on every load (a first-order DPA target). Only for environments with
    /// no physical side-channel exposure (e.g. offline tooling); use [`Self::from_bytes`]
    /// everywhere else.
    pub fn from_bytes_unmasked_check(params: Params, bytes: &[u8]) -> Option<Self> {
        let _dit = crate::ct::DitGuard::new();
        let msk = Self::parse_bytes_unverified(params, bytes)?;
        if msk.verify_share_mac_ct() != 0 {
            return None;
        }
        if msk.verify_trapdoor_consistency_unmasked() != 0 {
            return None;
        }
        Some(msk)
    }
}

/// A masked secret key for the `_expanded` masked decapsulation API.
///
/// Masked decapsulation does not use a pre-expanded public key: it processes the $K$ public
/// matrices in a secret order, and reading pre-expanded matrices at the permuted index would show
/// that order to an attacker who observes memory addresses. It regenerates them from the seed in
/// processing order instead, which costs no measurable time next to the masked arithmetic. This
/// type is kept so code written against the `_expanded` functions still compiles; it holds only
/// the [`MaskedSecretKey`], and `decaps_masked_expanded*` behave exactly like `decaps_masked*`.
#[must_use]
pub struct ExpandedMaskedSecretKeyN<const D: usize> {
    msk: MaskedSecretKeyN<D>,
}

/// [`ExpandedMaskedSecretKeyN`] with 3 shares.
pub type ExpandedMaskedSecretKey = ExpandedMaskedSecretKeyN<3>;

/// [`ExpandedMaskedSecretKeyN`] with 5 shares.
pub type ExpandedMaskedSecretKey5 = ExpandedMaskedSecretKeyN<5>;

impl<const D: usize> fmt::Debug for ExpandedMaskedSecretKeyN<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ExpandedMaskedSecretKey")
            .field("msk", &self.msk)
            .finish()
    }
}

impl<const D: usize> ExpandedMaskedSecretKeyN<D> {
    pub fn from_masked_secret_key(msk: MaskedSecretKeyN<D>) -> Self {
        Self { msk }
    }

    #[inline]
    pub fn params(&self) -> Params {
        self.msk.params
    }

    #[inline]
    pub fn pk_hash(&self) -> &[u8; 32] {
        &self.msk.pk_hash
    }

    /// See [`MaskedSecretKey::call_counter`].
    #[inline]
    pub fn call_counter(&self) -> u64 {
        self.msk.call_counter
    }

    /// See [`MaskedSecretKey::advance_call_counter`].
    pub fn advance_call_counter(&mut self, floor: u64) {
        self.msk.advance_call_counter(floor);
    }

    #[inline]
    pub fn msk(&self) -> &MaskedSecretKeyN<D> {
        &self.msk
    }
}

/// Generate a fresh randomized 3-share DPA-masked & DFA-authenticated keypair using OS CSPRNG.
#[cfg(feature = "std")]
pub fn keygen_masked(params: Params) -> Result<(PublicKey, MaskedSecretKey), RngError> {
    keygen_masked_with_shares::<3>(params)
}

/// [`keygen_masked`] with `D` shares (`D = 5` for second-order security against transition
/// leakage; see [`MaskedSecretKeyN`]).
#[cfg(feature = "std")]
pub fn keygen_masked_with_shares<const D: usize>(params: Params) -> Result<(PublicKey, MaskedSecretKeyN<D>), RngError> {
    let (pk, sk) = keygen(params)?;
    let mut mask_seed = os_random_32()?;
    let msk = MaskedSecretKeyN::<D>::from_secret_key(&sk, &mask_seed);
    zeroize_bytes(&mut mask_seed);
    drop(sk);
    Ok((pk, msk))
}

/// Randomized DPA-masked & 5-layer DFA/CFI-hardened decapsulation.
#[cfg(feature = "std")]
pub fn decaps_masked_os<const D: usize>(
    msk: &mut MaskedSecretKeyN<D>,
    ct: &Ciphertext,
) -> Result<SharedSecret, FaultError> {
    let mut ent = os_random_32().map_err(|_| FaultError::RngFailure)?;
    let res = decaps_masked_dfa(msk, ct, &ent);
    zeroize_bytes(&mut ent);
    res
}

/// Randomized DPA-masked & 5-layer DFA/CFI-hardened decapsulation (same as [`decaps_masked_os`]).
#[cfg(feature = "std")]
pub fn decaps_masked_expanded_os<const D: usize>(
    emsk: &mut ExpandedMaskedSecretKeyN<D>,
    ct: &Ciphertext,
) -> Result<SharedSecret, FaultError> {
    let mut ent = os_random_32().map_err(|_| FaultError::RngFailure)?;
    let res = decaps_masked_expanded_dfa(emsk, ct, &ent);
    zeroize_bytes(&mut ent);
    res
}

fn ct_sample_gl_o(o: usize, xof: &mut Shake256) -> Matrix {
    let sample_ldu = |xof: &mut Shake256, upper_first: bool| -> Matrix {
        let mut a = Matrix::zeros(o, o);
        let mut b = Matrix::zeros(o, o);
        let mut raw = vec![Fp::ZERO; o * o];
        xof.squeeze_fp(&mut raw);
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

fn mul_st_ctop(s_t: &Matrix, c: &Matrix, o: usize, v: usize, n: usize) -> Matrix {
    let mut out = Matrix::zeros(o, n);
    for i in 0..o {
        let s_row = s_t.row(i);
        let dst = out.row_mut(i);
        for k_idx in 0..v {
            axpy(dst, s_row[k_idx], c.row(k_idx));
        }
    }
    out
}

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

fn mul_proj_mat(pi: &Matrix, a: &Matrix) -> Matrix {
    debug_assert_eq!(a.rows, pi.cols);
    pi.mul(a)
}

fn mul_proj_vec(pi: &Matrix, vec_in: &[Fp]) -> Vec<Fp> {
    let mp = pi.rows;
    let mut out = vec![Fp::ZERO; mp];
    for r in 0..mp {
        out[r] = dot_fp(pi.row(r), vec_in);
    }
    out
}

/// Uniform random invertible `k x k` matrix (rejection sampling; the expected number of draws
/// is below 1.005 over GF(2^8), and the retry count depends only on fresh randomness).
fn sample_gl(k: usize, rng: &mut MaskRng) -> Matrix {
    loop {
        let mut d = vec![Fp::ZERO; k * k];
        rng.fill_fp(&mut d);
        let mut m = Matrix::from_vec(k, k, d);
        if m.ct_has_full_col_rank() != 0 {
            return m;
        }
        m.zeroize();
    }
}

/// `m * v` for a matrix `m` and column vector `v`.
fn mat_vec(m: &Matrix, v: &[Fp]) -> Vec<Fp> {
    assert_eq!(m.cols, v.len());
    (0..m.rows).map(|r| dot_fp(m.row(r), v)).collect()
}

/// ISW combination of the `D x D` partial products `q(i, j) = a_i b_j` of one output element,
/// with fresh pair masks: `z_ij = (r_ij + q(i, j)) + q(j, i)` and
/// `c_i = q(i, i) + sum_{j < i} z_ji + sum_{j > i} r_ij`. `(D - 1)`-SNI when the operands are
/// independent sharings (refresh one of them first otherwise).
#[inline(always)]
fn isw_combine<const D: usize>(q: impl Fn(usize, usize) -> Fp, rng: &mut MaskRng) -> [Fp; D] {
    let r = pair_masks_fp::<D>(rng);
    let mut z = [[Fp::ZERO; D]; D];
    for i in 0..D {
        for j in i + 1..D {
            z[i][j] = share_barrier_fp(share_barrier_fp(r[i][j] + q(i, j)) + q(j, i));
        }
    }
    let mut c = [Fp::ZERO; D];
    for i in 0..D {
        let mut acc = q(i, i);
        for j in 0..D {
            if j < i {
                acc = share_barrier_fp(acc + z[j][i]);
            } else if j > i {
                acc = share_barrier_fp(acc + r[i][j]);
            }
        }
        c[i] = acc;
    }
    c
}

/// ISW matrix-matrix projection `(Pi_0 + ... + Pi_{D-1}) * (A_0 + ... + A_{D-1})` on `D`
/// shares: keeps `Pi` in independent additive shares (never materialized in plaintext),
/// eliminating the single-trace `(Pi, Pi * A)` template/SASCA key-recovery path.
fn isw_mul_proj_mat<const D: usize>(pi: &[Matrix; D], a: &[Matrix; D], rng: &mut MaskRng) -> [Matrix; D] {
    let mp = pi[0].rows;
    let k = a[0].cols;
    let mut q: [[Matrix; D]; D] = sh(|i| sh(|j| mul_proj_mat(&pi[i], &a[j])));
    let mut out: [Matrix; D] = sh(|_| Matrix::zeros(mp, k));
    for idx in 0..(mp * k) {
        let c = isw_combine::<D>(|i, j| q[i][j].data[idx], rng);
        for s in 0..D {
            out[s].data[idx] = c[s];
        }
    }
    for s in 0..D {
        share_barrier_slice(&out[s].data);
        for t in 0..D {
            q[s][t].zeroize();
        }
    }
    out
}

/// ISW matrix-vector projection `(Pi_0 + ... + Pi_{D-1}) * (v_0 + ... + v_{D-1})` on `D`
/// shares, with a fresh refresh of `v` before the cross-share multiplication.
fn isw_mul_proj_vec<const D: usize>(pi: &[Matrix; D], v: &[Vec<Fp>; D], rng: &mut MaskRng) -> [Vec<Fp>; D] {
    let mp = pi[0].rows;
    let len = v[0].len();
    let mut vr: [Vec<Fp>; D] = zeros_sh(len);
    for i in 0..len {
        let rf = isw_refresh_fp(at_fp(v, i), rng);
        put_fp(&mut vr, i, rf);
    }
    let mut q: [[Vec<Fp>; D]; D] = sh(|i| sh(|j| mul_proj_vec(&pi[i], &vr[j])));
    let mut out: [Vec<Fp>; D] = zeros_sh(mp);
    for idx in 0..mp {
        let c = isw_combine::<D>(|i, j| q[i][j][idx], rng);
        put_fp(&mut out, idx, c);
    }
    for s in 0..D {
        share_barrier_slice(&out[s]);
        zeroize_fp(&mut vr[s]);
        for t in 0..D {
            zeroize_fp(&mut q[s][t]);
        }
    }
    out
}

/// Layer 2 DFA Defense: Zero-Syndrome `D`-Share ISW Masked Freivalds Check (`DFA_CHECK_ROUNDS = 4`).
#[allow(clippy::too_many_arguments)]
fn masked_freivalds_check_ct<const D: usize>(
    msk: &MaskedSecretKeyN<D>,
    ct: &Ciphertext,
    p_y_t: &Matrix,
    q_y: &Matrix,
    by: &[Matrix; D],
    mask_rng: &mut MaskRng,
) -> u8 {
    let n = msk.params.n;
    let v = msk.params.v();
    let o = msk.params.o;

    let mut u_vec = vec![Fp::ZERO; o];
    let mut v_vec = vec![Fp::ZERO; o];
    let mut u_tilde = vec![Fp::ZERO; o];
    let mut v_tilde = vec![Fp::ZERO; o];
    let mut yv: [Vec<Fp>; D] = zeros_sh(o);
    let mut u_sh: [Vec<Fp>; D] = zeros_sh(n);
    let mut v_sh: [Vec<Fp>; D] = zeros_sh(n);
    let mut cv_sh: [Vec<Fp>; D] = zeros_sh(n);
    let mut cv_tmp: [Vec<Fp>; D] = zeros_sh(n);

    let mut diff_acc: u8 = 0;
    for _ in 0..DFA_CHECK_ROUNDS {
        mask_rng.fill_fp(&mut u_vec);
        mask_rng.fill_fp(&mut v_vec);

        for s in 0..D {
            for r in 0..o {
                yv[s][r] = dot_fp(by[s].row(r), &v_vec);
            }
        }
        let lhs = isw_refresh_fp::<D>(sh(|s| dot_fp(&u_vec, &yv[s])), mask_rng);

        for r in 0..o {
            u_tilde[r] = dot_fp(p_y_t.row(r), &u_vec);
            v_tilde[r] = dot_fp(q_y.row(r), &v_vec);
        }

        for row in 0..v {
            let ur = isw_refresh_fp::<D>(sh(|s| dot_fp(msk.s_l[s].row(row), &u_tilde)), mask_rng);
            let vr = isw_refresh_fp::<D>(sh(|s| dot_fp(msk.s_r[s].row(row), &v_tilde)), mask_rng);
            put_fp(&mut u_sh, row, ur);
            put_fp(&mut v_sh, row, vr);
        }
        for row in 0..o {
            let ur = isw_refresh_fp(lift_fp(u_tilde[row]), mask_rng);
            let vr = isw_refresh_fp(lift_fp(v_tilde[row]), mask_rng);
            put_fp(&mut u_sh, v + row, ur);
            put_fp(&mut v_sh, v + row, vr);
        }

        for s in 0..D {
            for row in 0..n {
                cv_sh[s][row] = dot_fp(ct.c.row(row), &v_sh[s]);
            }
            share_barrier_slice(&cv_sh[s]);
        }

        let p = isw_dot_ref(slices(&u_sh), slices(&cv_sh), &mut cv_tmp, mask_rng);
        let d = isw_refresh_fp::<D>(sh(|s| lhs[s] - p[s]), mask_rng);
        diff_acc |= recombine_fp(d).value();
    }

    zeroize_fp(&mut u_vec);
    zeroize_fp(&mut v_vec);
    zeroize_fp(&mut u_tilde);
    zeroize_fp(&mut v_tilde);
    for s in 0..D {
        zeroize_fp(&mut yv[s]);
        zeroize_fp(&mut u_sh[s]);
        zeroize_fp(&mut v_sh[s]);
        zeroize_fp(&mut cv_sh[s]);
        zeroize_fp(&mut cv_tmp[s]);
    }
    diff_acc
}

/// ISW refresh of `D` Boolean byte shares (the masks of [`refresh_order`]).
#[inline(always)]
fn refresh_u8<const D: usize>(a: [u8; D], rng: &mut MaskRng) -> [u8; D] {
    let mut m = [[0u8; D]; D];
    for i in 0..D {
        for j in i + 1..D {
            let x = (rng.next_u64() & 0xFF) as u8;
            m[i][j] = x;
            m[j][i] = x;
        }
    }
    let mut y = a;
    for i in 0..D {
        for j in refresh_order::<D>(i) {
            y[i] = share_barrier_u8(y[i] ^ m[i][j]);
        }
    }
    y
}

/// `true` (1) iff the Boolean bits `a` and `b` (bit 0 of their XORed shares) differ, computed
/// after a refresh of `a ^ b`: the result is public by design (it is 0 unless a fault happened).
#[inline(always)]
fn neq_bit<const D: usize>(a: [u8; D], b: [u8; D], rng: &mut MaskRng) -> u8 {
    let d = refresh_u8::<D>(sh(|s| a[s] ^ b[s]), rng);
    d.iter().fold(0u8, |acc, &x| acc ^ x) & 1
}

/// Internal core implementing end-to-end `D`-share DPA masking + oblivious loop shuffling +
/// 5-layer multi-fault / infective-CFI defense.
fn decaps_masked_dfa_inner<const D: usize>(
    msk: &mut MaskedSecretKeyN<D>,
    ct: &Ciphertext,
    fresh_entropy: &[u8; 32],
    faults: FaultHooks,
) -> Result<SharedSecret, FaultError> {
    const { assert_share_count::<D>() };
    let _dit = crate::ct::DitGuard::new();
    let params = msk.params;
    let n = params.n;
    let v = params.v();
    let o = params.o;
    let t = params.kernel_vecs_for_solve();

    // Per-call mask seed: binds the caller's entropy to a per-key monotonic counter, so a
    // reused (or constant) `fresh_entropy` never repeats the mask stream, shuffles, blinding
    // matrices, or refresh seed across calls on this key. Unpredictability still requires the
    // caller's entropy to be secret and fresh (use `decaps_masked_os` under `std`).
    let counter = msk.call_counter;
    msk.call_counter = counter.wrapping_add(1);
    let call_seed = Scrub32(call_seed_for(params.id, counter, fresh_entropy));
    let fresh_entropy = &call_seed.0;

    let mut mask_rng = MaskRng::new(params.id, fresh_entropy);

    // Layer 4 CFI Sponge: tracks strict execution order of all 5 pipeline stages in D shares!
    let mut cfi_xof = MaskedShake256::<D>::new(&mut mask_rng);

    // DFA Layer 1: DPA-masked homomorphic share-MAC check BEFORE touching secrets!
    let mac_syndrome = msk.verify_share_mac_masked(&mut mask_rng);
    if mac_syndrome != 0 {
        return Err(FaultError::ShareIntegrityFault);
    }
    if faults.skip_cfi_stage != 1 {
        cfi_xof.update_public(CFI_S1_MAC, &mut mask_rng);
    }

    let c_bytes = ct.c.to_bytes();

    // Fresh secret order for Pass 1 and Pass 2 over the K public matrices. Position `p` processes
    // matrix `shuffle_k.perm[p]`: that index only enters SHAKE as input, the solver's columns,
    // `r_hat` and (on the streaming path) the R blocks are all kept in processing order, and
    // `r_hat` goes back to natural order obliviously before the FO check (see `ObliviousShuffle`).
    let shuffle_k = mask_rng.oblivious_shuffle(params.k);

    let mut rng = domain::shake256(domain::MASK3_DECAPS, params.id);
    rng.update(fresh_entropy);

    // Masked implicit rejection key `ss_rej` via MaskedShake256 — NEVER unmasks `s_rej`!
    let mut ss_rej = {
        let mut xof = MaskedShake256::<D>::new(&mut mask_rng);
        xof.update_public(domain::Header::new(domain::REJ, params.id).as_bytes(), &mut mask_rng);
        xof.update_public(&msk.pk_hash, &mut mask_rng);
        xof.update_masked(sh(|s| &msk.s_rej[s][..]), &mut mask_rng);
        xof.update_public(&c_bytes, &mut mask_rng);
        xof.squeeze_32(&mut mask_rng)
    };

    if ct.c.rows != n || ct.c.cols != n || ct.c.data.len() != n * n {
        let late_mac = msk.verify_share_mac_masked(&mut mask_rng);
        let mut next_refresh = rng.squeeze_32();
        if late_mac == 0 {
            msk.refresh_shares(&next_refresh);
        }
        zeroize_bytes(&mut next_refresh);
        let mut ss_rej_out = [0u8; 32];
        for i in 0..32 {
            ss_rej_out[i] = ss_rej.iter().fold(0u8, |acc, sh| acc ^ sh[i]);
        }
        for s in 0..D {
            zeroize_bytes(&mut ss_rej[s]);
        }
        if late_mac != 0 {
            zeroize_bytes(&mut ss_rej_out);
            return Err(FaultError::ShareIntegrityFault);
        }
        let out = SharedSecret::new(ss_rej_out);
        zeroize_bytes(&mut ss_rej_out);
        return Ok(out);
    }

    let mut p_y = ct_sample_gl_o(o, &mut rng);
    let mut q_y = ct_sample_gl_o(o, &mut rng);
    let mut py_t = p_y.transpose();

    // Step 1 (Masked Left Projection): T[0] + ... + T[D-1] = S_L^T C_top + C_bot
    let mut sl_t: [Matrix; D] = sh(|s| msk.s_l[s].transpose());
    let mut t_sh: [Matrix; D] = sh(|s| mul_st_ctop(&sl_t[s], &ct.c, o, v, n));
    for i in 0..o {
        let c_bot = ct.c.row(v + i);
        for j in 0..n {
            let idx = i * n + j;
            let mut x: [Fp; D] = sh(|s| t_sh[s].data[idx]);
            x[0] += c_bot[j];
            let r = isw_refresh_fp(x, &mut mask_rng);
            for s in 0..D {
                t_sh[s].data[idx] = r[s];
            }
        }
    }
    for s in 0..D {
        share_barrier_slice(&t_sh[s].data);
    }

    // Step 2 (ISW Matrix Multiply): Y = T_left * S_R + T_right
    let mut sr_t: [Matrix; D] = sh(|s| msk.s_r[s].transpose());
    let mut p_mat: [[Matrix; D]; D] =
        sh(|i| sh(|j| mul_tleft_sr(&t_sh[i], &sr_t[j], o, v)));

    let mut y_sh: [Matrix; D] = sh(|_| Matrix::zeros(o, o));
    for i in 0..o {
        for j in 0..o {
            let idx = i * o + j;
            let c = isw_combine::<D>(|a, b| p_mat[a][b].data[idx], &mut mask_rng);
            for s in 0..D {
                y_sh[s].data[idx] = share_barrier_fp(c[s] + t_sh[s].get(i, v + j));
            }
        }
    }

    // Step 3 (Full-Coverage GL_o x GL_o Multiplicative Blinding in D Shares `by`):
    let mut by: [Matrix; D] = sh(|s| p_y.mul(&y_sh[s]).mul(&q_y));
    for idx in 0..(o * o) {
        let r = isw_refresh_fp::<D>(sh(|s| by[s].data[idx]), &mut mask_rng);
        for s in 0..D {
            by[s].data[idx] = r[s];
        }
    }
    for s in 0..D {
        share_barrier_slice(&by[s].data);
    }

    if faults.proj_glitch {
        by[0].data[0] += Fp::ONE;
    }

    // DFA Layer 2: Zero-Syndrome D-Share ISW Masked Freivalds Check on `by`!
    let freivalds_syndrome = masked_freivalds_check_ct(msk, ct, &py_t, &q_y, &by, &mut mask_rng);
    if freivalds_syndrome != 0 {
        for s in 0..D {
            sl_t[s].zeroize(); sr_t[s].zeroize(); t_sh[s].zeroize();
            y_sh[s].zeroize(); by[s].zeroize(); zeroize_bytes(&mut ss_rej[s]);
            for q in 0..D { p_mat[s][q].zeroize(); }
        }
        p_y.zeroize(); q_y.zeroize(); py_t.zeroize();
        return Err(FaultError::ProjectionFault);
    }
    if faults.skip_cfi_stage != 2 {
        cfi_xof.update_public(CFI_S2_FREIV, &mut mask_rng);
    }

    // Step 4 (Full D-Share ISW Masked RREF):
    let (mut ns_r_b, mut hk_r) = ct_masked_right_nullspace_fixed(&by, t, &mut mask_rng);
    let mut by_t: [Matrix; D] = sh(|s| by[s].transpose());
    let (mut ns_l_b, mut hk_l) = ct_masked_right_nullspace_fixed(&by_t, t, &mut mask_rng);
    match faults.disable_branch {
        1 => hk_r = [Fp::ZERO; D],
        2 => hk_l = [Fp::ZERO; D],
        _ => {}
    }

    // Step 4B + Step 5 (Masked Unblinding & ISW Kernel Lifting):
    let mut xs: [Vec<Vec<Fp>>; D] = sh(|_| Vec::with_capacity(t));
    let mut ys: [Vec<Vec<Fp>>; D] = sh(|_| Vec::with_capacity(t));
    let mut w_sh: [Vec<Fp>; D] = zeros_sh(o);
    let mut w_tmp: [Vec<Fp>; D] = zeros_sh(o);

    for j in 0..t {
        for r in 0..o {
            let wr = isw_refresh_fp::<D>(sh(|s| dot_fp(q_y.row(r), &ns_r_b[s][j])), &mut mask_rng);
            put_fp(&mut w_sh, r, wr);
        }
        let mut x_vec: [Vec<Fp>; D] = zeros_sh(n);
        for row in 0..v {
            let vr = isw_dot_ref::<D>(
                sh(|s| msk.s_r[s].row(row)),
                slices(&w_sh),
                &mut w_tmp,
                &mut mask_rng,
            );
            put_fp(&mut x_vec, row, vr);
        }
        for row in 0..o {
            let vr = isw_refresh_fp(at_fp(&w_sh, row), &mut mask_rng);
            put_fp(&mut x_vec, v + row, vr);
        }
        for s in 0..D {
            xs[s].push(core::mem::take(&mut x_vec[s]));
        }
    }

    for j in 0..t {
        for r in 0..o {
            let zr = isw_refresh_fp::<D>(sh(|s| dot_fp(py_t.row(r), &ns_l_b[s][j])), &mut mask_rng);
            put_fp(&mut w_sh, r, zr);
        }
        let mut y_vec: [Vec<Fp>; D] = zeros_sh(n);
        for row in 0..v {
            let vr = isw_dot_ref::<D>(
                sh(|s| msk.s_l[s].row(row)),
                slices(&w_sh),
                &mut w_tmp,
                &mut mask_rng,
            );
            put_fp(&mut y_vec, row, vr);
        }
        for row in 0..o {
            let vr = isw_refresh_fp(at_fp(&w_sh, row), &mut mask_rng);
            put_fp(&mut y_vec, v + row, vr);
        }
        for s in 0..D {
            ys[s].push(core::mem::take(&mut y_vec[s]));
        }
    }
    for s in 0..D {
        zeroize_fp(&mut w_sh[s]);
        zeroize_fp(&mut w_tmp[s]);
    }
    let s3_counts: Vec<usize> = xs.iter().chain(ys.iter()).map(|x| x.len()).collect();
    let s3_progress = cfi_progress_vec(&s3_counts);
    if faults.skip_cfi_stage != 3 {
        cfi_xof.update_public(CFI_S3_RREF, &mut mask_rng);
        for c in &s3_progress {
            cfi_xof.update_public(c, &mut mask_rng);
        }
    }

    // Step 6A (Shuffled D-Share Linear System Assembly):
    let tn = t * n;
    let mut rhs_r: [Vec<Fp>; D] = zeros_sh(tn);
    let mut rhs_l: [Vec<Fp>; D] = zeros_sh(tn);
    for s in 0..D {
        for j in 0..t {
            for row in 0..n {
                rhs_r[s][j * n + row] = dot_fp(ct.c.row(row), &xs[s][j]);
            }
            let dst = &mut rhs_l[s][j * n..(j + 1) * n];
            for row in 0..n {
                axpy(dst, ys[s][j][row], ct.c.row(row));
            }
        }
        share_barrier_slice(&rhs_r[s]);
        share_barrier_slice(&rhs_l[s]);
    }

    // The public R blocks in processing order (block `p` is `R_{perm[p]}`). Masked decapsulation
    // always regenerates the other blocks from the seed in this order, also for an
    // `ExpandedMaskedSecretKey`: reading pre-expanded matrices at the permuted index would show
    // the order to an attacker who sees addresses.
    let mut r_blocks_proc: Vec<Fp> = msk.pk.r_blocks().to_vec();
    shuffle_k.apply(&mut r_blocks_proc, o * o);
    let mut a_r: [Matrix; D] = sh(|_| Matrix::zeros(tn, params.k));
    let mut a_l: [Matrix; D] = sh(|_| Matrix::zeros(tn, params.k));

    {
        // Pass 1 in the secret order, with 4-way SHA3 and parallel workers. The R blocks
        // were put into processing order obliviously, so nothing here is read at a secret index.
        let perm_ref = &shuffle_k.perm;
        let r_proc = &r_blocks_proc[..];
        let build_masked_cols =
            |start: usize, end: usize| -> (usize, usize, [Vec<Fp>; D], [Vec<Fp>; D]) {
                let count = end - start;
                let mut cr: [Vec<Fp>; D] = zeros_sh(count * tn);
                let mut cl: [Vec<Fp>; D] = zeros_sh(count * tn);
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

                let fill_local_share = |local_idx: usize,
                                        l_buf: &[Fp],
                                        p_buf: &[Fp],
                                        q_buf: &[Fp],
                                        r_blk: &[Fp],
                                        xs_share: &[Vec<Fp>],
                                        ys_share: &[Vec<Fp>],
                                        cr_s: &mut [Fp],
                                        cl_s: &mut [Fp]| {
                    let dst_r = &mut cr_s[local_idx * tn..(local_idx + 1) * tn];
                    let dst_l = &mut cl_s[local_idx * tn..(local_idx + 1) * tn];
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
                        let acc = &mut dst_l[j * n..(j + 1) * n];
                        acc.fill(Fp::ZERO);
                        for row in 0..v {
                            let mut tab = MulTab::new(yv[row]);
                            axpy_tab(&mut acc[..v], &tab, &l_buf[row * v..(row + 1) * v]);
                            axpy_tab(&mut acc[v..], &tab, &p_buf[row * o..(row + 1) * o]);
                            tab.zeroize();
                        }
                        for row in 0..o {
                            let mut tab = MulTab::new(yv[v + row]);
                            axpy_tab(&mut acc[..v], &tab, &q_buf[row * v..(row + 1) * v]);
                            axpy_tab(&mut acc[v..], &tab, &r_blk[row * o..(row + 1) * o]);
                            tab.zeroize();
                        }
                    }
                };

                let mut idx = start;
                while idx + 3 < end {
                    let ks = [perm_ref[idx], perm_ref[idx + 1], perm_ref[idx + 2], perm_ref[idx + 3]];
                    expand_public_blocks_x4(params, &msk.pk.pk_seed, ks, &mut l_b, &mut p_b, &mut q_b);
                    for lane in 0..4 {
                        let pos = idx + lane;
                        let r_blk = &r_proc[pos * o * o..(pos + 1) * o * o];
                        for s in 0..D {
                            fill_local_share(
                                idx + lane - start,
                                &l_b[lane],
                                &p_b[lane],
                                &q_b[lane],
                                r_blk,
                                &xs[s],
                                &ys[s],
                                &mut cr[s],
                                &mut cl[s],
                            );
                            share_barrier_slice(&cr[s]);
                            share_barrier_slice(&cl[s]);
                        }
                    }
                    idx += 4;
                }
                while idx < end {
                    let k_i = perm_ref[idx];
                    expand_public_blocks(params, &msk.pk.pk_seed, k_i, &mut l_b[0], &mut p_b[0], &mut q_b[0]);
                    let r_blk = &r_proc[idx * o * o..(idx + 1) * o * o];
                    for s in 0..D {
                        fill_local_share(
                            idx - start,
                            &l_b[0],
                            &p_b[0],
                            &q_b[0],
                            r_blk,
                            &xs[s],
                            &ys[s],
                            &mut cr[s],
                            &mut cl[s],
                        );
                        share_barrier_slice(&cr[s]);
                        share_barrier_slice(&cl[s]);
                    }
                    idx += 1;
                }
                (start, count, cr, cl)
            };

        let scatter_masked = |start: usize,
                              count: usize,
                              cr: &[Vec<Fp>; D],
                              cl: &[Vec<Fp>; D],
                              a_r: &mut [Matrix; D],
                              a_l: &mut [Matrix; D]| {
            for s in 0..D {
                for local in 0..count {
                    let col = start + local; // processing order
                    let s_r = &cr[s][local * tn..(local + 1) * tn];
                    let s_l = &cl[s][local * tn..(local + 1) * tn];
                    for row in 0..tn {
                        a_r[s].set(row, col, s_r[row]);
                        a_l[s].set(row, col, s_l[row]);
                    }
                }
                share_barrier_slice(&a_r[s].data);
                share_barrier_slice(&a_l[s].data);
            }
        };

        #[cfg(feature = "parallel")]
        {
            let nthreads = effective_threads(params.k);
            if nthreads > 1 {
                let chunk = chunk_4aligned(params.k, nthreads);
                let f = &build_masked_cols;
                std::thread::scope(|sc| {
                    let mut handles = Vec::with_capacity(nthreads);
                    let mut start = 0;
                    while start < params.k {
                        let end = core::cmp::min(start + chunk, params.k);
                        handles.push(sc.spawn(move || {
                            let _dit = crate::ct::DitGuard::new();
                            f(start, end)
                        }));
                        start = end;
                    }
                    for h in handles {
                        let (st, cnt, mut cr, mut cl) =
                            h.join().expect("MaskedDecaps Pass1 worker panicked");
                        scatter_masked(st, cnt, &cr, &cl, &mut a_r, &mut a_l);
                        for s in 0..D {
                            zeroize_fp(&mut cr[s]);
                            zeroize_fp(&mut cl[s]);
                        }
                    }
                });
            } else {
                let (st, cnt, mut cr, mut cl) = build_masked_cols(0, params.k);
                scatter_masked(st, cnt, &cr, &cl, &mut a_r, &mut a_l);
                for s in 0..D {
                    zeroize_fp(&mut cr[s]);
                    zeroize_fp(&mut cl[s]);
                }
            }
        }

        #[cfg(not(feature = "parallel"))]
        {
            let (st, cnt, mut cr, mut cl) = build_masked_cols(0, params.k);
            scatter_masked(st, cnt, &cr, &cl, &mut a_r, &mut a_l);
            for s in 0..D {
                zeroize_fp(&mut cr[s]);
                zeroize_fp(&mut cl[s]);
            }
        }
    }

    // Step 6B (Masked Projection `Pi_r/Pi_l` + Consistent Dummy Blend + Masked-RHS Solve):
    // Keeping `Pi_r, Pi_l` strictly in D independent shares (never unmasked in memory) ensures
    // `ap_r = Pi_r * A_R` alone is statistically uniform on GF(2^8)^{m_proj x K} when `A_R` has full
    // column rank (zero mutual information with `O_R` or `hk_r`), closing the single-trace
    // `(Pi_r, ap_r)` SASCA path; the right-blinding below covers the rank-deficient case.
    let m_proj = core::cmp::min(tn, params.k + PROJ_EXTRA_ROWS);
    let rand_mat = |rng: &mut MaskRng| {
        let mut d = vec![Fp::ZERO; m_proj * tn];
        rng.fill_fp(&mut d);
        Matrix::from_vec(m_proj, tn, d)
    };
    let mut pi_r: [Matrix; D] = sh(|_| rand_mat(&mut mask_rng));
    let mut pi_l: [Matrix; D] = sh(|_| rand_mat(&mut mask_rng));
    let mut d_a_r = vec![Fp::ZERO; m_proj * params.k];
    let mut d_a_l = vec![Fp::ZERO; m_proj * params.k];
    let mut r_dummy_r = vec![Fp::ZERO; params.k];
    let mut r_dummy_l = vec![Fp::ZERO; params.k];
    mask_rng.fill_fp(&mut d_a_r);
    mask_rng.fill_fp(&mut d_a_l);
    mask_rng.fill_fp(&mut r_dummy_r);
    mask_rng.fill_fp(&mut r_dummy_l);

    let mut d_b_r = vec![Fp::ZERO; m_proj];
    let mut d_b_l = vec![Fp::ZERO; m_proj];
    for r in 0..m_proj {
        d_b_r[r] = dot_fp(&d_a_r[r * params.k..(r + 1) * params.k], &r_dummy_r);
        d_b_l[r] = dot_fp(&d_a_l[r * params.k..(r + 1) * params.k], &r_dummy_l);
    }

    let mut ap_r_sh = isw_mul_proj_mat(&pi_r, &a_r, &mut mask_rng);
    let mut bp_r_sh = isw_mul_proj_vec(&pi_r, &rhs_r, &mut mask_rng);
    let mut ap_l_sh = isw_mul_proj_mat(&pi_l, &a_l, &mut mask_rng);
    let mut bp_l_sh = isw_mul_proj_vec(&pi_l, &rhs_l, &mut mask_rng);

    let mut hkr = isw_refresh_fp(hk_r, &mut mask_rng);
    let nhkr = one_minus(hkr);
    let mut hkl = isw_refresh_fp(hk_l, &mut mask_rng);
    let nhkl = one_minus(hkl);

    // Blended projected systems, kept in D shares until after right-blinding (below).
    let mut apb_r_sh: [Matrix; D] = sh(|_| Matrix::zeros(m_proj, params.k));
    let mut apb_l_sh: [Matrix; D] = sh(|_| Matrix::zeros(m_proj, params.k));
    for i in 0..(m_proj * params.k) {
        let mr = isw_mul_ref(hkr, sh(|s| ap_r_sh[s].data[i]), &mut mask_rng);
        let sr = isw_refresh_fp::<D>(sh(|s| mr[s] + nhkr[s] * d_a_r[i]), &mut mask_rng);
        for s in 0..D {
            apb_r_sh[s].data[i] = sr[s];
        }

        let ml = isw_mul_ref(hkl, sh(|s| ap_l_sh[s].data[i]), &mut mask_rng);
        let sl = isw_refresh_fp::<D>(sh(|s| ml[s] + nhkl[s] * d_a_l[i]), &mut mask_rng);
        for s in 0..D {
            apb_l_sh[s].data[i] = sl[s];
        }
    }

    // Right-blinding before unmasking. `Pi * A` is uniform only when `A` has full column rank:
    // for a rank-deficient `A_R` (with `hk = 1`) its row space is `rowspace(A_R)`, a function of
    // the secret kernel vectors. Multiplying by `B = B0 * B1` (two independent uniform `GL_K`
    // matrices, applied share-wise and never multiplied together in memory) makes the row space of
    // the recombined `ap' = ap * B` a uniformly random subspace of the same dimension, so only
    // `rank(ap)` is revealed. Recovering `ap` needs `ap'`, `B0` and `B1`: three intermediates,
    // beyond the 2nd-order probing bound. The solve then yields `y = B^{-1} r` in shares and
    // `r = B0 * (B1 * y)` is applied share-wise. Sampling retries depend only on fresh randomness.
    let mut blind_r = [sample_gl(params.k, &mut mask_rng), sample_gl(params.k, &mut mask_rng)];
    let mut blind_l = [sample_gl(params.k, &mut mask_rng), sample_gl(params.k, &mut mask_rng)];
    let mut ap_r = Matrix::zeros(m_proj, params.k);
    let mut ap_l = Matrix::zeros(m_proj, params.k);
    for s in 0..D {
        let mut tr = apb_r_sh[s].mul(&blind_r[0]);
        let mut br = tr.mul(&blind_r[1]);
        let mut tl = apb_l_sh[s].mul(&blind_l[0]);
        let mut bl = tl.mul(&blind_l[1]);
        for i in 0..(m_proj * params.k) {
            ap_r.data[i] += br.data[i];
            ap_l.data[i] += bl.data[i];
        }
        tr.zeroize(); br.zeroize(); tl.zeroize(); bl.zeroize();
        apb_r_sh[s].zeroize(); apb_l_sh[s].zeroize();
    }

    // Keep `bp_eff_r` and `bp_eff_l` in D additive shares — NEVER recombine!
    let mut bp_eff_r: [Vec<Fp>; D] = zeros_sh(m_proj);
    let mut bp_eff_l: [Vec<Fp>; D] = zeros_sh(m_proj);
    for r in 0..m_proj {
        let br = isw_mul_ref(hkr, at_fp(&bp_r_sh, r), &mut mask_rng);
        let bl = isw_mul_ref(hkl, at_fp(&bp_l_sh, r), &mut mask_rng);
        let er = isw_refresh_fp::<D>(sh(|s| br[s] + nhkr[s] * d_b_r[r]), &mut mask_rng);
        let el = isw_refresh_fp::<D>(sh(|s| bl[s] + nhkl[s] * d_b_l[r]), &mut mask_rng);
        put_fp(&mut bp_eff_r, r, er);
        put_fp(&mut bp_eff_l, r, el);
    }

    let (mut y1, rank_ok1) = Matrix::ct_solve_masked_rhs_shares(&ap_r, slices(&bp_eff_r));
    let (mut y2, rank_ok2) = Matrix::ct_solve_masked_rhs_shares(&ap_l, slices(&bp_eff_l));
    // Unblind share-wise: r = B0 * (B1 * y).
    let mut r_hat1: [Vec<Fp>; D] = sh(|s| {
        let mut t = mat_vec(&blind_r[1], &y1[s]);
        let r = mat_vec(&blind_r[0], &t);
        zeroize_fp(&mut t);
        r
    });
    let mut r_hat2: [Vec<Fp>; D] = sh(|s| {
        let mut t = mat_vec(&blind_l[1], &y2[s]);
        let r = mat_vec(&blind_l[0], &t);
        zeroize_fp(&mut t);
        r
    });
    for s in 0..D {
        zeroize_fp(&mut y1[s]);
        zeroize_fp(&mut y2[s]);
    }
    for b in blind_r.iter_mut().chain(blind_l.iter_mut()) {
        b.zeroize();
    }
    for i in 0..params.k {
        let rf1 = isw_refresh_fp(at_fp(&r_hat1, i), &mut mask_rng);
        let rf2 = isw_refresh_fp(at_fp(&r_hat2, i), &mut mask_rng);
        put_fp(&mut r_hat1, i, rf1);
        put_fp(&mut r_hat2, i, rf2);
    }

    // Fused shuffled D-share XOF Pass 2 for both FO re-encryption checks
    let (mut sum1, mut sum2) = compute_six_linear_combinations_shuffled(
        &msk.pk,
        &shuffle_k.perm,
        &r_blocks_proc,
        slices(&r_hat1),
        slices(&r_hat2),
    );
    zeroize_fp(&mut r_blocks_proc);
    // `r_hat` was solved and used in processing order; the FO check needs natural order. One
    // share array at a time, so no step combines two shares of an element.
    for s in 0..D {
        shuffle_k.unapply(&mut r_hat1[s], 1);
        shuffle_k.unapply(&mut r_hat2[s], 1);
        share_barrier_slice(&r_hat1[s]);
        share_barrier_slice(&r_hat2[s]);
    }

    // Full D-share masked FO Pass-2 verification
    #[allow(clippy::type_complexity)]
    let verify_one_masked = |r_sh: &[Vec<Fp>; D],
                             sum_sh: &[Matrix; D],
                             abort_pass: u8,
                             dsh_abort: bool,
                             mrng: &mut MaskRng|
     -> ([Vec<u8>; D], ZeroCheck<D>, usize) {
        let r_b = shares_to_bytes(slices(r_sh), mrng);

        let mut xof = MaskedShake256::<D>::new(mrng);
        xof.update_public(domain::Header::new(domain::E, params.id).as_bytes(), mrng);
        xof.update_public(&msk.pk_hash, mrng);
        xof.update_masked(sh(|s| &r_b[s][..]), mrng);

        let mut u_d: [Vec<Fp>; D] = zeros_sh(n * params.r_e);
        xof.squeeze_fp_secret_masked(&mut u_d, mrng);
        let mut u_sh: [Matrix; D] = sh(|s| Matrix::from_vec(n, params.r_e, core::mem::take(&mut u_d[s])));

        let mut v_d: [Vec<Fp>; D] = zeros_sh(n * params.r_e);
        xof.squeeze_fp_secret_masked(&mut v_d, mrng);
        let mut v_sh: [Matrix; D] = sh(|s| Matrix::from_vec(n, params.r_e, core::mem::take(&mut v_d[s])));

        // D-share `E_hat = C - (sum_0 + ... + sum_{D-1})`
        let mut e_hat: [Vec<Fp>; D] = zeros_sh(n * n);
        for i in 0..(n * n) {
            let mut x: [Fp; D] = sh(|s| -sum_sh[s].data[i]);
            x[0] += ct.c.data[i];
            let er = isw_refresh_fp(x, mrng);
            put_fp(&mut e_hat, i, er);
        }

        // D-share ISW `D = (U_0 + ...)(V_0 + ...)^T - E_hat` (D^2 cross-products, D(D-1)/2 masks)
        let mut qm: [[Matrix; D]; D] =
            sh(|i| sh(|j| u_sh[i].mul_rhs_transpose(&v_sh[j])));

        // `D` starts at the non-zero sentinel `(1, 0, ..., 0)` (recombines to 1 in every lane),
        // so a skipped or truncated loop leaves non-zero lanes and can never read as
        // "re-encryption matched". The public lane counter `d_cnt` is checked in `lane_syn` and
        // bound into the CFI tag, so the abort is also reported as a fault rather than a silent
        // reject.
        let mut d_sh: [Vec<Fp>; D] = zeros_sh(n * n);
        d_sh[0].fill(Fp::ONE);
        let mut d_cnt = 0usize;
        // Branch-free on the (test-only) abort hook, so no predicated load depends on it.
        let d_lanes = (n * n) & crate::ct::opaque(0usize.wrapping_sub((!dsh_abort) as usize));
        for i in 0..d_lanes {
            let c = isw_combine::<D>(|a, b| qm[a][b].data[i], mrng);
            for s in 0..D {
                d_sh[s][i] = share_barrier_fp(c[s] - e_hat[s][i]);
            }
            d_cnt = crate::ct::opaque(d_cnt + 1);
        }

        let zc = zero_and_poison(slices(&d_sh), n * n, abort_pass, mrng);

        for s in 0..D {
            u_sh[s].zeroize();
            v_sh[s].zeroize();
            zeroize_fp(&mut e_hat[s]);
            zeroize_fp(&mut d_sh[s]);
            for q in 0..D {
                qm[s][q].zeroize();
            }
        }
        (r_b, zc, d_cnt)
    };

    let (mut rb1, zc1, dc1) = verify_one_masked(&r_hat1, &sum1, faults.zero_loop_abort, faults.dsh_loop_abort, &mut mask_rng);
    let (mut rb2, zc2, dc2) = verify_one_masked(&r_hat2, &sum2, 0, false, &mut mask_rng);
    let (mut fo1, mut fo1_dup, mut fo1_cmp, mut p1) =
        (zc1.is_zero, zc1.dup_zero, zc1.cmp_zero, zc1.poison);
    let (fo2, fo2_dup, fo2_cmp, mut p2) = (zc2.is_zero, zc2.dup_zero, zc2.cmp_zero, zc2.poison);
    // Public loop-completion check: an aborted or truncated zero-check pass is a fault even if
    // its accumulators were left in their initial "zero" state.
    let nn = crate::ct::opaque(n * n);
    let lane_syn = ((zc1.lanes_a != nn)
        | (zc1.lanes_b != nn)
        | (zc2.lanes_a != nn)
        | (zc2.lanes_b != nn)
        | (dc1 != nn)
        | (dc2 != nn)) as u8;
    for s in 0..D {
        sum1[s].zeroize();
        sum2[s].zeroize();
    }
    let s4_progress = cfi_progress_bytes([dc1, zc1.lanes_a, zc1.lanes_b, dc2, zc2.lanes_a, zc2.lanes_b]);
    if faults.skip_cfi_stage != 4 {
        cfi_xof.update_public(CFI_S4_FO, &mut mask_rng);
        for c in &s4_progress {
            cfi_xof.update_public(c, &mut mask_rng);
        }
    }

    // Apply test-only fault hooks on triple-encoded FO zero indicators
    if faults.fo1_primary_glitch {
        fo1[0] ^= 1;
    }
    if faults.fo1_dup_glitch {
        fo1_dup[0] ^= 1;
    }
    if faults.fo1_comp_glitch {
        fo1_cmp[0] ^= 1;
    }

    // DFA Layer 3 — Zero-Syndrome Triple-Encoded Consistency Check:
    // Checks BOTH `(fo == fo_dup)` AND `(fo == fo_cmp)` AND `(fo_dup == fo_cmp)` in D shares!
    let fo_glitch_syn = neq_bit(fo1, fo1_dup, &mut mask_rng)
        | neq_bit(fo1, fo1_cmp, &mut mask_rng)
        | neq_bit(fo1_dup, fo1_cmp, &mut mask_rng)
        | neq_bit(fo2, fo2_dup, &mut mask_rng)
        | neq_bit(fo2, fo2_cmp, &mut mask_rng)
        | neq_bit(fo2_dup, fo2_cmp, &mut mask_rng)
        | lane_syn;
    if faults.fo1_cmp_post_glitch {
        fo1_cmp[0] ^= 1;
    }

    if faults.skip_cfi_stage != 5 {
        cfi_xof.update_public(CFI_S5_DUAL, &mut mask_rng);
    }

    // Layer 4 CFI Finalization: compare the masked CFI tag against the expected 5-stage tag
    // AND fold `cfi_delta` directly into `r_inf` (infective binding)!
    let mut cfi_tag = cfi_xof.squeeze_32(&mut mask_rng);
    // Expected tag from INDEPENDENT expected counts (`t` kernel vectors per share and branch,
    // `n*n` lanes per `D` loop and per zero-check pass), not from the observed counters.
    let exp3 = cfi_progress_vec(&[t; 2 * 8][..2 * D]);
    let exp4 = cfi_progress_bytes([params.n * params.n; 6]);
    let mut cfi_parts: Vec<&[u8]> = Vec::with_capacity(4 + 2 * D + 6);
    cfi_parts.push(CFI_S2_FREIV);
    cfi_parts.push(CFI_S3_RREF);
    cfi_parts.extend(exp3.iter().map(|x| &x[..]));
    cfi_parts.push(CFI_S4_FO);
    cfi_parts.extend(exp4.iter().map(|x| &x[..]));
    cfi_parts.push(CFI_S5_DUAL);
    let cfi_expected = shake256_32(CFI_S1_MAC, &cfi_parts);
    let mut cfi_delta = [[0u8; 32]; D];
    let mut cfi_syn: u8 = 0;
    for i in 0..32 {
        let mut x: [u8; D] = sh(|s| cfi_tag[s][i]);
        x[0] ^= cfi_expected[i];
        let d = refresh_u8(x, &mut mask_rng);
        for s in 0..D {
            cfi_delta[s][i] = d[s];
        }
        cfi_syn |= d.iter().fold(0u8, |acc, &y| acc ^ y);
    }

    // Fully masked Boolean combination: ok1 = hkr & fo1 & rank_ok1, ok2 = hkl & fo2 & rank_ok2
    let mut hkr_b = share_bit(hkr, &mut mask_rng);
    let mut hkl_b = share_bit(hkl, &mut mask_rng);
    let r1_bit = (rank_ok1 & 1) as u64;
    let r2_bit = (rank_ok2 & 1) as u64;

    let mut ok1_u = sec_and_u64::<D>(
        sh(|s| (hkr_b[s] as u64) & r1_bit),
        sh(|s| fo1[s] as u64),
        &mut mask_rng,
    );
    let mut ok2_u = sec_and_u64::<D>(
        sh(|s| (hkl_b[s] as u64) & r2_bit),
        sh(|s| fo2[s] as u64),
        &mut mask_rng,
    );
    let mut any_u = sec_or_u64(ok1_u, ok2_u, &mut mask_rng);
    if faults.any_glitch {
        any_u[0] ^= 1;
    }

    // Independent reject selector: `nany = !ok1' & !ok2'`, recomputed from the pass-B De Morgan
    // encodings (`fo*_cmp`) and from a second, independently re-shared A2B of `hk*`. It is NOT
    // derived from `any_u`, so a single fault on the accept path (on `any_u`, `ok1_u`, `fo1`, or
    // pass A) makes `out_a` and `out_b` disagree and is caught as `FinalizationFault`
    // (`Lean Theorem 80`).
    let mut hkr_b2 = share_bit(isw_refresh_fp(hkr, &mut mask_rng), &mut mask_rng);
    let mut hkl_b2 = share_bit(isw_refresh_fp(hkl, &mut mask_rng), &mut mask_rng);
    if faults.hkr_b2_glitch {
        hkr_b2[0] ^= 1;
    }
    let mut nok1_u = sec_not_u64(sec_and_u64::<D>(
        sh(|s| (hkr_b2[s] as u64) & r1_bit),
        sh(|s| fo1_cmp[s] as u64),
        &mut mask_rng,
    ));
    let mut nok2_u = sec_not_u64(sec_and_u64::<D>(
        sh(|s| (hkl_b2[s] as u64) & r2_bit),
        sh(|s| fo2_cmp[s] as u64),
        &mut mask_rng,
    ));
    let mut nany_u = sec_and_u64(nok1_u, nok2_u, &mut mask_rng);
    // Late consistency check on EVERY duplicated input just consumed by the two selectors
    // (`fo*` vs `fo*_cmp`, and the two independent A2B conversions `hk*_b` vs `hk*_b2`): a flip
    // of any one copy is detected here unconditionally, so whether a fault aborts reveals
    // neither the `has_kernel & rank_ok` bits nor whether re-encryption succeeded (closes the
    // safe-error channel for selector inputs; `Lean Theorem 80c`). Flips of the AND/OR gate
    // outputs themselves (`ok*_u`, `nok*_u`) remain a residual safe-error channel conditioned on
    // the other branch: an inherent limit of duplication-based detection.
    let late_fo_syn = neq_bit(fo1, fo1_cmp, &mut mask_rng)
        | neq_bit(fo2, fo2_cmp, &mut mask_rng)
        | neq_bit(hkr_b, hkr_b2, &mut mask_rng)
        | neq_bit(hkl_b, hkl_b2, &mut mask_rng);

    let mut ok1_m: [u8; D] = sh(|s| share_barrier_u8(0u8.wrapping_sub((ok1_u[s] & 1) as u8)));
    let mut any_m: [u8; D] = sh(|s| share_barrier_u8(0u8.wrapping_sub((any_u[s] & 1) as u8)));
    let mut not_any_m: [u8; D] = sh(|s| share_barrier_u8(0u8.wrapping_sub((nany_u[s] & 1) as u8)));

    // Infective binding of `r_infected`: folds poison, `not_any`, fault syndromes, AND `cfi_delta`!
    let mut r_sel = sec_mux_bytes(
        ok1_m,
        sh(|s| &rb1[s][..]),
        sh(|s| &rb2[s][..]),
        &mut mask_rng,
    );
    let mut psel = sec_mux_32(ok1_m, &p1, &p2, &mut mask_rng);
    let syn_pub = mac_syndrome
        | freivalds_syndrome
        | 0u8.wrapping_sub(fo_glitch_syn)
        | 0u8.wrapping_sub(late_fo_syn)
        | cfi_syn;
    let mut r_inf: [Vec<u8>; D] = zeros_bytes_sh(params.k);
    for i in 0..params.k {
        for s in 0..D {
            let pub_part = if s == 0 { syn_pub } else { 0 };
            r_inf[s][i] = share_barrier_u8(r_sel[s][i] ^ psel[s][i & 31] ^ cfi_delta[s][i & 31] ^ not_any_m[s] ^ pub_part);
        }
    }

    // Masked `SHAKE256(H(SS) || pk_hash || r_infected || c_bytes)`
    let mut ss_ok = {
        let mut xof = MaskedShake256::<D>::new(&mut mask_rng);
        xof.update_public(domain::Header::new(domain::SS, params.id).as_bytes(), &mut mask_rng);
        xof.update_public(&msk.pk_hash, &mut mask_rng);
        xof.update_masked(sh(|s| &r_inf[s][..]), &mut mask_rng);
        xof.update_public(&c_bytes, &mut mask_rng);
        xof.squeeze_32(&mut mask_rng)
    };

    // Layer 5 — Redundant Dual Complementary D-Share `SecMux_32` Selection
    let any_a = if faults.fo_skip_glitch {
        let mut x = [0u8; D];
        x[0] = 0xFF;
        x
    } else {
        any_m
    };
    let mut out_a_sh = sec_mux_32(any_a, &ss_ok, &ss_rej, &mut mask_rng);
    let mut out_b_sh = sec_mux_32(not_any_m, &ss_rej, &ss_ok, &mut mask_rng);

    // Recombine ONLY the final 32-byte public return value at the exit boundary
    let mut out_a = [0u8; 32];
    let mut out_b = [0u8; 32];
    for i in 0..32 {
        out_a[i] = out_a_sh.iter().fold(0u8, |acc, sh| acc ^ sh[i]);
        out_b[i] = out_b_sh.iter().fold(0u8, |acc, sh| acc ^ sh[i]);
    }

    let late_mac = msk.verify_share_mac_masked(&mut mask_rng);
    let sel_mismatch = !ct_eq_bytes(&out_a, &out_b) || fo_glitch_syn != 0 || late_fo_syn != 0;
    let sel_m: u8 = 0u8.wrapping_sub(sel_mismatch as u8);

    // Infectively overwrite `out_a` on ANY late-MAC, CFI, or selection fault using TWO
    // independent mask evaluations so even skipping a final `Err` branch cannot leak `out_a`!
    let mut fault_scramble = domain::shake256_32(domain::FAULT_REJ, params.id, &[&msk.pk_hash, fresh_entropy, &c_bytes],
    );
    let fm1 = crate::ct::opaque(ct_u8_nonzero_mask(late_mac | cfi_syn | sel_m));
    let fm2 = crate::ct::opaque(
        ct_u8_nonzero_mask(late_mac) | ct_u8_nonzero_mask(cfi_syn) | sel_m,
    );
    for i in 0..32 {
        out_a[i] = share_barrier_u8((out_a[i] & !fm1) ^ (fault_scramble[i] & fm1));
        out_a[i] = share_barrier_u8((out_a[i] & !fm2) ^ (fault_scramble[i] & fm2));
    }

    let mut next_refresh = rng.squeeze_32();
    if late_mac == 0 && cfi_syn == 0 && !sel_mismatch && (fm1 | fm2) == 0 {
        msk.refresh_shares(&next_refresh);
    }

    // Complete volatile scrubbing of every ephemeral secret, share, projection, and accumulator
    for s in 0..D {
        sl_t[s].zeroize(); sr_t[s].zeroize(); t_sh[s].zeroize();
        y_sh[s].zeroize(); by[s].zeroize(); by_t[s].zeroize();
        a_r[s].zeroize(); a_l[s].zeroize();
        pi_r[s].zeroize(); pi_l[s].zeroize();
        ap_r_sh[s].zeroize(); ap_l_sh[s].zeroize();
        zeroize_fp(&mut rhs_r[s]); zeroize_fp(&mut rhs_l[s]);
        zeroize_fp(&mut bp_r_sh[s]); zeroize_fp(&mut bp_l_sh[s]);
        zeroize_fp(&mut bp_eff_r[s]); zeroize_fp(&mut bp_eff_l[s]);
        zeroize_fp(&mut r_hat1[s]); zeroize_fp(&mut r_hat2[s]);
        zeroize_bytes(&mut rb1[s]); zeroize_bytes(&mut rb2[s]);
        zeroize_bytes(&mut r_sel[s]); zeroize_bytes(&mut r_inf[s]);
        zeroize_bytes(&mut p1[s]); zeroize_bytes(&mut p2[s]);
        zeroize_bytes(&mut psel[s]); zeroize_bytes(&mut ss_ok[s]);
        zeroize_bytes(&mut ss_rej[s]); zeroize_bytes(&mut cfi_tag[s]);
        zeroize_bytes(&mut cfi_delta[s]);
        zeroize_bytes(&mut out_a_sh[s]); zeroize_bytes(&mut out_b_sh[s]);
        for x in xs[s].iter_mut() { zeroize_fp(x); }
        for yv in ys[s].iter_mut() { zeroize_fp(yv); }
        for w in ns_r_b[s].iter_mut() { zeroize_fp(w); }
        for z in ns_l_b[s].iter_mut() { zeroize_fp(z); }
        for q in 0..D { p_mat[s][q].zeroize(); }
    }
    p_y.zeroize(); q_y.zeroize(); py_t.zeroize();
    ap_r.zeroize(); ap_l.zeroize();
    zeroize_fp(&mut d_a_r); zeroize_fp(&mut d_a_l);
    zeroize_fp(&mut d_b_r); zeroize_fp(&mut d_b_l);
    zeroize_fp(&mut r_dummy_r); zeroize_fp(&mut r_dummy_l);
    zeroize_bytes(&mut out_b);
    zeroize_bytes(&mut fault_scramble);
    zeroize_bytes(&mut next_refresh);
    scrub_arr(&mut hkr); scrub_arr(&mut hkl);
    scrub_arr(&mut hkr_b); scrub_arr(&mut hkl_b); scrub_arr(&mut hkr_b2); scrub_arr(&mut hkl_b2);
    scrub_arr(&mut ok1_u); scrub_arr(&mut ok2_u); scrub_arr(&mut any_u);
    scrub_arr(&mut nok1_u); scrub_arr(&mut nok2_u); scrub_arr(&mut nany_u);
    scrub_arr(&mut ok1_m); scrub_arr(&mut any_m); scrub_arr(&mut not_any_m);
    core::sync::atomic::compiler_fence(core::sync::atomic::Ordering::SeqCst);

    if late_mac != 0 {
        zeroize_bytes(&mut out_a);
        return Err(FaultError::ShareIntegrityFault);
    }
    if cfi_syn != 0 {
        zeroize_bytes(&mut out_a);
        return Err(FaultError::ControlFlowFault);
    }
    if sel_mismatch {
        zeroize_bytes(&mut out_a);
        return Err(FaultError::FinalizationFault);
    }
    // Redundant fault gate closing single-instruction skip on any of the 3 branches above
    if crate::ct::opaque(fm1 | fm2) != 0 {
        zeroize_bytes(&mut out_a);
        return Err(FaultError::FinalizationFault);
    }
    let out = SharedSecret::new(out_a);
    zeroize_bytes(&mut out_a);
    Ok(out)
}

/// DPA-masked & 5-layer DFA/CFI-hardened decapsulation returning
/// `Result<SharedSecret, FaultError>`. The share count `D` comes from the key.
///
/// `fresh_entropy` must be fresh, unpredictable randomness for every call: it seeds all masks,
/// shuffles and blinding. It is combined with a per-key call counter, so reusing a value on
/// the same in-memory key does not repeat the mask stream; the counter is not serialized and
/// restarts at 0 after `MaskedSecretKey::from_bytes`, so that guard spans reloads only if the
/// caller restores it with `MaskedSecretKey::advance_call_counter`.
/// Prefer `decaps_masked_os` under `std`.
pub fn decaps_masked_dfa<const D: usize>(
    msk: &mut MaskedSecretKeyN<D>,
    ct: &Ciphertext,
    fresh_entropy: &[u8; 32],
) -> Result<SharedSecret, FaultError> {
    decaps_masked_dfa_inner(msk, ct, fresh_entropy, FaultHooks::default())
}

/// Same as [`decaps_masked_dfa`] (see [`ExpandedMaskedSecretKey`]).
pub fn decaps_masked_expanded_dfa<const D: usize>(
    emsk: &mut ExpandedMaskedSecretKeyN<D>,
    ct: &Ciphertext,
    fresh_entropy: &[u8; 32],
) -> Result<SharedSecret, FaultError> {
    decaps_masked_dfa_inner(&mut emsk.msk, ct, fresh_entropy, FaultHooks::default())
}

/// The key a failed masked decapsulation returns from the infallible wrappers: the same layout
/// as the inner fault scramble, keyed by the call's seed (the inner call already advanced the
/// counter, so it used `counter - 1`).
fn fault_fallback_key<const D: usize>(msk: &MaskedSecretKeyN<D>, ct: &Ciphertext, fresh_entropy: &[u8; 32]) -> SharedSecret {
    let c_bytes = ct.c.to_bytes();
    let seed = Scrub32(call_seed_for(msk.params.id, msk.call_counter.wrapping_sub(1), fresh_entropy));
    SharedSecret::new(domain::shake256_32(domain::FAULT_REJ, msk.params.id, &[&msk.pk_hash, &seed.0, &c_bytes]))
}

/// The 5-share entry points as function pointers. Generic code is compiled only where it is
/// used, and the library itself uses only `D = 3` (in HPKE). This table puts the 5-share
/// decapsulation, loader, sharing and refresh into the library build as well, so that
/// `scripts/audit_asm.py` checks the code `MaskedSecretKey5` users get.
#[doc(hidden)]
#[used]
#[allow(clippy::type_complexity)]
pub static SHARE_COUNT_INSTANCES: (
    fn(&mut MaskedSecretKey5, &Ciphertext, &[u8; 32]) -> Result<SharedSecret, FaultError>,
    fn(Params, &[u8], &[u8; 32]) -> Option<MaskedSecretKey5>,
    fn(&SecretKey, &[u8; 32]) -> MaskedSecretKey5,
    fn(&mut MaskedSecretKey5, &[u8; 32]),
) = (
    decaps_masked_dfa::<5>,
    MaskedSecretKey5::from_bytes,
    MaskedSecretKey5::from_secret_key,
    MaskedSecretKey5::refresh_shares,
);

/// Convenience infallible wrapper matching `kem::decaps` signature.
pub fn decaps_masked<const D: usize>(
    msk: &mut MaskedSecretKeyN<D>,
    ct: &Ciphertext,
    fresh_entropy: &[u8; 32],
) -> SharedSecret {
    match decaps_masked_dfa(msk, ct, fresh_entropy) {
        Ok(ss) => ss,
        Err(_) => fault_fallback_key(msk, ct, fresh_entropy),
    }
}

/// Convenience infallible wrapper for `ExpandedMaskedSecretKey` decapsulation.
pub fn decaps_masked_expanded<const D: usize>(
    emsk: &mut ExpandedMaskedSecretKeyN<D>,
    ct: &Ciphertext,
    fresh_entropy: &[u8; 32],
) -> SharedSecret {
    match decaps_masked_expanded_dfa(emsk, ct, fresh_entropy) {
        Ok(ss) => ss,
        Err(_) => fault_fallback_key(&emsk.msk, ct, fresh_entropy),
    }
}
// ============================================================================
// Leakage-simulator entry points (feature `leakage-harness`, never in production)
// ============================================================================

#[cfg(all(feature = "leakage-harness", feature = "std"))]
compile_error!("`leakage-harness` replaces the mask RNG with a simulator-filled buffer; it is for the no_std simulator build only");

#[cfg(feature = "leakage-harness")]
#[doc(hidden)]
#[allow(clippy::missing_safety_doc, static_mut_refs)]
pub mod leakage_harness {
    //! Entry points for the Cortex-M3 leakage simulator (`scripts/leakage_sim.py`).
    //!
    //! Built only with the `leakage-harness` feature, which replaces the mask RNG's SHAKE output
    //! with bytes the simulator writes into [`BVH_POOL`], so it must never be enabled in a real
    //! build (it refuses to compile together with `std`). Each `bvh_<gadget>_<D>` function reads
    //! the shares of its inputs from [`BVH_IN`], runs one gadget with `D` shares exactly as the
    //! decapsulation inlines it, and writes the output shares to [`BVH_OUT`]. Share `s` of
    //! element `i` of input `v` sits at byte `v * 1280 + s * 256 + i * w` (element width `w`), so
    //! the shares of an element live in different words, as they do in the separate share
    //! arrays of the real code.
    use super::*;

    /// Mask randomness, written by the simulator before each run.
    #[unsafe(no_mangle)]
    pub static mut BVH_POOL: [u8; 1 << 15] = [0; 1 << 15];
    /// Input shares (3 inputs, up to 5 shares of 256 bytes each).
    #[unsafe(no_mangle)]
    pub static mut BVH_IN: [u8; 3840] = [0; 3840];
    /// Output shares, same layout.
    #[unsafe(no_mangle)]
    pub static mut BVH_OUT: [u8; 3840] = [0; 3840];
    static mut POOL_POS: usize = 0;
    static mut RNG: Option<MaskRng> = None;

    pub(super) fn pool_fill(buf: &mut [u8]) {
        // SAFETY: single-threaded simulator; the pool is large enough for every gadget here.
        unsafe {
            let pos = POOL_POS;
            assert!(pos + buf.len() <= (1 << 15), "leakage harness: mask pool exhausted");
            core::ptr::copy_nonoverlapping((&raw const BVH_POOL as *const u8).add(pos), buf.as_mut_ptr(), buf.len());
            POOL_POS = pos + buf.len();
        }
    }

    /// Build the mask RNG once (its SHAKE setup runs outside the measured calls).
    #[unsafe(no_mangle)]
    pub extern "C" fn bvh_setup() {
        // SAFETY: single-threaded simulator.
        unsafe { RNG = Some(MaskRng::new(0, &[0u8; 32])) };
    }

    #[inline(always)]
    fn rng() -> &'static mut MaskRng {
        // SAFETY: single-threaded simulator; `bvh_setup` ran first. The pool restarts at 0 and
        // the first draw refills from it.
        unsafe {
            POOL_POS = 0;
            let r = RNG.as_mut().expect("bvh_setup first");
            r.pos = r.buf.len();
            r
        }
    }

    #[inline(always)]
    fn inp() -> &'static [u8; 3840] {
        // SAFETY: single-threaded simulator.
        unsafe { &BVH_IN }
    }

    #[inline(always)]
    fn out() -> &'static mut [u8; 3840] {
        // SAFETY: single-threaded simulator.
        unsafe { &mut BVH_OUT }
    }

    #[inline(always)]
    const fn at(v: usize, s: usize, byte: usize) -> usize {
        v * 1280 + s * 256 + byte
    }

    #[inline(always)]
    fn fp_in<const D: usize>(v: usize, i: usize) -> [Fp; D] {
        sh(|s| Fp::new(inp()[at(v, s, i)]))
    }

    #[inline(always)]
    fn fp_out<const D: usize>(v: usize, i: usize, x: [Fp; D]) {
        for s in 0..D {
            out()[at(v, s, i)] = x[s].value();
        }
    }

    #[inline(always)]
    fn u64_in<const D: usize>(v: usize, i: usize) -> [u64; D] {
        let b = inp();
        sh(|s| u64::from_le_bytes(b[at(v, s, 8 * i)..at(v, s, 8 * i) + 8].try_into().unwrap()))
    }

    #[inline(always)]
    fn u64_out<const D: usize>(v: usize, i: usize, x: [u64; D]) {
        for s in 0..D {
            out()[at(v, s, 8 * i)..at(v, s, 8 * i) + 8].copy_from_slice(&x[s].to_le_bytes());
        }
    }

    /// Shares of input `v`, elements `0..n`, as field elements.
    #[inline(always)]
    fn fp_slices<const D: usize>(v: usize, n: usize) -> [&'static [Fp]; D] {
        sh(|s| {
            let b = &inp()[at(v, s, 0)..at(v, s, n)];
            // SAFETY: `Fp` is `repr(transparent)` over `u8`.
            unsafe { core::slice::from_raw_parts(b.as_ptr() as *const Fp, n) }
        })
    }

    #[inline(always)]
    fn bytes_slices<const D: usize>(v: usize, n: usize) -> [&'static [u8]; D] {
        sh(|s| &inp()[at(v, s, 0)..at(v, s, n)])
    }

    #[inline(always)]
    fn bytes_out(v: usize, s: usize, x: &[u8]) {
        out()[at(v, s, 0)..at(v, s, x.len())].copy_from_slice(x);
    }

    #[inline(always)]
    fn refresh_fp<const D: usize>() {
        fp_out(0, 0, isw_refresh_fp(fp_in::<D>(0, 0), rng()));
    }

    #[inline(always)]
    fn mul_fp<const D: usize>() {
        let r = rng();
        fp_out(0, 0, isw_mul_ref(fp_in::<D>(0, 0), fp_in::<D>(1, 0), r));
    }

    #[inline(always)]
    fn inv_nz<const D: usize>() {
        let (inv, nz) = isw_inv_and_nz(fp_in::<D>(0, 0), rng());
        fp_out(0, 0, inv);
        fp_out(1, 0, nz);
    }

    #[inline(always)]
    fn share_bit_g<const D: usize>() {
        let b = share_bit(fp_in::<D>(0, 0), rng());
        fp_out(0, 0, sh::<Fp, D>(|s| Fp::new(b[s])));
    }

    #[inline(always)]
    fn refresh_u64<const D: usize>() {
        u64_out(0, 0, sec_refresh_u64(u64_in::<D>(0, 0), rng()));
    }

    #[inline(always)]
    fn and_u64<const D: usize>() {
        let r = rng();
        u64_out(0, 0, sec_and_u64(u64_in::<D>(0, 0), u64_in::<D>(1, 0), r));
    }

    #[inline(always)]
    fn or_u64<const D: usize>() {
        let r = rng();
        u64_out(0, 0, sec_or_u64(u64_in::<D>(0, 0), u64_in::<D>(1, 0), r));
    }

    #[inline(always)]
    fn mux_u64<const D: usize>() {
        let r = rng();
        u64_out(0, 0, sec_mux_u64(u64_in::<D>(0, 0), u64_in::<D>(1, 0), u64_in::<D>(2, 0), r));
    }

    /// `sel` (input 0, one byte, 0x00 or 0xFF) chooses between inputs 1 and 2 (16 bytes each).
    #[inline(always)]
    fn mux_bytes<const D: usize>() {
        let r = rng();
        let sel: [u8; D] = sh(|s| inp()[at(0, s, 0)]);
        let o = sec_mux_bytes(sel, bytes_slices::<D>(1, 16), bytes_slices::<D>(2, 16), r);
        for (s, x) in o.iter().enumerate() {
            bytes_out(0, s, x);
        }
    }

    /// 8 elements of input 0 to eight bitsliced planes (the decapsulation uses up to 64; the
    /// loop body is the same for every element).
    #[inline(always)]
    fn bitslice<const D: usize>() {
        let planes = bitslice_shares_x64(fp_slices::<D>(0, 8), rng());
        for (k, p) in planes.iter().enumerate() {
            u64_out(0, k, *p);
        }
    }

    /// 8 elements of input 0 to bytes (fresh re-sharing).
    #[inline(always)]
    fn to_bytes<const D: usize>() {
        let o = shares_to_bytes(fp_slices::<D>(0, 8), rng());
        for (s, x) in o.iter().enumerate() {
            bytes_out(0, s, x);
        }
    }

    /// Dot product of inputs 0 and 1 (8 elements each).
    #[inline(always)]
    fn dot<const D: usize>() {
        let r = rng();
        let mut tmp: [Vec<Fp>; D] = zeros_sh(8);
        fp_out(0, 0, isw_dot_ref(fp_slices::<D>(0, 8), fp_slices::<D>(1, 8), &mut tmp, r));
    }

    /// 2 x 4 projection (input 0, row-major) times a 4-vector (input 1).
    #[inline(always)]
    fn proj_vec<const D: usize>() {
        let r = rng();
        let pis = fp_slices::<D>(0, 8);
        let pi: [Matrix; D] = sh(|s| Matrix::from_vec(2, 4, pis[s].to_vec()));
        let vs = fp_slices::<D>(1, 4);
        let v: [Vec<Fp>; D] = sh(|s| vs[s].to_vec());
        let o = isw_mul_proj_vec(&pi, &v, r);
        for s in 0..D {
            for (i, x) in o[s].iter().enumerate() {
                out()[at(0, s, i)] = x.value();
            }
        }
    }

    /// Zero check and poison of a 4-byte difference (input 0; the decapsulation checks 32 or
    /// more, with the same loop body per byte).
    #[inline(always)]
    fn zero_check<const D: usize>() {
        let zc = zero_and_poison(fp_slices::<D>(0, 4), 4, 0, rng());
        let o = out();
        for s in 0..D {
            o[at(0, s, 0)] = zc.is_zero[s];
            o[at(0, s, 1)] = zc.dup_zero[s];
            o[at(0, s, 2)] = zc.cmp_zero[s];
            o[at(1, s, 0)..at(1, s, 32)].copy_from_slice(&zc.poison[s]);
        }
    }

    macro_rules! entries {
        ($($f:ident => $n3:ident, $n5:ident;)*) => {
            $(
                #[unsafe(no_mangle)]
                #[inline(never)]
                pub extern "C" fn $n3() {
                    $f::<3>()
                }
                #[unsafe(no_mangle)]
                #[inline(never)]
                pub extern "C" fn $n5() {
                    $f::<5>()
                }
            )*
            /// Every entry point, so the linker keeps them (the simulator calls them by symbol).
            pub static ENTRIES: &[extern "C" fn()] = &[$($n3, $n5),*];
        };
    }

    entries! {
        refresh_fp => bvh_refresh_fp_3, bvh_refresh_fp_5;
        mul_fp => bvh_mul_fp_3, bvh_mul_fp_5;
        inv_nz => bvh_inv_nz_3, bvh_inv_nz_5;
        share_bit_g => bvh_share_bit_3, bvh_share_bit_5;
        refresh_u64 => bvh_refresh_u64_3, bvh_refresh_u64_5;
        and_u64 => bvh_and_u64_3, bvh_and_u64_5;
        or_u64 => bvh_or_u64_3, bvh_or_u64_5;
        mux_u64 => bvh_mux_u64_3, bvh_mux_u64_5;
        mux_bytes => bvh_mux_bytes_3, bvh_mux_bytes_5;
        bitslice => bvh_bitslice_3, bvh_bitslice_5;
        to_bytes => bvh_shares_to_bytes_3, bvh_shares_to_bytes_5;
        dot => bvh_dot_3, bvh_dot_5;
        proj_vec => bvh_proj_vec_3, bvh_proj_vec_5;
        zero_check => bvh_zero_check_3, bvh_zero_check_5;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kem::{decaps, encaps_deterministic, keygen_deterministic};
    use crate::params::{ENCAPS_SEED_BYTES, KEYGEN_SEED_BYTES};
    use crate::xof::shake256_96;

    fn split3_matrix(m: &Matrix, rng: &mut MaskRng) -> [Matrix; 3] {
        let mut d0 = vec![Fp::ZERO; m.data.len()];
        let mut d1 = vec![Fp::ZERO; m.data.len()];
        rng.fill_fp(&mut d0);
        rng.fill_fp(&mut d1);
        let d2: Vec<Fp> = (0..m.data.len())
            .map(|i| m.data[i] - d0[i] - d1[i])
            .collect();
        [
            Matrix::from_vec(m.rows, m.cols, d0),
            Matrix::from_vec(m.rows, m.cols, d1),
            Matrix::from_vec(m.rows, m.cols, d2),
        ]
    }

    #[test]
    fn test_masked_rref_3share_matches_unmasked_reference() {
        let mut xof = Shake256::new();
        xof.update(b"masked-rref3-unit-test");
        let mut mask_rng = MaskRng::new(0, &[0x42u8; 32]);

        // 1. Rank-8 12x12 matrix -> nullity 4 -> has_t == 1, 3 independent kernel vectors
        let mut u_d = vec![Fp::ZERO; 12 * 8];
        let mut v_d = vec![Fp::ZERO; 8 * 12];
        xof.squeeze_fp(&mut u_d);
        xof.squeeze_fp(&mut v_d);
        let y = Matrix::from_vec(12, 8, u_d).mul(&Matrix::from_vec(8, 12, v_d));
        let y_sh = split3_matrix(&y, &mut mask_rng);
        let (ns, hk) = ct_masked_right_nullspace_fixed(&y_sh, 3, &mut mask_rng);
        assert_eq!(hk[0] + hk[1] + hk[2], Fp::ONE);
        let mut ns_mat = Matrix::zeros(3, 12);
        for s in 0..3 {
            let w: Vec<Fp> = (0..12).map(|c| ns[0][s][c] + ns[1][s][c] + ns[2][s][c]).collect();
            let prod = y.mul(&Matrix::from_vec(12, 1, w.clone()));
            assert!(prod.data.iter().all(|e| e.value() == 0), "3-share kernel vec failed Y*w==0!");
            for c in 0..12 {
                ns_mat.set(s, c, w[c]);
            }
        }
        assert_eq!(ns_mat.rank(), 3);

        // 2. Full-rank 10x10 matrix -> nullity 0 -> has_t == 0
        let mut full_d = vec![Fp::ZERO; 10 * 10];
        let full = loop {
            xof.squeeze_fp(&mut full_d);
            let m = Matrix::from_vec(10, 10, full_d.clone());
            if m.rank() == 10 {
                break m;
            }
        };
        let f_sh = split3_matrix(&full, &mut mask_rng);
        let (fns, fhk) = ct_masked_right_nullspace_fixed(&f_sh, 3, &mut mask_rng);
        assert_eq!(fhk[0] + fhk[1] + fhk[2], Fp::ZERO);
        for s in 0..3 {
            for c in 0..10 {
                assert_eq!(fns[0][s][c] + fns[1][s][c] + fns[2][s][c], Fp::ZERO);
            }
        }

        // 3. Rank-9 10x10 matrix (nullity == 1 < t=3) -> has_t MUST be 0!
        let mut u9 = vec![Fp::ZERO; 10 * 9];
        let mut v9 = vec![Fp::ZERO; 9 * 10];
        let r9 = loop {
            xof.squeeze_fp(&mut u9);
            xof.squeeze_fp(&mut v9);
            let m = Matrix::from_vec(10, 9, u9.clone()).mul(&Matrix::from_vec(9, 10, v9.clone()));
            if m.rank() == 9 {
                break m;
            }
        };
        let r9_sh = split3_matrix(&r9, &mut mask_rng);
        let (_ns9, hk9) = ct_masked_right_nullspace_fixed(&r9_sh, 3, &mut mask_rng);
        assert_eq!(hk9[0] + hk9[1] + hk9[2], Fp::ZERO);
    }

    #[test]
    fn test_masked_decaps_3share_bit_exact_and_share_refresh() {
        for &params in &[Params::TOY, Params::BIVINE_128] {
            let seed = shake256_96(b"masked3-test-key", &[&[params.id]]);
            let (pk, sk) = keygen_deterministic(params, &seed);
            let init_mask = shake256_32(b"masked3-init", &[&[params.id]]);
            let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);

            assert_ne!(msk.s_l[0].data, sk.s_l.data);
            assert_ne!(msk.s_r[0].data, sk.s_r.data);
            assert_eq!(msk.verify_share_mac_ct(), 0);
            for r in 0..DFA_CHECK_ROUNDS {
                assert_ne!(msk.mac_a_l.get(r, 0), Fp::ZERO);
                assert_ne!(msk.mac_a_r.get(r, 0), Fp::ZERO);
            }

            let prev_sl0 = msk.s_l[0].data.clone();
            let prev_sl2 = msk.s_l[2].data.clone();
            let prev_tl0 = msk.mac_t_l[0].data.clone();

            let m = shake256_96(b"masked3-msg", &[&[params.id]]);
            let (ct, ss_enc) = encaps_deterministic(&pk, &m);
            let ent1 = shake256_32(b"ent3-1", &[&[params.id]]);
            let ss_masked = decaps_masked_dfa(&mut msk, &ct, &ent1).expect("unfaulted must succeed");
            assert_eq!(ss_masked, ss_enc);
            assert_eq!(ss_masked, decaps(&sk, &ct));

            assert_ne!(msk.s_l[0].data, prev_sl0);
            assert_ne!(msk.s_l[2].data, prev_sl2);
            assert_ne!(msk.mac_t_l[0].data, prev_tl0);
            assert_eq!(msk.verify_share_mac_ct(), 0);

            let mut bad_ct = ct.clone();
            bad_ct.c.data[0] += Fp::ONE;
            let ent2 = shake256_32(b"ent3-2", &[&[params.id]]);
            let ss_bad_masked = decaps_masked_dfa(&mut msk, &bad_ct, &ent2).expect("implicit rej");
            assert_eq!(ss_bad_masked, decaps(&sk, &bad_ct));
            assert_ne!(ss_bad_masked, ss_enc);
        }
    }

    #[test]
    fn test_eal6_single_double_and_cfi_stage_skip_fault_campaign() {
        let params = Params::TOY;
        let seed = shake256_96(b"eal6-fi-key", &[b"v3"]);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let init_mask = shake256_32(b"eal6-fi-init", &[b"v3"]);
        let m = shake256_96(b"eal6-fi-msg", &[b"v3"]);
        let (ct, _ss_enc) = encaps_deterministic(&pk, &m);
        let ent = shake256_32(b"eal6-fi-ent", &[b"v3"]);

        let mut bad_ct = ct.clone();
        bad_ct.c.data[0] += Fp::ONE;

        // 1. Single RAM bit-flips across ALL 3 shares of S_L, S_R, s_rej, and MAC matrix
        for target in 0..8 {
            let mut msk_f = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            match target {
                0 => msk_f.s_l[0].data[7] += Fp::ONE,
                1 => msk_f.s_l[1].data[7] += Fp::ONE,
                2 => msk_f.s_l[2].data[7] += Fp::ONE,
                3 => msk_f.s_r[0].data[13] += Fp::ONE,
                4 => msk_f.s_r[1].data[13] += Fp::ONE,
                5 => msk_f.s_r[2].data[13] += Fp::ONE,
                6 => msk_f.s_rej[2][5] ^= 0x01,
                _ => msk_f.mac_a_l.data[0] += Fp::ONE,
            }
            assert_eq!(
                decaps_masked_dfa(&mut msk_f, &ct, &ent),
                Err(FaultError::ShareIntegrityFault),
                "Share/MAC fault {target} must be caught!"
            );
        }

        // 2. Projection glitch caught by Layer 2 3-share Freivalds
        {
            let mut msk_ok = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            assert_eq!(
                decaps_masked_dfa_inner(
                    &mut msk_ok,
                    &ct,
                    &ent,
                    FaultHooks { proj_glitch: true, ..Default::default() }
                ),
                Err(FaultError::ProjectionFault)
            );
        }

        // 3. Exhaustive Single-Stage CFI Skip (stages 1..=5) -> ALL caught with ControlFlowFault!
        for stage in 1..=5u8 {
            let mut msk_ok = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            assert_eq!(
                decaps_masked_dfa_inner(
                    &mut msk_ok,
                    &ct,
                    &ent,
                    FaultHooks { skip_cfi_stage: stage, ..Default::default() }
                ),
                Err(FaultError::ControlFlowFault),
                "Skipping CFI stage {stage} MUST abort with ControlFlowFault!"
            );
        }

        // 4. Exhaustive Double-Fault Campaign (pairs of simultaneous laser/instruction-skip faults!):
        //    Tests EVERY pair among {primary fo1, dup fo1, comp fo1, final_mux skip, CFI skip}:
        //    Even flipping TWO of the three FO check encodings simultaneously is caught by the 3rd
        //    (De Morgan complemented) encoding!
        let double_fault_cases = [
            // Pair 1: primary + dup flipped together -> De Morgan complemented encoding catches it!
            (FaultHooks { fo1_primary_glitch: true, fo1_dup_glitch: true, ..Default::default() }, FaultError::FinalizationFault),
            // Pair 2: primary + comp flipped together -> duplicate OR encoding catches it!
            (FaultHooks { fo1_primary_glitch: true, fo1_comp_glitch: true, ..Default::default() }, FaultError::FinalizationFault),
            // Pair 3: dup + comp flipped together -> primary OR encoding catches it!
            (FaultHooks { fo1_dup_glitch: true, fo1_comp_glitch: true, ..Default::default() }, FaultError::FinalizationFault),
            // Pair 4: primary FO glitch + final mux skip simultaneously
            (FaultHooks { fo1_primary_glitch: true, fo_skip_glitch: true, ..Default::default() }, FaultError::FinalizationFault),
            // Pair 5: CFI stage skip + final mux skip simultaneously -> ControlFlowFault still fires!
            (FaultHooks { skip_cfi_stage: 4, fo_skip_glitch: true, ..Default::default() }, FaultError::ControlFlowFault),
            // Pair 6: CFI stage skip + primary FO glitch simultaneously
            (FaultHooks { skip_cfi_stage: 3, fo1_primary_glitch: true, ..Default::default() }, FaultError::ControlFlowFault),
        ];
        for (idx, (hooks, expected_err)) in double_fault_cases.iter().enumerate() {
            let mut msk_ok = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            assert_eq!(
                decaps_masked_dfa_inner(&mut msk_ok, &bad_ct, &ent, *hooks),
                Err(*expected_err),
                "Double-fault case {idx} MUST abort with {expected_err:?}!"
            );
        }

        // 5. Attack-69 HIT vs MISS identical abort on single-bit fo1 glitch
        let mut xof = Shake256::new();
        xof.update(b"attack69-dfa-regression-3sh");
        let r_hit = params.o - params.kernel_vecs_for_solve();
        let mut u_d = vec![Fp::ZERO; params.n * r_hit];
        let mut v_d = vec![Fp::ZERO; params.n * r_hit];
        xof.squeeze_fp(&mut u_d);
        xof.squeeze_fp(&mut v_d);
        let ct_hit = Ciphertext {
            c: Matrix::from_vec(params.n, r_hit, u_d)
                .mul_rhs_transpose(&Matrix::from_vec(params.n, r_hit, v_d)),
        };
        let mut miss_d = vec![Fp::ZERO; params.n * params.n];
        xof.squeeze_fp(&mut miss_d);
        let ct_miss = Ciphertext {
            c: Matrix::from_vec(params.n, params.n, miss_d),
        };
        for ct_probe in [&ct_hit, &ct_miss] {
            let mut msk_p = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            assert_eq!(
                decaps_masked_dfa_inner(
                    &mut msk_p,
                    ct_probe,
                    &ent,
                    FaultHooks { fo1_primary_glitch: true, ..Default::default() }
                ),
                Err(FaultError::FinalizationFault)
            );
        }

        // 6. Zero-MAC downgrade in serialized MaskedSecretKey rejected on load
        {
            let mut msk_zero = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            msk_zero.mac_a_l.zeroize();
            msk_zero.mac_a_r.zeroize();
            msk_zero.mac_t_l[0].zeroize();
            msk_zero.mac_t_l[1].zeroize();
            msk_zero.mac_t_l[2].zeroize();
            msk_zero.mac_t_r[0].zeroize();
            msk_zero.mac_t_r[1].zeroize();
            msk_zero.mac_t_r[2].zeroize();
            msk_zero.mac_a_commit =
                compute_mac_a_commit(msk_zero.params.id, &msk_zero.pk_hash, &msk_zero.mac_a_l, &msk_zero.mac_a_r);
            let raw = msk_zero.to_bytes();
            assert!(MaskedSecretKey::from_bytes(params, &raw, &[0x33u8; 32]).is_none());
            assert!(MaskedSecretKey::from_bytes_unmasked_check(params, &raw).is_none());
        }
    }

    #[test]
    fn test_share_bytes_and_triple_zero_poison() {
        let mut rng = MaskRng::new(0, &[0x11u8; 32]);
        // Edge bytes plus 4,000 random 3-share triples.
        let edges = [(0u8, 0u8, 0u8), (0xFF, 0, 0), (0xFF, 0xFF, 0), (0xFF, 0xFF, 0xFF), (0x80, 0x01, 0x7E)];
        let mut s0: Vec<Fp> = edges.iter().map(|&(a, _, _)| Fp::new(a)).collect();
        let mut s1: Vec<Fp> = edges.iter().map(|&(_, b, _)| Fp::new(b)).collect();
        let mut s2: Vec<Fp> = edges.iter().map(|&(_, _, c)| Fp::new(c)).collect();
        for _ in 0..4000 {
            s0.push(rng.next_fp());
            s1.push(rng.next_fp());
            s2.push(rng.next_fp());
        }
        let b = shares_to_bytes([&s0[..], &s1[..], &s2[..]], &mut rng);
        for i in 0..s0.len() {
            let expected = (s0[i] + s1[i] + s2[i]).value();
            assert_eq!(b[0][i] ^ b[1][i] ^ b[2][i], expected, "3-share byte conversion mismatch at {i}");
        }
        for chunk in [1usize, 7, 64] {
            let planes = bitslice_shares_x64([&s0[..chunk], &s1[..chunk], &s2[..chunk]], &mut rng);
            for j in 0..chunk {
                let mut v = 0u8;
                for (bit, pl) in planes.iter().enumerate() {
                    v |= ((((pl[0] ^ pl[1] ^ pl[2]) >> j) & 1) as u8) << bit;
                }
                assert_eq!(v, (s0[j] + s1[j] + s2[j]).value(), "bit planes mismatch at {j}");
            }
        }
        for x in 0..=1u8 {
            for _ in 0..64 {
                let m0 = rng.next_fp();
                let m1 = rng.next_fp();
                let b = share_bit([m0, m1, Fp::new(x) + m0 + m1], &mut rng);
                assert!(b.iter().all(|&bi| bi <= 1));
                assert_eq!(b[0] ^ b[1] ^ b[2], x);
            }
        }

        // Triple-encoded zero & poison test on non-multiple-of-64 length (137)
        let len = 137;
        let mut d0 = vec![Fp::ZERO; len];
        let mut d1 = vec![Fp::ZERO; len];
        let mut d2 = vec![Fp::ZERO; len];
        for i in 0..len {
            let m0 = rng.next_fp();
            let m1 = rng.next_fp();
            d0[i] = m0;
            d1[i] = m1;
            d2[i] = -(m0 + m1);
        }
        let zc = zero_and_poison([&d0[..], &d1[..], &d2[..]], len, 0, &mut rng);
        assert_eq!(zc.is_zero[0] ^ zc.is_zero[1] ^ zc.is_zero[2], 1);
        assert_eq!(zc.dup_zero[0] ^ zc.dup_zero[1] ^ zc.dup_zero[2], 1);
        assert_eq!(zc.cmp_zero[0] ^ zc.cmp_zero[1] ^ zc.cmp_zero[2], 1);
        assert_eq!((zc.lanes_a, zc.lanes_b), (len, len));
        for i in 0..32 {
            assert_eq!(zc.poison[0][i] ^ zc.poison[1][i] ^ zc.poison[2][i], 0);
        }

        d2[136] += Fp::new(42);
        let nzc = zero_and_poison([&d0[..], &d1[..], &d2[..]], len, 0, &mut rng);
        assert_eq!(nzc.is_zero[0] ^ nzc.is_zero[1] ^ nzc.is_zero[2], 0);
        assert_eq!(nzc.dup_zero[0] ^ nzc.dup_zero[1] ^ nzc.dup_zero[2], 0);
        assert_eq!(nzc.cmp_zero[0] ^ nzc.cmp_zero[1] ^ nzc.cmp_zero[2], 0);
        // Keyed poison: for d != 0 the poison is NOT the attacker-computable unkeyed fold
        // (which would be 42 at byte 136 & 31 and 0 elsewhere).
        let p: [u8; 32] = core::array::from_fn(|i| nzc.poison[0][i] ^ nzc.poison[1][i] ^ nzc.poison[2][i]);
        let mut unkeyed = [0u8; 32];
        unkeyed[136 & 31] = 42;
        assert_ne!(p, unkeyed);
    }

    /// Regression for the unkeyed-poison cancellation: `d[i] == d[i+32] != 0` made the XOR fold
    /// vanish, so the "infected" value equalled the honest one. The keyed poison must stay
    /// nonzero, and fresh mask randomness must give a different poison each time.
    #[test]
    fn test_keyed_poison_never_cancels_and_is_fresh() {
        let mut rng = MaskRng::new(0, &[0x5Au8; 32]);
        let len = 64;
        let mut d = vec![Fp::ZERO; len];
        d[3] = Fp::new(77);
        d[3 + 32] = Fp::new(77); // unkeyed fold: 77 ^ 77 = 0 at byte 3
        let share = |d: &[Fp], rng: &mut MaskRng| {
            let mut s = [vec![Fp::ZERO; len], vec![Fp::ZERO; len], vec![Fp::ZERO; len]];
            for i in 0..len {
                let m0 = rng.next_fp();
                let m1 = rng.next_fp();
                s[0][i] = m0;
                s[1][i] = m1;
                s[2][i] = d[i] - m0 - m1;
            }
            s
        };
        let mut seen = Vec::new();
        for _ in 0..8 {
            let s = share(&d, &mut rng);
            let zc = zero_and_poison([&s[0][..], &s[1][..], &s[2][..]], len, 0, &mut rng);
            assert_eq!(zc.is_zero[0] ^ zc.is_zero[1] ^ zc.is_zero[2], 0);
            let p: [u8; 32] = core::array::from_fn(|i| zc.poison[0][i] ^ zc.poison[1][i] ^ zc.poison[2][i]);
            assert_ne!(p, [0u8; 32], "keyed poison must not cancel for d != 0");
            assert!(!seen.contains(&p), "keyed poison must be fresh per call");
            seen.push(p);
        }
    }

    /// Regression for the single-fault reject->accept bypass found in the masked-decaps audit:
    /// (a) flipping one share of the accept selector `any_u` used to flip BOTH redundant muxes
    /// (the reject selector was its complement) and return `Ok` with an attacker-predictable key;
    /// (b) aborting the shared zero-check loop left all three encodings agreeing on "zero".
    /// Each single fault must now abort with `FinalizationFault`, for valid, tampered, and
    /// crafted `C' = sum r_i M_i + E2` ciphertexts (E2 low-rank, not derived from r).
    #[test]
    fn test_single_fault_selector_and_loop_abort_bypass_closed() {
        let params = Params::TOY;
        let seed = shake256_96(b"selector-fault-key", &[b"v1"]);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let init_mask = shake256_32(b"selector-fault-init", &[b"v1"]);
        let m = shake256_96(b"selector-fault-msg", &[b"v1"]);
        let (ct, ss_enc) = encaps_deterministic(&pk, &m);
        let ent = shake256_32(b"selector-fault-ent", &[b"v1"]);

        let mut tampered = ct.clone();
        tampered.c.data[0] += Fp::ONE;

        let mut xof = Shake256::new();
        xof.update(b"selector-fault-crafted");
        let mut r = vec![Fp::ZERO; params.k];
        xof.squeeze_fp(&mut r);
        let mut u2 = vec![Fp::ZERO; params.n * params.r_e];
        let mut v2 = vec![Fp::ZERO; params.n * params.r_e];
        xof.squeeze_fp(&mut u2);
        xof.squeeze_fp(&mut v2);
        let e2 = Matrix::from_vec(params.n, params.r_e, u2)
            .mul_rhs_transpose(&Matrix::from_vec(params.n, params.r_e, v2));
        let mut sum = crate::kem::compute_linear_combination(&pk, &r);
        for i in 0..sum.data.len() {
            sum.data[i] += e2.data[i];
        }
        let crafted = Ciphertext { c: sum };

        // Unfaulted: masked == unmasked on all three (valid accepts, the others reject).
        for c in [&ct, &tampered, &crafted] {
            let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            let ss_m = decaps_masked_dfa_inner(&mut msk, c, &ent, FaultHooks::default())
                .expect("no fault injected");
            assert_eq!(ss_m.as_bytes(), decaps(&sk, c).as_bytes());
        }
        assert_eq!(
            decaps(&sk, &ct).as_bytes(),
            ss_enc.as_bytes(),
            "valid ciphertext decapsulates correctly"
        );

        // Loop aborts are caught twice: by the public lane syndrome AND by the CFI tag, which now
        // binds the lane counters; the CFI check reports first.
        let single_faults = [
            ("any_u share flip", FaultHooks { any_glitch: true, ..Default::default() }, FaultError::FinalizationFault),
            ("pass A loop abort", FaultHooks { zero_loop_abort: 1, ..Default::default() }, FaultError::ControlFlowFault),
            ("pass B loop abort", FaultHooks { zero_loop_abort: 2, ..Default::default() }, FaultError::ControlFlowFault),
        ];
        for (name, hooks, expected) in single_faults {
            for (ct_name, c) in [("valid", &ct), ("tampered", &tampered), ("crafted", &crafted)] {
                let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);
                assert_eq!(
                    decaps_masked_dfa_inner(&mut msk, c, &ent, hooks).map(|s| *s.as_bytes()),
                    Err(expected),
                    "single fault `{name}` on {ct_name} ciphertext must be detected"
                );
            }
        }

        // Safe-error probe: a flip of `fo1_cmp` AFTER the triple check must abort whether or not
        // kernel recovery succeeded (crafted: has_kernel = 1; random full-rank C: has_kernel = 0),
        // so the abort reveals nothing about the secret-dependent `has_kernel & rank_ok` bit.
        let mut xof_r = Shake256::new();
        xof_r.update(b"selector-fault-random-ct");
        let mut rnd = vec![Fp::ZERO; params.n * params.n];
        xof_r.squeeze_fp(&mut rnd);
        let random_ct = Ciphertext { c: Matrix::from_vec(params.n, params.n, rnd) };
        // Same for a flip of the reject-path `hkr_b2` copy (previously the abort happened only
        // when `rank_ok & fo1_cmp = 1`, i.e. it revealed whether branch-1 decryption succeeded).
        let probes = [
            ("fo1_cmp post-check flip", FaultHooks { fo1_cmp_post_glitch: true, ..Default::default() }),
            ("hkr_b2 flip", FaultHooks { hkr_b2_glitch: true, ..Default::default() }),
        ];
        for (probe, hooks) in probes {
            for (ct_name, c) in [("valid", &ct), ("crafted", &crafted), ("random", &random_ct), ("tampered", &tampered)] {
                let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);
                assert_eq!(
                    decaps_masked_dfa_inner(&mut msk, c, &ent, hooks).map(|s| *s.as_bytes()),
                    Err(FaultError::FinalizationFault),
                    "{probe} on {ct_name} ciphertext must abort unconditionally"
                );
            }
        }
    }

    /// Regression for the single-fault FO bypass in `verify_one_masked3`: skipping the
    /// `D = U' V'^T - E_hat` share loop used to leave `D` identically zero, so all three FO
    /// encodings, the lane counters, the CFI tag, and both muxes agreed on "accept" and
    /// `decaps_masked_dfa` returned `SHAKE256(H(SS) || pk_hash || r || C')` for a
    /// crafted `C' = sum r_i M_i + E2` (E2 not derived from r): an attacker-verifiable decryption
    /// oracle. `D` now starts at a non-zero sentinel and its loop count is bound into the lane
    /// syndrome and the CFI tag, so the fault must abort.
    #[test]
    fn test_dsh_loop_abort_single_fault_detected() {
        let params = Params::TOY;
        let seed = shake256_96(b"dsh-fault-key", &[b"v1"]);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let pk_hash = sk.pk_hash;
        let init_mask = shake256_32(b"dsh-fault-init", &[b"v1"]);
        let (ct, _) = encaps_deterministic(&pk, &shake256_96(b"dsh-fault-msg", &[b"v1"]));
        let ent = shake256_32(b"dsh-fault-ent", &[b"v1"]);

        let mut xof = Shake256::new();
        xof.update(b"dsh-fault-crafted");
        let mut r = vec![Fp::ZERO; params.k];
        xof.squeeze_fp(&mut r);
        let mut u2 = vec![Fp::ZERO; params.n * params.r_e];
        let mut v2 = vec![Fp::ZERO; params.n * params.r_e];
        xof.squeeze_fp(&mut u2);
        xof.squeeze_fp(&mut v2);
        let e2 = Matrix::from_vec(params.n, params.r_e, u2)
            .mul_rhs_transpose(&Matrix::from_vec(params.n, params.r_e, v2));
        let mut sum = crate::kem::compute_linear_combination(&pk, &r);
        for i in 0..sum.data.len() {
            sum.data[i] += e2.data[i];
        }
        let crafted = Ciphertext { c: sum };
        let r_bytes: Vec<u8> = r.iter().map(|x| x.value()).collect();
        let attacker_ss = domain::shake256_32(domain::SS, params.id, &[&pk_hash, &r_bytes, &crafted.c.to_bytes()],
        );
        // Unfaulted, the crafted ciphertext is rejected (implicit rejection, not the r-key).
        assert_ne!(decaps(&sk, &crafted).as_bytes(), &attacker_ss);

        let hooks = FaultHooks { dsh_loop_abort: true, ..Default::default() };
        let mut tampered = ct.clone();
        tampered.c.data[0] += Fp::ONE;
        for (ct_name, c) in [("valid", &ct), ("tampered", &tampered), ("crafted", &crafted)] {
            let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            let out = decaps_masked_dfa_inner(&mut msk, c, &ent, hooks).map(|s| *s.as_bytes());
            assert_ne!(out, Ok(attacker_ss), "d_sh loop abort leaked the r-key on {ct_name}");
            assert_eq!(
                out,
                Err(FaultError::ControlFlowFault),
                "d_sh loop abort on {ct_name} ciphertext must be detected"
            );
        }
    }

    /// Reusing the same `fresh_entropy` must not repeat the mask stream: the per-key counter
    /// advances on every call and is mixed into the per-call seed; results stay correct.
    #[test]
    fn test_each_branch_decrypts_alone() {
        // Dual-branch redundancy hides a broken branch (the other one still decrypts), so check
        // each branch's projection / blinded solve / unblinding pipeline on its own.
        for params in [Params::TOY, Params::BIVINE_128] {
            let (pk, sk) = keygen_deterministic(params, &[0x3A; KEYGEN_SEED_BYTES]);
            for i in 0..3u8 {
                let (ct, ss) = encaps_deterministic(&pk, &[0x40 + i; ENCAPS_SEED_BYTES]);
                for branch in [1u8, 2] {
                    let mut msk = MaskedSecretKey::from_secret_key(&sk, &[0x51 + i; 32]);
                    let out = decaps_masked_dfa_inner(
                        &mut msk,
                        &ct,
                        &[0x62 + i; 32],
                        FaultHooks { disable_branch: branch, ..Default::default() },
                    )
                    .map(|s| *s.as_bytes());
                    assert_eq!(
                        out,
                        Ok(*ss.as_bytes()),
                        "{}: decaps with branch {branch} disabled must succeed via the other",
                        params.name
                    );
                }
            }
        }
    }

    #[test]
    fn test_right_blinding_hides_rank_deficient_rowspace() {
        // A rank-1 projected system `ap` (every row a multiple of a fixed secret direction `u`)
        // must, after `ap * B0 * B1`, keep rank 1 (so the solve's rank decision is unchanged) but
        // point in a fresh direction each call, unrelated to `u`.
        let (m, k) = (12usize, 8usize);
        let u: Vec<Fp> = (0..k).map(|j| Fp::new(j as u8 + 3)).collect();
        let mut ap = Matrix::zeros(m, k);
        for r in 0..m {
            for c in 0..k {
                ap.data[r * k + c] = Fp::new((r as u8 % 7) + 1) * u[c];
            }
        }
        let proportional = |a: &[Fp], b: &[Fp]| {
            (0..k).all(|i| (0..k).all(|j| a[i] * b[j] == a[j] * b[i]))
        };
        let mut dirs: Vec<Vec<Fp>> = Vec::new();
        for call in 0..6u8 {
            let mut rng = MaskRng::new(1, &[call; 32]);
            let b0 = sample_gl(k, &mut rng);
            let b1 = sample_gl(k, &mut rng);
            assert_eq!(b0.rank(), k);
            assert_eq!(b1.rank(), k);
            let blinded = ap.mul(&b0).mul(&b1);
            assert_eq!(blinded.rank(), 1, "blinding must preserve rank");
            let dir = blinded.row(0).to_vec();
            assert!(!proportional(&dir, &u), "blinded row space must not reveal u");
            assert!(dirs.iter().all(|d| !proportional(d, &dir)), "directions must be fresh");
            // Unblinding inverts the blinding on any solution: ap' y = b  =>  r = B0 (B1 y).
            let y: Vec<Fp> = (0..k).map(|j| Fp::new((j as u8).wrapping_mul(5).wrapping_add(call))).collect();
            let r = mat_vec(&b0, &mat_vec(&b1, &y));
            assert_eq!(mat_vec(&blinded, &y), mat_vec(&ap, &r));
            dirs.push(dir);
        }
    }

    #[test]
    fn test_call_counter_persists_across_reload_and_never_rolls_back() {
        let params = Params::TOY;
        let (pk, sk) = keygen_deterministic(params, &[0x7A; KEYGEN_SEED_BYTES]);
        let (ct, ss) = encaps_deterministic(&pk, &[0x7B; ENCAPS_SEED_BYTES]);
        let mut msk = MaskedSecretKey::from_secret_key(&sk, &[0x7C; 32]);
        for _ in 0..3 {
            assert_eq!(decaps_masked(&mut msk, &ct, &[0x7D; 32]).as_bytes(), ss.as_bytes());
        }
        let saved = msk.call_counter();
        assert_eq!(saved, 3);
        let bytes = msk.to_bytes();
        let mut reloaded = MaskedSecretKey::from_bytes(params, &bytes, &[0x7E; 32]).unwrap();
        assert_eq!(reloaded.call_counter(), 0, "counter is not serialized");
        reloaded.advance_call_counter(saved);
        assert_eq!(reloaded.call_counter(), saved);
        reloaded.advance_call_counter(1);
        assert_eq!(reloaded.call_counter(), saved, "advance must never lower the counter");
        // The next call uses a counter value never used before the reload.
        assert_eq!(decaps_masked(&mut reloaded, &ct, &[0x7D; 32]).as_bytes(), ss.as_bytes());
        assert_eq!(reloaded.call_counter(), saved + 1);
        let mut emsk = ExpandedMaskedSecretKey::from_masked_secret_key(reloaded);
        emsk.advance_call_counter(100);
        assert_eq!(emsk.call_counter(), 100);
    }

    #[test]
    fn test_entropy_reuse_is_separated_by_call_counter() {
        let params = Params::TOY;
        let seed = shake256_96(b"counter-key", &[b"v1"]);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let mut msk = MaskedSecretKey::from_secret_key(&sk, &[0x42u8; 32]);
        let (ct, ss_enc) = encaps_deterministic(&pk, &shake256_96(b"counter-msg", &[b"v1"]));
        let reused = [0u8; 32];
        let mut seeds = Vec::new();
        for i in 0..4u64 {
            assert_eq!(msk.call_counter, i);
            seeds.push(domain::shake256_32(domain::MASK_CALL_SEED, params.id, &[&i.to_le_bytes(), &reused],
            ));
            assert_eq!(decaps_masked_dfa(&mut msk, &ct, &reused).unwrap(), ss_enc);
        }
        assert_eq!(msk.call_counter, 4);
        for a in 0..seeds.len() {
            for b in (a + 1)..seeds.len() {
                assert_ne!(seeds[a], seeds[b]);
            }
        }
    }

    /// The masked inverse and nonzero indicator over all 256 inputs, with random sharings.
    #[test]
    fn test_oblivious_shuffle_permutes_and_inverts() {
        let mut rng = MaskRng::new(0, &[0x31u8; 32]);
        for len in [1usize, 2, 3, 4, 5, 20, 101, 128, 202] {
            let sh = rng.oblivious_shuffle(len);
            let mut seen = vec![false; len];
            for &x in &sh.perm {
                assert!(x < len && !seen[x], "len {len}: not a permutation");
                seen[x] = true;
            }
            // apply: block p of the result is block perm[p] of the input; unapply inverts it.
            let block = 3;
            let orig: Vec<Fp> = (0..len * block).map(|i| Fp::new((i * 7 + 1) as u8)).collect();
            let mut d = orig.clone();
            sh.apply(&mut d, block);
            for p in 0..len {
                assert_eq!(&d[p * block..(p + 1) * block], &orig[sh.perm[p] * block..(sh.perm[p] + 1) * block]);
            }
            sh.unapply(&mut d, block);
            assert_eq!(d, orig);
        }
        // Uniformity over the 24 permutations of 4 elements (chi-square, 23 dof; deterministic seed).
        let mut counts = std::collections::HashMap::new();
        let trials = 24_000;
        for _ in 0..trials {
            *counts.entry(rng.oblivious_shuffle(4).perm.clone()).or_insert(0usize) += 1;
        }
        assert_eq!(counts.len(), 24);
        let e = trials as f64 / 24.0;
        let chi2: f64 = counts.values().map(|&c| (c as f64 - e).powi(2) / e).sum();
        assert!(chi2 < 60.0, "chi2 = {chi2}");
    }

    #[test]
    fn test_masked_streaming_and_expanded_match_plain_decaps() {
        for params in [Params::TOY, Params::BIVINE_128] {
            let (pk, sk) = keygen_deterministic(params, &[0x42u8; 96]);
            let (ct, ss) = crate::kem::encaps_deterministic(&pk, &[0x17u8; 96]);
            let mut bad = ct.clone();
            bad.c.data[5] += Fp::ONE;
            let ss_bad = crate::kem::decaps(&sk, &bad);
            let mut msk = MaskedSecretKey::from_secret_key(&sk, &[3u8; 32]);
            let mut emsk = ExpandedMaskedSecretKey::from_masked_secret_key(MaskedSecretKey::from_secret_key(&sk, &[4u8; 32]));
            for (i, e) in [[9u8; 32], [10u8; 32]].iter().enumerate() {
                assert_eq!(decaps_masked_dfa(&mut msk, &ct, e).unwrap(), ss, "streaming valid {i}");
                assert_eq!(decaps_masked_dfa(&mut msk, &bad, e).unwrap(), ss_bad, "streaming tampered {i}");
                assert_eq!(decaps_masked_expanded_dfa(&mut emsk, &ct, e).unwrap(), ss, "expanded valid {i}");
                assert_eq!(decaps_masked_expanded_dfa(&mut emsk, &bad, e).unwrap(), ss_bad, "expanded tampered {i}");
            }
        }
    }

    #[test]
    fn test_ct_full_row_rank_matches_rank() {
        let mut rng = MaskRng::new(0, &[0x5Au8; 32]);
        for trial in 0..400 {
            let (r, c) = (1 + trial % 5, 5 + trial % 9);
            let mut m = Matrix::zeros(r, c);
            for x in m.data.iter_mut() {
                *x = rng.next_fp();
            }
            // Force rank deficiency in a third of the trials: copy or zero a row.
            if trial % 3 == 0 && r > 1 {
                let (src, dst) = (trial % r, (trial + 1) % r);
                for j in 0..c {
                    let val = if trial % 2 == 0 { m.data[src * c + j] } else { Fp::ZERO };
                    m.data[dst * c + j] = val;
                }
            }
            let want = if m.rank() == r { 0xFF } else { 0x00 };
            assert_eq!(ct_full_row_rank(&m), want, "trial {trial} ({r} x {c})");
        }
    }

    #[test]
    fn test_isw_inv_and_nz3_exhaustive() {
        let mut rng = MaskRng::new(0, &[0x22u8; 32]);
        for x in 0..=255u8 {
            let m0 = rng.next_fp();
            let m1 = rng.next_fp();
            let (inv, nz) = isw_inv_and_nz([m0, m1, Fp::new(x) + m0 + m1], &mut rng);
            assert_eq!(inv[0] + inv[1] + inv[2], Fp::new(x).inv(), "inverse of {x}");
            assert_eq!((nz[0] + nz[1] + nz[2]).value(), (x != 0) as u8, "nonzero indicator of {x}");
        }
    }

    #[test]
    fn test_masked_shake256_3share_matches_fips202() {
        let mut rng = MaskRng::new(0, &[0x33u8; 32]);
        let pub_prefix = b"BiVine3/E-3SHARE-DOMAIN";
        let secret: Vec<u8> = (0..211u16).map(|i| (i * 7) as u8).collect();
        let pub_suffix: Vec<u8> = (0..300u16).map(|i| ((i * 37) & 0xFF) as u8).collect();

        let mut s0 = vec![0u8; secret.len()];
        let mut s1 = vec![0u8; secret.len()];
        let mut s2 = vec![0u8; secret.len()];
        for i in 0..secret.len() {
            let m1 = (rng.next_u64() & 0xFF) as u8;
            let m2 = (rng.next_u64() & 0xFF) as u8;
            s0[i] = secret[i] ^ m1 ^ m2;
            s1[i] = m1;
            s2[i] = m2;
        }

        let mut ref_xof = Shake256::new();
        ref_xof.update(pub_prefix);
        ref_xof.update(&secret);
        ref_xof.update(&pub_suffix);

        let mut m_xof = MaskedShake256::<3>::new(&mut rng);
        m_xof.update_public(pub_prefix, &mut rng);
        m_xof.update_masked([&s0[..], &s1[..], &s2[..]], &mut rng);
        m_xof.update_public(&pub_suffix, &mut rng);

        let mut r_bytes = [0u8; 300];
        let mut mb0 = [0u8; 300];
        let mut mb1 = [0u8; 300];
        let mut mb2 = [0u8; 300];
        ref_xof.squeeze(&mut r_bytes);
        m_xof.squeeze([&mut mb0[..], &mut mb1[..], &mut mb2[..]], &mut rng);
        for i in 0..300 {
            assert_eq!(mb0[i] ^ mb1[i] ^ mb2[i], r_bytes[i]);
        }

        let mut r_fp = vec![Fp::ZERO; 24];
        let mut m: [Vec<Fp>; 3] = zeros_sh(24);
        ref_xof.squeeze_fp(&mut r_fp);
        m_xof.squeeze_fp_secret_masked(&mut m, &mut rng);
        for i in 0..24 {
            assert_eq!(m[0][i] + m[1][i] + m[2][i], r_fp[i]);
        }
    }

    #[test]
    fn test_ct_solve_masked_rhs_3share_hides_inconsistency() {
        let mut rng = MaskRng::new(0, &[0x44u8; 32]);
        let m = 28;
        let k = 12;
        let mut a_data = vec![Fp::ZERO; m * k];
        rng.fill_fp(&mut a_data);
        let a = Matrix::from_vec(m, k, a_data);
        let mut x_true = vec![Fp::ZERO; k];
        rng.fill_fp(&mut x_true);

        let mut b0 = vec![Fp::ZERO; m];
        let mut b1 = vec![Fp::ZERO; m];
        let mut b2 = vec![Fp::ZERO; m];
        for r in 0..m {
            let b = dot_fp(a.row(r), &x_true);
            let g0 = rng.next_fp();
            let g1 = rng.next_fp();
            b0[r] = g0;
            b1[r] = g1;
            b2[r] = b - g0 - g1;
        }
        let (x_sh, rank_ok) = Matrix::ct_solve_masked_rhs_3share(&a, &b0, &b1, &b2);
        assert_eq!(rank_ok, 0xFF);
        for i in 0..k {
            assert_eq!(x_sh[0][i] + x_sh[1][i] + x_sh[2][i], x_true[i]);
        }
        b2[m - 1] += Fp::ONE;
        let (_ix, rank_ok_incons) = Matrix::ct_solve_masked_rhs_3share(&a, &b0, &b1, &b2);
        assert_eq!(rank_ok_incons, 0xFF);
    }

    #[test]
    fn test_attack41_chosen_ct_3share_and_expanded_exactness() {
        let params = Params::TOY;
        let seed = shake256_96(b"attack41-3sh-key", &[b"v3"]);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let init_mask = shake256_32(b"attack41-3sh-init", &[b"v3"]);
        let mut msk = MaskedSecretKey::from_secret_key(&sk, &init_mask);
        let mut emsk = ExpandedMaskedSecretKey::from_masked_secret_key(
            MaskedSecretKey::from_secret_key(&sk, &init_mask),
        );

        let msg = shake256_96(b"attack41-3sh-msg", &[b"v3"]);
        let (ct, ss_enc) = encaps_deterministic(&pk, &msg);
        let ent = shake256_32(b"attack41-3sh-ent", &[b"v3"]);
        let ss_exp = decaps_masked_expanded_dfa(&mut emsk, &ct, &ent).expect("valid CT");
        assert_eq!(ss_exp, ss_enc);
        assert_eq!(ss_exp, decaps(&sk, &ct));

        let mut xof = Shake256::new();
        xof.update(b"attack41-3sh-probe");
        let r_hit = params.o - params.kernel_vecs_for_solve();
        let mut u_d = vec![Fp::ZERO; params.n * r_hit];
        let mut v_d = vec![Fp::ZERO; params.n * r_hit];
        xof.squeeze_fp(&mut u_d);
        xof.squeeze_fp(&mut v_d);
        let ct_hit = Ciphertext {
            c: Matrix::from_vec(params.n, r_hit, u_d)
                .mul_rhs_transpose(&Matrix::from_vec(params.n, r_hit, v_d)),
        };
        let mut miss_d = vec![Fp::ZERO; params.n * params.n];
        xof.squeeze_fp(&mut miss_d);
        let ct_miss = Ciphertext {
            c: Matrix::from_vec(params.n, params.n, miss_d),
        };
        let ent_h = shake256_32(b"attack41-3sh-h", &[b"v3"]);
        let ent_m = shake256_32(b"attack41-3sh-m", &[b"v3"]);
        assert_eq!(decaps_masked_dfa(&mut msk, &ct_hit, &ent_h).expect("HIT"), decaps(&sk, &ct_hit));
        assert_eq!(decaps_masked_dfa(&mut msk, &ct_miss, &ent_m).expect("MISS"), decaps(&sk, &ct_miss));
    }

    #[test]
    fn test_from_bytes_masked_roundtrip_and_tamper_rejection() {
        let params = Params::TOY;
        let seed = shake256_96(b"from-bytes-masked-seed", &[b"v1"]);
        let (pk, sk) = keygen_deterministic(params, &seed);
        let init = shake256_32(b"from-bytes-masked-init", &[b"v1"]);
        let msk = MaskedSecretKey::from_secret_key(&sk, &init);
        let raw = msk.to_bytes();

        let load_ent = shake256_32(b"from-bytes-masked-load", &[b"v1"]);
        let mut loaded = MaskedSecretKey::from_bytes(params, &raw, &load_ent)
            .expect("valid 3-share masked key must deserialize via DPA-safe loader");

        let msg = shake256_96(b"from-bytes-masked-msg", &[b"v1"]);
        let (ct, ss_enc) = encaps_deterministic(&pk, &msg);
        let dec_ent = shake256_32(b"from-bytes-masked-dec", &[b"v1"]);
        assert_eq!(decaps_masked_dfa(&mut loaded, &ct, &dec_ent).unwrap(), ss_enc);

        // Corrupt a byte inside s_rej2 -> DPA-safe loader MUST reject!
        let mut bad = raw.as_slice().to_vec();
        let s_rej2_off = 1 + 6 * params.v() * params.o + 2 * REJ_SEED_BYTES;
        bad[s_rej2_off] ^= 0x01;
        assert!(MaskedSecretKey::from_bytes(params, &bad, &load_ent).is_none());

        // Forged MaskedSecretKey with self-consistent internal MACs for mismatched (S_L', S_R')
        // against `pk` -> BOTH DPA-safe and unmasked loaders MUST reject via trapdoor check!
        let seed2 = shake256_96(b"from-bytes-masked-seed", &[b"v2"]);
        let (_pk2, mut sk_mismatch) = keygen_deterministic(params, &seed2);
        sk_mismatch.pk = pk.clone();
        sk_mismatch.pk_hash = pk.hash();
        let forged_msk = MaskedSecretKey::from_secret_key(&sk_mismatch, &init);
        assert_eq!(forged_msk.verify_share_mac_ct(), 0, "internal share-MAC alone would pass");
        let forged_raw = forged_msk.to_bytes();
        assert!(
            MaskedSecretKey::from_bytes(params, &forged_raw, &load_ent).is_none(),
            "DPA-safe from_bytes must reject forged MaskedSecretKey failing O_L^T M_i O_R == 0"
        );
        assert!(
            MaskedSecretKey::from_bytes_unmasked_check(params, &forged_raw).is_none(),
            "unmasked from_bytes must reject forged MaskedSecretKey failing O_L^T M_i O_R == 0"
        );
    }

    #[test]
    fn test_share_count_helpers() {
        // Pair indices enumerate i < j lexicographically, symmetric in (i, j).
        let mut k = 0;
        for i in 0..5 {
            for j in i + 1..5 {
                assert_eq!(pair_index::<5>(i, j), k);
                assert_eq!(pair_index::<5>(j, i), k);
                k += 1;
            }
        }
        assert_eq!(k, pair_count::<5>());
        // For 3 shares the refresh order is the one of the hand-written 3-share gadgets.
        let ord3: Vec<Vec<usize>> = (0..3).map(|i| refresh_order::<3>(i).collect()).collect();
        assert_eq!(ord3, [vec![1, 2], vec![2, 0], vec![0, 1]]);
        // Every share adds each of its pair masks once, and the first masks are all different.
        for i in 0..5 {
            let mut o: Vec<usize> = refresh_order::<5>(i).collect();
            assert_eq!(o[0], (i + 1) % 5);
            assert!(o[1..].windows(2).all(|w| w[0] < w[1]), "the other partners in increasing order");
            o.sort();
            assert_eq!(o, (0..5).filter(|&j| j != i).collect::<Vec<_>>());
        }
    }

    #[test]
    fn test_gadgets_5share_functional() {
        let mut rng = MaskRng::new(0, &[0x55u8; 32]);
        let share5 = |x: Fp, rng: &mut MaskRng| -> [Fp; 5] { isw_refresh_fp(lift_fp::<5>(x), rng) };
        for x in 0..=255u8 {
            let a = share5(Fp::new(x), &mut rng);
            assert_eq!(recombine_fp(a), Fp::new(x));
            let (inv, nz) = isw_inv_and_nz(a, &mut rng);
            assert_eq!(recombine_fp(inv), if x == 0 { Fp::ZERO } else { Fp::new(x).inv() });
            assert_eq!(recombine_fp(nz), if x == 0 { Fp::ZERO } else { Fp::ONE });
            let y = Fp::new(x.wrapping_mul(37).wrapping_add(11));
            let b = share5(y, &mut rng);
            assert_eq!(recombine_fp(isw_mul_ref(a, b, &mut rng)), Fp::new(x) * y);
            assert_eq!(recombine_fp(isw_mul_ref(a, a, &mut rng)), Fp::new(x) * Fp::new(x));
        }
        let xor5 = |a: [u64; 5]| a.iter().fold(0u64, |acc, &v| acc ^ v);
        for t in 0..64u64 {
            let (x, y) = (t.wrapping_mul(0x9E37_79B9_7F4A_7C15), !t.rotate_left(17));
            let mut a = [0u64; 5];
            a[0] = x;
            let a = sec_refresh_u64(a, &mut rng);
            let mut b = [0u64; 5];
            b[0] = y;
            let b = sec_refresh_u64(b, &mut rng);
            assert_eq!(xor5(a), x);
            assert_eq!(xor5(sec_and_u64(a, b, &mut rng)), x & y);
            assert_eq!(xor5(sec_or_u64(a, b, &mut rng)), x | y);
            assert_eq!(xor5(sec_not_u64(a)), !x);
            let sel = sec_refresh_u64([u64::MAX, 0, 0, 0, 0], &mut rng);
            assert_eq!(xor5(sec_mux_u64(sel, a, b, &mut rng)), x);
        }
        // Dot product, bit-slicing, byte conversion and the zero check.
        let len = 40;
        let plain: Vec<Fp> = (0..len).map(|i| Fp::new((i * 29 + 7) as u8)).collect();
        let other: Vec<Fp> = (0..len).map(|i| Fp::new((i * 13 + 1) as u8)).collect();
        let mut sa: [Vec<Fp>; 5] = zeros_sh(len);
        let mut sb: [Vec<Fp>; 5] = zeros_sh(len);
        for i in 0..len {
            put_fp(&mut sa, i, share5(plain[i], &mut rng));
            put_fp(&mut sb, i, share5(other[i], &mut rng));
        }
        let mut tmp: [Vec<Fp>; 5] = zeros_sh(len);
        let want = plain.iter().zip(&other).fold(Fp::ZERO, |acc, (&p, &q)| acc + p * q);
        assert_eq!(recombine_fp(isw_dot_ref(slices(&sa), slices(&sb), &mut tmp, &mut rng)), want);
        let planes = bitslice_shares_x64(slices(&sa), &mut rng);
        for j in 0..len {
            let mut v = 0u8;
            for (b, p) in planes.iter().enumerate() {
                v |= ((p.iter().fold(0u64, |acc, &w| acc ^ w) >> j) & 1) as u8 * (1 << b);
            }
            assert_eq!(v, plain[j].value());
        }
        let bytes = shares_to_bytes(slices(&sa), &mut rng);
        for i in 0..len {
            assert_eq!(bytes.iter().fold(0u8, |acc, b| acc ^ b[i]), plain[i].value());
        }
        let zeros: [Vec<Fp>; 5] = core::array::from_fn(|s| {
            (0..len).map(|i| if s == 4 { -(0..4).fold(Fp::ZERO, |acc, t| acc + sa[t][i]) } else { sa[s][i] }).collect()
        });
        let zc = zero_and_poison(slices(&zeros), len, 0, &mut rng);
        let bit = |x: [u8; 5]| x.iter().fold(0u8, |acc, &v| acc ^ v) & 1;
        assert_eq!((bit(zc.is_zero), bit(zc.dup_zero), bit(zc.cmp_zero)), (1, 1, 1));
        let zc = zero_and_poison(slices(&sa), len, 0, &mut rng);
        assert_eq!((bit(zc.is_zero), bit(zc.dup_zero), bit(zc.cmp_zero)), (0, 0, 0));
        // Masked SHAKE256 on 5 shares matches FIPS 202.
        let msg: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
        let mut sh: [Vec<u8>; 5] = core::array::from_fn(|_| vec![0u8; msg.len()]);
        for i in 0..msg.len() {
            let mut acc = msg[i];
            for s in 0..4 {
                sh[s][i] = (rng.next_u64() & 0xFF) as u8;
                acc ^= sh[s][i];
            }
            sh[4][i] = acc;
        }
        let mut m_xof = MaskedShake256::<5>::new(&mut rng);
        m_xof.update_public(b"prefix", &mut rng);
        m_xof.update_masked(core::array::from_fn(|s| &sh[s][..]), &mut rng);
        let out = m_xof.squeeze_32(&mut rng);
        let want = shake256_32(b"prefix", &[&msg]);
        for i in 0..32 {
            assert_eq!(out.iter().fold(0u8, |acc, o| acc ^ o[i]), want[i]);
        }
    }

    #[test]
    fn test_masked_decaps_5share_end_to_end() {
        for &params in &[Params::TOY, Params::BIVINE_128] {
            let seed = shake256_96(b"masked5-test-key", &[&[params.id]]);
            let (pk, sk) = keygen_deterministic(params, &seed);
            let init_mask = shake256_32(b"masked5-init", &[&[params.id]]);
            let mut msk = MaskedSecretKey5::from_secret_key(&sk, &init_mask);
            assert_eq!(msk.verify_share_mac_ct(), 0);
            // The 5-share key does not reuse the 3-share mask stream.
            let msk3 = MaskedSecretKey::from_secret_key(&sk, &init_mask);
            assert_ne!(msk.s_l[0].data, msk3.s_l[0].data);

            let m = shake256_96(b"masked5-msg", &[&[params.id]]);
            let (ct, ss_enc) = encaps_deterministic(&pk, &m);
            let prev: Vec<Vec<Fp>> = msk.s_l.iter().map(|x| x.data.clone()).collect();
            let ss = decaps_masked_dfa(&mut msk, &ct, &shake256_32(b"ent5-1", &[&[params.id]])).expect("unfaulted");
            assert_eq!(ss, ss_enc);
            for s in 0..5 {
                assert_ne!(msk.s_l[s].data, prev[s], "share {s} refreshed");
            }
            assert_eq!(msk.verify_share_mac_ct(), 0);

            let mut bad_ct = ct.clone();
            bad_ct.c.data[0] += Fp::ONE;
            let ss_bad = decaps_masked_dfa(&mut msk, &bad_ct, &shake256_32(b"ent5-2", &[&[params.id]])).expect("implicit rej");
            assert_eq!(ss_bad, decaps(&sk, &bad_ct));

            // Serialization round trip and rejection of a key with the wrong share count.
            let raw = msk.to_bytes();
            assert_eq!(raw.as_slice().len(), MaskedSecretKey5::serialized_len(&params));
            assert_eq!(MaskedSecretKey::serialized_len(&params), params.masked_sk_bytes());
            let load_ent = shake256_32(b"load5", &[&[params.id]]);
            let mut loaded = MaskedSecretKey5::from_bytes(params, &raw, &load_ent).expect("5-share roundtrip");
            assert!(MaskedSecretKey::from_bytes(params, &raw, &load_ent).is_none());
            let mut emsk = ExpandedMaskedSecretKey5::from_masked_secret_key(
                MaskedSecretKey5::from_bytes_unmasked_check(params, &raw).expect("unmasked check"),
            );
            assert_eq!(decaps_masked(&mut loaded, &ct, &[0x31u8; 32]), ss_enc);
            assert_eq!(decaps_masked_expanded(&mut emsk, &ct, &[0x32u8; 32]), ss_enc);
            if params.id == Params::TOY.id {
                // A corrupted byte of the last s_rej share is rejected by the masked loader.
                let mut bad = raw.as_slice().to_vec();
                bad[1 + 10 * params.v() * params.o + 4 * REJ_SEED_BYTES] ^= 1;
                assert!(MaskedSecretKey5::from_bytes(params, &bad, &load_ent).is_none());
            }
        }
    }

    #[test]
    fn test_masked_5share_fault_detection() {
        let params = Params::TOY;
        let (pk, sk) = keygen_deterministic(params, &shake256_96(b"fi5-key", &[]));
        let init = shake256_32(b"fi5-init", &[]);
        let (ct, _) = encaps_deterministic(&pk, &shake256_96(b"fi5-msg", &[]));
        let ent = shake256_32(b"fi5-ent", &[]);
        for s in 0..5 {
            let mut m = MaskedSecretKey5::from_secret_key(&sk, &init);
            m.s_r[s].data[3] += Fp::ONE;
            assert_eq!(decaps_masked_dfa(&mut m, &ct, &ent), Err(FaultError::ShareIntegrityFault), "share {s}");
            let mut m = MaskedSecretKey5::from_secret_key(&sk, &init);
            m.s_rej[s][1] ^= 0x10;
            assert_eq!(decaps_masked_dfa(&mut m, &ct, &ent), Err(FaultError::ShareIntegrityFault), "s_rej share {s}");
        }
        let mut bad_ct = ct.clone();
        bad_ct.c.data[0] += Fp::ONE;
        let run_on = |c: &Ciphertext, hooks: FaultHooks| {
            let mut m = MaskedSecretKey5::from_secret_key(&sk, &init);
            decaps_masked_dfa_inner(&mut m, c, &ent, hooks)
        };
        let run = |hooks: FaultHooks| run_on(&ct, hooks);
        assert_eq!(run(FaultHooks { proj_glitch: true, ..Default::default() }), Err(FaultError::ProjectionFault));
        for stage in 1..=5u8 {
            assert_eq!(run(FaultHooks { skip_cfi_stage: stage, ..Default::default() }), Err(FaultError::ControlFlowFault));
        }
        for hooks in [
            FaultHooks { fo1_primary_glitch: true, ..Default::default() },
            FaultHooks { fo1_dup_glitch: true, ..Default::default() },
            FaultHooks { fo1_comp_glitch: true, ..Default::default() },
            FaultHooks { any_glitch: true, ..Default::default() },
            FaultHooks { zero_loop_abort: 1, ..Default::default() },
            FaultHooks { zero_loop_abort: 2, ..Default::default() },
            FaultHooks { dsh_loop_abort: true, ..Default::default() },
            FaultHooks { hkr_b2_glitch: true, ..Default::default() },
        ] {
            assert!(run(hooks).is_err(), "single fault must be detected with 5 shares");
            assert!(run_on(&bad_ct, hooks).is_err(), "single fault must be detected with 5 shares");
        }
        // Forcing the accept selector only matters when the ciphertext is rejected.
        assert_eq!(
            run_on(&bad_ct, FaultHooks { fo_skip_glitch: true, ..Default::default() }),
            Err(FaultError::FinalizationFault)
        );
        for b in [1u8, 2] {
            let ss = run(FaultHooks { disable_branch: b, ..Default::default() }).expect("one branch decrypts alone");
            assert_eq!(ss, decaps(&sk, &ct));
        }
    }

    // ============================================================================================
    // Probing-model leakage tests on recorded gadget wires
    // ============================================================================================

    /// Test-only wire recorder behind the `#[cfg(test)]` probe hooks of `isw_refresh_fp`,
    /// `isw_mul_ref`, `isw_pow2k`, `isw_inv_and_nz`, `sec_refresh_u64`, `sec_and_u64`,
    /// `sec_not_u64`, `sec_or_u64` and the OR/AND fold of `zero_and_poison3`. Outside
    /// `cfg(test)` the hooks do not exist, so release code generation is unchanged.
    ///
    /// Each gadget call opens a [`Scope`] (nested gadget calls are nested scopes) and records its
    /// wires once, just before it returns: input shares, masks, every partial product, every
    /// partial sum in the order the gadget evaluates it, and output shares. The partial products
    /// and sums are recomputed from the gadget's own operands and masks, and every record checks
    /// that they add up to the outputs the gadget computed, so a probe cannot drift from its
    /// gadget unnoticed. When a scope closes it appends one [`Frame`] (children before their
    /// parent) at its nesting depth: a gadget invocation is its frame plus the deeper frames just
    /// before it.
    ///
    /// Recording is per thread and off by default; a hook then costs two thread-local reads.
    pub(super) mod probe {
        extern crate std;

        use alloc::vec::Vec;
        use core::cell::{Cell, RefCell};

        use crate::field::Fp;

        /// What the recorder keeps.
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        pub(crate) enum Capture {
            Off,
            /// Every gadget call.
            All,
            /// Only the scopes of this kind and the gadget calls inside them.
            Within(&'static str),
        }

        /// The wires of one gadget call: `Rec::vals[start..start + names.len()]`.
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct Frame {
            pub(crate) kind: &'static str,
            /// Public parameter of the call (the shift of a fold step), 0 otherwise.
            pub(crate) tag: u64,
            pub(crate) depth: usize,
            /// 8 for `Fp` wires, 64 for `u64` wires.
            pub(crate) width: u32,
            pub(crate) names: &'static [&'static str],
            pub(crate) start: usize,
        }

        pub(crate) struct Rec {
            pub(crate) frames: Vec<Frame>,
            pub(crate) vals: Vec<u64>,
            open: Vec<(Frame, bool)>,
            within: usize,
        }

        std::thread_local! {
            static CAPTURE: Cell<Capture> = const { Cell::new(Capture::Off) };
            static REC: RefCell<Rec> = const {
                RefCell::new(Rec { frames: Vec::new(), vals: Vec::new(), open: Vec::new(), within: 0 })
            };
        }

        fn capture() -> Capture {
            CAPTURE.with(Cell::get)
        }

        /// Clears the record and starts recording on this thread.
        pub(crate) fn start(c: Capture) {
            REC.with(|r| {
                let mut r = r.borrow_mut();
                r.frames.clear();
                r.vals.clear();
                r.open.clear();
                r.within = 0;
            });
            CAPTURE.with(|x| x.set(c));
        }

        /// Stops recording; the record stays readable through [`read`].
        pub(crate) fn stop() {
            CAPTURE.with(|x| x.set(Capture::Off));
        }

        pub(crate) fn read<R>(f: impl FnOnce(&Rec) -> R) -> R {
            REC.with(|r| f(&r.borrow()))
        }

        /// Guard of one gadget call.
        pub(crate) struct Scope(bool);

        impl Scope {
            pub(crate) fn new(kind: &'static str) -> Self {
                Self::tagged(kind, 0)
            }

            pub(crate) fn tagged(kind: &'static str, tag: u64) -> Self {
                let c = capture();
                if c == Capture::Off {
                    return Scope(false);
                }
                REC.with(|r| {
                    let mut r = r.borrow_mut();
                    let inside = c == Capture::Within(kind);
                    r.within += usize::from(inside);
                    let (depth, start) = (r.open.len(), r.vals.len());
                    r.open.push((Frame { kind, tag, depth, width: 0, names: &[], start }, inside));
                });
                Scope(true)
            }
        }

        impl Drop for Scope {
            fn drop(&mut self) {
                if !self.0 {
                    return;
                }
                let all = capture() == Capture::All;
                REC.with(|r| {
                    let mut r = r.borrow_mut();
                    let (frame, inside) = r.open.pop().expect("probe: unbalanced scope");
                    if all || r.within > 0 {
                        r.frames.push(frame);
                    }
                    r.within -= usize::from(inside);
                });
            }
        }

        fn record(width: u32, names: &'static [&'static str], vals: &[u64]) {
            assert_eq!(names.len(), vals.len());
            let all = capture() == Capture::All;
            REC.with(|r| {
                let mut r = r.borrow_mut();
                if !(all || r.within > 0) {
                    return;
                }
                let start = r.vals.len();
                r.vals.extend_from_slice(vals);
                let top = &mut r.open.last_mut().expect("probe: wires recorded outside a scope").0;
                assert!(top.names.is_empty(), "probe: {} recorded twice", top.kind);
                (top.width, top.names, top.start) = (width, names, start);
            });
        }

        fn active() -> bool {
            capture() != Capture::Off
        }

        fn fp(x: Fp) -> u64 {
            u64::from(x.value())
        }

        static REFRESH: [&str; 12] =
            ["in0", "in1", "in2", "r01", "r02", "r12", "y0a", "y1a", "y2a", "out0", "out1", "out2"];
        static ISW_MUL: [&str; 33] = [
            "a0", "a1", "a2", "b0", "b1", "b2", "br0", "br1", "br2", "r01", "r02", "r12", "p00", "p01",
            "p02", "p10", "p11", "p12", "p20", "p21", "p22", "z01a", "z02a", "z12a", "z01", "z02", "z12",
            "c0a", "c1a", "c2a", "c0", "c1", "c2",
        ];
        static ISW_AND: [&str; 30] = [
            "a0", "a1", "a2", "b0", "b1", "b2", "r01", "r02", "r12", "p00", "p01", "p02", "p10", "p11",
            "p12", "p20", "p21", "p22", "z01a", "z02a", "z12a", "z01", "z02", "z12", "c0a", "c1a", "c2a",
            "c0", "c1", "c2",
        ];
        static POW2K: [&str; 15] = [
            "in0", "in1", "in2", "sq1.0", "sq1.1", "sq1.2", "sq2.0", "sq2.1", "sq2.2", "sq3.0", "sq3.1",
            "sq3.2", "sq4.0", "sq4.1", "sq4.2",
        ];
        static INV: [&str; 9] = ["in0", "in1", "in2", "inv0", "inv1", "inv2", "nz0", "nz1", "nz2"];
        static NOT: [&str; 4] = ["in0", "in1", "in2", "out0"];
        static OR: [&str; 6] = ["a0", "a1", "a2", "b0", "b1", "b2"];

        /// The 24 ISW wires after the operands: masks, the 9 partial products `a[i] * b[j]`, the
        /// partial sums and the outputs, in the gadgets' evaluation order (shared by
        /// `isw_mul_ref` over GF(2^8) and `sec_and_u64` over GF(2)^64).
        #[allow(clippy::too_many_arguments)]
        fn isw<T: Copy + PartialEq + core::fmt::Debug>(
            a: [T; 3],
            b: [T; 3],
            r: [T; 3],
            z: [T; 3],
            c: [T; 3],
            add: impl Fn(T, T) -> T,
            mul: impl Fn(T, T) -> T,
            gadget: &str,
        ) -> [T; 24] {
            let [r01, r02, r12] = r;
            let p = |i: usize, j: usize| mul(a[i], b[j]);
            let za = [add(r01, p(0, 1)), add(r02, p(0, 2)), add(r12, p(1, 2))];
            let zz = [add(za[0], p(1, 0)), add(za[1], p(2, 0)), add(za[2], p(2, 1))];
            assert_eq!(z, zz, "probe out of step with {gadget}");
            let ca = [add(p(0, 0), r01), add(p(1, 1), z[0]), add(p(2, 2), z[1])];
            let cc = [add(ca[0], r02), add(ca[1], r12), add(ca[2], z[2])];
            assert_eq!(c, cc, "probe out of step with {gadget}");
            [
                r01, r02, r12, p(0, 0), p(0, 1), p(0, 2), p(1, 0), p(1, 1), p(1, 2), p(2, 0), p(2, 1),
                p(2, 2), za[0], za[1], za[2], z[0], z[1], z[2], ca[0], ca[1], ca[2], c[0], c[1], c[2],
            ]
        }

        pub(crate) fn isw_refresh3_fp(a: [Fp; 3], r: [Fp; 3], y: [Fp; 3]) {
            if !active() {
                return;
            }
            let [r01, r02, r12] = r;
            let ya = [a[0] + r01, a[1] + r12, a[2] + r02];
            assert_eq!(y, [ya[0] + r02, ya[1] + r01, ya[2] + r12], "probe out of step with isw_refresh3_fp");
            let w = [a[0], a[1], a[2], r01, r02, r12, ya[0], ya[1], ya[2], y[0], y[1], y[2]];
            record(8, &REFRESH, &w.map(fp));
        }

        pub(crate) fn isw_mul3_ref(a: [Fp; 3], b: [Fp; 3], br: [Fp; 3], r: [Fp; 3], z: [Fp; 3], c: [Fp; 3]) {
            if !active() {
                return;
            }
            let t = isw(a, br, r, z, c, |x, y| x + y, |x, y| x * y, "isw_mul3_ref");
            let mut w = [0u64; 33];
            for (k, x) in a.iter().chain(&b).chain(&br).chain(&t).enumerate() {
                w[k] = fp(*x);
            }
            record(8, &ISW_MUL, &w);
        }

        pub(crate) fn isw_pow2k3(a: [Fp; 3], e: u32, out: [Fp; 3]) {
            if !active() {
                return;
            }
            let e = e as usize;
            assert!(e <= 4, "probe: isw_pow2k names cover e <= 4");
            let mut w = [0u64; 15];
            let mut cur = a;
            w[..3].copy_from_slice(&a.map(fp));
            for k in 1..=e {
                cur = cur.map(|s| s * s);
                w[3 * k..3 * k + 3].copy_from_slice(&cur.map(fp));
            }
            assert_eq!(cur, out, "probe out of step with isw_pow2k3");
            record(8, &POW2K[..3 + 3 * e], &w[..3 + 3 * e]);
        }

        pub(crate) fn isw_inv_and_nz3(x: [Fp; 3], inv: [Fp; 3], nz: [Fp; 3]) {
            if !active() {
                return;
            }
            let w = [x[0], x[1], x[2], inv[0], inv[1], inv[2], nz[0], nz[1], nz[2]];
            record(8, &INV, &w.map(fp));
        }

        pub(crate) fn sec_refresh3_u64(a: [u64; 3], r: [u64; 3], y: [u64; 3]) {
            if !active() {
                return;
            }
            let [r01, r02, r12] = r;
            let ya = [a[0] ^ r01, a[1] ^ r12, a[2] ^ r02];
            assert_eq!(y, [ya[0] ^ r02, ya[1] ^ r01, ya[2] ^ r12], "probe out of step with sec_refresh3_u64");
            record(64, &REFRESH, &[a[0], a[1], a[2], r01, r02, r12, ya[0], ya[1], ya[2], y[0], y[1], y[2]]);
        }

        pub(crate) fn sec_and3_u64(a: [u64; 3], b: [u64; 3], r: [u64; 3], z: [u64; 3], c: [u64; 3]) {
            if !active() {
                return;
            }
            let t = isw(a, b, r, z, c, |x, y| x ^ y, |x, y| x & y, "sec_and3_u64");
            let mut w = [0u64; 30];
            for (k, x) in a.iter().chain(&b).chain(&t).enumerate() {
                w[k] = *x;
            }
            record(64, &ISW_AND, &w);
        }

        pub(crate) fn sec_not3_u64(a: [u64; 3]) {
            if active() {
                record(64, &NOT, &[a[0], a[1], a[2], !a[0]]);
            }
        }

        pub(crate) fn sec_or3_u64(a: [u64; 3], b: [u64; 3]) {
            if active() {
                record(64, &OR, &[a[0], a[1], a[2], b[0], b[1], b[2]]);
            }
        }
    }

    // `std` and `format!`/`String` also when the crate itself is `no_std` (`--features alloc`).
    extern crate std;
    use alloc::format;
    use alloc::string::String;
    use probe::Capture;

    /// Family-wise false-positive level of each leakage test: every statistic of one test is
    /// compared with its chi-square bound at `LEAK_ALPHA / (number of statistics)` (Bonferroni).
    const LEAK_ALPHA: f64 = 1e-6;

    /// SplitMix64, for the tests' own choices (random projections), separate from `MaskRng`.
    struct SplitMix(u64);

    impl SplitMix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
    }

    /// Uniform 3-share sharing of `x`.
    fn share3_fp(x: Fp, rng: &mut MaskRng) -> [Fp; 3] {
        let m0 = rng.next_fp();
        let m1 = rng.next_fp();
        [m0, m1, x + m0 + m1]
    }

    fn share3_u64(x: u64, rng: &mut MaskRng) -> [u64; 3] {
        let m0 = rng.next_u64();
        let m1 = rng.next_u64();
        [m0, m1, x ^ m0 ^ m1]
    }

    #[derive(Clone, Copy)]
    struct Wire {
        frame: usize,
        name: &'static str,
        width: u32,
        /// Column in `Probed::bytes` (width 8) or `Probed::words` (width 64).
        col: usize,
    }

    /// The wires recorded over `2 n` runs of one masked computation. Runs alternate between secret
    /// class 0 and class 1; a column holds class 0 at `0..n` and class 1 at `n..2n`. The gadget
    /// sequence is data-independent, so every run records the same frames.
    struct Probed {
        n: usize,
        /// Frames of the first run; `start` is the index of the frame's first wire in `wires`.
        frames: Vec<probe::Frame>,
        wires: Vec<Wire>,
        bytes: Vec<Vec<u8>>,
        words: Vec<Vec<u64>>,
    }

    impl Probed {
        fn collect(capture: Capture, n: usize, mut run: impl FnMut(usize)) -> Self {
            let mut p = Probed { n, frames: Vec::new(), wires: Vec::new(), bytes: Vec::new(), words: Vec::new() };
            for t in 0..2 * n {
                let class = t & 1;
                let row = class * n + t / 2;
                probe::start(capture);
                run(class);
                probe::stop();
                probe::read(|rec| {
                    if t == 0 {
                        for (fi, f) in rec.frames.iter().enumerate() {
                            p.frames.push(probe::Frame { start: p.wires.len(), ..*f });
                            for &name in f.names {
                                let col = if f.width == 8 { p.bytes.len() } else { p.words.len() };
                                p.wires.push(Wire { frame: fi, name, width: f.width, col });
                                if f.width == 8 {
                                    p.bytes.push(vec![0u8; 2 * n]);
                                } else {
                                    p.words.push(vec![0u64; 2 * n]);
                                }
                            }
                        }
                    }
                    assert_eq!(rec.frames.len(), p.frames.len(), "data-dependent gadget sequence");
                    for (f, g) in rec.frames.iter().zip(&p.frames) {
                        assert!(
                            f.kind == g.kind && f.tag == g.tag && f.depth == g.depth && f.names.len() == g.names.len(),
                            "data-dependent gadget sequence"
                        );
                        for k in 0..f.names.len() {
                            let w = p.wires[g.start + k];
                            let v = rec.vals[f.start + k];
                            if w.width == 8 {
                                p.bytes[w.col][row] = v as u8;
                            } else {
                                p.words[w.col][row] = v;
                            }
                        }
                    }
                });
            }
            p
        }

        fn label(&self, w: usize) -> String {
            let wire = &self.wires[w];
            let f = &self.frames[wire.frame];
            if f.tag != 0 {
                format!("{}(shift {})#{}.{}", f.kind, f.tag, wire.frame, wire.name)
            } else {
                format!("{}#{}.{}", f.kind, wire.frame, wire.name)
            }
        }

        /// The wires of the gadget invocation whose frame is `fi`: that frame and the deeper
        /// frames just before it.
        fn invocation(&self, fi: usize) -> Vec<usize> {
            let d = self.frames[fi].depth;
            let mut first = fi;
            while first > 0 && self.frames[first - 1].depth > d {
                first -= 1;
            }
            let start = self.frames[first].start;
            let end = self.frames[fi].start + self.frames[fi].names.len();
            (start..end).collect()
        }

        /// `wires` without repeats: a wire whose column equals an earlier one (an operand that is
        /// also the output of the previous gadget) is dropped.
        fn distinct(&self, wires: &[usize]) -> Vec<usize> {
            let mut keep: Vec<usize> = Vec::new();
            for &w in wires {
                let wire = self.wires[w];
                let dup = keep.iter().any(|&k| {
                    let kw = self.wires[k];
                    kw.width == wire.width
                        && if wire.width == 8 {
                            self.bytes[kw.col] == self.bytes[wire.col]
                        } else {
                            self.words[kw.col] == self.words[wire.col]
                        }
                });
                if !dup {
                    keep.push(w);
                }
            }
            keep
        }
    }

    /// A `Probed` made of given columns (positive controls): wire `k` is `cols[k]`, class 0 at
    /// `0..n` and class 1 at `n..2n`.
    fn synthetic(n: usize, width: u32, bytes: Vec<Vec<u8>>, words: Vec<Vec<u64>>) -> Probed {
        static NAMES: [&str; 2] = ["u", "v"];
        let frames = vec![probe::Frame { kind: "control", tag: 0, depth: 0, width, names: &NAMES, start: 0 }];
        let wires = (0..2).map(|k| Wire { frame: 0, name: NAMES[k], width, col: k }).collect();
        Probed { n, frames, wires, bytes, words }
    }

    /// One homogeneity statistic: Pearson chi-square of a histogram of class 0 against the same
    /// histogram of class 1 (equal sample sizes), on wires `a` and `b` (`a == b`: first order).
    struct Stat {
        x2: f64,
        df: usize,
        a: usize,
        b: usize,
        what: String,
    }

    /// `sum (a_i - b_i)^2 / (a_i + b_i)` over the non-empty bins: Pearson's statistic for two
    /// samples of equal size, asymptotically chi-square with (non-empty bins - 1) degrees of
    /// freedom when both come from the same distribution.
    fn pearson2(ha: &[u32], hb: &[u32]) -> (f64, usize) {
        let (mut x2, mut bins) = (0.0f64, 0usize);
        for (&a, &b) in ha.iter().zip(hb) {
            if a + b > 0 {
                let d = f64::from(a) - f64::from(b);
                x2 += d * d / f64::from(a + b);
                bins += 1;
            }
        }
        (x2, bins.saturating_sub(1))
    }

    /// An upper bound on the `p` upper quantile of chi-square(`df`), from the Chernoff bound
    /// `P[X >= u df] <= exp(-(df/2)(u - 1 - ln u))` for `u > 1`. It lies above the exact quantile
    /// (for p near 1e-11 by about 15% at df = 15 and 1-2% at df = 4095), so the tests err towards
    /// passing a secure gadget, never towards flagging one.
    fn chi2_bound(df: usize, p: f64) -> f64 {
        if df == 0 {
            return 0.0;
        }
        let k = df as f64;
        let target = -2.0 * p.ln() / k;
        let g = |u: f64| u - 1.0 - u.ln();
        let (mut lo, mut hi) = (1.0f64, 2.0f64);
        while g(hi) < target {
            hi *= 2.0;
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if g(mid) < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        hi * k
    }

    /// Bonferroni check of `stats` at family-wise level `LEAK_ALPHA`: every statistic must stay
    /// under its chi-square bound. Prints the worst one; on failure, panics with the five worst.
    fn assert_no_leak(test: &str, p: &Probed, stats: &[Stat]) {
        assert!(!stats.is_empty(), "{test}: nothing measured");
        let p_each = LEAK_ALPHA / stats.len() as f64;
        let mut rows: Vec<(f64, &Stat, f64)> = stats
            .iter()
            .map(|s| {
                let bound = chi2_bound(s.df, p_each);
                let ratio = if s.df == 0 { 0.0 } else { s.x2 / bound };
                (ratio, s, bound)
            })
            .collect();
        rows.sort_by(|x, y| y.0.total_cmp(&x.0));
        let show = |(ratio, s, bound): &(f64, &Stat, f64)| {
            let wires = if s.a == s.b {
                p.label(s.a)
            } else {
                format!("{} x {}", p.label(s.a), p.label(s.b))
            };
            format!("X2 = {:.1} (df {}) vs bound {:.1} [ratio {:.3}] on {} {}", s.x2, s.df, bound, ratio, wires, s.what)
        };
        std::println!("{test}: {} statistics, {} runs per class; worst: {}", stats.len(), p.n, show(&rows[0]));
        if rows[0].0 >= 1.0 {
            let worst: Vec<String> = rows.iter().take(5).map(show).collect();
            panic!(
                "{test}: wire distribution depends on the secret ({} of {} statistics over the bound):\n  {}",
                rows.iter().filter(|r| r.0 >= 1.0).count(),
                stats.len(),
                worst.join("\n  ")
            );
        }
    }

    /// First order: the histogram of each wire, class 0 against class 1. Byte wires: all 256
    /// values. `u64` wires: each of the 8 byte lanes (256 values each).
    fn first_order(p: &Probed, wires: &[usize], out: &mut Vec<Stat>) {
        let n = p.n;
        for &w in wires {
            let wire = p.wires[w];
            let lanes = if wire.width == 8 { 1 } else { 8 };
            for lane in 0..lanes {
                let mut h = [[0u32; 256]; 2];
                for t in 0..2 * n {
                    let v = if wire.width == 8 {
                        p.bytes[wire.col][t]
                    } else {
                        (p.words[wire.col][t] >> (8 * lane)) as u8
                    };
                    h[usize::from(t >= n)][usize::from(v)] += 1;
                }
                let (x2, df) = pearson2(&h[0], &h[1]);
                let what = if lanes == 1 { String::new() } else { format!("[byte {lane}]") };
                out.push(Stat { x2, df, a: w, b: w, what });
            }
        }
    }

    /// Runs `job` over `items` split across the available cores (`parallel` feature), or on this
    /// thread, and concatenates the results in order.
    fn par_map<I: Sync, O: Send>(items: &[I], job: impl Fn(&[I]) -> Vec<O> + Sync) -> Vec<O> {
        if !cfg!(feature = "parallel") {
            return job(items);
        }
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(16);
        let chunk = items.len().div_ceil(threads).max(1);
        let job = &job;
        std::thread::scope(|s| {
            let handles: Vec<_> = items.chunks(chunk).map(|c| s.spawn(move || job(c))).collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        })
    }

    /// Bits of the 6-bit projections used for second-order tests on byte wires (4096-bin joints).
    const PROJ_BITS: u32 = 6;

    /// A random full-rank GF(2)-linear map GF(2)^8 -> GF(2)^6, as a 256-entry table.
    fn random_projection(g: &mut SplitMix) -> [u8; 256] {
        let rows: [u8; PROJ_BITS as usize] = loop {
            let rows: [u8; PROJ_BITS as usize] = core::array::from_fn(|_| g.next() as u8);
            // Rank over GF(2) by elimination on the leading bit.
            let mut basis: Vec<u8> = Vec::new();
            for &r in &rows {
                let mut v = r;
                for &b in &basis {
                    v = v.min(v ^ b);
                }
                if v != 0 {
                    basis.push(v);
                    basis.sort_unstable_by(|x, y| y.cmp(x));
                }
            }
            if basis.len() == PROJ_BITS as usize {
                break rows;
            }
        };
        core::array::from_fn(|v| {
            let mut o = 0u8;
            for (k, &r) in rows.iter().enumerate() {
                o |= (((r & v as u8).count_ones() & 1) as u8) << k;
            }
            o
        })
    }

    /// Second order on byte wires: for every pair of distinct `wires`, the joint histogram of
    /// their 6-bit projections (4096 bins), class 0 against class 1. Each wire gets its own random
    /// full-rank projection (from `seed`). A 6-bit projection keeps 63 x 63 of the 255 x 255 mixed
    /// Walsh characters of the pair; any two 6-dimensional subspaces of GF(2)^8 meet in at least
    /// 4 dimensions, so a linear relation `u + v = f(secret)` is always seen, and the leakage of
    /// products, which spreads over all characters, keeps about 6% of its chi-square divergence
    /// (the full 65,536-bin joint would need far more runs per class to have valid counts).
    fn second_order_bytes(p: &Probed, wires: &[usize], seed: u64, what: &str, out: &mut Vec<Stat>) {
        let n = p.n;
        let mut g = SplitMix(seed);
        let proj: Vec<Vec<u8>> = wires
            .iter()
            .map(|&w| {
                assert_eq!(p.wires[w].width, 8);
                let tab = random_projection(&mut g);
                p.bytes[p.wires[w].col].iter().map(|&v| tab[usize::from(v)]).collect()
            })
            .collect();
        let pairs: Vec<(usize, usize)> =
            (0..wires.len()).flat_map(|i| (i + 1..wires.len()).map(move |j| (i, j))).collect();
        let stats = par_map(&pairs, |chunk| {
            let mut h = vec![0u32; 2 << (2 * PROJ_BITS)];
            chunk
                .iter()
                .map(|&(i, j)| {
                    h.fill(0);
                    let (u, v) = (&proj[i], &proj[j]);
                    let (h0, h1) = h.split_at_mut(1 << (2 * PROJ_BITS));
                    for t in 0..n {
                        h0[((usize::from(u[t]) << PROJ_BITS) | usize::from(v[t])) & 4095] += 1;
                    }
                    for t in n..2 * n {
                        h1[((usize::from(u[t]) << PROJ_BITS) | usize::from(v[t])) & 4095] += 1;
                    }
                    pearson2(h0, h1)
                })
                .collect()
        });
        for (&(i, j), (x2, df)) in pairs.iter().zip(stats) {
            out.push(Stat { x2, df, a: wires[i], b: wires[j], what: format!("[{what}]") });
        }
    }

    /// Positions `m` used for the bit tuples `(m, m - s)` of a fold step with shift `s`: runs of
    /// `s` positions starting at `s + 3 s k`. The wires of a step at bit `m` depend on the
    /// accumulator bits `m` and `m + s` and on mask bits at `m`, so the tuple at `(m, m - s)` uses
    /// accumulator bits `m - s, m, m + s` only; with these runs no two tuples share a bit, and the
    /// tuples of one run are independent samples (the accumulator's sharing is fresh per bit).
    fn tuple_positions(s: u32) -> u64 {
        let mut mask = 0u64;
        let mut base = s;
        while base < 64 {
            for m in base..(base + s).min(64) {
                mask |= 1 << m;
            }
            base += 3 * s;
        }
        mask
    }

    /// Second order on `u64` wires of the bitwise gadgets, for every pair of `wires` (a wire with
    /// itself included: bit pairs within one word). Shift `s > 0`: the 4-bit tuple
    /// `(u[m], u[m - s], v[m], v[m - s])` at the positions of `tuple_positions(s)`, the bits the
    /// fold step with shift `s` combines (16 bins). `s == 0`: the 2-bit tuple `(u[m], v[m])` at
    /// all 64 positions (4 bins). Counts are pooled over positions and runs.
    fn second_order_words(p: &Probed, wires: &[usize], s: u32, what: &str, out: &mut Vec<Stat>) {
        let n = p.n;
        let pairs: Vec<(usize, usize)> =
            (0..wires.len()).flat_map(|i| (i..wires.len()).map(move |j| (i, j))).collect();
        let mk = if s == 0 { u64::MAX } else { tuple_positions(s) };
        let stats = par_map(&pairs, |chunk| {
            chunk
                .iter()
                .map(|&(i, j)| {
                    let (cu, cv) = (&p.words[p.wires[wires[i]].col], &p.words[p.wires[wires[j]].col]);
                    let mut h = [[0u32; 16]; 2];
                    for t in 0..2 * n {
                        let (u, v) = (cu[t], cv[t]);
                        let hc = &mut h[usize::from(t >= n)];
                        let (lo_u, lo_v) = if s == 0 { (u64::MAX, u64::MAX) } else { (u << s, v << s) };
                        let ab = [!u & !lo_u & mk, !u & lo_u & mk, u & !lo_u & mk, u & lo_u & mk];
                        let cd = [!v & !lo_v, !v & lo_v, v & !lo_v, v & lo_v];
                        for x in 0..4 {
                            for y in 0..4 {
                                hc[4 * x + y] += (ab[x] & cd[y]).count_ones();
                            }
                        }
                    }
                    pearson2(&h[0], &h[1])
                })
                .collect()
        });
        for (&(i, j), (x2, df)) in pairs.iter().zip(stats) {
            out.push(Stat { x2, df, a: wires[i], b: wires[j], what: format!("[{what}, s = {s}]") });
        }
    }

    /// Records one `isw_inv_and_nz` call per run on a fresh uniform sharing of `x[class]`.
    fn probe_inv_chain(x: [u8; 2], n: usize, rng: &mut MaskRng) -> Probed {
        Probed::collect(Capture::All, n, |class| {
            let sh = share3_fp(Fp::new(x[class]), rng);
            let _ = isw_inv_and_nz(sh, rng);
        })
    }

    /// Records the OR/AND fold of one `zero_and_poison3` call per run: class 0 has `D == 0`,
    /// class 1 a fixed `D` with every one of its 64 elements nonzero (so the fold's input is the
    /// all-zero or the all-one word: the secret is whether `D == 0`, i.e. fo_ok). Every run uses
    /// a fresh uniform sharing of `D`.
    fn probe_fold(n: usize, rng: &mut MaskRng) -> Probed {
        let len = 64;
        let d: Vec<Fp> = (0..len).map(|i| Fp::new(1 + ((i * 37) % 255) as u8)).collect();
        let mut sh = [vec![Fp::ZERO; len], vec![Fp::ZERO; len], vec![Fp::ZERO; len]];
        Probed::collect(Capture::Within("zero_and_poison3.fold"), n, |class| {
            for i in 0..len {
                let x = if class == 0 { Fp::ZERO } else { d[i] };
                let s3 = share3_fp(x, rng);
                for s in 0..3 {
                    sh[s][i] = s3[s];
                }
            }
            let zc = zero_and_poison([&sh[0][..], &sh[1][..], &sh[2][..]], len, 0, rng);
            assert_eq!(zc.is_zero[0] ^ zc.is_zero[1] ^ zc.is_zero[2], (class == 0) as u8);
        })
    }

    /// (a) First order, every recorded wire of every probed gadget (inputs, masks, each partial
    /// product and partial sum, outputs), fixed-vs-fixed secrets: `isw_refresh_fp`,
    /// `isw_mul_ref` (independent operands and one operand used twice), `isw_pow2k`, the whole
    /// `isw_inv_and_nz` chain (x^254 and x^255), `sec_refresh_u64`, `sec_and_u64`,
    /// `sec_or_u64` (with its `sec_not_u64`s), and the OR/AND fold of `zero_and_poison3`
    /// (secret: `D == 0`). Inputs are fresh uniform sharings. Statistic: Pearson chi-square of the
    /// wire's 256-bin histogram (each byte lane of a `u64` wire), Bonferroni at 1e-6 overall with
    /// the Chernoff bound of `chi2_bound`.
    #[test]
    fn test_probe_first_order_every_wire() {
        let mut rng = MaskRng::new(0, &[0xA1u8; 32]);
        let n = 1 << 15;
        // (run, X2, df, wire): one Bonferroni family over every wire of every run.
        let mut rows: Vec<(String, f64, usize, String)> = Vec::new();
        let mut chain_frames = Vec::new();
        let mut add = |what: String, p: Probed| {
            let wires = p.distinct(&(0..p.wires.len()).collect::<Vec<_>>());
            let mut stats = Vec::new();
            first_order(&p, &wires, &mut stats);
            for s in stats {
                rows.push((what.clone(), s.x2, s.df, format!("{} {}", p.label(s.a), s.what)));
            }
            if what.starts_with("isw_inv_and_nz3") {
                chain_frames = p.frames.iter().map(|f| f.kind).collect::<Vec<_>>();
            }
        };

        for x in [[0x00u8, 0x01], [0x53, 0xCA]] {
            let vs = format!("{:#04x} vs {:#04x}", x[0], x[1]);
            add(format!("isw_refresh3_fp, x = {vs}"), Probed::collect(Capture::All, n, |c| {
                let a = share3_fp(Fp::new(x[c]), &mut rng);
                let _ = isw_refresh_fp(a, &mut rng);
            }));
            add(format!("isw_mul3_ref(x, 1/x), x = {vs}"), Probed::collect(Capture::All, n, |c| {
                let a = share3_fp(Fp::new(x[c]), &mut rng);
                let b = share3_fp(Fp::new(x[c]).inv(), &mut rng);
                let _ = isw_mul_ref(a, b, &mut rng);
            }));
            add(format!("isw_mul3_ref(a, a), a = {vs}"), Probed::collect(Capture::All, n, |c| {
                let a = share3_fp(Fp::new(x[c]), &mut rng);
                let _ = isw_mul_ref(a, a, &mut rng);
            }));
            add(format!("isw_pow2k3(x, 4), x = {vs}"), Probed::collect(Capture::All, n, |c| {
                let a = share3_fp(Fp::new(x[c]), &mut rng);
                let _ = isw_pow2k(a, 4);
            }));
            add(format!("isw_inv_and_nz3, x = {vs}"), probe_inv_chain(x, n, &mut rng));
        }
        let nw = n / 2;
        for (xa, xb) in [(0u64, u64::MAX), (0x0123_4567_89AB_CDEF, 0xF0E1_D2C3_B4A5_9687)] {
            let (ya, yb) = (xb.rotate_left(17), xa.rotate_left(29));
            add(format!("sec_refresh3_u64, {xa:#x} vs {xb:#x}"), Probed::collect(Capture::All, nw, |c| {
                let a = share3_u64([xa, xb][c], &mut rng);
                let _ = sec_refresh_u64(a, &mut rng);
            }));
            add(format!("sec_and3_u64, ({xa:#x}, {ya:#x}) vs ({xb:#x}, {yb:#x})"), Probed::collect(Capture::All, nw, |c| {
                let a = share3_u64([xa, xb][c], &mut rng);
                let b = share3_u64([ya, yb][c], &mut rng);
                let _ = sec_and_u64(a, b, &mut rng);
            }));
            add(format!("sec_or3_u64, ({xa:#x}, {ya:#x}) vs ({xb:#x}, {yb:#x})"), Probed::collect(Capture::All, nw, |c| {
                let a = share3_u64([xa, xb][c], &mut rng);
                let b = share3_u64([ya, yb][c], &mut rng);
                let _ = sec_or_u64(a, b, &mut rng);
            }));
        }
        add("zero_and_poison3 fold, D == 0 vs D != 0".into(), probe_fold(1 << 13, &mut rng));

        let p_each = LEAK_ALPHA / rows.len() as f64;
        let ratio = |x2: f64, df: usize| if df == 0 { 0.0 } else { x2 / chi2_bound(df, p_each) };
        let mut runs: Vec<&str> = rows.iter().map(|r| r.0.as_str()).collect();
        runs.dedup();
        let mut fails = Vec::new();
        for run in runs {
            let mine = rows.iter().filter(|r| r.0 == run);
            let (r, x2, df, wire) = mine.map(|r| (ratio(r.1, r.2), r.1, r.2, &r.3)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
            let line = format!(
                "{run}: {} statistics, worst X2 = {x2:.1} (df {df}) vs bound {:.1} [ratio {r:.3}] on {wire}",
                rows.iter().filter(|r| r.0 == run).count(),
                chi2_bound(df, p_each)
            );
            std::println!("first order: {line}");
            if r >= 1.0 {
                fails.push(line);
            }
        }
        std::println!("first order: {} statistics, Bonferroni at {LEAK_ALPHA:e}", rows.len());
        assert!(fails.is_empty(), "first-order leakage:\n  {}", fails.join("\n  "));

        // The hooks saw every gadget of the chain (checked after the leakage, so a mutant that
        // skips gadgets is reported by its leakage first).
        let count = |kind: &str| chain_frames.iter().filter(|&&k| k == kind).count();
        assert_eq!(
            (count("isw_mul3_ref"), count("isw_refresh3_fp"), count("isw_pow2k3"), count("isw_inv_and_nz3")),
            (5, 5, 3, 1)
        );
    }

    /// (b) Second order on the inversion chain: `isw_inv_and_nz` called on fresh uniform
    /// sharings, so every gadget sees the correlated operands of the real chain (`x^2` and `x`,
    /// `x^12` and `x^3`, `x^240` and `x^12`, `x^252` and `x^2`, `x^254` and `x`). The whole call
    /// is one gadget invocation, so every pair of its distinct wires is tested (its input shares,
    /// every wire of every `isw_mul_ref`, of the refresh inside it, of every `isw_pow2k`, and
    /// the outputs x^254 and x^255); this contains every pair within each single gadget
    /// invocation. Plus `isw_mul_ref(a, a)` (one sharing used as both operands). Statistic:
    /// Pearson chi-square of the 4096-bin joint of the two wires' 6-bit projections (see
    /// `second_order_bytes`), fixed-vs-fixed secrets, 2^16 runs per class, Bonferroni at 1e-6.
    #[test]
    fn test_probe_second_order_inversion_chain() {
        let mut rng = MaskRng::new(0, &[0xB2u8; 32]);
        let n = 1 << 16;

        // Positive control, same statistic and run count: two partial products of an ISW
        // product of x^2 and x without the refresh of x (the x * L(x) pitfall of M2), a0 * x1 and
        // a0 * x2 with a = x^2 share-wise, must be flagged, or the test has lost its power.
        let mut cols = [vec![0u8; 2 * n], vec![0u8; 2 * n]];
        for t in 0..2 * n {
            let (class, row) = (t & 1, (t & 1) * n + t / 2);
            let x = share3_fp(Fp::new([0x00u8, 0x01][class]), &mut rng);
            let a0 = x[0] * x[0];
            cols[0][row] = (a0 * x[1]).value();
            cols[1][row] = (a0 * x[2]).value();
        }
        let ctl = synthetic(n, 8, cols.to_vec(), Vec::new());
        let mut ctl_stats = Vec::new();
        second_order_bytes(&ctl, &[0, 1], 1, "control: unrefreshed x^2 * x", &mut ctl_stats);
        let bound = chi2_bound(ctl_stats[0].df, LEAK_ALPHA / 100_000.0);
        std::println!("positive control: X2 = {:.1} (df {}) vs bound {bound:.1}", ctl_stats[0].x2, ctl_stats[0].df);
        assert!(ctl_stats[0].x2 > bound, "the second-order statistic lost its power");

        // Two secret pairs, one Bonferroni family. Both record the same frames, so the wire
        // indices of either label the statistics of both.
        let mut stats = Vec::new();
        let mut last: Option<Probed> = None;
        for (k, x) in [[0x00u8, 0x01], [0x53, 0xCA]].into_iter().enumerate() {
            let p = probe_inv_chain(x, n, &mut rng);
            if let Some(q) = &last {
                assert!(p.frames.iter().zip(&q.frames).all(|(f, g)| f.kind == g.kind && f.start == g.start));
            }
            let top = p.frames.len() - 1;
            let wires = p.distinct(&p.invocation(top));
            let what = format!("isw_inv_and_nz3, x = {:#04x} vs {:#04x}", x[0], x[1]);
            second_order_bytes(&p, &wires, 0x5eed_0000 + k as u64, &what, &mut stats);
            last = Some(p);
        }
        let p = last.unwrap();
        assert_no_leak("second order, inversion chain", &p, &stats);

        let mut stats_aa = Vec::new();
        let paa = Probed::collect(Capture::All, n, |c| {
            let a = share3_fp(Fp::new([0x00u8, 0x8D][c]), &mut rng);
            let _ = isw_mul_ref(a, a, &mut rng);
        });
        let wires = paa.distinct(&paa.invocation(paa.frames.len() - 1));
        second_order_bytes(&paa, &wires, 0x5eed_00aa, "isw_mul3_ref(a, a), a = 0x00 vs 0x8d", &mut stats_aa);
        assert_no_leak("second order, isw_mul_ref(a, a)", &paa, &stats_aa);

        // Every gadget of the chain was recorded and grouped (checked after the leakage check).
        let mul_groups: Vec<usize> = (0..p.frames.len()).filter(|&f| p.frames[f].kind == "isw_mul3_ref").collect();
        assert_eq!(mul_groups.len(), 5);
        for f in mul_groups {
            assert_eq!(p.invocation(f).len(), 12 + 33, "an isw_mul_ref invocation is its refresh and itself");
        }
    }

    /// (c) Second order on the OR/AND fold of `zero_and_poison3`, secret = whether `D == 0`
    /// (`probe_fold`). Each fold step of each accumulator (refresh of the shifted copy, then the
    /// OR or AND gadget with its NOTs) is one invocation; for every pair of its distinct `u64`
    /// wires, the 4-bit tuple at the bit positions `m` and `m - s` the step combines (see
    /// `second_order_words`), 16 bins, pooled over positions and 2^13 runs per class. Before it,
    /// `sec_refresh_u64`, `sec_and_u64` and `sec_or_u64` alone on independent fresh sharings
    /// (bitwise gadgets: tuple `(u[m], v[m])` over all 64 positions). Bonferroni at 1e-6.
    #[test]
    fn test_probe_second_order_zero_check_fold() {
        let mut rng = MaskRng::new(0, &[0xC3u8; 32]);
        let n = 1 << 13;

        // Positive control, same statistic and run count: the fold step before the fix (shifted
        // copy not refreshed, M3). The partial products a1 & b0 and a2 & b0 of its OR gadget
        // (a = NOT3(acc), b = NOT3(acc >> 32)) give away bit m of the accumulator whenever bit
        // m - 32 of a1 & b0 is set.
        let mut cols = [vec![0u64; 2 * n], vec![0u64; 2 * n]];
        for t in 0..2 * n {
            let (class, row) = (t & 1, (t & 1) * n + t / 2);
            let x = share3_u64([0, u64::MAX][class], &mut rng);
            let b0 = !(x[0] >> 32);
            cols[0][row] = x[1] & b0;
            cols[1][row] = x[2] & b0;
        }
        let ctl = synthetic(n, 64, Vec::new(), cols.to_vec());
        let mut ctl_stats = Vec::new();
        second_order_words(&ctl, &[0, 1], 32, "control: unrefreshed fold step", &mut ctl_stats);
        let c = &ctl_stats[1]; // pairs (0, 0), (0, 1), (1, 1)
        let bound = chi2_bound(c.df, LEAK_ALPHA / 100_000.0);
        std::println!("positive control: X2 = {:.1} (df {}) vs bound {bound:.1}", c.x2, c.df);
        assert!(c.x2 > bound, "the fold statistic lost its power");

        // The bitwise gadgets alone, for inputs (x, y) = (0, 1) vs (1, 0) and (0, 0) vs (1, 1)
        // (every bit of the word).
        for ((xa, ya), (xb, yb)) in [((0u64, u64::MAX), (u64::MAX, 0u64)), ((0, 0), (u64::MAX, u64::MAX))] {
            let gadgets: [(&str, Probed); 3] = [
                ("sec_refresh3_u64", Probed::collect(Capture::All, n, |c| {
                    let _ = sec_refresh_u64(share3_u64([xa, xb][c], &mut rng), &mut rng);
                })),
                ("sec_and3_u64", Probed::collect(Capture::All, n, |c| {
                    let (a, b) = (share3_u64([xa, xb][c], &mut rng), share3_u64([ya, yb][c], &mut rng));
                    let _ = sec_and_u64(a, b, &mut rng);
                })),
                ("sec_or3_u64", Probed::collect(Capture::All, n, |c| {
                    let (a, b) = (share3_u64([xa, xb][c], &mut rng), share3_u64([ya, yb][c], &mut rng));
                    let _ = sec_or_u64(a, b, &mut rng);
                })),
            ];
            for (name, p) in &gadgets {
                let wires = p.distinct(&(0..p.wires.len()).collect::<Vec<_>>());
                let mut stats = Vec::new();
                second_order_words(p, &wires, 0, name, &mut stats);
                let what = format!("second order, {name} alone, ({}, {}) vs ({}, {})", xa & 1, ya & 1, xb & 1, yb & 1);
                assert_no_leak(&what, p, &stats);
            }
        }

        // The fold.
        let p = probe_fold(n, &mut rng);
        let steps: Vec<usize> = (0..p.frames.len()).filter(|&f| p.frames[f].kind == "zero_and_poison3.fold").collect();
        let mut stats = Vec::new();
        for &f in &steps {
            let wires = p.distinct(&p.invocation(f));
            let s = p.frames[f].tag as u32;
            second_order_words(&p, &wires, s, "fold step", &mut stats);
        }
        assert_no_leak("second order, zero_and_poison3 fold", &p, &stats);
        assert_eq!(steps.len(), 18, "6 shifts x 3 accumulators");
    }

    /// Hamming-weight TVLA in the usual power model (fixed vs random secret, Welch t, |t| < 4.5),
    /// on the wires the probe hooks record (inputs, masks, every partial product and partial sum,
    /// outputs) in `isw_mul_ref`, `sec_and_u64` and the whole `isw_inv_and_nz` chain (both
    /// outputs x^254 and x^255): first order on each wire, second order on the centred product of
    /// each pair of wires within one gadget frame. 4,000 runs per class.
    ///
    /// This only looks at Hamming weights, and a frame is one gadget call (pairs across nested
    /// calls are left to `test_probe_second_order_inversion_chain`); the `test_probe_*` tests
    /// compare whole value distributions and subsume it.
    #[test]
    fn test_eal6_first_and_second_order_bivariate_hw_tvla() {
        let mut rng = MaskRng::new(0, &[0x99u8; 32]);
        let n = 4000usize;

        let welch_t = |xs: &[f64], ys: &[f64]| -> f64 {
            let n = xs.len() as f64;
            let mx = xs.iter().sum::<f64>() / n;
            let my = ys.iter().sum::<f64>() / n;
            let vx = xs.iter().map(|&v| (v - mx) * (v - mx)).sum::<f64>() / (n - 1.0);
            let vy = ys.iter().map(|&v| (v - my) * (v - my)).sum::<f64>() / (n - 1.0);
            let se = ((vx + vy) / n).sqrt();
            if se == 0.0 { 0.0 } else { (mx - my).abs() / se }
        };

        let mut secret_rng = MaskRng::new(0, &[0x98u8; 32]);
        let runs: [(&str, Probed); 3] = [
            ("isw_mul3_ref", Probed::collect(Capture::All, n, |c| {
                let (x, y) = if c == 0 { (Fp::new(0x5A), Fp::new(0xA5)) } else { (secret_rng.next_fp(), secret_rng.next_fp()) };
                let (a, b) = (share3_fp(x, &mut rng), share3_fp(y, &mut rng));
                let _ = isw_mul_ref(a, b, &mut rng);
            })),
            ("sec_and3_u64", Probed::collect(Capture::All, n, |c| {
                let (x, y) = if c == 0 {
                    (0xDEAD_BEEF_CAFE_BABEu64, 0x0123_4567_89AB_CDEFu64)
                } else {
                    (secret_rng.next_u64(), secret_rng.next_u64())
                };
                let (a, b) = (share3_u64(x, &mut rng), share3_u64(y, &mut rng));
                let _ = sec_and_u64(a, b, &mut rng);
            })),
            ("isw_inv_and_nz3", Probed::collect(Capture::All, n, |c| {
                let x = if c == 0 { Fp::new(0x5A) } else { secret_rng.next_fp() };
                let _ = isw_inv_and_nz(share3_fp(x, &mut rng), &mut rng);
            })),
        ];

        let (mut max_t1, mut max_t2) = ((0.0f64, String::new()), (0.0f64, String::new()));
        let mut count = (0usize, 0usize);
        for (name, p) in &runs {
            let hw: Vec<Vec<f64>> = p
                .wires
                .iter()
                .map(|w| {
                    if w.width == 8 {
                        p.bytes[w.col].iter().map(|v| f64::from(v.count_ones())).collect()
                    } else {
                        p.words[w.col].iter().map(|v| f64::from(v.count_ones())).collect()
                    }
                })
                .collect();
            for (w, h) in hw.iter().enumerate() {
                let t1 = welch_t(&h[..n], &h[n..]);
                count.0 += 1;
                if t1 > max_t1.0 {
                    max_t1 = (t1, format!("{name}: {}", p.label(w)));
                }
            }
            for f in &p.frames {
                let ws: Vec<usize> = (f.start..f.start + f.names.len()).collect();
                let mean: Vec<f64> = ws.iter().map(|&w| hw[w].iter().sum::<f64>() / (2 * n) as f64).collect();
                for i in 0..ws.len() {
                    for j in i + 1..ws.len() {
                        let cp: Vec<f64> = (0..2 * n).map(|t| (hw[ws[i]][t] - mean[i]) * (hw[ws[j]][t] - mean[j])).collect();
                        let t2 = welch_t(&cp[..n], &cp[n..]);
                        count.1 += 1;
                        if t2 > max_t2.0 {
                            max_t2 = (t2, format!("{name}: {} x {}", p.label(ws[i]), p.label(ws[j])));
                        }
                    }
                }
            }
        }
        std::println!("HW TVLA: {} first-order and {} second-order t-tests; max |t_1st| = {:.2} ({}), max |t_2nd| = {:.2} ({})",
            count.0, count.1, max_t1.0, max_t1.1, max_t2.0, max_t2.1);
        assert!(max_t1.0 < 4.5, "1st-order HW TVLA failed: max |t_1st| = {:.2} on {}", max_t1.0, max_t1.1);
        assert!(max_t2.0 < 4.5, "2nd-order bivariate HW TVLA failed: max |t_2nd| = {:.2} on {}", max_t2.0, max_t2.1);
    }
}
