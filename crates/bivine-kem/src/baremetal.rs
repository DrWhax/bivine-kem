//! Zero-`alloc`, Pure `#![no_std]` Bare-Metal Secure-Element API (`baremetal`).
//!
//! Compiles with `--no-default-features` (**zero `std`, zero `alloc`, zero heap**) so
//! `BiVine-KEM` **KeyGen, Encaps, oblivious constant-time Decaps**, and 3-share ($2$-SNI)
//! masked primitives can run directly on bare-metal smartcards, ARM Cortex-M, or RISC-V
//! secure enclaves using caller-provided static scratchpads.
//!
//! Every routine is 100% bit-exact to the `alloc`/`std` reference in `crate::kem` and
//! scrubs all caller scratchpads via volatile zeroization before returning.
//!
//! **Side-channel scope.** `decaps_baremetal` is constant-time but is **not DPA-masked**: it
//! handles `S_L`, `S_R`, and `s_rej` unshared. The 2nd-order (3-share, $2$-SNI) masked and
//! multi-layer fault-hardened decapsulation is `masked::decaps_masked_dfa`, which needs
//! `alloc`. What this module does provide against faults is a redundant FO decision (two
//! independent re-encryption checks with loop counters, an independently derived reject
//! selector, and an output that falls back to the implicit-rejection key on any detected
//! fault) plus a `ValidatedSecretKey` token that binds decapsulation to the expanded key that
//! `expand_sk_baremetal` derived from the seed, re-checked on every call. Decapsulation is the
//! shared core in `crate::decaps_core`, the same code `kem::decaps` runs. The 3-share gadgets below are
//! building blocks only; they are not wired into `decaps_baremetal`.
//!
//! Field arithmetic is GF(2^8): XOR sums and carry-less products from shifts, masks and 32-bit
//! multiplies of masked operands (no tables, no 64-bit multiply), so the timing is
//! data-independent on Cortex-M3 as well (see `field` and `simd`).

use crate::ct::opaque;
use crate::decaps_core::{
    CoreFaults, SkView, StreamPasses, accumulate_blocks_one, core_scratch_fp_len, core_scratch_u8_len, decaps_core,
    expand_blocks,
};
use crate::field::{Fp, SharedSecret, zeroize_bytes, zeroize_fp};
use crate::params::{ENCAPS_SEED_BYTES, KEYGEN_SEED_BYTES, Params, REJ_SEED_BYTES};
use crate::simd::{MulTab, axpy, dot_fp};
use crate::domain;

/// Errors returned by zero-`alloc` bare-metal routines.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BareMetalError {
    /// Invalid or degenerate parameter set.
    InvalidParams,
    /// Caller output buffer does not match the exact wire size (`pk_bytes`, `sk_bytes`, `ct_bytes`).
    OutputBufferTooSmall,
    /// Caller scratchpad slice is smaller than the required minimum (`*_scratch_*_len`).
    ScratchpadTooSmall,
    /// Public key wire bytes failed length or param-id validation.
    InvalidPublicKey,
    /// Secret key bytes failed length or param-id validation.
    InvalidSecretKey,
    /// Ciphertext wire bytes have the wrong length (every byte is a field element).
    InvalidCiphertext,
    /// The expanded key bytes differ from the ones `expand_sk_baremetal` produced together with
    /// the supplied `ValidatedSecretKey` (storage corruption, tampering, or another key's token).
    UnvalidatedSecretKey,
    /// The redundant FO decision detected an inconsistency (fault injection or glitch).
    /// No secret-dependent output is returned.
    FaultDetected,
}

/// Token issued by `expand_sk_baremetal` for the expanded key it derived from a seed: a digest
/// of the key's secret part (`S_L`, `S_R`, `s_rej`) and its public-key hash. `decaps_baremetal`
/// requires it and recomputes the digest on every call, so expanded-key bytes that did not come
/// from `expand_sk_baremetal`, or that changed afterwards, are refused (`UnvalidatedSecretKey`).
/// Only `expand_sk_baremetal` can construct one.
#[must_use]
pub struct ValidatedSecretKey {
    params_id: u8,
    digest: [u8; 32],
}

impl core::fmt::Debug for ValidatedSecretKey {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("ValidatedSecretKey")
            .field("params_id", &self.params_id)
            .field("digest", &"[REDACTED]")
            .finish()
    }
}

impl Drop for ValidatedSecretKey {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.digest);
    }
}

/// Digest bound into `ValidatedSecretKey`.
fn sk_digest(params_id: u8, sl_raw: &[u8], sr_raw: &[u8], s_rej: &[u8], pk_hash: &[u8; 32]) -> [u8; 32] {
    domain::shake256_32(domain::BM_SK_DIGEST, params_id, &[sl_raw, sr_raw, s_rej, pk_hash])
}

/// Test-only fault hooks for `decaps_baremetal_inner` (all off in production); all but
/// `token_branch_skip` are forwarded to the shared core.
#[derive(Copy, Clone, Default)]
struct BmFaults {
    /// Abort FO check A of branch 1 before its first row.
    fo_a_loop_abort: bool,
    /// Flip branch 1's check-B result after it is computed.
    fo_b_post_flip: bool,
    /// Flip the accept selector after it is computed.
    any_flip: bool,
    /// Flip branch 1's reject-path precondition copy (`has_ker & solve_ok`) after it is computed.
    pre_b_flip: bool,
    /// Flip the final accept-mux selector copy `sel` (after the fault masks are computed).
    sel_flip: bool,
    /// Skip the early `UnvalidatedSecretKey` return (instruction skip on the token branch).
    token_branch_skip: bool,
}

impl BmFaults {
    fn core(&self) -> CoreFaults {
        CoreFaults {
            fo_a_loop_abort: self.fo_a_loop_abort,
            fo_b_post_flip: self.fo_b_post_flip,
            any_flip: self.any_flip,
            pre_b_flip: self.pre_b_flip,
            sel_flip: self.sel_flip,
        }
    }
}

/// Minimum `Fp` scratchpad length required by `keygen_baremetal` and `expand_sk_baremetal`:
/// `2*v*o (S_L, S_R) + v*v (L) + 2*v*o (P, Q) + v*o (tmp) = v*v + 5*v*o`.
#[inline]
pub const fn keygen_scratch_fp_len(params: Params) -> usize {
    let v = params.v();
    let o = params.o;
    v * v + 5 * v * o
}

/// Minimum `Fp` scratchpad length required by `encaps_baremetal`:
/// `K (r) + 2*n*r_e (U, V) + v*v (L) + v*o (P) + o*v (Q)`. The ciphertext buffer itself is
/// the accumulator.
#[inline]
pub const fn encaps_scratch_fp_len(params: Params) -> usize {
    let v = params.v();
    let o = params.o;
    params.k + 2 * params.n * params.r_e + v * v + 2 * v * o
}

/// Minimum `Fp` scratchpad length required by `decaps_baremetal`: the shared core's scratch
/// (`S_L`, `S_R`, `R_i` and the ciphertext are read in place from the caller's bytes).
#[inline]
pub const fn decaps_scratch_fp_len(params: Params) -> usize {
    core_scratch_fp_len(params)
}

/// Minimum `u8` scratchpad length required by `decaps_baremetal`.
#[inline]
pub const fn decaps_scratch_u8_len(params: Params) -> usize {
    core_scratch_u8_len(params)
}

/// Constant-time 32-byte equality.
#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut d = 0u8;
    for i in 0..32 {
        d |= a[i] ^ b[i];
    }
    opaque(d) == 0
}

/// KeyGen shared by `keygen_baremetal` and `expand_sk_baremetal`. Writes `pk_out`
/// (`params.pk_bytes()`), leaves `S_L || S_R` in `scratch_fp[..2*v*o]`, wipes the rest of the
/// scratch, and returns `s_rej`. The caller checks all lengths and wipes `scratch_fp`.
///
/// `R_i = (S_L^T L_i + Q_i) S_R + S_L^T P_i` (characteristic 2: no sign), as scalar-times-row
/// updates: row `i` of `S_L^T L_i` is `sum_t S_L[t, i] L_i[t, :]`.
fn keygen_into(params: Params, seed: &[u8; KEYGEN_SEED_BYTES], pk_out: &mut [u8], scratch_fp: &mut [Fp]) -> [u8; REJ_SEED_BYTES] {
    let v = params.v();
    let o = params.o;
    let vo = v * o;
    let vv = v * v;
    let oo = o * o;

    let (s_l, rest) = scratch_fp.split_at_mut(vo);
    let (s_r, rest) = rest.split_at_mut(vo);
    let (l_buf, rest) = rest.split_at_mut(vv);
    let (p_buf, rest) = rest.split_at_mut(vo);
    let (q_buf, rest) = rest.split_at_mut(vo);
    let (tmp_ov, _) = rest.split_at_mut(vo);

    let pk_seed = domain::shake256_32(domain::PKSEED, params.id, &[&seed[..32]]);
    let mut xof = domain::shake256(domain::KEYGEN, params.id);
    xof.update(&pk_seed);
    xof.update(&seed[32..]);
    let s_rej = xof.squeeze_96();
    xof.squeeze_fp(s_l);
    xof.squeeze_fp(s_r);

    pk_out[0] = params.id;
    pk_out[1..33].copy_from_slice(&pk_seed);

    for idx in 0..params.k {
        expand_blocks(params, &pk_seed, idx, l_buf, p_buf, q_buf);
        let r_dst = Fp::slice_from_bytes_mut(&mut pk_out[33 + idx * oo..33 + (idx + 1) * oo]);
        for row in 0..o {
            let tmp_row = &mut tmp_ov[row * v..(row + 1) * v];
            tmp_row.copy_from_slice(&q_buf[row * v..(row + 1) * v]);
            let r_row = &mut r_dst[row * o..(row + 1) * o];
            r_row.fill(Fp::ZERO);
            for t_i in 0..v {
                let mut tab = MulTab::new(s_l[t_i * o + row]);
                crate::simd::axpy_tab(tmp_row, &tab, &l_buf[t_i * v..(t_i + 1) * v]);
                crate::simd::axpy_tab(r_row, &tab, &p_buf[t_i * o..(t_i + 1) * o]);
                tab.zeroize();
            }
            for t_i in 0..v {
                axpy(r_row, tmp_row[t_i], &s_r[t_i * o..(t_i + 1) * o]);
            }
        }
    }

    zeroize_fp(&mut scratch_fp[2 * vo..]);
    s_rej
}

/// Pure `#![no_std]` zero-`alloc` deterministic `BiVine-KEM` KeyGen writing `pk_out`
/// (`params.pk_bytes()`) and the serialized secret key `sk_out = id || seed`
/// (`params.sk_bytes()`). 100% bit-exact to `kem::keygen_deterministic`.
pub fn keygen_baremetal(
    params: Params,
    seed: &[u8; KEYGEN_SEED_BYTES],
    pk_out: &mut [u8],
    sk_out: &mut [u8],
    scratch_fp: &mut [Fp],
) -> Result<(), BareMetalError> {
    let _dit = crate::ct::DitGuard::new();
    if !params.validate() {
        return Err(BareMetalError::InvalidParams);
    }
    if pk_out.len() != params.pk_bytes() || sk_out.len() != params.sk_bytes() {
        return Err(BareMetalError::OutputBufferTooSmall);
    }
    if scratch_fp.len() < keygen_scratch_fp_len(params) {
        return Err(BareMetalError::ScratchpadTooSmall);
    }
    let mut s_rej = keygen_into(params, seed, pk_out, scratch_fp);
    sk_out[0] = params.id;
    sk_out[1..].copy_from_slice(seed);
    zeroize_bytes(&mut s_rej);
    zeroize_fp(scratch_fp);
    Ok(())
}

/// Derive the in-RAM expanded key `esk_out = id || S_L || S_R || s_rej || pk_bytes`
/// (`params.expanded_sk_bytes()`) from a serialized secret key `id || seed`, and return the
/// `ValidatedSecretKey` token that `decaps_baremetal` requires. The expanded key is consistent
/// by construction (it is a KeyGen), so there is nothing to validate beyond length and `id`.
/// Uses the KeyGen scratch size and wipes all scratch before returning.
pub fn expand_sk_baremetal(
    params: Params,
    sk_bytes: &[u8],
    esk_out: &mut [u8],
    scratch_fp: &mut [Fp],
) -> Result<ValidatedSecretKey, BareMetalError> {
    let _dit = crate::ct::DitGuard::new();
    if !params.validate() {
        return Err(BareMetalError::InvalidParams);
    }
    if sk_bytes.len() != params.sk_bytes() || sk_bytes[0] != params.id {
        return Err(BareMetalError::InvalidSecretKey);
    }
    if esk_out.len() != params.expanded_sk_bytes() {
        return Err(BareMetalError::OutputBufferTooSmall);
    }
    if scratch_fp.len() < keygen_scratch_fp_len(params) {
        return Err(BareMetalError::ScratchpadTooSmall);
    }
    let vo = params.v() * params.o;
    let mut seed = [0u8; KEYGEN_SEED_BYTES];
    seed.copy_from_slice(&sk_bytes[1..]);
    let (head, pk_out) = esk_out.split_at_mut(1 + 2 * vo + REJ_SEED_BYTES);
    let mut s_rej = keygen_into(params, &seed, pk_out, scratch_fp);
    zeroize_bytes(&mut seed);
    head[0] = params.id;
    head[1..1 + 2 * vo].copy_from_slice(Fp::slice_as_bytes(&scratch_fp[..2 * vo]));
    head[1 + 2 * vo..].copy_from_slice(&s_rej);
    let pk_hash = domain::shake256_32(domain::PKHASH, params.id, &[pk_out]);
    let digest = sk_digest(params.id, &head[1..1 + vo], &head[1 + vo..1 + 2 * vo], &s_rej, &pk_hash);
    zeroize_bytes(&mut s_rej);
    zeroize_fp(scratch_fp);
    Ok(ValidatedSecretKey { params_id: params.id, digest })
}

/// Pure `#![no_std]` zero-`alloc` deterministic `BiVine-KEM` Encapsulation reading `pk_bytes`
/// (`params.pk_bytes()`) and writing the ciphertext directly into `ct_out`
/// (`params.ct_bytes()`). 100% bit-exact to `kem::encaps_deterministic`.
pub fn encaps_baremetal(
    params: Params,
    pk_bytes: &[u8],
    m: &[u8; ENCAPS_SEED_BYTES],
    ct_out: &mut [u8],
    scratch_fp: &mut [Fp],
) -> Result<SharedSecret, BareMetalError> {
    let _dit = crate::ct::DitGuard::new();
    if !params.validate() {
        return Err(BareMetalError::InvalidParams);
    }
    if pk_bytes.len() != params.pk_bytes() || pk_bytes[0] != params.id {
        return Err(BareMetalError::InvalidPublicKey);
    }
    if ct_out.len() != params.ct_bytes() {
        return Err(BareMetalError::OutputBufferTooSmall);
    }
    if scratch_fp.len() < encaps_scratch_fp_len(params) {
        return Err(BareMetalError::ScratchpadTooSmall);
    }

    let n = params.n;
    let v = params.v();
    let o = params.o;
    let re = params.r_e;
    let vv = v * v;
    let vo = v * o;
    let oo = o * o;
    let nr = n * re;

    let mut pk_seed = [0u8; 32];
    pk_seed.copy_from_slice(&pk_bytes[1..33]);
    let pk_hash = domain::shake256_32(domain::PKHASH, params.id, &[pk_bytes]);
    let r_blocks = Fp::slice_from_bytes(&pk_bytes[33..]);

    let (r_vec, rest) = scratch_fp.split_at_mut(params.k);
    let (u_mat, rest) = rest.split_at_mut(nr);
    let (v_mat, rest) = rest.split_at_mut(nr);
    let (l_buf, rest) = rest.split_at_mut(vv);
    let (p_buf, rest) = rest.split_at_mut(vo);
    let (q_buf, _) = rest.split_at_mut(vo);

    let mut xof_r = domain::shake256(domain::R, params.id);
    xof_r.update(&pk_hash);
    xof_r.update(m);
    xof_r.squeeze_fp(r_vec);

    let mut xof_e = domain::shake256(domain::E, params.id);
    xof_e.update(&pk_hash);
    xof_e.update(Fp::slice_as_bytes(r_vec));
    xof_e.squeeze_fp(u_mat);
    xof_e.squeeze_fp(v_mat);

    // C = U V^T + sum_i r_i M_i, accumulated in the output buffer.
    let c = Fp::slice_from_bytes_mut(ct_out);
    for i in 0..n {
        let u_row = &u_mat[i * re..(i + 1) * re];
        for j in 0..n {
            c[i * n + j] = dot_fp(u_row, &v_mat[j * re..(j + 1) * re]);
        }
    }
    for idx in 0..params.k {
        expand_blocks(params, &pk_seed, idx, l_buf, p_buf, q_buf);
        let mut tab = MulTab::new(r_vec[idx]);
        accumulate_blocks_one(params, l_buf, p_buf, q_buf, &r_blocks[idx * oo..(idx + 1) * oo], &tab, c);
        tab.zeroize();
    }

    let mut xof_ss = domain::shake256(domain::SS, params.id);
    xof_ss.update(&pk_hash);
    xof_ss.update(Fp::slice_as_bytes(r_vec));
    xof_ss.update(ct_out);
    let ss = SharedSecret::new(xof_ss.squeeze_32());

    zeroize_fp(scratch_fp);
    Ok(ss)
}

/// Pure `#![no_std]` zero-`alloc` constant-time `BiVine-KEM` decapsulation of `ct_bytes`
/// (`params.ct_bytes()`) with the expanded key `esk_bytes` (`params.expanded_sk_bytes()`).
/// Runs the shared core `decaps_core::decaps_core` (both kernel branches, redundant FO
/// decision), 100% bit-exact to `kem::decaps`, and wipes all scratch.
///
/// `vsk` must be the token `expand_sk_baremetal` returned with these exact bytes; the binding
/// is re-checked on every call (`UnvalidatedSecretKey` otherwise). Returns `FaultDetected` if
/// the redundant FO decision is inconsistent; on that path the would-be output is the
/// implicit-rejection key and it is wiped, never returned.
pub fn decaps_baremetal(
    params: Params,
    esk_bytes: &[u8],
    vsk: &ValidatedSecretKey,
    ct_bytes: &[u8],
    scratch_fp: &mut [Fp],
    scratch_u8: &mut [u8],
) -> Result<SharedSecret, BareMetalError> {
    let _dit = crate::ct::DitGuard::new();
    decaps_baremetal_inner(params, esk_bytes, vsk, ct_bytes, scratch_fp, scratch_u8, BmFaults::default())
}

fn decaps_baremetal_inner(
    params: Params,
    esk_bytes: &[u8],
    vsk: &ValidatedSecretKey,
    ct_bytes: &[u8],
    scratch_fp: &mut [Fp],
    scratch_u8: &mut [u8],
    faults: BmFaults,
) -> Result<SharedSecret, BareMetalError> {
    if !params.validate() {
        return Err(BareMetalError::InvalidParams);
    }
    if esk_bytes.len() != params.expanded_sk_bytes() || esk_bytes[0] != params.id {
        return Err(BareMetalError::InvalidSecretKey);
    }
    if ct_bytes.len() != params.ct_bytes() {
        return Err(BareMetalError::InvalidCiphertext);
    }
    if scratch_fp.len() < decaps_scratch_fp_len(params) || scratch_u8.len() < decaps_scratch_u8_len(params) {
        return Err(BareMetalError::ScratchpadTooSmall);
    }

    let vo = params.v() * params.o;
    let sl_raw = &esk_bytes[1..1 + vo];
    let sr_raw = &esk_bytes[1 + vo..1 + 2 * vo];
    let s_rej_raw = &esk_bytes[1 + 2 * vo..1 + 2 * vo + REJ_SEED_BYTES];
    let pk_bytes = &esk_bytes[1 + 2 * vo + REJ_SEED_BYTES..];
    if pk_bytes[0] != params.id {
        return Err(BareMetalError::InvalidSecretKey);
    }

    let mut pk_seed = [0u8; 32];
    pk_seed.copy_from_slice(&pk_bytes[1..33]);
    let pk_hash = domain::shake256_32(domain::PKHASH, params.id, &[pk_bytes]);
    let mut digest = sk_digest(params.id, sl_raw, sr_raw, s_rej_raw, &pk_hash);
    let token_ok = ct_eq_32(&digest, &vsk.digest) & (vsk.params_id == params.id);
    zeroize_bytes(&mut digest);
    // A skipped early return must still not release `ss_ok`: the token result is also folded
    // into both fault masks of the core.
    let tok_bad = opaque(0u8.wrapping_sub((!token_ok) as u8));
    if !opaque(token_ok) && !faults.token_branch_skip {
        return Err(BareMetalError::UnvalidatedSecretKey);
    }

    let mut s_rej = [0u8; REJ_SEED_BYTES];
    s_rej.copy_from_slice(s_rej_raw);
    let sk = SkView {
        params,
        s_l: Fp::slice_from_bytes(sl_raw),
        s_r: Fp::slice_from_bytes(sr_raw),
        s_rej: &s_rej,
        pk_hash: &pk_hash,
    };
    let passes = StreamPasses { params, pk_seed: &pk_seed, r_blocks: Fp::slice_from_bytes(&pk_bytes[33..]) };
    let res = decaps_core(&sk, ct_bytes, &passes, scratch_fp, scratch_u8, faults.core(), tok_bad);
    zeroize_bytes(&mut s_rej);
    zeroize_fp(scratch_fp);

    let mut out = res.ss;
    if opaque(res.fault) {
        zeroize_bytes(&mut out);
        return Err(BareMetalError::FaultDetected);
    }
    if opaque(res.fault) {
        zeroize_bytes(&mut out);
        return Err(BareMetalError::FaultDetected);
    }
    let ss = SharedSecret::new(out);
    zeroize_bytes(&mut out);
    Ok(ss)
}

/// Zero-`alloc` 2nd-order ($2$-SNI) 3-share ISW Boolean AND on `u64` (`Lean Theorem 76`).
#[inline]
pub fn sec_and3_u64_nostd(a: [u64; 3], b: [u64; 3], r01: u64, r02: u64, r12: u64) -> [u64; 3] {
    let bb = crate::ct::opaque;
    let z01 = bb(bb(r01 ^ (a[0] & b[1])) ^ (a[1] & b[0]));
    let z02 = bb(bb(r02 ^ (a[0] & b[2])) ^ (a[2] & b[0]));
    let z12 = bb(bb(r12 ^ (a[1] & b[2])) ^ (a[2] & b[1]));
    [
        bb(bb((a[0] & b[0]) ^ r01) ^ r02),
        bb(bb((a[1] & b[1]) ^ z01) ^ r12),
        bb(bb((a[2] & b[2]) ^ z02) ^ z12),
    ]
}

/// Zero-`alloc` Barthe-et-al. 2nd-order ($2$-SNI) 3-share refresh of XOR shares over GF(2^8)
/// (`Lean Theorem 77`): each mask is added to two shares, so the sum is unchanged.
#[inline]
pub fn isw_refresh3_fp_nostd(a: [Fp; 3], r01: Fp, r02: Fp, r12: Fp) -> [Fp; 3] {
    let bb = crate::ct::opaque;
    [
        bb(bb(a[0] + r01) + r02),
        bb(bb(a[1] + r12) + r01),
        bb(bb(a[2] + r02) + r12),
    ]
}

/// Pure zero-`alloc` stack-only test suite that executes even under
/// `cargo test --release --lib --no-default-features` (ZERO `alloc`, ZERO heap!).
#[cfg(test)]
mod nostd_tests {
    use super::*;

    #[test]
    fn test_pure_nostd_zero_alloc_stack_kem_and_sk_expansion() {
        const P: Params = Params::TOY;
        const PK_LEN: usize = P.pk_bytes();
        const SK_LEN: usize = P.sk_bytes();
        const ESK_LEN: usize = P.expanded_sk_bytes();
        const CT_LEN: usize = P.ct_bytes();
        const FP_LEN: usize = if decaps_scratch_fp_len(P) > keygen_scratch_fp_len(P) {
            decaps_scratch_fp_len(P)
        } else {
            keygen_scratch_fp_len(P)
        };
        const U8_LEN: usize = decaps_scratch_u8_len(P);

        let seed = [0xA5u8; KEYGEN_SEED_BYTES];
        let msg = [0x5Au8; ENCAPS_SEED_BYTES];
        let mut pk = [0u8; PK_LEN];
        let mut sk = [0u8; SK_LEN];
        let mut esk = [0u8; ESK_LEN];
        let mut ct = [0u8; CT_LEN];
        let mut fp = [Fp::ZERO; FP_LEN];
        let mut u8s = [0u8; U8_LEN];

        keygen_baremetal(P, &seed, &mut pk, &mut sk, &mut fp).unwrap();
        assert_eq!(sk[0], P.id);
        assert_eq!(&sk[1..], &seed[..]);
        let vsk = expand_sk_baremetal(P, &sk, &mut esk, &mut fp).unwrap();
        assert!(fp.iter().all(|&x| x == Fp::ZERO));
        assert_eq!(&esk[1 + 2 * P.v() * P.o + REJ_SEED_BYTES..], &pk[..]);

        // A serialized key with the wrong id is refused.
        let mut bad_sk = sk;
        bad_sk[0] ^= 1;
        assert_eq!(
            expand_sk_baremetal(P, &bad_sk, &mut esk, &mut fp).err(),
            Some(BareMetalError::InvalidSecretKey)
        );
        let vsk2 = expand_sk_baremetal(P, &sk, &mut esk, &mut fp).unwrap();
        assert_eq!(vsk2.digest, vsk.digest, "expansion is deterministic");

        let ss_enc = encaps_baremetal(P, &pk, &msg, &mut ct, &mut fp).unwrap();
        let ss_dec = decaps_baremetal(P, &esk, &vsk, &ct, &mut fp, &mut u8s).unwrap();
        assert_eq!(ss_enc, ss_dec);
        assert!(fp.iter().all(|&x| x == Fp::ZERO));
        assert!(u8s.iter().all(|&x| x == 0));

        // Tampered CT -> implicit rejection (distinct from ss_enc)
        let mut bad_ct = ct;
        bad_ct[0] = (Fp::new(bad_ct[0]) + Fp::ONE).value();
        let ss_rej = decaps_baremetal(P, &esk, &vsk, &bad_ct, &mut fp, &mut u8s).unwrap();
        assert_ne!(ss_rej, ss_enc);

        // Normative SPEC.md §7 BiVine-Toy KAT shared secret check with zero alloc!
        let expected_ss: [u8; 32] = [
            0x51, 0x58, 0x92, 0x64, 0xc7, 0xa5, 0x85, 0xb3,
            0xe9, 0x6a, 0x58, 0x48, 0x32, 0xf3, 0x62, 0x7b,
            0xab, 0xd5, 0xae, 0xf5, 0x17, 0x0b, 0xa0, 0xd0,
            0x96, 0xb4, 0x93, 0xd6, 0xcb, 0xe0, 0x3f, 0xb2,
        ];
        assert_eq!(ss_dec, expected_ss);

        // Zero-alloc 3-share gadgets
        let c_u = sec_and3_u64_nostd(
            [0x1234_5678, 0xCAFE_BABE, 0x0F0F_F0F0],
            [0xFEDC_BA98, 0x1122_3344, 0x99AA_BBCC],
            0x1357_9BDF,
            0xAAAA_BBBB,
            0x5555_6666,
        );
        assert_eq!(
            c_u[0] ^ c_u[1] ^ c_u[2],
            (0x1234_5678u64 ^ 0xCAFE_BABE ^ 0x0F0F_F0F0)
                & (0xFEDC_BA98u64 ^ 0x1122_3344 ^ 0x99AA_BBCC)
        );
        let y_fp = isw_refresh3_fp_nostd(
            [Fp::new(73), Fp::new(199), Fp::new(241)],
            Fp::new(17),
            Fp::new(88),
            Fp::new(203),
        );
        assert_eq!(
            y_fp[0] + y_fp[1] + y_fp[2],
            Fp::new(73) + Fp::new(199) + Fp::new(241)
        );
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::kem::{decaps, encaps_deterministic, keygen_deterministic};
    use crate::xof::Shake256;
    use alloc::vec;

    #[test]
    fn test_baremetal_zero_alloc_full_kem_bit_exact_all_tiers() {
        for params in [
            Params::TOY,
            Params::BIVINE_128,
            Params::BIVINE_192,
            Params::BIVINE_256,
        ] {
            let seed = crate::xof::shake256_96(b"baremetal-seed", &[&[params.id]]);
            let m = crate::xof::shake256_96(b"baremetal-msg", &[&[params.id]]);

            let (pk_ref, sk_ref) = keygen_deterministic(params, &seed);
            let (ct_ref, ss_ref) = encaps_deterministic(&pk_ref, &m);

            let mut pk_out = vec![0u8; params.pk_bytes()];
            let mut sk_out = vec![0u8; params.sk_bytes()];
            let mut kg_fp = vec![Fp::ZERO; keygen_scratch_fp_len(params)];
            keygen_baremetal(params, &seed, &mut pk_out, &mut sk_out, &mut kg_fp)
                .expect("baremetal keygen must succeed");
            assert_eq!(pk_out, pk_ref.to_bytes());
            assert_eq!(sk_out, sk_ref.to_bytes().as_slice());
            assert!(kg_fp.iter().all(|&x| x == Fp::ZERO), "keygen scratchpad must be scrubbed");
            let mut esk = vec![0u8; params.expanded_sk_bytes()];
            let vsk = expand_sk_baremetal(params, &sk_out, &mut esk, &mut kg_fp)
                .expect("freshly generated key must expand");
            assert!(kg_fp.iter().all(|&x| x == Fp::ZERO), "expand scratchpad must be scrubbed");

            let mut ct_out = vec![0u8; params.ct_bytes()];
            let mut enc_fp = vec![Fp::ZERO; encaps_scratch_fp_len(params)];
            let ss_bm = encaps_baremetal(params, &pk_out, &m, &mut ct_out, &mut enc_fp)
                .expect("baremetal encaps must succeed");
            assert_eq!(ct_out, ct_ref.to_bytes());
            assert_eq!(ss_bm, ss_ref);
            assert!(enc_fp.iter().all(|&x| x == Fp::ZERO), "encaps scratchpad must be scrubbed");

            let mut dec_fp = vec![Fp::ZERO; decaps_scratch_fp_len(params)];
            let mut dec_u8 = vec![0u8; decaps_scratch_u8_len(params)];
            let ss_dec = decaps_baremetal(params, &esk, &vsk, &ct_out, &mut dec_fp, &mut dec_u8)
            .expect("baremetal decaps must succeed");
            assert_eq!(ss_dec, ss_ref);
            assert!(dec_fp.iter().all(|&x| x == Fp::ZERO), "decaps Fp scratchpad must be scrubbed");
            assert!(dec_u8.iter().all(|&x| x == 0), "decaps u8 scratchpad must be scrubbed");

            // Tampered CT -> bit-exact implicit rejection matching `kem::decaps`!
            let mut bad_ct_bytes = ct_out.clone();
            bad_ct_bytes[0] = (Fp::new(bad_ct_bytes[0]) + Fp::ONE).value();
            let mut bad_ct_ref = ct_ref.clone();
            bad_ct_ref.c.data[0] += Fp::ONE;
            let ss_bad_bm = decaps_baremetal(
                params,
                &esk,
                &vsk,
                &bad_ct_bytes,
                &mut dec_fp,
                &mut dec_u8,
            )
            .expect("baremetal implicit rej must succeed");
            assert_eq!(ss_bad_bm, decaps(&sk_ref, &bad_ct_ref));
            assert_ne!(ss_bad_bm, ss_ref);
        }
    }

    /// `decaps_baremetal` must refuse expanded keys whose bytes changed after
    /// `expand_sk_baremetal` produced them, and tokens issued for a different key.
    #[test]
    fn test_baremetal_validated_key_token_binding() {
        let p = Params::TOY;
        let mut pk = vec![0u8; p.pk_bytes()];
        let mut sk = vec![0u8; p.sk_bytes()];
        let mut ct = vec![0u8; p.ct_bytes()];
        let mut kg_fp = vec![Fp::ZERO; keygen_scratch_fp_len(p)];
        let mut fp = vec![Fp::ZERO; decaps_scratch_fp_len(p)];
        let mut u8s = vec![0u8; decaps_scratch_u8_len(p)];
        keygen_baremetal(p, &[0x31u8; KEYGEN_SEED_BYTES], &mut pk, &mut sk, &mut kg_fp).unwrap();
        let mut esk = vec![0u8; p.expanded_sk_bytes()];
        let vsk = expand_sk_baremetal(p, &sk, &mut esk, &mut kg_fp).unwrap();
        let mut enc_fp = vec![Fp::ZERO; encaps_scratch_fp_len(p)];
        let _ss = encaps_baremetal(p, &pk, &[0x32u8; ENCAPS_SEED_BYTES], &mut ct, &mut enc_fp).unwrap();
        assert!(decaps_baremetal(p, &esk, &vsk, &ct, &mut fp, &mut u8s).is_ok());

        let vo = p.v() * p.o;
        let r0_off = 1 + 2 * vo + REJ_SEED_BYTES + 33;
        for off in [r0_off, 1 /* S_L[0] */, 1 + vo /* S_R[0] */, 1 + 2 * vo /* s_rej[0] */] {
            let mut bad = esk.clone();
            bad[off] = if off == 1 + 2 * vo { bad[off] ^ 1 } else { (Fp::new(bad[off]) + Fp::ONE).value() };
            assert_eq!(
                decaps_baremetal(p, &bad, &vsk, &ct, &mut fp, &mut u8s),
                Err(BareMetalError::UnvalidatedSecretKey),
                "expanded key modified at byte {off} must be refused"
            );
        }

        let mut sk2 = vec![0u8; p.sk_bytes()];
        let mut pk2 = vec![0u8; p.pk_bytes()];
        keygen_baremetal(p, &[0x33u8; KEYGEN_SEED_BYTES], &mut pk2, &mut sk2, &mut kg_fp).unwrap();
        let mut esk2 = vec![0u8; p.expanded_sk_bytes()];
        let vsk2 = expand_sk_baremetal(p, &sk2, &mut esk2, &mut kg_fp).unwrap();
        assert_eq!(
            decaps_baremetal(p, &esk, &vsk2, &ct, &mut fp, &mut u8s),
            Err(BareMetalError::UnvalidatedSecretKey)
        );
        // An instruction skip on the token branch must still abort (token folded into both
        // fault masks), for a mismatched token and for a key modified after validation.
        let skip = BmFaults { token_branch_skip: true, ..Default::default() };
        let mut bad = esk.clone();
        bad[1] = (Fp::new(bad[1]) + Fp::ONE).value();
        for (name, key, token) in [("foreign token", &esk, &vsk2), ("modified key", &bad, &vsk)] {
            assert_eq!(
                decaps_baremetal_inner(p, key, token, &ct, &mut fp, &mut u8s, skip),
                Err(BareMetalError::FaultDetected),
                "skipped token branch ({name}) must be detected"
            );
        }
        assert!(decaps_baremetal_inner(p, &esk, &vsk, &ct, &mut fp, &mut u8s, skip).is_ok());
    }

    /// Single faults on the FO decision (check-A loop abort, post-check flip of check B, flip of
    /// the accept selector) must abort with `FaultDetected` for valid, tampered, and random
    /// ciphertexts alike (so the abort does not reveal the kernel/solve bits), with scrubbed
    /// scratchpads.
    #[test]
    fn test_baremetal_redundant_fo_decision_single_faults() {
        let p = Params::TOY;
        let mut pk = vec![0u8; p.pk_bytes()];
        let mut sk = vec![0u8; p.sk_bytes()];
        let mut ct = vec![0u8; p.ct_bytes()];
        let mut kg_fp = vec![Fp::ZERO; keygen_scratch_fp_len(p)];
        let mut fp = vec![Fp::ZERO; decaps_scratch_fp_len(p)];
        let mut u8s = vec![0u8; decaps_scratch_u8_len(p)];
        keygen_baremetal(p, &[0x41u8; KEYGEN_SEED_BYTES], &mut pk, &mut sk, &mut kg_fp).unwrap();
        let mut esk = vec![0u8; p.expanded_sk_bytes()];
        let vsk = expand_sk_baremetal(p, &sk, &mut esk, &mut kg_fp).unwrap();
        let mut enc_fp = vec![Fp::ZERO; encaps_scratch_fp_len(p)];
        let ss_enc = encaps_baremetal(p, &pk, &[0x42u8; ENCAPS_SEED_BYTES], &mut ct, &mut enc_fp).unwrap();

        let mut tampered = ct.clone();
        tampered[0] = (Fp::new(tampered[0]) + Fp::ONE).value();
        let mut random = vec![0u8; p.ct_bytes()];
        let mut x = Shake256::new();
        x.update(b"bm-random-ct");
        let mut rf = vec![Fp::ZERO; p.ct_bytes()];
        x.squeeze_fp(&mut rf);
        for (d, f) in random.iter_mut().zip(rf.iter()) {
            *d = f.value();
        }

        let ok = decaps_baremetal_inner(p, &esk, &vsk, &ct, &mut fp, &mut u8s, BmFaults::default());
        assert_eq!(ok.unwrap(), ss_enc);

        let cases = [
            ("check-A loop abort", BmFaults { fo_a_loop_abort: true, ..Default::default() }),
            ("check-B post flip", BmFaults { fo_b_post_flip: true, ..Default::default() }),
            ("accept selector flip", BmFaults { any_flip: true, ..Default::default() }),
            ("reject precondition flip", BmFaults { pre_b_flip: true, ..Default::default() }),
            ("final mux selector flip", BmFaults { sel_flip: true, ..Default::default() }),
        ];
        for (name, f) in cases {
            for (ct_name, c) in [("valid", &ct), ("tampered", &tampered), ("random", &random)] {
                assert_eq!(
                    decaps_baremetal_inner(p, &esk, &vsk, c, &mut fp, &mut u8s, f),
                    Err(BareMetalError::FaultDetected),
                    "single fault `{name}` on {ct_name} ciphertext must be detected"
                );
                assert!(fp.iter().all(|&v| v == Fp::ZERO));
                assert!(u8s.iter().all(|&v| v == 0));
            }
        }
    }

    #[test]
    fn test_baremetal_error_paths_and_3share_nostd_gadgets() {
        let p = Params::TOY;
        let bad_p = Params { name: "bad", id: 9, o: 0, n: 0, k: 0, r_e: 0 };
        let seed = [0x11u8; KEYGEN_SEED_BYTES];
        let m = [0x22u8; ENCAPS_SEED_BYTES];

        let mut pk = vec![0u8; p.pk_bytes()];
        let mut sk = vec![0u8; p.sk_bytes()];
        let mut ct = vec![0u8; p.ct_bytes()];
        let mut fp = vec![Fp::ZERO; decaps_scratch_fp_len(p)];
        let mut u8s = vec![0u8; decaps_scratch_u8_len(p)];

        assert_eq!(
            keygen_baremetal(bad_p, &seed, &mut pk, &mut sk, &mut fp),
            Err(BareMetalError::InvalidParams)
        );
        assert_eq!(
            keygen_baremetal(p, &seed, &mut pk[..10], &mut sk, &mut fp),
            Err(BareMetalError::OutputBufferTooSmall)
        );
        assert_eq!(
            keygen_baremetal(p, &seed, &mut pk, &mut sk, &mut fp[..10]),
            Err(BareMetalError::ScratchpadTooSmall)
        );
        keygen_baremetal(p, &seed, &mut pk, &mut sk, &mut fp).unwrap();
        let mut kg_fp = vec![Fp::ZERO; keygen_scratch_fp_len(p)];
        let mut esk = vec![0u8; p.expanded_sk_bytes()];
        let vsk = expand_sk_baremetal(p, &sk, &mut esk, &mut kg_fp).unwrap();

        let mut bad_pk = pk.clone();
        bad_pk[0] ^= 1;
        assert_eq!(
            encaps_baremetal(p, &bad_pk, &m, &mut ct, &mut fp),
            Err(BareMetalError::InvalidPublicKey)
        );
        assert_eq!(
            encaps_baremetal(p, &pk[..10], &m, &mut ct, &mut fp),
            Err(BareMetalError::InvalidPublicKey)
        );
        let ss_e = encaps_baremetal(p, &pk, &m, &mut ct, &mut fp).unwrap();
        let ss_d = decaps_baremetal(p, &esk, &vsk, &ct, &mut fp, &mut u8s).unwrap();
        assert_eq!(ss_e, ss_d);

        // Every byte is a field element: any ciphertext of the right length decapsulates (to
        // the implicit-rejection key when it is not valid); only the length is refused.
        let mut bad_ct = ct.clone();
        bad_ct[0] ^= 255;
        assert_ne!(decaps_baremetal(p, &esk, &vsk, &bad_ct, &mut fp, &mut u8s).unwrap(), ss_e);
        assert_eq!(
            decaps_baremetal(p, &esk, &vsk, &ct[..10], &mut fp, &mut u8s),
            Err(BareMetalError::InvalidCiphertext)
        );
        let mut bad_esk = esk.clone();
        bad_esk[0] ^= 1;
        assert_eq!(
            decaps_baremetal(p, &bad_esk, &vsk, &ct, &mut fp, &mut u8s),
            Err(BareMetalError::InvalidSecretKey)
        );
        assert_eq!(
            decaps_baremetal(p, &sk, &vsk, &ct, &mut fp, &mut u8s),
            Err(BareMetalError::InvalidSecretKey),
            "a serialized (seed) key is not an expanded key"
        );
        assert_eq!(
            expand_sk_baremetal(p, &sk[..10], &mut esk, &mut kg_fp).err(),
            Some(BareMetalError::InvalidSecretKey)
        );
        assert_eq!(
            expand_sk_baremetal(p, &sk, &mut esk[..10], &mut kg_fp).err(),
            Some(BareMetalError::OutputBufferTooSmall)
        );
        assert_eq!(
            decaps_baremetal(p, &esk, &vsk, &ct, &mut fp[..10], &mut u8s),
            Err(BareMetalError::ScratchpadTooSmall)
        );

        // Verify zero-alloc 3-share gadgets
        let a_u = [0x1234_5678_9ABC_DEF0u64, 0xCAFE_BABE_DEAD_BEEF, 0x0F0F_F0F0_AAAA_5555];
        let b_u = [0xFEDC_BA98_7654_3210u64, 0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00];
        let c_u = sec_and3_u64_nostd(a_u, b_u, 0x1357_9BDF_2468_ACE0, 0xAAAA_BBBB_CCCC_DDDD, 0x5555_6666_7777_8888);
        assert_eq!(c_u[0] ^ c_u[1] ^ c_u[2], (a_u[0] ^ a_u[1] ^ a_u[2]) & (b_u[0] ^ b_u[1] ^ b_u[2]));

        let a_fp = [Fp::new(73), Fp::new(199), Fp::new(241)];
        let y_fp = isw_refresh3_fp_nostd(a_fp, Fp::new(17), Fp::new(88), Fp::new(203));
        assert_eq!(y_fp[0] + y_fp[1] + y_fp[2], a_fp[0] + a_fp[1] + a_fp[2]);
    }
}
