//! Zero-`alloc`, Pure `#![no_std]` Bare-Metal Secure-Element API (`baremetal`).
//!
//! Compiles with `--no-default-features` (**zero `std`, zero `alloc`, zero heap**) so
//! `BiVine-KEM v2` **KeyGen, Encaps, oblivious constant-time Decaps**, and 3-share ($2$-SNI)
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
//! fault) plus a `ValidatedSecretKey` token that binds decapsulation to a key that passed
//! `validate_sk_baremetal` and is re-checked on every call. The 3-share gadgets below are
//! building blocks only; they are not wired into `decaps_baremetal`.
//!
//! On 32-bit targets, field reductions use 32-bit-only folding (no `UMULL`/`UMLAL`), whose
//! timing is data-independent on Cortex-M3 (see `field::Fp::from_u32`).

use crate::field::{Fp, SharedSecret, zeroize_bytes, zeroize_fp, zeroize_u32};
use crate::params::{ENCAPS_SEED_BYTES, KEYGEN_SEED_BYTES, Params, REJ_SEED_BYTES};
use crate::simd::{
    axpy_u32, ct_cswap_slice, ct_elim_or_write, ct_row_elim, ct_select_into, dot_fp,
};
use crate::xof::{Shake128, Shake256, shake256_32};

/// Errors returned by zero-`alloc` bare-metal routines.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BareMetalError {
    /// Invalid or degenerate parameter set.
    InvalidParams,
    /// Caller output buffer does not match the exact wire size (`pk_bytes`, `sk_bytes`, `ct_bytes`).
    OutputBufferTooSmall,
    /// Caller scratchpad slice is smaller than the required minimum (`*_scratch_*_len`).
    ScratchpadTooSmall,
    /// Public key wire bytes failed length, param-id, or canonical F_251 (`< 251`) validation.
    InvalidPublicKey,
    /// Secret key wire bytes failed length, param-id, embedded PK, or canonical F_251 validation.
    InvalidSecretKey,
    /// Ciphertext wire bytes failed length or canonical F_251 (`< 251`) validation.
    InvalidCiphertext,
    /// `sk_bytes` differ from the key that produced the supplied `ValidatedSecretKey`
    /// (storage corruption, tampering, or a token for a different key).
    UnvalidatedSecretKey,
    /// The redundant FO decision detected an inconsistency (fault injection or glitch).
    /// No secret-dependent output is returned.
    FaultDetected,
}

/// Token proving that `validate_sk_baremetal` accepted a particular secret key: a digest of
/// the key's secret part (`S_L`, `S_R`, `s_rej`) and its public-key hash. `decaps_baremetal`
/// requires it and recomputes the digest on every call, so a key that was never validated,
/// or whose stored bytes changed after validation, is refused (`UnvalidatedSecretKey`).
/// Only `validate_sk_baremetal` can construct one.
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
    shake256_32(b"BiVine2-BM-SK-DIGEST", &[&[params_id], sl_raw, sr_raw, s_rej, pk_hash])
}

/// Test-only fault hooks for `decaps_baremetal_inner` (all off in production).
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

/// Minimum `Fp` scratchpad length required by `keygen_baremetal`:
/// `4*v*o (S_L, S_R, S_L^T, S_R^T) + v*v (L) + 2*v*o (P, Q) + v*o (tmp_ov) = v*v + 7*v*o`.
#[inline]
pub const fn keygen_scratch_fp_len(params: Params) -> usize {
    let v = params.v();
    let o = params.o;
    v * v + 7 * v * o
}

/// Minimum `u32` scratchpad length required by `keygen_baremetal`: `v + o`.
#[inline]
pub const fn keygen_scratch_u32_len(params: Params) -> usize {
    params.v() + params.o
}

/// Minimum `Fp` scratchpad length required by `encaps_baremetal`:
/// `K (r) + 2*n*r_e (U, V) + v*v (L) + v*o (P) + o*v (Q) + o*o (R)`.
#[inline]
pub const fn encaps_scratch_fp_len(params: Params) -> usize {
    let v = params.v();
    let o = params.o;
    params.k + 2 * params.n * params.r_e + v * v + 2 * v * o + o * o
}

/// Minimum `u32` scratchpad length required by `encaps_baremetal`: `n * n`.
#[inline]
pub const fn encaps_scratch_u32_len(params: Params) -> usize {
    params.n * params.n
}

/// Minimum `Fp` scratchpad length required by `decaps_baremetal`.
#[inline]
pub const fn decaps_scratch_fp_len(params: Params) -> usize {
    let n = params.n;
    let v = params.v();
    let o = params.o;
    let k = params.k;
    let t = params.kernel_vecs_for_solve();
    let tn = t * n;
    let base = n * n
        + 4 * v * o
        + o * n
        + 2 * o * o
        + 2 * t * o
        + 4 * tn
        + 2 * tn * k
        + 2 * k;
    let w1 = o * o + 2 * o;
    let w2 = v * v + 2 * v * o + o * o;
    let w3 = (tn + 1) * (k + 1);
    let w4 = 2 * n * params.r_e;
    let m12 = if w1 > w2 { w1 } else { w2 };
    let m34 = if w3 > w4 { w3 } else { w4 };
    base + if m12 > m34 { m12 } else { m34 }
}

/// Minimum `u32` scratchpad length required by `decaps_baremetal`: `2 * n * n`.
#[inline]
pub const fn decaps_scratch_u32_len(params: Params) -> usize {
    2 * params.n * params.n
}

/// Minimum `u8` scratchpad length required by `decaps_baremetal`: `o * o + 2 * o + t`.
#[inline]
pub const fn decaps_scratch_u8_len(params: Params) -> usize {
    let o = params.o;
    o * o + 2 * o + params.kernel_vecs_for_solve()
}

#[inline]
fn ct_u8_is_zero_mask(x: u8) -> u8 {
    let v = x as u16;
    (v.wrapping_sub(1) >> 8) as u8
}

/// Constant-time 32-byte equality.
#[inline]
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut d = 0u8;
    for i in 0..32 {
        d |= a[i] ^ b[i];
    }
    core::hint::black_box(d) == 0
}

#[inline]
fn expand_public_blocks_nostd(
    params: Params,
    pk_seed: &[u8; 32],
    idx: usize,
    l_buf: &mut [Fp],
    p_buf: &mut [Fp],
    q_buf: &mut [Fp],
) {
    let mut xof = Shake128::new();
    xof.update(b"BiVine2-PUB");
    xof.update(&[params.id]);
    xof.update(pk_seed);
    xof.update(&(idx as u32).to_le_bytes());
    xof.squeeze_fp_public(l_buf);
    xof.squeeze_fp_public(p_buf);
    xof.squeeze_fp_public(q_buf);
}

/// Pure `#![no_std]` zero-`alloc` branchless constant-time right-nullspace extractor over F_251
/// (`o x o` matrix -> `t` kernel vectors of length `o`), bit-exact to `Matrix::ct_right_nullspace_fixed`.
fn ct_right_nullspace_nostd(
    mat: &[Fp],
    o: usize,
    t: usize,
    out_vecs: &mut [Fp], // t * o
    work_fp: &mut [Fp],  // >= o*o + 2*o
    work_u8: &mut [u8],  // >= o*o + 2*o + t
) -> u8 {
    let (a, rest_fp) = work_fp.split_at_mut(o * o);
    let (piv_row_buf, rest_fp) = rest_fp.split_at_mut(o);
    let (cur_vec, _) = rest_fp.split_at_mut(o);

    let (row_used, rest_u8) = work_u8.split_at_mut(o);
    let (is_piv_col, rest_u8) = rest_u8.split_at_mut(o);
    let (piv_onehot, rest_u8) = rest_u8.split_at_mut(o * o);
    let (slot_filled, _) = rest_u8.split_at_mut(t);

    a.copy_from_slice(&mat[..o * o]);
    row_used.fill(0);
    is_piv_col.fill(0);
    piv_onehot.fill(0);
    slot_filled.fill(0);
    out_vecs[..t * o].fill(Fp::ZERO);

    for c in 0..o {
        let mut found_mask: u8 = 0;
        for i in 0..o {
            let nz = a[i * o + c].ct_is_nonzero_mask();
            let avail = !row_used[i];
            let pick = (!found_mask) & avail & nz;
            piv_onehot[c * o + i] = pick;
            row_used[i] |= pick;
            found_mask |= pick;
        }
        is_piv_col[c] = found_mask;

        piv_row_buf.fill(Fp::ZERO);
        let mut piv_val = Fp::ZERO;
        for i in 0..o {
            let pm = piv_onehot[c * o + i];
            let row = &a[i * o..(i + 1) * o];
            piv_val = Fp::ct_select(row[c], piv_val, pm);
            ct_select_into(piv_row_buf, row, pm);
        }

        let inv = piv_val.inv();
        for j in 0..o {
            piv_row_buf[j] = piv_row_buf[j] * inv;
        }

        for i in 0..o {
            let pm = piv_onehot[c * o + i];
            let factor = Fp::ct_select(Fp::ZERO, a[i * o + c], pm);
            let eff_factor = Fp::ct_select(factor, Fp::ZERO, found_mask);
            let row = &mut a[i * o..(i + 1) * o];
            ct_elim_or_write(row, eff_factor, piv_row_buf, pm);
        }
    }

    for fc in 0..o {
        let is_free = !is_piv_col[fc];
        cur_vec.fill(Fp::ZERO);
        cur_vec[fc] = Fp::ct_select(Fp::ONE, Fp::ZERO, is_free);
        for pc in 0..o {
            let mut val = Fp::ZERO;
            for i in 0..o {
                let pm = piv_onehot[pc * o + i];
                val = Fp::ct_select(a[i * o + fc], val, pm);
            }
            let write_m = is_free & is_piv_col[pc];
            cur_vec[pc] = Fp::ct_select(-val, cur_vec[pc], write_m);
        }

        let mut placed: u8 = 0;
        for s in 0..t {
            let take = is_free & (!placed) & (!slot_filled[s]);
            ct_select_into(&mut out_vecs[s * o..(s + 1) * o], cur_vec, take);
            slot_filled[s] |= take;
            placed |= take;
        }
    }

    if t > 0 { slot_filled[0] } else { 0 }
}

/// Pure `#![no_std]` zero-`alloc` branchless constant-time overdetermined linear solver
/// `A * x = b` (`m x k`, `m >= k`), bit-exact to `Matrix::ct_solve_unique`.
fn ct_solve_unique_nostd(
    a_in: &[Fp],        // m * k
    b_in: &[Fp],        // m
    m: usize,
    k: usize,
    x_out: &mut [Fp],   // k
    work_fp: &mut [Fp], // >= (m + 1) * (k + 1)
) -> u8 {
    let cols = k + 1;
    let (aug, rest_fp) = work_fp.split_at_mut(m * cols);
    let (piv_buf, _) = rest_fp.split_at_mut(cols);

    for i in 0..m {
        aug[i * cols..i * cols + k].copy_from_slice(&a_in[i * k..(i + 1) * k]);
        aug[i * cols + k] = b_in[i];
    }

    let mut full_rank_mask: u8 = 0xFF;

    for c in 0..k {
        let mut found_mask: u8 = 0;
        for i in c..m {
            let nz = aug[i * cols + c].ct_is_nonzero_mask();
            let swap_m = (!found_mask) & nz;
            if c != i {
                let (left, right) = aug.split_at_mut(i * cols);
                ct_cswap_slice(&mut left[c * cols..(c + 1) * cols], &mut right[..cols], swap_m);
            }
            found_mask |= nz;
        }
        full_rank_mask &= found_mask;

        let inv = aug[c * cols + c].inv();
        let piv_slice = &mut aug[c * cols..(c + 1) * cols];
        for j in c..=k {
            piv_slice[j] = piv_slice[j] * inv;
        }
        piv_buf[c..=k].copy_from_slice(&piv_slice[c..=k]);

        for i in 0..m {
            if i != c {
                let factor = aug[i * cols + c];
                ct_row_elim(&mut aug[i * cols + c..i * cols + cols], factor, &piv_buf[c..=k]);
            }
        }
    }

    let mut consistent_mask: u8 = 0xFF;
    for i in k..m {
        consistent_mask &= aug[i * cols + k].ct_is_zero_mask();
    }

    for i in 0..k {
        x_out[i] = aug[i * cols + k];
    }

    full_rank_mask & consistent_mask
}

/// Pure `#![no_std]` zero-`alloc` deterministic `BiVine-KEM v2` KeyGen writing canonical wire
/// bytes directly into caller-owned `pk_out` (`params.pk_bytes()`) and `sk_out`
/// (`params.sk_bytes()`). 100% bit-exact to `kem::keygen_deterministic`.
pub fn keygen_baremetal(
    params: Params,
    seed: &[u8; KEYGEN_SEED_BYTES],
    pk_out: &mut [u8],
    sk_out: &mut [u8],
    scratch_fp: &mut [Fp],
    scratch_u32: &mut [u32],
) -> Result<(), BareMetalError> {
    if !params.validate() {
        return Err(BareMetalError::InvalidParams);
    }
    let pk_len = params.pk_bytes();
    let sk_len = params.sk_bytes();
    if pk_out.len() != pk_len || sk_out.len() != sk_len {
        return Err(BareMetalError::OutputBufferTooSmall);
    }
    if scratch_fp.len() < keygen_scratch_fp_len(params)
        || scratch_u32.len() < keygen_scratch_u32_len(params)
    {
        return Err(BareMetalError::ScratchpadTooSmall);
    }

    let v = params.v();
    let o = params.o;
    let vo = v * o;
    let vv = v * v;
    let oo = o * o;

    let (s_l, rest) = scratch_fp.split_at_mut(vo);
    let (s_r, rest) = rest.split_at_mut(vo);
    let (sl_t, rest) = rest.split_at_mut(vo);
    let (sr_t, rest) = rest.split_at_mut(vo);
    let (l_buf, rest) = rest.split_at_mut(vv);
    let (p_buf, rest) = rest.split_at_mut(vo);
    let (q_buf, rest) = rest.split_at_mut(vo);
    let (tmp_ov, _) = rest.split_at_mut(vo);
    let (acc_v, rest_u) = scratch_u32.split_at_mut(v);
    let (acc_o, _) = rest_u.split_at_mut(o);

    let pk_seed = shake256_32(b"BiVine-PKSEED", &[&[params.id], &seed[..32]]);
    let mut xof = Shake256::new();
    xof.update(b"BiVine-KEYGEN");
    xof.update(&[params.id]);
    xof.update(&pk_seed);
    xof.update(&seed[32..]);
    let mut s_rej = xof.squeeze_96();
    xof.squeeze_fp_secret_ct(s_l);
    xof.squeeze_fp_secret_ct(s_r);

    for r in 0..v {
        for c in 0..o {
            sl_t[c * v + r] = s_l[r * o + c];
            sr_t[c * v + r] = s_r[r * o + c];
        }
    }

    pk_out[0] = params.id;
    pk_out[1..33].copy_from_slice(&pk_seed);

    for idx in 0..params.k {
        expand_public_blocks_nostd(params, &pk_seed, idx, l_buf, p_buf, q_buf);
        let r_dst = &mut pk_out[33 + idx * oo..33 + (idx + 1) * oo];

        for row in 0..o {
            let sl_row = &sl_t[row * v..(row + 1) * v];
            acc_v.fill(0);
            acc_o.fill(0);
            for t_i in 0..v {
                let coeff = sl_row[t_i].value();
                axpy_u32(acc_v, coeff, &l_buf[t_i * v..(t_i + 1) * v]);
                axpy_u32(acc_o, coeff, &p_buf[t_i * o..(t_i + 1) * o]);
            }
            let tmp_row = &mut tmp_ov[row * v..(row + 1) * v];
            let q_row = &q_buf[row * v..(row + 1) * v];
            for col in 0..v {
                tmp_row[col] = Fp::from_u32(acc_v[col]) + q_row[col];
            }
            for col in 0..o {
                let prod = dot_fp(tmp_row, &sr_t[col * v..(col + 1) * v]);
                let val = -(prod + Fp::from_u32(acc_o[col]));
                r_dst[row * o + col] = val.value();
            }
        }
    }

    sk_out[0] = params.id;
    for i in 0..vo {
        sk_out[1 + i] = s_l[i].value();
        sk_out[1 + vo + i] = s_r[i].value();
    }
    sk_out[1 + 2 * vo..1 + 2 * vo + REJ_SEED_BYTES].copy_from_slice(&s_rej);
    sk_out[1 + 2 * vo + REJ_SEED_BYTES..].copy_from_slice(pk_out);

    zeroize_bytes(&mut s_rej);
    zeroize_fp(scratch_fp);
    zeroize_u32(scratch_u32);
    Ok(())
}

/// Pure `#![no_std]` zero-`alloc` deterministic `BiVine-KEM v2` Encapsulation reading canonical
/// `pk_bytes` (`params.pk_bytes()`) and writing the ciphertext directly into `ct_out`
/// (`params.ct_bytes()`). 100% bit-exact to `kem::encaps_deterministic`.
pub fn encaps_baremetal(
    params: Params,
    pk_bytes: &[u8],
    m: &[u8; ENCAPS_SEED_BYTES],
    ct_out: &mut [u8],
    scratch_fp: &mut [Fp],
    scratch_u32: &mut [u32],
) -> Result<SharedSecret, BareMetalError> {
    if !params.validate() {
        return Err(BareMetalError::InvalidParams);
    }
    if pk_bytes.len() != params.pk_bytes() || pk_bytes[0] != params.id {
        return Err(BareMetalError::InvalidPublicKey);
    }
    if ct_out.len() != params.ct_bytes() {
        return Err(BareMetalError::OutputBufferTooSmall);
    }
    if scratch_fp.len() < encaps_scratch_fp_len(params)
        || scratch_u32.len() < encaps_scratch_u32_len(params)
    {
        return Err(BareMetalError::ScratchpadTooSmall);
    }
    for &b in &pk_bytes[33..] {
        if b >= 251 {
            return Err(BareMetalError::InvalidPublicKey);
        }
    }

    let n = params.n;
    let v = params.v();
    let o = params.o;
    let vv = v * v;
    let vo = v * o;
    let oo = o * o;
    let nr = n * params.r_e;

    let mut pk_seed = [0u8; 32];
    pk_seed.copy_from_slice(&pk_bytes[1..33]);
    let pk_hash = shake256_32(b"BiVine-PKHASH", &[pk_bytes]);

    let (r_vec, rest) = scratch_fp.split_at_mut(params.k);
    let (u_mat, rest) = rest.split_at_mut(nr);
    let (v_mat, rest) = rest.split_at_mut(nr);
    let (l_buf, rest) = rest.split_at_mut(vv);
    let (p_buf, rest) = rest.split_at_mut(vo);
    let (q_buf, rest) = rest.split_at_mut(vo);
    let (r_blk, _) = rest.split_at_mut(oo);

    let mut xof_r = Shake256::new();
    xof_r.update(b"BiVine2-R");
    xof_r.update(&[params.id]);
    xof_r.update(&pk_hash);
    xof_r.update(m);
    xof_r.squeeze_fp_secret_ct(r_vec);

    let mut xof_e = Shake256::new();
    xof_e.update(b"BiVine2-E");
    xof_e.update(&[params.id]);
    xof_e.update(&pk_hash);
    for x in r_vec.iter() {
        xof_e.update(&[x.value()]);
    }
    xof_e.squeeze_fp_secret_ct(u_mat);
    xof_e.squeeze_fp_secret_ct(v_mat);

    let acc_c = &mut scratch_u32[..n * n];
    acc_c.fill(0);
    for idx in 0..params.k {
        expand_public_blocks_nostd(params, &pk_seed, idx, l_buf, p_buf, q_buf);
        let r_raw = &pk_bytes[33 + idx * oo..33 + (idx + 1) * oo];
        for j in 0..oo {
            r_blk[j] = Fp::new_checked(r_raw[j]);
        }
        let coeff = r_vec[idx].value();
        for row in 0..v {
            let dst = &mut acc_c[row * n..(row + 1) * n];
            axpy_u32(&mut dst[..v], coeff, &l_buf[row * v..(row + 1) * v]);
            axpy_u32(&mut dst[v..], coeff, &p_buf[row * o..(row + 1) * o]);
        }
        for row in 0..o {
            let dst = &mut acc_c[(v + row) * n..(v + row + 1) * n];
            axpy_u32(&mut dst[..v], coeff, &q_buf[row * v..(row + 1) * v]);
            axpy_u32(&mut dst[v..], coeff, &r_blk[row * o..(row + 1) * o]);
        }
    }

    for i in 0..n {
        let u_row = &u_mat[i * params.r_e..(i + 1) * params.r_e];
        for j in 0..n {
            let v_row = &v_mat[j * params.r_e..(j + 1) * params.r_e];
            let e_ij = dot_fp(u_row, v_row);
            ct_out[i * n + j] = (Fp::from_u32(acc_c[i * n + j]) + e_ij).value();
        }
    }

    let mut xof_ss = Shake256::new();
    xof_ss.update(b"BiVine2-SS");
    xof_ss.update(&[params.id]);
    xof_ss.update(&pk_hash);
    for x in r_vec.iter() {
        xof_ss.update(&[x.value()]);
    }
    xof_ss.update(ct_out);
    let ss = SharedSecret::new(xof_ss.squeeze_32());

    zeroize_fp(scratch_fp);
    zeroize_u32(scratch_u32);
    Ok(ss)
}

/// Pure `#![no_std]` zero-`alloc` secret-key validator enforcing `SPEC.md` §5.2:
/// checks `params.validate()`, wire lengths, parameter `id`, embedded `pk_bytes`, canonical
/// F_251 (`< 251`) bytes across `(S_L, S_R, R_0..R_{K-1})`, AND full bipartite trapdoor
/// consistency `R_idx == -((S_L^T L_idx + Q_idx) S_R + S_L^T P_idx)` for every `idx ∈ 0..K`.
///
/// Uses the exact same caller scratchpad sizes as `keygen_baremetal` (`keygen_scratch_fp_len`,
/// `keygen_scratch_u32_len`) and scrubs all scratchpads via volatile zeroization before returning.
/// Returns the `ValidatedSecretKey` token that `decaps_baremetal` requires.
pub fn validate_sk_baremetal(
    params: Params,
    sk_bytes: &[u8],
    scratch_fp: &mut [Fp],
    scratch_u32: &mut [u32],
) -> Result<ValidatedSecretKey, BareMetalError> {
    if !params.validate() {
        return Err(BareMetalError::InvalidParams);
    }
    if sk_bytes.len() != params.sk_bytes() || sk_bytes[0] != params.id {
        return Err(BareMetalError::InvalidSecretKey);
    }
    if scratch_fp.len() < keygen_scratch_fp_len(params)
        || scratch_u32.len() < keygen_scratch_u32_len(params)
    {
        return Err(BareMetalError::ScratchpadTooSmall);
    }

    let v = params.v();
    let o = params.o;
    let vo = v * o;
    let vv = v * v;
    let oo = o * o;

    let sl_raw = &sk_bytes[1..1 + vo];
    let sr_raw = &sk_bytes[1 + vo..1 + 2 * vo];
    let pk_bytes = &sk_bytes[1 + 2 * vo + REJ_SEED_BYTES..];
    if pk_bytes.len() != params.pk_bytes() || pk_bytes[0] != params.id {
        return Err(BareMetalError::InvalidSecretKey);
    }

    let mut bad: u8 = 0;
    for &b in sl_raw.iter().chain(sr_raw.iter()).chain(pk_bytes[33..].iter()) {
        bad |= (b >= 251) as u8;
    }
    if bad != 0 {
        return Err(BareMetalError::InvalidSecretKey);
    }

    let mut pk_seed = [0u8; 32];
    pk_seed.copy_from_slice(&pk_bytes[1..33]);

    let (s_l, rest) = scratch_fp.split_at_mut(vo);
    let (s_r, rest) = rest.split_at_mut(vo);
    let (sl_t, rest) = rest.split_at_mut(vo);
    let (sr_t, rest) = rest.split_at_mut(vo);
    let (l_buf, rest) = rest.split_at_mut(vv);
    let (p_buf, rest) = rest.split_at_mut(vo);
    let (q_buf, rest) = rest.split_at_mut(vo);
    let (tmp_ov, _) = rest.split_at_mut(vo);
    let (acc_v, rest_u) = scratch_u32.split_at_mut(v);
    let (acc_o, _) = rest_u.split_at_mut(o);

    for i in 0..vo {
        s_l[i] = Fp::new_checked(sl_raw[i]);
        s_r[i] = Fp::new_checked(sr_raw[i]);
    }
    for r in 0..v {
        for c in 0..o {
            sl_t[c * v + r] = s_l[r * o + c];
            sr_t[c * v + r] = s_r[r * o + c];
        }
    }

    let mut diff_acc: u8 = 0;
    for idx in 0..params.k {
        expand_public_blocks_nostd(params, &pk_seed, idx, l_buf, p_buf, q_buf);
        let r_exp = &pk_bytes[33 + idx * oo..33 + (idx + 1) * oo];

        for row in 0..o {
            let sl_row = &sl_t[row * v..(row + 1) * v];
            acc_v.fill(0);
            acc_o.fill(0);
            for t_i in 0..v {
                let coeff = sl_row[t_i].value();
                axpy_u32(acc_v, coeff, &l_buf[t_i * v..(t_i + 1) * v]);
                axpy_u32(acc_o, coeff, &p_buf[t_i * o..(t_i + 1) * o]);
            }
            let tmp_row = &mut tmp_ov[row * v..(row + 1) * v];
            let q_row = &q_buf[row * v..(row + 1) * v];
            for col in 0..v {
                tmp_row[col] = Fp::from_u32(acc_v[col]) + q_row[col];
            }
            for col in 0..o {
                let prod = dot_fp(tmp_row, &sr_t[col * v..(col + 1) * v]);
                let val = -(prod + Fp::from_u32(acc_o[col]));
                diff_acc |= val.value() ^ r_exp[row * o + col];
            }
        }
    }

    zeroize_fp(scratch_fp);
    zeroize_u32(scratch_u32);
    if diff_acc != 0 {
        return Err(BareMetalError::InvalidSecretKey);
    }
    let s_rej = &sk_bytes[1 + 2 * vo..1 + 2 * vo + REJ_SEED_BYTES];
    let pk_hash = shake256_32(b"BiVine-PKHASH", &[pk_bytes]);
    Ok(ValidatedSecretKey {
        params_id: params.id,
        digest: sk_digest(params.id, sl_raw, sr_raw, s_rej, &pk_hash),
    })
}

/// Pure `#![no_std]` zero-`alloc` oblivious constant-time `BiVine-KEM v2` Decapsulation
/// reading canonical `sk_bytes` (`params.sk_bytes()`) and `ct_bytes` (`params.ct_bytes()`).
/// Runs BOTH kernel branches unconditionally with zero heap allocations, 100% bit-exact
/// to `kem::decaps` for both valid and tampered ciphertexts, and scrubs all scratchpads.
///
/// `vsk` must come from `validate_sk_baremetal` on these exact `sk_bytes`; the binding is
/// re-checked on every call (`UnvalidatedSecretKey` otherwise). Returns `FaultDetected` if the
/// redundant FO decision is inconsistent; on that path the would-be output is the
/// implicit-rejection key and it is wiped, never returned.
pub fn decaps_baremetal(
    params: Params,
    sk_bytes: &[u8],
    vsk: &ValidatedSecretKey,
    ct_bytes: &[u8],
    scratch_fp: &mut [Fp],
    scratch_u32: &mut [u32],
    scratch_u8: &mut [u8],
) -> Result<SharedSecret, BareMetalError> {
    decaps_baremetal_inner(
        params, sk_bytes, vsk, ct_bytes, scratch_fp, scratch_u32, scratch_u8, BmFaults::default(),
    )
}

#[allow(clippy::too_many_arguments)]
fn decaps_baremetal_inner(
    params: Params,
    sk_bytes: &[u8],
    vsk: &ValidatedSecretKey,
    ct_bytes: &[u8],
    scratch_fp: &mut [Fp],
    scratch_u32: &mut [u32],
    scratch_u8: &mut [u8],
    faults: BmFaults,
) -> Result<SharedSecret, BareMetalError> {
    if !params.validate() {
        return Err(BareMetalError::InvalidParams);
    }
    if sk_bytes.len() != params.sk_bytes() || sk_bytes[0] != params.id {
        return Err(BareMetalError::InvalidSecretKey);
    }
    if ct_bytes.len() != params.ct_bytes() {
        return Err(BareMetalError::InvalidCiphertext);
    }
    if scratch_fp.len() < decaps_scratch_fp_len(params)
        || scratch_u32.len() < decaps_scratch_u32_len(params)
        || scratch_u8.len() < decaps_scratch_u8_len(params)
    {
        return Err(BareMetalError::ScratchpadTooSmall);
    }

    let n = params.n;
    let v = params.v();
    let o = params.o;
    let k = params.k;
    let t = params.kernel_vecs_for_solve();
    let tn = t * n;
    let vo = v * o;
    let vv = v * v;
    let oo = o * o;
    let nn = n * n;

    let sl_raw = &sk_bytes[1..1 + vo];
    let sr_raw = &sk_bytes[1 + vo..1 + 2 * vo];
    let s_rej = &sk_bytes[1 + 2 * vo..1 + 2 * vo + REJ_SEED_BYTES];
    let pk_bytes = &sk_bytes[1 + 2 * vo + REJ_SEED_BYTES..];
    if pk_bytes.len() != params.pk_bytes() || pk_bytes[0] != params.id {
        return Err(BareMetalError::InvalidSecretKey);
    }
    let mut bad_sk: u8 = 0;
    for &b in sl_raw.iter().chain(sr_raw.iter()).chain(pk_bytes[33..].iter()) {
        bad_sk |= (b >= 251) as u8;
    }
    if bad_sk != 0 {
        return Err(BareMetalError::InvalidSecretKey);
    }
    let mut bad_ct: u8 = 0;
    for &b in ct_bytes {
        bad_ct |= (b >= 251) as u8;
    }
    if bad_ct != 0 {
        return Err(BareMetalError::InvalidCiphertext);
    }

    let mut pk_seed = [0u8; 32];
    pk_seed.copy_from_slice(&pk_bytes[1..33]);
    let pk_hash = shake256_32(b"BiVine-PKHASH", &[pk_bytes]);
    let mut digest = sk_digest(params.id, sl_raw, sr_raw, s_rej, &pk_hash);
    let token_ok = ct_eq_32(&digest, &vsk.digest) & (vsk.params_id == params.id);
    zeroize_bytes(&mut digest);
    // A skipped early return must still not release `ss_ok`: the token result is also folded
    // into both final fault masks below.
    let tok_bad = core::hint::black_box(0u8.wrapping_sub((!token_ok) as u8));
    if !core::hint::black_box(token_ok) && !faults.token_branch_skip {
        return Err(BareMetalError::UnvalidatedSecretKey);
    }
    let mut ss_rej = shake256_32(
        b"BiVine2-REJ",
        &[&[params.id], &pk_hash, s_rej, ct_bytes],
    );

    // Partition caller Fp scratchpad (zero heap allocations!)
    let (c_mat, rest) = scratch_fp.split_at_mut(nn);
    let (s_l, rest) = rest.split_at_mut(vo);
    let (s_r, rest) = rest.split_at_mut(vo);
    let (sl_t, rest) = rest.split_at_mut(vo);
    let (sr_t, rest) = rest.split_at_mut(vo);
    let (t_mat, rest) = rest.split_at_mut(o * n);
    let (y, rest) = rest.split_at_mut(oo);
    let (yt, rest) = rest.split_at_mut(oo);
    let (ns_r, rest) = rest.split_at_mut(t * o);
    let (ns_l, rest) = rest.split_at_mut(t * o);
    let (xs, rest) = rest.split_at_mut(tn);
    let (ys, rest) = rest.split_at_mut(tn);
    let (rhs_r, rest) = rest.split_at_mut(tn);
    let (rhs_l, rest) = rest.split_at_mut(tn);
    let (a_right, rest) = rest.split_at_mut(tn * k);
    let (a_left, rest) = rest.split_at_mut(tn * k);
    let (r_hat1, rest) = rest.split_at_mut(k);
    let (r_hat2, work_fp) = rest.split_at_mut(k);

    for i in 0..nn {
        c_mat[i] = Fp::new_checked(ct_bytes[i]);
    }
    for i in 0..vo {
        s_l[i] = Fp::new_checked(sl_raw[i]);
        s_r[i] = Fp::new_checked(sr_raw[i]);
    }
    for r in 0..v {
        for c in 0..o {
            sl_t[c * v + r] = s_l[r * o + c];
            sr_t[c * v + r] = s_r[r * o + c];
        }
    }

    // Step 1: Y = O_L^T * C * O_R (o x o)
    {
        let acc_n = &mut scratch_u32[..n];
        for i in 0..o {
            let sl_row = &sl_t[i * v..(i + 1) * v];
            let c_bot = &c_mat[(v + i) * n..(v + i + 1) * n];
            for j in 0..n {
                acc_n[j] = c_bot[j].value() as u32;
            }
            for k_idx in 0..v {
                axpy_u32(acc_n, sl_row[k_idx].value(), &c_mat[k_idx * n..(k_idx + 1) * n]);
            }
            let t_row = &mut t_mat[i * n..(i + 1) * n];
            for j in 0..n {
                t_row[j] = Fp::from_u32(acc_n[j]);
            }
        }
    }
    for i in 0..o {
        let t_row = &t_mat[i * n..(i + 1) * n];
        for j in 0..o {
            let val = dot_fp(&t_row[..v], &sr_t[j * v..(j + 1) * v]) + t_row[v + j];
            y[i * o + j] = val;
            yt[j * o + i] = val;
        }
    }

    // Step 2: Branchless right & left kernel extraction (t vectors each)
    let has_ker_r = ct_right_nullspace_nostd(y, o, t, ns_r, work_fp, scratch_u8);
    let has_ker_l = ct_right_nullspace_nostd(yt, o, t, ns_l, work_fp, scratch_u8);

    // Lift kernel vectors: x_j = O_R * w_j, y_j = O_L * z_j
    for j in 0..t {
        let w = &ns_r[j * o..(j + 1) * o];
        let x = &mut xs[j * n..(j + 1) * n];
        for row in 0..v {
            x[row] = dot_fp(&s_r[row * o..(row + 1) * o], w);
        }
        x[v..n].copy_from_slice(w);

        let z = &ns_l[j * o..(j + 1) * o];
        let yv = &mut ys[j * n..(j + 1) * n];
        for row in 0..v {
            yv[row] = dot_fp(&s_l[row * o..(row + 1) * o], z);
        }
        yv[v..n].copy_from_slice(z);
    }

    // Build RHS vectors
    {
        let acc_n = &mut scratch_u32[..n];
        for j in 0..t {
            let x = &xs[j * n..(j + 1) * n];
            for row in 0..n {
                rhs_r[j * n + row] = dot_fp(&c_mat[row * n..(row + 1) * n], x);
            }
            let yv = &ys[j * n..(j + 1) * n];
            acc_n.fill(0);
            for row in 0..n {
                axpy_u32(acc_n, yv[row].value(), &c_mat[row * n..(row + 1) * n]);
            }
            for col in 0..n {
                rhs_l[j * n + col] = Fp::from_u32(acc_n[col]);
            }
        }
    }

    // Step 3 (Pass 1): Build BOTH A_right and A_left in one XOF pass over idx = 0..K
    {
        let (l_buf, w_rest) = work_fp.split_at_mut(vv);
        let (p_buf, w_rest) = w_rest.split_at_mut(vo);
        let (q_buf, w_rest) = w_rest.split_at_mut(vo);
        let (r_blk, _) = w_rest.split_at_mut(oo);
        let acc_n = &mut scratch_u32[..n];

        for idx in 0..k {
            expand_public_blocks_nostd(params, &pk_seed, idx, l_buf, p_buf, q_buf);
            let r_raw = &pk_bytes[33 + idx * oo..33 + (idx + 1) * oo];
            for j in 0..oo {
                r_blk[j] = Fp::new_checked(r_raw[j]);
            }
            for j in 0..t {
                let x = &xs[j * n..(j + 1) * n];
                let x_top = &x[..v];
                let x_bot = &x[v..];
                for row in 0..v {
                    let val = dot_fp(&l_buf[row * v..(row + 1) * v], x_top)
                        + dot_fp(&p_buf[row * o..(row + 1) * o], x_bot);
                    a_right[(j * n + row) * k + idx] = val;
                }
                for row in 0..o {
                    let val = dot_fp(&q_buf[row * v..(row + 1) * v], x_top)
                        + dot_fp(&r_blk[row * o..(row + 1) * o], x_bot);
                    a_right[(j * n + v + row) * k + idx] = val;
                }
            }
            for j in 0..t {
                let yv = &ys[j * n..(j + 1) * n];
                acc_n.fill(0);
                for row in 0..v {
                    let coeff = yv[row].value();
                    axpy_u32(&mut acc_n[..v], coeff, &l_buf[row * v..(row + 1) * v]);
                    axpy_u32(&mut acc_n[v..], coeff, &p_buf[row * o..(row + 1) * o]);
                }
                for row in 0..o {
                    let coeff = yv[v + row].value();
                    axpy_u32(&mut acc_n[..v], coeff, &q_buf[row * v..(row + 1) * v]);
                    axpy_u32(&mut acc_n[v..], coeff, &r_blk[row * o..(row + 1) * o]);
                }
                for col in 0..n {
                    a_left[(j * n + col) * k + idx] = Fp::from_u32(acc_n[col]);
                }
            }
        }
    }

    // Step 4: Branchless constant-time overdetermined linear solves
    let solve_ok1 = ct_solve_unique_nostd(a_right, rhs_r, tn, k, r_hat1, work_fp);
    let solve_ok2 = ct_solve_unique_nostd(a_left, rhs_l, tn, k, r_hat2, work_fp);

    // Step 5 (Pass 2): Reconstruct BOTH sum r_hat1[i]*M_i and sum r_hat2[i]*M_i in scratch_u32
    let (acc1, rest_u32) = scratch_u32.split_at_mut(nn);
    let (acc2, _) = rest_u32.split_at_mut(nn);
    acc1.fill(0);
    acc2.fill(0);
    {
        let (l_buf, w_rest) = work_fp.split_at_mut(vv);
        let (p_buf, w_rest) = w_rest.split_at_mut(vo);
        let (q_buf, w_rest) = w_rest.split_at_mut(vo);
        let (r_blk, _) = w_rest.split_at_mut(oo);

        for idx in 0..k {
            expand_public_blocks_nostd(params, &pk_seed, idx, l_buf, p_buf, q_buf);
            let r_raw = &pk_bytes[33 + idx * oo..33 + (idx + 1) * oo];
            for j in 0..oo {
                r_blk[j] = Fp::new_checked(r_raw[j]);
            }
            let c1 = r_hat1[idx].value();
            let c2 = r_hat2[idx].value();
            for row in 0..v {
                let l_row = &l_buf[row * v..(row + 1) * v];
                let p_row = &p_buf[row * o..(row + 1) * o];
                let d1 = &mut acc1[row * n..(row + 1) * n];
                axpy_u32(&mut d1[..v], c1, l_row);
                axpy_u32(&mut d1[v..], c1, p_row);
                let d2 = &mut acc2[row * n..(row + 1) * n];
                axpy_u32(&mut d2[..v], c2, l_row);
                axpy_u32(&mut d2[v..], c2, p_row);
            }
            for row in 0..o {
                let q_row = &q_buf[row * v..(row + 1) * v];
                let r_row = &r_blk[row * o..(row + 1) * o];
                let d1 = &mut acc1[(v + row) * n..(v + row + 1) * n];
                axpy_u32(&mut d1[..v], c1, q_row);
                axpy_u32(&mut d1[v..], c1, r_row);
                let d2 = &mut acc2[(v + row) * n..(v + row + 1) * n];
                axpy_u32(&mut d2[..v], c2, q_row);
                axpy_u32(&mut d2[v..], c2, r_row);
            }
        }
    }

    // Step 6: Constant-time FO^{⊥/} re-encryption verification for BOTH branches
    // Returns (check A ok-mask, check B ok-mask, rows-A count, columns-B count).
    let verify_branch = |r_hat: &[Fp], acc_sum: &[u32], work_fp: &mut [Fp], abort_a: bool| -> (u8, u8, usize, usize) {
        let nr = n * params.r_e;
        let (u_prime, w_rest) = work_fp.split_at_mut(nr);
        let (v_prime, _) = w_rest.split_at_mut(nr);
        let mut xof_e = Shake256::new();
        xof_e.update(b"BiVine2-E");
        xof_e.update(&[params.id]);
        xof_e.update(&pk_hash);
        for x in r_hat.iter() {
            xof_e.update(&[x.value()]);
        }
        xof_e.squeeze_fp_secret_ct(u_prime);
        xof_e.squeeze_fp_secret_ct(v_prime);

        // Check A: row-major.
        let mut diff: u8 = 0;
        let mut cnt_a = 0usize;
        let rows_a = if abort_a { 0 } else { n };
        for i in 0..rows_a {
            let u_row = &u_prime[i * params.r_e..(i + 1) * params.r_e];
            for j in 0..n {
                let v_row = &v_prime[j * params.r_e..(j + 1) * params.r_e];
                let e_prime_ij = dot_fp(u_row, v_row);
                let e_hat_ij = c_mat[i * n + j] - Fp::from_u32(acc_sum[i * n + j]);
                diff |= e_prime_ij.value() ^ e_hat_ij.value();
            }
            cnt_a = core::hint::black_box(cnt_a + 1);
        }
        // Check B: independent column-major recomputation with its own accumulator and its own
        // loop bound, so one loop abort / skipped accumulation cannot make both checks pass.
        let n_b = core::hint::black_box(params.n);
        let mut diff_b: u8 = 0;
        let mut cnt_b = 0usize;
        for j in 0..n_b {
            let v_row = &v_prime[j * params.r_e..(j + 1) * params.r_e];
            for i in 0..n_b {
                let u_row = &u_prime[i * params.r_e..(i + 1) * params.r_e];
                let e_prime_ij = dot_fp(u_row, v_row);
                let e_hat_ij = c_mat[i * n + j] - Fp::from_u32(acc_sum[i * n + j]);
                diff_b |= e_prime_ij.value() ^ e_hat_ij.value();
            }
            cnt_b = core::hint::black_box(cnt_b + 1);
        }
        (ct_u8_is_zero_mask(diff), ct_u8_is_zero_mask(diff_b), cnt_a, cnt_b)
    };

    let (fo_ok1, mut fo_ok1b, c1a, c1b) = verify_branch(r_hat1, acc1, work_fp, faults.fo_a_loop_abort);
    let (fo_ok2, fo_ok2b, c2a, c2b) = verify_branch(r_hat2, acc2, work_fp, false);
    if faults.fo_b_post_flip {
        fo_ok1b ^= 0xFF;
    }

    // Precondition copies: one for the accept path, one recomputed for the reject path.
    let pre1a = has_ker_r & solve_ok1;
    let pre2a = has_ker_l & solve_ok2;
    let mut pre1b = core::hint::black_box(has_ker_r & solve_ok1);
    let pre2b = core::hint::black_box(has_ker_l & solve_ok2);
    if faults.pre_b_flip {
        pre1b ^= 0xFF;
    }
    let ok1 = pre1a & fo_ok1;
    let ok2 = pre2a & fo_ok2;
    let mut any_ok = core::hint::black_box(ok1 | ok2);
    if faults.any_flip {
        any_ok ^= 0xFF;
    }
    // Independent reject selector from check B (NOT the complement of `any_ok`).
    let nok1 = !(pre1b & fo_ok1b);
    let nok2 = !(pre2b & fo_ok2b);
    let nany = core::hint::black_box(nok1 & nok2);
    // Fault syndrome: the selectors must be complementary, every duplicated selector input must
    // agree with its twin (checks A vs B, precondition copies a vs b; compared directly, so
    // whether a fault aborts never depends on the has_kernel/solve bits or on whether
    // re-encryption succeeded), and every check loop must have run to completion.
    let n_exp = core::hint::black_box(n);
    let cnt_bad = ((c1a != n_exp) | (c1b != n_exp) | (c2a != n_exp) | (c2b != n_exp)) as u8;
    let dup_diff = (fo_ok1 ^ fo_ok1b) | (fo_ok2 ^ fo_ok2b) | (pre1a ^ pre1b) | (pre2a ^ pre2b);
    let fault = !(any_ok ^ nany) | dup_diff | 0u8.wrapping_sub(cnt_bad) | tok_bad;
    let fault_mask = core::hint::black_box(!ct_u8_is_zero_mask(fault));
    // Second, independently evaluated fault mask (as `fm1`/`fm2` in `masked.rs`), so forcing one
    // mask to zero does not by itself release `ss_ok`.
    let fault_mask2 = core::hint::black_box(
        !ct_u8_is_zero_mask(!(any_ok ^ nany))
            | !ct_u8_is_zero_mask(dup_diff)
            | 0u8.wrapping_sub(core::hint::black_box(cnt_bad))
            | !ct_u8_is_zero_mask(core::hint::black_box(tok_bad)),
    );

    // Constant-time select winning r_hat into r_hat1
    let ok1_sel = core::hint::black_box(ok1);
    for i in 0..k {
        r_hat1[i] = Fp::ct_select(r_hat1[i], r_hat2[i], ok1_sel);
    }
    let mut xof_ss = Shake256::new();
    xof_ss.update(b"BiVine2-SS");
    xof_ss.update(&[params.id]);
    xof_ss.update(&pk_hash);
    for x in r_hat1.iter() {
        xof_ss.update(&[x.value()]);
    }
    xof_ss.update(ct_bytes);
    let mut ss_ok = xof_ss.squeeze_32();

    // Redundant dual mux (as `out_a`/`out_b` in `masked.rs`): `out_a` is driven by the accept
    // selector, `out_b` by the independent reject selector `nany`. A single fault on either
    // selector copy (made after the fault masks above) makes the two outputs disagree.
    let mut sel = core::hint::black_box(any_ok);
    if faults.sel_flip {
        sel ^= 0xFF;
    }
    let nsel = core::hint::black_box(nany);
    let mut out = [0u8; 32];
    let mut out_b = [0u8; 32];
    for i in 0..32 {
        out[i] = (ss_ok[i] & sel) | (ss_rej[i] & !sel);
        out_b[i] = (ss_rej[i] & nsel) | (ss_ok[i] & !nsel);
    }
    let mux_bad = core::hint::black_box(!ct_eq_32(&out, &out_b));
    zeroize_bytes(&mut out_b);
    let fault_mask = core::hint::black_box(fault_mask | 0u8.wrapping_sub(mux_bad as u8));
    let fault_mask2 = core::hint::black_box(fault_mask2 | 0u8.wrapping_sub(core::hint::black_box(mux_bad) as u8));
    for i in 0..32 {
        // Infective fallback: on any detected fault the output is the implicit-rejection key,
        // so even a skipped `FaultDetected` return below cannot release `ss_ok`.
        out[i] = (out[i] & !fault_mask) | (ss_rej[i] & fault_mask);
        out[i] = (out[i] & !fault_mask2) | (ss_rej[i] & fault_mask2);
    }

    zeroize_bytes(&mut ss_rej);
    zeroize_bytes(&mut ss_ok);
    zeroize_fp(scratch_fp);
    zeroize_u32(scratch_u32);
    zeroize_bytes(scratch_u8);
    if core::hint::black_box(fault_mask) != 0 {
        zeroize_bytes(&mut out);
        return Err(BareMetalError::FaultDetected);
    }
    if core::hint::black_box(fault_mask2) != 0 {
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
    let bb = core::hint::black_box;
    let z01 = bb(bb(r01 ^ (a[0] & b[1])) ^ (a[1] & b[0]));
    let z02 = bb(bb(r02 ^ (a[0] & b[2])) ^ (a[2] & b[0]));
    let z12 = bb(bb(r12 ^ (a[1] & b[2])) ^ (a[2] & b[1]));
    [
        bb(bb((a[0] & b[0]) ^ r01) ^ r02),
        bb(bb((a[1] & b[1]) ^ z01) ^ r12),
        bb(bb((a[2] & b[2]) ^ z02) ^ z12),
    ]
}

/// Zero-`alloc` Barthe-et-al. 2nd-order ($2$-SNI) 3-share additive refresh over F_251 (`Lean Theorem 77`).
#[inline]
pub fn isw_refresh3_fp_nostd(a: [Fp; 3], r01: Fp, r02: Fp, r12: Fp) -> [Fp; 3] {
    let bb = core::hint::black_box;
    [
        bb(bb(a[0] + r01) + r02),
        bb(bb(a[1] + r12) - r01),
        bb(bb(a[2] - r02) - r12),
    ]
}

/// Pure zero-`alloc` stack-only test suite that executes even under
/// `cargo test --release --lib --no-default-features` (ZERO `alloc`, ZERO heap!).
#[cfg(test)]
mod nostd_tests {
    use super::*;

    #[test]
    fn test_pure_nostd_zero_alloc_stack_kem_and_sk_validation() {
        const P: Params = Params::TOY;
        const PK_LEN: usize = P.pk_bytes();
        const SK_LEN: usize = P.sk_bytes();
        const CT_LEN: usize = P.ct_bytes();
        const FP_LEN: usize = decaps_scratch_fp_len(P);
        const U32_LEN: usize = decaps_scratch_u32_len(P);
        const U8_LEN: usize = decaps_scratch_u8_len(P);

        let seed = [0xA5u8; KEYGEN_SEED_BYTES];
        let msg = [0x5Au8; ENCAPS_SEED_BYTES];
        let mut pk = [0u8; PK_LEN];
        let mut sk = [0u8; SK_LEN];
        let mut ct = [0u8; CT_LEN];
        let mut fp = [Fp::ZERO; FP_LEN];
        let mut u32s = [0u32; U32_LEN];
        let mut u8s = [0u8; U8_LEN];

        keygen_baremetal(P, &seed, &mut pk, &mut sk, &mut fp, &mut u32s).unwrap();
        let vsk = validate_sk_baremetal(P, &sk, &mut fp, &mut u32s).unwrap();
        assert!(fp.iter().all(|&x| x == Fp::ZERO));

        // Corrupt a single entry of R_0 inside sk -> trapdoor validator MUST reject!
        let mut bad_sk = sk;
        let r0_off = 1 + 2 * P.v() * P.o + REJ_SEED_BYTES + 33;
        bad_sk[r0_off] = (Fp::new_checked(bad_sk[r0_off]) + Fp::ONE).value();
        assert_eq!(
            validate_sk_baremetal(P, &bad_sk, &mut fp, &mut u32s).err(),
            Some(BareMetalError::InvalidSecretKey)
        );
        assert!(fp.iter().all(|&x| x == Fp::ZERO));

        let ss_enc = encaps_baremetal(P, &pk, &msg, &mut ct, &mut fp, &mut u32s).unwrap();
        let ss_dec = decaps_baremetal(P, &sk, &vsk, &ct, &mut fp, &mut u32s, &mut u8s).unwrap();
        assert_eq!(ss_enc, ss_dec);
        assert!(fp.iter().all(|&x| x == Fp::ZERO));
        assert!(u32s.iter().all(|&x| x == 0));
        assert!(u8s.iter().all(|&x| x == 0));

        // Tampered CT -> implicit rejection (distinct from ss_enc)
        let mut bad_ct = ct;
        bad_ct[0] = (Fp::new_checked(bad_ct[0]) + Fp::ONE).value();
        let ss_rej = decaps_baremetal(P, &sk, &vsk, &bad_ct, &mut fp, &mut u32s, &mut u8s).unwrap();
        assert_ne!(ss_rej, ss_enc);

        // Normative SPEC.md §7 BiVine-Toy KAT shared secret check with zero alloc!
        let expected_ss: [u8; 32] = [
            0xda, 0x8e, 0xe6, 0x63, 0xc6, 0x71, 0xfe, 0x07,
            0x34, 0xc3, 0x4b, 0x93, 0x34, 0xed, 0x34, 0x2f,
            0xb2, 0x77, 0x95, 0xd9, 0x08, 0x52, 0x8c, 0x8a,
            0x55, 0x6f, 0xd4, 0xe5, 0x80, 0xf1, 0x5d, 0x07,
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
            [Fp::new_checked(73), Fp::new_checked(199), Fp::new_checked(241)],
            Fp::new_checked(17),
            Fp::new_checked(88),
            Fp::new_checked(203),
        );
        assert_eq!(
            y_fp[0] + y_fp[1] + y_fp[2],
            Fp::new_checked(73) + Fp::new_checked(199) + Fp::new_checked(241)
        );
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::kem::{decaps, encaps_deterministic, keygen_deterministic};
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
            let mut kg_u32 = vec![0u32; keygen_scratch_u32_len(params)];
            keygen_baremetal(params, &seed, &mut pk_out, &mut sk_out, &mut kg_fp, &mut kg_u32)
                .expect("baremetal keygen must succeed");
            assert_eq!(pk_out, pk_ref.to_bytes());
            assert_eq!(sk_out, sk_ref.to_bytes().as_slice());
            assert!(kg_fp.iter().all(|&x| x == Fp::ZERO), "keygen scratchpad must be scrubbed");
            let vsk = validate_sk_baremetal(params, &sk_out, &mut kg_fp, &mut kg_u32)
                .expect("freshly generated key must validate");

            let mut ct_out = vec![0u8; params.ct_bytes()];
            let mut enc_fp = vec![Fp::ZERO; encaps_scratch_fp_len(params)];
            let mut enc_u32 = vec![0u32; encaps_scratch_u32_len(params)];
            let ss_bm = encaps_baremetal(params, &pk_out, &m, &mut ct_out, &mut enc_fp, &mut enc_u32)
                .expect("baremetal encaps must succeed");
            assert_eq!(ct_out, ct_ref.to_bytes());
            assert_eq!(ss_bm, ss_ref);
            assert!(enc_fp.iter().all(|&x| x == Fp::ZERO), "encaps scratchpad must be scrubbed");

            let mut dec_fp = vec![Fp::ZERO; decaps_scratch_fp_len(params)];
            let mut dec_u32 = vec![0u32; decaps_scratch_u32_len(params)];
            let mut dec_u8 = vec![0u8; decaps_scratch_u8_len(params)];
            let ss_dec = decaps_baremetal(
                params,
                &sk_out,
                &vsk,
                &ct_out,
                &mut dec_fp,
                &mut dec_u32,
                &mut dec_u8,
            )
            .expect("baremetal decaps must succeed");
            assert_eq!(ss_dec, ss_ref);
            assert!(dec_fp.iter().all(|&x| x == Fp::ZERO), "decaps Fp scratchpad must be scrubbed");
            assert!(dec_u32.iter().all(|&x| x == 0), "decaps u32 scratchpad must be scrubbed");
            assert!(dec_u8.iter().all(|&x| x == 0), "decaps u8 scratchpad must be scrubbed");

            // Tampered CT -> bit-exact implicit rejection matching `kem::decaps`!
            let mut bad_ct_bytes = ct_out.clone();
            bad_ct_bytes[0] = (Fp::new_checked(bad_ct_bytes[0]) + Fp::ONE).value();
            let mut bad_ct_ref = ct_ref.clone();
            bad_ct_ref.c.data[0] += Fp::ONE;
            let ss_bad_bm = decaps_baremetal(
                params,
                &sk_out,
                &vsk,
                &bad_ct_bytes,
                &mut dec_fp,
                &mut dec_u32,
                &mut dec_u8,
            )
            .expect("baremetal implicit rej must succeed");
            assert_eq!(ss_bad_bm, decaps(&sk_ref, &bad_ct_ref));
            assert_ne!(ss_bad_bm, ss_ref);
        }
    }

    /// `decaps_baremetal` must refuse keys whose bytes changed after `validate_sk_baremetal`
    /// (previously a corrupted R_0 entry silently produced a wrong key, and a corrupted S_L
    /// entry was silently accepted), and tokens issued for a different key.
    #[test]
    fn test_baremetal_validated_key_token_binding() {
        let p = Params::TOY;
        let mut pk = vec![0u8; p.pk_bytes()];
        let mut sk = vec![0u8; p.sk_bytes()];
        let mut ct = vec![0u8; p.ct_bytes()];
        let mut kg_fp = vec![Fp::ZERO; keygen_scratch_fp_len(p)];
        let mut kg_u32 = vec![0u32; keygen_scratch_u32_len(p)];
        let mut fp = vec![Fp::ZERO; decaps_scratch_fp_len(p)];
        let mut u32s = vec![0u32; decaps_scratch_u32_len(p)];
        let mut u8s = vec![0u8; decaps_scratch_u8_len(p)];
        keygen_baremetal(p, &[0x31u8; KEYGEN_SEED_BYTES], &mut pk, &mut sk, &mut kg_fp, &mut kg_u32).unwrap();
        let vsk = validate_sk_baremetal(p, &sk, &mut kg_fp, &mut kg_u32).unwrap();
        let mut enc_fp = vec![Fp::ZERO; encaps_scratch_fp_len(p)];
        let mut enc_u32 = vec![0u32; encaps_scratch_u32_len(p)];
        let _ss = encaps_baremetal(p, &pk, &[0x32u8; ENCAPS_SEED_BYTES], &mut ct, &mut enc_fp, &mut enc_u32).unwrap();
        assert!(decaps_baremetal(p, &sk, &vsk, &ct, &mut fp, &mut u32s, &mut u8s).is_ok());

        let vo = p.v() * p.o;
        let r0_off = 1 + 2 * vo + REJ_SEED_BYTES + 33;
        for off in [r0_off, 1 /* S_L[0] */, 1 + vo /* S_R[0] */, 1 + 2 * vo /* s_rej[0] */] {
            let mut bad = sk.clone();
            bad[off] = if off == 1 + 2 * vo { bad[off] ^ 1 } else { (Fp::new_checked(bad[off]) + Fp::ONE).value() };
            assert_eq!(
                decaps_baremetal(p, &bad, &vsk, &ct, &mut fp, &mut u32s, &mut u8s),
                Err(BareMetalError::UnvalidatedSecretKey),
                "key modified at byte {off} after validation must be refused"
            );
        }

        let mut sk2 = vec![0u8; p.sk_bytes()];
        let mut pk2 = vec![0u8; p.pk_bytes()];
        keygen_baremetal(p, &[0x33u8; KEYGEN_SEED_BYTES], &mut pk2, &mut sk2, &mut kg_fp, &mut kg_u32).unwrap();
        let vsk2 = validate_sk_baremetal(p, &sk2, &mut kg_fp, &mut kg_u32).unwrap();
        assert_eq!(
            decaps_baremetal(p, &sk, &vsk2, &ct, &mut fp, &mut u32s, &mut u8s),
            Err(BareMetalError::UnvalidatedSecretKey)
        );
        // An instruction skip on the token branch must still abort (token folded into both
        // fault masks), for a mismatched token and for a key modified after validation.
        let skip = BmFaults { token_branch_skip: true, ..Default::default() };
        let mut bad = sk.clone();
        bad[1] = (Fp::new_checked(bad[1]) + Fp::ONE).value();
        for (name, key, token) in [("foreign token", &sk, &vsk2), ("modified key", &bad, &vsk)] {
            assert_eq!(
                decaps_baremetal_inner(p, key, token, &ct, &mut fp, &mut u32s, &mut u8s, skip),
                Err(BareMetalError::FaultDetected),
                "skipped token branch ({name}) must be detected"
            );
        }
        assert!(decaps_baremetal_inner(p, &sk, &vsk, &ct, &mut fp, &mut u32s, &mut u8s, skip).is_ok());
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
        let mut kg_u32 = vec![0u32; keygen_scratch_u32_len(p)];
        let mut fp = vec![Fp::ZERO; decaps_scratch_fp_len(p)];
        let mut u32s = vec![0u32; decaps_scratch_u32_len(p)];
        let mut u8s = vec![0u8; decaps_scratch_u8_len(p)];
        keygen_baremetal(p, &[0x41u8; KEYGEN_SEED_BYTES], &mut pk, &mut sk, &mut kg_fp, &mut kg_u32).unwrap();
        let vsk = validate_sk_baremetal(p, &sk, &mut kg_fp, &mut kg_u32).unwrap();
        let mut enc_fp = vec![Fp::ZERO; encaps_scratch_fp_len(p)];
        let mut enc_u32 = vec![0u32; encaps_scratch_u32_len(p)];
        let ss_enc = encaps_baremetal(p, &pk, &[0x42u8; ENCAPS_SEED_BYTES], &mut ct, &mut enc_fp, &mut enc_u32).unwrap();

        let mut tampered = ct.clone();
        tampered[0] = (Fp::new_checked(tampered[0]) + Fp::ONE).value();
        let mut random = vec![0u8; p.ct_bytes()];
        let mut x = Shake256::new();
        x.update(b"bm-random-ct");
        let mut rf = vec![Fp::ZERO; p.ct_bytes()];
        x.squeeze_fp_public(&mut rf);
        for (d, f) in random.iter_mut().zip(rf.iter()) {
            *d = f.value();
        }

        let ok = decaps_baremetal_inner(p, &sk, &vsk, &ct, &mut fp, &mut u32s, &mut u8s, BmFaults::default());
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
                    decaps_baremetal_inner(p, &sk, &vsk, c, &mut fp, &mut u32s, &mut u8s, f),
                    Err(BareMetalError::FaultDetected),
                    "single fault `{name}` on {ct_name} ciphertext must be detected"
                );
                assert!(fp.iter().all(|&v| v == Fp::ZERO));
                assert!(u32s.iter().all(|&v| v == 0));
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
        let mut u32s = vec![0u32; decaps_scratch_u32_len(p)];
        let mut u8s = vec![0u8; decaps_scratch_u8_len(p)];

        assert_eq!(
            keygen_baremetal(bad_p, &seed, &mut pk, &mut sk, &mut fp, &mut u32s),
            Err(BareMetalError::InvalidParams)
        );
        assert_eq!(
            keygen_baremetal(p, &seed, &mut pk[..10], &mut sk, &mut fp, &mut u32s),
            Err(BareMetalError::OutputBufferTooSmall)
        );
        assert_eq!(
            keygen_baremetal(p, &seed, &mut pk, &mut sk, &mut fp[..10], &mut u32s),
            Err(BareMetalError::ScratchpadTooSmall)
        );
        keygen_baremetal(p, &seed, &mut pk, &mut sk, &mut fp, &mut u32s).unwrap();
        let mut kg_fp = vec![Fp::ZERO; keygen_scratch_fp_len(p)];
        let mut kg_u32 = vec![0u32; keygen_scratch_u32_len(p)];
        let vsk = validate_sk_baremetal(p, &sk, &mut kg_fp, &mut kg_u32).unwrap();

        let mut bad_pk = pk.clone();
        bad_pk[33] = 251;
        assert_eq!(
            encaps_baremetal(p, &bad_pk, &m, &mut ct, &mut fp, &mut u32s),
            Err(BareMetalError::InvalidPublicKey)
        );
        let ss_e = encaps_baremetal(p, &pk, &m, &mut ct, &mut fp, &mut u32s).unwrap();
        let ss_d = decaps_baremetal(p, &sk, &vsk, &ct, &mut fp, &mut u32s, &mut u8s).unwrap();
        assert_eq!(ss_e, ss_d);

        let mut bad_ct = ct.clone();
        bad_ct[0] = 255;
        assert_eq!(
            decaps_baremetal(p, &sk, &vsk, &bad_ct, &mut fp, &mut u32s, &mut u8s),
            Err(BareMetalError::InvalidCiphertext)
        );
        let mut bad_sk = sk.clone();
        bad_sk[1] = 252;
        assert_eq!(
            decaps_baremetal(p, &bad_sk, &vsk, &ct, &mut fp, &mut u32s, &mut u8s),
            Err(BareMetalError::InvalidSecretKey)
        );
        assert_eq!(
            decaps_baremetal(p, &sk, &vsk, &ct, &mut fp[..10], &mut u32s, &mut u8s),
            Err(BareMetalError::ScratchpadTooSmall)
        );

        // Verify zero-alloc 3-share gadgets
        let a_u = [0x1234_5678_9ABC_DEF0u64, 0xCAFE_BABE_DEAD_BEEF, 0x0F0F_F0F0_AAAA_5555];
        let b_u = [0xFEDC_BA98_7654_3210u64, 0x1122_3344_5566_7788, 0x99AA_BBCC_DDEE_FF00];
        let c_u = sec_and3_u64_nostd(a_u, b_u, 0x1357_9BDF_2468_ACE0, 0xAAAA_BBBB_CCCC_DDDD, 0x5555_6666_7777_8888);
        assert_eq!(c_u[0] ^ c_u[1] ^ c_u[2], (a_u[0] ^ a_u[1] ^ a_u[2]) & (b_u[0] ^ b_u[1] ^ b_u[2]));

        let a_fp = [Fp::new_checked(73), Fp::new_checked(199), Fp::new_checked(241)];
        let y_fp = isw_refresh3_fp_nostd(a_fp, Fp::new_checked(17), Fp::new_checked(88), Fp::new_checked(203));
        assert_eq!(y_fp[0] + y_fp[1] + y_fp[2], a_fp[0] + a_fp[1] + a_fp[2]);
    }
}
