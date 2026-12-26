//! Zero-`alloc`, Pure `#![no_std]` Bare-Metal Secure-Element API (`baremetal`).
//!
//! Compiles with `--no-default-features` (**zero `std`, zero `alloc`, zero heap**) so
//! `BipOV-KEM v2` key generation, encapsulation, and 3-share ($2$-SNI) masked primitives
//! can run directly on bare-metal smartcards, ARM Cortex-M, or RISC-V secure enclaves
//! using caller-provided static scratchpads.
//!
//! Every routine is 100% bit-exact to the `alloc`/`std` reference in `crate::kem` and
//! scrubs all caller scratchpads via volatile zeroization before returning.

use crate::field::{Fp, SharedSecret, zeroize_bytes, zeroize_fp, zeroize_u32};
use crate::params::Params;
use crate::simd::{axpy_u32, dot_fp};
use crate::xof::{Shake128, Shake256, shake256_32};

/// Errors returned by zero-`alloc` bare-metal routines.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BareMetalError {
    /// Invalid or degenerate parameter set.
    InvalidParams,
    /// Caller output buffer does not match the exact wire size (`pk_bytes`, `sk_bytes`, `ct_bytes`).
    OutputBufferTooSmall,
    /// Caller scratchpad slice is smaller than the required minimum (`*_scratch_fp_len` / `*_scratch_u32_len`).
    ScratchpadTooSmall,
    /// Public key wire bytes failed length, param-id, or canonical F_251 (`< 251`) validation.
    InvalidPublicKey,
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
    xof.update(b"BipOV2-PUB");
    xof.update(&[params.id]);
    xof.update(pk_seed);
    xof.update(&(idx as u32).to_le_bytes());
    xof.squeeze_fp_public(l_buf);
    xof.squeeze_fp_public(p_buf);
    xof.squeeze_fp_public(q_buf);
}

/// Pure `#![no_std]` zero-`alloc` deterministic `BipOV-KEM v2` KeyGen writing canonical wire
/// bytes directly into caller-owned `pk_out` (`params.pk_bytes()`) and `sk_out`
/// (`params.sk_bytes()`). 100% bit-exact to `kem::keygen_deterministic`.
pub fn keygen_baremetal(
    params: Params,
    seed: &[u8; 32],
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

    // Partition caller Fp scratchpad (zero heap allocations!)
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

    let mut xof = Shake256::new();
    xof.update(b"BipOV-KEYGEN");
    xof.update(&[params.id]);
    xof.update(seed);
    let pk_seed = xof.squeeze_32();
    let mut s_rej = xof.squeeze_32();
    xof.squeeze_fp_secret_ct(s_l);
    xof.squeeze_fp_secret_ct(s_r);

    // Transpose S_L and S_R (o x v)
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

    // Serialize canonical SK wire format: [id || S_L || S_R || s_rej || pk_bytes]
    sk_out[0] = params.id;
    for i in 0..vo {
        sk_out[1 + i] = s_l[i].value();
        sk_out[1 + vo + i] = s_r[i].value();
    }
    sk_out[1 + 2 * vo..1 + 2 * vo + 32].copy_from_slice(&s_rej);
    sk_out[1 + 2 * vo + 32..].copy_from_slice(pk_out);

    // Complete volatile scrubbing of all secret scratchpad buffers
    zeroize_bytes(&mut s_rej);
    zeroize_fp(scratch_fp);
    zeroize_u32(scratch_u32);
    Ok(())
}

/// Pure `#![no_std]` zero-`alloc` deterministic `BipOV-KEM v2` Encapsulation reading canonical
/// `pk_bytes` (`params.pk_bytes()`) and writing the ciphertext directly into `ct_out`
/// (`params.ct_bytes()`). 100% bit-exact to `kem::encaps_deterministic`.
pub fn encaps_baremetal(
    params: Params,
    pk_bytes: &[u8],
    m: &[u8; 32],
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
    // Validate canonical F_251 bytes across all R_0..R_{K-1}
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
    let pk_hash = shake256_32(b"BipOV-PKHASH", &[pk_bytes]);

    let (r_vec, rest) = scratch_fp.split_at_mut(params.k);
    let (u_mat, rest) = rest.split_at_mut(nr);
    let (v_mat, rest) = rest.split_at_mut(nr);
    let (l_buf, rest) = rest.split_at_mut(vv);
    let (p_buf, rest) = rest.split_at_mut(vo);
    let (q_buf, rest) = rest.split_at_mut(vo);
    let (r_blk, _) = rest.split_at_mut(oo);

    // 1. Derive message vector r ∈ F_251^K
    let mut xof_r = Shake256::new();
    xof_r.update(b"BipOV2-R");
    xof_r.update(&[params.id]);
    xof_r.update(&pk_hash);
    xof_r.update(m);
    xof_r.squeeze_fp_secret_ct(r_vec);

    // 2. Derive rank-r_E noise factors U, V ∈ F_251^{n x r_E}
    let mut xof_e = Shake256::new();
    xof_e.update(b"BipOV2-E");
    xof_e.update(&[params.id]);
    xof_e.update(&pk_hash);
    for x in r_vec.iter() {
        xof_e.update(&[x.value()]);
    }
    xof_e.squeeze_fp_secret_ct(u_mat);
    xof_e.squeeze_fp_secret_ct(v_mat);

    // 3. Accumulate C = sum_k r_k * M_k into caller's u32 scratchpad (zero heap!)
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

    // 4. Add rank-r_E error E = U * V^T and emit canonical ciphertext bytes directly into `ct_out`
    for i in 0..n {
        let u_row = &u_mat[i * params.r_e..(i + 1) * params.r_e];
        for j in 0..n {
            let v_row = &v_mat[j * params.r_e..(j + 1) * params.r_e];
            let e_ij = dot_fp(u_row, v_row);
            ct_out[i * n + j] = (Fp::from_u32(acc_c[i * n + j]) + e_ij).value();
        }
    }

    // 5. Derive 32-byte shared secret ss = SHAKE256("BipOV2-SS" || id || pk_hash || r || ct)
    let mut xof_ss = Shake256::new();
    xof_ss.update(b"BipOV2-SS");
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
        bb(bb(a[1] - r01) + r12),
        bb(bb(a[2] - r02) - r12),
    ]
}

#[cfg(all(test, feature = "alloc"))]
mod tests {
    use super::*;
    use crate::kem::{decaps, encaps_deterministic, keygen_deterministic};
    use alloc::vec;

    #[test]
    fn test_baremetal_zero_alloc_keygen_and_encaps_bit_exact() {
        for params in [Params::TOY, Params::BIPOV_128, Params::BIPOV_192] {
            let seed = shake256_32(b"baremetal-seed", &[&[params.id]]);
            let m = shake256_32(b"baremetal-msg", &[&[params.id]]);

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
            assert!(kg_fp.iter().all(|&x| x == Fp::ZERO), "scratchpad must be scrubbed");

            let mut ct_out = vec![0u8; params.ct_bytes()];
            let mut enc_fp = vec![Fp::ZERO; encaps_scratch_fp_len(params)];
            let mut enc_u32 = vec![0u32; encaps_scratch_u32_len(params)];
            let ss_bm = encaps_baremetal(params, &pk_out, &m, &mut ct_out, &mut enc_fp, &mut enc_u32)
                .expect("baremetal encaps must succeed");
            assert_eq!(ct_out, ct_ref.to_bytes());
            assert_eq!(ss_bm, ss_ref);
            assert_eq!(ss_bm, decaps(&sk_ref, &ct_ref));
            assert!(enc_fp.iter().all(|&x| x == Fp::ZERO), "scratchpad must be scrubbed");
        }
    }
}
